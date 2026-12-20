"""Data collection on CPU processes and the replay buffer.

  VecShop + ModelDriver : one environment per process; the collector batches their
                          observations for the policy (agent/dreamerv3.py).
  EpisodeBuffer         : stores episodes, samples (B, T) training windows.
  collect_rule_episodes : independent processes, each runs whole episodes with a rule
                          policy. Training does not use it; the model checks and the
                          figures do (rule trajectories as test data).

Every stored step holds: state, mask, action, expert (the action the expert
rule would take; only the agreement metric reads it), reward_accrual, dt, is_first, is_last, is_terminal (the run ended because WIP
exceeded env.wip_limit; is_last alone marks an episode cut at its length).
The buffer also keeps, in memory only, a latent state for each step so that a window
can continue its episode instead of starting from a reset (DreamerV3 replay_context):
the actor's latent at collection time, replaced by the learner's fresh posterior each
time a training batch covers the step.
"""
import multiprocessing as mp
import os

import numpy as np

KEYS = ("state", "mask", "action", "expert", "reward_accrual", "dt", "is_first", "is_last", "is_terminal")


def _single_thread():
    """Call first in a collection process, before tinyshop is imported.

    PyDES (DES.py) imports torch but only calls its seeding and thread functions;
    the simulation itself draws from numpy streams. A process that has not loaded
    torch gets a stand-in module with those functions, which cuts its memory from
    about 660 MB to 180 MB and its start time from 2.2 s to 0.7 s. The simulation
    results are identical. If torch is already loaded it is limited to one thread.
    """
    import sys
    import types
    if mp.current_process().name == "MainProcess":
        return
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)
        return
    stub = types.ModuleType("torch")
    stub.manual_seed = lambda seed: None
    stub.set_num_threads = lambda n: None
    stub.Tensor = type("Tensor", (), {})  # scipy checks for this name when torch is loaded
    stub.cuda = types.SimpleNamespace(manual_seed=lambda seed: None, manual_seed_all=lambda seed: None)
    sys.modules["torch"] = stub


# ----------------------------------------------------------------- rule runs
def _rule_episode(args):
    policy_name, seed, env_kwargs, expert_name = args
    _single_thread()
    from tinyshop.env import TinyShopEnv, run_episode
    from tinyshop import rules
    env = TinyShopEnv(**env_kwargs)
    policy = rules.make_policy(policy_name, seed)
    return run_episode(env, policy, seed, expert=rules.make_policy(expert_name))


def collect_rule_episodes(specs, env_kwargs, expert_name, processes):
    """specs: list of (policy_name, seed). Returns a list of episode dicts."""
    jobs = [(name, seed, env_kwargs, expert_name) for name, seed in specs]
    if processes <= 1:
        return [_rule_episode(j) for j in jobs]
    with mp.get_context("spawn").Pool(processes) as pool:
        return pool.map(_rule_episode, jobs, chunksize=1)


# ------------------------------------------------------- model-driven runs
def _worker(conn, env_kwargs, expert_name):
    _single_thread()
    from tinyshop.env import TinyShopEnv, NO_ACTION
    from tinyshop import rules
    env = TinyShopEnv(**env_kwargs)
    expert = rules.make_policy(expert_name)
    zero = {"reward_accrual": 0.0, "dt": 0.0, "n_done": 0}
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                obs, info, done = env.reset(arg), zero, env.done
            elif cmd == "step":
                obs, info, done = env.step(arg)
            elif cmd == "frame":
                conn.send(env.batch_frame())
                continue
            else:
                break
            conn.send((obs, info, done, NO_ACTION if done else expert(env, obs)))
    except (EOFError, KeyboardInterrupt):
        pass


class VecShop:
    def __init__(self, n, env_kwargs, expert_name):
        ctx = mp.get_context("spawn")
        self.n = n
        self.conns, self.procs = [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, env_kwargs, expert_name), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)

    def send(self, i, cmd, arg=None):
        self.conns[i].send((cmd, arg))

    def recv(self, i):
        return self.conns[i].recv()

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)


def decision_bytes(deter, stoch):
    """Learner memory of one stored decision: its arrays as EpisodeWriter.finish makes them
    (float32 state and mask, int64 action and expert, two float32, three flags) and its
    latent state as EpisodeBuffer._lat keeps it (deter float16, one uint8 per stochastic
    variable, a flag)."""
    from tinyshop.env import N_ACTION, STATE_DIM
    arrays = 4 * STATE_DIM + 4 * N_ACTION + 8 + 8 + 2 * 4 + 3
    return arrays, 2 * int(deter) + int(stoch) + 1


class EpisodeWriter:
    def __init__(self):
        self.rows = {k: [] for k in KEYS}
        self.lat = []  # (stoch category indices, deter) of the actor after this step, or None

    def __len__(self):
        return len(self.rows["action"])

    def add(self, obs, action, expert, info, first, last, lat=None, terminal=False):
        self.lat.append(lat)
        r = self.rows
        r["state"].append(obs["state"]); r["mask"].append(obs["mask"])
        r["action"].append(action); r["expert"].append(expert)
        r["reward_accrual"].append(info["reward_accrual"])
        r["dt"].append(info["dt"]); r["is_first"].append(first); r["is_last"].append(last)
        r["is_terminal"].append(terminal)

    def finish(self):
        r = self.rows
        out = {
            "state": np.stack(r["state"]).astype(np.float32),
            "mask": np.stack(r["mask"]).astype(np.float32),
            "action": np.asarray(r["action"], dtype=np.int64),
            "expert": np.asarray(r["expert"], dtype=np.int64),
            "reward_accrual": np.asarray(r["reward_accrual"], dtype=np.float32),
            "dt": np.asarray(r["dt"], dtype=np.float32),
            "is_first": np.asarray(r["is_first"], dtype=bool),
            "is_last": np.asarray(r["is_last"], dtype=bool),
            "is_terminal": np.asarray(r["is_terminal"], dtype=bool),
        }
        known = [x for x in self.lat if x is not None]
        if known:
            n = len(self.lat)
            out["lat_stoch"] = np.zeros((n,) + known[0][0].shape, np.uint8)
            out["lat_deter"] = np.zeros((n,) + known[0][1].shape, np.float16)
            out["lat_ok"] = np.zeros(n, bool)
            for t, x in enumerate(self.lat):
                if x is not None:
                    out["lat_stoch"][t], out["lat_deter"][t], out["lat_ok"][t] = x[0], x[1], True
        self.rows = {k: [] for k in KEYS}
        self.lat = []
        return out


class ModelDriver:
    """Steps a VecShop with the model's policy (sampled actions). Each recorded step also
    holds the actor's latent state after observing it (lat_* keys of the finished arrays),
    which the replay stores as in DreamerV3. The collector of agent/dreamerv3.py reads
    episode_seed, finished_ids and writers."""

    def __init__(self, agent, vec, seeds):
        import torch
        from tinyshop.env import N_ACTION, STATE_DIM, NO_ACTION
        self.torch, self.NO_ACTION = torch, NO_ACTION
        self.agent, self.vec = agent, vec
        self.seeds = iter(seeds)
        n = vec.n
        self.state = np.zeros((n, STATE_DIM), np.float32)
        self.mask = np.zeros((n, N_ACTION), np.float32)
        self.first = np.ones(n, bool)
        self.info = [None] * n
        self.expert = np.zeros(n, np.int64)
        self.active = np.zeros(n, bool)
        self.writers = [EpisodeWriter() for _ in range(n)]
        self.episode_seed = np.full(n, -1, np.int64)  # seed of the episode each env runs
        self.finished_ids = []                        # envs whose episode ended in the last step()
        self.latent = agent.get_initial_state(n)
        for i in range(n):
            self._reset(i)

    def _reset(self, i):
        seed = next(self.seeds, None)
        if seed is None:
            self.active[i] = False
            return
        self.episode_seed[i] = seed
        self.vec.send(i, "reset", seed)
        obs, info, done, expert = self.vec.recv(i)
        self.state[i], self.mask[i] = obs["state"], obs["mask"]
        self.info[i], self.expert[i], self.first[i], self.active[i] = info, expert, True, True

    def step(self):
        """Advance every active env by one decision. Returns finished episodes."""
        torch, dev = self.torch, self.agent.device
        obs = {"state": torch.from_numpy(self.state).to(dev),
               "mask": torch.from_numpy(self.mask).to(dev),
               "is_first": torch.from_numpy(self.first).to(dev)}
        action, self.latent = self.agent.act(obs, self.latent)
        actions = action.argmax(-1).cpu().numpy()
        lat_stoch = self.latent["stoch"].argmax(-1).to(torch.uint8).cpu().numpy()
        lat_deter = self.latent["deter"].to(torch.float16).cpu().numpy()
        idx = [i for i in range(self.vec.n) if self.active[i]]
        for i in idx:
            self.writers[i].add({"state": self.state[i].copy(), "mask": self.mask[i].copy()},
                                int(actions[i]), int(self.expert[i]), self.info[i],
                                bool(self.first[i]), False, lat=(lat_stoch[i], lat_deter[i]))
            self.vec.send(i, "step", int(actions[i]))
        finished, self.finished_ids = [], []
        for i in idx:
            obs_i, info, done, expert = self.vec.recv(i)
            self.state[i], self.mask[i] = obs_i["state"], obs_i["mask"]
            self.info[i], self.expert[i], self.first[i] = info, expert, False
            if done:
                self.writers[i].add(obs_i, self.NO_ACTION, self.NO_ACTION, info, False, True,
                                    terminal=bool(info.get("died", False)))
                finished.append(self.writers[i].finish())
                self.finished_ids.append(i)
                self._reset(i)
        return finished, len(idx)


# -------------------------------------------------------------------- buffer
class EpisodeBuffer:
    """Episodes as dicts of arrays (KEYS). The learner's latent states live under the key
    "_lat" of an episode: deter (float16), stoch (category index per variable, uint8) and
    ok (written yet), one row per step. They are not saved to disk."""

    def __init__(self, capacity_steps):
        self.capacity = int(capacity_steps)
        self.episodes = []
        self.steps = 0
        self.unsaved = 0
        self.rng = np.random.default_rng(0)
        self.lat_dims = None       # (deter size, stoch variables), known after the first write
        self.last_windows = None   # (episode, start) of the last sampled batch

    def add(self, episode, saved=False):
        self.episodes.append(episode)
        self.unsaved += 0 if saved else 1
        self.steps += len(episode["action"])
        while self.steps > self.capacity and len(self.episodes) > 1:
            self.steps -= len(self.episodes.pop(0)["action"])

    def save_new(self, folder):
        """Write the episodes added since the last call as npz files."""
        os.makedirs(folder, exist_ok=True)
        start = len(os.listdir(folder))
        new = self.episodes[-self.unsaved:] if self.unsaved else []
        for k, ep in enumerate(new, start=start):
            np.savez_compressed(os.path.join(folder, f"ep_{k:06d}.npz"), **{key: ep[key] for key in KEYS})
        self.unsaved = 0

    def load(self, folder):
        if not os.path.isdir(folder):
            return 0
        names = sorted(f for f in os.listdir(folder) if f.endswith(".npz"))
        for name in names:
            with np.load(os.path.join(folder, name)) as z:
                ep = {k: z[k] for k in KEYS if k in z.files}
            # episodes stored before the WIP limit existed have no is_terminal: none ended so
            ep.setdefault("is_terminal", np.zeros(len(ep["action"]), bool))
            self.add(ep, saved=True)
        return len(names)

    def sample(self, batch_size, length, device):
        """(B, length) windows drawn uniformly over all window positions."""
        picks = self._uniform_picks(batch_size, length)
        self.last_windows = picks
        return self._windows(picks, length, device)

    def _uniform_picks(self, n, length):
        if n <= 0:
            return []
        lens = np.array([len(ep["action"]) for ep in self.episodes])
        usable = np.flatnonzero(lens >= length)
        weights = (lens[usable] - length + 1).astype(float)
        picks = self.rng.choice(usable, size=n, p=weights / weights.sum())
        return [(self.episodes[e], int(self.rng.integers(0, lens[e] - length + 1))) for e in picks]

    def _windows(self, picks, length, device):
        """Training batch of (episode, start) windows.

        As with DreamerV3's replay_context, a window whose previous step holds a latent state
        written by the learner continues the episode from it: the batch carries that state
        (ctx_deter, ctx_stoch, ctx_ok) and the action taken at the previous step. Any other
        window starts from a reset (is_first at its first step). ctx_down holds the machines'
        "in repair" flags of that previous step (the agent's machine events, agent/model.py)."""
        import torch
        from tinyshop.env import N_ACTION, DOWN_INDEX
        n = len(picks)
        out = {k: [] for k in KEYS}
        prev = np.zeros((n, length, N_ACTION), np.float32)
        ok = np.zeros(n, bool)
        if self.lat_dims is not None:
            ctx_deter = np.zeros((n, self.lat_dims[0]), np.float16)
            ctx_stoch = np.zeros((n, self.lat_dims[1]), np.uint8)
            ctx_down = np.zeros((n, len(DOWN_INDEX)), np.float32)  # machine flags before the window
        for b, (ep, s) in enumerate(picks):
            for k in KEYS:
                out[k].append(ep[k][s:s + length])
            prev[b, np.arange(1, length), ep["action"][s:s + length - 1]] = 1.0
            lat = ep.get("_lat")
            if s > 0 and lat is not None and s - 1 < len(lat["ok"]) and lat["ok"][s - 1]:
                ok[b] = True
                prev[b, 0, ep["action"][s - 1]] = 1.0
                ctx_deter[b], ctx_stoch[b] = lat["deter"][s - 1], lat["stoch"][s - 1]
                ctx_down[b] = ep["state"][s - 1, DOWN_INDEX]
        t = lambda k, dtype: torch.as_tensor(np.stack(out[k]), dtype=dtype, device=device)
        is_first = t("is_first", torch.bool)
        is_first[:, 0] |= torch.as_tensor(~ok, device=device)
        batch = {
            "state": t("state", torch.float32),
            "mask": t("mask", torch.float32),
            "action": torch.as_tensor(prev, device=device),
            "expert": t("expert", torch.long),
            "reward": t("reward_accrual", torch.float32).unsqueeze(-1),
            "dt": t("dt", torch.float32).unsqueeze(-1),
            "is_first": is_first,
            "is_last": t("is_last", torch.bool),
            "is_terminal": t("is_terminal", torch.bool),
        }
        if self.lat_dims is not None:
            batch.update(ctx_ok=torch.as_tensor(ok, device=device),
                         ctx_deter=torch.as_tensor(ctx_deter, device=device),
                         ctx_stoch=torch.as_tensor(ctx_stoch, device=device),
                         ctx_down=torch.as_tensor(ctx_down, device=device))
        return batch

    def write_latents(self, picks, stoch, deter):
        """Store the learner's posterior latents of sampled windows, replacing older ones.

        picks: the windows' (episode, start); stoch: (B, T, variables) category indices;
        deter: (B, T, deter size). Arrays or CPU tensors."""
        stoch, deter = np.asarray(stoch), np.asarray(deter)
        ok = np.ones(stoch.shape[1], bool)
        for b, (ep, s) in enumerate(picks):
            self.put_latents(ep, s, stoch[b], deter[b], ok)

    def put_latents(self, ep, start, stoch, deter, ok):
        """Write latents for steps start .. start + len(ok) - 1 of episode `ep`; rows with
        ok False are marked as having none."""
        if self.lat_dims is None:
            self.lat_dims = (deter.shape[-1], stoch.shape[-1])
        n = len(ok)
        lat = self._lat(ep, start + n)
        lat["deter"][start:start + n] = deter
        lat["stoch"][start:start + n] = stoch
        lat["ok"][start:start + n] = ok

    def _lat(self, ep, need):
        lat = ep.get("_lat")
        if lat is not None and len(lat["ok"]) >= need:
            return lat
        old = 0 if lat is None else len(lat["ok"])
        # A finished episode gets exactly its length; a growing one (StreamBuffer) doubles.
        size = max(need, len(ep["action"]), 2 * old)
        d, v = self.lat_dims
        new = {"deter": np.zeros((size, d), np.float16), "stoch": np.zeros((size, v), np.uint8),
               "ok": np.zeros(size, bool)}
        if lat is not None:
            for k in new:
                new[k][:old] = lat[k]
        ep["_lat"] = new
        return new
