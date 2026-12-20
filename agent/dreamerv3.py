"""Training (python -m agent.train), as in the official DreamerV3 code
(github.com/danijar/dreamerv3).

The run starts from scratch. The collector acts with the initial policy from the first
decision, and no update runs before the replay holds batch_size x batch_length decisions
(embodied/run/parallel.py). From then on, collection with the current policy and training
updates alternate at a fixed train ratio:

  * train_ratio = replayed decisions per collected decision. Kept by a samples-per-insert
    limiter as in embodied/core/limiters.py (SamplesPerInsert): tolerance 4 x batch_size
    in both directions.
  * the collector passes on every step's decisions as soon as they are taken, as
    DreamerV3 inserts each step into the replay; the limiter counts them step by step.
  * online queue (embodied/core/replay.py, replay.online): every batch_length consecutive
    decisions of a simulator form a window that the next training batch uses before
    drawing uniformly from the replay. Unfinished episodes are in the replay while they
    grow.
  * every update trains the world model and the policy/value together (phase "joint").
  * replay context (replay_context): a window starts from the latent state stored for the
    step before it. The collector sends the actor's latent of every step with the data,
    and each training batch writes its fresh posterior back (EpisodeBuffer.put_latents,
    write_latents), as the paper describes.
  * the policy samples its actions in collection; validation and the final evaluation take
    the most probable action, as r2dreamer's evaluation does.

Model selection: every validation.every updates and at the end the policy runs the final
evaluation's procedure on the validation seeds (never eval.seed, which is kept for the final
evaluation); latest.pt is the last model and best.pt the one with the lowest mean
tardy_all_hw2 so far (agent/runner.py, validate). dreamerv3.stop_at ends
the run at a wall-clock time like reaching `updates`. heartbeat.json shows progress to the
watchdog (scripts/watch_train.py).

As in the official "parallel" script, a collector process steps the simulators (one
process each, agent/collect.py) with its own copy of the policy while the learner trains
on the GPU.

Differences from the official code:
  * DreamerV3 runs actor and learner as two threads that share one agent object. The
    update here is Python-heavy PyTorch, so the collector is a separate process and
    receives the weights through shared memory every sync_every updates.

Guards (class Resources, memory: in the config) keep a run from exhausting the machine.
"""
import math
import os
import queue
import time
import traceback
from collections import deque

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

from agent.collect import KEYS, EpisodeBuffer, ModelDriver, VecShop, decision_bytes

TOLERANCE_BATCHES = 4  # DreamerV3: SamplesPerInsert(..., tolerance=4 * batch_size, ...)
GB = 1024 ** 3
REPLAY_OVERHEAD = 1.1  # Python objects and spare rows of growing episodes; measured: 1.02-1.05
AUTO_CPU_DETER = 4096  # actor_device auto: the collector's policy copy on the CPU up to this deter size (50M)


# ------------------------------------------------------------------ replay
class StreamBuffer(EpisodeBuffer):
    """Replay whose unfinished episodes can be sampled while they grow, plus the queue of
    fresh windows that training batches take first (DreamerV3 replay.online)."""

    def __init__(self, capacity_steps, window):
        super().__init__(capacity_steps)
        self.window = int(window)
        self.fresh = deque()  # (episode, start) of full windows not yet trained on
        self.fresh_used = 0
        self.open = {}       # stream id -> [entry dict in self.episodes, storage, length,
                             #               start of the next fresh window]
        self.finished = []   # episodes not yet written to disk

    def add(self, episode, saved=False):
        self.episodes.append(episode)
        self.steps += len(episode["action"])
        if not saved:
            self.finished.append(episode)
        self._evict()

    def extend(self, sid, piece, last):
        """Append consecutive decisions of stream `sid` (one episode)."""
        n = len(piece["action"])
        rec = self.open.get(sid)
        if rec is None:
            cap = max(4096, 2 * n)
            store = {k: np.empty((cap,) + piece[k].shape[1:], piece[k].dtype) for k in KEYS}
            rec = self.open[sid] = [{}, store, 0, 0]
            self.episodes.append(rec[0])
        entry, store, m = rec[:3]
        if m + n > len(store["action"]):
            cap = max(2 * len(store["action"]), m + n)
            for k in KEYS:
                grown = np.empty((cap,) + store[k].shape[1:], store[k].dtype)
                grown[:m] = store[k][:m]
                store[k] = grown
        for k in KEYS:
            store[k][m:m + n] = piece[k]
        start, m = m, m + n
        rec[2] = m
        entry.update({k: store[k][:m] for k in KEYS})
        if "lat_ok" in piece:  # the actor's latents (DreamerV3 stores them at collection)
            self.put_latents(entry, start, piece["lat_stoch"], piece["lat_deter"], piece["lat_ok"])
        self.steps += n
        while m - rec[3] >= self.window:  # a full window of new decisions: queue it
            self.fresh.append((entry, rec[3]))
            rec[3] += self.window
        if last:
            entry.update({k: store[k][:m].copy() for k in KEYS})  # drop the spare capacity
            lat = entry.get("_lat")
            if lat is not None and len(lat["ok"]) > m:
                entry["_lat"] = {k: v[:m].copy() for k, v in lat.items()}
            del self.open[sid]
            self.finished.append(entry)
        self._evict()
        return entry

    def _evict(self):
        while self.steps > self.capacity and len(self.episodes) > 1:
            old = self.episodes.pop(0)
            self.steps -= len(old["action"])
            for sid, rec in list(self.open.items()):
                if rec[0] is old:
                    del self.open[sid]

    def usable(self, length):
        return any(len(ep["action"]) >= length for ep in self.episodes)

    def sample(self, batch_size, length, device):
        k = min(len(self.fresh), batch_size) if length == self.window else 0
        picks = [self.fresh.popleft() for _ in range(k)]
        self.fresh_used += k
        picks += self._uniform_picks(batch_size - k, length)
        self.last_windows = picks
        return self._windows(picks, length, device)

    def save_new(self, folder):
        os.makedirs(folder, exist_ok=True)
        start = len(os.listdir(folder))
        for k, ep in enumerate(self.finished, start=start):
            np.savez_compressed(os.path.join(folder, f"ep_{k:06d}.npz"), **{key: ep[key] for key in KEYS})
        self.finished = []


# ----------------------------------------------------------------- limiter
class Ratio:
    """SamplesPerInsert in decisions. Collected decisions are counted once the replay held
    its minimum size (prefill = batch_size x batch_length). The learner may run up to 4
    updates ahead of the ratio and the collector `tol` = 4 x batch_size decisions ahead, as
    with DreamerV3's tolerance of 4 x batch_size sequences. Neither can block the other: if
    the learner may not update, the collector may collect."""

    def __init__(self, per_update, prefill, tol, updates):
        self.per_update = float(per_update)   # collected decisions per update
        self.prefill = int(prefill)
        self.tol = float(tol)
        self.total = self.prefill + int(math.ceil(updates * self.per_update))

    def collect_ok(self, collected, updates):
        if collected >= self.total:
            return False
        counted = collected - self.prefill
        return counted < 0 or counted - updates * self.per_update < self.tol

    def learn_ok(self, collected, updates):
        if collected >= self.total:
            return True
        counted = collected - self.prefill
        if counted < 0:
            return False
        # DreamerV3 checks avail > -4 x batch_size before each of the batch_size samples of an
        # update: in updates, the learner may be up to 4 updates ahead of the collected data
        return counted >= (updates + 1 - TOLERANCE_BATCHES) * self.per_update


# --------------------------------------------------------------- collection
class Collector:
    """Steps the simulators with a policy and passes the data on after every step:
    ("start", seed) when an episode starts and ("piece", seed, arrays, last) with each
    simulator's new decisions (the last piece of an episode also holds its final row)."""

    def __init__(self, agent, vec, first_seed, skip=()):
        self.started = []
        skip = {int(x) for x in skip}  # validation and evaluation seeds are never trained on

        def seeds():
            s = int(first_seed)
            while True:
                while s in skip:
                    s += 1
                self.started.append(s)
                yield s
                s += 1

        self.driver = ModelDriver(agent, vec, seeds())

    def step(self):
        d = self.driver
        before = d.episode_seed.copy()
        finished, _ = d.step()
        msgs = [("start", s) for s in self.started]
        self.started.clear()
        for i, ep in zip(d.finished_ids, finished):
            msgs.append(("piece", int(before[i]), ep, True))
        for i in range(d.vec.n):
            if d.active[i] and len(d.writers[i]):
                msgs.append(("piece", int(d.episode_seed[i]), d.writers[i].finish(), False))
        return msgs


def _policy_tensors(agent):
    """Parameters and buffers that act() reads, in a fixed order (the shared scorer also reads
    the decoder)."""
    out = []
    for name in ("encoder", "rssm", "actor") + (("decoder",) if agent.shared_actor else ()):
        m = getattr(agent, name)
        out += [t for _, t in m.named_parameters()] + [t for _, t in m.named_buffers()]
    return out


def _load_weights(tensors, flat, lock, version):
    with lock, torch.no_grad():
        v = version.value
        o = 0
        for t in tensors:
            n = t.numel()
            t.copy_(flat[o:o + n].view_as(t))
            o += n
    return v


def _collector_main(spec, flat, lock, version, updates, stop, out):
    """Collector process: simulators + a CPU (or GPU) copy of the policy."""
    vec = None
    try:
        torch.set_num_threads(int(spec["threads"]))
        from agent.model import ShopDreamer
        cfg = OmegaConf.create(spec["cfg"])
        agent = ShopDreamer(cfg).to(cfg.device)
        agent.eval()
        tensors = _policy_tensors(agent)
        seen = _load_weights(tensors, flat, lock, version)
        ratio = Ratio(*spec["ratio"])
        vec = VecShop(int(spec["n_env"]), spec["env_kwargs"], spec["expert"])
        col = Collector(agent, vec, spec["start_seed"], spec["skip_seeds"])
        sent = int(spec["sent0"])
        t_stats, n_dec, idle, loads = time.time(), 0, 0.0, 0
        while not stop.is_set() and os.getppid() == spec["parent"]:
            if version.value != seen:
                seen = _load_weights(tensors, flat, lock, version)
                loads += 1
            if not ratio.collect_ok(sent, updates.value):
                time.sleep(0.005)
                idle += 0.005
            else:
                msgs = col.step()
                for m in msgs:
                    if m[0] == "piece":
                        k = len(m[2]["action"])
                        sent += k
                        n_dec += k
                out.put(msgs)
            now = time.time()
            if now - t_stats >= spec["stats_every"]:
                span = now - t_stats
                out.put([("stats", {"collector_decisions_per_s": n_dec / span,
                                   "collector_idle_share": min(1.0, idle / span),
                                   "collector_weight_loads": loads, "collector_weight_version": seen})])
                t_stats, n_dec, idle, loads = now, 0, 0.0, 0
    except Exception:
        out.put([("error", traceback.format_exc())])
    finally:
        if vec is not None:
            vec.close()
        out.cancel_join_thread()  # leave without waiting for the learner to read everything


class _Parallel:
    """Learner side of the collector process."""

    def __init__(self, run, spec, sync_every):
        ctx = torch.multiprocessing.get_context("spawn")
        self.tensors = _policy_tensors(run.agent)
        self.flat = torch.zeros(sum(t.numel() for t in self.tensors), dtype=torch.float32).share_memory_()
        self.lock, self.version = ctx.Lock(), ctx.Value("q", 0)
        self.updates = ctx.Value("q", int(run.state["updates"]))
        self.stop, self.out = ctx.Event(), ctx.Queue()
        self.sync_every = int(sync_every)
        self.publish()
        self.proc = ctx.Process(target=_collector_main, daemon=False,
                                args=(spec, self.flat, self.lock, self.version, self.updates,
                                      self.stop, self.out))
        self.proc.start()

    def publish(self):
        with torch.no_grad():
            data = torch.cat([t.detach().reshape(-1).float() for t in self.tensors]).cpu()
        with self.lock:
            self.flat.copy_(data)
            self.version.value += 1

    def poll(self, block):
        items = []  # one list of messages per collector step
        try:
            if block:
                items.append(self.out.get(timeout=1.0))
            while len(items) < 256:
                items.append(self.out.get_nowait())
        except queue.Empty:
            pass
        if block and not items and not self.proc.is_alive():
            raise RuntimeError(f"collector process stopped (exit code {self.proc.exitcode})")
        return [m for item in items for m in item]

    def after_update(self, n):
        self.updates.value = n
        if n % self.sync_every == 0:
            self.publish()

    def close(self, drain=True):
        """Stops the collector. drain=False after a signal or an error: the watchdog signals the
        whole process group, so the collector may have died in the middle of a message, and
        reading the queue would then wait forever for the rest (this process holds the queue's
        write end too, so no end of file comes). The collector does not need the drain to exit
        (it leaves without waiting for its queue to be read)."""
        self.stop.set()
        deadline = time.time() + 60
        while self.proc.is_alive() and time.time() < deadline:
            if drain:
                self.poll(False)
            self.proc.join(0.2)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)


# ---------------------------------------------------------------- resources
class Resources:
    """Keeps a run from exhausting the machine (here WSL 2 with 96 GB, 16 GB swap and an RTX
    4090; 256 simulator processes once crashed it):

      * refuses more simulators than collect.max_processes;
      * at start, refuses a replay that would not fit: every decision the run will store
        (at most buffer_steps) times its bytes in the learner (decision_bytes, x1.1) must fit
        in the memory available now, less memory.reserve_gb for the collector process, its
        simulators and torch.compile, and less memory.min_free_gb;
      * during training, saves and stops when available memory falls below
        memory.min_free_gb (the run continues with --resume).
    The GPU is capped in Run (memory.gpu_fraction)."""

    def __init__(self, run, ratio):
        cfg, mc = run.cfg, run.cfg.memory
        n_env, most = int(cfg.collect.processes), int(cfg.collect.max_processes)
        if n_env > most:
            raise RuntimeError(f"collect.processes={n_env} exceeds collect.max_processes={most} "
                               f"(256 simulator processes crashed WSL)")
        self.min_free = float(mc.min_free_gb) * GB
        reserve = float(mc.reserve_gb) * GB
        arrays, latent = decision_bytes(cfg.model.rssm.deter, cfg.model.rssm.stoch)
        per = (arrays + latent) * REPLAY_OVERHEAD
        held = run.buffer.steps                       # decisions already in memory (resume)
        peak = min(int(cfg.buffer_steps), held + max(0, ratio.total - int(run.state["policy_rows"])))
        growth = (peak - held) * per + held * latent * REPLAY_OVERHEAD  # latents of loaded episodes
        avail = psutil.virtual_memory().available
        room = avail - reserve - self.min_free
        print(f"[memory] replay up to {peak:,} decisions x {per / 1024:.1f} KB = {peak * per / GB:.1f} GB "
              f"({cfg.model_size}), {growth / GB:.1f} GB still to come; available {avail / GB:.1f} GB, "
              f"{reserve / GB:.0f} GB kept for collector and compile, stop below {self.min_free / GB:.0f} GB",
              flush=True)
        if room <= 0:
            raise RuntimeError(f"only {avail / GB:.1f} GB available, less than memory.reserve_gb "
                               f"{reserve / GB:.0f} + memory.min_free_gb {self.min_free / GB:.0f}: free memory first")
        if growth > room:
            fit = held + max(0, int((room - held * latent * REPLAY_OVERHEAD) / per))
            raise RuntimeError(
                f"the replay would need {growth / GB:.1f} GB more but only {max(room, 0) / GB:.1f} GB can be "
                f"used ({avail / GB:.1f} GB available - memory.reserve_gb - memory.min_free_gb). "
                f"Lower buffer_steps to {fit:,} or less, or use a smaller model_size")
        self.next_check = 0.0

    def low(self):
        """True when available memory fell below memory.min_free_gb (checked once a second)."""
        now = time.time()
        if now < self.next_check:
            return False
        self.next_check = now + 1.0
        avail = psutil.virtual_memory().available
        if avail >= self.min_free:
            return False
        print(f"[memory] only {avail / GB:.1f} GB available (memory.min_free_gb "
              f"{self.min_free / GB:.0f}): saving and stopping. Lower buffer_steps in the logdir's "
              f"config.yaml or free memory, then continue with --resume", flush=True)
        return True


# ------------------------------------------------------------------ driver
def _handle(run, msgs, acc):
    st = run.state
    for m in msgs:
        kind = m[0]
        if kind == "piece":
            _, sid, piece, last = m
            episode = run.buffer.extend(sid, piece, last)
            n = len(piece["action"])
            st["policy_rows"] += n
            st["env_steps"] += n
            acc["rows"] += n
            keep = ~piece["is_terminal"]  # the death penalty is not overdue time
            acc["accrual"] -= float(piece["reward_accrual"][keep].sum())
            acc["minutes"] += float(piece["dt"].sum())
            if last:
                acc["episodes"] += 1
                acc["died"] += int(piece["is_terminal"][-1])
                acc["episode_days"] += float(episode["dt"].sum()) / 1440.0
        elif kind == "start":
            st["next_seed"] = max(st["next_seed"], int(m[1]) + 1)
        elif kind == "stats":
            acc["collector"] = m[1]
        elif kind == "error":
            raise RuntimeError("collector process failed:\n" + m[1])


def _new_acc():
    return {"rows": 0, "accrual": 0.0, "minutes": 0.0, "episodes": 0, "died": 0,
            "episode_days": 0.0, "wait": 0.0, "t0": time.time(), "fresh0": 0, "collector": {}}


def _log_collect(run, acc, ratio, per_update):
    st = run.state
    span = max(time.time() - acc["t0"], 1e-9)
    days = acc["minutes"] / 1440.0
    counted = max(1, st["policy_rows"] - ratio.prefill)
    rec = {"kind": "collect", "updates": st["updates"], "env_steps": st["env_steps"],
           "policy_decisions": st["policy_rows"], "decisions": acc["rows"],
           "factory_days": days,  # simulated time of those decisions; summed over the rows: the real
                                  # experience in factory-days (viz/learning_curve.py, viz/experience.py)
           "episodes_finished": acc["episodes"],
           "episodes_died": acc["died"],  # ended because WIP exceeded env.wip_limit
           "episode_days_mean": acc["episode_days"] / acc["episodes"] if acc["episodes"] else None,
           "accrual_hours_per_day": acc["accrual"] / days if days else None,
           "learner_wait_share": acc["wait"] / span,
           "replay_ratio": st["updates"] * per_update * run.cfg.dreamerv3.train_ratio / counted
           if st["updates"] else None,
           "fresh_windows_used": run.buffer.fresh_used - acc["fresh0"],
           "buffer": run.buffer.steps, **acc["collector"]}
    run.log(rec)
    acc_s = f"{rec['accrual_hours_per_day']:.1f}" if days else "-"
    ended = (f", episodes ended {acc['episodes']} ({acc['died']} over the WIP limit, "
             f"{rec['episode_days_mean']:.1f} days on average)" if acc["episodes"] else "")
    print(f"[collect] {st['policy_rows']:,} decisions ({acc['rows'] / span:.0f}/s), "
          f"overdue hours per factory-day {acc_s}{ended}, learner waited {rec['learner_wait_share']:.0%}, "
          f"buffer {run.buffer.steps:,}", flush=True)
    fresh = run.buffer.fresh_used
    acc.clear()
    acc.update(_new_acc())
    acc["fresh0"] = fresh


def _on_device(node, device):
    """Set every "device" entry: load_config has already resolved ${device} inside cfg.model."""
    if isinstance(node, dict):
        return {k: device if k == "device" else _on_device(v, device) for k, v in node.items()}
    if isinstance(node, list):
        return [_on_device(v, device) for v in node]
    return node


def train(run):
    cfg, st, dc = run.cfg, run.state, run.cfg.dreamerv3
    B, T = int(cfg.batch_size), int(cfg.batch_length)
    U, R = int(dc.updates), float(dc.train_ratio)
    stop_at = dc.get("stop_at")
    deadline = time.mktime(time.strptime(str(stop_at), "%Y-%m-%d %H:%M")) if stop_at else None
    if st["stage"] == "done":
        if st["updates"] >= U or (deadline and time.time() >= deadline):
            run.heartbeat("done")
            print("training finished")
            return
        # a finished run whose config now allows more (a higher dreamerv3.updates or a later
        # stop_at, scripts/continue_run.py): train on from its last state
        print(f"[train] continuing a finished run from update {st['updates']:,}", flush=True)
        run.log({"kind": "continue", "updates": st["updates"], "to_updates": U,
                 "stop_at": str(stop_at) if stop_at else None})
        st["stage"] = "train"

    per_update = B * T / R
    ratio = Ratio(per_update, B * T, TOLERANCE_BATCHES * B, U)
    actor_device = str(dc.actor_device)
    if actor_device == "auto":
        # RTX 4090 + i9-14900KS, train_ratio 32: the CPU copy keeps up to 50M (deter 4096); at 100M
        # the learner waited 20% for it (2.9 updates/s, 4.2 with the copy on the GPU)
        actor_device = "cpu" if int(cfg.model.rssm.deter) <= AUTO_CPU_DETER else str(cfg.device)
    actor_cfg = OmegaConf.merge(cfg, OmegaConf.create({
        "model": {"compile": False},
        "shop": {"precision": "float32" if actor_device.startswith("cpu") else cfg.shop.precision}}))
    actor_cfg = _on_device(OmegaConf.to_container(actor_cfg, resolve=True), actor_device)
    spec = {"cfg": actor_cfg, "threads": int(dc.actor_threads),
            "n_env": int(cfg.collect.processes), "env_kwargs": dict(run.env_kwargs),
            "expert": str(cfg.shop.expert), "start_seed": int(st["next_seed"]),
            "sent0": int(st["policy_rows"]), "ratio": (per_update, ratio.prefill, ratio.tol, U),
            "parent": os.getpid(), "stats_every": 10.0,
            "skip_seeds": sorted({int(s) for s in cfg.validation.seeds} | {int(cfg.eval.seed)})}
    print(f"[train] {U:,} updates from {st['updates']:,}, train_ratio {R:g}: {ratio.prefill:,} decisions "
          f"before the first update, then {ratio.total - ratio.prefill:,} ({per_update:.0f} per update), "
          f"parallel collector on {actor_device}", flush=True)
    res = Resources(run, ratio)
    src = _Parallel(run, spec, dc.sync_every)
    acc = _new_acc()
    acc["fresh0"] = run.buffer.fresh_used
    log_every, save_every, val_every = int(dc.log_every), int(dc.save_every), int(cfg.validation.every)
    if deadline:
        print(f"[train] stops at {stop_at} at the latest", flush=True)
    next_beat = 0.0
    finished = False  # left the loop normally (not by a signal or an error)
    try:
        while st["updates"] < U:
            now = time.time()
            if now >= next_beat:
                run.heartbeat("train")
                next_beat = now + 15.0
            if deadline and now >= deadline:
                print(f"[train] reached stop_at {stop_at} at update {st['updates']:,}", flush=True)
                run.log({"kind": "stop_at", "updates": st["updates"], "stop_at": str(stop_at)})
                break
            if res.low():
                run.save()
                return
            t0 = time.perf_counter()
            _handle(run, src.poll(False), acc)
            run.add_time("receive", time.perf_counter() - t0)
            if (run.buffer.steps >= B * T and run.buffer.usable(T)
                    and ratio.learn_ok(st["policy_rows"], st["updates"])):
                try:
                    run.update()
                except torch.cuda.OutOfMemoryError as e:
                    cap = float(cfg.memory.gpu_fraction) * torch.cuda.get_device_properties(run.agent.device).total_memory
                    raise RuntimeError(
                        f"{cfg.model_size} with batch {B} x {T} does not fit in the {cap / GB:.1f} GB of GPU "
                        f"memory allowed (memory.gpu_fraction): use a smaller model_size or batch") from e
                n = st["updates"]
                src.after_update(n)
                if n % log_every == 0:
                    _log_collect(run, acc, ratio, per_update)
                if val_every and n % val_every == 0 and n < U:
                    run.save(best=run.validate())
                elif n % save_every == 0:
                    run.save()
            else:
                t0 = time.time()
                _handle(run, src.poll(True), acc)
                acc["wait"] += time.time() - t0
                run.add_time("wait", time.time() - t0)
        finished = True
    finally:
        src.close(drain=finished)
    best = run.validate() if st.get("validated_at") != st["updates"] else False
    st["stage"] = "done"
    run.save(best=best)
    run.heartbeat("done")
    print("training finished")
