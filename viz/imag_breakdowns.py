"""How often machines break down in imagination, against the real shop (equal-budget ablation).

For each run (default: Ours results/r7_main and DreamerV3 results/r6_main, both
best.pt, both trained 250k updates) its policy runs the validation scenarios
(cfg.validation.seeds, eval.days each) in PyDES with the most probable action, all runs in
one policy batch (as viz/breakdown_response.run_learned). The posterior is filtered along
each run from its first decision (viz/rollout.history_posterior, as the agent's latent while
acting). From the posterior at every decision after the first day that has imag_horizon
decisions after it, the model imagines exactly as in training: agent._imagine with
imag_horizon + 1 steps (the policy samples its action under the predicted mask; in runs with
shop.events the machine events are drawn from the event head).

A breakdown is a machine whose state (argmax of idle / work / setup / repair, viz/decode.py)
becomes repair after not being repair; a repair end the reverse. Both are counted over the
imag_horizon steps of each window, on the decoded imagined states and on the real states of
the same decisions. Reported per 1,000 windows, per scenario and over all.

  python -m viz.imag_breakdowns
  python -m viz.imag_breakdowns --runs results/r7_main:best.pt results/r6_main:best.pt --out results/imag_breakdowns
Writes <out>/imag_breakdowns.json. GPU, a few minutes.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.amp import autocast

from viz.decode import N_MACHINES, REPAIR, machine_states

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = {"r7_main": "Ours", "r6_main": "DreamerV3", "r7_cont": "Ours"}
DAY_MIN = 1440.0


@torch.no_grad()
def run_episodes(agent, cfg, days, seeds):
    """The policy (most probable action) on one PyDES run per seed, in one batch. Per run the
    episode arrays history_posterior reads (state, mask, action; a closing NO_ACTION after the last
    observation, as agent/evaluate.evaluate_policy) and the time (min) of each decision."""
    from tinyshop.env import TinyShopEnv, NO_ACTION
    envs = [TinyShopEnv(episode_days=days) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = np.ones(n, bool)
    rec = [{"state": [], "mask": [], "action": [], "t": [0.0]} for _ in seeds]
    dev = agent.device
    first = True
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(int(seeds[0]))
        while active.any():
            o = {"state": torch.from_numpy(np.stack([x["state"] for x in obs])).to(dev),
                 "mask": torch.from_numpy(np.stack([x["mask"] for x in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                if not active[i]:
                    continue
                r = rec[i]
                r["state"].append(obs[i]["state"]); r["mask"].append(obs[i]["mask"]); r["action"].append(int(acts[i]))
                nxt, info, _ = env.step(int(acts[i]))
                r["t"].append(r["t"][-1] + float(info["dt"]))
                if env.done:
                    active[i] = False
                    r["state"].append(nxt["state"]); r["mask"].append(nxt["mask"]); r["action"].append(NO_ACTION)
                else:
                    obs[i] = nxt
            first = False
    return [{"state": np.stack(r["state"]).astype(np.float32), "mask": np.stack(r["mask"]).astype(np.float32),
             "action": np.asarray(r["action"], np.int64), "t": np.asarray(r["t"])} for r in rec]


def transitions(ms):
    """(..., T, 8) machine states -> (..., T - 1, 8) breakdowns and repair ends between steps."""
    down, prev = ms[..., 1:, :] == REPAIR, ms[..., :-1, :] == REPAIR
    return down & ~prev, prev & ~down


@torch.no_grad()
def imagine_counts(agent, post, episode, starts, horizon, chunk):
    """Per start: breakdowns and repair ends in the imagined horizon (decoded states)."""
    from dreamer import COMPUTE_DTYPE
    from viz.rollout import start_latent
    out_b, out_r, per_machine = [], [], np.zeros(N_MACHINES, np.int64)
    for k in range(0, len(starts), chunk):
        idx = starts[k:k + chunk]
        stoch, deter = start_latent(post, idx)
        mask0 = torch.as_tensor(episode["mask"][idx], device=agent.device)
        with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
            feats = agent._imagine((stoch, deter), mask0, horizon + 1)[0]           # (B, H+1, F)
            dec = agent.decoder._mlp(feats)
            dec = agent.decoder._mlp_dist(dec).mode()
        ms = machine_states(dec.float().cpu().numpy())                             # (B, H+1, 8)
        b, r = transitions(ms)
        out_b.append(b.sum((1, 2)))
        out_r.append(r.sum((1, 2)))
        per_machine += b.sum((0, 1))
    return np.concatenate(out_b), np.concatenate(out_r), per_machine


def measure(logdir, ckpt, device, chunk):
    from viz.checkpoint import load_agent
    from viz.rollout import history_posterior
    cfg, agent, state = load_agent(os.path.join(ROOT, logdir), ckpt, device)
    agent.eval()
    horizon = int(cfg.model.imag_horizon)
    seeds, days = [int(s) for s in cfg.validation.seeds], int(cfg.eval.days)
    episodes = run_episodes(agent, cfg, days, seeds)
    torch.manual_seed(0)
    per_seed = []
    for seed, ep in zip(seeds, episodes):
        T = len(ep["action"]) - 1                                                  # decisions
        starts = np.flatnonzero((ep["t"][:T + 1] >= DAY_MIN) & (np.arange(T + 1) + horizon <= T))
        rb, rr = transitions(machine_states(ep["state"]))                          # (T, 8)
        cb, cr = np.cumsum(np.r_[0, rb.sum(1)]), np.cumsum(np.r_[0, rr.sum(1)])
        real_b, real_r = cb[starts + horizon] - cb[starts], cr[starts + horizon] - cr[starts]
        win = np.zeros(T, np.int64)                                                # windows holding each step
        np.add.at(win, (starts[:, None] + np.arange(horizon)[None]).ravel(), 1)
        real_pm = (rb * win[:, None]).sum(0)
        post = history_posterior(agent, ep)
        imag_b, imag_r, imag_pm = imagine_counts(agent, post, ep, starts, horizon, chunk)
        del post
        per_seed.append({"seed": seed, "decisions": int(T), "windows": int(len(starts)),
                         "real_breakdowns": int(real_b.sum()), "imagined_breakdowns": int(imag_b.sum()),
                         "real_repair_ends": int(real_r.sum()), "imagined_repair_ends": int(imag_r.sum()),
                         "real_breakdowns_by_machine": real_pm.tolist(),
                         "imagined_breakdowns_by_machine": imag_pm.tolist()})
        print(logdir, per_seed[-1], flush=True)
    del agent
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tot = {k: sum(p[k] for p in per_seed) for k in per_seed[0] if k != "seed" and not k.endswith("_machine")}
    for k in ("real_breakdowns_by_machine", "imagined_breakdowns_by_machine"):
        tot[k] = np.sum([p[k] for p in per_seed], 0).tolist()   # machines 1-8; Stations 1 and 3 hold 1-2 and 5-6
    per_k = lambda p, k: 1000.0 * p[k] / p["windows"]
    res = {"checkpoint": f"{logdir}:{ckpt}", "updates": int(state["state"]["updates"]) if "state" in state else None,
           "horizon": horizon, "seeds": seeds, "days": days, "totals": tot,
           "per_1000_windows": {k: per_k(tot, k) for k in ("real_breakdowns", "imagined_breakdowns",
                                                           "real_repair_ends", "imagined_repair_ends")},
           "imagined_over_real": {"breakdowns": tot["imagined_breakdowns"] / max(tot["real_breakdowns"], 1),
                                  "repair_ends": tot["imagined_repair_ends"] / max(tot["real_repair_ends"], 1)},
           "per_seed": [{**p, "real_breakdowns_per_1000": per_k(p, "real_breakdowns"),
                         "imagined_breakdowns_per_1000": per_k(p, "imagined_breakdowns")} for p in per_seed]}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", default=["results/r7_main:best.pt", "results/r6_main:best.pt"],
                    help="run dir:checkpoint, one per model")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "imag_breakdowns"))
    ap.add_argument("--chunk", type=int, default=4096, help="windows imagined at once")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for spec in args.runs:
        logdir, ckpt = spec.rsplit(":", 1)
        key = os.path.basename(logdir.rstrip("/"))
        summary[key] = {"label": LABEL.get(key, key), **measure(logdir.rstrip("/"), ckpt, args.device, args.chunk)}
    with open(os.path.join(args.out, "imag_breakdowns.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for key, r in summary.items():
        print(key, json.dumps(r["per_1000_windows"]), json.dumps(r["imagined_over_real"]))


if __name__ == "__main__":
    main()
