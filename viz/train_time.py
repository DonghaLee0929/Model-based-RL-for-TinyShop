"""Where the training time went, and how long PyDES would take to produce the same
imagined experience (F8).

Training wall time: the sum over the run's training processes, each from its start line in
train.log to its last metrics.jsonl row (a continued run includes its source run's processes;
time with no process running is left out). Validation is the sum of the validation rows'
wall_s; the update loop is the rest. The collector ran in its own process next to the learner; the
learner waited for it only learner_wait_share of the time (logged), so collecting the real
experience cost no wall time of its own.

One update, measured here on the GPU with the run's configuration (torch.compile and
precision as in training), on replay windows of the run (<logdir>/data):
  full update     : ShopDreamer.update, phase "joint" (the training update)
  world model     : ShopDreamer.update, phase "wm" (world-model losses only)
  imagination     : the rollout that produces the imagined experience: from the posterior of
                    every replayed decision (batch_size x batch_length starts), imag_horizon + 1
                    steps of ShopDreamer._imagine, with the heads that score it (reward,
                    elapsed time, continuation, value, slow value); compiled as one function
  policy and value: full update - world model - imagination
Each part: median of cfg.log_every timed calls after two untimed ones (compilation); the
weights change as in training, nothing is saved. The shares of the full update are applied
to the update loop's logged wall time; what the logged loop took beyond the measured full
updates (batch sampling, latents to the replay, logging) is "other".

PyDES estimate: the imagined decisions of training divided by the rate of PyDES with the
policy on the CPU (viz/speed.py --policy-cpu: collect.processes processes, one thread each),
and by the training collector's logged rate (collect.processes PyDES processes, policy batched
on the CPU in the collector process).

Run only on an idle machine (no training, no other measurement):
  python -m viz.train_time --logdir results/r7_main
Writes <logdir>/figs/train_time.json.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np


def _stamp(text):
    import datetime as dt
    return dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def process_starts(logdir, before=None):
    """Start times of the run's training processes (the '=====' lines of train.log). A
    continued run (a 'copied_from' row in metrics.jsonl) also counts the source run's
    processes that started before the copy."""
    import re
    starts = []
    path = os.path.join(logdir, "train.log")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"===== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ", line)
            if m and (before is None or _stamp(m.group(1)) < before):
                starts.append(_stamp(m.group(1)))
    for line in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("kind") == "copied_from":
            starts += process_starts(r["src"], before=_stamp(r["time"]))
    return sorted(starts)


def segments(logdir):
    """(start, end) of each training process: from its start line in train.log to its last
    row in metrics.jsonl. Time between processes (the run stopped) is not training time."""
    rows = [json.loads(l) for l in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8")]
    times = sorted(_stamp(r["time"]) for r in rows if r.get("kind") not in ("copied_from", "continue"))
    starts = process_starts(logdir) or [times[0]]
    out = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        inside = [t for t in times if t >= s and (nxt is None or t < nxt)]
        if inside:
            out.append((s, inside[-1]))
    return out


def logged_times(logdir):
    """Wall time of the run and its parts, in seconds, from metrics.jsonl and train.log."""
    rows = [json.loads(l) for l in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8")]
    segs = segments(logdir)
    wall = sum((e - s).total_seconds() for s, e in segs)
    train = [r for r in rows if r.get("kind") == "train"]
    every = train[1]["updates"] - train[0]["updates"]
    validation = sum(r["wall_s"] for r in rows if r.get("kind") == "validation")
    waits = [r["learner_wait_share"] for r in rows if r.get("kind") == "collect"
             and r.get("learner_wait_share") is not None]
    coll = [r["collector_decisions_per_s"] for r in rows if r.get("kind") == "collect"
            and r.get("collector_decisions_per_s")]
    return {"wall_s": wall, "processes": [[str(s), str(e)] for s, e in segs],
            "validation_s": validation, "update_loop_s": wall - validation,
            "updates": int(train[-1]["updates"]), "log_every": int(every),
            "learner_wait_share_median": statistics.median(waits),
            "collector_decisions_per_s_median": statistics.median(coll)}


def replay(cfg, logdir):
    """The newest batch_size stored episodes of the run."""
    from agent.collect import EpisodeBuffer, KEYS
    folder = os.path.join(logdir, "data")
    names = sorted(f for f in os.listdir(folder) if f.endswith(".npz"))[-int(cfg.batch_size):]
    buf = EpisodeBuffer(10 ** 12)
    for name in names:
        with np.load(os.path.join(folder, name)) as z:
            ep = {k: z[k] for k in KEYS if k in z.files}
        ep.setdefault("is_terminal", np.zeros(len(ep["action"]), bool))
        buf.add(ep, saved=True)
    return buf


def timed(fn, n, sync):
    """Median seconds of n calls after two untimed ones."""
    for _ in range(2):
        fn()
    secs = []
    for _ in range(n):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        secs.append(time.perf_counter() - t0)
    return statistics.median(secs), secs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    import torch
    from torch.amp import autocast
    import agent.model  # noqa: F401  (puts third_party/r2dreamer on the path)
    from viz.checkpoint import load_agent
    from dreamer import COMPUTE_DTYPE
    torch.set_float32_matmul_precision("high")      # as agent/train.py
    out = args.out or os.path.join(args.logdir, "figs")
    log = logged_times(args.logdir)

    cfg, agent, _ = load_agent(args.logdir, args.ckpt)
    agent.train()
    buf = replay(cfg, args.logdir)
    B, T, H = int(cfg.batch_size), int(cfg.batch_length), int(cfg.model.imag_horizon)
    n = int(cfg.log_every)
    sync = torch.cuda.synchronize
    sample = lambda: buf.sample(B, T, agent.device)

    batches = [sample() for _ in range(4)]
    k = [0]

    def nxt():
        k[0] += 1
        return batches[k[0] % len(batches)]

    t_joint, s_joint = timed(lambda: agent.update(nxt(), "joint"), n, sync)
    print(f"full update {t_joint * 1e3:.1f} ms", flush=True)
    t_wm, s_wm = timed(lambda: agent.update(nxt(), "wm"), n, sync)
    print(f"world model {t_wm * 1e3:.1f} ms", flush=True)

    # imagination starts: the posterior of every replayed decision, as in _actor_critic
    @torch.no_grad()
    def starts(batch):
        import torch.nn.functional as F
        with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
            data = agent._with_context(batch)
            stoch0, deter0 = agent.rssm.initial(B)
            ok = data["ctx_ok"]
            ctx_stoch = F.one_hot(data["ctx_stoch"].long(), stoch0.shape[-1]).to(stoch0.dtype)
            initial = (torch.where(ok[:, None, None], ctx_stoch, stoch0),
                       torch.where(ok[:, None], data["ctx_deter"].to(deter0.dtype), deter0))
            embed = agent.encoder(data)
            event = agent.observed_events(data) if agent.events else None
            st, de, _ = agent.rssm.observe(embed, agent.rssm_input(data["action"], event), initial,
                                           data["is_first"])
        return (st.reshape(-1, *st.shape[2:]), de.reshape(-1, *de.shape[2:]),
                data["mask"].reshape(B * T, -1))

    @torch.no_grad()
    def imagine(stoch, deter, mask):
        with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
            feat, *_ = agent._imagine((stoch, deter), mask, H + 1)
            return (agent._frozen_reward(feat).mode().sum() + agent._frozen_dt(feat).mode().sum()
                    + agent._frozen_cont(feat).mean.sum() + agent._frozen_value(feat).mode().sum()
                    + agent._frozen_slow_value(feat).mode().sum())

    imagine_c = torch.compile(imagine) if agent._compiled else imagine
    start_sets = [starts(b) for b in batches]
    j = [0]

    def run_imag():
        j[0] += 1
        return imagine_c(*start_sets[j[0] % len(start_sets)])

    t_imag, s_imag = timed(run_imag, n, sync)
    print(f"imagination {t_imag * 1e3:.1f} ms", flush=True)

    # one update in the run's log: update loop time / updates (validation excluded)
    per_update_logged = log["update_loop_s"] / log["updates"]
    t_ac = max(t_joint - t_wm - t_imag, 0.0)
    parts = {"world_model": t_wm, "imagination": t_imag, "policy_value": t_ac}
    loop = log["update_loop_s"]
    scale = min(1.0, per_update_logged / t_joint)          # measured parts as shares of a logged update
    hours = {k: v * scale * log["updates"] / 3600 for k, v in parts.items()}
    hours["other"] = max(loop / 3600 - sum(hours.values()), 0.0)
    hours["validation"] = log["validation_s"] / 3600

    with open(os.path.join(out, "experience.json"), encoding="utf-8") as f:
        exp = json.load(f)
    with open(os.path.join(out, "speed.json"), encoding="utf-8") as f:
        speed = json.load(f)
    imagined = float(exp["imagined_decisions"])
    pc = speed.get("policy_cpu")
    res = {
        "checkpoint": os.path.join(args.logdir, args.ckpt), "device": str(agent.device),
        "compiled": bool(agent._compiled), "batch_size": B, "batch_length": T,
        "imagination_starts": B * T, "imag_steps": H + 1, "timed_calls": n,
        "logged": log, "per_update_logged_s": per_update_logged,
        "measured_s": {"full_update": t_joint, "world_model": t_wm, "imagination": t_imag,
                       "policy_value": t_ac},
        "measured_spread_s": {k: [float(np.percentile(s, 10)), float(np.percentile(s, 90))]
                              for k, s in (("full_update", s_joint), ("world_model", s_wm),
                                           ("imagination", s_imag))},
        "training_hours": hours,
        "training_shares": {k: v / (log["wall_s"] / 3600) for k, v in hours.items()},
        "imagined_decisions": imagined,
        "imagination_hours": hours["imagination"],
        "pydes_policy_cpu": None if pc is None else {
            "decisions_per_s": pc["decisions_per_s"], "processes": pc["processes"],
            "hours": imagined / pc["decisions_per_s"] / 3600,
            "days": imagined / pc["decisions_per_s"] / 86400},
        "pydes_training_collector": {
            "decisions_per_s": log["collector_decisions_per_s_median"],
            "hours": imagined / log["collector_decisions_per_s_median"] / 3600,
            "days": imagined / log["collector_decisions_per_s_median"] / 86400},
    }
    if pc is not None:
        res["pydes_over_imagination"] = res["pydes_policy_cpu"]["hours"] / hours["imagination"]
    with open(os.path.join(out, "train_time.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("measured_s", "training_hours", "training_shares",
                                          "pydes_policy_cpu", "pydes_training_collector")}, indent=1))
    print("written", os.path.join(out, "train_time.json"))


if __name__ == "__main__":
    main()
