"""How the shop's tardiness responds to a machine breakdown, per policy.

Runs Ours (--model, default results/r7_cont best.pt), DreamerV3 (results/r6_main
best.pt) and ATCS (k1 = 30, k2 = 1.5, the HW2 best) on the 20 E2 seeds
(scripts/compare_policies.SEEDS), eval.days each, the learned policies
with the most probable action in one batch as agent/evaluate.evaluate_policies. Per decision
it keeps the time, the machine states (viz/decode.py) and the tardiness accrued in the
interval before it (the env's reward_accrual: overdue unfinished jobs x elapsed hours).

A breakdown is a machine first seen in repair. Around each one, from one day before to one
day after (the run's first day and breakdowns closer than a day to its end are left out),
the tardiness accrued per hour is the number of overdue jobs in the shop, hour by hour
(accrual taken as even within an interval). Per breakdown, the extra overdue hours are the
accrual in the day after it minus the day before it. Per seed the breakdowns are averaged; the
figure gives the mean over seeds with a 95% t-interval, and the json the paired differences.

  python -m viz.breakdown_response --out results/breakdown
  python -m viz.breakdown_response --out results/breakdown --replot
  python -m viz.breakdown_response --model results/r7_main:best.pt --out results/breakdown_250k
The last is the equal-budget ablation: Ours and DreamerV3 both trained 250k updates.
Writes <out>/f9_breakdown_response.{pdf,png}, breakdown_response.json and runs.npz.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from viz import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DAY_H = 24.0
POLICIES = [  # key, label, colour, source; main() sets the model's source from --model
    ("model", "Ours", style.DREAM, ("results/r7_cont", "best.pt")),
    ("dreamerv3", "DreamerV3", style.SECOND, ("results/r6_main", "best.pt")),
    ("atcs", "ATCS", style.REAL, "atcs_best"),
]
E2_REF = {  # run dir -> (E2 per_seed.json holding its test runs, key there), for the decisions check
    "r7_cont": ("e2_extra", "r7_cont"), "r7_main": ("e2", "r7"), "r6_main": ("e2", "r6")}


def run_learned(logdir, ckpt, days, seeds, device=None):
    """Per run: time (h) at each decision, machine states (T, 8), accrual (h) of the interval
    ending at each decision. The batch loop of agent/evaluate.evaluate_policies."""
    import torch
    from viz.checkpoint import load_agent
    from tinyshop.env import TinyShopEnv
    from viz.decode import machine_states
    cfg, agent, _ = load_agent(os.path.join(ROOT, logdir), ckpt, device)
    agent.eval()
    envs = [TinyShopEnv(episode_days=days) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = np.ones(n, bool)
    rec = [{"t": [0.0], "ms": [machine_states(o["state"])], "acc": [0.0]} for o in obs]
    dev = agent.device
    first = True
    with torch.no_grad(), torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(int(seeds[0]))
        while active.any():
            o = {"state": torch.from_numpy(np.stack([x["state"] for x in obs])).to(dev),
                 "mask": torch.from_numpy(np.stack([x["mask"] for x in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                if active[i]:
                    nxt, info, done = env.step(int(acts[i]))
                    r = rec[i]
                    r["t"].append(r["t"][-1] + float(info["dt"]) / 60.0)
                    r["acc"].append(-float(info["reward_accrual"]))
                    r["ms"].append(machine_states(nxt["state"]))
                    if env.done:
                        active[i] = False
                    else:
                        obs[i] = nxt
            first = False
    return [{"t": np.asarray(r["t"]), "ms": np.asarray(r["ms"], np.int8), "acc": np.asarray(r["acc"])} for r in rec]


def _rule_job(args):
    name, seed, days = args
    from agent.evaluate import evaluate_rule
    from viz.decode import machine_states
    _, ep = evaluate_rule(name, days, seed)
    t = np.cumsum(ep["dt"]) / 60.0
    return seed, {"t": t - t[0], "ms": machine_states(ep["state"]).astype(np.int8),
                  "acc": -ep["reward_accrual"].astype(np.float64)}


def run_rule(name, days, seeds, workers):
    with mp.get_context("spawn").Pool(min(workers, len(seeds))) as pool:
        got = dict(pool.map(_rule_job, [(name, s, days) for s in seeds]))
    return [got[s] for s in seeds]


def event_curves(run, days):
    """Breakdowns of one run: (n, 2*DAY_H) overdue jobs per hour from -1 day to +1 day, the
    station of each, and the extra overdue hours of each."""
    from viz.decode import REPAIR
    t, ms, acc = run["t"], run["ms"], run["acc"]
    cum = np.cumsum(acc)                                    # accrued by each decision
    starts = [(j, k) for j in range(1, len(t)) for k in range(ms.shape[1])
              if ms[j, k] == REPAIR and ms[j - 1, k] != REPAIR]
    edges = np.arange(-DAY_H, DAY_H + 1.0)
    curves, stations, extra = [], [], []
    for j, k in starts:
        te = t[j]
        if te - DAY_H < DAY_H or te + DAY_H > t[-1]:        # skip the first day and the end
            continue
        a = np.interp(te + edges, t, cum)
        per_h = np.diff(a)                                  # overdue hours per hour = overdue jobs
        curves.append(per_h)
        stations.append(k // 2)
        extra.append(per_h[int(DAY_H):].sum() - per_h[:int(DAY_H)].sum())
    return np.asarray(curves), np.asarray(stations), np.asarray(extra)


def analyse(runs, seeds, days):
    out = {}
    for key, *_ in POLICIES:
        per_seed_curve, per_seed_extra, n_events, by_station = [], [], [], {}
        for run in runs[key]:
            c, st, ex = event_curves(run, days)
            per_seed_curve.append(c.mean(0))
            per_seed_extra.append(ex.mean())
            n_events.append(len(c))
            for s in np.unique(st):
                by_station.setdefault(int(s), []).append(ex[st == s].mean())
        out[key] = {"curve": np.asarray(per_seed_curve), "extra": np.asarray(per_seed_extra),
                    "events": np.asarray(n_events), "by_station": {s: np.asarray(v) for s, v in by_station.items()}}
    return out


def tint(x):
    from scipy import stats
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def plot(res, base):
    plt = style.setup()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    hours = np.arange(-DAY_H, DAY_H) + 0.5
    for key, label, color, _ in POLICIES:
        c = res[key]["curve"]
        m = c.mean(0)
        lo, hi = np.transpose([tint(c[:, i])[1:] for i in range(c.shape[1])])
        ax.fill_between(hours, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(hours, m, color=color, lw=2.0, label=label)
    ax.axvline(0, color=style.INK, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(-DAY_H, DAY_H)
    ax.set_xticks(np.arange(-DAY_H, DAY_H + 1, 6))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Hours from the breakdown")
    ax.set_title("(a) Overdue jobs in the shop")
    ax.legend(loc="upper left", frameon=False)
    rng = np.random.default_rng(0)                          # dot jitter only
    for i, (key, label, color, _) in enumerate(POLICIES):
        y = len(POLICIES) - 1 - i
        v = res[key]["extra"]
        m, lo, hi = tint(v)
        bx.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=14, color=color, alpha=0.5, lw=0)
        bx.plot([lo, hi], [y + 0.32] * 2, color=color, lw=2.4, solid_capstyle="round")
        bx.plot([m], [y + 0.32], marker="D", ms=6, color=style.INK)
    bx.axvline(0, color=style.AXIS, lw=1.0)
    bx.set_yticks(range(len(POLICIES)), [label for _, label, *_ in POLICIES][::-1])
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("Overdue hours")
    bx.set_title("(b) Extra overdue hours per breakdown")
    fig.tight_layout()
    return style.save(fig, base)


def main():
    from agent.model import load_config
    import importlib.util
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "breakdown"))
    ap.add_argument("--model", default="results/r7_cont:best.pt", help="Ours: run dir:checkpoint")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    logdir, ckpt = args.model.rsplit(":", 1)
    POLICIES[0] = POLICIES[0][:3] + ((logdir.rstrip("/"), ckpt),)
    os.makedirs(args.out, exist_ok=True)
    spec = importlib.util.spec_from_file_location("e2", os.path.join(ROOT, "scripts", "compare_policies.py"))
    e2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2)
    seeds, days = list(e2.SEEDS), int(load_config().eval.days)
    path = os.path.join(args.out, "runs.npz")
    if args.replot:
        z = np.load(path)
        if "model_source" in z:                             # the source the runs were made with
            POLICIES[0] = POLICIES[0][:3] + (tuple(str(z["model_source"]).rsplit(":", 1)),)
        runs = {key: [{f: z[f"{key}_{i}_{f}"] for f in ("t", "ms", "acc")} for i in range(len(seeds))]
                for key, *_ in POLICIES}
    else:
        runs = {"atcs": run_rule("atcs_best", days, seeds, args.workers)}      # CPU pool before CUDA
        for key, _, _, src in POLICIES:
            if key != "atcs":
                runs[key] = run_learned(src[0], src[1], days, seeds, args.device)
        np.savez_compressed(path, model_source=np.asarray(f"{logdir}:{ckpt}"),
                            **{f"{key}_{i}_{f}": r[f] for key, rs in runs.items()
                               for i, r in enumerate(rs) for f in ("t", "ms", "acc")})
    # check: decisions per run as in E2 (results/e2/per_seed.json, e2_extra for r7_cont)
    per_seed = {d: e2._load(os.path.join(ROOT, "results", d, "per_seed.json")) for d in ("e2", "e2_extra")}
    ref = {"atcs": per_seed["e2"].get("atcs_best", {})}
    for key, _, _, src in POLICIES:
        if key != "atcs":
            d, k = E2_REF.get(os.path.basename(src[0]), (None, None)) if src[1] == "best.pt" else (None, None)
            ref[key] = per_seed[d].get(k, {}) if d else {}
    check = {key: int(max(abs((len(r["t"]) - 1) - ref[key][str(s)]["decisions"]) for s, r in zip(seeds, runs[key])))
             if ref[key] else None for key, *_ in POLICIES}
    res = analyse(runs, seeds, days)
    pdf, png = plot(res, os.path.join(args.out, "f9_breakdown_response"))
    summary = {"seeds": seeds, "days": days, "window_h": [-DAY_H, DAY_H],
               "sources": {key: (f"{src[0]}:{src[1]}" if key != "atcs" else src) for key, _, _, src in POLICIES},
               "decisions_vs_e2_max_abs_diff": check, "policies": {}, "paired_extra": {}}
    for key, label, *_ in POLICIES:
        r = res[key]
        m, lo, hi = tint(r["extra"])
        summary["policies"][key] = {
            "label": label, "breakdowns": int(r["events"].sum()), "per_seed_breakdowns_mean": float(r["events"].mean()),
            "extra_overdue_h": {"mean": m, "ci95": [lo, hi]},
            "overdue_jobs_day_before": float(r["curve"][:, :int(DAY_H)].mean()),
            "overdue_jobs_day_after": float(r["curve"][:, int(DAY_H):].mean()),
            "peak_overdue_jobs": float(r["curve"].mean(0).max()),
            "peak_hour": float(np.argmax(r["curve"].mean(0)) - DAY_H + 0.5),
            "extra_overdue_h_by_station": {f"station {s + 1}": dict(zip(("mean", "lo", "hi"), tint(v)))
                                           for s, v in sorted(r["by_station"].items())}}
    for a, b in (("model", "atcs"), ("model", "dreamerv3")):
        summary["paired_extra"][f"{a} - {b}"] = e2.paired(res[a]["extra"], res[b]["extra"])
    summary["pdf"], summary["png"] = pdf, png
    with open(os.path.join(args.out, "breakdown_response.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
