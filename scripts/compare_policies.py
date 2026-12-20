"""Every policy on the test scenarios with common random numbers, and
confidence intervals of the paired differences from the seed-to-seed variation.

Run from the project root:
  python -m scripts.compare_policies                 (evaluate what is missing, then tables and figure)
  python -m scripts.compare_policies --report-only   (tables and figure from results/e2/per_seed.json)

Each seed is one HW2 run (101 days, first daily batch dropped), the same for every policy. The
seeds are new: training used 1000 and up (r6/r7 stopped below 1520), validation 8001-8005 picked
best.pt, and seed 42 is the final evaluation, where the ATCS parameters were also tuned (HW2).
One run's HW2 SE treats its 100 daily batch means as independent; if they are correlated it is
too small (project_plan.md 4.2). Here a policy's score on one seed is one sample, and the 95%
intervals are t intervals over seeds of the paired per-seed differences.

Rules run through the env in a pool of CPU processes (at most 8, below the 16-process limit).
The two learned policies run on all seeds in one policy batch each (agent.evaluate.evaluate_policies),
with the most probable action (the final evaluation's procedure) and with sampled actions (the
validation procedure of runs before 2026-12-19, as r6's log)."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e2")
SEEDS = list(range(9001, 9021))
RULES = ["atcs_best", "atcs_default", "ws_best", "ws_default"]
MODELS = {  # key: (logdir, checkpoint, sampled actions)
    "r7": ("results/r7_main", "best.pt", False),
    "r7_sampled": ("results/r7_main", "best.pt", True),
    "r6": ("results/r6_main", "best.pt", False),
    "r6_sampled": ("results/r6_main", "best.pt", True),
}
ORDER = ["r7", "r7_sampled", "r6", "r6_sampled"] + RULES
# report names: r7 is this project's method, model-based reinforcement learning; r6 the original DreamerV3
# rules as in Kim et al. (IJPR 2023): a rule's name means its HW2-best parameters, other
# parameters are written out; HW2's weighted sum rule is named "Weighted sum"
LABEL = {"r7": "Model-based reinforcement learning", "r7_sampled": "Model-based reinforcement learning, sampled actions",
         "r6": "DreamerV3", "r6_sampled": "DreamerV3, sampled actions",
         "atcs_best": "ATCS", "atcs_default": "ATCS, k₁ = 1, k₂ = 0.1",
         "ws_best": "Weighted sum", "ws_default": "Weighted sum, w₁ = −0.3"}
FIGURE = ["r7", "atcs_best", "ws_best"]   # most probable action; rules at their validation picks (validation_ws)
FIGURE_PAIR = ("r7", "atcs_best")         # panel (b): the two per test scenario


def tick(k):
    """Panel (a)'s label for policy k: the method's long name on two lines."""
    return LABEL[k].replace("Model-based reinforcement", "Model-based\nreinforcement")
METRICS = ["tardy", "se", "tardy_all_hw2", "late_share", "late_mean_h", "wip_end",
           "done_per_day", "setup_per_day", "open_tardy_h", "decisions"]
PAIRS = [("r7", "atcs_best"), ("r7", "r6"), ("r7_sampled", "r6_sampled"), ("r6", "atcs_best")]


def _rule_job(args):
    name, seed, days = args
    from agent.evaluate import evaluate_rule
    s, _ = evaluate_rule(name, days, seed)
    return name, seed, s


def _load(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _missing(data, key, seeds):
    return [s for s in seeds if str(s) not in data.get(key, {})]


def run_rules(data, path, seeds, days, workers):
    jobs = [(name, s, days) for name in RULES for s in _missing(data, name, seeds)]
    if not jobs:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for name, seed, s in pool.imap_unordered(_rule_job, jobs):
            data.setdefault(name, {})[str(seed)] = s
            _save(path, data)
    print(f"rules: {len(jobs)} runs in {time.time() - t0:.0f} s", flush=True)


def run_models(data, path, seeds, days):
    import torch
    from agent.evaluate import evaluate_policies
    from agent.model import ShopDreamer, load_config
    loaded = {}
    for key in [k for k in ORDER if k in MODELS]:
        if not _missing(data, key, seeds):
            continue
        logdir, ckpt, sample = MODELS[key]
        if (logdir, ckpt) not in loaded:
            loaded.clear()
            torch.cuda.empty_cache()
            cfg = load_config(os.path.join(ROOT, logdir, "config.yaml"))
            agent = ShopDreamer(cfg).to(cfg.device)
            state = torch.load(os.path.join(ROOT, logdir, ckpt), map_location=cfg.device, weights_only=False)
            agent.restore(state["model"])
            agent.eval()
            loaded[(logdir, ckpt)] = (cfg, agent, state.get("state", {}).get("updates"))
        cfg, agent, updates = loaded[(logdir, ckpt)]
        t0 = time.time()
        per = evaluate_policies(agent, days, seeds, sample=sample)
        for seed, s in zip(seeds, per):
            data.setdefault(key, {})[str(seed)] = {**s, "updates": updates}
        _save(path, data)
        print(f"{key}: {len(seeds)} seeds in {time.time() - t0:.0f} s, mean tardy "
              f"{np.mean([s['tardy'] for s in per]):.2f}", flush=True)


def column(data, key, metric, seeds):
    return np.array([data[key][str(s)][metric] for s in seeds], dtype=float)


def paired(a, b):
    from scipy import stats
    d = a - b
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / np.sqrt(n)
    p = float(stats.ttest_rel(a, b).pvalue)
    return {"mean": mean, "sd": sd, "ci95": [mean - half, mean + half], "p_t": p,
            "lower_on": int((d < 0).sum()), "n": n, "rel_to_b": mean / float(b.mean())}


def report(data, seeds, out):
    keys = [k for k in ORDER if not _missing(data, k, seeds)]
    summary = {"seeds": seeds, "policies": {}, "paired": {}}
    for k in keys:
        row = {}
        for m in METRICS:
            v = column(data, k, m, seeds)
            row[m] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()),
                      "max": float(v.max())}
        # project_plan.md 4.2: one run's SE (100 daily batch means taken as independent) against
        # the actual spread of a run's mean over seeds
        row["se_check"] = {"mean_within_run_se": row["se"]["mean"], "between_seed_sd": row["tardy"]["sd"],
                           "ratio": row["tardy"]["sd"] / row["se"]["mean"]}
        summary["policies"][k] = row
    for a, b in PAIRS:
        if a in keys and b in keys:
            summary["paired"][f"{a} - {b}"] = {m: paired(column(data, a, m, seeds), column(data, b, m, seeds))
                                               for m in ("tardy", "tardy_all_hw2", "late_share", "late_mean_h")}
    _save(os.path.join(out, "summary.json"), summary)

    with open(os.path.join(out, "per_seed.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed"] + METRICS)
        for k in keys:
            for s in seeds:
                w.writerow([k, s] + [data[k][str(s)][m] for m in METRICS])

    lines = [f"Seeds {seeds[0]}-{seeds[-1]} (n={len(seeds)}), 101 days, first batch dropped. "
             "Mean over seeds (SD over seeds).", "",
             "| Policy | HW2 tardy (min/job) | tardy_all_hw2 | late share | late mean (h) | wip_end | setups/day | one-run SE (mean) | SD over seeds / SE |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = summary["policies"][k]
        lines.append(f"| {LABEL[k]} | {r['tardy']['mean']:.2f} ({r['tardy']['sd']:.2f}) | "
                     f"{r['tardy_all_hw2']['mean']:.2f} ({r['tardy_all_hw2']['sd']:.2f}) | "
                     f"{100 * r['late_share']['mean']:.1f}% | {r['late_mean_h']['mean']:.2f} | "
                     f"{r['wip_end']['mean']:.1f} | {r['setup_per_day']['mean']:.1f} | "
                     f"{r['se']['mean']:.2f} | {r['se_check']['ratio']:.2f} |")
    lines += ["", "Paired differences (first minus second), mean and 95% t interval over seeds; "
              "'lower on' counts seeds where the first is lower.", "",
              "| Pair | metric | mean diff | 95% CI | relative | lower on | p (paired t) |", "|---|---|---|---|---|---|---|"]
    for name, by in summary["paired"].items():
        for m, r in by.items():
            scale, unit = (100.0, " pp") if m == "late_share" else (1.0, "")
            lines.append(f"| {name} | {m} | {scale * r['mean']:+.2f}{unit} | "
                         f"[{scale * r['ci95'][0]:+.2f}, {scale * r['ci95'][1]:+.2f}] | "
                         f"{100 * r['rel_to_b']:+.1f}% | {r['lower_on']}/{r['n']} | {r['p_t']:.3g} |")
    lines += ["", "Per seed, HW2 tardy (min/job):", "",
              "| seed | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for s in seeds:
        lines.append(f"| {s} | " + " | ".join(f"{data[k][str(s)]['tardy']:.1f}" for k in keys) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return summary


def validation_ws(data):
    """`data` with "ws_best" replaced by the weighted sum at its validation pick, the setting with the
    lowest average tardiness on validation scenarios 8001-8005 (results/e7_baselines; the rule that
    chose our checkpoint). ATCS's validation pick is its HW2 best, so only the weighted sum changes.
    The figures draw this; per_seed.json and the tables keep the HW2-best run."""
    e7 = os.path.join(ROOT, "results", "e7_baselines")
    with open(os.path.join(e7, "summary.json"), encoding="utf-8") as f:
        ws = next(r for r in json.load(f)["rows"] if r["policy"] == "Weighted sum" and r["in_table"])
    return {**data, "ws_best": _load(os.path.join(e7, "runs.json"))["ws:" + ws["parameters"]]}


def figure(data, summary, seeds, out):
    """Left: each policy's average tardiness over the test scenarios (box + one dot per
    scenario). Right: model-based reinforcement learning and ATCS on each test scenario, sorted by ATCS."""
    import sys
    sys.path.insert(0, ROOT)
    from viz import style
    plt = style.setup()
    data = validation_ws(data)
    keys = [k for k in FIGURE if k in summary["policies"]]
    color = {k: style.DREAM if k.startswith("r7") else style.SECOND if k.startswith("r6") else style.REAL
             for k in keys}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.69, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    rng = np.random.default_rng(0)   # dot jitter only
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        v = column(data, k, "tardy", seeds)
        ax.boxplot([v], positions=[y], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": color[k], "linewidth": 1.4},
                   medianprops={"color": color[k], "linewidth": 2.0},
                   whiskerprops={"color": color[k], "linewidth": 1.2}, capprops={"color": color[k], "linewidth": 1.2})
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=12, color=color[k], alpha=0.55, linewidths=0, zorder=3)
        ax.plot([v.mean()], [y], marker="D", ms=5, color=style.INK, zorder=4)
    ax.set_yticks(range(len(keys)), [tick(k) for k in keys][::-1])
    ax.set_xlim(left=0)
    ax.set_xlabel("Average tardiness (min)")
    ax.set_title("(a) Average tardiness")
    ax.grid(axis="y", visible=False)

    a, b = FIGURE_PAIR
    va, vb = column(data, a, "tardy", seeds), column(data, b, "tardy", seeds)
    order = np.argsort(vb)                   # the scenario where ATCS does best at the bottom
    y = np.arange(len(seeds))
    bx.hlines(y, va[order], vb[order], color=style.AXIS, linewidth=1.2, zorder=1)
    bx.scatter(vb[order], y, s=30, color=color.get(b, style.REAL), zorder=3, label=LABEL[b])
    bx.scatter(va[order], y, s=30, color=color.get(a, style.DREAM), zorder=4, label=LABEL[a])
    bx.set_yticks([])
    bx.set_ylim(-0.8, len(seeds) - 0.2)
    bx.set_xlim(left=0)
    bx.set_ylabel("Test scenario")
    bx.set_xlabel("Average tardiness (min)")
    bx.set_title("(b) Each test scenario")
    bx.grid(axis="y", visible=False)
    handles, labels = bx.get_legend_handles_labels()
    bx.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False)   # our method first
    fig.tight_layout()
    return style.save(fig, os.path.join(out, "e2_multiseed"))


def poster(w, h):
    """Poster version of figure() (viz/poster.py, slide 10): the same two panels for the final
    model (results/e2_extra/final, written by scripts/compare_checkpoints.py --final), drawn at w x h inches
    with the poster's text sizes; the weighted sum at its validation pick (validation_ws)."""
    import sys
    sys.path.insert(0, ROOT)
    from viz import style
    plt = style.poster()
    final = os.path.join(ROOT, "results", "e2_extra", "final")
    data = _load(os.path.join(final, "per_seed.json"))
    with open(os.path.join(final, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    data = validation_ws(data)
    seeds = SEEDS
    keys = [k for k in FIGURE if k in summary["policies"]]
    color = {k: style.DREAM if k.startswith("r7") else style.REAL for k in keys}
    left, right, gap, top, bottom = 1.6, 0.12, 0.62, 0.32, 0.52       # inches; left holds the two-line name
    span = w - left - right - gap
    wa, wb = span * 1.25 / 2.25, span / 2.25
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([left / w, bottom / h, wa / w, (h - top - bottom) / h])
    bx = fig.add_axes([(left + wa + gap) / w, bottom / h, wb / w, (h - top - bottom) / h])

    rng = np.random.default_rng(0)   # dot jitter only
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        v = column(data, k, "tardy", seeds)
        ax.boxplot([v], positions=[y], orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": color[k], "linewidth": 1.4},
                   medianprops={"color": color[k], "linewidth": 2.0},
                   whiskerprops={"color": color[k], "linewidth": 1.2}, capprops={"color": color[k], "linewidth": 1.2})
        ax.scatter(v, y + rng.uniform(-0.18, 0.18, len(v)), s=12, color=color[k], alpha=0.55, linewidths=0, zorder=3)
        ax.plot([v.mean()], [y], marker="D", ms=5.5, color=style.INK, mec="white", mew=0.8, zorder=4)
    ax.set_yticks(range(len(keys)), [tick(k) for k in keys][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(left=0)
    ax.set_xlabel("Average tardiness (min)")
    ax.set_title("(a) Average tardiness")
    ax.grid(axis="y", visible=False)

    a, b = FIGURE_PAIR
    va, vb = column(data, a, "tardy", seeds), column(data, b, "tardy", seeds)
    order = np.argsort(vb)                   # the scenario where ATCS does best at the bottom
    y = np.arange(len(seeds))
    bx.hlines(y, va[order], vb[order], color=style.AXIS, linewidth=1.2, zorder=1)
    bx.scatter(vb[order], y, s=24, color=color.get(b, style.REAL), zorder=3, label=LABEL[b])
    bx.scatter(va[order], y, s=24, color=color.get(a, style.DREAM), zorder=4, label=LABEL[a])
    bx.set_yticks([])
    bx.set_ylim(-0.8, len(seeds) - 0.2)
    bx.set_xlim(left=0)
    bx.set_ylabel("Test scenario")
    bx.set_xlabel("Average tardiness (min)")
    bx.set_title("(b) Each test scenario")
    bx.grid(axis="y", visible=False)
    handles, labels = bx.get_legend_handles_labels()
    bx.legend(handles[::-1], labels[::-1], loc="lower right", frameon=False, handletextpad=0.3,
              borderaxespad=0.2)   # our method first
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "per_seed.json")
    data = _load(path)
    from agent.model import load_config
    days = int(load_config().eval.days)
    if not args.report_only:
        run_rules(data, path, SEEDS, days, args.workers)    # CPU pool first, before CUDA starts
        run_models(data, path, SEEDS, days)
    summary = report(data, SEEDS, args.out)
    print("saved", *figure(data, summary, SEEDS, args.out))


if __name__ == "__main__":
    main()
