"""Equal-budget ablation: Ours against DreamerV3, both best.pt of a
250,000-update run (results/r7_main, results/r6_main). DreamerV3 here has the same TinyShop
additions as Ours (time to the next decision, mask, reward, observation) but no machine-event input.

(a) Breakdowns per 1,000 windows of 15 decisions, three bars: the simulator, and the imagination
    of Ours and of DreamerV3 from the same states with the policy acting as in training (viz/imag_breakdowns.py,
    results/imag_breakdowns/imag_breakdowns.json). The simulator bar is the mean of the two
    runs' real counts (36.8 and 37.0, both 37).
(b) Average tardiness on the 20 test scenarios (results/compare_policies/per_seed.json, keys r7 and r6),
    one line per scenario, sorted by DreamerV3.
(c) Extra overdue hours in the day after a breakdown, on the same 20 test scenarios
    (viz/breakdown_response.py --model results/r7_main:best.pt --out results/breakdown_250k),
    with ATCS for reference; dot: scenario, diamond: mean with 95% t-interval.

  python -m viz.ablation_figure [--out results/diagrams/ablation]
"""
import argparse
import json
import os

import numpy as np

from scripts import compare_policies
from viz import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = (("r7_main", "r7", "model", "Ours", style.DREAM),   # imag key, per_seed.json key, breakdown_response key, label, colour
          ("r6_main", "r6", "dreamerv3", "DreamerV3", style.SECOND))


def load(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def tint(x):
    from scipy import stats
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def three_bars(imag):
    """(label, breakdowns per 1,000 windows, colour): the simulator (mean of the two runs' real
    counts), then each model's imagination."""
    sim = float(np.mean([imag[k]["per_1000_windows"]["real_breakdowns"] for k, *_ in MODELS]))
    return [("Simulator", sim, style.REAL)] + [(label, imag[key]["per_1000_windows"]["imagined_breakdowns"], color)
                                               for key, _, _, label, color in MODELS]


def draw(base):
    plt = style.setup()
    imag = load("results", "imag_breakdowns", "imag_breakdowns.json")
    per_seed = load(compare_policies.OUT, "per_seed.json")
    seeds = sorted(per_seed["r7"], key=int)
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.69, 3.7), gridspec_kw={"width_ratios": [1.05, 1, 1]})

    # (a) three bars: the simulator, imagined by Ours, imagined by DreamerV3
    rows = three_bars(imag)
    y = np.arange(len(rows))[::-1]
    for yi, (label, v, color) in zip(y, rows):
        ax.barh(yi, v, height=0.55, color=color)
        ax.text(v + 0.8, yi, f"{v:.0f}", va="center", fontsize=style.LABEL_PT, color=style.INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
    ax.set_xlabel("Breakdowns per 1,000 windows")
    ax.set_title("(a) Breakdowns in 15 decisions")

    # (b) test average tardiness, one line per scenario
    va = np.array([per_seed["r7"][s]["tardy"] for s in seeds])
    vb = np.array([per_seed["r6"][s]["tardy"] for s in seeds])
    order = np.argsort(vb)
    yy = np.arange(len(seeds))
    bx.hlines(yy, va[order], vb[order], color=style.AXIS, lw=1.2, zorder=1)
    bx.scatter(vb[order], yy, s=24, color=style.SECOND, zorder=3, label="DreamerV3")
    bx.scatter(va[order], yy, s=24, color=style.DREAM, zorder=4, label="Ours")
    bx.set_yticks([])
    bx.set_ylim(-0.8, len(seeds) - 0.2)
    bx.set_xlim(left=0)
    bx.set_ylabel("Test scenario")
    bx.set_xlabel("Average tardiness (min)")
    bx.set_title("(b) Test scenarios")
    bx.grid(axis="y", visible=False)
    hd, lb = bx.get_legend_handles_labels()
    bx.legend(hd[::-1], lb[::-1], loc="lower right", fontsize=8.6, handletextpad=0.2)

    # (c) extra overdue hours after a breakdown
    runs = np.load(os.path.join(ROOT, "results", "breakdown_250k", "runs.npz"))
    from viz.breakdown_response import event_curves
    rows = [(k, label, color) for _, _, k, label, color in MODELS] + [("atcs", "ATCS", style.REAL)]
    rng = np.random.default_rng(0)
    for i, (k, label, color) in enumerate(rows):
        extra = []
        for j in range(len(seeds)):
            run = {f: runs[f"{k}_{j}_{f}"] for f in ("t", "ms", "acc")}
            extra.append(event_curves(run, None)[2].mean())
        yi = len(rows) - 1 - i
        m, lo, hi = tint(extra)
        cx.scatter(extra, yi + rng.uniform(-0.18, 0.18, len(extra)), s=12, color=color, alpha=0.5, lw=0)
        cx.plot([lo, hi], [yi + 0.32] * 2, color=color, lw=2.4, solid_capstyle="round")
        cx.plot([m], [yi + 0.32], marker="D", ms=5.5, color=style.INK)
    cx.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    cx.tick_params(axis="y", length=0)
    cx.grid(axis="y", visible=False)
    cx.set_xlim(left=0)
    cx.set_xlabel("Overdue hours, day after minus day before")
    cx.set_title("(c) Cost of a breakdown")
    fig.tight_layout(w_pad=1.2)
    return style.save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diagrams", "ablation"))
    args = ap.parse_args()
    print("saved", *draw(args.out))


if __name__ == "__main__":
    main()
