"""E5 figure: what the lower tardiness comes with (poster slide 15). Setups per day, cycle time and
jobs finished per day on each of the 20 test scenarios, model-based reinforcement learning against ATCS.

Reads results/e2_extra/final/e4_per_seed.json (scripts/e4_behaviour.py on the E2 runs of the final
model): setups_per_day_all, flow_h (cycle time: completion minus arrival of the finished jobs, hours)
and done_per_day. Each panel has one row per test scenario, sorted by ATCS, with the two policies
joined by a line, as in E2 (b). CPU only.

  python -m viz.tradeoff_figure [--data results/e2_extra/final/e4_per_seed.json]
                                [--out results/e2_extra/final/e5_tradeoffs]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from viz import style  # noqa: E402

DATA = os.path.join(ROOT, "results", "e2_extra", "final", "e4_per_seed.json")
OUT = os.path.join(ROOT, "results", "e2_extra", "final", "e5_tradeoffs")
POLICIES = ("r7", "atcs_best")
NAMES = {"r7": "Model-based reinforcement learning", "atcs_best": "ATCS"}   # r7: the final model (r7_cont)
PANELS = (("setups_per_day_all", "(a) Setups", "Setups per day"),
          ("flow_h", "(b) Cycle time", "Hours"),
          ("done_per_day", "(c) Jobs finished", "Jobs per day"))


def load(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    seeds = sorted(set(data[POLICIES[0]]) & set(data[POLICIES[1]]), key=int)
    return {key: {p: np.array([data[p][s][key] for s in seeds], dtype=float) for p in POLICIES}
            for key, _, _ in PANELS}, seeds


def panel(ax, values, title, xlabel, size, first):
    """One row per scenario, sorted by ATCS (lowest at the bottom); our method above ATCS in z."""
    a, b = values["r7"], values["atcs_best"]
    order = np.argsort(b)
    y = np.arange(len(b))
    ax.hlines(y, a[order], b[order], color=style.AXIS, linewidth=1.2, zorder=1)
    ax.scatter(b[order], y, s=size, color=style.REAL, zorder=3)
    ax.scatter(a[order], y, s=size, color=style.DREAM, zorder=4)
    ax.set_yticks([])
    ax.set_ylim(-0.8, len(b) - 0.2)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    pad = 0.08 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    if first:
        ax.set_ylabel("Test scenario")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)


def legend(fig, plt, size):
    handles = [plt.Line2D([], [], linestyle="none", marker="o", ms=size, color=c)
               for c in (style.DREAM, style.REAL)]
    fig.legend(handles, [NAMES[p] for p in POLICIES], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.8, borderaxespad=0.1, frameon=False)


def figure(values, out):
    plt = style.setup()
    fig, axes = plt.subplots(1, 3, figsize=(11.69, 4.0))
    for i, (ax, (key, title, xlabel)) in enumerate(zip(axes, PANELS)):
        panel(ax, values[key], title, xlabel, 26, i == 0)
    legend(fig, plt, 5.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return style.save(fig, out)


def poster(w, h, data_path=DATA):
    """Poster version of figure() (viz/poster.py, slide 15), drawn at w x h inches with the poster's
    text sizes."""
    plt = style.poster()
    values, _ = load(data_path)
    left, gap, right, top, bottom = 0.42, 0.42, 0.15, 0.66, 0.52          # inches; legend and titles on top
    pw = (w - left - right - 2 * gap) / 3
    fig = plt.figure(figsize=(w, h))
    for i, (key, title, xlabel) in enumerate(PANELS):
        ax = fig.add_axes([(left + i * (pw + gap)) / w, bottom / h, pw / w, (h - top - bottom) / h])
        panel(ax, values[key], title, xlabel, 22, i == 0)
    legend(fig, plt, 5.5)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    values, seeds = load(args.data)
    for key, _, _ in PANELS:
        a, b = values[key]["r7"], values[key]["atcs_best"]
        print(f"{key}: {a.mean():.3f} vs {b.mean():.3f}, higher on {int((a > b).sum())} of {len(seeds)} scenarios")
    print("saved", *figure(values, args.out))


if __name__ == "__main__":
    main()
