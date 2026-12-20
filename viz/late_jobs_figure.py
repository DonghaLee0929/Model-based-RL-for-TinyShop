"""Tardy jobs and their tardiness by job type, model-based reinforcement learning against ATCS.

Reads results/compare_policies/behaviour_per_seed.json (scripts/behaviour_vs_atcs.py; the 20 test seeds and runs of
scripts/compare_policies.py).
One dot per seed, a diamond at the mean over seeds. (a) share of jobs late, by job type and
over all jobs; (b) mean lateness of a late job; (c) per seed, the median, 90th and 99th
percentile and the maximum lateness of its late jobs. Job types and stations are numbered
1-4 as in the HW2 handout. CPU only.

  python -m viz.late_jobs_figure [--data results/compare_policies/behaviour_per_seed.json] [--out results/compare_policies/late_jobs]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.behaviour_vs_atcs import OUT, PER_SEED  # noqa: E402
from viz import style  # noqa: E402

POLICIES = ("r7", "atcs_best")   # upper and lower row in every category
NAMES = {"r7": "Model-based reinforcement learning", "atcs_best": "ATCS"}   # r7: this project's method; ATCS k1 = 30, k2 = 1.5
OFFSET = 0.2                     # row centre, either side of the category
JITTER = 0.08                    # dot spread within a row


def column(data, key, seeds, get):
    return np.array([get(data[key][s]) for s in seeds], dtype=float)


def strips(ax, cats, values, color, labels=True):
    """values[policy] is (n_seed, n_cat); categories top to bottom, r7 above ATCS in each."""
    rng = np.random.default_rng(0)   # dot jitter only
    n = len(cats)
    for p, sign in zip(POLICIES, (1, -1)):
        v = values[p]
        for c in range(n):
            y = (n - 1 - c) + sign * OFFSET
            ax.scatter(v[:, c], y + rng.uniform(-JITTER, JITTER, len(v)), s=12, color=color[p],
                       alpha=0.55, linewidths=0, zorder=3)
            ax.plot([np.nanmean(v[:, c])], [y], marker="D", ms=5.5, color=style.INK, mec="white", mew=0.8, zorder=4)
    ax.set_yticks(range(n), cats[::-1] if labels else [""] * n)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    for c in range(1, n):
        ax.axhline(c - 0.5, color=style.GRID, linewidth=0.6, zorder=0)


def late_share(data, seeds):
    """Row labels (job types, then All) and per policy the share of jobs late (%), seeds x rows."""
    n_type = len(data[POLICIES[0]][seeds[0]]["late_by_type"])
    types = [f"Type {k + 1}" for k in range(n_type)] + ["All"]
    share = {p: np.column_stack([column(data, p, seeds, lambda r, k=k: r["late_by_type"][k]) for k in range(n_type)]
                                + [column(data, p, seeds, lambda r: r["late_share"])]) * 100 for p in POLICIES}
    return types, share


def figure(data, seeds, out):
    plt = style.setup()
    color = {"r7": style.DREAM, "atcs_best": style.REAL}
    types, share = late_share(data, seeds)
    n_type = len(types) - 1
    mean_h = {p: np.column_stack([column(data, p, seeds, lambda r, k=k: r["late_mean_h_by_type"][k])
                                  for k in range(n_type)]
                                 + [column(data, p, seeds, lambda r: r["late_mean_h"])]) for p in POLICIES}
    pct_keys = (("p50", "Median"), ("p90", "90th"), ("p99", "99th"), (None, "Max"))
    pct = {p: np.column_stack([column(data, p, seeds, (lambda r, q=q: r["late_h_pct"][q]) if q else
                                      (lambda r: r["late_h_max"])) for q, _ in pct_keys]) for p in POLICIES}

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.69, 4.0))
    strips(a, types, share, color)
    a.set_xlabel("Tardy jobs (%)")
    a.set_title("(a) Tardy jobs")
    strips(b, types, mean_h, color, labels=False)
    b.set_xlabel("Hours")
    b.set_title("(b) Average tardiness of tardy jobs")
    strips(c, [label for _, label in pct_keys], pct, color)
    c.set_xlabel("Hours")
    c.set_title("(c) Tardiness of tardy jobs")

    handles = [plt.Line2D([], [], linestyle="none", marker="o", ms=5, color=color[p], alpha=0.8) for p in POLICIES]
    handles.append(plt.Line2D([], [], linestyle="none", marker="D", ms=5.5, color=style.INK))
    fig.legend(handles, [NAMES[p] for p in POLICIES] + ["Mean"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return style.save(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(OUT, PER_SEED))
    ap.add_argument("--out", default=os.path.join(OUT, "late_jobs"))
    args = ap.parse_args()
    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    seeds = sorted(set(data[POLICIES[0]]) & set(data[POLICIES[1]]), key=int)
    print("saved", *figure(data, seeds, args.out))


if __name__ == "__main__":
    main()
