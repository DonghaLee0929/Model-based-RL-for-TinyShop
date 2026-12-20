"""Why model-based reinforcement learning has lower average tardiness than ATCS.

(a) Tardy jobs by job type (the E4 runs, results/e2_extra/final/e4_per_seed.json).
(b) At the decisions where the policy dispatches another job than ATCS would from the same state,
    the processing time of the step each would start, by station (scripts/gain_over_atcs.py, decisions.npz).
(c) Average tardiness with the policy at one station and ATCS at the other three, next to ATCS
    and the policy at all four (scripts/gain_over_atcs.py, per_seed.json).
One dot per test scenario (20, seeds 9001-9020), a diamond at the mean. CPU only.

  python -m viz.gain_over_atcs_figure [--out results/e6_why/e6_why]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from viz import style  # noqa: E402
from viz.late_jobs_figure import NAMES, POLICIES, column, strips  # noqa: E402

E4 = os.path.join(ROOT, "results", "e2_extra", "final", "e4_per_seed.json")
E6 = os.path.join(ROOT, "results", "e6_why")
SWAP = [("atcs", "None"), ("policy_at_S1", "Station 1"), ("policy_at_S2", "Station 2"),
        ("policy_at_S3", "Station 3"), ("policy_at_S4", "Station 4"), ("policy", "All four")]


def load():
    with open(E4, encoding="utf-8") as f:
        e4 = json.load(f)
    seeds = sorted(set(e4[POLICIES[0]]) & set(e4[POLICIES[1]]), key=int)
    n_type = len(e4[POLICIES[0]][seeds[0]]["late_by_type"])
    share = {p: np.column_stack([column(e4, p, seeds, lambda r, k=k: r["late_by_type"][k]) for k in range(n_type)]
                                + [column(e4, p, seeds, lambda r: r["late_share"])]) * 100 for p in POLICIES}
    types = [f"Type {k + 1}" for k in range(n_type)] + ["All"]
    z = np.load(os.path.join(E6, "decisions.npz"))
    cols = [str(c) for c in z["cols"]]
    d = {c: z["rows"][:, k] for k, c in enumerate(cols)}
    differ = d["same"] == 0
    step = {"r7": np.full((len(seeds), 4), np.nan), "atcs_best": np.full((len(seeds), 4), np.nan)}
    for i, s in enumerate(seeds):
        for st in range(4):
            m = differ & (d["seed"] == int(s)) & (d["station"] == st)
            if m.any():
                step["r7"][i, st] = d["p_pt"][m].mean()
                step["atcs_best"][i, st] = d["a_pt"][m].mean()
    per = {}                                 # per_seed.json and the per_seed_<tag>.json of parallel runs
    for fn in sorted(os.listdir(E6)):
        if fn.startswith("per_seed") and fn.endswith(".json"):
            with open(os.path.join(E6, fn), encoding="utf-8") as f:
                per.update(json.load(f))
    swap = np.array([[per[key][s]["tardy"] for s in seeds] for key, _ in SWAP])   # (config, seed)
    return seeds, types, share, step, swap


def swap_panel(ax, swap, rng_seed=0):
    """One row per configuration, top to bottom as SWAP: dots per scenario, a diamond at the mean."""
    rng = np.random.default_rng(rng_seed)   # dot jitter only
    n = len(SWAP)
    for r, ((key, _), v) in enumerate(zip(SWAP, swap)):
        y = n - 1 - r
        color = style.REAL if key == "atcs" else style.DREAM
        ax.scatter(v, y + rng.uniform(-0.16, 0.16, len(v)), s=12, color=color, alpha=0.55, linewidths=0, zorder=3)
        ax.plot([v.mean()], [y], marker="D", ms=5.5, color=style.INK, mec="white", mew=0.8, zorder=4)
    ax.set_yticks(range(n), [label for _, label in SWAP][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(left=0)
    ax.grid(axis="y", visible=False)
    ax.axhline(n - 1.5, color=style.GRID, linewidth=0.6, zorder=0)
    ax.axhline(0.5, color=style.GRID, linewidth=0.6, zorder=0)


def legend(fig, plt, color, **kw):
    handles = [plt.Line2D([], [], linestyle="none", marker="o", ms=5, color=color[p], alpha=0.8) for p in POLICIES]
    handles.append(plt.Line2D([], [], linestyle="none", marker="D", ms=5.5, color=style.INK))
    fig.legend(handles, [NAMES[p] for p in POLICIES] + ["Mean"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.8, **kw)


def panels(a, b, c, types, share, step, swap, color):
    strips(a, types, share, color)
    a.set_xlabel("Tardy jobs (%)")
    a.set_title("(a) Tardy jobs")
    strips(b, [f"Station {k + 1}" for k in range(4)], step, color)
    b.set_xlabel("Processing time of the step (min)")
    b.set_title("(b) Step started where the two differ")
    swap_panel(c, swap)
    c.set_xlabel("Average tardiness (min)")
    c.set_title("(c) Stations run by the policy")


def figure(out):
    plt = style.setup()
    color = {"r7": style.DREAM, "atcs_best": style.REAL}
    seeds, types, share, step, swap = load()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.69, 4.0))
    panels(a, b, c, types, share, step, swap, color)
    legend(fig, plt, color)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return style.save(fig, out)


def poster(w, h):
    """Poster version (viz/poster.py, slide 11): the same three panels at w x h inches."""
    plt = style.poster()
    color = {"r7": style.DREAM, "atcs_best": style.REAL}
    seeds, types, share, step, swap = load()
    # inches: left margin for the row labels, gaps before (b)'s and (c)'s labels, legend and titles on top
    left, gap_ab, gap_bc, right, top, bottom = 0.62, 0.86, 0.95, 0.12, 0.66, 0.52
    span = w - left - gap_ab - gap_bc - right
    wa, wb = span * 0.30, span * 0.36
    wc = span - wa - wb
    y0, ah = bottom / h, (h - top - bottom) / h
    fig = plt.figure(figsize=(w, h))
    a = fig.add_axes([left / w, y0, wa / w, ah])
    b = fig.add_axes([(left + wa + gap_ab) / w, y0, wb / w, ah])
    c = fig.add_axes([(left + wa + gap_ab + wb + gap_bc) / w, y0, wc / w, ah])
    panels(a, b, c, types, share, step, swap, color)
    legend(fig, plt, color, borderaxespad=0.1)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(E6, "e6_why"))
    args = ap.parse_args()
    print("saved", *figure(args.out))


if __name__ == "__main__":
    main()
