"""Validation curves of several training runs on one procedure (E3 comparison).

A run logs its validation with one procedure (agent/runner.py ACTIONS: sampled actions before
2026-12-19, the most probable action since), so the logged curves of two runs compare only
where they share it. For each procedure, the checkpoints of a run at updates where the log has
no row of that procedure (and, for the current procedure, none with the late-job share) are
measured here with agent/evaluate.evaluate_policies through viz/learning_curve.checkpoint_evals:
snapshots/update_*.pt where the run keeps them, else best.pt and latest.pt. The measurements
share each run's <logdir>/figs/learning_curve_evals.json with viz/learning_curve.py, so neither
measures a checkpoint twice.

Three panels on one axis of training updates, all on the validation seeds:
  sampled actions        mean tardy_all_hw2 (HW2 tardiness counting unfinished jobs, min)
  most probable action   mean tardy_all_hw2
  most probable action   share of late jobs (agent/evaluate.py _late)
Dots are logged validations, diamonds checkpoints measured here. Reference: ATCS (k1=30,
k2=1.5) on the same seeds; it samples nothing, so it is the same line for both procedures.

  python -m viz.learning_compare --runs results/r7_main results/r6_main --labels r7 "r6 (DreamerV3)" --out results/compare
Writes <out>/e3_compare.{pdf,png} and e3_compare.json.
"""
import argparse
import glob
import json
import os

import numpy as np

from viz import style
from viz import learning_curve as lc

COLORS = (style.DREAM, style.SECOND, style.REAL)   # runs in the order given
LOGGED = "metrics.jsonl"


def checkpoints(logdir, val):
    """(file, update) of a run's checkpoints: its snapshots, else best.pt and latest.pt with
    their updates from the log (the best row, and the last validation, which ends a run)."""
    snaps = sorted(glob.glob(os.path.join(logdir, "snapshots", "update_*.pt")))
    if snaps:
        return [(os.path.relpath(p, logdir), int(os.path.basename(p)[len("update_"):-len(".pt")])) for p in snaps]
    out = []
    if os.path.exists(os.path.join(logdir, "best.pt")):
        out.append(("best.pt", int(val[-1]["best_so_far"]["updates"])))
    if os.path.exists(os.path.join(logdir, "latest.pt")):
        out.append(("latest.pt", int(val[-1]["updates"])))
    return out


def series(run, actions, need_late, cache, device, cache_path):
    """One run's validation points of one procedure, by update: the logged rows of that procedure,
    and the checkpoints measured where there is no such row (or, need_late, none with the
    late-job share). Each value records where it came from."""
    logged = {r["updates"]: r for r in run["val"] if r.get("actions", lc.SAMPLED) == actions}
    todo = [name for name, u in checkpoints(run["logdir"], run["val"])
            if u not in logged or (need_late and "late_share" not in logged[u])]
    evals = lc.checkpoint_evals(run["logdir"], todo, run["cfg"], cache, device, actions, cache_path) if todo else []
    pts = {u: {"updates": u, "tardy_all_hw2": r["score"], "tardy_src": LOGGED,
               "late_share": r.get("late_share"), "late_src": LOGGED if "late_share" in r else None}
           for u, r in logged.items()}
    for e in evals:
        p = pts.setdefault(e["updates"], {"updates": e["updates"], "tardy_all_hw2": e["tardy_all_hw2"],
                                          "tardy_src": e["ckpt"]})
        p.update(late_share=e["late_share"], late_mean_h=e["late_mean_h"], late_src=e["ckpt"])
        if p["tardy_src"] == LOGGED:
            p["tardy_measured"] = e["tardy_all_hw2"]   # the same procedure measured again
    return [pts[u] for u in sorted(pts)]


def plot(runs, curves, ref, actions, base):
    plt = style.setup()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.4), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.2, 1.0]})
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.075, hspace=0.4)
    K = 1000.0
    panels = [(lc.SAMPLED, "tardy_all_hw2", "(a) Tardiness, sampled action (min)"),
              (actions, "tardy_all_hw2", "(b) Tardiness, most probable action (min)"),
              (actions, "late_share", "(c) Late share, most probable action")]
    for ax, (act, key, title) in zip(axes, panels):
        src = "tardy_src" if key == "tardy_all_hw2" else "late_src"
        for run, color in zip(runs, COLORS):
            pts = [p for p in curves[run["label"]][act] if p.get(key) is not None]
            if not pts:
                continue
            ax.plot([p["updates"] / K for p in pts], [p[key] for p in pts], color=color, lw=1.6)
            dots = [p for p in pts if p[src] == LOGGED]
            again = [p for p in pts if p[src] != LOGGED]
            ax.plot([p["updates"] / K for p in dots], [p[key] for p in dots], ls="", marker="o", ms=3.5, color=color)
            ax.plot([p["updates"] / K for p in again], [p[key] for p in again], ls="", marker="D", ms=5.5,
                    mfc="white", mec=color, mew=1.4, zorder=6)
        ax.axhline(ref[key], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))
        ax.set_title(title)
    vals = [p["tardy_all_hw2"] for c in curves.values() for a in c.values() for p in a] + [ref["tardy_all_hw2"]]
    for ax in axes[:2]:                                   # one scale for both procedures
        ax.set_yscale("log")
        ax.set_ylim(min(vals) / 1.5, max(vals) * 1.5)
    ax = axes[2]
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Updates (\u00d710\u00b3)")
    ax.set_xlim(0, max(p["updates"] for c in curves.values() for a in c.values() for p in a) / K * 1.02)
    keys = [Line2D([], [], color=c, lw=1.6) for _, c in zip(runs, COLORS)]
    names = [r["label"] for r in runs]
    keys += [Line2D([], [], ls="", marker="o", ms=3.5, color=style.INK2),
             Line2D([], [], ls="", marker="D", ms=5.5, mfc="white", mec=style.INK2, mew=1.4),
             Line2D([], [], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))]
    names += ["Logged", "Re-evaluated", "ATCS (tuned)"]
    fig.legend(keys, names, loc="upper center", ncol=3, fontsize=style.LABEL_PT, frameon=False,
               bbox_to_anchor=(0.53, 0.995))
    return style.save(fig, base)


def main():
    from agent.model import load_config
    from agent.runner import Run
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="logdirs; the first is drawn in the learned-policy colour")
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    assert len(args.runs) == len(args.labels) <= len(COLORS), "one label per run, at most three runs"
    runs = []
    for logdir, label in zip(args.runs, args.labels):
        cfg = load_config(os.path.join(logdir, "config.yaml"))
        val, _, _ = lc.read(logdir)
        runs.append({"logdir": logdir, "label": label, "cfg": cfg, "val": val})
    proc = {(tuple(int(s) for s in r["cfg"].validation.seeds), int(r["cfg"].validation.days)) for r in runs}
    assert len(proc) == 1, f"the runs validate on different seeds or days: {proc}"
    curves, ref = {}, None
    for run in runs:
        figs = os.path.join(run["logdir"], "figs")
        os.makedirs(figs, exist_ok=True)
        cache_path = os.path.join(figs, "learning_curve_evals.json")
        cache = lc._load_cache(cache_path)
        curves[run["label"]] = {a: series(run, a, a == Run.ACTIONS, cache, args.device, cache_path)
                                for a in (lc.SAMPLED, Run.ACTIONS)}
        if ref is None:
            ref = lc.atcs_reference(run["cfg"], cache)
        lc.save_cache(cache_path, cache)
    os.makedirs(args.out, exist_ok=True)
    plot(runs, curves, ref, Run.ACTIONS, os.path.join(args.out, "e3_compare"))
    again = [(label, a, p["updates"], p["tardy_all_hw2"], p["tardy_measured"])
             for label, c in curves.items() for a, pts in c.items() for p in pts if "tardy_measured" in p]
    summary = {"runs": [{"logdir": r["logdir"], "label": r["label"]} for r in runs],
               "seeds": list(next(iter(proc))[0]), "days": next(iter(proc))[1],
               "atcs_reference": ref, "curves": curves,
               "logged_vs_measured": [{"run": l, "actions": a, "updates": u, "logged": x, "measured": y}
                                      for l, a, u, x, y in again]}
    with open(os.path.join(args.out, "e3_compare.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for label, c in curves.items():
        for a, pts in c.items():
            print(f"{label}, {a}: " + ", ".join(f"{p['updates'] // 1000}k {p['tardy_all_hw2']:.1f}" for p in pts))
    print("largest |logged - measured|:", max((abs(y - x) for *_, x, y in again), default=None))
    print("written", args.out)


if __name__ == "__main__":
    main()
