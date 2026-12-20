"""Learning curve of a training run (E3), project_plan.md 4.2, from <logdir>/metrics.jsonl.

Three panels on one axis of training updates (the agreement with ATCS, expert_agree, is kept
in the json only: ATCS is a baseline, not the right answer):
  validation  every validation.every updates and at the end: the final evaluation's procedure
              on the validation seeds (agent/runner.py validate): mean tardy_all_hw2 (HW2
              tardiness counting the unfinished overdue jobs), its range over the seeds, and the
              update kept as best.pt.
  late jobs   the same procedure: share of late jobs (late_share, agent/evaluate.py _late) over
              the job set of tardy_all_hw2, so tardy_all_hw2 (min) is about late_share x 60 x
              late_mean_h (the late jobs' mean lateness in hours, in the json). From the validation rows that log it (runs
              started after 2026-12-19 13:05), else from the checkpoints measured here.
  collection  every log_every updates: overdue hours per factory-day of the training
              simulators (accrual_hours_per_day: the policy samples its actions, episodes end
              when WIP exceeds env.wip_limit), and where episodes ended over that limit.
Reference: ATCS (k1=30, k2=1.5) on the validation seeds by the same procedure
(agent/evaluate.evaluate_rule): its tardy_all_hw2, late-job share and overdue hours per
factory-day.

How validation acts is in the 'actions' field of each row. Rows without it come from runs
before 2026-12-19, which validated with sampled actions (agent/runner.py ACTIONS); the final
evaluation takes the most probable action. --ckpts evaluates checkpoints of the run with the
current procedure on the validation seeds and marks them on the curve (r6_main kept only
best.pt and latest.pt; runs since 2026-12-19 keep snapshots/update_*.pt at every validation).
A checkpoint whose logged validation already used the current procedure is not marked on the
validation panel (the json compares the two scores). Those results and the ATCS reference are
cached in learning_curve_evals.json (by file, modification time and procedure; an entry made
before a summary key in KEYS existed is measured again), so a redraw costs nothing.

  python -m viz.learning_curve --logdir results/r6_main --ckpts best.pt latest.pt
Writes <logdir>/figs/e3_learning_curve.{pdf,png}, learning_curve.json, learning_curve_evals.json.
"""
import argparse
import glob
import json
import os

import numpy as np

from viz import style

REF_RULE = "atcs_best"
SAMPLED = "sampled"
KEYS = ("tardy_all_hw2", "late_share", "late_mean_h")   # kept from each evaluation summary, per seed and mean


def read(logdir):
    rows = [json.loads(l) for l in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8")]
    kind = lambda k: [r for r in rows if r.get("kind") == k]
    return kind("validation"), kind("collect"), kind("train")


def factory_days_per_update(logdir, collect):
    """Real factory-days collected per update: from the collect rows' factory_days (runs since
    2026-12-19) or else from the stored episodes (viz/experience.py)."""
    last = collect[-1]
    if all("factory_days" in r for r in collect):
        return sum(r["factory_days"] for r in collect) / last["updates"], last["env_steps"] / last["updates"]
    from viz.experience import measure
    from agent.model import load_config
    m = measure(logdir, load_config(os.path.join(logdir, "config.yaml")))
    return m["real_factory_days"] / m["updates"], m["real_decisions"] / m["updates"]


# ------------------------------------------------------------------ evaluations (cached)
def _load_cache(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(path, cache):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=1)
    os.replace(path + ".tmp", path)


def _current(cache, key):
    return key in cache and all(k in cache[key] for k in KEYS)


def atcs_reference(cfg, cache):
    """ATCS on the validation seeds: mean tardy_all_hw2, late-job share and lateness, and
    overdue hours per factory-day."""
    from agent.evaluate import evaluate_rule
    seeds, days = [int(s) for s in cfg.validation.seeds], int(cfg.validation.days)
    key = f"{REF_RULE}:{days}:{seeds}"
    if not _current(cache, key):
        per = []
        for s in seeds:
            summ, ep = evaluate_rule(REF_RULE, days, s)
            per.append({"seed": s, **{k: summ[k] for k in KEYS},
                        "overdue_hours_per_day": -float(np.sum(ep["reward_accrual"])) / (float(np.sum(ep["dt"])) / 1440.0)})
        cache[key] = {"rule": REF_RULE, "seeds": seeds, "days": days, "per_seed": per,
                      **{k: float(np.mean([p[k] for p in per])) for k in KEYS + ("overdue_hours_per_day",)}}
    return cache[key]


def checkpoint_evals(logdir, ckpts, cfg, cache, device=None, actions=None, cache_path=None):
    """Each checkpoint with the validation procedure on the validation seeds: the current one
    (agent/runner.py Run.ACTIONS) or `actions` = SAMPLED, the one of runs before 2026-12-19.
    With cache_path the cache is written after each new measurement."""
    import torch
    from agent.evaluate import evaluate_policies
    from agent.runner import Run
    from viz.checkpoint import load_agent
    actions = actions or Run.ACTIONS
    assert actions in (Run.ACTIONS, SAMPLED), actions
    seeds, days = [int(s) for s in cfg.validation.seeds], int(cfg.validation.days)
    out = []
    for name in ckpts:
        path = os.path.join(logdir, name)
        key = f"{name}:{os.path.getmtime(path):.0f}:{actions}:{days}:{seeds}"
        if not _current(cache, key):
            print(f"[{logdir}] {name}, {actions}", flush=True)
            _, agent, state = load_agent(logdir, name, device)
            agent.eval()
            per = evaluate_policies(agent, days, seeds, sample=actions == SAMPLED)
            cache[key] = {"ckpt": name, "updates": int(state["state"]["updates"]), "actions": actions,
                          **{k: float(np.mean([p[k] for p in per])) for k in KEYS},
                          **{f"per_seed_{k}": [p[k] for p in per] for k in KEYS},
                          "wip_end": float(np.mean([p["wip_end"] for p in per]))}
            del agent
            torch.cuda.empty_cache()
            if cache_path:
                save_cache(cache_path, cache)
        out.append(cache[key])
    return out


def copied_from(logdir):
    """(source run, update copied) of a continued run (its 'copied_from' row), else None."""
    for line in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("kind") == "copied_from":
            return r["src"], int(r["updates"])
    return None


def default_ckpts(logdir, val, upto=None):
    """The run's snapshots (up to update `upto`) whose validation row lacks the late-job keys
    (rows written before 2026-12-19 13:05), paths relative to the logdir."""
    have = {r["updates"] for r in val if r.get("late_share") is not None}
    out = []
    for p in sorted(glob.glob(os.path.join(logdir, "snapshots", "update_*.pt"))):
        u = int(os.path.basename(p)[len("update_"):-len(".pt")])
        if u not in have and (upto is None or u <= upto):
            out.append(os.path.relpath(p, logdir))
    return out


def _logged_same(val, e):
    """The logged validation row at the checkpoint's update if it used the checkpoint's procedure."""
    for r in val:
        if r["updates"] == e["updates"] and r.get("actions", SAMPLED) == e["actions"]:
            return r
    return None


def late_series(val, evals, actions):
    """Validation late-job shares by update for one procedure (`actions`): the logged rows that
    carry them, else the checkpoints measured here."""
    pts = {e["updates"]: {"updates": e["updates"], "late_share": e["late_share"], "late_mean_h": e["late_mean_h"],
                          "per_seed_late_share": e["per_seed_late_share"], "source": e["ckpt"]}
           for e in evals if e["actions"] == actions}
    for r in val:
        if "late_share" in r and r.get("actions", SAMPLED) == actions:
            pts[r["updates"]] = {"updates": r["updates"], "late_share": r["late_share"], "late_mean_h": r["late_mean_h"],
                                 "per_seed_late_share": r["per_seed_late_share"], "source": "metrics.jsonl"}
    return [pts[u] for u in sorted(pts)]


# ------------------------------------------------------------------ figure
def plot(val, collect, train, ref, evals, late, per_update, wip_limit, base):
    plt = style.setup()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1.0, 1.1]})
    fig.subplots_adjust(left=0.09, right=0.97, top=0.955, bottom=0.08, hspace=0.38)
    K = 1000.0
    ring = dict(ls="", marker="D", ms=6, mfc="white", mec=style.DREAM, mew=1.6)

    ax = axes[0]
    x = np.array([r["updates"] for r in val]) / K
    y = np.array([r["score"] for r in val])
    lo = np.array([min(r["per_seed_tardy_all_hw2"]) for r in val])
    hi = np.array([max(r["per_seed_tardy_all_hw2"]) for r in val])
    ax.fill_between(x, lo, hi, color=style.DREAM, alpha=0.15, lw=0)
    ax.plot(x, y, color=style.DREAM, lw=1.8, marker="o", ms=3.5)
    best = val[-1]["best_so_far"]
    ax.plot([best["updates"] / K], [best["score"]], marker="o", ms=11, mfc="none", mec=style.INK, mew=1.3)
    ax.axhline(ref["tardy_all_hw2"], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))
    shown = [e for e in evals if _logged_same(val, e) is None]   # the others repeat a logged point
    for e in shown:
        ax.plot([e["updates"] / K], [e["tardy_all_hw2"]], marker="D", ms=7, mfc="white",
                mec=style.DREAM, mew=1.6, zorder=6)
    ax.set_yscale("log")
    ax.set_title("(a) Validation average tardiness (min)")
    keys = [Line2D([], [], color=style.DREAM, lw=1.8, marker="o", ms=3.5), Patch(color=style.DREAM, alpha=0.15, lw=0),
            Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=style.INK, mew=1.3),
            Line2D([], [], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))]
    names = ["Policy", "Scenario range", "Selected model", "ATCS"]
    if shown:
        keys.append(Line2D([], [], **ring))
        names.append("Re-evaluated")
    ax.legend(keys, names, loc="upper right", ncol=2, fontsize=style.LABEL_PT, handlelength=2.2)
    top = max(float(hi.max()), ref["tardy_all_hw2"])
    ax.set_ylim(min(float(lo.min()), ref["tardy_all_hw2"]) / 1.6, top * 12)   # room for the legend

    ax = axes[1]
    keys, names = [], []
    if late:
        xl = np.array([p["updates"] for p in late]) / K
        ax.fill_between(xl, [min(p["per_seed_late_share"]) for p in late],
                        [max(p["per_seed_late_share"]) for p in late], color=style.DREAM, alpha=0.15, lw=0)
        ax.plot(xl, [p["late_share"] for p in late], color=style.DREAM, lw=1.8)
        logged = [p for p in late if p["source"] == "metrics.jsonl"]
        again = [p for p in late if p["source"] != "metrics.jsonl"]
        if logged:
            ax.plot([p["updates"] / K for p in logged], [p["late_share"] for p in logged],
                    ls="", color=style.DREAM, marker="o", ms=3.5)
            keys.append(Line2D([], [], color=style.DREAM, lw=1.8, marker="o", ms=3.5))
            names.append("Logged" if again else "Policy")
        if again:
            ax.plot([p["updates"] / K for p in again], [p["late_share"] for p in again], zorder=6, **ring)
            keys.append(Line2D([], [], color=style.DREAM, lw=1.8, **{**ring, "ls": "-"}))
            names.append("Re-evaluated" if logged else "Policy")
    ax.axhline(ref["late_share"], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))
    keys.append(Line2D([], [], color=style.BASELINE, lw=1.4, ls=(0, (4, 3))))
    names.append("ATCS")
    ax.set_ylim(0, 1.3)                                    # room for the legend above 100%
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("(b) Validation tardy jobs")
    ax.legend(keys, names, loc="upper right", ncol=len(keys), fontsize=style.LABEL_PT, handlelength=2.2)

    ax = axes[2]
    c = [r for r in collect if r.get("accrual_hours_per_day")]
    ax.plot(np.array([r["updates"] for r in c]) / K, [r["accrual_hours_per_day"] for r in c],
            color=style.DREAM, lw=1.2)
    ax.axhline(ref["overdue_hours_per_day"], color=style.BASELINE, lw=1.4, ls=(0, (4, 3)))
    died = [r["updates"] / K for r in collect if r.get("episodes_died")]
    ax.scatter(died, np.full(len(died), 0.05), transform=ax.get_xaxis_transform(), marker="|", s=60,
               color=style.INK2, lw=1.2, clip_on=False)
    ax.set_yscale("log")
    ax.set_title("(c) Overdue hours per simulated day in training")
    ax.legend([Line2D([], [], color=style.DREAM, lw=1.2), Line2D([], [], color=style.BASELINE, lw=1.4, ls=(0, (4, 3))),
               Line2D([], [], ls="", marker="|", ms=8, color=style.INK2, mew=1.2)],
              ["Policy", "ATCS", "WIP limit reached"],
              loc="upper right", ncol=3, fontsize=style.LABEL_PT)
    lo_c = min(min(r["accrual_hours_per_day"] for r in c), ref["overdue_hours_per_day"])
    hi_c = max(r["accrual_hours_per_day"] for r in c)
    ax.set_ylim(lo_c / 2.5, hi_c * 6)
    ax.set_xlabel("Updates (\u00d710\u00b3)")
    ax.set_xlim(0, max(r["updates"] for r in train) / K * 1.01)
    return style.save(fig, base)


def main():
    from agent.model import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpts", nargs="*", default=None,
                    help="checkpoints to evaluate with the current procedure (default: snapshots/update_*.pt, "
                         "else none); paths relative to the logdir")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    cfg = load_config(os.path.join(args.logdir, "config.yaml"))
    val, collect, train = read(args.logdir)
    out = args.out or os.path.join(args.logdir, "figs")
    os.makedirs(out, exist_ok=True)
    cache_path = os.path.join(out, "learning_curve_evals.json")
    cache = _load_cache(cache_path)
    ref = atcs_reference(cfg, cache)
    groups = [(args.logdir, args.ckpts if args.ckpts is not None else default_ckpts(args.logdir, val),
               cache, cache_path)]
    src = copied_from(args.logdir) if args.ckpts is None else None
    if src:   # a continued run: the source run's snapshots up to the copy, with the source run's cache
        src_cache_path = os.path.join(src[0], "figs", "learning_curve_evals.json")
        groups.append((src[0], default_ckpts(src[0], val, upto=src[1]), _load_cache(src_cache_path),
                       src_cache_path))
    evals = []
    for d, names, c, cp in groups:
        if names:
            evals += checkpoint_evals(d, names, cfg, c, args.device, cache_path=cp)
            save_cache(cp, c)
    evals.sort(key=lambda e: e["updates"])
    save_cache(cache_path, cache)
    from agent.runner import Run
    late = late_series(val, evals, Run.ACTIONS)
    per_update = factory_days_per_update(args.logdir, collect)
    wip_limit = cfg.env.get("wip_limit", None)
    plot(val, collect, train, ref, evals, late, per_update, wip_limit, os.path.join(out, "e3_learning_curve"))
    by_val = []
    for r in val:
        span = [c for c in collect if r["updates"] - int(cfg.validation.every) < c["updates"] <= r["updates"]]
        acc = [c["accrual_hours_per_day"] for c in span if c.get("accrual_hours_per_day")]
        by_val.append({"updates": r["updates"], "score": r["score"], "actions": r.get("actions", SAMPLED),
                       "per_seed": r["per_seed_tardy_all_hw2"], "wip_end": r["wip_end"],
                       "late_share": r.get("late_share"), "late_mean_h": r.get("late_mean_h"),
                       "collect_overdue_hours_per_day_median": float(np.median(acc)) if acc else None,
                       "episodes_finished": sum(c["episodes_finished"] for c in span),
                       "episodes_died": sum(c["episodes_died"] for c in span)})
    # a checkpoint measured again where the run validated it by the same procedure: both scores
    again = [{"ckpt": e["ckpt"], "updates": e["updates"], "logged": r["score"], "measured": e["tardy_all_hw2"]}
             for e in evals for r in [_logged_same(val, e)] if r is not None]
    summary = {"logdir": args.logdir, "best": val[-1]["best_so_far"], "final": by_val[-1],
               "atcs_reference": ref, "checkpoints": evals, "late_jobs": late, "checkpoint_vs_logged": again,
               "factory_days_per_update": per_update[0], "decisions_per_update": per_update[1],
               "validation": by_val,
               "expert_agree": {"first": train[0]["expert_agree"], "last": train[-1]["expert_agree"],
                                "min": min(r["expert_agree"] for r in train),
                                "max": max(r["expert_agree"] for r in train)}}
    with open(os.path.join(out, "learning_curve.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"best": summary["best"], "final": round(by_val[-1]["score"], 1),
                      "atcs": round(ref["tardy_all_hw2"], 1), "atcs_overdue_h_per_day": round(ref["overdue_hours_per_day"], 1),
                      "atcs_late": (round(ref["late_share"], 3), round(ref["late_mean_h"], 2)),
                      "checkpoints": [(e["ckpt"], e["updates"], round(e["tardy_all_hw2"], 1), round(e["late_share"], 3),
                                       round(e["late_mean_h"], 2)) for e in evals],
                      "largest_logged_vs_measured": max((abs(a["measured"] - a["logged"]) for a in again), default=None)},
                     indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
