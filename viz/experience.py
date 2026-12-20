"""Real against imagined experience of one training run.

Real: decisions the collector took in PyDES (env_steps of the last metrics.jsonl row).
Factory-days: the sum of the collect rows' factory_days (runs since 2026-12-19); for older
runs the elapsed time of the stored episodes (<logdir>/data/ep_*.npz, every finished
episode is kept) plus the unfinished ones at the end (the remaining decisions at the mean
elapsed time per decision of the stored ones).
Imagined: every update imagines imag_horizon decisions from each of its batch_size x
batch_length real states. Factory-days: per 'train' row of metrics.jsonl, the updates
since the row before x starts x imag_horizon x imag_dt (mean predicted minutes per
imagined decision, logged by the model). The imagined decisions come in pieces of
imag_horizon decisions, each starting from a real state.

  python -m viz.experience --logdir results/r6_main
Writes <logdir>/figs/experience.{pdf,png} and experience.json. CPU only.
"""
import argparse
import glob
import json
import os

import numpy as np

from viz import style

DAY_MIN = 24 * 60


def measure(logdir, cfg):
    rows = [json.loads(l) for l in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8")]
    train = [r for r in rows if r.get("kind") == "train"]
    starts = int(cfg.batch_size) * int(cfg.batch_length)
    H = int(cfg.model.imag_horizon)
    real_decisions = int(max(r["env_steps"] for r in rows if "env_steps" in r))
    updates = int(train[-1]["updates"])

    stored, minutes, n_files = 0, 0.0, 0
    for f in sorted(glob.glob(os.path.join(logdir, "data", "ep_*.npz"))):
        with np.load(f) as z:
            dt = z["dt"]
            stored += len(dt) - 1                     # the last row closes the episode, no decision
            minutes += float(dt.sum())
            n_files += 1
    per_decision = minutes / max(stored, 1)
    real_days = (minutes + max(real_decisions - stored, 0) * per_decision) / DAY_MIN
    collect = [r for r in rows if r.get("kind") == "collect"]
    if collect and all("factory_days" in r for r in collect):    # logged since 2026-12-19
        real_days = sum(r["factory_days"] for r in collect)
        per_decision = real_days * DAY_MIN / max(sum(r["decisions"] for r in collect), 1)

    imag_decisions, imag_minutes, prev = 0, 0.0, 0
    for r in train:
        n = (int(r["updates"]) - prev) * starts * H
        imag_decisions += n
        imag_minutes += n * float(r["imag_dt"])
        prev = int(r["updates"])
    from viz.train_time import segments
    segs = segments(logdir)
    return {"updates": updates, "imagination_starts": starts, "imag_horizon": H,
            "episode_days": int(cfg.env.episode_days),
            "real_decisions": real_decisions, "real_factory_days": real_days,
            "real_minutes_per_decision": per_decision, "stored_episodes": n_files,
            "stored_decisions": stored,
            "imagined_decisions": imag_decisions, "imagined_factory_days": imag_minutes / DAY_MIN,
            "imagined_minutes_per_decision": imag_minutes / max(imag_decisions, 1),
            "piece_minutes": H * imag_minutes / max(imag_decisions, 1),
            "ratio_decisions": imag_decisions / real_decisions,
            "ratio_factory_days": imag_minutes / DAY_MIN / real_days,
            "wall_hours": sum((e - s).total_seconds() for s, e in segs) / 3600,
            "processes": [[str(s), str(e)] for s, e in segs]}


def big(n):
    """8,000,912 -> 8M; 6,451,200,000 -> 6B: millions and billions without decimals."""
    if n >= 1e9:
        return f"{n / 1e9:.0f}B"
    if n >= 1e6:
        return f"{n / 1e6:.0f}M"
    return f"{n:,.0f}"


def duration(hours):
    """12.1 -> '12.1 h'; 2,325 -> '96.9 days'."""
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:,.1f} days"


def plot(m, base, tt=None):
    """(a) real against imagined decisions (log scale); with the training time measurement
    (viz/train_time.py): (b) hours to produce the imagined decisions, in training against PyDES
    with the policy on the CPU, and (c) where the training wall time went."""
    plt = style.setup()
    n = 3 if tt else 1
    fig, axes = plt.subplots(n, 1, figsize=(9.0, 1.9 * n + 0.4), squeeze=False)
    axes = axes[:, 0]
    rows = (("Simulator", style.REAL, m["real_decisions"]), ("World model", style.DREAM, m["imagined_decisions"]))
    panels = [("(a) Decisions of experience", rows, big)]
    if tt:
        panels.append(("(b) Time to produce the imagined decisions (h)",
                       (("World model, training", style.DREAM, tt["imagination_hours"]),
                        ("PyDES, policy on CPU", style.REAL, tt["pydes_policy_cpu"]["hours"])), duration))
    for ax, (title, rws, fmt) in zip(axes, panels):
        ys = np.arange(len(rws))[::-1]
        values = [v for *_, v in rws]
        for y, (_, color, v) in zip(ys, rws):
            ax.barh(y, v, height=0.55, color=color)
            ax.annotate(fmt(v), (v, y), xytext=(4, 0), textcoords="offset points", va="center",
                        color=style.INK, fontsize=style.LABEL_PT)
        ax.set_xscale("log")
        ax.set_xlim(min(values) / 10, max(values) * 30)
        ax.set_yticks(ys, [name for name, *_ in rws])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    if tt:
        ax = axes[2]
        parts = (("world_model", "World model learning", style.REAL), ("imagination", "Imagination", style.DREAM),
                 ("policy_value", "Policy and value learning", style.SECOND), ("other", "Other", "#c9c9c9"),
                 ("validation", "Validation", style.BASELINE))
        total = sum(tt["training_hours"][k] for k, *_ in parts)
        left = 0.0
        for k, label, color in parts:
            v = tt["training_hours"][k] / total
            ax.barh(0, v, left=left, height=0.55, color=color, edgecolor="white", linewidth=1.5, label=label)
            if v >= 0.06:
                ax.text(left + v / 2, 0, f"{v:.0%}", ha="center", va="center", color="white" if k in
                        ("world_model", "imagination", "policy_value") else style.INK, fontsize=style.LABEL_PT)
            left += v
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 0.6)
        ax.set_yticks([0], [f"Training, {duration(total)}"])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
        ax.set_title("(c) Training wall time")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=5, frameon=False,
                  fontsize=style.LABEL_PT, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    return style.save(fig, base)


def main():
    from agent.model import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    cfg = load_config(os.path.join(args.logdir, "config.yaml"))
    m = measure(args.logdir, cfg)
    out = args.out or os.path.join(args.logdir, "figs")
    os.makedirs(out, exist_ok=True)
    tt_path = os.path.join(out, "train_time.json")
    tt = None
    if os.path.exists(tt_path):
        with open(tt_path, encoding="utf-8") as f:
            tt = json.load(f)
    plot(m, os.path.join(out, "experience"), tt)
    with open(os.path.join(out, "experience.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(m, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
