"""Real against imagined experience of one training run (F8), project_plan.md 5.3.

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
Writes <logdir>/figs/f8_experience.{pdf,png} and experience.json. CPU only.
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
    """8,000,912 -> 8M; 6,451,200,000 -> 6B: millions and billions without decimals (the user's
    rule for the poster, 2026-12-20)."""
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


POSTER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r7_cont", "figs")


def _short(n):
    """1e6 -> '1M', 1e9 -> '1B': tick labels without exponents."""
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n:g}"


def poster(w, h):
    """F8 on the poster (viz/poster.py, slide 9), drawn at w x h in from experience.json and
    train_time.json: (a) decisions of experience, (b) the training wall time by part. The time to
    produce the imagined decisions is left to the full figure (user, 2026-12-20: not for this slide).
    Tick labels are plain numbers (no exponents); margins are in inches."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    plt = style.poster()
    with open(os.path.join(POSTER_DIR, "experience.json"), encoding="utf-8") as f:
        m = json.load(f)
    with open(os.path.join(POSTER_DIR, "train_time.json"), encoding="utf-8") as f:
        tt = json.load(f)
    fig = plt.figure(figsize=(w, h))
    left, right, top, title, ticks, bar2, bar1, legend = 1.3, 0.08, 0.27, 0.36, 0.24, 1.6, 0.75, 0.56
    # the height left over goes into the two bars (in proportion), not into the gap between the
    # panels (user, 2026-12-20: "(a)와 (b)의 세로 간격을 줄여"), so the legend still ends at the bottom
    spare = max(0.0, h - (top + bar2 + ticks + title + bar1 + legend))
    bar2, bar1 = bar2 + spare * bar2 / (bar2 + bar1), bar1 + spare * bar1 / (bar2 + bar1)
    aw = w - left - right
    y = h - top

    def axes(height):
        nonlocal y
        ax = fig.add_axes([left / w, (y - height) / h, aw / w, height / h])
        y -= height
        return ax

    panels = (("(a) Decisions of experience", (("Simulator", style.REAL, m["real_decisions"]),
                                               ("World model", style.DREAM, m["imagined_decisions"])),
               big, (1e6, 1e11), [10 ** k for k in range(6, 11)], _short),)
    for title_text, rws, fmt, lim, tick, tick_fmt in panels:
        ax = axes(bar2)
        ys = np.arange(len(rws))[::-1]
        for yy, (_, color, v) in zip(ys, rws):
            ax.barh(yy, v, height=0.6, color=color)
            ax.annotate(fmt(v), (v, yy), xytext=(4, 0), textcoords="offset points", va="center",
                        color=style.INK, bbox=dict(boxstyle="square,pad=0.15", facecolor="white",
                                                   edgecolor="none"))    # the grid stops at the value
        ax.set_xscale("log")
        ax.set_xlim(*lim)
        ax.xaxis.set_major_locator(FixedLocator(tick))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, f=tick_fmt: f(v) if f is _short else f(v, _)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(-0.6, len(rws) - 0.4)
        ax.set_yticks(ys, [name for name, *_ in rws])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_title(title_text, pad=5)
        y -= ticks + title
    from matplotlib.colors import to_hex, to_rgb
    light = to_hex([(c + 1) / 2 for c in to_rgb(style.DREAM)])  # the world model's colour, lighter: not the simulator's
    parts = (("world_model", "World model learning", light), ("imagination", "Imagination", style.DREAM),
             ("policy_value", "Policy and value learning", style.SECOND), ("other", "Other", "#c9c9c9"),
             ("validation", "Validation", style.BASELINE))
    total = sum(tt["training_hours"][k] for k, *_ in parts)
    ax = axes(bar1)
    x0 = 0.0
    for k, label, color in parts:
        v = tt["training_hours"][k] / total
        ax.barh(0, v, left=x0, height=1.0, color=color, edgecolor="white", linewidth=1.2)
        if v >= 0.06:
            ax.text(x0 + v / 2, 0, f"{v:.0%}", ha="center", va="center",
                    color="white" if k in ("imagination", "policy_value") else style.INK)
        x0 += v
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([0], [f"Training, {duration(total)}"])
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(NullLocator())
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("(b) Training wall time", pad=5)
    order = (0, 3, 1, 4, 2)                     # read row by row in 3 columns, as the bar runs
    ax.legend([Patch(facecolor=parts[i][2]) for i in order], [parts[i][1] for i in order], loc="upper left",
              bbox_to_anchor=(0.0, -0.12), ncol=3, frameon=False, handlelength=1.0, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.0)
    return fig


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
    plot(m, os.path.join(out, "f8_experience"), tt)
    with open(os.path.join(out, "experience.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(m, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
