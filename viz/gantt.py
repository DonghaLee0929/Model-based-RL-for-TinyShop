"""Real factory (PyDES) vs dream (world model): Gantt chart of the eight machines.

The model observes a PyDES trajectory from its first decision up to the cut, as the
agent does while acting (viz/rollout.py), then predicts the next `horizon` decisions
from the actions alone (open loop, the same actions the real shop received). The
horizon defaults to the imagination horizon of training, cfg.model.imag_horizon (15):
the policy learns only from predictions up to that many decisions ahead of a real
state (viz/violation_rates.py). The
figure shows the last `context` observed decisions before the cut. The figure has
two panels on one time axis: the real shop (PyDES) on top, the dream below. Both are
read from observations with viz/decode.py. The dream panel runs on the model's own
clock (sum of predicted elapsed times), so a timing error shows as a horizontal shift.

The dream is not guaranteed to be possible in the real shop. viz/feasibility.py
tests it against the shop's constraints. Intervals that break one are hatched, one
pattern per constraint category (dispatching, processing time, setup, breakdown),
and a dispatch event that could not be carried out in the dream (machine not idle,
or job not in the waiting queue) is an x. The types are counted in the json.

Windows (`--window`):
  breakdown : a breakdown starts in the predicted part and the dream predicts it. Every
              real breakdown of the trajectory is cut 1 .. horizon decisions before it and
              dreamed N_DREAMS times (viz/dream_band.py); a dream predicts it when the same
              machine enters repair in the predicted part. The json gives that share over all
              cuts and dreams, and the share of dreams that break a breakable machine whose
              real counterpart does not break (false alarm). The figure is the cut whose dreams
              predict it most often, drawn with the first dream seed that predicts it at the
              smallest timing error, the highest state match deciding among equals
  observed  : a breakdown starts in the observed part; the dream must carry the
              repair on and end it (chosen on the real trajectory only)
  predicted : a breakdown starts in the predicted part (chosen on the real trajectory only)

Run from the project root:
  python -m viz.gantt --logdir results/run --window observed
  python -m viz.gantt --logdir results/run --window predicted --traj atcs_best
Writes <logdir>/figs/gantt_<window>.{pdf,png,npz,json} unless --out is given.
"""
import argparse
import json
import os

import numpy as np
import torch

from viz.decode import (WORK, SETUP, REPAIR, N_MACHINES, machine_states, machine_label,
                        machine_timeline, asking_station)
from viz import feasibility

# Colours: slots of the dataviz reference palette, checked with its validator
# (all pairs pass the colour-blind and normal-vision floors on white). Setup yellow
# is below 3:1 against white, so the legend names every state.
STATE_STYLE = {WORK: ("Processing", "#257de0"),
               SETUP: ("Setup", "#f2a600"),
               REPAIR: ("Repair", "#ec4647")}
IDLE_TRACK = "#efefef"
INK, INK2, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f5f5f5"
# Infeasible intervals: one pattern per constraint category of viz/feasibility. An
# infeasible dispatch event (an instant) is an x, in the dispatching category.
VIOLATION_STYLE = {"dispatching": ("Dispatching", "////"),
                   "processing_time": ("Processing time", "\\\\\\\\"),
                   "setup": ("Setup", "...."),
                   "breakdown": ("Breakdown", "++++")}


# ------------------------------------------------------------------ data
@torch.no_grad()
def dream_window(agent, episode, start, context, horizon, dream_seed=0, post=None):
    """Real and dreamed states and clocks for decisions start .. start+context+horizon-1.
    The dream starts from the posterior filtered over the whole trajectory up to the cut
    (viz/rollout.py), as the agent's latent was while acting. post: that posterior, computed
    once (history_posterior); then dream_seed seeds the dream alone."""
    from agent.evaluate import window_batch
    from viz.rollout import history_posterior, start_latent, open_loop_from
    length = context + horizon
    assert 1 <= start and start + length <= len(episode["action"]), "window outside the trajectory"
    torch.manual_seed(dream_seed)  # posterior and prior are sampled, so fix the draw
    data = window_batch(episode, [start], length, agent.device)
    if post is None:
        post = history_posterior(agent, episode)
    pred = open_loop_from(agent, start_latent(post, [start + context - 1]), data["action"][:, context:])
    idx = start + np.arange(length)
    real_states = episode["state"][idx].astype(np.float32)
    # dt[j] = minutes from decision j-1 to decision j
    t_real = np.concatenate([[0.0], np.cumsum(episode["dt"][idx][1:])]).astype(np.float64)
    pred_dt = np.clip(pred["dt"][0, :, 0].float().cpu().numpy(), 0.0, None)
    t_dream = t_real.copy()
    for j in range(context, length):
        t_dream[j] = t_dream[j - 1] + pred_dt[j - context]
    dream_states = real_states.copy()
    dream_states[context:] = pred["state"][0].float().cpu().numpy()
    return {"start": int(start), "context": int(context), "horizon": int(horizon),
            "t_real": t_real, "t_dream": t_dream,
            "real_states": real_states, "dream_states": dream_states,
            "real_masks": episode["mask"][idx].astype(np.float32),  # the action masks, as the states
            "dream_masks": pred["mask"][0].float().cpu().numpy(),   # predicted decisions only
            "actions": episode["action"][idx].astype(np.int64),     # the real decisions, fed to both
            "stations": asking_station(real_states).astype(np.int64)}


def pick_start(episode, context, horizon, window="predicted", stride=4):
    """First decision of a window with a breakdown where `window` says (see module doc)."""
    st = machine_states(episode["state"])
    length = context + horizon
    best, best_score = None, -1.0
    for s in range(1, len(st) - length + 1, stride):
        obs, fut = st[s:s + context], st[s + context - 1:s + length]
        starts_obs = ((obs[1:] == REPAIR) & (obs[:-1] != REPAIR)).any(0) & (obs[-1] == REPAIR)
        starts_fut = (fut[1:] == REPAIR) & (fut[:-1] != REPAIR)
        ends_fut = ((fut[1:] != REPAIR) & (fut[:-1] == REPAIR)).any(0)
        activity = (fut[1:] != fut[:-1]).mean() + (fut == SETUP).any()
        if window == "observed":
            if not starts_obs.any():
                continue
            score = 2.0 * (starts_obs & ends_fut).any() + activity
        else:
            if not starts_fut.any():
                continue
            first = np.flatnonzero(starts_fut.any(1))[0]
            score = 2.0 * (1.0 - first / horizon) + activity   # early enough to see the repair
        if score > best_score:
            best, best_score = s, score
    if best is None:
        raise ValueError(f"no window with a breakdown starting in the {window} part; "
                         "use a longer trajectory (--days)")
    return best


def breakdown_starts(st, cut=None):
    """st: (..., H, 8) machine states (viz/decode.machine_states). (..., H, 8) bool: the machine
    enters repair at that step. cut (..., 8): the states before the first step (without it the
    first step cannot start one)."""
    first = cut[..., None, :] if cut is not None else st[..., :1, :]
    prev = np.concatenate([first, st[..., :-1, :]], -2)
    return (st == REPAIR) & (prev != REPAIR)


@torch.no_grad()
def breakdown_search(agent, episode, context, horizon, n_dreams, post, chunk=1024):
    """Dream every cut 1 .. horizon decisions before each real breakdown n_dreams times.
    Returns (candidates, summary): per cut its window start, machine, offset j (the
    breakdown is predicted decision j), the share of dreams that put the machine into repair
    in the predicted part, and their mean timing error in decisions."""
    from agent.evaluate import window_batch
    from viz.rollout import start_latent, open_loop_from
    st = machine_states(episode["state"])
    T = len(st)
    length = context + horizon
    breakable = np.flatnonzero((st == REPAIR).any(0))
    starts = [(t, k) for t in range(1, T) for k in breakable if st[t, k] == REPAIR and st[t - 1, k] != REPAIR]
    cand = [(t - j - context + 1, k, j) for t, k in starts for j in range(1, horizon + 1)
            if t - j - context + 1 >= 1 and t - j - context + 1 + length <= T]
    jobs = [(c, d) for c in range(len(cand)) for d in range(n_dreams)]
    hit = np.zeros((len(cand), n_dreams), bool)
    err = np.full((len(cand), n_dreams), np.nan)
    false_alarm, others = 0, 0
    for a in range(0, len(jobs), chunk):
        part = jobs[a:a + chunk]
        s0 = [cand[c][0] for c, _ in part]
        data = window_batch(episode, s0, length, agent.device)
        pred = open_loop_from(agent, start_latent(post, [s + context - 1 for s in s0]), data["action"][:, context:])
        dream = machine_states(pred["state"].float().cpu().numpy())                  # (B, H, 8)
        cut = np.stack([st[s + context - 1] for s in s0])                             # (B, 8)
        dstart = breakdown_starts(dream, cut)                                         # (B, H, 8)
        for b, (c, d) in enumerate(part):
            s, k, j = cand[c]
            steps = np.flatnonzero(dstart[b, :, k])
            if len(steps):
                hit[c, d] = True
                err[c, d] = np.abs(steps - (j - 1)).min()
            real = breakdown_starts(st[s + context:s + length], st[s + context - 1]).any(0)
            for m in breakable:
                if m != k and not real[m]:
                    others += 1
                    false_alarm += bool(dstart[b, :, m].any())
    rows = [{"start": s, "machine": int(k), "offset": int(j), "hit_share": float(hit[c].mean()),
             "timing_error": float(np.nanmean(err[c])) if hit[c].any() else None}
            for c, (s, k, j) in enumerate(cand)]
    by_offset = [float(hit[[c for c, x in enumerate(cand) if x[2] == j]].mean()) for j in range(1, horizon + 1)]
    summary = {"breakdowns": len(starts), "cuts": len(cand), "dreams_per_cut": n_dreams,
               "predicted_share": float(hit.mean()), "predicted_share_by_offset": by_offset,
               "timing_error_mean": float(np.nanmean(err)) if hit.any() else None,
               "false_alarm_share": false_alarm / max(others, 1),
               "breakable_machines": [int(m) for m in breakable]}
    return rows, summary


def state_agreement(win):
    """Share of (decision, machine) pairs in the predicted part where the dream has the
    real state, and the same share for the persistence baseline (no machine changes)."""
    c = win["context"]
    real = machine_states(win["real_states"][c:])
    dream = machine_states(win["dream_states"][c:])
    persist = np.broadcast_to(machine_states(win["real_states"][c - 1]), real.shape)
    return float((dream == real).mean()), float((persist == real).mean())


def violations(win, row):
    """Rule violations of the 'real' or 'dream' row in the predicted part (viz/feasibility.py)."""
    t = win["t_dream"] if row == "dream" else win["t_real"]
    states = win["dream_states"] if row == "dream" else win["real_states"]
    return feasibility.check(t, states, win["actions"], win["stations"], win["real_states"],
                             j0=1, report_from=win["context"])


def _group_spans(viol, k, min_width):
    """Infeasible spans of machine k in hours: [(t0, t1, categories)], consecutive intervals
    with the same categories merged. Several categories on one span are drawn as stacked
    bands."""
    by_j = {}
    for v in viol:
        if v["machine"] == k and v["t1"] > v["t0"]:
            entry = by_j.setdefault(v["j"], [v["t0"] / 60, v["t1"] / 60, set()])
            entry[2].add(v["category"])
    out = []
    for j in sorted(by_j):
        a, b, groups = by_j[j]
        groups = tuple(g for g in feasibility.CATEGORIES if g in groups)
        if out and out[-1][2] == groups and abs(out[-1][1] - a) < 1e-9:
            out[-1][1] = b
        else:
            out.append([a, b, groups])
    return [(a, max(b, a + min_width), g) for a, b, g in out]


def _hours(runs):
    return [[(a / 60.0, b / 60.0, s) for a, b, s in machine] for machine in runs]


# ------------------------------------------------------------------ plot
CONTEXT_SHARE = 0.25   # share of the time axis given to the context (user, 2026-12-20: 25% / 75%)
# Size and text of the full figure (F1 and the Gantt video); poster() passes its own.
GANTT_LAYOUT = {"figsize": (11.0, 7.4), "font": 9.5, "panel_font": 11.5,
                "adjust": dict(left=0.06, right=0.95, top=0.875, bottom=0.075, hspace=0.24),
                "legend_anchor": (0.95, 0.925), "panel_offset": (-22, 7), "station": "S{}"}


def plot_gantt(win, out, viol=None, title=None, note=None, context_share=CONTEXT_SHARE):
    """Two panels on one time axis: real shop on top, dream below. Text is kept to labels.
    viol: {'real': [...], 'dream': [...]} from violations()."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes, _ = draw_gantt(win, viol, title, note, context_share)
    base = os.path.splitext(out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=200)
    plt.close(fig)
    return base + ".pdf", base + ".png"


def draw_gantt(win, viol=None, title=None, note=None, context_share=CONTEXT_SHARE, layout=None):
    """The figure of plot_gantt: (fig, axes, info). The time axis shows the last part of the
    context and the whole prediction, the context taking `context_share` of its width; hours
    are counted from the cut (0). info: x range, cut time and clocks in hours. layout: entries
    of GANTT_LAYOUT to replace (the poster's size and text)."""
    lay = dict(GANTT_LAYOUT, **(layout or {}))
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator
    from matplotlib.transforms import blended_transform_factory

    viol = viol or {"real": [], "dream": []}
    c = win["context"]
    tr_min, td_min = win["t_real"], win["t_dream"]          # machine_timeline works in minutes
    tr, td = tr_min / 60.0, td_min / 60.0                   # the figure in hours
    acts, stns = win["actions"], win["stations"]
    L = len(tr)
    t_cut = tr[c - 1]
    x_end = max(tr[-1], td[-1])
    x0 = max(0.0, t_cut - (x_end - t_cut) * context_share / (1.0 - context_share))
    observed = _hours(machine_timeline(tr_min, win["real_states"], acts, stns, 1, c))  # both panels
    panels = (("Simulator", "real", tr[-1],
               _hours(machine_timeline(tr_min, win["real_states"], acts, stns, c, L))),
              ("World model", "dream", td[-1],
               _hours(machine_timeline(td_min, win["dream_states"], acts, stns, c, L))))

    plt.rcParams.update({"font.size": lay["font"], "axes.edgecolor": AXIS, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK2, "pdf.fonttype": 42,
                         "hatch.linewidth": 0.9})
    fig, axes = plt.subplots(2, 1, figsize=lay["figsize"], sharex=True)
    fig.subplots_adjust(**lay["adjust"])

    h, pitch, station_gap = 0.64, 1.0, 0.5
    ys = [-(k * pitch + (k // 2) * station_gap) for k in range(N_MACHINES)]
    present = set()
    for ax, (panel, name, t_end, pred_runs) in zip(axes, panels):
        ax.axvspan(x0, t_cut, color=BAND, zorder=0, lw=0)
        for k, y in enumerate(ys):
            ax.broken_barh([(0, t_end)], (y - h / 2, h), facecolors=IDLE_TRACK, lw=0, zorder=1)
            for runs, alpha in ((observed[k], 0.4), (pred_runs[k], 1.0)):
                for state, (_, color) in STATE_STYLE.items():
                    bars = [(a, b - a) for a, b, s in runs if s == state]
                    if bars:
                        ax.broken_barh(bars, (y - h / 2, h), facecolors=color, alpha=alpha,
                                       edgecolor="white", lw=0.8, zorder=2)
            for a, b, groups in _group_spans(viol[name], k, min_width=x_end * 0.004):
                band = h / len(groups)
                for i, g in enumerate(groups):
                    present.add(g)
                    ax.broken_barh([(a, b - a)], (y + h / 2 - (i + 1) * band, band), facecolors="none",
                                   edgecolor=INK, hatch=VIOLATION_STYLE[g][1], lw=0, zorder=3)
            xs = sorted({v["t0"] / 60 for v in viol[name]               # infeasible dispatch events
                         if v["machine"] == k and v["t1"] == v["t0"]})
            if xs:
                present.add("dispatching")
                ax.scatter(xs, [y] * len(xs), marker="x", s=42, c=INK, linewidths=1.6, zorder=4)

        ax.set_yticks(ys, [machine_label(k) for k in range(N_MACHINES)])
        ax.tick_params(axis="y", length=0, pad=6, labelcolor=INK)
        side = blended_transform_factory(ax.transAxes, ax.transData)
        for s in range(N_MACHINES // 2):
            ax.text(1.008, (ys[2 * s] + ys[2 * s + 1]) / 2, lay["station"].format(s + 1), transform=side,
                    ha="left", va="center", color=INK2)
            if s:
                ax.axhline(ys[2 * s] + (pitch + station_gap) / 2, color=GRID, lw=0.8, zorder=0)
        ax.axvline(t_cut, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=5)
        ax.set_ylim(ys[-1] - 0.55, ys[0] + 0.55)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side_name in ("top", "right", "left"):
            ax.spines[side_name].set_visible(False)
        ax.annotate(panel, (0, 1), xycoords="axes fraction", xytext=lay["panel_offset"], textcoords="offset points",
                    ha="left", va="bottom", fontsize=lay["panel_font"], weight="bold", color=INK)

    top = axes[0]
    cut = blended_transform_factory(top.transData, top.transAxes)
    top.annotate("Context", (t_cut, 1), xycoords=cut, xytext=(-6, 7), textcoords="offset points",
                 ha="right", va="bottom", color=INK2)
    top.annotate("Open-loop prediction", (t_cut, 1), xycoords=cut, xytext=(6, 7), textcoords="offset points",
                 ha="left", va="bottom", color=INK)
    top.tick_params(axis="x", length=0)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    span = x_end - x0
    axes[1].set_xlim(x0, x_end + span * 0.005)
    step = 0.5 if span <= 6 else 1.0 if span <= 12 else 2.0
    ticks = t_cut + step * np.arange(np.ceil((x0 - t_cut) / step - 1e-9), np.floor((x_end - t_cut) / step + 1e-9) + 1)
    axes[1].xaxis.set_major_locator(FixedLocator(ticks))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v - t_cut:g}".replace("-", "\u2212")))
    axes[1].set_xlabel("Hours")

    handles = [Patch(facecolor=col, label=name) for name, col in STATE_STYLE.values()]
    handles.append(Patch(facecolor=IDLE_TRACK, edgecolor=AXIS, lw=0.6, label="Idle"))
    fig.legend(handles=handles, loc="lower right", ncol=len(handles), frameon=False,
               bbox_to_anchor=lay["legend_anchor"], handlelength=1.4, columnspacing=1.3)
    # infeasibility only appears in the dream, so its key (one entry per violated
    # constraint category) sits above that panel; dispatching shows its hatch and its x
    keys, labels = [], []
    for g in feasibility.CATEGORIES:
        if g in present:
            label, hatch = VIOLATION_STYLE[g]
            patch = Patch(facecolor="white", edgecolor=INK, hatch=hatch, lw=0.6)
            keys.append((patch, Line2D([], [], ls="none", marker="x", ms=6.5, mew=1.5, color=INK))
                        if g == "dispatching" else patch)
            labels.append(label)
    if keys:
        keys.insert(0, Patch(facecolor="none", edgecolor="none"))    # "Infeasible:" heads the row
        labels.insert(0, "Infeasible:")
        leg = axes[1].legend(keys, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                             loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(keys), frameon=False,
                             handlelength=2.6, handleheight=1.0, columnspacing=1.3, borderaxespad=0.3)
        leg.get_texts()[0].set_color(INK2)
    if title:
        fig.text(0.06, 0.975, title, fontsize=12, color=INK, weight="bold", ha="left")
    if note:
        fig.text(0.06, 0.94, note, fontsize=8, color=INK2, ha="left", va="bottom")
    return fig, axes, {"x0": x0, "x_end": x_end, "t_cut": t_cut, "t_real": tr, "t_dream": td}


POSTER_WINDOW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r7_cont",
                             "figs", "gantt_breakdown.npz")


def poster(w, h):
    """F1 on the poster (viz/poster.py, slide 12), drawn at w x h in from the saved window
    (gantt_breakdown.npz and .json): the full figure's content with the poster's text sizes.
    Margins are in inches: a legend row and a title row above the simulator panel, a title row
    between the panels, the time axis below; station names to the right."""
    from viz import style
    style.poster()
    win, viol, _ = load_window(POSTER_WINDOW)
    left, right, top, gap, bottom = 0.4, 0.68, 0.6, 0.42, 0.5
    ah = (h - top - bottom - gap) / 2
    fig, _, _ = draw_gantt(win, viol, layout={
        "figsize": (w, h), "font": 10, "panel_font": 12, "station": "Station {}",
        "adjust": dict(left=left / w, right=1 - right / w, top=1 - top / h, bottom=bottom / h, hspace=gap / ah),
        "legend_anchor": (1 - right / w, 1 - 0.3 / h), "panel_offset": (-(left * 72 - 2), 7)})
    return fig


def load_window(path):
    """(win, viol) of a figure written by make_figure: its .npz and .json."""
    base = os.path.splitext(path)[0]
    z = np.load(base + ".npz")
    win = {k: z[k] for k in ("t_real", "t_dream", "real_states", "dream_states", "actions", "stations")}
    win.update({k: int(z[k]) for k in ("start", "context", "horizon")})
    with open(base + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    return win, {"real": [], "dream": meta["violations_dream"]}, meta


# ------------------------------------------------------------------ driver
def pick_breakdown(agent, episode, context, horizon, n_dreams):
    """The 'breakdown' window (module doc): (start, dream seed, posterior, search summary)."""
    from viz.rollout import history_posterior
    torch.manual_seed(0)                                     # one posterior for every dream
    post = history_posterior(agent, episode)
    rows, summary = breakdown_search(agent, episode, context, horizon, n_dreams, post)
    best = max(rows, key=lambda r: r["hit_share"])["hit_share"]
    found = []
    for r in (r for r in rows if r["hit_share"] == best):
        for d in range(n_dreams):
            win = dream_window(agent, episode, r["start"], context, horizon, d, post)
            c = win["context"]
            dstart = breakdown_starts(machine_states(win["dream_states"][c:]),
                                      machine_states(win["real_states"][c - 1]))[:, r["machine"]]
            if dstart.any():
                err = int(np.abs(np.flatnonzero(dstart) - (r["offset"] - 1)).min())
                found.append((err, -state_agreement(win)[0], r["start"], d, r))
                break
    if not found:
        raise ValueError("no dream seed reproduces the breakdown of the best cuts")
    err, neg_agree, s0, d, r = min(found, key=lambda f: f[:2])
    summary.update({"chosen": {**r, "dream_seed": d, "timing_error": err, "state_match": -neg_agree},
                    "best_cuts": sum(1 for x in rows if x["hit_share"] == best)})
    return s0, d, post, summary


def make_figure(agent, cfg, out, traj="model", seed=42, days=None, context=16, horizon=None,
                window="breakdown", start="auto", dream_seed=0, note=None):
    """Run one PyDES trajectory, dream over one window, check, draw and save. Returns a summary.
    horizon: decisions predicted after the cut (default: cfg.model.imag_horizon); days: length
    of the trajectory (default: cfg.eval.days)."""
    from agent.evaluate import evaluate_policy, evaluate_rule
    from viz.dream_band import N_DREAMS
    horizon = int(cfg.model.imag_horizon) if horizon is None else int(horizon)
    days = int(cfg.eval.days) if days is None else int(days)
    agent.eval()
    if traj == "model":
        _, episode = evaluate_policy(agent, days, seed)
    else:
        _, episode = evaluate_rule(traj, days, seed)
    post, search = None, None
    if window == "breakdown" and start == "auto":
        s0, dream_seed, post, search = pick_breakdown(agent, episode, context, horizon, N_DREAMS)
    else:
        s0 = pick_start(episode, context, horizon, window) if start == "auto" else int(start)
    win = dream_window(agent, episode, s0, context, horizon, dream_seed, post)
    viol = {"real": violations(win, "real"), "dream": violations(win, "dream")}
    agree, persist = state_agreement(win)
    pdf, png = plot_gantt(win, out, viol, note=note)
    base = os.path.splitext(out)[0]
    np.savez_compressed(base + ".npz", **win, seed=seed, traj=traj, window=window, days=days,
                        dream_seed=dream_seed)
    summary = {
        "window": window, "traj": traj, "seed": seed, "days": days, "start": s0, "dream_seed": dream_seed,
        "posterior_seed": 0 if post is not None else dream_seed, "breakdown_search": search,
        "decisions": [s0, s0 + context + horizon - 1], "context": context, "horizon": horizon,
        "real_hours": float(win["t_real"][-1] / 60), "dream_hours": float(win["t_dream"][-1] / 60),
        "state_match": agree, "no_change_baseline": persist,
        "infeasible_dream": feasibility.counts(viol["dream"]),
        "infeasible_dream_types": feasibility.type_counts(viol["dream"]),
        "infeasible_real": feasibility.counts(viol["real"]),   # must stay all zero
        "dream_intervals_with_violation": len({(v["machine"], v["j"]) for v in viol["dream"]}),
        "dream_intervals": int(horizon * N_MACHINES),
        "pdf": pdf, "png": png,
    }
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({**summary, "violations_dream": viol["dream"]}, f, indent=1)
    return summary


def main():
    from viz.checkpoint import load_agent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="latest.pt")
    ap.add_argument("--window", default="breakdown", choices=("breakdown", "observed", "predicted"),
                    help="where the breakdown starts (see the module doc)")
    ap.add_argument("--traj", default="model", help="'model' (learned policy) or a rule name, e.g. atcs_best")
    ap.add_argument("--seed", type=int, default=None, help="PyDES seed (default: eval seed of the run)")
    ap.add_argument("--days", type=int, default=None,
                    help="length of the PyDES trajectory (default: eval.days of the run)")
    ap.add_argument("--context", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=None,
                    help="decisions predicted after the cut (default: imagination horizon of the run)")
    ap.add_argument("--start", default="auto", help="first decision of the window, or 'auto'")
    ap.add_argument("--dream-seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="e.g. cpu (default: device of the run)")
    ap.add_argument("--note", default=None, help="small tag on the figure, e.g. 'check run'")
    ap.add_argument("--out", default=None)
    ap.add_argument("--replot", action="store_true", help="redraw from the figure's .npz/.json without the model")
    args = ap.parse_args()
    if args.replot:
        out = args.out or os.path.join(args.logdir, "figs", f"gantt_{args.window}.pdf")
        win, viol, meta = load_window(out)
        assert meta["infeasible_real"] == {k: 0 for k in meta["infeasible_real"]}, "real violations are not stored"
        print("saved", *plot_gantt(win, out, viol))
        return

    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    out = args.out or os.path.join(args.logdir, "figs", f"gantt_{args.window}.pdf")
    seed = int(cfg.eval.seed) if args.seed is None else args.seed
    s = make_figure(agent, cfg, out, args.traj, seed, args.days, args.context, args.horizon,
                    args.window, args.start, args.dream_seed, args.note)
    path = os.path.splitext(out)[0] + ".json"
    with open(path, encoding="utf-8") as f:
        full = json.load(f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": os.path.join(args.logdir, args.ckpt), **full}, f, indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, indent=1))


if __name__ == "__main__":
    main()
