"""Dispatching as a sequential decision problem (slide 5).

(a) One decision (tinyshop/env.py): the observation (327 values: the 311 state values and the mask
of the 16 slot-machine actions; the mask's 17th entry, never allowed and always 0, is not
counted), what it leaves out, and the 16 slot-machine actions of the deciding
station (slot = visit x job type; the most urgent job of the slot goes to the machine). The
example is Station 2 (Machines 3 and 4, Steps 2 and 5, as in the layout figure): Machine 4 is
busy, so the mask is 1 only for Machine 3's non-empty slots.
(b) The reward: the tardiness accrued between two decisions, i.e. the area under the number
of overdue unfinished jobs (env reward_accrual). Real data: Ours (results/r7_cont
best.pt) on test scenario 17 (seed 9017) from hour 768.5, from results/breakdown/runs.npz
(viz/breakdown_response.py); per interval the mean number of overdue jobs (accrual / length).

  python -m viz.decision_diagram [--out results/diagrams/f11_decision]
"""
import argparse
import os

import numpy as np

from tinyshop.env import N_MACHINE, N_SLOT, STATE_DIM
from viz import style

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOX_FC, BOX_EC = "#fafafa", "#7d848c"
VALID_FC, CHOSEN_FC, EMPTY_FC = "#e3ddfb", style.DREAM, "#f2f2f2"     # mask 1, chosen, mask 0
NOJOB_FC, BUSY_FC = "#ebebeb", "#b4b4b4"   # poster: mask 0 as no job waits / the machine is busy
RUN, START_H, SPAN_H, MARK = 16, 768.5, 1.5, 8     # run index (seed 9017), window, interval to mark
OBS_ROWS = (("Queues", "4 stations × 8 slots × 4", "128"), ("Machines", "8 machines × 22", "176"),
            ("Shop", "WIP, overdue WIP, time since arrival", "3"), ("Deciding station", "one of 4", "4"),
            ("Mask", "1: job waiting, machine idle", "16"))
OBS_DETAIL = (  # poster panel (a): name, what, total, lines of (value, values per item), as in env.observe
    ("Queues", "4 stations × 8 slots × 4", "128", (("Jobs waiting; their mean slack", "2"),
                                                  ("Earliest-due job: slack, processing time", "2"))),
    ("Machines", "8 × 22", "176", (("State: idle, processing, setup, repair", "4"),
                                   ("Type of its job", "4"),
                                   ("Has a job; visit of the job; its slack", "3"),
                                   ("Time until setup or processing ends", "1"),
                                   ("Setup state: last job type or step", "8"),
                                   ("Uptime used; time in repair", "2"))),
    ("Shop", "time since the last arrival, WIP, overdue WIP", "3", ()),
    ("Deciding station", "one-hot", "4", ()),
    ("Mask", "1 if the slot has a job and the machine is idle", "16", ()),   # 8 slots x 2 machines
)
OBS_POSTER = (  # poster panel (a): name, what, lines of (value, values per item); no totals
    ("Queues", "4 stations × 8 slots, each", (("Jobs waiting; their mean slack", "2"),
                                              ("Earliest-due job: slack, processing time", "2"))),
    ("Machines", "8 machines, each", (("State: idle, processing, setup, repair", "4"),
                                      ("Type of its job", "4"),
                                      ("Has a job; visit of the job; its slack", "3"),
                                      ("Time until setup or processing ends", "1"),
                                      ("Setup state: last job type or step", "8"),
                                      ("Uptime used; time in repair", "2"))),
    ("Shop", "WIP, overdue WIP, time since arrival", ()),
    ("Deciding station", "one-hot", ()),
    ("Mask", "1: a job waiting, machine idle", ()),
)
N_OBS = STATE_DIM + N_SLOT * N_MACHINE             # state and the mask of the slot-machine actions
assert sum(int(t) for _, _, t, _ in OBS_DETAIL) == N_OBS == sum(int(t) for _, _, t in OBS_ROWS)
QUEUED = {(0, 0): 2, (0, 1): 1, (0, 3): 3, (1, 1): 1, (1, 2): 2}      # (visit, type): jobs waiting at Station 2
CHOSEN = (0, 3)
VISITS = ("First visit, Step 2", "Second visit, Step 5")


JOBS = os.path.join(ROOT, "results", "diagrams", "f11_jobs.json")   # job times of the (b) window (--jobs)


def job_window(device=None):
    """Job times for panel (b): the F9 runs of Ours (viz/breakdown_response.run_learned: the 20 E2
    scenarios in one policy batch, seeded as there) replayed with the PyDES job log on, up to the end
    of the window, checked against results/breakdown/runs.npz, and the jobs overdue at some time in
    the window written to JOBS (times in minutes from the window's first decision). GPU, minutes."""
    import importlib.util
    import json
    import torch
    from tinyshop.env import TinyShopEnv
    from viz.checkpoint import load_agent
    from viz.breakdown_response import POLICIES
    from agent.model import load_config
    spec = importlib.util.spec_from_file_location("e2", os.path.join(ROOT, "scripts", "e2_multiseed.py"))
    e2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e2)
    seeds, days = list(e2.SEEDS), int(load_config().eval.days)
    logdir, ckpt = POLICIES[0][3]
    z = np.load(os.path.join(ROOT, "results", "breakdown", "runs.npz"))
    t_ref, acc_ref = z[f"model_{RUN}_t"], z[f"model_{RUN}_acc"]
    m = (t_ref[:-1] >= START_H) & (t_ref[1:] <= START_H + SPAN_H)
    k = np.flatnonzero(m)
    last = int(k[-1]) + 1                                   # the window's last decision
    cfg, agent, _ = load_agent(os.path.join(ROOT, logdir), ckpt, device)
    agent.eval()
    envs = [TinyShopEnv(episode_days=days, record_jobs=True) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    t0 = float(envs[RUN].now)                               # minutes at the first decision (t = 0)
    n, dev, first = len(envs), agent.device, True
    latent = agent.get_initial_state(n)
    t, acc = [0.0], [0.0]
    with torch.no_grad(), torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(int(seeds[0]))                    # as run_learned
        while len(t) <= last:
            o = {"state": torch.from_numpy(np.stack([x["state"] for x in obs])).to(dev),
                 "mask": torch.from_numpy(np.stack([x["mask"] for x in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                nxt, info, _ = env.step(int(acts[i]))
                obs[i] = nxt
                if i == RUN:
                    t.append(t[-1] + float(info["dt"]) / 60.0)
                    acc.append(-float(info["reward_accrual"]))
            first = False
    t, acc = np.asarray(t), np.asarray(acc)
    assert np.array_equal(t, t_ref[:last + 1]) and np.array_equal(acc, acc_ref[:last + 1]), \
        "the replay differs from results/breakdown/runs.npz"
    edges = t[k[0]:last + 1]                                # decision times of the window (h)
    w0 = t0 + edges[0] * 60.0                               # window start, PyDES minutes
    span = (edges[-1] - edges[0]) * 60.0
    f = envs[RUN].env.job_log.S
    jobs = []
    for _, r in f.iterrows():
        due, done = float(r["due"]) - w0, (float(r["Done@"]) - w0 if r["Done@"] == r["Done@"] else None)
        if due < span and (done is None or done > max(due, 0.0)):
            jobs.append({"created": float(r["created"]) - w0, "due": due, "done": done})
    # check: the area under the number of overdue unfinished jobs is the accrual of each interval
    x = (edges - edges[0]) * 60.0
    for a, b, want in zip(x[:-1], x[1:], acc[k[0] + 1:last + 1]):
        got = sum(max(0.0, min(b, j["done"] if j["done"] is not None else b) - max(a, j["due"])) for j in jobs) / 60.0
        assert abs(got - want) < 1e-6, f"accrual {got} != {want}"
    out = {"run": f"{logdir}:{ckpt}", "seed": int(seeds[RUN]), "window_h": [float(edges[0]), float(edges[-1])],
           "decisions_min": [float(v) for v in x], "jobs": sorted(jobs, key=lambda j: j["due"])}
    with open(JOBS, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def panel_a(ax):
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.set_title("(a) One decision", pad=4)

    def rbox(x, y, w, h, fc=BOX_FC, ec=BOX_EC, lw=1.1, ls="-", z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec,
                                    lw=lw, ls=ls, zorder=z))

    # observation
    ax.text(0.05, 8.1, "Observation", fontsize=10, fontweight="bold", color=style.INK, va="center")
    y = 7.35
    for name, what, n in OBS_ROWS:
        rbox(0.05, y - 0.38, 5.0, 0.76)
        ax.text(0.25, y + 0.1, name, fontsize=9.5, color=style.INK, va="center", fontweight="bold")
        ax.text(0.25, y - 0.19, what, fontsize=8.5, color=style.INK2, va="center")
        ax.text(4.85, y, n, fontsize=10, color=style.INK, va="center", ha="right")
        y -= 0.95
    ax.plot([0.25, 4.85], [y + 0.5, y + 0.5], color=style.INK2, lw=0.8)
    ax.text(4.85, y + 0.22, f"{N_OBS} values", fontsize=9.5, color=style.INK, va="center", ha="right")
    ax.text(0.05, y - 0.15, "Not observed: remaining machine uptime,\nrepair end time, future arrivals",
            fontsize=8.8, color=style.INK2, va="top", style="italic")

    # action grid of the deciding station
    gx, gy, cw, ch = 8.05, 7.35, 1.55, 0.62
    ax.text(5.75, 8.1, "Action at Station 2", fontsize=10, fontweight="bold", color=style.INK, va="center")
    for c, m in enumerate(("Machine 3", "Machine 4")):
        ax.text(gx + c * cw + cw / 2, gy + 0.05, m, fontsize=9, color=style.INK, ha="center", va="bottom")
    ax.text(gx + 2 * cw + 0.12, gy + 0.05, "busy", fontsize=8.5, color=style.INK2, va="bottom")
    queued, chosen = QUEUED, CHOSEN
    for visit in range(2):
        for typ in range(4):
            r = visit * 4 + typ
            yy = gy - (r + 1) * ch - (0.18 if visit else 0.0)
            n = queued.get((visit, typ), 0)
            ax.text(gx - 0.12, yy + ch / 2, f"Type {typ + 1}", fontsize=8.8, color=style.INK2, ha="right", va="center")
            for c in range(2):
                valid = n > 0 and c == 0
                fc = CHOSEN_FC if (visit, typ) == chosen and c == 0 else VALID_FC if valid else EMPTY_FC
                ax.add_patch(FancyBboxPatch((gx + c * cw + 0.05, yy + 0.05), cw - 0.1, ch - 0.1,
                                            boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="white", lw=0.5,
                                            zorder=2))
                if c == 0 and n:
                    ax.text(gx + cw / 2, yy + ch / 2, f"{n} job{'s' if n > 1 else ''}", fontsize=8.5, ha="center",
                            va="center", zorder=3,
                            color="white" if (visit, typ) == chosen else style.INK)
        y0 = gy - (visit * 4 + 0.15) * ch - (0.18 if visit else 0.0)
        y1 = gy - (visit * 4 + 3.85) * ch - (0.18 if visit else 0.0)
        ax.plot([6.55, 6.55], [y0, y1], color=style.INK2, lw=1.0)
        ax.text(6.42, (y0 + y1) / 2, VISITS[visit], fontsize=8.8,
                color=style.INK, ha="right", va="center", rotation=90)
    yb = gy - 8 * ch - 0.18
    ax.text(gx - 1.95, yb - 0.4, "16 slot–machine pairs:\nthe most urgent job of the slot goes to the machine",
            fontsize=8.8, color=style.INK2, va="top")
    from matplotlib.patches import Patch
    ax.legend([Patch(fc=VALID_FC), Patch(fc=CHOSEN_FC)], ["Mask = 1", "Chosen"], loc="upper right",
              bbox_to_anchor=(1.0, 0.99), fontsize=8.8, handlelength=1.2, borderaxespad=0.1)


def panel_b(ax, legend_pt=8.8):
    z = np.load(os.path.join(ROOT, "results", "breakdown", "runs.npz"))
    t, acc = z[f"model_{RUN}_t"], z[f"model_{RUN}_acc"]
    m = (t[:-1] >= START_H) & (t[1:] <= START_H + SPAN_H)
    k = np.flatnonzero(m)
    edges = np.r_[t[k], t[k[-1] + 1]]
    over = acc[k + 1] / np.diff(edges)                       # mean overdue jobs in each interval
    x = (edges - edges[0]) * 60.0                            # minutes
    for i in range(len(over)):
        hi = i == MARK
        ax.fill_between(x[i:i + 2], 0, over[i], color=style.DREAM, alpha=0.75 if hi else 0.18, lw=0, zorder=2)
    ax.step(x, np.r_[over, over[-1]], where="post", color=style.DREAM, lw=1.6, zorder=3)
    ax.plot(x, np.zeros_like(x), ls="", marker="|", ms=9, mew=1.3, color=style.INK, clip_on=False, zorder=4,
            label="Decision")
    a, b = x[MARK], x[MARK + 1]
    area = over[MARK] * (b - a) / 60.0
    ax.annotate(f"$r_t = -{area:.2f}$ h", xy=((a + b) / 2, over[MARK] + 0.1), xytext=((a + b) / 2, over[MARK] + 2.1),
                fontsize=10, color=style.INK, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=style.INK, lw=0.9, shrinkA=2, shrinkB=0))
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, max(over) * 1.35)
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Overdue unfinished jobs")
    ax.set_title("(b) Reward")
    ax.legend(loc="upper left", fontsize=legend_pt, handlelength=1.0)
    ax.grid(axis="x", visible=False)


def panel_b_jobs(fig, left, bottom, right, base, title_pt=12, text_pt=10):
    """Poster (b) (user, 2026-12-21: "안 C"): one lane per job overdue at some time in the window,
    grey before its due time, purple from it until the job is done (a dot); below, the number of
    overdue unfinished jobs n(tau) of eq. (1). One decision interval is marked: its reward r_t is minus
    the purple length inside it, the area under n(tau) there. Job times from JOBS (job_window), checked
    here against results/breakdown/runs.npz, interval by interval. Drawn in inches: left, bottom, right
    are the panel's edges, base the baseline of its title; title_pt and text_pt are the sizes of the
    title and of the legend and r_t label (poster sizes by default)."""
    import json
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    w, h = fig.get_size_inches()
    z = np.load(os.path.join(ROOT, "results", "breakdown", "runs.npz"))
    t, acc = z[f"model_{RUN}_t"], z[f"model_{RUN}_acc"]
    k = np.flatnonzero((t[:-1] >= START_H) & (t[1:] <= START_H + SPAN_H))
    edges = np.r_[t[k], t[k[-1] + 1]]
    with open(JOBS, encoding="utf-8") as fh:
        rec = json.load(fh)
    x = np.asarray(rec["decisions_min"])
    assert len(x) == len(edges) and np.allclose(x, (edges - edges[0]) * 60.0), \
        f"{JOBS} is not the window of results/breakdown/runs.npz: run python -m viz.decision_diagram --jobs"
    jobs, span = rec["jobs"], x[-1]
    ends = [span if j["done"] is None else min(j["done"], span) for j in jobs]

    def overdue(a, b):                                # overdue job-minutes in [a, b]
        return sum(max(0.0, min(b, e) - max(a, j["due"])) for j, e in zip(jobs, ends))

    for i in range(len(k)):
        assert abs(overdue(x[i], x[i + 1]) / 60.0 - acc[k[i] + 1]) < 1e-6, "job times do not give the rewards"
    a, b = x[MARK], x[MARK + 1]
    r = overdue(a, b) / 60.0
    before, light = "#d6d6d6", 0.35                   # grey before due; purple outside the marked interval

    fig.text(left / w, base / h, "(b) Reward", fontsize=title_pt, fontweight="bold", color=style.INK, va="baseline")
    leg = fig.legend(handles=[Patch(fc=before, label="Before due"), Patch(fc=style.DREAM, alpha=light, label="Overdue"),
                              Line2D([], [], ls="", marker="o", ms=5, color=style.INK, label="Done"),
                              Line2D([], [], ls="", marker="|", ms=9, mew=1.3, color=style.INK, label="Decision")],
                     loc="upper left", bbox_to_anchor=(left / w, (base - 0.1) / h), ncol=2, fontsize=text_pt,
                     frameon=False, borderpad=0, borderaxespad=0, handlelength=1.2, columnspacing=1.2)
    fig.canvas.draw()
    leg_bottom = leg.get_window_extent(fig.canvas.get_renderer()).y0 / fig.dpi
    strip_h, gap = 0.62, 0.1
    lanes_top, strip_top = leg_bottom - 0.08, bottom + strip_h
    lx = fig.add_axes((left / w, (strip_top + gap) / h, (right - left) / w, (lanes_top - strip_top - gap) / h))
    sx = fig.add_axes((left / w, bottom / h, (right - left) / w, strip_h / h), sharex=lx)

    n = len(jobs)                                     # lanes top to bottom by due time; a row on top for r_t
    for i, (j, e) in enumerate(zip(jobs, ends)):
        y, s0 = n - 1 - i, max(j["created"], 0.0)
        if j["due"] > s0:
            lx.barh(y, min(j["due"], span) - s0, left=s0, height=0.56, color=before, lw=0, zorder=2)
        s = max(j["due"], 0.0)
        if e > s:
            lx.barh(y, e - s, left=s, height=0.56, color=style.DREAM, alpha=light, lw=0, zorder=2)
            ia, ib = max(s, a), min(e, b)
            if ib > ia:
                lx.barh(y, ib - ia, left=ia, height=0.56, color=style.DREAM, lw=0, zorder=3)
        if j["done"] is not None and j["done"] <= span:
            lx.plot(j["done"], y, ls="", marker="o", ms=5, color=style.INK, zorder=4, clip_on=False)
    yb = n - 0.3
    lx.plot([a, a, b, b], [yb - 0.18, yb, yb, yb - 0.18], color=style.INK, lw=0.9, zorder=4)
    lx.text((a + b) / 2, yb + 0.12, f"$r_t = -{r:.2f}$ h", fontsize=text_pt, color=style.INK, ha="center", va="bottom")
    lx.set_ylim(-0.6, n + 0.75)
    lx.set_yticks([])
    lx.set_ylabel("Jobs")
    lx.tick_params(bottom=False, labelbottom=False)
    lx.grid(False)

    cut = np.unique(np.r_[0.0, span, [v for j, e in zip(jobs, ends) for v in (j["due"], e) if 0 < v < span]])
    cnt = np.array([sum(j["due"] <= c < e for j, e in zip(jobs, ends)) for c in cut[:-1]])
    sx.fill_between(cut, 0, np.r_[cnt, cnt[-1]], step="post", color=style.DREAM, alpha=light, lw=0, zorder=2)
    m = (cut >= a) & (cut <= b)
    cb = np.unique(np.r_[a, cut[m], b])
    sx.fill_between(cb, 0, [cnt[np.searchsorted(cut, c, side="right") - 1] for c in cb], step="post",
                    color=style.DREAM, lw=0, zorder=3)
    sx.step(cut, np.r_[cnt, cnt[-1]], where="post", color=style.DREAM, lw=1.2, zorder=4)
    sx.plot(x, np.zeros_like(x), ls="", marker="|", ms=9, mew=1.3, color=style.INK, clip_on=False, zorder=5)
    sx.set_xlim(0, span)
    top = 4 * int(np.ceil((cnt.max() + 0.5) / 4))
    sx.set_ylim(0, top)
    sx.set_yticks([0, top // 2, top])
    sx.set_xlabel("Minutes")
    sx.set_ylabel("Overdue")
    sx.grid(axis="x", visible=False)
    for ax in (lx, sx):
        ax.axvspan(a, b, color=style.DREAM, alpha=0.08, lw=0, zorder=0)
    fig.align_ylabels([lx, sx])


def poster(w, h):
    """Poster version (slide 5, viz/poster.py): (a) drawn in inches over the left 7.1 in of a
    w x h in box: every value of the observation listed (OBS_POSTER) without totals, the action
    grid as it is at every station (no one station's example) and the mask legend with mask 0 split
    by its reason; (b) the job lanes of panel_b_jobs; text 10 pt, panel titles 12 pt. The two notes under
    panel (a) of the full figure are left to the slide's cards."""
    plt = style.poster()
    from matplotlib.patches import FancyBboxPatch
    aw = 7.1                                          # width of panel (a)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, aw / w, 1))
    ax.set_xlim(0, aw)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    base = h - 0.2                                    # baseline of both panel titles
    head = base - 0.38                                # the two headings of panel (a)
    ax.text(0.0, base, "(a) One decision", fontsize=12, fontweight="bold", color=style.INK, va="baseline")

    def rbox(x, y, bw, bh, fc=BOX_FC, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=BOX_EC,
                                    lw=1.1, ls=ls, zorder=2))

    # observation: each box is a header line (name in bold, what in grey) and its values with the
    # number of values per item; no totals (user, 2026-12-20: "합계 숫자 부분을 없애")
    lh, pad, gap = 0.165, 0.07, 0.05                 # line pitch, box padding, gap between boxes
    renderer = fig.canvas.get_renderer()

    def width(text, **kw):                            # width of a 10 pt text, in inches
        t = ax.text(0, 0, text, fontsize=10, **kw)
        wd = t.get_window_extent(renderer).width / fig.dpi
        t.remove()
        return wd

    need = [width(r) + (0.12 + width(n) if n else 0.0) for _, _, rows in OBS_POSTER for r, n in rows]
    need += [width(nm, fontweight="bold") + (0.08 + width(wh) if wh else 0.0) for nm, wh, _ in OBS_POSTER]
    ow = 0.12 + max(need) + 0.14                     # column width: the longest line and the padding
    x_per = ow - 0.14                                # right edge of the per-item numbers
    ax.text(0.02, head, "Observation", fontsize=10, fontweight="bold", color=style.INK, va="center")
    top = head - 0.17
    for name, what, rows in OBS_POSTER:
        bh = (1 + len(rows)) * lh + 2 * pad
        rbox(0.02, top - bh, ow - 0.04, bh)
        y = top - pad - lh / 2
        ax.text(0.12, y, name, fontsize=10, fontweight="bold", color=style.INK, va="center")
        if what:
            ax.text(0.12 + width(name, fontweight="bold") + 0.08, y, what, fontsize=10, color=style.INK2,
                    va="center")
        for text, n in rows:
            y -= lh
            ax.text(0.12, y, text, fontsize=10, color=style.INK2, va="center")
            if n:
                ax.text(x_per, y, n, fontsize=10, color=style.INK2, va="center", ha="right")
        top -= bh + gap
    ax.text(0.12, top - 0.1, "Times and slacks in hours", fontsize=10, color=style.INK2, va="center")
    assert top - 0.1 - lh / 2 > 0.04, "the observation column runs off the bottom"

    # action grid, the same at every station: 8 slots (visit x job type) x the station's 2 machines.
    # The pattern illustrates the mask, it is not one station's state: the second machine is busy.
    gx = ow + 0.3                                     # left edge of the action part
    cx0, cw, rh = gx + 0.95, 1.2, 0.29                # first cell x, cell width, row height
    gt = head - 0.37                                  # top of the grid
    ax.text(gx, head, "Action at the deciding station", fontsize=10, fontweight="bold", color=style.INK,
            va="center")
    for c, m in enumerate(("First machine", "Second machine")):
        ax.text(cx0 + c * cw + cw / 2, gt + 0.05, m, fontsize=10, color=style.INK, ha="center", va="bottom")
    for visit in range(2):
        y0 = gt - visit * (4 * rh + 0.1)                                 # top of the visit's four rows
        for typ in range(4):
            yy = y0 - (typ + 1) * rh
            ax.text(cx0 - 0.08, yy + rh / 2, f"Type {typ + 1}", fontsize=10, color=style.INK2, ha="right",
                    va="center")
            for c in range(2):
                fc = (BUSY_FC if c == 1 else CHOSEN_FC if (visit, typ) == CHOSEN
                      else VALID_FC if (visit, typ) in QUEUED else NOJOB_FC)
                ax.add_patch(FancyBboxPatch((cx0 + c * cw + 0.03, yy + 0.03), cw - 0.06, rh - 0.06,
                                            boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec="white", lw=0.5,
                                            zorder=2))
        ax.plot([gx + 0.32, gx + 0.32], [y0 - 0.01, y0 - 4 * rh + 0.01], color=style.INK2, lw=1.0)
        ax.text(gx + 0.17, y0 - 2 * rh, ("First visit", "Second visit")[visit], fontsize=10, color=style.INK,
                ha="center", va="center", rotation=90)
    # the mask legend under the grid: mask 1 (feasible, chosen) and mask 0 by its reason
    sw, sh = 0.3, 0.17                                # swatch size
    y = gt - 8 * rh - 0.1 - 0.3
    legend = (("Mask = 1", ((VALID_FC, "Feasible"), (CHOSEN_FC, "Chosen"))),
              ("Mask = 0", ((NOJOB_FC, "No job waiting"), (BUSY_FC, "Machine busy"))))
    col2 = cx0 + 0.03 + sw + 0.07 + max(width(items[0][1]) for _, items in legend) + 0.3   # second column
    for label, items in legend:
        ax.text(gx, y, label, fontsize=10, fontweight="bold", color=style.INK, va="center")
        for k, (fc, text) in enumerate(items):
            xs = (cx0 + 0.03, col2)[k]
            ax.add_patch(FancyBboxPatch((xs, y - sh / 2), sw, sh, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=fc, ec="white", lw=0.5, zorder=2))
            ax.text(xs + sw + 0.07, y, text, fontsize=10, color=style.INK, va="center")
        y -= 0.27
    assert y + 0.27 - sh / 2 > 0.02, "the mask legend runs off the bottom"
    assert max(cx0 + 2 * cw, col2 + sw + 0.07 + width("Machine busy")) <= aw + 1e-9, \
        "the action grid or its legend runs into panel (b)"

    # (b) the reward over job lanes and the overdue count, its title on the same baseline as (a)'s
    panel_b_jobs(fig, 7.62, 0.5, w - 0.1, base)
    return fig


def draw(base):
    plt = style.setup()
    fig = plt.figure(figsize=(11.2, 4.6))
    w, h = fig.get_size_inches()
    ax = fig.add_axes((0.0, 0.02, 0.6, 0.93))
    panel_a(ax)
    # (b) the job lanes of the poster (panel_b_jobs) on the area of the former line plot, axes
    # (0.67, 0.17, 0.31, 0.72), its title on the baseline of (a)'s and in the report's sizes
    fig.canvas.draw()
    title_base = ax.title.get_transform().transform(ax.title.get_position())[1] / fig.dpi
    panel_b_jobs(fig, 0.67 * w, 0.17 * h, 0.98 * w, title_base,
                 title_pt=plt.rcParams["axes.titlesize"], text_pt=plt.rcParams["font.size"])
    return style.save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diagrams", "f11_decision"))
    ap.add_argument("--jobs", action="store_true", help="replay the (b) window with the job log first (GPU)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.jobs:
        j = job_window(args.device)
        print(f"{len(j['jobs'])} jobs overdue in the window ->", JOBS)
    print("saved", *draw(args.out))


if __name__ == "__main__":
    main()
