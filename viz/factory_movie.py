"""The shop in the simulator (PyDES) and in the world model, side by side, as a video.

The window is the Gantt chart's F1 (viz/gantt.py --window breakdown, read from its json): a
PyDES run of the learned policy; the model watches the first `context` decisions (its latent
filtered from the first decision of the run, as while acting) and then predicts `horizon`
decisions from the same actions, open loop. The same posterior and dream seed as F1 give the
same dream. Both shops are drawn from decision-time observations through viz/decode.py.

The floor: four stations. Each station has a rack of waiting jobs (rows: the two steps done
there, columns: job type 1-4, numbered as in the HW2 handout; a dark pallet is a queue head
that is already late) and two machines with a lamp in the state's colour. The video draws no
conveyor: a job is in its next rack from the decision that sees it there, as in PyDES, which
moves jobs instantly. (Panel and Side.view can still draw the one-way loop conveyor between the
stations, clockwise S1, S2, S4, S3, with jobs riding it; viz/method_diagram.py uses that.)

On the world model's side, speech bubbles say where the drawn prediction differs from the drawn
simulator, and by how much (bubbles()): a breakdown at another time, one not yet happened, a
repair that ends at another time; a job assigned that the world model never started, another job, a job that
ends earlier or later (at least feasibility.TOL); more or fewer jobs waiting. The header
gives the clock difference; the counts below it, WIP and late jobs. Hatching and crosses mark what the real shop could not
carry out. The decision bar marks the context and the open-loop prediction, as in DreamerV3's
Fig. 3, and at its right "Prediction R²" at the decision shown, with its change from the decision
before: the R² of F6 and the video's S20 (viz/components.all_values), here for this one window.

  python -m viz.factory_movie --logdir results/r7_main --ckpt best.pt
Writes <logdir>/video/factory_breakdown.mp4, a still (.png) and the window's summary (.json).
"""
import argparse
import json
import os

import numpy as np

from tinyshop.env import N_STATION, N_MACHINE, N_SLOT, N_TYPE, TinyShopEnv
from viz import style
from viz.decode import (IDLE, WORK, SETUP, REPAIR, N_MACHINES, machine_states, machine_job_types,
                        machine_block, queue_counts, shop_counts, machine_timeline, assigned_machine,
                        remaining_busy, machine_label)
from viz.feasibility import TOL
from viz.gantt import CONTEXT_SHARE
from viz.gantt import STATE_STYLE, IDLE_TRACK, dream_window, violations, state_agreement

STATION_NOTE = ("Breakdowns", "Setup 10 min", "Breakdowns", "Setup 40 min")
STATE_NAME = {IDLE: "Idle", WORK: "Processing", SETUP: "Setup", REPAIR: "Repair"}
LAMP = {IDLE: "#b9bec4", WORK: STATE_STYLE[WORK][1], SETUP: STATE_STYLE[SETUP][1], REPAIR: STATE_STYLE[REPAIR][1]}
WINDOW_TEXT = {WORK: "white", SETUP: style.INK, REPAIR: "white", IDLE: style.INK2}
HOUSING, HOUSING_EDGE, PANEL = "#e6e9ed", "#7d848c", "#4b5563"
PALLET, PALLET_LATE, TRANSIT = "#9aa1a9", style.INK, "#5f6772"
BELT, BELT_EDGE, CHEVRON = "#e4e4e4", "#c9c9c9", "#a9a9a9"
INFEASIBLE_TEXT = {"dispatch_busy_machine": "Machine still busy", "dispatch_empty_queue": "Job not in queue",
                   "no_dispatch": "Works with no job", "processing_time": "Impossible processing time",
                   "setup_occurrence": "Impossible setup", "setup_time": "Impossible setup time",
                   "breakdown_occurrence": "Impossible breakdown", "repair_time": "Impossible repair time"}
MAX_PALLETS = 4
GRID = (("top", 0), ("top", 1), ("bottom", 0), ("bottom", 1))   # S1 S2 / S3 S4 (row, column)


def step_numbers():
    """{(station, round): step 1-8}: the step at which a job visits the station in that round
    (the observation's slot round is step // N_STATION)."""
    from tinyshop.shop import init_config
    route = init_config()["route"]
    return {(st, k // N_STATION): k + 1 for k, st in enumerate(route)}


STEP = step_numbers()
ROUTE = __import__("tinyshop.shop", fromlist=["init_config"]).init_config()["route"]


# ------------------------------------------------------------------ data
def window_data(agent, cfg, gantt):
    """The F1 window (gantt: viz/gantt.py json) with the clock of its first decision and the
    constraint checks. Reproduces F1's dream: same run, posterior seed and dream seed."""
    import torch
    from agent.evaluate import evaluate_policy
    from viz.rollout import history_posterior
    agent.eval()
    days, seed = int(gantt["days"]), int(gantt["seed"])
    _, episode = evaluate_policy(agent, days, seed)
    torch.manual_seed(int(gantt["posterior_seed"]))
    post = history_posterior(agent, episode)
    s0 = int(gantt["start"])
    win = dream_window(agent, episode, s0, int(gantt["context"]), int(gantt["horizon"]),
                       int(gantt["dream_seed"]), post)
    env = TinyShopEnv(episode_days=days)
    env.reset(seed)                       # the first decision comes before any action
    win["clock0"] = float(env.now) + float(np.sum(episode["dt"][1:s0 + 1]))   # minutes since opening
    win["violations"] = {"real": violations(win, "real"), "dream": violations(win, "dream")}
    win["seed"] = seed
    from tinyshop.env import N_DISPATCH
    from viz.components import all_values
    c = int(win["context"])                # F6's R2 per predicted decision, for this one window
    fit = all_values({"state": win["real_states"][None, c:], "mask": win["real_masks"][None, c:]},
                     {"state": win["dream_states"][None, c:], "mask": win["dream_masks"][None]},
                     {"state": win["real_states"][[c - 1]], "mask": win["real_masks"][[c - 1]]},
                     episode, N_DISPATCH)
    win["r2"], win["n_values"] = fit["values"], int(fit["n_values"])
    return win


class Side:
    """One shop's timeline: states and clocks at decisions, machines in between, job moves."""

    def __init__(self, win, which):
        self.t = win["t_dream"] if which == "dream" else win["t_real"]
        self.states = win["dream_states"] if which == "dream" else win["real_states"]
        self.actions, self.stations = win["actions"], win["stations"]
        n = len(self.t)
        self.n = n
        self.runs = machine_timeline(self.t, self.states, self.actions, self.stations, 1, n)
        self.ms = machine_states(self.states)
        self.types = machine_job_types(self.states)
        self.rounds = np.rint(machine_block(self.states)[..., 9]).astype(int)
        self.rem = remaining_busy(self.states)
        self.q = np.clip(np.rint(queue_counts(self.states)), 0, None).astype(int)
        blk = self.states[..., :N_STATION * N_SLOT * 4].reshape(n, N_STATION, N_SLOT, 4)
        self.head_late = blk[..., 1] < 0.0          # head job's slack (hours) below zero
        wip, overdue = shop_counts(self.states)
        self.wip, self.overdue = np.rint(wip).astype(int), np.rint(overdue).astype(int)
        self.viol = win["violations"][which]
        self.moves = [self._moves(j) for j in range(n)]
        self.breakdowns = self._breakdowns(int(win["context"]))

    def dispatched(self, i):
        """(station, slot, machine) of the decision at i, or None (the closing row)."""
        st, a = int(self.stations[i]), int(self.actions[i])
        k = assigned_machine(a, st)
        return None if k < 0 else (st, a // N_MACHINE, k)

    def _moves(self, j):
        """Jobs that moved in interval j (decision j-1 to j): ('done', machine, type, step,
        next station or -1 to ship, slot there) and ('arrive', type)."""
        if j == 0:
            return []
        i, out = j - 1, []
        disp = self.dispatched(i)
        span = float(self.t[j] - self.t[i])
        for k in range(N_MACHINES):
            if disp is not None and disp[2] == k:
                continue
            if self.ms[i, k] in (WORK, SETUP) and self.ms[j, k] != REPAIR and self.rem[i, k] <= span + TOL:
                st, typ, rnd = k // N_MACHINE, int(self.types[i, k]), int(self.rounds[i, k])
                if typ < 0 or (st, rnd) not in STEP:
                    continue
                step = STEP[(st, rnd)]
                if step < len(ROUTE):
                    nxt = int(ROUTE[step])
                    out.append(("done", k, typ, step, nxt, (step // N_STATION) * N_TYPE + typ))
                else:
                    out.append(("done", k, typ, step, -1, -1))
        for typ in range(N_TYPE):                    # station 1's first-visit slots take arrivals only
            n_new = self.q[j, 0, typ] - self.q[i, 0, typ] + int(disp is not None and disp[0] == 0
                                                                and disp[1] == typ)
            out += [("arrive", typ)] * max(int(n_new), 0)
        return out

    def _breakdowns(self, context):
        """{machine: time (min) its first repair starts in the predicted part}."""
        out = {}
        for k in range(N_MACHINES):
            for i in range(context, self.n):
                if self.ms[i, k] == REPAIR and self.ms[i - 1, k] != REPAIR:
                    out[k] = float(self.t[i])
                    break
        return out

    def view(self, j, frac, conveyor=True):
        """What the shop shows during interval j (decision j-1 to j) at fraction frac, or at
        decision 0 when j == 0. Moves of interval j-1 are on the loop now; without the
        conveyor they are already in their racks."""
        if j == 0:
            tau, i, disp, transit = float(self.t[0]), 0, None, []
        else:
            i = j - 1
            tau = float(self.t[i] + frac * (self.t[j] - self.t[i]))
            disp = self.dispatched(i)
            transit = self.moves[i] if conveyor else []
        q = self.q[i].copy()
        if disp is not None and q[disp[0], disp[1]] > 0:
            q[disp[0], disp[1]] -= 1                      # the dispatched job left the queue
        if frac < 1.0:
            for m in transit:                             # still on the loop, not yet in the rack
                if m[0] == "done" and m[4] >= 0 and q[m[4], m[5]] > 0:
                    q[m[4], m[5]] -= 1
                elif m[0] == "arrive" and q[0, m[1]] > 0:
                    q[0, m[1]] -= 1
        machines = []
        for k in range(N_MACHINES):
            i_st = k // N_MACHINE
            state, left = self._machine_at(k, tau, j)
            label = ""
            if state in (WORK, SETUP):
                if disp is not None and disp[2] == k:
                    typ, rnd = disp[1] % N_TYPE, disp[1] // N_TYPE
                else:
                    typ, rnd = int(self.types[i, k]), int(self.rounds[i, k])
                label = f"Type {typ + 1}\nStep {STEP[(i_st, rnd)]}" if typ >= 0 and (i_st, rnd) in STEP else ""
            viol = [v for v in self.viol if v["machine"] == k and v["j"] == j]
            machines.append({"state": state, "label": label, "left": left,
                             "hatched": any(v["t1"] > v["t0"] for v in viol),
                             "xmark": any(v["t1"] == v["t0"] for v in viol),
                             "viol": viol[0]["type"] if viol else None})
        return {"tau": tau, "q": q, "late": self.head_late[i], "wip": int(self.wip[i]),
                "overdue": int(self.overdue[i]), "machines": machines, "asking": int(self.stations[i]),
                "dispatch": disp, "transit": transit if (j > 0 and frac < 1.0) else [], "frac": frac,
                "decision": i}

    def _machine_at(self, k, tau, j):
        """(state, share of the current setup or operation still to go) at time tau."""
        if j == 0:
            return int(self.ms[0, k]), None
        for a, b, s in self.runs[k]:
            if a <= tau < b or (tau == b == self.t[j]):
                left = (b - tau) / (b - a) if s in (WORK, SETUP) and b > a else None
                return int(s), left
        return int(self.ms[j, k]), None


BUSY = (WORK, SETUP)


def _run_at(S, k, tau, j):
    """The run (start, end, state) machine k shows at time tau of interval j."""
    for a, b, st in S.runs[k]:
        if a <= tau < b or (tau == b == S.t[j]):
            return float(a), float(b), int(st)
    return float(S.t[j - 1]), float(S.t[j]), int(S.ms[j, k])


def _last_dispatch(S, k, i):
    """The last decision at or before i that gave machine k a job, or None."""
    for p in range(i, -1, -1):
        if assigned_machine(int(S.actions[p]), int(S.stations[p])) == k:
            return p
    return None


def _started(S, k, p):
    """Whether this shop started the job that decision p gave machine k."""
    return any(abs(a - S.t[p]) < 1e-6 and int(st) in BUSY for a, b, st in S.runs[k])


def _job_end(S, k, tau, j, p):
    """When the job on machine k ends (its known busy time), or ended (the end of its last
    busy run) when the machine shows no job at tau."""
    i = j - 1
    a, b, st = _run_at(S, k, tau, j)
    if st in BUSY:
        if (p is None or p < i) and int(S.ms[i, k]) in BUSY:
            return float(S.t[i] + S.rem[i, k])
        return float(S.t[j] + S.rem[j, k]) if int(S.ms[j, k]) in BUSY else b
    ends = [float(e) for a0, e, s0 in S.runs[k] if int(s0) in BUSY and e <= tau + 1e-6]
    return ends[-1] if ends else None


def _shift(diff):
    return f"{abs(diff):.0f} min {'earlier' if diff < 0 else 'later'}"


def bubbles(real, dream, rv, dv, context):
    """Speech bubbles of the world model's shop in a frame: {('machine', k) or ('queue', st): text}.
    They compare what the two shops show in that frame (rv, dv: Side.view of each), so a bubble
    never contradicts the picture. Machines: a breakdown at another time, one not yet happened,
    a repair that ends at another time; a job assigned that the world model never started, another job, a job
    that ends at another time. Queues: more or fewer jobs waiting."""
    out = {}
    i = rv["decision"]
    if i < context:
        return out
    j = i + 1
    R, D = real, dream
    tr, td = rv["tau"], dv["tau"]
    for k in range(N_MACHINES):
        rs, ds = rv["machines"][k]["state"], dv["machines"][k]["state"]
        r_new = k in R.breakdowns and R.breakdowns[k] <= tr + 1e-6    # broke down in the predicted part
        d_new = k in D.breakdowns and D.breakdowns[k] <= td + 1e-6
        text = None
        if ds == REPAIR and d_new:
            if k in R.breakdowns:
                diff = D.breakdowns[k] - R.breakdowns[k]
                text = "Breaks down\non time" if abs(diff) < TOL else f"Breaks down\n{_shift(diff)}"
            else:
                text = "Should not\nbreak down"
        elif rs == REPAIR and r_new and ds != REPAIR:
            text = "Not broken\ndown yet" if k in D.breakdowns else "Breakdown missed"
        elif rs == REPAIR and ds != REPAIR:
            text = "Repair ended\ntoo soon"
        elif ds == REPAIR and rs != REPAIR:
            text = "Repair lasts\ntoo long"
        elif rs in BUSY or ds in BUSY:
            p = _last_dispatch(R, k, i)
            if p is not None and rs in BUSY and _started(R, k, p) and not _started(D, k, p):
                text = "Job assigned\nbut not started"
            elif dv["machines"][k]["viol"] == "no_dispatch":
                text = "Working, but no\njob assigned"
            elif rs in BUSY and ds in BUSY and rv["machines"][k]["label"] != dv["machines"][k]["label"]:
                text = "Wrong job"
            else:
                er, ed = _job_end(R, k, tr, j, p), _job_end(D, k, td, j, p)
                if er is not None and ed is not None and abs(ed - er) >= TOL:
                    text = f"Job ends\n{_shift(ed - er)}"
        if text:
            out[("machine", k)] = text
    for st in range(N_STATION):
        diff = int(dv["q"][st].sum()) - int(rv["q"][st].sum())
        if diff:
            n = abs(diff)
            out[("queue", st)] = f"{n} {'fewer' if diff < 0 else 'more'} job{'s' if n > 1 else ''} waiting"
    return out


def schedule(context, length, fps, sec_per_decision, hold_start, hold_end, first=0):
    """Frames as (interval j, fraction, phase): decision `first` held, then every interval at the
    same pace (the imagined ones follow the context without a pause), and a hold on the last decision."""
    per = max(int(round(fps * sec_per_decision)), 1)
    frames = [(first, 0.0, "watch")] * int(round(fps * hold_start))
    for j in range(first + 1, length):
        phase = "watch" if j < context else "dream"
        frames += [(j, f / per, phase) for f in range(per)]
    frames += [(length - 1, 1.0, "end")] * int(round(fps * hold_end))
    return frames


def clock_text(minutes):
    m = int(round(minutes))
    return f"Day {m // 1440 + 1}   {m % 1440 // 60:02d}:{m % 60:02d}"


# ------------------------------------------------------------------ drawing
def _polyline_at(pts, u):
    """Point at share u of the length of polyline pts."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    total = seg.sum()
    if total <= 0:
        return pts[0]
    d = np.clip(u, 0.0, 1.0) * total
    c = np.concatenate([[0.0], np.cumsum(seg)])
    s = min(np.searchsorted(c, d, side="right") - 1, len(seg) - 1)
    f = (d - c[s]) / seg[s] if seg[s] > 0 else 0.0
    return pts[s] + f * (pts[s + 1] - pts[s])


DRAWING_FILES = ("viz/factory_movie.py", "viz/decode.py", "viz/style.py")  # what decides how a shop is drawn


def drawing_id(files=DRAWING_FILES):
    """Hash of the code that draws a shop: V1 (its json) and F0's shop pictures (f0_parts/parts.json)
    record it, and video/make_video.py checks that both match the code as it is now."""
    import hashlib
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    for p in files:
        with open(os.path.join(root, p), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


class Panel:
    """A shop floor in figure rectangle `rect`, updated frame by frame."""

    def __init__(self, fig, rect, title, color, with_bubbles, conveyor=True):
        import matplotlib.patches as mp
        self.ax = ax = fig.add_axes(rect)
        w_px = rect[2] * fig.get_figwidth() * fig.dpi
        h_px = rect[3] * fig.get_figheight() * fig.dpi
        self.H = H = 100.0 * h_px / w_px
        ax.set_xlim(0, 100)
        ax.set_ylim(0, H)
        ax.set_aspect("equal")
        ax.axis("off")
        top, x0 = rect[1] + rect[3], rect[0]
        fig.text(x0, top + 0.072, title, fontsize=22, fontweight="bold", color=color, va="bottom")
        self.clock = fig.text(x0, top + 0.026, "", fontsize=19, color=style.INK, va="bottom",
                              family="DejaVu Sans Mono")
        self.counts = fig.text(x0 + rect[2], top + 0.028, "", fontsize=16, color=style.INK2, va="bottom", ha="right")
        self.note = fig.text(x0 + rect[2], top + 0.074, "", fontsize=16, color=style.INK, va="bottom", ha="right",
                             fontweight="bold")
        # the loop conveyor, clockwise, and its two docks
        self.lx0, self.lx1, self.ly0, self.ly1 = 6.0, 97.5, 6.0, H - 2.5
        lx0, lx1, ly0, ly1 = self.lx0, self.lx1, self.ly0, self.ly1
        self.arrive_from = (0.8, ly0 + 0.5 * (ly1 - ly0))
        if conveyor:
            ax.add_patch(mp.FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0,
                                           boxstyle="round,pad=0,rounding_size=3", fc="none", ec=BELT_EDGE,
                                           lw=17, zorder=0))
            ax.add_patch(mp.FancyBboxPatch((lx0, ly0), lx1 - lx0, ly1 - ly0,
                                           boxstyle="round,pad=0,rounding_size=3", fc="none", ec=BELT,
                                           lw=13, zorder=0))
            for frac_x in (0.25, 0.5, 0.75):
                xm = lx0 + frac_x * (lx1 - lx0)
                self._chevron(xm, ly1, 1, 0)
                self._chevron(xm, ly0, -1, 0)
            for frac_y in (0.3, 0.7):
                ym = ly0 + frac_y * (ly1 - ly0)
                self._chevron(lx1, ym, 0, -1)
                self._chevron(lx0, ym, 0, 1)
            # docks: arrivals enter at the left, finished jobs leave below station 4
            ax.plot([0.8, lx0], [self.arrive_from[1]] * 2, color=BELT_EDGE, lw=9, solid_capstyle="butt",
                    zorder=0)
            ax.text(1.6, self.arrive_from[1] + 2.4, "Arrivals", fontsize=12, color=style.INK2, rotation=90,
                    ha="center", va="bottom")
        # cells inside the loop
        pad, gap = 3.0, 3.0
        cx0, cx1, cy0, cy1 = lx0 + pad, lx1 - pad, ly0 + pad, ly1 - pad
        self.cw = cw = (cx1 - cx0 - gap) / 2
        self.ch = ch = (cy1 - cy0 - gap) / 2
        self.cells = {}
        for st, (row, col) in enumerate(GRID):
            x = cx0 + col * (cw + gap)
            y = cy0 + (ch + gap if row == "top" else 0.0)
            self.cells[st] = self._cell(st, row, x, y, cw, ch)
        if not conveyor:                    # without the loop, the header's right column ends with the stations
            right = x0 + rect[2] * cx1 / 100.0
            self.counts.set_x(right)
            self.note.set_x(right)
        p4 = self.cells[3]["port"]
        self.ship_to = (p4[0], 0.4)
        if conveyor:
            ax.plot([p4[0], p4[0]], [0.4, ly0], color=BELT_EDGE, lw=9, solid_capstyle="butt", zorder=0)
            ax.text(p4[0] + 2.2, 1.3, "Shipping", fontsize=12, color=style.INK2, ha="left", va="center")
        # jobs on the loop
        self.tokens = []
        for _ in range(16 if conveyor else 0):
            box = mp.FancyBboxPatch((0, 0), 2.6, 2.6, boxstyle="round,pad=0,rounding_size=0.5", fc=TRANSIT,
                                    ec="white", lw=1.2, zorder=9, visible=False)
            ax.add_patch(box)
            txt = ax.text(0, 0, "", fontsize=10, color="white", ha="center", va="center", fontweight="bold",
                          zorder=10, visible=False)
            self.tokens.append((box, txt))
        self.bubbles = {}
        if with_bubbles:
            for st, c in self.cells.items():
                for m, mb in enumerate(c["machines"]):
                    self.bubbles[("machine", st * N_MACHINE + m)] = self._bubble(*mb["bubble"])
                self.bubbles[("queue", st)] = self._bubble(*c["queue_bubble"])

    def _chevron(self, x, y, dx, dy):
        self.ax.annotate("", (x + 1.3 * dx, y + 1.3 * dy), (x - 1.3 * dx, y - 1.3 * dy), zorder=1,
                         arrowprops=dict(arrowstyle="-|>", color=CHEVRON, lw=1.8, mutation_scale=17))

    def _bubble(self, anchor, text_xy, ha):
        b = self.ax.annotate("", anchor, text_xy, fontsize=12.5, color=style.INK, ha=ha, va="center", zorder=20,
                             bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc="#fffdf2", ec=style.INK, lw=1.3),
                             arrowprops=dict(arrowstyle="wedge,tail_width=0.9,shrink_factor=0.5", fc="#fffdf2",
                                             ec=style.INK, lw=1.3, shrinkA=0, shrinkB=1.5),
                             annotation_clip=False, visible=False)
        return b

    def _cell(self, st, row, x, y, cw, ch):
        import matplotlib.patches as mp
        ax = self.ax
        c = {"frame": mp.FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=1.2", fc="#fafafa",
                                        ec=style.AXIS, lw=1.2, zorder=2)}
        ax.add_patch(c["frame"])
        ax.text(x + 1.4, y + ch - 1.4, f"Station {st + 1}", fontsize=16, fontweight="bold", color=style.INK,
                va="top", zorder=3)
        ax.text(x + 14.6, y + ch - 1.9, STATION_NOTE[st], fontsize=12, color=style.INK2, va="top", zorder=3)
        # port on the loop: top cells on the top run, bottom cells on the bottom run
        px = x + cw * (0.3 if st in (0, 2) else 0.7)
        c["port"] = (px, self.ly1 if row == "top" else self.ly0)
        # rack of waiting jobs (near the port) and two machines
        rack_h, mh, mw, mgap = 10.6, 11.5, 15.5, 5.0
        if row == "top":
            rack_y = y + ch - 4.2 - rack_h
            my = y + 3.2
        else:
            rack_y = y + 1.4
            my = y + ch - 7.6 - mh
        c.update(self._rack(st, x + 1.2, rack_y, cw - 2.4, rack_h))
        mx0 = x + (cw - 2 * mw - mgap) / 2
        c["machines"] = []
        for m in range(N_MACHINE):
            mx = mx0 + m * (mw + mgap)
            mb = self._machine(st * N_MACHINE + m, mx, my, mw, mh)
            if row == "top":
                anchor = (mx + mw / 2 - 2.0, my + mh + 0.2)
                text_xy = (mx + mw / 2, my + mh + 6.4)
            else:
                anchor = (mx + mw / 2, my - 1.9)
                text_xy = (mx + mw / 2, my - 7.4)
            mb["bubble"] = (anchor, text_xy, "center")
            mb["out"] = (mx + mw / 2, my + (mh if row == "top" else 0.0))
            c["machines"].append(mb)
        rx1 = x + cw - 1.2
        if row == "top":
            c["queue_bubble"] = ((rx1 - 4.0, rack_y + rack_h - 0.4), (rx1 - 2.0, rack_y + rack_h + 4.6), "right")
        else:
            c["queue_bubble"] = ((rx1 - 4.0, rack_y + 0.4), (rx1 - 2.0, rack_y - 4.4), "right")
        c["arrow"] = ax.annotate("", (0, 0), (0, 0), zorder=8, visible=False,
                                 arrowprops=dict(arrowstyle="-|>", color=style.INK, lw=2.2, mutation_scale=18,
                                                 shrinkA=0, shrinkB=2))
        return c

    def _rack(self, st, x, y, w, h):
        import matplotlib.patches as mp
        ax = self.ax
        ax.add_patch(mp.Rectangle((x, y), w, h, fc="white", ec="#cfcfcf", lw=1.0, zorder=2))
        label_w = 6.2
        cw = (w - label_w) / N_TYPE
        head_h = 2.8
        row_h = (h - head_h) / 2
        ax.text(x + 0.8, y + h - head_h / 2, "Step", fontsize=11, color=style.INK2, va="center", zorder=3)
        for t in range(N_TYPE):
            ax.text(x + label_w + t * cw + cw / 2, y + h - head_h / 2, f"Type {t + 1}", fontsize=11,
                    color=style.INK2, ha="center", va="center", zorder=3)
        sq, sg = 1.7, 0.35
        out = {"pallets": {}, "more": {}, "slot_xy": {}, "slot_w": cw}
        for rnd in range(2):
            ry = y + h - head_h - (rnd + 1) * row_h
            ax.plot([x, x + w], [ry, ry], color="#e3e3e3", lw=0.9, zorder=2)
            ax.text(x + 0.8, ry + row_h / 2, str(STEP[(st, rnd)]), fontsize=11, color=style.INK2, va="center",
                    zorder=3)
            for t in range(N_TYPE):
                slot = rnd * N_TYPE + t
                sx = x + label_w + t * cw + 0.5
                py = ry + (row_h - sq) / 2
                rects = []
                for n in range(MAX_PALLETS):
                    r = mp.Rectangle((sx + n * (sq + sg), py), sq, sq, fc=PALLET, ec="none", zorder=4)
                    ax.add_patch(r)
                    rects.append(r)
                out["pallets"][slot] = rects
                out["more"][slot] = ax.text(sx + (MAX_PALLETS - 1) * (sq + sg) + sq / 2, py + sq / 2, "",
                                            fontsize=10, color=style.INK, ha="center", va="center", zorder=5)
                out["slot_xy"][slot] = (sx - 0.4, py - 0.5)
        out["ring"] = mp.Rectangle((0, 0), cw - 0.4, sq + 1.0, fc="none", ec=style.INK, lw=2.2, zorder=6,
                                   visible=False)
        ax.add_patch(out["ring"])
        out["rack_y"], out["rack_h"] = y, h
        return out

    def _machine(self, k, mx, my, mw, mh):
        """A machine: housing, control strip, a window showing the operation, a lamp on a pole."""
        import matplotlib.patches as mp
        ax = self.ax
        ax.add_patch(mp.FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0,rounding_size=1.0", fc=HOUSING,
                                       ec=HOUSING_EDGE, lw=1.6, zorder=3))
        ax.add_patch(mp.Rectangle((mx + 1.0, my + mh - 2.4), mw - 2.0, 1.5, fc=PANEL, ec="none", zorder=4))
        for d in range(3):
            ax.add_patch(mp.Circle((mx + 2.0 + d * 1.4, my + mh - 1.65), 0.35, fc="#9fb0c0", ec="none", zorder=5))
        window = mp.FancyBboxPatch((mx + 1.0, my + 1.0), mw - 2.0, mh - 4.0, boxstyle="round,pad=0,rounding_size=0.5",
                                   fc=IDLE_TRACK, ec="#9aa1a9", lw=1.0, zorder=4)
        ax.add_patch(window)
        txt = ax.text(mx + mw / 2, my + 1.0 + (mh - 4.0) / 2, "", fontsize=13, fontweight="bold", ha="center",
                      va="center", zorder=6, linespacing=1.15)
        ax.plot([mx + mw - 1.6] * 2, [my + mh, my + mh + 1.6], color=HOUSING_EDGE, lw=1.6, zorder=3)
        lamp = mp.Circle((mx + mw - 1.6, my + mh + 2.3), 0.95, fc=LAMP[IDLE], ec=HOUSING_EDGE, lw=1.0, zorder=5)
        ax.add_patch(lamp)
        ax.text(mx, my + mh + 0.6, machine_label(k), fontsize=12, color=style.INK2, va="bottom", zorder=3)
        ax.add_patch(mp.Rectangle((mx, my - 1.7), mw, 0.8, fc="#ececec", ec="none", zorder=3))
        bar = mp.Rectangle((mx, my - 1.7), 0, 0.8, fc=style.INK2, ec="none", zorder=4)
        ax.add_patch(bar)
        x, = ax.plot([mx + mw / 2], [my + 1.0 + (mh - 4.0) / 2], "x", ms=34, mew=4.0, color=style.INK, zorder=7,
                     visible=False)
        return {"window": window, "txt": txt, "lamp": lamp, "bar": bar, "w": mw, "x": x,
                "in_xy": (mx + mw / 2, my + mh)}

    # -------------------------------------------------------------- paths of moving jobs
    def _loop_point(self, p):
        """Snap a port to the loop's centre line (ports already lie on it)."""
        return p

    def _loop_path(self, a, b):
        """Points along the loop clockwise from port a to port b."""
        lx0, lx1, ly0, ly1 = self.lx0, self.lx1, self.ly0, self.ly1
        corners = [(lx1, ly1), (lx1, ly0), (lx0, ly0), (lx0, ly1)]      # clockwise after the top run

        def pos(p):  # distance along the loop from the top-left corner, clockwise
            x, y = p
            w, h = lx1 - lx0, ly1 - ly0
            if abs(y - ly1) < 1e-6:
                return x - lx0
            if abs(x - lx1) < 1e-6:
                return w + (ly1 - y)
            if abs(y - ly0) < 1e-6:
                return w + h + (lx1 - x)
            return 2 * w + h + (y - ly0)

        w, h = lx1 - lx0, ly1 - ly0
        per = 2 * (w + h)
        sa, sb = pos(a), pos(b)
        if sb <= sa:
            sb += per
        stops = [w, w + h, 2 * w + h, per, per + w, per + w + h, per + 2 * w + h]
        pts = [a]
        for s, c in zip(stops, corners * 2):
            if sa < s < sb:
                pts.append(c)
        pts.append(b)
        return pts

    def move_path(self, move):
        if move[0] == "arrive":
            dst = self.cells[0]
            start = (self.lx0, self.arrive_from[1])
            return ([self.arrive_from, start] + self._loop_path(start, dst["port"])[1:]
                    + [self._slot_centre(0, move[1])])
        _, k, typ, step, nxt, slot = move
        src = self.cells[k // N_MACHINE]
        out = src["machines"][k % N_MACHINE]["out"]
        if nxt < 0:
            return [out, (src["port"][0], out[1]), src["port"], self.ship_to]
        dst = self.cells[nxt]
        return ([out, (src["port"][0], out[1]), src["port"]] + self._loop_path(src["port"], dst["port"])[1:]
                + [self._slot_centre(nxt, slot)])

    def _slot_centre(self, st, slot):
        c = self.cells[st]
        x, y = c["slot_xy"][slot]
        return (x + c["slot_w"] / 2, y + 1.3)

    # -------------------------------------------------------------- frame
    def update(self, v, clock, counts, note, flash, texts=None):
        self.clock.set_text(clock)
        self.counts.set_text(counts)
        self.note.set_text(note)
        for st, c in self.cells.items():
            asking = flash and v["asking"] == st
            c["frame"].set_edgecolor(style.INK if asking else style.AXIS)
            c["frame"].set_linewidth(2.6 if asking else 1.2)
            for slot, rects in c["pallets"].items():
                n = int(v["q"][st, slot])
                late = bool(v["late"][st, slot]) and n > 0
                over = n > MAX_PALLETS
                for i, r in enumerate(rects):
                    r.set_visible(i < min(n, MAX_PALLETS) and not (over and i == MAX_PALLETS - 1))
                    r.set_facecolor(PALLET_LATE if (late and i == 0) else PALLET)
                c["more"][slot].set_text(f"+{n - MAX_PALLETS + 1}" if over else "")
            for m, mb in enumerate(c["machines"]):
                mv = v["machines"][st * N_MACHINE + m]
                s = mv["state"]
                mb["window"].set_facecolor(IDLE_TRACK if s == IDLE else STATE_STYLE[s][1])
                mb["window"].set_hatch("////" if mv["hatched"] else None)
                mb["lamp"].set_facecolor(LAMP[s])
                mb["txt"].set_text({REPAIR: "Repair", IDLE: "Idle", SETUP: "Setup\n" + mv["label"].split("\n")[0]
                                    if mv["label"] else "Setup"}.get(s, mv["label"]))
                mb["txt"].set_color(WINDOW_TEXT[s])
                mb["bar"].set_width(mb["w"] * (mv["left"] or 0.0))
                mb["x"].set_visible(mv["xmark"])
            disp = v["dispatch"] if flash else None
            if disp is not None and disp[0] == st:
                slot, k = disp[1], disp[2]
                x0, y0 = c["slot_xy"][slot]
                c["ring"].set_xy((x0, y0))
                c["ring"].set_visible(True)
                c["arrow"].xy = c["machines"][k % N_MACHINE]["in_xy"] if GRID[st][0] == "bottom" else \
                    (c["machines"][k % N_MACHINE]["in_xy"][0], c["machines"][k % N_MACHINE]["in_xy"][1] + 0.2)
                c["arrow"].set_position((x0 + c["slot_w"] / 2, y0 + (0.0 if GRID[st][0] == "top" else 2.7)))
                c["arrow"].set_visible(True)
            else:
                c["ring"].set_visible(False)
                c["arrow"].set_visible(False)
        for i, (box, txt) in enumerate(self.tokens):
            if i < len(v["transit"]):
                mv = v["transit"][i]
                x, y = _polyline_at(self.move_path(mv), v["frac"])
                box.set_x(x - 1.3)
                box.set_y(y - 1.3)
                txt.set_position((x, y))
                txt.set_text(str((mv[1] if mv[0] == "arrive" else mv[2]) + 1))
                box.set_visible(True)
                txt.set_visible(True)
            else:
                box.set_visible(False)
                txt.set_visible(False)
        texts = texts or {}
        for key, b in self.bubbles.items():
            if key in texts:
                b.set_text(texts[key])
                b.set_visible(True)
            else:
                b.set_visible(False)


def build_figure():
    plt = style.setup()
    import matplotlib.patches as mp
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor("white")
    real = Panel(fig, [0.012, 0.135, 0.482, 0.725], "Simulator", style.REAL, False, conveyor=False)
    dream = Panel(fig, [0.506, 0.135, 0.482, 0.725], "World model", style.DREAM, True, conveyor=False)
    tl = fig.add_axes([0.012, 0.062, 0.976, 0.026])
    tl.axis("off")
    renderer = fig.canvas.get_renderer()
    items = [dict(fc=STATE_STYLE[WORK][1]), "Processing", dict(fc=STATE_STYLE[SETUP][1]), "Setup",
             dict(fc=STATE_STYLE[REPAIR][1]), "Repair", dict(fc=IDLE_TRACK), "Idle",
             dict(fc=IDLE_TRACK, hatch="////"), "Infeasible",
             dict(fc=PALLET, small=True), "Waiting job", dict(fc=PALLET_LATE, small=True), "Late job"]
    x, y = 0.012, 0.024
    for it in items:
        if isinstance(it, dict):
            w, h = (0.0095, 0.017) if it.get("small") else (0.016, 0.026)
            fig.patches.append(mp.Rectangle((x, y - h / 2), w, h, transform=fig.transFigure, fc=it["fc"],
                                            ec="none" if it.get("small") else "#bdbdbd", lw=0.8,
                                            hatch=it.get("hatch")))
            x += w + 0.005
        else:
            t = fig.text(x, y, it, fontsize=14, va="center", color=style.INK2)
            x += t.get_window_extent(renderer).width / fig.bbox.width + 0.018
    return plt, fig, real, dream, tl


def draw_timeline(tl, context, length, j, frac, first=0, accuracy=""):
    """Decisions first..length-1 as ticks; the watched ones grey, the predicted ones violet; the
    prediction's accuracy so far at the right."""
    from matplotlib.patches import Rectangle
    tl.cla()
    tl.axis("off")
    tl.set_xlim(first - 0.5, length - 0.5)
    tl.set_ylim(0, 1)
    pos = j - 1 + frac if j > first else float(first)
    for i in range(first, length):
        dream = i >= context
        done = i <= pos + 1e-9
        c = (style.DREAM if dream else style.REAL) if done else ("#d9d3f7" if dream else "#dddddd")
        tl.add_patch(Rectangle((i - 0.42, 0.15), 0.84, 0.7, fc=c, ec="none"))
    tl.axvline(context - 0.5, color=style.INK, lw=2)
    tl.text(first - 0.42, 1.25, "Context", fontsize=16, color=style.INK2, va="bottom", clip_on=False)
    tl.text(context - 0.08, 1.25, "Open-loop prediction", fontsize=16, color=style.INK2, va="bottom", clip_on=False)
    tl.text(length - 0.5, 1.25, accuracy, fontsize=18, fontweight="bold", color=style.DREAM, ha="right",
            va="bottom", clip_on=False)


def header_note(real, dream, i, context, rv, dv):
    """The world model's clock against the simulator's (WIP is compared in the counts below)."""
    if i < context and dv["decision"] < context:
        return ""
    diff = dv["tau"] - rv["tau"]
    if abs(diff) < TOL:
        return ""
    return f"Clock {abs(diff):.0f} min {'behind' if diff < 0 else 'ahead of'} simulator"


def accuracy_text(r2, context, i, j, frac):
    """The R2 (window_data) at the predicted decision the frame shows (decision j once the frame
    shows it) and its change from the decision before."""
    last = j if (frac >= 1.0 and j >= context) else i
    if last < context:
        return ""
    now = round(float(r2[last - context]), 2)
    head = f"Prediction R\u00b2: {now:.2f}"
    if last == context:
        return head
    d = round(now - round(float(r2[last - context - 1]), 2), 2)
    sign = "+" if d > 0 else ("\u2212" if d < 0 else "\u00b1")
    return f"{head} ({sign}{abs(d):.2f})"


def render(win, out, fps=30, sec_per_decision=1.4, hold_start=1.5, hold_end=4.0, still=None):
    import matplotlib
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter
    plt, fig, real_p, dream_p, tl = build_figure()
    real, dream = Side(win, "real"), Side(win, "dream")
    context, length = int(win["context"]), len(win["t_real"])
    clock0 = float(win["clock0"])
    # decisions of the context shown: CONTEXT_SHARE of the decisions on screen (as the F1 still)
    first = max(0, context - int(round(int(win["horizon"]) * CONTEXT_SHARE / (1.0 - CONTEXT_SHARE))))


    def frame(j, frac, phase):
        rv, dv = real.view(j, frac, conveyor=False), dream.view(j, frac, conveyor=False)
        flash = j > 0 and frac < 0.45 and phase in ("watch", "dream")
        i = rv["decision"]
        real_p.update(rv, clock_text(clock0 + rv["tau"]), f"WIP {rv['wip']}   Late {rv['overdue']}", "", flash)
        dream_p.update(dv, clock_text(clock0 + dv["tau"]), f"WIP {dv['wip']}   Late {dv['overdue']}",
                       header_note(real, dream, i, context, rv, dv) if i >= context else "", flash,
                       bubbles(real, dream, rv, dv, context))
        draw_timeline(tl, context, length, j, frac, first,
                      accuracy_text(win["r2"], context, i, j, frac))

    frames = schedule(context, length, fps, sec_per_decision, hold_start, hold_end, first)
    if still:
        hit = [i for i in range(context, length)
               if any(dream.ms[i, k] == REPAIR and dream.ms[i - 1, k] != REPAIR for k in range(N_MACHINES))]
        j = (hit[0] + 1) if hit else context + 2
        frame(min(j, length - 1), 0.5, "dream")
        fig.savefig(still, dpi=100)
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=6000, extra_args=["-pix_fmt", "yuv420p"])
    if out:
        with writer.saving(fig, out, dpi=100):
            for j, frac, phase in frames:
                frame(j, frac, phase)
                writer.grab_frame()
    plt.close(fig)
    return len(frames) / fps


# ------------------------------------------------------------------ poster version (viz/poster.py)
POSTER_WINDOW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "results", "r7_cont", "video", "factory_window.pkl")


def still_interval(dream, context, length):
    """The interval render() draws as its still: the one after the first decision at which the
    world model starts a repair in the predicted part."""
    hit = [i for i in range(context, length)
           if any(dream.ms[i, k] == REPAIR and dream.ms[i - 1, k] != REPAIR for k in range(N_MACHINES))]
    return min((hit[0] + 1) if hit else context + 2, length - 1)


def poster(w, h, window=POSTER_WINDOW):
    """The still of Video 1 for the poster's title slide, w x h inches with every text at 10 or
    12 pt: the same frame (still_interval, halfway), both shops with their stations, machines,
    progress bars and waiting jobs, the world model's breakdown bubble, a legend and the decision
    bar. Left out at this size: the queue racks' headers, the conveyor, the header counts and the
    other bubbles."""
    import pickle
    import matplotlib.patches as mp
    plt = style.poster()
    with open(window, "rb") as f:
        win = pickle.load(f)
    real, dream = Side(win, "real"), Side(win, "dream")
    context, length = int(win["context"]), len(win["t_real"])
    j = still_interval(dream, context, length)
    views = {"real": real.view(j, 0.5), "dream": dream.view(j, 0.5)}
    i = views["real"]["decision"]
    bub = {key[1]: text for key, text in bubbles(real, dream, views["real"], views["dream"], context).items()
           if key[0] == "machine" and text.startswith(("Breaks down", "Breakdown"))}

    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    m, pgap, head, foot, sgap = 0.1, 0.22, 0.3, 0.46, 0.1     # inches
    pw = (w - 2 * m - pgap) / 2
    sw, sh = (pw - sgap) / 2, (h - 2 * m - head - foot - sgap) / 2
    mx_pad, mgap, mh = 0.08, 0.12, 0.55
    mw = (sw - 2 * mx_pad - mgap) / 2
    sq, sqg = 0.1, 0.035                                      # waiting-job squares

    for p, (side, title, color) in enumerate((("real", "Simulator", style.REAL),
                                              ("dream", "World model", style.DREAM))):
        v = views[side]
        px = m + p * (pw + pgap)
        ax.text(px, h - m, title, fontsize=12, fontweight="bold", color=color, va="top", ha="left")
        clock = int(round(float(win["clock0"]) + v["tau"]))
        ax.text(px + pw, h - m - 0.02, f"Day {clock // 1440 + 1}, {clock % 1440 // 60:02d}:{clock % 60:02d}",
                fontsize=10, color=style.INK2, va="top", ha="right")
        for st, (row, col) in enumerate(GRID):
            x = px + col * (sw + sgap)
            y = m + foot + (sh + sgap if row == "top" else 0.0)
            ax.add_patch(mp.FancyBboxPatch((x, y), sw, sh, boxstyle="round,pad=0,rounding_size=0.06",
                                           fc="#fafafa", ec=style.AXIS, lw=0.8, zorder=1))
            ax.text(x + 0.07, y + sh - 0.06, f"Station {st + 1}", fontsize=10, fontweight="bold", color=style.INK,
                    va="top", ha="left", zorder=3)
            ax.text(x + sw - 0.07, y + sh - 0.06, STATION_NOTE[st], fontsize=10, color=style.INK2, va="top",
                    ha="right", zorder=3)
            my = y + sh - 0.45 - mh                           # machine bottom
            for mm in range(N_MACHINE):
                k = st * N_MACHINE + mm
                mv = v["machines"][k]
                s = mv["state"]
                mx = x + mx_pad + mm * (mw + mgap)
                ax.text(mx, y + sh - 0.27, f"Machine {k + 1}", fontsize=10, color=style.INK2, va="top", ha="left",
                        zorder=3)
                ax.add_patch(mp.FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0,rounding_size=0.05",
                                               fc=HOUSING, ec=HOUSING_EDGE, lw=0.9, zorder=3))
                ax.add_patch(mp.Rectangle((mx + 0.05, my + mh - 0.1), mw - 0.1, 0.055, fc=PANEL, ec="none",
                                          zorder=4))
                ax.add_patch(mp.FancyBboxPatch((mx + 0.05, my + 0.05), mw - 0.1, mh - 0.18,
                                               boxstyle="round,pad=0,rounding_size=0.03",
                                               fc=IDLE_TRACK if s == IDLE else STATE_STYLE[s][1], ec="#9aa1a9",
                                               lw=0.6, zorder=4))
                label = mv["label"]
                text = {REPAIR: "Repair", IDLE: "Idle",
                        SETUP: "Setup\n" + label.split("\n")[0] if label else "Setup"}.get(s, label)
                ax.text(mx + mw / 2, my + 0.05 + (mh - 0.18) / 2, text, fontsize=10, fontweight="bold",
                        color=WINDOW_TEXT[s], ha="center", va="center", linespacing=1.1, zorder=6)
                ax.add_patch(mp.Rectangle((mx, my - 0.09), mw, 0.04, fc="#ececec", ec="none", zorder=3))
                ax.add_patch(mp.Rectangle((mx, my - 0.09), mw * (mv["left"] or 0.0), 0.04, fc=style.INK2,
                                          ec="none", zorder=4))
                if side == "dream" and k in bub:
                    ax.annotate(bub[k], (mx + mw / 2, my), (x + sw / 2 - 0.05, y + 0.2), fontsize=10,
                                color=style.INK, ha="center", va="center", zorder=20, annotation_clip=False,
                                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.12", fc="#fffdf2",
                                          ec=style.INK, lw=0.8),
                                arrowprops=dict(arrowstyle="wedge,tail_width=0.6,shrink_factor=0.5", fc="#fffdf2",
                                                ec=style.INK, lw=0.8, shrinkA=0, shrinkB=1))
            n = int(v["q"][st].sum())                         # waiting jobs, one square each
            free = my - 0.09 - y
            for c in range(n):
                ax.add_patch(mp.Rectangle((x + mx_pad + c * (sq + sqg), y + (free - sq) / 2), sq, sq, fc=PALLET,
                                          ec="none", zorder=4))

    # legend (below the simulator) and the decision bar (below the world model)
    yb = m + 0.13
    renderer = fig.canvas.get_renderer()
    x = m
    for fc, name in ((STATE_STYLE[WORK][1], "Processing"), (STATE_STYLE[SETUP][1], "Setup"),
                     (STATE_STYLE[REPAIR][1], "Repair"), (PALLET, "Waiting job")):
        ax.add_patch(mp.Rectangle((x, yb - 0.06), 0.12, 0.12, fc=fc, ec="none"))
        t = ax.text(x + 0.17, yb, name, fontsize=10, color=style.INK2, va="center", ha="left")
        x += 0.17 + t.get_window_extent(renderer).width / fig.dpi + 0.18
    first = max(0, context - int(round(int(win["horizon"]) * CONTEXT_SHARE / (1.0 - CONTEXT_SHARE))))
    x0 = m + pw + pgap
    tw = pw / (length - first)
    pos = j - 1 + 0.5
    for d in range(first, length):
        dreamt, done = d >= context, d <= pos + 1e-9
        c = (style.DREAM if dreamt else style.REAL) if done else ("#d9d3f7" if dreamt else "#dddddd")
        ax.add_patch(mp.Rectangle((x0 + (d - first + 0.08) * tw, m + 0.06), 0.84 * tw, 0.14, fc=c, ec="none"))
    xc = x0 + (context - first) * tw
    ax.plot([xc, xc], [m + 0.03, m + 0.42], color=style.INK, lw=1.2)
    ax.text(x0 + 0.08 * tw, m + 0.25, "Context", fontsize=10, color=style.INK2, va="bottom", ha="left")
    ax.text(xc + 0.06, m + 0.25, "Open-loop prediction", fontsize=10, color=style.INK2, va="bottom", ha="left")
    return fig


def main():
    from viz.checkpoint import load_agent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--gantt", default=None, help="F1 json (default: <logdir>/figs/gantt_breakdown.json)")
    ap.add_argument("--sec-per-decision", type=float, default=1.4)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--device", default=None)
    ap.add_argument("--still-only", action="store_true", help="write the still only (layout check)")
    ap.add_argument("--window-cache", default=None, help="pickle of the window (skips the model when it exists)")
    ap.add_argument("--out", default=None, help="mp4 path (default: <logdir>/video/factory_breakdown.mp4)")
    args = ap.parse_args()
    import pickle
    gpath = args.gantt or os.path.join(args.logdir, "figs", "gantt_breakdown.json")
    with open(gpath, encoding="utf-8") as f:
        gantt = json.load(f)
    win = None
    if args.window_cache and os.path.exists(args.window_cache):
        with open(args.window_cache, "rb") as f:
            win = pickle.load(f)
        if "r2" not in win:                       # cached before the R2 readout: rebuild it
            win = None
    if win is None:
        cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
        win = window_data(agent, cfg, gantt)
        if args.window_cache:
            with open(args.window_cache, "wb") as f:
                pickle.dump(win, f)
    agree, persist = state_agreement(win)
    assert abs(agree - gantt["state_match"]) < 1e-9, "the window differs from F1's"
    out = args.out or os.path.join(args.logdir, "video", "factory_breakdown.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    base = os.path.splitext(out)[0]
    seconds = render(win, None if args.still_only else out, args.fps, args.sec_per_decision, still=base + ".png")
    if args.still_only:
        print("still", base + ".png")
        return
    summary = {"checkpoint": args.ckpt, "window": "breakdown", "seed": int(win["seed"]), "start": int(win["start"]),
               "context": int(win["context"]), "horizon": int(win["horizon"]), "seconds": round(seconds, 1),
               "real_hours": float(win["t_real"][-1] / 60), "dream_hours": float(win["t_dream"][-1] / 60),
               "state_match": agree, "no_change_baseline": persist,
               "r2": [round(float(x), 4) for x in win["r2"]], "r2_values": int(win["n_values"]),
               "drawing": {"id": drawing_id(), "files": list(DRAWING_FILES)},
               "dream_violations": len(win["violations"]["dream"]), "real_violations": len(win["violations"]["real"]),
               "mp4": out}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
