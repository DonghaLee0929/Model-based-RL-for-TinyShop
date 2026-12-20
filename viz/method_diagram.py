"""Method overview: how our method (Ours) trains, drawn after DreamerV3 (Hafner et al., arXiv v2)
Fig. 3, "Training process of Dreamer".

(a) World model learning on replayed decisions 1-3: the encoder reads the observation x_t (shop
    state and the mask of the slot-machine actions: the vector card, and the shop it describes), the RSSM keeps a
    deterministic state h_t and a stochastic state z_t, and the decoder reconstructs x_t. The
    action a_t and the observed machine events e_t+1 (repair flags that changed) drive the
    transition (agent/model.py, ShopDreamer._cal_grad). The shop pictures are the F1 window:
    x_t is the simulator's state at its last three observed decisions, and x^_t the world
    model's reconstruction there, decoded from the posterior of results/<run>/best.pt and drawn
    with the same code (viz/factory_movie.py).
(b) Actor-critic learning in imagination: from the posterior of a replayed decision the policy
    acts on the predicted mask, the machine events are sampled from the event head,
    and the heads give the tardiness accrued, the time to the next decision and the value
    (ShopDreamer._actor_critic, _imagine, imag_step).
(c) The training loop (agent/dreamerv3.py): the collector steps collect.processes PyDES
    processes with a copy of the policy on the CPU and fills the replay; the learner updates
    at the train ratio and sends the weights back every sync_every updates; validation keeps
    the selected model.
Every number comes from the run's config.yaml and the code's constants.

  python -m viz.method_diagram --logdir results/r7_cont --parts      (reconstruction, GPU, ~2 min)
  python -m viz.method_diagram --logdir results/r7_cont              (pictures and figure, CPU)
Writes <logdir>/figs/f0_method.{pdf,png}; the pictures and their check in <logdir>/figs/f0_parts/.
The shop pictures are redrawn on every run with V1's current drawing (viz/factory_movie.py, as V1:
no conveyor) from the reconstruction kept in f0_parts/recon.npz, and parts.json records the drawing
id (factory_movie.drawing_id) that video/make_video.py compares with V1's.
"""
import argparse
import json
import os

import numpy as np

from viz import style

INK, INK2 = style.INK, style.INK2
GREY_BOX = "#eeeeee"
REPAIR_RED = "#ec4647"      # the repair colour of the Gantt chart and the shop pictures
N_SHOWN = 3                 # decisions drawn in (a), as in DreamerV3's figure
IMG_W, CARD_W, CARD_H = 13.0, 6.6, 9.0   # drawing units: shop picture width, observation card size


# ------------------------------------------------------------------ shop pictures (GPU once)
def obs_view(side, i):
    """viz/factory_movie.Panel view of the observation at decision i itself (before its action)."""
    from tinyshop.env import N_MACHINE
    from viz.decode import N_MACHINES, WORK, SETUP
    from viz.factory_movie import STEP
    machines = []
    for k in range(N_MACHINES):
        s, st = int(side.ms[i, k]), k // N_MACHINE
        label = ""
        if s in (WORK, SETUP):
            typ, rnd = int(side.types[i, k]), int(side.rounds[i, k])
            label = f"Type {typ + 1}\nStep {STEP[(st, rnd)]}" if typ >= 0 and (st, rnd) in STEP else ""
        machines.append({"state": s, "label": label, "left": None, "hatched": False, "xmark": False, "viol": None})
    return {"tau": float(side.t[i]), "q": side.q[i].copy(), "late": side.head_late[i], "wip": int(side.wip[i]),
            "overdue": int(side.overdue[i]), "machines": machines, "asking": int(side.stations[i]),
            "dispatch": None, "transit": [], "frac": 1.0, "decision": i}


def make_parts(logdir, ckpt, folder, device=None):
    """The world model's reconstruction of the F1 window (GPU), kept in folder/recon.npz, then
    the pictures (draw_parts)."""
    import pickle
    import torch
    from viz.checkpoint import load_agent
    cfg, agent, _ = load_agent(logdir, ckpt, device)
    from torch.amp import autocast
    from dreamer import COMPUTE_DTYPE
    from tools import to_f32
    from agent.evaluate import evaluate_policy
    from viz.rollout import history_posterior
    with open(os.path.join(logdir, "figs", "gantt_breakdown.json"), encoding="utf-8") as f:
        g = json.load(f)
    with open(os.path.join(logdir, "video", "factory_window.pkl"), "rb") as f:
        win = pickle.load(f)
    agent.eval()
    _, ep = evaluate_policy(agent, int(g["days"]), int(g["seed"]))
    s0, n, c = int(win["start"]), len(win["t_real"]), int(win["context"])
    assert np.allclose(ep["state"][s0:s0 + n], win["real_states"]), "the run is not F1's"
    torch.manual_seed(int(g["posterior_seed"]))
    with torch.no_grad():
        stoch, deter = history_posterior(agent, ep)
        idx = torch.arange(s0, s0 + n, device=deter.device)
        with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
            rec = to_f32(agent.decoder(stoch[idx][None], deter[idx][None])["state"].mode())[0].cpu().numpy()
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, "recon.npz"), rec=rec, start=s0,
                        checkpoint=os.path.join(logdir, ckpt), posterior_seed=int(g["posterior_seed"]))
    return draw_parts(logdir, folder)


def draw_parts(logdir, folder):
    """Pictures of the simulator's shop (x1..) and of the world model's reconstruction (xhat1..) at
    the last N_SHOWN observed decisions of the F1 window, drawn with V1's Panel as it is now, and
    parts.json with the check and the drawing id. CPU: the reconstruction comes from recon.npz."""
    import pickle
    from viz.decode import machine_states, queue_counts
    from viz.factory_movie import Side, Panel, drawing_id, DRAWING_FILES
    z = np.load(os.path.join(folder, "recon.npz"))
    with open(os.path.join(logdir, "video", "factory_window.pkl"), "rb") as f:
        win = pickle.load(f)
    s0, c, rec = int(win["start"]), int(win["context"]), z["rec"]
    assert int(z["start"]) == s0 and len(rec) == len(win["t_real"]), "recon.npz is not the F1 window: run --parts"
    rwin = dict(win, dream_states=rec, t_dream=win["t_real"], violations={"real": [], "dream": []})
    real, recon = Side(rwin, "real"), Side(rwin, "dream")
    shown = list(range(c - N_SHOWN, c))                       # the last observed decisions

    plt = style.setup()
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    panel = Panel(fig, [0.012, 0.135, 0.482, 0.725], "", style.REAL, False, conveyor=False)
    for t in fig.texts:
        t.set_visible(False)
    bbox = panel.ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    os.makedirs(folder, exist_ok=True)
    check = []
    for k, i in enumerate(shown, start=1):
        for side, name in ((real, f"x{k}"), (recon, f"xhat{k}")):
            panel.update(obs_view(side, i), "", "", "", True)
            fig.savefig(os.path.join(folder, name + ".png"), dpi=100, bbox_inches=bbox)
        ms_r, ms_d = machine_states(win["real_states"][i]), machine_states(rec[i])
        q_r = np.rint(queue_counts(win["real_states"][i])).astype(int)
        q_d = np.clip(np.rint(queue_counts(rec[i])), 0, None).astype(int)
        check.append({"picture": k, "window_decision": i, "run_decision": s0 + i,
                      "machine_states_same": int((ms_r == ms_d).sum()), "machines": int(ms_r.size),
                      "queue_slots_same": int((q_r == q_d).sum()), "queue_slots": int(q_r.size)})
    plt.close(fig)
    out = {"checkpoint": str(z["checkpoint"]), "window": "F1 (gantt_breakdown.json)",
           "posterior_seed": int(z["posterior_seed"]), "pictures": check,
           "drawing": {"id": drawing_id(), "files": list(DRAWING_FILES)}}
    with open(os.path.join(folder, "parts.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return out


# ------------------------------------------------------------------ drawing primitives
class Canvas:
    def __init__(self, ax, xlim, ylim):
        self.ax = ax
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

    def rbox(self, x0, y0, w, h, fc, ec, lw=1.6, r=1.2, z=2):
        from matplotlib.patches import FancyBboxPatch
        self.ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc=fc, ec=ec, lw=lw, zorder=z))

    def text(self, x, y, s, fs=11, color=INK, ha="center", va="center", **kw):
        self.ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=8, **kw)

    def line(self, xs, ys, color, lw=2.2, z=1):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="round")

    def arrow(self, a, b, color, lw=2.2, rad=0.0, z=3, head=12):
        from matplotlib.patches import FancyArrowPatch
        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                          connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))

    def curve(self, pts, color, lw=2.2, z=1, arrow=False):
        """Smooth path through control points (cubic Bezier: start, c1, c2, end)."""
        from matplotlib.patches import FancyArrowPatch, PathPatch
        from matplotlib.path import Path
        path = Path(pts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        if arrow:
            self.ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=12, color=color, lw=lw,
                                              zorder=z))
        else:
            self.ax.add_patch(PathPatch(path, fc="none", ec=color, lw=lw, zorder=z, capstyle="round"))

    def trapezoid(self, cx, y0, w_bot, w_top, h, label, fc, ec, fs=12.5, lw=2.0):
        from matplotlib.patches import Polygon
        pts = [(cx - w_bot / 2, y0), (cx + w_bot / 2, y0), (cx + w_top / 2, y0 + h), (cx - w_top / 2, y0 + h)]
        self.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=4, joinstyle="round"))
        self.text(cx, y0 + h / 2, label, fs=fs, color=ec, weight="bold")

    def image(self, path, x0, y0, w):
        import matplotlib.pyplot as plt
        img = plt.imread(path)
        h = w * img.shape[0] / img.shape[1]
        self.ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), zorder=5, interpolation="antialiased")
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=INK, lw=1.8, zorder=6))
        return h

    def card(self, x0, y0, w, h, n):
        """The observation vector [q_1 ... q_n]."""
        self.rbox(x0, y0, w, h, "white", INK, lw=2.0, r=0.9, z=7)
        cx = x0 + w / 2
        bl, br, top, bot = x0 + 0.9, x0 + w - 0.9, y0 + h - 1.0, y0 + 1.0
        for xb, d in ((bl, 0.45), (br, -0.45)):
            self.line([xb + d, xb, xb, xb + d], [top, top, bot, bot], INK2, lw=0.9, z=8)
        self.text(cx, top - 1.1, r"$q_1$", fs=8.5, color=INK2)
        self.text(cx, (top + bot) / 2, r"$\vdots$", fs=8.5, color=INK2)
        self.text(cx, bot + 1.1, rf"$q_{{{n}}}$", fs=8.5, color=INK2)

    def grid(self, x0, y0, s, cells=((0, 0), (1, 2), (2, 1), (3, 3))):
        """The stochastic state: a categorical grid with one-hot cells, as in DreamerV3."""
        from matplotlib.patches import Rectangle
        k = s / 4
        for r in range(4):
            for col in range(4):
                fc = INK if (r, col) in cells else "white"
                self.ax.add_patch(Rectangle((x0 + col * k, y0 + s - (r + 1) * k), k, k, fc=fc, ec="#9a9a9a",
                                            lw=0.8, zorder=5))
        self.ax.add_patch(Rectangle((x0, y0), s, s, fc="none", ec=INK, lw=1.6, zorder=6))

    def dispatch_icon(self, cx, cy):
        """An action: a job sent to a machine."""
        self.rbox(cx - 3.3, cy - 0.8, 1.6, 1.6, "#9aa1a9", "#9aa1a9", lw=0.5, r=0.3, z=6)
        self.arrow((cx - 1.4, cy), (cx + 0.6, cy), style.SECOND, lw=1.8, head=9, z=6)
        self.rbox(cx + 0.9, cy - 1.4, 3.0, 2.8, tint(style.SECOND, 0.25), style.SECOND, lw=1.6, r=0.5, z=6)

    def event_icon(self, cx, cy):
        """A machine event: a machine whose repair lamp changed."""
        self.rbox(cx - 1.5, cy - 1.4, 3.0, 2.8, "#e6e9ed", "#7d848c", lw=1.4, r=0.5, z=6)
        self.ax.plot([cx], [cy + 2.2], marker="o", ms=6, color=REPAIR_RED, zorder=7)
        self.line([cx, cx], [cy + 1.4, cy + 2.0], "#7d848c", lw=1.2, z=6)


def tint(color, share):
    c = color.lstrip("#")
    rgb = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    return "#" + "".join(f"{round(255 - (255 - v) * share):02x}" for v in rgb)


def latent(cv, gx, y0, k, label_z=True, fs=15, lw=2.2):
    """Grey box with h_k above z_k; returns anchor points."""
    D = style.DREAM
    cv.rbox(gx - 5.2, y0, 10.4, 21.0, GREY_BOX, GREY_BOX, lw=0, r=1.6, z=1)
    cv.rbox(gx - 4.0, y0 + 11.6, 8.0, 7.6, tint(D, 0.22), D, lw=lw, r=1.4, z=3)
    cv.text(gx, y0 + 15.4, f"$h_{{{k}}}$", fs=fs, color=D)
    cv.grid(gx - 3.3, y0 + 1.7, 6.6)
    cv.arrow((gx, y0 + 11.6), (gx, y0 + 8.45), D, lw=lw * 2.0 / 2.2)
    if label_z:
        cv.text(gx - 6.8, y0 + 4.6, f"$z_{{{k}}}$", fs=fs, ha="right")
    return {"h_r": (gx + 4.0, y0 + 15.4), "h_l": (gx - 4.0, y0 + 15.4), "h_t": (gx, y0 + 19.2),
            "z_r": (gx + 3.4, y0 + 5.0), "z_b": (gx - 1.2, y0 + 1.6), "box_b": (gx + 3.0, y0 + 0.4)}


def transition(cv, a, b, ytop, icon=True, label=None, event_label=None, fs=15, lw=2.4):
    """h_k -> h_k+1 with z_k and the action and event merging in, as DreamerV3 draws it."""
    D = style.DREAM
    x0, y = a["h_r"]
    x1 = b["h_l"][0]
    xm = x0 + 0.62 * (x1 - x0)
    cv.arrow((x0, y), (x1, y), D, lw=lw)
    zx, zy = a["z_r"]
    cv.curve([(zx, zy), (zx + 6.0, zy), (xm - 6.5, y - 1.0), (xm, y)], D, lw=lw)
    cv.curve([(xm - 5.0, ytop), (xm - 5.0, y + 4.5), (xm - 3.0, y), (xm, y)], D, lw=lw)
    if icon:
        cv.dispatch_icon(xm - 7.2, ytop + 3.2)
        cv.event_icon(xm - 0.4, ytop + 3.0)
        if label:
            cv.text(xm - 12.2, ytop + 3.4, label, fs=fs, color=style.SECOND, ha="right")
        if event_label:
            cv.text(xm + 1.8, ytop + 2.6, event_label, fs=fs, color=INK, ha="left")


# ------------------------------------------------------------------ panels
def panel_a(cv, parts, n_obs):
    D = style.DREAM
    gxs = [16.0, 52.0, 88.0]
    y_lat = 30.0
    anchors = []
    for k, gx in enumerate(gxs, start=1):
        lat = latent(cv, gx, y_lat, k)
        anchors.append(lat)
        # x_k: the card over the shop picture, left; x^_k right
        for side, x0, name, sub in ((-1, gx - 17.0, f"x{k}", f"$x_{k}$"), (1, gx + 1.4, f"xhat{k}", rf"$\hat{{x}}_{k}$")):
            ih = cv.image(os.path.join(parts, name + ".png"), x0 + 3.2, 4.6, IMG_W)
            cv.card(x0, 1.6, CARD_W, CARD_H, n_obs)
            cv.text(x0 + 8.4, -1.6, sub, fs=15)
            cx = x0 + 7.5
            if side < 0:
                cv.trapezoid(cx, 19.0, 11.6, 7.4, 6.6, "enc", tint(D, 0.10), D)
                cv.line([cx - 4.8, cx - 4.8], [1.6 + CARD_H, 19.0], D, lw=2.0)
                cv.line([cx + 4.8, cx + 4.8], [4.6 + ih, 19.0], D, lw=2.0)
                cv.curve([(cx, 25.6), (cx, 28.5), (gx - 3.4, 30.0), (gx - 2.6, y_lat + 1.75)], D, lw=2.2, arrow=True, z=4)
            else:
                cv.trapezoid(cx, 19.0, 11.6, 7.4, 6.6, "dec", tint(D, 0.38), D)
                cv.curve([(gx + 4.2, y_lat + 0.8), (gx + 5.6, y_lat - 1.0), (cx, 28.0), (cx, 25.6)], D, lw=2.2, z=1)
                cv.arrow((cx - 4.8, 19.0), (cx - 4.8, 1.6 + CARD_H + 0.05), D, lw=2.0)
                cv.arrow((cx + 4.8, 19.0), (cx + 4.8, 4.6 + ih + 0.05), D, lw=2.0)
    for i in range(len(gxs) - 1):
        transition(cv, anchors[i], anchors[i + 1], 59.0, label=f"$a_{i + 1}$", event_label=f"$e_{i + 2}$")


def panel_b(cv, parts, n_obs, H):
    D, P = style.DREAM, style.SECOND
    gxs = [12.0, 38.0, 64.0]
    y_lat = 30.0
    anchors = []
    for k, gx in enumerate(gxs, start=1):
        anchors.append(latent(cv, gx, y_lat, k))
    # x_1 and the encoder under the first step only
    x0 = gxs[0] - 7.5
    ih = cv.image(os.path.join(parts, "x3.png"), x0 + 3.2, 4.6, IMG_W)
    cv.card(x0, 1.6, CARD_W, CARD_H, n_obs)
    cv.text(x0 + 8.4, -1.6, r"$x_1$", fs=15)
    cx = x0 + 7.5
    cv.trapezoid(cx, 19.0, 11.6, 7.4, 6.6, "enc", tint(D, 0.10), D)
    cv.line([cx - 4.8, cx - 4.8], [1.6 + CARD_H, 19.0], D, lw=2.0)
    cv.line([cx + 4.8, cx + 4.8], [4.6 + ih, 19.0], D, lw=2.0)
    cv.arrow((cx, 25.6), (gxs[0], y_lat + 1.65), D, lw=2.2)
    # outputs of every imagined step, fanned out of h_k
    for k, (gx, a) in enumerate(zip(gxs, anchors), start=1):
        x, y = a["h_t"]
        outs = [(rf"$v_{k}$", P, 0.0, 0.0)]
        if k > 1:
            outs = [(rf"$\hat{{r}}_{k}$", D, -8.6, -10.4), (rf"$\Delta\hat{{t}}_{k}$", D, -4.3, -5.2)] + outs
        if k < len(gxs):
            outs.append((rf"$a_{k}$", P, 4.3, 5.2))
        for label, color, dx, lx in outs:
            cv.arrow((x + 0.35 * dx, y), (x + dx, y + 7.4), color, lw=2.2)
            cv.text(x + lx, y + 9.8, label, fs=14, color=color)
    for i in range(len(gxs) - 1):
        transition(cv, anchors[i], anchors[i + 1], 62.0, label=None, event_label=rf"$\hat{{e}}_{i + 2}$")
    cv.text(gxs[-1] + 7.0, y_lat + 15.4, r"$\cdots$", fs=15, color=INK2, ha="left")
    cv.text((gxs[1] + gxs[2]) / 2 + 6, 2.0, f"H = {H} imagined decisions", fs=11, color=INK2)
    cv.text((gxs[1] + gxs[2]) / 2 + 6, -1.6, r"$a_k\sim\pi(\cdot\,|\,h_k, z_k, \hat{m}_k)$", fs=11, color=INK2)


def plot(cfg, parts, base):
    plt = style.setup()
    from viz.decode import N_MACHINES
    from tinyshop.env import STATE_DIM, N_DISPATCH
    n_obs = STATE_DIM + N_DISPATCH               # the state and the mask entries of the dispatching actions
    W, Hf = 13.0, 8.1
    fig = plt.figure(figsize=(W, Hf))
    wa, wb = 7.55, 5.15
    ha = wa * 73.0 / 110.0                       # canvas (a): x -2..108, y -4..69
    ax_a = fig.add_axes([0.08 / W, (Hf - 0.32 - ha) / Hf, wa / W, ha / Hf])
    ax_b = fig.add_axes([(0.08 + wa + 0.12) / W, (Hf - 0.32 - ha) / Hf, wb / W, ha / Hf])
    ax_c = fig.add_axes([0.13 / W, 0.1 / Hf, 12.74 / W, 1.76 / Hf])
    a = Canvas(ax_a, (-2, 108), (-4, 69))
    b = Canvas(ax_b, (-1, 74.5), (-4, 69))
    c = Canvas(ax_c, (0.5, 131), (-3, 15))
    panel_a(a, parts, n_obs)
    panel_b(b, parts, n_obs, int(cfg.model.imag_horizon))
    panel_c(c, cfg)
    for ax, title in ((ax_a, "(a) World model learning"), (ax_b, "(b) Actor-critic learning in imagination"),
                      (ax_c, "(c) Training loop")):
        ax.text(0.0, 1.0, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=12,
                weight="bold", color=INK)
    r = cfg.model.rssm
    key = (rf"$x$: {n_obs} values     $h$: {int(r.deter):,}     "
           rf"$z$: {int(r.stoch)} × {int(r.discrete)}     $a$: {N_DISPATCH} actions     $e$: {N_MACHINES} machine events     "
           r"$\hat{r}$: reward     $\Delta\hat{t}$: time to next decision     "
           r"$\hat{m}$: mask     $\pi$: policy     $v$: value")
    fig.text(0.5, 2.36 / Hf, key, ha="center", va="center", fontsize=9.5, color=INK2)
    return style.save(fig, base)


# ------------------------------------------------------------------ panel (c), training loop
def _box(cv, x, y, w, h, color, fill, lw=1.4):
    cv.rbox(x - w / 2, y - h / 2, w, h, tint(color, fill), color, lw=lw, r=0.6)
    return (x, y, w, h)


def edge(b, side, off=0.0):
    x, y, w, h = b
    return {"t": (x + off, y + h / 2), "b": (x + off, y - h / 2),
            "l": (x - w / 2, y + off), "r": (x + w / 2, y + off)}[side]


def panel_c(cv, cfg):
    R, D, P = style.REAL, style.DREAM, style.SECOND
    n = int(cfg.collect.processes)
    B, T, H = int(cfg.batch_size), int(cfg.batch_length), int(cfg.model.imag_horizon)
    y = 8.0
    t = lambda x, yy, s, **k: cv.text(x, yy, s, **{"fs": 9.5, "color": INK2, **k})
    sim = _box(cv, 11, y, 20.0, 8.4, R, 0.10)
    t(11, y + 1.6, f"PyDES, {n} processes", fs=10, color=INK, weight="bold")
    t(11, y - 1.6, "policy copy on CPU")
    rep = _box(cv, 35, y, 17.0, 8.4, R, 0.10)
    t(35, y + 1.6, "Replay", fs=10, color=INK, weight="bold")
    t(35, y - 1.6, f"{int(cfg.buffer_steps):,} decisions")
    wm = _box(cv, 57, y, 15.0, 8.4, D, 0.14)
    t(57, y + 1.6, "World model", fs=10, color=INK, weight="bold")
    t(57, y - 1.6, f"batch {B} × {T}")
    im = _box(cv, 78, y, 15.0, 8.4, D, 0.14)
    t(78, y + 1.6, "Imagination", fs=10, color=INK, weight="bold")
    t(78, y - 1.6, f"{B * T:,} starts × {H}")
    ac = _box(cv, 99, y, 15.0, 8.4, P, 0.18)
    t(99, y + 1.6, "Actor-critic", fs=10, color=INK, weight="bold")
    t(99, y - 1.6, r"$\pi$,  $v$", fs=10.5, color=INK)
    val = _box(cv, 122.5, y, 16.0, 8.4, P, 0.06, lw=1.0)
    t(122.5, y + 1.6, "Validation", fs=10, color=INK, weight="bold")
    t(122.5, y - 1.6, f"{len(cfg.validation.seeds)} seeds")
    t(110.75, y + 5.6, f"every {int(cfg.validation.every):,}\nupdates", fs=8.5)
    cv.arrow(edge(sim, "r"), edge(rep, "l"), R, lw=1.6, head=10)
    t(23.5, y + 5.6, r"$x,\ a,\ r,\ \Delta t$", fs=10, color=INK)
    cv.arrow(edge(rep, "r"), edge(wm, "l"), R, lw=1.6, head=10)
    t(46.75, y + 5.6, f"{int(cfg.dreamerv3.train_ratio)} replayed per\ncollected decision", fs=8.5)
    cv.arrow(edge(wm, "r"), edge(im, "l"), D, lw=1.6, head=10)
    cv.arrow(edge(im, "r"), edge(ac, "l"), D, lw=1.6, head=10)
    from matplotlib.patches import FancyArrowPatch
    cv.ax.add_patch(FancyArrowPatch(edge(ac, "r"), edge(val, "l"), arrowstyle="-|>", mutation_scale=10, color=P,
                                    lw=1.3, linestyle="--", zorder=3, shrinkA=0, shrinkB=0))
    a = edge(ac, "b")
    b = edge(sim, "b")
    cv.line([a[0], a[0], b[0]], [a[1], a[1] - 4.2, a[1] - 4.2], P, lw=1.6)
    cv.arrow((b[0], a[1] - 4.2), b, P, lw=1.6, head=10)
    t((a[0] + b[0]) / 2, a[1] - 5.8, f"policy weights every {int(cfg.dreamerv3.sync_every)} updates")


# ------------------------------------------------------------------ poster version (viz/poster.py)
POSTER_RUN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r7_cont")
POSTER_KEY = ((r"$x$", "observation"), (r"$h$", "deterministic state"), (r"$z$", "stochastic state"),
              (r"$a$", "action"), (r"$e$", "machine events"), (r"$\hat{r}$", "reward"),
              (r"$\Delta\hat{t}$", "time to next decision"), (r"$\hat{m}$", "mask"),
              (r"$v$", "value"), (r"$\pi$", "policy"))


def shop_icon(cv, x0, y0, w, states):
    """A shop without text: the four stations as in the HW2 layout (1 2 above, 3 4 below), each
    with its two machines coloured by state. Returns the height."""
    from viz.factory_movie import GRID
    from viz.gantt import STATE_STYLE, IDLE_TRACK
    from viz.decode import IDLE
    hgt = 0.72 * w
    cv.rbox(x0, y0, w, hgt, "#fafafa", INK, lw=1.0, r=0.6, z=5)
    pad = 0.6
    cw, ch = (w - 3 * pad) / 2, (hgt - 3 * pad) / 2
    mw = min(0.4 * cw, 0.8 * ch)
    for st, (row, col) in enumerate(GRID):
        cx = x0 + pad + col * (cw + pad)
        cy = y0 + pad + (ch + pad if row == "top" else 0.0)
        cv.rbox(cx, cy, cw, ch, "white", "#b5b5b5", lw=0.6, r=0.25, z=6)
        for m in range(2):
            s = int(states[st * 2 + m])
            mx = cx + (cw - 2 * mw) / 3 * (m + 1) + m * mw
            cv.rbox(mx, cy + (ch - mw) / 2, mw, mw, IDLE_TRACK if s == IDLE else STATE_STYLE[s][1], "#7d848c",
                    lw=0.5, r=0.15, z=7)
    return hgt


def poster_panel_a(cv, icons):
    """Panel (a) for the poster: as panel_a, each observation and reconstruction a shop icon."""
    D = style.DREAM
    gxs = [16.0, 52.0, 88.0]
    y_lat, y_enc, y_ico = 30.0, 17.0, 3.0
    anchors = []
    for k, gx in enumerate(gxs, start=1):
        anchors.append(latent(cv, gx, y_lat, k, fs=12, lw=1.6))
        for side, cx, sub in ((-1, gx - 9.5, f"$x_{k}$"), (1, gx + 8.9, rf"$\hat{{x}}_{k}$")):
            top = y_ico + shop_icon(cv, cx - 5.5, y_ico, 11.0, icons[k - 1])
            cv.text(cx, y_ico - 3.2, sub, fs=12)
            if side < 0:
                cv.trapezoid(cx, y_enc, 11.6, 7.4, 6.6, "enc", tint(D, 0.10), D, fs=10, lw=1.4)
                cv.arrow((cx, top + 0.4), (cx, y_enc), D, lw=1.6, head=8)
                cv.curve([(cx, y_enc + 6.6), (cx, y_enc + 10.5), (gx - 3.4, y_lat - 1.0), (gx - 2.6, y_lat + 1.75)],
                         D, lw=1.6, arrow=True, z=4)
            else:
                cv.trapezoid(cx, y_enc, 11.6, 7.4, 6.6, "dec", tint(D, 0.38), D, fs=10, lw=1.4)
                cv.curve([(gx + 4.2, y_lat + 0.8), (gx + 5.6, y_lat - 1.0), (cx, y_enc + 10.0), (cx, y_enc + 6.6)],
                         D, lw=1.6, z=1)
                cv.arrow((cx, y_enc), (cx, top + 0.4), D, lw=1.6, head=8)
    for i in range(len(gxs) - 1):
        transition(cv, anchors[i], anchors[i + 1], 59.0, label=f"$a_{i + 1}$", event_label=f"$e_{i + 2}$", fs=12,
                   lw=1.7)


def poster_panel_b(cv, icon, H, B, T):
    """Panel (b) for the poster: as panel_b, the start observation a shop icon. The note under the
    drawing gives the imagination's size: H decisions ahead, one trajectory from each of the B x T
    real states of a replayed batch (B sequences of T decisions)."""
    D, P = style.DREAM, style.SECOND
    gxs = [12.0, 38.0, 64.0]
    y_lat, y_enc, y_ico = 30.0, 17.0, 3.0
    anchors = [latent(cv, gx, y_lat, k, fs=12, lw=1.6) for k, gx in enumerate(gxs, start=1)]
    cx = gxs[0]
    top = y_ico + shop_icon(cv, cx - 5.5, y_ico, 11.0, icon)
    cv.text(cx, y_ico - 3.2, r"$x_1$", fs=12)
    cv.trapezoid(cx, y_enc, 11.6, 7.4, 6.6, "enc", tint(D, 0.10), D, fs=10, lw=1.4)
    cv.arrow((cx, top + 0.4), (cx, y_enc), D, lw=1.6, head=8)
    cv.arrow((cx, y_enc + 6.6), (cx, y_lat + 1.65), D, lw=1.6, head=8)
    for k, (gx, a) in enumerate(zip(gxs, anchors), start=1):
        x, y = a["h_t"]
        outs = [(rf"$v_{k}$", P, 0.0, 0.0)]
        if k > 1:
            outs = [(rf"$\hat{{r}}_{k}$", D, -9.8, -12.2), (rf"$\Delta\hat{{t}}_{k}$", D, -4.6, -5.8)] + outs
        if k < len(gxs):
            outs.append((rf"$a_{k}$", P, 5.2, 6.5))
        for label, color, dx, lx in outs:
            cv.arrow((x + 0.35 * dx, y), (x + dx, y + 7.4), color, lw=1.6, head=8)
            cv.text(x + lx, y + 9.8, label, fs=12, color=color)
    for i in range(len(gxs) - 1):
        transition(cv, anchors[i], anchors[i + 1], 62.0, label=None, event_label=rf"$\hat{{e}}_{i + 2}$", fs=12,
                   lw=1.7)
    cv.text(gxs[-1] + 7.0, y_lat + 15.4, r"$\cdots$", fs=12, color=INK2, ha="left")
    note = [f"H = {H} imagined decisions", f"{B * T:,} trajectories at once,",
            f"from {B} sequences × {T} real states", r"$a_k\sim\pi(\cdot\,|\,h_k, z_k, \hat{m}_k)$"]
    for i, text in enumerate(note):                 # centred under h2-h3, clear of the key on the right
        cv.text((gxs[1] + gxs[2]) / 2 - 1, y_ico + 4.5 * (len(note) - 1 - i), text, fs=10, color=INK2)


def _text_width(text, size):
    """Width of a line of figure text, in inches."""
    import matplotlib.pyplot as plt
    f = plt.figure(figsize=(1, 1))
    t = f.text(0, 0, text, fontsize=size)
    f.canvas.draw()
    width = t.get_window_extent().width / f.dpi
    plt.close(f)
    return width


def poster(w, h, logdir=POSTER_RUN):
    """F0 for the poster (slide 6), at most w x h inches with text at 10 and 12 pt: panels (a) and
    (b) side by side and a key of the symbols on the right. The drawing scales to whichever of the
    width and the height runs out first, and the figure is as large as the drawing. The shop
    pictures would carry text far below 10 pt, so every observation is a shop icon of its machine
    states (the F1 window's decisions of f0_parts; the reconstructions' machine states equal the
    simulator's there, as parts.json records). Panel (c), the training loop, is left out."""
    import pickle
    from agent.model import load_config
    from viz.decode import machine_states
    plt = style.poster()
    cfg = load_config(os.path.join(logdir, "config.yaml"))
    with open(os.path.join(logdir, "video", "factory_window.pkl"), "rb") as f:
        win = pickle.load(f)
    with open(os.path.join(logdir, "figs", "f0_parts", "parts.json"), encoding="utf-8") as f:
        pics = json.load(f)["pictures"]
    if any(p["machine_states_same"] != p["machines"] for p in pics):
        raise SystemExit("F0 poster: a reconstruction's machine states differ from the simulator's")
    icons = [machine_states(win["real_states"][p["window_decision"]]) for p in pics]
    title_h, bottom, gap, sym_w = 0.3, 0.02, 0.2, 0.3
    key_w = sym_w + max(_text_width(what, 10) for _, what in POSTER_KEY) + 0.05
    unit = min((h - title_h - bottom) / 73.0, (w - 2 * gap - key_w) / 185.5)   # inches per drawing unit
    wa, wb = 110.0 * unit, 75.5 * unit
    w, h = wa + wb + 2 * gap + key_w, title_h + 73.0 * unit + bottom          # the drawing's size
    fig = plt.figure(figsize=(w, h))
    ch = 73.0 * unit / h
    ax_a = fig.add_axes([0.0, bottom / h, wa / w, ch])
    ax_b = fig.add_axes([(wa + gap) / w, bottom / h, wb / w, ch])
    poster_panel_a(Canvas(ax_a, (-2, 108), (-4, 69)), icons)
    poster_panel_b(Canvas(ax_b, (-1, 74.5), (-4, 69)), icons[-1], int(cfg.model.imag_horizon),
                   int(cfg.batch_size), int(cfg.batch_length))
    from matplotlib.transforms import offset_copy
    for ax, title in ((ax_a, "(a) World model learning"), (ax_b, "(b) Actor-critic learning in imagination")):
        ax.text(0.0, 1.0, title, transform=offset_copy(ax.transAxes, fig=fig, y=0.06, units="inches"),
                ha="left", va="bottom", fontsize=12, weight="bold", color=INK)     # 0.06 in clear of the drawing
    xk = (wa + wb + 2 * gap) / w
    line = 0.21 / h
    y0 = (bottom + 73.0 * unit / 2) / h + line * (len(POSTER_KEY) - 1) / 2
    for i, (sym, what) in enumerate(POSTER_KEY):
        fig.text(xk, y0 - i * line, sym, fontsize=10, color=INK, va="center", ha="left")
        fig.text(xk + sym_w / w, y0 - i * line, what, fontsize=10, color=INK2, va="center", ha="left")
    return fig


def main():
    from agent.model import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--parts", action="store_true", help="reconstruct the shop pictures' window first (loads the model)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    cfg = load_config(os.path.join(args.logdir, "config.yaml"))
    out = args.out or os.path.join(args.logdir, "figs")
    parts = os.path.join(out, "f0_parts")
    if args.parts or not os.path.exists(os.path.join(parts, "recon.npz")):
        print(json.dumps(make_parts(args.logdir, args.ckpt, parts, args.device), indent=1))
    else:                                       # every run: the pictures with V1's drawing as it is now
        print(json.dumps(draw_parts(args.logdir, parts), indent=1))
    print("saved", *plot(cfg, parts, os.path.join(out, "f0_method")))


if __name__ == "__main__":
    main()
