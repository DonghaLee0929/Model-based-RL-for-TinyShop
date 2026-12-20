"""The reward (slide 5) and the loss equations of the world model (slide 7) and the actor and
critic (slide 8), as images, numbered (1), (2)-(5), (6)-(8) in reading order.

The reward is env reward_accrual (tinyshop/env.py, tinyshop/shop.py accrue): the number of overdue
unfinished jobs n_overdue(tau), integrated from this decision (tau_t) to the next (tau_t+1), in hours, negated;
summed over a run it is minus the total tardiness, unfinished jobs included (scripts/check_env.py).
In imagination r and c are the world model's predictions, hence the hats in (6).

The terms are the ones agent/model.py computes (ShopDreamer._cal_grad, _actor_critic) with the
scales of the 50M configuration (third_party/r2dreamer/configs/model, configs/default.yaml):
every prediction term 1.0, dynamics KL 1.0, representation KL 0.1, free nats 1; lambda 0.95,
discount 0.997 per decision (horizon 333), entropy scale 3e-4, returns scaled by the 5th-95th
percentile range (EMA). Symbols as in the method figure (F0): x state and mask, h deterministic
and z stochastic latent, a action, e machine events, r reward, Delta t time to the next decision,
m mask, c continuation, s = (h, z).

  python -m viz.equations [--out results/diagrams]
Writes eq_reward.{pdf,png}, eq_world_model.{pdf,png} and eq_actor_critic.{pdf,png}.
"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = "#191919", "#666666"

REWARD = [
    (r"$r_t = -\int_{\tau_t}^{\tau_{t+1}} n_{\mathrm{overdue}}(\tau)\, d\tau$", INK),
]
WORLD_MODEL = [
    (r"$h_t = f_\phi(h_{t-1},\, z_{t-1},\, a_{t-1},\, e_t),\qquad z_t \sim q_\phi(z_t \mid h_t, x_t),"
     r"\qquad \hat{z}_t \sim p_\phi(\hat{z}_t \mid h_t)$", INK),
    (r"$\mathcal{L}(\phi) = \mathcal{L}_{\mathrm{pred}} + 1.0\,\mathcal{L}_{\mathrm{dyn}}"
     r" + 0.1\,\mathcal{L}_{\mathrm{rep}}$", INK),
    (r"$\mathcal{L}_{\mathrm{pred}} = -\ln p_\phi(x_t \mid s_t) - \ln p_\phi(r_t \mid s_t)"
     r" - \ln p_\phi(\Delta t_t \mid s_t) - \ln p_\phi(m_t \mid s_t) - \ln p_\phi(c_t \mid s_t)"
     r" - \ln p_\phi(e_{t+1} \mid s_t, a_t)$", INK),
    (r"$\mathcal{L}_{\mathrm{dyn}} = \max\left(1,\ \mathrm{KL}\left[\mathrm{sg}(q_\phi(z_t \mid h_t, x_t))"
     r"\ \|\ p_\phi(z_t \mid h_t)\right]\right),\qquad"
     r"\mathcal{L}_{\mathrm{rep}} = \max\left(1,\ \mathrm{KL}\left[q_\phi(z_t \mid h_t, x_t)"
     r"\ \|\ \mathrm{sg}(p_\phi(z_t \mid h_t))\right]\right)$", INK),
]
ACTOR_CRITIC = [
    (r"$R^\lambda_t = \hat{r}_t + \gamma\, \hat{c}_t \left[(1-\lambda)\, v_\psi(s_{t+1}) + \lambda R^\lambda_{t+1}\right],"
     r"\qquad \lambda = 0.95,\ \ \gamma = 1 - 1/333$", INK),
    (r"$\mathcal{L}(\psi) = -\sum_t \ln p_\psi\left(R^\lambda_t \mid s_t\right)$", INK),
    (r"$\mathcal{L}(\theta) = -\sum_t \left[\mathrm{sg}\left(\frac{R^\lambda_t - v_\psi(s_t)}{\max(1,\, S)}\right)"
     r"\ln \pi_\theta(a_t \mid s_t) + \eta\, \mathrm{H}\left[\pi_\theta(\cdot \mid s_t)\right]\right],"
     r"\qquad \eta = 3 \times 10^{-4}$", INK),
]


def render(lines, base, size=15, gap=0.62):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.size": size})
    fig = plt.figure(figsize=(12, gap * len(lines) + 0.2))
    for i, (text, color) in enumerate(lines):
        fig.text(0.01, 1 - (i + 0.5) / len(lines), text, ha="left", va="center", color=color, fontsize=size)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.04, transparent=True)
    fig.savefig(base + ".png", bbox_inches="tight", pad_inches=0.04, dpi=400, transparent=True)
    plt.close(fig)
    return base + ".pdf", base + ".png"


def poster_lines(lines, w, h, size=12, gap=0.14, pad=0.04, first=None, labels=None, column=None):
    """The lines at `size` pt for the poster (viz/poster.py), stacked by their own heights with
    `gap` inches between them; the figure is cut to the text, at most w x h. first: number the
    lines (first), (first + 1), ... as in a paper: the figure takes the full width w, the numbers
    stand flush right, each level with the middle of its line, and the block of lines is centred.
    labels: a short name for each line, flush left in grey and level with the line's middle; the
    block then keeps 0.3 in clear of the names too. column: names whose widest sets the width of the
    name column, and the block starts right after it instead of centred, so that two figures with
    the same column (slides 7 and 8) start their equations at the same x."""
    from viz import style
    plt = style.poster()
    plt.rcParams.update({"mathtext.fontset": "cm"})
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_alpha(0)              # transparent: on the slide the lines read as text, not as a white box
    texts = [fig.text(0, 0, text, ha="left", va="top", color=color, fontsize=size) for text, color in lines]
    nums = [] if first is None else [fig.text(0, 0, rf"$({first + i})$", ha="right", va="center", color=INK,
                                              fontsize=size) for i in range(len(lines))]
    names = [fig.text(0, 0, name, ha="left", va="center", color=INK2, fontsize=size) for name in labels or []]
    r = fig.canvas.get_renderer()
    ext = [t.get_window_extent(r) for t in texts]
    bw = max(e.width for e in ext) / fig.dpi
    nw = max((t.get_window_extent(r).width for t in nums), default=0) / fig.dpi
    lw = max((t.get_window_extent(r).width for t in names), default=0) / fig.dpi
    if column:
        probe = [fig.text(0, 0, name, fontsize=size) for name in column]
        lw = max([lw] + [t.get_window_extent(r).width / fig.dpi for t in probe])
        for t in probe:
            t.remove()
    hs = [e.height / fig.dpi for e in ext]
    th = sum(hs) + gap * (len(hs) - 1) + 2 * pad
    if nums or names:
        tw = w
        lo = pad + (lw + 0.3 if names else 0)                # 0.3 in clear of the names
        hi = w - pad - (nw + 0.3 if nums else 0) - bw        # and of the numbers
        x0 = lo if column else min(max((w - bw) / 2, lo), hi)   # after the names, or centred
    else:
        tw, x0 = bw + 2 * pad, pad
        lo = hi = pad
    if tw > w + 1e-6 or th > h + 1e-6 or x0 < lo - 1e-6 or lo > hi + 1e-6:
        need = bw + 2 * pad + (nw + 0.3 if nums else 0) + (lw + 0.3 if names else 0)
        raise SystemExit(f"equations need {need:.2f} x {th:.2f} in, have {w:.2f} x {h:.2f} in")
    fig.set_size_inches(tw, th)
    y = pad
    for i, (t, hh) in enumerate(zip(texts, hs)):
        t.set_position((x0 / tw, 1 - y / th))
        mid = 1 - (y + hh / 2) / th
        if nums:
            nums[i].set_position(((tw - pad) / tw, mid))
        if names:
            names[i].set_position((pad / tw, mid))
        y += hh + gap
    return fig


# what each line is, named on the poster to the left of it (the user asked for labels, 2026-12-20)
WORLD_MODEL_NAMES = ["State-space model", "World model loss", "Prediction loss", "KL losses"]
ACTOR_CRITIC_NAMES = ["\u03bb-return", "Critic loss", "Actor loss"]
REWARD_NAMES = ["Tardiness reward"]


def poster_reward(w, h):
    return poster_lines(REWARD, w, h, first=1, labels=REWARD_NAMES)               # slide 5: (1)


def poster_world_model(w, h):
    return poster_lines(WORLD_MODEL, w, h, first=1 + len(REWARD), labels=WORLD_MODEL_NAMES,  # slide 7: (2)-(5)
                        column=WORLD_MODEL_NAMES + ACTOR_CRITIC_NAMES)


def poster_actor_critic(w, h):
    # the advantage fraction at full size (display style), not shrunk as inline fractions are
    return poster_lines([(t.replace(r"\frac", r"\dfrac"), c) for t, c in ACTOR_CRITIC], w, h,
                        first=1 + len(REWARD) + len(WORLD_MODEL), labels=ACTOR_CRITIC_NAMES,  # slide 8: (6)-(8)
                        column=WORLD_MODEL_NAMES + ACTOR_CRITIC_NAMES)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diagrams"))
    args = ap.parse_args()
    print("saved", *render(REWARD, os.path.join(args.out, "eq_reward")))
    print("saved", *render(WORLD_MODEL, os.path.join(args.out, "eq_world_model")))
    print("saved", *render(ACTOR_CRITIC, os.path.join(args.out, "eq_actor_critic"), gap=0.72))


if __name__ == "__main__":
    main()
