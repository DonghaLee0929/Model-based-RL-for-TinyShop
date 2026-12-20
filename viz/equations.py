"""The reward and the loss equations of the world model and the actor and
critic, as images, numbered (1), (2)-(5), (6)-(8) in reading order.

The reward is env reward_accrual (tinyshop/env.py, tinyshop/shop.py accrue): the number of overdue
unfinished jobs n_overdue(tau), integrated from this decision (tau_t) to the next (tau_t+1), in hours, negated;
summed over a run it is minus the total tardiness, unfinished jobs included (scripts/check_env.py).
In imagination r and c are the world model's predictions, hence the hats in (6).

The terms are the ones agent/model.py computes (ShopDreamer._cal_grad, _actor_critic) with the
scales of the 50M configuration (third_party/r2dreamer/configs/model, configs/default.yaml):
every prediction term 1.0, dynamics KL 1.0, representation KL 0.1, free nats 1; lambda 0.95,
discount 0.997 per decision (horizon 333), entropy scale 3e-4, returns scaled by the 5th-95th
percentile range (EMA). Symbols as in the method figure (viz/method_diagram.py): x state and mask, h deterministic
and z stochastic latent, a action, e machine events, r reward, Delta t time to the next decision,
m mask, c continuation, s = (h, z).

  python -m viz.equations [--out results/diagrams]
Writes eq_reward.{pdf,png}, eq_world_model.{pdf,png} and eq_actor_critic.{pdf,png}.
"""
import argparse
import os

from viz.style import INK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REWARD = [
    r"$r_t = -\int_{\tau_t}^{\tau_{t+1}} n_{\mathrm{overdue}}(\tau)\, d\tau$",
]
WORLD_MODEL = [
    r"$h_t = f_\phi(h_{t-1},\, z_{t-1},\, a_{t-1},\, e_t),\qquad z_t \sim q_\phi(z_t \mid h_t, x_t),"
    r"\qquad \hat{z}_t \sim p_\phi(\hat{z}_t \mid h_t)$",
    r"$\mathcal{L}(\phi) = \mathcal{L}_{\mathrm{pred}} + 1.0\,\mathcal{L}_{\mathrm{dyn}}"
    r" + 0.1\,\mathcal{L}_{\mathrm{rep}}$",
    r"$\mathcal{L}_{\mathrm{pred}} = -\ln p_\phi(x_t \mid s_t) - \ln p_\phi(r_t \mid s_t)"
    r" - \ln p_\phi(\Delta t_t \mid s_t) - \ln p_\phi(m_t \mid s_t) - \ln p_\phi(c_t \mid s_t)"
    r" - \ln p_\phi(e_{t+1} \mid s_t, a_t)$",
    r"$\mathcal{L}_{\mathrm{dyn}} = \max\left(1,\ \mathrm{KL}\left[\mathrm{sg}(q_\phi(z_t \mid h_t, x_t))"
    r"\ \|\ p_\phi(z_t \mid h_t)\right]\right),\qquad"
    r"\mathcal{L}_{\mathrm{rep}} = \max\left(1,\ \mathrm{KL}\left[q_\phi(z_t \mid h_t, x_t)"
    r"\ \|\ \mathrm{sg}(p_\phi(z_t \mid h_t))\right]\right)$",
]
ACTOR_CRITIC = [
    r"$R^\lambda_t = \hat{r}_t + \gamma\, \hat{c}_t \left[(1-\lambda)\, v_\psi(s_{t+1}) + \lambda R^\lambda_{t+1}\right],"
    r"\qquad \lambda = 0.95,\ \ \gamma = 1 - 1/333$",
    r"$\mathcal{L}(\psi) = -\sum_t \ln p_\psi\left(R^\lambda_t \mid s_t\right)$",
    r"$\mathcal{L}(\theta) = -\sum_t \left[\mathrm{sg}\left(\frac{R^\lambda_t - v_\psi(s_t)}{\max(1,\, S)}\right)"
    r"\ln \pi_\theta(a_t \mid s_t) + \eta\, \mathrm{H}\left[\pi_\theta(\cdot \mid s_t)\right]\right],"
    r"\qquad \eta = 3 \times 10^{-4}$",
]


def render(lines, base, size=15, gap=0.62):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"mathtext.fontset": "cm", "font.size": size})
    fig = plt.figure(figsize=(12, gap * len(lines) + 0.2))
    for i, text in enumerate(lines):
        fig.text(0.01, 1 - (i + 0.5) / len(lines), text, ha="left", va="center", color=INK, fontsize=size)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.04, transparent=True)
    fig.savefig(base + ".png", bbox_inches="tight", pad_inches=0.04, dpi=400, transparent=True)
    plt.close(fig)
    return base + ".pdf", base + ".png"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diagrams"))
    args = ap.parse_args()
    print("saved", *render(REWARD, os.path.join(args.out, "eq_reward")))
    print("saved", *render(WORLD_MODEL, os.path.join(args.out, "eq_world_model")))
    print("saved", *render(ACTOR_CRITIC, os.path.join(args.out, "eq_actor_critic"), gap=0.72))


if __name__ == "__main__":
    main()
