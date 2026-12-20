"""World-model error against how far ahead it predicts, and over the whole stretch
imagination training uses (the cumulative figure). The per-step curves are drawn by
viz/components.py, on the same trajectories and cuts; this file keeps their numbers in
accuracy.json and .npz.

For each PyDES trajectory the model filters its posterior from the first decision
(viz/rollout.py, as the agent's latent while acting) and at `windows` random cuts
predicts the next imag_horizon decisions from the real actions alone (open loop).
One trajectory, eval.days long, eval seed: the run's policy in PyDES
(agent/evaluate.evaluate_policy); --replot draws the trajectories of TRAJS.

Per decision ahead h = 1..H (accuracy.json curves, viz/components.py draws them):
  elapsed time to the decision     MAE, minutes                naive: the trajectory's mean
  tardiness increment (reward)     MAE, hours                  naive: the trajectory's mean
  machine states (8 machines)      share right                 naive: no machine changes after the cut
  mask (17 entries)                share with every entry right  naive: the mask at the cut
Cumulative figure: per window, the imag_horizon totals of elapsed time and of the tardiness
increment, real against dreamed, with the y = x line.

  python -m viz.accuracy --logdir results/r6_main --ckpt best.pt
Writes <logdir>/figs/cumulative.{pdf,png}, accuracy.json and accuracy.npz (per window and step).
"""
import argparse
import json
import os

import numpy as np
import torch

from viz import style
from viz.decode import machine_states

TRAJS = (("model", "Learned policy", style.DREAM),)   # key, label, colour
FIGURE = "cumulative"


def trajectory(agent, days, seed):
    """The episode arrays of one PyDES run of the learned policy."""
    from agent.evaluate import evaluate_policy
    return evaluate_policy(agent, days, seed)[1]


@torch.no_grad()
def predict(agent, episode, cuts, horizon):
    """Real and dreamed dt, reward, state, mask for the `horizon` decisions after each cut,
    plus the state and mask at the cut. Arrays (windows, horizon, ...)."""
    from agent.evaluate import window_batch
    from viz.rollout import history_posterior, start_latent, open_loop_from
    data = window_batch(episode, cuts, horizon + 1, agent.device)
    pred = open_loop_from(agent, start_latent(history_posterior(agent, episode), cuts), data["action"][:, 1:])
    np_ = lambda x: x.float().cpu().numpy()
    true = {k: np_(data[k][:, 1:]) for k in ("dt", "reward", "state", "mask")}
    dream = {k: np_(pred[k]) for k in ("dt", "reward", "state", "mask")}
    dream["dt"] = np.clip(dream["dt"], 0.0, None)
    return true, dream, {"state": episode["state"][cuts], "mask": episode["mask"][cuts]}


def errors(true, dream, at_cut, episode):
    """Per-step curves (length horizon) for the model and the naive predictors, and the
    per-window totals for the cumulative figure."""
    dt_mean, r_mean = float(np.mean(episode["dt"][1:])), float(np.mean(episode["reward_accrual"][1:]))
    ms_t, ms_d = machine_states(true["state"]), machine_states(dream["state"])
    ms_cut = machine_states(at_cut["state"])[:, None]
    mask_t, mask_d = true["mask"] > 0.5, dream["mask"] > 0.5
    mask_cut = (at_cut["mask"] > 0.5)[:, None]
    curves = {
        "dt_mae_min": np.abs(dream["dt"] - true["dt"])[..., 0].mean(0),
        "dt_mae_min_naive": np.abs(dt_mean - true["dt"])[..., 0].mean(0),
        "reward_mae_h": np.abs(dream["reward"] - true["reward"])[..., 0].mean(0),
        "reward_mae_h_naive": np.abs(r_mean - true["reward"])[..., 0].mean(0),
        "machine_state_acc": (ms_d == ms_t).mean((0, 2)),
        "machine_state_acc_naive": (ms_cut == ms_t).mean((0, 2)),
        "mask_exact": (mask_d == mask_t).all(-1).mean(0),
        "mask_exact_naive": (mask_cut == mask_t).all(-1).mean(0),
    }
    totals = {"elapsed_min_real": true["dt"][..., 0].sum(1), "elapsed_min_dream": dream["dt"][..., 0].sum(1),
              "tardy_h_real": -true["reward"][..., 0].sum(1), "tardy_h_dream": -dream["reward"][..., 0].sum(1)}
    return curves, totals, float(np.mean(episode["dt"][1:]))


# ------------------------------------------------------------------ figures
def plot_cumulative(res, horizon, base):
    plt = style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.3))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.14, wspace=0.3)
    specs = (("elapsed_min", f"(a) Elapsed time, {horizon} decisions (min)"),
             ("tardy_h", f"(b) Tardiness increment, {horizon} decisions (h)"))
    for ax, (key, title) in zip(axes, specs):
        lo, hi = np.inf, -np.inf
        notes = []
        for traj, _, color in TRAJS:
            t = res[traj]["totals"]
            a, b = t[key + "_real"], t[key + "_dream"]
            ax.scatter(a, b, s=14, color=color, alpha=0.5, lw=0.4, edgecolors="white")
            lo, hi = min(lo, a.min(), b.min()), max(hi, a.max(), b.max())
            if a.std() > 0 and b.std() > 0:
                notes.append(f"r = {np.corrcoef(a, b)[0, 1]:.2f}")
        pad = (hi - lo) * 0.03
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=style.BASELINE, lw=1.0, zorder=0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("Simulator")
        ax.set_ylabel("World model")
        ax.text(0.98, 0.03, "\n".join(notes), transform=ax.transAxes, ha="right", va="bottom",
                color=style.INK2, fontsize=style.LABEL_PT)
    return style.save(fig, base)


# ------------------------------------------------------------------ driver
def measure(agent, cfg, days, seed, n_windows, window_seed=0):
    horizon = int(cfg.model.imag_horizon)
    agent.eval()
    torch.manual_seed(window_seed)
    res, per_decision = {}, []
    for traj, label, _ in TRAJS:
        ep = trajectory(agent, days, seed)
        rng = np.random.default_rng(window_seed)
        cuts = np.sort(rng.integers(1, len(ep["action"]) - horizon, size=n_windows))
        true, dream, at_cut = predict(agent, ep, cuts, horizon)
        curves, totals, mpd = errors(true, dream, at_cut, ep)
        res[traj] = {"label": label, "cuts": cuts, "curves": curves, "totals": totals}
        per_decision.append(mpd)
    return res, horizon, float(np.mean(per_decision))


def summary(res, horizon, minutes_per_decision, days, seed, ckpt):
    out = {"horizon": horizon, "days": days, "seed": seed, "checkpoint": ckpt,
           "minutes_per_decision": minutes_per_decision, "trajectories": {}}
    for traj, r in res.items():
        c, t = r["curves"], r["totals"]
        cumulative = {}
        for key in ("elapsed_min", "tardy_h"):
            a, b = t[key + "_real"], t[key + "_dream"]
            cumulative[key] = {"real_mean": float(a.mean()), "dream_mean": float(b.mean()),
                       "mae": float(np.abs(b - a).mean()), "bias": float((b - a).mean()),
                       "corr": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")}
        out["trajectories"][traj] = {
            "label": r["label"], "windows": int(len(r["cuts"])),
            "curves": {k: [round(float(x), 4) for x in v] for k, v in c.items()},
            "at_h": {f"h{h}": {k: round(float(v[h - 1]), 4) for k, v in c.items()} for h in (1, 5, horizon)},
            "cumulative": cumulative}
    return out


def load_saved(out):
    """(res, horizon, minutes per decision) from the accuracy.json and .npz that main() wrote."""
    with open(os.path.join(out, "accuracy.json"), encoding="utf-8") as f:
        s = json.load(f)
    z = np.load(os.path.join(out, "accuracy.npz"))
    res = {}
    for traj, label, _ in TRAJS:
        keys = {k[len(traj) + 1:]: z[k] for k in z.files if k.startswith(traj + "_")}
        curves = {k: keys[k] for k in s["trajectories"][traj]["curves"]}
        totals = {k: v for k, v in keys.items() if k not in curves and k != "cuts"}
        res[traj] = {"label": label, "cuts": keys["cuts"], "curves": curves, "totals": totals}
    return res, int(s["horizon"]), float(s["minutes_per_decision"])


def main():
    from viz.checkpoint import load_agent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--replot", action="store_true", help="redraw from accuracy.json/.npz without the model")
    ap.add_argument("--days", type=int, default=None, help="trajectory length (default: eval.days)")
    ap.add_argument("--seed", type=int, default=None, help="PyDES seed (default: eval.seed)")
    ap.add_argument("--windows", type=int, default=512, help="cuts per trajectory")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    if args.replot:
        out = args.out or os.path.join(args.logdir, "figs")
        res, horizon, mpd = load_saved(out)
        plot_cumulative(res, horizon, os.path.join(out, FIGURE))
        print("redrawn", out)
        return
    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    days = int(cfg.eval.days) if args.days is None else args.days
    seed = int(cfg.eval.seed) if args.seed is None else args.seed
    res, horizon, mpd = measure(agent, cfg, days, seed, args.windows)
    out = args.out or os.path.join(args.logdir, "figs")
    os.makedirs(out, exist_ok=True)
    plot_cumulative(res, horizon, os.path.join(out, FIGURE))
    s = summary(res, horizon, mpd, days, seed, os.path.join(args.logdir, args.ckpt))
    with open(os.path.join(out, "accuracy.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    np.savez_compressed(os.path.join(out, "accuracy.npz"),
                        **{f"{t}_{k}": v for t, r in res.items() for k, v in {**r["curves"], **r["totals"],
                                                                              "cuts": r["cuts"]}.items()})
    for traj, r in s["trajectories"].items():
        print(traj, json.dumps(r["at_h"]), json.dumps(r["cumulative"]))
    print("written", out)


if __name__ == "__main__":
    main()
