"""Twenty dreams from one belief, against what really happened (F4), project_plan.md 5.2.

The world model's next state is drawn at random (the stochastic latent of the prior,
r2dreamer rssm.py), so the same start and the same actions give different dreams. Here
the start is the agent's posterior at the cut, filtered from the first decision of the
trajectory (viz/rollout.py), repeated N_DREAMS times; every copy gets the real actions
(open loop) for imag_horizon decisions, the stretch imagination training uses.

Figure: the window of the Gantt chart F1 (viz/gantt.py, --window breakdown: a breakdown
starts after the cut and the dreams predict it; read from <figs>/gantt_breakdown.json). Same
trajectory and start latent as F1 (the posterior drawn once with seed 0). Two quantities read back from the states
(viz/decode.py): jobs in the shop (WIP) and machines under repair. Dreamed counts are
rounded to whole jobs and machines. The band is the range of the N dreams, the line in it
their median, the dark line the real shop. The dotted line is the model's reading of the
observed decisions (the decoder applied to the posterior): the dreams start from that
belief, not from the real state, so an error already there carries into every dream.

Coverage (json only; the figure shows the window): on the trajectories of F2 (viz/accuracy.py: learned policy and noisy ATCS, eval.days,
eval.seed, the same random cuts), the share of (cut, decision ahead) where the real value lies
within the range of the N dreams. If the real outcome were one more draw from the same
distribution, it would fall outside the range of N draws with chance 2/(N+1), so the
reference coverage is (N-1)/(N+1) (19/21 = 90.5% for N = 20). Integer counts tie, which
only raises the coverage of a well-calibrated model. The json also has the error of the
dreams' median per decision ahead and of the reading at the cut, which tells an error the
model starts from apart from one its dreams grow.

  python -m viz.dream_band --logdir results/r6_main --ckpt best.pt
Writes <logdir>/figs/f4_dream_band.{pdf,png}, dream_band.json and dream_band.npz.
"""
import argparse
import json
import os

import numpy as np
import torch

from viz import style
from viz.decode import REPAIR, machine_states, shop_counts

N_DREAMS = 20                   # project_plan.md 5.2 F4
QUANTITIES = (("wip", "(a) WIP"), ("repair", "(b) Machines in repair"))


def quantities(states):
    """{'wip', 'repair'} counts from observations (..., 311); dreamed WIP is rounded."""
    wip, _ = shop_counts(states)
    return {"wip": np.rint(np.clip(wip, 0.0, None)), "repair": (machine_states(states) == REPAIR).sum(-1)}


@torch.no_grad()
def dreams(agent, episode, post, cuts, horizon, n, chunk):
    """States of n dreams from the posterior at each cut, fed the real actions after it.
    Returns (len(cuts), n, horizon, 311). `chunk` bounds the dreams run at once."""
    from agent.evaluate import window_batch
    from viz.rollout import start_latent, open_loop_from
    cuts = np.asarray(cuts)
    out = []
    per = max(1, chunk // n)
    for i in range(0, len(cuts), per):
        c = cuts[i:i + per]
        data = window_batch(episode, c, horizon + 1, agent.device)
        stoch, deter = start_latent(post, c)
        rep = lambda x: x.repeat_interleave(n, 0)
        pred = open_loop_from(agent, (rep(stoch), rep(deter)), rep(data["action"][:, 1:]))
        out.append(pred["state"].float().cpu().numpy().reshape(len(c), n, horizon, -1))
    return np.concatenate(out)


@torch.no_grad()
def reconstruct(agent, post, cuts):
    """The decoder applied to the posterior at each cut (what the model believes it sees). (W, 311)"""
    from torch.amp import autocast
    from dreamer import COMPUTE_DTYPE
    idx = torch.as_tensor(np.asarray(cuts), dtype=torch.long, device=post[1].device)
    with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
        state = agent.decoder(post[0][idx][:, None], post[1][idx][:, None])["state"].mode()
    return state[:, 0].float().cpu().numpy()


def errors(real, dreamed, real_cut, recon_cut):
    """Median dream against the real value per step (bias, MAE), and the reconstruction at the cut."""
    med = np.median(dreamed, 1)
    return {"bias_per_h": (med - real).mean(0), "mae_per_h": np.abs(med - real).mean(0),
            "recon_bias": float((recon_cut - real_cut).mean()), "recon_mae": float(np.abs(recon_cut - real_cut).mean())}


def coverage(real, dreamed):
    """real (W, H), dreamed (W, N, H): share inside [min, max] of the dreams, per step."""
    inside = (real >= dreamed.min(1)) & (real <= dreamed.max(1))
    return inside.mean(0)


# ------------------------------------------------------------------ figure
def plot(win, horizon, n, base):
    plt = style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.15, wspace=0.25)
    ctx = win["context"]
    x_real = np.arange(-ctx + 1, horizon + 1)           # 0 = the cut, the last observed decision
    x_pred = np.arange(1, horizon + 1)
    for ax, (key, title) in zip(axes, QUANTITIES):
        d, r = win["dream"][key], win["real"][key]      # (n, horizon), (ctx + horizon,)
        rec = win["recon"][key]                         # the model's reading of the observed decisions
        lo, hi, med = d.min(0), d.max(0), np.median(d, 0)
        # every dream starts from the model's belief at the cut, read back by the decoder
        xs = np.concatenate([[0], x_pred])
        b0 = rec[-1]
        ax.fill_between(xs, np.r_[b0, lo], np.r_[b0, hi], color=style.DREAM, alpha=0.18, lw=0)
        ax.plot(xs, np.r_[b0, med], color=style.DREAM, lw=1.6)
        ax.plot(x_real[:ctx], rec, color=style.DREAM, lw=1.2, ls=(0, (1, 1.5)))
        ax.plot(x_real, r, color=style.REAL, lw=2.0, marker="o", ms=2.6)
        ax.axvline(0, color=style.AXIS, lw=1.0, zorder=0)
        top = max(float(hi.max()), float(r.max()), float(rec.max()))
        bot = min(float(lo.min()), float(r.min()), float(rec.min()))
        span = max(top - bot, 1.0)
        ax.set_ylim(bot - 0.12 * span, top + 0.22 * span)
        ax.set_xlim(x_real[0], horizon)
        ax.set_title(title)
        ax.set_xlabel("Decisions")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    keys = [Line2D([], [], color=style.REAL, lw=2.0, marker="o", ms=2.6),
            Line2D([], [], color=style.DREAM, lw=1.2, ls=(0, (1, 1.5))),
            (Patch(facecolor=style.DREAM, alpha=0.18, lw=0), Line2D([], [], color=style.DREAM, lw=1.6))]
    fig.legend(keys, ["Simulator", "Reconstruction", f"World model, {n} samples"],
               loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=3, handlelength=2.4, columnspacing=1.8)
    return style.save(fig, base)


# ------------------------------------------------------------------ driver
def figure_window(agent, cfg, horizon, n, chunk, gantt):
    """The F1 window (gantt: its json): real path over context + horizon decisions, n dreams after the cut."""
    from agent.evaluate import evaluate_policy
    from viz.rollout import history_posterior
    assert gantt["traj"] == "model" and int(gantt["horizon"]) == horizon, "F1 window of another setting"
    _, ep = evaluate_policy(agent, int(gantt["days"]), int(gantt["seed"]))
    s0, context = int(gantt["start"]), int(gantt["context"])
    cut = s0 + context - 1
    torch.manual_seed(int(gantt["posterior_seed"]))       # as viz/gantt: the same start latent
    post = history_posterior(agent, ep)
    states = dreams(agent, ep, post, [cut], horizon, n, chunk)[0]          # (n, horizon, 311)
    real = ep["state"][s0:s0 + context + horizon]
    recon = quantities(reconstruct(agent, post, np.arange(s0, cut + 1)))  # observed part, cut last
    return {"start": int(s0), "cut": int(cut), "context": int(context),
            "real": quantities(real), "dream": quantities(states), "recon": recon,
            "recon_cut": {k: float(v[-1]) for k, v in recon.items()}}


def coverage_runs(agent, cfg, horizon, n, chunk, n_windows, window_seed=0):
    from viz.accuracy import TRAJS, trajectory
    from viz.rollout import history_posterior
    days, seed = int(cfg.eval.days), int(cfg.eval.seed)
    cov, mpd, spread, err = {}, [], {}, {}
    for traj, _, _ in TRAJS:
        ep = trajectory(agent, cfg, traj, days, seed)
        rng = np.random.default_rng(window_seed)          # the cuts of viz/accuracy.py
        cuts = np.sort(rng.integers(1, len(ep["action"]) - horizon, size=n_windows))
        torch.manual_seed(window_seed)
        post = history_posterior(agent, ep)
        d = quantities(dreams(agent, ep, post, cuts, horizon, n, chunk))           # (W, n, H)
        idx = cuts[:, None] + np.arange(1, horizon + 1)[None]
        r = quantities(ep["state"][idx])                                           # (W, H)
        real_cut, recon = quantities(ep["state"][cuts]), quantities(reconstruct(agent, post, cuts))
        cov[traj] = {k: coverage(r[k], d[k]) for k in r}
        spread[traj] = {k: (d[k].max(1) - d[k].min(1)).mean(0) for k in r}
        err[traj] = {k: errors(r[k], d[k], real_cut[k], recon[k]) for k in r}
        mpd.append(float(np.mean(ep["dt"][1:])))
    return cov, spread, err, float(np.mean(mpd))


def main():
    from viz.checkpoint import load_agent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--dreams", type=int, default=N_DREAMS)
    ap.add_argument("--windows", type=int, default=512, help="cuts per trajectory for the coverage (as F2)")
    ap.add_argument("--gantt", default=None, help="F1 json of the window (default: <figs>/gantt_breakdown.json)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    ap.add_argument("--replot", action="store_true", help="redraw from dream_band.json/.npz without the model")
    args = ap.parse_args()
    if args.replot:
        out = args.out or os.path.join(args.logdir, "figs")
        with open(os.path.join(out, "dream_band.json"), encoding="utf-8") as f:
            s = json.load(f)
        z = np.load(os.path.join(out, "dream_band.npz"))
        keys = [k for k, _ in QUANTITIES]
        win = {part: {k: z[f"window_{part}_{k}"] for k in keys} for part in ("real", "dream", "recon")}
        win["context"] = int(s["window"]["cut"]) - int(s["window"]["start"]) + 1
        plot(win, int(s["horizon"]), int(s["dreams"]), os.path.join(out, "f4_dream_band"))
        print("redrawn", out)
        return
    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    agent.eval()
    horizon = int(cfg.model.imag_horizon)
    chunk = int(cfg.batch_size) * int(cfg.batch_length)   # at most as many dreams at once as training imagines
    out = args.out or os.path.join(args.logdir, "figs")
    with open(args.gantt or os.path.join(out, "gantt_breakdown.json"), encoding="utf-8") as f:
        gantt = json.load(f)
    win = figure_window(agent, cfg, horizon, args.dreams, chunk, gantt)
    cov, spread, err, mpd = coverage_runs(agent, cfg, horizon, args.dreams, chunk, args.windows)
    os.makedirs(out, exist_ok=True)
    plot(win, horizon, args.dreams, os.path.join(out, "f4_dream_band"))
    rnd = lambda v: [round(float(x), 4) for x in v]
    w_real, w_dream = win["real"], win["dream"]
    ctx = win["context"]
    summary = {
        "checkpoint": os.path.join(args.logdir, args.ckpt), "dreams": args.dreams, "horizon": horizon,
        "nominal_coverage": (args.dreams - 1) / (args.dreams + 1), "minutes_per_decision": mpd,
        "window": {"start": win["start"], "cut": win["cut"], "days": int(gantt["days"]), "seed": int(gantt["seed"]),
                   "real_after_cut": {k: rnd(w_real[k][ctx:]) for k in w_real},
                   "dream_min": {k: rnd(w_dream[k].min(0)) for k in w_dream},
                   "dream_max": {k: rnd(w_dream[k].max(0)) for k in w_dream},
                   "inside": {k: float(((w_real[k][ctx:] >= w_dream[k].min(0)) &
                                        (w_real[k][ctx:] <= w_dream[k].max(0))).mean()) for k in w_real},
                   "real_at_cut": {k: float(w_real[k][ctx - 1]) for k in w_real},
                   "recon_at_cut": win["recon_cut"]},
        "errors": {t: {k: {a: (rnd(b) if isinstance(b, np.ndarray) else round(b, 4)) for a, b in e.items()}
                       for k, e in c.items()} for t, c in err.items()},
        "coverage": {t: {k: {"per_h": rnd(v), "mean": float(np.mean(v))} for k, v in c.items()}
                     for t, c in cov.items()},
        "range_width": {t: {k: {"per_h": rnd(v), "mean": float(np.mean(v))} for k, v in c.items()}
                        for t, c in spread.items()},
        "windows": args.windows, "trajectory_days": int(cfg.eval.days)}
    with open(os.path.join(out, "dream_band.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(os.path.join(out, "dream_band.npz"),
                        **{f"window_{s}_{k}": v for s, q in (("real", w_real), ("dream", w_dream),
                                                             ("recon", win["recon"])) for k, v in q.items()},
                        **{f"coverage_{t}_{k}": v for t, c in cov.items() for k, v in c.items()})
    print(json.dumps({"window": {k: summary["window"][k] for k in ("inside", "real_at_cut", "recon_at_cut")},
                      "coverage": {t: {k: round(v["mean"], 3) for k, v in c.items()}
                                   for t, c in summary["coverage"].items()},
                      "errors": {t: {k: {a: e[a] for a in ("recon_bias", "recon_mae")} |
                                     {"bias_h1": e["bias_per_h"][0], "bias_h15": e["bias_per_h"][-1],
                                      "mae_h1": e["mae_per_h"][0], "mae_h15": e["mae_per_h"][-1]}
                                     for k, e in c.items()} for t, c in summary["errors"].items()}}, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
