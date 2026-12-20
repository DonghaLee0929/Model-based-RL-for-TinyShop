"""Open-loop accuracy of each quantity the world model predicts (F6; it replaces the old F2).

The trajectory and windows of viz/accuracy.py (TRAJS: the learned policy; eval days and
seed; the same `windows` random cuts and the same torch seed, so the numbers it shares with
accuracy.npz must match). From the posterior at
each cut the model predicts the next imag_horizon decisions from the real actions alone.
Per decision ahead:
  time between decisions       MAE, minutes                 baseline: the run's mean
  remaining processing time    MAE, minutes, machines processing or in setup in both the
                               simulator and the prediction   baseline: the run's mean
  jobs waiting                 MAE per station, jobs        baseline: no change after the cut
  tardiness accrued (reward)   MAE, hours                   baseline: the run's mean
  machine state                share right, 8 machines      baseline: no change
  mask                         share of decisions with all 17 entries right
                                                            baseline: the mask at the cut
  all observed values          the 311 state values and the mask entries of the actions the
                               run can take (the 16 slot-machine pairs), 327 values; the mask's
                               17th entry (tinyshop/env.py NO_ACTION, never allowed, always 0) is
                               left out: variance explained (R2), for each value that
                               changes during the run 1 - MSE / its variance over the run,
                               averaged with equal weight over those values (and per group:
                               queues, machines, shop, asking station, state, mask)
                                                            baselines: no change after the
                                                            cut; the run's average
The event head (breakdown, repair end) is in F5 (viz/hazard.py).

  python -m viz.components --logdir results/r7_cont --ckpt best.pt
  python -m viz.components --logdir results/r7_cont --replot
Writes <logdir>/figs/f6_components.{pdf,png}, components.json and components.npz.
"""
import argparse
import json
import os

import numpy as np
import torch

from tinyshop.env import N_DISPATCH, STATE_DIM
from viz import style
from viz.decode import WORK, SETUP, machine_states, queue_counts, remaining_busy

OPEN = (  # key, title, share (y in %), baseline: the run's average or no change after the cut
    ("dt", "(a) Time between decisions (min)", False, "average"),
    ("remaining", "(b) Remaining processing time (min)", False, "average"),
    ("queue", "(c) Jobs waiting per station", False, "same"),
    ("reward", "(d) Reward (h)", False, "average"),
    ("state", "(e) Machine state", True, "same"),
    ("mask", "(f) Mask", True, "same"),
)
NAIVE_LS = {"average": (0, (4, 3)), "same": (0, (1, 1.6))}
NAIVE_NAME = {"average": "Average", "same": "No change"}
GROUPS = (("queues", 0, 128), ("machines", 128, 304), ("shop", 304, 307), ("station", 307, STATE_DIM),  # env.observe
          ("state", 0, STATE_DIM), ("mask", STATE_DIM, None))                  # None: to the last value


def all_values(true, dream, at_cut, episode, n_mask):
    """Variance explained over the whole observation, per decision ahead (length horizon): the
    STATE_DIM state values followed by the first n_mask mask entries, those of the actions the run
    can take (the 17th entry, NO_ACTION, is never allowed: always 0 and left out). For
    each value that changes during the run: 1 - MSE / (its variance over the run); the mean over
    those values with equal weight, overall ("values") and per group of GROUPS ("values_<group>").
    Suffix "_naive": no change after the cut; "_avg": the run's average of each value. "varying":
    how many values change during the run; "n_values": how many values there are."""
    obs = lambda d: np.concatenate([np.asarray(d["state"], np.float64),
                                    np.asarray(d["mask"], np.float64)[..., :n_mask]], -1)
    s = obs(episode)
    var, mean = s.var(0), s.mean(0)
    vary = var > 1e-9
    t, model, cut = obs(true), obs(dream), obs(at_cut)[:, None]
    out = {"varying": np.array(int(vary.sum())), "n_values": np.array(int(s.shape[-1]))}
    for suffix, p in (("", model), ("_naive", cut), ("_avg", mean)):
        nmse = ((p - t) ** 2).mean(0) / np.where(vary, var, 1.0)          # (H, values)
        out["values" + suffix] = 1.0 - nmse[:, vary].mean(-1)
        for g, a, b in GROUPS:
            m = np.zeros_like(vary)
            m[a:b] = True
            m &= vary
            out[f"values_{g}{suffix}"] = 1.0 - nmse[:, m].mean(-1)
    const = ~vary                                    # values that never change: their largest error
    out["const_max_err"] = np.abs(model[..., const] - t[..., const]).max((0, 2)) \
        if const.any() else np.zeros(t.shape[1])
    return out


def curves(true, dream, at_cut, episode):
    """Per decision ahead (length horizon): model and baseline error or share right."""
    busy = lambda s: np.isin(machine_states(s), (WORK, SETUP))
    rem_t, rem_d = remaining_busy(true["state"]), remaining_busy(dream["state"])
    both = busy(true["state"]) & busy(dream["state"])                        # (W, H, 8)
    ep_busy = busy(episode["state"])
    rem_mean = float(remaining_busy(episode["state"])[ep_busy].mean())
    per_h = lambda err, m: np.array([err[:, h][m[:, h]].mean() for h in range(err.shape[1])])
    q_t, q_d = queue_counts(true["state"]).sum(-1), queue_counts(dream["state"]).sum(-1)   # (W, H, 4)
    q_cut = queue_counts(at_cut["state"]).sum(-1)[:, None]
    ms_t, ms_d = machine_states(true["state"]), machine_states(dream["state"])
    ms_cut = machine_states(at_cut["state"])[:, None]
    mask_t, mask_d = true["mask"] > 0.5, dream["mask"] > 0.5
    mask_cut = (at_cut["mask"] > 0.5)[:, None]
    dt_mean = float(np.mean(episode["dt"][1:]))
    r_mean = float(np.mean(episode["reward_accrual"][1:]))
    return {
        "dt": np.abs(dream["dt"] - true["dt"])[..., 0].mean(0),
        "dt_naive": np.abs(dt_mean - true["dt"])[..., 0].mean(0),
        "remaining": per_h(np.abs(rem_d - rem_t), both),
        "remaining_naive": per_h(np.abs(rem_mean - rem_t), both),
        "queue": np.abs(q_d - q_t).mean((0, 2)),
        "queue_naive": np.abs(q_cut - q_t).mean((0, 2)),
        "reward": np.abs(dream["reward"] - true["reward"])[..., 0].mean(0),
        "reward_naive": np.abs(r_mean - true["reward"])[..., 0].mean(0),
        "state": (ms_d == ms_t).mean((0, 2)),
        "state_naive": (ms_cut == ms_t).mean((0, 2)),
        "mask": (mask_d == mask_t).all(-1).mean(0),
        "mask_naive": (mask_cut == mask_t).all(-1).mean(0),
        "mask_entries": (mask_d == mask_t).mean((0, 2)),             # share of the 17 entries right
        "busy_pairs": both.sum((0, 2)).astype(float),                # machines counted in (b)
    }


def plot(res, horizon, base):
    """res: {traj: curves}. Colour = trajectory, solid = world model, dashed = its baseline (as old F2)."""
    from viz.accuracy import TRAJS
    plt = style.setup()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.0), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.1, hspace=0.38, wspace=0.26)
    h = np.arange(1, horizon + 1)
    for ax, (key, title, share, naive) in zip(axes.ravel(), OPEN):
        top = 0.0
        for traj, _, color in TRAJS:
            c = res[traj]
            ax.plot(h, c[key + "_naive"], color=color if len(TRAJS) > 1 else style.BASELINE, lw=1.4,
                    ls=NAIVE_LS[naive], alpha=0.8 if len(TRAJS) > 1 else 1.0)
            ax.plot(h, c[key], color=color, lw=2.0)
            top = max(top, float(np.max(c[key])), float(np.max(c[key + "_naive"])))
        ax.set_title(title)
        ax.set_xlim(1, horizon)
        ax.set_xticks([1, 5, 10, 15] if horizon == 15 else ax.get_xticks())
        if share:
            ax.set_ylim(0, 1.0)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        else:
            ax.set_ylim(0, top * 1.12)
    for ax in axes[1]:
        ax.set_xlabel("Decisions ahead")
    ink = TRAJS[0][2] if len(TRAJS) == 1 else style.INK2
    keys = [Line2D([], [], color=color, lw=2.0) for _, _, color in TRAJS] if len(TRAJS) > 1 else []
    names = [label for _, label, _ in TRAJS] if len(TRAJS) > 1 else []
    keys += [Line2D([], [], color=ink, lw=2.0)] + [
        Line2D([], [], color=ink if len(TRAJS) > 1 else style.BASELINE, lw=1.4, ls=NAIVE_LS[n]) for n in NAIVE_LS]
    names += ["World model"] + [NAIVE_NAME[n] for n in NAIVE_LS]
    fig.legend(keys, names, loc="upper left", bbox_to_anchor=(0.055, 0.995), ncol=len(keys), handlelength=2.6,
               columnspacing=1.6)
    return style.save(fig, base)


POSTER = (  # the panels the poster's slide 13 cites: key, title, y label, R2 axis, baselines (suffix, style)
    ("values", "(a) All {n} observed values", "R²", True, (("_avg", "average"), ("_naive", "same"))),
    ("dt", "(b) Time to the next decision", "Absolute error (min)", False, (("_naive", "average"),)),
    ("reward", "(c) Reward", "Absolute error (h)", False, (("_naive", "average"),)),
)


def poster(w, h, npz=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "results", "r7_cont", "figs", "components.npz")):
    """Poster version of plot() (viz/poster.py, slide 13): the learned policy's run, from
    components.npz, and the three quantities the slide cites (R2 over the whole observation, see
    all_values(); time to the next decision; reward) in one row, drawn at w x h inches with the
    poster's text sizes."""
    plt = style.poster()
    from matplotlib.lines import Line2D
    z = np.load(npz)
    res = {k[len("model_"):]: z[k] for k in z.files if k.startswith("model_") and not k.endswith("_cuts")}
    horizon = len(res["dt"])
    left, gap, right, top, bottom = 0.78, 0.84, 0.22, 0.66, 0.52      # inches
    pw = (w - left - 2 * gap - right) / 3
    fig = plt.figure(figsize=(w, h))
    hh = np.arange(1, horizon + 1)
    for i, (key, title, ylabel, r2, baselines) in enumerate(POSTER):
        ax = fig.add_axes([(left + i * (pw + gap)) / w, bottom / h, pw / w, (h - top - bottom) / h])
        for suffix, naive in baselines:
            ax.plot(hh, res[key + suffix], color=style.BASELINE, lw=1.5, ls=NAIVE_LS[naive])
        ax.plot(hh, res[key], color=style.DREAM, lw=2.0)
        ax.set_title(title.format(n=int(res["n_values"])))
        ax.set_xlim(1, horizon)
        ax.set_xticks([1, 5, 10, 15] if horizon == 15 else ax.get_xticks())
        ax.set_xlabel("Decisions ahead")
        ax.set_ylabel(ylabel)
        if r2:                                       # 1 = exact, 0 = the run's average, < 0 = worse
            lo = min(-0.5, np.floor(2 * min(float(np.min(res[key + s])) for s in ("",) + tuple(b for b, _ in baselines))) / 2)
            ax.set_ylim(lo - 0.05, 1.05)
            ax.set_yticks(np.arange(lo, 1.01, 0.5))
        else:
            ax.set_ylim(0, max(float(np.max(res[key + s])) for s in ("",) + tuple(b for b, _ in baselines)) * 1.12)
    keys = [Line2D([], [], color=style.DREAM, lw=2.0)] + [
        Line2D([], [], color=style.BASELINE, lw=1.5, ls=NAIVE_LS[n]) for n in NAIVE_LS]
    fig.legend(keys, ["World model"] + [NAIVE_NAME[n] for n in NAIVE_LS], loc="upper left",
               bbox_to_anchor=(left / w - 0.005, 1.0), ncol=len(keys), handlelength=2.6, columnspacing=1.8,
               borderaxespad=0.1)
    return fig


def main():
    from viz.accuracy import TRAJS
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--windows", type=int, default=512, help="cuts per trajectory (as viz/accuracy.py)")
    ap.add_argument("--replot", action="store_true", help="redraw from components.npz")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.logdir, "figs")
    if args.replot:
        z = np.load(os.path.join(out, "components.npz"))
        res = {traj: {k[len(traj) + 1:]: z[k] for k in z.files if k.startswith(traj + "_") and not k.endswith("_cuts")}
               for traj, _, _ in TRAJS}
        horizon = len(res["model"]["dt"])
    else:
        from viz.checkpoint import load_agent
        from viz.accuracy import trajectory, predict
        cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
        agent.eval()
        horizon = int(cfg.model.imag_horizon)
        acc = os.path.join(out, "accuracy.npz")
        a = np.load(acc) if os.path.exists(acc) else None
        torch.manual_seed(0)                                   # as viz/accuracy.py measure(), same order
        res, saved = {}, {}
        for traj, _, _ in TRAJS:
            ep = trajectory(agent, cfg, traj, int(cfg.eval.days), int(cfg.eval.seed))
            rng = np.random.default_rng(0)
            cuts = np.sort(rng.integers(1, len(ep["action"]) - horizon, size=args.windows))
            true, dream, at_cut = predict(agent, ep, cuts, horizon)
            res[traj] = curves(true, dream, at_cut, ep)
            res[traj].update(all_values(true, dream, at_cut, ep, N_DISPATCH))
            if a is not None:                                  # same windows and errors as accuracy.npz
                assert np.array_equal(a[f"{traj}_cuts"], cuts), f"{traj}: cuts differ from accuracy.npz"
                for k_acc, k in (("dt_mae_min", "dt"), ("machine_state_acc", "state"), ("mask_exact", "mask")):
                    assert np.allclose(a[f"{traj}_{k_acc}"], res[traj][k], atol=1e-3), f"{traj}: {k} differs"
            saved[f"{traj}_cuts"] = cuts
            saved.update({f"{traj}_{k}": v for k, v in res[traj].items()})
        np.savez_compressed(os.path.join(out, "components.npz"), **saved)
    pdf, png = plot(res, horizon, os.path.join(out, "f6_components"))
    at = lambda v: {"h1": round(float(v[0]), 4), "h5": round(float(v[4]), 4), f"h{horizon}": round(float(v[-1]), 4)}
    summary = {"checkpoint": os.path.join(args.logdir, args.ckpt), "horizon": horizon,
               "open_loop": {traj: {k: at(v) for k, v in c.items() if np.ndim(v) == 1} for traj, c in res.items()},
               "varying_values": {traj: int(c["varying"]) for traj, c in res.items() if "varying" in c},
               "observed_values": {traj: int(c["n_values"]) for traj, c in res.items() if "n_values" in c},
               "pdf": pdf, "png": png}
    with open(os.path.join(out, "components.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
