"""How often do the world model's predictions break the shop's constraints?

Over many windows of PyDES trajectories the model predicts `horizon` dispatch events
after a cut, starting from its posterior filtered from the first decision of the
trajectory up to the cut (viz/rollout.py, as the agent's latent while acting; the
`context` decisions before the cut are the real part of each window). Two modes:
  open   : fed the real actions (open loop, as in the Gantt chart). Job data and
           deciding stations are the real ones.
  closed : picks its own actions with the actor and the predicted mask, as in
           imagination training (viz/feasibility.py then reads job data and deciding
           stations from the dream itself, so it tests the dream's self-consistency).
Rates per constraint category (viz/feasibility.CATEGORIES), each with its own denominator:
  dispatching     : infeasible dispatch events / dispatch events, and machine-intervals
                    busy with no dispatched job / busy machine-intervals
  processing_time : operations with a violation / operations
  setup           : operations with a violation / operations
  breakdown       : breakdowns (and repairs running at the cut) with a violation / those
plus the share of machine-intervals with a violation per horizon step, and in open loop
how often the dream's deciding station is the real one (the action names a queue slot and
machine 0/1 of the deciding station, not the station), the dispatching rate split by that,
and how well the mask head finds the feasible actions.

The horizon defaults to the imagination horizon of training, cfg.model.imag_horizon (15).
Training (agent/model.py _actor_critic) starts imagination from the posterior at every
real decision, lets the policy act imag_horizon times and bootstraps from the value of
the imag_horizon-th predicted state (_imagine runs imag_horizon + 1 steps; the action of
the last one gets no loss), so no prediction further ahead ever reaches the policy. With
a longer --horizon the rates are also split at imag_horizon.

  python -m viz.violation_rates --logdir results/check_gantt --device cpu
Writes <logdir>/figs/violation_rates.json unless --out is given.
"""
import argparse
import json
import os

import numpy as np
import torch

from viz import feasibility
from viz.decode import (WORK, SETUP, REPAIR, N_MACHINES, machine_states, deciding_station,
                        assigned_machine, _M_END)
from tinyshop.env import N_STATION

def horizon_buckets(horizon, imag_horizon):
    """Steps 1..imag_horizon (what imagination training uses) and, in a longer window, the rest."""
    buckets = [(1, min(horizon, imag_horizon))]
    if horizon > imag_horizon:
        buckets.append((imag_horizon + 1, horizon))
    return tuple(buckets)


def _by_bucket(x, buckets):
    return {f"h{lo}_{hi}": float(np.mean(x[lo - 1:hi])) for lo, hi in buckets}


def station_argmax(states):
    """Deciding station as the largest of the four one-hot entries (a dream may not reach 0.5;
    every dispatch event has a deciding station)."""
    return np.asarray(states)[..., _M_END + 3:_M_END + 3 + N_STATION].argmax(-1)


# ------------------------------------------------------------------ rollouts
@torch.no_grad()
def closed_loop(agent, data, context, horizon, start):
    """Imagination as in training: actor + predicted mask (the real mask at the first step),
    from the start latents `start` (posterior at the last observed decision, viz/rollout.py)."""
    from torch.amp import autocast
    from dreamer import COMPUTE_DTYPE
    from tools import to_f32
    with autocast(device_type=agent.device.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
        stoch, deter = start
        mask = to_f32(data["mask"][:, context - 1])
        acts, states, dts, empty = [], [], [], []
        for i in range(horizon):
            feat = agent.rssm.get_feat(stoch, deter)
            if i > 0:
                mask = agent.predicted_mask(feat, False)
                empty.append((mask.sum(-1) < 0.5).float())
            action = agent.policy(agent.actor, feat, mask).rsample()
            stoch, deter, _ = agent.imag_step(stoch, deter, action, feat)   # with shop.events, drawn events too
            feat = agent.rssm.get_feat(stoch, deter)
            acts.append(action.argmax(-1))
            states.append(to_f32(agent.decoder(stoch, deter)["state"].mode()))
            dts.append(to_f32(agent.dt_head(feat).mode())[..., 0])
    return {"action": torch.stack(acts, 1).cpu().numpy(), "state": torch.stack(states, 1).cpu().numpy(),
            "dt": torch.stack(dts, 1).cpu().numpy(),
            "empty_mask": float(torch.stack(empty).mean()) if empty else 0.0}


def _timelines(episode, starts, length, context, pred, mode):
    """Per window: t, states, actions, stations, job data for feasibility.check."""
    out = []
    for b, s in enumerate(starts):
        idx = s + np.arange(length)
        real = episode["state"][idx].astype(np.float32)
        t = np.concatenate([[0.0], np.cumsum(episode["dt"][idx][1:])]).astype(np.float64)
        dt = np.clip(pred["dt"][b], 0.0, None)
        t_d = t.copy()
        for j in range(context, length):
            t_d[j] = t_d[j - 1] + dt[j - context]
        dream = real.copy()
        dream[context:] = pred["state"][b]
        acts = episode["action"][idx].astype(np.int64)
        if mode == "open":
            out.append({"t": t_d, "states": dream, "actions": acts, "stations": deciding_station(real),
                        "jobs": real, "real": real, "t_real": t})
        else:
            acts = acts.copy()
            acts[context - 1:context - 1 + len(pred["action"][b])] = pred["action"][b][:length - context + 1]
            stations = station_argmax(dream)
            stations[:context] = deciding_station(real)[:context]
            out.append({"t": t_d, "states": dream, "actions": acts, "stations": stations,
                        "jobs": dream, "real": real, "t_real": t})
    return out


# ------------------------------------------------------------------ rates
def _window_rates(w, viol, context, acc):
    L = len(w["t"])
    ms = machine_states(w["states"])
    by = {}                                          # (machine, j) -> set of categories
    for v in viol:
        by.setdefault((v["machine"], v["j"]), set()).add(v["category"])
    for (k, j), cats in by.items():
        for c in cats:
            acc["step"][c][j - context] += 1
        acc["step"]["any"][j - context] += 1
    acc["machine_intervals"] += N_MACHINES * (L - context)
    for v in viol:
        acc["types"][v["type"]] += 1

    disp = {k: [] for k in range(N_MACHINES)}
    for j in range(context, L):
        k = assigned_machine(int(w["actions"][j - 1]), int(w["stations"][j - 1]))
        if k < 0:
            continue
        disp[k].append(j)
        acc["dispatch_events"] += 1
        bad = any(v["machine"] == k and v["j"] == j and v["t1"] == v["t0"] for v in viol)
        acc["dispatch_bad"] += bad
        h = j - context + 1
        for lo, hi in acc["buckets"]:
            if lo <= h <= hi:
                acc[f"dispatch_events_{lo}_{hi}"] += 1
                acc[f"dispatch_bad_{lo}_{hi}"] += bad
    busy = (ms[context:] == SETUP) | (ms[context:] == WORK)
    acc["busy_intervals"] += int(busy.sum())
    acc["no_dispatch"] += sum(1 for v in viol if v["type"] == "no_dispatch")

    for k in range(N_MACHINES):
        segs = []
        js = disp[k]
        if ms[context - 1, k] in (SETUP, WORK):                    # operation running at the cut
            segs.append((context, js[0] if js else L))
        for i, j in enumerate(js):
            segs.append((j, js[i + 1] if i + 1 < len(js) else L))
        for a, b in segs:
            acc["operations"] += 1
            for c in ("processing_time", "setup"):
                acc[f"op_bad_{c}"] += any(v["machine"] == k and a <= v["j"] < b and v["category"] == c
                                          for v in viol)
        # breakdowns: starts in the predicted part, plus a repair running at the cut
        starts = [j for j in range(context, L) if ms[j, k] == REPAIR and ms[j - 1, k] != REPAIR]
        if ms[context - 1, k] == REPAIR:
            starts = [context] + starts
        for a in starts:
            b = a
            while b < L and ms[b, k] == REPAIR:
                b += 1
            acc["breakdowns"] += 1
            acc["breakdown_bad"] += any(v["machine"] == k and a <= v["j"] <= b and v["category"] == "breakdown"
                                        for v in viol)
    rms = machine_states(w["real"])
    acc["real_breakdown_starts"] += int(((rms[context:] == REPAIR) & (rms[context - 1:-1] != REPAIR)).sum())
    acc["dream_breakdown_starts"] += int(((ms[context:] == REPAIR) & (ms[context - 1:-1] != REPAIR)).sum())


def _new_acc(horizon, buckets):
    acc = {k: 0 for k in ("machine_intervals", "dispatch_events", "dispatch_bad", "busy_intervals",
                          "no_dispatch", "operations", "op_bad_processing_time", "op_bad_setup",
                          "breakdowns", "breakdown_bad", "real_breakdown_starts", "dream_breakdown_starts")}
    acc["buckets"] = buckets
    for lo, hi in buckets:
        acc[f"dispatch_events_{lo}_{hi}"] = acc[f"dispatch_bad_{lo}_{hi}"] = 0
    acc["step"] = {c: np.zeros(horizon) for c in (*feasibility.CATEGORIES, "any")}
    acc["types"] = {t: 0 for t in feasibility.TYPES}
    return acc


def _summary(acc, n_windows, horizon):
    r = lambda a, b: (a / b if b else float("nan"))
    step = {c: acc["step"][c] / (N_MACHINES * n_windows) for c in acc["step"]}
    out = {
        "dispatching_event_rate": r(acc["dispatch_bad"], acc["dispatch_events"]),
        "dispatching_no_dispatch_rate": r(acc["no_dispatch"], acc["busy_intervals"]),
        "processing_time_rate": r(acc["op_bad_processing_time"], acc["operations"]),
        "setup_rate": r(acc["op_bad_setup"], acc["operations"]),
        "breakdown_rate": r(acc["breakdown_bad"], acc["breakdowns"]),
        "denominators": {"dispatch_events": acc["dispatch_events"], "busy_machine_intervals": acc["busy_intervals"],
                         "operations": acc["operations"], "breakdowns": acc["breakdowns"]},
        "breakdown_starts": {"real": acc["real_breakdown_starts"], "dream": acc["dream_breakdown_starts"]},
        "type_counts": dict(acc["types"]),
        "machine_interval_rate": {c: float(step[c].mean()) for c in step},
    }
    for lo, hi in acc["buckets"]:
        out[f"dispatching_event_rate_h{lo}_{hi}"] = r(acc[f"dispatch_bad_{lo}_{hi}"], acc[f"dispatch_events_{lo}_{hi}"])
        out[f"machine_interval_rate_h{lo}_{hi}"] = {c: float(step[c][lo - 1:hi].mean()) for c in step}
    out["machine_interval_rate_by_step"] = {c: [round(float(x), 4) for x in step[c]] for c in step}
    return out


# ------------------------------------------------------------------ driver
def measure(agent, cfg, trajs, n_windows=100, context=16, horizon=None, seed=0):
    """trajs: list of (rule name, PyDES seed, days). horizon: decisions predicted after the
    cut (default: cfg.model.imag_horizon). Returns {'open': ..., 'closed': ..., 'real': ...}."""
    from agent.evaluate import evaluate_rule, window_batch
    from viz.rollout import history_posterior, start_latent, open_loop_from
    imag_horizon = int(cfg.model.imag_horizon)
    horizon = imag_horizon if horizon is None else int(horizon)
    buckets = horizon_buckets(horizon, imag_horizon)
    length = context + horizon
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    accs = {m: _new_acc(horizon, buckets) for m in ("open", "closed", "real")}
    station_match = np.zeros(horizon)
    station_match_argmax = np.zeros(horizon)
    mask_stats = np.zeros(4)                 # entries right, entries, valid entries found, valid entries
    mask_empty = []
    station_disp_mismatch = station_disp = 0
    bad_given = {"match": [0, 0], "mismatch": [0, 0]}
    empty_mask, n_total = [], 0
    agent.eval()
    for name, s, days in trajs:
        _, ep = evaluate_rule(name, days, s)
        starts = rng.integers(1, len(ep["action"]) - length, size=n_windows)
        data = window_batch(ep, starts, length, agent.device)
        start = start_latent(history_posterior(agent, ep), starts + context - 1)
        op = open_loop_from(agent, start, data["action"][:, context:])
        pred_open = {"state": op["state"].float().cpu().numpy(), "dt": op["dt"][..., 0].float().cpu().numpy()}
        pm = op["mask"].float().cpu().numpy()[..., :16] > 0.5               # dispatch actions only
        rm = np.stack([ep["mask"][s0 + context:s0 + length] for s0 in starts])[..., :16] > 0.5
        mask_stats += [(pm == rm).sum(), rm.size, (pm & rm).sum(), rm.sum()]
        mask_empty.append(float((~pm.any(-1)).mean()))
        pred_closed = closed_loop(agent, data, context, horizon, start)
        empty_mask.append(pred_closed["empty_mask"])
        for mode, pred in (("open", pred_open), ("closed", pred_closed)):
            for w in _timelines(ep, starts, length, context, pred, mode):
                viol = feasibility.check(w["t"], w["states"], w["actions"], w["stations"], w["jobs"],
                                         j0=1, report_from=context)
                _window_rates(w, viol, context, accs[mode])
                if mode == "open":
                    real_viol = feasibility.check(w["t_real"], w["real"], w["actions"], w["stations"],
                                                  w["real"], j0=1, report_from=context)
                    _window_rates({**w, "t": w["t_real"], "states": w["real"]}, real_viol, context, accs["real"])
                    ds = station_argmax(w["states"])
                    station_match += (deciding_station(w["states"])[context:] == w["stations"][context:])
                    station_match_argmax += (ds[context:] == w["stations"][context:])
                    for j in range(context, length):
                        k = assigned_machine(int(w["actions"][j - 1]), int(w["stations"][j - 1]))
                        if k < 0:
                            continue
                        same = ds[j - 1] == w["stations"][j - 1]
                        bad = any(v["machine"] == k and v["j"] == j and v["t1"] == v["t0"] for v in viol)
                        key = "match" if same else "mismatch"
                        bad_given[key][0] += bad
                        bad_given[key][1] += 1
                        station_disp += 1
                        station_disp_mismatch += not same
        n_total += n_windows
    out = {m: _summary(accs[m], n_total, horizon) for m in accs}
    sm = station_match / n_total
    out["open"]["asking_station_match"] = {"h1": float(sm[0]), **_by_bucket(sm, buckets),
                                           "by_step": [round(float(x), 3) for x in sm]}
    sa = station_match_argmax / n_total
    out["open"]["asking_station_match_argmax"] = {"h1": float(sa[0]), **_by_bucket(sa, buckets)}
    out["open"]["mask_head"] = {"entry_accuracy": float(mask_stats[0] / mask_stats[1]),
                                "valid_action_recall": float(mask_stats[2] / max(mask_stats[3], 1)),
                                "empty_predicted_mask_share": float(np.mean(mask_empty))}
    out["open"]["dispatch_at_wrong_station_share"] = station_disp_mismatch / max(station_disp, 1)
    out["open"]["dispatching_event_rate_given_station"] = {
        k: (v[0] / v[1] if v[1] else float("nan")) for k, v in bad_given.items()}
    out["closed"]["empty_predicted_mask_share"] = float(np.mean(empty_mask))
    out["windows"] = n_total
    out["context"], out["horizon"], out["imag_horizon"] = int(context), horizon, imag_horizon
    out["trajectories"] = [list(t) for t in trajs]
    return out


def main():
    from viz.checkpoint import load_agent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="latest.pt")
    ap.add_argument("--windows", type=int, default=100, help="windows per trajectory")
    ap.add_argument("--context", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=None,
                    help="decisions predicted after the cut (default: imagination horizon of the run)")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    trajs = [("atcs_best", 42, args.days), ("atcs_best", 7, args.days), ("ws_default", 123, args.days),
             ("random", 5, args.days)]
    res = measure(agent, cfg, trajs, args.windows, args.context, args.horizon)
    out = args.out or os.path.join(args.logdir, "figs", "violation_rates.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    short = {m: {k: v for k, v in res[m].items() if not k.endswith("by_step")} for m in ("real", "open", "closed")}
    for m in short:
        short[m].pop("machine_interval_rate_by_step", None)
        if "asking_station_match" in short[m]:
            short[m]["asking_station_match"] = {k: v for k, v in short[m]["asking_station_match"].items()
                                                if k != "by_step"}
    print(json.dumps(short, indent=1, default=lambda x: round(x, 4) if isinstance(x, float) else x))
    print("written", out)


if __name__ == "__main__":
    main()
