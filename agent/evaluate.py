"""Evaluation under the HW2 condition and world-model checks.

Run from the project root:
  python -m agent.evaluate --logdir results/run            (policy + model checks)
  python -m agent.evaluate --logdir results/run --rules    (also rules through the env)

HW2 condition: seed 42, 101 daily batches, first batch excluded (n = 100),
average tardiness per job from the batch means. Seed 42 is for this final evaluation only;
training picks best.pt on the validation seeds with the same procedure (agent/runner.py,
validate; evaluate_policies runs those seeds together).
  python -m agent.evaluate --logdir results/run --ckpt best.pt   -> eval_101d_best.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from tinyshop.env import TinyShopEnv, run_episode, NO_ACTION, DAY
from tinyshop.shop import summarize_batches
from tinyshop import rules
from agent.collect import EpisodeWriter

HW2_RULE_MODE = {"ws_default": 200.680, "ws_best": 162.293,
                 "atcs_default": 147.545, "atcs_best": 44.687}


def _late(env):
    """Share of late jobs and their mean tardiness in hours, over the job set of tardy_all_hw2:
    jobs finished from the second day on (the HW2 batches) and jobs still open at the end, an
    open job counting as late once past its due date. Read from the PyDES job log (the env is
    built with record_jobs=True; recording does not change the run)."""
    f = env.env.job_log.S
    done = f.loc[f["Done@"].notna() & (f["Done@"] >= DAY), "Tardy"].to_numpy(dtype=float)
    due_open = f.loc[f["Done@"].isna() & f["created"].notna(), "due"].to_numpy(dtype=float)
    t = np.concatenate([done, np.maximum(env.shop.Tnow() - due_open, 0.0)])
    late = t[t > 0]
    return {"late_share": float(len(late) / max(len(t), 1)),
            "late_mean_h": float(late.mean() / 60.0) if len(late) else 0.0}


def _summary(env, n_steps, wall):
    frame = env.batch_frame()
    s = summarize_batches(frame, 1)
    shop = env.shop
    wip, overdue, open_tardy = shop.open_jobs()
    # "tardy" (the HW2 KPI) counts finished jobs only, so a policy that leaves late jobs unfinished
    # looks good. tardy_all also charges the unfinished overdue jobs (their tardiness so far) over
    # all jobs that arrived; tardy_all_hw2 does the same on the HW2 batches (first batch dropped).
    kept = frame.iloc[1:]
    done_n = float(kept["tardy_n"].sum())
    done_tardy = float((kept["tardy"] * kept["tardy_n"]).sum())
    extra = {"wip_end": wip, "overdue_open": overdue, "open_tardy_h": open_tardy / 60.0,
             "done_tardy_h": float(shop.total_tardy) / 60.0,
             "tardy_all": float(shop.total_tardy + open_tardy) / max(shop.total_done + wip, 1),
             "tardy_all_hw2": (done_tardy + open_tardy) / max(done_n + wip, 1)}
    if env.record_jobs:
        extra.update(_late(env))
    return {**extra, "tardy": float(s.loc["tardy", "Average"]), "se": float(s.loc["tardy", "SE"]),
            "n": int(s.loc["tardy", "n"]), "done_per_day": float(s.loc["#done", "Average"]),
            "setup_per_day": float(s.loc["#setup", "Average"]),
            "decisions": n_steps, "wall_s": wall, "decisions_per_s": n_steps / max(wall, 1e-9)}


@torch.no_grad()
def evaluate_policy(agent, days, seed):
    """The policy on one PyDES run. It takes the most probable allowed action, as r2dreamer's
    evaluation does (training collection samples, as in DreamerV3). The model state is still
    sampled from the posterior, so the sampling is seeded with `seed`: a run repeats exactly,
    and the caller's random state is left as it was. Returns (summary, episode arrays)."""
    env = TinyShopEnv(episode_days=days, record_jobs=True)
    obs = env.reset(seed)
    latent = agent.get_initial_state(1)
    writer = EpisodeWriter()
    info = {"reward_accrual": 0.0, "dt": 0.0}
    first, t0 = True, time.time()
    dev = agent.device
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(seed)
        while not env.done:
            o = {"state": torch.from_numpy(obs["state"])[None].to(dev),
                 "mask": torch.from_numpy(obs["mask"])[None].to(dev),
                 "is_first": torch.tensor([first], device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            a = int(action.argmax(-1))
            writer.add(obs, a, a, info, first, False)
            obs, info, _ = env.step(a)
            first = False
    writer.add(obs, NO_ACTION, NO_ACTION, info, False, True)
    episode = writer.finish()
    return _summary(env, len(episode["action"]) - 1, time.time() - t0), episode


@torch.no_grad()
def evaluate_policies(agent, days, seeds, *, sample=False):
    """The policy on one PyDES run per seed, all runs in one policy batch (one forward pass
    per step instead of one per run and step), with the most probable action as in
    evaluate_policy. The posterior sampling is seeded with the first seed, so the same seed
    list repeats exactly. Returns one summary per seed.
    sample=True samples the actions instead (agent.act(eval=False)), seeded the same way: the
    validation of runs before 2026-12-19 (agent/runner.py ACTIONS), so their curves can be
    compared with later runs on one procedure (viz/learning_compare.py)."""
    envs = [TinyShopEnv(episode_days=days, record_jobs=True) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = [not env.done for env in envs]
    steps = [0] * n
    first, t0 = True, time.time()
    dev = agent.device
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(int(seeds[0]))
        while any(active):
            # a finished run keeps its last observation (a valid mask) and its action is ignored
            o = {"state": torch.from_numpy(np.stack([x["state"] for x in obs])).to(dev),
                 "mask": torch.from_numpy(np.stack([x["mask"] for x in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=not sample)
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                if not active[i]:
                    continue
                a = int(acts[i])
                steps[i] += 1
                nxt, _, _ = env.step(a)
                if env.done:
                    active[i] = False
                else:
                    obs[i] = nxt
            first = False
    wall = time.time() - t0
    return [_summary(env, steps[i], wall) for i, env in enumerate(envs)]


def evaluate_rule(name, days, seed):
    env = TinyShopEnv(episode_days=days, record_jobs=True)
    t0 = time.time()
    ep = run_episode(env, rules.make_policy(name, seed), seed)
    return _summary(env, len(ep["action"]) - 1, time.time() - t0), ep


def _windows(episode, length, n, rng, device):
    T = len(episode["action"])
    starts = rng.integers(1, T - length, size=n)
    return window_batch(episode, starts, length, device)


def window_batch(episode, starts, length, device):
    """Model input for windows of `length` decisions beginning at `starts` (each >= 1)."""
    from tinyshop.env import N_ACTION
    starts = np.asarray(starts)
    n = len(starts)
    idx = starts[:, None] + np.arange(length)[None]
    prev = np.zeros((n, length, N_ACTION), np.float32)
    prev_action = episode["action"][idx - 1]
    prev[np.arange(n)[:, None], np.arange(length)[None], prev_action] = 1.0
    prev[:, 0] = 0.0
    t = lambda x, dtype=torch.float32: torch.as_tensor(x, dtype=dtype, device=device)
    is_first = np.zeros((n, length), bool)
    is_first[:, 0] = True
    return {"state": t(episode["state"][idx]), "mask": t(episode["mask"][idx]),
            "action": t(prev), "is_first": t(is_first, torch.bool),
            "reward": t(episode["reward_accrual"][idx]).unsqueeze(-1),
            "dt": t(episode["dt"][idx]).unsqueeze(-1)}


@torch.no_grad()
def world_model_accuracy(agent, episode, context=16, horizon=15, n=512, seed=0):
    """Open-loop error 1/5/15 decisions ahead on a PyDES trajectory."""
    data = _windows(episode, context + horizon, n, np.random.default_rng(seed), agent.device)
    pred = agent.open_loop(data, context)
    true = {k: data[k][:, context:] for k in ("dt", "reward", "state", "mask")}
    symlog = lambda x: torch.sign(x) * torch.log1p(torch.abs(x))
    out = {}
    for h in (1, 5, 15):
        i = h - 1
        out[f"h{h}"] = {
            "dt_mae_min": float((pred["dt"][:, i] - true["dt"][:, i]).abs().mean()),
            "reward_mae_h": float((pred["reward"][:, i] - true["reward"][:, i]).abs().mean()),
            "state_symlog_rmse": float(((symlog(pred["state"][:, i]) - symlog(true["state"][:, i])) ** 2).mean().sqrt()),
            "mask_acc": float((pred["mask"][:, i] == true["mask"][:, i]).float().mean()),
        }
    sum_dt_p, sum_dt_t = pred["dt"].clamp(min=0).sum(1), true["dt"].sum(1)
    sum_r_p, sum_r_t = pred["reward"].sum(1), true["reward"].sum(1)
    out["sum15"] = {
        "elapsed_true_mean_min": float(sum_dt_t.mean()), "elapsed_pred_mean_min": float(sum_dt_p.mean()),
        "elapsed_mae_min": float((sum_dt_p - sum_dt_t).abs().mean()),
        "reward_true_mean_h": float(sum_r_t.mean()), "reward_pred_mean_h": float(sum_r_p.mean()),
        "reward_mae_h": float((sum_r_p - sum_r_t).abs().mean()),
    }
    out["baseline_dt_mae_min"] = float((true["dt"] - true["dt"].mean()).abs().mean())
    return out


def main():
    from agent.model import ShopDreamer, load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="latest.pt")
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--rules", action="store_true", help="also run the four rules through the env")
    args = ap.parse_args()

    cfg = load_config(os.path.join(args.logdir, "config.yaml"))
    days = args.days or int(cfg.eval.days)
    agent = ShopDreamer(cfg).to(cfg.device)
    ckpt = torch.load(os.path.join(args.logdir, args.ckpt), map_location=cfg.device, weights_only=False)
    agent.restore(ckpt["model"])
    agent.eval()
    result = {"condition": {"seed": int(cfg.eval.seed), "days": days,
                            "actions": "most probable (r2dreamer evaluation)"},
              "train_state": ckpt.get("state"), "hw2_rule_mode": HW2_RULE_MODE}

    summary, episode = evaluate_policy(agent, days, int(cfg.eval.seed))
    result["world_model_policy"] = summary
    print(f"world-model policy: tardy {summary['tardy']:.3f} (SE {summary['se']:.3f}, n={summary['n']}), "
          f"incl. unfinished {summary['tardy_all']:.3f}, open jobs {summary['wip_end']} "
          f"({summary['overdue_open']} overdue, {summary['open_tardy_h']:.1f} h)")

    rule_summary, rule_episode = evaluate_rule("atcs_noisy", 21, 7)
    result["world_model_accuracy"] = {
        "on_policy_trajectory": world_model_accuracy(agent, episode),
        "on_noisy_atcs_trajectory": world_model_accuracy(agent, rule_episode),
    }
    result["speed"] = {"pydes_decisions_per_s_one_core": rule_summary["decisions_per_s"],
                       "world_model_decisions_per_s": agent.imagination_speed()}
    print(json.dumps(result["world_model_accuracy"], indent=1))
    print(json.dumps(result["speed"], indent=1))

    if args.rules:
        result["rules_through_env"] = {}
        for name in HW2_RULE_MODE:
            s, _ = evaluate_rule(name, days, int(cfg.eval.seed))
            result["rules_through_env"][name] = s
            print(f"{name}: tardy {s['tardy']:.3f} (SE {s['se']:.3f}), incl. unfinished {s['tardy_all']:.3f}, "
                  f"open jobs {s['wip_end']} ({s['overdue_open']} overdue)")

    result["checkpoint"] = args.ckpt
    stem = os.path.splitext(os.path.basename(args.ckpt))[0]  # eval_101d.json for latest.pt, eval_101d_best.json ...
    out = os.path.join(args.logdir, f"eval_{days}d" + ("" if stem == "latest" else f"_{stem}") + ".json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
