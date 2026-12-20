"""Check 2: rules through the env vs rule mode; mask validity; reward bookkeeping."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from tinyshop.env import TinyShopEnv, run_episode, STATE_DIM
from tinyshop.shop import summarize_batches
from tinyshop import rules

HW2 = {"atcs_best": 44.687, "atcs_default": 147.545, "ws_default": 200.680, "ws_best": 162.293}
names = sys.argv[1:] or ["atcs_best", "ws_default"]
for name in names:
    env = TinyShopEnv(episode_days=101, record_jobs=True)
    t0 = time.time()
    ep = run_episode(env, rules.make_policy(name, seed=0), seed=42)
    wall = time.time() - t0
    s = summarize_batches(env.batch_frame(), 1)
    log = env.env.job_log.S
    unfinished = sum(max(env.now - j.due, 0.0) for j in env.shop.wip.values()) / 60.0
    tardy_log = log["Tardy"].sum(skipna=True) / 60.0
    ra = -ep["reward_accrual"].sum()
    # every chosen action must be allowed by the mask shown to the policy
    chosen_ok = ep["mask"][np.arange(len(ep["action"]) - 1), ep["action"][:-1]].min()
    ref = HW2.get(name)
    print(f"{name:13s} tardy={s.loc['tardy','Average']:.3f} (SE {s.loc['tardy','SE']:.3f}) "
          f"rule-mode={ref}  steps={len(ep['action'])} ({len(ep['action'])/101:.0f}/day) "
          f"dt mean={ep['dt'].mean():.2f} zero-share={np.mean(ep['dt']==0):.2f} max={ep['dt'].max():.0f}  "
          f"sum reward={ra:.1f}h log finished+open={tardy_log + unfinished:.1f}h  mask ok={chosen_ok==1}  "
          f"state dim={ep['state'].shape[1]}=={STATE_DIM} finite={np.isfinite(ep['state']).all()} "
          f"absmax={np.abs(ep['state']).max():.1f}  wall={wall:.1f}s ({len(ep['action'])/wall:.0f} steps/s)", flush=True)
