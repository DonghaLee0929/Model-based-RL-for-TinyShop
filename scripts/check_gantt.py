"""Check: real vs dream Gantt chart on CPU with a tiny, briefly trained world model.

1. Rebuilds the machine timelines of a 10-day PyDES run from the observations
   (viz/decode.py machine_timeline) and compares them with the state changes PyDES
   actually made, minute by minute.
2. Trains a tiny world model briefly on rule data and draws the Gantt chart for both
   windows (breakdown starting in the observed / predicted part), with the dream's rule
   violations marked. The figures test the pipeline only and are not results (they carry
   no tag; keep them out of the report).

  python scripts/check_gantt.py [out_dir] [updates]
Also writes config.yaml and latest.pt to out_dir, so the command-line path can be tried:
  python -m viz.gantt --logdir <out_dir> --traj atcs_best --device cpu
"""
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, leave the GPU alone
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from omegaconf import OmegaConf

from agent.model import ShopDreamer, load_config
from agent.collect import EpisodeBuffer, collect_rule_episodes
from tinyshop import shop as shop_mod, rules
from tinyshop.env import TinyShopEnv, run_episode
from viz.decode import (machine_block, machine_states, machine_timeline, deciding_station,
                        N_MACHINES, REPAIR, SETUP)
from viz.gantt import make_figure

_STATE_CODE = {"IDLE": 0, "WORK": 1, "SETUP": 2, "CM": 3}


def _sample(starts, states, grid):
    i = np.searchsorted(starts, grid, side="right") - 1
    return np.asarray(states)[np.clip(i, 0, None)]


def check_timeline(days=10, seed=42):
    """Fraction of minutes where the rebuilt machine state equals the PyDES state."""
    log = {k: [] for k in range(N_MACHINES)}
    orig = shop_mod.Machine.set_state

    def logged(self, state):
        orig(self, state)
        log[self.station.sid * 2 + self.mid].append((self.Tnow(), _STATE_CODE[state.name]))

    shop_mod.Machine.set_state = logged
    try:
        env = TinyShopEnv(episode_days=days)
        ep = run_episode(env, rules.make_policy("atcs_best"), seed)
        t_end = env.now
    finally:
        shop_mod.Machine.set_state = orig
    t = (t_end - ep["dt"].sum()) + np.concatenate([[0.0], np.cumsum(ep["dt"][1:])])
    T = len(t)
    rebuilt = machine_timeline(t, ep["state"], ep["action"], deciding_station(ep["state"]), 1, T)
    ms = machine_states(ep["state"])
    grid = np.arange(t[0] + 0.5, t[-1], 1.0)
    hit_new, hit_end = [], []
    for k in range(N_MACHINES):
        times = np.array([a for a, _ in log[k]])
        true = _sample(times, [s for _, s in log[k]], grid)
        runs = rebuilt[k]
        new = _sample(np.array([a for a, _, _ in runs]), [s for _, _, s in runs], grid)
        end_rule = _sample(t[:-1], ms[1:, k], grid)  # interval j coloured by the state at decision j
        hit_new.append(new == true)
        hit_end.append(end_rule == true)
    hit_new, hit_end = np.concatenate(hit_new), np.concatenate(hit_end)
    print(f"timeline check ({days} days, seed {seed}, {T} decisions): rebuilt state equals PyDES "
          f"state on {hit_new.mean():.2%} of machine-minutes (end-of-interval rule: {hit_end.mean():.2%})")
    return hit_new.mean()


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "check_gantt")
    updates = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    torch.set_num_threads(8)
    torch.manual_seed(0)
    check_timeline()

    cfg = load_config(None, ["device=cpu", "shop.precision=float32", "model.deter=512",
                             "model.hidden=128", "model.units=128", "model.compile=false",
                             "model.warmup=50", "batch_size=16", "batch_length=32"])
    agent = ShopDreamer(cfg).to("cpu")

    t0 = time.time()
    names = ["atcs_best", "atcs_noisy", "ws_noisy", "atcs_noisy_hi", "random", "ws_best"]
    episodes = collect_rule_episodes([(n, 1000 + i) for i, n in enumerate(names)],
                                     {"episode_days": 10}, "atcs_best", len(names))
    buf = EpisodeBuffer(1e6)
    for ep in episodes:
        buf.add(ep)
    states = np.concatenate([ep["state"] for ep in episodes])
    assert np.allclose(machine_block(states)[..., 0:4].sum(-1), 1.0), "each machine must have one state"
    st = machine_states(states)
    print(f"collected {buf.steps} decisions in {time.time() - t0:.1f} s; machine-decisions in "
          f"repair {np.mean(st == REPAIR):.1%}, setup {np.mean(st == SETUP):.1%}")

    t0 = time.time()
    for i in range(1, updates + 1):
        m = agent.update(buf.sample(16, 32, "cpu"), "wm")
        if i == 1 or i % 100 == 0:
            print(f"update {i}: loss {m['opt/loss']:.2f}, state {m['loss/state']:.2f}, "
                  f"dt_mae {m['dt_mae']:.2f} min, mask_acc {m['mask_acc']:.3f} "
                  f"({(time.time() - t0) / i * 1000:.0f} ms/update)", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(out_dir, "config.yaml"))
    torch.save({"model": agent.checkpoint(), "state": {"check_updates": updates}},
               os.path.join(out_dir, "latest.pt"))
    for window in ("observed", "predicted"):
        t0 = time.time()
        s = make_figure(agent, cfg, os.path.join(out_dir, f"gantt_check_{window}.pdf"), traj="atcs_best",
                        seed=42, days=10, window=window)
        assert not any(s["infeasible_real"].values()), "the real row must follow the shop's rules"
        print(f"[{window}] figure in {time.time() - t0:.1f} s: decisions {s['decisions']}, "
              f"real {s['real_hours']:.1f} h / dream {s['dream_hours']:.1f} h, state match "
              f"{s['state_match']:.0%} (no-change {s['no_change_baseline']:.0%}), infeasible dream "
              f"{s['infeasible_dream']} in {s['dream_intervals_with_violation']} of "
              f"{s['dream_intervals']} machine-intervals")
