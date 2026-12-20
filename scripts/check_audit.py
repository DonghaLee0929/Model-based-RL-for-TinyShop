"""Check 4: simulator invariants, input distributions against the spec, and the reward loophole
(policies that leave late jobs unfinished). About 1 minute."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tinyshop
from tinyshop.env import TinyShopEnv
from tinyshop import rules
from tinyshop.shop import summarize_batches, N_MACHINE

def roll(policy, seed, days, check=True, hook=None):
    env = TinyShopEnv(episode_days=days, record_jobs=True)
    obs = env.reset(seed); t0 = env.now
    sA = sdt = 0.0; n = 0; bad = 0; zero = 0
    while not env.done:
        a = policy(env, obs)
        if check:
            if obs["mask"][a] != 1: bad += 1
            st = env.shop.stations[env.cur]
            assert st.idle_machines and st.job_Q.qsize() > 0
            assert np.isfinite(obs["state"]).all()
        if hook: hook(env, a)
        obs, info, d = env.step(a)
        sA += info["reward_accrual"]; sdt += info["dt"]; n += 1
        zero += info["dt"] == 0
        assert info["dt"] >= 0
    shop = env.shop; T = env.now
    log = env.env.job_log.S
    done = log["Done@"].notna()
    tard_done = log.loc[done, "Tardy"].sum() / 60
    unfinished = [j for j in shop.wip.values()]
    tard_open = sum(max(T - j.due, 0) for j in unfinished) / 60
    s = summarize_batches(env.batch_frame(), 1) if days > 1 else None
    return dict(env=env, T=T, n=n, bad=bad, zero=zero / max(n, 1), sA=-sA, sdt=sdt, t0=t0,
                tard_done=tard_done, tard_open=tard_open, n_in=shop.pm["in"].n if hasattr(shop.pm["in"], "n") else None,
                n_done=int(done.sum()), wip=len(unfinished), overdue=sum(T > j.due for j in unfinished),
                kpi=None if s is None else float(s.loc["tardy", "Average"]),
                dpd=None if s is None else float(s.loc["#done", "Average"]), log=log)

print("== 1. invariants under random / noisy policies (10 days, 5 seeds each)")
for name in ("random", "atcs_noisy_hi", "atcs_best"):
    for seed in range(1000, 1005):
        r = roll(rules.make_policy(name, seed), seed, 10)
        log = r["log"]; env = r["env"]
        assert r["bad"] == 0
        assert abs(r["sA"] - (r["tard_done"] + r["tard_open"])) < 1e-6, (r["sA"], r["tard_done"], r["tard_open"])
        assert abs(r["sdt"] - (r["T"] - r["t0"])) < 1e-6
        assert len(log) == r["n_done"] + r["wip"]
        # machine time accounting and work conservation
        mt = env.shop.machine_table()
        tot = mt[["IDLE", "WORK", "SETUP", "CM"]].sum(axis=1)
        assert np.allclose(tot, r["T"], atol=1e-6), tot
        cfg = env.env.config
        # setup durations
        for sid, st in enumerate(env.shop.stations):
            for m in st.all_machines:
                row = mt.loc[m.name]
                exp = cfg["setup"][sid] * row["#SETUP"]
                # a setup in progress at the end is partial
                assert row["SETUP"] <= exp + 1e-6 and row["SETUP"] >= exp - cfg["setup"][sid] - 1e-6, (m.name, row["SETUP"], exp)
                if cfg["uptime"][sid] is None: assert row["#CM"] == 0
        # every finished job: steps start in order, finish >= created + total pt
        d = log[log["Done@"].notna()]
        steps = d[[f"Step{k}" for k in range(8)]].to_numpy()
        assert (np.diff(steps, axis=1) >= -1e-9).all() and (steps[:, 0] >= d["created"].to_numpy() - 1e-9).all()
        tp = cfg["total_pt"][d["type"].to_numpy(dtype=int)]
        assert (d["Done@"].to_numpy() - d["created"].to_numpy() >= tp - 1e-6).all()
        assert np.allclose(d["Tardy"], np.maximum(d["Done@"] - d["due"], 0))
    print(f"  {name:14s} ok  (last: decisions={r['n']}, zero-dt={r['zero']:.2f}, done={r['n_done']}, wip={r['wip']})")

print("== 2. input distributions (seed 42, 101 days, atcs_best)")
r = roll(rules.make_policy("atcs_best", 42), 42, 101, check=False)
log, env = r["log"], r["env"]; cfg = env.env.config
iat = np.diff(np.r_[0, log["created"].to_numpy()])
print(f"  jobs/day={len(log)/101:.2f} (spec 28.74)  IAT min/mean/max={iat.min():.2f}/{iat.mean():.2f}/{iat.max():.2f} (spec 40.2/50.1/60)")
print("  type mix", np.round(log["type"].value_counts(normalize=True).sort_index().to_numpy(dtype=float), 3))
fac = (log["due"] - log["created"]).to_numpy() / cfg["total_pt"][log["type"].to_numpy(dtype=int)]
print(f"  due factor min/mean/max={fac.min():.3f}/{fac.mean():.3f}/{fac.max():.3f} (spec U(3,4))")
mt = env.shop.machine_table(); print(mt.round(1).to_string())
print("  WORK per #CM (h):", (mt["WORK"] / mt["#CM"].replace(0, np.nan) / 60).round(1).dropna().to_dict(), "(spec mean uptime 157.5 / 140)")
print("  CM per #CM (h):", (mt["CM"] / mt["#CM"].replace(0, np.nan) / 60).round(2).dropna().to_dict(), "(spec mean 7.0 / 5.25)")
print("  busy share (WORK+SETUP+CM)/T:", ((mt["WORK"] + mt["SETUP"] + mt["CM"]) / r["T"]).round(3).to_dict())
print(f"  KPI tardy/job={r['kpi']:.3f} done/day={r['dpd']:.2f} wip_end={r['wip']} overdue_open={r['overdue']} open tardiness={r['tard_open']:.1f}h vs done {r['tard_done']:.1f}h")

print("== 3. reward loopholes (seed 42, 101 days)")
base = rules.ATCS(30.0, 1.5)
class Abandon:
    """ATCS, but never start a job whose slack is already below -thr hours (unless nothing else is there)."""
    def __init__(self, thr): self.thr = thr
    def __call__(self, env, obs=None):
        st = env.shop.stations[env.cur]; now = env.now
        acts, f = rules._candidates(env)
        slack = np.array([st.job_Q[a // N_MACHINE].heap[0].slack_time(now) for a in acts])
        score = -np.clip(f[:, 2], 0, None) / 30.0 - f[:, 1] / 1.5 - f[:, 0]
        ok = slack > -self.thr * 60
        if ok.any(): score = np.where(ok, score, -1e9)
        return acts[int(np.argmax(score))]
for label, pol in (("ATCS best", base), ("abandon late >0h", Abandon(0)), ("abandon late >2h", Abandon(2))):
    r = roll(pol, 42, 101, check=False)
    print(f"  {label:26s} KPI={r['kpi']:8.3f} min/job  done/day={r['dpd']:.2f}  wip_end={r['wip']:4d} overdue_open={r['overdue']:4d}  tardiness done={r['tard_done']:8.1f}h open={r['tard_open']:9.1f}h  sum reward={r['sA']:9.1f}h")
