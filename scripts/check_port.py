"""Check 1: the v0.5 port reproduces the HW2 numbers (seed 42, 100 daily batches)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tinyshop.shop import run_rule, summarize_batches, init_config

HW2 = {"WS default": 200.680, "WS best": 162.293, "ATCS default": 147.545, "ATCS best": 44.687}
w_best = init_config()["w"].copy(); w_best[1] = -0.16
cases = {
    "WS default": dict(rule="WS"),
    "WS best": dict(rule="WS", w=w_best),
    "ATCS default": dict(rule="ATCS", K1=1.0, K2=0.1),
    "ATCS best": dict(rule="ATCS", K1=30, K2=1.5),
}
only = sys.argv[1:] or list(cases)
for name in only:
    t0 = time.time()
    df, env = run_rule(seed=42, **cases[name])
    s = summarize_batches(df, 1)
    print(f"{name:13s} tardy={s.loc['tardy','Average']:.3f} (SE {s.loc['tardy','SE']:.3f}, n={s.loc['tardy','n']}) "
          f"HW2={HW2[name]:.3f}  done/day={s.loc['#done','Average']:.2f} setup/day={s.loc['#setup','Average']:.2f} "
          f"Lq={[round(s.loc[f'S{i}','Average'],3) for i in range(4)]}  wall={time.time()-t0:.1f}s", flush=True)
