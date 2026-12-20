"""How fast the world model simulates the shop, against PyDES (F7), project_plan.md 5.3.

Unit: factory-days per second = decisions per second / decisions per factory-day, the
latter from the PyDES run below (every operation is one dispatching decision, so it
hardly depends on the policy).

World model: ShopDreamer.imagination_speed, the policy acting inside the model (prior
step, actor, elapsed-time, reward and valid-action heads; no gradients; the run's
precision), for 1, 4, 16, ..., 16,384 factories at once. A rollout is imag_horizon + 1
steps, as in training. Each batch size first runs one untimed rollout, then rollouts
for as many imagined decisions as one training update has (batch_size x batch_length
starts x rollout steps), at least one. Eager PyTorch: training runs this loop inside
torch.compile, so it is a lower bound for the loop inside training.

PyDES: the HW2 condition (eval.days, eval.seed) with ATCS (k1=30, k2=1.5; no network,
so this is PyDES at its fastest), in 1 process and in collect.processes processes at
once (seeds eval.seed + i; the processes of the training collector). Run before the model
is loaded, in spawn processes that have imported tinyshop (and torch with it) before the
clock starts.

References from training (results/<run>/metrics.jsonl, medians): the collector's
decisions per second (collect.processes PyDES processes with the learned policy on the
GPU, the real experience of training), and the decisions imagined per second inside
the whole update (updates_per_s x batch_size x batch_length x imag_horizon, learning
included), drawn at batch_size x batch_length factories.

Run only on an idle machine (no training, no other measurement).
  python -m viz.speed --logdir results/r6_main --ckpt best.pt
Writes <logdir>/figs/f7_speed.{pdf,png} and speed.json.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import time

import numpy as np

PYDES_RULE = "atcs_best"


def _pydes(args):
    """One PyDES run (in a worker); returns (decisions, days, seconds)."""
    from tinyshop import rules
    from tinyshop.env import TinyShopEnv, run_episode
    days, seed = args
    env = TinyShopEnv(episode_days=days)
    t0 = time.perf_counter()
    ep = run_episode(env, rules.make_policy(PYDES_RULE, seed), seed)
    return len(ep["action"]) - 1, days, time.perf_counter() - t0


def _ready(_):
    import tinyshop.env  # noqa: F401  (import cost outside the timing)
    return os.getpid()


def pydes_speed(days, seed, processes):
    """{'1': ..., 'n': ...} decisions/s and factory-days/s, wall clock of the whole run."""
    ctx = mp.get_context("spawn")
    out = {}
    for n in (1, processes):
        with ctx.Pool(n) as pool:
            pool.map(_ready, range(n))
            t0 = time.perf_counter()
            runs = pool.map(_pydes, [(days, seed + i) for i in range(n)])
            wall = time.perf_counter() - t0
        dec = sum(r[0] for r in runs)
        out[str(n)] = {"processes": n, "decisions": dec, "factory_days": n * days, "wall_s": wall,
                       "decisions_per_s": dec / wall, "factory_days_per_s": n * days / wall,
                       "per_process_s": [r[2] for r in runs]}
    return out


def cpu_block_linear(agent):
    """Inference on the CPU: r2dreamer's BlockLinear multiplies through an einsum that copies
    its weight into the block-major layout on every call (92% of the CPU time of a decision,
    cheap on the GPU). Store that layout once per layer instead; the outputs are checked
    equal to the original layer's. Returns the number of layers changed."""
    import torch
    from networks import BlockLinear

    def forward(self, x):
        shape = x.shape[:-1]
        x = x.reshape(-1, self.blocks, self.in_ch // self.blocks).transpose(0, 1)  # (G, N, I/G)
        y = torch.bmm(x, self._w_gio).transpose(0, 1)                               # (N, G, O/G)
        return y.reshape(*shape, self.out_ch) + self.bias

    n = 0
    for m in agent.modules():
        if isinstance(m, BlockLinear):
            x = torch.randn(3, m.in_ch)
            ref = BlockLinear.forward(m, x)
            m._w_gio = m.weight.detach().permute(2, 1, 0).contiguous()             # (G, I/G, O/G)
            m.forward = forward.__get__(m)
            assert torch.allclose(m(x), ref, rtol=1e-5, atol=1e-5), "block layout changed the output"
            n += 1
    return n


def _policy_cpu(args):
    """One PyDES run driven by the learned policy on the CPU (in a worker, one thread):
    the agent's acting step (encoder, RSSM posterior step, actor) at every decision, as
    the training collector does on the GPU. Returns (decisions, days, seconds)."""
    import torch
    torch.set_num_threads(1)
    from agent.evaluate import evaluate_policy
    from viz.checkpoint import load_agent
    logdir, ckpt, days, seed = args
    cfg, agent, _ = load_agent(logdir, ckpt, "cpu")
    agent.eval()
    cpu_block_linear(agent)
    summary, _ = evaluate_policy(agent, days, seed)
    return summary["decisions"], days, summary["wall_s"]


def policy_cpu_speed(logdir, ckpt, days, seed, processes):
    """PyDES with the policy inferred on the CPU, in `processes` processes at once (seeds
    seed + i); each process loads the model before its clock starts (evaluate_policy times
    the episode only). Throughput = all decisions / slowest process."""
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes) as pool:
        runs = pool.map(_policy_cpu, [(logdir, ckpt, days, seed + i) for i in range(processes)])
    dec = sum(r[0] for r in runs)
    wall = max(r[2] for r in runs)
    return {"processes": processes, "threads_per_process": 1, "decisions": dec,
            "factory_days": processes * days, "wall_s": wall, "decisions_per_s": dec / wall,
            "factory_days_per_s": processes * days / wall, "per_process_s": [r[2] for r in runs]}


def model_speed(agent, batches, steps, per_update):
    out = []
    for b in batches:
        agent.imagination_speed(b, steps)                         # warm-up
        rollouts = max(1, math.ceil(per_update / (b * steps)))
        secs = 0.0
        for _ in range(rollouts):
            secs += b * steps / agent.imagination_speed(b, steps)
        out.append({"factories": b, "rollouts": rollouts, "seconds": secs,
                    "decisions_per_s": rollouts * b * steps / secs})
        print(f"  {b:>6} factories: {out[-1]['decisions_per_s']:,.0f} decisions/s ({secs:.1f} s)", flush=True)
    return out


def training_reference(logdir, cfg):
    rows = [json.loads(l) for l in open(os.path.join(logdir, "metrics.jsonl"), encoding="utf-8")]
    coll = [r["collector_decisions_per_s"] for r in rows if r.get("kind") == "collect"
            and r.get("collector_decisions_per_s")]
    ups = [r["updates_per_s"] for r in rows if r.get("kind") == "train" and r.get("updates_per_s")]
    starts = int(cfg.batch_size) * int(cfg.batch_length)
    return {"collector_decisions_per_s": statistics.median(coll),
            "updates_per_s": statistics.median(ups), "imagination_starts": starts,
            "imagined_decisions_per_s": statistics.median(ups) * starts * int(cfg.model.imag_horizon)}


def crossing(xs, ys, level):
    """Smallest x (log-interpolated) where ys reaches level; None if never."""
    for i in range(len(xs)):
        if ys[i] >= level:
            if i == 0:
                return float(xs[0])
            lx0, lx1, ly0, ly1 = map(math.log, (xs[i - 1], xs[i], ys[i - 1], ys[i]))
            return float(math.exp(lx0 + (math.log(level) - ly0) * (lx1 - lx0) / (ly1 - ly0)))
    return None


def plot(res, base):
    from viz import style
    plt = style.setup()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    fig.subplots_adjust(left=0.09, right=0.68, top=0.9, bottom=0.13)    # room for the longest end label
    per_day = res["decisions_per_factory_day"]
    xs = [m["factories"] for m in res["model"]]
    ys = [m["decisions_per_s"] / per_day for m in res["model"]]
    ax.plot(xs, ys, color=style.DREAM, lw=2.0, marker="o", ms=5)
    p1, pn = res["pydes"]["1"], res["pydes"][str(res["processes"])]
    tr = res["training"]
    lines = [(p1["factory_days_per_s"], "PyDES, 1 process", style.REAL, (0, (4, 3))),
             (pn["factory_days_per_s"], f"PyDES, {pn['processes']} processes", style.REAL, "-"),
             ((res["policy_cpu"]["decisions_per_s"] if "policy_cpu" in res else tr["collector_decisions_per_s"])
              / per_day, f"PyDES with policy, {pn['processes']} processes" if "policy_cpu" in res
              else "PyDES with policy, training", style.BASELINE, (0, (1, 2)))]
    for y, _, color, ls in lines:
        ax.axhline(y, color=color, lw=1.4, ls=ls, zorder=1)
    ax.plot([tr["imagination_starts"]], [tr["imagined_decisions_per_s"] / per_day], marker="D", ms=6,
            color="white", markeredgecolor=style.DREAM, markeredgewidth=1.6, zorder=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xs[0] / 1.6, xs[-1] * 1.6)
    lo = min(min(ys), min(y for y, *_ in lines), tr["imagined_decisions_per_s"] / per_day)
    hi = max(max(ys), max(y for y, *_ in lines), tr["imagined_decisions_per_s"] / per_day)
    ax.set_ylim(lo / 2.5, hi * 2.5)
    ax.set_xlabel("Shops simulated in parallel")
    ax.set_ylabel("Simulated days per second")
    ax.set_title("Simulation throughput")
    style.end_labels(ax, ax.get_xlim()[1], [(y, label, color) for y, label, color, _ in lines] +
                     [(ys[-1], "World model", style.DREAM)])
    ax.annotate("Training", (tr["imagination_starts"], tr["imagined_decisions_per_s"] / per_day),
                xytext=(6, -14), textcoords="offset points", ha="left", va="top", color=style.INK2,
                fontsize=style.LABEL_PT)
    return style.save(fig, base)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--max-power", type=int, default=7, help="largest batch 4**max_power (default 16,384)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    ap.add_argument("--replot", action="store_true", help="redraw from speed.json without measuring")
    ap.add_argument("--policy-cpu", action="store_true",
                    help="measure only PyDES with the policy on the CPU and add it to speed.json")
    args = ap.parse_args()
    out = args.out or os.path.join(args.logdir, "figs")
    if args.policy_cpu:
        from agent.model import load_config
        cfg = load_config(os.path.join(args.logdir, "config.yaml"))
        days, seed, procs = int(cfg.eval.days), int(cfg.eval.seed), int(cfg.collect.processes)
        print(f"PyDES + policy on CPU: {days} days, {procs} processes, 1 thread each", flush=True)
        res_path = os.path.join(out, "speed.json")
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        res["policy_cpu"] = policy_cpu_speed(args.logdir, args.ckpt, days, seed, procs)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(json.dumps({k: v for k, v in res["policy_cpu"].items() if k != "per_process_s"}, indent=1))
        return
    if args.replot:
        with open(os.path.join(out, "speed.json"), encoding="utf-8") as f:
            plot(json.load(f), os.path.join(out, "f7_speed"))
        print("redrawn", out)
        return
    from agent.model import load_config
    cfg = load_config(os.path.join(args.logdir, "config.yaml"))
    days, seed, procs = int(cfg.eval.days), int(cfg.eval.seed), int(cfg.collect.processes)
    print(f"PyDES: {PYDES_RULE}, {days} days, 1 and {procs} processes", flush=True)
    pydes = pydes_speed(days, seed, procs)
    per_day = pydes["1"]["decisions"] / days
    for k, v in pydes.items():
        print(f"  {k:>2} process(es): {v['decisions_per_s']:,.0f} decisions/s, "
              f"{v['factory_days_per_s']:.2f} factory-days/s", flush=True)

    from viz.checkpoint import load_agent
    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    agent.eval()
    steps = int(cfg.model.imag_horizon) + 1
    per_update = int(cfg.batch_size) * int(cfg.batch_length) * steps
    print(f"World model: rollouts of {steps} steps, {per_update:,} decisions per batch size", flush=True)
    model = model_speed(agent, [4 ** k for k in range(args.max_power + 1)], steps, per_update)
    res = {"checkpoint": os.path.join(args.logdir, args.ckpt), "device": str(agent.device),
           "precision": str(cfg.shop.precision) if "shop" in cfg else None,
           "pydes_rule": PYDES_RULE, "days": days, "seed": seed, "processes": procs,
           "decisions_per_factory_day": per_day, "rollout_steps": steps, "pydes": pydes, "model": model,
           "training": training_reference(args.logdir, cfg)}
    xs = [m["factories"] for m in model]
    ys = [m["decisions_per_s"] / per_day for m in model]
    res["model_factory_days_per_s"] = ys
    res["crossing_factories"] = {f"pydes_{k}": crossing(xs, ys, v["factory_days_per_s"]) for k, v in pydes.items()}
    res["crossing_factories"]["training_collector"] = crossing(
        xs, ys, res["training"]["collector_decisions_per_s"] / per_day)
    res["peak_over_pydes"] = {k: max(ys) / v["factory_days_per_s"] for k, v in pydes.items()}
    os.makedirs(out, exist_ok=True)
    plot(res, os.path.join(out, "f7_speed"))
    with open(os.path.join(out, "speed.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"decisions_per_factory_day": round(per_day, 1), "crossing": res["crossing_factories"],
                      "peak_over_pydes": {k: round(v, 1) for k, v in res["peak_over_pydes"].items()},
                      "training": {k: round(v, 1) for k, v in res["training"].items()}}, indent=1))
    print("written", out)


if __name__ == "__main__":
    main()
