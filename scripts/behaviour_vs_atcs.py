"""How the learned policy schedules, next to ATCS best, on the test scenarios.

Run from the project root, after scripts/compare_policies.py:
  python -m scripts.behaviour_vs_atcs                 (run what is missing, then tables)
  python -m scripts.behaviour_vs_atcs --report-only

Same seeds as scripts/compare_policies.py (common random numbers), 101 days. r7 best.pt takes the
most probable action in one policy batch with the same loop and seeding as
agent.evaluate.evaluate_policies, so its runs are those of scripts/compare_policies.py (checked: the
HW2 tardiness per seed must equal results/compare_policies/per_seed.json).
At every r7 decision the ATCS best action is computed from the same state and not executed
(the ATCS rule reads the shop and changes nothing).

Measured per run, all read from PyDES (nothing is simulated here):
- ATCS agreement: share of decisions where r7 picks ATCS's (sub-queue, machine), and where it
  picks ATCS's sub-queue on either machine; by deciding station.
- Choices by job type: share of a station's dispatches going to each job type.
- Setups per day by station, mean queue length by station (PyDES daily time averages), both
  over days 2-101 as the HW2 batches.
- Machine state time shares (idle / work / setup / repair) by station, from the PyDES machine
  state timers, from the first decision on day 2 to the end.
- Late jobs by job type and the spread of lateness among late jobs, over the job set of
  tardy_all_hw2 (finished from day 2 on, plus jobs open at the end)."""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from scripts.compare_policies import OUT, ROOT, SEEDS, _load, _save

PER_SEED = "behaviour_per_seed.json"   # in OUT, and in scripts/compare_checkpoints.FINAL for the final model
STATES = ["IDLE", "WORK", "SETUP", "CM"]
POLICIES = ["r7", "atcs_best"]


def _station_of(machine_name):
    return int(machine_name.split("_")[0][1:])


class Probe:
    """Per-run counters filled during the run and the summary read from PyDES at the end."""
    def __init__(self, n_station, n_type):
        self.n_station, self.n_type = n_station, n_type
        self.decisions = np.zeros(n_station)
        self.agree = np.zeros(n_station)
        self.agree_slot = np.zeros(n_station)
        self.by_type = np.zeros((n_station, n_type))
        self.snap, self.t_snap = None, None

    def before_step(self, env, action, expert):
        from tinyshop.env import DAY
        from tinyshop.shop import N_MACHINE
        if self.snap is None and env.now >= DAY:
            self.t_snap = env.now
            self.snap = {m.name: m.stat.get_stat_series().copy()
                         for st in env.shop.stations for m in st.all_machines}
        s = env.cur
        self.decisions[s] += 1
        if expert is not None:
            self.agree[s] += action == expert
            self.agree_slot[s] += action // N_MACHINE == expert // N_MACHINE
        self.by_type[s, (action // N_MACHINE) % self.n_type] += 1

    def summary(self, env):
        from tinyshop.env import DAY
        frame = env.batch_frame().iloc[1:]
        out = {"decisions": self.decisions.tolist(),
               "agree": (self.agree / np.maximum(self.decisions, 1)).tolist(),
               "agree_slot": (self.agree_slot / np.maximum(self.decisions, 1)).tolist(),
               "agree_all": float(self.agree.sum() / max(self.decisions.sum(), 1)),
               "agree_slot_all": float(self.agree_slot.sum() / max(self.decisions.sum(), 1)),
               "type_share": (self.by_type / np.maximum(self.by_type.sum(1, keepdims=True), 1)).tolist(),
               "queue": [float(frame[f"S{s}"].mean()) for s in range(self.n_station)],
               "setups_per_day": [float(frame[f"#setup_S{s}"].mean()) for s in range(self.n_station)],
               "setups_per_day_all": float(frame["#setup"].mean())}
        span = env.now - self.t_snap
        st = np.zeros((self.n_station, len(STATES)))
        for station in env.shop.stations:
            for m in station.all_machines:
                total = m.stat.get_stat_series()
                st[_station_of(m.name)] += [(total[k] - self.snap[m.name][k]) for k in STATES]
        out["state_share"] = (st / st.sum(1, keepdims=True)).tolist()
        out["state_span_days"] = float(span / DAY)
        out["cm_events"] = [int(sum(m.counts["#CM"] for m in s.all_machines)) for s in env.shop.stations]

        f = env.env.job_log.S
        done = f.loc[f["Done@"].notna() & (f["Done@"] >= DAY)]
        open_ = f.loc[f["Done@"].isna() & f["created"].notna()]
        tardy = np.concatenate([done["Tardy"].to_numpy(float),
                                np.maximum(env.now - open_["due"].to_numpy(float), 0.0)])
        types = np.concatenate([done["type"].to_numpy(int), open_["type"].to_numpy(int)])
        late = tardy > 0
        lh = tardy[late] / 60.0
        out["late_by_type"] = [float(late[types == k].mean()) if (types == k).any() else 0.0
                               for k in range(self.n_type)]
        out["late_mean_h_by_type"] = [float(lh[types[late] == k].mean()) if (types[late] == k).any() else 0.0
                                      for k in range(self.n_type)]
        out["jobs_by_type"] = [int((types == k).sum()) for k in range(self.n_type)]
        out["late_h_pct"] = {f"p{p}": float(np.percentile(lh, p)) if len(lh) else 0.0 for p in (50, 90, 99)}
        out["late_h_max"] = float(lh.max()) if len(lh) else 0.0
        out["flow_h"] = float((done["Done@"] - done["created"]).mean() / 60.0)
        return out


def _rule_job(args):
    seed, days = args
    from tinyshop import rules
    from tinyshop.env import TinyShopEnv
    from tinyshop.shop import N_STATION, N_TYPE
    from agent.evaluate import _summary
    env = TinyShopEnv(episode_days=days, record_jobs=True)
    obs = env.reset(seed)
    policy = rules.make_policy("atcs_best")
    probe = Probe(N_STATION, N_TYPE)
    steps, t0 = 0, time.time()
    while not env.done:
        a = policy(env, obs)
        probe.before_step(env, a, a)
        obs, _, _ = env.step(a)
        steps += 1
    return seed, {**_summary(env, steps, time.time() - t0), **probe.summary(env)}



def run_rule(data, path, seeds, days, workers):
    todo = [s for s in seeds if str(s) not in data.get("atcs_best", {})]
    if not todo:
        return
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
        for seed, s in pool.imap_unordered(_rule_job, [(s, days) for s in todo]):
            data.setdefault("atcs_best", {})[str(seed)] = s
            _save(path, data)
    print(f"atcs_best: {len(todo)} runs in {time.time() - t0:.0f} s", flush=True)


def run_model(data, path, seeds, days, logdir, ckpt):
    """agent.evaluate.evaluate_policies' loop (same batch, seeding and action choice) with the
    probe and the ATCS action beside every decision."""
    if all(str(s) in data.get("r7", {}) for s in seeds):
        return
    import torch
    from agent.evaluate import _summary
    from agent.model import ShopDreamer, load_config
    from tinyshop import rules
    from tinyshop.env import TinyShopEnv
    from tinyshop.shop import N_STATION, N_TYPE
    logdir = os.path.join(ROOT, logdir)
    cfg = load_config(os.path.join(logdir, "config.yaml"))
    agent = ShopDreamer(cfg).to(cfg.device)
    agent.restore(torch.load(os.path.join(logdir, ckpt), map_location=cfg.device, weights_only=False)["model"])
    agent.eval()
    atcs = rules.make_policy("atcs_best")
    envs = [TinyShopEnv(episode_days=days, record_jobs=True) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    probes = [Probe(N_STATION, N_TYPE) for _ in seeds]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = [not env.done for env in envs]
    steps = [0] * n
    first, t0 = True, time.time()
    dev = agent.device
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=cuda):
        torch.manual_seed(int(seeds[0]))
        while any(active):
            o = {"state": torch.from_numpy(np.stack([x["state"] for x in obs])).to(dev),
                 "mask": torch.from_numpy(np.stack([x["mask"] for x in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                if not active[i]:
                    continue
                a = int(acts[i])
                probes[i].before_step(env, a, atcs(env, obs[i]))
                steps[i] += 1
                nxt, _, _ = env.step(a)
                if env.done:
                    active[i] = False
                else:
                    obs[i] = nxt
            first = False
    wall = time.time() - t0
    for i, (env, seed) in enumerate(zip(envs, seeds)):
        data.setdefault("r7", {})[str(seed)] = {**_summary(env, steps[i], wall), **probes[i].summary(env)}
    _save(path, data)
    print(f"r7: {n} runs in {wall:.0f} s", flush=True)


def report(data, seeds, out):
    per_seed = _load(os.path.join(out, "per_seed.json"))
    check = {}
    for k in POLICIES:
        if k in per_seed:
            diff = max(abs(data[k][str(s)]["tardy"] - per_seed[k][str(s)]["tardy"]) for s in seeds)
            check[k] = diff
    mean = lambda k, key: np.mean([np.asarray(data[k][str(s)][key], dtype=float) for s in seeds], axis=0)
    sd = lambda k, key: np.std([np.asarray(data[k][str(s)][key], dtype=float) for s in seeds], axis=0, ddof=1)
    res = {"seeds": seeds, "same_runs_as_compare_policies_max_abs_tardy_diff": check, "policies": {}}
    for k in POLICIES:
        res["policies"][k] = {key: np.asarray(mean(k, key)).tolist() for key in
                              ["tardy", "late_share", "late_mean_h", "agree", "agree_slot", "agree_all",
                               "agree_slot_all", "type_share", "queue", "setups_per_day", "setups_per_day_all",
                               "state_share", "cm_events", "late_by_type", "late_mean_h_by_type",
                               "jobs_by_type", "late_h_max", "flow_h", "wip_end", "done_per_day"]}
        res["policies"][k]["late_h_pct"] = {p: float(np.mean([data[k][str(s)]["late_h_pct"][p] for s in seeds]))
                                            for p in ("p50", "p90", "p99")}
        res["policies"][k]["sd"] = {key: np.asarray(sd(k, key)).tolist() for key in ["setups_per_day_all", "flow_h"]}

    r, a = res["policies"]["r7"], res["policies"]["atcs_best"]
    L = [f"Behaviour against ATCS, seeds {seeds[0]}-{seeds[-1]} (n={len(seeds)}), 101 days; mean over seeds. "
         f"Same runs as scripts/compare_policies.py (max |tardy difference| per seed: {check}).", "",
         "| | r7 best.pt | ATCS best |", "|---|---|---|",
         f"| HW2 tardy (min/job) | {r['tardy']:.2f} | {a['tardy']:.2f} |",
         f"| late share | {100 * r['late_share']:.1f}% | {100 * a['late_share']:.1f}% |",
         f"| mean lateness of late jobs (h) | {r['late_mean_h']:.2f} | {a['late_mean_h']:.2f} |",
         f"| lateness of late jobs, median / 90th / 99th pct (h) | "
         f"{r['late_h_pct']['p50']:.2f} / {r['late_h_pct']['p90']:.2f} / {r['late_h_pct']['p99']:.2f} | "
         f"{a['late_h_pct']['p50']:.2f} / {a['late_h_pct']['p90']:.2f} / {a['late_h_pct']['p99']:.2f} |",
         f"| worst lateness (h) | {r['late_h_max']:.2f} | {a['late_h_max']:.2f} |",
         f"| mean flow time of finished jobs (h) | {r['flow_h']:.2f} | {a['flow_h']:.2f} |",
         f"| setups per day, all | {r['setups_per_day_all']:.1f} | {a['setups_per_day_all']:.1f} |",
         f"| ATCS agreement, same (sub-queue, machine) | {100 * r['agree_all']:.1f}% | 100% |",
         f"| ATCS agreement, same sub-queue | {100 * r['agree_slot_all']:.1f}% | 100% |", "",
         "By station (S1-S4, Station 1-4 of the HW2 handout): r7 / ATCS", "",
         "| | S1 | S2 | S3 | S4 |", "|---|---|---|---|---|"]
    row = lambda name, f: L.append(f"| {name} | " + " | ".join(f(s) for s in range(4)) + " |")
    row("decisions per run (r7)", lambda s: f"{np.mean([data['r7'][str(x)]['decisions'][s] for x in seeds]):.0f}")
    row("ATCS agreement (r7), same pair / same sub-queue", lambda s: f"{100 * r['agree'][s]:.0f}% / {100 * r['agree_slot'][s]:.0f}%")
    row("setups per day", lambda s: f"{r['setups_per_day'][s]:.1f} / {a['setups_per_day'][s]:.1f}")
    row("mean queue length (jobs)", lambda s: f"{r['queue'][s]:.2f} / {a['queue'][s]:.2f}")
    for j, name in enumerate(["idle", "work", "setup", "repair"]):
        row(f"machine time {name}", lambda s, j=j: f"{100 * r['state_share'][s][j]:.1f}% / {100 * a['state_share'][s][j]:.1f}%")
    row("repairs per run", lambda s: f"{r['cm_events'][s]:.1f} / {a['cm_events'][s]:.1f}")
    L += ["", "By job type (1-4): r7 / ATCS", "", "| | type 1 | type 2 | type 3 | type 4 |", "|---|---|---|---|---|"]
    rowt = lambda name, f: L.append(f"| {name} | " + " | ".join(f(k) for k in range(4)) + " |")
    rowt("jobs per run", lambda k: f"{r['jobs_by_type'][k]:.0f} / {a['jobs_by_type'][k]:.0f}")
    rowt("late share", lambda k: f"{100 * r['late_by_type'][k]:.1f}% / {100 * a['late_by_type'][k]:.1f}%")
    rowt("mean lateness of late jobs (h)", lambda k: f"{r['late_mean_h_by_type'][k]:.2f} / {a['late_mean_h_by_type'][k]:.2f}")
    # (each job passes every station once, so the dispatch share by job type is the same 25% for
    # every policy over a run; it stays in behaviour_per_seed.json as type_share and is not tabled)
    from scripts.compare_policies import paired
    col = lambda k, f: np.array([f(data[k][str(x)]) for x in seeds], dtype=float)
    tests = [("setups per day", lambda d: d["setups_per_day_all"]),
             ("S2 mean queue (jobs)", lambda d: d["queue"][1]), ("S3 mean queue (jobs)", lambda d: d["queue"][2]),
             ("mean flow time (h)", lambda d: d["flow_h"]),
             ("90th pct lateness of late jobs (h)", lambda d: d["late_h_pct"]["p90"]),
             ("worst lateness (h)", lambda d: d["late_h_max"])]
    tests += [(f"late share, type {k + 1}", lambda d, k=k: d["late_by_type"][k]) for k in range(4)]
    L += ["", "Paired r7 − ATCS over seeds: mean and 95% t interval, seeds where r7 is lower", "",
          "| | r7 − ATCS | 95% CI | r7 lower on |", "|---|---|---|---|"]
    res["paired_r7_minus_atcs"] = {}
    for name, f in tests:
        t = paired(col("r7", f), col("atcs_best", f))
        res["paired_r7_minus_atcs"][name] = t
        sc, u = (100.0, " pp") if name.startswith("late share") else (1.0, "")
        L.append(f"| {name} | {sc * t['mean']:+.2f}{u} | [{sc * t['ci95'][0]:+.2f}, {sc * t['ci95'][1]:+.2f}] | "
                 f"{t['lower_on']}/{t['n']} |")
    _save(os.path.join(out, "behaviour_summary.json"), res)
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "behaviour_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--logdir", default="results/r7_main", help="run of the learned policy (key r7)")
    ap.add_argument("--ckpt", default="best.pt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, PER_SEED)
    data = _load(path)
    if not args.report_only:
        from agent.model import load_config
        days = int(load_config().eval.days)
        run_rule(data, path, SEEDS, days, args.workers)   # CPU pool first, before CUDA starts
        run_model(data, path, SEEDS, days, args.logdir, args.ckpt)
    report(data, SEEDS, args.out)


if __name__ == "__main__":
    main()
