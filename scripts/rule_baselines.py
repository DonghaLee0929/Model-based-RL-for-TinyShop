"""Rule baselines (EDD, FIFO, Random), ATCS and weighted-sum tuned on four scenario
sets, and one KPI table of every policy on the test scenarios 9001-9020.

Run from the project root:
  python -m scripts.rule_baselines                 (run what is missing, then the tables)
  python -m scripts.rule_baselines --report-only

Every run is one HW2 run (101 days, first daily batch dropped) with the loop of
scripts/behaviour_vs_atcs.py (its probe gives flow time, queue lengths and lateness spread). The
loop is that of scripts/compare_policies.py: ATCS 30/1.5 must give the atcs_best runs of
results/compare_policies/per_seed.json on every test seed.

Tuning grids: HW2's search values (the tuning cells of the HW2 notebook), crossed into a
full grid. HW2 searched k1 in 10..90 with k2 = 0.1, then k2 in 0.7..2.0 with k1 fixed, and w[1]
in -0.40..-0.10 with the other HW2 default weights, on seed 43, and evaluated on seed 42.
Selection sets:
  HW2         the HW2 values (ATCS 30/1.5, w[1] -0.16), searched on seed 43
  seed 42     best on HW2's evaluation seed alone (HW2 metric)
  validation  best mean tardy_all_hw2 on 8001-8005, the rule chosen as the learned model was
  test        best mean HW2 tardiness on 9001-9020 itself: tuned in hindsight on the test set
  per seed    each test scenario its own best grid point: the most favourable ATCS in hindsight
Only HW2 and validation are fair baselines; test and per seed see the test scenarios.
The table keeps the validation setting and the test-set hindsight setting (tinyshop.rules.TUNED
"policy" and "omniscient"; report() stops if TUNED is not this grid's picks), one row when they
are the same setting; EDD, FIFO and Random go in a note under it. summary.json keeps their rows and
every column of COLS; the table shows the SHOW columns.

WIP: jobs in the shop (created, not finished) over days 2-101, from the job log: time average
and maximum. The table's rules are rerun for it (their tardiness must not change), and the
learned policy (results/r7_cont/best.pt) is rerun with that loop (--part ours, on the GPU): its
tardiness must equal results/compare_checkpoints/final/behaviour_per_seed.json's r7 on every seed.

Rules run in a pool of CPU processes (13 by default: the 16-process limit with room for one
other job)."""
import argparse
import csv
import multiprocessing as mp
import os
import time

import numpy as np

from scripts import compare_checkpoints, compare_policies
from scripts.behaviour_vs_atcs import PER_SEED
from scripts.compare_policies import ROOT, SEEDS, _load, _save, paired

OUT = os.path.join(ROOT, "results", "rule_baselines")
DAYS = 101
VAL = list(range(8001, 8006))
HW2_EVAL, HW2_SEARCH = 42, 43
K1 = [float(v) for v in range(10, 100, 10)]
K2 = [0.1] + [float(v) for v in np.round(np.arange(.7, 2.01, .1), 2)]   # 0.1: k2 of HW2's k1 search
W1 = [float(v) for v in np.round(np.arange(-.4, -.099, .02), 2)]
GRID = {"atcs": [f"atcs:{a:g},{b:g}" for a in K1 for b in K2], "ws": [f"ws:{w:g}" for w in W1]}
HW2_PICK = {"atcs": "atcs:30,1.5", "ws": "ws:-0.16"}
FIXED = ["edd", "fifo", "random"]
ALL_SEEDS = [HW2_EVAL, HW2_SEARCH] + VAL + SEEDS
LABEL = {"atcs": "ATCS", "ws": "Weighted sum"}


def wip_stats(env):
    """Time-average and maximum number of jobs in the shop (created, not finished) over days
    2-101 (the HW2 window), from the job log; the end level must equal the shop's open jobs."""
    from tinyshop.env import DAY
    f = env.env.job_log.S
    c, d = f["created"].dropna().to_numpy(float), f["Done@"].dropna().to_numpy(float)
    ts, inv = np.unique(np.concatenate([c, d]), return_inverse=True)
    lvl = np.cumsum(np.bincount(inv, weights=np.r_[np.ones(len(c)), -np.ones(len(d))]))
    k0 = np.searchsorted(ts, DAY, side="right") - 1
    inside = ts > DAY
    times = np.r_[DAY, ts[inside], env.now]
    levels = np.r_[lvl[k0] if k0 >= 0 else 0.0, lvl[inside]]
    assert int(levels[-1]) == env.shop.open_jobs()[0], "job log and shop disagree on open jobs"
    return {"wip_mean": float(np.sum(levels * np.diff(times)) / (env.now - DAY)), "wip_max": int(levels.max())}


def _job(args):
    name, seed = args
    from tinyshop import rules
    from tinyshop.env import TinyShopEnv
    from tinyshop.shop import N_STATION, N_TYPE
    from agent.evaluate import _summary
    from scripts.behaviour_vs_atcs import Probe
    env = TinyShopEnv(episode_days=DAYS, record_jobs=True)
    obs = env.reset(seed)
    policy = rules.make_policy(name, seed)
    probe = Probe(N_STATION, N_TYPE)
    steps, t0 = 0, time.time()
    while not env.done:
        a = policy(env, obs)
        probe.before_step(env, a, None)
        obs, _, _ = env.step(a)
        steps += 1
    rec = {**_summary(env, steps, time.time() - t0), **probe.summary(env), **wip_stats(env)}
    for k in ("agree", "agree_slot", "agree_all", "agree_slot_all"):
        rec.pop(k, None)
    return name, seed, rec


def run(data, path, workers):
    names = FIXED + GRID["atcs"] + GRID["ws"]
    jobs = [(n, s) for s in SEEDS for n in FIXED + [HW2_PICK["atcs"], HW2_PICK["ws"]]]   # table rows first
    jobs += [(n, s) for n in names for s in ALL_SEEDS if (n, s) not in jobs]
    _pool([(n, s) for n, s in jobs if str(s) not in data.get(n, {})], data, path, workers)
    # WIP for the table's rules: rerun the runs saved before wip_stats
    _pool([(n, s) for n in table_rules(data) for s in SEEDS if "wip_max" not in data[n][str(s)]], data, path, workers)


def table_rules(data):
    return FIXED + list(dict.fromkeys(n for f in GRID for n in (HW2_PICK[f], pick(data, f, VAL, "tardy_all_hw2"),
                                                                 pick(data, f, SEEDS, "tardy"))))


def _pool(jobs, data, path, workers):
    if not jobs:
        return
    t0, done = time.time(), 0
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for name, seed, rec in pool.imap_unordered(_job, jobs, chunksize=2):
            old = data.get(name, {}).get(str(seed))
            if old is not None and (old["tardy"], old["wip_end"]) != (rec["tardy"], rec["wip_end"]):
                raise SystemExit(f"{name} seed {seed}: rerun differs from the saved run")
            data.setdefault(name, {})[str(seed)] = rec
            done += 1
            if done % 200 == 0 or done == len(jobs):
                _save(path, data)
                el = time.time() - t0
                print(f"{done}/{len(jobs)} runs, {el / 60:.1f} min, about {el / done * (len(jobs) - done) / 60:.1f} min left",
                      flush=True)


def run_ours(out):
    """The learned policy with WIP: scripts/behaviour_vs_atcs.run_model (the loop and seeding of
    scripts/compare_policies.py) on the final model, its probe extended by wip_stats."""
    from scripts import behaviour_vs_atcs as behaviour
    path = os.path.join(out, "ours.json")

    class ProbeWIP(behaviour.Probe):
        def summary(self, env):
            return {**super().summary(env), **wip_stats(env)}

    behaviour.Probe = ProbeWIP
    behaviour.run_model(_load(path), path, SEEDS, DAYS, "results/r7_cont", "best.pt")


def mean(data, name, seeds, metric):
    return float(np.mean([data[name][str(s)][metric] for s in seeds]))


def pick(data, family, seeds, metric):
    return min(GRID[family], key=lambda n: (mean(data, n, seeds, metric), n))


def grid_name(family, p):
    """tinyshop.rules.TUNED's setting as the grid's run name ("atcs:30,1.5", "ws:-0.18")."""
    return f"atcs:{p[0]:g},{p[1]:g}" if family == "atcs" else f"ws:{p:g}"


def check_tuned(data, family):
    """This grid's picks, which must be tinyshop.rules.TUNED's settings: "policy" on the
    validation scenarios (tardy_all_hw2, as the learned policy's checkpoint was picked),
    "omniscient" on the test scenarios themselves (HW2 tardiness)."""
    from tinyshop.rules import TUNED
    val, test = pick(data, family, VAL, "tardy_all_hw2"), pick(data, family, SEEDS, "tardy")
    for how, n in (("policy", val), ("omniscient", test)):
        if grid_name(family, TUNED[how][family]) != n:
            raise SystemExit(f"tinyshop.rules.TUNED[{how!r}][{family!r}] is not this grid's pick {n}")
    return val, test


def rows(data, ours):
    """(label, selection, parameters, {seed: record}) for the table rows, then the note's rules."""
    out = [("Model-based RL (370k)", "validation 8001-8005", "", ours)]
    for fam in ("atcs", "ws"):
        val, test = check_tuned(data, fam)
        sel = ([("validation 8001-8005; the test-set hindsight pick is the same setting", val)] if val == test else
               [("validation 8001-8005", val), ("test 9001-9020, hindsight", test)])
        for how, n in sel:
            out.append((LABEL[fam], how, n.split(":")[1], {str(s): data[n][str(s)] for s in SEEDS}))
    note = [(lab, "", "", {str(s): data[n][str(s)] for s in SEEDS})
            for n, lab in (("edd", "EDD"), ("fifo", "FIFO"), ("random", "Random"))]
    return out, note


COLS = [("Average tardiness (min/job)", lambda r: r["tardy"], "{:.1f}"),
        ("Late share (%)", lambda r: 100 * r["late_share"], "{:.1f}"),
        ("Mean lateness of late jobs (h)", lambda r: r["late_mean_h"], "{:.2f}"),
        ("90th pct lateness (h)", lambda r: r["late_h_pct"]["p90"], "{:.2f}"),
        ("Maximum tardiness (h)", lambda r: r["late_h_max"], "{:.1f}"),
        ("Throughput (jobs/day)", lambda r: r["done_per_day"], "{:.2f}"),
        ("Setups per day", lambda r: r["setup_per_day"], "{:.1f}"),
        ("Mean flow time (h)", lambda r: r["flow_h"], "{:.2f}"),
        ("Mean queue length (jobs)", lambda r: float(np.mean(r["queue"])), "{:.2f}"),
        ("Mean WIP (jobs)", lambda r: r["wip_mean"], "{:.1f}"),
        ("Max WIP (jobs)", lambda r: r["wip_max"], "{:.1f}"),
        ("Max WIP, worst scenario (jobs)", lambda r: r["wip_max"], "{:.0f}", np.max)]
SHOW = ["Average tardiness (min/job)", "Late share (%)", "Maximum tardiness (h)", "Mean flow time (h)",
        "Setups per day", "Throughput (jobs/day)", "Max WIP (jobs)"]


def report(data, out):
    final = _load(os.path.join(compare_checkpoints.FINAL, PER_SEED))["r7"]
    ours_rec = _load(os.path.join(out, "ours.json")).get("r7", {})
    if len(ours_rec) < len(SEEDS):
        raise SystemExit("results/rule_baselines/ours.json: run --part ours first (learned policy with WIP)")
    check_ours = max(abs(ours_rec[str(s)]["tardy"] - final[str(s)]["tardy"]) for s in SEEDS)
    per_seed = _load(os.path.join(compare_policies.OUT, "per_seed.json"))
    check = max(abs(data[HW2_PICK["atcs"]][str(s)]["tardy"] - per_seed["atcs_best"][str(s)]["tardy"]) for s in SEEDS)
    table, note = rows(data, ours_rec)
    ours = np.array([ours_rec[str(s)]["tardy"] for s in SEEDS])
    head = ["Policy", "Tuned on"] + SHOW
    lines, csv_rows, summary = [], [], []
    for i, (lab, how, par, recs) in enumerate(table + note):
        vals = [float((c[3] if len(c) > 3 else np.mean)([c[1](recs[str(s)]) for s in SEEDS])) for c in COLS]
        t = np.array([recs[str(s)]["tardy"] for s in SEEDS])
        if i == 0:
            diff, low = "", ""
        else:
            p = paired(ours, t)
            diff = f"{p['mean']:+.1f} [{p['ci95'][0]:+.1f}, {p['ci95'][1]:+.1f}]"
            low = f"{p['lower_on']}/{p['n']}"
        shown = {c[0]: c[2].format(v) for v, c in zip(vals, COLS)}
        cells = [lab, how] + [shown[k] for k in SHOW]
        if i < len(table):
            lines.append("| " + " | ".join(cells) + " |")
            csv_rows.append(cells)
        summary.append({"policy": lab, "tuned_on": how, "parameters": par, "in_table": i < len(table),
                        **{c[0]: v for c, v in zip(COLS, vals)}, "ours_minus_policy": diff, "ours_lower_on": low})
    rng = lambda k: f"{min(r[k] for r in summary if not r['in_table']):,.0f}-{max(r[k] for r in summary if not r['in_table']):,.0f}"
    md = ["# Rule baselines: every policy on test scenarios 9001-9020 (n=20), 101 days, mean over scenarios",
          "",
          f"Checks: model-based RL rerun vs results/compare_checkpoints/final r7, and ATCS 30/1.5 vs results/compare_policies atcs_best: "
          f"max |HW2 tardiness difference| over seeds = {check_ours:.2e} and {check:.2e} min.",
          "Tuning grid: HW2's search values crossed (k1 10-90 by 10; k2 0.1 and 0.7-2.0 by 0.1; w[1] -0.40 to -0.10 by 0.02).",
          "'test 9001-9020, hindsight': the one setting with the lowest mean tardiness over the 20 test scenarios "
          "themselves (the best a single fixed setting can do on this test; not a fair baseline).",
          "Validation 8001-8005: the grid setting with the lowest mean tardy_all_hw2 on the validation scenarios, "
          "the rule the learned model's checkpoint was chosen by.",
          "Max WIP: jobs in the shop (created, not finished), each scenario's maximum over days 2-101, mean over scenarios.",
          "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + lines
    md += ["", f"EDD, FIFO and Random (not in the table; they ignore setups): {rng('Average tardiness (min/job)')} min/job, "
               f"{rng('Setups per day')} setups per day, "
               f"max WIP {rng('Max WIP (jobs)')} jobs (mean over scenarios)."]
    md += ["", "Validation means of the HW2 picks vs the validation picks (tardy_all_hw2, min):", ""]
    for fam in GRID:
        v = pick(data, fam, VAL, "tardy_all_hw2")
        md.append(f"- {LABEL[fam]}: HW2 {HW2_PICK[fam].split(':')[1]} = {mean(data, HW2_PICK[fam], VAL, 'tardy_all_hw2'):.2f}; "
                  f"validation pick {v.split(':')[1]} = {mean(data, v, VAL, 'tardy_all_hw2'):.2f}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "kpi_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "kpi_table.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(csv_rows)
    _save(os.path.join(out, "summary.json"), {"rows": summary, "check_ours_vs_compare_checkpoints": check_ours,
                                               "check_atcs_vs_compare_policies": check})
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--part", choices=["all", "rules", "ours"], default="all",
                    help="rules: CPU pool only; ours: the learned policy only (GPU); all: both, then the tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "runs.json")
    data = _load(path)
    if not args.report_only:
        if args.part in ("all", "rules"):
            run(data, path, args.workers)
        if args.part in ("all", "ours"):
            run_ours(args.out)
    if args.report_only or args.part == "all":
        report(data, args.out)


if __name__ == "__main__":
    main()
