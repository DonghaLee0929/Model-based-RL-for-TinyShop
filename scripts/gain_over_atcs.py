"""Why the learned policy has lower average tardiness than ATCS, on the test scenarios.

Run from the project root (one GPU job, about 30 min; resumes from per_seed.json):
  python -m scripts.gain_over_atcs --logdir results/r7_cont --ckpt best.pt
  python -m scripts.gain_over_atcs --report-only

Two analyses in one batch of runs, all read from PyDES (nothing is simulated here):

1. Decisions. With the policy at every station (the runs of scripts/compare_policies.py, same loop,
   seeding and action choice as scripts/behaviour_vs_atcs.run_model), each decision records the job the policy dispatches and the
   job ATCS best (k1 = 30, k2 = 1.5) would dispatch from the same state: job type, visit, slack
   (due - now - remaining processing), processing time of the step, setup time, remaining
   processing, and time waited at the station. decisions.npz holds one row per decision.

2. Station swap. The deciding station picks who acts: "policy at S" runs the policy at station S
   and ATCS at the other three; "ATCS at S" the reverse. The policy's recurrent state receives the
   action that was executed (one-hot), so it follows the real trajectory. With the two pure
   policies this gives where the difference in average tardiness comes from.

Results: results/gain_over_atcs/ (decisions.npz, per_seed.json, summary.json, summary.md)."""
import argparse
import os
import time

import numpy as np

from scripts import compare_checkpoints
from scripts.compare_policies import ROOT, SEEDS, _load, _save

OUT = os.path.join(ROOT, "results", "gain_over_atcs")
COLS = ["seed", "station", "now", "same",
        "p_type", "p_round", "p_slack", "p_pt", "p_setup", "p_rem", "p_wait",
        "a_type", "a_round", "a_slack", "a_pt", "a_setup", "a_rem", "a_wait",
        "n_slots", "n_idle"]


def configs():
    """(name, stations where the policy acts)."""
    out = [("policy", (0, 1, 2, 3)), ("atcs", ())]
    for s in range(4):
        out.append((f"policy_at_S{s + 1}", (s,)))
        out.append((f"atcs_at_S{s + 1}", tuple(x for x in range(4) if x != s)))
    return out


def job_row(env, action):
    """Features of the job that `action` dispatches, read from the deciding station."""
    from tinyshop.shop import N_MACHINE
    station = env.shop.stations[env.cur]
    slot, mid = divmod(int(action), N_MACHINE)
    job = station.job_Q[slot].heap[0]
    machine = station.all_machines[mid]
    now = env.now
    return [job.type, job.round, job.slack_time(now), job.get_pt(), machine.setup_time(job),
            job.remaining_PT(), now - job.station_arrival]


def run(logdir, ckpt, seeds, days, out, only=None, tag=""):
    """Each configuration as its own batch of the test seeds, as agent.evaluate.evaluate_policies runs
    scripts/compare_policies.py (one batch of 20, torch seeded with the first seed): the batch size
    changes the GPU arithmetic, so only this layout gives its runs for "policy". Saves per_seed.json
    (per_seed_<tag>.json with a tag, so that several processes can take disjoint `only` lists) after
    every configuration."""
    import torch
    from agent.model import ShopDreamer, load_config
    from tinyshop import rules
    cfg = load_config(os.path.join(ROOT, logdir, "config.yaml"))
    agent = ShopDreamer(cfg).to(cfg.device)
    agent.restore(torch.load(os.path.join(ROOT, logdir, ckpt), map_location=cfg.device,
                             weights_only=False)["model"])
    agent.eval()
    atcs = rules.make_policy("atcs_best")
    path = os.path.join(out, f"per_seed_{tag}.json" if tag else "per_seed.json")
    per = _load(path)
    todo = [c for c in configs() if not only or c[0] in only]
    if only:
        todo.sort(key=lambda c: only.index(c[0]))     # the order asked for
    for name, where in todo:
        if name in per and (name != "policy" or os.path.exists(os.path.join(out, "decisions.npz"))):
            continue
        res, rows = run_batch(agent, atcs, name, where, seeds, days)
        per[name] = res
        _save(path, per)
        if name == "policy":
            np.savez_compressed(os.path.join(out, "decisions.npz"), rows=rows, cols=np.array(COLS))


def run_batch(agent, atcs, name, where, seeds, days):
    import torch
    from agent.evaluate import _summary
    from tinyshop.env import TinyShopEnv
    envs = [TinyShopEnv(episode_days=days, record_jobs=True) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = [not env.done for env in envs]
    steps = [0] * n
    rows = []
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
            executed = acts.copy()
            for i, env in enumerate(envs):
                if not active[i]:
                    continue
                p = int(acts[i])
                if env.cur in where:
                    a = p
                    if name == "policy":
                        e = atcs(env, obs[i])
                        station = env.shop.stations[env.cur]
                        rows.append([seeds[i], env.cur, env.now, float(p == e)] + job_row(env, p) + job_row(env, e)
                                    + [sum(q.qsize() > 0 for q in station.job_Q.values()),
                                       len(station.idle_machines)])
                else:
                    a = atcs(env, obs[i])
                executed[i] = a
                steps[i] += 1
                nxt, _, _ = env.step(a)
                if env.done:
                    active[i] = False
                else:
                    obs[i] = nxt
            if (executed != acts).any():
                one = torch.zeros_like(latent["prev_action"])
                one[torch.arange(n, device=dev), torch.from_numpy(executed).to(dev)] = 1
                latent["prev_action"] = one
            first = False
    wall = time.time() - t0
    print(f"{name}: {n} runs in {wall:.0f} s", flush=True)
    return {str(seed): _summary(env, steps[i], wall) for i, (env, seed) in enumerate(zip(envs, seeds))}, \
        np.asarray(rows, dtype=float)


def paired(a, b):
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def load_per_seed(out=OUT):
    """per_seed.json merged with the per_seed_<tag>.json of parallel runs."""
    per = {}
    for fn in sorted(os.listdir(out)):
        if fn.startswith("per_seed") and fn.endswith(".json"):
            per.update(_load(os.path.join(out, fn)))
    return per


def report(out, seeds):
    per = load_per_seed(out)
    z = np.load(os.path.join(out, "decisions.npz"))
    D = {c: z["rows"][:, k] for k, c in enumerate(COLS)}
    checkpoints = _load(os.path.join(compare_checkpoints.OUT, "per_seed.json"))
    lines = ["Gain over ATCS, seeds 9001-9020 (n=20), 101 days. Average tardiness is tardy (HW2 KPI, min/job).", ""]
    summary = {}

    def col(name, key="tardy"):
        return np.array([per[name][str(s)][key] for s in seeds])
    ref = checkpoints.get("r7_cont", {})
    if ref:
        diff = max(abs(per["policy"][str(s)]["tardy"] - ref[str(s)]["tardy"]) for s in seeds)
        lines.append(f"Check: policy runs against results/compare_checkpoints r7_cont, max |tardy difference| per seed {diff:.4f}.")
        lines.append("")
    pol, atc = col("policy"), col("atcs")
    gap = atc.mean() - pol.mean()
    lines += ["## Station swap", "",
              "| Runs | Average tardiness (min/job) | Share of the ATCS-to-policy gain | vs ATCS, 95% CI |",
              "|---|---|---|---|"]
    summary["swap"] = {}
    for name, _ in configs():
        if name not in per:
            continue
        v = col(name)
        share = (atc.mean() - v.mean()) / gap
        d = paired(v, atc)
        summary["swap"][name] = {"tardy": float(v.mean()), "share_of_gain": float(share), "vs_atcs": d}
        lines.append(f"| {name} | {v.mean():.2f} | {100 * share:.0f}% | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] |")
    lines.append("")

    same = D["same"] == 1
    lines += ["## Decisions where the policy and ATCS differ", "",
              f"Decisions: {len(same)}, same job and machine as ATCS: {100 * same.mean():.1f}%.", ""]
    diff = ~same
    summary["decisions"] = {"n": int(len(same)), "same": float(same.mean())}
    rows = []
    for s in range(4):
        m = diff & (D["station"] == s)
        if not m.any():
            continue
        dslack = (D["p_slack"][m] - D["a_slack"][m]) / 60.0
        dpt = D["p_pt"][m] - D["a_pt"][m]
        r = {"station": s + 1, "differ": float(m.sum() / max((D["station"] == s).sum(), 1)),
             "less_slack": float((dslack < 0).mean()), "median_dslack_h": float(np.median(dslack)),
             "longer_pt": float((dpt > 0).mean()), "shorter_pt": float((dpt < 0).mean()),
             "same_job_other_machine": float(((D["p_slack"][m] == D["a_slack"][m]) & (dpt == 0)).mean()),
             "p_setup": float((D["p_setup"][m] > 0).mean()), "a_setup": float((D["a_setup"][m] > 0).mean()),
             "p_overdue": float((D["p_slack"][m] + D["p_rem"][m] < 0).mean()),
             "a_overdue": float((D["a_slack"][m] + D["a_rem"][m] < 0).mean()),
             "p_wait_h": float(D["p_wait"][m].mean() / 60), "a_wait_h": float(D["a_wait"][m].mean() / 60),
             "p_type": np.bincount(D["p_type"][m].astype(int), minlength=4).tolist(),
             "a_type": np.bincount(D["a_type"][m].astype(int), minlength=4).tolist()}
        rows.append(r)
    summary["decisions"]["by_station"] = rows
    lines += ["| | " + " | ".join(f"S{r['station']}" for r in rows) + " |",
              "|---|" + "---|" * len(rows)]

    def line(label, f):
        lines.append(f"| {label} | " + " | ".join(f(r) for r in rows) + " |")
    line("decisions that differ", lambda r: f"{100 * r['differ']:.0f}%")
    line("policy job has less slack", lambda r: f"{100 * r['less_slack']:.0f}%")
    line("median slack difference, policy - ATCS (h)", lambda r: f"{r['median_dslack_h']:+.2f}")
    line("policy step longer / shorter", lambda r: f"{100 * r['longer_pt']:.0f}% / {100 * r['shorter_pt']:.0f}%")
    line("needs a setup, policy / ATCS", lambda r: f"{100 * r['p_setup']:.0f}% / {100 * r['a_setup']:.0f}%")
    line("job already past due, policy / ATCS", lambda r: f"{100 * r['p_overdue']:.0f}% / {100 * r['a_overdue']:.0f}%")
    line("time waited at the station, policy / ATCS (h)", lambda r: f"{r['p_wait_h']:.2f} / {r['a_wait_h']:.2f}")
    line("job type 1-4, policy", lambda r: " ".join(str(x) for x in r["p_type"]))
    line("job type 1-4, ATCS", lambda r: " ".join(str(x) for x in r["a_type"]))
    lines.append("")
    _save(os.path.join(out, "summary.json"), summary)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--logdir", default="results/r7_cont")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated configurations to run (default: all)")
    ap.add_argument("--tag", default="", help="write per_seed_<tag>.json (parallel processes)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.report_only:
        from agent.model import load_config
        days = int(load_config().eval.days)
        run(args.logdir, args.ckpt, SEEDS, days, args.out, [c for c in args.only.split(",") if c], args.tag)
    report(args.out, SEEDS)


if __name__ == "__main__":
    main()
