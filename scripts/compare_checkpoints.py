"""More checkpoints on the test scenarios: evaluate further learned policies on them and compare them in
pairs with the policies already in results/compare_policies/per_seed.json.

Run from the project root:
  python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt
  python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt --report-only
  python -m scripts.compare_checkpoints --model r7_cont=results/r7_cont:best.pt --report-only --final r7_cont

The seeds, the evaluation (agent.evaluate.evaluate_policies, most probable action unless --sampled),
the metrics and the paired t intervals are those of scripts/compare_policies.py, which this script
imports and does not change. results/compare_policies/per_seed.json is only read; the new runs and the
comparison go to results/compare_checkpoints/ (per_seed.json, summary.json, summary.md)."""
import argparse
import os

from scripts import compare_policies as policies

OUT = os.path.join(policies.ROOT, "results", "compare_checkpoints")
FINAL = os.path.join(OUT, "final")    # the final model's tables and figure (--final with the default --out)


def report(new, base, keys, against, seeds, out):
    def col(key, m):
        return policies.column(new if key in new else base, key, m, seeds)

    def row(key):
        def ms(m, scale=1.0):
            v = scale * col(key, m)
            return f"{v.mean():.2f} ({v.std(ddof=1):.2f})"
        updates = (new if key in new else base)[key][str(seeds[0])].get("updates")
        name = f"{key} ({updates:,} updates)" if updates else key
        return (f"| {name} | {ms('tardy')} | {ms('tardy_all_hw2')} | {ms('late_share', 100.0)}% | "
                f"{ms('late_mean_h')} | {ms('setup_per_day')} |")

    def stats(v):
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}

    summary = {"seeds": seeds, "policies": {}, "paired": {}}
    for k in keys + against:
        summary["policies"][k] = {m: stats(col(k, m)) for m in policies.METRICS}
        summary["policies"][k]["updates"] = (new if k in new else base)[k][str(seeds[0])].get("updates")
    for a in keys:
        for b in against:
            summary["paired"][f"{a} - {b}"] = {m: policies.paired(col(a, m), col(b, m))
                                               for m in ("tardy", "tardy_all_hw2", "late_share", "late_mean_h")}
    policies._save(os.path.join(out, "summary.json"), summary)

    lines = [f"Seeds {seeds[0]}-{seeds[-1]} (n={len(seeds)}), the test condition of scripts/compare_policies.py. "
             "Mean over seeds (SD over seeds).", "",
             "| Policy | HW2 tardy (min/job) | tardy_all_hw2 | late share | late mean (h) | setups/day |",
             "|---|---|---|---|---|---|"]
    lines += [row(k) for k in keys + against]
    lines += ["", "Paired differences (first minus second), mean and 95% t interval over seeds; "
              "'lower on' counts seeds where the first is lower.", "",
              "| Pair | metric | mean diff | 95% CI | relative | lower on | p (paired t) |",
              "|---|---|---|---|---|---|---|"]
    for name, by in summary["paired"].items():
        for m, r in by.items():
            scale, unit = (100.0, " pp") if m == "late_share" else (1.0, "")
            lines.append(f"| {name} | {m} | {scale * r['mean']:+.2f}{unit} | "
                         f"[{scale * r['ci95'][0]:+.2f}, {scale * r['ci95'][1]:+.2f}] | "
                         f"{100 * r['rel_to_b']:+.1f}% | {r['lower_on']}/{r['n']} | {r['p_t']:.3g} |")
    shown = keys + against
    lines += ["", "Per seed, HW2 tardy (min/job):", "",
              "| seed | " + " | ".join(shown) + " |", "|---" * (len(shown) + 1) + "|"]
    for s in seeds:
        lines.append(f"| {s} | " + " | ".join(f"{col(k, 'tardy')[seeds.index(s)]:.1f}" for k in shown) + " |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", action="append", required=True, metavar="KEY=LOGDIR:CHECKPOINT",
                    help="a learned policy to evaluate; repeat for more")
    ap.add_argument("--sampled", action="store_true", help="sampled actions instead of the most probable")
    ap.add_argument("--against", nargs="+", default=["r7", "atcs_best", "r6"],
                    help="policies in results/compare_policies/per_seed.json to compare with")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--final", metavar="KEY", default=None,
                    help="also write the tables and figure of scripts/compare_policies.py with the policy KEY "
                         "as the model-based RL method (in place of r7 and r7_sampled) to <out>/final")
    args = ap.parse_args()

    models = {}
    for spec in args.model:
        key, _, rest = spec.partition("=")
        logdir, _, ckpt = rest.partition(":")
        if not (key and logdir and ckpt):
            ap.error(f"--model {spec}: expected KEY=LOGDIR:CHECKPOINT")
        if not os.path.exists(os.path.join(policies.ROOT, logdir, ckpt)):
            ap.error(f"--model {spec}: {os.path.join(logdir, ckpt)} does not exist")
        models[key] = (logdir, ckpt, args.sampled)
    base = policies._load(os.path.join(policies.OUT, "per_seed.json"))
    missing = [k for k in args.against if policies._missing(base, k, policies.SEEDS)]
    if missing:
        ap.error(f"not in results/compare_policies/per_seed.json for every seed: {missing}")
    clash = [k for k in models if k in base]
    if clash:
        ap.error(f"keys already used in results/compare_policies/per_seed.json: {clash}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "per_seed.json")
    data = policies._load(path)
    if not args.report_only:
        from agent.model import load_config
        days = int(load_config().eval.days)
        policies.MODELS, policies.ORDER = models, list(models)  # run_models evaluates the keys of ORDER found in MODELS
        policies.run_models(data, path, policies.SEEDS, days)
    keys = [k for k in models if not policies._missing(data, k, policies.SEEDS)]
    report(data, base, keys, args.against, policies.SEEDS, args.out)
    if args.final:
        if args.final not in keys:
            ap.error(f"--final {args.final}: not evaluated on every test seed")
        merged = {k: v for k, v in base.items() if k not in ("r7", "r7_sampled")}
        merged["r7"] = data[args.final]
        final = os.path.join(args.out, "final")
        os.makedirs(final, exist_ok=True)
        policies._save(os.path.join(final, "per_seed.json"), merged)   # read by scripts/behaviour_vs_atcs.py --out
        summary = policies.report(merged, policies.SEEDS, final)
        print("saved", *policies.figure(merged, summary, policies.SEEDS, final))


if __name__ == "__main__":
    main()
