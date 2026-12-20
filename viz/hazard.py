"""What the world model learned about breakdowns and repairs.

The world model's event head gives, at every decision, the probability that each machine's
"in repair" flag changes before the next decision (agent/model.py: a breakdown of a machine
that is not in repair, the end of a repair otherwise). Imagination draws its breakdowns from
it. Here it is compared with what the simulator did, on the policy's own PyDES runs:

  breakdown   machines of the two stations that break (Station 1 and 3, HW2 Table 1), at
              decisions where the machine is not in repair; x = its age, the processing hours
              since its last repair as observed (state feature 20)
  repair end  the same machines while in repair; x = the repair time elapsed (feature 21)

For each x bin: the share of decisions after which the flag changed in PyDES (with a 95%
Wilson interval) and the mean probability of the event head. Dashed: the lower end of the
simulator's uptime and repair-time distributions (tinyshop.shop.init_config), below which the
event cannot happen. The model never reads that configuration; it saw only real decisions.
Right column: ROC curves of the same probabilities over all decisions of a panel row, one
line per station, with the area under them (0.5 = chance). They were F6 (g), (h) before.

Runs: the most probable action (as evaluate_policies) on the 20 unseen seeds of E2
(scripts/compare_policies.py), eval.days days each, all in one policy batch. Bins: Sturges' rule
on the decisions of each panel.

  python -m viz.hazard --logdir results/r7_main --ckpt best.pt
  python -m viz.hazard --logdir results/r7_main --replot
Writes <logdir>/figs/f5_hazard.{pdf,png} and hazard.{json,npz}.
"""
import argparse
import importlib.util
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BREAKABLE = (0, 2)          # stations with breakdowns, as in init_config()["uptime"]


def e2_seeds():
    spec = importlib.util.spec_from_file_location("e2", os.path.join(ROOT, "scripts", "compare_policies.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.SEEDS)


def record(agent, days, seeds):
    """Per decision and run: the machines' blocks (state, age, repair elapsed), the event head's
    probabilities for the coming interval and the flags that changed in it. Arrays (n, T, 8)."""
    import torch
    from torch.amp import autocast
    from dreamer import COMPUTE_DTYPE
    from tinyshop.env import TinyShopEnv, DOWN_INDEX
    from viz.decode import machine_block
    envs = [TinyShopEnv(episode_days=days) for _ in seeds]
    obs = [env.reset(seed) for env, seed in zip(envs, seeds)]
    n = len(envs)
    latent = agent.get_initial_state(n)
    active = np.ones(n, bool)
    rec = {"state": [], "age": [], "elapsed": [], "prob": [], "down": [], "active": []}
    dev = agent.device
    first = True
    with torch.no_grad(), torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(int(seeds[0]))
        while active.any():
            x = np.stack([o["state"] for o in obs])
            o = {"state": torch.from_numpy(x).to(dev),
                 "mask": torch.from_numpy(np.stack([o["mask"] for o in obs])).to(dev),
                 "is_first": torch.full((n,), first, dtype=torch.bool, device=dev)}
            action, latent = agent.act(o, latent, eval=True)
            with autocast(device_type=dev.type, dtype=COMPUTE_DTYPE, enabled=agent.amp):
                feat = agent.rssm.get_feat(latent["stoch"], latent["deter"])
                prob = agent.event_head(torch.cat([feat, action.to(feat.dtype)], -1)).mean
            blk = machine_block(x)
            rec["state"].append(blk[..., 0:4].argmax(-1).astype(np.int8))
            rec["age"].append(blk[..., 20].astype(np.float32))
            rec["elapsed"].append(blk[..., 21].astype(np.float32))
            rec["prob"].append(prob.float().cpu().numpy())
            rec["down"].append(x[:, DOWN_INDEX].astype(np.int8))
            rec["active"].append(active.copy())
            acts = action.argmax(-1).cpu().numpy()
            for i, env in enumerate(envs):
                if active[i]:
                    nxt, _, _ = env.step(int(acts[i]))
                    if env.done:
                        active[i] = False
                    else:
                        obs[i] = nxt
            first = False
    out = {k: np.stack(v, 1) for k, v in rec.items()}       # (n, T, ...)
    # the flag after each decision: the next recorded observation of a run that went on
    nxt_active = np.concatenate([out["active"][:, 1:], np.zeros((n, 1), bool)], 1)
    out["changed"] = np.zeros_like(out["down"])
    out["changed"][:, :-1] = (out["down"][:, 1:] != out["down"][:, :-1])
    out["valid"] = out["active"] & nxt_active               # decisions whose next state was observed
    return out


def wilson(k, n, z=1.959964):
    p = k / np.maximum(n, 1)
    den = 1 + z ** 2 / np.maximum(n, 1)
    mid = (p + z ** 2 / (2 * np.maximum(n, 1))) / den
    half = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z ** 2 / (4 * np.maximum(n, 1) ** 2)) / den
    return mid - half, mid + half


def auc(score, label):
    """Area under the ROC curve by ranks (ties averaged)."""
    from scipy.stats import rankdata
    label = label.astype(bool)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return None
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def panels(rec):
    """The four panels: x, model probability, event (0/1) of the selected decisions."""
    from viz.decode import REPAIR
    out = {}
    for s in BREAKABLE:
        ks = [2 * s, 2 * s + 1]
        st = rec["state"][..., ks]
        ok = rec["valid"][..., None] & np.ones_like(st, bool)
        up = ok & (st != REPAIR)
        rp = ok & (st == REPAIR)
        for kind, sel, x in (("breakdown", up, rec["age"][..., ks]), ("repair_end", rp, rec["elapsed"][..., ks])):
            out[(kind, s)] = {"x": x[sel], "p": rec["prob"][..., ks][sel], "y": rec["changed"][..., ks][sel]}
    return out


def summarize(pan):
    from tinyshop.shop import init_config
    cfg = init_config()
    res = {}
    for (kind, s), d in pan.items():
        edges = np.histogram_bin_edges(d["x"], bins="sturges")
        idx = np.clip(np.digitize(d["x"], edges[1:-1]), 0, len(edges) - 2)
        n = np.bincount(idx, minlength=len(edges) - 1)
        k = np.bincount(idx, weights=d["y"], minlength=len(edges) - 1)
        pm = np.bincount(idx, weights=d["p"], minlength=len(edges) - 1) / np.maximum(n, 1)
        lo, hi = wilson(k, n)
        law = cfg["uptime" if kind == "breakdown" else "repair"][s]
        res[f"{kind}_S{s + 1}"] = {
            "edges": edges.tolist(), "n": n.tolist(), "events": k.tolist(),
            "rate": (k / np.maximum(n, 1)).tolist(), "rate_lo": lo.tolist(), "rate_hi": hi.tolist(),
            "model": pm.tolist(), "law_h": [law[0] / 60, law[1] / 60],
            "decisions": int(len(d["x"])), "events_total": int(d["y"].sum()),
            "model_expected_total": float(d["p"].sum()), "auc": auc(d["p"], d["y"]),
            "model_mean_below_law": float(d["p"][d["x"] < law[0] / 60].mean()) if (d["x"] < law[0] / 60).any() else None,
            "events_below_law": int(d["y"][d["x"] < law[0] / 60].sum()),
        }
    return res


def roc(p, y):
    """False and true positive rates over all thresholds, and the area under the curve."""
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order].astype(np.float64)
    tp, fp = np.cumsum(y), np.cumsum(1.0 - y)
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]             # one point per threshold
    tpr = np.r_[0.0, tp[last] / tp[-1]]
    fpr = np.r_[0.0, fp[last] / fp[-1]]
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def roc_curves(get):
    """get(kind, s) -> (p, y). Per panel key: fpr and tpr thinned to about 400 points, and the AUC."""
    out = {}
    for s in BREAKABLE:
        for kind in ("breakdown", "repair_end"):
            fpr, tpr, a = roc(*get(kind, s))
            keep = np.unique(np.r_[np.linspace(0, len(fpr) - 1, 400).astype(int), len(fpr) - 1])
            out[f"{kind}_S{s + 1}"] = {"fpr": fpr[keep], "tpr": tpr[keep], "auc": a}
    return out


ROC_LS = {0: "-", 2: (0, (5, 2))}            # line style per station in the ROC panels
CHANCE_LS = (0, (1, 2))


def plot(res, rocs, base):
    from viz import style
    plt = style.setup()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 6.4), gridspec_kw={"width_ratios": [1.3, 1.3, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.09, hspace=0.42, wspace=0.22)
    titles = {"breakdown": "breakdown", "repair_end": "repair end"}
    xlabels = {"breakdown": "Machine age (h)", "repair_end": "Repair time elapsed (h)"}
    for row, kind in enumerate(("breakdown", "repair_end")):
        ax = axes[row, 2]
        ax.plot([0, 1], [0, 1], color=style.BASELINE, lw=1.3, ls=CHANCE_LS)
        for s in BREAKABLE:
            r = rocs[f"{kind}_S{s + 1}"]
            ax.plot(r["fpr"], r["tpr"], color=style.DREAM, lw=2.0, ls=ROC_LS[s],
                    label=f"Station {s + 1}, AUC {r['auc']:.2f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"({'cf'[row]}) {titles[kind].capitalize()}, ROC")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", handlelength=2.2)
    for col, s in enumerate(BREAKABLE):
        for row, kind in enumerate(("breakdown", "repair_end")):
            ax = axes[row, col]
            r = res[f"{kind}_S{s + 1}"]
            e = np.array(r["edges"])
            mid = (e[:-1] + e[1:]) / 2
            n = np.array(r["n"])
            m = n > 0
            ax.axvspan(e[0], r["law_h"][0], color=style.GRID, alpha=0.6, lw=0, zorder=0)
            ax.axvline(r["law_h"][0], color=style.INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.errorbar(mid[m], np.array(r["rate"])[m],
                        yerr=[np.clip(np.array(r["rate"])[m] - np.array(r["rate_lo"])[m], 0, None),
                              np.clip(np.array(r["rate_hi"])[m] - np.array(r["rate"])[m], 0, None)],
                        ls="", marker="o", ms=4.5, color=style.REAL, elinewidth=1.0, capsize=0, zorder=3)
            ax.plot(mid[m], np.array(r["model"])[m], color=style.DREAM, lw=2.0, zorder=4)
            ax.set_title(f"({'abcdef'[row * 3 + col]}) Station {s + 1} {titles[kind]}")
            ax.set_xlabel(xlabels[kind])
            ax.set_xlim(e[0], e[-1])
            ax.set_ylim(bottom=0)
            if col == 0:
                ax.set_ylabel("Probability per decision")
    keys = [Line2D([], [], ls="", marker="o", ms=4.5, color=style.REAL),
            Line2D([], [], color=style.DREAM, lw=2.0),
            Line2D([], [], color=style.INK2, lw=1.0, ls=(0, (4, 3))),
            Line2D([], [], color=style.BASELINE, lw=1.3, ls=CHANCE_LS)]
    fig.legend(keys, ["Simulator", "World model", "Shortest uptime or repair time", "Chance"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.985))
    return style.save(fig, base)


POSTER_DATA = os.path.join(ROOT, "results", "r7_cont", "figs", "hazard.json")


def poster(w, h):
    """F5 on the poster (viz/poster.py, slide 14), drawn at w x h in: Station 1's breakdown and
    repair-end probability before the next decision against the processing hours since the last
    repair and the hours in repair, simulator against world model, from hazard.json. Station 3 and
    the ROC panels are left out; the slide's card says what the probability is. Margins are in
    inches, so the panels follow h; the labels fit a panel about 2 in wide (half of a 5.25 in figure)."""
    from matplotlib.ticker import MaxNLocator
    from matplotlib.transforms import blended_transform_factory
    from viz import style
    plt = style.poster()
    with open(POSTER_DATA, encoding="utf-8") as f:
        res = json.load(f)["panels"]
    fig = plt.figure(figsize=(w, h))
    left, right, gap, top, bottom = 0.5, 0.06, 0.62, 0.3, 0.47           # inches; gap: (b) has its y label
    aw, ah = (w - left - right - gap) / 2, h - top - bottom
    kinds = (("breakdown", "breakdown", "Processing hours since repair", "Shortest\nuptime"),
             ("repair_end", "repair end", "Hours in repair", "Shortest\nrepair"))
    axes = []
    for i, (kind, name, xlabel, law_label) in enumerate(kinds):
        ax = fig.add_axes([(left + i * (aw + gap)) / w, bottom / h, aw / w, ah / h])
        r = res[f"{kind}_S1"]
        e = np.array(r["edges"])
        mid = (e[:-1] + e[1:]) / 2
        m = np.array(r["n"]) > 0
        rate, lo, hi = (100 * np.array(r[k])[m] for k in ("rate", "rate_lo", "rate_hi"))
        ax.axvspan(e[0], r["law_h"][0], color=style.GRID, alpha=0.6, lw=0, zorder=0)
        ax.axvline(r["law_h"][0], color=style.INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate(law_label, (r["law_h"][0], 1), xycoords=blended_transform_factory(ax.transData, ax.transAxes),
                    xytext=(-4, -3), textcoords="offset points", ha="right", va="top", color=style.INK2)
        ax.errorbar(mid[m], rate, yerr=[np.clip(rate - lo, 0, None), np.clip(hi - rate, 0, None)], ls="",
                    marker="o", ms=4.0, color=style.REAL, elinewidth=1.0, capsize=0, zorder=3, label="Simulator")
        ax.plot(mid[m], 100 * np.array(r["model"])[m], color=style.DREAM, lw=1.8, zorder=4, label="World model")
        ax.set_title(f"({'ab'[i]}) Station 1 {name}")
        ax.set_xlabel(xlabel)
        ax.set_xlim(e[0], e[-1])
        ax.set_ylim(0, hi.max() * 1.04)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.set_ylabel("Probability (%)")
        axes.append(ax)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.36, 1.0), handlelength=1.4,
                   handletextpad=0.5, borderaxespad=0.2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="folder (default: <logdir>/figs)")
    ap.add_argument("--replot", action="store_true", help="redraw from hazard.json")
    args = ap.parse_args()
    out = args.out or os.path.join(args.logdir, "figs")
    if args.replot:
        with open(os.path.join(out, "hazard.json"), encoding="utf-8") as f:
            res = json.load(f)
        z = np.load(os.path.join(out, "hazard.npz"))
        rocs = roc_curves(lambda kind, s: (z[f"{kind}_S{s + 1}_p"], z[f"{kind}_S{s + 1}_y"]))
        for k, r in rocs.items():                              # the ranks AUC of hazard.json, by another route
            assert abs(r["auc"] - res["panels"][k]["auc"]) < 1e-6, k
        print("saved", *plot(res["panels"], rocs, os.path.join(out, "f5_hazard")))
        return
    from viz.checkpoint import load_agent
    cfg, agent, _ = load_agent(args.logdir, args.ckpt, args.device)
    agent.eval()
    seeds = e2_seeds()
    days = int(cfg.eval.days)
    print(f"policy on {len(seeds)} seeds x {days} days", flush=True)
    rec = record(agent, days, seeds)
    pan = panels(rec)
    res = {"checkpoint": os.path.join(args.logdir, args.ckpt), "seeds": seeds, "days": days,
           "decisions": int(rec["active"].sum()), "panels": summarize(pan)}
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "hazard.npz"), **{f"{k}_S{s + 1}_{f}": v for (k, s), d in pan.items()
                                                            for f, v in d.items()})
    with open(os.path.join(out, "hazard.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for name, r in res["panels"].items():
        print(f"{name}: {r['events_total']} events in {r['decisions']:,} decisions, model expects "
              f"{r['model_expected_total']:.1f}, AUC {r['auc']}, below law: model {r['model_mean_below_law']}, "
              f"events {r['events_below_law']}")
    rocs = roc_curves(lambda kind, s: (pan[(kind, s)]["p"], pan[(kind, s)]["y"]))
    print("saved", *plot(res["panels"], rocs, os.path.join(out, "f5_hazard")))


if __name__ == "__main__":
    main()
