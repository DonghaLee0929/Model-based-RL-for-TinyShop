"""Baseline policies that act through TinyShopEnv: policy(env, obs) -> action.

ATCS and weighted-sum use the HW2 features. They score the head (earliest
due) job of each sub-queue on every idle machine of the deciding station.
ATCS compares log scores (same ranking as HW2, no underflow). EDD and FIFO
choose among the same (idle machine, sub-queue head) pairs, the actions the
learned policy has; ties go to the first pair in machine order.

ATCS and weighted-sum come in two tunings (TUNED): "policy", picked on the validation
scenarios like the learned policy, and "omniscient", picked on the test scenarios themselves.
"""
import numpy as np

from tinyshop.shop import N_MACHINE, init_config

W_DEFAULT = init_config()["w"]
W_BEST = W_DEFAULT.copy()
W_BEST[1] = -0.16      # HW2's value (atcs_best / ws_best: the HW2 reproduction and results/compare_policies)

# Tuned ATCS (k1, k2) and weighted-sum w[1] (the other weights as W_DEFAULT): grid points of
# scripts/rule_baselines.py, which checks that these are its picks. The decision rule is the same
# in both; only the scenarios the parameters were picked on differ.
TUNED = {
    "policy": {"atcs": (30.0, 1.5), "ws": -0.18},      # picked on validation scenarios 8001-8005,
                                                       # as the learned policy's checkpoint was
    "omniscient": {"atcs": (20.0, 1.6), "ws": -0.18},  # picked on test scenarios 9001-9020 (hindsight)
}


def _weights(w1):
    w = W_DEFAULT.copy()
    w[1] = w1
    return w


def _candidates(env):
    """Features of every (idle machine, sub-queue head) pair of the deciding station."""
    station = env.shop.stations[env.cur]
    now = env.now
    actions, feats = [], []
    for machine in station.idle_machines:
        for slot, q in station.job_Q.items():
            if q.qsize() == 0:
                continue
            job = q.heap[0]
            setup = machine.setup_time(job)
            feats.append((np.log(job.get_pt()), setup / station.mean_st,
                          max(job.slack_time(now) - setup, -1000) / station.mean_pt,
                          q.qsize()))
            actions.append(slot * N_MACHINE + machine.mid)
    return actions, np.asarray(feats, dtype=float)


def _head_jobs(env):
    """(action, job) of every (idle machine, sub-queue head) pair, in _candidates' order."""
    station = env.shop.stations[env.cur]
    return [(slot * N_MACHINE + machine.mid, q.heap[0])
            for machine in station.idle_machines
            for slot, q in station.job_Q.items() if q.qsize() > 0]


class EDD:
    """Earliest due date. A sub-queue keeps its jobs in due-date order, so its head is its
    earliest-due job and the rule needs only the heads."""
    def __call__(self, env, obs=None):
        return min(_head_jobs(env), key=lambda p: p[1].due)[0]


class FIFO:
    """First come, first served among the sub-queue heads: the head that reached the station
    first (a job behind a head cannot be chosen by any policy here)."""
    def __call__(self, env, obs=None):
        return min(_head_jobs(env), key=lambda p: p[1].queue_order)[0]


class ATCS:
    def __init__(self, k1=30.0, k2=1.5):
        self.k1, self.k2 = k1, k2

    def __call__(self, env, obs=None):
        actions, f = _candidates(env)
        score = -np.clip(f[:, 2], 0, None) / self.k1 - f[:, 1] / self.k2 - f[:, 0]
        return actions[int(np.argmax(score))]


class WeightedSum:
    def __init__(self, w=W_DEFAULT):
        self.w = np.asarray(w, dtype=float)

    def __call__(self, env, obs=None):
        actions, f = _candidates(env)
        return actions[int(np.argmax((self.w * f).sum(axis=1)))]


class Random:
    """Uniform over the allowed actions."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        return int(self.rng.choice(np.flatnonzero(obs["mask"])))


class Noisy:
    """Follow a base rule, but act randomly with probability eps."""
    def __init__(self, base, seed=0, eps=0.2):
        self.base = base
        self.random = Random(seed)
        self.rng = np.random.default_rng(seed + 12345)
        self.eps = eps

    def __call__(self, env, obs):
        if self.rng.random() < self.eps:
            return self.random(env, obs)
        return self.base(env, obs)


def make_policy(name, seed=0):
    """Named rule policies: the tuned rules ("atcs_policy", "atcs_omniscient", "ws_policy",
    "ws_omniscient", see TUNED), the HW2 rules, EDD and FIFO, and random and noisy ones that give
    the model checks and figures other trajectories than the rules' own. "atcs:K1,K2" and
    "ws:W1" (weight 1 of the HW2 default weights replaced) name the tuning grid's points."""
    if name.startswith("atcs:"):
        k1, k2 = (float(v) for v in name[5:].split(","))
        return ATCS(k1, k2)
    if name.startswith("ws:"):
        return WeightedSum(_weights(float(name[3:])))
    family, _, how = name.partition("_")
    if family in ("atcs", "ws") and how in TUNED:
        p = TUNED[how][family]
        return ATCS(*p) if family == "atcs" else WeightedSum(_weights(p))
    table = {
        "edd": lambda: EDD(),
        "fifo": lambda: FIFO(),
        "atcs_best": lambda: ATCS(30.0, 1.5),
        "atcs_default": lambda: ATCS(1.0, 0.1),
        "ws_default": lambda: WeightedSum(W_DEFAULT),
        "ws_best": lambda: WeightedSum(W_BEST),
        "random": lambda: Random(seed),
        "atcs_noisy": lambda: Noisy(ATCS(30.0, 1.5), seed, 0.2),
        "ws_noisy": lambda: Noisy(WeightedSum(W_BEST), seed, 0.2),
        "atcs_noisy_hi": lambda: Noisy(ATCS(30.0, 1.5), seed, 0.5),
    }
    return table[name]()
