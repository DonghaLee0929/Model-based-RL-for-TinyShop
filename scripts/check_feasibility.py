"""Check viz/feasibility.py: silent on real PyDES runs, and every violation type is
caught, under its own name, when that constraint is broken on purpose in a real run
(each way a type can be broken: e.g. setup_time covers a setup too long, too short
and skipped).

  python scripts/check_feasibility.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tinyshop import rules
from tinyshop.env import TinyShopEnv, run_episode, MACHINE_FEATS
from viz.decode import (deciding_station, machine_states, assigned_machine, IDLE, WORK, SETUP, REPAIR,
                        _Q_END)
from tinyshop.env import SLOT_FEATS, N_SLOT, N_MACHINE
from viz.feasibility import (check, counts, type_counts, TYPES, SETUP_MIN, REPAIR_MIN, UPTIME_MIN,
                             PT_MIN, TOL, exceeds, short_of)


def check_tolerance():
    """Less than one minute off is allowed for every bound: for a whole-minute PT that is
    rounding the duration down and up, the more lenient counting."""
    assert TOL == 1.0 and all(float(p).is_integer() for p in PT_MIN.ravel())   # PT: whole minutes
    assert not exceeds(50.9, 50.0) and exceeds(51.0, 50.0)                 # floor(50.9) = 50 fits
    assert not short_of(49.1, 50.0) and short_of(49.0, 50.0)               # ceil(49.1) = 50 fits
    for bound in (SETUP_MIN[3], REPAIR_MIN[0][0], REPAIR_MIN[2][1], UPTIME_MIN[0][1]):
        assert not exceeds(bound + 0.99, bound) and exceeds(bound + 1.0, bound)
        assert not short_of(bound - 0.99, bound) and short_of(bound - 1.0, bound)
    print("tolerance OK")


def _run(policy, seed, days):
    env = TinyShopEnv(episode_days=days)
    ep = run_episode(env, rules.make_policy(policy, seed), seed)
    t = np.concatenate([[0.0], np.cumsum(ep["dt"][1:])])
    return t, ep["state"], ep["action"], deciding_station(ep["state"])


def _set(S, j, k, s):
    base = _Q_END + k * MACHINE_FEATS
    S[j, base:base + 4] = 0.0
    S[j, base + s] = 1.0


if __name__ == "__main__":
    check_tolerance()
    ok = True
    for policy, seed, days in [("atcs_best", 42, 30), ("atcs_noisy_hi", 7, 15),
                               ("random", 123, 15), ("ws_default", 5, 15)]:
        t, S, A, st = _run(policy, seed, days)
        c = counts(check(t, S, A, st, S))
        ok &= not any(c.values())
        print(f"real {policy:14s} seed {seed:3d}, {days} days, {len(t)} decisions: {c}")

    t, S0, A, st = _run("atcs_best", 42, 12)
    ms = machine_states(S0)
    T = len(t)
    got = np.array([assigned_machine(A[j - 1], st[j - 1]) if j else -1 for j in range(T)])
    free = lambda j, k: got[j] != k                     # machine k gets no job at decision j-1
    cases = []                                          # (name, type, S, j0)

    S = S0.copy(); j = int(np.flatnonzero(ms[:, 0] == WORK)[500]); _set(S, j, 0, SETUP)
    cases.append(("setup at station 1", "setup_occurrence", S, 1))

    S = S0.copy(); j = int(np.flatnonzero(ms[:, 2] == WORK)[500]); _set(S, j, 2, REPAIR)
    cases.append(("breakdown at station 2", "breakdown_occurrence", S, 1))

    S = S0.copy(); j = [j for j in range(1, T - 1) if ms[j - 1, 0] == IDLE and ms[j, 0] == IDLE
                        and free(j, 0)][50]
    _set(S, j, 0, REPAIR)
    cases.append(("breakdown of an idle machine", "breakdown_occurrence", S, 1))

    S = S0.copy(); j = [j for j in range(1, T - 1) if ms[j - 1, 2] == WORK and ms[j, 2] == WORK
                        and free(j, 2)][300]
    _set(S, j, 2, SETUP)
    cases.append(("setup in the middle of an operation", "setup_occurrence", S, 1))

    S = S0.copy(); j = [j for j in range(1, T - 1) if ms[j - 1, 2] == IDLE and ms[j, 2] == IDLE
                        and free(j, 2)][50]
    _set(S, j, 2, WORK)
    cases.append(("idle machine processes, no dispatch", "no_dispatch", S, 1))

    assigned = [j for j in range(1, T - 1) if got[j] >= 0]
    S = S0.copy(); j = assigned[400]; _set(S, j - 1, got[j], WORK)
    cases.append(("dispatched to a busy machine", "dispatch_busy_machine", S, 1))

    S = S0.copy(); j = assigned[400]; sid = int(st[j - 1]); slot = int(A[j - 1]) // N_MACHINE
    S[j - 1, (sid * N_SLOT + slot) * SLOT_FEATS] = 0.0
    cases.append(("dispatched from an empty queue", "dispatch_empty_queue", S, 1))

    S = S0.copy(); i = [i for i in range(2, T) if ms[i - 1, 4] == WORK and ms[i, 4] == IDLE][30]
    for d in range(40):
        _set(S, i + d, 4, WORK)
    cases.append(("processing longer than PT", "processing_time", S, 1))

    S = S0.copy()                                       # a station-4 setup that never ends
    j = [j for j in assigned if got[j] in (6, 7) and ms[j, got[j]] == SETUP][20]; k = got[j]
    d = j + 1
    while t[d] - t[j - 1] <= SETUP_MIN[3] + 5:
        _set(S, d, k, SETUP); d += 1
    _set(S, d, k, SETUP)
    cases.append(("setup too long", "setup_time", S, 1))

    S = S0.copy(); i = [i for i in range(1, T - 1) if ms[i, 5] == REPAIR and ms[i + 1, 5] == REPAIR
                        and t[i + 1] - t[i] > 2][0]
    S[i, _Q_END + 5 * MACHINE_FEATS + 21] = (REPAIR_MIN[2][1] - 1) / 60.0   # repair already 7 h less 1 min
    cases.append(("repair too long", "repair_time", S, i + 1))

    S = S0.copy()
    for j in assigned[600:]:
        k = got[j]
        if ms[j, k] == WORK and ms[j + 1, k] == WORK and t[j + 1] - t[j - 1] < 5:
            break
    _set(S, j + 1, k, IDLE)
    cases.append(("operation done before PT", "processing_time", S, 1))

    S = S0.copy()                                       # a station-4 setup cut short
    j = [j for j in assigned if got[j] in (6, 7) and ms[j, got[j]] == SETUP
         and ms[j + 1, got[j]] == SETUP and t[j + 1] - t[j - 1] < SETUP_MIN[3] - 5][0]
    _set(S, j + 1, got[j], WORK)
    cases.append(("setup too short", "setup_time", S, 1))

    S = S0.copy(); i = [i for i in range(1, T) if ms[i - 1, 5] != REPAIR and ms[i, 5] == REPAIR][0]
    e = i
    while ms[e, 5] == REPAIR:
        e += 1
    for d in range(i + 3, e):
        _set(S, d, 5, IDLE)
    cases.append(("repair too short", "repair_time", S, 1))

    S = S0.copy()                                       # station 1 breaks down on its first days
    j = [j for j in range(1, T - 1) if ms[j - 1, 0] == WORK and ms[j, 0] == WORK and free(j, 0)
         and S0[j - 1, _Q_END + 20] * 60 < UPTIME_MIN[0][0] - 600][100]
    _set(S, j, 0, REPAIR)
    cases.append(("breakdown before the minimum uptime", "breakdown_occurrence", S, 1))

    S = S0.copy()                                       # machine 1 near its maximum uptime keeps working
    j = [j for j in range(2, T - 1) if ms[j - 1, 0] == WORK and ms[j, 0] == WORK and free(j, 0)
         and t[j] - t[j - 1] > 2][200]
    S[j - 1, _Q_END + 20] = (UPTIME_MIN[0][1] - 1) / 60.0
    cases.append(("no breakdown by the maximum uptime", "breakdown_occurrence", S, 1))

    S = S0.copy()                                       # a station-4 setup skipped
    j = [j for j in assigned if got[j] in (6, 7) and ms[j, got[j]] == SETUP][40]; k = got[j]
    _set(S, j, k, WORK)
    base = _Q_END + k * MACHINE_FEATS
    S[j, base + 11:base + 19] = S[j - 1, base + 11:base + 19]
    cases.append(("setup skipped", "setup_time", S, 1))

    assert {c[1] for c in cases} == set(TYPES), "every type needs an injected case"
    for name, typ, S, j0 in cases:
        found = {k: v for k, v in type_counts(check(t, S, A, st, S0, j0=j0)).items() if v}
        caught = found.get(typ, 0) > 0
        ok &= caught
        print(f"injected {name:36s} -> {typ:22s} {'caught' if caught else 'MISSED'}  {found}")
    print("feasibility check OK" if ok else "feasibility check FAILED")
    sys.exit(0 if ok else 1)
