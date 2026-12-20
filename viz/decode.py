"""Read the 311-value observation (tinyshop/env.py observe()) back into shop terms.

Works on real observations and on the world model's decoded predictions alike,
so both sides of a comparison go through the same code. Arrays may have any
leading shape; the last axis is the observation.

Layout: 4 stations x 8 queue slots x 4 values (128), then 8 machines x 22 values
(176), then elapsed time since the last arrival, WIP, overdue WIP (3), then the
deciding station one-hot (4).
"""
import numpy as np

from tinyshop.env import (SLOT_FEATS, MACHINE_FEATS, STATE_DIM, N_STATION, N_SLOT,
                          N_MACHINE, N_TYPE)

IDLE, WORK, SETUP, REPAIR = 0, 1, 2, 3        # order of env._STATE_INDEX
N_MACHINES = N_STATION * N_MACHINE
_Q_END = N_STATION * N_SLOT * SLOT_FEATS
_M_END = _Q_END + N_MACHINES * MACHINE_FEATS


def _check(states):
    s = np.asarray(states, dtype=np.float32)
    assert s.shape[-1] == STATE_DIM, s.shape
    return s


def machine_block(states):
    """(..., 311) -> (..., 8, 22). Machine k is station k // 2, machine k % 2."""
    s = _check(states)
    return s[..., _Q_END:_M_END].reshape(*s.shape[:-1], N_MACHINES, MACHINE_FEATS)


def machine_states(states):
    """(..., 8) ints: IDLE, WORK, SETUP or REPAIR (argmax of the state one-hot)."""
    return machine_block(states)[..., 0:4].argmax(-1)


def machine_job_types(states):
    """(..., 8) job type 0-3 of the job on each machine, -1 when it holds none."""
    blk = machine_block(states)
    return np.where(blk[..., 8] > 0.5, blk[..., 4:4 + N_TYPE].argmax(-1), -1)


def queue_counts(states):
    """(..., 4, 8) waiting jobs per station and slot (slot = round * 4 + type)."""
    s = _check(states)
    return s[..., :_Q_END].reshape(*s.shape[:-1], N_STATION, N_SLOT, SLOT_FEATS)[..., 0]


def shop_counts(states):
    """(wip, overdue_wip) arrays of shape (...)."""
    s = _check(states)
    return s[..., _M_END + 1], s[..., _M_END + 2]


def deciding_station(states):
    """(...) index of the station asked for a decision, -1 when none."""
    s = _check(states)
    one = s[..., _M_END + 3:_M_END + 3 + N_STATION]
    return np.where(one.max(-1) > 0.5, one.argmax(-1), -1)


def remaining_busy(states):
    """(..., 8) minutes until the current setup or processing ends (0 when not busy)."""
    return np.clip(machine_block(states)[..., 10], 0.0, None) * 60.0


def assigned_machine(action, station):
    """Machine 0-7 that an action gives a job to (action = slot * 2 + machine), -1 for the closing
    row's NO_ACTION."""
    if station < 0 or action >= N_SLOT * N_MACHINE:
        return -1
    return int(station) * N_MACHINE + int(action) % N_MACHINE


def machine_setups(states):
    """(..., 8) current setup index of each machine (changes when a setup finishes)."""
    return machine_block(states)[..., 11:19].argmax(-1)


def machine_timeline(t, states, actions, stations, j0, j1):
    """Per machine, runs [start, end, state] over the intervals [t[j-1], t[j]), j0 <= j < j1.

    States are only seen at decisions, so each interval is rebuilt from the decisions at
    its two ends. Interval j starts right after decision j-1:
      * the machine that decision gave a job to starts a new run (a new bar per job). It
        sets up first when its state at j is setup, or when its setup index changed by j;
        a setup lasts the station's fixed setup time, then processing follows;
      * every other machine keeps its state at j-1. Processing ends at the known busy time
        (time left x[10]); a setup ends at its fixed length, if it started in the window.
        After that the machine takes its state at decision j.
    Other changes inside an interval (breakdown, end of a repair) show at its end.
    `actions` and `stations` are the decisions actually taken (the real ones for a dream).
    """
    from tinyshop.shop import init_config
    setup_min = init_config()["setup"]          # minutes per station (0 = no setups)
    ms, rem, su = machine_states(states), remaining_busy(states), machine_setups(states)
    runs = [[] for _ in range(N_MACHINES)]
    setup_end = [None] * N_MACHINES

    def add(k, a, b, s, new=False):
        if b <= a:
            return
        r = runs[k]
        if not new and r and r[-1][2] == s and abs(r[-1][1] - a) < 1e-6:
            r[-1][1] = b
        else:
            r.append([a, b, s])

    for j in range(j0, j1):
        a, b = float(t[j - 1]), float(t[j])
        if b <= a:
            continue
        got = assigned_machine(int(actions[j - 1]), int(stations[j - 1]))
        for k in range(N_MACHINES):
            s_prev, s_next = int(ms[j - 1, k]), int(ms[j, k])
            if k == got:
                if s_next == SETUP or (s_next == WORK and su[j, k] != su[j - 1, k]):
                    setup_end[k] = a + setup_min[k // N_MACHINE]
                    e1 = min(b, setup_end[k])
                    add(k, a, e1, SETUP, new=True)
                    add(k, e1, b, WORK)
                else:
                    add(k, a, b, s_next, new=True)
            elif s_prev == SETUP:
                e1 = b if setup_end[k] is None else min(b, max(a, setup_end[k]))
                e2 = min(b, max(e1, a + float(rem[j - 1, k])))   # x[10] covers setup + processing
                add(k, a, e1, SETUP)
                add(k, e1, e2, WORK)
                add(k, e2, b, s_next)
            elif s_prev == WORK:
                e = min(b, a + float(rem[j - 1, k]))
                add(k, a, e, WORK)
                add(k, e, b, s_next)
            else:
                add(k, a, b, s_prev)
    return runs


def machine_label(k):
    """Names as in the HW2 shop diagram: Station 1 holds Machine 1 and 2, and so on."""
    return f"M{k + 1}"
