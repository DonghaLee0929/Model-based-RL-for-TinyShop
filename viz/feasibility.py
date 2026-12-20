"""Could a dreamed schedule be carried out in the real shop?

The world model is learned; nothing forces its predictions to follow the shop's
constraints. check() tests the machine states seen at dispatch events against the
re-entrant shop of tinyshop/shop.py (Kim et al. 2023, Table 1). A violation belongs
to one of four constraint categories, named as in that paper:

  dispatching     : a job is dispatched to a machine only when the machine has finished
                    its current job (one job at a time) and the job is in the station's
                    waiting queue; a machine sets up or processes only a dispatched job
  processing_time : an operation keeps its machine busy for its processing time PT
                    (the remaining PT when the job returns after a breakdown)
  setup           : sequence-dependent setup happens only at stations 2 and 4, only at
                    the start of an operation, and takes 0.167 h when the job type
                    changes (station 2) or 0.667 h when the processing step changes
                    (station 4), otherwise none
  breakdown       : breakdowns happen only at stations 1 and 3 and only during processing,
                    when the processing time since the last repair (the observed machine
                    age plus the current operation) reaches the Uptime, U(105, 210) h at
                    station 1 or U(70, 210) h at station 3: not before the lower bound,
                    and always by 210 h; a repair takes U(3.5, 10.5) h (station 1) or
                    U(3.5, 7) h (station 3)

Each category has one or more types (TYPES). States are seen only at dispatch events,
so a duration counts as possible when some change time between two events fits.

Tolerance: every duration may differ from its bound by less than TOL = one minute. The
true processing times are whole minutes (Table 1; 99.8% of the waiting jobs' PT, the rest
is what is left after a breakdown) and so is most of the machine age (79%), while the
model predicts real-valued minutes (only 11% / 8% within 0.05 of a whole minute, r6_main,
2026-12-19). A whole-minute value is therefore checked after rounding the measured
duration both down and up, the more lenient counting: a 50-minute operation is possible
if it lasted more than 49 and less than 51 minutes. The other bounds get the same one
minute (setup 10.02 / 40.02 min, repair and Uptime bounds, the remaining processing
time after a breakdown): their true durations are not whole numbers in any unit
(repair and Uptime are drawn from continuous ranges), so no coarser unit applies. A
job's PT read from a queue slot is taken as its Table 1 value when rounding it down or
up gives that value (the dream's job data in closed loop is real-valued too).

The real dispatch events (actions, deciding stations) and the real jobs (remaining
processing time of the head of the chosen queue slot) are used for every timeline:
the dream receives the real actions open loop. On a real trajectory check() must
report nothing.
"""
import math

import numpy as np

from tinyshop.env import SLOT_FEATS, N_SLOT, N_MACHINE, N_TYPE
from tinyshop.shop import init_config
from viz.decode import (IDLE, WORK, SETUP, REPAIR, N_MACHINES, machine_states, machine_setups,
                        machine_block, remaining_busy, queue_counts, assigned_machine)

_CFG = init_config()
_ROUTE = np.asarray(_CFG["route"])
SETUP_MIN = _CFG["setup"]                    # per station, 0 = no setups
REPAIR_MIN = _CFG["repair"]                  # per station, (lo, hi) or None
UPTIME_MIN = _CFG["uptime"]                  # per station, (lo, hi) processing minutes, or None
PT_MIN = np.asarray(_CFG["proc_time"], dtype=np.float64)   # (job type, step), minutes
MAX_PT = float(np.max(PT_MIN))               # longest operation, minutes
CAN_SETUP = [s > 0 for s in SETUP_MIN]
CAN_BREAK = [r is not None for r in REPAIR_MIN]
TOL = 1.0      # minutes: the unit of Table 1's processing times, the grid of the true times


def exceeds(x, bound):
    """x > bound by a minute or more. For a whole-minute bound this is x rounded down still
    above it (rounding down and up, the more lenient counts)."""
    return x - bound >= TOL


def short_of(x, bound):
    """x < bound by a minute or more (x rounded up still below a whole-minute bound)."""
    return bound - x >= TOL

CATEGORIES = ("dispatching", "processing_time", "setup", "breakdown")

# type: (category, meaning)
TYPES = {
    "dispatch_busy_machine": ("dispatching", "dispatched to a machine that has not finished its current job"),
    "dispatch_empty_queue":  ("dispatching", "dispatched job is not in the waiting queue"),
    "no_dispatch":           ("dispatching", "machine sets up or processes with no dispatched job"),
    "processing_time":       ("processing_time", "operation shorter or longer than its processing time"),
    "setup_occurrence":      ("setup", "setup at station 1 or 3, or in the middle of an operation"),
    "setup_time":            ("setup", "setup time differs from the sequence-dependent setup time "
                                       "(too long, too short, skipped or not needed)"),
    "breakdown_occurrence":  ("breakdown", "breakdown at station 2 or 4, of a machine that is not processing, "
                                           "or outside the Uptime range (too early, or none by its maximum)"),
    "repair_time":           ("breakdown", "repair time outside its range"),
}


def required_setup(sid, slot):
    """Setup a job of this queue slot needs at station sid (None: station has no setups)."""
    rnd, typ = divmod(int(slot), N_TYPE)     # slot = round * 4 + type
    if sid == 1:
        return typ                           # station 2: job type
    if sid == 3:
        return int(np.flatnonzero(_ROUTE == sid)[rnd])   # station 4: processing step
    return None


def table_pt(sid, slot):
    """Processing time (Table 1, whole minutes) of the operation a job of this queue slot
    gets at station sid."""
    rnd, typ = divmod(int(slot), N_TYPE)
    return float(PT_MIN[typ, int(np.flatnonzero(_ROUTE == sid)[rnd])])


def check(t, states, actions, stations, real_states, j0=1, j1=None, report_from=None):
    """Constraint violations in the intervals [t[j-1], t[j]] between dispatch events,
    j0 <= j < j1.

    t, states    : the timeline to test (minutes, observations), real or dreamed
    actions, stations, real_states : the real dispatch events and observations (job data)
    report_from  : only report violations at events >= this (default j0); tracking
                   still starts at j0 so that operations begun earlier are followed.
    Returns a list of dicts: category, type (TYPES), machine, j, t0, t1 (t0 == t1 for
    an instant). One interval can break several constraints; each gives its own entry.
    """
    j1 = len(t) if j1 is None else j1
    report_from = j0 if report_from is None else report_from
    ms, su = machine_states(states), machine_setups(states)
    rem, q = remaining_busy(states), queue_counts(states)
    repair_elapsed = machine_block(states)[..., 21] * 60.0
    age = machine_block(states)[..., 20] * 60.0  # processing minutes since the last repair,
    out = []                                     # counted when an operation is completed

    def flag(typ, k, j, t0, t1):
        if j >= report_from:
            out.append({"category": TYPES[typ][0], "type": typ, "machine": k, "j": j,
                        "t0": float(t0), "t1": float(t1)})

    # what each machine is doing at event j0-1
    busy_start = [None] * N_MACHINES    # time the current operation took the machine
    busy_need = [0.0] * N_MACHINES      # minutes it keeps the machine busy (setup + PT)
    setup_need = [None] * N_MACHINES    # setup minutes of the current operation, None = unknown
    rep_start = [None] * N_MACHINES     # (earliest, latest) start of the current repair
    work_start = [None] * N_MACHINES    # (earliest, latest) start of processing, breakable machines
    for k in range(N_MACHINES):
        s = ms[j0 - 1, k]
        if s in (SETUP, WORK):                  # what is left of it: not a table value
            busy_start[k], busy_need[k] = t[j0 - 1], float(rem[j0 - 1, k])
            work_start[k] = (t[j0 - 1] - MAX_PT, t[j0 - 1])   # began at most one operation ago
        elif s == REPAIR:
            start = t[j0 - 1] - float(repair_elapsed[j0 - 1, k])
            rep_start[k] = (start, start)

    for j in range(j0, j1):
        a, b = float(t[j - 1]), float(t[j])
        got = assigned_machine(int(actions[j - 1]), int(stations[j - 1]))
        for k in range(N_MACHINES):
            sid = k // N_MACHINE
            s0, s1 = int(ms[j - 1, k]), int(ms[j, k])

            # where setups and breakdowns can happen at all
            if s1 == SETUP and not CAN_SETUP[sid]:
                flag("setup_occurrence", k, j, a, b)
            if s1 == REPAIR and not CAN_BREAK[sid]:
                flag("breakdown_occurrence", k, j, a, b)

            if k == got:                                                 # dispatched at j-1
                slot = int(actions[j - 1]) // N_MACHINE
                if s0 != IDLE:
                    flag("dispatch_busy_machine", k, j, a, a)
                if q[j - 1, sid, slot] < 0.5:
                    flag("dispatch_empty_queue", k, j, a, a)
                base = (sid * N_SLOT + slot) * SLOT_FEATS
                p = float(real_states[j - 1, base + 3]) * 60.0   # PT of the head job, or what is
                P = table_pt(sid, slot)                          # left of it after a breakdown
                if P in (math.floor(p), math.ceil(p)):           # the whole-minute Table 1 value
                    p = P
                need = required_setup(sid, slot)
                S = SETUP_MIN[sid] if (need is not None and su[j - 1, k] != need) else 0.0
                busy_start[k], busy_need[k], setup_need[k] = a, S + p, S
                work_start[k] = (a + S, a + S)
                rep_start[k] = None
                if S > 0 and s1 == WORK and su[j, k] == su[j - 1, k]:  # processes, never set up
                    flag("setup_time", k, j, a, b)
            else:                                                        # no dispatch: what may change
                if s0 == WORK and s1 == SETUP:
                    flag("setup_occurrence", k, j, a, b)
                if s0 in (IDLE, SETUP) and s1 == REPAIR:
                    flag("breakdown_occurrence", k, j, a, b)

            if busy_start[k] is None and s1 in (SETUP, WORK):
                flag("no_dispatch", k, j, a, b)
            if busy_start[k] is not None:
                start, D, S = busy_start[k], busy_need[k], setup_need[k]
                if s1 in (SETUP, WORK):
                    if exceeds(b - start, D):                            # still busy after setup + PT
                        flag("processing_time", k, j, a, b)
                    if S is not None:
                        if s1 == SETUP and exceeds(b - start, S):        # setup too long or not needed
                            flag("setup_time", k, j, a, b)
                        if s1 == WORK and s0 == SETUP and short_of(b - start, S):   # setup too short
                            flag("setup_time", k, j, a, b)
                elif s1 == IDLE:                                         # operation done in (a, b]
                    if exceeds(a - start, D) or short_of(b - start, D):  # busy at a too long, or done too soon
                        flag("processing_time", k, j, a, b)
                    busy_start[k] = None
                elif s1 == REPAIR:                                       # broke down in (a, b]
                    if exceeds(a - start, D):                            # still busy after setup + PT
                        flag("processing_time", k, j, a, b)
                    busy_start[k] = None

            if CAN_BREAK[sid] and work_start[k] is not None and (s0 in (SETUP, WORK) or k == got):
                # Uptime: processing since the last repair = age at j-1 + this operation so far
                ulo, uhi = UPTIME_MIN[sid]
                done_before = float(age[j - 1, k])
                if s1 == REPAIR and short_of(done_before + (b - work_start[k][0]), ulo):
                    flag("breakdown_occurrence", k, j, a, b)             # broke down too early
                if s1 == WORK and exceeds(done_before + (b - work_start[k][1]), uhi):
                    flag("breakdown_occurrence", k, j, a, b)             # should have broken down
                if s1 == IDLE and exceeds(done_before + (a - work_start[k][1]), uhi):
                    flag("breakdown_occurrence", k, j, a, b)
            if s1 not in (SETUP, WORK):
                work_start[k] = None

            if CAN_BREAK[sid]:
                lo, hi = REPAIR_MIN[sid]
                if s1 == REPAIR:
                    if rep_start[k] is None:
                        rep_start[k] = (a, b)
                    if exceeds(b - rep_start[k][1], hi):
                        flag("repair_time", k, j, a, b)
                elif s0 == REPAIR and rep_start[k] is not None:          # repair ended in (a, b]
                    shortest, longest = a - rep_start[k][1], b - rep_start[k][0]
                    if short_of(longest, lo) or exceeds(shortest, hi):
                        flag("repair_time", k, j, a, b)
                    rep_start[k] = None
    return out


def counts(violations):
    """Entries per constraint category (CATEGORIES)."""
    c = {k: 0 for k in CATEGORIES}
    for v in violations:
        c[v["category"]] += 1
    return c


def type_counts(violations):
    """Entries per type (TYPES), in TYPES order."""
    c = {k: 0 for k in TYPES}
    for v in violations:
        c[v["type"]] += 1
    return c
