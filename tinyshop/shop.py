"""TinyShop model for PyDES v0.5, ported from HW2/TinyShop_HW2.py.

Two control modes (config["control"]):
  "rule"  : HW2 logic. Jobs are dispatched inside the event handlers by the
            weighted-sum or ATCS rule. Used to reproduce the HW2 numbers.
  "agent" : handlers only update the state. Whenever a station has an idle
            machine and a waiting job it asks the shop for a decision, and an
            outside policy (tinyshop/env.py) assigns a job.

All times are minutes. The breakdown clock runs only while a machine works.
Same-time events: completion, then failure, then others, then batch, then stop.
"""
from itertools import count
from operator import index as integer_index

import tinyshop  # noqa: F401  (adds pydes_v05 to sys.path)
import numpy as np
import pandas as pd
from DES import Environment, EvtMsgQueue, EvtMsg, EModel, PModel
from Utility import (MState, StateTime, SingleCounter, Accumulator, BatchMean,
                     PyDES_MultiPQ, mon_log)
from InputStat import RndNumGen, make_dist_generator

N_STATION, N_MACHINE, N_TYPE, N_ROUND, N_STEP = 4, 2, 4, 2, 8
N_SLOT = N_TYPE * N_ROUND  # sub-queues per station: round * 4 + type

_EVENT_PRIORITY = {"EM_work_done": 0, "EM_break": 1, "EM_batch": 8, "EM_stop": 9}


def _evt_lt(self, other):
    if self.time != other.time:
        return self.time < other.time
    return getattr(self, "_order_key", (0, 0)) < getattr(other, "_order_key", (0, 0))


# v0.5 compares events by time only. Restore the deterministic tie order that
# the HW2 model relied on (local v0.41 had the same rule built in).
EvtMsg.__lt__ = _evt_lt


class OrderedEvtMsgQueue(EvtMsgQueue):
    def __init__(self, name):
        super().__init__(name)
        self._sequence = count()

    def put(self, e):
        e._order_key = (_EVENT_PRIORITY.get(e.msg, 2), next(self._sequence))
        super().put(e)


class CountingAccumulator(Accumulator):
    """v0.5 returns only the batch mean; keep (mean, n) as HW2 did."""
    def get_batch_mean(self):
        m, n = self.avg(), self.n
        self.reset()
        return (m, n)


class TinyShopJobLog:
    def __init__(self, record=True):
        self.records = {}
        self.record = record

    def setAttribute(self, jid, attribute, value):
        if self.record:
            self.records.setdefault(integer_index(jid), {})[attribute] = value

    def getAttribute(self, jid, attribute):
        return self.records[jid].get(attribute, np.nan)

    @property
    def S(self):
        columns = ["type", "created", "due"] + [f"Step{k}" for k in range(8)] + ["Done@", "Tardy"]
        frame = pd.DataFrame.from_dict(self.records, orient="index").reindex(columns=columns)
        frame.index = pd.Index(frame.index, dtype="int64", name="Job")
        frame["type"] = frame["type"].astype("Int64")
        return frame


class TinyShopEnvironment(Environment):
    def __init__(self, name="TinyShop", record_jobs=True):
        super().__init__(name, emq=OrderedEvtMsgQueue(name))
        self.config = {}
        self.job_log = TinyShopJobLog(record=record_jobs)

    def get_batch_df(self, fn=None):
        # Queues are created lazily: pad their earlier (empty) batches with 0.
        data = {}
        for bm in self.bm_list:
            values = list(bm)
            pad = [0] * (self.main_model.epoch - len(values))
            if isinstance(bm, Accumulator):
                data[bm.name] = pad + [v[0] for v in values]
                data[bm.name + "_n"] = pad + [v[1] for v in values]
            else:
                data[bm.name] = pad + values
        df = pd.DataFrame(data)
        df.index = np.arange(1, len(df) + 1)
        df.index.name = "batch"
        if fn is not None:
            df.to_excel(fn)
        return df


def init_config():
    pt0 = (50, 40, 20, 40, 30, 65, 25, 70)
    pt1 = (70, 20, 30, 60, 70, 60, 40, 50)
    pt2 = (35, 60, 20, 35, 40, 20, 25, 80)
    pt3 = (30, 60, 30, 70, 30, 40, 70, 30)
    pt = np.array((pt0, pt1, pt2, pt3))
    return {
        "job_iat": (0.67 * 60, 1 * 60),
        "job_mix": (0.25, 0.25, 0.25, 0.25),
        "route": (0, 1, 3, 2, 1, 0, 2, 3),
        "proc_time": pt,
        "total_pt": pt.sum(axis=1),
        "setup": (0, 0.167 * 60, 0, 0.667 * 60),
        "uptime": ((105 * 60, 210 * 60), None, (70 * 60, 210 * 60), None),
        "repair": ((3.5 * 60, 10.5 * 60), None, (3.5 * 60, 7 * 60), None),
        "slack": (3, 4),
        "fdim": 4,
        "w": np.array((-0.001, -0.3, -0.001, 0.2)),
        "ATCS_K1": 1.0,
        "ATCS_K2": 0.1,
        "rule": "WS",
        "control": "rule",
        "verbose": False,
    }


class Job:
    def __init__(self, jid, kind, t_create, t_due, env):
        self.env = env
        self.started_steps = set()
        self.station_arrival = t_create
        self.jid = integer_index(jid)
        self.type = integer_index(kind)
        self.created = t_create
        self.due = t_due
        self.route = env.config["route"]
        self.pt = env.config["proc_time"][kind]
        self.record_log("type", kind)
        self.record_log("created", t_create)
        self.record_log("due", t_due)
        self.step = -1
        self.inc_step()

    def __lt__(self, other):
        return self.due < other.due

    def qid(self):
        return self.round * 4 + self.type

    def record_log(self, a, v):
        self.env.job_log.setAttribute(self.jid, a, v)

    def __str__(self):
        return f"Job{self.jid}(type={self.type})"

    def get_pt(self):  # remaining processing time of the current step
        return self.pt_step

    def next(self):  # next station id
        return self.route[self.step] if self.step < 8 else None

    def inc_step(self):
        self.step += 1
        self.round = self.step // 4
        if self.step < len(self.pt):
            self.pt_step = self.pt[self.step]

    def remaining_PT(self):
        if self.step >= len(self.pt):
            return 0.0
        return self.pt_step + sum(self.pt[self.step + 1:])

    def slack_time(self, t):
        return self.due - t - self.remaining_PT()


class JobGenerator(PModel):
    def __init__(self, env, to_model):
        super().__init__(env)
        self.to_model = to_model
        self.iat_rng = make_dist_generator("IAT", "uniform", *env.config_item("job_iat"))
        self.type_rng = RndNumGen.get_stream("TYPE")
        self.due_rng = make_dist_generator("DUE", "uniform", *env.config_item("slack"))
        self.last_arrival = 0.0
        self.init_process()

    def process_cycle(self):
        jid = 0
        while True:
            yield self.schedule_resume(self.iat_rng.get())
            jid += 1
            kind = int(self.type_rng.choice(4, p=self.env.config_item("job_mix")))
            due = self.Tnow() + self.due_rng.get() * self.env.config_item("total_pt")[kind]
            job = Job(jid, kind, self.Tnow(), due, self.env)
            self.last_arrival = self.Tnow()
            self.directEvtMsg(self.to_model, "EM_job_arrival", param=job)


class Machine(EModel):
    def __init__(self, mid, station):
        super().__init__(station.env)
        self.station = station
        sid = station.sid
        self.mid = integer_index(mid)
        self.name = f"S{sid}_M{mid}"
        self.job = None
        self.setup = 0
        self.work_started = None
        self.busy_until = 0.0      # planned end of the current setup or work
        self.age = 0.0             # processing minutes since the last repair
        self.repair_started = None
        self.rul = float("inf")    # hidden remaining useful life (processing minutes)
        self.breakable = self.env.config_item("uptime")[sid] is not None
        self.counts = {"#WORK": 0, "#SETUP": 0, "#CM": 0}
        self.stat = StateTime("Machine", self.name, ["IDLE", "WORK", "SETUP", "CM"])
        self.set_state(MState.IDLE)
        if self.breakable:
            self.ut_rng = make_dist_generator(f"UT_{self.name}", "uniform",
                                              *self.env.config_item("uptime")[sid])
            self.rt_rng = make_dist_generator(f"RT_{self.name}", "uniform",
                                              *self.env.config_item("repair")[sid])
            self.rul = self.ut_rng.get()
        self.wait_for_job()

    def shop(self):
        return self.station.shop

    def set_state(self, state):
        self.state = state
        self.stat.setState(state.name)
        if state in (MState.WORK, MState.SETUP, MState.CM):
            self.counts["#" + state.name] += 1

    def wait_for_job(self):
        self.scheduleEvtMsg4(0, self, self.station, "EM_job_request", self)

    def setup_time_type(self, job):
        job_setup = self.station.job_setup(job)
        if job_setup is None or self.setup == job_setup:
            return 0.0, job_setup
        return self.station.setup_time, job_setup

    def setup_time(self, job):
        return self.setup_time_type(job)[0]

    def setup_plus_proc(self, job):
        return self.setup_time(job) + job.get_pt()

    def assign(self, job):
        assert self.state == MState.IDLE and self.job is None
        self.job = job
        duration, setup = self.setup_time_type(job)
        if duration > 0:
            self.set_state(MState.SETUP)
            self.station.nsc.inc()
            self.shop().pm["setup"].inc()
            self.busy_until = self.Tnow() + duration + job.get_pt()
            self.scheduleEvtMsg4(duration, self, self, "EM_setup_done", setup)
        else:
            self.do_work(job)

    def EM_setup_done(self, e):
        self.setup = e.param
        self.do_work(self.job)

    def do_work(self, job):
        self.set_state(MState.WORK)
        if job.step not in job.started_steps:
            job.record_log(f"Step{job.step}", self.Tnow())
            job.started_steps.add(job.step)
        self.work_started = self.Tnow()
        self.busy_until = self.Tnow() + job.get_pt()
        self.scheduleEvtMsg4(job.get_pt(), self, self, "EM_work_done")
        if self.breakable:
            self.scheduleEvtMsg4(self.rul, self, self, "EM_break")

    def EM_work_done(self, e):
        if self.breakable:
            elapsed = self.Tnow() - self.work_started
            self.rul = max(0.0, self.rul - elapsed)
            self.age += elapsed
            self.emq.cancelEvtMsgAll(to=self, msg="EM_break")
        job = self.job
        job.pt_step = 0.0
        self.job = None
        self.set_state(MState.IDLE)
        self.directEvtMsg(self.shop(), "EM_step_done", job)
        self.wait_for_job()

    def EM_break(self, e):
        assert self.state == MState.WORK
        self.rul = 0.0
        job = self.job
        self.emq.cancelEvtMsgAll(to=self, msg="EM_work_done")
        elapsed = self.Tnow() - self.work_started
        job.pt_step = max(0.0, job.pt_step - elapsed)
        self.job = None
        self.set_state(MState.CM)
        self.repair_started = self.Tnow()
        self.scheduleEvtMsg4(self.rt_rng.get(), self, self, "EM_repair_done")
        self.station.job_interrupted(job)

    def EM_repair_done(self, e):
        self.set_state(MState.IDLE)
        self.rul = self.ut_rng.get()
        self.age = 0.0
        self.repair_started = None
        self.wait_for_job()

    def __str__(self):
        return f"{self.name} ({self.state}:{self.job})"


class Station_MultiPQ(PyDES_MultiPQ):
    def __init__(self, name, station, env):
        super().__init__(name, env)
        self.station = station
        self.arrival_sequence = 0
        self.score_fn = self.score_ATCS if env.config_item("rule") == "ATCS" else self.score_WS

    def score_ATCS(self, f):
        k1 = self.env.config_item("ATCS_K1")
        k2 = self.env.config_item("ATCS_K2")
        return np.exp(-np.clip(f[:, 2], 0, None) / k1 - f[:, 1] / k2 - f[:, 0])

    def score_WS(self, f):
        return (self.env.config_item("w") * f).sum(axis=-1)

    def enqueue(self, job):
        job.queue_order = self.arrival_sequence
        self.arrival_sequence += 1
        super().enqueue(job.qid(), job)

    def get_feature(self, machine, job, f, k):
        station = machine.station
        setup = machine.setup_time(job)
        f[k, 0] = np.log(job.get_pt())
        f[k, 1] = setup / station.mean_st
        f[k, 2] = max(job.slack_time(self.env.clock()) - setup, -1000) / station.mean_pt
        f[k, 3] = self[job.qid()].qsize()

    def waiting_jobs(self):
        return sorted((job for q in self.values() for job in q.heap),
                      key=lambda job: job.queue_order)

    def remove(self, job):
        q = self[job.qid()]
        q.heap.remove(job)
        q.heapify()
        mon_log(q)
        mon_log(self)

    def dequeue_by_rule(self, machine):
        """HW2 rule: score every waiting job; ties follow queue arrival order."""
        candidates = self.waiting_jobs()
        if not candidates:
            return None
        f = np.empty((len(candidates), self.env.config_item("fdim")))
        for k, job in enumerate(candidates):
            self.get_feature(machine, job, f, k)
        job = candidates[int(np.argmax(self.score_fn(f)))]
        self.remove(job)
        return job

    def pop_head(self, slot):
        """Most urgent (earliest due) job of one sub-queue."""
        q = self[slot]
        job = q.get()
        mon_log(self)
        return job


class Station(EModel):
    def __init__(self, shop, sid):
        super().__init__(shop.env)
        self.shop = shop
        self.sid = integer_index(sid)
        self.agent_control = self.env.config_item("control") == "agent"
        self.setup_time = self.env.config_item("setup")[sid]
        route = np.array(self.env.config_item("route"))
        self.r_idx = np.where(route == self.sid)[0]
        self.mean_pt = self.env.config_item("proc_time")[:, self.r_idx].mean()
        self.mean_st = max(self.setup_time, 0.01) * (0.5 if self.sid == 3 else 0.75)
        self.nsc = SingleCounter(f"#setup_S{sid}")
        self.job_Q = Station_MultiPQ(f"S{sid}", self, self.env)
        self.idle_machines = []
        self.all_machines = [Machine(mid, self) for mid in range(N_MACHINE)]

    def job_setup(self, job):
        if self.sid == 1:
            return job.type
        if self.sid == 3:
            return job.step
        return None

    def needs_decision(self):
        return bool(self.idle_machines) and self.job_Q.qsize() > 0

    # ----- state changes shared by both control modes -----
    def EM_job_arrival(self, e):
        job = e.param
        job.station_arrival = self.Tnow()
        if self.agent_control:
            self.job_Q.enqueue(job)
            self.shop.station_changed(self)
        else:
            self.select_machine(job)

    def EM_job_request(self, e):
        mc = e.param
        if mc.state != MState.IDLE or mc in self.idle_machines:
            return
        if self.agent_control:
            self.idle_machines.append(mc)
            self.shop.station_changed(self)
        else:
            self.select_job(mc)

    def job_interrupted(self, job):
        self.job_Q.enqueue(job)
        if self.agent_control:
            self.shop.station_changed(self)
        else:  # other idle machines may immediately take the interrupted job
            for mc in list(self.idle_machines):
                self.idle_machines.remove(mc)
                self.select_job(mc)

    # ----- rule control (HW2) -----
    def select_job(self, mc):
        job = self.job_Q.dequeue_by_rule(mc)
        if job:
            mc.assign(job)
        else:
            self.idle_machines.append(mc)
        return job

    def select_machine(self, job):
        if not self.idle_machines or self.job_Q[job.qid()].qsize() > 0:
            self.job_Q.enqueue(job)
            return
        shortest = min(mc.setup_plus_proc(job) for mc in self.idle_machines)
        mc = next(mc for mc in self.idle_machines if mc.setup_plus_proc(job) == shortest)
        self.idle_machines.remove(mc)
        mc.assign(job)

    # ----- agent control -----
    def assign_from_slot(self, slot, mid):
        mc = self.all_machines[mid]
        assert mc in self.idle_machines and self.job_Q[slot].qsize() > 0
        job = self.job_Q.pop_head(slot)
        self.idle_machines.remove(mc)
        mc.assign(job)
        return job


class TinyShop(EModel):
    def __init__(self, env, name="TinyShop"):
        super().__init__(env)
        self.name = name
        self.agent_control = env.config_item("control") == "agent"
        self.changed = set()       # stations whose state changed (agent control)
        self.wip = {}              # unfinished jobs by id
        self.accrual_clock = 0.0
        self.accrued = 0.0         # overdue-job minutes since the last reset
        self.completed_n = 0
        self.total_tardy = 0.0     # tardiness of all finished jobs (never reset)
        self.total_done = 0
        self.stations = [Station(self, sid) for sid in range(N_STATION)]
        self.job_gen = JobGenerator(env, self)
        self.pm = {
            "in": SingleCounter("#in"),
            "done": SingleCounter("#done"),
            "setup": SingleCounter("#setup"),
            "tardy": CountingAccumulator("tardy"),
        }
        self.epoch = 0
        self.stopped = False

    def station_changed(self, station):
        self.changed.add(station.sid)

    def accrue(self):
        """Integrate (number of overdue unfinished jobs) over time up to now."""
        now, last = self.Tnow(), self.accrual_clock
        if now > last:
            for job in self.wip.values():
                if now > job.due:
                    self.accrued += now - max(last, job.due)
            self.accrual_clock = now

    def take_rewards(self):
        self.accrue()
        out = (self.accrued, self.completed_n)
        self.accrued, self.completed_n = 0.0, 0
        return out

    def open_jobs(self):
        """(unfinished jobs, overdue ones, their tardiness so far in minutes) at the current time."""
        now = self.Tnow()
        late = [now - job.due for job in self.wip.values() if now > job.due]
        return len(self.wip), len(late), float(sum(late))

    def EM_job_arrival(self, e):
        job = e.param
        self.pm["in"].inc()
        self.wip[job.jid] = job
        self.directEvtMsg(self.stations[job.next()], e.msg, param=job)

    def EM_step_done(self, e):
        job = e.param
        job.inc_step()
        if job.next() is None:
            tardy = max(self.Tnow() - job.due, 0.0)
            job.record_log("Done@", self.Tnow())
            job.record_log("Tardy", tardy)
            self.pm["done"].inc()
            self.pm["tardy"].append(tardy)
            self.accrue()
            del self.wip[job.jid]
            self.completed_n += 1
            self.total_tardy += tardy
            self.total_done += 1
        else:
            self.directEvtMsg(self.stations[job.next()], "EM_job_arrival", job)

    def EM_batch(self, e):
        self.env.save_batch_all()
        self.epoch += 1
        self.scheduleAgain(e.param, e)
        if self.env.config.get("verbose", False):
            print(f"batch={self.epoch}, done={self.pm['done'][-1]}, "
                  f"tardy={self.pm['tardy'][-1][0]:.3f}")

    def EM_stop(self, e):
        self.stopped = True
        self.emq.stop_running()
        self.env.save_result(self.env.get_batch_df())

    def machine_table(self):
        table = pd.DataFrame.from_dict({
            m.name: {**m.stat.get_stat_series().to_dict(), **m.counts}
            for st in self.stations for m in st.all_machines}, orient="index")
        return table[["IDLE", "WORK", "#WORK", "SETUP", "#SETUP", "CM", "#CM"]]


def summarize_batches(frame, warmup_batches=1):
    """Batch-mean report as in HW2: weighted by job count where available."""
    retained = frame.iloc[warmup_batches:]
    rows = {}
    for column in retained:
        if column.endswith("_n"):
            continue
        count_column = column + "_n"
        if count_column in retained:
            observed = retained.loc[retained[count_column] > 0, [column, count_column]]
            if observed.empty:
                average, se = 0.0, 0.0
            elif len(observed) == 1:
                average, se = float(observed.iloc[0, 0]), 0.0
            else:
                average, se, _ = BatchMean.report(observed.to_numpy(dtype=float).tolist())
            n = len(retained)
        else:
            average, se, n = BatchMean.report(retained[column].tolist())
        rows[column] = {"Average": average, "SE": se, "n": n}
    result = pd.DataFrame.from_dict(rows, orient="index")
    result["n"] = result["n"].astype("int64")
    return result


def build_shop(seed=42, control="rule", record_jobs=True, **overrides):
    """Create a fresh environment and shop. Stream order matches HW2."""
    env = TinyShopEnvironment("TinyShop", record_jobs=record_jobs)
    env.set_seed(seed)
    config = init_config()
    config.update(overrides)
    config["control"] = control
    config["seed"] = seed
    env.config = config
    shop = TinyShop(env)
    return env, shop


def run_rule(seed=42, rule="WS", K1=None, K2=None, w=None, batch_dT=1440, n_batch=101):
    """HW2-style run under a dispatching rule. Returns (batch_df, env)."""
    overrides = {"rule": rule}
    if K1 is not None:
        overrides["ATCS_K1"] = K1
    if K2 is not None:
        overrides["ATCS_K2"] = K2
    if w is not None:
        overrides["w"] = np.asarray(w, dtype=float)
    env, shop = build_shop(seed=seed, control="rule", **overrides)
    env.initial_events(shop, batch_dT * n_batch, batch_dT)
    return env.run_simulation(), env
