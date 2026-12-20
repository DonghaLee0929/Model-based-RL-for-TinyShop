"""reset()/step() interface around the PyDES TinyShop model.

Decision point : a station has an idle machine and a waiting job, after every
                 event of the current simulation time has been processed.
                 One station is asked at a time (lowest station id first).
Actions        : 16 dispatching actions, slot * 2 + machine for slot = round * 4 + type
                 (8 slots) and machine 0/1; the most urgent (earliest due) job of the
                 slot is assigned. Action and mask arrays have one more entry,
                 NO_ACTION (16): never allowed (mask 0), it is the action recorded for an
                 episode's closing row. Every trained network has this 17-entry layout.
Observation    : dict(state, mask). Only what the shop floor can see plus
                 deterministic data. Hidden: remaining machine life, repair end
                 time, types of future arrivals.
Step output    : obs, info(reward_accrual, dt, n_done, died), done
                 reward_accrual = -(overdue unfinished jobs x elapsed time) in hours;
                 dt in minutes.
WIP limit      : optional (wip_limit, training only). When WIP exceeds it the run
                 ends (died) and the reward of that step also carries the death
                 penalty -(wip_limit x episode length) in hours: every job the limit
                 allows overdue for the whole episode, more than any run that stays
                 within the limit can accrue. Kim et al. (IJPR), Sec. 5.1, same shop:
                 the simulation stops when WIP exceeds 100 and gets a sufficiently
                 large performance score.
"""
import numpy as np

from tinyshop.shop import (build_shop, MState, N_STATION, N_MACHINE, N_SLOT,
                           N_TYPE)

N_DISPATCH = N_SLOT * N_MACHINE  # dispatching actions
N_ACTION = N_DISPATCH + 1         # entries of the action and mask arrays
NO_ACTION = N_DISPATCH            # never allowed; the action of an episode's closing row
DAY = 1440.0
HOUR = 60.0
REWARD_SCALE = 1.0 / HOUR         # rewards in hours

SLOT_FEATS = 4      # count, head slack, mean slack, head remaining time
MACHINE_FEATS = 4 + N_TYPE + 2 + 1 + 8 + 3
STATE_DIM = (N_STATION * N_SLOT * SLOT_FEATS + N_STATION * N_MACHINE * MACHINE_FEATS
             + 3 + N_STATION)
_STATE_INDEX = {MState.IDLE: 0, MState.WORK: 1, MState.SETUP: 2, MState.CM: 3}
_MACHINE_BASE = N_STATION * N_SLOT * SLOT_FEATS

# Layout of the state, for the agent (the observation itself is unchanged):
#   DOWN_INDEX  : position of each machine's "in repair" flag (stations in order, then
#                 machines). A machine breaks only while working and is in repair until
#                 the repair ends, so a flag that changes between two decisions marks a
#                 breakdown or a repair end of that machine.
#   ACTION_ROWS : (station, dispatching action, feature) -> position of the action's features
#                 when that station decides: its slot's queue features, then its machine's.
DOWN_INDEX = np.array([_MACHINE_BASE + j * MACHINE_FEATS + _STATE_INDEX[MState.CM]
                       for j in range(N_STATION * N_MACHINE)])
ACTION_ROWS = np.array([[list(range(s * N_SLOT * SLOT_FEATS + slot * SLOT_FEATS,
                                    s * N_SLOT * SLOT_FEATS + (slot + 1) * SLOT_FEATS))
                         + list(range(_MACHINE_BASE + (s * N_MACHINE + m) * MACHINE_FEATS,
                                      _MACHINE_BASE + (s * N_MACHINE + m + 1) * MACHINE_FEATS))
                         for slot in range(N_SLOT) for m in range(N_MACHINE)]
                        for s in range(N_STATION)])
STATION_INDEX = STATE_DIM - N_STATION  # first position of the deciding station's one-hot


class TinyShopEnv:
    def __init__(self, episode_days=10, record_jobs=False, wip_limit=None):
        self.episode_days = episode_days
        self.wip_limit = wip_limit
        self.record_jobs = record_jobs
        self.env = self.shop = None
        self.cur = None

    # ------------------------------------------------------------------ core
    def reset(self, seed):
        self.env, self.shop = build_shop(seed=seed, control="agent", record_jobs=self.record_jobs)
        self.env.initial_events(self.shop, self.episode_days * DAY, DAY)
        self.t_last = 0.0
        self.n_decisions = 0
        self._advance()
        self.shop.take_rewards()
        self.t_last = self.now
        return self.observe()

    @property
    def now(self):
        return self.env.emq.Tnow

    @property
    def died(self):
        return self.wip_limit is not None and len(self.shop.wip) > self.wip_limit

    @property
    def done(self):
        return self.shop.stopped or self.died

    @property
    def death_penalty(self):
        """Reward of the step on which WIP exceeds wip_limit (hours, negative)."""
        return -float(self.wip_limit) * self.episode_days * DAY * REWARD_SCALE

    def _pending(self):
        for st in self.shop.stations:
            if st.needs_decision():
                return st.sid
        return None

    def _advance(self):
        """Run events until a decision is needed and no same-time event remains."""
        emq = self.env.emq
        while not self.shop.stopped:
            while not emq.empty() and emq.heap[0].canceled:
                emq.get()
            if emq.empty():
                break
            if emq.heap[0].time > emq.Tnow:
                self.cur = self._pending()
                if self.cur is not None:
                    return
            emq.runNextEvent()
        self.cur = None

    def step(self, action):
        action = int(action)
        assert self.cur is not None, "episode is over"
        assert 0 <= action < N_DISPATCH, f"{action} is not a dispatching action"
        slot, mid = divmod(action, N_MACHINE)
        self.shop.stations[self.cur].assign_from_slot(slot, mid)
        self.n_decisions += 1
        self._advance()
        accrued, n_done = self.shop.take_rewards()
        dt = self.now - self.t_last
        self.t_last = self.now
        died = self.died
        penalty = self.death_penalty if died else 0.0
        info = {
            "reward_accrual": -accrued * REWARD_SCALE + penalty,
            "dt": dt,
            "n_done": n_done,
            "died": died,
        }
        return self.observe(), info, self.done

    # ----------------------------------------------------------- observation
    def action_mask(self):
        mask = np.zeros(N_ACTION, dtype=np.float32)
        if self.cur is None:
            return mask
        station = self.shop.stations[self.cur]
        idle = [m.mid for m in station.idle_machines]
        for slot, q in station.job_Q.items():
            if q.qsize() > 0:
                for mid in idle:
                    mask[slot * N_MACHINE + mid] = 1.0
        return mask

    def observe(self):
        now = self.now
        x = np.zeros(STATE_DIM, dtype=np.float32)
        k = 0
        for st in self.shop.stations:
            for slot in range(N_SLOT):
                q = st.job_Q.get(slot)
                if q is not None and q.qsize() > 0:
                    jobs = q.heap
                    head = jobs[0]
                    slacks = [j.slack_time(now) for j in jobs]
                    x[k] = len(jobs)
                    x[k + 1] = head.slack_time(now) / HOUR
                    x[k + 2] = sum(slacks) / len(slacks) / HOUR
                    x[k + 3] = head.get_pt() / HOUR
                k += SLOT_FEATS
        for st in self.shop.stations:
            for m in st.all_machines:
                x[k + _STATE_INDEX[m.state]] = 1.0
                job = m.job
                if job is not None:
                    x[k + 4 + job.type] = 1.0
                    x[k + 8] = 1.0
                    x[k + 9] = job.round
                    x[k + 10] = max(m.busy_until - now, 0.0) / HOUR
                    x[k + 19] = job.slack_time(now) / HOUR
                x[k + 11 + int(m.setup)] = 1.0
                x[k + 20] = m.age / HOUR
                if m.repair_started is not None:
                    x[k + 21] = (now - m.repair_started) / HOUR
                k += MACHINE_FEATS
        wip = self.shop.wip.values()
        x[k] = (now - self.shop.job_gen.last_arrival) / HOUR
        x[k + 1] = len(wip)
        x[k + 2] = sum(1 for j in wip if now > j.due)
        k += 3
        if self.cur is not None:
            x[k + self.cur] = 1.0
        return {"state": x, "mask": self.action_mask()}

    # ------------------------------------------------------------ evaluation
    def batch_frame(self):
        """Daily batch statistics (same table as the HW2 rule runs)."""
        return self.env.get_batch_df()


def run_episode(env, policy, seed, expert=None):
    """Roll one episode with policy(env, obs) -> action. Returns arrays; the closing row
    (the observation after the last decision) has action NO_ACTION.

    expert: optional second policy whose action is recorded at every step
    (not executed; only the expert_agree metric reads it).
    """
    obs = env.reset(seed)
    data = {k: [] for k in ("state", "mask", "action", "expert", "reward_accrual", "dt",
                            "is_first", "is_last", "is_terminal")}
    info = {"reward_accrual": 0.0, "dt": 0.0}
    first, done = True, env.done
    while True:
        last = done
        action = NO_ACTION if last else policy(env, obs)
        data["state"].append(obs["state"])
        data["mask"].append(obs["mask"])
        data["action"].append(action)
        data["expert"].append(action if (last or expert is None) else expert(env, obs))
        data["reward_accrual"].append(info["reward_accrual"])
        data["dt"].append(info["dt"])
        data["is_first"].append(first)
        data["is_last"].append(last)
        data["is_terminal"].append(last and env.died)
        if last:
            break
        obs, info, done = env.step(action)
        first = False
    out = {
        "state": np.stack(data["state"]).astype(np.float32),
        "mask": np.stack(data["mask"]).astype(np.float32),
        "action": np.asarray(data["action"], dtype=np.int64),
        "expert": np.asarray(data["expert"], dtype=np.int64),
        "reward_accrual": np.asarray(data["reward_accrual"], dtype=np.float32),
        "dt": np.asarray(data["dt"], dtype=np.float32),
        "is_first": np.asarray(data["is_first"], dtype=bool),
        "is_last": np.asarray(data["is_last"], dtype=bool),
        "is_terminal": np.asarray(data["is_terminal"], dtype=bool),
    }
    return out
