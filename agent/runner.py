"""Run state, logging, checkpoints and validation of a training run. The training
schedule is in agent/dreamerv3.py; agent/train.py starts it.

Files in the logdir: latest.pt (last model), best.pt (lowest mean tardy_all_hw2 on the validation
seeds), snapshots/update_*.pt (weights at every validation), metrics.jsonl, heartbeat.json
(progress for scripts/watch_train.py), data/ (episodes)."""
import json
import os
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from agent.dreamerv3 import StreamBuffer, train
from agent.evaluate import evaluate_policies
from agent.model import ShopDreamer


class Run:
    def __init__(self, cfg, resume):
        self.cfg = cfg
        self.logdir = str(cfg.logdir)
        os.makedirs(self.logdir, exist_ok=True)
        self.data_dir = os.path.join(self.logdir, "data")
        # training episodes only: validation and the final evaluation build their own runs
        # (HW2 conditions, no WIP limit). Runs configured before the limit existed have none.
        wip_limit = cfg.env.get("wip_limit", None)
        self.env_kwargs = {"episode_days": int(cfg.env.episode_days),
                           "wip_limit": None if wip_limit is None else int(wip_limit)}
        torch.manual_seed(int(cfg.seed))
        np.random.seed(int(cfg.seed))
        ckpt_path = os.path.join(self.logdir, "latest.pt")
        resume = resume and os.path.exists(ckpt_path)
        if not resume:
            OmegaConf.save(cfg, os.path.join(self.logdir, "config.yaml"))
        device = torch.device(cfg.device)
        if device.type == "cuda":
            # Past 24 GB, WSL 2 moves GPU memory to shared host memory and an update takes
            # seconds instead of failing; the cap makes PyTorch fail first.
            torch.cuda.set_per_process_memory_fraction(float(cfg.memory.gpu_fraction), device)
        self.agent = ShopDreamer(cfg).to(cfg.device)
        self.buffer = StreamBuffer(cfg.buffer_steps, int(cfg.batch_length))
        # updates: training updates; policy_rows: decisions collected with the policy (the
        # train-ratio limiter counts them); env_steps: all decisions taken in the simulators
        self.state = {"stage": "train", "updates": 0, "env_steps": 0, "policy_rows": 0,
                      "next_seed": int(cfg.collect.train_seed_start)}
        self.acc, self.t_log = {}, time.time()
        self.times, self.t_times = {}, time.perf_counter()  # add_time; written in each train record
        self.heartbeat("start")
        self.pending_windows = None  # windows of the last update, whose latents are not stored yet
        if resume:
            ckpt = torch.load(ckpt_path, map_location=cfg.device, weights_only=False)
            stage = ckpt["state"].get("stage")
            if stage not in ("train", "done"):
                raise RuntimeError(f"{ckpt_path} comes from the earlier training with rule data and "
                                   f"imitation stages (stage '{stage}'); start a new logdir")
            self.agent.restore(ckpt["model"])
            self.state = ckpt["state"]
            n = self.buffer.load(self.data_dir)
            print(f"resumed: {self.state}, {n} stored episodes, {self.buffer.steps} decisions")

    def train(self):
        train(self)

    # ------------------------------------------------------------- helpers
    def log(self, record):
        record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}
        with open(os.path.join(self.logdir, "metrics.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def heartbeat(self, phase):
        """Progress for the watchdog: it restarts the run when `updates` stops growing."""
        rec = {"time": time.time(), "updates": int(self.state["updates"]), "phase": phase, "pid": os.getpid()}
        tmp = os.path.join(self.logdir, "heartbeat.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        os.replace(tmp, os.path.join(self.logdir, "heartbeat.json"))

    # parts of the training loop timed for the train records (time_<part>_s, seconds within the
    # log_every interval). latents runs inside update (the store callback overlaps the GPU work),
    # so it is part of time_update_s; time_other_s is the interval minus the other parts.
    TIME_PARTS = ("sample", "update", "latents", "receive", "wait", "validation", "save")

    def add_time(self, part, seconds):
        self.times[part] = self.times.get(part, 0.0) + seconds

    def save(self, best=False):
        """latest.pt always; best.pt too when the last validation was the best so far. The save
        right after a validation also writes snapshots/update_<updates>.pt: the model weights and
        run state without the optimizer (about 40% of latest.pt), so the run's history can be
        evaluated again later (for example the learning curve with another action procedure;
        viz/checkpoint.load_agent reads them). Runs before 2026-12-19 kept no snapshots."""
        t0 = time.perf_counter()
        self.buffer.save_new(self.data_dir)
        payload = {"model": self.agent.checkpoint(), "state": dict(self.state)}
        for fn in ["latest.pt"] + (["best.pt"] if best else []):
            tmp = os.path.join(self.logdir, fn + ".tmp")
            torch.save(payload, tmp)
            os.replace(tmp, os.path.join(self.logdir, fn))
        n = int(self.state["updates"])
        snap = os.path.join(self.logdir, "snapshots", f"update_{n:07d}.pt")
        if self.state.get("validated_at") == n and not os.path.exists(snap):
            os.makedirs(os.path.dirname(snap), exist_ok=True)
            torch.save({"model": {"agent": payload["model"]["agent"]}, "state": payload["state"]}, snap + ".tmp")
            os.replace(snap + ".tmp", snap)
        self.add_time("save", time.perf_counter() - t0)

    def update(self):
        """One training update (world model + policy + value) on a replay batch."""
        log_every = int(self.cfg.log_every)
        t0 = time.perf_counter()
        batch = self.buffer.sample(int(self.cfg.batch_size), int(self.cfg.batch_length), self.agent.device)
        windows = self.buffer.last_windows
        t1 = time.perf_counter()
        # agent.update reads its metrics back as floats, which waits for the GPU: t2 - t1 is the
        # whole update
        mets = self.agent.update(batch, "joint", during=self._store_latents)
        self.add_time("sample", t1 - t0)
        self.add_time("update", time.perf_counter() - t1)
        self.pending_windows = windows
        self.state["updates"] += 1
        for k, v in mets.items():
            self.acc.setdefault(k, []).append(v)
        if self.state["updates"] % log_every == 0:
            mean = {k: float(np.mean(v)) for k, v in self.acc.items()}
            n = len(next(iter(self.acc.values())))
            rate = n / max(time.time() - self.t_log, 1e-9)
            self.acc, self.t_log = {}, time.time()
            now = time.perf_counter()
            span = max(now - self.t_times, 1e-9)
            times = {f"time_{k}_s": self.times.get(k, 0.0) for k in self.TIME_PARTS}
            times["time_other_s"] = max(0.0, span - sum(v for k, v in self.times.items() if k != "latents"))
            times["time_interval_s"] = span
            self.times, self.t_times = {}, now
            self.log({"kind": "train", **{k: self.state[k] for k in ("updates", "env_steps")},
                      "updates_per_s": rate, **times, **mean})
            keys = ("loss/state", "loss/dyn", "dt_mae", "rew_mae", "mask_acc", "imag_return",
                    "action_entropy", "expert_agree")
            print(f"[train] upd {self.state['updates']} ({rate:.1f}/s) "
                  + " ".join(f"{k.split('/')[-1]}={mean[k]:.3f}" for k in keys if k in mean), flush=True)

    def _store_latents(self, posterior):
        """Called by agent.update while the GPU works: store the previous update's posterior
        latents in the buffer (DreamerV3 replay_context)."""
        if posterior is not None and self.pending_windows is not None:
            t0 = time.perf_counter()
            self.buffer.write_latents(self.pending_windows, posterior[0].numpy(), posterior[1].numpy())
            self.add_time("latents", time.perf_counter() - t0)

    METRIC = "tardy_all_hw2"
    ACTIONS = "most probable"  # how the validated policy acts (agent/evaluate.py); runs before
                               # 2026-12-19 validated with sampled actions

    def validate(self):
        """The final evaluation's procedure (validation.days days, daily batches, first batch
        dropped) on the validation seeds, all in one policy batch; never eval.seed, which is
        kept for the final evaluation. The score is the mean tardy_all_hw2: the HW2 tardiness
        counting also the jobs still unfinished and overdue at the end, since finished jobs alone
        reward leaving late jobs unfinished. Returns True when the score is the lowest so far."""
        t_start = time.perf_counter()
        vc, st = self.cfg.validation, self.state
        seeds, days = [int(s) for s in vc.seeds], int(vc.days)
        assert int(self.cfg.eval.seed) not in seeds, "the evaluation seed must not be a validation seed"
        self.heartbeat("validation")
        self.agent.eval()
        t0 = time.time()
        per = evaluate_policies(self.agent, days, seeds)
        self.agent.train()
        self.heartbeat("validation")
        mean = lambda k: float(np.mean([s[k] for s in per]))
        score = mean(self.METRIC)
        best = st.get("best")
        if best is not None and (best.get("metric"), best.get("actions")) != (self.METRIC, self.ACTIONS):
            print(f"[validation] the best so far was measured differently ({best}); starting over", flush=True)
            best = None
        improved = best is None or score < best["score"]
        if improved:
            st["best"] = {"metric": self.METRIC, "actions": self.ACTIONS, "score": score,
                          "updates": int(st["updates"])}
        st["validated_at"] = int(st["updates"])
        self.log({"kind": "validation", "updates": st["updates"], "env_steps": st["env_steps"],
                  "seeds": seeds, "days": days, "metric": self.METRIC, "actions": self.ACTIONS, "score": score,
                  "tardy_all_hw2": score, "tardy": mean("tardy"), "tardy_all": mean("tardy_all"),
                  "wip_end": mean("wip_end"), "overdue_open": mean("overdue_open"),
                  "wall_s": time.time() - t0,
                  "per_seed_tardy_all_hw2": [s[self.METRIC] for s in per],
                  "per_seed_tardy": [s["tardy"] for s in per],
                  "late_share": mean("late_share"), "late_mean_h": mean("late_mean_h"),
                  "per_seed_late_share": [s["late_share"] for s in per],
                  "best": improved, "best_so_far": st["best"]})
        print(f"[validation {len(seeds)} seeds x {days}d] HW2 tardiness incl. unfinished {score:.2f} "
              f"(finished only {mean('tardy'):.2f}), late jobs {100 * mean('late_share'):.1f}% "
              f"(late by {mean('late_mean_h'):.1f} h on average), open jobs {mean('wip_end'):.0f}, "
              f"{time.time() - t0:.0f} s{' -> best.pt' if improved else ''} "
              f"(best {st['best']['score']:.2f} at update {st['best']['updates']:,})", flush=True)
        self.add_time("validation", time.perf_counter() - t_start)
        return improved
