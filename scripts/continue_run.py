"""Continue a training run in a new logdir for a given number of hours, leaving the source as it is.

  python -m scripts.continue_run --src results/r7_main --dst results/r7_cont --hours 8
  ./scripts/run_watched.sh results/r7_cont        (then: the watchdog resumes it)

Copied: config.yaml, latest.pt (model, optimizer, run state), best.pt, data/ (the replay
episodes) and metrics.jsonl (so the logs and learning curve go on from the source's history).
Not copied: snapshots/ (they stay in the source; the new run adds its own from the next
validation on), heartbeat, watchdog and train.log files.

In the new config: logdir = dst; dreamerv3.stop_at = now + hours (the run ends there, with a last
validation); dreamerv3.updates = the source's updates plus its configured total, an upper bound,
so the hours decide unless the run would do one more whole run's worth of updates first.
agent/dreamerv3.train continues a finished run when its config allows more. Training seeds go on
from the source's next seed, so no episode seed repeats."""
import argparse
import fcntl
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["config.yaml", "latest.pt", "best.pt", "metrics.jsonl"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--hours", type=float, required=True)
    a = ap.parse_args()
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    if os.path.exists(dst):
        sys.exit(f"{dst} exists; choose a new logdir")
    for f in ("config.yaml", "latest.pt"):
        if not os.path.exists(os.path.join(src, f)):
            sys.exit(f"{src} has no {f}")
    lock_path = os.path.join(src, "watchdog.lock")
    if os.path.exists(lock_path):  # a running watchdog holds this lock (scripts/watch_train.py)
        with open(lock_path) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock, fcntl.LOCK_UN)
            except BlockingIOError:
                sys.exit(f"a watchdog is running on {src}; stop it first")

    import torch
    from omegaconf import OmegaConf
    state = torch.load(os.path.join(src, "latest.pt"), map_location="cpu", weights_only=False)["state"]
    cfg = OmegaConf.load(os.path.join(src, "config.yaml"))

    t0 = time.time()
    os.makedirs(dst)
    for f in FILES:
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    shutil.copytree(os.path.join(src, "data"), os.path.join(dst, "data"))

    stop_at = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + a.hours * 3600))
    updates = int(state["updates"]) + int(cfg.dreamerv3.updates)
    cfg.logdir = dst
    cfg.dreamerv3.stop_at = stop_at
    cfg.dreamerv3.updates = updates
    OmegaConf.save(cfg, os.path.join(dst, "config.yaml"))
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "copied_from", "src": src,
           "updates": int(state["updates"]), "stage": state.get("stage"), "hours": a.hours,
           "stop_at": stop_at, "to_updates": updates}
    with open(os.path.join(dst, "metrics.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{dst}: copied from {src} at update {state['updates']:,} (stage {state.get('stage')}) "
          f"in {time.time() - t0:.0f} s; stop_at {stop_at}, updates at most {updates:,}")
    print(f"start: ./scripts/run_watched.sh {os.path.relpath(dst, ROOT)}")


if __name__ == "__main__":
    main()
