"""Watchdog for one training run: starts `python -m agent.train` and keeps it going.

  python scripts/watch_train.py --logdir results/main [key=value ...]
  ./scripts/run_watched.sh results/main [key=value ...]     (the same, detached from the terminal)

* Starts the run: new with the given overrides, or with --resume once the logdir has its
  config.yaml (the saved config is used then; a checkpoint, if any, is continued).
* Restarts it with --resume when it exits before finishing (crash, the low-memory stop) or
  when heartbeat.json shows no new update for --hang-minutes (a stuck process). The run's
  whole process group (learner, collector, simulators) gets SIGTERM, then SIGKILL.
* Waits 30 s before a restart, doubling up to 10 min while restarts make no progress, and
  gives up after --max-failures restarts in a row without progress.
* Ends when the run reports phase "done". SIGTERM to the watchdog stops the run and itself:
  kill $(cat <logdir>/watchdog.pid)
Log: <logdir>/watchdog.log (a status line every 10 min). The run's output: <logdir>/train.log.
Standard library only (no torch), so it stays small and independent of the run.
"""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--hang-minutes", type=float, default=25.0,
                    help="restart when no new update for this long (first compile ~4-7 min, validation ~2 min)")
    ap.add_argument("--check-seconds", type=float, default=30.0)
    ap.add_argument("--term-seconds", type=float, default=120.0, help="wait after SIGTERM before SIGKILL")
    ap.add_argument("--max-failures", type=int, default=20)
    ap.add_argument("--python", default=os.path.join(ROOT, ".venv", "bin", "python"))
    ap.add_argument("overrides", nargs="*", help="key=value for a new run (ignored on resume)")
    a = ap.parse_args()

    logdir = os.path.abspath(a.logdir)
    os.makedirs(logdir, exist_ok=True)
    lock = open(os.path.join(logdir, "watchdog.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"another watchdog is running on {logdir}")
    with open(os.path.join(logdir, "watchdog.pid"), "w") as f:
        f.write(str(os.getpid()))
    wlog = open(os.path.join(logdir, "watchdog.log"), "a", buffering=1, encoding="utf-8")

    def log(msg):
        wlog.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    stop_requested = []
    signal.signal(signal.SIGTERM, lambda *_: stop_requested.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop_requested.append(1))
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # survive the terminal closing

    def heartbeat():
        try:
            with open(os.path.join(logdir, "heartbeat.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def start():
        resume = os.path.exists(os.path.join(logdir, "config.yaml"))
        args = [a.python, "-m", "agent.train", "--logdir", logdir]
        args += ["--resume"] if resume else list(a.overrides)
        out = open(os.path.join(logdir, "train.log"), "a", encoding="utf-8")
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n")
        out.flush()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", QT_QPA_PLATFORM="offscreen", PYTHONUNBUFFERED="1")
        p = subprocess.Popen(args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True, env=env)
        out.close()
        log(f"started pid {p.pid} ({'resume' if resume else 'new run'})")
        return p

    def kill_group(p, why):
        log(f"stopping pid {p.pid}: {why}")
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=a.term_seconds)
        except subprocess.TimeoutExpired:
            log(f"pid {p.pid} still running {a.term_seconds:.0f} s after SIGTERM: SIGKILL")
        try:
            os.killpg(p.pid, signal.SIGKILL)  # the learner and anything left in its group
        except ProcessLookupError:
            pass
        p.wait()

    log(f"watchdog pid {os.getpid()} on {logdir}, hang limit {a.hang_minutes} min")
    failures, backoff = 0, 30.0
    while True:
        p = start()
        t_start = last_change = last_status = time.time()
        first = last = None  # updates in this process's first and latest training heartbeat
        hung = False
        while p.poll() is None:
            for _ in range(int(a.check_seconds)):
                if stop_requested or p.poll() is not None:
                    break
                time.sleep(1)
            if stop_requested:
                kill_group(p, "the watchdog was asked to stop")
                log("watchdog stopped; continue later with the same command")
                return
            now = time.time()
            hb = heartbeat()
            if hb and hb.get("pid") == p.pid:
                u = int(hb.get("updates", -1))
                if hb.get("phase") == "train" and first is None:
                    first = u
                if u != last:
                    last, last_change = u, now
            if now - last_change > a.hang_minutes * 60:
                kill_group(p, f"no new update for {a.hang_minutes:g} min (heartbeat {hb})")
                hung = True
                break
            if now - last_status >= 600:
                rate = (last - first) / (now - t_start) if first is not None and last is not None else 0.0
                log(f"running: update {last}, {rate:.2f} updates/s since this start, phase {hb and hb.get('phase')}")
                last_status = now
        rc = p.returncode
        try:
            os.killpg(p.pid, signal.SIGKILL)  # collector or simulators left behind
        except ProcessLookupError:
            pass
        hb = heartbeat()
        if not hung and rc == 0 and hb and hb.get("phase") == "done":
            log(f"training finished at update {hb.get('updates')}")
            return
        progressed = first is not None and last is not None and last > first
        failures = 0 if progressed else failures + 1
        backoff = 30.0 if progressed else min(600.0, backoff * 2)
        why = "stuck" if hung else f"exit code {rc}"
        if failures >= a.max_failures:
            log(f"{why}; {failures} restarts in a row without progress: giving up. See train.log")
            return
        log(f"{why} at update {last} (heartbeat {hb}); restarting with --resume in {backoff:.0f} s")
        for _ in range(int(backoff)):
            if stop_requested:
                log("watchdog stopped")
                return
            time.sleep(1)


if __name__ == "__main__":
    main()
