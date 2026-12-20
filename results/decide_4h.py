"""The 4-hour check of results/r1_main, run detached so it does not depend on an editor session.

Waits for the validation at 110,000 updates (or 2026-12-18 03:25), then decides:
  keep   : best validation tardy_all <= 100.7 (the weakest rule, WS default, on the same seeds),
           or the best fell by 10% or more over the last three validations (about an hour);
  switch : otherwise. r1_main is stopped (latest.pt and best.pt stay), then two runs follow
           ONE AFTER THE OTHER, never at the same time, splitting the time until 08:45:
             results/r2_tardy  : env.reward_mode=tardy
             results/r3_nodisc : shop.time_scale=14400 (discount time constant 10 days)
Log: results/decision_4h.log."""
import json
import os
import signal
import subprocess
import sys
import time

ROOT = "/home/msslab10/projects/IE532_Term_Project"
MAIN = os.path.join(ROOT, "results/r1_main")
LOG = os.path.join(ROOT, "results/decision_4h.log")
PY = os.path.join(ROOT, ".venv/bin/python")
DEADLINE = time.mktime(time.strptime("2026-12-18 03:25", "%Y-%m-%d %H:%M"))
END = time.mktime(time.strptime("2026-12-18 08:45", "%Y-%m-%d %H:%M"))
CHECK_AT, WS_DEFAULT, MIN_GAIN = 110000, 100.7, 0.10


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def validations():
    out = []
    with open(os.path.join(MAIN, "metrics.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "validation":
                out.append(r)
    return out


def watchdog_pid(logdir):
    try:
        return int(open(os.path.join(logdir, "watchdog.pid")).read())
    except (OSError, ValueError):
        return None


def wait_ended(logdir, wd_pid):
    """Until the watchdog and every process of the learner's group are gone."""
    hb = read_json(os.path.join(logdir, "heartbeat.json")) or {}
    learner = hb.get("pid")
    for _ in range(1200):
        if not alive(wd_pid) and not (learner and group_alive(learner)):
            return True
        time.sleep(1)
    if learner and group_alive(learner):
        os.killpg(learner, signal.SIGKILL)
        time.sleep(5)
    return not alive(wd_pid) and not (learner and group_alive(learner))


def run(name, overrides, stop_at):
    logdir = os.path.join(ROOT, "results", name)
    os.makedirs(logdir, exist_ok=True)
    log(f"start {name} {overrides} until {stop_at}")
    with open(os.path.join(logdir, "watchdog.out"), "a") as out:
        p = subprocess.Popen([PY, "scripts/watch_train.py", "--logdir", logdir, *overrides,
                              f"dreamerv3.stop_at='{stop_at}'"], cwd=ROOT, stdout=out,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        p.wait()
    ok = wait_ended(logdir, p.pid)
    hb = read_json(os.path.join(logdir, "heartbeat.json")) or {}
    log(f"{name} ended: watchdog rc {p.returncode}, phase {hb.get('phase')}, updates {hb.get('updates')}, "
        f"all processes gone: {ok}")
    return ok


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    log(f"waiting for the validation at {CHECK_AT:,} updates (latest 03:25)")
    while time.time() < DEADLINE:
        if any(v["updates"] >= CHECK_AT for v in validations()):
            break
        time.sleep(30)
    vals = validations()
    if not vals:
        log("no validation at all: switch")
        best_now, best_before = float("inf"), float("inf")
    else:
        last = vals[-1]["updates"]
        best_now = min(v["tardy_all"] for v in vals)
        before = [v["tardy_all"] for v in vals if v["updates"] <= last - 30000]
        best_before = min(before) if before else float("inf")
        for v in vals:
            log(f"  validation {v['updates']:>7,}: tardy_all {v['tardy_all']:.2f} open jobs {v['wip_end']:.0f}")
    gain = (best_before - best_now) / best_before if best_before not in (0, float("inf")) else 1.0
    keep = best_now <= WS_DEFAULT or gain >= MIN_GAIN
    log(f"best now {best_now:.2f}, best three validations ago {best_before:.2f}, gain {gain:.1%}: "
        + ("KEEP r1_main" if keep else "SWITCH"))
    if keep:
        return

    wd = watchdog_pid(MAIN)
    if wd and alive(wd):
        os.kill(wd, signal.SIGTERM)
        log(f"sent SIGTERM to the r1_main watchdog {wd}")
    if not wait_ended(MAIN, wd):
        log("r1_main did not end; not starting anything")
        return
    log("r1_main stopped")

    start = time.time()
    mid = time.strftime("%Y-%m-%d %H:%M", time.localtime(start + (END - start) / 2))
    end = time.strftime("%Y-%m-%d %H:%M", time.localtime(END))
    if run("r2_tardy", ["env.reward_mode=tardy"], mid):
        run("r3_nodisc", ["shop.time_scale=14400"], end)
    else:
        log("r2_tardy left processes behind; r3_nodisc not started")
    log("done")


if __name__ == "__main__":
    sys.exit(main())
