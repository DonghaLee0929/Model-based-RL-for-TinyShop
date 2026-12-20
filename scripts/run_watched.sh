#!/usr/bin/env bash
# Training under the watchdog (scripts/watch_train.py), detached from the terminal, so closing
# the terminal or the editor does not stop it.
#   ./scripts/run_watched.sh results/main [key=value ...]
# Logs: <logdir>/watchdog.log, <logdir>/train.log. Stop: kill $(cat <logdir>/watchdog.pid)
source "$(dirname "${BASH_SOURCE[0]}")/_py.sh"
LOGDIR="${1:?usage: run_watched.sh <logdir> [key=value ...]}"; shift
mkdir -p "$LOGDIR"
setsid nohup "$PY" scripts/watch_train.py --logdir "$LOGDIR" "$@" > "$LOGDIR/watchdog.out" 2>&1 < /dev/null &
echo "watchdog pid $! on $LOGDIR"
echo "  progress: tail -f $LOGDIR/train.log    watchdog: cat $LOGDIR/watchdog.log"
echo "  stop:     kill \$(cat $LOGDIR/watchdog.pid)"
