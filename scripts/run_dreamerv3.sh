#!/usr/bin/env bash
# Training (DreamerV3 schedule, agent/dreamerv3.py). Arguments after the first two are passed on
# (key=value settings, --resume).
#   ./scripts/run_dreamerv3.sh results/run 16
#   ./scripts/run_dreamerv3.sh results/run 16 dreamerv3.train_ratio=128
#   ./scripts/run_dreamerv3.sh results/run 16 --resume
set -euo pipefail
source "$(dirname "$0")/_py.sh"
LOGDIR="${1:-results/run_dreamerv3}"; PROCS="${2:-16}"; shift $(( $# < 2 ? $# : 2 ))
FLAGS=(); EXTRA=()
for a in "$@"; do if [ "$a" = "--resume" ]; then FLAGS+=("$a"); else EXTRA+=("$a"); fi; done
exec "$PY" -m agent.train --logdir "$LOGDIR" "${FLAGS[@]}" "collect.processes=$PROCS" "${EXTRA[@]}"
