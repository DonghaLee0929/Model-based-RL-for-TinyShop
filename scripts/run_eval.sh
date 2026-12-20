#!/usr/bin/env bash
# HW2-condition evaluation (seed 42, 101 daily batches) + world-model checks.
#   ./scripts/run_eval.sh results/run --rules
#   ./scripts/run_eval.sh results/run --ckpt latest.pt
set -euo pipefail
source "$(dirname "$0")/_py.sh"
LOGDIR="${1:-results/run}"; shift $(( $# < 1 ? $# : 1 ))
exec "$PY" -m agent.evaluate --logdir "$LOGDIR" "$@"
