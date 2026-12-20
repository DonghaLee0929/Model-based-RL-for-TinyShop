# Sourced by the run scripts: moves to the project root and picks the project interpreter.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen
PY=.venv/bin/python
[ -x "$PY" ] || { echo "No .venv. Run ./scripts/setup_env.sh first." >&2; exit 1; }
