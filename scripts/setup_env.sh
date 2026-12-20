#!/usr/bin/env bash
# Builds .venv on top of the shared environment (~/venvs/ml: torch, numpy, scipy, pandas, matplotlib).
# Only the packages that environment lacks are installed here; the shared one is not changed.
#   ./scripts/setup_env.sh            (BASE=~/venvs/hfsp ./scripts/setup_env.sh to use another base)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${BASE:-$HOME/venvs/ml}"
uv venv .venv --python "$BASE/bin/python" --allow-existing -q
SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
"$BASE/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' > "$SITE/_base.pth"
# tensordict without its dependencies, so that torch and numpy are not downloaded again
uv pip install -q --python .venv/bin/python --no-deps tensordict==0.15.7
uv pip install -q --python .venv/bin/python PyQt5==5.15.11 pyzmq omegaconf==2.4.0 pyvers==0.2.3 \
    orjson cloudpickle importlib_metadata tensorboard openpyxl==3.1.5
# drop anything pulled in as a dependency that the shared environment already has
base_pkgs="$(uv pip list -q --python "$BASE/bin/python" --format freeze | cut -d= -f1 | tr 'A-Z_' 'a-z-' | sort)"
here_pkgs="$(uv pip list -q --python .venv/bin/python --format freeze | cut -d= -f1 | tr 'A-Z_' 'a-z-' | sort)"
dup="$(comm -12 <(echo "$base_pkgs") <(echo "$here_pkgs") || true)"
if [ -n "$dup" ]; then uv pip uninstall -q --python .venv/bin/python $dup; fi
.venv/bin/python -c 'import torch, numpy, tensordict; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "| numpy", numpy.__version__, "| tensordict", tensordict.__version__)'
