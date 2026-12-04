#!/usr/bin/env bash
# Separate environment for the LIBERO benchmark (LeRobot + LIBERO + SmolVLA).
# Kept apart from the pipeline environment because LeRobot pins its own
# torch / numpy / mujoco versions. LIBERO is officially Linux-only; this
# setup was run on macOS (Apple Silicon) with Python 3.11.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3.11}"
[ -d third_party/libero_env ] || "$PY" -m venv third_party/libero_env
source third_party/libero_env/bin/activate
pip install -q -U pip
pip install -q "lerobot[smolvla]==0.4.4" hf-libero==0.1.5
# LIBERO asks an interactive question on first import; answer it and keep
# its config inside this repo rather than in the home directory.
export LIBERO_CONFIG_PATH="$(pwd)/third_party/libero_cfg"
[ -f "$LIBERO_CONFIG_PATH/config.yaml" ] || echo N | python -c "import libero.libero" >/dev/null
echo "Ready. Before running, in each shell:"
echo "  source sim/third_party/libero_env/bin/activate"
echo "  export LIBERO_CONFIG_PATH=$LIBERO_CONFIG_PATH"
