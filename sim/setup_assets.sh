#!/usr/bin/env bash
# Fetch the Franka Panda model from MuJoCo Menagerie (Apache 2.0) into sim/third_party/.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party && cd third_party
if [ ! -d mujoco_menagerie ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
  git -C mujoco_menagerie sparse-checkout set franka_emika_panda
fi
echo "Panda model ready: $(pwd)/mujoco_menagerie/franka_emika_panda/panda.xml"
