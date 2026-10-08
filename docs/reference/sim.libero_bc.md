# `sim.libero_bc`

Source: [`sim/libero_bc.py`](../../sim/libero_bc.py)

libero_bc.py
────────────
A small image-based, language-conditioned behaviour cloning policy for the
LIBERO-Spatial benchmark, used as the baseline against pretrained SmolVLA.

  prepare   Download the LIBERO-Spatial demonstrations (432 episodes from the
            HuggingFaceVLA/libero dataset) and cache them at 128x128.
  train     ResNet-18 on two cameras + robot state + frozen MiniLM instruction
            embedding -> the next 10 actions.
  eval      Closed-loop rollouts in LIBERO: 10 tasks x N episodes from the
            benchmark's fixed initial states, 280-step limit.

Runs in the separate LIBERO environment (see sim/setup_libero.sh), not the
main pipeline environment.

Usage:
  python sim/libero_bc.py prepare
  python sim/libero_bc.py train --epochs 15
  python sim/libero_bc.py eval --episodes 10

## `suite_tasks()`

_No docstring; see source for behaviour._

## `embed(texts)`

_No docstring; see source for behaviour._

## `prepare()`

_No docstring; see source for behaviour._

## class `ImageBC(nn.Module)`

_No docstring; see source for behaviour._

### `ImageBC.__init__(self)`

_No docstring; see source for behaviour._

### `ImageBC.forward(self, images, state, lang)`

images: (B, 2, H, W, 3) uint8; state: (B, 8) normalised; lang: (B, 384).

## `random_shift(images, pad=8)`

Random translation by up to `pad` pixels, the standard image-BC augmentation.

## `train(epochs: int, batch: int, seed: int)`

_No docstring; see source for behaviour._

## `quat_to_axis_angle(q)`

Same conversion LeRobot applies to LIBERO's end-effector quaternion (x, y, z, w).

## `evaluate(episodes: int, tasks)`

_No docstring; see source for behaviour._
