# `sim.replay`

Source: [`sim/replay.py`](../../sim/replay.py)

replay.py
─────────
Track a retargeted hand trajectory with a simulated Franka Panda in MuJoCo.

The arm is driven closed-loop: every control step reads the simulated joint
state, solves damped least-squares differential inverse kinematics toward the
current end-effector target, and sends joint position commands to the Panda's
actuators. The gripper follows the human pinch signal.

Outputs (assets/processed/sim/):
  <clip>_<hand>_rollout.npz    states and actions per control step
  <clip>_<hand>_report.json    tracking error and limit statistics
  <clip>_<hand>_sim.mp4        source video and simulation side by side (--video)

Setup (once):
  bash sim/setup_assets.sh     # fetches the Panda model from MuJoCo Menagerie

Usage:
  python sim/retarget.py WashingCup --hand right
  python sim/replay.py   WashingCup --hand right --video

## `build_model()`

Panda + table + cup + a marker showing the current target.

## class `DiffIK`

Damped least-squares differential IK with a null-space pull toward home.

### `DiffIK.__init__(self, model)`

_No docstring; see source for behaviour._

### `DiffIK.step(self, data, target_pos, target_vel, target_quat, dt)`

_No docstring; see source for behaviour._

## `side_by_side(source, sim_rgb, palm_px, src_size, label)`

Source frame (with the tracked palm marked) next to the simulation frame.

## `compress(path: Path)`

Re-encode to H.264 if ffmpeg is installed; OpenCV's mp4v files are huge.

## `replay(clip: str, hand: str='right', video: bool=False)`

_No docstring; see source for behaviour._
