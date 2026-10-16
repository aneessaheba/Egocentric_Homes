# `sim.retarget`

Source: [`sim/retarget.py`](../../sim/retarget.py)

retarget.py
───────────
Turn one hand from an annotated egocentric clip into a robot end-effector
trajectory: a 3D position target and a gripper opening for every frame.

Steps:
  1. Palm centre in pixels   — mean of WRIST, INDEX_MCP, PINKY_MCP.
  2. Metric depth at the palm — median of a patch in the clip's depth PNG.
  3. Unproject to the camera frame with a pinhole model.
  4. Reject outliers, fill gaps, smooth. Depth is smoothed over about one
     second because per-frame monocular depth flickers by several cm.
  5. Rotate into the robot base frame and scale into the arm's workspace.
  6. Gripper opening from the thumb-tip to index-tip distance.

Assumptions (all are CLI flags, none are measured):
  • The camera is treated as static. The clips have no camera pose, so head
    motion is folded into the hand trajectory.
  • Intrinsics are a pinhole with a guessed horizontal field of view.
  • The head camera is pitched down by a guessed angle.
  • Monocular depth has no reliable absolute scale (it puts the hand at
    about 1.1 m from a head camera), so motion is rescaled to fit the
    workspace. The result keeps the shape of the motion, not its true size.
  • Only position and gripper are retargeted. Hand orientation is not.

Input:   assets/processed/hand_pose/<clip>.json  (unified schema with "depth")
Output:  assets/processed/sim/<clip>_<hand>_traj.npz

Usage:
  python sim/retarget.py WashingCup --hand right

## `find_hand(frame: dict, side: str)`

_No docstring; see source for behaviour._

## `patch_depth_m(depth_png: Path, px: float, py: float, radius: int, scale: float)`

Median depth in metres over a square patch, ignoring empty pixels.

## `extract_track(clip: dict, side: str, radius: int, min_conf: float)`

Per-frame palm pixel, palm depth (m) and pinch ratio. NaN where missing.

## `unproject(pix: np.ndarray, depth: np.ndarray, width: int, height: int, hfov_deg: float)`

Pinhole unprojection to the camera frame (x right, y down, z forward).

## `clean(series: np.ndarray, mad_k: float=4.0, med_win: int=5, sg_win: int=15)`

Drop spikes, interpolate gaps, smooth. Works column-wise on (N, D).

## `camera_to_robot(pos_cam: np.ndarray, pitch_deg: float, scale)`

Rotate camera-frame points into the robot base frame and fit the workspace.

scale=None picks the largest uniform scale (at most 1) that puts the
1st-99th percentile of the motion inside the workspace box.

## `retarget(clip_name: str, side: str='right', hfov_deg: float=90.0, pitch_deg: float=40.0, scale=None, radius: int=12, min_conf: float=0.5, refresh: bool=False)`

_No docstring; see source for behaviour._
