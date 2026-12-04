"""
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
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter

HAND_DIR = Path("assets/processed/hand_pose")
OUT_DIR = Path("assets/processed/sim")

PALM_KEYS = ("WRIST", "INDEX_MCP", "PINKY_MCP")

# Robot workspace box in the Panda base frame (metres): x forward, y left, z up.
# Sized so every corner is reachable with the gripper pointing straight down.
WS_CENTER = np.array([0.45, 0.00, 0.45])
WS_HALF = np.array([0.17, 0.25, 0.18])

# Thumb-index distance as a fraction of hand length (wrist to middle MCP).
PINCH_CLOSED, PINCH_OPEN = 0.25, 0.90


def find_hand(frame: dict, side: str):
    for h in (frame.get("hands") or {}).get("wrists") or []:
        if h["label"].lower() == side:
            return h
    return None


def patch_depth_m(depth_png: Path, px: float, py: float, radius: int, scale: float):
    """Median depth in metres over a square patch, ignoring empty pixels."""
    img = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED)
    if img is None:
        return np.nan
    h, w = img.shape[:2]
    x, y = int(round(px)), int(round(py))
    if not (0 <= x < w and 0 <= y < h):
        return np.nan
    patch = img[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    vals = patch[patch > 0]
    return float(np.median(vals)) / scale if vals.size else np.nan


def extract_track(clip: dict, side: str, radius: int, min_conf: float):
    """Per-frame palm pixel, palm depth (m) and pinch ratio. NaN where missing."""
    n = len(clip["frames"])
    depth = np.full(n, np.nan)
    pinch = np.full(n, np.nan)
    pix = np.full((n, 2), np.nan)

    for i, fr in enumerate(clip["frames"]):
        hand = find_hand(fr, side)
        if hand is None or hand["confidence"] < min_conf or not fr.get("depth"):
            continue
        kp = hand["keypoints"]
        px = np.mean([kp[k]["px"] for k in PALM_KEYS])
        py = np.mean([kp[k]["py"] for k in PALM_KEYS])
        z = patch_depth_m(Path(fr["depth"]["depth_path"]), px, py, radius,
                          fr["depth"]["depth_scale"])
        if not np.isfinite(z):
            continue
        depth[i] = z
        pix[i] = [px, py]

        p = lambda k: np.array([kp[k]["px"], kp[k]["py"]], dtype=float)
        hand_len = np.linalg.norm(p("MIDDLE_MCP") - p("WRIST"))
        if hand_len > 1:
            pinch[i] = np.linalg.norm(p("THUMB_TIP") - p("INDEX_TIP")) / hand_len
    return pix, depth, pinch


def unproject(pix: np.ndarray, depth: np.ndarray, width: int, height: int, hfov_deg: float):
    """Pinhole unprojection to the camera frame (x right, y down, z forward)."""
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.column_stack([(pix[:, 0] - width / 2) * depth / f,
                            (pix[:, 1] - height / 2) * depth / f, depth])


def clean(series: np.ndarray, mad_k: float = 4.0, med_win: int = 5, sg_win: int = 15):
    """Drop spikes, interpolate gaps, smooth. Works column-wise on (N, D)."""
    x = np.array(series, dtype=float).reshape(len(series), -1)
    t = np.arange(len(x))
    for d in range(x.shape[1]):
        col = x[:, d]
        ok = np.isfinite(col)
        # Spike = far from a local median, measured in robust (MAD) units.
        filled = np.interp(t, t[ok], col[ok])
        local = medfilt(filled, 31)
        resid = filled - local
        mad = np.median(np.abs(resid[ok])) + 1e-9
        ok &= np.abs(resid) < mad_k * 1.4826 * mad
        col = np.interp(t, t[ok], col[ok])
        col = medfilt(col, med_win)
        x[:, d] = savgol_filter(col, sg_win, 3)
    return x.reshape(np.shape(series))


def camera_to_robot(pos_cam: np.ndarray, pitch_deg: float, scale):
    """Rotate camera-frame points into the robot base frame and fit the workspace.

    scale=None picks the largest uniform scale (at most 1) that puts the
    1st-99th percentile of the motion inside the workspace box.
    """
    # Level camera: robot x = cam z (forward), y = -cam x (left), z = -cam y (up).
    level = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    a = np.radians(pitch_deg)  # camera looking down by `pitch_deg`
    pitch = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    p = pos_cam @ (pitch @ level).T
    p = p - np.median(p, axis=0)
    if scale is None:
        reach = np.percentile(np.abs(p), 99, axis=0)
        scale = float(min(1.0, np.min(WS_HALF / reach)))
    p = p * scale + WS_CENTER
    clipped = np.any(np.abs(p - WS_CENTER) > WS_HALF, axis=1)
    return np.clip(p, WS_CENTER - WS_HALF, WS_CENTER + WS_HALF), clipped, scale


def retarget(clip_name: str, side: str = "right", hfov_deg: float = 90.0,
             pitch_deg: float = 40.0, scale=None, radius: int = 12,
             min_conf: float = 0.5, refresh: bool = False):
    clip = json.loads((HAND_DIR / f"{clip_name}.json").read_text())
    # Reading the depth PNGs dominates the runtime, so the raw track is cached.
    cache = OUT_DIR / f"{clip_name}_{side}_raw.npz"
    if cache.exists() and not refresh:
        raw = np.load(cache)
        pix, depth, pinch = raw["pix"], raw["depth"], raw["pinch"]
    else:
        pix, depth, pinch = extract_track(clip, side, radius, min_conf)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, pix=pix, depth=depth, pinch=pinch)
    valid = np.isfinite(depth)
    if valid.sum() < 30:
        raise SystemExit(f"Only {valid.sum()} usable frames for the {side} hand.")

    w, h = clip["resolution"]["width"], clip["resolution"]["height"]
    pos_cam = unproject(clean(pix, sg_win=9), clean(depth, sg_win=31), w, h, hfov_deg)
    ee_pos, clipped, scale = camera_to_robot(pos_cam, pitch_deg, scale)
    pinch_s = clean(pinch, sg_win=9)
    grip = np.clip((pinch_s - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED), 0, 1)

    stats = {
        "clip": clip_name, "hand": side, "frames": int(len(valid)),
        "frames_with_hand_and_depth": int(valid.sum()),
        "coverage_pct": round(100 * valid.mean(), 1),
        "clipped_to_workspace_pct": round(100 * clipped.mean(), 1),
        "median_raw_depth_m": round(float(np.nanmedian(depth)), 3),
        "path_length_m": round(float(np.linalg.norm(np.diff(ee_pos, axis=0), axis=1).sum()), 3),
        "extent_m": np.round(np.ptp(ee_pos, axis=0), 3).tolist(),
        "assumptions": {"hfov_deg": hfov_deg, "camera_pitch_deg": pitch_deg,
                        "scale": round(scale, 3), "static_camera": True},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{clip_name}_{side}_traj.npz"
    np.savez_compressed(
        out, t=np.arange(len(valid)) / clip["fps"], fps=clip["fps"],
        ee_pos=ee_pos, gripper=grip, valid=valid, palm_px=pix,
        depth_raw=depth, stats=json.dumps(stats))
    return out, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retarget a tracked hand to a robot end-effector trajectory.")
    ap.add_argument("clip", help="Clip name, e.g. WashingCup")
    ap.add_argument("--hand", default="right", choices=["left", "right"])
    ap.add_argument("--hfov", type=float, default=90.0, help="Assumed horizontal field of view (deg)")
    ap.add_argument("--pitch", type=float, default=40.0, help="Assumed downward camera pitch (deg)")
    ap.add_argument("--scale", type=float, default=None,
                    help="Human-to-robot motion scale (default: fit the workspace)")
    ap.add_argument("--refresh", action="store_true", help="Re-read depth instead of using the cache")
    args = ap.parse_args()
    path, stats = retarget(args.clip, args.hand, args.hfov, args.pitch, args.scale,
                           refresh=args.refresh)
    print(json.dumps(stats, indent=2))
    print(f"Saved {path}")
