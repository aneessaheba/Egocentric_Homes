# `pipeline.hand_pose`

Source: [`pipeline/hand_pose.py`](../../pipeline/hand_pose.py)

hand_pose.py
────────────
Full 21-point hand tracking using MediaPipe HandLandmarker (Tasks API).

Detects up to 2 hands per frame and draws all 21 landmarks:
  - WRIST (landmark 0) — base of palm
  - 4 landmarks per finger × 5 fingers = 20 finger joints
  - Connecting lines between joints forming the full hand skeleton

Left hand = red,  Right hand = blue.

Usage:
  From pre-extracted frames:
    python pipeline/hand_pose.py --frames "assets/processed/frames/Cutting Banana"

  From video:
    python pipeline/hand_pose.py assets/videos/WashingCup.mp4

  Quick test (saves 5 sample frames):
    python pipeline/hand_pose.py --test

## `load_detector()`

Create and return the MediaPipe HandLandmarker detector.

## `process_frame(detector, frame: np.ndarray, width: int, height: int) -> tuple`

Detect hands in one frame and draw a dot at each wrist.

Returns:
  annotated  — BGR image with wrist dots drawn
  wrist_data — list of dicts, one per detected hand:
               {"label": "Left"|"Right", "confidence": float,
                "px": int, "py": int}

## `run_test()`

Process 100 frames and save 5 sample PNGs to check quality.

## `process_frames(frames_dir: str, fps: float=29.97)`

Read pre-extracted frames, detect wrists, save annotated PNGs + JSON.

## `stitch_handpose_video(annotated_dir: Path, clip_name: str, fps: float, width: int, height: int)`

Stitch annotated PNGs into a handpose video.

## `process_video(video_path: str, output_video: bool=False, save_frames: bool=True)`

Read directly from video file and process every frame.

save_frames=False skips the per-frame 4K preview PNGs (about 9 MB each),
which are debug output only. The dataset outputs are written either way.
