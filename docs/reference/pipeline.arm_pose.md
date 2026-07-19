# `pipeline.arm_pose`

Source: [`pipeline/arm_pose.py`](../../pipeline/arm_pose.py)

arm_pose.py
───────────
Combined hand + arm tracking for egocentric (head-mounted) video.

  • Hand skeleton  — delegated to hand_pose.py's HandLandmarker (no second
                      detector instance; avoids running HandLandmarker twice)
  • YOLOv8 pose    — wrist → elbow arm segment (red = left, blue = right)

Stability features:
  • EMA smoothing            — exponential moving average on YOLO keypoint positions
  • Temporal buffer          — holds last known position for up to HOLD_FRAMES frames
                               when a keypoint disappears, preventing flickering

YOLO keypoints used (COCO format):
  7  = left  elbow
  8  = right elbow
  9  = left  wrist
  10 = right wrist

Usage:
  Test (saves 5 sample frames):
    python pipeline/arm_pose.py --test

  From pre-extracted frames:
    python pipeline/arm_pose.py --frames "assets/processed/frames/Cutting Banana"

  From video:
    python pipeline/arm_pose.py assets/videos/WashingCup.mp4

  From video + save output video:
    python pipeline/arm_pose.py assets/videos/WashingCup.mp4 --output-video

  Batch (all .mp4 files in a folder):
    python pipeline/arm_pose.py --batch assets/videos/

## class `KeypointSmoother`

EMA smoothing + temporal buffer for stable keypoint tracking.

### `KeypointSmoother.__init__(self, alpha=EMA_ALPHA, hold_frames=HOLD_FRAMES)`

_No docstring; see source for behaviour._

### `KeypointSmoother.update(self, key, pt)`

_No docstring; see source for behaviour._

### `KeypointSmoother.last(self, key)`

Return the last smoothed position for `key`, or None.

## `load_yolo()`

_No docstring; see source for behaviour._

## `is_valid_kp(pt)`

_No docstring; see source for behaviour._

## `draw_arm_dot(img, pt, color)`

_No docstring; see source for behaviour._

## `extract_arm_candidates(yolo_results)`

Return YOLO's two (wrist, elbow) keypoint pairs, unlabeled.

YOLO's own left/right assignment is not used here — for this top-down
egocentric view it flips between the person's actual left and right arm
from frame to frame, which is the main cause of the arm lines jumping
around. Side identity is resolved later in assign_arm_sides().

Keypoints below CONF_THRESHOLD are treated as not detected (None) so
low-confidence noise doesn't get fed into the smoother.

## `assign_arm_sides(candidates, mp_anchors, smoother)`

Match YOLO's two unlabeled (wrist, elbow) candidates to left/right identity.

Identity is inferred from wrist proximity to a trusted anchor:
MediaPipe's hand-landmark wrist (consistent left/right across frames),
falling back to the smoother's last known wrist position, and finally
to raw x-position (left hand appears on the left side of the frame).

## `draw_arm_segments(img, arm_kps)`

_No docstring; see source for behaviour._

## `process_frame(mp_detector, yolo_model, smoother, frame, width, height)`

_No docstring; see source for behaviour._

## `run_test()`

_No docstring; see source for behaviour._

## `process_frames_folder(frames_dir: str, fps: float=29.97)`

_No docstring; see source for behaviour._

## `process_video(video_path: str, output_video: bool=False, save_frames: bool=True)`

Track arms through a video.

save_frames=False skips the per-frame 4K preview PNGs (about 9 MB each),
which are debug output only. The dataset outputs are written either way.

## `_save_json(clip_name, total_frames, fps, width, height, frames_data)`

_No docstring; see source for behaviour._

## `_print_summary(clip_name, total_frames, elapsed, annotated_dir)`

_No docstring; see source for behaviour._

## `process_batch(folder: str, output_video: bool=False)`

Process all .mp4 files in a folder, skipping already-processed clips.

## `_stitch_video(annotated_dir, clip_name, fps, width, height)`

_No docstring; see source for behaviour._
