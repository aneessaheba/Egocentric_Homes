# `pipeline.segmentation`

Source: [`pipeline/segmentation.py`](../../pipeline/segmentation.py)

segmentation.py
───────────────
SAM2-based hand + active-object segmentation for egocentric household
activity videos.

Unlike the old SAM3 text-prompted version, this script never invents a
prompt out of thin air — every box fed to SAM2 is derived directly from
hand_pose.py's own detected wrist/keypoint data:

  • "hand" masks          — box-prompted from the tight bounding box around
                             that hand's 21 MediaPipe keypoints.
  • "active_object" masks — box-prompted from a DILATED version of the same
                             hand box (see OBJECT_BOX_SCALE below). The
                             object being manipulated is usually adjacent to
                             or partially occluded by the hand rather than
                             strictly inside its keypoint hull, so the object
                             prompt needs extra margin around the hand box.

Both hands are segmented independently when 2 are present in a frame, each
with its own hand + active-object pair.

Processes every PROCESS_EVERY_N-th frame with SAM2; copies (re-saves under
new filenames, not symlinks) the same mask arrays for the frames in between,
so every frame still has real PNG files on disk, never a fabricated value.

Outputs:
  • colored preview PNG per frame  →  assets/processed/segmented/<clip_name>/
  • binary mask PNGs per frame     →  assets/processed/masks/<clip_name>/
  • updated hand pose JSON         →  assets/processed/hand_pose/<clip_name>.json
    ("segmentation" block added to every frame entry)

Usage:
  python pipeline/segmentation.py assets/videos/WashingCup.mp4

## `load_sam2() -> SAM2ImagePredictor`

_No docstring; see source for behaviour._

## `clip_box(box, frame_w: int, frame_h: int) -> np.ndarray`

_No docstring; see source for behaviour._

## `hand_box_from_wrist(wrist: dict, frame_w: int, frame_h: int) -> np.ndarray`

Tight, padded bbox around one hand's 21 MediaPipe keypoints.

## `dilate_box(box: np.ndarray, scale: float, frame_w: int, frame_h: int) -> np.ndarray`

Expand `box` to `scale`x its own width/height, centered on the same point.

## `write_mask_png(mask_bool: np.ndarray, out_path: Path) -> tuple`

Save a boolean mask as a binary grayscale PNG (255=mask, 0=background).

## `mask_entry(category: str, label: str, mask_bool, mask_path: Path) -> dict`

Build one entry of the unified `segmentation.masks[]` list.

## `paint_mask(img: np.ndarray, mask: np.ndarray, color_bgr: tuple, alpha: float=1.0) -> np.ndarray`

Return a copy of img with mask pixels blended toward color_bgr.
