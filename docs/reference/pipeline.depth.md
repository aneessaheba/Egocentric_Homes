# `pipeline.depth`

Source: [`pipeline/depth.py`](../../pipeline/depth.py)

depth.py
────────
Per-frame metric depth estimation for egocentric household activity videos,
using Depth-Anything-V2-Metric-Indoor-Small (Hypersim fine-tune) via
Hugging Face `transformers`.

This is the metric-depth variant, not the plain relative-depth model — it
outputs real depth in meters (fine-tuned on indoor scenes), so the dataset's
public "Avg Depth (m)" stat is an actual measured quantity rather than an
unscaled relative value.

Inference runs on a downscaled copy of each frame (fixed width, aspect
ratio preserved) for speed, then the predicted depth map is resized back up
to the frame's native resolution before saving — this is the standard
upsample-back-to-input-res convention used by every published monocular
depth pipeline; it does not add real sub-pixel precision, just makes the
depth map directly pixel-aligned with the RGB frame (and with segmentation
masks from segmentation.py) for downstream lookups.

Saved as 16-bit grayscale PNGs, depth in millimeters (matches the project's
already-public "16-bit / PNG" depth format claim): meters = pixel_value / 1000.

No colorized preview is written here — at native 4K resolution a per-frame
preview cost ~3.5GB/clip for a debug visualization that isn't referenced
anywhere in the schema. Use depth_preview.py to spot-check a clip on demand
instead of paying that cost permanently for every frame of every clip.

Outputs:
  • 16-bit depth PNG per frame    →  assets/processed/depth/<clip_name>/
  • updated hand pose JSON         →  assets/processed/hand_pose/<clip_name>.json
    ("depth" block added to every frame entry)

Usage:
  python pipeline/depth.py assets/videos/WashingCup.mp4

## `load_depth_model()`

_No docstring; see source for behaviour._

## `estimate_depth_meters(pipe, frame_bgr: np.ndarray) -> np.ndarray`

Run the depth model on a downscaled copy of frame_bgr, return a
float32 depth map (meters) resized back to the frame's native resolution.

## `write_depth_png(depth_m: np.ndarray, out_path: Path) -> None`

_No docstring; see source for behaviour._

## `colorize_depth(depth_m: np.ndarray) -> np.ndarray`

Normalize a depth map to 0-255 and apply a colormap, for visual QA only.

## `depth_entry(depth_m: np.ndarray, depth_path: Path) -> dict`

_No docstring; see source for behaviour._

## `process_video(video_path_str: str, output_video: bool=False)`

_No docstring; see source for behaviour._
