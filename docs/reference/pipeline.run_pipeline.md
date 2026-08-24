# `pipeline.run_pipeline`

Source: [`pipeline/run_pipeline.py`](../../pipeline/run_pipeline.py)

run_pipeline.py
───────────────
Master script that runs the full HomeHands dataset pipeline on every video.

For each .mp4 in assets/videos/ it runs, in order:
  1. hand_pose.py     — detect hands, save keypoint JSON + annotated frames
  2. arm_pose.py      — YOLOv8 wrist→elbow arm tracking
  3. segmentation.py  — SAM2.1 box-prompted hand + active-object masks
  4. depth.py         — Depth-Anything-V2 metric depth per frame
  5. transcribe.py    — local Whisper audio transcription + subtitle burning
  6. quality_gate.py  — score the clip; move it to assets/videos/rejected/
                         if it scores below 60 (never deleted)

Then it combines all outputs into one final annotation JSON per clip:
  assets/processed/annotations/[clip_name]_full.json

Usage:
  python pipeline/run_pipeline.py              # process all videos
  python pipeline/run_pipeline.py --resume     # skip clips that already have a _full.json

## `load_clip_metadata() -> dict`

Load assets/clip_metadata.csv into a dict keyed by filename stem.

Columns: filename, activity_category, activity_label, participant_id,
         home_id, room, camera_model.

Returns {} if the CSV doesn't exist — callers must handle missing
metadata explicitly (null fields + a printed warning), not guess.

## `find_narration_id_for_frame(timestamp_sec: float, narrations: list)`

Given a frame's timestamp and the list of narration segments,
return the id of the narration segment that was being spoken at that
moment, or None if no segment covers this timestamp.

A narration covers a frame if:
  segment["start"] <= timestamp_sec < segment["end"]

## `clip_id_from_index(index: int) -> str`

Create a short dataset ID string for a clip.
index 0 → "HH_001"
index 1 → "HH_002"
etc.

"HH" stands for HomeHands.
zfill(3) pads the number with leading zeros to three digits.

## `run_module(name: str, func, video_path: Path) -> bool`

Run a single pipeline function (hand_pose, segmentation, or transcribe)
on one video, catch any errors, and print a status line.

Returns True if the module succeeded, False if it raised an exception.

Parameters:
  name       — human-readable module name for the status line, e.g. "Hand pose"
  func       — the process_video function to call, e.g. hand_pose.process_video
  video_path — Path object pointing to the .mp4 file

## `build_annotation(video_path: Path, clip_index: int, clip_metadata: dict) -> dict | None`

Load the hand pose, arm pose, and narration JSON for one clip, merge them
together under the unified schema, and return the combined annotation dict.

Returns None if the required input files are missing.

Key rule: every frame gets the same key set every time — "hands", "arm",
"segmentation", "depth", "narration_id" — defaulting to null/empty rather
than being omitted when a given modality wasn't run for this clip.

## `main(resume: bool=False)`

Entry point — discovers all videos, runs the three pipeline modules on each,
merges outputs into final annotations, and prints the summary.

resume=True skips any clip that already has a _full.json in ANNOTATIONS_DIR,
so a crashed run can be continued without re-processing finished clips.
