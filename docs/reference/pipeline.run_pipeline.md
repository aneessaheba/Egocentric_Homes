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
