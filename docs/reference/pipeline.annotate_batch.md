# `pipeline.annotate_batch`

Source: [`pipeline/annotate_batch.py`](../../pipeline/annotate_batch.py)

annotate_batch.py
─────────────────
Run the annotation stages over many clips without the heavy side effects of
run_pipeline.py. Meant for annotating a whole collection on one machine.

Differences from run_pipeline.py:
  • No per-frame 4K preview PNGs (they cost about 9 MB per frame per stage).
  • Clips are scored but never moved to assets/videos/rejected/.
  • No transcription: only narrated clips should get a narration file.
  • Resumable per stage: a stage is skipped when its output already exists.
  • Shortest clips first, so results arrive early.

Outputs per clip are the same files run_pipeline.py writes:
  assets/processed/hand_pose/<clip>.json   (hand pose + segmentation + depth)
  assets/processed/arm_pose/<clip>.json
  assets/processed/masks/<clip>/, assets/processed/depth/<clip>/
  assets/processed/quality/<clip>_quality.json
  assets/processed/annotations/<clip>_full.json

Usage:
  python pipeline/annotate_batch.py                       # every clip in assets/videos
  python pipeline/annotate_batch.py --extra DataVedios    # also clips found only there
  python pipeline/annotate_batch.py --skip "Making tea"   # leave a clip out

## `frame_count(path: Path) -> int`

_No docstring; see source for behaviour._

## `load_hand_json(clip: str)`

_No docstring; see source for behaviour._

## `hand_done(clip: str) -> bool`

True when the hand pose JSON exists in the current schema.

## `layer_done(clip: str, key: str) -> bool`

_No docstring; see source for behaviour._

## `run(clips, status)`

_No docstring; see source for behaviour._

## `save_status(status)`

_No docstring; see source for behaviour._
