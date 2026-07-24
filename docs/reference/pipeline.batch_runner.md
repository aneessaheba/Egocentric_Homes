# `pipeline.batch_runner`

Source: [`pipeline/batch_runner.py`](../../pipeline/batch_runner.py)

batch_runner.py — Parallel batch processing for the HomeHands pipeline.

Wraps individual stage scripts in a concurrent.futures executor.

Usage:
  python pipeline/batch_runner.py assets/videos/ --workers 2
  python pipeline/batch_runner.py assets/videos/ --resume

## `collect_clips(videos_dir: Path, resume: bool=False) -> list`

Return sorted list of .mp4 clips to process, skipping done clips if resume.

## `process_clip(clip: Path) -> tuple`

Process a single clip; return (name, success, message).
