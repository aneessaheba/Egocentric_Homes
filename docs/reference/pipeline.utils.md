# `pipeline.utils`

Source: [`pipeline/utils.py`](../../pipeline/utils.py)

utils.py
────────
Shared utility functions used across the HomeHands pipeline.

Covers: JSON I/O, video metadata, directory setup, and progress printing.

## `load_json(path: Path) -> dict | list | None`

Load a JSON file and return its contents, or None if the file doesn't exist.

## `save_json(data: dict | list, path: Path, indent: int=2)`

Write data to a JSON file, creating parent directories as needed.

## `video_info(video_path: Path) -> dict`

Return basic metadata for a video file without decoding any frames.

Returns:
    {
      "width": int, "height": int,
      "fps": float, "total_frames": int,
      "duration_sec": float
    }

## `ensure_dirs(*paths: Path)`

Create one or more directories (and any missing parents) if they don't exist.

## class `Timer`

Simple wall-clock timer.

### `Timer.__init__(self)`

_No docstring; see source for behaviour._

### `Timer.elapsed(self) -> float`

_No docstring; see source for behaviour._

### `Timer.elapsed_str(self) -> str`

_No docstring; see source for behaviour._

## `print_progress(frame_id: int, total: int, timer: Timer, every: int=100)`

Print a progress line every `every` frames.

## `print_header(title: str, width: int=60)`

_No docstring; see source for behaviour._

## `print_done(label: str, timer: Timer)`

_No docstring; see source for behaviour._
