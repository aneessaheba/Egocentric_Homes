# `pipeline.exporter`

Source: [`pipeline/exporter.py`](../../pipeline/exporter.py)

exporter.py — Export pipeline annotations to multiple formats.

Supports JSON (default), flat CSV, and COCO-style JSON.

## `_ensure(path: Path) -> Path`

_No docstring; see source for behaviour._

## `to_json(data, path: Path, indent: int=2) -> Path`

Write annotation data to a JSON file.

## `to_csv(frames: list, path: Path) -> Path`

Flatten per-frame annotations to a CSV (one row per frame).

## `to_coco(frames: list, clip_name: str, path: Path, category: str='hand_interaction') -> Path`

Export to a minimal COCO-compatible JSON structure.

## `summary_stats(frames: list) -> dict`

Return aggregate statistics over the annotation frames.
