# `pipeline.validators`

Source: [`pipeline/validators.py`](../../pipeline/validators.py)

validators.py — Input validation helpers for the HomeHands pipeline.

Each function raises ValueError with a descriptive message on bad input.

## `validate_video_path(path: Union[str, Path]) -> Path`

Ensure path points to an existing, supported video file.

## `validate_video_dir(path: Union[str, Path]) -> Path`

Ensure path is a directory containing at least one .mp4 file.

## `validate_score(value: float, lo: float=0.0, hi: float=100.0, name: str='score') -> float`

_No docstring; see source for behaviour._

## `validate_confidence(value: float, name: str='confidence') -> float`

_No docstring; see source for behaviour._

## `validate_fps(fps: float) -> float`

_No docstring; see source for behaviour._

## `validate_resolution(width: int, height: int)`

_No docstring; see source for behaviour._

## `validate_duration(seconds: float, min_sec: float=1.0, max_sec: float=300.0) -> float`

_No docstring; see source for behaviour._

## `validate_language(code: str) -> str`

_No docstring; see source for behaviour._

## `validate_clip_name(name: str) -> str`

_No docstring; see source for behaviour._

## `validate_model_path(path: Union[str, Path]) -> Path`

_No docstring; see source for behaviour._

## `validate_output_dir(path: Union[str, Path]) -> Path`

_No docstring; see source for behaviour._

## `validate_quality_weights(weights: dict) -> dict`

_No docstring; see source for behaviour._

## `validate_batch_size(n: int) -> int`

_No docstring; see source for behaviour._
