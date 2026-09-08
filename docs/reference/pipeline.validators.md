# `pipeline.validators`

Source: [`pipeline/validators.py`](../../pipeline/validators.py)

validators.py — Input validation helpers for the HomeHands pipeline.

Each function raises ValueError with a descriptive message on bad input.

## `validate_video_path(path: Union[str, Path]) -> Path`

Ensure path points to an existing, supported video file.
