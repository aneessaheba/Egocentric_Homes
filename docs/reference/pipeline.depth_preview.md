# `pipeline.depth_preview`

Source: [`pipeline/depth_preview.py`](../../pipeline/depth_preview.py)

depth_preview.py
─────────────────
On-demand colorized depth visualization for spot-checking a clip.

depth.py intentionally does not save a colorized preview for every frame of
every clip — at native 4K resolution that cost ~3.5GB/clip for a debug
visualization with no schema role (see depth.py's docstring). Use this
script instead whenever you actually want to look at a clip's depth quality:
it runs the same model on just the frames you ask for and saves a colorized
PNG for each, without touching the real pipeline outputs.

Usage:
  python pipeline/depth_preview.py assets/videos/WashingCup.mp4 --frames 0 150 600

## `main()`

_No docstring; see source for behaviour._
