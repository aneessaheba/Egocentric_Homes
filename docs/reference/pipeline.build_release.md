# `pipeline.build_release`

Source: [`pipeline/build_release.py`](../../pipeline/build_release.py)

build_release.py
────────────────
Package the annotated clips into a folder ready to upload as a dataset.

  release/egocentric-homes/
    README.md                     dataset card (numbers computed from the files)
    videos/<clip>.mp4             1080p H.264 with audio
    videos/metadata.csv           one row per clip (drives the dataset viewer)
    annotations/<clip>.json       per-frame hands, arms, masks, depth, quality
    masks/<clip>.tar              SAM 2.1 masks, PNG, original resolution
    depth/<clip>.tar              metric depth, 16-bit PNG in mm, 768x432
    retargeting/<clip>_<hand>.npz robot end-effector trajectory per hand

Resumable: a clip's outputs are skipped when they already exist.

Usage:
  python pipeline/build_release.py
  python pipeline/build_release.py --only WashingCup --out release/test

## `find_video(name)`

_No docstring; see source for behaviour._

## `encode_video(src, dst)`

_No docstring; see source for behaviour._

## `_small_depth(path)`

_No docstring; see source for behaviour._

## `pack_depth(src_dir, dst, pool)`

_No docstring; see source for behaviour._

## `pack_masks(src_dir, dst)`

_No docstring; see source for behaviour._

## `write_annotation(name, clip_id, activity, dst)`

Rewrite the pipeline's JSON for release. Returns the clip's counts.

## `main(args)`

_No docstring; see source for behaviour._
