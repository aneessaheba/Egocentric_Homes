# `sim.retarget_all`

Source: [`sim/retarget_all.py`](../../sim/retarget_all.py)

retarget_all.py
───────────────
Retarget and replay every clip that has hand pose and depth, and summarise
tracking accuracy across clips.

For each clip the hand with more usable frames is retargeted (retarget.py)
and tracked by the simulated Panda (replay.py). Results go to
assets/processed/sim/retarget_summary.json.

Usage:
  python sim/retarget_all.py
  python sim/retarget_all.py --pitch 60

## `ready_clips()`

_No docstring; see source for behaviour._

## `better_hand(data)`

_No docstring; see source for behaviour._
