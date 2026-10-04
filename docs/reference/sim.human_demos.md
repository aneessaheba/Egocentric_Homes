# `sim.human_demos`

Source: [`sim/human_demos.py`](../../sim/human_demos.py)

human_demos.py
──────────────
Train the language-conditioned policy on demonstrations derived from the
human video instead of from the scripted expert.

  segments  Cut grasp events out of the retargeted hand tracks. A grasp event
            is: the hand closes (pinch), holds and lifts, then opens.
  replay    Re-anchor each event in the simulator and run it. Reports how
            many human grasp events transfer to the robot, per event.
  collect   Save the replays that succeed as demonstrations.
  train     Fit the same policy as bc.py on those demonstrations only.
  eval      Closed-loop success on pick and place.

What comes from the human video: the shape of the approach, hold/transport
and retreat paths, their speed profile, and when the hand closes and opens.

What comes from the simulator (stated so nobody over-reads the result):
  • Each path piece is moved, rotated and scaled so its end points land on
    the task's anchors: the grasp point on the cup, the release point on the
    plate, and the approach arriving along the gripper's approach axis.
  • The robot moves from its start pose to the start of the human approach
    in a straight line, and pauses while the fingers close or open.
  • Only replays that succeed in simulation are kept.
  • Pour is not covered: wrist rotation is not retargeted.

Usage:
  python sim/human_demos.py segments
  python sim/human_demos.py replay --trials 10
  python sim/human_demos.py collect --demos 200
  python sim/human_demos.py train
  python sim/human_demos.py eval --episodes 100

## `_events(grip, valid)`

(close_frame, open_frame) pairs from the gripper signal, with hysteresis.

## `_resample(pos, fps)`

_No docstring; see source for behaviour._

## `extract_segments()`

_No docstring; see source for behaviour._

## `load_segments()`

_No docstring; see source for behaviour._

## `_rotation_between(a, b)`

Smallest rotation taking unit vector a to unit vector b.

## `_fit_ends(path, start_to_end)`

Rotate and scale a path (starting at 0) so its end lands on `start_to_end`.

## `build_plan(seg, task, cup_xy, plate_xy)`

List of ("path", points, grip) and ("settle", point, grip) steps.

## class `HumanReplay`

Follows a plan closed-loop, emitting the same 5-D actions as the expert.

### `HumanReplay.__init__(self, env, plan)`

_No docstring; see source for behaviour._

### `HumanReplay._toward(self, wp, grip)`

_No docstring; see source for behaviour._

### `HumanReplay.act(self)`

_No docstring; see source for behaviour._

## `run_replay(env, seg, task, color, rng=None, noise=0.0, record=None, frames=None)`

_No docstring; see source for behaviour._

## `replay(trials: int, seed: int)`

_No docstring; see source for behaviour._

## `collect(demos_per_task: int, seed: int, noise: float, max_segments=None, out=DEMOS)`

_No docstring; see source for behaviour._

## `train(epochs: int, seed: int, demos=DEMOS, policy=POLICY)`

_No docstring; see source for behaviour._

## `evaluate(episodes: int, seed: int, policy=POLICY, results=RESULTS)`

_No docstring; see source for behaviour._

## `scaling(counts, demos: int, episodes: int, seed: int)`

Success against the number of human grasp events the policy is trained on.
