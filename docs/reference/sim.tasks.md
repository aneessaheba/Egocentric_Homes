# `sim.tasks`

Source: [`sim/tasks.py`](../../sim/tasks.py)

tasks.py
────────
Three language-specified household tasks for a Franka Panda in MuJoCo.

Scene: a table with a red cup and a blue cup (each holding three beads), a
plate and a bowl. Object positions and the target colour are randomised.

  pick   "pick up the red cup"            cup held clear of the table
  place  "put the blue cup on the plate"  cup upright on the plate, released
  pour   "pour the red cup into the bowl" at least 2 of its 3 beads in the bowl

The policy acts at 20 Hz. An action is five numbers in [-1, 1]:
  [dx, dy, dz]  move the end-effector target (up to 2 cm per step)
  roll          wrist roll target (tilts a held cup)
  grip          > 0 open, <= 0 closed
A differential IK controller turns the target into joint commands at 100 Hz.

`ScriptedExpert` solves each task from simulator state and is used to
generate demonstrations for behaviour cloning.

Usage:
  python sim/tasks.py --episodes 20            # expert success rate per task
  python sim/tasks.py --video                  # one episode per task to mp4

## `_ring(body, radius, height, n, thickness, rgba, z0=0.0, **kw)`

Approximate a hollow cylinder wall with n thin boxes.

## `build_model()`

_No docstring; see source for behaviour._

## `_quat(mat)`

_No docstring; see source for behaviour._

## `_roll_mat(roll)`

_No docstring; see source for behaviour._

## class `HouseholdEnv`

_No docstring; see source for behaviour._

### `HouseholdEnv.__init__(self, seed=0)`

_No docstring; see source for behaviour._

### `HouseholdEnv._solve_start(self)`

Joint configuration that puts the hand at START_POS in the side-grasp pose.

### `HouseholdEnv.reset(self, task=None, color=None)`

_No docstring; see source for behaviour._

### `HouseholdEnv.ee_pos(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.finger_width(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.cup_pos(self, c)`

_No docstring; see source for behaviour._

### `HouseholdEnv.cup_up(self, c)`

_No docstring; see source for behaviour._

### `HouseholdEnv.bead_pos(self, c)`

_No docstring; see source for behaviour._

### `HouseholdEnv.plate_pos(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.bowl_pos(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.roll(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.beads_in_bowl(self, c)`

_No docstring; see source for behaviour._

### `HouseholdEnv.obs(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv._control(self, target, target_vel)`

_No docstring; see source for behaviour._

### `HouseholdEnv.step(self, action)`

_No docstring; see source for behaviour._

### `HouseholdEnv._goal_met(self)`

_No docstring; see source for behaviour._

### `HouseholdEnv.render(self)`

_No docstring; see source for behaviour._

## class `ScriptedExpert`

Waypoint state machine that solves each task from simulator state.

### `ScriptedExpert.__init__(self, env)`

_No docstring; see source for behaviour._

### `ScriptedExpert._toward(self, wp, roll=0.0, grip=1.0, tol=0.008)`

_No docstring; see source for behaviour._

### `ScriptedExpert.act(self)`

_No docstring; see source for behaviour._

## `run_expert(env, task, color=None, frames=None)`

_No docstring; see source for behaviour._
