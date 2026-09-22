# `sim.bc`

Source: [`sim/bc.py`](../../sim/bc.py)

bc.py
─────
Language-conditioned behaviour cloning on the household tasks in tasks.py.

  collect   Run the scripted expert and save successful demonstrations.
            Noise is injected into the executed action (the clean expert
            action is what gets recorded) so the data covers recoveries.
  train     Fit an MLP policy: simulator state + frozen sentence embedding
            of the instruction -> action.
  eval      Run the policy closed-loop in MuJoCo and report success rates,
            on training phrasings, held-out phrasings, and two language
            ablations.

The policy sees simulator state (hand, cups, beads, plate, bowl), not images.
The instruction is the only thing telling it which task and which cup.

Usage:
  python sim/bc.py collect --demos 200
  python sim/bc.py train
  python sim/bc.py eval --episodes 50

## class `TextEncoder`

Frozen MiniLM sentence embeddings (mean-pooled, L2-normalised), cached.

### `TextEncoder.__init__(self)`

_No docstring; see source for behaviour._

### `TextEncoder.__call__(self, text: str) -> np.ndarray`

_No docstring; see source for behaviour._

## class `Policy(nn.Module)`

_No docstring; see source for behaviour._

### `Policy.__init__(self, obs_dim, lang_dim, act_dim, hidden=512)`

_No docstring; see source for behaviour._

### `Policy.forward(self, obs, lang)`

_No docstring; see source for behaviour._

## `collect(demos_per_task: int, seed: int, noise: float)`

_No docstring; see source for behaviour._

## `train(epochs: int, seed: int)`

_No docstring; see source for behaviour._

## `load_policy()`

_No docstring; see source for behaviour._

## `rollout(env, policy, mean, std, lang_vec, task, color, frames=None)`

_No docstring; see source for behaviour._

## `evaluate(episodes: int, seed: int)`

_No docstring; see source for behaviour._

## `video(seed: int=7)`

_No docstring; see source for behaviour._
