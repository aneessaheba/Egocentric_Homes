# `sim.dagger`

Source: [`sim/dagger.py`](../../sim/dagger.py)

dagger.py
─────────
Interactive imitation learning (DAgger) on the household tasks.

Plain behaviour cloning only sees states the expert visits. DAgger lets the
policy act, asks the expert what it would have done in the states the policy
actually reached, adds those to the dataset and retrains:

  round 0   train on a few clean expert demonstrations
  round k   run the current policy in the simulator, label every visited
            state with the expert's action, aggregate, retrain from scratch

The control is behaviour cloning on the same number of episodes of plain
expert demonstrations, so the comparison is interaction against more data.

Usage:
  python sim/dagger.py --rounds 6 --seed-demos 10 --episodes 30 --eval 50

## class `RelabelExpert(ScriptedExpert)`

Expert that labels any state, including ones it did not drive itself.

The scripted expert steps through phases on its own timers, which go
wrong when a different policy is in control. This one works out what to
do from the current state alone: is the cup in the hand, where is the
hand relative to the cup and the goal.

### `RelabelExpert.act(self)`

_No docstring; see source for behaviour._

## `expert_episodes(env, enc, rng, n_per_task)`

Clean expert demonstrations (no noise). Returns a list of episodes.

## `policy_episodes(env, enc, rng, policy, mean, std, n_per_task, beta=0.0)`

Roll out the policy; label each visited state with the expert's action.

With probability `beta` per step the expert's action is executed instead of
the policy's, so early rounds still reach the later stages of each task.

## `fit(episodes, tag, epochs, seed)`

_No docstring; see source for behaviour._

## `success_rates(policy_pack, enc, episodes, seed, phrases)`

_No docstring; see source for behaviour._

## `main(args)`

_No docstring; see source for behaviour._
