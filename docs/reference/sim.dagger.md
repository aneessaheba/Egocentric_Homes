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
