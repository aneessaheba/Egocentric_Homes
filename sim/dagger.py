"""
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
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc  # noqa: E402
from tasks import (APPROACH, COLORS, CUP_H, GRASP_H, MAX_ROLL, PLATE_H, R_SIDE, TABLE_Z,  # noqa: E402
                   TASKS, HouseholdEnv, ScriptedExpert, _roll_mat)

OUT_DIR = Path("assets/processed/sim")
RESULTS = OUT_DIR / "dagger_results.json"
UPDATES = 6000


class RelabelExpert(ScriptedExpert):
    """Expert that labels any state, including ones it did not drive itself.

    The scripted expert steps through phases on its own timers, which go
    wrong when a different policy is in control. This one works out what to
    do from the current state alone: is the cup in the hand, where is the
    hand relative to the cup and the goal.
    """

    def act(self):
        env = self.env
        ee, cup = env.ee_pos(), env.cup_pos(env.color)
        grasp = np.array([cup[0], cup[1], TABLE_Z + GRASP_H])
        width = env.finger_width()
        at_cup = np.linalg.norm(cup + [0, 0, GRASP_H] - ee) < 0.03
        held = at_cup and width < 0.07 and not env.grip_open
        high = TABLE_Z + 0.21

        if env.task == "place":
            plate = env.plate_pos()
            down = np.array([plate[0], plate[1], TABLE_Z + PLATE_H + GRASP_H + 0.004])
            placed = (np.linalg.norm(cup[:2] - plate[:2]) < 0.03
                      and abs(cup[2] - (TABLE_Z + PLATE_H)) < 0.01 and env.cup_up(env.color)[2] > 0.97)
            if placed and not held:                         # let go and back away
                if width < 0.07:
                    return self._toward(env.target_pos, grip=1)[0]
                return self._toward(down - 0.12 * APPROACH, grip=1)[0]

        if not held:
            if np.linalg.norm(grasp - ee) < 0.008:          # in position: close
                return self._toward(env.target_pos, grip=-1)[0]
            pre = grasp - 0.11 * APPROACH
            along = (ee - pre) @ APPROACH
            off_line = np.linalg.norm((ee - pre) - along * APPROACH)
            if off_line < 0.012 and -0.012 < along < 0.12:  # lined up: slide in
                return self._toward(grasp)[0]
            return self._toward(pre)[0]

        if env.task == "pick":
            return self._toward(np.array([ee[0], ee[1], high]), grip=-1)[0]
        if env.task == "place":
            if np.linalg.norm(ee[:2] - plate[:2]) < 0.008:
                if np.linalg.norm(ee - down) < 0.005:
                    return self._toward(env.target_pos, grip=1)[0]
                return self._toward(down, grip=-1)[0]
            if ee[2] > high - 0.015:
                return self._toward(np.array([plate[0], plate[1], high]), grip=-1)[0]
            return self._toward(np.array([ee[0], ee[1], high]), grip=-1)[0]
        bowl = env.bowl_pos()
        mouth = (_roll_mat(self.POUR_ROLL * MAX_ROLL) @ R_SIDE.T) @ [0, 0, CUP_H - GRASP_H]
        over = np.array([bowl[0] - mouth[0], bowl[1] - mouth[1], TABLE_Z + 0.16])
        if np.linalg.norm(ee[:2] - over[:2]) < 0.012:
            roll = self.POUR_ROLL if env.beads_in_bowl(env.color) < 2 else 0.0
            return self._toward(over, roll=roll, grip=-1)[0]
        if ee[2] > TABLE_Z + 0.145:
            return self._toward(over, grip=-1)[0]
        return self._toward(np.array([ee[0], ee[1], high]), grip=-1)[0]


def expert_episodes(env, enc, rng, n_per_task):
    """Clean expert demonstrations (no noise). Returns a list of episodes."""
    out = []
    for task in TASKS:
        kept = 0
        while kept < n_per_task:
            color = rng.choice(COLORS)
            lang = enc(rng.choice(bc.TRAIN_PHRASES[task]).format(c=color))
            obs = env.reset(task, color)
            expert = ScriptedExpert(env)
            o_buf, a_buf = [], []
            done = success = False
            while not done:
                a = expert.act()
                o_buf.append(obs)
                a_buf.append(a)
                obs, success, done = env.step(a)
            if success:
                kept += 1
                out.append((np.array(o_buf), np.array(a_buf), lang))
    return out


@torch.no_grad()
def policy_episodes(env, enc, rng, policy, mean, std, n_per_task, beta=0.0):
    """Roll out the policy; label each visited state with the expert's action.

    With probability `beta` per step the expert's action is executed instead of
    the policy's, so early rounds still reach the later stages of each task.
    """
    out, wins = [], 0
    for task in TASKS:
        for _ in range(n_per_task):
            color = rng.choice(COLORS)
            lang = enc(rng.choice(bc.TRAIN_PHRASES[task]).format(c=color))
            lang_t = torch.tensor(lang)[None]
            obs = env.reset(task, color)
            expert = RelabelExpert(env)
            o_buf, a_buf = [], []
            done = success = False
            while not done:
                o_buf.append(obs)
                label = expert.act()
                a_buf.append(label)
                if rng.random() < beta:
                    action = label
                else:
                    action = policy((torch.tensor(obs)[None] - mean) / std, lang_t)[0].numpy()
                obs, success, done = env.step(action)
            wins += bool(success)
            out.append((np.array(o_buf), np.array(a_buf), lang))
    return out, wins / (n_per_task * len(TASKS))


def fit(episodes, tag, epochs, seed):
    demos, policy = OUT_DIR / f"dagger_{tag}.npz", OUT_DIR / f"dagger_{tag}.pt"
    obs = np.concatenate([e[0] for e in episodes]).astype(np.float32)
    act = np.concatenate([e[1] for e in episodes]).astype(np.float32)
    lang = np.concatenate([np.repeat(e[2][None], len(e[0]), 0) for e in episodes]).astype(np.float32)
    np.savez_compressed(demos, obs=obs, act=act, lang=lang)
    bc.DEMOS, bc.POLICY = demos, policy
    # Same number of gradient updates whatever the dataset size, so a small
    # early dataset is not simply under-trained.
    bc.train(max(epochs, int(np.ceil(UPDATES / max(1, len(obs) // 256)))), seed)
    return bc.load_policy(), len(obs)


def success_rates(policy_pack, enc, episodes, seed, phrases):
    policy, mean, std = policy_pack
    env = HouseholdEnv(seed=seed + 1000)        # same scenes for every policy
    rng = np.random.default_rng(seed)
    row = {}
    for task in TASKS:
        wins = 0
        for _ in range(episodes):
            color = rng.choice(COLORS)
            lang = enc(rng.choice(phrases[task]).format(c=color))
            wins += bc.rollout(env, policy, mean, std, lang, task, color)
        row[task] = round(100 * wins / episodes, 1)
    row["mean"] = round(float(np.mean([row[t] for t in TASKS])), 1)
    return row


def main(args):
    global RESULTS
    RESULTS = OUT_DIR / f"dagger_results{args.tag}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enc = bc.TextEncoder()
    env = HouseholdEnv(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    results = {"config": vars(args), "dagger": [], "bc_control": []}

    data = expert_episodes(env, enc, rng, args.seed_demos)
    for k in range(args.rounds + 1):
        pack, steps = fit(data, f"policy{args.tag}", args.epochs, args.seed)
        row = success_rates(pack, enc, args.eval, args.seed, bc.TRAIN_PHRASES)
        row.update(round=k, episodes=len(data), steps=steps)
        results["dagger"].append(row)
        print(f"DAgger round {k}: {len(data):4d} episodes  {row}", flush=True)
        if k < args.rounds:
            beta = args.beta ** (k + 1) if args.beta > 0 else 0.0
            new, rate = policy_episodes(env, enc, rng, *pack, args.episodes, beta)
            results["dagger"][-1]["beta_while_collecting"] = round(beta, 4)
            results["dagger"][-1]["success_while_collecting"] = round(100 * rate, 1)
            data += new
        RESULTS.write_text(json.dumps(results, indent=2))
    results["dagger_final_heldout_phrasing"] = success_rates(
        pack, enc, args.eval, args.seed, bc.HELDOUT_PHRASES)

    if args.no_control:
        RESULTS.write_text(json.dumps(results, indent=2))
        return
    # Control: plain behaviour cloning on as many expert episodes as DAgger used.
    ctrl_env = HouseholdEnv(seed=args.seed + 1)
    ctrl_rng = np.random.default_rng(args.seed + 1)
    ctrl = expert_episodes(ctrl_env, enc, ctrl_rng, args.seed_demos)
    for k in range(args.rounds + 1):
        if k:
            ctrl += expert_episodes(ctrl_env, enc, ctrl_rng, args.episodes)
        if k not in (0, args.rounds // 2, args.rounds):
            continue
        pack, steps = fit(ctrl, f"control{args.tag}", args.epochs, args.seed)
        row = success_rates(pack, enc, args.eval, args.seed, bc.TRAIN_PHRASES)
        row.update(round=k, episodes=len(ctrl), steps=steps)
        results["bc_control"].append(row)
        print(f"BC control, {len(ctrl):4d} expert episodes  {row}", flush=True)
        RESULTS.write_text(json.dumps(results, indent=2))
    RESULTS.write_text(json.dumps(results, indent=2))
    print(f"Saved {RESULTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed-demos", type=int, default=10, help="Expert demos per task in round 0")
    ap.add_argument("--episodes", type=int, default=30, help="Policy rollouts per task per round")
    ap.add_argument("--eval", type=int, default=50, help="Evaluation episodes per task")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=0.0,
                    help="Expert mixing while collecting: beta^k in round k (0 = policy only)")
    ap.add_argument("--tag", default="", help="Suffix for output files")
    ap.add_argument("--no-control", action="store_true")
    main(ap.parse_args())
