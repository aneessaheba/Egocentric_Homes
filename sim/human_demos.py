"""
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
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import (APPROACH, COLORS, GRASP_H, MAX_STEP, PLATE_H, POLICY_HZ,  # noqa: E402
                   TABLE_Z, HouseholdEnv)

OUT_DIR = Path("assets/processed/sim")
SEGMENTS = OUT_DIR / "human_segments.npz"
REPLAY = OUT_DIR / "human_replay.json"
DEMOS = OUT_DIR / "human_demos.npz"
POLICY = OUT_DIR / "human_bc_policy.pt"
RESULTS = OUT_DIR / "human_bc_results.json"
HUMAN_TASKS = ("pick", "place")

CLOSE_AT, OPEN_AT = 0.3, 0.6      # gripper signal hysteresis
MIN_HOLD_S, MAX_HOLD_S = 0.5, 8.0
MIN_LIFT = 0.02                   # metres in the retargeted (scaled) frame
MIN_TRAVEL = 0.05                 # how far away an approach / retreat must start / end
PRE_S, POST_S = 3.0, 2.0          # search windows for approach and retreat
STANDOFF = 0.12                   # approach and retreat length on the robot
LIFT = 0.15                       # peak lift of the hold on the robot
MAX_SCALE = 2.5                   # cap on how much a human path is enlarged
BOUNDS = np.array([[0.35, -0.36, TABLE_Z + 0.04], [0.72, 0.46, TABLE_Z + 0.30]])


# ── segments ─────────────────────────────────────────────────────────
def _events(grip, valid):
    """(close_frame, open_frame) pairs from the gripper signal, with hysteresis."""
    state, close, out = None, None, []
    for i in range(len(grip)):
        if not valid[i]:
            continue
        if grip[i] > OPEN_AT:
            if state == "closed" and close is not None:
                out.append((close, i))
            state, close = "open", None
        elif grip[i] < CLOSE_AT:
            if state == "open":
                close = i
            state = "closed"
    return out


def _resample(pos, fps):
    t = np.arange(len(pos)) / fps
    tq = np.arange(0, t[-1] + 1e-9, 1 / POLICY_HZ)
    return np.column_stack([np.interp(tq, t, pos[:, k]) for k in range(3)])


def extract_segments():
    segs = []
    for f in sorted(OUT_DIR.glob("*_traj.npz")):
        d = np.load(f, allow_pickle=True)
        pos, grip, valid, fps = d["ee_pos"], d["gripper"], d["valid"], float(d["fps"])
        clip = f.name[:-len("_traj.npz")]
        for c, o in _events(grip, valid):
            hold_s = (o - c) / fps
            if not MIN_HOLD_S <= hold_s <= MAX_HOLD_S:
                continue
            rel = pos - pos[c]
            if rel[c:o + 1, 2].max() < MIN_LIFT:
                continue
            # Approach: back from the grasp to the last frame at least MIN_TRAVEL away.
            lo = max(0, c - int(PRE_S * fps))
            far = np.where(np.linalg.norm(rel[lo:c], axis=1) >= MIN_TRAVEL)[0]
            if not len(far):
                continue
            a0 = lo + far[-1]
            if valid[a0:o + 1].mean() < 0.7:
                continue
            # Retreat: forward from the release to the first frame MIN_TRAVEL away.
            hi = min(len(pos), o + int(POST_S * fps))
            away = np.where(np.linalg.norm(pos[o:hi] - pos[o], axis=1) >= MIN_TRAVEL)[0]
            retreat = pos[o:o + away[0] + 1] - pos[o] if len(away) else None
            segs.append({
                "clip": clip, "close_frame": int(c), "open_frame": int(o),
                "hold_s": round(hold_s, 2),
                "approach": _resample(rel[a0:c + 1], fps),
                "hold": _resample(rel[c:o + 1], fps),
                "retreat": _resample(retreat, fps) if retreat is not None else None,
            })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SEGMENTS, segments=np.array(segs, dtype=object))
    by_clip = {}
    for s in segs:
        by_clip[s["clip"]] = by_clip.get(s["clip"], 0) + 1
    for k, v in by_clip.items():
        print(f"{k:40s} {v:3d} grasp events")
    print(f"{len(segs)} grasp events from {len(by_clip)} clips -> {SEGMENTS}")
    return segs


def load_segments():
    return list(np.load(SEGMENTS, allow_pickle=True)["segments"])


# ── re-anchoring ─────────────────────────────────────────────────────
def _rotation_between(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        return -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _fit_ends(path, start_to_end):
    """Rotate and scale a path (starting at 0) so its end lands on `start_to_end`."""
    net = path[-1] - path[0]
    n = np.linalg.norm(net)
    R = _rotation_between(net / n, start_to_end / np.linalg.norm(start_to_end))
    return (path - path[0]) @ R.T * (np.linalg.norm(start_to_end) / n)


def build_plan(seg, task, cup_xy, plate_xy):
    """List of ("path", points, grip) and ("settle", point, grip) steps."""
    grasp = np.array([cup_xy[0], cup_xy[1], TABLE_Z + GRASP_H])
    approach = grasp - STANDOFF * APPROACH + _fit_ends(seg["approach"], STANDOFF * APPROACH)
    hold = seg["hold"] - seg["hold"][0]
    peak = hold[:, 2].max()
    plan = [("path", approach[:1], 1.0), ("path", approach, 1.0), ("settle", grasp, -1.0)]

    if task == "pick":
        lifted = grasp + hold * np.clip(LIFT / peak, 1.0, 2 * MAX_SCALE)
        plan.append(("path", np.clip(lifted, *BOUNDS), -1.0))
        return plan

    # place: a 2D similarity sends the grasp point to the cup and the release
    # point to the plate; height is scaled to the lift and its end corrected.
    r = hold[-1, :2]
    goal = np.asarray(plate_xy) - grasp[:2]
    if np.linalg.norm(r) < 0.03:
        return None
    ang = np.arctan2(goal[1], goal[0]) - np.arctan2(r[1], r[0])
    # Scale is capped so a small human motion is not blown up into a wild
    # one; whatever distance is left is added as a steady drift.
    s = min(np.linalg.norm(goal) / np.linalg.norm(r), MAX_SCALE)
    c, sn = np.cos(ang) * s, np.sin(ang) * s
    xy = hold[:, :2] @ np.array([[c, sn], [-sn, c]])
    xy = xy + np.linspace(0, 1, len(xy))[:, None] * (goal - xy[-1])
    z = hold[:, 2] * np.clip(LIFT / peak, 1.0, 2 * MAX_SCALE)
    down_z = TABLE_Z + PLATE_H + GRASP_H + 0.004
    z = z + np.linspace(0, 1, len(z)) * ((down_z - grasp[2]) - z[-1])
    carry = grasp + np.column_stack([xy, z])
    down = np.array([plate_xy[0], plate_xy[1], down_z])
    carry[-1] = down
    retreat = seg["retreat"] if seg["retreat"] is not None else seg["approach"][::-1]
    plan += [("path", np.clip(carry, *BOUNDS), -1.0), ("settle", down, 1.0),
             ("path", down + _fit_ends(retreat, -STANDOFF * APPROACH), 1.0)]
    return plan


class HumanReplay:
    """Follows a plan closed-loop, emitting the same 5-D actions as the expert."""

    def __init__(self, env, plan):
        self.env, self.plan = env, plan
        self.step_i, self.k, self.wait = 0, 0, 0

    def _toward(self, wp, grip):
        delta = (wp - self.env.target_pos) / MAX_STEP
        norm = np.linalg.norm(delta)
        return np.array([*(delta / max(norm, 1.0)), 0.0, grip]), norm

    def act(self):
        env = self.env
        if self.step_i >= len(self.plan):
            return np.array([0, 0, 0, 0, self.plan[-1][2]], dtype=float)
        kind, pts, grip = self.plan[self.step_i]
        if kind == "settle":
            near = np.linalg.norm(pts - env.ee_pos()) < 0.008
            if not near and self.wait == 0:      # finish arriving before the fingers move
                prev_grip = self.plan[self.step_i - 1][2]
                return self._toward(pts, prev_grip)[0]
            a, _ = self._toward(env.target_pos, grip)
            self.wait += 1
            steady = abs(env.finger_width() - env.prev_width) < 2e-4
            if self.wait > 4 and steady:
                self.step_i, self.k, self.wait = self.step_i + 1, 0, 0
            return a
        a, norm = self._toward(pts[self.k], grip)
        last = self.k == len(pts) - 1
        if norm <= 1.0 and not last:
            self.k += 1                           # on time: follow the human's timing
        elif last and np.linalg.norm(pts[-1] - env.ee_pos()) < 0.012:
            self.step_i, self.k = self.step_i + 1, 0
        return a


def run_replay(env, seg, task, color, rng=None, noise=0.0, record=None, frames=None):
    obs = env.reset(task, color)
    plan = build_plan(seg, task, env.cup_pos(color)[:2], env.plate_pos()[:2])
    if plan is None:
        return False
    agent = HumanReplay(env, plan)
    done = success = False
    while not done:
        action = agent.act()
        if record is not None:
            record[0].append(obs)
            record[1].append(action)
        executed = action.copy()
        if rng is not None and rng.random() < 0.3:
            executed[:3] += rng.normal(0, noise, 3)
        obs, success, done = env.step(executed)
        if frames is not None and env.t % 2 == 0:
            frames.append(env.render())
    return bool(success)


# ── replay ───────────────────────────────────────────────────────────
def replay(trials: int, seed: int):
    segs = load_segments()
    env = HouseholdEnv(seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for i, seg in enumerate(segs):
        row = {"segment": i, "clip": seg["clip"], "close_frame": seg["close_frame"],
               "hold_s": seg["hold_s"]}
        for task in HUMAN_TASKS:
            wins = sum(run_replay(env, seg, task, rng.choice(COLORS)) for _ in range(trials))
            row[task] = round(100 * wins / trials, 1)
        rows.append(row)
        print(f"{i:3d} {seg['clip'][:30]:30s} hold {seg['hold_s']:4.1f}s  "
              f"pick {row['pick']:5.1f}%  place {row['place']:5.1f}%")
    summary = {"trials_per_cell": trials, "segments": len(segs)}
    for task in HUMAN_TASKS:
        v = np.array([r[task] for r in rows])
        summary[task] = {"mean_success_pct": round(float(v.mean()), 1),
                         "segments_with_any_success": int((v > 0).sum()),
                         "segments_at_least_half": int((v >= 50).sum())}
    REPLAY.write_text(json.dumps({"summary": summary, "per_segment": rows}, indent=2))
    print(json.dumps(summary, indent=2))


# ── collect / train / eval ───────────────────────────────────────────
def collect(demos_per_task: int, seed: int, noise: float, max_segments=None, out=DEMOS):
    import bc
    segs = load_segments()
    usable = json.loads(REPLAY.read_text())["per_segment"]
    env = HouseholdEnv(seed=seed)
    rng = np.random.default_rng(seed)
    enc = bc.TextEncoder()
    obs_l, act_l, lang_l, ep_l, src = [], [], [], [], []
    ep = 0
    for task in HUMAN_TASKS:
        pool = [r["segment"] for r in usable if r[task] > 0]
        if max_segments:      # a fixed random subset, nested as max_segments grows
            order = np.random.default_rng(1234).permutation(len(pool))
            pool = [pool[j] for j in order[:max_segments]]
        kept = tried = 0
        while kept < demos_per_task:
            tried += 1
            i = int(rng.choice(pool))
            color = rng.choice(COLORS)
            text = rng.choice(bc.TRAIN_PHRASES[task]).format(c=color)
            rec = ([], [])
            if run_replay(env, segs[i], task, color, rng, noise, rec):
                kept += 1
                obs_l += rec[0]
                act_l += rec[1]
                lang_l += [enc(text)] * len(rec[0])
                ep_l += [ep] * len(rec[0])
                src.append(i)
                ep += 1
        print(f"{task:6s} kept {kept} of {tried} replays, from {len(pool)} human grasp events")
    np.savez_compressed(out, obs=np.array(obs_l, np.float32), act=np.array(act_l, np.float32),
                        lang=np.array(lang_l, np.float32), episode=np.array(ep_l),
                        source_segment=np.array(src))
    print(f"Saved {len(obs_l)} steps from {ep} demonstrations to {out}")


def train(epochs: int, seed: int, demos=DEMOS, policy=POLICY):
    import bc
    bc.DEMOS, bc.POLICY = demos, policy
    bc.train(epochs, seed)


def evaluate(episodes: int, seed: int, policy=POLICY, results=RESULTS):
    import bc
    bc.POLICY = policy
    net, mean, std = bc.load_policy()
    enc = bc.TextEncoder()
    other = {"red": "blue", "blue": "red"}
    conditions = {
        "seen_phrasing": lambda t, c, r: enc(r.choice(bc.TRAIN_PHRASES[t]).format(c=c)),
        "heldout_phrasing": lambda t, c, r: enc(r.choice(bc.HELDOUT_PHRASES[t]).format(c=c)),
        "ablation_wrong_colour": lambda t, c, r: enc(r.choice(bc.TRAIN_PHRASES[t]).format(c=other[c])),
    }
    out = {"episodes_per_cell": episodes}
    for name, make_lang in conditions.items():
        env = HouseholdEnv(seed=seed + 1000)
        rng = np.random.default_rng(seed)
        row = {}
        for task in HUMAN_TASKS:
            wins = 0
            for _ in range(episodes):
                color = rng.choice(COLORS)
                wins += bc.rollout(env, net, mean, std, make_lang(task, color, rng), task, color)
            row[task] = round(100 * wins / episodes, 1)
        row["mean"] = round(float(np.mean(list(row.values()))), 1)
        out[name] = row
        print(f"{name:24s} " + "  ".join(f"{k} {v:5.1f}%" for k, v in row.items()))
    Path(results).write_text(json.dumps(out, indent=2))
    print(f"Saved {results}")
    return out


def scaling(counts, demos: int, episodes: int, seed: int):
    """Success against the number of human grasp events the policy is trained on."""
    usable = json.loads(REPLAY.read_text())["per_segment"]
    out = {"demos_per_task": demos, "episodes_per_cell": episodes, "runs": []}
    path = OUT_DIR / "human_scaling.json"
    for n in counts:
        tag = f"n{n or 'all'}"
        d, p, r = (OUT_DIR / f"human_{tag}.{ext}" for ext in ("npz", "pt", "json"))
        collect(demos, seed, 0.4, n, d)
        train(60, seed, d, p)
        res = evaluate(episodes, seed, p, r)
        used = {t: min(n or 10**9, sum(u[t] > 0 for u in usable)) for t in HUMAN_TASKS}
        out["runs"].append({"max_events": n, "events_used": used, **res})
        path.write_text(json.dumps(out, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("segments")
    r = sub.add_parser("replay")
    r.add_argument("--trials", type=int, default=10)
    c = sub.add_parser("collect")
    c.add_argument("--demos", type=int, default=200)
    c.add_argument("--noise", type=float, default=0.4)
    c.add_argument("--max-segments", type=int, default=None)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=60)
    e = sub.add_parser("eval")
    e.add_argument("--episodes", type=int, default=100)
    sc = sub.add_parser("scaling")
    sc.add_argument("--counts", type=int, nargs="+", default=[1, 4, 0], help="0 = all usable events")
    sc.add_argument("--demos", type=int, default=200)
    sc.add_argument("--episodes", type=int, default=100)
    for p in (r, c, t, e, sc):
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "segments":
        extract_segments()
    elif args.cmd == "replay":
        replay(args.trials, args.seed)
    elif args.cmd == "collect":
        collect(args.demos, args.seed, args.noise, args.max_segments)
    elif args.cmd == "train":
        train(args.epochs, args.seed)
    elif args.cmd == "scaling":
        scaling(args.counts, args.demos, args.episodes, args.seed)
    else:
        evaluate(args.episodes, args.seed)
