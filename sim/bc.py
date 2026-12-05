"""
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
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import COLORS, TASKS, HouseholdEnv, ScriptedExpert  # noqa: E402

OUT_DIR = Path("assets/processed/sim")
DEMOS, POLICY, RESULTS = OUT_DIR / "demos.npz", OUT_DIR / "bc_policy.pt", OUT_DIR / "bc_results.json"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

TRAIN_PHRASES = {
    "pick": ["pick up the {c} cup", "lift the {c} cup", "grab the {c} cup and raise it",
             "take the {c} cup off the table", "pick the {c} cup up",
             "hold the {c} cup in the air"],
    "place": ["put the {c} cup on the plate", "place the {c} cup on the plate",
              "set the {c} cup down on the green plate", "move the {c} cup onto the plate",
              "the {c} cup goes on the plate", "put the {c} cup onto the green plate"],
    "pour": ["pour the {c} cup into the bowl", "empty the {c} cup into the bowl",
             "pour the contents of the {c} cup into the bowl",
             "tip the {c} cup into the white bowl", "pour out the {c} cup over the bowl",
             "pour the {c} cup's beads into the bowl"],
}
HELDOUT_PHRASES = {
    "pick": ["raise the {c} cup", "can you lift up the {c} cup",
             "get the {c} cup and hold it up"],
    "place": ["place the {c} cup on top of the plate", "can you move the {c} cup to the plate",
              "set the {c} cup on the plate"],
    "pour": ["empty the {c} cup in the bowl", "can you pour the {c} cup into the bowl",
             "dump the {c} cup into the bowl"],
}


class TextEncoder:
    """Frozen MiniLM sentence embeddings (mean-pooled, L2-normalised), cached."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(ENCODER)
        self.model = AutoModel.from_pretrained(ENCODER).eval()
        self.cache = {}

    @torch.no_grad()
    def __call__(self, text: str) -> np.ndarray:
        if text not in self.cache:
            batch = self.tok(text, return_tensors="pt")
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            emb = (hidden * mask).sum(1) / mask.sum(1)
            self.cache[text] = nn.functional.normalize(emb, dim=-1)[0].numpy()
        return self.cache[text]


class Policy(nn.Module):
    def __init__(self, obs_dim, lang_dim, act_dim, hidden=512):
        super().__init__()
        self.lang = nn.Sequential(nn.Linear(lang_dim, 64), nn.ReLU())
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 64, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh())

    def forward(self, obs, lang):
        return self.net(torch.cat([obs, self.lang(lang)], dim=-1))


# ── collect ──────────────────────────────────────────────────────────
def collect(demos_per_task: int, seed: int, noise: float):
    env = HouseholdEnv(seed=seed)
    rng = np.random.default_rng(seed)
    enc = TextEncoder()
    obs_l, act_l, lang_l, ep_l = [], [], [], []
    kept = {t: 0 for t in TASKS}
    tried = {t: 0 for t in TASKS}
    ep = 0
    for task in TASKS:
        while kept[task] < demos_per_task:
            tried[task] += 1
            color = rng.choice(COLORS)
            text = rng.choice(TRAIN_PHRASES[task]).format(c=color)
            obs = env.reset(task, color)
            expert = ScriptedExpert(env)
            o_buf, a_buf = [], []
            done = success = False
            while not done:
                action = expert.act()
                o_buf.append(obs)
                a_buf.append(action)
                executed = action.copy()
                if rng.random() < 0.3:      # perturb the motion, keep the clean label
                    executed[:3] += rng.normal(0, noise, 3)
                obs, success, done = env.step(executed)
            if success:
                kept[task] += 1
                obs_l += o_buf
                act_l += a_buf
                lang_l += [enc(text)] * len(o_buf)
                ep_l += [ep] * len(o_buf)
                ep += 1
        print(f"{task:6s} kept {kept[task]} of {tried[task]} expert episodes")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEMOS, obs=np.array(obs_l, np.float32), act=np.array(act_l, np.float32),
                        lang=np.array(lang_l, np.float32), episode=np.array(ep_l))
    print(f"Saved {len(obs_l)} steps from {ep} demonstrations to {DEMOS}")


# ── train ────────────────────────────────────────────────────────────
def train(epochs: int, seed: int):
    torch.manual_seed(seed)
    d = np.load(DEMOS)
    obs, act, lang = (torch.tensor(d[k]) for k in ("obs", "act", "lang"))
    mean, std = obs.mean(0), obs.std(0) + 1e-6
    # An input that never varies in the data carries no information; ignore it
    # rather than divide by ~0 and blow up on the first small deviation.
    std = torch.where(std < 1e-4, torch.full_like(std, 1e6), std)
    policy = Policy(obs.shape[1], lang.shape[1], act.shape[1])
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * (len(obs) // 256)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for epoch in range(epochs):
        perm = torch.randperm(len(obs))
        total = 0.0
        for i in range(0, len(perm) - 255, 256):
            idx = perm[i:i + 256]
            # Noise on the sentence embedding keeps the policy from memorising
            # the exact training sentences.
            l = lang[idx] + 0.05 * torch.randn(len(idx), lang.shape[1])
            loss = nn.functional.mse_loss(policy((obs[idx] - mean) / std, l), act[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % 10 == 9 or epoch == epochs - 1:
            print(f"epoch {epoch + 1:3d}  loss {total / (len(perm) // 256):.5f}")
    torch.save({"state": policy.state_dict(), "mean": mean, "std": std,
                "dims": (obs.shape[1], lang.shape[1], act.shape[1])}, POLICY)
    print(f"Saved {POLICY}")


# ── eval ─────────────────────────────────────────────────────────────
def load_policy():
    ckpt = torch.load(POLICY)
    policy = Policy(*ckpt["dims"])
    policy.load_state_dict(ckpt["state"])
    return policy.eval(), ckpt["mean"], ckpt["std"]


@torch.no_grad()
def rollout(env, policy, mean, std, lang_vec, task, color, frames=None):
    obs = env.reset(task, color)
    lang = torch.tensor(lang_vec)[None]
    done = success = False
    while not done:
        action = policy((torch.tensor(obs)[None] - mean) / std, lang)[0].numpy()
        obs, success, done = env.step(action)
        if frames is not None and env.t % 2 == 0:
            frames.append(env.render())
    return bool(success)


def evaluate(episodes: int, seed: int):
    policy, mean, std = load_policy()
    enc = TextEncoder()
    other = {"red": "blue", "blue": "red"}
    conditions = {
        "seen_phrasing": lambda t, c, r: enc(r.choice(TRAIN_PHRASES[t]).format(c=c)),
        "heldout_phrasing": lambda t, c, r: enc(r.choice(HELDOUT_PHRASES[t]).format(c=c)),
        # Ablations: the scene and goal are unchanged, only the instruction is wrong.
        "ablation_wrong_colour": lambda t, c, r: enc(r.choice(TRAIN_PHRASES[t]).format(c=other[c])),
        "ablation_no_language": lambda t, c, r: np.zeros(384, np.float32),
    }
    results = {"episodes_per_cell": episodes}
    for name, make_lang in conditions.items():
        env = HouseholdEnv(seed=seed + 1000)      # same scenes for every condition
        rng = np.random.default_rng(seed)
        row = {}
        for task in TASKS:
            wins = 0
            for _ in range(episodes):
                color = rng.choice(COLORS)
                wins += rollout(env, policy, mean, std, make_lang(task, color, rng), task, color)
            row[task] = round(100 * wins / episodes, 1)
        row["mean"] = round(float(np.mean([row[t] for t in TASKS])), 1)
        results[name] = row
        print(f"{name:24s} " + "  ".join(f"{k} {v:5.1f}%" for k, v in row.items()))
    RESULTS.write_text(json.dumps(results, indent=2))
    print(f"Saved {RESULTS}")


def video(seed: int = 7):
    import cv2
    from replay import compress
    from tasks import POLICY_HZ
    policy, mean, std = load_policy()
    enc = TextEncoder()
    env = HouseholdEnv(seed=seed)
    path = OUT_DIR / "bc_policy.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), POLICY_HZ / 2, (960, 720))
    for task, color in (("pick", "blue"), ("place", "red"), ("pour", "blue")):
        text = HELDOUT_PHRASES[task][0].format(c=color)
        frames = []
        ok = rollout(env, policy, mean, std, enc(text), task, color, frames)
        print(f'"{text}": {"success" if ok else "FAIL"}')
        for f in frames:
            f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            cv2.putText(f, f'"{text}"', (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(f)
    writer.release()
    compress(path)
    print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--demos", type=int, default=200, help="Successful demos per task")
    c.add_argument("--noise", type=float, default=0.4)
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=60)
    e = sub.add_parser("eval")
    e.add_argument("--episodes", type=int, default=50)
    v = sub.add_parser("video")
    for p in (c, t, e, v):
        p.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.demos, args.seed, args.noise)
    elif args.cmd == "train":
        train(args.epochs, args.seed)
    elif args.cmd == "eval":
        evaluate(args.episodes, args.seed)
    else:
        video(args.seed)
