"""
libero_bc.py
────────────
A small image-based, language-conditioned behaviour cloning policy for the
LIBERO-Spatial benchmark, used as the baseline against pretrained SmolVLA.

  prepare   Download the LIBERO-Spatial demonstrations (432 episodes from the
            HuggingFaceVLA/libero dataset) and cache them at 128x128.
  train     ResNet-18 on two cameras + robot state + frozen MiniLM instruction
            embedding -> the next 10 actions.
  eval      Closed-loop rollouts in LIBERO: 10 tasks x N episodes from the
            benchmark's fixed initial states, 280-step limit.

Runs in the separate LIBERO environment (see sim/setup_libero.sh), not the
main pipeline environment.

Usage:
  python sim/libero_bc.py prepare
  python sim/libero_bc.py train --epochs 15
  python sim/libero_bc.py eval --episodes 10
"""

import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "third_party/libero_cfg"))

DATA_DIR = ROOT / "third_party/libero_data"
OUT_DIR = ROOT.parent / "assets/processed/sim"
CKPT = OUT_DIR / "libero_bc_policy.pt"
RESULTS = OUT_DIR / "libero_bc_results.json"

REPO = "HuggingFaceVLA/libero"
SUITE = "libero_spatial"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
IMG = 128
CHUNK = 10          # actions predicted per inference
EXECUTE = 5         # actions executed before predicting again
MAX_STEPS = 280     # LeRobot's limit for this suite
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def suite_tasks():
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[SUITE]()
    return suite, [suite.get_task(i).language for i in range(suite.n_tasks)]


@torch.no_grad()
def embed(texts):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    batch = tok(texts, return_tensors="pt", padding=True)
    hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)


# ── prepare ──────────────────────────────────────────────────────────
def prepare():
    import cv2
    import pandas as pd
    from huggingface_hub import hf_hub_download

    get = lambda f: hf_hub_download(REPO, f, repo_type="dataset")
    _, langs = suite_tasks()
    episodes = pd.read_parquet(get("meta/episodes/chunk-000/file-000.parquet"))
    episodes["task"] = episodes["tasks"].apply(lambda t: t[0])
    episodes = episodes[episodes["task"].isin(langs)]
    task_of = dict(zip(episodes["episode_index"], episodes["task"]))
    n = int(episodes["length"].sum())

    # The metadata's file index does not match the data files, so find the
    # files holding these episodes from each parquet footer (no full download).
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi, HfFileSystem
    fs = HfFileSystem()
    names = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith("data/") and f.endswith(".parquet"))

    def episode_range(name):
        with fs.open(f"datasets/{REPO}/{name}") as fh:
            md = pq.ParquetFile(fh).metadata
            col = md.schema.names.index("episode_index")
            stats = [md.row_group(g).column(col).statistics for g in range(md.num_row_groups)]
            return name, min(st.min for st in stats), max(st.max for st in stats)

    with ThreadPoolExecutor(16) as pool:
        ranges = list(pool.map(episode_range, names))
    wanted = np.array(sorted(task_of))
    files = [name for name, lo, hi in ranges if np.any((wanted >= lo) & (wanted <= hi))]
    print(f"{len(episodes)} episodes, {n} frames, {len(files)} of {len(names)} files")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    img = np.lib.format.open_memmap(DATA_DIR / "images.npy", "w+", np.uint8, (n, 2, IMG, IMG, 3))
    state = np.zeros((n, 8), np.float32)
    action = np.zeros((n, 7), np.float32)
    episode = np.zeros(n, np.int64)
    task = np.zeros(n, np.int64)

    def decode(cell):
        arr = cv2.imdecode(np.frombuffer(cell["bytes"], np.uint8), cv2.IMREAD_COLOR)
        return cv2.resize(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), (IMG, IMG), interpolation=cv2.INTER_AREA)

    i = 0
    for file in files:
        df = pd.read_parquet(get(file))
        df = df[df["episode_index"].isin(task_of)].sort_values(["episode_index", "frame_index"])
        cols = ["observation.images.image", "observation.images.image2",
                "observation.state", "action", "episode_index"]
        for im1, im2, st, act, ep in df[cols].itertuples(index=False, name=None):
            img[i, 0], img[i, 1] = decode(im1), decode(im2)
            state[i], action[i], episode[i] = st, act, ep
            task[i] = langs.index(task_of[ep])
            i += 1
        print(f"  file {file}: {i}/{n} frames")
    img.flush()
    np.savez(DATA_DIR / "meta.npz", state=state[:i], action=action[:i], episode=episode[:i],
             task=task[:i], n=i)
    print(f"Saved {i} frames to {DATA_DIR}")


# ── model ────────────────────────────────────────────────────────────
class ImageBC(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        self.encoder = net                                   # shared by both cameras
        self.cam = nn.Embedding(2, 512)                      # tells the cameras apart
        self.lang = nn.Sequential(nn.Linear(384, 128), nn.ReLU())
        self.state = nn.Sequential(nn.Linear(8, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(2 * 512 + 128 + 64, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, CHUNK * 7))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images, state, lang):
        """images: (B, 2, H, W, 3) uint8; state: (B, 8) normalised; lang: (B, 384)."""
        b = images.shape[0]
        x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
        feat = self.encoder((x - self.mean) / self.std).view(b, 2, 512) + self.cam.weight
        z = torch.cat([feat.flatten(1), self.lang(lang), self.state(state)], dim=-1)
        return self.head(z).view(b, CHUNK, 7)


def random_shift(images, pad=8):
    """Random translation by up to `pad` pixels, the standard image-BC augmentation."""
    b, c, h, w, _ = images.shape
    x = images.flatten(0, 1).permute(0, 3, 1, 2)
    x = nn.functional.pad(x, (pad,) * 4, mode="replicate")
    ox, oy = np.random.randint(0, 2 * pad + 1, 2)
    return x[:, :, oy:oy + h, ox:ox + w].permute(0, 2, 3, 1).view(b, c, h, w, 3)


# ── train ────────────────────────────────────────────────────────────
def train(epochs: int, batch: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    meta = np.load(DATA_DIR / "meta.npz")
    n = int(meta["n"])
    images = torch.from_numpy(np.load(DATA_DIR / "images.npy", mmap_mode="r")[:n].copy())
    state, action = torch.tensor(meta["state"]), torch.tensor(meta["action"])
    episode, task = meta["episode"], torch.tensor(meta["task"])
    _, langs = suite_tasks()
    lang = embed(langs)

    s_mean, s_std = state.mean(0), state.std(0) + 1e-6
    a_mean, a_std = action.mean(0), action.std(0) + 1e-6
    state_n, action_n = (state - s_mean) / s_std, (action - a_mean) / a_std

    # Targets: the next CHUNK actions, masked where they run past the episode.
    idx = np.arange(n)[:, None] + np.arange(CHUNK)[None]
    valid = (idx < n) & (episode[np.minimum(idx, n - 1)] == episode[:, None])
    idx, valid = torch.tensor(np.minimum(idx, n - 1)), torch.tensor(valid)

    model = ImageBC().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    total = epochs * (n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=total, pct_start=0.05)
    print(f"{n} frames, {epochs} epochs, {total} steps on {DEVICE}")
    t0 = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        running = 0.0
        for k in range(n // batch):
            b = perm[k * batch:(k + 1) * batch]
            pred = model(random_shift(images[b].to(DEVICE)), state_n[b].to(DEVICE),
                         lang[task[b]].to(DEVICE))
            target, mask = action_n[idx[b]].to(DEVICE), valid[b].to(DEVICE)
            loss = ((pred - target).abs().mean(-1) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
        print(f"epoch {epoch + 1:2d}  L1 {running / (n // batch):.4f}  {time.time() - t0:5.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "s_mean": s_mean, "s_std": s_std,
                    "a_mean": a_mean, "a_std": a_std, "epochs": epoch + 1}, CKPT)
    print(f"Saved {CKPT}")


# ── eval ─────────────────────────────────────────────────────────────
def quat_to_axis_angle(q):
    """Same conversion LeRobot applies to LIBERO's end-effector quaternion (x, y, z, w)."""
    w = float(np.clip(q[3], -1, 1))
    den = np.sqrt(1 - w * w)
    return np.zeros(3) if den < 1e-8 else q[:3] * 2 * np.arccos(w) / den


@torch.no_grad()
def evaluate(episodes: int, tasks):
    import cv2
    from lerobot.envs.libero import LiberoEnv

    ckpt = torch.load(CKPT, map_location="cpu")
    model = ImageBC()
    model.load_state_dict(ckpt["model"])
    model = model.to(DEVICE).eval()
    suite, langs = suite_tasks()
    lang = embed(langs).to(DEVICE)

    def observe(obs):
        # LIBERO renders upside down relative to the dataset; rotate 180 degrees.
        cams = [cv2.resize(np.ascontiguousarray(obs["pixels"][k][::-1, ::-1]), (IMG, IMG),
                           interpolation=cv2.INTER_AREA) for k in ("image", "image2")]
        rs = obs["robot_state"]
        st = np.concatenate([rs["eef"]["pos"], quat_to_axis_angle(rs["eef"]["quat"]),
                             rs["gripper"]["qpos"]]).astype(np.float32)
        return (torch.from_numpy(np.stack(cams))[None].to(DEVICE),
                ((torch.from_numpy(st) - ckpt["s_mean"]) / ckpt["s_std"])[None].to(DEVICE))

    results = {"suite": SUITE, "episodes_per_task": episodes, "max_steps": MAX_STEPS,
               "trained_epochs": ckpt["epochs"], "per_task": {}}
    for tid in tasks:
        env = LiberoEnv(suite, tid, SUITE, obs_type="pixels_agent_pos",
                        observation_width=256, observation_height=256)
        wins = 0
        for ep in range(episodes):
            env.init_state_id = ep                 # benchmark's fixed initial states
            obs, _ = env.reset(seed=1000 + ep)
            success = False
            for step in range(MAX_STEPS):
                if step % EXECUTE == 0:
                    imgs, st = observe(obs)
                    plan = (model(imgs, st, lang[tid:tid + 1])[0].cpu() * ckpt["a_std"]
                            + ckpt["a_mean"]).numpy()
                obs, _, terminated, _, info = env.step(plan[step % EXECUTE])
                if terminated:
                    success = bool(info["is_success"])
                    break
            wins += success
        env.close()
        results["per_task"][langs[tid]] = round(100 * wins / episodes, 1)
        print(f"task {tid}: {wins}/{episodes}  {langs[tid]}", flush=True)
        results["success_rate"] = round(float(np.mean(list(results["per_task"].values()))), 1)
        RESULTS.write_text(json.dumps(results, indent=2))
    print(f"Mean success {results['success_rate']}%  ->  {RESULTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--episodes", type=int, default=10)
    e.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train":
        train(args.epochs, args.batch, args.seed)
    else:
        evaluate(args.episodes, args.tasks)
