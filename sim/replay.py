"""
replay.py
─────────
Track a retargeted hand trajectory with a simulated Franka Panda in MuJoCo.

The arm is driven closed-loop: every control step reads the simulated joint
state, solves damped least-squares differential inverse kinematics toward the
current end-effector target, and sends joint position commands to the Panda's
actuators. The gripper follows the human pinch signal.

Outputs (assets/processed/sim/):
  <clip>_<hand>_rollout.npz    states and actions per control step
  <clip>_<hand>_report.json    tracking error and limit statistics
  <clip>_<hand>_sim.mp4        source video and simulation side by side (--video)

Setup (once):
  bash sim/setup_assets.sh     # fetches the Panda model from MuJoCo Menagerie

Usage:
  python sim/retarget.py WashingCup --hand right
  python sim/replay.py   WashingCup --hand right --video
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
PANDA_XML = SIM_DIR / "third_party/mujoco_menagerie/franka_emika_panda/panda.xml"
OUT_DIR = Path("assets/processed/sim")
VIDEO_DIR = Path("assets/videos")

HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
CONTROL_HZ = 100
RAMP_S = 2.0            # time to move from home to the first target

# Differential IK gains
DAMPING = 1e-2
KP_POS, KP_ORI = 12.0, 6.0
KP_NULL = 0.5
MAX_JOINT_SPEED = 2.0   # rad/s, just under the Panda's slowest joint limit
MAX_LEAD = 0.15         # rad, how far a joint command may lead the measured joint


def build_model():
    """Panda + table + cup + a marker showing the current target."""
    if not PANDA_XML.exists():
        raise SystemExit("Panda model missing. Run: bash sim/setup_assets.sh")
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):   # the stock keyframe has no slot for the cup
        spec.delete(key)

    world = spec.worldbody
    world.add_light(pos=[0.4, -0.6, 2.0], dir=[0, 0.3, -1], diffuse=[0.9, 0.9, 0.9])
    world.add_light(pos=[0.4, 1.0, 1.5], dir=[0, -0.5, -1], diffuse=[0.4, 0.4, 0.4])
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                   rgba=[0.85, 0.85, 0.82, 1])
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.55, 0, 0.11], size=[0.30, 0.45, 0.11],
                   rgba=[0.62, 0.47, 0.33, 1])

    cup = world.add_body(name="cup", pos=[0.55, 0.32, 0.27])
    cup.add_freejoint()
    cup.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.035, 0.05, 0],
                 mass=0.15, rgba=[0.2, 0.45, 0.8, 1])

    target = world.add_body(name="target", mocap=True)
    target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                    rgba=[0.9, 0.2, 0.2, 0.7], contype=0, conaffinity=0)

    hand = spec.body("hand")
    hand.add_site(name="grasp", pos=[0, 0, 0.1])

    cam = world.add_camera(name="front", pos=[1.45, -0.95, 1.05])
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = "link4"

    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
    return spec.compile()


class DiffIK:
    """Damped least-squares differential IK with a null-space pull toward home."""

    def __init__(self, model):
        self.model = model
        self.site = model.site("grasp").id
        self.jac = np.zeros((6, model.nv))
        self.lo = model.jnt_range[:7, 0]
        self.hi = model.jnt_range[:7, 1]
        self.q_null = HOME_Q.copy()   # posture the null space drifts toward
        self.q_cmd = HOME_Q.copy()

    def step(self, data, target_pos, target_vel, target_quat, dt):
        m = self.model
        err = np.zeros(6)
        # Feedforward on the target's velocity removes most of the tracking lag.
        err[:3] = target_vel + KP_POS * (target_pos - data.site_xpos[self.site])

        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[self.site])
        neg = np.zeros(4)
        mujoco.mju_negQuat(neg, quat)
        dq = np.zeros(4)
        mujoco.mju_mulQuat(dq, target_quat, neg)
        mujoco.mju_quat2Vel(err[3:], dq, 1.0)
        err[3:] *= KP_ORI

        mujoco.mj_jacSite(m, data, self.jac[:3], self.jac[3:], self.site)
        J = self.jac[:, :7]
        JJt = J @ J.T + DAMPING * np.eye(6)
        qvel = J.T @ np.linalg.solve(JJt, err)
        # Null space: drift back toward the home posture without moving the hand.
        null = np.eye(7) - np.linalg.pinv(J) @ J
        qvel += null @ (KP_NULL * (self.q_null - data.qpos[:7]))

        peak = np.abs(qvel).max()
        if peak > MAX_JOINT_SPEED:
            qvel *= MAX_JOINT_SPEED / peak
        # Integrate the command, not the measured state: the Panda's position
        # actuators need a standing offset to produce torque, so stepping from
        # the measured joints would cut the effective gain about tenfold.
        # The command is kept near the measured joints so it cannot wind up.
        q = data.qpos[:7]
        self.q_cmd = np.clip(self.q_cmd + qvel * dt, q - MAX_LEAD, q + MAX_LEAD)
        self.q_cmd = np.clip(self.q_cmd, self.lo, self.hi)
        return self.q_cmd.copy()


def side_by_side(source, sim_rgb, palm_px, src_size, label):
    """Source frame (with the tracked palm marked) next to the simulation frame."""
    h = sim_rgb.shape[0]
    w = int(source.shape[1] * h / source.shape[0])
    left = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
    if np.all(np.isfinite(palm_px)):
        x = int(palm_px[0] * w / src_size[0])
        y = int(palm_px[1] * h / src_size[1])
        cv2.circle(left, (x, y), 9, (40, 40, 230), -1, cv2.LINE_AA)
        cv2.circle(left, (x, y), 9, (255, 255, 255), 2, cv2.LINE_AA)
    right = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(right, label, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (240, 240, 240), 2, cv2.LINE_AA)
    return np.hstack([left, right])


def compress(path: Path):
    """Re-encode to H.264 if ffmpeg is installed; OpenCV's mp4v files are huge."""
    if not shutil.which("ffmpeg"):
        return
    tmp = path.with_suffix(".tmp.mp4")
    done = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                           "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
                           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(tmp)])
    if done.returncode == 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)


def replay(clip: str, hand: str = "right", video: bool = False):
    traj = np.load(OUT_DIR / f"{clip}_{hand}_traj.npz")
    t_src, ee_ref, grip_ref = traj["t"], traj["ee_pos"], traj["gripper"]
    fps = float(traj["fps"])

    model = build_model()
    data = mujoco.MjData(model)
    data.qpos[:7] = HOME_Q
    data.qpos[7:9] = 0.04
    data.ctrl[:7] = HOME_Q
    data.ctrl[7] = 255
    mujoco.mj_forward(model, data)

    ik = DiffIK(model)
    site = ik.site
    home_pos = data.site_xpos[site].copy()
    home_quat = np.zeros(4)
    mujoco.mju_mat2Quat(home_quat, data.site_xmat[site])

    dt = 1.0 / CONTROL_HZ
    substeps = int(round(dt / model.opt.timestep))
    steps = int((RAMP_S + t_src[-1]) * CONTROL_HZ)
    arm_dofs = [model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]

    writer = renderer = cap = None
    if video:
        renderer = mujoco.Renderer(model, 480, 640)
        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{clip}.mp4"))
        if not cap.isOpened():
            cap = None
    src_frame, src_idx = None, -1
    src_size = (int(cap.get(3)), int(cap.get(4))) if cap else (1, 1)

    log = {k: [] for k in ("t", "qpos", "qvel", "ee_pos", "ee_target",
                           "action_q", "action_grip", "in_clip")}
    prev_target = home_pos.copy()
    for k in range(steps):
        t = k * dt
        if t < RAMP_S:   # smooth approach from home to the first target
            s = t / RAMP_S
            s = 3 * s**2 - 2 * s**3
            target = (1 - s) * home_pos + s * ee_ref[0]
            grip = 1.0
        else:
            tc = t - RAMP_S
            target = np.array([np.interp(tc, t_src, ee_ref[:, d]) for d in range(3)])
            grip = float(np.interp(tc, t_src, grip_ref))

        target_vel = (target - prev_target) / dt
        prev_target = target
        q_cmd = ik.step(data, target, target_vel, home_quat, dt)
        data.ctrl[:7] = q_cmd
        data.ctrl[7] = 255 * grip
        data.mocap_pos[0] = target
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        log["t"].append(t)
        log["qpos"].append(data.qpos[:9].copy())
        log["qvel"].append(data.qvel[arm_dofs].copy())
        log["ee_pos"].append(data.site_xpos[site].copy())
        log["ee_target"].append(target)
        log["action_q"].append(q_cmd)
        log["action_grip"].append(grip)
        log["in_clip"].append(t >= RAMP_S)

        # One video frame per source frame, once the clip has started.
        if video and t >= RAMP_S:
            want = int((t - RAMP_S) * fps)
            if want > src_idx:
                if cap:
                    while src_idx < want:
                        ok, frame = cap.read()
                        src_idx += 1
                        if ok:
                            src_frame = frame
                else:
                    src_idx = want
                renderer.update_scene(data, camera="front")
                sim_rgb = renderer.render()
                err_mm = 1000 * np.linalg.norm(target - data.site_xpos[site])
                label = f"Franka Panda (MuJoCo)  err {err_mm:4.1f} mm"
                if src_frame is not None:
                    palm = traj["palm_px"][min(want, len(traj["palm_px"]) - 1)]
                    out = side_by_side(src_frame, sim_rgb, palm, src_size, label)
                else:
                    out = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
                if writer is None:
                    path = OUT_DIR / f"{clip}_{hand}_sim.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (out.shape[1], out.shape[0]))
                writer.write(out)

    if writer:
        writer.release()
        compress(OUT_DIR / f"{clip}_{hand}_sim.mp4")
    if cap:
        cap.release()

    log = {k: np.array(v) for k, v in log.items()}
    m = log["in_clip"]
    err = np.linalg.norm(log["ee_pos"][m] - log["ee_target"][m], axis=1)
    q = log["qpos"][m][:, :7]
    margin = np.minimum(q - ik.lo, ik.hi - q)
    report = {
        "clip": clip, "hand": hand, "robot": "Franka Emika Panda (MuJoCo Menagerie)",
        "controller": "damped least-squares differential IK, joint position actuators",
        "control_hz": CONTROL_HZ, "duration_s": round(float(t_src[-1]), 2),
        "tracking_error_mm": {
            "mean": round(1000 * float(err.mean()), 2),
            "rmse": round(1000 * float(np.sqrt((err**2).mean())), 2),
            "p95": round(1000 * float(np.percentile(err, 95)), 2),
            "max": round(1000 * float(err.max()), 2),
        },
        "within_10mm_pct": round(100 * float((err < 0.010).mean()), 1),
        "within_20mm_pct": round(100 * float((err < 0.020).mean()), 1),
        "peak_joint_speed_rad_s": round(float(np.abs(log["qvel"][m]).max()), 2),
        "at_joint_limit_pct": round(100 * float((margin.min(axis=1) < 1e-3).mean()), 2),
        "retarget": json.loads(str(traj["stats"])),
    }
    np.savez_compressed(OUT_DIR / f"{clip}_{hand}_rollout.npz", **log)
    (OUT_DIR / f"{clip}_{hand}_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Replay a retargeted hand trajectory on a simulated Panda.")
    ap.add_argument("clip")
    ap.add_argument("--hand", default="right", choices=["left", "right"])
    ap.add_argument("--video", action="store_true", help="Write a side-by-side mp4")
    args = ap.parse_args()
    print(json.dumps(replay(args.clip, args.hand, args.video), indent=2))
