"""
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
"""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from replay import DiffIK, PANDA_XML, compress

OUT_DIR = Path("assets/processed/sim")

TASKS = ("pick", "place", "pour")
COLORS = ("red", "blue")
RGBA = {"red": [0.85, 0.15, 0.15, 1], "blue": [0.15, 0.35, 0.85, 1]}

TABLE_Z = 0.40
CUP_H, CUP_R = 0.09, 0.028
GRASP_H = 0.05               # grasp height above the cup's base
BOWL_R, BOWL_H = 0.06, 0.043
PLATE_R, PLATE_H = 0.05, 0.006
N_BEADS, BEAD_R = 3, 0.007

POLICY_HZ, CONTROL_HZ = 20, 100
MAX_STEP = 0.02              # metres of target motion per policy step
MAX_ROLL = 2.4               # radians of wrist roll at action = 1
MAX_LEAD = 0.05              # how far the target may run ahead of the hand
EPISODE_S = 20.0

# Side grasp: fingers point forward and 30 degrees down and close along y,
# like a hand holding a cup. A fully horizontal hand runs into the Panda's
# wrist limit. Columns are the hand's x, y, z axes in the world frame.
_P = np.radians(30)
R_SIDE = np.array([[np.sin(_P), 0, np.cos(_P)], [0, -1, 0], [np.cos(_P), 0, -np.sin(_P)]])
APPROACH = R_SIDE[:, 2]
Q_GUESS = np.array([0, -0.46, 0, -2.3, 0, 2.9, 0.79])
START_POS = np.array([0.50, 0.0, TABLE_Z + 0.20])


def _ring(body, radius, height, n, thickness, rgba, z0=0.0, **kw):
    """Approximate a hollow cylinder wall with n thin boxes."""
    half_w = radius * np.tan(np.pi / n)
    for k in range(n):
        a = 2 * np.pi * k / n
        r = radius - thickness / 2
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=[r * np.cos(a), r * np.sin(a), z0 + height / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                      size=[thickness / 2, half_w, height / 2], rgba=rgba, **kw)


def build_model():
    if not PANDA_XML.exists():
        raise SystemExit("Panda model missing. Run: bash sim/setup_assets.sh")
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(spec.keys):
        spec.delete(key)
    world = spec.worldbody
    world.add_light(pos=[0.4, -0.6, 2.0], dir=[0, 0.3, -1], diffuse=[0.9, 0.9, 0.9])
    world.add_light(pos=[0.4, 1.0, 1.6], dir=[0, -0.5, -1], diffuse=[0.4, 0.4, 0.4])
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
                   rgba=[0.33, 0.35, 0.36, 1])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.16, 0.18, 0.19], rgb2=[0.06, 0.07, 0.07], width=64, height=384)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX,
                   pos=[0.58, 0, TABLE_Z / 2], size=[0.30, 0.50, TABLE_Z / 2],
                   rgba=[0.62, 0.47, 0.33, 1])

    grip = dict(friction=[1.5, 0.02, 0.001], condim=4)
    for color in COLORS:
        cup = world.add_body(name=f"cup_{color}")
        cup.add_freejoint(name=f"cup_{color}")
        cup.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.003],
                     size=[CUP_R, 0.003, 0], mass=0.012, rgba=RGBA[color], **grip)
        _ring(cup, CUP_R, CUP_H - 0.006, 8, 0.004, RGBA[color], z0=0.006,
              mass=0.006, **grip)
        for i in range(N_BEADS):
            bead = world.add_body(name=f"bead_{color}_{i}")
            bead.add_freejoint(name=f"bead_{color}_{i}")
            bead.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BEAD_R, 0, 0],
                          mass=0.002, rgba=[1.0, 0.85, 0.2, 1])

    plate = world.add_body(name="plate", mocap=True)
    plate.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLATE_R, PLATE_H / 2, 0],
                   rgba=[0.2, 0.7, 0.3, 1])
    bowl = world.add_body(name="bowl", mocap=True)
    white = [0.95, 0.95, 0.95, 1]
    bowl.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, 0.0015],
                  size=[BOWL_R, 0.0015, 0], rgba=white)
    _ring(bowl, BOWL_R, BOWL_H - 0.003, 12, 0.004, white, z0=0.003)

    spec.body("hand").add_site(name="grasp", pos=[0, 0, 0.1])
    cam = world.add_camera(name="front", pos=[1.30, -0.62, 0.98])
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam.targetbody = "plate"
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
    return spec.compile()


def _quat(mat):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(mat).reshape(-1))
    return q


def _roll_mat(roll):
    c, s = np.cos(roll), np.sin(roll)
    return R_SIDE @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class HouseholdEnv:
    def __init__(self, seed=0):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.site = m.site("grasp").id
        self.fingers = [m.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.cup_adr = {c: m.joint(f"cup_{c}").qposadr[0] for c in COLORS}
        self.cup_body = {c: m.body(f"cup_{c}").id for c in COLORS}
        self.bead_adr = {c: [m.joint(f"bead_{c}_{i}").qposadr[0] for i in range(N_BEADS)]
                         for c in COLORS}
        self.bead_body = {c: [m.body(f"bead_{c}_{i}").id for i in range(N_BEADS)]
                          for c in COLORS}
        self.mocap = {n: m.body(n).mocapid[0] for n in ("plate", "bowl")}
        self.substeps = int(round(1 / CONTROL_HZ / m.opt.timestep))
        self.q_start = self._solve_start()
        self.renderer = None

    def _solve_start(self):
        """Joint configuration that puts the hand at START_POS in the side-grasp pose."""
        m, d = self.model, self.data
        d.qpos[:7] = Q_GUESS
        jac = np.zeros((6, m.nv))
        target = _quat(R_SIDE)
        lo, hi = m.jnt_range[:7, 0], m.jnt_range[:7, 1]
        for _ in range(300):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = np.zeros(6)
            err[:3] = START_POS - d.site_xpos[self.site]
            neg, dq = np.zeros(4), np.zeros(4)
            mujoco.mju_negQuat(neg, _quat(d.site_xmat[self.site]))
            mujoco.mju_mulQuat(dq, target, neg)
            mujoco.mju_quat2Vel(err[3:], dq, 1.0)
            mujoco.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
            J = jac[:, :7]
            dq7 = 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            d.qpos[:7] = np.clip(d.qpos[:7] + dq7, lo, hi)
        return d.qpos[:7].copy()

    # ── Episode setup ────────────────────────────────────────────────
    def reset(self, task=None, color=None):
        m, d, rng = self.model, self.data, self.rng
        self.task = task or rng.choice(TASKS)
        self.color = color or rng.choice(COLORS)
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = self.q_start
        d.qpos[self.fingers] = 0.04
        d.ctrl[:7] = self.q_start
        d.ctrl[7] = 255

        # Two cup slots near the robot; which colour sits where is random.
        slots = [np.array([rng.uniform(0.50, 0.58), rng.uniform(-0.26, -0.16)]),
                 np.array([rng.uniform(0.50, 0.58), rng.uniform(-0.06, 0.04)])]
        if rng.random() < 0.5:
            slots.reverse()
        for c, xy in zip(COLORS, slots):
            a = self.cup_adr[c]
            d.qpos[a:a + 7] = [xy[0], xy[1], TABLE_Z + 0.001, 1, 0, 0, 0]
            for i, b in enumerate(self.bead_adr[c]):
                ang = 2 * np.pi * i / N_BEADS
                d.qpos[b:b + 7] = [xy[0] + 0.011 * np.cos(ang), xy[1] + 0.011 * np.sin(ang),
                                   TABLE_Z + 0.016, 1, 0, 0, 0]
        d.mocap_pos[self.mocap["plate"]] = [rng.uniform(0.50, 0.60), rng.uniform(0.16, 0.22),
                                            TABLE_Z + PLATE_H / 2]
        d.mocap_pos[self.mocap["bowl"]] = [rng.uniform(0.50, 0.60), rng.uniform(0.36, 0.42),
                                           TABLE_Z]
        mujoco.mj_forward(m, d)

        self.ik = DiffIK(m)
        self.ik.q_null = self.q_start.copy()
        self.ik.q_cmd = self.q_start.copy()
        self.target_pos = d.site_xpos[self.site].copy()
        self.roll_cmd = 0.0
        self.grip_open = True
        self.t = 0
        self.hold = 0
        self.prev_width = self.finger_width()
        for _ in range(10):          # let the beads settle
            self._control(self.target_pos, np.zeros(3))
        return self.obs()

    # ── State readers ────────────────────────────────────────────────
    def ee_pos(self):
        return self.data.site_xpos[self.site].copy()

    def finger_width(self):
        return float(self.data.qpos[self.fingers].sum())

    def cup_pos(self, c):
        return self.data.xpos[self.cup_body[c]].copy()

    def cup_up(self, c):
        return self.data.xmat[self.cup_body[c]].reshape(3, 3)[:, 2].copy()

    def bead_pos(self, c):
        return self.data.xpos[self.bead_body[c]].copy()

    def plate_pos(self):
        return self.data.mocap_pos[self.mocap["plate"]].copy()

    def bowl_pos(self):
        return self.data.mocap_pos[self.mocap["bowl"]].copy()

    def roll(self):
        rel = R_SIDE.T @ self.data.site_xmat[self.site].reshape(3, 3)
        return float(np.arctan2(rel[1, 0], rel[0, 0]))

    def beads_in_bowl(self, c):
        rel = self.bead_pos(c) - self.bowl_pos()
        inside = (np.linalg.norm(rel[:, :2], axis=1) < BOWL_R - 0.004) & (rel[:, 2] < BOWL_H)
        return int(inside.sum())

    def obs(self):
        ee = self.ee_pos()
        width = self.finger_width()
        parts = [ee, self.target_pos - ee,
                 [self.roll(), self.roll_cmd, width * 10, (width - self.prev_width) * 100]]
        for c in COLORS:
            cup = self.cup_pos(c)
            parts += [cup - ee, cup, self.cup_up(c), self.bead_pos(c).mean(axis=0) - cup]
        parts += [self.plate_pos() - ee, self.bowl_pos() - ee]
        return np.concatenate(parts).astype(np.float32)

    # ── Stepping ─────────────────────────────────────────────────────
    def _control(self, target, target_vel):
        d = self.data
        dt = 1 / CONTROL_HZ
        d.ctrl[:7] = self.ik.step(d, target, target_vel, _quat(_roll_mat(self.roll_cmd)), dt)
        d.ctrl[7] = 255 if self.grip_open else 0
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, d)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        self.prev_width = self.finger_width()
        ee = self.ee_pos()
        new_target = self.target_pos + action[:3] * MAX_STEP
        new_target = np.clip(new_target, ee - MAX_LEAD, ee + MAX_LEAD)
        new_target[2] = max(new_target[2], TABLE_Z + 0.035)
        self.roll_cmd = float(action[3]) * MAX_ROLL
        self.grip_open = action[4] > 0

        n = CONTROL_HZ // POLICY_HZ
        vel = (new_target - self.target_pos) * POLICY_HZ
        for k in range(1, n + 1):    # interpolate so the IK sees a smooth target
            self._control(self.target_pos + (new_target - self.target_pos) * k / n, vel)
        self.target_pos = new_target
        self.t += 1

        self.hold = self.hold + 1 if self._goal_met() else 0
        success = self.hold >= POLICY_HZ // 2          # goal held for 0.5 s
        done = success or self.t >= EPISODE_S * POLICY_HZ
        return self.obs(), success, done

    def _goal_met(self):
        c = self.color
        cup, up = self.cup_pos(c), self.cup_up(c)
        if self.task == "pick":
            near_hand = np.linalg.norm(cup + [0, 0, GRASP_H] - self.ee_pos()) < 0.04
            return cup[2] > TABLE_Z + 0.08 and up[2] > 0.9 and near_hand
        if self.task == "place":
            plate = self.plate_pos()
            on_plate = (np.linalg.norm(cup[:2] - plate[:2]) < 0.03
                        and abs(cup[2] - (TABLE_Z + PLATE_H)) < 0.01 and up[2] > 0.97)
            released = (self.finger_width() > 0.07
                        and np.linalg.norm(cup + [0, 0, GRASP_H] - self.ee_pos()) > 0.06)
            return on_plate and released
        return self.beads_in_bowl(c) >= 2

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 720, 960)
        self.renderer.update_scene(self.data, camera="front")
        return self.renderer.render()


class ScriptedExpert:
    """Waypoint state machine that solves each task from simulator state."""

    POUR_ROLL = -1.0    # action value; the roll direction with wrist range to spare

    def __init__(self, env):
        self.env = env
        self.phase = 0
        self.wait = 0

    def _toward(self, wp, roll=0.0, grip=1.0, tol=0.008):
        env = self.env
        delta = (wp - env.target_pos) / MAX_STEP
        norm = np.linalg.norm(delta)
        if norm > 1:
            delta /= norm
        reached = np.linalg.norm(wp - env.ee_pos()) < tol
        return np.array([*delta, roll, grip]), reached

    def act(self):
        env = self.env
        cup = env.cup_pos(env.color)
        grasp = np.array([cup[0], cup[1], TABLE_Z + GRASP_H])
        ee = env.ee_pos()
        steady = abs(env.finger_width() - env.prev_width) < 2e-4
        p = self.phase

        if p == 0:      # line up behind the cup at grasp height
            a, ok = self._toward(grasp - 0.11 * APPROACH, tol=0.012)
        elif p == 1:    # slide forward around the cup
            a, ok = self._toward(grasp)
        elif p == 2:    # close and wait for the fingers to stop
            a, _ = self._toward(env.target_pos, grip=-1)
            self.wait += 1
            ok = self.wait > 4 and steady
        elif p == 3:    # lift
            a, ok = self._toward(np.array([ee[0], ee[1], TABLE_Z + 0.21]), grip=-1, tol=0.012)
            if env.task == "pick":
                ok = False
        elif env.task == "place":
            plate = env.plate_pos()
            above = np.array([plate[0], plate[1], TABLE_Z + 0.21])
            down = np.array([plate[0], plate[1], TABLE_Z + PLATE_H + GRASP_H + 0.004])
            if p == 4:
                a, ok = self._toward(above, grip=-1, tol=0.006)
            elif p == 5:
                a, ok = self._toward(down, grip=-1, tol=0.005)
            elif p == 6:    # release
                a, _ = self._toward(env.target_pos, grip=1)
                self.wait += 1
                ok = self.wait > 4 and steady
            else:           # back away
                a, ok = self._toward(down - 0.12 * APPROACH, grip=1)
                ok = False
        else:   # pour
            bowl = env.bowl_pos()
            # Put the tipped cup's mouth over the bowl centre.
            mouth = (_roll_mat(self.POUR_ROLL * MAX_ROLL) @ R_SIDE.T) @ [0, 0, CUP_H - GRASP_H]
            over = np.array([bowl[0] - mouth[0], bowl[1] - mouth[1], TABLE_Z + 0.16])
            if p == 4:
                a, ok = self._toward(over, grip=-1, tol=0.006)
            elif p == 5:    # tip until the beads are out
                a, _ = self._toward(over, roll=self.POUR_ROLL, grip=-1)
                self.wait += 1
                ok = env.beads_in_bowl(env.color) >= 2 or self.wait > 80
            else:           # back upright
                a, ok = self._toward(over, roll=0.0, grip=-1)
                ok = False

        if ok:
            self.phase += 1
            self.wait = 0
        return a


def run_expert(env, task, color=None, frames=None):
    env.reset(task, color)
    expert = ScriptedExpert(env)
    done = success = False
    while not done:
        _, success, done = env.step(expert.act())
        if frames is not None and env.t % 2 == 0:
            frames.append(env.render())
    return success


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    env = HouseholdEnv(seed=0)
    if args.video:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / "tasks_expert.mp4"
        frames = []
        for task, color in zip(TASKS, ("red", "blue", "red")):
            ok = run_expert(env, task, color, frames)
            print(task, color, "success" if ok else "FAIL")
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), POLICY_HZ / 2, (960, 720))
        for f in frames:
            w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        w.release()
        compress(path)
        print("Saved", path)
    else:
        for task in TASKS:
            wins = sum(run_expert(env, task) for _ in range(args.episodes))
            print(f"{task:6s} expert success {wins}/{args.episodes}")
