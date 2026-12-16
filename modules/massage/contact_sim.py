"""MuJoCo plant for the four-stage admittance preview. No device access."""
import mujoco as mj
import numpy as np

from .physics import FINGERS, Shoulder, scene


def fixture_surface():
    # Local origin is the top of the target ellipsoid, +Z the measured normal.
    patch = Shoulder.fit(np.array([4., 3.]))
    patch.center = np.array([0., 0., -patch.radii[2]])
    return patch


def make_scene(frame, height_mm):
    patch = fixture_surface()
    tf = np.eye(4)
    tf[:3, :3] = frame["R_base_task"]
    tf[:3, 3] = frame["surface_point_base"] + tf[:3, 2] * height_mm / 1000.
    return scene(patch, fixture_pose=tf, contact_vertices=frame.get("contact_vertices"),
                 palmar=frame.get("palmar", False))


class ContactPlant:
    """Sample the wrench on the fingers, about the moving flange in world axes."""

    def __init__(self, model, initial, dt, patch_normals=None):
        self.model = m = model
        self.steps = round(dt / m.opt.timestep)
        if self.steps < 1 or not np.isclose(self.steps * m.opt.timestep, dt):
            raise ValueError("控制周期必须为物理步长的正整数倍")
        self.shoulder = m.geom("shoulder").id
        self.fixture = m.body("mannequin").id
        self.finger = np.full(m.ngeom, -1)
        for gid, bid in enumerate(m.geom_bodyid):
            for i, name in enumerate(FINGERS):
                if m.body(bid).name.startswith(f"right_{name}_link_"):
                    self.finger[gid] = i
        self.data = d = mj.MjData(m)
        d.qpos[:] = initial
        cols = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        d.ctrl[:] = initial[cols]
        mj.mj_forward(m, d)
        self.wrench = np.zeros(6)
        self.loads = np.zeros(5)
        self.finger_force = np.zeros((5, 3))
        self.other = 0.
        self.caps = {m.geom(g).name: g for g in range(m.ngeom) if m.geom(g).name.startswith("cap_")}
        from .palmar import MAX_ANGLE_DEG
        self.pad_cos = np.cos(np.deg2rad(MAX_ANGLE_DEG))
        self.palmar = "cap_0" in self.caps and m.geom("cap_0").type[0] == mj.mjtGeom.mjGEOM_ELLIPSOID
        self.pad_loads = np.zeros(5)
        self.patch_normals = patch_normals
        self.on_patch = np.zeros(5)
        self.history = []

    def read(self, pose, _i):
        # Previous interval mean is the causal feedback for this tick.
        self.history.append((self.data.qpos.copy(), self.loads.copy(), self.other,
                             self.wrench.copy(), self.data.time, self.pad_loads.copy(), self.on_patch.copy(),
                             self.finger_force.copy()))
        return (self.wrench.reshape(2, 3) @ pose[:3, :3]).ravel()

    def advance(self, arm, hand):
        m, d = self.model, self.data
        d.ctrl[:6] = arm
        if hand is not None:
            d.ctrl[6:] = hand
        self.wrench.fill(0)
        self.loads.fill(0)
        self.finger_force.fill(0)
        self.pad_loads.fill(0)
        self.on_patch.fill(0)
        self.other = 0.
        local = np.zeros(6)
        for _ in range(self.steps):
            mj.mj_step(m, d)
            if not d.ncon:
                continue
            # Link6 is the Arm_Tip origin for this plan.
            origin = d.body("Link6").xpos
            for j, contact in enumerate(d.contact):
                a, b = contact.geom
                if m.geom_bodyid[a] != self.fixture and m.geom_bodyid[b] != self.fixture:
                    continue
                mj.mj_contactForce(m, d, j, local)
                # Contact normal points from geom 0 to geom 1. Frame axes are rows.
                idx = self.finger[b if a == self.shoulder else a]
                if self.shoulder not in (a, b) or idx < 0:
                    self.other += local[0] / self.steps
                    continue
                sign = 1 if a == self.shoulder else -1
                force, torque = (local.reshape(2, 3) @ contact.frame.reshape(3, 3)
                                 * (sign / self.steps))
                self.loads[idx] += local[0] / self.steps
                self.finger_force[idx] += force
                cap = self.caps.get(f"cap_{idx}")
                if cap in (a, b) and (not self.palmar or
                        -sign * contact.frame[:3] @ d.geom_xmat[cap].reshape(3, 3)[:, 1] >= self.pad_cos):
                    self.pad_loads[idx] += local[0] / self.steps
                    # Count only cap contacts within 20 degrees of the designated face.
                    if self.patch_normals is not None:
                        expected = self.patch_normals[1 if idx == 0 else 0]
                        if sign * contact.frame[:3] @ expected > .93969262:
                            self.on_patch[idx] += local[0] / self.steps
                self.wrench[:3] += force
                self.wrench[3:] += torque + np.cross(contact.pos - origin, force)
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError("MuJoCo 动力学出现警告或非有限状态")

    def result(self):
        return dict(zip(("sim_qpos", "finger_load_n", "other_contact_n",
                         "contact_wrench", "sim_time_s", "pad_load_n", "on_patch_n",
                         "finger_force_xyz_n"), map(np.asarray, zip(*self.history))))
