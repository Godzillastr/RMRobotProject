"""MuJoCo-only shoulder fixture, coupled IK and sampled tactile feedback."""

from dataclasses import dataclass
import importlib
import inspect
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d

from modules.sim_teleop.scene import build_scene, ARM_SEED, FINGERS, HAND_NAMES, numbers
from modules.offline_grasp.tactile_surface import palmar_pad_points
from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics
from .skill import TIPS
from . import bust

# Older open notebooks reload physics without reloading its visual dependency.
# Refresh only the legacy interface, and keep subsequent calls late-bound.
if "contact_vertices" not in inspect.signature(bust.add_visual).parameters:
    importlib.reload(bust)

RADIUS = 0.010


@dataclass
class Shoulder:
    center: np.ndarray
    radii: np.ndarray

    @classmethod
    def fit(cls, curvature, width=1.0, height=0.0):
        # Apex curvature of ellipsoid = rz / r_xy**2. Regularize extrapolation
        # outside the observed patch with a broad shoulder prior.
        rz = 0.095
        xy = np.sqrt(
            rz / (0.25 * np.clip(curvature[::-1], 1, 10) + 0.75 * np.array([3.0, 4.0]))
        )
        return cls(np.array([-0.017, 0.534, 0.455 + height]), np.r_[xy * width, rz])

    def query(self, point_world, frame_index=0):
        from modules.offline_grasp.tactile_surface import SurfaceHit

        p, n = self.project(point_world[None, :2])
        center = p[0] + RADIUS * n[0]
        return SurfaceHit(center, n[0], float((point_world - center) @ n[0]))

    def project(self, xy):
        uv = (xy - self.center[:2]) / self.radii[:2]
        d = 1 - (uv**2).sum(axis=-1)
        if np.any(d < 0.10):
            raise ValueError("Target outside upper shoulder patch")
        rel = np.column_stack((uv, np.sqrt(d))) * self.radii
        normals = rel / self.radii**2
        return rel + self.center, normals / np.linalg.norm(
            normals, axis=1, keepdims=True
        )


def scene(surface, *, fixture_pose=None, contact_vertices=None, palmar=False):
    base = build_scene()
    root = ET.fromstring(base.xml)
    world = root.find("worldbody")
    for name in ("cube", "cube_reference", "worktable_frame"):
        world.remove(world.find(f"body[@name='{name}']"))
    asset = root.find("asset")
    asset.remove(asset.find("mesh[@name='cube_stl']"))
    # An array is represented by a compliant fingertip cap. Keep the remaining
    # links collidable so unintended contact can be counted separately.
    pads = palmar_pad_points(base.model)
    if palmar:
        from .palmar import RADII
    else:
        pads[:, 0] += [0.013, 0.002, 0.002, 0.002, 0.002]
    for i, f in enumerate(FINGERS):
        body = world.find(f".//body[@name='right_{f}_link_4']")
        ET.SubElement(
            body,
            "geom",
            name=f"cap_{i}",
            type="ellipsoid" if palmar else "sphere",
            size=numbers(RADII[i]) if palmar else str(RADIUS),
            pos=numbers(pads[i]),
            rgba=".1 .7 .68 1",
            mass=".001",
            contype="1",
            conaffinity="2",
            friction=".35 .002 .0001",
            solref=".012 1",
            solimp=".8 .94 .003",
            priority="2",
        )
    c = surface.center

    def part(name, offset, radii):
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="ellipsoid",
            size=numbers(radii),
            pos=numbers(c + offset),
            rgba="0 0 0 0",
            contype="2",
            conaffinity="1",
            friction=".45 .002 .0001",
            solref=".012 1",
        )

    part("shoulder", [0, 0, 0], surface.radii)
    part("bust", [-0.155, 0.027, -0.14], [0.29, 0.12, 0.176])
    part("far_shoulder", [-0.32, 0.03, -0.015], [0.14, 0.108, 0.097])
    part("neck", [-0.218, 0.05, 0.061], [0.056, 0.06, 0.11])
    part("head", [-0.218, 0.055, 0.205], [0.084, 0.098, 0.12])
    part("nose", [-0.218, 0.15, 0.19], [0.019, 0.022, 0.024])
    for x in (-0.304, -0.132):
        part("ear" + str(x), [x, 0.048, 0.196], [0.012, 0.019, 0.032])
    if contact_vertices is not None:
        # A finite convex shoulder/back patch. Keep the other body collision proxies.
        ET.SubElement(asset, "mesh", name="two_faces", vertex=numbers(contact_vertices.ravel()))
        geom = world.find("geom[@name='shoulder']")
        del geom.attrib["size"]
        geom.attrib.update(type="mesh", mesh="two_faces", pos="0 0 0")
    bust.add_visual(root, surface, contact_vertices=contact_vertices)
    if fixture_pose is not None:
        from scipy.spatial.transform import Rotation
        from modules.algorithm.geometry import check_SE3

        tf = check_SE3(fixture_pose)
        quat = Rotation.from_matrix(tf[:3, :3]).as_quat()[[3, 0, 1, 2]]
        fixture = ET.SubElement(world, "body", name="mannequin",
                                pos=numbers(tf[:3, 3]), quat=numbers(quat))
        for geom in world.findall("geom"):
            if geom.get("name") != "floor":
                world.remove(geom)
                fixture.append(geom)
    xml = ET.tostring(root, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    kin = ArmHandKinematics(
        model, dict(control_names=HAND_NAMES, tip_offsets_m=dict(zip(FINGERS, pads)))
    )
    return model, kin, xml


def skeleton_cycle(skill, surface, kin, uv=(0.0, 0.0), task=None):
    """Adapt the periodic recording to the offline grasp solver."""
    from modules.offline_grasp.targets import notebook_settings
    from scripts.replay_rm65_gaia_demo import palm_frame
    from scripts.rm65_gaia_skeleton_solver import SolverSettings, solve_skeleton_replay

    xyz = np.delete(skill["xyz"], 17, axis=1)
    r = skill["wrist_r"]
    points = (xyz - xyz[:, :1]) @ r
    ref = kin.evaluate(np.r_[ARM_SEED, np.zeros(16)])
    robot = np.vstack(
        [ref["wrist"], *[kin.data.body(f"right_{f}_link_1").xpos for f in FINGERS[1:]]]
    )
    alignment = (
        palm_frame(np.median(points[:, [0, 5, 9, 13, 17]], axis=0))
        @ palm_frame((robot - ref["wrist"]) @ ref["wrist_rotation"]).T
    )
    center = surface.center[:2] + surface.radii[:2] * uv
    wrist = xyz[:, 0] + np.r_[center, surface.center[2] + surface.radii[2] + RADIUS]
    manifest = dict(
        control_names=HAND_NAMES,
        joint_names=list(HAND_NAMES),
        tip_offsets_m=dict(zip(FINGERS, kin.offsets)),
        scale=0.90,
    )
    # Solve across phase zero. Discard warmup and trailing spline edges.
    n = len(xyz)
    idx = np.arange(3 * n) % n
    settings = SolverSettings(**notebook_settings()["solver_settings"])

    def solve(indices, seed, guide):
        return solve_skeleton_replay(
            kin.model,
            manifest,
            np.tile(seed[6:], (len(indices), 1)),
            points[indices],
            wrist[indices],
            r[indices],
            r[indices] @ alignment,
            np.arange(len(indices)) * skill["period"] / n,
            skill["bone_rotations"][indices],
            arm_seed=seed[:6],
            settings=settings,
            tactile_guide=dict(
                surface=surface,
                activation=skill["activation"][indices],
                contact_weight=np.ones((len(indices), 5)),
                pad_locals_m=kin.offsets,
                target_force_n=0.0,
                shoulder_task=guide,
            ),
        )

    # Estimate a reachable reference for wrist excursions and distal frame offsets.
    seed_solution = solve(np.arange(6), np.r_[ARM_SEED, np.zeros(16)], None)
    seed = seed_solution["qpos"][0, kin.addresses]
    result = solve(idx, seed, task)
    q = result["qpos"][n : 2 * n, kin.addresses]
    targets = result["tactile_surface_targets"][n : 2 * n]
    normals = result["tactile_surface_normals"][n : 2 * n]
    return (
        (q, targets, normals),
        result["observed"][n : 2 * n],
        result["bone_target_rot"][n : 2 * n, 2::3],
    )


def plan(skill, surface, kin, uv=(0.0, 0.0)):
    """Legacy position-only Dec 12 simulation."""
    xyz = skill["xyz"]
    tips = xyz[:, TIPS]
    # Map human hand span onto Gaia. Preserve phase-dependent finger spread
    # and the wrist path, replacing absolute depth by contact geometry.
    center = surface.center[:2] + surface.radii[:2] * uv
    xy = center + (tips[:, :, :2] - tips[:, :, :2].mean((0, 1))) * 0.90
    xy[:, 1:, 0] += np.array([-0.014, 0, 0.006, 0.013])
    xy[:, 0, :] += [-0.008, 0.022]
    wrist = (
        xyz[:, 0]
        - xyz[:, 0].mean(0)
        + np.r_[center + [0.017, -0.196], surface.center[2] + 0.126]
    )
    q0 = np.r_[ARM_SEED, np.zeros(16)]
    q = q0.copy()
    rot = kin.evaluate(q)["wrist_rotation"]
    anchor = q0.copy()
    trajectory, targets, normals = [], [], []
    for i in list(range(len(xy))) * 3:
        p, n = surface.project(xy[i])
        target = p + RADIUS * n

        def costs(v, jac=False):
            k = kin.evaluate(v, derivatives=jac)
            if jac:
                return np.vstack(
                    [
                        k["tip_jac"].reshape(-1, 22) / 0.001,
                        np.cross(
                            k["bone_jac"][2::3].transpose(0, 2, 1),
                            k["bones"][2::3, None, :, 1],
                        )
                        .transpose(0, 2, 1)
                        .reshape(-1, 22)
                        / 0.15,
                        k["wrist_jac"] / 0.010,
                        np.cross(
                            k["wrist_rotation_jac"].T[:, None, :], k["wrist_rotation"].T
                        )
                        .reshape(22, 9)
                        .T
                        / 0.45,
                        np.eye(22) * 3,
                        np.eye(22) * 1.2,
                    ]
                )
            return np.r_[
                ((k["tips"] - target) / 0.001).ravel(),
                ((k["bones"][2::3, :, 1] + n) / 0.15).ravel(),
                (k["wrist"] - wrist[i]) / 0.010,
                ((k["wrist_rotation"] - rot).T / 0.45).ravel(),
                3 * (v - anchor),
                1.2 * (v - q),
            ]

        result = least_squares(
            costs,
            q,
            jac=lambda v: costs(v, True),
            bounds=kin.bounds,
            max_nfev=100,
            ftol=1e-6,
        )
        if not result.success:
            raise RuntimeError(result.message)
        q = result.x
        if not trajectory:
            anchor = q.copy()
        trajectory.append(q)
        targets.append(target)
        normals.append(n)
    moves = gaussian_filter1d(trajectory[-len(xy) :], 1.0, axis=0, mode="wrap")
    return moves, np.array(targets[-len(xy) :]), np.array(normals[-len(xy) :])


def taxels(local, load):
    """Bilinear splat on a 3x3 array. Sum equals contact normal load."""
    uv = np.clip(local[[0, 2]] / RADIUS, -1.0, 1.0)
    weights = np.maximum(1 - np.abs(uv[:, None] - np.arange(-1, 2)), 0)
    return load * np.outer(*weights)


def sample(model, data, caps, bodies, kin):
    grid = np.zeros((5, 3, 3))
    other = 0.0
    wrench = np.zeros(6)
    for j, c in enumerate(data.contact):
        a, b = c.geom
        mj.mj_contactForce(model, data, j, wrench)
        cap = caps.get(a, caps.get(b))
        if cap is None or bodies not in (a, b):
            other += wrench[0]
            continue
        body = kin.distal_ids[cap]
        local = (c.pos - data.xpos[body]) @ data.xmat[body].reshape(3, 3) - kin.offsets[
            cap
        ]
        grid[cap] += taxels(local, wrench[0])
    return grid, other


def rollout(model, kin, skill, planned, cycles, force_scale, feedback=True):
    q, targets, normals = planned
    count = len(q)
    dt = model.opt.timestep
    period = float(skill["period"])
    data = mj.MjData(model)
    kin.evaluate(q[0])
    data.qpos[:] = kin.data.qpos
    data.ctrl[:] = q[0]
    caps = {model.geom(f"cap_{i}").id: i for i in range(5)}
    shoulder = model.geom("shoulder").id
    kp = model.actuator_gainprm[:, 0]
    filtered, integral = np.zeros((2, 5))
    trace = []
    stride = 5
    for step in range(0, int(cycles * period / dt), stride):
        t = step * dt
        phase = t / period % 1.0
        u = phase * count
        i = int(u) % count

        def interp(x):
            return x[i] + (u - int(u)) * (x[(i + 1) % count] - x[i])

        ref = interp(q)
        k = kin.evaluate(ref, derivatives=True)
        desired = force_scale * interp(skill["activation"]) * min(t / 0.35, 1.0)
        error = desired - filtered
        if feedback:
            integral = np.clip(integral + stride * dt * error, -0.3, 0.3)
        effort = desired + (0.35 * error + 5 * integral if feedback else 0.0)
        jac = np.einsum("fi,fij->fj", interp(normals), k["tip_jac"])
        # Normal force in the contact subspace, nominal tangential pose via PD.
        cmd = ref - jac.T @ np.clip(effort, -force_scale, 3 * force_scale) / kp
        data.ctrl[:] = np.clip(cmd, *kin.bounds)
        grid = np.zeros((5, 3, 3))
        other = 0.0
        for _ in range(stride):
            mj.mj_step(model, data)
            g, extra = sample(model, data, caps, shoulder, kin)
            grid += g / stride
            other += extra / stride
        force = grid.sum((1, 2))
        filtered += 0.28 * (force - filtered)
        pos = data.geom_xpos[list(caps)]
        diff = pos - interp(targets)
        normal = interp(normals)
        tangent = diff - (diff * normal).sum(axis=1)[:, None] * normal
        trace.append(
            (
                t,
                phase,
                data.qpos.copy(),
                grid,
                desired,
                force,
                other,
                np.linalg.norm(tangent, axis=1) * 1000,
                data.ctrl.copy(),
            )
        )
    log = dict(
        zip(
            (
                "time",
                "phase",
                "qpos",
                "taxels_n",
                "desired_n",
                "force_n",
                "other_n",
                "tangent_mm",
                "ctrl",
            ),
            map(np.array, zip(*trace)),
        )
    )
    if not all(np.isfinite(x).all() for x in log.values()):
        raise RuntimeError("Non-finite physics log")
    return log


def metrics(log, period):
    use = log["time"] >= period
    force = log["force_n"][use]
    err = np.abs(force - log["desired_n"][use])
    return dict(
        force_mae_n=err.mean(0).tolist(),
        mean_mae_n=float(err.mean()),
        peak_n=force.max(0).tolist(),
        contact_ratio=(force > 0.01).mean(0).tolist(),
        tangent_p95_mm=float(np.percentile(log["tangent_mm"][use], 95)),
        other_peak_n=float(log["other_n"].max()),
    )
