"""Shoulder-relative periodic hand motion. No object, contact, ADC or device inputs."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend, find_peaks

from modules.offline_grasp.targets import notebook_settings
from modules.sim_teleop.scene import (
    ARM_SEED,
    DEFAULT_URDF,
    FINGERS,
    HAND_NAMES,
    TIP_OFFSETS,
)
from scripts.rm65_gaia_skeleton_solver import (
    ArmHandKinematics,
    SolverSettings,
    solve_skeleton_replay,
)
from .primitive import DATA, TRACKS, rotation_template, shoulder_frame
from .skill import template

DEFAULT_TASK = dict(
    position_weights=[5, 1, 1, 1, 2],
    rotation_weights=[5, 1, 1, 1, 1],
    tip_sigma_m=0.005,
    joint_sigma_m=0.010,
    distal_sigma_rad=0.24,
    wrist_delta_sigma_m=0.025,
    pip_sigma_rad=0.065,
)


def boundaries(t, thumb_y):
    """Find repeated maxima of shoulder-frame thumb Y in the recorded kneading block."""
    if len(t) < 10 or np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > 0.12:
        raise ValueError("时间轴缺帧或示教段太短")
    dt = np.median(np.diff(t))
    signal = gaussian_filter1d(detrend(thumb_y), 0.067 / dt)
    if np.ptp(signal) < 0.002:
        raise ValueError("拇指运动不足，无法识别周期")
    idx = find_peaks(
        signal, distance=max(1, int(0.87 / dt)), prominence=0.9 * np.std(signal)
    )[0]
    periods = np.diff(t[idx])
    if len(periods) < 3 or np.any((periods < 0.9) | (periods > 1.55)):
        raise ValueError("周期不稳定，请检查示教段和拇指运动曲线")
    return idx, signal


def extract(calibration, window=(5.0, 24.8), samples=48):
    # This recording used a fixed camera. Require an explicit, matched transform.
    cfg = json.loads(Path(calibration).read_text())
    if cfg["session"] != DATA.name or cfg["units"] != "m":
        raise ValueError("请使用本次示教的米制标定")
    mc = np.asarray(cfg["T_mocap_camera"], float)
    if (
        mc.shape != (4, 4)
        or not np.isfinite(mc).all()
        or not np.allclose(mc[3], [0, 0, 0, 1])
        or not np.allclose(mc[:3, :3].T @ mc[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(mc[:3, :3]), 1)
    ):
        raise ValueError("T_mocap_camera 必须是固定刚体变换")
    with np.load(TRACKS) as d:
        t = d["rgb_s"]
        use = (t >= window[0]) & (t <= window[1])
        hand = d["hand_z_up_m"][use]
        shoulders = d["shoulders_camera_m"][use]
        seq = d["mocap_sequence"][use]
    if not np.isfinite(hand).all() or np.any(seq < 0):
        raise ValueError("动捕数据不完整")
    t = t[use]
    origin, r = shoulder_frame(np.broadcast_to(mc, (len(t), 4, 4)), shoulders)
    local = (hand - origin[:, None]) @ r.transpose(0, 2, 1)
    idx, signal = boundaries(t, local[:, 4, 1])
    peaks = t[idx]
    xyz = template(t, local, peaks, samples)
    wrist, bones = rotation_template(
        [dict(mocap_sequence=v) for v in seq],
        np.ones(len(t), bool),
        t,
        peaks,
        samples,
        r,
    )
    pts = np.delete(xyz, 17, axis=1)
    distal = np.broadcast_to(np.eye(4), (samples, 5, 4, 4)).copy()
    distal[:, :, :3, 3] = pts[:, 4::4]
    distal[:, :, :3, :3] = wrist[:, None] @ bones[:, 2::3]
    return dict(
        phase=np.arange(samples) / samples,
        period=np.median(np.diff(peaks)),
        peaks=peaks,
        points_shoulder_m=pts,
        R_shoulder_wrist=wrist,
        R_wrist_bones=bones,
        T_shoulder_distal=distal,
        T_mocap_camera=mc,
        session=DATA.name,
        shoulder_span_m=np.median(
            np.linalg.norm(shoulders[:, 1] - shoulders[:, 0], axis=1)
        ),
        source_time_s=t,
        thumb_y_detrended_m=signal,
    )


def retarget(skill, task=None, shoulder_in_base=(0.0, 0.53, 0.56)):
    """Translate the shoulder origin for reachability, preserving all XYZ components."""
    from scripts.replay_rm65_gaia_demo import palm_frame

    task = DEFAULT_TASK if task is None else task
    model = mj.MjModel.from_xml_path(str(DEFAULT_URDF))
    manifest = dict(
        control_names=HAND_NAMES,
        joint_names=list(HAND_NAMES),
        tip_offsets_m=TIP_OFFSETS,
        scale=1.0,
    )
    kin = ArmHandKinematics(model, manifest)
    xyz = skill["points_shoulder_m"]
    r = skill["R_shoulder_wrist"]
    base = np.asarray(shoulder_in_base, float)
    points = (xyz - xyz[:, :1]) @ r
    seed = np.r_[ARM_SEED, np.zeros(16)]
    ref = kin.evaluate(seed)
    robot = np.vstack(
        [ref["wrist"], *[kin.data.body(f"right_{f}_link_1").xpos for f in FINGERS[1:]]]
    )
    alignment = (
        palm_frame(np.median(points[:, [0, 5, 9, 13, 17]], axis=0))
        @ palm_frame((robot - ref["wrist"]) @ ref["wrist_rotation"]).T
    )
    n = len(xyz)
    settings = SolverSettings(**notebook_settings()["solver_settings"])

    def solve(idx, start):
        return solve_skeleton_replay(
            model,
            manifest,
            np.tile(start[6:], (len(idx), 1)),
            points[idx],
            xyz[idx, 0] + base,
            r[idx],
            r[idx] @ alignment,
            np.arange(len(idx)) * float(skill["period"]) / n,
            skill["R_wrist_bones"][idx],
            arm_seed=start[:6],
            settings=settings,
            motion_task=task,
        )

    fit = solve(np.arange(6), seed)
    result = solve(np.arange(n * 3) % n, fit["qpos"][0, kin.addresses])
    q = result["qpos"][n : 2 * n, kin.addresses]
    gaia = np.empty_like(xyz)
    for i, row in enumerate(q):
        state = kin.evaluate(row)
        gaia[i, 0] = state["wrist"]
        grid = gaia[i, 1:].reshape(5, 4, 3)
        grid[:, :3] = kin.data.xpos[kin.bone_ids].reshape(5, 3, 3)
        grid[:, 3] = state["tips"]
    gaia -= base
    diff = gaia - xyz
    return dict(
        gaia_shoulder_m=gaia,
        points_shoulder_m=xyz,
        phase=skill["phase"],
        period=skill["period"],
        q_rad=q,
        shoulder_in_base_m=base,
        task=json.dumps(task),
        tip_error_mm=np.linalg.norm(diff[:, 4::4], axis=2) * 1000,
        joint_error_mm=np.linalg.norm(diff[:, [5, 6, 9, 10, 13, 14, 17, 18]], axis=2)
        * 1000,
        wrist_delta_error_mm=np.linalg.norm(diff[:, 0] - diff[0, 0], axis=1) * 1000,
        distal_error_deg=result["bone_error_deg"][n : 2 * n, 2::3],
        shoulder_span_m=skill["shoulder_span_m"],
        bone_offsets=result["bone_offsets"],
    )


def playback(data, repeats=3, slowdown=2.0):
    if not isinstance(repeats, int) or not 1 <= repeats <= 30 or not 0 < slowdown <= 10:
        raise ValueError("请检查预览次数或倍速")
    n = len(data["phase"])
    i = np.arange(n * repeats + 1)
    return (
        i * data["period"] * slowdown / n,
        data["points_shoulder_m"][i % n] * 1000,
        data["gaia_shoulder_m"][i % n] * 1000,
    )


if __name__ == "__main__":
    import argparse
    from modules.offline_grasp.compare_view import show_hands

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--slowdown", type=float, default=2.0)
    parser.add_argument("--paused", action="store_true")
    args = parser.parse_args()
    with np.load(args.path) as d:
        t, h, g = playback(d, args.repeats, args.slowdown)
        span = float(d["shoulder_span_m"]) * 1000
    show_hands(
        t,
        h,
        g,
        shoulder_span_mm=span,
        fps=1 / (t[1] - t[0]),
        paused=args.paused,
        human_label="动捕基元",
        title_prefix="肩部系 · 纯运动学",
    )
