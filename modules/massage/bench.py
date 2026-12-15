"""Relative bench motion from a measured, manually positioned hand. SI units."""

import numpy as np
from scipy.interpolate import CubicSpline
from .primitive import cycle_source

from modules.offline_grasp.tactile_surface import palmar_pad_points
from modules.sim_teleop.scene import HAND_NAMES, FINGERS
from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics


def load_cycle(path, skill, slowdown):
    with np.load(path) as saved:
        if (
            str(saved["solver"]) != "solve_skeleton_replay"
            or str(saved["source"]) != cycle_source(skill)
            or tuple(saved["joints"]) != HAND_NAMES
            or not np.isclose(saved["period"], float(skill["period"]) * slowdown)
        ):
            raise ValueError("基元、减速倍率或关节顺序不匹配，请重跑第 3 步")
        q = saved["q"]
    if q.shape != (len(skill["phase"]), 22) or not np.isfinite(q).all():
        raise ValueError("骨架重定向轨迹无效")
    return q


def make_plan(model, skill, start, limits, amplitude, slowdown, repeats, *, cycle):
    if not (
        0 < amplitude <= 0.5
        and 1 <= slowdown <= 5
        and type(repeats) is int
        and 1 <= repeats <= 30
    ):
        raise ValueError("台架幅度 (0,0.5]，减速倍率 [1,5]，次数 1–30")
    pads = palmar_pad_points(model)
    kin = ArmHandKinematics(
        model, dict(control_names=HAND_NAMES, tip_offsets_m=dict(zip(FINGERS, pads)))
    )
    lo, hi = kin.bounds.copy()
    lo[6:] = np.maximum(lo[6:], limits[:, 0])
    hi[6:] = np.minimum(hi[6:], limits[:, 1])
    bound = np.r_[np.full(6, 0.035), np.full(16, 0.09)]
    lo = np.maximum(lo - start, -bound)
    hi = np.minimum(hi - start, bound)
    if (
        not np.isfinite(start).all()
        or (lo > 0).any()
        or (hi < 0).any()
        or (lo >= hi).any()
    ):
        raise ValueError("起点或限位异常")
    dq = (cycle - cycle[0]) * amplitude
    period = np.ceil(float(skill["period"]) * slowdown * 10) / 10
    # Keep cycle boundaries on both the 5 ms arm and 100 ms hand clocks.
    count = round(period * 200)
    t = np.arange(count * repeats + 41) * 0.005
    phase = np.minimum(np.arange(len(t)) / count, repeats)
    # Ease in/out by warping phase only at the first and last quarter cycles.
    edge = np.minimum(phase, repeats - phase)
    u = np.clip(edge / 0.25, 0.0, 1.0)
    eased = edge * (2 * u - u * u)
    phase = np.where(phase < repeats / 2, eased, repeats - eased) % 1.0

    def sample(values):
        return CubicSpline(
            np.linspace(0, 1, len(values) + 1),
            np.vstack([values, values[0]]),
            bc_type="periodic",
        )(phase)

    move = sample(dq)
    if (move < lo - 1e-9).any() or (move > hi + 1e-9).any():
        raise ValueError("相对动作超限，请减小幅度或调整起始手型")
    q = start + np.clip(move, lo, hi)
    qpos = np.tile(model.qpos0, (len(q), 1))
    qpos[:, kin.addresses] = q
    qpos[:, kin.followers] = qpos[:, kin.drivers]
    preview = np.array([kin.evaluate(x)["tips"] for x in q[::20]])
    if np.linalg.norm(preview - preview[:1], axis=2).max() > 0.012:
        raise ValueError("指腹位移超出台架小范围，减小幅度")
    return dict(
        time_s=t,
        qpos=qpos,
        phase=phase,
        period=period,
        tip_preview=preview,
        activation=np.clip(sample(skill["activation"]), 0, 1),
        stage=np.full(len(t), "Cyclic kneading"),
        start=start,
    )
