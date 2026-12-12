"""Tactile-gated surface contact queries and PD-stiffness normal force mapping.

Designed so box grasping and future curved-surface massage share the same
``SurfaceQuery`` interface and dimensionless tactile activation pipeline.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from modules.sim_teleop.scene import FINGERS

# 默认关节执行器 PD 比例刚度 (N·m/rad) 与力矩上限 (N·m)，与 modules/sim_teleop/scene.py 物理参数保持一致；
# 用于在 pd_force_joint_offset 中将目标法向接触力 F_n 换算为关节角按压偏置 dq = tau / K_p。
DEFAULT_ARM_KP = 350.0             # RM65 六轴机械臂关节位置环刚度 (N·m/rad)
DEFAULT_HAND_KP = 3.0              # GaiaHand 灵巧手主动关节位置环刚度 (N·m/rad)
DEFAULT_ARM_TORQUE_LIMIT = 60.0    # 机械臂单关节力矩保护上限 (N·m)
DEFAULT_HAND_TORQUE_LIMIT = 1.2    # 灵巧手单关节力矩保护上限 (N·m)


@dataclass(frozen=True)
class SurfaceHit:
    """Closest surface geometry queried at a world-space point."""
    point: np.ndarray            # (3,) closest point on surface in world frame (m)
    normal_out: np.ndarray       # (3,) unit outward normal in world frame
    signed_distance: float       # >0 outside, <0 inside, 0 on surface (m)


class SurfaceQuery:
    """Abstract surface geometry query for grasping and future massage tasks."""

    def query(self, point_world, frame_index=0):
        raise NotImplementedError


class BoxSurfaceQuery(SurfaceQuery):
    """Exact analytical SDF for a static or moving axis-local box (e.g. cube)."""

    def __init__(self, poses_world, halfsize_m):
        poses = np.asarray(poses_world, float)
        if poses.ndim == 2:
            poses = poses[None]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
            raise ValueError('盒子位姿序列必须是有限的 (4,4) 或 (N,4,4) 矩阵')
        half = np.asarray(halfsize_m, float)
        if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
            raise ValueError('盒子半尺寸必须是三个有限正数（米）')
        self.poses = poses
        self.halfsize = half

    def _pose(self, frame_index):
        if len(self.poses) == 1:
            return self.poses[0]
        return self.poses[int(np.clip(frame_index, 0, len(self.poses) - 1))]

    def query(self, point_world, frame_index=0):
        p_world = np.asarray(point_world, float)
        pose = self._pose(frame_index)
        rot, origin = pose[:3, :3], pose[:3, 3]
        local = rot.T @ (p_world - origin)
        h = self.halfsize
        clamped = np.clip(local, -h, h)
        outside_vec = local - clamped
        outside_dist = float(np.linalg.norm(outside_vec))
        if outside_dist > 1e-12:
            surf_local = clamped
            normal_local = outside_vec / outside_dist
            signed_distance = outside_dist
        else:
            # Point is on or inside the box: project to nearest face.
            margin = h - np.abs(local)
            axis = int(np.argmin(margin))
            sign = 1.0 if local[axis] >= 0.0 else -1.0
            surf_local = local.copy()
            surf_local[axis] = sign * h[axis]
            normal_local = np.zeros(3)
            normal_local[axis] = sign
            signed_distance = -float(margin[axis])
        return SurfaceHit(
            point=origin + rot @ surf_local,
            normal_out=rot @ normal_local,
            signed_distance=signed_distance,
        )


def resolve_tactile_path(recording_source, explicit_path=None):
    """Locate glove_raw.jsonl next to mocap_raw.jsonl unless explicitly given."""
    path = Path(explicit_path) if explicit_path is not None else Path(recording_source).parent / 'glove_raw.jsonl'
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'未找到触觉原始文件：{path}')
    return path


def load_mocap_monotonic_ns(mocap_path, indices):
    """Read received_monotonic_ns for selected mocap_raw.jsonl row indices."""
    indices = np.asarray(indices, dtype=int)
    wanted = set(indices.tolist())
    first_ns = None
    found = {}
    with Path(mocap_path).open('r', encoding='utf-8') as stream:
        for row_idx, line in enumerate(stream):
            if row_idx == 0 or row_idx in wanted:
                record = json.loads(line)
                ts = int(record['received_monotonic_ns'])
                if row_idx == 0:
                    first_ns = ts
                if row_idx in wanted:
                    found[row_idx] = ts
                    if len(found) == len(wanted):
                        break
    if first_ns is None or len(found) != len(wanted):
        raise ValueError('无法在 mocap_raw.jsonl 中读取全部采样帧的单调时间戳')
    selected = np.array([found[int(i)] for i in indices], dtype=np.int64)
    return selected, first_ns


def _smooth_series(times_s, values, window_s):
    if window_s is None or window_s <= 0 or len(times_s) < 3:
        return values.copy()
    dt = float(np.median(np.diff(times_s)))
    if dt <= 0:
        return values.copy()
    sigma = max(0.5, float(window_s) / (2.0 * dt))
    radius = max(1, int(np.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, ((radius, radius), (0, 0)), mode='edge')
    out = np.empty_like(values)
    for col in range(values.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode='valid')
    return out


def extract_tactile_activation(glove_path, target_monotonic_ns, *,
                               baseline_s=2.0, top_k=2, on_adc=100.0, off_adc=50.0,
                               reference_adc=None, min_reference_adc=500.0,
                               smooth_s=0.12, blend_ramp=0.60):
    """从每指 3×3 未标定原始触觉 ADC 阵列提取无量纲力激活度 activation 与几何接触门控权重 contact_weight。

    参数与权重生成流程（仅依赖触觉信号，不引入空间距离硬门控）：
      1. 逐通道去基线 (baseline_s=2.0 s)：取初始静息段中位数作为零点，消除预紧偏置。
      2. 仅保留正向压力增量：截断负值，抑制手指弯曲引起的褶皱松弛负跳变。
      3. Top-k 均值聚合 (top_k=2)：在每指 9 个触点中取最大的 k 个求平均，适应传感器贴合不均。
      4. 双阈值滞回门控 (on_adc=100, off_adc=50)：超过 on_adc 判定进入接触，低于 off_adc 判定脱离接触。
      5. 归一化与高斯平滑 (smooth_s=0.12 s)：
         - `activation ∈ [0, 1]`：接触力比例权重，后续决定期望法向力 `F_f = target_force_n * activation_f`。
         - `contact_weight = clip(activation / blend_ramp, 0, 1)`（默认 blend_ramp=0.60）：
           几何贴面与指腹平行约束的门控权重 `w_f`；当触觉激活达到 60% 时几何贴面权重即饱和为 1.0，实现先贴平再加力。
    """
    if top_k < 1 or top_k > 9:
        raise ValueError('top_k 必须在 1..9 之间')
    if on_adc <= 0 or off_adc < 0 or off_adc >= on_adc:
        raise ValueError('触觉滞回阈值需要满足 0 <= off_adc < on_adc')

    glove_ns, glove_adc = [], []
    with Path(glove_path).open('r', encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            adc = record.get('data', {}).get('adc')
            if adc is None or len(adc) != 45:
                continue
            glove_ns.append(int(record['received_monotonic_ns']))
            glove_adc.append(adc)
    if len(glove_ns) < 5:
        raise ValueError(f'触觉文件有效帧不足：{glove_path}')

    glove_ns = np.asarray(glove_ns, dtype=np.int64)
    glove_adc = np.asarray(glove_adc, dtype=float).reshape(-1, 5, 9)
    order = np.argsort(glove_ns, kind='mergesort')
    glove_ns, glove_adc = glove_ns[order], glove_adc[order]

    target_ns = np.asarray(target_monotonic_ns, dtype=np.int64)
    t0 = int(target_ns[0])
    glove_t = (glove_ns - t0) * 1e-9
    target_t = (target_ns - t0) * 1e-9

    # Baseline window: samples within [glove_t[0], max(baseline_s, glove_t[0]+0.5)]
    base_end = max(float(baseline_s), float(glove_t[0]) + 0.5)
    base_mask = (glove_t >= 0.0) & (glove_t <= base_end)
    if int(base_mask.sum()) < 5:
        base_mask = np.arange(len(glove_t)) < min(len(glove_t), 30)
    baseline = np.median(glove_adc[base_mask], axis=0)  # (5, 9)

    pos_delta = np.maximum(0.0, glove_adc - baseline[None])
    top_k_raw = np.sort(pos_delta, axis=2)[:, :, -int(top_k):].mean(axis=2)  # (M, 5)

    # Interpolate each finger's Top-k positive delta onto target mocap timestamps.
    activity = np.empty((len(target_t), 5), dtype=float)
    for f in range(5):
        activity[:, f] = np.interp(target_t, glove_t, top_k_raw[:, f])

    # Pure tactile hysteresis gate per finger.
    active = np.zeros_like(activity, dtype=bool)
    for f in range(5):
        state = False
        for i, val in enumerate(activity[:, f]):
            if not state and val >= on_adc:
                state = True
            elif state and val <= off_adc:
                state = False
            active[i, f] = state

    # Normalize each finger's active signal to [0, 1] without requiring Newton calibration.
    scales = np.full(5, float(min_reference_adc), dtype=float)
    raw_activation = np.zeros_like(activity)
    for f in range(5):
        if reference_adc is not None:
            scale = float(reference_adc)
        elif np.any(active[:, f]):
            scale = max(float(min_reference_adc), float(np.percentile(activity[active[:, f], f], 90)))
        else:
            scale = float(min_reference_adc)
        scales[f] = scale
        denom = max(1e-6, scale - off_adc)
        norm = np.clip((activity[:, f] - off_adc) / denom, 0.0, 1.0)
        raw_activation[:, f] = np.where(active[:, f], norm, 0.0)

    activation = np.clip(_smooth_series(target_t, raw_activation, smooth_s), 0.0, 1.0)
    # Zero out tiny Gaussian tail far below active threshold so free-space frames stay untouched.
    activation[activation < 0.01] = 0.0
    contact_weight = np.clip(activation / max(1e-3, float(blend_ramp)), 0.0, 1.0)

    return dict(
        time_s=target_t,
        baseline_adc=baseline,
        activity_adc=activity,
        active_gate=active,
        reference_scale_adc=scales,
        activation=activation,
        contact_weight=contact_weight,
        params=dict(baseline_s=float(baseline_s), top_k=int(top_k), on_adc=float(on_adc),
                    off_adc=float(off_adc), reference_adc=reference_adc,
                    min_reference_adc=float(min_reference_adc), smooth_s=float(smooth_s),
                    blend_ramp=float(blend_ramp)),
    )


def distal_collision_vertices(model):
    """Collect collision mesh vertices (m) in each finger's right_{f}_link_4 local frame."""
    vertices = []
    for finger in FINGERS:
        body = model.body(f'right_{finger}_link_4').id
        chunks = []
        for gid in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
            mesh = int(model.geom_dataid[gid])
            if mesh < 0:
                continue
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            rot = Rotation.from_quat(model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix()
            chunks.append(model.mesh_vert[start:start + count] @ rot.T + model.geom_pos[gid])
        if not chunks:
            raise ValueError(f'{finger} 末节缺少碰撞网格几何，无法计算指腹支撑点')
        vertices.append(np.concatenate(chunks, axis=0))
    return vertices


def support_point_local(vertices_local, direction_local, *, temperature_m=0.001):
    """Smooth support point on a distal mesh along an inward press direction."""
    d = np.asarray(direction_local, float)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        return vertices_local.mean(axis=0)
    d = d / norm
    proj = vertices_local @ d
    if temperature_m is None or temperature_m <= 0:
        return vertices_local[int(np.argmax(proj))].copy()
    shifted = (proj - proj.max()) / float(temperature_m)
    weights = np.exp(np.clip(shifted, -60.0, 0.0))
    weights /= weights.sum()
    return weights @ vertices_local


def palmar_pad_points(model, *, temperature_m=0.001):
    """计算五指末节 right_{f}_link_4 局部坐标系下的解剖指腹中心点 (5, 3)，单位米。

    定义方式：在末节连杆远端前半段 (x >= 0.5 * x_max) 的碰撞网格顶点上，
    沿指腹正面局部 +Y 外法向做温度为 1 mm 的软支撑点加权平均（避免直接取最尖端顶点）。
    该点作为 [约束 6] 表面贴合位置点，局部 +Y 轴作为 [约束 7] 指腹平行对齐的法向轴。
    """
    points = np.empty((len(FINGERS), 3), dtype=float)
    for idx, verts in enumerate(distal_collision_vertices(model)):
        distal_mask = verts[:, 0] >= 0.5 * verts[:, 0].max()
        points[idx] = support_point_local(
            verts[distal_mask], [0.0, 1.0, 0.0], temperature_m=temperature_m)
    return points


def pd_force_joint_offset(kin, q_surf, pad_locals, normals_out, desired_forces_n, *,
                          arm_kp=DEFAULT_ARM_KP, hand_kp=DEFAULT_HAND_KP,
                          arm_torque_limit=DEFAULT_ARM_TORQUE_LIMIT,
                          hand_torque_limit=DEFAULT_HAND_TORQUE_LIMIT,
                          torque_utilization=0.85):
    """[约束 10] 将单指目标法向按压力 (N) 按关节 PD 刚度转换为关节位置目标偏置 dq (rad)。

    物理原理：
      在已贴合表面的几何姿态 `q_surf` 处，若下发控制目标 `q_cmd = q_surf + dq`，
      准静态平衡时关节 PD 执行器输出力矩 `tau = K_p * dq`。
      为使各指指腹沿物体内法向 `-normal_out` 施加大小 `F_f` 的按压力，由虚功原理（雅可比转置）：
          `tau = -sum_f F_f * J_{f,pad}(q_surf)^T @ normal_out_f`
      随后按 `torque_utilization * ulim`（默认 85% 力矩上限）裁剪力矩，除以 `K_p` 得到 `dq`，
      并裁剪 `q_cmd = q_surf + dq` 使其严格满足关节物理限位 `kin.bounds`。
    """
    forces = np.asarray(desired_forces_n, float)
    dof = len(kin.addresses)
    if np.all(forces <= 0.0):
        return np.zeros(dof), np.zeros(dof)

    kp = np.r_[np.full(6, float(arm_kp)), np.full(dof - 6, float(hand_kp))]
    ulim = np.r_[np.full(6, float(arm_torque_limit)), np.full(dof - 6, float(hand_torque_limit))]
    tau = np.zeros(dof, dtype=float)
    for finger, force in enumerate(forces):
        if force <= 0.0:
            continue
        _, jac = kin.evaluate_point(q_surf, finger, pad_locals[finger], derivatives=True)
        tau += -float(force) * (jac.T @ np.asarray(normals_out[finger], float))
    tau_clipped = np.clip(tau, -torque_utilization * ulim, torque_utilization * ulim)
    dq = tau_clipped / kp
    q_cmd = np.clip(q_surf + dq, *kin.bounds)
    return q_cmd - q_surf, tau_clipped
