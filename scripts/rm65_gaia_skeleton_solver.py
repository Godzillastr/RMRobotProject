"""Bone-guided arm/hand IK with continuous warm starts and trajectory smoothing.

Time derivatives use the source clock. Rate-normalized integral penalties act
inside the multi-frame solve; the final command retimer enforces hard rates.
"""

from dataclasses import asdict, dataclass
import time

import mujoco
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import OptimizeResult, least_squares
from scipy.sparse import block_diag, csr_matrix, diags, kron, vstack
from scipy.spatial.transform import Rotation


FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
TIP_IDS = np.array([4, 8, 12, 16, 20])


def skew(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def trajectory_derivatives(times, positions):
    times, positions = np.asarray(times, float), np.asarray(positions, float)
    dt = np.diff(times)
    if (times.ndim != 1 or len(times) < 2 or positions.ndim != 2
            or len(positions) != len(times) or not np.isfinite(times).all()
            or not np.isfinite(positions).all() or np.any(dt <= 0)):
        raise ValueError('时间必须递增，关节轨迹必须有限且与时间对应')
    velocity = np.diff(positions, axis=0) / dt[:, None]
    acceleration = 2 * np.diff(velocity, axis=0) / (dt[:-1] + dt[1:])[:, None]
    return velocity, acceleration


def spline_basis(times, interval):
    """Clamped cubic, nonnegative partition of unity: bounded controls bound q."""
    times = np.asarray(times, float)
    if len(times) < 2 or not np.isfinite(interval) or interval <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError('样条时间和控制点间隔无效')
    degree = min(3, len(times) - 1)
    interval = max(interval, (times[-1] - times[0]) / max(1, len(times) - degree))
    inner = np.arange(times[0] + interval, times[-1] - 1e-10, interval)
    knots = np.r_[np.repeat(times[0], degree + 1), inner, np.repeat(times[-1], degree + 1)]
    basis = csr_matrix(BSpline.design_matrix(times, knots, degree))
    control_times = np.array([knots[i + 1:i + degree + 1].mean() for i in range(basis.shape[1])])
    return basis, control_times


def calibrate_bone_offsets(source, alignment, robot):
    """S: bone->human wrist, H: robot wrist->human wrist, B: link->robot wrist.

    C = S0.T H B0; the mapped local robot target is H.T S(t) C.
    This is a first-AKO-pose estimate, not an observed neutral-pose calibration.
    """
    return np.swapaxes(source, -1, -2) @ alignment @ robot


def bounded_spline_samples(basis, controls, bounds):
    """Remove floating point summation noise from bounded convex combinations."""
    rows = basis @ controls
    if (not np.isfinite(rows).all() or np.any(rows < bounds[0] - 1e-12)
            or np.any(rows > bounds[1] + 1e-12)):
        raise ValueError('样条求值存在非有限值或真实关节越界')
    return np.clip(rows, *bounds)


def rotation_error(actual, target, angular_jacobian=None):
    """SO(3) log error, including its left-perturbation Jacobian near pi."""
    error = Rotation.from_matrix(target.T @ actual).as_rotvec()
    if angular_jacobian is None:
        return error, None
    theta = np.linalg.norm(error)
    coefficient = (1 / 12 + theta * theta / 720 if theta < 1e-4 else
                   (1 - .5 * theta / np.tan(.5 * theta)) / (theta * theta))
    cross = skew(error)
    inverse = np.eye(3) - .5 * cross + coefficient * cross @ cross
    return error, inverse @ target.T @ angular_jacobian


def rotation_errors(actual, target, angular_jacobian=None):
    """Batch the same SO(3) residual/Jacobian for all observed finger bones."""
    target_t = np.swapaxes(target, -1, -2)
    error = Rotation.from_matrix(target_t @ actual).as_rotvec()
    if angular_jacobian is None:
        return error, None
    theta = np.linalg.norm(error, axis=1)
    small = theta < 1e-4
    coefficient = np.empty_like(theta)
    coefficient[small] = 1 / 12 + theta[small] ** 2 / 720
    large = theta[~small]
    coefficient[~small] = (1 - .5 * large / np.tan(.5 * large)) / large ** 2
    cross = np.zeros((len(error), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2] = -error[:, 2], error[:, 1]
    cross[:, 1, 0], cross[:, 1, 2] = error[:, 2], -error[:, 0]
    cross[:, 2, 0], cross[:, 2, 1] = -error[:, 1], error[:, 0]
    inverse = np.eye(3) - .5 * cross + coefficient[:, None, None] * (cross @ cross)
    return error, inverse @ target_t @ angular_jacobian


def select_warm_start(result, previous, objective, bounds, *, thumb_sigma_m, pinch_sigma_m):
    """Validate a provisional initial guess, independently of final convergence.

    A budget-exhausted local solve can seed the all-frame solve. Numerical
    failure cannot. If its same-frame objective or geometry degrades, retain
    the complete previous pose rather than resetting to external hand hints.
    """
    candidate = np.asarray(result.x, float)
    if (not np.isfinite(candidate).all() or not np.isfinite(result.fun).all()
            or not np.isfinite(result.cost) or np.any(candidate < bounds[0] - 1e-10)
            or np.any(candidate > bounds[1] + 1e-10)
            or (not result.success and result.status != 0)):
        raise ValueError('初始化候选包含数值失败、非有限值或越界关节')
    after, before = objective(candidate), objective(previous)
    if not np.isfinite(after).all() or not np.isfinite(before).all():
        raise ValueError('初始化候选或上一姿态的正运动学/残差无效')

    def geometry(residual):
        thumb = residual[:3] * thumb_sigma_m
        pinch = residual[3:15].reshape(4, 3) * (2 * pinch_sigma_m)
        tips = np.r_[np.linalg.norm(thumb), np.linalg.norm(pinch + thumb, axis=1)] * 1000
        return tips, np.linalg.norm(pinch, axis=1) * 1000

    tips_after, pinch_after = geometry(after)
    tips_before, pinch_before = geometry(before)
    cost_before, cost_after = .5 * np.dot(before, before), .5 * np.dot(after, after)
    nonworsening = cost_after <= cost_before + 1e-10 * max(1., cost_before)
    geometric = (np.all(tips_after <= np.maximum(tips_before, 15.) + 1.)
                 and np.all(pinch_after <= np.maximum(pinch_before, 15.) + 1.))
    fallback = not result.success and not (nonworsening and geometric)
    diagnostic = dict(converged=bool(result.success), budget_exhausted=bool(result.status == 0),
                      used_previous=bool(fallback), nfev=int(result.nfev),
                      cost_before=float(cost_before), cost_after=float(cost_after),
                      tip_error_mm=tips_after.tolist(), pinch_error_mm=pinch_after.tolist(),
                      previous_tip_error_mm=tips_before.tolist(), previous_pinch_error_mm=pinch_before.tolist())
    return (previous.copy() if fallback else candidate.copy()), diagnostic


def nearest_joint_equivalent(q, reference, bounds):
    """Choose legal 2*pi equivalents of revolute joints nearest the prior pose.

    This only changes the initialization representation, never an executing
    trajectory. In particular, the wide RM65 wrist ranges can otherwise retain
    a needless full revolution after an alternative IK seed.
    """
    q, reference, bounds = np.asarray(q, float), np.asarray(reference, float), np.asarray(bounds, float)
    if (not np.isfinite(q).all() or np.any(q < bounds[0] - 1e-10)
            or np.any(q > bounds[1] + 1e-10)):
        raise ValueError('周期等价候选包含非有限值或越界关节')
    q = np.clip(q, *bounds)
    turn = 2 * np.pi
    minimum = np.ceil((bounds[0] - q) / turn)
    maximum = np.floor((bounds[1] - q) / turn)
    turns = np.clip(np.rint((reference - q) / turn), minimum, maximum)
    return q + turn * turns


def solve_frame_with_continuation(objective, jacobian, initial, bounds, *,
                                  max_nfev, total_budget, label):
    """Continue the exact same bounded local objective, with a finite budget.

    The supplied objective captures the original previous-frame prior. Only
    the starting iterate changes; this does not introduce an alternative seed.
    """
    used = 0
    guess = np.asarray(initial, float).copy()
    while used < total_budget:
        result = least_squares(objective, guess, jac=jacobian, bounds=bounds,
                               max_nfev=min(max_nfev, total_budget-used), ftol=1e-6)
        used += result.nfev
        if (result.success or result.status != 0 or not np.isfinite(result.x).all()
                or not np.isfinite(result.fun).all() or not np.isfinite(result.cost)):
            break
        guess = result.x
        if used < total_budget:
            print(f'{label}已用 {used}/{total_budget} 次评估，沿当前解继续求解。', flush=True)
    return result, used


def refine_warm_start(result, previous, objective, jacobian, bounds, alternatives, *, settings):
    """Try a bounded set of complete seeds if local geometry is inadequate.

    Every attempt uses the same current-frame target and frozen continuity
    prior. A solver's termination flag alone cannot detect a poor IK branch.
    All results remain provisional inputs to the final all-frame optimization.
    """
    def select(candidate):
        # Validate the raw result before rebuilding its residual at an equivalent
        # wrist angle; invalid solver results must not be hidden by recomputation.
        select_warm_start(candidate, previous, objective, bounds,
                          thumb_sigma_m=settings.thumb_sigma_m, pinch_sigma_m=settings.pinch_sigma_m)
        canonical = OptimizeResult(candidate)
        canonical.x = nearest_joint_equivalent(candidate.x, previous, bounds)
        canonical.fun = objective(canonical.x)
        canonical.cost = .5 * np.dot(canonical.fun, canonical.fun)
        chosen, diagnostic = select_warm_start(
            canonical, previous, objective, bounds,
            thumb_sigma_m=settings.thumb_sigma_m, pinch_sigma_m=settings.pinch_sigma_m)
        # Report geometry/cost of the chosen pose, including a fallback pose.
        if diagnostic['used_previous']:
            diagnostic['tip_error_mm'] = diagnostic['previous_tip_error_mm']
            diagnostic['pinch_error_mm'] = diagnostic['previous_pinch_error_mm']
            diagnostic['cost_after'] = diagnostic['cost_before']
        return chosen, diagnostic

    def rank(diagnostic):
        feasible = max(diagnostic['tip_error_mm'] + diagnostic['pinch_error_mm']) <= 15.
        return (not feasible, diagnostic['cost_after'])

    chosen, diagnostic = select(result)
    initial_exhausted = diagnostic['budget_exhausted']
    diagnostic.update(rescued=False, rescue_attempts=0, initial_budget_exhausted=initial_exhausted)
    if not rank(diagnostic)[0]:
        return chosen, diagnostic
    tried = [np.asarray(result.x), previous]
    attempts, evaluations = 0, 0
    for alternative in alternatives[:2]:
        guess = nearest_joint_equivalent(np.clip(alternative, *bounds), previous, bounds)
        if any(np.allclose(guess, old, atol=1e-8, rtol=0) for old in tried):
            continue
        tried.append(guess)
        retry = least_squares(objective, guess, jac=jacobian, bounds=bounds,
                              max_nfev=settings.max_nfev, ftol=1e-6)
        attempts += 1
        evaluations += retry.nfev
        alternative_q, alternative_diagnostic = select(retry)
        if rank(alternative_diagnostic) < rank(diagnostic):
            chosen, diagnostic = alternative_q, alternative_diagnostic
            diagnostic['rescued'] = True
        if not rank(diagnostic)[0]:
            break
    diagnostic.update(rescued=bool(diagnostic.get('rescued', False)), rescue_attempts=attempts,
                      rescue_nfev=int(evaluations), initial_budget_exhausted=initial_exhausted)
    return chosen, diagnostic


class ArmHandKinematics:
    """Analytic revolute-joint Jacobians, including four 1:1 mimic joints."""

    def __init__(self, model, manifest):
        self.model, self.data = model, mujoco.MjData(model)
        self.controls = list(manifest['control_names'])
        names = [f'joint{i}' for i in range(1, 7)] + self.controls
        self.joint_ids = np.array([model.joint(n).id for n in names])
        self.addresses = model.jnt_qposadr[self.joint_ids]
        self.wrist_id = model.body('right_base_link').id
        self.bone_ids = np.array([model.body(f'right_{f}_link_{i}').id
                                  for f in FINGERS for i in (2, 3, 4)])
        self.distal_ids = self.bone_ids[2::3]
        self.offsets = np.array([manifest['tip_offsets_m'][f] for f in FINGERS])
        follower_ids = np.array([model.joint(f'right_{f}_joint_4').id for f in FINGERS[1:]])
        self.followers = model.jnt_qposadr[follower_ids]
        self.drivers = np.array([model.jnt_qposadr[model.joint(f'right_{f}_joint_3').id]
                                 for f in FINGERS[1:]])
        driver_columns = np.array([list(self.addresses).index(a) for a in self.drivers])
        self.bounds = model.jnt_range[self.joint_ids].T.copy()
        self.bounds[0, driver_columns] = np.maximum(self.bounds[0, driver_columns],
                                                   model.jnt_range[follower_ids, 0])
        self.bounds[1, driver_columns] = np.minimum(self.bounds[1, driver_columns],
                                                   model.jnt_range[follower_ids, 1])
        self.sources = np.r_[self.joint_ids, follower_ids]
        self.columns = np.r_[np.arange(len(names)), driver_columns]
        self.control_map = np.zeros((len(self.sources), len(names)))
        self.control_map[np.arange(len(self.sources)), self.columns] = 1.
        # Body ancestry is constant; each source contributes to one control column.
        bodies = np.r_[self.wrist_id, self.bone_ids]
        self.influence = np.zeros((len(bodies), len(self.sources)), bool)
        for row, body in enumerate(bodies):
            ancestors = set()
            while body:
                ancestors.add(body)
                body = model.body_parentid[body]
            self.influence[row] = np.isin(model.jnt_bodyid[self.sources], list(ancestors))

    def evaluate(self, q, *, derivatives=False, pad_locals=None):
        data, model = self.data, self.model
        data.qpos[self.addresses] = q
        data.qpos[self.followers] = data.qpos[self.drivers]
        mujoco.mj_kinematics(model, data)
        bones = data.xmat[self.bone_ids].reshape(-1, 3, 3).copy()
        distal = data.xpos[self.distal_ids].copy()
        tips = distal + np.einsum('fij,fj->fi', bones[2::3], self.offsets)
        result = dict(tips=tips, distal=distal, wrist=data.xpos[self.wrist_id].copy(),
                      wrist_rotation=data.xmat[self.wrist_id].reshape(3, 3).copy(), bones=bones)
        pads = None
        if pad_locals is not None:
            pads = distal + np.einsum('fij,fj->fi', bones[2::3], np.asarray(pad_locals, float))
            result['pads'] = pads
        if not derivatives:
            return result
        axes, anchors = data.xaxis[self.sources], data.xanchor[self.sources]
        points = np.vstack((result['wrist'], data.xpos[self.bone_ids]))
        points[3::3] = tips
        mask = self.influence[:, :, None]
        angular = np.swapaxes(mask * axes[None], 1, 2) @ self.control_map
        offsets = points[:, None] - anchors[None]
        position = np.swapaxes(mask * np.cross(axes[None], offsets), 1, 2) @ self.control_map
        result.update(wrist_jac=position[0], tip_jac=position[3::3], link_origin_jac=position[1:],
                      wrist_rotation_jac=angular[0], bone_jac=angular[1:])
        if pads is not None:
            pad_mask = self.influence[3::3, :, None]
            pad_offsets = pads[:, None] - anchors[None]
            result['pad_jac'] = np.swapaxes(pad_mask * np.cross(axes[None], pad_offsets), 1, 2) @ self.control_map
        return result

    def evaluate_point(self, q, finger, local_offset, *, derivatives=False):
        """World position (and optional 3xDOF Jacobian) of a local point on right_{finger}_link_4."""
        data, model = self.data, self.model
        data.qpos[self.addresses] = q
        data.qpos[self.followers] = data.qpos[self.drivers]
        mujoco.mj_kinematics(model, data)
        body = int(self.distal_ids[finger])
        rot = data.xmat[body].reshape(3, 3)
        point = data.xpos[body] + rot @ np.asarray(local_offset, float)
        if not derivatives:
            return point, None
        axes, anchors = data.xaxis[self.sources], data.xanchor[self.sources]
        row = 3 + 3 * int(finger)
        mask = self.influence[row, :, None]
        jac = (mask * np.cross(axes, point - anchors)).T @ self.control_map
        return point, jac


@dataclass(frozen=True)
class SolverSettings:
    """22 自由度臂手一体化骨骼重定向求解器的权重与优化参数配置。

    【权重规律说明】
    - 以 `_sigma_` 命名的参数为最小二乘残差的分母尺度（标准差）：
      残差形式为 `r = error / sigma`，目标函数为 `0.5 * sum(r^2)`，等效权重为 `1 / sigma^2`。
      因此：**sigma 越小 -> 权重越大（约束越严格）；sigma 越大 -> 权重越小（约束越宽松）**。
    - 以 `_weight` 命名的参数（速度/加速度）为直接乘子：**数值越大 -> 平滑惩罚权重越大**。
    """
    # --- 1. 自由空间几何位置约束尺度（触觉接触时按 1 - contact_weight 自动退让） ---
    thumb_sigma_m: float = .003          # [约束1权重] 拇指指尖世界坐标 3D 位置误差尺度 (m)，默认 3 mm（高优先级锚点）
    pinch_sigma_m: float = .006          # [约束2权重] 其余四指相对拇指的捏合向量误差尺度 (m)，残差除以 2*pinch_sigma_m，默认 6 mm
    shape_sigma_m: float = .04           # [约束3权重] 五指相对手腕的整体手形位置误差尺度 (m)，残差除以 sqrt(5)*shape_sigma_m，默认 40 mm

    # --- 2. 骨骼与手腕旋转朝向约束尺度（自由空间与接触阶段全程激活） ---
    bone_sigma_rad: float = .35          # [约束4权重] 15 节指骨（5指×link_2/3/4）跟踪示教骨骼旋转的尺度 (rad)，残差除以 sqrt(15)*bone_sigma_rad ≈ 1.356 rad
    wrist_sigma_rad: float = .5          # [约束5权重] 机械臂末端手腕 3D 旋转跟踪示教手腕朝向的尺度 (rad)，默认 0.5 rad (≈28.6°)

    # --- 3. 时间平滑与轨迹参数 ---
    velocity_weight: float = .3          # [约束9a权重] global 整段优化模式下：按关节限速归一化的角速度积分惩罚权重（越大越平滑）
    acceleration_weight: float = .1      # [约束9b权重] global 整段优化模式下：按关节限加速度归一化的角加速度积分惩罚权重
    knot_interval_s: float = .05         # global 整段非线性优化时的三次 B 样条控制点时间间隔 (s)
    sequential_smoothing_s: float = .15  # [约束9c参数] sequential 逐帧 IK 模式下的三次 B 样条线性平滑窗口间隔 (s)，越大高频抖动越少

    # --- 4. 非线性最小二乘求解器数值与预算参数 ---
    lsmr_tol: float = 1e-6               # 信赖域内部 LSMR 线性求解器容差
    max_nfev: int = 100                  # 单次求解（或 global 整段优化）的最大函数评估次数
    initial_max_nfev: int = 400          # 第 0 帧初始姿态求解的最大评估预算
    tracking_max_nfev: int = 400         # continuous 连续跟踪模式下后续每帧的最大评估预算
    initialization_mode: str = 'continuous'  # 逐帧初值策略：'continuous' 严格沿上一帧连续跟踪 | 'bounded_rescue' 允许分支重试
    trajectory_mode: str = 'global'      # 轨迹生成模式：'sequential' 逐帧连续 IK + 一次样条平滑（当前默认工作流）| 'global' 整段联合非线性优化

    def __post_init__(self):
        for name in ('thumb_sigma_m', 'pinch_sigma_m', 'shape_sigma_m', 'bone_sigma_rad',
                     'wrist_sigma_rad', 'knot_interval_s', 'lsmr_tol','sequential_smoothing_s'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} 必须为有限正数')
        for name in ('velocity_weight', 'acceleration_weight'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} 必须为有限非负数')
        if type(self.max_nfev) is not int or self.max_nfev < 1:
            raise ValueError('max_nfev 必须为正整数')
        if type(self.initial_max_nfev) is not int or self.initial_max_nfev < 1:
            raise ValueError('initial_max_nfev 必须为正整数')
        if type(self.tracking_max_nfev) is not int or self.tracking_max_nfev < 1:
            raise ValueError('tracking_max_nfev 必须为正整数')
        if self.trajectory_mode not in ('global', 'sequential'):
            raise ValueError('trajectory_mode 须为 global 或 sequential')
        if self.initialization_mode not in ('continuous', 'bounded_rescue'):
            raise ValueError('initialization_mode 须为 continuous 或 bounded_rescue')


def solve_skeleton_replay(model, manifest, fingers, human_points, recorded_wrist,
                          recorded_r, target_r, times_s, bone_rotations, *, arm_seed,
                          arm_rate=(.6, 8.), hand_rate=(1., 12.), settings=None,
                          tactile_guide=None, raw_human_points=None,
                          bone_valid=None, finger_valid=None, motion_task=None):
    """Solve observed frames jointly. No device access and no post-hoc filtering."""
    settings = settings or SolverSettings()
    times_s = np.asarray(times_s, float)
    count = len(times_s)
    trajectory_derivatives(times_s, np.zeros((count, 1)))
    kin = ArmHandKinematics(model, manifest)
    dof = len(kin.addresses)
    if (bone_rotations.shape != (count, 15, 3, 3) or human_points.shape != (count, 21, 3)
            or not np.isfinite(bone_rotations).all() or not np.isfinite(human_points).all()):
        raise ValueError('骨骼旋转、关键点与时间维度不一致或存在无效数据')
    if bone_valid is None:
        bone_valid_mask = np.ones((count, 15), dtype=bool)
    else:
        bone_valid_mask = np.asarray(bone_valid, dtype=bool)
        if bone_valid_mask.shape != (count, 15):
            raise ValueError('bone_valid 掩膜形状必须为 (N, 15)')
    if finger_valid is None:
        finger_valid_mask = np.ones((count, 5), dtype=bool)
    else:
        finger_valid_mask = np.asarray(finger_valid, dtype=bool)
        if finger_valid_mask.shape != (count, 5):
            raise ValueError('finger_valid 掩膜形状必须为 (N, 5)')
    if not bone_valid_mask[0].all() or not finger_valid_mask[0].all():
        raise ValueError('首帧必须五指全部有效以完成指骨偏置标定')
    bone_weight_mask = bone_valid_mask.astype(float)
    finger_weight_mask = finger_valid_mask.astype(float)
    # --- 预计算示教几何目标与自适应捏合/手形切换权重 ---
    observed = np.einsum('nij,nkj->nki', recorded_r, human_points) + recorded_wrist[:, None]
    tip_target = observed[:, TIP_IDS]                         # 五指指尖目标世界坐标 (N, 5, 3)
    pinch = tip_target[:, 1:] - tip_target[:, :1]             # 食/中/无名/小指相对拇指的捏合向量 (N, 4, 3)
    shape = float(manifest['scale']) * (tip_target - recorded_wrist[:, None])  # 按手掌比例缩放后的五指相对手腕向量 (N, 5, 3)
    columns = [manifest['joint_names'].index(n) for n in kin.controls]
    seed = np.clip(np.r_[arm_seed, fingers[0, columns]], *kin.bounds)
    reference = kin.evaluate(seed)
    alignment = recorded_r[0].T @ target_r[0]
    # 首帧指骨安装偏置标定 C = S0^T * H * B0：消除人手骨骼局部系与机械手 link_2/3/4 零位坐标轴定义差异
    offsets = calibrate_bone_offsets(bone_rotations[0], alignment,
                                     reference['wrist_rotation'].T @ reference['bones'])
    bone_targets = recorded_r[:, None] @ bone_rotations @ offsets  # 映射后的 15 节机械手指骨目标世界旋转矩阵 (N, 15, 3, 3)
    # 距离自适应门控权重：当某指与拇指距离 < 0.10 m (10 cm) 时 pinch_weight 趋近 1（重捏合精度），远离时 shape_weight 趋近 1（保展开手形）
    pinch_weight = 1 / (1 + np.exp(10 * (np.linalg.norm(pinch, axis=2) - .10)))
    shape_weight = 1 - np.c_[pinch_weight.max(axis=1), pinch_weight]

    # --- 触觉引导模式（tactile_mode='surface-press'）下的贴面约束与权重矩阵构建 ---
    tactile_active = tactile_guide is not None
    if motion_task is not None and tactile_active:
        raise ValueError('纯运动重定向不能启用接触目标')
    task = tactile_guide.get('shoulder_task') if tactile_active else motion_task
    flex_scale = None
    if task is not None:
        # Quadratic cost weights. Apply the square roots to residuals AND Jacobians.
        for key in ('position_weights', 'rotation_weights'):
            w = np.asarray(task[key], float)
            if w.shape != (5,) or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError(f'{key} 需要按拇食中无小排列的五个正权重')
        pos_scale = np.sqrt(task['position_weights'])
        rot_sigma, wrist_sigma = float(task['distal_sigma_rad']), float(task['wrist_delta_sigma_m'])
        if not np.isfinite([rot_sigma, wrist_sigma]).all() or min(rot_sigma, wrist_sigma) <= 0:
            raise ValueError('末节和腕部运动误差尺度必须为正数')
        bone_weight_mask[:, 2::3] *= (np.sqrt(task['rotation_weights']) *
                                      np.sqrt(15) * settings.bone_sigma_rad / rot_sigma)
        wrist_path = reference['wrist'] + recorded_wrist - recorded_wrist[0]
        if task.get('pip_sigma_rad') is not None:
            flex_scale = float(task['pip_sigma_rad'])
            if not np.isfinite(flex_scale) or flex_scale <= 0:
                raise ValueError('pip_sigma_rad 必须为正数')
            # Match MCP-PIP-DIP bend including the robot mesh's neutral angle.
            nodes = observed[:, 5:].reshape(count, 4, 4, 3)[:, :, :3]
            segments = np.diff(nodes, axis=2)
            if (np.linalg.norm(segments, axis=-1) < 1e-6).any():
                raise ValueError('无法从退化指节计算弯曲角')
            u, v = segments[:, :, 0], segments[:, :, 1]
            bend = np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u*v).sum(-1))
            columns = [6 + kin.controls.index(f'right_{f}_joint_3') for f in FINGERS[1:]]
            neutral = seed.copy()
            neutral[columns] = 0.
            kin.evaluate(neutral)
            links = kin.data.xpos[kin.bone_ids[3:]].reshape(4, 3, 3)
            a, b = np.diff(links, axis=1).transpose(1, 0, 2)
            axes = kin.data.xaxis[kin.joint_ids[columns]]
            rest = np.arctan2((np.cross(a, b)*axes).sum(-1), (a*b).sum(-1))
            flex_target = np.maximum(0., bend - rest)
            flex_jac = np.eye(dof)[columns] / flex_scale
    if tactile_active:
        from modules.offline_grasp.tactile_surface import (
            DEFAULT_ARM_KP, DEFAULT_ARM_TORQUE_LIMIT, DEFAULT_HAND_KP,
            DEFAULT_HAND_TORQUE_LIMIT, palmar_pad_points, pd_force_joint_offset,
        )
        surface = tactile_guide['surface']
        tactile_activation = np.asarray(tactile_guide['activation'], float)      # 归一化触觉强度 [0, 1]，用于按比例缩放目标法向力
        contact_weight = np.asarray(tactile_guide['contact_weight'], float)      # 几何接触门控权重 w_f ∈ [0, 1]，用于平滑切入贴面与平行约束
        if tactile_activation.shape != (count, 5) or contact_weight.shape != (count, 5):
            raise ValueError('触觉激活序列与重定向帧数不匹配')
        # 触觉接触几何约束的三个核心尺度参数（越小权重越大）：
        surface_sigma_m = float(tactile_guide.get('surface_sigma_m', 0.002))                 # [约束6a权重] 接触法向贴面误差尺度 (m)，默认 2 mm
        surface_tangent_sigma_m = float(tactile_guide.get('surface_tangent_sigma_m', 0.005)) # [约束6b权重] 接触切平面位置误差尺度 (m)，默认 5 mm（比法向宽松，优先保法向贴合）
        pad_align_sigma_rad = tactile_guide.get('pad_align_sigma_rad', 0.12)                 # [约束7权重] 指腹 +Y 法向与表面外法向反向平行的角度尺度 (rad)，默认 0.12 rad；<=0 关闭
        pad_align_sigma_rad = (None if pad_align_sigma_rad is None or float(pad_align_sigma_rad) <= 0
                               else float(pad_align_sigma_rad))
        # 接触力转关节 PD 位置偏置的物理刚度参数（对应约束 10）：
        target_force_n = float(tactile_guide.get('target_force_n', 3.0))                     # 满激活 (activation=1) 时的单指目标法向按压力 (N)
        arm_kp = float(tactile_guide.get('arm_kp', DEFAULT_ARM_KP))                          # 机械臂关节 PD 刚度 (N·m/rad)，默认 350
        hand_kp = float(tactile_guide.get('hand_kp', DEFAULT_HAND_KP))                        # 灵巧手关节 PD 刚度 (N·m/rad)，默认 3.0
        arm_ulim = float(tactile_guide.get('arm_torque_limit', DEFAULT_ARM_TORQUE_LIMIT))    # 机械臂关节力矩上限 (N·m)
        hand_ulim = float(tactile_guide.get('hand_torque_limit', DEFAULT_HAND_TORQUE_LIMIT)) # 灵巧手关节力矩上限 (N·m)
        fixed_pads = tactile_guide.get('pad_locals_m')
        if fixed_pads is None:
            fixed_pads = palmar_pad_points(model)  # 机械手五指末节 link_4 局部坐标系下的指腹解剖中心点 (5, 3)
        surface_targets = np.full((count, 5, 3), np.nan)
        surface_normals = np.full((count, 5, 3), np.nan)
        surface_weight_mats = np.zeros((count, 5, 3, 3), dtype=float)
        pad_locals = np.broadcast_to(fixed_pads, (count, 5, 3)).copy()
        # 使用未叠加指甲盖前移偏置 (NAIL_OFFSETS_MM) 的原始末节 M3 点查询最近物体表面，避免目标接触点被重复前移
        if raw_human_points is not None:
            raw_obs = np.einsum('nij,nkj->nki', recorded_r, raw_human_points) + recorded_wrist[:, None]
            pad_query_target = raw_obs[:, TIP_IDS]
        else:
            pad_query_target = tip_target
        eye3 = np.eye(3)
        for i in range(count):
            for f in range(5):
                if contact_weight[i, f] > 0.0:
                    hit = surface.query(pad_query_target[i, f], i)
                    surface_targets[i, f] = hit.point       # 最近表面接触目标点 p_surf
                    surface_normals[i, f] = hit.normal_out  # 表面近似单位外法向 n_out
                    nn = np.outer(hit.normal_out, hit.normal_out)
                    # 各向异性 3x3 贴面位置权重矩阵：
                    # - 法向投影 n*n^T 除以 surface_sigma_m（高权重紧贴表面深度）
                    # - 切向投影 (I - n*n^T) 除以 surface_tangent_sigma_m（较松权重允许指腹在切平面微调以换取平贴）
                    # - 整体乘以 sqrt(w_f)，使得平方代价 0.5*||r||^2 与接触权重 w_f 呈线性比例
                    surface_weight_mats[i, f] = np.sqrt(contact_weight[i, f]) * (
                        nn / surface_sigma_m + (eye3 - nn) / surface_tangent_sigma_m)

    if motion_task is not None:
        tip_sigma = float(task['tip_sigma_m'])
        joint_sigma = float(task['joint_sigma_m'])
        if not np.isfinite([tip_sigma, joint_sigma]).all() or min(tip_sigma, joint_sigma) <= 0:
            raise ValueError('末端及指节位置误差尺度必须为正数')
        # The four finger MCP/PIP origins correspond to link_2/link_3.
        # Position Jacobian rows 3,6,... are replaced by distal tips in evaluate().
        knuckles = np.array([3, 4, 6, 7, 9, 10, 12, 13])
        knuckle_targets = observed[:, [5, 6, 9, 10, 13, 14, 17, 18]]
    elif task is not None:
        surface_weight_mats *= pos_scale[None, :, None, None]

    def pose(q, index, jacobian=False):
        """单帧几何与触觉软约束残差向量 r(q)（非线性最小二乘最小化 0.5 * ||r(q)||^2）。"""
        k = kin.evaluate(q, derivatives=jacobian,
                         pad_locals=pad_locals[index] if tactile_active else None)
        f_mask = finger_weight_mask[index]
        b_mask = bone_weight_mask[index]
        if tactile_active:
            # 触觉门控退让系数：当手指接触物体 (w_f -> 1) 时，自动淡出自由空间指尖位置约束，避免与表面贴合目标冲突
            w = contact_weight[index]
            thumb_keep = f_mask[0] * (1.0 - w[0])                     # 拇指未接触时保持 1，满接触时退为 0
            pinch_keep = f_mask[0] * f_mask[1:] * (1.0 - np.maximum(w[0], w[1:]))  # 任一方未观测或接触时淡出捏合向量约束
            shape_keep = f_mask * (1.0 - w)                           # 未观测或接触手指自动屏蔽自由空间手形约束
        else:
            thumb_keep = f_mask[0]
            pinch_keep = f_mask[0] * f_mask[1:]
            shape_keep = f_mask
        if task is not None:
            # No precision grip requirement during sustained kneading.
            thumb_keep = 0.
            pinch_keep = np.zeros(4)
            shape_keep = f_mask
        if motion_task is not None:
            # Robot mount and FZMotion wrist are not homologous points.
            shape_keep = np.zeros(5)
            tip_weight = (pos_scale * f_mask / tip_sigma)[:, None]
            joint_weight = np.repeat(f_mask[1:], 2)[:, None] / joint_sigma
        parts = [
            # [约束 1] 自由空间拇指末端 3D 位置跟踪：(p_thumb - p_thumb_target) * thumb_keep / thumb_sigma_m (3维)
            thumb_keep * (k['tips'][0] - tip_target[index, 0]) / settings.thumb_sigma_m,
            # [约束 2] 自由空间四指相对拇指捏合向量跟踪：((p_i - p_0) - pinch_target) * pinch_keep / (2 * pinch_sigma_m) (12维)
            ((k['tips'][1:] - k['tips'][:1] - pinch[index]) * pinch_keep[:, None]
             / (2 * settings.pinch_sigma_m)).ravel(),
            # [约束 3] 自由空间五指相对手腕缩放手形跟踪：((p_f - p_wrist) - shape_target) * shape_weight * shape_keep / (sqrt(5) * shape_sigma_m) (15维)
            ((k['tips'] - k['wrist'] - shape[index]) * (shape_weight[index] * shape_keep)[:, None]
             / (np.sqrt(5) * settings.shape_sigma_m)).ravel(),
        ]
        # [约束 4] 15 节指骨（含末节 link_4）示教朝向跟踪约束 (15×3 = 45维)：
        # 采用 SO(3) 对数映射旋转向量误差，除以 sqrt(15) * bone_sigma_rad（单指节有效尺度约 1.356 rad）。
        # 对未观测到的指骨（b_mask == 0）直接屏蔽残差，避免跟踪缺帧回退姿态。
        bone_error, bone_jac = rotation_errors(
            k['bones'], bone_targets[index], k['bone_jac'] if jacobian else None)
        parts.append(np.ravel(bone_error * b_mask[:, None]) / (np.sqrt(15) * settings.bone_sigma_rad))
        # [约束 5] 机械臂末端手腕 3D 旋转朝向约束 (3维)：SO(3) 旋转向量误差除以 wrist_sigma_rad
        wrist_error, wrist_jac = rotation_error(k['wrist_rotation'], target_r[index],
                                               k['wrist_rotation_jac'] if jacobian else None)
        parts.append(wrist_error / settings.wrist_sigma_rad)
        if task is not None:
            parts.append((k['wrist'] - wrist_path[index]) / wrist_sigma)
            if flex_scale is not None:
                parts.append((q[columns] - flex_target[index]) / flex_scale)
        if motion_task is not None:
            parts.append(((k['tips'] - tip_target[index]) * tip_weight).ravel())
            joints = kin.data.xpos[kin.bone_ids[knuckles]]
            parts.append(((joints - knuckle_targets[index]) * joint_weight).ravel())
        if tactile_active:
            w = contact_weight[index]
            # [约束 6] 触觉门控的指腹表面位置贴合约束（法向紧贴 + 切向柔顺，5×3 = 15维）：
            # 通过预计算的各向异性权重矩阵 surface_weight_mats 分别施加法向 (1/surface_sigma_m) 与切向 (1/surface_tangent_sigma_m) 权重
            surf_diff = np.where(w[:, None] > 0.0, k['pads'] - np.nan_to_num(surface_targets[index]), 0.0)
            parts.append(np.einsum('fij,fj->fi', surface_weight_mats[index], surf_diff).ravel())
            if pad_align_sigma_rad is not None:
                # [约束 7] 触觉门控的“指腹平行于物体表面” 2-DoF 软约束 (5×3 = 15维)：
                # 机械手末节 link_4 旋转矩阵第 2 列 pad_y = R_link4[:, 1] 即为解剖指腹局部 +Y 外法向。
                # 令 pad_y + n_out -> 0（即指腹外法向与物体表面近似外法向反向平行），仅约束俯仰/滚转 2 个自由度，
                # 不锁死绕表面法向的自转自由度，并用软尺度 pad_align_sigma_rad 容忍复杂曲面近似法向噪声。
                pad_y = k['bones'][2::3, :, 1]
                align_diff = np.where(w[:, None] > 0.0, pad_y + np.nan_to_num(surface_normals[index]), 0.0)
                parts.append((np.sqrt(w)[:, None] * align_diff / pad_align_sigma_rad).ravel())
        if not jacobian:
            return np.concatenate(parts)
        # --- 以下为上述各约束残差对应的解析雅可比矩阵 dr/dq（顺序与残差严格一一对应） ---
        derivatives = [
            thumb_keep * k['tip_jac'][0] / settings.thumb_sigma_m,
            ((k['tip_jac'][1:] - k['tip_jac'][:1]) * pinch_keep[:, None, None]
             / (2 * settings.pinch_sigma_m)).reshape(-1, dof),
            ((k['tip_jac'] - k['wrist_jac']) * (shape_weight[index] * shape_keep)[:, None, None]
             / (np.sqrt(5) * settings.shape_sigma_m)).reshape(-1, dof),
            np.reshape(bone_jac * b_mask[:, None, None], (-1, dof)) / (np.sqrt(15) * settings.bone_sigma_rad),
            wrist_jac / settings.wrist_sigma_rad,
        ]
        if task is not None:
            derivatives.append(k['wrist_jac'] / wrist_sigma)
            if flex_scale is not None:
                derivatives.append(flex_jac)
        if motion_task is not None:
            derivatives.append((k['tip_jac'] * tip_weight[:, :, None]).reshape(-1, dof))
            derivatives.append((k['link_origin_jac'][knuckles] *
                                joint_weight[:, :, None]).reshape(-1, dof))
        if tactile_active:
            w = contact_weight[index]
            derivatives.append(
                np.einsum('fij,fjk->fik', surface_weight_mats[index], k['pad_jac']).reshape(-1, dof))
            if pad_align_sigma_rad is not None:
                # d(pad_y)/dq = omega_link4 x pad_y = -pad_y x omega_link4
                pad_y = k['bones'][2::3, :, 1]
                distal_ang_jac = k['bone_jac'][2::3]
                align_jac = np.cross(-pad_y[:, None, :], distal_ang_jac.transpose(0, 2, 1)).transpose(0, 2, 1)
                derivatives.append(
                    (np.sqrt(w)[:, None, None] * align_jac / pad_align_sigma_rad).reshape(-1, dof))
        return np.vstack(derivatives)

    # --- 逐帧连续 IK 求解循环（使用上一帧完整 22-DoF 解作为初值，绝不中途重置手部姿态） ---
    guesses = np.empty((count, dof))
    initialization_diagnostics = []
    total_evaluations = 0
    previous = seed
    initialization_started = time.perf_counter()
    for i in range(count):
        budget = (settings.initial_max_nfev if i == 0 else
                  settings.tracking_max_nfev if settings.initialization_mode == 'continuous' else settings.max_nfev)
        # [约束 8a] 帧间关节连续性阻尼正则项：0.5 * (q - previous)（等效标准差 2.0 rad），抑制冗余零空间跳变
        # [约束 8b] 关节物理上下限硬约束：通过 solve_frame_with_continuation(..., kin.bounds) 严格限制在物理行程内
        objective = lambda q: np.r_[pose(q, i), .5 * (q - previous)]
        result, used = solve_frame_with_continuation(
            objective, lambda q: np.vstack((pose(q, i, True), .5 * np.eye(dof))),
            previous, kin.bounds, max_nfev=settings.max_nfev, total_budget=budget,
            label=f'骨骼第 {i} 帧初始化')
        total_evaluations += used
        try:
            if settings.initialization_mode == 'continuous' or settings.trajectory_mode == 'sequential':
                if not result.success:
                    raise ValueError(f'连续初始化第 {i} 帧未收敛：已用 {used}/{budget} 次评估；'
                                     f'{result.message}')
                selected, diagnostic = select_warm_start(
                    result, previous, objective, kin.bounds,
                    thumb_sigma_m=settings.thumb_sigma_m, pinch_sigma_m=settings.pinch_sigma_m)
                diagnostic.update(initial_budget_exhausted=False, rescue_attempts=0, rescued=False)
            else:
                alternatives = ([guesses[0].copy(), np.r_[arm_seed, previous[6:]]] if i else [])
                selected, diagnostic = refine_warm_start(
                    result, previous, objective,
                    lambda q: np.vstack((pose(q, i, True), .5 * np.eye(dof))), kin.bounds,
                    alternatives, settings=settings)
        except ValueError as error:
            raise ValueError(f'骨骼首轮 IK 第 {i} 帧初始化失败：{error}') from error
        diagnostic['continued'] = bool(used > settings.max_nfev)
        if diagnostic['initial_budget_exhausted'] or diagnostic['rescue_attempts'] or diagnostic['continued']:
            diagnostic.update(frame=int(i), total_nfev=int(used), budget=int(budget))
            initialization_diagnostics.append(diagnostic)
            if diagnostic['rescue_attempts']:
                print(f'骨骼第 {i} 帧初值分支重试 {diagnostic["rescue_attempts"]} 次，'
                      f'最大指尖误差 {max(diagnostic["tip_error_mm"]):.2f} mm。', flush=True)
            elif diagnostic['initial_budget_exhausted']:
                source = '上一完整姿态' if diagnostic['used_previous'] else '有限、限位内的候选'
                print(f'骨骼第 {i} 帧初值达到 {used} 次预算，使用{source}进入全段优化；'
                      f'候选最大指尖误差 {max(diagnostic["tip_error_mm"]):.2f} mm。', flush=True)
            else:
                print(f'骨骼第 {i} 帧连续续算收敛，共 {used} 次评估，'
                      f'最大指尖误差 {max(diagnostic["tip_error_mm"]):.2f} mm。', flush=True)
        guesses[i] = previous = selected
        if count > 100 and (i + 1) % 100 == 0:
            print(f'骨骼连续 IK {i + 1}/{count}，已用 '
                  f'{time.perf_counter()-initialization_started:.1f} s。', flush=True)
    print(f'骨骼连续 IK 完成，用时 {time.perf_counter()-initialization_started:.1f} s。', flush=True)
    # --- [约束 10] 触觉法向按压力 -> 关节 PD 目标角偏置 (q_cmd = q_surf + dq) ---
    tactile_extra = {}
    if tactile_active:
        surface_error_mm = np.full((count, 5), np.nan)
        pad_align_error_deg = np.full((count, 5), np.nan)
        dq_press_all = np.zeros((count, dof))
        tau_press_all = np.zeros((count, dof))
        # 每指期望法向力 F_f(t) = target_force_n * activation_f(t)
        desired_forces = target_force_n * tactile_activation
        guesses_cmd = guesses.copy()
        for i in range(count):
            if np.any(contact_weight[i] > 0.0):
                k_surf = kin.evaluate(guesses[i], pad_locals=pad_locals[i])
                for f in range(5):
                    if contact_weight[i, f] > 0.0:
                        surface_error_mm[i, f] = float(
                            np.linalg.norm(k_surf['pads'][f] - surface_targets[i, f]) * 1000.0)
                        cos_a = float(np.clip(
                            np.dot(k_surf['bones'][2 + 3 * f, :, 1], -surface_normals[i, f]), -1.0, 1.0))
                        pad_align_error_deg[i, f] = float(np.degrees(np.arccos(cos_a)))
            if np.any(desired_forces[i] > 0.0):
                dq, tau = pd_force_joint_offset(
                    kin, guesses[i], pad_locals[i], surface_normals[i], desired_forces[i],
                    arm_kp=arm_kp, hand_kp=hand_kp,
                    arm_torque_limit=arm_ulim, hand_torque_limit=hand_ulim)
                dq_press_all[i] = dq
                tau_press_all[i] = tau
                guesses_cmd[i] = guesses[i] + dq
        guesses = guesses_cmd
        tactile_extra = dict(
            tactile_activation=tactile_activation,
            tactile_contact_weight=contact_weight,
            tactile_desired_force_n=desired_forces,
            tactile_surface_targets=surface_targets,
            tactile_surface_normals=surface_normals,
            tactile_surface_error_mm=surface_error_mm,
            tactile_pad_align_error_deg=pad_align_error_deg,
            tactile_dq_press_deg=np.degrees(dq_press_all),
            tactile_tau_nm=tau_press_all,
        )
    optimization_started = time.perf_counter()

    # --- [约束 9] 全轨迹时间平滑与边界保持约束 ---
    if settings.trajectory_mode == 'sequential':
        # [约束 9c] sequential 模式：对逐帧连续 IK 轨迹做一次间隔为 sequential_smoothing_s (0.15 s) 的三次 B 样条线性平滑，
        # 并将样条控制点裁剪到物理行程 kin.bounds 内（利用 B 样条凸组合非负归一性质，确保平滑后任意时刻绝不越界）。
        basis,_=spline_basis(times_s,settings.sequential_smoothing_s)
        controls=np.linalg.lstsq(basis.toarray(),guesses,rcond=None)[0]
        rows=bounded_spline_samples(basis,np.clip(controls,*kin.bounds),kin.bounds)
        result = OptimizeResult(success=True, nfev=total_evaluations,
                                cost=sum(float(pose(q,i) @ pose(q,i)) / 2 for i,q in enumerate(rows)))
        print(f'连续逐帧 IK + {settings.sequential_smoothing_s:g} s 线性样条平滑，'
              '跳过整段非线性优化；接下来进行误差与限速验收。', flush=True)
    else:
        # [约束 9a/9b] global 模式：将整段几何/触觉残差按帧时长积分加权，并与按限速归一化的速度惩罚 (velocity_weight)
        # 和加速度惩罚 (acceleration_weight) 联合做带硬边界的三次 B 样条控制点非线性优化。
        dt = np.diff(times_s)
        duration = times_s[-1] - times_s[0]
        quadrature = np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]
        frame_weight = np.sqrt(quadrature / duration)
        velocity_operator = diags((-1 / dt, 1 / dt), (0, 1), shape=(count - 1, count)).tocsr()
        mid_dt = (dt[:-1] + dt[1:]) / 2
        acceleration_operator = (diags((-1 / mid_dt, 1 / mid_dt), (0, 1),
                                       shape=(count - 2, count - 1)) @ velocity_operator).tocsr()
        velocity_limits = np.r_[np.full(6, arm_rate[0]), np.full(dof - 6, hand_rate[0])]
        acceleration_limits = np.r_[np.full(6, arm_rate[1]), np.full(dof - 6, hand_rate[1])]
        temporal = vstack((
            kron(diags(np.sqrt(dt / duration)) @ velocity_operator,
                 diags(settings.velocity_weight / velocity_limits)),
            kron(diags(np.sqrt(mid_dt / duration)) @ acceleration_operator,
                 diags(settings.acceleration_weight / acceleration_limits)),
        ), format='csr')
        basis, _ = spline_basis(times_s, settings.knot_interval_s)
        control_count = basis.shape[1]
        expansion = kron(basis, diags(np.ones(dof)), format='csr')
        # Coefficients stay inside joint bounds. A clamped B-spline is a convex
        # combination of them, so every intermediate pose also respects the bounds.
        controls = np.linalg.lstsq(basis.toarray(), guesses, rcond=None)[0]
        controls = np.clip(controls, kin.bounds[0], kin.bounds[1])
        temporal = temporal @ expansion

        evaluations = 0

        def residual(flat):
            nonlocal evaluations
            rows = basis @ flat.reshape(control_count, dof)
            geometry = np.concatenate([frame_weight[i] * pose(q, i) for i, q in enumerate(rows)])
            evaluations += 1
            if count > 100 and evaluations % 10 == 0:
                print(f'骨骼多帧优化 {evaluations} 次目标评估，已用 '
                      f'{time.perf_counter()-optimization_started:.1f} s。', flush=True)
            return np.r_[geometry, temporal @ flat]

        def jacobian(flat):
            geometry = block_diag([csr_matrix(frame_weight[i] * pose(q, i, True))
                                   for i, q in enumerate(basis @ flat.reshape(control_count, dof))], format='csr')
            return vstack((geometry @ expansion, temporal), format='csr')

        print(f'骨骼多帧优化：{count} 帧，{control_count} 组样条控制点，速度/加速度按原始时间积分。', flush=True)
        result = least_squares(residual, controls.ravel(), jac=jacobian,
                               bounds=(np.tile(kin.bounds[0], control_count), np.tile(kin.bounds[1], control_count)),
                               max_nfev=settings.max_nfev, ftol=1e-5, xtol=1e-5, gtol=1e-5,
                               tr_solver='lsmr', tr_options={'atol': settings.lsmr_tol, 'btol': settings.lsmr_tol})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f'骨骼多帧优化未收敛：已用 {result.nfev}/{settings.max_nfev} 次评估，'
                             f'{time.perf_counter()-optimization_started:.1f} s；{result.message}')
        print(f'骨骼多帧优化收敛，{result.nfev} 次评估，'
              f'用时 {time.perf_counter()-optimization_started:.1f} s。', flush=True)
        rows = bounded_spline_samples(basis, result.x.reshape(control_count, dof), kin.bounds)
    qpos, tips, wrists, rotations, bone_errors = [], [], [], [], []
    for i, q in enumerate(rows):
        k = kin.evaluate(q)
        qpos.append(kin.data.qpos.copy())
        tips.append(k['tips'])
        wrists.append(k['wrist'])
        rotations.append(k['wrist_rotation'])
        bone_errors.append(Rotation.from_matrix(
            np.swapaxes(bone_targets[i], -1, -2) @ k['bones']).magnitude())
    tips, rotations = np.asarray(tips), np.asarray(rotations)
    v, a = trajectory_derivatives(times_s, rows)
    return dict(qpos=np.asarray(qpos), tips=tips, wrists=np.asarray(wrists), rotations=rotations,
                observed=observed,
                tip_error_mm=np.where(finger_valid_mask, np.linalg.norm(tips - tip_target, axis=2) * 1000, np.nan),
                wrist_error_deg=np.degrees(Rotation.from_matrix(
                    np.swapaxes(target_r, -1, -2) @ rotations).magnitude()),
                bone_error_deg=np.where(bone_valid_mask, np.degrees(bone_errors), np.nan),
                bone_target_rot=bone_targets,
                finger_valid=finger_valid_mask, bone_valid=bone_valid_mask,
                settings=asdict(settings),
                initialization_diagnostics=initialization_diagnostics,
                bone_offsets=offsets, optimizer_success=bool(result.success),
                optimizer_cost=float(result.cost), optimizer_nfev=int(result.nfev),
                raw_velocity_peak=np.max(np.abs(v), axis=0),
                raw_acceleration_peak=np.max(np.abs(a), axis=0),
                **tactile_extra)
