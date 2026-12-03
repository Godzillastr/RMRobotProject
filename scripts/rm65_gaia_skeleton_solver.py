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

    def evaluate(self, q, *, derivatives=False):
        data, model = self.data, self.model
        data.qpos[self.addresses] = q
        data.qpos[self.followers] = data.qpos[self.drivers]
        mujoco.mj_kinematics(model, data)
        bones = data.xmat[self.bone_ids].reshape(-1, 3, 3).copy()
        distal = data.xpos[self.distal_ids].copy()
        tips = distal + np.einsum('fij,fj->fi', bones[2::3], self.offsets)
        result = dict(tips=tips, distal=distal, wrist=data.xpos[self.wrist_id].copy(),
                      wrist_rotation=data.xmat[self.wrist_id].reshape(3, 3).copy(), bones=bones)
        if not derivatives:
            return result
        axes, anchors = data.xaxis[self.sources], data.xanchor[self.sources]
        points = np.vstack((result['wrist'], data.xpos[self.bone_ids]))
        points[3::3] = tips
        mask = self.influence[:, :, None]
        angular = np.swapaxes(mask * axes[None], 1, 2) @ self.control_map
        offsets = points[:, None] - anchors[None]
        position = np.swapaxes(mask * np.cross(axes[None], offsets), 1, 2) @ self.control_map
        result.update(wrist_jac=position[0], tip_jac=position[3::3],
                      wrist_rotation_jac=angular[0], bone_jac=angular[1:])
        return result


@dataclass(frozen=True)
class SolverSettings:
    thumb_sigma_m: float = .003
    pinch_sigma_m: float = .006
    shape_sigma_m: float = .04
    bone_sigma_rad: float = .35
    wrist_sigma_rad: float = .5
    velocity_weight: float = .3
    acceleration_weight: float = .1
    knot_interval_s: float = .05
    lsmr_tol: float = 1e-6
    max_nfev: int = 100
    initial_max_nfev: int = 400
    tracking_max_nfev: int = 400
    initialization_mode: str = 'continuous'
    trajectory_mode: str = 'global'
    sequential_smoothing_s: float = .15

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
                          arm_rate=(.6, 8.), hand_rate=(1., 12.), settings=None):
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
    observed = np.einsum('nij,nkj->nki', recorded_r, human_points) + recorded_wrist[:, None]
    tip_target = observed[:, TIP_IDS]
    pinch = tip_target[:, 1:] - tip_target[:, :1]
    shape = float(manifest['scale']) * (tip_target - recorded_wrist[:, None])
    columns = [manifest['joint_names'].index(n) for n in kin.controls]
    seed = np.clip(np.r_[arm_seed, fingers[0, columns]], *kin.bounds)
    reference = kin.evaluate(seed)
    alignment = recorded_r[0].T @ target_r[0]
    offsets = calibrate_bone_offsets(bone_rotations[0], alignment,
                                     reference['wrist_rotation'].T @ reference['bones'])
    bone_targets = recorded_r[:, None] @ bone_rotations @ offsets
    pinch_weight = 1 / (1 + np.exp(10 * (np.linalg.norm(pinch, axis=2) - .10)))
    shape_weight = 1 - np.c_[pinch_weight.max(axis=1), pinch_weight]

    def pose(q, index, jacobian=False):
        k = kin.evaluate(q, derivatives=jacobian)
        parts = [(k['tips'][0] - tip_target[index, 0]) / settings.thumb_sigma_m,
                 ((k['tips'][1:] - k['tips'][:1] - pinch[index])
                  / (2 * settings.pinch_sigma_m)).ravel(),
                 ((k['tips'] - k['wrist'] - shape[index]) * shape_weight[index, :, None]
                  / (np.sqrt(5) * settings.shape_sigma_m)).ravel()]
        bone_error, bone_jac = rotation_errors(
            k['bones'], bone_targets[index], k['bone_jac'] if jacobian else None)
        parts.append(np.ravel(bone_error) / (np.sqrt(15) * settings.bone_sigma_rad))
        wrist_error, wrist_jac = rotation_error(k['wrist_rotation'], target_r[index],
                                               k['wrist_rotation_jac'] if jacobian else None)
        parts.append(wrist_error / settings.wrist_sigma_rad)
        if not jacobian:
            return np.concatenate(parts)
        derivatives = [k['tip_jac'][0] / settings.thumb_sigma_m,
                       ((k['tip_jac'][1:] - k['tip_jac'][:1])
                        / (2 * settings.pinch_sigma_m)).reshape(-1, dof),
                       ((k['tip_jac'] - k['wrist_jac']) * shape_weight[index, :, None, None]
                        / (np.sqrt(5) * settings.shape_sigma_m)).reshape(-1, dof),
                       np.reshape(bone_jac, (-1, dof)) / (np.sqrt(15) * settings.bone_sigma_rad),
                       wrist_jac / settings.wrist_sigma_rad]
        return np.vstack(derivatives)

    # Use the complete previous solution. Later AKO hints never reset the hand.
    guesses = np.empty((count, dof))
    initialization_diagnostics = []
    total_evaluations = 0
    previous = seed
    initialization_started = time.perf_counter()
    for i in range(count):
        budget = (settings.initial_max_nfev if i == 0 else
                  settings.tracking_max_nfev if settings.initialization_mode == 'continuous' else settings.max_nfev)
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
    optimization_started = time.perf_counter()

    if settings.trajectory_mode == 'sequential':
        # Every local solve has already converged; global stationarity is not
        # required for this mode. Geometry and command rates are checked later.
        # One linear fit suppresses frame noise; there is no whole-trajectory
        # nonlinear optimizer or convergence loop. Validate geometry afterward.
        basis,_=spline_basis(times_s,settings.sequential_smoothing_s)
        controls=np.linalg.lstsq(basis.toarray(),guesses,rcond=None)[0]
        rows=bounded_spline_samples(basis,np.clip(controls,*kin.bounds),kin.bounds)
        result = OptimizeResult(success=True, nfev=total_evaluations,
                                cost=sum(float(pose(q,i) @ pose(q,i)) / 2 for i,q in enumerate(rows)))
        print(f'连续逐帧 IK + {settings.sequential_smoothing_s:g} s 线性样条平滑，'
              '跳过整段非线性优化；接下来进行误差与限速验收。', flush=True)
    else:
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
                observed=observed, tip_error_mm=np.linalg.norm(tips - tip_target, axis=2) * 1000,
                wrist_error_deg=np.degrees(Rotation.from_matrix(
                    np.swapaxes(target_r, -1, -2) @ rotations).magnitude()),
                bone_error_deg=np.degrees(bone_errors), bone_target_rot=bone_targets,
                settings=asdict(settings),
                initialization_diagnostics=initialization_diagnostics,
                bone_offsets=offsets, optimizer_success=bool(result.success),
                optimizer_cost=float(result.cost), optimizer_nfev=int(result.nfev),
                raw_velocity_peak=np.max(np.abs(v), axis=0),
                raw_acceleration_peak=np.max(np.abs(a), axis=0))
