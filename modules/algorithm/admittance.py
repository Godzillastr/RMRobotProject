"""六维固定参数导纳模型。"""

from dataclasses import dataclass
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import _finite_array, check_SE3, check_SO3, rotvec_to_SO3


class AdmittanceError(RuntimeError):
    """导纳数值计算或限位检查失败。"""


class AdmittanceVelocityLimitError(AdmittanceError):
    """初始或候选笛卡尔速度超过配置上限。"""


@dataclass(frozen=True)
class AdmittanceResult:
    """成功一步的位姿、基座速度和基座加速度。"""

    pose: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


def _optional_vector(value, name):
    return np.zeros(6) if value is None else _finite_array(value, (6,), name)


class AdmittanceModel:
    """采用固定对角 M/D/K 与固定周期的笛卡尔导纳。"""

    def __init__(self, initial_pose, mass, damping, stiffness, dt, *,
                 velocity_limits=None, task_rotation=None):
        self._mass = _finite_array(mass, (6,), "mass").copy()
        self._damping = _finite_array(damping, (6,), "damping").copy()
        self._stiffness = _finite_array(stiffness, (6,), "stiffness").copy()
        if np.any(self._mass <= 0) or np.any(self._damping < 0) or np.any(self._stiffness < 0):
            raise ValueError("mass 必须严格为正，damping 和 stiffness 必须非负")
        self._dt = float(_finite_array(dt, (), "dt"))
        if self._dt <= 0:
            raise ValueError("dt 必须严格为正")
        limits = np.full(6, 1.5) if velocity_limits is None else velocity_limits
        self._limits = _finite_array(limits, (6,), "velocity_limits").copy()
        if np.any(self._limits <= 0):
            raise ValueError("velocity_limits 必须严格为正")
        self._task_rotation = None if task_rotation is None else check_SO3(task_rotation).copy()
        self._lock = Lock()
        self.reset(initial_pose)

    def set_parameters(self, *, mass=None, damping=None, stiffness=None, task_rotation=None):
        """线程安全地更新对角 M/D/K 参数或任务坐标系旋转 R_base_task。"""
        with self._lock:
            if mass is not None:
                m = _finite_array(mass, (6,), "mass").copy()
                if np.any(m <= 0):
                    raise ValueError("mass 必须严格为正")
                self._mass = m
            if damping is not None:
                d = _finite_array(damping, (6,), "damping").copy()
                if np.any(d < 0):
                    raise ValueError("damping 必须非负")
                self._damping = d
            if stiffness is not None:
                k = _finite_array(stiffness, (6,), "stiffness").copy()
                if np.any(k < 0):
                    raise ValueError("stiffness 必须非负")
                self._stiffness = k
            if task_rotation is not None:
                self._task_rotation = check_SO3(task_rotation).copy()

    def _check_velocity(self, velocity):
        if np.any(np.abs(velocity) > self._limits):
            raise AdmittanceVelocityLimitError(
                f"笛卡尔速度超过逐轴上限，速度为 {velocity}，上限为 {self._limits}"
            )

    def reset(self, initial_pose, *, initial_velocity=None):
        """重置状态，初始速度默认六轴为零。"""
        pose = check_SE3(initial_pose).copy()
        velocity = _optional_vector(initial_velocity, "initial_velocity").copy()
        self._check_velocity(velocity)
        with self._lock:
            self._pose = pose
            self._velocity = velocity

    def step(self, measured_wrench, target_pose, *, desired_wrench=None,
             feedforward_wrench=None, target_velocity=None, target_acceleration=None,
             command_pose=None):
        """计算并提交一步，所有运动量和六维力均在基座坐标系表达。"""
        with self._lock:
            result = self._propose_step(
                measured_wrench, target_pose, desired_wrench=desired_wrench,
                feedforward_wrench=feedforward_wrench, target_velocity=target_velocity,
                target_acceleration=target_acceleration, command_pose=command_pose,
            )
            self._commit_step(result)
            return result

    def _propose_step(self, measured_wrench, target_pose, *, desired_wrench=None,
                      feedforward_wrench=None, target_velocity=None, target_acceleration=None,
                      command_pose=None):
        force = _finite_array(measured_wrench, (6,), "measured_wrench")
        target = check_SE3(target_pose)
        desired = _optional_vector(desired_wrench, "desired_wrench")
        feedforward = _optional_vector(feedforward_wrench, "feedforward_wrench")
        velocity_target = _optional_vector(target_velocity, "target_velocity")
        acceleration_target = _optional_vector(target_acceleration, "target_acceleration")
        current = self._pose if command_pose is None else check_SE3(command_pose)
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                error = np.empty(6)
                error[:3] = target[:3, 3] - current[:3, 3]
                error[3:] = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
                net_wrench = force - desired + feedforward
                vel_error = velocity_target - self._velocity
                if self._task_rotation is None:
                    delta_acc = (
                        net_wrench + self._damping * vel_error + self._stiffness * error
                    ) / self._mass
                else:
                    rot = self._task_rotation
                    rt = rot.T
                    net_s = np.r_[rt @ net_wrench[:3], rt @ net_wrench[3:]]
                    vel_s = np.r_[rt @ vel_error[:3], rt @ vel_error[3:]]
                    err_s = np.r_[rt @ error[:3], rt @ error[3:]]
                    acc_s = (net_s + self._damping * vel_s + self._stiffness * err_s) / self._mass
                    delta_acc = np.r_[rot @ acc_s[:3], rot @ acc_s[3:]]
                acceleration = acceleration_target + delta_acc
                # 当前工作流 K=0、期望速度/力为0：a=(F-D*v)/M，再积分得到六维速度。
                velocity = self._velocity + acceleration * self._dt
                self._check_velocity(velocity)
                pose = np.eye(4)
                pose[:3, 3] = current[:3, 3] + velocity[:3] * self._dt
                pose[:3, :3] = rotvec_to_SO3(velocity[3:] * self._dt) @ current[:3, :3]
        except (FloatingPointError, ValueError) as exc:
            raise AdmittanceError("导纳数值计算失败") from exc
        if not np.isfinite(acceleration).all() or not np.isfinite(velocity).all() or not np.isfinite(pose).all():
            raise AdmittanceError("导纳计算产生非有限数值")
        return AdmittanceResult(pose, velocity, acceleration)

    def _commit_step(self, result):
        pose, velocity = result.pose.copy(), result.velocity.copy()
        self._pose, self._velocity = pose, velocity
