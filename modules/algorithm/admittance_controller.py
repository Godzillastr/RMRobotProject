"""通过 RM65 几何雅可比生成导纳候选关节指令。"""

from dataclasses import dataclass
from threading import Lock

import numpy as np

from .admittance import AdmittanceError, AdmittanceModel, AdmittanceResult
from .geometry import _finite_array, check_SE3
from .kinematics import RM65Kinematics


class MotionLimitError(AdmittanceError):
    """当前或候选关节位置超过配置范围。"""


class JointVelocityLimitError(AdmittanceError):
    """候选关节速度超过配置上限。"""


@dataclass(frozen=True)
class JointAdmittanceResult(AdmittanceResult):
    """附加候选关节角、关节速度及候选关节角的 TCP 正解。"""

    joint: np.ndarray
    joint_velocity: np.ndarray
    command_pose: np.ndarray


class AdmittanceController:
    """将固定参数导纳产生的 TCP 速度转换为候选关节角。"""

    def __init__(self, model: RM65Kinematics, initial_pose, mass, damping, stiffness, dt, *,
                 tool_transform=None, velocity_limits=None, max_joint_speed=1.5,
                 task_rotation=None):
        self._kinematics = model
        self._joint_limits = model.joint_limits
        self._tool = np.eye(4) if tool_transform is None else check_SE3(tool_transform).copy()
        self._admittance = AdmittanceModel(
            initial_pose, mass, damping, stiffness, dt,
            velocity_limits=velocity_limits, task_rotation=task_rotation,
        )
        self._dt = float(dt)
        self._max_joint_speed = float(_finite_array(max_joint_speed, (), "max_joint_speed"))
        if self._max_joint_speed <= 0:
            raise ValueError("max_joint_speed 必须严格为正")
        self._lock = Lock()

    def _check_joints(self, joint):
        if np.any(joint < self._joint_limits[:, 0]) or np.any(joint > self._joint_limits[:, 1]):
            raise MotionLimitError(f"关节位置超过 RM65 范围，指令为 {joint}")

    def forward(self, joint):
        """计算包含工具变换的基座到 TCP 位姿。"""
        joint = _finite_array(joint, (6,), "joint")
        self._check_joints(joint)
        return check_SE3(self._kinematics.forward(joint) @ self._tool)

    def reset(self, initial_pose, *, initial_velocity=None):
        """重置导纳位姿，初始速度默认六轴为零。"""
        with self._lock:
            self._admittance.reset(initial_pose, initial_velocity=initial_velocity)

    def set_parameters(self, *, mass=None, damping=None, stiffness=None, task_rotation=None):
        """更新底层导纳的对角 M/D/K 或任务坐标系旋转。"""
        with self._lock:
            self._admittance.set_parameters(
                mass=mass, damping=damping, stiffness=stiffness, task_rotation=task_rotation
            )

    def step(self, command_joint, measured_wrench, target_pose, *, desired_wrench=None,
             feedforward_wrench=None, target_velocity=None, target_acceleration=None):
        """用当前指令的 TCP 正解计算导纳，再求关节速度并积分。"""
        joint = _finite_array(command_joint, (6,), "command_joint")
        with self._lock:
            return self._step(joint, measured_wrench, target_pose, desired_wrench=desired_wrench,
                              feedforward_wrench=feedforward_wrench, target_velocity=target_velocity,
                              target_acceleration=target_acceleration)

    def _step(self, joint, measured_wrench, target_pose, **kwargs):
        self._check_joints(joint)
        # joint 是上一条成功发送的目标关节角；J 将关节速度映射为基座系六维速度。
        current_pose, jacobian = self._kinematics.forward_and_jacobian(joint, tool_transform=self._tool)
        current_pose = check_SE3(current_pose)
        try:
            condition = np.linalg.cond(jacobian)
        except np.linalg.LinAlgError as exc:
            raise AdmittanceError("无法计算几何雅可比条件数") from exc
        if not np.isfinite(condition) or condition > 1e8:
            raise AdmittanceError("几何雅可比奇异或条件数超过 1e8")

        # 控制器持有锁并独占导纳模型，全部关节检查通过后才提交导纳状态。
        # 先由六维外力得到导纳速度 v；当前工作流 K=0，方程为 M*v_dot + D*v = F。
        result = self._admittance._propose_step(
            measured_wrench, target_pose, command_pose=current_pose, **kwargs
        )
        try:
            with np.errstate(over="raise", invalid="raise"):
                # J*q_dot = v：将导纳的线/角速度换成六个关节的速度，单位 rad/s。
                joint_velocity = np.linalg.solve(jacobian, result.velocity)
                if not np.isfinite(joint_velocity).all():
                    raise AdmittanceError("关节速度包含非有限数值")
                if np.any(np.abs(joint_velocity) > self._max_joint_speed):
                    raise JointVelocityLimitError(
                        f"关节速度超过 ±{self._max_joint_speed} rad/s，指令为 {joint_velocity}"
                    )
                # dq = q_dot*dt；SDK 最终接收 next_joint 这个绝对角度目标，而不是 dq。
                next_joint = joint + joint_velocity * self._dt
                command_pose = self.forward(next_joint)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise AdmittanceError("关节数值计算失败") from exc
        output = JointAdmittanceResult(
            result.pose, result.velocity, result.acceleration, next_joint, joint_velocity, command_pose
        )
        self._admittance._commit_step(result)
        return output
