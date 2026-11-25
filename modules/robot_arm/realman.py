"""RealMan API2 适配：对上提供 rad、m 和 T_base_tcp，串行调用。"""
import logging
import math
import time

import numpy as np

from modules.algorithm.geometry import _finite_array, check_SE3, euler_to_SO3, SO3_to_euler
from modules.algorithm.kinematics import RM65Kinematics
from vendor.realman import create_robot
from .interface import RobotArm, RobotArmError, finite_vector

logger = logging.getLogger(__name__)


class JointLimitError(RobotArmError):
    """目标关节角超出对应 RM65 型号的公开位置限制。"""


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} 必须为有限正数')
    try:
        value = float(_finite_array(value, (), name))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} 必须为有限正数') from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} 必须为有限正数')
    return value


class RealManRobotArm(RobotArm):
    """构造不访问硬件；connect 不改变使能、工具、工作系或故障状态。

    model 与 tool_name 必须明确指定；work_frame_name 对应的当前工作系必须与基座重合。
    Servo 使用高跟随完全透传，period 限制为 5–10 ms，主机调度由调用者负责。
    """

    def __init__(self, ip: str, *, model: str, tool_name: str,
                 work_frame_name: str = 'Base', port: int = 8080,
                 state_timeout: float = 2.0):
        for name, value in (('ip', ip), ('tool_name', tool_name), ('work_frame_name', work_frame_name)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} 必须为非空字符串')
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError('port 必须为 1–65535 的整数')
        self._kinematics = RM65Kinematics(model)
        self._limits = self._kinematics.joint_limits
        self._model = model
        self._ip, self._port = ip, port
        self._tool_name, self._work_name = tool_name, work_frame_name
        self._timeout = _positive(state_timeout, 'state_timeout')
        if self._timeout <= .05:
            raise ValueError('state_timeout 必须大于 0.05 s 的停止确认窗口')
        self._sdk = None
        self._connected = False
        self._servo_period = None
        self._tool_pose = None
        self._may_be_moving = False
        self._stopping = False

    def _require_connected(self):
        if not self._connected:
            raise RobotArmError('connection', '请先 connect()')

    def _call(self, name, *args):
        if self._sdk is None:
            raise RobotArmError(name, '尚未创建 SDK 实例')
        try:
            return getattr(self._sdk, name)(*args)
        except Exception as exc:
            raise RobotArmError(name, 'SDK 调用异常') from exc

    @staticmethod
    def _check_code(name, code):
        if isinstance(code, bool) or not isinstance(code, int):
            raise RobotArmError(name, 'SDK 返回无效状态码')
        if code != 0:
            raise RobotArmError(name, 'SDK 返回失败', code=code)

    def _status(self, name, *args):
        self._check_code(name, self._call(name, *args))

    def _data(self, name):
        value = self._call(name)
        if not isinstance(value, tuple) or len(value) != 2:
            raise RobotArmError(name, 'SDK 返回结构应为 (code, data)')
        self._check_code(name, value[0])
        return value[1]

    @staticmethod
    def _matrix(values):
        pose = finite_vector(values, 6, 'SDK pose')
        matrix = np.eye(4)
        matrix[:3, :3] = euler_to_SO3(pose[3:])
        matrix[:3, 3] = pose[:3]
        return matrix

    def _check_frames(self):
        try:
            work = self._data('rm_get_current_work_frame')
            tool = self._data('rm_get_current_tool_frame')
            if work['name'] != self._work_name or tool['name'] != self._tool_name:
                raise ValueError('当前工具/工作坐标系名称与构造配置不一致')
            if not np.allclose(self._matrix(work['pose']), np.eye(4), atol=1e-6, rtol=0):
                raise ValueError('当前工作坐标系与机械臂基座不重合')
            tool_pose = self._matrix(tool['pose'])
            if self._tool_pose is not None and not np.allclose(tool_pose, self._tool_pose, atol=1e-6, rtol=0):
                raise ValueError('连接期间工具 TCP 偏置发生变化')
            return tool_pose
        except RobotArmError:
            raise
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise RobotArmError('frames', str(exc)) from exc

    def connect(self) -> None:
        if self._connected:
            return
        if self._sdk is not None:
            raise RobotArmError('connect', '上次连接清理未完成，请先 disconnect()')
        try:
            self._sdk = create_robot()
            handle = self._call('rm_create_robot_arm', self._ip, self._port)
            if not isinstance(getattr(handle, 'id', None), int) or handle.id < 0:
                self._sdk = None
                raise RobotArmError('connect', 'SDK 未返回有效连接句柄')
            if getattr(self._sdk, 'arm_dof', None) != 6:
                raise RobotArmError('connect', 'SDK 连接期间未完成六轴信息初始化')
            info = self._data('rm_get_robot_info')
            # 新四代固件将物理 6FB/6FB-V 在公开字典中改名为 6F/6F-V，
            # 与旧分体式 6F 混名；仅公开结果不能可靠决定 MDH d6，必须拒绝。
            if (isinstance(info, dict) and info.get('robot_controller_version') == 4
                    and info.get('force_type') in ('6F', '6F-V')):
                raise RobotArmError('connect', '四代控制器末端命名有歧义，不能确定 RM65 物理末端尺寸')
            if (not isinstance(info, dict) or info.get('arm_dof') != 6
                    or info.get('arm_model') != 'RM_65'
                    or info.get('force_type') != self._model.removeprefix('RM65-')):
                raise RobotArmError('connect', '实机型号/末端版本与选定 RM65 模型不匹配')
            self._tool_pose = self._check_frames()
            self._connected = True
        except BaseException as exc:
            if self._sdk is not None and self._has_valid_handle():
                try:
                    self._status('rm_delete_robot_arm')
                    self._sdk = None
                except RobotArmError:
                    logger.exception('连接失败后释放句柄失败，保留句柄供 disconnect 重试')
            else:
                self._sdk = None
            if isinstance(exc, (RobotArmError, KeyboardInterrupt, SystemExit)):
                raise
            raise RobotArmError('connect', '初始化失败') from exc
        logger.info('睿尔曼连接成功：%s，未请求使能', self._ip)

    def _has_valid_handle(self):
        try:
            handle_id = self._sdk.handle.contents.id
            return isinstance(handle_id, int) and handle_id >= 0
        except (AttributeError, ValueError, TypeError):
            return False

    def disconnect(self) -> None:
        if self._sdk is None:
            return
        if self._servo_period is not None or self._may_be_moving:
            self.stop()  # 包括运动回执丢失；停止失败保留连接供调用者重试。
        self._status('rm_delete_robot_arm')
        self._sdk = None
        self._connected = False
        self._tool_pose = None
        logger.info('睿尔曼连接已释放')

    def _enabled_flags(self):
        self._require_connected()
        flags = self._data('rm_get_joint_en_state')
        if (not isinstance(flags, list) or len(flags) != 6
                or any(type(v) not in (int, bool) or v not in (0, 1) for v in flags)):
            raise RobotArmError('rm_get_joint_en_state', '无效的六轴使能状态')
        return flags

    def is_enabled(self) -> bool:
        return all(self._enabled_flags())

    def _set_enabled(self, enabled):
        self._require_connected()
        for index in range(1, 7):
            self._status('rm_set_joint_en_state', index, int(enabled))
        deadline = time.monotonic() + self._timeout
        while True:
            if all(v == int(enabled) for v in self._enabled_flags()):
                return
            if time.monotonic() >= deadline:
                raise RobotArmError('enable' if enabled else 'disable', '使能状态确认超时')
            time.sleep(min(.01, max(0, deadline-time.monotonic())))

    def enable(self) -> None:
        self._set_enabled(True)

    def disable(self) -> None:
        self.stop()
        self._set_enabled(False)

    def _state(self):
        self._require_connected()
        state = self._data('rm_get_current_arm_state')
        try:
            if not isinstance(state, dict):
                raise ValueError('状态不是字典')
            err = state['err']
            if err['err_len'] != 0 or err['err']:
                raise ValueError(f"控制器报告故障：{err}")
            joint = finite_vector(state['joint'], 6, 'SDK joint')
            pose = self._matrix(state['pose'])
            return joint, pose
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise RobotArmError('rm_get_current_arm_state', str(exc)) from exc

    def get_joint(self) -> tuple[float, ...]:
        return tuple(np.deg2rad(self._state()[0]))

    def get_pose(self) -> np.ndarray:
        self._require_connected()
        self._check_frames()
        return self._state()[1]

    def _motion_ready(self, *, allow_servo=False):
        self._require_connected()
        if self._stopping:
            raise RobotArmError('motion', '停止尚未确认，请先重试 stop()/end_servo()/disconnect()')
        if self._servo_period is not None and not allow_servo:
            raise RobotArmError('motion', 'Servo 会话中不能执行阻塞运动')
        if self._may_be_moving and self._servo_period is None:
            raise RobotArmError('motion', '上次运动状态未确认，请先 stop()')
        if not self.is_enabled():
            raise RobotArmError('motion', '六个关节尚未全部使能')
        self._check_frames()

    @staticmethod
    def _velocity(value):
        value = _positive(value, 'move_velocity')
        if not value.is_integer() or not 1 <= value <= 100:
            raise ValueError('RealMan SDK 的 move_velocity 必须是 1–100 的整数百分比')
        return int(value)

    def _joint_target(self, q):
        q = _finite_array(q, (6,), 'q').copy()
        bad = (q < self._limits[:, 0]) | (q > self._limits[:, 1])
        if np.any(bad):
            axes = ', '.join(f'J{i+1}' for i in np.flatnonzero(bad))
            raise JointLimitError('joint_target', f'{axes} 目标超出关节限位')
        return q

    def move_pose(self, tcp_pose: np.ndarray, move_velocity: float = 20) -> None:
        target = check_SE3(tcp_pose)
        velocity = self._velocity(move_velocity)
        self._motion_ready()
        pose = [*target[:3, 3], *SO3_to_euler(target[:3, :3])]
        self._may_be_moving = True
        self._status('rm_movej_p', pose, velocity, 0, 0, 1)
        self._may_be_moving = False

    def move_joint(self, q, *, tcp_pose=None, move_velocity=20) -> None:
        q = self._joint_target(q)
        velocity = self._velocity(move_velocity)
        self._motion_ready()
        if tcp_pose is not None:
            target = check_SE3(tcp_pose)
            predicted = self._kinematics.forward(q) @ self._tool_pose
            if not np.allclose(target, predicted, atol=1e-5, rtol=0):
                raise ValueError('tcp_pose 与 q、当前 TCP 的模型正解不一致')
        self._may_be_moving = True
        self._status('rm_movej', np.rad2deg(q).tolist(), velocity, 0, 0, 1)
        self._may_be_moving = False

    def start_servo(self, *, period: float) -> None:
        period = _positive(period, 'period')
        if not .005 <= period <= .01:
            raise ValueError('此适配器高跟随 Servo 周期必须为 0.005–0.010 s')
        self._motion_ready()
        self._servo_period = period

    def servo_joint(self, q) -> None:
        q = self._joint_target(q)
        if self._servo_period is None:
            raise RobotArmError('servo_joint', '请先 start_servo(period=...)')
        self._motion_ready(allow_servo=True)
        self._may_be_moving = True
        self._status('rm_movej_canfd', np.rad2deg(q).tolist(), True, 0, 0, 0)

    def end_servo(self) -> None:
        if self._servo_period is not None:
            self.stop()

    def stop(self) -> None:
        self._require_connected()
        self._may_be_moving = True
        self._stopping = True
        self._status('rm_set_arm_stop')
        deadline = time.monotonic() + self._timeout
        previous = None
        stable_since = None
        reference = None
        while True:
            trajectory = self._call('rm_get_arm_current_trajectory')
            if (not isinstance(trajectory, dict)
                    or type(trajectory.get('trajectory_type')) is not int):
                raise RobotArmError('stop', 'SDK 返回无效轨迹状态')
            self._check_code('rm_get_arm_current_trajectory', trajectory.get('return_code'))
            try:
                joint = np.array(finite_vector(self._data('rm_get_joint_degree'), 6, 'SDK joint'))
            except ValueError as exc:
                raise RobotArmError('stop', '实际关节反馈无效') from exc
            now = time.monotonic()
            if now >= deadline:
                raise RobotArmError('stop', '停止状态确认超时，保留连接以便重试')
            # 不经规划的透传也可能报告无规划，另外验证50ms窗口内所有角度
            # 相对窗口起点不超过0.001度；使用新请求的数据，不重复读取缓存。
            if trajectory['trajectory_type'] == 0:
                if reference is None or np.any(np.abs(joint-reference) > .001):
                    reference = joint
                    stable_since = now
                elif previous is not None and now-stable_since >= .05:
                    break
            else:
                reference = stable_since = None
            previous = joint
            time.sleep(min(.01, max(0, deadline-now)))
        self._servo_period = None
        self._may_be_moving = False
        self._stopping = False
