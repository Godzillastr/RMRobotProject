"""RealMan API2 适配：对上提供 rad、m 和 T_base_tcp，串行调用。"""
import logging
import math
import time

import numpy as np

from modules.algorithm.geometry import _finite_array, check_SE3, euler_to_SO3, SO3_to_euler
from modules.algorithm.kinematics import RM65Kinematics
from vendor.realman import create_robot
from .interface import RobotArm, RobotArmError, finite_vector
from .realman_realtime import RealtimeFeedback

logger = logging.getLogger(__name__)

_STOP_STABILITY_TOLERANCE_DEG = .005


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

    model 必须明确指定。控制模式要求 tool_name，当前工作系必须与基座重合。
    read_only=True 时无需工具/工作系配置，仅支持关节和使能状态读取，不允许 TCP 查询及控制。
    Servo 使用高跟随完全透传，period 限制为 5–10 ms，主机调度由调用者负责。
    start_servo(realtime=True) 可使用 UDP 缓存反馈，停止确认后恢复原上报配置。
    """

    def __init__(self, ip: str, *, model: str, tool_name: str | None = None,
                 work_frame_name: str = 'Base', port: int = 8080,
                 state_timeout: float = 2.0, read_only: bool = False):
        if not isinstance(read_only, bool):
            raise ValueError('read_only 必须为 bool')
        for name, value in (('ip', ip), ('work_frame_name', work_frame_name)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} 必须为非空字符串')
        if tool_name is None:
            if not read_only:
                raise ValueError('控制模式必须明确指定 tool_name；仅读取关节时使用 read_only=True')
        elif not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError('tool_name 必须为非空字符串')
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError('port 必须为 1–65535 的整数')
        self._kinematics = RM65Kinematics(model)
        self._limits = self._kinematics.joint_limits
        self._model = model
        self._ip, self._port = ip, port
        self._tool_name, self._work_name = tool_name, work_frame_name
        self._read_only = read_only
        self._timeout = _positive(state_timeout, 'state_timeout')
        if self._timeout <= .05:
            raise ValueError('state_timeout 必须大于 0.05 s 的停止确认窗口')
        self._sdk = None
        self._connected = False
        self._servo_period = None
        self._tool_pose = None
        self._may_be_moving = False
        self._stopping = False
        self._realtime = None
        self._feedback_stamp = None
        self._validated_udp_pose = None
        self._feedback_position_tolerance = .003
        self._feedback_rotation_tolerance = .02
        self._last_servo_sent_at = None
        self._tcp_feedback = False
        self._command_only = False
        self._tcp_state = None

    def _require_connected(self):
        if not self._connected:
            raise RobotArmError('connection', '请先 connect()')

    def _require_control(self, operation):
        if self._read_only:
            raise RobotArmError(operation, 'read_only=True 仅支持关节和使能状态读取，不支持 TCP 查询或控制')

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
        self._require_control('frames')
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
            if not self._read_only:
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
        if self._servo_period is not None or self._may_be_moving or self._realtime is not None:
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

    def _trajectory_type(self, operation):
        trajectory = self._call('rm_get_arm_current_trajectory')
        if not isinstance(trajectory, dict) or type(trajectory.get('trajectory_type')) is not int:
            raise RobotArmError(operation, 'SDK 返回无效轨迹状态')
        self._check_code('rm_get_arm_current_trajectory', trajectory.get('return_code'))
        return trajectory['trajectory_type']

    def is_idle(self) -> bool:
        """读取控制器是否无活动规划轨迹。"""
        self._require_connected()
        return self._trajectory_type('rm_get_arm_current_trajectory') == 0

    def _set_enabled(self, enabled):
        self._require_connected()
        self._require_control('enable' if enabled else 'disable')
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
        requested_at = time.monotonic()
        self._tcp_state = None
        state = self._data('rm_get_current_arm_state')
        try:
            if not isinstance(state, dict):
                raise ValueError('状态不是字典')
            err = state['err']
            if (not isinstance(err, dict) or type(err.get('err_len')) is not int
                    or not isinstance(err.get('err'), list)
                    or err['err_len'] != len(err['err'])):
                raise ValueError(f"无效的控制器错误码结构：{err}")
            # SDK 按 err_len 返回十进制字符串；['0'] 表示系统正常。
            if any(type(code) not in (int, str) or code not in (0, '0')
                   for code in err['err']):
                raise ValueError(f"控制器报告故障：{err}")
            joint = finite_vector(state['joint'], 6, 'SDK joint')
            pose = self._matrix(state['pose'])
            if self._tcp_feedback and self._servo_period is not None:
                q = np.deg2rad(joint)
                self._validate_feedback_pose(q, pose)
                # TCP 请求没有设备时间戳，按请求开始计龄，包含往返耗时。
                self._tcp_state = (q, pose, requested_at)
                self._feedback_stamp = requested_at
            return joint, pose
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise RobotArmError('rm_get_current_arm_state', str(exc)) from exc

    def get_joint(self) -> tuple[float, ...]:
        if self._realtime is not None and self._servo_period is not None:
            self._require_connected()
            return tuple(self._feedback_state()[0])
        if self._tcp_feedback and self._servo_period is not None:
            self._require_connected()
            requested_at = time.monotonic()
            self._tcp_state = None  # 本次请求失败时，不能继续采用上次的关节反馈。
            values = self._data('rm_get_joint_degree')
            try:
                q = np.deg2rad(finite_vector(values, 6, 'SDK joint'))
            except ValueError as exc:
                raise RobotArmError('rm_get_joint_degree', str(exc)) from exc
            self._tcp_state = (q, None, requested_at)
            self._feedback_stamp = requested_at
            return tuple(q)
        return tuple(np.deg2rad(self._state()[0]))

    def _feedback_state(self):
        q, values, stamp = self._realtime.snapshot()
        pose = self._matrix(values)
        # snapshot 每次检查反馈的新鲜度和故障。位姿元组由接收端为每个 UDP 样本单独创建。
        if values is not self._validated_udp_pose or stamp != self._feedback_stamp:
            self._validate_feedback_pose(q, pose)
            self._validated_udp_pose = values
            self._feedback_stamp = stamp
        return q, pose

    def _validate_feedback_pose(self, q, pose):
        predicted = self._kinematics.forward(q) @ self._tool_pose
        position = np.linalg.norm(predicted[:3, 3] - pose[:3, 3])
        rotation = predicted[:3, :3] @ pose[:3, :3].T
        angle = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        if position > self._feedback_position_tolerance or angle > self._feedback_rotation_tolerance:
            raise RobotArmError('feedback', '反馈 TCP 与模型/启动时工具变换不一致')

    def _tcp_feedback_state(self):
        if self._tcp_state is None:
            self.get_joint()
        # TCP 不再按反馈年龄拒绝发送；查询失败仍会清空缓存并报错。
        q, pose, _ = self._tcp_state
        return q, pose

    def get_feedback_age(self):
        """上次反馈的主机年龄（s）；TCP 从请求开始计龄，无缓存模式为 NaN。"""
        return float('nan') if self._feedback_stamp is None else time.monotonic() - self._feedback_stamp

    def get_pose(self) -> np.ndarray:
        self._require_connected()
        if self._realtime is not None and self._servo_period is not None:
            self._require_control('get_pose')
            return self._feedback_state()[1]
        if self._tcp_feedback and self._servo_period is not None:
            self._require_control('get_pose')
            return self._state()[1]
        self._check_frames()
        return self._state()[1]

    def _motion_ready(self, *, allow_servo=False):
        self._require_connected()
        self._require_control('motion')
        if self._stopping:
            raise RobotArmError('motion', '停止尚未确认，请先重试 stop()/end_servo()/disconnect()')
        if self._servo_period is not None and not allow_servo:
            raise RobotArmError('motion', 'Servo 会话中不能执行阻塞运动')
        if self._may_be_moving and self._servo_period is None:
            raise RobotArmError('motion', '上次运动状态未确认，请先 stop()')
        if allow_servo and self._command_only:
            # 显式启用的临时指令角模式：不读取或校验实时反馈；本地运动/时序保护仍生效。
            return
        if allow_servo and self._realtime is not None:
            # UDP 已含使能、故障、状态和 TCP 位姿；周期内不再等待 TCP 查询。
            self._feedback_state()
        elif allow_servo and self._tcp_feedback:
            # 复用本步的关节反馈；周期内不再查询完整状态、使能和坐标系。
            self._tcp_feedback_state()
        else:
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

    def start_servo(self, *, period: float, realtime=False, tcp_feedback=False, command_only=False, feedback_ip=None,
                    feedback_port=8089, feedback_max_age=.02, feedback_timeout=2.,
                    position_tolerance=.003, rotation_tolerance=.02) -> None:
        period = _positive(period, 'period')
        if not .005 <= period <= .01:
            raise ValueError('此适配器高跟随 Servo 周期必须为 0.005–0.010 s')
        if not isinstance(realtime, bool):
            raise ValueError('realtime 必须为 bool')
        if not isinstance(tcp_feedback, bool) or (realtime and tcp_feedback):
            raise ValueError('tcp_feedback 必须为 bool，且不能与 realtime 同时启用')
        if not isinstance(command_only, bool) or (command_only and (realtime or tcp_feedback)):
            raise ValueError('command_only 必须为 bool，且不能与实时反馈模式同时启用')
        feedback_max_age = _positive(feedback_max_age, 'feedback_max_age')
        feedback_timeout = _positive(feedback_timeout, 'feedback_timeout')
        position_tolerance = _positive(position_tolerance, 'position_tolerance')
        rotation_tolerance = _positive(rotation_tolerance, 'rotation_tolerance')
        if self._servo_period is not None or self._realtime is not None:
            raise RobotArmError('start_servo', 'Servo 会话已存在，请先 end_servo()')
        self._motion_ready()
        self._feedback_stamp = None
        self._validated_udp_pose = None
        self._last_servo_sent_at = None
        self._feedback_position_tolerance = position_tolerance
        self._feedback_rotation_tolerance = rotation_tolerance
        self._tcp_feedback = tcp_feedback
        self._command_only = command_only
        self._tcp_state = None
        if realtime:
            self._realtime = RealtimeFeedback(self._sdk, self._ip, host_ip=feedback_ip,
                port=feedback_port, max_age=feedback_max_age)
            try:
                self._realtime.start(timeout=feedback_timeout)
                self._feedback_state()
            except BaseException:
                try:
                    self._realtime.close()
                except Exception:
                    logger.exception('Servo 启动失败后恢复 UDP 配置失败，保留状态供清理重试')
                else:
                    self._realtime = None
                self._feedback_stamp = None
                raise
        self._servo_period = period

    def servo_joint(self, q, *, deadline: float | None = None,
                    timing: dict[str, float] | None = None) -> None:
        """发送透传目标；deadline 和 timing 使用主机单调时钟，单位为秒。"""
        if timing is not None:
            timing['servo_begin'] = time.monotonic()
        q = self._joint_target(q)
        if self._servo_period is None:
            raise RobotArmError('servo_joint', '请先 start_servo(period=...)')
        if deadline is not None:
            if isinstance(deadline, bool):
                raise ValueError('deadline 必须为有限单调时钟时间')
            deadline = float(_finite_array(deadline, (), 'deadline'))
        self._check_servo_time(deadline, timing=timing, checkpoint='first_check')
        try:
            self._motion_ready(allow_servo=True)
        finally:
            if timing is not None:
                timing['ready_end'] = time.monotonic()
        # 同步模式查询可能等待网络；UDP 模式检查最新缓存。两者均重查截止时间。
        self._check_servo_time(deadline, timing=timing)
        self._may_be_moving = True
        self._last_servo_sent_at = time.monotonic()
        target_deg = np.rad2deg(q).tolist()
        if timing is not None:
            timing['send_mark'] = self._last_servo_sent_at
            timing['sdk_start'] = time.monotonic()
        try:
            self._status('rm_movej_canfd', target_deg, True, 0, 0, 0)
        finally:
            if timing is not None:
                timing['sdk_end'] = time.monotonic()

    def _check_servo_time(self, deadline, *, timing=None, checkpoint='deadline_check'):
        now = time.monotonic()
        if timing is not None:
            timing[checkpoint] = now
        if (self._last_servo_sent_at is not None
                and now - self._last_servo_sent_at > .01 + 1e-9):
            gap_ms = (now - self._last_servo_sent_at) * 1000
            raise RobotArmError('servo_joint', f'高跟随指令间隔超过 10 ms（实际={gap_ms:.3f} ms），'
                               '未发送透传目标')
        if deadline is not None and now >= deadline:
            late_ms = (now - deadline) * 1000
            raise RobotArmError('servo_joint', f'已超过控制周期截止时间 {late_ms:.3f} ms，未发送透传目标')

    def end_servo(self, *, graceful=False) -> None:
        """正常完成时可请求缓停，仍用关节反馈确认停止。"""
        if self._servo_period is not None:
            if graceful:
                try:
                    self._stop('rm_set_arm_slow_stop')
                except RobotArmError as error:
                    logger.warning('缓停未获确认，改用轨迹急停：%s', error)
                    self.stop()
            else:
                self.stop()
        elif self._realtime is not None:
            self._realtime.close()
            self._realtime = None

    def stop(self) -> None:
        self._stop('rm_set_arm_stop')

    def _stop(self, command) -> None:
        self._require_connected()
        self._require_control('stop')
        self._may_be_moving = True
        self._stopping = True
        self._status(command)
        deadline = time.monotonic() + self._timeout
        previous = None
        stable_since = None
        reference = None
        sample_count = 0
        max_query_duration = 0.
        while True:
            query_started = time.monotonic()
            trajectory_type = self._trajectory_type('stop')
            try:
                joint = np.array(finite_vector(self._data('rm_get_joint_degree'), 6, 'SDK joint'))
            except ValueError as exc:
                raise RobotArmError('stop', '实际关节反馈无效') from exc
            now = time.monotonic()
            sample_count += 1
            max_query_duration = max(max_query_duration, now - query_started)
            if now >= deadline:
                delta = 0. if reference is None else float(np.max(np.abs(joint - reference)))
                stable_ms = (0. if stable_since is None or trajectory_type != 0
                             or delta > _STOP_STABILITY_TOLERANCE_DEG else (now - stable_since) * 1000)
                raise RobotArmError('stop', '停止状态确认超时，保留连接以便重试；'
                    f'最近规划类型={trajectory_type}，窗口关节变化={delta:.6f} deg，'
                    f'连续稳定={stable_ms:.3f} ms，查询次数={sample_count}，'
                    f'最慢查询={max_query_duration * 1000:.3f} ms；'
                    f'判据：规划类型=0，连续50 ms窗口关节变化≤{_STOP_STABILITY_TOLERANCE_DEG:g} deg')
            # 不经规划的透传也可能报告无规划，因此还要用新反馈检查 50 ms 内的关节稳定性。
            if trajectory_type == 0:
                if reference is None or np.any(np.abs(joint-reference) > _STOP_STABILITY_TOLERANCE_DEG):
                    reference = joint
                    stable_since = now
                elif previous is not None and now-stable_since >= .05:
                    break
            else:
                reference = stable_since = None
            previous = joint
            time.sleep(min(.01, max(0, deadline-now)))
        self._servo_period = None
        self._tcp_feedback = False
        self._command_only = False
        self._tcp_state = None
        self._may_be_moving = False
        self._stopping = False
        if self._realtime is not None:
            self._realtime.close()
            self._realtime = None
