"""RealMan SDK UDP 状态缓存；只在启动/关闭时发送配置请求。"""
from copy import deepcopy
import ipaddress
import logging
import socket
import threading
import time

import numpy as np

from vendor.realman import load_sdk
from .interface import RobotArmError, finite_vector

logger = logging.getLogger(__name__)

# SDK 回调为进程全局；保持 C 回调对象存活，关闭会话后分发器丢弃数据。
_callback = None
_owner = None
_owner_lock = threading.Lock()


def _dispatch(state):
    with _owner_lock:
        owner = _owner
    if owner is not None:
        owner._receive(state)


def _check_code(operation, code):
    if type(code) is not int or code != 0:
        raise RobotArmError(operation, 'SDK UDP 配置失败', code=code)


def local_address(robot_ip):
    """由路由选择连接机械臂的本机 IPv4；UDP connect 不发送数据报。"""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((robot_ip, 8080))
        return probe.getsockname()[0]


class RealtimeFeedback:
    def __init__(self, sdk, robot_ip, *, host_ip=None, port=8089, max_age=.02):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError('feedback_port 必须为 1–65535 的整数')
        if isinstance(max_age, bool) or not np.isfinite(max_age) or max_age <= 0:
            raise ValueError('feedback_max_age 必须为有限正数，单位 s')
        if host_ip is not None:
            address = ipaddress.IPv4Address(host_ip)
            if address.is_unspecified or address.is_multicast or address.is_loopback:
                raise ValueError('feedback_ip 必须为连接机械臂的本机网卡 IPv4')
        self._sdk, self._robot_ip = sdk, robot_ip
        self._host_ip, self._port, self._max_age = host_ip, port, float(max_age)
        self._lock = threading.Lock()
        self._first_frame = threading.Event()
        self._active = False
        self._latest = self._error = self._saved = None
        self._restore_needed = False
        self._types = None

    def _config(self, values):
        values = deepcopy(values)
        values['custom_config'] = self._types.rm_udp_custom_config_t(**values['custom_config'])
        return self._types.rm_realtime_push_config_t(**values)

    def start(self, *, timeout):
        global _callback, _owner
        self._types = load_sdk()
        host_ip = self._host_ip or local_address(self._robot_ip)
        code, previous = self._sdk.rm_get_realtime_push()
        _check_code('rm_get_realtime_push', code)
        # 在占用回调或修改控制器之前，验证原配置可重建、可恢复。
        self._config(previous)
        if previous['custom_config']['arm_current_status'] not in (0, 1):
            raise RobotArmError('UDP', '原机械臂状态上报开关未知，无法保证恢复 UDP 配置')
        self._saved = deepcopy(previous)
        with _owner_lock:
            if _owner is not None:
                raise RobotArmError('UDP', '同一进程只允许一个实时反馈会话')
            if _callback is None:
                _callback = self._types.rm_realtime_arm_state_callback_ptr(_dispatch)
            _owner = self
        try:
            with self._lock:
                self._active = True
            self._sdk.rm_realtime_arm_state_call_back(_callback)
            current = deepcopy(previous)
            current.update(cycle=1, enable=True, port=self._port, ip=host_ip)
            current['custom_config']['arm_current_status'] = 1
            self._restore_needed = True  # 回执失败也可能已在控制器应用。
            _check_code('rm_set_realtime_push', self._sdk.rm_set_realtime_push(self._config(current)))
            if not self._first_frame.wait(timeout):
                raise RobotArmError('UDP', f'等待 UDP 首帧超时：本机 {host_ip}:{self._port}；'
                                    '请检查网卡 IP 和 UDP 入站通信')
            self.snapshot()
            logger.info('机械臂 UDP 反馈已就绪：%s:%d，周期 5 ms，新鲜度上限 %.1f ms',
                        host_ip, self._port, self._max_age * 1000)
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception('UDP 启动失败后恢复原配置失败，保留状态供清理重试')
            raise

    def _receive(self, state):
        try:
            source = state.arm_ip.decode('utf-8')
            if source != self._robot_ip:
                return
            if state.errCode != 0:
                raise ValueError(f'UDP 数据解析错误：{state.errCode}')
            joints = state.joint_status
            q = np.deg2rad(finite_vector(joints.joint_position[:6], 6, 'UDP joint'))
            if not all(joints.joint_en_flag[:6]):
                raise ValueError('UDP 反馈显示关节掉使能')
            if any(joints.joint_err_code[:6]):
                raise ValueError(f'UDP 关节故障：{list(joints.joint_err_code[:6])}')
            count = int(state.err.err_len)
            if not 0 <= count <= len(state.err.err) or any(state.err.err[:count]):
                raise ValueError('UDP 控制器报告故障或错误码结构无效')
            status = state.arm_current_status
            if status == self._types.rm_udp_arm_current_status_e.RM_STOP_E:
                raise ValueError(f'控制器报告急停状态（{status}），请在现场检查示教器的停止状态')
            if status not in (0, 5):  # 空闲或关节透传。
                raise ValueError(f'UDP 机械臂状态不允许关节透传：{status}')
            point, angles = state.waypoint.position, state.waypoint.euler
            pose = finite_vector([point.x, point.y, point.z, angles.rx, angles.ry, angles.rz],
                                 6, 'UDP TCP pose')
            latest = (q, pose, time.monotonic())
            with self._lock:
                if self._active:
                    self._latest = latest
                    self._first_frame.set()
        except Exception as exc:
            # 不让 Python 异常越过 C 回调；错误闭锁，后续好帧不能自动恢复运动。
            with self._lock:
                if self._active:
                    self._error = exc
                    self._first_frame.set()

    def snapshot(self):
        with self._lock:
            if self._error is not None:
                raise RobotArmError('UDP', f'实时反馈故障：{self._error}') from self._error
            if not self._active or self._latest is None:
                raise RobotArmError('UDP', '实时反馈未就绪或已关闭')
            q, pose, stamp = self._latest
            age = time.monotonic() - stamp
            if age < 0 or age > self._max_age:
                raise RobotArmError('UDP', f'反馈过期：{age * 1000:.3f} ms，'
                                    f'上限 {self._max_age * 1000:.3f} ms')
            return q.copy(), pose, stamp

    def close(self):
        global _owner
        with self._lock:
            self._active = False
        if self._restore_needed:
            _check_code('restore_realtime_push',
                        self._sdk.rm_set_realtime_push(self._config(self._saved)))
            self._restore_needed = False
        with _owner_lock:
            if _owner is self:
                _owner = None
