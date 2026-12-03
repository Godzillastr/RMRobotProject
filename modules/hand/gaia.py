"""GaiaHand20 单手适配器；关节 rad，方法由调用方串行调用。"""
import math
import numbers
import time

import numpy as np

from vendor import gaia as vendor_gaia
from ._transport import CommandMonitor

FINGERS = (('thumb', 4), ('index', 3), ('middle', 3), ('ring', 3), ('little', 3))


class HandError(RuntimeError):
    """SDK 提交失败、通信失败或设备反馈缺失。"""


class GaiaHand:
    """构造不加载 SDK；connect 不自动回零或使能。位置命令不承诺到位。"""

    def __init__(self, port, *, side='right', state_timeout=2.):
        if not isinstance(port, str) or not port.strip():
            raise ValueError('必须显式指定非空串口')
        if side not in ('right', 'left'):
            raise ValueError('仅支持 right/left 单手')
        if (isinstance(state_timeout, bool) or not isinstance(state_timeout, numbers.Real)
                or not math.isfinite(state_timeout) or state_timeout <= 0):
            raise ValueError('state_timeout 必须是有限正数')
        self.port, self.side = port, side
        self.state_timeout = float(state_timeout)
        self._device = None
        self._monitor = None
        self._enabled = set()

    @property
    def joint_names(self):
        return tuple(f'{self.side}_{finger}_joint_{i}'
                     for finger, count in FINGERS for i in range(1, count + 1))

    def connect(self):
        if self.is_connected():
            return
        if self._device is not None:
            self.disconnect()
        self._enabled.clear()
        device = vendor_gaia.create_hand(side=self.side, port=self.port)
        monitor = None
        try:
            monitor = CommandMonitor(device)
            if not device.connect() or not device.is_connected():
                raise HandError(f'Gaia 连接失败：{self.port}')
        except BaseException as primary:
            try:
                device.close()
            except BaseException as cleanup:
                self._device, self._monitor = device, monitor
                primary.add_note('连接失败后的清理失败：' + repr(cleanup))
            else:
                if monitor is not None:
                    monitor.detach()
            raise
        self._device = device
        self._monitor = monitor

    def disconnect(self):
        """关闭通信，不自动发起运动或下使能；调用方应先显式 disable。"""
        self._enabled.clear()
        if self._device is not None:
            self._device.close()
            if self._monitor is not None:
                self._monitor.detach()
            self._device = None
            self._monitor = None

    def is_connected(self):
        return self._device is not None and bool(self._device.is_connected())

    def _connected(self):
        if not self.is_connected():
            self._enabled.clear()
            raise HandError('机械手尚未连接')
        return self._device

    @staticmethod
    def _motor_id(motor_id):
        if (isinstance(motor_id, bool) or not isinstance(motor_id, numbers.Integral)
                or not 1 <= motor_id <= 16):
            raise ValueError('motor_id 必须为 1–16 的整数')
        return int(motor_id)

    @staticmethod
    def _submitted(result, operation):
        if result is False or result is None:
            raise HandError(f'{operation}提交失败')

    def get_motor_status(self, motor_id):
        motor_id = self._motor_id(motor_id)
        try:
            status = self._connected().get_motor_status(
                motor_id=motor_id, sync=True, timeout=self.state_timeout)
        except Exception:
            self._enabled.discard(motor_id)
            raise
        if (not isinstance(status, dict) or not status.get('online')
                or 'fsm_state' not in status or 'error_code' not in status):
            self._enabled.discard(motor_id)
            raise HandError(f'{motor_id} 号电机缺少有效反馈：{status!r}')
        if status['fsm_state'] != 7 or status['error_code'] != 0:
            self._enabled.discard(motor_id)
        return dict(status)

    def _wait_motor(self, motor_id, enabled):
        deadline = time.monotonic() + self.state_timeout
        while True:
            status = self.get_motor_status(motor_id)
            if status['error_code'] != 0:
                self._enabled.discard(motor_id)
                raise HandError(f'{motor_id} 号电机故障：{status!r}')
            if (status['fsm_state'] == 7) == enabled:
                if enabled:
                    self._enabled.add(motor_id)
                else:
                    self._enabled.discard(motor_id)
                return
            if time.monotonic() >= deadline:
                self._enabled.discard(motor_id)
                raise HandError(f'{motor_id} 号电机使能状态确认超时')
            time.sleep(.02)

    def enable_motor(self, motor_id, enabled=True):
        motor_id = self._motor_id(motor_id)
        if not isinstance(enabled, bool):
            raise ValueError('enabled 必须为 bool')
        self._enabled.discard(motor_id)
        self._submitted(self._connected().enable_motor(motor_id, enabled), '电机使能')
        self._wait_motor(motor_id, enabled)

    def enable(self):
        """逐轴使能并读取反馈；中途失败须由调用方显式 disable 清理。"""
        self._connected()
        self._enabled.clear()
        for motor_id in range(1, 17):
            self.enable_motor(motor_id, True)
            if motor_id < 16:
                time.sleep(.08)

    def enable_broadcast(self):
        """提交全手广播使能，运动前仍需读取实测状态。"""
        self._enabled.clear()
        self._submitted(self._connected().enable_all_motors_broadcast(True), '全手使能')

    def disable(self):
        self._enabled.clear()
        self._submitted(self._connected().enable_all_motors_broadcast(False), '全手下使能')
        for motor_id in range(1, 17):
            self._wait_motor(motor_id, False)

    def get_motor_statuses(self):
        """读取 16 轴实测状态，并从完整反馈刷新本会话的使能记录。"""
        self._enabled.clear()
        statuses = {motor_id: self.get_motor_status(motor_id) for motor_id in range(1, 17)}
        self._enabled = {motor_id for motor_id, status in statuses.items()
                         if status['fsm_state'] == 7 and status['error_code'] == 0}
        return statuses

    def is_enabled(self):
        """读取全部电机状态；反馈缺失抛异常，不能用本地缓存充当反馈。"""
        self.get_motor_statuses()
        return len(self._enabled) == 16

    def get_joint_positions(self):
        values = self._connected().get_joint_positions(sync=True, timeout=self.state_timeout)
        if values is None:
            raise HandError('读取关节位置失败：SDK 返回 None，缺少整手角度反馈。')
        try:
            q = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise HandError('读取关节位置失败：SDK 角度反馈无法转换为数值。') from exc
        if q.shape != (16,):
            raise HandError(f'读取关节位置失败：需要 16 轴角度，实际形状 {q.shape}。')
        # HandSDK 1.1.1 按电机 1–16 返回角度。关节与命令顺序以拇指 J1（电机 16）开头。
        q = np.roll(q, 1)
        missing = np.flatnonzero(~np.isfinite(q))
        if missing.size:
            joints = '、'.join(self.joint_names[i] for i in missing)
            raise HandError(f'读取关节位置失败：以下关节缺少有效角度 {joints}。')
        return tuple(float(x) for x in q)

    def get_joint_limits(self):
        """将 SDK 嵌套限位表转成 joint_names 顺序的 16 对 (min,max)，rad。"""
        table = self._connected().get_joint_limits()
        try:
            limits = np.asarray([table[finger][f'JOINT{i}']
                                 for finger, count in FINGERS for i in range(1, count + 1)],
                                dtype=float)
            if (limits.shape != (16, 2) or not np.isfinite(limits).all()
                    or np.any(limits[:, 0] > limits[:, 1])):
                raise ValueError('限位表无效')
        except (KeyError, TypeError, ValueError) as exc:
            raise HandError('SDK 未提供完整有效的关节限位') from exc
        return tuple((float(lo), float(hi)) for lo, hi in limits)

    def set_position_filter(self, level):
        if (isinstance(level, bool) or not isinstance(level, numbers.Integral)
                or not 0 <= level <= 5):
            raise ValueError('滤波等级必须是 0–5 的整数')
        self._submitted(self._connected().config_pos_lpf_lv(device_id=255, level=int(level)),
                        '位置滤波设置')

    def move_joints(self, q, speed=1., *, use_broadcast=True):
        """校验并提交 16 关节目标；成功返回不表示发送完成或到位。"""
        device = self._connected()
        if len(self._enabled) != 16:
            raise HandError('请先 enable 并确认全部电机就绪')
        if not isinstance(use_broadcast, bool):
            raise ValueError('use_broadcast 必须为 bool')
        if (isinstance(speed, bool) or not isinstance(speed, numbers.Real)
                or not math.isfinite(speed) or speed != 1):
            raise ValueError('回放位置命令仅接受 speed=1')
        try:
            q = np.asarray(q, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('q 必须为 16 个有限弧度值') from exc
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError('q 必须为 16 个有限弧度值')
        limits = np.asarray(self.get_joint_limits())
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise ValueError('关节目标超出 SDK 当前限位')
        # GaiaHand20 的位置命令使用两帧广播或 16 帧逐轴发送。
        self._monitor.expect_positions(2 if use_broadcast else len(q))
        self._submitted(device.move_joints_pos(q.tolist(), speed=float(speed), use_broadcast=use_broadcast),
                        '关节运动')

    def wait_commands(self, timeout=2.):
        """等待已提交位置帧的主机发送；失败/超时抛异常，不确认设备到位。"""
        self._connected()
        if (isinstance(timeout, bool) or not isinstance(timeout, numbers.Real)
                or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('timeout 必须是有限正数')
        try:
            self._monitor.wait(float(timeout))
        except (OSError, RuntimeError) as exc:
            self._enabled.clear()
            raise HandError(str(exc)) from exc

    def mechanical_zero(self):
        """一次发送厂家机械回零帧；不使能、不重试、不等待、不确认完成。"""
        hand = self._connected()
        if getattr(getattr(hand, 'hand_type', None), 'value', None) != 'GaiaHand20':
            raise ValueError('这条厂家指令仅在 GaiaHand20 上使用')
        send_raw = getattr(getattr(hand, '_hand_instance', None), '_send_raw', None)
        if not callable(send_raw):
            raise NotImplementedError('当前 SDK 或双手实例不支持此发送方式')
        self._enabled.clear()
        result = send_raw(bytes.fromhex(
            '55 AA 00 14 FE 00 00 00 00 00 00 00 00 00 03 00 2D EF 00 00'))
        if result is False:
            raise HandError('机械回零发送接口报告失败')

    def software_zero(self):
        """调用 SDK hand_zero；不自动使能或等待，不表示关节已到位。"""
        self._submitted(self._connected().hand_zero(), '软件回零')
