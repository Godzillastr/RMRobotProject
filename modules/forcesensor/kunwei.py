"""坤维 KWR57 系列 RS485 请求/响应驱动。"""
import logging
import os
import struct
import time

import numpy as np
import serial

from .interface import ForceSensor, ForceSensorError

logger = logging.getLogger(__name__)

_HEADER = b'\x49\xaa'
_TAIL = b'\r\n'
_READ_COMMAND = _HEADER + _TAIL
_PAYLOAD = struct.Struct('<6f')
_FRAME_SIZE = len(_HEADER) + _PAYLOAD.size + len(_TAIL)
_STANDARD_GRAVITY = 9.80665
_POLL_INTERVAL = 0.001


class _ResponseTimeout(TimeoutError):
    """命令写完后未在截止时间内收到有效响应。"""


class KunweiForceSensor(ForceSensor):
    """KWR57 RS485 力传感器，构造只校验和保存连接参数。"""

    def __init__(self, serial_port, *, baudrate=460800, timeout=1.0,
                 frequency=ForceSensor.DEFAULT_FREQUENCY):
        if not isinstance(serial_port, str) or not serial_port.strip():
            raise ValueError('serial_port 必须为非空字符串')
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError('baudrate 必须为正整数')
        super().__init__(timeout=timeout, frequency=frequency)
        self.serial_port = serial_port
        self.baudrate = baudrate
        self._serial = None

    def _connect(self):
        self._disconnect()  # 上次关闭失败时先释放旧连接。
        self._serial = serial.Serial(
            self.serial_port, baudrate=self.baudrate, bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
            timeout=0, write_timeout=0,
            xonxoff=False, rtscts=False, dsrdtr=False,
        )

    def _initialize(self):
        try:
            self._read()
        except _ResponseTimeout:
            # 手册 4.4 节，上电后首命令只启动传感器内部刷新。
            logger.debug('KWR57 首次请求未收到完整响应，重试一次')
            self._read()

    @staticmethod
    def _remaining(deadline, error_type=TimeoutError):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise error_type('KWR57 请求超时')
        return remaining

    def _read(self):
        deadline = time.monotonic() + self.timeout
        port = self._serial
        port.reset_input_buffer()
        self._write_command(port, deadline)
        return self._receive_frame(port, deadline)

    def _write_command(self, port, deadline):
        written = 0
        while written < len(_READ_COMMAND):
            self._remaining(deadline)
            count = self._write_once(port, _READ_COMMAND[written:])
            remaining = self._remaining(deadline)
            if count:
                written += count
            else:
                time.sleep(min(_POLL_INTERVAL, remaining))

    @staticmethod
    def _write_once(port, data):
        if os.name != 'posix':
            return port.write(data)
        # pyserial 3.5 用 O_NONBLOCK 打开 POSIX 串口，但 write 遇到 EAGAIN 会在内部反复重试。
        try:
            return os.write(port.fileno(), data)
        except BlockingIOError:
            return 0

    def _receive_frame(self, port, deadline):
        frame = bytearray()
        while True:
            start = frame.find(_HEADER)
            if start < 0:
                # 保留末尾可能跨读取边界的帧头首字节。
                frame[:] = frame[-1:] if frame.endswith(_HEADER[:1]) else b''
            else:
                del frame[:start]
                if len(frame) == _FRAME_SIZE:
                    if frame.endswith(_TAIL):
                        values = np.array(_PAYLOAD.unpack_from(frame, len(_HEADER)))
                        if not np.isfinite(values).all():
                            raise ValueError('KWR57 数据帧包含非有限值')
                        values *= _STANDARD_GRAVITY
                        self._remaining(deadline, _ResponseTimeout)
                        return values
                    # 错误帧尾之后继续搜索，候选帧头可能在当前缓冲区中。
                    del frame[0]
                    continue

            self._remaining(deadline, _ResponseTimeout)
            chunk = port.read(_FRAME_SIZE - len(frame))
            remaining = self._remaining(deadline, _ResponseTimeout)
            if chunk:
                frame.extend(chunk)
            else:
                time.sleep(min(_POLL_INTERVAL, remaining))

    def _hardware_zero(self):
        raise ForceSensorError('KWR57 手册未定义硬件清零命令，请显式使用 zero(sample_count=N) 进行软件去偏')

    def zero(self, sample_count=0):
        """用正整数指定软件去偏样本数，默认调用会报告硬件清零不可用。"""
        if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 0:
            raise ValueError('sample_count 必须为非负整数')
        if sample_count == 0:
            self._hardware_zero()
        self._require_idle()
        self._require_initialized()
        try:
            total = np.zeros(6)
            for _ in range(sample_count):
                total += self._read()
            self._offset = total / sample_count
        except BaseException as exc:
            self._fail(exc)
            if not isinstance(exc, Exception):
                raise
            raise ForceSensorError('KWR57 软件去偏失败，需重新初始化') from exc
        logger.info('KWR57 软件去偏完成，采样数=%d', sample_count)

    def _disconnect(self):
        if self._serial is not None:
            self._serial.close()
            self._serial = None
