"""HandSDK 1.1.1 后台发送观测；仅确认主机发送，不推断设备到位。"""
import threading
import time


class CommandMonitor:
    def __init__(self, hand):
        self.driver = getattr(hand, '_hand_instance', None)
        for name in ('_execute_command', '_send_raw', 'get_queue_status'):
            if not callable(getattr(self.driver, name, None)):
                raise NotImplementedError('当前 SDK 缺少 HandSDK 1.1.1 单手发送接口')
        self._execute = self.driver._execute_command
        self._send = self.driver._send_raw
        self._lock = threading.Lock()
        self._active = 0
        self._positions = 0
        self._errors = []
        self.expected_positions = 0
        self.driver._execute_command = self._execute_command
        self.driver._send_raw = self._send_raw

    def _execute_command(self, command):
        with self._lock:
            self._active += 1
        try:
            return self._execute(command)
        except Exception as exc:
            with self._lock:
                self._errors.append(str(exc))
            raise
        finally:
            with self._lock:
                self._active -= 1

    def _send_raw(self, frame):
        try:
            result = self._send(frame)
            if result is False:
                raise RuntimeError('SDK 底层发送接口返回失败')
        except Exception as exc:
            with self._lock:
                self._errors.append(str(exc))
            raise
        frame = bytes(frame)
        position = (frame[:2] in (b'\x55\xab', b'\x55\xac') or
                    (len(frame) == 20 and frame[:2] == b'\x55\xaa'
                     and 1 <= int.from_bytes(frame[4:8], 'little') <= 16 and frame[14] == 3))
        if position:
            with self._lock:
                self._positions += 1
        return result

    def expect_broadcast(self):
        with self._lock:
            # GaiaHand20 的 16 关节广播由 AB/AC 两帧组成。
            self.expected_positions = max(self.expected_positions, self._positions) + 2

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                errors = list(self._errors)
                active = self._active
                positions = self._positions
            if errors:
                raise RuntimeError('SDK 后台发送失败：' + '; '.join(errors))
            queue = self.driver.get_queue_status()
            if (queue.get('command_queue_size') == 0 and active == 0
                    and positions >= self.expected_positions):
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('等待 SDK 主机发送完成超时')
            time.sleep(.002)

    def detach(self):
        """仅在 SDK 关闭并停止工作线程后恢复原方法。"""
        self.driver._execute_command = self._execute
        self.driver._send_raw = self._send
