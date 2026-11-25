"""用手册样例和可控串口验证 KWR57 驱动，全程不打开设备。"""
from collections import deque
import errno
import os
import struct
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import serial

from modules import forcesensor


COMMAND = bytes.fromhex('49 AA 0D 0A')
MANUAL_FRAME = bytes.fromhex(
    '49 AA B0 75 1C C1 9B 3F ED C0 AE 5C F0 40 D4 B5 2D BE 5F 55 99 3E 7C 1A B0 BB 0D 0A'
)
MANUAL_SI = np.array([-9.7787, -7.4140, 7.5113, -.16964, .29948, -.00537]) * 9.80665


def response(value):
    return b'\x49\xaa' + struct.pack('<6f', value, value, value, value, value, value) + b'\r\n'


class SerialDouble:
    """只替换串口边界，每次写完一条命令后提供一组读响应。"""

    def __init__(self, responses):
        self.responses = deque(responses)
        self.writes = []
        self.write_calls = []
        self.write_counts = deque()
        self.outgoing = bytearray()
        self.timeout = self.write_timeout = 0
        self.fd = 87
        self.closed = False
        self.reading = False

    def reset_input_buffer(self):
        self.pending = deque()

    def fileno(self):
        return self.fd

    def write(self, data):
        self.write_calls.append(data)
        count = self.write_counts.popleft() if self.write_counts else len(data)
        self.outgoing.extend(data[:count])
        if len(self.outgoing) < len(COMMAND):
            return count
        self.writes.append(bytes(self.outgoing))
        self.outgoing.clear()
        if not self.responses:
            raise AssertionError('发送了多余的串口命令')
        reply = self.responses.popleft()
        self.pending = deque([reply] if isinstance(reply, (bytes, Exception)) or callable(reply)
                             else reply)
        return count

    def read(self, size):
        if self.closed:
            raise AssertionError('从已关闭的串口读取')
        self.reading = True
        try:
            if not self.pending:
                return b''
            part = self.pending.popleft()
            if isinstance(part, Exception):
                raise part
            if callable(part):
                return part(size, self.timeout)
            if len(part) > size:
                self.pending.appendleft(part[size:])
            return part[:size]
        finally:
            self.reading = False

    def close(self):
        if self.reading:
            raise AssertionError('读取结束前关闭了串口')
        self.closed = True


class TransactionClock:
    """推进串口调用消耗的时间，让截止时间测试无需实际等待。"""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.clock_checks = 0

    def monotonic(self):
        self.clock_checks += 1
        if self.clock_checks > 10000:
            raise AssertionError('事务反复轮询但未退出')
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


class KunweiTests(unittest.TestCase):
    def setUp(self):
        # 测试在新驱动缺失时明确失败，同时仍能被测试发现器加载。
        self.assertTrue(hasattr(forcesensor, 'KunweiForceSensor'), '缺少公开的 KunweiForceSensor 驱动')
        serial_patch = patch.object(serial, 'Serial')
        self.open_serial = serial_patch.start()
        self.addCleanup(serial_patch.stop)
        self.os_io = SimpleNamespace(name=os.name, write=self.write_fd)
        self.enterContext(patch.object(forcesensor.kunwei, 'os', self.os_io))

    def write_fd(self, fd, data):
        port = self.open_serial.return_value
        self.assertEqual(fd, port.fileno())
        return port.write(data)

    def sensor(self, responses, **kwargs):
        port = SerialDouble(responses)
        self.open_serial.return_value = port
        device = forcesensor.KunweiForceSensor('/dev/test-kwr57', **kwargs)
        self.addCleanup(device.disconnect)
        return device, port

    def test_manual_frame_and_serial_configuration(self):
        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME])
        self.assertIsInstance(device, forcesensor.ForceSensor)
        self.open_serial.assert_not_called()
        device.connect()
        self.assertEqual(port.writes, [])
        self.open_serial.assert_called_once_with(
            '/dev/test-kwr57', baudrate=460800, bytesize=8, parity='N', stopbits=1,
            timeout=0, write_timeout=0, xonxoff=False, rtscts=False, dsrdtr=False,
        )
        device.initialize()
        actual = device.read()
        self.assertEqual(actual.shape, (6,))
        self.assertEqual(actual.dtype, np.dtype(float))
        np.testing.assert_allclose(actual, MANUAL_SI, rtol=0.0, atol=0.0005)
        device.disconnect()
        self.assertTrue(port.closed)
        self.assertEqual(port.writes, [COMMAND, COMMAND])

    def test_reassembles_fragments_and_recovers_after_noise_and_bad_tail(self):
        corrupt = MANUAL_FRAME[:-2] + b'\x00\xff'
        device, port = self.sensor([
            MANUAL_FRAME,
            [b'\xff\x49', b'\x01', corrupt, b'\x00\x49', MANUAL_FRAME[1:8],
             MANUAL_FRAME[8:27], MANUAL_FRAME[27:]],
        ])
        device.initialize()
        np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)
        self.assertEqual(port.writes, [COMMAND, COMMAND])

    def test_initialization_retries_on_first_missing_reply(self):
        device, port = self.sensor([b'', MANUAL_FRAME, MANUAL_FRAME], timeout=.05)
        device.initialize()
        np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)
        self.assertEqual(port.writes, [COMMAND, COMMAND, COMMAND])

    def test_initialization_closes_serial_after_two_timeouts(self):
        device, port = self.sensor([b'', b''], timeout=.05)
        with self.assertRaises(forcesensor.ForceSensorError) as caught:
            device.initialize()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(port.writes, [COMMAND, COMMAND])
        self.assertTrue(port.closed)

    def test_nonfinite_initialization_reply_is_rejected_without_retry(self):
        device, port = self.sensor([response(float('inf'))])
        with self.assertRaises(forcesensor.ForceSensorError) as caught:
            device.initialize()
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertEqual(port.writes, [COMMAND])
        self.assertTrue(port.closed)

    def test_nan_read_invalidates_initialization(self):
        device, port = self.sensor([MANUAL_FRAME, response(float('nan'))])
        device.initialize()
        with self.assertRaises(forcesensor.ForceSensorError) as caught:
            device.read()
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        with self.assertRaisesRegex(forcesensor.ForceSensorError, 'initialize'):
            device.read()
        self.assertEqual(port.writes, [COMMAND, COMMAND])

    def test_missing_read_reply_does_not_retry(self):
        device, port = self.sensor([MANUAL_FRAME, b''], timeout=.05)
        device.initialize()
        with self.assertRaises(forcesensor.ForceSensorError) as caught:
            device.read()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(port.writes, [COMMAND, COMMAND])

    def test_timeout_budget_is_shared_by_write_and_incomplete_reads(self):
        clock = TransactionClock()
        reads = []

        def slow_fragment(size, timeout):
            reads.append(clock.now)
            clock.now += .125
            return b'\x49'

        device, port = self.sensor([MANUAL_FRAME, [slow_fragment] * 5], timeout=.5)
        device.initialize()
        write = port.write

        def slow_write(data):
            clock.now += .25
            return write(data)

        with patch.object(forcesensor.kunwei, 'time', clock), patch.object(port, 'write', slow_write):
            with self.assertRaises(forcesensor.ForceSensorError) as caught:
                device.read()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(reads, [.25, .375])
        self.assertAlmostEqual(clock.now, .5)

    def test_serial_timeout_settings_are_not_reconfigured_during_a_transaction(self):
        for attribute in ('timeout', 'write_timeout'):
            with self.subTest(attribute=attribute):
                clock = TransactionClock()
                device, port = self.sensor([MANUAL_FRAME, b''], timeout=.5)
                device.initialize()
                configured_timeout = 0
                writes = port.write

                def reconfigure(port, value):
                    nonlocal configured_timeout
                    clock.now += .4
                    configured_timeout = value

                def delayed_write(data):
                    if attribute == 'write_timeout':
                        clock.now += port.write_timeout
                    return writes(data)

                def delayed_read(size):
                    if attribute == 'timeout':
                        clock.now += port.timeout
                    return b''

                settings = property(lambda port: configured_timeout, reconfigure)
                with (patch.object(type(port), attribute, settings, create=True),
                      patch.object(port, 'read', delayed_read), patch.object(port, 'write', delayed_write),
                      patch.object(forcesensor.kunwei, 'time', clock)):
                    with self.assertRaises(forcesensor.ForceSensorError) as caught:
                        device.read()
                self.assertIsInstance(caught.exception.__cause__, TimeoutError)
                self.assertAlmostEqual(clock.now, .5)

    def test_short_and_zero_byte_writes_complete_one_command(self):
        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME], timeout=.05)
        device.initialize()
        port.write_counts.extend([1, 0, 2, 1])
        with patch.object(forcesensor.kunwei, 'time', clock):
            np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)
        self.assertEqual(port.write_calls, [COMMAND, COMMAND, COMMAND[1:], COMMAND[1:], COMMAND[3:]])
        self.assertEqual(port.writes, [COMMAND, COMMAND])
        self.assertEqual(len(clock.sleeps), 1)

    def test_stalled_short_write_stops_at_deadline_and_never_reads(self):
        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME], timeout=.005)
        port.write_counts.extend([1] + [0] * 100)
        with (patch.object(port, 'read', side_effect=AssertionError('命令未写完就读取')),
              patch.object(forcesensor.kunwei, 'time', clock)):
            with self.assertRaises(forcesensor.ForceSensorError) as caught:
                device.initialize()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(port.write_calls[0], COMMAND)
        self.assertTrue(all(data == COMMAND[1:] for data in port.write_calls[1:]))
        self.assertEqual(len(clock.sleeps), len(port.write_calls) - 1)
        self.assertAlmostEqual(clock.now, .005)
        self.assertTrue(port.closed)

    @unittest.skipUnless(os.name == 'posix', '仅 POSIX 使用非阻塞文件描述符写入')
    def test_posix_would_block_then_completes_command(self):
        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME], timeout=.05)
        device.initialize()
        attempts = []

        def write_after_would_block(fd, data):
            attempts.append((fd, data))
            if len(attempts) == 1:
                raise BlockingIOError(errno.EAGAIN, '缓冲区满')
            return self.write_fd(fd, data)

        with (patch.object(self.os_io, 'write', write_after_would_block),
              patch.object(forcesensor.kunwei, 'time', clock)):
            np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)
        self.assertEqual(port.write_calls, [COMMAND, COMMAND])
        self.assertEqual(attempts, [(port.fileno(), COMMAND)] * 2)
        self.assertEqual(len(clock.sleeps), 1)

    @unittest.skipUnless(os.name == 'posix', '仅 POSIX 的 pyserial 后端存在这一重试路径')
    def test_posix_repeated_eagain_stops_under_transaction_deadline(self):
        from serial import serialposix

        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME], timeout=.5)
        backend = SimpleNamespace(is_open=True, fd=port.fileno(), _write_timeout=0)
        attempts = []

        def busy_write(fd, data):
            self.assertEqual((fd, data), (port.fileno(), COMMAND))
            attempts.append(clock.now)
            clock.now += .05
            if len(attempts) <= 20:
                raise BlockingIOError(errno.EAGAIN, '缓冲区满')
            # 旧实现会在 pyserial 的内部循环中进行全部尝试。
            return len(data)

        def pyserial_write(data):
            return serialposix.Serial.write(backend, data)

        with (patch.object(self.os_io, 'write', busy_write),
              patch.object(serialposix, 'os', self.os_io),
              patch.object(port, 'write', pyserial_write),
              patch.object(port, 'read', side_effect=AssertionError('命令未写完就读取')),
              patch.object(forcesensor.kunwei, 'time', clock)):
            with self.assertRaises(forcesensor.ForceSensorError) as caught:
                device.initialize()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertLessEqual(clock.now, .55)
        self.assertGreater(len(attempts), 1)
        self.assertTrue(all(start < .5 for start in attempts))
        self.assertEqual(len(attempts), len(clock.sleeps) + 1)

    def test_empty_nonblocking_reads_retry_and_sleep_until_data_arrives(self):
        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME, [b'', MANUAL_FRAME[:7], b'', MANUAL_FRAME[7:]]], timeout=.05)
        device.initialize()
        with patch.object(forcesensor.kunwei, 'time', clock):
            np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)
        self.assertEqual(port.writes, [COMMAND, COMMAND])
        self.assertEqual(len(clock.sleeps), 2)

    def test_no_new_io_if_reset_input_buffer_returns_after_deadline(self):
        clock = TransactionClock()
        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME], timeout=.5)
        device.initialize()
        reset = port.reset_input_buffer

        def slow_reset():
            clock.now += .75
            reset()

        with (patch.object(port, 'reset_input_buffer', slow_reset), patch.object(forcesensor.kunwei, 'time', clock)):
            with self.assertRaises(forcesensor.ForceSensorError) as caught:
                device.read()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(port.writes, [COMMAND])
        self.assertEqual(clock.now, .75)

    def test_valid_frame_arriving_after_deadline_is_discarded(self):
        clock = TransactionClock()

        def late_frame(size, timeout):
            clock.now += .75
            return MANUAL_FRAME

        device, port = self.sensor([MANUAL_FRAME, late_frame], timeout=.5)
        device.initialize()
        with patch.object(forcesensor.kunwei, 'time', clock):
            with self.assertRaises(forcesensor.ForceSensorError) as caught:
                device.read()
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        self.assertEqual(port.writes, [COMMAND, COMMAND])

    def test_default_zero_rejects_unsupported_command_without_changing_state(self):
        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME])
        device.initialize()
        with self.assertRaisesRegex(forcesensor.ForceSensorError, '硬件清零'):
            device.zero()
        self.assertEqual(port.writes, [COMMAND])
        np.testing.assert_allclose(device.read(), MANUAL_SI, rtol=0.0, atol=0.0005)

    def test_positive_zero_count_averages_raw_samples_and_replaces_old_offset(self):
        device, port = self.sensor([response(v) for v in [0, 1, 3, 4, 5, 8]])
        device.initialize()
        device.zero(sample_count=2)
        np.testing.assert_allclose(device.read(), np.full(6, 19.61330))
        device.zero(sample_count=1)
        np.testing.assert_allclose(device.read(), np.full(6, 29.41995))
        self.assertEqual(port.writes, [COMMAND] * 6)

    def test_software_zero_failure_requires_reinitialization(self):
        device, port = self.sensor([MANUAL_FRAME, response(1), b''], timeout=.05)
        device.initialize()
        with self.assertRaises(forcesensor.ForceSensorError) as caught:
            device.zero(sample_count=2)
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        with self.assertRaisesRegex(forcesensor.ForceSensorError, 'initialize'):
            device.read()
        self.assertEqual(port.writes, [COMMAND] * 3)

    def test_cached_sample_uses_offset_and_reports_background_read_error(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def failing_read(size, timeout):
            entered.set()
            if not release.wait(1):
                return b''
            raise serial.SerialException('模拟串口断开')

        device, port = self.sensor([response(0), response(2), response(3), failing_read])
        device.initialize()
        device.zero(sample_count=1)
        device.start_sampling()
        try:
            self.assertTrue(entered.wait(.5))
            sample = device.read_async()
            np.testing.assert_allclose(sample, np.full(6, 9.80665))
            sample.fill(0)
            np.testing.assert_allclose(device.read_async(), np.full(6, 9.80665))
            with self.assertRaisesRegex(forcesensor.ForceSensorError, 'stop_sampling'):
                device.zero(sample_count=1)
        finally:
            release.set()

        deadline = time.monotonic() + .5
        while time.monotonic() < deadline:
            try:
                device.check_health()
            except forcesensor.ForceSensorError as error:
                self.assertIsInstance(error.__cause__.__cause__, serial.SerialException)
                break
            time.sleep(.001)
        else:
            self.fail('后台通信故障未传播')
        with self.assertRaises(forcesensor.ForceSensorError):
            device.read_async()
        device.stop_sampling()
        new_port = SerialDouble([response(1), response(3)])
        self.open_serial.return_value = new_port
        device.initialize()
        self.assertTrue(port.closed)
        np.testing.assert_allclose(device.read(), np.full(6, 29.41995))

    def test_disconnect_waits_for_background_transaction_before_serial_close(self):
        entered = threading.Event()
        release = threading.Event()

        def in_flight(size, timeout):
            entered.set()
            release.wait(.02)
            return b''

        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME, in_flight], timeout=.2)
        device.initialize()
        device.start_sampling()
        self.assertTrue(entered.wait(.5))
        device.disconnect()
        self.assertTrue(port.closed)
        with self.assertRaises(forcesensor.ForceSensorError):
            device.read_async()

    def test_disconnect_retains_port_if_background_os_call_stalls(self):
        entered = threading.Event()
        release = threading.Event()

        def stalled_read(size, timeout):
            entered.set()
            release.wait(2)
            return b''

        device, port = self.sensor([MANUAL_FRAME, MANUAL_FRAME, stalled_read], timeout=.02)
        self.addCleanup(release.set)
        device.initialize()
        device.start_sampling()
        self.assertTrue(entered.wait(.5))
        try:
            with self.assertRaisesRegex(forcesensor.ForceSensorError, '采集线程未退出'):
                device.disconnect()
            self.assertFalse(port.closed)
        finally:
            release.set()
        device.disconnect()
        self.assertTrue(port.closed)


if __name__ == '__main__':
    unittest.main()
