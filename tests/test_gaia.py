"""Gaia 适配契约；替身只替代真实 SDK/设备通信。"""
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Device:
    def __init__(self):
        self.connected = False
        self.hand_type = SimpleNamespace(value='GaiaHand20')
        self.hand_side = SimpleNamespace(value='right')
        self.frames = []
        self.commands = []
        self.enabled = set()
        self.positions = [0.] * 16
        self.status_missing = False
        self.move_result = True
        self.zero_result = True
        self._hand_instance = SimpleNamespace(_send_raw=self.frames.append,
                                              _execute_command=self.execute,
                                              get_queue_status=lambda: {'command_queue_size': 0})

    def execute(self, command):
        self._hand_instance._send_raw(b'\x55\xab' + bytes(18))
        self._hand_instance._send_raw(b'\x55\xac' + bytes(18))

    def connect(self):
        self.connected = True
        return True

    def close(self):
        self.connected = False

    def is_connected(self):
        return self.connected

    def enable_motor(self, motor_id, enable=True):
        self.commands.append(('enable', motor_id, enable))
        if enable:
            self.enabled.add(motor_id)
        else:
            self.enabled.discard(motor_id)
        return True

    def enable_all_motors_broadcast(self, enabled):
        self.commands.append(('broadcast_enable', enabled))
        self.enabled = set(range(1, 17)) if enabled else set()
        return True

    def get_motor_status(self, motor_id, *, sync, timeout):
        if self.status_missing:
            return {}
        return {'online': True, 'fsm_state': 7 if motor_id in self.enabled else 2,
                'error_code': 0}

    def get_joint_positions(self, *, sync, timeout):
        return self.positions

    def get_joint_limits(self):
        return {finger: {f'JOINT{i}': (-.5, 1.) for i in range(1, 5)}
                for finger in ('thumb', 'index', 'middle', 'ring', 'little')}

    def config_pos_lpf_lv(self, *, device_id, level):
        self.commands.append(('filter', device_id, level))
        return 'command-1'

    def move_joints_pos(self, q, *, speed, use_broadcast):
        self.commands.append(('move', q, speed, use_broadcast))
        if self.move_result:
            self._hand_instance._execute_command(('move', q))
        return self.move_result

    def hand_zero(self):
        self.commands.append(('software_zero',))
        return self.zero_result


class GaiaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = importlib.import_module('modules.hand')

    def setUp(self):
        self.device = Device()
        self.factory = patch('vendor.gaia.create_hand', return_value=self.device).start()
        self.addCleanup(patch.stopall)
        self.hand = self.api.GaiaHand('/dev/test', state_timeout=.01)

    def test_constructor_and_connect_do_not_move_enable_or_home(self):
        self.factory.assert_not_called()
        self.hand.connect()
        self.assertTrue(self.hand.is_connected())
        self.assertEqual(self.device.frames, [])
        self.assertEqual(self.device.commands, [])
        self.hand.disconnect()
        self.assertFalse(self.hand.is_connected())

    def test_mechanical_zero_preserves_exact_frame_and_has_no_other_actions(self):
        self.hand.connect()
        self.assertIsNone(self.hand.mechanical_zero())
        self.assertEqual(self.device.frames, [bytes.fromhex(
            '55 AA 00 14 FE 00 00 00 00 00 00 00 00 00 03 00 2D EF 00 00')])
        self.assertEqual(self.device.commands, [])

    def test_both_zero_operations_reject_disconnected_hand(self):
        for method in (self.hand.mechanical_zero, self.hand.software_zero):
            with self.subTest(method=method.__name__), self.assertRaises(self.api.HandError):
                method()
        self.assertEqual(self.device.frames, [])
        self.assertEqual(self.device.commands, [])

    def test_mechanical_zero_rejects_wrong_type_and_missing_private_interface(self):
        self.hand.connect()
        self.device.hand_type.value = 'GaiaHand'
        with self.assertRaises(ValueError):
            self.hand.mechanical_zero()
        self.device.hand_type.value = 'GaiaHand20'
        self.device._hand_instance = object()
        with self.assertRaises(NotImplementedError):
            self.hand.mechanical_zero()
        self.assertEqual(self.device.frames, [])

    def test_software_zero_uses_sdk_and_reports_failure_without_mechanical_frame(self):
        self.hand.connect()
        self.assertIsNone(self.hand.software_zero())
        self.assertEqual(self.device.commands, [('software_zero',)])
        self.assertEqual(self.device.frames, [])
        self.device.zero_result = False
        with self.assertRaises(self.api.HandError):
            self.hand.software_zero()

    def test_enable_verifies_feedback_and_disable_invalidates_motion_readiness(self):
        self.hand.connect()
        self.hand.enable()
        self.assertTrue(self.hand.is_enabled())
        self.hand.move_joints([.1] * 16, speed=1.)
        self.assertEqual(self.device.commands[-1], ('move', [.1] * 16, 1., True))
        self.hand.disable()
        self.assertFalse(self.hand.is_enabled())
        with self.assertRaises(self.api.HandError):
            self.hand.move_joints([.1] * 16)

    def test_broadcast_enable_requires_fresh_feedback_before_position_commands(self):
        self.hand.connect()
        self.hand.enable_broadcast()
        self.assertEqual(self.device.commands, [('broadcast_enable', True)])
        with self.assertRaises(self.api.HandError):
            self.hand.move_joints([.1] * 16)
        self.assertTrue(self.hand.is_enabled())
        self.hand.move_joints([.1] * 16)

    def test_empty_status_is_not_enabled_and_missing_position_is_not_zero(self):
        self.hand.connect()
        self.device.status_missing = True
        with self.assertRaises(self.api.HandError):
            self.hand.enable()
        self.device.positions = None
        with self.assertRaisesRegex(self.api.HandError, 'SDK 返回 None'):
            self.hand.get_joint_positions()
        self.device.positions = [.2] * 15 + [None]
        with self.assertRaisesRegex(self.api.HandError, 'right_thumb_joint_1'):
            self.hand.get_joint_positions()
        self.device.status_missing = False
        self.device.positions = [.2] * 16
        self.assertEqual(self.hand.get_joint_positions(), (.2,) * 16)

    def test_sdk_motor_order_is_reordered_to_match_joint_names(self):
        self.hand.connect()
        self.device.positions = (.01, .02, .03, .04, .05, .06, .07, .08,
                                 .09, .10, .11, .12, .13, .14, .15, -.16)
        actual = self.hand.get_joint_positions()
        self.assertEqual(actual, (-.16, .01, .02, .03, .04, .05, .06, .07,
                                  .08, .09, .10, .11, .12, .13, .14, .15))

    def test_target_shape_finiteness_limits_speed_and_filter_validation(self):
        self.hand.connect()
        self.hand.enable()
        for q in ([0.] * 15, [float('nan')] * 16, [1.1] * 16, [[0.] * 16]):
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.hand.move_joints(q)
        for speed in (0, -1, float('nan'), .5, 1.1, True):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                self.hand.move_joints([0.] * 16, speed=speed)
        self.assertFalse(any(c[0] == 'move' for c in self.device.commands))
        self.hand.set_position_filter(3)
        self.assertEqual(self.device.commands[-1], ('filter', 255, 3))
        for level in (-1, 6, 1.5, True):
            with self.assertRaises(ValueError):
                self.hand.set_position_filter(level)

    def test_readback_limits_are_ordered_and_bad_limits_reject_commands(self):
        self.hand.connect()
        self.assertEqual(self.hand.get_joint_limits(), ((-.5, 1.),) * 16)
        self.hand.enable()
        self.device.get_joint_limits = lambda: {}
        with self.assertRaises(self.api.HandError):
            self.hand.move_joints([0.] * 16)

    def test_failed_connect_closes_device_and_allows_retry(self):
        self.device.connect = lambda: False
        with self.assertRaises(self.api.HandError):
            self.hand.connect()
        self.assertFalse(self.hand.is_connected())

    def test_connect_cleanup_failure_does_not_hide_primary_error(self):
        self.device.connect = lambda: False
        def close():
            raise OSError('close failure')
        self.device.close = close
        with self.assertRaisesRegex(self.api.HandError, '连接失败') as caught:
            self.hand.connect()
        self.assertIn('close failure', ' '.join(caught.exception.__notes__))

    def test_failed_motion_is_not_silently_accepted(self):
        self.hand.connect()
        self.hand.enable()
        self.device.move_result = False
        with self.assertRaises(self.api.HandError):
            self.hand.move_joints([0.] * 16)

    def test_background_transport_failure_is_reported_when_waiting(self):
        def fail(command):
            raise OSError('background write failed')
        self.device._hand_instance._execute_command = fail
        self.hand.connect()
        self.hand.enable()
        # 模拟 SDK 工作线程吞掉异常；适配器等待时仍应报告失败。
        def submit(q, **options):
            try:
                self.device._hand_instance._execute_command(q)
            except OSError:
                pass
            return True
        self.device.move_joints_pos = submit
        self.hand.move_joints([0.] * 16)
        with self.assertRaisesRegex(self.api.HandError, 'background write failed'):
            self.hand.wait_commands()

    def test_queue_empty_without_two_position_frames_does_not_mean_sent(self):
        self.hand.connect()
        self.hand.enable()
        self.device.move_joints_pos = lambda *a, **kw: True
        self.hand.move_joints([0.] * 16)
        with self.assertRaises(self.api.HandError):
            self.hand.wait_commands(timeout=.01)

    def test_unicast_position_commands_require_all_sixteen_frames(self):
        self.hand.connect()
        self.hand.enable()

        def submit(_q, *, speed, use_broadcast):
            self.assertFalse(use_broadcast)
            for motor_id in range(1, 16):
                frame = bytearray(20)
                frame[:2] = b'\x55\xaa'
                frame[4] = motor_id
                frame[14] = 3
                self.device._hand_instance._send_raw(frame)
            return True

        self.device.move_joints_pos = submit
        self.hand.move_joints([.1] * 16, use_broadcast=False)
        with self.assertRaisesRegex(self.api.HandError, '发送完成超时'):
            self.hand.wait_commands(timeout=.01)

    def test_single_motor_enable_and_motor_id_validation(self):
        self.hand.connect()
        self.hand.enable_motor(2, True)
        self.assertEqual(self.hand.get_motor_status(2)['fsm_state'], 7)
        for motor in (0, 17, 1.5, True):
            with self.assertRaises(ValueError):
                self.hand.enable_motor(motor, True)

    def test_observed_disabled_motor_invalidates_cached_motion_readiness(self):
        self.hand.connect()
        self.hand.enable()
        self.device.enabled.remove(1)
        self.assertEqual(self.hand.get_motor_status(1)['fsm_state'], 2)
        with self.assertRaises(self.api.HandError):
            self.hand.move_joints([.1] * 16)
        self.assertFalse(any(c[0] == 'move' for c in self.device.commands))

    def test_real_native_send_failure_is_captured_without_connecting(self):
        code = '''
import sys, socket, serial
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0, %r)
with patch.object(socket, 'socket', side_effect=AssertionError('network')), patch.object(serial, 'Serial', side_effect=AssertionError('serial')):
    from vendor.gaia import load_sdk
    from modules.hand._transport import CommandMonitor
    hand = load_sdk().create_hand('gaiahand20', 'right', port='/dev/DO_NOT_CONNECT', use_slcan=True, has_main_board=True)
    driver = hand._hand_instance
    slcan = driver.can_controller._impl.slcan
    slcan._dll = SimpleNamespace(slcan_send_frame=lambda *a: -1, slcan_last_error=lambda: b'simulated native send failure', slcan_destroy=lambda *a: None)
    driver.connected = True
    driver.can_controller._impl.is_connected = True
    driver.is_connected = lambda: True
    hand.is_connected = lambda: True
    monitor = CommandMonitor(hand)
    monitor.expect_positions(2)
    hand.move_joints_pos([0.] * 16, speed=1., use_broadcast=True)
    while not driver.command_queue.empty():
        driver._execute_command(driver.command_queue.get_nowait())
    try:
        monitor.wait(.02)
    except RuntimeError as exc:
        assert 'simulated native send failure' in str(exc), str(exc)
    else:
        raise AssertionError('native failure was not reported')
    monitor.detach()
''' % str(ROOT)
        r = subprocess.run([sys.executable, '-B', '-c', code], cwd='/tmp',
                           text=True, capture_output=True, timeout=20)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_real_vendor_load_is_local_without_serial_or_network(self):
        code = '''
import json, socket, serial, sys
from unittest.mock import patch
sys.path.insert(0, %r)
with patch.object(socket, 'socket', side_effect=AssertionError('network')), patch.object(serial, 'Serial', side_effect=AssertionError('serial')):
    from vendor.gaia import load_sdk
    sdk = load_sdk()
    print(json.dumps(dict(origin=sdk.__file__, version=sdk.__version__)))
''' % str(ROOT)
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd='/tmp',
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        info = json.loads(result.stdout)
        self.assertIn(str(ROOT / 'vendor/gaia/sdk'), info['origin'])
        self.assertEqual(info['version'], '1.1.1')


if __name__ == '__main__':
    unittest.main()
