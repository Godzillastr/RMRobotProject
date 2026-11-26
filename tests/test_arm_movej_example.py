"""在 SDK 通信边界验证 MoveJ 示例，不连接或移动真实机器人。"""
import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_realman import FakeSDK

SCRIPT = Path(__file__).resolve().parents[1] / 'examples/arm_movej_test.py'
TARGET = [0.011658799103716498, -0.014852752125886447, 0.9682912173118308,
          -0.022828906066808857, 0.6174625540084141, 0.017767451901815574]


class MoveJExampleTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), '缺少 MoveJ 测试程序')
        self.api = runpy.run_path(str(SCRIPT), run_name='movej_example_test')
        self.sdk = FakeSDK()

    def run_test(self, **options):
        with patch.dict(self.api['run_test'].__globals__, create_robot=lambda: self.sdk):
            return self.api['run_test']('192.0.2.9', 8080, 'RM65-B', TARGET, **options)

    def test_offline_main_previews_given_target_without_sdk_initialization(self):
        # 用户会在 main 中切换硬件开关；只在内存中将其设为 False，不改用户文件。
        tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
        for node in main.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'hardware' for t in node.targets):
                node.value = ast.Constant(value=False)
        with patch('vendor.realman.create_robot', side_effect=AssertionError('禁止 SDK 初始化')):
            api = {'__name__': 'movej_preview', '__file__': str(SCRIPT), '__package__': 'examples'}
            exec(compile(ast.fix_missing_locations(tree), str(SCRIPT), 'exec'), api)
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(api['main'](), 0)
        preview = json.loads(output.getvalue())
        self.assertFalse(preview['hardware_connected'])
        np.testing.assert_array_equal(preview['target_joint_rad'], TARGET)
        np.testing.assert_allclose(preview['target_joint_deg'], [.668, -.851, 55.479, -1.308, 35.378, 1.018], atol=1e-5)

    def test_blocking_movej_converts_radians_and_verifies_arrival(self):
        original = self.sdk.rm_movej

        def arrive(joint, *args):
            code = original(joint, *args)
            self.sdk.joint = list(joint)
            return code

        with patch.object(self.sdk, 'rm_movej', side_effect=arrive):
            result = self.run_test(hardware=True)
        moves = [call for call in self.sdk.calls if call[0] == 'movej']
        self.assertEqual(len(moves), 1)
        np.testing.assert_allclose(moves[0][1], [.668, -.851, 55.479, -1.308, 35.378, 1.018], atol=1e-5)
        self.assertEqual(moves[0][2:], (20, 0, 0, 1))
        self.assertTrue(result['arrived'])
        np.testing.assert_allclose(result['actual_joint_rad'], TARGET, atol=1e-12)
        self.assertTrue(self.sdk.deleted)
        self.assertEqual(self.sdk.enabled, [1] * 6)

    def test_blocking_success_without_actual_arrival_is_rejected_and_stopped(self):
        with self.assertRaisesRegex(Exception, '到位|偏差'):
            self.run_test(hardware=True)
        self.assertIn(('stop',), self.sdk.calls)
        self.assertTrue(self.sdk.deleted)

    def test_active_trajectory_is_rejected_before_movej(self):
        self.sdk.trajectory_type = 1
        with self.assertRaisesRegex(Exception, '运动|轨迹'):
            self.run_test(hardware=True)
        self.assertFalse(any(call[0] == 'movej' for call in self.sdk.calls))
        self.assertTrue(self.sdk.deleted)

    def test_bad_handle_is_not_used_for_motion(self):
        self.sdk.rm_create_robot_arm = lambda *args: SimpleNamespace(id=-1)
        with self.assertRaises(Exception):
            self.run_test(hardware=True)
        self.assertFalse(any(call[0] == 'movej' for call in self.sdk.calls))
        self.assertFalse(self.sdk.deleted)

    def test_invalid_speed_fails_before_connecting(self):
        with self.assertRaises(ValueError):
            self.run_test(hardware=True, move_velocity=0)
        self.assertEqual(self.sdk.calls, [])

    def test_interrupted_connection_creation_releases_created_handle(self):
        create = self.sdk.rm_create_robot_arm

        def interrupted(*args):
            create(*args)
            raise KeyboardInterrupt

        with patch.object(self.sdk, 'rm_create_robot_arm', side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.run_test(hardware=True)
        self.assertTrue(self.sdk.deleted)
        self.assertFalse(any(call[0] == 'movej' for call in self.sdk.calls))

    def test_failed_movej_is_stopped_and_connection_released(self):
        self.sdk.codes['move'] = -1
        with self.assertRaisesRegex(RuntimeError, 'rm_movej'):
            self.run_test(hardware=True)
        self.assertIn(('stop',), self.sdk.calls)
        self.assertTrue(self.sdk.deleted)

    def test_interrupted_movej_is_stopped_and_connection_released(self):
        with patch.object(self.sdk, 'rm_movej', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_test(hardware=True)
        self.assertIn(('stop',), self.sdk.calls)
        self.assertTrue(self.sdk.deleted)

    def test_failed_stop_does_not_claim_connection_released(self):
        self.sdk.codes.update(move=-1, stop=-1)
        with redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError) as caught:
            self.run_test(hardware=True)
        self.assertFalse(self.sdk.deleted)
        self.assertTrue(any('清理失败' in note for note in caught.exception.__notes__))

    def test_enable_timeout_prevents_movej_and_releases_connection(self):
        self.sdk.ignore_enable = True
        with self.assertRaisesRegex(RuntimeError, '使能确认超时'):
            self.run_test(hardware=True, state_timeout=.06)
        self.assertFalse(any(call[0] == 'movej' for call in self.sdk.calls))
        self.assertTrue(self.sdk.deleted)

    def test_main_reports_cleanup_failure_attached_to_interrupt(self):
        interrupt = KeyboardInterrupt()
        interrupt.add_note('MoveJ 清理失败：delete failed')

        def fail(*args, **kwargs):
            raise interrupt

        with patch.dict(self.api['main'].__globals__, run_test=fail), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(self.api['main'](), 1)
        self.assertIn('delete failed', errors.getvalue())


if __name__ == '__main__':
    unittest.main()
