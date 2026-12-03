"""使用真实 SDK 数据结构和模拟通信，验证 UDP Servo 反馈及故障闭锁。"""
from copy import deepcopy
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_realman import FakeSDK
from vendor.realman import load_sdk


class RealtimeSDK(FakeSDK):
    def __init__(self):
        super().__init__()
        self.types = load_sdk()  # 只加载结构类型，不 rm_init、不连接。
        self.push = self.types.rm_realtime_push_config_t(100, False, 8089, -1,
            '192.0.2.200', self.types.rm_udp_custom_config_t(0, 0, 0, 0, 0, 0, 0, 0)).to_dict()
        self.callback = None
        self.emit_on_config = True
        self.udp_status = 0
        self.udp_error = 0
        self.joint_error = 0

    def rm_get_realtime_push(self):
        return 0, deepcopy(self.push)

    def rm_set_realtime_push(self, config):
        self.push = config.to_dict()
        self.calls.append(('push', deepcopy(self.push)))
        if self.emit_on_config and self.push['enable']:
            self.emit()
        return self.codes.get('push', 0)

    def rm_realtime_arm_state_call_back(self, callback):
        self.callback = callback

    def emit(self, *, ip='192.0.2.1'):
        state = self.types.rm_realtime_arm_joint_state_t()
        state.arm_ip = ip.encode()
        state.errCode = self.udp_error
        state.arm_current_status = self.udp_status
        for i in range(6):
            state.joint_status.joint_position[i] = self.joint[i]
            state.joint_status.joint_en_flag[i] = bool(self.enabled[i])
        state.joint_status.joint_err_code[0] = self.joint_error
        state.waypoint.position = self.types.rm_position_t(*self.pose[:3])
        state.waypoint.euler = self.types.rm_euler_t(*self.pose[3:])
        self.callback(state)


class RealtimeServoTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('modules.robot_arm.realman_realtime'),
                             '缺少 UDP 实时反馈实现')
        from modules.robot_arm.realman import RealManRobotArm
        from modules.robot_arm.interface import RobotArmError
        from modules.algorithm.geometry import SO3_to_euler
        from modules.algorithm.kinematics import RM65Kinematics
        self.error = RobotArmError
        self.sdk = RealtimeSDK()
        self.sdk.tool['pose'] = [0.] * 6
        self.q = np.array([.2, -.4, .5, .3, -.6, .7])
        self.sdk.joint = np.rad2deg(self.q).tolist()
        pose = RM65Kinematics('RM65-B').forward(self.q)
        self.sdk.pose = [*pose[:3, 3], *SO3_to_euler(pose[:3, :3])]
        self.original = deepcopy(self.sdk.push)
        self.loader = patch('modules.robot_arm.realman.create_robot', return_value=self.sdk)
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.now = 10.
        self.timer = patch('modules.robot_arm.realman_realtime.time',
                           SimpleNamespace(monotonic=lambda: self.now))
        self.timer.start()
        self.addCleanup(self.timer.stop)
        self.robot = RealManRobotArm('192.0.2.1', model='RM65-B', tool_name='tool', state_timeout=.1)
        self.robot.connect()
        self.robot.enable()
        self.addCleanup(self.robot.disconnect)

    def start(self):
        self.robot.start_servo(period=.01, realtime=True, feedback_ip='192.0.2.2',
            feedback_port=8089, feedback_max_age=.02, feedback_timeout=.01)

    def assert_no_send(self):
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))

    def test_udp_servo_does_not_wait_for_tcp_queries(self):
        self.start()
        with patch.object(self.sdk, 'rm_get_current_arm_state', side_effect=AssertionError('TCP state')), \
             patch.object(self.sdk, 'rm_get_joint_en_state', side_effect=AssertionError('TCP enabled')), \
             patch.object(self.sdk, 'rm_get_current_tool_frame', side_effect=AssertionError('TCP tool')), \
             patch.object(self.sdk, 'rm_get_current_work_frame', side_effect=AssertionError('TCP work')):
            np.testing.assert_allclose(self.robot.get_joint(), self.q, atol=1e-7)
            self.robot.servo_joint(self.q)
        sent = next(call for call in self.sdk.calls if call[0] == 'canfd')
        np.testing.assert_allclose(sent[1], np.rad2deg(self.q))
        self.assertTrue(sent[2])
        push = next(call[1] for call in self.sdk.calls if call[0] == 'push')
        self.assertEqual(push['cycle'], 1)  # SDK 以 5 ms 为单位。
        self.assertEqual(push['ip'], '192.0.2.2')

    def test_stale_feedback_prevents_sending(self):
        self.start()
        self.now += .021
        with self.assertRaisesRegex(self.error, '过期|超时'):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_high_follow_gap_over_ten_ms_does_not_resume_sending(self):
        from modules.robot_arm import realman
        with patch.object(realman, 'time', SimpleNamespace(monotonic=lambda: self.now)):
            self.start()
            self.robot.servo_joint(self.q)
            self.now += .011
            self.sdk.emit()  # 反馈仍然新鲜，检查的是指令间隔。
            with self.assertRaisesRegex(self.error, '10 ms|高跟随'):
                self.robot.servo_joint(self.q)
            self.assertEqual(sum(c[0] == 'canfd' for c in self.sdk.calls), 1)

    def test_disabled_joint_prevents_sending(self):
        self.start()
        self.sdk.enabled[2] = 0
        self.sdk.emit()
        with self.assertRaises(self.error):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_parse_error_latches_even_after_later_good_packet(self):
        self.start()
        self.sdk.udp_error = -3
        self.sdk.emit()
        self.sdk.udp_error = 0
        self.sdk.emit()
        with self.assertRaises(self.error):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_joint_fault_prevents_sending(self):
        self.start()
        self.sdk.joint_error = 42
        self.sdk.emit()
        with self.assertRaises(self.error):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_controller_fault_prevents_sending(self):
        self.start()
        original = self.sdk.callback

        def controller_fault(state):
            state.err.err_len = 1
            state.err.err[0] = 42
            original(state)

        self.sdk.callback = controller_fault
        self.sdk.emit()
        with self.assertRaises(self.error):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_estop_status_prevents_sending(self):
        self.start()
        self.sdk.udp_status = 9
        self.sdk.emit()
        with self.assertRaisesRegex(self.error, '急停状态（9）'):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_estop_on_first_frame_prevents_servo_and_restores_push(self):
        self.sdk.udp_status = 9
        with self.assertRaisesRegex(self.error, '急停状态（9）'):
            self.start()
        self.assertEqual(self.sdk.push, self.original)
        self.assert_no_send()

    def test_tcp_offset_change_is_detected_from_udp_pose(self):
        self.start()
        self.sdk.pose[0] += .01
        self.sdk.emit()
        with self.assertRaisesRegex(self.error, 'TCP|模型'):
            self.robot.servo_joint(self.q)
        self.assert_no_send()

    def test_other_robot_packet_does_not_refresh_our_feedback(self):
        self.start()
        self.now += .021
        self.sdk.emit(ip='192.0.2.99')
        with self.assertRaises(self.error):
            self.robot.get_joint()
        self.assert_no_send()

    def test_missing_first_frame_prevents_servo_and_restores_push(self):
        self.sdk.emit_on_config = False
        with self.assertRaisesRegex(self.error, '首帧|UDP'):
            self.start()
        self.robot.end_servo()
        self.assertEqual(self.sdk.push, self.original)
        self.assert_no_send()

    def test_initial_tcp_mismatch_rolls_back_before_start_returns(self):
        self.sdk.pose[0] += .01
        with self.assertRaisesRegex(self.error, 'TCP|模型'):
            self.start()
        self.assertEqual(self.sdk.push, self.original)
        self.sdk.pose[0] -= .01
        self.start()  # 无需先手动 end_servo，失败启动已完整回滚。
        self.assert_no_send()

    def test_unknown_previous_status_flag_is_rejected_before_udp_changes(self):
        self.sdk.push['custom_config']['arm_current_status'] = -1
        with self.assertRaisesRegex(self.error, '恢复|上报'):
            self.start()
        self.assertFalse(any(c[0] == 'push' for c in self.sdk.calls))
        self.assert_no_send()

    def test_stopping_restores_original_udp_config(self):
        self.start()
        self.robot.end_servo()
        self.assertEqual(self.sdk.push, self.original)
        with self.assertRaises(self.error):
            self.robot.servo_joint(self.q)

    def test_failed_configuration_ack_is_restored_during_cleanup(self):
        self.sdk.codes['push'] = -2
        with self.assertRaises(self.error):
            self.start()
        self.sdk.codes['push'] = 0
        self.robot.end_servo()
        self.assertEqual(self.sdk.push, self.original)
        self.assert_no_send()

    def test_restore_failure_keeps_connection_for_retry(self):
        self.start()
        self.sdk.codes['push'] = -1
        with self.assertRaises(self.error):
            self.robot.disconnect()
        self.assertFalse(self.sdk.deleted)
        self.sdk.codes['push'] = 0
        self.robot.disconnect()
        self.assertEqual(self.sdk.push, self.original)
        self.assertTrue(self.sdk.deleted)


if __name__ == '__main__':
    unittest.main()
