"""在官方 SDK 边界替换网络通信，验证适配后的单位和控制语义。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


class FakeSDK:
    def __init__(self):
        self.enabled = [0] * 6
        self.joint = [0, 30, -45, 0, 90, 180]
        self.pose = [.3, -.1, .4, .2, -.3, .4]
        self.work = {'name': 'Base', 'pose': [0.] * 6, 'payload': 0., 'x': 0., 'y': 0., 'z': 0.}
        self.tool = {'name': 'tool', 'pose': [0., 0., .05, 0., 0., 0.], 'payload': 0., 'x': 0., 'y': 0., 'z': 0.}
        self.calls = []
        self.codes = {}
        self.ignore_enable = False
        self.deleted = False
        self.arm_dof = 6
        self.robot_controller_version = 3
        self.trajectory_type = 0
        self.info = {'arm_dof': 6, 'arm_model': 'RM_65', 'force_type': 'B',
                     'robot_controller_version': 3}

    def rm_create_robot_arm(self, ip, port):
        self.calls.append(('connect', ip, port))
        self.handle = SimpleNamespace(contents=SimpleNamespace(id=1))
        return SimpleNamespace(id=1)

    def rm_get_robot_info(self):
        return 0, deepcopy(self.info)

    def rm_delete_robot_arm(self):
        code = self.codes.get('delete', 0)
        self.deleted = code == 0
        return code

    def rm_get_joint_en_state(self):
        return self.codes.get('enabled', 0), self.enabled.copy()

    def rm_set_joint_en_state(self, index, state):
        if not self.ignore_enable:
            self.enabled[index-1] = state
        return self.codes.get('enable', 0)

    def rm_get_current_tool_frame(self):
        return 0, deepcopy(self.tool)

    def rm_get_current_work_frame(self):
        return 0, deepcopy(self.work)

    def rm_get_current_arm_state(self):
        return self.codes.get('state', 0), {'joint': self.joint.copy(), 'pose': self.pose.copy(),
                                          'err': {'err_len': 0, 'err': []}}

    def rm_get_joint_degree(self):
        return 0, self.joint.copy()

    def rm_movej(self, joint, v, r, connect, block):
        self.calls.append(('movej', joint, v, r, connect, block))
        return self.codes.get('move', 0)

    def rm_movej_p(self, pose, v, r, connect, block):
        self.calls.append(('movej_p', pose, v, r, connect, block))
        return self.codes.get('move', 0)

    def rm_movej_canfd(self, joint, follow, expand=0, trajectory_mode=0, radio=0):
        self.calls.append(('canfd', joint, follow, expand, trajectory_mode, radio))
        return self.codes.get('servo', 0)

    def rm_set_arm_stop(self):
        self.calls.append(('stop',))
        return self.codes.get('stop', 0)

    def rm_get_arm_current_trajectory(self):
        return {'return_code': self.codes.get('trajectory', 0),
                'trajectory_type': self.trajectory_type, 'data': self.joint.copy()}


class RealManTests(unittest.TestCase):
    def setUp(self):
        from modules.robot_arm.realman import RealManRobotArm
        from modules.robot_arm.interface import RobotArmError
        self.error = RobotArmError
        self.sdk = FakeSDK()
        self.loader = patch('modules.robot_arm.realman.create_robot', return_value=self.sdk)
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.robot = RealManRobotArm('192.0.2.1', model='RM65-B', tool_name='tool',
                                    work_frame_name='Base', state_timeout=.1)

    def connected(self, enabled=False):
        self.robot.connect()
        if enabled:
            self.robot.enable()

    def test_constructor_does_not_connect(self):
        self.assertEqual(self.sdk.calls, [])
        with self.assertRaises(self.error):
            self.robot.get_joint()

    def test_connection_is_idempotent_and_does_not_enable(self):
        self.connected()
        self.robot.connect()
        self.assertEqual(self.sdk.calls, [('connect', '192.0.2.1', 8080)])
        self.assertFalse(self.robot.is_enabled())

    def test_get_joint_converts_degrees_to_radians(self):
        self.connected()
        np.testing.assert_allclose(self.robot.get_joint(), [0, np.pi/6, -np.pi/4, 0, np.pi/2, np.pi])

    def test_get_pose_uses_metres_and_fixed_xyz_radians(self):
        self.connected()
        actual = self.robot.get_pose()
        np.testing.assert_allclose(actual[:3,3], [.3, -.1, .4])
        np.testing.assert_allclose(actual[:3,:3], Rotation.from_euler('xyz', [.2,-.3,.4]).as_matrix())

    def test_nonbase_work_frame_is_rejected_and_connection_closed(self):
        self.sdk.work['pose'][0] = .1
        with self.assertRaises(self.error):
            self.robot.connect()
        self.assertTrue(self.sdk.deleted)

    def test_tool_change_is_rejected_before_motion(self):
        self.connected(True)
        self.sdk.tool['name'] = 'other'
        with self.assertRaises(self.error):
            self.robot.move_joint([0]*6)
        self.assertFalse(any(c[0] == 'movej' for c in self.sdk.calls))

    def test_enable_waits_for_feedback_and_reports_failure(self):
        self.connected()
        self.sdk.ignore_enable = True
        with self.assertRaises(self.error):
            self.robot.enable()
        self.assertFalse(self.robot.is_enabled())

    def test_disabled_motion_is_rejected(self):
        self.connected()
        with self.assertRaises(self.error):
            self.robot.move_joint([0]*6)

    def test_move_joint_is_blocking_and_converts_to_degrees(self):
        self.connected(True)
        self.robot.move_joint([0,np.pi/6,0,0,0,0], move_velocity=25)
        call = self.sdk.calls[-1]
        self.assertEqual(call[0], 'movej')
        np.testing.assert_allclose(call[1], [0,30,0,0,0,0])
        self.assertEqual(call[2:], (25,0,0,1))

    def test_move_pose_uses_joint_space_pose_motion(self):
        self.connected(True)
        target = np.eye(4)
        target[:3,3] = [.2,.1,.3]
        target[:3,:3] = Rotation.from_euler('xyz', [.1,.2,.3]).as_matrix()
        self.robot.move_pose(target)
        call = self.sdk.calls[-1]
        self.assertEqual(call[0], 'movej_p')
        np.testing.assert_allclose(call[1], [.2,.1,.3,.1,.2,.3], atol=1e-14)
        self.assertEqual(call[2:], (20,0,0,1))

    def test_joint_limits_are_checked_before_sending(self):
        self.connected(True)
        with self.assertRaises(self.error):
            self.robot.move_joint([np.pi,0,0,0,0,0])
        self.assertFalse(any(c[0] == 'movej' for c in self.sdk.calls))

    def test_complex_and_masked_public_motion_inputs_are_rejected(self):
        self.connected(True)
        bad_joint = np.array([np.complex128(.1+.2j),0,0,0,0,0],dtype=object)
        masked = np.ma.array([1.,0,0,0,0,0],mask=[True,False,False,False,False,False])
        for q in (bad_joint, masked):
            with self.subTest(q=q), self.assertRaises(ValueError):
                self.robot.move_joint(q)
        with self.assertRaises(ValueError):
            self.robot.start_servo(period=np.complex128(.01+.02j))

    def test_velocity_percent_does_not_silently_round_or_exceed_request(self):
        self.connected(True)
        for value in (0, 101, float('nan'), True, .5, 20.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.robot.move_joint([0]*6, move_velocity=value)

    def test_sdk_error_code_is_preserved(self):
        self.connected(True)
        self.sdk.codes['move'] = 42
        with self.assertRaises(self.error) as result:
            self.robot.move_joint([0]*6)
        self.assertEqual(result.exception.code, 42)

    def test_invalid_feedback_is_reported_as_robot_error(self):
        self.connected()
        self.sdk.joint[2] = float('nan')
        with self.assertRaises(self.error):
            self.robot.get_joint()

    def test_servo_requires_session_and_uses_high_follow(self):
        self.connected(True)
        with self.assertRaises(self.error):
            self.robot.servo_joint([0]*6)
        self.robot.start_servo(period=.01)
        self.robot.servo_joint([0]*6)
        self.assertEqual(self.sdk.calls[-1], ('canfd', [0.]*6, True, 0, 0, 0))
        self.robot.end_servo()
        self.assertEqual(self.sdk.calls[-1], ('stop',))
        self.assertTrue(self.robot.is_enabled())
        with self.assertRaises(self.error):
            self.robot.servo_joint([0]*6)

    def test_servo_period_respects_documented_200hz_and_high_follow(self):
        self.connected(True)
        for period in (.001,.02,0,float('nan'),True):
            with self.subTest(period=period), self.assertRaises(ValueError):
                self.robot.start_servo(period=period)

    def test_move_is_rejected_during_servo(self):
        self.connected(True)
        self.robot.start_servo(period=.01)
        with self.assertRaises(self.error):
            self.robot.move_joint([0]*6)

    def test_stop_failure_preserves_session_for_retry(self):
        self.connected(True)
        self.robot.start_servo(period=.01)
        self.sdk.codes['stop'] = -1
        with self.assertRaises(self.error):
            self.robot.end_servo()
        self.sdk.codes['stop'] = 0
        self.robot.end_servo()
        self.assertEqual(sum(c[0]=='stop' for c in self.sdk.calls), 2)

    def test_disable_confirms_all_joints_off(self):
        self.connected(True)
        self.robot.disable()
        self.assertFalse(self.robot.is_enabled())
        self.assertEqual(self.sdk.enabled, [0]*6)

    def test_disconnect_stops_active_servo_and_is_idempotent(self):
        self.connected(True)
        self.robot.start_servo(period=.01)
        self.robot.disconnect()
        self.robot.disconnect()
        self.assertTrue(self.sdk.deleted)
        self.assertIn(('stop',), self.sdk.calls)

    def test_wrong_dof_is_rejected(self):
        self.sdk.info['arm_dof'] = 7
        with self.assertRaises(self.error):
            self.robot.connect()
        self.assertTrue(self.sdk.deleted)

    def test_wrong_model_or_flange_variant_is_rejected(self):
        for field, value in (('arm_model', 'ECO_65'), ('force_type', '6FB')):
            with self.subTest(field=field):
                self.sdk.info[field] = value
                with self.assertRaises(self.error):
                    self.robot.connect()
                self.sdk.info.update(arm_model='RM_65', force_type='B')

    def test_controller_fault_is_not_reported_as_valid_feedback(self):
        self.connected()
        with patch.object(self.sdk, 'rm_get_current_arm_state', return_value=(0, {
                'joint':[0]*6, 'pose':[0]*6, 'err':{'err_len':1, 'err':['100']}})):
            with self.assertRaises(self.error):
                self.robot.get_joint()

    def test_sdk_transport_exception_is_kept_in_exception_chain(self):
        self.connected()
        with patch.object(self.sdk, 'rm_get_current_arm_state', side_effect=OSError('transport')):
            with self.assertRaises(self.error) as result:
                self.robot.get_joint()
        self.assertIsInstance(result.exception.__cause__, OSError)

    def test_delete_failure_can_be_retried(self):
        self.connected()
        self.sdk.codes['delete'] = -2
        with self.assertRaises(self.error):
            self.robot.disconnect()
        self.sdk.codes['delete'] = 0
        self.robot.disconnect()
        self.assertTrue(self.sdk.deleted)

    def test_tcp_pose_mismatch_is_not_silently_ignored(self):
        self.connected(True)
        with self.assertRaises(ValueError):
            self.robot.move_joint([0]*6, tcp_pose=np.eye(4))

    def test_ambiguous_fourth_generation_force_name_is_rejected(self):
        from modules.robot_arm import RealManRobotArm
        self.sdk.info.update(robot_controller_version=4, force_type='6F')
        robot = RealManRobotArm('192.0.2.1', model='RM65-6F', tool_name='tool')
        with self.assertRaises(self.error):
            robot.connect()

    def test_create_exception_before_handle_can_be_retried(self):
        with patch.object(self.sdk, 'rm_delete_robot_arm', side_effect=AttributeError('no handle')):
            with patch.object(self.sdk, 'rm_create_robot_arm', side_effect=OSError('no handle')):
                with self.assertRaises(self.error):
                    self.robot.connect()
        self.robot.connect()
        self.assertFalse(self.robot.is_enabled())

    def test_sdk_with_uninitialized_dof_is_not_accepted(self):
        del self.sdk.arm_dof
        with self.assertRaises(self.error):
            self.robot.connect()
        self.assertTrue(self.sdk.deleted)

    def test_zero_id_is_valid_per_official_sdk_failure_sentinel(self):
        def create(ip, port):
            self.sdk.handle = SimpleNamespace(contents=SimpleNamespace(id=0))
            return SimpleNamespace(id=0)
        with patch.object(self.sdk, 'rm_create_robot_arm', side_effect=create):
            self.robot.connect()
        self.robot.disconnect()
        self.assertTrue(self.sdk.deleted)

    def test_stop_waits_for_no_planning_before_ending_session(self):
        self.connected(True)
        self.robot.start_servo(period=.01)
        self.sdk.trajectory_type = 1
        with self.assertRaises(self.error):
            self.robot.end_servo()
        self.sdk.trajectory_type = 0
        self.robot.end_servo()
        self.assertTrue(self.robot.is_enabled())

    def test_failed_blocking_move_is_stopped_before_disconnect(self):
        self.connected(True)
        self.sdk.codes['move'] = -2
        with self.assertRaises(self.error):
            self.robot.move_joint([0]*6)
        self.robot.disconnect()
        self.assertIn(('stop',), self.sdk.calls)
        self.assertTrue(self.sdk.deleted)

    def test_unplanned_but_changing_joint_feedback_is_not_stopped(self):
        self.connected(True)
        counter = [0]
        def moving():
            counter[0] += 1
            return 0, [counter[0]] * 6
        with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=moving):
            with self.assertRaises(self.error):
                self.robot.stop()
        self.assertFalse(self.sdk.deleted)
        self.robot.stop()

    def test_short_confirmation_timeout_is_rejected_at_construction(self):
        from modules.robot_arm import RealManRobotArm
        for timeout in (.02,.05):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                RealManRobotArm('192.0.2.1', model='RM65-B', tool_name='tool', state_timeout=timeout)

    def test_unconfirmed_stop_forbids_resuming_servo_until_retry_succeeds(self):
        self.connected(True)
        self.robot.start_servo(period=.01)
        self.sdk.codes['trajectory'] = -2
        with self.assertRaises(self.error):
            self.robot.end_servo()
        with self.assertRaises(self.error):
            self.robot.servo_joint([0]*6)
        self.sdk.codes['trajectory'] = 0
        self.robot.end_servo()
        self.robot.start_servo(period=.01)
        self.robot.servo_joint([0]*6)

    def test_boolean_trajectory_type_is_not_accepted_as_stopped(self):
        self.connected(True)
        self.sdk.trajectory_type = False
        with self.assertRaises(self.error):
            self.robot.stop()

    def test_stop_does_not_accept_feedback_received_after_deadline(self):
        import time
        self.connected(True)
        calls = [0]
        def delayed():
            calls[0] += 1
            if calls[0] == 2:
                time.sleep(.11)
            return 0, self.sdk.joint.copy()
        with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=delayed):
            with self.assertRaises(self.error):
                self.robot.stop()


if __name__ == '__main__':
    unittest.main()
