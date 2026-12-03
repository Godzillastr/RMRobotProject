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
        return self.codes.get('joint', 0), self.joint.copy()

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

    def rm_set_arm_slow_stop(self):
        self.calls.append(('slow_stop',))
        return self.codes.get('slow_stop', 0)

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

    def test_graceful_servo_end_uses_slow_stop_and_confirms_stationary(self):
        self.connected(True)
        self.robot.start_servo(period=.005)
        self.robot.end_servo(graceful=True)
        self.robot.disconnect()
        self.assertEqual(self.sdk.calls[-1], ('slow_stop',))
        self.assertTrue(self.sdk.deleted)

    def test_failed_graceful_end_falls_back_to_trajectory_stop(self):
        self.connected(True)
        self.robot.start_servo(period=.005)
        self.sdk.codes['slow_stop'] = -2
        self.robot.end_servo(graceful=True)
        self.robot.disconnect()
        self.assertEqual(self.sdk.calls[-2:], [('slow_stop',), ('stop',)])

    def test_tcp_high_follow_rejects_late_send_without_udp(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        with patch.object(realman, 'time', clock):
            self.connected(True)
            self.robot.start_servo(period=.005)
            self.robot.servo_joint([0]*6)
            clock.sleep(.025)
            with self.assertRaisesRegex(self.error, '10 ms|高跟随'):
                self.robot.servo_joint([0]*6)
            self.assertEqual(sum(c[0] == 'canfd' for c in self.sdk.calls), 1)
            self.robot.stop()

    def test_servo_timing_records_sdk_duration_and_rejected_send(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        send = self.sdk.rm_movej_canfd

        def slow_sdk(*args):
            clock.sleep(.008)
            return send(*args)

        with patch.object(realman, 'time', clock), patch.object(
                self.sdk, 'rm_movej_canfd', side_effect=slow_sdk):
            self.connected(True)
            self.robot.start_servo(period=.005, command_only=True)
            previous, current = {}, {}
            self.robot.servo_joint([0.] * 6, timing=previous)
            clock.sleep(.003)
            with self.assertRaisesRegex(self.error, '高跟随指令间隔超过 10 ms'):
                self.robot.servo_joint([0.] * 6, timing=current)
        self.assertAlmostEqual(previous['sdk_end'] - previous['sdk_start'], .008)
        self.assertAlmostEqual(current['first_check'] - previous['send_mark'], .011)
        self.assertNotIn('deadline_check', current)
        self.assertNotIn('sdk_start', current)
        self.assertEqual(sum(call[0] == 'canfd' for call in self.sdk.calls), 1)

    def test_udp_feedback_reuses_pose_validation_only_for_same_sample(self):
        self.connected(True)
        joint = np.zeros(6)
        pose = np.zeros(6)
        with patch.object(self.robot, '_realtime') as realtime, \
             patch.object(self.robot, '_validate_feedback_pose') as validate:
            realtime.snapshot.side_effect = [(joint, pose, 1.), (joint, pose, 1.), (joint, pose, 2.),
                                             self.error('UDP', '反馈过期')]
            self.robot._feedback_state()
            self.robot._feedback_state()
            self.assertEqual(validate.call_count, 1)
            self.robot._feedback_state()
            self.assertEqual(validate.call_count, 2)
            with self.assertRaisesRegex(self.error, '反馈过期'):
                self.robot._feedback_state()
            self.assertEqual(realtime.snapshot.call_count, 4)

    def test_servo_reports_lateness_when_pre_send_check_overruns(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        with patch.object(realman, 'time', clock):
            self.connected(True)
            self.robot.start_servo(period=.005, command_only=True)
            deadline = clock.monotonic() + .005
            timing = {}
            with patch.object(self.robot, '_motion_ready', side_effect=lambda **_: clock.sleep(.00625)):
                with self.assertRaisesRegex(self.error, '超过控制周期截止时间 1.250 ms'):
                    self.robot.servo_joint([0.] * 6, deadline=deadline, timing=timing)
        self.assertLess(timing['first_check'], deadline)
        self.assertGreater(timing['deadline_check'], deadline)
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))

    def test_tcp_feedback_age_over_twenty_ms_does_not_block_send(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        from test_kinematics import reference_forward
        q = np.array([.2, -.4, .5, .3, -.6, .7])
        pose = reference_forward(q)
        pose[:3, 3] += pose[:3, :3] @ [0, 0, .05]
        self.sdk.joint = np.rad2deg(q).tolist()
        self.sdk.pose = [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')]
        clock = Clock()
        with patch.object(realman, 'time', clock):
            self.connected(True)
            self.robot.start_servo(period=.005, tcp_feedback=True)
            self.robot.get_joint()
            clock.sleep(.021)
            self.robot.servo_joint(q)
            self.assertEqual(sum(c[0] == 'canfd' for c in self.sdk.calls), 1)
            self.robot.stop()

    def test_tcp_error_does_not_leave_usable_previous_feedback(self):
        from test_kinematics import reference_forward
        q = np.array([.2, -.4, .5, .3, -.6, .7])
        pose = reference_forward(q)
        pose[:3, 3] += pose[:3, :3] @ [0, 0, .05]
        self.sdk.joint = np.rad2deg(q).tolist()
        self.sdk.pose = [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')]
        self.connected(True)
        self.robot.start_servo(period=.005, tcp_feedback=True)
        self.robot.get_joint()
        self.sdk.codes['joint'] = -2
        with self.assertRaises(self.error):
            self.robot.get_joint()
        with self.assertRaises(self.error):
            self.robot.servo_joint(q)
        self.assertFalse(any(c[0] == 'canfd' for c in self.sdk.calls))
        self.sdk.codes['joint'] = 0
        self.robot.stop()

    def test_tcp_servo_session_only_reads_joint_degree(self):
        self.connected(True)
        self.robot.start_servo(period=.008, tcp_feedback=True)
        with patch.object(self.sdk, 'rm_get_current_arm_state', side_effect=AssertionError('禁止全状态查询')):
            np.testing.assert_allclose(self.robot.get_joint(), np.deg2rad(self.sdk.joint))
            self.robot.servo_joint([0.] * 6)
        self.assertEqual(self.sdk.calls[-1], ('canfd', [0.] * 6, True, 0, 0, 0))
        self.robot.stop()

    def test_command_only_servo_skips_feedback_but_keeps_send_interval_guard(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        with patch.object(realman, 'time', clock):
            self.connected(True)
            self.robot.start_servo(period=.008, command_only=True)
            with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=AssertionError('禁止关节查询')), \
                 patch.object(self.sdk, 'rm_get_current_arm_state', side_effect=AssertionError('禁止状态查询')), \
                 patch.object(self.sdk, 'rm_get_joint_en_state', side_effect=AssertionError('禁止使能查询')), \
                 patch.object(self.sdk, 'rm_get_current_tool_frame', side_effect=AssertionError('禁止工具查询')):
                for _ in range(5):
                    self.robot.servo_joint([0.] * 6)
                    clock.sleep(.008)
                clock.sleep(.003)
                with self.assertRaisesRegex(self.error, '10 ms'):
                    self.robot.servo_joint([0.] * 6)
            self.assertEqual(sum(c[0] == 'canfd' for c in self.sdk.calls), 5)
            self.robot.stop()
            self.assertFalse(self.robot._command_only)

    def test_command_only_servo_rejects_conflicting_feedback_modes(self):
        self.connected(True)
        for options in ({'tcp_feedback': True}, {'realtime': True}, {'command_only': 1}):
            settings = dict(command_only=True)
            settings.update(options)
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.robot.start_servo(period=.008, **settings)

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
        for codes in (['100'], ['0', '100'], [0, 100], ['unknown']):
            with self.subTest(codes=codes), patch.object(
                    self.sdk, 'rm_get_current_arm_state', return_value=(0, {
                        'joint': [0]*6, 'pose': [0]*6,
                        'err': {'err_len': len(codes), 'err': codes}})):
                with self.assertRaises(self.error):
                    self.robot.get_joint()

    def test_zero_error_codes_are_valid_feedback(self):
        self.connected()
        for codes in ([], ['0'], [0], ['0', '0']):
            with self.subTest(codes=codes), patch.object(
                    self.sdk, 'rm_get_current_arm_state', return_value=(0, {
                        'joint': [0, 30, -45, 0, 90, 180], 'pose': [0]*6,
                        'err': {'err_len': len(codes), 'err': codes}})):
                np.testing.assert_allclose(
                    self.robot.get_joint(), [0, np.pi/6, -np.pi/4, 0, np.pi/2, np.pi])

    def test_malformed_error_data_is_not_reported_as_valid_feedback(self):
        self.connected()
        errors = (None, {}, {'err_len': 1, 'err': []}, {'err_len': 0, 'err': ['100']},
                  {'err_len': 1, 'err': '0'}, {'err_len': True, 'err': ['0']},
                  {'err_len': 1, 'err': [False]}, {'err_len': 1, 'err': [0.0]})
        for err in errors:
            with self.subTest(err=err), patch.object(
                    self.sdk, 'rm_get_current_arm_state', return_value=(0, {
                        'joint': [0]*6, 'pose': [0]*6, 'err': err})):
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

    def test_stop_timeout_reports_nonidle_trajectory_and_query_latency(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        query = self.sdk.rm_get_arm_current_trajectory

        def delayed_query():
            clock.sleep(.015)
            return query()

        with patch.object(realman, 'time', clock):
            self.connected(True)
            self.sdk.trajectory_type = 1
            with patch.object(self.sdk, 'rm_get_arm_current_trajectory', side_effect=delayed_query):
                with self.assertRaisesRegex(self.error, '规划类型=1.*最慢查询=15.000 ms'):
                    self.robot.stop()
            self.sdk.trajectory_type = 0
            self.robot.stop()

    def test_stop_timeout_reports_joint_window_drift(self):
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock
        clock = Clock()
        samples = 0

        def drifting_joint():
            nonlocal samples
            samples += 1
            return 0, [samples * .006] * 6

        with patch.object(realman, 'time', clock):
            self.connected(True)
            with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=drifting_joint):
                with self.assertRaisesRegex(
                        self.error, r'规划类型=0.*窗口关节变化=0\.006000 deg.*≤0\.005 deg'):
                    self.robot.stop()
            self.robot.stop()

    def test_stop_accepts_small_joint_feedback_jitter(self):
        from itertools import cycle
        from modules.robot_arm import realman
        from test_human_robot_interaction import Clock

        feedback = cycle([(0, [0.] * 6), (0, [.003] * 6)])
        with patch.object(realman, 'time', Clock()):
            self.connected(True)
            self.robot.start_servo(period=.01)
            with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=feedback):
                self.robot.end_servo()
        self.assertIsNone(self.robot._servo_period)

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


class ReadOnlyTests(unittest.TestCase):
    def setUp(self):
        from modules.robot_arm.realman import RealManRobotArm
        from modules.robot_arm.interface import RobotArmError
        self.robot_type = RealManRobotArm
        self.error = RobotArmError
        self.sdk = FakeSDK()
        loader = patch('modules.robot_arm.realman.create_robot', return_value=self.sdk)
        loader.start()
        self.addCleanup(loader.stop)

    def test_read_only_can_read_joint_without_tool_or_base_work_frame(self):
        robot = self.robot_type('192.0.2.1', model='RM65-B', read_only=True)
        with patch.object(self.sdk, 'rm_get_current_tool_frame', side_effect=AssertionError('工具读取')):
            with patch.object(self.sdk, 'rm_get_current_work_frame', side_effect=AssertionError('工作系读取')):
                robot.connect()
                np.testing.assert_allclose(robot.get_joint(), np.deg2rad([0, 30, -45, 0, 90, 180]))
        robot.disconnect()
        self.assertTrue(self.sdk.deleted)

    def test_read_only_rejects_tcp_queries_and_control_before_sending(self):
        robot = self.robot_type('192.0.2.1', model='RM65-B', read_only=True)
        robot.connect()
        actions = [robot.get_pose, robot.enable, robot.disable, robot.stop,
                   lambda: robot.move_joint([0] * 6), lambda: robot.move_pose(np.eye(4)),
                   lambda: robot.start_servo(period=.01), lambda: robot.servo_joint([0] * 6)]
        for action in actions:
            with self.subTest(action=action), self.assertRaises(self.error):
                action()
        self.assertEqual(self.sdk.enabled, [0] * 6)
        self.assertEqual(self.sdk.calls, [('connect', '192.0.2.1', 8080)])
        robot.disconnect()

    def test_read_only_still_checks_physical_robot_model(self):
        robot = self.robot_type('192.0.2.1', model='RM65-B', read_only=True)
        self.sdk.info['force_type'] = '6FB'
        with self.assertRaises(self.error):
            robot.connect()
        self.assertTrue(self.sdk.deleted)

    def test_control_mode_still_requires_explicit_tool_name(self):
        with self.assertRaises(ValueError):
            self.robot_type('192.0.2.1', model='RM65-B')
        with self.assertRaises(ValueError):
            self.robot_type('192.0.2.1', model='RM65-B', tool_name='tool', read_only='false')
        self.assertEqual(self.sdk.calls, [])


if __name__ == '__main__':
    unittest.main()
