"""Hardware replay guards with no controller, serial port, or GUI."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


class HardwareReplayTests(unittest.TestCase):
    def test_latest_replay_calibration_refreshes_across_both_methods(self):
        latest = self.api['latest_replay_calibration']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def export(folder, day, name='base_pose_calibration_test.json', source='hardware'):
                path = root / folder / 'session' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(data_source=source, transform_translation_unit='m',
                                                T_base_mocap=np.eye(4).tolist(),
                                                created_utc=f'2026-12-{day:02d}T00:00:00Z')))
                return path

            with self.assertRaises(ValueError):
                latest(root)
            first = export('base_heading', 1)
            self.assertEqual(latest(root), first)
            four = export('four_ball_base', 2)
            export('four_ball_base', 5, 'candidate_test.json')
            export('base_heading', 4, 'base_pose_calibration_demo.json', 'demo')
            self.assertEqual(latest(root), four)
            export('base_heading', 3)
            self.assertEqual(latest(root), first)

    def test_fourfold_duration_guard_counts_recorded_hold_and_can_limit_total(self):
        guard=self.api.get('check_plan_duration')
        self.assertTrue(callable(guard),'尚未实现时长上限')
        action=dict(time_s=np.array([0.,10.,30.,35.32]),
                    stage=np.array(['Joint approach','Recorded trajectory','Recorded trajectory','Recorded trajectory']))
        guard(action,8.83,max_recorded_slowdown=4.)
        with self.assertRaisesRegex(ValueError,'总时长'):
            guard(action,8.83,max_total_slowdown=3.)
        action['time_s'][-1]=45.33
        with self.assertRaisesRegex(ValueError,'录制段'):
            guard(action,8.83,max_recorded_slowdown=4.)
        for factor in (0.,.9,float('inf'),float('nan')):
            with self.subTest(factor=factor),self.assertRaises(ValueError):
                guard(action,8.83,max_recorded_slowdown=factor)

    @classmethod
    def setUpClass(cls):
        script = Path(__file__).resolve().parents[1] / 'scripts/replay_rm65_gaia_hardware.py'
        sys.path.insert(0, str(script.parent))
        cls.api = runpy.run_path(str(script))

    def test_retiming_preserves_endpoints_and_restricts_command_rates(self):
        api = self.api
        times = np.array([0, .1, .25, .5])
        qpos = np.zeros((len(times), 22))
        qpos[1:, 0] = [.2, .15, .5]
        qpos[1:, 6] = [.1, .05, .3]
        t, q, scale = api['retime'](times, qpos, np.arange(6), np.arange(6, 22), 3.)
        stride = api['HAND_STRIDE']
        np.testing.assert_allclose(q[[0, -1]], qpos[[0, -1]])
        self.assertGreaterEqual(scale, 3.)
        self.assertEqual((len(t)-1) % stride, 0)
        for columns, step, (v_limit, a_limit) in ((slice(0, 6), 1, api['ARM_RATE']),
                                                (slice(6, 22), stride, api['HAND_RATE'])):
            dt = api['ARM_PERIOD'] * step
            velocity = np.diff(q[::step, columns], axis=0) / dt
            self.assertLessEqual(np.max(np.abs(velocity)), v_limit)
            self.assertLessEqual(np.max(np.abs(np.diff(velocity, axis=0)/dt)), a_limit)

    def test_faster_recorded_limits_do_not_accelerate_preparation(self):
        retime = self.api['retime']
        times = np.array([0., .1, .25, .5])
        positions = np.zeros((4, 22))
        positions[1:, 0] = [.2, .15, .5]
        positions[1:, 6] = [.1, .05, .3]
        arm, hand = np.arange(6), np.arange(6, 22)
        slow = dict(ARM_RATE=(.25, .8), HAND_RATE=(.45, 2.))
        fast = dict(ARM_RATE=(.6, 4.), HAND_RATE=(1., 7.))
        with patch.dict(retime.__globals__, **slow):
            slow_recorded = retime(times, positions, arm, hand, 1.)
            slow_prepared = retime(times, positions, arm, hand, 3., preparation=True)
        with patch.dict(retime.__globals__, **fast):
            fast_recorded = retime(times, positions, arm, hand, 1.)
            fast_prepared = retime(times, positions, arm, hand, 3., preparation=True)
        self.assertLess(fast_recorded[0][-1], slow_recorded[0][-1])
        np.testing.assert_array_equal(slow_prepared[0], fast_prepared[0])
        np.testing.assert_array_equal(slow_prepared[1], fast_prepared[1])
        t, q, scale = fast_prepared
        self.assertGreaterEqual(scale, 3.)
        np.testing.assert_allclose(q[[0, -1]], positions[[0, -1]])
        for columns, stride, vmax, amax in ((arm, 1, .25, .8), (hand, 20, .45, 2.)):
            dt = stride * .005
            velocity = np.diff(q[::stride, columns], axis=0) / dt
            self.assertLessEqual(np.max(np.abs(velocity)), vmax)
            self.assertLessEqual(np.max(np.abs(np.diff(velocity, axis=0))) / dt, amax)

    def test_invalid_preparation_slowdown_is_rejected_before_device_access(self):
        for value in (0., .5, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, '准备段减速倍率'):
                self.api['plan'](SimpleNamespace(preparation_slowdown=value))

    def test_local_retime_preserves_a_fast_excursion_without_slowing_every_frame(self):
        times = np.arange(6)*.1
        positions = np.zeros((6, 2))
        positions[:, 0] = [0., .001, .002, .302, .303, .304]
        positions[:, 1] = positions[:, 0]*.1
        arm = np.array([0])
        local_t, q, knots = self.api['retime_recorded'](times, positions, arm, 3.)
        uniform_t, _, _ = self.api['retime'](times, positions, arm, np.array([1]), 3.)
        np.testing.assert_allclose(q[[0, -1]], positions[[0, -1]], atol=1e-12)
        self.assertTrue(np.all(np.diff(knots) >= 3*np.diff(times)-1e-12))
        self.assertLess(local_t[-1], uniform_t[-1])
        for column, stride, limits in ((0, 1, self.api['ARM_RATE']),
                                        (1, self.api['HAND_STRIDE'], self.api['HAND_RATE'])):
            period = stride*self.api['ARM_PERIOD']
            velocity = np.diff(q[::stride, column])/period
            self.assertLessEqual(np.max(np.abs(velocity)), limits[0])
            self.assertLessEqual(np.max(np.abs(np.diff(velocity)))/period, limits[1])

    def test_local_retime_never_falls_back_to_a_clock_slower_than_uniform(self):
        # Nonuniform sampling and changing slopes propagate acceleration
        # violations to neighboring intervals. A fixed 24 iterations used to
        # globally stretch an already lengthened clock beyond a feasible one.
        rng=np.random.default_rng(5)
        times=np.r_[0.,np.cumsum(rng.uniform(.01,.015,300))]
        q=np.c_[.12*np.sin(1.3*times),.15*np.sin(4*times)+.1*np.sin(6.8*times+.3)]
        t,actual,knots=self.api['retime_recorded'](times,q,np.array([0]),1.)
        uniform,_,_=self.api['retime'](times,q,np.array([0]),np.array([1]),1.)
        self.assertLessEqual(t[-1],uniform[-1]+1e-12)
        self.assertTrue(np.all(np.diff(knots)>=np.diff(times)-1e-12))
        np.testing.assert_allclose(actual[[0,-1]],q[[0,-1]],atol=1e-12)
        for j,stride,rate in ((0,1,self.api['ARM_RATE']),(1,20,self.api['HAND_RATE'])):
            v=np.diff(actual[::stride,j])/(stride*.005)
            self.assertLessEqual(np.max(np.abs(v)),rate[0]+1e-8)
            self.assertLessEqual(np.max(np.abs(np.diff(v)))/(stride*.005),rate[1]+1e-8)

    def test_preparation_moves_arm_then_hand_and_preserves_recording(self):
        clock = np.arange(81) * .005
        q = np.column_stack((np.r_[np.linspace(0., 1., 41), np.linspace(1., 2., 41)[1:]],
                             np.r_[np.linspace(0., .5, 41), np.linspace(.5, 1., 41)[1:]]))
        legacy = dict(time_s=clock, qpos=q, stage=np.repeat(['Joint approach', 'Recorded trajectory'], [40, 41]),
                      **{name: clock.copy() for name in ('object_pos', 'object_rot', 'marker_pos')})
        result = self.api['sequence_preparation'](legacy, np.array([0]))
        close = np.flatnonzero(result['stage'] == 'Hand close')[0]
        playback = np.flatnonzero(result['stage'] == 'Recorded trajectory')[0]
        self.assertEqual(close % 20, 0)
        self.assertEqual(playback % 20, 0)
        np.testing.assert_allclose(result['qpos'][:close + 1, 1], 0.)
        np.testing.assert_allclose(result['qpos'][close:playback + 1, 0], 1.)
        np.testing.assert_array_equal(result['qpos'][playback:], q[40:])
        np.testing.assert_array_equal(legacy['qpos'], q)

    def test_failed_arm_approach_does_not_start_closing_or_playback(self):
        follow_prepared = self.api['follow_prepared']
        action = dict(time_s=np.arange(61) * .005, qpos=np.zeros((61, 22)),
                      stage=np.repeat(['Joint approach', 'Hand close', 'Recorded trajectory'], [20, 20, 21]))
        follow = Mock(side_effect=ValueError('机械臂未到位'))
        hand = Mock()
        with patch.dict(follow_prepared.__globals__, follow=follow):
            with self.assertRaisesRegex(ValueError, '机械臂未到位'):
                follow_prepared(Mock(), hand, {}, action, (np.arange(6), np.arange(6, 22)), 8089,
                                use_broadcast=True, command_only=True)
        follow.assert_called_once()
        self.assertTrue(follow.call_args.kwargs['arm_only'])
        hand.move_joints.assert_not_called()

    def test_prepared_replay_verifies_closed_hand_before_synchronized_motion(self):
        follow_prepared = self.api['follow_prepared']
        hand = Mock(joint_names=[f'finger{i}' for i in range(16)])
        qpos = np.zeros((81, 22))
        qpos[40, 6], qpos[60:, 6] = .1, .2
        action = dict(time_s=np.arange(81) * .005, qpos=qpos,
                      stage=np.repeat(['Joint approach', 'Hand close', 'Recorded trajectory'], [20, 40, 21]))
        events = []

        def send_hand(angles, *, use_broadcast):
            events.append(('hand', angles[0]))
            hand.get_joint_positions.return_value = angles.copy()

        def read_hand():
            events.append(('feedback',))
            return hand.get_joint_positions.return_value

        hand.move_joints.side_effect = send_hand
        hand.get_joint_positions.side_effect = read_hand
        follow = Mock(side_effect=lambda *args, **kwargs: events.append(('arm', kwargs.get('arm_only', False))))
        with patch.dict(follow_prepared.__globals__, follow=follow,
                        time=Mock(monotonic=Mock(return_value=0.))), redirect_stdout(StringIO()):
            follow_prepared(Mock(), hand, {'fixed_start_rad': [0.] * 6}, action,
                            (np.arange(6), np.arange(6, 22)), 8089, use_broadcast=True, command_only=True)

        self.assertEqual(events, [('arm', True), ('hand', .1), ('hand', .2), ('feedback',), ('arm', False)])
        self.assertNotIn('fixed_start_rad', follow.call_args.args[2])
        np.testing.assert_array_equal(follow.call_args.args[3]['qpos'], qpos[60:])

    def test_execute_closes_mocap_after_startup_check_before_following(self):
        execute = self.api['execute']
        target = np.eye(4)
        action = dict(target=target, calibration=target, time_s=np.zeros(1), qpos=np.zeros((1, 22)))
        arm, hand = Mock(), Mock()
        arm.get_joint.return_value = np.zeros(6)
        hand.get_joint_positions.return_value = np.zeros(16)
        close_reader = Mock()

        def open_reader(stack, config):
            stack.callback(close_reader)
            return object()

        read_target = Mock(return_value=target)

        def follow_motion(*args, **kwargs):
            close_reader.assert_called_once()
            read_target.assert_called_once()

        follow = Mock(side_effect=follow_motion)
        config = dict(calibration='calibration.json')
        with patch.dict(execute.__globals__, load_plan=Mock(return_value=(None, action, config)),
                        load_calibration=Mock(return_value=(target, None)),
                        devices=Mock(return_value=(arm, hand)),
                        check_trajectory=Mock(return_value=(np.arange(6), np.arange(6, 22))),
                        mocap_reader=open_reader, read_target=read_target, prepare_hand=Mock(),
                        follow_prepared=follow):
            execute(SimpleNamespace(file=Path('plan.npz'), enable_hand=False, feedback_port=8089))
        follow.assert_called_once()
        self.assertEqual(read_target.call_args.kwargs, {'wait': 5.})

    def test_target_guard_rejects_drift_and_stale_data(self):
        guard = self.api['assert_same_target']
        original = np.eye(4)
        guard(original, original)
        moved = original.copy()
        moved[1, 3] = .006
        with self.assertRaisesRegex(ValueError, 'Rigid'):
            guard(original, moved)
        with self.assertRaisesRegex(ValueError, 'Rigid'):
            guard(original, None)

    def test_limit_guard_rejects_out_of_range_and_invalid_frames(self):
        guard = self.api['check_limits']
        limits = np.array([[-.1, 1.], [-1., 1.]])
        guard(np.array([[0., .4], [1., -.3]]), limits, '测试')
        for q in ([[1.1, 0.]], [[0., np.nan]], [[0.]]):
            with self.assertRaises(ValueError):
                guard(np.asarray(q), limits, '测试')
        with self.assertRaisesRegex(ValueError, r'第 2 帧.*right_thumb_joint_3.*-0\.0080°'):
            guard(np.deg2rad([[0.], [-.008]]), np.deg2rad([[0., 90.]]), '模型',
                  joint_names=('right_thumb_joint_3',))

    def test_hand_start_rounds_only_small_errors_inside_shared_limits(self):
        normalize = self.api['normalize_hand_start']
        names = ('right_thumb_joint_3', 'right_index_joint_3', 'right_middle_joint_3',
                 'right_ring_joint_3', 'right_little_joint_3')
        followers = tuple(name[:-1] + '4' for name in names[1:])
        joint_ids = {name: i for i, name in enumerate(names + followers)}
        ranges = np.deg2rad([[0., 90.]] * 5 + [[0., 80.]] * 4)
        model = SimpleNamespace(joint=lambda name: SimpleNamespace(id=joint_ids[name]), jnt_range=ranges)
        sdk_limits = np.deg2rad([[0., 90.], [0., 90.], [0., 90.], [0., 90.], [1., 90.]])
        sample = np.deg2rad([-.008, 80.008, 30., 30., .992])
        result = normalize(model, names, sample, sdk_limits)
        np.testing.assert_allclose(np.rad2deg(result), [0., 80., 30., 30., 1.])
        self.assertAlmostEqual(np.rad2deg(sample[0]), -.008)
        sample[0] = np.deg2rad(-.1)
        with self.assertRaisesRegex(ValueError, r'right_thumb_joint_3.*-0\.1000°'):
            normalize(model, names, sample, sdk_limits)

    def test_target_move_blocks_execution_before_any_motion(self):
        execute = self.api['execute']
        arm, hand = Mock(), Mock()
        arm.get_joint.return_value = np.zeros(6)
        hand.get_joint_positions.return_value = np.zeros(16)
        target = np.eye(4)
        moved = target.copy()
        moved[0, 3] = .006
        action = dict(time_s=np.zeros(1), qpos=np.zeros((1, 22)), target=target, calibration=target)
        config = dict(calibration='calibration.json')
        follow = Mock()
        with patch.dict(execute.__globals__, load_plan=Mock(return_value=(None, action, config)),
                        load_calibration=Mock(return_value=(target, None)),
                        devices=Mock(return_value=(arm, hand)),
                        check_trajectory=Mock(return_value=(np.arange(6), np.arange(6, 22))),
                        mocap_reader=Mock(), read_target=Mock(return_value=moved), follow_prepared=follow):
            with self.assertRaisesRegex(ValueError, 'Rigid1 已偏离'):
                execute(SimpleNamespace(file=Path('plan.npz'), enable_hand=False, feedback_port=8089))
        follow.assert_not_called()
        arm.start_servo.assert_not_called()
        hand.move_joints.assert_not_called()

    def test_hand_tracking_error_names_axis_and_preserves_position_interlock(self):
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        actual = np.zeros(16)
        target = actual.copy()
        target[6] = np.deg2rad(12.4)
        hand.get_joint_positions.return_value = actual
        stopped = Mock()
        stopped.is_set.return_value = False
        with self.assertRaisesRegex(self.api['HandTrackingError'],
                                    r'5\.10 s.*right_index_joint_3.*目标 12\.40°.*实测 0\.00°.*偏差 -12\.40°'):
            self.api['hand_command'](hand, target, target, True, stopped, 0.,
                                     elapsed=5.1, stage='Joint approach')
        hand.move_joints.assert_not_called()

    def test_standalone_hand_probe_moves_index_and_returns_despite_small_middle_joint_offset(self):
        probe = self.api['probe_hand_from_current']
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        start = np.zeros(16)
        joint = hand.joint_names.index('right_index_joint_3')
        middle_joint = hand.joint_names.index('right_middle_joint_3')
        start[middle_joint] = np.deg2rad(-.0938)
        hand.get_joint_limits.return_value = np.deg2rad([[0., 90.]] * 16)
        hand.get_joint_positions.return_value = start

        def follow_target(q, *, use_broadcast):
            self.assertFalse(use_broadcast)
            hand.get_joint_positions.return_value = q.copy()

        hand.move_joints.side_effect = follow_target
        connect_arm = Mock(side_effect=AssertionError('Unexpected arm connection'))
        load_plan = Mock(side_effect=AssertionError('Unexpected plan load'))
        with patch.dict(probe.__globals__, connect_hand=Mock(return_value=hand),
                        connect_arm=connect_arm, load_plan=load_plan,
                        prepare_hand=Mock(return_value=[]), wait_for_hand_to_settle=Mock(return_value=start),
                        time=Mock(monotonic=Mock(return_value=0.))), redirect_stdout(StringIO()):
            probe(SimpleNamespace(hand_port='/dev/unused', hand_unicast=True, mechanical_zero=False,
                                  step_deg=5., hold_s=0.))
        positions = np.stack([call.args[0] for call in hand.move_joints.call_args_list])
        self.assertAlmostEqual(np.rad2deg(positions[:, joint].max()), 5.)
        np.testing.assert_allclose(np.delete(positions, joint, axis=1), 0.)
        np.testing.assert_allclose(positions[-1], 0.)
        hand.mechanical_zero.assert_not_called()
        connect_arm.assert_not_called()
        load_plan.assert_not_called()

    def test_standalone_hand_probe_homes_before_enabling_and_moving(self):
        probe = self.api['probe_hand_from_current']
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        joint = hand.joint_names.index('right_index_joint_3')
        hand.get_joint_limits.return_value = np.deg2rad([[0., 90.]] * 16)
        hand.get_motor_statuses.side_effect = [
            {i: dict(fsm_state=state, error_code=0) for i in range(1, 17)} for state in (2, 7)
        ]
        hand.get_joint_positions.return_value = np.zeros(16)

        def follow_target(q, *, use_broadcast):
            hand.get_joint_positions.return_value = q.copy()

        hand.move_joints.side_effect = follow_target
        elapsed = 0.
        long_wait_angles = []

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds
            if seconds == 3.:
                long_wait_angles.append(np.rad2deg(hand.get_joint_positions.return_value[joint]))

        clock = SimpleNamespace(sleep=advance, monotonic=lambda: elapsed)
        with patch.dict(probe.__globals__, GaiaHand=Mock(return_value=hand), time=clock), \
             redirect_stdout(StringIO()):
            probe(SimpleNamespace(hand_port='/dev/unused', hand_unicast=False, mechanical_zero=True,
                                  step_deg=15., hold_s=3.))

        calls = [call[0] for call in hand.method_calls]
        hand.mechanical_zero.assert_called_once()
        self.assertLess(calls.index('mechanical_zero'), calls.index('get_joint_positions'))
        self.assertLess(calls.index('get_joint_positions'), calls.index('enable_broadcast'))
        self.assertLess(calls.index('enable_broadcast'), calls.index('move_joints'))
        positions = np.stack([call.args[0] for call in hand.move_joints.call_args_list])
        self.assertAlmostEqual(np.rad2deg(positions[:, joint].max()), 15.)
        self.assertLessEqual(np.max(np.abs(np.diff(np.rad2deg(positions[:, joint])))), .5 + 1e-9)
        np.testing.assert_allclose(long_wait_angles, [0., 15.])
        np.testing.assert_allclose(hand.get_joint_positions.return_value, 0.)

    def test_hand_probe_allows_feedback_to_reach_target_after_first_read(self):
        move_probe = self.api['move_hand_probe']
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        start, target = np.zeros(16), np.zeros(16)
        joint = hand.joint_names.index('right_index_joint_3')
        target[joint] = np.deg2rad(5.)
        hand.get_joint_positions.side_effect = [start, target, start]
        clock = Mock(monotonic=Mock(side_effect=[0., .5, 1.]))
        with patch.dict(move_probe.__globals__, time=clock), redirect_stdout(StringIO()):
            move_probe(hand, start, target, joint, use_broadcast=True)
        np.testing.assert_allclose(hand.move_joints.call_args.args[0], start)

    def test_hand_probe_publishes_measured_angles_during_motion(self):
        move_probe = self.api['move_hand_probe']
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        start, target = np.zeros(16), np.zeros(16)
        joint = hand.joint_names.index('right_index_joint_3')
        target[joint] = np.deg2rad(5.)
        hand.get_joint_positions.return_value = start

        def follow_with_offset(q, *, use_broadcast):
            measured = q.copy()
            measured[joint] = max(0., q[joint] - np.deg2rad(.2))
            hand.get_joint_positions.return_value = measured

        hand.move_joints.side_effect = follow_with_offset
        elapsed = 0.

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        feedback = Mock()
        clock = SimpleNamespace(sleep=advance, monotonic=lambda: elapsed)
        with patch.dict(move_probe.__globals__, time=clock), redirect_stdout(StringIO()):
            move_probe(hand, start, target, joint, use_broadcast=True, observe=feedback)
        trace = [np.rad2deg(call.args[0][joint]) for call in feedback.call_args_list]
        self.assertGreaterEqual(len(trace), 20)
        self.assertAlmostEqual(trace[0], .3)
        self.assertAlmostEqual(max(trace), 4.8)
        self.assertAlmostEqual(trace[-1], 0.)

    def test_hand_probe_reports_joint_with_largest_error_and_does_not_return(self):
        move_probe = self.api['move_hand_probe']
        hand = Mock()
        hand.joint_names = self.api['GaiaHand']('/dev/unused').joint_names
        start, target = np.zeros(16), np.zeros(16)
        joint = hand.joint_names.index('right_index_joint_3')
        target[joint] = np.deg2rad(5.)
        actual = target.copy()
        actual[hand.joint_names.index('right_middle_joint_3')] = np.deg2rad(3.)
        hand.get_joint_positions.return_value = actual
        clock = Mock(monotonic=Mock(side_effect=[0., 2.]))
        with patch.dict(move_probe.__globals__, time=clock), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, r'去程.*right_middle_joint_3.*目标 0\.00°.*实测 3\.00°'):
                move_probe(hand, start, target, joint, use_broadcast=True)
        np.testing.assert_allclose(hand.move_joints.call_args.args[0], target)

    def test_completed_replay_requests_graceful_stop(self):
        arm, hand = Mock(), Mock()
        arm.get_joint.return_value = np.zeros(6)
        hand.get_joint_positions.return_value = np.zeros(16)
        action = dict(time_s=np.array([0.]), qpos=np.zeros((1, 22)))
        follow = self.api['follow']
        with redirect_stdout(StringIO()):
            follow(arm, hand, {}, action, (np.arange(6), np.arange(6, 22)), 8089)
        arm.start_servo.assert_called_once_with(period=.005, realtime=True, feedback_port=8089)
        arm.end_servo.assert_called_once_with(graceful=True)

    def test_direct_replay_reads_arm_joints_before_sending_and_after_stop(self):
        arm, hand = Mock(), Mock()
        arm.get_joint.return_value = np.zeros(6)
        hand.get_joint_positions.return_value = np.zeros(16)
        action = dict(time_s=np.array([0.]), qpos=np.zeros((1, 22)))
        follow = self.api['follow']
        with redirect_stdout(StringIO()):
            follow(arm, hand, {}, action, (np.arange(6), np.arange(6, 22)), 8089,
                   command_only=True)
        arm.start_servo.assert_called_once_with(period=.005, command_only=True)
        arm.end_servo.assert_called_once_with(graceful=True)
        calls = [call[0] for call in arm.method_calls]
        self.assertEqual(calls, ['start_servo', 'get_joint', 'servo_joint', 'end_servo', 'get_joint'])

    def test_timing_report_identifies_sdk_overlap_and_failed_frame(self):
        report = self.api['report_servo_timing']
        prior = dict(frame=0, plan_s=0., scheduled=1., wake=1., send_mark=1.001, sdk_start=1.001,
                     sdk_end=1.009, cycle_end=1.009)
        failed = dict(frame=1, plan_s=.005, scheduled=1.005, wake=1.009,
                      hand_check_end=1.0102, arm_feedback_end=1.011,
                      servo_begin=1.011, first_check=1.012)
        output = StringIO()
        with redirect_stdout(output):
            report([prior, failed])
        self.assertIn('SDK 发送 8.000 ms', output.getvalue())
        self.assertIn('检查机械手任务 1.200 ms', output.getvalue())
        self.assertIn('指令间隔 11.000 ms', output.getvalue())
        self.assertIn('上一帧 SDK 调用跨过本帧计划时刻 4.000 ms', output.getvalue())

    def test_saved_start_round_trip_and_initialized_readback(self):
        save_start = self.api['save_start']
        initialize = self.api['initialize']
        target = (.1, .1, .1, .1, .1, .1)
        arm = Mock()
        arm.is_idle.return_value = True
        arm.is_enabled.return_value = True
        arm.get_joint.return_value = target
        with TemporaryDirectory() as tmp, patch.dict(
                initialize.__globals__, connect_arm=Mock(return_value=arm)):
            args = SimpleNamespace(start_pose=Path(tmp) / 'start.json', robot_host='192.0.2.1',
                                   robot_port=8080, tool='Arm_Tip')
            save_start(args)
            arm.get_joint.return_value = np.zeros(6)
            arm.move_joint.side_effect = lambda *a, **kw: setattr(arm.get_joint, 'return_value', target)
            initialize(args)
            np.testing.assert_allclose(arm.move_joint.call_args.args[0], target)
            self.assertEqual(arm.move_joint.call_args.kwargs, {'move_velocity': 10})
            initialize(args)
            arm.move_joint.assert_called_once()
            with self.assertRaises(FileExistsError):
                save_start(args)

    def test_initialize_refuses_controller_with_active_trajectory(self):
        initialize = self.api['initialize']
        arm = Mock()
        arm.is_idle.return_value = False
        args = SimpleNamespace(start_pose=Path('unused'), robot_host='192.0.2.1',
                               robot_port=8080, tool='Arm_Tip')
        with patch.dict(initialize.__globals__, connect_arm=Mock(return_value=arm),
                        load_start_pose=Mock(return_value=np.zeros(6))):
            with self.assertRaisesRegex(ValueError, '活动轨迹'):
                initialize(args)
        arm.move_joint.assert_not_called()

    def test_fixed_start_error_reports_the_axis_and_measured_difference(self):
        target = np.zeros(6)
        actual = np.deg2rad([0., 0., 1.25, 0., 0., 0.])
        with self.assertRaisesRegex(ValueError, r'未停在固定起点.*J3.*实测 1\.250°.*偏差 \+1\.250°'):
            self.api['check_fixed_start'](actual, target)

    def test_initialize_waits_for_busy_status_to_clear_after_movej(self):
        initialize = self.api['initialize']
        target = np.full(6, .1)
        arm = Mock()
        arm.is_enabled.return_value = True
        idle_checks = iter([True, True, False, True, True, True])
        arm.is_idle.side_effect = lambda: next(idle_checks, True)
        arm.get_joint.side_effect = [np.zeros(6), *[target] * 6]
        args = SimpleNamespace(start_pose=Path('unused'), robot_host='192.0.2.1',
                               robot_port=8080, tool='Arm_Tip')
        with patch.dict(initialize.__globals__, connect_arm=Mock(return_value=arm),
                        load_start_pose=Mock(return_value=target)):
            initialize(args)
        arm.move_joint.assert_called_once()
        arm.stop.assert_not_called()

    def test_initialize_requests_stop_on_post_move_timeout(self):
        initialize = self.api['initialize']
        target = np.full(6, .1)
        arm = Mock()
        arm.is_enabled.return_value = True
        idle_checks = iter([True, True])
        arm.is_idle.side_effect = lambda: next(idle_checks, False)
        arm.get_joint.side_effect = [np.zeros(6), target]
        clock = Mock()
        clock.monotonic.side_effect = [0., 0., .1, 3.]
        args = SimpleNamespace(start_pose=Path('unused'), robot_host='192.0.2.1',
                               robot_port=8080, tool='Arm_Tip')
        with patch.dict(initialize.__globals__, connect_arm=Mock(return_value=arm),
                        load_start_pose=Mock(return_value=target), time=clock):
            with self.assertRaisesRegex(TimeoutError, '回位后.*活动轨迹'):
                initialize(args)
        arm.move_joint.assert_called_once()
        arm.stop.assert_called_once()

    def test_hand_enable_uses_filter_then_broadcast_then_feedback(self):
        hand = Mock()
        before = {
            1: dict(fsm_state=7, error_code=0), 2: dict(fsm_state=2, error_code=0),
        }
        ready = {i: dict(fsm_state=7, error_code=0) for i in before}
        hand.get_motor_statuses.side_effect = [before, before, ready]
        prepare_hand = self.api['prepare_hand']
        with self.assertRaisesRegex(ValueError, '2'):
            prepare_hand(hand, allow_enable=False)
        hand.enable_broadcast.assert_not_called()
        with patch.dict(prepare_hand.__globals__, time=Mock()) as namespace:
            self.assertEqual(prepare_hand(hand, allow_enable=True), [2])
            self.assertEqual([c.args for c in namespace['time'].sleep.call_args_list],
                             [(.5,), (3.,)])
        self.assertEqual([call[0] for call in hand.method_calls[-6:]],
                         ['get_motor_statuses', 'set_position_filter', 'wait_commands',
                          'enable_broadcast', 'wait_commands', 'get_motor_statuses'])
        hand.set_position_filter.assert_called_once_with(3)

    def test_hand_fault_blocks_enable_and_partial_enable_is_rolled_back(self):
        hand = Mock()
        hand.get_motor_statuses.return_value = {
            1: dict(fsm_state=7, error_code=0), 2: dict(fsm_state=2, error_code=0),
            3: dict(fsm_state=2, error_code=4),
        }
        prepare_hand = self.api['prepare_hand']
        with self.assertRaisesRegex(ValueError, '故障'):
            prepare_hand(hand, allow_enable=True)
        hand.enable_broadcast.assert_not_called()
        hand.get_motor_statuses.return_value[3]['error_code'] = 0
        with patch.dict(prepare_hand.__globals__, time=Mock()):
            with self.assertRaisesRegex(RuntimeError, '未就绪'):
                prepare_hand(hand, allow_enable=True)
        self.assertEqual([call.args for call in hand.enable_motor.call_args_list],
                         [(3, False), (2, False)])

    def test_home_hand_only_sends_mechanical_zero(self):
        home_hand = self.api['home_hand']
        hand = Mock()
        with patch.dict(home_hand.__globals__, GaiaHand=Mock(return_value=hand), time=Mock()):
            home_hand(SimpleNamespace(hand_port='/dev/ttyACM0', home_wait=10.))
        self.assertEqual([call[0] for call in hand.method_calls],
                         ['connect', 'mechanical_zero', 'disconnect'])

    def test_initialize_hand_checks_feedback_and_releases_serial(self):
        initialize_hand = self.api['initialize_hand']
        hand = Mock()
        before = {
            i: dict(fsm_state=2 if i == 16 else 7, error_code=0) for i in range(1, 17)
        }
        ready = {i: dict(fsm_state=7, error_code=0) for i in before}
        hand.get_motor_statuses.side_effect = [before, ready]
        hand.get_joint_positions.side_effect = [
            self.api['HandError']('SDK 返回 None'),
            np.zeros(16), *[np.full(16, .08)] * 6
        ]
        clock = Mock()
        elapsed = 0.

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds

        clock.sleep.side_effect = advance
        clock.monotonic.side_effect = lambda: elapsed
        with patch.dict(initialize_hand.__globals__, GaiaHand=Mock(return_value=hand),
                        connect_arm=Mock(side_effect=AssertionError('Unexpected arm connection')),
                        time=clock):
            initialize_hand(SimpleNamespace(hand_port='/dev/ttyACM0', home_wait=10.,
                                            home_settle_timeout=10., enable_only=False))
        clock.sleep.assert_any_call(10.)
        self.assertEqual([call[0] for call in hand.method_calls],
                         ['connect', 'mechanical_zero', *['get_joint_positions']*5,
                          'get_motor_statuses', 'set_position_filter', 'wait_commands',
                          'enable_broadcast', 'wait_commands', 'get_motor_statuses',
                          *['get_joint_positions']*3, 'disconnect'])
        hand.enable_broadcast.assert_called_once()

    def test_initialize_hand_moving_feedback_times_out_without_enabling(self):
        initialize_hand = self.api['initialize_hand']
        hand = Mock()
        hand.get_joint_positions.side_effect = [np.zeros(16), np.full(16, .1), np.full(16, .2)]
        clock = Mock()
        clock.monotonic.side_effect = [0., 0., .01, .16, .17, .32, .33, .5]
        with patch.dict(initialize_hand.__globals__, GaiaHand=Mock(return_value=hand), time=clock):
            with self.assertRaisesRegex(TimeoutError, '停稳'):
                initialize_hand(SimpleNamespace(hand_port='/dev/ttyACM0', home_wait=10.,
                                                home_settle_timeout=.5, enable_only=False))
        hand.mechanical_zero.assert_called_once()
        hand.enable_motor.assert_not_called()
        hand.disconnect.assert_called_once()

    def test_hand_enable_only_rolls_back_if_position_feedback_remains_missing(self):
        initialize_hand = self.api['initialize_hand']
        hand = Mock()
        before = {
            i: dict(fsm_state=2 if i == 16 else 7, error_code=0) for i in range(1, 17)
        }
        ready = {i: dict(fsm_state=7, error_code=0) for i in before}
        hand.get_motor_statuses.side_effect = [before, ready]
        hand.get_joint_positions.side_effect = self.api['HandError']('SDK 返回 None')
        clock = Mock()
        clock.monotonic.side_effect = [0., 0., .15, .3, .5]
        with patch.dict(initialize_hand.__globals__, GaiaHand=Mock(return_value=hand), time=clock):
            with self.assertRaisesRegex(TimeoutError, 'SDK 返回 None'):
                initialize_hand(SimpleNamespace(hand_port='/dev/ttyACM0', home_wait=10.,
                                                home_settle_timeout=.5, enable_only=True))
        hand.mechanical_zero.assert_not_called()
        hand.enable_broadcast.assert_called_once()
        hand.enable_motor.assert_called_once_with(16, False)

    def test_shutdown_hand_disables_only_after_software_zero_feedback(self):
        shutdown_hand = self.api['shutdown_hand']
        hand = Mock()
        hand.get_motor_statuses.return_value = {
            i: dict(fsm_state=7, error_code=0) for i in range(1, 17)
        }
        hand.get_joint_positions.side_effect = [np.ones(16), np.zeros(16), np.zeros(16)]
        clock = Mock()
        clock.monotonic.side_effect = [0., 0., .15, .3]
        with patch.dict(shutdown_hand.__globals__, GaiaHand=Mock(return_value=hand), time=clock):
            shutdown_hand(SimpleNamespace(hand_port='/dev/ttyACM0', zero_timeout=1.))
        self.assertEqual([call[0] for call in hand.method_calls],
                         ['connect', 'get_motor_statuses', 'software_zero',
                          'get_joint_positions', 'get_joint_positions', 'get_joint_positions',
                          'disable', 'disconnect'])

    def test_shutdown_hand_does_not_disable_on_software_zero_timeout(self):
        shutdown_hand = self.api['shutdown_hand']
        hand = Mock()
        hand.get_motor_statuses.return_value = {1: dict(fsm_state=7, error_code=0)}
        hand.get_joint_positions.return_value = np.ones(16)
        clock = Mock()
        clock.monotonic.side_effect = [0., .2, 1.]
        with patch.dict(shutdown_hand.__globals__, GaiaHand=Mock(return_value=hand), time=clock):
            with self.assertRaisesRegex(TimeoutError, '软件零位'):
                shutdown_hand(SimpleNamespace(hand_port='/dev/ttyACM0', zero_timeout=1.))
        hand.disable.assert_not_called()
        hand.disconnect.assert_called_once()


if __name__ == '__main__':
    unittest.main()
