"""Saved-trajectory entry point; all physical execution is replaced at its boundary."""

from contextlib import redirect_stdout
import hashlib
import importlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np


class SavedTrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        assert (scripts / 'execute_rm65_gaia_saved_trajectory.py').is_file(), '缺少固定轨迹执行入口'
        sys.path.insert(0, str(scripts))
        cls.entry = importlib.import_module('execute_rm65_gaia_saved_trajectory')

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'saved.npz'
        self.workflow = self.entry.workflow
        model = self.workflow.load_model()
        q = np.tile(model.jnt_range.mean(axis=1), (61, 1))
        self.data = dict(
            time_s=np.arange(61) * .005, qpos=q,
            stage=np.repeat(['Joint approach', 'Hand close', 'Recorded trajectory'], [20, 20, 21]),
            object_pos=np.zeros((61, 3)), object_rot=np.tile(np.eye(3), (61, 1, 1)),
            marker_pos=np.zeros((61, 5, 3)),
            joint_names=np.array([model.joint(i).name for i in range(model.njnt)]),
            config=np.array(json.dumps(dict(
                model_sha256=self.workflow.file_digest(self.workflow.replay.MODEL),
                robot_host='192.0.2.1', robot_port=8080, tool='Arm_Tip', hand_port='test-only'))))
        np.savez(self.path, **self.data)
        self.addCleanup(patch.stopall)
        patch.object(self.entry, 'PLAN_FILE', self.path).start()

    def test_check_only_reads_saved_samples_without_device_access(self):
        before = hashlib.sha256(self.path.read_bytes()).digest()
        output = StringIO()
        with patch.object(self.workflow, 'devices', side_effect=AssertionError('设备访问')), \
                patch.object(self.workflow, 'run_standalone', side_effect=AssertionError('执行入口')), \
                redirect_stdout(output):
            self.assertEqual(self.entry.main(['--check-only']), 0)
        self.assertIn('0.30 s', output.getvalue())
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).digest(), before)

    def test_execution_dispatches_original_file_once_with_notebook_options(self):
        deliveries = []

        def execute(args, *, check_target=True):
            with np.load(args.file, allow_pickle=False) as saved:
                deliveries.append((saved['time_s'].copy(), saved['qpos'].copy(),
                                   args.command_only, args.enable_hand, args.hand_unicast,
                                   args.feedback_port, check_target))

        def run(action, args):
            action(args)
            return 0

        with patch.object(self.workflow, 'execute', execute), \
                patch.object(self.workflow, 'run_standalone', run), \
                patch.object(self.workflow, 'plan', side_effect=AssertionError('不允许重新规划')), \
                redirect_stdout(StringIO()):
            self.assertEqual(self.entry.main([]), 0)
        self.assertEqual(len(deliveries), 1)
        times, qpos, *options = deliveries[0]
        np.testing.assert_array_equal(times, self.data['time_s'])
        np.testing.assert_array_equal(qpos, self.data['qpos'])
        self.assertEqual(options, [True, True, False, 8089, False])

    def test_saved_replay_runs_without_mocap_or_calibration_and_keeps_start_checks(self):
        model = self.workflow.load_model()
        arm_columns = self.workflow.addresses(model, self.workflow.ARM_NAMES)
        hand_names = self.workflow.GaiaHand('test-only').joint_names
        hand_columns = self.workflow.addresses(model, hand_names)
        arm, hand = Mock(), Mock()
        arm.is_enabled.return_value = True
        arm.get_joint.return_value = self.data['qpos'][0, arm_columns].copy()
        hand.joint_names = hand_names
        hand.get_joint_positions.return_value = self.data['qpos'][0, hand_columns].copy()
        hand.get_joint_limits.return_value = model.jnt_range[
            self.workflow.replay.joint_info(model, hand_names)]
        delivered = []

        def follow(arm_device, hand_device, config, action, columns, feedback_port, **options):
            delivered.append((action['time_s'].copy(), action['qpos'].copy()))

        with patch.object(self.workflow, 'devices', return_value=(arm, hand)), \
                patch.object(self.workflow, 'load_calibration', side_effect=AssertionError('读取动捕标定')), \
                patch.object(self.workflow, 'mocap_reader', side_effect=AssertionError('连接动捕')), \
                patch.object(self.workflow, 'prepare_hand'), \
                patch.object(self.workflow, 'follow_prepared', follow), \
                patch.object(self.workflow, 'run_standalone', lambda action, args: action(args) or 0), \
                redirect_stdout(StringIO()):
            self.assertEqual(self.entry.main([]), 0)
            self.assertEqual(len(delivered), 1)
            np.testing.assert_array_equal(delivered[0][0], self.data['time_s'])
            np.testing.assert_array_equal(delivered[0][1], self.data['qpos'])
            arm.get_joint.return_value[0] += .1
            with self.assertRaisesRegex(ValueError, 'RM65'):
                self.entry.main([])
            arm.get_joint.return_value[0] -= .1
            hand.get_joint_positions.return_value[0] += .1
            with self.assertRaisesRegex(ValueError, 'GaiaHand'):
                self.entry.main([])
            self.assertEqual(len(delivered), 1)

    def test_invalid_joint_is_rejected_before_dispatch(self):
        self.data['qpos'][0, 0] = 100.
        np.savez(self.path, **self.data)
        with patch.object(self.workflow, 'run_standalone', side_effect=AssertionError('执行入口')):
            with self.assertRaisesRegex(ValueError, '模型轨迹'):
                self.entry.main([])

    def test_legacy_preparation_conversion_is_rejected(self):
        self.data['stage'][:40] = 'Joint approach'
        np.savez(self.path, **self.data)
        with patch.object(self.workflow, 'run_standalone', side_effect=AssertionError('执行入口')):
            with self.assertRaisesRegex(ValueError, '改写'):
                self.entry.main([])


if __name__ == '__main__':
    unittest.main()
