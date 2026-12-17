"""Exercise the six-step replay notebook without hardware, subprocesses or a viewer."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import replay_rm65_gaia_hardware as replay
from workflow.tools.replay_notebook import plan_id


class ReplayNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((ROOT / 'workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb').read_text())
        cls.cells = {c['id']: compile(''.join(c['source']), c['id'], 'exec')
                     for c in notebook['cells'] if c['cell_type'] == 'code'}

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.plan = Path(folder.name) / 'test.npz'
        self.plan.write_bytes(b'planned')
        self.run = Mock()
        self.ns = dict(PLAN=self.plan, PREVIEWED=None, plan_id=plan_id, run_replay=self.run,
                       PREPARATION_SPEED=1., PREVIEW_SPEED=1., input=Mock(return_value='确认执行'))

    def cell(self, name):
        with redirect_stdout(StringIO()):
            exec(self.cells['replay-'+name], self.ns)

    def test_step_two_update_preserves_previous_pose_and_reuses_it_by_default(self):
        self.ns.update(ROOT=self.plan.parent, Path=Path, json=json)
        self.cell('settings')
        path = self.ns['HAND_INIT_POSE_FILE']
        self.ns['HAND_PORT'] = str(self.plan)
        book = json.loads((ROOT / 'workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb').read_text())
        move = next(''.join(c['source']) for c in book['cells'] if c['id']=='replay-return-init')
        with redirect_stdout(StringIO()):
            exec(move.replace('MOVE_TO_HAND_INIT_POSE = True', 'MOVE_TO_HAND_INIT_POSE = False'), self.ns)
        self.run.assert_not_called()
        for name in ('save-init', 'home', 'enable'):
            with self.assertRaises(FileNotFoundError):
                self.cell(name)
        self.run.assert_not_called()
        source = next(''.join(c['source']) for c in book['cells'] if c['id']=='replay-save-init')
        update = source.replace('UPDATE_HAND_INIT_POSE = False', 'UPDATE_HAND_INIT_POSE = True')
        def capture(command, flag, target, *options):
            self.assertEqual((command, flag), ('save-start', '--start-pose'))
            target.write_text(json.dumps(dict(joint_rad=[self.run.call_count]*6)))
        self.run.side_effect = capture
        with redirect_stdout(StringIO()):
            exec(update, self.ns)
            first = path.read_bytes()
            self.cell('save-init')
            self.assertEqual(self.run.call_count, 1)
            exec(update, self.ns)
            self.assertEqual(path.with_suffix('.json.bak').read_bytes(), first)
            second = path.read_bytes()
            self.assertNotEqual(second, first)
            self.run.side_effect = RuntimeError('设备读取失败')
            with self.assertRaises(RuntimeError):
                exec(update, self.ns)
            self.assertEqual(path.read_bytes(), second)
        self.run.side_effect = None
        self.ns['input'].assert_not_called()
        with redirect_stdout(StringIO()):
            exec(move.replace('MOVE_TO_HAND_INIT_POSE = False', 'MOVE_TO_HAND_INIT_POSE = True'), self.ns)
        self.ns['input'].assert_not_called()
        self.assertEqual(self.run.call_args.args[:3], ('initialize', '--start-pose', path))
        self.ns['input'].return_value = '确认'
        for name in ('home', 'enable'):
            self.ns['input'].reset_mock()
            self.cell(name)
            if name == 'enable':
                self.ns['input'].assert_not_called()
                self.assertIn('--enable-only', self.run.call_args.args)
            args = self.run.call_args.args
            self.assertEqual(args[args.index('--hand-init-pose')+1], path)

    def test_guarded_replay_does_not_reenable_hand_away_from_init_pose(self):
        self.cell('preview')
        self.cell('execute')
        self.assertNotIn('--enable-hand', self.run.call_args.args)

    def test_pose_mismatch_blocks_home_and_enable_before_contacting_hand(self):
        args = SimpleNamespace(hand_init_pose=self.plan, robot_host='robot', robot_port=8080,
                               tool='Arm_Tip', hand_port='test', home_wait=10.,
                               home_settle_timeout=10., enable_only=True)
        arm = Mock()
        arm.is_idle.return_value = True
        arm.get_joint.return_value = np.full(6, .02)
        with patch.multiple(replay, load_start_pose=Mock(return_value=np.zeros(6)),
                            connect_arm=Mock(return_value=arm), connect_hand=Mock()):
            for operation in (replay.home_hand, replay.initialize_hand):
                with self.assertRaisesRegex(ValueError, '未停在固定起点'):
                    operation(args)
            replay.connect_hand.assert_not_called()
            self.assertTrue(replay.connect_arm.call_args.kwargs['read_only'])
            arm.move_joint.assert_not_called()
            arm.get_joint.return_value = np.zeros(6)
            with patch.object(replay, 'send_hand_home') as home, redirect_stdout(StringIO()):
                replay.home_hand(args)
                home.assert_called_once()

    def test_execution_requires_matching_preview_without_prompt(self):
        with self.assertRaises(RuntimeError):
            self.cell('execute')
        self.run.assert_not_called()
        self.cell('preview')
        self.cell('execute')
        self.ns['input'].assert_not_called()
        self.assertEqual(self.run.call_args.args[:3], ('execute', '--file', self.plan))
        with self.assertRaises(RuntimeError):
            self.cell('execute')
        self.assertEqual(self.run.call_count, 2)

    def test_changed_file_and_interrupted_preview_invalidate_approval(self):
        self.cell('preview')
        self.plan.write_bytes(b'replanned')
        with self.assertRaises(RuntimeError):
            self.cell('execute')
        self.ns['input'].assert_not_called()
        self.run.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.cell('preview')
        self.assertIsNone(self.ns['PREVIEWED'])

    def test_new_auto_calibration_blocks_execution_before_connect(self):
        config = dict(auto_calibration=True, calibration='old.json')
        with patch.multiple(replay, load_plan=Mock(return_value=(None, {}, config)),
                            latest_replay_calibration=Mock(return_value=Path('new.json')),
                            devices=Mock()):
            with self.assertRaisesRegex(ValueError, '重新规划'):
                replay.execute(SimpleNamespace(file=self.plan))
            replay.devices.assert_not_called()

    def test_current_start_requires_idle_and_stable_feedback(self):
        arm = Mock()
        arm.is_idle.return_value = False
        with self.assertRaisesRegex(ValueError, '活动轨迹'):
            replay.stationary_joint(arm)
        arm.is_idle.return_value = True
        arm.get_joint.side_effect = [np.zeros(6), np.full(6, .01)]
        with self.assertRaisesRegex(ValueError, '停稳'):
            replay.stationary_joint(arm)

    def test_check_reads_all_devices_even_if_hand_is_unavailable(self):
        args = SimpleNamespace(recording='sample', start=1, end=2, skeleton_reference_plan='ref',
                               calibration=None, offline=False, robot_host='robot', robot_port=1,
                               tool='Arm_Tip', hand_port='missing', mocap_host='mocap', mocap_port=2)
        recording = SimpleNamespace(start=1, end=2, rigid_name='Rigid1')
        arm = Mock(spec=['is_idle', 'get_joint', 'is_enabled'])
        arm.get_joint.return_value = np.zeros(6)
        with patch.multiple(replay, load_recording=Mock(return_value=recording),
                            load_reference_solver_settings=Mock(), load_model=Mock(),
                            replay_calibration=Mock(return_value=('file', np.eye(4), 'mm')),
                            connect_arm=Mock(return_value=arm), connect_hand=Mock(side_effect=OSError('port')),
                            mocap_reader=Mock(), read_target=Mock(return_value=np.eye(4))), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'GaiaHand'):
                replay.check_devices(args)
            self.assertTrue(replay.connect_arm.call_args.kwargs['read_only'])
            replay.read_target.assert_called_once()
