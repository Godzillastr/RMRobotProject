"""Reference solver settings and the real Notebook planning cell, without devices."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import replay_rm65_gaia_hardware as workflow


class ReferenceSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.reference = Path(self.temp.name) / 'reference.npz'
        self.config = dict(retarget_method='skeleton', skeleton_solver_settings=dict(
            thumb_sigma_m=.007, bone_sigma_rad=.23, knot_interval_s=.08, max_nfev=17))
        self.write_reference()

    def write_reference(self):
        # Deliberately no target/qpos/model: parameters must not import an old scene.
        np.savez(self.reference, config=np.array(json.dumps(self.config)))

    def args(self):
        parser = argparse.ArgumentParser()
        workflow.add_plan_options(parser, standalone=True)
        args = parser.parse_args(['--skeleton-reference-plan', str(self.reference)])
        args.recording_inputs = None  # resolve_recording normally populates this field.
        return args

    def test_reference_weights_override_cli_defaults_and_missing_fields_are_reported(self):
        args = self.args()
        args.skeleton_knot_interval = .1
        output = StringIO()
        class StopBeforeScene(Exception):
            pass
        with patch.object(workflow, 'resolve_recording'), \
                patch.object(workflow, 'arm_settings', side_effect=StopBeforeScene), \
                redirect_stdout(output):
            with self.assertRaises(StopBeforeScene):
                workflow.plan(args)
        settings = args.skeleton_solver_settings
        self.assertEqual(settings['thumb_sigma_m'], .007)
        self.assertEqual(settings['bone_sigma_rad'], .23)
        self.assertEqual(settings['knot_interval_s'], .08)
        self.assertEqual(settings['max_nfev'], 17)
        self.assertEqual(settings['initialization_mode'], 'continuous')
        self.assertIn('lsmr_tol', output.getvalue())
        self.assertIn('initialization_mode', args.skeleton_reference['defaulted_fields'])
        self.assertEqual(args.skeleton_reference['sha256'], workflow.file_digest(self.reference))

    def test_invalid_reference_settings_fail_before_scene_or_device_access(self):
        for bad in (dict(knot_interval_s=0), dict(unknown_parameter=1)):
            with self.subTest(bad=bad):
                self.config['skeleton_solver_settings'] = bad
                self.write_reference()
                args = self.args()
                with patch.object(workflow, 'resolve_recording'), \
                        patch.object(workflow, 'arm_settings', side_effect=AssertionError('读取现场配置')):
                    with self.assertRaises(ValueError):
                        workflow.plan(args)

    def test_non_skeleton_reference_is_rejected(self):
        self.config['retarget_method'] = 'legacy'
        self.write_reference()
        args = self.args()
        with patch.object(workflow, 'resolve_recording'), \
                patch.object(workflow, 'arm_settings', side_effect=AssertionError('读取现场配置')):
            with self.assertRaisesRegex(ValueError, 'skeleton'):
                workflow.plan(args)

    def test_explicit_sequential_mode_overrides_reference_global_mode(self):
        self.config['skeleton_solver_settings']['trajectory_mode']='global'
        self.write_reference()
        args=self.args();args.skeleton_trajectory_mode='sequential'
        class StopBeforeScene(Exception):pass
        with patch.object(workflow,'resolve_recording'), \
                patch.object(workflow,'arm_settings',side_effect=StopBeforeScene),redirect_stdout(StringIO()):
            with self.assertRaises(StopBeforeScene):workflow.plan(args)
        self.assertEqual(args.skeleton_solver_settings['trajectory_mode'],'sequential')

    def test_notebook_step_three_uses_current_pose_and_new_scene_inputs(self):
        notebook = json.loads((ROOT / 'workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb').read_text())
        source = next(''.join(c['source']) for c in notebook['cells']
                      if c['cell_type'] == 'code' and "run_replay('plan'" in ''.join(c['source']))
        folder = Path(self.temp.name)
        recording = folder / 'recording.json'
        recording.write_text(json.dumps(dict(source='test-recording')))
        port = folder / 'serial'
        port.touch()
        calls = []
        from datetime import datetime
        analyzed = []
        namespace = dict(RECORDING_FILE=recording, HAND_PORT=str(port), PREVIEWED='previous',
                         show_quality=analyzed.append,
                         OUTPUT=folder, RECORD_START=37.92, RECORD_END=46.75, CALIBRATION=None,
                         ARM_OPTIONS=('--robot-host', '192.0.2.1'), MOCAP_HOST='test-scene', MOCAP_PORT=6868,
                         MIN_SLOWDOWN=1., PREPARATION_SLOWDOWN=3.,
                         NAIL_OFFSETS_MM={f: [0., 0., 0.] for f in workflow.replay.FINGERS},
                         RETARGET_METHOD='skeleton', RECORDED_SMOOTH_WINDOW=0,
                         SKELETON_TRAJECTORY_MODE='sequential',
                         MAX_RECORDED_SLOWDOWN=4.,MAX_TOTAL_SLOWDOWN=None,
                         SKELETON_REFERENCE_PLAN=self.reference, Path=Path, json=json, datetime=datetime,
                         run_replay=lambda *args: calls.append(args))
        with redirect_stdout(StringIO()):
            exec(compile(source, 'notebook-step-3', 'exec'), namespace)
        self.assertEqual(len(calls), 1)
        command, *options = map(str, calls[0])
        self.assertEqual(command, 'plan')
        self.assertIn('--skeleton-reference-plan', options)
        parser = argparse.ArgumentParser()
        workflow.add_plan_options(parser)
        workflow.add_arm_options(parser)
        args = parser.parse_args(options)
        self.assertEqual(args.skeleton_reference_plan, self.reference)
        self.assertEqual(args.skeleton_trajectory_mode,'sequential')
        self.assertEqual(args.max_recorded_slowdown,4.)
        self.assertIsNone(args.max_total_slowdown)
        self.assertEqual(args.mocap_host, 'test-scene')
        self.assertIsNone(args.start_pose)
        self.assertIsNone(args.calibration)
        self.assertIsNone(namespace['PREVIEWED'])
        self.assertEqual(analyzed, [args.file])
        self.assertNotEqual(args.file, self.reference)
        self.assertEqual(namespace['PLAN'], args.file)


if __name__ == '__main__':
    unittest.main()
