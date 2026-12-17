"""Validate notebook math and the staged offline workflow without hardware."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'workflow/calibration/base_heading_calibration.ipynb'


class HeadingNotebookTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(NOTEBOOK.is_file(), '缺少底座朝向标定 Notebook')
        self.notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        self.api = {}
        for cell in self.notebook['cells']:
            if 'calibration-api' in cell.get('metadata', {}).get('tags', []):
                exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), self.api)

    def test_robot_json_parser_accepts_sdk_prefix_and_rejects_incomplete_payload(self):
        payload = dict(joint_rad=[0]*6, T_base_flange=np.eye(4).tolist())
        parsed = self.api['parse_robot_stdout']('SDK version 1.0\n' + json.dumps(payload))
        self.assertEqual(parsed['joint_rad'], [0]*6)
        with self.assertRaises(ValueError):
            self.api['parse_robot_stdout']('{"joint_rad": [0]}')

    def test_export_creates_new_file_without_overwriting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'heading.json'
            poses, points, _, _, _ = self.full_pose_fixture()
            data = self.api['fit_base_pose'](poses, points, [0, 0, 0])
            self.api['save_calibration'](path, data)
            self.assertIn('T_base_mocap', json.loads(path.read_text()))
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                self.api['save_calibration'](path, data)
            self.assertEqual(path.read_bytes(), before)

    def run_cell(self, identity, namespace):
        cell = next(c for c in self.notebook['cells'] if c['id'] == identity)
        with redirect_stdout(io.StringIO()):
            exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)

    def test_capture_appends_one_file_per_run_and_only_next_cell_fits(self):
        namespace = self.demo_namespace(count=0)
        directory = namespace['SESSION_DIR']
        with patch.dict(namespace, command_output=lambda *args, **kwargs: self.fail('demo 不应调用设备进程')):
            for expected in range(1, 9):
                self.run_cell('heading-capture', namespace)
                self.assertIsNone(namespace['calibration'])
                self.assertEqual(len(list(directory.glob('P*.json'))), expected)
            self.run_cell('heading-estimate', namespace)
            np.testing.assert_allclose(namespace['calibration']['base_origin_mocap_mm'], [419, -4, 416], atol=1e-7)
            np.testing.assert_allclose(namespace['calibration']['base_rpy_mocap_deg'], [-86, 35, -7], atol=1e-7)
            self.assertEqual(namespace['calibration']['fit_point_count'], 8)
            self.run_cell('heading-capture', namespace)
            self.assertIsNone(namespace['calibration'])
            self.assertEqual(len(list(directory.glob('P*.json'))), 9)

    def demo_namespace(self, count=2):
        namespace = {'__name__': '__main__'}
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for identity in ('heading-config', 'heading-math-api', 'heading-capture-functions'):
            self.run_cell(identity, namespace)
        namespace['DATA_MODE'] = 'demo'  # The user may save the notebook in hardware mode.
        namespace['SESSION_DIR'] = Path(temp.name)
        namespace['PLOT_RESULTS'] = False
        for _ in range(count):
            self.run_cell('heading-capture', namespace)
        return namespace

    def test_mixed_ids_or_sessions_cannot_generate_calibration(self):
        namespace = self.demo_namespace()
        first, second = namespace['samples']
        for replacement in ({'marker_id': 9}, {'session_id': 'old'}, {'data_source': 'hardware'}):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                namespace['build_calibration']([first, dict(second, **replacement)])

    def test_changed_acquisition_limits_require_new_samples(self):
        for name, value in [('SAMPLE_COUNT', 60), ('MAX_MARKER_SPREAD_MM', .5)]:
            namespace = self.demo_namespace()
            namespace[name] = value
            with self.subTest(setting=name), self.assertRaises(ValueError):
                namespace['build_calibration'](namespace['samples'])

    def test_independent_pose_validation_checks_marker_prediction(self):
        namespace = self.demo_namespace(count=8)
        self.run_cell('heading-estimate', namespace)
        with redirect_stdout(io.StringIO()):
            sample = namespace['capture_endpoint'](9, validation=True)
        validate = namespace['validate_pose']
        result = validate(namespace['calibration'], namespace['samples'][-1], sample)
        self.assertTrue(result['independent_validation']['passed'])
        self.assertLess(result['independent_validation']['error_mm'], 1e-7)
        wrong_point = np.array(sample['position_mocap_mm']) + [15, 0, 0]
        with self.assertRaises(ValueError):
            validate(namespace['calibration'], namespace['samples'][-1], dict(sample, position_mocap_mm=wrong_point))

    def test_hardware_static_capture_rejects_feedback_drift_without_saving(self):
        namespace = self.demo_namespace()
        namespace['DATA_MODE'] = 'hardware'
        before = dict(joint_rad=[0]*6, T_base_flange=np.eye(4).tolist())
        end = np.eye(4); end[0, 3] = .02
        after = dict(joint_rad=[0]*6, T_base_flange=end.tolist())
        readings = iter((before, after))
        namespace['read_robot'] = lambda: next(readings)
        namespace['command_output'] = lambda *args, **kwargs: json.dumps(
            dict(position_mocap_mm=[1, 2, 3], marker_id=107449, coordinate_unit='mm', max_deviation_mm=0))
        with tempfile.TemporaryDirectory() as folder:
            namespace['SESSION_DIR'] = Path(folder)
            with self.assertRaises(ValueError):
                namespace['capture_endpoint'](1)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def full_pose_fixture(self):
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(45)
        poses = np.tile(np.eye(4), (16, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler('xyz', rng.uniform(-70, 70, (16, 3)), degrees=True).as_matrix()
        poses[:, :3, 3] = rng.uniform([.18, -.25, .2], [.55, .25, .6], (16, 3))
        rotation = Rotation.from_euler('xyz', [81, -12, 130], degrees=True).as_matrix()
        origin = np.array([425., 3., 398.])
        offset = np.array([-22., -92., 18.])
        measured = [(rotation @ (pose[:3, 3]*1000 + pose[:3, :3] @ offset)) + origin for pose in poses]
        return poses, np.array(measured), rotation, origin, offset

    def test_full_pose_refines_origin_and_recovers_unknown_marker_offset(self):
        poses, measured, rotation, origin, offset = self.full_pose_fixture()
        prior = [412.875, -10, 424.833]
        result = self.api['fit_base_pose'](poses, measured, prior)
        np.testing.assert_allclose(result['base_origin_mocap_mm'], origin, atol=1e-6)
        np.testing.assert_allclose(result['origin_correction_mocap_mm'], origin-prior, atol=1e-6)
        np.testing.assert_allclose(result['marker_in_flange_mm'], offset, atol=1e-6)
        np.testing.assert_allclose(np.asarray(result['T_mocap_base'])[:3, :3], rotation, atol=1e-8)
        inverse = np.asarray(result['T_base_mocap'])
        np.testing.assert_allclose(inverse @ [*(origin/1000), 1], [0, 0, 0, 1], atol=1e-8)
        np.testing.assert_allclose(inverse @ result['T_mocap_base'], np.eye(4), atol=1e-8)

    def test_noisy_measurements_refine_all_axes_without_pin_to_initial_origin(self):
        poses, measured, _, origin, _ = self.full_pose_fixture()
        points = measured + np.random.default_rng(79).normal(0, .2, measured.shape)
        result = self.api['fit_base_pose'](poses, points, [412.875, -10, 424.833])
        np.testing.assert_allclose(result['base_origin_mocap_mm'], origin, atol=1)
        self.assertGreater(result['rms_error_mm'], .1)
        self.assertLess(result['rms_error_mm'], .6)

    def test_fit_requires_enough_finite_pose_pairs(self):
        poses, measured, _, _, _ = self.full_pose_fixture()
        for bad_poses, bad_points in ((poses[:5], measured[:5]), (poses, measured[:-1]),
                                      (poses, measured*np.nan)):
            with self.assertRaises(ValueError):
                self.api['fit_base_pose'](bad_poses, bad_points, [412.875, -10, 424.833])

    def test_full_pose_rejects_fixed_and_single_axis_flange_rotations(self):
        from scipy.spatial.transform import Rotation
        poses, _, rotation, origin, offset = self.full_pose_fixture()
        for angles in (np.zeros(len(poses)), np.linspace(-70, 70, len(poses))):
            poses[:, :3, :3] = Rotation.from_euler('z', angles[:, None], degrees=True).as_matrix()
            measured = [(rotation @ (pose[:3, 3]*1000 + pose[:3, :3] @ offset)) + origin for pose in poses]
            with self.assertRaises(ValueError):
                self.api['fit_base_pose'](poses, measured, [412.875, -10, 424.833])


if __name__ == '__main__':
    unittest.main()
