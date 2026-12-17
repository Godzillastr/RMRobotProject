"""Exercise four-ball calibration and synchronous capture without devices."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'workflow/calibration/four_ball_base_calibration.ipynb'


def fixture():
    rng = np.random.default_rng(45)
    poses = np.tile(np.eye(4), (16, 1, 1))
    poses[:, :3, :3] = Rotation.from_euler('xyz', rng.uniform(-70, 70, (16, 3)), degrees=True).as_matrix()
    poses[:, :3, 3] = rng.uniform([.18, -.25, .2], [.55, .25, .6], (16, 3))
    rotation = Rotation.from_euler('xyz', [81, -12, 130], degrees=True).as_matrix()
    origin = np.array([425., 3., 398.])
    balls = np.array([[-40, -90, 18], [40, -90, 18], [35, -35, 18], [-30, -25, 18.]])
    points = np.array([(p[:3, 3]*1000 + balls @ p[:3, :3].T) @ rotation.T + origin for p in poses])
    return poses, points, rotation, origin, balls


class FourBallNotebookTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(NOTEBOOK.is_file(), '缺少四球标定 notebook')
        self.notebook = json.loads(NOTEBOOK.read_text())
        self.api = {}
        self.run_cell('four-ball-math', self.api)

    def run_cell(self, identity, namespace):
        cell = next(c for c in self.notebook['cells'] if c['id'] == identity)
        with redirect_stdout(io.StringIO()):
            exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)

    def test_recovers_full_pose_and_four_unknown_flange_points(self):
        poses, points, rotation, origin, balls = fixture()
        result = self.api['fit_four_ball_base'](poses, points, [0, 0, 0])
        np.testing.assert_allclose(result['base_origin_mocap_mm'], origin, atol=1e-6)
        np.testing.assert_allclose(result['markers_in_flange_mm'], balls, atol=1e-6)
        np.testing.assert_allclose(np.array(result['T_mocap_base'])[:3, :3], rotation, atol=1e-8)
        np.testing.assert_allclose(np.array(result['T_base_mocap']) @ result['T_mocap_base'], np.eye(4), atol=1e-8)
        self.assertEqual(np.array(result['residuals_mm']).shape, (16, 4))

    def test_noise_is_not_absorbed_into_prior_origin(self):
        poses, points, _, origin, balls = fixture()
        points += np.random.default_rng(9).normal(0, .15, points.shape)
        result = self.api['fit_four_ball_base'](poses, points, [412.875, -10, 424.833])
        np.testing.assert_allclose(result['base_origin_mocap_mm'], origin, atol=.5)
        np.testing.assert_allclose(result['markers_in_flange_mm'], balls, atol=.5)
        self.assertGreater(result['rms_error_mm'], .1)
        self.assertLess(result['rms_error_mm'], .5)

    def test_rejects_underconstrained_pose_sets(self):
        poses, _, rotation, origin, balls = fixture()
        for angles in (np.zeros(16), np.linspace(-70, 70, 16)):
            poses[:, :3, :3] = Rotation.from_euler('z', angles, degrees=True).as_matrix()
            points = np.array([(p[:3, 3]*1000 + balls @ p[:3, :3].T) @ rotation.T + origin for p in poses])
            with self.assertRaises(ValueError):
                self.api['fit_four_ball_base'](poses, points, [0, 0, 0])

    def test_rejects_nonplanar_overlapping_swapped_or_invalid_points(self):
        poses, points, rotation, origin, balls = fixture()
        bad_cases = [points[:5], points * np.nan]
        swapped = points.copy(); swapped[4, [0, 1]] = swapped[4, [1, 0]]
        bad_cases.append(swapped)
        for local in (balls + [[0, 0, 20], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                      np.zeros((4, 3))):
            bad_cases.append(np.array([(p[:3, 3]*1000 + local @ p[:3, :3].T) @ rotation.T + origin for p in poses]))
        for bad in bad_cases:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                self.api['fit_four_ball_base'](poses[:len(bad)], bad, [0, 0, 0])

    def test_collinear_balls_on_narrow_face_still_recover_base_with_multiple_poses(self):
        poses, _, rotation, origin, _ = fixture()
        # Four centers in a single row on a 61 x 10 mm face, with a 6 mm
        # outward stand-off. The mount axes here are an independent fixture.
        balls = np.array([[-126., -24., 5.], [-126., -8., 5.],
                          [-126., 8., 5.], [-126., 24., 5.]])
        points = np.array([(p[:3, 3]*1000 + balls @ p[:3, :3].T) @ rotation.T + origin for p in poses])
        result = self.api['fit_four_ball_base'](poses, points, [0, 0, 0])
        np.testing.assert_allclose(result['base_origin_mocap_mm'], origin, atol=1e-6)
        np.testing.assert_allclose(result['markers_in_flange_mm'], balls, atol=1e-6)
        self.assertFalse(result['plane_in_flange']['normal_identifiable'])
        self.assertIsNone(result['plane_in_flange']['normal'])

    def test_a05_diagnostics_separate_sphere_centers_from_surface(self):
        transform = np.array([[0., 0., 1., .001], [1., 0., 0., .002],
                              [0., 1., 0., .010], [0., 0., 0., 1.]])
        # Independently calculated: flange XYZ = [plate Z+1, plate X+2, plate Y+10] mm.
        balls = [[-125., -22., 5.], [-125., -6., 5.], [-125., 10., 5.], [-125., 26., 5.]]
        diagnostics = self.api['inspect_a05_mounting'](balls, transform, center_height_mm=6.)
        np.testing.assert_allclose(diagnostics['markers_in_plate_mm'],
                                   [[-24., -5., -126.], [-8., -5., -126.],
                                    [8., -5., -126.], [24., -5., -126.]])
        np.testing.assert_allclose(diagnostics['signed_center_heights_mm'], [6.]*4)
        np.testing.assert_allclose(diagnostics['height_errors_mm'], [0.]*4)
        self.assertEqual(diagnostics['projections_within_face'], [True]*4)
        unknown = self.api['inspect_a05_mounting'](balls, transform)
        self.assertIsNone(unknown['height_errors_mm'])
        outside = np.array(balls); outside[0, 1] = -38.
        self.assertFalse(self.api['inspect_a05_mounting'](outside, transform)['projections_within_face'][0])

    def demo_namespace(self, folder):
        ns = {}
        for identity in ('four-ball-config', 'four-ball-math', 'four-ball-functions'):
            self.run_cell(identity, ns)
            if identity == 'four-ball-config':
                # The saved notebook may be configured for the user's hardware.
                # Config only prepares state; acquisition starts in later cells.
                ns.update(DATA_MODE='demo', MARKER_IDS=[1, 2, 3, 4])
        ns.update(SESSION_DIR=Path(folder), PLOT_RESULTS=False)
        return ns

    def test_staged_demo_validation_and_changed_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            ns = self.demo_namespace(folder)
            for _ in range(8):
                self.run_cell('four-ball-capture', ns)
            self.assertEqual(len(list(Path(folder).glob('P*.json'))), 8)
            self.assertIsNone(ns['calibration'])
            self.run_cell('four-ball-estimate', ns)
            result = ns['calibration']
            np.testing.assert_allclose(result['base_origin_mocap_mm'], [419, -4, 416], atol=1e-6)
            geometry = result['mounting_geometry_check']
            self.assertEqual(result['mounting_surface']['face_id'], 'A05')
            self.assertEqual(result['mounting_surface']['marker_geometry'], 'hemispherical')
            self.assertIsNone(geometry['expected_center_height_mm'])
            self.assertIsNone(geometry['height_errors_mm'])
            np.testing.assert_allclose(geometry['signed_center_heights_mm'], [.5]*4, atol=1e-6)
            with redirect_stdout(io.StringIO()):
                validation = ns['capture_endpoint'](9, validation=True)
            checked = ns['validate_pose'](result, ns['samples'][-1], validation)
            self.assertTrue(checked['independent_validation']['passed'])
            wrong = copy.deepcopy(validation)
            wrong['positions_mocap_mm'][0][0] += ns['MAX_FIT_ERROR_MM'] + 1.
            with self.assertRaises(ValueError):
                ns['validate_pose'](result, ns['samples'][-1], wrong)
            ns['MARKER_IDS'] = list(reversed(ns['MARKER_IDS']))
            with self.assertRaises(ValueError):
                ns['build_calibration'](ns['samples'])

    def test_export_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'result.json'
            self.api['save_calibration'](path, {'value': 1})
            with self.assertRaises(FileExistsError):
                self.api['save_calibration'](path, {'value': 2})
            self.assertEqual(json.loads(path.read_text()), {'value': 1})

    def test_hardware_drift_rejects_window_without_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            ns = self.demo_namespace(folder)
            ns.update(DATA_MODE='hardware', CAPTURE_PYTHON=Path(sys.executable), ROBOT_PYTHON=Path(sys.executable))
            ns['SESSION_SETUP'] = ns['setup_signature']()
            before = dict(joint_rad=[0.]*6, T_base_flange=np.eye(4).tolist())
            moved = np.eye(4); moved[0, 3] = .02
            readings = iter([before, dict(before, T_base_flange=moved.tolist())])
            ns['read_robot'] = lambda: next(readings)
            ns['command_output'] = lambda *args, **kwargs: '{}'
            with self.assertRaises(ValueError):
                ns['capture_endpoint'](1)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_hardware_export_includes_validation_and_blocks_stale_settings(self):
        poses, points, _, origin, _ = fixture()
        with tempfile.TemporaryDirectory() as folder:
            ns = self.demo_namespace(folder)
            ns.update(DATA_MODE='hardware', CAPTURE_PYTHON=Path(sys.executable), ROBOT_PYTHON=Path(sys.executable))
            ns['SESSION_SETUP'] = ns['setup_signature']()
            for index in range(9):
                robot = dict(joint_rad=[0.]*6, T_base_flange=poses[index].tolist())
                ns['read_robot'] = lambda: robot
                payload = dict(marker_ids=ns['MARKER_IDS'], coordinate_unit='mm', input_unit='mm',
                               positions_mocap_mm=points[index].tolist(), sample_count=30,
                               samples_mocap_mm=[points[index].tolist()]*30,
                               frame_numbers=list(range(index*30, (index+1)*30)),
                               max_deviation_mm=0., max_deviation_per_marker_mm=[0.]*4,
                               std_mocap_mm=np.zeros((4, 3)).tolist())
                ns['command_output'] = lambda *args, **kwargs: json.dumps(payload)
                if index < 8:
                    self.run_cell('four-ball-capture', ns)
                else:
                    with redirect_stdout(io.StringIO()):
                        ns['sample_c'] = ns['capture_endpoint'](9, validation=True)
            self.run_cell('four-ball-estimate', ns)
            # Estimate clears validation, so use the independently saved ninth window.
            saved = next(Path(folder).glob('V*.json'))
            ns['sample_c'] = json.loads(saved.read_text())
            ns['calibration']['independent_validation'] = {'performed': False, 'pending': True}
            with self.assertRaises(RuntimeError):
                self.run_cell('four-ball-export', ns)
            self.run_cell('four-ball-validation', ns)
            self.run_cell('four-ball-export', ns)
            exported = json.loads(next(Path(folder).glob('base_pose_calibration*.json')).read_text())
            np.testing.assert_allclose(exported['base_origin_mocap_mm'], origin, atol=1e-6)
            self.assertTrue(exported['independent_validation']['passed'])
            ns['MAX_FIT_ERROR_MM'] = 4.
            with self.assertRaises(ValueError):
                self.run_cell('four-ball-export', ns)

    def test_new_capture_clears_previous_result_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            ns = self.demo_namespace(folder)
            for _ in range(8):
                self.run_cell('four-ball-capture', ns)
            self.run_cell('four-ball-estimate', ns)
            self.run_cell('four-ball-capture', ns)
            self.assertIsNone(ns['calibration'])
            self.assertIsNone(ns['sample_c'])


class FourMarkerCaptureTests(unittest.TestCase):
    def sampler(self):
        import importlib.util
        path = ROOT / 'scripts/four_marker_mocap.py'
        self.assertTrue(path.is_file(), '缺少同帧四球采集入口')
        spec = importlib.util.spec_from_file_location('four_marker_mocap_test', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module.sample_four_marker_frames

    def frames(self):
        return [dict(frame_number=n, markers=[dict(id=i, x=i/100, y=0., z=.1) for i in ids])
                for n, ids in [(1, [1, 2, 3]), (2, [1, 2, 3, 4]), (2, [1, 2, 3, 4]),
                               (3, [1, 2, 3, 4]), (4, [1, 2, 3, 4])]]

    def test_averages_only_complete_distinct_frames_and_converts_units(self):
        result = self.sampler()(self.frames(), [4, 2, 1, 3], count=3, unit='m')
        self.assertEqual(result['frame_numbers'], [2, 3, 4])
        np.testing.assert_allclose(result['positions_mocap_mm'], [[40, 0, 100], [20, 0, 100], [10, 0, 100], [30, 0, 100]])
        self.assertEqual(np.array(result['samples_mocap_mm']).shape, (3, 4, 3))

    def test_rejects_missing_duplicates_reset_and_motion(self):
        sample = self.sampler()
        bad_cases = [self.frames()[:2], [dict(frame_number=1, markers=self.frames()[1]['markers']*2)],
                     [self.frames()[1], self.frames()[0]]]
        moving = self.frames()[1:]; moving[-1]['markers'][0]['x'] += 10
        bad_cases.append(moving)
        for frames in bad_cases:
            with self.assertRaises(ValueError):
                sample(frames, [1, 2, 3, 4], count=3)


if __name__ == '__main__':
    unittest.main()
