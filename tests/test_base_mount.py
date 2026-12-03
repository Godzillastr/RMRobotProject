"""Check geometry and CLI behavior without connecting motion capture or a robot."""

import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/calculate_base_mount.py'
POINTS_MM = [[150, 50, 200], [100, 55, 250], [50, 48, 200]]


class BaseMountTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), '缺少底座安装坐标计算程序')
        self.calculate = runpy.run_path(str(SCRIPT))['calculate_mount']

    def test_xz_circle_and_installation_height_ignore_marker_heights(self):
        result = self.calculate(POINTS_MM)
        np.testing.assert_allclose(result['base_origin_mocap_mm'], [100, -10, 200])
        self.assertAlmostEqual(result['circle_radius_mm'], 50)
        self.assertLess(result['circle_max_error_mm'], 1e-9)
        self.assertEqual(result['orientation_status'], 'unknown')
        self.assertNotIn('T_base_mocap', result)

    def test_explicit_zero_heading_maps_origin_and_axis_points(self):
        result = self.calculate(POINTS_MM, base_x_yaw_deg=0)
        transform = np.array(result['T_base_mocap'])
        # Origin, base +X, base +Y and base +Z, all expressed in mocap metres.
        points = np.array([[.1, -.01, .2, 1], [.15, -.01, .2, 1],
                           [.1, -.01, .15, 1], [.1, .04, .2, 1]])
        expected = [[0, 0, 0, 1], [.05, 0, 0, 1],
                    [0, .05, 0, 1], [0, 0, .05, 1]]
        np.testing.assert_allclose(points @ transform.T, expected, atol=1e-12)
        np.testing.assert_allclose(transform @ result['T_mocap_base'], np.eye(4), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1)

    def test_positive_ninety_heading_places_base_x_towards_mocap_minus_z(self):
        result = self.calculate(POINTS_MM, base_x_yaw_deg=90)
        transform = np.array(result['T_base_mocap'])
        np.testing.assert_allclose(transform @ [.1, -.01, .15, 1],
                                   [.05, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(transform @ [.05, -.01, .2, 1],
                                   [0, .05, 0, 1], atol=1e-12)

    def test_input_unit_conversion_and_explicit_installation_height(self):
        for unit, factor in [('mm', 1), ('cm', .1), ('m', .001)]:
            with self.subTest(unit=unit):
                result = self.calculate(np.array(POINTS_MM) * factor, unit=unit,
                                        base_y_mm=-12.5)
                np.testing.assert_allclose(result['base_origin_mocap_mm'], [100, -12.5, 200])
                np.testing.assert_allclose(result['base_origin_mocap_m'], [.1, -.0125, .2])
                self.assertAlmostEqual(result['circle_radius_mm'], 50)

    def test_large_world_offset_does_not_corrupt_small_circle(self):
        points = np.array(POINTS_MM, dtype=float) + [1e7, 0, -2e7]
        result = self.calculate(points)
        np.testing.assert_allclose(result['base_origin_mocap_mm'],
                                   [10000100, -10, -19999800], rtol=0, atol=1e-6)
        self.assertAlmostEqual(result['circle_radius_mm'], 50)

    def test_redundant_noisy_points_report_nonzero_residual(self):
        points = POINTS_MM + [[100, 40, 149]]
        result = self.calculate(points)
        self.assertGreater(result['circle_rms_error_mm'], .1)
        self.assertLess(result['circle_max_error_mm'], 1)
        np.testing.assert_allclose(np.array(result['base_origin_mocap_mm'])[[0, 2]],
                                   [100, 200], atol=.6)

    def test_rejects_degenerate_or_nonfinite_points(self):
        cases = [[], [[0, 0, 0], [1, 0, 0]],
                 [[0, 0, 0], [1, 1, 0], [2, 2, 0]],
                 [[0, 1, 0], [0, 2, 0], [0, 3, 0]],
                 [[0, 0, 0], [1, 0, 1e-8], [2, 0, 0]],
                 [[0, 0, 0], [1, 0, 1], [float('nan'), 0, 2]],
                 [[0, 0], [1, 1], [2, 0]]]
        for points in cases:
            with self.subTest(points=points), self.assertRaises(ValueError):
                self.calculate(points)

    def test_rejects_bad_units_or_nonfinite_installation_parameters(self):
        for options in [{'unit': 'inch'}, {'base_y_mm': float('inf')},
                        {'base_x_yaw_deg': float('nan')}]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.calculate(POINTS_MM, **options)

    def test_cli_json_export_does_not_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'mount.json'
            command = [sys.executable, str(SCRIPT)]
            for point in POINTS_MM:
                command += ['--point', *map(str, point)]
            command += ['--base-x-yaw-deg', '0', '--output', str(output)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            result = json.loads(first.stdout)
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertIn('T_base_mocap', result)
            before = output.read_bytes()
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_bytes(), before)

    def test_live_cli_uses_received_points_and_reports_frame_inventory(self):
        # Replace the network boundary only; use the real CLI and geometry.
        received = {'frame_number': 123, 'markers': [{'id': i} for i in (7, 8, 9)]}
        transport = ModuleType('base_mount_mocap')
        transport.read_live_points = lambda **kwargs: (POINTS_MM, received)
        main = runpy.run_path(str(SCRIPT))['main']
        output = io.StringIO()
        with patch.dict(sys.modules, base_mount_mocap=transport), redirect_stdout(output):
            self.assertEqual(main(['--live', '--base-y-mm', '-10']), 0)
        result = json.loads(output.getvalue())
        np.testing.assert_allclose(result['base_origin_mocap_mm'], [100, -10, 200])
        self.assertEqual(result['mocap_capture']['frame_number'], 123)
        self.assertEqual(result['input_points'], POINTS_MM)


if __name__ == '__main__':
    unittest.main()
