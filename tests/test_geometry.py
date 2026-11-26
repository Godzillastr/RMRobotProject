"""校验位姿矩阵和基座轴旋转约定。"""

import unittest

import numpy as np

from modules.algorithm.geometry import (
    SO3_to_euler,
    SO3_to_rotvec,
    check_SO3,
    check_SE3,
    euler_to_SO3,
    rotvec_to_SO3,
)


class GeometryTests(unittest.TestCase):
    def test_xyz_euler_applies_x_before_y(self):
        expected = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
        rotation = euler_to_SO3([90, 90, 0], degrees=True)
        np.testing.assert_allclose(rotation, expected, atol=1e-14)

    def test_degree_euler_round_trip_away_from_gimbal_lock(self):
        angle = [21, -34, 57]
        np.testing.assert_allclose(SO3_to_euler(euler_to_SO3(angle, degrees=True),
                                               degrees=True), angle)

    def test_rotvec_uses_axis_and_radian_magnitude(self):
        expected = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        rotvec = [0, 0, np.pi / 2]
        np.testing.assert_allclose(rotvec_to_SO3(rotvec), expected, atol=1e-14)
        np.testing.assert_allclose(SO3_to_rotvec(expected), rotvec)

    def test_se3_keeps_translation_in_input_units(self):
        pose = np.eye(4)
        pose[:3, 3] = [-0.2, 0.63, 0.7]
        np.testing.assert_array_equal(check_SE3(pose.tolist()), pose)

    def test_se3_accepts_unmasked_real_object_array(self):
        pose = np.eye(4)
        supplied = np.ma.array(pose.astype(object), mask=False)
        np.testing.assert_array_equal(check_SE3(supplied), pose)

    def test_se3_rejects_tiny_homogeneous_row_perturbations(self):
        cases = [(2, 1e-8), (3, np.nextafter(1.0, np.inf)),
                 (3, np.nextafter(np.longdouble(1), np.longdouble(2)))]
        for column, value in cases:
            pose = np.eye(4, dtype=type(value))
            pose[3, column] = value
            with self.subTest(column=column, dtype=pose.dtype):
                with self.assertRaises(ValueError):
                    check_SE3(pose)

    def test_se3_rejects_masked_values_inside_arraylike_rows(self):
        rows = list(np.eye(4))
        rows[0] = np.ma.array(rows[0], mask=[True, False, False, False])
        with self.assertRaises(ValueError):
            check_SE3(rows)

    def test_se3_rejects_invalid_last_row_rotation_and_translation(self):
        for row, column, value in [(3, 0, 1), (0, 0, -1), (1, 1, 1.2),
                                   (2, 3, np.nan), (0, 0, 1e300)]:
            invalid = np.eye(4)
            invalid[row, column] = value
            with self.subTest(row=row, column=column, value=value):
                with self.assertRaises(ValueError):
                    check_SE3(invalid)
        with self.assertRaises(ValueError):
            check_SE3(np.eye(4, dtype=complex))

    def test_rotation_tolerance_matches_original_zero_relative_tolerance(self):
        rng = np.random.default_rng(26)
        for magnitude in (0., 1e-9, 4e-8, 1e-7, 2e-7):
            for _ in range(30):
                rotation = euler_to_SO3(rng.uniform(-3, 3, 3))
                rotation += rng.normal(size=(3, 3)) * magnitude
                expected = (np.all(np.abs(rotation) <= 1 + 1e-7)
                    and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
                    and np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0))
                if expected:
                    np.testing.assert_array_equal(check_SO3(rotation), rotation)
                else:
                    with self.assertRaises(ValueError):
                        check_SO3(rotation)
