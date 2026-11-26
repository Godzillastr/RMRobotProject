"""使用独立的 MDH 变换链和中心差分测试 RM65。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from modules.algorithm.kinematics import RM65Kinematics


def reference_forward(joint, *, d6=0.144):
    """用 SciPy 旋转和平移独立组装各项齐次变换。"""
    pose = np.eye(4)
    for a, alpha, d, theta in zip(
        [0, 0, 0.256, 0, 0, 0],
        [0, 90, 0, 90, -90, 90],
        [0.2405, 0, 0, 0.210, 0, d6],
        np.rad2deg(joint) + [0, 90, 90, 0, 0, 0],
    ):
        link = np.eye(4)
        rx = Rotation.from_euler("x", alpha, degrees=True)
        rz = Rotation.from_euler("z", theta, degrees=True)
        link[:3, :3] = (rx * rz).as_matrix()
        link[:3, 3] = rx.apply([a, 0, d])
        pose = pose @ link
    return pose


class RM65KinematicsTests(unittest.TestCase):
    def test_zero_configuration_uses_correct_flange_for_each_variant(self):
        heights = {"RM65-B": 0.8505, "RM65-B-V": 0.8733, "RM65-6FB": 0.8677,
                   "RM65-6FB-V": 0.8905, "RM65-6F": 0.8790}
        for name, height in heights.items():
            with self.subTest(model=name):
                expected = np.diag([-1., -1., 1., 1.])
                expected[2, 3] = height
                np.testing.assert_allclose(RM65Kinematics(name).forward(np.zeros(6)),
                                           expected, atol=1e-14)

    def test_forward_matches_reference_at_nonzero_configuration(self):
        joint = [0.2, -0.4, 0.5, 0.3, -0.6, 0.7]
        actual = RM65Kinematics("RM65-6F").forward(joint)
        np.testing.assert_allclose(actual, reference_forward(joint, d6=0.1725), atol=1e-14)

    def test_geometric_jacobian_matches_independent_centered_differences(self):
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_euler("y", 0.23).as_matrix()
        tool[:3, 3] = [0.08, -0.03, 0.12]
        model = RM65Kinematics("RM65-B")
        poses = ([0.2, -0.4, 0.5, 0.3, -0.6, 0.7], [-0.9, 0.61, 0.19, -0.5, 0.8, -2.4])
        step = 1e-6
        for joint in poses:
            for offset in (None, tool):
                with self.subTest(joint=joint, tool=offset is not None):
                    tool_pose = np.eye(4) if offset is None else offset
                    expected = np.empty((6, 6))
                    for column, perturbation in enumerate(np.eye(6) * step):
                        plus = reference_forward(joint + perturbation) @ tool_pose
                        minus = reference_forward(joint - perturbation) @ tool_pose
                        expected[:3, column] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
                        relative = plus[:3, :3] @ minus[:3, :3].T
                        expected[3:, column] = Rotation.from_matrix(relative).as_rotvec() / (2 * step)
                    actual = model.jacobian_geometric(joint, tool_transform=offset)
                    np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_joint_limits_use_radians_and_include_exact_boundaries(self):
        model = RM65Kinematics("RM65-B")
        limits = model.joint_limits
        upper = np.deg2rad([178, 130, 135, 178, 128, 360])
        np.testing.assert_allclose(limits, np.column_stack((-upper, upper)))
        self.assertTrue(np.isfinite(model.forward(upper)).all())
        self.assertTrue(np.isfinite(model.forward(-upper)).all())
        limits[:] = 0.
        self.assertTrue(np.isfinite(model.forward(upper)).all())
        with self.assertRaises(ValueError):
            model.forward(upper + 1e-6)

    def test_combined_forward_and_jacobian_match_independent_reference(self):
        model = RM65Kinematics('RM65-B')
        joint = np.array([.2, -.4, .5, .3, -.6, .7])
        tool = np.eye(4)
        tool[:3, :3] = Rotation.from_euler('y', .23).as_matrix()
        tool[:3, 3] = [.08, -.03, .12]
        pose, jacobian = model.forward_and_jacobian(joint, tool_transform=tool)
        np.testing.assert_allclose(pose, reference_forward(joint) @ tool, atol=1e-14)
        step = 1e-6
        expected = np.empty((6, 6))
        for i, perturbation in enumerate(np.eye(6) * step):
            plus = reference_forward(joint + perturbation) @ tool
            minus = reference_forward(joint - perturbation) @ tool
            expected[:3, i] = (plus[:3, 3] - minus[:3, 3]) / (2 * step)
            expected[3:, i] = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (2 * step)
        np.testing.assert_allclose(jacobian, expected, atol=1e-9)

    def test_rejects_unknown_model_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            RM65Kinematics("RM65")
        model = RM65Kinematics("RM65-B")
        for joint in ([0] * 5, [0, 0, 0, 0, np.nan, 0], np.zeros(6, dtype=complex)):
            with self.subTest(joint=joint):
                with self.assertRaises(ValueError):
                    model.forward(joint)
        with self.assertRaises(ValueError):
            model.jacobian_geometric(np.zeros(6), tool_transform=np.zeros((4, 4)))
