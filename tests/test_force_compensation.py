"""用独立力臂和重力例子验证基座系 TCP 六维力。"""
import importlib
import importlib.util
import unittest

import numpy as np


class ForceCompensationTests(unittest.TestCase):
    def setUp(self):
        name = 'modules.algorithm.force_compensation'
        self.assertIsNotNone(importlib.util.find_spec(name), '缺少力坐标变换和重力补偿模块')
        self.api = importlib.import_module(name)

    def test_rotation_and_moment_arm_act_on_the_same_force(self):
        mount = np.eye(4)
        mount[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        mount[0, 3] = .1
        actual = self.api.transform_wrench([1, 0, 0, 0, 0, 0], mount)
        np.testing.assert_allclose(actual, [0, 1, 0, 0, 0, .1], atol=1e-14)

    def test_zeroed_gravity_change_is_removed_after_rotating_the_tool(self):
        compensator = self.api.ForceCompensator([0, 0, -10], [.02, 0, 0], zero_pose=np.eye(4))
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        # Rx90 后重力由 sensor -Z 变为 -Y；以下为两姿态重力六维力之差。
        raw = [0, -10, 10, 0, -.2, -.2]
        np.testing.assert_allclose(compensator.compensate(raw, pose), np.zeros(6), atol=1e-14)
        np.testing.assert_allclose(compensator.compensate([2, -10, 10, 0, -.2, -.2], pose),
                                   [2, 0, 0, 0, 0, 0], atol=1e-14)

    def test_sensor_mount_then_base_rotation_do_not_move_torque_origin_to_base(self):
        mount = np.eye(4)
        mount[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        mount[0, 3] = .1
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        pose[:3, 3] = [10, 20, 30]
        compensator = self.api.ForceCompensator([0, 0, 0], [0, 0, 0], sensor_to_tcp=mount)
        np.testing.assert_allclose(compensator.compensate([1, 0, 0, 0, 0, 0], pose),
                                   [0, 0, 1, 0, -.1, 0], atol=1e-14)

    def test_unzeroed_input_has_full_gravity_removed(self):
        compensator = self.api.ForceCompensator([0, 0, -10], [.02, 0, 0])
        np.testing.assert_allclose(compensator.compensate([0, 0, -10, 0, .2, 0], np.eye(4)),
                                   np.zeros(6), atol=1e-14)

    def test_zero_pose_with_already_zeroed_input_does_not_subtract_gravity_twice(self):
        compensator = self.api.ForceCompensator([0, 0, -10], [.02, 0, 0], zero_pose=np.eye(4))
        np.testing.assert_allclose(compensator.compensate(np.zeros(6), np.eye(4)), np.zeros(6))

    def test_nonfinite_complex_and_bad_transforms_are_rejected(self):
        for reading in ([0] * 5, [np.nan] * 6, [1j] * 6):
            with self.subTest(reading=reading), self.assertRaises(ValueError):
                self.api.transform_wrench(reading, np.eye(4))
        bad = np.eye(4)
        bad[3, 1] = .1
        with self.assertRaises(ValueError):
            self.api.ForceCompensator([0, 0, 0], [0, 0, 0], sensor_to_tcp=bad)


if __name__ == '__main__':
    unittest.main()
