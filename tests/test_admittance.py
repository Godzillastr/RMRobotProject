"""覆盖固定参数方程、姿态积分和状态提交。"""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from modules.algorithm.admittance import AdmittanceModel, AdmittanceVelocityLimitError


def make_model(*, pose=None, limits=None):
    return AdmittanceModel(np.eye(4) if pose is None else pose, np.ones(6), np.zeros(6),
                           np.zeros(6), 0.1, velocity_limits=limits)


class AdmittanceTests(unittest.TestCase):
    def test_constant_force_integrates_velocity_before_position(self):
        model = make_model()
        first = model.step([2, 0, 0, 0, 0, 0], np.eye(4))
        np.testing.assert_allclose(first.acceleration, [2, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(first.velocity, [0.2, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(first.pose[:3, 3], [0.02, 0, 0])
        second = model.step([2, 0, 0, 0, 0, 0], np.eye(4))
        np.testing.assert_allclose(second.pose[:3, 3], [0.06, 0, 0])

    def test_zero_force_with_balanced_target_stays_at_rest(self):
        initial = np.eye(4)
        initial[:3, 3] = [0.2, -0.4, 0.6]
        model = AdmittanceModel(initial, np.ones(6), np.ones(6), np.ones(6), 0.1)
        result = model.step(np.zeros(6), initial)
        np.testing.assert_allclose(result.pose, initial)
        np.testing.assert_array_equal(result.velocity, np.zeros(6))
        np.testing.assert_array_equal(result.acceleration, np.zeros(6))

    def test_base_frame_angular_velocity_left_multiplies_nonidentity_orientation(self):
        initial = np.eye(4)
        initial[:3, :3] = Rotation.from_euler("x", np.pi / 2).as_matrix()
        model = make_model(pose=initial)
        result = model.step([0, 0, 0, 0, 0, 2], initial)
        cosine, sine = np.cos(0.02), np.sin(0.02)
        np.testing.assert_allclose(result.pose[:3, :3],
                                   [[cosine, 0, sine], [sine, 0, -cosine], [0, 1, 0]],
                                   atol=1e-14)

    def test_wrenches_targets_damping_and_spring_all_enter_equation(self):
        initial, target = np.eye(4), np.eye(4)
        target[0, 3] = 0.5
        target[:3, :3] = Rotation.from_euler("z", 0.2).as_matrix()
        model = AdmittanceModel(initial, np.full(6, 2.), np.full(6, 3.), np.full(6, 4.), 0.1)
        model.reset(initial, initial_velocity=[0.1, 0, 0, 0, 0, 0])
        result = model.step([1, 0, 0, 0, 0, 0], target,
                            desired_wrench=[0.5, 0, 0, 0, 0, 0],
                            feedforward_wrench=[0.3, 0, 0, 0, 0, 0],
                            target_velocity=[0.3, 0, 0, 0, 0, 0],
                            target_acceleration=[0.4, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(result.acceleration, [2.1, 0, 0, 0, 0, 0.4])

    def test_command_pose_override_is_used_for_spring_and_integration(self):
        initial, command = np.eye(4), np.eye(4)
        command[0, 3] = 0.5
        mass, damping, stiffness = np.ones(6), np.zeros(6), np.full(6, 2.)
        model = AdmittanceModel(initial, mass, damping, stiffness, 0.1)
        # 改动调用方配置与返回结果不会污染模型。
        stiffness[:] = 0.
        result = model.step(np.zeros(6), initial, command_pose=command)
        np.testing.assert_allclose(result.pose[0, 3], 0.49)
        result.pose[:] = np.nan
        result.velocity[:] = np.nan
        next_result = model.step(np.zeros(6), initial)
        np.testing.assert_allclose(next_result.pose[0, 3], 0.4702)

    def test_failed_steps_and_reset_preserve_last_valid_state(self):
        model = make_model(limits=np.full(6, 0.3))
        model.step([2, 0, 0, 0, 0, 0], np.eye(4))
        with self.assertRaises(ValueError):
            model.step([np.nan, 0, 0, 0, 0, 0], np.eye(4))
        with self.assertRaises(AdmittanceVelocityLimitError):
            model.step([2, 0, 0, 0, 0, 0], np.eye(4))
        with self.assertRaises(AdmittanceVelocityLimitError):
            model.reset(np.eye(4), initial_velocity=np.ones(6))
        result = model.step(np.zeros(6), np.eye(4))
        np.testing.assert_allclose(result.velocity[0], 0.2)
        np.testing.assert_allclose(result.pose[0, 3], 0.04)

    def test_invalid_complex_or_masked_wrench_leaves_next_step_at_rest(self):
        masked = np.ma.array([2, 0, 0, 0, 0, 0])
        masked[0] = np.ma.masked
        invalid_wrenches = {
            "对象数组内的复数": np.array([np.complex128(2 + 3j), 0, 0, 0, 0, 0], dtype=object),
            "带掩码的数组": masked,
        }
        for name, wrench in invalid_wrenches.items():
            with self.subTest(wrench=name):
                model = make_model()
                with self.assertRaises(ValueError):
                    model.step(wrench, np.eye(4))
                result = model.step(np.zeros(6), np.eye(4))
                np.testing.assert_array_equal(result.pose, np.eye(4))
                np.testing.assert_array_equal(result.velocity, np.zeros(6))

    def test_rejects_invalid_model_parameters(self):
        baseline = [np.eye(4), np.ones(6), np.zeros(6), np.zeros(6), 0.1]
        for index, invalid in [(0, np.eye(3)), (1, np.zeros(6)), (2, -np.ones(6)),
                               (3, np.ones(3)), (4, 0.0), (4, np.inf)]:
            arguments = baseline.copy()
            arguments[index] = invalid
            with self.subTest(index=index, invalid=invalid):
                with self.assertRaises(ValueError):
                    AdmittanceModel(*arguments)

    def test_concurrent_steps_each_advance_the_model_once(self):
        model = make_model()
        with ThreadPoolExecutor(max_workers=2) as workers:
            steps = [workers.submit(model.step, [2, 0, 0, 0, 0, 0], np.eye(4))
                     for _ in range(2)]
        positions = sorted(step.result().pose[0, 3] for step in steps)
        np.testing.assert_allclose(positions, [0.02, 0.06])
