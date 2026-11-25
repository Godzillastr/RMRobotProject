"""用 RM65 实际模型验证关节求解和失败事务。"""

import unittest

import numpy as np

from modules.algorithm.admittance_controller import AdmittanceController
from modules.algorithm.kinematics import RM65Kinematics


class AdmittanceControllerTests(unittest.TestCase):
    def setUp(self):
        self.kinematics = RM65Kinematics("RM65-B")
        self.q = np.array([0.2, -0.4, 0.5, 0.3, -0.6, 0.7])
        self.pose = self.kinematics.forward(self.q)

    def controller(self, **kwargs):
        return AdmittanceController(self.kinematics, self.pose, np.ones(6), np.zeros(6),
                                    np.zeros(6), 0.1, **kwargs)

    def test_forward_returns_tcp_and_includes_the_tool_transform(self):
        tool = np.eye(4)
        tool[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        tool[:3, 3] = [0.07, 0.03, 0.1]
        np.testing.assert_allclose(self.controller(tool_transform=tool).forward(self.q),
                                   self.pose @ tool, atol=1e-14)

    def test_controller_and_jacobian_reject_the_same_nonhomogeneous_tool(self):
        tool = np.eye(4)
        tool[3, 2] = 9.9e-8
        with self.assertRaises(ValueError):
            self.controller(tool_transform=tool)
        with self.assertRaises(ValueError):
            self.kinematics.jacobian_geometric(self.q, tool_transform=tool)

    def test_reset_clears_velocity_before_resuming_from_last_sent_joint(self):
        controller = self.controller()
        jacobian = self.kinematics.jacobian_geometric(self.q)
        first = controller.step(self.q, jacobian[:, 5], self.pose)
        self.assertNotEqual(first.joint_velocity[5], 0.0)
        controller.reset(self.pose)
        result = controller.step(self.q, np.zeros(6), self.pose)
        np.testing.assert_array_equal(result.joint, self.q)
        np.testing.assert_array_equal(result.velocity, np.zeros(6))

    def test_tool_tcp_velocity_maps_to_expected_joint_step(self):
        tool = np.eye(4)
        tool[:3, 3] = [0.07, 0.03, 0.1]
        joint_speed = np.array([0.1, -0.2, 0.3, -0.1, 0.15, 0.05])
        force = self.kinematics.jacobian_geometric(self.q, tool_transform=tool) @ joint_speed / 0.1
        result = self.controller(tool_transform=tool).step(self.q, force, self.pose @ tool)
        np.testing.assert_allclose(result.joint_velocity, joint_speed, atol=1e-14)
        np.testing.assert_allclose(result.joint, self.q + 0.1 * joint_speed, atol=1e-14)
        np.testing.assert_allclose(result.command_pose,
                                   self.kinematics.forward(self.q + 0.1 * joint_speed) @ tool,
                                   atol=1e-14)
        np.testing.assert_allclose(result.velocity, force * 0.1, atol=1e-14)

    def test_singular_configuration_raises_and_leaves_next_step_at_rest(self):
        controller = self.controller()
        with self.assertRaises(RuntimeError):
            controller.step(np.zeros(6), [1, 0, 0, 0, 0, 0], np.eye(4))
        next_result = controller.step(self.q, np.zeros(6), self.pose)
        np.testing.assert_array_equal(next_result.joint, self.q)
        np.testing.assert_array_equal(next_result.velocity, np.zeros(6))

    def test_rejected_joint_speed_does_not_consume_admittance_step(self):
        controller = self.controller(max_joint_speed=0.1)
        # 目标关节速度 +0.2 rad/s，低于笛卡尔限位但高于关节速度限位。
        force = self.kinematics.jacobian_geometric(self.q)[:, 5] * 2
        with self.assertRaises(RuntimeError):
            controller.step(self.q, force, self.pose)
        result = controller.step(self.q, np.zeros(6), self.pose)
        np.testing.assert_array_equal(result.velocity, np.zeros(6))

    def test_rejected_joint_position_does_not_consume_admittance_step(self):
        controller = self.controller()
        joint = self.q.copy()
        joint[5] = np.deg2rad(359.9)
        pose = self.kinematics.forward(joint)
        force = self.kinematics.jacobian_geometric(joint)[:, 5] * 2
        with self.assertRaises(RuntimeError):
            controller.step(joint, force, pose)
        result = controller.step(joint, np.zeros(6), pose)
        np.testing.assert_array_equal(result.joint, joint)
        np.testing.assert_array_equal(result.velocity, np.zeros(6))

    def test_invalid_wrench_does_not_discard_last_successful_velocity(self):
        controller = self.controller()
        jacobian = self.kinematics.jacobian_geometric(self.q)
        first = controller.step(self.q, jacobian[:, 5], self.pose)
        with self.assertRaises(ValueError):
            controller.step(first.joint, [np.nan] * 6, first.command_pose)
        result = controller.step(first.joint, np.zeros(6), first.command_pose)
        np.testing.assert_array_equal(result.velocity, first.velocity)
