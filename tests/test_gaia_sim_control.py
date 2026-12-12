"""Coordinate alignment, free object semantics, and loss-of-tracking latch."""
import importlib
import unittest

import numpy as np

from modules.sim_teleop.scene import build_scene, FINGERS, TIP_OFFSETS
from modules.sim_teleop.streams import LatestFrames


def observation(scene, stamp=1_000_000_000):
    d = scene.data
    wrist = d.body('right_base_link')
    points = [np.zeros(3)]
    for f in FINGERS:
        for i in (1, 2, 3):
            points.append((d.body(f'right_{f}_link_{i}').xpos - wrist.xpos) @ wrist.xmat.reshape(3, 3))
        b = d.body(f'right_{f}_link_4')
        tip = b.xpos + b.xmat.reshape(3, 3) @ TIP_OFFSETS[f]
        points.append((tip - wrist.xpos) @ wrist.xmat.reshape(3, 3))
    return dict(kind='mocap', received_ns=stamp, data=dict(valid=True, points=np.array(points).tolist(),
                wrist_position=[1., 2., 3.], wrist_rotation=np.eye(3).tolist(),
                rigid_bodies=[dict(name='Rigid1', id=3, is_tracked=True, x=1000., y=2000., z=2900.,
                                   qx=0., qy=0., qz=0., qw=1.)]))


class ControllerTests(unittest.TestCase):
    def controller(self):
        try:
            api = importlib.import_module('modules.sim_teleop.control')
        except ModuleNotFoundError:
            self.fail('尚未实现在线重定向')
        self.scene = build_scene()
        return api.TeleopController(self.scene, rigid_name='Rigid1', alignment='hand')

    def test_y_up_world_maps_xz_ground_to_sim_xy_ground(self):
        api = importlib.import_module('modules.sim_teleop.control')
        convert = getattr(api, 'mocap_to_sim', None)
        self.assertTrue(callable(convert), '缺少明确的 Y-up 坐标转换')
        transform = convert('y', [1., 2., 3.])
        np.testing.assert_allclose(transform @ [1., 2., 3., 1.], [0., 0., 0., 1.])
        np.testing.assert_allclose(transform @ [2., 4., 6., 1.], [1., -3., 2., 1.])
        np.testing.assert_allclose(transform[:3, :3] @ [0., 1., 0.], [0., 0., 1.])
        self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1.)

    def test_world_alignment_keeps_robot_base_at_mocap_origin(self):
        self.controller()
        api = importlib.import_module('modules.sim_teleop.control')
        c = api.TeleopController(self.scene, rigid_name='Rigid1', alignment='world', mocap_up='y',
                                 base_origin_mocap=[0., 0., 0.])
        sample = observation(self.scene)
        c.engage(sample, now_ns=1_000_000_000)
        np.testing.assert_allclose(c.targets(sample)['wrist'], [1., -3., 2.])
        np.testing.assert_allclose(self.scene.data.body('base_link').xpos, [0., 0., 0.])
        np.testing.assert_allclose(self.scene.data.body('cube').xpos, [1., -2.9, 2.])

    def test_default_base_is_ten_cm_x_sixty_cm_z_in_y_up_mocap(self):
        self.controller()
        api = importlib.import_module('modules.sim_teleop.control')
        c = api.TeleopController(self.scene)
        transform = c.fixed_world_from_mocap
        np.testing.assert_allclose(transform @ [.1, 0., .6, 1.], [0., 0., 0., 1.], atol=1e-12)
        np.testing.assert_allclose(transform @ [.349, .048, .320, 1.], [.249, .280, .048, 1.], atol=1e-12)

    def test_rigid2_is_the_default_cube_and_its_reversed_y_is_in_the_quaternion(self):
        c = self.controller()
        api = importlib.import_module('modules.sim_teleop.control')
        default = api.TeleopController(self.scene)
        sample = observation(self.scene)
        first = sample['data']['rigid_bodies'][0]
        # 180 degrees about Z: local Y points along world -Y. The raw XYZ
        # position must stay positive; this is a rotation, not a reflection.
        second = dict(first, name='Rigid2', id=8, x=1200., y=2200., qz=1., qw=0.)
        sample['data']['rigid_bodies'].append(second)
        _, _, pose = default._observation(sample, 1_000_000_000)
        np.testing.assert_allclose(pose[:3, 3], [1.2, 2.2, 2.9])
        np.testing.assert_allclose(pose[:3, 1], [0., -1., 0.], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(pose[:3, :3]), 1.)

    def test_rigid_lookup_ignores_case_but_rejects_ambiguous_names(self):
        c = self.controller()
        api = importlib.import_module('modules.sim_teleop.control')
        sample = observation(self.scene)['data']
        sample['rigid_bodies'][0]['name'] = 'Rigid2'
        pose = api.rigid_pose(sample, 'rigid2', 'mm', np.eye(4))
        np.testing.assert_allclose(pose[:3, 3], [1., 2., 2.9])
        sample['rigid_bodies'].append(dict(sample['rigid_bodies'][0], name='rigid2', id=20))
        with self.assertRaises(ValueError):
            api.rigid_pose(sample, 'rigid2', 'mm', np.eye(4))

    def test_engagement_aligns_wrist_without_robot_jump(self):
        c = self.controller()
        before = self.scene.data.qpos.copy()
        sample = observation(self.scene)
        c.engage(sample, now_ns=1_000_000_000)
        target = c.targets(sample)
        np.testing.assert_allclose(target['wrist'], self.scene.data.body('right_base_link').xpos, atol=1e-10)
        np.testing.assert_allclose(self.scene.data.qpos[:26], before[:26])
        c.update(sample, now_ns=1_000_000_000)
        np.testing.assert_allclose(c.desired, c.commanded, atol=1e-5)

    def test_new_reference_does_not_teleport_free_cube(self):
        c = self.controller()
        sample = observation(self.scene)
        c.engage(sample, now_ns=1_000_000_000)
        before = self.scene.data.joint('cube_free').qpos.copy()
        sample['received_ns'] += 10_000_000
        sample['data']['rigid_bodies'][0]['x'] += 100.
        c.update(sample, now_ns=1_010_000_000)
        np.testing.assert_array_equal(self.scene.data.joint('cube_free').qpos, before)
        self.assertGreater(np.linalg.norm(self.scene.data.mocap_pos[0] - before[:3]), .09)

    def test_lost_or_stale_tracking_requires_explicit_reengagement(self):
        c = self.controller()
        sample = observation(self.scene)
        c.engage(sample, now_ns=1_000_000_000)
        c.update(sample, now_ns=2_000_000_000)
        self.assertFalse(c.running)
        sample['received_ns'] = 2_000_000_000
        c.update(sample, now_ns=2_000_000_000)
        self.assertFalse(c.running)
        c.engage(sample, now_ns=2_000_000_000)
        sample['data']['valid'] = False
        c.update(sample, now_ns=2_000_000_000)
        self.assertFalse(c.running)

    def test_command_has_velocity_and_acceleration_bounds(self):
        c = self.controller()
        c.engage(observation(self.scene), now_ns=1_000_000_000)
        c.desired = np.minimum(c.commanded + .5, self.scene.model.actuator_ctrlrange[:, 1])
        q0 = c.commanded.copy()
        q1 = c.command(.01).copy()
        q2 = c.command(.01).copy()
        self.assertTrue(np.all(np.abs(q1 - q0) <= c.velocity_limit * .01 + 1e-12))
        self.assertTrue(np.all(np.abs(q2 - 2*q1 + q0) <= c.acceleration_limit * .01**2 + 1e-12))

    def test_short_loss_is_latched_even_when_latest_frame_has_recovered(self):
        c = self.controller()
        sample = observation(self.scene)
        c.engage(sample, now_ns=1_000_000_000)
        frames = LatestFrames(required_rigid='Rigid1')
        frames.put(dict(kind='mocap', received_ns=1_010_000_000,
                        data=dict(valid=False, reason='occluded')))
        sample['received_ns'] = 1_020_000_000
        frames.put(sample)
        c.check_stream(frames, now_ns=1_020_000_000)
        self.assertFalse(c.running)
        c.engage(sample, now_ns=1_020_000_000)
        c.check_stream(frames, now_ns=1_020_000_000)
        self.assertTrue(c.running)


if __name__ == '__main__':
    unittest.main()
