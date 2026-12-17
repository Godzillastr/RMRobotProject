"""Physical scene contracts: scale, dynamic contact, and genuine actuator motion."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STL = ROOT / 'workflow/output/build/distribution/RobotProject/workflow/output/gaia_tool_urdf/方块.stl'


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.api = importlib.import_module('modules.sim_teleop.scene')
        except ModuleNotFoundError:
            cls.api = None

    def scene(self, **kw):
        self.assertIsNotNone(self.api, '尚未实现动力学场景')
        return self.api.build_scene(STL, **kw)

    def test_initial_arm_points_towards_negative_mocap_z(self):
        s = self.scene()
        wrist = s.data.body('right_base_link').xpos - s.data.body('base_link').xpos
        # For Y-up mocap, sim +Y is mocap -Z. Keep the existing reach/height.
        self.assertGreater(wrist[1], .35)
        self.assertLess(abs(wrist[0]), .001)
        self.assertAlmostEqual(wrist[2], .618041, delta=.001)
        delta = s.data.body('cube').xpos - s.data.body('right_base_link').xpos
        self.assertGreater(delta[1], .17)
        self.assertLess(abs(delta[0]), .01)

    def test_stl_is_fifty_mm_and_free_cube_falls(self):
        s = self.scene()
        np.testing.assert_allclose(s.cube_halfsize, [.025]*3, atol=1e-7)
        pose = np.eye(4)
        pose[:3, 3] = [.5, .5, 1.]
        s.reset(pose)
        support = pose.copy()
        support[2, 3] -= .5
        s.place_worktable(support)
        s.step(s.initial_ctrl, steps=100)
        self.assertLess(s.data.body('cube').xpos[2], .97)
        self.assertTrue(np.isfinite(s.data.qpos).all())

    def test_repositioned_worktable_really_supports_the_cube(self):
        s = self.scene()
        pose = np.eye(4)
        pose[:3, 3] = [.5, .5, 1.]
        s.reset(pose)
        s.step(s.initial_ctrl, steps=500)
        self.assertAlmostEqual(s.data.body('cube').xpos[2], 1., delta=.002)
        names = [(s.model.geom(c.geom1).name, s.model.geom(c.geom2).name) for c in s.data.contact]
        self.assertTrue(any('worktable' in pair and 'cube_surface' in pair for pair in names))

    def test_control_moves_through_dynamics_and_couples_distal_joint(self):
        s = self.scene()
        before = s.data.qpos.copy()
        ctrl = s.initial_ctrl.copy()
        column = s.control_names.index('right_index_joint_3')
        ctrl[column] += .3
        s.step(ctrl)
        self.assertLess(abs(s.data.qpos[s.control_qpos[column]] - before[s.control_qpos[column]]), .05)
        s.step(ctrl, steps=1500)
        self.assertAlmostEqual(s.data.joint('right_index_joint_3').qpos[0], ctrl[column], delta=.04)
        self.assertAlmostEqual(s.data.joint('right_index_joint_4').qpos[0],
                               s.data.joint('right_index_joint_3').qpos[0], delta=.02)
        self.assertTrue(np.isfinite(s.data.qvel).all())

    def test_tip_contact_produces_force_without_glove_adc(self):
        s = self.scene()
        site = s.model.site('index_pad')
        body = s.data.body('right_index_link_4')
        # Isolate this finger: a 50 mm cube also reaches the adjacent finger,
        # whose deeper contact can legitimately unload the index contact.
        other = (s.model.geom_contype == 1) & (s.model.geom_bodyid != body.id)
        s.model.geom_contype[other] = 0
        s.model.geom_conaffinity[other] = 0
        rotation = body.xmat.reshape(3, 3)
        # Slightly overlap the distal +X support surface, inside the sensing box.
        point = site.pos + [site.size[0] + s.cube_halfsize[0] - .004, 0, 0]
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = body.xpos + rotation @ point
        s.set_cube_pose(pose)
        mujoco.mj_forward(s.model, s.data)
        self.assertGreater(s.data.ncon, 0)
        self.assertGreater(s.forces()['index'], 0.)

    def test_saved_scene_loads_from_another_directory(self):
        s = self.scene()
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'scene.xml'
            s.save(path)
            loaded = mujoco.MjModel.from_xml_path(str(path))
            self.assertEqual(loaded.nu, 22)
            self.assertEqual(loaded.nsensor, 5)

    def test_physical_cube_and_table_are_visible_with_collision_group_hidden(self):
        s = self.scene()
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        visual = mujoco.MjvScene(s.model, maxgeom=1000)
        mujoco.mjv_updateScene(s.model, s.data, option, None, mujoco.MjvCamera(),
                              mujoco.mjtCatBit.mjCAT_ALL, visual)
        visible = {g.objid for g in visual.geoms[:visual.ngeom] if g.objtype == mujoco.mjtObj.mjOBJ_GEOM}
        self.assertIn(s.model.geom('cube_surface').id, visible)
        self.assertIn(s.model.geom('worktable').id, visible)

    def test_rejects_invalid_mass_before_compiling(self):
        for mass in (0., -1., float('nan')):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                self.scene(mass=mass)

    def test_silicone_fingertip_contact_applies_only_to_distal_links(self):
        s = self.scene(fingertip_contact='silicone')
        self.assertAlmostEqual(float(s.model.opt.impratio), 10.0)
        self.assertEqual(int(s.model.opt.noslip_iterations), 3)
        distal_body = s.model.body('right_thumb_link_4').id
        prox_body = s.model.body('right_thumb_link_2').id
        distal_gids = [g for g in range(s.model.ngeom) if s.model.geom_bodyid[g] == distal_body and s.model.geom_contype[g] != 0]
        prox_gids = [g for g in range(s.model.ngeom) if s.model.geom_bodyid[g] == prox_body and s.model.geom_contype[g] != 0]
        self.assertTrue(distal_gids and prox_gids)
        np.testing.assert_allclose(s.model.geom_friction[distal_gids[0]], [1.2, 0.025, 0.002])
        self.assertEqual(int(s.model.geom_condim[distal_gids[0]]), 6)
        self.assertEqual(int(s.model.geom_priority[distal_gids[0]]), 1)
        np.testing.assert_allclose(s.model.geom_friction[prox_gids[0]], [0.8, 0.005, 0.0001])
        self.assertEqual(int(s.model.geom_condim[prox_gids[0]]), 4)


if __name__ == '__main__':
    unittest.main()
