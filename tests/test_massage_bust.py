"""The detailed mannequin is display-only, including when reopening legacy previews."""

import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


class BustTests(unittest.TestCase):
    def test_notebook_reloads_physics_with_cached_two_argument_bust(self):
        import importlib
        import inspect
        from modules.massage import bust, physics, contact_sim

        # A running kernel may still have the pre-dual visual helper in memory.
        original = bust.add_visual
        try:
            bust.add_visual = lambda root, surface: original(root, surface)
            importlib.reload(physics)
            importlib.reload(contact_sim)
            frame = dict(surface_point_base=np.zeros(3), R_base_task=np.eye(3))
            model, _, _ = contact_sim.make_scene(frame, 0.0)
            self.assertGreater(model.mesh("hm08").facenum[0], 40000)
            self.assertIn("contact_vertices", inspect.signature(bust.add_visual).parameters)
        finally:
            importlib.reload(bust)
            importlib.reload(physics)
            importlib.reload(contact_sim)

    def test_dual_display_and_legacy(self):
        from modules.massage.contact_sim import make_scene
        from modules.massage import bust

        v = np.array(
            [
                [x, y, z]
                for z in (0.0, -0.11)
                for y in (0.10, -0.06 + 0.6 * z)
                for x in (-0.15, 0.15)
            ]
        )
        frame = dict(
            normal_base=np.eye(3)[:, 2],
            surface_point_base=np.array([0.05, 0.5, 0.4]),
            R_base_task=np.eye(3),
            contact_vertices=v,
            palmar=True,
        )
        m, _, xml = make_scene(frame, 0.0)
        self.assertIn('name="shoulder_skin"', xml)
        self.assertEqual(bust.replay_xml(xml), xml)
        tree = ET.fromstring(xml)
        owner = tree.find("worldbody/body[@name='mannequin']")
        for xpath in ("asset/mesh[@name='hm08']", "asset/material[@name='matte_skin']"):
            tree.find("asset").remove(tree.find(xpath))
        owner.remove(owner.find("geom[@name='shoulder_skin']"))
        for geom in owner.findall("geom"):
            geom.set("rgba", ".76 .55 .41 .65")
        old_xml = ET.tostring(tree, encoding="unicode")
        old = mj.MjModel.from_xml_string(old_xml)
        restored = mj.MjModel.from_xml_string(bust.replay_xml(old_xml))
        for model in (m, restored):
            skin = model.geom("shoulder_skin")
            self.assertEqual(skin.bodyid[0], model.body("mannequin").id)
            self.assertEqual(int(skin.contype[0] | skin.conaffinity[0]), 0)
            self.assertGreater(model.mesh("hm08").facenum[0], 40000)
            for name in ("shoulder", "bust", "neck", "head", "nose", "far_shoulder"):
                shape = model.geom(name)
                self.assertEqual(shape.rgba[3], 0.0)
                for attr in ("pos", "quat", "size", "contype", "conaffinity", "solref", "friction"):
                    np.testing.assert_allclose(
                        getattr(shape, attr), getattr(old.geom(name), attr), atol=1e-7
                    )
            self.assertEqual(model.nq, old.nq)
            self.assertEqual(model.nu, old.nu)
