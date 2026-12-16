"""Offline contact sign, lever arm and feedback tests with a minimal MuJoCo scene."""
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from modules.massage.contact_sim import ContactPlant
from modules.algorithm.admittance import AdmittanceModel


class ContactFeedbackTest(unittest.TestCase):
    def test_force_on_finger_and_moment_about_flange(self):
        # Finger sphere 2 mm into a plane, 10 cm from the flange origin.
        for surface in ("plane", "box"):
            model = mj.MjModel.from_xml_string(f"""
                <mujoco>
                  <option timestep=".001" gravity="0 0 0"/>
                  <worldbody>
                    <body name="mannequin">
                      <geom name="shoulder" type="{surface}" size=".3 .3 .01"
                            pos="0 0 {-.01 if surface == 'box' else 0}"/>
                    </body>
                    <body name="Link6" pos="0 0 .018">
                      <joint name="z" type="slide" axis="0 0 1"/>
                      <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
                      <body name="right_index_link_4" pos=".1 0 0">
                        <geom type="sphere" size=".02"/>
                      </body>
                    </body>
                  </worldbody>
                  <actuator><position joint="z" kp="10"/></actuator>
                </mujoco>""")
            plant = ContactPlant(model, np.zeros(1), .005)
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("x", .7).as_matrix()
            np.testing.assert_array_equal(plant.read(pose, 0), np.zeros(6))
            plant.advance([0], None)
            local = plant.read(pose, 1).reshape(2, 3)
            force, torque = local @ pose[:3, :3].T
            self.assertGreater(force[2], 0)
            self.assertAlmostEqual(force[2], plant.loads[1])
            vectors = plant.result()["finger_force_xyz_n"]
            np.testing.assert_allclose(vectors[-1, 1], force, atol=1e-12)
            np.testing.assert_allclose(vectors.sum(1), plant.result()["contact_wrench"][:, :3])
            self.assertAlmostEqual(torque[1], -.1 * force[2])
            self.assertEqual(plant.other, 0)
            self.assertAlmostEqual(plant.data.time, .005)
            adm = AdmittanceModel(np.eye(4), np.ones(6), np.ones(6), np.ones(6), .005)
            result = adm.step(np.r_[force, torque], np.eye(4))
            self.assertGreater(result.pose[2, 3], 0)
            with self.assertRaises(ValueError):
                ContactPlant(model, np.zeros(1), .0055)
