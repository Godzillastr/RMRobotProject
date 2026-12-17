import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from modules.algorithm.kinematics import RM65Kinematics
from modules.massage.localize import (
    apply,
    elbow_angles,
    relocate,
    save_cycle_from_json,
    save_target_json,
    shoulder_pose,
    locate,
)
from modules.sim_teleop.scene import DEFAULT_URDF, HAND_NAMES, TIP_OFFSETS
from scripts.rm65_gaia_skeleton_solver import ArmHandKinematics
import mujoco as mj


class ShoulderRelocationTest(unittest.TestCase):
    def test_frame(self):
        pose = shoulder_pose([[-0.25, 0, 0], [0, 0, 0]], [0, 0, 1])
        np.testing.assert_allclose(pose, np.eye(4))
        with self.assertRaises(ValueError):
            shoulder_pose([[0, 0, 0], [0, 0, 0.25]], [0, 0, 1])

    def test_rigid_transform(self):
        q = np.tile(np.array([-0.7, 0.2, 1.0, 0.2, 0.9, 0.2] + [0.1] * 16), (12, 1))
        q[:, 1] += 0.025 * np.sin(np.arange(12) * np.pi / 6)
        q[:, 9] += 0.01 * np.cos(np.arange(12) * np.pi / 6)
        model = mj.MjModel.from_xml_path(str(DEFAULT_URDF))
        kin = ArmHandKinematics(
            model, dict(control_names=HAND_NAMES, tip_offsets_m=TIP_OFFSETS)
        )
        robot = RM65Kinematics("RM65-B")
        tf = np.array([robot.forward(row[:6]) for row in q])
        np.testing.assert_allclose(elbow_angles(tf), q[:, 2], atol=1e-8)
        source = np.array([0.0, 0.53, 0.56])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", 0.08).as_matrix()
        pose[:3, 3] = source + [0.015, -0.005, 0.012]
        fingers = np.stack([kin.evaluate(row)["tips"] for row in q])
        plan = dict(
            q_rad=q,
            period=1.0,
            phase=np.arange(12) / 12,
            gaia_shoulder_m=fingers - source,
            shoulder_in_base_m=source,
        )
        loc = dict(T_base_shoulder=pose, observation_q=q[0, :6])
        result = relocate(plan, loc)
        np.testing.assert_array_equal(q[:, 6:], result["q_rad"][:, 6:])
        actual = np.stack([kin.evaluate(row)["tips"] for row in result["q_rad"]])
        np.testing.assert_allclose(actual, apply(pose, fingers - source), atol=3e-6)
        pose[0, 3] = 3
        with self.assertRaises(ValueError):
            relocate(plan, loc)

    def test_recorded_observation(self):
        root = Path(__file__).resolve().parents[1] / "workflow/output/rm65_gaia/massage/20261214"
        snapshot = root / "localization/observation_01.npz"
        motion = root / "motion/gaia_motion.npz"
        if not (snapshot.exists() and motion.exists()):
            self.skipTest("requires Dec 14 observation")
        loc = locate(snapshot, root / "extrinsics.json")
        with np.load(motion) as plan:
            result = relocate(plan, loc)
            np.testing.assert_array_equal(result["q_rad"][:, 6:], plan["q_rad"][:, 6:])
            self.assertLess(result["fk_error_mm"].max(), 0.001)
            self.assertLess(result["fk_error_deg"].max(), 0.001)

    def test_save_target_json_and_reuse(self):
        root = Path(__file__).resolve().parents[1] / "workflow/output/rm65_gaia/massage/20261214"
        located = root / "localization/located_20261214_191028_045819/located_motion.npz"
        motion = root / "motion/gaia_motion.npz"
        cal = root / "extrinsics.json"
        if not (located.exists() and motion.exists() and cal.exists()):
            self.skipTest("requires Dec 14 localized motion")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_path = tmp_dir / "saved_target_pose.json"
            save_target_json(json_path, located, cal, read_live_rigid1=False)
            reused = save_cycle_from_json(motion, json_path, tmp_dir)
            with np.load(located) as orig, np.load(reused) as dst:
                np.testing.assert_allclose(
                    dst["T_base_shoulder"], orig["T_base_shoulder"], atol=1e-6
                )
                np.testing.assert_allclose(
                    dst["shoulders_base_m"], orig["shoulders_base_m"], atol=1e-6
                )
                self.assertLess(dst["fk_error_mm"].max(), 0.001)
                self.assertLess(dst["fk_error_deg"].max(), 0.001)
