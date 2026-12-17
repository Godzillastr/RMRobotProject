"""Offline checks for the two contact directions and recorded kneading cycle."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from modules.massage import primitive

ROOT = primitive.ROOT / "workflow/output/rm65_gaia/massage/20261214"
LOC = ROOT / "localization/located_20261216_133318_182184/located_motion.npz"
MOTION = ROOT / "motion/motion_primitive.npz"


class DualContactTests(unittest.TestCase):
    def test_outward_normals_and_missing_back(self):
        from modules.massage.dual_contact import fit_patches

        a, b = np.mgrid[-0.02:0.021:0.004, -0.02:0.021:0.004].reshape(2, -1)
        top = np.column_stack([a, b, a * 0])
        back = np.column_stack([a, b * 0 + 0.08, b - 0.06])
        hints = np.array([[0, 0, 0.01], [0, 0.09, -0.06]])
        camera = np.array([0.0, 0.5, 0.5])
        points, normals = fit_patches(np.vstack([top, back]), hints, camera)
        np.testing.assert_allclose(normals, [[0, 0, 1], [0, 1, 0]], atol=1e-9)
        np.testing.assert_allclose(points, [[0, 0, 0], [0, 0.08, -0.06]], atol=1e-8)
        for bad in (top, np.empty((0, 3)), None, np.tile(top[0], (100, 1))):
            with self.assertRaises(ValueError):
                fit_patches(bad, hints, camera)

    def test_group_force_direction_at_wrap_and_ramp(self):
        from modules.massage.dual_contact import force_profile

        normals = np.array([[0, 0, 1.0], [0, 1.0, 0]])
        activation = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0, 1.0]])
        fd = force_profile(normals, activation, [0, 0.5, 0.75, 1], 2.0, 0.1, 0.2)
        np.testing.assert_allclose(fd, [[0, 1, 0], [0, 0, 2], [0, 0.34299717, 1.37198868], [0, 2, 0]])
        # Equal activation of each digit: four shoulder contributions to one back.
        np.testing.assert_allclose(fd[2, 2], 4 * fd[2, 1])
        np.testing.assert_array_equal(force_profile(normals, activation * 0, [0], 2.0, 0.1, 0.2), 0.0)
        with self.assertRaises(ValueError):
            force_profile(normals, -activation, [0], 2.0, 0.1, 0.2)

    def test_settle_is_not_a_massage_cycle_and_releases_force(self):
        from scripts import compliant_massage as cm

        frame = dict(
            normals=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
            normal_base=[0.0, 0.0, 1.0],
            activation=np.ones((5, 5)),
            cycle_sha="example",
            dual_budget_n=2.0,
        )
        action = dict(
            source_sha="example",
            stage=np.zeros(401),
            phase=np.zeros(401),
            time_s=np.arange(401) * 0.005,
            period=1.0,
            repeats=1,
        )
        fd = cm._dual_sequence(action, frame, cm.CompliantConfig(), 0, None)
        np.testing.assert_allclose(fd[200], [0.0, 0.34299717, 1.37198868])
        np.testing.assert_array_equal(fd[300:], 0.0)

    @unittest.skipUnless(
        LOC.exists() and MOTION.exists() and (primitive.DATA / "rgbd_sync.csv").exists(),
        "requires recorded mannequin and demonstration",
    )
    def test_recorded_thumb_gap_and_simulation(self):
        from modules.massage import dual_contact as dc
        import scripts.compliant_massage as cm

        with tempfile.TemporaryDirectory() as tmp:
            skill = dc.build(LOC, MOTION, Path(tmp))
            with np.load(skill) as d:
                self.assertGreater(d["gap_before_mm"][:, 0].mean(), 5.0)
                self.assertLess(np.abs(d["gap_after_mm"][:, 0]).mean(), 2.0)
                self.assertGreater(np.ptp(d["activation"][:, 0]), 0.3)
                self.assertLess(abs(d["q_rad"][-1] - d["q_rad"][0]).max(), 0.1)
                self.assertLess(d["normals"][0] @ d["normals"][1], 0.8)
            result = dc.compare(skill, cm.CompliantConfig(), repeats=1)
            before, after = result
            self.assertAlmostEqual(after["cycle_s"], before["cycle_s"])
            self.assertGreater(after["thumb_fraction"], before["thumb_fraction"])
            self.assertGreater(after["simultaneous_fraction"], 0.5)
            self.assertEqual(after["other_peak_n"], 0.0)
            from modules.massage.kneading_view import render

            render(skill)
            self.assertTrue(skill.with_name("comparison.png").read_bytes().startswith(b"\x89PNG"))
