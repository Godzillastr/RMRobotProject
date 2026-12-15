"""Run with GaiaHand Python from the project root."""

import unittest

import numpy as np

from modules.massage.skill import template
from modules.massage.physics import Shoulder, taxels, plan, scene, rollout, metrics


class MassageTest(unittest.TestCase):
    def test_array_conserves_load(self):
        for offset in (-0.02, -0.004, 0, 0.007, 0.03):
            grid = taxels(np.array([offset, 0, 0.003]), 0.45)
            self.assertEqual(grid.shape, (3, 3))
            self.assertTrue((grid >= 0).all())
            self.assertAlmostEqual(grid.sum(), 0.45)

    def test_shared_phase(self):
        t = np.linspace(0, 4, 401)
        x = np.column_stack([np.sin(t * np.pi * 2), np.cos(t * np.pi * 2)])
        y = template(t, x, np.arange(5), 48)
        self.assertEqual(y[:, 0].argmax(), 12)
        self.assertEqual(y[:, 1].argmax(), 0)

    def test_surface(self):
        s = Shoulder.fit(np.array([12.0, 3.0]))
        p, n = s.project(s.center[None, :2] + [[0.01, 0.02]])
        np.testing.assert_allclose(np.sum(((p - s.center) / s.radii) ** 2), 1)
        np.testing.assert_allclose(np.linalg.norm(n), 1)
        self.assertGreater(n[0, 2], 0)
        with self.assertRaises(ValueError):
            s.project(np.ones((1, 2)))

    def test_dynamics(self):
        s = Shoulder.fit(np.array([20.0, 0.61]))
        m, k, _ = scene(s)
        xyz = np.zeros((8, 22, 3))
        xyz[:, [4, 8, 12, 16, 21], :2] = [
            [-0.109, 0.037],
            [-0.032, 0.129],
            [-0.021, 0.140],
            [0.001, 0.135],
            [0.020, 0.113],
        ]
        skill = dict(xyz=xyz, activation=np.full((8, 5), 0.6), period=0.6)
        planned = plan(skill, s, k)
        log = rollout(m, k, skill, planned, 2, 0.55)
        self.assertEqual(log["ctrl"].shape[1], 22)
        np.testing.assert_allclose(log["taxels_n"].sum((2, 3)), log["force_n"])
        self.assertTrue(np.all(log["ctrl"] >= k.bounds[0]))
        self.assertTrue(np.all(log["ctrl"] <= k.bounds[1]))
        self.assertLess(metrics(log, 0.6)["mean_mae_n"], 0.2)
