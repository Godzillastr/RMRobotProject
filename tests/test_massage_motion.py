import unittest
from unittest.mock import patch
import numpy as np

from modules.massage import motion


class MotionTest(unittest.TestCase):
    def test_period_from_geometry(self):
        t = np.arange(0, 15, 1 / 30)
        idx, _ = motion.boundaries(t, 0.006 * np.cos(2 * np.pi * t / 1.2) + 0.001 * t)
        np.testing.assert_allclose(np.diff(t[idx]), 1.2, atol=0.04)
        with self.assertRaises(ValueError):
            motion.boundaries(t, np.zeros_like(t))

    def test_repeat(self):
        points = np.arange(4 * 21 * 3).reshape(4, 21, 3) * 0.001
        d = dict(
            phase=np.arange(4) / 4,
            period=1.25,
            points_shoulder_m=points,
            gaia_shoulder_m=points,
        )
        t, h, g = motion.playback(d, 3, 2)
        self.assertAlmostEqual(t[-1], 7.5)
        for x in (h, g):
            np.testing.assert_array_equal(x[:-4], x[4:])

    @unittest.skipUnless(
        motion.TRACKS.exists()
        and (motion.TRACKS.parents[1] / "extrinsics.json").exists()
        and (motion.DATA / "mocap_raw.jsonl").exists(),
        "requires Dec 14 recording",
    )
    def test_recording_and_solver(self):
        s = motion.extract(motion.TRACKS.parents[1] / "extrinsics.json")
        self.assertEqual(len(s["peaks"]), 16)
        self.assertFalse({"activation", "adc", "force_n"} & s.keys())
        np.testing.assert_allclose(
            s["points_shoulder_m"][:, 4::4], s["T_shoulder_distal"][:, :, :3, 3]
        )
        np.testing.assert_allclose(
            np.linalg.det(s["T_shoulder_distal"][:, :, :3, :3]), 1, atol=1e-7
        )
        with patch.object(
            motion, "solve_skeleton_replay", wraps=motion.solve_skeleton_replay
        ) as solve:
            result = motion.retarget(s)
            for call in solve.call_args_list:
                self.assertIsNone(call.kwargs.get("tactile_guide"))
                self.assertIsNotNone(call.kwargs["motion_task"])
        q = result["q_rad"]
        self.assertEqual(q.shape, (48, 22))
        self.assertTrue(np.isfinite(q).all())
        self.assertLess(np.max(abs(q[0] - q[-1])), 2 * np.max(abs(np.diff(q, axis=0))))
