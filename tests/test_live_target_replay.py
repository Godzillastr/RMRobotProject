"""Check coordinate and playback boundaries without a controller or GUI."""

from pathlib import Path
import argparse
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/replay_rm65_gaia_live_target.py'
sys.path.insert(0, str(SCRIPT.parent))


class LiveTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = runpy.run_path(str(SCRIPT))

    def test_live_target_composes_calibration_with_selected_rigid_pose(self):
        cal = np.array([[0, -1, 0, .1], [1, 0, 0, -.2], [0, 0, 1, .3], [0, 0, 0, 1]])
        q = np.sqrt(.5)
        body = dict(id=3, name='Rigid1', is_tracked=True, x=100, y=200, z=300, qx=q, qy=0, qz=0, qw=q)
        frame = dict(rigid_bodies=[dict(body, name='Rigid', id=4, y=900), body])
        pose = self.api['target_in_base'](frame, cal, .001, 'Rigid1', None)
        np.testing.assert_allclose(pose[:3, 3], [-.1, -.1, .6], atol=1e-12)
        np.testing.assert_allclose(pose[:3, :3], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], atol=1e-12)

    def test_missing_or_untracked_target_never_substitutes_other_rigid(self):
        rigid = dict(id=4, name='Rigid', is_tracked=True, x=0, y=0, z=0, qx=0, qy=0, qz=0, qw=1)
        for bodies in ([rigid], [rigid, dict(rigid, id=3, name='Rigid1', is_tracked=False)]):
            with self.assertRaises(ValueError):
                self.api['target_in_base'](dict(rigid_bodies=bodies), np.eye(4), .001, 'Rigid1', None)

    def test_pose_change_detects_drift_and_missing_data(self):
        moved = np.eye(4)
        moved[1, 3] = .011
        valid = self.api['target_still_current']
        self.assertTrue(valid(np.eye(4), np.eye(4)))
        self.assertFalse(valid(np.eye(4), moved))
        self.assertFalse(valid(np.eye(4), None))

    def test_close_fingertips_do_not_accept_a_wrong_hand_orientation(self):
        import replay_rm65_gaia_live_target as live
        action=dict(hand_valid=np.ones(3,dtype=bool),tip_error_mm=np.zeros((3,5)),
                    error_mm_deg=np.array([[0.,60.],[0.,60.],[0.,60.]]))
        args=argparse.Namespace(start=0.,end=1.,retarget_method='skeleton')
        with patch.object(live.replay,'build',return_value=action):
            with self.assertRaisesRegex(ValueError,'手腕朝向'):
                live.build_action(None,np.eye(4),np.zeros(26),args)
        action['error_mm_deg'][:,1]=20.
        with patch.object(live.replay,'build',return_value=action):
            self.assertIs(live.build_action(None,np.eye(4),np.zeros(26),args),action)


if __name__ == '__main__':
    unittest.main()
