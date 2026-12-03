import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/view_rm65_mocap_live.py'


class LiveRobotMocapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = runpy.run_path(str(SCRIPT))

    def test_marker_coordinates_apply_metres_rotation_and_translation(self):
        transform = [[0, -1, 0, .1], [1, 0, 0, -.2], [0, 0, 1, .3], [0, 0, 0, 1]]
        frame = [[107449, 10, 20, 30], [9, 0, 0, 0]]
        markers = self.api['marker_positions'](frame, np.array(transform), .001, {107449})
        self.assertEqual([identity for identity, _ in markers], [107449])
        np.testing.assert_allclose(markers[0][1], [.08, -.19, .33])

    def test_live_file_selection_excludes_demo_and_raw_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            session = root/'session'
            session.mkdir()
            old = session/'base_pose_calibration_old.json'
            latest = session/'base_pose_calibration_current.json'
            demo = session/'base_pose_calibration_demo.json'
            for path, source, stamp in ((old, 'hardware', '2026-11-28T12:01:00Z'),
                                        (latest, 'hardware', '2026-11-29T12:01:00Z'),
                                        (demo, 'demo', '2026-11-29T13:00:00Z')):
                path.write_text(json.dumps(dict(data_source=source, created_utc=stamp,
                                                transform_translation_unit='m',
                                                T_base_mocap=np.eye(4).tolist())))
            (session/'P001.json').write_text('{}')
            self.assertEqual(self.api['latest_calibration'](root), latest)
            with self.assertRaises(ValueError):
                self.api['load_calibration'](demo)

    def test_stale_mocap_data_is_not_drawn_as_current(self):
        fresh = self.api['fresh_payload']
        self.assertEqual(fresh((10., []), 10.1, .5), [])
        self.assertIsNone(fresh((10., [[7, 0, 0, 0]]), 10.6, .5))


if __name__ == '__main__':
    unittest.main()
