import unittest
from pathlib import Path
import tempfile
import json

import numpy as np
from scipy.spatial.transform import Rotation
from modules.massage.primitive import shoulder_frame


class ShoulderFrameTest(unittest.TestCase):
    def test_camera_chain(self):
        from scripts import track_massage_rgbd as rgbd

        data = dict(hand_z_up_m=np.zeros((2, 22, 3)))
        tcp = np.eye(4)
        tcp[:3, :3] = Rotation.from_euler("z", 0.6).as_matrix()
        tcp[:3, 3] = [0.2, 0.3, 0.4]
        base = np.asarray(json.loads(rgbd.BASE.read_text())["T_mocap_base"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cal.json"
            path.write_text(json.dumps(dict(T_base_tcp=tcp.tolist())))
            mc = rgbd.camera_transforms(data, path)
            np.testing.assert_allclose(mc[0], base @ tcp @ rgbd.TCP_CAMERA)
            path.write_text(json.dumps(dict(T_mocap_camera=mc.tolist())))
            np.testing.assert_allclose(rgbd.camera_transforms(data, path), mc)
            path.write_text(json.dumps(dict(T_mocap_camera=np.zeros((4, 4)).tolist())))
            with self.assertRaises(ValueError):
                rgbd.camera_transforms(data, path)

    def test_common_translation_cancels(self):
        mc = np.tile(np.eye(4), (2, 1, 1))
        mc[1, :3, 3] = [0.12, 0.34, 0.56]
        shoulders = np.tile([[-0.3, 0, 0.6], [0, 0, 0.6]], (2, 1, 1))
        origins, rot = shoulder_frame(mc, shoulders)
        np.testing.assert_allclose(
            origins, [[0, -0.6, 0], [0.12, -1.16, 0.34]], atol=1e-10
        )
        np.testing.assert_allclose(rot, np.tile(np.eye(3), (2, 1, 1)), atol=1e-10)
        with self.assertRaises(ValueError):
            shoulder_frame(mc, np.zeros_like(shoulders))
