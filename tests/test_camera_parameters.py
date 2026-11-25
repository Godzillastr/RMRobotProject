"""模拟 SDK 验证内参、畸变与外参缓存生命周期，不导入真实设备 SDK。"""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cv2  # 在临时 sys.modules 替换前加载，避免原生扩展被移除后重复初始化。


ROOT = Path(__file__).resolve().parents[1]
KEYS = ('k1', 'k2', 'p1', 'p2', 'k3', 'k4', 'k5', 'k6')


class CameraParametersTest(unittest.TestCase):
    def setUp(self):
        sdk = SimpleNamespace(Context=Mock(), OBLogLevel=SimpleNamespace(WARNING=1, FATAL=2))
        self.pipeline = Mock()
        self.extrinsic = SimpleNamespace(
            rot=np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=np.float32),
            transform=np.array([25., -50., 100.], dtype=np.float32))
        self.pipeline.get_camera_param.return_value = SimpleNamespace(transform=self.extrinsic)
        self.vendor = SimpleNamespace(
            Pipeline=Mock(return_value=self.pipeline), Config=Mock(), sdk=sdk,
            OBFormat=SimpleNamespace(BGRA='BGRA'),
            OBSensorType=SimpleNamespace(COLOR_SENSOR='color', DEPTH_SENSOR='depth'))
        spec = importlib.util.spec_from_file_location('camera_parameter_test_module', ROOT / 'modules/camera/dabai.py')
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'vendor.orbbec': self.vendor}):
            spec.loader.exec_module(self.module)
        self.profiles = {}
        self.default_color = Mock()
        self.default_color.get_width.return_value = 640
        self.default_color.get_height.return_value = 480
        self.default_color.get_fps.return_value = 30
        lists = {}
        for stream, scale in (('color', 1.), ('depth', 2.)):
            profile = Mock()
            profile.get_intrinsic.return_value = SimpleNamespace(
                width=640, height=480, fx=600., fy=600., cx=320., cy=240.)
            profile.get_distortion.return_value = SimpleNamespace(
                **{key: scale * (i + 1) / 100 for i, key in enumerate(KEYS)})
            self.profiles[stream] = profile
            lists[stream] = Mock()
            lists[stream].get_default_video_stream_profile.return_value = self.default_color if stream == 'color' else profile
            lists[stream].get_video_stream_profile.return_value = profile
        self.pipeline.get_stream_profile_list.side_effect = lists.__getitem__
        self.thread = Mock()
        self.thread.is_alive.return_value = False
        thread_patch = patch.object(self.module.threading, 'Thread', return_value=self.thread)
        thread_patch.start()
        self.addCleanup(thread_patch.stop)
        mkdir_patch = patch.object(self.module.Path, 'mkdir')
        mkdir_patch.start()
        self.addCleanup(mkdir_patch.stop)
        self.camera = self.module.OrbbecCamera()
        self.addCleanup(self.camera.stop)

    def test_lifecycle_and_stream_validation(self):
        for getter in (self.camera.get_intrinsics, self.camera.get_distortion):
            with self.assertRaises(RuntimeError):
                getter()
            with self.assertRaises(ValueError):
                getter('infrared')
        self.camera.start()
        self.assertEqual(set(self.camera.get_distortion()), set(KEYS))
        self.assertNotEqual(self.camera.get_distortion('color'), self.camera.get_distortion('depth'))
        self.camera.stop()
        for getter in (self.camera.get_intrinsics, self.camera.get_distortion):
            with self.assertRaises(RuntimeError):
                getter()

    def test_selected_profile_copy_and_no_repeat_sdk_reads(self):
        self.camera.start()
        original = self.camera.get_distortion()
        edited = self.camera.get_distortion()
        edited['k1'] = 999
        self.profiles['color'].get_distortion.return_value.k1 = 123
        self.assertEqual(self.camera.get_distortion(), original)
        self.camera.start()
        for profile in self.profiles.values():
            profile.get_distortion.assert_called_once()
            profile.get_intrinsic.assert_called_once()
        self.default_color.get_distortion.assert_not_called()
        self.vendor.Pipeline.assert_called_once()
        self.camera.stop()
        self.camera.start()
        self.assertEqual(self.camera.get_distortion()['k1'], 123.)
        self.assertEqual(self.profiles['color'].get_distortion.call_count, 2)

    def test_sdk_failure_clears_caches_and_can_restart(self):
        error = RuntimeError('distortion unavailable')
        self.profiles['depth'].get_distortion.side_effect = error
        with self.assertLogs(self.module.logger, level='ERROR'):
            with self.assertRaises(RuntimeError) as caught:
                self.camera.start()
        self.assertIs(caught.exception, error)
        self.pipeline.start.assert_not_called()
        self.pipeline.stop.assert_called_once()
        for getter in (self.camera.get_intrinsics, self.camera.get_distortion):
            with self.assertRaises(RuntimeError):
                getter()
        self.profiles['depth'].get_distortion.side_effect = None
        self.camera.start()
        self.assertEqual(len(self.camera.get_distortion()), 8)

    def test_invalid_and_zero_distortion(self):
        for bad in (float('nan'), float('inf')):
            self.profiles['color'].get_distortion.return_value.k4 = bad
            with self.assertLogs(self.module.logger, level='ERROR'):
                with self.assertRaisesRegex(ValueError, 'color.*畸变'):
                    self.camera.start()
            with self.assertRaises(RuntimeError):
                self.camera.get_distortion()
        self.profiles['color'].get_distortion.return_value = SimpleNamespace(**dict.fromkeys(KEYS, 0.))
        self.camera.start()
        self.assertEqual(self.camera.get_distortion(), dict.fromkeys(KEYS, 0.))

    def test_extrinsics_depth_to_color_meters_and_cache_lifecycle(self):
        with self.assertRaises(RuntimeError):
            self.camera.get_extrinsics()
        self.camera.start()
        expected = np.array([[0., -1., 0., .025], [1., 0., 0., -.05],
                             [0., 0., 1., .1], [0., 0., 0., 1.]])
        actual = self.camera.get_extrinsics()
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(actual @ [1., 2., 3., 1.], [-1.975, .95, 3.1, 1.])
        actual[:] = 0
        self.extrinsic.transform[0] = 75
        self.extrinsic.rot[:] = np.eye(3)
        self.camera.start()
        np.testing.assert_allclose(self.camera.get_extrinsics(), expected, atol=1e-12)
        self.pipeline.get_camera_param.assert_called_once()
        self.assertLess(self.pipeline.method_calls.index(('start', (self.vendor.Config.return_value,), {})),
                        self.pipeline.method_calls.index(('get_camera_param', (), {})))
        self.camera.stop()
        with self.assertRaises(RuntimeError):
            self.camera.get_extrinsics()
        self.camera.start()
        np.testing.assert_allclose(self.camera.get_extrinsics()[:3, 3], [.075, -.05, .1])
        np.testing.assert_allclose(self.camera.get_extrinsics()[:3, :3], np.eye(3))

    def test_extrinsics_native_precision_becomes_strict_rotation(self):
        self.extrinsic.rot = np.array([[.8660254, -.5000001, 0.],
                                      [.5000001, .8660254, 0.], [0., 0., 1.]], dtype=np.float32)
        self.camera.start()
        rotation = self.camera.get_extrinsics()[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12, rtol=0)
        self.assertAlmostEqual(np.linalg.det(rotation), 1., places=12)
        np.testing.assert_allclose(rotation, self.extrinsic.rot, atol=1e-6, rtol=0)

    def test_invalid_extrinsics_stop_pipeline_without_publishing_parameters(self):
        cases = (
            (np.zeros((3, 3)), np.zeros(3)),
            (np.diag([-1., 1., 1.]), np.zeros(3)),
            (np.diag([1.01, 1., 1.]), np.zeros(3)),
            (np.full((3, 3), np.nan), np.zeros(3)),
            (np.eye(3), np.array([0., np.inf, 0.])),
            (np.ones((2, 3)), np.zeros(3)),
            (np.eye(3), np.zeros(2)),
        )
        for rotation, translation in cases:
            with self.subTest(rotation=rotation, translation=translation):
                self.extrinsic.rot = rotation
                self.extrinsic.transform = translation
                with self.assertLogs(self.module.logger, level='ERROR'):
                    with self.assertRaises(ValueError):
                        self.camera.start()
                for getter in (self.camera.get_intrinsics, self.camera.get_distortion,
                               self.camera.get_extrinsics):
                    with self.assertRaises(RuntimeError):
                        getter()
        self.assertEqual(self.pipeline.stop.call_count, len(cases))
        self.thread.start.assert_not_called()

    def test_extrinsic_sdk_failure_preserves_error_and_allows_restart(self):
        error = RuntimeError('extrinsics unavailable')
        self.pipeline.get_camera_param.side_effect = error
        with self.assertLogs(self.module.logger, level='ERROR'):
            with self.assertRaises(RuntimeError) as caught:
                self.camera.start()
        self.assertIs(caught.exception, error)
        self.pipeline.stop.assert_called_once()
        for getter in (self.camera.get_intrinsics, self.camera.get_distortion,
                       self.camera.get_extrinsics):
            with self.assertRaises(RuntimeError):
                getter()
        self.pipeline.get_camera_param.side_effect = None
        self.camera.start()
        self.assertEqual(self.camera.get_extrinsics().shape, (4, 4))

    def test_thread_start_failure_clears_extrinsics(self):
        self.thread.start.side_effect = RuntimeError('cannot start thread')
        with self.assertLogs(self.module.logger, level='ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'cannot start thread'):
                self.camera.start()
        with self.assertRaises(RuntimeError):
            self.camera.get_extrinsics()
        self.pipeline.stop.assert_called_once()

    def test_pipeline_start_failure_does_not_publish_parameters(self):
        self.pipeline.start.side_effect = RuntimeError('cannot start')
        with self.assertLogs(self.module.logger, level='ERROR'):
            with self.assertRaisesRegex(RuntimeError, 'cannot start'):
                self.camera.start()
        for getter in (self.camera.get_intrinsics, self.camera.get_distortion):
            with self.assertRaises(RuntimeError):
                getter()


if __name__ == '__main__':
    unittest.main()
