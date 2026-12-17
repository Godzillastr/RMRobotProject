"""Eye-to-Hand Notebook 的方向、退化运动、真实图像 PnP 和采样检查。"""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


NOTEBOOK = Path(__file__).resolve().parents[1] / 'workflow/calibration/eye_to_hand_calibration.ipynb'


def pose(angles, xyz):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    result[:3, 3] = xyz
    return result


class EyeToHandNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = {}
        if NOTEBOOK.exists():
            for cell in json.loads(NOTEBOOK.read_text())['cells']:
                if 'calibration-api' in cell.get('metadata', {}).get('tags', []):
                    exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), cls.api)

    def api_function(self, name):
        self.assertIn(name, self.api, f'Notebook 尚未提供 {name}')
        return self.api[name]

    def fixture(self):
        # 独立构造物理关系：G_i Y = X C_i；X 是相机到基座，Y 是板到 TCP。
        x = pose([17, -24, 33], [.42, -.35, .81])
        y = pose([-8, 19, 11], [.035, -.018, .125])
        rng = np.random.default_rng(581)
        g = np.array([pose(rng.uniform(-35, 35, 3), rng.uniform(-.3, .3, 3))
                      for _ in range(20)])
        c = np.linalg.inv(x) @ g @ y
        return x, y, g, c

    def test_recovers_camera_to_base_with_unknown_board_mount(self):
        solve = self.api_function('calibrate_eye_to_hand')
        x, y, g, c = self.fixture()
        before = g.copy(), c.copy()
        for method in ('tsai', 'park', 'horaud'):
            with self.subTest(method=method):
                fit = solve(g, c, method=method)
                np.testing.assert_allclose(fit['T_base_camera'], x, atol=1e-8)
                np.testing.assert_allclose(fit['T_tcp_target'], y, atol=1e-8)
                self.assertLess(fit['translation_rms_m'], 1e-8)
                self.assertLess(fit['rotation_rms_rad'], 1e-8)
        np.testing.assert_array_equal(g, before[0])
        np.testing.assert_array_equal(c, before[1])

    def test_rejects_unobservable_or_invalid_pairs(self):
        solve = self.api_function('calibrate_eye_to_hand')
        _, _, g, c = self.fixture()
        single_axis = np.array([pose([0, 0, i*5], [i*.01, 0, .3]) for i in range(8)])
        for bg, ct, kwargs in (
            (g[:2], c[:2], {}), (g, c[:-1], {}),
            (np.repeat(g[:1], 8, axis=0), c[:8], {}),
            (single_axis, c[:8], {}), (g, c, {'method': 'unknown'}),
            (g.astype(complex)+1j, c, {}),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                solve(bg, ct, **kwargs)
        broken = c.copy()
        broken[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            solve(g, broken)

    def test_validation_uses_held_out_board_pose_without_refitting(self):
        evaluate = self.api_function('evaluate_pairs')
        x, y, g, c = self.fixture()
        report = evaluate(g, c, x, y)
        np.testing.assert_allclose(report['translation_errors_m'], 0, atol=1e-12)
        moved = c.copy()
        # A slipped mount cannot be hidden by recomputing the mean on validation data.
        y2 = y.copy()
        y2[:3, 3] += [.01, 0, 0]
        moved = np.linalg.inv(x) @ g @ y2
        report = evaluate(g, moved, x, y)
        np.testing.assert_allclose(report['translation_errors_m'], .01, atol=1e-12)

    def test_detects_rendered_board_and_reports_metre_scale(self):
        detect = self.api_function('estimate_chessboard_pose')
        k = np.array([[850., 0, 480], [0, 850., 360], [0, 0, 1]])
        d = np.zeros(8)
        square = 60
        tiles = np.indices((8, 11)).sum(axis=0) % 2
        board = np.repeat(np.repeat(tiles.astype(np.uint8)*255, square, 0), square, 1)
        board_corners = np.array([[-.02, -.02, 0], [.20, -.02, 0],
                                  [.20, .14, 0], [-.02, .14, 0]], float)
        rvec = np.array([.12, -.17, .07])
        tvec = np.array([-.09, -.06, .65])
        image_points = cv2.projectPoints(board_corners, rvec, tvec, k, d)[0].reshape(4, 2)
        source = np.array([[0, 0], [659, 0], [659, 479], [0, 479]], np.float32)
        h = cv2.getPerspectiveTransform(source, image_points.astype(np.float32))
        image = cv2.warpPerspective(board, h, (960, 720), borderValue=220)
        original = image.copy()
        obs = detect(image, k, d, board_size=(10, 7), square_size=.02)
        self.assertIsNotNone(obs)
        self.assertLess(obs['reprojection_rms_px'], .5)
        self.assertAlmostEqual(obs['T_camera_target'][2, 3], .65, delta=.005)
        np.testing.assert_array_equal(image, original)
        self.assertIsNone(detect(np.full_like(image, 127), k, d))

    def test_static_capture_rejects_motion_and_dimension_changes(self):
        capture = self.api_function('capture_observation')
        class Robot:
            def __init__(self, moving=False):
                self.calls = 0
                self.moving = moving
            def get_pose(self):
                self.calls += 1
                return pose([0, 0, 0], [.01 if self.moving and self.calls > 1 else 0, 0, .3])
        class Camera:
            def read(self, timeout_ms):
                return np.zeros((48, 64, 4), np.uint8), np.zeros((48, 64))
        k = np.array([[60., 0, 32], [0, 60., 24], [0, 0, 1]])
        with self.assertRaises(ValueError):
            capture(Robot(True), Camera(), k, np.zeros(8), image_size=(64, 48), settle_s=0)
        with self.assertRaises(ValueError):
            capture(Robot(), Camera(), k, np.zeros(8), image_size=(640, 480), settle_s=0)
        self.assertIsNone(capture(Robot(), Camera(), k, np.zeros(8),
                                  image_size=(64, 48), settle_s=0))

    def test_successful_static_capture_pairs_pose_and_original_image(self):
        capture = self.api_function('capture_observation')
        # 正视棋盘格：60 px 对应 20 mm，fx=900 时板深度为 0.3 m。
        tiles = np.indices((8, 11)).sum(axis=0) % 2
        board = np.repeat(np.repeat(tiles.astype(np.uint8)*255, 60, 0), 60, 1)
        gray = np.full((600, 800), 220, np.uint8)
        gray[60:540, 70:730] = board
        bgra = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
        tcp = pose([13, -7, 11], [.2, -.3, .4])
        class Robot:
            def get_pose(self):
                return tcp.copy()
        class Camera:
            def read(self, timeout_ms):
                return bgra.copy(), np.zeros((600, 800), np.float32)
        k = np.array([[900., 0, 400], [0, 900., 300], [0, 0, 1]])
        observation = capture(Robot(), Camera(), k, np.zeros(8), image_size=(800, 600), settle_s=0)
        self.assertIsNotNone(observation)
        np.testing.assert_array_equal(observation['T_base_tcp'], tcp)
        np.testing.assert_array_equal(observation['T_base_tcp_after'], tcp)
        np.testing.assert_array_equal(observation['image_bgr'], cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR))
        self.assertAlmostEqual(observation['T_camera_target'][2, 3], .3, delta=.001)
        self.assertEqual(observation['translation_drift_m'], 0)

    def test_samples_round_trip_without_pickle_or_overwriting(self):
        save = self.api_function('save_samples')
        load = self.api_function('load_samples')
        _, _, g, c = self.fixture()
        records = [dict(T_base_tcp=bg, T_camera_target=ct, role='train',
                        reprojection_rms_px=.12, captured_at='2026-12-09T15:00:00+08:00')
                   for bg, ct in zip(g, c)]
        config = dict(board_size=[10, 7], square_size_m=.02)
        k = np.eye(3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'samples.npz'
            save(path, records, k, np.zeros(8), config)
            restored, rk, rd, rc = load(path)
            np.testing.assert_allclose(np.array([r['T_base_tcp'] for r in restored]), g)
            np.testing.assert_array_equal(rk, k)
            self.assertEqual(rc, config)
            self.assertEqual(restored[0]['role'], 'train')
            with self.assertRaises(FileExistsError):
                save(path, records, k, np.zeros(8), config)


if __name__ == '__main__':
    unittest.main()
