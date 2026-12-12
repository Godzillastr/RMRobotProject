"""Known rigid motions catch centre-offset, axis and quaternion-order errors."""
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]


class CubeReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'mocap_raw.jsonl'
        self.rows = []
        self.centres = np.array([[.1, .2, .3], [.12, .23, .29]])
        self.cube_rotations = np.stack([
            (Rotation.from_euler('z', angle, degrees=True)
             * Rotation.from_euler('x', -90, degrees=True)).as_matrix()
            for angle in (0, 90)])
        self.local_markers = np.array([[-.019, .019, .0275],
                                       [-.019, -.019, .0275],
                                       [.019, -.019, .0275]])
        attachment = Rotation.from_euler('xyz', [17, -28, 39], degrees=True).as_matrix()
        for i, (centre, rotation) in enumerate(zip(self.centres, self.cube_rotations)):
            rigid_pos = centre + rotation @ [.007, -.004, .011]
            q = Rotation.from_matrix(rotation @ attachment).as_quat()
            markers = self.local_markers @ rotation.T + centre
            self.rows.append(dict(received_monotonic_ns=10_000_000_000 + i * 1_000_000_000,
                                  data=dict(frame_number=41+i,
                                            rigid_bodies=[dict(id=1, name='Rigid2', is_tracked=True,
                                                               **dict(zip(('x','y','z'), rigid_pos*1000)),
                                                               **dict(zip(('qx','qy','qz','qw'), q)))],
                                            markers=[dict(id=20100+j, **dict(zip(('x','y','z'), p*1000)))
                                                     for j, p in enumerate(markers)])))
        self.write_rows()

    def write_rows(self):
        self.path.write_text(''.join(json.dumps(row)+'\n' for row in self.rows))

    def api(self):
        try:
            return importlib.import_module('modules.mocap_cube')
        except ModuleNotFoundError:
            self.fail('尚未实现方块三球标定模块')

    def trajectory(self, **kwargs):
        api = self.api()
        return api.reconstruct(api.load_recording(self.path), **kwargs)

    def test_recovers_geometric_centre_despite_offset_rigid_origin(self):
        t = self.trajectory()
        np.testing.assert_allclose(t.cube_position_m, [[.1,-.3,.2],[.12,-.29,.23]], atol=1e-12)
        np.testing.assert_allclose(t.time_s, [0.,1.])
        self.assertAlmostEqual(t.calibration['edge_inset_m'], .006)
        np.testing.assert_allclose(np.linalg.det(t.cube_rotation), [1,1], atol=1e-12)
        # All three balls sit 27.5 mm above the centre in the first frame.
        np.testing.assert_allclose(t.markers_m[0,:,2], [.2275]*3, atol=1e-12)
        np.testing.assert_allclose(t.calibration['layout_residual_m'], [0,0,0], atol=1e-12)

    def test_ball_radius_and_adhesive_move_centre_into_the_solid(self):
        t = self.trajectory(ball_radius_m=.004, adhesive_height_m=.001)
        np.testing.assert_allclose(t.cube_position_m[0], [.1,-.3,.1975], atol=1e-12)

    def test_interpolates_translation_and_rotation_without_quaternion_lerp(self):
        api = self.api()
        t = self.trajectory()
        sample = api.sample_trajectory(t, .5)
        np.testing.assert_allclose(sample.position_m, [.11,-.295,.215], atol=1e-12)
        relative = sample.rotation @ t.cube_rotation[0].T
        # Mocap world +Z becomes simulation -Y: midpoint is a -45 deg Y turn.
        np.testing.assert_allclose(relative, Rotation.from_euler('y', -45, degrees=True).as_matrix(),
                                   atol=1e-12)
        np.testing.assert_allclose(api.sample_trajectory(t, -10).position_m, t.cube_position_m[0])
        np.testing.assert_allclose(api.sample_trajectory(t, 10).position_m, t.cube_position_m[-1])

    def test_rejects_missing_duplicate_untracked_nonfinite_and_bad_quaternion(self):
        api = self.api()
        original = json.dumps(self.rows)
        mutations = [
            lambda f: f['markers'].pop(),
            lambda f: f['markers'].append(dict(f['markers'][0])),
            lambda f: f['rigid_bodies'].append(dict(f['rigid_bodies'][0])),
            lambda f: f['rigid_bodies'][0].update(is_tracked=False),
            lambda f: f['rigid_bodies'][0].update(qx=0,qy=0,qz=0,qw=0),
            lambda f: f['markers'][0].update(x=float('nan')),
            lambda f: f['markers'][0].update(**{k:f['markers'][1][k] for k in ('x','y','z')}),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                self.rows = json.loads(original)
                mutate(self.rows[1]['data'])
                self.write_rows()
                with self.assertRaisesRegex(ValueError, '42'):
                    api.load_recording(self.path)

    def test_rejects_nonincreasing_time_and_invalid_dimensions(self):
        api = self.api()
        self.rows[1]['received_monotonic_ns'] = self.rows[0]['received_monotonic_ns']
        self.write_rows()
        with self.assertRaisesRegex(ValueError, '42'):
            api.load_recording(self.path)
        self.rows[1]['received_monotonic_ns'] = 11_000_000_000
        self.write_rows()
        for kw in (dict(side_m=0), dict(ball_radius_m=-1), dict(adhesive_height_m=-1),
                   dict(side_m=float('nan'))):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.trajectory(**kw)

    def viewer_api(self):
        try:
            return importlib.import_module('scripts.replay_mocap_cube')
        except ModuleNotFoundError:
            self.fail('尚未实现 MuJoCo 方块导出与回放入口')

    def test_reloadable_scene_places_fifty_mm_cube_and_five_mm_balls(self):
        import mujoco
        viewer = self.viewer_api()
        t = self.trajectory()
        model = mujoco.MjModel.from_xml_string(viewer.scene_xml(t))
        data = mujoco.MjData(model)
        viewer.apply_sample(model, data, t, 0.)
        np.testing.assert_allclose(data.body('cube').xpos, [.1,-.3,.2], atol=1e-12)
        np.testing.assert_allclose(model.geom('cube_surface').size, [.025]*3)
        for identity in (20100,20101,20102):
            self.assertAlmostEqual(model.geom(f'ball_{identity}').size[0], .0025)
        np.testing.assert_allclose(data.geom('ball_20100').xpos, [.081,-.281,.2275], atol=1e-12)
        viewer.apply_sample(model, data, t, 1.)
        np.testing.assert_allclose(data.body('cube').xpos, [.12,-.29,.23], atol=1e-12)
        np.testing.assert_allclose(data.body('measured_20102').xpos, t.markers_m[-1,2], atol=1e-12)

    def test_export_round_trip_and_refuses_existing_destination(self):
        import mujoco
        viewer = self.viewer_api()
        t = self.trajectory()
        output = Path(self.tmp.name) / 'export'
        viewer.export_recording(t, output)
        loaded = viewer.load_export(output)
        np.testing.assert_array_equal(loaded.time_s, t.time_s)
        np.testing.assert_array_equal(loaded.cube_rotation, t.cube_rotation)
        np.testing.assert_array_equal(loaded.markers_m, t.markers_m)
        model = mujoco.MjModel.from_xml_path(str(output/'scene.xml'))
        self.assertEqual(model.nmocap, 4)
        with self.assertRaises(FileExistsError):
            viewer.export_recording(t, output)
        self.assertEqual(json.loads((output/'calibration.json').read_text())['ball_radius_m'], .0025)
        with np.load(output/'trajectory.npz', allow_pickle=False) as archive:
            values = {k:archive[k] for k in archive.files}
        values['cube_rotation'][0,0,0] = 5.
        np.savez_compressed(output/'trajectory.npz', **values)
        with self.assertRaises(ValueError):
            viewer.load_export(output)

    def test_playback_pause_speed_restart_and_loop(self):
        clock = self.viewer_api().Playback()
        clock.advance(.2, 1.)
        self.assertAlmostEqual(clock.time_s, .2)
        clock.key(32)
        clock.advance(.8, 1.)
        self.assertAlmostEqual(clock.time_s, .2)
        clock.key(32)
        clock.key(61)
        clock.advance(.2, 1.)
        self.assertAlmostEqual(clock.time_s, .6)
        clock.advance(.3, 1.)
        self.assertAlmostEqual(clock.time_s, .2)
        clock.key(82)
        self.assertEqual(clock.time_s, 0.)


if __name__ == '__main__':
    unittest.main()
