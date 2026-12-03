"""Verify real SDK marker classification/decoding without requiring a server."""

from pathlib import Path
import runpy
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/base_mount_mocap.py'
SCHEMA = (Path.home() / '文档/Hand_Motion/Hand_data/resources/sdk/hdx/'
          'fzmotion/LusterFrameStruct.desc')


def marker(identity, name, x, y, z):
    return dict(id=identity, name=name, x=x, y=y, z=z)


class MocapBaseInputTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), '缺少动捕接收工具')
        self.api = runpy.run_path(str(SCRIPT))
        self.free = [marker(101, 'Marker101', 150, 50, 200),
                     marker(102, 'Marker102', 100, 55, 250),
                     marker(103, 'Marker103', 50, 48, 200)]

    def test_selects_free_markers_and_excludes_rigid_marker_points(self):
        frame = dict(frame_number=5, rigid_bodies=[dict(id=0, name='Rigid1')],
                     markers=[marker(20000, 'RigidMarker20000', 9, 9, 9),
                              self.free[2], self.free[0], self.free[1]])
        points, info = self.api['select_points'](frame)
        self.assertEqual({tuple(p) for p in points},
                         {(150, 50, 200), (100, 55, 250), (50, 48, 200)})
        self.assertEqual({m['id'] for m in info['markers']}, {101, 102, 103})
        self.assertEqual(info['frame_number'], 5)

    def test_more_or_fewer_than_three_free_markers_are_not_arbitrarily_selected(self):
        for markers in (self.free[:2], self.free + [marker(104, 'Marker104', 1, 2, 3)]):
            with self.subTest(count=len(markers)), self.assertRaises(ValueError):
                self.api['select_points'](dict(frame_number=1, markers=markers))

    def test_unnamed_points_are_supported_without_id_range_assumptions(self):
        markers = [dict(m, id=i, name='') for i, m in zip((1, 20000, 800000), self.free)]
        points, _ = self.api['select_points'](dict(frame_number=1, markers=markers))
        self.assertEqual(points[0], [150, 50, 200])

    def test_explicit_ids_allow_nonstandard_point_names(self):
        markers = [dict(m, name='base-point') for m in self.free]
        frame = dict(frame_number=1, markers=markers)
        with self.assertRaises(ValueError):
            self.api['select_points'](frame)
        points, _ = self.api['select_points'](frame, marker_ids=[103, 101, 102])
        self.assertEqual(points, [[50, 48, 200], [150, 50, 200], [100, 55, 250]])

    def test_missing_duplicate_or_nonfinite_selected_markers_are_rejected(self):
        cases = [self.free[:2], [self.free[0], self.free[0], self.free[2]],
                 [self.free[0], self.free[1], dict(self.free[2], x=float('nan'))]]
        for markers in cases:
            with self.subTest(markers=markers), self.assertRaises(ValueError):
                self.api['select_points'](dict(frame_number=1, markers=markers),
                                          marker_ids=[101, 102, 103])

    def test_stationary_sampler_uses_distinct_frames_and_converts_metres(self):
        frames = [dict(frame_number=n, markers=[marker(7, 'Marker7', x, .1, .3)])
                  for n, x in [(10, .2000), (10, .5000), (11, .2002), (12, .1998)]]
        result = self.api['sample_marker_frames'](frames, 7, count=3, unit='m')
        self.assertEqual(result['frame_numbers'], [10, 11, 12])
        self.assertAlmostEqual(result['position_mocap_mm'][0], 200)
        self.assertAlmostEqual(result['position_mocap_mm'][1], 100)
        self.assertEqual(result['marker_id'], 7)

    def test_stationary_sampler_rejects_motion_resets_and_missing_id(self):
        moving = [dict(frame_number=n, markers=[marker(7, '', n*10, 0, 0)]) for n in (1, 2, 3)]
        reset = [dict(frame_number=n, markers=[marker(7, '', 0, 0, 0)]) for n in (10, 1, 2)]
        missing = [dict(frame_number=n, markers=[marker(8, '', 0, 0, 0)]) for n in (1, 2, 3)]
        for frames in (moving, reset, missing):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self.api['sample_marker_frames'](frames, 7, count=3)

    @unittest.skipUnless(SCHEMA.is_file(), '本机未提供供应商 Protobuf 描述文件')
    def test_actual_vendor_packet_decodes_and_selects_free_points(self):
        frame_type = self.api['load_frame_type'](SCHEMA)
        raw = frame_type()
        raw.FrameId = 77
        raw.rigidBodys.add(Id=0, Name='Rigid1', IsTrack=True, qw=1)
        for m in self.free + [marker(20000, 'RigidMarker20000', 9, 9, 9)]:
            raw.markers.add(Id=m['id'], Name=m['name'], X=m['x'], Y=m['y'], Z=m['z'])
        frame = self.api['decode_packet'](raw.SerializeToString(), frame_type)
        points, info = self.api['select_points'](frame)
        self.assertEqual(info['frame_number'], 77)
        self.assertEqual(points, [[150, 50, 200], [100, 55, 250], [50, 48, 200]])
        with self.assertRaises(ValueError):
            self.api['decode_packet'](b'', frame_type)

    @unittest.skipUnless(SCHEMA.is_file(), '本机未提供供应商 Protobuf 描述文件')
    def test_decoder_preserves_rigid_orientation_and_both_skeleton_categories(self):
        frame_type = self.api['load_frame_type'](SCHEMA)
        raw = frame_type()
        raw.FrameId = 42
        raw.rigidBodys.add(Id=0, Name='Rigid1', IsTrack=True, X=100, qw=1)
        hand = raw.customSkeleton.add(Id=2, Name='RightHand', Type=1)
        hand.customSkeletonBones.add(Id=0, Name='wrist', ParentId=-1, X=10, qw=1, Confidence=1)
        hand.customSkeletonBones.add(Id=1, Name='tip', ParentId=0, X=20, qw=1, Confidence=.8)
        body = raw.skeletons.add(Id=3, Name='Body', IsTrack=True)
        body.skeletonBones.add(Id=0, Name='root', ParentId=-1, qw=1, Confidence=1)
        data = self.api['decode_packet'](raw.SerializeToString(), frame_type)
        self.assertEqual(data['rigid_bodies'][0]['qw'], 1)
        self.assertEqual(data['rigid_bodies'][0]['x'], 100)
        self.assertEqual(data['custom_skeletons'][0]['bones'][1]['parent_id'], 0)
        self.assertAlmostEqual(data['custom_skeletons'][0]['bones'][1]['confidence'], .8)
        self.assertEqual(data['skeletons'][0]['name'], 'Body')


if __name__ == '__main__':
    unittest.main()
