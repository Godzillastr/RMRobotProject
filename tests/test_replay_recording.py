import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import DEFAULT, patch

import numpy as np

import replay_recording as recording


class RecordingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source, wrist = root / 'source.jsonl', root / 'wrist.npz'
        self.path = root / 'recording.json'
        source.write_text('{}\n')
        times = np.array([33., 33.98, 34., 68., 68.01])
        frames = np.arange(100, 105)
        np.savez(wrist, time_s=times, frame_numbers=frames,
                 position_mm=np.zeros((5, 3)), rotation_object_hand=np.tile(np.eye(3), (5, 1, 1)),
                 valid=np.ones(5, dtype=bool))
        indices = np.arange(1, 5)
        self.hand = dict(source_indices=indices, times=times[indices], frame_numbers=frames[indices],
                         valid=np.ones(4, dtype=bool), angles=np.zeros((4, 20)),
                         human_points=np.zeros((4, 21, 3)))
        self.manifest = dict(schema_version=1, session='recording', source=str(source),
                             wrist=str(wrist), hand_dir=str(root), start_s=33.99, end_s=68.,
                             unit='mm', rigid_name='Rigid1', rigid_id=3,
                             marker_ids=[20300, 20301, 20302], hand_name='RightHandSys1')
        (root / 'manifest.json').write_text(json.dumps(dict(source=str(source))))
        self.write()

    def write(self):
        root = self.path.parent
        np.savez(root / 'trajectory.npz', **self.hand)
        for key, path in [('source', Path(self.manifest['source'])), ('wrist', Path(self.manifest['wrist'])),
                          ('hand_trajectory', root / 'trajectory.npz'), ('hand_manifest', root / 'manifest.json')]:
            self.manifest[f'{key}_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.path.write_text(json.dumps(self.manifest))

    def test_resolve_manifest_on_original_clock(self):
        args = argparse.Namespace(recording=self.path, start=None, end=None)
        recording.resolve_recording(args)
        self.assertEqual((args.start, args.end), (33.99, 68.))
        self.assertEqual(args.recording_inputs.rigid_id, 3)

    def test_resolve_legacy_defaults(self):
        args = argparse.Namespace(start=None, end=None)
        recording.resolve_recording(args)
        self.assertEqual((args.start, args.end, args.recording_inputs), (11.85, 12.70, None))

    def test_reject_digest_mismatch(self):
        Path(self.manifest['source']).write_text('edited')
        with self.assertRaisesRegex(ValueError, 'source_sha256'):
            recording.load_recording(self.path)

    def test_reject_hand_time_inconsistent_with_full_source(self):
        self.hand['times'][1] += .001
        self.write()
        with self.assertRaisesRegex(ValueError, 'times'):
            recording.load_recording(self.path)

    def test_reject_invalid_source_indices(self):
        for indices in ([1, 1, 3, 4], [-1, 2, 3, 4], [1, 2, 3, 5]):
            with self.subTest(indices=indices):
                self.hand['source_indices'] = np.array(indices)
                self.write()
                with self.assertRaisesRegex(ValueError, 'source_indices'):
                    recording.load_recording(self.path)

    def test_reject_mismatched_frames(self):
        self.hand['frame_numbers'][0] += 1
        self.write()
        with self.assertRaisesRegex(ValueError, 'frame_numbers'):
            recording.load_recording(self.path)

    def test_reject_nonfinite_hand_array(self):
        self.hand['human_points'][-1, 0, 0] = np.nan
        self.write()
        with self.assertRaisesRegex(ValueError, 'human_points'):
            recording.load_recording(self.path)

    def test_reject_ako_manifest_from_different_source(self):
        (self.path.parent / 'manifest.json').write_text(json.dumps(dict(source='/other.jsonl')))
        self.write()
        with self.assertRaisesRegex(ValueError, 'source 与录制清单'):
            recording.load_recording(self.path)

    def test_reject_invalid_left_and_right_brackets(self):
        for index in (0, 3):
            with self.subTest(index=index):
                self.hand['valid'][:] = True
                self.hand['valid'][index] = False
                self.write()
                with self.assertRaisesRegex(ValueError, 'valid'):
                    recording.load_recording(self.path)

    def test_reject_requested_interval_outside_manifest(self):
        with self.assertRaisesRegex(ValueError, '33.99'):
            recording.load_recording(self.path, start=33.98)

    def test_invalid_recording_stops_hardware_planner_before_connections(self):
        import replay_rm65_gaia_hardware as hardware

        Path(self.manifest['source']).write_text('edited')
        args = argparse.Namespace(recording=self.path, start=None, end=None)
        with patch.multiple(hardware, connect_arm=DEFAULT,
                            connect_hand=DEFAULT,
                            mocap_reader=DEFAULT) as connections:
            with self.assertRaisesRegex(ValueError, 'source_sha256'):
                hardware.plan(args)
        for connection in connections.values():
            connection.assert_not_called()

    def test_build_action_selects_validated_recording_or_legacy_inputs(self):
        import replay_rm65_gaia_live_target as live

        args = argparse.Namespace(recording=self.path, start=None, end=None)
        recording.resolve_recording(args)
        response = dict(tip_error_mm=np.zeros((1, 5)), hand_valid=[True], error_mm_deg=np.zeros((1, 2)))
        with patch.object(live.replay, 'build', return_value=response) as build:
            live.build_action(None, None, None, args)
            self.assertEqual(build.call_args.kwargs.get('retarget_method'), 'skeleton')
            args_list, kwargs = build.call_args
            current = args.recording_inputs
            self.assertEqual(args_list[1:], (current.wrist, current.hand_dir, current.source))
            self.assertEqual((kwargs['start'], kwargs['end'], kwargs['rigid_id']), (33.99, 68., 3))
            self.assertEqual(kwargs['marker_ids'], (20300, 20301, 20302))
            live.build_action(None, None, None, argparse.Namespace(start=11.85, end=12.70))
            self.assertEqual(build.call_args.args[1:], (live.replay.WRIST, live.replay.HAND, live.replay.MOCAP))

    def test_nail_offsets_follow_distal_link_in_both_skeleton_spaces(self):
        from scipy.spatial.transform import Rotation
        from replay_rm65_gaia_demo import wrist_nail_offsets, FINGERS

        turn = Rotation.from_euler('z', 90, degrees=True)
        names = ('RightHand', *(f'{f}{i}' for f in ('Thumb', 'Index', 'Middle', 'Ring')
                                for i in range(1, 5)), 'PinkyLittle', *(f'Pinky{i}' for i in range(1, 5)))
        offsets = np.tile([.01, 0., 0.], (len(FINGERS), 1))
        for space in ('local', 'world'):
            bones = []
            for i, name in enumerate(names):
                # Root and little metacarpal each rotate 90 degrees. Index3 bends independently.
                local_turn = i in (0, 7, 17)
                world_turns = 1 + int(i in (7, 8) or i >= 17)
                q = (turn ** (int(local_turn) if space == 'local' else world_turns)).as_quat()
                bones.append(dict(id=i, name=name, confidence=1., **dict(zip(('qx','qy','qz','qw'), q))))
            frame = dict(custom_skeletons=[dict(name='RightHandSys1', type=1, bones=bones)])
            actual = wrist_nail_offsets(frame, 'RightHandSys1', space, offsets)
            expected = offsets.copy()
            expected[[1, 4]] = [0., .01, 0.]
            np.testing.assert_allclose(actual, expected, atol=1e-15)

    def test_rigid_selection_and_units(self):
        from replay_rm65_gaia_demo import rigid_recording
        frame = {'data': {'frame_number': 101,
                          'rigid_bodies': [dict(id=3, is_tracked=True, x=10., y=0., z=0.,
                                                qx=0., qy=0., qz=0., qw=1.)],
                          'markers': [dict(id=i, x=10., y=0., z=0.) for i in range(20300, 20303)]}}
        source = Path(self.manifest['source'])
        source.write_text(json.dumps(frame) + '\n')
        pos, _, markers, frames = rigid_recording(source, [0], rigid_id=3,
                                                 marker_ids=(20300, 20301, 20302), unit='cm')
        self.assertEqual(frames, [101])
        self.assertAlmostEqual(pos[0, 0], .1)
        self.assertAlmostEqual(markers[0, 0, 0], .1)


if __name__ == '__main__':
    unittest.main()
