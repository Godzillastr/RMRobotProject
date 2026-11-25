"""轨迹校验及调度测试；真实 NPZ/JSON 文件和确定性时钟。"""
import importlib
import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

NAMES = [f'right_{f}_joint_{i}' for f, n in
         [('thumb', 4), ('index', 3), ('middle', 3), ('ring', 3), ('little', 3)]
         for i in range(1, n + 1)]


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Hand:
    side = 'right'

    def __init__(self, clock):
        self.clock = clock
        self.targets = []
        self.after_send = lambda: None
        self.limit = 1.

    def is_connected(self):
        return True

    def is_enabled(self):
        return True

    def get_joint_limits(self):
        return ((-.5, self.limit),) * 16

    def move_joints(self, q, speed=1.):
        self.targets.append((self.clock(), tuple(q)))
        self.after_send()

    def wait_commands(self):
        pass


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = importlib.import_module('modules.hand.trajectory')

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = dict(handedness='right', units=dict(angle='rad', time='s'),
                             control_names=NAMES, joint_names=NAMES,
                             joint_limits_rad=[[-.5, 1.]] * 16)
        self.arrays = dict(times=np.array([0., .02, .04, .06]),
                           controls=np.array([[.1] * 16, [.2] * 16, [.3] * 16, [.4] * 16]),
                           valid=np.array([True, False, True, False]),
                           frame_numbers=np.array([11, 12, 13, 14]))
        self.clock = Clock()
        self.hand = Hand(self.clock)

    def load(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        np.savez(self.root / 'trajectory.npz', **self.arrays)
        return self.api.TrajectoryPlayer.load(self.root)

    def test_replay_sends_valid_frames_and_preserves_trailing_duration(self):
        player = self.load()
        result = player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(len(self.hand.targets), 2)
        self.assertEqual(self.hand.targets[0][1], (.1,) * 16)
        self.assertEqual(self.hand.targets[1][1], (.3,) * 16)
        self.assertAlmostEqual(self.hand.targets[1][0], 100.04)
        self.assertAlmostEqual(self.clock.now, 100.06)
        self.assertEqual(result['submitted_frames'], 2)
        self.assertEqual(result['invalid_frames'], 2)
        self.assertFalse(result['device_confirmed'])
        self.assertEqual(player.get_progress()['state'], 'finished')

    def test_late_frames_skip_to_latest_valid_target(self):
        self.arrays['valid'][:] = True
        player = self.load()
        def delay():
            if len(self.hand.targets) == 1:
                self.clock.now += .05
        self.hand.after_send = delay
        result = player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual([q[0] for _, q in self.hand.targets], [.1, .3, .4])
        self.assertEqual(result['skipped_late_frames'], 1)

    def test_cancel_stops_further_targets_without_sending_zero_or_disabling(self):
        player = self.load()
        self.hand.after_send = player.cancel
        result = player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(len(self.hand.targets), 1)
        self.assertEqual(result['state'], 'cancelled')

    def test_failure_stops_replay_and_retains_failure_report(self):
        player = self.load()
        def fail():
            raise RuntimeError('transport failed')
        self.hand.after_send = fail
        with self.assertRaisesRegex(RuntimeError, 'transport failed'):
            player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(len(self.hand.targets), 1)
        self.assertEqual(player.get_report()['state'], 'failed')

    def test_control_columns_are_reordered_by_names(self):
        self.manifest['control_names'] = list(reversed(NAMES))
        self.arrays['controls'][:] = np.arange(16) * .01
        player = self.load()
        player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(self.hand.targets[0][1],
                         (.15, .14, .13, .12, .11, .10, .09, .08,
                          .07, .06, .05, .04, .03, .02, .01, .0))

    def test_entire_trajectory_checked_against_device_limits_before_first_target(self):
        player = self.load()
        self.hand.limit = .2
        with self.assertRaises(ValueError):
            player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(self.hand.targets, [])

    def test_side_mismatch_and_disabled_hand_do_not_send(self):
        player = self.load()
        self.hand.side = 'left'
        with self.assertRaises(ValueError):
            player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.hand.side = 'right'
        self.hand.is_enabled = lambda: False
        with self.assertRaises(RuntimeError):
            player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(self.hand.targets, [])

    def test_bad_timestamps_or_validity_mask_are_rejected(self):
        for times in ([0., .02, .01, .06], [0., .02, .02, .06], [0., .02, float('nan'), .06]):
            self.arrays['times'] = np.array(times)
            with self.subTest(times=times), self.assertRaises(ValueError):
                self.load()
        self.arrays['times'] = np.array([0., .02, .04, .06])
        self.arrays['valid'] = np.array([1, 0, 1, 0])
        with self.assertRaises(ValueError):
            self.load()

    def test_bad_metadata_and_nonfinite_valid_target_are_rejected(self):
        for key, value in [('handedness', 'double'), ('control_names', NAMES[:-1]),
                           ('units', dict(angle='deg', time='s'))]:
            old = self.manifest[key]
            self.manifest[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()
            self.manifest[key] = old
        self.arrays['controls'][2, 4] = float('nan')
        with self.assertRaises(ValueError):
            self.load()

    def test_invalid_observation_nan_is_accepted_but_never_sent(self):
        self.arrays['controls'][1] = np.nan
        result = self.load().play(self.hand, clock=self.clock, sleep=self.clock.sleep)
        self.assertEqual(result['submitted_frames'], 2)
        self.assertTrue(all(np.isfinite(q).all() for _, q in self.hand.targets))

    def test_play_returns_own_report_when_next_run_starts_after_unlock(self):
        player = self.load()
        second_started = threading.Event()
        release_second = threading.Event()
        second_clock = Clock()
        second_hand = Hand(second_clock)
        results = []
        def connected():
            second_started.set()
            if not release_second.wait(5):
                raise RuntimeError('test timeout')
            return True
        second_hand.is_connected = connected
        def second_run():
            results.append(player.play(second_hand, clock=second_clock, sleep=second_clock.sleep))
        thread = threading.Thread(target=second_run)
        real_lock = threading.Lock()
        class StartNextRunOnRelease:
            first = True
            def acquire(self, blocking=True):
                return real_lock.acquire(blocking=blocking)
            def release(self):
                real_lock.release()
                if self.first:
                    self.first = False
                    thread.start()
                    if not second_started.wait(5):
                        raise RuntimeError('second run did not start')
        player._play_lock = StartNextRunOnRelease()
        try:
            result = player.play(self.hand, clock=self.clock, sleep=self.clock.sleep)
            self.assertIsInstance(result, dict)
            self.assertEqual(result['state'], 'finished')
        finally:
            release_second.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(results), 1)


if __name__ == '__main__':
    unittest.main()
