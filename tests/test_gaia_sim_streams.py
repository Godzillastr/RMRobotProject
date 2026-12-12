"""Freshness and stream lifecycle must prevent stale or fabricated input."""
import importlib
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np


class StreamTests(unittest.TestCase):
    def test_rigid2_case_does_not_cause_a_tracking_fault(self):
        mailbox = self.api().LatestFrames(required_rigid='rigid2')
        body = dict(name='Rigid2', is_tracked=True, x=0., y=1., z=0., qx=0., qy=0., qz=1., qw=0.)
        mailbox.put(dict(kind='mocap', received_ns=200, data=dict(valid=True, rigid_bodies=[body])))
        self.assertIsNone(mailbox.fault_since(100))

    def api(self):
        try:
            return importlib.import_module('modules.sim_teleop.streams')
        except ModuleNotFoundError:
            self.fail('尚未实现实时数据邮箱')

    def test_adc_preserves_all_45_channels_and_rejects_bad_values(self):
        api = self.api()
        np.testing.assert_array_equal(api.validate_adc(list(range(45))), np.arange(45).reshape(5, 9))
        for values in ([0]*44, [0]*44 + [-1], [0]*44 + [65536], [0]*44 + [float('nan')], [False]*45):
            with self.subTest(values=values[-1]), self.assertRaises(ValueError):
                api.validate_adc(values)

    def test_invalid_new_hand_replaces_old_valid_frame(self):
        mailbox = self.api().LatestFrames()
        mailbox.put(dict(kind='mocap', received_ns=100, data=dict(valid=True)))
        mailbox.put(dict(kind='mocap', received_ns=200, data=dict(valid=False, reason='occluded')))
        self.assertFalse(mailbox.get('mocap', now_ns=250, max_age=.1)['data']['valid'])
        self.assertIsNone(mailbox.get('mocap', now_ns=100_000_201, max_age=.1))
        self.assertIsNone(mailbox.get('mocap', now_ns=150, max_age=.1))
        mailbox.put(dict(kind='mocap', received_ns=120, data=dict(valid=True)))
        self.assertFalse(mailbox.get('mocap', now_ns=250, max_age=.1)['data']['valid'])

    def test_reader_ignores_bad_stdout_and_reaps_process(self):
        api = self.api()
        code = ('import json,time; print("SDK hello",flush=True); '
                'print(json.dumps(dict(kind="glove",received_ns=time.monotonic_ns(),'
                'data=dict(adc=list(range(45))))),flush=True); time.sleep(30)')
        with api.SubprocessSource([sys.executable, '-u', '-c', code]) as source:
            deadline = time.monotonic() + 3
            sample = None
            while sample is None and time.monotonic() < deadline:
                sample = source.frames.get('glove', max_age=3.)
                time.sleep(.01)
            self.assertIsNotNone(sample)
            self.assertEqual(sample['data']['adc'][-1], 44)
            process = source.process
        self.assertIsNotNone(process.poll())
        self.assertFalse(source.thread.is_alive())

    def test_transient_invalid_hand_and_rigid_fault_are_latched(self):
        mailbox = self.api().LatestFrames(required_rigid='Rigid1')
        body = dict(name='Rigid1', is_tracked=True, x=0., y=0., z=0., qx=0., qy=0., qz=0., qw=1.)
        mailbox.put(dict(kind='mocap', received_ns=100, data=dict(valid=True, rigid_bodies=[body])))
        mailbox.put(dict(kind='mocap', received_ns=200, data=dict(valid=False)))
        mailbox.put(dict(kind='mocap', received_ns=300, data=dict(valid=True, rigid_bodies=[body])))
        self.assertIsNotNone(mailbox.fault_since(100))
        self.assertIsNone(mailbox.fault_since(300))
        mailbox.put(dict(kind='mocap', received_ns=400, data=dict(valid=True, rigid_bodies=[])))
        mailbox.put(dict(kind='mocap', received_ns=500, data=dict(valid=True, rigid_bodies=[body])))
        self.assertIsNotNone(mailbox.fault_since(300))

    def test_freshness_clock_is_sampled_after_the_mailbox_snapshot(self):
        api = self.api()
        mailbox = api.LatestFrames()
        mailbox.put(dict(kind='mocap', received_ns=90, data=dict(valid=True)))
        def clock():
            # Model an arrival just after the reader took a time snapshot.
            mailbox.put(dict(kind='mocap', received_ns=101, data=dict(valid=True)))
            return 100
        with patch.object(api.time, 'monotonic_ns', side_effect=clock):
            self.assertIsNotNone(mailbox.get('mocap'))

    def test_zero_quaternion_fault_cannot_be_overwritten_by_good_rigid(self):
        mailbox = self.api().LatestFrames(required_rigid='Rigid1')
        body = dict(name='Rigid1', is_tracked=True, x=0., y=0., z=0., qx=0., qy=0., qz=0., qw=0.)
        mailbox.put(dict(kind='mocap', received_ns=200, data=dict(valid=True, rigid_bodies=[body])))
        mailbox.put(dict(kind='mocap', received_ns=300,
                         data=dict(valid=True, rigid_bodies=[dict(body, qw=1.)])))
        self.assertIsNotNone(mailbox.fault_since(100))

    def test_input_recorder_receives_every_decoded_ble_sample(self):
        api = self.api()
        code = ('import json,time; '
                '[print(json.dumps(dict(kind="glove",received_ns=time.monotonic_ns(),'
                'data=dict(adc=[i]*45))),flush=True) for i in range(100)]')
        received = []
        with api.SubprocessSource([sys.executable, '-u', '-c', code], on_message=received.append) as source:
            source.process.wait(timeout=5)
            source.thread.join(timeout=2)
        self.assertEqual(len(received), 100)
        self.assertEqual(received[0]['data']['adc'][0], 0)
        self.assertEqual(received[-1]['data']['adc'][0], 99)


if __name__ == '__main__':
    unittest.main()
