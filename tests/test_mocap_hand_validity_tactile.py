"""Shared receipt-time axis for validity flags and original tactile ADC."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


SCRIPT = Path(os.environ.get('VALIDITY_SCRIPT_PATH',
    str(Path(__file__).resolve().parents[1] / 'scripts/plot_mocap_hand_validity.py')))
spec = importlib.util.spec_from_file_location('mocap_validity_plot', SCRIPT)
validity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validity)


class TactileValidityTests(unittest.TestCase):
    def test_raw_tactile_uses_mocap_origin_and_exact_five_group_means(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [dict(received_monotonic_ns=stamp, data=dict(adc=adc))
                    for stamp, adc in ((1_250_000_000, list(range(45))),
                                       (1_500_000_000, [90]*45))]
            (root/'glove_raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            # Raw records take precedence over an unrelated paired fallback.
            (root/'paired.jsonl').write_text(json.dumps({'glove': rows[-1]})+'\n')
            result = validity.load_tactile(root, 1_000_000_000)
            np.testing.assert_allclose(result['times'], [.25, .5])
            np.testing.assert_allclose(result['means'], [[4, 13, 22, 31, 40], [90]*5])
            self.assertEqual(result['source'].name, 'glove_raw.jsonl')

    def test_empty_raw_file_falls_back_to_paired_and_keeps_negative_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'glove_raw.jsonl').touch()
            row = dict(glove=dict(received_monotonic_ns=900_000_000, data=dict(adc=[8]*45)))
            (root/'paired.jsonl').write_text(json.dumps(row)+'\n')
            result = validity.load_tactile(root, 1_000_000_000)
            np.testing.assert_allclose(result['times'], [-.1])
            np.testing.assert_allclose(result['means'], [[8]*5])
            self.assertEqual(result['source'].name, 'paired.jsonl')

    def test_missing_tactile_is_explicit_and_bad_adc_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertIsNone(validity.load_tactile(root, 1))
            for adc in ([0]*44, [-1]*45, [float('nan')]*45):
                (root/'glove_raw.jsonl').write_text(json.dumps(dict(received_monotonic_ns=1, data=dict(adc=adc))))
                with self.assertRaises(ValueError):
                    validity.load_tactile(root, 1)

    def test_timestamps_reject_backwards_records_but_allow_same_notification_time(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/'glove_raw.jsonl'
            for stamps in ((2, 2), (2, 1)):
                path.write_text(''.join(json.dumps(dict(received_monotonic_ns=s, data=dict(adc=[5]*45)))+'\n'
                                        for s in stamps))
                if stamps == (2, 2):
                    self.assertEqual(len(validity.load_tactile(root, 1)['times']), 2)
                else:
                    with self.assertRaises(ValueError):
                        validity.load_tactile(root, 1)

    def test_third_subplot_shares_time_axis_and_displays_values_and_fingers(self):
        tactile = dict(times=np.array([.25, 1.25]), means=np.array([[4,13,22,31,40],[6,15,24,33,42]]))
        with tempfile.TemporaryDirectory() as temp:
            def inspect_figure():
                axes = plt.gcf().axes
                self.assertEqual(len(axes), 3)
                self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], axes[2]))
                lines = axes[2].get_lines()
                self.assertEqual([l.get_label() for l in lines], ['拇指','食指','中指','无名指','小指'])
                np.testing.assert_allclose(lines[0].get_xdata(), [.25,1.25])
                np.testing.assert_allclose(lines[4].get_ydata(), [40,42])
                self.assertGreaterEqual(axes[2].get_xlim()[1], 1.25)
            with patch.object(plt, 'show', inspect_figure):
                validity.plot(Path(temp)/'plot.png', 'recording', 'RightHandSys1',
                    np.array([0.,1.]), np.array([True,True]), np.array([False,True]), True, tactile=tactile)
            self.assertTrue((Path(temp)/'plot.png').is_file())

    def test_third_subplot_does_not_invent_zero_curves_without_tactile(self):
        with tempfile.TemporaryDirectory() as temp:
            def inspect_figure():
                axes = plt.gcf().axes
                self.assertEqual(len(axes),3)
                self.assertEqual(len(axes[2].get_lines()),0)
                self.assertTrue(axes[2].texts)
            with patch.object(plt, 'show', inspect_figure):
                validity.plot(Path(temp)/'plot.png','recording','RightHandSys1',
                    np.array([0.,1.]),np.array([True,True]),np.array([False,True]),True)


if __name__ == '__main__':
    unittest.main()
