import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scripts import compliant_massage as cm


class FingerCurvesTest(unittest.TestCase):
    def test_calibration_keeps_trace_and_gaia_order(self):
        bench = cm.bench

        class Fake:
            def __init__(self, address):
                self.samples = []
                self.phase = 0

            def connect(self, stack):
                pass

            def collect(self, seconds):
                raw = np.full((24, 5, 9), 100.0)
                if 1 <= self.phase <= 5:
                    raw[:, 5 - self.phase, :2] += 50 * self.phase
                    raw[:, 5 - self.phase, 2] -= 5
                for q in raw:
                    self.samples.append((len(self.samples) * 5_000_000, q))
                self.phase += 1
                return raw

        with tempfile.TemporaryDirectory() as folder, patch.object(bench, "Sleeves", Fake), patch(
            "builtins.input"
        ):
            path = Path(folder) / "test.npz"
            bench.calibrate(path)
            with np.load(path) as trace:
                self.assertEqual(trace["raw_adc"].shape, (168, 5, 9))
                self.assertEqual(trace["calibration_ranges"].shape, (7, 2))
                from modules.massage.finger_curves import sleeve_curves, plot_sleeves

                t, series, total = sleeve_curves(trace)
                np.testing.assert_allclose(series[24::24][:5], np.diag(np.arange(1, 6) * 100))
                np.testing.assert_allclose(total, series.sum(1))
                self.assertAlmostEqual(t[-1], 0.835)
                fig = plot_sleeves(trace)
                self.assertTrue(fig.axes)
                import matplotlib.pyplot as plt

                plt.close(fig)
            # Backwards compatible with the replay calibration reader.
            bench.PadSleeves(path, [400.0] * 5)

    def test_force_vector_cancellation(self):
        from modules.massage.finger_curves import sim_curves

        vectors = np.zeros((3, 5, 3))
        vectors[:, 0, 0] = 1.0
        vectors[:, 1, 0] = -1.0
        vectors[:, 2, 1] = 0.5
        _, fingers, total = sim_curves(dict(finger_force_xyz_n=vectors, time_s=np.arange(3)))
        np.testing.assert_allclose(total, 0.5)
        np.testing.assert_allclose(fingers.sum(1), 2.5)

    def test_unloaded_baseline_not_inferred(self):
        from modules.massage.finger_curves import sleeve_curves

        raw = np.arange(90).reshape(2, 5, 9)
        t, series, total = sleeve_curves(
            dict(raw_adc=raw, received_ns=np.array([20, 30]), order=cm.bench.ORDER)
        )
        np.testing.assert_array_equal(series, raw[:, ::-1].sum(2))
        np.testing.assert_array_equal(total, raw.sum((1, 2)))
        with self.assertRaisesRegex(ValueError, "时间序列"):
            sleeve_curves(dict(baseline=np.zeros((5, 9))))
