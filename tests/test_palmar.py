"""Offline regression for the mannequin pad controller."""

import tempfile
import unittest
import numpy as np
from modules.massage import primitive

DATA = primitive.ROOT / "workflow/output/rm65_gaia/massage/20261214"
LOC = DATA / "localization/located_20261216_141433_807405/located_motion.npz"
MOTION = DATA / "motion/motion_primitive.npz"


class PalmarTests(unittest.TestCase):
    def test_approach_and_digit_attenuation(self):
        from modules.massage.palmar import Feedback

        normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        frame = dict(normals=normals, dual_budget_n=2.0)
        levels = np.zeros(5)
        ctrl = Feedback(frame, lambda: levels)
        hand = np.zeros((200, 16))
        hand[:100, 0] = 1.0
        fourth = np.zeros((400, 3))
        seq = ctrl.approach(hand, fourth, 0.005, 0.5)
        np.testing.assert_array_equal(seq[:100], 0)
        self.assertGreater(seq[-1, 2], seq[-1, 1])
        self.assertGreater(seq[-1, 1], 0)
        np.testing.assert_allclose(seq[-1], fourth[0], atol=0.02)
        for i in range(5):
            levels[:] = 0.0
            levels[i] = 1.0
            fd = ctrl.step(seq[-1], np.zeros(3), 1.0)
            self.assertAlmostEqual(fd[1 if i == 0 else 2], 0.0)
        levels[:] = 0.0
        np.testing.assert_allclose(ctrl.step(seq[-1], np.array([0, 0.01, 0.01]), 2.0), 0, atol=1e-9)
        levels[2] = np.nan
        with self.assertRaises(RuntimeError):
            ctrl.step(seq[-1], np.zeros(3), 3.0)

    @unittest.skipUnless(LOC.exists() and MOTION.exists(), "recording unavailable")
    def test_recording(self):
        from modules.massage import dual_contact as dc
        from scripts import compliant_massage as cm

        with tempfile.TemporaryDirectory() as tmp:
            path = dc.build(LOC, MOTION, tmp, palmar=True)
            with np.load(path) as d:
                self.assertLess(d["angle_after_deg"].max(), 35)
                self.assertGreater(d["angle_before_deg"][:, 0].mean(), 60)
            plan = cm.bench.position_plan(path, tmp, {}, 1, 2.0)
            frame = dc.prepare(path, 2.0)
            sim = cm.simulate_compliant_dry_run(
                plan, frame, cm.CompliantConfig(), mujoco_contact=True, vision_z_error_mm=0.0
            )
            close = sim["stage"] == cm.bench.STAGE_CLOSE
            self.assertGreater((sim["desired_wrench"][close, :3] @ frame["normal_base"]).max(), 0.1)
            self.assertEqual(sim["other_contact_n"].max(), 0.0)
            from modules.massage.palmar import check_preview

            active_frames = np.flatnonzero(sim["stage"] == cm.bench.STAGE_MASSAGE)
            check_preview(sim, cm.bench.STAGE_CLOSE, active_frames)
            np.testing.assert_array_equal(sim["desired_wrench"][-1], 0)
            np.testing.assert_allclose(
                sim["pad_feedback"],
                sim["finger_load_n"][close | (sim["stage"] == cm.bench.STAGE_MASSAGE)] / 2.0,
            )
            self.assertEqual(sim["pad_feedback"].shape[1], 5)
            active = sim["stage"] == cm.bench.STAGE_MASSAGE
            hits = sim["on_patch_n"][active] > 0.01
            self.assertGreater((hits[:, 0] & hits[:, 1:].any(1)).mean(), 0.5)

    def test_sleeves(self):
        from scripts import compliant_massage as cm
        from unittest.mock import Mock

        b = cm.bench
        reader = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/cal.npz"
            zero = np.ones((5, 9)) * 100
            np.savez(
                path,
                order=b.ORDER,
                baseline=zero,
                noise=np.ones(5),
                response=np.eye(5) * 100,
                address="",
            )
            with self.assertRaises(ValueError):
                b.PadSleeves(path, [1] * 5)
            adapter = b.PadSleeves(path, [180] * 5)
            reader.samples = [(0, zero.copy())]
            reader.samples[-1][1][4, :2] += 100
            reader.samples[-1][1][1, :2] += 2
            adapter.reader = reader
            np.testing.assert_allclose(adapter.read(), [1, 0, 0, 0, 0])
            reader.check.side_effect = RuntimeError("过期")
            with self.assertRaisesRegex(RuntimeError, "过期"):
                adapter.read()

    def test_contact_gate_and_loss(self):
        from scripts import compliant_massage as cm
        from unittest.mock import Mock

        b = cm.bench
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/cal.npz"
            zero = np.ones((5, 9)) * 100
            np.savez(
                path,
                order=b.ORDER,
                baseline=zero,
                noise=np.ones(5),
                response=np.eye(5) * 100,
                address="",
            )
            adapter = b.PadSleeves(path, [180] * 5)
            reader = adapter.reader = Mock()
            raw = zero.copy()
            raw[4] += 50
            reader.samples = [(0, raw)]
            with self.assertRaisesRegex(RuntimeError, "合拢结束"):
                adapter.require_contact()
            raw[3] += 50
            adapter.read()
            reader.samples.append((110_000_000, raw))
            adapter.require_contact()
            reader.samples.append((370_000_000, zero))
            with self.assertRaisesRegex(RuntimeError, "持续丢失"):
                adapter.read()

    def test_hardware_mode_must_have_sleeve_calibration_and_contact(self):
        from tests.test_compliant_massage import CompliantMassageTests, cm
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, stages = CompliantMassageTests()._mock_run(tmp)
            plan, _, frame, _ = args
            with np.load(plan) as src:
                data = dict(src)
            np.savez(
                plan,
                **data,
                phase=np.zeros(len(data["stage"])),
                source_sha="test",
                live_start=True,
                palmar=True,
            )
            frame.update(
                normals=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
                dual_budget_n=1.0,
                activation=np.ones((5, 5)),
                cycle_sha="test",
                palmar=True,
            )
            cfg = cm.CompliantConfig(zero_samples=2, force_ramp_s=0.1)
            with self.assertRaisesRegex(ValueError, "标定"):
                cm.execute_compliant(*args, cfg, **options)
            self.assertFalse(arm.sent)
            with patch.object(cm.bench, "PadSleeves") as factory:
                pad = factory.return_value
                pad.read.return_value = np.zeros(5)
                pad.reader.samples = []
                pad.zero = pad.limit = pad.floor = pad.scale = np.zeros(5)
                pad.require_contact.side_effect = RuntimeError("无接触")
                with self.assertRaisesRegex(RuntimeError, "无接触"):
                    cm.execute_compliant(*args, cfg, **options)
                from pathlib import Path

                with np.load(next(Path(tmp).glob("compliant_run*/compliant_run.npz"))) as log:
                    self.assertNotIn(stages[-1], log["stage"])
                    self.assertTrue(log["desired_wrench"][-1, 2] > 0.0)

    def test_off_target_and_single_face_rejected(self):
        from modules.massage.palmar import check_preview

        sim = dict(
            stage=np.repeat(["close", "massage"], 100),
            time_s=np.arange(200) * 0.005,
            on_patch_n=np.full((200, 5), 0.1),
            finger_load_n=np.full((200, 5), 0.1),
            other_contact_n=np.zeros(200),
        )
        active = np.arange(100, 200)
        check_preview(sim, "close", active)
        sim["on_patch_n"][20, 1] = 0
        with self.assertRaisesRegex(RuntimeError, "非指腹"):
            check_preview(sim, "close", active)
        sim["on_patch_n"][20, 1] = 0.1
        for key in ("on_patch_n", "finger_load_n"):
            sim[key][90:100, 1:] = 0
        with self.assertRaisesRegex(RuntimeError, "合拢末段"):
            check_preview(sim, "close", active)
        for key in ("on_patch_n", "finger_load_n"):
            sim[key][90:100, 1:] = 0.1
            sim[key][121:181, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "丢失"):
            check_preview(sim, "close", active)

    def test_notebook_binds_palmar_skill_to_plan(self):
        from modules.massage import dual_contact as dc
        from pathlib import Path
        import json

        nb = json.loads((primitive.ROOT / "workflow/rm65_gaia/massage/rm65_gaia_massage_compliant.ipynb").read_text())
        cells = {c["id"]: "".join(c["source"]) for c in nb["cells"]}
        self.assertIn("REPLAY_MODE = ", cells["comp-02"])
        self.assertIn("from scripts import compliant_massage as cm", cells["comp-02"])
        self.assertNotIn("USE_DUAL_CONTACT = False", cells["comp-08"])
        for key in ("comp-08", "comp-10"):
            self.assertIn("dc.select_cycle(", cells[key])
        with tempfile.TemporaryDirectory() as tmp:
            located = Path(tmp) / "located.npz"
            skill = Path(tmp) / "skill.npz"
            with self.assertRaisesRegex(ValueError, "3.2"):
                dc.select_cycle("palmar", located, {}, None, 2.0)
            np.savez(skill, source=str(located), palmar=False)
            with self.assertRaisesRegex(ValueError, "模式"):
                dc.select_cycle("palmar", located, {}, skill, 2.0)
            np.savez(skill, source=str(located.with_name("old.npz")), palmar=True)
            with self.assertRaisesRegex(ValueError, "定位"):
                dc.select_cycle("palmar", located, {}, skill, 2.0)
            self.assertEqual(dc.select_cycle("original", located, {}, None, 0.0), (located, {}))

    def test_reject_stale_preview_even_with_palmar_plan(self):
        from modules.massage import palmar

        sim = dict(
            stage=np.array(["close"] * 10 + ["massage"] * 10),
            time_s=np.arange(20) * 0.005,
            desired_wrench=np.zeros((20, 6)),
        )
        with self.assertRaisesRegex(RuntimeError, "反馈"):
            palmar.verify_controller(sim, "close", "massage")
        sim.update(palmar=True, pad_feedback=np.zeros((20, 5)), pad_time_s=sim["time_s"])
        with self.assertRaisesRegex(RuntimeError, "Fd"):
            palmar.verify_controller(sim, "close", "massage")
        sim["desired_wrench"][9, 2] = 0.5
        palmar.verify_controller(sim, "close", "massage")
