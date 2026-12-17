"""柔顺导纳按摩核心模块单元测试（任务系导纳、肩面点云法向、离线仿真与分阶段实机流程）。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from modules.algorithm.admittance import AdmittanceModel
from modules.algorithm.kinematics import RM65Kinematics
from modules.massage import localize
import compliant_massage as cm
import massage_bench as bench


class _FakeArm:
    def __init__(self, q0):
        self.q = np.asarray(q0, float).copy()
        self.sent = []
        self.servo_active = False

    def is_enabled(self):
        return True

    def is_idle(self):
        return True

    def get_joint(self):
        return self.q.copy()

    def start_servo(self, **kwargs):
        self.servo_active = True

    def servo_joint(self, q, deadline=None):
        self.q = np.asarray(q, float).copy()
        self.sent.append(self.q.copy())

    def end_servo(self, graceful=False):
        self.servo_active = False


class _FakeHand:
    def __init__(self, q0):
        self.joint_names = bench.HAND_NAMES
        self.q = np.asarray(q0, float).copy()
        self.broadcast_calls = 0

    def get_motor_statuses(self):
        return {i: dict(online=True, fsm_state=7, error_code=0) for i in range(1, 17)}

    def get_joint_limits(self):
        return np.tile([-0.5, 2.0], (16, 1))

    def get_joint_positions(self):
        return self.q.copy()

    def move_joints(self, q, use_broadcast=True):
        self.q = np.asarray(q, float).copy()
        if use_broadcast:
            self.broadcast_calls += 1

    def wait_commands(self, timeout=0.06):
        return None


class _FakeSensor:
    def __init__(self, wrench_fn):
        self._wrench_fn = wrench_fn
        self.sampling = False
        self.disconnected = False

    def initialize(self):
        pass

    def read(self):
        return np.asarray(self._wrench_fn(), float)

    def start_sampling(self):
        self.sampling = True

    def stop_sampling(self):
        self.sampling = False

    def read_async(self):
        return np.asarray(self._wrench_fn(), float)

    def disconnect(self):
        self.disconnected = True


class CompliantMassageTests(unittest.TestCase):
    def _mock_run(self, tmp):
        path = Path(tmp) / "plan.npz"
        model = cm.hw.load_model()
        q = np.zeros((161, model.nq))
        q[:, cm.hw.addresses(model, cm.hw.ARM_NAMES)] = [-1., .3, -1., .3, 1., 0.]
        stages = [bench.STAGE_HOVER, bench.STAGE_DESCEND, bench.STAGE_CLOSE, bench.STAGE_MASSAGE]
        np.savez(path, time_s=np.arange(len(q))*.005, qpos=q,
                 stage=np.repeat(stages, [40, 40, 40, 41]))
        cal = Path(tmp) / "cal.json"
        cal.write_text(json.dumps(dict(gravity_base=[0]*3, com_sensor=[0]*3,
                                       sensor_to_tcp=np.eye(4).tolist())))
        arm = _FakeArm(q[0, :6])
        hand = _FakeHand(np.zeros(16))
        options = dict(devices_fn=lambda *a, **kw: (arm, hand),
                       sensor_factory=lambda _: _FakeSensor(lambda: np.zeros(6)),
                       stages="all", realtime_sleep=False)
        args = (path, cal, dict(normal_base=[0., 0., 1.], R_base_task=np.eye(3)), {})
        return args, options, arm, stages

    def test_dual_contact_only_applies_to_matching_massage_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, _ = self._mock_run(tmp)
            plan, cal, frame, config = args
            with np.load(plan) as src:
                data = dict(src)
            phase = np.zeros(len(data["time_s"]))
            phase[-41:] = np.linspace(0., 1., 41)
            np.savez(plan, **data, phase=phase, source_sha="skill", live_start=True)
            frame.update(normals=np.array([[0., 0., 1.], [0., .8, .6]]),
                         dual_budget_n=1., activation=np.array([[1., 0., 0., 0., 0.],
                                                              [0., 1., 1., 1., 1.]]),
                         cycle_sha="wrong")
            cfg = cm.CompliantConfig(zero_samples=2, force_ramp_s=.01)
            with self.assertRaisesRegex(ValueError, "技能"):
                cm.execute_compliant(*args, cfg, **options)
            self.assertFalse(arm.sent)
            frame["cycle_sha"] = "skill"
            with self.assertRaises(ValueError):
                cm.execute_compliant(*args, cm.CompliantConfig(desired_normal_force_n=1.), **options)
            run = cm.execute_compliant(*args, cfg, **options)
            with np.load(run / "compliant_run.npz") as log:
                fd = log["desired_wrench"]
                np.testing.assert_array_equal(fd[:-41], 0)
                np.testing.assert_allclose(fd[-21], [0, 0, 1, 0, 0, 0])
                np.testing.assert_allclose(fd[-1], [0, .8, .6, 0, 0, 0])

    def test_stationary_close_reserves_feedback_without_skipping_tracking(self):
        import time

        for case in ("slow_read", "lost_read", "tracking_error", "lost_broadcast"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                args, options, arm, stages = self._mock_run(tmp)
                path = args[0]
                with np.load(path) as saved:
                    q = np.repeat(saved["qpos"][:1], 201, axis=0)
                np.savez(path, time_s=np.arange(201)*.005, qpos=q,
                         stage=np.repeat(stages, [40, 40, 80, 41]))
                options["realtime_sleep"] = True
                hand = options["devices_fn"]()[1]
                reads = []
                release = cm.Event()
                stop = arm.end_servo

                def end_servo(graceful=False):
                    release.set()
                    stop(graceful)

                def read_hand():
                    if arm.servo_active:
                        reads.append(len(arm.sent))
                        if case == "lost_read":
                            release.wait(1.)
                        else:
                            time.sleep(.125)
                        if case == "tracking_error":
                            return np.full(16, .2)
                    return hand.q.copy()

                arm.end_servo = end_servo
                hand.get_joint_positions = read_hand
                if case == "lost_broadcast":
                    hand.wait_commands = lambda timeout: release.wait(1.)
                cfg = cm.CompliantConfig(zero_samples=1, verify_hand_at_close=True)
                if case == "slow_read":
                    run = cm.execute_compliant(*args, cfg, **options)
                    with np.load(run / "compliant_run.npz") as log:
                        self.assertEqual(len(reads), 1)
                        self.assertIn(bench.STAGE_MASSAGE, log["stage"])
                        self.assertEqual(len(log["stage"]), 204)
                        np.testing.assert_allclose(np.diff(log["scheduled_s"]), .005)
                        self.assertEqual(np.sum(log["hand_task"] == "feedback"), 1)
                else:
                    error = cm.hw.HandTrackingError if case == "tracking_error" else RuntimeError
                    message = {"lost_read": "合拢终点反馈超时", "lost_broadcast": "广播超时",
                               "tracking_error": "跟踪误差过大"}[case]
                    with self.assertRaisesRegex(error, message):
                        cm.execute_compliant(*args, cfg, **options)
                    with np.load(next(path.parent.glob("compliant_run_*/compliant_run.npz"))) as log:
                        self.assertNotIn(bench.STAGE_MASSAGE, log["stage"])
                        if case == "lost_broadcast":
                            self.assertEqual(np.sum(log["stage"] == bench.STAGE_CLOSE), 20)
                        if case == "lost_read":
                            self.assertEqual(np.sum(log["stage"] == bench.STAGE_CLOSE), 80)
                self.assertFalse(arm.servo_active)

    def test_default_close_skips_mid_servo_hand_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, stages = self._mock_run(tmp)
            path = args[0]
            with np.load(path) as saved:
                q = np.repeat(saved["qpos"][:1], 201, axis=0)
            np.savez(path, time_s=np.arange(201) * .005, qpos=q,
                     stage=np.repeat(stages, [40, 40, 80, 41]))
            hand = options["devices_fn"]()[1]
            servo_reads = []
            orig_read = hand.get_joint_positions

            def read_hand():
                if arm.servo_active:
                    servo_reads.append(len(arm.sent))
                return orig_read()

            hand.get_joint_positions = read_hand
            cfg = cm.CompliantConfig(zero_samples=1)
            run = cm.execute_compliant(*args, cfg, **options)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(str(log["status"]), "completed")
                self.assertEqual(len(servo_reads), 0)
                self.assertEqual(int(np.sum(log["hand_task"] == "feedback")), 0)
                self.assertGreater(int(np.sum(log["hand_task"] == "broadcast")), 0)
            self.assertFalse(arm.servo_active)

    def test_original_mode_back_force_approaches_and_latches_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, stages = self._mock_run(tmp)
            path = args[0]
            with np.load(path) as saved:
                q = np.repeat(saved["qpos"][:1], 301, axis=0)
            # Hand closes smoothly during first 80 ticks of Stage 3, then holds for 100 ticks (0.5 s)
            u = np.linspace(0.0, 1.0, 80)
            q[80:160, 6] = 0.15 * (u * u * (3.0 - 2.0 * u))
            q[160:, 6] = 0.15
            np.savez(path, time_s=np.arange(301) * .005, qpos=q,
                     stage=np.repeat(stages, [40, 40, 180, 41]))
            cfg = cm.CompliantConfig(
                zero_samples=1,
                stiffness_close=(400.0, 120.0, 150.0, 40.0, 40.0, 40.0),
                stiffness_massage=(500.0, 150.0, 150.0, 40.0, 40.0, 40.0),
                desired_normal_force_n=2.0,
                desired_back_force_n=3.0,
                force_ramp_s=0.2,
            )
            run = cm.execute_compliant(*args, cfg, **options)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(str(log["status"]), "completed")
                st = log["stage"]
                fd = log["desired_wrench"]
                close_fd = fd[st == bench.STAGE_CLOSE]
                # While fingers are moving (first 79 frames), back desired force stays 0
                np.testing.assert_array_equal(close_fd[:79], 0.0)
                # After fingers settle, desired reaction points along -y_tan = [0, -1, 0] with 3 N
                np.testing.assert_allclose(close_fd[-1, :3], [0.0, -3.0, 0.0], atol=1e-6)
                # Arm moved forward along +y_tan and latched back_offset_base[1] > 5 mm
                self.assertGreater(float(log["back_offset_base"][1]), 0.005)
                # Stage 4 combines normal (Z) and back (-Y) desired reaction
                massage_fd = fd[st == bench.STAGE_MASSAGE]
                np.testing.assert_allclose(massage_fd[-1, :3], [0.0, -3.0, 2.0], atol=1e-6)

    def test_desired_hover_force_aligns_with_hover_offset_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, stages = self._mock_run(tmp)
            path = args[0]
            with np.load(path) as saved:
                q = np.repeat(saved["qpos"][:1], 241, axis=0)
            hover_offset = np.array([0.0, -0.03, 0.10])
            np.savez(path, time_s=np.arange(241) * .005, qpos=q,
                     stage=np.repeat(stages, [40, 40, 120, 41]),
                     hover_offset_base_m=hover_offset)
            cfg = cm.CompliantConfig(
                zero_samples=1,
                stiffness_close=(400.0, 120.0, 150.0, 40.0, 40.0, 40.0),
                desired_hover_force_n=4.0,
                force_ramp_s=0.1,
            )
            run = cm.execute_compliant(*args, cfg, **options)
            expected = 4.0 * hover_offset / np.linalg.norm(hover_offset)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(str(log["status"]), "completed")
                st = log["stage"]
                fd = log["desired_wrench"]
                np.testing.assert_allclose(fd[st == bench.STAGE_DESCEND][-1, :3], expected, atol=1e-6)
                np.testing.assert_allclose(fd[st == bench.STAGE_CLOSE][-1, :3], expected, atol=1e-6)
                np.testing.assert_allclose(fd[st == bench.STAGE_MASSAGE][-1, :3], expected, atol=1e-6)
                self.assertGreater(float(log["back_offset_base"] @ (-expected / 4.0)), 0.005)
                # Stage 4 x_d starts exactly from Stage 3 actual end pose (+ Δx)
                close_end_pos = log["command_pos_m"][st == bench.STAGE_CLOSE][-1]
                massage_start_target = log["target_pos_m"][st == bench.STAGE_MASSAGE][0]
                np.testing.assert_allclose(massage_start_target, close_end_pos, atol=1e-6)

    def test_late_wake_uses_slack_before_sampling_without_shifting_deadline(self):
        # Synthetic costs, with the observed 2.567 ms wake delay on tick 2.
        now = 0.0
        deadlines = []

        class TimedKinematics(RM65Kinematics):
            def forward_and_jacobian(self, *args, **kwargs):
                nonlocal now
                now += .001
                return super().forward_and_jacobian(*args, **kwargs)

        def sleep(delay):
            nonlocal now
            now += delay + (.002567 if len(deadlines) == 1 else 0.)

        def read():
            nonlocal now
            now += .0016
            return np.zeros(6)

        with tempfile.TemporaryDirectory() as tmp, patch.object(cm, "time") as clock, \
                patch.object(cm, "RM65Kinematics", TimedKinematics):
            clock.monotonic.side_effect = lambda: now
            clock.sleep.side_effect = sleep
            args, options, arm, _ = self._mock_run(tmp)
            args = (*args[:4], cm.CompliantConfig(zero_samples=1, servo_deadline_s=0.005))
            options.update(stages="approach", realtime_sleep=True,
                           sensor_factory=lambda _: _FakeSensor(read))
            send = arm.servo_joint

            def checked_send(q, deadline):
                self.assertLess(now, deadline)
                deadlines.append(deadline)
                send(q, deadline)

            arm.servo_joint = checked_send
            run = cm.execute_compliant(*args, **options)
            with np.load(run / "compliant_run.npz") as log:
                np.testing.assert_allclose(np.diff(deadlines), .005)
                self.assertLess(log["wait_start_s"][1], log["scheduled_s"][1])
                self.assertAlmostEqual(log["wake_s"][1] - log["scheduled_s"][1], .002567)
                self.assertAlmostEqual(deadlines[1] - log["scheduled_s"][1], .005)

    def test_default_servo_deadline_absorbs_minor_os_jitter(self):
        now = 0.0
        deadlines = []

        def sleep(delay):
            nonlocal now
            # 模拟实机偶发 3.5 ms OS 唤醒抖动，加上读写计算略超 5 ms 但远小于默认 15 ms 宽限
            now += delay + (.0035 if len(deadlines) == 1 else 0.)

        def read():
            nonlocal now
            now += .0018
            return np.zeros(6)

        with tempfile.TemporaryDirectory() as tmp, patch.object(cm, "time") as clock:
            clock.monotonic.side_effect = lambda: now
            clock.sleep.side_effect = sleep
            args, options, arm, _ = self._mock_run(tmp)
            options.update(stages="approach", realtime_sleep=True,
                           sensor_factory=lambda _: _FakeSensor(read))
            send = arm.servo_joint

            def checked_send(q, deadline):
                self.assertLess(now, deadline)
                deadlines.append(deadline)
                send(q, deadline)

            arm.servo_joint = checked_send
            run = cm.execute_compliant(*args, **options)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(str(log["status"]), "completed")
                self.assertAlmostEqual(deadlines[1] - log["scheduled_s"][1], .015)

    def test_sampling_gc_lifecycle(self):
        for enabled, fail_start in [(True, False), (True, True), (False, True)]:
            with self.subTest(enabled=enabled, fail_start=fail_start), tempfile.TemporaryDirectory() as tmp:
                args, options, arm, _ = self._mock_run(tmp)
                sensor = _FakeSensor(lambda: np.zeros(6))
                options.update(realtime_sleep=True, sensor_factory=lambda _: sensor)
                events = []

                def start_sampling():
                    events.append("start")
                    if fail_start:
                        raise RuntimeError("injected startup failure")

                sensor.start_sampling = start_sampling
                sensor.stop_sampling = lambda: events.append("stop")
                with patch.object(cm, "gc") as collector:
                    collector.isenabled.return_value = enabled
                    collector.collect.side_effect = lambda: events.append("collect")
                    collector.disable.side_effect = lambda: events.append("disable")
                    collector.enable.side_effect = lambda: events.append("enable")
                    if fail_start:
                        with self.assertRaisesRegex(RuntimeError, "injected startup failure"):
                            cm.execute_compliant(*args, **options)
                        self.assertFalse(arm.sent)
                    else:
                        cm.execute_compliant(*args, **options)
                expected = ["start"] if fail_start else ["start", "stop"]
                if enabled:
                    expected = ["collect", "disable", *expected, "enable"]
                self.assertEqual(events, expected)
                self.assertTrue(sensor.disconnected)

    def test_continuous_clock_and_partial_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, stages = self._mock_run(tmp)
            path = args[0]
            with patch.object(arm, "start_servo", wraps=arm.start_servo) as start, \
                 patch.object(arm, "end_servo", wraps=arm.end_servo) as stop:
                run = cm.execute_compliant(*args, **options)
                start.assert_called_once()
                stop.assert_called_once_with(graceful=True)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(len(arm.sent), len(log["time_s"]))
                self.assertEqual(list(dict.fromkeys(log["stage"])), stages)
                np.testing.assert_allclose(np.diff(log["scheduled_s"]), .005)
                self.assertTrue(np.isfinite(log["servo_return_s"]).all())

            arm.sent.clear()
            original = arm.servo_joint
            def fail(q, deadline):
                if len(arm.sent) == 7:
                    raise RuntimeError("injected send failure")
                original(q, deadline)
            with patch.object(arm, "servo_joint", side_effect=fail), self.assertRaisesRegex(RuntimeError, "injected"):
                cm.execute_compliant(*args, **options)
            failed = next(folder for folder in path.parent.glob("compliant_run_*") if folder != run)
            with np.load(failed / "compliant_run.npz") as log:
                self.assertEqual(len(log["time_s"]), 7)
                self.assertEqual(len(log["scheduled_s"]), 8)
                self.assertTrue(np.isnan(log["servo_return_s"][-1]))
            self.assertFalse(arm.servo_active)

    def test_task_frame_anisotropic_admittance_covariance(self):
        rot = Rotation.from_euler("xyz", [25.0, -18.0, 40.0], degrees=True).as_matrix()
        pose0 = np.eye(4)
        mass = np.array([8.0, 8.0, 8.0, 0.5, 0.5, 0.5])
        damp = np.array([180.0, 180.0, 180.0, 10.0, 10.0, 10.0])
        stiff = np.array([600.0, 600.0, 120.0, 40.0, 40.0, 40.0])  # Z_task 5x softer than X/Y_task
        model = AdmittanceModel(pose0, mass, damp, stiff, dt=0.005, task_rotation=rot)

        # Apply displacement error along +Z_task vs +X_task
        err_z = np.eye(4)
        err_z[:3, 3] = rot[:, 2] * 0.01  # 10 mm along task normal
        res_z = model._propose_step(np.zeros(6), err_z)
        acc_z_task = rot.T @ res_z.acceleration[:3]
        np.testing.assert_allclose(acc_z_task, [0.0, 0.0, 120.0 * 0.01 / 8.0], atol=1e-12)

        err_x = np.eye(4)
        err_x[:3, 3] = rot[:, 0] * 0.01  # 10 mm along task tangent X
        res_x = model._propose_step(np.zeros(6), err_x)
        acc_x_task = rot.T @ res_x.acceleration[:3]
        np.testing.assert_allclose(acc_x_task, [600.0 * 0.01 / 8.0, 0.0, 0.0], atol=1e-12)

    def test_surface_normal_estimation_and_fallback(self):
        # Synthetic tilted plane normal = normalize([0.0, 0.25, 1.0])
        true_n = np.array([0.0, 0.25, 1.0])
        true_n /= np.linalg.norm(true_n)
        R_plane = localize.build_task_frame(true_n, np.array([1.0, 0.0, 0.0]))
        rng = np.random.default_rng(42)
        uv = rng.uniform(-0.08, 0.08, size=(300, 2))
        pts = uv[:, 0:1] * R_plane[:, 0] + uv[:, 1:2] * R_plane[:, 1] + rng.normal(0, 0.001, (300, 1)) * true_n
        n_est, info = localize.estimate_shoulder_normal(
            pts, np.zeros(3), np.eye(4), ref_point_base=np.array([0.0, 0.0, 0.3]), radius_m=0.06
        )
        self.assertTrue(info["used_cloud"])
        self.assertLess(np.degrees(np.arccos(np.clip(n_est @ true_n, -1, 1))), 1.0)

        # Empty cloud cleanly falls back to shoulder +Z
        n_fb, info_fb = localize.estimate_shoulder_normal(None, np.zeros(3), np.eye(4))
        self.assertFalse(info_fb["used_cloud"])
        np.testing.assert_allclose(n_fb, [0.0, 0.0, 1.0])

    def test_dry_run_reduces_contact_force_and_split_execution_handoff(self):
        root = ROOT / "workflow/output/rm65_gaia/massage/20261214"
        located = root / "localization/located_20261214_191028_045819/located_motion.npz"
        cal = cm.DEFAULT_GRAVITY_CAL
        if not (located.exists() and cal.exists()):
            self.skipTest("requires Dec 14 located motion & gravity calibration")

        surface = localize.estimate_surface_frame(located, radius_m=0.05)
        self.assertTrue(surface["used_cloud"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = bench.position_plan(
                located, tmp_dir,
                dict(robot_host="127.0.0.1", robot_port=8080, tool="Arm_Tip", hand_port="/dev/null"),
                repeats=1, slowdown=2.0, read_live=False,
                hover_height_m=0.08, hover_hold_s=0.2, prep_slowdown=2.0,
            )

            # 1) Offline dry-run: +12 mm vision error must trigger touch-stop & keep peak force far below rigid
            cfg = cm.CompliantConfig(desired_normal_force_n=0.0, touch_stop_force_n=4.0)
            sim = cm.simulate_compliant_dry_run(plan_path, surface, cfg, vision_z_error_mm=12.0)
            self.assertTrue(sim["touch_triggered"])
            self.assertGreater(sim["rigid_peak_force_n"], 20.0)
            self.assertLess(sim["compliant_peak_force_n"], 10.0)

            # 2) Mock hardware 2-stage split execution (approach -> massage) with non-zero bias handoff
            with np.load(plan_path) as data:
                model = cm.hw.load_model()
                arm_cols = cm.hw.addresses(model, cm.hw.ARM_NAMES)
                hand_cols = cm.hw.addresses(model, bench.HAND_NAMES)
                q0_arm = data["qpos"][0, arm_cols]
                q0_hand = data["qpos"][0, hand_cols]
                close_idx = int(np.flatnonzero(data["stage"] == bench.STAGE_CLOSE)[0])

            grav = cm.load_gravity_calibration(cal)
            kin = RM65Kinematics("RM65-B")
            arm = _FakeArm(q0_arm)
            hand = _FakeHand(q0_hand)
            fake_bias = np.array([1.2, -0.8, 2.3, 0.04, -0.02, 0.01])

            def fake_raw_wrench():
                pose = kin.forward(arm.q) @ grav["tool_transform"]
                comp = cm.ForceCompensator(
                    grav["gravity_base"], grav["com_sensor"],
                    sensor_to_tcp=grav["sensor_to_tcp"], zero_pose=None,
                )
                return comp.gravity_wrench(pose) + fake_bias

            def fake_devices(stack, _cfg, read_only=False):
                return arm, hand

            fast_cfg = cm.CompliantConfig(
                zero_samples=5,
                desired_normal_force_n=0.0,
                touch_stop_force_n=4.0,
            )
            run1 = cm.execute_compliant(
                plan_path, cal, surface, {}, fast_cfg,
                stages="approach",
                sensor_factory=lambda _c: _FakeSensor(fake_raw_wrench),
                devices_fn=fake_devices,
                realtime_sleep=False,
            )
            self.assertTrue((run1 / "compliant_run.npz").is_file())
            self.assertTrue((plan_path.parent / "compliant_approach_state.json").is_file())

            run2 = cm.execute_compliant(
                plan_path, cal, surface, {}, fast_cfg,
                stages="massage",
                sensor_factory=lambda _c: _FakeSensor(fake_raw_wrench),
                devices_fn=fake_devices,
                realtime_sleep=False,
            )
            with np.load(run2 / "compliant_run.npz") as log2:
                self.assertEqual(str(log2["status"]), "completed")
                # Gravity + inherited free-space bias must cancel to ~0 N throughout massage!
                self.assertLess(float(np.abs(log2["compensated_wrench"]).max()), 1e-4)
                self.assertGreater(hand.broadcast_calls, 5)

    def test_force_primitive_blend_and_dynamic_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            prim_path = Path(tmp) / "primitive.npz"
            # 4 个相位点：0.0 全低，0.5 全高
            act = np.array([
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5, 0.5, 0.5],
            ], dtype=float)
            np.savez(prim_path, activation=act)

            normal = np.array([0.0, 0.0, 1.0])
            back_normal = np.array([0.0, -1.0, 0.0])
            hover_dir = np.array([0.0, -0.3, 0.9539392])
            hover_dir /= np.linalg.norm(hover_dir)
            cfg = cm.CompliantConfig(
                dt=0.005,
                force_ramp_s=0.1,
                desired_hover_force_n=3.0,
                desired_back_force_n=2.0,
                force_primitive_path=str(prim_path),
                force_primitive_normal_range_n=(2.0, 4.0),
                force_primitive_back_range_n=(2.5, 4.5),
            )
            phases4 = np.linspace(0.0, 2.0, 400, endpoint=False)
            q_hand_close = np.zeros((40, 16))
            fn_seq = np.zeros(len(phases4))
            descend, close, massage, _ = cm._build_back_approach_seqs(
                50, q_hand_close, len(phases4), normal, back_normal, hover_dir, fn_seq, cfg,
                phases4=phases4,
            )
            close_vec = 2.0 * back_normal + 3.0 * hover_dir
            np.testing.assert_allclose(descend[-1], close_vec, atol=1e-9)
            np.testing.assert_allclose(close[-1], close_vec, atol=1e-9)
            # 阶段 4 开头平滑衔接，无突变
            self.assertLess(float(np.linalg.norm(massage[0] - close_vec)), 0.15)
            # 过渡后（第 20 帧之后）按相位精确覆盖 [2.0, 4.0] N 与 [2.5, 4.5] N
            post = massage[25:]
            fz = post @ normal
            fy = post @ back_normal
            self.assertAlmostEqual(float(fz.min()), 2.0, places=2)
            self.assertAlmostEqual(float(fz.max()), 4.0, places=2)
            self.assertAlmostEqual(float(fy.min()), 2.5, places=2)
            self.assertAlmostEqual(float(fy.max()), 4.5, places=2)

    def test_four_finger_tactile_adapter_curls_holds_and_releases(self):
        # 模拟 5 指 ΔADC：食指悬空(5)、中指已接触(120)、无名指过重(500)、小指悬空(0)
        readings = [np.array([200.0, 5.0, 120.0, 500.0, 0.0])]
        limits = np.column_stack([np.full(16, -1.0), np.full(16, 1.5)])
        cfg = cm.CompliantConfig(
            dt=0.005,
            tactile_four_finger_adapt=True,
            tactile_contact_low_adc=30.0,
            tactile_contact_high_adc=350.0,
            tactile_flex_rate_deg_s=20.0,
            tactile_flex_max_deg=25.0,
            tactile_flex_min_deg=-10.0,
        )
        adapter = cm._FourFingerTactileAdapter(lambda: readings[0], limits, cfg)
        q_nom = np.zeros(16)
        q1 = adapter.adjust(q_nom, active=True)
        # 拇指(0:4)不受影响；食指/小指增加 60% MCP + 40% PIP 弯曲；中指保持 0；无名指略微回退
        np.testing.assert_allclose(q1[:4], 0.0)
        step = np.deg2rad(20.0) * (0.005 * cm.hw.HAND_STRIDE)
        self.assertAlmostEqual(q1[5], 0.6 * step, places=6)
        self.assertAlmostEqual(q1[6], 0.4 * step, places=6)
        np.testing.assert_allclose(q1[7:10], 0.0)
        self.assertAlmostEqual(q1[11], -0.6 * step, places=6)
        self.assertAlmostEqual(q1[14], 0.6 * step, places=6)
        # 连续多次悬空后不超过最大弯曲上限 25°
        for _ in range(100):
            q_end = adapter.adjust(q_nom, active=True)
        self.assertAlmostEqual(adapter.bias[0], np.deg2rad(25.0), places=6)
        self.assertAlmostEqual(q_end[5] + q_end[6], np.deg2rad(25.0), places=6)

    def test_zero_stiffness_close_stops_on_back_reaction_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, options, arm, _ = self._mock_run(tmp)
            # 模拟合拢期：手到位后，沿 back_normal=[0, -1, 0] 方向出现 3.5 N 贴背反力
            cfg = cm.CompliantConfig(
                zero_samples=1,
                stiffness_descend=(0.0, 0.0, 0.0, 40.0, 40.0, 40.0),
                stiffness_close=(0.0, 0.0, 0.0, 40.0, 40.0, 40.0),
                desired_hover_force_n=3.5,
                desired_back_force_n=1.0,
                touch_stop_force_n=None,
                back_stop_force_n=3.0,
                back_stop_hold_frames=4,
                max_deviation_m=None,
                normal_follow_limit_m=None,
            )
            call_count = [0]
            kin = RM65Kinematics("RM65-B")

            def sensor_read():
                call_count[0] += 1
                # 前 2 帧空载置零；进入运行后沿 Base 的 back_normal=[0,-1,0] 施加 3.5 N 反力
                if call_count[0] <= 2:
                    return np.zeros(6)
                R_tcp = kin.forward(arm.q)[:3, :3]
                f_local = R_tcp.T @ np.array([0.0, -3.5, 0.0])
                return np.r_[f_local, np.zeros(3)]

            args = (*args[:4], cfg)
            options.update(sensor_factory=lambda _: _FakeSensor(sensor_read))
            run = cm.execute_compliant(*args, **options)
            with np.load(run / "compliant_run.npz") as log:
                self.assertEqual(str(log["status"]), "completed")
                n_close_actual = int(np.sum(log["stage"] == cm.bench.STAGE_CLOSE))
                with np.load(args[0]) as plan:
                    n_close_plan = int(np.sum(plan["stage"] == cm.bench.STAGE_CLOSE))
                # 触发贴背反力判停后应提前结束合拢并进入按摩
                self.assertLess(n_close_actual, n_close_plan)
                self.assertGreater(int(np.sum(log["stage"] == cm.bench.STAGE_MASSAGE)), 0)


if __name__ == "__main__":
    unittest.main()
