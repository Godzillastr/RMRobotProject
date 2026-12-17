import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import massage_bench as bench
from modules.algorithm.kinematics import RM65Kinematics


def _make_located_fixture(folder: Path) -> Path:
    robot = RM65Kinematics("RM65-B")
    q_obs = np.deg2rad([-150.0, 50.0, -60.0, 15.0, -110.0, -180.0])
    q_arm0 = np.deg2rad([-160.0, -55.0, -120.0, 130.0, -95.0, -330.0])
    n = 12
    phase = np.arange(n) / n
    q = np.zeros((n, 22))
    q[:, :6] = q_arm0
    q[:, 1] += 0.03 * np.sin(2 * np.pi * phase)
    q[:, 6:] = np.deg2rad(15.0) * (1.0 + 0.2 * np.cos(2 * np.pi * phase))[:, None]
    q[:, 6:10] = np.clip(q[:, 6:10], -0.2, 0.9)
    q[:, 10:] = np.clip(q[:, 10:], 0.0, 0.8)
    tf0 = robot.forward(q_arm0)
    path = folder / "located_motion.npz"
    np.savez(
        path,
        q_rad=q,
        period=1.2,
        phase=phase,
        observation_q=q_obs,
        goal_flange=np.repeat(tf0[None], n, axis=0),
    )
    return path


class MassageBenchTest(unittest.TestCase):
    def test_position_plan_four_stages(self):
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        robot = RM65Kinematics("RM65-B")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            located = _make_located_fixture(tmp_dir)
            plan_path = bench.position_plan(
                located,
                tmp_dir,
                cfg,
                repeats=2,
                slowdown=2.0,
                hover_height_m=0.08,
                hover_hold_s=0.8,
                prep_slowdown=2.0,
            )
            with np.load(plan_path) as data:
                sf = data["stage_frames"]
                stage = data["stage"]
                qpos = data["qpos"]
                t = data["time_s"]
                phase = data["phase"]
                idx = data["active_indices"]
                prim0 = data["primitive_start"]
                start_q = data["start"]

            self.assertEqual(sf.shape, (5,))
            for boundary in sf[1:4]:
                self.assertEqual(int(boundary) % bench.hw.HAND_STRIDE, 0)
            self.assertEqual(stage[0], bench.STAGE_HOVER)
            self.assertEqual(stage[sf[1]], bench.STAGE_DESCEND)
            self.assertEqual(stage[sf[2]], bench.STAGE_CLOSE)
            self.assertEqual(stage[sf[3]], bench.STAGE_MASSAGE)
            self.assertEqual(stage[-1], bench.STAGE_MASSAGE)

            # Stage 1 + 2: hand stays open at start_hand
            np.testing.assert_allclose(
                qpos[: sf[2] + 1, idx[6:]],
                np.broadcast_to(start_q[6:], (int(sf[2]) + 1, 16)),
                atol=1e-7,
            )
            # Hover pose is straight above prim0 in Base Z
            tf_hover = robot.forward(qpos[sf[1], idx[:6]])
            tf_prim0 = robot.forward(prim0[:6])
            np.testing.assert_allclose(tf_hover[:2, 3], tf_prim0[:2, 3], atol=1e-4)
            self.assertAlmostEqual(tf_hover[2, 3] - tf_prim0[2, 3], 0.08, places=4)
            # PCHIP endpoint padding must not extend the requested 0.8 s dwell.
            start = np.flatnonzero(np.all(qpos[:sf[1]+1, idx[:6]] == qpos[sf[1], idx[:6]], axis=1))[0]
            self.assertAlmostEqual((sf[1] - start) * bench.hw.ARM_PERIOD, 0.8)
            # Stage 2 descends straight vertically in Base XY to prim0
            for frame in range(sf[1], sf[2] + 1, 10):
                tf = robot.forward(qpos[frame, idx[:6]])
                np.testing.assert_allclose(tf[:2, 3], tf_prim0[:2, 3], atol=1e-3)
            np.testing.assert_allclose(qpos[sf[2], idx[:6]], prim0[:6], atol=1e-7)
            # Stage 3 keeps arm stationary while closing hand to prim0
            np.testing.assert_allclose(
                qpos[sf[2] : sf[3] + 1, idx[:6]],
                np.tile(prim0[:6], (sf[3] - sf[2] + 1, 1)),
                atol=1e-7,
            )
            np.testing.assert_allclose(qpos[sf[3], idx], prim0, atol=1e-7)
            # Prep phase is 0, cycle phase is in [0, 1)
            np.testing.assert_array_equal(phase[: sf[3]], 0.0)
            self.assertTrue(np.all((phase[sf[3] :] >= 0.0) & (phase[sf[3] :] < 1.0)))
            self.assertGreater(t[-1], t[sf[3]])

    def test_initialize_hardware_enables_and_zeros(self):
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        arm = Mock()
        arm.is_enabled.side_effect = [False, True]
        arm.enable.return_value = None

        hand = Mock()
        hand.joint_names = bench.HAND_NAMES
        statuses_before = {i: {"fsm_state": 0, "error_code": 0} for i in range(1, 17)}
        statuses_after = {i: {"fsm_state": 7, "error_code": 0} for i in range(1, 17)}
        hand.get_motor_statuses.side_effect = [statuses_before, statuses_before, statuses_after]
        q_flexed = np.full(16, 0.3)
        q_open = np.zeros(16)
        hand.get_joint_positions.side_effect = [q_open, q_open]

        prompts = []

        def fake_confirm(msg):
            prompts.append(msg)
            if "回零" in msg:
                return "回零"
            return ""

        with (
            patch.object(bench.hw, "connect_arm", return_value=arm),
            patch.object(bench.hw, "stationary_joint", return_value=np.zeros(6)),
            patch.object(bench.hw, "connect_hand", return_value=hand),
            patch.object(bench.hw, "home_hand_and_wait") as home_mock,
            patch.object(bench.hw, "prepare_hand") as prep_mock,
            patch.object(bench.hw, "wait_for_hand_to_settle", return_value=q_flexed),
        ):
            res = bench.initialize_hardware(
                cfg,
                enable_arm=True,
                hand_home=True,
                hand_enable=True,
                hand_zero_open=True,
                confirm=fake_confirm,
            )

        arm.enable.assert_called_once()
        home_mock.assert_called_once()
        prep_mock.assert_called_once_with(hand, allow_enable=True)
        hand.software_zero.assert_called_once()
        self.assertTrue(res["arm_enabled"])
        self.assertEqual(res["hand_enabled"], 16)
        np.testing.assert_allclose(res["hand_joint"], q_open)
        self.assertTrue(any("回零" in p for p in prompts))

    def test_execute_staged_massage_runs_four_phases(self):
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            located = _make_located_fixture(tmp_dir)
            plan_path = bench.position_plan(
                located,
                tmp_dir,
                cfg,
                repeats=1,
                slowdown=2.0,
                hover_height_m=0.06,
                hover_hold_s=0.4,
                prep_slowdown=2.0,
            )
            with np.load(plan_path) as data:
                start_q = data["start"].copy()

            arm = Mock()
            arm.is_enabled.return_value = True
            hand = Mock()
            hand.joint_names = bench.HAND_NAMES
            hand.get_joint_limits.return_value = tuple((-1.0, 2.0) for _ in range(16))
            hand.get_joint_positions.return_value = start_q[6:].tolist()

            follow_calls = []

            def fake_follow(arm_arg, hand_arg, cfg_arg, action_arg, cols, port, **kwargs):
                self.assertTrue(kwargs.get("command_only", False))
                follow_calls.append(
                    (
                        str(action_arg["stage"][0]),
                        bool(kwargs.get("arm_only", False)),
                        len(action_arg["time_s"]),
                    )
                )

            approval = (bench.digest(plan_path), None, None)
            prompts = []
            with (
                patch.object(bench.hw, "devices", return_value=(arm, hand)),
                patch.object(bench.hw, "prepare_hand"),
                patch.object(bench.hw, "stationary_joint", return_value=start_q[:6]),
                patch.object(bench.hw, "follow", side_effect=fake_follow),
                patch.object(bench.hw, "check_hand_tracking") as track_mock,
            ):
                out_dir = bench.execute(
                    plan_path,
                    use_sleeves=False,
                    pause_at_hover=True,
                    confirm=lambda msg: prompts.append(msg) or "",
                )

            self.assertTrue((out_dir / "plan.npz").is_file())
            self.assertEqual(len(follow_calls), 3)
            self.assertEqual(follow_calls[0][0], bench.STAGE_HOVER)
            self.assertTrue(follow_calls[0][1])
            self.assertEqual(follow_calls[1][0], bench.STAGE_DESCEND)
            self.assertTrue(follow_calls[1][1])
            self.assertEqual(follow_calls[2][0], bench.STAGE_MASSAGE)
            self.assertFalse(follow_calls[2][1])
            self.assertGreater(hand.move_joints.call_count, 0)
            track_mock.assert_called_once()
            self.assertEqual(len(prompts), 1)
            self.assertIn("上方悬停", prompts[0])

    def test_execute_split_approach_and_massage(self):
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            located = _make_located_fixture(tmp_dir)
            plan_path = bench.position_plan(
                located,
                tmp_dir,
                cfg,
                repeats=1,
                slowdown=2.0,
                hover_height_m=0.06,
                hover_hold_s=0.4,
                prep_slowdown=2.0,
            )
            with np.load(plan_path) as data:
                start_q = data["start"].copy()
                prim0_arm = data["primitive_start"][:6].copy()

            arm = Mock()
            arm.is_enabled.return_value = True
            hand = Mock()
            hand.joint_names = bench.HAND_NAMES
            hand.get_joint_limits.return_value = tuple((-1.0, 2.0) for _ in range(16))
            hand.get_joint_positions.return_value = start_q[6:].tolist()

            calls_1 = []
            with (
                patch.object(bench.hw, "devices", return_value=(arm, hand)),
                patch.object(bench.hw, "prepare_hand"),
                patch.object(bench.hw, "stationary_joint", return_value=start_q[:6]),
                patch.object(
                    bench.hw,
                    "follow",
                    side_effect=lambda *a, **kw: calls_1.append(
                        (str(a[3]["stage"][0]), bool(kw.get("arm_only", False)))
                    ),
                ),
            ):
                bench.execute(plan_path, stages="approach", use_sleeves=False)

            self.assertEqual(
                calls_1, [(bench.STAGE_HOVER, True), (bench.STAGE_DESCEND, True)]
            )
            self.assertEqual(hand.move_joints.call_count, 0)

            calls_2 = []
            with (
                patch.object(bench.hw, "devices", return_value=(arm, hand)),
                patch.object(bench.hw, "prepare_hand"),
                patch.object(bench.hw, "stationary_joint", return_value=prim0_arm),
                patch.object(
                    bench.hw,
                    "follow",
                    side_effect=lambda *a, **kw: calls_2.append(
                        (str(a[3]["stage"][0]), bool(kw.get("arm_only", False)))
                    ),
                ),
                patch.object(bench.hw, "check_hand_tracking") as track_mock,
            ):
                bench.execute(plan_path, stages="massage", use_sleeves=False)

            self.assertEqual(calls_2, [(bench.STAGE_MASSAGE, False)])
            self.assertGreater(hand.move_joints.call_count, 0)
            track_mock.assert_called_once()

    def test_execute_aborts_on_hover_prompt_q(self):
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            located = _make_located_fixture(tmp_dir)
            plan_path = bench.position_plan(located, tmp_dir, cfg, repeats=1, slowdown=2.0)
            with np.load(plan_path) as data:
                start_q = data["start"].copy()
            arm = Mock()
            arm.is_enabled.return_value = True
            hand = Mock()
            hand.joint_names = bench.HAND_NAMES
            hand.get_joint_limits.return_value = tuple((-1.0, 2.0) for _ in range(16))
            hand.get_joint_positions.return_value = start_q[6:].tolist()
            approval = (bench.digest(plan_path), None, None)
            with (
                patch.object(bench.hw, "devices", return_value=(arm, hand)),
                patch.object(bench.hw, "prepare_hand"),
                patch.object(bench.hw, "stationary_joint", return_value=start_q[:6]),
                patch.object(bench.hw, "follow") as follow_mock,
            ):
                with self.assertRaisesRegex(RuntimeError, "上方悬停处中止"):
                    bench.execute(
                        plan_path,
                        None,
                        approval,
                        None,
                        use_sleeves=False,
                        pause_at_hover=True,
                        confirm=lambda _msg: "q",
                    )
            self.assertEqual(follow_mock.call_count, 1)

    def test_real_dec14_located_four_stage_plan(self):
        located = (
            ROOT
            / "workflow/output/rm65_gaia/massage/20261214/localization/located_20261214_175209_080489/located_motion.npz"
        )
        if not located.is_file():
            self.skipTest("requires Dec 14 located_motion.npz")
        cfg = dict(
            robot_host="192.168.1.19",
            robot_port=8080,
            tool="Arm_Tip",
            hand_port=bench.hw.DEFAULT_HAND_PORT,
        )
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = bench.position_plan(located, tmp, cfg, repeats=2, slowdown=2.0)
            with np.load(plan_path) as data:
                sf = data["stage_frames"]
                self.assertEqual(len(sf), 5)
                self.assertGreater(float(data["time_s"][-1]), 10.0)
                self.assertEqual(data["shoulders_base_m"].shape, (2, 3))
                self.assertEqual(data["T_base_shoulder"].shape, (4, 4))

    def test_draw_shoulder_skeleton_geoms(self):
        import mujoco

        model = bench.hw.load_model()
        scene = mujoco.MjvScene(model, maxgeom=100)
        scene.ngeom = 0
        shoulders = np.array([[-0.3, -0.4, 0.15], [-0.4, -0.35, 0.15]])
        pose = np.eye(4)
        pose[:3, 3] = shoulders[1]
        bench._draw_shoulder_skeleton(scene, shoulders, pose)
        # 1 bone capsule + 2 shoulder spheres + 3 frame axis capsules
        self.assertEqual(scene.ngeom, 6)


if __name__ == "__main__":
    unittest.main()
