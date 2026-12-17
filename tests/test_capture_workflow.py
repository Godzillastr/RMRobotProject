"""数据采集工作流：模式隔离、实时触觉状态、RGBD/视频同步与机械臂只读采样。"""

import argparse
import asyncio
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from modules.capture.common import capture
from modules.capture.common.arm_capture import read_joints
from modules.capture.common.rgbd import Nearest, synchronize, synchronize_video_tactile, tracked_body
from modules.capture.mocap.demo import demo_assets
from modules.capture.visualization.capture_tactile import LiveTactileState


def arguments(**changes):
    values = dict(demo=False, mocap_only=False, glove_only=False,
                  coordinate_unit="unknown", up_axis="unknown", skeleton_space="local",
                  max_delta_ms=30, print_hz=1, data_timeout=5, duration=0.02,
                  name="TG124-R", vmax=500, history_seconds=30, fps=20)
    return argparse.Namespace(**(values | changes))


class CaptureWorkflowTests(unittest.TestCase):
    def test_mocap_only_never_starts_bluetooth(self):
        args = arguments(mocap_only=True)

        async def mocap(receiver):
            receiver.emit(capture.make_sample("mocap", 1, {
                "frame_number": 1, "markers": [{"id": 7, "x": 1, "y": 2, "z": 3}]}))

        async def forbidden(receiver):
            raise AssertionError("动捕单独录制不应连接蓝牙")

        with TemporaryDirectory() as temp:
            recorder = capture.Recorder(Path(temp) / "session", args)
            with patch.object(capture.Capture, "glove", forbidden), patch.object(capture.Capture, "mocap", mocap):
                asyncio.run(capture.run(args, recorder))
            self.assertEqual(recorder.counts["mocap"], 1)
            self.assertEqual(recorder.counts["glove"], 0)
            self.assertTrue(recorder.metadata["capture_ok"])

    def test_glove_only_records_every_frame_without_starting_mocap(self):
        args = arguments(glove_only=True)

        async def glove(receiver):
            receiver.emit(capture.make_sample("glove", 1, {"adc": [12] * 45}))
            receiver.emit(capture.make_sample("glove", 2, {"adc": [14] * 45}))

        async def forbidden(receiver):
            raise AssertionError("手套单独录制不应连接动捕")

        with TemporaryDirectory() as temp:
            recorder = capture.Recorder(Path(temp) / "session", args)
            with patch.object(capture.Capture, "glove", glove), patch.object(capture.Capture, "mocap", forbidden):
                asyncio.run(capture.run(args, recorder))
            rows = [json.loads(line) for line in (recorder.directory / "glove_raw.jsonl").read_text().splitlines()]
            self.assertEqual([r["data"]["adc"][0] for r in rows], [12, 14])
            self.assertEqual(recorder.counts["mocap"], 0)
            self.assertEqual(recorder.counts["paired"], 0)
            self.assertTrue(recorder.metadata["capture_ok"])
            self.assertEqual(recorder.metadata["capture_mode"], "glove_only")

    def test_live_tactile_keeps_latest_display_but_records_every_frame(self):
        args = arguments(glove_only=True, duration=None)
        state = LiveTactileState()

        async def glove(receiver):
            for sequence in range(1, 101):
                receiver.emit(capture.make_sample("glove", sequence, {"adc": [sequence] * 45}))
            state.stop.set()
            try:
                await receiver.stop.wait()
            finally:
                await asyncio.sleep(0.02)
                receiver.emit(capture.make_sample("glove", 101, {"adc": [101] * 45}))

        with TemporaryDirectory() as temp:
            recorder = capture.Recorder(Path(temp) / "session", args)
            with patch.object(capture.Capture, "glove", glove):
                asyncio.run(asyncio.wait_for(capture.run(args, recorder, preview=state), 3))
            rows = [json.loads(line) for line in (recorder.directory / "glove_raw.jsonl").read_text().splitlines()]
            self.assertEqual([r["sequence"] for r in rows], list(range(1, 102)))
            self.assertEqual(state.take_latest().data["adc"], [101] * 45)
            self.assertIsNone(state.take_latest())
            self.assertTrue(recorder.metadata["capture_ok"])

    def test_rgbd_sync_uses_receipt_time_and_arm_join(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "camera.csv").write_text(
                "kind,index,monotonic_ns,scale_mm\ncolor,0,100000000,\n"
                "depth,0,120000000,1\ncolor,1,140000000,\n")
            for source, stamp, data in [
                ("arm", 99000000, {"joint_deg": [-1, 2, 3, 4, 5, -6]}),
                ("glove", 120000000, {"adc": [1] * 45}),
                ("mocap", 120000000, demo_assets(1, 0, "local")),
            ]:
                (directory / f"{source}_raw.jsonl").write_text(json.dumps(
                    dict(sequence=7, received_monotonic_ns=stamp, data=data)))
            stats = synchronize(directory, SimpleNamespace(
                max_delta_ms=30, rigid_name="demo-tool", record_arm=True))
            self.assertEqual(stats["arm_matched"], 1)
            self.assertEqual(stats["complete"], 1)
            with (directory / "rgbd_sync.csv").open() as stream:
                first, second = csv.DictReader(stream)
            self.assertEqual(first["arm_sequence"], "7")
            self.assertEqual(first["arm_delta_ms"], "-1.0")
            self.assertEqual([int(first[f"arm_j{i}_deg"]) for i in range(1, 7)], [-1, 2, 3, 4, 5, -6])
            self.assertEqual(second["arm_j1_deg"], "")
            self.assertEqual(second["complete"], "0")

    def test_video_tactile_sync_matches_nearest_glove_sample(self):
        stream = Nearest([(100, "a"), (104, "b")])
        self.assertEqual(stream.match(98, 2), ("a", .000002))
        self.assertEqual(stream.match(103, 2), ("b", .000001))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "camera.csv").write_text(
                "kind,index,monotonic_ns,scale_mm\ncolor,0,100000000,\ncolor,1,170000000,\n")
            (directory / "glove_raw.jsonl").write_text(
                json.dumps({"received_monotonic_ns": 101000000, "sequence": 5,
                            "data": {"adc": list(range(45))}}) + "\n")
            counts = synchronize_video_tactile(directory, 30)
            self.assertEqual(counts, {"color": 2, "glove_matched": 1})
            with (directory / "video_tactile_sync.csv").open() as stream:
                first, second = csv.DictReader(stream)
            self.assertEqual(first["glove_sequence"], "5")
            self.assertEqual(first["adc_45"], "44")
            self.assertEqual(second["glove_sequence"], "")
            self.assertEqual(second["adc_01"], "")

    def test_arm_feedback_accepts_only_six_finite_joints(self):
        robot = Mock(spec=["rm_get_joint_degree"])
        angles = [-1.2, 2, 3, -4, 5, 6]
        robot.rm_get_joint_degree.return_value = (0, angles)
        self.assertEqual(read_joints(robot), angles)
        for result in [(-2, angles), (0, angles[:5]), (0, [float("nan")] * 6)]:
            robot.rm_get_joint_degree.return_value = result
            with self.assertRaises((RuntimeError, ValueError)):
                read_joints(robot)
        self.assertFalse(tracked_body({"rigid_bodies": [{"name": "Rigid1", "is_tracked": False}]}, "Rigid1"))


if __name__ == "__main__":
    unittest.main()
