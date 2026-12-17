"""Read-only RM65-B feedback in a separate process to isolate blocking SDK calls."""
import asyncio
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import select
import subprocess
import sys
import time

from modules.capture.common.paths import ROOT
from modules.capture.common.samples import make_sample

LOG = logging.getLogger("capture")


def read_joints(robot):
    code, values = robot.rm_get_joint_degree()
    if code != 0:
        raise RuntimeError(f"rm_get_joint_degree 失败，SDK 状态码 {code}")
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise ValueError(f"RM65-B 需要六个有限关节角，收到 {values!r}")
    return list(values)


def record(host, port, hz, output, demo):
    robot = None
    if not demo:
        # Use the local API2 loader only in this worker, never during replay.
        sys.path.insert(0, str(ROOT))
        from vendor.realman import create_robot
        robot = create_robot()
        if robot.rm_create_robot_arm(host, port).id < 0:
            raise RuntimeError(f"无法连接 RM65-B {host}:{port}")
    try:
        with output.open("x", buffering=1) as stream:
            sequence = 0
            while not select.select([sys.stdin], [], [], 0)[0]:
                start = time.perf_counter_ns()
                angles = ([math.sin(sequence / 10 + i) * 30 for i in range(6)]
                          if demo else read_joints(robot))
                sequence += 1
                sample = make_sample("arm", sequence, {"joint_deg": angles, "request_monotonic_ns": start})
                stream.write(json.dumps(asdict(sample), allow_nan=False) + "\n")
                remaining = 1 / hz - (time.perf_counter_ns() - start) / 1e9
                if select.select([sys.stdin], [], [], max(0, remaining))[0]:
                    break
    finally:
        if robot is not None:
            robot.rm_delete_robot_arm()


def start(args, directory):
    command = [sys.executable, "-m", "modules.capture.common.arm_capture", args.robot_host,
               str(args.robot_port), str(args.arm_hz), str(directory / "arm_raw.jsonl")]
    if args.demo:
        command.append("--demo")
    with (directory / "arm.log").open("xb") as log:
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log,
                                start_new_session=True)


async def watch(process, directory, hz):
    path = directory / "arm_raw.jsonl"
    last, size = time.monotonic(), 0
    while process.poll() is None:
        await asyncio.sleep(.25)
        current = path.stat().st_size if path.exists() else 0
        if current > size:
            if not size:
                LOG.info("已收到机械臂 J1–J6 关节角（度）")
            last, size = time.monotonic(), current
        if time.monotonic() - last > max(5, 2 / hz):
            raise RuntimeError("机械臂关节反馈超时，请检查 arm.log")
    raise RuntimeError("机械臂采集进程提前退出，请检查 arm.log")


def finish(process):
    try:
        code = process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise RuntimeError("机械臂采集进程关闭超时，请检查 arm.log")
    if code:
        raise RuntimeError(f"机械臂采集失败（退出码 {code}），请检查 arm.log")


if __name__ == "__main__":
    record(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), "--demo" in sys.argv[5:])
