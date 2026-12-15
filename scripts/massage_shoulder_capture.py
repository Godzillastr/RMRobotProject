"""Capture RGB-D and stationary TCP, without opening motor control or moving."""

import sys
from pathlib import Path
import time
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.camera import OrbbecCamera
from modules.robot_arm.realman import RealManRobotArm
from vendor.realman import create_robot


def capture(path, host, port):
    robot = create_robot()
    if robot.rm_create_robot_arm(host, port).id < 0:
        raise RuntimeError("无法读取 RM65 当前 TCP")

    def read(fn):
        code, x = fn()
        if code:
            raise RuntimeError(f"{fn.__name__} 读取失败 {code}")
        return x

    def state():
        for fn, name in [
            (robot.rm_get_current_work_frame, "Base"),
            (robot.rm_get_current_tool_frame, "Arm_Tip"),
        ]:
            frame = read(fn)
            if frame["name"] != name or not np.allclose(
                RealManRobotArm._matrix(frame["pose"]), np.eye(4), atol=1e-6
            ):
                raise ValueError("定位需要 Base 和零偏置 Arm_Tip")
        data = read(robot.rm_get_current_arm_state)
        if any(str(c) != "0" for c in data["err"]["err"]):
            raise RuntimeError("控制器报告异常")
        return np.radians(data["joint"]), RealManRobotArm._matrix(data["pose"])

    try:
        joint, tcp = state()
        images = []
        depths = []
        with OrbbecCamera() as cam:
            time.sleep(0.8)
            info = {
                s + "_" + k: fn(s)
                for s in ("color", "depth")
                for k, fn in [
                    ("intr", cam.get_intrinsics),
                    ("dist", cam.get_distortion),
                ]
            }
            info["T_color_depth"] = cam.get_extrinsics().tolist()
            for _ in range(20):
                color, depth = cam.read(2000)
                images.append(color[:, :, :3].copy())
                depths.append(depth * 0.001)
                time.sleep(0.065)
                q, t = state()
                if (
                    np.max(abs(q - joint)) > 0.002
                    or np.linalg.norm(t[:3, 3] - tcp[:3, 3]) > 0.001
                    or np.linalg.norm(t[:3, :3] - tcp[:3, :3]) > 0.005
                ):
                    raise ValueError("采集期间机械臂移动，请停稳后重新定位")
    finally:
        robot.rm_delete_robot_arm()
    if len({x.tobytes() for x in depths}) < 10:
        raise ValueError("深度流未更新")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            color=images,
            depth_m=depths,
            info=json.dumps(info),
            joint=joint,
            T_base_tcp=tcp,
            host=host,
            port=port,
            time_ns=time.time_ns(),
        )
    print(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--host", default="192.168.1.19")
    parser.add_argument("--port", type=int, default=8080)
    a = parser.parse_args()
    capture(a.path, a.host, a.port)
