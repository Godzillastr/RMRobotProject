"""Shared collection launchers; independent modes never start the other source."""

import argparse
from pathlib import Path

from modules.capture.common.paths import OUTPUT_ROOT
from workflow.capture._runner import run_module


def main(mode, argv=None):
    parser = argparse.ArgumentParser(description=f"{mode} 数据录制", add_help=False)
    parser.add_argument("--python", help="覆盖默认 capture 环境的解释器")
    args, remaining = parser.parse_known_args(argv)
    flags = {"mocap": "--mocap-only", "glove": "--glove-only", "combined": None,
             "video_tactile": "--video-tactile"}
    flag = flags[mode]
    if any(option in remaining for option in flags.values() if option):
        parser.error("请通过对应 workflow 选择采集源，不要额外指定单路模式")
    if "--help" in remaining or "-h" in remaining:
        from modules.capture.common.capture import main as capture_main
        parser.print_help()
        return capture_main(["--help"])
    has_output = any(option == "--output" or option.startswith("--output=") for option in remaining)
    if not has_output:
        remaining.extend(("--output", str(OUTPUT_ROOT / mode)))
    if flag:
        remaining.append(flag)
    if mode == "video_tactile":
        remaining.append("--live-tactile")
    return run_module("modules.capture.common.capture", remaining, "capture", args.python,
                      wait_on_interrupt="--live-tactile" in remaining or "--rgbd" in remaining)
