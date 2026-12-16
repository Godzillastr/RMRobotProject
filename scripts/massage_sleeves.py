"""Isolated BLE receiver for TG629-L using the existing A5 packet decoder."""

import argparse
import asyncio
import fcntl
import os
from pathlib import Path
import signal
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules/sim_teleop"))
from capture_worker import glove_loop  # noqa: E402


async def run(args):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    await glove_loop(args, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="TG629-L")
    parser.add_argument("--address")
    parser.add_argument("--uuid")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.home() / "文档/Hand_Motion/Hand_data"))
    # Keep the lock until the worker finishes disconnecting. The kernel
    # releases it on exit, even if a previous session was interrupted.
    lock_path = Path(tempfile.gettempdir()) / f"rmrobot-tg629-capture-{os.getuid()}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as capture_lock:
        try:
            fcntl.flock(capture_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("TG629-L 已有采集任务。先停止另一个测试格、标定格或回放。", file=sys.stderr)
            return 1
        asyncio.run(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
