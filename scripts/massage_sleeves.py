"""Isolated BLE receiver for TG629-L using the existing A5 packet decoder."""

import argparse
import asyncio
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules/sim_teleop"))
from capture_worker import glove_loop  # noqa: E402

if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--name", default="TG629-L")
    args.add_argument("--address")
    args.add_argument("--uuid")
    sys.path.insert(0, str(Path.home() / "文档/Hand_Motion/Hand_data"))
    asyncio.run(glove_loop(args.parse_args(), asyncio.Event()))
