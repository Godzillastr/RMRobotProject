"""手套动捕/BLE → RM65 + GaiaHand MuJoCo 仿真；不连接实体机器人。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.sim_teleop.app import main


if __name__ == '__main__':
    raise SystemExit(main())
