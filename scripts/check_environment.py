"""导入依赖与供应商原生库；不创建 SDK 连接、打开设备或运行测试。"""
import json
from pathlib import Path
import platform
import struct
import sys


def main():
    if (sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12)
            or struct.calcsize('P') != 8
            or platform.machine().lower() not in ('x86_64', 'amd64')
            or sys.platform not in ('linux', 'win32')):
        raise RuntimeError('本项目要求 Linux/Windows x64、CPython 3.12')
    # 仅当前检查进程定位项目，不修改全局 PATH/PYTHONPATH。
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    import numpy
    import scipy
    import serial
    import typing_extensions
    from modules.algorithm import AdmittanceModel, RM65Kinematics
    from modules.camera import OrbbecCamera
    from modules.forcesensor import KunweiForceSensor
    from modules.robot_arm import RealManRobotArm
    from modules.hand import GaiaHand, TrajectoryPlayer
    from vendor.gaia import load_sdk as load_gaia_sdk
    from vendor.realman import load_sdk
    load_sdk()  # 加载 .so/.dll，不实例化 RoboticArm，也不调用 rm_init。
    load_gaia_sdk()  # 只导入，不构造机械手、探测串口或连接。
    print(json.dumps({'python': list(sys.version_info[:3]), 'executable': sys.executable,
                      'numpy': numpy.__version__, 'scipy': scipy.__version__,
                      'opencv': cv2.__version__, 'pyserial': serial.__version__,
                      'sdk': ['realman', 'orbbec', 'gaia']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
