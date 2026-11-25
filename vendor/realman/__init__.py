"""项目内 API2 加载器；原始 SDK 文件保持不变，导入时不初始化通信线程。"""
from importlib import import_module
import platform
import struct
import sys
import threading

_lock = threading.Lock()
_initialized = False


def load_sdk():
    """加载供应商模块和原生库，不调用 rm_init，也不建立机械臂连接。"""
    if (sys.platform not in ('linux', 'win32') or struct.calcsize('P') != 8
            or platform.machine().lower() not in ('x86_64', 'amd64')):
        raise ImportError('此项目的 RealMan SDK 加载入口支持 Linux/Windows x64')
    return import_module('.Robotic_Arm.rm_robot_interface', __name__)


def create_robot():
    """首次显式连接时初始化一次进程级 SDK，创建不含连接的新实例。"""
    global _initialized
    sdk = load_sdk()
    with _lock:
        if not _initialized:
            code = sdk.rm_init(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
            if code != 0:
                raise RuntimeError(f'RealMan rm_init 失败，code={code}')
            _initialized = True
    return sdk.RoboticArm()


__all__ = ['load_sdk', 'create_robot']
