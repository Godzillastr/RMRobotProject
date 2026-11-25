"""按需加载固定的 HandSDK 1.1.1；不打开设备，不修改全局搜索路径。"""
from importlib import machinery, util
from pathlib import Path
import platform
import struct
import sys
import threading

_lock = threading.RLock()


def load_sdk():
    """加载项目内二进制包；SDK 自身可能在 vendor/gaia/logs 创建日志。"""
    if (sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12)
            or struct.calcsize('P') != 8
            or platform.machine().lower() not in ('x86_64', 'amd64')
            or sys.platform not in ('linux', 'win32')):
        raise ImportError('Gaia SDK 要求 Linux/Windows x64、CPython 3.12')
    target = Path(__file__).resolve().parent / 'sdk' / (
        'linux_x64' if sys.platform == 'linux' else 'windows_x64') / 'hand'
    with _lock:
        existing = sys.modules.get('hand')
        if existing is not None:
            origin = getattr(existing, '__file__', None)
            if not origin or Path(origin).resolve().parent != target:
                raise ImportError('已有其他来源的 hand 模块；请在新进程中使用 vendor.gaia')
            return existing
        binary = next((target / ('__init__' + suffix)
                       for suffix in machinery.EXTENSION_SUFFIXES
                       if (target / ('__init__' + suffix)).is_file()), None)
        if binary is None:
            raise ImportError(f'找不到 Gaia SDK 二进制包：{target}')
        spec = util.spec_from_file_location('hand', binary,
                                           submodule_search_locations=[str(target)])
        module = util.module_from_spec(spec)
        sys.modules['hand'] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            for name in list(sys.modules):
                if name == 'hand' or name.startswith('hand.'):
                    del sys.modules[name]
            raise
        return module


def create_hand(*, side, port):
    """创建尚未连接的 GaiaHand20 单手实例；串口必须显式指定。"""
    return load_sdk().create_hand('gaiahand20', side, port=port,
                                  use_slcan=True, has_main_board=True)


__all__ = ['load_sdk', 'create_hand']
