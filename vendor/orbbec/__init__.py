"""内置 Orbbec SDK v1：Linux / Windows x64，CPython 3.12。"""
import importlib
import os
from pathlib import Path
import platform
import struct
import sys

if (sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12)
        or struct.calcsize('P') != 8 or platform.machine().lower() not in ('x86_64', 'amd64')
        or sys.platform not in ('linux', 'win32')):
    raise ImportError('内置 Orbbec SDK 需要 Linux/Windows x64、CPython 3.12；见 vendor/orbbec/README.md')

_binary_dir = Path(__file__).resolve().parent / ('windows_x64' if sys.platform == 'win32' else 'linux_x64')
# 在包内加载平台扩展，不修改全局 sys.path 或 PATH。
__path__.append(str(_binary_dir))
_dll_directory = None
if sys.platform == 'win32':
    # 保留句柄，供 SDK 后续动态加载依赖库使用。
    _dll_directory = os.add_dll_directory(str(_binary_dir))
sdk = importlib.import_module('.pyorbbecsdk', __name__)
Config, Context, OBFormat = sdk.Config, sdk.Context, sdk.OBFormat
OBSensorType, Pipeline = sdk.OBSensorType, sdk.Pipeline
__all__ = ['sdk', 'Config', 'Context', 'OBFormat', 'OBSensorType', 'Pipeline']
