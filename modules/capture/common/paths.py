"""采集工作流共享路径与运行环境。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = ROOT / "workflow/output/capture"
SDK_ROOT = ROOT / "vendor/hdx"
CAPTURE_PYTHON = Path.home() / "文档/Hand_Motion/.venvs/capture/bin/python"


def runtime_python(name="capture"):
    if name != "capture":
        raise KeyError(f"未配置的采集解释器：{name}")
    return CAPTURE_PYTHON.expanduser()
