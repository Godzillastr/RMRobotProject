"""Run the capture module with its configured interpreter, preserving exit codes."""

from pathlib import Path
import subprocess

from modules.capture.common.paths import ROOT, runtime_python


_PATH_OPTIONS = {
    'modules.capture.common.capture': {'--output'},
}


def _caller_path_args(module, args):
    options = _PATH_OPTIONS.get(module, set())
    result = []
    expect_path = False
    for argument in map(str, args):
        if expect_path:
            result.append(str(Path(argument).expanduser().absolute()))
            expect_path = False
            continue
        option, equal, value = argument.partition('=')
        if option in options:
            if equal:
                argument = option + '=' + str(Path(value).expanduser().absolute())
            else:
                expect_path = True
        result.append(argument)
    return result


def run_module(module, args, runtime, python=None, *, wait_on_interrupt=False):
    interpreter = Path(python).expanduser().absolute() if python else runtime_python(runtime)
    if not interpreter.is_file():
        raise FileNotFoundError(f"解释器不存在：{interpreter}；请确认 capture 环境或使用 --python 指定")
    command = [str(interpreter), "-m", module, *_caller_path_args(module, args)]
    if wait_on_interrupt:
        # Terminal Ctrl+C reaches both processes. Let the recorder finish BLE
        # teardown and flush files instead of subprocess.call killing it.
        with subprocess.Popen(command, cwd=ROOT) as process:
            while True:
                try:
                    return process.wait()
                except KeyboardInterrupt:
                    continue
    return subprocess.call(command, cwd=ROOT)
