"""启动时采集 100 帧软件置零，再循环输出读取时刻、单次耗时和读数；Ctrl+C 退出。"""
import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.forcesensor import KunweiForceSensor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='/dev/ttyUSB0', help='传感器串口，默认 /dev/ttyUSB0')
    parser.add_argument('--baudrate', type=int, default=460800, help='波特率，默认 460800')
    parser.add_argument('--timeout', type=float, default=1.0, help='单次请求超时，单位秒，默认 1')
    parser.add_argument('--interval', type=float, default=0.1,
                        help='每次输出后的等待秒数，默认 0.1；0 表示不额外等待')
    args = parser.parse_args(argv)
    if not args.port.strip():
        parser.error('--port 不能为空')
    if args.baudrate <= 0:
        parser.error('--baudrate 必须为正整数')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout 必须为有限正数')
    if not math.isfinite(args.interval) or args.interval < 0:
        parser.error('--interval 必须为有限非负数')

    sensor = None
    result = 0
    try:
        sensor = KunweiForceSensor(args.port, baudrate=args.baudrate, timeout=args.timeout)
        sensor.initialize()
        print('请保持传感器静止、无额外接触：正在采集 100 帧进行软件置零……',
              file=sys.stderr, flush=True)
        sensor.zero(sample_count=100)
        print('软件置零完成，后续读数已扣除本次启动的零偏。', file=sys.stderr, flush=True)
        while True:
            read_time = datetime.now().astimezone().isoformat(timespec='milliseconds')
            start = time.perf_counter()
            force = sensor.read()
            elapsed_ms = (time.perf_counter() - start) * 1000
            print(
                f'[{read_time}] 耗时={elapsed_ms:.3f} ms | '
                f'Fx={force[0]:.6f} N, Fy={force[1]:.6f} N, Fz={force[2]:.6f} N | '
                f'Mx={force[3]:.6f} N·m, My={force[4]:.6f} N·m, Mz={force[5]:.6f} N·m',
                flush=True,
            )
            if args.interval:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\n已停止读取。', file=sys.stderr)
    except Exception as exc:
        detail = f'：{exc.__cause__}' if exc.__cause__ is not None else ''
        print(f'传感器测试失败：{exc}{detail}', file=sys.stderr)
        result = 1
    finally:
        if sensor is not None:
            try:
                sensor.disconnect()
            except Exception as exc:
                print(f'关闭传感器失败：{exc}', file=sys.stderr)
                result = 1
    return result


if __name__ == '__main__':
    raise SystemExit(main())
