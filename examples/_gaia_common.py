"""示例共享参数和显式设备生命周期；仅命令行入口调用。"""
import math
import sys
import time

from modules.hand import GaiaHand


def add_arguments(parser):
    parser.add_argument('--hardware', action='store_true', help='显式连接真实设备；默认仅预览')
    parser.add_argument('--dry-run', action='store_true', help='只校验输入，不加载 SDK 或连接')
    parser.add_argument('--port', help='真实设备串口，运行硬件时必须指定')
    parser.add_argument('--side', choices=('right', 'left'), default='right')
    parser.add_argument('--mechanical-zero', action='store_true', help='运动前执行厂家机械回零')
    parser.add_argument('--home-wait', type=float, default=10., help='机械回零后固定等待秒数，不是完成反馈')
    parser.add_argument('--software-zero', action='store_true', help='正常流程结束前调用 SDK 软件回零')
    parser.add_argument('--settle', type=float, default=2., help='运动后固定等待秒数，不是到位反馈')


def validate_arguments(parser, args):
    if not math.isfinite(args.home_wait) or args.home_wait <= 0:
        parser.error('--home-wait 必须为有限正数')
    if not math.isfinite(args.settle) or args.settle < 0:
        parser.error('--settle 必须为有限非负数')
    if args.hardware and not args.dry_run and not args.port:
        parser.error('--hardware 必须同时指定 --port')


def run_hardware(args, action, *, enable=True):
    """回零、等待、使能和退出清理均在示例层显式安排。"""
    hand = GaiaHand(args.port, side=args.side)
    enable_attempted = False
    try:
        hand.connect()
        if args.mechanical_zero:
            hand.mechanical_zero()
            time.sleep(args.home_wait)
        if enable:
            hand.set_position_filter(3)
            time.sleep(.5)
            enable_attempted = True
            hand.enable()
        result = action(hand)
        if args.software_zero:
            hand.software_zero()
        if enable or args.software_zero:
            time.sleep(args.settle)
            hand.wait_commands()
        return result
    finally:
        primary = sys.exception()
        errors = []
        operations = []
        if enable_attempted and hand.is_connected():
            operations.append(hand.disable)
        operations.append(hand.disconnect)
        for operation in operations:
            try:
                operation()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            if primary is not None:
                for error in errors:
                    primary.add_note('机械手清理失败：' + repr(error))
            else:
                raise BaseExceptionGroup('机械手清理失败', errors)
