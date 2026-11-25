"""GaiaHand20 基础控制示例；默认只预览，--hardware 才连接设备。"""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples._gaia_common import add_arguments, run_hardware, validate_arguments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument('--positions', type=float, nargs=16, metavar='RAD', help='16 个主动关节目标，rad')
    parser.add_argument('--speed', type=float, default=1., help='广播兼容参数，仅接受 1，不设置电机速度')
    args = parser.parse_args(argv)
    validate_arguments(parser, args)
    if not math.isfinite(args.speed) or args.speed != 1:
        parser.error('广播位置命令不支持速度比例，--speed 仅接受 1，不设置电机速度')
    if args.positions is not None and not all(math.isfinite(x) for x in args.positions):
        parser.error('--positions 必须全部为有限弧度值')
    preview = dict(hardware_connected=False, side=args.side, port=args.port,
                   mechanical_zero=args.mechanical_zero, home_wait_s=args.home_wait,
                   software_zero=args.software_zero, positions_rad=args.positions,
                   speed=args.speed)
    if not args.hardware or args.dry_run:
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0

    def action(hand):
        if args.positions is not None:
            hand.move_joints(args.positions, speed=args.speed)
            hand.wait_commands()
        return dict(joint_positions_rad=hand.get_joint_positions(), device_at_target_confirmed=False)

    result = run_hardware(args, action,
                          enable=args.positions is not None or args.software_zero)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
