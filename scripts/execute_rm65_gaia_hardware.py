"""执行已保存的 RM65-B 与 GaiaHand20 计划，也可单独预览。"""

import argparse
import json
from pathlib import Path

from replay_rm65_gaia_hardware import (DEFAULT_PLAN_DIR, execute, initialize, preview_plan,
                                      probe_hand, run_standalone)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', metavar='PLAN', help='规划脚本保存的 .npz 文件')
    parser.add_argument('--feedback-port', type=int, default=8089, help='接收机械臂实时反馈的 UDP 端口')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--preview', action='store_true', help='仅在 MuJoCo 中预览，不连接设备')
    actions.add_argument('--return-to-start', action='store_true', help='用 5%% MoveJ 将机械臂移到保存的固定起点')
    actions.add_argument('--test-hand', action='store_true', help='只测试食指 J3 的小幅运动，不连接机械臂')
    parser.add_argument('--start-pose', type=Path, help='回固定起点时使用的起点 JSON')
    parser.add_argument('--hand-unicast', action='store_true', help='通过逐轴方式发送手指位置指令')
    args = parser.parse_args(argv)
    if args.return_to_start:
        if args.file is not None:
            parser.error('--return-to-start 无需提供计划文件')
        args.start_pose = (args.start_pose or DEFAULT_PLAN_DIR / 'arm_start_pose.json').expanduser().resolve()
        if not args.start_pose.is_file():
            parser.error(f'找不到固定起点文件：{args.start_pose}')
        record = json.loads(args.start_pose.read_text(encoding='utf-8'))
        settings = record.get('robot') if isinstance(record, dict) else None
        if not isinstance(settings, dict) or set(settings) != {'robot_host', 'robot_port', 'tool'}:
            parser.error(f'固定起点缺少机械臂连接信息：{args.start_pose}')
        print('固定起点文件', args.start_pose, flush=True)
        init_args = argparse.Namespace(start_pose=args.start_pose, **settings)
        return run_standalone(initialize, init_args, needs_serial=False)

    if args.start_pose is not None:
        parser.error('--start-pose 仅用于 --return-to-start')
    if args.file is None:
        parser.error('请提供要执行或预览的计划文件')
    args.file = args.file.expanduser().resolve()
    if not args.file.is_file():
        parser.error(f'找不到计划文件：{args.file}')
    if args.preview:
        return run_standalone(preview_plan, args, needs_serial=False)
    if args.test_hand:
        return run_standalone(probe_hand, args)

    args.enable_hand = True
    print('将执行计划', args.file, flush=True)
    return run_standalone(execute, args)


if __name__ == '__main__':
    raise SystemExit(main())
