"""读取当前机械臂、右手机械手与动捕，保存可重复执行的回放计划。"""

import argparse
from datetime import datetime
from pathlib import Path
import shlex
import sys

from replay_rm65_gaia_hardware import (DEFAULT_PLAN_DIR, add_arm_options, add_plan_options,
                                      plan, run_standalone)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arm_options(parser)
    add_plan_options(parser, standalone=True)
    args = parser.parse_args(argv)
    if args.file is None:
        stamp = datetime.now().strftime('%Y%m%dT%H%M%S_%f')
        args.file = DEFAULT_PLAN_DIR / f'rm65_gaia_{stamp}.npz'
    args.file = args.file.expanduser().resolve()
    if args.file.exists():
        parser.error(f'计划文件已存在，请指定新的 --file：{args.file}')

    status = run_standalone(plan, args)
    if status == 0:
        executor = Path(__file__).resolve().with_name('execute_rm65_gaia_hardware.py')
        command = [sys.executable, str(executor), str(args.file)]
        print('预览命令', shlex.join(command + ['--preview']))
        print('执行命令', shlex.join(command))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
