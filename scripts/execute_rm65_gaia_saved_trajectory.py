"""按保存的时间轴执行已确认的 skeleton_continuous 轨迹一次，不进行重定向或重定时。

默认运行会连接实机；--check-only 只检查文件，不连接机械臂、机械手或动捕。
固定关节轨迹回放不连接动捕、不检测 Rigid1；执行前需恢复保存的机械臂/机械手起点。
"""

import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

import replay_rm65_gaia_hardware as workflow


PLAN_FILE = (Path(__file__).resolve().parents[1] / 'workflow/output/rm65_gaia/hardware_replay/runs/'
             'rm65_gaia_20261202_skeleton_continuous.npz')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true', help='仅离线检查，不连接设备或执行运动')
    args = parser.parse_args(argv)
    args.file = PLAN_FILE
    model, action, config = workflow.load_plan(args.file)
    # load_plan can convert old preparation segments. This entry point must
    # preserve the exact saved samples, including the original clock/stages.
    with np.load(args.file, allow_pickle=False) as saved:
        if any(not np.array_equal(action[name], saved[name])
               for name in ('time_s', 'qpos', 'stage')):
            raise ValueError('执行器会改写这份旧格式轨迹；已拒绝执行，未连接实机。')
    # Construction only: GaiaHand loads no SDK and opens no serial port here.
    hand_names = workflow.GaiaHand(config['hand_port']).joint_names
    limits = model.jnt_range[workflow.replay.joint_info(model, hand_names)]
    arm, _ = workflow.check_trajectory(action['time_s'], action['qpos'], model, hand_names, limits)
    times = action['time_s']
    first_recorded = int(np.flatnonzero(action['stage'] == workflow.RECORDED_STAGE)[0])
    print('固定轨迹：', args.file, flush=True)
    print(f'原时间轴 1 倍速，仅执行一次：总计 {times[-1]:.2f} s；'
          f'准备 {times[first_recorded]:.2f} s；动作 {times[-1] - times[first_recorded]:.2f} s。',
          flush=True)
    print(f'机械臂 {config["robot_host"]}:{config["robot_port"]}；工具 {config["tool"]}', flush=True)
    print('机械手串口：', config['hand_port'], flush=True)
    print('要求机械臂起点（度）：', np.round(np.rad2deg(action['qpos'][0, arm]), 2).tolist(), flush=True)
    if args.check_only:
        print('离线文件、模型限位及指令速度/加速度检查通过；未连接设备。', flush=True)
        return 0

    # Fixed joint playback needs no mocap scene or calibration. Live joint start,
    # SDK limits and feedback checks still run in the existing executor.
    args.command_only = True
    args.enable_hand = True
    args.hand_unicast = False
    args.feedback_port = 8089
    print('开始固定轨迹回放：不连接动捕、不检测 Rigid1；保留起点、限位和跟踪检查。Ctrl+C 中止。', flush=True)
    return workflow.run_standalone(partial(workflow.execute, check_target=False), args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as error:
        print(f'执行失败：{error}', file=sys.stderr)
        for note in getattr(error, '__notes__', ()):
            print(note, file=sys.stderr)
        raise SystemExit(1)
