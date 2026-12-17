"""独立预览 RM65 + GaiaHand 计划，并报告机械臂轨迹速度。

默认读取 workflow/output/rm65_gaia/hardware_replay/runs/ 下最新的 .npz 计划。
只使用 MuJoCo，不连接实机，也不需要 pyserial。运行解释器需与 notebook 的
PYTHON 一致（需要 mujoco）。

用法:
    python scripts/preview_rm65_gaia_plan.py [计划.npz]
    python scripts/preview_rm65_gaia_plan.py 计划.npz --speed 2 --preparation-speed 3
    python scripts/preview_rm65_gaia_plan.py --stats-only
"""

import argparse
from pathlib import Path
import sys
import unicodedata

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import replay_rm65_gaia_hardware as workflow


RECORDED_STAGE = workflow.RECORDED_STAGE


def positive_float(text):
    value = float(text)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('必须是有限正数')
    return value


def latest_plan(directory):
    plans = [path for path in Path(directory).glob('*.npz') if path.is_file()]
    if not plans:
        raise FileNotFoundError(f'{directory} 中没有 .npz 计划文件。')
    return max(plans, key=lambda path: path.stat().st_mtime)


def stage_segments(stage):
    names, starts = [], []
    for index, name in enumerate(stage):
        name = str(name)
        if not names or name != names[-1]:
            names.append(name)
            starts.append(index)
    ends = starts[1:] + [len(stage)]
    return list(zip(names, starts, ends))


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(char) in 'WF' else 1 for char in text)


def pad(text, width, *, right=False):
    text = str(text)
    spaces = ' ' * max(0, width - display_width(text))
    return spaces + text if right else text + spaces


def max_abs(values, axis=None):
    if values.size == 0:
        if axis == 0 and values.ndim == 2:
            return np.zeros(values.shape[1])
        return 0.
    return np.max(np.abs(values), axis=axis)


def peak_name(values, names):
    if values.size == 0:
        return '-'
    return names[int(np.argmax(values))]


def tcp_speeds(model, qpos, dt):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Link6')
    if body_id < 0:
        return None, None
    data = mujoco.MjData(model)
    positions = np.empty((len(qpos), 3), dtype=float)
    rotations = np.empty((len(qpos), 3, 3), dtype=float)
    for index, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        positions[index] = data.xpos[body_id]
        rotations[index] = data.xmat[body_id].reshape(3, 3)
    linear = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
    relative = np.einsum('nij,njk->nik', rotations[:-1].transpose(0, 2, 1), rotations[1:])
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angular = np.arccos(cosine) / dt
    return linear, angular


def compute_stats(model, action, stage):
    time_s = np.asarray(action['time_s'], dtype=float)
    qpos = np.asarray(action['qpos'], dtype=float)
    dt = np.diff(time_s)
    if len(time_s) < 2 or np.any(dt <= 0):
        raise ValueError('计划时间必须是递增序列。')

    arm = workflow.addresses(model, workflow.ARM_NAMES)
    arm_set = set(int(address) for address in arm)
    hand = np.asarray([address for address in range(model.nq) if address not in arm_set], dtype=int)
    joint_names = {int(model.jnt_qposadr[joint]): model.joint(joint).name
                   for joint in range(model.njnt)}
    hand_names = [joint_names[address] for address in hand]

    arm_velocity = np.rad2deg(np.diff(qpos[:, arm], axis=0) / dt[:, None])
    arm_acceleration = np.diff(arm_velocity, axis=0) / dt[1:, None]

    stride = workflow.HAND_STRIDE
    if (len(time_s) - 1) % stride:
        raise ValueError(f'计划帧数 {len(time_s)} 不符合 {stride} 帧的机械手指令周期。')
    hand_time = time_s[::stride]
    hand_velocity = np.rad2deg(
        np.diff(qpos[::stride][:, hand], axis=0) / np.diff(hand_time)[:, None])
    hand_acceleration = np.diff(hand_velocity, axis=0) / np.diff(hand_time)[1:, None]

    linear, angular = tcp_speeds(model, qpos, dt)
    hand_segments = {name: (start, end) for name, start, end in stage_segments(stage[::stride])}

    rows = []
    for name, start, end in stage_segments(stage):
        recorded = name == RECORDED_STAGE
        arm_rate = workflow.ARM_RATE if recorded else workflow.PREPARATION_ARM_RATE
        hand_rate = workflow.HAND_RATE if recorded else workflow.PREPARATION_HAND_RATE
        velocity = arm_velocity[start:max(start, end - 1)]
        acceleration = arm_acceleration[start:max(start, end - 2)]
        hand_start, hand_end = hand_segments.get(name, (0, 0))
        hand_velocity_stage = hand_velocity[hand_start:max(hand_start, hand_end - 1)]
        hand_acceleration_stage = hand_acceleration[hand_start:max(hand_start, hand_end - 2)]
        rows.append({
            'name': name,
            'duration': float(time_s[end - 1] - time_s[start]),
            'arm_velocity': max_abs(velocity, axis=0),
            'arm_acceleration': max_abs(acceleration, axis=0),
            'arm_velocity_limit': float(np.rad2deg(arm_rate[0])),
            'arm_acceleration_limit': float(np.rad2deg(arm_rate[1])),
            'hand_velocity': max_abs(hand_velocity_stage, axis=0),
            'hand_acceleration': max_abs(hand_acceleration_stage, axis=0),
            'hand_velocity_limit': float(np.rad2deg(hand_rate[0])),
            'hand_acceleration_limit': float(np.rad2deg(hand_rate[1])),
            'linear': max_abs(linear[start:max(start, end - 1)]) if linear is not None else 0.,
            'angular': max_abs(angular[start:max(start, end - 1)]) if angular is not None else 0.,
        })

    recorded_segments = [segment for segment in stage_segments(stage) if segment[0] == RECORDED_STAGE]
    recorded_arm_velocity = np.concatenate(
        [arm_velocity[start:max(start, end - 1)] for _, start, end in recorded_segments]) \
        if recorded_segments else np.empty((0, len(arm)))
    recorded_arm_acceleration = np.concatenate(
        [arm_acceleration[start:max(start, end - 2)] for _, start, end in recorded_segments]) \
        if recorded_segments else np.empty((0, len(arm)))

    return {
        'rows': rows,
        'arm_names': list(workflow.ARM_NAMES),
        'hand_names': hand_names,
        'recorded_arm_velocity': max_abs(recorded_arm_velocity, axis=0),
        'recorded_arm_acceleration': max_abs(recorded_arm_acceleration, axis=0),
        'tcp_linear': linear,
        'tcp_angular': angular,
    }


def report(stats, path, action, speed, preparation_speed):
    print()
    print(f'计划: {path}')
    print(f'总时长: {action["time_s"][-1]:.2f} s')
    print(f'仿真倍速: 准备段 {preparation_speed:g}×，录制段 {speed:g}×'
          '（只改变播放速度，实机仍按计划原始时间执行）')
    elapsed = 0.
    recorded_start = None
    for row in stats['rows']:
        if row['name'] == RECORDED_STAGE:
            recorded_start = elapsed
            break
        elapsed += row['duration']
    if recorded_start is None:
        preview_duration = action['time_s'][-1] / speed
    else:
        preview_duration = (recorded_start / preparation_speed
                            + (action['time_s'][-1] - recorded_start) / speed)
    print(f'仿真单轮时长: {preview_duration:.2f} s')
    print()

    widths = (20, 8, 14, 8, 9, 16, 8)
    header = ('阶段', '时长(s)', '最大速度(°/s)', '限值', '峰值关节',
              '最大加速度(°/s²)', '限值')
    print('  '.join(pad(text, width) for text, width in zip(header, widths)))
    over = []
    for row in stats['rows']:
        velocity_joint = peak_name(row['arm_velocity'], stats['arm_names'])
        values = (
            row['name'],
            f'{row["duration"]:.2f}',
            f'{row["arm_velocity"].max():.2f}',
            f'{row["arm_velocity_limit"]:.2f}',
            velocity_joint,
            f'{row["arm_acceleration"].max():.2f}',
            f'{row["arm_acceleration_limit"]:.2f}',
        )
        print('  '.join(pad(text, width, right=index > 0)
                       for index, (text, width) in enumerate(zip(values, widths))))
        if (row['arm_velocity'].max() > row['arm_velocity_limit'] + 1e-8
                or row['arm_acceleration'].max() > row['arm_acceleration_limit'] + 1e-8):
            over.append(row['name'])

    print()
    widths = (20, 14, 8, 20, 16, 8)
    header = ('阶段', '最大速度(°/s)', '限值', '峰值关节', '最大加速度(°/s²)', '限值')
    print('机械手（10 Hz 指令）')
    print('  '.join(pad(text, width) for text, width in zip(header, widths)))
    for row in stats['rows']:
        velocity_joint = peak_name(row['hand_velocity'], stats['hand_names'])
        values = (
            row['name'],
            f'{row["hand_velocity"].max():.2f}',
            f'{row["hand_velocity_limit"]:.2f}',
            velocity_joint,
            f'{row["hand_acceleration"].max():.2f}',
            f'{row["hand_acceleration_limit"]:.2f}',
        )
        print('  '.join(pad(text, width, right=index in (1, 2, 4, 5))
                       for index, (text, width) in enumerate(zip(values, widths))))
        if (row['hand_velocity'].max() > row['hand_velocity_limit'] + 1e-8
                or row['hand_acceleration'].max() > row['hand_acceleration_limit'] + 1e-8):
            over.append(row['name'])

    print()
    print('记录段逐关节峰值')
    widths = (10, 14, 8, 16, 8)
    header = ('关节', '最大速度(°/s)', '限值', '最大加速度(°/s²)', '限值')
    print('  '.join(pad(text, width) for text, width in zip(header, widths)))
    recorded_row = next((row for row in stats['rows'] if row['name'] == RECORDED_STAGE), None)
    velocity_limit = f'{recorded_row["arm_velocity_limit"]:.2f}' if recorded_row else '-'
    acceleration_limit = f'{recorded_row["arm_acceleration_limit"]:.2f}' if recorded_row else '-'
    for index, name in enumerate(stats['arm_names']):
        values = (
            name,
            f'{stats["recorded_arm_velocity"][index]:.2f}',
            velocity_limit,
            f'{stats["recorded_arm_acceleration"][index]:.2f}',
            acceleration_limit,
        )
        print('  '.join(pad(text, width, right=index > 0)
                       for index, (text, width) in enumerate(zip(values, widths))))

    if stats['tcp_linear'] is not None:
        recorded_rows = [row for row in stats['rows'] if row['name'] == RECORDED_STAGE]
        recorded_linear = max((row['linear'] for row in recorded_rows), default=0.)
        recorded_angular = max((row['angular'] for row in recorded_rows), default=0.)
        print()
        print(f'末端 Link6: 记录段最大线速度 {recorded_linear * 1000:.1f} mm/s，'
              f'最大角速度 {np.rad2deg(recorded_angular):.1f} °/s')

    recorded_rows = [row for row in stats['rows'] if row['name'] == RECORDED_STAGE]
    preparation_rows = [row for row in stats['rows'] if row['name'] != RECORDED_STAGE]
    recorded_velocity = max((row['arm_velocity'].max() for row in recorded_rows), default=0.)
    preparation_velocity = max((row['arm_velocity'].max() for row in preparation_rows), default=0.)
    recorded_linear = max((row['linear'] for row in recorded_rows), default=0.)
    print()
    print('仿真播放等效峰值（仅观看，不代表实机）：')
    print(f'  录制段: 关节 {recorded_velocity:.2f} × {speed:g} = '
          f'{recorded_velocity * speed:.2f} °/s；'
          f'末端线速度 {recorded_linear * 1000:.1f} × {speed:g} = '
          f'{recorded_linear * 1000 * speed:.1f} mm/s')
    print(f'  准备段: 关节 {preparation_velocity:.2f} × {preparation_speed:g} = '
          f'{preparation_velocity * preparation_speed:.2f} °/s')

    print()
    if over:
        print('结论: 以下阶段超限，请检查计划文件：' + '、'.join(dict.fromkeys(over)))
    else:
        print('结论: 计划原始关节速度/加速度均在限值内。')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', nargs='?', type=Path,
                        help='计划 .npz；默认取输出目录中最新文件')
    parser.add_argument('--speed', type=positive_float, default=1.,
                        help='录制段仿真播放倍速（默认 1）')
    parser.add_argument('--preparation-speed', type=positive_float, default=None,
                        help='接近与合拢段仿真播放倍速（默认与 --speed 相同）')
    parser.add_argument('--stats-only', action='store_true',
                        help='只打印速度报告，不打开 MuJoCo 窗口')
    args = parser.parse_args(argv)

    path = args.plan
    if path is None:
        try:
            path = latest_plan(workflow.DEFAULT_PLAN_DIR)
        except FileNotFoundError as error:
            parser.error(str(error))
    if not path.is_file():
        parser.error(f'计划文件不存在: {path}')
    preparation_speed = args.speed if args.preparation_speed is None else args.preparation_speed

    try:
        model, action, _ = workflow.load_plan(path)
        stage = action.get('stage')
        if stage is None:
            stage = np.full(len(action['time_s']), RECORDED_STAGE)
        stats = compute_stats(model, action, stage)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f'无法读取计划 {path}: {error}')

    report(stats, path, action, args.speed, preparation_speed)

    if not args.stats_only:
        workflow.preview_plan(argparse.Namespace(
            file=path, speed=args.speed, preparation_speed=args.preparation_speed))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('预览已中断。', file=sys.stderr)
        raise SystemExit(130)
