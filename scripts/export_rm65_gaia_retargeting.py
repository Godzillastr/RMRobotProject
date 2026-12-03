"""导出 RM65 + GaiaHand 重定向（IK）原始结果，供脱离本仓库的轨迹优化使用。

从已保存的 plan 及其录制配置重新求解一次重定向，把原始关节轨迹、指尖目标和
限值写入一个 .npz，并打印加速度热点与常见前置滤波方案的对比。

用法:
    python scripts/export_rm65_gaia_retargeting.py [计划.npz] [--output 路径.npz] [--no-analysis]
"""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import replay_rm65_gaia_hardware as workflow
from replay_recording import load_recording


RECORDED_STAGE = workflow.RECORDED_STAGE


def latest_plan(directory):
    plans = sorted(Path(directory).glob('*.npz'), key=lambda path: path.stat().st_mtime,
                   reverse=True)
    for path in plans:
        if path.name.startswith('retargeting_'):
            continue
        try:
            with np.load(path, allow_pickle=False) as data:
                if 'stage' in data.files:
                    return path
        except (OSError, ValueError):
            continue
    raise FileNotFoundError(f'{directory} 中没有 .npz 计划文件。')


def retarget(plan_path):
    with np.load(plan_path, allow_pickle=False) as data:
        plan = dict(data)
    config = json.loads(plan['config'].item())
    recording = config['recording']
    args = argparse.Namespace(recording=Path(recording['path']),
                              start=recording['start_s'], end=recording['end_s'],
                              retarget_method=config.get('retarget_method', 'legacy'),
                              arm_rate=tuple(config.get('arm_rate_rad_s_rad_s2', workflow.ARM_RATE)),
                              hand_rate=tuple(config.get('hand_rate_rad_s_rad_s2', workflow.HAND_RATE)))
    args.skeleton_solver_settings = config.get('skeleton_solver_settings')
    workflow.resolve_recording(args)
    offsets = config.get('nail_offsets_distal3_mm')
    args.nail_offsets_mm = (np.asarray([offsets[name] for name in workflow.replay.FINGERS])
                            if offsets is not None else None)
    model = workflow.load_model()
    action = workflow.build_action(model, plan['target'], plan['qpos'][0], args,
                                   first_frame_warmup=8)
    return model, action, config, plan, Path(recording['path'])


def arm_hand_columns(model):
    arm = workflow.addresses(model, workflow.ARM_NAMES)
    arm_set = set(int(address) for address in arm)
    hand = np.asarray([address for address in range(model.nq) if address not in arm_set], dtype=int)
    return arm, hand


def joint_peak_table(time_s, qpos, columns, names, stride=1):
    sample_time = time_s[::stride]
    dt = np.diff(sample_time)
    velocity = np.rad2deg(np.diff(qpos[::stride][:, columns], axis=0) / dt[:, None])
    acceleration = np.diff(velocity, axis=0) / dt[1:, None]
    rows = []
    for index, name in enumerate(names):
        frame = int(np.argmax(np.abs(acceleration[:, index])))
        rows.append({
            'joint': name,
            'peak_velocity_deg_s': float(np.abs(velocity[:, index]).max()),
            'peak_acceleration_deg_s2': float(abs(acceleration[frame, index])),
            'acceleration_frame': frame,
            'acceleration_time_s': float(sample_time[frame + 2]),
        })
    return rows, acceleration


def hot_frames(acceleration, names, time_s, stride=1, count=10):
    magnitude = np.abs(acceleration).max(axis=1)
    order = np.argsort(magnitude)[::-1][:count]
    return [{
        'time_s': float(time_s[::stride][int(frame) + 2]),
        'frame': int(frame),
        'magnitude_deg_s2': float(magnitude[frame]),
        'joint': names[int(np.argmax(np.abs(acceleration[frame])))],
    } for frame in order]


def tip_errors(model, qpos, tip_target, manifest):
    distal = [model.body(f'right_{finger}_link_4').id for finger in workflow.replay.FINGERS]
    offsets = np.array([manifest['tip_offsets_m'][finger] for finger in workflow.replay.FINGERS])
    data = mujoco.MjData(model)
    tips = np.empty_like(tip_target)
    for index, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        tips[index] = data.xpos[distal] + np.einsum(
            'fij,fj->fi', data.xmat[distal].reshape(-1, 3, 3), offsets)
    return (np.linalg.norm(tips - tip_target, axis=2) * 1000).max(axis=0)


def lowpass(qpos, cutoff, fs, order=4):
    b, a = butter(order, cutoff / (fs / 2), btype='low')
    filtered = filtfilt(b, a, qpos, axis=0)
    filtered[0], filtered[-1] = qpos[0], qpos[-1]
    return filtered


def analyse(model, action, config, split, plan, hands_manifest):
    time_s = action['time_s'][split:] - action['time_s'][split]
    qpos = action['qpos'][split:]
    arm, _ = arm_hand_columns(model)
    tip_target = action['tip_target_pos'][split:]
    fs = 1 / np.median(np.diff(time_s))

    variants = [('raw 原始', qpos),
                ('savgol 9（当前）', workflow.smooth_recorded_positions(qpos, 9)),
                ('savgol 15', workflow.smooth_recorded_positions(qpos, 15))]
    for cutoff in (20, 10, 5):
        variants.append((f'butter {cutoff} Hz', lowpass(qpos, cutoff, fs)))
    for cutoff in (10, 5):
        variants.append((f'butter {cutoff} Hz + savgol 9',
                         workflow.smooth_recorded_positions(lowpass(qpos, cutoff, fs), 9)))

    print(f'{"方案":24s} {"峰值加速度":>12s} {"峰值速度":>10s} {"重定时":>9s} '
          f'{"放慢":>6s} {"拇指误差":>9s}  五指峰值 (mm)')
    rows = []
    for name, variant in variants:
        dt = np.diff(time_s)
        velocity = np.rad2deg(np.diff(variant[:, arm], axis=0) / dt[:, None])
        acceleration = np.diff(velocity, axis=0) / dt[1:, None]
        retimed, _, _ = workflow.retime_recorded(time_s, variant, arm, 1.)
        errors = tip_errors(model, variant, tip_target, hands_manifest)
        rows.append({'variant': name,
                     'peak_acceleration_deg_s2': float(np.abs(acceleration).max()),
                     'peak_velocity_deg_s': float(np.abs(velocity).max()),
                     'retimed_duration_s': float(retimed[-1]),
                     'slowdown': float((retimed[-1] - .8) / time_s[-1]),
                     'thumb_error_mm': float(errors[0]),
                     'tip_error_mm': errors.round(2).tolist()})
        print(f'{name:24s} {rows[-1]["peak_acceleration_deg_s2"]:12.0f} '
              f'{rows[-1]["peak_velocity_deg_s"]:10.1f} {rows[-1]["retimed_duration_s"]:9.2f} '
              f'{rows[-1]["slowdown"]:6.2f} {rows[-1]["thumb_error_mm"]:9.2f}  {errors.round(1)}')
    return fs, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', nargs='?', type=Path, help='计划 .npz；默认取最新文件')
    parser.add_argument('--output', type=Path, help='导出的 .npz；默认按计划名生成')
    parser.add_argument('--no-analysis', action='store_true', help='跳过滤波方案对比')
    args = parser.parse_args(argv)

    plan_path = args.plan or latest_plan(workflow.DEFAULT_PLAN_DIR)
    if not plan_path.is_file():
        parser.error(f'计划文件不存在: {plan_path}')

    model, action, config, plan, recording_path = retarget(plan_path)
    split = int(np.flatnonzero(action['stage'] == RECORDED_STAGE)[0])
    arm, hand = arm_hand_columns(model)
    arm_names = list(workflow.ARM_NAMES)
    hand_names = [model.joint(model.jnt_qposadr.tolist().index(int(address))).name
                  for address in hand]
    manifest = json.loads((load_recording(
        str(recording_path), config['recording']['start_s'],
        config['recording']['end_s']).hand_dir / 'manifest.json').read_text())

    recorded_time = action['time_s'][split:] - action['time_s'][split]
    recorded_qpos = action['qpos'][split:]
    fs = float(1 / np.median(np.diff(recorded_time)))

    arm_rows, arm_acceleration = joint_peak_table(recorded_time, recorded_qpos, arm, arm_names)
    hand_rows, _ = joint_peak_table(recorded_time, recorded_qpos, hand, hand_names)

    problem = {
        'task': 'minimize peak joint acceleration of a retargeted RM65+GaiaHand trajectory '
                'while keeping fingertip targets and joint limits',
        'dt_arm_s': workflow.ARM_PERIOD,
        'hand_command_stride': workflow.HAND_STRIDE,
        'sample_rate_hz': fs,
        'arm_velocity_limit_rad_s': workflow.ARM_RATE[0],
        'arm_acceleration_limit_rad_s2': workflow.ARM_RATE[1],
        'hand_velocity_limit_rad_s': workflow.HAND_RATE[0],
        'hand_acceleration_limit_rad_s2': workflow.HAND_RATE[1],
        'tip_error_limit_mm_thumb': workflow.MAX_THUMB_ERROR_MM,
        'arm_joint_indices': arm.tolist(),
        'hand_joint_indices': hand.tolist(),
    }

    output = args.output or plan_path.with_name(f'retargeting_{plan_path.stem}.npz')
    with output.open('wb') as file:
        np.savez_compressed(
            file,
            time_s=recorded_time, qpos=recorded_qpos, stage=action['stage'][split:],
            joint_names=np.asarray([model.joint(i).name for i in range(model.njnt)]),
            arm_index=arm, hand_index=hand,
            joint_limits=model.jnt_range,
            tip_target_pos=action['tip_target_pos'][split:],
            tip_pos=action['tip_pos'][split:],
            tip_error_mm=action['tip_error_mm'][split:],
            thumb_target_pos=action['thumb_target_pos'][split:],
            thumb_pos=action['thumb_pos'][split:],
            reference_hand_pos=action['reference_hand_pos'][split:],
            target=plan['target'], calibration=plan['calibration'],
            config=np.asarray(json.dumps(config)),
            problem=np.asarray(json.dumps(problem, ensure_ascii=False)),
            source_plan=np.asarray(str(plan_path.resolve())))

    print(f'导出 {output}')
    print(f'帧数 {len(recorded_time)}，采样率 {fs:.2f} Hz，时长 {recorded_time[-1]:.3f} s')
    print(f'机械臂限值 {np.rad2deg(workflow.ARM_RATE[0]):.2f} °/s，'
          f'{np.rad2deg(workflow.ARM_RATE[1]):.2f} °/s²；'
          f'机械手 {np.rad2deg(workflow.HAND_RATE[0]):.2f} °/s，'
          f'{np.rad2deg(workflow.HAND_RATE[1]):.2f} °/s²')
    print()
    print(f'{"关节":10s} {"峰值速度(°/s)":>14s} {"峰值加速度(°/s²)":>18s} {"帧":>6s} {"时刻(s)":>9s}')
    for row in arm_rows:
        print(f'{row["joint"]:10s} {row["peak_velocity_deg_s"]:14.1f} '
              f'{row["peak_acceleration_deg_s2"]:18.0f} {row["acceleration_frame"]:6d} '
              f'{row["acceleration_time_s"]:9.3f}')
    print()
    print('机械臂加速度最高的 10 个时刻')
    for row in hot_frames(arm_acceleration, arm_names, recorded_time):
        print(f'  帧 {row["frame"]:4d}  时刻 {row["time_s"]:6.3f} s  '
              f'{row["magnitude_deg_s2"]:10.0f} °/s²  {row["joint"]}')
    print()
    print('机械手峰值加速度最高的 3 轴（原始采样率）')
    for row in sorted(hand_rows, key=lambda item: item['peak_acceleration_deg_s2'],
                      reverse=True)[:3]:
        print(f'  {row["joint"]:24s} {row["peak_acceleration_deg_s2"]:10.0f} °/s² '
              f'（速度 {row["peak_velocity_deg_s"]:.1f} °/s）')

    # 实机每 0.1 s 才下发一次手指目标，按该节奏计算才有意义。
    hand_step = max(1, int(round(fs / 10)))
    command_rows, _ = joint_peak_table(recorded_time, recorded_qpos, hand, hand_names, hand_step)
    print(f'机械手按 {fs / hand_step:.1f} Hz 指令节奏统计的峰值加速度')
    for row in sorted(command_rows, key=lambda item: item['peak_acceleration_deg_s2'],
                      reverse=True)[:3]:
        print(f'  {row["joint"]:24s} {row["peak_acceleration_deg_s2"]:10.0f} °/s²')

    if not args.no_analysis:
        print()
        print('前置滤波对比（同一条重定向结果）')
        analyse(model, action, config, split, plan, manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
