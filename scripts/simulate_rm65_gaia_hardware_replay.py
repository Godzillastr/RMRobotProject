"""纯仿真运行 rm65_gaia_hardware_replay.ipynb 的骨骼重定向与 MuJoCo 回放流程。

不连接 RM65 机械臂、GaiaHand 机械手或实时动捕设备：
- 示教数据：默认读取 workflow/data/20261209_195858_159602031（未预处理时自动调用 prepare_partial_hand 生成 recording.json）
- 操作对象 Rigid1 位姿：默认使用实测动捕坐标/四元数并通过圆柱标定 T_base_mocap 变换到 RM65 基座系
- 机械臂起点：默认使用实测 J1–J6 关节角，与硬件 Notebook 完全一致做 Joint approach + Hand close + Recorded trajectory

用法示例（请使用与 Notebook 一致的 mimic Python 环境运行）:
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/simulate_rm65_gaia_hardware_replay.py
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/simulate_rm65_gaia_hardware_replay.py --start 0 --end 10 --speed 2
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/simulate_rm65_gaia_hardware_replay.py --video sim_replay.mp4
"""

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / 'scripts'
for path in (str(ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from modules.algorithm.kinematics import RM65Kinematics
from modules.offline_grasp.partial_prepare import prepare_partial_hand
import preview_rm65_gaia_plan as plan_preview
import replay_rm65_gaia_hardware as workflow
import replay_rm65_gaia_live_target as live_target
from replay_recording import load_recording
from rm65_gaia_skeleton_solver import SolverSettings
from view_rm65_mocap_live import UNIT_TO_M, load_calibration


DEFAULT_SESSION = ROOT / 'workflow/data/20261209_195858_159602031'
DEFAULT_REFERENCE_PLAN = ROOT / 'workflow/output/rm65_gaia/hardware_replay/runs/rm65_gaia_20261202_skeleton_continuous.npz'
DEFAULT_OUTPUT_ROOT = ROOT / 'workflow/output/rm65_gaia/hardware_replay/sim'

# 来自法兰同轴圆柱四球实测标定 (flange_coaxial_cylinder_four_markers, unit=m)
DEFAULT_T_BASE_MOCAP = np.array([
    [0.15285986854183944, 0.01323129622099767, 0.9881592955539524, -0.10634429292397968],
    [0.9881395683980421, 0.012756879426099401, -0.15302762950996365, -0.4110400492135441],
    [-0.014630582883204535, 0.9998310831473584, -0.011124352425085623, -0.002534946354313843],
    [0.0, 0.0, 0.0, 1.0],
], dtype=float)

# 图片中读取的当前 Rigid1 动捕系位姿与 RM65 起始关节角
DEFAULT_RIGID1_MOCAP_POS_MM = (342.71, 15.62, 306.10)
DEFAULT_RIGID1_MOCAP_QUAT_XYZW = (-0.001631, -0.143451, 0.002714, 0.989653)
DEFAULT_ARM_START_DEG = (73.07, 46.41, 105.88, -93.84, -93.04, 68.53)

# 与 workflow/rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb 保持一致的五指 M3 指甲偏置 (mm)
DEFAULT_NAIL_OFFSETS_MM = {
    'thumb': [-10.35, -1.05, 5.97],
    'index': [-7.92, -1.15, 0.00],
    'middle': [-7.96, -0.76, 0.00],
    'ring': [-7.97, -0.64, 0.00],
    'little': [-7.99, -0.34, 0.00],
}


def resolve_calibration(calibration_path):
    """Load T_base_mocap from JSON if given, otherwise use the embedded cylinder calibration."""
    if calibration_path is not None:
        matrix, record = load_calibration(calibration_path)
        return matrix, dict(source=str(Path(calibration_path).resolve()),
                            method=record.get('method', 'unknown'))
    return DEFAULT_T_BASE_MOCAP.copy(), dict(source='embedded_flange_coaxial_cylinder_four_markers',
                                            method='flange_coaxial_cylinder_four_markers')


def build_rigid1_pose_mocap(pos_mm, quat_xyzw):
    """Build a 4x4 homogeneous pose in mocap world frame (translation in m)."""
    quat = np.asarray(quat_xyzw, dtype=float)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(quat).all() or norm < 1e-8:
        raise ValueError('Rigid1 四元数无效')
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = Rotation.from_quat(quat / norm).as_matrix()
    pose[:3, 3] = np.asarray(pos_mm, dtype=float) * UNIT_TO_M['mm']
    return pose


def resolve_target_in_base(calibration, args):
    """Compute Rigid1 target 4x4 pose in RM65 Base frame."""
    mocap_pose = build_rigid1_pose_mocap(args.rigid1_mocap_pos_mm, args.rigid1_mocap_quat)
    target = calibration @ mocap_pose
    if args.target_base_pos_mm is not None:
        target[:3, 3] = np.asarray(args.target_base_pos_mm, dtype=float) * UNIT_TO_M['mm']
    if args.target_base_rpy_deg is not None:
        target[:3, :3] = Rotation.from_euler('xyz', args.target_base_rpy_deg, degrees=True).as_matrix()
    return target


def resolve_arm_start_rad(args):
    """Load or convert RM65 starting joint angles (rad) and validate kinematic limits."""
    if args.start_pose is not None:
        record = json.loads(Path(args.start_pose).read_text(encoding='utf-8'))
        arm_rad = np.asarray(record['joint_rad'], dtype=float)
    else:
        arm_rad = np.deg2rad(np.asarray(args.arm_start_deg, dtype=float))
    RM65Kinematics('RM65-B').forward(arm_rad)
    return arm_rad


def ensure_prepared_recording(source_path, prepared_dir, *, start=None, end=None,
                              rigid_name='Rigid1', hand_name='RightHandSys0',
                              fps=100.0, force_prepare=False):
    """Return a validated RecordingInputs from a recording.json or raw session directory."""
    source_path = Path(source_path).expanduser().resolve()
    if source_path.is_file():
        return load_recording(source_path, start=start, end=end)
    if not source_path.is_dir() or not (source_path / 'mocap_raw.jsonl').is_file():
        raise FileNotFoundError(f'示教路径既不是 recording.json，也不是包含 mocap_raw.jsonl 的目录：{source_path}')

    prepared_dir = Path(prepared_dir).expanduser().resolve()
    manifest_file = prepared_dir / 'recording.json'
    if manifest_file.is_file() and not force_prepare:
        print(f'复用已预处理录制：{manifest_file}', flush=True)
        return load_recording(manifest_file, start=start, end=end)

    if prepared_dir.exists():
        stamp = datetime.now().strftime('%Y%m%dT%H%M%S_%f')
        prepared_dir = prepared_dir.parent / f'{prepared_dir.name}_{stamp}'
    print(f'正在将原始动捕会话预处理为 AKO/手腕录制目录：{prepared_dir}', flush=True)
    manifest_file = prepare_partial_hand(
        source_path, prepared_dir, start=0.0, end=None, unit='mm',
        hand_name=hand_name, rigid_name=rigid_name, fps=fps)
    return load_recording(manifest_file, start=start, end=end)


def load_solver_settings(reference_plan, trajectory_mode):
    """Load skeleton solver settings matching rm65_gaia_hardware_replay.ipynb."""
    if reference_plan is not None and Path(reference_plan).is_file():
        settings, source = workflow.load_reference_solver_settings(reference_plan)
    else:
        settings = asdict(SolverSettings())
        source = None
    settings = asdict(SolverSettings(**dict(settings, trajectory_mode=trajectory_mode)))
    return settings, source


def build_offline_plan(recording, target, calibration, calib_meta, arm_start_rad, args):
    """Run skeleton retargeting, fit checks, and hardware-rate retiming in simulation only."""
    model = workflow.load_model()
    manifest = recording.hand_manifest
    control_names = tuple(manifest['control_names'])
    joint_names = list(manifest['joint_names'])
    hand_limits = np.asarray(manifest['joint_limits_rad'], dtype=float)[
        [joint_names.index(name) for name in control_names]]

    default_hand = model.qpos0[workflow.addresses(model, control_names)]
    hand_start = workflow.normalize_hand_start(model, control_names, default_hand, hand_limits)
    q0 = workflow.start_qpos(model, control_names, arm_start_rad, hand_start)

    nail_dict = dict(DEFAULT_NAIL_OFFSETS_MM)
    if args.zero_nail_offsets:
        nail_dict = {finger: [0.0, 0.0, 0.0] for finger in workflow.replay.FINGERS}
    nail_offsets = np.array([nail_dict[finger] for finger in workflow.replay.FINGERS], dtype=float)

    solver_settings, skeleton_reference = load_solver_settings(args.reference_plan, args.trajectory_mode)
    allow_partial = recording.allow_partial_hand

    print(f'RM65 起点关节角 (°)：{np.round(np.rad2deg(arm_start_rad), 2).tolist()}', flush=True)
    workflow.print_base_pose(f'目标对象 {recording.rigid_name}', target)
    print(f'录制区间：{recording.start:.3f}–{recording.end:.3f} s（allow_partial_hand={allow_partial}）', flush=True)

    action = workflow.replay.build(
        model, recording.wrist, recording.hand_dir, recording.source,
        ako_thumb_anchor=True, start=recording.start, end=recording.end,
        live_object_pose=target, initial_qpos=q0,
        rigid_id=recording.rigid_id, marker_ids=recording.marker_ids, unit=recording.unit,
        first_frame_warmup=8, nail_offsets_mm=nail_offsets, retarget_method='skeleton',
        arm_rate=workflow.ARM_RATE, hand_rate=workflow.HAND_RATE,
        skeleton_settings=solver_settings, preserve_object_motion=False,
        allow_partial_hand=allow_partial)

    errors = action['tip_error_mm'][action['hand_valid']]
    tip_peak = np.nanmax(errors, axis=0)
    wrist_errors = np.asarray(action['error_mm_deg'])[action['hand_valid'], 1]
    wrist_peak = float(np.max(wrist_errors))
    print('逐指最大位置误差 (mm)，拇指到小指', np.round(tip_peak, 2).tolist(), flush=True)
    print(f'原始采样手腕朝向最大误差 {wrist_peak:.2f}°，限值 {live_target.MAX_WRIST_ERROR_DEG:g}°。', flush=True)

    if not args.allow_fit_overflow:
        if tip_peak[0] > live_target.MAX_THUMB_ERROR_MM:
            raise ValueError(f'拇指最大位置误差 {tip_peak[0]:.1f} mm 超过 {live_target.MAX_THUMB_ERROR_MM:g} mm；'
                             '可加 --allow-fit-overflow 跳过硬阈值继续仿真预览')
        if not np.isfinite(wrist_errors).all() or wrist_peak > live_target.MAX_WRIST_ERROR_DEG:
            raise ValueError(f'手腕朝向最大偏差 {wrist_peak:.1f}° 超过 {live_target.MAX_WRIST_ERROR_DEG:g}°；'
                             '可加 --allow-fit-overflow 跳过硬阈值继续仿真预览')

    config = dict(
        simulation_only=True,
        retarget_method='skeleton',
        recorded_smooth_window=0,
        preparation_slowdown=args.preparation_slowdown,
        recorded_slowdown=args.slowdown,
        max_recorded_slowdown=(None if args.allow_fit_overflow or args.max_recorded_slowdown <= 0
                               else args.max_recorded_slowdown),
        max_total_slowdown=None,
        nail_offsets_distal3_mm=nail_dict,
        skeleton_solver_settings=solver_settings,
        skeleton_reference=skeleton_reference,
        recording=recording.provenance(),
        rigid_name=recording.rigid_name,
        unit=recording.unit,
        calibration_meta=calib_meta,
        arm_start_deg=np.round(np.rad2deg(arm_start_rad), 3).tolist(),
        model_sha256=workflow.file_digest(workflow.replay.MODEL),
        tactile_mode=('sim-relaxed' if args.allow_fit_overflow else 'none'),
    )
    planned, durations = workflow.retime_action(
        model, action, config, manifest, hand_limits, target=target, calibration=calibration)
    return model, planned, durations


def preview_plan(model, planned, output_path, args):
    """Print hardware-equivalent trajectory stats and launch MuJoCo playback or video export."""
    prep_speed = args.speed if args.preparation_speed is None else args.preparation_speed
    stats = plan_preview.compute_stats(model, planned, planned['stage'])
    plan_preview.report(stats, output_path, planned, args.speed, prep_speed)

    if args.plan_only or args.stats_only:
        return

    time_s = planned['time_s']
    preview_time = time_s / args.speed
    if prep_speed != args.speed:
        first_recorded = int(np.flatnonzero(planned['stage'] == workflow.RECORDED_STAGE)[0])
        recorded_start = time_s[first_recorded]
        preview_time[:first_recorded] = time_s[:first_recorded] / prep_speed
        preview_time[first_recorded:] = (
            recorded_start / prep_speed + (time_s[first_recorded:] - recorded_start) / args.speed)
    preview = dict(planned, time_s=preview_time)
    print(f'MuJoCo 仿真预览：准备段 {prep_speed:g}×，录制段 {args.speed:g}×，总播放 {preview_time[-1]:.1f} s。', flush=True)
    workflow.replay.play(model, preview, video=args.video)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, default=DEFAULT_SESSION,
                        help='原始录制目录（含 mocap_raw.jsonl）或已准备的 recording.json')
    parser.add_argument('--prepared-dir', type=Path,
                        help='原始会话预处理输出缓存目录（默认写到 workflow/output/rm65_gaia/hardware_replay/sim/）')
    parser.add_argument('--force-prepare', action='store_true', help='忽略缓存重新预处理原始录制')
    parser.add_argument('--start', type=float, help='截取起点（原始录制时间秒）')
    parser.add_argument('--end', type=float, help='截取终点（原始录制时间秒）')
    parser.add_argument('--calibration', type=Path, help='圆柱/基座外参标定 JSON（缺省时使用内置标定矩阵）')
    parser.add_argument('--rigid-name', default='Rigid1', help='示教中的目标刚体名称，默认 Rigid1')
    parser.add_argument('--hand-name', default='RightHandSys0', help='示教中的手部骨骼名称')
    parser.add_argument('--rigid1-mocap-pos-mm', type=float, nargs=3, default=DEFAULT_RIGID1_MOCAP_POS_MM,
                        metavar=('X', 'Y', 'Z'), help='目标 Rigid1 在动捕系位置 (mm)')
    parser.add_argument('--rigid1-mocap-quat', type=float, nargs=4, default=DEFAULT_RIGID1_MOCAP_QUAT_XYZW,
                        metavar=('QX', 'QY', 'QZ', 'QW'), help='目标 Rigid1 在动捕系四元数')
    parser.add_argument('--target-base-pos-mm', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help='可选：直接指定 Rigid1 在机械臂基座系下的位置 (mm)')
    parser.add_argument('--target-base-rpy-deg', type=float, nargs=3, metavar=('R', 'P', 'Y'),
                        help='可选：直接指定 Rigid1 在机械臂基座系下的外旋 XYZ 欧拉角 (°)')
    parser.add_argument('--start-pose', type=Path, help='可选：RM65 起点 JSON 文件（joint_rad）')
    parser.add_argument('--arm-start-deg', type=float, nargs=6, default=DEFAULT_ARM_START_DEG,
                        metavar=('J1', 'J2', 'J3', 'J4', 'J5', 'J6'), help='RM65 起始六轴关节角 (°)')
    parser.add_argument('--reference-plan', type=Path, default=DEFAULT_REFERENCE_PLAN,
                        help='骨骼求解参数参考计划 .npz')
    parser.add_argument('--trajectory-mode', choices=('sequential', 'global'), default='sequential')
    parser.add_argument('--preparation-slowdown', type=float, default=3.0)
    parser.add_argument('--slowdown', type=float, default=1.0)
    parser.add_argument('--max-recorded-slowdown', type=float, default=4.0,
                        help='录制段最大减速倍率上限；设为 <=0 关闭上限检查')
    parser.add_argument('--zero-nail-offsets', action='store_true', help='关闭五指 M3 指甲偏置补偿')
    parser.add_argument('--allow-fit-overflow', action='store_true',
                        help='允许超出逐指 25 mm / 捏合 15 mm / 50° / 4× 验收阈值时仍导出并预览仿真')
    parser.add_argument('--output', type=Path, help='保存规划结果 .npz 的路径')
    parser.add_argument('--plan-only', action='store_true', help='仅规划并保存 .npz，不启动 MuJoCo 窗口')
    parser.add_argument('--stats-only', action='store_true', help='仅规划并打印速度/加速度统计，不启动 MuJoCo 窗口')
    parser.add_argument('--speed', type=plan_preview.positive_float, default=1.0, help='录制段回放倍速')
    parser.add_argument('--preparation-speed', type=plan_preview.positive_float, help='准备段回放倍速')
    parser.add_argument('--video', type=Path, help='将仿真渲染保存为 MP4（不弹出交互窗口）')
    args = parser.parse_args(argv)
    if args.recording.resolve() == DEFAULT_SESSION.resolve():
        if args.start is None:
            args.start = 3.01
        if args.end is None:
            args.end = 40.0
    return args


def main(argv=None):
    args = parse_args(argv)
    calibration, calib_meta = resolve_calibration(args.calibration)
    target = resolve_target_in_base(calibration, args)
    arm_start_rad = resolve_arm_start_rad(args)

    rec_path = Path(args.recording).expanduser().resolve()
    prepared_dir = args.prepared_dir or (DEFAULT_OUTPUT_ROOT / f'prepared_{rec_path.name}')
    recording = ensure_prepared_recording(
        rec_path, prepared_dir, start=args.start, end=args.end,
        rigid_name=args.rigid_name, hand_name=args.hand_name, force_prepare=args.force_prepare)

    model, planned, durations = build_offline_plan(
        recording, target, calibration, calib_meta, arm_start_rad, args)

    stamp = datetime.now().strftime('%Y%m%dT%H%M%S_%f')
    output_path = (args.output.expanduser().resolve() if args.output
                   else DEFAULT_OUTPUT_ROOT / f'sim_plan_{stamp}.npz')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as stream:
        np.savez_compressed(stream, **planned)
    print(f'纯仿真计划已保存：{output_path}（接近 {durations["approach_s"]:.1f} s，录制段 {durations["recorded_s"]:.1f} s，'
          f'总长 {planned["time_s"][-1]:.1f} s）', flush=True)

    preview_plan(model, planned, output_path, args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
