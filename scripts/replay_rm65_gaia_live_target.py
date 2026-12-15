"""只读动捕，在 MuJoCo 中针对实时 Rigid1 执行录制的 AKO 捏合动作。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import replay_rm65_gaia_demo as replay
from replay_recording import resolve_recording
from view_rm65_mocap_live import (CAPTURE_PYTHON, UNIT_TO_M, DeviceReader, draw_markers,
                                  fresh_payload, latest_calibration, load_calibration, marker_positions)


def target_in_base(frame, calibration, scale, name, identity):
    bodies = frame['rigid_bodies']
    matches = [b for b in bodies if (b['name'] == name if identity is None else b['id'] == identity)]
    if len(matches) != 1 or not matches[0]['is_tracked']:
        inventory = ', '.join(f'{b["name"]}:{b["id"]}' for b in bodies if b['is_tracked']) or '无'
        raise ValueError(f'未找到唯一且已跟踪的目标 {name if identity is None else identity}。当前刚体 {inventory}')
    body = matches[0]
    position = np.array([body[k] for k in 'xyz']) * scale
    quat = np.array([body[k] for k in ('qx', 'qy', 'qz', 'qw')])
    if not np.isfinite(position).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
        raise ValueError('目标刚体位姿无效')
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quat).as_matrix()
    pose[:3, 3] = position
    return calibration @ pose


def target_still_current(reference, current):
    if current is None or np.linalg.norm(current[:3, 3]-reference[:3, 3]) > .010:
        return False
    angle = Rotation.from_matrix(reference[:3, :3].T @ current[:3, :3]).magnitude()
    return angle <= np.deg2rad(5.)


def initial_pose(model):
    joints = replay.joint_info(model, [f'joint{i}' for i in range(1, 7)])
    qpos = model.qpos0.copy()
    qpos[model.jnt_qposadr[joints]] = replay.SEED
    return qpos


# 离线规划与实时重定向共用的几何拟合验收硬阈值（由 modules/offline_grasp/planning.py:validate_raw_fit 引用）：
MAX_THUMB_ERROR_MM = 20.   # 自由空间（未接触段）拇指末端最大允许位置误差 (mm)
MAX_WRIST_ERROR_DEG = 50.  # 全段手腕 3D 朝向相对示教目标的最大允许角度偏差 (deg)


def build_action(model, target, qpos, args, *, first_frame_warmup=0):
    recording = getattr(args, 'recording_inputs', None)
    paths = (replay.WRIST, replay.HAND, replay.MOCAP)
    options = dict(nail_offsets_mm=getattr(args, 'nail_offsets_mm', None),
                   retarget_method=getattr(args, 'retarget_method', 'skeleton'),
                   arm_rate=getattr(args, 'arm_rate', (.6, 8.)),
                   hand_rate=getattr(args, 'hand_rate', (1., 12.)),
                   skeleton_settings=getattr(args, 'skeleton_solver_settings', None))
    if recording is not None:
        paths = (recording.wrist, recording.hand_dir, recording.source)
        options.update(rigid_id=recording.rigid_id, marker_ids=recording.marker_ids, unit=recording.unit,
                       allow_partial_hand=recording.allow_partial_hand)
    action = replay.build(model, *paths, ako_thumb_anchor=True, start=args.start, end=args.end,
                          live_object_pose=target, initial_qpos=qpos,
                          first_frame_warmup=first_frame_warmup, **options)
    errors = action['tip_error_mm'][action['hand_valid']]
    peak = np.max(errors, axis=0)
    print('逐指最大位置误差 (mm)，拇指到小指', np.round(peak, 2).tolist(), flush=True)
    if peak[0] > MAX_THUMB_ERROR_MM:
        raise ValueError(f'当前目标下拇指最大位置误差 {peak[0]:.1f} mm，超过 {MAX_THUMB_ERROR_MM:g} mm')
    if options['retarget_method'] == 'skeleton':
        wrist_errors = np.asarray(action['error_mm_deg'])[action['hand_valid'], 1]
        wrist_peak = float(np.max(wrist_errors))
        print(f'原始采样手腕朝向最大误差 {wrist_peak:.2f}°，限值 {MAX_WRIST_ERROR_DEG:g}°。', flush=True)
        if not np.isfinite(wrist_errors).all() or wrist_peak > MAX_WRIST_ERROR_DEG:
            raise ValueError(f'当前目标下手腕朝向最大偏差 {wrist_peak:.1f}°，超过 '
                             f'{MAX_WRIST_ERROR_DEG:g}°；拒绝仅靠指尖位置拟合、朝向错误的计划。')
    return action


def get_scene(reader, calibration, scale, args):
    frame = fresh_payload(reader.latest, time.monotonic())
    if frame is None:
        return None, [], reader.status(time.monotonic())
    markers = marker_positions(frame['markers'], calibration, scale, set())
    try:
        return target_in_base(frame, calibration, scale, args.rigid, args.rigid_id), markers, 'LIVE'
    except ValueError as error:
        return None, markers, str(error)


def preview(model, reader, calibration, scale, args):
    import mujoco.viewer

    play_requested = Event()
    data = mujoco.MjData(model)
    data.qpos[:] = initial_pose(model)
    mujoco.mj_forward(model, data)

    def on_key(key):
        if key == 32:
            play_requested.set()

    with ThreadPoolExecutor(max_workers=1) as pool, mujoco.viewer.launch_passive(
            model, data, key_callback=on_key) as window:
        with window.lock():
            window.cam.lookat[:] = [-.23, 0., .26]
            window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.35, 125, -18
            window.opt.geomgroup[0] = 0
            model.vis.headlight.ambient[:] = [.48]*3
            model.vis.headlight.diffuse[:] = [.72]*3
        pending = action = target_at_start = started = None
        state = 'Space: plan and play'
        missed = False
        while window.is_running():
            current, markers, tracking = get_scene(reader, calibration, scale, args)
            now = time.monotonic()
            if current is not None:
                tracking = f'LIVE  XYZ {np.round(current[:3, 3]*1000).astype(int).tolist()} mm'
            elif markers:
                tracking = 'Target unavailable (see terminal)'
            if play_requested.is_set():
                play_requested.clear()
                if pending is None:
                    if current is None:
                        state = 'Waiting for tracked target'
                        _, _, reason = get_scene(reader, calibration, scale, args)
                        print(reason, flush=True)
                    else:
                        action = started = None
                        target_at_start = current
                        missed = False
                        with window.lock():
                            qpos = data.qpos.copy()
                        pending = pool.submit(build_action, model, current, qpos, args)
                        state = 'Planning AKO...'
            if pending is not None:
                missed |= not target_still_current(target_at_start, current)
                if pending.done():
                    try:
                        result = pending.result()
                    except (ValueError, OSError) as error:
                        print(f'轨迹求解失败：{error}', flush=True)
                        state = 'Planning failed; see terminal'
                    else:
                        if missed:
                            state = 'Target moved/lost; press Space to replan'
                        else:
                            action, started = result, now
                    pending = None
            index = None
            if started is not None and not target_still_current(target_at_start, current):
                action = started = None
                state = 'Target moved/lost; press Space to replan'
            if started is not None:
                t = action['time_s']
                index = min(np.searchsorted(t, now-started, side='right')-1, len(t)-1)
                state = str(action['stage'][index])
            with window.lock():
                if index is not None:
                    data.qpos[:] = action['qpos'][index]
                    mujoco.mj_forward(model, data)
                scene = window.user_scn
                max_markers = max(scene.maxgeom-14, 0)
                draw_markers(mujoco, scene, markers[:max_markers])
                if current is not None and scene.maxgeom-scene.ngeom >= 3:
                    replay.object_axes(scene, current[:3, 3], current[:3, :3])
                if index is not None and action['hand_valid'][index]:
                    for points, rgba in ((action['tip_target_pos'][index], [.25, 1., .25, 1.]),
                                         (action['tip_pos'][index], [1., .2, .65, 1.])):
                        for point in points:
                            if scene.ngeom >= scene.maxgeom:
                                break
                            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                               np.full(3, .0045), point, np.eye(3).ravel(),
                                               np.asarray(rgba, dtype=np.float32))
                            scene.ngeom += 1
            if index is not None and index == len(action['time_s'])-1:
                started = None
                state = 'Complete; Space to replay from current pose'
            window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, None,
                              'SIMULATION ONLY\nRigid target\nPlayback', f'Calibrated base\n{tracking}\n{state}'))
            window.sync()
            time.sleep(.025)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, help='离线准备的录制清单 recording.json')
    parser.add_argument('--retarget-method', choices=('skeleton', 'legacy'), default='skeleton',
                        help='骨骼与时间联合求解（默认），或旧版逐帧向量求解')
    parser.add_argument('--start', type=float, help='原始录制起点（秒）')
    parser.add_argument('--end', type=float, help='原始录制终点（秒）')
    parser.add_argument('--calibration', type=Path, help='实测标定 JSON，默认加载最新结果')
    parser.add_argument('--rigid', help='实时目标刚体名称，默认使用录制清单或 Rigid1')
    parser.add_argument('--rigid-id', type=int, help='按刚体 ID 选择目标')
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--mocap-port', type=int, default=6868)
    parser.add_argument('--unit', choices=UNIT_TO_M, help='SDK 实时坐标单位，默认使用标定记录')
    parser.add_argument('--capture-python', type=Path, default=CAPTURE_PYTHON)
    parser.add_argument('--plan-only', action='store_true', help='只读当前刚体位姿并计算一次，终端输出误差')
    args = parser.parse_args(argv)
    try:
        resolve_recording(args)
        if (not args.mocap_host.strip() or not 1 <= args.mocap_port <= 65535
                or not np.isfinite([args.start, args.end]).all() or not 0 <= args.start < args.end):
            raise ValueError('请检查动捕主机、端口和录制时间范围')
        if args.rigid is None:
            args.rigid = args.recording_inputs.rigid_name if args.recording_inputs is not None else 'Rigid1'
        path = args.calibration or latest_calibration()
        calibration, record = load_calibration(path)
        unit = args.unit or record.get('samples', {}).get('P001', {}).get('input_unit', 'mm')
        if unit not in UNIT_TO_M:
            raise ValueError('标定文件的动捕单位无效，请使用 --unit 指定')
        scale = UNIT_TO_M[unit]
        print(f'标定文件 {path.resolve()}\n动捕输入单位 {unit}', flush=True)
        model = mujoco.MjModel.from_xml_path(str(replay.MODEL))
        with DeviceReader(str(args.capture_python), 'mocap-scene', [
                '--mocap-host', args.mocap_host, '--mocap-port', str(args.mocap_port)]) as reader:
            if args.plan_only:
                limit = time.monotonic()+5
                while time.monotonic() < limit:
                    target, _, status = get_scene(reader, calibration, scale, args)
                    if target is not None:
                        print('目标原点在基座坐标系 (mm)', np.round(target[:3, 3]*1000, 2).tolist(), flush=True)
                        action = build_action(model, target, initial_pose(model), args)
                        print(f'可回放 {len(action["time_s"])} 帧，时长 {action["time_s"][-1]:.2f} 秒')
                        return 0
                    time.sleep(.03)
                raise TimeoutError(f'等待目标刚体超时。{status}')
            print('在 MuJoCo 窗口按空格，按当前刚体位置规划并播放。', flush=True)
            preview(model, reader, calibration, scale, args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
