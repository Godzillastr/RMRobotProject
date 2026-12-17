"""Build and preview a strictly offline RM65 + GaiaHand mocap replay."""

import argparse
from itertools import chain, repeat
import json
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

if __package__:
    from .replay_recording import UNIT_TO_M
else:
    from replay_recording import UNIT_TO_M


ROOT = Path(__file__).resolve().parents[1]
SESSION = '20261127_222637_317453262'
OUTPUT = ROOT / 'workflow/output'
MODEL = OUTPUT / 'assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf'
MOCAP_ARCHIVE = OUTPUT / 'archive/mocap_20261127'
WRIST = MOCAP_ARCHIVE / f'relative_wrist_{SESSION}/relative_wrist.npz'
HAND = MOCAP_ARCHIVE / f'{SESSION}_gaia_right_ako_100hz'
MOCAP = Path.home() / f'文档/Hand_Motion/Hand_data/output/mocap/{SESSION}/mocap_raw.jsonl'
TRAJECTORY = MOCAP_ARCHIVE / f'arm_hand_{SESSION}_staged.npz'
Y_UP_TRAJECTORY = MOCAP_ARCHIVE / f'arm_hand_{SESSION}_y_up.npz'
PALM_TRAJECTORY = MOCAP_ARCHIVE / f'arm_hand_{SESSION}_palm_aligned.npz'
THUMB_TRAJECTORY = MOCAP_ARCHIVE / f'arm_hand_{SESSION}_ako_thumb_anchor.npz'
SEED = [.0116588, -.0148528, .9682912, -.0228289, .6174626, .0177675]
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')
TIP_LANDMARKS = np.array([4, 8, 12, 16, 20])


# FZMotion frame of the bone from node 3 to M3. The little finger includes PinkyLittle.
DISTAL_CHAINS = ((1, 2, 3), (5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19, 20))


def parse_nail_offsets_mm(text):
    values = json.loads(text)
    if not isinstance(values, dict) or set(values) != set(FINGERS):
        raise argparse.ArgumentTypeError('指甲偏置需要 thumb/index/middle/ring/little 五个键')
    offsets = np.asarray([values[f] for f in FINGERS])
    if offsets.shape != (5, 3) or offsets.dtype.kind not in 'iuf' or not np.isfinite(offsets).all():
        raise argparse.ArgumentTypeError('每根手指需要三个有限数值，单位 mm')
    return offsets.astype(float)


def wrist_nail_offsets(frame, hand_name, space, offsets_m, *, finger_valid=None):
    """Rotate five measured distal-bone XYZ vectors into the human wrist frame."""
    hands = [h for h in frame['custom_skeletons'] if h['name'] == hand_name and h['type'] == 1]
    if len(hands) != 1 or space not in ('local', 'world'):
        raise ValueError('指甲补偿需要唯一的右手骨架和已验证的骨架坐标系')
    bones = {b['id']: b for b in hands[0]['bones']}
    def rotation(i):
        return Rotation.from_quat([bones[i][k] for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()

    result = np.zeros_like(offsets_m, dtype=float)
    for finger, (chain, offset) in enumerate(zip(DISTAL_CHAINS, offsets_m)):
        if not np.any(offset):
            continue
        if finger_valid is not None and not finger_valid[finger]:
            continue
        distal = bones[chain[-1]]
        if distal['name'] != ('Thumb3', 'Index3', 'Middle3', 'Ring3', 'Pinky3')[finger] or distal['confidence'] <= 0:
            raise ValueError(f'{FINGERS[finger]} 末节骨段缺少有效朝向')
        if space == 'world':
            orientation = rotation(0).T @ rotation(chain[-1])
        else:
            orientation = np.eye(3)
            for i in chain:
                orientation = orientation @ rotation(i)
        result[finger] = orientation @ offset
    return result


def corrected_hand_points(points, source, indices, frames, quality, hand_name, valid, offsets_m, *,
                          finger_valid=None):
    """Apply only to the IK target copy, using the matching raw frame of each M3."""
    adjusted = points.copy()
    wanted = {int(row): i for i, row in enumerate(indices) if valid[i]}
    if not wanted:
        return adjusted
    with source.open(encoding='utf-8') as stream:
        for row, line in enumerate(stream):
            i = wanted.pop(row, None)
            if i is None:
                continue
            frame = json.loads(line)['data']
            if frame['frame_number'] != frames[i]:
                raise ValueError(f'第 {row} 行的指甲补偿来源帧号不匹配')
            adjusted[i, TIP_LANDMARKS] += wrist_nail_offsets(
                frame, hand_name, quality[i]['space'], offsets_m,
                finger_valid=None if finger_valid is None else finger_valid[i])
            if not wanted:
                break
    if wanted:
        raise ValueError('动捕文件缺少指甲补偿所需的源帧')
    return adjusted


def joint_info(model, names):
    return np.array([model.joint(name).id for name in names])


def rigid_recording(path, source_indices, *, rigid_id=0, marker_ids=(20000, 20001, 20002), unit='mm'):
    positions, rotations, markers, frame_numbers = [], [], [], []
    wanted = set(source_indices)
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            if i not in wanted:
                continue
            frame = json.loads(line)['data']
            rigid = next(r for r in frame['rigid_bodies'] if r['id'] == rigid_id and r['is_tracked'])
            marks = {m['id']: m for m in frame['markers']}
            xyz = ('x', 'y', 'z')
            positions.append([rigid[k] for k in xyz])
            rotations.append([rigid[k] for k in ('qx', 'qy', 'qz', 'qw')])
            markers.append([[marks[m][k] for k in xyz] for m in marker_ids])
            frame_numbers.append(frame['frame_number'])
    if len(positions) != len(source_indices):
        raise ValueError('原始文件与重定向轨迹的帧数不匹配')
    return (np.asarray(positions) * UNIT_TO_M[unit], Rotation.from_quat(rotations).as_matrix(),
            np.asarray(markers) * UNIT_TO_M[unit], frame_numbers)


def markers_in_target_pose(positions, rotations, markers, target):
    local = np.einsum('nki,nij->nkj', markers - positions[:, None], rotations)
    return local @ target[:3, :3].T + target[:3, 3]


def palm_frame(points):
    """Frame from wrist, index, middle, ring and little knuckle positions."""
    across = points[1]-points[-1]
    across /= np.linalg.norm(across)
    forward = points[1:].mean(axis=0)-points[0]
    forward -= np.dot(forward, across)*across
    forward /= np.linalg.norm(forward)
    return np.column_stack((across, forward, np.cross(across, forward)))


def smooth_l1_residual(vectors, beta=.02):
    """Convert row-wise Smooth L1 distances to an equivalent least-squares residual."""
    lengths = np.linalg.norm(vectors, axis=1)
    clipped = np.maximum(lengths, beta)
    factor = np.sqrt(2 * clipped - beta) / clipped
    return (vectors * factor[:, None]).ravel() / np.sqrt(len(vectors))


def solve_thumb_replay(model, data, arm_ids, wrist_id, manifest, fingers, valid,
                       human_points, recorded_wrist, recorded_r, target_r, *,
                       arm_seed=SEED, first_frame_warmup=0):
    """Adapt retargeting-main's vector_wrist_joint objective to RM65 + GaiaHand."""
    controls = joint_info(model, manifest['control_names'])
    mimic_fingers = FINGERS[1:]
    drivers = model.jnt_qposadr[joint_info(model, [f'right_{f}_joint_3' for f in mimic_fingers])]
    follower_ids = joint_info(model, [f'right_{f}_joint_4' for f in mimic_fingers])
    followers = model.jnt_qposadr[follower_ids]
    joint_ids = np.r_[arm_ids, controls]
    addresses = model.jnt_qposadr[joint_ids]
    bounds = model.jnt_range[joint_ids].T.copy()
    driver_columns = [list(addresses).index(address) for address in drivers]
    bounds[0, driver_columns] = np.maximum(bounds[0, driver_columns], model.jnt_range[follower_ids, 0])
    bounds[1, driver_columns] = np.minimum(bounds[1, driver_columns], model.jnt_range[follower_ids, 1])
    control_columns = [manifest['joint_names'].index(name) for name in manifest['control_names']]
    distal_ids = [model.body(f'right_{name}_link_4').id for name in FINGERS]
    offsets = np.array([manifest['tip_offsets_m'][name] for name in FINGERS])
    scale = float(manifest['scale'])
    if offsets.shape != (len(FINGERS), 3) or not np.isfinite(offsets).all() or not 0 < scale < np.inf:
        raise ValueError('AKO 标定文件中的指尖偏移或手掌缩放值无效')
    valid_indices = np.flatnonzero(valid)
    if not valid_indices.size:
        raise ValueError('所选时间段内没有有效 AKO 帧')

    observed = np.einsum('nij,nkj->nki', recorded_r, human_points) + recorded_wrist[:, None]
    thumb_target = observed[:, TIP_LANDMARKS[0]]
    data.qpos[addresses[:len(arm_ids)]] = arm_seed
    angles = data.qpos[addresses].copy()
    arm_dof = len(arm_ids)
    neutral = model.qpos0[addresses]
    spread_names = {f'right_{finger}_joint_1' for finger in mimic_fingers}
    position_weights = np.r_[np.zeros(arm_dof), [
        .5 if name in spread_names else 0. for name in manifest['control_names']]]
    velocity_weights = np.r_[np.full(arm_dof, .1), np.full(len(controls), .01)]
    qpos = np.empty((len(valid), model.nq))
    tip_pos = np.empty((len(valid), len(FINGERS), 3))
    wrist_pos = np.empty_like(thumb_target)
    wrist_rot = np.empty_like(target_r)
    wrist_angle_deg = np.full(len(valid), np.nan)

    def kinematics(q):
        data.qpos[addresses] = q
        # MuJoCo's URDF import leaves these four mimic joints independent.
        data.qpos[followers] = data.qpos[drivers]
        mujoco.mj_kinematics(model, data)
        distal = data.xpos[distal_ids]
        tip = distal + np.einsum('fij,fj->fi', data.xmat[distal_ids].reshape(-1, 3, 3), offsets)
        return tip, distal, data.xpos[wrist_id], data.xmat[wrist_id].reshape(3, 3)

    # Stabilize the first objective before assigning any recording timestamp.
    frame_order = chain(repeat(valid_indices[0], first_frame_warmup), valid_indices)
    for step, index in enumerate(frame_order):
        shape = scale * (observed[index] - recorded_wrist[index])
        tip_ref = shape[TIP_LANDMARKS]
        distal_ref = tip_ref - shape[TIP_LANDMARKS - 1]
        # Preserve the recorded separation through contact, including changes
        # caused by deformation. Scaling here moves the four fingers off target.
        observed_tips = observed[index, TIP_LANDMARKS]
        pinch_vector = observed_tips[1:] - observed_tips[0]
        distance = np.linalg.norm(pinch_vector, axis=1)
        pinch_weight = 1 / (1 + np.exp(10 * (distance - .10)))
        shape_weight = 1 - np.r_[np.max(pinch_weight), pinch_weight]
        hand_hint = fingers[index, control_columns]
        previous = angles.copy()

        def residual(q):
            tip, distal, wrist, rotation = kinematics(q)
            rotvec = Rotation.from_matrix(target_r[index].T @ rotation).as_rotvec()
            # Like the reference implementation, apply the weights before Smooth L1.
            # The global thumb target comes from the unscaled recording.
            vectors = np.vstack((
                10 * (tip[0] - thumb_target[index]),
                shape_weight[:, None] * (tip - wrist - tip_ref),
                20 * pinch_weight[:, None] * (tip[1:] - tip[0] - pinch_vector),
                2 * (tip - distal - distal_ref),
            ))
            return np.concatenate((
                smooth_l1_residual(vectors),
                np.sqrt(.2) * rotvec,
                smooth_l1_residual((position_weights * (q - neutral))[:, None]),
                smooth_l1_residual((velocity_weights * (q - previous))[:, None]),
            ))

        guess = np.clip(np.r_[angles[:arm_dof], hand_hint], *bounds)
        solution = least_squares(residual, guess, bounds=bounds, max_nfev=60, ftol=1e-7)
        angles = solution.x
        if step < first_frame_warmup:
            continue
        tip, _, wrist, rotation = kinematics(angles)
        qpos[index] = data.qpos
        tip_pos[index], wrist_pos[index], wrist_rot[index] = tip, wrist, rotation
        wrist_angle_deg[index] = np.degrees(Rotation.from_matrix(target_r[index].T @ rotation).magnitude())

    # If landmarks drop out, keep the last solved pose. Initial gaps use the first solution.
    held_indices = valid_indices[np.maximum(np.searchsorted(valid_indices, np.arange(len(valid)), side='right') - 1, 0)]
    return (qpos[held_indices], wrist_pos[held_indices], wrist_rot[held_indices], observed,
            tip_pos[held_indices], wrist_angle_deg)


def recording_samples(times, start=None, end=None):
    start = times[0] if start is None else start
    end = times[-1] if end is None else end
    if not np.isfinite([start, end]).all() or not times[0] <= start < end <= times[-1]:
        raise ValueError(f'时间范围须满足 {times[0]:.3f} ≤ start < end ≤ {times[-1]:.3f} 秒（原始录制时间）')
    elapsed = np.r_[start, times[(times > start) & (times < end)], end]
    return elapsed, np.searchsorted(times, elapsed, side='right') - 1


def build(model, wrist_path, hand_dir, mocap_path, *, mocap_y_up=False, base_yaw_deg=0.,
          match_recorded_palm=False, ako_thumb_anchor=False, start=None, end=None,
          live_object_pose=None, initial_qpos=None,
          rigid_id=0, marker_ids=(20000, 20001, 20002), unit='mm', first_frame_warmup=0,
          nail_offsets_mm=None, retarget_method='legacy', arm_rate=(.6, 8.), hand_rate=(1., 12.),
          skeleton_settings=None, preserve_object_motion=False, tactile_guide=None,
          allow_partial_hand=False):
    if retarget_method not in ('legacy', 'skeleton'):
        raise ValueError('重定向方法须为 legacy 或 skeleton')
    if retarget_method == 'skeleton' and not ako_thumb_anchor:
        raise ValueError('骨骼重定向需要拇指与捏合目标')
    if live_object_pose is not None and not ako_thumb_anchor:
        raise ValueError('实时刚体目标需要 AKO 拇指锚定')
    if preserve_object_motion and live_object_pose is None:
        raise ValueError('保留世界运动需要指定初始物体位姿')
    if ako_thumb_anchor:
        mocap_y_up = match_recorded_palm = True
    with np.load(wrist_path, allow_pickle=False) as wrist:
        times = wrist['time_s']
        positions = wrist['position_mm'] / 1000
        rotations = wrist['rotation_object_hand']
    with np.load(hand_dir / 'trajectory.npz', allow_pickle=False) as hand:
        indices = hand['source_indices']
        np.testing.assert_allclose(times[indices], hand['times'], atol=1e-8, rtol=0)
        times = times[indices]
        positions, rotations = positions[indices], rotations[indices]
        valid, fingers = hand['valid'], hand['angles']
        human_points = hand['human_points'] if match_recorded_palm else None
        frame_numbers = hand['frame_numbers']
    if np.any(np.diff(times) <= 0) or not np.any(valid) or not np.isfinite(fingers[valid]).all():
        raise ValueError('轨迹时间或有效手指帧有误')

    arm_ids = joint_info(model, [f'joint{i}' for i in range(1, 7)])
    arm_addr = model.jnt_qposadr[arm_ids]
    manifest = json.loads((hand_dir/'manifest.json').read_text())
    fingers_names = manifest['joint_names']
    fingers_ids = joint_info(model, fingers_names)
    fingers_addr = model.jnt_qposadr[fingers_ids]
    bounds = model.jnt_range[arm_ids]
    data = mujoco.MjData(model)
    wrist_id = model.body('right_base_link').id

    def wrist_pose(q):
        data.qpos[arm_addr] = q
        mujoco.mj_kinematics(model, data)
        return data.xpos[wrist_id].copy(), data.xmat[wrist_id].reshape(3, 3).copy()

    raw_p, raw_r, raw_markers, raw_frames = rigid_recording(
        mocap_path, indices, rigid_id=rigid_id, marker_ids=marker_ids, unit=unit)
    np.testing.assert_array_equal(raw_frames, frame_numbers)
    # Anchor the recorded first wrist 40 mm along base +X from the initial wrist.
    # Replay the measured rigid body and its three markers in that same frame.
    if initial_qpos is None:
        initial_qpos = model.qpos0.copy()
        initial_qpos[arm_addr] = SEED
    initial_qpos = np.asarray(initial_qpos, dtype=float)
    if initial_qpos.shape != (model.nq,) or not np.isfinite(initial_qpos).all():
        raise ValueError('仿真起始关节向量无效')
    data.qpos[:] = initial_qpos
    arm_seed = initial_qpos[arm_addr]
    pos0, rot0 = wrist_pose(arm_seed)
    approach_start = pos0 + np.array([.04, 0, 0])
    if mocap_y_up:
        # With equal +X headings, (X, Y, Z)_mocap -> (X, -Z, Y)_base.
        world_r = (Rotation.from_euler('z', base_yaw_deg, degrees=True)
                   * Rotation.from_euler('x', 90, degrees=True)).as_matrix()
    else:
        world_r = rot0 @ rotations[0].T @ raw_r[0].T
    world_p = approach_start - world_r @ (raw_p[0] + raw_r[0] @ positions[0])
    hand_alignment = np.eye(3)
    if match_recorded_palm:
        # Keep the mocap XZ plane on the base XY plane, and preserve the
        # recorded wrist height. Horizontal translation remains a preview anchor.
        world_p[2] = 0
        human_palm = np.median(human_points[valid][:, [0, 5, 9, 13, 17]], axis=0)
        robot_knuckles = np.stack([data.xpos[model.body(f'right_{finger}_link_1').id]
                                   for finger in ('index', 'middle', 'ring', 'little')])
        robot_palm = np.vstack((np.zeros(3), (robot_knuckles-pos0) @ rot0))
        hand_alignment = palm_frame(human_palm) @ palm_frame(robot_palm).T
    if live_object_pose is None:
        object_rotation = world_r @ raw_r
        object_position = raw_p @ world_r.T + world_p
        marker_positions = raw_markers @ world_r.T + world_p
    else:
        pose = np.asarray(live_object_pose, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('实时刚体位姿无效')
        if preserve_object_motion:
            from modules.offline_grasp.targets import align_recorded_motion
            object_position, object_rotation, marker_positions = align_recorded_motion(
                raw_p, raw_r, raw_markers, pose)
        else:
            # Default hardware behavior: relocate object-relative hand motion.
            object_rotation = np.broadcast_to(pose[:3, :3], raw_r.shape)
            object_position = np.broadcast_to(pose[:3, 3], raw_p.shape)
            marker_positions = markers_in_target_pose(raw_p, raw_r, raw_markers, pose)
    targets_p = np.einsum('nij,nj->ni', object_rotation, positions) + object_position
    recorded_r = object_rotation @ rotations
    targets_r = recorded_r @ hand_alignment
    if ako_thumb_anchor:
        elapsed, samples = recording_samples(times, start, end)
        onset = samples[0]
        section = slice(onset, samples[-1] + 1)
        observed_valid = valid[section] & np.isfinite(human_points[section]).all(axis=(1, 2))
        ik_points = human_points[section]
        compensate = nail_offsets_mm is not None and np.any(nail_offsets_mm)
        skeleton_solution = None
        finger_valid_local = None
        if retarget_method == 'skeleton':
            from rm65_gaia_skeleton import read_bone_rotations, read_bone_rotations_with_mask
            from rm65_gaia_skeleton_solver import SolverSettings, solve_skeleton_replay
            if not observed_valid.all():
                raise ValueError('骨骼多帧重定向需要连续有效观测，不能事后复制缺帧姿态')
            if allow_partial_hand:
                bone_rotations, bone_valid = read_bone_rotations_with_mask(
                    mocap_path, indices[section], frame_numbers[section],
                    manifest['sampled_quality'][section], manifest['skeleton_name'])
                finger_valid = np.all(bone_valid.reshape(len(bone_valid), 5, 3), axis=2)
                if not finger_valid[:, 0].all() or not finger_valid[:, 1].all():
                    raise ValueError('局部缺指模式下仍要求拇指和食指全程有效')
                finger_valid_local = finger_valid
            else:
                bone_rotations = read_bone_rotations(
                    mocap_path, indices[section], frame_numbers[section],
                    manifest['sampled_quality'][section], manifest['skeleton_name'])
                bone_valid = None
                finger_valid = None
            if compensate:
                ik_points = corrected_hand_points(
                    ik_points, mocap_path, indices[section], frame_numbers[section],
                    manifest['sampled_quality'][section], manifest['skeleton_name'], observed_valid,
                    nail_offsets_mm / 1000., finger_valid=finger_valid_local)
            resolved_tactile = (tactile_guide(object_position[section], object_rotation[section],
                                              indices[section], times[section])
                                if callable(tactile_guide) else tactile_guide)
            skeleton_solution = solve_skeleton_replay(
                model, manifest, fingers[section], ik_points, targets_p[section],
                recorded_r[section], targets_r[section], times[section], bone_rotations,
                arm_seed=arm_seed, arm_rate=arm_rate, hand_rate=hand_rate,
                settings=None if skeleton_settings is None else SolverSettings(**skeleton_settings),
                tactile_guide=resolved_tactile,
                raw_human_points=human_points[section] if compensate else None,
                bone_valid=bone_valid, finger_valid=finger_valid)
            solved, wrists, orientations, observed, tip_pos, wrist_angles = (
                skeleton_solution[key] for key in
                ('qpos', 'wrists', 'rotations', 'observed', 'tips', 'wrist_error_deg'))
        else:
            if compensate:
                ik_points = corrected_hand_points(
                    ik_points, mocap_path, indices[section], frame_numbers[section],
                    manifest['sampled_quality'][section], manifest['skeleton_name'], observed_valid,
                    nail_offsets_mm / 1000.)
            solved, wrists, orientations, observed, tip_pos, wrist_angles = solve_thumb_replay(
                model, data, arm_ids, wrist_id, manifest, fingers[section], observed_valid,
                ik_points, targets_p[section], recorded_r[section], targets_r[section],
                arm_seed=arm_seed, first_frame_warmup=first_frame_warmup)
        local = samples - onset
        tip_targets = observed[local][:, TIP_LANDMARKS]
        if compensate:
            observed = (np.einsum('nij,nkj->nki', recorded_r[section], human_points[section])
                        + targets_p[section, None])
        targets_p, targets_r = wrists[local], orientations[local]
        observed = observed[local]
        tip_pos, wrist_angles = tip_pos[local], wrist_angles[local]
        solved, valid = solved[local], observed_valid[local]
        object_position, object_rotation, marker_positions = (
            array[samples] for array in (object_position, object_rotation, marker_positions))
        times = elapsed - elapsed[0]

    # Hold the initialized pose for one second, approach in Cartesian space
    # over two seconds, and hold the first pose for one second before replay.
    prefix_time = np.arange(240) / 60
    fraction = np.clip((prefix_time-1) / 2, 0, 1)
    fraction = fraction**3 * (10 + fraction*(-15 + 6*fraction))
    prefix_position = pos0 + fraction[:, None]*(targets_p[0]-pos0)
    target_positions = np.vstack([prefix_position, targets_p])
    approach_rotation = Rotation.from_matrix(rot0.T @ targets_r[0]).as_rotvec()
    prefix_rotations = rot0 @ Rotation.from_rotvec(fraction[:, None]*approach_rotation).as_matrix()
    target_rotations = np.concatenate([prefix_rotations, targets_r])
    src_index = np.r_[np.zeros(len(prefix_time), dtype=int), np.arange(len(times))]
    stages = np.r_[np.where(prefix_time < 1, 'Initialize', np.where(prefix_time < 3, 'Straight approach', 'Hold 1 second')),
                   np.repeat('Recorded trajectory', len(times))]

    q = arm_seed
    held = initial_qpos[fingers_addr].copy()
    frames, errors, hand_age = [], [], []
    since = None
    if live_object_pose is not None:
        # A calibrated target may not admit a straight Cartesian approach.
        # Interpolate the simulated joints continuously through the AKO start pose.
        prefix = initial_qpos + fraction[:, None]*(solved[0]-initial_qpos)
        target_positions[:len(prefix)] = [wrist_pose(pose[arm_addr])[0] for pose in prefix]
        stages[stages == 'Straight approach'] = 'Joint approach'
        frames.extend(prefix)
        frames.extend(solved)
        errors.extend(np.full((len(prefix), 2), np.nan))
        hand_age.extend(np.full(len(prefix), -1.))
        for index, is_valid in enumerate(valid):
            if is_valid:
                since = times[index]
            hand_age.append(-1 if since is None else times[index]-since)
    for frame_index, (target_p, target_r) in enumerate(
            zip(target_positions, target_rotations) if live_object_pose is None else ()):
        index = src_index[frame_index]
        if ako_thumb_anchor and frame_index >= len(prefix_time):
            if valid[index]:
                since = times[index]
            hand_age.append(-1 if since is None else times[index]-since)
            frames.append(solved[index])
            continue

        def residual(angles):
            p, r = wrist_pose(angles)
            return np.r_[p-target_p, .12*Rotation.from_matrix(target_r.T@r).as_rotvec()]

        solution = least_squares(residual, q, bounds=(bounds[:, 0], bounds[:, 1]),
                                 max_nfev=50, gtol=1e-11)
        q = solution.x
        error = residual(q)
        errors.append([np.linalg.norm(error[:3])*1000, np.degrees(np.linalg.norm(error[3:])/.12)])
        if frame_index >= len(prefix_time) and valid[index]:
            held = fingers[index].copy()
            since = times[index]
        hand_age.append(-1 if since is None else times[index]-since)
        if ako_thumb_anchor:
            data.qpos[fingers_addr] = held + fraction[frame_index] * (solved[0, fingers_addr] - held)
        else:
            data.qpos[fingers_addr] = held
        frames.append(data.qpos.copy())
    if live_object_pose is None:
        max_position, max_angle = np.max(errors, axis=0)
        if max_position > .1 or max_angle > .1:
            index = np.unravel_index(np.argmax(errors), np.shape(errors))[0]
            raise ValueError(f'手腕逆解误差超限：{max_position:.3f} mm / {max_angle:.3f}°，'
                             f'第 {index} 帧（{stages[index]}）')
    if ako_thumb_anchor and np.max(np.abs(frames[len(prefix_time) - 1] - solved[0])) > .01:
        raise ValueError('直线接近阶段结束时与首个 AKO 解的关节角不连续')
    result = dict(time_s=np.r_[prefix_time, times+4], qpos=np.asarray(frames),
                stage=stages, target_pos=target_positions,
                hand_valid=np.r_[np.zeros(len(prefix_time), dtype=bool), valid], hand_age_s=hand_age,
                error_mm_deg=errors, object_pos=object_position[src_index],
                object_rot=object_rotation[src_index], marker_pos=marker_positions[src_index],
                human_to_robot_wrist_rotation=hand_alignment,
                joint_names=np.array([model.joint(i).name for i in range(model.njnt)]))
    if live_object_pose is None:
        result.update(mocap_to_base_rotation=world_r, mocap_to_base_translation_m=world_p)
    if ako_thumb_anchor:
        tip_target = np.where(valid[:, None, None], tip_targets, np.nan)
        tip_error = np.linalg.norm(tip_pos - tip_target, axis=2) * 1000
        if finger_valid_local is not None:
            tip_error = np.where(finger_valid_local[local], tip_error, np.nan)
        prefix_points = np.full((len(prefix_time), len(FINGERS), 3), np.nan)
        tip_target = np.concatenate([prefix_points, tip_target])
        tip_pos = np.concatenate([prefix_points, tip_pos])
        result.update(
            recording_start_s=elapsed[0],
            recording_end_s=elapsed[-1],
            tip_target_pos=tip_target,
            tip_pos=tip_pos,
            tip_error_mm=np.vstack([np.full((len(prefix_time), len(FINGERS)), np.nan), tip_error]),
            thumb_target_pos=tip_target[:, 0],
            thumb_pos=tip_pos[:, 0],
            thumb_error_mm=np.r_[np.full(len(prefix_time), np.nan), tip_error[:, 0]],
            error_mm_deg=np.vstack([errors, np.column_stack((tip_error[:, 0], wrist_angles))]))
        result['retarget_method'] = np.array(retarget_method)
        if skeleton_solution is not None:
            result['bone_target_rot'] = np.concatenate((
                np.full((len(prefix_time), 15, 3, 3), np.nan),
                skeleton_solution['bone_target_rot'][local]))
            result['bone_error_deg'] = np.concatenate((
                np.full((len(prefix_time), 15), np.nan), skeleton_solution['bone_error_deg'][local]))
            result['bone_offsets'] = skeleton_solution['bone_offsets']
            result['bone_calibration_source_index'] = np.array(indices[onset])
            result['optimizer_cost'] = np.array(skeleton_solution['optimizer_cost'])
            result['optimizer_nfev'] = np.array(skeleton_solution['optimizer_nfev'])
            result['skeleton_solver_settings'] = np.array(json.dumps(skeleton_solution['settings']))
            result['initializer_diagnostics'] = np.array(json.dumps(skeleton_solution['initialization_diagnostics']))
            for key in ('tactile_activation', 'tactile_contact_weight', 'tactile_desired_force_n',
                        'tactile_surface_targets', 'tactile_surface_normals',
                        'tactile_surface_error_mm', 'tactile_pad_align_error_deg',
                        'tactile_dq_press_deg', 'tactile_tau_nm', 'finger_valid', 'bone_valid'):
                if key in skeleton_solution:
                    val = skeleton_solution[key][local]
                    prefix_fill = (np.zeros((len(prefix_time), *val.shape[1:]), dtype=bool)
                                   if val.dtype == bool else np.full((len(prefix_time), *val.shape[1:]), np.nan))
                    result[key] = np.concatenate((prefix_fill, val))
    elif match_recorded_palm:
        observed = np.einsum('nij,nkj->nki', recorded_r, human_points) + targets_p[:, None]
    if match_recorded_palm:
        result['reference_hand_pos'] = np.concatenate([
            np.full((len(prefix_time), 21, 3), np.nan), observed])
    return result


def object_axes(scene, pos, rotation, markers=None):
    from_colors = ([.85,.14,.14,1], [.1,.7,.25,1], [.12,.35,.9,1])
    for index, color in enumerate(from_colors):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), pos,
                            np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0025, pos,
                             pos + rotation[:, index]*.045)
        scene.ngeom += 1
    if markers is None:
        return
    for a, b in zip(markers, np.roll(markers, -1, axis=0)):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), a,
                            np.eye(3).ravel(), np.array([1., .65, .1, 1], dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0025, a, b)
        scene.ngeom += 1
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3,.006), a,
                            np.eye(3).ravel(), np.array([1., .72, .2, 1], dtype=np.float32))
        scene.ngeom += 1


def clip_recording(replay, start=None, end=None):
    """Clip on the recording clock and retain the original sample-and-hold timing."""
    video_times = replay['time_s']
    if 'stage' in replay:
        recorded = np.flatnonzero(replay['stage'] == 'Recorded trajectory')
    else:
        recorded = np.arange(len(video_times))
    if len(recorded) < 2:
        raise ValueError('录制轨迹至少需要两帧才能截取')
    times = video_times[recorded] - video_times[recorded[0]] + replay.get('recording_start_s', 0)
    times[-1] = replay.get('recording_end_s', times[-1])
    elapsed, indices = recording_samples(times, start, end)
    sample = recorded[indices]
    clip = {**replay, 'time_s': elapsed-elapsed[0], 'recording_time_s': elapsed}
    frame_fields = ['qpos', 'hand_valid', 'hand_age_s', 'error_mm_deg', 'target_pos', 'reference_hand_pos']
    frame_fields.extend(('thumb_target_pos', 'thumb_pos', 'thumb_error_mm'))
    frame_fields.extend(('tip_target_pos', 'tip_pos', 'tip_error_mm'))
    if 'stage' in replay:
        frame_fields.extend(('stage', 'object_pos', 'object_rot', 'marker_pos'))
    for field in frame_fields:
        if field in replay:
            clip[field] = replay[field][sample]
    return clip


def draw_mocap_tips(scene, points):
    colors = ((1., .2, .55, 1.), (1., .55, .08, 1.), (.28, 1., .26, 1.),
              (.10, .9, 1., 1.), (.72, .35, 1., 1.))
    for point, color in zip(points, colors):
        if not np.isfinite(point).all():
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0045), point,
                            np.eye(3).ravel(), np.array(color, dtype=np.float32))
        scene.ngeom += 1


def play(model, replay, video=None):
    data = mujoco.MjData(model)
    t = replay['time_s']
    markers = replay.get('marker_pos')
    mocap_tips = replay.get('mocap_tip_pos')
    corrected = replay.get('corrected_tip_pos')
    staged = 'stage' in replay
    camera = mujoco.MjvCamera()
    initial_object = replay['object_pos'][0] if staged else replay['object_pos']
    camera.lookat[:] = initial_object*.53 + np.array([0, 0, .025])
    camera.distance, camera.azimuth, camera.elevation = 1.31, 122, 8
    model.vis.headlight.ambient[:] = [.48]*3
    model.vis.headlight.diffuse[:] = [.72]*3
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0

    def set_frame(index):
        data.qpos[:] = replay['qpos'][index]
        mujoco.mj_forward(model, data)

    def draw_axes(scene, index):
        if staged:
            object_axes(scene, replay['object_pos'][index], replay['object_rot'][index], markers[index])
        else:
            object_axes(scene, replay['object_pos'], replay['object_rot'])
        if staged and mocap_tips is not None and replay['stage'][index] == 'Recorded trajectory':
            draw_mocap_tips(scene, mocap_tips[index])
            if corrected is not None:
                for point in corrected[index]:
                    if np.isfinite(point).all():
                        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.full(3, .003), point, np.eye(3).ravel(),
                                            np.array([1., 1., 1., 1.], dtype=np.float32))
                        scene.ngeom += 1
        if 'reference_hand_pos' in replay:
            points = replay['reference_hand_pos'][index]
            for point in points[np.isfinite(points).all(axis=1)]:
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3,.0035), point,
                                    np.eye(3).ravel(), np.array([.1,.85,.85,1], dtype=np.float32))
                scene.ngeom += 1
        if 'thumb_target_pos' in replay and replay['hand_valid'][index]:
            target = replay['tip_target_pos'] if 'tip_target_pos' in replay else replay['thumb_target_pos']
            actual = replay['tip_pos'] if 'tip_pos' in replay else replay['thumb_pos']
            for points, color in ((target, [.25, 1, .25, 1]), (actual, [1, .2, .65, 1])):
                for point in np.atleast_2d(points[index]):
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .0045),
                                        point, np.eye(3).ravel(), np.array(color, dtype=np.float32))
                    scene.ngeom += 1

    if video is None:
        import mujoco.viewer as viewer
        with viewer.launch_passive(model, data) as window:
            window.cam.lookat[:] = camera.lookat
            window.cam.distance, window.cam.azimuth, window.cam.elevation = (
                camera.distance, camera.azimuth, camera.elevation)
            window.opt.geomgroup[0] = 0
            start = time.monotonic()
            while window.is_running():
                index = min(np.searchsorted(t, (time.monotonic()-start) % t[-1], side='right')-1, len(t)-1)
                with window.lock():
                    set_frame(index)
                    window.user_scn.ngeom = 0
                    draw_axes(window.user_scn, index)
                window.sync()
                time.sleep(.015)
        return

    from PIL import Image, ImageDraw
    width, height, fps = 960, 600, 24
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    with mujoco.Renderer(model, height, width) as renderer, subprocess.Popen([
            'ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', str(video)], stdin=subprocess.PIPE) as encoder:
        for seconds in np.arange(0, t[-1], 1/fps):
            index = int(np.searchsorted(t, seconds, side='right')-1)
            set_frame(index)
            renderer.update_scene(data, camera=camera, scene_option=option)
            draw_axes(renderer.scene, index)
            image = Image.fromarray(renderer.render())
            label = 'AKO sample' if replay['hand_valid'][index] else 'holding last valid finger pose'
            if replay['hand_age_s'][index] < 0:
                label = 'neutral fingers, waiting for first valid sample'
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width, 31), fill='#17243a')
            phase = replay['stage'][index] if staged else 'Recorded trajectory'
            if phase != 'Recorded trajectory':
                label = 'hand at initial pose'
            rigid_label = 'Rigid1: orange marker triangle + RGB axes' if staged else 'RGB axes: virtual Rigid1'
            if 'reference_hand_pos' in replay:
                rigid_label = 'Rigid1: orange   |   Recorded hand: cyan'
            if 'thumb_error_mm' in replay:
                if replay['hand_valid'][index]:
                    if 'tip_error_mm' in replay:
                        label = f'Max fingertip error {np.max(replay["tip_error_mm"][index]):.1f} mm'
                    else:
                        label = f'AKO thumb error {replay["thumb_error_mm"][index]:.1f} mm'
                elif phase != 'Recorded trajectory':
                    label = 'staged approach'
                else:
                    label = 'holding arm and hand pose'
                rigid_label = ('Recorded tips: green   |   Gaia tips: pink' if 'tip_error_mm' in replay
                               else 'Thumb target: green   |   Gaia thumb: pink')
            if 'recording_time_s' in replay:
                clock = seconds + replay['recording_time_s'][0]
            elif 'recording_start_s' in replay:
                clock = float(replay['recording_start_s']) + max(seconds - 4, 0)
            else:
                clock = seconds
            draw.text((12, 10), f'{clock:05.2f}s  |  {phase}  |  {label}  |  {rigid_label}', fill='white')
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('ffmpeg 编码失败')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--wrist', type=Path, default=WRIST)
    parser.add_argument('--hand-dir', type=Path, default=HAND)
    parser.add_argument('--mocap', type=Path, default=MOCAP)
    parser.add_argument('--trajectory', type=Path)
    parser.add_argument('--mocap-y-up', action='store_true', help='将动捕 +Y 映射到基座 +Z')
    parser.add_argument('--match-recorded-palm', action='store_true',
                        help='保留录制高度，用掌部关键点对齐人手和 GaiaHand，并叠加原始手部参考点')
    parser.add_argument('--ako-thumb-anchor', action='store_true',
                        help='按 AKO 论文联合优化臂和手，以原始拇指尖位置和低权重腕朝向为全局目标')
    parser.add_argument('--base-yaw-deg', type=float, default=0.,
                        help='仅在生成 Y-up 轨迹时使用，绕基座 +Z 旋转动捕场景，单位度')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--view', action='store_true')
    action.add_argument('--video', type=Path)
    parser.add_argument('--start', type=float, help='截取起点，按原始录制时间（秒），默认录制开始')
    parser.add_argument('--end', type=float, help='截取终点，按原始录制时间（秒），默认录制结束')
    args = parser.parse_args()
    if args.match_recorded_palm or args.ako_thumb_anchor:
        args.mocap_y_up = True
    if not np.isfinite(args.base_yaw_deg) or (args.base_yaw_deg and not args.mocap_y_up):
        parser.error('--base-yaw-deg 须为有限数值，非零时须配合 --mocap-y-up')
    playing = args.view or args.video is not None
    generate = not playing or (args.ako_thumb_anchor and args.trajectory is None)
    if args.base_yaw_deg and not generate:
        parser.error('改场景角度需重新生成轨迹，并为不同角度指定新的 --trajectory')
    default_trajectory = Y_UP_TRAJECTORY if args.mocap_y_up else TRAJECTORY
    if args.ako_thumb_anchor:
        default_trajectory = THUMB_TRAJECTORY
    elif args.match_recorded_palm:
        default_trajectory = PALM_TRAJECTORY
    trajectory = args.trajectory or default_trajectory
    clip = args.start is not None or args.end is not None
    if clip and not (playing or args.ako_thumb_anchor):
        parser.error('--start / --end 须与 --view 或 --video 一起使用')
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    if generate:
        try:
            replay = build(model, args.wrist, args.hand_dir, args.mocap,
                           mocap_y_up=args.mocap_y_up, base_yaw_deg=args.base_yaw_deg,
                           match_recorded_palm=args.match_recorded_palm,
                           ako_thumb_anchor=args.ako_thumb_anchor, start=args.start, end=args.end)
        except ValueError as error:
            parser.error(str(error))
    else:
        with np.load(trajectory, allow_pickle=False) as stored:
            replay = dict(stored)
        names = [model.joint(i).name for i in range(model.njnt)]
        if list(replay['joint_names']) != names or replay['qpos'].shape[1] != model.nq:
            parser.error('轨迹与当前 URDF 的关节不匹配')
        if args.ako_thumb_anchor and 'thumb_error_mm' not in replay:
            parser.error('--trajectory 指定的文件没有 AKO 拇指锚定结果')
        if clip:
            try:
                replay = clip_recording(replay, args.start, args.end)
            except ValueError as error:
                parser.error(str(error))
            start, end = replay['recording_time_s'][[0, -1]]
            print(f'回放录制区间 {start:.3f}–{end:.3f} 秒', flush=True)
    if 'thumb_error_mm' in replay:
        valid_error = replay['thumb_error_mm'][np.isfinite(replay['thumb_error_mm'])]
        if len(valid_error):
            print(f'AKO 拇指尖误差 {len(valid_error)} 帧，'
                  f'中位 {np.median(valid_error):.2f} mm，最大 {np.max(valid_error):.2f} mm', flush=True)
            if 'tip_error_mm' in replay:
                medians = np.nanmedian(replay['tip_error_mm'], axis=0)
                print('五指误差中位数（拇指到小指，mm）', np.round(medians, 2), flush=True)
        if generate:
            start, end = replay['recording_start_s'], replay['recording_end_s']
            print(f'回放录制区间 {start:.3f}–{end:.3f} 秒', flush=True)
    if playing:
        play(model, replay, args.video)
        return
    with trajectory.open('xb') as output:
        np.savez_compressed(output, **replay)
    print(f'Frames: {len(replay["time_s"])}, valid AKO frames: {sum(replay["hand_valid"])}')
    if not args.ako_thumb_anchor:
        print('Max wrist tracking errors [mm, deg]:', np.max(replay['error_mm_deg'], axis=0))
    print(trajectory)


if __name__ == '__main__':
    main()
