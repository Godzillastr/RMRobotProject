"""Prepare a full mocap recording while tolerating partial non-primary finger dropouts.

Unlike ``prepare_rm65_replay.py`` (which drops any frame where Pinky/Middle has
zero SDK confidence), this helper requires the wrist, thumb, index finger, and
tracked reference rigid body to remain valid, preserves the true raw SDK
confidence values in ``sampled_quality``, and marks ``allow_partial_hand=True``
so ``solve_skeleton_replay`` masks out unobserved finger/bone residuals instead
of pulling toward fallback SDK values.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

HAND_DATA = Path.home() / '文档/Hand_Motion/Hand_data'
REQUIRED_IDS = (0, 1, 2, 3, 5, 6, 7)  # RightHand + Thumb1..3 + Index1..3


def _ensure_hand_data():
    import modules as project_modules
    hand_modules = str(HAND_DATA / 'modules')
    if hand_modules not in project_modules.__path__:
        project_modules.__path__.append(hand_modules)
    path = str(HAND_DATA)
    if path not in sys.path:
        sys.path.append(path)


def extract_hand_partial(data, unit, name='RightHandSys0', space=None,
                         required_ids=REQUIRED_IDS):
    """Extract 21 points in metres, requiring wrist/thumb/index observations."""
    _ensure_hand_data()
    from modules.mocap.geometry import quaternion_matrix, skeleton_display, skeleton_world
    from modules.retargeting.fzmotion_hand import NODE_NAMES, PARENTS, POINT_IDS, STRUCTURAL_IDS, UNIT_SCALE

    if unit not in UNIT_SCALE:
        raise ValueError('必须确认位置单位 unit=mm/cm/m')
    if space not in (None, 'local', 'world'):
        raise ValueError('骨架坐标 space 必须是 local/world')
    hands = [s for s in data.get('custom_skeletons', ())
             if s.get('name') == name and s.get('type') == 1]
    if len(hands) != 1:
        raise ValueError(f'需要唯一的 FZMotion 右手资产 {name}，实际 {len(hands)} 套')
    source = hands[0]
    bones = source.get('bones', ())
    by_id = {b['id']: b for b in bones}
    if len(bones) != 22 or set(by_id) != set(range(22)):
        raise ValueError('需要 22 个互不重复的厂家骨架节点 ID 0..21')
    for i, expected in enumerate(NODE_NAMES):
        b = by_id[i]
        if b.get('name') != expected:
            raise ValueError(f'右手节点 {i} 必须为 {expected}')
        values = np.array([b[k] for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'confidence')])
        if not np.isfinite(values).all() or b['confidence'] < 0:
            raise ValueError(f'节点 {i} 包含非有限数据或无效置信度')
        if quaternion_matrix(values[3:7]) is None:
            raise ValueError(f'节点 {i} 四元数为零，无法恢复变换')
    adapted, resolved_space, warnings = skeleton_display(
        source, space or 'unknown', data.get('markers', ()), verify_standard=True)
    if space is not None and space != resolved_space:
        raise ValueError(f'指定坐标 space={space} 与当前散点证据 {resolved_space} 不一致')
    if resolved_space not in ('local', 'world'):
        raise ValueError('骨架坐标 space 未确定')
    adapted_by_id = {b['id']: b for b in adapted['bones']}
    for i in range(1, 22):
        if adapted_by_id[i]['parent_id'] != PARENTS[i]:
            raise ValueError(f'节点 {i} 的父级不符合厂家右手层级')
    req_set = set(required_ids)
    for i in POINT_IDS:
        if i in req_set and i not in STRUCTURAL_IDS and adapted_by_id[i]['confidence'] <= 0:
            raise ValueError(f'缺少关键观测节点 {i} ({NODE_NAMES[i]})')
    candidate = dict(adapted, bones=[dict(b, confidence=1.) for b in adapted['bones']])
    poses = skeleton_world(candidate, resolved_space)
    if len(poses) != 22:
        raise ValueError('骨架变换链不完整')
    rotation, position = poses[0][1], poses[0][0]
    points = (np.stack([poses[i][0] for i in POINT_IDS]) - position) @ rotation * UNIT_SCALE[unit]
    radius = np.linalg.norm(points, axis=1).max()
    if not .02 <= radius <= .6:
        raise ValueError(f'手部长度 {radius:.4g} m 异常，请检查位置单位')
    for start in (1, 5, 9, 13, 17):
        if np.any(np.linalg.norm(np.diff(points[start:start + 4], axis=0), axis=1) < 1e-5):
            raise ValueError(f'退化骨段：21 点索引 {start} 开始的手指')
    if np.linalg.norm(np.cross(points[5], points[17])) < 1e-6:
        raise ValueError('手掌基准点退化')
    return dict(
        points=points, space=resolved_space,
        confidence=np.array([by_id[i]['confidence'] for i in POINT_IDS]),
        marker_verified_ids=sorted(i for i, b in adapted_by_id.items() if b.get('marker_verified')),
        inferred_structural_ids=sorted(i for i in STRUCTURAL_IDS if by_id[i]['confidence'] <= 0),
        warnings=warnings,
    )


def prepare_partial_hand(session, output, *, start=0., end=None, unit='mm',
                         hand_name='RightHandSys0', rigid_name='Rigid2', fps=100.):
    """Prepare a recording where wrist/thumb/index stay valid and secondary fingers may drop."""
    _ensure_hand_data()
    from modules.retargeting.fzmotion_gaia import retarget_recording, sample_indices
    from modules.retargeting.fzmotion_hand import UNIT_SCALE, sha256
    from modules.retargeting.prepare_rm65_replay import collect_relative_wrist, interval_indices

    session = Path(session).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists() or output.is_relative_to(session):
        raise ValueError('请选择原始会话之外尚不存在的输出目录')

    metadata_path = session / 'metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    chosen_unit = unit or metadata.get('coordinate_unit', 'unknown')
    if chosen_unit not in UNIT_SCALE:
        raise ValueError('元数据位置单位未知')
    source = session / 'mocap_raw.jsonl'
    stamps, numbers, points, valid, statuses, qualities = [], [], [], [], [], []
    with source.open() as stream:
        for row, line in enumerate(stream, 1):
            record = json.loads(line)
            stamp = int(record['received_monotonic_ns'])
            if stamps and stamp <= stamps[-1]:
                raise ValueError(f'第 {row} 行接收时间未严格递增')
            stamps.append(stamp)
            numbers.append(int(record['data']['frame_number']))
            try:
                hand = extract_hand_partial(record['data'], chosen_unit, hand_name, 'local')
                points.append(hand.pop('points'))
                qualities.append(hand)
                valid.append(True)
                statuses.append('ok')
            except (ValueError, KeyError, TypeError) as exc:
                points.append(np.full((21, 3), np.nan))
                qualities.append({})
                valid.append(False)
                statuses.append(str(exc))

    stamps = np.asarray(stamps, dtype=np.int64)
    times = (stamps - stamps[0]) / 1e9
    resolved_end = float(times[-1]) if end is None else float(end)
    recording = dict(
        session=session, source=source, source_sha256=sha256(source),
        metadata=metadata, unit=chosen_unit, unit_source='explicit --unit',
        skeleton_name=hand_name, space_override='local',
        times=times, receipt_monotonic_ns=stamps,
        frame_numbers=np.asarray(numbers, dtype=np.int64),
        points=np.asarray(points), valid=np.asarray(valid),
        statuses=np.asarray(statuses), quality=qualities,
    )
    indices = interval_indices(times, fps, start, resolved_end)
    if not recording['valid'][indices].all():
        reasons = recording['statuses'][indices[~recording['valid'][indices]]]
        raise ValueError(f'选段关键指（手腕/拇指/食指）包含无效观测：{dict(zip(*np.unique(reasons, return_counts=True)))}')
    if np.any(qualities[int(indices[0])]['confidence'][[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]] <= 0):
        raise ValueError('首帧必须五指全部有效以完成骨骼偏置标定')

    wrist_data = collect_relative_wrist(source, hand_name, rigid_name, chosen_unit, indices)
    output.mkdir(parents=True)
    wrist = output / 'relative_wrist.npz'
    np.savez_compressed(
        wrist, time_s=times, position_mm=np.asarray(wrist_data['positions']),
        rotation_object_hand=np.asarray(wrist_data['rotations']), valid=np.asarray(wrist_data['valid']),
        frame_numbers=recording['frame_numbers'], receipt_monotonic_ns=stamps,
    )
    last = [0.]
    def progress(done, total):
        now = time.monotonic()
        if now - last[0] >= 3 or done == total:
            print(f'全段 AKO {done}/{total}', flush=True)
            last[0] = now
    result = retarget_recording(recording, output / 'hand', fps=fps, smooth=1.,
                              source_indices=indices, progress=progress)
    if not result['valid'].all():
        raise ValueError(f'AKO 仅 {result["valid"].sum()}/{len(indices)} 帧有效')

    manifest = dict(
        schema_version=1, session=str(session), source=str(source),
        source_sha256=recording['source_sha256'], wrist=str(wrist), wrist_sha256=sha256(wrist),
        hand_dir=str(output / 'hand'), hand_trajectory_sha256=sha256(output / 'hand/trajectory.npz'),
        hand_manifest_sha256=sha256(output / 'hand/manifest.json'),
        start_s=float(start), end_s=resolved_end,
        unit=chosen_unit, hand_name=hand_name, rigid_name=rigid_name,
        rigid_id=wrist_data['rigid_id'], marker_ids=wrist_data['marker_ids'],
        sample_fps=fps, sampled_frames=len(indices),
        allow_partial_hand=True,
        note='Original timeline retained; wrist/thumb/index/cube required valid, secondary finger dropouts masked during IK.',
    )
    path = output / 'recording.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已生成：{path}\n选段：{start}–{resolved_end:.3f} s，全段采样 {len(indices)} 帧', flush=True)
    return path
