"""Offline three-marker cube calibration; all geometry is in metres.

The face layout assumes equal marker insets, and the first face normal points
towards mocap +Y. The recording alone cannot determine the true edge insets.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


UNIT_TO_M = {'mm': .001, 'cm': .01, 'm': 1.}
Y_UP_TO_Z_UP = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


@dataclass
class Recording:
    source: Path
    time_s: np.ndarray
    frame_numbers: np.ndarray
    rigid_position_m: np.ndarray
    rigid_rotation: np.ndarray
    markers_m: np.ndarray
    provenance: dict


@dataclass
class CubeTrajectory:
    time_s: np.ndarray
    frame_numbers: np.ndarray
    cube_position_m: np.ndarray
    cube_rotation: np.ndarray
    markers_m: np.ndarray
    calibration: dict


@dataclass
class CubeSample:
    position_m: np.ndarray
    rotation: np.ndarray
    markers_m: np.ndarray


def load_recording(path, *, rigid_id=1, marker_ids=(20100, 20101, 20102), unit='mm'):
    """Read raw JSONL, rejecting invalid samples instead of holding stale poses."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path / 'mocap_raw.jsonl'
    if (unit not in UNIT_TO_M or len(marker_ids) != 3 or len(set(marker_ids)) != 3
            or any(type(i) is not int or i < 0 for i in (*marker_ids, rigid_id))):
        raise ValueError('需要明确单位、一个刚体编号和三个不同的非负球编号')
    positions, quaternions, markers, times, frames = [], [], [], [], []
    digest = hashlib.sha256()
    rigid_name = None
    with path.open('rb') as stream:
        for line_number, line in enumerate(stream, 1):
            digest.update(line)
            context = f'行 {line_number}'
            try:
                row = json.loads(line)
                frame = row['data']
                number = frame['frame_number']
                context = f'行 {line_number}，帧 {number}'
                stamp = row['received_monotonic_ns']
                if (type(number) is not int or type(stamp) is not int or stamp < 0
                        or (times and stamp <= times[-1]) or (frames and number <= frames[-1])):
                    raise ValueError('帧号或主机单调时间没有严格递增')
                candidates = [r for r in frame['rigid_bodies'] if r['id'] == rigid_id]
                if len(candidates) != 1 or candidates[0].get('is_tracked') is not True:
                    raise ValueError('刚体缺失、重复或未跟踪')
                rigid = candidates[0]
                if rigid_name is not None and rigid.get('name') != rigid_name:
                    raise ValueError('同一刚体编号的名称发生变化')
                rigid_name = rigid.get('name')
                p = np.array([rigid[k] for k in ('x', 'y', 'z')], float)
                q = np.array([rigid[k] for k in ('qx', 'qy', 'qz', 'qw')], float)
                selected = []
                for identity in marker_ids:
                    matches = [m for m in frame['markers'] if m['id'] == identity]
                    if len(matches) != 1:
                        raise ValueError(f'球 {identity} 缺失或重复')
                    selected.append([matches[0][k] for k in ('x', 'y', 'z')])
                points = np.asarray(selected, float)
                if not np.isfinite(np.r_[p, q, points.ravel()]).all() or np.linalg.norm(q) < 1e-12:
                    raise ValueError('位置或四元数无效')
                a, b = points[0] - points[1], points[2] - points[1]
                lengths = np.linalg.norm(a) * np.linalg.norm(b)
                if lengths <= 0 or np.linalg.norm(np.cross(a, b)) <= lengths * 1e-5:
                    raise ValueError('三球共线或重合')
                positions.append(p)
                quaternions.append(q / np.linalg.norm(q))
                markers.append(points)
                times.append(stamp)
                frames.append(number)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f'{context}: {error}') from error
    if len(times) < 2:
        raise ValueError('录制至少需要两个有效帧')
    metadata_path = path.parent / 'metadata.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    provenance = dict(source=str(path), source_sha256=digest.hexdigest(), input_unit=unit,
                      metadata_coordinate_unit=metadata.get('coordinate_unit', 'unknown'),
                      rigid_id=rigid_id, rigid_name=rigid_name, marker_ids=list(marker_ids),
                      time_basis='host received_monotonic_ns, not hardware exposure time',
                      start_received_monotonic_ns=times[0])
    return Recording(path, np.array([(t-times[0])*1e-9 for t in times]), np.array(frames),
                     np.asarray(positions)*UNIT_TO_M[unit],
                     Rotation.from_quat(np.asarray(quaternions)).as_matrix(),
                     np.asarray(markers)*UNIT_TO_M[unit], provenance)


def _square_fit(points, first_rotation):
    """Fit three equally inset square corners with a proper similarity transform."""
    ideal = np.array([[-.5, .5, 0.], [-.5, -.5, 0.], [.5, -.5, 0.]])
    target = points - points.mean(axis=0)
    for attempt in range(2):
        source = ideal - ideal.mean(axis=0)
        u, singular, vt = np.linalg.svd(source.T @ target)
        if singular[1] < 1e-10:
            raise ValueError('局部三球布局退化，不能标定方块')
        correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
        rotation = vt.T @ correction @ u.T
        if (first_rotation @ rotation[:, 2])[1] >= 0:
            break
        ideal[:, 1] *= -1
    spacing = np.sum(target * (source @ rotation.T)) / np.sum(source * source)
    centre = points.mean(axis=0) - spacing * ideal.mean(axis=0) @ rotation.T
    return ideal*spacing, rotation, centre, float(spacing)


def reconstruct(recording, *, side_m=.05, ball_radius_m=.0025, adhesive_height_m=0.):
    """Calibrate fixed cube attachment, then transform all frames to Z-up."""
    if (not np.isfinite([side_m, ball_radius_m, adhesive_height_m]).all()
            or side_m <= 0 or ball_radius_m <= 0 or adhesive_height_m < 0):
        raise ValueError('边长、球半径必须为有限正数，胶层高度为有限非负数')
    local = np.einsum('nki,nij->nkj',
                      recording.markers_m-recording.rigid_position_m[:, None],
                      recording.rigid_rotation)
    measured = np.median(local, axis=0)
    planar, rotation, face_centre, spacing = _square_fit(measured, recording.rigid_rotation[0])
    if not 0 < spacing < side_m:
        raise ValueError('拟合球间距不在方块面内；请核对单位、尺寸和球编号')
    height = side_m/2 + ball_radius_m + adhesive_height_m
    centre = face_centre - rotation[:, 2]*height
    model_markers = planar.copy()
    model_markers[:, 2] = height
    ideal_rigid = model_markers @ rotation.T + centre
    layout_error = np.linalg.norm(measured-ideal_rigid, axis=1)
    tracking_error = np.linalg.norm(local-measured, axis=2)
    model_error = np.linalg.norm(local-ideal_rigid, axis=2)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, centre
    calibration = dict(schema_version=1, **recording.provenance,
                       side_m=float(side_m), ball_radius_m=float(ball_radius_m),
                       adhesive_height_m=float(adhesive_height_m),
                       frames=len(recording.time_s), duration_s=float(recording.time_s[-1]),
                       rigid_to_cube=transform.tolist(),
                       mocap_to_sim_rotation=Y_UP_TO_Z_UP.tolist(),
                       model_markers_cube_m=model_markers.tolist(),
                       measured_markers_rigid_m=measured.tolist(),
                       fitted_marker_spacing_m=spacing, edge_inset_m=(side_m-spacing)/2,
                       layout_residual_m=layout_error.tolist(),
                       tracking_rms_m=float(np.sqrt(np.mean(tracking_error**2))),
                       tracking_p95_m=float(np.percentile(tracking_error, 95)),
                       tracking_max_m=float(tracking_error.max()),
                       model_marker_rms_m=float(np.sqrt(np.mean(model_error**2))),
                       model_marker_max_m=float(model_error.max()),
                       assumptions=[f'input {recording.provenance["input_unit"]} chosen explicitly; metadata unit may be unknown',
                                    'three corners on one face with equal edge insets',
                                    'first marker-face outward normal points towards mocap +Y',
                                    'ball radius supplied explicitly; adhesive height supplied separately',
                                    'kinematic measurement replay, not contact-driven grasp simulation'])
    positions = recording.rigid_position_m + np.einsum('nij,j->ni', recording.rigid_rotation, centre)
    return CubeTrajectory(recording.time_s.copy(), recording.frame_numbers.copy(),
                          positions @ Y_UP_TO_Z_UP.T,
                          Y_UP_TO_Z_UP @ recording.rigid_rotation @ rotation,
                          recording.markers_m @ Y_UP_TO_Z_UP.T, calibration)


def sample_trajectory(trajectory, time_s):
    """Clamp time; linearly interpolate positions and slerp adjacent rotations."""
    if not np.isfinite(time_s):
        raise ValueError('回放时间必须为有限数')
    times = trajectory.time_s
    t = float(np.clip(time_s, times[0], times[-1]))
    index = int(np.clip(np.searchsorted(times, t, side='right')-1, 0, len(times)-2))
    fraction = (t-times[index])/(times[index+1]-times[index])
    rotation = Slerp(times[index:index+2], Rotation.from_matrix(
        trajectory.cube_rotation[index:index+2]))([t]).as_matrix()[0]
    position = (1-fraction)*trajectory.cube_position_m[index] + fraction*trajectory.cube_position_m[index+1]
    markers = (1-fraction)*trajectory.markers_m[index] + fraction*trajectory.markers_m[index+1]
    return CubeSample(position, rotation, markers)
