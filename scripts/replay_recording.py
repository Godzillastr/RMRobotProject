"""Validate offline inputs before any replay planner opens a device."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


UNIT_TO_M = {'mm': .001, 'cm': .01, 'm': 1.}


@dataclass(frozen=True)
class RecordingInputs:
    path: Path
    source: Path
    wrist: Path
    hand_dir: Path
    hand_manifest: dict
    start: float
    end: float
    unit: str
    rigid_name: str
    rigid_id: int
    marker_ids: tuple[int, int, int]
    digests: dict[str, str]
    allow_partial_hand: bool = False

    def provenance(self):
        return dict(path=str(self.path), start_s=self.start, end_s=self.end, **self.digests)


def validate_samples(wrist_path, trajectory_path, start, end):
    with np.load(wrist_path, allow_pickle=False) as wrist, np.load(trajectory_path, allow_pickle=False) as hand:
        times, frames = wrist['time_s'], wrist['frame_numbers']
        indices = hand['source_indices']
        if (times.ndim != 1 or frames.shape != times.shape or not np.isfinite(times).all()
                or np.any(times[1:] <= times[:-1])):
            raise ValueError('wrist time_s / frame_numbers 无效')
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices) < 2
                or indices[0] < 0 or indices[-1] >= len(times) or np.any(indices[1:] <= indices[:-1])):
            raise ValueError('hand source_indices 无效')
        hand_times = hand['times']
        if (hand_times.shape != indices.shape
                or not np.allclose(hand_times, times[indices], atol=1e-8, rtol=0)):
            raise ValueError('hand times 与原始手腕时间不一致')
        if not np.array_equal(hand['frame_numbers'], frames[indices]):
            raise ValueError('hand frame_numbers 与原始手腕帧号不一致')
        if not hand_times[0] <= start < end <= hand_times[-1]:
            raise ValueError('hand times 未覆盖所选录制区间')

        left = max(0, np.searchsorted(hand_times, start, side='left') - 1)
        right = min(len(hand_times) - 1, np.searchsorted(hand_times, end, side='right'))
        selection = slice(left, right + 1)
        for dataset, name, expected, subset in (
                (hand, 'hand', len(indices), selection),
                (wrist, 'wrist', len(times), indices[selection])):
            valid = dataset['valid']
            if valid.shape != (expected,) or valid.dtype != np.dtype(bool) or not valid[subset].all():
                raise ValueError(f'{name} valid 在所选区间或相邻采样处无效')

        for dataset, key, shape, subset in (
                (hand, 'angles', (len(indices), 20), selection),
                (hand, 'human_points', (len(indices), 21, 3), selection),
                (wrist, 'position_mm', (len(times), 3), indices[selection]),
                (wrist, 'rotation_object_hand', (len(times), 3, 3), indices[selection])):
            samples = dataset[key]
            if samples.shape != shape or not np.isfinite(samples[subset]).all():
                raise ValueError(f'{key} 在所选区间或相邻采样处无效')


def load_recording(path, start=None, end=None):
    path = Path(path).resolve()
    manifest_bytes = path.read_bytes()
    try:
        manifest = json.loads(manifest_bytes)
        if type(manifest['schema_version']) is not int or manifest['schema_version'] != 1:
            raise ValueError('录制清单 schema_version 必须为 1')
        source, wrist, hand_dir = (Path(manifest[key]) for key in ('source', 'wrist', 'hand_dir'))
        if not all(p.is_absolute() for p in (source, wrist, hand_dir)):
            raise ValueError('source、wrist 和 hand_dir 必须为绝对路径')
        trajectory = hand_dir / 'trajectory.npz'
        hand_manifest_path = hand_dir / 'manifest.json'
        digests = {'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest()}
        for label, item in (('source', source), ('wrist', wrist),
                            ('hand_trajectory', trajectory), ('hand_manifest', hand_manifest_path)):
            key = f'{label}_sha256'
            digest = hashlib.sha256()
            with item.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            actual = digest.hexdigest()
            if actual != manifest[key]:
                raise ValueError(f'{key} 与文件不一致：{item}')
            digests[key] = actual
        hand_manifest = json.loads(hand_manifest_path.read_text(encoding='utf-8'))
        if Path(hand_manifest['source']).resolve() != source.resolve():
            raise ValueError('AKO 清单 source 与录制清单不一致')
        if hand_manifest.get('source_sha256', digests['source_sha256']) != digests['source_sha256']:
            raise ValueError('AKO 清单 source_sha256 与录制清单不一致')

        lower, upper = float(manifest['start_s']), float(manifest['end_s'])
        start = lower if start is None else start
        end = upper if end is None else end
        if not np.isfinite([lower, upper, start, end]).all() or not 0 <= lower <= start < end <= upper:
            raise ValueError(f'原始录制时间范围须满足 {lower} ≤ start < end ≤ {upper}')
        unit, rigid_name, rigid_id = (manifest[key] for key in ('unit', 'rigid_name', 'rigid_id'))
        marker_ids = tuple(manifest['marker_ids'])
        if (unit not in UNIT_TO_M or type(rigid_id) is not int or rigid_id < 0
                or len(marker_ids) != 3 or any(type(marker) is not int or marker < 0 for marker in marker_ids)
                or len(set(marker_ids)) != 3):
            raise ValueError('录制清单的 unit、rigid_id 或 marker_ids 无效')
        for key in ('session', 'hand_name', 'rigid_name'):
            if not isinstance(manifest[key], str) or not manifest[key].strip():
                raise ValueError(f'录制清单的 {key} 无效')
        validate_samples(wrist, trajectory, start, end)
    except (KeyError, TypeError) as error:
        raise ValueError(f'录制清单或轨迹字段无效：{error}') from error
    return RecordingInputs(path, source, wrist, hand_dir, hand_manifest, start, end,
                           unit, rigid_name, rigid_id, marker_ids, digests,
                           allow_partial_hand=manifest.get("allow_partial_hand") is True)


def resolve_recording(args):
    path = getattr(args, 'recording', None)
    inputs = load_recording(path, args.start, args.end) if path is not None else None
    args.recording_inputs = inputs
    if inputs is None:
        args.start = 11.85 if args.start is None else args.start
        args.end = 12.70 if args.end is None else args.end
    else:
        args.start, args.end = inputs.start, inputs.end
