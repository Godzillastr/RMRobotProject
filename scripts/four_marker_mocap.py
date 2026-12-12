"""Read four fixed marker IDs together from each fresh FZMotion frame."""

from datetime import datetime, timezone
import math
from pathlib import Path
import time

import numpy as np


def validate_options(marker_ids, count, unit, max_spread_mm):
    scales = {'mm': 1., 'cm': 10., 'm': 1000.}
    if (len(marker_ids) != 4 or any(type(i) is not int or i < 0 for i in marker_ids)
            or len(set(marker_ids)) != 4):
        raise ValueError('需要四个不同的非负整数标记 ID，顺序必须跨姿态保持不变')
    if type(count) is not int or count < 3:
        raise ValueError('静态采样数须为至少 3 的整数')
    if unit not in scales or not math.isfinite(max_spread_mm) or max_spread_mm <= 0:
        raise ValueError('单位须为 mm/cm/m，允许散布须为正的有限毫米数')
    return scales[unit]


def sample_four_marker_frames(frames, marker_ids, *, count=30, unit='mm', max_spread_mm=1.):
    """Return ordered four-ball means from complete, distinct frames only."""
    scale = validate_options(marker_ids, count, unit, max_spread_mm)
    positions, numbers, previous = [], [], None
    for frame in frames:
        number = int(frame['frame_number'])
        if previous is not None:
            step = (number-previous) & 0xFFFFFFFF
            if step == 0:
                continue
            if step >= 0x80000000:
                raise ValueError('采样期间动捕帧号重置，请重新采集本位置')
        previous = number
        selected = []
        for identity in marker_ids:
            matches = [m for m in frame.get('markers', []) if m['id'] == identity]
            if len(matches) > 1:
                raise ValueError(f'同帧存在重复的目标标记 ID：{identity}')
            if not matches:
                break
            point = np.array([matches[0][axis] for axis in 'xyz'], dtype=float)*scale
            if not np.isfinite(point).all():
                raise ValueError(f'标记 {identity} 包含非有限坐标')
            selected.append(point)
        if len(selected) != 4:
            continue
        positions.append(selected)
        numbers.append(number)
        if len(positions) < count:
            continue
        values = np.asarray(positions)
        mean = values.mean(axis=0)
        spreads = np.linalg.norm(values-mean, axis=2).max(axis=0)
        if spreads.max() > max_spread_mm:
            raise ValueError(f'四球未静止或 ID 不稳定：最大离均值距离 {spreads.max():.3f} mm '
                             f'> {max_spread_mm:.3f} mm')
        return dict(marker_ids=list(marker_ids), input_unit=unit, coordinate_unit='mm',
                    positions_mocap_mm=mean.tolist(), std_mocap_mm=values.std(axis=0).tolist(),
                    max_deviation_per_marker_mm=spreads.tolist(), max_deviation_mm=float(spreads.max()),
                    frame_numbers=numbers, samples_mocap_mm=values.tolist(), sample_count=count)
    raise ValueError(f'四球同时可见的不同帧仅 {len(positions)}/{count}，采样不足')


def read_four_marker_window(*, host, marker_ids, port=6868, schema=None,
                            timeout=10., count=30, unit='mm', max_spread_mm=1.):
    """Subscribe read-only; never assemble four points from separate windows."""
    import zmq
    # Both direct script execution and package import are supported.
    if __package__:
        from .base_mount_mocap import DEFAULT_SCHEMA, decode_packet, load_frame_type
    else:
        from base_mount_mocap import DEFAULT_SCHEMA, decode_packet, load_frame_type

    validate_options(marker_ids, count, unit, max_spread_mm)
    if not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('动捕主机或端口无效')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('等待时间须为正的有限秒数')
    frame_type = load_frame_type(schema or DEFAULT_SCHEMA)
    endpoint = f'tcp://{host}:{port}'
    began = datetime.now(timezone.utc).isoformat()
    with zmq.Context() as context, context.socket(zmq.SUB) as subscriber:
        subscriber.setsockopt(zmq.LINGER, 0)
        subscriber.setsockopt(zmq.CONFLATE, 1)
        subscriber.setsockopt(zmq.SUBSCRIBE, b'')
        subscriber.connect(endpoint)
        deadline = time.monotonic()+timeout

        def frames():
            reason = '未收到 SDK 帧'
            visible = dict.fromkeys(marker_ids, 0)
            previous = None
            total = complete = 0
            while True:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    if total:
                        counts = '，'.join(f'{i}={n}/{total}' for i, n in visible.items())
                        reason = f'四球齐全 {complete}/{count} 帧，各 ID 可见帧数 {counts}'
                    raise TimeoutError(f'{endpoint} 采集四球超时：{reason}')
                if not subscriber.poll(math.ceil(remaining*1000)):
                    continue
                try:
                    frame = decode_packet(subscriber.recv(), frame_type)
                except ValueError as error:
                    reason = str(error)
                    continue
                if frame['frame_number'] == previous:
                    continue
                previous = frame['frame_number']
                total += 1
                present = visible.keys() & {m['id'] for m in frame['markers']}
                for identity in present:
                    visible[identity] += 1
                complete += len(present) == 4
                yield frame

        result = sample_four_marker_frames(frames(), marker_ids, count=count, unit=unit,
                                           max_spread_mm=max_spread_mm)
    result.update(endpoint=endpoint, collection_started_utc=began,
                  collection_finished_utc=datetime.now(timezone.utc).isoformat())
    return result


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--sdk-port', type=int, default=6868)
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--marker-ids', type=int, nargs=4, required=True)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--timeout', type=float, default=10.)
    parser.add_argument('--unit', choices=('mm', 'cm', 'm'), default='mm')
    parser.add_argument('--max-spread-mm', type=float, default=1.)
    args = parser.parse_args(argv)
    try:
        result = read_four_marker_window(host=args.mocap_host, port=args.sdk_port, schema=args.schema,
                                         marker_ids=args.marker_ids, count=args.samples, timeout=args.timeout,
                                         unit=args.unit, max_spread_mm=args.max_spread_mm)
    except TimeoutError as error:
        parser.exit(2, f'{error}\n')
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
