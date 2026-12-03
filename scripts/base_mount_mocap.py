"""Read base markers and stationary single-marker windows from FZMotion."""

import math
from pathlib import Path
import re
import time


DEFAULT_SCHEMA = (Path.home() / '文档/Hand_Motion/Hand_data/resources/sdk/hdx/'
                  'fzmotion/LusterFrameStruct.desc')


def load_frame_type(schema):
    """Read the vendor descriptor without importing the other project's modules."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    description = descriptor_pb2.FileDescriptorSet.FromString(Path(schema).read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for file in description.file:
        pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('LusterFrameData.Frame'))


def decode_packet(packet, frame_type):
    """Decode the marker inventory and retain the native frame number/coordinates."""
    from google.protobuf.message import DecodeError

    frame = frame_type()
    try:
        frame.ParseFromString(packet)
    except DecodeError as error:
        raise ValueError('接收到的数据不是有效的 FZMotion Protobuf 帧') from error
    if not frame.ListFields():
        raise ValueError('收到空帧或不兼容的 SDK 数据')
    def pose(message):
        return dict(id=message.Id, name=message.Name,
                    **{k: getattr(message, k.upper() if k in 'xyz' else k)
                       for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')})

    def bones(messages):
        return [dict(pose(b), parent_id=b.ParentId, confidence=b.Confidence,
                     angle_x=b.AngleX, angle_y=b.AngleY, angle_z=b.AngleZ) for b in messages]

    return dict(
        frame_number=frame.FrameId,
        markers=[dict(id=m.Id, name=m.Name, x=m.X, y=m.Y, z=m.Z) for m in frame.markers],
        rigid_bodies=[dict(pose(r), is_tracked=r.IsTrack) for r in frame.rigidBodys],
        custom_skeletons=[dict(id=s.Id, name=s.Name, type=s.Type, bones=bones(s.customSkeletonBones))
                          for s in frame.customSkeleton],
        skeletons=[dict(id=s.Id, name=s.Name, is_tracked=s.IsTrack, bones=bones(s.skeletonBones))
                   for s in frame.skeletons],
    )


def select_points(frame, marker_ids=None):
    """Select exactly three independent points, never the first three of a crowd.

    Existing recordings label free points Marker<digits> and rigid points
    RigidMarker<digits>. IDs alone do not identify marker ownership.
    """
    markers = frame.get('markers', [])
    by_id = {}
    for marker in markers:
        identity = marker['id']
        if identity in by_id:
            raise ValueError(f'收到重复标记 ID：{identity}')
        by_id[identity] = marker
    inventory = ', '.join(f'{m["id"]}:{m.get("name", "")}' for m in markers) or '无散点'
    if marker_ids is None:
        selected = [m for m in markers if not m.get('name')
                    or re.fullmatch(r'Marker[0-9]+', m['name'])]
        if len(selected) != 3:
            raise ValueError(f'需要恰好三个独立散点，当前识别到 {len(selected)} 个；'
                             f'全部标记：{inventory}。非标准名称可用 --marker-ids 指定')
    else:
        if len(marker_ids) != 3 or len(set(marker_ids)) != 3:
            raise ValueError('--marker-ids 须为三个不同的散点 ID')
        if any(identity not in by_id for identity in marker_ids):
            raise ValueError(f'指定的三个散点未全部出现；全部标记：{inventory}')
        selected = [by_id[identity] for identity in marker_ids]
        if any(m.get('name', '').startswith('Rigid') for m in selected):
            raise ValueError('指定 ID 中包含刚体标记，请选择底柱周围的独立散点')
    try:
        points = [[float(m[axis]) for axis in 'xyz'] for m in selected]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('选中散点缺少有效 XYZ 坐标') from error
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError('选中散点包含非有限 XYZ 坐标')
    info = dict(frame_number=frame['frame_number'],
                markers=[dict(id=m['id'], name=m.get('name', '')) for m in selected],
                rigid_bodies=frame.get('rigid_bodies', []))
    return points, info


def read_live_points(*, host, port=6868, schema=DEFAULT_SCHEMA, timeout=10., marker_ids=None):
    """Subscribe read-only, return one fresh frame, or time out with diagnostics."""
    if not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('请提供有效动捕主机及 1–65535 范围的端口')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('--timeout 必须是正的有限秒数')
    try:
        import zmq
        frame_type = load_frame_type(schema)
    except ImportError as error:
        raise ValueError('实时接收需要 pyzmq 和 protobuf；请使用 Hand_Motion/.venvs/capture/bin/python') from error
    endpoint = f'tcp://{host}:{port}'
    deadline = time.monotonic() + timeout
    reason = '未收到帧；请确认 FZMotion 已勾选散点并开始 SDK 传输'
    with zmq.Context() as context:
        with context.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt(zmq.LINGER, 0)
            subscriber.setsockopt(zmq.CONFLATE, 1)
            subscriber.setsockopt(zmq.SUBSCRIBE, b'')
            subscriber.connect(endpoint)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'{endpoint} 等待三个散点超时：{reason}')
                if not subscriber.poll(math.ceil(remaining * 1000)):
                    continue
                packet = subscriber.recv()
                try:
                    points, info = select_points(decode_packet(packet, frame_type), marker_ids)
                except ValueError as error:
                    reason = str(error)
                    continue
                info.update(endpoint=endpoint, selection='explicit_ids' if marker_ids else 'free_marker_names',
                            sampling='single_fresh_frame')
                return points, info


def sample_marker_frames(frames, marker_id, *, count=30, unit='mm', max_spread_mm=1.):
    """Average a fixed marker over distinct, forward-running frames.

    All output positions are mm; max_spread_mm bounds the largest distance
    from the sample mean. This screens motion/jitter, not calibration accuracy.
    """
    import numpy as np

    scales = {'mm': 1., 'cm': 10., 'm': 1000.}
    if type(marker_id) is not int or marker_id < 0 or type(count) is not int or count < 3:
        raise ValueError('标记 ID 须为非负整数，静态采样数须为至少 3 的整数')
    if unit not in scales or not math.isfinite(max_spread_mm) or max_spread_mm <= 0:
        raise ValueError('单位须为 mm/cm/m，允许散布须为正的有限毫米数')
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
        matched = [m for m in frame.get('markers', []) if m['id'] == marker_id]
        if not matched:
            continue
        if len(matched) != 1:
            raise ValueError('同帧存在重复的目标标记 ID')
        position = np.array([matched[0][key] for key in 'xyz'], dtype=float) * scales[unit]
        if not np.isfinite(position).all():
            raise ValueError('目标点包含非有限坐标')
        positions.append(position)
        numbers.append(number)
        if len(positions) == count:
            values = np.array(positions)
            mean = values.mean(axis=0)
            spread = float(np.linalg.norm(values-mean, axis=1).max())
            if spread > max_spread_mm:
                raise ValueError(f'点位未静止或抖动过大：最大离均值距离 {spread:.3f} mm '
                                 f'> {max_spread_mm:.3f} mm，请停稳后重采')
            return dict(marker_id=marker_id, input_unit=unit, coordinate_unit='mm',
                        position_mocap_mm=mean.tolist(), std_mocap_mm=values.std(axis=0).tolist(),
                        max_deviation_mm=spread, frame_numbers=numbers,
                        samples_mocap_mm=values.tolist(), sample_count=count)
    raise ValueError(f'目标点 {marker_id} 仅收到 {len(positions)}/{count} 个不同帧，采样不足')


def read_marker_window(*, host, marker_id, port=6868, schema=DEFAULT_SCHEMA,
                       timeout=10., count=30, unit='mm', max_spread_mm=1.):
    """Read one stationary window; no recording or robot side effects."""
    from datetime import datetime, timezone
    import zmq

    if not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('动捕主机或端口无效')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('等待时间须为正的有限秒数')
    frame_type = load_frame_type(schema)
    endpoint = f'tcp://{host}:{port}'
    began = datetime.now(timezone.utc).isoformat()
    with zmq.Context() as context:
        with context.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt(zmq.LINGER, 0)
            subscriber.setsockopt(zmq.CONFLATE, 1)
            subscriber.setsockopt(zmq.SUBSCRIBE, b'')
            subscriber.connect(endpoint)
            deadline = time.monotonic()+timeout

            def frames():
                reason = '未收到 SDK 帧'
                while True:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f'{endpoint} 采集标记 {marker_id} 超时：{reason}')
                    if not subscriber.poll(math.ceil(remaining*1000)):
                        continue
                    try:
                        frame = decode_packet(subscriber.recv(), frame_type)
                    except ValueError as error:
                        reason = str(error)
                        continue
                    reason = '当前标记：' + ', '.join(str(m['id']) for m in frame['markers'])
                    yield frame

            result = sample_marker_frames(frames(), marker_id, count=count, unit=unit,
                                          max_spread_mm=max_spread_mm)
    result.update(endpoint=endpoint, collection_started_utc=began,
                  collection_finished_utc=datetime.now(timezone.utc).isoformat())
    return result


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description='只读采集一个动捕标记的静态窗口，输出 JSON')
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--sdk-port', type=int, default=6868)
    parser.add_argument('--schema', type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument('--marker-id', type=int, required=True)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--timeout', type=float, default=10.)
    parser.add_argument('--unit', choices=('mm', 'cm', 'm'), default='mm')
    parser.add_argument('--max-spread-mm', type=float, default=1.)
    args = parser.parse_args(argv)
    try:
        result = read_marker_window(host=args.mocap_host, port=args.sdk_port, schema=args.schema,
                                    marker_id=args.marker_id, count=args.samples, timeout=args.timeout,
                                    unit=args.unit, max_spread_mm=args.max_spread_mm)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
