"""Run as a file in Hand_data's capture environment, never in the robot SDK."""
import argparse
import asyncio
import json
import logging
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace


def emit(kind, data, received_ns=None):
    print(json.dumps(dict(kind=kind, received_ns=received_ns or time.monotonic_ns(), data=data),
                     allow_nan=False, separators=(',', ':')), flush=True)


def normalize_frame(frame, args):
    """Reuse Hand_data's visibility/coordinate validation, not marker-only FK."""
    import numpy as np
    from modules.retargeting.fzmotion_hand import extract_hand
    from modules.mocap.geometry import quaternion_matrix

    result = dict(frame_number=frame['frame_number'], rigid_bodies=frame.get('rigid_bodies', []),
                  markers=frame.get('markers', []),
                  assets=[dict(name=s.get('name'), id=s.get('id'), type=s.get('type'))
                          for s in frame.get('custom_skeletons', [])])
    try:
        hand = extract_hand(frame, args.unit, args.hand_name, args.skeleton_space)
        skeleton = next(s for s in frame['custom_skeletons'] if s['name'] == args.hand_name)
        wrist = next(b for b in skeleton['bones'] if b['id'] == 0)
        if wrist.get('confidence', 0) <= 0:
            raise ValueError('手腕无有效观测')
        scale = {'mm': .001, 'cm': .01, 'm': 1.}[args.unit]
        rotation = quaternion_matrix([wrist[k] for k in ('qx', 'qy', 'qz', 'qw')])
        if rotation is None:
            raise ValueError('手腕四元数为零')
        result.update(valid=True, points=hand['points'].tolist(),
                      wrist_position=(np.array([wrist[k] for k in 'xyz']) * scale).tolist(),
                      wrist_rotation=rotation.tolist(), space=hand['space'])
    except (ValueError, KeyError, TypeError, StopIteration) as error:
        result.update(valid=False, reason=str(error))
    return result


async def mocap_loop(args, stop):
    import zmq
    import zmq.asyncio
    from modules.mocap.fzmotion import decode_frame, frame_type

    frame_type()
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.CONFLATE, 1)
    socket.setsockopt(zmq.SUBSCRIBE, b'')
    socket.connect(f'tcp://{args.mocap_host}:{args.mocap_port}')
    emit('status', dict(mocap='等待 FZMotion TCP 数据', glove='等待 BLE'))
    previous = None
    try:
        while not stop.is_set():
            try:
                packet = await asyncio.wait_for(socket.recv(), timeout=.5)
            except asyncio.TimeoutError:
                continue
            received = time.monotonic_ns()
            try:
                frame = decode_frame(packet)
                if frame['frame_number'] == previous:
                    continue
                previous = frame['frame_number']
                emit('mocap', normalize_frame(frame, args), received)
            except (ValueError, KeyError, TypeError) as error:
                # A new bad observation invalidates the previous hand immediately.
                emit('mocap', dict(valid=False, reason=str(error), rigid_bodies=[], assets=[]), received)
    finally:
        socket.close()
        context.term()


async def glove_loop(args, stop):
    from modules.glove.receiver import GloveReceiverMixin
    from modules.glove.protocol import NOTIFY_UUID

    class Receiver(GloveReceiverMixin):
        def __init__(self):
            self.stop, self.states = stop, {}
            self.args = SimpleNamespace(address=args.address, name=args.name, uuid=args.uuid or NOTIFY_UUID)

        def emit(self, sample):
            # Stamp at BLE receipt, retaining all validated channels.
            emit('glove', sample.data, sample.received_monotonic_ns)

    receiver = Receiver()
    task = asyncio.create_task(receiver.glove())
    try:
        while not stop.is_set():
            if task.done():
                task.result()
            emit('status', dict(glove=receiver.states.get('glove', '启动中')))
            await asyncio.sleep(.5)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def replay_session(args, stop):
    """Exercise the same adapter using recorded raw samples at original pace."""
    import heapq

    def records(path, kind):
        if not path.is_file():
            return
        with path.open() as stream:
            for line in stream:
                sample = json.loads(line)
                sample = sample.get(kind, sample)
                yield int(sample['received_monotonic_ns']), kind, sample['data']

    streams = [records(args.session / 'mocap_raw.jsonl', 'mocap')]
    if not args.no_glove:
        streams.append(records(args.session / 'glove_raw.jsonl', 'glove'))
    origin, started = None, time.monotonic_ns()
    for stamp, kind, data in heapq.merge(*streams, key=lambda row: row[0]):
        if stop.is_set():
            break
        if origin is None:
            origin = stamp
        due = started + int((stamp - origin) / args.replay_speed)
        await asyncio.sleep(max(0., (due - time.monotonic_ns()) / 1e9))
        emit(kind, normalize_frame(data, args) if kind == 'mocap' else data, time.monotonic_ns())
    emit('status', dict(finished=True, mocap='录制输入已结束'))


async def run(args):
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    if args.session:
        await replay_session(args, stop)
        return
    tasks = [asyncio.create_task(mocap_loop(args, stop))]
    if not args.no_glove:
        tasks.append(asyncio.create_task(glove_loop(args, stop)))
    waiter = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait([waiter, *tasks], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if task is not waiter:
                task.result()
    finally:
        stop.set()
        for task in [waiter, *tasks]:
            task.cancel()
        await asyncio.gather(waiter, *tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hand-data-root', type=Path, required=True)
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--mocap-port', type=int, default=6868)
    parser.add_argument('--name', default='TG181R')
    parser.add_argument('--address')
    parser.add_argument('--uuid')
    parser.add_argument('--no-glove', action='store_true')
    parser.add_argument('--hand-name', default='RightHandSys0')
    parser.add_argument('--unit', choices=('mm', 'cm', 'm'), default='mm')
    parser.add_argument('--skeleton-space', choices=('local', 'world'), default='local')
    parser.add_argument('--session', type=Path)
    parser.add_argument('--replay-speed', type=float, default=1.)
    args = parser.parse_args()
    if not (args.hand_data_root / 'modules/mocap/fzmotion.py').is_file():
        parser.error('--hand-data-root 不是包含 modules/mocap 的 Hand_data 工程')
    if not 0 < args.replay_speed < float('inf'):
        parser.error('--replay-speed 必须为有限正数')
    # Isolate the external modules package in this process, before importing it.
    sys.path.insert(0, str(args.hand_data_root.resolve()))
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        asyncio.run(run(args))
    except (OSError, ImportError, ValueError) as error:
        emit('status', dict(error=str(error)))
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
