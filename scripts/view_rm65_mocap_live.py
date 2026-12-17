"""在 MuJoCo 中实时查看 RM65 关节反馈和已转换到基座坐标系的动捕点。"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
from threading import Thread
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / 'workflow/output/calibration/base_heading'
MODEL = ROOT / 'workflow/output/assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf'
CAPTURE_PYTHON = Path.home() / '文档/Hand_Motion/.venvs/capture/bin/python'
UNIT_TO_M = {'mm': .001, 'cm': .01, 'm': 1.}
STALE_SECONDS = .75


def load_calibration(path):
    result = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(result, dict) or result.get('data_source') != 'hardware'
            or result.get('transform_translation_unit') != 'm'):
        raise ValueError(f'{path} 需要是实测标定导出的 JSON，矩阵平移单位为 m')
    try:
        transform = np.asarray(result['T_base_mocap'], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{path} 缺少有效的 T_base_mocap') from error
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError(f'{path} 中的 T_base_mocap 不是有效的齐次矩阵')
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError(f'{path} 中的 T_base_mocap 旋转无效')
    return transform, result


def latest_calibration(directory=CALIBRATION_DIR, *additional_dirs):
    directories = (directory, *additional_dirs)
    valid = []
    for path in (p for folder in directories for p in folder.glob('*/base_pose_calibration_*.json')):
        try:
            _, result = load_calibration(path)
            stamp = datetime.fromisoformat(result['created_utc'].replace('Z', '+00:00'))
            if stamp.tzinfo is not None:
                valid.append((stamp, path))
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            continue
    if not valid:
        raise ValueError(f'{"、".join(map(str, directories))} 中未找到实测六维标定。请先运行 Notebook 的实测保存单元。')
    return max(valid)[1]


def marker_positions(frame, transform, scale, selected):
    positions = []
    for identity, x, y, z in frame:
        if selected and identity not in selected:
            continue
        point = np.array([x, y, z], dtype=float) * scale
        if np.isfinite(point).all():
            positions.append((identity, transform[:3, :3] @ point + transform[:3, 3]))
    return positions


def fresh_payload(sample, now, max_age=STALE_SECONDS):
    return sample[1] if sample is not None and 0 <= now-sample[0] <= max_age else None


def emit(payload, stamp):
    print(json.dumps([stamp, payload], separators=(',', ':'), allow_nan=False), flush=True)


def stream_device(args):
    """Run either reader in its existing Python environment."""
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.worker == 'arm':
        sys.path.insert(0, str(ROOT))
        from modules.robot_arm import RealManRobotArm

        robot = RealManRobotArm(args.robot_host, port=args.robot_port, model=args.robot_model, read_only=True)
        try:
            robot.connect()
            while running:
                requested_at = time.monotonic()
                emit(robot.get_joint(), requested_at)
                time.sleep(.04)
        finally:
            robot.disconnect()
        return

    import zmq
    from base_mount_mocap import DEFAULT_SCHEMA, decode_packet, load_frame_type

    schema = load_frame_type(args.schema or DEFAULT_SCHEMA)
    with zmq.Context() as context, context.socket(zmq.SUB) as listener:
        listener.setsockopt(zmq.LINGER, 0)
        listener.setsockopt(zmq.CONFLATE, 1)
        listener.setsockopt(zmq.SUBSCRIBE, b'')
        listener.connect(f'tcp://{args.mocap_host}:{args.mocap_port}')
        previous = None
        while running:
            if not listener.poll(100):
                continue
            packet = listener.recv()
            received_at = time.monotonic()
            try:
                frame = decode_packet(packet, schema)
            except ValueError:
                continue
            if frame['frame_number'] == previous:
                continue
            previous = frame['frame_number']
            markers = [[m['id'], m['x'], m['y'], m['z']] for m in frame['markers']
                       if all(math.isfinite(m[axis]) for axis in 'xyz')]
            if args.worker == 'mocap-scene':
                keys = ('id', 'name', 'is_tracked', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')
                bodies = [{key: body[key] for key in keys} for body in frame['rigid_bodies']
                          if all(math.isfinite(body[key]) for key in keys[3:])]
                emit(dict(markers=markers, rigid_bodies=bodies), received_at)
            else:
                emit(markers, received_at)
            time.sleep(.02)


class DeviceReader:
    """Keep only the latest message from a reader subprocess."""

    def __init__(self, interpreter, worker, options):
        self.command = [interpreter, str(Path(__file__).resolve()), '--worker', worker, *options]
        self.latest = None

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True)
        self.thread = Thread(target=self.receive, daemon=True)
        self.thread.start()
        return self

    def receive(self):
        for line in self.process.stdout:
            try:
                stamp, payload = json.loads(line)
            except (ValueError, TypeError):
                continue  # The robot SDK may print version/status text on stdout.
            if isinstance(stamp, (float, int)) and isinstance(payload, (list, dict)):
                self.latest = (stamp, payload)

    def status(self, now):
        exit_code = self.process.poll()
        if exit_code is not None:
            return f'READER EXITED ({exit_code})'
        if self.latest is None:
            return 'WAITING'
        return 'LIVE' if fresh_payload(self.latest, now) is not None else 'STALE'

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join()
        self.process.stdout.close()


def draw_markers(mujoco, scene, markers, highlight=None):
    scene.ngeom = 0
    for identity, position in markers:
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        rgba = [.98, .7, .12, 1] if identity == highlight else [.1, .85, .95, 1]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .007),
                            position, np.eye(3).ravel(), np.array(rgba, dtype=np.float32))
        geom.label = str(identity)
        scene.ngeom += 1


def set_arm_pose(mujoco, model, data, addresses, angles):
    angles = np.asarray(angles, dtype=float)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError('机械臂反馈应包含六个有限的弧度值')
    data.qpos[addresses] = angles
    mujoco.mj_forward(model, data)


def demo_points(data):
    return [(107449, data.body('plate_1_2').xpos.copy() + data.body('plate_1_2').xmat.reshape(3, 3)
             @ [-.0225, .005, -.11]), (107001, np.array([-.38, .18, .12])), (107022, np.array([-.42, .1, .17]))]


def view(args):
    if args.demo:
        if args.calibration is not None:
            raise ValueError('--demo 和 --calibration 请分别使用')
        source_name = 'DEMO'
        highlight = 107449
    else:
        path = args.calibration or latest_calibration()
        transform, record = load_calibration(path)
        source_name = 'LIVE'
        highlight = record.get('marker_id', 107449)
        unit = args.unit or record.get('samples', {}).get('P001', {}).get('input_unit', 'mm')
        if unit not in UNIT_TO_M:
            raise ValueError('标定文件的动捕单位无效，请用 --unit 明确指定')
        scale = UNIT_TO_M[unit]
        print(f'标定文件 {path.resolve()}\n动捕输入单位 {unit}', flush=True)

    import mujoco
    import mujoco.viewer

    selected = set(args.marker_id or [])
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    data = mujoco.MjData(model)
    addresses = [model.joint(f'joint{i}').qposadr[0] for i in range(1, 7)]
    mujoco.mj_forward(model, data)
    with ExitStack() as stack:
        if not args.demo:
            mocap_options = ['--mocap-host', args.mocap_host, '--mocap-port', str(args.mocap_port)]
            if args.schema:
                mocap_options.extend(['--schema', str(args.schema)])
            mocap = stack.enter_context(DeviceReader(str(args.capture_python), 'mocap', mocap_options))
            robot = stack.enter_context(DeviceReader(sys.executable, 'arm', [
                '--robot-host', args.robot_host, '--robot-port', str(args.robot_port), '--robot-model', args.robot_model]))
        window = stack.enter_context(mujoco.viewer.launch_passive(model, data))
        with window.lock():
            window.cam.lookat[:] = [-.23, 0, .31]
            window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.3, 125, -18
            window.opt.geomgroup[0] = 0
        started = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            with window.lock():
                if args.demo:
                    angles = [.28*np.sin(now-started), .1, .97, 0., .62, 0.]
                    set_arm_pose(mujoco, model, data, addresses, angles)
                    markers = [(identity, point) for identity, point in demo_points(data)
                               if not selected or identity in selected]
                    arm_status = mocap_status = 'SIMULATED'
                else:
                    angles = fresh_payload(robot.latest, now)
                    if angles is not None:
                        set_arm_pose(mujoco, model, data, addresses, angles)
                    frame = fresh_payload(mocap.latest, now)
                    markers = marker_positions(frame or [], transform, scale, selected)
                    arm_status, mocap_status = robot.status(now), mocap.status(now)
                draw_markers(mujoco, window.user_scn, markers, highlight)
            window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, None,
                              f'{source_name}\nRM65 joints\nMocap markers',
                              f'Base frame (m)\n{arm_status}\n{mocap_status} ({len(markers)})'))
            window.sync()
            time.sleep(.025)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='以模拟数据演示叠加效果')
    parser.add_argument('--calibration', type=Path, help='实测标定 JSON，默认自动选择最新结果')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--robot-host', default='192.168.1.19')
    parser.add_argument('--robot-port', type=int, default=8080)
    parser.add_argument('--robot-model', default='RM65-B')
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--mocap-port', type=int, default=6868)
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--capture-python', type=Path, default=CAPTURE_PYTHON)
    parser.add_argument('--unit', choices=UNIT_TO_M, help='原始动捕单位，默认读取标定记录')
    parser.add_argument('--marker-id', type=int, action='append', help='仅显示指定 ID，可多次使用')
    parser.add_argument('--worker', choices=('arm', 'mocap', 'mocap-scene'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.robot_port <= 65535 or not 1 <= args.mocap_port <= 65535:
        parser.error('端口须在 1–65535 范围内')
    try:
        if args.worker:
            stream_device(args)
        else:
            view(args)
    except (OSError, ImportError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
