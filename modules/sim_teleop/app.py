"""CLI, viewer and session recording for simulation-only teleoperation."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import threading
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import DEFAULT_BASE_ORIGIN_MOCAP, TeleopController, pose_matrix
from .scene import DEFAULT_STL, DEFAULT_URDF, ROOT, FINGERS, UNIT_TO_M, build_scene
from .streams import DEFAULT_RIGID_NAME, LatestFrames, SubprocessSource, validate_adc

HAND_DATA = Path.home() / '文档/Hand_Motion/Hand_data'
CAPTURE_PYTHON = Path.home() / '文档/Hand_Motion/.venvs/capture/bin/python'


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_json_default)


class SessionLog:
    def __init__(self, path, args, scene):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(created_local=datetime.now().isoformat(), mode='demo' if args.demo else 'session' if args.session else 'live',
                             options=vars(args), cube_dimensions_m=2*scene.cube_halfsize,
                             tactile_region_definition='whole distal mesh bounds; uncalibrated; see pads.json',
                             glove_unit='raw ADC', virtual_touch_unit='N',
                             hand_self_collision=False, robot_gravity_compensation=True,
                             physics_parameters='initial simulation parameters, not hardware identified', status='running')
        self.states = (self.path / 'state.jsonl').open('x', encoding='utf-8')
        self.inputs = (self.path / 'input.jsonl').open('x', encoding='utf-8')
        scene.save(self.path / 'scene.xml')
        (self.path / 'pads.json').write_text(dump(scene.pads) + '\n', encoding='utf-8')
        self.write_metadata()

    def write_metadata(self):
        (self.path / 'metadata.json').write_text(dump(self.metadata) + '\n', encoding='utf-8')

    def close(self, status):
        self.states.close()
        self.inputs.close()
        self.metadata['status'] = status
        self.write_metadata()


class DemoSource:
    """Explicit synthetic motion/ADC for device-free plumbing checks only."""
    def __init__(self, controller):
        self.frames = LatestFrames(required_rigid=controller.rigid_name)
        self.controller = controller
        self.origin = None
        self.home = controller.scene.initial_ctrl.copy()
        k = controller.kin.evaluate(self.home)
        self.cube = controller.scene.data.body('cube').xpos.copy()
        self.root = pose_matrix(k['wrist'], k['wrist_rotation'])
        self.update(0.)

    def update(self, elapsed):
        c = self.controller
        q = self.home.copy()
        for i, name in enumerate(c.scene.control_names):
            if i >= 6 and not name.endswith('_joint_1'):
                q[i] += .25 * (1 - np.cos(elapsed * 1.5))
        q = np.clip(q, *c.kin.bounds)
        points = c.robot_points(q)
        k = c.kin.evaluate(q)
        stamp = time.monotonic_ns()
        inverse_r = c.fixed_world_from_mocap[:3, :3].T
        inverse_t = -inverse_r @ c.fixed_world_from_mocap[:3, 3]
        p = (inverse_r @ self.cube + inverse_t) / UNIT_TO_M[c.unit]
        cube_q = Rotation.from_matrix(inverse_r).as_quat()
        body = dict(name=c.rigid_name, id=3, is_tracked=True, x=p[0], y=p[1], z=p[2],
                    qx=cube_q[0], qy=cube_q[1], qz=cube_q[2], qw=cube_q[3])
        self.frames.put(dict(kind='mocap', received_ns=stamp,
                             data=dict(valid=True, frame_number=int(elapsed * 60), points=points.tolist(),
                                       wrist_position=(inverse_r @ k['wrist'] + inverse_t).tolist(),
                                       wrist_rotation=(inverse_r @ k['wrist_rotation']).tolist(),
                                       rigid_bodies=[body], assets=[dict(name='DEMO', type=1, id=1)])))
        self.frames.put(dict(kind='glove', received_ns=stamp,
                             data=dict(adc=(np.arange(45) + int(100 * (1 - np.cos(elapsed)))).tolist(), synthetic=True)))


def source_command(args):
    cmd = [args.capture_python, '-u', Path(__file__).with_name('capture_worker.py'),
           '--hand-data-root', args.hand_data_root, '--mocap-host', args.mocap_host,
           '--mocap-port', args.mocap_port, '--name', args.name, '--hand-name', args.hand_name,
           '--unit', args.unit, '--skeleton-space', args.skeleton_space]
    for flag, value in (('--address', args.address), ('--uuid', args.uuid), ('--session', args.session)):
        if value:
            cmd.extend([flag, value])
    if args.no_glove:
        cmd.append('--no-glove')
    cmd.extend(['--replay-speed', args.replay_speed])
    return cmd


def inspect_sources(args):
    with SubprocessSource(source_command(args)) as source:
        started, last = time.monotonic(), 0.
        while time.monotonic() - started < (args.duration or 10.):
            now = time.monotonic()
            if now - last >= .5:
                last = now
                mocap = source.frames.get('mocap', max_age=args.max_age)
                glove = source.frames.get('glove', max_age=args.max_age)
                status = source.frames.get('status', max_age=5.)
                summary = ({k: mocap['data'].get(k) for k in ('frame_number', 'valid', 'reason', 'assets', 'rigid_bodies')}
                           if mocap else 'WAITING/STALE')
                print(dump(dict(mocap=summary,
                                glove=dict(channels=len(glove['data']['adc']),
                                           mean_adc=validate_adc(glove['data']['adc']).mean(axis=1)) if glove else 'WAITING/STALE',
                                status=status['data'] if status else None)), flush=True)
            if source.process.poll() is not None:
                source.thread.join(timeout=1)
                return source.process.returncode
            time.sleep(.02)
    return 0


def _viewer_text(window, controller, glove, mocap, elapsed, demo):
    forces = controller.scene.forces()
    state = controller.reason if controller.reason.isascii() else 'PAUSED: see terminal'
    if mocap is None:
        state = 'WAITING FOR MOCAP - check FZMotion transmission'
    elif not mocap['data'].get('valid'):
        state = 'INVALID HAND - check asset / tracking; see terminal'
    left = ['DEMO (synthetic input)' if demo else 'LIVE / recorded source', 'Space: engage/pause | R: reset | V: view',
            'State', 'Mocap', 'BLE glove', 'Coordinates', 'Base in mocap (m)', 'Simulation time', 'IK time / wrist error']
    right = ['', '', state,
             'VALID (Space to engage)' if mocap and mocap['data'].get('valid') else 'NO VALID MOCAP INPUT',
             'LIVE ADC' if glove else 'WAITING / STALE (no invented zeros)',
             f'Base (0, 0, 0); sim Z-up; mocap {controller.mocap_up.upper()}-up',
             '(' + ', '.join(f'{value:.3f}' for value in controller.base_origin_mocap) + ')',
             f'{controller.scene.data.time:.2f} s | wall {elapsed:.2f} s',
             f'{controller.diagnostics.get("solve_ms", 0):.1f} ms / {controller.diagnostics.get("wrist_error_mm", 0):.1f} mm']
    for f in FINGERS:
        left.append(f'{f} virtual normal force')
        right.append(f'{forces[f]:.2f} N')
    labels, readings = ['Glove: raw ADC (not N)'], ['']
    adc = validate_adc(glove['data']['adc']) if glove else None
    for i, f in enumerate(FINGERS):
        labels.append(f)
        readings.append(' / '.join(str(int(v)) for v in adc[i]) if adc is not None else '--')
    # set_texts replaces the overlay list, so send both panels together.
    window.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                       '\n'.join(left), '\n'.join(right)),
                      (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                       '\n'.join(labels), '\n'.join(readings))])


def set_camera(camera, scene, full=True):
    wrist = scene.data.body('right_base_link').xpos
    camera.lookat[:] = (wrist / 2 + [-.06, 0., .02]) if full else wrist + [-.05, 0., -.03]
    camera.distance, camera.azimuth, camera.elevation = (1.65 if full else .85), 135, -20


def draw_base_axes(scene):
    scene.ngeom = 0
    for i, (name, rgba) in enumerate(zip(('X', 'Y', 'Z'), ([1., .15, .15, 1.], [.15, 1., .15, 1.], [.15, .4, 1., 1.]))):
        if scene.ngeom >= scene.maxgeom:
            break
        end = np.eye(3)[i] * .3
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(rgba))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .005, np.zeros(3), end)
        geom.label = name
        scene.ngeom += 1


@contextmanager
def managed_window(launcher, *args, **kwargs):
    """Keep model/data alive until passive viewer's render thread has exited."""
    before = set(threading.enumerate())
    window = launcher(*args, **kwargs)
    # launch_passive starts a daemon renderer and only close() requests exit.
    # Other application threads are started before this synchronous launch.
    graphics_threads = [thread for thread in threading.enumerate() if thread not in before]
    try:
        yield window
    finally:
        window.close()
        for thread in graphics_threads:
            thread.join(timeout=5.)
        if any(thread.is_alive() for thread in graphics_threads):
            raise RuntimeError('MuJoCo 图形线程未能在 5 秒内结束')


def run_simulation(args):
    pads = json.loads(args.pads.read_text()) if args.pads else None
    scene = build_scene(args.stl, urdf=args.model, mass=args.mass, stl_unit=args.stl_unit, pads=pads)
    offset = pose_matrix(args.rigid_to_cube[:3], Rotation.from_euler('xyz', args.rigid_to_cube[3:], degrees=True).as_matrix())
    c = TeleopController(scene, rigid_name=args.rigid_name, unit=args.unit, rigid_to_cube=offset,
                         hand_scale=args.hand_scale, max_age=args.max_age,
                         max_nfev=args.max_nfev, fixed_arm=args.fixed_arm,
                         alignment=args.alignment, mocap_up=args.mocap_up,
                         base_origin_mocap=args.base_origin_mocap)
    output = args.output or ROOT / 'workflow/output/rm65_gaia/sim_teleop' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    log = SessionLog(output, args, scene)
    print(f'仿真记录：{log.path}\n空格接管/暂停，R 重置，V 全景/手部切换；橙色为动捕参考，蓝色为物理方块。\n'
          f'基座仿真坐标=(0,0,0)，动捕原点偏移(m)={args.base_origin_mocap}，动捕 {args.mocap_up.upper()} 向上，对齐={args.alignment}。', flush=True)
    keys = SimpleQueue()
    status = 'complete'
    try:
        with ExitStack() as stack:
            source = DemoSource(c) if args.demo else stack.enter_context(SubprocessSource(
                source_command(args), required_rigid=args.rigid_name,
                on_message=lambda message: log.inputs.write(dump(message) + '\n')))
            window = None
            full_view = True
            if not args.headless:
                from mujoco import viewer
                window = stack.enter_context(managed_window(viewer.launch_passive, scene.model, scene.data, key_callback=keys.put))
                set_camera(window.cam, scene, full_view)
                window.opt.geomgroup[0] = 0  # collision meshes; visual meshes are group 1
                window.opt.sitegroup[3] = 0  # enable to inspect uncalibrated sensing volumes
            started = previous = time.monotonic()
            last_solve = last_print = 0.
            last_logged = {}
            auto_attempted = False
            old_reason = None
            step_budget = 0.
            while window is None or window.is_running():
                now, stamp = time.monotonic(), time.monotonic_ns()
                elapsed = now - started
                if args.duration and elapsed >= args.duration:
                    break
                if args.demo:
                    source.update(elapsed)
                    stamp = time.monotonic_ns()
                mocap = source.frames.get('mocap', max_age=args.max_age)
                glove = source.frames.get('glove', max_age=args.max_age)
                stamp = time.monotonic_ns()
                for message in (mocap, glove):
                    if args.demo and message and last_logged.get(message['kind']) != message['received_ns']:
                        log.inputs.write(dump(message) + '\n')
                        last_logged[message['kind']] = message['received_ns']
                with window.lock() if window else nullcontext():
                    if (args.demo or args.auto_engage) and not auto_attempted and mocap and mocap['data'].get('valid'):
                        try:
                            c.engage(mocap, now_ns=stamp)
                            auto_attempted = True
                        except (ValueError, KeyError) as error:
                            c.pause(str(error))
                    while True:
                        try:
                            key = keys.get_nowait()
                        except Empty:
                            break
                        if key == 32:
                            if c.running:
                                c.pause()
                            else:
                                try:
                                    c.engage(mocap, now_ns=stamp)
                                except (ValueError, KeyError, TypeError) as error:
                                    c.pause(str(error))
                        elif key in (82, 114):
                            c.reset()
                        elif key in (86, 118) and window:
                            full_view = not full_view
                            set_camera(window.cam, scene, full_view)
                    # Validate freshness every viewer tick, solve at the requested IK rate.
                    c.check_stream(source.frames)
                    if c.running and now - last_solve >= 1 / args.ik_hz:
                        c.update(mocap, now_ns=stamp)
                        last_solve = now
                    if c.running:
                        step_budget += min(now - previous, .05)
                        while step_budget >= scene.model.opt.timestep:
                            scene.step(c.command(scene.model.opt.timestep))
                            step_budget -= scene.model.opt.timestep
                    else:
                        step_budget = 0.
                    if not np.isfinite(scene.data.qpos).all() or not np.isfinite(scene.data.qvel).all():
                        raise RuntimeError('MuJoCo 状态出现非有限值，仿真已终止')
                    for warning in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                    mujoco.mjtWarning.mjWARN_BADQACC):
                        if scene.data.warning[warning].number:
                            raise RuntimeError('MuJoCo 报告数值不稳定；请检查惯量、接触和驱动参数')
                    if window:
                        draw_base_axes(window.user_scn)
                    state = dict(received_ns=stamp, wall_time_s=elapsed, sim_time_s=float(scene.data.time),
                                 running=c.running, reason=c.reason, qpos=scene.data.qpos.copy(),
                                 commanded=c.commanded.copy(), desired=c.desired.copy(),
                                 cube_position=scene.data.body('cube').xpos.copy(),
                                 reference_position=scene.data.mocap_pos[0].copy(), virtual_force_N=scene.forces(),
                                 glove_adc=glove['data']['adc'] if glove else None,
                                 mocap_received_ns=mocap['received_ns'] if mocap else None,
                                 glove_received_ns=glove['received_ns'] if glove else None,
                                 min_contact_distance_m=float(min((con.dist for con in scene.data.contact), default=0.)),
                                 diagnostics=c.diagnostics)
                    log.states.write(dump(state) + '\n')
                if window:
                    _viewer_text(window, c, glove, mocap, elapsed, args.demo)
                    window.sync()
                if old_reason != c.reason or now - last_print >= 1.:
                    print(f'{c.reason} | t={scene.data.time:.2f}s | force N={np.round(list(scene.forces().values()), 2)}'
                          f' | ADC={np.round(validate_adc(glove["data"]["adc"]).mean(axis=1), 1) if glove else "missing"}'
                          f' | mocap={"valid" if mocap and mocap["data"].get("valid") else mocap["data"].get("reason", "invalid") if mocap else "NO FRAMES - enable FZMotion SDK transmission"}', flush=True)
                    last_print, old_reason = now, c.reason
                if not args.demo and source.reader_error is not None:
                    raise RuntimeError(f'采集记录失败：{source.reader_error}')
                if not args.demo and source.process.poll() is not None:
                    source.thread.join(timeout=1)
                    if source.process.returncode:
                        raise RuntimeError(f'采集子进程退出：{source.process.returncode}；检查终端错误')
                    break
                previous = now
                time.sleep(max(0., 1/60 - (time.monotonic() - now)))
            if args.snapshot:
                from PIL import Image
                with mujoco.Renderer(scene.model, height=720, width=960) as renderer:
                    camera = mujoco.MjvCamera()
                    set_camera(camera, scene, full_view)
                    option = mujoco.MjvOption()
                    option.geomgroup[0] = 0
                    option.sitegroup[3] = 0
                    renderer.update_scene(scene.data, camera=camera, scene_option=option)
                    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(renderer.render()).save(args.snapshot)
            log.metadata['sim_time_s'] = float(scene.data.time)
            log.metadata['diagnostics'] = c.diagnostics
    except KeyboardInterrupt:
        status = 'interrupted'
    except BaseException as error:
        status = 'failed'
        log.metadata['error'] = str(error)
        raise
    finally:
        log.close(status)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', action='store_true', help='无设备合成输入演示，不代表抓取已验证')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--inspect', action='store_true', help='只列出动捕资产和 BLE 数据，不创建仿真窗口')
    p.add_argument('--auto-engage', action='store_true', help='首个有效手/刚体帧自动接管一次；丢失后不自动恢复')
    p.add_argument('--duration', type=float, default=0., help='墙钟秒数；0 表示直到关闭窗口或 Ctrl+C')
    p.add_argument('--model', type=Path, default=DEFAULT_URDF)
    p.add_argument('--stl', type=Path, default=DEFAULT_STL)
    p.add_argument('--stl-unit', choices=UNIT_TO_M, default='mm')
    p.add_argument('--mass', type=float, default=.1, help='打印件质量 kg，默认值待实测替换')
    p.add_argument('--pads', type=Path, help='五指 pos/size/quat JSON，参见运行目录 pads.json')
    p.add_argument('--unit', choices=UNIT_TO_M, default='mm', help='动捕位置单位')
    p.add_argument('--mocap-up', choices=('y', 'z'), default='y', help='动捕向上轴；仿真始终 Z 向上')
    p.add_argument('--base-origin-mocap', nargs=3, type=float, default=list(DEFAULT_BASE_ORIGIN_MOCAP), metavar=('X', 'Y', 'Z'),
                   help='基座在动捕世界中的位置(m)，当前默认 X=.10、Y=0、Z=.60')
    p.add_argument('--alignment', choices=('world', 'hand'), default='world',
                   help='world 使用固定世界坐标；hand 使用首次手掌相对对齐')
    p.add_argument('--rigid-name', default=DEFAULT_RIGID_NAME, help='方块刚体名称，匹配时忽略大小写')
    p.add_argument('--hand-name', default='RightHandSys0')
    p.add_argument('--skeleton-space', choices=('local', 'world'), default='local')
    p.add_argument('--rigid-to-cube', nargs=6, type=float, default=[0.]*6,
                   metavar=('X', 'Y', 'Z', 'RX', 'RY', 'RZ'), help='方块中心坐标系在动捕刚体系中的 XYZ(m)、RPY(deg)')
    p.add_argument('--hand-scale', type=float, default=1.)
    p.add_argument('--fixed-arm', action='store_true', help='固定机械臂目标，只求解手指')
    p.add_argument('--ik-hz', type=float, default=30.)
    p.add_argument('--max-nfev', type=int, default=12)
    p.add_argument('--max-age', type=float, default=.3, help='接收数据有效期 s；两路状态分别判断')
    p.add_argument('--hand-data-root', type=Path, default=HAND_DATA)
    p.add_argument('--capture-python', type=Path, default=CAPTURE_PYTHON)
    p.add_argument('--mocap-host', default='169.254.51.77')
    p.add_argument('--mocap-port', type=int, default=6868)
    p.add_argument('--name', default='TG181R', help='BLE 手套广播名')
    p.add_argument('--address', help='优先使用指定 BLE 地址')
    p.add_argument('--uuid', help='覆盖通知特征 UUID')
    p.add_argument('--no-glove', action='store_true', help='明确关闭 BLE，仍可使用动捕')
    p.add_argument('--session', type=Path, help='使用已有 mocap_raw/glove_raw JSONL 替代现场采集')
    p.add_argument('--replay-speed', type=float, default=1.)
    p.add_argument('--output', type=Path, help='新建记录目录，不覆盖已有目录')
    p.add_argument('--snapshot', type=Path, help='退出前导出 PNG；无桌面时可配 MUJOCO_GL=egl')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration < 0:
        p.error('--duration 必须为有限非负数')
    for name in ('mass', 'hand_scale', 'ik_hz', 'max_age', 'replay_speed'):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f'--{name.replace("_", "-")} 必须为有限正数')
    if args.max_nfev < 1 or not 1 <= args.mocap_port <= 65535 or not np.isfinite(args.rigid_to_cube).all():
        p.error('求解次数、端口或刚体偏移无效')
    if not np.isfinite(args.base_origin_mocap).all():
        p.error('基座原点需要三个有限坐标(m)')
    if args.demo and (args.inspect or args.session):
        p.error('--demo 不与 --inspect/--session 同时使用')
    try:
        return inspect_sources(args) if args.inspect else run_simulation(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        p.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
