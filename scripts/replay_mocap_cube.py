"""Export and view an offline 50 mm cube recording; never opens robot devices."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.mocap_cube import CubeTrajectory, load_recording, reconstruct, sample_trajectory

SESSION = '20261205_221830_136578913'
DEFAULT_SESSION = Path.home() / f'文档/Hand_Motion/Hand_data/output/combined/{SESSION}'
DEFAULT_OUTPUT = ROOT / 'workflow/output/rm65_gaia/cube_reconstruction' / SESSION
ARRAY_FIELDS = ('time_s', 'frame_numbers', 'cube_position_m', 'cube_rotation', 'markers_m')


def numbers(values):
    return ' '.join(format(float(v), '.15g') for v in np.ravel(values))


def scene_xml(trajectory):
    """Use a box equivalent to the supplied 12-triangle STL, with no mesh dependency."""
    c = trajectory.calibration
    root = ET.Element('mujoco', model='recorded_cube')
    ET.SubElement(root, 'compiler', angle='radian')
    ET.SubElement(root, 'option', gravity='0 0 0', timestep='.002')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='960')
    ET.SubElement(visual, 'map', znear='.005', zfar='10')
    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'texture', name='grid', type='2d', builtin='checker',
                  rgb1='.17 .20 .24', rgb2='.20 .23 .28', width='256', height='256')
    ET.SubElement(asset, 'material', name='floor_mat', texture='grid', texrepeat='8 8',
                  reflectance='.03')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -.5 1.5', dir='0 .3 -1', diffuse='.8 .8 .8')
    ET.SubElement(world, 'light', pos='-.5 .5 1', dir='.5 -.5 -1', diffuse='.4 .4 .4', castshadow='false')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='1 1 .01',
                  material='floor_mat', contype='0', conaffinity='0')
    p, r = trajectory.cube_position_m[0], trajectory.cube_rotation[0]
    half = c['side_m']/2
    # This surface only provides first-frame spatial context; it is not a measured table.
    bottom = p[2] - np.abs(r[2]) @ np.full(3, half)
    if bottom > .012:
        ET.SubElement(world, 'geom', name='reference_support', type='box',
                      pos=numbers([p[0],p[1],bottom-.006]), size='.075 .075 .006',
                      rgba='.28 .31 .36 1', contype='0', conaffinity='0')
    quat = Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
    body = ET.SubElement(world, 'body', name='cube', mocap='true', pos=numbers(p), quat=numbers(quat))
    ET.SubElement(body, 'geom', name='cube_surface', type='box', size=numbers([half]*3),
                  rgba='.92 .91 .84 1', contype='0', conaffinity='0')
    for identity, point in zip(c['marker_ids'], c['model_markers_cube_m']):
        ET.SubElement(body, 'geom', name=f'ball_{identity}', type='sphere', pos=numbers(point),
                      size=str(c['ball_radius_m']), rgba='.48 .51 .55 1',
                      contype='0', conaffinity='0')
    for identity, point in zip(c['marker_ids'], trajectory.markers_m[0]):
        measured = ET.SubElement(world, 'body', name=f'measured_{identity}', mocap='true', pos=numbers(point))
        for axis in range(3):
            offset = np.eye(3)[axis]*.0045
            ET.SubElement(measured, 'geom', type='capsule', fromto=numbers(np.r_[-offset, offset]),
                          size='.00018', rgba='.05 .9 1 1', group='2',
                          contype='0', conaffinity='0')
    ET.indent(root)
    return ET.tostring(root, encoding='unicode')


def apply_sample(model, data, trajectory, time_s):
    import mujoco
    sample = sample_trajectory(trajectory, time_s)
    identity = model.body('cube').mocapid[0]
    data.mocap_pos[identity] = sample.position_m
    data.mocap_quat[identity] = Rotation.from_matrix(sample.rotation).as_quat()[[3,0,1,2]]
    for name, point in zip(trajectory.calibration['marker_ids'], sample.markers_m):
        identity = model.body(f'measured_{name}').mocapid[0]
        data.mocap_pos[identity] = point
        data.mocap_quat[identity] = [1,0,0,0]
    data.time = float(np.clip(time_s, trajectory.time_s[0], trajectory.time_s[-1]))
    mujoco.mj_forward(model, data)


def export_recording(trajectory, output):
    import mujoco
    output = Path(output)
    xml = scene_xml(trajectory)
    mujoco.MjModel.from_xml_string(xml)  # Validate before creating the output directory.
    output.mkdir(parents=True, exist_ok=False)
    (output/'scene.xml').write_text(xml, encoding='utf-8')
    np.savez_compressed(output/'trajectory.npz', **{key:getattr(trajectory, key) for key in ARRAY_FIELDS})
    c = dict(trajectory.calibration)
    c['scene_sha256'] = hashlib.sha256((output/'scene.xml').read_bytes()).hexdigest()
    c['trajectory_sha256'] = hashlib.sha256((output/'trajectory.npz').read_bytes()).hexdigest()
    (output/'calibration.json').write_text(json.dumps(c, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def load_export(output):
    """Load a self-contained export, checking digests and trajectory geometry."""
    output = Path(output)
    c = json.loads((output/'calibration.json').read_text(encoding='utf-8'))
    for name in ('scene', 'trajectory'):
        path = output / ('scene.xml' if name == 'scene' else 'trajectory.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != c.get(name+'_sha256'):
            raise ValueError(f'{name} 校验和不一致')
    with np.load(output/'trajectory.npz', allow_pickle=False) as archive:
        values = {key:archive[key] for key in ARRAY_FIELDS}
    n = len(values['time_s'])
    shapes = dict(time_s=(n,), frame_numbers=(n,), cube_position_m=(n,3),
                  cube_rotation=(n,3,3), markers_m=(n,3,3))
    if (n < 2 or any(values[k].shape != shape or not np.isfinite(values[k]).all()
                     for k, shape in shapes.items()) or values['time_s'][0] != 0
            or np.any(np.diff(values['time_s']) <= 0) or c.get('frames') != n
            or not np.isclose(c.get('duration_s', -1), values['time_s'][-1])):
        raise ValueError('导出轨迹的形状、时间或帧数无效')
    r = values['cube_rotation']
    if (not np.allclose(r.transpose(0,2,1) @ r, np.eye(3), atol=1e-8, rtol=0)
            or not np.allclose(np.linalg.det(r), 1., atol=1e-8, rtol=0)):
        raise ValueError('导出轨迹包含无效旋转')
    return CubeTrajectory(**values, calibration=c)


@dataclass
class Playback:
    time_s: float = 0.
    speed: float = 1.
    paused: bool = False

    def advance(self, delta, duration):
        if not self.paused:
            self.time_s = (self.time_s + delta*self.speed) % duration

    def key(self, keycode):
        if keycode == 32:
            self.paused = not self.paused
        elif keycode == 82:
            self.time_s = 0.
        elif keycode in (43,61,334):
            self.speed = min(8., self.speed*2)
        elif keycode in (45,333):
            self.speed = max(.125, self.speed/2)


def camera_for(trajectory):
    import mujoco
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation, camera.distance = 125, -32, .24
    camera.lookat[:] = trajectory.cube_position_m[0]
    return camera


def render_previews(trajectory, output):
    """Render reproducible close-ups using a real MuJoCo offscreen context."""
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    output = Path(output)
    c = trajectory.calibration
    dimensions = f'Cube {c["side_m"]*1000:g} mm | Balls diameter {c["ball_radius_m"]*2000:g} mm'
    model = mujoco.MjModel.from_xml_path(str(output/'scene.xml'))
    data = mujoco.MjData(model)
    camera = camera_for(trajectory)
    relative = trajectory.cube_rotation @ trajectory.cube_rotation[0].T
    angles = Rotation.from_matrix(relative).magnitude()
    indices = [0, int(np.argmax(trajectory.cube_position_m[:,2])), int(np.argmax(angles)), len(angles)-1]
    captions = ['Start', 'Maximum height', 'Maximum rotation', 'End']
    sheet = Image.new('RGB', (1440, 1170), '#141c27')
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
    heading = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 26)
    draw = ImageDraw.Draw(sheet)
    draw.text((24,16), 'MuJoCo | measured cube motion', font=heading, fill='white')
    draw.text((24,54), dimensions+' | Cyan crosses: observed marker centres', font=font, fill='#a8e7ee')
    with mujoco.Renderer(model, height=480, width=720) as renderer:
        for panel, (index, caption) in enumerate(zip(indices, captions)):
            time_s = float(trajectory.time_s[index])
            apply_sample(model, data, trajectory, time_s)
            camera.lookat[:] = data.body('cube').xpos
            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render())
            frame.save(output/f'preview_{panel}.png')
            x, y = (panel % 2)*720, 98+(panel//2)*524
            sheet.paste(frame, (x,y))
            draw.text((x+18,y+488), f'{caption} | {time_s:.3f} s | frame {trajectory.frame_numbers[index]}',
                      font=font, fill='#e3ebf6')
    draw.text((24,1150), f'Equal edge insets assumed; adhesive height = {c["adhesive_height_m"]*1000:g} mm. Kinematic replay.',
              font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15), fill='#9dabbe')
    sheet.save(output/'preview.png')


def view(trajectory, output, *, quit_after=None):
    import mujoco
    import mujoco.viewer
    model = mujoco.MjModel.from_xml_path(str(Path(output)/'scene.xml'))
    data = mujoco.MjData(model)
    c = trajectory.calibration
    dimensions = f'Cube: {c["side_m"]*1000:g} mm | Balls: {c["ball_radius_m"]*2000:g} mm'
    apply_sample(model, data, trajectory, 0.)
    clock, lock = Playback(), threading.Lock()
    def key_callback(keycode):
        with lock:
            clock.key(keycode)
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                     show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = trajectory.cube_position_m[0]
            viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 125, -32, .32
        previous = started = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if quit_after is not None and now-started >= quit_after:
                break
            with lock:
                clock.advance(now-previous, trajectory.time_s[-1])
                moment, speed, paused = clock.time_s, clock.speed, clock.paused
            previous = now
            with viewer.lock():
                apply_sample(model, data, trajectory, moment)
                viewer.cam.lookat[:] = data.body('cube').xpos
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              f'{moment:06.2f} / {trajectory.time_s[-1]:.2f} s | {speed:g}x'
                              + (' | PAUSED' if paused else ''),
                              'Space: pause | R: restart | +/-: speed\nCyan: measured centres | '+dimensions))
            viewer.sync()
            time.sleep(.008)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--session', type=Path, default=DEFAULT_SESSION, help='原录制目录或 mocap_raw.jsonl')
    source.add_argument('--replay', type=Path, help='加载已有导出，默认打开交互窗口')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='新导出目录，拒绝覆盖')
    parser.add_argument('--unit', choices=('mm','cm','m'), default='mm')
    parser.add_argument('--side-mm', type=float, default=50.)
    parser.add_argument('--ball-diameter-mm', type=float, default=5.)
    parser.add_argument('--adhesive-height-mm', type=float, default=0.)
    parser.add_argument('--rigid-id', type=int, default=1)
    parser.add_argument('--marker-ids', type=int, nargs=3, default=[20100,20101,20102])
    parser.add_argument('--preview', action='store_true', help='导出或重新渲染预览图；无显示器时默认 EGL')
    parser.add_argument('--view', action='store_true', help='导出后打开 MuJoCo 回放窗口')
    parser.add_argument('--quit-after', type=float, help='窗口打开指定秒数后退出，供自动检查')
    args = parser.parse_args(argv)
    if args.quit_after is not None and (not np.isfinite(args.quit_after) or args.quit_after <= 0):
        parser.error('--quit-after 须为有限正数')
    # Set before MuJoCo import; the native viewer requires the GLFW backend.
    if args.preview and not args.view:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    try:
        if args.replay:
            output = args.replay.resolve()
            trajectory = load_export(output)
        else:
            recording = load_recording(args.session, rigid_id=args.rigid_id,
                                       marker_ids=tuple(args.marker_ids), unit=args.unit)
            trajectory = reconstruct(recording, side_m=args.side_mm*.001,
                                     ball_radius_m=args.ball_diameter_mm*.0005,
                                     adhesive_height_m=args.adhesive_height_mm*.001)
            output = args.output.resolve()
            export_recording(trajectory, output)
        c = trajectory.calibration
        print(f'导出目录：{output}\n{len(trajectory.time_s)} 帧 / {trajectory.time_s[-1]:.6f} 秒\n'
              f'贴球布局拟合误差(mm)：{np.array(c["layout_residual_m"])*1000}\n'
              f'刚体局部球心跟踪 RMS：{c["tracking_rms_m"]*1000:.4f} mm')
        if args.preview:
            render_previews(trajectory, output)
            print(f'预览图：{output / "preview.png"}')
        if args.view or (args.replay and not args.preview):
            view(trajectory, output, quit_after=args.quit_after)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f'方块回放失败：{error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
