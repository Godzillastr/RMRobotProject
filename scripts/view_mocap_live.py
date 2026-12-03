"""实时显示动捕散点 ID、刚体和灵巧手；只接收数据，不连接机械臂。"""

import argparse
from functools import lru_cache
import importlib.util
import math
import os
from pathlib import Path
import re
import tempfile
import textwrap
import time

import numpy as np

from base_mount_mocap import DEFAULT_SCHEMA, decode_packet, load_frame_type

DEFAULT_HAND_DATA = Path.home() / '文档/Hand_Motion/Hand_data'


@lru_cache(maxsize=4)
def load_geometry(hand_data):
    """Reuse the verified hand hierarchy/marker checks without package collisions."""
    path = Path(hand_data) / 'modules/mocap/geometry.py'
    spec = importlib.util.spec_from_file_location('_mocap_geometry_for_live_view', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_scene(frame, geometry, space):
    """Resolve display geometry in native SDK units; missing assets stay missing."""
    scene = dict(markers=[], rigids=[], skeletons=[], warnings=[])
    for marker in frame.get('markers', []):
        position = np.array([marker[k] for k in 'xyz'], dtype=float)
        if not np.isfinite(position).all():
            scene['warnings'].append('Nonfinite marker hidden')
            continue
        name = marker.get('name', '')
        kind = ('free' if not name or re.fullmatch(r'Marker[0-9]+', name)
                else 'rigid' if name.startswith('Rigid') else 'asset')
        scene['markers'].append(dict(id=marker['id'], name=name, position=position, kind=kind))
    for body in frame.get('rigid_bodies', []):
        if not body.get('is_tracked', False):
            continue
        position = np.array([body[k] for k in 'xyz'], dtype=float)
        if not np.isfinite(position).all():
            continue
        try:
            rotation = geometry.quaternion_matrix([body[k] for k in ('qx', 'qy', 'qz', 'qw')])
        except (KeyError, ValueError):
            scene['warnings'].append(f'Invalid rigid pose hidden: {body.get("name", "")}')
            continue
        scene['rigids'].append(dict(id=body['id'], name=body.get('name', ''),
                                    position=position, rotation=rotation))
    for skeleton in (*frame.get('custom_skeletons', []), *frame.get('skeletons', [])):
        try:
            adapted, actual_space, notices = geometry.skeleton_display(
                skeleton, space, frame.get('markers', []), verify_standard=True)
            scene['warnings'].extend(notices)
            if actual_space not in ('local', 'world'):
                scene['warnings'].append('Skeleton mode unknown: set --skeleton-space world/local')
                continue
            poses = geometry.skeleton_world(adapted, actual_space)
        except (KeyError, ValueError):
            scene['warnings'].append(f'Invalid skeleton hidden: {skeleton.get("name", "")}')
            continue
        if not poses:
            continue
        points = np.array([p[0] for p in poses.values()])
        if not np.isfinite(points).all():
            scene['warnings'].append('Nonfinite skeleton hidden')
            continue
        edges = [np.array([poses[b['parent_id']][0], poses[b['id']][0]])
                 for b in adapted['bones'] if b['id'] in poses and b['parent_id'] in poses
                 and b['parent_id'] != b['id']]
        scene['skeletons'].append(dict(name=skeleton.get('name', ''), points=points, edges=edges))
    scene['warnings'] = list(dict.fromkeys(scene['warnings']))
    return scene


class MocapView:
    """A 3D view plus an ID-labelled horizontal projection and picked-point details."""

    def __init__(self, plt, unit='mm'):
        self.plt, self.unit = plt, unit
        self.fig = plt.figure(figsize=(14, 8), facecolor='#f3f6fa')
        self.fig.canvas.manager.set_window_title('Live mocap: marker IDs / rigid bodies / hands')
        self.axes = self.fig.add_axes((.025, .15, .48, .70), projection='3d')
        self.top = self.fig.add_axes((.56, .44, .40, .41))
        self.axes.view_init(elev=22, azim=-55, vertical_axis='y')
        self.axes.set_box_aspect((1, 1, 1))
        self.axes.set(xlabel=f'X ({unit})', ylabel=f'Y UP ({unit})', zlabel=f'Z ({unit})')
        self.top.set(xlabel=f'X ({unit})', ylabel=f'Z ({unit})', title='Top view: XZ plane')
        self.top.set_aspect('equal', adjustable='box')
        self.top.grid(alpha=.2)
        self.title = self.fig.text(.04, .95, 'Live motion capture', fontsize=18, weight='bold')
        self.status = self.fig.text(.04, .90, 'Waiting for SDK frames...', fontsize=10)
        self.inventory = self.fig.text(.56, .35, '', va='top', fontsize=9, family='monospace')
        self.details = self.fig.text(.04, .07, 'Click a point in the XZ view to see its ID, name and XYZ.', fontsize=10)
        self.notice = self.fig.text(.04, .115, '', va='top', fontsize=8, color='#a45d12')
        self.fig.text(.04, .025, 'Cyan: free points | Orange: rigid markers | Gray: asset markers | RGB: rigid XYZ axes\n'
                      'Space: freeze/resume | R: fit view | I: labels | Drag 3D view to rotate', fontsize=9)
        self.artists, self.markers = [], []
        self.scene = None
        self.cloud = None
        self.fitted, self.paused, self.labels = False, False, True
        self.selected_id = None
        self.frame_status = ''
        self.fig.canvas.mpl_connect('pick_event', self.on_pick)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def on_key(self, event):
        if event.key == ' ':
            self.paused = not self.paused
        elif event.key == 'r':
            self.fitted = False
        elif event.key == 'i':
            self.labels = not self.labels
        if self.scene is not None:
            self.draw(self.scene, self.frame_status)

    def on_pick(self, event):
        if event.artist is self.cloud and len(event.ind):
            self.select_marker(int(event.ind[0]))

    def select_marker(self, index):
        if not 0 <= index < len(self.markers):
            return
        marker = self.markers[index]
        self.selected_id = marker['id']
        p = marker['position']
        message = (f'ID {marker["id"]} | {marker["name"]} | '
                   f'XYZ ({self.unit}) = [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]')
        self.details.set_text(message)
        print(message, flush=True)
        self.fig.canvas.draw_idle()

    def draw(self, scene, status):
        for artist in self.artists:
            artist.remove()
        self.artists = []
        self.scene, self.markers = scene, scene['markers']
        self.frame_status = status
        self.cloud = None
        all_points = [m['position'] for m in self.markers]
        all_points.extend(r['position'] for r in scene['rigids'])
        for hand in scene['skeletons']:
            all_points.extend(hand['points'])
        if all_points and not self.fitted:
            points = np.array(all_points)
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            half = max(float(np.ptp(points, axis=0).max()) * .65, {'mm': 50, 'cm': 5, 'm': .05}[self.unit])
            self.axes.set(xlim=(center[0]-half, center[0]+half),
                          ylim=(center[1]-half, center[1]+half), zlim=(center[2]-half, center[2]+half))
            self.top.set(xlim=(center[0]-half, center[0]+half), ylim=(center[2]-half, center[2]+half))
            self.fitted = True
        if self.markers:
            p = np.array([m['position'] for m in self.markers])
            colors = [{'free': '#008da8', 'rigid': '#e48a21', 'asset': '#8a95a5'}[m['kind']] for m in self.markers]
            self.artists.append(self.axes.scatter(*p.T, c=colors, s=32, depthshade=False))
            self.cloud = self.top.scatter(p[:, 0], p[:, 2], c=colors, s=42, picker=True, pickradius=7)
            self.artists.append(self.cloud)
            if self.labels:
                for index, marker in enumerate(self.markers):
                    x, y, z = marker['position']
                    size = 9 if marker['kind'] == 'free' else 6
                    offset = ((6, 8), (6, -15), (-6, 24))[index % 3]
                    self.artists.append(self.top.annotate(str(marker['id']), (x, z), xytext=offset,
                                                        textcoords='offset points', fontsize=size,
                                                        ha='right' if offset[0] < 0 else 'left',
                                                        arrowprops=dict(arrowstyle='-', color='#a0a8b5', lw=.6)))
                    self.artists.append(self.axes.text(x, y, z, str(marker['id']), fontsize=size))
        axis_length = {'mm': 40., 'cm': 4., 'm': .04}[self.unit]
        for rigid in scene['rigids']:
            p = rigid['position']
            label = f'{rigid["name"]} (ID {rigid["id"]})'
            self.artists.append(self.axes.text(*p, label, fontsize=9, color='#334155'))
            self.artists.append(self.axes.scatter(*p, marker='s', color='#334155', s=50))
            if rigid['rotation'] is not None:
                for vector, color in zip(rigid['rotation'].T, ('#dc2626', '#16a34a', '#2563eb')):
                    line = np.array([p, p + axis_length * vector])
                    self.artists.extend(self.axes.plot(*line.T, color=color, linewidth=2))
                    self.artists.extend(self.top.plot(line[:, 0], line[:, 2], color=color, linewidth=2))
        for index, hand in enumerate(scene['skeletons']):
            color = ('#8b5cf6', '#16a34a', '#d94689')[index % 3]
            points = hand['points']
            self.artists.append(self.axes.scatter(*points.T, c=color, s=15))
            self.artists.append(self.axes.text(*points[0], hand['name'], color=color, fontsize=9))
            for line in hand['edges']:
                self.artists.extend(self.axes.plot(*line.T, color=color, linewidth=2))
                self.artists.extend(self.top.plot(line[:, 0], line[:, 2], color=color, linewidth=1.5))
        free = [m for m in self.markers if m['kind'] == 'free']
        summary = (f'{status} | {len(free)} free / {len(self.markers)} markers | '
                   f'{len(scene["rigids"])} rigids | {len(scene["skeletons"])} skeletons')
        self.status.set_text(('FROZEN | ' if self.paused else '') + summary)
        rows = [f'Free marker IDs ({len(free)}):', '  '.join(str(m['id']) for m in free) or '(none)',
                '', f'Rigid bodies: {", ".join(r["name"] for r in scene["rigids"]) or "(none)"}',
                f'Hands/skeletons: {", ".join(s["name"] for s in scene["skeletons"]) or "(none)"}']
        self.inventory.set_text('\n'.join(rows))
        if self.selected_id is not None:
            selected = next((m for m in self.markers if m['id'] == self.selected_id), None)
            if selected is None:
                self.details.set_text(f'ID {self.selected_id}: not present in current frame')
            else:
                p = selected['position']
                self.details.set_text(f'ID {selected["id"]} | {selected["name"]} | XYZ ({self.unit}) = '
                                      f'[{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]')
        self.notice.set_text(textwrap.fill(' | '.join(scene['warnings']), width=150))
        self.fig.canvas.draw_idle()


def demo_frame():
    """Explicit synthetic fixture for GUI/render checks; all coordinates are mm."""
    markers = [dict(id=106685+i, name=f'Marker{106685+i}', x=x, y=y, z=z)
               for i, (x, y, z) in enumerate(((150, 20, 200), (100, 25, 250), (50, 22, 200)))]
    bones = [dict(id=0, name='wrist', parent_id=-1, x=200., y=100., z=100.,
                  qx=0., qy=0., qz=0., qw=1., confidence=1.)]
    for finger in range(5):
        for joint in range(4):
            identity = 1 + finger*4 + joint
            bones.append(dict(id=identity, name=f'finger{finger}-{joint}',
                              parent_id=0 if joint == 0 else identity-1,
                              x=160+finger*20, y=120+joint*22, z=100+joint*7,
                              qx=0., qy=0., qz=0., qw=1., confidence=1.))
    return dict(frame_number=1, markers=markers,
                rigid_bodies=[dict(id=0, name='DEMO Rigid1', x=260., y=40., z=220.,
                                   qx=0., qy=0., qz=0., qw=1., is_tracked=True)],
                custom_skeletons=[dict(id=1, name='DEMO Hand', type=1, bones=bones)], skeletons=[])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mocap-host', default='169.254.51.77')
    parser.add_argument('--sdk-port', type=int, default=6868)
    parser.add_argument('--schema', type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument('--hand-data', type=Path, default=DEFAULT_HAND_DATA)
    parser.add_argument('--unit', choices=('mm', 'cm', 'm'), default='mm')
    parser.add_argument('--skeleton-space', choices=('world', 'local', 'unknown'), default='unknown',
                        help='FZMotion 骨架坐标模式；未知时仅在标记验证后显示标准手')
    parser.add_argument('--fps', type=float, default=15.)
    parser.add_argument('--timeout', type=float, default=10., help='保存预览时最长等待秒数')
    parser.add_argument('--save-preview', type=Path, help='接收一帧并保存 PNG 后退出，不打开窗口')
    parser.add_argument('--demo', action='store_true', help='使用明确标记的模拟数据，不连接动捕')
    args = parser.parse_args(argv)
    if not args.mocap_host.strip() or not 1 <= args.sdk_port <= 65535:
        parser.error('无效的动捕主机或端口')
    if any(not math.isfinite(v) or v <= 0 for v in (args.fps, args.timeout)):
        parser.error('--fps 和 --timeout 须为正的有限数')
    if args.save_preview is not None and args.save_preview.exists():
        parser.error('预览文件已存在，请指定新文件名')
    os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='rmrobot-matplotlib-'))
    import matplotlib
    matplotlib.use('Agg' if args.save_preview else 'TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    plt.rcParams['font.sans-serif'] = [name for name in
        ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei', 'DejaVu Sans')
        if name in available_fonts]
    plt.rcParams['axes.unicode_minus'] = False
    try:
        geometry = load_geometry(args.hand_data)
        viewer = MocapView(plt, args.unit)
        if args.demo:
            viewer.draw(build_scene(demo_frame(), geometry, 'world'), 'DEMO / synthetic data (mm)')
            if args.save_preview:
                viewer.fig.savefig(args.save_preview, dpi=120)
            else:
                plt.show(block=True)
            return 0
        import zmq
        frame_type = load_frame_type(args.schema)
        with zmq.Context() as context:
            with context.socket(zmq.SUB) as subscriber:
                subscriber.setsockopt(zmq.LINGER, 0)
                subscriber.setsockopt(zmq.CONFLATE, 1)
                subscriber.setsockopt(zmq.SUBSCRIBE, b'')
                subscriber.connect(f'tcp://{args.mocap_host}:{args.sdk_port}')
                last_number, last_time, last_drawn, stale = None, None, None, False
                start = time.monotonic()

                def update():
                    nonlocal last_number, last_time, last_drawn, stale
                    now = time.monotonic()
                    if subscriber.poll(0):
                        try:
                            frame = decode_packet(subscriber.recv(), frame_type)
                            number = frame['frame_number']
                            if number != last_number:
                                scene = build_scene(frame, geometry, args.skeleton_space)
                                last_number, last_time = number, now
                                if not viewer.paused:
                                    viewer.draw(scene, f'Frame {number}')
                                    last_drawn, stale = frame, False
                        except (ValueError, KeyError) as error:
                            viewer.notice.set_text(f'Invalid SDK frame: {error}')
                    if not viewer.paused and last_time is not None and now-last_time > 1 and not stale:
                        viewer.draw(build_scene({}, geometry, args.skeleton_space), 'STALE: no new frame > 1 s')
                        stale = True
                    if last_time is None:
                        viewer.status.set_text(f'Waiting {now-start:.1f}s: {args.mocap_host}:{args.sdk_port}')
                    return last_drawn

                if args.save_preview:
                    while time.monotonic()-start < args.timeout:
                        if update() is not None:
                            viewer.fig.savefig(args.save_preview, dpi=120)
                            print(f'Saved {args.save_preview} (frame {last_number})')
                            return 0
                        time.sleep(.01)
                    raise TimeoutError('未收到可展示的新帧，请检查 SDK 传输和主机 IP')
                timer = viewer.fig.canvas.new_timer(interval=max(1, int(1000/args.fps)))
                timer.add_callback(update)
                timer.start()
                plt.show(block=True)
                timer.stop()
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    finally:
        plt.close('all')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
