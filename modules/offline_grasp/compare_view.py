"""Interactive Matplotlib 3D viewer comparing mocap 21-point hand vs simulated GaiaHand."""
import argparse
import os
from pathlib import Path

os.environ.pop('MPLBACKEND', None)
import matplotlib
import mujoco
import numpy as np

CHAINS = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
)
CUBE_CORNERS = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
], dtype=float) * 25.0
CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def load_comparison_frames(planning_dir, simulation_dir, *, fps=20):
    planning_dir, simulation_dir = Path(planning_dir), Path(simulation_dir)
    raw_path = planning_dir / 'raw_action.npz'
    scene_path = simulation_dir / 'scene.xml'
    states_path = simulation_dir / 'states.npz'
    if not raw_path.exists() or not scene_path.exists() or not states_path.exists():
        raise FileNotFoundError('需要 planning/raw_action.npz、simulation/scene.xml 与 simulation/states.npz')

    with np.load(raw_path, allow_pickle=False) as raw:
        rec_raw = (np.asarray(raw['stage']) == 'Recorded trajectory') & np.asarray(raw['hand_valid'], bool)
        raw_t = np.asarray(raw['time_s'], float)[rec_raw]
        raw_t = raw_t - raw_t[0] + float(raw['recording_start_s'])
        human_pts = np.asarray(raw['reference_hand_pos'], float)[rec_raw] * 1000.0

    with np.load(states_path, allow_pickle=False) as state:
        rec_sim = np.asarray(state['stage']) == 'Recorded trajectory'
        sim_t = np.asarray(state['source_recording_time_s'], float)[rec_sim]
        sim_q = np.asarray(state['qpos'], float)[rec_sim]
        sim_tips = np.asarray(state['actual_tips_m'], float)[rec_sim] * 1000.0

    if not len(sim_t) or not len(raw_t):
        raise ValueError('缺少有效的录制段帧数据')

    sample_t = np.arange(sim_t[0], sim_t[-1] + 1e-9, 1.0 / float(fps))
    sim_idx = np.array([int(np.argmin(np.abs(sim_t - qt))) for qt in sample_t])
    raw_idx = np.array([int(np.argmin(np.abs(raw_t - qt))) for qt in sample_t])

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    fingers = ('thumb', 'index', 'middle', 'ring', 'little')
    wrist_id = model.body('right_base_link').id
    link_ids = [[model.body(f'right_{f}_link_{i}').id for i in (1, 2, 3)] for f in fingers]
    cube_id = model.body('cube').id

    gaia_pts = np.empty((len(sample_t), 21, 3), dtype=float)
    cube_pos = np.empty((len(sample_t), 3), dtype=float)
    cube_rot = np.empty((len(sample_t), 3, 3), dtype=float)
    for k, si in enumerate(sim_idx):
        data.qpos[:] = sim_q[si]
        mujoco.mj_kinematics(model, data)
        gaia_pts[k, 0] = data.xpos[wrist_id] * 1000.0
        for fi in range(5):
            base = 1 + 4 * fi
            gaia_pts[k, base:base + 3] = data.xpos[link_ids[fi]] * 1000.0
            gaia_pts[k, base + 3] = sim_tips[si, fi]
        cube_pos[k] = data.xpos[cube_id] * 1000.0
        cube_rot[k] = data.xmat[cube_id].reshape(3, 3)

    return sample_t, human_pts[raw_idx], gaia_pts, cube_pos, cube_rot


def configure_fonts(plt):
    available = {font.name for font in matplotlib.font_manager.fontManager.ttflist}
    font = next((name for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP',
                                   'WenQuanYi Micro Hei', 'SimHei') if name in available), None)
    if font:
        plt.rcParams['font.family'] = font
    plt.rcParams['axes.unicode_minus'] = False


def run_viewer(planning_dir, simulation_dir, *, fps=20, speed=1.0, paused=False, save_mp4=None):
    frames = load_comparison_frames(planning_dir, simulation_dir, fps=fps)
    return show_hands(*frames, fps=fps, speed=speed, paused=paused, save_mp4=save_mp4)


def show_hands(sample_t, human_sub, gaia_pts, cube_pos=None, cube_rot=None, *,
               fps=20, speed=1.0, paused=False, save_mp4=None,
               human_label='动捕人手 21点', robot_label=None, title_prefix='21 关键点 3D 对比',
               pad_targets=None, shoulder_view=None, shoulder_span_mm=None, shoulder_line_mm=None,
               extra_hand_pts=None, extra_hand_label=None, extra_hand_color='tab:green'):
    """Render time-aligned 21-point skeletons in mm, optionally with a grasped cube."""
    matplotlib.use('Agg' if save_mp4 else 'TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation
    from matplotlib.widgets import Button, Slider

    configure_fonts(plt)

    fig = plt.figure(figsize=(8.2, 7.4), facecolor='#f4f7fb')
    if not save_mp4:
        fig.canvas.manager.set_window_title('21 关键点 3D 对比 · 可鼠标拖拽旋转视角')
    ax = fig.add_axes((0.06, 0.20, 0.88, 0.72), projection='3d')
    ax.set_facecolor('#f4f7fb')

    all_pts = np.concatenate([human_sub.reshape(-1, 3), gaia_pts.reshape(-1, 3)])
    if extra_hand_pts is not None:
        all_pts = np.concatenate([all_pts, np.asarray(extra_hand_pts, float).reshape(-1, 3)])
    if shoulder_span_mm is not None:
        ax.plot([-shoulder_span_mm, 0], [0, 0], [0, 0], 'o-', color='darkorange', lw=1.5,
                label='肩线 · 目标肩为原点')
        all_pts = np.vstack([all_pts, [-shoulder_span_mm, 0, 0], [0, 0, 0]])
    if shoulder_line_mm is not None:
        sh = np.asarray(shoulder_line_mm, dtype=float)
        ax.plot(sh[:, 0], sh[:, 1], sh[:, 2], 'o-', color='darkorange', lw=2.0,
                label='双肩骨骼线 (Base 系)')
        all_pts = np.vstack([all_pts, sh])
    if cube_pos is not None:
        all_pts = np.concatenate([all_pts, cube_pos])
    else:
        ax.view_init(elev=45, azim=-62)
    center = 0.5 * (np.nanmin(all_pts, axis=0) + np.nanmax(all_pts, axis=0))
    half = 0.55 * (np.nanmax(all_pts, axis=0) - np.nanmin(all_pts, axis=0)).max()
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')

    h_lines = [ax.plot([], [], [], 'o-', color='tab:blue', lw=2, ms=3,
                       label=human_label if i == 0 else None)[0] for i in range(5)]
    g_label = robot_label if robot_label is not None else ('Gaia 运动学' if shoulder_span_mm is not None else '仿真 GaiaHand 21点')
    g_lines = [ax.plot([], [], [], 'o-', color='tab:red', lw=2, ms=3,
                       label=g_label if i == 0 else None)[0] for i in range(5)]
    e_lines = ([ax.plot([], [], [], 'o-', color=extra_hand_color, lw=2, ms=3,
                        label=(extra_hand_label or 'GaiaHand 重定向') if i == 0 else None)[0]
                for i in range(5)] if extra_hand_pts is not None else [])
    c_lines = [ax.plot([], [], [], '-', color='gray', lw=1.2, alpha=0.8)[0] for _ in CUBE_EDGES] if cube_pos is not None else []
    markers = [] if pad_targets is None else ax.plot(
        [], [], [], 'x', color='seagreen', ms=9, mew=2, label='指腹球心目标')
    triads = []
    if shoulder_view is not None:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        ax.scatter(*shoulder_view['cloud'].T, s=2, alpha=.22, color='gray')
        ax.plot(*shoulder_view['line'].T,'o-',color='darkorange',lw=1)
        for color,style in [('tab:blue','--'),('tab:red','-')]:
            triads.append(Line3DCollection([], colors=color, linestyles=style, linewidths=1.5))
            ax.add_collection3d(triads[-1], autolim=False)
    title = ax.set_title('')
    ax.legend(loc='upper left')

    def draw_frame(frame):
        hp, gp = human_sub[frame], gaia_pts[frame]
        for line, ch in zip(h_lines, CHAINS):
            pts = hp[list(ch)]
            line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        for line, ch in zip(g_lines, CHAINS):
            pts = gp[list(ch)]
            line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        if extra_hand_pts is not None:
            ep = extra_hand_pts[frame]
            for line, ch in zip(e_lines, CHAINS):
                pts = ep[list(ch)]
                line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        if cube_pos is not None:
            corners = CUBE_CORNERS @ cube_rot[frame].T + cube_pos[frame]
            for line, (a, b) in zip(c_lines, CUBE_EDGES):
                line.set_data_3d([corners[a, 0], corners[b, 0]],
                                 [corners[a, 1], corners[b, 1]],
                                 [corners[a, 2], corners[b, 2]])
        caption = f'{title_prefix} · t = {sample_t[frame]:.2f} / {sample_t[-1]:.2f} s'
        if markers:
            markers[0].set_data_3d(*pad_targets[frame].T)
            errors = np.linalg.norm(gp[4::4] - pad_targets[frame], axis=1)
            caption += '\n指腹误差 (mm)  ' + '  '.join(f'{k} {e:.1f}' for k,e in zip('拇食中无小', errors))
        if triads:
            for artist,origin,key in zip(triads,(pad_targets[frame],gp[4::4]),('target_r','actual_r')):
                start = np.repeat(origin,3,axis=0)
                vectors = shoulder_view[key][frame].transpose(0,2,1).reshape(-1,3)
                artist.set_segments(np.stack([start,start+vectors*14],axis=1))
            caption += '\n末节误差 (°)  ' + '  '.join(f'{k} {e:.1f}' for k,e in zip('拇食中无小',shoulder_view['error_deg'][frame]))
        title.set_text(caption)
        return h_lines + g_lines + e_lines + c_lines + markers + triads + [title]

    if save_mp4:
        anim = FuncAnimation(fig, draw_frame, frames=len(sample_t), interval=1000 / fps, blit=False)
        anim.save(str(save_mp4), writer=FFMpegWriter(fps=fps))
        plt.close(fig)
        return Path(save_mp4)

    state = {'idx': 0, 'playing': not paused, 'speed': float(speed), 'dragging': False}
    slider = Slider(fig.add_axes((0.14, 0.11, 0.72, 0.03)), '时间',
                    float(sample_t[0]), float(sample_t[-1]), valinit=float(sample_t[0]), valfmt='%.2f s')
    status = fig.text(0.5, 0.015, '鼠标拖拽旋转视角 · 空格播放/暂停 · 左右键单帧 · +/- 调速',
                      ha='center', fontsize=9, color='#52647e')

    def refresh(idx):
        state['idx'] = int(idx) % len(sample_t)
        draw_frame(state['idx'])
        state['dragging'] = True
        slider.set_val(float(sample_t[state['idx']]))
        state['dragging'] = False
        fig.canvas.draw_idle()

    def on_slider(val):
        if state['dragging']:
            return
        refresh(int(np.argmin(np.abs(sample_t - val))))

    def toggle(_=None):
        state['playing'] = not state['playing']
        btn_play.label.set_text('暂停' if state['playing'] else '播放')
        fig.canvas.draw_idle()

    def change_speed(factor):
        state['speed'] = float(np.clip(state['speed'] * factor, 0.125, 8.0))
        status.set_text(f'倍速 {state["speed"]:.2g}x · 鼠标拖拽旋转视角 · 空格播放/暂停 · 左右键单帧')
        fig.canvas.draw_idle()

    btn_prev = Button(fig.add_axes((0.14, 0.045, 0.11, 0.04)), '上一帧')
    btn_play = Button(fig.add_axes((0.28, 0.045, 0.11, 0.04)), '暂停' if state['playing'] else '播放')
    btn_next = Button(fig.add_axes((0.42, 0.045, 0.11, 0.04)), '下一帧')
    btn_slow = Button(fig.add_axes((0.60, 0.045, 0.11, 0.04)), '减速')
    btn_fast = Button(fig.add_axes((0.75, 0.045, 0.11, 0.04)), '加速')
    btn_prev.on_clicked(lambda _: (state.update(playing=False), refresh(state['idx'] - 1)))
    btn_play.on_clicked(toggle)
    btn_next.on_clicked(lambda _: (state.update(playing=False), refresh(state['idx'] + 1)))
    btn_slow.on_clicked(lambda _: change_speed(0.5))
    btn_fast.on_clicked(lambda _: change_speed(2.0))
    slider.on_changed(on_slider)

    def on_key(event):
        if event.key == ' ':
            toggle()
        elif event.key == 'left':
            state['playing'] = False
            btn_play.label.set_text('播放')
            refresh(state['idx'] - 1)
        elif event.key == 'right':
            state['playing'] = False
            btn_play.label.set_text('播放')
            refresh(state['idx'] + 1)
        elif event.key in ('+', '='):
            change_speed(2.0)
        elif event.key == '-':
            change_speed(0.5)

    fig.canvas.mpl_connect('key_press_event', on_key)
    timer = fig.canvas.new_timer(interval=max(10, int(round(1000.0 / fps))))

    def on_timer():
        if state['playing']:
            step = max(1, int(round(state['speed'])))
            refresh(state['idx'] + step)

    timer.add_callback(on_timer)
    timer.start()
    draw_frame(0)
    plt.show()
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--planning', type=Path, required=True)
    parser.add_argument('--simulation', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--paused', action='store_true')
    parser.add_argument('--save-mp4', type=Path)
    args = parser.parse_args(argv)
    out = run_viewer(args.planning, args.simulation, fps=args.fps, speed=args.speed,
                     paused=args.paused, save_mp4=args.save_mp4)
    if out is not None:
        print('已保存 3D 对比动画：', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
