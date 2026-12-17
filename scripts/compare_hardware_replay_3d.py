"""将 simulate_rm65_gaia_hardware_replay.py 生成的仿真计划绘制为 Matplotlib 3D 21 点对比动画。

对比动捕原始人手 21 关键点、仿真 GaiaHand 21 关键点以及目标刚体 Rigid1（标记球与三轴）：
- 默认开启交互式 plt.show() 窗口（可鼠标拖拽旋转视角、滑块/空格控制播放、+/- 调速）
- 指定 --save-mp4 时离线渲染并保存为 MP4 视频（不弹窗）

用法示例（请使用与 Notebook 一致的 mimic Python 环境运行）:
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/compare_hardware_replay_3d.py
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/compare_hardware_replay_3d.py --speed 2 --paused
    /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/compare_hardware_replay_3d.py --save-mp4 workflow/output/rm65_gaia/hardware_replay/sim/hand_21pt_compare.mp4
"""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.pop('MPLBACKEND', None)
import matplotlib
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / 'scripts'
for path in (str(ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from modules.offline_grasp.compare_view import CHAINS, configure_fonts
import replay_rm65_gaia_demo as replay


DEFAULT_PLAN_DIR = ROOT / 'workflow/output/rm65_gaia/hardware_replay/sim'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'little')


def latest_sim_plan(directory=DEFAULT_PLAN_DIR):
    """Find the most recently modified sim_plan_*.npz under hardware_replay_sim."""
    plans = [p for p in Path(directory).glob('sim_plan_*.npz') if p.is_file()]
    if not plans:
        raise FileNotFoundError(f'{directory} 中未找到 sim_plan_*.npz；请先运行 simulate_rm65_gaia_hardware_replay.py')
    return max(plans, key=lambda p: p.stat().st_mtime)


def reconstruct_human_hand_mm(recording_path, target):
    """Reconstruct all recorded 21-point human hand poses (mm) in RM65 Base frame."""
    rec = json.loads(Path(recording_path).read_text(encoding='utf-8'))
    with np.load(rec['wrist'], allow_pickle=False) as wrist, np.load(
            Path(rec['hand_dir']) / 'trajectory.npz', allow_pickle=False) as hand:
        indices = hand['source_indices']
        t_hand = np.asarray(hand['times'], dtype=float)
        pos_m = np.asarray(wrist['position_mm'], dtype=float)[indices] / 1000.0
        rot_wh = np.asarray(wrist['rotation_object_hand'], dtype=float)[indices]
        human_local = np.asarray(hand['human_points'], dtype=float)

    obj_rot = np.asarray(target[:3, :3], dtype=float)
    obj_pos = np.asarray(target[:3, 3], dtype=float)
    targets_p = pos_m @ obj_rot.T + obj_pos
    recorded_r = obj_rot @ rot_wh
    observed_m = np.einsum('nij,nkj->nki', recorded_r, human_local) + targets_p[:, None]
    return t_hand, observed_m * 1000.0


def load_plan_comparison_frames(plan_path, *, fps=20, time_mode='source', include_preparation=False):
    """Sample aligned human 21pt, GaiaHand 21pt, and Rigid1 poses (all in mm)."""
    plan_path = Path(plan_path).expanduser().resolve()
    with np.load(plan_path, allow_pickle=False) as plan:
        config = json.loads(plan['config'].item())
        stage = np.asarray(plan['stage'])
        time_s = np.asarray(plan['time_s'], dtype=float)
        src_time_s = np.asarray(plan['source_recording_time_s'], dtype=float)
        qpos = np.asarray(plan['qpos'], dtype=float)
        tip_pos_mm = np.asarray(plan['tip_pos'], dtype=float) * 1000.0
        tip_err_mm = np.asarray(plan['tip_error_mm'], dtype=float)
        obj_pos_mm = np.asarray(plan['object_pos'], dtype=float) * 1000.0
        obj_rot = np.asarray(plan['object_rot'], dtype=float)
        marker_pos_mm = np.asarray(plan['marker_pos'], dtype=float) * 1000.0
        target = np.asarray(plan['target'], dtype=float)

    rec_info = config.get('recording')
    if not rec_info or not rec_info.get('path'):
        raise ValueError(f'{plan_path} 缺少 recording 来源记录，无法重建 21 个动捕人手关键点')
    t_hand, human_all_mm = reconstruct_human_hand_mm(rec_info['path'], target)

    if time_mode == 'source':
        mask = (stage == 'Recorded trajectory') & np.isfinite(src_time_s)
        if not np.any(mask):
            raise ValueError('计划中没有有效的录制段帧')
        plan_indices = np.flatnonzero(mask)
        timeline = src_time_s[plan_indices]
        sample_t = np.arange(timeline[0], timeline[-1] + 1e-9, 1.0 / float(fps))
        sampled_plan_idx = plan_indices[np.array([int(np.argmin(np.abs(timeline - qt))) for qt in sample_t])]
        sampled_human = human_all_mm[[int(np.argmin(np.abs(t_hand - qt))) for qt in sample_t]]
    else:
        mask = np.ones(len(stage), dtype=bool) if include_preparation else (stage == 'Recorded trajectory')
        plan_indices = np.flatnonzero(mask)
        if not len(plan_indices):
            raise ValueError('所选阶段没有有效帧')
        timeline = time_s[plan_indices] - time_s[plan_indices[0]]
        sample_t = np.arange(0.0, timeline[-1] + 1e-9, 1.0 / float(fps))
        sampled_plan_idx = plan_indices[np.array([int(np.argmin(np.abs(timeline - qt))) for qt in sample_t])]
        sampled_human = np.full((len(sample_t), 21, 3), np.nan, dtype=float)
        for k, pi in enumerate(sampled_plan_idx):
            if np.isfinite(src_time_s[pi]):
                sampled_human[k] = human_all_mm[int(np.argmin(np.abs(t_hand - src_time_s[pi])))]

    model = mujoco.MjModel.from_xml_path(str(replay.MODEL))
    data = mujoco.MjData(model)
    wrist_id = model.body('right_base_link').id
    link_ids = [[model.body(f'right_{f}_link_{i}').id for i in (1, 2, 3)] for f in FINGERS]

    gaia_pts = np.empty((len(sampled_plan_idx), 21, 3), dtype=float)
    for k, pi in enumerate(sampled_plan_idx):
        data.qpos[:] = qpos[pi]
        mujoco.mj_kinematics(model, data)
        gaia_pts[k, 0] = data.xpos[wrist_id] * 1000.0
        for fi in range(5):
            base = 1 + 4 * fi
            gaia_pts[k, base:base + 3] = data.xpos[link_ids[fi]] * 1000.0
            gaia_pts[k, base + 3] = tip_pos_mm[pi, fi]

    return (
        sample_t,
        sampled_human,
        gaia_pts,
        obj_pos_mm[sampled_plan_idx],
        obj_rot[sampled_plan_idx],
        marker_pos_mm[sampled_plan_idx],
        tip_err_mm[sampled_plan_idx],
        stage[sampled_plan_idx],
    )


def run_viewer(plan_path, *, fps=20, speed=1.0, paused=False, save_mp4=None,
               time_mode='source', include_preparation=False):
    matplotlib.use('Agg' if save_mp4 else 'TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation
    from matplotlib.widgets import Button, Slider

    configure_fonts(plt)
    (sample_t, human_pts, gaia_pts, obj_pos, obj_rot,
     marker_pos, tip_err, stage_labels) = load_plan_comparison_frames(
        plan_path, fps=fps, time_mode=time_mode, include_preparation=include_preparation)

    fig = plt.figure(figsize=(8.6, 7.6), facecolor='#f4f7fb')
    if not save_mp4:
        fig.canvas.manager.set_window_title('RM65+Gaia 仿真 21 关键点 3D 对比 · 可鼠标拖拽旋转视角')
    ax = fig.add_axes((0.06, 0.20, 0.88, 0.72), projection='3d')
    ax.set_facecolor('#f4f7fb')

    all_pts = np.concatenate([
        human_pts.reshape(-1, 3),
        gaia_pts.reshape(-1, 3),
        obj_pos,
        marker_pos.reshape(-1, 3),
    ])
    lo, hi = np.nanmin(all_pts, axis=0), np.nanmax(all_pts, axis=0)
    center = 0.5 * (lo + hi)
    half = max(60.0, 0.55 * float((hi - lo).max()))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('Base X (mm)')
    ax.set_ylabel('Base Y (mm)')
    ax.set_zlabel('Base Z (mm)')

    h_lines = [ax.plot([], [], [], 'o-', color='tab:blue', lw=2, ms=3,
                       label='动捕人手 21点' if i == 0 else None)[0] for i in range(5)]
    g_lines = [ax.plot([], [], [], 'o-', color='tab:red', lw=2, ms=3,
                       label='仿真 GaiaHand 21点' if i == 0 else None)[0] for i in range(5)]
    tri_line, = ax.plot([], [], [], 'o-', color='darkorange', lw=1.6, ms=4, label='Rigid1 标记球')
    axis_colors = ('#d92b2b', '#1ea844', '#1e66e5')
    rigid_axes = [ax.plot([], [], [], '-', color=c, lw=2.2)[0] for c in axis_colors]
    title = ax.set_title('')
    ax.legend(loc='upper left')

    def draw_frame(frame):
        hp, gp = human_pts[frame], gaia_pts[frame]
        for line, ch in zip(h_lines, CHAINS):
            pts = hp[list(ch)]
            line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        for line, ch in zip(g_lines, CHAINS):
            pts = gp[list(ch)]
            line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])

        mk = marker_pos[frame]
        tri = np.vstack((mk, mk[:1]))
        tri_line.set_data_3d(tri[:, 0], tri[:, 1], tri[:, 2])
        origin = obj_pos[frame]
        rot = obj_rot[frame]
        for axis_idx, line in enumerate(rigid_axes):
            tip = origin + 45.0 * rot[:, axis_idx]
            line.set_data_3d([origin[0], tip[0]], [origin[1], tip[1]], [origin[2], tip[2]])

        err_vals = tip_err[frame]
        err_text = (f' · 拇指误差 {err_vals[0]:.1f} mm / 最大 {np.nanmax(err_vals):.1f} mm'
                    if np.any(np.isfinite(err_vals)) else '')
        clock_label = '录制时间' if time_mode == 'source' else stage_labels[frame]
        title.set_text(f'21 关键点 3D 对比 ({clock_label}) · t = {sample_t[frame]:.2f} / {sample_t[-1]:.2f} s{err_text}')
        return h_lines + g_lines + [tri_line, *rigid_axes, title]

    if save_mp4:
        save_mp4 = Path(save_mp4).expanduser().resolve()
        save_mp4.parent.mkdir(parents=True, exist_ok=True)
        anim = FuncAnimation(fig, draw_frame, frames=len(sample_t), interval=1000 / fps, blit=False)
        anim.save(str(save_mp4), writer=FFMpegWriter(fps=fps))
        plt.close(fig)
        return save_mp4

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
    parser.add_argument('--plan', type=Path, help='sim_plan_*.npz 路径（默认自动选择最新的仿真计划）')
    parser.add_argument('--fps', type=int, default=20)
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--paused', action='store_true')
    parser.add_argument('--save-mp4', type=Path, help='保存为 MP4 视频文件而不打开交互窗口')
    parser.add_argument('--time-mode', choices=('source', 'plan'), default='source',
                        help='source 按原示教时钟与人手同步对齐（默认）；plan 按限速重定时后的实际时间播放')
    parser.add_argument('--include-preparation', action='store_true',
                        help='仅在 --time-mode plan 下有效：包含接近和手指合拢准备段')
    args = parser.parse_args(argv)
    plan_path = args.plan or latest_sim_plan()
    print(f'加载仿真计划：{plan_path}', flush=True)
    out = run_viewer(plan_path, fps=args.fps, speed=args.speed, paused=args.paused,
                     save_mp4=args.save_mp4, time_mode=args.time_mode,
                     include_preparation=args.include_preparation)
    if out is not None:
        print('已保存 3D 对比动画：', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
