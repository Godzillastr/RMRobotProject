"""Notebook display and process helpers. Importing this module never opens a device."""

from collections import deque
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from modules.algorithm.kinematics import RM65Kinematics


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/replay_rm65_gaia_hardware.py'
PYTHON = Path.home() / '文档/Hand_Motion/.venvs/mimic/bin/python'
SERIAL = Path.home() / '.local/lib/python3.10/site-packages/serial'
LOGS = ROOT / 'workflow/output/rm65_gaia/hardware_replay/logs'


def run_replay(command, *options):
    """Keep SDK traffic in a log, with a concise live view and SIGINT forwarding."""
    env = os.environ.copy()
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / f'{datetime.now():%Y%m%dT%H%M%S_%f}_{command}.log'
    with TemporaryDirectory(prefix='rm65-gaia-') as deps, path.open('x', encoding='utf-8') as log:
        if command not in ('preview', 'save-start', 'initialize') and '--offline' not in options:
            check = subprocess.run([str(PYTHON), '-c', 'import serial'], cwd=ROOT, capture_output=True)
            if check.returncode:
                if not (SERIAL / '__init__.py').is_file():
                    raise RuntimeError(f'{PYTHON} 缺少 pyserial，请检查环境。')
                (Path(deps) / 'serial').symlink_to(SERIAL, target_is_directory=True)
                env['PYTHONPATH'] = os.pathsep.join(filter(None, [deps, env.get('PYTHONPATH')]))
        print('完整日志', path)
        tail = deque(maxlen=8)
        with subprocess.Popen([str(PYTHON), '-u', str(SCRIPT), command, *map(str, options)],
                              cwd=ROOT, env=env, start_new_session=True, text=True, errors='replace',
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    if (not line.strip() or ' - INFO - ' in line or ' INFO modules.' in line
                            or line.startswith(('Checking motor ', '旧计划未保存的参数', '生效的骨骼求解参数'))):
                        continue
                    tail.append(line)
                    print(line, end='', flush=True)
            except BaseException:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                for line in process.stdout:
                    log.write(line)
                raise
        if process.returncode:
            raise RuntimeError(f'{command} 未完成，日志 {path}\n' + ''.join(tail).strip())


def plan_id(path):
    if path is None or not path.is_file():
        raise RuntimeError('请先运行第 3 步生成计划。')
    return path.resolve(), hashlib.sha256(path.read_bytes()).hexdigest()


def show_quality(path):
    """Summarize the saved command trajectory and model errors, without hardware."""
    import matplotlib.pyplot as plt

    with np.load(path, allow_pickle=False) as data:
        names = data['joint_names'].tolist()
        q = data['qpos'][:, [names.index(f'joint{i}') for i in range(1, 7)]]
        t, stages = data['time_s'], data['stage']
        tips, pinch = data['tip_error_mm'], data['pinch_error_mm']
        config = json.loads(data['config'].item())
        target = data['target'][:3, 3] * 1000
    closing = t[np.flatnonzero(stages == 'Hand close')[0]]
    sync = t[np.flatnonzero(stages == 'Recorded trajectory')[0]]
    velocity = np.diff(q, axis=0) / np.diff(t)[:, None]
    accel = np.diff(velocity, axis=0) / np.diff(t[:-1])[:, None]
    kin = RM65Kinematics('RM65-B')
    lo, hi = kin.joint_limits.T
    margin = np.minimum(q - lo, hi - q).min(axis=0)
    print(f'接近 {closing:.2f} s  |  调整手型 {sync-closing:.2f} s  |  同步含停顿 {t[-1]-sync:.2f} s  |  总计 {t[-1]:.2f} s')
    print(f'六轴指令峰值 {np.abs(velocity).max():.3f} rad/s、{np.abs(accel).max():.3f} rad/s²，'
          f'最小关节限位余量 J{margin.argmin()+1} {np.rad2deg(margin.min()):.2f}°')
    print('计划指尖最大误差 (mm，拇指至小指)', np.round(np.nanmax(tips, axis=0), 2))
    print('计划捏合向量最大误差 (mm，食指至小指)', np.round(np.nanmax(pinch, axis=0), 2))

    fig = plt.figure(figsize=(12, 7.5), layout='constrained')
    joints = [f'J{i}' for i in range(1, 7)]
    for index, (times, values, label, labels) in enumerate([
        (t, np.rad2deg(q), 'Joint position (deg)', joints),
        (t[1:], velocity, 'Joint velocity (rad/s)', joints),
        (t, tips, 'Planned tip error (mm)', ['Thumb', 'Index', 'Middle', 'Ring', 'Little'])
    ], 1):
        ax = fig.add_subplot(2, 2, index)
        ax.axvspan(0, closing, color='#80aadb', alpha=.15)
        ax.axvspan(closing, sync, color='#eeb951', alpha=.15)
        ax.plot(times, values, lw=1.3)
        ax.set(xlim=(0, t[-1]), xlabel='Time (s)', ylabel=label)
        ax.grid(alpha=.2)
        ax.legend(ax.lines, labels, fontsize=8, ncol=3)
    ax = fig.add_subplot(2, 2, 4, projection='3d')
    # Infer a constant flange-to-tool offset from the measured start, for display only.
    tool = np.eye(4)
    if 'start_tcp_base_m' in config:
        tool = np.linalg.inv(kin.forward(q[0])) @ np.asarray(config['start_tcp_base_m'])
    indices = np.unique(np.linspace(0, len(q)-1, min(800, len(q)), dtype=int))
    xyz = np.array([(kin.forward(q[i]) @ tool)[:3, 3] for i in indices]) * 1000
    ax.plot(*xyz.T, color='#156e89', label='Estimated TCP' if 'start_tcp_base_m' in config else 'Flange')
    for point, label, color in zip([xyz[0], xyz[-1], target], ['Start', 'End', config.get('rigid_name', 'Rigid1')],
                                   ['#218441', '#c06018', '#93295c']):
        ax.scatter(*point, color=color, label=label)
    ax.set(xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)', title='Base frame')
    ax.set_box_aspect(np.maximum(np.ptp(np.vstack([xyz, target]), axis=0), 1.))
    ax.legend(fontsize=8)
    plt.show()
    plt.close(fig)
