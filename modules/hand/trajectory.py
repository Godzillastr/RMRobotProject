"""Gaia NPZ/JSON 轨迹校验和主机时轴回放；不隐式连接、使能或回零。"""
import json
from pathlib import Path
import threading
import time

import numpy as np

from .gaia import FINGERS, HandError


class TrajectoryPlayer:
    """load 返回播放器；play 阻塞当前线程，其他线程可 cancel 和查询进度。"""

    def __init__(self, manifest, times, controls, valid, frame_numbers):
        self._manifest = manifest
        self._times = np.array(times, copy=True)
        self._controls = np.array(controls, copy=True)
        self._valid = np.array(valid, copy=True)
        self._frames = np.array(frame_numbers, copy=True)
        self._cancel = threading.Event()
        self._play_lock = threading.Lock()
        self._progress = dict(state='loaded', index=None, sample_time_s=None)
        self._report = None
        self.validate()

    @classmethod
    def load(cls, path):
        directory = Path(path).expanduser().resolve()
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        with np.load(directory / 'trajectory.npz', allow_pickle=False) as z:
            try:
                return cls(manifest, z['times'], z['controls'], z['valid'], z['frame_numbers'])
            except KeyError as exc:
                raise ValueError('轨迹缺少 times/controls/valid/frame_numbers') from exc

    @property
    def side(self):
        return self._manifest['handedness']

    @property
    def joint_names(self):
        return tuple(f'{self.side}_{f}_joint_{i}' for f, n in FINGERS for i in range(1, n + 1))

    def validate(self):
        """离线检查全部有效帧；返回摘要，不导入 SDK、不访问硬件。"""
        m = self._manifest
        if not isinstance(m, dict) or m.get('handedness') not in ('right', 'left'):
            raise ValueError('轨迹必须标明 right/left 单手')
        units = m.get('units')
        if not isinstance(units, dict) or units.get('angle') != 'rad' or units.get('time') != 's':
            raise ValueError('轨迹单位必须为 rad 和 s')
        names = m.get('control_names')
        if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
                or len(names) != 16 or set(names) != set(self.joint_names)):
            raise ValueError('control_names 必须包含完整且不重复的 16 个主动关节')
        t, q, valid, frames = self._times, self._controls, self._valid, self._frames
        if (t.dtype.kind not in 'fiu' or t.ndim != 1 or not t.size
                or not np.isfinite(t).all() or t[0] < 0 or np.any(t[1:] <= t[:-1])):
            raise ValueError('时间戳须非空、有限、非负且严格递增')
        count = t.size
        if (q.dtype.kind not in 'fiu' or q.shape != (count, 16)
                or valid.shape != (count,) or valid.dtype.kind != 'b'
                or frames.shape != (count,) or frames.dtype.kind not in 'iu'):
            raise ValueError('轨迹数组形状或类型无效')
        if not valid.any() or not np.isfinite(q[valid]).all():
            raise ValueError('需要至少一个有效帧，且有效帧角度须有限')
        full_names = m.get('joint_names')
        if (not isinstance(full_names, list) or not all(isinstance(n, str) for n in full_names)
                or len(set(full_names)) != len(full_names)
                or not set(self.joint_names) <= set(full_names)):
            raise ValueError('joint_names 缺少主动关节或存在重复')
        try:
            limits = np.asarray(m.get('joint_limits_rad'), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('joint_limits_rad 无效') from exc
        if (limits.shape != (len(full_names), 2) or not np.isfinite(limits).all()
                or np.any(limits[:, 0] > limits[:, 1])):
            raise ValueError('joint_limits_rad 缺少有限有效的上下界')
        columns = [names.index(n) for n in self.joint_names]
        self._positions = q[:, columns].astype(float)
        active_limits = limits[[full_names.index(n) for n in self.joint_names]]
        positions = self._positions[valid]
        if np.any(positions < active_limits[:, 0]) or np.any(positions > active_limits[:, 1]):
            raise ValueError('有效帧超出轨迹记录的关节限位')
        return dict(side=self.side, frames=int(count), valid_frames=int(valid.sum()),
                    invalid_frames=int((~valid).sum()), duration_s=float(t[-1]),
                    joint_names=list(self.joint_names), angle_unit='rad', time_unit='s')

    def cancel(self):
        """请求停止继续下发；不发送零位、下使能或设备急停。"""
        self._cancel.set()

    def get_progress(self):
        return dict(self._progress)

    def get_report(self):
        return None if self._report is None else dict(self._report)

    def play(self, hand, *, clock=time.monotonic, sleep=time.sleep):
        """以原始时间戳提交目标；不保证设备到位或硬实时，失败直接抛出。"""
        if not self._play_lock.acquire(blocking=False):
            raise RuntimeError('当前播放器已在回放')
        self._cancel.clear()
        self._report = None
        started = None
        submitted = skipped = 0
        lateness = 0.
        state = 'failed'
        try:
            self.validate()
            if hand.side != self.side:
                raise ValueError('轨迹与设备手侧不匹配')
            if not hand.is_connected():
                raise HandError('回放前必须连接设备')
            limits = np.asarray(hand.get_joint_limits(), dtype=float)
            if (limits.shape != (16, 2) or not np.isfinite(limits).all()
                    or np.any(limits[:, 0] > limits[:, 1])):
                raise HandError('设备关节限位无效')
            positions = self._positions[self._valid]
            if np.any(positions < limits[:, 0]) or np.any(positions > limits[:, 1]):
                raise ValueError('轨迹超出 SDK 当前关节限位；本次不发送任何目标')
            if not hand.is_enabled():
                raise HandError('回放前必须使能全部电机')
            started = clock()
            self._progress = dict(state='playing', index=None, sample_time_s=0.)
            index = 0
            count = len(self._times)

            def wait_until(deadline):
                while not self._cancel.is_set():
                    remaining = deadline - clock()
                    if remaining <= 0:
                        break
                    sleep(min(.01, remaining))

            while index < count and not self._cancel.is_set():
                wait_until(started + float(self._times[index]))
                if self._cancel.is_set():
                    break
                elapsed = clock() - started
                latest = max(index, min(count - 1, int(np.searchsorted(
                    self._times, elapsed + 1e-12, side='right')) - 1))
                candidates = np.flatnonzero(self._valid[index:latest + 1]) + index
                if candidates.size:
                    selected = int(candidates[-1])
                    skipped += int(candidates.size) - 1
                    if self._cancel.is_set():
                        break
                    hand.move_joints(self._positions[selected].tolist(), speed=1.)
                    submitted += 1
                    hand.wait_commands()
                    lateness = max(lateness, clock() - started - float(self._times[selected]))
                    self._progress = dict(state='playing', index=selected,
                                          sample_time_s=float(self._times[selected]))
                index = latest + 1
            state = 'cancelled' if self._cancel.is_set() else 'finished'
        finally:
            self._progress = dict(self._progress, state=state)
            report = dict(state=state, submitted_frames=submitted,
                                skipped_late_frames=skipped,
                                invalid_frames=int((~self._valid).sum()),
                                elapsed_s=0. if started is None else clock() - started,
                                duration_s=float(self._times[-1]),
                                max_lateness_s=max(0., lateness), device_confirmed=False)
            self._report = dict(report)
            self._play_lock.release()
        return report
