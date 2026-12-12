"""Latest-frame IPC between capture and simulation Python environments."""
import json
import subprocess
from threading import Lock, Thread
import time

import numpy as np

DEFAULT_RIGID_NAME = 'rigid2'


def matching_rigids(bodies, name):
    """Match the named asset, allowing SDK/user capitalization differences."""
    if name is None:
        return []
    return [body for body in bodies if str(body.get('name', '')).casefold() == name.casefold()]


def validate_adc(values):
    raw = np.asarray(values)
    if raw.shape != (45,) or raw.dtype.kind not in 'iuf':
        raise ValueError('触觉需要 45 路数值 ADC')
    result = raw.astype(float)
    if not np.isfinite(result).all() or np.any(result < 0) or np.any(result > 65535):
        raise ValueError('ADC 必须在 0..65535 范围内')
    return result.reshape(5, 9)


class LatestFrames:
    def __init__(self, required_rigid=None):
        self._lock = Lock()
        self._messages = {}
        self.required_rigid = required_rigid
        self._fault = None

    def put(self, message):
        kind, stamp, payload = (message.get(k) for k in ('kind', 'received_ns', 'data'))
        if kind not in ('mocap', 'glove', 'status') or type(stamp) is not int or stamp <= 0 or not isinstance(payload, dict):
            raise ValueError('无效的实时数据消息')
        if kind == 'glove':
            validate_adc(payload.get('adc'))
        with self._lock:
            previous = self._messages.get(kind)
            if previous is None or stamp > previous['received_ns']:
                self._messages[kind] = message
                if kind == 'mocap':
                    bodies = matching_rigids(payload.get('rigid_bodies', []), self.required_rigid)
                    rigid_missing = self.required_rigid is not None and (
                        len(bodies) != 1 or bodies[0].get('is_tracked') is not True)
                    if self.required_rigid is not None and not rigid_missing:
                        try:
                            values = np.array([bodies[0][k] for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')], float)
                            rigid_missing = not np.isfinite(values).all() or np.linalg.norm(values[3:]) < 1e-8
                        except (KeyError, TypeError, ValueError):
                            rigid_missing = True
                    if not payload.get('valid') or rigid_missing:
                        self._fault = dict(received_ns=stamp, reason=payload.get('reason', 'required rigid/hand not tracked'))

    def fault_since(self, received_ns):
        """A valid latest frame cannot erase a transient tracking-loss event."""
        with self._lock:
            fault = self._fault
        return fault if fault and fault['received_ns'] > received_ns else None

    def get(self, kind, *, now_ns=None, max_age=.3):
        with self._lock:
            message = self._messages.get(kind)
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if message is not None and 0 <= now_ns - message['received_ns'] <= max_age * 1e9:
            return message
        return None


class SubprocessSource:
    """Drain stdout continuously; closing always reaps the capture process."""
    def __init__(self, command, *, on_message=None, required_rigid=None):
        self.command = [str(v) for v in command]
        self.frames = LatestFrames(required_rigid)
        self.protocol_errors = 0
        self.on_message = on_message
        self.reader_error = None

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.thread = Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.process.stdout:
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError('IPC 消息需要字典')
                self.frames.put(value)
            except (ValueError, TypeError, AttributeError):
                self.protocol_errors += 1
                continue
            if self.on_message:
                try:
                    self.on_message(value)
                except Exception as error:
                    self.reader_error = error
                    return

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.thread.join(timeout=3)
        self.process.stdout.close()
