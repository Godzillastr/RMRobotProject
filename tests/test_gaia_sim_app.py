"""End-to-end entry points must work without controllers, BLE or a display."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / 'scripts/teleop_rm65_gaia_sim.py'
CAPTURE = Path.home() / '文档/Hand_Motion/.venvs/capture/bin/python'
HAND_DATA = Path.home() / '文档/Hand_Motion/Hand_data'


class AppTests(unittest.TestCase):
    def test_viewer_cleanup_waits_for_its_graphics_thread(self):
        import modules.sim_teleop.app as app
        manage = getattr(app, 'managed_window', None)
        self.assertTrue(callable(manage), '窗口关闭后必须等待图形线程释放资源')
        stop, finished = threading.Event(), threading.Event()
        threads = []
        def launcher():
            def render_loop():
                stop.wait()
                time.sleep(.02)
                finished.set()
            thread = threading.Thread(target=render_loop, daemon=True)
            threads.append(thread)
            thread.start()
            return SimpleNamespace(close=stop.set)
        with manage(launcher):
            self.assertFalse(finished.is_set())
        self.assertTrue(finished.is_set())
        self.assertFalse(threads[0].is_alive())

    def test_window_distinguishes_no_mocap_from_waiting_for_engagement(self):
        from modules.sim_teleop.app import _viewer_text
        from modules.sim_teleop.control import TeleopController
        from modules.sim_teleop.scene import build_scene
        c = TeleopController(build_scene())
        panels = []
        window = SimpleNamespace(set_texts=lambda texts: panels.append(texts))
        _viewer_text(window, c, None, None, 0., False)
        self.assertIn('WAITING FOR MOCAP', str(panels[-1]))
        self.assertIn('Base (0, 0, 0)', str(panels[-1]))
        _viewer_text(window, c, None, dict(data=dict(valid=True)), 0., False)
        self.assertIn('Space to engage', str(panels[-1]))

    def test_headless_snapshot_uses_viewer_visibility_and_large_framebuffer(self):
        with TemporaryDirectory() as folder:
            image = Path(folder) / 'preview.png'
            run = subprocess.run([sys.executable, str(ENTRY), '--demo', '--headless', '--duration', '.1',
                                  '--snapshot', str(image), '--output', str(Path(folder) / 'run')],
                                 env={**os.environ, 'MUJOCO_GL': 'egl'},
                                 capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            from PIL import Image
            with Image.open(image) as png:
                self.assertEqual(png.size, (960, 720))

    @unittest.skipUnless(CAPTURE.is_file() and HAND_DATA.is_dir(), '需要已有 capture 环境')
    def test_ble_packet_traverses_real_decoder_and_sample_callback(self):
        # Only replace the physical BLE transport. Exercise the existing
        # notification decoder and its real Sample dataclass end to end.
        code = r'''
import asyncio, importlib.util, struct, sys, types
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location('worker', sys.argv[2])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
async def run():
    stop = asyncio.Event()
    class Scanner:
        @staticmethod
        async def find_device_by_filter(*args, **kwargs):
            return types.SimpleNamespace(name='TG124-R')
    class Client:
        def __init__(self, *args, **kwargs): self.is_connected = True
        async def __aenter__(self): return self
        async def __aexit__(self, *args): self.is_connected = False
        async def write_gatt_char(self, *args, **kwargs): pass
        async def stop_notify(self, *args): pass
        async def start_notify(self, uuid, callback):
            packet = b'\xa5\x00\x5f\x03' + struct.pack('>45H', *range(45))
            packet += bytes([sum(packet) & 255])
            try:
                callback(None, packet[:31])
                callback(None, packet[31:])
            finally:
                stop.set()
    sys.modules['bleak'] = types.SimpleNamespace(BleakScanner=Scanner, BleakClient=Client)
    args = types.SimpleNamespace(address=None, name='TG124-R', uuid=None)
    await worker.glove_loop(args, stop)
asyncio.run(run())
'''
        result = subprocess.run([str(CAPTURE), '-c', code, str(HAND_DATA),
                                 str(ROOT / 'modules/sim_teleop/capture_worker.py')],
                                text=True, capture_output=True, timeout=8)
        self.assertEqual(result.returncode, 0, result.stderr)
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        glove = [f for f in frames if f['kind'] == 'glove']
        self.assertEqual(len(glove), 1, result.stderr)
        self.assertEqual(glove[0]['data']['adc'], list(range(45)))

    def test_demo_executes_dynamics_and_writes_finite_recording(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / 'run'
            run = subprocess.run([sys.executable, str(ENTRY), '--demo', '--headless', '--duration', '.3',
                                  '--output', str(output)], capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            metadata = json.loads((output / 'metadata.json').read_text())
            self.assertEqual(metadata['mode'], 'demo')
            records = [json.loads(line) for line in (output / 'state.jsonl').read_text().splitlines()]
            self.assertGreater(len(records), 2)
            self.assertGreater(records[-1]['sim_time_s'], records[0]['sim_time_s'])
            self.assertEqual(len(records[-1]['qpos']), 33)
            self.assertEqual(len(records[-1]['glove_adc']), 45)

    @unittest.skipUnless(CAPTURE.is_file() and HAND_DATA.is_dir(), '需要已有 capture 环境')
    def test_recorded_raw_frame_passes_through_real_capture_adapter(self):
        fixture = json.loads((ROOT / 'tests/fixtures/gaia_sim_mocap_frame.json').read_text())
        with TemporaryDirectory() as folder:
            session = Path(folder)
            (session / 'mocap_raw.jsonl').write_text(json.dumps(fixture) + '\n')
            cmd = [str(CAPTURE), str(ROOT / 'modules/sim_teleop/capture_worker.py'),
                   '--hand-data-root', str(HAND_DATA), '--session', str(session), '--no-glove',
                   '--hand-name', 'RightHandSys1']
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            frames = [json.loads(line) for line in result.stdout.splitlines()]
            hand = next(frame for frame in frames if frame['kind'] == 'mocap')['data']
            self.assertTrue(hand['valid'], hand.get('reason'))
            self.assertEqual(len(hand['points']), 21)
            self.assertIn('Rigid1', [b['name'] for b in hand['rigid_bodies']])


if __name__ == '__main__':
    unittest.main()
