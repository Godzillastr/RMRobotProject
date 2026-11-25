"""示例默认只预览，须显式 --hardware 才连接。"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def run_example(self, filename, *args):
        code = '''
import runpy, sys, socket, serial
from unittest.mock import patch
sys.argv = %r
with patch.object(socket, 'socket', side_effect=AssertionError('network')), patch.object(serial, 'Serial', side_effect=AssertionError('serial')):
    runpy.run_path(%r, run_name='__main__')
''' % ([filename, *args], str(ROOT / 'examples' / filename))
        return subprocess.run([sys.executable, '-B', '-c', code], cwd='/tmp',
                              text=True, capture_output=True, timeout=20)

    def test_help_and_basic_default_dry_run_without_hardware(self):
        for script in ('gaia_basic.py', 'gaia_replay.py'):
            r = self.run_example(script, '--help')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('--hardware', r.stdout)
        r = self.run_example('gaia_basic.py', '--mechanical-zero', '--software-zero')
        self.assertEqual(r.returncode, 0, r.stderr)
        result = json.loads(r.stdout)
        self.assertFalse(result['hardware_connected'])
        self.assertTrue(result['mechanical_zero'])
        self.assertTrue(result['software_zero'])

    def test_replay_dry_run_reads_real_files_without_sdk(self):
        names = [f'right_{f}_joint_{i}' for f, n in
                 [('thumb', 4), ('index', 3), ('middle', 3), ('ring', 3), ('little', 3)]
                 for i in range(1, n + 1)]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / 'manifest.json').write_text(json.dumps(dict(handedness='right',
                units=dict(angle='rad', time='s'), control_names=names, joint_names=names,
                joint_limits_rad=[[-.5, 1.]] * 16)))
            np.savez(p / 'trajectory.npz', times=[0., .1], controls=np.zeros((2, 16)),
                     valid=np.array([True, True]), frame_numbers=[1, 2])
            r = self.run_example('gaia_replay.py', str(p), '--dry-run')
        self.assertEqual(r.returncode, 0, r.stderr)
        result = json.loads(r.stdout)
        self.assertFalse(result['hardware_connected'])
        self.assertEqual(result['valid_frames'], 2)

    def test_hardware_requires_port_and_invalid_parameters_fail_before_connection(self):
        for args in [('--hardware',), ('--home-wait', '-1'), ('--speed', 'nan')]:
            r = self.run_example('gaia_basic.py', *args)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_original_gaia_files_match_manifest(self):
        root = ROOT / 'vendor/gaia'
        for line in (root / 'SHA256SUMS').read_text().splitlines():
            digest, relative = line.split('  ', 1)
            with self.subTest(file=relative):
                self.assertEqual(hashlib.sha256((root / relative).read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
