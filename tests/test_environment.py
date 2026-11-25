"""环境检查必须无硬件访问，且能从项目外目录调用。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EnvironmentTests(unittest.TestCase):
    def test_wrong_python_version_fails_before_loading_device_modules(self):
        script = ROOT / 'scripts/check_environment.py'
        code = '''
import runpy, sys
sys.version_info = (3, 11, 0)
runpy.run_path(%r, run_name='__main__')
''' % str(script)
        result = subprocess.run([sys.executable, '-B', '-c', code], text=True,
                                capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('CPython 3.12', result.stderr)

    def test_environment_check_imports_without_network_or_serial(self):
        script = ROOT / 'scripts/check_environment.py'
        self.assertTrue(script.is_file(), '缺少可执行环境检查入口')
        code = '''
import runpy, socket, serial
from unittest.mock import patch
with patch.object(socket, 'socket', side_effect=AssertionError('禁止联网')), patch.object(serial, 'Serial', side_effect=AssertionError('禁止串口')):
    runpy.run_path(%r, run_name='__main__')
''' % str(script)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-B', '-c', code], cwd=directory,
                                    text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        info = json.loads(result.stdout)
        self.assertEqual(info['python'][:2], [3, 12])
        self.assertIn('realman', info['sdk'])
        self.assertIn('orbbec', info['sdk'])
        self.assertIn('gaia', info['sdk'])


if __name__ == '__main__':
    unittest.main()
