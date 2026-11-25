"""防止公共接口、相机和原生 SDK 复制时被修改或丢失链接。"""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PreservedSourcesTests(unittest.TestCase):
    def test_files_and_symlinks_match_reference_manifest(self):
        manifest = json.loads((ROOT / 'tests/preserved_sources.json').read_text())
        for relative, expected in manifest.items():
            with self.subTest(path=relative):
                path = ROOT / relative
                self.assertTrue(path.exists(), f'缺失 {relative}')
                if 'symlink' in expected:
                    self.assertTrue(path.is_symlink())
                    self.assertEqual(str(path.readlink()), expected['symlink'])
                else:
                    self.assertFalse(path.is_symlink())
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected['sha256'])


if __name__ == '__main__':
    unittest.main()
