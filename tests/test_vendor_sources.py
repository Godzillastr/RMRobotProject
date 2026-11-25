"""校验固定供应商原件，以及实际 SDK 数据结构的适配前提。"""
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VendorTests(unittest.TestCase):
    def test_original_vendor_files_have_recorded_sha256(self):
        for directory in ('vendor/realman', 'vendor/kunwei/manuals'):
            base = ROOT / directory
            for line in (base / 'SHA256SUMS').read_text().splitlines():
                digest, relative = line.split('  ', 1)
                with self.subTest(file=relative):
                    self.assertEqual(hashlib.sha256((base/relative).read_bytes()).hexdigest(), digest)

    def test_real_sdk_frame_and_state_dictionary_shapes(self):
        from vendor.realman import load_sdk
        sdk = load_sdk()
        frame = sdk.rm_frame_t().to_dictionary()
        self.assertEqual(set(frame), {'name','pose','payload','x','y','z'})
        self.assertEqual(frame['pose'], [0.]*6)
        state = sdk.rm_current_arm_state_t().to_dictionary(6)
        self.assertEqual(state, {'joint':[0.]*6, 'pose':[0.]*6, 'err':{'err_len':0,'err':[]}})
        info = sdk.rm_robot_info_t()
        info.arm_dof = 6
        self.assertEqual(info.to_dictionary()['arm_model'], 'RM_65')
        self.assertEqual(info.to_dictionary()['force_type'], 'B')


if __name__ == '__main__':
    unittest.main()
