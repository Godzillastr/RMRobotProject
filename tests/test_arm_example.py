"""通过真实 RobotArm 实现运行示例；仅在 SDK 边界替换通信，不访问设备。"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_realman import FakeSDK
from test_kinematics import reference_forward

SCRIPT = Path(__file__).resolve().parents[1] / 'examples' / 'arm_test.py'
ARGS = ['--ip', '192.0.2.18', '--model', 'RM65-B']


class ArmExampleTests(unittest.TestCase):
    def load_example(self):
        with patch.dict(sys.modules, {'Robotic_Arm': None}):
            return runpy.run_path(str(SCRIPT), run_name='arm_example_test')

    def invoke(self, sdk, args=None):
        output, errors = io.StringIO(), io.StringIO()
        # 禁止示例越过公共接口直接创建 SDK；实际适配器在下一处补丁使用替身。
        with patch('vendor.realman.create_robot', side_effect=AssertionError('应调用 RobotArm 接口')):
            with patch('modules.robot_arm.realman.create_robot', return_value=sdk):
                example = self.load_example()
                with redirect_stdout(output), redirect_stderr(errors):
                    try:
                        code = example['main'](args if args is not None else ARGS)
                    except SystemExit as exc:
                        self.fail(f'示例应接受公共接口的连接参数：{exc}\n{errors.getvalue()}')
        return code, output.getvalue(), errors.getvalue()

    def test_import_does_not_initialize_sdk_or_connect(self):
        with patch('vendor.realman.create_robot', side_effect=AssertionError('SDK 初始化')):
            with patch('modules.robot_arm.realman.create_robot', side_effect=AssertionError('SDK 初始化')):
                example = self.load_example()
        self.assertTrue(callable(example.get('main')))

    def test_help_works_from_outside_project_without_sdk(self):
        result = subprocess.run([sys.executable, '-I', '-B', str(SCRIPT), '--help'],
                                cwd='/tmp', text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--model', result.stdout)
        self.assertNotIn('--tool-name', result.stdout)

    def test_public_interface_reads_si_units_without_enable_or_motion(self):
        sdk = FakeSDK()
        code, output, errors = self.invoke(sdk, ARGS + ['--port', '9000'])
        self.assertEqual(code, 0, errors)
        state = json.loads(output)
        np.testing.assert_allclose(state['joint_rad'],
                                   [0, .5235987756, -.7853981634, 0, 1.5707963268, 3.1415926536])
        pose = np.array(state['T_base_flange'])
        self.assertEqual(pose.shape, (4, 4))
        np.testing.assert_allclose(pose, reference_forward(np.deg2rad(sdk.joint)), atol=1e-14)
        self.assertEqual(sdk.calls, [('connect', '192.0.2.18', 9000)])
        self.assertEqual(sdk.enabled, [0] * 6)
        self.assertTrue(sdk.deleted)

    def test_failed_connection_is_not_reported_as_valid_state(self):
        sdk = FakeSDK()
        sdk.rm_create_robot_arm = lambda ip, port: SimpleNamespace(id=-1)
        code, output, errors = self.invoke(sdk)
        self.assertEqual(code, 1)
        self.assertEqual(output, '')
        self.assertIn('connect', errors)
        self.assertFalse(sdk.deleted)

    def test_default_connection_with_zero_error_code_prints_flange_pose(self):
        sdk = FakeSDK()
        with patch.object(sdk, 'rm_get_current_arm_state', return_value=(0, {
                'joint': [0]*6, 'pose': [0]*6, 'err': {'err_len': 1, 'err': ['0']}})):
            code, output, errors = self.invoke(sdk, [])
        self.assertEqual(code, 0, errors)
        state = json.loads(output)
        self.assertEqual(state['joint_rad'], [0]*6)
        np.testing.assert_allclose(state['T_base_flange'],
                                   [[-1, 0, 0, 0], [0, -1, 0, 0],
                                    [0, 0, 1, .8505], [0, 0, 0, 1]], atol=1e-14)
        self.assertEqual(sdk.calls, [('connect', '192.168.1.19', 8080)])
        self.assertEqual(sdk.enabled, [0]*6)
        self.assertTrue(sdk.deleted)

    def test_flange_result_does_not_depend_on_controller_tool_or_work_frames(self):
        sdk = FakeSDK()
        sdk.tool['name'] = 'other-tool'
        sdk.tool['pose'] = [.2, .1, -.3, .4, .5, .6]
        sdk.work['pose'] = [1., 2., 3., .1, .2, .3]
        sdk.joint = [0] * 6
        with patch.object(sdk, 'rm_get_current_tool_frame', side_effect=AssertionError('不应读取工具')):
            with patch.object(sdk, 'rm_get_current_work_frame', side_effect=AssertionError('不应读取工作系')):
                code, output, errors = self.invoke(sdk)
        self.assertEqual(code, 0, errors)
        state = json.loads(output)
        expected = [[-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, .8505], [0, 0, 0, 1]]
        np.testing.assert_allclose(state['T_base_flange'], expected, atol=1e-14)
        self.assertTrue(sdk.deleted)

    def test_state_error_is_reported_and_connection_is_released(self):
        sdk = FakeSDK()
        sdk.codes['state'] = -2
        code, output, errors = self.invoke(sdk)
        self.assertEqual(code, 1)
        self.assertEqual(output, '')
        self.assertIn('code=-2', errors)
        self.assertTrue(sdk.deleted)

    def test_release_error_does_not_report_success(self):
        sdk = FakeSDK()
        sdk.codes['delete'] = -1
        code, output, errors = self.invoke(sdk)
        self.assertEqual(code, 1)
        self.assertIn('释放连接失败', errors)
        self.assertIn('code=-1', errors)

    def test_invalid_port_is_rejected_before_sdk_initialization(self):
        with patch('modules.robot_arm.realman.create_robot', side_effect=AssertionError('SDK 初始化')):
            example = self.load_example()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                example['main'](ARGS + ['--port', '65536'])
        self.assertEqual(result.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
