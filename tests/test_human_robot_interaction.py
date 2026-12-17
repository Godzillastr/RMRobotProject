"""固定导纳工作流：真实算法、main 参数及硬件边界替身，不访问设备。"""
import ast
from contextlib import redirect_stderr, redirect_stdout
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_kunwei import SerialDouble
from test_realman import FakeSDK
from test_kinematics import reference_forward

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'workflow/control/admittance/human_robot_interaction.py'
INITIAL_TARGET = [0.011658799103716498, -0.014852752125886447, 0.9682912173118308,
                  -0.022828906066808857, 0.6174625540084141, 0.017767451901815574]


def main_with_settings(**settings):
    """在内存中模拟用户修改 main 局部参数，不修改实际脚本。"""
    tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    replaced = set()
    for node in main.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in settings:
                    node.value = ast.parse(repr(settings[target.id]), mode='eval').body
                    replaced.add(target.id)
    if replaced != set(settings):
        raise AssertionError(f'main 缺少可修改参数：{set(settings) - replaced}')
    namespace = {'__name__': 'interaction_settings_test', '__package__': 'workflow', '__file__': str(SCRIPT)}
    exec(compile(ast.fix_missing_locations(tree), str(SCRIPT), 'exec'), namespace)
    return namespace['main']


class InteractionConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('workflow.control.admittance.interaction_config'), '缺少导纳工作流配置')
        self.config_api = importlib.import_module('workflow.control.admittance.interaction_config')

    def test_unstable_integration_and_bad_runtime_limits_are_rejected(self):
        for options in ({'dt': .02}, {'damping': [1000] * 6}, {'mass': [0] * 6},
                        {'duration': float('nan')}, {'force_limit': [-1] * 6},
                        {'deadband': [30] * 6}, {'sensor_frequency': 0}, {'zero_samples': 0},
                        {'max_cycle_time': .001}, {'mode': 'unknown'}, {'initial_move_velocity': 0},
                        {'initial_move_velocity': 101}, {'initial_joint_tolerance_deg': 0},
                        {'initial_joint_rad': [9] * 6}, {'robot_realtime_feedback': 1},
                        {'robot_feedback_ip': '0.0.0.0'}, {'robot_feedback_ip': '127.0.0.1'},
                        {'robot_feedback_port': 65536}, {'robot_feedback_max_age': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.config_api.InteractionConfig(**options)

    def test_configuration_rejects_nonrigid_installation_transform(self):
        bad = np.eye(4)
        bad[0, 0] = 2
        with self.assertRaises(ValueError):
            self.config_api.InteractionConfig(sensor_to_tcp=bad)

    def test_initial_movej_configuration_contains_tested_target_and_five_second_wait(self):
        config = self.config_api.InteractionConfig()
        self.assertTrue(hasattr(config, 'initial_joint_rad'), '缺少初始 MoveJ 目标')
        np.testing.assert_array_equal(config.initial_joint_rad, INITIAL_TARGET)
        self.assertEqual(config.initial_move_velocity, 20)
        self.assertEqual(config.settle_time, 5.)

    def test_default_script_runs_from_outside_project_without_arguments(self):
        self.assertTrue(SCRIPT.is_file(), '缺少可执行导纳入口')
        # 在隔离子进程中显式覆盖为预览模式，不能依赖用户文件里的 hardware 默认值。
        code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
                f"sys.path.insert(0, {str(ROOT / 'tests')!r}); "
                "from test_human_robot_interaction import main_with_settings; "
                "raise SystemExit(main_with_settings(hardware=False)())")
        result = subprocess.run([sys.executable, '-I', '-B', '-c', code], cwd='/tmp',
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['hardware_connected'])

    def test_default_main_does_not_open_devices_or_parse_process_arguments(self):
        self.assertTrue(SCRIPT.is_file(), '缺少可执行导纳入口')
        main = main_with_settings(hardware=False)
        with patch('vendor.realman.create_robot', side_effect=AssertionError('禁止 SDK 初始化')), \
             patch('modules.robot_arm.realman.create_robot', side_effect=AssertionError('禁止 SDK 初始化')), \
             patch('serial.Serial', side_effect=AssertionError('禁止打开串口')), \
             patch.object(sys, 'argv', ['host-program', '--unrelated-host-option']), \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(), 0)
        preview = json.loads(output.getvalue())
        self.assertFalse(preview['hardware_connected'])
        self.assertEqual(preview['mode'], 'six_dof')
        self.assertEqual(preview['stiffness'], [0] * 6)

    def test_hardware_setting_needs_current_tool_name_before_connection(self):
        main = main_with_settings(hardware=True, tool_name=None)
        with patch('modules.robot_arm.realman.create_robot', side_effect=AssertionError('禁止连接')), \
             redirect_stderr(io.StringIO()):
            self.assertEqual(main(), 1)

    def test_main_settings_change_effective_config_without_command_line(self):
        main = main_with_settings(hardware=False, robot_ip='192.0.2.77', robot_port=9000, serial_port='COM7',
            duration=12., dt=.005, mass=[6, 6, 6, .03, .03, .03],
            damping=[90, 90, 90, .3, .3, .3], mode='translation', sensor_z_rotation_deg=90.)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(), 0)
        config = json.loads(output.getvalue())
        self.assertEqual(config['robot_ip'], '192.0.2.77')
        self.assertEqual(config['robot_port'], 9000)
        self.assertEqual(config['serial_port'], 'COM7')
        self.assertEqual(config['duration'], 12.)
        self.assertEqual(config['dt'], .005)
        self.assertEqual(config['mass'], [6, 6, 6, .03, .03, .03])
        self.assertEqual(config['damping'], [90, 90, 90, .3, .3, .3])
        self.assertEqual(config['mode'], 'translation')
        np.testing.assert_allclose(np.array(config['sensor_to_tcp'])[:3, :3],
                                   [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-14)
        self.assertEqual(config['sensor_to_tcp'][2][3], .05)

    def test_old_command_line_flags_are_rejected_instead_of_ignored(self):
        result = subprocess.run([sys.executable, '-I', '-B', str(SCRIPT), '--hardware'], cwd='/tmp',
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn('main', result.stderr)


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class StreamingPort(SerialDouble):
    """只模拟串口收发，初始化和置零返回同一基线，之后提供指定真实外力。"""
    def __init__(self, external, zero_samples):
        super().__init__([])
        self.external = np.array(external)
        self.zero_samples = zero_samples
        self.zero_error = None

    def write(self, data):
        if not self.responses:
            request = len(self.writes) + 1
            values = np.ones(6)
            if request > self.zero_samples + 1:
                values += self.external / 9.80665
            reply = b'\x49\xaa' + struct.pack('<6f', *values) + b'\r\n'
            if request == 2 and self.zero_error is not None:
                reply = self.zero_error
            self.responses.append(reply)
        return super().write(data)


class InteractionRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), '缺少固定参数导纳执行程序')
        self.api = importlib.import_module('workflow.control.admittance.human_robot_interaction')
        self.Config = importlib.import_module('workflow.control.admittance.interaction_config').InteractionConfig
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'run.npz'
        self.clock = Clock()
        self.sdk = FakeSDK()
        self.sdk.joint = np.rad2deg([.2, -.4, .5, .3, -.6, .7]).tolist()
        self.sdk.tool['pose'] = [0.] * 6
        self.update_sdk_pose()

    def update_sdk_pose(self):
        from scipy.spatial.transform import Rotation
        pose = reference_forward(np.deg2rad(self.sdk.joint))
        self.sdk.pose = [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_euler('xyz')]

    def config(self, **overrides):
        options = dict(tool_name='tool', duration=.025, settle_time=0., zero_samples=2, dt=.01,
                       deadband=np.zeros(6), sensor_to_tcp=np.eye(4),
                       initial_joint_rad=np.deg2rad(self.sdk.joint), robot_realtime_feedback=False)
        options.update(overrides)
        return self.Config(**options)

    def execute(self, config=None, external=None, *, fail_zero=False, interrupt=False,
                follow=True, close_error=False, arrive=True, print_stage_timing=False,
                use_command_joint=False):
        from modules.forcesensor import kunwei
        from modules.robot_arm import realman
        config = self.config() if config is None else config
        port = StreamingPort(np.zeros(6) if external is None else external, config.zero_samples)
        if fail_zero:
            port.zero_error = OSError('zero sample failed')
        send = self.sdk.rm_movej_canfd
        move = self.sdk.rm_movej

        def movej(*args):
            result = move(*args)
            if result == 0 and arrive:
                self.sdk.joint = list(args[0])
                self.update_sdk_pose()
            return result

        def servo(*args):
            result = send(*args)
            if interrupt:
                raise KeyboardInterrupt
            if result == 0 and follow:
                self.sdk.joint = list(args[0])
                self.update_sdk_pose()
            return result

        self.port = port
        with patch('modules.robot_arm.realman.create_robot', return_value=self.sdk), \
             patch('serial.Serial', return_value=port), \
             patch.object(kunwei, 'os', SimpleNamespace(name=os.name, write=lambda fd, data: port.write(data))), \
             patch.object(realman, 'time', self.clock), patch.object(self.api, 'time', self.clock), \
             patch.object(self.sdk, 'rm_movej', side_effect=movej), \
             patch.object(self.sdk, 'rm_movej_canfd', side_effect=servo):
            if close_error:
                original = port.close

                def close():
                    original()
                    raise OSError('close failed')
                port.close = close
            self.api.run_interaction(config, self.path, print_stage_timing=print_stage_timing,
                                     use_command_joint=use_command_joint)
        with np.load(self.path, allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in archive.files}

    def metadata(self):
        with np.load(self.path, allow_pickle=False) as archive:
            return json.loads(str(archive['metadata_json']))

    def test_zero_external_force_keeps_current_pose_and_fixed_parameters(self):
        config = self.config()
        original_q = np.deg2rad(self.sdk.joint)
        data = self.execute(config)
        self.assertGreaterEqual(len(data['time']), 2)
        np.testing.assert_allclose(data['command_joint'], np.tile(original_q, (len(data['time']), 1)), atol=1e-14)
        np.testing.assert_allclose(data['velocity'], 0, atol=1e-14)
        self.assertTrue(data['command_sent'].all())
        self.assertEqual(self.metadata()['config']['damping'], [100., 100., 100., .4, .4, .4])
        self.assertTrue(self.port.closed and self.sdk.deleted)
        self.assertEqual(self.sdk.enabled, [1] * 6)
        self.assertIn(('stop',), self.sdk.calls)
        self.assertEqual(sum(call[0] == 'movej' for call in self.sdk.calls), 1)
        self.assertFalse(any(call[0] == 'movej_p' for call in self.sdk.calls))

    def test_initial_command_uses_configured_joint_despite_small_arrival_error(self):
        config = self.config()
        update_pose = self.update_sdk_pose
        first_update = True

        def update_with_arrival_error():
            nonlocal first_update
            if first_update:
                self.sdk.joint[0] += .01  # 到位容差内的实测偏差，单位 deg。
                first_update = False
            update_pose()

        with patch.object(self, 'update_sdk_pose', side_effect=update_with_arrival_error):
            data = self.execute(config)
        expected_actual = config.initial_joint_rad.copy()
        expected_actual[0] += np.deg2rad(.01)
        np.testing.assert_allclose(data['actual_joint'][0], expected_actual, atol=1e-14)
        np.testing.assert_allclose(data['command_joint'][0], config.initial_joint_rad, atol=1e-14)

    def test_command_joint_mode_runs_beyond_feedback_timeout_without_queries(self):
        from modules.robot_arm import realman
        start_servo = realman.RealManRobotArm.start_servo

        def start_without_feedback(robot, **kwargs):
            result = start_servo(robot, **kwargs)
            robot.get_joint = lambda: self.fail('指令角模式循环不应查询关节')
            return result

        with patch.object(realman.RealManRobotArm, 'start_servo', start_without_feedback):
            data = self.execute(self.config(duration=.05, dt=.008), [1, 0, 0, 0, 0, 0],
                                use_command_joint=True, follow=False)
        self.assertGreater(len(data['time']), 4)
        self.assertTrue(data['command_sent'].all())
        self.assertTrue(self.metadata()['use_command_joint'])
        np.testing.assert_allclose(data['actual_joint'][1:], data['command_joint'][:-1], atol=1e-14)
        self.assertGreater(np.linalg.norm(data['command_joint'][-1] - np.deg2rad(self.sdk.joint)), 0.)

    def test_external_force_drives_fixed_mass_damping_recurrence(self):
        config = self.config()
        data = self.execute(config, [1, 0, 0, 0, 0, 0])
        previous = np.zeros(6)
        for applied, velocity in zip(data['applied_wrench'], data['velocity']):
            expected = previous + .01 * (applied - np.array([100, 100, 100, .4, .4, .4]) * previous) / [5, 5, 5, .02, .02, .02]
            np.testing.assert_allclose(velocity, expected, atol=1e-12)
            previous = velocity
        self.assertGreater(np.linalg.norm(data['velocity'][0, :3]), 0.)
        self.assertNotEqual(data['command_joint'][0].tolist(), data['actual_joint'][0].tolist())

    def test_command_motion_range_is_checked_before_sending(self):
        with self.assertRaisesRegex(RuntimeError, '位移'):
            self.execute(self.config(max_translation=1e-8), [1, 0, 0, 0, 0, 0])
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.port.closed and self.sdk.deleted)
        self.assertIn('failed', self.metadata()['status'])

    def test_unfollowed_joint_command_stops_on_next_actual_sample(self):
        with self.assertRaisesRegex(RuntimeError, '跟踪'):
            self.execute(self.config(tracking_joint=1e-8), [1, 0, 0, 0, 0, 0], follow=False)
        self.assertEqual(sum(call[0] == 'canfd' for call in self.sdk.calls), 1)
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_excessive_start_force_never_enters_servo(self):
        with self.assertRaisesRegex(RuntimeError, '力'):
            self.execute(external=[40, 0, 0, 0, 0, 0])
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_failed_zero_stops_and_saves_without_sending(self):
        with self.assertRaisesRegex(Exception, '去偏'):
            self.execute(fail_zero=True)
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.port.closed and self.sdk.deleted)
        self.assertIn('failed', self.metadata()['status'])

    def test_failed_send_is_not_recorded_as_success(self):
        self.sdk.codes['servo'] = -1
        with self.assertRaises(Exception):
            self.execute(external=[1, 0, 0, 0, 0, 0])
        with np.load(self.path, allow_pickle=False) as archive:
            self.assertEqual(archive['command_sent'].tolist(), [False])
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_stage_timings_include_joint_read_and_failed_send(self):
        read = self.sdk.rm_get_joint_degree
        send = self.sdk.rm_movej_canfd
        process_force = self.api.prepare_wrench
        step = self.api.AdmittanceController.step

        def delayed_joint():
            self.clock.sleep(.004)
            return read()

        def delayed_failed_send(*args):
            send(*args)
            self.clock.sleep(.001)
            return -1

        def delayed_force(*args):
            self.clock.sleep(.002)
            return process_force(*args)

        def delayed_step(controller, *args, **kwargs):
            self.clock.sleep(.0005)
            return step(controller, *args, **kwargs)

        with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=delayed_joint), \
             patch.object(self.sdk, 'rm_movej_canfd', side_effect=delayed_failed_send), \
             patch.object(self.api, 'prepare_wrench', side_effect=delayed_force), \
             patch.object(self.api.AdmittanceController, 'step', delayed_step), \
             self.assertLogs(self.api.logger, level='INFO') as output:
            with self.assertRaises(Exception):
                self.execute(self.config(dt=.008), print_stage_timing=True)
        with np.load(self.path, allow_pickle=False) as archive:
            self.assertAlmostEqual(archive['joint_read_fk_s'][0], .004)
            self.assertAlmostEqual(archive['servo_duration_s'][0], .001)
            self.assertAlmostEqual(archive['force_read_process_s'][0], .002)
            self.assertAlmostEqual(archive['admittance_s'][0], .0005)
            self.assertAlmostEqual(archive['cycle_work_s'][0], .0075)
            self.assertFalse(archive['command_sent'][0])
            for key in ('force_read_process_s', 'admittance_s'):
                self.assertTrue(np.isfinite(archive[key][0]))
        timing = next(line for line in output.output if '关节读取+正解=' in line)
        for label in ('力缓存+处理=', '导纳dq=', '目标下发=', '未发送'):
            self.assertIn(label, timing)

    def test_interrupt_stops_closes_and_saves_partial_record(self):
        data = self.execute(external=[1, 0, 0, 0, 0, 0], interrupt=True)
        self.assertEqual(data['command_sent'].tolist(), [False])
        self.assertEqual(self.metadata()['status'], 'interrupted')
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_cleanup_failure_is_reported_and_saved(self):
        with self.assertRaisesRegex(RuntimeError, '清理'):
            self.execute(close_error=True)
        self.assertIn('cleanup_failed', self.metadata()['status'])
        self.assertTrue(self.sdk.deleted)

    def test_cleanup_failure_after_interrupt_is_not_reported_as_success(self):
        with self.assertRaisesRegex(RuntimeError, '清理'):
            self.execute(interrupt=True, close_error=True)
        self.assertIn('cleanup_failed', self.metadata()['status'])

    def test_slow_actual_state_read_is_detected_before_servo_send(self):
        read_state = self.sdk.rm_get_joint_degree

        def slow_state():
            self.clock.sleep(.06)
            return read_state()

        with patch.object(self.sdk, 'rm_get_joint_degree', side_effect=slow_state):
            with self.assertRaisesRegex(RuntimeError, '下发前'):
                self.execute()
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_udp_workflow_avoids_slow_tcp_queries_during_control(self):
        from test_realman_realtime import RealtimeSDK
        from modules.robot_arm import realman_realtime
        sdk = RealtimeSDK()
        sdk.joint, sdk.pose, sdk.tool = self.sdk.joint, self.sdk.pose, self.sdk.tool
        self.sdk = sdk
        self.update_sdk_pose()
        read_state = sdk.rm_get_current_arm_state

        def state_query():
            if sdk.push['enable']:
                raise AssertionError('UDP 控制中不应发起 TCP 关节查询')
            return read_state()

        # 模拟 200 Hz UDP 接收，状态随模拟物理反馈变化。
        original_sleep = self.clock.sleep

        def sleep(duration):
            original_sleep(duration)
            if sdk.push['enable']:
                sdk.emit()

        config = self.config(robot_realtime_feedback=True, robot_feedback_ip='192.0.2.2', dt=.005)
        # 实机 IP 与测试推送源保持一致。
        config.robot_ip = '192.0.2.1'
        with patch.object(realman_realtime, 'time', self.clock), \
             patch.object(self.clock, 'sleep', side_effect=sleep), \
             patch.object(sdk, 'rm_get_current_arm_state', side_effect=state_query):
            data = self.execute(config)
        self.assertTrue(data['command_sent'].all())
        self.assertGreaterEqual(len(data['time']), 4)
        self.assertNotIn('robot_feedback_age_s', data)
        self.assertFalse(sdk.push['enable'])
        self.assertTrue(sdk.deleted and self.port.closed)

    def test_tcp_workflow_never_configures_udp_or_requeries_frames_in_cycle(self):
        from modules.robot_arm import realman
        start = realman.RealManRobotArm.start_servo
        def start_tcp(robot, **kwargs):
            result = start(robot, **kwargs)
            # 运行中只读关节角，不再查询完整状态；停止确认仍可查询规划状态。
            for name in ('rm_get_current_tool_frame', 'rm_get_current_work_frame',
                         'rm_get_joint_en_state', 'rm_get_current_arm_state'):
                self.sdk.__dict__[name] = lambda: self.fail('控制循环应当只读取关节角')
            return result
        with patch.object(realman.RealManRobotArm, 'start_servo', start_tcp), \
             patch.object(realman, 'RealtimeFeedback', side_effect=AssertionError('TCP 模式禁止 UDP')):
            data = self.execute(self.config(robot_realtime_feedback=False, dt=.005))
        self.assertTrue(data['command_sent'].all())
        self.assertNotIn('robot_feedback_age_s', data)
        self.assertTrue(self.sdk.deleted and self.port.closed)

    def test_slow_successful_send_is_logged_then_stopped(self):
        send = self.sdk.rm_movej_canfd

        def slow_send(*args):
            result = send(*args)
            self.clock.sleep(.06)
            return result

        with patch.object(self.sdk, 'rm_movej_canfd', side_effect=slow_send):
            with self.assertRaisesRegex(RuntimeError, '下发后'):
                self.execute()
        with np.load(self.path, allow_pickle=False) as archive:
            self.assertEqual(archive['command_sent'].tolist(), [True])
            self.assertGreaterEqual(archive['servo_duration_s'][0], .06)
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_full_adapter_readiness_check_still_honors_deadline(self):
        from modules.robot_arm import realman
        start = realman.RealManRobotArm.start_servo

        def full_checks(robot, **kwargs):
            kwargs['tcp_feedback'] = False  # 通用适配器仍支持逐条查询的完整检查模式。
            return start(robot, **kwargs)

        read_tool = self.sdk.rm_get_current_tool_frame
        queries = 0

        def delayed_tool():
            nonlocal queries
            queries += 1
            # connect、初始核对、MoveJ、到位核对、start_servo 之后是首次透传查询。
            if queries >= 6:
                self.clock.sleep(.06)
            return read_tool()

        with patch.object(self.sdk, 'rm_get_current_tool_frame', side_effect=delayed_tool), \
             patch.object(realman.RealManRobotArm, 'start_servo', full_checks):
            with self.assertRaisesRegex(Exception, '超|截止'):
                self.execute()
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.port.closed and self.sdk.deleted)

    def test_failed_robot_stop_is_reported_and_does_not_claim_disconnected(self):
        self.sdk.codes['stop'] = -1
        with self.assertRaisesRegex(RuntimeError, '清理'):
            self.execute()
        self.assertIn('cleanup_failed', self.metadata()['status'])
        self.assertTrue(self.port.closed)
        self.assertFalse(self.sdk.deleted)

    def test_translation_mode_checks_torque_before_masking_it(self):
        from modules.algorithm.force_compensation import ForceCompensator
        config = self.config(mode='translation')
        compensator = ForceCompensator([0, 0, 0], [0, 0, 0])
        with self.assertRaisesRegex(RuntimeError, '外力超限'):
            self.api.prepare_wrench(config, compensator, [0, 0, 0, 3, 0, 0], np.eye(4))
        wrench, applied = self.api.prepare_wrench(config, compensator, [1, 0, 0, .1, 0, 0], np.eye(4))
        np.testing.assert_allclose(wrench, [1, 0, 0, .1, 0, 0])
        np.testing.assert_allclose(applied, [1, 0, 0, 0, 0, 0])

    def test_existing_output_is_rejected_before_connecting(self):
        self.path.write_bytes(b'keep me')
        with self.assertRaises(ValueError):
            self.execute()
        self.assertEqual(self.sdk.calls, [])
        self.assertEqual(self.path.read_bytes(), b'keep me')

    def test_initial_movej_runs_before_wait_zero_and_servo(self):
        events = []
        move = self.sdk.rm_movej
        sleep = self.clock.sleep
        write = StreamingPort.write

        def record_move(*args):
            self.assertEqual(self.sdk.enabled, [1] * 6)
            events.append('movej')
            return move(*args)

        def record_sleep(duration):
            if duration == 5.:
                events.append('wait5')
            sleep(duration)

        def record_write(port, data):
            events.append('sensor_read')
            return write(port, data)

        with patch.object(self.sdk, 'rm_movej', side_effect=record_move), \
             patch.object(self.clock, 'sleep', side_effect=record_sleep), \
             patch.object(StreamingPort, 'write', new=record_write):
            data = self.execute(self.config(settle_time=5., initial_joint_rad=INITIAL_TARGET))
        moves = [call for call in self.sdk.calls if call[0] == 'movej']
        self.assertEqual(len(moves), 1)
        self.assertEqual(moves[0][2:], (20, 0, 0, 1))
        self.assertLess(events.index('movej'), events.index('wait5'))
        self.assertLess(events.index('wait5'), events.index('sensor_read'))
        self.assertTrue(data['command_sent'].all())
        np.testing.assert_allclose(data['actual_joint'][0], INITIAL_TARGET, atol=1e-14)

    def test_initial_movej_not_arrived_prevents_zero_and_servo(self):
        with self.assertRaisesRegex(RuntimeError, '初始 MoveJ 未到位'):
            self.execute(self.config(initial_joint_rad=INITIAL_TARGET), arrive=False)
        self.assertEqual(self.port.writes, [])
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.sdk.deleted)

    def test_initial_movej_failure_prevents_zero_and_servo(self):
        self.sdk.codes['move'] = -1
        with self.assertRaisesRegex(Exception, 'rm_movej'):
            self.execute()
        self.assertEqual(self.port.writes, [])
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertIn(('stop',), self.sdk.calls)
        self.assertTrue(self.sdk.deleted)

    def test_initial_movej_can_leave_singular_current_configuration(self):
        self.sdk.joint = [0.] * 6
        self.update_sdk_pose()
        data = self.execute(self.config(initial_joint_rad=INITIAL_TARGET))
        np.testing.assert_allclose(data['actual_joint'][0], INITIAL_TARGET, atol=1e-14)
        self.assertTrue(data['command_sent'].all())

    def test_initial_tcp_mismatch_prevents_zero_even_if_joints_arrived(self):
        read_state = self.sdk.rm_get_current_arm_state

        def wrong_tcp_after_move():
            code, state = read_state()
            if any(call[0] == 'movej' for call in self.sdk.calls):
                state['pose'][0] += .01
            return code, state

        with patch.object(self.sdk, 'rm_get_current_arm_state', side_effect=wrong_tcp_after_move):
            with self.assertRaisesRegex(RuntimeError, '初始 MoveJ 未到位'):
                self.execute(self.config(initial_joint_rad=INITIAL_TARGET))
        self.assertEqual(self.port.writes, [])
        self.assertFalse(any(call[0] == 'canfd' for call in self.sdk.calls))
        self.assertTrue(self.sdk.deleted)


if __name__ == '__main__':
    unittest.main()
