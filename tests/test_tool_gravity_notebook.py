"""末端工具标定 Notebook：独立载荷、退化姿态及现有补偿接口验证。"""
import ast
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from modules.algorithm.force_compensation import ForceCompensator
from modules.algorithm.kinematics import RM65Kinematics
from workflow.control.admittance.interaction_config import load_config


NOTEBOOK = Path(__file__).resolve().parents[1] / 'workflow/calibration/tool_gravity_identification.ipynb'


class ToolGravityNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not NOTEBOOK.exists():
            raise AssertionError('缺少末端工具重力辨识 Notebook')
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        cls.api = {}
        for cell in notebook['cells']:
            if 'calibration-api' in cell.get('metadata', {}).get('tags', []):
                exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), cls.api)

    def fixture(self):
        rotations = Rotation.from_euler('xyz', [
            [0, 0, 0], [90, 0, 0], [-90, 0, 0], [0, 90, 0],
            [0, -90, 0], [180, 0, 0], [35, -45, 70], [-40, 60, -20],
        ], degrees=True).as_matrix()
        gravity = np.array([.3, -.4, -7.8])
        com = np.array([.02, -.01, .08])
        force = np.einsum('nji,j->ni', rotations, gravity)
        # 独立分量式生成力矩，不复用 Notebook 的 skew/predict。
        fx, fy, fz = force.T
        torque = np.column_stack((com[1]*fz-com[2]*fy,
                                  com[2]*fx-com[0]*fz,
                                  com[0]*fy-com[1]*fx))
        bias = np.array([.4, -.2, .3, .01, -.02, .03])
        return rotations, np.column_stack((force, torque)) + bias, gravity, com, bias

    def test_recovers_tilted_gravity_com_and_six_axis_bias(self):
        rotations, wrench, gravity, com, bias = self.fixture()
        fit = self.api['identify_tool'](rotations, wrench)
        np.testing.assert_allclose(fit['gravity_base'], gravity, atol=1e-12)
        np.testing.assert_allclose(fit['com_sensor'], com, atol=1e-12)
        np.testing.assert_allclose(fit['bias_sensor'], bias, atol=1e-12)
        self.assertAlmostEqual(fit['mass_kg'], np.sqrt(61.09)/9.80665, places=10)
        np.testing.assert_allclose(self.api['predict_wrenches'](rotations, fit), wrench, atol=1e-12)

    def test_single_reference_tare_does_not_change_mass_or_com(self):
        rotations, wrench, gravity, com, _ = self.fixture()
        fit = self.api['identify_tool'](rotations, wrench - wrench[0])
        np.testing.assert_allclose(fit['gravity_base'], gravity, atol=1e-12)
        np.testing.assert_allclose(fit['com_sensor'], com, atol=1e-12)

    def test_identical_or_nearly_identical_orientations_are_rejected(self):
        rotations, wrench, *_ = self.fixture()
        for bad in (np.repeat(np.eye(3)[None], 8, axis=0),
                    Rotation.from_rotvec(np.arange(24).reshape(8, 3)*1e-10).as_matrix()):
            with self.subTest(), self.assertRaises(ValueError):
                self.api['identify_tool'](bad, wrench)

    def test_invalid_measurements_and_rotations_are_rejected(self):
        rotations, wrench, *_ = self.fixture()
        invalid = wrench.copy()
        invalid[0, 0] = np.nan
        bad_rotation = rotations.copy()
        bad_rotation[0, 0, 0] = 2
        for r, w in ((rotations[:2], wrench[:2]), (rotations, invalid),
                     (bad_rotation, wrench), (rotations, wrench[:, :3]),
                     (rotations, wrench.astype(complex) + 1j)):
            with self.subTest(), self.assertRaises(ValueError):
                self.api['identify_tool'](r, w)

    def test_identified_parameters_work_with_reference_tare_and_mount_offset(self):
        rotations, wrench, *_ = self.fixture()
        fit = self.api['identify_tool'](rotations, wrench)
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler('z', -30, degrees=True).as_matrix()
        mount[:3, 3] = [0, 0, .05]
        poses = np.repeat(np.eye(4)[None], len(rotations), axis=0)
        poses[:, :3, :3] = rotations @ mount[:3, :3].T
        comp = ForceCompensator(fit['gravity_base'], fit['com_sensor'],
                               sensor_to_tcp=mount, zero_pose=poses[0])
        for pose, raw in zip(poses, wrench - wrench[0]):
            np.testing.assert_allclose(comp.compensate(raw, pose), np.zeros(6), atol=1e-12)

    def capture_namespace(self, output_dir):
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        namespace = dict(np=np, datetime=datetime, timezone=timezone, json=json,
                         OUTPUT_DIR=Path(output_dir), DATA_MODE='hardware',
                         dataset=dict(source='hardware', records=[],
                                      zero_reference=dict(wrench_raw_mean=[.1]*6)))
        definitions = next(c for c in notebook['cells'] if c['id'] == 'tool-gravity-06')
        tree = ast.parse(''.join(definitions['source']))
        functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
                               type_ignores=[])
        exec(compile(functions, str(NOTEBOOK), 'exec'), namespace)
        capture_cell = next(c for c in notebook['cells'] if c['id'] == 'tool-gravity-07')
        return namespace, compile(''.join(capture_cell['source']), str(NOTEBOOK), 'exec')

    def test_reexecuting_manual_cell_records_one_pose_each_time_and_saves_both(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, cell = self.capture_namespace(directory)
            calls = []

            def read_pose(label, role):
                calls.append((label, role))
                return dict(label=label, role=role, wrench_mean=np.arange(6.), wrench_std=np.zeros(6))

            namespace['capture_pose'] = read_pose  # 仅替代硬件读数，不替代持久化与单元逻辑。
            with redirect_stdout(io.StringIO()):
                exec(cell, namespace)
                exec(cell, namespace)
            self.assertEqual(len(calls), 2)
            self.assertNotEqual(calls[0][0], calls[1][0])
            saved = json.loads(namespace['saved_data'].read_text(encoding='utf-8'))
            self.assertEqual(len(saved['records']), 2)
            self.assertEqual(len(namespace['dataset']['records']), 2)
            self.assertEqual(saved['records'][0]['wrench_mean'], [0, 1, 2, 3, 4, 5])
            np.testing.assert_allclose(saved['records'][0]['wrench_zeroed_mean'],
                                       [-.1, .9, 1.9, 2.9, 3.9, 4.9])

    def test_failed_hardware_read_does_not_add_a_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, cell = self.capture_namespace(directory)

            def failed_read(label, role):
                raise RuntimeError('采集失败')

            namespace['capture_pose'] = failed_read
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                exec(cell, namespace)
            self.assertEqual(namespace['dataset']['records'], [])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_demo_mode_does_not_read_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, cell = self.capture_namespace(directory)
            namespace['DATA_MODE'] = 'demo'

            def forbidden_read(label, role):
                self.fail('模拟模式不应读取硬件')

            namespace['capture_pose'] = forbidden_read
            with redirect_stdout(io.StringIO()):
                exec(cell, namespace)
            self.assertEqual(namespace['dataset']['records'], [])

    def test_manual_capture_requires_initial_zero_before_reading_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace, cell = self.capture_namespace(directory)
            namespace['dataset']['zero_reference'] = None
            namespace['capture_pose'] = lambda *args: self.fail('未初始化时不应采集')
            with self.assertRaisesRegex(ValueError, '初始化'):
                exec(cell, namespace)
            self.assertEqual(namespace['dataset']['records'], [])

    def initialization_namespace(self, *, move_fails=False):
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as directory:
            namespace, _ = self.capture_namespace(directory)
        config = load_config(tool_name='Arm_Tip')
        events = []
        model = RM65Kinematics(config.model)

        class Robot:
            def __init__(self, *args, **kwargs):
                self.joint = config.initial_joint_rad + .01

            def connect(self):
                events.append('connect')

            def disconnect(self):
                events.append('disconnect')

            def get_joint(self):
                return self.joint.copy()

            def get_pose(self):
                return model.forward(self.joint) @ config.tool_transform

            def is_enabled(self):
                return False

            def enable(self):
                events.append('enable')

            def move_joint(self, joint, **kwargs):
                events.append('move')
                if move_fails:
                    raise RuntimeError('MoveJ 失败')
                self.joint = np.array(joint)

        class Sensor:
            def __init__(self, *args, **kwargs):
                pass

            def initialize(self):
                events.append('sensor_initialize')

            def disconnect(self):
                events.append('sensor_disconnect')

            def read(self):
                events.append('read')
                return np.array([1., 2., -8., .1, .2, .3])

        namespace.update(config=config, Rotation=Rotation, RM65Kinematics=RM65Kinematics,
                         ExitStack=ExitStack, time=SimpleNamespace(sleep=lambda _: None, time=lambda: 0.),
                         STD_LIMIT=np.ones(6), JOINT_SPAN_LIMIT_RAD=.001)
        devices = {'modules.robot_arm': SimpleNamespace(RealManRobotArm=Robot),
                   'modules.forcesensor': SimpleNamespace(KunweiForceSensor=Sensor)}
        return namespace, config, events, devices

    def test_position_initialization_precedes_zero_and_returns_persistent_reference(self):
        namespace, config, events, devices = self.initialization_namespace()
        self.assertIn('initialize_position_and_zero', namespace)
        with patch.dict('sys.modules', devices):
            reference = namespace['initialize_position_and_zero']()
        np.testing.assert_allclose(reference['joint_rad'], config.initial_joint_rad)
        np.testing.assert_allclose(reference['wrench_raw_mean'], [1, 2, -8, .1, .2, .3])
        np.testing.assert_allclose(reference['post_zero_reading'], np.zeros(6), atol=1e-12)
        self.assertLess(events.index('move'), events.index('read'))
        self.assertIn('disconnect', events)
        self.assertIn('sensor_disconnect', events)

    def test_failed_initial_move_does_not_collect_zero_reference(self):
        namespace, _, events, devices = self.initialization_namespace(move_fails=True)
        self.assertIn('initialize_position_and_zero', namespace)
        with patch.dict('sys.modules', devices), self.assertRaisesRegex(RuntimeError, 'MoveJ'):
            namespace['initialize_position_and_zero']()
        self.assertNotIn('read', events)
        self.assertIn('disconnect', events)

    def test_notebook_calculation_uses_saved_zero_and_actual_initial_pose(self):
        rotations, wrench, gravity, com, _ = self.fixture()
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler('z', -30, degrees=True).as_matrix()
        mount[2, 3] = .05
        # 初始置零朝向与第一训练姿态不同，防止误用第一训练姿态作为 zero_pose。
        initial_pose = np.eye(4)
        initial_pose[:3, :3] = rotations[-1] @ mount[:3, :3].T
        records = [dict(role='train' if i < 6 else 'validation',
                        rotation_base_sensor=r, wrench_mean=w,
                        wrench_zeroed_mean=w-wrench[-1]) for i, (r, w) in enumerate(zip(rotations, wrench))]
        namespace = {**self.api, 'ForceCompensator': ForceCompensator, 'demo_truth': None,
                     'dataset': dict(source='hardware', sensor_to_tcp=mount,
                                     zero_reference=dict(tcp_pose=initial_pose), records=records),
                     'residuals': {'validation': np.zeros((2, 6))}}
        notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
        with redirect_stdout(io.StringIO()):
            for cell_id in ('tool-gravity-09', 'tool-gravity-13'):
                cell = next(c for c in notebook['cells'] if c['id'] == cell_id)
                exec(compile(''.join(cell['source']), str(NOTEBOOK), 'exec'), namespace)
        np.testing.assert_allclose(namespace['train_w'], wrench[:6]-wrench[-1], atol=1e-12)
        np.testing.assert_allclose(namespace['fit']['gravity_base'], gravity, atol=1e-12)
        np.testing.assert_allclose(namespace['fit']['com_sensor'], com, atol=1e-12)
        np.testing.assert_allclose(namespace['tcp_residuals'], np.zeros((2, 6)), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
