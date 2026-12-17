"""固定参数导纳配置；不导入厂商 SDK、不访问硬件。"""
from dataclasses import dataclass, field, fields
import ipaddress
import json
from pathlib import Path

import numpy as np

from modules.algorithm.geometry import _finite_array, check_SE3
from modules.algorithm.kinematics import RM65Kinematics

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / 'workflow/configs/human_robot_interaction.json'


@dataclass
class InteractionConfig:
    """数组顺序为 XYZ/RxRyRz；所有参数使用 m、rad、s、N、N·m。"""

    robot_ip: str = '192.168.1.19'
    robot_port: int = 8080
    model: str = 'RM65-B'
    tool_name: str | None = None
    work_frame_name: str = 'Base'
    robot_realtime_feedback: bool = False
    robot_feedback_ip: str | None = None
    robot_feedback_port: int = 8089
    robot_feedback_max_age: float = .02
    robot_feedback_timeout: float = 2.
    serial_port: str = '/dev/ttyUSB0'
    sensor_baudrate: int = 460800
    sensor_timeout: float = .05
    sensor_frequency: float = 245.
    dt: float = .005
    duration: float = 60.
    initial_joint_rad: object = field(default_factory=lambda: [
        0.011658799103716498, -0.014852752125886447, 0.9682912173118308,
        -0.022828906066808857, 0.6174625540084141, 0.017767451901815574])
    initial_move_velocity: int = 20
    initial_joint_tolerance_deg: float = .1
    settle_time: float = 5.
    zero_samples: int = 100
    zero_joint_tolerance: float = .001
    mode: str = 'six_dof'
    mass: object = field(default_factory=lambda: [5., 5., 5., .02, .02, .02])
    damping: object = field(default_factory=lambda: [100., 100., 100., .4, .4, .4])
    deadband: object = field(default_factory=lambda: [.6, .6, .6, .03, .03, .03])
    force_limit: object = field(default_factory=lambda: [30., 30., 30., 2., 2., 2.])
    start_force_limit: object = field(default_factory=lambda: [2., 2., 2., .2, .2, .2])
    velocity_limit: object = field(default_factory=lambda: [.1, .1, .1, .3, .3, .3])
    max_joint_speed: float = .5
    max_translation: float = .15
    max_rotation: float = .5
    tracking_position: float = .02
    tracking_rotation: float = .1
    tracking_joint: float = .15
    model_position_tolerance: float = .003
    model_rotation_tolerance: float = .02
    max_cycle_time: float = .05
    gravity_base: object = field(default_factory=lambda: [0., 0., 0.])
    com_sensor: object = field(default_factory=lambda: [0., 0., 0.])
    sensor_to_tcp: object = field(default_factory=lambda: np.array(
        [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., .05], [0., 0., 0., 1.]]))
    tool_transform: object = field(default_factory=lambda: np.eye(4))

    def __post_init__(self):
        for name in ('robot_ip', 'work_frame_name', 'serial_port'):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{name} 必须为非空字符串')
        if self.tool_name is not None and (not isinstance(self.tool_name, str) or not self.tool_name.strip()):
            raise ValueError('tool_name 必须为非空字符串或 null')
        if not isinstance(self.robot_realtime_feedback, bool):
            raise ValueError('robot_realtime_feedback 必须为 bool')
        if self.robot_feedback_ip is not None:
            try:
                address = ipaddress.IPv4Address(self.robot_feedback_ip)
                if address.is_unspecified or address.is_multicast or address.is_loopback:
                    raise ValueError
            except ValueError as exc:
                raise ValueError('robot_feedback_ip 必须为连接机械臂的本机网卡 IPv4 或 None') from exc
        for name in ('robot_port', 'robot_feedback_port', 'sensor_baudrate', 'zero_samples', 'initial_move_velocity'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} 必须为正整数')
        if self.robot_port > 65535 or self.robot_feedback_port > 65535:
            raise ValueError('robot_port 和 robot_feedback_port 必须为 1–65535')
        if self.initial_move_velocity > 100:
            raise ValueError('initial_move_velocity 必须为 1–100 的整数百分比')
        if self.mode not in ('six_dof', 'translation'):
            raise ValueError('mode 必须为 six_dof 或 translation')
        self.initial_joint_rad = _finite_array(self.initial_joint_rad, (6,), 'initial_joint_rad').copy()
        RM65Kinematics(self.model).forward(self.initial_joint_rad)
        for name in ('sensor_timeout', 'sensor_frequency', 'dt', 'duration', 'zero_joint_tolerance',
                     'max_joint_speed', 'max_translation', 'max_rotation', 'tracking_position',
                     'tracking_rotation', 'tracking_joint', 'model_position_tolerance',
                     'model_rotation_tolerance', 'max_cycle_time', 'settle_time', 'initial_joint_tolerance_deg',
                     'robot_feedback_max_age', 'robot_feedback_timeout'):
            raw = getattr(self, name)
            if isinstance(raw, bool):
                raise ValueError(f'{name} 必须为有限实数')
            value = float(_finite_array(raw, (), name))
            if value < 0 or (value == 0 and name != 'settle_time'):
                raise ValueError(f'{name} 必须为有限正数；settle_time 允许为 0')
            setattr(self, name, value)
        if not .005 <= self.dt <= .01:
            raise ValueError('dt 必须为 0.005–0.010 s，与 RealMan 高跟随透传周期一致')
        if self.max_cycle_time < self.dt:
            raise ValueError('max_cycle_time 不得小于 dt')
        for name, size in (('mass', 6), ('damping', 6), ('deadband', 6), ('force_limit', 6),
                           ('start_force_limit', 6), ('velocity_limit', 6), ('gravity_base', 3),
                           ('com_sensor', 3)):
            setattr(self, name, _finite_array(getattr(self, name), (size,), name).copy())
        for name in ('mass', 'force_limit', 'start_force_limit', 'velocity_limit'):
            if np.any(getattr(self, name) <= 0):
                raise ValueError(f'{name} 必须逐轴严格为正')
        if np.any(self.damping < 0):
            raise ValueError('damping 必须非负')
        if np.any(self.deadband < 0) or np.any(self.deadband >= self.force_limit):
            raise ValueError('deadband 必须非负且小于 force_limit')
        if np.any(self.start_force_limit > self.force_limit):
            raise ValueError('start_force_limit 不得大于 force_limit')
        if np.any(self.dt * self.damping / self.mass >= 2):
            raise ValueError('dt*D/M 必须逐轴小于 2，满足当前 K=0 显式速度积分稳定条件')
        for name in ('sensor_to_tcp', 'tool_transform'):
            setattr(self, name, check_SE3(getattr(self, name)).copy())

    def as_dict(self):
        result = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = value.tolist() if isinstance(value, np.ndarray) else value
        return result


def load_config(path=DEFAULT_CONFIG, **overrides):
    values = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(values, dict):
        raise ValueError('配置根节点必须为 JSON 对象')
    values.update({key: value for key, value in overrides.items() if value is not None})
    try:
        return InteractionConfig(**values)
    except TypeError as exc:
        raise ValueError(f'配置字段错误：{exc}') from exc
