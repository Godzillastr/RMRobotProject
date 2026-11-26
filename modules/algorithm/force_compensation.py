"""静态工具重力补偿及六维力坐标变换；无设备访问。"""
import numpy as np

from .geometry import _finite_array, check_SE3


def _finite(result):
    if not np.isfinite(result).all():
        raise ValueError('力变换或重力补偿产生非有限数值')
    return result


def transform_wrench(wrench, target_from_source):
    """T_target_source 将源原点的力变到目标原点；力矩含 t×(R f)。"""
    wrench = _finite_array(wrench, (6,), 'wrench')
    transform = check_SE3(target_from_source)
    with np.errstate(over='ignore', invalid='ignore'):
        force = transform[:3, :3] @ wrench[:3]
        torque = transform[:3, :3] @ wrench[3:] + np.cross(transform[:3, 3], force)
    return _finite(np.r_[force, torque])


class ForceCompensator:
    """将传感器读数补偿后变换为基座表达、TCP 原点的外力。

    gravity_base 为包含工具质量的重力向量（N），com_sensor 为传感器原点
    到工具质心的向量（m）。sensor_to_tcp 是 T_tcp_sensor，默认单位矩阵。
    zero_pose 是带载无接触置零时的 T_base_tcp：提供时只扣除之后的重力变化；
    None 表示读数未扣除参考重力，需要扣除完整重力。驱动零偏不重复扣除。
    """

    def __init__(self, gravity_base, com_sensor, *, sensor_to_tcp=None, zero_pose=None):
        self._gravity = _finite_array(gravity_base, (3,), 'gravity_base').copy()
        self._com = _finite_array(com_sensor, (3,), 'com_sensor').copy()
        self._mount = check_SE3(np.eye(4) if sensor_to_tcp is None else sensor_to_tcp).copy()
        rotation, offset = self._mount[:3, :3], self._mount[:3, 3]
        x, y, z = offset
        cross_offset = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        self._wrench_transform = np.zeros((6, 6))
        self._wrench_transform[:3, :3] = rotation
        self._wrench_transform[3:, 3:] = rotation
        self._wrench_transform[3:, :3] = cross_offset @ rotation
        self._zero_gravity = np.zeros(6) if zero_pose is None else self.gravity_wrench(zero_pose)

    def _gravity_at_rotation(self, rotation):
        with np.errstate(over='ignore', invalid='ignore'):
            force = (rotation @ self._mount[:3, :3]).T @ self._gravity
            return _finite(np.r_[force, np.cross(self._com, force)])

    def gravity_wrench(self, tcp_pose):
        """当前姿态下传感器坐标系、传感器原点处的完整重力六维力。"""
        return self._gravity_at_rotation(check_SE3(tcp_pose)[:3, :3])

    def compensate(self, measured_wrench, tcp_pose):
        reading = _finite_array(measured_wrench, (6,), 'measured_wrench')
        pose = check_SE3(tcp_pose)
        gravity = self._gravity_at_rotation(pose[:3, :3])
        with np.errstate(over='ignore', invalid='ignore'):
            external_tcp = self._wrench_transform @ _finite(reading - (gravity - self._zero_gravity))
            # 只旋转表达方向；力矩参考点仍是 TCP，不移到机器人基座原点。
            result = np.r_[pose[:3, :3] @ external_tcp[:3], pose[:3, :3] @ external_tcp[3:]]
        return _finite(result)
