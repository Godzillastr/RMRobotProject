"""位姿校验和算法所需的旋转表达转换。"""

import numpy as np
from scipy.spatial.transform import Rotation


def _contains_complex_or_masked_value(value):
    if np.ma.is_masked(value):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_complex_or_masked_value(item) for item in value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return any(_contains_complex_or_masked_value(item) for item in value.flat)
    return np.iscomplexobj(value)


def _validated_arrays(value, shape, name):
    message = f"{name} 必须是形状 {shape} 的有限实数数组"
    try:
        # 转换到浮点前检查原始元素，避免对象数组或嵌套序列丢失虚部和掩码。
        if _contains_complex_or_masked_value(value):
            raise ValueError("输入含复数或被掩码的值")
        source = np.asarray(value)
        array = np.asarray(source, dtype=float)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(message) from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(message)
    return source, array


def _finite_array(value, shape, name):
    _, array = _validated_arrays(value, shape, name)
    return array


def check_SO3(rotation) -> np.ndarray:
    """检查正交性及行列式，返回浮点旋转矩阵。"""
    rotation = _finite_array(rotation, (3, 3), "SO3")
    atol = 1e-7
    # 原校验 rtol=0，直接比较同样的绝对误差，减少每周期 isclose/allclose 的开销。
    if (np.any(np.abs(rotation) > 1 + atol)
            or np.any(np.abs(rotation.T @ rotation - np.eye(3)) > atol)
            or abs(np.linalg.det(rotation) - 1) > atol):
        raise ValueError("SO3 必须正交且行列式为 +1")
    return rotation


def check_SE3(pose) -> np.ndarray:
    """检查平移、旋转和齐次末行，返回浮点位姿矩阵。"""
    source, pose = _validated_arrays(pose, (4, 4), "SE3")
    if not np.array_equal(source[3], [0, 0, 0, 1]):
        raise ValueError("SE3 的末行必须为 [0, 0, 0, 1]")
    check_SO3(pose[:3, :3])
    return pose


def rotvec_to_SO3(rotvec) -> np.ndarray:
    """旋转向量转旋转矩阵，向量方向为轴，模长为弧度。"""
    rotation = Rotation.from_rotvec(_finite_array(rotvec, (3,), "rotvec")).as_matrix()
    return check_SO3(rotation)


def SO3_to_rotvec(rotation) -> np.ndarray:
    """旋转矩阵转主值旋转向量，模长不大于 π。"""
    return Rotation.from_matrix(check_SO3(rotation)).as_rotvec()


def euler_to_SO3(angles, *, degrees=False) -> np.ndarray:
    """按固定轴 XYZ 顺序旋转，默认输入弧度。"""
    return Rotation.from_euler(
        "xyz", _finite_array(angles, (3,), "euler"), degrees=degrees
    ).as_matrix()


def SO3_to_euler(rotation, *, degrees=False) -> np.ndarray:
    """返回固定轴 XYZ 欧拉角，默认输出弧度。"""
    return Rotation.from_matrix(check_SO3(rotation)).as_euler("xyz", degrees=degrees)
