"""睿尔曼 RM65 六轴机械臂的 MDH 正运动学。"""

import json
from pathlib import Path

import numpy as np

from .geometry import _finite_array, check_SE3


_CONFIG_PATH = Path(__file__).resolve().parents[1] / "robot_arm" / "configs" / "rm65.json"


class RM65Kinematics:
    """使用指定 RM65 型号计算法兰位姿和基座表达的几何雅可比。"""

    def __init__(self, model: str):
        config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        variants = config["model_variants"]
        if not isinstance(model, str) or model not in variants:
            raise ValueError(f"未知 RM65 型号 {model!r}，可选型号为 {', '.join(variants)}")
        self._joint_limits = np.deg2rad(config["joint_limits_degrees"])
        self._offset = np.deg2rad(config["offset_degrees"])
        self._d = np.array([*config["d_1_to_5_m"], variants[model]])
        self._fixed = np.empty((6, 4, 4))
        for index, (a, alpha) in enumerate(zip(config["a_m"], np.deg2rad(config["alpha_degrees"]))):
            cosine, sine = np.cos(alpha), np.sin(alpha)
            self._fixed[index] = [
                [1, 0, 0, a],
                [0, cosine, -sine, 0],
                [0, sine, cosine, 0],
                [0, 0, 0, 1],
            ]

    @property
    def joint_limits(self) -> np.ndarray:
        """形状为 (6, 2) 的关节下限和上限副本，单位 rad。"""
        return self._joint_limits.copy()

    def _chain(self, q):
        joint = _finite_array(q, (6,), "q")
        if np.any(joint < self._joint_limits[:, 0]) or np.any(joint > self._joint_limits[:, 1]):
            raise ValueError("q 超出 RM65 关节位置范围")
        pose = np.eye(4)
        origins = np.empty((6, 3))
        axes = np.empty((6, 3))
        for index, theta in enumerate(joint + self._offset):
            # MDH 先应用固定的 X 轴变换，再沿当前 Z 轴旋转和平移。
            pose = pose @ self._fixed[index]
            origins[index] = pose[:3, 3]
            axes[index] = pose[:3, 2]
            cosine, sine = np.cos(theta), np.sin(theta)
            joint_transform = np.array([
                [cosine, -sine, 0, 0],
                [sine, cosine, 0, 0],
                [0, 0, 1, self._d[index]],
                [0, 0, 0, 1],
            ])
            pose = pose @ joint_transform
        return pose, origins, axes

    def forward(self, q) -> np.ndarray:
        """机械零位参照的关节角 (6,) 转基座到法兰位姿，单位 rad 和 m。"""
        pose, _, _ = self._chain(q)
        return pose

    def jacobian_geometric(self, q, *, tool_transform=None) -> np.ndarray:
        """计算基座表达的 [线速度, 角速度] 雅可比，参考点为 TCP 或法兰。"""
        return self.forward_and_jacobian(q, tool_transform=tool_transform)[1]

    def forward_and_jacobian(self, q, *, tool_transform=None):
        """共用一次 MDH 链，同时计算 TCP 位姿和基座表达的几何雅可比。"""
        flange, origins, axes = self._chain(q)
        try:
            with np.errstate(over="raise", invalid="raise"):
                tcp = flange if tool_transform is None else flange @ check_SE3(tool_transform)
                linear = np.cross(axes, tcp[:3, 3] - origins)
        except FloatingPointError as exc:
            raise ValueError("工具变换产生非有限的几何雅可比") from exc
        return tcp, np.vstack((linear.T, axes.T))
