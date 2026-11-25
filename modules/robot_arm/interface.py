"""统一机器人契约、异常和基础校验；不依赖任何厂商 SDK。"""

from abc import ABC, abstractmethod
import math
from typing import Iterable, Sequence

import numpy as np


class RobotArmError(RuntimeError):
    """统一控制异常；code 保留厂商错误码，底层异常保留在 __cause__。"""

    def __init__(self, operation: str, message: str, *, code: int | None = None):
        self.operation = operation
        self.code = code
        super().__init__(f"{operation}: {message}" + (f" (code={code})" if code is not None else ""))


def finite_vector(values: Iterable[float], size: int, name: str) -> tuple[float, ...]:
    """将输入转为定长浮点元组，拒绝长度错误、NaN 和无穷值。"""
    try:
        if isinstance(values, (str, bytes)):
            raise ValueError
        result = tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须包含 {size} 个有限数值") from exc
    if len(result) != size or not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} 必须包含 {size} 个有限数值")
    return result


class RobotArm(ABC):
    """位置控制接口。控制失败抛出 RobotArmError，参数错误抛出 ValueError。

    关节角为弧度，位置为米，时间为秒。所有方法由调用方串行调用，
    等待当前调用返回后再调用下一个方法；不支持并发或异步调用。
    Servo 调度由调用方负责，单次发送返回不代表关节已到位。
    """

    @abstractmethod
    def connect(self) -> None:
        """建立连接，不自动使能；已连接时无操作。"""

    @abstractmethod
    def disconnect(self) -> None:
        """结束 Servo 并释放连接；重复调用允许。"""

    @abstractmethod
    def enable(self) -> None:
        """请求使能并等待实现层确认，不自动切换模式或清除故障。"""

    @abstractmethod
    def disable(self) -> None:
        """结束 Servo 后请求去使能。"""

    @abstractmethod
    def get_joint(self) -> tuple[float, ...]:
        """返回当前实际关节角（rad），顺序与 servo_joint 相同。"""

    @abstractmethod
    def get_pose(self) -> np.ndarray:
        """返回 T_base_tcp：4x4 SE(3) 矩阵，右上角位置单位为米。"""

    @abstractmethod
    def move_pose(self, tcp_pose: np.ndarray, move_velocity: float = 20) -> None:
        """以 4x4 T_base_tcp 为目标执行关节运动，阻塞到位；TCP 路径不保证直线。

        move_velocity 为本次运动的速度百分比，范围 (0, 100]，默认 20。
        """

    @abstractmethod
    def move_joint(self, q: Sequence[float], *, tcp_pose=None, move_velocity=20) -> None:
        """阻塞关节定位；q 为 rad，可同时指定米制 TCP 位姿；速度百分比，缩放100%。"""

    @abstractmethod
    def start_servo(self, *, period: float) -> None:
        """进入关节 Servo；period 为显式指定的目标下发周期（s）。"""

    @abstractmethod
    def servo_joint(self, q: Sequence[float]) -> None:
        """下发一个目标（rad），等待 SDK 调用返回；必须已进入 Servo，不等待到位。"""

    @abstractmethod
    def end_servo(self) -> None:
        """退出 Servo；已退出时无操作，不代表 disable。"""

    @abstractmethod
    def stop(self) -> None:
        """请求软件停止，并退出活跃的 Servo；不是硬件急停。"""
