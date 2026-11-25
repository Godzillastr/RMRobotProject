# 几何转换功能设计说明

## 1. 模块概述

几何工具检查三维旋转矩阵与齐次位姿，并在旋转矩阵、旋转向量和欧拉角之间转换。

## 2. 设计思路

模块以齐次矩阵表达位姿，以旋转向量表达角位移。欧拉角用于厂商接口边界，内部旋转计算可直接使用矩阵与旋转向量。

## 3. 架构与依赖

导纳、运动学与机械臂适配器调用 `geometry.py`。矩阵校验使用 NumPy，旋转转换使用 SciPy 的 `Rotation`。

## 4. 对外接口与数据约定

| 接口 | 输入与默认值 | 返回值 |
| --- | --- | --- |
| `check_SO3(rotation)` | (3 × 3) 旋转矩阵 | 经校验的浮点数组 |
| `check_SE3(pose)` | (4 × 4) 齐次位姿矩阵，右上角前三行为平移 | 经校验的浮点数组 |
| `rotvec_to_SO3(rotvec)` | 三维旋转向量，模长为角度，单位 rad | (3 × 3) 旋转矩阵 |
| `SO3_to_rotvec(rotation)` | (3 × 3) 旋转矩阵 | 三维主值旋转向量，单位 rad，模长至多为 π |
| `euler_to_SO3(angles, degrees=False)` | 固定轴 XYZ 角，默认 rad，关键字 `degrees=True` 使用度 | (3 × 3) 旋转矩阵 |
| `SO3_to_euler(rotation, degrees=False)` | (3 × 3) 旋转矩阵 | 固定轴 XYZ 角，默认 rad，关键字 `degrees=True` 使用度 |

校验函数可能复用输入的浮点数组。转换返回新数组。平移的单位由调用者约定，项目位姿使用 m。

## 5. 实现细节

转换为浮点数组前检查是否有复数或被掩码的元素。齐次末行按输入精度逐元素检查，必须精确等于 `[0, 0, 0, 1]`。旋转块的正交性和行列式为 +1 使用绝对容差 `1e-7` 校验。固定轴 XYZ 按 X、Y、Z 顺序应用，矩阵为 `Rz @ Ry @ Rx`。

## 6. 状态、生命周期与并发

各函数无持久状态，可并行调用。调用期间应保持输入数组内容稳定。

## 7. 配置与平台兼容

算法依赖项目环境中的 NumPy 和 SciPy。欧拉角单位由调用处逐次指定。

## 8. 异常处理与日志

非法矩阵形状、非有限数值、复数、被掩码的元素和不符合旋转或齐次约束的矩阵抛出 `ValueError`。欧拉角万向节锁沿用 SciPy 的等价表示及告警。

## 9. 简单示例

```python
import numpy as np

from modules.algorithm.geometry import check_SE3, euler_to_SO3

pose = np.eye(4)
pose[:3, :3] = euler_to_SO3([0, 0, 90], degrees=True)
pose[:3, 3] = [0.2, 0, 0.5]
pose = check_SE3(pose)
```

## 10. 已知限制与扩展方向

欧拉角在奇异点存在多组等价解。旋转向量采用主值，跨越 π 时分量可能跳变。

## 11. 相关文件与参考资料

- [几何实现](../modules/algorithm/geometry.py)
- [运动学设计](kinematics_design.md)
- [导纳设计](admittance_design.md)
