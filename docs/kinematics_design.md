# 运动学功能设计说明

## 1. 模块概述

`RM65Kinematics` 计算 RM65 六轴机械臂的基座到法兰位姿和几何雅可比，支持指定工具参考点。

## 2. 设计思路

正运动学使用睿尔曼发布的改进 Denavit–Hartenberg（MDH）模型。雅可比由相同变换链上的关节轴和工具参考点计算。

## 3. 架构与依赖

`kinematics.py` 在实例化时读取项目的 `rm65.json`。NumPy 提供矩阵和向量运算，几何工具校验可选工具变换。

## 4. 对外接口与数据约定

| 接口 | 输入与默认值 | 返回值 |
| --- | --- | --- |
| `RM65Kinematics(model)` | 型号字符串，须匹配配置中的五个型号之一 | 该型号的运动学对象 |
| `joint_limits` | 属性 | (6 × 2) 数组副本，每行为 `[下限, 上限]`，单位 rad |
| `forward(q)` | J1 至 J6 的机械零位参照角，形状 `(6,)`，单位 rad | `T_base_flange`，平移单位 m |
| `jacobian_geometric(q, tool_transform=None)` | 相同关节角；可选 `T_flange_tcp`，默认参考点在法兰原点 | (6 × 6) 几何雅可比，乘以关节速度后依次为基座表达的线速度（m/s）和角速度（rad/s） |

## 5. 实现细节

第 (i) 段变换按 `Rx(alpha[i]) @ Tx(a[i]) @ Rz(q[i] + offset[i]) @ Tz(d[i])` 计算。固定 X 轴变换之后得到关节原点 (o_i) 和关节轴 (z_i)，均在基坐标系表达。令 (p) 为工具或法兰参考点，第 (i) 列的线速度部分为 `cross(z_i, p - o_i)`，角速度部分为 (z_i)。工具变换从右侧乘到法兰位姿。

## 6. 状态、生命周期与并发

构造后计算参数保持固定。正解和雅可比的计算局部变量独立，同一实例可并行调用。调用期间应保持输入稳定。

## 7. 配置与平台兼容

配置中的长度用米，角度用度，在构造时转为弧度。所有型号的关节边界为 J1 至 J6 的 ±178°、±130°、±135°、±178°、±128° 和 ±360°，端点可取。

| 型号 | 第六段长度 (d_6)（m） |
| --- | ---: |
| RM65-B | 0.144 |
| RM65-B-V | 0.1668 |
| RM65-6FB | 0.1612 |
| RM65-6FB-V | 0.184 |
| RM65-6F | 0.1725 |

## 8. 异常处理与日志

未知型号、非法关节向量、关节位置超限或工具矩阵非法时抛出 `ValueError`。几何雅可比接口也返回奇异构型的矩阵，求解关节速度时由导纳控制器检查条件数。

## 9. 简单示例

```python
from modules.algorithm import RM65Kinematics

model = RM65Kinematics("RM65-B")
joint = [0.2, -0.4, 0.5, 0.3, -0.6, 0.7]
flange = model.forward(joint)
jacobian = model.jacobian_geometric(joint)
```

## 10. 已知限制与扩展方向

结果基于名义 MDH 参数。实际基座、工具坐标和几何误差需在对应真机上核对。

## 11. 相关文件与参考资料

- [运动学实现](../modules/algorithm/kinematics.py)
- [型号配置](../modules/robot_arm/configs/rm65.json)
- [睿尔曼 RM65 系列参数及 D-H 模型](https://develop.realman-robotics.com/robot/robotParameter/RM65OntologyParameters/)
