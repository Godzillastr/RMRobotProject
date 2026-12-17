# 导纳控制功能设计说明

## 1. 模块概述

`AdmittanceModel` 把 TCP 六维力转换为位姿、速度和加速度。`AdmittanceController` 进一步通过 RM65 几何雅可比计算候选关节指令。

## 2. 设计思路

六个基座方向采用对角、固定的质量、阻尼和刚度。固定时间步先更新速度，再用更新后的速度积分位姿。关节级控制器仅在求解和限位检查成功后提交模型状态。

## 3. 架构与依赖

| 文件或组件 | 职责 | 依赖 |
| --- | --- | --- |
| `admittance.py` | 笛卡尔导纳、状态与速度检查 | NumPy、SciPy、几何工具 |
| `admittance_controller.py` | 计算 TCP 正解和雅可比、求解关节速度、验证候选关节指令 | 笛卡尔导纳、RM65 运动学 |

## 4. 对外接口与数据约定

| 接口 | 输入与默认值 | 返回值 |
| --- | --- | --- |
| `AdmittanceModel(initial_pose, mass, damping, stiffness, dt, *, velocity_limits=None)` | 初始位姿、三个六维向量、正的周期（s），笛卡尔速度默认每轴限值 1.5 | 模型，初始速度为零 |
| `AdmittanceModel.step(measured_wrench, target_pose, *, ...)` | 补偿后力和目标位姿。可选 `desired_wrench`、`feedforward_wrench`、`target_velocity`、`target_acceleration`，默认各轴为零。`command_pose` 可覆盖本步计算起点，默认使用模型位姿 | `AdmittanceResult(pose, velocity, acceleration)` |
| `AdmittanceModel.reset(initial_pose, *, initial_velocity=None)` | 初始位姿，速度默认各轴为零 | 更新已提交的位姿和速度 |
| `AdmittanceController(model, initial_pose, mass, damping, stiffness, dt, *, tool_transform=None, velocity_limits=None, max_joint_speed=1.5)` | RM65 运动学、导纳参数、法兰到 TCP 的变换（默认单位矩阵）和关节速度上限（rad/s） | 控制器 |
| `AdmittanceController.forward(joint)` | 六轴角度（rad） | 含工具变换的 `T_base_tcp` |
| `AdmittanceController.reset(initial_pose, *, initial_velocity=None)` | 当前 TCP 位姿，速度默认各轴为零 | 重置内部导纳状态 |
| `AdmittanceController.step(command_joint, measured_wrench, target_pose, *, ...)` | 上一条指令的六轴角度（rad）、力和目标位姿，可选力、速度和加速度与模型相同，计算起点取 `command_joint` 的 TCP 正解 | 导纳结果及 `joint`（rad）、`joint_velocity`（rad/s）、`command_pose`（候选关节角的 TCP 正解） |

位姿均为 `T_base_tcp`，平移单位 m。力以基坐标系表达并作用于同一 TCP，顺序为 `[Fx, Fy, Fz, Mx, My, Mz]`，单位为 N 和 N·m。速度及加速度先线性、后角向，分别以 m/s、rad/s 和 m/s²、rad/s² 表达。结果数组由调用者持有。

## 5. 实现细节

误差 (e) 的平移部分为目标位置减当前指令位置，角向部分为 `R_target @ R_current.T` 的主值旋转向量。逐轴计算加速度 `a = a_d + (F - F_d + F_ff + D * (v_d - v) + K * e) / M`。先求 `v_next = v + a * dt`，再求 `p_next = p + v_next[:3] * dt` 和 `R_next = Exp(v_next[3:] * dt) @ R`。旋转增量左乘是因为角速度在基座坐标系表达。

控制器求解 `J @ joint_velocity = v_next`，然后按 `joint + joint_velocity * dt` 计算候选关节角。返回的 `pose` 来自导纳积分，`command_pose` 来自候选关节角正解。两者可能存在一阶线性化误差。

## 6. 状态、生命周期与并发

模型保存最后提交的导纳位姿和速度。单个模型或控制器实例用锁串行执行 `step` 和 `reset`。控制器独占其内部模型，候选计算任一环节失败时保留上次提交状态。控制器的 `forward` 只读运动学配置，可并行执行。调用期间应保持输入稳定。应用负责按照实际下发顺序传回关节指令并调度控制周期。停止或指令下发失败后，应用可用当前 TCP 位姿显式重置导纳速度。

## 7. 配置与平台兼容

质量与六轴速度限值须严格为正，阻尼与刚度须非负，配置在构造时复制。平移与旋转方向的质量单位分别为 kg 和 kg·m²，阻尼为 N·s/m 和 N·m·s/rad，刚度为 N/m 和 N·m/rad。关节位置边界由具体运动学对象提供。

## 8. 异常处理与日志

非法输入抛出 `ValueError`。奇异雅可比、条件数大于 `1e8` 或数值计算失败抛出 `AdmittanceError`。笛卡尔速度、关节速度和关节位置越界分别抛出 `AdmittanceVelocityLimitError`、`JointVelocityLimitError`、`MotionLimitError`，均继承 `AdmittanceError`。计算结果与限值直接按浮点值比较，恰等于限值时通过。数学上恰等于速度上限的结果仍可能因浮点舍入超限，调用方应为目标速度留出裕度。

## 9. 简单示例

固定 M/D、K=0 的六自由度真实设备工作流见
[workflow/control/admittance/README.md](../workflow/control/admittance/README.md) 和
[human_robot_interaction.py](../workflow/control/admittance/human_robot_interaction.py)。默认只离线检查，
参数直接在 `main()` 开头修改，实际连接通过 `hardware=True` 启动；启动软件置零、力变换/重力补偿、周期调度、
实际状态检查和退出记录由工作流负责。
工作流先按需使能，以 20% 速度 MoveJ 到配置初始关节目标，等待 5 秒，核对
实际关节角及控制器 TCP 到位后才进行软件置零和导纳控制；位置参数在 main 中设置。

```python
import numpy as np

from modules.algorithm import AdmittanceModel

initial_pose = np.eye(4)
model = AdmittanceModel(initial_pose, np.ones(6), np.zeros(6), np.zeros(6), 0.1)
result = model.step([2, 0, 0, 0, 0, 0], initial_pose)
```

## 10. 已知限制与扩展方向

半隐式积分的稳定性和精度取决于周期、质量、阻尼及刚度。数值限位适用于计算步，实际速度、跟踪、碰撞和实时调度由调用方及设备控制系统处理。

## 11. 相关文件与参考资料

- [导纳模型](../modules/algorithm/admittance.py)
- [关节导纳控制器](../modules/algorithm/admittance_controller.py)
- [几何转换设计](geometry_design.md)
- [RM65 运动学设计](kinematics_design.md)
