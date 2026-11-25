# 机械臂模块设计说明

## 1. 模块概述

[RealManRobotArm](../modules/robot_arm/realman.py) 实现从法奥项目原样保留的
[RobotArm](../modules/robot_arm/interface.py)，封装睿尔曼 API2，不让调用方处理厂商单位、状态码和句柄。
当前支持官方参数页列出的 RM65 六轴型号，未扩展到 RM75 或其他构型。

## 2. 设计思路

阻塞定位交由控制器规划，Servo 使用关节角完全透传。保持会话接口便于统一调用，
但不调用并不存在的法奥 ServoMoveStart/End。连接只验证当前型号与坐标系，不自动切换配置。

## 3. 架构与依赖

`RobotArm → RealManRobotArm → vendor.realman → 官方 API2`。
几何转换依赖 NumPy/SciPy，限位及可选位姿一致性检查依赖 RM65Kinematics。
SDK 来源、原生库及进程初始化见 [供应商说明](../vendor/realman/README.md)。

## 4. 对外接口与数据约定

构造器：`RealManRobotArm(ip, *, model, tool_name, work_frame_name='Base', port=8080, state_timeout=2.0)`。
必须显式选择 `RM65-B`、`RM65-B-V`、`RM65-6FB`、`RM65-6FB-V`、`RM65-6F` 中一种。
`tool_name` 为实机当前工具名称；工作系名称还必须对应与基座重合的零变换。

| 接口 | 约定 |
| --- | --- |
| connect / disconnect | 幂等；连接不使能；断开先结束活跃 Servo，再释放句柄，不自动去使能 |
| enable / disable | 逐轴请求并轮询确认全部六轴达到目标；disable 先请求停止；不清故障 |
| is_enabled | 读取六轴状态；任一轴未使能返回 False；读取失败抛异常 |
| get_joint | 返回六个 rad 的 tuple，关节顺序 J1–J6 |
| get_pose | 返回 T_base_tcp 4×4 SE(3) 独立数组，平移 m |
| move_joint(q, *, tcp_pose=None, move_velocity=20) | rad 关节目标，阻塞 MoveJ；可选 tcp_pose 必须与当前工具下的模型正解一致 |
| move_pose(T, move_velocity=20) | 关节空间运动到 TCP 目标，阻塞到位；路径不保证直线 |
| start_servo(*, period) | 进入本地主机会话；period 取 0.005–0.010 s；不启动后台线程 |
| servo_joint(q) | 单次高跟随完全透传；不等待到位；需要 Servo 会话及全部使能 |
| end_servo / stop | 请求 rm_set_arm_stop，再轮询无规划及 50 ms 关节静止窗口；成功后退出 Servo，不掉使能；不是硬件急停 |

公共 interface.py 签名不变。API2 速度参数只接受 1–100 整数，因此本实现显式拒绝小数百分比，
避免静默取整改变用户请求；这是相较公共浮点百分比契约的厂商限制。
所有方法须串行调用，无并发/异步支持。

## 5. 实现细节

关节 rad/deg 用 NumPy 转换；SDK TCP 位姿本身采用 m 和固定轴 XYZ 欧拉角 rad，
通过 SciPy Rotation 转换成矩阵。连接时读取 `rm_get_robot_info()`，校验
`arm_dof=6`、`arm_model='RM_65'`，`force_type` 与所选型号后缀一致。
若新版控制器改变末端命名，当前实现拒绝不匹配，不猜测物理末端尺寸。
四代固件可能将一体式 6FB 改名为 6F，而旧分体式 6F 的 d6 不同；
对四代公开返回为 6F/6F-V 的情况直接拒绝连接，不把它自动配成旧型号。

`rm_movej/rm_movej_p` 固定 `r=0, connect=0, block=1`，使用三线程模式的阻塞语义。
servo 使用 `rm_movej_canfd(..., True, 0, 0, 0)`。
适配器按第三代文档的 200 Hz 上限保守限制周期，即使新型号 SDK 描述支持更高频率也不自动放宽。
关节目标校验官方位置范围；move_pose 的可达性和规划限位由控制器处理。

读取 TCP 和每次运动前检查工具/工作坐标系，连接期间不允许改变 TCP 偏置。
工具变换是法兰到 TCP；算法需要同一工具时应传入与实机匹配的 tool_transform。

## 6. 状态、生命周期与并发

构造 → connect → 按需 enable → 定位或 Servo → stop/end_servo → 按需 disable → disconnect。
构造和模块导入无连接。Servo 中拒绝阻塞定位；停止失败保留会话与句柄，供重试。
释放失败保留句柄，不伪装为已断开。连接验证失败尝试释放；失败信息保留在日志和异常链中。
创建句柄之前抛异常时不尝试删除不存在的句柄，允许后续重新连接。
SDK 创建阶段若未初始化 arm_dof，即使第二次信息查询可能成功，也拒绝连接并清理。
SDK 的失败句柄为 -1，id=0 按有效句柄处理。

阻塞运动调用前标记可能仍在运动，只有收到阻塞到位成功才清除；回执丢失或 SDK 抛错后，
disconnect 必须先停止并确认，不能只删连接。透传开始下发后持续保留运动标记直到确认停止。
stop 逐次查询规划状态和实际关节角，要求无规划且连续至少 50 ms 的采样中，
所有关节相对静止窗口起点的变化不超过 0.001°，才清除运动标记和 Servo 会话。
不复用主机缓存。仅无规划状态不能证明不经规划的透传停止。

## 7. 配置与平台兼容

项目环境为 Robot_env / CPython 3.12 x64。型号参数见
[rm65.json](../modules/robot_arm/configs/rm65.json)。IP、工具名、工作系均需按现场配置。
state_timeout 是轮询确认窗口，不会覆盖 SDK 底层每次通信本身的超时。
停止确认包含 50 ms 静止窗口，因此构造时拒绝 state_timeout ≤ 0.05 s；还应为网络往返留出余量。
停止指令已发送但尚未确认时，禁止任何新运动；只允许停止、结束会话、断开等清理重试。
不会自动修改控制器模式、工作系、工具、硬件参数或系统实时调度。

## 8. 异常处理与日志

参数无效抛 ValueError；关节超限抛 JointLimitError；通信、状态、帧格式和控制器错误抛
RobotArmError，code 保留 SDK 非零返回码，底层异常位于 __cause__。
logger 记录连接、断开和清理异常，不逐周期打印。全局日志由 modules 初始化。

## 9. 简单示例

以下仅构造，不连接设备；工具名为示例：

```python
from modules.robot_arm import RealManRobotArm
robot = RealManRobotArm('192.168.1.18', model='RM65-B', tool_name='Arm_Tip')
# 实机操作前确认型号、工具、网络和现场，再显式调用 connect()/enable()。
```

## 10. 已知限制与扩展方向

未连接真机验证。每次 Servo 前有使能与坐标系读取，网络往返会占用周期；
period 是声明目标，不是可达频率保证。无插值、主机 watchdog、轨迹平滑或调度线程。
原生 SDK 的通信线程由进程初始化管理。停止确认仅基于有限 SDK 反馈与上述容差，
不排除低于容差的缓慢运动、反馈间的运动或控制器反馈异常，不能替代物理停止测量。
MDH 是设计参数，真机 TCP 与模型的一致性仍需现场核对，不能据此宣称绝对定位精度。

## 11. 相关文件与参考资料

[接口](../modules/robot_arm/interface.py)、[适配器](../modules/robot_arm/realman.py)、
[运动学](kinematics_design.md)、[官方 API2](https://github.com/RealManRobot/RM_API2)、
[第三代 Python 文档](https://develop.realman-robotics.com/robot/apipython/classes/roboticArm/)。
