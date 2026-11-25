# Gaia 机械手模块

调用关系：`examples → modules.hand → vendor.gaia → HandSDK 1.1.1 → GaiaHand20 单手`。
SDK 来源、平台和日志行为见 [供应商说明](../vendor/gaia/README.md)。
模块导入和构造不加载 SDK、不连接；connect 才创建 SDK 对象并连接。
本次没有迁入旧项目的动画、重定向算法、Notebook 执行器和解释器绝对路径。

## 基础接口

```python
from modules.hand import GaiaHand, HandError, TrajectoryPlayer
hand = GaiaHand('/dev/ttyACM0', side='right', state_timeout=2.0)
```

| 接口 | 约定 |
| --- | --- |
| `connect()` | 幂等连接，不回零、不使能 |
| `disconnect()` | 关闭通信；调用方先显式 disable，不自动运动 |
| `is_connected()` | 查询 SDK 连接状态 |
| `enable()` / `disable()` | 逐轴使能 / 广播下使能，并读取电机反馈确认 |
| `enable_motor(motor_id, enabled=True)` | 1–16 号电机单轴控制及反馈确认 |
| `is_enabled()` | 查询全部电机，在线、fsm_state=7、error_code=0 才算已使能 |
| `get_motor_status(motor_id)` | 状态字典；缺少在线反馈抛异常 |
| `get_joint_positions()` | 同步读取 16 个主动关节角，返回 tuple，rad |
| `get_joint_limits()` | 按 joint_names 返回 16 对 `(min,max)`，rad，使用 SDK 当前限位 |
| `set_position_filter(level)` | 广播设置低通等级 0–5；仅确认提交 |
| `move_joints(q, speed=1.0)` | 16 个有限 rad，检查当前限位；广播只接受兼容参数 speed=1，不设置电机速度；只提交目标 |
| `wait_commands(timeout=2.0)` | 等待预期位置帧的主机发送，报告后台错误；不确认设备到位 |
| `mechanical_zero()` | 一次发送用户提供的厂家帧，不使能、不重试、不修改零点、不等待 |
| `software_zero()` | 独立调用 SDK hand_zero，检查提交失败，不等待到位 |

操作成功通常返回 None，查询返回对应数据。SDK 明确失败与反馈缺失抛 HandError，
输入错误抛 ValueError，固定私有能力缺失抛 NotImplementedError；底层异常也可能继续上抛。
机械手对象的方法须串行调用。运动前要求本会话已确认全部电机使能；
逐帧不再次读取 16 轴状态，以免阻塞轨迹。本地缓存不能保证设备随后无故障，业务需按需监控。

主动关节顺序：拇指 J1–J4，其余食指、中指、无名指、小指各 J1–J3。
joint_names 使用 right/left 前缀。模型中另外四个关节是被动联动，不额外下发。

## 两种回零

机械回零帧：

```text
55 AA 00 14 FE 00 00 00 00 00 00 00 00 00 03 00 2D EF 00 00
```

仅支持 GaiaHand20 单手已连接对象，复用现有 SDK 链路。
正常返回只表示发送接口返回；没有设备完成确认。该操作清除本地使能就绪记录，
调用方安排等待后再显式 enable。固定等待秒数不能解释为完成检测。
不要在前一段运动仍有待发送命令时交错发送机械回零。

software_zero 是 SDK 的软件零角度运动，与机械回零独立；不自动使能，不触发机械回零。

## 轨迹回放

```python
player = TrajectoryPlayer.load('轨迹目录')
summary = player.validate()       # 离线，不加载 SDK
# 调用方先连接，按需机械回零并等待，再使能
report = player.play(hand)        # 阻塞，不自动回零、下使能或断开
```

兼容旧项目目录中的 trajectory.npz 和 manifest.json：

- NPZ：times(N,)、controls(N,16)、valid(N,) bool、frame_numbers(N,) 整数。
- JSON：handedness、units.angle=rad、units.time=s、control_names、joint_names、joint_limits_rad。
- 时间戳须有限、非负、严格递增；至少一帧有效；按名称重排控制列；有效帧检查记录限位。
- 开播前再检查设备侧别、整段目标相对于 SDK 当前限位，以及全部轴使能状态。

使用单调时钟，保持原始时轴；无效帧不下发，逾期选最新有效帧，保留开头空隙和末尾时长。
每次提交后检查 SDK 后台发送，避免只看队列为空或返回 True。
submitted_frames 是已提交次数，device_confirmed 始终 False，统计不代表设备到位或硬实时。
取消仅停止继续下发，不撤销已提交/发送目标，不是设备停止，也不自动回零或下使能。

其他线程可调用 cancel/get_progress/get_report；同一播放器不可并发 play。

## 运行示例

在项目根目录的 Robot_env 中运行。默认只预览：

```bash
python -B examples/gaia_basic.py --mechanical-zero --software-zero
python -B examples/gaia_replay.py /实际轨迹目录 --dry-run
```

现场明确串口后显式运行。第一条只机械回零并等待，第二条回放并在正常结束时软件回零：

```bash
python -B examples/gaia_basic.py --hardware --port /dev/ttyACM0 --mechanical-zero --home-wait 10
python -B examples/gaia_replay.py /实际轨迹目录 --hardware --port /dev/ttyACM0 --software-zero
```

回放时可同时添加 --mechanical-zero --home-wait 10；左手显式添加 --side left。
基础示例 --positions 接受 16 个 rad。HandSDK 的广播位置帧不含速度；--speed 仅接受 1，
不会改变设备速度，也不意味着设备已经配置为某个速度。其他比例直接拒绝。
示例在使能尝试后的退出显式下使能并断开；清理失败保留原异常并补充错误。
--settle 默认 2 s，仅为固定等待，不是到位反馈。本次未执行真机示例。
