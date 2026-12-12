# 固定参数导纳拖动

末端平面放置四颗球、球心相对法兰坐标未知时，使用
[four_ball_base_calibration.ipynb](four_ball_base_calibration.ipynb) 标定动捕系中的基座位置和朝向。
沿用 [base_heading_calibration.ipynb](base_heading_calibration.ipynb) 的逐姿态采样流程，
每个窗口同步采集四个球并读取前后关节反馈，联合辨识基座六维位姿和四球法兰坐标。
当前配置为 `DATA_MODE='hardware'`，四个实际 `MARKER_IDS=[20800,20801,20802,20803]`；
离线体验设置 `demo`，使用模拟编号 1–4，不读取现场球坐标。
按“重复采样 → 求解 → 绘图 → 独立验证 → 导出”运行，建议 12–20 个多轴朝向/位置训练姿态。
已确认四球在 `plate_1_2` 的 A05 窄面（61 × 10 mm、局部 Z=-120 mm），通过约 0.5 mm 双面胶固定。
半球形标记平底贴在面上，直接使用动捕输出坐标，无需输入直径、半径或点位高度；
各标记点在法兰系中的坐标由多姿态数据联合估计，胶厚只记录为近似安装信息。
A05 上允许四球排成一行，需用多姿态运动辨识基座；共线时不报告单次四球的平面法向。
ID 跨姿态须对应同一物理球；参考装配预览只用于几何诊断，不作为求解约束。
Notebook 只读设备，输出 `T_mocap_base` / `T_base_mocap`（平移 m）、四球法兰坐标（mm）
及原始记录到 `workflow/output/four_ball_base/`；同帧采集入口为 `scripts/four_marker_mocap.py`。
实机叠加查看器使用 `--calibration` 显式指定本次导出的 JSON 路径。

固定相机、RM65 末端持棋盘格的 **Eye-to-Hand 手眼标定** 使用
[eye_to_hand_calibration.ipynb](eye_to_hand_calibration.ipynb)。选择 `Robot_env` 内核，
核对机械臂 IP、型号、当前工具名及棋盘格尺寸后，按“连接 → 手动逐姿态采样 → 求解 → 独立验证 → 导出 → 关闭”运行。
Notebook 不下发运动、使能或手指指令；建议 15–25 组训练和至少 3 组独立验证姿态，
采样期间保持相机、夹板及 TCP 配置固定。输出 `T_base_camera`（color 光学系到基座，平移 m）
和 `T_tcp_target`，原图、样本快照及结果保存在 `workflow/output/eye_to_hand/`。
设置 `DATA_SOURCE='file'`、指定 `SAMPLES_FILE` 可离线重算，不加载设备 SDK。

动捕与蓝牙触觉驱动的 **MuJoCo 遥操作仿真** 使用
[rm65_gaia_sim_teleop.ipynb](rm65_gaia_sim_teleop.ipynb)，操作说明见
[实时仿真文档](../docs/gaia_sim_teleop.md)。该入口导入 STL 方块、显示五指虚拟接触力和
45 路手套 ADC，不连接实体机器人。

入口为 [human_robot_interaction.py](human_robot_interaction.py)，参考 FR 项目的人机交互流程，
使用 RM65、坤维 KWR57 和本项目正运动学/雅可比。默认六自由度：XYZ 平移和三轴旋转。

末端工具重力与质心辨识见 [tool_gravity_identification.ipynb](tool_gravity_identification.ipynb)：
默认模拟演示，包含初始定位与置零、只读逐姿态采集、两阶段最小二乘、独立验证及参数导出。
选择 `Robot_env` 内核运行；Notebook 内核需 `ipykernel`，绘图可选 `matplotlib`，均不自动安装。
实机先设 `DATA_MODE='hardware'` 并运行参数/数据准备，再在“位置初始化并置零”cell 设置
`RUN_POSITION_INITIALIZATION=True`：只复现本脚本的初始 MoveJ、到位检查、5 秒等待和 100 帧均值置零，
不进入 Servo 或导纳。这个 cell 是 Notebook 唯一运动入口，默认关闭；目标关节角在参数区可见。
初始实际姿态和固定六维零点 W0 保存在 Notebook 与 `workflow/output/tool_gravity/` 快照中。
随后通过机械臂自带拖动模式改变姿态，松手静止，再执行“读取并记录”cell；该 cell 只读、自动编号、
每次取 200 帧均值并统一减去 W0，重新连接不会丢失零点。辨识期间不运行本项目的导纳脚本。
先采集训练姿态和至少三个独立验证姿态，再运行紧接记录 cell 的“开始计算”cell，验证通过后导出。
导出的重力与质心需填写到本工作流 `main()` 参数区；Notebook 不自动修改运行配置。

控制方程为 `M*v_dot + D*v = F_external`，六轴 K=0、期望力/前馈力均为零。
M/D 在整次运行中固定，不包含能量/功率观测、阻尼估计或自适应更新。
main 当前 M 为 `[5,5,5,0.02,0.02,0.02]`，D 为 `[150,150,150,0.8,0.8,0.8]`。
前三轴质量单位 kg、阻尼 N·s/m；后三轴惯量 kg·m²、阻尼 N·m·s/rad。

## 从现有模型生成 RM65-B 与 GaiaHand20 总装

模型来源、孔位拟合、实物核对与本机装配决定见
[RM65-B 与 GaiaHand20 的 URDF 装配](../docs/rm65_gaia_urdf_assembly.md)。

装配资源集中在 [gaia_tool_urdf](output/gaia_tool_urdf/)。先在 MuJoCo 打开
`rm65b_gaia20_full_exploded.urdf`，检查臂身、工装和机械手的连接顺序以及各关节运动。
爆炸版的间距是展示值，实物贴合及碰撞检查使用下面生成的装配版。

四组固定连接依次是 `flange_to_plate1`（`Link6` 到相机支架）、
`plate1_to_sensor`（相机支架到 KWR57B）、`sensor_to_plate2`（KWR57B 到转接板）、
`plate2_to_hand`（转接板到 `right_base_link`）。每组可以任选一种方式确定：

- 已知父子坐标系的相对位姿时，从 `mounts.template.json` 另存一份 `mounts.json`，
  填子坐标系在父坐标系中的 `xyz`（m）和 `rpy`（rad）。
- 只有安装孔坐标时，从 `holes.template.json` 另存 `holes.json`。每对孔使用各自
  link 坐标系下、孔轴与贴合面的交点（mm）。每组至少三对不共线的孔，按实际螺栓配对；
  对称孔圈用实物上的支架方向、出线方向或定位标记确认起始孔。
  KWR57B 简化圆柱没有孔，孔位来自厂家安装图或实测，两侧用同一个外壳中心坐标系。

在项目根目录、`Robot_env` 环境运行。已有 `mounts.json` 时直接执行第二条命令。

```bash
b=workflow/output/gaia_tool_urdf
python scripts/fit_gaia_mounts_from_holes.py "$b/holes.json" --output "$b/mounts.json"
python scripts/assemble_gaia_tool.py \
  --arm "$b/rm_65.urdf" --flange-link Link6 \
  --plates "$b" --hand "$b/gaiahand20_right.urdf" \
  --poses "$b/mounts.json" --output "$b/rm65b_gaia20_full.urdf"
```

在 MuJoCo 中对照实物核对四处贴合面、传感器出线和手掌朝向。验证手腕轨迹时，
还要核对仿真中的手腕 TCP 与实机的对应关系。碰撞检查应使用与实物一致的工装外形。

## 运行

在 `Robot_env` 环境、项目根目录执行。参数直接在 `main()` 开头修改。
当前现场配置为 `hardware = True`、`tool_name = 'Arm_Tip'`，运行会连接并执行初始 MoveJ：

```bash
python workflow/human_robot_interaction.py
```

仅检查并显示配置时，把 `hardware` 改为 `False`。更换设备时，在 `main()` 参数区填写
上位机当前工具坐标系的真实名称：

```python
hardware = True
tool_name = '实际工具名'
duration = 10.0
```

然后仍用上述不带参数的命令运行，也可以直接在 IDE 中运行脚本。

启动顺序为：按需使能 → 以 20% 速度阻塞 MoveJ 到初始目标 → 等待 5 秒 →
检查实际关节角和 TCP 到位 → 采集 100 帧软件置零 → 后台采集并进入导纳透传。
初始目标采用已完成实机 MoveJ 测试的六个关节角，在 main 的 `initial_joint_rad`
中修改，单位弧度；初始 TCP 目标由同一关节目标和 `tool_transform` 正解计算。
到位检查失败或 MoveJ 报错时，不置零、不进入 Servo，执行退出清理并保存失败记录。
启动时保持传感器静止、无额外接触。Ctrl+C、时长结束或故障都会请求停止、关闭传感器、
断开机器人并保存记录，保持机器人使能状态。停止/关闭/保存失败会报告失败。

常用参数直接修改示例：

```python
robot_ip = '192.168.1.19'
serial_port = '/dev/ttyUSB0'
dt = 0.005
duration = 30.0
mass = [5.0, 5.0, 5.0, 0.02, 0.02, 0.02]
damping = [100.0, 100.0, 100.0, 0.4, 0.4, 0.4]
mode = 'six_dof'
initial_move_velocity = 20
settle_time = 5.0
```

程序不再接收命令行选项；误传旧的 `--hardware`、`--check-only` 等选项时会报错退出。

`translation` 仅应用平移外力，导纳角速度保持为零；默认 `six_dof` 同时应用力和力矩。
两种模式都先检查完整六维外力是否超限。

## 配置和安装坐标

默认配置为 [configs/human_robot_interaction.json](configs/human_robot_interaction.json)，
在 `main()` 中用 `config_path` 指定 JSON 路径；未知字段和无效参数会报错。
主函数中的连接、传感器、时间、M/D 和重力等参数覆盖 JSON 的同名字段；
JSON 继续提供安装平移、工具变换、死区和保护限值。`tool_name = None` 时沿用 JSON 中的工具名。

传感器到 TCP 的绕 Z 安装角直接在 `human_robot_interaction.py` 的 `main()` 开头修改，单位为度：

```python
sensor_z_rotation_deg = 0.0
```

正方向按绕 TCP +Z 的右手定则。该值覆盖 JSON 中 `sensor_to_tcp` 的旋转部分，
平移偏置仍从 JSON 读取；默认 0° 对应两坐标系轴向一致。

| 配置 | 当前值或含义 |
| --- | --- |
| `model` / `robot_ip` / `robot_port` | RM65-B / 192.168.1.19 / 8080 |
| `tool_name` | main 中默认 None；实际运行时在参数区填当前工具名称，也可由 JSON 提供 |
| `work_frame_name` | 默认 Base，要求此工作系与基座重合 |
| `tool_transform` | `T_flange_tcp`，默认单位矩阵，以法兰中心为控制点 |
| `sensor_to_tcp` | `T_tcp_sensor`，当前按传感器原点在法兰 +Z 约 0.05 m、三轴同向配置 |
| `gravity_base` | 基座系工具重力向量，单位 N；按用户要求暂设 `[0,0,0]` |
| `com_sensor` | 传感器原点到工具质心的向量，传感器系表达，m；暂设零 |
| `dt` / `duration` | 当前 0.005 s（200 Hz）/ 60 s；dt 限制为 0.005–0.010 s |
| `robot_realtime_feedback` | 当前默认 False；循环只用 rm_get_joint_degree 读关节，再调用 rm_movej_canfd；不配置 UDP |
| `robot_feedback_ip` / `robot_feedback_port` | 本机接收 IP 自动按到机械臂的路由选择 / UDP 8089；IP 可在 main 指定 |
| `robot_feedback_max_age` / `robot_feedback_timeout` | 仅 UDP 模式：反馈年龄上限 0.02 s / 首帧等待 2 s；TCP 不检查反馈年龄 |
| `sensor_frequency` / `sensor_timeout` | 默认采集上限 245 Hz / 单次超时 0.05 s |
| `settle_time` / `zero_samples` | 初始 MoveJ 返回后默认等待 5 s / 软件置零 100 帧 |
| `initial_joint_rad` | 初始 MoveJ 六轴目标，rad，默认使用已测试的目标关节角 |
| `initial_move_velocity` | 初始 MoveJ 速度百分比，默认 20，整数 1–100 |
| `initial_joint_tolerance_deg` | 初始到位的逐轴角度偏差容差，默认 0.1° |
| `deadband` | 默认平移 0.6 N、旋转 0.03 N·m；逐轴减去死区，死区内置零 |

当前力臂变换为：`F_tcp=F_sensor`，`tau_tcp=tau_sensor+[0,0,0.05]×F_sensor`，
随后按实际关节正解得到的朝向旋转到基座系。上式对应 main 中安装角为 0°；
修改该角后，力和力矩会先按设定角度旋转，再计入力臂项。
如果实际控制点改为工具尖端，需要一起更新 `tool_transform` 和 `sensor_to_tcp`，
并与上位机当前工具 TCP 保持一致；启动前会核对模型 TCP 与控制器反馈。

重力向量为零时不做重力补偿。如果之后填写非零工具参数，补偿只扣除当前重力与启动
置零姿态重力的差值，避免重复扣除置零时已去掉的重力。不包含惯性力补偿。

## 限值和周期

配置提供外力上限、启动残余力上限、笛卡尔和关节速度上限、相对起点位移/转角范围、
实际与上一条指令的跟踪误差、置零期间关节移动容差、模型/TCP 一致性容差和周期超时。
运动学检查关节限位和雅可比奇异性；任一检查失败终止控制，随后执行停止与关闭。
K=0 的显式速度积分要求逐轴 `dt*D/M < 2`，加载配置时验证。

本地计算共用一次 MDH 链求当前指令的位姿与雅可比，上一条成功指令的位姿直接保留供
跟踪校验。旋转校验仍采用原绝对容差，只简化数值比较写法。通信内容、导纳方程和保护限值不变。

力传感器由独立线程更新最新值。机械臂当前默认通过 TCP 的 `rm_get_joint_degree()`
每步只读取关节角，本地计算末端位姿和导纳目标，再通过 TCP 的 `rm_movej_canfd()` 发送关节目标。
使用 `follow=True, expand=0, trajectory_mode=0, radio=0`，即高跟随、完全透传，不加平滑。
启动前完整检查工具名、工作系和使能；控制循环复用本步刚取得的状态，不再重复查询
使能、工具系和工作系。关节/速度/位移/外力/跟踪误差和超时保护仍在循环内检查。
关节反馈按请求开始计龄，包含网络往返；超过 20 ms 拒绝下发。完整控制器状态与 TCP 一致性
在启动阶段检查；按实验需求，循环内不再读取控制器 TCP 位姿、故障码或逐轴使能标志。
每次读取及发送的 SDK 返回码仍检查，失败停止。
运行中不应通过上位机更改使能或坐标系。TCP 阻塞查询可能超过目标周期，实际频率需看日志。

以下仅说明可选的 `robot_realtime_feedback=True` 模式，当前运行不使用：
启动 Servo 前保存原 UDP 配置，运行期间临时设置
上报到本机 UDP 8089、`cycle=1`（SDK 以 5 ms 为单位，表示 200 Hz）；停止确认后恢复原配置。
本机 IP 默认从到机械臂的路由自动选择。如果首帧超时，可把 main 中 `robot_feedback_ip`
设置为连接机械臂的本机网卡 IP，检查 UDP 入站规则；它不是机械臂的 IP。
周期单位参见[官方 UDP 协议](https://develop.realman-robotics.com/robot/json/udpConfig/)。

控制循环读取缓存、计算并下发，不再逐周期发起 TCP 关节、使能或坐标系查询。
UDP 每帧验证来源、解析状态、六轴使能、关节/控制器故障以及机械臂状态；运行中只接受
空闲或关节透传状态。反馈 TCP 与启动时工具变换下的模型正解比较，防止控制点变化。
相同变换仅名称改变不能通过 UDP 检出；运行中不应操作上位机切换坐标系。
UDP 超过 20 ms 未收到新数据会拒绝下发；任何已报告故障闭锁至退出会话。
接收时间是主机回调时间，不是设备采样时间；缓存可能重复读取，不保证每周期得到新帧。

主机目标周期当前为 5 ms（200 Hz），高跟随的 10 ms 间隔上限仍保留。两条高跟随发送
调用之间超过 10 ms 时，不再恢复下发，直接报错并由工作流停止、保存记录。
`max_cycle_time=0.05 s` 是额外的整步超时，不能用于放宽上述高跟随限制。
Python、SDK 和普通操作系统不保证硬实时；离线测试不能证明实机达到 200 Hz。
已经进入 SDK 的发送调用无法由发送前检查取消，异常时仍执行停止清理。

## 记录

默认保存到 `workflow/output/human_robot_interaction_<时间>.npz`；main 的 `output_path` 可指定
尚不存在的 `.npz` 文件，已有文件不会覆盖。退出时保存，包括中断、失败和零帧启动失败。

记录包含实际/候选指令关节和 TCP、原始/补偿/应用六维力、导纳速度、关节速度、
主机单调时间、循环间隔、机器人反馈年龄 `robot_feedback_age_s`、Servo 调用耗时及 `command_sent`。
TCP 模式年龄从请求开始计，UDP 从回调接收计；发送前检查失败也记录已耗时间。下发前失败的行保持
`command_sent=False`；尚未求出的速度或耗时标为 NaN。下发成功标志只表示 SDK 返回成功，
不表示实机已经到位。元数据包含最终状态、完整参数、置零姿态和单位，不包含能量字段。

main 中 `print_stage_timing=True` 时，在停止、关闭设备之后逐帧打印四项耗时：
关节读取+正运动学、力缓存读取+处理、导纳模型与关节增量计算、目标下发（含下发前检查）。
失败帧也打印，未执行的阶段显示 NaN。停止后集中输出，避免逐周期打印干扰控制节拍。
控制台单位为 ms；NPZ 中 `joint_read_fk_s`、`force_read_process_s`、`admittance_s`、
`servo_duration_s` 和 `cycle_work_s` 均为 s。本轮处理含额外保护检查和记录开销，
不含打印、休眠、退出停止清理，也不是机械臂实际到位时间。排查结束可关闭该打印开关。

离线测试使用真实算法、实际驱动和通信替身，不连接真机：

```bash
python -B -m unittest discover -s tests -p 'test_force_compensation.py' -v
python -B -m unittest discover -s tests -p 'test_human_robot_interaction.py' -v
python -B -m unittest discover -s tests -p 'test_realman_realtime.py' -v
```
