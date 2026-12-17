# RMRobotProject

睿尔曼 RM65 机械臂、GaiaHand20 机械手、坤维 KWR57 RS485 六维力传感器与大白 RGBD 相机的 Python 功能包。
沿用法奥项目的机器人/传感器公共接口和完整相机模块，提供固定 M/D/K 六维导纳控制。
提供独立的固定参数导纳拖动工作流；不包含能量观测器、阻尼自适应、人体识别或相机标定。

本文是整个项目的入口，包含文件架构、模块关系、环境和测试方式。
快速定位：[文件架构](#项目结构与调用关系) · [环境准备](#环境准备) ·
[SDK 补齐说明](docs/sdk_setup.md) · [使用与测试](#使用与测试) · [设计文档](#设计文档) · [原厂手册](#手册与文档位置)。

GitHub 仅保存源码、配置、测试和文档，不包含 SDK 二进制、wheel、Gaia 解包资源和原厂 PDF。
克隆后请先按 [SDK 与资料补齐说明](docs/sdk_setup.md) 准备所需文件，再进行环境检查或完整测试。

## 项目结构与调用关系

```text
RMRobotProject/
├── Readme.md                         # 项目总览、文件架构、运行和文档索引
├── environment.yml                   # Conda 环境 Robot_env，Python 3.12
├── requirements.txt                  # NumPy、SciPy、OpenCV、pyserial 依赖
├── start_env.sh                      # Linux 环境创建/安装/检查入口
├── .gitignore                        # 忽略缓存、本机环境和运行日志
├── scripts/
│   └── check_environment.py          # 检查 Python、依赖和三个原生 SDK 导入
├── examples/
│   ├── arm_test.py                  # 通过 RobotArm 接口读取关节角，计算基座到法兰位姿
│   ├── arm_movej_test.py            # SDK 单次 MoveJ 测试；目标在 main 中设置，默认仅预览
│   ├── gaia_basic.py                # 基础控制和两个回零；默认仅预览
│   └── gaia_replay.py               # 旧项目轨迹校验/回放；默认离线
├── modules/                          # 自有功能代码
│   ├── __init__.py                   # 统一标准 logging 配置
│   ├── forcesensor/
│   │   ├── __init__.py               # 导出统一接口、异常和坤维驱动
│   │   ├── interface.py              # 原 ForceSensor 公共契约，逐字节保留
│   │   └── kunwei.py                 # KWR57 串口协议、SI 单位和软件去偏
│   ├── camera/
│   │   ├── __init__.py               # 导出 OrbbecCamera
│   │   └── dabai.py                  # 原相机采集、参数和缓存实现，原样保留
│   ├── capture/
│   │   ├── common/                   # 录制会话、同步、RGBD 与关节角采集
│   │   ├── glove/                    # BLE 协议、接收与实时触觉界面
│   │   ├── mocap/                    # FZMotion 解码与模拟资产
│   │   └── visualization/            # 采集时实时触觉窗口
│   ├── robot_arm/
│   │   ├── __init__.py               # 导出统一接口、异常和睿尔曼适配器
│   │   ├── interface.py              # 原 RobotArm 公共契约，逐字节保留
│   │   ├── realman.py                # API2 映射、单位、状态及坐标系校验
│   │   └── configs/
│   │       └── rm65.json             # 五种 RM65 型号的 MDH 参数与关节限位
│   ├── hand/
│   │   ├── __init__.py              # GaiaHand、HandError、TrajectoryPlayer
│   │   ├── gaia.py                  # 单手控制、机械回零和软件回零
│   │   ├── _transport.py            # 后台发送与位置帧检查
│   │   └── trajectory.py            # NPZ/JSON 轨迹校验、回放和取消
│   └── algorithm/
│       ├── __init__.py               # 算法公共导入入口
│       ├── admittance.py            # 固定 M/D/K 六维导纳模型与结果
│       ├── admittance_controller.py # 将导纳速度转为关节目标，检查限位
│       ├── force_compensation.py    # 力坐标/力臂变换及静态工具重力补偿
│       ├── geometry.py              # SE(3)、旋转和有限实数校验
│       └── kinematics.py            # RM65 正运动学与几何雅可比
├── workflow/
│   ├── README.md                     # 工作流总索引与目录约定
│   ├── calibration/                  # 基座、四球、手眼与工具重力标定 Notebook
│   ├── scan/rgbd_tsdf_surface_scan.ipynb
│   ├── control/admittance/           # 固定 M/D、K=0 六自由度导纳脚本与说明
│   ├── rm65_gaia/                    # RM65 × GaiaHand 仿真、回放、抓取与按摩
│   ├── capture/                      # 触觉、动捕、相机与关节角数据采集入口
│   ├── tools/replay_notebook.py      # 硬件回放 Notebook 辅助
│   ├── configs/                      # 工作流 JSON 配置
│   ├── data/                         # 原始录制会话
│   └── output/                       # 运行输出（本地生成，不提交）
├── vendor/                           # SDK 源码、加载包装和来源资料；二进制在本机补齐
│   ├── __init__.py
│   ├── realman/
│   │   ├── __init__.py               # 按需加载 SDK，管理进程级初始化
│   │   ├── README.md                # SDK 来源、加载和许可情况说明
│   │   ├── SOURCE.json              # 固定提交与版本来源记录
│   │   ├── SHA256SUMS               # 原始 SDK 文件校验清单
│   │   ├── Robotic_Arm/             # 官方 API2 Python 包，原文件未改写
│   │   │   ├── __init__.py
│   │   │   ├── rm_robot_interface.py # 官方 Python API
│   │   │   ├── rm_ctypes_wrap.py     # 官方 ctypes 绑定与原生库加载
│   │   │   └── libs/                # 本机补齐，不提交库文件
│   │   │       ├── linux_x86/        # Linux x64 库，上游目录名如此
│   │   │       ├── linux_arm/        # 上游 ARM 库，保留原件
│   │   │       ├── win_64/           # Windows x64 库
│   │   │       └── win_32/           # 上游 Windows 32 位库，保留原件
│   │   └── manuals/                 # 睿尔曼硬件/控制器/API2 PDF 存放处
│   ├── gaia/
│   │   ├── __init__.py              # 固定 HandSDK 1.1.1 惰性加载
│   │   ├── README.md                # 来源、平台、日志和兼容边界
│   │   ├── SOURCE.json              # 原始包版本与来源
│   │   ├── SHA256SUMS               # SDK 原件和手册校验
│   │   ├── packages/                # 本机补齐：Linux/Windows CPython 3.12 wheel
│   │   ├── sdk/                     # 本机补齐：wheel 原样解包，不提交
│   │   └── manuals/                 # 本机补齐：HandSDK Python 开发指南
│   ├── kunwei/
│   │   ├── README.md                # KWR57 协议资料、单位和清零说明
│   │   └── manuals/
│   │       ├── KWR57_RS485_User_Manual.pdf # 本机补齐：原厂手册
│   │       └── SHA256SUMS            # PDF 原件校验值
│   ├── hdx/fzmotion/                 # FZMotion 资产帧 protobuf 描述与来源记录
│   └── orbbec/                      # 原项目相机 SDK 与包装，原样保留
│       ├── __init__.py               # 平台扩展加载入口
│       ├── README.md                # 原 SDK 版本、构建和来源说明
│       ├── LICENSE                  # Python wrapper 许可证
│       ├── SDK_LICENSE.txt          # 原生 SDK 许可资料
│       ├── build.sh                 # 原 Linux 扩展构建脚本
│       ├── build.ps1                # 原 Windows 扩展构建脚本
│       ├── linux_x64/               # 保留校验值；扩展与动态库在本机补齐
│       ├── windows_x64/             # 保留校验值；扩展与 DLL 在本机补齐
│       └── manuals/                 # 相机硬件及 Orbbec SDK PDF 存放处
├── tests/                            # 正式离线测试及验证说明
│   ├── README.md                    # 覆盖范围、验证记录和真机验收边界
│   ├── test_arm_example.py          # 机械臂示例导入、参数与连接清理的离线测试
│   ├── test_gaia.py                 # 控制、两个回零和后台发送失败
│   ├── test_gaia_trajectory.py      # 轨迹校验、时轴、取消与报告
│   ├── test_gaia_examples.py        # CLI 离线预览与 SDK 原件校验
│   ├── preserved_sources.json       # 原接口、相机及 Orbbec 文件/链接基线
│   ├── test_preserved_sources.py    # 校验保留文件与符号链接
│   ├── test_vendor_sources.py       # 原件校验与真实 SDK 数据结构
│   ├── test_environment.py          # 环境入口、ABI 和无硬件导入
│   ├── test_realman.py              # 机械臂 SDK 适配与失败路径
│   ├── test_kunwei.py               # 串口帧、超时、去偏和采集生命周期
│   ├── test_camera_parameters.py    # 原相机参数与缓存测试
│   ├── test_geometry.py             # 位姿、旋转和输入校验
│   ├── test_kinematics.py           # 五型号正解、雅可比与关节范围
│   ├── test_admittance.py           # 导纳方程、积分和失败状态保留
│   └── test_admittance_controller.py # 关节速度映射、工具变换和限位
└── docs/                             # 自有模块设计
    ├── robot_arm_design.md          # 统一机械臂接口及 API2 映射
    ├── hand_design.md               # Gaia 接口、两个回零及轨迹示例
    ├── forcesensor_design.md        # 传感器协议、生命周期与数据约定
    ├── camera_design.md             # 相机接口、缓存、图像和参数单位
    ├── admittance_design.md         # 导纳模型及关节控制器
    ├── geometry_design.md           # 位姿与旋转约定
    ├── kinematics_design.md         # RM65 模型与雅可比约定
    ├── environment_design.md        # Conda、平台和依赖说明
    └── sdk_setup.md                 # 未提交 SDK/资料的版本、获取、路径与校验
```

上图展示源码和补齐后的本机布局；标记为“本机补齐”的文件不在 GitHub 仓库中。
本机 Conda 环境位于项目外，不属于源码目录。相机 `Log/` 和 HandSDK `vendor/gaia/logs/` 是运行产物，按忽略规则管理。
保留上游某个平台的库文件，不表示本项目已支持或验证该平台；当前项目环境要求 x64、CPython 3.12。

### 各层的职责

| 层 | 负责什么 | 常见修改位置 |
| --- | --- | --- |
| `modules/*/interface.py` | 定义硬件公共契约，使上层使用相同的方法和单位 | 两个接口目前保持原样；换厂商时优先新增实现 |
| `modules/robot_arm/realman.py` | 把公共机器人操作映射到 API2 | 连接、使能、运动、停止、SDK 错误与单位转换 |
| `modules/hand/` | GaiaHand20 单手控制与轨迹回放 | 连接、使能、16 关节 rad、两个独立回零、后台发送检查 |
| `modules/forcesensor/kunwei.py` | 把串口数据转换为统一六维力 | 传感器协议、帧解析、超时和软件去偏 |
| `modules/camera/` | 采集 RGBD 与缓存设备参数 | 目前沿用原实现；相机 SDK 位于 `vendor/orbbec/` |
| `modules/capture/` | 录制触觉、动捕、相机视频与关节角 | BLE 协议、会话同步、FZMotion 解码和实时显示 |
| `modules/algorithm/` | 只进行数值计算，生成位姿或关节指令 | 导纳参数与积分、几何转换、运动学求解 |
| `vendor/` | 保存供应商原件、平台加载、版本、许可和手册 | SDK 升级与原厂资料归档，更新对应校验值 |
| `tests/` | 验证协议、数值、状态和兼容边界 | 新增正式测试及验证说明 |
| `docs/` | 维护自有接口、设计原因与使用约定 | 行为、单位或依赖变化时同步更新 |

### 模块如何组合

```text
调用方业务程序
├── ForceSensor → KunweiForceSensor → pyserial / POSIX fd → KWR57
├── OrbbecCamera → vendor.orbbec → 相机
├── GaiaHand / TrajectoryPlayer → vendor.gaia → HandSDK → GaiaHand20
├── AdmittanceModel / AdmittanceController
│   ├── geometry.py：位姿和旋转运算
│   └── RM65Kinematics → configs/rm65.json：正解、雅可比和限位
└── RobotArm → RealManRobotArm → vendor.realman → 官方 API2 → RM65
```

`ForceSensor` 和 `RobotArm` 是抽象契约，具体对象分别选择 `KunweiForceSensor` 和
`RealManRobotArm`。设备构造不连接硬件，连接、采集、运动和释放由调用方显式控制。

导纳计算的一次数据流为：**传感器六维力 → 调用方完成补偿和坐标变换 → 导纳计算 →
关节目标 → 调用方执行检查和调度 → `servo_joint()` 下发**。
算法模块不直接读取传感器或调用机器人 SDK；相机可由业务程序独立使用。
项目提供这些可组合的功能模块，完整硬件控制循环需由业务程序组织。

## 环境准备

要求 Linux/Windows x64、CPython 3.12；相机原生绑定不兼容其他 Python ABI。
先按 [SDK 补齐说明](docs/sdk_setup.md) 准备当前平台 SDK；完整测试还需其他平台归档及原厂 PDF。
使用 Conda 环境 `Robot_env`，不叠加 `.venv`：

```bash
conda env create -f environment.yml
conda activate Robot_env
python -B scripts/check_environment.py
```

已有 Robot_env 时直接激活；同步依赖用 `python -m pip install -r requirements.txt`。
Linux 也可运行 `bash start_env.sh` 完成创建/安装/检查，再执行 `conda activate Robot_env`。
`bash start_env.sh --check-only` 只检查已有环境，不安装依赖、不创建环境。
Windows 使用上述 Conda 命令。IDE/Notebook 选择 Robot_env 的解释器。
详见 [环境说明](docs/environment_design.md)。

检查入口只导入依赖及供应商原生库，不初始化 SDK 通信、连接硬件、使能或移动机器人。
第三方 SDK 从 `vendor` 导入，不安装同名 SDK 覆盖内置版本，不全局修改 PATH/PYTHONPATH。
不要同时安装 opencv-python 与 opencv-contrib-python；本项目统一使用后者。

## 使用与测试

从项目根目录导入。以下只进行导纳数值计算：

```python
import numpy as np
from modules.algorithm import AdmittanceModel

T = np.eye(4)
model = AdmittanceModel(T, [5]*3+[.1]*3, [120]*3+[1]*3, [0]*6, .01)
result = model.step([0, 0, 2, 0, 0, 0], T)
print(result.pose)
```

机械臂控制使用 `RealManRobotArm(ip, model='RM65-B', tool_name='现场工具名')`；
控制时 IP、型号和工具必须符合实机，connect 不自动使能或改变坐标系。
公开关节角 rad，控制模式的 `get_pose()` 返回 4×4 T_base_tcp，位置单位 m；
控制模式默认工作系名称 Base，且必须与基座重合。
控制失败通过 RobotArmError 上报，不将厂商非零错误码当作成功。
API2 定位速度只接受 1–100 的整数百分比。四代控制器返回 6F/6F-V 但无法区分物理末端时，
适配器拒绝连接以避免误配 MDH 长度；具体兼容范围见机械臂设计说明。

仅计算法兰相对于基座的位姿时，不需要工具名或 TCP 参数。
示例通过 `modules/robot_arm/interface.py` 的 `RobotArm` 接口读取关节角，再用对应型号的正运动学计算。
在激活 `Robot_env` 后执行以下任一命令，IP 和型号需与实机一致（端口默认 `8080`）：

```bash
python -B examples/arm_test.py --ip 192.168.1.18 --model RM65-B
python -B -m examples.arm_test --ip 192.168.1.18 --model RM65-B
```

`RobotArm` 是抽象接口，示例使用 `RealManRobotArm(..., read_only=True)`，
通过 `connect()`、`get_joint()`、`disconnect()` 读取状态，不直接调用厂商 SDK。
只读模式不读取或校验工具/工作坐标系，拒绝 TCP 查询、使能和运动操作，仍校验实机型号。
输出为 JSON：`joint_rad` 是六个关节角（rad），`T_base_flange` 是
`RM65Kinematics(model).forward(joint)` 计算出的 4×4 法兰位姿矩阵，平移部分单位为 m。
这是关节反馈与 MDH 模型的正运动学结果，准确性取决于型号、关节零位和模型参数。
不要求另行安装 `Robotic_Arm` 包；需先按 [SDK 补齐说明](docs/sdk_setup.md) 准备本机原生库。
示例不使能、不运动、不切换工具或工作坐标系，正常与异常退出均尝试释放有效连接。
导入示例或执行 `--help` 不连接设备。返回码 `0` 表示法兰计算及连接释放成功，`1` 表示配置/SDK/连接/读取/计算/清理失败，
`2` 表示命令行参数错误；查询成功不代表运动功能已验证。

单次测试 SDK 的 `rm_movej()` 使用 [arm_movej_test.py](examples/arm_movej_test.py)：

```bash
python examples/arm_movej_test.py
```

目标是 `main()` 中的 `target_joint_rad`，已填写本次给定的六个弧度值。
默认 `hardware=False` 仅打印目标弧度、转换后的角度和模型法兰位置；实际测试时
确认参数后改为 `hardware=True`，以 `move_velocity=20`（20%）做一次阻塞 MoveJ。
脚本按需使能，重新读取实际关节角并检查每轴偏差不超过 `joint_tolerance_deg=0.1°`，
正常完成后释放连接，保持使能；运动失败或中断先请求停止并确认。
直接使用关节目标，不要求工具名称或数字工具号，也不修改工具/工作坐标系。

传感器使用 `KunweiForceSensor(serial_port='实际串口')`，显式 initialize 后读取。
输出为传感器坐标系六维 `[Fx,Fy,Fz,Mx,My,Mz]`，单位 N、N·m。
手册没有硬件清零命令；无参 zero() 报告不支持，zero(sample_count=N>0) 执行软件平均去偏。
进入导纳前，调用方需要完成工具重力补偿、力作用点和基坐标系转换；本包不自动完成这些操作。

相机使用原有 OrbbecCamera，start/read/stop 或 with 管理资源，代码和 SDK 原件不变。
相机深度图单位仍为 mm；不要与机器人和算法的 m 混用。

Gaia 使用 `from modules.hand import GaiaHand, TrajectoryPlayer`。
机械手构造不连接，connect 不使能或回零。`mechanical_zero()` 保留厂家机械回零帧，
`software_zero()` 独立调用 SDK 的软件零位运动；两者都不自动等待完成。
主动关节目标为 16 个 rad；轨迹目录兼容原 Hand_data 的 NPZ/JSON 格式。
下面默认仅预览，不加载 SDK 或连接设备：

```bash
python -B examples/gaia_basic.py --mechanical-zero --software-zero
python -B examples/gaia_replay.py /实际轨迹目录 --dry-run
```

真实设备操作须显式加 `--hardware --port 实际串口`。
回零等待、使能及退出清理由示例显式组织，详见 [Gaia 模块与示例](docs/hand_design.md)。

在 Robot_env 中运行默认离线测试：

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

默认测试不连接任何硬件；模拟通信、数值与文件校验的覆盖范围及真机验收边界见
[tests/README.md](tests/README.md)。离线通过不代表设备已实测或保证实时频率。

固定参数导纳拖动入口：

```bash
python workflow/control/admittance/human_robot_interaction.py
```

所有运行参数在 `main()` 开头直接修改；默认 `hardware=False` 只做离线检查，
实际运行时填好 `tool_name` 并改为 `hardware=True`。按需使能后以 20% 速度
MoveJ 到 main 中的初始关节目标，等待 5 秒并校验到位，再采集 100 帧软件置零，
最后以固定 M/D、K=0 做六自由度导纳；
具体安装参数、坐标系、退出行为和记录格式见
[workflow/control/admittance/README.md](workflow/control/admittance/README.md)。

数据采集（触觉、动捕、大白相机与 RM65 关节角）入口位于 `workflow/capture/`，
包含触觉 + 相机视频实时录制、单独/联合采集和模拟验证：

```bash
python3 workflow/capture/video_tactile.py --name TG124-R
python3 workflow/capture/combined.py --name TG124-R --mocap-host 169.254.51.77 \
  --skeleton-space local --rgbd --vmax 500
```

默认输出到 `workflow/output/capture/<模式>/<时间戳>/`。采集入口使用系统 `python3`
启动，实际录制自动切换到 `~/文档/Hand_Motion/.venvs/capture/bin/python`（可用 `--python`
覆盖）；大白相机子进程使用 `/usr/bin/python3` 与 Orbbec SDK。详细参数、文件格式和
相机同步说明见 [workflow/capture/README.md](workflow/capture/README.md)。

## 设计文档

| 主题 | 文档 |
| --- | --- |
| 机械臂接口、坐标系和 SDK 映射 | [robot_arm_design.md](docs/robot_arm_design.md) |
| Gaia 单手接口、两种回零及轨迹回放 | [hand_design.md](docs/hand_design.md) |
| 六维力传感器、协议和清零 | [forcesensor_design.md](docs/forcesensor_design.md) |
| 相机采集、缓存和数据单位 | [camera_design.md](docs/camera_design.md) |
| 固定参数导纳和关节指令 | [admittance_design.md](docs/admittance_design.md) |
| 触觉、动捕、相机与关节角采集 | [workflow/capture/README.md](workflow/capture/README.md) |
| RM65 MDH 与雅可比 | [kinematics_design.md](docs/kinematics_design.md) |
| SE(3) 与旋转转换 | [geometry_design.md](docs/geometry_design.md) |
| Conda 与 SDK 导入 | [environment_design.md](docs/environment_design.md) |

测试覆盖范围及验证结果见 [离线验证说明](tests/README.md)。

## 手册与文档位置

原厂软硬件手册按供应商统一放在 `vendor/<供应商>/manuals/`；
自有模块的设计、上层接口和单位约定放在 `docs/`，不与原厂资料混放。

| 设备或软件 | PDF 存放目录 | 当前资料 |
| --- | --- | --- |
| 坤维 KWR57 系列力传感器 | `vendor/kunwei/manuals/` | RS485 用户手册 PDF，需在本机补齐 |
| 睿尔曼机械臂、控制器、API2 SDK | `vendor/realman/manuals/` | 尚无 PDF；[在线资料入口](vendor/realman/manuals/README.md) |
| GaiaHand20 / HandSDK | `vendor/gaia/manuals/` | HandSDK Python 开发指南 PDF，需在本机补齐 |
| 大白相机、驱动、Orbbec SDK | `vendor/orbbec/manuals/` | 尚无 PDF；[目录说明](vendor/orbbec/manuals/README.md) |

供应商源码、许可证和校验清单随仓库保存；动态库和原厂 PDF 在各自 `vendor/<供应商>/` 下本机补齐，
版本、获取方式与具体文件路径见 [SDK 补齐说明](docs/sdk_setup.md)。
保留原手册内容；文件名尽量包含型号、主题与版本，来源和校验值记录在供应商资料说明中。
原厂文件中的命令作为设备参考，不自动执行系统权限、驱动安装或硬件操作。

原 Orbbec README 保留了法奥项目的历史启动说明；本项目环境以上述 Robot_env 入口为准。

## 开发约定

- 自有代码使用标准 logging；配置集中在 modules/__init__.py；导入不修改系统实时调度。
- 所有新增正式测试放 tests，真实设备验证须显式启动，不加入默认发现流程。
- 公共 interface.py 和相机及原 Orbbec SDK 已记录在 tests/preserved_sources.json。
  如将来有意更改兼容边界，需要同步说明和更新验证基线。
- 修改接口、单位、行为或环境时同步更新对应设计文档、根索引和调用示例。
- 不提交本机环境、缓存、运行日志、SDK 二进制、wheel、Gaia 解包资源和原厂 PDF；保留源码、来源记录、校验与许可说明。
