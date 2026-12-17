# 数据采集

本目录从 `Hand_Motion/Hand_data` 工程迁入，使用 RMRobotProject 根目录下的
`modules/capture/`、`vendor/realman/` 和 `vendor/hdx/fzmotion/` 运行。
以下命令均在 RMRobotProject 根目录执行；入口会自动选择 capture 环境
`~/文档/Hand_Motion/.venvs/capture/bin/python`，也可用 `--python` 覆盖。

```bash
# 彩色视频 + 五指触觉实时显示与录制（例：右手手套 TG124-R）
python3 workflow/capture/video_tactile.py --name TG124-R

# 只用模拟画面和模拟触觉检查界面，运行 5 秒
python3 workflow/capture/video_tactile.py --demo --duration 5

# 只录动捕；FZMotion 勾选散点、刚体、自定义骨骼（灵巧手），开始传输
python3 workflow/capture/mocap.py --mocap-host 169.254.51.77 --duration 10 \
  --skeleton-space world --up-axis Y

# 只录手套；先退出其他占用该手套的程序
python3 workflow/capture/glove.py --name TG629-L --duration 10

# 联合录制（动捕 + 手套）
python3 workflow/capture/combined.py --name TG629-L --mocap-host 169.254.51.77 \
  --skeleton-space world --up-axis Y

# 联合录制并同时显示五指触觉热力图和实时平均 ADC 曲线
python3 workflow/capture/combined.py --name TG124-R --mocap-host 169.254.51.77 \
  --skeleton-space local --live-tactile --vmax 500

# 大白 DCW 彩色 + 深度 + 手套 + 动捕 + RM65-B 六轴关节角
python3 workflow/capture/combined.py --name TG124-R --mocap-host 169.254.51.77 \
  --skeleton-space local --rgbd --vmax 500

# 无设备模拟验证，所有结果明确标注 mode=demo
python3 workflow/capture/glove.py --demo --duration 2
python3 workflow/capture/combined.py --demo --duration 2 --up-axis Y
```

IP 和蓝牙名称应与实际设备一致。`--address` 可改用 BLE 地址，`--sdk-port` 默认为 6868。
`--duration` 指定秒数，否则 Ctrl+C 停止并刷新剩余记录。`--output` 覆盖输出根目录，
默认分别为 `workflow/output/capture/mocap/`、`workflow/output/capture/glove/`、
`workflow/output/capture/combined/` 和 `workflow/output/capture/video_tactile/`，内部每次创建新会话。

会话格式兼容原采集器：`glove_raw.jsonl`、`mocap_raw.jsonl`、`paired.jsonl`、`paired.csv` 和 `metadata.json`。
新增 `mocap_packets.bin`，逐包保留 SDK 原始字节和本机接收时间（包括重复包和无法解码的包；demo 不伪造 SDK 包）。
动捕 JSONL 的 `data` 包含 `markers`、`rigid_bodies`、`custom_skeletons`、`skeletons` 和 `marker_set_data`；
灵巧手来自 `custom_skeletons` 的 `type=1`，每个关节记录父节点、位置、四元数、置信度和三个姿态角。
刚体还保留跟踪状态、质量、速度、加速度和 SDK 提供的姿态/角速度字段。所有 SDK 数值不换算。
`paired.csv` 保持原有散点/ADC 列，完整刚体和骨架数据读取 JSONL。

`--skeleton-space world` 对应 FZMotion 的绝对/世界坐标，`local` 对应相对/局部坐标。
该参数只记录传输设置，不会远程修改 FZMotion；不确定时省略，保存为 `unknown`，回放时再指定。
`--up-axis` 和 `--coordinate-unit` 也仅记录已确认的设置。协议不携带骨架坐标模式，不能自动识别。
本说明默认坐标为 Y-up 右手系；若 FZMotion 已切换 Z-up，应填写 `--up-axis Z`。

独立模式中未启用的数据文件为空，不伪造另一路数据，也不产生联合配对。采集记录所有已解码的有效通知帧，
不是热力图界面的降采样读数。metadata 中的 `capture_ok`、计数和 `fatal_error` 表示录制是否有效。
没有独立散点但有刚体或骨架/灵巧手也可成功录制；空资产帧仍保存，但整段没有资产时报告失败。

默认只录制；手套或联合模式可加 `--live-tactile` 同时显示触觉。
窗口按 `--fps`（默认 20）刷新，曲线显示最近 `--history-seconds`（默认 30）秒的界面采样；
文件仍保存全部接收到的有效帧，界面不会建立第二条 BLE 连接。
关闭窗口或 Ctrl+C 会停止采集，等待接收器清理和队列写完后保存最终元数据。
实时显示需 Matplotlib 和 Tk；当前配置的 capture 环境已包含。

## 彩色视频与触觉实时录制

连接大白 DCW 相机并打开 BLE 触觉手套后运行：

```bash
python3 workflow/capture/video_tactile.py --name TG124-R
```

程序启动后打开彩色视频预览和五指触觉热力图及曲线，收到数据即显示并录制。
关闭任一窗口、在视频窗口按 Q 或 Esc，或在终端按 Ctrl+C，都会停止两路录制并保存。
通过 `--name` 或 `--address` 指定手套，`--output` 可修改输出根目录。
相机依赖下文说明的 Orbbec Python 环境，触觉界面使用配置好的 capture 环境。

每次录制在 `workflow/output/capture/video_tactile/<时间戳>/` 创建独立目录。
`color.avi` 保存彩色视频，`glove_raw.jsonl` 保存全部接收到的触觉帧（每帧 45 路 ADC），
`camera.csv` 保存相机帧号与时间戳。`video_tactile_sync.csv` 为每帧彩色视频关联最近的触觉样本，
`glove_delta_ms` 是触觉主机接收时间减彩色帧时间。使用主机时钟对齐，默认相差超过 30 毫秒时触觉列留空，
可用 `--max-delta-ms` 调整。

## 大白 DCW 联合采集

在 FZMotion 中启用刚体 Rigid1 和灵巧手自定义骨骼传输，确认骨骼模式为相对坐标。
打开手套并退出其他占用手套或相机的程序。在项目根目录运行：

```bash
python3 workflow/capture/combined.py --name TG124-R --mocap-host 169.254.51.77 \
  --skeleton-space local --rgbd --vmax 500
```

`--rgbd` 默认同时通过本机 `vendor/realman/` 的 SDK 只读查询 RM65-B 六轴实际关节角。
默认参数为 `--robot-host 192.168.1.19 --robot-port 8080 --arm-hz 50`，实际频率受 TCP 响应时间影响。
连接或读取失败会停止录制并保留已有数据，查看 `arm.log` 排查。加 `--no-arm` 可仅录原四路。
模拟模式生成模拟角度，不连接设备。

等终端提示已收到关节角、触觉曲线开始更新、动捕显示有灵巧手、终端出现 Rigid1 XYZ 且相机预览正常后开始动作。
关闭触觉窗口或 Ctrl+C 停止，等终端输出同步统计。可加 `--duration 60` 限时（包含连接时间），
`--no-rgbd-preview` 隐藏相机窗口，`--rigid-name` 修改目标刚体。无窗口模拟测试可用
`python3 workflow/capture/combined.py --demo --rgbd --duration 3`。

默认用 `/usr/bin/python3 -s` 启动独立相机进程，使用系统 NumPy、OpenCV 和
`~/pyorbbecsdk/install/lib` 下的 Python 3.10 Orbbec SDK v1。可用 `--rgbd-python` 更换解释器。
相机故障查看会话中的 `camera.log`。原有手套、动捕、配对文件保持原采样率。

- `color.avi` 为 MJPEG 彩色视频，按标称帧率播放。分析时间以 `camera.csv` 为准，避免掉帧影响。
- `depth/*.png` 为原始单通道 16 位深度，读取时用 `cv2.IMREAD_UNCHANGED`。像素值乘 `scale_mm` 得到毫米，0 无效。未做深度到彩色的空间配准。
- `camera.csv` 分别记录两路从 0 开始的文件帧号、SDK 帧号、设备时间、SDK 系统时间和主机接收时间。DCW 不支持硬件帧同步，每帧用 SDK 系统时间与主机当前 Unix 时间之差映射到本机单调时钟。两路设备时间不能直接相减。
- `rgbd_sync.csv` 每行对应一帧彩色视频。分别取最近的深度、手套、动捕和启用的关节反馈，可复用样本。各路时差为该路时间减彩色时间，超出 `--max-delta-ms`（默认 30 毫秒）留空。此窗口同时影响原手套动捕配对。蓝牙、网络和相机传输延迟仍会影响对齐。
- 表内含深度路径、45 路 ADC、刚体 XYZ 和四元数 XYZW。刚体坐标沿用 FZMotion 单位，未跟踪或重名时留空。通过 `mocap_sequence` 对应 `mocap_raw.jsonl` 的 `sequence`，在 `data.custom_skeletons` 读取完整手部骨架。
- `arm_raw.jsonl` 的 `data.joint_deg` 按 J1～J6 保存角度（度）。同步表的 `arm_sequence` 对应原始序号，`arm_delta_ms` 为查询返回时刻与 RGB 帧时间之差，`arm_j1_deg` 至 `arm_j6_deg` 为匹配的角度。超窗留空，启用关节采集时仅匹配到关节角的帧才可标记为完整。
- `complete=1` 表示已匹配深度、触觉、带灵巧手骨骼的动捕帧及已跟踪的指定刚体。先检查 `metadata.json` 中的 `capture_ok` 和 `rgbd.counts`。没有完整帧会报失败并保留已录数据。

## 模块与资源位置

- [workflow/capture/](.)：入口脚本与采集说明。
- [modules/capture/](../../modules/capture/)：录制会话、BLE 手套协议与实时触觉界面、FZMotion 解码、大白相机子进程与 RM65 关节角只读采集。
- [vendor/hdx/fzmotion/](../../vendor/hdx/fzmotion/)：FZMotion `LusterFrameStruct.desc` 描述文件及协议说明。
- `workflow/output/capture/`：默认运行输出。采集环境仍沿用
  `~/文档/Hand_Motion/.venvs/capture/bin/python`，相机子进程使用 `/usr/bin/python3`。
