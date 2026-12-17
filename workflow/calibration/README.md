# 标定工作流

## 动捕基座与四球标定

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
及原始记录到 `workflow/output/calibration/four_ball_base/`；同帧采集入口为 `scripts/four_marker_mocap.py`。
实机叠加查看器使用 `--calibration` 显式指定本次导出的 JSON 路径。

## Eye-to-Hand 手眼标定

固定相机、RM65 末端持棋盘格的 **Eye-to-Hand 手眼标定** 使用
[eye_to_hand_calibration.ipynb](eye_to_hand_calibration.ipynb)。选择 `Robot_env` 内核，
核对机械臂 IP、型号、当前工具名及棋盘格尺寸后，按“连接 → 手动逐姿态采样 → 求解 → 独立验证 → 导出 → 关闭”运行。
Notebook 不下发运动、使能或手指指令；建议 15–25 组训练和至少 3 组独立验证姿态，
采样期间保持相机、夹板及 TCP 配置固定。输出 `T_base_camera`（color 光学系到基座，平移 m）
和 `T_tcp_target`，原图、样本快照及结果保存在 `workflow/output/calibration/eye_to_hand/`。
设置 `DATA_SOURCE='file'`、指定 `SAMPLES_FILE` 可离线重算，不加载设备 SDK。

## 末端工具重力与质心辨识

末端工具重力与质心辨识见 [tool_gravity_identification.ipynb](tool_gravity_identification.ipynb)：
默认模拟演示，包含初始定位与置零、只读逐姿态采集、两阶段最小二乘、独立验证及参数导出。
选择 `Robot_env` 内核运行；Notebook 内核需 `ipykernel`，绘图可选 `matplotlib`，均不自动安装。
实机先设 `DATA_MODE='hardware'` 并运行参数/数据准备，再在“位置初始化并置零”cell 设置
`RUN_POSITION_INITIALIZATION=True`：只复现本脚本的初始 MoveJ、到位检查、5 秒等待和 100 帧均值置零，
不进入 Servo 或导纳。这个 cell 是 Notebook 唯一运动入口，默认关闭；目标关节角在参数区可见。
初始实际姿态和固定六维零点 W0 保存在 Notebook 与 `workflow/output/calibration/tool_gravity/` 快照中。
随后通过机械臂自带拖动模式改变姿态，松手静止，再执行“读取并记录”cell；该 cell 只读、自动编号、
每次取 200 帧均值并统一减去 W0，重新连接不会丢失零点。辨识期间不运行本项目的导纳脚本。
先采集训练姿态和至少三个独立验证姿态，再运行紧接记录 cell 的“开始计算”cell，验证通过后导出。
导出的重力与质心需填写到导纳工作流 [main() 参数区](../control/admittance/human_robot_interaction.py)；
Notebook 不自动修改运行配置。
