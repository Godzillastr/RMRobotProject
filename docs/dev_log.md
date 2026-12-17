# RM65-B × GaiaHand20 开发问题与进展记录

> **文件用途与维护规范**
> 本文件用于长期记录 **RM65-B 机械臂 × GaiaHand20 灵巧手 × 坤维 KWR57 六维力传感器** 按摩与柔顺控制项目的日常进展、关键问题排查及解决方案，支持跨天跟踪。
> - **发现新问题时**：在「1. 当前未解决」表格新增一条编号（`ISS-XXX`），填好发现日期、模块、现象与当前阻塞点。
> - **跨天解决后**：将该条移出「当前未解决」，在「2. 已解决问题归档」中补充完整（标注 `发现日期 → 解决日期`、现象、根因、解决方案及涉及文件）。
> - **每日收尾时**：在「3. 每日进展速览」追加 1–3 行简短总结，直接引用 `ISS-XXX` 编号，不重复展开细节。

---

## 1. 当前未解决（Open Issues）

| 编号 | 发现日期 | 模块 | 问题描述 | 当前状态 / 下一步 |
| :--- | :--- | :--- | :--- | :--- |
| ISS-007 | 2026-12-15 | 柔顺按摩回放 | 视觉双肩定位存在 5–15 mm 偏差，纯位置回放会导致手部与人体/假人接触力过大 | 已完成一期柔顺按摩代码与 `rm65_gaia_massage_compliant.ipynb`（点云 PCA 法向任务系 + 偏差形式导纳 + 阻尼最小二乘雅可比 + 阶段 2 轻触锁高），离线预演验证可将 +12 mm 视觉误差导致的 30.4 N 硬压降至 4.17 N；待空载与假人实机验证 |
| ISS-008 | 2026-12-14 | 假人定位对比 | `saved_target_pose.json` 中当前保存的是 19:10 实测双肩，但 `Rigid1` 因动捕未跟踪而回退为示教旧位姿（`rigid1_live: false`），导致 5.1.1 对比存在 ~57 mm / 25° 位姿差 | 待动捕开启并稳定跟踪 `Rigid1` 后，置 `READ_LIVE_TARGET = True` 重跑第 `5 → 5.1` 步同步更新 JSON |

---

## 2. 已解决问题归档（Resolved Issues）

### [已解决] ISS-006 · 六维导纳控制一触碰即剧烈震荡（2026-12-15 → 2026-12-15）
- **现象**：运行 `workflow/control/admittance/human_robot_interaction.py` 静止悬停正常，手轻碰末端后立即产生约 10 Hz 剧烈震荡，角速度冲至 `-0.86 rad/s` 触发 `AdmittanceVelocityLimitError`。
- **根因**：末端负载约 1.0 kg、质心伸出传感器 ~97 mm，且力传感器有效刷新间隔约 15–20 ms；原旋转通道虚拟惯量 `0.02` 与阻尼 `0.8` 过小（时间常数仅 25 ms），导致 1 kg 负载的惯性反作用力矩滞后形成旋转通道正反馈发散。
- **解决方案**：增大旋转虚拟惯量与阻尼至 `mass = [8.0, 8.0, 8.0, 0.5, 0.5, 0.5]`、`damping = [180.0, 180.0, 180.0, 4.0, 4.0, 4.0]`，实机恢复平稳柔顺悬停。
- **涉及文件**：`workflow/control/admittance/human_robot_interaction.py`

### [已解决] ISS-005 · 末端工具重力辨识流程改造与底噪筛查拦截（2026-12-15 → 2026-12-15）
- **现象**：原重力辨识 Notebook 包含 `MoveJ` 初始运动与置零步骤，且实机采集时因坤维 KWR57 静止底噪标准差约 `0.18–0.20 N` 超过默认 `STD_LIMIT = 0.15 N` 被拦截。
- **根因**：原流程未改为纯只读，且 `STD_LIMIT` 阈值低于传感器实际静态底噪。
- **解决方案**：将 `tool_gravity_identification.ipynb` 改为全程只读（彻底移除 `MoveJ` 与使能代码），并将 `STD_LIMIT` 放宽至 `[0.35, 0.35, 0.35, 0.015, 0.015, 0.015]`；采集 13 组姿态完成辨识（工具质量 `0.9988 kg`，条件数 `2.34`）并写入配置。
- **涉及文件**：`workflow/calibration/tool_gravity_identification.ipynb`、`workflow/configs/human_robot_interaction.json`、`workflow/control/admittance/human_robot_interaction.py`、`workflow/output/calibration/tool_gravity/tool_gravity_calibration_20261215.json`

### [已解决] ISS-004 · 过程 4/4 同步按摩阶段 GaiaHand 反馈超时（2026-12-14 → 2026-12-14）
- **现象**：四阶段实机按摩中，过程 1–3 顺利通过，进入过程 4/4 同步按摩即报 `RuntimeError: GaiaHand 指令或实测反馈超时，结束回放`。
- **根因**：`hw.follow()` 在 100 ms 手部周期内每 3 周期（含第 0 帧）同步轮询全部 16 个电机反馈，经 CANable（slcan）串行读取 16 轴 + 发送广播指令耗时超过 100 ms。
- **解决方案**：为 `follow()` 新增 `verify_hand_midway` 开关，在过程 4/4 设为 `False`（循环中仅每 100 ms 广播位置指令，保留起点和终点完整 16 轴校验）；同时放宽 `massage_bench.py` 中 `normalize_hand_start` 零漂容差至 `1.0°`（解决 `-0.28°` 零位漂移拦截），最终 6.2 完整跑通。
- **涉及文件**：`scripts/replay_rm65_gaia_hardware.py`、`scripts/massage_bench.py`

### [已解决] ISS-003 · 按摩执行分阶段改造与状态校验冲突（2026-12-14 → 2026-12-14）
- **现象**：过程 2 切入 UDP 反馈时触发 `RM_STOP_E (9)`；过程 3 合拢终点（5° 容差）与过程 4 起点（2.29° 容差）衔接不匹配；重复预览/哈希阻断过于繁琐；无指套模式下第 7 步读 `adc.npz` 报 `FileNotFoundError`。
- **根因**：多阶段切换时控制模式与容差不统一，且未区分无指套运行模式。
- **解决方案**：
  1. 将实机执行拆分为 4 个阶段（悬停 → 下降 → 合拢手 → 重复按摩），并在 Notebook 中分为 `6.1`（前两步）和 `6.2`（后两步）独立单元；
  2. 分段执行统一采用 `command_only=True`，过程 4 起点手部容差与合拢容差对齐；
  3. 去掉多余哈希审批阻断，支持无指套模式并修复第 7 步缺失 `adc.npz` 提示；
  4. 新增双肩与 `Rigid1` 的 JSON 持久化（`saved_target_pose.json`）及 `READ_LIVE_TARGET` 开关。
- **涉及文件**：`scripts/massage_bench.py`、`modules/massage/localize.py`、`workflow/rm65_gaia/massage/rm65_gaia_massage_replay.ipynb`

### [已解决] ISS-002 · GaiaHand 合拢终点小指跟踪误差超限（2026-12-12 → 2026-12-12）
- **现象**：实机回放合拢阶段结束时，`right_little_joint_2` 偏差 `-3.02°` 超过原容差 `2.29°`（`0.04 rad`）触发 `HandTrackingError`，但电机无报错码。
- **根因**：小指低速合拢存在静态摩擦/背隙稳态偏差，原 `0.04 rad` 容差过紧。
- **解决方案**：将合拢终点跟踪容差调整为 `5.0°`（`HAND_CLOSE_TRACKING_TOLERANCE`）。
- **涉及文件**：`scripts/replay_rm65_gaia_hardware.py`

### [已解决] ISS-001 · 纯仿真硬件回放脚本预览崩溃与超限验收阻断（2026-12-10 → 2026-12-10）
- **现象**：运行 `simulate_rm65_gaia_hardware_replay.py` 时因逐指最大位置误差 `18.6 mm > 15 mm` 报错；加 `--allow-fit-overflow` 后因 `preview_rm65_gaia_plan` 无 `print_stats` 崩溃。
- **根因**：验收阈值硬编码且预览调用接口名不一致。
- **解决方案**：修复预览接口调用，支持 `--allow-fit-overflow`，并配套实现 3D Matplotlib 骨架动画对比脚本 `compare_hardware_replay_3d.py`。
- **涉及文件**：`scripts/simulate_rm65_gaia_hardware_replay.py`、`scripts/compare_hardware_replay_3d.py`

---

## 3. 每日进展速览（Daily Timeline）

- **2026-12-15**：完成坤维 KWR57 全程只读工具重力辨识（`0.9988 kg`）并写入导纳配置（解决 `ISS-005`）；调通 RM65 六维导纳柔顺悬停（解决 `ISS-006`）；启动按摩柔顺控制方案讨论（新建 `ISS-007`）；建立本开发日志文档。
- **2026-12-14**：完成四阶段分段按摩回放（`6.1` / `6.2`）、MuJoCo 肩线预览及双肩/Rigid1 JSON 复用开关；跑通实机合拢与重复按摩（解决 `ISS-003`、`ISS-004`；记录 `ISS-008`）。
- **2026-12-12**：排查并放宽 GaiaHand 合拢跟踪误差容差（解决 `ISS-002`）。
- **2026-12-10**：搭建纯仿真硬件回放与 3D 骨架动画对比流程（解决 `ISS-001`）；探索 RGB-D + TSDF + MediaPipe 人体表面扫描方案。
- **2026-12-09**：完成动捕数据与 `Rigid1` 坐标系解读，建立离线重定向仿真脚本。
