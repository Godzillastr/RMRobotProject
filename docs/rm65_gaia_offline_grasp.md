# RM65 + GaiaHand 离线抓取动力学验证

入口为 [离线 Notebook](../workflow/rm65_gaia/offline_grasp/rm65_gaia_offline_grasp.ipynb) 和 `scripts/simulate_rm65_gaia_grasp.py`。本流程只读取文件、求解和运行 MuJoCo，不连接机器人、机械手、动捕或蓝牙。硬件 Notebook 不需要运行。

## 当前默认：保留动捕世界绝对坐标

`plan/run` 默认使用 `--scene-frame mocap-world`。只执行动捕 Y-up 到 MuJoCo Z-up 的
`(X,Y,Z)->(X,-Z,Y)` 转换，不平移录制轨迹，不额外旋转或水平化方块。

- 基座 MuJoCo 世界坐标：`(-.60,-.20,-.10)` m，对应动捕 `(-.60,-.10,.20)` m。
- 方块首帧中心从三球标定读取：约 `(.2175154,-.2145928,.1813036)` m。
- 手部目标使用同一个坐标轴转换，保留录制运动。
- 基座竖直，默认 +X 面向初始方块；可用 `--base-yaw-deg` 指定水平朝向。
- 地面为虚拟平面，放在不高于基座底面的位置；桌面位于首帧方块最低点下方，未实测标定。

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py run \
  --recording workflow/output/rm65_gaia/offline_grasp/inputs/20261205_221830_136578913_0-7.3/recording.json \
  --scene-frame mocap-world --base-position -.60 -.20 -.10 \
  --mass-kg .1 --view --start-paused
```

**本次固定绝对布置首帧不可达**：肩部距离约 93.63 cm，含传感器和连接板的手腕链长上界
约 66.30 cm，位置误差至少 27.33 cm。程序保存 `planning/config.json`、`reachability.json`
和 `failure.json` 后停止，不进入物理窗口，不使用旧计划代替，不平移示教。去掉准备时间
不能改变可达性；需改变安装位置或明确允许共同平移手与方块后重新规划。

`--cube-position` 与 `--scene-yaw-deg` 仅可在显式 `--scene-frame relocated` 模式使用。
`simulate --plan` 始终使用计划保存的场景；修改安装位置必须通过 plan/run 重新规划。

## 默认直接执行示教片段

现在默认去掉全部硬件准备段，直接把机器人初始化到录制首帧对应的重定向关节角，初速度为零，随后执行录制段。已有完整计划通过 simulate 运行时也自动去掉准备段，无需重新求解。示教片段原有的停顿、平滑和限速重定时保留：历史 relocated 布置的本片段 0～7.30 s 对应约 15.1 s 关节轨迹，末端保持 2 s，总计约 17.1 s；不再等待 95.5 s。源录制前约 3 s 本身较静止，这部分保留。

需要复现旧硬件流程时，显式传 `--include-preparation`；已有计划本身也须包含准备段。窗口同时显示 `Sim` 仿真时间与 `Source` 原录制时间，便于比较。下面 112.9 s 的结果属于历史完整流程基线。

### 历史 relocated 模式的基座、场景朝向和起始姿态

- **基座位姿**：URDF 的 `base_link` 固定在世界原点 `(0,0,0)`，旋转为单位矩阵。仿真 Z 轴向上，基座轴与世界轴一致；本离线入口未加载现场基座六维标定。
- **场景位置**：当前可达性实验将方块中心设为 `(-.60,0,.20)` m，位于基座 −X 侧。它是虚拟实验布置，不是从这段人手录制中识别出的机械臂安装位置。
- **场景旋转**：`SCENE_YAW_DEG=90` 是对录制方块初始水平朝向再增加 90°，同一固定对齐也用于手部目标；它不旋转基座。
- **IK 初始猜测**：沿用参考计划 `rm65_gaia_20261202_skeleton_continuous.npz` 的起始关节角，影响连续 IK 的初始分支选择。原参考起点 J1 约 −59.97°。
- **实际仿真起点**：去准备后，使用本次录制首帧经算法求出的关节角。当前实验首帧机械臂六轴约为 `[52.11,25.03,113.31,98.83,-101.96,-3.36]` 度，J1 约 52.11°；这和基座坐标系朝向是两回事。

基座和虚拟方块的布置尚未按现场重新标定或做避碰优化，因此已有手桌干涉仍需通过独立场景对照排查。

## 边运行边看 MuJoCo 窗口

Notebook 默认 `LIVE_VIEW=True`，物理开始前打开窗口，按空格启动。也可以直接复用已计算的历史 relocated 计划，省去重新求解。下面命令仍是旧基座原点场景，并非本次绝对动捕布置：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py simulate \
  --plan workflow/output/rm65_gaia/offline_grasp/runs/20261205_221830_136578913_reach_baseline/planning/plan_with_wrist_diagnostics.npz \
  --view --start-paused
```

空格开始/暂停，`+/-` 调整 0.125～8 倍观看速度，`V` 切换全景与手部近景，`C` 切换接触点和接触力显示。速度只影响物理计算与墙钟时间的同步，不改变 1 ms 物理步长或臂/手的控制时钟。若机器算得慢，窗口会慢于所选速度，仍逐步执行物理。窗口显示方块离桌高度、手桌接触力和五指对方块接触力。

窗口使用独立的显示模型/数据，从物理状态复制画面。GUI 参数修改和鼠标扰动力不会传回实际物理试验；可用鼠标旋转和缩放视角。

关闭窗口后保存已执行的部分日志，标记 `status=cancelled`，不把提前结束当作完整抓取成功。`--view` 不自动渲染 MP4，之后可按需单独使用 render。窗口需要在能够访问本机桌面显示的终端/Notebook 中运行；当前自动执行环境的 `DISPLAY=:1` 无法连接，因此本次验证了观察时钟、暂停和停止路径，但未在该环境实测桌面窗口。

## 本次实际结果

已完成 `20261205_221830_136578913` 的 **0–7.30 s** 示教片段验证。仿真为 **50 mm 方块、直径 5 mm 标记球、质量 100 g**。

原硬件 Notebook 的 `skeleton + sequential` 算法通过重定向几何验收后，实际动力学中**没有可靠抓起方块**：

| 指标 | 本次结果 |
| --- | --- |
| 最大方块底部离桌高度 | 1.288 mm，未达到 20 mm |
| 连续离桌 20 mm 的持续时间 | 0 s |
| 拇指/食指最大方块接触力 | 1.779 / 2.491 N |
| 其余三指方块接触力 | 0 N |
| 相对方向的拇指/对侧指接触累计时间 | 0.907 s；期间未离桌 |
| 最大方块接触穿透 | 0.747 mm，低于 2 mm 标记线 |
| 机械臂最大关节跟踪误差 | 2.527° |
| 机械手最大关节跟踪误差 | 4.373° |
| 实际手腕最大朝向误差 | 22.751° |
| 录制段实际五指最大位置误差 | 17.97 / 18.34 / 19.94 / 19.42 / 20.05 mm |

几何规划的五指最大位置误差为 1.51 / 4.74 / 3.89 / 6.19 / 13.51 mm，捏合向量误差均未超过原 15 mm 限值，手腕朝向最大约 23.05°，未超过原 30° 限值。物理实际位置误差还包含关节跟踪、100 ms 手部命令保持和接触的影响，不应与纯几何误差混为一谈。

接触记录显示拇指和食指曾接触方块，但没有形成持续离桌。现有结果说明：**这组几何可行的轨迹，在当前接触、执行器与碰撞模型参数下，未达到抓取判据**。这不是对所有质量、布置和控制参数的结论。没有额外添加自动闭合、摩擦增益或托举力来制造成功。

### 桌面对手部的干涉复查

原 `contacts.jsonl` 只记录方块接触，不能据此判断手桌干涉。随后使用保存的 22,581 个 qpos/qvel/ctrl 状态（5 ms 间隔）重新计算所有接触，结果保存在 `simulation_final/table_interference_recheck.json`：

| 手部位置 | 接触阶段 | 约接触时长 | 重算法向力峰值 |
| --- | --- | --- | --- |
| 拇指末端 | 接近 | 1.015 s | 12.29 N |
| 小指末端 | 录制动作 | 2.550 s | 13.03 N |
| 手掌/手腕基座 | 录制动作 | 0.235 s | 3.68 N |

这些值来自对保存状态的离散重算，不是原 1 ms 无损接触记录。它们确认当前大桌面确实限制了部分手部运动；不能把这轮失败单独归因于重定向算法。若要隔离影响，应另做明确记录的小支撑台或桌边布置对照，并保持其他参数一致；不能简单关掉桌面碰撞后把托举效果当作真实抓取。

新运行会在 `metrics.npz` 中逐 1 ms 记录 `robot_table_force_n`（拇/食/中/无名/小指/其他臂手部位，共六组）和 `robot_table_penetration_m`，并在 `contacts.jsonl` 中增加 `robot_table_contacts`。汇总包括接触峰值、持续时间及 `robot_table_interference`。已有基线日志保持原样，使用上述复查文件补充。

随后已用同一计划完整复跑并记录 1 ms 手桌接触，结果位于同一实验下的 `simulation_table_contacts/`：拇指接触约 1.027 s、峰值 12.34 N；小指约 2.528 s、峰值 13.04 N；其他臂手部位还有桌面接触，其中 Link6 的记录峰值约 36.71 N。此次复跑的全部实际 qpos、qvel 和控制指令与原基线逐项相同，说明增加日志没有改变物理轨迹。

结果目录：

`workflow/output/rm65_gaia/offline_grasp/runs/20261205_221830_136578913_reach_baseline/`

- `planning/plan.npz`：通过原验收后的计划与源时间映射。
- `planning/plan_with_wrist_diagnostics.npz`：同一轨迹补入原始手腕朝向目标，未重新执行或更改物理运动。
- `simulation_final/replay.mp4`：实际动力学状态视频，全景与近景并列。
- `simulation_final/preview.png`：关键帧。
- `simulation_final/summary.json`：判据、误差、阶段时间、接触力与输出校验和。
- `simulation_final/scene.xml`：可重载场景，带 `episode_initial` 初始 keyframe。
- `simulation_final/states.npz`：每 5 ms 的实际 qpos/qvel、命令、阶段和几何诊断。
- `simulation_final/metrics.npz`：每 1 ms 的方块高度、接触、跟踪误差和力矩饱和标志。
- `simulation_final/contacts.jsonl`：每 5 ms 的接触几何体、所属手指、法向力与接触距离。
- `simulation_final/config.json`：算法参数来源、质量、摩擦、控制周期和文件 SHA256。

`physical_reliability=true` 在此仅表示方块接触穿透没有越过配置的阈值且物理状态有效，不代表所有接触模型都已实物标定。桌面仅为虚拟实验布置。

## 场景布置与保留的失败实验

已确认设计的默认方块中心 `(0, .50, .30)` m、水平旋转 0° 在原连续 IK 下触及机械臂限位，被几何验收拒绝。原固定起点对应另一侧机械臂朝向，换到 `(-.45, 0, .30)` m、90° 的独立实验仍未通过验收。这些诊断保留在：

- `workflow/output/rm65_gaia/offline_grasp/runs/20261205_221830_136578913_baseline/planning_checked/`
- `workflow/output/rm65_gaia/offline_grasp/runs/20261205_221830_136578913_notebook_heading/planning/`

最终通过规划的是显式虚拟布置 **方块中心 `(-.60, 0, .20)` m、场景水平旋转 90°**。这是改变可达性实验布置，不是改变算法、放松验收阈值或套用旧录制现场标定。CLI 现在默认保留绝对动捕坐标；复现历史基线需显式指定 relocated 模式及下面的布置参数。

## 复现历史虚拟布置的完整流程

在项目根目录执行；输出目录须不存在：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py run \
  --recording workflow/output/rm65_gaia/offline_grasp/inputs/20261205_221830_136578913_0-7.3/recording.json \
  --cube-calibration workflow/output/rm65_gaia/cube_reconstruction/20261205_221830_136578913/calibration.json \
  --scene-frame relocated --cube-position -.60 0 .20 --scene-yaw-deg 90 --mass-kg .1 \
  --output workflow/output/rm65_gaia/offline_grasp/runs/my_new_trial --fps 10
```

省略 `--recording` 时，`run` 会对 `--session`、`--start` 和 `--end` 选定的片段自动准备输入，放入本次实验的 `inputs/`，再规划。指定已有 `--recording` 时，以该清单的录制区间为准。结果中的 `status=completed` 只表示仿真运行完成；查看 `reliable_success` 判断抓取结果。

若只想在 Notebook 中查看本次已有视频，可直接运行配置单元和最后的“查看上次基线”单元，无需重复计算。

## 分步运行与自定义片段

```bash
# 1. 准备一个连续有效片段，保留源行号、帧号和原时间
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py prepare \
  --start 0 --end 7.30 --output workflow/output/rm65_gaia/offline_grasp/inputs/my_new_input

# 2. 只规划；失败保留 failure.json 和已有原始误差，不运行物理仿真
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py plan \
  --recording workflow/output/rm65_gaia/offline_grasp/inputs/my_new_input/recording.json \
  --scene-frame relocated --cube-position -.60 0 .20 --scene-yaw-deg 90 \
  --output workflow/output/rm65_gaia/offline_grasp/runs/my_new_plan

# 3. 执行通过验收的计划并导出视频
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py simulate \
  --plan workflow/output/rm65_gaia/offline_grasp/runs/my_new_plan/plan.npz \
  --mass-kg .1 --output workflow/output/rm65_gaia/offline_grasp/runs/my_new_sim

# 4. 仿真时 --skip-render 后，可单独渲染；拒绝覆盖已有 replay.mp4
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -u scripts/simulate_rm65_gaia_grasp.py render \
  --output workflow/output/rm65_gaia/offline_grasp/runs/my_new_sim --fps 10
```

原始会话不修改。准备过程在 Hand_data 项目中调用现有 AKO 实现，结果写入当前项目。算法和依赖来自本机已有 `mimic` 环境，无需新装包。

## 保留的原算法与必要的输入适配

配置通过 AST 读取 `rm65_gaia_hardware_replay.ipynb` 的常量赋值，不执行其中任何设备单元。加载其 `SKELETON_REFERENCE_PLAN` 的骨骼权重，按 Notebook 显式 `sequential` 模式和当前默认参数补全；保留五指 M3 偏移、0.15 s 样条平滑、连续初始化、原 15 mm 位置/捏合与 30° 手腕限制，以及原准备/录制段速度和加速度限制。

原硬件流程固定目标物体后逐帧应用物体相对手腕轨迹，会消除手和物体共同抬升的运动。离线入口增加显式 `preserve_object_motion=True`，只在第一帧对齐一次：

`T_sim_hand(t) = T_sim_cube(0) @ inverse(T_record_cube(0)) @ T_record_hand(t)`

后续运动保留录制世界轨迹。原有硬件入口不传该参数，默认行为保持原样。后续录制方块位姿不写入自由方块状态。机器人和方块仅初始化时设置 qpos，执行阶段只有 actuator 指令与 `mj_step`；视频渲染恢复保存状态不参与成功判定。

旧基线的录制段重定时为约 15.1 s，准备阶段约 95.5 s，额外静置 0.3 s 与末端保持 2 s，总模拟时间约 112.9 s。较长的准备时间来自原算法分阶段及限速重定时，现默认跳过。完整源录制中有 501 帧手部无效，因此未用缺帧填补方式跑整段 26.68 s。连续有效片段约为 0–7.3767、7.7266–8.9791、11.1266–24.9849 s；更换片段仍需准备过程重新验证。

交付视频以 3 fps 渲染整个 112.9 s 物理过程，画面较稀疏；原状态与指标仍按 5 ms / 1 ms 保存，不受视频帧率影响。命令中的 10 fps 可在本机重新生成更流畅的新实验视频。

## 物理判据和参数范围

仿真沿用当前实时场景的动力学基础：重力、0.8 滑动摩擦、位置执行器、关节阻尼、四组从动关节约束、机器人重力补偿。未启用机器人自碰撞。球为无质量视觉标记，不参与碰撞；方块作为 0.1 kg 自由物体，接触几何与 50 mm STL 一致。

离桌高度按方块当前旋转包围盒的最低点减固定桌面高度计算。连续达到 20 mm 且无桌面/地面/手掌/臂支撑至少 1 s 才计几何抬升；还要求拇指与另一指均有 >0.01 N 接触，合接触方向余弦小于 -0.25。方块接触穿透超过 2 mm 或出现无效物理状态则不能报告可靠成功。该判据是离线基线，质量、摩擦、指腹碰撞、执行器刚度和接触参数仍需实测辨识。

## 验证

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -m unittest discover -s tests -p test_offline_grasp.py -v
```

另已运行原录制、骨骼求解和实时接触场景的相关回归测试。已有视频使用 EGL 离屏渲染；新增实时观察使用 GLFW，需要本机桌面。观察时钟、暂停/关闭和显示数据隔离均有回归测试，当前自动执行环境未实测桌面窗口。
