# RM65 + GaiaHand 实时动捕与触觉仿真

入口：[仿真 notebook](../workflow/rm65_gaia/sim_teleop/rm65_gaia_sim_teleop.ipynb)，或 `scripts/teleop_rm65_gaia_sim.py`。
此入口只创建 MuJoCo 仿真和动捕/BLE 接收器，不导入实体机器人驱动，不发送机器人运动指令。

## 环境与输入

- MuJoCo 使用现有 `/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python`，当前为 MuJoCo 3.6.0。
- 动捕、蓝牙在独立 `capture/bin/python` 子进程中运行，复用 `Hand_data/modules` 的解码与观测验证。
  依赖为现有环境中的 NumPy、pyzmq、protobuf、bleak；不合并两个工程的 `modules` 包。
- STL 默认是用户提供的 `workflow/output/build/distribution/RobotProject/workflow/output/gaia_tool_urdf/方块.stl`。
  实测文件顶点范围 0..50，按毫米导入为 50 mm 方块，网格几何中心移动到物体 body 原点。
- 机械手使用装配模型 `workflow/output/assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf`，不使用工装分离的爆炸模型。
- FZMotion 需要开启散点、方块刚体和右手自定义灵巧手骨架传输。只给手套贴成一个刚体，无法恢复所有手指动作；
  需要现有的 22 节点右手骨架及其有效观测。结构节点沿用 Hand_data 验证规则，不用无效 FK 冒充有效观测。
- 默认资产名 `RightHandSys0`、`rigid2`（方块）已由实时订阅确认；BLE 广播名按用户设备设置为 `TG181R`。
  更换设备或会话后应再次核对。
  方块名匹配忽略大小写，`rigid2` 和 SDK 中的 `Rigid2` 均可；同名资产仍要求唯一。

## 启动

从 RMRobotProject 根目录执行：

```bash
# 无设备演示：合成动作与 ADC，仅用于检查运行、显示和动力学管线
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/teleop_rm65_gaia_sim.py --demo

# 只检查当前动捕资产与 BLE 接收；10 秒后退出
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/teleop_rm65_gaia_sim.py --inspect --duration 10

# 正式实时输入：修改资产名、广播名和打印件质量
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/teleop_rm65_gaia_sim.py \
  --hand-name RightHandSys0 --rigid-name rigid2 --name TG181R \
  --unit mm --skeleton-space local --mass 0.1
```

启动后保持手掌自然张开，让方块与手部都能被动捕看到，再按空格接管。
默认使用固定世界坐标：动捕 Y 向上、XZ 为地面，通过 `(x,y,z) → (x,-z,y)` 映射到 MuJoCo 的 Z-up 世界。
机械臂基座在动捕世界中为 `(0.10,0,0.60)` m（X=10 cm、Z=60 cm，Y 暂按地面高度 0）。
仿真采用以机械臂基座为原点的坐标，画面中的基座仍为 `(0,0,0)`；输入手部和方块位姿先减去基座位置再转换向上轴。
首次接管将虚拟方块放到参考位置，并将工作桌放到其下方。
重定向以几何指尖和捏合向量为目标，复用已有解析雅可比；关节驱动器通过 `mj_step` 执行，允许实际关节角偏离目标。
`--fixed-arm` 只求解手指，机械臂保持原目标。`--hand-scale` 调整手部目标尺寸，默认 1；这不会缩放方块或手腕位移。

初始机械臂朝动捕世界 **−Z** 方向伸出，对应仿真 **+Y**。通过 J1≈−89.594° 调整初始姿态，
其余初始关节角为 J2≈−0.851°、J3≈55.479°、J4≈−1.308°、J5≈35.378°、J6≈1.018°。
初始手腕相对基座约为仿真 `(0, 0.3644, 0.6180)` m；基座位置与坐标系朝向保持既定标定。

控制键：

- **空格**：接管或暂停。暂停时物理时间也停止。world 模式保留世界对齐，不重置自由方块位置。
- **R**：重置整个物理场景；下次接管重新初始化方块和工作桌。
- **V**：全景/手部近景切换；默认全景显示机械臂与基座原点坐标轴。
- **关闭窗口 / Ctrl+C**：退出并关闭采集子进程、保存记录。

手部无效、方块刚体丢失或动捕接收超过 0.3 秒会锁存暂停；数据恢复后必须再次按空格。
手套 ADC 不参与第一版闭环控制，BLE 缺失不会阻止有效动捕驱动手部，但界面显示缺失，记录为 `null`。
`--auto-engage` 仅在首次有效帧自动接管一次，不允许跟踪丢失后自动恢复。

## 坐标对齐与物体运动

橙色半透明物体是**不碰撞的动捕参考**；蓝色物体是由重力和接触力驱动的自由方块。
只有初始化/重置会设置自由方块位姿，运行中不会用动捕轨迹覆盖它。
因此，两者分离表示仿真与现实示教不一致，不表示显示故障，也不会伪造抓取成功。

动捕刚体原点通常不等于方块几何中心。用以下参数提供固定变换 `T_rigid_cube`：

```bash
--rigid-to-cube 0.010 0.000 -0.025 0 0 0
```

前三项是**方块中心在刚体坐标系中的位置，单位 m**；后三项是方块坐标系相对刚体系的 XYZ 欧拉角，单位 deg。
上面只是语法示例，不能替代你的实测值。默认零偏移假定两个坐标系一致。
物体的实时参考变换为 `T_sim_mocap @ T_mocap_rigid @ T_rigid_cube`。
现场 `rigid2` 的局部 Y 轴朝向世界 −Y；这一朝向由动捕四元数直接表达，代码保留完整旋转，
不将世界位置 `y` 取负，也不额外添加一次 Y 翻转。只知道 Y 反向不能唯一确定绕 X 或 Z 的旋转，
因此不据此猜测额外的 STL 安装旋转。`T_rigid_cube` 仍只填写实际刚体系到 STL 中心系的固定变换。
`--alignment world --mocap-up y --base-origin-mocap 0.10 0 0.60` 是当前默认设置。
`--base-origin-mocap X Y Z` 指定机械臂基座在动捕世界中的位置，单位 m；如基座并非位于动捕原点，应填入实测值。
手腕和方块共用此变换，旋转矩阵行列式为 +1，不用单轴镜像代替坐标转换。
`--mocap-up z` 可用于 Z-up 动捕系统。
若只做不依赖世界基座位置的相对遥操作，可显式使用 `--alignment hand` 恢复首次手掌锚定模式。

## 窗口不动时

窗口区分 `WAITING FOR MOCAP`（未收到有效动捕）、`INVALID HAND`（骨架观测无效）和
`WAITING: Space to engage`（已有数据但尚未接管）。BLE ADC 只能显示接触信息，不提供手部运动姿态。
如果动捕为 0 帧，先在 FZMotion 勾选散点、刚体与灵巧手骨架，并点击 **开始 SDK 传输**；
TCP 6868 能连接并不表示应用正在发送动捕帧。用 `--inspect --no-glove --duration 5` 可只检查动捕，不占用蓝牙。

## 指尖触觉

五个 `touch` 传感器分别位于 `right_thumb/index/middle/ring/little_link_4`。
默认使用末端碰撞网格在 link 局部坐标中的包围盒，外扩 2 mm，覆盖整个末端；这不是已标定指腹。
窗口中五个 N 值是该感测区的法向接触力之和，也可能包含与桌面的接触，不是只针对方块的专用力。
感测区本身不产生碰撞；菜单启用 site group 3 可查看覆盖区域。

可编辑 `workflow/configs/gaia_sim_pads.json`，然后用 `--pads workflow/configs/gaia_sim_pads.json` 加载。
每个手指的 `pos`、`size`、`quat` 分别是 link 局部中心 m、半尺寸 m、wxyz 旋转。
若调整为很小的指腹区，要确认实际接触点仍落在区域内；否则触觉为零是合理结果。
每次运行也保存实际使用的 `pads.json`。

BLE 使用现有 A5 协议及校验和，保留 45 路 ADC，按现有采集约定分成五组，每组九路。
界面显示五组全部原始值，终端打印每组平均值；通道布置与手指顺序需要与实际手套核对。
ADC 不转换成 N，也不与虚拟力直接相减。第一版不实现触觉手套力反馈、ADC 力控制或高分辨率柔性皮肤。

## 记录与离线检查

默认每次新建 `workflow/output/rm65_gaia/sim_teleop/<时间戳>/`，`--output` 可指定尚不存在的目录。

- `metadata.json`：参数、模型单位、数据模式、退出状态和物理近似说明。
- `scene.xml`：包含绝对网格路径的 MJCF。
- `pads.json`：本次使用的感测区。
- `input.jsonl`：独立接收线程逐条保存的 IPC 动捕/ADC 帧及主机接收时间，BLE 不受界面刷新频率限制；
  动捕接收端为低延迟采用 CONFLATE，因此不是无损原始动捕归档。
- `state.jsonl`：目标/指令/实际关节角、物体/参考位置、五指 N、45 路 ADC、IK 耗时与几何误差。

已有 Hand_data 联合采集也能通过相同适配器输入：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/teleop_rm65_gaia_sim.py \
  --session /home/dx/文档/Hand_Motion/Hand_data/output/combined/20261130_224633_422754242 \
  --hand-name RightHandSys1 --rigid-name Rigid1 --auto-engage --duration 20

# 无桌面动力学检查；PNG 导出额外使用现有 Pillow 和 EGL
MUJOCO_GL=egl /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/teleop_rm65_gaia_sim.py \
  --demo --headless --duration 5 --snapshot /tmp/gaia_sim.png

/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -m unittest discover -s tests -p 'test_gaia_sim_*.py'
```

## 物理范围

这是可运行的抓取实验基础：默认质量 0.1 kg、摩擦、控制刚度和惯量未按实物辨识。
机器人采用重力补偿和关节 armature 来稳定仿真，显式 equality 表示四组 1:1 从动关节。
当前碰撞包括手/臂与方块、桌面；默认不启用机器人自身碰撞，避免原展示网格的内部重叠干扰初期验证。
若需要全手自碰撞约束，应进一步整理相邻 link 排除关系和碰撞几何。
普通 STL 碰撞采用凸包，本次凸方块适用；任意凹面 STL 不能由该入口保证形状正确。
MuJoCo 软接触允许小量穿透；日志记录最小接触距离以便调参。
在线 IK 使用有限预算，显示实际几何误差，不承诺任意手势均能达到，也不保证合成演示会抓起物体。
