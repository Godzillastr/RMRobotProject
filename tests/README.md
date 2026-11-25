# 离线验证与硬件边界

GitHub 不保存 SDK 二进制、wheel、Gaia 解包目录和原厂 PDF。
默认完整套件包含真实 SDK 导入及跨平台原件校验，运行前需按
[SDK 补齐说明](../docs/sdk_setup.md) 还原两个平台的 SDK、wheel 和两份 PDF。
“离线”表示不连接硬件，不表示无需 SDK；刚克隆的源码仓库尚不满足完整套件前提。
自行重编 Orbbec 扩展可能与保留的原件哈希不同，相关限制见补齐说明。

先激活 `Robot_env`，在项目根目录执行：

```bash
python -B -m unittest discover -s tests -p 'test_*.py' -v
```

默认测试不打开设备、不建立机械臂连接、不请求使能或下发真实运动。
使用的 SDK 替身仅代替外部通信，适配逻辑、数值、状态机、串口帧解析与采集线程仍执行实际代码。
供应商数据结构检查会加载 RealMan 原生库，但不调用 rm_init。
环境检查测试在项目目录外运行检查入口，并禁止 Python socket/Serial 调用。

| 测试 | 验证内容 |
| --- | --- |
| test_preserved_sources | 原两个 interface.py、camera 与 Orbbec 原文件 SHA256，以及符号链接目标 |
| test_vendor_sources | RealMan/KWR57 原件校验、真实 SDK frame/state 字典结构 |
| test_geometry / test_kinematics | SE(3)、五型号 MDH、独立有限差分雅可比与工具偏移 |
| test_admittance / test_admittance_controller | 恒力/恢复力/姿态积分、固定参数方程、速度/关节限位、计算失败原子性 |
| test_realman | SDK 单位和矩阵转换、型号/工作系、使能确认、阻塞 MoveJ、透传会话和失败重试 |
| test_kunwei | 手册帧、kgf→N、碎片/噪声/超时、软件去偏及后台采集故障 |
| test_camera_parameters | 从法奥项目复用的 10 项相机缓存与参数离线测试 |
| test_environment | 运行环境与 RealMan/Orbbec/Gaia 可从独立进程无硬件导入 |
| test_gaia | 两个独立回零、厂家原始帧、连接/使能/状态/限位及真实 SDK 无硬件加载、后台发送失败 |
| test_gaia_trajectory | NPZ/JSON 校验、关节重排、整段限位预检、时轴、无效帧、逾期帧和取消 |
| test_gaia_examples | CLI 默认离线、help/dry-run、输入校验和 Gaia SDK 原件哈希 |

复制基线是从法奥原项目生成的校验清单，测试运行不要求同机存在 FRRobotProject。
供应商原件校验以各目录的 SHA256SUMS 为准。

## 真实设备验收

本次交付不包含真机验证记录。使用现场设备时需分别确认：

- RM65 铭牌型号与 force_type、六轴关节顺序、基座工作系、当前 TCP 工具偏移、模型正解与实测一致性。
- 定位、停止、使能/去使能和透传在目标控制器固件上的行为；测量周期和网络尾延迟。
  每次透传前状态与帧检查有额外通信开销，离线结果不能证明能稳定运行在 5–10 ms。
- KWR57 实际 A/B/C/D 量程、接线和串口；用已知载荷确认手册 kg/kg·m 的公斤力解释及轴向正负号。
  500 Hz 是设备内部刷新，不是已测得的主机频率；软件去偏不能代替重力补偿。
- 相机驱动、USB 权限、实际彩色/深度图、内外参和资源释放；Windows 原生库未在本次 Linux 会话运行。

设备参数和限位必须由使用者按现场明确设置。默认离线测试不会更改驱动、串口延迟计时器、用户组或系统权限。

## 本次交付验证记录

2026-11-25，Linux / Robot_env / CPython 3.12.14：

- 完整套件增加 `-W error` 运行，105 项通过。
- 环境检查、RealMan 与 Orbbec 原生库导入通过；隔离模式 `python -I -B -m pip check` 通过。
- 25 项保留文件/符号链接、RealMan 原件和 KWR57 PDF 校验通过。
- 另用真实 Linux PTY 和 pyserial 验证首命令无响应重试、分片帧与单位；连续 EAGAIN 在
  0.05 s 预算下约 0.0501 s 结束，不访问物理传感器。
- 真实硬件和 Windows 运行未验证，验收边界见上文“真实设备验收”。

### Gaia 接入验证（2026-11-25）

- 完整离线套件以 `-W error` 运行，**138 项通过**，其中新增 Gaia 相关 33 项。
- RealMan/Orbbec/Gaia 三个 SDK 的无设备环境检查与隔离 pip check 通过。
- Gaia wheel、解包文件及手册共 130 项原件哈希通过；真实 native DLL 发送失败通过替身复现并正确上报。
- 原 Hand_data 中 212 帧 AKO 轨迹经新入口校验通过，204 帧有效、8 帧无效，全程未连接设备。
- 已覆盖观察到掉使能后的缓存失效、广播速度比例拒绝及连续回放报告竞态。
- Gaia 实物连接、机械回零、软件回零、运动与 Windows 运行均未执行；不能以离线结果代替现场验收。
