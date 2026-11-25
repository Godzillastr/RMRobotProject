# 睿尔曼 API2 内置 SDK

GitHub 保存 Python 源码、加载器及来源/校验记录；`Robotic_Arm/libs/` 中的动态库不提交，
需按 [SDK 补齐说明](../../docs/sdk_setup.md) 从固定上游提交获取并在本机补齐。

原始 SDK 位于 [Robotic_Arm/](Robotic_Arm/)，业务适配从 `vendor.realman` 加载。
未安装 PyPI 同名包，不修改原始 SDK 或系统 PATH/PYTHONPATH。

## 来源与版本

- 官方仓库：<https://github.com/RealManRobot/RM_API2>。
- 固定提交：`a810b9fdea29e3567c5e9155794e6ef9cc17be62`。
- 当前 Linux 原生库的纯版本查询结果为 `1.1.7`，查询未初始化线程或连接设备。
- 原始路径：`Python/Robotic_Arm/`，包括 Python 包和上游全部四个平台库。
- 来源记录：[SOURCE.json](SOURCE.json)；原件校验：[SHA256SUMS](SHA256SUMS)。
- 上游此提交根目录未提供独立 LICENSE 文件；保留源码原有声明，不据此推断额外分发许可。

```bash
cd vendor/realman
sha256sum -c SHA256SUMS
```

## 加载与生命周期

本项目入口支持 Linux/Windows x64；相机绑定还要求 CPython 3.12。
`load_sdk()` 仅导入 SDK 及其 .so/.dll，不创建 SDK 实例，不调用 rm_init，不连接设备。
`create_robot()` 在显式 connect 路径中使用进程锁调用一次 `rm_init(RM_TRIPLE_MODE_E)`，
检查初始化返回码，然后调用原始 `RoboticArm()` 构造无连接实例。
不能再从其他代码自行调用不同线程模式的 rm_init/rm_destroy，避免破坏现有连接。
适配器断开只删除自己的句柄，不调用进程级 rm_destroy。

SDK 负责通过自身相对路径加载原生库。原文件中的底层日志、平台搜索和数据舍入逻辑保持原样。
`rm_get_current_arm_state()` 和 frame 字典会将位置/欧拉角舍入到小数点后 6 位。
SDK 导入通过只证明原生库能加载，不证明网络或真实设备兼容性。

自有接口和运动语义见 [机械臂设计](../../docs/robot_arm_design.md)。
软硬件 PDF 位于 [manuals/](manuals/README.md)，当前尚无睿尔曼 PDF。
