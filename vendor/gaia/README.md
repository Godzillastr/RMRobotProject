# Gaia HandSDK 原件

本目录随 GitHub 保存加载器、来源与校验记录；下述 wheel、`sdk/` 解包资源和 PDF 需在本机补齐，
不进入 Git。文件名、获取方式和解包步骤见 [SDK 补齐说明](../../docs/sdk_setup.md)。

固定保存用户提供的 **HandSDK 1.1.1**，导入名为 `hand`。
原始文件来自 `Hand_data/resources/sdk/hand/packages/`；完整来源、平台和 wheel 哈希见
`SOURCE.json`，归档与解包原件的校验清单见 `SHA256SUMS`。
旧项目 VERSION.json 标记的旧 Windows 1.1.0 不代表这里所用版本。

- `packages/`：Linux manylinux_2_31 x86_64 和 Windows AMD64 的 CPython 3.12 wheel 原件。
- `sdk/linux_x64/`、`sdk/windows_x64/`：对应 wheel 原样解包，包含原生依赖与 dist-info。
- `manuals/HandSDK开发指南(Python版).pdf`：用户提供的原厂指南原件。
- `__init__.py`：项目加载入口；不改 SDK 原件、不向 Conda 安装 SDK、不修改全局搜索路径。

`load_sdk()` 按平台惰性加载固定包；进程已导入其他来源 `hand` 时拒绝混用。
一般业务使用 `modules.hand.GaiaHand`。要求 CPython 3.12 x64，Linux glibc >= 2.31；
本次 Linux glibc 2.35 验证加载，Windows 仅归档，未实际验证。

加载不创建机械手或探测串口；上游 SDK 导入会在 `vendor/gaia/logs/` 创建日志，已加入忽略规则。
NumPy、SciPy、pyserial、typing-extensions 由根 requirements.txt 管理。

wheel METADATA 记录上游 `https://gitee.com/stellarrobot/handsdk.git` 和 MIT 分类信息；
归档包未提供独立完整 LICENSE，未自行补写授权文本。

机械回零和发送观测依赖固定 1.1.1 单手 SDK 私有接口，升级时须重新验证。
SDK 命令提交、主机发送和设备执行是不同阶段；本包不提供机械回零完成反馈或到位保证。
