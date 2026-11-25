# 克隆后补齐 SDK 与原厂资料

GitHub 仓库保存 Python 源码、配置、测试、Markdown、构建脚本、许可证、来源记录和校验清单。
SDK 动态库、Python 原生扩展、wheel 安装包、Gaia wheel 解包目录以及原厂 PDF 不提交。
这些文件可以保留在本机；`.gitignore` 会排除它们。

本文依据仓库内的 `SOURCE.json`、供应商 README 和 `SHA256SUMS` 记录固定版本；
不假定上游最新版与本工程兼容。使用 Linux/Windows x64、CPython 3.12；
Linux HandSDK 要求 glibc >= 2.31。不要将另一平台的文件改名后使用。

## 先准备环境

在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate Robot_env
```

`requirements.txt` 只安装通用 Python 依赖，不下载厂商 SDK。
先按下面步骤补齐 SDK，再运行 `scripts/check_environment.py` 或 `start_env.sh`；
启动脚本不会自动下载这些文件。

| 设备 | 固定版本或来源 | 本机补齐位置 |
| --- | --- | --- |
| RealMan RM65 | RM_API2 提交 `a810b9fdea29e3567c5e9155794e6ef9cc17be62`；Linux API 版本记录为 `1.1.7` | `vendor/realman/Robotic_Arm/libs/` |
| GaiaHand20 | HandSDK `1.1.1`、CPython 3.12 x64 的两个平台 wheel | `vendor/gaia/packages/`、`vendor/gaia/sdk/` |
| 大白 RGBD | pyorbbecsdk `v1.3.4`，提交 `7c8328700110b17ede015ea84b464997a9968744`；Orbbec SDK `1.10.16` | `vendor/orbbec/linux_x64/` 或 `windows_x64/` |
| 坤维 KWR57 RS485 | 不需要厂商二进制 SDK，驱动使用 pyserial | 无运行库需要补齐 |

运行时只需补齐当前操作系统的 SDK；完整原件校验与默认完整测试还要求两个平台的全部归档及下述 PDF。

## RealMan API2

从 [RealMan 官方 RM_API2 固定提交](https://github.com/RealManRobot/RM_API2/tree/a810b9fdea29e3567c5e9155794e6ef9cc17be62/Python/Robotic_Arm)
取得 `Python/Robotic_Arm/libs/`，按原目录结构复制到本项目：

```text
vendor/realman/Robotic_Arm/libs/
├── linux_x86/libapi_c.so    # 上游名称如此，供 Linux x64 使用
├── linux_arm/libapi_c.so   # 完整原件校验所需；不代表本项目支持 ARM
├── win_64/api_c.dll
└── win_32/api_c.dll        # 完整原件校验所需；运行入口仅支持 x64
```

仓库已保存对应 Python 源码，不要用其他版本源码覆盖它，也不要用 `pip install Robotic_Arm`
代替本项目相对路径加载。来源和每个文件的 SHA256 见
[`SOURCE.json`](../vendor/realman/SOURCE.json) 与 [`SHA256SUMS`](../vendor/realman/SHA256SUMS)。

## Gaia HandSDK

向项目维护者或厂商获取与下表哈希一致的 HandSDK 1.1.1 wheel。
现有包的元数据记录了 [厂商上游入口](https://gitee.com/stellarrobot/handsdk.git)，
但本项目原件来自用户提供的归档，不保证该入口公开提供同一 wheel；没有确认可用的直接下载地址。
请勿用同名 PyPI 包或其他版本替代。

将原始 wheel 保存到 `vendor/gaia/packages/`：

| 文件名 | SHA256 |
| --- | --- |
| `handsdk-1.1.1-cp312-cp312-manylinux_2_31_x86_64.whl` | `6787c402c82e15e1a247b1bf35f319fc1218132cafbd3a6182c93966cb0b43a1` |
| `handsdk-1.1.1-cp312-cp312-win_amd64.whl` | `90f9650e1c7081fc058db5171a2268e043b13553a3d69ab5adba220d9d40d828` |

使用已激活环境的 Python 解包。以下两条分别用于 Linux 和 Windows；完整校验需两者都执行：

```bash
python -m zipfile -e vendor/gaia/packages/handsdk-1.1.1-cp312-cp312-manylinux_2_31_x86_64.whl vendor/gaia/sdk/linux_x64
python -m zipfile -e vendor/gaia/packages/handsdk-1.1.1-cp312-cp312-win_amd64.whl vendor/gaia/sdk/windows_x64
```

直接解包 wheel 的全部内容，保留 `hand/`、`handsdk.libs/`（Linux）和 `handsdk-1.1.1.dist-info/`，
不要额外嵌套 wheel 文件名目录。项目通过 `vendor.gaia` 加载这些文件，不把 wheel 安装到环境中。
文件级校验见 [`vendor/gaia/SHA256SUMS`](../vendor/gaia/SHA256SUMS)。

## Orbbec 相机 SDK

版本和构建来源见 [保留的 Orbbec 说明](../vendor/orbbec/README.md)。
上游为 [pyorbbecsdk 固定提交](https://github.com/orbbec/pyorbbecsdk/tree/7c8328700110b17ede015ea84b464997a9968744)。
本工程原 CPython 3.12 扩展是本地编译产物，没有已确认的公开下载地址；
可向项目维护者取得匹配归档，或从固定源码重新构建。

Linux x64 本机目录需要：

```text
vendor/orbbec/linux_x64/
├── pyorbbecsdk.cpython-312-x86_64-linux-gnu.so
├── libOrbbecSDK.so -> libOrbbecSDK.so.1.10
├── libOrbbecSDK.so.1.10 -> libOrbbecSDK.so.1.10.16
├── libOrbbecSDK.so.1.10.16
├── libdepthengine.so -> libdepthengine.so.2.0
├── libdepthengine.so.2.0
├── liblive555.so
└── libob_usb.so
```

复制时保留符号链接，例如 Linux 使用 `cp -a`。扩展需保留 `$ORIGIN` RUNPATH，加载同目录动态库。
Windows x64 的 `vendor/orbbec/windows_x64/` 需要
`pyorbbecsdk.cp312-win_amd64.pyd`、`OrbbecSDK.dll`、`depthengine_2_0.dll`、`live555.dll`、`ob_usb.dll`。
两平台的 `SHA256SUMS` 已随源码保存，可用于核对项目维护者提供的原归档。

重新构建使用仓库保留的 `vendor/orbbec/build.sh` 或 `build.ps1`，两者均校验固定上游提交，
并使用 pybind11 `2.13.6`。这些历史构建脚本固定读取项目 `.venv` 的解释器，
不直接读取 Conda 的 `Robot_env`；需要单独创建 CPython 3.12 x64 的构建环境：

```bash
python -m venv .venv
bash vendor/orbbec/build.sh
```

Windows 在已激活 CPython 3.12 x64 的 PowerShell 中运行：

```powershell
python -m venv .venv
powershell -NoProfile -ExecutionPolicy Bypass -File vendor/orbbec/build.ps1
```

构建还需要 Git、CMake，Linux 需要 G++/Python 开发头文件，Windows 需要 Visual Studio C++ 工具及 Windows SDK。
构建脚本会联网取得源码和构建依赖，并重写本机对应平台的 `SHA256SUMS`。
不同编译环境产物的哈希可能不同，原 `tests/preserved_sources.json` 仍记录原归档基线，
因此重新构建不保证通过原件逐字节校验；如需保持基线测试通过，应取得匹配的原归档。
有意更换构建基线时需审查并同步对应说明和校验记录。

Windows DaBai DCW 还需官方 OpenNI 驱动和 Microsoft Visual C++ x64 运行库；
安装说明见原 Orbbec README。Linux 需按设备要求配置 USB 权限。

## 原厂 PDF（阅读可选，完整原件校验必需）

PDF 由项目维护者或原厂另行提供，不随 GitHub 仓库分发：

| 资料 | 本机放置路径 |
| --- | --- |
| KWR57 RS485 用户手册，原归档共 14 页 | `vendor/kunwei/manuals/KWR57_RS485_User_Manual.pdf` |
| HandSDK Python 开发指南 | `vendor/gaia/manuals/HandSDK开发指南(Python版).pdf` |

PDF 不参与设备运行，但原件校验测试会读取它们，需与各目录的 `SHA256SUMS` 一致。
睿尔曼和相机当前没有已归档 PDF，资料入口见各供应商 `manuals/README.md`。

## 校验和运行检查

完整归档补齐后，Linux/Git Bash 可在项目根目录依次执行：

```bash
(cd vendor/realman && sha256sum -c SHA256SUMS)
(cd vendor/gaia && sha256sum -c SHA256SUMS)
(cd vendor/orbbec/linux_x64 && sha256sum -c SHA256SUMS)
(cd vendor/orbbec/windows_x64 && sha256sum -c SHA256SUMS)
(cd vendor/kunwei/manuals && sha256sum -c SHA256SUMS)
```

这些完整清单包含两个平台、Gaia wheel 与 PDF；只补齐当前平台时，缺失其他归档会报错。
Windows PowerShell 可用 `Get-FileHash -Algorithm SHA256 <文件路径>` 对照清单中的哈希逐项核对。

在激活的 `Robot_env` 中执行当前平台导入检查：

```bash
python -B scripts/check_environment.py
```

检查仅加载依赖和 SDK，不连接设备、不使能、不运动。
完整默认离线测试的命令和前提见 [tests/README.md](../tests/README.md)。
刚克隆且尚未补齐文件时，SDK 导入或原件校验失败是缺少外部依赖所致；
安装通用 Python 依赖无法替代上述文件。所有补齐文件仍受忽略规则管理，不需要强制加入 Git。
