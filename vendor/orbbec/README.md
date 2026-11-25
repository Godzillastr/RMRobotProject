# 内置 Orbbec SDK v1（Linux / Windows）

适用于 DaBai DCW（OpenNI 协议），统一要求 **CPython 3.12、x64**。
业务代码保持 `from vendor.orbbec import Pipeline, Config, sdk`。
不安装 PyPI 的 pyorbbecsdk，不修改全局 PYTHONPATH 或 PATH。

## 目录

```text
vendor/orbbec/
├── __init__.py        # 按系统加载扩展；Windows 用 os.add_dll_directory
├── linux_x64/        # Linux .so、符号链接及 SHA256SUMS
├── windows_x64/      # Windows .pyd、官方 DLL 及 SHA256SUMS
├── build.sh          # Linux 重建
├── build.ps1         # Windows 重建
├── LICENSE           # Python wrapper 许可证
└── SDK_LICENSE.txt   # 原生 SDK 及第三方许可
```

Linux 扩展使用 `$ORIGIN` RUNPATH，依赖相邻动态库。Linux 符号链接必须由 Git
正确检出，不要直接使用 Windows 检出时得到的短文本占位文件。
Windows DLL 搜索句柄保留到进程结束，支持 SDK 延迟加载其依赖。
虚拟环境必须在目标系统创建，不能跨 Linux/Windows 复制。

## 构建来源

- 官方 Python wrapper：`orbbec/pyorbbecsdk` 标签 `v1.3.4`。
- 固定提交：`7c8328700110b17ede015ea84b464997a9968744`。
- 原生库：上游随附 Orbbec SDK **v1.10.16**，未修改、未重新编译闭源原生库。
- 本地编译：Python 扩展绑定；pybind11 固定 **2.13.6**，支持 NumPy 2.x。
- Linux 既有产物：CPython 3.12.14 / GCC 11，原二进制内容保持不变。
- Windows：CPython 3.12.10 / MSVC x64；修正上游 GCC 编译参数，启用 UTF-8。
- 每个平台目录提供 SHA256SUMS；不提交构建工具环境、源码下载或中间产物。

来源：<https://github.com/orbbec/pyorbbecsdk/tree/v1.3.4>。

## 启动

Linux：`./start_env.sh`。
Windows：`./start_env.ps1`；只检查环境可用 `./start_env.ps1 -CheckOnly`。
需要本机已安装 CPython 3.12 x64。首次启动创建 `.venv` 并安装项目依赖。
Windows 可以显式指定解释器：

```powershell
.\start_env.ps1 -PythonExecutable C:/Python312/python.exe
```

Windows 大白 DCW 深度接口还需要官方 OpenNI 驱动；USB 枚举成功不代表驱动就绪。
本次使用官方 `SensorDriver_V4.3.0.22.exe`（Orbbec Inc. 数字签名）。下载与说明：
<https://github.com/orbbec/OrbbecSDK/tree/main/misc/driver>。
安装驱动需要管理员权限，仅首次配置设备时执行，不在启动脚本中自动安装。
MSVC 运行库使用 Microsoft Visual C++ 2015–2022/更新版本 x64 Redistributable。
不要将不明来源 DLL 放入系统目录。

## 重新构建

准备项目 `.venv`、Git、CMake，以及目标平台编译工具链。
Linux 需要 G++ / Python 开发头文件；Windows 需要 Visual Studio C++ 工具及 Windows SDK。

```bash
bash vendor/orbbec/build.sh
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File vendor/orbbec/build.ps1
```

Windows 构建在独立临时目录安装 pybind11 并保留源码/中间产物以便排错。
构建后只复制 `.pyd` 和 `.dll`，不分发链接用 `.lib`。
更换扩展前退出相机程序和 Notebook 内核，完成后重启。

## 测试入口

测试程序统一维护在项目 `tests/` 中，启动脚本只准备环境，不运行测试。
此前的独立相机实测脚本已删除，当前没有专用相机自动测试入口。
后续真实相机测试也应放入 `tests/` 并显式执行，不加入默认离线测试发现流程。
离线测试命令与硬件验证边界见 [项目运行说明](../../Readme.md#运行代码与测试)。

## 历史验证记录

以下结果记录当时的测试，测试脚本随后已删除，不代表当前版本已重新验证。

2026-09-27：Windows 本地编译及 SDK 导入通过；DaBai DCW 真实读取内参、
640×360 彩色/深度图、有效深度和资源释放通过。这是当时的历史结果；当前接口与实现见 [相机设计说明](../../docs/camera_design.md)。
Linux 原有文件和链接目标的 SHA256 全部一致，未在本 Windows 会话重新做 Linux 实机测试。
