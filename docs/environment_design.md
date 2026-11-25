# 运行环境说明

本项目使用名为 `Robot_env` 的 Conda 环境，Python 3.12 x64，支持 Linux/Windows。
相机原生扩展的 CPython ABI 固定为 3.12，不使用 Python 3.13 或跨平台复制环境。

GitHub 不保存 SDK 二进制、wheel、Gaia 解包目录和原厂 PDF。
克隆后先按 [SDK 与资料补齐说明](sdk_setup.md) 准备当前平台的依赖；
`requirements.txt` 与启动脚本不会自动下载厂商 SDK。完整测试另需全部归档和 PDF。

`environment.yml` 声明环境名、Python 和 pip，Python 依赖统一由 requirements.txt 维护。
核心依赖为 NumPy 2、SciPy、opencv-contrib-python、pyserial、typing-extensions；不安装另一份 opencv-python，
也不安装同名 PyPI 供应商 SDK 来覆盖 vendor 中固定版本。

```bash
conda env create -f environment.yml
conda activate Robot_env
python -B scripts/check_environment.py
```

Linux 可执行 `bash start_env.sh` 创建缺失环境或更新依赖并检查。
`bash start_env.sh --check-only` 不创建环境、不安装依赖，只在现有 Robot_env 导入检查。
脚本完成后需在当前终端手动 `conda activate Robot_env`；子进程不能改变父终端的激活状态。
Windows 使用上述 Conda 命令；本项目未另外提供 PowerShell 启动器。

检查脚本验证平台、Python ABI、Python 依赖，以及 RealMan、Orbbec、Gaia 三个厂商 SDK 能否加载。
不创建 SDK 通信实例、不打开设备、不运行测试、不设置实时优先级或改驱动/串口权限。
HandSDK 1.1.1 从 vendor/gaia/sdk 按平台惰性加载，保留 Linux/Windows CPython 3.12 原件。
SDK 自身导入会在 vendor/gaia/logs 创建日志，按忽略规则管理；加载不探测串口。
第三方二进制仍依赖操作系统匹配的驱动和动态库；导入成功不代表设备已可用。

IDE/Notebook 应选 Robot_env 的解释器。Linux 本次环境位置为
`/home/dx/anaconda3/envs/Robot_env/bin/python`，其他机器以本机 Conda 环境目录为准。
依赖变更后运行 `python -m pip install -r requirements.txt`。

原 Orbbec README 中 `.venv` 启动说明属于原始供应商包装资料，为保持原件校验未改动；
本项目的环境与运行入口以根 Readme.md 和本文为准。

本机终端还继承了 ROS Humble 的 Python 3.10 PYTHONPATH，Conda 激活不会自动清除它。
核对本环境依赖时使用 `python -I -B -m pip check`，避免将外部 ROS 包的缺失依赖归到 Robot_env。
本次隔离检查通过，未改动用户全局 PATH/PYTHONPATH，也未为此额外安装 ROS 依赖。
