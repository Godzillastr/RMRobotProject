# 相机模块设计说明

## 1. 模块概述

`OrbbecCamera` 管理默认 RGBD 设备，在后台采集彩色和深度图，前台读取最新图像缓存。启动时读取 SDK 内参、畸变系数和深度到彩色外参并缓存，后续返回普通数值副本；不负责预览窗口、保存文件或手眼标定。

## 2. 设计思路

将设备采集和业务读取分开，避免业务每次读取都等待 SDK 出帧。只保留最近一对图像以限制应用缓存；返回独立副本以隔离调用方修改。硬件连接推迟到 start()，由显式生命周期保证退出清理。

## 3. 架构与依赖

| 文件 | 职责 |
| --- | --- |
| [dabai.py](../modules/camera/dabai.py) | 相机生命周期、采集线程、缓存和图像转换 |
| [camera/__init__.py](../modules/camera/__init__.py) | 导出 `OrbbecCamera` |
| [modules/__init__.py](../modules/__init__.py) | 首次导入项目模块时初始化标准日志 |
| [requirements.txt](../requirements.txt) | 声明项目直接依赖及版本范围 |

先按 [环境说明](environment_design.md) 创建并激活 Conda `Robot_env`；Linux 可运行 `bash start_env.sh`。
SDK 已放在 [`vendor/orbbec`](../vendor/orbbec/README.md)，由相机模块直接引用，无需另行安装。
启动流程、Notebook 内核选择及平台限制统一见 [项目运行说明](../Readme.md)。

## 4. 对外接口与数据约定

| 接口 | 行为 |
| --- | --- |
| `OrbbecCamera(fps=30)` | 创建对象；`fps` 必须是有限正数，表示软件采集频率上限 |
| `start()` | 打开默认相机的 BGRA 彩色流、默认深度流，启动后台线程，返回自身 |
| `get_intrinsics(stream='color')` | 返回 start() 缓存的 color/depth 内参副本，包含 width、height、fx、fy、cx、cy |
| `get_distortion(stream='color')` | 返回 start() 缓存的 color/depth 畸变字典副本，包含 k1、k2、p1、p2、k3、k4、k5、k6 |
| `get_extrinsics()` | 返回 start() 缓存的深度到彩色 `T_color_depth` 独立副本，4×4 float64，平移单位 m |
| `read(timeout_ms=1000)` | 返回最近一次成功采集的图像对的独立副本 |
| `stop()` | 停止线程，释放设备，清空缓存 |

正常运行时重复 `start()` 不会重复打开设备；成功停止后重复 `stop()` 无副作用。
采集失败后需先 `stop()` 再 `start()`，不自动重连。

`read()` 的 `timeout_ms` 必须为非负整数：

- 有缓存：立即取得缓存并复制返回，不等待新帧。
- 无缓存：最多等待指定时间，超时抛 `TimeoutError`。
- `timeout_ms=0`：不等待；没有缓存时立即抛 `TimeoutError`。
- 未启动或已停止：抛 `RuntimeError`。
- 后台采集失败：抛 `RuntimeError`，`__cause__` 保留原始异常，不再返回旧缓存。

多次 `read()` 可能得到同一帧。设备不出新帧但 SDK 未报错时，旧缓存仍可读取。
`timeout_ms` 不是缓存有效期；当前接口没有时间戳、帧序号或过期判断。
每次返回的两张图都有独立数据，调用者修改数组不会影响后台缓存。

| 返回数据 | 类型与含义 |
| --- | --- |
| `color_bgra` | uint8 `(Hc,Wc,4)`，BGRA；需要三通道时调用方转换 |
| `depth_mm` | float32 `(Hd,Wd)`，单位 mm，0 表示无有效深度 |
| 内参字典 | width、height、fx、fy、cx、cy；stream 为 color/depth，默认 color |
| 畸变字典 | k1、k2、p1、p2、k3、k4、k5、k6，值均为 Python float；stream 为 color/depth，默认 color |
| 外参矩阵 | float64 `(4,4)`，`T_color_depth` 深度到彩色变换；平移单位 m |

get_intrinsics()、get_distortion() 与 get_extrinsics() 必须在成功 start() 后调用；stop() 清空三种缓存，下次启动重新读取。
内参与畸变来自同一实际选用的流 profile。内参对应原始流分辨率，图像缩放或裁剪后需相应调整。重复读取参数不会再次访问 SDK，修改返回字典不影响缓存。

`get_extrinsics()` 返回 `T_color_depth`，满足 `p_color = R @ p_depth + t`，两侧三维坐标和平移均为米；底行为 `[0,0,0,1]`。外参与 `read()` 的毫米深度采用不同单位，调用方需显式换算。该接口只提供变换，不会对齐图像；RGB 像素不能直接索引原始深度图。本项目不包含额外的图像对齐算法，调用方需要另行处理。

相机代码保持原项目不变；本项目不包含标定与人体识别算法。

## 5. 实现细节

### 初始化与相机参数

选择默认彩色分辨率/帧率并请求 BGRA 格式，深度使用默认流配置。
从实际选用的 StreamProfile.get_intrinsic() 和 get_distortion() 读取参数，检查尺寸/焦距为正、全部数值有限，
将 Python 数值分别保存到 `_intrinsics` 和 `_distortion`，不持有 SDK 参数对象。
流启动后从 `pipeline.get_camera_param().transform` 读取深度到彩色外参；v1.3.4 绑定的 `rot` 为行优先 `(3,3)` 数组，`transform` 为 `(3,)` 平移数组。平移从 SDK 的 mm 除以 1000 换算为 m。
检查数组形状、有限值、旋转正交性及行列式为 +1；旋转允许 `1e-4` 的原生浮点误差，验证后用 NumPy SVD 投影到最近的 SO(3)，使输出满足严格刚体变换检查。反射、明显非正交矩阵或坏参数直接报错，不修复任意非法矩阵。
缓存独立的 float64 4×4 数组 `_extrinsics`，不引入算法层或 SciPy 依赖。两路内参、畸变、外参与流启动全部成功后才发布缓存和管道，再启动采集线程。任一参数读取异常或无效值导致 start() 失败并清理全部参数缓存及管道，不静默使用旧配置、单位变换或零系数。

### 图像转换

彩色流使用默认分辨率及设备帧率，显式选择 BGRA，由 SDK 完成解码和格式转换。
`_to_opencv()` 对 BGRA/BGR 直接构造数组并复制缓冲区，不调用 OpenCV 颜色转换。
保留 RGB、MJPG、YUYV、UYVY、I420、NV12、NV21 的转换分支，便于其他格式接入。
当前公开接口返回 BGRA 四通道，可直接 `cv2.imshow()`；要求三通道的算法需显式转换。
设备不支持所选 BGRA 配置时启动报错，不静默改为其他格式。
深度帧仅按 Y16 解码，再转换为 `float32` 并换算毫米。
不支持的格式、坏帧、非法深度比例会使采集线程记录错误并退出，读取接口向调用方报告异常。

毫米深度 = Y16 原始值 × get_depth_scale()；例如原始 2000、比例 0.5 对应 1000 mm。
伪彩色图只用于显示，不能作为精确测距数据。

## 6. 状态、生命周期与并发

```mermaid
flowchart LR
    Device["RGBD 相机"] --> SDK["Pipeline.wait_for_frames(200)"]
    SDK --> Decode["检查两路帧并转换\nBGRA + 毫米深度"]
    Decode --> Cache["整体替换最新图像对缓存"]
    Cache --> Read["read(): 取得缓存并复制"]
    Read --> Caller["外部业务程序"]
```

`start()` 创建名为 `OrbbecCapture` 的后台线程。线程每轮等待 SDK 帧集，缺少彩色帧
或深度帧时跳过，完整时转换为图像对并更新缓存。应用层只保留一对最新图像，
不建立历史帧队列；SDK 内部缓存不由本类控制。

每轮处理结束后，线程使用停止事件等待剩余周期：

```text
等待时间 = max(0, 1 / fps - 本轮采集与转换耗时)
```

因此 `fps=30` 表示软件侧目标周期约 33.3 ms，不会把相机硬件配置成 30 FPS。
实际更新速度受设备流帧率、USB 传输和解码耗时限制，不保证精确周期。
即使外部不调用 `read()`，后台也会继续采集。

线程协调使用三个对象：

| 对象 | 用途 |
| --- | --- |
| `_condition` | 保护缓存、异常状态；通知等待首帧的读取者 |
| `_stop_event` | 请求退出采集，并中断帧间等待 |
| `_lifecycle_lock` | 串行化 `start()` / `stop()`，避免同时操作设备生命周期 |

彩色、深度图以一个元组整体替换，避免读到两次更新的混合结果。
`read()` 在锁内取得图像引用，锁外复制数组；缓存数组不再原地修改，因此复制时
不必阻塞采集线程。允许多个业务线程读取缓存。

### 停止与清理

启动失败时尝试停止已创建的管道，并重新抛出启动异常；清理失败另行记录日志。
停止时先设置退出事件并唤醒读取者，再等待线程最多 2 秒：

- 线程退出后，调用 SDK 停止设备并清空缓存与异常状态。
- 线程仍未退出时，抛异常并保留设备引用，避免释放线程正在使用的资源。
- SDK 停止失败时，同样抛异常并保留引用，可再次调用 `stop()`。

后台线程虽设为 daemon，仍应显式 `stop()` 或使用 `with`，不能依靠进程退出完成清理。

## 7. 配置与平台兼容

fps=30 为软件采集频率上限，不修改设备帧率，也不保证实际达到该频率。
当前接口不提供分辨率/设备帧率参数，使用 SDK 默认 profile，尺寸应以返回图像和内参为准。

当前封装依赖项目内置 Orbbec SDK v1；Linux/Windows x64 均使用 CPython 3.12。
目标设备 DaBai DCW 为 OpenNI 协议，RGB USB ID 为 2bc5:0559，深度为 2bc5:0659。
驱动、二进制版本、构建与许可证说明见 [SDK 文档](../vendor/orbbec/README.md)，不在模块中重复维护。

## 8. 异常处理与日志

首次导入 `modules` 或子模块时，自动配置标准 `logging`，默认 INFO、控制台输出，
格式包含时间、级别与模块名。若根 logger 已有处理器，则保留调用方配置。
相机日志名为 `modules.camera.dabai`。

`start()` 在创建 SDK 管道前自动配置原生日志：WARNING 及以上写入项目根目录的
`Log/`（Linux）或 `%TEMP%/FRRobotProject/OrbbecSDK/`（Windows，避开中文项目路径），控制台仅保留 FATAL；该设置作用于进程内的 Orbbec SDK。
Linux 日志目录按模块位置确定，Windows 使用系统临时目录。Python 层采集异常仍记录并抛出，
不会因 SDK 日志分流而被忽略。Notebook 无需再配置 SDK 日志。

- INFO：开始启动、采集线程启动、首帧到达、设备释放。
- DEBUG：重复启动、缓存等待超时。
- ERROR：启动、后台采集、设备停止或清理失败；捕获的异常附带堆栈。

逐帧采集不输出日志。需要调试时可使用 `logging.getLogger().setLevel(logging.DEBUG)`。

参数错误使用 ValueError；无首帧超过 timeout_ms 抛 TimeoutError；未启动、已停止或后台失败时 read() 抛 RuntimeError。
后台失败保存原异常到 `_error`，停止采集并唤醒等待者，read() 通过异常链上报，不返回旧缓存。
采集失败后需显式 stop() 再 start()，不会自动重连。
get_intrinsics()、get_distortion() 和 get_extrinsics() 返回最近成功启动时的参数，后台采集故障不会自动删除这些参数；不能用它们判断设备是否仍在出帧。前两个接口的非法 stream 抛 ValueError；三个接口在未初始化或成功 stop() 后调用均抛 RuntimeError。

## 9. 简单示例

示例会打开已连接的相机，退出 with 时自动停止。

```python
from modules.camera import OrbbecCamera

with OrbbecCamera() as camera:
    intrinsics = camera.get_intrinsics("color")
    distortion = camera.get_distortion("color")
    T_color_depth = camera.get_extrinsics()
    color_bgra, depth_mm = camera.read(timeout_ms=5000)
```

## 10. 已知限制与扩展方向

未做彩色/深度空间对齐或硬件曝光同步，不能直接用 RGB 像素位置索引深度图。
没有多设备选择、自动重连、帧序号、时间戳或缓存过期判断；read() 可能多次返回同一帧。
没有预览、文件保存、JPEG/Base64 或图像叠加接口，这些由调用方负责。
畸变参数原样来自 SDK，不自行标定或证明其精度。SDK 返回全零时保留全零，不能据此证明图像已经去畸变；当前 v1 绑定不提供畸变模型字段。不支持获取畸变或深度到彩色外参的设备会在 start() 阶段报错。
后续扩展需明确图像坐标、缓存与线程语义，不将软件 fps 等同于硬件出帧率。

## 11. 相关文件与参考资料

[采集实现](../modules/camera/dabai.py)、[公共入口](../modules/camera/__init__.py)、[SDK 说明](../vendor/orbbec/README.md)、[项目运行说明](../Readme.md)、[统一日志配置](../modules/__init__.py)。

外参约定依据固定版本上游源码：[SDK v1.10.16 类型定义](https://github.com/orbbec/pyorbbecsdk/blob/v1.3.4/sdk/include/libobsensor/h/ObTypes.h#L454-L469)（方向与毫米单位）、[Python v1.3.4 类型绑定](https://github.com/orbbec/pyorbbecsdk/blob/v1.3.4/src/pyorbbecsdk/types.cpp#L371-L420)（数组布局与字段名）。离线缓存测试见 [test_camera_parameters.py](../tests/test_camera_parameters.py)，不连接真实设备；新增外参接口尚未实机验证。
