# 实时查看动捕散点 ID、刚体与灵巧手

入口：[`scripts/view_mocap_live.py`](../scripts/view_mocap_live.py)。只订阅动捕数据，不连接机器人、不下发运动。

```bash
/home/dx/文档/Hand_Motion/.venvs/capture/bin/python \
  scripts/view_mocap_live.py --mocap-host 169.254.51.77
```

在 FZMotion 勾选散点、刚体、自定义骨骼/灵巧手并开始 SDK 传输。主机地址需要与实际动捕电脑一致；ZeroMQ TCP 端口默认 6868，可用 `--sdk-port` 修改。使用已有的 `capture` 环境，其中包含 NumPy、Matplotlib/Tk、pyzmq 和 protobuf。

## 如何查看点 ID

左侧为 Y 向上的三维场景，右侧为 XZ 俯视图。点旁边的数字是 SDK 标记 ID。**点击右侧俯视图中的点**，窗口底部和终端会显示完整 ID、名称和 XYZ；选中点的坐标随新帧更新。可按空格暂停显示，再点选密集点。

- 青色点：名称为 `Marker数字` 或未命名的独立散点。
- 橙色点：名称以 `Rigid` 开头的刚体标记，如 `Rigid1Marker20300`。
- 灰色点：其他具名资产标记，如手部实测标记。
- 刚体：名称、刚体 ID、位置及红 X / 绿 Y / 蓝 Z 姿态轴。
- 灵巧手及其他骨架：关节点与父子连线，每个资产使用不同颜色。

数字 ID 不用于推断归属，颜色分类基于现有 SDK 名称约定。窗口会显示独立散点数、全部标记数、已跟踪刚体数和可绘制骨架数。

操作：

| 操作 | 作用 |
| --- | --- |
| 在左侧拖动鼠标 | 旋转三维视角 |
| 在右侧点选散点 | 显示 ID、名称和坐标，并打印到终端 |
| 空格 | 冻结/恢复画面；接收仍继续 |
| `r` | 按当前帧重新适配视野 |
| `i` | 显示/隐藏点的 ID 标签 |
| 关闭窗口或 Ctrl+C | 退出显示，释放订阅连接 |

## 灵巧手坐标模式

骨架的世界/局部模式由 FZMotion 设置决定。若已确认是世界坐标：

```bash
/home/dx/文档/Hand_Motion/.venvs/capture/bin/python \
  scripts/view_mocap_live.py --mocap-host 169.254.51.77 --skeleton-space world
```

若为相对坐标，使用 `--skeleton-space local`。局部模式下按父节点逐级合成位置和朝向。

默认模式为 `unknown`：复用 Hand_data 中已验证的标准手解析逻辑，仅在同帧具名散点足以独立验证时自动适配标准手；其他未知模式的骨架保持隐藏并提示设置模式，避免猜测手形。手部显示的是 SDK 骨架，并非 GaiaHand 机器人网格。

不显示未跟踪刚体及无观测支持的低置信度关节。新帧缺失的资产立即消失；连续一秒没有新的帧号时清空画面并标注 STALE，避免把旧点误认为当前点。主动冻结时保留画面并明确标为 FROZEN。

## 单位、性能和资源

默认按 mm 显示原始 SDK XYZ，不执行基座标定或轴向转换。`--unit cm/m` 只改变单位标注和刚体轴长度约定，请与 SDK 输出单位保持一致。`--fps 15` 设置界面刷新上限，订阅只保留最新帧，避免积压旧数据；绘图性能仍取决于资产数量。

默认读取本机资源：

- `~/文档/Hand_Motion/Hand_data/resources/sdk/hdx/fzmotion/LusterFrameStruct.desc`，可用 `--schema` 修改。
- `~/文档/Hand_Motion/Hand_data/modules/mocap/geometry.py`，可用 `--hand-data` 修改工程根目录；没有修改该工程的文件。

## 无窗口验证

读取当前一帧保存 PNG：

```bash
/home/dx/文档/Hand_Motion/.venvs/capture/bin/python \
  scripts/view_mocap_live.py --mocap-host 169.254.51.77 \
  --save-preview /tmp/mocap_preview.png --timeout 10
```

使用模拟散点、刚体和五指骨架检查绘图：

```bash
/home/dx/文档/Hand_Motion/.venvs/capture/bin/python \
  scripts/view_mocap_live.py --demo --save-preview /tmp/mocap_demo.png
```

模拟数据明确标为 DEMO，坐标为 mm；预览文件拒绝覆盖已有文件。普通实时模式使用 Tk 桌面窗口，需要有效 DISPLAY；保存预览使用 Agg，不需要桌面。

## 接到底座计算

确认实物底座的三个点后，将其 ID 填入：

```text
scripts/calculate_base_mount.py --live --marker-ids 点1ID 点2ID 点3ID --base-y-mm -10
```

请用实际数字替换三个 ID。独立点的 ID 在遮挡后可能改变，需要以当前画面重新确认。
