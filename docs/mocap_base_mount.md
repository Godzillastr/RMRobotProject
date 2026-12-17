# 用底柱标记点计算机械臂安装坐标

程序：[`scripts/calculate_base_mount.py`](../scripts/calculate_base_mount.py)。手动输入仅需 NumPy；实时接收另外使用 pyzmq、protobuf 和本机供应商协议文件。程序不连接机械臂。

## 直接读取现场的三个散点

当现场只有 `Rigid1` 和底柱周围的三个独立散点时，不必手动填写坐标。FZMotion 中勾选散点输出并开始 SDK 传输，运行：

```bash
/home/dx/文档/Hand_Motion/.venvs/capture/bin/python \
  scripts/calculate_base_mount.py --live \
  --mocap-host 169.254.51.77 \
  --base-y-mm -10 \
  --output workflow/output/calibration/base_mount.json
```

使用 `capture` 环境是因为它已经包含接收依赖；当前 `mimic` 环境没有 pyzmq。主机地址需要与实际动捕电脑一致。默认 TCP 端口为 6868，最长等待 10 秒，可用 `--sdk-port`、`--timeout` 修改。

程序接收一帧新的数据，自动选择名称为 `Marker数字` 或空名称的三个散点，排除录制格式中的 `RigidMarker数字`。不会将 `Rigid1` 位姿当作散点，也不会按 ID 数值范围判断归属。如果独立散点不是恰好三个，会等待至超时并打印所见 ID/名称，避免任取前三个。自定义散点名称可用 `--marker-ids ID1 ID2 ID3` 指定；刚体标记不能用于此标定。

输出同时保留该帧的帧号、选中点的 ID/名称和原始 XYZ，便于检查。使用单帧测量，请保持底柱标记静止；本程序没有执行多帧平均或验证实际标定精度。

默认协议文件为 `~/文档/Hand_Motion/Hand_data/resources/sdk/hdx/fzmotion/LusterFrameStruct.desc`，可用 `--schema` 指定其他位置。现场 SDK 数值默认按 mm 解释，若传输设置不同，应显式指定 `--unit`。

## 测量约定

- 动捕 +Y 竖直向上，XZ 为桌面平面。
- 机械臂底柱轴线竖直，基座坐标原点在柱轴上，基座 +Z 向上。
- 三个标记球的中心到柱轴等距。输入的是动捕测量的球中心，不是贴合柱面的接触点。
- 安装原点在动捕中的 Y 单独给出，默认 **-10 mm**：适用于基座原点位于桌面、动捕原点高于桌面 10 mm 的情况。标记点的 Y 不参与水平圆拟合。
- 圆心不能确定基座的 +X 朝向。没有朝向时，程序只输出安装原点。

## 运行

以下是**演示坐标，不是现场测量值**，输入点单位默认 mm：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python \
  scripts/calculate_base_mount.py \
  --point 150 50 200 \
  --point 100 55 250 \
  --point 50 48 200
```

将三个 `--point` 替换为实际点。此例得到圆心 `(X=100, Z=200) mm`，半径 `50 mm`，底座原点在动捕中为 `[100, -10, 200] mm`。

可继续追加 `--point X Y Z`，四点及以上使用最小二乘圆拟合并报告残差。

参数：

| 参数 | 作用 |
| --- | --- |
| `--unit mm` | 输入点单位，可选 `mm`、`cm`、`m` |
| `--base-y-mm -10` | 基座原点的动捕 Y 坐标；该参数始终使用 mm |
| `--base-x-yaw-deg 0` | 已测量的基座水平朝向；省略时不输出完整矩阵 |
| `--output base_mount.json` | 同时保存 JSON；不会覆盖已有文件 |

例如动捕原点高于基座原点 12 mm，修改为 `--base-y-mm -12`。

## 朝向与矩阵

`--base-x-yaw-deg` 表示：从动捕 +X 开始，朝动捕 -Z 转到机械臂基座 +X 的角度。

- `0°`：基座 +X 沿动捕 +X，基座 +Y 沿动捕 -Z。
- `90°`：基座 +X 沿动捕 -Z，基座 +Y 沿动捕 -X。
- 始终假设基座 +Z 沿动捕 +Y，无法用此方法识别底座倾斜。

如果另外测量了柱轴前方沿基座 +X 的方向点 `(x_dir, z_dir)`，圆心为 `(cx, cz)`，则朝向为：

```python
yaw_deg = np.degrees(np.arctan2(-(z_dir - cz), x_dir - cx))
```

确认两者 +X 同向时，在上面的运行命令后追加：

```bash
  --base-x-yaw-deg 0 --output base_mount.json
```

输出 `T_base_mocap` 将原始动捕坐标转到机械臂基座，`T_mocap_base` 是逆变换。两侧位置以及矩阵的平移项均使用**米**：

```python
p_base_m = T_base_mocap[:3, :3] @ p_mocap_m + T_base_mocap[:3, 3]
R_base_object = T_base_mocap[:3, :3] @ R_mocap_object
```

朝向为零时：

```text
x_base = x_mocap - cx
y_base = -(z_mocap - cz)
z_base = y_mocap - base_y
```

这些等式中的所有坐标须采用同一种长度单位。

## 检查结果

三点投影共线或近共线时程序拒绝求圆；应尽量沿底柱分散摆放。三点必定可定圆，零残差不能代表真实精度。四点以上的残差也只能反映点与圆的一致性，不能验证安装高度或朝向。

本工具独立输出安装坐标，没有改动回放脚本。后续将矩阵接入回放时，应替代预览用的旋转和平移，包括 `world_p[2] = 0`，避免重复转换轴向。历史动捕录制只有在世界原点和轴向保持一致时才可使用同一标定结果。
