# 50 mm 方块的 MuJoCo 动捕还原

本入口还原 50 × 50 × 50 mm 方块和三个直径 5 mm 的球，按记录到的刚体位姿回放。它使用测量轨迹设置位姿；当前结果不用于判断机械手是否能够通过接触力抓起方块。

## 查看本次结果

从项目根目录运行：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/replay_mocap_cube.py \
  --replay workflow/output/rm65_gaia/cube_reconstruction/20261205_221830_136578913
```

空格暂停或继续，R 从头播放，+/- 调整为 0.125～8 倍速；鼠标操作沿用 MuJoCo viewer。窗口循环播放并跟随方块，关闭窗口退出。白色为方块，灰色为模型标记球，青色十字为逐帧实测球心。初始位置下方的支撑板只是空间参考，并非从动捕测得的桌面；本入口没有物体接触求解。

当前自动执行环境无法连接 `DISPLAY=:1`，因此本次未完成交互窗口的桌面操作验收。离屏 EGL 渲染、场景加载、位姿更新，以及暂停/变速/循环的控制逻辑已验证。上面的命令须在能访问桌面显示的终端运行。

无需窗口可查看输出目录的 `preview.png`（四个关键帧）、`preview_0.png` 至 `preview_3.png`。本次另提供 `preview.mp4`，为完整轨迹的 MuJoCo 离屏渲染视频。

## 重新导出

原始采集目录保持只读；新输出目录须不存在，入口拒绝覆盖已有目录。

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python scripts/replay_mocap_cube.py \
  --session /home/dx/文档/Hand_Motion/Hand_data/output/combined/20261205_221830_136578913 \
  --output workflow/output/rm65_gaia/cube_reconstruction/cube_50mm_new \
  --side-mm 50 --ball-diameter-mm 5 --adhesive-height-mm 0 --unit mm \
  --preview
```

`--preview` 在首次导入 MuJoCo 前默认选择 EGL，无需桌面。若需要导出后立即打开窗口，使用 `--view`；同时使用 `--preview --view` 时须有可用桌面 OpenGL。要重新渲染已有导出的预览图，可用 `--replay <导出目录> --preview`，不打开窗口。

输出文件：

- `scene.xml`：自包含 MJCF，初始帧的 50 mm 方块与三球；无外部网格依赖。所用 box 与现有 12 三角面的 50 mm STL 几何等价。
- `trajectory.npz`：`time_s`、`frame_numbers`、`cube_position_m`、`cube_rotation`、`markers_m`。位置为 m，旋转矩阵将方块局部列向量变换到仿真世界。
- `calibration.json`：源文件与导出文件 SHA256、球编号、单位、尺寸、假设、固定变换、误差。`rigid_to_cube` 即 `T_rigid_cube`，把方块局部点变换到动捕刚体局部。`model_markers_cube_m` 是理想等边距布局；`measured_markers_rigid_m` 是全段实测局部球心的中位数。
- `preview.png` 与四张单帧图：MuJoCo 渲染结果。

单独打开 `scene.xml` 只显示初始场景，动态轨迹由上述 Python 入口从 NPZ 加载。导出的 MJCF 及 NPZ 可复制到其他目录，路径无需相应改写；查看器仍需要安装 NumPy、SciPy 和 MuJoCo。

## 标定约定与本次误差

录制使用刚体 `Rigid2`（id=1），球编号依次为 `20100、20101、20102`。元数据单位是 unknown，本次根据实物尺寸及数据尺度显式采用 mm，输出清单保留这一假设。动捕 Y-up 到仿真 Z-up 的变换为 `(X,Y,Z) -> (X,-Z,Y)`，保持右手系。

三个球在方块同一面靠近三个角。按球心距相邻边近似相等拟合面中心和方向，并选择首帧朝动捕 +Y 的法线为朝外方向。球心平面到方块中心距离为 `25 + 2.5 + 胶层高度` mm，当前胶层高度为 0。若实际使用底座或厚胶，请传入实测额外高度重新导出。照片不能精确给出球心距边的位置，等边距假设仍限制几何中心和方向的绝对精度。

本次完整录制 3204 帧、26.676081 秒。时间使用主机单调收包时间，不是硬件曝光时间。位置线性插值，旋转使用四元数球面插值。

| 指标 | 结果 |
| --- | --- |
| 拟合球心间距 | 37.941 mm |
| 拟合球心距边 | 6.029 mm |
| 三球等边距布局误差 | 0.511 / 0.723 / 0.511 mm |
| 球心局部跟踪 RMS / P95 / 最大偏差 | 0.056 / 0.097 / 0.282 mm |
| 全段模型球心对实测球心 RMS / 最大偏差 | 0.597 / 0.973 mm |

局部跟踪误差衡量球与刚体的相对稳定性，模型对实测误差还包括等边距布局的近似；两者均不是方块绝对位姿精度的独立标定结果。

## 验证

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -B -m unittest discover -s tests -p test_mocap_cube.py -v
```

覆盖已知刚体偏移下的中心恢复、旋转插值、轴与单位换算、球径/胶层、错误数据拒绝、MJCF 编译和位姿、导出重载及校验和、回放控制。已有 `test_geometry.py` 与 `test_gaia_sim_scene.py` 也已运行通过；本次新增功能未连接任何硬件。
