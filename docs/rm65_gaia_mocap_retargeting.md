# RM65 + GaiaHand 动捕重定向与 MuJoCo 回放

入口为 [`scripts/replay_rm65_gaia_demo.py`](../scripts/replay_rm65_gaia_demo.py)。默认录制为 `20261127_222637_317453262`。脚本在 MuJoCo 中计算并回放关节轨迹，全程离线。

当前用 `--ako-thumb-anchor` 回放接触动作。机械臂调整 GaiaHand 的腕位姿，跟踪录制的拇指尖位置，同时用**原始尺度的四条拇指到其余指尖的向量**保留五指的相对运动。手型和末节方向仍以缩放后的手部关键点作参考。这一安排让录制中的捏合幅度保留在真实尺度上，也允许腕部位置随 GaiaHand 的手指长度调整。

## 运行

在 MuJoCo 窗口查看录制的 11.85–12.70 秒：

```bash
cd /home/dx/文档/RMRobotProject
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python \
  scripts/replay_rm65_gaia_demo.py \
  --ako-thumb-anchor --view --start 11.85 --end 12.70
```

对这个命令，脚本先求解指定区间，再回放 1 秒初始化、2 秒直线接近、1 秒停顿和录制动作。接近阶段手腕位置沿直线插值，腕部朝向和手指关节角同步过渡到首帧解。省略 `--start` 和 `--end` 会求解整段录制。时间参数从录制起点计时，单位是秒。

生成并保存 NPZ，然后从该文件导出视频：

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python \
  scripts/replay_rm65_gaia_demo.py \
  --ako-thumb-anchor --start 11.85 --end 12.70 \
  --trajectory workflow/output/ako_fingertips_11.85-12.70.npz

MUJOCO_GL=egl /home/dx/文档/Hand_Motion/.venvs/mimic/bin/python \
  scripts/replay_rm65_gaia_demo.py \
  --ako-thumb-anchor --trajectory workflow/output/ako_fingertips_11.85-12.70.npz \
  --video workflow/output/ako_fingertips_11.85-12.70.mp4
```

导出视频需要 FFmpeg。已有同名输出时请换文件名。播放已保存的 NPZ 时可以用 `--view` 打开交互窗口。若读取 NPZ 时再指定起止时间，会在已有轨迹上截取录制段，跳过初始化、接近和停顿。

## 输入数据

| 参数 | 默认输入 | 用途 |
| --- | --- | --- |
| `--model` | `workflow/output/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf` | RM65、固定末端工装和 GaiaHand 的装配模型。见 [URDF 装配说明](rm65_gaia_urdf_assembly.md)。 |
| `--wrist` | `workflow/output/relative_wrist_20261127_222637_317453262/relative_wrist.npz` | 人手腕相对 `Rigid1` 的平移（mm）和旋转。 |
| `--hand-dir` | `workflow/output/20261127_222637_317453262_gaia_right_ako_100hz/` | `trajectory.npz` 提供原始腕部坐标系下的 21 个关键点（m）、有效标志和 AKO 手指关节角。 `manifest.json` 提供关节名、手型缩放系数和指尖相对末节连杆的偏移。 |
| `--mocap` | `~/文档/Hand_Motion/Hand_data/output/mocap/20261127_222637_317453262/mocap_raw.jsonl` | 原始动捕中的 `Rigid1`（刚体 ID 0）和三个标记点（20000、20001、20002）。 |

脚本根据 AKO 文件的 `source_indices` 取原始帧，并核对时间戳和帧号。换录制时应同时指定与该录制匹配的腕部、AKO 和原始动捕输入。目录名的 `100hz` 指上游采样设置，回放按文件里的实际时间戳播放。

## 坐标变换

以 `B` 表示 MuJoCo 中的机器人基座，`M` 表示动捕坐标系，`O` 表示 `Rigid1`，`H` 表示录制的人手腕。记号 `T_A_B` 将点从 `B` 变换到 `A`。腕部轨迹和指尖的位置按以下顺序恢复：

```text
T_B_O(t) = T_B_M · T_M_O(t)
T_B_H(t) = T_B_O(t) · T_O_H(t)
p_B_i(t) = R_B_H(t) · p_H_i(t) + t_B_H(t)
```

- `T_B_M` 把动捕的 Y-up 转为仿真的 Z-up。零偏航时，`(X, Y, Z)` 映射为 `(X, -Z, Y)`。生成轨迹时可用 `--base-yaw-deg` 绕基座 +Z 调整场景方向。
- 动捕高度保留。水平方向把整段录制的首个人手腕放到离机械臂初始手腕沿 +X 约 40 mm 的预览位置。同一个变换也应用于 `Rigid1` 和三个标记。这个水平偏移用于仿真摆放，实机需要单独标定动捕坐标系到机械臂基座的外参。
- 脚本根据人手腕、四个掌指关节和 GaiaHand 的对应连杆估计固定的掌部方向校正，把人手腕朝向转换为 GaiaHand 的 `right_base_link` 朝向参考。原始关键点的位置仍按上面的变换恢复。

## 臂手联合求解

脚本为每个有效帧联合求解 RM65 的 6 个关节和 GaiaHand 的 16 个独立关节。MuJoCo 正运动学给出腕部、末节连杆和五个指尖的位置。四根非拇指的第 4 关节随各自的第 3 关节运动，求解时同时满足驱动和从动关节的限位。

| 目标 | 当前实现 |
| --- | --- |
| 拇指尖全局位置 | 跟踪未缩放的录制拇指尖，向量权重为 10。腕部平移由求解器调整。 |
| 拇指到其余四指的相对位置 | 逐帧保留真实距离和方向。向量权重为 20，再乘以随指间距连续变化的权重，距离越近权重越大。 |
| 整体手型和末节方向 | 用 `manifest.json` 里的比例缩放腕部相对关键点。腕到指尖向量与捏合项按距离分配权重，末节到指尖向量权重为 2。 |
| 腕部朝向 | 跟踪经掌部方向校正的录制朝向，旋转角使用权重为 0.1 的平方项。 |
| 关节正则 | 约束非拇指外展角偏离中性位的幅度，并惩罚相邻有效帧的关节变化。AKO 手指角为逐帧初值。 |

向量项先乘权重，再用 Smooth L1（`beta=0.02`）计算误差。求解沿用 [`vector_wrist_joint` 的目标结构](https://mingrui-yu.github.io/retargeting/)，并针对这段接触录制保留拇指到其余四指的原始尺度向量。缺失帧沿用上一有效帧的臂手解，开头缺失时采用区间内首个有效解。缺失帧不计入指尖误差。

## 结果与检查

在录制的 **11.85–12.70 秒**接触区间，74 个有效回放帧的指尖位置误差如下。误差为 MuJoCo 正运动学指尖与原始动捕指尖目标之间的欧氏距离。

| 误差（mm） | 拇指 | 食指 | 中指 | 无名指 | 小指 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中位数 | 0.00 | 1.03 | 0.39 | 0.66 | 0.57 |
| 最大值 | 0.08 | 1.11 | 0.85 | 0.87 | 1.92 |

上一版缩放拇指到其他四指的间距后，这四根手指的误差中位数约为 62–71 mm。查看新版时可同时对照五指误差和运动幅度。[MuJoCo 回放视频](../workflow/output/arm_hand_20261127_222637_317453262_ako_fingertips_11.85-12.70.mp4)

- **绿色**为录制的五指指尖目标，**粉色**为 GaiaHand 指尖，**青色**为原始手部参考点。橙色三角形连接 `Rigid1` 的三个动捕标记，RGB 轴显示 `Rigid1` 朝向。
- NPZ 的 `qpos`、`time_s`、`stage` 保存回放关节、时间和阶段，`hand_valid` 指示有效帧。`tip_target_pos` 和 `tip_pos` 的单位为米，`tip_error_mm` 的单位为毫米。五指列顺序为拇指、食指、中指、无名指、小指。
- `Rigid1` 和原始指尖轨迹能反映录制过程中手与物体参考系的相对运动。当前模型未包含可变形物体的表面、材料或接触力，因此以上误差只用于验证几何对齐。指尖偏移来自模型，指腹实际接触位置还需标定。
