# RM65-B 与 GaiaHand20 的 URDF 装配

用官方机械臂 URDF、GaiaHand20 URDF 和两块连接板的 STL，在 Python 中生成一份 MuJoCo 可加载的整臂模型。装配关系由四个固定关节描述，可以用实测安装位姿直接填写，也可以用两侧的对应孔圆心计算。整个流程可以在代码中完成。

## 1. 准备模型与坐标系

```text
RM65-B 的 base_link
  └─ 六个活动关节 → Link6（法兰）
       └─ fixed → plate_1_2（相机支架）
            └─ fixed → kwr57b_body（六维力传感器外壳）
                 └─ fixed → plate_2_2（转接板）
                      └─ fixed → right_base_link（GaiaHand20 手腕）
                           └─ 手指关节
```

URDF 的 `link` 定义部件与局部坐标系，`visual` 和 `collision` 分别引用显示和碰撞几何，`joint` 决定父子坐标系怎么连。四处螺栓连接使用 `fixed`，机械臂和手指继续沿用原模型的活动关节。

| 部件 | 现有资源 | 装配基准 |
| --- | --- | --- |
| RM65-B | `rm_65.urdf` 和七个臂身网格 | `Link6` |
| 相机支架 | `plate_1_2.urdf` 和同名 STL | `plate_1_2`，候选法兰侧 `Y=-10 mm`，传感器侧 `Y=0` |
| KWR57B | 脚本生成直径 57 mm、厚 30 mm 的圆柱 | `kwr57b_body` 原点在外壳中心，Z 沿圆柱轴 |
| 转接板 | `plate_2_2.urdf` 和同名 STL | `plate_2_2`，候选传感器侧 `Y=-13 mm`，手侧 `Y=0` |
| GaiaHand20 右手 | `gaiahand20_right.urdf` 和配套网格 | `right_base_link` |

工作区内的资源集中在 [gaia_tool_urdf](../workflow/output/assets/gaia_tool_urdf/)。这是本地输出目录，迁移时连同 `meshes/` 一起复制。两块板的 STL 坐标按毫米保存，URDF 中通过 `scale="0.001 0.001 0.001"` 换算为米。当前 RM65 和 GaiaHand 网格随原 URDF 按米解释。机械臂模型取自[睿尔曼 ROS 2 模型包](https://github.com/RealManRobot/ros2_rm_robot/blob/humble/rm_description/urdf/rm_65.urdf)，传感器外壳尺寸见[坤维 KWR57 系列规格](https://www.kunweitech.com/products/608.html)。

## 2. 确定四个固定关节的位姿

每个关节配置都表达**子坐标系在父坐标系中的位姿**。`xyz` 是子原点在父系中的坐标，单位米。`rpy` 是滚转、俯仰、偏航，单位弧度。已有实测或 CAD 位姿时，复制 `mounts.template.json` 为 `mounts.json` 后直接填写。

| JSON 键 | 父坐标系 | 子坐标系 |
| --- | --- | --- |
| `flange_to_plate1` | `Link6` | `plate_1_2` |
| `plate1_to_sensor` | `plate_1_2` | `kwr57b_body` |
| `sensor_to_plate2` | `kwr57b_body` | `plate_2_2` |
| `plate2_to_hand` | `plate_2_2` | `right_base_link` |

如果只有安装孔，就在两侧各自的局部坐标系中取**孔轴与贴合面的交点**。这套流程从 STL 的平面三角形提取孔口轮廓，用圆拟合求圆心，并用[投影与坐标轴图](../workflow/output/assets/gaia_tool_urdf/hole_centers_candidates.png)核对贴合面。可从[候选坐标表](../workflow/output/assets/gaia_tool_urdf/hole_centers_candidates.json)复制已提取的孔中心，也可以用尺寸图或实测补齐。

把 `holes.template.json` 复制成 `holes.json`。每组的 `parent_mm` 和 `child_mm` 都填形如 `[[x1, y1, z1], [x2, y2, z2], ...]` 的列表，单位是毫米。两个列表中同一序号的点对应同一颗螺栓，每组至少三对不共线的孔。脚本拟合从子系到父系的刚体变换 `p_parent = R @ p_child + t`，打印 RMS 和最大单孔残差，默认拒绝最大残差超过 0.5 mm 的结果。

**孔距对齐后还要检查贴合面的法向和零件朝向。** 六孔均布可能有多组低残差配对，两个零件从不同侧观察时孔序也可能反过来。可以用支架伸出方向、出线方向和手心朝向消除歧义。

## 3. 本机当前的装配决定

- **法兰到支架**。在当前 STL 的面和孔号下，`1→2、6→1、5→6` 的最大残差约 0.036 mm，但支架会朝法兰内侧伸。当前预览采用 `1→2、6→3、5→4`，最大残差约 0.028 mm，支架朝法兰外侧伸。这些编号只适用于当前投影图。
- **支架、传感器与转接板**。蓝色圆柱与两块板同轴，两个端面各距外壳中心 15 mm。支架和转接板的传感器侧孔圈按 `1→1` 到 `6→6` 对齐。圆柱的绕轴角在几何预览中可任意选择。实机力测量的轴向要根据传感器标记或标定确定。
- **转接板到机械手**。实物照片确认 GaiaHand 底座四个外侧孔接转接板 1–4 号孔，间距为 60 × 20 mm。现有手掌 STL 的 `Z=0` 面是另一种孔型。预览采用 A 方案，假定四孔矩形居中、长边沿手的 Y 轴、手腕安装面在 `Z=0`，额外厚度偏移取零。手心朝支架传感器侧 2 号孔所在一侧，手背朝 5 号孔所在一侧。按当前假设，手心方向与指向 2 号孔的径向约差 30°。最终位姿需用实物底座模型或实测偏移核对。

因此可先用 [mounts.assy_preview.json](../workflow/output/assets/gaia_tool_urdf/mounts.assy_preview.json) 复现当前贴合预览。正式 `mounts.json` 应使用核对后的值。

## 4. 生成与检查

在仓库根目录执行。孔位拟合脚本需要 NumPy 和 SciPy，建议使用 `Robot_env`。

```bash
b=workflow/output/assets/gaia_tool_urdf

# 已经有 mounts.json 时跳过此命令。
python scripts/fit_gaia_mounts_from_holes.py "$b/holes.json" --output "$b/mounts.json"

python scripts/assemble_gaia_tool.py \
  --arm "$b/rm_65.urdf" --flange-link Link6 \
  --plates "$b" --hand "$b/gaiahand20_right.urdf" \
  --poses "$b/mounts.json" --output "$b/rm65b_gaia20_full.urdf"
```

如需复现现有预览，将 `--poses` 改为 `"$b/mounts.assy_preview.json"`，并使用新的输出文件名。也可以改用 `--exploded` 代替 `--poses`，以分离显示检查连接树。脚本拒绝覆盖已有输出文件。

当前[贴合预览 URDF](../workflow/output/assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf)已在 MuJoCo 加载，包含 6 个机械臂关节和 20 个 GaiaHand 关节，并核对过两处传感器端面贴合。打开后，先从侧面检查间隙和穿插，再从法兰正面核对支架伸出、手掌和出线方向。转动第六轴时整套工装应一起转动。手指的联动关系仍应按源模型和控制映射核对。

```bash
/home/dx/文档/Hand_Motion/.venvs/mimic/bin/python -m mujoco.viewer \
  --mjcf=workflow/output/assets/gaia_tool_urdf/rm65b_gaia20_fitted_preview.urdf
```

现有简化外壳和估计底座适合做外观与运动学预览。碰撞验证需要与实物一致的几何，动力学验证还需要可信的质量和惯量。用于动捕重定向时，沿装配链得到法兰到手腕的固定变换，另行核对手腕 TCP 和 Rigid2 的变换，并以安装后的手腕为逆解目标。
