# RM65-B × GaiaHand20 工作流

本目录按任务拆分 RM65-B 与 GaiaHand20 的仿真、回放、抓取和按摩入口。
`calibration/` 中的动捕基座标定结果供实机回放和仿真读取。

## MuJoCo 遥操作仿真

动捕与蓝牙触觉驱动的 **MuJoCo 遥操作仿真** 使用
[rm65_gaia_sim_teleop.ipynb](sim_teleop/rm65_gaia_sim_teleop.ipynb)，操作说明见
[实时仿真文档](../../docs/gaia_sim_teleop.md)。该入口导入 STL 方块、显示五指虚拟接触力和
45 路手套 ADC，不连接实体机器人。

## 从现有模型生成 RM65-B 与 GaiaHand20 总装

模型来源、孔位拟合、实物核对与本机装配决定见
[RM65-B 与 GaiaHand20 的 URDF 装配](../../docs/rm65_gaia_urdf_assembly.md)。

装配资源集中在 [gaia_tool_urdf](../output/assets/gaia_tool_urdf/)。先在 MuJoCo 打开
`rm65b_gaia20_full_exploded.urdf`，检查臂身、工装和机械手的连接顺序以及各关节运动。
爆炸版的间距是展示值，实物贴合及碰撞检查使用下面生成的装配版。

四组固定连接依次是 `flange_to_plate1`（`Link6` 到相机支架）、
`plate1_to_sensor`（相机支架到 KWR57B）、`sensor_to_plate2`（KWR57B 到转接板）、
`plate2_to_hand`（转接板到 `right_base_link`）。每组可以任选一种方式确定：

- 已知父子坐标系的相对位姿时，从 `mounts.template.json` 另存一份 `mounts.json`，
  填子坐标系在父坐标系中的 `xyz`（m）和 `rpy`（rad）。
- 只有安装孔坐标时，从 `holes.template.json` 另存 `holes.json`。每对孔使用各自
  link 坐标系下、孔轴与贴合面的交点（mm）。每组至少三对不共线的孔，按实际螺栓配对；
  对称孔圈用实物上的支架方向、出线方向或定位标记确认起始孔。
  KWR57B 简化圆柱没有孔，孔位来自厂家安装图或实测，两侧用同一个外壳中心坐标系。

在项目根目录、`Robot_env` 环境运行。已有 `mounts.json` 时直接执行第二条命令。

```bash
b=workflow/output/assets/gaia_tool_urdf
python scripts/fit_gaia_mounts_from_holes.py "$b/holes.json" --output "$b/mounts.json"
python scripts/assemble_gaia_tool.py \
  --arm "$b/rm_65.urdf" --flange-link Link6 \
  --plates "$b" --hand "$b/gaiahand20_right.urdf" \
  --poses "$b/mounts.json" --output "$b/rm65b_gaia20_full.urdf"
```

在 MuJoCo 中对照实物核对四处贴合面、传感器出线和手掌朝向。验证手腕轨迹时，
还要核对仿真中的手腕 TCP 与实机的对应关系。碰撞检查应使用与实物一致的工装外形。

## 其他任务入口

- 硬件回放：[rm65_gaia_hardware_replay.ipynb](hardware_replay/rm65_gaia_hardware_replay.ipynb)
- 离线抓取：[rm65_gaia_offline_grasp.ipynb](offline_grasp/rm65_gaia_offline_grasp.ipynb)
- 按摩仿真：[rm65_gaia_massage_sim.ipynb](massage/rm65_gaia_massage_sim.ipynb)
- 柔顺按摩回放：[rm65_gaia_massage_compliant.ipynb](massage/rm65_gaia_massage_compliant.ipynb)
