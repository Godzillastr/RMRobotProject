# 工作流总索引

本目录按领域保存标定、扫描、控制、RM65-B × GaiaHand20 工作流及运行输出。
详细说明已拆分为各领域 README，路径约定见下方“目录约定”。

## 总索引

| 工作流 | 入口 | 详细文档 | 配置 | 输出 |
| --- | --- | --- | --- | --- |
| 基座朝向标定 | [base_heading_calibration.ipynb](calibration/base_heading_calibration.ipynb) | [calibration/README.md](calibration/README.md) · [mocap_base_mount.md](../docs/mocap_base_mount.md) | - | `output/calibration/base_heading/` |
| 四球基座与法兰标定 | [four_ball_base_calibration.ipynb](calibration/four_ball_base_calibration.ipynb) | [calibration/README.md](calibration/README.md) · [rm65_gaia_mocap_retargeting.md](../docs/rm65_gaia_mocap_retargeting.md) | `configs/human_robot_interaction.json` | `output/calibration/four_ball_base/` |
| Eye-to-Hand 手眼标定 | [eye_to_hand_calibration.ipynb](calibration/eye_to_hand_calibration.ipynb) | [calibration/README.md](calibration/README.md) | - | `output/calibration/eye_to_hand/` |
| 末端工具重力与质心辨识 | [tool_gravity_identification.ipynb](calibration/tool_gravity_identification.ipynb) | [calibration/README.md](calibration/README.md) | `configs/human_robot_interaction.json` | `output/calibration/tool_gravity/` |
| RGBD TSDF 表面扫描 | [rgbd_tsdf_surface_scan.ipynb](scan/rgbd_tsdf_surface_scan.ipynb) | [shoulder_rgbd_comparison.md](../docs/shoulder_rgbd_comparison.md) | - | `output/scan/rgbd_tsdf/` |
| 固定参数导纳拖动 | [human_robot_interaction.py](control/admittance/human_robot_interaction.py) | [control/admittance/README.md](control/admittance/README.md) · [admittance_design.md](../docs/admittance_design.md) | `configs/human_robot_interaction.json` | `output/control/admittance/` |
| RM65-Gaia 遥操作仿真 | [rm65_gaia_sim_teleop.ipynb](rm65_gaia/sim_teleop/rm65_gaia_sim_teleop.ipynb) | [rm65_gaia/README.md](rm65_gaia/README.md) · [gaia_sim_teleop.md](../docs/gaia_sim_teleop.md) | `configs/gaia_sim_pads.json` | `output/rm65_gaia/sim_teleop/` |
| RM65-Gaia 硬件回放 | [rm65_gaia_hardware_replay.ipynb](rm65_gaia/hardware_replay/rm65_gaia_hardware_replay.ipynb) | [rm65_gaia_mocap_retargeting.md](../docs/rm65_gaia_mocap_retargeting.md) | - | `output/rm65_gaia/hardware_replay/{runs,sim,logs}/` |
| RM65-Gaia 离线抓取 | [rm65_gaia_offline_grasp.ipynb](rm65_gaia/offline_grasp/rm65_gaia_offline_grasp.ipynb) | [rm65_gaia_offline_grasp.md](../docs/rm65_gaia_offline_grasp.md) | - | `output/rm65_gaia/offline_grasp/{runs,inputs}/` |
| 按摩仿真 | [rm65_gaia_massage_sim.ipynb](rm65_gaia/massage/rm65_gaia_massage_sim.ipynb) | [massage_simulation.md](../docs/massage_simulation.md) | - | `output/rm65_gaia/massage/` |
| 柔顺按摩回放 | [rm65_gaia_massage_compliant.ipynb](rm65_gaia/massage/rm65_gaia_massage_compliant.ipynb) | [dual_contact_kneading.md](../docs/dual_contact_kneading.md) · [massage_simulation.md](../docs/massage_simulation.md) | `configs/massage_compliant_init_pose.json` | `output/rm65_gaia/massage/20261214/` |
| URDF 总装 | `scripts/assemble_gaia_tool.py` | [rm65_gaia/README.md](rm65_gaia/README.md) · [rm65_gaia_urdf_assembly.md](../docs/rm65_gaia_urdf_assembly.md) | - | `output/assets/gaia_tool_urdf/` |
| 硬件回放 Notebook 辅助 | [replay_notebook.py](tools/replay_notebook.py) | - | - | `output/rm65_gaia/hardware_replay/logs/` |
| 触觉/动捕/相机数据采集 | [video_tactile.py](capture/video_tactile.py) · [combined.py](capture/combined.py) · [glove.py](capture/glove.py) · [mocap.py](capture/mocap.py) | [capture/README.md](capture/README.md) | - | `output/capture/{video_tactile,combined,glove,mocap}/` |

固定参数导纳的详细运行说明已移至 [control/admittance/README.md](control/admittance/README.md)；
标定工作流说明见 [calibration/README.md](calibration/README.md)；
RM65-B 与 GaiaHand20 的入口及 URDF 总装说明见 [rm65_gaia/README.md](rm65_gaia/README.md)；
数据采集入口和输出格式见 [capture/README.md](capture/README.md)。

## 目录约定

```text
workflow/
├── README.md                 # 本总索引
├── calibration/              # 标定 Notebook
├── scan/                     # RGBD / TSDF 扫描
├── control/admittance/       # 固定参数导纳脚本、配置模块与说明
├── rm65_gaia/                # RM65 × GaiaHand 仿真、回放、抓取、按摩
├── capture/                  # 触觉、动捕、相机与关节角数据采集入口
├── tools/                    # Notebook 运行辅助
├── configs/                  # 工作流 JSON 配置
├── data/                     # 原始录制会话
└── output/
    ├── calibration/          # 标定结果
    ├── scan/                 # 扫描结果
    ├── control/admittance/   # 导纳 NPZ 记录
    ├── rm65_gaia/            # RM65 × GaiaHand 输出
    ├── capture/              # 触觉/动捕/相机采集会话
    ├── assets/               # 可复用模型、网格与面板资源
    ├── deliverables/         # 对外交付包
    ├── build/                # 打包产物快照
    └── archive/              # 历史实验与一次性输出
```

`output/` 中具体运行目录沿用生成时的 `<时间戳>` 或 `<run_id>` 名称。
