# 触觉引导的臂手一体化重定向算法总结

本文档总结当前面向抓握与机器人按摩任务的 **22-DoF 臂手一体化触觉引导重定向算法**，重点说明在复杂非平面表面仅能获得近似法向时，如何定义**指腹与物体表面平行**，以及如何协调**示教手指末端朝向**与**机械手手指末端朝向**的约束关系。

---

## 1. 算法整体架构

整体流程实现在 [rm65_gaia_skeleton_solver.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/scripts/rm65_gaia_skeleton_solver.py)、[tactile_surface.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/modules/offline_grasp/tactile_surface.py) 与 [planning.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/modules/offline_grasp/planning.py) 中，分为四个阶段：

1. **触觉激活提取（`extract_tactile_activation`）**：对每指 3×3 触觉阵列做逐通道基线扣除（只保留正向压力增量）、Top-k 聚合、迟滞门控以及时间平滑（`smooth_s = 0.12`，接触切入过渡 `blend_ramp = 0.60`），输出每指连续接触权重 $w_f(t) \in [0, 1]$。
2. **表面查询（`SurfaceQuery`）**：给定当前指腹位置，查询最近表面点 $\mathbf{p}_{\text{surf}, f}$ 与近似外法向 $\mathbf{n}_{\text{out}, f}$。
3. **连续非线性臂手 IK 优化（`solve_skeleton_replay`）**：对 22-DoF（机械臂 + 灵巧手）进行逐帧连续优化，联合最小化自由空间运动学目标、触觉引导的贴面位置/法向对齐残差、15 节指骨与手腕朝向残差以及时间连续性先验，随后做 `knot_interval_s = 0.05` 与 `sequential_smoothing_s = 0.15`（0.15 s 三次 B 样条平滑）。
4. **关节 PD 力偏置（`pd_force_joint_offset`）**：在物理仿真/控制指令层，根据目标法向力与手指关节 PD 刚度（灵巧手 `kp = 3`）将法向按压力映射为关节角偏置，在贴面的基础上产生真实法向按压。

---

## 2. 复杂表面“指腹与物体表面平行”的定义

### 2.1 复杂表面近似法向的获取

在复杂非平面表面（例如人体手臂、背部等按摩对象）上，通常没有精确 CAD 解析面，只能拿到近似法向：

- **论文方法（SVR 隐式距离场梯度）**：在参考论文 *Arm-hand motion-force coordination for physical interactions with non-flat surfaces using dynamical systems: Toward compliant robotic massage*（Khoramshahi 等）中，作者从表面采样点集 $\mathcal{D}_s$ 出发，在均匀采样点 $\mathcal{D}=\{(\mathbf{x}, d)\mid d=\min_{\mathbf{x}_s\in\mathcal{D}_s}\|\mathbf{x}-\mathbf{x}_s\|_2\}$ 上使用支持向量回归（SVR）学习连续的到表面距离函数 $d(\mathbf{x})$，并直接取其梯度 $\nabla d(\mathbf{x})$ 作为光滑、可微的**近似表面法向**，从而在切平面内生成运动、沿法向方向施加阻抗控制力。
- **工程接口（`SurfaceQuery`）**：在 [tactile_surface.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/modules/offline_grasp/tactile_surface.py) 中，几何查询被抽象为 `SurfaceQuery` 接口。无论是规则几何体（如当前的 `BoxSurfaceQuery`），还是未来基于 RGB-D 点云局部 PCA 平面拟合、SVR 距离场或 SDF 的实现，只需返回指腹附近的表面点 $\mathbf{p}_{\text{surf}, f}$ 与近似外法向 $\mathbf{n}_{\text{out}, f}$ 即可直接接入重定向求解器。

### 2.2 2-DoF 指腹法向对齐残差（`pad_align`）

为了在近似法向存在误差时仍能稳定贴合表面，算法**不强制锁死末端的全部 3 个旋转自由度**，而是只约束指腹法向与表面外法向反向：

- **机械手指腹定义（`palmar_pad_points`）**：每根手指末节 `right_{f}_link_4` 具有固定的局部指腹中心（拇指 `[34.96, 7.03, 0.0] mm`，食指至小指 `[16.14, 7.30, 0.0] mm`），其指腹外法向固定沿末节连杆局部 `+Y` 轴：
  $$\mathbf{y}_f(q) = R_{\text{link4}, f}(q)\,[0, 1, 0]^T$$
- **平行约束残差**：在 `solve_skeleton_replay` 中，提取末节旋转矩阵的第二列 `pad_y = k['bones'][2::3, :, 1]`，构造残差：
  $$\mathbf{e}_{\text{align}, f}(q) = \frac{\sqrt{w_f}}{\sigma_{\text{align}}}\,\left(\mathbf{y}_f(q) + \mathbf{n}_{\text{out}, f}\right)$$
  其中 `pad_align_sigma_rad` 默认为 `0.12` rad（约 $6.9^\circ$）。
- **设计优势**：
  1. 当 $\mathbf{y}_f(q) \approx -\mathbf{n}_{\text{out}, f}$ 时，指腹与表面局部切平面平行并朝向表面按压。
  2. 保留绕法向 $\mathbf{n}_{\text{out}, f}$ 的 1-DoF 自转自由度，避免在曲面上因过约束导致 IK 无解或奇异。
  3. 采用可调软权重 $\sigma_{\text{align}}$，能够容忍点云/SVR 估算出的近似法向误差（例如数度到十余度的局部噪声）。

### 2.3 法向/切向位置权重分离

在位置贴合上，算法同样区分了垂直表面（法向）与平行表面（切向）的优先级：

$$\mathbf{r}_{\text{surf}, f}(q) = \sqrt{w_f}\left(\frac{\mathbf{n}_{\text{out}, f}\mathbf{n}_{\text{out}, f}^T}{\sigma_n} + \frac{I - \mathbf{n}_{\text{out}, f}\mathbf{n}_{\text{out}, f}^T}{\sigma_t}\right)\left(\mathbf{p}_{\text{pad}, f}(q) - \mathbf{p}_{\text{surf}, f}\right)$$

其中默认法向标准差 `surface_sigma_m = 0.002` m（2 mm），切向标准差 `surface_tangent_sigma_m = 0.005` m（5 mm），确保指腹优先紧贴表面法向深度，同时允许切向存在一定柔性。

---

## 3. 示教手指末端朝向与机械手手指末端朝向的约束关系

### 3.1 示教与机械手之间的指骨朝向映射（`calibrate_bone_offsets` + `bone_error`）

在 [rm65_gaia_skeleton.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/scripts/rm65_gaia_skeleton.py) 中，人手共提取 15 节指骨朝向（`BONE_IDS = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19, 20]`，对应 `Thumb1..3`、`Index1..3`、`Middle1..3`、`Ring1..3`、`Pinky1..3`，映射到机械手各指的 `link_2/3/4`）。

由于人手骨骼坐标系与 GaiaHand 连杆坐标系的零位定义不同，算法并不直接令两者局部旋转矩阵相等，而是在第 0 帧通过 `calibrate_bone_offsets(source, alignment, robot)` 标定一个常值安装偏置矩阵：

$$C = S_0^T H B_0$$

后续第 $t$ 帧人手相对第 0 帧的旋转变化被映射到机械手目标旋转 $R_{\text{target}}(t) = H^T S(t) C$，并以软残差约束 15 节指骨（含末端 `link_4`）：

$$\mathbf{e}_{\text{bone}}(q) = \frac{\text{rotation\_errors}(R_{\text{bones}}(q), R_{\text{target}}(t))}{\sqrt{15}\,\sigma_{\text{bone}}}$$

其中 `bone_sigma_rad` 默认为 `0.35` rad，因此单个指节的有效标准差尺度为 $\sqrt{15} \times 0.35 \approx 1.356$ rad。该项在自由空间和接触阶段均保持激活。

### 3.2 接触阶段与自由空间的权重协调

在重定向优化器中，两种朝向约束按接触状态自动协调：

| 阶段 | 指腹位置/自由空间项 | 末端朝向主导项 | 示教朝向作用 |
| :--- | :--- | :--- | :--- |
| **自由空间（$w_f = 0$）** | 跟踪拇指位置、捏合矢量与手形（`thumb_keep`, `pinch_keep`, `shape_keep`） | `bone_error`（$\sim 1.356$ rad）+ `wrist_error`（`0.5` rad） | 主导手指整体姿态与末端朝向变化 |
| **触觉接触（$w_f > 0$）** | 自由空间位置项按 $1 - w_f$ 平滑退出，切换为法向/切向表面贴合 | `pad_align`（`0.12` rad，单指权重约比 `bone_error` 强 **11 倍**） | `pad_align` 主导指腹贴面俯仰/滚转；`bone_error` 柔和引导绕法向的 1-DoF 自转与非接触手指姿态 |

> [!NOTE]
> 由于接触阶段 `pad_align` 会主动调整末端姿态甚至带动手腕微调以保证指腹平行表面，在 `validate_raw_fit`（[planning.py](file:///home/dx/%E6%96%87%E6%A1%A3/RMRobotProject/modules/offline_grasp/planning.py)）中需注意腕部误差阈值（如 `wrist_peak_deg` 的 `30°` 检查）以及 `nail_offsets_mm` 标定偏移的配合。

---

## 4. 关键可调参数速查

| 参数 / 命令行选项 | 默认值 | 含义与调节效果 |
| :--- | :--- | :--- |
| `--tactile-mode` | `surface-press` | `none` 仅纯运动学重定向；`surface-press` 启用触觉引导贴面与力偏置 |
| `--pad-align-sigma-rad` | `0.12` | 指腹 `+Y` 与表面 `-n_out` 对齐标准差（越小越严格要求指腹平行表面） |
| `--surface-normal-sigma-mm` | `2.0` | 指腹贴合表面法向位置标准差（越小法向贴合越紧） |
| `--surface-tangent-sigma-mm` | `5.0` | 指腹切向位置标准差（适度放宽以允许指腹在切平面调整） |
| `--target-force-n` | — | 接触阶段通过 PD 刚度（`kp = 3`）换算的目标单指法向按压力（N） |
| `bone_sigma_rad` | `0.35` | `SolverSettings` 中 15 节指骨跟踪示教朝向的标准差 |
| `wrist_sigma_rad` | `0.5` | `SolverSettings` 中手腕跟踪示教朝向的标准差 |

---

## 5. 物理力执行：PD 力偏置

在运动学贴面求解 `q_surf` 之后，`pd_force_joint_offset` 将目标法向按压力 $F_f = \text{target\_force\_n} \cdot w_f$ 通过指腹雅可比矩阵 $J_{\text{pad}, f}$ 投影到关节力矩，并按灵巧手关节 PD 刚度 $K_p$ 转换为关节角偏移：

$$\tau = -\sum_f F_f\, J_{\text{pad}, f}^T\,\mathbf{n}_{\text{out}, f}, \quad \Delta q = \frac{\text{clip}(\tau, -0.85\,u_{\text{lim}}, 0.85\,u_{\text{lim}})}{K_p}, \quad q_{\text{cmd}} = \text{clip}(q_{\text{surf}} + \Delta q, q_{\min}, q_{\max})$$

从而在不改变整体贴面平行姿态的前提下，沿近似法向 $\mathbf{n}_{\text{out}, f}$ 施加可控的按压力。
