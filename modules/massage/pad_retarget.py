"""纯几何的「点云法向 + 示教触觉相位」指腹重定向精修（与实机指套闭环解耦）。

在 1.1 一次重定向 + 第 3 节双肩定位的基础上：
1. 肩上面法向 n_top 取自第 3 节局部点云 PCA；
2. 肩背面法向 n_back 优先用肩背局部点云 PCA，经过点数/平面度/夹角 3 道质检，不通过则自动回退到
   「垂直双肩轴线水平方向上倾 15°」；
3. 结合 12 月 14 日示教五指触觉相位激活 a_f(phi) in [0, 1]，联合优化 22 轴（RM65 6 轴 + GaiaHand 16 轴），
   对齐五指末节掌侧 +Y 到曲面法向，并按 -pad_press_mm * a_f(phi) 产生轻微对捏压入起伏。
"""

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from modules.algorithm.geometry import check_SE3

# GaiaHand 末节掌侧椭球半径 (m)，局部 +Y 指向指腹外侧
RADII = np.array([[0.008, 0.004, 0.006]] + [[0.006, 0.004, 0.005]] * 4, dtype=float)


def _load_demo_activation(primitive_path, n_phases):
    """读取 12 月 14 日示教五指触觉相位激活 (n_phases, 5) in [0, 1]；不可用时退回全 1。"""
    from . import dual_contact as dc

    primitive_path = Path(primitive_path)
    if primitive_path.is_file():
        try:
            with np.load(primitive_path, allow_pickle=True) as prim:
                if "activation" in prim.files:
                    act = np.asarray(prim["activation"], float)
                else:
                    act = dc.demo_activation(prim)
            if len(act) == n_phases:
                return np.clip(act, 0.0, 1.0), True
            idx = np.linspace(0, len(act) - 1, n_phases).round().astype(int)
            return np.clip(act[idx], 0.0, 1.0), True
        except Exception as exc:
            print(f"提示：未加载示教触觉相位（{exc}），改用均匀权重 1.0。", flush=True)
    return np.ones((n_phases, 5), dtype=float), False


def estimate_dual_normals(
    cloud_base,
    shoulders_base_m,
    surface_frame,
    thumb_hint_base,
    *,
    radius_m=0.045,
    min_points=30,
    max_flatness=0.15,
    max_back_tilt_deg=25.0,
    back_fallback_up_deg=15.0,
):
    """返回肩上面与肩背面的 (points[2,3], normals[2,3], info)。"""
    n_top = np.asarray(surface_frame["normal_base"], float)
    n_top = n_top / float(np.linalg.norm(n_top))
    p_top = np.asarray(surface_frame["surface_point_base"], float).reshape(3)

    # 几何兜底：严格垂直双肩轴线的水平向后方向，略微上倾 back_fallback_up_deg
    sh = np.asarray(shoulders_base_m, float)
    x_sh = sh[1] - sh[0]
    back_horiz = np.cross(x_sh, np.array([0.0, 0.0, 1.0]))
    bh_norm = float(np.linalg.norm(back_horiz))
    if bh_norm < 1e-6:
        R_task = np.asarray(surface_frame["R_base_task"], float)
        back_horiz = -R_task[:, 1]
        back_horiz[2] = 0.0
        bh_norm = max(1e-6, float(np.linalg.norm(back_horiz)))
    back_horiz = back_horiz / bh_norm
    up_rad = np.deg2rad(float(back_fallback_up_deg))
    n_back_ref = np.cos(up_rad) * back_horiz + np.sin(up_rad) * np.array([0.0, 0.0, 1.0])
    n_back_ref /= float(np.linalg.norm(n_back_ref))

    thumb_hint = np.asarray(thumb_hint_base, float).reshape(3)
    n_back = n_back_ref.copy()
    p_back = thumb_hint.copy()
    back_used_cloud = False
    back_reason = "no_cloud"
    back_n_pts = 0
    back_flatness = float("nan")
    back_tilt_deg = 0.0

    xyz = np.asarray(cloud_base, float) if cloud_base is not None else np.zeros((0, 3))
    if xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) >= min_points:
        xyz = xyz[np.isfinite(xyz).all(1)]
        dist = np.linalg.norm(xyz - thumb_hint, axis=1)
        if len(dist) >= min_points and float(dist.min()) <= 0.055:
            seed_pt = xyz[int(np.argmin(dist))]
            patch = xyz[np.linalg.norm(xyz - seed_pt, axis=1) <= float(radius_m)]
            p_back = seed_pt.copy()
            for step in range(2):
                if len(patch) < min_points:
                    break
                center = patch.mean(axis=0)
                w, v = np.linalg.eigh(np.cov(patch.T))
                cand = v[:, 0]
                if step == 0:
                    err = (patch - center) @ cand
                    patch = patch[np.abs(err - np.median(err)) < 0.008]
            back_n_pts = int(len(patch))
            if back_n_pts >= min_points:
                center = patch.mean(axis=0)
                w, v = np.linalg.eigh(np.cov(patch.T))
                cand = v[:, 0]
                if float(cand @ n_back_ref) < 0.0:
                    cand = -cand
                back_flatness = float(w[0] / max(1e-12, float(w.sum())))
                back_tilt_deg = float(np.degrees(np.arccos(np.clip(float(cand @ n_back_ref), -1.0, 1.0))))
                if back_flatness > float(max_flatness):
                    back_reason = f"flatness_high({back_flatness:.3f})"
                elif back_tilt_deg > float(max_back_tilt_deg):
                    back_reason = f"tilt_exceeded({back_tilt_deg:.1f}deg)"
                else:
                    n_back = cand / float(np.linalg.norm(cand))
                    p_back = thumb_hint - n_back * float((thumb_hint - center) @ n_back)
                    back_used_cloud = True
                    back_reason = "cloud_pca"
            else:
                back_reason = f"too_few_points({back_n_pts})"
        else:
            back_reason = f"too_far({float(dist.min()) * 1000:.1f}mm)" if len(dist) else "empty_cloud"

    info = dict(
        top_used_cloud=bool(surface_frame.get("used_cloud", False)),
        back_used_cloud=back_used_cloud,
        back_reason=back_reason,
        back_n_points=back_n_pts,
        back_flatness=back_flatness,
        back_tilt_deg=back_tilt_deg,
        n_top=n_top,
        n_back=n_back,
        n_back_ref=n_back_ref,
    )
    return np.vstack([p_top, p_back]), np.vstack([n_top, n_back]), info


def refine_pad_retarget(
    located_path,
    primitive_path,
    surface_frame,
    *,
    pad_press_mm: float = 2.5,
    out_path=None,
    smooth_sigma: float = 1.2,
    normal_sigma_rad: float = 0.24,
    thumb_angle_sigma_deg: float | None = 7.0,
    four_angle_sigma_deg: float | None = 18.0,
    tan_sigma_m: float = 0.005,
    norm_sigma_m: float = 0.0035,
    thumb_tan_sigma_m: float | None = 0.0025,
    thumb_norm_sigma_m: float | None = 0.002,
    four_tan_sigma_m: float | None = 0.018,
    four_norm_sigma_m: float | None = 0.004,
    arm_reg_abs: float = 0.20,
    thumb_reg_abs: float = 0.8,
    four_reg_abs: float = 3.5,
    arm_reg_dyn: float = 3.0,
    hand_reg_dyn: float = 8.0,
    keep_four_flexion: bool = True,
):
    """基于点云法向与示教触觉相位精修 22 轴指腹姿态（拇指最高优先，四指放宽切向、保抓取弯曲贴肩顶）。"""
    from .physics import Shoulder, scene

    located_path = Path(located_path)
    with np.load(located_path, allow_pickle=True) as src:
        payload = {k: src[k] for k in src.files}

    q_ref = np.asarray(payload["q_rad"], float)
    n_phases = len(q_ref)
    cloud = payload.get("cloud")
    shoulders = np.asarray(payload["shoulders_base_m"], float)

    _, kin, _ = scene(Shoulder.fit(np.array([8.0, 3.0])))
    ref_states = [kin.evaluate(r) for r in q_ref]
    ref_tips = np.stack([s["tips"] for s in ref_states])
    thumb_hint = ref_tips[:, 0].mean(axis=0)

    points, normals, norm_info = estimate_dual_normals(
        cloud, shoulders, surface_frame, thumb_hint
    )
    act, used_demo_act = _load_demo_activation(primitive_path, n_phases)

    faces = [1, 0, 0, 0, 0]  # 拇指 -> 背面(1)，四指 -> 肩上面(0)
    n = normals[faces]       # (5, 3)
    origins = points[faces]  # (5, 3)

    # 拇指与四指分开权重：拇指切向/法向最紧，四指放宽切向、主要保法向贴面与抓取弯曲
    t_tan = float(tan_sigma_m if thumb_tan_sigma_m is None else thumb_tan_sigma_m)
    t_nrm = float(norm_sigma_m if thumb_norm_sigma_m is None else thumb_norm_sigma_m)
    f_tan = float(tan_sigma_m if four_tan_sigma_m is None else four_tan_sigma_m)
    f_nrm = float(norm_sigma_m if four_norm_sigma_m is None else four_norm_sigma_m)
    tan_sig = np.array([t_tan] + [f_tan] * 4, dtype=float)[:, None, None]
    nrm_sig = np.array([t_nrm] + [f_nrm] * 4, dtype=float)[:, None, None]
    W = np.eye(3)[None] / tan_sig + (1.0 / nrm_sig - 1.0 / tan_sig) * n[:, :, None] * n[:, None, :]
    # 臂 6 轴正则放松以允许调手腕俯仰；四指正则收紧以保住原示教弯曲
    reg_abs = np.r_[np.full(6, float(arm_reg_abs)), np.full(4, float(thumb_reg_abs)), np.full(12, float(four_reg_abs))]
    reg_dyn = np.r_[np.full(6, float(arm_reg_dyn)), np.full(16, float(hand_reg_dyn))]  # 保住示教帧间关节相对变化 Δq_demo
    press_m = max(0.0, float(pad_press_mm)) / 1000.0
    thumb_ang_rad = np.deg2rad(float(thumb_angle_sigma_deg)) if thumb_angle_sigma_deg is not None else float(normal_sigma_rad) * 0.50
    four_ang_rad = np.deg2rad(float(four_angle_sigma_deg)) if four_angle_sigma_deg is not None else float(normal_sigma_rad) * 0.95
    finger_ang_sigma = np.array([thumb_ang_rad] + [four_ang_rad] * 4, dtype=float)
    # 食/中/无名/小指的屈曲关节索引（每指第 2、3 关节为 MCP/PIP 弯曲，第 1 关节为外展）
    four_flex_idx = np.array([11, 12, 14, 15, 17, 18, 20, 21], dtype=int)

    def support(e):
        rot = e["bones"][2::3]  # (5, 3, 3) distal links
        local = np.einsum("fij,fi->fj", rot, n)
        h = np.linalg.norm(local * RADII, axis=1)
        v = np.einsum("fij,fj->fi", rot, local * (RADII ** 2) / np.maximum(1e-12, h[:, None]))
        return h, v

    def measure(seq):
        states = [kin.evaluate(r) for r in seq]
        centers = np.stack([e["tips"] for e in states])
        rotations = np.stack([e["bones"][2::3] for e in states])
        local_in = np.einsum("tfij,fi->tfj", rotations, -n)
        angles = np.degrees(np.arccos(np.clip(local_in[:, :, 1], -1.0, 1.0)))
        supp = np.linalg.norm(local_in * RADII, axis=2)
        gap_mm = 1000.0 * (((centers - origins) * n).sum(2) - supp)
        return centers, angles, gap_mm

    rows = []
    for k, ref in enumerate(q_ref):
        x = ref_tips[k]
        # 保留原轨迹切向位置，沿各自法向投影到目标贴合面（按示教触觉激活压入 0 ~ -pad_press_mm）
        desired_gap = -press_m * act[k]
        targets = x + (RADII[:, 1] + desired_gap - ((x - origins) * n).sum(1))[:, None] * n
        w_ang = (0.4 + 0.6 * act[k]) / finger_ang_sigma
        w_pos = (0.6 + 0.4 * act[k])[:, None]
        # 动态相对增量参考：本帧期望关节 = 上一帧解 + 示教帧间增量 (ref - q_ref[k-1])
        dyn_target = (rows[-1] + (ref - q_ref[k - 1])) if k > 0 else ref

        def fun(row):
            e = kin.evaluate(row)
            h, _ = support(e)
            err = e["tips"] - targets - (h - RADII[:, 1])[:, None] * n
            pos_res = (w_pos * (W @ err[..., None])[..., 0]).ravel()
            ang_res = (w_ang[:, None] * (e["bones"][2::3, :, 1] + n)).ravel()
            if k > 0:
                return np.r_[pos_res, (row - ref) * reg_abs, (row - dyn_target) * reg_dyn, ang_res]
            return np.r_[pos_res, (row - ref) * reg_abs, ang_res]

        def jac(row):
            e = kin.evaluate(row, derivatives=True)
            j_ang = np.cross(
                -e["bones"][2::3, None, :, 1],
                e["bone_jac"][2::3].transpose(0, 2, 1),
            ).transpose(0, 2, 1)
            _, v = support(e)
            dh = np.einsum("fi,fij->fj", np.cross(v, n), e["bone_jac"][2::3])
            j_pos = W @ (e["tip_jac"] - n[:, :, None] * dh[:, None, :])
            j_pos = (w_pos[:, :, None] * j_pos).reshape(-1, 22)
            j_ang = (w_ang[:, None, None] * j_ang).reshape(-1, 22)
            if k > 0:
                return np.vstack([j_pos, np.diag(reg_abs), np.diag(reg_dyn), j_ang])
            return np.vstack([j_pos, np.diag(reg_abs), j_ang])

        lb = kin.bounds[0].copy()
        ub = kin.bounds[1].copy()
        if keep_four_flexion:
            # 禁止把四指往伸直方向拉平：屈曲角下限不小于原示教参考值 ref
            lb[four_flex_idx] = np.minimum(
                ub[four_flex_idx] - 1e-4,
                np.maximum(lb[four_flex_idx], ref[four_flex_idx]),
            )
        seed = np.clip(dyn_target, lb, ub) if k > 0 else np.clip(ref, lb, ub)
        sol = least_squares(fun, seed, jac=jac, bounds=(lb, ub), max_nfev=120)
        if not sol.success:
            raise ValueError(f"第 {k} 帧指腹重定向未收敛：{sol.message}")
        rows.append(sol.x)

    refined = gaussian_filter1d(np.asarray(rows, float), float(smooth_sigma), axis=0, mode="wrap")
    refined = np.clip(refined, kin.bounds[0], kin.bounds[1])
    if keep_four_flexion:
        refined[:, four_flex_idx] = np.maximum(refined[:, four_flex_idx], q_ref[:, four_flex_idx])

    tips_before, ang_before, gap_before = measure(q_ref)
    tips_after, ang_after, gap_after = measure(refined)

    # 计算切向搓揉幅度保留率（优化后相对优化前的切向轨迹峰峰值之比）
    tan_before = tips_before - ((tips_before * n[None]).sum(2, keepdims=True) * n[None])
    tan_after = tips_after - ((tips_after * n[None]).sum(2, keepdims=True) * n[None])
    amp_before = np.linalg.norm(tan_before - tan_before.mean(0, keepdims=True), axis=2).max(0)
    amp_after = np.linalg.norm(tan_after - tan_after.mean(0, keepdims=True), axis=2).max(0)
    tan_ratio = amp_after / np.maximum(1e-6, amp_before)

    if out_path is None:
        out_path = located_path.with_name("located_pad_motion.npz")
    out_path = Path(out_path)
    payload["q_rad"] = refined
    payload["palmar"] = False  # 保持与 original 纯六维力模式兼容，不强制要求指套闭环
    payload["pad_refined"] = True
    payload["pad_press_mm"] = float(pad_press_mm)
    payload["pad_normals"] = normals
    payload["pad_points"] = points
    payload["pad_angle_before_deg"] = ang_before
    payload["pad_angle_after_deg"] = ang_after
    payload["pad_gap_before_mm"] = gap_before
    payload["pad_gap_after_mm"] = gap_after
    payload["demo_activation"] = act
    np.savez_compressed(out_path, **payload)

    report = dict(
        out_path=out_path,
        used_demo_activation=used_demo_act,
        norm_info=norm_info,
        angle_before_mean_deg=ang_before.mean(0),
        angle_after_mean_deg=ang_after.mean(0),
        gap_before_mean_mm=gap_before.mean(0),
        gap_after_mean_mm=gap_after.mean(0),
        tan_amplitude_ratio=tan_ratio,
        max_step_deg=float(np.degrees(np.max(np.abs(refined - np.roll(refined, 1, axis=0))))),
    )
    print(
        f"指腹重定向精修完成：{out_path}\n"
        f"  肩背法向来源：{norm_info['back_reason']} | 夹角(肩顶, 肩背) = "
        f"{np.degrees(np.arccos(np.clip(float(normals[0] @ normals[1]), -1, 1))):.1f}° | "
        f"目标压入 0 ~ -{pad_press_mm:.1f} mm\n"
        f"  指腹平均偏角 (°) [拇, 食, 中, 无名, 小]：优化前 {np.round(ang_before.mean(0), 1).tolist()} "
        f"→ 优化后 {np.round(ang_after.mean(0), 1).tolist()}\n"
        f"  指腹平均间隙 (mm) [拇, 食, 中, 无名, 小]：优化前 {np.round(gap_before.mean(0), 1).tolist()} "
        f"→ 优化后 {np.round(gap_after.mean(0), 1).tolist()}\n"
        f"  切向搓揉幅度保留率 (%) [拇, 食, 中, 无名, 小]：{np.round(tan_ratio * 100, 1).tolist()}",
        flush=True,
    )
    return out_path, report
