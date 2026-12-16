"""Offline two-patch kneading skill for the recorded RM65/Gaia mannequin."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from . import localize
from .contact_sim import make_scene
from .physics import RADIUS
from .primitive import DATA, top_two
from .skill import template


def fit_patches(cloud, hints, camera):
    """Fit supported shoulder and back patches, oriented towards the RGB-D sensor."""
    xyz = np.asarray(cloud, float)
    hints, camera = np.asarray(hints, float), np.asarray(camera, float)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or hints.shape != (2, 3)
        or camera.shape != (3,)
        or not np.isfinite([*camera, *hints.flat]).all()
    ):
        raise ValueError("双面拟合需要本次定位的基座系点云和相机位姿")
    xyz = xyz[np.isfinite(xyz).all(1)]
    points, normals = [], []
    for label, hint in zip(("肩面", "背面"), hints):
        dist = np.linalg.norm(xyz - hint, axis=1)
        if len(dist) < 30 or dist.min() > 0.04:
            raise ValueError(f"{label}距可见点云过远，无法估计接触")
        patch = xyz[np.linalg.norm(xyz - xyz[dist.argmin()], axis=1) < 0.035]
        for step in range(2):
            if len(patch) < 30:
                raise ValueError(f"{label}点云支持不足")
            center = patch.mean(0)
            w, v = np.linalg.eigh(np.cov(patch.T))
            normal = v[:, 0]
            if step == 0:
                err = (patch - center) @ normal
                patch = patch[abs(err - np.median(err)) < 0.006]
        if w[1] < 0.005**2 or w[0] > 0.05 * w.sum():
            raise ValueError(f"{label}点云退化或曲率过大")
        if normal @ (camera - center) < 0:
            normal = -normal
        if normal @ (camera - center) < 0.1 * np.linalg.norm(camera - center):
            raise ValueError(f"{label}视角过于倾斜")
        points.append(hint - normal * ((hint - center) @ normal))
        normals.append(normal)
    if not -0.15 < normals[0] @ normals[1] < 0.94:
        raise ValueError("肩背两面方向无法可靠区分")
    return np.array(points), np.array(normals)


def demo_activation(motion):
    """Dec 14 TG181-R. Sample the tactile channels on the motion peaks, before any phase roll."""
    if str(motion["session"]) != DATA.name:
        raise ValueError("触觉记录与动作会话不匹配")
    with (DATA / "rgbd_sync.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    stamps = np.array([int(row["color_monotonic_ns"]) for row in rows])
    t = (stamps - stamps[0]) * 1e-9
    adc = np.array([[float(row[f"adc_{j:02}"] or "nan") for j in range(1, 46)] for row in rows]).reshape(
        -1, 5, 9
    )
    valid = np.isfinite(adc).all((1, 2))
    rest = valid & (t >= 25.5) & (t < 26.5)
    peaks = motion["peaks"]
    used = t[valid & (t >= peaks[0] - 0.12) & (t <= peaks[-1] + 0.12)]
    if (
        rest.sum() < 10
        or len(used) < 3
        or used[0] > peaks[0]
        or used[-1] < peaks[-1]
        or np.diff(used).max() > 0.12
        or np.diff(used).min() <= 0
    ):
        raise ValueError("示教触觉基线或按揉周期缺帧")
    taxels = template(t[valid], adc[valid], peaks, len(motion["phase"]))
    loads = top_two(taxels - np.median(adc[rest], axis=0))
    return np.clip(loads / np.maximum(100.0, np.percentile(loads, 95, axis=0)), 0.0, 1.0)


def force_profile(normals, activation, phases, budget_n, dt, ramp_s):
    """Desired external reaction in Base. ADC encodes relative intensity, never newtons."""
    a = np.asarray(activation, float)
    normals = np.asarray(normals, float)
    ph = np.asarray(phases, float)
    if (
        a.ndim != 2
        or a.shape[1] != 5
        or len(a) < 2
        or not np.isfinite(a).all()
        or np.any((a < 0) | (a > 1))
        or normals.shape != (2, 3)
        or not np.allclose(np.linalg.norm(normals, axis=1), 1.0)
        or ph.ndim != 1
        or not np.isfinite(ph).all()
        or not np.isfinite([budget_n, dt, ramp_s]).all()
        or min(budget_n, ramp_s) < 0
        or dt <= 0
    ):
        raise ValueError("双面期望力参数或触觉相位无效")
    x = ph % 1 * len(a)
    i = x.astype(int) % len(a)
    act = a[i] + (x % 1)[:, None] * (a[(i + 1) % len(a)] - a[i])
    # Group averages set the amplitude envelope, independently of the number of digits.
    weights = np.column_stack([act[:, 1:].mean(1), act[:, 0]])
    weights /= np.maximum(1.0, weights.sum(1, keepdims=True))
    ramp = np.minimum(1.0, (np.arange(len(ph)) + 1) * dt / max(dt, ramp_s))
    amplitude = budget_n * ramp * np.linalg.norm(weights @ normals, axis=1)
    # Each digit votes for the direction. Preserve the envelope as the resultant tilts.
    direction = np.column_stack([act[:, 1:].sum(1), act[:, 0]]) @ normals
    length = np.linalg.norm(direction, axis=1)
    return direction * (amplitude / np.maximum(length, 1e-12))[:, None]


def _adapt(kin, q, points, normals, activation):
    """Keep the demonstrated tangential path and fit the caps independently along each normal."""
    idx = [1, 0, 0, 0, 0]
    n = normals[idx]
    p = points[idx]

    def tips(rows):
        return np.stack([kin.evaluate(row)["tips"] for row in rows])

    def gaps(pos):
        return ((pos - p) * n).sum(-1) - RADIUS

    before = tips(q)
    targets = before - gaps(before)[..., None] * n
    # Leave space for the thumb sphere below the shoulder/back edge.
    down = normals[0] - normals[1] * (normals[1] @ normals[0])
    d = (targets[:, 0] - points[0]) @ normals[0]
    targets[:, 0] -= np.maximum(0.0, d + 0.008)[:, None] * down / (down @ down)
    # Model a soft pad during the loaded part of the demonstration.
    targets -= 0.001 * activation[..., None] * n
    # Normal tracking is tighter than tangential tracking and posture regularisation.
    weights = np.eye(3) / 0.009 + (1 / 0.0007 - 1 / 0.009) * n[:, :, None] * n[:, None, :]
    reg = 1 / np.r_[np.full(6, 0.08), np.full(16, 0.18)]
    rows = []
    for ref, target in zip(q, targets):

        def residual(row):
            delta = kin.evaluate(row)["tips"] - target
            return np.r_[(weights @ delta[..., None]).ravel(), (row - ref) * reg]

        def jac(row):
            j = kin.evaluate(row, derivatives=True)["tip_jac"]
            return np.vstack([(weights @ j).reshape(-1, 22), np.diag(reg)])

        solution = least_squares(
            residual, np.clip(ref, *kin.bounds), jac=jac, bounds=kin.bounds, max_nfev=60
        )
        if not solution.success:
            raise ValueError("双面手型求解未收敛")
        rows.append(solution.x)
    adapted = gaussian_filter1d(rows, 1.0, axis=0, mode="wrap")
    after = tips(adapted)
    if np.max(abs(np.roll(adapted, 1, axis=0) - adapted)) > 0.1 or np.max(abs(gaps(after))) > 0.003:
        raise ValueError("双面轨迹不连续或指腹无法到达目标面")
    return dict(
        q_rad=adapted,
        before_m=before,
        after_m=after,
        gap_before_mm=gaps(before) * 1000,
        gap_after_mm=gaps(after) * 1000,
    )


def build(located_path, motion_path, folder, *, palmar=False):
    """Create an independent simulation cycle. Keep the source recording and base plan intact."""
    frame = localize.estimate_surface_frame(located_path)
    with np.load(located_path) as src, np.load(motion_path) as motion:
        if not np.array_equal(src["phase"], motion["phase"]) or not np.isclose(
            src["period"], motion["period"]
        ):
            raise ValueError("示教与定位周期不一致")
        if "T_base_camera" in src:
            camera = src["T_base_camera"][:3, 3]
        else:
            rec = json.loads(Path(str(src["source_target_json"])).read_text())
            with np.load(rec["source_located"]) as original:
                if not np.allclose(original["T_base_shoulder"], src["T_base_shoulder"]):
                    raise ValueError("JSON 与原点云肩部位姿不符")
                camera = original["T_base_camera"][:3, 3]
        q = src["q_rad"]
        extra = {
            k: src[k]
            for k in ("phase", "period", "T_base_shoulder", "shoulders_base_m", "observation_q")
        }
        activation = demo_activation(motion)
    _, kin, _ = make_scene(frame, 0.0)
    mean = np.mean([kin.evaluate(row)["tips"] for row in q], axis=0)
    hints = np.array([mean[1:].mean(0), mean[0]])
    points, normals = fit_patches(frame["cloud_base"], hints, camera)
    if normals[0] @ frame["T_base_shoulder"][:3, 2] < 0.7:
        raise ValueError("肩部法向偏离肩系上方")
    if palmar:
        from .palmar import fit
        _, kin, _ = make_scene(dict(frame, palmar=True), 0.0)
        result = fit(kin, q, points, normals)
    else:
        result = _adapt(kin, q, points, normals, activation)
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(dir=folder, prefix="kneading_")) / "skill.npz"
    np.savez_compressed(
        path,
        **extra,
        **result,
        points=points,
        normals=normals,
        activation=activation,
        cloud=frame["cloud_base"],
        reference_q=q,
        source=str(Path(located_path).resolve()),
        motion=str(Path(motion_path).resolve()),
    )
    return path


def surface(skill):
    """Intersection of two measured half spaces, bounded to a local shoulder fixture."""
    points, normals = skill["points"], skill["normals"]
    shoulder, back = normals
    r = localize.build_task_frame(shoulder, np.diff(skill["shoulders_base_m"], axis=0)[0])
    # The back is sloped relative to the shoulder. Clip at finite depth and width.
    x = back - (back @ shoulder) * shoulder
    x /= np.linalg.norm(x)
    y = np.cross(shoulder, x)
    h = (points[1] - points[0]) @ back
    if not 0.015 < h < 0.15:
        raise ValueError("背面位置与肩面不匹配")
    vertices = []
    for z in (0.0, -0.11):
        edge = (h - z * (back @ shoulder)) / (x @ back)
        for u in (-0.10, edge):
            for v in (-0.15, 0.15):
                vertices.append((x * u + y * v + shoulder * z) @ r)
    return dict(
        palmar=bool(skill.get("palmar", False)),
        normal_base=shoulder,
        surface_point_base=points[0],
        R_base_task=r,
        normals=normals,
        contact_vertices=np.array(vertices),
    )


def prepare(skill_path, budget_n):
    """Bind the dual directions and demonstration phase to exactly one planned cycle."""
    path = Path(skill_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as data:
        frame = surface(data)
        frame.update(cycle_sha=digest, dual_budget_n=float(budget_n), activation=data["activation"])
    return frame


def select_cycle(mode, located, surface_frame, skill, budget_n):
    """Resolve the same source for preview and dispatch. Never fall back to raw motion."""
    if mode not in ("palmar", "dual", "original"):
        raise ValueError("回放模式无效")
    if located is None or surface_frame is None:
        raise ValueError("请先运行第 3 节定位")
    if mode == "original":
        return Path(located), surface_frame
    if skill is None or not Path(skill).is_file():
        raise ValueError("请针对当前定位运行 3.2 生成技能")
    with np.load(skill) as d:
        if Path(str(d["source"])).resolve() != Path(located).resolve():
            raise ValueError("技能与当前定位不一致，请重跑 3.2")
        if bool(d.get("palmar")) != (mode == "palmar"):
            raise ValueError("技能与所选模式不一致，请重跑 3.2")
    return Path(skill), prepare(skill, budget_n)


def compare(skill_path, cfg, *, repeats=1, slowdown=2.0, budget_n=2.0, height_mm=0.0):
    """Identical offline start, fixture, clock and controller limits for both plans."""
    from scripts import compliant_massage as cm

    bench = cm.bench
    folder = Path(skill_path).parent
    if not np.isfinite(height_mm):
        raise ValueError("仿真高度误差必须是有限值")
    with np.load(skill_path) as skill:
        frame = surface(skill)
        ref = folder / "reference.npz"
        np.savez(
            ref,
            q_rad=skill["reference_q"],
            **{
                k: skill[k]
                for k in ("period", "phase", "observation_q", "T_base_shoulder", "shoulders_base_m")
            },
        )
        raw_period = float(skill["period"])
    cycles = {"original": ref, "dual": skill_path}
    plans = {
        name: bench.position_plan(cycle, folder / name, {}, repeats, slowdown, read_live=False)
        for name, cycle in cycles.items()
    }
    periods = {}
    for name, plan in plans.items():
        with np.load(plan) as a:
            periods[name] = float(a["period"])
    common = max(periods.values())
    results = []
    for name, plan in plans.items():
        if not np.isclose(common, periods[name]):
            plan = bench.position_plan(
                cycles[name], folder / name, {}, repeats, (common - 1e-8) / raw_period, read_live=False
            )
        with np.load(plan) as a:
            if not np.isclose(common, a["period"]):
                raise ValueError("计划周期不一致")

        if name == "dual":
            frame = prepare(skill_path, budget_n)
        sim = cm.simulate_compliant_dry_run(
            plan, frame, cfg, vision_z_error_mm=height_mm, mujoco_contact=True
        )
        active = np.flatnonzero(sim["stage"] == bench.STAGE_MASSAGE)[: round(common * repeats / cfg.dt)]
        if name == "dual" and frame.get("palmar"):
            from .palmar import verify_controller
            verify_controller(sim, bench.STAGE_CLOSE, bench.STAGE_MASSAGE)
        sim["cycle_frames"] = active
        archive = plan.parent / "mujoco_contact.npz"
        np.savez_compressed(archive, **sim)
        caps = sim["on_patch_n"][active] > 0.01
        results.append(
            dict(
                name=name,
                archive=str(archive.resolve()),
                cycle_s=common,
                thumb_fraction=float(caps[:, 0].mean()),
                simultaneous_fraction=float((caps[:, 0] & caps[:, 1:].any(1)).mean()),
                pads_fraction=caps.mean(0).tolist(),
                other_peak_n=float(sim["other_contact_n"].max()),
                max_force_n=float(np.linalg.norm(sim["contact_wrench"][:, :3], axis=1).max()),
            )
        )
        row = results[-1]
        row["all_five_fraction"] = float(caps.all(1).mean())
        row["mean_pad_n"] = sim["on_patch_n"][active].mean(0).tolist()
        print(
            f"{name} · 各指目标面接触占比 (%) {np.round(caps.mean(0)*100, 1)}，"
            f"双面同时接触 {row['simultaneous_fraction']:.1%}，五指同时接触 {row['all_five_fraction']:.1%}，合力峰值 {row['max_force_n']:.2f} N",
            flush=True,
        )
    report = dict(height_mm=height_mm, budget_n=budget_n, repeats=repeats, results=results)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return results
