"""Build one circular template from synchronized Dec 14 observations."""

import hashlib
import csv
import json
from scripts.rm65_gaia_skeleton import wrist_bone_rotations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .skill import SESSION, cycles, template

ROOT = Path(__file__).resolve().parents[2]
DATA = SESSION.parent / "20261214_142414_906882862"
TRACKS = ROOT / "workflow/output/rm65_gaia/massage/20261214/rgbd_icp/tracks.npz"


def top_two(delta):
    return np.sort(np.maximum(delta, 0), axis=-1)[..., -2:].mean(axis=-1)


def rotation_template(rows, use, t, peaks, samples, rot):
    if json.loads((DATA / "metadata.json").read_text())["skeleton_space"] != "local":
        raise ValueError("需要 local 动捕骨架")
    ids = [int(rows[i]["mocap_sequence"]) for i in np.flatnonzero(use)]
    needed = set(ids)
    frames = {}
    with (DATA / "mocap_raw.jsonl").open() as source:
        for line in source:
            frame = json.loads(line)
            seq = frame["sequence"]
            if seq not in needed:
                continue
            hand = next(
                h
                for h in frame["data"]["custom_skeletons"]
                if h["name"] == "RightHandSys0"
            )
            bones = wrist_bone_rotations(hand, "local", structural_local=True)
            root = next(b for b in hand["bones"] if b["id"] == 0)
            wrist = Rotation.from_quat([root["q" + k] for k in "xyzw"]).as_matrix()
            frames[seq] = np.concatenate([wrist[None], bones])
            needed.remove(seq)
            if not needed:
                break
    if needed:
        raise ValueError("周期内动捕旋转缺帧")
    raw = np.stack([frames[i] for i in ids])
    raw[:, 0] = rot @ Rotation.from_euler("x", 90, degrees=True).as_matrix() @ raw[:, 0]
    matrices = template(t[use], raw, peaks, samples)
    # Project the phase medians back onto SO(3).
    u, _, vt = np.linalg.svd(matrices)
    u[..., -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    r = u @ vt
    return r[:, 0], r[:, 1:]


def shoulder_frame(mc, shoulders):
    # Origin at tracked shoulder 1. X along the shoulder line, Z closest to gravity-up.
    up = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    points = (shoulders @ mc[:, :3, :3].transpose(0, 2, 1) + mc[:, None, :3, 3]) @ up.T
    x = points[:, 1] - points[:, 0]
    length = np.linalg.norm(x, axis=1)
    y = np.cross([0, 0, 1], x)
    if (
        not np.isfinite(points).all()
        or (length < 0.1).any()
        or (np.linalg.norm(y, axis=1) < 0.05).any()
    ):
        raise ValueError("肩线缺失或退化")
    x /= length[:, None]
    y /= np.linalg.norm(y, axis=1)[:, None]
    return points[:, 1], np.stack([x, y, np.cross(x, y)], axis=1)


def build(tracks=TRACKS, samples=48, calibration=None):
    with (DATA / "rgbd_sync.csv").open() as f:
        rows = list(csv.DictReader(f))
    stamps = np.array([int(r["color_monotonic_ns"]) for r in rows])
    t = (stamps - stamps[0]) * 1e-9
    with np.load(tracks) as src:
        np.testing.assert_allclose(src["rgb_s"], t)
        np.testing.assert_array_equal(
            src["mocap_sequence"], [int(r["mocap_sequence"] or -1) for r in rows]
        )
        hand = src["hand_z_up_m"]
        shoulders = src["shoulders_camera_m"]
        ref = int(src["reference"])
        from scripts import track_massage_rgbd as rgbd

        mc = (
            None
            if calibration is None
            else rgbd.camera_transforms(src, Path(calibration))
        )
    depth = rgbd.aligned(rows[ref])
    v, u = np.where(np.isfinite(depth) & (depth > 0.4) & (depth < 0.8))
    rays = rgbd.cv2.undistortPoints(
        np.c_[u, v].astype(float)[:, None], rgbd.K, rgbd.DIST
    ).reshape(-1, 2)
    cloud = np.c_[rays, np.ones(len(rays))] * depth[v, u, None]
    cloud = cloud[np.linalg.norm(cloud - shoulders[ref, 1], axis=1) < 0.19][::3]
    extra = dict(cloud_camera_m=cloud, reference_shoulders_camera_m=shoulders[ref])
    peaks = cycles(rows, t, 0, 24.8)
    peaks = peaks[peaks > 5]
    if len(peaks) != 16 or not np.all((np.diff(peaks) > 1) & (np.diff(peaks) < 1.5)):
        raise ValueError("请核对 12 月 14 日的触觉波峰与分段")
    use = (t >= peaks[0]) & (t <= peaks[-1])
    if not np.isfinite(hand[use]).all() or not np.isfinite(shoulders[use]).all():
        raise ValueError("按揉段动捕或双肩跟踪缺帧")
    adc = np.array(
        [[float(r[f"adc_{j:02}"] or "nan") for j in range(1, 46)] for r in rows]
    ).reshape(-1, 5, 9)
    # The recording starts in contact. Estimate sleeve preload just after release.
    baseline = np.nanmedian(adc[(t >= 25.5) & (t < 26.5)], axis=0)
    valid = np.isfinite(adc).all((1, 2))
    if not np.isfinite(baseline).all() or np.diff(t[use & valid]).max() > 0.12:
        raise ValueError("触觉数据不足")
    taxels = template(t[valid], adc[valid], peaks, samples)
    load = top_two(taxels - baseline)
    scale = np.maximum(100, np.percentile(load, 95, axis=0))
    activation = np.clip(load / scale, 0, 1)
    xyz = template(t[use], hand[use], peaks, samples)
    if mc is None:
        forward = (xyz[:, 12] - xyz[:, 0]).mean(0)
        rot = Rotation.from_euler("z", np.arctan2(forward[0], forward[1])).as_matrix()
        local = (xyz - xyz[:, [4, 8, 12, 16, 21]].mean((0, 1))) @ rot.T
    else:
        origin, rot = shoulder_frame(mc[use], shoulders[use])
        relative = (hand[use] - origin[:, None]) @ rot.transpose(0, 2, 1)
        if np.median(np.linalg.norm(relative[:, 4], axis=1)) > 0.35:
            raise ValueError("拇指远离目标肩，请检查单位、坐标方向与录制时的 TCP")
        local = template(t[use], relative, peaks, samples)
        _, ref_rot = shoulder_frame(mc[[ref]], shoulders[[ref]])
        up = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        extra.update(
            T_mocap_camera=mc,
            cloud_shoulder_m=(cloud - shoulders[ref, 1])
            @ (ref_rot[0] @ up @ mc[ref, :3, :3]).T,
        )
    wrist, bones = rotation_template(rows, use, t, peaks, samples, rot)
    start = int(np.argmin(activation.sum(1)))

    def roll(a):
        return np.roll(a, -start, axis=0)

    distal = np.broadcast_to(np.eye(4), (samples, 5, 4, 4)).copy()
    distal[:, :, :3, :3] = wrist[:, None] @ bones[:, 2::3]
    distal[:, :, :3, 3] = local[:, [4, 8, 12, 16, 21]]
    return dict(
        **extra,
        shoulder_mode="virtual" if mc is None else "calibrated",
        T_shoulder_distal=roll(distal),
        phase=np.arange(samples) / samples,
        period=np.median(np.diff(peaks)),
        peaks=peaks,
        phase_origin=start / samples,
        xyz=roll(local),
        wrist_r=roll(wrist),
        bone_rotations=roll(bones),
        hand_z_up_m=roll(xyz),
        adc=roll(taxels),
        activation=roll(activation),
        baseline=baseline,
        scale=scale,
        shoulder_reference_camera_m=np.median(shoulders[(t >= 26) & (t < 30)], axis=0),
        session=str(DATA),
    )


def cycle_source(skill):
    h = hashlib.sha256()
    for key in ("xyz", "wrist_r", "bone_rotations", "activation", "period", "phase"):
        h.update(np.asarray(skill[key], dtype="<f8").tobytes())
    return h.hexdigest()


DEFAULT_TASK = dict(
    position_weights=[5, 1, 1, 1, 2],
    rotation_weights=[5, 1, 1, 1, 1],
    distal_sigma_rad=0.24,
    wrist_delta_sigma_m=0.025,
)


def simulate(skill, out, repeats=3, slowdown=1.0, uv=(0.0, 0.0), video=True, task=None):
    from .physics import Shoulder, scene, skeleton_cycle, rollout, metrics

    if type(repeats) is not int or not 1 <= repeats <= 30 or not 1 <= slowdown <= 5:
        raise ValueError("重复次数 1–30，减速倍率 1–5")
    out.mkdir(parents=True, exist_ok=True)
    task = DEFAULT_TASK if task is None else task
    surface = Shoulder.fit(np.array([8.0, 3.0]))
    model, kin, xml = scene(surface)
    cycle = dict(skill, period=float(skill["period"]) * slowdown)
    planned, observed, distal = skeleton_cycle(cycle, surface, kin, uv, task)
    log = rollout(model, kin, cycle, planned, repeats, 0.55, True)
    states = [kin.evaluate(row[kin.addresses]) for row in log["qpos"]]
    actual_r = np.stack([k["bones"][2::3] for k in states])
    actual_p = np.stack([k["tips"] for k in states])
    pose = log["phase"] * len(distal)
    i = pose.astype(int)
    j = (i + 1) % len(distal)
    f = (pose - i)[:, None, None]
    target_p = planned[1][i] * (1 - f) + planned[1][j] * f

    def angle(a, b):
        return np.degrees(
            Rotation.from_matrix((a.swapaxes(-1, -2) @ b).reshape(-1, 3, 3)).magnitude()
        ).reshape(-1, 5)

    delta = Rotation.from_matrix(
        (distal[i].swapaxes(-1, -2) @ distal[j]).reshape(-1, 3, 3)
    ).as_rotvec()
    target_r = distal[i] @ Rotation.from_rotvec(
        (delta.reshape(-1, 5, 3) * f).reshape(-1, 3)
    ).as_matrix().reshape(-1, 5, 3, 3)
    log.update(
        actual_r=actual_r,
        target_r=target_r,
        error_mm=np.linalg.norm(actual_p - target_p, axis=2) * 1000,
        error_deg=angle(target_r, actual_r),
    )
    nominal = [kin.evaluate(q) for q in planned[0]]
    planned_mm = (
        np.linalg.norm(np.stack([k["tips"] for k in nominal]) - planned[1], axis=2)
        * 1000
    )
    planned_deg = angle(distal, np.stack([k["bones"][2::3] for k in nominal]))
    np.savez_compressed(
        out / "simulation.npz",
        shoulder_mode=skill["shoulder_mode"],
        planned_mm=planned_mm,
        planned_deg=planned_deg,
        task=json.dumps(task),
        observed=observed,
        pad_targets=planned[1],
        solver="solve_skeleton_replay",
        **log,
    )
    np.savez(
        out / "cycle_ik.npz",
        q=planned[0],
        distal_r=distal,
        task=json.dumps(task),
        solver="solve_skeleton_replay",
        source=cycle_source(skill),
        joints=kin.controls,
        pads=planned[1],
        normals=planned[2],
        period=cycle["period"],
    )
    if video:
        from scripts.simulate_rm65_gaia_massage import render

        render(model, log, out, "Dec 14")
    begin = cycle["period"] if repeats > 1 else 0
    use = log["time"] >= begin
    return dict(
        metrics(log, begin),
        planned_mm=planned_mm.mean(0),
        planned_deg=planned_deg.mean(0),
        actual_mm=log["error_mm"][use].mean(0),
        actual_deg=log["error_deg"][use].mean(0),
    )
