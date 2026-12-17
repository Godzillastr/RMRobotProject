"""Offline Dec 14 shoulder tracking and time-aligned FZMotion hand replay."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import csv
import json
import subprocess
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d
if __package__:
    from . import preview_massage_skeleton as demo
else:
    import preview_massage_skeleton as demo

OUT = demo.OUT.parent / "rgbd_icp"
CAL = (
    demo.ROOT
    / "workflow/output/scan/rgbd_tsdf/camera_only_20261210T203457_053055/session.json"
)
BASE = (
    demo.ROOT
    / "workflow/output/calibration/four_ball_base/hardware_20261214T040128_780015Z_0cdf94/base_pose_calibration_040356_510610Z.json"
)
# Color optical frame to TCP, metres, transcribed from the user's Tsai result.
TCP_CAMERA = np.array(
    [
        [-0.01492768, 0.99979468, 0.01370262, -0.11262728],
        [-0.99985176, -0.01504333, 0.00837626, 0.00414881],
        [0.00858067, -0.01357555, 0.99987103, 0.03187364],
        [0, 0, 0, 1],
    ]
)
cal = json.loads(CAL.read_text())


def intrinsic(name):
    a = cal[name + "_intr"]
    return np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1.0]])


K = intrinsic("color")
DIST = np.array(
    [cal["color_dist"][k] for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")]
)
CD = np.array(cal["T_color_depth"])
Y, X = np.mgrid[40:336, 110:380]
RAYS = (
    np.c_[X.ravel(), Y.ravel(), np.ones(X.size)]
    @ np.linalg.inv(intrinsic("depth")).T
    @ CD[:3, :3].T
)


def project(points):
    return cv2.projectPoints(points.reshape(-1, 3), np.zeros(3), np.zeros(3), K, DIST)[
        0
    ].reshape(*points.shape[:-1], 2)


def aligned(row):
    dep = np.full((360, 640), np.inf)
    if not row["depth_path"]:
        return dep
    raw = cv2.imread(str(demo.DATA / row["depth_path"]), -1)
    if raw is None or raw.shape != dep.shape:
        raise ValueError(row["depth_path"])
    z = raw[Y, X].ravel() * float(row["scale_mm"]) * 0.001
    ok = (z > 0.32) & (z < 0.81)
    if not ok.any():
        return dep
    pts = RAYS[ok] * z[ok, None] + CD[:3, 3]
    u, v = project(pts).round().astype(int).T
    inside = (u >= 0) & (v >= 0) & (u < 640) & (v < 360)
    np.minimum.at(dep, (v[inside], u[inside]), pts[inside, 2])
    return dep


def lift(uv, dep):
    ij = np.rint(uv).astype(int)
    y, x = np.mgrid[-3:4, -3:4].reshape(2, -1)
    z = dep[(ij[:, 1, None] + y).clip(0, 359), (ij[:, 0, None] + x).clip(0, 639)]
    d = np.array(
        [
            np.median(a[np.isfinite(a)]) if np.isfinite(a).sum() >= 12 else np.nan
            for a in z
        ]
    )
    rays = cv2.undistortPoints(uv[:, None, :], K, DIST).reshape(-1, 2)
    return np.c_[rays, np.ones(len(uv))] * d[:, None]


# Select the near bust in the Dec 14 recording. Exclude the table and other people.
def bust_box(dep):
    mask = ((dep[65:299, 125:345] > 0.43) & (dep[65:299, 125:345] < 0.735)).astype(
        "uint8"
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    x, y, w, h, count = stats[1 + stats[1:, 4].argmax()]
    if count < 12000:
        return None
    # Include lower edge of the torso in the padded crop.
    return np.array([125 + x + w / 2, 65 + y + h / 2 + 10]), max(
        w / 192, (h + 20) / 256
    ) * 1.3


def detect(net, im, dep):
    box = bust_box(dep)
    if box is None:
        return np.full((2, 3), np.nan)
    center, scale = box
    affine = np.c_[np.eye(2) / scale, [96, 128] - center / scale]
    points = demo.detect(net, im, affine, center, scale)
    return points[5:7]


# Fit rigid cap, neck and upper back. Leave the right glove and back sticker out.
v, u = np.mgrid[78:286:2, 145:325:2]
keep = ((v < 208) | (u < 235)) & ~((abs(u - 217) < 16) & (abs(v - 230) < 16))
v, u = v[keep], u[keep]
ray = cv2.undistortPoints(np.c_[u, v].astype(float)[:, None], K, DIST).reshape(-1, 2)
ray = np.c_[ray, np.ones(len(ray))]


def cloud(dep):
    depth = dep[v, u]
    valid = (depth > 0.43) & (depth < 0.73)
    points = ray[valid] * depth[valid, None]
    return o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(points)
    ).voxel_down_sample(0.006)


def register(ref, dep):
    pc = cloud(dep)
    if len(pc.points) < 500:
        return np.full((4, 4), np.nan), 0.0, np.nan
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.021, max_nn=18))
    reg = o3d.pipelines.registration
    result = reg.registration_icp(
        ref,
        pc,
        0.015,
        np.eye(4),
        reg.TransformationEstimationPointToPlane(reg.TukeyLoss(0.008)),
        reg.ICPConvergenceCriteria(max_iteration=12),
    )
    transform = result.transformation.copy()
    points = np.asarray(ref.points)
    shift = points @ transform[:3, :3].T + transform[:3, 3] - points
    if result.fitness < 0.45 or np.linalg.norm(shift, axis=1).max() > 0.04:
        transform[:] = np.nan
    return transform, result.fitness, result.inlier_rmse


def track():
    with (demo.DATA / "rgbd_sync.csv").open() as f:
        rows = list(csv.DictReader(f))
    cache = demo.OUT / "skeleton.npz"
    if not cache.exists():
        demo.OUT.mkdir(parents=True, exist_ok=True)
        demo.extract(rows)
    data = np.load(cache)
    ts = data["rgb_s"]
    stamps = np.array([int(r["color_monotonic_ns"]) for r in rows])
    np.testing.assert_allclose(ts, (stamps - stamps[0]) * 1e-9)
    net = cv2.dnn.readNetFromONNX(str(demo.MODEL))
    cap = cv2.VideoCapture(str(demo.DATA / "color.avi"))
    poses = []
    transforms = []
    quality = []
    raw = []
    # Register each frame directly to the same clear reference, including earlier frames.
    ref_index = int(np.argmin(abs(ts - 28)))
    ref_depth = aligned(rows[ref_index])
    ref = cloud(ref_depth)
    for i, row in enumerate(rows):
        ok, im = cap.read()
        if not ok or i != int(row["color_index"]):
            raise RuntimeError(i)
        dep = aligned(row)
        pose = detect(net, im, dep)
        poses.append(pose)
        raw.append(
            lift(pose[:, :2], dep)
            if np.isfinite(pose).all()
            else np.full((2, 3), np.nan)
        )
        transform, fitness, rmse = register(ref, dep)
        transforms.append(transform)
        quality.append([fitness, rmse])
        if i % 200 == 0:
            print(i, pose.round(2), fitness, flush=True)
    cap.release()
    poses = np.array(poses)
    candidates = np.flatnonzero(
        (ts >= 26) & (ts < 30) & (poses[:, :, 2] >= demo.THRESHOLD).all(1)
    )
    if len(candidates) < 10:
        raise ValueError(f"Only {len(candidates)} reliable initializers")
    seeds = candidates[
        np.linspace(0, len(candidates) - 1, min(30, len(candidates)))
        .round()
        .astype(int)
    ]
    uv = np.median(poses[seeds, :, :2], axis=0)
    init = lift(uv, ref_depth)
    if not np.isfinite(init).all():
        raise ValueError("Missing shoulder depth")
    transforms = np.array(transforms)
    xyz = init @ transforms[:, :3, :3].transpose(0, 2, 1) + transforms[:, None, :3, 3]
    np.savez(
        OUT / "tracks.npz",
        rgb_s=ts,
        reference=ref_index,
        seed_frames=seeds,
        initial_uv=uv,
        raw_uv_score=poses,
        raw_xyz_m=raw,
        shoulders_camera_m=xyz,
        tracked_uv=project(xyz),
        icp=transforms,
        fitness_rmse_m=quality,
        hand_z_up_m=data["hand_z_up_m"],
        mocap_sequence=[int(r["mocap_sequence"] or -1) for r in rows],
    )
    print("Initial", seeds, uv, init)


def camera_transforms(data, path):
    # T_mocap_camera or T_base_tcp, in metres, static or one matrix per RGB frame.
    cfg = json.loads(path.read_text())
    hand = data["hand_z_up_m"][:, :, [0, 2, 1]] * [1, 1, -1]
    if "T_mocap_camera" in cfg:
        mc = np.asarray(cfg["T_mocap_camera"], float)
    else:
        mb = np.array(json.loads(BASE.read_text())["T_mocap_base"])
        mc = mb @ np.asarray(cfg["T_base_tcp"], float) @ TCP_CAMERA
    if mc.shape not in ((4, 4), (len(hand), 4, 4)) or not np.isfinite(mc).all():
        raise ValueError("Expected a finite 4x4 matrix or one per RGB frame")
    mc = np.broadcast_to(mc, (len(hand), 4, 4))
    rot = mc[:, :3, :3]
    if not (
        np.allclose(mc[:, 3], [0, 0, 0, 1])
        and np.allclose(np.linalg.det(rot), 1, atol=1e-5)
        and np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-5)
    ):
        raise ValueError("Invalid rigid transform")
    return mc


def fusion(data, path):
    mc = camera_transforms(data, path)
    hand = data["hand_z_up_m"][:, :, [0, 2, 1]] * [1, 1, -1]
    camera = (hand - mc[:, None, :3, 3]) @ mc[:, :3, :3]
    valid = np.isfinite(hand).all((1, 2))
    if (camera[valid, :, 2] <= 0).any():
        raise ValueError("Hand behind camera, check extrinsics")
    relative = camera - data["shoulders_camera_m"][:, 1:2]
    np.savez(
        OUT / "calibrated.npz",
        rgb_s=data["rgb_s"],
        T_mocap_camera=mc,
        hand_camera_m=camera,
        hand_minus_shoulder1_camera_m=relative,
        shoulders_camera_m=data["shoulders_camera_m"],
    )
    return project(camera)


def summary(data):
    t = data["rgb_s"]
    xyz = data["shoulders_camera_m"]
    hand = data["hand_z_up_m"]
    report = {
        "calibration": str(CAL),
        "seed_frames": data["seed_frames"].tolist(),
        "reference": int(data["reference"]),
        "initial_uv": data["initial_uv"].tolist(),
    }
    for key, mask in [
        ("all", t >= 0),
        ("massage", (t >= 5.72) & (t <= 24.33)),
        ("clear", (t >= 26) & (t < 30)),
    ]:
        ok = np.isfinite(xyz[mask]).all((1, 2))
        hands = np.isfinite(hand[mask]).all((1, 2))
        stats = dict(
            frames=int(mask.sum()),
            tracked=int(ok.sum()),
            hand=int(hands.sum()),
            both=int((hands & ok).sum()),
            median_fitness=float(np.median(data["fitness_rmse_m"][mask, 0])),
        )
        for name, pts in [("raw", data["raw_xyz_m"]), ("icp", xyz)]:
            delta = np.linalg.norm(np.diff(pts[mask], axis=0), axis=-1) * 1000
            stats[name + "_step_p95_mm"] = (
                np.nanpercentile(delta, 95, axis=0).round(3).tolist()
            )
        report[key] = stats
    print(json.dumps(report, indent=2))
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


COLORS = [
    (46, 174, 251),
    (102, 228, 135),
    (249, 199, 94),
    (255, 144, 189),
    (155, 125, 255),
]


def draw_hand(im, uv):
    for (start, end), color in zip(
        [(1, 4), (5, 8), (9, 12), (13, 16), (17, 21)], COLORS
    ):
        pts = uv[[0, *range(start, end + 1)]].round().astype("int32")
        cv2.polylines(im, [pts], False, color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(im, tuple(p), 3, color, -1, cv2.LINE_AA)


def render(data, calibration):
    t = data["rgb_s"]
    uv = data["tracked_uv"]
    data_xyz = data["shoulders_camera_m"]
    quality = data["fitness_rmse_m"]
    raw = data["raw_uv_score"]
    hand = data["hand_z_up_m"]
    projected = fusion(data, calibration) if calibration else None
    name = "calibrated" if calibration else "synchronized"
    label = demo.label
    cap = cv2.VideoCapture(str(demo.DATA / "color.avi"))
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x800",
        "-r",
        str((len(t) - 1) / t[-1]),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(OUT / f"{name}.mp4"),
    ]
    with (demo.DATA / "rgbd_sync.csv").open() as f:
        rows = list(csv.DictReader(f))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for i, s in enumerate(t):
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(i)
            canvas = np.full((800, 1280, 3), (37, 26, 17), np.uint8)
            label(
                canvas,
                f"DaBai  /  {s:05.2f} s     {i:04d}    RTMPose-M  +  depth  +  ICP",
                18,
                34,
            )
            label(
                canvas,
                "Orange rings: RGB estimate       Green: ICP prediction",
                662,
                34,
            )
            dep = aligned(rows[i])
            depth = cv2.applyColorMap(
                np.clip((dep - 0.40) * 610, 0, 255).astype("uint8"), cv2.COLORMAP_TURBO
            )
            depth[~np.isfinite(dep)] = (37, 26, 17)
            for j, (x, y, score) in enumerate(raw[i]):
                if score >= demo.THRESHOLD:
                    cv2.circle(
                        im, (round(x), round(y)), 9, (0, 156, 255), 2, cv2.LINE_AA
                    )
            if np.isfinite(uv[i]).all():
                pair = uv[i].round().astype(int)
                for view in (im, depth):
                    cv2.line(view, *pair, (40, 45, 35), 4, cv2.LINE_AA)
                    cv2.line(view, *pair, (95, 252, 153), 2, cv2.LINE_AA)
                    for p in pair:
                        cv2.circle(view, tuple(p), 6, (30, 30, 30), -1)
                        cv2.circle(view, tuple(p), 4, (95, 252, 153), -1)
            else:
                label(canvas, "Missing / rejected depth", 710, 454)
            if projected is not None and np.isfinite(projected[i]).all():
                draw_hand(im, projected[i])
            canvas[56:416, :640] = im
            canvas[56:416, 640:] = depth
            label(
                canvas,
                "Color + projected hand"
                if calibration
                else "Color  /  shoulder candidates",
                18,
                448,
            )
            label(canvas, "Registered depth ROI  /  0.40 - 0.81 m", 846, 448)
            label(canvas, "Shoulders  /  color camera XYZ (mm)", 18, 512)
            for j, pt in enumerate(data_xyz[i]):
                label(
                    canvas,
                    f"{j}    " + "    ".join(f"{x * 1000:7.1f}" for x in pt),
                    18,
                    557 + j * 35,
                )
            label(
                canvas,
                f"ICP fitness   {quality[i, 0]:.3f}      RMSE   {quality[i, 1] * 1000:.2f} mm",
                18,
                651,
            )
            label(canvas, "FZMotion  /  22 nodes relative to wrist", 612, 512)
            if np.isfinite(hand[i]).all():
                rel = (hand[i] - hand[i, 0]) * 1000
                for axis, x in [(1, 755), (2, 1100)]:
                    panel = canvas[528:757, x - 165 : x + 165]
                    xy = rel[:, [0, axis]] * [1, -1]
                    xy = (xy - (xy.min(0) + xy.max(0)) / 2) * 1.15 + [165, 114]
                    draw_hand(panel, xy)
                    label(canvas, "XY" if axis == 1 else "XZ", x - 10, 782)
            else:
                label(canvas, "Hand tracking unavailable", 710, 637)
            label(
                canvas,
                "Camera projection enabled"
                if calibration
                else "Time sync only  /  separate coordinate frames",
                18,
                766,
            )
            if i in (320, 820):
                cv2.imwrite(str(OUT / f"{name}_{i}.jpg"), canvas)
            video.stdin.write(canvas.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError("ffmpeg failed")
    cap.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--render-only", action="store_true")
    cli.add_argument(
        "--calibration",
        type=Path,
        help="JSON with T_base_tcp or T_mocap_camera in metres, fixed or per RGB frame",
    )
    args = cli.parse_args()
    cv2.setNumThreads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    if not args.render_only:
        track()
    with np.load(OUT / "tracks.npz") as data:
        summary(data)
        render(data, args.calibration)
