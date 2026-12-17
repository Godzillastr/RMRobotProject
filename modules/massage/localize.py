"""Move a frozen wrist/hand cycle into a stationary mannequin shoulder frame."""

from pathlib import Path
import hashlib
import json
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from modules.algorithm.geometry import check_SE3
from modules.algorithm.kinematics import RM65Kinematics


def _optics(info, name):
    a = info[name + "_intr"]
    K = np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1.0]])
    D = np.array(
        [
            info[name + "_dist"][k]
            for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
        ]
    )
    return K, D


def apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def project(points, K, D):
    return cv2.projectPoints(points.reshape(-1, 3), np.zeros(3), np.zeros(3), K, D)[
        0
    ].reshape(*points.shape[:-1], 2)


def shoulder_pose(pair, up):
    pair = np.asarray(pair, float)
    if pair.shape != (2, 3) or not np.isfinite(pair).all():
        raise ValueError("肩点无效")
    x = pair[1] - pair[0]
    if not 0.18 < np.linalg.norm(x) < 0.46:
        raise ValueError("双肩间距异常，请检查假人和深度图")
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    if np.linalg.norm(y) < 0.5:
        raise ValueError("肩线与竖直方向过近")
    y /= np.linalg.norm(y)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, y, np.cross(x, y)])
    pose[:3, 3] = pair[1]
    return check_SE3(pose)


def locate(snapshot, calibration):
    from scripts import track_massage_rgbd as rd

    with np.load(snapshot) as a:
        images, depth = a["color"], a["depth_m"]
        info = json.loads(str(a["info"]))
        tcp = check_SE3(a["T_base_tcp"])
        joint = a["joint"]
    if images.shape[1:] != (360, 640, 3) or depth.shape != images.shape[:3]:
        raise ValueError("本假人检测区域只适配 640×360 DaBai")
    if np.linalg.norm(RM65Kinematics("RM65-B").forward(joint) - tcp) > 0.005:
        raise ValueError("实测 TCP 与 RM65-B 正运动学不符")
    cfg = json.loads(Path(calibration).read_text())
    if cfg["units"] != "m":
        raise ValueError("手眼平移必须使用米")
    bc = tcp @ check_SE3(cfg["T_tcp_camera"])
    # Match the +Y gravity-up convention used by shoulder_frame on the demo.
    up = check_SE3(cfg["T_mocap_base"])[1, :3]
    K, D = _optics(info, "color")
    kd, dd = _optics(info, "depth")
    cd = check_SE3(info["T_color_depth"])
    y, x = np.mgrid[32:330, 90:410]
    uv = np.c_[x.ravel(), y.ravel()].astype(float)
    rays = cv2.undistortPoints(uv[:, None], kd, dd).reshape(-1, 2)
    rays = np.c_[rays, np.ones(len(rays))]
    net = cv2.dnn.readNetFromONNX(str(rd.demo.MODEL))
    pairs = []
    scores = []
    clouds = []
    valid_frames = []
    roi_depth = np.median(
        depth, axis=0
    )  # stable crop only, lift uses registered depth for each frame
    for frame, (im, dep) in enumerate(zip(images, depth)):
        z = dep[y, x].ravel()
        use = (z > 0.32) & (z < 0.85)
        if use.sum() < 500:
            continue
        points = apply(cd, rays[use] * z[use, None])
        u, v = np.rint(project(points, K, D)).astype(int).T
        inside = (u >= 0) & (u < 640) & (v >= 0) & (v < 360)
        aligned = np.full((360, 640), np.inf)
        np.minimum.at(aligned, (v[inside], u[inside]), points[inside, 2])
        pose = rd.detect(net, im, roi_depth)
        if not np.isfinite(pose).all() or pose[:, 2].min() < rd.demo.THRESHOLD:
            continue
        # Same 7x7 median lift as the demonstration, using this capture's intrinsics.
        ij = np.rint(pose[:, :2]).astype(int)
        if np.any(ij < 3) or np.any(ij >= [637, 357]):
            continue
        patches = [aligned[v - 3 : v + 4, u - 3 : u + 4] for u, v in ij]
        if min(np.isfinite(a).sum() for a in patches) < 12:
            continue
        zs = np.array([np.median(a[np.isfinite(a)]) for a in patches])
        if np.any((zs < 0.43) | (zs > 0.735)):
            continue
        xy = cv2.undistortPoints(pose[:, :2].astype(float)[:, None], K, D).reshape(
            -1, 2
        )
        pairs.append(np.c_[xy, np.ones(2)] * zs[:, None])
        scores.append(pose[:, 2])
        clouds.append(points[::8])
        valid_frames.append(frame)
    if len(pairs) < 10:
        raise ValueError("可用双肩帧不足 10 帧，请检查遮挡或观察区域")
    pairs = np.stack(pairs)
    pair = np.median(pairs, axis=0)
    scatter = np.linalg.norm(pairs - pair, axis=2)
    if np.percentile(scatter, 90) > 0.012:
        raise ValueError("肩点不稳定，请固定假人后重采")
    base = apply(bc, pair)
    pose = shoulder_pose(base, up)
    cloud = apply(bc, clouds[len(clouds) // 2])
    cloud = cloud[np.linalg.norm(cloud - base[1], axis=1) < 0.22]
    return dict(
        T_base_shoulder=pose,
        T_base_camera=bc,
        shoulders_base_m=base,
        scatter_p90_mm=np.percentile(scatter, 90) * 1000,
        count=len(pairs),
        score=np.median(scores, axis=0),
        observation_q=joint,
        cloud=cloud,
        image=images[valid_frames[len(pairs) // 2]],
        frame_index=valid_frames[len(pairs) // 2],
        K=K,
        D=D,
    )


def plot_pose_overlay(located_path):
    """Display RTMPose on the RGB frame retained by locate(), including JSON replay."""
    source = Path(located_path)
    with np.load(source) as data:
        if "source_target_json" in data:
            record = json.loads(Path(str(data["source_target_json"])).read_text(encoding="utf-8"))
            source = Path(record.get("source_located") or "")
    if not source.is_file():
        print("缺少原始定位记录，跳过骨骼照片。")
        return
    with np.load(source) as data:
        if not {"image", "frame_index", "inputs"}.issubset(data.files):
            print("定位记录缺少原始帧信息，跳过骨骼照片。")
            return
        image, index = data["image"], int(data["frame_index"])
        snapshot = Path(str(data["inputs"][1]))
    _plot_rgb_frame(snapshot, image, index, "历史定位")


def plot_snapshot_overlay(snapshot):
    """Preview a newly captured frame before any 3D localization checks."""
    with np.load(snapshot) as frames:
        rgb = frames["color"]
        index = len(rgb) // 2
        _plot_rgb_frame(Path(snapshot), rgb[index], index, "本次采集")


def _plot_rgb_frame(snapshot, image, index, source):
    import matplotlib.pyplot as plt

    print(f"{source} · {snapshot.name}", flush=True)
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    ax.imshow(image[:, :, ::-1])
    ax.set_axis_off()
    title = f"{source}  ·  RGB 帧索引 {index}"
    try:
        from scripts import track_massage_rgbd as rd

        with np.load(snapshot) as frames:
            box = rd.bust_box(np.median(frames["depth_m"], axis=0))
        if box is None:
            raise ValueError("深度图中未找到假人区域")
        center, scale = box
        affine = np.c_[np.eye(2) / scale, [96, 128] - center / scale]
        net = cv2.dnn.readNetFromONNX(str(rd.demo.MODEL))
        pose = rd.demo.detect(net, image, affine, center, scale)
    except Exception as exc:
        # Optional 2D inference must not prevent RGB inspection or 3D validation.
        print(f"骨骼预览不可用，显示原始照片。原因：{exc}")
        ax.set_title(title + "  ·  原始照片", fontfamily="Noto Sans CJK SC")
        plt.show()
        return
    xy = pose[:, :2]
    valid = (np.isfinite(pose).all(axis=1) & (pose[:, 2] >= rd.demo.THRESHOLD)
             & (xy >= 0).all(axis=1) & (xy < image.shape[1::-1]).all(axis=1))
    label = "单帧双肩识别" if valid[5:7].all() else "单帧双肩未完整识别"
    ax.set_title(f"{title}  ·  {label}", fontfamily="Noto Sans CJK SC")
    edges = [(0,1), (0,2), (1,2), (1,3), (2,4), (3,5), (4,6),
             (5,7), (7,9), (6,8), (8,10), (5,11), (6,12), (11,12),
             (11,13), (13,15), (12,14), (14,16), (5,6)]
    for a, b in edges:
        if valid[a] and valid[b]:
            shoulder = (a, b) == (5, 6)
            ax.plot(*xy[[a,b]].T, color="#102237", lw=6 if shoulder else 4)
            ax.plot(*xy[[a,b]].T, color="#ffcd36" if shoulder else "#47ddff",
                    lw=3.6 if shoulder else 2)
    ax.scatter(*xy[valid].T, s=38, color="#47ddff", edgecolors="#102237", zorder=3)
    plt.show()


def shoulder_image(snapshot, calibration):
    """Draw the same multi-frame 3D shoulder estimate used for relocation."""
    from matplotlib.figure import Figure

    loc = locate(snapshot, calibration)
    pair = loc["shoulders_base_m"]
    camera = apply(np.linalg.inv(loc["T_base_camera"]), pair)
    uv = project(camera, loc["K"], loc["D"])
    fig = Figure(figsize=(8, 4.5), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(loc["image"][:, :, ::-1])
    ax.set_axis_off()
    ax.plot(*uv.T, color="#142536", lw=4)
    ax.plot(*uv.T, color="#ffcc50", lw=2)
    for point, name, color, dx in zip(
        uv, ("参照肩", "目标肩"), ("#ffcc50", "#00eac2"), (-34, 34)
    ):
        ax.scatter(*point, s=78, color=color, edgecolor="white", linewidth=1.4, zorder=3)
        ax.annotate(name, point, xytext=(dx, -29), textcoords="offset points",
                    color=color, ha="center", fontfamily="Noto Sans CJK SC", fontsize=11,
                    bbox=dict(boxstyle="round,pad=.35", fc="#112132", ec="none", alpha=.95),
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.6, shrinkB=6))
    path = Path(snapshot).with_suffix(".shoulders.png")
    fig.savefig(path, dpi=120)
    print(f"RGB 帧索引 {loc['frame_index']}，有效双肩帧 {loc['count']}，肩点离散 P90 {loc['scatter_p90_mm']:.1f} mm")
    print("目标肩在基座系的 XYZ (mm)", (pair[1]*1000).round(1))
    return path


def targets(plan, pose):
    source = np.eye(4)
    source[:3, 3] = plan["shoulder_in_base_m"]
    delta = check_SE3(pose) @ np.linalg.inv(source)
    robot = RM65Kinematics("RM65-B")
    return delta, np.stack([delta @ robot.forward(q[:6]) for q in plan["q_rad"]])


def elbow_angles(tcp):
    # Spherical wrist centre, lengths from the RM65-B MDH configuration.
    cfg = json.loads(
        (
            Path(__file__).resolve().parents[1] / "robot_arm/configs/rm65.json"
        ).read_text()
    )
    a, b = cfg["a_m"][2], cfg["d_1_to_5_m"][3]
    centre = tcp[:, :3, 3] - cfg["model_variants"]["RM65-B"] * tcp[:, :3, 2]
    d = np.linalg.norm(centre - [0, 0, cfg["d_1_to_5_m"][0]], axis=1)
    cos = (d * d - a * a - b * b) / (2 * a * b)
    if np.any(abs(cos) > 1 + 1e-9):
        raise ValueError("目标超出 RM65 臂展")
    return np.arccos(np.clip(cos, -1, 1))


def relocate(plan, location):
    """Solve only the RM65 flange pose for a single, constant left transform."""
    robot = RM65Kinematics("RM65-B")
    limits = robot.joint_limits
    q = np.asarray(plan["q_rad"])
    if q.ndim != 2 or q.shape[1] != 22 or len(q) < 6 or not np.isfinite(q).all():
        raise ValueError("需要有效的22轴运动基元")
    pose = location["T_base_shoulder"]
    delta, goals = targets(plan, pose)
    angles = elbow_angles(goals)
    if angles.max() > limits[2, 1] + 1e-8:
        raise ValueError(
            f"第3轴所需最大角度 {np.degrees(angles.max()):.2f}° 超限，停止规划。调整假人位置后重新采集。"
        )
    obs = location["observation_q"]

    def solve(goal, guess):
        def residual(a):
            tf = robot.forward(a)
            return np.r_[
                tf[:3, 3] - goal[:3, 3],
                0.2 * Rotation.from_matrix(tf[:3, :3] @ goal[:3, :3].T).as_rotvec(),
            ]

        sol = least_squares(residual, guess, bounds=limits.T, max_nfev=90, gtol=1e-11)
        return sol.x if np.linalg.norm(sol.fun) < 1e-6 else None

    # Search shoulder, elbow and wrist branches once. Warm start within a branch.
    seeds = [q[0, :6], obs]
    wc = goals[0, :3, 3] - 0.144 * goals[0, :3, 2]
    for side in [1, -1]:
        for sign in [-1, 1]:
            for flip in [-1, 1]:
                seeds.append(
                    [
                        np.arctan2(side * wc[1], side * wc[0]),
                        side * sign * 0.9,
                        sign * angles[0],
                        0.0,
                        flip * 1.4,
                        obs[5],
                    ]
                )
    initial = []
    for seed in seeds:
        a = solve(goals[0], np.clip(seed, *limits.T))
        if a is None:
            continue
        for wrap in [-2 * np.pi, 0.0, 2 * np.pi]:
            v = a.copy()
            v[5] += wrap
            if limits[5, 0] <= v[5] <= limits[5, 1] and not any(
                np.linalg.norm(v - p) < 1e-4 for p in initial
            ):
                initial.append(v)
    # Include the equivalent wrist-flipped branch before choosing a start.
    for a in initial.copy():
        t = a.copy()
        t[3] = a[3] - np.copysign(np.pi, a[3])
        t[4] *= -1
        for turn in [-np.pi, np.pi]:
            t[5] = a[5] + turn
            if (
                np.all(t >= limits[:, 0])
                and np.all(t <= limits[:, 1])
                and np.allclose(robot.forward(t), goals[0], atol=1e-6)
            ):
                initial.append(t.copy())
    for start in sorted(initial, key=lambda v: np.linalg.norm(v - obs)):
        arm = [start]
        for goal in goals[1:]:
            nxt = solve(goal, arm[-1])
            if nxt is None or np.max(abs(nxt - arm[-1])) > 0.2:
                break
            arm.append(nxt)
        if len(arm) == len(q) and np.max(abs(arm[-1] - start)) <= 0.2:
            break
    else:
        raise ValueError(
            "整周期没有连续可达的 RM65 逆解，请重新定位。未修改原手型或目标。"
        )
    shifted = q.copy()
    shifted[:, :6] = arm
    np.testing.assert_array_equal(shifted[:, 6:], q[:, 6:])
    achieved = np.stack([robot.forward(a) for a in arm])
    return dict(
        q_rad=shifted,
        period=plan["period"],
        phase=plan["phase"],
        T_base_shoulder=pose,
        T_delta=delta,
        goal_flange=goals,
        hand_base_m=apply(pose, plan["gaia_shoulder_m"]),
        fk_error_mm=np.linalg.norm(achieved[:, :3, 3] - goals[:, :3, 3], axis=1) * 1000,
        fk_error_deg=np.degrees(
            Rotation.from_matrix(
                achieved[:, :3, :3] @ goals[:, :3, :3].transpose(0, 2, 1)
            ).magnitude()
        ),
    )


def save_cycle(motion_path, snapshot, calibration, folder):
    from datetime import datetime

    def digest(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    files = [Path(f).resolve() for f in (motion_path, snapshot, calibration)]
    hashes = [digest(f) for f in files]
    loc = locate(snapshot, calibration)
    with np.load(motion_path) as plan:
        cycle = relocate(plan, loc)
    if hashes != [digest(f) for f in files]:
        raise ValueError("定位数据在计算过程中变化，请重试")
    folder = Path(folder) / datetime.now().strftime("located_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path = folder / "located_motion.npz"
    np.savez_compressed(
        path,
        **cycle,
        inputs=[str(f) for f in files],
        input_sha=hashes,
        **{k: v for k, v in loc.items() if k not in cycle},
    )
    return path


def preview(path):
    import matplotlib.pyplot as plt

    with np.load(path) as data:
        inv = np.linalg.inv(data["T_base_camera"])
        fig = plt.figure(figsize=(14, 6), layout="constrained")
        ax = fig.add_subplot(121)
        ax.imshow(data["image"][:, :, ::-1])
        pair = data["shoulders_base_m"]
        ax.plot(
            *project(apply(inv, pair), data["K"], data["D"]).T, "o-", color="orange"
        )
        paths = data["hand_base_m"][:, 4::4]
        pixels = project(apply(inv, paths), data["K"], data["D"])
        for i in range(5):
            ax.plot(*pixels[:, i].T, color="cyan", lw=2)
        ax.set_title("RGB-D / shoulders and projected fingertip paths")
        ax.axis("off")
        ax = fig.add_subplot(122, projection="3d")
        cloud = data["cloud"] * 1000
        ax.scatter(*cloud.T, s=1, c=cloud[:, 2], cmap="viridis", alpha=0.32)
        ax.plot(*(pair * 1000).T, "o-", color="orange")
        hand = data["hand_base_m"] * 1000
        for i in range(5):
            ax.plot(*hand[0, [0, *range(1 + i * 4, 5 + i * 4)]].T, color="tab:red")
            ax.plot(*hand[:, 4 + 4 * i].T, color="black", lw=2)
        ax.set(
            xlabel="Base X (mm)",
            ylabel="Y (mm)",
            zlabel="Z (mm)",
            title="First pose / five paths",
        )
        ax.set_aspect("equal")
        from scipy.spatial import cKDTree

        print(
            "五指末端到可见点云最近距离中位数 (mm)",
            np.median(cKDTree(cloud).query(paths * 1000)[0], axis=0).round(2),
        )
        print(
            "有效帧",
            int(data["count"]),
            "肩点离散 P90 (mm)",
            round(float(data["scatter_p90_mm"]), 2),
        )
        print("基座系双肩 (mm)", (pair * 1000).round(1))
        print(
            "全周期 FK 最大误差 (mm, °)",
            data["fk_error_mm"].max(),
            data["fk_error_deg"].max(),
        )
        print(
            "首帧与观察姿态之差 (°)",
            np.degrees(data["q_rad"][0, :6] - data["observation_q"]).round(1),
        )
        fig.savefig(Path(path).with_name("preview.png"), dpi=120)
        plt.show()


def _demo_rigid1_pose(mocap_path, seqs, rigid_name="Rigid1"):
    needed = set(int(s) for s in seqs)
    positions = []
    quats = []
    with Path(mocap_path).open() as source:
        for line in source:
            rec = json.loads(line)
            if rec.get("sequence") not in needed:
                continue
            rb = next(
                (b for b in rec["data"].get("rigid_bodies", []) if b.get("name") == rigid_name),
                None,
            )
            if rb and rb.get("is_tracked"):
                positions.append([rb["x"], rb["y"], rb["z"]])
                quats.append([rb["qx"], rb["qy"], rb["qz"], rb["qw"]])
    if not positions:
        raise ValueError(f"示教动捕记录中未找到已跟踪的 {rigid_name}")
    pos_m = np.median(positions, axis=0) * 0.001
    q_arr = np.asarray(quats, float)
    ref = q_arr[0]
    q_arr = np.where((q_arr @ ref)[:, None] < 0, -q_arr, q_arr)
    q_mean = q_arr.mean(axis=0)
    q_mean /= np.linalg.norm(q_mean)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(q_mean).as_matrix()
    pose[:3, 3] = pos_m
    return check_SE3(pose)


def _default_rigid1_bridge_path(calibration_path=None):
    if calibration_path is not None:
        return Path(calibration_path).parent / "localization" / "rigid1_bridge.json"
    return Path(__file__).resolve().parents[2] / "workflow/output/rm65_gaia/massage/20261214/localization/rigid1_bridge.json"


def _load_rigid1_bridge(calibration_path=None, bridge_path=None):
    path = Path(bridge_path) if bridge_path is not None else _default_rigid1_bridge_path(calibration_path)
    if not path.is_file():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    return check_SE3(rec["T_new_to_old"])


def _demo_rigid1_local_markers(mocap_path, rigid_name="Rigid1", radius_mm=50.0, max_frames=30):
    """Extract median 3-marker coordinates (m) in the Dec 14 Rigid1 local frame."""
    locals_list = []
    with Path(mocap_path).open() as f:
        for line in f:
            frame = json.loads(line)
            rbs = [
                rb for rb in frame["data"].get("rigid_bodies", [])
                if rb.get("name") == rigid_name and rb.get("is_tracked")
            ]
            if not rbs:
                continue
            rb = rbs[0]
            pos = np.array([rb["x"], rb["y"], rb["z"]], float)
            R = Rotation.from_quat([rb["qx"], rb["qy"], rb["qz"], rb["qw"]]).as_matrix()
            pts = [
                np.array([m["x"], m["y"], m["z"]], float)
                for m in frame["data"].get("markers", [])
                if np.linalg.norm(np.array([m["x"], m["y"], m["z"]], float) - pos) < radius_mm
            ]
            if len(pts) == 3:
                loc = (np.asarray(pts) - pos) @ R
                order = np.argsort(np.linalg.norm(loc, axis=1))
                locals_list.append(loc[order])
                if len(locals_list) >= max_frames:
                    break
    if len(locals_list) < 5:
        raise ValueError(f"示教记录中未找到足够的 {rigid_name} 3 反光球帧（仅 {len(locals_list)} 帧）")
    return np.median(np.stack(locals_list), axis=0) * 0.001


def _solve_3marker_bridge(old_local_m, new_local_m, max_rms_mm=2.5):
    """Solve exact SO(3) T_new_to_old mapping p_new = R @ p_old + t across all 3! marker permutations."""
    from itertools import permutations

    old_m = np.asarray(old_local_m, float)
    new_m = np.asarray(new_local_m, float)
    if old_m.shape != (3, 3) or new_m.shape != (3, 3):
        raise ValueError("需要恰好 3 个反光球坐标")
    c_old = old_m.mean(axis=0)
    c_new = new_m.mean(axis=0)
    A = old_m - c_old
    results = []
    for perm in permutations(range(3)):
        B = new_m[list(perm)] - c_new
        H = A.T @ B
        U, _, Vt = np.linalg.svd(H)
        d = np.linalg.det(Vt.T @ U.T)
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = c_new - R @ c_old
        pred = (old_m @ R.T) + t
        rms_mm = float(np.sqrt(np.mean(np.sum((pred - new_m[list(perm)]) ** 2, axis=1)))) * 1000.0
        results.append((rms_mm, R, t, perm))
    results.sort(key=lambda item: item[0])
    best_rms, best_R, best_t, best_perm = results[0]
    second_rms = results[1][0]
    if best_rms > max_rms_mm:
        raise ValueError(
            f"3 反光球刚体配准残差过大：{best_rms:.2f} mm > {max_rms_mm:.2f} mm（请确认假人上的 3 个反光球未挪动）"
        )
    if second_rms - best_rms < 1.5:
        raise ValueError(f"3 反光球三角形近似对称，匹配不唯一（最优 {best_rms:.2f} mm，次优 {second_rms:.2f} mm）")
    T = np.eye(4)
    T[:3, :3] = best_R
    T[:3, 3] = best_t
    return check_SE3(T), best_rms, second_rms, best_perm


def calibrate_rigid1_bridge(
    calibration_path=None,
    *,
    mocap_host="169.254.51.77",
    mocap_port=6868,
    rigid_name="Rigid1",
    wait=5.0,
    samples=10,
    radius_mm=50.0,
    max_rms_mm=2.5,
    bridge_path=None,
):
    """Recover exact transform T_new_to_old from recreated Rigid1 to Dec 14 Rigid1 using the 3 unmoved markers."""
    from contextlib import ExitStack
    from datetime import datetime
    import time
    from .primitive import DATA
    from scripts.view_rm65_mocap_live import CAPTURE_PYTHON, DeviceReader, fresh_payload

    old_local_m = _demo_rigid1_local_markers(DATA / "mocap_raw.jsonl", rigid_name=rigid_name, radius_mm=radius_mm)

    live_locals = []
    with ExitStack() as stack:
        reader = stack.enter_context(
            DeviceReader(
                str(CAPTURE_PYTHON),
                "mocap-scene",
                ["--mocap-host", mocap_host, "--mocap-port", str(mocap_port)],
            )
        )
        deadline = time.monotonic() + float(wait)
        while time.monotonic() < deadline and len(live_locals) < int(samples):
            payload = fresh_payload(reader.latest, time.monotonic(), 0.25)
            if payload is not None:
                cand = next(
                    (
                        b for b in payload.get("rigid_bodies", [])
                        if b.get("name") == rigid_name and b.get("is_tracked")
                    ),
                    None,
                )
                if cand is not None:
                    pos = np.array([cand["x"], cand["y"], cand["z"]], float)
                    R = Rotation.from_quat([cand["qx"], cand["qy"], cand["qz"], cand["qw"]]).as_matrix()
                    pts = [
                        np.array(m[1:4], float)
                        for m in payload.get("markers", [])
                        if np.linalg.norm(np.array(m[1:4], float) - pos) < radius_mm
                    ]
                    if len(pts) == 3:
                        loc = (np.asarray(pts) - pos) @ R
                        order = np.argsort(np.linalg.norm(loc, axis=1))
                        live_locals.append(loc[order])
            time.sleep(0.03)
    if len(live_locals) < 3:
        raise RuntimeError(
            f"实时动捕 {wait:g} s 内未采到足够的 {rigid_name} 3 反光球帧（仅 {len(live_locals)} 帧）"
        )
    new_local_m = np.median(np.stack(live_locals), axis=0) * 0.001
    T_new_to_old, rms_mm, second_rms_mm, perm = _solve_3marker_bridge(
        old_local_m, new_local_m, max_rms_mm=max_rms_mm
    )
    rot_deg = float(np.degrees(Rotation.from_matrix(T_new_to_old[:3, :3]).magnitude()))
    trans_mm = T_new_to_old[:3, 3] * 1000.0
    out_path = Path(bridge_path) if bridge_path is not None else _default_rigid1_bridge_path(calibration_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        saved_at=datetime.now().isoformat(timespec="seconds"),
        rigid_name=rigid_name,
        units="m",
        T_new_to_old=T_new_to_old.tolist(),
        rms_mm=rms_mm,
        second_best_rms_mm=second_rms_mm,
        rot_diff_deg=rot_deg,
        trans_diff_mm=trans_mm.tolist(),
        old_local_markers_m=old_local_m.tolist(),
        new_local_markers_m=new_local_m.tolist(),
    )
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"已恢复 {rigid_name} 新→旧坐标系桥接变换：{out_path}\n"
        f"  3 球配准 RMS = {rms_mm:.3f} mm（次优 {second_rms_mm:.2f} mm）| "
        f"平移修正 {np.round(trans_mm, 2).tolist()} mm | 旋转修正 {rot_deg:.2f}°",
        flush=True,
    )
    return out_path, record


def read_live_rigid1_pose(
    mocap_host="169.254.51.77",
    mocap_port=6868,
    rigid_name="Rigid1",
    wait=5.0,
    *,
    calibration_path=None,
    bridge_path=None,
    apply_bridge=True,
):
    """Read live rigid body pose (m, Y-up mocap frame) from mocap stream."""
    from contextlib import ExitStack
    import time
    from scripts.view_rm65_mocap_live import CAPTURE_PYTHON, DeviceReader, fresh_payload

    with ExitStack() as stack:
        reader = stack.enter_context(
            DeviceReader(
                str(CAPTURE_PYTHON),
                "mocap-scene",
                ["--mocap-host", mocap_host, "--mocap-port", str(mocap_port)],
            )
        )
        deadline = time.monotonic() + float(wait)
        rb = None
        while time.monotonic() < deadline:
            payload = fresh_payload(reader.latest, time.monotonic(), 0.25)
            if payload is not None:
                cand = next(
                    (
                        b
                        for b in payload.get("rigid_bodies", [])
                        if b.get("name") == rigid_name and b.get("is_tracked")
                    ),
                    None,
                )
                if cand is not None:
                    rb = cand
                    break
            time.sleep(0.02)
        if rb is None:
            raise RuntimeError(
                f"实时动捕 {wait:g} s 内未跟踪到 {rigid_name}（状态：{reader.status(time.monotonic())}）"
            )
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(
            [rb["qx"], rb["qy"], rb["qz"], rb["qw"]]
        ).as_matrix()
        pose[:3, 3] = np.array([rb["x"], rb["y"], rb["z"]], float) * 0.001
        if apply_bridge:
            T_bridge = _load_rigid1_bridge(calibration_path=calibration_path, bridge_path=bridge_path)
            if T_bridge is not None:
                pose = pose @ T_bridge
        return check_SE3(pose)


def save_target_json(
    json_path,
    located_path,
    calibration_path,
    *,
    read_live_rigid1=True,
    mocap_host="169.254.51.77",
    mocap_port=6868,
    rigid_name="Rigid1",
):
    """Save shoulder pose (Base frame) and Rigid1 pose to a JSON file for reuse."""
    from datetime import datetime
    from .primitive import DATA, TRACKS

    cfg = json.loads(Path(calibration_path).read_text())
    T_mocap_base = check_SE3(cfg["T_mocap_base"])
    T_base_mocap = np.linalg.inv(T_mocap_base)

    with np.load(located_path) as loc:
        shoulders_base_m = np.asarray(loc["shoulders_base_m"], float)
        T_base_shoulder = check_SE3(loc["T_base_shoulder"])
        obs_q = np.asarray(loc["observation_q"], float)
        inputs = [str(x) for x in loc["inputs"]] if "inputs" in loc else []

    rigid1_live = False
    rigid1_bridge_applied = False
    T_mocap_rigid1 = None
    if read_live_rigid1:
        try:
            T_bridge = _load_rigid1_bridge(calibration_path=calibration_path)
            T_mocap_rigid1 = read_live_rigid1_pose(
                mocap_host=mocap_host,
                mocap_port=mocap_port,
                rigid_name=rigid_name,
                calibration_path=calibration_path,
            )
            rigid1_live = True
            rigid1_bridge_applied = T_bridge is not None
        except Exception as exc:
            print(f"提示：实时读取 {rigid_name} 失败（{exc}），改用示教记录中的 {rigid_name} 位姿。", flush=True)

    if T_mocap_rigid1 is None:
        mocap_file = DATA / "mocap_raw.jsonl"
        if mocap_file.is_file() and TRACKS.is_file():
            with np.load(TRACKS) as tr:
                seqs = tr["mocap_sequence"]
            T_mocap_rigid1 = _demo_rigid1_pose(mocap_file, seqs, rigid_name=rigid_name)

    T_base_rigid1 = (T_base_mocap @ T_mocap_rigid1) if T_mocap_rigid1 is not None else None
    record = dict(
        saved_at=datetime.now().isoformat(timespec="seconds"),
        units="m",
        source_located=str(Path(located_path).resolve()),
        source_snapshot=inputs[1] if len(inputs) > 1 else None,
        shoulders_base_m=shoulders_base_m.tolist(),
        T_base_shoulder=T_base_shoulder.tolist(),
        observation_q_rad=obs_q.tolist(),
        rigid_name=rigid_name,
        rigid1_live=rigid1_live,
        rigid1_bridge_applied=rigid1_bridge_applied,
        T_mocap_rigid1=None if T_mocap_rigid1 is None else T_mocap_rigid1.tolist(),
        T_base_rigid1=None if T_base_rigid1 is None else T_base_rigid1.tolist(),
    )
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已保存双肩与 {rigid_name} 位姿到 {json_path}（Rigid1 实时={rigid1_live}）", flush=True)
    return json_path


def save_cycle_from_json(motion_path, json_path, folder):
    """Relocate motion primitive directly using saved shoulder pose JSON (no camera/mocap)."""
    from datetime import datetime

    rec = json.loads(Path(json_path).read_text(encoding="utf-8"))
    loc = dict(
        T_base_shoulder=check_SE3(rec["T_base_shoulder"]),
        shoulders_base_m=np.asarray(rec["shoulders_base_m"], float),
        observation_q=np.asarray(rec["observation_q_rad"], float),
    )
    with np.load(motion_path) as plan:
        cycle = relocate(plan, loc)

    folder = Path(folder) / datetime.now().strftime("located_json_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    path = folder / "located_motion.npz"
    extra = {}
    if rec.get("T_base_rigid1") is not None:
        extra["T_base_rigid1"] = np.asarray(rec["T_base_rigid1"], float)
    if rec.get("T_mocap_rigid1") is not None:
        extra["T_mocap_rigid1"] = np.asarray(rec["T_mocap_rigid1"], float)
    np.savez_compressed(
        path,
        **cycle,
        shoulders_base_m=loc["shoulders_base_m"],
        observation_q=loc["observation_q"],
        source_target_json=str(Path(json_path).resolve()),
        **extra,
    )
    print(f"已从 JSON 迁移运动基元：{path}", flush=True)
    print("目标肩在基座系 XYZ (mm)：", np.round(loc["shoulders_base_m"][1] * 1000, 1).tolist())
    print("全周期 FK 最大误差 (mm, °)：", round(float(cycle["fk_error_mm"].max()), 4), round(float(cycle["fk_error_deg"].max()), 4))
    return path


def build_task_frame(normal_base, shoulder_x_base):
    """Construct right-handed R_base_task = [x_tan, y_tan, n_hat] in Base frame."""
    z = np.asarray(normal_base, float)
    z_norm = float(np.linalg.norm(z))
    if not np.isfinite(z).all() or z_norm < 1e-9:
        raise ValueError("肩面法向无效")
    z = z / z_norm

    ref_x = np.asarray(shoulder_x_base, float)
    x = ref_x - float(ref_x @ z) * z
    x_norm = float(np.linalg.norm(x))
    if not np.isfinite(x).all() or x_norm < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = fallback - float(fallback @ z) * z
        x_norm = float(np.linalg.norm(x))
    x = x / x_norm
    y = np.cross(z, x)
    y /= float(np.linalg.norm(y))
    return np.column_stack((x, y, z))


def estimate_shoulder_normal(
    cloud_base,
    center_base,
    T_base_shoulder,
    *,
    ref_point_base=None,
    radius_m=0.05,
    min_points=30,
    max_flatness=0.15,
    max_tilt_deg=45.0,
):
    """Estimate outward shoulder surface normal via local PCA around planned contact patch."""
    T_sh = check_SE3(T_base_shoulder)
    fallback = T_sh[:3, 2] / float(np.linalg.norm(T_sh[:3, 2]))
    center = np.asarray(center_base, float).reshape(3)

    if cloud_base is None or len(cloud_base) == 0:
        return fallback, dict(
            used_cloud=False,
            reason="no_cloud",
            surface_point_base=center.copy(),
            local_cloud_base=np.zeros((0, 3)),
            n_local_points=0,
            flatness=float("nan"),
            tilt_deg=0.0,
        )

    pts = np.asarray(cloud_base, float)
    valid = np.isfinite(pts).all(axis=1)
    pts = pts[valid]
    if len(pts) < min_points:
        return fallback, dict(
            used_cloud=False,
            reason="too_few_cloud_points",
            surface_point_base=center.copy(),
            local_cloud_base=np.zeros((0, 3)),
            n_local_points=len(pts),
            flatness=float("nan"),
            tilt_deg=0.0,
        )

    nearest_idx = int(np.argmin(np.linalg.norm(pts - center, axis=1)))
    surf_pt = pts[nearest_idx].copy()
    local = pts[np.linalg.norm(pts - surf_pt, axis=1) <= float(radius_m)]
    if len(local) < min_points:
        return fallback, dict(
            used_cloud=False,
            reason="too_few_local_points",
            surface_point_base=surf_pt,
            local_cloud_base=local,
            n_local_points=len(local),
            flatness=float("nan"),
            tilt_deg=0.0,
        )

    med = np.median(local, axis=0)
    dist = np.linalg.norm(local - med, axis=1)
    inliers = local[dist <= np.percentile(dist, 90)]
    if len(inliers) < max(10, min_points // 2):
        inliers = local

    q = inliers - inliers.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(q.T @ q)
    eig_sum = float(eigvals.sum())
    flatness = float(eigvals[0] / max(eig_sum, 1e-12))
    if flatness > max_flatness:
        return fallback, dict(
            used_cloud=False,
            reason="high_curvature_or_noise",
            surface_point_base=surf_pt,
            local_cloud_base=inliers,
            n_local_points=len(inliers),
            flatness=flatness,
            tilt_deg=0.0,
        )

    n = eigvecs[:, 0].copy()
    if ref_point_base is not None:
        outward_ref = np.asarray(ref_point_base, float).reshape(3) - inliers.mean(axis=0)
        if float(np.linalg.norm(outward_ref)) < 1e-4:
            outward_ref = fallback
    else:
        outward_ref = fallback
    if float(n @ outward_ref) < 0.0:
        n = -n
    n /= float(np.linalg.norm(n))

    tilt_deg = float(np.degrees(np.arccos(np.clip(float(n @ fallback), -1.0, 1.0))))
    if tilt_deg > float(max_tilt_deg):
        return fallback, dict(
            used_cloud=False,
            reason="tilt_exceeds_limit",
            surface_point_base=surf_pt,
            local_cloud_base=inliers,
            n_local_points=len(inliers),
            flatness=flatness,
            tilt_deg=tilt_deg,
        )
    return n, dict(
        used_cloud=True,
        reason="pca_ok",
        surface_point_base=surf_pt,
        local_cloud_base=inliers,
        n_local_points=len(inliers),
        flatness=flatness,
        tilt_deg=tilt_deg,
    )


def estimate_surface_frame(located_path, *, radius_m=0.05, max_tilt_deg=45.0):
    """Estimate shoulder contact normal & task frame R_base_task from located_motion.npz."""
    located_path = Path(located_path)
    with np.load(located_path) as d:
        T_sh = check_SE3(d["T_base_shoulder"])
        shoulders = np.asarray(d["shoulders_base_m"], float)
        hand = np.asarray(d["hand_base_m"], float) if "hand_base_m" in d else None
        cloud = np.asarray(d["cloud"], float) if "cloud" in d else None
        T_cam = check_SE3(d["T_base_camera"]) if "T_base_camera" in d else None
        src_json = str(d["source_target_json"]) if "source_target_json" in d else None

    # If located_motion was created from saved_target_pose.json, recover original shoulder cloud if available.
    if cloud is None and src_json and Path(src_json).is_file():
        rec = json.loads(Path(src_json).read_text(encoding="utf-8"))
        orig_loc = rec.get("source_located")
        if orig_loc and Path(orig_loc).is_file():
            with np.load(orig_loc) as orig:
                if "cloud" in orig:
                    cloud = np.asarray(orig["cloud"], float)
                if T_cam is None and "T_base_camera" in orig:
                    T_cam = check_SE3(orig["T_base_camera"])

    if hand is not None and hand.ndim == 3 and hand.shape[1] >= 21:
        tips_center = hand[:, 4::4].mean(axis=(0, 1))
        wrist_center = hand[:, 0].mean(axis=0)
    else:
        tips_center = shoulders[1].copy()
        wrist_center = (
            T_cam[:3, 3].copy() if T_cam is not None else shoulders[1] + T_sh[:3, 2] * 0.2
        )

    normal, info = estimate_shoulder_normal(
        cloud,
        tips_center,
        T_sh,
        ref_point_base=wrist_center,
        radius_m=radius_m,
        max_tilt_deg=max_tilt_deg,
    )
    shoulder_x = shoulders[1] - shoulders[0]
    R_task = build_task_frame(normal, shoulder_x)
    return dict(
        normal_base=normal,
        R_base_task=R_task,
        T_base_shoulder=T_sh,
        shoulders_base_m=shoulders,
        tips_center_base=tips_center,
        wrist_center_base=wrist_center,
        cloud_base=cloud,
        hand_base_m=hand,
        **info,
    )


def plot_surface_frame(frame_info, *, arrow_mm=70.0):
    """Visualize shoulder point cloud, retargeted hand, and estimated task frame (normal + tangents)."""
    import matplotlib.pyplot as plt

    cloud = frame_info.get("cloud_base")
    local = frame_info.get("local_cloud_base")
    sh_mm = np.asarray(frame_info["shoulders_base_m"], float) * 1000.0
    surf_mm = np.asarray(frame_info["surface_point_base"], float) * 1000.0
    tips_mm = np.asarray(frame_info["tips_center_base"], float) * 1000.0
    hand = frame_info.get("hand_base_m")
    R_task = np.asarray(frame_info["R_base_task"], float)
    normal = np.asarray(frame_info["normal_base"], float)

    fig = plt.figure(figsize=(12, 5.5), layout="constrained")
    ax3d = fig.add_subplot(121, projection="3d")
    if cloud is not None and len(cloud):
        c_mm = cloud[:: max(1, len(cloud) // 2500)] * 1000.0
        ax3d.scatter(*c_mm.T, s=2, c="#9ca3af", alpha=0.35, label="肩部点云")
    if local is not None and len(local):
        ax3d.scatter(*(local * 1000.0).T, s=10, c="#06b6d4", alpha=0.75, label="PCA 局部面片 (50 mm)")
    ax3d.plot(*sh_mm.T, "o-", color="darkorange", lw=2.5, ms=6, label="双肩骨骼线")
    if hand is not None and len(hand):
        pts0 = hand[0] * 1000.0
        for f in range(5):
            chain = pts0[[0, *range(1 + 4 * f, 5 + 4 * f)]]
            ax3d.plot(chain[:, 0], chain[:, 1], chain[:, 2], color="#dc2626", lw=1.8,
                      label="规划五指 (Phase 0)" if f == 0 else None)
    ax3d.scatter(*tips_mm, color="#dc2626", s=50, marker="*", label="五指尖中心")
    ax3d.quiver(*surf_mm, *(normal * arrow_mm), color="#16a34a", lw=3.0, label="外法向 n̂ (Z_task)")
    ax3d.quiver(*surf_mm, *(R_task[:, 0] * arrow_mm * 0.7), color="#2563eb", lw=2.0, label="切向 X_task")
    ax3d.quiver(*surf_mm, *(R_task[:, 1] * arrow_mm * 0.7), color="#9333ea", lw=2.0, label="切向 Y_task")
    src_txt = "点云 PCA" if frame_info["used_cloud"] else f"回退肩系+Z ({frame_info['reason']})"
    ax3d.set(xlabel="Base X (mm)", ylabel="Base Y (mm)", zlabel="Base Z (mm)",
             title=f"肩面任务坐标系 ({src_txt}, 倾角 {frame_info['tilt_deg']:.1f}°)")
    ax3d.legend(fontsize=8)
    pts_all = [sh_mm, surf_mm[None], (surf_mm + normal * arrow_mm)[None]]
    if hand is not None and len(hand):
        pts_all.append(hand[0] * 1000.0)
    span = np.ptp(np.vstack(pts_all), axis=0)
    ax3d.set_box_aspect(np.maximum(span, 20.0))

    # YZ side projection to clearly inspect slope & normal perpendicularity
    ax_yz = fig.add_subplot(122)
    if cloud is not None and len(cloud):
        c_mm = cloud[:: max(1, len(cloud) // 2500)] * 1000.0
        ax_yz.scatter(c_mm[:, 1], c_mm[:, 2], s=3, c="#9ca3af", alpha=0.35, label="肩部点云")
    if local is not None and len(local):
        l_mm = local * 1000.0
        ax_yz.scatter(l_mm[:, 1], l_mm[:, 2], s=12, c="#06b6d4", alpha=0.8, label="PCA 局部面片")
    ax_yz.plot(sh_mm[:, 1], sh_mm[:, 2], "o-", color="darkorange", lw=2.2, label="双肩线")
    ax_yz.arrow(surf_mm[1], surf_mm[2], normal[1] * arrow_mm, normal[2] * arrow_mm,
                head_width=6, color="#16a34a", lw=2.5, length_includes_head=True, label="外法向 n̂")
    ax_yz.set(xlabel="Base Y (mm)", ylabel="Base Z (mm)", title="YZ 侧视图（检查法向垂直度）")
    ax_yz.axis("equal")
    ax_yz.grid(alpha=0.25)
    ax_yz.legend(fontsize=8)
    plt.show()
    return fig


def compare_rigid1_shoulder(
    primitive_path,
    calibration_path,
    *,
    located_path=None,
    target_json=None,
    use_demo_shoulder=False,
    read_live_rigid1=False,
    mocap_host="169.254.51.77",
    mocap_port=6868,
    rigid_name="Rigid1",
    phase_idx=0,
    plot=True,
):
    """Compare mocap hand skeleton localized by Rigid1 vs by RGB-D shoulder line in RM65 Base frame."""
    import matplotlib.pyplot as plt
    from .primitive import DATA, TRACKS
    from .skill import template

    cfg = json.loads(Path(calibration_path).read_text())
    T_mocap_base = check_SE3(cfg["T_mocap_base"])
    T_base_mocap = np.linalg.inv(T_mocap_base)
    T_mocap_cam = check_SE3(cfg["T_mocap_camera"])
    up_base = T_mocap_base[1, :3]

    with np.load(primitive_path) as prim:
        pts_sh = np.asarray(prim["points_shoulder_m"], float)
        peaks = np.asarray(prim["peaks"], float)
        period = float(prim["period"])
        samples = len(pts_sh)
        src_t = np.asarray(prim["source_time_s"], float)

    with np.load(TRACKS) as tr:
        t_all = tr["rgb_s"]
        use = (t_all >= src_t[0] - 1e-6) & (t_all <= src_t[-1] + 1e-6)
        t = t_all[use]
        hand_zup = tr["hand_z_up_m"][use]
        sh_cam = tr["shoulders_camera_m"][use]
        seqs = tr["mocap_sequence"][use]

    # 1. Mocap hand in Y-up mocap frame -> Base via Rigid1 (live or demo stationary)
    hand_mocap = hand_zup[:, :, [0, 2, 1]] * [1.0, 1.0, -1.0]
    mocap_file = DATA / "mocap_raw.jsonl"
    T_mocap_rigid_demo = _demo_rigid1_pose(mocap_file, seqs, rigid_name=rigid_name)
    if read_live_rigid1:
        T_mocap_rigid_now = read_live_rigid1_pose(
            mocap_host=mocap_host,
            mocap_port=mocap_port,
            rigid_name=rigid_name,
            calibration_path=calibration_path,
        )
        T_base_rigid_now = T_base_mocap @ T_mocap_rigid_now
        rigid_label = f"Rigid1 实时定位 ({rigid_name})"
    elif target_json is not None and Path(target_json).is_file():
        rec = json.loads(Path(target_json).read_text(encoding="utf-8"))
        T_bridge = (
            _load_rigid1_bridge(calibration_path=calibration_path)
            if rec.get("rigid1_live") and not rec.get("rigid1_bridge_applied")
            else None
        )
        if rec.get("T_base_rigid1") is not None:
            T_base_rigid_now = check_SE3(rec["T_base_rigid1"])
            if T_bridge is not None:
                T_base_rigid_now = check_SE3(T_base_rigid_now @ T_bridge)
            rigid_label = f"Rigid1 JSON 位姿 ({rigid_name})"
        elif rec.get("T_mocap_rigid1") is not None:
            T_mocap_rigid_now = check_SE3(rec["T_mocap_rigid1"])
            if T_bridge is not None:
                T_mocap_rigid_now = check_SE3(T_mocap_rigid_now @ T_bridge)
            T_base_rigid_now = T_base_mocap @ T_mocap_rigid_now
            rigid_label = f"Rigid1 JSON 位姿 ({rigid_name})"
        else:
            T_base_rigid_now = T_base_mocap @ T_mocap_rigid_demo
            rigid_label = f"Rigid1 示教原位 ({rigid_name})"
    else:
        T_base_rigid_now = T_base_mocap @ T_mocap_rigid_demo
        rigid_label = f"Rigid1 示教原位 ({rigid_name})"

    T_base_from_demo_mocap = T_base_rigid_now @ np.linalg.inv(T_mocap_rigid_demo)
    hand_base_all = apply(T_base_from_demo_mocap, hand_mocap)
    hand_rigid_base = np.delete(template(t, hand_base_all, peaks, samples), 17, axis=1)

    # 2. Shoulder-localized hand in Base frame
    sh_mocap_demo = sh_cam @ T_mocap_cam[:3, :3].T + T_mocap_cam[:3, 3]
    sh_base_demo = apply(T_base_mocap, np.median(sh_mocap_demo, axis=0))
    resolved_located = None
    if located_path is not None:
        lp = Path(located_path)
        if lp.is_dir() and (lp / "located_motion.npz").is_file():
            located_path = lp / "located_motion.npz"
    if use_demo_shoulder:
        shoulders_base = sh_base_demo
        T_base_sh = shoulder_pose(shoulders_base, up_base)
        sh_label = "肩部骨骼定位 (示教同帧)"
    elif located_path is not None and Path(located_path).is_file():
        resolved_located = Path(located_path)
        with np.load(resolved_located) as loc:
            shoulders_base = np.asarray(loc["shoulders_base_m"], float)
            T_base_sh = check_SE3(loc["T_base_shoulder"])
        sh_label = f"肩部骨骼定位 ({resolved_located.parent.name})"
    elif target_json is not None and Path(target_json).is_file():
        rec = json.loads(Path(target_json).read_text(encoding="utf-8"))
        shoulders_base = np.asarray(rec["shoulders_base_m"], float)
        T_base_sh = (
            check_SE3(rec["T_base_shoulder"])
            if rec.get("T_base_shoulder") is not None
            else shoulder_pose(shoulders_base, up_base)
        )
        sh_label = f"肩部骨骼 JSON ({Path(target_json).name})"
        src_loc = rec.get("source_located")
        if src_loc and Path(src_loc).is_file():
            resolved_located = Path(src_loc)
    else:
        candidates = sorted(
            (Path(calibration_path).parent / "localization").glob(
                "located_*/located_motion.npz"
            )
        )
        if candidates:
            resolved_located = candidates[-1]
            with np.load(resolved_located) as loc:
                shoulders_base = np.asarray(loc["shoulders_base_m"], float)
                T_base_sh = check_SE3(loc["T_base_shoulder"])
            sh_label = f"肩部骨骼定位 ({resolved_located.parent.name})"
        else:
            shoulders_base = sh_base_demo
            T_base_sh = shoulder_pose(shoulders_base, up_base)
            sh_label = "肩部骨骼定位 (示教同帧)"

    hand_shoulder_base = apply(T_base_sh, pts_sh)

    gaia_shoulder_base = None
    gaia_label = None
    if resolved_located is not None and resolved_located.is_file():
        with np.load(resolved_located) as loc:
            if "q_rad" in loc:
                q_loc = np.asarray(loc["q_rad"], float)
                from .physics import FINGERS, Shoulder, scene
                model, kin, _ = scene(Shoulder.fit(np.array([8.0, 3.0])))
                wrist_id = model.body("right_base_link").id
                link_ids = [[model.body(f"right_{f}_link_{j}").id for j in (2, 3, 4)] for f in FINGERS]
                gaia_pts = np.empty((len(q_loc), 21, 3), dtype=float)
                for pts, q in zip(gaia_pts, q_loc):
                    st = kin.evaluate(q)
                    pts[0] = kin.data.xpos[wrist_id]
                    bones = pts[1:].reshape(5, 4, 3)
                    bones[:, :3] = kin.data.xpos[link_ids]
                    bones[:, 3] = st["tips"]
                if len(gaia_pts) == samples:
                    gaia_shoulder_base = gaia_pts
                else:
                    idx_g = np.linspace(0, len(gaia_pts) - 1, samples).round().astype(int)
                    gaia_shoulder_base = gaia_pts[idx_g]
                gaia_label = f"GaiaHand 重定向 ({resolved_located.parent.name})"

    # 3. Quantitative metrics (mm)
    diff_mm = (hand_shoulder_base - hand_rigid_base) * 1000.0
    norm_mm = np.linalg.norm(diff_mm, axis=-1)  # (N, 21)
    tips_mm = norm_mm[:, 4::4]  # (N, 5) thumb..little
    wrist_mm = norm_mm[:, 0]
    sh_demo_pose = shoulder_pose(sh_base_demo, up_base)
    rot_diff_deg = float(
        np.degrees(
            Rotation.from_matrix(
                T_base_sh[:3, :3] @ sh_demo_pose[:3, :3].T
            ).magnitude()
        )
    )
    print(f"对比对象：{rigid_label}  vs  {sh_label}")
    print(f"全周期 21 点平均三维偏差: {norm_mm.mean():.2f} mm | 最大偏差: {norm_mm.max():.2f} mm")
    print(f"肩部定位 − Rigid1 定位 平均 XYZ 差 (mm): {np.round(diff_mm.mean((0, 1)), 2)}")
    print(f"手腕平均偏差: {wrist_mm.mean():.2f} mm | 肩部朝向相对示教偏角: {rot_diff_deg:.2f}°")
    print("五指末端平均偏差 (mm) [拇, 食, 中, 无名, 小]:", np.round(tips_mm.mean(0), 2))
    print("五指末端最大偏差 (mm) [拇, 食, 中, 无名, 小]:", np.round(tips_mm.max(0), 2))

    if plot:
        k = int(phase_idx) % samples
        r_mm = hand_rigid_base * 1000.0
        s_mm = hand_shoulder_base * 1000.0
        sh_mm = shoulders_base * 1000.0
        r1_mm = T_base_rigid_now[:3, 3] * 1000.0

        def draw_hand(ax, pts21, color, label, is_3d=False, dims=(0, 1)):
            for f in range(5):
                chain = pts21[[0, *range(1 + 4 * f, 5 + 4 * f)]]
                kw = dict(color=color, lw=2.0, marker="o", ms=3.5, label=label if f == 0 else None)
                if is_3d:
                    ax.plot(chain[:, 0], chain[:, 1], chain[:, 2], **kw)
                else:
                    ax.plot(chain[:, dims[0]], chain[:, dims[1]], **kw)

        fig = plt.figure(figsize=(13, 9), layout="constrained")
        ax3d = fig.add_subplot(221, projection="3d")
        draw_hand(ax3d, r_mm[k], "#1f77b4", rigid_label, is_3d=True)
        draw_hand(ax3d, s_mm[k], "#d62728", sh_label, is_3d=True)
        ax3d.plot(*r_mm[:, 4].T, "--", color="#1f77b4", alpha=0.6, lw=1.2, label="Rigid1 拇指轨迹")
        ax3d.plot(*s_mm[:, 4].T, "--", color="#d62728", alpha=0.6, lw=1.2, label="肩部定位 拇指轨迹")
        ax3d.plot(*sh_mm.T, "o-", color="darkorange", lw=2.5, ms=6, label="双肩骨骼线")
        ax3d.scatter(*r1_mm, color="green", s=45, marker="^", label=f"{rigid_name} 原点")
        ax3d.set(xlabel="Base X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title=f"3D 手骨骼对比 (Phase {k})")
        ax3d.legend(fontsize=8)
        all_pts = np.vstack([r_mm[k], s_mm[k], sh_mm])
        ax3d.set_box_aspect(np.maximum(np.ptp(all_pts, axis=0), 1.0))

        ax_xy = fig.add_subplot(222)
        draw_hand(ax_xy, r_mm[k], "#1f77b4", rigid_label, dims=(0, 1))
        draw_hand(ax_xy, s_mm[k], "#d62728", sh_label, dims=(0, 1))
        ax_xy.plot(sh_mm[:, 0], sh_mm[:, 1], "o-", color="darkorange", lw=2.2, label="双肩线")
        ax_xy.set(xlabel="Base X (mm)", ylabel="Base Y (mm)", title="XY 俯视图对比")
        ax_xy.axis("equal")
        ax_xy.grid(alpha=0.25)
        ax_xy.legend(fontsize=8)

        ax_xz = fig.add_subplot(223)
        draw_hand(ax_xz, r_mm[k], "#1f77b4", rigid_label, dims=(0, 2))
        draw_hand(ax_xz, s_mm[k], "#d62728", sh_label, dims=(0, 2))
        ax_xz.plot(sh_mm[:, 0], sh_mm[:, 2], "o-", color="darkorange", lw=2.2, label="双肩线")
        ax_xz.set(xlabel="Base X (mm)", ylabel="Base Z (mm)", title="XZ 侧视图对比")
        ax_xz.axis("equal")
        ax_xz.grid(alpha=0.25)
        ax_xz.legend(fontsize=8)

        ax_err = fig.add_subplot(224)
        for i, name in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
            ax_err.plot(np.arange(samples), tips_mm[:, i], lw=1.8, label=name)
        ax_err.set(
            xlabel="Phase index",
            ylabel="Tip difference (mm)",
            title="五指末端位置偏差（肩部定位 vs Rigid1）",
        )
        ax_err.grid(alpha=0.25)
        ax_err.legend(ncol=3, fontsize=8)
        plt.show()

    return dict(
        hand_rigid_base_m=hand_rigid_base,
        hand_shoulder_base_m=hand_shoulder_base,
        gaia_shoulder_base_m=gaia_shoulder_base,
        shoulders_base_m=shoulders_base,
        period=period,
        rigid_label=rigid_label,
        sh_label=sh_label,
        gaia_label=gaia_label,
        diff_mm=diff_mm,
        norm_mm=norm_mm,
        tips_mean_mm=tips_mm.mean(0),
        tips_max_mm=tips_mm.max(0),
        rot_diff_deg=rot_diff_deg,
    )


if __name__ == "__main__":
    import argparse
    from modules.offline_grasp.compare_view import show_hands

    parser = argparse.ArgumentParser(description="Interactive 3D animation: Rigid1 vs Shoulder hand skeleton")
    parser.add_argument("primitive", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--located", type=Path, default=None)
    parser.add_argument("--target-json", type=Path, default=None)
    parser.add_argument("--use-demo-shoulder", action="store_true")
    parser.add_argument("--read-live-rigid1", action="store_true")
    parser.add_argument("--no-rigid1", action="store_true", help="隐藏 Rigid1，仅对比肩部骨骼定位与 GaiaHand 重定向")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--slowdown", type=float, default=2.0)
    parser.add_argument("--paused", action="store_true")
    args = parser.parse_args()

    res = compare_rigid1_shoulder(
        args.primitive,
        args.calibration,
        located_path=args.located,
        target_json=args.target_json,
        use_demo_shoulder=args.use_demo_shoulder,
        read_live_rigid1=(False if args.no_rigid1 else args.read_live_rigid1),
        plot=False,
    )
    h_rigid = res["hand_rigid_base_m"] * 1000.0
    h_sh = res["hand_shoulder_base_m"] * 1000.0
    h_gaia = res["gaia_shoulder_base_m"] * 1000.0 if res.get("gaia_shoulder_base_m") is not None else None
    n = len(h_sh)
    idx = np.arange(n * args.repeats + 1)
    t = idx * res["period"] * args.slowdown / n
    if args.no_rigid1:
        second = h_gaia if h_gaia is not None else h_sh
        second_label = res.get("gaia_label") or res["sh_label"]
        show_hands(
            t,
            h_sh[idx % n],
            second[idx % n],
            fps=1.0 / (t[1] - t[0]),
            paused=args.paused,
            human_label=res["sh_label"],
            robot_label=second_label,
            title_prefix="Base 系 · 肩部骨骼定位 vs GaiaHand 重定向",
            shoulder_line_mm=res["shoulders_base_m"] * 1000.0,
        )
    else:
        show_hands(
            t,
            h_rigid[idx % n],
            h_sh[idx % n],
            fps=1.0 / (t[1] - t[0]),
            paused=args.paused,
            human_label=res["rigid_label"],
            robot_label=res["sh_label"],
            extra_hand_pts=h_gaia[idx % n] if h_gaia is not None else None,
            extra_hand_label=res.get("gaia_label"),
            title_prefix="Base 系 · Rigid1 vs 肩部骨骼 vs GaiaHand",
            shoulder_line_mm=res["shoulders_base_m"] * 1000.0,
        )
