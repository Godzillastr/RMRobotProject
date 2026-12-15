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


def read_live_rigid1_pose(
    mocap_host="169.254.51.77", mocap_port=6868, rigid_name="Rigid1", wait=5.0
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
    T_mocap_rigid1 = None
    if read_live_rigid1:
        try:
            T_mocap_rigid1 = read_live_rigid1_pose(
                mocap_host=mocap_host, mocap_port=mocap_port, rigid_name=rigid_name
            )
            rigid1_live = True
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
            mocap_host=mocap_host, mocap_port=mocap_port, rigid_name=rigid_name
        )
        T_base_rigid_now = T_base_mocap @ T_mocap_rigid_now
        rigid_label = f"Rigid1 实时定位 ({rigid_name})"
    elif target_json is not None and Path(target_json).is_file():
        rec = json.loads(Path(target_json).read_text(encoding="utf-8"))
        if rec.get("T_base_rigid1") is not None:
            T_base_rigid_now = check_SE3(rec["T_base_rigid1"])
            rigid_label = f"Rigid1 JSON 位姿 ({rigid_name})"
        elif rec.get("T_mocap_rigid1") is not None:
            T_mocap_rigid_now = check_SE3(rec["T_mocap_rigid1"])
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
    if use_demo_shoulder:
        shoulders_base = sh_base_demo
        T_base_sh = shoulder_pose(shoulders_base, up_base)
        sh_label = "肩部骨骼定位 (示教同帧)"
    elif located_path is not None and Path(located_path).is_file():
        with np.load(located_path) as loc:
            shoulders_base = np.asarray(loc["shoulders_base_m"], float)
            T_base_sh = check_SE3(loc["T_base_shoulder"])
        sh_label = f"肩部骨骼定位 ({Path(located_path).parent.name})"
    elif target_json is not None and Path(target_json).is_file():
        rec = json.loads(Path(target_json).read_text(encoding="utf-8"))
        shoulders_base = np.asarray(rec["shoulders_base_m"], float)
        T_base_sh = (
            check_SE3(rec["T_base_shoulder"])
            if rec.get("T_base_shoulder") is not None
            else shoulder_pose(shoulders_base, up_base)
        )
        sh_label = f"肩部骨骼 JSON ({Path(target_json).name})"
    else:
        candidates = sorted(
            (Path(calibration_path).parent / "localization").glob(
                "located_*/located_motion.npz"
            )
        )
        if candidates:
            with np.load(candidates[-1]) as loc:
                shoulders_base = np.asarray(loc["shoulders_base_m"], float)
                T_base_sh = check_SE3(loc["T_base_shoulder"])
            sh_label = f"肩部骨骼定位 ({candidates[-1].parent.name})"
        else:
            shoulders_base = sh_base_demo
            T_base_sh = shoulder_pose(shoulders_base, up_base)
            sh_label = "肩部骨骼定位 (示教同帧)"

    hand_shoulder_base = apply(T_base_sh, pts_sh)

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
        shoulders_base_m=shoulders_base,
        period=period,
        rigid_label=rigid_label,
        sh_label=sh_label,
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
        read_live_rigid1=args.read_live_rigid1,
        plot=False,
    )
    h_rigid = res["hand_rigid_base_m"] * 1000.0
    h_sh = res["hand_shoulder_base_m"] * 1000.0
    n = len(h_rigid)
    idx = np.arange(n * args.repeats + 1)
    t = idx * res["period"] * args.slowdown / n
    show_hands(
        t,
        h_rigid[idx % n],
        h_sh[idx % n],
        fps=1.0 / (t[1] - t[0]),
        paused=args.paused,
        human_label=res["rigid_label"],
        robot_label=res["sh_label"],
        title_prefix="Base 系 · Rigid1 vs 肩部骨骼定位",
        shoulder_line_mm=res["shoulders_base_m"] * 1000.0,
    )
