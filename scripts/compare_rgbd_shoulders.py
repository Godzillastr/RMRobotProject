"""Offline shoulder localization and rigid tracking benchmark on the Dec 12 RGB-D clip."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import cv2
import numpy as np
import open3d as o
import evaluate_shoulder_rgbd as e

OUT = e.out / "rgbd"
OUT.mkdir(exist_ok=True)
FRAMES = np.r_[np.arange(120, 210, 3), e.a[:, 0].astype(int)]


# All methods use the same calibration and original depth-to-color z buffer.
def frames(indices):
    cap = cv2.VideoCapture(str(e.D / "color.avi"))
    prev = -2
    for i in indices:
        if i - prev > 30 or prev < 0:
            cap.set(1, int(i))
        else:
            for _ in range(i - prev - 1):
                cap.grab()
        ok, im = cap.read()
        if not ok:
            raise RuntimeError(i)
        yield i, im, e.align(i)
        prev = i
    cap.release()


def depth_roi(dep):
    # Single subject at the recorded working distance. Reject the distal table.
    mask = cv2.morphologyEx(
        ((dep > 0.32) & (dep < 0.62)).astype("uint8"),
        cv2.MORPH_CLOSE,
        np.ones((5, 5), "uint8"),
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return None
    k = 1 + stats[1:, 4].argmax()
    if stats[k, 4] < 5000:
        return None
    return stats[k, :4]


def pose(net, im, dep):
    rect = depth_roi(dep)
    if rect is None:
        return np.full((2, 6), np.nan)
    x, y, w, h = rect
    centre = np.array([x + w / 2, y + h / 2])
    scale = max(w / 192, h / 256) * 1.25
    M = np.c_[np.eye(2) / scale, [96, 128] - centre / scale]
    roi = cv2.warpAffine(im, M, (192, 256))
    norm = (roi[:, :, ::-1].astype("f") - [123.675, 116.28, 103.53]) / [
        58.395,
        57.12,
        57.375,
    ]
    net.setInput(norm.transpose(2, 0, 1)[None].astype("f"))
    sx, sy = sorted(
        net.forward(net.getUnconnectedOutLayersNames()), key=lambda a: a.shape[-1]
    )
    xy = np.column_stack([sx[0].argmax(1), sy[0].argmax(1)])[5:7] * 0.5
    uv = (xy - [96, 128]) * scale + centre
    conf = np.minimum(sx[0].max(1), sy[0].max(1))[5:7]
    return np.c_[uv, conf, e.lift(uv, dep)]


def infer():
    net = cv2.dnn.readNetFromONNX(str(OUT / "rtmpose-m.onnx"))
    cv2.setNumThreads(2)
    vals = []
    for i, im, d in frames(FRAMES):
        vals.append(pose(net, im, d))
        if len(vals) % 100 == 0:
            print(i, vals[-1][:, :3], flush=True)
    np.savez(OUT / "pose.npz", frames=FRAMES, rtm=vals)
    print(
        "warmup, massage medians",
        np.nanmedian(vals[:30], 0),
        np.nanmedian(vals[30:], 0),
    )


# Rectify a fixed 256x288 crop at half resolution. Remove sticker pixels from
# BOTH frames. Its measured centre stays independent of the new fitting algorithms.
Y, X = np.mgrid[48:336:2, 76:332:2]
K2 = o.camera.PinholeCameraIntrinsic(
    128, 144, e.K[0, 0] / 2, e.K[1, 1] / 2, (e.K[0, 2] - 76) / 2, (e.K[1, 2] - 48) / 2
)
MAP = cv2.initUndistortRectifyMap(e.K, e.dist, None, e.K, (640, 360), cv2.CV_32FC1)
MAP = tuple(a[Y, X] for a in MAP)
VALID = ~((X >= 140) & (X <= 194) & (Y >= 225) & (Y <= 277))


def inputs(g, d):
    im = cv2.remap(g, *MAP, cv2.INTER_LINEAR)
    dep = cv2.remap(d.astype("f"), *MAP, cv2.INTER_NEAREST)
    # Include the rigid cap & selected torso area. Suppress moving forearms.
    mask = VALID & (dep > 0.32) & (dep < 0.62) & ((Y < 220) | ((X < 191) & (Y < 310)))
    im[~VALID] = 127
    dep[~mask] = 0
    return o.geometry.RGBDImage.create_from_color_and_depth(
        o.geometry.Image(im), o.geometry.Image(dep), depth_scale=1.0, depth_trunc=0.62
    )


def cloud(rgbd):
    return o.geometry.PointCloud.create_from_rgbd_image(rgbd, K2).voxel_down_sample(
        0.006
    )


def track():
    from preview_shoulder_d import probes

    pts = np.vstack([probes, e.test_point])
    ref = inputs(e.ref, e.dep0)
    base = cloud(ref)
    reg = o.pipelines.registration
    od = o.pipelines.odometry
    opt = od.OdometryOption(o.utility.IntVector([6, 4, 3]), 0.022, 0.31, 0.63)
    pose_logs = []
    for i, im, d in frames(FRAMES[30:]):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        raw = e.transform(g, d)
        results = [
            pts @ raw[0] + raw[1] if raw is not None else np.full_like(pts, np.nan)
        ]
        target = inputs(g, d)
        pc = cloud(target)
        pc.estimate_normals(o.geometry.KDTreeSearchParamHybrid(radius=0.021, max_nn=18))
        icp = reg.registration_icp(
            base,
            pc,
            0.015,
            np.eye(4),
            reg.TransformationEstimationPointToPlane(reg.TukeyLoss(0.008)),
            reg.ICPConvergenceCriteria(max_iteration=12),
        )
        ok, hybrid, _ = od.compute_rgbd_odometry(
            ref, target, K2, np.eye(4), od.RGBDOdometryJacobianFromHybridTerm(), opt
        )
        for valid, T in [(icp.fitness > 0.45, icp.transformation), (ok, hybrid)]:
            pred = pts @ T[:3, :3].T + T[:3, 3]
            if not valid or np.max(np.linalg.norm(pred - pts, axis=1)) > 0.04:
                pred[:] = np.nan
            results.append(pred)
        pose_logs.append(results)
        if len(pose_logs) % 100 == 0:
            print(i, flush=True)
    np.savez(OUT / "tracking.npz", frames=FRAMES[30:], xyz=pose_logs, ref=pts)


def comparison():
    a = np.loadtxt(e.out / "tracks.csv", delimiter=",", skiprows=1)
    rt = np.load(OUT / "pose.npz")
    tracker = np.load(OUT / "tracking.npz")
    assert np.array_equal(rt["frames"][30:], a[:, 0]) and np.array_equal(
        tracker["frames"], a[:, 0]
    )
    xyz = tracker["xyz"]
    pix = e.project(xyz.reshape(-1, 3)).reshape(*xyz.shape[:-1], 2)
    errors = np.linalg.norm(pix[:, :, 2] - a[:, None, -2:], axis=-1)
    methods = ["D+", "ICP", "Hybrid"]
    report = {}
    panels = {}
    for key, uv, points in [
        ("MediaPipe", a[:, 2:6].reshape(-1, 2, 2), a[:, 6:12].reshape(-1, 2, 3)),
        ("RTMPose", rt["rtm"][30:, :, :2], rt["rtm"][30:, :, 3:]),
    ] + [(m, pix[:, j, :2], xyz[:, j, :2]) for j, m in enumerate(methods)]:
        valid = np.isfinite(points).all((1, 2))
        panels[key] = uv
        change = np.linalg.norm(np.diff(points, axis=0), axis=-1) * 1000
        report[key] = dict(
            usable=int(valid.sum()),
            step_p95_mm=np.nanpercentile(change, 95, axis=0).round(3).tolist(),
        )
        if key in methods:
            err = errors[:, methods.index(key)]
            report[key]["marker_median_p95_px"] = (
                np.nanpercentile(err, [50, 95]).round(3).tolist()
            )
        else:
            horiz = uv[:, 0, 0] - uv[:, 1, 0]
            report[key]["reversed_vs_majority"] = int(
                np.sum(horiz * np.nanmedian(horiz) < 0)
            )
    # Reconstruct the same ICP transforms from three non-collinear predicted 3D points.
    # No observed marker location enters this calculation.
    tr = np.load(OUT / "tracking.npz")
    uv = np.median(np.load(OUT / "pose.npz")["rtm"][:30, :, :2], axis=0)
    init = e.lift(uv, e.dep0)
    fused = []
    for p in tr["xyz"][:, 1]:
        if np.isfinite(p).all():
            R, t = e.rigid(tr["ref"], p)
            fused.append(init @ R + t)
        else:
            fused.append(np.full_like(init, np.nan))
    fused = np.array(fused)
    panels["RTM+ICP"] = e.project(fused.reshape(-1, 3)).reshape(-1, 2, 2)
    np.savez(
        OUT / "rtm_icp.npz", frames=a[:, 0], xyz=fused, uv=panels["RTM+ICP"], initial=uv
    )
    report["RTM+ICP"] = dict(
        usable=int(np.isfinite(fused).all((1, 2)).sum()),
        step_p95_mm=np.nanpercentile(
            np.linalg.norm(np.diff(fused, axis=0), axis=-1) * 1000, 95, axis=0
        )
        .round(3)
        .tolist(),
    )
    report["fixed_median_p95_px"] = np.percentile(
        np.linalg.norm(a[:, -2:] - e.mark0, axis=1), [50, 95]
    ).tolist()
    print(json.dumps(report, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    fields = ["frame", "rgb_s"]
    fields.extend(
        f"{name}_{axis}" for name in panels for axis in ("u0", "v0", "u1", "v1")
    )
    fields.extend(f"{name}_marker_px" for name in methods)
    fields.extend(f"rtm_icp_{k}_m" for k in ("x0", "y0", "z0", "x1", "y1", "z1"))
    np.savetxt(
        OUT / "tracks.csv",
        np.column_stack(
            [
                a[:, :2],
                *[x.reshape(len(a), 4) for x in panels.values()],
                errors,
                fused.reshape(len(a), 6),
            ]
        ),
        delimiter=",",
        header=",".join(fields),
        comments="",
        fmt="%.5f",
    )
    return a, panels, pix, errors


def render():
    from PIL import Image, ImageDraw, ImageFont
    import subprocess

    a, panels, pix, errors = comparison()
    im = Image.new("RGB", (1344, 864), "#0c1c27")
    draw = ImageDraw.Draw(im)

    def label(x, y, s, size, color="#ecf5fd"):
        font = ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2
        )
        draw.text((x, y), s, font=font, fill=color)

    label(18, 8, "肩部定位与跟踪    /    DaBai RGB-D", 26)
    label(615, 13, "圆点为肩部候选位置，遮挡时跟踪结果为模型预测", 19, "#99c9d7")
    names = ["MediaPipe", "RTMPose", "RTM+ICP", "D+", "ICP", "Hybrid"]
    labels = [
        "MediaPipe + 深度反投影",
        "深度前景 + RTMPose-M",
        "RTMPose-M 初始点 + ICP",
        "D+   光流 + 三维拟合",
        "Open3D   点到面 ICP",
        "Open3D   RGB-D 联合配准",
    ]
    for j, title in enumerate(labels):
        label(
            18 + 448 * (j % 3),
            54 + 381 * (j // 3),
            title,
            21,
            "#70e8c5" if j in (2, 4) else "#e5f1f5",
        )
    label(
        18,
        819,
        "下排共用初始肩面点    /    黄圈为背部标记，白十字为预测，数字为像素误差",
        19,
        "#b9d6df",
    )
    base = np.array(im)[:, :, ::-1].copy()

    def pt(uv):
        return tuple(np.rint((uv - [72, 127]) * 1.6).astype(int))

    cap = cv2.VideoCapture(str(e.D / "color.avi"))
    cap.set(1, int(a[0, 0]))
    rate = (len(a) - 1) / (a[-1, 1] - a[0, 1])
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1344x864",
        "-r",
        str(rate),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "six_views.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for i, row in enumerate(a):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(i)
            canvas = base.copy()
            for j, key in enumerate(names):
                crop = cv2.resize(frame[127:337, 72:342], (432, 336))
                points = panels[key][i]
                if np.isfinite(points).all():
                    for p in points:
                        cv2.circle(crop, pt(p), 11, (25, 32, 31), 5, cv2.LINE_AA)
                        cv2.circle(crop, pt(p), 11, (183, 240, 45), 3, cv2.LINE_AA)
                        cv2.circle(crop, pt(p), 2, (183, 240, 45), -1)
                else:
                    cv2.putText(crop, "N/A", (12, 42), 0, 0.7, (65, 60, 255), 2)
                if j >= 3:
                    cv2.circle(crop, pt(row[-2:]), 8, (0, 180, 255), 2, cv2.LINE_AA)
                    if np.isfinite(errors[i, j - 3]):
                        cv2.drawMarker(
                            crop,
                            pt(pix[i, j - 3, 2]),
                            (255, 255, 255),
                            cv2.MARKER_CROSS,
                            14,
                            2,
                        )
                    cv2.rectangle(crop, (0, 0), (114, 34), (38, 29, 16), -1)
                    cv2.putText(
                        crop,
                        f"{errors[i, j - 3]:.2f} px",
                        (9, 23),
                        0,
                        0.61,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                x = 8 + j % 3 * 448
                y = 91 + j // 3 * 381
                canvas[y : y + 336, x : x + 432] = crop
            cv2.putText(
                canvas,
                f"{row[1]:.2f} s",
                (1180, 38),
                0,
                0.79,
                (216, 243, 250),
                2,
                cv2.LINE_AA,
            )
            if i in (0, 250, 468):
                cv2.imwrite(str(OUT / f"preview_{i}.jpg"), canvas)
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("encoder failed")
    cap.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "step", choices=["infer", "track", "render", "all"], default="all", nargs="?"
    )
    step = cli.parse_args().step
    for fn in [infer, track, render]:
        if step in (fn.__name__, "all"):
            fn()
