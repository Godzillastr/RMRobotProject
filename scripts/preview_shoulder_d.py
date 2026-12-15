"""Offline replay of D and a recording-specific alternative seed on the bust."""

import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import evaluate_shoulder_rgbd as e

folder = e.out / "shoulder_video"
folder.mkdir(exist_ok=True)
times = np.array([int(r["color_monotonic_ns"]) for r in e.rows])
times = (times - times[0]) * 1e-9


def silhouette():
    binary = ((e.dep0 > 0.32) & (e.dep0 < 0.62)).astype("uint8")
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
    _, lab = cv2.connectedComponents(binary)
    label = lab[tuple(e.seed[1].round().astype(int)[::-1])]
    if not label:
        raise ValueError("missing bust")
    y, x = np.where(lab == label)
    lower = x[y > y.min() + 0.70 * np.ptp(y)]
    left, right = np.percentile(lower, [2, 98])
    uv = []
    for alpha in [0.16, 0.84]:
        col = round(left + (right - left) * alpha)
        upper = [
            np.where(
                (lab[:, u] == label)
                & (np.arange(len(lab)) > y.min() + 0.55 * np.ptp(y))
            )[0][0]
            for u in range(col - 4, col + 5)
        ]
        uv.append([col, np.median(upper) + 0.115 * (right - left)])
    return e.lift(np.array(uv), e.dep0)


probes = silhouette()
print("D+ seeds", e.project(probes), probes, flush=True)
if not np.isfinite(probes).all():
    raise ValueError("Invalid initial surface depth")
image = Image.new("RGB", (1280, 720), "#101d29")
draw = ImageDraw.Draw(image)


def label(x, y, s, size=22, color="#edf4f6"):
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2
    )
    draw.text((x, y), s, font=font, fill=color)


label(26, 12, "D   /   MediaPipe 初始肩点 + RGB-D 跟踪", 25)
label(658, 12, "D+   /   深度轮廓估计肩区 + 同一跟踪器", 25)
label(26, 55, "橙色为原始肩点，白色小点为拟合内点", 19, "#ffc679")
label(658, 55, "青色为肩面候选点，虚线圈表示疑似遮挡或深度缺失", 19, "#6de7da")
label(26, 619, "背部独立验证点", 20)
label(26, 656, "黄圈为实测位置，白十字为预测位置", 18, "#bbcad6")
label(658, 619, "刚性半身假人   /   局部放大", 20)
label(658, 656, "候选点按画面左右排列，不代表肩关节中心或穴位", 18, "#bbcad6")
base = np.array(image)[:, :, ::-1].copy()


def point(p):
    return tuple(np.rint((p - [22, 45]) * 2).astype(int))


def ring(im, p, color, hidden):
    center = point(p)
    for start in range(0, 360, 45 if hidden else 360):
        stop = start + (26 if hidden else 360)
        for col, w in [((20, 29, 34), 6), (color, 3)]:
            cv2.ellipse(im, center, (16, 16), 0, start, stop, col, w, cv2.LINE_AA)
    if not hidden:
        cv2.circle(im, center, 4, color, -1, cv2.LINE_AA)


def preview(i, frame, dep):
    canvas = base.copy()
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fitted = e.transform(g, dep)
    crop = cv2.resize(frame[45:301, 22:332], (620, 512), interpolation=cv2.INTER_LINEAR)
    lhs, rhs = crop.copy(), crop.copy()
    values = np.full(18, np.nan)
    if fitted is not None:
        R, t, hits = fitted
        original = e.project(e.anchor @ R + t)
        new = probes @ R + t
        uv = e.project(new)
        observed = e.lift(uv, dep)
        hidden = (~np.isfinite(observed[:, 2])) | (observed[:, 2] < new[:, 2] - 0.018)
        for h in hits:
            cv2.circle(lhs, point(h), 2, (240, 245, 245), -1, cv2.LINE_AA)
        for p in original:
            ring(lhs, p, (40, 159, 255), False)
        for p, hide in zip(uv, hidden):
            ring(rhs, p, (182, 243, 28), hide)
        pred = e.project(e.test_point @ R + t)[0]
        yy, xx = np.where(g[238:262, 154:179] < 70)
        err = np.nan
        if 5 <= len(xx) <= 65:
            measured = np.array([xx.mean() + 154, yy.mean() + 238])
            cv2.circle(rhs, point(measured), 11, (25, 210, 255), 2, cv2.LINE_AA)
            err = np.linalg.norm(measured - pred)
        cv2.drawMarker(
            rhs, point(pred), (255, 255, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA
        )
        values = np.r_[
            original.ravel(), uv.ravel(), new.ravel(), hidden, len(hits), err
        ]
        info = f"{len(hits)} / {len(e.features)}  inliers"
    else:
        info = "NO FIT"
    canvas[93:605, 14:634] = lhs
    canvas[93:605, 646:1266] = rhs
    for x, text in [(405, f"{times[i]:05.2f} s"), (1015, info)]:
        cv2.putText(
            canvas,
            text,
            (x, 645),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (212, 238, 240),
            1,
            cv2.LINE_AA,
        )
    return canvas, values


def main():
    video = cv2.VideoCapture(str(e.D / "color.avi"))
    table = []
    overview = np.searchsorted(times, np.arange(0, times[-1], 0.2))
    starts = e.a[:, 0].astype(int)
    outputs = [
        ("full", overview, 5),
        ("massage", starts, len(starts) / (times[starts[-1] + 1] - times[starts[0]])),
    ]
    writers = []
    for name, indices, rate in outputs:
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
            "1280x720",
            "-r",
            str(rate),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / (name + ".mp4")),
        ]
        writers.append((set(indices), subprocess.Popen(cmd, stdin=subprocess.PIPE)))
    picks = {150, 921, 1100, 1333, 1596, 1700}
    for i in range(len(times)):
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(i)
        if i not in picks and not any(i in idx for idx, _ in writers):
            continue
        panel, vals = preview(i, frame, e.align(i))
        table.append(np.r_[i, times[i], vals])
        if i in picks:
            cv2.imwrite(str(folder / f"frame_{i}.jpg"), panel)
        for idx, w in writers:
            if i in idx:
                w.stdin.write(panel.tobytes())
    video.release()
    for _, w in writers:
        w.stdin.close()
        if w.wait():
            raise RuntimeError("encoder failed")
    np.savetxt(
        folder / "comparison.csv",
        table,
        delimiter=",",
        header="frame,t,D_lu,D_lv,D_ru,D_rv,plus_u1,plus_v1,plus_u2,plus_v2,x1,y1,z1,x2,y2,z2,foreground1,foreground2,inliers,marker_error_px",
        comments="",
    )


if __name__ == "__main__":
    main()
