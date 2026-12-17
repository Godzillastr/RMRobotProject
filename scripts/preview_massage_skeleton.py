"""Dec 14 bust ROI and synchronized FZMotion hand. No camera-to-hand transform."""

import csv
import json
import runpy
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.massage.skill import SESSION, GEOMETRY, skeleton

DATA = SESSION.parent / "20261214_142414_906882862"
OUT = ROOT / "workflow/output/rm65_gaia/massage/20261214/skeleton"
MODEL = ROOT / "workflow/output/rm65_gaia/massage/shoulder_eval/rgbd/rtmpose-m.onnx"
# Fixed 240 x 320 crop around the bust in this 640 x 360 recording.
SCALE = 1.25
CENTER = np.array([240.0, 195.0])
AFFINE = np.c_[np.eye(2) / SCALE, [96, 128] - CENTER / SCALE]
THRESHOLD = 0.35


def detect(net, frame, affine=AFFINE, center=CENTER, scale=SCALE):
    crop = cv2.warpAffine(frame, affine, (192, 256))
    rgb = crop[:, :, ::-1].astype(float)
    norm = (rgb - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    net.setInput(norm.transpose(2, 0, 1)[None].astype("f"))
    x, y = sorted(
        net.forward(net.getUnconnectedOutLayersNames()), key=lambda a: a.shape[-1]
    )
    xy = np.column_stack([x[0].argmax(1), y[0].argmax(1)]) * 0.5
    uv = (xy - [96, 128]) * scale + center
    return np.c_[uv, np.minimum(x[0].max(1), y[0].max(1))]


def extract(rows):
    net = cv2.dnn.readNetFromONNX(str(MODEL))
    cap = cv2.VideoCapture(str(DATA / "color.avi"))
    poses = []
    for i, row in enumerate(rows):
        ok, im = cap.read()
        if not ok or i != int(row["color_index"]) or im.shape[:2] != (360, 640):
            raise ValueError(f"Unexpected frame {i}")
        poses.append(detect(net, im))
    cap.release()
    adapt = runpy.run_path(str(GEOMETRY))["skeleton_display"]
    hands = {}
    with (DATA / "mocap_raw.jsonl").open() as file:
        for line in file:
            frame = json.loads(line)
            try:
                hands[frame["sequence"]] = skeleton(frame, adapt)
            except (ValueError, StopIteration):
                continue
    missing = np.full((22, 3), np.nan)
    hand = np.array([hands.get(int(r["mocap_sequence"] or -1), missing) for r in rows])
    time = np.array([int(r["color_monotonic_ns"]) for r in rows])
    np.savez(
        OUT / "skeleton.npz",
        rgb_s=(time - time[0]) * 1e-9,
        body_uv_score=poses,
        hand_z_up_m=hand,
    )
    print("valid mocap packets", len(hands), flush=True)


def label(im, msg, x, y):
    cv2.putText(im, msg, (x, y), 0, 0.58, (225, 239, 245), 1, cv2.LINE_AA)


def render():
    data = np.load(OUT / "skeleton.npz")
    ts, body, hand = (data[k] for k in ["rgb_s", "body_uv_score", "hand_z_up_m"])
    valid = np.isfinite(hand).all((1, 2))
    for lo, hi in [(0, ts[-1] + 1), (5.72, 24.33), (26, 30)]:
        select = (ts >= lo) & (ts <= hi)
        scores = body[select, 5:7, 2]
        print(
            lo,
            hi,
            select.sum(),
            "shoulder pairs",
            (scores >= THRESHOLD).all(1).sum(),
            "hands",
            valid[select].sum(),
            "median shoulders",
            np.median(body[select, 5:7], axis=0),
        )
    cap = cv2.VideoCapture(str(DATA / "color.avi"))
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
        "1120x480",
        "-r",
        str((len(ts) - 1) / ts[-1]),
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
        str(OUT / "skeleton.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for i, t in enumerate(ts):
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(i)
            canvas = np.full((480, 1120, 3), (35, 26, 18), np.uint8)
            label(
                canvas,
                f"RTMPose-M   /   RGB                          {t:05.2f} s",
                18,
                34,
            )
            label(canvas, "FZMotion   /   wrist-relative XY and XZ", 655, 34)
            points = body[i]
            if min(points[5:7, 2]) >= THRESHOLD:
                cv2.line(
                    im,
                    tuple(points[5, :2].round().astype(int)),
                    tuple(points[6, :2].round().astype(int)),
                    (80, 235, 140),
                    2,
                    cv2.LINE_AA,
                )
            for j in [3, 4, 5, 6]:
                u, v, score = points[j]
                if score < THRESHOLD:
                    continue
                at = (round(u), round(v))
                cv2.circle(im, at, 7, (28, 24, 20), -1)
                cv2.circle(im, at, 5, (65, 224, 255) if j < 5 else (80, 235, 140), -1)
            canvas[60:420, :640] = im
            label(
                canvas,
                f"Shoulders  {points[5, 2]:.2f}  /  {points[6, 2]:.2f}      Ears in yellow     min score 0.35",
                12,
                454,
            )
            if valid[i]:
                rel = (hand[i] - hand[i, 0]) * 1000
                for axis, base in [(1, 155), (2, 345)]:
                    label(canvas, "XY" if axis == 1 else "XZ", 657, base - 65)
                    xy = (
                        (rel[:, [0, axis]] * [1.0, -1.0] + [875, base])
                        .round()
                        .astype(int)
                    )
                    for finger, (start, end) in enumerate(
                        [(1, 4), (5, 8), (9, 12), (13, 16), (17, 21)]
                    ):
                        color = [
                            (46, 174, 251),
                            (102, 228, 135),
                            (249, 199, 94),
                            (255, 144, 189),
                            (155, 125, 255),
                        ][finger]
                        chain = xy[[0, *range(start, end + 1)]]
                        cv2.polylines(
                            canvas,
                            [chain.astype("int32")],
                            False,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                        for q in chain:
                            cv2.circle(canvas, tuple(q), 4, color, -1, cv2.LINE_AA)
            else:
                label(canvas, "Hand unavailable", 750, 240)
            label(canvas, "22 nodes  /  mocap Z-up  /  independent view", 655, 459)
            if i in (320, 820):
                cv2.imwrite(str(OUT / f"frame_{i}.jpg"), canvas)
            video.stdin.write(canvas.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError("ffmpeg failed")
    cap.release()


if __name__ == "__main__":
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if "--render-only" not in sys.argv:
        with (DATA / "rgbd_sync.csv").open() as f:
            extract(list(csv.DictReader(f)))
    render()
