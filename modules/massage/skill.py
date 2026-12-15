"""Offline, shared-phase wrist, fingertips and tactile template for the Dec 12 capture."""

import csv
import runpy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from modules.offline_grasp.tactile_surface import extract_tactile_activation

SESSION = (
    Path.home() / "文档/Hand_Motion/Hand_data/output/combined/20261212_224147_511814516"
)
TIPS = [4, 8, 12, 16, 21]
GEOMETRY = SESSION.parents[2] / "modules/mocap/geometry.py"


def skeleton(frame, adapt):
    hand = next(
        h for h in frame["data"]["custom_skeletons"] if h["name"] == "RightHandSys0"
    )
    hand, space, _ = adapt(
        hand, "local", frame["data"]["markers"], verify_standard=True
    )
    if space != "local":
        raise ValueError("Expected local bone frames")
    bones = sorted(hand["bones"], key=lambda x: x["id"])
    if [b["id"] for b in bones] != list(range(22)) or any(
        b["confidence"] <= 0 for b in bones if b["id"] not in (1, 17)
    ):
        raise ValueError("Invalid RightHandSys0 frame")
    xyz = np.array([[b[k] for k in "xyz"] for b in bones]) * 0.001
    rot = Rotation.from_quat([[b["q" + k] for k in "xyzw"] for b in bones]).as_matrix()
    # FZMotion packet has all parent_ids=0. Restore RightHandSys0 chain, incl. PinkyLittle.
    for j in range(1, 22):
        parent = 0 if j in (1, 5, 9, 13, 17) else j - 1
        xyz[j] = xyz[parent] + rot[parent] @ xyz[j]
        rot[j] = rot[parent] @ rot[j]
    # Y-up -> Z-up and -Z forward
    return xyz[:, [0, 2, 1]] * [1, -1, 1]


def cycles(rows, t, start, end):
    sel = np.flatnonzero((t >= start) & (t <= end))
    a = np.array(
        [
            np.mean([float(rows[i][f"adc_{j:02}"] or "nan") for j in range(1, 46)])
            for i in sel
        ]
    )
    valid = np.isfinite(a)
    filled = np.interp(t[sel], t[sel][valid], a[valid])
    smooth = np.convolve(np.pad(filled, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    peaks = t[sel[find_peaks(smooth, prominence=60, distance=23)[0]]]
    if len(peaks) < 3 or np.any(np.diff(peaks) > 2):
        raise ValueError("Check ADC segmentation manually")
    return peaks


def template(t, x, peaks, n):
    """Resample all columns on the same clock, estimate a periodic median."""
    flat = x.reshape(len(t), -1)
    samples = np.array(
        [
            [np.interp(np.linspace(a, b, n, endpoint=False), t, col) for col in flat.T]
            for a, b in zip(peaks, peaks[1:])
        ]
    )
    mid = np.median(samples, axis=0).T.reshape((n,) + x.shape[1:])
    return gaussian_filter1d(mid, n * 0.035, axis=0, mode="wrap")


def extract(session, out, n=48):
    if json.loads((session / "metadata.json").read_text())["skeleton_space"] != "local":
        raise ValueError("Expected local RightHandSys0")
    with (session / "rgbd_sync.csv").open() as f:
        rows = list(csv.DictReader(f))
    stamps = np.array([int(r["color_monotonic_ns"]) for r in rows])
    t = (stamps - stamps[0]) * 1e-9
    peaks = cycles(rows, t, 31.0, 53.8)
    ns, hands = [], []
    adapt = runpy.run_path(str(GEOMETRY))["skeleton_display"]
    with (session / "mocap_raw.jsonl").open() as f:
        for line in f:
            frame = json.loads(line)
            stamp = frame["received_monotonic_ns"]
            dt = (stamp - stamps[0]) * 1e-9
            if dt > 53.8:
                break
            if dt >= 31:
                ns.append(stamp)
                hands.append(skeleton(frame, adapt))
    # Baseline relative to RGB 2–4 s, outside the selected action.
    ns = np.asarray(ns)
    reference = np.arange(stamps[0] + 2_000_000_000, ns[0], 8_333_333, dtype=np.int64)
    signals = extract_tactile_activation(
        session / "glove_raw.jsonl", np.r_[reference, ns]
    )
    t_hand = (ns - stamps[0]) * 1e-9
    xyz = template(t_hand, np.array(hands), peaks, n)
    act = template(t_hand, signals["activation"][len(reference) :], peaks, n)
    skill = dict(
        xyz=xyz,
        activation=act,
        peaks=peaks,
        period=np.mean(np.diff(peaks)),
        baseline=signals["baseline_adc"],
        scale=signals["reference_scale_adc"],
    )
    np.savez(out / "skill.npz", **skill)
    return skill, rows


def depth_patch(session, rows, out, intrinsics, roi):
    """Fit a local Monge patch to a depth-only ROI, never index depth with RGB pixels."""
    intr = json.loads(intrinsics.read_text())["depth_intr"]
    u, v, half = roi
    frames = [
        cv2.imread(str(session / r["depth_path"]), -1) * float(r["scale_mm"])
        for r in rows[120:181:6]
    ]
    if frames[0].shape != (intr["height"], intr["width"]):
        raise ValueError("Wrong depth calibration resolution")
    z = np.median(frames, axis=0) * 0.001
    y, x = np.indices(z.shape)
    valid = (
        (abs(x - u) <= half)
        & (abs(y - v) <= half)
        & (abs(z - z[v, u]) < 0.08)
        & (z > 0)
    )
    if valid.sum() < 500:
        raise ValueError("Insufficient depth support")
    cloud = np.c_[
        z[valid] * (x[valid] - intr["cx"]) / intr["fx"],
        z[valid] * (y[valid] - intr["cy"]) / intr["fy"],
        z[valid],
    ]
    _, _, axes = np.linalg.svd(cloud - cloud.mean(0), full_matrices=False)
    if axes[2, 2] > 0:
        axes[2] *= -1
    a, b, h = ((cloud - cloud.mean(0)) @ axes.T).T
    mat = np.c_[a * a, a * b, b * b, a, b, np.ones_like(a)]
    coef = np.linalg.lstsq(mat, h, rcond=None)[0]
    curvature = -np.linalg.eigvalsh([[2 * coef[0], coef[1]], [coef[1], 2 * coef[2]]])
    np.savez(out / "patch.npz", points=cloud, axes=axes, coef=coef, curvature=curvature)
    preview = cv2.applyColorMap(
        np.clip((z - 0.35) * 490, 0, 255).astype("uint8"), cv2.COLORMAP_VIRIDIS
    )
    cv2.rectangle(
        preview, (u - half, v - half), (u + half, v + half), (255, 255, 255), 2
    )
    cv2.imwrite(str(out / "depth_roi.png"), preview)
    video = cv2.VideoCapture(str(session / "color.avi"))
    video.set(cv2.CAP_PROP_POS_FRAMES, 150)
    ok, image = video.read()
    video.release()
    if ok:
        cv2.imwrite(str(out / "reference.jpg"), image)
    return curvature, float(np.sqrt(np.mean((mat @ coef - h) ** 2)) * 1000)
