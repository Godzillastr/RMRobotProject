"""Offline comparison on Dec 12 bust recording. No ground truth of joint centres."""

import csv
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = Path.home() / "文档/Hand_Motion/Hand_data/output/combined/20261212_224147_511814516"
out = ROOT / "workflow/output/rm65_gaia/massage/shoulder_eval"
out.mkdir(exist_ok=True)
cal = (
    ROOT
    / "workflow/output/scan/rgbd_tsdf/camera_only_20261210T203457_053055/session.json"
)
c = json.loads(cal.read_text())


def intr(k):
    a = c[k + "_intr"]
    return np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1.0]])


K = intr("color")
Kd = intr("depth")
dist = np.array(
    [c["color_dist"][k] for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")]
)
T = np.array(c["T_color_depth"])
with (D / "rgbd_sync.csv").open() as f:
    rows = list(csv.DictReader(f))
a = np.loadtxt(
    ROOT / "workflow/output/rm65_gaia/massage/bust/shoulders_rgb.csv", delimiter=",", skiprows=1
)
# Median MediaPipe 0.10.13 predictions for RGB indices 120:210 (independent warmup).
seed = np.array([[214.97089, 228.67558], [160.13519, 272.70581]])


def project(x):
    return cv2.projectPoints(x, np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)


def rays(uv):
    return np.c_[
        cv2.undistortPoints(uv.reshape(-1, 1, 2), K, dist).reshape(-1, 2),
        np.ones(len(uv)),
    ]


y, x = np.mgrid[40:340, 65:330]
dray = np.c_[x.ravel(), y.ravel(), np.ones(x.size)] @ np.linalg.inv(Kd).T


def align(i):
    row = rows[i]
    z = (
        cv2.imread(str(D / row["depth_path"]), -1)[y, x].ravel()
        * float(row["scale_mm"])
        * 0.001
    )
    pts = dray[z > 0] * z[z > 0, None] @ T[:3, :3].T + T[:3, 3]
    # Avoid allocating cv2.projectPoints' dense Jacobian for the entire depth frame.
    xx, yy = pts[:, 0] / pts[:, 2], pts[:, 1] / pts[:, 2]
    k1, k2, p1, p2, k3, k4, k5, k6 = dist
    r = xx * xx + yy * yy
    scale = (1 + r * (k1 + r * (k2 + r * k3))) / (1 + r * (k4 + r * (k5 + r * k6)))
    u = np.rint(
        K[0, 0] * (xx * scale + 2 * p1 * xx * yy + p2 * (r + 2 * xx * xx)) + K[0, 2]
    ).astype(int)
    v = np.rint(
        K[1, 1] * (yy * scale + 2 * p2 * xx * yy + p1 * (r + 2 * yy * yy)) + K[1, 2]
    ).astype(int)
    dep = np.full((360, 640), np.inf)
    ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 360)
    np.minimum.at(dep, (v[ok], u[ok]), pts[ok, 2])
    return dep


def lift(uv, dep):
    ij = np.rint(np.nan_to_num(uv)).astype(int)
    j, k = np.mgrid[-3:4, -3:4].reshape(2, -1)
    z = dep[(ij[:, 1, None] + j).clip(0, 359), (ij[:, 0, None] + k).clip(0, 639)]
    z[~np.isfinite(z)] = np.nan
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        d = np.nanmedian(z, axis=1)
    d[np.isfinite(z).sum(1) < 12] = np.nan
    return rays(uv) * d[:, None]


def rigid(p, q):
    m = p.mean(0)
    n = q.mean(0)
    U, _, V = np.linalg.svd((p - m).T @ (q - n))
    R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    return R, n - m @ R


def transform(g, dep):
    hits, ok, _ = cv2.calcOpticalFlowPyrLK(
        ref, g, features, None, winSize=(15, 15), maxLevel=2
    )
    rev, bok, _ = cv2.calcOpticalFlowPyrLK(
        g, ref, hits, None, winSize=(15, 15), maxLevel=2
    )
    q = lift(hits, dep)
    keep = (
        (ok[:, 0] > 0)
        & (bok[:, 0] > 0)
        & (np.linalg.norm(rev - features, axis=1) < 1)
        & (np.linalg.norm(q - src, axis=1) < 0.04)
    )
    for _ in range(3):
        if keep.sum() < 6:
            return None
        R, t = rigid(src[keep], q[keep])
        keep &= np.linalg.norm(src @ R + t - q, axis=1) < 0.008
    if keep.sum() < 6:
        return None
    R, t = rigid(src[keep], q[keep])
    return R, t, hits[keep]


def fit(g, dep):
    result = transform(g, dep)
    if result is None:
        return np.full((2, 3), np.nan), 0, [np.nan, np.nan]
    R, t, inliers = result
    return anchor @ R + t, len(inliers), project(test_point @ R + t)[0]


cv2.setNumThreads(1)
v = cv2.VideoCapture(str(D / "color.avi"))
v.set(1, 150)
ref = cv2.cvtColor(v.read()[1], cv2.COLOR_BGR2GRAY)
mask = np.zeros_like(ref)
# Manually restrict tracking to the rigid upper bust, excluding hands and held-out mark.
mask[68:216, 100:253] = 255
mask[254:305, 111:172] = 255
mask[227:278, 138:193] = 0
dep0 = align(150)
mask[(dep0 < 0.32) | (dep0 > 0.62)] = 0
features = cv2.goodFeaturesToTrack(ref, 180, 0.002, 6, mask=mask).reshape(-1, 2)
src = lift(features, dep0)
anchor = lift(seed, dep0)
yy, xx = np.where(ref[238:262, 154:179] < 70)
mark0 = np.array([[xx.mean() + 154, yy.mean() + 238]])
test_point = lift(mark0, dep0)
v.release()
if __name__ == "__main__":
    v = cv2.VideoCapture(str(D / "color.avi"))
    v.set(1, int(a[0, 0]))
    samples = []
    for row in a:
        i = int(row[0])
        g = cv2.cvtColor(v.read()[1], cv2.COLOR_BGR2GRAY)
        dep = align(i)
        uv = row[[2, 3, 5, 6]].reshape(2, 2)
        b = lift(uv, dep)
        d, n, predicted = fit(g, dep)
        # Independent reference: dark sticker in a manually defined clear window.
        yy, xx = np.where(g[238:262, 154:179] < 70)
        mark = (
            [xx.mean() + 154, yy.mean() + 238] if 5 <= len(xx) <= 65 else [np.nan] * 2
        )
        samples.append(
            np.r_[
                row[:2],
                uv.ravel(),
                b.ravel(),
                d.ravel(),
                project(d).ravel(),
                n,
                predicted,
                mark,
            ]
        )
    v.release()
    s = np.array(samples)
    np.savetxt(
        out / "tracks.csv",
        s,
        delimiter=",",
        header="frame,rgb_s,A_lu,A_lv,A_ru,A_rv,B_lx,B_ly,B_lz,B_rx,B_ry,B_rz,D_lx,D_ly,D_lz,D_rx,D_ry,D_rz,D_lu,D_lv,D_ru,D_rv,inliers,pred_u,pred_v,sticker_u,sticker_v",
        comments="",
    )
    print(
        "marker",
        np.nanmin(s[:, -2:], 0),
        np.nanmax(s[:, -2:], 0),
        np.isfinite(s[:, -1]).sum(),
    )

    def stats(x):
        delta = x - np.nanmedian(x, 0)
        return (
            np.isfinite(x).all(1).sum(),
            np.nanpercentile(np.linalg.norm(delta, axis=1), [50, 95]),
            np.nanpercentile(np.linalg.norm(np.diff(x, axis=0), axis=1), 95),
        )

    for key, start, k in [("A", 2, 2), ("B", 6, 3), ("D", 12, 3), ("Dpx", 18, 2)]:
        for j in range(2):
            p = s[:, start + j * k : start + (j + 1) * k]
            print(key, j, stats(p * (1000 if k == 3 else 1)))
    print(
        "reference", stats(s[:, -2:]), "inliers", np.percentile(s[:, 22], [0, 50, 100])
    )
    for name, pred in [("fixed", mark0), ("D", s[:, 23:25])]:
        print(
            name,
            "held out reprojection error px",
            np.nanpercentile(np.linalg.norm(pred - s[:, -2:], axis=1), [50, 95]),
        )
