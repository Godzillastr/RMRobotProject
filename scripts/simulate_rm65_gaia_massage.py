"""Simulation only. No robot clients, camera streams or hardware commands."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np

from modules.massage.skill import SESSION, extract, depth_patch
from modules.massage.physics import Shoulder, scene, plan, rollout, metrics, FINGERS

OUT = ROOT / "workflow/output/rm65_gaia/massage/bust"
INTR = (
    ROOT
    / "workflow/output/scan/rgbd_tsdf/camera_only_20261210T203457_053055/session.json"
)


def render(m, log, out, label):
    fps = 24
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
        "1120x600",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / "simulation.mp4"),
    ]
    d = mj.MjData(m)
    camera = mj.MjvCamera()
    camera.lookat[:] = [-0.094, 0.54, 0.678 + (0.022 if label == "variant" else 0)]
    camera.elevation = -19
    camera.azimuth = 218
    camera.distance = 0.545
    ink, cyan, gold = (240, 240, 234), (191, 215, 44), (76, 179, 255)
    with (
        mj.Renderer(m, 540, 640) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as proc,
    ):
        for t in np.arange(0, log["time"][-1], 1 / fps):
            j = np.searchsorted(log["time"], t)
            d.qpos[:] = log["qpos"][j]
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=camera)
            canvas = np.full((600, 1120, 3), (34, 25, 19), np.uint8)
            canvas[60:, :640] = renderer.render()[:, :, ::-1]

            def text(msg, x, y, color=ink, scale=0.55):
                cv2.putText(
                    canvas,
                    msg,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            text(
                "RM65   /   GAIA HAND      +      " + label.upper() + " SHOULDER",
                24,
                37,
                ink,
                0.64,
            )
            text(
                "SIMULATION    %.2f s     PHASE %.2f" % (t, log["phase"][j]),
                675,
                37,
                ink,
            )
            text("TARGET", 675, 80, gold)
            text("MEASURED  (N)", 770, 80, cyan)
            text("3 x 3", 1010, 80)
            for f, name in enumerate(FINGERS):
                y = 116 + f * 97
                text(name.upper(), 675, y)
                text("%.2f" % log["force_n"][j, f], 927, y, cyan)
                start = max(0, j - 490)
                for field, color in [("desired_n", gold), ("force_n", cyan)]:
                    z = log[field][start : j + 1, f]
                    pts = np.c_[
                        np.linspace(980 - (len(z) - 1) * 0.61, 980, len(z)),
                        y + 59 - z * 54,
                    ]
                    cv2.polylines(
                        canvas, [pts.astype(np.int32)], False, color, 2, cv2.LINE_AA
                    )
                for (row, col), value in np.ndenumerate(log["taxels_n"][j, f]):
                    x0, y0 = 1010 + col * 24, y + row * 24 - 9
                    color = tuple(map(int, np.array(cyan) * min(0.16 + value * 3, 1)))
                    cv2.rectangle(canvas, (x0, y0), (x0 + 21, y0 + 21), color, -1)
            text(
                "SYNTHETIC SENSOR   /   NO HUMAN FORCE CALIBRATION", 675, 588, ink, 0.43
            )
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=SESSION)
    parser.add_argument("--intrinsics", type=Path, default=INTR)
    parser.add_argument(
        "--roi", nargs=3, type=int, default=[259, 302, 33], metavar=("U", "V", "HALF")
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--uv", nargs=2, type=float, default=[0.0, 0.0])
    parser.add_argument("--force-scale", type=float, default=0.55)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    if (
        args.cycles < 2
        or not 0 < args.force_scale <= 2
        or not np.all(np.isfinite(args.uv))
    ):
        parser.error("Use >=2 cycles, finite uv and simulation scale in (0,2]")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    skill, rows = extract(args.session, out)
    curvature, rms = depth_patch(args.session, rows, out, args.intrinsics, args.roi)
    summary = dict(
        session=str(args.session),
        approx_intrinsics=str(args.intrinsics),
        roi=args.roi,
        curvature_per_m=curvature.tolist(),
        patch_rms_mm=rms,
        period_s=float(skill["period"]),
        cycles=args.cycles,
        force_scale_n=args.force_scale,
        source_peaks_rgb_s=skill["peaks"].tolist(),
        fingers=FINGERS,
    )
    for label, width, height, shift in [
        ("reference", 1.0, 0.0, [0, 0]),
        ("variant", 0.91, 0.022, [0.06, -0.035]),
    ]:
        path = out / label
        path.mkdir(exist_ok=True)
        uv = np.asarray(args.uv) + shift
        surface = Shoulder.fit(curvature, width, height)
        model, kin, xml = scene(surface)
        planned = plan(skill, surface, kin, uv)
        summary[label] = dict(
            uv=uv.tolist(),
            center_m=surface.center.tolist(),
            radii_m=surface.radii.tolist(),
        )
        (path / "scene.xml").write_text(xml)
        np.savez(
            path / "plan.npz", q=planned[0], pad_centers=planned[1], normals=planned[2]
        )
        for feedback, mode in [(False, "feedforward"), (True, "closed_loop")]:
            log = rollout(
                model, kin, skill, planned, args.cycles, args.force_scale, feedback
            )
            np.savez_compressed(path / (mode + ".npz"), **log)
            summary[label][mode] = metrics(log, skill["period"])
            print(label, mode, summary[label][mode], flush=True)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2)
        )
        if not args.skip_video:
            render(model, log, path, label)


if __name__ == "__main__":
    main()
