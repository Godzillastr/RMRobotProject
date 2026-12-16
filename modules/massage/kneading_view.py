"""Synchronized MuJoCo contact comparison in shoulder-local millimetres."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .physics import FINGERS
from ..offline_grasp.compare_view import configure_fonts


def _load(row, transform, stride):
    with np.load(row["archive"]) as src:
        idx = src["cycle_frames"]
        model = mj.MjModel.from_xml_string(str(src["scene_xml"]))
        data = mj.MjData(model)
        hands, outlines = [], []
        for q in src["sim_qpos"][idx[::stride]]:
            data.qpos[:] = q
            mj.mj_forward(model, data)
            fingers, outline = [], []
            for i, f in enumerate(FINGERS):
                bones = [data.body(f"right_{f}_link_{j}").xpos for j in (2, 3, 4)]
                fingers.append([data.body("right_base_link").xpos, *bones, data.geom(f"cap_{i}").xpos])
                # Orthographic projection of the actual pad, including its rotation.
                geom = data.geom(f"cap_{i}")
                radii = model.geom(f"cap_{i}").size
                if not radii[1]:
                    radii = np.repeat(radii[0], 3)
                axes = geom.xmat.reshape(3, 3).T * radii[:, None]
                projected = transform(geom.xpos + axes) - transform(geom.xpos)
                u, r, _ = np.linalg.svd(projected[:, [0, 2]].T, full_matrices=False)
                outline.append((2*r[0], 2*r[1], np.degrees(np.arctan2(u[1,0], u[0,0]))))
            outlines.append(outline)
            hands.append(transform(np.array(fingers)))
        t = src["time_s"][idx]
        return (np.asarray(hands), t - t[0], src["on_patch_n"][idx], src["desired_wrench"][idx, :3], np.asarray(outlines))


def render(skill_path, *, video=False):
    """Save a static review and optionally a 20 fps video. No live devices."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse

    configure_fonts(plt)
    folder = Path(skill_path).parent
    report = json.loads((folder / "comparison.json").read_text())
    with np.load(skill_path) as d:
        z, back = d["normals"]
        x = back - (z @ back) * z
        x /= np.linalg.norm(x)
        basis = np.stack([x, np.cross(z, x), z]).T
        origin = d["points"][0]

        def local(points):
            return (points - origin) @ basis * 1000

        cloud = local(d["cloud"])
        points = local(d["points"]) + [0, 0, report["height_mm"]]
        normals = d["normals"] @ basis
        angle = np.degrees(np.arccos(z @ back))

    stride = 10
    before, after = [_load(row, local, stride) for row in report["results"]]
    t, loads, fd = after[1:4]
    ink, gray, teal, blue, red = "#182E43", "#77889B", "#00887C", "#2366C4", "#D75339"
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.text(0.04, 0.935, "肩背双面按揉    /    原回放与示教技能", fontsize=20, weight="bold", color=ink)
    fig.text(
        0.04,
        0.884,
        f"MuJoCo 假人仿真     ·     两面法向夹角 {angle:.1f}°     ·     "
        f"肩面高度误差 {report['height_mm']:+g} mm     ·     {report['repeats']} 个周期",
        color=gray,
        fontsize=12,
    )
    clock = fig.text(0.95, 0.924, "", ha="right", fontsize=17, color=ink)
    ax = fig.add_axes([0.005, 0.32, 0.55, 0.55], projection="3d", computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.view_init(elev=24, azim=-67)
    ax.set(xlim=(-55, 225), ylim=(-125, 95), zlim=(-75, 115))
    ax.set_box_aspect((280, 220, 190), zoom=1.45)
    keep = np.all((cloud > [-55, -125, -75]) & (cloud < [165, 95, 75]), axis=1)
    ax.scatter(*cloud[keep].T, c="#8E9EAE", s=4, alpha=0.26, depthshade=False)
    for pt, n, col in zip(points, normals, [red, blue]):
        ax.quiver(*pt, *(n * 52), color=col, linewidth=2.5, arrow_length_ratio=0.2, zorder=5)
    sec = fig.add_axes([0.575, 0.405, 0.38, 0.407])
    sec.set_aspect("equal", adjustable="box")
    sec.set(xlim=(-58, 235), ylim=(-82, 110))
    sec.set_title("指腹侧视投影  /  mm", loc="left", fontsize=12, color=ink)
    h = points[0, 2]
    edge = (points[1] @ normals[1] - h * normals[1, 2]) / normals[1, 0]
    far = edge + (h + 85) * normals[1, 2] / normals[1, 0]
    sec.fill([-60, edge, far, -60], [h, h, -85, -85], color="#F2E5D7")
    sec.plot([-60, edge], [h, h], color=red, lw=2)
    sec.plot([edge, far], [h, -85], color=blue, lw=2)
    sec.text(-30, h - 13, "肩面", color=red)
    sec.text(edge + 1, h - 31, "背面", color=blue)
    artists = []
    for color, style, order in [(gray, "--", 2), (teal, "-", 3)]:
        for j in range(5):
            width = 2.6 if j == 0 else 1.35
            (line,) = ax.plot([], [], [], style, color=color, lw=width, marker="o", ms=3, zorder=order)
            (side,) = sec.plot([], [], style, color=color, lw=width, alpha=0.86 if not j else 1)
            circle = Ellipse((0, 0), 0, 0, edgecolor=color, facecolor="none", ls=style, lw=width)
            sec.add_patch(circle)
            artists.append((line, side, circle))
    fig.legend(
        [
            Line2D([], [], c=c, lw=2.4, ls=ls)
            for c, ls in [(gray, "--"), (teal, "-"), (red, "-"), (blue, "-")]
        ],
        ["原回放", "双面技能", "肩面外法向", "背面外法向"],
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.268, 0.374),
        frameon=False,
        fontsize=11,
    )
    axis = fig.add_axes([0.065, 0.105, 0.89, 0.184])
    axis.plot(t, before[2][:, 0], "--", color=gray, label="原拇指")
    axis.plot(t, loads[:, 0], color=blue, label="拇指 · 背面")
    axis.plot(t, loads[:, 1:].sum(1), color=red, label="四指合计 · 肩面")
    axis.plot(t, np.linalg.norm(fd, axis=1), color=ink, lw=1.25, label="期望合力模长")
    axis.set(xlim=(0, t[-1]), xlabel="按摩时间 (s)", ylabel="载荷 (N)")
    axis.legend(ncol=4, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.01))
    axis.set_title("仿真指腹法向载荷", loc="left", color=ink, fontsize=12)
    cursor = axis.axvline(0, color=teal, lw=1.5)
    for plot in [axis, sec]:
        plot.spines[["top", "right"]].set_visible(False)
        plot.spines[["left", "bottom"]].set_color("#D1DCE5")
        plot.tick_params(colors=gray, labelsize=9)
        plot.grid(True, alpha=0.14)
        plot.set_axisbelow(True)

    def draw(i):
        outlines = np.vstack((before[4][i], after[4][i]))
        for (line, side, circle), xyz, shape in zip(artists, np.vstack((before[0][i], after[0][i])), outlines):
            circle.width, circle.height, circle.angle = shape
            line.set_data_3d(*xyz.T)
            side.set_data(xyz[:, 0], xyz[:, 2])
            circle.center = xyz[-1, [0, 2]]
        now = t[i * stride]
        clock.set_text(f"{now:05.2f}  /  {t[-1]:.2f} s")
        cursor.set_xdata([now, now])

    draw(len(after[0]) // 2)
    fig.savefig(folder / "comparison.png")
    if video:
        writer = FFMpegWriter(
            fps=round(1 / (stride * t[1])),
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        with writer.saving(fig, str(folder / "comparison.mp4"), dpi=100):
            for i in range(len(after[0])):
                draw(i)
                writer.grab_frame()
    plt.close(fig)
    return folder / ("comparison.mp4" if video else "comparison.png")
