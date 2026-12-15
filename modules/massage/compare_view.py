"""Compare the learned phase template against actual simulated GaiaHand motion."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from modules.offline_grasp.compare_view import show_hands
from .physics import FINGERS, Shoulder, scene


def comparison(out, fps=20):
    with np.load(out / "simulation.npz") as log:
        if "observed" not in log or str(log.get("solver")) != "solve_skeleton_replay":
            raise ValueError(
                "旧仿真没有保存求解器的骨架目标，请重新加载 Notebook 并运行第 1–3 步"
            )
        cycle = log["observed"]
        goals = log["pad_targets"]
        time = log["time"]
        sample = np.arange(0, time[-1] + 1e-9, 1 / fps)
        idx = np.searchsorted(time, sample).clip(0, len(time) - 1)
        phase = log["phase"][idx] * len(cycle)
        qpos = log["qpos"][idx]

    left = np.floor(phase).astype(int)
    fraction = (phase - left)[:, None, None]
    human = (1 - fraction) * cycle[left] + fraction * cycle[(left + 1) % len(cycle)]
    model, _, _ = scene(Shoulder.fit(np.array([8.0, 3.0])))
    data = mj.MjData(model)
    wrist = model.body("right_base_link").id
    links = [
        [model.body(f"right_{finger}_link_{j}").id for j in (2, 3, 4)]
        for finger in FINGERS
    ]
    pads = [model.geom(f"cap_{j}").id for j in range(5)]
    gaia = np.empty_like(human)
    for points, q in zip(gaia, qpos):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        points[0] = data.xpos[wrist]
        bones = points[1:].reshape(5, 4, 3)
        bones[:, :3] = data.xpos[links]
        bones[:, 3] = data.geom_xpos[pads]
    targets = (1 - fraction) * goals[left] + fraction * goals[(left + 1) % len(cycle)]
    return sample, human * 1000, gaia * 1000, targets * 1000


def shoulder_view(out, t):
    with np.load(out / "simulation.npz") as log:
        idx = np.searchsorted(log["time"], t).clip(0, len(log["time"]) - 1)
        view = {k: log[k][idx] for k in ("target_r", "actual_r", "error_deg")}
    surface = Shoulder.fit(np.array([8.0, 3.0]))
    xy = np.mgrid[-0.115:0.115:0.007, -0.09:0.09:0.007].reshape(2, -1).T
    xy = xy[((xy / surface.radii[:2]) ** 2).sum(1) < 0.85]
    view["cloud"] = surface.project(surface.center[:2] + xy)[0] * 1000
    apex = surface.center + [0, 0, surface.radii[2]]
    view["line"] = np.stack([apex + [-0.32, 0.03, -0.015], apex]) * 1000
    return view


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--paused", action="store_true")
    args = parser.parse_args()
    t, human, gaia, targets = comparison(args.output)
    print(
        "拇食中无小 · 指腹目标平均距离 mm",
        np.round(np.linalg.norm(gaia[:, 4::4] - targets, axis=2).mean(0), 2),
        flush=True,
    )
    show_hands(
        t,
        human,
        gaia,
        pad_targets=targets,
        shoulder_view=shoulder_view(args.output, t),
        paused=args.paused,
        human_label="动捕基元 21点",
        title_prefix="按揉 · 基座坐标系",
        save_mp4=None if args.live else args.output / "hand_21pt_compare.mp4",
    )
