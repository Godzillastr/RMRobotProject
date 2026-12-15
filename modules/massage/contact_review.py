"""Offline-only comparison of joint shape, contact direction, and mesh clearance."""

import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull

from .physics import Shoulder, scene, FINGERS
from .primitive import simulate


def _bend(points):
    segments = np.diff(points[:, :, :3], axis=2)
    a, b = segments[:, :, 0], segments[:, :, 1]
    return np.degrees(
        np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a * b).sum(-1))
    )


def inspect_run(folder, model, kin, ax, label):
    from matplotlib.patches import Circle

    with (
        np.load(folder / "simulation.npz") as log,
        np.load(folder / "cycle_ik.npz") as plan,
    ):
        period = float(plan["period"])
        use = np.flatnonzero(log["time"] >= period)
        if not len(use):
            use = np.arange(len(log["time"]))
        phase = log["phase"][use] * len(plan["q"])
        i = phase.astype(int)
        j = (i + 1) % len(plan["q"])
        f = (phase - i)[:, None, None]

        def interp(v):
            return v[i] * (1 - f) + v[j] * f

        human = interp(log["observed"])[:, 1:].reshape(-1, 5, 4, 3)
        normal = interp(plan["normals"])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        angle = np.degrees(
            np.arccos(np.clip(-(log["actual_r"][use, :, :, 1] * normal).sum(2), -1, 1))
        )
        err = log["error_mm"][use].mean(0)
        q = log["qpos"][use]
    data = mj.MjData(model)
    shoulder = model.geom("shoulder").id
    ids = [
        g
        for g in range(model.ngeom)
        if model.geom_contype[g]
        and model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH
        and model.body(model.geom_bodyid[g]).name.startswith("right_")
    ]
    bodies = [model.body(model.geom_bodyid[g]).name for g in ids]
    palm = np.array([b == "right_base_link" for b in bodies])
    four = np.array(
        [
            any(b.startswith("right_" + name + "_") for name in FINGERS[1:])
            for b in bodies
        ]
    )
    dist = np.empty((len(q), len(ids)))
    bones = np.empty((len(q), 5, 3, 3))
    sample = np.argmin(phase)
    for a, row in enumerate(q):
        data.qpos[:] = row
        mj.mj_forward(model, data)
        bones[a] = data.xpos[kin.bone_ids].reshape(5, 3, 3)
        dist[a] = [
            mj.mj_geomDistance(model, data, g, shoulder, 0.5, None) * 1000 for g in ids
        ]
        if a != sample:
            continue
        for g, body in zip(ids, bodies):
            if body != "right_base_link" and not body.startswith("right_index_"):
                continue
            mesh = model.geom_dataid[g]
            first = model.mesh_vertadr[mesh]
            v = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
            yz = (v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[
                :, 1:
            ] * 1000
            ax.fill(
                *yz[ConvexHull(yz).vertices].T,
                facecolor="#e89979",
                edgecolor="#a8432d",
                alpha=0.65,
            )
        cap = model.geom("cap_1").id
        center = data.geom_xpos[cap]
        ax.add_patch(
            Circle(
                center[1:] * 1000,
                model.geom_size[cap, 0] * 1000,
                color="#168475",
                alpha=0.75,
            )
        )
        c = data.geom_xpos[shoulder]
        r = model.geom_size[shoulder]
        y = np.linspace(-0.245, 0.105, 240)
        z = c[2] + r[2] * np.sqrt(
            np.maximum(0, 1 - ((center[0] - c[0]) / r[0]) ** 2 - (y / r[1]) ** 2)
        )
        ax.fill_between((c[1] + y) * 1e3, 350, z * 1e3, color="#d7e3e6")
        ax.plot(*(human[a, 1, :, 1:] * 1000).T, "o-", color="#2966ac", lw=2, ms=4)
        ax.set(
            aspect="equal",
            xlim=(300, 605),
            ylim=(480, 655),
            ylabel="Z (mm)",
            xlabel="Y (mm)",
        )
    print(label)
    print(
        "四指弯角，示教 / Gaia (°)",
        _bend(human).mean(0)[1:].round(1),
        _bend(bones).mean(0)[1:].round(1),
    )
    print("指腹与肩面法向偏差 (°)", angle.mean(0).round(1))
    print("指腹球心目标误差 (mm)", err.round(2))
    print(
        "掌部 / 四指硬件最小间隙 (mm)",
        round(dist[:, palm].min(), 2),
        round(dist[:, four].min(), 2),
    )
    ax.set_title(f"{label}   |   掌部最小间隙 {dist[:, palm].min():.1f} mm")


def compare_contact(out, sigma=0.025):
    import json
    import matplotlib.pyplot as plt
    from modules.offline_grasp.compare_view import configure_fonts
    from .primitive import cycle_source

    configure_fonts(plt)
    with (
        np.load(out / "primitive.npz") as source,
        np.load(out / "cycle_ik.npz") as plan,
    ):
        skill = dict(source)
        if str(plan["source"]) != cycle_source(skill):
            raise ValueError("请重新运行第 3 步")
        task = json.loads(str(plan["task"]))
        slowdown = float(plan["period"] / skill["period"])
    trial = out / "simulation_only_flexion"
    simulate(
        skill,
        trial,
        repeats=2,
        slowdown=slowdown,
        task=dict(task, pip_sigma_rad=sigma),
        video=False,
    )
    m, k, _ = scene(Shoulder.fit(np.array([8.0, 3.0])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for folder, ax, label in zip((out, trial), axes, ("当前方案", "弯曲约束实验")):
        inspect_run(folder, m, k, ax, label)
    fig.suptitle(
        "相位零侧视图   |   蓝线为动捕食指，橙色为 Gaia 掌部与食指，绿色为模拟指套"
    )
    fig.savefig(out / "contact_review.png", dpi=155)
    plt.show()
