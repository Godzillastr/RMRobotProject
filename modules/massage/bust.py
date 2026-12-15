"""Continuous visual head/shoulder mesh. Physics stays on the analytical proxy."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import open3d as o3d


def fade(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def fitted_bust(surface):
    with np.load(Path(__file__).with_name("assets") / "hm08_bust.npz") as mesh:
        xyz = mesh["vertices"].astype(float)
        faces = mesh["faces"]
    # Convert MakeHuman decimetres (Y up, Z forward) to simulation metres.
    width = surface.radii[0] / 0.195
    v = (xyz[:, [0, 2, 1]] - [0, 0.22, 5.70]) * [-0.106, 0.122, 0.101]
    v[:, 0] *= 1 + (width - 1) * fade((6.45 - xyz[:, 1]) / 0.7)
    v[:, 0] -= 0.162 * width
    v[:, 1] += 0.006
    v[:, 2] += surface.radii[2]
    # For each vertical column, blend its upper skin to the analytic contact patch.
    # Apply the displacement to neighboring vertices too, preserving a smooth seam.
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        v.astype("f"), faces[xyz[faces, 1].max(1) < 5.98].astype("uint32")
    )
    x, y, z = v.T
    rays = np.column_stack(
        (x, y, np.ones(len(x)), np.zeros((len(x), 2)), -np.ones(len(x)))
    )
    top = 1 - scene.cast_rays(rays.astype("f"))["t_hit"].numpy()
    r2 = (x / surface.radii[0]) ** 2 + (y / surface.radii[1]) ** 2
    h = np.sqrt(np.maximum(0, 1 - r2)) * surface.radii[2]
    w = (
        fade((1.05 - r2) / 0.58)
        * fade((x + 0.137 * width) / 0.044)
        * fade((z + 0.05) / 0.10)
    )
    w *= fade((5.98 - xyz[:, 1]) / 0.16)
    dz = np.where(np.isfinite(top), h - top, 0)
    from scipy.sparse import coo_matrix

    edges = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    adj = coo_matrix((np.ones(len(edges[0])), edges), shape=(len(v), len(v))).tocsr()
    deg = np.maximum(1, adj.sum(1).A1)
    shift = w * np.clip(dz, -0.045, 0.045)
    pin = (
        w
        * fade((z - top + 0.008) / 0.008)
        * fade((0.092 - x) / 0.018)
        * fade((0.076 - abs(y)) / 0.01)
    )
    for _ in range(36):
        shift += (1 - pin) * 0.65 * (adj @ shift / deg - shift)
    v[:, 2] += shift
    return v + surface.center, faces


def add_visual(root, surface):
    vertices, faces = fitted_bust(surface)
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "mesh",
        name="hm08",
        vertex=" ".join("%.6f" % x for x in vertices.ravel()),
        face=" ".join(map(str, faces.ravel())),
        smoothnormal="true",
        inertia="shell",
    )
    world = root.find("worldbody")
    ET.SubElement(
        asset,
        "material",
        name="matte_skin",
        specular=".07",
        shininess=".22",
        rgba=".76 .55 .41 1",
    )
    ET.SubElement(
        world,
        "geom",
        name="shoulder_skin",
        type="mesh",
        mesh="hm08",
        contype="0",
        conaffinity="0",
        material="matte_skin",
    )
    ET.SubElement(
        world,
        "light",
        pos=".35 1 1.25",
        dir="-.5 -.6 -1",
        diffuse=".4 .42 .46",
        specular=".08 .08 .08",
        castshadow="false",
    )
