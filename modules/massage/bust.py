"""Continuous visual head/shoulder mesh. Physics stays on the analytical proxy."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def fade(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _fit_dual(v, faces, vertices):
    """Round the junction of the two planes without changing the collision mesh.

    Work in fixture coordinates. The two_faces mesh has the four shoulder
    vertices first and the corresponding four vertices at depth next.
    """
    upper, lower = vertices.reshape(2, 4, 3)
    normal = np.cross(upper[3] - upper[2], lower[2] - upper[2])
    normal /= np.linalg.norm(normal)
    if normal @ (upper[2] - upper[0]) < 0:
        normal = -normal
    x, y, z = v.T
    # Project each cross-section radially from below the shoulder. Blend the
    # two ray distances near the edge so it doesn't leave a crease in the skin.
    depth = 0.115
    radius = np.maximum(np.hypot(y, z + depth), 1e-9)
    uy, uz = y / radius, (z + depth) / radius
    top = depth / np.maximum(uz, 0.1)
    back = (upper[2] @ normal + depth * normal[2] - x * normal[0]) / np.maximum(
        uy * normal[1] + uz * normal[2], 0.1
    )
    target = -0.013 * np.logaddexp(-top / 0.013, -back / 0.013)
    # Local falloff in metres protects the neck, chest and upper arm.
    weight = (
        fade((x + 0.16) / 0.095)
        * fade((0.10 - x) / 0.055)
        * fade((z + 0.175) / 0.092)
        * fade((0.08 - y) / 0.05)
        * fade((0.024 - z) / 0.02)
        * fade((radius - 0.036) / 0.04)
    )
    shift = weight * np.clip(target - radius, -0.024, 0.045)
    # Smooth the transition only, keeping the middle of the contact area fixed.
    adj, degree = _neighbors(faces, len(v))
    for _ in range(18):
        shift += 0.6 * (1 - weight) * (adj @ shift / degree - shift)
    v[:, 1] += shift * uy
    v[:, 2] += shift * uz
    return v


def _neighbors(faces, count):
    from scipy.sparse import coo_matrix

    edges = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    adj = coo_matrix((np.ones(len(edges[0])), edges), shape=(count, count)).tocsr()
    return adj, np.maximum(1, adj.sum(1).A1)


def fitted_bust(surface, contact_vertices=None):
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
    if contact_vertices is not None:
        return _fit_dual(v + surface.center, faces, contact_vertices), faces

    import open3d as o3d

    # For each vertical column, blend its upper skin to the analytic contact patch.
    # Apply the displacement to neighboring vertices too, preserving a smooth seam.
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(v.astype("f"), faces[xyz[faces, 1].max(1) < 5.98].astype("uint32"))
    x, y, z = v.T
    rays = np.column_stack((x, y, np.ones(len(x)), np.zeros((len(x), 2)), -np.ones(len(x))))
    top = 1 - scene.cast_rays(rays.astype("f"))["t_hit"].numpy()
    r2 = (x / surface.radii[0]) ** 2 + (y / surface.radii[1]) ** 2
    h = np.sqrt(np.maximum(0, 1 - r2)) * surface.radii[2]
    w = fade((1.05 - r2) / 0.58) * fade((x + 0.137 * width) / 0.044) * fade((z + 0.05) / 0.10)
    w *= fade((5.98 - xyz[:, 1]) / 0.16)
    dz = np.where(np.isfinite(top), h - top, 0)
    adj, deg = _neighbors(faces, len(v))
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


def add_visual(root, surface, *, contact_vertices=None, parent=None):
    vertices, faces = fitted_bust(surface, contact_vertices)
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
        world if parent is None else parent,
        "geom",
        name="shoulder_skin",
        type="mesh",
        mesh="hm08",
        contype="0",
        conaffinity="0",
        material="matte_skin",
        mass="0",
    )
    if contact_vertices is not None:
        # A broad fill light avoids a spotlight boundary across the shoulder.
        for light in world.findall("light"):
            if light.get("pos") == "0 0 2":
                light.set("diffuse", ".36 .36 .36")
        visual = root.find("visual")
        if visual is not None and visual.find("headlight") is None:
            ET.SubElement(
                visual,
                "headlight",
                ambient=".35 .35 .35",
                diffuse=".42 .42 .42",
                specular=".18 .18 .18",
            )
        if world.find("light[@name='bust_fill']") is None:
            ET.SubElement(
                world,
                "light",
                name="bust_fill",
                type="directional",
                dir="-.5 -.6 -1",
                diffuse=".20 .22 .25",
                specular=".04 .04 .04",
                castshadow="false",
            )
        return
    ET.SubElement(
        world,
        "light",
        pos=".35 1 1.25",
        dir="-.5 -.6 -1",
        diffuse=".4 .42 .46",
        specular=".08 .08 .08",
        castshadow="false",
    )


def replay_xml(xml):
    """Restore the skin on previously saved two-face previews, in memory only."""
    if 'name="two_faces"' not in xml or 'name="shoulder_skin"' in xml:
        return xml
    from .contact_sim import fixture_surface

    root = ET.fromstring(xml)
    fixture = root.find("worldbody/body[@name='mannequin']")
    mesh = root.find("asset/mesh[@name='two_faces']")
    if fixture is None or mesh is None:
        return xml
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(8, 3)
    for geom in fixture.findall("geom"):
        if geom.get("contype") == "2":
            geom.set("rgba", "0 0 0 0")
    add_visual(root, fixture_surface(), contact_vertices=vertices, parent=fixture)
    return ET.tostring(root, encoding="unicode")
