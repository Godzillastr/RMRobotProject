"""Explicit synthetic assets for device-free capture/replay checks (stdlib only)."""
import math


def demo_assets(sequence, t, space):
    root = (0., -0.5, 0.)
    coordinates = [("LeftHand", -1, root)]
    bend = 0.15 * (1 + math.sin(t * 2))
    for finger, x, lengths in (("Thumb", -0.65, (0.2, 0.16, 0.14, 0.1)),
                               ("Index", -0.35, (0.6, 0.3, 0.22, 0.17)),
                               ("Middle", 0., (0.65, 0.33, 0.24, 0.18)),
                               ("Ring", 0.33, (0.59, 0.29, 0.22, 0.16)),
                               ("Pinky", 0.6, (0.3, 0.24, 0.18, 0.14))):
        parent, y = 0, root[1]
        if finger == "Pinky":
            parent = len(coordinates)
            coordinates.append(("PinkyLittle", 0, (0.45, -0.3, 0.)))
            y = -0.3
        for joint, length in enumerate(lengths):
            y += length
            spread = -0.13 * joint if finger == "Thumb" else 0
            position = (x + spread, y, bend * joint * joint)
            coordinates.append((f"{finger}{joint + 1}", parent, position))
            parent = len(coordinates) - 1
    bones = []
    for identity, (name, parent, point) in enumerate(coordinates):
        if space == "local" and parent >= 0:
            point = tuple(v - origin for v, origin in zip(point, coordinates[parent][2]))
        bones.append(dict(id=identity, name=name, parent_id=parent, x=point[0], y=point[1], z=point[2],
                          qx=0., qy=0., qz=0., qw=1., confidence=1.,
                          angle_x=0., angle_y=0., angle_z=0.))
    return {
        "frame_number": sequence, "source_timestamp": None, "marker_sets": 0,
        "rigid_body_count": 1,
        "markers": [{"id": i + 101, "name": f"demo-{i + 101}",
                     "x": math.cos(t + i), "y": math.sin(t + i), "z": i * 0.1} for i in range(5)],
        "rigid_bodies": [dict(id=8, name="demo-tool", x=1.1, y=-0.6, z=0.,
                               qx=0., qy=math.sin(t / 2), qz=0., qw=math.cos(t / 2),
                               is_tracked=True, quality_grade=1)],
        "custom_skeletons": [dict(id=4, name="DEMO LeftHand", type=1, bones=bones)],
        "skeletons": [], "marker_set_data": [],
    }
