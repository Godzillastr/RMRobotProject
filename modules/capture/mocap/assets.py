"""Asset presence for recording statistics; usable without SDK or NumPy."""


def asset_flags(data):
    custom = data.get("custom_skeletons", ())
    flags = {
        "markers": bool(data.get("markers")),
        "rigid_bodies": bool(data.get("rigid_bodies")),
        "hands": any(s.get("type") == 1 and s.get("bones") for s in custom),
        "skeletons": any(s.get("bones") for s in (*custom, *data.get("skeletons", ()))),
        "marker_sets": any(s.get("markers") for s in data.get("marker_set_data", ())),
    }
    flags["assets"] = any(flags.values())
    return flags
