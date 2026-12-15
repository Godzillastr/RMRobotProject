# MakeHuman hm08 cropped bust

[Original mesh](https://github.com/makehumancommunity/makehuman/blob/master/makehuman/data/3dobjs/base.obj) from MakeHuman Community, released under CC0 per its header. Copyright (C) 2020 Data Collection AB, Joel Palmius and Jonas Hauquier.

Source SHA-256 `8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c`.

The NPZ retains only body quads with at least one vertex above Y=4.18 in native units. Clamp the lower boundary to that height, split each quad along the first-to-third diagonal, remove unreferenced vertices and run one Open3D Loop subdivision. The result is an open display mesh with vertices and faces, without helper geometry or textures. The simulation maps the shoulder to the local contact surface at runtime.
