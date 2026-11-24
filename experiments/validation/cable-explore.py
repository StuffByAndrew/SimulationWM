"""Tuning aid for cable-scenes.py (Slurm test node): settle C2 with the current generator settings without requiring rest,
then report the pile's extent, the remaining creep and the loop's visible fraction from the fixed camera and 24 views.
PYTHONPATH=src python experiments/validation/cable-explore.py OUTDIR"""
import importlib.util
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location("g", "experiments/validation/cable-scenes.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

name, levels = "cable_tangle_pair", g.LEVELS["cable_tangle_pair"]
pieces = [(p, c, g.initial_loop(l) if c else g.initial(l)) for p, l, c in levels]
settled, report = g.settle(name, pieces, print, require_rest="--no-rest" not in sys.argv)
model = mujoco.MjModel.from_xml_string(g.scene(name, settled))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
start = data.xipos.copy()
for _ in range(500):
    mujoco.mj_step(model, data)
print("creep over 1 s after rebuild (m):", float(np.linalg.norm(data.xipos - start, axis=1).max()))
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
loop = [g for g in range(model.ngeom) if model.geom(g).name.startswith("loop_")]
other = [g for g in range(model.ngeom) if model.geom(g).name.startswith("cable_")]
pts = data.geom_xpos[loop + other]
print("pile extent (m):", (pts.max(0) - pts.min(0)).round(3).tolist(), "loop z range above table:", (data.geom_xpos[loop, 2] - g.TOP).min().round(4), (data.geom_xpos[loop, 2] - g.TOP).max().round(4))
renderer = mujoco.Renderer(model, 240, 320)
centre = pts.mean(0)


def seg(camera, hidden):
    option = mujoco.MjvOption()
    groups = model.geom_group.copy()
    model.geom_group[hidden] = 5
    option.geomgroup[5] = 0
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera, scene_option=option)
    ids = renderer.render()[:, :, 0].copy()
    renderer.disable_segmentation_rendering()
    model.geom_group[:] = groups
    return ids


fractions = []
for k in range(25):
    camera = "fixed"
    if k:
        elevation, azimuth = np.deg2rad(10 + 75 * ((k * .618) % 1)), 2 * np.pi * k / 24
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance, camera.elevation, camera.azimuth = centre, .45, -np.rad2deg(elevation), np.rad2deg(azimuth)
    seen, alone = seg(camera, []), seg(camera, other)
    fractions.append(float(np.isin(seen, loop).sum() / max(1, np.isin(alone, loop).sum())))
    if k < 4:
        renderer.update_scene(data, camera=camera)
        Image.fromarray(renderer.render()).save(OUT / f"view{k}.png")
print("loop visible fraction: fixed %.2f, views max %.2f mean %.2f" % (fractions[0], max(fractions[1:]), np.mean(fractions[1:])))
