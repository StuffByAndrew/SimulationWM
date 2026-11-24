"""Tuning aid for cable-scenes.py: generate both levels with overridden generator constants without requiring rest, and print
one JSON line per level: the tangle's extent (without the free ends) and height, its creep over 1 s from the compiled state,
and (C2) the loop's visible fraction and how many views show its whole closed path, from the fixed camera and 24 orbit views.
PYTHONPATH=src python experiments/validation/cable-explore.py NAME=VALUE ...  (e.g. EI=1e-5 MU=1.6 CONE=elliptic)
PYTHONPATH=src python experiments/validation/cable-explore.py --measure     (the written environments/cable_* scenes)"""
import importlib.util
import json
import sys

import mujoco
import numpy as np

spec = importlib.util.spec_from_file_location("g", "experiments/validation/cable-scenes.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def views(model, data, loop, other):
    """(visible fraction, visible segment count, all segments visible) of the loop from the fixed camera and 24 orbit views."""
    renderer = mujoco.Renderer(model, 240, 320)
    centre = data.geom_xpos[loop + other].mean(0)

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
    result = []
    for k in range(25):
        camera = "fixed"
        if k:
            camera = mujoco.MjvCamera()
            camera.lookat[:], camera.distance = centre, .35
            camera.elevation, camera.azimuth = -(10 + 75 * ((k * .618) % 1)), 360 * k / 24
        seen, alone = seg(camera, []), seg(camera, other)
        shown = [(seen == geom).sum() >= 3 for geom in loop]
        result.append((float(np.isin(seen, loop).sum() / max(1, np.isin(alone, loop).sum())), int(sum(shown)), all(shown)))
    renderer.close()
    return result


def measure(name, text):
    model = mujoco.MjModel.from_xml_string(text)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pieces = [b for b in range(1, model.nbody) if model.body(b).name.startswith(("cable_", "loop_"))]
    cable = [b for b in pieces if model.body(b).name.startswith("cable_")]
    free = round(g.END_FREE / g.SEG)
    core = data.xipos[[b for b in pieces if b not in cable[:free] + cable[-free:]]]
    out = {"level": name, "core_extent_m": (core.max(0) - core.min(0) + 2 * g.RADIUS).round(3).tolist(),
           "height_m": round(float(data.xipos[pieces, 2].max() - g.TOP + g.RADIUS), 3)}
    start = data.xipos.copy()
    for _ in range(500):
        mujoco.mj_step(model, data)
    out["creep_1s_m"] = round(float(np.linalg.norm(data.xipos - start, axis=1).max()), 4)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    loop = [k for k in range(model.ngeom) if model.geom(k).name.startswith("loop_")]
    other = [k for k in range(model.ngeom) if model.geom(k).name.startswith("cable_")]
    if loop:
        seen = views(model, data, loop, other)
        out.update(loop_fixed=round(seen[0][0], 3), loop_max=round(max(v[0] for v in seen), 3), loop_mean=round(float(np.mean([v[0] for v in seen])), 3),
                   loop_max_segments=max(v[1] for v in seen), loop_segments=len(loop), whole_loop_views=sum(v[2] for v in seen))
    return out


if sys.argv[1:] == ["--measure"]:
    for name in g.LEVELS:
        print(json.dumps(measure(name, (g.ROOT / name / "scene.xml").read_text())), flush=True)
    sys.exit(0)
overrides = dict(arg.split("=", 1) for arg in sys.argv[1:])
for key, value in overrides.items():
    assert hasattr(g, key), key
    setattr(g, key, value if key == "CONE" else float(value) if "." in value or "e" in value else int(value))
if "EI" in overrides and "C" not in overrides:
    g.C = .05 * g.EI
g.CENTER = g.LOOP_CENTRE = np.array([0., 0., g.TOP + g.BALL])  # derived constants follow an overridden BALL
for name, levels in g.LEVELS.items():
    pieces = [(p, c, g.initial_loop(l) if c else g.initial(l)) for p, l, c in levels]
    settled, report = g.settle(name, pieces, lambda text: None, require_rest=False)
    print(json.dumps({**overrides, **measure(name, g.scene(name, settled)), "step_ms": round(report["step_ms"], 2)}), flush=True)
