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


def longest_run(shown):
    """Longest run of consecutive visible segments along a closed loop (wrapping around); the loop length if all are visible."""
    if all(shown):
        return len(shown)
    doubled, best, run = list(shown) * 2, 0, 0
    for visible in doubled:
        run = run + 1 if visible else 0
        best = max(best, run)
    return best


def views(model, data, loop, other, centre):
    """(visible fraction, visible segment count, all segments visible, longest contiguous run) of the loop from the fixed
    camera and the 96 movable-camera poses cable-check.py samples around centre, by ray casting the 320 x 240 pixel grid (no
    OpenGL, so it runs anywhere): the first geom each pixel's ray hits, with and without the other pieces' geoms."""
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "fixed")
    tan = np.tan(np.deg2rad(model.cam_fovy[cam]) / 2)
    u, v = np.meshgrid((np.arange(320) + .5) / 160 - 1, 1 - (np.arange(240) + .5) / 120)
    local = np.stack([u * tan * 4 / 3, v * tan, -np.ones_like(u)], -1).reshape(-1, 3)
    local /= np.linalg.norm(local, axis=1)[:, None]

    def seg(eye, axes, groups):
        directions = local @ axes.T
        ids, dist = np.full(len(directions), -1, np.int32), np.zeros(len(directions))
        mujoco.mj_multiRay(model, data, eye, directions.ravel(), groups, 1, -1, ids, dist, None, len(directions), 10.)
        return ids
    rng = np.random.default_rng(g.SEED)  # the check's draws: three topology view directions, then the camera poses
    rng.normal(size=(3, 3))
    poses = rng.uniform(size=(96, 3))
    result = []
    for k in range(97):
        if k:
            radius, elevation, azimuth = .2 + .5 * poses[k - 1, 0], np.deg2rad(5 + 80 * poses[k - 1, 1]), 2 * np.pi * poses[k - 1, 2]
            eye = centre + radius * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            forward = (centre - eye) / np.linalg.norm(centre - eye)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            axes = np.column_stack([right, np.cross(right, forward), -forward])
        else:
            eye, axes = data.cam_xpos[cam].copy(), data.cam_xmat[cam].reshape(3, 3)
        groups = model.geom_group.copy()
        model.geom_group[other] = 5
        alone = seg(eye, axes, np.array([1, 1, 1, 1, 1, 0], np.uint8))
        model.geom_group[:] = groups
        seen = seg(eye, axes, None)
        shown = [(seen == geom).sum() >= 3 for geom in loop]
        result.append((float(np.isin(seen, loop).sum() / max(1, np.isin(alone, loop).sum())), int(sum(shown)), all(shown), longest_run(shown)))
    return result


CLAMP = 6  # segments (10 cm) between the twisting end weld and the clamping weld


def twist(sim, cable, stiffness):
    """Weld twist reference on a Simulation (grasp = "weld", point_grasps = 2): weld 1 clamps the cable CLAMP segments in from
    its free end, weld 0 holds the end; both lift 8 cm and settle, then weld 0 turns about the end segment's axis in three
    quarter radians. Returns the axial torques (settled first) and each step's change, as a multiple of GJ x angle / span."""
    data = sim._data
    sim.action({"op": "reset"}, render=False)
    end, clamp = cable[0], cable[CLAMP]
    for index, body in enumerate((end, clamp)):
        sim._grasp_controller.attach(body, data.xipos[body].copy(), index)
        sim.action({"op": "move", "displacement": [0, 0, .08], "ticks": 200, "grasp_index": index}, render=False)
    sim.action({"op": "observe", "ticks": 250}, render=False)
    axis = data.xmat[end].reshape(3, 3)[:, 0].copy()
    torques = [float(np.asarray(sim.observe()["wrench"][0]["torque"]) @ axis)]
    for _ in range(3):
        sim.action({"op": "move", "displacement": [0, 0, 0], "rotation": (.25 * axis).tolist(), "ticks": 125, "grasp_index": 0}, render=False)
        sim.action({"op": "observe", "ticks": 250}, render=False)
        torques.append(float(np.asarray(sim.observe()["wrench"][0]["torque"]) @ axis))
    expected = stiffness * .25 / (CLAMP * g.SEG)
    return {"axial_torque_n_m": torques, "estimate_per_quarter_radian_n_m": expected, "grasped": sim.observe()["grasped"],
            "ratio_to_estimate": [(torques[0] - t) / expected / k for k, t in enumerate(torques) if k]}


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
    geom, centre = np.array([-1], np.int32), (core.max(0) + core.min(0)) / 2
    out["ends_up_clear"] = [bool(mujoco.mj_ray(model, data, data.xpos[b] + [0, 0, g.RADIUS + .01], np.array([0, 0, 1.]), None, 1, -1, geom) < 0)
                            for b in (cable[0], cable[-1])]
    import tempfile
    from sim2sim.simulation import Simulation
    with tempfile.NamedTemporaryFile("w", suffix=".xml") as handle:
        handle.write(text)
        handle.flush()
        sim = Simulation(handle.name, {"width": 64, "height": 48, "rgb": False, "calibration": False, "wrench": True, "grasp": "weld", "point_grasps": 2})
        out["twist"] = twist(sim, cable, g.EI)
        sim.close()
    loop = [k for k in range(model.ngeom) if model.geom(k).name.startswith("loop_")]
    other = [k for k in range(model.ngeom) if model.geom(k).name.startswith("cable_")]
    if loop:
        seen = views(model, data, loop, other, centre)
        out.update(loop_fixed=round(seen[0][0], 3), loop_max=round(max(v[0] for v in seen), 3), loop_mean=round(float(np.mean([v[0] for v in seen])), 3),
                   loop_max_segments=max(v[1] for v in seen), loop_segments=len(loop), whole_loop_views=sum(v[2] for v in seen),
                   loop_max_run=max(v[3] for v in seen),
                   traceability_pass=bool(max(v[3] for v in seen) <= len(loop) / 2 and np.mean([v[0] for v in seen]) <= .6 and not any(v[2] for v in seen)))
    return out


if __name__ == "__main__":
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
    g.CENTER = g.LOOP_CENTRE = np.array([0., 0., g.TOP + g.BALL])  # derived constants follow overridden BALL and LOOP_LENGTH
    g.LEVELS["cable_tangle_pair"] = (("cable", 1.6 - g.LOOP_LENGTH, False), ("loop", g.LOOP_LENGTH, True))
    for name, levels in g.LEVELS.items():
        pieces = [(p, c, g.initial_loop(l) if c else g.initial(l)) for p, l, c in levels]
        settled, report = g.settle(name, pieces, lambda text: None)
        try:
            settled, yaw = g.face_camera(name, settled)
        except AssertionError:
            print(json.dumps({**overrides, "level": name, "ends_visible": False}), flush=True)
            continue
        text, rest = g.rebuild(name, settled, lambda text: None, draft=True)
        print(json.dumps({**overrides, **measure(name, text), **rest, "yaw_deg": yaw, "step_ms": round(report["step_ms"], 2)}), flush=True)
