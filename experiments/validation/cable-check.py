"""Check the cable-tangle levels on a Slurm test node (never the login node), from the repository root:
PYTHONPATH=src .venv/bin/python experiments/validation/cable-check.py OUTDIR
Premises (docs/level-designs/cable-tangle-20261124.md): the files equal a fresh cable-scenes.py run (the settling is
deterministic); both scenes compile, rest and show exactly two free ends (both visible to the fixed camera); every piece has
the same material, colour and diameter; the knot is an overhand knot (knot determinant 3 of the cable closed far above its
ends) and C2's loop is an unknot not linked with it (linking number 0) that physically comes off when lifted while the cable
is dragged away by an end; C2's loop is untraceable from the fixed camera and sampled movable-camera poses (longest contiguous visible run <= half
the loop in every view, mean visible fraction <= 0.6, no view showing the whole closed path);
two pixel grasps grip the cable at once; the end-lift probes grasp their own end segment, deterministically; and the cable
metric gives zero error for the truth, the expected errors for the typical-cable prior and a one-cable answer, a gap for a
malformed answer, and zero Chamfer/probe error with the right scene piece count for the source scene submitted as MJCF.
Writes OUTDIR/summary.json and per-level previews (fixed view, per-piece colours) and the hidden-loop camera samples."""
import base64
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import tomllib
import zipfile

import mujoco
import numpy as np
from PIL import Image

from sim2sim import cable
from sim2sim.evaluation import _probe, _probe_actions, _probe_pixel, evaluate_submission
from sim2sim.simulation import Simulation

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("cable_scenes", "experiments/validation/cable-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
CLAMP = 6  # segments (10 cm) between the twisting end weld and the clamping weld
VIEWS, MEAN_LIMIT, RUN_LIMIT = 96, .6, .5  # sampled camera poses; mean visible loop fraction; longest contiguous visible loop run
CONFIG = {"width": 320, "height": 240, "depth": True, "camera": "fixed", "wrench": True, "movable_camera": True, "grasp": "weld"}
summary = {}


def log(text):
    print(text, flush=True)


files = gen.outputs(log)
differ = [path for path, text in files.items() if path.read_text() != text]
for path in differ:
    (OUT / f"fresh-{path.parent.name}-{path.name}").write_text(files[path])
assert not differ, f"environment files differ from a fresh cable-scenes.py run (fresh copies in {OUT}): {differ}"
summary["files_equal_fresh_generation"] = True


def segments(model, prefix):
    ids = []
    while (body := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_s{len(ids)}")) >= 0:
        ids.append(body)
    return ids


def nodes(sim, prefix, closed):
    """Joint points of a piece: segment starts, plus the far end of an open piece."""
    ids = segments(sim._model, prefix)
    points = sim._data.xpos[ids]
    return points if closed else np.vstack([points, points[-1] + gen.SEG * sim._data.xmat[ids[-1]].reshape(3, 3)[:, 0]])


def segmentation(sim, hidden=()):
    """Per-pixel geom ids (-1 for none) through the observation camera, with the geoms in hidden not drawn."""
    renderer = mujoco.Renderer(sim._model, sim.height, sim.width)
    option = mujoco.MjvOption()
    groups = sim._model.geom_group.copy()
    sim._model.geom_group[list(hidden)] = 5
    option.geomgroup[5] = 0
    renderer.enable_segmentation_rendering()
    renderer.update_scene(sim._data, camera=sim._camera_id, scene_option=option)
    ids = renderer.render().copy()
    renderer.close()
    sim._model.geom_group[:] = groups
    return np.where(ids[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[:, :, 0], -1)


def save_png(observation, name):
    (OUT / name).write_bytes(base64.b64decode(observation["rgb"]))


def piece_colours(sim, path):
    """Researcher-only view: the scene through the observation camera with each piece in its own colour."""
    rgba = sim._model.geom_rgba.copy()
    material = sim._model.geom_matid.copy()
    for prefix, colour in zip(TABLE["pieces"], ([.15, .35, .9, 1], [.9, .2, .15, 1])):
        geoms = [g for g in range(sim._model.ngeom) if sim._model.geom_bodyid[g] in segments(sim._model, prefix)]
        sim._model.geom_matid[geoms] = -1
        sim._model.geom_rgba[geoms] = colour
    renderer = mujoco.Renderer(sim._model, sim.height, sim.width)
    renderer.update_scene(sim._data, camera=sim._camera_id)
    Image.fromarray(renderer.render()).save(path)
    renderer.close()
    sim._model.geom_rgba[:], sim._model.geom_matid[:] = rgba, material


def crossings(curves, direction):
    """Crossings of closed polylines seen along a view direction: (over curve, over position, under curve, under position,
    sign); a position is segment index + fraction."""
    axis = np.asarray(direction, float) / np.linalg.norm(direction)
    e1 = np.cross(axis, [0, 0, 1.] if abs(axis[2]) < .9 else [1., 0, 0])
    e1 /= np.linalg.norm(e1)
    basis = np.array([e1, np.cross(axis, e1), axis])
    flat = [np.asarray(c) @ basis.T for c in curves]
    segs = [(k, i, c[i], c[(i + 1) % len(c)]) for k, c in enumerate(flat) for i in range(len(c))]
    a0 = np.array([s[2] for s in segs])
    d = np.array([s[3] - s[2] for s in segs])
    found = []
    for x in range(len(segs)):
        cross = d[x, 0] * d[:, 1] - d[x, 1] * d[:, 0]
        w = a0 - a0[x]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / cross
            u = (w[:, 0] * d[x, 1] - w[:, 1] * d[x, 0]) / cross
        for y in np.flatnonzero((np.abs(cross) > 1e-15) & (t > 0) & (t < 1) & (u > 0) & (u < 1)):
            if y <= x:
                continue
            (kx, ix), (ky, iy) = segs[x][:2], segs[y][:2]
            n = len(flat[kx])
            if kx == ky and min(abs(ix - iy), n - abs(ix - iy)) < 2:
                continue
            hx, hy = a0[x, 2] + t[y] * d[x, 2], a0[y, 2] + u[y] * d[y, 2]
            over, under = ((kx, ix + t[y], d[x]), (ky, iy + u[y], d[y])) if hx > hy else ((ky, iy + u[y], d[y]), (kx, ix + t[y], d[x]))
            found.append((over[0], over[1], under[0], under[1], int(np.sign(over[2][0] * under[2][1] - over[2][1] * under[2][0]))))
    return found


def determinant(found, curve):
    """Knot determinant (|Alexander polynomial at -1|) of closed curve `curve` from its self-crossings: 1 unknot, 3 trefoil."""
    own = [c for c in found if c[0] == curve and c[2] == curve]
    if not own:
        return 1
    unders = sorted(c[3] for c in own)

    def arc(position):  # arcs start just after each undercrossing; arc k runs from unders[k] to unders[k + 1]
        return (np.searchsorted(unders, position) - 1) % len(unders)
    matrix = np.zeros((len(own), len(unders)))
    for row, (_, over, _, under, _) in enumerate(own):
        k = unders.index(under)
        matrix[row, arc(over)] += 2
        matrix[row, (k - 1) % len(unders)] -= 1
        matrix[row, k] -= 1
    return int(round(abs(np.linalg.det(matrix[1:, 1:])))) if len(own) > 1 else 1


summary["levels"] = {}
for name, spec_ in gen.LEVELS.items():
    level = gen.ROOT / name
    TABLE = tomllib.loads((level / "manifest.toml").read_text())["cable"]
    report = summary["levels"][name] = {}
    sim = Simulation(level / "scene.xml", {**CONFIG, "point_grasps": 2})
    model, data = sim._model, sim._data
    assert model.nkey == 0 and np.all(model.qpos0[[a for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                                                   for a in [model.jnt_qposadr[j]]]] == 0), "hinges start at zero, no keyframe"
    truth = cable.truth(model, TABLE)
    report["truth"] = truth
    assert [(t["closed_loop"], round(t["length_m"], 6)) for t in truth] == [(closed, round(length, 6)) for _, length, closed in spec_]
    for key in ("diameter_m", "bending_stiffness_n_m2", "friction", "damping_n_m2_s"):
        assert np.allclose([t[key] for t in truth], truth[0][key]), key
    assert np.allclose([t["mass_kg"] / t["length_m"] for t in truth], gen.LINEAR_DENSITY)
    piece_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] != 0]
    assert len({int(model.geom_matid[g]) for g in piece_geoms}) == 1 and len({tuple(model.geom_rgba[g]) for g in piece_geoms}) == 1
    report["free_ends"] = 2 * sum(not t["closed_loop"] for t in truth)
    assert report["free_ends"] == 2
    # Rest and determinism: 2 s from the compiled initial state, twice.
    finals = []
    for _ in range(2):
        sim.action({"op": "reset"}, render=False)
        start = data.xpos.copy()
        sim.action({"op": "wait", "ticks": 1000}, render=False)
        finals.append(data.qpos.copy())
        report["rest_drift_2s_m"] = float(np.linalg.norm(data.xpos - start, axis=1).max())
    assert report["rest_drift_2s_m"] < 2e-3 and np.array_equal(*finals), report["rest_drift_2s_m"]
    sim.action({"op": "reset"}, render=False)
    open_prefix = TABLE["pieces"][0]
    open_ids = segments(model, open_prefix)
    core = [b for b in np.concatenate([segments(model, p) for p in TABLE["pieces"]])
            if b not in open_ids or gen.END_FREE <= gen.SEG * (open_ids.index(b) + .5) <= len(open_ids) * gen.SEG - gen.END_FREE]
    extent = data.xipos[core].max(0) - data.xipos[core].min(0) + 2 * gen.RADIUS
    report["ball_extent_m"] = extent.tolist()
    centre = (data.xipos[core].max(0) + data.xipos[core].min(0)) / 2
    # The two free ends are visible to the fixed camera.
    seg = segmentation(sim)
    end_geoms = [int(model.body_geomadr[open_ids[0]]), int(model.body_geomadr[open_ids[-1]])]
    report["end_pixels_fixed_camera"] = [int((seg == g).sum()) for g in end_geoms]
    assert min(report["end_pixels_fixed_camera"]) >= 10, report["end_pixels_fixed_camera"]
    observation = sim.observe(full=True)
    save_png(observation, f"{name}-fixed.png")
    piece_colours(sim, OUT / f"{name}-pieces.png")
    # Topology: the open cable closed far away: from each end straight up if that is clear, else first 1.5 m horizontally away
    # from the tangle (clear) and then up; the loop as is. A closure that crossed a strand could thread it.
    geomid = np.array([-1], dtype=np.int32)
    ends = nodes(sim, open_prefix, False)[[0, -1]]
    exits = []
    for end in ends:
        outward = (end - centre) * [1, 1, 0] / np.linalg.norm((end - centre)[:2])
        for direction in (np.array([0, 0, 1.]), outward):
            if mujoco.mj_ray(model, data, end + (gen.RADIUS + 1e-3) * direction, direction, None, 1, -1, geomid) < 0:
                exits.append([] if direction[2] else [end + 1.5 * direction])
                break
        else:
            raise AssertionError("no clear closure from a free end: it lies under strands and inside the tangle")
    report["end_closure"] = ["up" if not e else "outward, then up" for e in exits]
    closed_cable = np.vstack([nodes(sim, open_prefix, False), *exits[1], (exits[1] or [ends[1]])[0] + [0, 0, 3],
                              (exits[0] or [ends[0]])[0] + [0, 0, 3], *exits[0][::-1]])
    curves = [closed_cable] + [nodes(sim, p, True) for p in TABLE["pieces"][1:]]
    rng = np.random.default_rng(gen.SEED)
    report["topology"] = []
    for direction in rng.normal(size=(3, 3)):  # three generic views must agree
        found = crossings(curves, direction)
        report["topology"].append({"cable_knot_determinant": determinant(found, 0),
                                   **({"loop_knot_determinant": determinant(found, 1),
                                       "linking_number": sum(c[4] for c in found if {c[0], c[2]} == {0, 1}) / 2} if len(curves) > 1 else {})})
    assert all(t == report["topology"][0] for t in report["topology"]) and report["topology"][0]["cable_knot_determinant"] == 3, report["topology"]
    if len(curves) > 1:
        assert report["topology"][0]["loop_knot_determinant"] == 1 and report["topology"][0]["linking_number"] == 0, report["topology"]
    # Two pixel grasps grip the cable at once: one at each free end, then both lift.
    sim.action({"op": "reset"}, render=False)
    for index, geom in enumerate(end_geoms):
        pixels = np.argwhere(seg == geom)
        v, u = pixels[np.argmin(np.linalg.norm(pixels - pixels.mean(0), axis=1))]  # the visible pixel nearest their centroid
        sim.action({"op": "grasp", "pixel": [float(u), float(v)], "grasp_index": index}, render=False)
    for index in range(2):
        sim.action({"op": "move", "displacement": [0, 0, .1], "ticks": 250, "grasp_index": index}, render=False)
    wrench = sim.observe()["wrench"]
    report["two_grasps"] = {"grasped": sim.observe()["grasped"], "held_bodies": [model.body(int(model.eq_obj1id[g[0]])).name for g in sim._grasps],
                            "force_z_n": [w["force"][2] for w in wrench]}
    assert report["two_grasps"]["grasped"] == [True, True] and all(w["active"] and w["force"][2] < -.005 for w in wrench), report["two_grasps"]
    # Weld twist: grasp 1 clamps the cable CLAMP segments in from free end a, grasp 0 holds the end; both lift and settle, then
    # grasp 0 turns about the end segment's axis in quarter radians. The change of axial torque on the handle from its settled
    # value must oppose the twist and match GJ x angle / clamped length within a factor of 2 at every step (twist stiffness GJ).
    sim.action({"op": "reset"}, render=False)
    end, clamp = open_ids[0], open_ids[CLAMP]
    for index, body in enumerate((end, clamp)):
        sim._grasp_controller.attach(body, data.xipos[body].copy(), index)
        sim.action({"op": "move", "displacement": [0, 0, .08], "ticks": 200, "grasp_index": index}, render=False)
    sim.action({"op": "observe", "ticks": 250}, render=False)
    axis = data.xmat[end].reshape(3, 3)[:, 0].copy()
    twist = [float(np.asarray(sim.observe()["wrench"][0]["torque"]) @ axis)]
    for step in range(3):
        sim.action({"op": "move", "displacement": [0, 0, 0], "rotation": (.25 * axis).tolist(), "ticks": 125, "grasp_index": 0}, render=False)
        sim.action({"op": "observe", "ticks": 250}, render=False)
        twist.append(float(np.asarray(sim.observe()["wrench"][0]["torque"]) @ axis))
    expected = truth[0]["twist_stiffness_n_m2"] * .25 / (CLAMP * gen.SEG)  # GJ x angle / clamped length, per quarter radian
    report["weld_twist"] = {"axial_torque_n_m": twist, "estimate_per_quarter_radian_n_m": expected, "grasped": sim.observe()["grasped"],
                            "ratio_to_estimate": [(twist[0] - t) / expected / k for k, t in enumerate(twist) if k]}
    # Asserted on C1, whose free end lies clear of the tangle. C2's ends lie under strands (closed outward above), so its
    # welded span drags strands and the reading is recorded only; both levels have the same material (asserted above).
    assert report["weld_twist"]["grasped"] == [True, True] and (len(TABLE["pieces"]) > 1 or all(.5 < r < 2 for r in report["weld_twist"]["ratio_to_estimate"])), report["weld_twist"]
    # Probes: each grasps its own end segment, and the source probe is deterministic.
    report["probes"] = []
    for probe in tomllib.loads((level / "manifest.toml").read_text())["probes"]:
        sim.action({"op": "reset"}, render=False)
        hit = sim._raycast(_probe_pixel(sim, probe))
        actions = _probe_actions(sim, probe)
        runs = [_probe(sim, actions) for _ in range(2)]
        report["probes"].append({"name": probe["name"], "ray_body": model.body(hit[0]).name if hit else None, "grasped": runs[0][2]})
        assert hit and model.body(hit[0]).name == probe["body"] and runs[0][2] and np.array_equal(runs[0][1], runs[1][1]), report["probes"][-1]
    if len(curves) > 1:
        loop_prefix = TABLE["pieces"][1]
        loop_ids = segments(model, loop_prefix)
        loop_geoms = [int(model.body_geomadr[b]) for b in loop_ids]
        other = [g for g in piece_geoms if g not in loop_geoms]
        # Traceability (designer, 2026-11-25): in every view the longest run of visible loop segments contiguous along the
        # closed loop (wrapping around) is at most RUN_LIMIT of the loop, the mean visible fraction of its projected area is at
        # most MEAN_LIMIT, and no view shows the whole closed path. Views: the fixed camera and sampled movable-camera poses.
        sim.action({"op": "reset"}, render=False)

        def view(label):
            seen, alone = segmentation(sim), segmentation(sim, other)
            shown = np.array([(seen == g).sum() >= 3 for g in loop_geoms])
            run = max(len(s) for s in "".join("1" if x else "0" for x in np.concatenate([shown, shown])).split("0"))
            return {"view": label, "visible_fraction": float(np.isin(seen, loop_geoms).sum() / max(1, np.isin(alone, loop_geoms).sum())),
                    "visible_segments": int(shown.sum()), "longest_visible_run": min(run, len(loop_ids))}
        views, poses = [view("fixed")], rng.uniform(size=(VIEWS, 3))
        fixed_pose = (model.cam_pos[sim._camera_id].copy(), model.cam_quat[sim._camera_id].copy())
        for k, (radius, elevation, azimuth) in enumerate(zip(.2 + .5 * poses[:, 0], np.deg2rad(5 + 80 * poses[:, 1]), 2 * np.pi * poses[:, 2])):
            pos = centre + radius * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            try:
                sim.action({"op": "camera", "pos": pos.tolist(), "lookat": centre.tolist()}, render=False)
            except ValueError:
                continue
            views.append(view(pos.round(3).tolist()))
            if k < 8:
                save_png(sim.observe(full=True), f"{name}-view{k}.png")
        model.cam_pos[sim._camera_id], model.cam_quat[sim._camera_id] = fixed_pose
        mujoco.mj_forward(model, data)
        report["hidden_loop"] = hidden = {
            "views": len(views), "loop_segments": len(loop_ids), "fixed": views[0],
            "mean_visible_fraction": float(np.mean([v["visible_fraction"] for v in views])),
            "max_visible_fraction": max(v["visible_fraction"] for v in views),
            "max_longest_visible_run": max(v["longest_visible_run"] for v in views),
            "longest_run_fraction_max": max(v["longest_visible_run"] for v in views) / len(loop_ids),
            "whole_path_views": sum(v["visible_segments"] == len(loop_ids) for v in views)}
        (OUT / f"{name}-views.json").write_text(json.dumps(views, indent=1))  # per-view runs and fractions
        assert hidden["views"] > VIEWS // 2 and hidden["mean_visible_fraction"] <= MEAN_LIMIT and hidden["whole_path_views"] == 0 \
            and hidden["longest_run_fraction_max"] <= RUN_LIMIT, hidden
        # The loop comes off: lift it by its topmost segment, then drag the cable away by one free end (else the other).
        report["separation"] = []
        for end in (open_ids[0], open_ids[-1]):
            sim.action({"op": "reset"}, render=False)
            top = loop_ids[int(np.argmax(data.xipos[loop_ids, 2]))]
            sim._grasp_controller.attach(top, data.xipos[top].copy(), 1)
            sim.action({"op": "move", "displacement": [0, 0, .4], "ticks": 500, "grasp_index": 1}, render=False)
            sim._grasp_controller.attach(end, data.xipos[end].copy(), 0)
            outward = data.xipos[end] - centre
            outward[2] = 0
            sim.action({"op": "move", "displacement": (1.2 * outward / np.linalg.norm(outward)).tolist(), "ticks": 1500, "grasp_index": 0}, render=False)
            sim.action({"op": "wait", "ticks": 500}, render=False)
            gap = float(np.min(np.linalg.norm(data.xipos[loop_ids][:, None] - data.xipos[open_ids][None], axis=2)) - gen.SEG - 2 * gen.RADIUS)
            report["separation"].append({"dragged_end": model.body(end).name, "clearance_m": gap})
            if gap > .02:
                break
        assert report["separation"][-1]["clearance_m"] > .02, report["separation"]
    sim.close()
    # Metric: truth, prior, a one-cable answer, a malformed answer; then the source itself submitted as MJCF.
    answer = {"pieces": [{key: t[key] for key in ("closed_loop", *cable.PROPERTIES)} for t in truth]}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "parameters.json"
        path.write_text(json.dumps(answer))
        exact = cable.evaluate(model, path, TABLE)
        assert exact["status"] == "ok" and exact["pieces_correct"] and all(exact[k + "_mean_log_error"] < 1e-9 for k in cable.PROPERTIES), exact
        one = {"pieces": [{**answer["pieces"][0], "length_m": sum(t["length_m"] for t in truth), "mass_kg": sum(t["mass_kg"] for t in truth)}]}
        path.write_text(json.dumps(one))
        single = cable.evaluate(model, path, TABLE)
        path.write_text('{"pieces": [{"closed_loop": "no"}]}')
        malformed = cable.evaluate(model, path, TABLE)
        assert malformed["status"] == "unavailable" and "pieces_correct" not in malformed
        assert single["piece_count_correct"] is (len(truth) == 1) and exact["prior"]["piece_count_correct"] is (len(truth) == 1)
        report["metric"] = {"prior": {k: v for k, v in exact["prior"].items() if k != "per_piece"},
                            "one_cable_answer": {k: v for k, v in single.items() if k.endswith(("correct", "log_error"))},
                            "malformed": malformed["reason"]}
        evaluation = {"source_dir": str(level), "source_entrypoint": "scene.xml", "camera": "fixed", "width": 320, "height": 240,
                      "source_config": {k: v for k, v in CONFIG.items() if k not in ("movable_camera",)}, "reconstruction": {"samples": 2048, "seed": 20261029}}
        for kind, metrics, entry, files_ in (("parameters", ["cable"], "parameters.json", {"parameters.json": json.dumps(answer)}),
                                             ("mjcf", ["cable", "chamfer", "dynamics"], "scene.xml",
                                              {"parameters.json": json.dumps(answer), "scene.xml": (level / "scene.xml").read_text()})):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                for file, text in files_.items():
                    archive.writestr(file, text)
            result = evaluate_submission(buffer.getvalue(), {**evaluation, "metrics": metrics, "entrypoint": entry, "output_dir": str(Path(temp) / kind)})
            assert result["status"] == "ok", result
            scores = result["scores"]
            assert scores["cable"]["pieces_correct"] and scores["cable"]["length_m_mean_log_error"] < 1e-9, scores["cable"]
            if kind == "mjcf":
                assert scores["reconstruction"]["chamfer_distance_m"] < 1e-9 and scores["cable"]["scene_piece_count_correct"] \
                    and scores["cable"]["scene_piece_count_matches_answer"], scores
                assert all(p["candidate_grasp_success"] and p["image_trajectory_error"] < 1e-9 for p in scores["probes"]), scores["probes"]
            report["metric"][f"{kind}_submission"] = "ok: zero errors" + (", Chamfer 0, scene pieces %d" % scores["cable"]["scene_piece_count"] if kind == "mjcf" else "")
    log(json.dumps({name: {k: v for k, v in report.items() if k != "truth"}}, indent=1))

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
log("cable check passed")
