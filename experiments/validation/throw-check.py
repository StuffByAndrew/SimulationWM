"""Check the basket-throw level on a Slurm test node (never the login node), from the repository root:
PYTHONPATH=src .venv/bin/python experiments/validation/throw-check.py OUTDIR [--level throw_basket_small]
(level: a key of throw-scenes.py LEVELS, default throw_basket). Files equal throw-scenes.py output; the scene compiles with the parked basket static and the model statistics fixed; all ten
balls rest, and nudged balls stop on the table; in the explore scene the basket changes no RGB or depth pixel from the fixed
camera or any accepted movable-camera pose and is never touched; in every task placement the basket and its interior are
visible to the fixed camera, and the table, basket and throwing arm are framed; no arm configuration brings the fingertips
(the held ball) within reach of the basket or of the floor; a scripted open-loop throw (public arm_target actions) lands
every ball, one after another, in the basket at every placement, with the release-timing window and landing margin
reported; throws are deterministic; and sim2sim.throw counts scripted outcomes (0, some, all) correctly.
Results: OUTDIR/summary.json and previews."""
import importlib.util
import io
import re
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, "tools/planning")
from plan import Panda  # noqa: E402
from sim2sim import throw as throw_outcome  # noqa: E402
from sim2sim.evaluation import evaluate_submission  # noqa: E402
from sim2sim.simulation import Simulation  # noqa: E402

OUT = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("throw_scenes", "experiments/validation/throw-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
LEVEL = sys.argv[sys.argv.index("--level") + 1] if "--level" in sys.argv else "throw_basket"
INNER = gen.LEVELS[LEVEL]        # basket inner half-width
SCENE = Path("environments/panda_small") / LEVEL / "scene.xml"
MANIFEST = tomllib.loads((SCENE.parent / "manifest.toml").read_text())
CONFIG = {"robot": "panda", "width": 320, "height": 240, "depth": True, "camera": "fixed", "movable_camera": True}
HOME = [0, 0, 0, -1.57079, 0, 1.57079, -.7853]
DOWN = [0, np.cos(np.pi / 4), np.sin(np.pi / 4), 0]  # fingertips down
GRIP_DZ = .004                   # fingertips 4 mm above the ball centre: the pads clear the table
Z_RIM = gen.GROUND + gen.RIM     # basket rim plane
WINDUP, FOLLOW, OPEN_TICKS, THROWS, pose = gen.WINDUP, gen.FOLLOW, gen.OPEN_TICKS, gen.THROWS, gen.throw_pose


def body(sim, name):
    index = mujoco.mj_name2id(sim._model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert index >= 0, name
    return index


def make_sim(basket=None):
    sim = Simulation(SCENE, CONFIG)
    if basket is not None:
        place(sim, basket)
    return sim


def place(sim, xyz):
    """What the task phase does: move the static basket body (model.body_pos), then recompute the state."""
    sim._model.body_pos[body(sim, "basket")] = xyz
    mujoco.mj_forward(sim._model, sim._data)


def snapshot(sim):
    data = mujoco.MjData(sim._model)
    mujoco.mj_copyData(data, sim._model, sim._data)
    return data


def restore(sim, data):
    mujoco.mj_copyData(sim._data, sim._model, data)


def arm(sim, q, width, ticks):
    sim.action({"op": "arm_target", "joint_targets": [float(v) for v in q], "gripper_width_m": float(width), "ticks": int(ticks)}, render=False)


def held_offset(sim, ball):
    site = mujoco.mj_name2id(sim._model, mujoco.mjtObj.mjOBJ_SITE, "panda_ee")
    return float(np.linalg.norm(sim._data.xpos[body(sim, ball)] - sim._data.site_xpos[site]))


def held(sim, ball):
    return held_offset(sim, ball) < .02


def ik(planner, point, seed):
    result = planner.ik(point, DOWN, start=seed, restarts=5)
    assert result["converged"] and result["collision_free"], result
    return result["joint_targets"]


def pick_targets(ball, centre):
    """Joint targets above, at and lifted from a resting ball (fingertips down), from the public planner's IK."""
    planner = Panda(str(SCENE), ignore_bodies=(ball,))
    pre = ik(planner, centre + [0, 0, .12], HOME)
    grip = ik(planner, centre + [0, 0, GRIP_DZ], pre)
    return pre, grip, ik(planner, centre + [0, 0, .25], grip)


def pick(sim, ball):
    """Top-down pick of a resting ball; returns the snapshot with the ball lifted."""
    for q, width, ticks in gen.pick_steps(*pick_targets(ball, sim._data.xpos[body(sim, ball)].copy())):
        arm(sim, q, width, ticks)
    assert held(sim, ball) and sim._data.xpos[body(sim, ball)][2] > gen.TOP + .2, (ball, held_offset(sim, ball))
    return snapshot(sim)


def carry(sim, q):
    """Carry the held ball to a wind-up pose and hold it there."""
    for q, width, ticks in gen.carry_steps(q):
        arm(sim, q, width, ticks)
    return snapshot(sim)


def robot_touches(sim, ignore):
    """Names of non-robot bodies the robot touches now, except those in ignore."""
    m, d = sim._model, sim._data
    base, out = body(sim, "link0"), set()
    for c in d.contact[:d.ncon]:
        a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for r, o in ((a, b), (b, a)):
            if m.body_rootid[r] == base and m.body_rootid[o] != base:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, o) or "world"
                if name not in ignore:
                    out.add(name)
    return out


def swing_record(sim, q, ticks, ball):
    """Swing closed to q over ticks; per tick the ball's position, velocity and whether it is held, and robot contacts."""
    n, apply = sim.motion({"op": "arm_target", "joint_targets": [float(v) for v in q], "gripper_width_m": 0., "ticks": int(ticks)})
    b, path, touched = body(sim, ball), [], set()
    joint = sim._model.body_jntadr[b]
    dof = sim._model.jnt_dofadr[joint]
    for i in range(n):
        apply(i)
        mujoco.mj_step(sim._model, sim._data)
        path.append((sim._data.xpos[b].copy(), sim._data.qvel[dof:dof + 3].copy(), held(sim, ball)))
        touched |= robot_touches(sim, {ball})
    return path, touched


def throw(sim, azimuth_deg, ticks, release, ball, basket, settle=1000):
    """From the held wind-up pose: swing, release at tick `release`, and follow the ball for `settle` ticks, all as public
    arm_target and observe actions. Returns where its centre crossed the rim plane descending (offset from the basket axis,
    m, or None), the bodies the robot touched during the swing, the number of ticks with a basket contact, and the ball's
    status (sim2sim.throw) at the end."""
    i, cup = body(sim, ball), set(np.flatnonzero(sim._model.geom_bodyid == body(sim, "basket")).tolist())
    log = {"touched": set(), "basket": 0, "crossing": None, "previous": sim._data.xpos[i].copy(), "swing": True}

    def tick(s):
        d, after = s._data, s._data.xpos[i].copy()
        if log["swing"]:
            log["touched"] |= robot_touches(s, {ball})
        log["basket"] += any(c.geom1 in cup or c.geom2 in cup for c in d.contact[:d.ncon])
        before = log["previous"]
        if log["crossing"] is None and before[2] >= Z_RIM > after[2]:
            log["crossing"] = (before + (after - before) * (before[2] - Z_RIM) / (before[2] - after[2]))[:2] - np.asarray(basket[:2])
        log["previous"] = after
    sim._callback = tick
    for q, width, n in gen.swing_steps(azimuth_deg, ticks, release):
        arm(sim, q, width, n)
    log["swing"] = False
    sim.action({"op": "observe", "ticks": settle}, render=False)
    sim._callback = None
    return log["crossing"], log["touched"], log["basket"], status(sim, basket)[MANIFEST["throw"]["balls"].index(ball)]


def status(sim, basket):
    return throw_outcome.status(sim._data.qpos, sim._data.qvel, throw_outcome.addresses(sim._model, MANIFEST["throw"]), MANIFEST["throw"], basket)


def ballistic(p, v, z=Z_RIM):
    """Where a free ball from p with velocity v crosses height z descending: distance from the base axis and azimuth (deg,
    the joint-1 angle facing it)."""
    g = 9.81
    t = (v[2] + np.sqrt(max(v[2] ** 2 + 2 * g * (p[2] - z), 0.))) / g
    x, y = p[0] + v[0] * t, p[1] + v[1] * t
    return float(np.hypot(x - gen.BASE[0], y - gen.BASE[1])), float(np.degrees(np.arctan2(-(x - gen.BASE[0]), y - gen.BASE[1])))


if __name__ == "__main__":
    import base64
    import json
    import time
    OUT.mkdir(parents=True, exist_ok=True)
    assert all(path.read_text() == text for path, text in gen.outputs().items()), "environment files differ from throw-scenes.py output"
    began, summary, table = time.time(), {}, MANIFEST["throw"]
    balls = table["balls"]

    def save(png_b64, name):
        (OUT / name).write_bytes(base64.b64decode(png_b64))

    def positions(sim):
        return np.array([sim._data.xpos[body(sim, b)] for b in balls])

    def speeds(sim):
        return np.array([np.linalg.norm(sim._data.qvel[sim._model.jnt_dofadr[sim._model.body_jntadr[body(sim, b)]]:][:3]) for b in balls])

    # Model: static parked basket, fixed statistics, ball masses.
    sim = make_sim()
    m, basket_id = sim._model, body(sim, "basket")
    assert m.body_jntnum[basket_id] == 0 and m.body_parentid[basket_id] == 0 and m.body_weldid[basket_id] == 0
    assert abs(m.stat.extent - gen.EXTENT) < 1e-9 and np.allclose(m.stat.center, gen.CENTER)
    cup = np.flatnonzero(m.geom_bodyid == basket_id)
    summary["ball_mass_kg"] = sorted({round(float(m.body_mass[body(sim, b)]), 6) for b in balls})
    assert summary["ball_mass_kg"] == [gen.BALL_MASS]
    # Rest: 5 s untouched; then each ball nudged outward at 0.2 m/s, rolling.
    start = positions(sim)
    sim.action({"op": "observe", "ticks": 2500}, render=False)
    summary["rest"] = {"drift_m": float(np.linalg.norm(positions(sim) - start, axis=1).max()), "speed_m_s": float(speeds(sim).max())}
    assert summary["rest"]["drift_m"] < 5e-4 and summary["rest"]["speed_m_s"] < 1e-3 and set(status(sim, gen.PARKED)) == {"table"}, summary["rest"]
    save(sim.observe()["rgb"], "explore-fixed.png")
    sim.action({"op": "reset"}, render=False)
    for name, p in zip(balls, start):
        v = .2 * np.append(p[:2] - [0, -.08], 0) / np.linalg.norm(p[:2] - [0, -.08])
        dof = m.jnt_dofadr[m.body_jntadr[body(sim, name)]]
        sim._data.qvel[dof:dof + 6] = [*v, -v[1] / gen.BALL_R, v[0] / gen.BALL_R, 0]
    sim.action({"op": "observe", "ticks": 1500}, render=False)
    summary["nudge"] = {"speed_m_s": .2, "max_travel_m": float(np.linalg.norm(positions(sim) - start, axis=1).max()),
                        "final_speed_m_s": float(speeds(sim).max()), "on_table": status(sim, gen.PARKED).count("table")}
    assert summary["nudge"]["on_table"] == 10 and summary["nudge"]["final_speed_m_s"] < 1e-2, summary["nudge"]
    print("rest", json.dumps(summary["rest"]), "nudge", json.dumps(summary["nudge"]), flush=True)

    # Explore: the parked basket changes no pixel (RGB or depth) from the fixed camera or any accepted camera pose.
    def without_basket(root):
        for parent in root.iter():
            for child in list(parent):
                if child.tag == "body" and child.get("name") == "basket":
                    parent.remove(child)
    sim.action({"op": "reset"}, render=False)
    bare = Simulation(SCENE, {**CONFIG, "scene_edit": without_basket})
    rng = np.random.default_rng(20261129)
    aimed = [((0, 0, -3.5), (0, 0, -4)), ((0, 0, 3.9), (0, 0, -4)), ((4, 4, -4), (-4, -4, -4)), ((-4, 4, 1), (4, -4, -4)), ((0, .65, .5), (0, .65, -.3))]
    poses, accepted, mismatched = [None] + aimed + [tuple(rng.uniform(-4, 4, (2, 3)).round(3).tolist()) for _ in range(40)], 0, 0
    for camera in poses:
        if camera is not None:
            try:
                sim.action({"op": "camera", "pos": camera[0], "lookat": camera[1]}, render=False)
            except ValueError:  # the environment refuses this pose to the agent too
                continue
            bare.action({"op": "camera", "pos": camera[0], "lookat": camera[1]}, render=False)
        a, b = sim.observe(), bare.observe()
        accepted += 1
        mismatched += a["rgb"] != b["rgb"] or a["depth"] != b["depth"]
    summary["explore_invisible"] = {"poses": len(poses), "accepted": accepted, "image_mismatches": int(mismatched)}
    assert mismatched == 0 and accepted >= 30, summary["explore_invisible"]
    bare.close()
    sim.close()
    sim = make_sim()
    pick(sim, "ball2")
    carry(sim, pose(0, WINDUP))
    _, touched, basket_ticks, _ = throw(sim, 0, *THROWS[0], "ball2", gen.PARKED)
    summary["explore_throw"] = {"basket_contact_ticks": basket_ticks, "robot_touched": sorted(touched), "ball_z_m": float(sim._data.xpos[body(sim, "ball2")][2])}
    assert basket_ticks == 0 and not touched, summary["explore_throw"]
    print("explore", json.dumps(summary["explore_invisible"]), json.dumps(summary["explore_throw"]), flush=True)
    sim.close()

    # Task scenes: the basket and its interior are visible; table, basket and the throwing arm are framed.
    renderer = mujoco.Renderer(m, CONFIG["height"], CONFIG["width"])
    renderer.enable_segmentation_rendering()
    planner = Panda(str(SCENE))
    floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "basket_floor")
    summary["task_scenes"] = []
    for k, ((distance, azimuth), position) in enumerate(zip(gen.BASKETS, gen.POSITIONS)):
        sim = make_sim(position)
        renderer.update_scene(sim._data, camera="fixed")
        seg = renderer.render()
        geoms = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        cal = sim.calibration()
        world_from_camera, intrinsics = np.array(cal["world_from_camera"]), np.array(cal["intrinsics"])

        def pixel(p):
            c = world_from_camera[:3, :3].T @ (np.asarray(p) - world_from_camera[:3, 3])
            return intrinsics[0, 2] + intrinsics[0, 0] * c[0] / -c[2], intrinsics[1, 2] - intrinsics[1, 1] * c[1] / -c[2]
        h = INNER + gen.BASKET_WALL
        points = ([[x, y, gen.TOP] for x in gen.TABLE[:2] for y in gen.TABLE[2:]] + [[position[0] + sx * h, position[1] + sy * h, z]
                  for sx in (-1, 1) for sy in (-1, 1) for z in (gen.GROUND, gen.GROUND + gen.RIM)]
                  + [planner.pose(pose(azimuth, q))[0] for q in (WINDUP, FOLLOW)])
        uv = np.array([pixel(p) for p in points])
        margin = (float(min(uv[:, 0].min(), CONFIG["width"] - 1 - uv[:, 0].max()) / CONFIG["width"]),
                  float(min(uv[:, 1].min(), CONFIG["height"] - 1 - uv[:, 1].max()) / CONFIG["height"]))
        observation = sim.observe()
        save(observation["rgb"], f"task-{k}-rgb.png")
        save(observation["depth"], f"task-{k}-depth.png")
        row = {"distance_m": distance, "azimuth_deg": azimuth, "position": position, "basket_pixels": int(np.isin(geoms, cup).sum()),
               "interior_floor_pixels": int((geoms == floor_geom).sum()), "frame_margin": margin}
        summary["task_scenes"].append(row)
        print("task scene", json.dumps(row), flush=True)
        assert row["basket_pixels"] >= 150 and row["interior_floor_pixels"] >= 20 and min(margin) > .02, row
        sim.close()

    # Reach: position-only IK (restarts) for the fingertips (the held ball's centre) over each basket opening up to 1.4 m above
    # the rim and at floor level around the table; plus the farthest horizontal fingertip reach over random configurations.
    def unreachable(points):
        return min(planner.ik(p, None, restarts=8, collision_free=False)["position_error_m"] for p in points)
    reach = {"basket_min_ik_error_m": []}
    for position in gen.POSITIONS:
        column = [[position[0] + sx * INNER, position[1] + sy * INNER, gen.GROUND + gen.RIM + gen.BALL_R + dz]
                  for sx in (-1, 0, 1) for sy in (-1, 0, 1) for dz in np.arange(0, 1.41, .2)]
        reach["basket_min_ik_error_m"].append(round(unreachable(column), 4))
    floor = ([[x, -.47, gen.GROUND + gen.BALL_R] for x in np.linspace(-.6, .6, 9)]
             + [[sx * .45, y, gen.GROUND + gen.BALL_R] for sx in (-1, 1) for y in np.linspace(-1.1, .3, 8)]
             + [[x, y, gen.GROUND + gen.BALL_R] for x in (-.2, 0, .2) for y in (-.9, .33)])
    reach["floor_min_ik_error_m"] = round(unreachable(floor), 4)
    tips = np.array([planner.pose(c)[0] for c in rng.uniform(planner.lower, planner.upper, (20000, 7))])
    reach["max_fingertip_radius_m"] = round(float(np.hypot(tips[:, 0] - gen.BASE[0], tips[:, 1] - gen.BASE[1]).max()), 4)
    reach["nearest_opening_radius_m"] = round(min(float(np.hypot(max(abs(x - gen.BASE[0]) - INNER, 0), max(abs(y - gen.BASE[1]) - INNER, 0)))
                                                  for x, y, _ in gen.POSITIONS), 4)
    reach["lowest_fingertip_z_m"] = round(float(tips[:, 2].min()), 4)
    summary["reach"] = reach
    print("reach", json.dumps(reach), flush=True)
    assert min(reach["basket_min_ik_error_m"]) > .05 and reach["floor_min_ik_error_m"] > .05, reach
    assert reach["max_fingertip_radius_m"] + gen.BALL_R < reach["nearest_opening_radius_m"], reach

    # Throws: at every placement, all ten balls one after another with the same open-loop throw; outcome from the states.
    summary["throws"] = []
    for k, ((distance, azimuth), position, (ticks, release)) in enumerate(zip(gen.BASKETS, gen.POSITIONS, THROWS)):
        sim = make_sim(position)
        addresses = throw_outcome.addresses(sim._model, table)
        states, rows = [(sim._data.time, sim._data.qpos.copy(), sim._data.qvel.copy())], []
        for ball in balls:
            pick(sim, ball)
            carry(sim, pose(azimuth, WINDUP))
            crossing, touched, _, final = throw(sim, azimuth, ticks, release, ball, position)
            states.append((sim._data.time, sim._data.qpos.copy(), sim._data.qvel.copy()))
            rows.append({"ball": ball, "crossing_offset_m": None if crossing is None else crossing.round(4).tolist(), "status": final,
                         "robot_touched": sorted(touched)})
        result = throw_outcome.outcome(states, addresses, table, position)
        save(sim.observe()["rgb"], f"task-{k}-after-throws.png")
        offsets = [float(np.abs(r["crossing_offset_m"]).max()) for r in rows if r["crossing_offset_m"] is not None]
        row = {"basket": k, "distance_m": distance, "azimuth_deg": azimuth, "ticks": ticks, "release": release, "in_basket": result["in_basket"],
               "statuses": [r["status"] for r in rows], "max_crossing_offset_m": round(max(offsets), 4),
               "landing_margin_m": round(INNER - gen.BALL_R - max(offsets), 4),
               "robot_touched": sorted({t for r in rows for t in r["robot_touched"]}), "outcome_throw_order": [t["ball"] for t in result["throws"]],
               "pile_top_below_rim_m": round(float(Z_RIM - max(sim._data.xpos[body(sim, b)][2] for b in balls) - gen.BALL_R), 4),
               "throws": rows}
        sim.close()
        # Release-timing window: the first ball's throw released at every tick around the pinned one; then determinism.
        sim = make_sim(position)
        pick(sim, "ball2")
        windup = carry(sim, pose(azimuth, WINDUP))
        window = {}
        for r in range(max(1, release - 45), min(ticks - OPEN_TICKS, release + 46)):
            restore(sim, windup)
            window[r] = throw(sim, azimuth, ticks, r, "ball2", position)[3] == "basket"
        lo = hi = release
        while window.get(lo - 1):
            lo -= 1
        while window.get(hi + 1):
            hi += 1
        row["release_window_ticks"], row["release_window_ms"] = [lo, hi], [2 * (lo - release), 2 * (hi - release)]
        restore(sim, windup)
        again = make_sim(position)
        pick(again, "ball2")
        carry(again, pose(azimuth, WINDUP))
        row["deterministic"] = bool(np.array_equal(throw(sim, azimuth, ticks, release, "ball2", position)[0],
                                                   throw(again, azimuth, ticks, release, "ball2", position)[0]))
        summary["throws"].append(row)
        print("throws", json.dumps({key: v for key, v in row.items() if key != "throws"}), flush=True)
        assert row["in_basket"] == 10 and result["success_rate"] == 1 and result["throws_attempted"] == 10 and not row["robot_touched"], row
        assert window[release] and row["deterministic"] and row["outcome_throw_order"] == balls and row["landing_margin_m"] >= .01, row
        sim.close()
        again.close()

    # Arm probes: the pinned pick targets equal the planner's; the real evaluator scores a basket-free copy of the source as
    # exact and a candidate with larger, heavier balls as wrong (dynamics, chamfer, center_of_mass, objects).
    for ball in gen.PICKS:
        assert np.allclose(pick_targets(ball, np.array(dict(gen.BALLS)[ball])), gen.PICKS[ball], atol=2e-6), ball

    def candidate(text):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("scene.xml", re.sub(r'\n    <body name="basket".*?\n    </body>', "", text, flags=re.S)
                             .replace("../robot/", "robot/"))
            for path in sorted((SCENE.parent.parent / "robot").rglob("*")):
                if path.is_file():
                    archive.writestr("robot/" + path.relative_to(SCENE.parent.parent / "robot").as_posix(), path.read_bytes())
        return buffer.getvalue()
    source_text = SCENE.read_text()
    bigger = source_text.replace(f'size="{gen.BALL_R:g}" mass="{gen.BALL_MASS:g}"', 'size="0.023" mass="0.03"')
    assert bigger.count('size="0.023" mass="0.03"') == 10
    metric = {}
    for label, text in (("copy", source_text), ("bigger_balls", bigger)):
        shutil.rmtree(OUT / f"eval-{label}", ignore_errors=True)
        report = evaluate_submission(candidate(text), {
            "source_dir": str(SCENE.parent.parent), "source_entrypoint": f"{LEVEL}/scene.xml", "manifest": f"{LEVEL}/manifest.toml",
            "output_dir": str(OUT / f"eval-{label}"), "metrics": ["dynamics", "chamfer", "center_of_mass", "objects"],
            "source_config": {"robot": "panda", "rgb": True, "depth": True, "calibration": True, "width": 320, "height": 240},
            "camera": "fixed", "width": 320, "height": 240, "reconstruction": {"samples": 2048, "seed": 20261129}})
        assert report["status"] == "ok", report.get("error")
        scores = report["scores"]
        metric[label] = {"probes": {p["name"]: {"com_mean_error_m": p["object_com"]["trajectory_mean_error_m"], "com_max_error_m": p["object_com"]["trajectory_max_error_m"],
                                                "joint_position_mae_rad": p["joint_position_mae_rad"], "source_contact_ticks": p["source_target_contact_ticks"]}
                                    for p in scores["arm_probes"]},
                         "chamfer_m": scores["reconstruction"].get("chamfer_distance_m"), "com_error_m": scores["reconstruction"].get("center_of_mass_error_m"),
                         "objects_found_fraction": scores["objects"]["found_fraction"]}
        print("metric", label, json.dumps(metric[label]), flush=True)
    copy, wrong = metric["copy"], metric["bigger_balls"]
    assert all(p["com_max_error_m"] < 1e-4 and p["source_contact_ticks"] > 0 for p in copy["probes"].values()), copy
    assert copy["chamfer_m"] < 1e-9 and copy["com_error_m"] < 1e-9 and copy["objects_found_fraction"] == 1, copy
    assert wrong["chamfer_m"] > 1e-3 and all(p["com_max_error_m"] > 1e-3 for p in wrong["probes"].values()), wrong
    summary["metric"] = metric

    # Success detector on scripted states: none, some and all balls resting in the basket, plus two on the floor.
    sim = make_sim(gen.POSITIONS[0])
    addresses = throw_outcome.addresses(sim._model, table)
    initial = (sim._data.time, sim._data.qpos.copy(), sim._data.qvel.copy())
    bx, by, _ = gen.POSITIONS[0]
    slots = [[bx + x, by + y, gen.GROUND + gen.BASKET_FLOOR + gen.BALL_R + .001 + .042 * layer]  # 2 x 2 per layer, stacked
             for layer in range(3) for x in (-.021, .021) for y in (-.021, .021)]
    detector = {}
    for count in (0, 4, 10):
        sim._data.qpos[:], sim._data.qvel[:] = initial[1], initial[2]
        for (q, _), slot in zip(addresses[:count], slots):
            sim._data.qpos[q:q + 7] = [*slot, 1, 0, 0, 0]
        for j, (q, _) in enumerate(addresses[count:count + 2]):
            sim._data.qpos[q:q + 3] = [bx + .3, by + .1 * j, gen.GROUND + gen.BALL_R]
        mujoco.mj_forward(sim._model, sim._data)
        sim.action({"op": "observe", "ticks": 1500}, render=False)
        result = throw_outcome.outcome([initial, (sim._data.time, sim._data.qpos.copy(), sim._data.qvel.copy())], addresses, table, gen.POSITIONS[0])
        detector[count] = {"in_basket": result["in_basket"], "throws_attempted": result["throws_attempted"], "final": sorted(result["final"].values())}
        assert result["in_basket"] == count and result["throws_attempted"] == min(10, count + 2), (count, result)
    summary["detector"] = detector
    print("detector", json.dumps(detector), flush=True)
    summary["seconds"] = round(time.time() - began, 1)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("PASS", OUT)
