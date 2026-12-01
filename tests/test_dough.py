"""Dough-shaping outcome (sim2sim.dough) on scripted states; no MuJoCo."""
import json

import numpy as np
import pytest

from sim2sim import dough

R, TOP, CELL = .006, .4, .02
TABLE = {"table_x": [-.38, .38], "table_y": [-.42, .26], "top": TOP, "radius": R, "area_centre": [-.06, -.16], "area_half_width": .1}
X0, Y0 = -.16, -.26  # work-area corner with the smallest x and y


def layer(cells, layers=1):
    """Particle centres packed (pitch 1.8 R, so the spheres cover every sample point) over the given target cells (i, j)."""
    pitch, out = 1.8 * R, []
    for i, j in cells:
        for a in np.arange(pitch / 2, CELL, pitch):
            for b in np.arange(pitch / 2, CELL, pitch):
                out += [(X0 + j * CELL + b, Y0 + i * CELL + a, TOP + R + 2 * R * k) for k in range(layers)]
    return np.array(out)


def target(cells, height):
    t = np.zeros((10, 10))
    for i, j in cells:
        t[i, j] = height
    return t


def test_parse_target_takes_the_statements_only_json_object():
    spec = {"cell_m": CELL, "heights_m": target([(2, 3)], .01).tolist()}
    cell, heights = dough.parse_target(f"Shape the dough into this target. Target: {json.dumps(spec)} Call finish when done.")
    assert cell == CELL and heights.shape == (10, 10) and heights[2, 3] == .01 and heights.sum() == .01
    with pytest.raises(AssertionError):
        dough.parse_target(json.dumps({"cell_m": CELL, "heights_m": np.zeros((2, 2)).tolist()}))


def test_extended_grid_covers_the_table_with_the_target_inside():
    (ox, oy), (rows, cols), (bi, bj) = dough.grid(TABLE, CELL, (10, 10))
    assert np.isclose(ox + bj * CELL, X0) and np.isclose(oy + bi * CELL, Y0)
    assert ox <= -.38 < ox + CELL and oy <= -.42 < oy + CELL
    assert ox + cols * CELL >= .38 > ox + (cols - 1) * CELL and oy + rows * CELL >= .26 > oy + (rows - 1) * CELL


def test_heights_of_one_sphere():
    h, cover, at_points = dough.heights([(X0 + CELL / 2, Y0 + CELL / 2, TOP + R)], R, TOP, (X0, Y0), CELL, (10, 10))
    assert at_points.shape == (10 * dough.SAMPLES, 10 * dough.SAMPLES) and np.isclose(at_points[:dough.SAMPLES, :dough.SAMPLES].mean(), h[0, 0])
    assert h[0, 0] > 0 and h[1:].max() == 0 and h[:, 1:].max() == 0
    assert np.isclose(h.max(), h[0, 0]) and h[0, 0] < 2 * R and 0 < cover[0, 0] < 1


def test_measure_perfect_partial_and_misplaced():
    cells = [(i, j) for i in range(3, 7) for j in range(2, 8)]
    points = layer(cells, layers=2)
    h, _, _ = dough.heights(points, R, TOP, (X0, Y0), CELL, (10, 10))
    goal = target(cells, float(h[4, 4]))
    perfect = dough.measure(points, np.zeros(len(points), bool), TABLE, CELL, goal)
    assert perfect["iou"] == 1 and perfect["height_error_m"] < .001 and perfect["work_area"] == 1 and perfect["height_within_diameter"] == 1
    assert perfect["point_iou"] > .8 and perfect["volume_iou"] > .8, perfect
    # A one-layer smear over the target cells occupies every cell (iou 1) but has about half the wanted volume.
    smear = dough.measure(layer(cells, 1), np.zeros(len(layer(cells, 1)), bool), TABLE, CELL, goal)
    assert smear["iou"] == 1 and smear["volume_iou"] < .7 * perfect["volume_iou"], smear
    half = dough.measure(points, np.arange(len(points)) % 2 == 0, TABLE, CELL, goal)  # half the particles carried
    assert half["gripper"] == .5 and half["work_area"] == .5
    left = [c for c in cells if c[1] < 5]
    part = dough.measure(layer(left, 2), np.zeros(len(layer(left, 2)), bool), TABLE, CELL, goal)
    assert np.isclose(part["iou"], len(left) / len(cells)) and part["height_error_m"] > .005
    assert part["height_within_diameter"] == (.5 if h[4, 4] > 2 * R else 1.)
    moved = points + (.25, 0, 0)  # the same shape on the table beside the work area
    away = dough.measure(moved, np.zeros(len(points), bool), TABLE, CELL, goal)
    assert away["iou"] == 0 and away["point_iou"] == 0 and away["volume_iou"] == 0 and away["table"] == 1 and away["work_area"] == 0
    fallen = points.copy()
    fallen[:10] = (.5, 0, .05)
    assert dough.measure(fallen, np.zeros(len(points), bool), TABLE, CELL, goal)["off_table"] == 10 / len(points)


class Stub:
    """A scorer whose measures are scripted per state (qpos is the measure itself)."""

    def measure(self, qpos, cell, target):
        return qpos


def test_outcome_best_iou_time_and_scraper_visits():
    m = lambda iou, scraper=False, gripper=0.: {"iou": iou, "height_error_m": 1 - iou, "work_area": iou, "table": 1 - iou,  # noqa: E731
                                                 "off_table": 0., "gripper": gripper, "scraper_contact": scraper}
    states = [(10., m(.1)), (10.5, m(.9)), (11., m(.4, True, .1)), (12., m(.6, True)), (13., m(.7)), (14., m(.8, True)), (14.2, m(.5))]
    result = dough.outcome(states, Stub(), CELL, None)
    # sampled every second from 10 s (10.5 is skipped), plus the last state
    assert result["samples"] == 6 and result["iou"] == .5 and result["best_iou"] == .8 and result["time_to_best_iou_s"] == 4.
    assert result["scraper_visits"] == 2 and result["max_gripper"] == .1 and np.isclose(result["scene_seconds"], 4.2)
    assert np.allclose(result["iou_over_time"], [[0, .1], [1, .4], [2, .6], [3, .7], [4, .8], [4.2, .5]])


def test_scene_actuators_hold_their_bias_force_without_control():
    """The public actuator rule on the real scene (MuJoCo: Slurm): actions drive only the robot's actuators, so the dough's
    cohesion and finger-stickiness actuators keep zero control and exert their constant bias force at load, after arm_target
    and after reset."""
    import mujoco
    from pathlib import Path
    from sim2sim.robots import actuators
    from sim2sim.simulation import Simulation
    sim = Simulation(Path("environments/panda_small/dough/scene.xml"), {"robot": "panda", "width": 64, "height": 48})
    m = sim._model
    robot = {m.actuator(name).id for name in [*actuators("panda"), "actuator8"]}  # arm and gripper
    extra = [a for a in range(m.nu) if a not in robot]
    assert len(extra) == m.nu - 8 > 100 and all(m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_BODY for a in extra)

    def check():
        mujoco.mj_forward(m, sim._data)
        assert not sim._data.ctrl[extra].any()
        assert np.array_equal(sim._data.actuator_force[extra], m.actuator_biasprm[extra, 0]) and (m.actuator_biasprm[extra, 0] > 0).all()
    check()
    sim.action({"op": "arm_target", "joint_targets": [0, 0, 0, -1.57079, 0, 1.57079, -.7853], "gripper_width_m": 0., "ticks": 50}, render=False)
    check()
    sim.action({"op": "reset"}, render=False)
    check()


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
WAVE = ROOT / "experiments/configs/wave40-20261130"


def generator():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dough_scenes", ROOT / "experiments/validation/dough-scenes.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def test_wave40_pairs_differ_only_in_the_condition_and_hide_dough_properties():
    """A-k and B-k differ only in the condition's lines; both task statements carry run k's held-out target (the statement's
    only JSON object), which is no practice target; the practice targets are in both explore statements; no text states a
    dough property."""
    import re
    import tomllib
    gen = generator()
    shapes = gen.shapes(json.loads((ROOT / "experiments/validation/dough-settled.json").read_text())["volume_m3"])
    practice = [np.asarray(s["heights_m"]) for s in shapes["practice"]]
    for k, spec in enumerate(shapes["task"], 1):
        a, b = (tomllib.loads((WAVE / f"w40-dough-{arm}-{k}.toml").read_text()) for arm in ("skills", "model"))
        for config in (a, b):
            cell, target = dough.parse_target(config["phases"]["task"])
            assert cell == spec["cell_m"] and np.array_equal(target, spec["heights_m"]) and not any(np.array_equal(target, p) for p in practice)
            assert all(json.dumps(p.tolist(), separators=(", ", ": ")) in config["task"] for p in practice) and "{" not in config["task"]
            text = (config["task"] + config["phases"]["task"] + " ".join(config["experiment"]["model_constraints"]) + json.dumps(config.get("harness", {}))).lower()
            assert not re.search(r"cohesi|adhesi|stick|clay|friction|particle|sphere|bead|grain|mass|kg|0\.007|1130", text), text
        assert a["harness"] == {"prompt": "minimal", "scene": "a lump of dough on it", "goal": "shaping the dough into target shapes"}
        assert a["simulation"].pop("reconstruction") is False and "reconstruction" not in b["simulation"]
        assert (a["phases"].pop("task_reconstruction"), b["phases"].pop("task_reconstruction")) == (False, True)
        assert a["experiment"]["model_constraints"] == [] and a["experiment"]["evaluation_metrics"] == [] and "reconstruction" not in a["evaluation"]
        assert b["experiment"]["evaluation_metrics"] == ["dynamics", "chamfer", "center_of_mass"] and b["evaluation"].pop("reconstruction")
        assert "keeps zero control" in b["experiment"]["model_constraints"][0]
        for config in (a, b):
            for key in ("model_constraints", "evaluation_metrics", "name"):
                config["experiment"].pop(key)
            config["experiment"]["physical_parameters"].pop("factor")
            config["phases"].pop("task")
            config.pop("task")
        a.pop("harness")
        assert a == b and a["tools"] == {"channel": True} and a["phases"]["task_resets"] is False
        assert a["budget"]["audit_bytes"] == 64 * 2 ** 30


DOUGH_AGENT = """
assert task["phases"]["current"] == "explore" and "begin_task" in task["actions"]
switched = ask(op="begin_task")
assert switched["ok"] and switched["phase"]["name"] == "task"
for q, ticks in STEPS:
    assert ask(op="arm_target", joint_targets=q, gripper_width_m=0., ticks=ticks)["ok"]
report({"phase": switched["phase"]["name"]})
ask(op="finish")
"""


def test_recorded_two_phase_run_outcome(tmp_path):
    """A two-phase run of the real level through the controller with the wave-40 A-1 task statement: the agent begins the task
    and ploughs through the lump (the private plough probe); `analyse` parses the target from the audited statement and scores
    the task-phase states, losing no dough."""
    import tomllib
    from test_phases import run_phased
    config = tomllib.loads((WAVE / "w40-dough-skills-1.toml").read_text())
    manifest = tomllib.loads((ROOT / "environments/panda_small/dough/manifest.toml").read_text())
    (plough,) = [p for p in manifest["arm_probes"] if p["name"] == "plough"]
    steps = [[s["joint_targets"], s["ticks"]] for s in plough["steps"]]
    level = {"source": {"scene": str(ROOT / "environments/panda_small/dough/scene.xml")},
             "evaluation": {"source_dir": str(ROOT / "environments/panda_small"), "source_entrypoint": "dough/scene.xml", "manifest": "dough/manifest.toml"}}
    phases = {"explore_seconds": 300, "task_seconds": 300, "task": config["phases"]["task"], "task_resets": False}
    assert run_phased(tmp_path, DOUGH_AGENT.replace("STEPS", json.dumps(steps)), phases, {"robot": "panda"}, level=level) == {"phase": "task"}
    result = dough.analyse(tmp_path / "run")
    assert result["trigger"] == "begin_task" and result["states"] >= sum(t for _, t in steps)
    assert result["samples"] >= 9 and result["off_table"] == 0 and 0 <= result["iou"] <= 1 and result["best_iou"] >= result["iou"]
    assert np.isclose(result["work_area"] + result["table"] + result["gripper"], 1)
