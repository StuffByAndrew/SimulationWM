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
    h, cover = dough.heights([(X0 + CELL / 2, Y0 + CELL / 2, TOP + R)], R, TOP, (X0, Y0), CELL, (10, 10))
    assert h[0, 0] > 0 and h[1:].max() == 0 and h[:, 1:].max() == 0
    assert np.isclose(h.max(), h[0, 0]) and h[0, 0] < 2 * R and 0 < cover[0, 0] < dough.FILLED


def test_measure_perfect_partial_and_misplaced():
    cells = [(i, j) for i in range(3, 7) for j in range(2, 8)]
    points = layer(cells, layers=2)
    h, _ = dough.heights(points, R, TOP, (X0, Y0), CELL, (10, 10))
    goal = target(cells, float(h[4, 4]))
    perfect = dough.measure(points, np.zeros(len(points), bool), TABLE, CELL, goal)
    assert perfect["iou"] == 1 and perfect["height_error_m"] < .001 and perfect["work_area"] == 1 and perfect["height_within_diameter"] == 1
    half = dough.measure(points, np.arange(len(points)) % 2 == 0, TABLE, CELL, goal)  # half the particles carried
    assert half["gripper"] == .5 and half["work_area"] == .5
    left = [c for c in cells if c[1] < 5]
    part = dough.measure(layer(left, 2), np.zeros(len(layer(left, 2)), bool), TABLE, CELL, goal)
    assert np.isclose(part["iou"], len(left) / len(cells)) and part["height_error_m"] > .005
    assert part["height_within_diameter"] == (.5 if h[4, 4] > 2 * R else 1.)
    moved = points + (.25, 0, 0)  # the same shape on the table beside the work area
    away = dough.measure(moved, np.zeros(len(points), bool), TABLE, CELL, goal)
    assert away["iou"] == 0 and away["table"] == 1 and away["work_area"] == 0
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
