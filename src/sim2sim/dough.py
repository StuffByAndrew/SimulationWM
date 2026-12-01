"""Researcher-only outcome of the dough-shaping level (environments/panda_small/dough; manifest [dough]; design, checks and evals
card in docs/level-designs/dough-shaping-20261130.md and docs/environments.md).

The dough is a particle aggregate (sphere bodies named `<prefix><k>`). A target is a public JSON spec (the task statement carries
it): `{"cell_m": c, "heights_m": [[...], ...]}`, row i spanning world y in [y0 + i c, y0 + (i + 1) c] and column j spanning x in
[x0 + j c, x0 + (j + 1) c], where (x0, y0) is the work area's corner with the smallest x and y; heights above the table top.

Measures of one reference state, on the target grid extended by whole cells over the table:
- cell height: the mean, over SAMPLES x SAMPLES points of the cell, of the dough height there: the top of the highest particle
  whose centre is within COVER radii horizontally (0 where none is); a cell is occupied when at least FILLED of its points
  are covered;
- `iou`: occupied cells vs the target's nonzero cells (dough anywhere on the table counts); the pre-registered primary. On the
  4 cm grid one cell moves it by about 0.1, and a thin smear occupies a cell as fully as the wanted height does;
- secondaries added after wave 40 ran (2026-11-30, for those two limits; report them as post hoc): `point_iou`, the same IoU
  over the SAMPLES x SAMPLES points of every cell (covered vs inside a target cell), and `volume_iou`, the height-map overlap
  sum(min(h, target)) / sum(max(h, target)) over those points, which a smear or lost dough lowers;
- `height_error_m`: mean |cell height - target height| over the union of occupied and target cells; `height_within_diameter`:
  the fraction of those cells within one particle diameter of the target height (the resolution the dough allows);
- mass fractions (equal particles): `work_area` (centre over the marked square), `table` (elsewhere on the table), `off_table`
  (centre off the table footprint or below its top), `gripper` (carried: particles in contact components, gap contacts
  included, that touch the robot and no other body). Carried particles are left out of the height map.
Over a task phase (states every SAMPLE_S of scene time, and the last): final measures, best IoU and the scene time it was first
reached, the most dough ever carried, and scraper visits (separate sampled intervals in which the robot touches the scraper).

Post-run: `python -m sim2sim.dough RUN_DIR ...` on a Slurm compute node prints one JSON line per run from the verified audit
(`sim2sim.audit.task_phase`) and the source snapshot; the target is parsed from the run's own task-phase statement.
"""
from __future__ import annotations

import base64
import json

import numpy as np

SAMPLES, FILLED, SAMPLE_S, COVER = 5, .5, 1., 2 ** .5


def parse_target(statement):
    """The target spec embedded in a task statement (its only JSON object)."""
    spec = json.loads(statement[statement.index("{"):statement.rindex("}") + 1])
    heights = np.asarray(spec["heights_m"], float)
    assert set(spec) == {"cell_m", "heights_m"} and heights.ndim == 2 and (heights >= 0).all() and heights.any(), spec
    return float(spec["cell_m"]), heights


def grid(table, cell, shape):
    """(origin x, y; shape; offset of the target grid) of the target grid extended by whole cells over the table footprint."""
    (cx, cy), half = table["area_centre"], table["area_half_width"]
    x0, y0 = cx - half, cy - half
    assert np.allclose(np.array(shape) * cell, 2 * half), "the target grid must cover the work area exactly"
    (tx0, tx1), (ty0, ty1) = table["table_x"], table["table_y"]
    left, below = int(np.ceil((x0 - tx0) / cell)), int(np.ceil((y0 - ty0) / cell))
    cols = left + shape[1] + int(np.ceil((tx1 - x0) / cell - shape[1]))
    rows = below + shape[0] + int(np.ceil((ty1 - y0) / cell - shape[0]))
    return (x0 - left * cell, y0 - below * cell), (rows, cols), (below, left)


def heights(points, radius, top, origin, cell, shape):
    """Per cell (rows along y, columns along x): the mean dough height above top over its sample points, and the covered
    fraction of them. The dough is taken as a continuum over its particles: a point is covered when a particle centre lies
    within COVER radii horizontally (half the diagonal of a cubic packing cell, so a packed layer covers every point between
    its spheres), and its height is the highest such particle's top."""
    rows, cols = shape
    offsets = (np.arange(SAMPLES) + .5) / SAMPLES * cell
    xs = origin[0] + (np.arange(cols)[:, None] * cell + offsets).ravel()
    ys = origin[1] + (np.arange(rows)[:, None] * cell + offsets).ravel()
    h, reach = np.zeros((len(ys), len(xs))), COVER * radius
    for x, y, z in points:
        i0, i1 = np.searchsorted(ys, [y - reach, y + reach])
        j0, j1 = np.searchsorted(xs, [x - reach, x + reach])
        d2 = (ys[i0:i1, None] - y) ** 2 + (xs[None, j0:j1] - x) ** 2
        h[i0:i1, j0:j1] = np.maximum(h[i0:i1, j0:j1], np.where(d2 <= reach ** 2, z + radius - top, 0))
    blocks = h.reshape(rows, SAMPLES, cols, SAMPLES)
    return blocks.mean((1, 3)), (blocks > 0).mean((1, 3)), h


def measure(points, carried, table, cell, target):
    """Measures of one state (module docstring): points (n, 3) particle centres, carried (n,) bool."""
    points, carried = np.asarray(points, float), np.asarray(carried, bool)
    (tx0, tx1), (ty0, ty1), top, r = table["table_x"], table["table_y"], table["top"], table["radius"]
    (cx, cy), half = table["area_centre"], table["area_half_width"]
    x, y, z = points.T
    on_table = (tx0 <= x) & (x <= tx1) & (ty0 <= y) & (y <= ty1) & (z >= top)
    in_area = on_table & (np.abs(x - cx) <= half) & (np.abs(y - cy) <= half)
    origin, shape, (bi, bj) = grid(table, cell, target.shape)
    h, cover, at_points = heights(points[on_table & ~carried], r, top, origin, cell, shape)
    goal = np.zeros(shape)
    goal[bi:bi + target.shape[0], bj:bj + target.shape[1]] = target
    occupied, wanted = cover >= FILLED, goal > 0
    union = occupied | wanted
    goal_points = np.repeat(np.repeat(goal, SAMPLES, 0), SAMPLES, 1)
    n = len(points)
    return {"iou": float((occupied & wanted).sum() / union.sum()),
            "point_iou": float(((at_points > 0) & (goal_points > 0)).sum() / ((at_points > 0) | (goal_points > 0)).sum()),
            "volume_iou": float(np.minimum(at_points, goal_points).sum() / np.maximum(at_points, goal_points).sum()),
            "height_error_m": float(np.abs(h - goal)[union].mean()),
            "height_within_diameter": float((np.abs(h - goal)[union] <= 2 * r).mean()),
            "work_area": float((in_area & ~carried).sum() / n), "table": float((on_table & ~in_area & ~carried).sum() / n),
            "off_table": float((~on_table & ~carried).sum() / n), "gripper": float(carried.sum() / n)}


def contacts(model, data, particles, robot):
    """(carried mask over particles, robot touches the scraper) from the current contacts (mj_forward done)."""
    index = {int(b): k for k, b in enumerate(particles)}
    parent = list(range(len(particles)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    touches_robot, touches_other, scraper = set(), set(), False
    for c in data.contact[:data.ncon]:
        a, b = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
        ia, ib = index.get(a), index.get(b)
        if ia is not None and ib is not None:
            parent[find(ia)] = find(ib)
        for i, other, geom in ((ia, b, c.geom2), (ib, a, c.geom1)):
            if i is not None and other not in index:
                (touches_robot if robot[other] else touches_other).add(i)
        if (robot[a] and model.geom(c.geom2).name == "scraper") or (robot[b] and model.geom(c.geom1).name == "scraper"):
            scraper = scraper or c.dist < 0
    groups = {}
    for k in range(len(particles)):
        groups.setdefault(find(k), set()).add(k)
    carried = np.zeros(len(particles), bool)
    for members in groups.values():
        if members & touches_robot and not members & touches_other:
            carried[list(members)] = True
    return carried, scraper


class Scorer:
    """Measures states of one model (the source scene): set_state(qpos), then measure."""

    def __init__(self, model, table):
        import mujoco
        self.mujoco, self.model, self.table = mujoco, model, table
        self.data = mujoco.MjData(model)
        names = [model.body(b).name for b in range(model.nbody)]
        self.particles = np.array([b for b, name in enumerate(names) if name.startswith(table["prefix"])])
        assert len(self.particles) == table["particles"], (len(self.particles), table["particles"])
        base = names.index("link0")
        self.robot = model.body_rootid == base

    def state(self, qpos):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = 0
        self.mujoco.mj_forward(self.model, self.data)
        carried, scraper = contacts(self.model, self.data, self.particles, self.robot)
        return self.data.xpos[self.particles].copy(), carried, scraper

    def measure(self, qpos, cell, target):
        points, carried, scraper = self.state(qpos)
        return {**measure(points, carried, self.table, cell, target), "scraper_contact": scraper}


def outcome(states, scorer, cell, target):
    """Task-phase outcome from reference states [(time_s, qpos), ...] in time order (every SAMPLE_S of scene time is measured,
    and the last state; iou_over_time lists each measurement as [scene seconds from the first state, IoU])."""
    states = list(states)
    assert states and all(a[0] <= b[0] for a, b in zip(states, states[1:])), "states must be non-empty and in time order"
    sampled, due = [], states[0][0]
    for k, (time_s, qpos) in enumerate(states):
        if time_s >= due or k == len(states) - 1:
            sampled.append((time_s, scorer.measure(qpos, cell, target)))
            due = time_s + SAMPLE_S
    best = max(m["iou"] for _, m in sampled)
    first = next(t for t, m in sampled if m["iou"] >= best - 1e-9)
    visits = sum(m["scraper_contact"] and not (k and sampled[k - 1][1]["scraper_contact"]) for k, (_, m) in enumerate(sampled))
    final = {key: value for key, value in sampled[-1][1].items() if key != "scraper_contact"}
    return {**final, "best_iou": best, "time_to_best_iou_s": first - states[0][0], "max_gripper": max(m["gripper"] for _, m in sampled),
            "scraper_visits": int(visits), "samples": len(sampled), "scene_seconds": states[-1][0] - states[0][0],
            "iou_over_time": [[t - states[0][0], m["iou"]] for t, m in sampled]}


def _qpos(state):
    value = state["arrays"]["qpos"]
    return np.frombuffer(base64.b64decode(value["data_b64"]), dtype=value["dtype"]).reshape(value["shape"])


def task_outcome(events, scorer, cell, target):
    """outcome() of a task phase from sim2sim.audit.task_phase events (phase_start, then reference state events in order)."""
    events = iter(events)
    start = next(events)
    assert start["kind"] == "phase_start" and start["phase"] == "task", start.get("kind")
    states = [(e["state"]["time"], _qpos(e["state"])) for e in events if (e.get("state") or {}).get("arrays")]
    assert states, "the task phase recorded no reference state"
    return {"trigger": start.get("trigger"), "states": len(states), **outcome(states, scorer, cell, target)}


def analyse(run_dir):
    """Task-phase outcome of one recorded two-phase run, from its verified audit, source snapshot and task statement."""
    import hashlib
    import tempfile
    import tomllib
    from pathlib import Path
    import mujoco
    from .audit import read_audit, task_phase
    from .candidate_history import source_entrypoint
    from .runtime import extract_bundle
    run = Path(run_dir).resolve()
    manifest = next(event["manifest"] for _, event in read_audit(run) if event.get("kind") == "run_start")
    source = (run / "source-snapshot.zip").read_bytes()
    assert hashlib.sha256(source).hexdigest() == manifest["source_bundle_sha256"], "source snapshot hash mismatch"
    with tempfile.TemporaryDirectory() as temp:
        extract_bundle(source, temp)
        table = tomllib.loads((Path(temp) / manifest["evaluation"].get("manifest", "manifest.toml")).read_text())["dough"]
        model = mujoco.MjModel.from_xml_path(str(Path(temp) / source_entrypoint(manifest)))
    cell, target = parse_target(manifest["phases"]["task"])
    return task_outcome(task_phase(run), Scorer(model, table), cell, target)


def main():
    import argparse
    from .candidate_history import require_compute_allocation
    parser = argparse.ArgumentParser(description="Task-phase outcome of dough-shaping runs (one JSON line per run).")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    require_compute_allocation()
    for run in args.runs:
        print(json.dumps({"run": run, **analyse(run)}), flush=True)


if __name__ == "__main__":
    main()
