"""Researcher-only outcome of the toy-brick level (environments/panda_small/bricks; manifest [bricks]; design and checks in
docs/environments.md and experiments/validation/bricks-check.py).

A configuration is the public JSON {"bricks": [{"type", "colour", "x", "y", "layer", "rotation"}, ...]} in baseplate stud
coordinates, listed in a legal build order: x, y is the baseplate stud under the brick's stud with the smallest x and y,
rotation 0 puts the brick's long side along world x (90: along y), layer 0 stands on the baseplate and layer k on bricks of
layer k - 1. heights() derives every brick's bottom height from its supports and asserts the stacking is legal.

A target brick is correct in a state when a brick of its type (colour follows the type) is placed as specified and seated:
its origin (bottom centre) within LATERAL_M of the target in x and y and within SEATED_M of the seated height (an unpressed
brick rests on the stud tops, more than a millimetre higher), its yaw within YAW_DEG of the target rotation (modulo the
kind's symmetry), tilted at most TILT_DEG, resting (speed below REST_SPEED_M_S) and in contact with each of its supports (the
baseplate for layer 0, else the bricks matched to its supporting targets). Unmatched bricks over the baseplate are extra.

Post-run (two-phase runs; `python -m sim2sim.bricks RUN_DIR ...` on a Slurm test node): the target is the configuration JSON
in the run's public task-phase statement; the outcome is scored on the final reference state of the task phase, and on every
reference action's end state for the time to the first correct brick (wall seconds from the task phase start to the delivery
of that action, from the run's events.jsonl, one line per delivered action as the audit's delivery_complete events). Printed
as one JSON line per run. Nothing here reaches the agent.
"""
from __future__ import annotations

import base64
import json

import numpy as np

LATERAL_M, SEATED_M, YAW_DEG, TILT_DEG, REST_SPEED_M_S = .001, .0004, 3., 2., .005


def cells(brick, kinds):
    """(x0, y0, x1, y1) stud-cell rectangle (exclusive upper bounds) of a configuration brick."""
    nx, ny, _ = kinds[brick["type"]]
    w, d = (nx, ny) if brick["rotation"] == 0 else (ny, nx)
    return brick["x"], brick["y"], brick["x"] + w, brick["y"] + d


def overlap(a, b, grow=0.):
    return a[0] - grow < b[2] and b[0] - grow < a[2] and a[1] - grow < b[3] and b[1] - grow < a[3]


def supports(config, kinds, k):
    """Indices of the earlier bricks of layer - 1 under brick k."""
    return [j for j in range(k) if config[j]["layer"] == config[k]["layer"] - 1 and overlap(cells(config[j], kinds), cells(config[k], kinds))]


def heights(config, kinds):
    """Bottom height (m above the baseplate top) of every brick, from its supports; asserts the stacking is legal: known
    types, rotation 0 or 90, no two bricks intersect, every brick of layer k >= 1 rests on at least two stud cells of bricks
    of layer k - 1 that all share its bottom height (unsupported cells overhang empty space), and the list is a build order."""
    bottoms = []
    for k, brick in enumerate(config):
        assert brick["type"] in kinds and brick["rotation"] in (0, 90) and brick["layer"] >= 0, brick
        here, below = cells(brick, kinds), supports(config, kinds, k)
        tops = {round(bottoms[j] + kinds[config[j]["type"]][2], 6) for j in below}
        assert len(tops) == (brick["layer"] > 0), (k, brick)
        bottom = tops.pop() if tops else 0.
        assert all(config[j]["layer"] < brick["layer"] - 1 and bottoms[j] + kinds[config[j]["type"]][2] <= bottom + 1e-9
                   for j in range(k) if j not in below and overlap(cells(config[j], kinds), here)), (k, brick)
        area = sum((min(here[2], c[2]) - max(here[0], c[0])) * (min(here[3], c[3]) - max(here[1], c[1])) for c in (cells(config[j], kinds) for j in below))
        assert brick["layer"] == 0 or area >= 2, (k, brick)
        bottoms.append(bottom)
    return bottoms


def targets(config, table):
    """Per configuration brick: its type, world origin (bottom centre, m) and yaw (rad)."""
    kinds, origin, pitch = table["kinds"], np.array(table["origin"]), table["pitch"]
    out = []
    for brick, bottom in zip(config, heights(config, kinds)):
        x0, y0, x1, y1 = cells(brick, kinds)
        out.append({"type": brick["type"], "pos": origin + [pitch * (x0 + x1 - 1) / 2, pitch * (y0 + y1 - 1) / 2, bottom],
                    "yaw": np.radians(brick["rotation"])})
    return out


def addresses(model, table):
    """Per loose brick name: (qpos, dof) start of its free joint."""
    import mujoco
    out = {}
    for name in table["bricks"]:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert body >= 0 and model.body_jntnum[body] == 1 and model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE, name
        joint = model.body_jntadr[body]
        out[name] = (int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))
    return out


def touching(data, a, b):
    """Some geom of set a touches (penetrates) some geom of set b in data's current contacts."""
    return any(g1 in a and g2 in b or g1 in b and g2 in a for (g1, g2), dist in zip(data.contact.geom, data.contact.dist) if dist < 0)


def score(model, data, qpos, qvel, config, table, addr):
    """Correctness of every target brick in one state (module docstring): the matched brick names (None if incorrect, in
    configuration order), their count, the extra bricks over the baseplate, and for each incorrect target the pose errors of
    the unmatched brick of its type nearest to it in x and y (None if none is left)."""
    import mujoco
    data.qpos[:], data.qvel[:] = qpos, qvel
    mujoco.mj_forward(model, data)
    body = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)  # noqa: E731
    geoms = lambda name: set(np.flatnonzero(model.geom_bodyid == body(name)).tolist())  # noqa: E731
    baseplate = {g for g in range(model.ngeom) if (model.geom(g).name or "").startswith(table["baseplate_prefix"])}
    assert baseplate, "no baseplate geoms"
    kinds, matched, misses = table["kinds"], [], []
    for k, target in enumerate(targets(config, table)):
        below = [matched[j] for j in supports(config, kinds, k)]
        support = [baseplate] if config[k]["layer"] == 0 else [None if name is None else geoms(name) for name in below]
        nx, ny, _ = kinds[target["type"]]
        symmetry = np.pi / 2 if nx == ny else np.pi
        found, near = None, None
        for name, kind in table["bricks"].items():
            if kind != target["type"] or name in matched:
                continue
            q, d = addr[name]
            rotation = data.xmat[body(name)].reshape(3, 3)
            yaw_error = (np.arctan2(rotation[1, 0], rotation[0, 0]) - target["yaw"] + symmetry / 2) % symmetry - symmetry / 2
            pose = {"brick": name, "xy_mm": ((qpos[q:q + 2] - target["pos"][:2]) * 1e3).round(3).tolist(), "z_mm": round(float(qpos[q + 2] - target["pos"][2]) * 1e3, 3),
                    "yaw_deg": round(float(np.degrees(yaw_error)), 2), "tilt_deg": round(float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))), 2),
                    "speed_mm_s": round(float(np.linalg.norm(qvel[d:d + 3])) * 1e3, 2),
                    "touching_supports": None not in support and all(touching(data, geoms(name), s) for s in support)}
            if (max(map(abs, pose["xy_mm"])) <= LATERAL_M * 1e3 and abs(pose["z_mm"]) <= SEATED_M * 1e3 and abs(pose["yaw_deg"]) <= YAW_DEG
                    and pose["tilt_deg"] <= TILT_DEG and pose["speed_mm_s"] < REST_SPEED_M_S * 1e3 and pose["touching_supports"]):
                found = name
                break
            if near is None or max(map(abs, pose["xy_mm"])) < max(map(abs, near["xy_mm"])):
                near = pose
        matched.append(found)
        misses.append(None if found else near)
    origin, span = np.array(table["origin"]), table["pitch"] * table["studs"]
    extra = sorted(name for name, (q, _) in addr.items() if name not in matched and qpos[q + 2] > origin[2] - .001
                   and np.all(qpos[q:q + 2] > origin[:2] - table["pitch"] / 2) and np.all(qpos[q:q + 2] < origin[:2] - table["pitch"] / 2 + span))
    return {"matched": matched, "correct": sum(m is not None for m in matched), "extra_on_baseplate": extra, "nearest_misses": misses}


def configuration(statement):
    """The configuration JSON embedded in a task statement (the object that starts with {"bricks")."""
    start = statement.index('{"bricks"')
    value, _ = json.JSONDecoder().raw_decode(statement, start)
    assert statement.count('{"bricks"') == 1 and isinstance(value["bricks"], list) and value["bricks"], "one configuration per statement"
    return value["bricks"]


def _array(state, key):
    value = state["arrays"][key]
    return np.frombuffer(base64.b64decode(value["data_b64"]), dtype=value["dtype"]).reshape(value["shape"])


def outcome(model, config, table, states, task_start_wall, task_wall_seconds):
    """Task-phase outcome from [(wall_elapsed or None, qpos, qvel), ...] (reference action end states in time order, the last
    the final state): the final score, completeness, extras, the correct count after every delivered action ([seconds from the
    task phase start, correct], correct_over_time), the time to the first correct brick and correct bricks per minute."""
    import mujoco
    data, addr = mujoco.MjData(model), addresses(model, table)
    series = [[wall - task_start_wall, score(model, data, qpos, qvel, config, table, addr)["correct"]] for wall, qpos, qvel in states[:-1]
              if wall is not None]
    first = next((t for t, correct in series if correct), None)
    final = score(model, data, states[-1][1], states[-1][2], config, table, addr)
    return {"targets": len(config), "correct": final["correct"], "fraction_correct": final["correct"] / len(config),
            "complete": final["correct"] == len(config), "matched": final["matched"], "extra_on_baseplate": final["extra_on_baseplate"],
            "nearest_misses": final["nearest_misses"],
            "first_correct_s": first, "correct_over_time": series, "task_wall_seconds": task_wall_seconds,
            "correct_per_minute": None if not task_wall_seconds else final["correct"] / (task_wall_seconds / 60)}


def analyse(run_dir):
    """Task-phase outcome of one recorded two-phase run, from its verified audit, source snapshot and events.jsonl."""
    import hashlib
    import tempfile
    import tomllib
    from pathlib import Path
    import mujoco
    from .audit import STATE_EVENTS, read_audit
    from .candidate_history import source_entrypoint
    from .runtime import extract_bundle
    run = Path(run_dir).resolve()
    manifest, started, delivered, ends, final, termination = None, None, [], [], None, None
    for _, event in read_audit(run):
        kind = event.get("kind")
        if kind == "run_start":
            manifest = event["manifest"]
        elif kind == "phase_start" and event["phase"] == "task":
            started = event["wall_elapsed"]
        elif kind == "delivery_complete":
            delivered.append(event["action_id"])
        elif kind == "termination":
            termination = event
        elif started is not None and event.get("world") == "reference":
            state = event.get("after_state") if kind == "action_end" else event.get("state") if kind in STATE_EVENTS else None
            if state and state.get("arrays"):
                final = (_array(state, "qpos"), _array(state, "qvel"))
                if kind == "action_end":
                    ends.append((event["action_id"], *final))
    assert started is not None and final is not None, "the run never began its task phase or recorded no task-phase state"
    lines = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert len(lines) == len(delivered), "events.jsonl does not align with the audit's delivered actions"
    wall = {action: line["wall_elapsed"] for action, line in zip(delivered, lines)}
    source = (run / "source-snapshot.zip").read_bytes()
    assert hashlib.sha256(source).hexdigest() == manifest["source_bundle_sha256"], "source snapshot hash mismatch"
    with tempfile.TemporaryDirectory() as temp:
        extract_bundle(source, temp)
        table = tomllib.loads((Path(temp) / manifest["evaluation"].get("manifest", "manifest.toml")).read_text())["bricks"]
        model = mujoco.MjModel.from_xml_path(str(Path(temp) / source_entrypoint(manifest)))
    config = configuration(manifest["phases"]["task"])
    states = [(wall.get(action), qpos, qvel) for action, qpos, qvel in ends] + [(None, *final)]
    task_seconds = ((termination or {}).get("phases") or {}).get("task_wall_seconds")
    return {"trigger_wall_s": started, **outcome(model, config, table, states, started, task_seconds)}


def main():
    import argparse
    from .candidate_history import require_compute_allocation
    parser = argparse.ArgumentParser(description="Task-phase outcome of toy-brick runs (one JSON line per run).")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    require_compute_allocation()
    for run in args.runs:
        print(json.dumps({"run": run, **analyse(run)}), flush=True)


if __name__ == "__main__":
    main()
