"""Researcher-only outcome of the basket-throw level (environments/panda_small/throw_basket; manifest [throw]; design and
checks in docs/environments.md and experiments/validation/throw-check.py).

Every ball's status in a reference-world state (qpos, qvel), given the basket's placed floor-centre position:
- `basket`: centre inside the basket interior (within `inner_half_width_m` of the basket axis in x and y, between the floor
  top and the rim) and resting (speed below REST_SPEED_M_S); success counts these at the end of the task phase;
- `table`: centre over the table footprint, at most two diameters above the top (on the table or being picked);
- `lost`: centre below the table top and not resting in the basket (on the floor, falling, or still moving in the basket);
- `other`: anywhere else (held or in flight above the table level).
A ball leaves play at its first state with status `lost` or `basket` (it can never come back: the floor is out of reach and
the task phase has no resets). Throws are the balls in order of leaving play, each with its final status; the time of a throw
is when its ball first dropped below the table top, so its resolution is the spacing of the states given.

Post-run (two-phase runs; `python -m sim2sim.throw RUN_DIR ...` on a Slurm test node): the outcome of the task phase from
`sim2sim.audit.task_phase` (its phase_start event's private placement gives the basket position; then every reference-world
state from the restarted task scene to the final state), printed as one JSON line per run. Nothing here reaches the agent.
"""
from __future__ import annotations

import base64
import json

import numpy as np

REST_SPEED_M_S = .05


def addresses(model, table):
    """(qpos, dof) start addresses of each ball's free joint, in table["balls"] order."""
    import mujoco
    result = []
    for name in table["balls"]:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert body >= 0 and model.body_jntnum[body] == 1, name
        joint = model.body_jntadr[body]
        assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE, name
        result.append((int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])))
    return result


def status(qpos, qvel, ball_addresses, table, basket_xyz):
    """Status of every ball (module docstring) in one state."""
    bx, by, bz = basket_xyz
    t, half = table["table"], table["inner_half_width_m"]
    out = []
    for q, d in ball_addresses:
        x, y, z = qpos[q:q + 3]
        over_table = t["x"][0] <= x <= t["x"][1] and t["y"][0] <= y <= t["y"][1]
        inside = abs(x - bx) <= half and abs(y - by) <= half and bz + table["floor_top_m"] <= z <= bz + table["rim_m"]
        if inside and np.linalg.norm(qvel[d:d + 3]) < REST_SPEED_M_S:
            out.append("basket")
        elif over_table and t["top"] <= z <= t["top"] + 4 * table["ball_radius_m"]:
            out.append("table")
        elif z < t["top"]:
            out.append("lost")
        else:
            out.append("other")
    return out


def outcome(states, ball_addresses, table, basket_xyz):
    """Task-phase outcome from its reference states [(time_s, qpos, qvel), ...] in time order: success rate (balls resting in
    the basket at the last state / balls), per-ball status and exit time, and the throws in order of leaving play."""
    states = list(states)
    assert states and all(a[0] <= b[0] for a, b in zip(states, states[1:])), "states must be non-empty and in time order"
    names, exits = table["balls"], {}
    for time_s, qpos, qvel in states:
        for name, s in zip(names, status(qpos, qvel, ball_addresses, table, basket_xyz)):
            if s in ("lost", "basket") and name not in exits:
                exits[name] = float(time_s)
    final = dict(zip(names, status(states[-1][1], states[-1][2], ball_addresses, table, basket_xyz)))
    throws = [{"ball": name, "time_s": exits[name], "outcome": final[name]} for name in sorted(exits, key=exits.get)]
    times = [states[0][0]] + [t["time_s"] for t in throws]
    in_basket = sum(s == "basket" for s in final.values())
    return {"in_basket": in_basket, "success_rate": in_basket / len(names), "throws_attempted": len(throws),
            "first_throw_success": throws[0]["outcome"] == "basket" if throws else None,
            "throws_to_first_hit": next((i + 1 for i, t in enumerate(throws) if t["outcome"] == "basket"), None),
            "time_per_throw_s": float(np.mean(np.diff(times))) if throws else None,
            "final": final, "throws": throws}


def _array(state, key):
    value = state["arrays"][key]
    return np.frombuffer(base64.b64decode(value["data_b64"]), dtype=value["dtype"]).reshape(value["shape"])


def task_outcome(events, ball_addresses, table):
    """outcome() of a task phase from sim2sim.audit.task_phase events: the phase_start event (its placement locates the basket),
    then reference state events in order. States without arrays (none in a lock-step run) are skipped."""
    events = iter(events)
    start = next(events)
    assert start["kind"] == "phase_start" and start["phase"] == "task", start.get("kind")
    (basket,) = [p["pos"] for p in start["placement"] if p["body"] == table["basket"]]
    states = [(e["state"]["time"], _array(e["state"], "qpos"), _array(e["state"], "qvel")) for e in events if (e.get("state") or {}).get("arrays")]
    assert states, "the task phase recorded no reference state"
    return {"basket_position": basket, "trigger": start.get("trigger"), "states": len(states),
            "task_start_time_s": states[0][0], "final_time_s": states[-1][0], **outcome(states, ball_addresses, table, basket)}


def analyse(run_dir):
    """Task-phase outcome of one recorded two-phase run, from its verified audit and source snapshot."""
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
        table = tomllib.loads((Path(temp) / manifest["evaluation"].get("manifest", "manifest.toml")).read_text())["throw"]
        model = mujoco.MjModel.from_xml_path(str(Path(temp) / source_entrypoint(manifest)))
    return task_outcome(task_phase(run), addresses(model, table), table)


def main():
    import argparse
    from .candidate_history import require_compute_allocation
    parser = argparse.ArgumentParser(description="Task-phase outcome of basket-throw runs (one JSON line per run).")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    require_compute_allocation()
    for run in args.runs:
        print(json.dumps({"run": run, **analyse(run)}), flush=True)


if __name__ == "__main__":
    main()
