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
"""
from __future__ import annotations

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
            "time_per_throw_s": float(np.mean(np.diff(times))) if throws else None,
            "final": final, "throws": throws}
