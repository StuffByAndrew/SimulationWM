"""Cable-tangle answer metric `cable` (researcher-only; levels from experiments/validation/cable-scenes.py).

The agent states in parameters.json how many separate pieces of cable lie on the table and, per piece, whether it is a
closed loop and its length, diameter, mass, bending stiffness, surface friction and damping. Truth comes from the fresh
source scene: each piece named in the private manifest [cable] table is a chain of `<prefix>_s<i>` capsule bodies (hinge
triplets carry its bending stiffness k = EI / l and damping d = c / l per joint of segment length l), closed when a connect
equality joins its last segment to its first. The hinge triplets are isotropic, so the twist stiffness GJ (N m², torque per
twist rate) is k·l as well. Pieces are matched by open/closed, then length; each matched property scores
|ln(answer / truth)|. A missing or malformed answer is a gap (status unavailable), never a zero. The same scoring applies to
PRIOR, a typical-cable answer (a generic USB cable) that every result carries as its baseline. For a scene submission,
`scene_pieces` counts the candidate's separate pieces (movable bodies joined by kinematic trees or equalities).
"""
from __future__ import annotations

import json
import math

ANSWER = "parameters.json"
PROPERTIES = {"length_m": "m", "diameter_m": "m", "mass_kg": "kg", "bending_stiffness_n_m2": "N m^2", "twist_stiffness_n_m2": "N m^2",
              "friction": "", "damping_n_m2_s": "N m^2 s"}
PRIOR = {"pieces": [{"closed_loop": False, "length_m": 1.0, "diameter_m": .004, "mass_kg": .025, "bending_stiffness_n_m2": 2e-4,
                     "twist_stiffness_n_m2": 1.5e-4, "friction": .5, "damping_n_m2_s": 1e-5}]}  # one generic USB cable: 1 m, 4 mm, 25 g
CLOSED_MISMATCH = 100.  # matching cost of pairing a loop with an open piece: only when no same-kind piece is left


def parse(answer):
    """The validated piece list of an answer object; raises ValueError naming the first problem."""
    if not isinstance(answer, dict) or set(answer) != {"pieces"} or not isinstance(answer["pieces"], list) or not answer["pieces"]:
        raise ValueError('answer must be {"pieces": [one object per piece, at least one]}')
    for piece in answer["pieces"]:
        if not isinstance(piece, dict) or set(piece) != {"closed_loop", *PROPERTIES} or type(piece["closed_loop"]) is not bool:
            raise ValueError("each piece needs exactly closed_loop (true or false) and " + ", ".join(PROPERTIES))
        for key in PROPERTIES:
            value = piece[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a positive finite number")
    return [{"closed_loop": piece["closed_loop"], **{key: float(piece[key]) for key in PROPERTIES}} for piece in answer["pieces"]]


def truth(model, table):
    """Per-piece true values of the compiled source model for the manifest [cable] pieces (body-name prefixes)."""
    import mujoco
    import numpy as np
    pieces = []
    for prefix in table["pieces"]:
        bodies = []
        while (body := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_s{len(bodies)}")) >= 0:
            bodies.append(body)
        assert len(bodies) >= 3, f"cable piece {prefix} has no segment chain"
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies]
        segment = float(np.linalg.norm(model.body_pos[bodies[1]]))
        assert len(geoms) == len(bodies) and all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE for g in geoms)
        assert np.allclose(np.linalg.norm(model.body_pos[bodies[1:]], axis=1), segment) and np.allclose(model.geom_size[geoms, 1] * 2, segment)
        joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] in bodies[1:]]
        assert len(joints) == 3 * (len(bodies) - 1) and all(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in joints)
        stiffness, damping = model.jnt_stiffness[joints], model.dof_damping[model.jnt_dofadr[joints]]
        assert np.allclose(stiffness, stiffness[0]) and np.allclose(damping, damping[0]), f"{prefix}: non-uniform joints"
        closed = [e for e in range(model.neq) if int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_CONNECT)
                  and int(model.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE)
                  and {model.site_bodyid[model.eq_obj1id[e]], model.site_bodyid[model.eq_obj2id[e]]} == {bodies[0], bodies[-1]}]
        pieces.append({"name": prefix, "closed_loop": bool(closed), "length_m": segment * len(bodies),
                       "diameter_m": float(2 * model.geom_size[geoms[0], 0]), "mass_kg": float(model.body_mass[bodies].sum()),
                       "bending_stiffness_n_m2": float(stiffness[0] * segment),
                       "twist_stiffness_n_m2": float(stiffness[0] * segment), "friction": float(model.geom_friction[geoms[0], 0]),
                       "damping_n_m2_s": float(damping[0] * segment)})
    return pieces


def score(pieces, true_pieces):
    """Count and per-piece open/closed correctness, and |ln(answer/truth)| per property of each matched truth piece."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    cost = np.array([[CLOSED_MISMATCH * (a["closed_loop"] != t["closed_loop"]) + abs(math.log(a["length_m"] / t["length_m"]))
                      for t in true_pieces] for a in pieces])
    rows, cols = linear_sum_assignment(cost)
    matched = {int(c): int(r) for r, c in zip(rows, cols)}
    records = []
    for index, t in enumerate(true_pieces):
        a = pieces[matched[index]] if index in matched else None
        records.append({"name": t["name"], "matched": a is not None, "answer_index": matched.get(index),
                        "closed_loop_correct": a is not None and a["closed_loop"] == t["closed_loop"],
                        **{key + "_log_error": abs(math.log(a[key] / t[key])) if a else None for key in PROPERTIES}})
    count_correct = len(pieces) == len(true_pieces)
    return {"piece_count": len(pieces), "true_piece_count": len(true_pieces), "piece_count_correct": count_correct,
            "pieces_correct": count_correct and all(r["closed_loop_correct"] for r in records), "per_piece": records,
            **{key + "_mean_log_error": float(np.mean([r[key + "_log_error"] for r in records if r["matched"]])) for key in PROPERTIES}}


def evaluate(model, answer_path, table):
    """The answer's scores (or an unavailable gap with its reason) and the typical-cable prior's, against the source truth."""
    true_pieces = truth(model, table)
    result = {"truth": true_pieces, "prior": score(parse(PRIOR), true_pieces)}
    try:
        pieces = parse(json.loads(answer_path.read_text()))
    except (OSError, ValueError) as exc:  # missing file, invalid JSON (JSONDecodeError is a ValueError) or schema violation
        return {**result, "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"[:500]}
    return {**result, "status": "ok", "answer": pieces, **score(pieces, true_pieces)}


def scene_pieces(sim):
    """Separate pieces of a compiled scene: movable (non-mocap, not world-welded) kinematic trees, merged when an authored
    connect, weld or two-joint equality, or a flex, joins them. The evaluator's `_grasp_` handles never count."""
    import mujoco
    model = sim._model
    roots = {int(model.body_rootid[b]) for b in range(1, model.nbody) if model.body_weldid[b] != 0 and model.body_mocapid[b] < 0}
    parent = {root: root for root in roots}

    def find(root):
        while parent[root] != root:
            root = parent[root]
        return root

    def join(bodies):
        found = [find(int(model.body_rootid[b])) for b in bodies if int(model.body_rootid[b]) in parent]
        for other in found[1:]:
            parent[other] = found[0]
    for e in range(model.neq):
        objects, kind = (int(model.eq_obj1id[e]), int(model.eq_obj2id[e])), int(model.eq_type[e])
        if model.equality(e).name.startswith("_grasp_"):
            continue
        if kind in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            join([model.site_bodyid[o] for o in objects] if int(model.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE) else objects)
        elif kind == int(mujoco.mjtEq.mjEQ_JOINT) and objects[1] >= 0:
            join([model.jnt_bodyid[o] for o in objects])
    for flex in range(model.nflex):
        join(model.flex_vertbodyid[model.flex_vertadr[flex]:model.flex_vertadr[flex] + model.flex_vertnum[flex]])
    return len({find(root) for root in roots})
