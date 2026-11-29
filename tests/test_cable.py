"""Cable answer metric (src/sim2sim/cable.py) on a small open chain plus a closed loop."""
import json

import mujoco

from sim2sim import cable

SEG = .02


def chain(prefix, n, x):
    """n capsule segments along +x; children on hinge triplets (stiffness 0.05 N m/rad, damping 0.001 N m s/rad)."""
    head = f'<body name="{prefix}_s0" pos="{x} 0 .1"><freejoint/><geom fromto="0 0 0 {SEG} 0 0"/><site name="{prefix}_head"/>'
    inner = "".join(f'<body name="{prefix}_s{i}" pos="{SEG} 0 0"><joint axis="0 1 0"/><joint axis="0 0 1"/><joint axis="1 0 0"/>'
                    f'<geom fromto="0 0 0 {SEG} 0 0"/>' + (f'<site name="{prefix}_tail" pos="{SEG} 0 0"/>' if i == n - 1 else "") for i in range(1, n))
    return head + inner + "</body>" * n


SCENE = f"""<mujoco><default><geom type="capsule" size=".003" mass=".002" friction=".7 .005 .0001"/>
<joint type="hinge" stiffness=".05" damping=".001"/></default>
<worldbody><geom type="plane" size="1 1 .1"/>{chain("cable", 5, 0)}{chain("loop", 4, .3)}</worldbody>
<equality><connect site1="loop_tail" site2="loop_head"/></equality></mujoco>"""
TABLE = {"pieces": ["cable", "loop"]}


class Sim:
    def __init__(self, xml):
        self._model = mujoco.MjModel.from_xml_string(xml)


def test_truth_scores_gaps_and_prior(tmp_path):
    model = Sim(SCENE)._model
    truth = cable.truth(model, TABLE)
    assert [(t["name"], t["closed_loop"], round(t["length_m"], 9), round(t["mass_kg"], 9)) for t in truth] == [
        ("cable", False, .1, .01), ("loop", True, .08, .008)]
    assert abs(truth[0]["bending_stiffness_n_m2"] - .05 * SEG) < 1e-12 and truth[0]["twist_stiffness_n_m2"] == truth[0]["bending_stiffness_n_m2"] and abs(truth[0]["damping_n_m2_s"] - .001 * SEG) < 1e-12
    assert truth[0]["diameter_m"] == .006 and abs(truth[0]["friction"] - .7) < 1e-12
    answer = tmp_path / "parameters.json"
    exact = {"pieces": [{k: t[k] for k in ("closed_loop", *cable.PROPERTIES)} for t in reversed(truth)]}
    answer.write_text(json.dumps(exact))
    result = cable.evaluate(model, answer, TABLE)
    assert result["status"] == "ok" and result["pieces_correct"] and result["per_piece"][1]["answer_index"] == 0
    assert all(result[k + "_mean_log_error"] == 0 for k in cable.PROPERTIES)
    assert not result["prior"]["piece_count_correct"] and result["prior"]["per_piece"][1]["matched"] is False
    assert result["prior"]["per_piece"][1]["length_m_log_error"] is None  # an unmatched piece is a gap, not an error of zero
    exact["pieces"][0]["closed_loop"] = False  # two open pieces: count right, the loop called open
    answer.write_text(json.dumps(exact))
    assert not cable.evaluate(model, answer, TABLE)["pieces_correct"]
    for bad in ("", "[]", '{"pieces": []}', json.dumps({"pieces": [{**exact["pieces"][0], "mass_kg": 0}]}),
                json.dumps({"pieces": [{**exact["pieces"][0], "colour": 1}]})):
        answer.write_text(bad)
        gap = cable.evaluate(model, answer, TABLE)
        assert gap["status"] == "unavailable" and "pieces_correct" not in gap and "prior" in gap
    answer.unlink()
    assert cable.evaluate(model, answer, TABLE)["status"] == "unavailable"


def test_scene_pieces_counts_trees_joined_by_equalities():
    assert cable.scene_pieces(Sim(SCENE)) == 2
    free = "".join(f'<body name="b{i}" pos="{i * SEG} 0 .1"><freejoint/><geom size=".003" fromto="0 0 0 {SEG} 0 0" type="capsule"/></body>'
                   for i in range(4))
    joined = "".join(f'<connect body1="b{i}" body2="b{i + 1}" anchor="{SEG} 0 0"/>' for i in range(3))
    assert cable.scene_pieces(Sim(f"<mujoco><worldbody>{free}</worldbody></mujoco>")) == 4
    assert cable.scene_pieces(Sim(f"<mujoco><worldbody>{free}</worldbody><equality>{joined}</equality></mujoco>")) == 1
