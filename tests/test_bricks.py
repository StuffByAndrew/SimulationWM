"""Toy-brick level (sim2sim.bricks, wave 39 configs, minimal prompt scene/goal). Native MuJoCo and the controller: Slurm only."""
import importlib.util
import json
import re
import tomllib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from sim2sim import bricks

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "environments/panda_small/bricks/scene.xml"
TABLE = tomllib.loads(SCENE.with_name("manifest.toml").read_text())["bricks"]
WAVE = ROOT / "experiments/configs/wave39-20261130"
spec = importlib.util.spec_from_file_location("bricks_scenes", ROOT / "experiments/validation/bricks-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def test_minimal_prompt_takes_scene_and_goal_together():
    from sim2sim.runtime import RuntimeFailure, minimal_prompt
    assert minimal_prompt({}) is False and minimal_prompt({"harness": {"prompt": "minimal"}}) is True
    assert minimal_prompt({"harness": {"prompt": "minimal", "scene": "toy bricks", "goal": "building"}}) is True
    for harness in ({"prompt": "minimal", "scene": "toy bricks"}, {"prompt": "minimal", "scene": "x", "goal": " "},
                    {"prompt": "minimal", "scene": "x", "goal": "y", "extra": "z"}, {"scene": "x", "goal": "y"}):
        with pytest.raises(RuntimeFailure, match="harness"):
            minimal_prompt({"harness": harness})


def test_wave39_pairs_differ_only_in_the_condition_and_hide_dimensions():
    """A-k and B-k differ only in the condition's lines; the task configuration is legal, held out from the practice ones and
    shared by the pair; no text states a dimension."""
    practice = [bricks.configuration(text) for text in re.findall(r'\(\d\) (\{"bricks".*?\]\})', tomllib.loads((WAVE / "w39-bricks-skills-1.toml").read_text())["task"])]
    assert len(practice) == 3 and [p for p in practice] == [gen.generate(s) for s in gen.PRACTICE_SEEDS]
    seen = [gen.canonical(p) for p in practice]
    for k, seed in enumerate(gen.task_seeds(), 1):
        a, b = (tomllib.loads((WAVE / f"w39-bricks-{arm}-{k}.toml").read_text()) for arm in ("skills", "model"))
        target = bricks.configuration(a["phases"]["task"])
        assert target == bricks.configuration(b["phases"]["task"]) == gen.generate(seed) and gen.canonical(target) not in seen
        seen.append(gen.canonical(target))
        bricks.heights(target, TABLE["kinds"])
        assert a["harness"] == {"prompt": "minimal", "scene": "toy building bricks and a baseplate", "goal": "assembling new structures from the bricks"}
        assert a["simulation"].pop("reconstruction") is False and "reconstruction" not in b["simulation"]
        assert (a["phases"].pop("task_reconstruction"), b["phases"].pop("task_reconstruction")) == (False, True)
        assert a["experiment"]["model_constraints"] == [] and a["experiment"]["evaluation_metrics"] == [] and "reconstruction" not in a["evaluation"]
        assert b["experiment"]["evaluation_metrics"] == ["dynamics", "chamfer", "center_of_mass", "objects"] and b["evaluation"].pop("reconstruction")
        for config in (a, b):
            for key in ("model_constraints", "evaluation_metrics", "name"):
                config["experiment"].pop(key)
            config["experiment"]["physical_parameters"].pop("factor")
            config["phases"].pop("task")
            config.pop("task")
        a.pop("harness")
        assert a == b and a["tools"] == {"channel": True} and a["phases"]["task_resets"] is False
    for path in WAVE.glob("*.toml"):
        text = path.read_text().split("[inference]")[0]
        assert not re.search(r"\d\s*mm|millimet|0\.00[0-9]|pitch|9\.6|3\.2|4\.8", text.split("task = ")[1]), path


def place(model, config, names):
    """qpos with config's bricks seated at their targets (names in order), the rest at the initial layout."""
    addr = bricks.addresses(model, TABLE)
    qpos = model.qpos0.copy()
    for target, name in zip(bricks.targets(config, TABLE), names):
        q = addr[name][0]
        qpos[q:q + 7] = [*target["pos"], np.cos(target["yaw"] / 2), 0, 0, np.sin(target["yaw"] / 2)]
    return qpos


def test_score_counts_none_some_all_and_rejects_unseated_shifted_and_extra():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data, addr = mujoco.MjData(model), bricks.addresses(model, TABLE)
    config = gen.generate(gen.task_seeds()[0])
    loose = {kind: [n for n, *_ in gen.LOOSE if gen.kind_of(n) == kind] for kind in gen.KINDS}
    names = [loose[b["type"]].pop(0) for b in config]
    still = np.zeros(model.nv)
    score = lambda qpos: bricks.score(model, data, qpos, still, config, TABLE, addr)  # noqa: E731
    assert score(model.qpos0.copy())["correct"] == 0
    assert score(place(model, config, names[:2]))["matched"] == names[:2] + [None] * (len(config) - 2)
    full = score(place(model, config, names))
    assert full["correct"] == len(config) and full["extra_on_baseplate"] == []
    q = addr[names[0]][0]
    for change, value in ((2, .0015), (0, TABLE["pitch"] / 2), (0, .0012)):  # resting on the stud tops; half a stud off; 1.2 mm off
        moved = place(model, config, names)
        moved[q + change] += value
        assert score(moved)["matched"][0] is None
    extra = place(model, config, names)
    spare = next(name for name in TABLE["bricks"] if name not in names)
    extra[addr[spare][0]:addr[spare][0] + 3] = np.array(TABLE["origin"]) + [TABLE["pitch"] * 8.5, TABLE["pitch"] * .5, 0]
    assert score(extra)["extra_on_baseplate"] == [spare]
    moving = still.copy()
    moving[addr[names[0]][1]] = .05
    assert bricks.score(model, data, place(model, config, names), moving, config, TABLE, addr)["matched"][0] is None
    states = [(10., model.qpos0.copy(), still), (25., place(model, config, names[:1]), still), (40., place(model, config, names), still),
              (None, place(model, config, names), still)]
    result = bricks.outcome(model, config, TABLE, states, 5., 120.)
    assert result["complete"] and result["first_correct_s"] == 20. and result["correct_per_minute"] == len(config) / 2
    assert result["correct_over_time"] == [[5., 0], [20., 1], [35., len(config)]]


def test_configuration_parses_the_one_embedded_json():
    statement = 'Assemble: {"bricks": [{"type": "brick_2x2", "colour": "blue", "x": 1, "y": 2, "layer": 0, "rotation": 0}]} Then finish.'
    assert bricks.configuration(statement) == [{"type": "brick_2x2", "colour": "blue", "x": 1, "y": 2, "layer": 0, "rotation": 0}]
    with pytest.raises(AssertionError):
        bricks.configuration(statement + " " + statement)
    with pytest.raises(AssertionError):  # a layer-1 brick with nothing under it
        bricks.heights([{"type": "brick_2x2", "colour": "blue", "x": 1, "y": 2, "layer": 1, "rotation": 0}], TABLE["kinds"])


WAVE39_AGENT = r'''
sys.path[:0] = [EXAMPLES]
import sandbox_agent
from sim2sim.client import Client
client = Client.__new__(Client)
client.reader, client.writer, client.task = sys.stdin, sys.stdout, json.loads(json.dumps(task))
client.task["inference"]["enabled"] = True  # no model here: only the harness's own launch check reads it
loop = sandbox_agent.Agent(client, workspace=__import__("pathlib").Path(OUT) / "workspace")
(__import__("pathlib").Path(OUT) / "harness.json").write_text(json.dumps({"task": task, "system": loop.system, "tools": loop.tools,
    "message": loop.task_message["content"][0]["text"]}))
report({"done": True})
ask(op="finish")
'''


def test_wave39_skills_task_and_minimal_prompt_with_the_bricks_sentence(tmp_path):
    """The generated A config through the controller (local stand-ins for containers) and the real harness: the task carries
    [harness] with scene and goal, and the system prompt is the minimal one with only its first sentence changed."""
    from sim2sim.experiments import load_experiment
    from test_phases import run_phased
    path = WAVE / "w39-bricks-skills-1.toml"
    config = tomllib.loads(path.read_text())
    load_experiment(path)
    module = importlib.util.spec_from_file_location("sandbox_agent", ROOT / "examples/sandbox_agent.py")
    agent = importlib.util.module_from_spec(module)
    module.loader.exec_module(agent)
    level = {"task": config["task"], "source": {"scene": str(ROOT / config["source"]["scene"])}, "tools": config["tools"], "harness": config["harness"],
             "evaluation": {**config["evaluation"], "source_dir": str(ROOT / config["evaluation"]["source_dir"])}}
    script = WAVE39_AGENT.replace("EXAMPLES", repr(str(ROOT / "examples"))).replace("OUT", repr(str(tmp_path)))
    assert run_phased(tmp_path, script, config["phases"], config["simulation"], level=level) == {"done": True}
    seen = json.loads((tmp_path / "harness.json").read_text())
    assert seen["task"]["harness"] == config["harness"]
    assert seen["system"] == agent.SYSTEM_MINIMAL.replace("balls on it", config["harness"]["scene"]).replace("throwing the balls to targets", config["harness"]["goal"])
    assert seen["message"].startswith(config["task"] + "\n\n{\"actions\":") and [tool["name"] for tool in seen["tools"]] == list(agent.MINIMAL_TOOLS)
    assert [word for word in ("mujoco", "mjcf", "scene.xml", "submit", "reconstruction") if word in (seen["system"] + seen["message"]).lower()] == []
