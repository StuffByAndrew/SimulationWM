"""Basket-throw outcome (sim2sim.throw). The recorded-run test runs native MuJoCo: Slurm only."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sim2sim import throw
from sim2sim.audit import task_phase

TABLE = {"balls": ["a", "b", "c"], "ball_radius_m": .02, "inner_half_width_m": .1, "floor_top_m": .012, "rim_m": .132,
         "table": {"x": [-.38, .38], "y": [-.42, .26], "top": .4}}
ADDRESSES = [(0, 0), (7, 6), (14, 12)]  # three free joints
BASKET = (0., .65, -.3)
ON_TABLE, IN_BASKET, FLOOR, HELD = (0., -.2, .42), (.03, .62, -.268), (.6, .2, -.28), (0., -.1, 1.)


def state(*positions, speed=0.):
    qpos, qvel = np.zeros(21), np.zeros(18)
    for (q, d), p in zip(ADDRESSES, positions):
        qpos[q:q + 3], qpos[q + 3] = p, 1.
        qvel[d] = speed
    return qpos, qvel


def test_status_categories():
    assert throw.status(*state(ON_TABLE, IN_BASKET, FLOOR), ADDRESSES, TABLE, BASKET) == ["table", "basket", "lost"]
    assert throw.status(*state(HELD, IN_BASKET, IN_BASKET, speed=1.), ADDRESSES, TABLE, BASKET) == ["other", "lost", "lost"]
    beside = (IN_BASKET[0] + .11, *IN_BASKET[1:])  # outside the interior: on the floor next to the basket
    assert throw.status(*state(beside, ON_TABLE, ON_TABLE), ADDRESSES, TABLE, BASKET) == ["lost", "table", "table"]


def test_outcome_counts_and_throw_order():
    none = [(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (5., *state(ON_TABLE, ON_TABLE, ON_TABLE))]
    result = throw.outcome(none, ADDRESSES, TABLE, BASKET)
    assert result["in_basket"] == 0 and result["throws_attempted"] == 0 and result["first_throw_success"] is None
    states = [(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (10., *state(ON_TABLE, HELD, FLOOR)), (30., *state(IN_BASKET, HELD, FLOOR)),
              (40., *state(IN_BASKET, IN_BASKET, FLOOR))]
    result = throw.outcome(states, ADDRESSES, TABLE, BASKET)
    assert result["in_basket"] == 2 and abs(result["success_rate"] - 2 / 3) < 1e-12
    assert [(t["ball"], t["time_s"], t["outcome"]) for t in result["throws"]] == [("c", 10., "lost"), ("a", 30., "basket"), ("b", 40., "basket")]
    assert result["first_throw_success"] is False and abs(result["time_per_throw_s"] - 40 / 3) < 1e-12 and result["throws_to_first_hit"] == 2
    full = throw.outcome([(0., *state(ON_TABLE, ON_TABLE, ON_TABLE)), (9., *state(IN_BASKET, IN_BASKET, IN_BASKET))], ADDRESSES, TABLE, BASKET)
    assert full["in_basket"] == 3 and full["success_rate"] == 1 and full["first_throw_success"] is True


def test_task_outcome_from_audit_events():
    import base64

    def event(time_s, *positions):
        qpos, qvel = state(*positions)
        arrays = {key: {"dtype": value.dtype.str, "shape": list(value.shape), "data_b64": base64.b64encode(value.tobytes()).decode()}
                  for key, value in (("qpos", qpos), ("qvel", qvel))}
        return {"kind": "tick", "world": "reference", "state": {"time": time_s, "arrays": arrays}}
    table = {**TABLE, "basket": "basket"}
    start = {"kind": "phase_start", "phase": "task", "trigger": "begin_task", "placement": [{"body": "basket", "pos": list(BASKET)}]}
    events = [start, event(100., ON_TABLE, ON_TABLE, ON_TABLE), {"kind": "checkpoint", "world": "reference", "state": {}},
              event(130., IN_BASKET, ON_TABLE, ON_TABLE), event(160., IN_BASKET, FLOOR, HELD)]
    result = throw.task_outcome(events, ADDRESSES, table)
    assert result["basket_position"] == list(BASKET) and result["states"] == 3 and result["trigger"] == "begin_task"
    assert result["in_basket"] == 1 and result["throws_attempted"] == 2 and result["first_throw_success"] is True
    assert result["time_per_throw_s"] == 30. and result["task_start_time_s"] == 100.
    moved = {**start, "placement": [{"body": "basket", "pos": [1., 1., -.3]}]}  # the basket elsewhere: nothing counts
    assert throw.task_outcome([moved, *events[1:]], ADDRESSES, table)["in_basket"] == 0


THROW_AGENT = '''
assert task["phases"]["current"] == "explore" and "begin_task" in task["actions"] and "basket" not in json.dumps(task)
switched = ask(op="begin_task")
assert switched["ok"] and switched["phase"]["name"] == "task"
for q, width, ticks in STEPS:
    assert ask(op="arm_target", joint_targets=q, gripper_width_m=width, ticks=ticks)["ok"]
assert ask(op="observe", ticks=500)["ok"]
report({"phase": switched["phase"]["name"]})
ask(op="finish")
'''


def test_recorded_two_phase_run_outcome(tmp_path):
    """A two-phase run of the real level (phase infrastructure, private seed 24544 -> placement 0): the agent begins the task at
    once and sends the reference throw of ball2 toward placement 0; `analyse` reads the audit and finds it in the basket."""
    from test_phases import run_phased
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("throw_scenes", root / "experiments/validation/throw-scenes.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    seed = 24544
    assert seed % len(gen.POSITIONS) == 0
    steps = [[list(map(float, q)), float(width), int(ticks)] for q, width, ticks in gen.probe_steps("ball2", 0)]
    level = {"source": {"scene": str(root / "environments/panda_small/throw_basket/scene.xml")},
             "evaluation": {"source_dir": str(root / "environments/panda_small"), "source_entrypoint": "throw_basket/scene.xml",
                            "manifest": "throw_basket/manifest.toml"}}
    phases = {"explore_seconds": 300, "task_seconds": 300, "task": "Throw the balls into the basket.", "task_resets": False,
              "private": {"seed": seed}}
    assert run_phased(tmp_path, THROW_AGENT.replace("STEPS", json.dumps(steps)), phases, {"robot": "panda"}, level=level) == {"phase": "task"}
    result = throw.analyse(tmp_path / "run")
    assert result["basket_position"] == gen.POSITIONS[0] and result["trigger"] == "begin_task"
    assert result["in_basket"] == 1 and result["throws_attempted"] == 1 and result["first_throw_success"] is True
    assert result["final"]["ball2"] == "basket" and sum(s == "table" for s in result["final"].values()) == 9


WAVE_AGENT = '''
text = json.dumps(task)
report({"task": task["task"], "phases": task["phases"], "actions": task["actions"], "worlds": task["worlds"]["available"],
        "leaks": [word for word in ("basket", "placement", "SEED", "STATEMENT") if word in text]})
switched = ask(op="begin_task")
phase = {k: v for k, v in switched["phase"].items() if k != "observation"}
report({"phase": phase, "reset": ask(op="reset"), "leaks": [word for word in ("placement", "SEED") if word in json.dumps(switched)]})
ask(op="finish")
'''


@pytest.mark.parametrize("wave", ["35", "36"])
@pytest.mark.parametrize("arm", ["skills", "model"])
def test_wave_configs_public_task(tmp_path, wave, arm):
    """The generated wave-35/36 configs through the controller (local stand-ins for containers, no inference): the explore task
    shows the phases but no task statement, basket, seed or placement; begin_task reveals the statement with the arm's rules."""
    import tomllib
    from test_phases import run_phased
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / f"experiments/configs/wave{wave}-20261129/w{wave}-throw-{arm}-1.toml").read_text())
    phases, statement = config["phases"], config["phases"]["task"]
    agent = WAVE_AGENT.replace("SEED", str(phases["private"]["seed"])).replace("STATEMENT", statement[:40])
    level = {"task": config["task"], "source": {"scene": str(root / config["source"]["scene"])},
             "evaluation": {**config["evaluation"], "source_dir": str(root / config["evaluation"]["source_dir"])}}
    run_phased(tmp_path, agent, phases, config["simulation"], level=level)
    notes = [json.loads(json.loads(line)["text"]) for line in (tmp_path / "run/progress.jsonl").read_text().splitlines()]
    explore, task = notes
    model = arm == "model"
    assert explore["task"] == config["task"] and explore["leaks"] == [] and task["leaks"] == []
    assert {k: explore["phases"][k] for k in ("current", "explore_seconds", "task_seconds", "task_resets", "task_reconstruction")} == \
        {"current": "explore", "explore_seconds": 10800, "task_seconds": 5400, "task_resets": False, "task_reconstruction": model}
    assert ("load_reconstruction" in explore["actions"]) == model and set(explore["worlds"]) == ({"reference", "reconstruction"} if model else {"reference"})
    phase = task["phase"]
    assert phase["task"] == statement and phase["resets"] is False and phase["reconstruction"] is model and phase["seconds"] == 5400
    assert ("load_reconstruction" in phase["actions"]) == model and "reset" not in phase["actions"]
    assert task["reset"] == {"ok": False, "error": "reset is not available in the task phase"}
    positions = tomllib.loads((root / config["source"]["scene"]).with_name("manifest.toml").read_text())["task_phase"]["place"][0]["positions"]
    assert next(task_phase(tmp_path / "run"))["placement"] == [{"body": "basket", "pos": positions[phases["private"]["seed"] % len(positions)]}]


WAVE37_AGENT = r'''
from pathlib import Path
sys.path[:0] = [EXAMPLES]
import sandbox_agent
from sim2sim.client import Client
out = Path(OUT)
client = Client.__new__(Client)
client.reader, client.writer, client.task = sys.stdin, sys.stdout, json.loads(json.dumps(task))
client.task["inference"]["enabled"] = True  # no model here: only the harness's own launch check reads it
loop = sandbox_agent.Agent(client, workspace=out / "workspace")
first_tools = loop.tools
(out / "workspace/skill.py").write_text("from sim2sim.client import Channel\n"
    "reply = Channel().request('arm_target', joint_targets=[0, 0, 0, -1.57079, 0, 1.57079, -0.7853], gripper_width_m=0.08, ticks=50)\n"
    "print('joints', len(reply['observation']['proprioception']['joint_positions_rad']))\n")
bash = loop.bash(sys.executable + " skill.py", 120)
submit = ask(op="submit", project_b64="eA==")
loop.execute({"id": "b", "name": "begin_task", "arguments": "{}"})
loop.start_phase()
(out / "harness.json").write_text(json.dumps({"task": task, "system": loop.system, "message": loop.task_message["content"][0]["text"],
    "first_tools": first_tools, "tools": loop.tools, "bash": bash, "submit": submit, "phase_text": loop.phase_text,
    "channel_requests": loop.channel_requests}))
report({"done": True})
ask(op="finish")
'''


def test_wave37_minimal_skills_task_harness_and_channel(tmp_path):
    """The generated wave-37 config ([harness] prompt = "minimal") through the controller (local stand-ins for containers, no
    inference) and the real harness: the minimal task contract, system prompt and first message, the code channel, no submit
    or robot fixture, the task switch, and configurations the minimal texts do not describe are refused before launch."""
    import tomllib
    from sim2sim.audit import read_audit
    from sim2sim.experiments import load_experiment
    from sim2sim.runtime import RuntimeFailure
    from test_phases import run_phased
    root = Path(__file__).resolve().parents[1]
    path = root / "experiments/configs/wave37-20261129/w37-throw-skills-minimal-1.toml"
    config = tomllib.loads(path.read_text())
    experiment, loaded, _ = load_experiment(path)
    assert experiment.evaluation_metrics == () and experiment.model_constraints == () and loaded["task"] == config["task"]
    module = importlib.util.spec_from_file_location("sandbox_agent", root / "examples/sandbox_agent.py")
    agent = importlib.util.module_from_spec(module)
    module.loader.exec_module(agent)
    level = {"task": config["task"], "source": {"scene": str(root / config["source"]["scene"])}, "tools": config["tools"], "harness": config["harness"],
             "evaluation": {**config["evaluation"], "source_dir": str(root / config["evaluation"]["source_dir"])}}
    script = WAVE37_AGENT.replace("EXAMPLES", repr(str(root / "examples"))).replace("OUT", repr(str(tmp_path)))
    assert run_phased(tmp_path, script, config["phases"], config["simulation"], level=level) == {"done": True}
    seen = json.loads((tmp_path / "harness.json").read_text())
    task = seen["task"]
    assert set(task) == {"type", "protocol", "deadline_unix", "task", "actions", "worlds", "action_schema", "public_tool_config", "seconds_per_tick",
                         "observation_contract", "inference", "budgets", "observation", "phases", "code_channel", "harness"}
    assert task["task"] == config["task"] and task["harness"] == {"prompt": "minimal"} and "submissions" not in task["budgets"]
    assert task["actions"] == ["observe", "arm_target", "camera", "reset", "inference", "progress", "begin_task", "finish"]
    assert task["public_tool_config"] == {"width": 320, "height": 240, "rgb": True, "depth": True, "calibration": True, "movable_camera": True,
                                          "default_ticks": 20} and task["seconds_per_tick"] == .002
    assert task["code_channel"]["ops"] == ["observe", "arm_target", "camera", "reset"]
    assert seen["system"] == agent.SYSTEM_MINIMAL and seen["message"].startswith(config["task"] + "\n\n{\"actions\":")
    assert [word for word in ("mujoco", "mjcf", "scene.xml", "submit", "reconstruction") if word in (seen["system"] + seen["message"]).lower()] == []
    assert [tool["name"] for tool in seen["first_tools"]] == list(agent.MINIMAL_TOOLS)
    assert [word for word in agent.MINIMAL_FORBIDDEN if word in json.dumps(seen["first_tools"]).lower()] == []
    assert [tool["name"] for tool in seen["tools"]] == ["bash", "view_image", "observe", "arm_target", "camera", "finish"]  # after the switch
    assert seen["bash"].startswith("exit code 0") and "joints 7" in seen["bash"] and seen["channel_requests"] == 1, seen["bash"]
    assert seen["submit"] == {"ok": False, "error": "Operation failed"}
    assert seen["phase_text"].startswith(agent.PHASE_START_MINIMAL) and config["phases"]["task"] in seen["phase_text"]
    events = [event for _, event in read_audit(tmp_path / "run")]
    assert not [event for event in events if event.get("kind") in ("public_fixture", "evaluation")]
    assert [event["outcome"] for event in events if event.get("operation") == "submit"] == ["error"]
    for index, change in enumerate(({"tools": {"sequence": True}}, {"simulation": {**config["simulation"], "reconstruction": True}},
                                    {"harness": {"prompt": "short"}})):
        (tmp_path / str(index)).mkdir()
        with pytest.raises(RuntimeFailure, match="harness"):
            run_phased(tmp_path / str(index), script, config["phases"], change.get("simulation", config["simulation"]),
                       level={**level, **{k: v for k, v in change.items() if k != "simulation"}})
