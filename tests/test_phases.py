"""Two-phase runs ([phases]): explore phase, begin_task or deadline switch, private placement, task-phase rules (native
MuJoCo and a local candidate worker: run on Slurm)."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from unittest.mock import patch

import pytest

from sim2sim.audit import read_audit, task_phase
from sim2sim.runtime import RuntimeFailure, run
from sim2sim.simulation import Simulation

ROOT = Path(__file__).resolve().parents[1]
SCENE = """<mujoco>
  <worldbody>
    <light pos="0 0 3"/>
    <camera name="fixed" pos="0 -1.2 1.0" xyaxes="1 0 0 0 0.64 0.77"/>
    <geom name="floor" type="plane" size="2 2 .1" rgba=".8 .8 .8 1"/>
    <body name="box" pos="0 0 .05"><freejoint/><geom type="box" size=".05 .05 .05" rgba="1 0 0 1"/></body>
    <body name="basket" pos="0 0 -1"><geom type="cylinder" size=".1 .05" rgba="0 0 1 1"/></body>
  </worldbody>
</mujoco>
"""
POSITIONS = [[.2718, .1414, .05], [-.2718, .1414, .05]]
MANIFEST = '[task_phase]\nplace = [{body = "basket", positions = %s}]\n' % json.dumps(POSITIONS)
SEED = 7  # positions[7 % 2]
TASK = "Put the red box into the blue basket."
SIM = {"width": 64, "height": 48, "camera": "fixed"}
ASK = '''import hashlib, json, sys, time
task = json.loads(input())
def digest(value):  # progress notes are at most 4096 characters: report images by hash
    return hashlib.sha256(value.encode()).hexdigest()
def brief(phase):
    return phase and {**{k: v for k, v in phase.items() if k != "observation"}, "rgb": digest(phase["observation"]["rgb"]),
                      "total_ticks": phase["observation"]["total_ticks"]}
def ask(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())
def report(value):
    print(json.dumps({"op": "progress", "text": json.dumps(value)}), flush=True)
    input()
'''


def project_b64():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("scene.xml", SCENE)
    return base64.b64encode(data.getvalue()).decode()


def run_phased(tmp_path, agent, phases=None, simulation=None, wall=None, manifest=MANIFEST, level=None):
    """Run the agent script on the test scene (or on level = {"source": ..., "evaluation": ...} of a real environment) with a
    local candidate worker; return the parsed text of its last progress note."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "scene.xml").write_text(SCENE)
    (source / "manifest.toml").write_text(manifest)
    worker = ["env", "MUJOCO_GL=" + os.environ.get("MUJOCO_GL", "egl"), "PYTHONPATH=" + str(ROOT / "src"), sys.executable, "-c",
              "from pathlib import Path; from sim2sim.candidate_worker import main; main(project_dir=Path(%r))" % str(tmp_path / "project")]
    command = lambda image, cmd, *args, **kwargs: worker if cmd == ["python", "-m", "sim2sim.candidate_worker"] else [sys.executable, "-u", "-c", ASK + agent]
    config = {"source": {"scene": str(source / "scene.xml")}, "sandbox": {"image": "test", "command": ["agent"]}, "record_video": False,
              "output_dir": str(tmp_path / "run"), "budget": {"wall_only": True, "wall_seconds": wall or sum(v for k, v in phases.items() if k.endswith("_seconds"))},
              "simulation": {**SIM, **(simulation or {})}, "evaluation": {}, **({"phases": phases} if phases else {}), **(level or {})}
    with patch("sim2sim.runtime.check_rootless"), patch("sim2sim.runtime.check_limits", return_value={}), patch("sim2sim.runtime.check_image_roles"), \
         patch("sim2sim.runtime.container_command", side_effect=command), \
         patch("sim2sim.runtime.stop_container", side_effect=lambda proc, name: proc.kill()), \
         patch("sim2sim.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="test-image-id")):
        result = run(config)
    assert result["status"] == "finished", (tmp_path / "run/termination.json").read_text()
    progress = [json.loads(line) for line in (tmp_path / "run/progress.jsonl").read_text().splitlines()]
    assert progress, (tmp_path / "run/agent.stderr.log").read_text()
    return json.loads(progress[-1]["text"])


BEGIN = '''
assert task["phases"]["current"] == "explore" and task["phases"]["task_resets"] is False and "begin_task" in task["actions"]
assert ask(op="observe", ticks=5)["ok"] and ask(op="reset")["ok"]
assert ask(op="load_reconstruction", project_b64=PROJECT)["ok"]
before = ask(op="observe", world="reconstruction", ticks=3)["observation"]
switched = ask(op="begin_task")
after = ask(op="observe", world="reconstruction")["observation"]
reset, again, later = ask(op="reset"), ask(op="begin_task"), ask(op="observe", ticks=2)
report({"phase": brief(switched["phase"]), "status": switched["status"], "reconstruction_same": before == after, "reset": reset,
        "again": again, "later": "phase" in later, "first_rgb": digest(task["observation"]["rgb"])})
ask(op="finish")
'''


def test_begin_task_switch_placement_rules_and_privacy(tmp_path):
    phases = {"explore_seconds": 100, "task_seconds": 60, "task": TASK, "task_resets": False, "task_reconstruction": True, "private": {"seed": SEED}}
    report = run_phased(tmp_path, BEGIN.replace("PROJECT", repr(project_b64())), phases)
    phase = report["phase"]
    assert phase["name"] == "task" and phase["task"] == TASK and phase["seconds"] == 60 and 0 < phase["remaining_wall_seconds"] <= 60
    assert phase["resets"] is False and phase["reconstruction"] is True and report["status"] == "task phase started"
    assert "reset" not in phase["actions"] and "begin_task" not in phase["actions"] and "load_reconstruction" in phase["actions"]
    assert report["reset"] == {"ok": False, "error": "reset is not available in the task phase"}
    assert report["again"] == {"ok": False, "error": "The task phase has already begun"} and not report["later"]
    assert report["reconstruction_same"]  # the controller never touches the reconstruction world
    assert phase["total_ticks"] == 5  # restarted, never refunded
    # The placement: positions[seed % 2] in the reference world only, rendered exactly as a fresh scene with that change.
    expected = Simulation(tmp_path / "source/scene.xml", SIM)
    expected.place_static("basket", POSITIONS[SEED % 2])
    expected.action({"op": "reset"}, render=False)
    assert phase["rgb"] == hashlib.sha256(expected.observe()["rgb"].encode()).hexdigest() != report["first_rgb"]
    expected.close()
    events = [event for _, event in read_audit(tmp_path / "run")]
    starts = [event for event in events if event.get("kind") == "phase_start"]
    assert [(e["phase"], e.get("trigger")) for e in starts] == [("explore", None), ("task", "begin_task")]
    assert starts[1]["placement"] == [{"body": "basket", "pos": POSITIONS[SEED % 2]}]
    replies = [json.dumps(e["payload"]) for e in events if e.get("kind") == "boundary" and e["direction"] == "response"]
    switch = next(i for i, reply in enumerate(replies) if '"phase"' in reply)
    assert all(TASK not in reply for reply in replies[:switch]) and TASK in replies[switch]
    assert all('"placement"' not in reply and json.dumps(POSITIONS[SEED % 2]) not in reply and '"seed"' not in reply for reply in replies)
    assert all("basket" not in reply for reply in replies[:switch])  # the task statement names it; nothing earlier does
    states = list(task_phase(tmp_path / "run"))
    assert states[0]["kind"] == "phase_start" and states[-1]["state"]["total_ticks"] == 7 and all(e["world"] == "reference" for e in states[1:])
    termination = json.loads((tmp_path / "run/termination.json").read_text())
    assert termination["phases"]["reached"] == "task" and termination["phases"]["explore_wall_seconds"] > 0 < termination["phases"]["task_wall_seconds"]
    assert termination["world_ticks"]["reference"] == 7


DEADLINE = '''
assert ask(op="observe", ticks=1)["ok"]
time.sleep(max(0, task["deadline_unix"] - task["phases"]["task_seconds"] - time.time()) + .5)
first = ask(op="observe")
load = ask(op="load_reconstruction", project_b64="eA==")
other = ask(op="observe", world="reconstruction")
report({"phase": brief(first.get("phase")), "load": load, "other": other, "reset": ask(op="reset")["ok"]})
ask(op="finish")
'''


def test_deadline_switch_and_task_reconstruction_off(tmp_path):
    phases = {"explore_seconds": 8, "task_seconds": 60, "task": TASK, "task_reconstruction": False, "private": {"seed": SEED}}
    report = run_phased(tmp_path, DEADLINE, phases)
    phase = report["phase"]
    assert phase["task"] == TASK and phase["resets"] is True and phase["reconstruction"] is False and "reset" in phase["actions"]
    assert "load_reconstruction" not in phase["actions"] and phase["worlds"]["available"] == ["reference"] and report["reset"]
    error = {"ok": False, "error": "The reconstruction world is not available in the task phase"}
    assert report["load"] == error and report["other"] == error
    starts = [event for _, event in read_audit(tmp_path / "run") if event.get("kind") == "phase_start"]
    assert starts[1]["trigger"] == "deadline" and starts[1]["wall_elapsed"] >= 8
    phases_used = json.loads((tmp_path / "run/termination.json").read_text())["phases"]
    assert 8 <= phases_used["explore_wall_seconds"] < 12


NO_RECONSTRUCTION = '''
assert "load_reconstruction" not in task["actions"] and task["worlds"] == {"default": "reference", "available": ["reference"]}
assert "phases" not in task and "begin_task" not in task["actions"]
report({"load": ask(op="load_reconstruction", project_b64="eA=="), "begin": ask(op="begin_task")})
ask(op="finish")
'''


def test_run_without_reconstruction_world_and_defaults(tmp_path):
    report = run_phased(tmp_path, NO_RECONSTRUCTION, simulation={"reconstruction": False}, wall=60, manifest="")
    assert report == {"load": {"ok": False, "error": "The reconstruction world is not available in this run"},
                      "begin": {"ok": False, "error": "Unknown operation"}}
    assert "phases" not in json.loads((tmp_path / "run/termination.json").read_text())


@pytest.mark.parametrize("phases, manifest, message", [
    ({"explore_seconds": 10, "task_seconds": 10, "task": TASK, "private": {"seed": 1}}, MANIFEST, r"\[phases\] needs"),  # sum != wall
    ({"explore_seconds": 10, "task_seconds": 20, "task": TASK}, MANIFEST, "need each other"),
    ({"explore_seconds": 10, "task_seconds": 20, "task": TASK, "task_resets": 1}, "", r"\[phases\] needs"),
    (None, MANIFEST, r"needs \[phases\]")])
def test_phase_configuration_is_checked_before_launch(tmp_path, phases, manifest, message):
    with pytest.raises(RuntimeFailure, match=message):
        run_phased(tmp_path, "", phases, wall=30, manifest=manifest)


REALTIME = '''
first = ask(op="observe")["observation"]
phase = ask(op="begin_task")["phase"]
report({"episodes": [first["episode"], phase["observation"]["episode"]], "frame": "frame" in phase["observation"], "rgb": digest(first["rgb"]) != digest(phase["observation"]["rgb"])})
ask(op="finish")
'''


def test_realtime_world_restarts_with_the_placement(tmp_path):
    phases = {"explore_seconds": 60, "task_seconds": 60, "task": TASK, "private": {"seed": SEED}}
    report = run_phased(tmp_path, REALTIME, phases, simulation={"realtime": True, "frame_rate": 25})
    assert report["episodes"][1] == report["episodes"][0] + 1 and report["frame"] and report["rgb"], report
