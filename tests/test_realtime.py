"""Real-time world, launcher, predictor streaming and die scoring (native MuJoCo: run on Slurm)."""
import base64
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib
from unittest.mock import patch
import zipfile

import numpy as np
import pytest

from sim2sim import die
from sim2sim.launcher import Launcher
from sim2sim.predictor import stream
from sim2sim.realtime import RealtimeWorld
from sim2sim.simulation import Simulation

ROOT = Path(__file__).resolve().parents[1]
DIE = ROOT / "environments/die_biased/scene.xml"
MANIFEST = tomllib.loads((DIE.parent / "manifest.toml").read_text())
CONFIG = {"width": 160, "height": 120, "depth": True, "camera": "fixed"}


def body_pixel(sim, body="die"):
    body = sim._model.body(body).id
    calibration = sim.calibration()
    pose, k = np.array(calibration["world_from_camera"]), np.array(calibration["intrinsics"])
    c = pose[:3, :3].T @ (sim._data.xpos[body] - pose[:3, 3])
    return [float(k[0, 2] + k[0, 0] * c[0] / -c[2]), float(k[1, 2] - k[1, 1] * c[1] / -c[2])]


def test_world_keeps_wall_clock_rate_chains_actions_and_has_a_fixed_frame_grid():
    launcher = Launcher(MANIFEST["launcher"])
    world = RealtimeWorld(Simulation(DIE, CONFIG), Simulation(DIE, CONFIG), 25, launcher)
    try:
        began, ticks = time.monotonic(), world.sim.total_ticks
        time.sleep(1)
        rate = (world.sim.total_ticks - ticks) / (time.monotonic() - began) / 1000
        assert .9 < rate < 1.1, rate
        with world.lock:
            pixel = body_pixel(world.sim)  # the die rests, so a read during stepping is exact enough
        deadline = time.monotonic() + 10
        _, grasp, _ = world.command({"op": "grasp", "pixel": pixel}, deadline)
        assert grasp["grasp"] is not None
        move, reply, _ = world.command({"op": "move", "displacement": [0, 0, .1], "ticks": 300}, deadline)
        assert reply is move  # reply = "effect" (default): a timed action replies when it takes effect
        _, release, entry = world.command({"op": "release"}, deadline)
        assert release["total_ticks"] - move["total_ticks"] == 300 and release["grasp"] is None  # back to back, whatever the latency
        frames = world.frames(entry["frame"] - 5, 10, time.monotonic() + 1)
        assert [f["frame"] for f in frames] == list(range(entry["frame"] - 4, entry["frame"] + 1))
        times = [f["state"]["time"] for f in frames]
        assert np.allclose(np.diff(times), .04) and all(abs(t / .04 - round(t / .04)) < 1e-6 for t in times)
        observation = world.render(frames[-1])
        assert observation["frame"] == frames[-1]["frame"] and observation["width"] == 160 and "depth" in observation
        _, state, entry = world.command({"op": "throw", "protocol": "spin"}, deadline)
        assert entry["state"]["time"] == 0 and entry["episode"] == frames[-1]["episode"] + 1
        with pytest.raises(ValueError):
            world.command({"op": "throw", "protocol": "nope"}, deadline)
        with world.paused():
            time.sleep(.05)  # a tick already in progress completes
            before = world.sim.total_ticks
            time.sleep(.3)
            assert world.sim.total_ticks == before
    finally:
        stats = world.close()
    assert stats["error"] is None and stats["launches"] == 2


def test_generic_world_without_launcher_resets_to_the_initial_state():
    scene = ROOT / "environments/blocks/scene.xml"
    world = RealtimeWorld(Simulation(scene, CONFIG), Simulation(scene, CONFIG), 50)
    try:
        deadline = time.monotonic() + 5
        _, state, entry = world.command({"op": "reset"}, deadline)
        assert entry["state"]["ticks"] == 0 and entry["episode"] == 2
        with pytest.raises(ValueError):
            world.command({"op": "throw", "protocol": "drop"}, deadline)
    finally:
        assert world.close()["error"] is None


def test_realtime_weld_move_turns_the_held_body():
    """grasp = "weld" in the real-time world: a timed move's rotation turns the welded die about the grasp point."""
    config = {**CONFIG, "grasp": "weld"}
    world = RealtimeWorld(Simulation(DIE, config), Simulation(DIE, config), 25, Launcher(MANIFEST["launcher"]))
    try:
        deadline = time.monotonic() + 10
        with world.lock:
            pixel, body = body_pixel(world.sim), world.sim._model.body("die").id
        assert world.command({"op": "grasp", "pixel": pixel}, deadline)[1]["grasp"] is not None
        with world.lock:
            start = world.sim._data.xquat[body].copy()
        world.command({"op": "move", "displacement": [0, 0, .1], "rotation": [0, 0, 1.5], "ticks": 300}, deadline)
        time.sleep(1)  # the reply arrives when the move takes effect; it then runs 300 ticks (0.6 s) and the die settles
        with world.lock:
            now, grasped = world.sim._data.xquat[body].copy(), world.sim._grasp is not None
        turned = 2 * np.arccos(min(1, abs(float(np.dot(now, start)))))
        assert grasped and abs(turned - 1.5) < .05, turned
    finally:
        assert world.close()["error"] is None


def test_finish_replies_after_the_last_tick_chain_in_order_and_survive_holds():
    """realtime_reply = "finish": a timed action replies with the state after its last tick and the first frame at or after
    it; queued actions still start back to back; a hold mid-motion only delays the reply; no rewind may span an awaited motion."""
    from concurrent.futures import ThreadPoolExecutor
    world = RealtimeWorld(Simulation(DIE, CONFIG), Simulation(DIE, CONFIG), 25, Launcher(MANIFEST["launcher"]), reply="finish")
    move = lambda dz, ticks: {"op": "move", "displacement": [0, 0, dz], "ticks": ticks}
    handles = lambda state: np.frombuffer(base64.b64decode(state["arrays"]["mocap_pos"]["data_b64"]), dtype=state["arrays"]["mocap_pos"]["dtype"]).reshape(-1, 3)
    try:
        deadline = time.monotonic() + 30
        with world.lock:
            pixel = body_pixel(world.sim)
        applied, state, _ = world.command({"op": "grasp", "pixel": pixel}, deadline)
        assert state is applied and state["grasp"] is not None  # instant actions reply when they take effect
        sent = time.monotonic()
        applied, done, entry = world.command(move(.1, 300), deadline)
        assert time.monotonic() - sent >= 300 * world.dt - .005 and done["total_ticks"] - applied["total_ticks"] == 300
        assert np.isclose((handles(done) - handles(applied))[:, 2].max(), .1)  # the handle reached the move's target
        assert 0 <= entry["state"]["total_ticks"] - done["total_ticks"] < world.frame_ticks
        with ThreadPoolExecutor(1) as pool:  # a move queued while another runs starts on the tick after the first's last
            first = pool.submit(world.command, move(-.05, 300), deadline)
            time.sleep(.1)
            second_applied, second, _ = world.command(move(.05, 200), deadline)
            _, first_done, _ = first.result()
        assert second_applied["total_ticks"] == first_done["total_ticks"] and second["total_ticks"] - second_applied["total_ticks"] == 200
        with ThreadPoolExecutor(1) as pool:
            sent = time.monotonic()
            held = pool.submit(world.command, move(-.05, 300), deadline)
            time.sleep(.2)
            with pytest.raises(AssertionError):
                world.mark()  # a caller awaits the running motion
            with world.paused():
                time.sleep(.5)
            applied, done, _ = held.result()
        assert time.monotonic() - sent >= 300 * world.dt + .5 - .01 and done["total_ticks"] - applied["total_ticks"] == 300
        mark = world.mark()
        time.sleep(.3)
        assert world.rewind(mark)["discarded_ticks"] >= 100
        applied, done, _ = world.command(move(.05, 100), deadline)
        assert applied["total_ticks"] >= mark["total_ticks"] and done["total_ticks"] - applied["total_ticks"] == 100
    finally:
        assert world.close()["error"] is None


def test_launches_are_reproducible_and_streams_differ():
    launcher = Launcher(MANIFEST["launcher"])
    a, b = launcher.state("toss", 1, 3), launcher.state("toss", 1, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(launcher.state("toss", 0, 3)[0], a[0])


PREDICT = '''import json, sys, time
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "start":
        print(json.dumps({"type": "ready"}), flush=True)
    elif m["type"] == "frame" and m["index"] == 0:
        i = m["trial"]
        time.sleep(.3 if i == 1 else 0)
        p = [1, 0, 0] if i in (0, 1) else [2, 0, 0]
        if i != 3:
            print(json.dumps({"type": "prediction", "trial": i, "probabilities": p, "estimates": {"com_die_frame_m": [0, 0, 1]}}), flush=True)
    elif m["type"] == "end":
        break
'''


def test_predictor_stream_statuses_and_latency(tmp_path):
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("predict.py", PREDICT)
    process = subprocess.Popen([sys.executable, "-m", "sim2sim.predictor", "stream", str(tmp_path / "predictor")], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        trials = [({"type": "trial", "trial": i, "protocol": "drop"}, [{"time": k * .04} for k in range(4)]) for i in range(4)]
        ready, results = stream(process, bundle.getvalue(), "predict.py", {"type": "start", "faces": 3}, trials, 25, .15,
                                lambda m: die.valid_probabilities(m.get("probabilities"), 3) is not None, tmp_path / "log.jsonl")
    finally:
        process.kill()
    assert ready and [r["status"] for r in results] == ["on_time", "late", "malformed", "missing"], results
    assert results[0]["latency_s"] < .15 and results[0]["message"]["probabilities"] == [1, 0, 0] and results[0]["message"]["estimates"] == {"com_die_frame_m": [0, 0, 1]}
    assert results[1]["latency_s"] > .15
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 5  # load reply, ready and three answers


def test_scores_uniform_oracle_and_ties():
    trials = [{"trial": i, "protocol": "drop", "outcome": 1 + i % 3, "mechanics": 1, "oracle": 1 + i % 3} for i in range(3)]
    data = {"meta": {"faces": 3}, "trials": trials, "empirical": {"drop": {"probabilities": [1 / 3] * 3}}}
    results = [{"trial": 0, "status": "on_time", "probabilities": [1, 0, 0], "latency_s": .01, "estimates": None},
               {"trial": 1, "status": "on_time", "probabilities": [.5, .5, 0], "latency_s": .02, "estimates": None},
               {"trial": 2, "status": "late", "probabilities": None, "latency_s": .3, "estimates": None}]
    summary, rows = die.score(data, results)
    assert [row["brier"]["predictor"] for row in rows] == pytest.approx([0, .5, 2 / 3])
    assert [row["accuracy"]["predictor"] for row in rows] == pytest.approx([1, .5, 1 / 3])
    assert summary["baselines"]["oracle"]["brier"] == 0 and summary["baselines"]["uniform"]["brier"] == pytest.approx(2 / 3)
    assert (summary["on_time"], summary["late"], summary["latency_median_s"]) == (2, 1, pytest.approx(.015))


AGENT = r'''
import json, sys, time
task = json.loads(input())
def ask(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())
assert "load_reconstruction" not in task["actions"] and {"frames", "throw"} <= set(task["actions"]) and task["worlds"]["available"] == ["reference"]
assert task["realtime"]["frame_rate_hz"] == 25 and task["submission"]["kind"] == "predictor" and len(task["die"]["faces"]) == 12
assert set(task["launcher_protocols"]) == {"drop", "roll", "toss", "spin"} and "seed" not in json.dumps(task) and "perturbation" not in json.dumps(task)
assert task["realtime"]["actions"].endswith("each reply comes when its action takes effect") and "worlds" not in task["realtime"]
assert not {"realtime_reply", "realtime_reconstruction"} & set(task["public_tool_config"])
assert not ask(op="observe", ticks=5)["ok"] and not ask(op="observe", world="reconstruction")["ok"]
assert not ask(op="load_reconstruction", project_b64="eA==")["ok"]
first = ask(op="observe")["observation"]
time.sleep(1)
later = ask(op="observe")["observation"]
thrown = ask(op="throw", protocol="toss")
time.sleep(.3)
frames = ask(op="frames", since=thrown["observation"]["frame"] - 1, limit=3)["frames"]
print(json.dumps({"op": "progress", "text": json.dumps({"advanced": later["frame"] - first["frame"], "times": [f["time"] for f in frames],
                  "episodes": [f["episode"] for f in frames], "keys": sorted(set().union(*frames, thrown["observation"]))})}), flush=True)
input()
ask(op="finish")
'''


def run_realtime_agent(tmp_path, agent, simulation, **extra):
    """Run the die level (or extra's source and evaluation) in real time with a local agent script and a local candidate
    worker; return the parsed text of its last progress note."""
    from sim2sim.runtime import run
    agent_cmd = [sys.executable, "-u", "-c", agent]
    # Launches get only podman_env(): the local worker needs the rendering backend and this checkout's source explicitly.
    worker_cmd = ["env", "MUJOCO_GL=" + os.environ.get("MUJOCO_GL", "egl"), "PYTHONPATH=" + str(ROOT / "src"), sys.executable, "-c",
                  "from pathlib import Path; from sim2sim.candidate_worker import main; main(project_dir=Path(%r))" % str(tmp_path / "project")]
    cmd = lambda image, command, *args, **kwargs: worker_cmd if command == ["python", "-m", "sim2sim.candidate_worker"] else agent_cmd
    config = {"source": {"scene": str(DIE)}, "sandbox": {"image": "test", "command": ["agent"]}, "record_video": False,
              "output_dir": str(tmp_path / "run"), "budget": {"wall_only": True, "wall_seconds": 120},
              "simulation": {"realtime": True, **simulation},
              "evaluation": {"source_dir": str(DIE.parent), "metrics": ["die"], "entrypoint": "predict.py"}, **extra}
    with patch("sim2sim.runtime.check_rootless"), patch("sim2sim.runtime.check_limits", return_value={}), patch("sim2sim.runtime.check_image_roles"), \
         patch("sim2sim.runtime.container_command", side_effect=cmd), \
         patch("sim2sim.runtime.stop_container", side_effect=lambda proc, name: proc.kill()), \
         patch("sim2sim.runtime.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="test-image-id")):
        try:
            result = run(config)
        except Exception:
            for log in (tmp_path / "run").rglob("*.log"):
                print(str(log) + ":\n" + log.read_text(errors="replace"))
            raise
    assert result["status"] == "finished", (tmp_path / "run/termination.json").read_text()
    progress = [json.loads(line) for line in (tmp_path / "run/progress.jsonl").read_text().splitlines()]
    return json.loads(progress[-1]["text"])


def test_runtime_realtime_contract_and_no_state_leaks(tmp_path):
    report = run_realtime_agent(tmp_path, AGENT, {**CONFIG, "frame_rate": 25})
    assert 24 <= report["advanced"] <= 40 and report["times"] == pytest.approx([0, .04, .08]) and len(set(report["episodes"])) == 1
    assert set(report["keys"]) <= {"width", "height", "time", "ticks", "total_ticks", "frame", "episode", "grasped", "rgb", "rgb_format",
                                   "depth", "depth_format", "calibration"}, report
    termination = json.loads((tmp_path / "run/termination.json").read_text())
    assert termination["realtime_world"]["error"] is None and termination["realtime_world"]["launches"] == 2


BOTH_WORLDS = r'''
import json, time
task = json.loads(input())
def ask(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())
assert task["worlds"]["available"] == ["reference", "reconstruction"] and "load_reconstruction" in task["actions"] and "frames" in task["actions"]
assert "lock-step" in task["worlds"]["reconstruction"] and "lock-step" in task["realtime"]["worlds"] and "finished" in task["realtime"]["actions"]
assert task["public_tool_config"]["realtime_reply"] == "finish" and task["public_tool_config"]["realtime_reconstruction"] is True
assert not ask(op="observe", ticks=5)["ok"] and not ask(op="frames", world="reconstruction")["ok"]
assert not ask(op="observe", world="reconstruction")["ok"]  # nothing loaded yet
assert ask(op="load_reconstruction", project_b64=PROJECT)["ok"]
settled = ask(op="observe", world="reconstruction", ticks=500)["observation"]
time.sleep(.5)
still = ask(op="observe", world="reconstruction")["observation"]  # lock-step: nothing advances it in between
grasp = ask(op="grasp", world="reconstruction", pixel=PIXEL)["observation"]
moved = ask(op="move", world="reconstruction", displacement=[0, 0, .1], ticks=100)["observation"]
released = ask(op="release", world="reconstruction", ticks=10)["observation"]
reference = ask(op="grasp", pixel=PIXEL)["observation"]
sent = time.monotonic()
lifted = ask(op="move", displacement=[0, 0, .1], ticks=300)["observation"]
elapsed = time.monotonic() - sent
dropped = ask(op="release")["observation"]
print(json.dumps({"op": "progress", "text": json.dumps({
    "reconstruction": [o["total_ticks"] for o in (settled, still, grasp, moved, released)], "grasped": [grasp["grasped"], moved["grasped"], released["grasped"]],
    "reference_grasped": [reference["grasped"], lifted["grasped"], dropped["grasped"]], "elapsed": elapsed,
    "frame_keys": "frame" in lifted and "frame" not in moved})}), flush=True)
input()
ask(op="finish")
'''


def test_runtime_realtime_finish_replies_beside_a_lockstep_reconstruction_world(tmp_path):
    """realtime_reply = "finish" and realtime_reconstruction = true on a point-grasp level: the reconstruction world is an
    ordinary lock-step candidate world, frames stay reference-only, and a real-time move replies after its last tick."""
    from sim2sim.audit import read_audit
    scene = ROOT / "environments/blocks/scene.xml"
    project = io.BytesIO()
    with zipfile.ZipFile(project, "w") as archive:
        archive.writestr("scene.xml", scene.read_text())
    sim = Simulation(scene, CONFIG)
    sim.action({"op": "observe", "ticks": 500}, render=False)  # where the red block rests
    pixel = [round(p) for p in body_pixel(sim, "block_red")]
    sim.close()
    agent = BOTH_WORLDS.replace("PROJECT", repr(base64.b64encode(project.getvalue()).decode())).replace("PIXEL", repr(pixel))
    report = run_realtime_agent(tmp_path, agent, {**CONFIG, "frame_rate": 25, "realtime_reply": "finish", "realtime_reconstruction": True},
                                source={"scene": str(scene)}, evaluation={})
    assert report["reconstruction"] == [500, 500, 500, 600, 610] and report["grasped"] == [True, True, False], report
    assert report["reference_grasped"] == [True, True, False] and report["elapsed"] >= 300 * .002 and report["frame_keys"], report
    events = [event for _, event in read_audit(tmp_path / "run")]
    applied = [e["state"]["total_ticks"] for e in events if e.get("kind") == "applied" and e["world"] == "reference"]
    finished = [e["state"]["total_ticks"] for e in events if e.get("kind") == "finished"]
    assert len(applied) == 3 and finished == [applied[1] + 300] and applied[2] >= finished[0], (applied, finished)
    assert any(e.get("kind") == "worker_boundary" for e in events)


FRAME_BATCH = r'''
import json, time
input()
def ask(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())
thrown = ask(op="throw", protocol="drop")["observation"]
time.sleep(1.2)
frames = ask(op="frames", since=thrown["frame"] - 1, limit=100)["frames"]
print(json.dumps({"op": "progress", "text": json.dumps([f["frame"] for f in frames])}), flush=True)
input()
ask(op="finish")
'''


def test_runtime_records_a_full_frame_batch(tmp_path):
    """Regression (w24 fps100 runs): a 100-frame batch at 320x240 overflowed an audit reservation sized for 5 frames."""
    report = run_realtime_agent(tmp_path, FRAME_BATCH, {"width": 320, "height": 240, "depth": True, "camera": "fixed", "frame_rate": 100})
    assert report == list(range(report[0], report[0] + 100)), report


def test_rewind_continues_exactly_as_if_frozen():
    """A provider-failed attempt mid-throw: after rewind, the world recomputes the very frames (states at the same world times)
    that the run without the failure produced, on the same frame grid, and resumes from the time of the mark."""
    world = RealtimeWorld(Simulation(DIE, CONFIG), Simulation(DIE, CONFIG), 25, Launcher(MANIFEST["launcher"]))
    try:
        _, _, thrown = world.command({"op": "throw", "protocol": "toss"}, time.monotonic() + 5)
        time.sleep(.1)
        mark = world.mark()
        time.sleep(.6)  # the failed attempt: these frames are exactly what the unfailed run produces
        with world.lock:
            unfailed = {f["frame"]: f["state"] for f in world.kept if f["frame"] >= mark["next_frame"]}
        rewound = world.rewind(mark)
        assert world.next_frame == mark["next_frame"] and world.sim.total_ticks == mark["total_ticks"]
        assert rewound["discarded_frames"] >= len(unfailed) >= 12 and rewound["discarded_ticks"] >= 500, rewound
        time.sleep(.8)
        frames = world.frames(thrown["frame"] - 1, 100, time.monotonic() + 1)
        assert [f["frame"] for f in frames] == list(range(thrown["frame"], thrown["frame"] + len(frames)))
        assert np.allclose([f["state"]["time"] for f in frames], .04 * np.arange(len(frames)))
        assert set(unfailed) <= {f["frame"] for f in frames} and all(f["state"] == unfailed[f["frame"]] for f in frames if f["frame"] in unfailed)
    finally:
        assert world.close()["error"] is None


HELD_INFERENCE = r'''
import json
import os
input()
def ask(**request):
    print(json.dumps(request), flush=True)
    return json.loads(input())
first = ask(op="observe")["observation"]
assert ask(op="inference", messages=[{"role": "user", "content": "hi"}])["inference"]["content"] == "ok"
later = ask(op="observe")["observation"]
print(json.dumps({"op": "progress", "text": json.dumps(later["frame"] - first["frame"])}), flush=True)
input()
ask(op="finish")
'''


def test_runtime_freezes_the_world_for_a_failed_provider_attempt_only(tmp_path):
    """A 1.5 s provider-failed attempt is rewound (frozen like its backoff); the 0.5 s successful call still advances the world."""
    from sim2sim.audit import read_audit
    from sim2sim.runtime import ProviderUnavailable
    value = {"content": "ok", "tool_calls": [], "finish_reason": "stop", "model": "m", "summaries": [], "cost_usd": 1.0, "usage": None,
             "calls": 2, "remaining_calls": 8, "cumulative_tokens": 4, "remaining_tokens": None, "cumulative_cost_usd": 1.0, "remaining_cost_usd": None}
    attempts = []

    def call(*args):
        attempts.append(1)
        time.sleep(1.5 if len(attempts) == 1 else .5)
        if len(attempts) == 1:
            raise ProviderUnavailable("Inference wall-time budget exhausted")
        return value
    with patch("sim2sim.runtime.PROVIDER_BACKOFF", .3), patch("sim2sim.runtime.InferenceBroker.call", side_effect=call):
        advanced = run_realtime_agent(tmp_path, HELD_INFERENCE, {**CONFIG, "frame_rate": 25}, inference={"provider_hold_seconds": 60})
    assert 12 <= advanced <= 25, advanced  # 0.5 s of real time at 25 fps; without the rewind about 50
    holds = [e for _, e in read_audit(tmp_path / "run") if e.get("kind") == "provider_hold"]
    assert len(holds) == 1 and holds[0]["discarded_ticks"] >= 1400 and holds[0]["discarded_frames"] >= 35, holds
