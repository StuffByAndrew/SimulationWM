"""Gateway broker parsing and in-container harness loop; no live API, container or native simulation."""
import base64
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import time
import sys
import zipfile
from unittest.mock import patch

import pytest

from sim2sim.client import Client
from sim2sim.cli import main as cli
from sim2sim.runtime import TOOL_TRANSPORT_NOTE, _inference_process, BudgetStop, InferenceBroker, RuntimeFailure, WallClock, read_cost_pool, run

spec = importlib.util.spec_from_file_location("sandbox_agent", Path(__file__).resolve().parents[1] / "examples/sandbox_agent.py")
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

CONFIG = {"endpoint": "https://api.aqinference.com/v1/responses", "provider": "openai", "model": "gpt-6-astra",
          "reasoning_effort": "medium", "reasoning_summary": "auto", "api_key_env": "INFERENCE_API_KEY",
          "metadata": {"project": "amish-research", "feature": "sim2sim-agent-eval"}, "max_calls": 5, "max_cost_usd": 0.01}
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 16).decode()
# Recorded gateway response shapes (ids shortened; values as returned on 2026-11-02).
TOOL_CALL = {"id": "resp_08552d", "content": "", "toolCalls": [{"id": "call_43TM", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"echo hi\"}"}}],
             "finishReason": "tool_calls", "usage": {"promptTokens": 89, "completionTokens": 19, "totalTokens": 108, "cacheReadTokens": 0, "cacheWriteTokens": 0,
             "reasoningTokens": 0, "cacheStatus": "uncached"}, "cost": {"input": 0.00089, "output": 0.00095, "request": None, "image": None, "total": 0.00184,
             "currency": "USD", "source": "openrouter_catalog", "confidence": "estimated"}, "model": "gpt-6-astra", "provider": "openai", "latencyMs": 1500,
             "route": {"provider": "openai", "model": "gpt-6-astra", "routedVia": "direct", "fallbackUsed": False, "attempts": [{"attempt": 0, "provider": "openai",
             "model": "gpt-6-astra", "status": "success", "statusCode": 200, "latencyMs": 1500, "retryCount": 0, "fallbackReason": None, "error": None}]}}
CACHED = {**TOOL_CALL, "content": "91", "toolCalls": None, "finishReason": None, "cost": {"total": 0.010058, "currency": "USD"},
          "usage": {"promptTokens": 3, "completionTokens": 5, "totalTokens": 8, "cacheReadTokens": 9503, "cacheWriteTokens": 22, "reasoningTokens": 0, "cacheStatus": "cache_read_write"}}
TOOLS = [{"name": "bash", "description": "Run a command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]


class Response:
    def __init__(self, value):
        self.data = io.BytesIO(json.dumps(value).encode())
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read1(self, count): return self.data.read(count)


def test_gateway_payload_parsing_and_cost_budget():
    seen = []
    class Opener:
        def open(self, request, timeout):
            seen.append((json.loads(request.data), request.headers))
            return Response(TOOL_CALL)
    broker = InferenceBroker(CONFIG)
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}]},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "name": "bash", "arguments": "{\"command\":\"ls\"}"}]},
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "scene.xml"}]}]
    with patch.dict(os.environ, {"INFERENCE_API_KEY": "HOST-ONLY-TEST-KEY"}), patch("sim2sim.runtime.urllib.request.build_opener", return_value=Opener()):
        answer = broker._call({"op": "inference", "messages": messages, "tools": TOOLS}, 1)
    payload = seen[0][0]
    assert payload["model"] == "gpt-6-astra" and payload["provider"] == "openai" and payload["store"] is False
    assert payload["metadata"] == CONFIG["metadata"] and payload["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert payload["tools"] == [{"type": "function", "function": {**TOOLS[0]}}]
    assert payload["input"] == [{"role": "system", "content": [{"type": "input_text", "text": TOOL_TRANSPORT_NOTE}]},
        {"role": "system", "content": [{"type": "input_text", "text": "rules"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "look"}, {"type": "input_image", "imageUrl": "data:image/png;base64," + PNG}]},
        {"role": "user", "content": [{"type": "input_text", "text": "[host] Result of your bash call (id call_1, arguments {\"command\":\"ls\"}):"},
                                     {"type": "input_text", "text": "scene.xml"}]}]
    assert answer["tool_calls"] == [{"id": "call_43TM", "name": "bash", "arguments": "{\"command\":\"echo hi\"}"}]
    assert answer["cost_usd"] == 0.00184 and answer["usage"]["accountedTokens"] == 108 and answer["summaries"] == []
    assert "route" not in answer and "HOST-ONLY-TEST-KEY" not in json.dumps(answer)
    assert broker.parse(CACHED, {"bash"})["usage"]["accountedTokens"] == 8 + 9503 + 22
    broker.calls = 1
    assert broker.charge(answer)["remaining_cost_usd"] == pytest.approx(0.01 - 0.00184)
    broker.charge(broker.parse(CACHED, {"bash"}))
    with pytest.raises(RuntimeFailure, match="cost budget exhausted"):
        broker.call({"messages": messages}, 1)
    with pytest.raises(RuntimeFailure, match="omitted cost"):
        InferenceBroker(CONFIG).charge(broker.parse({**CACHED, "cost": {"total": None}}, {"bash"}))


def test_gateway_rejections():
    broker = InferenceBroker(CONFIG)
    for result in ({**TOOL_CALL, "model": "gpt-6-sol"}, {**TOOL_CALL, "route": {**TOOL_CALL["route"], "fallbackUsed": True}},
                   {**TOOL_CALL, "route": {**TOOL_CALL["route"], "provider": "openrouter"}}, {**TOOL_CALL, "route": None}):
        with pytest.raises(RuntimeFailure, match="substitution"):
            broker.parse(result, {"bash"})
    with pytest.raises(RuntimeFailure, match="invalid tool call"):
        broker.parse(TOOL_CALL, {"observe"})
    user = {"role": "user", "content": "x"}
    for request in ({"messages": [user, {"role": "tool", "tool_call_id": "call_9", "content": "x"}]},
                    {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c", "name": "rm", "arguments": "{}"}]}], "tools": TOOLS},
                    {"messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}]}]},
                    {"messages": [user], "model": "gpt-6-sol"}, {"messages": [user], "tools": [{"name": "bad name", "parameters": {"type": "object"}}]},
                    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]}):
        with pytest.raises(RuntimeFailure):
            broker.payload(request)
    for config in ({**CONFIG, "api": "chat"}, {k: v for k, v in CONFIG.items() if k != "metadata"}, {**CONFIG, "endpoint": "http://example.com"}):
        with pytest.raises(RuntimeFailure):
            InferenceBroker(config)


def test_wall_clock_kills_registered_work_and_rejects_nonfinite_budgets():
    for value in (float("nan"), float("inf"), -float("inf"), 0, -1, True):
        with pytest.raises(RuntimeFailure):
            WallClock(value)
    process = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(5)"])
    clock = WallClock(.05)
    try:
        clock.register(process)
        assert clock.expired.wait(1)
        assert process.wait(timeout=1) != 0
        with pytest.raises(RuntimeFailure, match="Hard wall"):
            clock.check()
    finally:
        clock.close()
        if process.poll() is None:
            process.kill()
            process.wait()


def test_configured_provider_missing_key_cannot_launch_agent(tmp_path):
    config = {"sandbox": {"image": "test", "command": ["agent"]}, "inference": CONFIG, "output_dir": str(tmp_path / "run")}
    with patch.dict(os.environ, {}, clear=True), patch("sim2sim.runtime.check_rootless"), patch("sim2sim.runtime.check_limits"), \
         patch("sim2sim.runtime.subprocess.Popen") as launch:
        with pytest.raises(RuntimeFailure, match="credential is missing"):
            run(config)
    launch.assert_not_called()


class Controller(Client):
    """The real client over an in-memory controller that records wire requests."""
    def __init__(self, replies, now, wall=3600.):
        self.task = {"type": "task", "task": "Reconstruct the scene.", "deadline_unix": now() + wall,
                     "actions": ["observe", "grasp", "move", "release", "reset", "load_reconstruction", "submit", "inference", "progress", "finish"],
                     "worlds": {"default": "reference", "available": ["reference", "reconstruction"]},
                     "action_schema": {"observe": {"ticks": "optional"}, "grasp": {"pixel": "[u,v]"}, "move": {"displacement": "[dx,dy,dz]", "ticks": 20},
                                       "release": {"ticks": "optional"}, "reset": "restore", "load_reconstruction": {"project_b64": "zip"},
                                       "submit": {"project_b64": "zip"}, "finish": "end run"},
                     "budgets": {"wall_only": True, "active_seconds": None, "wall_seconds": wall},
                     "inference": {"model": "gpt-6-astra", "enabled": True}, "submission": {"max_bytes": 1 << 20},
                     "observation": {"rgb": PNG, "width": 4, "height": 4, "time": 0., "calibration": {"intrinsics": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}}
        self.replies, self.requests, self.notes = list(replies), [], []

    def request(self, op, **kwargs):
        self.requests.append({"op": op, **kwargs})
        if op == "inference":
            InferenceBroker(CONFIG).payload(self.requests[-1])  # The harness wire shape passes strict broker validation.
            if not self.replies:
                return {"ok": True, "inference": {"budget_stop": True, "reason": "host stop", "deadline_unix": self.task["deadline_unix"]}}
            calls = [{"id": "call_%d_%d" % (len(self.requests), i), "name": name, "arguments": json.dumps(args)} for i, (name, args) in enumerate(self.replies.pop(0))]
            return {"ok": True, "inference": {"content": "Testing the next hypothesis.", "tool_calls": calls, "usage": None,
                                              "deadline_unix": self.task["deadline_unix"]}}
        if op == "progress":
            self.notes.append((kwargs["origin"], kwargs["text"]))
            return {"ok": True}
        if op == "submit":
            return {"ok": True, "submission": 1, "status": "ok"}
        if op == "finish":
            return {"ok": True, "status": "finished"}
        return {"ok": True, "world": kwargs.get("world", "reference"), "observation": {"rgb": PNG, "time": .04, "grasped": False}, "remaining_ticks": None}


def test_harness_loop_bash_actions_guarded_finish(tmp_path):
    replies = [[("bash", {"command": "mkdir -p project && echo '<mujoco/>' > project/scene.xml && cat project/scene.xml"})],
               [("load_reconstruction", {}), ("observe", {"world": "reference", "ticks": 2}), ("observe", {"world": "reconstruction", "ticks": 2})],
               [("finish", {})], [("submit", {})], [("finish", {})], [("finish", {})]]
    controller = Controller(replies, now=lambda: 1000.)
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    loop.run()
    ops = [r["op"] for r in controller.requests if r["op"] not in ("inference", "progress")]
    assert ops == ["load_reconstruction", "observe", "observe", "submit", "finish"]
    inferences = [r for r in controller.requests if r["op"] == "inference"]
    assert len(inferences) == 6 and all(r["messages"][0] == {"role": "system", "content": agent.SYSTEM} for r in inferences)
    assert {tool["name"] for tool in inferences[0]["tools"]} == {"bash", "view_image", "observe", "grasp", "move", "release", "reset", "load_reconstruction", "submit", "finish"}
    results = [m for m in inferences[-1]["messages"] if m["role"] == "tool"]
    assert "exit code 0\n<mujoco/>" in results[0]["content"][0]["text"]
    assert all("remaining wall time 1:00:00" in m["content"][-1]["text"] for m in results)
    assert any(part["type"] == "image_url" for part in results[2]["content"]) and (tmp_path / "observations/00003-reference-rgb.png").exists()
    assert "no reconstruction has been submitted" in results[4]["content"][0]["text"]
    assert "you have NOT validated" in results[6]["content"][0]["text"]
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode([r for r in controller.requests if r["op"] == "submit"][0]["project_b64"])))
    assert archive.read("scene.xml") == b"<mujoco/>\n"
    assert [text for origin, text in controller.notes if "Intercepted" in text] == ["Intercepted an early finish request with 1:00:00 remaining."]
    assert ("model", "Testing the next hypothesis.") in controller.notes


def test_harness_deadline_compaction_and_image_pruning(tmp_path):
    clock = [0.]
    controller = Controller([[("observe", {"world": "reference"})]] * 30, now=lambda: clock[0], wall=1000.)
    loop = agent.Agent(controller, workspace=tmp_path, max_images=4, keep_turns=2, reserve_seconds=100, keep_image_files=3, now=lambda: clock[0])
    original = loop.infer
    def infer(messages):
        clock[0] += 60
        reply = original(messages)
        reply["usage"] = {"promptTokens": 10, "cacheReadTokens": 200000 if len(loop.turns) == 6 else 0, "cacheWriteTokens": 0}
        return reply
    loop.infer = infer
    loop.run()
    assert controller.requests[-1]["op"] == "finish" and "automatically" in controller.notes[-1][1]
    assert loop.summary == "Testing the next hypothesis." and len(loop.turns) <= 2 + 15
    assert len(list((tmp_path / "observations").iterdir())) == 3
    images = [p for m in loop.messages()[2:] if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image_url"]
    assert len(images) <= 4


def test_shared_cost_pool_ledger_threshold_and_monitor(tmp_path, capsys):
    config = {**CONFIG, "max_cost_usd": 58., "cost_pool": "wave1", "cost_pool_usd": 10., "cost_ledger_dir": str(tmp_path), "call_reserve_usd": 1.}
    (tmp_path / "wave1").mkdir()
    (tmp_path / "wave1/other.json").write_text(json.dumps({"cost_usd": 5., "inflight_reserve_usd": 1., "calls": 3, "tokens": 900}))
    broker = InferenceBroker(config, run_id="mine")
    assert broker.stop_reason() is None
    broker.calls = 1
    broker.charge(broker.parse({**CACHED, "cost": {"total": 2.5, "currency": "USD"}}, {"bash"}))
    broker.write_ledger(0.)
    assert broker.stop_reason() == "Shared inference cost pool exhausted"  # 10 - (5 + 1) - 2.5 < 2 reserves
    with pytest.raises(BudgetStop, match="pool exhausted"):
        broker.call({"messages": [{"role": "user", "content": "x"}]}, 1)
    record = read_cost_pool(tmp_path / "wave1")["mine"]
    assert set(record) == {"run_id", "pool", "cost_usd", "inflight_reserve_usd", "calls", "tokens", "updated_at"} and record["cost_usd"] == 2.5
    assert cli(["cost", "--pool", "wave1", "--ledger", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["total_cost_usd"] == 7.5
    with pytest.raises(RuntimeFailure, match="already exists"):
        InferenceBroker(config, run_id="mine")
    solo = InferenceBroker({**config, "cost_pool_usd": 1000.}, run_id="solo")
    with pytest.raises(RuntimeFailure, match="omitted cost"):
        solo.charge(solo.parse({**CACHED, "cost": None}, {"bash"}))
    assert solo.stop_reason() == "Provider omitted cost; further inference is disabled"
    # A transiently torn/stale read (NFS replace race, wave-1 job 57186237) is retried, not treated as exhaustion.
    real = Path.read_text
    flaky = iter([OSError(116, "Stale file handle"), "{"])
    def read_text(self, *args, **kwargs):
        if self.name == "other.json":
            value = next(flaky, None)
            if isinstance(value, Exception):
                raise value
            if value is not None:
                return value
        return real(self, *args, **kwargs)
    with patch.object(Path, "read_text", read_text), patch("sim2sim.runtime.time.sleep"):
        assert read_cost_pool(tmp_path / "wave1")["other"]["cost_usd"] == 5.
    (tmp_path / "wave1/other.json").write_text("{")
    assert "unreadable" in InferenceBroker({**config, "cost_pool_usd": 1000.}, run_id="third").stop_reason()
    assert InferenceBroker({**CONFIG, "max_cost_usd": 15., "call_reserve_usd": 3.}).stop_reason() is None
    # The spawned network worker must not rebuild the pool (regression: smoke run 57180717 failed here).
    import multiprocessing
    parent, child = multiprocessing.Pipe(duplex=False)
    with patch.object(InferenceBroker, "_call", lambda self, request, timeout: {"ledger": self.ledger}):
        _inference_process(config, {}, 1, child)
    assert parent.recv() == (True, {"ledger": None}, False)
    assert InferenceBroker({**CONFIG, "max_cost_usd": 5., "call_reserve_usd": 3.}).stop_reason() == "Run inference cost budget exhausted"


@pytest.mark.parametrize("submit_first", [False, True])
def test_harness_budget_stop_submits_unsubmitted_work_then_finishes(tmp_path, submit_first):
    replies = [[("bash", {"command": "mkdir -p project && echo '<mujoco/>' > project/scene.xml"})]] + ([[("submit", {})]] if submit_first else [])
    controller = Controller(replies, now=lambda: 1000.)
    agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.).run()
    assert [r["op"] for r in controller.requests if r["op"] not in ("inference", "progress")] == ["submit", "finish"]
    assert any(text.startswith("Inference budget exhausted (host stop)") for _, text in controller.notes)


def test_wall_clock_hold_extends_the_deadline_and_excludes_the_hold():
    clock = WallClock(.4)
    try:
        with clock.hold():
            time.sleep(.6)
            assert not clock.expired.is_set() and clock.remaining() > .3
        assert clock.held > .55 and clock.remaining() > .3 and not clock.expired.is_set()
        assert clock.expired.wait(2)
    finally:
        clock.close()


def test_harness_reanchors_its_deadline_on_every_reply(tmp_path):
    controller = Controller([[("observe", {"world": "reference"})]], now=lambda: 1000.)
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    controller.task["deadline_unix"] += 500  # e.g. a host-side hold of 500 s
    loop.infer(loop.messages())
    assert loop.left() == 4100


def test_harness_sequence_runs_agent_written_steps_and_saves_outputs(tmp_path):
    controller = Controller([], now=lambda: 1000.)
    controller.task["actions"].insert(4, "sequence")
    controller.task["action_schema"]["sequence"] = {"steps_file": "path"}
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert "sequence" in loop.schemas
    steps = [{"op": "observe", "ticks": 5}, {"op": "move", "displacement": [0, 0, .01], "ticks": 3}, {"op": "release"}]
    (tmp_path / "steps.json").write_text(json.dumps(steps))
    parts, done = loop.execute({"id": "c", "name": "sequence", "arguments": json.dumps({"world": "reconstruction", "steps_file": str(tmp_path / "steps.json")})})
    sent = [r for r in controller.requests if r["op"] != "progress"]
    assert not done and [r["op"] for r in sent] == ["observe", "move", "release"] and all(r["world"] == "reconstruction" for r in sent)
    records = json.loads((tmp_path / "sequences/0001.json").read_text())
    assert [r["op"] for r in records] == ["observe", "move", "release"] and "rgb" not in records[0]["observation"]
    assert "Ran 3 of 3 steps" in parts[0]["text"] and any(p["type"] == "image_url" for p in parts)
    (tmp_path / "bad.json").write_text(json.dumps([{"op": "finish"}]))
    parts, _ = loop.execute({"id": "d", "name": "sequence", "arguments": json.dumps({"world": "reference", "steps_file": str(tmp_path / "bad.json")})})
    assert parts[0]["text"].startswith("ERROR: steps_file must hold")


def test_pausable_bash_runs_without_limit_only_while_the_agent_waits(tmp_path):
    controller = Controller([[("bash", {"command": "sleep 100", "check_seconds": 1})]], now=time.time)
    loop = agent.Agent(controller, workspace=tmp_path, bash_mode="pausable", now=time.time)
    assert {"bash", "bash_resume", "bash_kill", "view_image"} <= set(loop.schemas) and set(loop.schemas["bash"]["properties"]) == {"command", "check_seconds"}
    call = lambda name, **args: loop.execute({"id": "c", "name": name, "arguments": json.dumps(args)})[0][0]["text"]
    def ours():  # live processes started from this test's workspace
        found = {}
        for pid, state in agent.descendants().items():
            try:
                if os.readlink("/proc/%d/cwd" % pid) == str(tmp_path):
                    found[pid] = state
            except OSError:
                pass
        return found
    assert call("bash", command="echo done") == "exit code 0\ndone\n"
    # A detached (double-forked, new session) loop and a foreground loop: both may only run between check-ins.
    loops = "(setsid bash -c 'while true; do echo x >> detached.txt; sleep .05; done' &); while true; do echo tick; echo x >> fg.txt; sleep .05; done"
    out = call("bash", command=loops, check_seconds=1)
    assert out.startswith("paused after 1 s of running time") and "tick" in out
    assert len(ours()) >= 2 and all(state in "tT" for state in ours().values())  # both loops (a short sleep may be between runs)
    sizes = lambda: [(tmp_path / name).stat().st_size for name in ("fg.txt", "detached.txt")]
    before = sizes()
    time.sleep(.5)
    assert sizes() == before
    assert call("observe", world="reference").startswith("ERROR: a bash command is paused")
    assert call("bash", command="echo no").startswith("ERROR: a bash command is paused")
    out = call("bash_resume", check_seconds=1)
    assert out.startswith("paused after 2 s") and all(a > b for a, b in zip(sizes(), before))
    assert call("bash_kill").startswith("killed by bash_kill after 2 s") and ours() == {} and loop.job is None
    assert call("bash_kill").startswith("ERROR: no bash command is paused")
    # A finished command leaves nothing behind, even a detached process.
    assert call("bash", command="(setsid sleep 100 &); echo started") == "exit code 0\nstarted\n" and ours() == {}
    # Only the session deadline ends a command without the agent's choice.
    loop.deadline = time.time() + loop.reserve + 2
    assert call("bash", command="sleep 100", check_seconds=50).startswith("killed because the session is ending") and ours() == {}
    # A command still paused when the host stops the session is killed before finishing.
    loop.deadline = time.time() + 3600
    loop.run()
    assert loop.job is None and ours() == {} and controller.requests[-1]["op"] == "finish"


def test_harness_realtime_predictor_task_frames_and_controller_channel(tmp_path):
    controller = Controller([], now=lambda: 1000.)
    task = controller.task
    task["actions"] = ["observe", "grasp", "move", "release", "frames", "throw", "reset", "submit", "inference", "progress", "finish"]
    task["action_schema"].update(frames={"since": "index"}, throw={"protocol": "name"})
    task.update(realtime={"frame_rate_hz": 25}, submission={"max_bytes": 1 << 20, "kind": "predictor"}, worlds={"default": "reference", "available": ["reference"]},
                code_channel={"path": str(tmp_path / "controller.sock"), "ops": ["observe", "frames", "throw"]})
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert loop.system == agent.SYSTEM_PREDICTOR % agent.PREDICTOR_WORLDS["realtime"] and loop.guard == agent.GUARD_PREDICTOR
    lockstep = agent.Agent(Controller([], now=lambda: 1000.), workspace=tmp_path, now=lambda: 1000.)
    lockstep.task["submission"]["kind"] = "predictor"
    assert agent.prompts(lockstep.task)[0] == agent.SYSTEM_PREDICTOR % agent.PREDICTOR_WORLDS["lockstep"] and agent.prompts(controller.task)[2] == agent.GUARD_PREDICTOR
    lockstep.task["submission"]["kind"] = "parameters"
    assert all("predictor" not in text and "estimates" in text for text in agent.prompts(lockstep.task))
    assert "world" not in loop.schemas["throw"]["properties"] and loop.schemas["observe"]["required"] == []
    rendered = loop.render({"ok": True, "frames": [{"rgb": PNG, "frame": 3}, {"rgb": PNG, "frame": 4}]}, "reference")
    reply = json.loads(rendered[0]["text"])
    assert len(rendered) == 1 and [f["frame"] for f in reply["frames"]] == [3, 4] and all(Path(f["saved_images"][0]).exists() for f in reply["frames"])
    script = tmp_path / "channel.py"
    script.write_text("import json\nfrom sim2sim.client import Channel\nc = Channel(%r)\nprint(json.dumps(c.request('throw', protocol='drop', world='reference')))\n"
                      "try:\n    c.request('submit', project_b64='')\nexcept RuntimeError as e:\n    print('rejected', e)\n"
                      # A non-finite value is the agent code's error: Channel refuses to send it (test_client_never_sends_non_finite_json
                      # covers the harness's own writer, which a raw NaN line through the relay reaches).
                      "try:\n    c.request('throw', protocol=float('nan'))\nexcept ValueError as e:\n    print('nan refused', e)\n"
                      % str(tmp_path / "controller.sock"))
    output = loop.bash("PYTHONPATH=%s python3 %s" % (Path(agent.__file__).resolve().parents[1] / "src", script), 60)
    assert output.startswith("exit code 0") and '"ok": true' in output and "rejected op must be one of" in output, output
    assert "nan refused Out of range float values" in output, output
    assert [r["op"] for r in controller.requests if r["op"] != "progress"] == ["throw"] and loop.channel_requests == 2
    assert not (tmp_path / "controller.sock").exists()
    # Pausable bash: the channel serves only while the command runs and closes with it.
    paused = agent.Agent(controller, workspace=tmp_path, bash_mode="pausable", now=time.time)
    paused.deadline = time.time() + 3600
    script.write_text("import json, time\nfrom sim2sim.client import Channel\nc = Channel(%r)\nprint(c.request('observe', world='reference')['ok'], flush=True)\n"
                      "time.sleep(100)\n" % str(tmp_path / "controller.sock"))
    before = len(controller.requests)
    out = paused.bash_start("PYTHONPATH=%s python3 %s" % (Path(agent.__file__).resolve().parents[1] / "src", script), 2)
    assert out.startswith("paused after") and "True" in out and paused.channel_requests == 1, out
    assert [r["op"] for r in controller.requests[before:]] == ["observe"] and (tmp_path / "controller.sock").exists()
    assert paused.bash_end("killed").startswith("killed") and not (tmp_path / "controller.sock").exists()


def test_client_never_sends_non_finite_json():
    """w39 skills-2: agent code sent NaN camera coordinates through the channel; the harness's client wrote non-JSON wire
    bytes and the controller ended the run. The client now raises ValueError (relayed to the agent's code as an error reply)
    and writes nothing."""
    import io
    wire = io.StringIO()
    with pytest.raises(ValueError, match="Out of range float values"):
        Client(reader=io.StringIO('{"type": "task"}\n'), writer=wire).request("camera", pos=[float("nan"), 0., .5], lookat=[0., 0., 0.4])
    assert wire.getvalue() == ""


def test_harness_realtime_reconstruction_keeps_world_and_adds_one_prompt_sentence(tmp_path):
    """[simulation] realtime_reconstruction: both worlds stay addressable; only that task's system prompt gains one sentence."""
    import hashlib
    lockstep = Controller([], now=lambda: 1000.)
    assert hashlib.sha256(agent.prompts(lockstep.task)[0].encode()).hexdigest() == "8038c4d2a55c58e5d7f6ba3fa6e8398e1e598df9861f37a70f4bfc73d5711a81"
    controller = Controller([], now=lambda: 1000.)
    task = controller.task
    task["actions"] = ["observe", "grasp", "move", "release", "frames", "sequence", "reset", "load_reconstruction", "submit", "inference", "progress", "finish"]
    task["action_schema"].update(frames={"since": "index", "world": "reference only"}, sequence={"steps_file": "path"})
    task["realtime"] = {"frame_rate_hz": 25}
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert loop.system == agent.SYSTEM.replace("compare the results directly.", "compare the results directly." + agent.REALTIME_RECONSTRUCTION)
    assert loop.system != agent.SYSTEM and (loop.compact_text, loop.guard) == (agent.COMPACT, agent.GUARD)
    assert all("world" in loop.schemas[op]["required"] for op in ("observe", "move", "release", "reset", "sequence"))
    assert "world" not in loop.schemas["frames"]["properties"]
    task["submission"]["kind"] = "predictor"
    assert agent.prompts(task)[0] == agent.SYSTEM_PREDICTOR % (agent.PREDICTOR_WORLDS["lockstep"] + agent.REALTIME_RECONSTRUCTION)
    (tmp_path / "steps.json").write_text(json.dumps([{"op": "observe"}, {"op": "move", "displacement": [0, 0, .01], "ticks": 3}]))
    for world in ("reconstruction", "reference"):
        loop.execute({"id": "c", "name": "sequence", "arguments": json.dumps({"world": world, "steps_file": str(tmp_path / "steps.json"), "images": "none"})})
    sent = [r for r in controller.requests if r["op"] != "progress"]
    assert [(r["op"], r["world"]) for r in sent] == [("observe", "reconstruction"), ("move", "reconstruction"), ("observe", "reference"), ("move", "reference")]


def test_harness_two_point_grasps_tools_require_grasp_index():
    task = Controller([], now=lambda: 1000.).task
    single = {tool["name"]: tool["parameters"] for tool in agent.tool_schemas(task)}
    assert all("grasp_index" not in single[op]["properties"] for op in ("grasp", "move", "release"))
    for op in ("grasp", "move", "release"):
        task["action_schema"][op]["grasp_index"] = "0 or 1"
    two = {tool["name"]: tool["parameters"] for tool in agent.tool_schemas(task)}
    for op in ("grasp", "move", "release"):
        assert two[op]["properties"]["grasp_index"] == {"type": "integer", "minimum": 0, "maximum": 1} and "grasp_index" in two[op]["required"]
    assert two["observe"] == single["observe"]


class Phased(Controller):
    """A two-phase task: begin_task's reply carries the phase block, which the real Client.request moves to self.phase."""
    request = Client.request
    PHASE = {"name": "task", "task": "Put the ball in the basket.", "seconds": 1200., "remaining_wall_seconds": 1200., "resets": False,
             "reconstruction": False, "actions": ["observe", "grasp", "move", "release", "submit", "inference", "progress", "finish"],
             "worlds": {"default": "reference", "available": ["reference"]}, "observation": {"rgb": PNG, "time": 0.}}

    def __init__(self, replies, now):
        super().__init__(replies, now)
        self.phase, self.now = None, now
        self.task["actions"].insert(self.task["actions"].index("finish"), "begin_task")
        self.task["action_schema"]["begin_task"] = "end the explore phase"
        self.task["phases"] = {"current": "explore", "explore_seconds": 2400., "task_seconds": 1200., "task_resets": False, "task_reconstruction": False}

    def exchange(self, request):
        op = request.pop("op")
        if op != "begin_task":
            return Controller.request(self, op, **request)
        self.requests.append({"op": op})
        self.task["deadline_unix"] = self.now() + 1200.
        return {"ok": True, "status": "task phase started", "phase": self.PHASE}


def test_harness_two_phase_task_message_tools_and_finish(tmp_path):
    replies = [[("finish", {})], [("observe", {"world": "reference"}), ("begin_task", {})], [("reset", {"world": "reference"})],
               [("finish", {})], [("finish", {})]]
    controller = Phased(replies, now=lambda: 1000.)
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert (loop.system, loop.compact_text, loop.guard) == (agent.SYSTEM_PHASES % agent.PHASES_WORLDS["lockstep"], agent.COMPACT_PHASES, agent.GUARD_PHASES)
    loop.run()
    assert [r["op"] for r in controller.requests if r["op"] not in ("inference", "progress")] == ["observe", "begin_task", "finish"]
    inferences = [r for r in controller.requests if r["op"] == "inference"]
    names = [{tool["name"] for tool in r["tools"]} for r in inferences]
    assert {"begin_task", "reset", "load_reconstruction"} <= names[1] and not {"begin_task", "reset", "load_reconstruction"} & names[2]
    assert "world" not in next(tool for tool in inferences[2]["tools"] if tool["name"] == "observe")["parameters"]["properties"]
    assert all("basket" not in json.dumps(r["messages"]) for r in inferences[:2])
    tools = [m for m in inferences[-1]["messages"] if m["role"] == "tool"]
    assert "task phase has not begun" in tools[0]["content"][0]["text"] and "explore phase: 0:40:00 remain" in tools[0]["content"][-1]["text"]
    switch = tools[2]["content"]  # begin_task's result, then the task statement with the fresh observation
    statement = next(i for i, part in enumerate(switch) if part["type"] == "text" and part["text"].startswith(agent.PHASE_START))
    assert "Put the ball in the basket." in switch[statement]["text"] and "observation" not in json.loads(switch[statement]["text"][len(agent.PHASE_START):])
    assert any(part["type"] == "image_url" for part in switch[statement:]) and switch[-1]["text"].startswith("[remaining wall time 0:20:00")
    assert "not an available tool" in tools[3]["content"][0]["text"] and "irreversibly ends the task phase" in tools[4]["content"][0]["text"]
    loop.summary = "Earlier work."
    assert agent.PHASE_START in loop.messages()[2]["content"]  # the statement survives compaction


def test_harness_weld_move_tool_offers_optional_rotation():
    task = Controller([], now=lambda: 1000.).task
    connect = {tool["name"]: tool["parameters"] for tool in agent.tool_schemas(task)}
    assert "rotation" not in connect["move"]["properties"]
    task["action_schema"]["move"]["rotation"] = "optional [rx,ry,rz] world rotation vector"
    weld = {tool["name"]: tool["parameters"] for tool in agent.tool_schemas(task)}
    assert weld["move"]["properties"]["rotation"] == agent.NUMBERS(3) and "rotation" not in weld["move"]["required"]
    assert {op: weld[op] for op in weld if op != "move"} == {op: connect[op] for op in connect if op != "move"}


def test_harness_aids_are_separate_switches(tmp_path):
    """Each aid changes only its own behavior; without switches the harness is unchanged."""
    class Worlds(Controller):
        def request(self, op, **kwargs):  # reference force 1 N per held move, the candidate 2 N: a residual the replay must report
            reply = super().request(op, **kwargs)
            if "observation" in reply:
                reply["observation"]["wrench"] = {"force": [(1. if kwargs.get("world") == "reference" else 2.) * (op == "move"), 0., 0.]}
            return reply
    plain = agent.Agent(Worlds([], now=lambda: 1000.), workspace=tmp_path / "plain", now=lambda: 1000.)
    assert plain.system == agent.SYSTEM and "ledger" not in plain.schemas and plain.recitation() == ""
    plain.execute({"id": "a", "name": "move", "arguments": json.dumps({"world": "reference", "displacement": [0, 0, .01]})})
    assert plain.episodes[0]["steps"] == []

    controller = Worlds([[]], now=lambda: 1000.)
    # Replays run the agent's project in a local copy of the reconstruction world: a real scene and public settings.
    controller.task["public_tool_config"] = {"width": 160, "height": 120, "wrench": True, "depth": True, "default_ticks": 20, "timestep": .002,
                                             "grasp_solref": [.01, 1], "grasp_solimp": [.9, .95, .001, .5, 2]}
    loop = agent.Agent(controller, workspace=tmp_path, aids=["replay", "ledger", "skeptic", "coverage"], now=lambda: 1000.)
    assert all(agent.AIDS[aid] in loop.system for aid in agent.AIDS) and "ledger" in loop.schemas
    scene = Path(__file__).resolve().parents[1] / "environments/blocks/scene.xml"
    from sim2sim.simulation import Simulation
    probe = Simulation(scene, dict(controller.task["public_tool_config"], camera="fixed"))
    pixel = next([u, v] for v in range(0, 120, 4) for u in range(0, 160, 4) if probe._raycast([u, v]) is not None)  # a movable block
    probe.close()
    call = lambda name, **args: loop.execute({"id": "c", "name": name, "arguments": json.dumps(args)})[0]
    call("grasp", world="reference", pixel=pixel)
    call("move", world="reference", displacement=[0, 0, .02], ticks=10)
    call("reset", world="reference")
    call("grasp", world="reference", pixel=pixel)
    call("move", world="reference", displacement=[.01, 0, 0])
    assert [len(e["steps"]) for e in loop.episodes] == [2, 2] and loop.episodes[0]["ticks"] == 10
    assert "z [0.000, 0.020]" in loop.coverage() and "2 episodes" in loop.coverage()
    (tmp_path / "project").mkdir()
    (tmp_path / "project/scene.xml").write_text(scene.read_text())
    before = len(controller.requests)
    report = call("load_reconstruction")[-1]["text"]
    assert report.startswith("Replay #1 of 2 recorded reference episodes") and "local copy of the reconstruction world" in report
    assert "wrench mean |d|" in report and "complete episodes" in report and "stopped" not in report
    sent = [r["op"] for r in controller.requests[before:] if r["op"] != "progress"]
    assert sent == ["load_reconstruction"]  # replays never touch the controller: no ticks and one researcher evaluation per load
    assert "worse by more than 10% on episodes none" in call("load_reconstruction")[-1]["text"]
    assert call("ledger", kind="anomaly", text="force spike at 48 mm")[0]["text"].startswith('{"hypothesis":[],"anomaly":[{"id":"A1"')
    assert "Open anomalies: A1 (open 0 min) force spike" in loop.recitation()
    parts = call("submit")
    assert "candidate of replay #2" in parts[-2]["text"] and parts[-1]["text"].startswith("Independent review")
    review = [r for r in controller.requests if r["op"] == "inference"][-1]
    assert review["messages"][0]["content"] == agent.SKEPTIC and "tools" not in review
    assert '"op":"move"' in review["messages"][1]["content"][2]["text"]
    assert "anomalies are still open: A1" in call("finish")[0]["text"]
    call("ledger", kind="anomaly", id="A1", status="resolved", evidence="latch modelled")
    assert "you have NOT validated" in call("finish")[0]["text"]
    assert json.loads((tmp_path / "LEDGER.json").read_text())["anomaly"][0]["status"] == "resolved"


def test_default_prompts_and_messages_are_pinned(tmp_path):
    """Every default-mode text, tool description and first message stays byte-identical (hashes taken before the minimal prompt)."""
    import hashlib
    names = ("SYSTEM", "COMPACT", "GUARD", "SYSTEM_PREDICTOR", "PREDICTOR_WORLDS", "REALTIME_RECONSTRUCTION", "SYSTEM_REALTIME", "COMPACT_PREDICTOR",
             "GUARD_PREDICTOR", "SYSTEM_PHASES", "PHASES_WORLDS", "COMPACT_PHASES", "GUARD_PHASES", "PHASE_START", "PARAMETERS", "AIDS", "SKEPTIC",
             "LEDGER_TOOL", "LOCAL", "PAUSABLE")
    texts = json.dumps({name: getattr(agent, name) for name in names}, sort_keys=True)
    assert hashlib.sha256(texts.encode()).hexdigest() == "c62a3eb7666a85557f1a15c7e17874ecf4ec823eba97d9215e014628b9e6f1eb"
    for index, (cls, pinned) in enumerate(((Controller, "9a460a53616e941980967b761d327c6c44435764ee4417ef09fa90f0ca0bb7eb"),
                                           (Phased, "c5959f82d7f758c72874b54ad6a728ea934586855b5f07be7cd2550fae460a61"))):
        workspace = tmp_path / str(index)
        loop = agent.Agent(cls([], now=lambda: 1000.), workspace=workspace, now=lambda: 1000.)
        rendered = json.dumps([loop.system, loop.compact_text, loop.guard, loop.tools, loop.task_message], sort_keys=True)
        assert hashlib.sha256(rendered.replace(str(workspace), "WS").encode()).hexdigest() == pinned


class Minimal(Phased):
    """A two-phase task with [harness] prompt = "minimal", shaped as the runtime sends it (Panda arm, one world, channel)."""
    PHASE = {**Phased.PHASE, "task": "A basket is now in the scene.", "actions": ["observe", "arm_target", "camera", "inference", "progress", "finish"]}

    def __init__(self, replies, now, socket_path):
        super().__init__(replies, now)
        wall = self.task["deadline_unix"] - now()
        self.task = {"type": "task", "protocol": 1, "task": "Develop code skills.", "deadline_unix": self.task["deadline_unix"],
                     "actions": ["observe", "arm_target", "camera", "reset", "inference", "progress", "begin_task", "finish"],
                     "worlds": {"default": "reference", "available": ["reference"]},
                     "action_schema": {"observe": {"ticks": "optional"}, "arm_target": {"joint_targets": "seven", "gripper_width_m": "width", "ticks": "n"},
                                       "camera": {"pos": "[x,y,z]", "lookat": "[x,y,z]"}, "reset": "restore", "inference": {"messages": "m"},
                                       "progress": {"text": "t"}, "begin_task": "end the explore phase", "finish": "end run"},
                     "observation_contract": {"rgb": "PNG"}, "seconds_per_tick": .002,
                     "public_tool_config": {"width": 4, "height": 4, "rgb": True, "depth": True, "calibration": True, "movable_camera": True, "default_ticks": 20},
                     "inference": {"model": "m", "enabled": True},
                     "budgets": {"wall_only": True, "active_seconds": None, "wall_seconds": wall, "remaining_wall_seconds": wall - .5},
                     "phases": {"current": "explore", "explore_seconds": 2400, "task_seconds": 1200, "task_resets": False, "task_reconstruction": False,
                                "protocol": "two phases"},
                     "code_channel": {"path": socket_path, "ops": ["observe", "arm_target", "camera", "reset"]},
                     "harness": {"prompt": "minimal"}, "observation": {"rgb": PNG, "time": 0.}}


def test_harness_minimal_prompt_first_message_tools_channel_and_phase_switch(tmp_path):
    socket_path = str(tmp_path / "controller.sock")
    (tmp_path / "skill.py").write_text("from sim2sim.client import Channel\nreply = Channel(%r).request('arm_target', joint_targets=[0, 0, 0, -1.57, 0, 1.57, "
                                       "-.78], gripper_width_m=.08, ticks=50)\nprint('skill', reply['ok'])\n" % socket_path)
    (tmp_path / "project").mkdir()
    (tmp_path / "project/scene.xml").write_text("<mujoco/>")  # never submitted: the minimal task has no submit
    command = "PYTHONPATH=%s python3 skill.py" % (Path(agent.__file__).resolve().parents[1] / "src")
    replies = [[("observe", {})], [("bash", {"command": command})], [("begin_task", {})], [("finish", {})], [("finish", {})]]
    controller = Minimal(replies, lambda: 1000., socket_path)
    loop = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert (loop.system, loop.compact_text, loop.guard) == (agent.SYSTEM_MINIMAL, agent.COMPACT_MINIMAL, agent.GUARD_PHASES)
    loop.run()
    assert [r["op"] for r in controller.requests if r["op"] not in ("inference", "progress")] == ["observe", "arm_target", "begin_task", "finish"]
    assert [r for r in controller.requests if r["op"] == "arm_target"][0]["ticks"] == 50 and loop.channel_requests == 1
    inferences = [r for r in controller.requests if r["op"] == "inference"]
    first = inferences[0]
    assert first["messages"][0] == {"role": "system", "content": agent.SYSTEM_MINIMAL}
    expected = {"actions": ["observe", "arm_target", "camera", "reset", "begin_task", "finish"],
                "action_schema": {"observe": {"ticks": "optional"}, "arm_target": {"joint_targets": "seven", "gripper_width_m": "width", "ticks": "n"},
                                  "camera": {"pos": "[x,y,z]", "lookat": "[x,y,z]"}, "reset": "restore", "begin_task": "end the explore phase", "finish": "end run"},
                "observation_contract": {"rgb": "PNG"}, "seconds_per_tick": .002, "phases": {"explore_seconds": 2400, "task_seconds": 1200},
                "code_channel": {"path": socket_path, "ops": ["observe", "arm_target", "camera", "reset"]}, "remaining_wall_seconds": 3599}
    content = first["messages"][1]["content"]
    assert content[0]["text"] == "Develop code skills.\n\n" + json.dumps(expected, separators=(",", ":"))
    assert json.loads(content[1]["text"])["observation"] == {"time": 0.} and content[2]["text"].startswith("rgb image (")
    assert content[3]["type"] == "image_url" and len(content) == 4
    assert [tool["name"] for tool in first["tools"]] == list(agent.MINIMAL_TOOLS)
    descriptions = {tool["name"]: tool["description"] for tool in first["tools"]}
    assert descriptions["view_image"] == "Show a PNG or JPEG file from the sandbox." and descriptions["bash"] == agent.LOCAL["bash"][0]
    seen = (agent.SYSTEM_MINIMAL + content[0]["text"] + "".join(descriptions.values())).lower()
    assert [word for word in ("mujoco", "mjcf", "scene.xml", "submit", "reconstruction") if word in seen] == []
    assert [word for word in agent.MINIMAL_FORBIDDEN if word in json.dumps(first["tools"]).lower()] == []
    tools = [m for m in inferences[-1]["messages"] if m["role"] == "tool"]
    assert "skill True" in tools[1]["content"][0]["text"]
    switch = tools[2]["content"]
    statement = next(part["text"] for part in switch if part["type"] == "text" and part["text"].startswith(agent.PHASE_START_MINIMAL))
    block = json.loads(statement[len(agent.PHASE_START_MINIMAL):])
    assert tuple(block) == agent.MINIMAL_PHASE_BLOCK and block["actions"] == ["observe", "arm_target", "camera", "finish"]
    assert block["task"] == "A basket is now in the scene." and "irreversibly ends the task phase" in tools[3]["content"][0]["text"]
    assert [tool["name"] for tool in inferences[-1]["tools"]] == ["bash", "view_image", "observe", "arm_target", "camera", "finish"]
    loop.summary = "Earlier work."
    assert agent.PHASE_START_MINIMAL in loop.messages()[2]["content"]  # the statement survives compaction
    stopped = agent.Agent(Minimal([], lambda: 1000., socket_path), workspace=tmp_path, now=lambda: 1000.)
    stopped.run()  # budget stop with an unsubmitted project: nothing to submit in this mode
    assert [r["op"] for r in stopped.client.requests if r["op"] not in ("inference", "progress")] == ["finish"]
    for options in ({"aids": ["coverage"]}, {"bash_mode": "pausable"}):  # the minimal texts name exactly MINIMAL_TOOLS
        with pytest.raises(AssertionError):
            agent.Agent(Minimal([], lambda: 1000., socket_path), workspace=tmp_path, now=lambda: 1000., **options)


def test_minimal_prompt_default_is_pinned_and_scene_goal_replace_only_the_first_sentence(tmp_path):
    """Without scene and goal the minimal rendering (wave 37) is byte-identical to before they existed (hashes taken then);
    with them only the first sentence changes; anything else in task["harness"] is refused."""
    import hashlib
    loop = agent.Agent(Minimal([], lambda: 1000., "/tmp/x.sock"), workspace=tmp_path, now=lambda: 1000.)
    rendered = json.dumps([loop.system, loop.compact_text, loop.guard, loop.tools, loop.task_message], sort_keys=True).replace(str(tmp_path), "WS")
    assert hashlib.sha256(loop.system.encode()).hexdigest() == "310fd596feddd66d25c8e311727a7470aec8ef92434d36d0a82450eaeb901c99"
    assert hashlib.sha256(rendered.encode()).hexdigest() == "4c6752d4b872bcebc92060a4c00e31cfa9f0b1ef794f42c6366ddcbacb1d605e"
    scene = {"scene": "toy building bricks and a baseplate", "goal": "assembling new structures from the bricks"}
    controller = Minimal([], lambda: 1000., "/tmp/x.sock")
    controller.task["harness"] = {"prompt": "minimal", **scene}
    bricks = agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)
    assert bricks.system == loop.system.replace("balls on it", scene["scene"]).replace("throwing the balls to targets", scene["goal"]) != loop.system
    assert bricks.system.startswith("You control a simulated Franka Panda robot arm at a table with toy building bricks and a baseplate. Later in "
                                    "this session you will be tasked with assembling new structures from the bricks.\n\nActions\n")
    assert (bricks.tools, bricks.compact_text, bricks.guard) == (loop.tools, loop.compact_text, loop.guard)
    for harness in ({"prompt": "minimal", "scene": "x"}, {"prompt": "minimal", **scene, "extra": "y"}):
        controller.task["harness"] = harness
        with pytest.raises(AssertionError):
            agent.Agent(controller, workspace=tmp_path, now=lambda: 1000.)


def text_part(value):
    return {"type": "text", "text": value}


def test_harness_clm_context_mode_edits_rolls_back_and_nudges(tmp_path):
    """context = clm: the model edits a mirror of its context through bash; the default summary mode is unchanged."""
    assert agent.Agent(Controller([], now=lambda: 1000.), workspace=tmp_path / "plain", now=lambda: 1000.).system == agent.SYSTEM
    loop = agent.Agent(Controller([], now=lambda: 1000.), workspace=tmp_path, context="clm", compact_tokens=40000, now=lambda: 1000.)
    loop.ctx_file = tmp_path / "ctx.txt"
    assert loop.system == agent.SYSTEM + agent.CLM_TEXT % {"budget": 40000, "file": agent.CLM_FILE}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}
    loop.turns = [[{"role": "assistant", "content": "Probe the stick.", "tool_calls": [{"id": "c1", "name": "bash", "arguments": '{"command":"ls"}'}]},
                   {"role": "tool", "tool_call_id": "c1", "content": [text_part("x" * 3000), image]}],
                  [{"role": "assistant", "content": "A dead end.", "tool_calls": []}, {"role": "user", "content": "No tool was called."}]]
    script = tmp_path / "edit.py"  # the model's edit: summarize turn 2 (the long tool output) and empty turn 3 (dropped)
    script.write_text("import re\np = %r\ns = open(p).read()\n"
                      "s = re.sub(r'(\\[\\[CTX_TURN 2 [^\\]]*\\]\\]).*?(?=\\n\\[\\[CTX_TURN|\\Z)', r'\\1\\nsummary: 3000 x', s, flags=re.S)\n"
                      "s = re.sub(r'(\\[\\[CTX_TURN 3 [^\\]]*\\]\\]).*?(?=\\n\\[\\[CTX_TURN|\\Z)', r'\\1\\n', s, flags=re.S)\n"
                      "open(p, 'w').write(s)\n" % str(loop.ctx_file))
    parts, _ = loop.execute({"id": "e", "name": "bash", "arguments": json.dumps({"command": "python3 %s" % script})})
    assert "[context file changed: your context now holds 3 turns (4 before)" in parts[0]["text"], parts[0]["text"]
    messages = loop.messages()
    assert [m["role"] for m in messages[2:]] == ["assistant", "user", "user"] and "tool_calls" not in messages[2]
    assert messages[2]["content"] == 'Probe the stick.\n[tool call bash] {"command":"ls"}'
    assert messages[3]["content"] == [text_part("[tool result]\nsummary: 3000 x"), image]  # the image stays with its turn
    InferenceBroker(CONFIG).payload({"op": "inference", "messages": messages, "tools": TOOLS})  # still a valid transcript
    parts, _ = loop.execute({"id": "f", "name": "bash", "arguments": json.dumps({"command": "true"})})
    assert parts[0]["text"] == "exit code 0\n"  # unchanged file: no rebuild
    turn = loop.turns[-1]
    loop.compact_tokens = 3 * loop.ctx_estimate()
    loop.manage_context(loop.messages(), None, turn)
    assert "No action needed" in turn[-1]["content"][-1]["text"] and loop.ctx_nudged == {.25}
    loop.turns.append([{"role": "assistant", "content": "", "tool_calls": [{"id": "c8", "name": "bash", "arguments": '{"command":"cat log"}'}]},
                       {"role": "tool", "tool_call_id": "c8", "content": [text_part("z" * 32000)]}])  # a large recent output
    turn = loop.turns[-1]
    loop.compact_tokens = loop.ctx_estimate() + 3000  # over half full, headroom under twice that output, above the reserve
    loop.manage_context(loop.messages(), None, turn)
    assert "Compact your context file in this turn" in turn[-1]["content"][-1]["text"] and not loop.ctx_rolled
    loop.turns.append([{"role": "assistant", "content": "", "tool_calls": [{"id": "c9", "name": "observe", "arguments": '{"world":"reference"}'}]},
                       {"role": "tool", "tool_call_id": "c9", "content": [text_part("y" * 40000)]}])
    loop.manage_context(loop.messages(), None, loop.turns[-1])
    assert loop.rollbacks == 1 and "observe" in loop.ctx_rolled[0] and loop.ctx_estimate() <= loop.compact_tokens - 2 * agent.CLM_RESERVE
    assert loop.messages()[2]["content"].startswith("Context rollbacks (harness notice)")
    with pytest.raises(AssertionError):
        agent.Agent(Controller([], now=lambda: 1000.), workspace=tmp_path, context="clm", bash_mode="pausable", now=lambda: 1000.)


def test_harness_jepa_code_cycle_refuses_until_encoder_and_rescores(tmp_path, monkeypatch):
    """--jepa code: every reference action is wrapped by encode-before, act, encode-after and a dynamics.py prediction."""
    monkeypatch.setattr(agent, "JEPA_PYTHON", sys.executable)
    class Clock(Controller):  # each reference action advances the reference clock by 0.04 s
        def request(self, op, **kwargs):
            reply = super().request(op, **kwargs)
            if "observation" in reply and kwargs.get("world") == "reference":
                self.t = getattr(self, "t", 0.) + .04
                reply["observation"]["time"] = self.t
            return reply
    controller = Clock([], now=lambda: 1000.)
    controller.task["actions"].insert(4, "sequence")
    controller.task["action_schema"]["sequence"] = {"steps_file": "path"}
    loop = agent.Agent(controller, workspace=tmp_path, jepa="code", now=lambda: 1000.)
    assert loop.system == agent.SYSTEM + agent.JEPA_TEXT["code"] and "jepa_eval" in loop.schemas
    call = lambda name, **args: loop.execute({"id": "c", "name": name, "arguments": json.dumps(args)})[0]
    assert call("observe", world="reference", ticks=2)[0]["text"].startswith("ERROR: world-model cycle: the action was not executed")
    assert [r["op"] for r in controller.requests if r["op"] != "progress"] == []  # refused before reaching the controller
    jepa = tmp_path / "jepa"
    (jepa / "encoder.py").write_text("import json, sys\nobs = json.load(open(sys.argv[1]))\n"
                                     "json.dump([{'t': [o['time'], 's'], 'images': [len(o['images']), 'count']} for o in obs], open(sys.argv[2], 'w'))\n")
    text = call("observe", world="reference", ticks=2)[-1]["text"]
    assert "World-model cycle 1 (episode 1): before: images 1 count, t 0 s" in text and "No prediction: /workspace/jepa/dynamics.py does not exist" in text
    (jepa / "dynamics.py").write_text("import json, sys\nitems = json.load(open(sys.argv[1]))\n"
                                      "json.dump([{'t': [i['state']['t'][0] + 0.03, 's']} for i in items], open(sys.argv[2], 'w'))\n")
    (tmp_path / "steps.json").write_text(json.dumps([{"op": "observe", "ticks": 1}, {"op": "observe", "ticks": 1}]))
    text = call("sequence", world="reference", steps_file=str(tmp_path / "steps.json"))[-1]["text"]
    assert "predicted - encoded: t -0.05 s" in text  # predicted 0.04 + 0.03 against 0.12 after two steps
    call("observe", world="reconstruction")  # not a reference action: no cycle
    call("reset", world="reference")  # a reset is an episode boundary, not a transition
    transitions = [json.loads(line) for line in (jepa / "transitions.jsonl").read_text().splitlines()]
    assert [t["action"]["op"] for t in transitions] == ["observe", "sequence"] and len(transitions[1]["action"]["steps"]) == 2
    assert transitions[0]["predicted"] is None and transitions[1]["predicted"] == {"t": [pytest.approx(.07), "s"]}
    report = loop.jepa_eval()
    assert report.startswith("jepa_eval: 2 transitions, 3 observations re-encoded; 2 transitions predicted.") and "t: rms error" in report
    assert "Encoder check against your own model: skipped" in report
    (jepa / "encoder.py").write_text("print('broken')\n")  # writes no OUT.json: the next reference action is refused again
    assert call("observe", world="reference")[0]["text"].startswith("ERROR: world-model cycle")


def test_harness_jepa_mjcf_world_model_replays_episode_and_checks_encoder(tmp_path, monkeypatch):
    """--jepa mjcf: the agent's MuJoCo project is the world model, read through its state.py get_state; jepa_eval also checks the
    encoder on observations rendered from that model."""
    monkeypatch.setattr(agent, "JEPA_PYTHON", sys.executable)
    controller = Controller([], now=lambda: 1000.)
    controller.task["public_tool_config"] = {"width": 160, "height": 120, "depth": True, "default_ticks": 20, "timestep": .002,
                                             "grasp_solref": [.01, 1], "grasp_solimp": [.9, .95, .001, .5, 2]}
    loop = agent.Agent(controller, workspace=tmp_path, jepa="mjcf", now=lambda: 1000.)
    assert loop.system == agent.SYSTEM + agent.JEPA_TEXT["mjcf"] and (tmp_path / "jepa/mjcf_world.py").read_text() == agent.JEPA_MJCF_HELPER
    scene = Path(__file__).resolve().parents[1] / "environments/blocks/scene.xml"
    from sim2sim.simulation import Simulation
    probe = Simulation(scene, dict(controller.task["public_tool_config"], camera="fixed"))
    pixel = next([u, v] for v in range(0, 120, 4) for u in range(0, 160, 4) if probe._raycast([u, v]) is not None)  # a movable block
    probe.close()
    jepa = tmp_path / "jepa"
    (jepa / "encoder.py").write_text("import json, sys\nobs = json.load(open(sys.argv[1]))\njson.dump([{'z': [0.5, 'm']} for o in obs], open(sys.argv[2], 'w'))\n")
    (jepa / "state.py").write_text("def get_state(model, data):\n    return {'z': [float(data.qpos[2]), 'm']}\n")
    (tmp_path / "project").mkdir()
    (tmp_path / "project/scene.xml").write_text(scene.read_text())
    call = lambda name, **args: loop.execute({"id": "c", "name": name, "arguments": json.dumps(args)})[0]
    assert "No prediction: no reconstruction has been loaded yet" in call("grasp", world="reference", pixel=pixel)[-1]["text"]
    call("load_reconstruction")
    text = call("move", world="reference", displacement=[0, 0, .05], ticks=50)[-1]["text"]
    assert "predicted: z" in text and "predicted - encoded: z" in text, text
    report = loop.jepa_eval()
    assert "2 transitions predicted." in report and "z: rms error" in report, report
    assert "Encoder check against your own model (2 rendered observations at known states" in report and "z: rms" in report, report
