"""Native harness checks. The OCI test uses the real CLI and a local scripted Responses service."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from unittest.mock import patch

import pytest

from sim2sim import codex_harness as codex
from sim2sim.experiments import load_experiment, prepare_experiment, start_experiment
from sim2sim.runtime import RuntimeFailure

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "experiments/configs/codex-native-astra-medium.toml"


def test_codex_is_an_explicit_non_api_experiment():
    spec, config, _ = load_experiment(PRESET)
    assert (spec.execution_mode, spec.model) == ("codex_oci", "gpt-6-astra")
    with pytest.raises(ValueError, match="inference"):
        codex.validate({**config, "inference": {}})
    with pytest.raises(RuntimeFailure, match="content"):
        codex.contents([{"type": "image_url", "image_url": {"url": "file:///outside"}}], "image")
    session = object.__new__(codex.Session)
    session.rpc = lambda *args: {"account": {"type": "apiKey"}}
    with pytest.raises(RuntimeFailure, match="ChatGPT"):
        session.account()
    with pytest.raises(RuntimeFailure, match="rerouted"):
        session.event({"method": "model/rerouted", "params": {}})


@pytest.mark.skipif(os.environ.get("SIM2SIM_CODEX_TEST") != "1", reason="requires the pinned CLI and the Slurm OCI fixture")
@pytest.mark.parametrize("end", ["finish", "deadline"])
def test_native_cli_controls_one_isolated_workspace(tmp_path, monkeypatch, end):
    preset = tmp_path / "native.toml"
    preset.write_text(PRESET.read_text().replace('["appearance", "dynamics", "reconstruction"]', '["appearance"]')
                      .replace("record_video = true", "record_video = false")
                      .replace("wall_seconds = 1800", "wall_seconds = " + ("35" if end == "deadline" else "180"))
                      + "\n[tools]\nchannel = true\n")
    output = Path(prepare_experiment(preset, tmp_path, "native")["run_dir"])
    profile = tmp_path / "login"
    profile.mkdir(mode=0o700)
    monkeypatch.setenv("SIM2SIM_CODEX_HOME", str(profile))
    # The fixture delivers native tool calls on one turn. Only this test replaces the account and model endpoint.
    program = """from pathlib import Path
from sim2sim.client import Channel
import os
assert os.getuid() == 65532 and Path.cwd() == Path('/workspace')
assert not Path('/n/home00').exists() and 'CODEX_HOME' not in os.environ
assert len(Path('/proc/net/route').read_text().splitlines()) == 1
assert not {'OPENAI_API_KEY','CODEX_API_KEY','CODEX_ACCESS_TOKEN','INFERENCE_API_KEY'} & os.environ.keys()
assert Path('project/scene.xml').is_file()
channel = Channel()
assert 'observation' in channel.request('observe', ticks=2, world='reference')
channel.close()
print('verified isolated Codex workspace')"""
    patch_text = ('*** Begin Patch\n*** Add File: project/scene.xml\n'
                  '+<mujoco><worldbody><camera name="fixed" pos="0 -1 .6" xyaxes="1 0 0 0 .5 1"/><body name="object"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>\n'
                  '*** End Patch')
    calls = [("apply_patch", patch_text, None), ("exec_command", {"cmd": "python - <<'PYTHON'\n" + program + "\nPYTHON"}, None),
             ("observe", {"world": "reference", "ticks": 1}, "sim2sim"),
             ("submit", {"project_dir": "/workspace/project"}, "sim2sim")]
    requests, sessions = [], []
    stopped = threading.Event()

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path.endswith("/responses")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            n = len(requests)
            if end == "deadline":
                stopped.wait(90)
                return
            if n <= len(calls):
                name, args, namespace = calls[n-1]
                tool = "sim2sim__" + name if namespace else name
                source = ("const result = await tools." + tool + "(" + json.dumps(args) + ");"
                          "for (const part of (result.content || [])) {"
                          "if (part.type === 'image') image(part); else if (part.type === 'text') text(part.text); }"
                          "if (!result.content) text(result);")
                item = {"id": f"fc_{n}", "call_id": f"call_{n}", "name": "exec", "namespace": "functions",
                        "type": "custom_tool_call", "input": source}
            else:
                item = {"type": "message", "id": "msg_end", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "Finished the fixture."}]}
            events = [{"type": "response.created", "response": {"id": f"r{n}"}},
                      {"type": "response.output_item.done", "item": item},
                      {"type": "response.completed", "response": {"id": f"r{n}", "status": "completed",
                       "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}}}]
            data = "".join("event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    original = codex.Session.command
    def command(session):
        sessions.append(session)
        return [*original(session), "-c", 'model_provider="fixture"', "-c",
                'model_providers.fixture={name="Fixture",wire_api="responses",base_url="http://127.0.0.1:%d/v1"}' % server.server_port]
    try:
        with patch.object(codex.Session, "command", command), patch.object(codex.Session, "account", lambda self: None):
            status = start_experiment("native", tmp_path, refresh_dashboard=False)
            assert status["status"] == "completed", status
            result = status["result"]
    finally:
        stopped.set()
        server.shutdown()
        server.server_close()
        for name in ("agent.stderr.log", "codex-session.jsonl"):
            path = output / name
            if path.exists():
                print(name, path.read_text()[-4000:])
    assert len(sessions) == 1 and sessions[0].cli.poll() is not None
    model_input = requests[0]["input"]
    offered = next(i["tools"] for i in model_input if i.get("type") == "additional_tools")
    assert "collaboration" not in {t.get("name") for t in offered}
    assert "sim2sim__observe" in json.dumps(offered) and "exec_command" in json.dumps(offered)
    if end == "deadline":
        assert requests and result["reason"] == "wall_deadline"
        assert sessions[0].turn_id and not sessions[0].worker.is_alive()
        return
    assert result["reason"] == "agent_finish" and result["submissions"] == 1 and result["total_ticks"] == 3
    assert len(requests) == 5
    assert all(q["model"] == codex.MODEL and q["reasoning"]["effort"] == codex.EFFORT for q in requests)
    shell_output = next(i["output"] for i in requests[2]["input"] if i.get("call_id") == "call_2" and i["type"] in ("function_call_output", "custom_tool_call_output"))
    assert "verified isolated Codex workspace" in str(shell_output)
    observe_output = next(i["output"] for i in requests[3]["input"] if i.get("call_id") == "call_3" and i["type"] in ("function_call_output", "custom_tool_call_output"))
    assert "data:image/png;base64," in json.dumps(requests[0]["input"]) and "data:image/png;base64," in str(observe_output)
    events = [json.loads(line) for line in (output / "codex-session.jsonl").read_text().splitlines()]
    assert [e["kind"] for e in events].count("session") == 1
    assert any(e["kind"] == "completed" for e in events)
