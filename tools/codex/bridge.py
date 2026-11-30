"""Public simulator tools and native Codex executor inside the verified agent container."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading

from link import relay
sys.path.insert(0, "/opt/agent")
from sandbox_agent import (Agent, ControllerChannel, MINIMAL_PHASE_BLOCK, check_boundary, controller_tools,
                           minimal, minimal_message, text, tool_schemas)
from sim2sim.client import Client

LINK = Path("/opt/public/codex-link")
PORT = 39123  # private loopback in this container's network namespace


def connect(name):
    sock = socket.socket(socket.AF_UNIX)
    sock.connect(str(LINK / name))
    return sock


def executor_links():
    while True:
        peer = connect("exec")
        if not peer.recv(1):  # host requests one connection after authenticating its WebSocket client
            peer.close()
            return
        remote = socket.create_connection(("127.0.0.1", PORT))
        threading.Thread(target=relay, args=(peer, remote), daemon=True).start()


class SimulatorTools(Agent):
    """Reuse the image's tool executor, observation encoder and project packager without its model loop."""
    def __init__(self, client):
        self.client, self.task, self.workspace = client, client.task, Path("/workspace")
        self.aids, self.job = set(), None
        self.images, self.saved, self.keep_image_files = 0, [], 400
        self.observations = self.workspace / "observations"
        self.observations.mkdir()
        self.submissions, self.channel_requests = 0, 0
        self.refresh_tools()

    def refresh_tools(self):
        self.tools = tool_schemas(self.task, {})
        self.schemas = {tool["name"]: tool["parameters"] for tool in self.tools}

    def finish(self):
        return [text(json.dumps(self.client.finish()))], True

    def take_phase(self):
        phase, self.client.phase = self.client.phase, None
        if phase is None:
            return []
        self.task = {**self.task, "actions": phase["actions"], "worlds": phase["worlds"]}
        self.refresh_tools()
        public = {k: v for k, v in phase.items() if k != "observation"}
        if minimal(self.task):
            public = {k: controller_tools(phase[k]) if k == "actions" else phase[k] for k in MINIMAL_PHASE_BLOCK}
        return self.render({"phase": public, "observation": phase["observation"]}, "reference")


def main():
    check_boundary()
    agent = SimulatorTools(Client())
    task = agent.task
    opening = minimal_message(task) if minimal(task) else json.dumps({k: v for k, v in task.items() if k != "observation"})
    initial = [text(opening)] + agent.render({"observation": task["observation"]}, "reference")
    cwd = tempfile.mkdtemp(prefix=".executor-", dir="/workspace")
    public = Path(__file__).parent
    with subprocess.Popen([public / "codex-exec-server", "--listen", f"ws://127.0.0.1:{PORT}"], cwd=cwd,
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as executor:
        if executor.stdout.readline().strip() != f"ws://127.0.0.1:{PORT}".encode():
            raise RuntimeError("Codex execution server did not open its private loopback listener")
        threading.Thread(target=executor_links, daemon=True).start()
        with connect("tools") as sock, sock.makefile("rwb") as wire:
            def send(value):
                wire.write(json.dumps(value, separators=(",", ":")).encode() + b"\n")
                wire.flush()
            send({"cwd": cwd, "tools": agent.tools, "input": initial})
            channel = ControllerChannel(agent) if "code_channel" in task else None
            active = False
            try:
                for line in wire:
                    request = json.loads(line)
                    if "shell_active" in request:
                        active = request["shell_active"]
                        if channel:
                            channel.serve(False)
                        phase = agent.take_phase()
                        if channel:
                            channel.allowed.intersection_update(agent.task["actions"])
                            channel.serve(active)
                        send({"phase": phase})
                        continue
                    if channel:
                        channel.serve(False)  # wait for any in-flight public RPC
                    phase = agent.take_phase()
                    parts, done = agent.execute(request)
                    success = not (len(parts) == 1 and parts[0].get("text", "").startswith("ERROR: "))
                    send({"parts": phase + parts + agent.take_phase(), "done": done, "success": success})
                    if channel:
                        channel.allowed.intersection_update(agent.task["actions"])
                        channel.serve(active)
                    if done:
                        break
            finally:
                if channel:
                    channel.close()
                executor.terminate()


if __name__ == "__main__":
    main()
