"""Trusted native Codex session. Only its remote execution server runs in the agent container."""
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time

from .codex_link import relay
from .runtime import RuntimeFailure, SandboxFailure, TOOLS_DIR, Transport

MODEL = "gpt-6-astra"
EFFORT = "medium"
VERSION = "0.172.0"
PUBLIC = "/opt/public/codex"
COMMAND = ["python", PUBLIC + "/bridge.py"]
DISABLE = ("apps", "plugins", "hooks", "browser_use", "computer_use",
           "image_generation", "memories", "skill_search", "goals")


def validate(config):
    if config.get("codex") != {"model": MODEL, "reasoning_effort": EFFORT}:
        raise ValueError(f"codex_oci requires [codex] model = {MODEL!r} and reasoning_effort = {EFFORT!r}")
    if "inference" in config or "command" in config["sandbox"] or config["sandbox"].get("process_limit_backend") != "slurm_step":
        raise ValueError("codex_oci requires slurm_step, the native agent command, and no [inference] settings")
    if not config["budget"].get("wall_seconds"):
        raise ValueError("codex_oci requires a hard wall deadline")


def contents(parts, image_type):
    result = []
    for part in parts:
        if set(part) == {"type", "text"} and part["type"] == "text" and isinstance(part["text"], str):
            result.append({"type": "inputText" if image_type == "inputImage" else "text", "text": part["text"]})
        elif part["type"] == "image_url" and re.fullmatch(r"data:image/(png|jpeg);base64,[A-Za-z0-9+/]+=*", part["image_url"]["url"]):
            result.append({"type": image_type, "imageUrl" if image_type == "inputImage" else "url": part["image_url"]["url"]})
        else:
            raise RuntimeFailure("Invalid Codex simulator tool content")
    return result


class Session:
    def __init__(self, output, supervisor, max_bytes, log_bytes):
        self.clock, self.max_bytes, self.log_bytes = supervisor, max_bytes, log_bytes
        binary = shutil.which("codex")
        if not binary:
            raise SandboxFailure("Codex CLI is missing from the compute node PATH")
        self.binary = Path(binary).resolve()
        self.executor = self.binary.with_name("codex-exec-server")
        if not self.executor.is_file():
            raise SandboxFailure("The pinned Codex CLI distribution and its exec-server are required")
        profile = os.environ.get("SIM2SIM_CODEX_HOME")
        if not profile or not Path(profile).is_absolute():
            raise SandboxFailure("Set SIM2SIM_CODEX_HOME to the dedicated host Codex login directory")
        self.profile = Path(profile).resolve()
        if not self.profile.is_dir() or self.profile.stat().st_uid != os.getuid() or self.profile.stat().st_mode & 0o077:
            raise SandboxFailure("The Codex login directory must be owned by the researcher and private")
        if self.profile.is_relative_to(output.resolve()):
            raise SandboxFailure("The private Codex login must be outside the run")
        if any((self.profile / name).exists() for name in ("config.toml", "environments.toml", "AGENTS.md", "AGENTS.override.md", "hooks.json")):
            raise SandboxFailure("Use a dedicated Codex login directory without personal configuration or instructions")
        self.temp = tempfile.TemporaryDirectory(prefix="sim2sim-codex-", dir="/tmp")
        self.root = Path(self.temp.name)
        self.link = self.root / "link"
        self.link.mkdir(mode=0o755)
        self.listeners, self.cli, self.agent, self.worker = [], None, None, None
        self.closed, self.failure, self.control = threading.Event(), None, None
        self.lock, self.cleanup_lock = threading.Lock(), threading.Lock()
        self.secret = secrets.token_urlsafe(32)
        self.seq, self.thread_id, self.turn_id, self.shells = 0, None, None, set()
        self.pending_finish, self.auth_mode, self.usage = False, None, None
        self.record = output / "codex-session.jsonl"
        try:
            for name in ("exec", "tools"):
                sock = socket.socket(socket.AF_UNIX)
                self.listeners.append(sock)
                sock.bind(str(self.link / name))
                (self.link / name).chmod(0o666)  # private host parent; only this read-only mount enters the container
                sock.listen(4)
            server = socket.socket()
            self.listeners.append(server)
            server.bind(("127.0.0.1", 0))
            server.listen(4)
            self.url = "ws://127.0.0.1:%d/%s" % (server.getsockname()[1], self.secret)
            self.version = subprocess.check_output([self.binary, "--version"], env=self.env(), cwd=self.root,
                                                   stderr=subprocess.DEVNULL, timeout=min(15, self.clock.remaining())).decode().strip()
            if self.version != "codex-cli " + VERSION:
                raise SandboxFailure("Expected codex-cli " + VERSION)
        except BaseException:
            self.close()
            raise

    def env(self):
        return {"HOME": str(self.root), "CODEX_HOME": str(self.profile), "PATH": "/usr/bin:/bin",
                "CODEX_EXEC_SERVER_URL": self.url, "TOKIO_WORKER_THREADS": "2"}

    def files(self):
        return {"bridge.py": (TOOLS_DIR / "codex/bridge.py").read_bytes(),
                "link.py": Path(__file__).with_name("codex_link.py").read_bytes(),
                "codex-exec-server": self.executor.read_bytes()}

    def log(self, kind, **fields):
        raw = json.dumps({"kind": kind, "wall_elapsed": time.monotonic() - self.clock.started, **fields},
                         separators=(",", ":"), allow_nan=False).encode() + b"\n"
        with self.record.open("ab") as handle:
            if handle.tell() + len(raw) > self.log_bytes:
                raise RuntimeFailure("Codex session event budget exceeded")
            handle.write(raw)

    def accept_executor(self):
        # Authenticate the localhost client *before* consuming a connection from the isolated executor.
        unix, _, tcp = self.listeners
        while not self.closed.is_set():
            try:
                peer, _ = tcp.accept()
                with peer:
                    end = time.monotonic() + 3
                    line = bytearray()
                    while len(line) < 128 and not line.endswith(b"\n") and time.monotonic() < end:
                        peer.settimeout(max(.001, end - time.monotonic()))
                        char = peer.recv(1)
                        if not char:
                            break
                        line += char
                    if not secrets.compare_digest(bytes(line), f"GET /{self.secret} HTTP/1.1\r\n".encode()):
                        continue
                    peer.settimeout(None)
                    inside, _ = unix.accept()
                    inside.sendall(b"+GET / HTTP/1.1\r\n")
                    threading.Thread(target=relay, args=(peer.dup(), inside), daemon=True).start()
            except OSError:
                if self.closed.is_set():
                    return

    def start(self, proc, task):
        self.agent = proc
        threading.Thread(target=self.accept_executor, daemon=True).start()
        def run():
            try:
                with self.listeners[1].accept()[0] as sock, sock.makefile("rwb") as self.bridge:
                    with self.lock:
                        if self.closed.is_set():
                            return
                        self.control = sock
                    self.serve(task)
            except Exception as exc:
                if not self.closed.is_set():
                    self.failure = str(exc) if isinstance(exc, RuntimeFailure) else f"Codex session failed ({type(exc).__name__})"
                    try:
                        self.log("failure", error=self.failure)
                    finally:
                        proc.kill()  # wake the controller's bounded protocol read
        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def bridge_read(self):
        line = self.bridge.readline(self.max_bytes + 1)
        if len(line) > self.max_bytes or not line.endswith(b"\n"):
            raise RuntimeFailure("Invalid or incomplete Codex bridge message")
        return json.loads(line)

    def bridge_call(self, request):
        self.bridge.write(json.dumps(request, separators=(",", ":")).encode() + b"\n")
        self.bridge.flush()
        return self.bridge_read()

    def command(self):
        return [self.binary, "app-server", "--stdio", "--strict-config", "-c", 'forced_login_method="chatgpt"',
                "-c", 'web_search="disabled"', "-c", f'model_reasoning_effort="{EFFORT}"',
                "-c", "agents.enabled=false", "-c", 'shell_environment_policy.inherit="none"', "-c",
                'shell_environment_policy.set={HOME="/workspace",PATH="/usr/local/bin:/usr/bin:/bin",MUJOCO_GL="osmesa",'
                'OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",LP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1"}',
                "--enable", "skip_host_skill_discovery", *(arg for name in DISABLE for arg in ("--disable", name))]

    def rpc(self, method, params, *, allow_error=False):
        self.seq += 1
        ident = self.seq
        self.wire.send({"id": ident, "method": method, "params": params}, self.clock.deadline)
        while True:
            msg = self.wire.receive(self.clock.deadline)
            if msg.get("id") == ident and "method" not in msg:
                if "error" in msg:
                    if allow_error:
                        return msg["error"]
                    raise RuntimeFailure("Codex rejected %s (code %s)" % (method, msg["error"].get("code")))
                return msg["result"]
            self.event(msg)

    def account(self):
        account = self.rpc("account/read", {"refreshToken": False}).get("account") or {}
        if account.get("type") not in ("chatgpt", "personalAccessToken"):
            raise SandboxFailure("Codex requires an authenticated ChatGPT workspace account")
        self.auth_mode = account["type"]

    def serve(self, task):
        hello = self.bridge_read()
        if not re.fullmatch(r"/workspace/\.executor-[\w-]+", hello["cwd"]):
            raise SandboxFailure("Invalid sandbox executor working directory")
        self.has_channel = "code_channel" in task
        self.tools = {t["name"] for t in hello["tools"]}
        if self.tools != set(task["actions"]) - {"progress", "inference"}:
            raise SandboxFailure("Codex bridge tools differ from the public task")
        dynamic = [{"type": "function", "name": t["name"], "description": t["description"], "inputSchema": t["parameters"]} for t in hello["tools"]]
        with self.lock:
            if self.closed.is_set():
                return
            self.cli = subprocess.Popen(self.command(), cwd=self.root, env=self.env(), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
        self.wire = Transport(self.cli, self.max_bytes)
        self.rpc("initialize", {"clientInfo": {"name": "sim2sim", "version": "1"}, "capabilities": {"experimentalApi": True}})
        self.wire.send({"method": "initialized"}, self.clock.deadline)
        remote = self.rpc("environment/info", {"environmentId": "remote"})
        local = self.rpc("environment/info", {"environmentId": "local"}, allow_error=True)
        if remote.get("cwd") != "file://" + hello["cwd"] or local.get("code") != -32600 or "unknown environment id" not in local.get("message", ""):
            raise SandboxFailure("Codex must have only the verified OCI execution environment")
        self.account()
        cursor = None
        while True:
            page = self.rpc("model/list", {"includeHidden": True, "cursor": cursor})
            if any(m["model"] == MODEL and "image" in m.get("inputModalities", []) and
                   any(x["reasoningEffort"] == EFFORT for x in m["supportedReasoningEfforts"]) for m in page["data"]):
                break
            cursor = page.get("nextCursor")
            if not cursor:
                raise SandboxFailure("The Codex account does not advertise the requested Astra model and effort")
        environment = [{"environmentId": "remote", "cwd": "/workspace"}]
        thread = self.rpc("thread/start", {"model": MODEL, "allowProviderModelFallback": False, "ephemeral": True,
                          "approvalPolicy": "never", "cwd": "/workspace", "environments": environment,
                          "selectedCapabilityRoots": [], "dynamicTools": [{"type": "namespace", "name": "sim2sim", "description": "Public simulator actions for this task.", "tools": dynamic}]})
        if (thread["model"], thread["reasoningEffort"]) != (MODEL, EFFORT):
            raise SandboxFailure("Codex selected a different model or reasoning effort")
        self.thread_id = thread["thread"]["id"]
        if self.rpc("mcpServerStatus/list", {"threadId": self.thread_id, "limit": 1})["data"]:
            raise SandboxFailure("Native Codex workspace has an external MCP server configured")
        if self.auth_mode and thread["modelProvider"] != "openai":
            raise SandboxFailure("Codex selected a different model provider")
        self.log("session", cli=self.version, model=MODEL, effort=EFFORT, auth=self.auth_mode, thread=self.thread_id,
                 executor_cwd=remote["cwd"])
        turn = self.rpc("turn/start", {"threadId": self.thread_id, "effort": EFFORT, "environments": environment,
                        "sandboxPolicy": {"type": "externalSandbox", "networkAccess": "restricted"},
                        "input": contents(hello["input"], "image")})
        self.turn_id = turn["turn"]["id"]
        while not self.pending_finish:
            self.event(self.wire.receive(self.clock.deadline))

    def event(self, msg):
        op, p = msg.get("method"), msg.get("params", {})
        if op == "thread/started" and self.thread_id and p["thread"]["id"] != self.thread_id:
            raise SandboxFailure("Codex started an additional thread")
        if op == "model/rerouted":
            raise SandboxFailure("Codex rerouted the requested model")
        if op == "account/updated" and self.auth_mode and p.get("authMode") not in ("chatgpt", "personalAccessToken"):
            raise SandboxFailure("Codex account authentication changed")
        if op == "error" and not p.get("willRetry"):
            raise RuntimeFailure("Codex reported a terminal provider error")
        if op == "thread/tokenUsage/updated" and p.get("threadId") == self.thread_id:
            self.usage = p["tokenUsage"]
            self.log("usage", usage=self.usage)
        if "id" in msg:
            if op != "item/tool/call" or p.get("namespace") != "sim2sim" or p.get("threadId") != self.thread_id or p.get("tool") not in self.tools:
                raise SandboxFailure("Unexpected Codex server request")
            self.log("simulator_call", call_id=p["callId"], tool=p["tool"], arguments=p["arguments"])
            result = self.bridge_call({"name": p["tool"], "arguments": json.dumps(p["arguments"])})
            self.wire.send({"id": msg["id"], "result": {"success": result["success"], "contentItems": contents(result["parts"], "inputImage")}}, self.clock.deadline)
            self.pending_finish = result["done"]
        if op in ("item/started", "item/completed") and p.get("threadId") == self.thread_id:
            item = p["item"]
            if self.has_channel and item["type"] == "commandExecution":
                (self.shells.add if op == "item/started" else self.shells.discard)(item["id"])
                phase = self.bridge_call({"shell_active": bool(self.shells)}).get("phase")
                if phase:
                    self.rpc("turn/steer", {"threadId": self.thread_id, "expectedTurnId": p["turnId"],
                                            "input": contents(phase, "image")})
            if op == "item/completed" and item["type"] in ("commandExecution", "fileChange", "agentMessage", "dynamicToolCall"):
                # Simulator images already live in the controller's wire audit.
                self.log("item", item={k: v for k, v in item.items() if k != "contentItems"})
        if op == "turn/completed" and p.get("threadId") == self.thread_id:
            if p["turn"]["status"] != "completed":
                raise RuntimeFailure("Codex turn ended with status " + p["turn"]["status"])
            self.log("completed", turn=p["turn"]["id"])
            self.bridge_call({"name": "finish", "arguments": "{}"})
            self.pending_finish = True

    def close(self):
        with self.cleanup_lock:
            self._close()

    def _close(self):
        with self.lock:
            if self.closed.is_set():
                return
            self.closed.set()
            for sock in self.listeners:
                with suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                sock.close()
            if self.control is not None:
                with suppress(OSError):
                    self.control.shutdown(socket.SHUT_RDWR)
            if self.cli:
                with suppress(ProcessLookupError):
                    os.killpg(self.cli.pid, signal.SIGKILL)
                self.cli.wait(timeout=5)
        if self.worker and self.worker is not threading.current_thread():
            self.worker.join(timeout=5)
        self.temp.cleanup()
