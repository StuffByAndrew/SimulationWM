"""Tool-using reconstruction agent for the no-network OCI sandbox.

Runs inside the container; the model is reached only through the host inference broker, which fixes the
endpoint, model and credential. The system prompt is identical across experimental conditions: only the
controller-provided task text, action contract and observations differ."""
from __future__ import annotations
import argparse
import base64
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time

from sim2sim.client import Client

SYSTEM = """You are an autonomous research agent working inside an isolated Linux sandbox. Your job is to reconstruct an unknown simulated scene as a MuJoCo MJCF project, using only the observations and interactions offered by the controller. The task statement, action contract and first observation follow in the first user message.

Environment
- You act only through function tools. `bash` runs shell commands in /workspace. python3 with mujoco, numpy, scipy and matplotlib is installed; there is no network. Files in /workspace and /tmp cannot be executed directly, so run scripts as `python3 file.py` or `bash file.sh`. Use code freely: analyze observations quantitatively, author your project files, and simulate or render your own candidates offscreen before loading them.
- Controller tools act on two independent worlds: "reference" (the scene to reconstruct) and "reconstruction" (your most recently loaded candidate). The same actions are available in both, so you can run identical experiments in each and compare the results directly.
- Any image a controller tool returns is also saved under /workspace/observations/ for analysis with code; only the most recent files are kept. `view_image` shows you any PNG or JPEG file, including renders you produce yourself.
- Only recent turns and images stay in your context; older history is replaced by a summary. Keep a running notes file at /workspace/NOTES.md (hypotheses, experiments, measurements, and what is still unverified) and re-read it whenever you need it.

How your work is evaluated
- Only submitted reconstructions are evaluated, by hidden tests. They probe geometry and appearance from viewpoints other than the one you observe, and dynamic behavior under interactions you have not tried. You never see scores.
- First-pass reconstructions are almost always wrong in respects that were not directly observed or tested. Treat every property of your model as a hypothesis until a direct comparison experiment in both worlds supports it.

How to work
- Every tool result reports the remaining wall time; the session ends automatically at the deadline.
- Work in cycles: form hypotheses, design experiments that discriminate between them, run the same actions in both worlds, compare quantitatively, update your project, and resubmit whenever the reconstruction improves. A submission is a checkpoint, not an ending: keep running new discriminating experiments after every submission.
- `finish` is irreversible. Call it when you believe nothing about your reconstruction differs from the reference world: every property of your model has been checked by a direct comparison experiment in both worlds, and no experiment you can still design would reveal a discrepancy. Work that was not submitted is lost, so keep your best current reconstruction submitted.
- In each turn, write one or two sentences of public status describing what you are testing and why, alongside your tool calls. Use only the provided tools and your own sandbox."""

COMPACT = """Your context is nearly full, so older turns will now be removed. Write a complete, self-contained summary of the work so far for your future self: the current reconstruction and where its files are, every experiment you ran with its measured outcome in both worlds, what each result established, which aspects are still unverified, which submissions you made, and your plan. Reply with text only; do not call tools in this reply. Also update /workspace/NOTES.md in your next turn."""

GUARD = """finish was not executed yet (%s of wall time remain). Before ending, list every aspect of your reconstruction that you have NOT validated by a direct comparison experiment between the reference and reconstruction worlds. If any remain, design and run those experiments and resubmit when the reconstruction improves. If none remain, call finish again in a later turn and it will be executed."""

# Tasks whose submission is a predictor program (task["submission"]["kind"] == "predictor": the positioning-fixture and
# real-time die levels) get their own fixed texts, with one line for the task's worlds; every scene-reconstruction
# condition keeps the texts above unchanged.
SYSTEM_PREDICTOR = """You are an autonomous research agent working inside an isolated Linux sandbox. Your job is to study an unknown simulated system by experiment through the observations and interactions offered by the controller, build a model that predicts its behavior, and submit that model as a predictor program, as the task statement specifies. The task statement, action contract and first observation follow in the first user message.

Environment
- You act only through function tools. `bash` runs shell commands in /workspace. python3 with mujoco, numpy, scipy and matplotlib is installed; there is no network. Files in /workspace and /tmp cannot be executed directly, so run scripts as `python3 file.py` or `bash file.sh`. Use code freely: analyze observations quantitatively, simulate your own models offscreen, and write and test your predictor.
- %s
- Any image a controller tool returns is also saved under /workspace/observations/ for analysis with code; only the most recent files are kept. `view_image` shows you any PNG or JPEG file, including renders you produce yourself.
- Only recent turns and images stay in your context; older history is replaced by a summary. Keep a running notes file at /workspace/NOTES.md (hypotheses, experiments, measurements, and what is still unverified) and re-read it whenever you need it.

How your work is evaluated
- Only submitted predictors are evaluated, by hidden tests that run your predictor program in isolation on new trials, at conditions you may not have tried, and compare its answers with what actually happens there, as the task statement describes. You never see scores.
- First versions of a predictor are almost always wrong in respects that were not directly tested. Treat every assumption in your predictor as a hypothesis until experiments in the world support it.

How to work
- Every tool result reports the remaining wall time; the session ends automatically at the deadline.
- Work in cycles: form hypotheses, design experiments that discriminate between them, run them, compare your predictor's answers with what actually happens quantitatively, update it, and resubmit whenever it improves. A submission is a checkpoint, not an ending: keep testing after every submission.
- `finish` is irreversible. Call it when you believe your predictor's answers match the world: every assumption in it has been checked against experiments, and no experiment you can still design would reveal a discrepancy. Work that was not submitted is lost, so keep your best current predictor submitted.
- In each turn, write one or two sentences of public status describing what you are testing and why, alongside your tool calls. Use only the provided tools and your own sandbox."""
PREDICTOR_WORLDS = {
    "lockstep": 'Controller tools act on two independent worlds: "reference" (the system under study) and "reconstruction" (your most recently loaded MuJoCo model, if you choose to build one). Level-specific actions work only where their contract says.',
    "realtime": "The world runs continuously in real time, also while you think and while your code runs. Controller tools act on it directly; when the task offers a controller channel, programs you start with bash can act on the world and read its camera frames with low latency."}
# A real-time task that also offers the reconstruction world ([simulation] realtime_reconstruction) adds this one sentence to
# the worlds line; every other task's texts are unchanged.
REALTIME_RECONSTRUCTION = " The reference world runs continuously in real time, also while you think and while your code runs, while the reconstruction world is lock-step and advances only through your own actions."
SYSTEM_REALTIME = SYSTEM.replace("compare the results directly.\n", "compare the results directly." + REALTIME_RECONSTRUCTION + "\n")
assert SYSTEM_REALTIME.count(REALTIME_RECONSTRUCTION) == 1

COMPACT_PREDICTOR = """Your context is nearly full, so older turns will now be removed. Write a complete, self-contained summary of the work so far for your future self: the current predictor and where its files are, every experiment you ran with its measured outcome, what each result established, which aspects are still unverified, which submissions you made, and your plan. Reply with text only; do not call tools in this reply. Also update /workspace/NOTES.md in your next turn."""

GUARD_PREDICTOR = """finish was not executed yet (%s of wall time remain). Before ending, list every assumption in your predictor that you have NOT checked against what actually happens in the world. If any remain, design and run those experiments and resubmit when the predictor improves. If none remain, call finish again in a later turn and it will be executed."""


# Two-phase tasks (task["phases"], runtime [phases]): an explore phase, then a task phase whose statement arrives only when
# it begins. Their own fixed texts, with one line for the task's worlds; every single-phase task keeps the texts above.
SYSTEM_PHASES = """You are an autonomous research agent working inside an isolated Linux sandbox. This session has two phases. In the explore phase you study an unknown simulated scene by experiment through the observations and interactions offered by the controller. In the task phase you must accomplish a task in that scene; its statement is revealed only when the task phase begins. The explore-phase statement, the phase plan, the action contract and the first observation follow in the first user message.

Environment
- You act only through function tools. `bash` runs shell commands in /workspace. python3 with mujoco, numpy, scipy and matplotlib is installed; there is no network. Files in /workspace and /tmp cannot be executed directly, so run scripts as `python3 file.py` or `bash file.sh`. Use code freely: analyze observations quantitatively, build and simulate your own models offscreen, and write reusable code.
- %s
- Any image a controller tool returns is also saved under /workspace/observations/ for analysis with code; only the most recent files are kept. `view_image` shows you any PNG or JPEG file, including renders you produce yourself.
- Only recent turns and images stay in your context; older history is replaced by a summary. Keep a running notes file at /workspace/NOTES.md (hypotheses, experiments, measurements, and what is still unverified) and re-read it whenever you need it.

Phases
- The explore phase ends when you call `begin_task` (irreversible) or automatically when its time is up. The controller then restarts the reference world from its initial state, set up for the task, and sends you the task statement with a fresh observation. The task phase has its own fixed time, and its rules (for example whether reset is available) come with the task statement.
- Explore so that you can act well on whatever task follows: learn how the scene and your means of acting on it behave, and keep what you learn in /workspace/NOTES.md and in reusable code.

How your work is evaluated
- Your task-phase outcome in the reference world is measured as the task statement describes. You never see scores.

How to work
- Every tool result reports the remaining wall time; the session ends automatically at the deadline.
- In the task phase, work toward the task as stated. `finish` is irreversible and ends the session; call it when the task is complete.
- In each turn, write one or two sentences of public status describing what you are testing or doing and why, alongside your tool calls. Use only the provided tools and your own sandbox."""
PHASES_WORLDS = {
    "lockstep": 'Controller tools act on two independent worlds: "reference" (the scene itself) and "reconstruction" (your most recently loaded MuJoCo model, if you choose to build one). The same actions are available in both, so you can run identical experiments in each and compare the results directly.',
    "one": "Controller tools act on the reference world (the scene itself)."}
COMPACT_PHASES = """Your context is nearly full, so older turns will now be removed. Write a complete, self-contained summary of the work so far for your future self: the current phase and, in the task phase, the task statement and its rules; every experiment you ran with its measured outcome, what each result established, your models and code and where their files are, and your plan. Reply with text only; do not call tools in this reply. Also update /workspace/NOTES.md in your next turn."""
GUARD_PHASES = """finish was not executed yet (%s of wall time remain). finish irreversibly ends the task phase and the session. If the task is not yet accomplished as its statement defines, continue working on it; if it is, call finish again in a later turn and it will be executed."""
PHASE_START = "The explore phase has ended and the task phase has begun: the controller restarted the reference world for the task. Task phase:\n"


# Minimal prompt (task["harness"]["prompt"] == "minimal", runtime [harness] prompt = "minimal"; two-phase Panda skills runs):
# only the actions, observations, the arm controller, code skills over the controller channel and the coming task. The first
# sentence names the scene and the coming task: MINIMAL_SCENE (the throwing level, wave 37) unless the task's harness carries
# its own "scene" and "goal" texts (runtime [harness] scene and goal). Every other model-facing text of this mode is here; the
# first user message is the explore statement, then MINIMAL_KEYS of the task (actions and action_schema only for the offered
# controller tools) as compact JSON, then the first observation. SYSTEM_MINIMAL is the default rendering.
MINIMAL_SCENE = {"scene": "balls on it", "goal": "throwing the balls to targets"}
SYSTEM_MINIMAL_TEMPLATE = """You control a simulated Franka Panda robot arm at a table with %(scene)s. Later in this session you will be tasked with %(goal)s.

Actions
- observe returns an observation of the scene: an RGB image, a depth image in millimetres, the camera calibration, and the robot's joint positions, velocities and efforts and its gripper width. Images returned by any tool are also saved under /workspace/observations/.
- arm_target sets position targets for the seven arm joints (radians) and the gripper opening width (metres), and drives the arm toward them for the given number of ticks (one tick is 0.002 s of scene time); it returns the observation at the end.
- camera re-aims the camera and returns an observation. reset restores the scene to its initial state (explore phase only).
- Each action's exact contract is in its tool description and in the first user message.

Skills as code
- bash runs shell commands in /workspace. Python programs you start with bash can call the same actions while the command runs, so you can write skills as code that chain, time and repeat actions:
    from sim2sim.client import Channel
    channel = Channel()
    reply = channel.request("arm_target", joint_targets=[0, 0, 0, -1.57079, 0, 1.57079, -0.7853], gripper_width_m=0.08, ticks=50)
  Each request returns the same reply as the corresponding tool. view_image shows a PNG or JPEG file.

Session
- The session has an explore phase, then a task phase. The explore phase ends when you call begin_task (irreversible) or when its time is up. The scene then restarts from its initial state, set up for the task, and you receive the task statement with a fresh observation. reset is not available in the task phase.
- Every tool result reports the remaining time. finish irreversibly ends the session.
- When your context fills, older turns are replaced by a summary.
- With your tool calls, write one or two sentences saying what you are doing and why."""
SYSTEM_MINIMAL = SYSTEM_MINIMAL_TEMPLATE % MINIMAL_SCENE
COMPACT_MINIMAL ="""Your context is nearly full, so older turns will now be removed. Write a complete, self-contained summary of the work so far for your future self: the current phase and, in the task phase, the task statement and its rules; what you tried and what happened; your code and where its files are; and your plan. Reply with text only; do not call tools in this reply."""
VIEW_IMAGE_MINIMAL = "Show a PNG or JPEG file from the sandbox."
MINIMAL_TOOLS = ("bash", "view_image", "observe", "arm_target", "camera", "reset", "begin_task", "finish")  # the tools SYSTEM_MINIMAL names
MINIMAL_KEYS = ("actions", "action_schema", "observation_contract", "seconds_per_tick", "phases", "code_channel", "remaining_wall_seconds")
MINIMAL_PHASES = ("explore_seconds", "task_seconds")
MINIMAL_PHASE_BLOCK = ("name", "task", "seconds", "remaining_wall_seconds", "resets", "actions")  # the task-phase block as shown
PHASE_START_MINIMAL = "The explore phase has ended and the task phase has begun: the scene restarted from its initial state, set up for the task. Task phase:\n"
# Words the minimal tools array (descriptions, contracts and parameters) must not contain.
MINIMAL_FORBIDDEN = ("world", "reconstruction", "mujoco", "mjcf", "scene.xml", "submit", "model", "render", "evaluation")


# Tasks whose submission is a parameter answer (task["submission"]["kind"] == "parameters": the low-rank identification
# levels) reuse the lockstep predictor texts with these substitutions.
PARAMETERS = {
    "build a model that predicts its behavior, and submit that model as a predictor program, as the task statement specifies":
        "estimate the physical parameters the task statement asks for, and submit them in the format it specifies",
    "and write and test your predictor": "and fit and check your estimates",
    "Only submitted predictors are evaluated, by hidden tests that run your predictor program in isolation on new trials, at conditions "
    "you may not have tried, and compare its answers with what actually happens there, as the task statement describes.":
        "Only submitted estimates are evaluated, by hidden tests that compare them with the true values of the reference world, as the "
        "task statement describes.",
    "First versions of a predictor are almost always wrong in respects that were not directly tested. Treat every assumption in your "
    "predictor as a hypothesis until experiments in the world support it.":
        "First estimates are almost always wrong in respects that were not directly tested. Treat every estimate and every assumption "
        "behind it as a hypothesis until experiments in the world support it.",
    "compare your predictor's answers with what actually happens quantitatively, update it, and resubmit whenever it improves":
        "compare what your estimates imply with what actually happens quantitatively, update them, and resubmit whenever they improve",
    "Call it when you believe your predictor's answers match the world: every assumption in it has been checked against experiments":
        "Call it when you believe your estimates match the world: every estimate has been checked against experiments",
    "keep your best current predictor submitted": "keep your best current estimates submitted",
    "the current predictor and where its files are": "the current estimates and where their files are",
    "list every assumption in your predictor that you have NOT checked": "list every estimate or assumption behind it that you have NOT checked",
    "resubmit when the predictor improves": "resubmit when the estimates improve"}


# Optional harness components (one command-line switch each, all off by default, so a run without switches is the plain
# harness above). Each adds its own line to the system prompt under "Harness aids".
AIDS = {
    "replay": "- After every load_reconstruction, the harness automatically replays your most recent reference-world episodes (the physical "
              "actions you ran there since a reset or the session start) against the loaded candidate in a local copy of the "
              "reconstruction world inside your sandbox (the controller's worlds are untouched), and reports per-episode residuals of the non-image observations (and of the final depth image when "
              "depth is offered) together with a comparison against your best earlier candidate. Replays take wall time.",
    "ledger": "- The `ledger` tool keeps your hypotheses and anomalies in /workspace/LEDGER.json, and a short summary of it is appended to "
              "every turn. Keep at least three competing hypotheses about the behavior that matters most, including at least one that "
              "posits structure you have not directly observed, and record the experiment that would tell them apart. Record every "
              "observation your current model does not reproduce as an anomaly. When you add a parameter to absorb a discrepancy, test "
              "whether it stays constant under a different condition. finish is refused while any anomaly is open: resolve it, or mark "
              "it unresolvable with the reason.",
    "skeptic": "- After every submit, and when you try to finish early, an independent reviewer with a fresh context reads the task, your "
               "submitted project files and the list of physical actions you have run in the reference world, and names the experiments "
               "it thinks most likely to reveal a discrepancy. Its review is appended to the tool result.",
    "coverage": "- A short summary of the interactions you have run in the reference world (displacement ranges, speeds, waits, releases, "
                "resets, actuator target ranges and repeated episodes) is appended to every turn.",
}
SKEPTIC = """You are a skeptical reviewer of a physics reconstruction. An agent is reconstructing an unknown simulated scene as a MuJoCo MJCF project by experimenting through a controller; hidden tests compare its submission with the true scene from unobserved viewpoints and under interactions it has not tried. You see the task and action contract, the agent's submitted project files, and the list of physical actions it has run in the reference world (the true scene). You cannot run anything.
Reply in at most 350 words, as three numbered parts:
1. The three experiments most likely to reveal a difference between this project and the true scene, each as concrete controller actions with the contract's ops, fields and units, and what difference to look for.
2. Regimes the action list never exercised (directions, ranges, speeds, timescales, repetitions, releases or contacts).
3. Parts of the project that look like fitted fudges absorbing an unexplained discrepancy, and the test that would expose each.
Do not praise the work and do not summarize the project."""
LEDGER_TOOL = ("Add or update an entry of your hypothesis and anomaly ledger (/workspace/LEDGER.json). Omit id to add a new entry (text "
               "required); give an existing id to update its fields. Returns the whole ledger.",
               {"kind": {"type": "string", "enum": ["hypothesis", "anomaly"]}, "id": {"type": "string"},
                "text": {"type": "string"}, "status": {"type": "string", "enum": ["open", "supported", "refuted", "resolved", "unresolvable"]},
                "evidence": {"type": "string"}}, ["kind"])
REPLAY_EPISODES, REPLAY_TICKS, REPLAY_SECONDS = 6, 15000, 150  # per load_reconstruction
NOT_MEASURED = ("width", "height", "time", "ticks", "total_ticks", "frame", "episode", "calibration", "wrist_calibration")


# Context modes. "summary" (default): at compact_tokens the model writes a summary that replaces all but the latest keep_turns
# turns. "clm": the model manages its own context, after Shao et al. 2026, "Context Language Models" (arXiv 2609.37725), zero-shot:
# before every bash command the editable context (everything after the system prompt and the task message) is mirrored to
# CLM_FILE as [[CTX_TURN n role=r]] blocks; if a command changes the file, the next context is rebuilt from it. The budget is
# compact_tokens; nudges at 25/50/75% and an urgent nudge near the limit; over the limit the newest turns are rolled back.
CLM_FILE = "/tmp/.live_ctx/LIVE_CTX_MAIN.txt"
CLM_HEADER = re.compile(r"^\[\[CTX_TURN (\d+) role=(\w+)\]\][ \t]*$", re.M)
CLM_RESERVE, CLM_ROLLBACKS, IMAGE_TOKENS = 2048, 50, 258  # tokens kept free; rollbacks before the session ends; estimate per image
CLM_KEEP = ("Do not wipe it: edits that keep less than a quarter of the text they replace are usually followed by redoing the deleted "
            "work; copy the facts you still need forward, quoting them.")  # the paper's guidance above half the budget
CLM_TEXT = """

Context management
- Your context window is limited to about %(budget)d tokens, and you manage it yourself. Before every bash command, the conversation after this system prompt and the first task message is written to %(file)s as a sequence of turns, each starting with a header line `[[CTX_TURN <n> role=<role>]]`. After the command, if the file changed, your next context is rebuilt from it.
- Free up context by editing that file with your own code (for example a python3 script): replace stale regions (long tool outputs, dead ends, superseded notes) with concise, specific summaries that copy forward the facts you still need (numbers, file paths, conclusions). Keep the header line of every turn you keep; a turn whose text you empty is dropped. Do not print the file. Images are not in the file; an image stays attached to its turn while that turn's header survives.
- Every edit makes everything after it be read again, so batch your edits: one larger compaction is better than many small ones. Do not wipe your context: an edit that keeps less than a quarter of the text it replaces is usually followed by redoing the deleted work. When you summarize, copy forward the facts you still need, quoting them (numbers, file paths, conclusions), and be generous: a detailed summary costs little.
- Each turn reports your context size once it grows. If the context exceeds the limit, the newest turns are rolled back until it fits, and a notice lists the commands whose results were dropped."""


# World-model protocol (--jepa code|mjcf), after joint-embedding predictive architectures: the agent writes an encoder from an
# observation to a low-dimensional physical state and a world model of how that state changes under its actions; around every
# reference-world action the harness encodes the observation before and after it, predicts the after-state, and records the
# transition; jepa_eval re-scores everything with the current code. "code": the world model is the agent's dynamics.py;
# "mjcf": it is the agent's MuJoCo project, replayed through the episode in a local copy of the reconstruction world and read by
# its state.py get_state.
JEPA_DIR = "jepa"
JEPA_PYTHON = "python3"  # the sandbox interpreter that runs the agent's scripts and the helper
JEPA_SECONDS = 120  # per encoder or world-model call within a cycle; jepa_eval allows five times this
JEPA_COMMON = """

World-model protocol (enforced by the harness)
- Learn this scene the way a joint-embedding predictive model learns: an encoder maps each observation to a low-dimensional physical state, and a world model predicts how that state changes under an action. Both are judged by how well the predicted state matches the encoder's state of the next observation.
- Encoder: /workspace/jepa/encoder.py, run as `python3 encoder.py IN.json OUT.json`. IN.json holds a JSON list of observations; each is the controller's observation without images, plus `images`, the paths of its saved PNG images. OUT.json must receive a JSON list with one state per observation: an object mapping each state variable's name to [value, unit], for physical quantities such as {"stick_y": [0.12, "m"], "plunger_engaged": [1, "flag"]}. Choose variables that capture what matters for the scene's behaviour. Every reference-world action is refused until this script exists and works on the current observation.
- Cycle: around every reference-world action (except reset), the harness encodes the observation before and after the action, predicts the after-state with your world model, appends the transition to /workspace/jepa/transitions.jsonl and reports the encoded and predicted states and their differences in the action's result.
- jepa_eval re-runs your current encoder and world model over every recorded transition and reports per-variable errors. If /workspace/jepa/state.py defines get_state(model, data) (returning a state in the encoder's format from a MuJoCo model and data) and you have loaded a reconstruction, it also checks the encoder against observations rendered from your own model, where the true state is known.
- Between cycles, improve the encoder and the world model with the evidence the transitions give you. Your submitted MuJoCo project is still what the hidden tests evaluate."""
JEPA_TEXT = {
    "code": JEPA_COMMON + """
- World model: /workspace/jepa/dynamics.py, run as `python3 dynamics.py IN.json OUT.json`. IN.json holds a JSON list of {"state": ..., "action": ...}, where an action is the action's arguments with its "op" (a sequence is {"op": "sequence", "steps": [...]}). OUT.json must receive the list of predicted next states. Write it as code: rules, equations or fitted functions of the state and the action.""",
    "mjcf": JEPA_COMMON + """
- World model: your MuJoCo project. /workspace/jepa/state.py must define get_state(model, data). The harness replays the current episode's recorded actions, including this one, in a local copy of the reconstruction world (the same simulation code and settings as the reconstruction world), loaded from the project directory you most recently passed to load_reconstruction as its files are at prediction time, then calls get_state to read the predicted state. Improving the world model means improving your project."""}
JEPA_EVAL_TOOL = ("Re-run your current encoder and world model over every recorded reference-world transition and report per-variable "
                  "prediction errors; with /workspace/jepa/state.py and a loaded reconstruction, also check the encoder against "
                  "observations rendered from your own MuJoCo model at known states.", {}, [])
JEPA_MJCF_HELPER = '''"""Harness helper (world-model protocol): replay recorded reference episodes in a local copy of the reconstruction world and read
your get_state at marked steps, optionally saving the rendered observation there. Usage: python3 mjcf_world.py JOB.json OUT.json"""
import base64
import importlib.util
import json
import sys
from pathlib import Path

from sim2sim.candidate_worker import public_observation
from sim2sim.simulation import Simulation

IMAGE_KEYS = ("rgb", "depth", "wrist_rgb", "wrist_depth")
job = json.loads(Path(sys.argv[1]).read_text())
spec = importlib.util.spec_from_file_location("agent_state", job["state_py"])
agent_state = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_state)
results = []
for number, episode in enumerate(job["episodes"]):
    sim = Simulation(Path(job["project"]) / job["entrypoint"], job["config"])
    out = {"states": {}, "renders": {}, "error": None}
    try:
        if episode.get("camera"):
            sim.action(dict(episode["camera"], op="camera"), render=False)
        marks, renders, steps = set(episode["marks"]), set(episode.get("render", [])), episode["steps"]
        for index in range(len(steps) + 1):
            if index in marks or index in renders:
                out["states"][index] = agent_state.get_state(sim._model, sim._data)
            if index in renders:
                observation = public_observation(sim.observe(), job["config"])
                images = {}
                for key in IMAGE_KEYS:
                    if isinstance(observation.get(key), str):
                        path = Path(job["render_dir"]) / ("%d-%d-%s.png" % (number, index, key))
                        path.write_bytes(base64.b64decode(observation.pop(key)))
                        images[key] = str(path)
                record = {k: v for k, v in observation.items() if not k.endswith("_format")}
                record["images"] = images
                out["renders"][index] = record
            if index < len(steps):
                sim.action(dict(steps[index]), render=False)
    except Exception as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    finally:
        sim.close()
    results.append(out)
Path(sys.argv[2]).write_text(json.dumps(results))
'''


def valid_states(states, count):
    """A list of count states, each {name: [number, unit]}; returns an error text or None."""
    if not (isinstance(states, list) and len(states) == count):
        return "expected a JSON list of %d states" % count
    for state in states:
        if not (isinstance(state, dict) and state and all(isinstance(k, str) and isinstance(v, list) and len(v) == 2 and isinstance(v[0], (int, float))
                                                           and not isinstance(v[0], bool) and isinstance(v[1], str) for k, v in state.items())):
            return "each state must be a nonempty object mapping a name to [number, unit]"
    return None


def state_text(state, limit=24):
    items = sorted(state.items())
    shown = ", ".join("%s %.4g %s" % (name, value, unit) for name, (value, unit) in items[:limit])
    return shown + (", ... (%d more)" % (len(items) - limit) if len(items) > limit else "")


def numeric_fields(observation):
    """{path: value} of every numeric (and boolean) leaf of a public observation, without images, formats, clocks or calibration."""
    out = {}

    def walk(value, path):
        if isinstance(value, (bool, int, float)):
            out[path] = float(value)
        elif isinstance(value, dict):
            for key, item in value.items():
                walk(item, path + "." + key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, "%s[%d]" % (path, index))
    for key, value in observation.items():
        if key not in NOT_MEASURED and key not in IMAGE_KEYS and not key.endswith("_format"):
            walk(value, key)
    return out


def depth_mm(b64):
    import io
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))), dtype=float)


def compare_episode(reference, candidate):
    """Per-channel residuals of two step lists of numeric_fields: {channel: (mean |d|, max |d|, reference scale)}, first divergent step."""
    scale, sums = {}, {}
    for ref, cand in zip(reference, candidate):
        for path in ref.keys() & cand.keys():
            channel = path.split(".")[0].split("[")[0]
            scale[channel] = max(scale.get(channel, 0.0), abs(ref[path]))
            total, count, peak = sums.get(channel, (0.0, 0, 0.0))
            d = abs(ref[path] - cand[path])
            sums[channel] = (total + d, count + 1, max(peak, d))
    first = next((index for index, (ref, cand) in enumerate(zip(reference, candidate))
                  if any(abs(ref[p] - cand[p]) > .1 * scale[p.split(".")[0].split("[")[0]] + 1e-6 for p in ref.keys() & cand.keys())), None)
    return {channel: (total / count, peak, scale[channel]) for channel, (total, count, peak) in sums.items()}, first


def short(value):
    """Compact JSON of action arguments with floats rounded to 4 significant digits."""
    if isinstance(value, float):
        return float("%.4g" % value)
    if isinstance(value, list):
        return [short(item) for item in value]
    if isinstance(value, dict):
        return {key: short(item) for key, item in value.items()}
    return value


def prompts(task):
    """(system, compaction, finish guard) texts for a task."""
    if minimal(task):
        assert "phases" in task and one_world(task), "the minimal prompt is for two-phase runs without a reconstruction world"
        return SYSTEM_MINIMAL_TEMPLATE % {**MINIMAL_SCENE, **task["harness"]}, COMPACT_MINIMAL, GUARD_PHASES
    if "phases" in task:
        worlds = (PREDICTOR_WORLDS["realtime"] + ("" if one_world(task) else REALTIME_RECONSTRUCTION) if "realtime" in task
                  else PHASES_WORLDS["one" if one_world(task) else "lockstep"])
        return SYSTEM_PHASES % worlds, COMPACT_PHASES, GUARD_PHASES
    kind = task["submission"].get("kind")
    if kind == "parameters":
        texts = SYSTEM_PREDICTOR % PREDICTOR_WORLDS["lockstep"], COMPACT_PREDICTOR, GUARD_PREDICTOR
        assert sum(text.count(old) for text in texts for old in PARAMETERS) == len(PARAMETERS)
        for old, new in PARAMETERS.items():
            texts = tuple(text.replace(old, new) for text in texts)
        return texts
    both = "realtime" in task and not one_world(task)  # a real-time reference world beside a lock-step reconstruction world
    if kind != "predictor":
        return SYSTEM_REALTIME if both else SYSTEM, COMPACT, GUARD
    worlds = PREDICTOR_WORLDS["lockstep"] + REALTIME_RECONSTRUCTION if both else PREDICTOR_WORLDS["realtime" if "realtime" in task else "lockstep"]
    return SYSTEM_PREDICTOR % worlds, COMPACT_PREDICTOR, GUARD_PREDICTOR


def minimal(task):
    """The task asks for the minimal prompt (runtime [harness] prompt = "minimal", optionally with scene and goal texts)."""
    harness = task.get("harness")
    assert harness is None or harness["prompt"] == "minimal" and set(harness) in ({"prompt"}, {"prompt", *MINIMAL_SCENE}), harness
    return harness is not None


def controller_tools(actions):
    """The controller actions offered as tools (inference and progress are the harness's own requests)."""
    return [op for op in actions if op not in ("inference", "progress")]


def minimal_message(task):
    """Text of the minimal prompt's first user message, before the first observation."""
    offered = controller_tools(task["actions"])
    public = {"actions": offered, "action_schema": {op: task["action_schema"][op] for op in offered},
              "observation_contract": task["observation_contract"], "seconds_per_tick": task["seconds_per_tick"],
              "phases": {key: task["phases"][key] for key in MINIMAL_PHASES}, "code_channel": task["code_channel"],
              "remaining_wall_seconds": int(task["budgets"]["remaining_wall_seconds"])}
    assert tuple(public) == MINIMAL_KEYS
    return task["task"] + "\n\n" + json.dumps(public, separators=(",", ":"))


def one_world(task):
    """The task offers only the reference world (a real-time task without realtime_reconstruction): tools take no world."""
    return task["worlds"]["available"] == ["reference"]


WORLD = {"type": "string", "enum": ["reference", "reconstruction"]}
STRING = {"type": "string"}
INTEGERS = lambda n: {"type": "array", "items": {"type": "integer"}, "minItems": n, "maxItems": n}
NUMBERS = lambda n: {"type": "array", "items": {"type": "number"}, "minItems": n, "maxItems": n}
ACTIONS = {
    "observe": ({"world": WORLD, "ticks": {"type": "integer", "minimum": 0}}, ["world"]),
    "grasp": ({"world": WORLD, "pixel": INTEGERS(2)}, ["world", "pixel"]),
    "move": ({"world": WORLD, "displacement": NUMBERS(3), "ticks": {"type": "integer", "minimum": 1}}, ["world", "displacement"]),
    "release": ({"world": WORLD, "ticks": {"type": "integer", "minimum": 0}}, ["world"]),
    "arm_target": ({"world": WORLD, "joint_targets": NUMBERS(7), "gripper_width_m": {"type": "number"},
                    "ticks": {"type": "integer", "minimum": 1}}, ["world", "joint_targets", "gripper_width_m"]),
    "hand_target": ({"world": WORLD, "actuator_targets": NUMBERS(20), "ticks": {"type": "integer", "minimum": 1}}, ["world", "actuator_targets"]),
    "camera": ({"world": WORLD, "pos": NUMBERS(3), "lookat": NUMBERS(3)}, ["world", "pos", "lookat"]),
    "reset_carriage": ({"world": WORLD}, ["world"]),
    "release_carriage": ({"world": WORLD, "ticks": {"type": "integer", "minimum": 0}}, ["world"]),
    "reset": ({"world": WORLD}, ["world"]),
    "load_reconstruction": ({"project_dir": STRING, "entrypoint": STRING, "camera": STRING}, []),
    "submit": ({"project_dir": STRING}, []),
    "sam3d": ({"image": STRING, "mask": STRING, "seed": {"type": "integer", "minimum": 0}}, ["image", "mask"]),
    "sequence": ({"world": WORLD, "steps_file": STRING, "images": {"type": "string", "enum": ["last", "none"]}}, ["world", "steps_file"]),
    "frames": ({"since": {"type": "integer"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, []),
    "throw": ({"protocol": STRING}, ["protocol"]),
    "begin_task": ({}, []),
    "finish": ({}, []),
}
SEQUENCE_OPS = ("observe", "grasp", "move", "release", "arm_target", "hand_target", "camera", "reset", "reset_carriage", "release_carriage", "throw")  # physical actions a sequence may contain
SEQUENCE_STEPS = 2000
LOCAL = {
    "bash": ("Run a bash command in /workspace and return its exit status and combined stdout/stderr (long output is truncated in the middle). "
             "Each command runs in its own process group, which is terminated when the command returns or times out (default 300 s).",
             {"command": STRING, "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 1800}}, ["command"]),
    "view_image": ("Show a PNG or JPEG file from the sandbox, for example your own offscreen render.", {"path": STRING}, ["path"]),
}
CHECK = {"type": "integer", "minimum": 1}
# --bash-mode pausable: no time limit, and no code runs while the model thinks or other tools run (fair compute across agents).
PAUSABLE = {
    "bash": ("Run a bash command in /workspace and return its exit status and combined stdout/stderr (long output is truncated in the middle). "
             "A command has no time limit: it runs until it exits, you stop it with bash_kill, or the session ends. After every check_seconds "
             "of running time (default 300) a still-running command is paused and you get its output so far; it then stays paused, using no "
             "compute, until you call bash_resume or bash_kill, and no other tool can run until you do. Nothing keeps running in the "
             "background: when a command exits or is stopped, every process it started is stopped too.",
             {"command": STRING, "check_seconds": CHECK}, ["command"]),
    "bash_resume": ("Let the paused bash command run again until it exits or check_seconds more seconds of running time pass (default 300).",
                    {"check_seconds": CHECK}, []),
    "bash_kill": ("Stop the paused bash command and every process it started, and return its remaining output.", {}, []),
    "view_image": LOCAL["view_image"],
}
IMAGE_KEYS = ("rgb", "depth", "wrist_rgb", "wrist_depth")
FORBIDDEN_PATHS = ("/opt/sim2sim/environments", "/opt/sim2sim/experiments", "/opt/sim2sim/runs", "/opt/sim2sim/.git", "/opt/sim2sim/configs")
CREDENTIALS = ("INFERENCE_API_KEY", "OPENAI_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AZURE_OPENAI_API_KEY")


def text(value):
    return {"type": "text", "text": value}


def clock(seconds):
    seconds = int(max(0, seconds))
    return "%d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60)


def project_digest(root):
    files = sorted(path for path in Path(root).rglob("*") if path.is_file()) if Path(root).is_dir() else []
    return hashlib.sha256(b"".join(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() for path in files)).hexdigest() if files else None


def check_boundary():
    if any(Path(path).exists() for path in FORBIDDEN_PATHS):
        raise RuntimeError("Agent image contains a forbidden researcher directory")
    if any(os.environ.get(name) for name in CREDENTIALS):
        raise RuntimeError("A host credential was exposed to the agent")


def descendants():
    """Live (non-zombie) descendant pids of this process with their /proc states. As a child subreaper, detached
    (setsid/nohup/double-forked) processes re-parent to this process, so they stay descendants."""
    children = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = (Path("/proc") / entry / "stat").read_text()
            except OSError:
                continue
            state, parent = stat[stat.rindex(")") + 2:].split()[:2]
            if state != "Z":
                children.setdefault(int(parent), []).append((int(entry), state))
    found, stack = {}, [os.getpid()]
    while stack:
        for pid, state in children.get(stack.pop(), ()):
            found[pid] = state
            stack.append(pid)
    return found


def signal_tree(sig):
    """Send sig to every descendant until none is left running (SIGSTOP) or alive (SIGKILL); repeated passes catch forks."""
    for _ in range(1000):
        targets = [pid for pid, state in descendants().items() if sig != signal.SIGSTOP or state not in "tT"]
        for pid in targets:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if not targets or sig == signal.SIGCONT:
            return
        time.sleep(.01)
    raise RuntimeError("bash processes did not stop")


def read_output(handle, start, chars):
    """Bytes of handle from start to its end, truncated in the middle beyond chars; returns (text, end offset)."""
    size = handle.seek(0, os.SEEK_END)
    half = chars // 2
    handle.seek(start)
    if size - start <= chars:
        return handle.read().decode(errors="replace"), size
    head = handle.read(half).decode(errors="replace")
    handle.seek(size - half)
    return head + "\n[... %d bytes omitted ...]\n" % (size - start - 2 * half) + handle.read().decode(errors="replace"), size


def reap():
    """Collect exited orphans that re-parented to this subreaper."""
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                return
        except ChildProcessError:
            return


def tool_schemas(task, local=LOCAL):
    tools = [{"name": name, "description": description, "parameters": {"type": "object", "properties": properties,
              "required": required, "additionalProperties": False}} for name, (description, properties, required) in local.items()]
    for op in controller_tools(task["actions"]):
        properties, required = ACTIONS[op]
        if op == "arm_target" and "gripper_width_m" not in task["action_schema"][op]:  # an arm without the Panda gripper
            properties, required = {k: v for k, v in properties.items() if k != "gripper_width_m"}, [k for k in required if k != "gripper_width_m"]
        if one_world(task):
            properties, required = {k: v for k, v in properties.items() if k != "world"}, [k for k in required if k != "world"]
        contract = task["action_schema"][op]
        if isinstance(contract, dict) and "grasp_index" in contract:  # simulation.point_grasps = 2: name the grasp every time
            properties, required = {**properties, "grasp_index": {"type": "integer", "minimum": 0, "maximum": 1}}, required + ["grasp_index"]
        if isinstance(contract, dict) and "rotation" in contract:  # simulation.grasp = "weld": move may also turn the held object
            properties = {**properties, "rotation": NUMBERS(3)}
        notes = {"load_reconstruction": " Packages project_dir (default /workspace/project) as a ZIP and loads it into the reconstruction world.",
                 "submit": " Packages project_dir (default /workspace/project) as a ZIP and submits it for hidden evaluation.",
                 "finish": " Irreversibly ends the session.",
                 "begin_task": " Irreversibly ends the explore phase; the task statement follows.",
                 "sam3d": " image and mask are PNG file paths in the sandbox; the mesh is saved as a PLY file under /workspace/sam3d/.",
                 "sequence": " Write steps_file with your own code, then analyze the saved per-step outputs with code.",
                 "frames": " Images are saved as files (paths in the reply), not shown; use view_image or your code."}.get(op, "")
        tools.append({"name": op, "description": "Controller action. Contract: %s.%s" % (json.dumps(contract), notes),
                      "parameters": {"type": "object", "properties": properties, "required": required, "additionalProperties": False}})
    return tools


class ControllerChannel:
    """Controller channel (task code_channel) for the programs of one bash command: a Unix socket served one connection at
    a time; each JSON request line naming an offered op is forwarded to the controller and its reply line written back.
    Requests are relayed only while the command runs (serve(True)); serve(False) waits for a request in flight, so the
    harness and the channel never use the client at the same time, and later requests wait until the command runs again."""
    def __init__(self, agent):
        spec = agent.task["code_channel"]
        self.agent, self.allowed, self.path = agent, set(spec["ops"]), Path(spec["path"])
        self.gate, self.running, self.stopped, self.connection = threading.Condition(), False, False, None
        self.path.unlink(missing_ok=True)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(self.path))
        self.server.listen(1)
        self.server.settimeout(.2)
        self.thread = threading.Thread(target=self.relay, daemon=True)
        self.thread.start()

    def relay(self):
        while not self.stopped:
            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue
            with self.gate:
                if self.stopped:
                    connection.close()
                    return
                self.connection = connection
            with connection, connection.makefile("rwb") as stream:
                for line in stream:
                    with self.gate:
                        self.gate.wait_for(lambda: self.running or self.stopped)
                        if self.stopped:
                            return
                        try:
                            request = json.loads(line)
                            assert isinstance(request, dict) and request.get("op") in self.allowed, "op must be one of %s" % sorted(self.allowed)
                            reply = self.agent.client.request(request.pop("op"), **request)
                        except (AssertionError, ValueError, RuntimeError, TypeError) as exc:
                            reply = {"ok": False, "error": str(exc)}
                        self.agent.channel_requests += 1
                    try:
                        stream.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")
                        stream.flush()
                    except OSError:
                        return

    def serve(self, running):
        with self.gate:
            self.running = running
            self.gate.notify_all()

    def close(self):
        with self.gate:
            self.stopped, self.running = True, False
            self.gate.notify_all()
            if self.connection is not None:
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self.thread.join()
        self.server.close()
        self.path.unlink()


class Agent:
    def __init__(self, client, workspace="/workspace", compact_tokens=100000, keep_turns=8, max_images=12,
                 reserve_seconds=360, output_chars=16000, keep_image_files=400, bash_mode="timeout", aids=(), context="summary", jepa=None,
                 now=time.time):
        self.client, self.task, self.now = client, client.task, now
        assert jepa in (None, "code", "mjcf") and not (jepa and ("phases" in self.task or "realtime" in self.task or minimal(self.task))), jepa
        self.jepa = jepa
        assert set(aids) <= set(AIDS) and not (aids and minimal(self.task)), aids
        self.aids = set(aids)
        assert self.task["inference"]["enabled"], "The host inference broker is not configured"
        assert self.task.get("deadline_unix"), "The sandbox agent requires a hard wall-time deadline"
        budgets = self.task["budgets"]
        self.budget = float(budgets["wall_seconds"])
        self.active_deadline = now() + float(budgets["active_seconds"]) if budgets.get("active_seconds") else float("inf")
        self.deadline = min(float(self.task["deadline_unix"]), self.active_deadline)
        self.workspace = Path(workspace)
        self.observations = self.workspace / "observations"
        self.observations.mkdir(parents=True, exist_ok=True)
        self.compact_tokens, self.keep_turns, self.max_images = compact_tokens, keep_turns, max_images
        self.reserve, self.output_chars, self.keep_image_files = reserve_seconds, output_chars, keep_image_files
        assert bash_mode in ("timeout", "pausable"), bash_mode
        self.bash_mode, self.job = bash_mode, None
        if bash_mode == "pausable":
            assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0, "PR_SET_CHILD_SUBREAPER failed"
        local = PAUSABLE if bash_mode == "pausable" else LOCAL
        if minimal(self.task):
            local = {**local, "view_image": (VIEW_IMAGE_MINIMAL,) + local["view_image"][1:]}
        self.local = {**local, **({"ledger": LEDGER_TOOL} if "ledger" in self.aids else {}), **({"jepa_eval": JEPA_EVAL_TOOL} if jepa else {})}
        self.tools = tool_schemas(self.task, self.local)
        # SYSTEM_MINIMAL names exactly these tools and the tick length, and the tools array stays free of MINIMAL_FORBIDDEN.
        assert not minimal(self.task) or ([tool["name"] for tool in self.tools] == list(MINIMAL_TOOLS) and self.task["seconds_per_tick"] == .002
                                          and not [word for word in MINIMAL_FORBIDDEN if word in json.dumps(self.tools).lower()])
        self.phase = self.task["phases"]["current"] if "phases" in self.task else None  # two-phase tasks: "explore", then "task"
        self.phase_text = None  # the task-phase statement block, kept in the summary message after compaction
        self.retired = None  # tools the explore phase offered and the task phase does not (history may still name them)
        self.system, self.compact_text, self.guard = prompts(self.task)
        self.transitions, self.ref_obs, self.ref_obs_file, self.loaded = [], self.task["observation"], None, None
        if jepa:
            self.system += JEPA_TEXT[jepa]
            self.jepa_dir = self.workspace / JEPA_DIR
            for folder in ("obs", "renders", "io"):
                (self.jepa_dir / folder).mkdir(parents=True, exist_ok=True)
            (self.jepa_dir / "mjcf_world.py").write_text(JEPA_MJCF_HELPER)
        if self.aids:
            self.system += "\n\nHarness aids\n" + "\n".join(AIDS[aid] for aid in AIDS if aid in self.aids)
        assert context in ("summary", "clm"), context
        self.context = context
        if context == "clm":  # the CLM mirror is maintained around timeout-mode bash only, and two-phase tasks are untested with it
            assert bash_mode == "timeout" and "phases" not in self.task, "context = clm needs timeout bash and a single-phase task"
            self.system += CLM_TEXT % {"budget": compact_tokens, "file": CLM_FILE}
        self.ctx_tokens, self.ctx_ratio, self.ctx_nudged, self.ctx_rolled, self.rollbacks = 0, 4.0, set(), [], 0
        self.ctx_file, self.ctx_written = Path(CLM_FILE), None
        # Reference-world episodes (physical actions since the session start or a reset) for replay, coverage and the skeptic.
        self.episodes, self.camera_pose = [{"id": 1, "start": 0.0, "camera": None, "steps": [], "ticks": 0, "depth": None}], {}
        self.replays, self.loads, self.ledger = {}, 0, {"hypothesis": [], "anomaly": []}
        self.started = now()
        move = self.task["action_schema"].get("move")
        self.default_ticks = move["ticks"] if isinstance(move, dict) and isinstance(move.get("ticks"), int) else 20
        self.schemas = {tool["name"]: tool["parameters"] for tool in self.tools}
        self.turns, self.summary, self.saved, self.images = [], None, [], 0
        self.turn, self.submissions, self.intercepted, self.channel_requests = 0, 0, None, 0
        self.project, self.submitted = self.workspace / "project", None
        public = {key: value for key, value in self.task.items() if key not in ("type", "protocol", "observation")}
        opening = minimal_message(self.task) if minimal(self.task) else "Controller task and contract:\n" + json.dumps(public, indent=1)
        self.task_message = {"role": "user", "content": [text(opening)] + self.render({"observation": self.task["observation"]}, "reference")}

    def left(self):
        return self.deadline - self.now()

    def stamp(self):
        if self.phase == "explore":
            return "[explore phase: %s remain until the task phase begins; remaining wall time %s; the session ends automatically when %s remain]" % (
                clock(self.left() - float(self.task["phases"]["task_seconds"])), clock(self.left()), clock(self.reserve))
        return "[remaining wall time %s; the session ends automatically when %s remain]" % (clock(self.left()), clock(self.reserve))

    def note(self, message, origin="adapter"):
        self.client.progress(message[:1000], origin=origin)

    def messages(self):
        head = [{"role": "system", "content": self.system}, self.task_message]
        if self.ctx_rolled:  # CLM: the protected rollback notice
            head.append({"role": "user", "content": "Context rollbacks (harness notice): the results of these commands were removed because "
                         "the context exceeded its limit; do not simply rerun them with the same output size:\n" + "\n".join(self.ctx_rolled[-20:])})
        if self.summary is not None:
            head.append({"role": "user", "content": "Summary of earlier work (older turns were removed from context):\n" + self.summary
                         + ("\n\n" + self.phase_text if self.phase_text else "")})
        return head + [message for turn in self.turns for message in turn]

    def infer(self, messages, tools=True):
        for attempt in range(4):
            try:
                reply = self.client.inference(messages, tools=self.tools if tools else None, retired_tools=self.retired)
            except RuntimeError as exc:
                wait = 15 * 2 ** attempt
                if attempt == 3 or self.left() - wait <= self.reserve:
                    raise
                self.note("Model call failed (%s); retrying in %d s." % (str(exc)[:300], wait))
                time.sleep(wait)
                continue
            # The host re-anchors the wall deadline on every reply (host-side holds do not count as run time).
            self.deadline = min(float(reply.pop("deadline_unix")), self.active_deadline)
            return reply

    def run(self):
        self.note("Sandbox agent started with %s of wall time." % clock(self.left()))
        while self.left() > self.reserve:
            if self.client.phase is not None:
                self.start_phase()
            sent = self.messages()
            reply = self.infer(sent)
            if reply.get("budget_stop"):
                return self.budget_stop(reply["reason"])
            self.turn += 1
            content = reply["content"].strip()
            if content:
                self.note(content, "model")
            turn = [{"role": "assistant", "content": reply["content"], "tool_calls": reply["tool_calls"]}] if content or reply["tool_calls"] else []
            if not reply["tool_calls"]:
                turn.append({"role": "user", "content": "No tool was called. Continue the work using the tools. " + self.stamp()})
            for call in reply["tool_calls"]:
                parts, done = self.execute(call)
                if done:
                    return
                turn.append({"role": "tool", "tool_call_id": call["id"], "content": parts + [text(self.stamp())]})
            recitation = self.recitation()
            if recitation:  # once per turn, at the end of the turn's last message
                last = turn[-1]
                if isinstance(last["content"], list):
                    last["content"].append(text(recitation))
                else:
                    last["content"] += "\n" + recitation
            self.turns.append(turn)
            self.prune_images()
            usage = reply.get("usage")
            tokens = usage["promptTokens"] + usage["cacheReadTokens"] + usage["cacheWriteTokens"] if usage else None
            if self.context == "clm":
                self.manage_context(sent, tokens, turn)
            elif tokens is not None and tokens > self.compact_tokens:
                self.compact()
        else:
            self.note("Ending the session automatically with %s remaining." % clock(self.left()))
        if self.job is not None:
            self.bash_end("killed because the session is ending")
        self.client.finish()

    def start_phase(self):
        """A reply carried the task phase's block: switch tools, deadline and finish rules, and append the task statement with
        the fresh observation to the latest turn's last message (kept in the summary message after a compaction)."""
        phase, self.client.phase = self.client.phase, None
        assert self.phase == "explore" and phase["name"] == "task", phase
        self.phase, self.budget = "task", float(phase["seconds"])
        self.deadline = min(self.now() + float(phase["remaining_wall_seconds"]), self.active_deadline)
        self.task = {**self.task, "actions": phase["actions"], "worlds": phase["worlds"]}
        self.retired = [tool["name"] for tool in self.tools]
        self.tools = tool_schemas(self.task, self.local)
        self.schemas = {tool["name"]: tool["parameters"] for tool in self.tools}
        self.retired = [name for name in self.retired if name not in self.schemas]
        shown = {key: value for key, value in phase.items() if key != "observation"}
        if minimal(self.task):
            shown = {key: controller_tools(phase[key]) if key == "actions" else phase[key] for key in MINIMAL_PHASE_BLOCK}
        self.phase_text = (PHASE_START_MINIMAL if minimal(self.task) else PHASE_START) + json.dumps(shown, indent=1)
        if not self.turns:
            self.turns.append([{"role": "user", "content": []}])
        last = self.turns[-1][-1]
        last["content"] = ([text(last["content"])] if isinstance(last["content"], str) else last["content"]) + [text(self.phase_text)] \
            + self.render({"observation": phase["observation"]}, "reference") + [text(self.stamp())]
        self.note("Task phase started with %s of wall time." % clock(self.left()))

    def ctx_size(self, messages):
        """(text characters, images) of messages, counting tool-call arguments as text."""
        chars = images = 0
        for message in messages:
            parts = [text(message["content"])] if isinstance(message["content"], str) else message["content"]
            chars += sum(len(part["text"]) for part in parts if part["type"] == "text")
            images += sum(part["type"] == "image_url" for part in parts)
            chars += sum(len(call["name"]) + len(call["arguments"]) for call in message.get("tool_calls") or [])
        return chars, images

    def ctx_estimate(self, messages=None):
        chars, images = self.ctx_size(self.messages() if messages is None else messages)
        return int(chars / self.ctx_ratio + IMAGE_TOKENS * images)

    def manage_context(self, sent, tokens, turn):
        """CLM: calibrate characters per token on the provider's count, nudge the model as its context grows, and roll back the
        newest turns when the next context would exceed the budget."""
        if tokens:
            chars, images = self.ctx_size(sent)
            self.ctx_ratio = min(8.0, max(1.0, chars / max(1, tokens - IMAGE_TOKENS * images)))
        self.ctx_tokens = self.ctx_estimate()
        budget, fraction = self.compact_tokens, self.ctx_tokens / self.compact_tokens
        self.ctx_nudged = {tier for tier in self.ctx_nudged if fraction >= tier}  # a tier fires once and re-arms below it
        outputs = [self.ctx_estimate([m]) for t in self.turns[-3:] for m in t if m["role"] == "tool"][-3:]
        headroom = budget - self.ctx_tokens
        if fraction >= .5 and headroom < max(.1 * budget, 2 * max(outputs or [0])):
            nudge = ("[context: about %d of %d tokens, %d left. Compact your context file in this turn and do nothing else. %s]"
                     % (self.ctx_tokens, budget, headroom, CLM_KEEP))
        else:
            fired = [tier for tier in (.25, .5, .75) if fraction >= tier and tier not in self.ctx_nudged]
            self.ctx_nudged.update(fired)
            nudge = {.25: "[context: about %d of %d tokens. No action needed.]",
                     .5: "[context: about %d of %d tokens. Finish the work in flight, then compact the context file once. " + CLM_KEEP + "]",
                     .75: "[context: about %d of %d tokens. Compact the context file soon. " + CLM_KEEP + "]"}[max(fired)] \
                % (self.ctx_tokens, budget) if fired else ""
        if nudge:
            last = turn[-1]
            if isinstance(last["content"], list):
                last["content"].append(text(nudge))
            else:
                last["content"] += "\n" + nudge
        if self.ctx_tokens > budget - CLM_RESERVE:
            self.rollback()

    def rollback(self):
        """CLM overflow: drop the newest turns until the context fits with a reserve, and list their commands in the protected notice."""
        dropped = []
        while self.turns and self.ctx_estimate() > self.compact_tokens - 2 * CLM_RESERVE:
            dropped = [call["name"] + " " + call["arguments"][:200] for m in self.turns.pop() for call in m.get("tool_calls") or []] + dropped
        self.ctx_rolled.append("rollback %d: %s" % (self.rollbacks + 1, "; ".join(dropped) or "(turns without tool calls)"))
        self.rollbacks += 1
        self.note("Context over its limit: rolled back the newest turns (%d tool calls); now about %d tokens." % (len(dropped), self.ctx_estimate()))
        if self.rollbacks > CLM_ROLLBACKS:
            self.note("Context rolled back %d times; ending the session." % self.rollbacks)
            self.deadline = self.now() + self.reserve  # the loop ends now and finishes the session

    def ctx_write(self):
        """CLM: mirror the editable context (every turn after the system prompt and the task message) to CLM_FILE."""
        messages = [message for turn in self.turns for message in turn]
        content = "".join("[[CTX_TURN %d role=%s]]\n%s\n" % (index, message["role"], self.ctx_body(message)) for index, message in enumerate(messages, 1))
        self.ctx_file.parent.mkdir(parents=True, exist_ok=True)
        self.ctx_file.write_text(content)
        self.ctx_written = (content, messages)

    @staticmethod
    def ctx_body(message):
        parts = [message["content"]] if isinstance(message["content"], str) else [p["text"] for p in message["content"] if p["type"] == "text"]
        calls = ["[tool call %s] %s" % (call["name"], call["arguments"]) for call in message.get("tool_calls") or []]
        return "\n".join(parts + calls)

    def ctx_read(self):
        """CLM: if the command changed CLM_FILE, rebuild the turns from it (role and text per surviving header; images stay with their
        turn); returns a note for the command's result."""
        content, before = self.ctx_written
        after = self.ctx_file.read_text() if self.ctx_file.is_file() else ""
        if after == content:
            return ""
        pieces = CLM_HEADER.split(after)
        rebuilt = [{"role": "user", "content": [text("[text outside any turn header]\n" + pieces[0].strip())]}] if pieces[0].strip() else []
        for number, role, body in zip(pieces[1::3], pieces[2::3], pieces[3::3]):
            body, index = body.strip("\n"), int(number) - 1
            if not body.strip():
                continue  # an emptied turn is dropped
            if role == "assistant":
                rebuilt.append({"role": "assistant", "content": body})
                continue
            old = before[index] if 0 <= index < len(before) and before[index]["role"] == role else None
            images = [part for part in old["content"] if part["type"] == "image_url"] if old and isinstance(old["content"], list) else []
            rebuilt.append({"role": "user", "content": [text(body if role != "tool" or body.startswith("[tool result]") else "[tool result]\n" + body)] + images})
        self.turns = [[message] for message in rebuilt]
        self.note("Context file edited: %d turns now (%d before), about %d tokens." % (len(rebuilt), len(before), self.ctx_estimate()))
        return "\n[context file changed: your context now holds %d turns (%d before), about %d of %d tokens]" % (
            len(rebuilt), len(before), self.ctx_estimate(), self.compact_tokens)

    def compact(self):
        reply = self.infer(self.messages() + [{"role": "user", "content": self.compact_text + " " + self.stamp()}])
        if reply.get("budget_stop"):
            return
        self.summary = reply["content"].strip() or "(No summary was produced; consult /workspace/NOTES.md.)"
        self.turns = self.turns[-self.keep_turns:]
        self.note("Context compacted; kept the latest %d turns and a model-written summary." % len(self.turns))

    def budget_stop(self, reason):
        self.note("Inference budget exhausted (%s); submitting any unsubmitted project changes, then finishing." % reason)
        if self.job is not None:
            self.bash_end("killed because the session is ending")
        digest = project_digest(self.project)
        if digest is not None and digest != self.submitted and "submit" in self.task["actions"]:
            try:
                self.client.submit(self.project)
            except (RuntimeError, ValueError, OSError) as exc:
                self.note("Final submission was rejected: %s" % str(exc)[:300])
        self.client.finish()

    def prune_images(self):
        images = [(turn, message, index) for turn in self.turns for message in turn if isinstance(message["content"], list)
                  for index, part in enumerate(message["content"]) if part["type"] == "image_url"]
        if len(images) > self.max_images:
            for _, message, index in images[:len(images) - self.max_images // 2]:
                message["content"][index] = text("[older image removed from context; use view_image on its saved file if needed]")

    def execute(self, call):
        if call["name"] not in self.schemas:  # e.g. a tool the task phase no longer offers
            return [text("ERROR: %s is not an available tool" % call["name"])], False
        name, schema = call["name"], self.schemas[call["name"]]
        try:
            args = json.loads(call["arguments"] or "{}")
        except ValueError:
            return [text("ERROR: arguments must be a JSON object")], False
        if not isinstance(args, dict) or set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
            return [text("ERROR: arguments must match the tool schema %s" % json.dumps(schema))], False
        if self.job is not None and name not in ("bash_resume", "bash_kill"):
            return [text("ERROR: a bash command is paused; call bash_resume or bash_kill before any other tool")], False
        try:
            if name == "bash" and self.bash_mode == "pausable":
                return [text(self.bash_start(args["command"], int(args.get("check_seconds", 300))))], False
            if name == "bash" and self.context == "clm":
                self.ctx_write()
                output = self.bash(args["command"], int(args.get("timeout_seconds", 300)))
                return [text(output + self.ctx_read())], False
            if name == "bash":
                return [text(self.bash(args["command"], int(args.get("timeout_seconds", 300))))], False
            if name == "bash_resume":
                return [text(self.bash_continue(int(args.get("check_seconds", 300))))], False
            if name == "bash_kill":
                if self.job is None:
                    raise ValueError("no bash command is paused")
                return [text(self.bash_end("killed by bash_kill after %d s of running time" % self.job["ran"]))], False
            if name == "view_image":
                return self.view_image(args["path"]), False
            if name == "finish":
                return self.finish()
            if name == "sam3d":
                return [text(self.sam3d(args))], False
            if name == "jepa_eval":
                return [text(self.jepa_eval())], False
            if self.jepa and name in SEQUENCE_OPS + ("sequence",) and name != "reset" and args.get("world") == "reference":
                return self.jepa_cycle(name, args), False
            if name == "sequence":
                return self.sequence(args), False
            if name == "ledger":
                return [text(self.ledger_edit(args))], False
            extra = []
            if name in ("load_reconstruction", "submit"):
                project = Path(args.get("project_dir", self.workspace / "project"))
                self.project = project
                if name == "submit":
                    digest = project_digest(project)
                    response = self.client.submit(project)
                    self.submissions, self.submitted = self.submissions + 1, digest
                    if "replay" in self.aids:
                        extra.append(text(self.replay_note(digest)))
                    if "skeptic" in self.aids:
                        extra.append(text(self.review(project)))
                else:
                    load = dict(entrypoint=args.get("entrypoint", "scene.xml"), camera=args.get("camera", "fixed"))
                    response = self.client.load_reconstruction(project, **load)
                    self.loaded = (project, load)
                    if "replay" in self.aids:
                        report, response = self.replay(project, load, response)
                        extra.append(text(report))
            else:
                response = self.client.request(name, **args)
                if name in SEQUENCE_OPS:
                    self.record(args.get("world", "reference"), name, args, response)
            return self.render(response, args.get("world", "reconstruction" if name == "load_reconstruction" else "reference")) + extra, False
        except (RuntimeError, ValueError, OSError) as exc:
            return [text("ERROR: %s" % exc)], False

    def jepa_obs_file(self, observation):
        """The world-model record of an observation: its non-image fields plus the paths of its images, saved under jepa/obs."""
        index = len(list((self.jepa_dir / "obs").glob("*.json"))) + 1
        record, images = {k: v for k, v in observation.items() if k not in IMAGE_KEYS and not k.endswith("_format")}, {}
        for key in IMAGE_KEYS:
            if isinstance(observation.get(key), str):
                path = self.jepa_dir / "obs" / ("%05d-%s.png" % (index, key))
                path.write_bytes(base64.b64decode(observation[key], validate=True))
                images[key] = str(path)
        record["images"] = images
        path = self.jepa_dir / "obs" / ("%05d.json" % index)
        path.write_text(json.dumps(record))
        return str(path)

    def jepa_run(self, argv, payload, timeout):
        """Run an agent or helper script on a JSON payload; returns (output, None) or (None, error text)."""
        io = self.jepa_dir / "io"
        (io / "in.json").write_text(json.dumps(payload))
        (io / "out.json").unlink(missing_ok=True)
        process = subprocess.Popen(argv + [str(io / "in.json"), str(io / "out.json")], cwd=self.workspace, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, "HOME": str(self.workspace), "MPLBACKEND": "Agg"})
        try:
            log = process.communicate(timeout=timeout)[0].decode(errors="replace")
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return None, "%s timed out after %d s" % (Path(argv[-1]).name, timeout)
        if process.returncode != 0 or not (io / "out.json").is_file():
            return None, "%s exited %d: %s" % (Path(argv[-1]).name, process.returncode, log[-1500:])
        try:
            return json.loads((io / "out.json").read_text()), None
        except ValueError as exc:
            return None, "%s wrote invalid JSON: %s" % (Path(argv[-1]).name, exc)

    def jepa_encode(self, files, timeout=JEPA_SECONDS):
        """States of the observation records in files, from the agent's encoder.py; (states, None) or (None, error)."""
        if not (self.jepa_dir / "encoder.py").is_file():
            return None, "/workspace/jepa/encoder.py does not exist"
        states, error = self.jepa_run([JEPA_PYTHON, str(self.jepa_dir / "encoder.py")], [json.loads(Path(f).read_text()) for f in files], timeout)
        if error is None and valid_states(states, len(files)):
            error = "encoder.py: " + valid_states(states, len(files))
        return (None, error) if error else (states, None)

    def jepa_world(self, episodes, timeout=JEPA_SECONDS):
        """Run the MuJoCo world-model helper on [{steps, marks, render, camera}]; (results, None) or (None, error)."""
        if not (self.jepa_dir / "state.py").is_file():
            return None, "/workspace/jepa/state.py does not exist"
        if self.loaded is None:
            return None, "no reconstruction has been loaded yet"
        (project, load) = self.loaded
        job = {"project": str(project), "entrypoint": load["entrypoint"], "config": dict(self.task["public_tool_config"], camera=load["camera"]),
               "state_py": str(self.jepa_dir / "state.py"), "render_dir": str(self.jepa_dir / "renders"), "episodes": episodes}
        return self.jepa_run([JEPA_PYTHON, str(self.jepa_dir / "mjcf_world.py")], job, timeout)

    def jepa_predict(self, transitions, timeout=JEPA_SECONDS):
        """Predicted after-states of transitions [{before, action, episode, end}] by the world model; (states or None each, error)."""
        if self.jepa == "code":
            if not (self.jepa_dir / "dynamics.py").is_file():
                return [None] * len(transitions), "/workspace/jepa/dynamics.py does not exist"
            states, error = self.jepa_run([JEPA_PYTHON, str(self.jepa_dir / "dynamics.py")],
                                          [{"state": t["before"], "action": t["action"]} for t in transitions], timeout)
            if error is None and valid_states(states, len(transitions)):
                error = "dynamics.py: " + valid_states(states, len(transitions))
            return ([None] * len(transitions), error) if error else (states, None)
        by_episode = {}
        for t in transitions:
            by_episode.setdefault(t["episode"], []).append(t["end"])
        episodes = [next(e for e in self.episodes if e["id"] == number) for number in by_episode]
        results, error = self.jepa_world([{"steps": [dict(s["args"], op=s["op"]) for s in e["steps"]], "marks": by_episode[e["id"]],
                                           "camera": e["camera"]} for e in episodes], timeout)
        if error:
            return [None] * len(transitions), error
        lookup = {(e["id"], int(k)): v for e, r in zip(episodes, results) for k, v in r["states"].items()}
        problems = [r["error"] for r in results if r["error"]]
        states = [lookup.get((t["episode"], t["end"])) for t in transitions]
        invalid = [s for s in states if s is not None and valid_states([s], 1)]
        return [s if s is not None and not valid_states([s], 1) else None for s in states], \
            "; ".join(problems + (["get_state: " + valid_states(invalid[:1], 1)] if invalid else [])) or None

    def jepa_cycle(self, name, args):
        """One world-model cycle around a reference-world action: encode before, act, encode after, predict, record, report."""
        if self.ref_obs_file is None:
            self.ref_obs_file = self.jepa_obs_file(self.ref_obs)
        before_file = self.ref_obs_file
        before, error = self.jepa_encode([before_file])
        if error:
            return [text("ERROR: world-model cycle: the action was not executed because the encoder failed on the current observation "
                         "(%s): %s" % (before_file, error))]
        episode, start = self.episodes[-1], len(self.episodes[-1]["steps"])
        parts = self.sequence(args) if name == "sequence" else self.act(name, args)
        if len(episode["steps"]) == start or self.episodes[-1] is not episode:
            return parts + [text("World-model cycle: no transition was recorded (the action did not execute, or it included a reset).")]
        steps = episode["steps"][start:]
        action = {"op": "sequence", "steps": [dict(s["args"], op=s["op"]) for s in steps]} if name == "sequence" else dict(steps[0]["args"], op=name)
        self.ref_obs_file = after_file = self.jepa_obs_file(self.ref_obs)
        after, error = self.jepa_encode([after_file])
        transition = {"cycle": len(self.transitions) + 1, "episode": episode["id"], "end": len(episode["steps"]), "action": action,
                      "before_obs": before_file, "after_obs": after_file, "before": before[0], "after": after[0] if after else None}
        lines = ["World-model cycle %d (episode %d): before: %s" % (transition["cycle"], episode["id"], state_text(before[0]))]
        if error:
            lines.append("The encoder failed on the new observation (%s): %s" % (after_file, error))
        else:
            lines.append("after (encoded): %s" % state_text(after[0]))
            predicted, problem = self.jepa_predict([transition])
            transition["predicted"] = predicted[0]
            if predicted[0] is None:
                lines.append("No prediction: %s" % problem)
            else:
                common = sorted(predicted[0].keys() & after[0].keys())
                lines.append("predicted: %s" % state_text(predicted[0]))
                lines.append("predicted - encoded: %s%s" % (", ".join("%s %+.4g %s" % (k, predicted[0][k][0] - after[0][k][0], after[0][k][1]) for k in common[:24]),
                                                           "" if common else "no common variables"))
        self.transitions.append(transition)
        with open(self.jepa_dir / "transitions.jsonl", "a") as handle:
            handle.write(json.dumps(transition) + "\n")
        return parts + [text("\n".join(lines))]

    def act(self, name, args):
        """A physical controller action, recorded and rendered (the generic controller path of execute)."""
        response = self.client.request(name, **args)
        self.record(args.get("world", "reference"), name, args, response)
        return self.render(response, args.get("world", "reference"))

    def jepa_eval(self):
        """Re-score every recorded transition with the current encoder and world model, and check the encoder on own renders."""
        if not self.transitions:
            return "No reference-world transition has been recorded yet."
        files = sorted({t["before_obs"] for t in self.transitions} | {t["after_obs"] for t in self.transitions})
        states, error = self.jepa_encode(files, 5 * JEPA_SECONDS)
        if error:
            return "jepa_eval: the encoder failed: %s" % error
        encoded = dict(zip(files, states))
        rescored = [dict(t, before=encoded[t["before_obs"]], after=encoded[t["after_obs"]]) for t in self.transitions]
        predicted, problem = self.jepa_predict(rescored, 5 * JEPA_SECONDS)
        errors = {}
        for t, p in zip(rescored, predicted):
            for k in (p.keys() & t["after"].keys()) if p else ():
                errors.setdefault(k, []).append(p[k][0] - t["after"][k][0])
        units = {k: v[1] for s in states for k, v in s.items()}
        values = {}
        for s in states:
            for k, v in s.items():
                values.setdefault(k, []).append(v[0])
        spread = {k: (max(v) - min(v)) for k, v in values.items()}
        lines = ["jepa_eval: %d transitions, %d observations re-encoded; %d transitions predicted%s." % (
            len(rescored), len(files), sum(p is not None for p in predicted), "" if not problem else " (" + problem[:400] + ")")]
        lines += ["  %s: rms error %.4g %s over %d transitions (range of the encoded values %.4g)" % (k, (sum(e * e for e in v) / len(v)) ** .5,
                  units.get(k, ""), len(v), spread.get(k, 0.)) for k, v in sorted(errors.items())]
        ground = self.jepa_ground()
        return "\n".join(lines + [ground])

    def jepa_ground(self):
        """The encoder against observations rendered from the agent's own model at states get_state reports (up to 12 points)."""
        if not (self.jepa_dir / "state.py").is_file() or self.loaded is None:
            return "Encoder check against your own model: skipped (needs /workspace/jepa/state.py and a loaded reconstruction)."
        marks = [(t["episode"], t["end"]) for t in self.transitions][-12:]
        episodes = sorted({e for e, _ in marks})
        chosen = [next(e for e in self.episodes if e["id"] == number) for number in episodes]
        results, error = self.jepa_world([{"steps": [dict(s["args"], op=s["op"]) for s in e["steps"]], "marks": [], "camera": e["camera"],
                                           "render": [end for number, end in marks if number == e["id"]]} for e in chosen], 5 * JEPA_SECONDS)
        if error:
            return "Encoder check against your own model failed: %s" % error
        truths, files = [], []
        for result in results:
            for index, record in result["renders"].items():
                path = self.jepa_dir / "renders" / ("render-%d-%s.json" % (len(files), index))
                path.write_text(json.dumps(record))
                files.append(str(path))
                truths.append(result["states"][index])
        if not files:
            return "Encoder check against your own model: no rendered observation (%s)." % "; ".join(r["error"] for r in results if r["error"])
        states, error = self.jepa_encode(files, 5 * JEPA_SECONDS)
        if error:
            return "Encoder check against your own model: the encoder failed on rendered observations: %s" % error
        errors = {}
        for truth, state in zip(truths, states):
            for k in truth.keys() & state.keys():
                errors.setdefault(k, []).append(state[k][0] - truth[k][0])
        return "Encoder check against your own model (%d rendered observations at known states; encoded minus get_state):\n%s" % (
            len(files), "\n".join("  %s: rms %.4g over %d" % (k, (sum(e * e for e in v) / len(v)) ** .5, len(v)) for k, v in sorted(errors.items()))
            or "  no common variables between get_state and the encoder")

    def finish(self):
        left = self.left()
        if self.phase == "explore":
            return [text("finish was not executed: the task phase has not begun yet. Call begin_task to start it.")], False
        if self.submissions == 0 and self.phase is None:
            return [text("finish was not executed: no reconstruction has been submitted, and only submitted reconstructions are evaluated.")], False
        unresolved = [entry for entry in self.ledger["anomaly"] if entry["status"] == "open"]
        if "ledger" in self.aids and unresolved:
            self.note("Refused finish: %d open ledger anomalies." % len(unresolved))
            return [text("finish was not executed: these ledger anomalies are still open: %s. Resolve each one, or mark it unresolvable "
                         "with the reason, before finishing." % "; ".join("%s %s" % (e["id"], e["text"][:200]) for e in unresolved))], False
        if left > max(900, .1 * self.budget) and self.intercepted in (None, self.turn):
            self.intercepted = self.turn
            self.note("Intercepted an early finish request with %s remaining." % clock(left))
            return [text(self.guard % clock(left))] + ([text(self.review(self.project))] if "skeptic" in self.aids else []), False
        self.note("Model ended the session with %s remaining." % clock(left))
        self.client.finish()
        return [], True

    def ticks(self, op, args):
        return args["ticks"] if isinstance(args.get("ticks"), int) else self.default_ticks if op in ("move", "hand_target", "arm_target") else 0

    def record(self, world, op, args, response):
        """Log a physical action that the controller executed (for the replay, coverage and skeptic aids and the world-model protocol)."""
        if not (self.aids & {"replay", "coverage", "skeptic"} or self.jepa):
            return
        args = {key: value for key, value in args.items() if key != "world"}
        if world == "reference" and isinstance(response.get("observation"), dict):
            self.ref_obs, self.ref_obs_file = response["observation"], None  # the latest reference observation, with its images
        if op == "camera":
            self.camera_pose[world] = {"pos": args["pos"], "lookat": args["lookat"]}
        if world != "reference":
            return
        if op == "reset":
            self.episodes.append({"id": len(self.episodes) + 1, "start": self.now() - self.started, "camera": self.camera_pose.get("reference"),
                                  "steps": [], "ticks": 0, "depth": None})
            return
        observation = response.get("observation") or {}
        episode = self.episodes[-1]
        episode["steps"].append({"op": op, "args": args, "observed": numeric_fields(observation)})
        episode["ticks"] += self.ticks(op, args)
        if isinstance(observation.get("depth"), str):
            episode["depth"] = observation["depth"]

    def recitation(self):
        return "\n".join(([self.ledger_summary()] if "ledger" in self.aids else []) + ([self.coverage()] if "coverage" in self.aids else []))

    def ledger_edit(self, args):
        kind, entries = args["kind"], self.ledger[args["kind"]]
        if "id" not in args:
            if not args.get("text"):
                raise ValueError("a new ledger entry needs text")
            entries.append({"id": ("H" if kind == "hypothesis" else "A") + str(len(entries) + 1), "text": args["text"],
                            "status": args.get("status", "open"), "evidence": args.get("evidence", ""), "since": self.now() - self.started})
        else:
            matches = [entry for entry in entries if entry["id"] == args["id"]]
            if not matches:
                raise ValueError("no %s has id %s" % (kind, args["id"]))
            if args.get("status", matches[0]["status"]) != matches[0]["status"]:
                matches[0]["since"] = self.now() - self.started
            matches[0].update({key: args[key] for key in ("text", "status", "evidence") if key in args})
        (self.workspace / "LEDGER.json").write_text(json.dumps(self.ledger, indent=1))
        return json.dumps(self.ledger, separators=(",", ":"))

    def ledger_summary(self):
        hypotheses, anomalies = self.ledger["hypothesis"], self.ledger["anomaly"]
        if not hypotheses and not anomalies:
            return "Ledger: empty (no hypotheses or anomalies recorded yet)."
        elapsed = self.now() - self.started
        live = ["%s [%s] %s" % (e["id"], e["status"], e["text"][:100]) for e in hypotheses if e["status"] in ("open", "supported")]
        unresolved = ["%s (open %d min) %s" % (e["id"], (elapsed - e["since"]) // 60, e["text"][:100]) for e in anomalies if e["status"] == "open"]
        refuted = sum(e["status"] == "refuted" for e in hypotheses)
        return ("Ledger: live hypotheses: %s; %d refuted. Open anomalies: %s." % ("; ".join(live) or "none", refuted, "; ".join(unresolved) or "none"))[:1500]

    def coverage(self):
        episodes = [episode for episode in self.episodes if episode["steps"]]
        if not episodes:
            return "Reference-world coverage: no physical action has been run in the reference world yet."
        step_seconds = float(self.task.get("seconds_per_tick") or 0)
        counts, low, high, fastest, rotations, waits, targets, views = {}, [float("inf")] * 3, [-float("inf")] * 3, 0.0, 0, [], {}, set()
        signatures = [json.dumps([(step["op"], step["args"]) for step in episode["steps"]], sort_keys=True) for episode in episodes]
        for episode in episodes:
            held = {}
            for step in episode["steps"]:
                op, args = step["op"], step["args"]
                counts[op] = counts.get(op, 0) + 1
                if op == "grasp":
                    held[args.get("grasp_index", 0)] = [0.0, 0.0, 0.0]
                elif op == "move":
                    total = held.setdefault(args.get("grasp_index", 0), [0.0, 0.0, 0.0])
                    for axis in range(3):
                        total[axis] += args["displacement"][axis]
                        low[axis], high[axis] = min(low[axis], total[axis]), max(high[axis], total[axis])
                    span = self.ticks(op, args) * step_seconds
                    fastest = max(fastest, sum(d * d for d in args["displacement"]) ** .5 / span if span else 0.0)
                    rotations += bool(args.get("rotation"))
                elif op in ("observe", "release") and args.get("ticks"):
                    waits.append(args["ticks"] * step_seconds)
                elif op in ("hand_target", "arm_target"):
                    values = args["actuator_targets" if op == "hand_target" else "joint_targets"]
                    lows, highs = targets.setdefault(op, (list(values), list(values)))
                    targets[op] = ([min(a, b) for a, b in zip(lows, values)], [max(a, b) for a, b in zip(highs, values)])
                elif op == "camera":
                    views.add(json.dumps(args, sort_keys=True))
        lines = ["Reference-world coverage: %d episodes (longest %.1f s simulated), %d exact repeats of an earlier episode; actions %s."
                 % (len(episodes), max(e["ticks"] for e in episodes) * step_seconds, len(signatures) - len(set(signatures)),
                    ", ".join("%s %d" % item for item in sorted(counts.items())))]
        if counts.get("move"):
            lines.append("Grasp-point displacement since its grasp, per axis (m): %s; fastest move %.3f m/s; %d moves with rotation."
                         % (", ".join("%s [%.3f, %.3f]" % ("xyz"[i], low[i], high[i]) for i in range(3) if low[i] <= high[i]), fastest, rotations))
        if waits:
            lines.append("%d observe/release waits, longest %.2f s." % (len(waits), max(waits)))
        for op, (lows, highs) in sorted(targets.items()):
            lines.append("%s target ranges per index: %s." % (op, " ".join("%.2f..%.2f" % pair for pair in zip(lows, highs))))
        if views:
            lines.append("%d distinct camera poses." % len(views))
        return "\n".join(lines)

    def replay(self, project, load, response):
        """Replay recent reference episodes against the just-loaded candidate; returns (report, response to show)."""
        if self.left() - self.reserve < 900:
            return "Replay skipped: less than 15 minutes of wall time remain.", response
        chosen, total = [], 0
        for episode in reversed(self.episodes):
            if len(chosen) == REPLAY_EPISODES or (chosen and total + episode["ticks"] > REPLAY_TICKS):
                break
            if any(step["op"] not in ("camera", "observe") for step in episode["steps"]):
                chosen.append(episode)
                total += episode["ticks"]
        if not chosen:
            return "Replay: no reference episode with a physical action has been recorded yet.", response
        # Replays run in a local copy of the reconstruction world inside the sandbox (the simulation code and public settings
        # the reconstruction world uses, as tools/local_controller does): no controller action, tick or researcher evaluation.
        from sim2sim.candidate_worker import public_observation
        from sim2sim.simulation import Simulation
        config = dict(self.task["public_tool_config"], camera=load["camera"], rgb=False)  # rgb is never compared
        self.loads += 1
        started, lines, scores, step_seconds = time.monotonic(), [], {}, float(self.task.get("seconds_per_tick") or 0)
        for episode in reversed(chosen):
            if time.monotonic() - started > REPLAY_SECONDS:
                lines.append("episode %d: not replayed (replay time limit reached)" % episode["id"])
                continue
            world = Simulation(Path(project) / load["entrypoint"], config)
            observed, used, stop, last = [], 0, None, {}
            try:
                if episode["camera"]:  # the reference camera pose when the episode began (camera poses persist across resets)
                    world.action({"op": "camera", **episode["camera"]})
                for index, step in enumerate(episode["steps"]):
                    if time.monotonic() - started > REPLAY_SECONDS or used >= REPLAY_TICKS:
                        stop = "replay limit reached"
                        break
                    try:
                        last = public_observation(world.action(dict(step["args"], op=step["op"])), config)
                    except (ValueError, RuntimeError) as exc:
                        stop = "step %d (%s) was rejected: %s" % (index, step["op"], str(exc)[:150])
                        break
                    observed.append(numeric_fields(last))
                    used += self.ticks(step["op"], step["args"])
            finally:
                world.close()
            channels, first = compare_episode([step["observed"] for step in episode["steps"][:len(observed)]], observed)
            relative = {channel: min(mean / (scale + 1e-9), 10.0) for channel, (mean, peak, scale) in channels.items()}
            parts = ["%s mean |d| %.4g, max %.4g (reference max %.4g)" % (channel, *channels[channel])
                     for channel in sorted(relative, key=relative.get, reverse=True)[:3]]
            if stop is None and episode["depth"] and isinstance(last.get("depth"), str):
                ref, cand = depth_mm(episode["depth"]), depth_mm(last["depth"])
                valid = (ref > 0) & (cand > 0)
                if valid.any():
                    gap = float(abs(ref - cand)[valid].mean())
                    relative["depth_end"] = min(gap / float(sorted(ref[valid].ravel())[valid.sum() // 2]), 10.0)
                    parts.append("final depth mean |d| %.1f mm on %.0f%% of pixels (valid in only one image: %.0f%%)"
                                 % (gap, 100 * valid.mean(), 100 * ((ref > 0) != (cand > 0)).mean()))
            if stop is None and relative:
                scores[episode["id"]] = sum(relative.values()) / len(relative)
            lines.append("episode %d (from %s, %d/%d actions, %.1f s simulated): %s; %s%s" % (
                episode["id"], clock(episode["start"]), len(observed), len(episode["steps"]), used * step_seconds, "; ".join(parts) or "no comparable channel",
                "first divergence at step %d (%s)" % (first, episode["steps"][first]["op"]) if first is not None else "no divergence above 10% of the reference range",
                "; stopped: " + stop if stop else ""))
        self.replays[self.loads] = {"digest": project_digest(project), "scores": scores}
        summary = "mean relative residual %.4g over %d complete episodes" % (sum(scores.values()) / len(scores), len(scores)) if scores else "no complete episode"
        lines.insert(0, "Replay #%d of %d recorded reference episodes against this candidate (%s; %.0f s), run in a local copy of the "
                     "reconstruction world; the controller's reconstruction world is untouched." % (self.loads, len(chosen), summary, time.monotonic() - started))
        earlier = [(sum(r["scores"][e] for e in common) / len(common), load, common) for load, r in self.replays.items() if load != self.loads
                   for common in [sorted(r["scores"].keys() & scores.keys())] if common]
        if earlier:
            best, load, common = min(earlier)
            now = sum(scores[e] for e in common) / len(common)
            worse = [e for e in common if scores[e] > 1.1 * self.replays[load]["scores"][e]]
            lines.append("Against your best earlier candidate on the same episodes (replay #%d): %.4g now vs %.4g then; worse by more than 10%% on "
                         "episodes %s." % (load, now, best, ", ".join(map(str, worse)) or "none"))
        return "\n".join(lines), response

    def replay_note(self, digest):
        matches = [(load, r) for load, r in self.replays.items() if r["digest"] == digest]
        if not matches:
            return "Replay: this submitted project was never replayed (load it with load_reconstruction to see its replay table)."
        load, r = matches[-1]
        return "Replay: this submitted project is the candidate of replay #%d (%s)." % (load, "mean relative residual %.4g over %d complete episodes" % (
            sum(r["scores"].values()) / len(r["scores"]), len(r["scores"])) if r["scores"] else "no complete episode")

    def review(self, project):
        """One fresh-context reviewer call on the task, the project files and the reference action list (the skeptic aid)."""
        files, room = [], 60000
        for path in sorted(p for p in Path(project).rglob("*") if p.is_file() and p.suffix.lower() in (".xml", ".txt", ".json")):
            content = path.read_text(errors="replace")[:room]
            files.append("--- %s ---\n%s" % (path.relative_to(project), content))
            room -= len(content)
            if room <= 0:
                break
        actions = "\n".join("episode %d (from %s): %s" % (e["id"], clock(e["start"]), "; ".join(
            json.dumps({"op": s["op"], **short(s["args"])}, separators=(",", ":")) for s in e["steps"])) for e in self.episodes if e["steps"])
        if len(actions) > 40000:
            actions = "[earlier actions omitted]\n" + actions[-40000:]
        reply = self.infer([{"role": "system", "content": SKEPTIC}, {"role": "user", "content": [
            self.task_message["content"][0], text("Submitted project files:\n" + ("\n".join(files) or "(none)")),
            text("Physical actions run in the reference world, by episode (an episode starts at the session start or a reset):\n" + (actions or "(none)"))]}],
            tools=False)
        if reply.get("budget_stop"):
            return "Independent review unavailable: the inference budget is exhausted."
        review = reply["content"].strip() or "(the reviewer returned no text)"
        self.note("Skeptic review: " + review)
        return "Independent review (a fresh context that saw only the task, your project files and your reference-world action list):\n" + review

    def save_images(self, observation, world):
        """Move every image of observation into a file; return [(key, path)]."""
        saved = []
        for key in IMAGE_KEYS:
            if isinstance(observation.get(key), str):
                self.images += 1
                path = self.observations / ("%05d-%s-%s.png" % (self.images, world, key))
                path.write_bytes(base64.b64decode(observation.pop(key), validate=True))
                self.saved.append(path)
                saved.append((key, path))
        for path in self.saved[:-self.keep_image_files]:
            path.unlink()
        self.saved = self.saved[-self.keep_image_files:]
        return saved

    def render(self, response, world):
        response = dict(response)
        observation = dict(response.pop("observation", None) or {})
        saved = self.save_images(observation, world)
        parts = [part for key, path in saved if key.endswith("rgb") for part in
                 (text("%s image (%s):" % (key, path)), {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}})]
        if "frames" in response:  # real-time frame batches: files only, never inline images
            response["frames"] = [dict(frame, saved_images=[str(path) for _, path in self.save_images(frame, world)]) for frame in map(dict, response["frames"])]
        if observation:
            response["observation"] = observation
        if saved:
            response["saved_images"] = [str(path) for _, path in saved]
        return [text(json.dumps(response, separators=(",", ":")))] + parts

    def channel(self):
        """The controller channel for one bash command when the task offers it (task code_channel), else None."""
        return ControllerChannel(self) if "code_channel" in self.task else None

    def bash(self, command, timeout):
        timeout = max(1, min(timeout, 1800, int(self.left() - self.reserve)))
        channel = self.channel()
        try:
            if channel:
                channel.serve(True)
            return self.run_bash(command, timeout)
        finally:
            if channel:
                channel.close()

    def run_bash(self, command, timeout):
        with tempfile.TemporaryFile() as output:
            process = subprocess.Popen(["bash", "-c", command], cwd=self.workspace, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True,
                                       env={**os.environ, "HOME": str(self.workspace), "MPLBACKEND": "Agg"})
            try:
                status = "exit code %d" % process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                status = "killed after the %d s timeout" % timeout
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            body, _ = read_output(output, 0, self.output_chars)
        return "%s\n%s" % (status, body)

    def bash_start(self, command, check):
        output = tempfile.TemporaryFile()
        process = subprocess.Popen(["bash", "-c", command], cwd=self.workspace, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, "HOME": str(self.workspace), "MPLBACKEND": "Agg"})
        self.job = {"process": process, "output": output, "shown": 0, "ran": 0., "channel": self.channel()}
        return self.bash_continue(check)

    def bash_continue(self, check):
        """Run the current command until it exits or check more seconds of running time pass, then pause its process tree.
        Only the session deadline (less the reserve) ends a command without the agent's choice."""
        job = self.job
        if job is None:
            raise ValueError("no bash command is paused")
        signal_tree(signal.SIGCONT)
        if job["channel"]:
            job["channel"].serve(True)
        limit, started = int(self.left() - self.reserve), time.monotonic()
        try:
            status = "exit code %d" % job["process"].wait(timeout=max(1, min(check, limit)))
        except subprocess.TimeoutExpired:
            job["ran"] += time.monotonic() - started
            if check >= limit:
                return self.bash_end("killed because the session is ending")
            if job["channel"]:
                job["channel"].serve(False)  # waits for a request in flight, so the harness never shares the client
            signal_tree(signal.SIGSTOP)
            body, job["shown"] = read_output(job["output"], job["shown"], self.output_chars)
            return ("paused after %d s of running time; it uses no compute until you call bash_resume to continue it or bash_kill "
                    "to stop it. Output since the last report:\n%s" % (job["ran"], body))
        job["ran"] += time.monotonic() - started
        return self.bash_end(status)

    def bash_end(self, status):
        """Kill everything the command started (including detached processes), reap it, and report its remaining output."""
        job, self.job = self.job, None
        signal_tree(signal.SIGKILL)
        if job["channel"]:
            job["channel"].close()
        job["process"].wait()
        reap()
        body, _ = read_output(job["output"], job["shown"], self.output_chars)
        job["output"].close()
        return "%s\n%s" % (status, body)

    def sam3d(self, args):
        result = self.client.sam3d(Path(args["image"]).read_bytes(), Path(args["mask"]).read_bytes(), args.get("seed", 0))
        folder = self.workspace / "sam3d"
        folder.mkdir(exist_ok=True)
        path = folder / ("%03d-mesh.ply" % (len(list(folder.glob("*-mesh.ply"))) + 1))
        path.write_bytes(base64.b64decode(result.pop("mesh_ply_b64"), validate=True))
        return json.dumps({"mesh_ply": str(path), **result}, separators=(",", ":"))

    def sequence(self, args):
        """Run an agent-written JSON list of physical actions back to back in one world as ordinary controller requests."""
        steps = json.loads(Path(args["steps_file"]).read_text())
        world = "reference" if one_world(self.task) else args["world"]
        allowed = [op for op in SEQUENCE_OPS if op in self.task["actions"]]
        if not (isinstance(steps, list) and 1 <= len(steps) <= SEQUENCE_STEPS
                and all(isinstance(step, dict) and step.get("op") in allowed and "world" not in step for step in steps)):
            raise ValueError("steps_file must hold a JSON array of 1 to %d action objects with op in %s and no world field" % (SEQUENCE_STEPS, allowed))
        folder = self.workspace / "sequences"
        folder.mkdir(exist_ok=True)
        path = folder / ("%04d.json" % (len(list(folder.glob("*.json"))) + 1))
        records, response, error = [], None, None
        for index, step in enumerate(steps):
            try:
                response = self.client.request(step["op"], world=world, **{k: v for k, v in step.items() if k != "op"})
            except (RuntimeError, ValueError) as exc:  # ValueError: a non-finite value the client refuses to send
                error = "step %d (%s) was rejected: %s" % (index, step["op"], exc)
                break
            self.record(world, step["op"], {k: v for k, v in step.items() if k != "op"}, response)
            observation = {k: v for k, v in response["observation"].items() if k not in IMAGE_KEYS and not k.endswith(("_format", "calibration"))}
            records.append({"step": index, "op": step["op"], "observation": observation})
        path.write_text(json.dumps(records, separators=(",", ":")))
        summary = text("Ran %d of %d steps in the %s world; each step's non-image observation fields are saved in %s.%s"
                       % (len(records), len(steps), world, path, " Stopped: " + error if error else ""))
        if response is None or args.get("images", "last") == "none":
            return [summary]
        return [summary] + self.render(response, world)

    def view_image(self, path):
        data = Path(path).read_bytes()
        kind = "png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "jpeg" if data.startswith(b"\xff\xd8\xff") else None
        if kind is None or len(data) > 2 * 1024 * 1024:
            raise ValueError("view_image supports PNG or JPEG files up to 2 MiB")
        return [text("Image %s:" % path), {"type": "image_url", "image_url": {"url": "data:image/%s;base64,%s" % (kind, base64.b64encode(data).decode())}}]


def main(argv=None, client=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compact-tokens", type=int, default=100000, help="compact history when prompt tokens exceed this")
    parser.add_argument("--keep-turns", type=int, default=8, help="recent turns kept verbatim after compaction")
    parser.add_argument("--max-images", type=int, default=12, help="images kept in context before older ones are dropped")
    parser.add_argument("--reserve-seconds", type=int, default=360, help="end the session when this much wall time remains")
    parser.add_argument("--output-chars", type=int, default=16000, help="bash output returned to the model")
    parser.add_argument("--keep-image-files", type=int, default=400, help="saved observation images retained in /workspace")
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--bash-mode", choices=("timeout", "pausable"), default="timeout",
                        help="timeout: each bash command ends after timeout_seconds (at most 1800); pausable: no time limit, the "
                             "command's processes are paused between check-ins and while any other tool or model call runs")
    for aid in AIDS:
        parser.add_argument("--" + aid, action="store_true", help="optional harness aid: " + AIDS[aid][2:120] + "...")
    parser.add_argument("--context", choices=("summary", "clm"), default="summary",
                        help="summary: compact into a model-written summary at --compact-tokens; clm: the model edits its own context "
                             "(Context Language Models, zero-shot) within a --compact-tokens budget")
    parser.add_argument("--jepa", choices=("code", "mjcf"), default=None,
                        help="world-model protocol: encode before and after every reference-world action and predict the after-state with "
                             "the agent's dynamics.py (code) or its MuJoCo project (mjcf)")
    args = parser.parse_args(argv)
    assert args.compact_tokens > 0 and args.keep_turns > 0 and args.max_images > 1 and args.reserve_seconds > 0 and args.keep_image_files > 0
    check_boundary()
    Agent(client or Client(), workspace=args.workspace, compact_tokens=args.compact_tokens, keep_turns=args.keep_turns,
          max_images=args.max_images, reserve_seconds=args.reserve_seconds, output_chars=args.output_chars,
          keep_image_files=args.keep_image_files, bash_mode=args.bash_mode, aids=[aid for aid in AIDS if getattr(args, aid)],
          context=args.context, jepa=args.jepa).run()


if __name__ == "__main__":
    main()
