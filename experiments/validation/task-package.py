"""Researcher-only task packages, skills (minimal prompt) vs world model, three seeds each:
- throw: wave 37 skills vs wave 36 world model, 114 mm basket;
- bricks: wave 39 toy bricks;
- dough: wave 40 sticky dough.

usage (compute node): .venv/bin/python experiments/validation/task-package.py LEVEL OUT_DIR, where LEVEL is throw, bricks or dough.
It writes OUT_DIR/{index.html, chat.html, chat-view.js, names.js, style.css, figs/*.png, videos/<run>.mp4, runs/<run>/{chat.js, img/}}
and OUT_DIR.zip.

Recorded artifacts only:
- each run's verified audit:
  - the task-phase start;
  - every recorded world state;
  - every action's payload, to pair each real command with the reconstruction rehearsal of the identical command;
  - the reconstruction archives it loaded (inspector.recorded_versions);
- the run-clock traces and full conversations extracted for the reports (report-scan-audit.py, report-chat-extract.py);
- the task outcomes:
  - python -m sim2sim.throw;
  - python -m sim2sim.bricks and python -m sim2sim.dough, whose correct_over_time and iou_over_time give the progress lines.

Videos are rendered from the recorded states with one wide camera per level, through render_worker, which only sets positions:
nothing is stepped. The agent's own models are parsed only inside those limited workers. The videos play the task phase in scene
time at FPS frames per scene second; the agent's thinking between actions is cut and shown on the run clock in the header."""
import base64
import html
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim2sim.audit import STATE_EVENTS, read_audit
from sim2sim.devrunner import native_process, stop_native
from sim2sim.inspector import _Session, recorded_versions
from sim2sim.render_worker import KEYS

ROOT = Path(__file__).resolve().parents[2]
MAIN = (ROOT / subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], text=True).strip()).resolve().parent
_spec = importlib.util.spec_from_file_location("bld", ROOT / "experiments/validation/build-results-report.py")
BLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BLD)

ROOTS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments"), Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments"),
         MAIN / "experiments"]
REPORTS, VAL = MAIN / "experiments/reports", MAIN / "experiments/validation"
TRACES = [REPORTS / "report-work-20261129-time/traces", REPORTS / "report-work-20261130-latest/traces"]
CHATS = [REPORTS / "report-work-20261129-newest/chat", REPORTS / "report-work-20261130-latest/chat"]
STYLE = REPORTS / "results-latest-20261130/style.css"
COLORS = {"model": "#1d3557", "skills": "#e9a400"}
TIME_COLORS = dict(zip([k for k, _, _ in BLD.TIME], ["#6250d6", "#2a78d6", "#1baf7a", "#eb6834", "#e87ba4", "#008300", "#8b9298"]))  # report.js
LS = {1: "-", 2: "--", 3: ":"}
FPS, W, H, TASK_LIMIT_MIN = 30, 640, 480, 90
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONT, BOLD = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 19), ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 19)


def find(sub, run):
    (hit,) = [r / sub / run for r in ROOTS if (r / sub / run).is_dir()]
    return hit


# ---------- level-specific outcomes: bar values, progress line, video status ----------
def throw_fields(r):
    o, ref = r["o"], r["ref"]
    assert o["trigger"] == "begin_task" and o["throws_attempted"] == 10 and abs(ref[0]["time"] - o["task_start_time_s"]) < 1e-6, o
    times = [s["time"] - o["task_start_time_s"] for s in ref]
    clock = lambda x: ref[bisect_left(times, x - 1e-9)]["wall"]  # first recorded state at or after scene time x
    throws = [dict(t, clock=clock(t["time_s"] - o["task_start_time_s"]), at=t["time_s"] - o["task_start_time_s"]) for t in o["throws"]]
    assert sum(t["outcome"] == "basket" for t in throws) == o["in_basket"]
    n, marks = 0, []
    for t in throws:
        n += t["outcome"] == "basket"
        marks.append(((t["clock"] - r["started"]) / 60, n, t["outcome"] == "basket"))
    hits = [m for m in marks if m[2]]
    r.update(bars=[o["in_basket"], o["throws_to_first_hit"], r["task_min"]], marks=marks,
             line=([0] + [m[0] for m in hits] + [r["task_min"]], list(range(len(hits) + 1)) + [len(hits)]),
             cells=[f"{o['in_basket']}/10", str(o["throws_to_first_hit"])])

    def status(s):
        done = [t for t in throws if t["at"] <= s["time"] - o["task_start_time_s"] + 1e-9]
        flash = None
        if done and s["time"] - o["task_start_time_s"] - done[-1]["at"] < 1.5:
            hit = done[-1]["outcome"] == "basket"
            flash = (f"{done[-1]['ball']}: {'IN BASKET' if hit else done[-1]['outcome']}", (80, 220, 110) if hit else (240, 90, 80))
        return f"in basket {sum(t['outcome'] == 'basket' for t in done)} of {len(done)} landed", flash
    r["status"] = status


def bricks_fields(r):
    o = r["o"]
    assert abs(o["trigger_wall_s"] - r["started"]) < 1e-6 and o["first_correct_s"] is not None, o
    series = o["correct_over_time"]
    r.update(bars=[100 * o["fraction_correct"], o["first_correct_s"] / 60, r["task_min"]], marks=[],
             line=([0] + [t / 60 for t, _ in series] + [r["task_min"]], [0] + [n for _, n in series] + [o["correct"]]),
             cells=[f"{o['correct']}/{o['targets']}", f"{o['first_correct_s'] / 60:.0f}", str(len(o["extra_on_baseplate"]))])
    times = [t for t, _ in series]

    def status(s):
        i = bisect_right(times, s["wall"] - r["started"] + 1e-9) - 1
        return f"target bricks correct now: {series[i][1] if i >= 0 else 0} of {o['targets']}", None
    r["status"] = status


DOUGH_REF = {1: ("move −x", 0.20, 0.89), 2: ("move −x +y", 0.06, 0.67), 3: ("move −y", 0.20, 0.80)}  # docs/level-designs/dough-shaping-20261130.md


def dough_fields(r):
    """IoU with the target shape: final, normalised (0 = the lump's start, 1 = a scripted shaper's result) and over time."""
    o, ref = r["o"], r["ref"]
    _, start, scripted = DOUGH_REF[r["k"]]
    assert abs(o["scene_seconds"] - (ref[-1]["time"] - ref[0]["time"])) < 1e-6, (r["run"], o["scene_seconds"])
    times = [s["time"] - ref[0]["time"] for s in ref]
    clock = lambda x: ref[bisect_left(times, x - 1e-9)]["wall"]  # first recorded state at or after scene time x
    series = o["iou_over_time"]
    norm = (o["iou"] - start) / (scripted - start)
    r.update(bars=[norm, o["best_iou"], r["task_min"]], marks=[],
             line=([0] + [(clock(t) - r["started"]) / 60 for t, _ in series] + [r["task_min"]], [series[0][1]] + [v for _, v in series] + [o["iou"]]),
             cells=[f"{o['iou']:.2f} ({norm:.2f})", f"{o['best_iou']:.2f}", f"{o['off_table']:.0%}"])
    at = [t for t, _ in series]

    def status(s):
        return f"IoU with the target shape now: {series[max(0, bisect_right(at, s['time'] - ref[0]['time'] + 1e-9) - 1)][1]:.2f}", None
    r["status"] = status


def outcomes(L):
    out = {Path(x["run"]).name: x for f in L["outcomes"] for x in map(json.loads, f.read_text().splitlines())}
    for f in L.get("published", []):  # the rescanned series must reproduce the published outcomes
        for x in map(json.loads, f.read_text().splitlines()):
            y = out.get(Path(x["run"]).name)
            assert y is None or all(y[k] == x[k] for k in x if k != "run"), (x["run"], {k: (x[k], y[k]) for k in x if k != "run" and y[k] != x[k]})
    return out


LEVELS = {
    "throw": dict(
        title="Basket throw: skills (minimal prompt) vs world model", seed="basket seed", fields=throw_fields,
        runs={"model": ("World model (wave 36)", [f"w36-throw-model-{k}-20261129-001" for k in (1, 2, 3)]),
              "skills": ("Skills, minimal prompt (wave 37)", [f"w37-throw-skills-minimal-{k}-20261129-001" for k in (1, 2, 3)])},
        outcomes=[VAL / "w36-throw/throw-outcomes-20261129.jsonl", VAL / "w37-throw/throw-outcomes-20261129.jsonl"],
        view=dict(lookat=[0.034, 0.173, 0.221], distance=2.6, azimuth=-148.0, elevation=-27.0, fovy=55),  # the scene's "fixed" camera
        bars=["Balls in the basket (of 10)", "Throws until the first basket", "Task-phase run clock (min)"],
        line_y="balls in the basket", yticks=range(11), columns=["in basket", "throws to first basket"],
        intro="""<p>A Franka explores a hidden scene for up to 3 h with resets allowed. Then a 114 mm basket appears at a seeded spot out of
reach, and the agent has 90 min to throw 10 balls into it, with no resets. Both arms use the same three basket seeds.</p>
<ul><li><b>World model</b> (wave 36): the standard prompt, plus a reconstruction world that runs its own model. Its task statement tells it
to plan each throw in its reconstruction first and to execute a throw on the real scene only once the reconstruction predicts it lands in
the basket.</li>
<li><b>Skills, minimal prompt</b> (wave 37): no reconstruction world and no MuJoCo or "build a model" wording. It has a code channel
instead of the sequence tool, and it practises on the real scene.</li></ul>
<p class="note">The arms differ in more than one factor: prompt, tools and the reconstruction world.</p>""",
        line_note="""Each throw is placed at the run-clock moment its outcome was decided: the first recorded state at the scene time
<code>sim2sim.throw</code> assigns it. Filled circles mark baskets and crosses mark misses."""),
    "bricks": dict(
        title="Toy bricks: skills (minimal prompt) vs world model", seed="task", fields=bricks_fields,
        runs={"model": ("World model (wave 39)", [f"w39-bricks-model-{k}-20261130-001" for k in (1, 2, 3)]),
              "skills": ("Skills, minimal prompt (wave 39)", ["w39-bricks-skills-1-20261130-001", "w39-bricks-skills-2-20261130-002",
                                                              "w39-bricks-skills-3-20261130-001"])},
        outcomes=[REPORTS / "report-work-20261130-bricks/bricks-series-w39.jsonl"],
        published=[VAL / "w39-bricks/bricks-outcomes-20261130.jsonl", REPORTS / "report-work-20261130-latest/bricks-outcomes-w39-skills-2-002.jsonl"],
        view=dict(lookat=[0.0, -0.25, 0.45], distance=0.95, azimuth=-125.0, elevation=-38.0, fovy=45),  # oblique: arm over the baseplate
        bars=["Target bricks correct (%)", "Minutes to the first correct brick", "Task-phase run clock (min)"],
        line_y="target bricks correct", yticks=range(6), columns=["correct", "first correct (min)", "extra bricks"],
        intro="""<p>A Franka explores a hidden scene for up to 3 h with resets allowed. The scene has a baseplate and 12 contact-only
press-fit toy bricks. Then the task phase reveals a target configuration to build on the baseplate, and the agent has 90 min to build it,
with no resets. The three targets (tasks 1 to 3) have 5, 4 and 5 bricks, and both arms get the same three. A target brick counts when a
brick of its type is seated (pressed onto its studs) where the target puts it.</p>
<ul><li><b>World model</b>: the standard prompt, plus a reconstruction world that runs its own model in both phases. Its task statement
tells it to plan each step in its reconstruction world first, and to execute it in the real scene only once its reconstruction predicts
that it works.</li>
<li><b>Skills, minimal prompt</b>: no reconstruction world. It practises on the real scene.</li></ul>
<p class="note">Both arms have the code channel. Task 2 of the skills arm is its rerun (<code>-002</code>): the first attempt ended
when the agent's own code sent a NaN, an infrastructure fault since fixed.</p>""",
        line_note="""The number of target bricks correct after every action on the real scene, as scored by <code>sim2sim.bricks</code>
(<code>correct_over_time</code>), ending at the final state. Correct bricks can stop being correct when the arm knocks them."""),
    "dough": dict(
        title="Sticky dough: skills (minimal prompt) vs world model", seed="target", fields=dough_fields,
        runs={"model": ("World model (wave 40)", [f"w40-dough-model-{k}-20261130-001" for k in (1, 2, 3)]),
              "skills": ("Skills, minimal prompt (wave 40)", [f"w40-dough-skills-{k}-20261130-001" for k in (1, 2, 3)])},
        outcomes=[REPORTS / "report-work-20261130-dough/dough-series-w40.jsonl"], published=[VAL / "w40-dough/dough-outcomes-20261130.jsonl"],
        view=dict(lookat=[0.0, -0.25, 0.45], distance=1.05, azimuth=-125.0, elevation=-42.0, fovy=45),  # oblique: arm over the dough
        bars=["Normalised IoU (0 = start, 1 = scripted shaper)", "Best IoU during the task", "Task-phase run clock (min)"],
        line_y="IoU with the target shape", yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], columns=["final IoU (normalised)", "best IoU", "dough off the table"],
        intro="""<p>A Franka explores a hidden scene for up to 3 h with resets allowed. The scene has a lump of 116 adhesive dough
particles and a scraper blade. Then the task phase reveals a target shape on a grid of cells: move the lump −x, −x+y or −y (targets 1 to
3, the same for both arms). The agent has 90 min, with no resets. Neither arm is told the dough sticks.</p>
<ul><li><b>World model</b>: the standard prompt, plus a reconstruction world that runs its own model in both phases.</li>
<li><b>Skills, minimal prompt</b>: no reconstruction world. It practises on the real scene.</li></ul>
<p class="note">The normalised IoU rescales the final IoU between the lump's starting overlap with the target (0) and a scripted shaper's
result (1); start and scripted results are 0.20/0.89, 0.06/0.67 and 0.20/0.80 for targets 1–3. IoU is quantised: one grid cell is
about 0.1. One run per target.</p>""",
        line_note="""IoU with the target shape, measured every second of scene time by <code>sim2sim.dough</code>
(<code>iou_over_time</code>). Each measurement is placed at the run-clock moment of that scene time. Each line starts at the lump's
starting overlap."""),
}


# ---------- per-run data ----------
def audit_pass(run_dir):
    """Task-phase start and private placement, the payload/op/model version of every task-phase action (audit order) and every
    recorded state."""
    started, placement, begins, states = None, None, {}, []
    for _, ev in read_audit(run_dir):
        kind = ev.get("kind")
        if kind == "phase_start" and ev["phase"] == "task":
            started, placement = ev["wall_elapsed"], ev["placement"]
        elif started is None or ev.get("world") not in ("reference", "reconstruction"):
            continue
        elif kind == "action_begin":
            act = ev["resolved_action"]
            key = (ev["world"], ev["action_id"])
            assert key not in begins, key
            begins[key] = dict(op=act["op"], version=ev.get("candidate_version"),
                               payload=json.dumps({k: v for k, v in act.items() if k != "world"}, sort_keys=True))
        elif kind in STATE_EVENTS and (ev.get("state") or {}).get("arrays"):
            st = ev["state"]
            states.append(dict(world=ev["world"], action=ev["action_id"], time=st["time"], wall=ev["wall_elapsed"],
                               arrays={k: st["arrays"][k] for k in KEYS if k in st["arrays"]}))
    assert started is not None, run_dir
    return started, placement, begins, states


def dedupe(states):
    """Keep a state only when scene time has advanced since the previous kept one (instant actions add no motion)."""
    out = []
    for s in states:
        if not out or s["time"] > out[-1]["time"]:
            out.append(s)
    return out


def pairs(begins):
    """Real arm_target action id -> the latest earlier reconstruction arm_target action with the identical payload (its rehearsal)."""
    keys, out = list(begins), {}
    for i, (world, action) in enumerate(keys):
        if world == "reference" and begins[(world, action)]["op"] == "arm_target":
            match = [a for w, a in keys[:i] if w == "reconstruction" and begins[(w, a)]["op"] == "arm_target"
                     and begins[(w, a)]["payload"] == begins[(world, action)]["payload"]]
            if match:
                out[action] = match[-1]
    return out


def load(L, arm, k, run, outs):
    run_dir = find("runs", run)
    inference = json.loads((run_dir / "config-private.json").read_text())["inference"]
    started, placement, begins, states = audit_pass(run_dir)
    (tf,) = [d / f"{run}.json" for d in TRACES if (d / f"{run}.json").is_file()]
    trace = json.loads(tf.read_text())
    (end,) = [e["t"] for e in trace if e["kind"] == "termination"]
    kinds = [BLD.TAX.script_kind(s["call"]) for s in BLD.trace_stats(trace, {})["scripts"]]
    ref = [s for s in states if s["world"] == "reference"]
    assert all(a["time"] <= b["time"] for a, b in zip(ref, ref[1:])), run
    segments = list(BLD.run_segments(trace, kinds))
    task_sim = sum((min(e, end) - max(s, started)) * owner.get("local_sim", 0) for s, e, owner in segments if e > started)
    r = dict(arm=arm, k=k, run=run, dir=run_dir, model=f"{inference['model']}, {inference['reasoning_effort']} reasoning", o=outs[run],
             started=started, placement=placement, end=end, task_min=(end - started) / 60, segments=segments, begins=begins, states=states, ref=ref,
             pairs=pairs(begins), task_local_sim_min=task_sim / 60,
             recon_actions=sum(w == "reconstruction" for w, _ in begins),
             real_commands=sum(w == "reference" and v["op"] == "arm_target" for (w, _), v in begins.items()))
    L["fields"](r)
    print(run, f"task {r['task_min']:.0f} min; real arm commands {r['real_commands']}, rehearsed {len(r['pairs'])}; "
               f"reconstruction actions {r['recon_actions']}; states {len(ref)} real", flush=True)
    return r


# ---------- videos ----------
class Renderer:
    """One limited render worker (render_worker) for one recorded project."""
    def __init__(self, work, setup, view):
        config = {"development_worker": {"render_backend": "egl", "pin_cpu": False, "address_space_bytes": 16 * 1024 ** 3,
                                         "data_bytes": 8 * 1024 ** 3}}
        self.proc = native_process("render", work / uuid.uuid4().hex, config, _Session(4 * 3600))
        self.cache = {}
        self._write(dict(setup, view=view, width=W, height=H))

    def _write(self, message):
        self.proc.stdin.write(json.dumps(message).encode() + b"\n")
        self.proc.stdin.flush()

    def frame(self, state):
        key = id(state)
        if key not in self.cache:
            self._write({"arrays": state["arrays"]})
            line = self.proc.stdout.readline()
            assert line, ("render worker exited", self.proc.stderr.read().decode(errors="replace")[-3000:])
            self.cache = {key: np.frombuffer(base64.b64decode(json.loads(line)["rgb_b64"]), np.uint8).reshape(H, W, 3)}
        return self.cache[key]

    def close(self):
        stop_native(self.proc)


def panel(img, caption, dim=False):
    im = Image.fromarray(img)
    if dim:
        im = Image.blend(im, Image.new("RGB", im.size, (30, 30, 30)), 0.6)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 28], fill=(0, 0, 0))
    d.text((8, 3), caption, font=FONT, fill="white")
    return im


def video(L, label, r, out, work):
    """The task phase in scene time from the recorded states: the real scene, and where the world model rehearsed a command in its
    reconstruction world, that rehearsal beside it (aligned from the start of the command)."""
    recorded = recorded_versions(r["dir"])
    ref, P = dedupe(r["ref"]), r["pairs"]
    rehearsal = {}
    for s in r["states"]:
        if s["world"] == "reconstruction" and s["action"] in set(P.values()):
            rehearsal.setdefault(s["action"], []).append(s)
    rehearsal = {a: dedupe(v) for a, v in rehearsal.items()}
    assert set(rehearsal) == set(P.values()), "a rehearsal has no recorded state"
    first = {}
    for s in ref:
        first.setdefault(s["action"], s["time"])
    source = Renderer(work, dict(kind="source", archive_b64=base64.b64encode(recorded["source"]).decode(), entrypoint=recorded["source_entrypoint"],
                                 simulation=recorded["source_simulation"], placement=r["placement"]), L["view"])
    archives = {v["version"]: v for v in recorded["versions"]}
    models = {}

    def model(version):
        if version not in models:
            v = archives[version]
            assert v["archive"] is not None, v["error"]
            models[version] = Renderer(work, dict(kind="candidate", archive_b64=base64.b64encode(v["archive"]).decode(), entrypoint=v["entrypoint"],
                                                  simulation=recorded["candidate_simulation"]), L["view"])
        return models[version]

    side = bool(P)
    times = [s["time"] for s in ref]
    path = out / f"{r['run']}.mp4"
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", macro_block_size=16,
                                ffmpeg_params=["-crf", "24", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    last, n = None, 0
    for g in np.arange(times[0], times[-1] + 1e-9, 1 / FPS):
        s = ref[bisect_right(times, g + 1e-9) - 1]
        text, flash = r["status"](s)
        canvas = Image.new("RGB", (2 * W if side else W, H + 112), (18, 18, 18))
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"{label} · {L['seed']} {r['k']} · task phase", font=BOLD, fill="white")
        d.text((10, 40), f"run clock {s['wall'] / 60:.1f} min (task +{(s['wall'] - r['started']) / 60:.1f}) · scene t {s['time'] - times[0]:.2f} s",
               font=FONT, fill="white")
        d.text((10, 70), text, font=FONT, fill="white")
        if flash:
            d.text((canvas.width - 260, 8), flash[0], font=BOLD, fill=flash[1])
        canvas.paste(panel(source.frame(s), "Real scene (hidden reference world)"), (0, 112))
        if side:
            j = P.get(s["action"])
            if j is not None:
                rs = rehearsal[j]
                off = g - first[s["action"]]
                x = rs[max(0, bisect_right([q["time"] - rs[0]["time"] for q in rs], off + 1e-9) - 1)]
                last = (model(r["begins"][("reconstruction", j)]["version"]).frame(x), x["wall"])
                canvas.paste(panel(last[0], f"Its reconstruction: rehearsal at run min {last[1] / 60:.1f}"), (W, 112))
            elif last is not None:
                canvas.paste(panel(last[0], "no rehearsal of this command (last rehearsal frame)", dim=True), (W, 112))
            else:
                d.text((W + 20, 300), "no rehearsal yet", font=FONT, fill="white")
        writer.append_data(np.asarray(canvas))
        n += 1
    writer.close()
    for w in [source, *models.values()]:
        w.close()
    print("wrote", path, n, "frames", flush=True)


# ---------- figures ----------
def fig_outcomes(L, R, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for i, (ax, title) in enumerate(zip(axes, L["bars"])):
        for x, arm in enumerate(("skills", "model")):
            v = [r["bars"][i] for r in R if r["arm"] == arm]
            ax.bar(x, np.mean(v), 0.6, color=COLORS[arm], alpha=0.9)
            ax.errorbar(x, np.mean(v), yerr=np.std(v, ddof=1), color="black", capsize=8, lw=1.8)
            ax.scatter(x + np.array([-0.12, 0, 0.12]), v, s=34, color="white", edgecolor="black", zorder=3)
        ax.set_xticks([0, 1], ["Skills\n(minimal prompt)", "World model"])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.015, "Bars: mean of 3 seeds; error bars: ±1 standard deviation; dots: individual seeds", ha="center", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "outcomes.png", dpi=150)
    plt.close(fig)


def fig_progress(L, R, out):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for r in R:
        ax.step(*r["line"], where="post", color=COLORS[r["arm"]], ls=LS[r["k"]], lw=2.2, label=f"{r['label']} · {L['seed']} {r['k']}")
        for x, y, hit in r["marks"]:
            ax.scatter(x, y, s=26, zorder=3, color=COLORS[r["arm"]], marker="o" if hit else "x", linewidths=1.6)
    ax.axvline(TASK_LIMIT_MIN, color="grey", ls=":", lw=1.2)
    ax.text(TASK_LIMIT_MIN, 0.3, " 90-min task limit", color="grey", fontsize=9)
    ax.set_xlabel("minutes since the task phase began (run clock: thinking and acting)")
    ax.set_ylabel(L["line_y"])
    ax.set_yticks(L["yticks"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "progress.png", dpi=150)
    plt.close(fig)


def fig_timeline(L, R, out):
    fig, ax = plt.subplots(figsize=(14, 1.0 * len(R) + 1.8))
    for row, r in enumerate(R):
        spans = {k: [] for k in TIME_COLORS}
        for s, e, owner in r["segments"]:
            x = s
            for k in TIME_COLORS:  # a gap shared between bash calls of different kinds: consecutive sub-blocks by share
                if k in owner:
                    spans[k].append((x / 60, (e - s) * owner[k] / 60))
                    x += (e - s) * owner[k]
        for k, v in spans.items():
            ax.broken_barh(v, (row - 0.36, 0.72), facecolors=TIME_COLORS[k], linewidth=0)
        ax.plot([r["started"] / 60] * 2, [row - 0.48, row + 0.48], color="black", lw=4, solid_capstyle="butt")
        ax.text(r["started"] / 60 - 1.5, row - 0.39, "explore", ha="right", va="bottom", fontsize=8)
        ax.text(r["started"] / 60 + 1.5, row - 0.39, "task", ha="left", va="bottom", fontsize=8)
    ax.set_yticks(range(len(R)), [f"{r['label']} · {L['seed']} {r['k']}" for r in R])
    ax.set_ylim(len(R) - 0.4, -0.75)
    ax.set_xlim(0, max(r["end"] for r in R) / 60 + 2)
    ax.set_xlabel("run clock (min)")
    ax.spines[["top", "right"]].set_visible(False)
    names = dict((k, n) for k, n, _ in BLD.TIME)
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=names[k]) for k, c in TIME_COLORS.items()], ncol=4, fontsize=8.5,
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(out / "timeline.png", dpi=150)
    plt.close(fig)


# ---------- page ----------
def video_note(r):
    if r["arm"] != "model":
        return ""
    if r["pairs"]:
        return (f"<p class='note'>{len(r['pairs'])} of its {r['real_commands']} task-phase arm commands on the real scene were rehearsed "
                "with the identical command in its reconstruction world first.</p>")
    return (f"<p class='note'>It made {r['recon_actions']} actions in its reconstruction world during the task phase, and none of its "
            f"{r['real_commands']} arm commands on the real scene was rehearsed there, despite the task statement. In the task phase it spent "
            f"{r['task_local_sim_min']:.0f} min running its own simulation inside its container. That simulation records no states or "
            "frames, so this video shows the real scene only.</p>")


def page(L, R, out):
    e = html.escape
    (model,) = {r["model"] for r in R}
    head = "".join(f"<th>{c}</th>" for c in L["columns"])
    rows = "".join(f"<tr><td>{e(r['label'])}</td><td>{r['k']}</td>" + "".join(f"<td>{c}</td>" for c in r["cells"]) +
                   f"<td>{r['started'] / 60:.0f}</td><td>{r['task_min']:.0f}</td><td><a href='chat.html?run={r['run']}'>conversation</a></td></tr>" for r in R)
    vids = "".join(f"<h3>{e(r['label'])} · {L['seed']} {r['k']} · {r['cells'][0]}</h3>{video_note(r)}"
                   f"<video controls preload='metadata' src='videos/{r['run']}.mp4'></video>" for r in R)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(L['title'].split(':')[0])} Comparison</title><link rel="stylesheet" href="style.css">
<style>img.fig,video{{width:100%;border-radius:8px;background:#000}} img.fig{{background:#fff}} td,th{{padding:4px 10px}}</style></head>
<body><main>
<h1>{e(L['title'])}</h1>
<p>Six strict runs, all <code>{e(model)}</code>. Each run is one agent working alone in an isolated container.</p>
{L['intro']}
<h2>1 · Outcomes</h2><img class="fig" src="figs/outcomes.png" alt="outcome bar plots">
<table><tr><th>arm</th><th>{L['seed']}</th>{head}<th>explore (min)</th><th>task (min)</th><th></th></tr>{rows}</table>
<h2>2 · Progress during the task phase</h2><img class="fig" src="figs/progress.png" alt="progress over the task phase">
<p class="note">{L['line_note']} The run clock includes the model's thinking between actions.</p>
<h2>3 · What the agents were doing</h2><img class="fig" src="figs/timeline.png" alt="run clock by activity">
<p class="note">Each row is one run on the run clock, coloured by what the agent was doing; the categories and colours are the same as in
the results reports. The bold black line on each row is the moment its task phase began: explore is to the left, task to the right.
Model thinking is time waiting for the model's reply. Own simulation and other scripts are time inside its bash commands. Acting is
controller actions in the real scene or in its reconstruction world. Very short blocks may be too thin to see at this scale.</p>
<h2>4 · Task-phase videos</h2>
<p class="note">The videos are rendered from the states the run recorded, with one fixed wide camera per level, so the whole arm is in
view. Only the recorded positions are drawn; nothing is simulated for these videos. Playback is in scene time: the long pauses while
the agent thinks are cut, and the header shows the run clock. Where the world model rehearsed a command in its reconstruction world, the
right-hand pane shows that rehearsal in its own model, rendered with the same camera and aligned in scene time from the command's start.
Its caption gives the run minute of the rehearsal. The rehearsal ran from that world's state at the time, so the two starting states can
differ. During a real command it did not rehearse, the right pane keeps the last rehearsal frame, dimmed.</p>
{vids}
<h2>5 · Full conversations</h2>
<p>{" · ".join(f"<a href='chat.html?run={r['run']}'>{e(r['label'])} {L['seed']} {r['k']}</a>" for r in R)}</p>
<p class="note">Everything each model received and returned, in order, with the images it was given.</p>
</main></body></html>
""")
    (out / "names.js").write_text("window.NAMES=" + json.dumps({r["run"]: [f"{r['label']} · {L['seed']} {r['k']}", r["model"]] for r in R}) + ";\n")
    shutil.copy(ROOT / "experiments/validation/task-package-chat.html", out / "chat.html")
    shutil.copy(ROOT / "experiments/validation/task-package-chat.js", out / "chat-view.js")
    shutil.copy(STYLE, out / "style.css")


def main():
    L, out = LEVELS[sys.argv[1]], Path(sys.argv[2])
    assert not out.exists(), out
    for sub in ("figs", "videos", "runs"):
        (out / sub).mkdir(parents=True)
    outs = outcomes(L)
    R = []
    for arm, (label, runs) in L["runs"].items():
        for k, run in enumerate(runs, 1):
            R.append(dict(load(L, arm, k, run, outs), label=label))
    fig_outcomes(L, R, out / "figs")
    fig_progress(L, R, out / "figs")
    fig_timeline(L, R, out / "figs")
    for r in R:
        (src,) = [d / r["run"] for d in CHATS if (d / r["run"] / "chat.js").is_file()]
        shutil.copytree(src, out / "runs" / r["run"])
    work = Path(tempfile.mkdtemp(prefix="render-"))
    with ThreadPoolExecutor(len(R)) as pool:  # each video's rendering runs in its own worker processes, so threads overlap
        list(pool.map(lambda r: video(L, r["label"], r, out / "videos", work), R))
    shutil.rmtree(work)
    page(L, R, out)
    print(shutil.make_archive(str(out), "zip", out.parent, out.name))


if __name__ == "__main__":
    main()
