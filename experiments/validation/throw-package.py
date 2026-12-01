"""Researcher-only: the basket-throw package. Wave 37 (skills arm, minimal prompt) vs wave 36 (world model), 114 mm basket, seeds 1-3.
usage (compute node): .venv/bin/python experiments/validation/throw-package.py OUT_DIR
writes OUT_DIR/{index.html, chat.html, chat-view.js, names.js, style.css, figs/*.png, videos/<run>.mp4, runs/<run>/{chat.js, img/}}
and OUT_DIR.zip.

Recorded artifacts only:
- each run's verified audit, to pair every task-phase reference command with its reconstruction rehearsal (identical payload);
- its recording (run-video.py: the audit's own frames, re-cut here; nothing simulated or rendered);
- the run-clock traces and full conversations extracted for the reports (report-scan-audit.py, report-chat-extract.py);
- the throw outcomes (python -m sim2sim.throw).
Videos play the task phase in scene time (FPS frames per scene second; the agent's thinking between actions is skipped and shown on
the run clock in the header); an action during which scene time stands still shows each of its frames for 2 video frames."""
import html
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim2sim.audit import read_audit

ROOT = Path(__file__).resolve().parents[2]
MAIN = (ROOT / subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], text=True).strip()).resolve().parent
_spec = importlib.util.spec_from_file_location("bld", ROOT / "experiments/validation/build-results-report.py")
BLD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BLD)

ROOTS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments"), Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments"),
         MAIN / "experiments"]
REPORTS = MAIN / "experiments/reports"
TRACES = [REPORTS / "report-work-20261129-time/traces", REPORTS / "report-work-20261130-latest/traces"]
CHATS = [REPORTS / "report-work-20261129-newest/chat", REPORTS / "report-work-20261130-latest/chat"]
OUTCOMES = [MAIN / "experiments/validation/w36-throw/throw-outcomes-20261129.jsonl", MAIN / "experiments/validation/w37-throw/throw-outcomes-20261129.jsonl"]
STYLE = REPORTS / "results-latest-20261130/style.css"
ARMS = {"model": ("World model (wave 36)", "#1d3557", "w36-throw-model-{k}-20261129-001"),
        "skills": ("Skills, minimal prompt (wave 37)", "#e9a400", "w37-throw-skills-minimal-{k}-20261129-001")}
RUNS = [(arm, k, fmt.format(k=k)) for arm, (_, _, fmt) in ARMS.items() for k in (1, 2, 3)]
TIME_COLORS = dict(zip([k for k, _, _ in BLD.TIME], ["#6250d6", "#2a78d6", "#1baf7a", "#eb6834", "#e87ba4", "#008300", "#8b9298"]))  # report.js
LS = {1: "-", 2: "--", 3: ":"}
FPS, TASK_LIMIT_MIN = 30, 90
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONT, BOLD = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 19), ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 19)


def find(sub, run):
    (hit,) = [r / sub / run for r in ROOTS if (r / sub / run).is_dir()]
    return hit


def load(arm, k, run, outcomes):
    """Run clock, phases, run-clock segments and per-throw clock times from the recording, trace and throw outcomes."""
    D = json.loads((find("recordings", run) / "recording.json").read_text())
    (tf,) = [d / f"{run}.json" for d in TRACES if (d / f"{run}.json").is_file()]
    trace = json.loads(tf.read_text())
    (bt,) = [e["t"] for e in trace if e["kind"] == "action" and e["op"] == "begin_task"]
    (end,) = [e["t"] for e in trace if e["kind"] == "termination"]
    kinds = [BLD.TAX.script_kind(s["call"]) for s in BLD.trace_stats(trace, {})["scripts"]]
    (bi,) = [i for i, a in enumerate(D["actions"]) if a["op"] == "begin_task"]
    assert abs(D["actions"][bi]["start"] - bt) < 1e-3, (run, D["actions"][bi], bt)
    inference = json.loads((find("runs", run) / "config-private.json").read_text())["inference"]
    o = outcomes[run]
    assert o["trigger"] == "begin_task" and o["throws_attempted"] == 10, o
    W = D["worlds"]["reference"]
    task = [i for i in range(W["frames"]) if W["action"][i] is not None and W["action"][i] > bi]
    sims = [W["sim_time"][i] - o["task_start_time_s"] for i in task]
    assert all(a <= b for a, b in zip(sims, sims[1:])) and sims[-1] >= o["final_time_s"] - o["task_start_time_s"] - 0.1, run
    clock = lambda s: next(W["t"][i] for i, x in zip(task, sims) if x >= s - 1e-9)  # first task frame at or after scene time s
    throws = [dict(t, clock=clock(t["time_s"] - o["task_start_time_s"])) for t in o["throws"]]
    assert sum(t["outcome"] == "basket" for t in throws) == o["in_basket"], run
    return dict(arm=arm, k=k, run=run, model=f"{inference['model']}, {inference['reasoning_effort']} reasoning", D=D, bt=bt, bi=bi, end=end, task=task, o=o, throws=throws,
                segments=list(BLD.run_segments(trace, kinds)), in_basket=o["in_basket"], first=o["throws_to_first_hit"],
                task_min=(end - bt) / 60)


def pairs(r):
    """Task-phase reference arm_target action index -> index of the latest earlier task-phase reconstruction arm_target action with
    the identical resolved payload (the rehearsal of that command), from the verified audit."""
    payload = {}
    for _, ev in read_audit(find("runs", r["run"])):
        if ev.get("kind") == "action_begin" and ev.get("world") in ("reference", "reconstruction"):
            key = (ev["world"], ev["action_id"])
            assert key not in payload, key
            payload[key] = json.dumps({k: v for k, v in (ev.get("resolved_action") or {}).items() if k != "world"}, sort_keys=True)
    A, bi, out = r["D"]["actions"], r["bi"], {}
    recon = [j for j in range(bi + 1, len(A)) if A[j]["world"] == "reconstruction" and A[j]["op"] == "arm_target"]
    for i in range(bi + 1, len(A)):
        if A[i]["world"] == "reference" and A[i]["op"] == "arm_target":
            key = payload[("reference", A[i]["action_id"])]
            match = [j for j in recon if j < i and payload[("reconstruction", A[j]["action_id"])] == key]
            if match:
                out[i] = match[-1]
    n = sum(A[i]["world"] == "reference" and A[i]["op"] == "arm_target" for i in range(bi + 1, len(A)))
    print(r["run"], f"rehearsed reference arm_target commands: {len(out)}/{n}; reconstruction arm_target actions: {len(recon)}", flush=True)
    return out, n


def frames(path, need, count):
    """Decoded frames of one recording MP4 at the needed indices (the whole file is read to check its frame count)."""
    out, n = {}, 0
    for n, im in enumerate(imageio.get_reader(path)):
        if n in need:
            out[n] = im
    assert n + 1 == count, (path, n + 1, count)
    return out


def last_at(W, g, s):
    return [i for i in g if W["sim_time"][i] <= s + 1e-9][-1]


def video(r, out):
    """Task phase in scene time: the real (reference) scene, and for the world model its reconstruction rehearsal of each command."""
    D, label = r["D"], ARMS[r["arm"]][0]
    A, W, rec = D["actions"], D["worlds"]["reference"], r["arm"] == "model"
    P, n_cmd = pairs(r) if rec else ({}, 0)
    groups = []
    for i in r["task"]:
        if groups and W["action"][groups[-1][-1]] == W["action"][i]:
            groups[-1].append(i)
        else:
            groups.append([i])
    if rec:
        V = D["worlds"]["reconstruction"]
        rg = {j: [i for i in range(V["frames"]) if V["action"][i] == j] for j in set(P.values())}
        assert all(rg.values()), "a paired rehearsal has no recorded frame"
    plan = []  # (reference frame, offset into the action in scene seconds, paired reconstruction action or None)
    for g in groups:
        s0, s1 = W["sim_time"][g[0]], W["sim_time"][g[-1]]
        steps = [(i, 0.0) for i in g for _ in range(2)] if s1 - s0 < 1e-9 else \
            [(last_at(W, g, s0 + n / FPS), n / FPS) for n in range(int(math.floor((s1 - s0) * FPS)) + 1)]
        plan += [(i, off, P.get(W["action"][g[0]])) for i, off in steps]
    ref = frames(find("recordings", r["run"]) / W["file"], {i for i, _, _ in plan}, W["frames"])
    if rec:
        recf = frames(find("recordings", r["run"]) / V["file"], {i for g in rg.values() for i in g}, V["frames"])
    path = out / f"{r['run']}.mp4"
    width = 1280 if rec else 640
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", macro_block_size=16,
                                ffmpeg_params=["-crf", "24", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    t0, last_right = r["o"]["task_start_time_s"], None
    for i, off, j in plan:
        s, t = W["sim_time"][i] - t0, W["t"][i]
        done = [x for x in r["throws"] if x["time_s"] - t0 <= s + 1e-9]
        canvas = Image.new("RGB", (width, 560), (18, 18, 18))
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"{label} · basket seed {r['k']} · task phase", font=BOLD, fill="white")
        d.text((10, 40), f"run clock {t / 60:.1f} min (task +{(t - r['bt']) / 60:.1f} min) · scene t {s:.2f} s · "
                         f"in basket {sum(x['outcome'] == 'basket' for x in done)} of {len(done)} landed", font=FONT, fill="white")
        if done and s - (done[-1]["time_s"] - t0) < 1.5:
            hit = done[-1]["outcome"] == "basket"
            d.text((width - 250, 8), f"{done[-1]['ball']}: {'IN BASKET' if hit else done[-1]['outcome']}", font=BOLD,
                   fill=(80, 220, 110) if hit else (240, 90, 80))
        canvas.paste(panel(ref[i], "Real scene (hidden reference world)"), (0, 80))
        if rec:
            if j is not None:
                g = rg[j]
                last_right = (recf[last_at(V, g, V["sim_time"][g[0]] + off)], A[j]["start"])
                canvas.paste(panel(last_right[0], f"Its reconstruction: rehearsal at run min {A[j]['start'] / 60:.1f}"), (640, 80))
            elif last_right is not None:
                canvas.paste(panel(last_right[0], "no rehearsal of this command (last rehearsal frame)", dim=True), (640, 80))
            else:
                d.text((660, 300), "no rehearsal yet", font=FONT, fill="white")
        writer.append_data(np.asarray(canvas))
    writer.close()
    print("wrote", path, len(plan), "frames", flush=True)
    return dict(frames=len(plan), rehearsed=len(P), commands=n_cmd)


def panel(img, caption, dim=False):
    im = Image.fromarray(img).resize((640, 480), Image.BICUBIC)
    if dim:
        im = Image.blend(im, Image.new("RGB", im.size, (30, 30, 30)), 0.6)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 640, 28], fill=(0, 0, 0))
    d.text((8, 3), caption, font=FONT, fill="white")
    return im


def fig_outcomes(R, out):
    metrics = [("Balls in the basket (of 10)", "in_basket"), ("Throws until the first basket", "first"), ("Task-phase run clock (min)", "task_min")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (title, key) in zip(axes, metrics):
        for x, arm in enumerate(("skills", "model")):
            v = [r[key] for r in R if r["arm"] == arm]
            ax.bar(x, np.mean(v), 0.6, color=ARMS[arm][1], alpha=0.9)
            ax.errorbar(x, np.mean(v), yerr=np.std(v, ddof=1), color="black", capsize=8, lw=1.8)
            ax.scatter(x + np.array([-0.12, 0, 0.12]), v, s=34, color="white", edgecolor="black", zorder=3)
        ax.set_xticks([0, 1], ["Skills\n(minimal prompt)", "World model"])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.5, 0.015, "Bars: mean of 3 seeds; error bars: ±1 standard deviation; dots: individual seeds", ha="center", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "outcomes.png", dpi=150)
    plt.close(fig)


def fig_cumulative(R, out):
    fig, ax = plt.subplots(figsize=(13, 4.8))
    for r in R:
        b = [(x["clock"] - r["bt"]) / 60 for x in r["throws"] if x["outcome"] == "basket"]
        ax.step([0] + b + [r["task_min"]], list(range(len(b) + 1)) + [len(b)], where="post", color=ARMS[r["arm"]][1], ls=LS[r["k"]], lw=2.2,
                label=f"{ARMS[r['arm']][0]} · seed {r['k']}")
        n = 0
        for x in r["throws"]:  # every throw at the moment its outcome was decided: filled = basket, cross = missed
            n += x["outcome"] == "basket"
            ax.scatter((x["clock"] - r["bt"]) / 60, n, s=26, zorder=3, color=ARMS[r["arm"]][1],
                       marker="o" if x["outcome"] == "basket" else "x", linewidths=1.6)
    ax.axvline(TASK_LIMIT_MIN, color="grey", ls=":", lw=1.2)
    ax.text(TASK_LIMIT_MIN, 0.3, " 90-min task limit", color="grey", fontsize=9)
    ax.set_xlabel("minutes since the task phase began (run clock: thinking and acting)")
    ax.set_ylabel("balls in the basket")
    ax.set_yticks(range(11))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(out / "cumulative.png", dpi=150)
    plt.close(fig)


def fig_timeline(R, out):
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
        ax.plot([r["bt"] / 60] * 2, [row - 0.48, row + 0.48], color="black", lw=4, solid_capstyle="butt")
        ax.text(r["bt"] / 60 - 1.5, row - 0.39, "explore", ha="right", va="bottom", fontsize=8)
        ax.text(r["bt"] / 60 + 1.5, row - 0.39, "task", ha="left", va="bottom", fontsize=8)
    ax.set_yticks(range(len(R)), [f"{ARMS[r['arm']][0]} · seed {r['k']}" for r in R])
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


def page(R, V, out):
    e = html.escape
    (model,) = {r["model"] for r in R}
    rows = "".join(f"<tr><td>{e(ARMS[r['arm']][0])}</td><td>{r['k']}</td><td>{r['in_basket']}/10</td><td>{r['first']}</td>"
                   f"<td>{r['bt'] / 60:.0f}</td><td>{r['task_min']:.0f}</td><td><a href='chat.html?run={r['run']}'>conversation</a></td></tr>" for r in R)
    vids = "".join(
        f"<h3>{e(ARMS[r['arm']][0])} · seed {r['k']} · {r['in_basket']}/10 in the basket</h3>"
        + (f"<p class='note'>{V[r['run']]['rehearsed']} of its {V[r['run']]['commands']} task-phase arm commands were rehearsed with the "
           "identical command in its reconstruction world first.</p>" if r["arm"] == "model" else "")
        + f"<video controls preload='metadata' src='videos/{r['run']}.mp4'></video>" for r in R)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Basket Throw Comparison</title><link rel="stylesheet" href="style.css">
<style>img.fig,video{{width:100%;border-radius:8px;background:#000}} img.fig{{background:#fff}} td,th{{padding:4px 10px}}</style></head>
<body><main>
<h1>Basket throw: skills (minimal prompt) vs world model</h1>
<p>Six strict runs, all <code>{e(model)}</code>, each one agent alone in an isolated container. A Franka explores a hidden
scene for up to 3 h with resets allowed. Then a 114 mm basket appears at a seeded spot out of reach, and the agent has 90 min to throw
10 balls into it, with no resets. Both arms use the same three basket seeds.</p>
<ul><li><b>World model</b> (wave 36): the standard prompt, plus a reconstruction world that runs its own model. Its task statement tells it to
plan each throw in its reconstruction first and to execute a throw on the real scene only once the reconstruction predicts it lands in the
basket.</li>
<li><b>Skills, minimal prompt</b> (wave 37): no reconstruction world and no MuJoCo or "build a model" wording. It has a code channel instead
of the sequence tool, and it practises on the real scene.</li></ul>
<p class="note">The two arms differ in more than one factor: prompt, tools and the reconstruction world. Three seeds per arm.</p>
<h2>1 · Outcomes</h2><img class="fig" src="figs/outcomes.png" alt="outcome bar plots">
<table><tr><th>arm</th><th>seed</th><th>in basket</th><th>throws to first basket</th><th>explore (min)</th><th>task (min)</th><th></th></tr>{rows}</table>
<h2>2 · Balls in the basket during the task phase</h2><img class="fig" src="figs/cumulative.png" alt="cumulative balls in basket">
<p class="note">Each throw is placed at the run-clock moment its outcome was decided: the first recorded frame at the scene time
<code>sim2sim.throw</code> assigns it. Filled circles mark baskets and crosses mark misses. The run clock includes the model's thinking
between throws.</p>
<h2>3 · What the agents were doing</h2><img class="fig" src="figs/timeline.png" alt="run clock by activity">
<p class="note">Each row is one run on the run clock, coloured by what the agent was doing; the categories and colours are the same as in
the results reports. The bold black line on each row is the moment it began the task phase: explore is to the left, task to the right.
Model thinking is time waiting for the model's reply. Own simulation and other scripts are time inside its bash commands. Acting is
controller actions in the real scene or in its reconstruction world. Very short blocks may be too thin to see at this scale.</p>
<h2>4 · Task-phase videos</h2>
<p class="note">Every frame comes from the run's verified audit; nothing is simulated or rendered for these videos. Playback is in scene
time: the long pauses while the agent thinks are cut, and the header shows the run clock. For the world model, each real command is shown
beside the reconstruction-world rehearsal of the identical command, aligned in scene time from the command's start; the right-hand caption
gives the run minute of that rehearsal. The rehearsal ran in the agent's own model, from that world's state at the time, so the two
starting states can differ. Each pane shows the camera view the agent had chosen in that world, so the two views can differ too. During
a camera or observe action the right pane keeps the last rehearsal frame, dimmed.</p>
{vids}
<h2>5 · Full conversations</h2>
<p>{" · ".join(f"<a href='chat.html?run={r['run']}'>{e(ARMS[r['arm']][0])} seed {r['k']}</a>" for r in R)}</p>
<p class="note">Everything each model received and returned, in order, with the images it was given.</p>
</main></body></html>
""")
    (out / "names.js").write_text("window.NAMES=" + json.dumps({r["run"]: [f"{ARMS[r['arm']][0]} · basket seed {r['k']}", r["model"]] for r in R}) + ";\n")
    shutil.copy(ROOT / "experiments/validation/throw-package-chat.html", out / "chat.html")
    shutil.copy(ROOT / "experiments/validation/throw-package-chat.js", out / "chat-view.js")
    shutil.copy(STYLE, out / "style.css")


def main():
    out = Path(sys.argv[1])
    assert not out.exists(), out
    for sub in ("figs", "videos", "runs"):
        (out / sub).mkdir(parents=True)
    outcomes = {Path(x["run"]).name: x for f in OUTCOMES for x in map(json.loads, f.read_text().splitlines())}
    R = [load(arm, k, run, outcomes) for arm, k, run in RUNS]
    fig_outcomes(R, out / "figs")
    fig_cumulative(R, out / "figs")
    fig_timeline(R, out / "figs")
    for r in R:
        (src,) = [d / r["run"] for d in CHATS if (d / r["run"] / "chat.js").is_file()]
        shutil.copytree(src, out / "runs" / r["run"])
    V = {r["run"]: video(r, out / "videos") for r in R}
    page(R, V, out)
    print(shutil.make_archive(str(out), "zip", out.parent, out.name))


if __name__ == "__main__":
    main()
