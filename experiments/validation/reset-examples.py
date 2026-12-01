"""Researcher-only examples page for the reset study (reset-study.py): what each reset purpose looks like, and what resets did on each
level where they helped, each shown as the agent's own conversation and the recorded frames of the same minutes.

usage: .venv/bin/python experiments/validation/reset-examples.py WORK_DIR OUT_DIR
WORK_DIR holds reset-study's resets.jsonl, labels.jsonl and helped.json. OUT_DIR is the study folder holding the two figures; the
script adds index.html and clips/.

A moment's window runs from BACK replies before the chosen model reply to the reply after it, so it covers what led to the reset and
the actions the reply issued. The excerpt shows those replies, their tool calls and the text of their tool results (images left out).
Clips are cut from run-video.py's recordings: the frames the run recorded, in the agent's own camera, at 10 frames per second, with
the run-clock minute drawn on each frame. Nothing is simulated or rendered here."""
import html
import shutil
import importlib.util
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rs", HERE / "reset-study.py")
RS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RS)
REC_ROOTS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments/recordings"),
             Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments/recordings"), Path("/n/home00/aejxie/sim2sim/experiments/recordings")]
MAX_FRAMES = 600
NAMES = {k: n for k, n, _ in RS.REASONS} | {RS.NOISE[0]: RS.NOISE[1]}

# reason -> labelled items (resets.jsonl ids) shown as examples of that purpose
PURPOSE = {"repeat": ["w25-hand-prism-control-20261127-001#7", "w32-bottle-empty-1grasp-20261127-001#53"],
           "head_to_head": ["w22-cloth-holes-neon-20261119-001#61", "w25-hand-prism-control-20261127-001#134"],
           "recover": ["w11-tetra-spring-k-neon-20261119-001#56", "w19-marble-heavy-hint-neon-20261119-001#108"],
           "irreversible": ["w32-bottle-empty-1grasp-20261127-001#39", "w20-latch-out-neon-20261119-001#12"]}
# helped level -> (run, minute of the reply, caption): the run with resets first, then the run without (minutes from helped.json)
LEVEL = {"cloth-holes": [("w22-cloth-holes-neon-20261119-001", 38.7, "With resets: a fresh flat cloth before each grasp probe at a new spot"),
                         ("w31-cloth-holes-noreset-20261125-003", 29.3, "Without resets: it drops the cloth once, and the cloth stays crumpled")],
         "marble-heavy-hint": [("w19-marble-heavy-hint-neon-20261120-001", 116.6, "With resets: it risks inverting the box to −90° and −120°"),
                               ("w31-marble-heavy-hint-noreset-20261125-003", 106.3, "Without resets: every experiment is checked offline to be drop-free first")],
         "cube-spring-block-mjcf": [("w26-cube-spring-block-mjcf-20261123-001", 109.5, "With resets: it weighs the cube on its spring scale (0.0480 kg)"),
                                    ("w31-cube-spring-block-mjcf-noreset-20261125-002", 81.7, "Without resets: a spring launch has thrown the cube off the table")],
         "cube-spring": [("w29-cube-spring-neon-20261127-001", 38.3, "With resets: one weighing, 0.04813 kg"),
                         ("w31b-cube-spring-noreset-20261129-002", 63.9, "Without resets: one weighing, 0.0485 kg")],
         "tetra-spring-block": [("w29-tetra-spring-block-neon-20261127-001", 21.4, "With resets: it re-seats the scale at rest before each calibration"),
                                ("w31b-tetra-spring-block-noreset-20261129-002", 19.8, "Without resets: the block bounced off the oscillating plate")],
         "hand-prism": [("w25-hand-prism-control-20261127-001", 5.3, "With resets: one finger at a time, resetting between fingers"),
                        ("w31b-hand-prism-noreset-20261129-002", 50.3, "Without resets: its probes have nudged and rotated the prism")],
         "bottle-empty-1grasp": [("w32-bottle-empty-1grasp-20261127-001", 43.0, "With resets: a push-depth sweep on a fresh locked bottle each time"),
                                 ("w31b-bottle-empty-1grasp-noreset-20261129-002", 57.8, "Without resets: one push opens the bottle and the cap falls off")]}


def recording(run):
    (d,) = [r / run for r in REC_ROOTS if (r / run / "recording.json").is_file()]
    return d, json.loads((d / "recording.json").read_text())


def turns(run):
    """Model calls with a reply, as in the chat extract, minus context-summary requests."""
    return [t for t in RS.chat(run)["turns"] if t.get("reply") and not t.get("compaction")]


def content(c, limit):
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
    c = c or ""
    return c if len(c) <= limit else c[:limit] + f" … [{len(c) - limit} more characters]"


def excerpt(T, lo, hi):
    """HTML of replies lo..hi: each reply's text and tool calls, then the text of its tool results (from the next call's messages)."""
    e, out = html.escape, []
    for i in range(lo, hi + 1):
        r = T[i]["reply"]
        out.append(f"<div class='msg assistant'><span class='role assistant'>model · min {r['t'] / 60:.1f}</span>"
                   f"<div class='pre'>{e(content(r.get('content'), 1500))}</div>" +
                   "".join(f"<div class='call'><span class='role tool'>{e(c['name'])}</span><div class='pre code'>{e(content(c.get('arguments', ''), 900))}</div></div>"
                           for c in r.get("tool_calls") or []) + "</div>")
        if i + 1 < len(T):
            for m in T[i + 1]["new"]:
                if m["role"] == "tool":
                    out.append(f"<div class='msg tool'><span class='role tool'>tool result</span><div class='pre'>{e(content(m['content'], 600))}</div></div>")
    return "".join(out)


def clip(run, t0, t1, out, name):
    """Recorded frames of each world between run-clock seconds t0 and t1, as MP4s with the minute drawn on; {world: file}."""
    d, D = recording(run)
    files = {}
    for world, W in D["worlds"].items():
        idx = [i for i, t in enumerate(W["t"]) if t0 <= t <= t1]
        if not idx:
            continue
        keep = set(idx if len(idx) <= MAX_FRAMES else [idx[int(j)] for j in np.linspace(0, len(idx) - 1, MAX_FRAMES)])
        path = out / f"{name}-{world}.mp4"
        writer = imageio.get_writer(path, fps=10, codec="libx264", macro_block_size=16,
                                    ffmpeg_params=["-crf", "24", "-movflags", "+faststart"])
        for i, frame in enumerate(imageio.get_reader(d / W["file"])):
            if i in keep:
                im = Image.fromarray(frame).resize((640, 480), Image.BICUBIC)
                ImageDraw.Draw(im).text((8, 6), f"{'real scene' if world == 'reference' else 'its reconstruction'} · min {W['t'][i] / 60:.1f}",
                                        fill="white", stroke_width=2, stroke_fill="black", font_size=20)
                writer.append_data(np.asarray(im))
            if i > max(keep):
                break
        writer.close()
        files[world] = path.name
    return files


def moment(run, reply, out, name, back=1):
    """Excerpt and clips from reply - back to reply + 1 of one run."""
    T = turns(run)
    lo, hi = max(0, reply - back), min(len(T) - 1, reply + 1)
    files = clip(run, T[lo]["reply"]["t"], T[hi]["reply"]["t"], out, name)
    vids = "".join(f"<figure><video controls preload='metadata' src='clips/{f}'></video><figcaption>"
                   f"{'real scene (hidden reference world)' if w == 'reference' else 'its reconstruction world (its own model)'}</figcaption></figure>"
                   for w, f in files.items())
    return (f"<div class='rec-panes'>{vids or '<p class=muted>No frames recorded in these minutes.</p>'}</div>"
            f"<details><summary>The conversation, minutes {T[lo]['reply']['t'] / 60:.1f}–{T[hi]['reply']['t'] / 60:.1f} "
            f"({hi - lo + 1} replies)</summary>{excerpt(T, lo, hi)}</details>")


def reply_at(run, minute):
    T = turns(run)
    i = min(range(len(T)), key=lambda j: abs(T[j]["reply"]["t"] / 60 - minute))
    assert abs(T[i]["reply"]["t"] / 60 - minute) < 1.0, (run, minute, T[i]["reply"]["t"] / 60)
    return i


def main(work, out):
    e = html.escape
    (out / "clips").mkdir(exist_ok=True)
    items = {x["item"]: x for x in map(json.loads, (work / "resets.jsonl").read_text().splitlines())}
    labels = {x["item"]: x for x in map(json.loads, (work / "labels.jsonl").read_text().splitlines())}
    helped = json.loads((work / "helped.json").read_text())
    purpose = []
    for reason, ids in PURPOSE.items():
        purpose.append(f"<h3>{e(NAMES[reason])}</h3>")
        for n, item in enumerate(ids):
            x, lab = items[item], labels[item]
            assert lab["reason"] == reason, (item, lab)
            run, reply = item.split("#")
            purpose.append(f"<div class='card'><p><b>{e(RS.LEVELS[x['level']][0])}</b> · <code>{e(run)}</code> · min {x['minute']} · "
                           f"{x['resets']} real-scene reset{'s' * (x['resets'] > 1)}<br><i>“{e(lab['evidence'])}”</i></p>"
                           f"{moment(run, int(reply), out / 'clips', f'{reason}-{n}')}</div>")
            print("example", reason, item, flush=True)
    levels = []
    for level, shots in LEVEL.items():
        h = helped[level]
        levels.append(f"<h3>{e(RS.LEVELS[level][0])}: {e(NAMES[h['reason']])}</h3><p>{e(h['explanation'])}</p>")
        for n, (run, minute, caption) in enumerate(shots):
            levels.append(f"<div class='card'><p><b>{e(caption)}</b> · <code>{e(run)}</code> · min {minute}</p>"
                          f"{moment(run, reply_at(run, minute), out / 'clips', f'{level}-{n}')}</div>")
        levels.append(f"<details><summary>Quoted evidence from both runs</summary><div class='pre'>{e(h['evidence'])}</div></details>")
        print("level", level, flush=True)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reset Study</title><link rel="stylesheet" href="style.css">
<style>img.fig{{width:100%;background:#fff;border-radius:8px}} .rec-panes{{display:flex;gap:10px;flex-wrap:wrap}}
.rec-panes figure{{flex:1 1 300px;margin:0}} video{{width:100%;background:#000;border-radius:6px}}</style></head>
<body><main>
<h1>Resets in the real scene: what they did</h1>
<p>Twelve levels, each run with resets allowed and with resets turned off in the hidden scene. Everything else is the same: Gemini 4
Neon strict runs, waves 31 and 31b. The figures and their numbers are explained in <code>README.md</code>.</p>
<img class="fig" src="reset-outcomes.png" alt="outcomes"><img class="fig" src="reset-reasons.png" alt="reasons">
<h2>What the purposes mean</h2>
<ul><li><b>Repeat a probe from the same start</b>: the agent puts the hidden scene back to its starting state so that its next experiment
(a touch, a lift, a push to a set depth) starts from a known state. That lets it repeat a measurement or change one thing at a time.</li>
<li><b>Same probe in the real scene and in its own model</b>: the agent writes its own command sequence and runs it twice from matching
starts, once in the hidden scene and once in its reconstruction world. The reconstruction world simulates only the MJCF model the agent
wrote and loaded with <code>load_reconstruction</code>. It then compares the two sets of images and readings itself.</li>
<li><b>Recover from a mishap</b>: something went wrong by accident (an object fell, rolled away or got stuck), and the reset puts it back.</li>
<li><b>Undo a deliberate irreversible probe</b>: the agent did something on purpose that cannot be undone by hand (opened the bottle,
pulled the key out of its track, dropped the object), and the reset restores the scene.</li></ul>
<p class="note"><b>Not the hidden evaluation.</b> The probes in these comparisons are the agent's own: you can see it write the sequence file
in the conversation. The evaluator's probes and scores sit in the private manifest and never reach the agent; it sees only its own
observations of the two worlds. Nothing here suggests the sandbox leaked.</p>
<h2>Examples of each purpose</h2>
<p class="note">Each example: the run, the minute and the labeller's quote. The clips are the frames the run recorded, in the agent's own
camera, from the reply before the reset to the reply after it. Below them is the conversation over the same minutes, with tool calls
and the text of their results.</p>
{''.join(purpose)}
<h2>What resets did on each level where they helped</h2>
<p class="note">For each level, the run with resets first and the run without resets second, at the moments the evidence points to.</p>
{''.join(levels)}
</main></body></html>
""")
    shutil.copy(RS.REPORTS / "results-latest-20261130/style.css", out / "style.css")
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
