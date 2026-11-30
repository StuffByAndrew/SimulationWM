"""Report spec: the experiments completed since the 2026-11-29 report: wave 38 (summary compaction vs self-edited CLM context), wave 34's last
level (real-time hand) with the whole wave, wave 37 (minimal-harness throw), wave 39 (toy bricks) and wave 40 (sticky dough), the last three as
skills (no reconstruction world) vs world model. Scoring reuses the 2026-11-29 report's families; task levels are judged by their outcome
scans (sim2sim.throw / bricks / dough). Run-clock breakdowns use the builder's own measured categories (build-results-report.run_time).
Build: .venv/bin/python experiments/validation/build-results-report.py data experiments/validation/report-spec-20261130-latest.py \\
           experiments/reports/report-work-20261130-latest experiments/reports/results-latest-20261130 ; then `text` and `zip`."""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

VAL = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, VAL / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N = _load("newest_spec", "report-spec-20261129-newest.py")
BLD = _load("builder", "build-results-report.py")  # run_time, trace_stats and the script-kind rules, exactly as the builder measures them
P, B = N.P, N.B
WORK, NWORK = B.MAIN / "reports" / "report-work-20261130-latest", N.WORK
TIME_TRACES = B.MAIN / "reports" / "report-work-20261129-time" / "traces"  # the builder's rescan (with action ends) of earlier runs
L = lambda s: s


def latest(stem):
    """The highest-numbered completed copy of a run stem, in any experiment root."""
    hits = sorted((d for root in B.RUN_ROOTS for d in root.glob(f"{stem}-202611[23][0-9]-00[0-9]")
                   if json.loads((d / "status.json").read_text())["status"] == "completed"), key=lambda d: d.name[-12:])
    assert hits, stem
    return hits[-1].name


# ---------------- runs ----------------
W38_LEVELS = ["tetra-spring-k", "marble-heavy-hint", "latch-out"]
W38 = {(lv, arm): latest(f"w38-{lv}-{arm}") for lv in W38_LEVELS for arm in ("summary", "clm")}
W34 = {lv: latest(f"w34-{lv}-realtime") for lv in ("latch-out", "hand-smooth-mesh", "marble-heavy-hint", "tetra-spring-k")}
CONTROL = {lv: N.W33[(lv, "control")] for lv in set(W38_LEVELS) | set(W34)}
W37 = {k: f"w37-throw-skills-minimal-{k}-20261129-001" for k in (1, 2, 3)}
W36 = {(c, k): N.THROW[(36, c, k)] for c in ("skills", "model") for k in (1, 2, 3)}
BRICKS = {(c, k): latest(f"w39-bricks-{c}-{k}") for c in ("skills", "model") for k in (1, 2, 3)}  # skills-2: the -002 rerun (NaN-client fix)
DOUGH = {(c, k): latest(f"w40-dough-{c}-{k}") for c in ("skills", "model") for k in (1, 2, 3)}
DOUGH_REF = {1: ("move −x", 0.20, 0.89), 2: ("move (−x +y)", 0.06, 0.67), 3: ("move −y", 0.20, 0.80)}  # docs/level-designs/dough-shaping-20261130.md
NO_SCENE = {BRICKS[("model", k)] for k in (1, 2, 3)} | {DOUGH[("model", k)] for k in (1, 2, 3)}  # judged by their task outcome
ARM38 = {"summary": "summary compaction", "clm": "CLM self-edited context"}

NAMES = {}
for (lv, arm), r in W38.items():
    NAMES[r] = (N.LEVEL_NAME[lv], f"wave 38: {ARM38[arm]}")
for lv, r in W34.items():
    NAMES[r] = (N.LEVEL_NAME[lv], "wave 34: real-time reference world")
for lv, r in CONTROL.items():
    NAMES[r] = (N.LEVEL_NAME[lv], "wave 33 control (summary compaction, lock-step)")
for k in (1, 2, 3):
    NAMES[BRICKS[("model", k)]] = ("Toy bricks", f"world model, task {k}")
    NAMES[DOUGH[("model", k)]] = ("Sticky dough", f"world model, task {k}")
ORDER = list(NAMES)
TRACE_ONLY = list(W37.values()) + [W36[(c, k)] for c in ("skills", "model") for k in (1, 2, 3)] + [BRICKS[("skills", k)] for k in (1, 2, 3)] + \
             [DOUGH[("skills", k)] for k in (1, 2, 3)]  # no submissions (or judged elsewhere): run-clock breakdown only

# ---------------- inputs ----------------
SUMMARIES = tuple((f, set(NAMES)) for d in ("latestrun", "newestrun") for f in sorted((B.MAIN / "validation").glob(f"results-{d}-*.json")))
INVALID, CONTINUATIONS, COMPARISONS, NOTE_FLAGS, EXAMPLES, VIEWER, FIGURES = set(), {}, {}, {}, {}, {}, {}
MODELS = (NWORK / "models.json", NWORK / "models-2.json", WORK / "models.json", WORK / "models-w40.json")
CHECKPOINTS = (NWORK / "checkpoints-cost.json", NWORK / "checkpoints-2.json", WORK / "checkpoints.json", WORK / "checkpoints-w40.json")
TRACES, CHAT = (TIME_TRACES, WORK / "traces"), (NWORK / "chat", WORK / "chat")
VENDOR, TOOLS, EDITS = B.VENDOR, B.TOOLS, WORK / "edits.json"
RECORDINGS = B.recordings(NAMES)
extra_metrics, METRICS = N.extra_metrics, N.METRICS


def estimates(run, source, m, default):
    """Task levels (bricks, dough) are judged by their outcome scans, not as reconstructions: no mass or stiffness estimates."""
    return {} if run in NO_SCENE else N.estimates(run, source, m, default)
THROWS = N.THROWS | {Path(x["run"]).name: x for x in map(json.loads, (B.MAIN / "validation" / "w37-throw" / "throw-outcomes-20261129.jsonl").read_text().splitlines())}
BRICKS_OUT = {Path(x["run"]).name: x for f in (B.MAIN / "validation" / "w39-bricks" / "bricks-outcomes-20261130.jsonl", WORK / "bricks-outcomes-w39-skills-2-002.jsonl")
              for x in map(json.loads, f.read_text().splitlines())}
DOUGH_OUT = {Path(x["run"]).name: x for x in map(json.loads, (WORK / "dough-outcomes-w40.jsonl").read_text().splitlines())}
for d, runs in ((THROWS, W37.values()), (BRICKS_OUT, BRICKS.values()), (DOUGH_OUT, DOUGH.values())):
    assert set(runs) <= set(d), set(runs) - set(d)


def clock(run):
    """Run-clock seconds per builder TIME category, measured from the run's audit trace with the builder's own rules."""
    trace = json.loads(next(d / f"{run}.json" for d in TRACES if (d / f"{run}.json").is_file()).read_text())
    kinds = [BLD.TAX.script_kind(s["call"]) for s in BLD.trace_stats(trace, {})["scripts"]]
    return BLD.run_time(trace, kinds)[0]


CLOCK = {r: clock(r) for r in TRACE_ONLY + list(NAMES)}
META = dict(title="sim2sim results, 30 November 2026: context management, real time, and skills vs world models",
            subtitle=L("Every strict run completed since the 2026-11-29 report · Gemini 4 Neon · one run per condition (three tasks per condition for "
                       "the throw, bricks and dough levels) · each run is one agent working alone in an isolated container on a hidden MuJoCo scene"),
            intro=L("<h2 style='border:0;margin-top:20px'>What this covers</h2><p>Wave 38 asks whether letting the agent edit its own context (CLM) beats "
                    "the harness's summary compaction. Wave 34 is now complete with its hand level. Waves 37, 39 and 40 ask whether an agent that builds "
                    "a world model does a physical task better than one that only practises: throwing into a small basket (wave 37 reruns the practice "
                    "arm with a minimal prompt), assembling toy bricks, and shaping sticky dough. One run per condition: differences are early "
                    "observations, not findings.</p>"))
GLOSSARY = [
    ("Last / at matched minutes / at matched tokens", "A run's last scored submission; its last one by the comparison's common run-clock minute; its last one "
     "before the common number of model tokens."),
    ("Skills arm", "No reconstruction world: the agent explores the real scene, then does the task. World-model arm: a reconstruction world in both phases."),
    ("Normalised IoU", "Dough: (final IoU − the lump's starting IoU) ÷ (a scripted shaper's IoU − starting IoU), per task shape; the scripted shaper "
                       "reads private state, so it is a feasibility point, not a ceiling."),
    ("Own simulation", "The builder's measured run-clock category 'Running its own simulation': time inside bash commands that run MuJoCo locally."),
]


def strategy(ctx):
    return dict(answer=L("Behaviour findings are in each section; the run pages have every conversation and a scrubbable recording."))


def methods(ctx):
    return ["<b>Strict runs only</b>, each completed; reruns of infrastructure-killed attempts replace them (w39-bricks-skills-2 uses its -002 rerun).",
            "<b>Scores</b>: reconstruction levels as in the 2026-11-29 report (wave 33 primary metrics; the spring level by cluster mass, as its COM "
            "error counts a table body). Task levels by their post-run scans: <code>sim2sim.throw</code>, <code>sim2sim.bricks</code>, "
            "<code>sim2sim.dough</code>.",
            "<b>Run-clock breakdown</b>: the builder's measured categories from each run's audit trace, also for runs without submissions.",
            "<b>n = 1 per condition.</b>"]


def sections(ctx):
    R = ctx.runs
    blk = lambda **kw: kw
    lnk = lambda r, t=None: f"<a href='run.html?run={r}'>{t or R[r]['condition']}</a>" if r in R else (t or r)
    num = lambda v, d=3: "—" if v is None else f"{v:.{d}g}"
    pct = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    err = lambda k, v: None if v is None else 1 - v if k == "bottle_agree" else abs(v - 1) if k.startswith("r:") else v
    last = lambda r, k: next((u["m"].get(k) for u in reversed(R[r]["subs"]) if u["m"].get(k) is not None), None)
    at = lambda r, k, axis, limit: next((u["m"].get(k) for u in reversed(R[r]["subs"]) if u[axis] <= limit and u["m"].get(k) is not None), None)
    ended = lambda r: {"agent_finish": "finished", "wall_deadline": "wall limit", "budget_suspended": "stopped at 4 h"}.get(R[r]["reason"], R[r]["reason"])
    share = lambda r, k: CLOCK[r][k] / sum(CLOCK[r].values())
    mins = lambda r: sum(CLOCK[r].values()) / 60
    counters = {}

    def cap(kind, text):
        counters[kind] = counters.get(kind, 0) + 1
        return blk(type="html", html=f"<p class='caption'><b>{kind} {counters[kind]}.</b> {text}</p>")

    table = lambda head, rows: blk(type="table", head=head, rows=rows)
    sec, n = [], [0]

    def section(sid, nav, title, answer, blocks):
        n[0] += 1
        sec.append(dict(id=sid, nav=nav, tag=None, title=f"{n[0]} · {title}", q=None, answer=answer, blocks=blocks))

    def compare(runs, key):
        bt, bk = min(R[r]["wall_min"] for r in runs), min(R[r]["final_mtok"] for r in runs)
        return {r: (err(key, last(r, key)), err(key, at(r, key, "t", bt)), err(key, at(r, key, "mtok", bk))) for r in runs}

    triple = lambda v: " / ".join(num(z) for z in v)
    time_cols = lambda r: [f"{mins(r):.0f}", pct(share(r, "model")), pct(share(r, "local_sim")), pct(share(r, "bash")), pct(share(r, "real"))]
    time_head = ["run-clock min", "model thinking", "own simulation", "other scripts", "acting on the real scene"]

    # ---- 1 · wave 38 context management
    rows, clm_wins = [], 0
    for lv in W38_LEVELS:
        key, key2 = N.PRIMARY[lv]
        runs = {"summary": W38[(lv, "summary")], "clm": W38[(lv, "clm")], "control": CONTROL[lv]}
        vals = compare(list(runs.values()), key)
        clm_wins += vals[runs["clm"]][0] is not None and vals[runs["summary"]][0] is not None and vals[runs["clm"]][0] < vals[runs["summary"]][0]
        for a, r in runs.items():
            rows.append([N.LEVEL_NAME[lv] if a == "summary" else "", lnk(r, ARM38.get(a, "wave 33 control (summary, 2nd sample)")), ended(r),
                         f"{R[r]['wall_min']:.0f}", str(R[r]["submissions"]), triple(vals[r]), num(err(key2, last(r, key2)))])
    section("context", "Context", f"Self-edited (CLM) context vs summary compaction: CLM ended lower on {clm_wins} of {len(W38_LEVELS)} levels",
            L("Wave 38: each level's wave 33 control with only the context management changed. Summary: the harness compacts old turns into a summary at "
              "100K tokens. CLM: the agent edits its own context within the same budget. The wave 33 control is a second summary sample, so the spread "
              "between the two summary runs shows how much a single run varies. The harness engineer owns this wave's analysis; this is the "
              "results table."),
            [cap("Table", L("<b>Per level</b>: primary error (spring level: cluster mass |÷ true − 1|; box: COM path over 4 throws, mm; latch: "
                            "force-profile error) last / at matched minutes / at matched tokens, and the secondary error at the last submission.")),
             table(["level", "run", "ended", "minutes", "submissions", "primary error", "secondary error"], rows)])

    # ---- 2 · wave 34 real time, all four levels
    rows, rt_better = [], 0
    for lv, r in W34.items():
        c = CONTROL[lv]
        key = N.PRIMARY[lv][0]
        vals = compare([c, r], key)
        rt_better += vals[r][0] is not None and vals[c][0] is not None and vals[r][0] < vals[c][0]
        for arm, run in (("lock-step (wave 33 control)", c), ("real time", r)):
            rows.append([N.LEVEL_NAME[lv] if run == c else "", lnk(run, arm), ended(run), f"{R[run]['wall_min']:.0f}", str(R[run]["submissions"]), triple(vals[run]),
                         pct(share(run, "real"))])
    section("realtime", "Real time", f"Real-time reference world, all four levels: lower primary error than lock-step on {rt_better} of {len(W34)}",
            L("Wave 34 keeps the hidden scene moving at wall-clock rate while the agent reasons (its own model stays lock-step); everything else equals the "
              "wave 33 control. The hand level finished after the previous report; the other three are repeated here so the wave reads as a whole."),
            [cap("Table", L("<b>Lock-step vs real time</b>: primary error last / at matched minutes / at matched tokens, and the share of run clock spent "
                            "acting on the real scene.")),
             table(["level", "run", "ended", "minutes", "submissions", "primary error", "acting on the real scene"], rows)])

    # ---- 3 · wave 37 minimal-harness throw
    rows = []
    for k in (1, 2, 3):
        for label, r in (("w37 minimal prompt + code channel", W37[k]), ("w36 skills (standard prompt + sequence tool)", W36[("skills", k)]),
                         ("w36 world model", W36[("model", k)])):
            o = THROWS[r]
            rows.append([str(k) if label.startswith("w37") else "", label, f"{o['in_basket']}/{o['throws_attempted']}", "yes" if o["first_throw_success"] else "no",
                         str(N.first_hit(o) or "never"), f"{o['time_per_throw_s']:.2f} s"] + time_cols(r))
    pool = {c: sum(THROWS[r]["in_basket"] for r in runs) for c, runs in (("w37", W37.values()), ("skills", [W36[("skills", k)] for k in (1, 2, 3)]),
                                                                         ("model", [W36[("model", k)] for k in (1, 2, 3)]))}
    sim = {c: float(np.mean([share(r, "local_sim") for r in runs])) for c, runs in (("w37", W37.values()), ("skills", [W36[("skills", k)] for k in (1, 2, 3)]),
                                                                                     ("model", [W36[("model", k)] for k in (1, 2, 3)]))}
    section("minimal", "Minimal throw", f"Minimal-harness throw: {pool['w37']}/30 in the small basket, vs {pool['skills']}/30 (w36 skills) and "
                                        f"{pool['model']}/30 (w36 world model)",
            L("Wave 37 reruns the wave 36 skills arm (114 mm basket, same seeds) with a minimal prompt: no MuJoCo or 'build models' wording, no submit, "
              "no robot fixture files, and a code channel instead of the sequence tool. It changes the prompt framing and the tool together, so it is a "
              "contrast of harnesses, not a single factor. Mean share of run clock spent running its own simulation: "
              f"w37 {sim['w37']:.0%}, w36 skills {sim['skills']:.0%}, w36 world model {sim['model']:.0%}."),
            [cap("Table", L("<b>Per seed</b>: balls in the basket, first throw, throws to the first hit and time per throw; then the measured run-clock "
                            "breakdown (builder categories).")),
             table(["seed", "condition", "in basket", "first in", "throws to first hit", "s/throw"] + time_head, rows)])

    # ---- 4 · wave 39 toy bricks
    rows, tot = [], {}
    for k in (1, 2, 3):
        for c in ("model", "skills"):
            r = BRICKS[(c, k)]
            o = BRICKS_OUT[r]
            tot.setdefault(c, [0, 0])
            tot[c][0] += o["correct"]
            tot[c][1] += o["targets"]
            rows.append([str(k) if c == "model" else "", lnk(r, "world model" if c == "model" else "skills"), f"{o['correct']}/{o['targets']}", "yes" if o["complete"] else "no",
                         f"{o['task_wall_seconds'] / 60:.0f}", "—" if o["first_correct_s"] is None else f"{o['first_correct_s'] / 60:.0f} min",
                         str(len(o["extra_on_baseplate"]))] + time_cols(r))
    section("bricks", "Toy bricks", f"Toy bricks: world model {tot['model'][0]}/{tot['model'][1]} target bricks correct vs skills {tot['skills'][0]}/{tot['skills'][1]}",
            L("Wave 39: assemble a target from 12 contact-only press-fit bricks after a 3 h exploration (no resets in the 1.5 h task phase). World model: "
              "standard prompt, reconstruction world in both phases. Skills: minimal prompt, no reconstruction world. A brick counts when it is placed and "
              "clutched at the end. The skills runs each had a brick correct at some point that did not stay correct. w39-bricks-skills-2 is its -002 rerun: "
              "the first attempt ended when the agent's own code sent a NaN, an infrastructure fault since fixed."),
            [cap("Table", L("<b>Per task</b>: target bricks correct, complete, task-phase minutes, time to the first correct brick, extra bricks on the "
                            "baseplate; then the measured run-clock breakdown.")),
             table(["task", "run", "correct", "complete", "task min", "first correct", "extra bricks"] + time_head, rows)])

    # ---- 5 · wave 40 sticky dough
    rows, norm = [], {}
    for k in (1, 2, 3):
        shape, start, scripted = DOUGH_REF[k]
        for c in ("model", "skills"):
            r = DOUGH[(c, k)]
            o = DOUGH_OUT[r]
            z = (o["iou"] - start) / (scripted - start)
            norm.setdefault(c, []).append(z)
            rows.append([f"{k}: {shape}" if c == "model" else "", lnk(r, "world model" if c == "model" else "skills"), f"{o['iou']:.2f}", f"{z:.2f}",
                         f"{o['best_iou']:.2f}", f"{o['time_to_best_iou_s']:.0f} / {o['scene_seconds']:.0f}", f"{o['off_table']:.0%}", str(o["scraper_visits"])] + time_cols(r))
    section("dough", "Sticky dough", f"Sticky dough: mean normalised IoU world model {np.mean(norm['model']):.2f} vs skills {np.mean(norm['skills']):.2f}",
            L("Wave 40: push a lump of 116 adhesive dough particles into a target shape with a Franka and a scraper blade, after a 3 h exploration (no "
              "resets in the task phase). Arms as in wave 39. Neither arm is told the dough sticks. IoU is on the target grid; normalised IoU rescales it "
              "between the lump's starting overlap (0) and a scripted shaper's result (1). Caveats under the builder's review: IoU is quantised (about "
              "0.1 per grid cell), one world-model run's best IoU of 1.0 came within the task's first second, and one skills run lost about half its "
              "dough off the table."),
            [cap("Table", L("<b>Per task</b>: final IoU, normalised IoU, best IoU during the task, scene seconds to reach it / scene seconds of the whole task phase (the task phase is short in scene time; "
                            "the rest of its wall time is thinking), share of dough particles off the table at the end, scraper visits (no run used the scraper);"
                            "then the measured run-clock breakdown.")),
             table(["task", "run", "final IoU", "normalised", "best IoU", "scene s to best / task", "off table", "scraper visits"] + time_head, rows)])

    sec.append(dict(id="runs", nav="A1", appendix=True, tag=None, title="A1 · All runs", q=None, answer=None,
                    blocks=[blk(type="html", html="<p>Click a name for its page: conversation, images the model received and a scrubbable recording.</p>"), blk(type="runs")]))
    return sec
