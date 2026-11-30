"""Report spec: the experiments completed since the 2026-11-27 batch report: wave 33 (each harness aid alone), wave 34 (real-time reference
world), wave 31b (six more no-reset levels), waves 35/36 (two-phase basket throw, skills vs world model) and wave 30 (cable tangle).
Scoring reuses the batch report's families (report-spec-20261127-batch.py; wave 31b/33/34 runs are scored as their levels' original waves via
report-spec-20261114.family). Every number in the text is computed here from recorded data.
Build: .venv/bin/python experiments/validation/build-results-report.py data experiments/validation/report-spec-20261129-newest.py \\
           experiments/reports/report-work-20261129-newest experiments/reports/results-newest-20261129
       then `text` and `zip`."""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

VAL = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("batch_spec", VAL / "report-spec-20261127-batch.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
B, G = P.B, P.G
WORK = B.MAIN / "reports" / "report-work-20261129-newest"
PWORK = P.WORK  # the batch report's work folder (its runs are this report's baselines)
L = lambda s: s
NS = B.NETRUNS

# ---------------- runs ----------------
ARMS = ["control", "replay", "ledger", "skeptic", "coverage", "shortctx"]
ARM_NAME = {"control": "control (no aid)", "replay": "episode replay vs candidate", "ledger": "hypothesis ledger", "skeptic": "skeptic reviewer",
            "coverage": "coverage summary", "shortctx": "short context (50K)"}
W33_LEVELS = ["latch-out", "hand-smooth-mesh", "cloth-holes", "cube-spring-block-mjcf", "marble-heavy-hint", "tetra-spring-k", "bottle-contents-1grasp", "hand-spiky"]
LEVEL_NAME = {"latch-out": "Tunnel from outside: push-push latch", "hand-smooth-mesh": "Shadow hand: smooth convex shape", "cloth-holes": "Cloth: holes and cuts",
              "cube-spring-block-mjcf": "Cube on a spring, block mass stated", "marble-heavy-hint": "Sealed box, heavy ball",
              "tetra-spring-k": "Spring level (Franka), stiffness stated", "bottle-contents-1grasp": "Child-proof bottle with contents, 1 grasp",
              "hand-spiky": "Shadow hand: two cones", "tetra-spring": "Cluster on a spring, stiffness stated", "cube-spring": "Cube on a spring, stiffness stated",
              "tetra-spring-block": "Cluster on a spring, block mass stated", "hand-prism": "Shadow hand: prism", "bottle-empty-1grasp": "Child-proof bottle, empty, 1 grasp"}
# primary metric per level (wave 33 pre-registration; bottle: 1 - probe-outcome agreement), and a secondary one
PRIMARY = {"latch-out": ("fp_rel", "chamfer_mm"), "hand-smooth-mesh": ("hand_traj_mm", "chamfer_mm"), "cloth-holes": ("drop_chamfer_mm", "stiff_rel"),
           "cube-spring-block-mjcf": ("r:mass:cube", "r:stiffness"), "marble-heavy-hint": ("traj_mm", "r:mass"), "tetra-spring-k": ("r:mass:cluster", "com_mm"),  # COM error counts the table body every run added
           "bottle-contents-1grasp": ("bottle_agree", "bottle_angle_deg"), "hand-spiky": ("hand_traj_mm", "chamfer_mm"),
           "tetra-spring": ("r:mass:cluster", "r:stiffness"), "cube-spring": ("r:mass:cube", "r:stiffness"), "tetra-spring-block": ("r:mass:cluster", "r:stiffness"),
           "hand-prism": ("chamfer_mm", "hand_traj_mm"), "bottle-empty-1grasp": ("bottle_agree", "bottle_angle_deg")}


def latest(stem):
    """The highest-numbered completed copy of a run stem (later copies are reruns of infrastructure-killed attempts), in any experiment root:
    finished runs move from netscratch to lab."""
    hits = sorted((d for root in B.RUN_ROOTS for d in root.glob(f"{stem}-2026112[89]-00[0-9]")
                   if json.loads((d / "status.json").read_text())["status"] == "completed"), key=lambda d: d.name[-12:])
    return hits[-1].name if hits else None


W33 = {(lv, arm): latest(f"w33-{lv}-{arm}") for lv in W33_LEVELS for arm in ARMS}
W33_PENDING = sorted(f"w33-{lv}-{arm}" for (lv, arm), r in W33.items() if r is None)
W34 = {lv: latest(f"w34-{lv}-realtime") for lv in ("latch-out", "hand-smooth-mesh", "marble-heavy-hint", "tetra-spring-k")}
W34_PENDING = sorted(f"w34-{lv}-realtime" for lv, r in W34.items() if r is None)
W31B_BASE = {"tetra-spring": "w29-tetra-spring-neon-20261127-001", "cube-spring": "w29-cube-spring-neon-20261127-001",
             "tetra-spring-block": "w29-tetra-spring-block-neon-20261127-001", "hand-prism": "w25-hand-prism-control-20261127-001",
             "hand-spiky": "w25-hand-spiky-control-20261127-001", "bottle-empty-1grasp": "w32-bottle-empty-1grasp-20261127-001"}
W31B = {lv: latest(f"w31b-{lv}-noreset") for lv in W31B_BASE}
assert all(W31B.values()), W31B
CABLE = {(lv, arm): f"w30-cable-{lv}-{arm}-20261129-001" for lv in ("knot", "pair") for arm in ("base", "two", "mjcf")}
CABLE_NAME = {"base": "parameter answer, 1 grasp", "two": "parameter answer, 2 grasps", "mjcf": "full MJCF scene, 1 grasp"}
THROW = {(w, c, k): f"w{w}-throw-{c}-{k}-20261129-001" for w in (35, 36) for c in ("skills", "model") for k in (1, 2, 3)}
NO_SCENE = {CABLE[(lv, a)] for lv in ("knot", "pair") for a in ("base", "two")} | \
           {r for (w, c, k), r in THROW.items() if c == "model"}  # throw world models: judged by their throws, not as reconstructions

NAMES = {}
for (lv, arm), r in W33.items():
    if r:
        NAMES[r] = (LEVEL_NAME[lv], f"wave 33: {ARM_NAME[arm]}")
for lv, r in W34.items():
    if r:
        NAMES[r] = (LEVEL_NAME[lv], "wave 34: real-time reference world")
for lv, r in W31B.items():
    NAMES[r] = (LEVEL_NAME[lv], "wave 31b: no resets")
    NAMES[W31B_BASE[lv]] = (LEVEL_NAME[lv], "baseline with resets (batch report)")
for (lv, arm), r in CABLE.items():
    NAMES[r] = (f"Cable: {'one knotted cable' if lv == 'knot' else 'cable + hidden closed loop'}", CABLE_NAME[arm])
for (w, c, k), r in THROW.items():
    if c == "model":  # the skills arm has no reconstruction world and makes no submission by design: reported from its throw outcomes
        NAMES[r] = (f"Basket throw ({'200' if w == 35 else '114'} mm basket)", f"world model, basket seed {k}")
ORDER = list(NAMES)
for r in NAMES:
    assert json.loads((B.RUN(r) / "status.json").read_text())["status"] == "completed", r

# ---------------- inputs ----------------
SUMMARIES = tuple((f, set(NAMES)) for d in ("newestrun", "batchrun") for f in sorted((B.MAIN / "validation").glob(f"results-{d}-*.json")))
INVALID, CONTINUATIONS, COMPARISONS, NOTE_FLAGS, EXAMPLES, VIEWER, FIGURES = set(), {}, {}, {}, {}, {}, {}
MODELS = (PWORK / "models.json", WORK / "models.json", WORK / "models-2.json")  # -2: runs that completed after the first extraction
CHECKPOINTS = (PWORK / "checkpoints-cost.json", WORK / "checkpoints-cost.json", WORK / "checkpoints-2.json")  # baselines from the batch index (disjoint)
TRACES, CHAT = (PWORK / "traces", WORK / "traces"), (PWORK / "chat", WORK / "chat")
VENDOR, TOOLS, EDITS = B.VENDOR, B.TOOLS, WORK / "edits.json"
RECORDINGS = B.recordings(NAMES)
THROWS = {Path(x["run"]).name: x for f in (B.MAIN / "validation" / "w35-throw" / "throw-outcomes-20261129.jsonl", B.MAIN / "validation" / "w36-throw" / "throw-outcomes-20261129.jsonl")
          for x in map(json.loads, f.read_text().splitlines())}  # python -m sim2sim.throw
assert set(THROW.values()) <= set(THROWS), set(THROW.values()) - set(THROWS)
def first_hit(o):
    """Throws until the first ball in the basket, from the per-throw outcomes (the wave-35 scan predates the field; where present it must agree)."""
    n = next((i + 1 for i, t in enumerate(o["throws"]) if t["outcome"] == "basket"), None)
    assert o.get("throws_to_first_hit", n) == n, (o["run"], o.get("throws_to_first_hit"), n)
    return n


CABLE_PARAMS = ["length_m", "diameter_m", "mass_kg", "bending_stiffness_n_m2", "twist_stiffness_n_m2", "friction", "damping_n_m2_s"]


def estimates(run, source, m, default):
    return {} if run.startswith("w30") else P.estimates(run, source, m, default)


def extra_metrics(run, i, hist):
    if not run.startswith("w30"):
        return P.extra_metrics(run, i, hist)
    if hist["status"] == "failed":
        return {}
    ev = json.loads((B.RUN(run) / f"version-{i + 1:03d}" / "evaluation.json").read_text())
    assert ev["version"] == hist["version"], (run, i)
    c = ev["scores"]["cable"]
    assert c["status"] == "ok", (run, i, c["status"])
    return {"cable_pieces": float(c["piece_count_correct"]), "cable_logerr": float(np.mean([c[f"{p}_mean_log_error"] for p in CABLE_PARAMS])),
            **{f"cable_{p}": c[f"{p}_mean_log_error"] for p in CABLE_PARAMS}}


METRICS = {**P.METRICS, "cable_pieces": ("piece count correct", "score"), "cable_logerr": ("mean parameter log error", "err"),
           **{f"cable_{p}": (f"{p.replace('_', ' ')} log error", "err") for p in CABLE_PARAMS}}
META = dict(title="sim2sim results, 28–29 November 2026: harness aids, real time, resets, throwing and cable",
            subtitle=L("Every strict run completed since the 2026-11-27 batch report · Gemini 4 Neon · one run per condition unless stated · each run is "
                       "one agent working alone in an isolated container on a hidden MuJoCo scene"),
            intro=L("<h2 style='border:0;margin-top:20px'>What this covers</h2><p>Five new single-factor questions. Wave 33 tests each proposed harness "
                    "aid alone against an unchanged control on eight levels. Wave 34 lets the hidden scene keep moving while the agent thinks. Wave 31b adds "
                    "six no-reset levels to wave 31. Waves 35 and 36 ask whether an agent that builds a world model throws better than one that only "
                    "practises. Wave 30 hides a closed loop in a cable. One run per condition, so small differences are early observations, not findings.</p>"))
GLOSSARY = [
    ("Last / at matched minutes / at matched tokens", "A run's last scored submission; its last one by the comparison's common run-clock minute; its last one "
     "before the common number of model tokens (the smallest run total in the comparison)."),
    ("Primary error", "Each level's pre-registered outcome: latch force-profile error, hand probe path error (mm), cloth drop Chamfer (mm), cube mass error "
                      "|ratio − 1|, box COM path error (mm), spring-level cluster mass error |ratio − 1| (its pre-registered COM error is unusable here: every wave 33/34 run on "
                      "it modelled the table as a separate 50–105 kg body, which the evaluator's COM includes), bottle 1 − probe-outcome agreement."),
    ("Harness aids (wave 33)", "replay: after each load, recent reference episodes are replayed against the candidate with residuals; ledger: a hypothesis "
     "and anomaly ledger recited every turn, finish refused while an anomaly is open; skeptic: a fresh-context reviewer after each submit; coverage: an "
     "interaction-coverage summary every turn; shortctx: compaction at 50K tokens keeping 2 turns."),
    ("Log error", "Cable parameters: |ln(answer ÷ truth)|; 0 is exact, 0.69 is a factor of 2."),
]


def strategy(ctx):
    return dict(answer=L("Behaviour findings are in each section; the run pages have every conversation and a scrubbable recording."))


def methods(ctx):
    return ["<b>Strict runs only</b>, each completed; reruns of infrastructure-killed attempts replace them (the latest completed copy is used).",
            "<b>Scores</b> are the private evaluators', read per submission; wave 31b, 33 and 34 runs are scored exactly as their levels' original waves. "
            "Spring-scale masses exclude any submitted body heavier than 10× the hidden scene's movable mass (a table some agents model as a body).",
            "<b>Throw outcomes</b> come from <code>python -m sim2sim.throw</code> (balls in the basket over the 10 throws of the task phase).",
            "<b>n = 1 per condition</b> (wave 35/36: 3 basket seeds per condition)."]


def sections(ctx):
    R = ctx.runs
    blk = lambda **kw: kw
    lnk = lambda r, t=None: f"<a href='run.html?run={r}'>{t or R[r]['condition']}</a>"
    num = lambda v, d=3: "—" if v is None else f"{v:.{d}g}"
    pct = lambda v: "—" if v is None else f"{100 * v:.0f}%"
    err = lambda k, v: None if v is None else 1 - v if k == "bottle_agree" else abs(v - 1) if k.startswith("r:") else v
    last = lambda r, k: next((u["m"].get(k) for u in reversed(R[r]["subs"]) if u["m"].get(k) is not None), None)
    at = lambda r, k, axis, limit: next((u["m"].get(k) for u in reversed(R[r]["subs"]) if u[axis] <= limit and u["m"].get(k) is not None), None)
    ended = lambda r: {"agent_finish": "finished", "wall_deadline": "wall limit", "budget_suspended": "stopped at 4 h"}.get(R[r]["reason"], R[r]["reason"])
    counters = {}

    def cap(kind, text):
        counters[kind] = counters.get(kind, 0) + 1
        return blk(type="html", html=f"<p class='caption'><b>{kind} {counters[kind]}.</b> {text}</p>")

    table = lambda head, rows: blk(type="table", head=head, rows=rows)
    sec, n = [], [0]

    def section(sid, nav, title, answer, blocks, tag=None):
        n[0] += 1
        sec.append(dict(id=sid, nav=nav, tag=tag, title=f"{n[0]} · {title}", q=None, answer=answer, blocks=blocks))

    def compare(runs, key):
        """Primary error of each run at its last submission and at the group's matched minutes and tokens."""
        bud_t, bud_k = min(R[r]["wall_min"] for r in runs), min(R[r]["final_mtok"] for r in runs)
        return {r: (err(key, last(r, key)), err(key, at(r, key, "t", bud_t)), err(key, at(r, key, "mtok", bud_k))) for r in runs}, bud_t, bud_k

    triple = lambda v: " / ".join(num(z) for z in v)

    # ---- 1 · wave 33 harness aids
    wins = {a: [0, 0] for a in ARMS[1:]}  # (levels better than control, levels compared)
    ratios = {a: [] for a in ARMS[1:]}
    blocks = []
    for lv in W33_LEVELS:
        runs = {a: W33[(lv, a)] for a in ARMS if W33[(lv, a)]}
        if "control" not in runs:
            continue
        key, key2 = PRIMARY[lv]
        vals, bt, bk = compare(list(runs.values()), key)
        if all(v[0] is None for v in vals.values()):  # no arm's model could be scored on this level: say so, leave it out of the tallies
            blocks += [cap("Table", L(f"<b>{LEVEL_NAME[lv]}</b>: no arm's final model could be scored ({ctx_label(key)} unavailable on every submission"
                                      + ("; the evaluator could not run any probe on any of them: the grasp ray misses the cap or bottle"
                                         if key == "bottle_agree" else "") + ").")),
                       table(["arm", "ended", "minutes", "submissions"], [[lnk(r, ARM_NAME[a]), ended(r), f"{R[r]['wall_min']:.0f}", str(R[r]["submissions"])]
                                                                         for a, r in runs.items()])]
            continue
        best = min((a for a in runs if vals[runs[a]][0] is not None), key=lambda a: vals[runs[a]][0])
        rows = [[lnk(r, ARM_NAME[a]), ended(r), f"{R[r]['wall_min']:.0f}", str(R[r]["submissions"]), f"<b>{triple(vals[r])}</b>" if a == best else triple(vals[r]),
                 num(err(key2, last(r, key2)))] for a, r in runs.items()]
        c = vals[runs["control"]][0]
        for a, r in runs.items():
            if a != "control" and vals[r][0] is not None and c is not None:
                wins[a][1] += 1
                wins[a][0] += vals[r][0] < c
                if c > 0 and vals[r][0] > 0:
                    ratios[a].append(vals[r][0] / c)
        blocks += [cap("Table", L(f"<b>{LEVEL_NAME[lv]}</b>: primary error ({ctx_label(key)}) last / at {bt:.0f} min / at {bk:.1f}M tokens (bold = lowest last), "
                                  f"and {ctx_label(key2)} error at the last submission.")),
                   table(["arm", "ended", "minutes", "submissions", "primary error", ctx_label(key2)], rows)]
    geo = {a: float(np.exp(np.mean(np.log(v)))) if v else None for a, v in ratios.items()}
    summary = [[ARM_NAME[a], f"{wins[a][0]} of {wins[a][1]}", "—" if geo[a] is None else f"×{geo[a]:.2g}"] for a in ARMS[1:]]
    top = min((a for a in ARMS[1:] if geo[a]), key=lambda a: geo[a])
    majority = [a for a in ARMS[1:] if wins[a][1] and wins[a][0] > wins[a][1] / 2]
    section("aids", "Harness aids", f"Harness aids one at a time: {len(majority)} of {len(ARMS) - 1} beat the control on most levels; the best on average was "
                                    f"{ARM_NAME[top]} (×{geo[top]:.2g} the control's error)",
            L(f"Wave 33 ran each level's Neon config with exactly one aid switched on, against an unchanged control. Per aid, the number of levels where it "
              f"ended with a lower primary error than the control, and its error ÷ the control's (geometric mean over levels): " +
              "; ".join(f"{ARM_NAME[a]} {wins[a][0]} of {wins[a][1]}, ×{geo[a]:.2g}" for a in ARMS[1:] if geo[a]) +
              (f". Still running: {', '.join(W33_PENDING)}." if W33_PENDING else ".")),
            [cap("Table", L("<b>Each aid vs the control</b>: levels with a lower primary error at the last submission, and error ÷ control (geometric mean; "
                            "below 1 = better).")), table(["aid", "levels better than control", "error ÷ control"], summary)] + blocks,
            tag=f"{sum(1 for r in W33.values() if r)} of {len(W33)} runs")

    # ---- 2 · wave 34 real time
    rt_rows, rt_better = [], 0
    for lv, r in W34.items():
        if not r:
            continue
        c = W33[(lv, "control")]
        key, key2 = PRIMARY[lv]
        vals, bt, bk = compare([c, r], key)
        frames = sum(1 for l in (B.RUN(r) / "events.jsonl").read_text().splitlines() if '"op": "frames"' in l)
        rt_better += vals[r][0] is not None and vals[c][0] is not None and vals[r][0] < vals[c][0]
        for arm, run in (("lock-step (wave 33 control)", c), ("real time", r)):
            rt_rows.append([LEVEL_NAME[lv] if run == c else "", lnk(run, arm), ended(run), f"{R[run]['wall_min']:.0f}", str(R[run]["submissions"]), triple(vals[run]),
                            str(frames) if run == r else "—"])
    section("realtime", "Real time", f"Real-time reference world: lower primary error than lock-step on {rt_better} of {sum(1 for r in W34.values() if r)} levels",
            L("Wave 34 kept the hidden scene moving at wall-clock rate while the agent reasoned (its own model stayed lock-step); everything else equals the wave 33 "
              "control. Ticks that pass while the model reasons are charged to the next action. The builder's audit of the latch run saw the agent adapt: "
              "it sent bursts of 10–37 moves about 0.4 s apart from code and asked for the frame history after releases." +
              (f" Still running: {', '.join(W34_PENDING)}." if W34_PENDING else "")),
            [cap("Table", L("<b>Lock-step vs real time</b>: primary error last / at matched minutes / at matched tokens, and the real-time run's frame-history "
                            "requests.")), table(["level", "run", "ended", "minutes", "submissions", "primary error", "frames requests"], rt_rows)])

    # ---- 3 · wave 31b resets
    rs_rows, rs_help = [], 0
    for lv, r in W31B.items():
        b = W31B_BASE[lv]
        key, key2 = PRIMARY[lv]
        vals, bt, bk = compare([b, r], key)
        helped = vals[b][0] is not None and vals[r][0] is not None and vals[b][0] < vals[r][0]
        rs_help += helped
        for arm, run in (("resets allowed", b), ("no resets", r)):
            rs_rows.append([LEVEL_NAME[lv] if run == b else "", lnk(run, arm), ended(run), f"{R[run]['wall_min']:.0f}", str(R[run]["submissions"]), triple(vals[run]),
                            num(err(key2, last(run, key2)))])
    w31 = P.plot_rows("resets")
    w31_help = sum(1 for t in {x["title"] for x in w31} if (lambda d: d["resets"]["last"] is not None and d["noreset"]["last"] is not None and
                                                           d["resets"]["last"] < d["noreset"]["last"])({x["cond"]: x for x in w31 if x["title"] == t}))
    n31 = len({x["title"] for x in w31})
    section("resets", "Resets", f"Six more reset levels: resets helped on {rs_help} of {len(W31B)} (all twelve: {rs_help + w31_help} of {len(W31B) + n31})",
            L(f"Wave 31b turned resets off on six more levels whose Neon baselines had reset heavily. With wave 31's {n31} levels, resets gave a lower final error "
              f"on {rs_help + w31_help} of {len(W31B) + n31}."),
            [cap("Table", L("<b>Resets allowed vs no resets</b>: primary error last / at matched minutes / at matched tokens; secondary error at the last "
                            "submission.")), table(["level", "run", "ended", "minutes", "submissions", "primary error", "secondary error"], rs_rows)])

    # ---- 4 · basket throw
    th_rows, pooled = [], {}
    for w in (35, 36):
        for k in (1, 2, 3):
            row = [f"wave {w} ({'200' if w == 35 else '114'} mm basket)" if k == 1 else "", str(k)]
            for c in ("skills", "model"):
                o = THROWS[THROW[(w, c, k)]]
                pooled.setdefault((w, c), []).append(o)
                row += [f"{o['in_basket']}/{o['throws_attempted']}", f"{o['time_per_throw_s']:.2f} s", "yes" if o["first_throw_success"] else "no", str(first_hit(o) or "never")]
            th_rows.append(row)
    pool = {key: (sum(o["in_basket"] for o in v), sum(o["throws_attempted"] for o in v), float(np.mean([o["time_per_throw_s"] for o in v]))) for key, v in pooled.items()}
    section("throw", "Basket throw", "Throwing into a basket: " + "; ".join(f"wave {w} skills {pool[(w, 'skills')][0]}/{pool[(w, 'skills')][1]} vs world model "
                                                                           f"{pool[(w, 'model')][0]}/{pool[(w, 'model')][1]}" for w in (35, 36)),
            L("Waves 35 and 36: a Franka explores for up to 3 h (resets allowed), then a basket appears at a seeded spot out of reach and it has 1.5 h to throw "
              "10 balls in it (no resets). Skills: no reconstruction world. World model: a reconstruction world in both phases. Wave 36 shrinks the basket from "
              "200 mm to 114 mm inner width. Three basket seeds per condition, shared by the pair. "
              f"Mean time per throw: skills {pool[(35, 'skills')][2]:.2f} s and {pool[(36, 'skills')][2]:.2f} s, world model {pool[(35, 'model')][2]:.2f} s and "
              f"{pool[(36, 'model')][2]:.2f} s (waves 35, 36). First throw in: skills {sum(o['first_throw_success'] for o in pooled[(35, 'skills')] + pooled[(36, 'skills')])} "
              f"of 6, world model {sum(o['first_throw_success'] for o in pooled[(35, 'model')] + pooled[(36, 'model')])} of 6. The world-model arm ran every "
              "task-phase throw in its own reconstruction first; its shape and COM scores are trivially near zero because the agents rounded to the level's "
              "round design values, so they are not shown."),
            [cap("Table", L("<b>Per seed</b>: balls in the basket, time per throw and whether the first throw went in (post-run state scan).")),
             table(["wave", "seed", "skills: in basket", "skills: s/throw", "skills: first in", "skills: throws to first hit", "model: in basket", "model: s/throw", "model: first in", "model: throws to first hit"], th_rows)])

    # ---- 5 · cable
    cb_rows = []
    for lv in ("knot", "pair"):
        for arm in ("base", "two", "mjcf"):
            r = CABLE[(lv, arm)]
            cb_rows.append(["one knotted cable" if lv == "knot" and arm == "base" else "cable + hidden closed loop" if arm == "base" else "",
                            lnk(r, CABLE_NAME[arm]), ended(r), str(R[r]["submissions"]), "yes" if last(r, "cable_pieces") else "no", num(last(r, "cable_logerr"), 2)] +
                           [num(last(r, f"cable_{p}"), 2) for p in CABLE_PARAMS])
    found = sum(1 for arm in ("base", "two", "mjcf") if last(CABLE[("pair", arm)], "cable_pieces"))
    section("cable", "Cable", f"Cable tangle: the hidden closed loop was found in {found} of 3 runs",
            L("Wave 30: one knotted cable, or a cable with a hidden closed loop tangled in it. The agent answers each piece's parameters (or builds a full MJCF "
              "scene), with one or two grasps. The pair level tests whether the agent discovers there are two pieces."),
            [cap("Table", L("<b>Last submission</b>: piece count correct, mean log error over the seven parameters, and each parameter's log error "
                            "(|ln(answer ÷ truth)|).")),
             table(["level", "run", "ended", "submissions", "pieces right", "mean log error"] + [p.split("_")[0] for p in CABLE_PARAMS], cb_rows)])

    sec.append(dict(id="runs", nav="A1", appendix=True, tag=None, title="A1 · All runs", q=None, answer=None,
                    blocks=[blk(type="html", html="<p>Click a name for its page: conversation, images the model received and a scrubbable recording.</p>"), blk(type="runs")]))
    return sec


def ctx_label(k):
    return {"fp_rel": "force-profile error", "hand_traj_mm": "probe path (mm)", "drop_chamfer_mm": "drop Chamfer (mm)", "r:mass:cube": "cube mass |÷ true − 1|",
            "traj_mm": "COM path (mm)", "com_mm": "COM (mm)", "bottle_agree": "1 − outcome agreement", "chamfer_mm": "Chamfer (mm)", "stiff_rel": "lift-force error",
            "r:stiffness": "stiffness |÷ true − 1|", "r:mass": "mass |÷ true − 1|", "r:mass:cluster": "cluster mass |÷ true − 1|",
            "bottle_angle_deg": "opening-angle error (deg)"}.get(k, k)
