"""Report data spec: wave 33 harness aids (single factor, Gemini 4 Neon, 4 h, n=1 per cell): 8 levels x 6 arms that differ only in
`[sandbox] command` (control, --replay, --ledger, --skeptic, --coverage, shortctx = --compact-tokens 50000 --keep-turns 2), the highest
attempt of each cell. Scored exactly as each level's original wave (report-spec-20261114.family, W33_BASE); the bottle by its own
evaluator family (as report-spec-20261127-batch.py); spring scenes exclude submitted bodies heavier than 10x the hidden movable mass
(a ~50 kg table body) from the nearest-body mass rule and report their mass as abs:extra_mass (as report-spec-20261127-batch.py), and
the COM error of the remaining bodies as abs:com_excl_mm (com_mm, the evaluator's, includes the table body).
Built for ablation-pairs-plot.py (ablation-configs/harness-aids.json) and harness-aids-summary.py.
Inputs: WORK/extract.sh (sapphire; run-summary, report-extract-models, checkpoint-index, report-scan-audit, report-chat-extract, bottle).
Build: .venv/bin/python experiments/validation/build-results-report.py data experiments/validation/report-spec-20261129-w33.py \\
    experiments/reports/report-work-20261129-w33 experiments/reports/results-w33-20261129"""
import importlib.util
import json
from pathlib import Path

VAL = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cumulative_spec", VAL / "report-spec-20261114.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
WORK = B.MAIN / "reports" / "report-work-20261129-w33"
LEVELS = ["latch-out", "hand-smooth-mesh", "cloth-holes", "cube-spring-block-mjcf", "marble-heavy-hint", "tetra-spring-k", "bottle-contents-1grasp", "hand-spiky"]
ARMS = {"control": [], "replay": ["--replay"], "ledger": ["--ledger"], "skeptic": ["--skeptic"], "coverage": ["--coverage"],
        "shortctx": ["--compact-tokens", "50000", "--keep-turns", "2"]}
LATER = {**{("marble-heavy-hint", a): 2 for a in ARMS}, ("tetra-spring-k", "coverage"): 2, ("tetra-spring-k", "shortctx"): 2,
         **{(lv, "replay"): 3 for lv in LEVELS[:4]}}  # attempt numbers above 1 (earlier attempts: infrastructure failures)
BYCOST_LEVELS = {"cloth-holes", "cube-spring-block-mjcf", "bottle-contents-1grasp", "hand-spiky"}  # all arms on GEMINI_API_KEY_BYCOST
BYCOST_RERUNS = {(lv, a) for (lv, a), n in LATER.items() if n == 2}  # reruns moved to BYCOST; their level's other runs used GEMINI_API_KEY
RUNS = {(lv, a): f"w33-{lv}-{a}-20261128-{LATER.get((lv, a), 1):03d}" for lv in LEVELS for a in ARMS}
for (lv, a), r in RUNS.items():  # the factor, asserted from each private config; every run completed
    c = json.loads((B.RUN(r) / "config-private.json").read_text())
    assert c["sandbox"]["command"] == ["/usr/local/bin/python", "/opt/agent/sandbox_agent.py", *ARMS[a]], r
    assert c["inference"]["api_key_env"] == ("GEMINI_API_KEY_BYCOST" if lv in BYCOST_LEVELS or (lv, a) in BYCOST_RERUNS else "GEMINI_API_KEY"), r
    assert json.loads((B.RUN(r) / "status.json").read_text())["status"] == "completed", r
    assert sorted(B.RUN(r).parent.glob(f"w33-{lv}-{a}-20261128-*"))[-1].name == r, r  # the highest attempt
NAMES = {r: (lv, a) for (lv, a), r in RUNS.items()}
ORDER = list(NAMES)
SUMMARIES = ((WORK / "results-w33-harness-aids-20261129.json", set(NAMES)),)
INVALID, CONTINUATIONS, COMPARISONS, NOTE_FLAGS, EXAMPLES, VIEWER, FIGURES = set(), {}, {}, {}, {}, {}, {}
MODELS, CHECKPOINTS = (WORK / "models.json",), (WORK / "checkpoints-cost.json",)
TRACES, CHAT, EDITS = (WORK / "traces",), (WORK / "chat",), WORK / "edits.json"
VENDOR, TOOLS = B.VENDOR, B.TOOLS
BOTTLE = {r for (lv, a), r in RUNS.items() if lv.startswith("bottle")}


def estimates(run, source, m, default):
    if run in BOTTLE:
        return {}  # the bottle's scores are its evaluator's (extra_metrics)
    if "spring_base" in [b["name"] for b in source["bodies"]]:
        limit = 10 * sum(b["mass"] for b in source["bodies"])
        light, heavy = [b for b in m["bodies"] if b["mass"] <= limit], [b["mass"] for b in m["bodies"] if b["mass"] > limit]
        # COM of the bodies kept (the evaluator's com_mm includes a table body); with nothing excluded it is the extractor's own COM
        com = m["com"] if not heavy else B.np.sum([b["mass"] * B.np.asarray(b["xipos"]) for b in light], axis=0) / sum(b["mass"] for b in light)
        return B.estimates(run, source, dict(m, bodies=light), default) | {"extra_mass": sum(heavy), "com_excl_mm": 1000 * B.math.dist(com, source["com"])}
    return B.estimates(run, source, m, default)


def extra_metrics(run, i, hist):
    if run not in BOTTLE or hist["status"] == "failed":
        return B.extra_metrics(run, i, hist)
    ev = json.loads((B.RUN(run) / f"version-{i + 1:03d}" / "evaluation.json").read_text())
    assert ev["version"] == hist["version"], (run, i)
    b = ev["scores"]["bottle"]
    return {"bottle_agree": b["outcome_agreement"], "bottle_engage_n": b["engage"].get("engage_force_error_n"), "bottle_angle_deg": b["angle"].get("opening_angle_error_deg")}


METRICS = {**B.METRICS, "abs:extra_mass": ("mass of submitted bodies >10x the hidden movable mass (kg; excluded from part masses)", "err"),
           "abs:com_excl_mm": ("COM error without those bodies (mm)", "err"),
           "bottle_agree": ("probe outcome agreement", "score"), "bottle_engage_n": ("engage-force error (N)", "err"),
           "bottle_angle_deg": ("opening-angle error (deg)", "err")}
META, GLOSSARY = dict(title="Wave 33: harness aids", subtitle="", intro=""), []


def sections(ctx):
    return [dict(id="runs", nav="Runs", tag=None, title="Runs", q=None, answer=None, blocks=[dict(type="runs")])]


def strategy(ctx):
    return dict(answer="")


def methods(ctx):
    return []
