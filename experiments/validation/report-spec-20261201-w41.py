"""Report data spec: wave 41 world-model ("JEPA") protocol (single factor, Gemini 4 Neon, BYCOST, 4 h, n=1 per cell): 4 levels x 3 arms that
differ only in `[sandbox] command`: control (default harness), jepa-code (--jepa code: the agent's encoder.py plus a dynamics.py world model,
a world-model cycle around every reference action) and jepa-mjcf (--jepa mjcf: the same encoder, the agent's MuJoCo project as the world
model). Control ran on trusted-image-isolated-finite.json, both JEPA arms on trusted-image-isolated-jepa.json (same evaluator image).
Levels: tetra-spring-block (wave 20 family; spring-scene table bodies excluded as wave 33: abs:com_excl_mm), marble-heavy-hint (wave 19:
traj_mm), latch-out (wave 20: fp_rel) and tunnel-nonlinear (the latch-out config with the wave 16 nonlinear tunnel scene: fp_rel from its
evaluator force profile as latch-out, plus the wave 16 family's working-range metrics mech_rel and fp_*_n on the same profile; the wave 16
runs read those from a rescore file, these runs from evaluation.json, whose source profile is identical).
Built for ablation-pairs-plot.py (ablation-configs/jepa.json) and harness-aids-summary.py.
Inputs: WORK/extract.sh (sapphire; run-summary, report-extract-models, checkpoint-index, report-scan-audit, report-chat-extract).
Build: .venv/bin/python experiments/validation/build-results-report.py data experiments/validation/report-spec-20261201-w41.py \\
    experiments/reports/report-work-20261201-w41 experiments/reports/results-w41-20261201"""
import importlib.util
import json
from pathlib import Path

VAL = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("w33_spec", VAL / "report-spec-20261129-w33.py")
W33 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W33)
B = W33.B  # report-spec-20261114.py
WORK = B.MAIN / "reports" / "report-work-20261201-w41"
LEVELS = ["tetra-spring-block", "marble-heavy-hint", "latch-out", "tunnel-nonlinear"]
ARMS = {"control": [], "jepa-code": ["--jepa", "code"], "jepa-mjcf": ["--jepa", "mjcf"]}
IMAGES = {"control": "trusted-image-isolated-finite.json", "jepa-code": "trusted-image-isolated-jepa.json", "jepa-mjcf": "trusted-image-isolated-jepa.json"}
RUNS = {(lv, a): f"w41-{lv}-{a}-20261130-001" for lv in LEVELS for a in ARMS}
for (lv, a), r in RUNS.items():  # the factor and image, asserted from each run's private config and manifest; every run completed
    c = json.loads((B.RUN(r) / "config-private.json").read_text())
    assert c["sandbox"]["command"] == ["/usr/local/bin/python", "/opt/agent/sandbox_agent.py", *ARMS[a]], r
    assert c["inference"]["api_key_env"] == "GEMINI_API_KEY_BYCOST" and c["inference"]["model"] == "gemini-4-neon", r
    images = json.loads((B.MAIN / "images" / IMAGES[a]).read_text())["images"]
    assert json.loads((B.RUN(r) / "manifest.json").read_text())["image_ids"] == {k: v["image_id"] for k, v in images.items()}, r
    assert json.loads((B.RUN(r) / "status.json").read_text())["status"] == "completed", r
    assert sorted(B.RUN(r).parent.glob(f"w41-{lv}-{a}-20261130-*"))[-1].name == r, r  # the only (highest) attempt
    assert B.family(r) == f"{B.LEVEL_ORIGIN[lv]}-{lv}", r
NAMES = {r: (lv, a) for (lv, a), r in RUNS.items()}
ORDER = list(NAMES)
SUMMARIES = ((WORK / "results-w41-jepa-20261201.json", set(NAMES)),)
INVALID, CONTINUATIONS, COMPARISONS, NOTE_FLAGS, EXAMPLES, VIEWER, FIGURES = set(), {}, {}, {}, {}, {}, {}
MODELS, CHECKPOINTS = (WORK / "models.json",), (WORK / "checkpoints-cost.json",)
TRACES, CHAT, EDITS = (WORK / "traces",), (WORK / "chat",), WORK / "edits.json"
VENDOR, TOOLS = B.VENDOR, B.TOOLS
estimates, METRICS = W33.estimates, W33.METRICS  # no bottle runs here, so W33's bottle branch is unused
TUNNEL = {r for (lv, a), r in RUNS.items() if lv == "tunnel-nonlinear"}


def extra_metrics(run, i, hist):
    if run not in TUNNEL or hist["status"] == "failed":
        return W33.extra_metrics(run, i, hist)
    ev = json.loads((B.RUN(run) / f"version-{i + 1:03d}" / "evaluation.json").read_text())
    assert ev["version"] == hist["version"], (run, i)
    fp = ev["scores"]["force_profile"]
    assert fp["source"]["status"] == "ok", (run, i)
    rel = None if fp["status"] != "ok" else fp["rms_resistance_error_n"] / float(B.np.sqrt(B.np.mean(B.np.asarray(fp["source"]["resistance_n"]) ** 2)))
    return {"fp_rel": rel, **B._fp_errors(fp)}  # fp_rel as the wave 20 tunnels from outside; mech_rel, fp_*_n as the wave 16 tunnels


META, GLOSSARY = dict(title="Wave 41: world-model protocol", subtitle="", intro=""), []


def sections(ctx):
    return [dict(id="runs", nav="Runs", tag=None, title="Runs", q=None, answer=None, blocks=[dict(type="runs")])]


def strategy(ctx):
    return dict(answer="")


def methods(ctx):
    return []
