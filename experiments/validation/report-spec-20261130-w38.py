"""Report data spec: wave 38 context management (single factor, Gemini 4 Neon, BYCOST, 4 h, n=1 per cell): 3 levels x 2 arms that differ
only in `[sandbox] command`: summary (default compaction: model-written summary at 100K prompt tokens, latest 8 turns kept) and clm
(--context clm: the model edits a mirror file of its own context within the same 100K budget, with nudges and rollback). The summary
arm ran on trusted-image-isolated-minimal.json, the clm arm on trusted-image-isolated-clm.json (same evaluator image) about 4 h later
(attempt -002; -001 was cancelled and deleted). The wave 33 controls of the same levels (trusted-image-isolated-aids.json, same default
harness) are a second summary sample, arm "control". Scored exactly as wave 33 (report-spec-20261129-w33.py: the spring scene's table
bodies are excluded from part masses and from abs:com_excl_mm).
Built for ablation-pairs-plot.py (ablation-configs/clm-context.json) and harness-aids-summary.py.
Inputs: WORK/extract.sh (sapphire; run-summary, report-extract-models, checkpoint-index, report-scan-audit, report-chat-extract, context sizes).
Build: .venv/bin/python experiments/validation/build-results-report.py data experiments/validation/report-spec-20261130-w38.py \\
    experiments/reports/report-work-20261130-w38 experiments/reports/results-w38-20261130"""
import importlib.util
import json
from pathlib import Path

VAL = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("w33_spec", VAL / "report-spec-20261129-w33.py")
W33 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W33)  # its run assertions re-check the three controls reused here
B = W33.B  # report-spec-20261114.py
WORK = B.MAIN / "reports" / "report-work-20261130-w38"
LEVELS = ["tetra-spring-k", "marble-heavy-hint", "latch-out"]
ARMS = {"summary": [], "clm": ["--context", "clm"]}
IMAGES = {"summary": "trusted-image-isolated-minimal.json", "clm": "trusted-image-isolated-clm.json"}
RUNS = {(lv, a): f"w38-{lv}-{a}-20261130-{1 if a == 'summary' else 2:03d}" for lv in LEVELS for a in ARMS}
for (lv, a), r in RUNS.items():  # the factor and image, asserted from each run's private config and manifest; every run completed
    c = json.loads((B.RUN(r) / "config-private.json").read_text())
    assert c["sandbox"]["command"] == ["/usr/local/bin/python", "/opt/agent/sandbox_agent.py", *ARMS[a]], r
    assert c["inference"]["api_key_env"] == "GEMINI_API_KEY_BYCOST" and c["inference"]["model"] == "gemini-4-neon", r
    images = json.loads((B.MAIN / "images" / IMAGES[a]).read_text())["images"]
    assert json.loads((B.RUN(r) / "manifest.json").read_text())["image_ids"] == {k: v["image_id"] for k, v in images.items()}, r
    assert json.loads((B.RUN(r) / "status.json").read_text())["status"] == "completed", r
    assert sorted(B.RUN(r).parent.glob(f"w38-{lv}-{a}-20261130-*"))[-1].name == r, r  # the highest attempt
for lv in LEVELS:  # the wave 33 control of each level (asserted by W33 above: default command, completed, highest attempt)
    RUNS[(lv, "control")] = W33.RUNS[(lv, "control")]
NAMES = {r: (lv, a) for (lv, a), r in RUNS.items()}
ORDER = list(NAMES)
SUMMARIES = ((WORK / "results-w38-context-20261130.json", {r for r, (_, a) in NAMES.items() if a != "control"}),
             (WORK / "results-w38-controls-20261130.json", {r for r, (_, a) in NAMES.items() if a == "control"}))
INVALID, CONTINUATIONS, COMPARISONS, NOTE_FLAGS, EXAMPLES, VIEWER, FIGURES = set(), {}, {}, {}, {}, {}, {}
MODELS, CHECKPOINTS = (WORK / "models.json",), (WORK / "checkpoints-cost.json",)
TRACES, CHAT, EDITS = (WORK / "traces",), (WORK / "chat",), WORK / "edits.json"
VENDOR, TOOLS = B.VENDOR, B.TOOLS
estimates, extra_metrics, METRICS = W33.estimates, W33.extra_metrics, W33.METRICS  # no bottle runs here, so W33's bottle branch is unused
META, GLOSSARY = dict(title="Wave 38: summary vs CLM context", subtitle="", intro=""), []


def sections(ctx):
    return [dict(id="runs", nav="Runs", tag=None, title="Runs", q=None, answer=None, blocks=[dict(type="runs")])]


def strategy(ctx):
    return dict(answer="")


def methods(ctx):
    return []
