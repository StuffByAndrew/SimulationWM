"""Fill model-compare-page.html with model-compare-20261119.py output, the report text (META in model-compare-meta.json) and each
run's run-clock breakdown (build-results-report.py run_time on report-scan-audit.py traces in TRACES_DIR).
Matched budgets follow the extractor: the smallest wall time / token count that every untruncated run reached.
  python experiments/validation/model-compare-page.py DATA.json META.json TRACES_DIR OUT.html   (compute node: script classification)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
B = __import__("build-results-report")
data, meta = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
for level in data.values():
    full = [r for r in level["runs"] if not r["truncated"]]
    level["matched_mtok"], level["matched_wall_min"] = min(r["final_mtok"] for r in full), min(r["wall_min"] for r in full)
    for r in level["runs"]:
        for key, budget, out in (("mtok", level["matched_mtok"], "at_matched_mtok"), ("wall_min", level["matched_wall_min"], "at_matched_wall")):
            hit = [s for s in r["subs"] if s[key] <= budget]
            r[out] = hit[-1]["m"] if hit else {m["name"]: None for m in level["metrics"]}
        trace = json.loads((Path(sys.argv[3]) / f"{r['run']}.json").read_text())
        r["time"] = B.run_time(trace, [B.TAX.script_kind(x["call"]) for x in B.trace_stats(trace, {})["scripts"]])[0]
        assert abs(sum(r["time"].values()) / 60 - r["wall_min"]) < 0.5, r["run"]
    assert set(meta["levels"]) == set(data), set(meta["levels"]) ^ set(data)
page = Path(__file__).with_name("model-compare-page.html").read_text()
assert page.count("__DATA__") == 1 and page.count("__META__") == 1 and page.count("__TIME__") == 1
Path(sys.argv[4]).write_text(page.replace("__DATA__", json.dumps(data)).replace("__META__", json.dumps(meta)).replace("__TIME__", json.dumps(B.TIME)))
for name, level in data.items():
    print(name, "matched %.2f Mtok / %.0f min" % (level["matched_mtok"], level["matched_wall_min"]))
    for r in level["runs"]:
        print("   %-46s mtok-matched %s | wall-matched %s" % (r["run"], r["at_matched_mtok"], r["at_matched_wall"]))
        print("   %-46s %s" % ("", {k: round(v / 60) for k, v in r["time"].items()}))
