"""Researcher tables for a multi-arm ablation config (ablation-configs/harness-aids.json, wave 33): per row and arm, every family metric's
value at the last submission, at the best submission (lowest error; ratio closest to 1; highest score) and at the row's matched run-clock
minute (the shortest run in the row, as ablation-pairs-plot.py prints it); per run its secondary outcomes (submissions, first-submission
minute, termination, last/best error ratio of the primary metric) and harness-component use from the adapter's progress notes and the
model's tool calls (built report data) and replay tables from the conversation pages (report-chat-extract.py); for CLM runs (--context clm,
wave 38) every context-file edit (turns before -> after, estimated tokens after, minute) and the wipes among them (fewer than a quarter of
the turns kept). Optional bottle rows come from a sim2sim.bottle analyse() log (BOTTLE_LOG "-": no bottle runs). A gap (no scored value)
stays None.
Usage: .venv/bin/python experiments/validation/harness-aids-summary.py CONFIG.json CHAT_DIR BOTTLE_LOG OUT.json"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
P = __import__("ablation-pairs-plot")
NOTES = {"compactions": "Context compacted", "skeptic_reviews": "Skeptic review:", "refused_finish": "Refused finish",
         "intercepted_finish": "Intercepted an early finish", "model_ended": "Model ended the session", "auto_ended": "Ending the session automatically",
         "clm_edits": "Context file edited", "clm_rollbacks": "Context over its limit: rolled back"}
EDIT = re.compile(r"Context file edited: (\d+) turns now \((\d+) before\), about (\d+) tokens\.$")


def badness(kind, key, v):
    return None if v is None else -v if kind == "score" else P.err(key, v)


def main(config, chat, bottle_log, out):
    C = json.loads(Path(config).read_text())
    D = json.loads(Path(C["data"][0]).read_text()[len("window.R="):-1])
    R, kinds = D["runs"], {k: v[1] for k, v in D["metrics"].items()}
    bottle = {} if bottle_log == "-" else {Path(x["run"]).name: x for x in map(json.loads, Path(bottle_log).read_text().splitlines())}
    result = {}
    for title, fam, sides in C["rows"]:
        runs = {c["id"]: sides[c["id"]][0] for c in C["conditions"]}
        assert all(len(sides[c["id"]]) == 1 for c in C["conditions"]), title  # n=1 per cell
        matched = min(R[r]["wall_min"] for r in runs.values())
        row = dict(level=title.replace("\n", " "), matched_min=matched, arms={})
        for arm, run in runs.items():
            v, cells = R[run], {}
            for key, *_ in C["families"][fam]:
                pts = P.series(v, key)
                scored = [(t, x) for t, _, x in pts if x is not None]
                best = min(scored, key=lambda p: badness(kinds[key], key, p[1]), default=(None, None))
                cells[key] = dict(last=scored[-1][1] if scored else None, best=best[1], best_min=best[0], at_matched=P.last_by(pts, 0, matched))
            pk = C["families"][fam][0][0]
            lb = (P.err(pk, cells[pk]["last"]), P.err(pk, cells[pk]["best"]))  # primary metric's error (|ratio - 1| for ratios)
            notes = [json.loads(line) for line in (P.run_dir(run) / "progress.jsonl").read_text().splitlines()]
            adapter = [n["text"] for n in notes if n.get("origin") == "adapter"]
            counts = {name: sum(t.startswith(s) for t in adapter) for name, s in NOTES.items()}
            edits = [dict(zip(("after", "before", "tokens"), map(int, EDIT.match(n["text"]).groups())), min=n["wall_elapsed"] / 60)
                     for n in notes if n.get("origin") == "adapter" and n["text"].startswith(NOTES["clm_edits"])]  # a note not matching EDIT fails
            assert len(edits) == counts["clm_edits"], run
            assert counts["model_ended"] + counts["auto_ended"] <= 1, run
            term = json.loads((P.run_dir(run) / "termination.json").read_text())
            text = (Path(chat) / run / "chat.js").read_text()
            row["arms"][arm] = dict(
                run=run, metrics=cells, submissions=v["submissions"], first_sub_min=v["subs"][0]["t"] if v["subs"] else None, wall_min=v["wall_min"],
                termination="model finish" if counts["model_ended"] else "harness auto-end at reserve" if counts["auto_ended"] else f"controller {term['reason']}",
                last_over_best=None if None in lb or kinds[pk] == "score" else 1.0 if lb[0] == lb[1] else lb[0] / lb[1] if lb[1] else float("inf"),
                ledger_calls=v["calls"].get("ledger", 0), replay_tables=len(set(re.findall(r"Replay #(\d+) of \d+ recorded reference episodes", text))),
                replays_skipped=text.count("Replay skipped: less than 15 minutes"), **counts,
                clm_edit_list=edits, clm_wipes=sum(e["after"] < e["before"] / 4 for e in edits),
                **({"bottle": {x: bottle[run][x] for x in ("opened", "first_opening", "states_open", "contents_seen", "contents_tipped_out")}} if run in bottle else {}))
        result[title.replace("\n", " ")] = row
    Path(out).write_text(json.dumps(result, indent=1))
    fmt = lambda x: "gap" if x is None else f"{x:.3g}"
    for lv, row in result.items():
        print(f"\n## {lv} (matched minute {row['matched_min']:.0f})")
        keys = list(next(iter(row["arms"].values()))["metrics"])
        print("| arm | " + " | ".join(f"{k} last / best / @matched" for k in keys) + " | subs | first sub min | end | last/best | compactions | replay tables | ledger calls | refused finish | skeptic reviews | CLM edits (wipes) | rollbacks |")
        for arm, a in row["arms"].items():
            m = a["metrics"]
            print(f"| {arm} | " + " | ".join(f"{fmt(m[k]['last'])} / {fmt(m[k]['best'])} / {fmt(m[k]['at_matched'])}" for k in keys)
                  + f" | {a['submissions']} | {fmt(a['first_sub_min'])} | {a['termination']} ({a['wall_min']:.0f} min) | {fmt(a['last_over_best'])} | {a['compactions']}"
                  f" | {a['replay_tables']} (+{a['replays_skipped']} skipped) | {a['ledger_calls']} | {a['refused_finish']} | {a['skeptic_reviews']}"
                  f" | {a['clm_edits']} ({a['clm_wipes']}) | {a['clm_rollbacks']} |"
                  + (f" bottle {a['bottle']}" if "bottle" in a else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
