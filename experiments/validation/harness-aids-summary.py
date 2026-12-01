"""Researcher tables for a multi-arm ablation config (ablation-configs/harness-aids.json, wave 33): per row and arm, every family metric's
value at the last submission, at the best submission (lowest error; ratio closest to 1; highest score) and at the row's matched run-clock
minute (the shortest run in the row, as ablation-pairs-plot.py prints it); per run its secondary outcomes (submissions, first-submission
minute, termination, last/best error ratio of the primary metric) and harness-component use from the adapter's progress notes and the
model's tool calls (built report data) and replay tables from the conversation pages (report-chat-extract.py); for CLM runs (--context clm,
wave 38) every context-file edit (turns before -> after, estimated tokens after, minute) and the wipes among them (fewer than a quarter of
the turns kept); for world-model runs (--jepa code|mjcf, wave 41) the protocol's use from the tool results in the conversation pages
(jepa() below). Optional bottle rows come from a sim2sim.bottle analyse() log (BOTTLE_LOG "-": no bottle runs). A gap (no scored value)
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
CYCLE = re.compile(r"World-model cycle (\d+) \(episode \d+\): before: (.*)")  # examples/sandbox_agent.py jepa_cycle, jepa_eval, jepa_ground
EVAL_VAR = re.compile(r"  (\S+): rms error (\S+) ?(.*) over (\d+) transitions \(range of the encoded values (\S+)\)")
GROUND_VAR = re.compile(r"  (\S+): rms (\S+) over (\d+)")


def state(text):
    """{name: value} of a state_text line (its first 24 variables) and the state's total variable count."""
    more = re.search(r", \.\.\. \((\d+) more\)$", text)
    items = [re.fullmatch(r"(\S+) (\S+) ?(.*)", x).groups() for x in (text[:more.start()] if more else text).split(", ") if x]
    return {k: float(v) for k, v, _ in items}, len(items) + (int(more.group(1)) if more else 0)


def reason(problem):
    """A No-prediction problem with numbers masked; a script crash as its exit code and the last line of its output."""
    m = re.match(r"(\S+) exited (-?\d+): (.*)", problem, re.S)
    if m:
        lines = [x for x in m.group(3).splitlines() if x.strip()]
        return f"{m.group(1)} exited {m.group(2)}: {lines[-1].strip()[:120] if lines else ''}"
    return re.sub(r"\d+(\.\d+)?", "N", problem.splitlines()[0])[:160]


def jepa(chat):
    """World-model protocol use from a run's tool results (each message once, at its first appearance): cycles, refused actions,
    unpredicted cycles and their reasons, jepa_eval calls (the last one's per-variable rms errors and encoder check), state sizes and the
    trend of |predicted - encoded| over cycles (first vs last third of all cycles, and of the predicted cycles only; mean of |difference| /
    the variable's range of encoded values over the run, on the variables in the difference lines of both thirds; a difference line shows
    at most 24 variables)."""
    turns = json.loads(chat[len("window.CHAT="):-1])["turns"]
    names = {c["id"]: c["name"] for t in turns if t["reply"] for c in t["reply"].get("tool_calls") or []}
    results = [(names[m["tool_call_id"]], t["t"] / 60, [p["text"] for p in m["content"] if p["type"] == "text"]) for t in turns for m in t["new"] if m["role"] == "tool"]
    cycles, evals, refused, unrecorded, encoder_failed = {}, [], 0, 0, 0
    for name, minute, parts in results:
        if name == "jepa_eval":  # its report is the first text part (a remaining-time note may follow)
            lines = parts[0].split("\n")
            evals.append(dict(min=minute, header=lines[0], vars={v[0]: dict(rms=float(v[1]), unit=v[2], n=int(v[3]), range=float(v[4])) for v in
                                                                 (EVAL_VAR.fullmatch(x).groups() for x in lines if EVAL_VAR.fullmatch(x))},
                              ground=next((x for x in lines if x.startswith("Encoder check against your own model")), None),
                              ground_vars={g[0]: dict(rms=float(g[1]), n=int(g[2])) for g in (GROUND_VAR.fullmatch(x).groups() for x in lines if GROUND_VAR.fullmatch(x))}))
        for text in parts:
            lines, m = text.split("\n"), CYCLE.match(text)
            refused += text.startswith("ERROR: world-model cycle")
            unrecorded += text.startswith("World-model cycle: no transition was recorded")
            if not m:
                continue
            n = int(m.group(1))
            assert n not in cycles, n
            before, size = state(m.group(2))
            c = cycles[n] = dict(min=minute, size=size, before=before, after={}, diff=None, problem=None)
            encoder_failed += lines[1].startswith("The encoder failed on the new observation")
            if lines[1].startswith("after (encoded): "):
                c["after"] = state(lines[1][len("after (encoded): "):])[0]
                if lines[2].startswith("No prediction: "):
                    c["problem"] = "\n".join(lines[2:])[len("No prediction: "):]
                else:
                    assert lines[2].startswith("predicted: ") and lines[3].startswith("predicted - encoded: "), lines[:4]
                    d = lines[3][len("predicted - encoded: "):]
                    c["diff"] = {} if d == "no common variables" else state(d)[0]
    order = [cycles[n] for n in sorted(cycles)]
    values = {}
    for c in order:
        for k, v in [*c["before"].items(), *c["after"].items()]:
            values.setdefault(k, []).append(v)
    spread = {k: max(v) - min(v) for k, v in values.items()}

    def trend(cycles):  # first vs last third of these cycles, on the variables both thirds' difference lines share
        thirds = (cycles[:len(cycles) // 3], cycles[len(cycles) - len(cycles) // 3:]) if len(cycles) >= 3 else ([], [])
        common = set.intersection(*[{k for c in part if c["diff"] for k in c["diff"]} for part in thirds]) if all(thirds) else set()
        common = {k for k in common if spread.get(k)}  # a variable with zero range cannot be normalised
        out = dict(vars=sorted(common))
        for name, part in zip(("first_third", "last_third"), thirds):
            errs = [sum(abs(c["diff"][k]) / spread[k] for k in common & c["diff"].keys()) / len(common & c["diff"].keys()) for c in part if c["diff"] and common & c["diff"].keys()]
            out[name] = dict(cycles=len(part), with_error=len(errs), mean=sum(errs) / len(errs) if errs else None, median=sorted(errs)[len(errs) // 2] if errs else None)
        return out
    reasons = {}
    for c in order:
        if c["problem"] is not None:
            reasons[reason(c["problem"])] = reasons.get(reason(c["problem"]), 0) + 1
    sizes = [c["size"] for c in order]
    return dict(cycles=len(order), max_cycle=max(cycles, default=0), refused=refused, unrecorded=unrecorded, encoder_failed_after=encoder_failed,
                predicted=sum(c["diff"] is not None for c in order), no_prediction=sum(c["problem"] is not None for c in order),
                no_prediction_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])), first_cycle_min=order[0]["min"] if order else None,
                state_vars=dict(min=min(sizes), median=sorted(sizes)[len(sizes) // 2], max=max(sizes), last=sizes[-1]) if sizes else None,
                jepa_eval_calls=len(evals), jepa_eval_min=[e["min"] for e in evals], last_eval=evals[-1] if evals else None,
                ground_checks=[e["ground"] for e in evals], trend=trend(order), trend_predicted=trend([c for c in order if c["diff"]]))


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
            uses = jepa(text)
            row["arms"][arm] = dict(
                run=run, metrics=cells, submissions=v["submissions"], first_sub_min=v["subs"][0]["t"] if v["subs"] else None, wall_min=v["wall_min"],
                final_mtok=v["final_mtok"], jepa=uses,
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
        print("| arm | Mtok | WM cycles | refused | predicted | no prediction (top reason) | jepa_eval calls | state vars (min/med/max) | |pred-enc|/range first -> last third of cycles (n) | same, predicted cycles only |")
        for arm, a in row["arms"].items():
            j, top = a["jepa"], next(iter(a["jepa"]["no_prediction_reasons"].items()), None)
            (tf, tl), (pf, pl) = [(j[t]["first_third"], j[t]["last_third"]) for t in ("trend", "trend_predicted")]
            print(f"| {arm} | {a['final_mtok']:.2f} | {j['cycles']} | {j['refused']} | {j['predicted']} | {j['no_prediction']} ({top}) | {j['jepa_eval_calls']}"
                  f" | {'-' if not j['state_vars'] else '/'.join(str(j['state_vars'][k]) for k in ('min', 'median', 'max'))}"
                  f" | {fmt(tf['mean'])} ({tf['with_error']}) -> {fmt(tl['mean'])} ({tl['with_error']}) on {len(j['trend']['vars'])} vars"
                  f" | {fmt(pf['mean'])} ({pf['with_error']}) -> {fmt(pl['mean'])} ({pl['with_error']}) on {len(j['trend_predicted']['vars'])} vars |")


if __name__ == "__main__":
    main(*sys.argv[1:])
