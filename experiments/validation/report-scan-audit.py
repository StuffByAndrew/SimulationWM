# Run on a compute node: srun -p sapphire -c 24 --mem=48G .venv/bin/python experiments/validation/report-scan-audit.py WORK/traces RUN_DIR...
"""Researcher-side fast scan of audit envelopes (no hash-chain verification; sim2sim.audit.read_audit is the verified path):
keep model inference responses (text + tool calls), controller action_begin and action_end (op, world, outcome; the time
breakdown in build-results-report.py pairs them by action id) and the termination time. Usage: python scan_audit.py OUT_DIR RUN_DIR..."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from sim2sim.audit import blob_reader  # loose or compacted (sim2sim.compact) audits


def envelope(blobs, pointer):
    data = blobs(pointer["event_sha256"])
    assert len(data) == pointer["event_size"]
    env = json.loads(data)
    event = env["payload"]
    need = {"action_begin": "resolved_action", "boundary": "payload"}.get(event.get("kind"))  # what keep() reads
    for item in env["attachments"]:
        if item["encoding"] != "json" or item["path"][0] != need:
            continue  # wires, images, states and other fields are not needed here
        target = event
        for part in item["path"][:-1]:
            target = target[part]
        target[item["path"][-1]] = json.loads(blobs(item["sha256"]))
    return event


def keep(event):
    kind = event.get("kind")
    if kind == "action_begin":
        return dict(kind="action", id=event["action_id"], t=event["wall_elapsed"], op=event["resolved_action"].get("op"), world=event.get("world"))
    if kind == "action_end":
        return dict(kind="end", id=event["action_id"], t=event["wall_elapsed"], op=event["operation"], ok=event["outcome"] == "ok")
    if kind == "termination":
        return dict(kind="termination", t=event["wall_elapsed"])
    payload = event.get("payload")
    if kind == "boundary" and event["direction"] == "response" and isinstance(payload, dict) and "inference" in payload:
        inf = payload["inference"]
        return dict(kind="response", id=event["action_id"], t=event["wall_elapsed"], content=inf.get("content"),
                    tool_calls=inf.get("tool_calls"), budget_stop=inf.get("budget_stop", False))
    return None


def one(args):
    run_dir, out_dir = map(Path, args)
    pointers = [json.loads(line) for line in (run_dir / "audit" / "events.jsonl").read_text().splitlines()]
    blobs, _ = blob_reader(run_dir)
    with ThreadPoolExecutor(24) as pool:
        events = [e for e in pool.map(lambda p: keep(envelope(blobs, p)), pointers) if e]
    (out_dir / f"{run_dir.name}.json").write_text(json.dumps(events))
    return run_dir.name, len(pointers), sum(e["kind"] == "response" for e in events)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(min(len(sys.argv) - 2, len(os.sched_getaffinity(0)))) as pool:
        for row in pool.map(one, [(r, out) for r in sys.argv[2:]]):
            print(*row, flush=True)
