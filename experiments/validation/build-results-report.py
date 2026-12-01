"""Researcher results report builder (reusable template), organized by scientific question. Steps:
  build-results-report.py data SPEC.py WORK_DIR OUT_DIR   slow (minutes): per-run numbers, 3D models, run pages, videos (rerun when runs change)
  build-results-report.py text SPEC.py OUT_DIR            seconds: all prose, captions, sections, run names and page code (rerun for any edit)
  build-results-report.py zip OUT_DIR                     OUT_DIR.zip for sharing
  build-results-report.py time OUT_DIR TRACES_DIR         seconds: refresh an existing report's run-clock breakdown from rescanned traces
SPEC (e.g. report-spec-20261104.py) names the runs, input files, comparisons and sections; this file is generic.
Inputs are researcher-side JSON made on a compute node: models (report-extract-models.py: MuJoCo-compiled source and
submissions), checkpoint indexes (checkpoint-index.py: wall minutes and cumulative tokens per scored checkpoint) and traces
(report-scan-audit.py: model replies, tool calls, controller actions). This script reads JSON only, writes OUT_DIR
(index.html, report.js, data.js, vendor/, videos/) plus OUT_DIR.zip, and never parses MJCF or runs simulation.
Private: never mount the output in an agent sandbox."""
import importlib.util, json, math, os, re, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np

VAL = Path(__file__).resolve().parent
sys.path.insert(0, str(VAL))
TAX = __import__("report-taxonomy-rules")
at = __import__("checkpoint-index").at
ROOTS = (Path("/n/home00/aejxie/sim2sim/experiments/runs"), Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs"),
         Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs"))  # home (the main checkout, also from a worktree), lab, netscratch
POINTS = ("final", "at_120min", "at_matched_tokens")
# Metric keys of one submission. "ratio": compiled estimate ÷ true (1 = exact); "err": lower is better.
METRICS = {"chamfer_mm": ("Chamfer distance (mm)", "err"), "com_mm": ("COM error (mm)", "err"), "rgb_mse": ("image MSE, hidden view", "err"),
           "damping_rel": ("hinge damping error (scored)", "err"), "frictionloss_rel": ("hinge dry-friction error (scored)", "err"),
           "sphere_err": ("worst per-sphere mass error", "err"), "r:mass": ("mass", "ratio"), "r:inertia": ("inertia about hinge", "ratio"),
           "r:damping": ("hinge damping", "ratio"), "r:frictionloss": ("hinge dry friction", "ratio"), "r:stiffness": ("hinge stiffness", "ratio"),
           "r:massratio": ("mass ratio between the two blocks", "ratio")}


def run_dir(run):
    return next(p / run for p in ROOTS if (p / run / "metric-history.json").is_file())


def merged(paths):
    out = {}
    for p in paths:
        for k, v in json.loads(Path(p).read_text()).items():
            assert out.get(k, v) == v, (p, k)  # the same run extracted twice must agree
            out[k] = v
    return out


def match(src, cand, key):
    """Greedy nearest match of source items to candidate items by world position."""
    out, used = {}, set()
    for dist, i, j in sorted((math.dist(s[key], c[key]), i, j) for i, s in enumerate(src) for j, c in enumerate(cand)):
        if i not in out and j not in used:
            out[i] = j
            used.add(j)
    return out


def estimates(source, m):
    """Physical estimates of compiled model m aligned to the source. Hinge scenes: the hinge body's mass, its inertia about the
    axis, and every joint parameter that is nonzero in the source. Free bodies: mass of each source body's nearest candidate
    body (by COM), the two-block mass ratio, and for a one-body cluster of four spheres the sphere masses implied by total
    mass and COM at the candidate's own sphere centers (four non-coplanar centers determine them exactly)."""
    out = {}
    if source["joints"]:
        assert len(source["joints"]) == len(m["joints"]) == 1, [j["name"] for j in m["joints"]]
        js, jm = source["joints"][0], m["joints"][0]
        out.update(mass=next(b["mass"] for b in m["bodies"] if b["name"] == jm["body"]), inertia=jm["axis_inertia"])
        out.update({k: jm[k] for k in ("damping", "frictionloss", "stiffness") if js[k] > 0})
        return out
    bodies, pairing = source["bodies"], match(source["bodies"], m["bodies"], "xipos")
    masses = [m["bodies"][pairing[i]]["mass"] if i in pairing else None for i in range(len(bodies))]
    if len(bodies) == 1:
        out["mass"] = masses[0]
    else:
        out.update({f"mass:{b['name']}": x for b, x in zip(bodies, masses)})
    if len(bodies) == 2 and None not in masses:
        out["massratio"] = masses[0] / masses[1]
    spheres = [g for g in source["geoms"] if g["type"] == "sphere"]
    if len(bodies) == 1 and len(spheres) == 4:
        cand = [g for g in m["geoms"] if g["type"] == "sphere" and g["rgba"][3] > 0]
        p = match(spheres, cand, "pos")
        A = np.vstack([np.ones(4), np.array([cand[p[i]]["pos"] for i in range(4)]).T])
        b = np.r_[m["total_mass"], m["total_mass"] * np.asarray(m["com"])]
        out.update({f"sphere:{spheres[i]['name']}": float(x) for i, x in enumerate(np.linalg.solve(A, b))})
    return out


def volume(g):
    s = g["size"]
    return {"sphere": lambda: 4 / 3 * math.pi * s[0] ** 3, "ellipsoid": lambda: 4 / 3 * math.pi * s[0] * s[1] * s[2], "box": lambda: 8 * s[0] * s[1] * s[2],
            "cylinder": lambda: 2 * math.pi * s[0] ** 2 * s[1], "capsule": lambda: 2 * math.pi * s[0] ** 2 * s[1] + 4 / 3 * math.pi * s[0] ** 3}.get(g["type"], lambda: None)()


def mass_parts(source, m):
    """Where a model's object mass sits: the bodies estimates() reads (hinge body, or each source body's nearest candidate body)
    and their visible geoms with own mass (None under an explicit body inertial) and density."""
    names = ({j["body"] for j in m["joints"][:1]} if source["joints"] else  # a model without a joint has no hinge body
             {m["bodies"][j]["name"] for j in match(source["bodies"], m["bodies"], "xipos").values()})
    return dict(bodies={b["name"]: b["mass"] for b in m["bodies"] if b["name"] in names},
                geoms=[dict(name=g["name"] or g["type"], body=g["body"], mass=g["mass"], density=g["mass"] / volume(g) if g["mass"] is not None and volume(g) else None)
                       for g in m["geoms"] if g["rgba"][3] > 0 and g["body"] in names])


def submission(source, model, hist, truth, est_fn=estimates, no_scene=False):
    if hist["status"] == "failed":  # rejected by the evaluator (e.g. a modified robot fixture): a scored gap, with the evaluator's reason
        return dict(m={}, est={}, rejected=hist["unavailable_reason"])
    if no_scene:  # not scored as a reconstruction (a predictor program, a parameter answer, or a scene whose standard metrics do not apply,
        return dict(m={}, est={})  # e.g. a throwing world model): its scores come only from the spec's extra_metrics
    assert "missing" not in model, "a submission without its entry scene must be one the evaluator rejected"
    assert hist["status"] == "ok", hist["status"]
    rec, hinge = hist.get("reconstruction") or {}, next(iter((hist.get("hinges") or {}).values()), None) or {}
    est = est_fn(source, model)
    m = dict(chamfer_mm=None if rec.get("chamfer_distance_m") is None else 1000 * rec["chamfer_distance_m"],
             rgb_mse=(hist.get("reset") or {}).get("rgb_mse"), damping_rel=hinge.get("damping_relative_error"),
             frictionloss_rel=hinge.get("frictionloss_relative_error"), com_mm=None)
    if source["joints"]:  # jointed scenes: the evaluator's object COM error where it reports one
        m["com_mm"] = None if rec.get("center_of_mass_error_m") is None else 1000 * rec["center_of_mass_error_m"]
    elif model["com"] is None:  # no object body (an arm-only draft): a gap, as the evaluator reports it
        assert not model["bodies"] and rec.get("center_of_mass_status") == "unavailable", hist["version"]
    else:  # compiled COM of the object bodies; must equal the evaluator's wherever it reports one
        m["com_mm"] = 1000 * math.dist(model["com"], source["com"])
        assert rec.get("center_of_mass_error_m") is None or abs(rec["center_of_mass_error_m"] * 1000 - m["com_mm"]) < 0.01
    # estimate ÷ true; a parameter that is zero in the truth (e.g. an undamped spring's damping) keeps its absolute value as abs:<name>
    m.update({(f"r:{k}" if truth[k] else f"abs:{k}"): None if v is None else v / truth[k] if truth[k] else v for k, v in est.items()})
    spheres = [k for k in est if k.startswith("sphere:")]
    if spheres:
        m["sphere_err"] = max(abs(est[k] / truth[k] - 1) for k in spheres)
    return dict(m=m, est=est)


def trace_stats(trace, tools):
    """Controller actions per world, tool calls by name, every bash call (with the scripts it runs, for classification) and
    agent-tool use."""
    responses = [e for e in trace if e["kind"] == "response"]
    actions = Counter((e["op"], e["world"]) for e in trace if e["kind"] == "action" and e["op"] not in ("inference", "progress"))
    calls, scripts = Counter(), []
    for a in responses:
        for t in a["tool_calls"] or []:
            calls[t["name"]] += 1
            if t["name"] == "bash":
                scripts.append(dict(t=a["t"], command=json.loads(t["arguments"])["command"]))
    for s, call in zip(scripts, TAX.expand([s["command"] for s in scripts])):
        s["call"] = call
    uptake = {}
    for name, rule in tools.items():
        hits = [s for s in scripts if re.search(rule, s["call"][0])]
        uptake[name] = dict(calls=len(hits), help=sum(bool(re.search(r"--help", s["command"])) for s in hits),
                            first_min=hits[0]["t"] / 60 if hits else None)
    return dict(actions={f"{op}|{w}": n for (op, w), n in actions.items()}, calls=dict(calls), scripts=scripts,
                replies=len(responses), tools=uptake)


# Where a run's clock goes: mutually exclusive categories that add up to the run clock (key, plain name, glossary definition).
TIME = [("model", "Model thinking", "Run-clock time spent waiting for the model's reply: each controller inference call, plus the harness's "
                                    "wait before retrying a failed call. Provider outages held outside the run clock are not in it."),
        ("local_sim", "Running its own simulation", "Time inside the agent's bash commands whose scripts run MuJoCo in its own container: a "
                                                    "single local simulation or render, or an optimizer or sweep over local simulations."),
        ("bash", "Other scripts and commands", "Time inside every other bash command: fits to recorded data, closed-form physics, image "
                                               "processing, file and project work."),
        ("real", "Acting on the real scene", "Controller actions in the hidden scene (observe, grasp, move, release, reset, arm or hand "
                                             "targets, throws), each step of a batched sequence included."),
        ("recon", "Acting on its reconstruction", "Loading the agent's own model into the reconstruction world, and actions there."),
        ("scoring", "Scoring submissions", "Receiving each submission and its private evaluation. The agent's clock is paused meanwhile, but "
                                           "the run clock includes it."),
        ("harness", "Harness and other tools", "Container start-up and the harness's own work between controller calls: progress notes, "
                                               "viewing images, turns that ran no bash command, other tools.")]
LOCAL_SIM = ("fit_sim", "simulate")  # script kinds (report-taxonomy-rules.py) that run MuJoCo locally
WORLD_OPS = ("observe", "grasp", "move", "release", "reset", "arm_target", "hand_target", "camera", "reset_carriage", "release_carriage",
             "throw", "frames")
HARNESS_OPS = ("progress", "finish", "begin_task", "sam3d")


def run_time(trace, kinds):
    """Seconds of the run clock (the audit's wall_elapsed: holds excluded) per TIME category (run_segments summed), and the seconds
    of bash time split between calls of different categories."""
    out, split = {k: 0.0 for k, _, _ in TIME}, 0.0
    for start, end, owner in run_segments(trace, kinds):
        for k, w in owner.items():
            out[k] += w * (end - start)
        split += (end - start) * (len(owner) > 1)
    return out, split


def run_segments(trace, kinds):
    """The run clock as consecutive (start, end, {TIME category: share}) intervals. The controller serves one request at a time,
    and each action interval (action_begin to action_end) counts by its op: inference -> model, submit -> scoring, load_reconstruction or any reconstruction-world
    action -> recon, any other world action -> real, notes and other ops -> harness. The time between actions is the agent's
    container running tools. It belongs to the latest model reply that called tools (a reply without tool calls, e.g. a context
    compaction or a review inside a tool, changes nothing), split evenly between that reply's bash calls (local_sim when the
    call's script kind is in LOCAL_SIM, else bash), or to harness when that reply ran no bash. After a failed model call it is
    the harness's wait before retrying (model); before the first reply it is container start-up (harness).
    kinds: the script kind of each bash call in trace order; a pausable bash_resume or bash_kill continues the last command."""
    ends = {e["id"]: e for e in trace if e["kind"] == "end"}
    replies = {e["id"]: e for e in trace if e["kind"] == "response"}
    (total,) = [e["t"] for e in trace if e["kind"] == "termination"]
    kinds, kind = iter(kinds), None
    owner, last = {"harness": 1.0}, 0.0
    for a in (e for e in trace if e["kind"] == "action"):
        e, op = ends[a["id"]], a["op"]
        assert e["op"] == op and last - 1e-3 <= a["t"] <= e["t"], (a, e, last)  # one request at a time
        assert op in ("inference", "submit", "load_reconstruction") + WORLD_OPS + HARNESS_OPS, op
        yield last, a["t"], owner
        yield a["t"], e["t"], {"model" if op == "inference" else "scoring" if op == "submit" else "harness" if op in HARNESS_OPS else
                               "recon" if a["world"] == "reconstruction" or op == "load_reconstruction" else "real": 1.0}
        last = e["t"]
        if op != "inference":
            continue
        assert (a["id"] in replies) == e["ok"], a  # a successful call has exactly one reply
        if not e["ok"]:
            owner = {"model": 1.0}
            continue
        calls, cats = [t["name"] for t in replies[a["id"]]["tool_calls"] or []], []
        for name in calls:
            if name == "bash":
                kind = next(kinds)
            if name in ("bash", "bash_resume", "bash_kill"):
                cats.append("local_sim" if kind in LOCAL_SIM else "bash")
        if calls:
            owner = {c: cats.count(c) / len(cats) for c in set(cats)} if cats else {"harness": 1.0}
    assert next(kinds, None) is None and total >= last, (total, last)
    yield last, total, owner


def taxonomy(notes, scripts):
    note_labels = [TAX.labels(n["text"], TAX.NOTE_RULES) for n in notes]
    script_kinds = [TAX.script_kind(s["call"]) for s in scripts]
    return dict(notes=len(notes), note_counts=dict(Counter(l for ls in note_labels for l in ls)),
                appearance=sum(bool(re.search(TAX.APPEARANCE, n["text"], re.I)) for n in notes),
                scripts=len(scripts), script_counts=dict(Counter(script_kinds))), note_labels, script_kinds


class Ctx:
    """What a spec's text and section functions see: the per-run data plus small formatting helpers."""
    def __init__(self, runs, comparisons):
        self.runs, self.comparisons = runs, comparisons

    def final(self, run, key):
        return self.runs[run]["subs"][-1]["m"][key]

    def first(self, run, key):
        return self.runs[run]["subs"][0]["m"][key]

    @staticmethod
    def x(r, d=3):
        return "0 (dropped)" if r == 0 else "exact" if abs(r - 1) < 1e-3 else f"×{r:.{d}g}"

    @staticmethod
    def mm(v, d=3):
        return "≈0 mm" if v < 0.005 else f"{v:.{d}g} mm"


def load_spec(spec_path):
    spec_mod = importlib.util.spec_from_file_location("spec", spec_path)
    S = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(S)
    return S


PAGE_FILES = (("results-report.html", "index.html"), ("results-report.js", "report.js"), ("results-report.css", "style.css"),
              ("results-report-common.js", "common.js"), ("results-run.html", "run.html"), ("results-run.js", "run.js"))


def text(spec_path, out):
    """Seconds: everything the spec writes as prose (meta, glossary, sections, captions, strategy, methods, run names, comparison
    labels) into OUT/text.js, plus the page code and saved edits. Reads the per-run numbers from OUT/data.js (written by `data`)."""
    S, out = load_spec(spec_path), Path(out)
    R = json.loads((out / "data.js").read_text()[len("window.R="):-1])
    assert set(R["runs"]) == set(S.NAMES), "runs changed: rerun `data`"
    for cid, c in S.COMPARISONS.items():
        assert R["comparisons"][cid]["base"] == c["base"] and R["comparisons"][cid]["abl"] == c["abl"], f"comparison {cid} changed: rerun `data`"
    for run, (scene, condition) in S.NAMES.items():  # names are prose: the spec's current ones
        R["runs"][run].update(scene=scene, condition=condition)
    for cid, c in S.COMPARISONS.items():
        R["comparisons"][cid].update(c)
    ctx = Ctx(R["runs"], R["comparisons"])
    T = dict(meta=S.META, glossary=S.GLOSSARY, sections=S.sections(ctx), strategy=S.strategy(ctx), methods=S.methods(ctx),
             names=S.NAMES, comparisons={cid: {k: c[k] for k in ("label", "base_label", "abl_label", "keys")} for cid, c in S.COMPARISONS.items()},
             example_names={ex["text"]: " · ".join(S.NAMES[ex["run"]]) for items in S.EXAMPLES.values() for ex in items})
    edits = json.loads(Path(S.EDITS).read_text())  # text edits saved from the report's edit mode (serve-report.py)
    assert isinstance(edits, dict) and all(isinstance(v, str) for v in edits.values())
    (out / "edits.js").write_text("window.EDITS=" + json.dumps(edits, ensure_ascii=False) + ";")
    write_text(out, with_time(T, R))
    print(T["strategy"]["answer"])


def with_time(T, R):
    """T with the run-clock section (before the appendix) and one glossary entry per TIME category, replacing earlier ones."""
    runs = [R["runs"][r] for r in R["order"]]
    tot = {k: sum(x["time"][k] for x in runs) for k, _, _ in TIME}
    clock, local = sum(tot.values()), [x["time"]["local_sim"] / sum(x["time"].values()) for x in runs]
    pct = lambda v: f"{100 * v:.0f}%"
    answer = (f"Across the {len(runs)} runs ({clock / 3600:.0f} h of run clock): " +
              ", ".join(f"{name.lower()} {pct(tot[k] / clock)}" + (f" ({pct(min(local))}–{pct(max(local))} per run)" if k == "local_sim" else "")
                        for k, name, _ in TIME) + ".")
    note = ("Measured on the controller's audit clock, which serves one request at a time: every controller call counts for its own category "
            "(each step of a batched sequence in the world it ran in), and the time between calls is the agent's container running the "
            "tools of the model's latest reply, split evenly between that reply's bash commands. A command counts as running its own simulation "
            "when its script, with the scripts it runs and the helpers they import, uses MuJoCo (keyword rules: import mujoco, MjModel, "
            "mj_step, rollout, the public local controller). In a spot check of 20 random such commands all 20 ran MuJoCo (4 of them only "
            "compiled a model); of 20 other commands, 17 clearly did not, and 3 ran scripts whose content the record does not show. "
            f"{pct(sum(x['time_split'] for x in runs) / max(tot['local_sim'] + tot['bash'], 1))} of all bash time came from replies whose commands "
            "were of both kinds and is split evenly between them. Background processes left running while the model thinks count as model thinking.")
    section = dict(id="time", nav="Time", tag=None, title="Where the agents' time goes", q=None, answer=answer,
                   blocks=[dict(type="time", cats=[[k, name] for k, name, _ in TIME], note=note)])
    sections = [s for s in T["sections"] if s["id"] != "time"]
    at = next((i for i, s in enumerate(sections) if s.get("appendix")), len(sections))
    names = {name for _, name, _ in TIME}
    return {**T, "sections": sections[:at] + [section] + sections[at:],
            "glossary": [g for g in T["glossary"] if g[0] not in names] + [[name, d] for _, name, d in TIME]}


def write_text(out, T):
    for src, dst in PAGE_FILES:
        shutil.copy(VAL / src, out / dst)
    (out / "text.js").write_text("window.T=" + json.dumps(T, separators=(",", ":"), ensure_ascii=False) + ";")


def time(out, traces):
    """Seconds: refresh an existing report's run-clock breakdown and bash-call kinds (current script rules) from rescanned traces
    (report-scan-audit.py with action ends), then its time section and page code. The traces must match what the report was
    built from: the same controller actions and bash calls."""
    out, traces = Path(out), Path(traces)
    R = json.loads((out / "data.js").read_text()[len("window.R="):-1])
    labels = json.loads((out / "taxonomy-labels.json").read_text())
    for run, x in R["runs"].items():
        trace = json.loads((traces / f"{run}.json").read_text())
        stats = trace_stats(trace, {})
        kinds = [TAX.script_kind(s["call"]) for s in stats["scripts"]]
        assert stats["actions"] == x["actions"] and len(kinds) == x["taxonomy"]["scripts"], run
        x.pop("call_seconds", None)  # the earlier reply-to-reply approximation
        x["time"], x["time_split"] = run_time(trace, kinds)
        assert abs(sum(x["time"].values()) / 60 - x["wall_min"]) < 0.5, (run, sum(x["time"].values()) / 60, x["wall_min"])
        x["taxonomy"]["script_counts"] = dict(Counter(kinds))
        labels["labels"][run]["scripts"] = [dict(t=s["t"], kind=k) for s, k in zip(stats["scripts"], kinds)]
    labels["rules"]["scripts"] = TAX.SCRIPT_RULES
    (out / "taxonomy-labels.json").write_text(json.dumps(labels, indent=1))
    (out / "data.js").write_text("window.R=" + json.dumps(R, separators=(",", ":")) + ";")
    if (out / "text.js").is_file():  # a data-only output gets its section when `text` first runs
        write_text(out, with_time(json.loads((out / "text.js").read_text()[len("window.T="):-1]), R))


def zip_report(out):
    """OUT.zip for sharing (slow: the run pages hold about 450 MB of images)."""
    out = Path(out)
    assert (out / "data.js").is_file() and (out / "text.js").is_file(), out
    shutil.make_archive(str(out), "zip", out.parent, out.name)


def data(spec_path, work, out):
    """Slow: per-run numbers, comparisons, 3D models and taxonomy into OUT/data.js, plus videos, vendor code and run pages. OUT must not exist."""
    S = load_spec(spec_path)
    work, out = Path(work), Path(out)
    assert not out.exists(), out
    # a SUMMARIES entry is a file (every completed run in it is reported) or (file, runs): only those runs, e.g. baselines from an earlier report
    entries = [(f, None) if isinstance(f, (str, Path)) else f for f in S.SUMMARIES]
    truncated = getattr(S, "TRUNCATED", {})  # optional: runs that ended early on infrastructure, reported up to their last submission and labelled as such
    rows = {r["run"]: r for f, only in entries for r in json.loads((VAL / f).read_text())
            if (r["status"] == "completed" or r["run"] in truncated) and r["run"] not in S.INVALID and (only is None or r["run"] in only)}
    assert all(rows[r]["status"] != "completed" for r in truncated), [r for r in truncated if rows[r]["status"] == "completed"]
    assert set(rows) == set(S.NAMES), set(rows) ^ set(S.NAMES)
    excluded = json.loads((VAL / "excluded-runs.json").read_text())["runs"]
    for run in S.NAMES:  # results use only strict (sandboxed, API) runs; development-mode runs are excluded by user decision
        assert run not in excluded, run
        assert json.loads((run_dir(run) / "experiment.json").read_text())["execution_mode"] == "strict_oci", run
    models, cps = merged(S.MODELS), merged(S.CHECKPOINTS)
    runs, labels_out = {}, {}
    for run in S.NAMES:
        model = models[run]
        trace = json.loads(next(Path(d) / f"{run}.json" for d in S.TRACES if (Path(d) / f"{run}.json").is_file()).read_text())
        notes = [dict(t=x["wall_elapsed"], utc=x["utc_time"], text=x["text"]) for x in map(json.loads, (run_dir(run) / "progress.jsonl").read_text().splitlines())
                 if x.get("origin") == "model"]
        stats = trace_stats(trace, S.TOOLS)
        hist = json.loads((run_dir(run) / "metric-history.json").read_text())["checkpoints"]
        cp = cps[run]["checkpoints"]
        assert len(hist) == len(cp) == len(model["submissions"]) == rows[run]["submissions"], run
        assert [c["submission"] for c in cp] == [h["submission"] for h in hist], run
        offset = rows[S.CONTINUATIONS[run]]["wall_min"] if run in S.CONTINUATIONS else 0.0
        est_fn = (lambda src, m: S.estimates(run, src, m, estimates)) if hasattr(S, "estimates") else estimates  # optional spec hook: scene-specific estimates
        truth = est_fn(model["source"], model["source"])
        subs = [dict(t=c["wall_min"] + offset, mtok=c["tokens"] / 1e6, **({"usd": c["cost_usd"]} if c.get("cost_usd") is not None else {}),
                     **submission(model["source"], s, h, truth, est_fn, run in getattr(S, "NO_SCENE", ())))  # optional: non-scene submissions
                for c, s, h in zip(cp, model["submissions"], hist)]
        for i, sub in enumerate(subs):  # optional spec hook: extra per-submission metrics (keys declared in S.METRICS)
            sub["m"].update(S.extra_metrics(run, i, hist[i]) if hasattr(S, "extra_metrics") else {})
        tax, note_labels, script_kinds = taxonomy(notes, stats["scripts"])
        labels_out[run] = dict(notes=[dict(t=n["t"], utc=n["utc"], labels=l) for n, l in zip(notes, note_labels)],
                               scripts=[dict(t=s["t"], kind=k) for s, k in zip(stats["scripts"], script_kinds)])
        flags = {k: [dict(min=round(n["t"] / 60), text=n["text"]) for n in notes if re.search(rule, n["text"], re.I)] for k, rule in S.NOTE_FLAGS.items()}
        row = rows[run]
        runs[run] = dict(scene=S.NAMES[run][0], condition=S.NAMES[run][1], factor=row["factor"], wall_min=row["wall_min"], budget_used=row["budget_used"],
                         cost_usd=row["cost_usd"], reason=row["reason"], budget_stop=row["budget_stop"], submissions=row["submissions"],
                         final_mtok=cps[run]["final_tokens"] / 1e6, truth=truth, subs=subs, actions=stats["actions"], calls=stats["calls"],
                         **dict(zip(("time", "time_split"), run_time(trace, script_kinds))), taxonomy=tax, parts=dict(source=mass_parts(model["source"], model["source"]),
                                                                           final=None if not model["submissions"] or "missing" in model["submissions"][-1] else mass_parts(model["source"], model["submissions"][-1])), tools=stats["tools"], flags=flags, replies=stats["replies"])
    comparisons = {}
    for cid, c in S.COMPARISONS.items():
        members = c["base"] + [c["abl"]]
        tokens = min(cps[r]["final_tokens"] for r in members)
        pts = {}
        for point, kw in zip(POINTS, (dict(wall_min=1e9), dict(wall_min=120), dict(tokens=tokens))):
            pts[point] = {}
            for r in members:
                hit = at(cps[r]["checkpoints"], **kw)
                pts[point][r] = None if hit is None else cps[r]["checkpoints"].index(hit)
        comparisons[cid] = dict(c, mtok=tokens / 1e6, points=pts)
    for cat, items in S.EXAMPLES.items():
        for ex in items:
            hit = [x for x in map(json.loads, (run_dir(ex["run"]) / "progress.jsonl").read_text().splitlines()) if x.get("origin") == "model" and x["text"] == ex["text"]]
            assert len(hit) == 1, ex
            ex.update(utc=hit[0]["utc_time"], minute=round(hit[0]["wall_elapsed"] / 60), name=" · ".join(S.NAMES[ex["run"]]))
    viewer = {}
    geoms = lambda m: [{k: g[k] for k in ("type", "size", "pos", "quat", "rgba", "mesh") if k in g} for g in m["geoms"] if g["rgba"][3] > 0]
    for group, members in S.VIEWER.items():
        for run in members:
            chain = [run] + [c for c, parent in S.CONTINUATIONS.items() if parent == run]
            viewer[run] = dict(group=group, source=dict(geoms=geoms(models[run]["source"]), com=models[run]["source"]["com"]),
                               subs=[dict(label=("+2 h · " if r != run else "") + f"submission {i + 1}" + (" (rejected)" if "rejected" in runs[r]["subs"][i] else ""),
                                          geoms=geoms(s), com=s["com"], t=runs[r]["subs"][i]["t"],
                                          chamfer=runs[r]["subs"][i]["m"].get("chamfer_mm"), com_err=runs[r]["subs"][i]["m"].get("com_mm"))
                                     for r in chain for i, s in enumerate(models[r]["submissions"])])
    validation = json.loads((VAL / "report-taxonomy-validation.json").read_text())
    videos = json.loads((Path(S.VIDEOS) / "data.json").read_text())["videos"] if hasattr(S, "VIDEOS") else []
    R = dict(metrics={**METRICS, **getattr(S, "METRICS", {})}, runs=runs, order=S.ORDER, continuations=S.CONTINUATIONS, comparisons=comparisons,
             viewer=viewer, examples=S.EXAMPLES, taxonomy_validation=validation, videos=[v for v in videos if v["run"] in runs])
    (out / "vendor").mkdir(parents=True)
    (out / "videos").mkdir()
    if hasattr(S, "VIDEOS"):
        shutil.copytree(Path(S.VIDEOS) / "videos", out / "videos", dirs_exist_ok=True)
    for name, src in getattr(S, "EXTRA_VIDEOS", {}).items():  # optional spec field: {published name: recorded mp4}
        shutil.copy(src, out / "videos" / name)
    if hasattr(S, "FIGURES"):  # optional spec field: {published name: researcher PNG}, served as figs/<name>
        (out / "figs").mkdir()
        for name, src in S.FIGURES.items():
            (out / "figs" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, out / "figs" / name)
    for f in ("three.min.js", "OrbitControls.js"):
        shutil.copy(Path(S.VENDOR) / f, out / "vendor" / f)
    chats = (S.CHAT,) if isinstance(S.CHAT, (str, Path)) else S.CHAT  # one directory or several
    for run in S.NAMES:  # per-run pages: the full conversation and the images the model received (report-chat-extract.py)
        src = next(Path(d) / run for d in chats if (Path(d) / run / "chat.js").is_file())
        same_fs = os.stat(src).st_dev == os.stat(out).st_dev  # hard links need one filesystem (some chat pages live on lab storage)
        shutil.copytree(src, out / "runs" / run, copy_function=os.link if same_fs else shutil.copy2)
        if hasattr(S, "RECORDINGS"):  # optional spec field: {run: recordings/<run> folder from run-video.py}; every reported run needs one
            rec = Path(S.RECORDINGS[run])
            index = json.loads((rec / "recording.json").read_text())
            assert index["run"] == run, (run, index["run"])
            (out / "runs" / run / "recording").mkdir()
            for world in index["worlds"].values():
                shutil.copy2(rec / world["file"], out / "runs" / run / "recording" / world["file"])
            (out / "runs" / run / "recording" / "recording.js").write_text("window.RECORDING=" + json.dumps(index, separators=(",", ":")) + ";")
    (out / "data.js").write_text("window.R=" + json.dumps(R, separators=(",", ":")) + ";")
    (out / "taxonomy-labels.json").write_text(json.dumps(dict(rules=dict(notes=TAX.NOTE_RULES, appearance=TAX.APPEARANCE, scripts=TAX.SCRIPT_RULES),
                                                             validation=validation, labels=labels_out), indent=1))


if __name__ == "__main__":
    step, args = sys.argv[1], sys.argv[2:]
    {"data": data, "text": text, "zip": zip_report, "time": time}[step](*args)
