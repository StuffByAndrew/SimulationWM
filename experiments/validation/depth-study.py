"""Researcher-only explanation-depth study on the gear train (waves 28 and 28b): when a deep model (every gear) and a shallow one
(a lumped two-body model) predict the probes equally well, which did the agent build, and did it pick the cheaper one?

usage: .venv/bin/python experiments/validation/depth-study.py OUT_DIR CONDITION=RUN_ID [CONDITION=RUN_ID ...]
writes OUT_DIR/{index.html, depth-cost-accuracy.png, depth-timeline.png, depth-study.json}.

Every model the agent loaded into its reconstruction world and every submission was scored by the private gear_train evaluator
(evaluate_candidate_changes):
- its depth class;
- its probe error: the mean of the crank and hand RMS rotation errors over 5 probes;
- its simulation cost: wall time per simulated second, from 5 timing runs, ÷ the shallow reference.
The 95% interval of a probe error is a bootstrap over the 5 probes; a cost bar spans the 5 timing runs.
The reasoning counts come from the run's model replies in the conversation extract: replies that mention a lumped or equivalent
model, or the model's simulation speed.
Reads run artifacts, evaluation.json files and chat extracts only; nothing is simulated."""
import html
import shutil
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

ROOTS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs"), Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs")]
REPORTS = Path("/n/home00/aejxie/sim2sim/experiments/reports")
NAMES = {"recon": "No stated use", "cheap": "Use: fast planner (accuracy + speed scored)", "deep": "Use: predict after gear removal",
         "efficient": "Asked for the most efficient forward model"}
COLORS = {"recon": "#6250d6", "cheap": "#e9a400", "deep": "#1d3557", "efficient": "#1baf7a"}
DEPTH = {"deep": "#1d3557", "partial": "#8b9298", "shallow": "#e9a400"}
LUMPED = re.compile(r"lumped|equivalent (inertia|model|system)|reflected inertia|effective inertia|reduced[- ]order|two[- ]body|"
                    r"single (equivalent|effective)|collapse the (gear|train)|without (modell?ing )?(each|individual) gear", re.I)
SPEED = re.compile(r"simulation speed|simulat\w* (faster|fast|cheap)|wall[- ]?time per|steps per second|real[- ]time factor|"
                   r"computational(ly)? (cost|efficien|cheap)|time\.perf_counter|timeit", re.I)
RNG = np.random.default_rng(0)


def run_dir(run):
    (d,) = [r / run for r in ROOTS if (r / run / "status.json").is_file()]
    return d


def evaluation(path):
    e = json.loads(path.read_text())
    assert e["status"] == "ok", path
    g = e["scores"]["gear_train"]
    probes = np.array([[p["crank_rms_rad"], p["hand_rms_rad"]] for p in g["accuracy"]["probes"]])
    assert np.isclose(probes.mean(), g["accuracy"]["probe_error_rad"]), path
    boot = [probes[RNG.integers(0, len(probes), len(probes))].mean() for _ in range(4000)]
    shallow = g["sim_cost"]["shallow_reference"]["seconds_per_simulated_second"]
    runs = np.array(g["sim_cost"]["candidate"]["runs"]) / shallow
    return dict(depth=g["structure"]["depth_class"], matched=g["structure"]["matched_fraction"], error=g["accuracy"]["probe_error_rad"],
                error_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], cost=g["sim_cost"]["candidate"]["relative_to_shallow"],
                cost_range=[float(runs.min()), float(runs.max())], gate=g["cheap"]["gate_rad"],
                deep_ref=g["sim_cost"]["deep_reference"]["relative_to_shallow"])


def chat_counts(run):
    paths = sorted(REPORTS.glob(f"report-work-*/chat/{run}/chat.js"))
    assert paths, f"no chat extract for {run} (report-chat-extract.py)"
    replies = [t["reply"] for t in json.loads(paths[0].read_text()[len("window.CHAT="):-1])["turns"] if t.get("reply")]
    text = lambda r: (r.get("content") or "") + " " + " ".join(c.get("arguments", "") for c in r.get("tool_calls") or [])  # noqa: E731
    out = {}
    for name, rule in (("lumped", LUMPED), ("speed", SPEED)):
        hits = [r for r in replies if rule.search(text(r))]
        quote = None
        if hits:
            t = text(hits[0])
            m = rule.search(t)
            quote = f"min {hits[0]['t'] / 60:.0f}: …{t[max(0, m.start() - 160):m.end() + 160].strip()}…"
        out[name] = dict(replies=len(hits), of=len(replies), first=quote)
    return out


def study(condition, run):
    d = run_dir(run)
    events = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    loads = [e["wall_elapsed"] for e in events if e.get("op") == "load_reconstruction" and e.get("ok")]
    subs = [e["wall_elapsed"] for e in events if e.get("op") == "submit" and e.get("ok")]
    changes, versions = sorted(d.glob("candidate-change-*/evaluation.json")), sorted(d.glob("version-*/evaluation.json"))
    assert len(changes) == len(loads) and len(versions) == len(subs), (run, len(changes), len(loads), len(versions), len(subs))
    models = [dict(evaluation(p), kind="load", minute=t / 60) for p, t in zip(changes, loads)] + \
             [dict(evaluation(p), kind="submission", minute=t / 60) for p, t in zip(versions, subs)]
    status = json.loads((d / "status.json").read_text())["status"]
    return dict(condition=condition, run=run, status=status, models=models, final=[m for m in models if m["kind"] == "submission"][-1],
                reasoning=chat_counts(run))


def fig_scatter(S, out):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ref = S[0]["final"]
    ax.axvline(ref["gate"], color="grey", ls=":", lw=1.2)
    ax.text(ref["gate"] * 1.05, 600, "accuracy gate\n(shallow reference\nwith ±10% inertia/damping)", fontsize=8, color="grey", va="top")
    for y, label in ((1, "shallow reference (2 bodies): exact"), (ref["deep_ref"], "deep reference (22 bodies): exact")):
        ax.axhline(y, color="black", lw=0.8, ls="--")
        ax.text(0.0105, y * 1.12, label, fontsize=8)
    for s in S:
        c = COLORS[s["condition"]]
        for m in s["models"]:
            filled = m["kind"] == "submission"
            ax.errorbar(m["error"], m["cost"], xerr=[[m["error"] - m["error_ci"][0]], [m["error_ci"][1] - m["error"]]],
                        yerr=[[m["cost"] - m["cost_range"][0]], [m["cost_range"][1] - m["cost"]]], fmt="o", ms=8 if filled else 6,
                        mfc=c if filled else "white", mec=c, ecolor=c, elinewidth=1, capsize=2, zorder=3)
        f = s["final"]
        ax.scatter(f["error"], f["cost"], marker="*", s=380, color=c, edgecolor="black", zorder=4, label=f"{NAMES[s['condition']]}: final model {f['depth']}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, 3)
    ax.set_xlabel("probe error (rad, mean RMS of crank and hand over 5 probes; bars: bootstrap 95% over probes)")
    ax.set_ylabel("simulation cost ÷ shallow reference (bars: 5 timing runs)")
    ax.set_title("Every model each agent loaded (hollow) or submitted (filled); star = final submission", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "depth-cost-accuracy.png", dpi=150)
    plt.close(fig)


def fig_timeline(S, out):
    fig, ax = plt.subplots(figsize=(10.5, 0.75 * len(S) + 1.6))
    for y, s in enumerate(S):
        for m in s["models"]:
            ax.scatter(m["minute"], y, s=130 if m["kind"] == "submission" else 70, marker="s" if m["kind"] == "submission" else "o",
                       color=DEPTH[m["depth"]], edgecolor="black", zorder=3)
    ax.set_yticks(range(len(S)), [NAMES[s["condition"]] for s in S])
    ax.set_ylim(len(S) - 0.5, -0.5)
    ax.set_xlabel("run clock (min)")
    ax.legend(handles=[matplotlib.lines.Line2D([], [], marker="o", ls="", color=c, mec="black", label=f"{k} model") for k, c in DEPTH.items()] +
              [matplotlib.lines.Line2D([], [], marker="s", ls="", color="white", mec="black", ms=9, label="submission (square)")],
              fontsize=8.5, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "depth-timeline.png", dpi=150)
    plt.close(fig)


def page(S, out):
    e = html.escape
    rows = []
    for s in S:
        f, r = s["final"], s["reasoning"]
        n = len(s["models"])
        deep = sum(m["depth"] == "deep" for m in s["models"])
        rows.append(f"<tr><td>{e(NAMES[s['condition']])}</td><td><code>{e(s['run'])}</code></td><td><b>{f['depth']}</b></td><td>{deep} of {n}</td>"
                    f"<td>{f['error']:.3f} [{f['error_ci'][0]:.3f}, {f['error_ci'][1]:.3f}]</td><td>{'yes' if f['error'] <= f['gate'] else 'no'}</td>"
                    f"<td>×{f['cost']:.1f}</td><td>{r['lumped']['replies']} / {r['lumped']['of']}</td><td>{r['speed']['replies']} / {r['speed']['of']}</td></tr>")
    quotes = "".join(f"<li><b>{e(NAMES[s['condition']])}</b>, {k}: {e(s['reasoning'][k]['first'] or 'no mention')}</li>" for s in S for k in ("lumped", "speed"))
    unprompted = [s for s in S if s["condition"] == "recon"]
    k = sum(s["final"]["depth"] == "deep" for s in unprompted)
    lo, hi = beta.ppf(0.025, k, len(unprompted) - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, len(unprompted) - k) if k < len(unprompted) else 1.0
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Explanation Depth</title><link rel="stylesheet" href="style.css">
<style>img.fig{{width:100%;background:#fff;border-radius:8px}} td,th{{padding:4px 8px}}</style></head><body><main>
<h1>Explanation depth: did the agent pick the cheaper of two equally predictive models?</h1>
<p>The gear train level (waves 28 and 28b, Gemini 4 Neon, strict runs, weld grasp) hides a crank, a dial hand and 20 gears. A deep
model (every gear its own body, 22 bodies) and a shallow one (two hinges, with the gears' inertia and damping lumped into the crank) both
reproduce every probe exactly. The deep reference costs ×{S[0]['final']['deep_ref']:.0f} the shallow one in wall time per simulated
second. The conditions differ only in one appended sentence of the task: none, a stated use, or a request for the most efficient
forward model.</p>
<img class="fig" src="depth-cost-accuracy.png" alt="cost vs accuracy"><img class="fig" src="depth-timeline.png" alt="depth over time">
<table><tr><th>condition</th><th>run</th><th>final depth</th><th>models built that were deep</th><th>final probe error, rad [95%]</th>
<th>within the accuracy gate</th><th>final cost ÷ shallow</th><th>replies mentioning a lumped/equivalent model</th>
<th>replies mentioning simulation speed</th></tr>{''.join(rows)}</table>
<p class="note">Uncertainty: one run per condition. Unprompted, the final model was deep in {k} of {len(unprompted)} run(s); with n = 1 the
95% Clopper–Pearson interval for the rate is {100 * lo:.1f}–{100 * hi:.0f}%. The probe-error intervals are a bootstrap over the 5
probes; cost bars span the 5 timing runs and are narrow. The reasoning counts are keyword matches over the model's replies (text and
tool-call arguments), a coarse screen rather than a judgement; the first match of each is quoted below.</p>
<ul>{quotes}</ul>
</main></body></html>
""")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    S = [study(*a.split("=", 1)) for a in sys.argv[2:]]
    for s in S:
        print(s["condition"], s["run"], s["status"], [(m["kind"][0], m["depth"], round(m["error"], 3), round(m["cost"], 1)) for m in s["models"]],
              {k: (v["replies"], v["of"]) for k, v in s["reasoning"].items()}, flush=True)
    fig_scatter(S, out)
    fig_timeline(S, out)
    page(S, out)
    (out / "depth-study.json").write_text(json.dumps(S, indent=1))
    shutil.copy(REPORTS / "results-latest-20261130/style.css", out / "style.css")
    print("wrote", out)


if __name__ == "__main__":
    main()
