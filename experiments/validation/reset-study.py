"""Researcher-only reset study over the twelve reset ablation levels: wave 31 and 31b, Gemini 4 Neon strict runs, resets allowed vs
no resets.

usage (compute node):
  reset-study.py extract OUT_DIR
    Writes OUT_DIR/resets.jsonl: one item per model reply that reset the real scene in a run with resets allowed. Each item holds the reply's
    text and tool calls, the progress note before it, the resets it caused (events.jsonl) and the next reply's text.
    Writes OUT_DIR/noreset.jsonl: per no-reset run, its notes about coping without resets (ablation-log-study COPING).
    Both feed the reason labelling.
  reset-study.py outcomes OUT_DIR
    The outcome figure alone.
  reset-study.py plot WORK_DIR OUT_DIR
    Writes the outcome figure, from each run's last scored submission in the reports' data.js. Writes the reasons figure, from the
    extract's WORK_DIR/resets.jsonl and its labels:
    - WORK_DIR/labels.jsonl: one {item, reason, evidence} per item;
    - WORK_DIR/helped.json: {level: {reason, evidence, explanation}} for the levels where resets helped. The reason may also be
      "noise", when no mechanism explains the difference.

Reads events.jsonl, progress.jsonl, the reports' data.js and chat.js extracts only: no audit, and nothing is simulated."""
import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPORTS = Path("/n/home00/aejxie/sim2sim/experiments/reports")
def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALS, APP = _load("als", "ablation-log-study.py"), _load("app", "ablation-pairs-plot.py")

# level -> (title, (primary, secondary) metric from report-spec-20261129-newest.PRIMARY, runs with resets, runs without)
LEVELS = {
    "latch-out": ("Tunnel latch", ("fp_rel", "chamfer_mm"), ["w20-latch-out-neon-20261119-001", "w20-latch-out-neon-20261120-001"],
                  ["w31-latch-out-noreset-20261125-003"]),
    "hand-smooth-mesh": ("Hand: smooth shape", ("hand_traj_mm", "chamfer_mm"), ["w21-hand-smooth-mesh-neon-20261120-001"],
                         ["w31-hand-smooth-mesh-noreset-20261125-002"]),
    "cloth-holes": ("Cloth: holes and cuts", ("drop_chamfer_mm", "stiff_rel"), ["w22-cloth-holes-neon-20261119-001", "w22-cloth-holes-neon-20261120-001"],
                    ["w31-cloth-holes-noreset-20261125-003"]),
    "tetra-spring-k": ("Spring level, k stated", ("r:mass:cluster", "com_mm"), ["w11-tetra-spring-k-neon-20261119-001", "w11-tetra-spring-k-neon-20261120-001"],
                       ["w31-tetra-spring-k-noreset-20261125-002"]),
    "marble-heavy-hint": ("Sealed box, heavy ball", ("traj_mm", "r:mass"), ["w19-marble-heavy-hint-neon-20261119-001", "w19-marble-heavy-hint-neon-20261120-001"],
                          ["w31-marble-heavy-hint-noreset-20261125-003"]),
    "cube-spring-block-mjcf": ("Cube on a spring (MJCF)", ("r:mass:cube", "r:stiffness"),
                               ["w26-cube-spring-block-mjcf-20261127-001", "w26-cube-spring-block-mjcf-20261123-001", "w26-cube-spring-block-mjcf-20261123-002"],
                               ["w31-cube-spring-block-mjcf-noreset-20261125-002"]),
    "tetra-spring": ("Cluster on a spring, k stated", ("r:mass:cluster", "r:stiffness"), ["w29-tetra-spring-neon-20261127-001"],
                     ["w31b-tetra-spring-noreset-20261129-002"]),
    "cube-spring": ("Cube on a spring, k stated", ("r:mass:cube", "r:stiffness"), ["w29-cube-spring-neon-20261127-001"], ["w31b-cube-spring-noreset-20261129-002"]),
    "tetra-spring-block": ("Cluster on a spring, block mass stated", ("r:mass:cluster", "r:stiffness"), ["w29-tetra-spring-block-neon-20261127-001"],
                           ["w31b-tetra-spring-block-noreset-20261129-002"]),
    "hand-prism": ("Hand: prism", ("chamfer_mm", "hand_traj_mm"), ["w25-hand-prism-control-20261127-001"], ["w31b-hand-prism-noreset-20261129-002"]),
    "hand-spiky": ("Hand: two cones", ("hand_traj_mm", "chamfer_mm"), ["w25-hand-spiky-control-20261127-001"], ["w31b-hand-spiky-noreset-20261129-002"]),
    "bottle-empty-1grasp": ("Child-proof bottle, empty", ("bottle_agree", "bottle_angle_deg"), ["w32-bottle-empty-1grasp-20261127-001"],
                            ["w31b-bottle-empty-1grasp-noreset-20261129-002"]),
}
DATA = [REPORTS / d / "data.js" for d in ("results-gemini-vs-astra-20261124", "results-new-20261124", "results-resets-20261127",
                                         "results-batch-20261127b", "results-newest-20261129")]
REASONS = [("repeat", "Repeat a probe from the same start", "#2a78d6"),
           ("head_to_head", "Same probe in the real scene and its model", "#6250d6"),
           ("recover", "Recover from a mishap (object fell, stuck, out of reach)", "#eb6834"),
           ("irreversible", "Undo a deliberate irreversible probe (drop, throw, flip)", "#1baf7a"),
           ("other", "Other or unclear", "#8b9298")]
NOISE = ("noise", "No clear mechanism: within run-to-run noise", "#c9ccd1")  # helped levels only
SHORT = {"repeat": "Repeat a probe\nfrom the same start", "head_to_head": "Same probe in the\nreal scene and model", "recover": "Recover from\na mishap",
         "irreversible": "Undo a deliberate\nirreversible probe", "other": "Other", "noise": "No clear mechanism\n(run-to-run noise)"}


def chat(run):
    """The run's conversation extract (report-chat-extract.py); copies in several report work folders are identical."""
    paths = sorted(REPORTS.glob(f"report-work-*/chat/{run}/chat.js"))
    assert paths and len({p.read_bytes() for p in paths}) == 1, (run, paths)
    return json.loads(paths[0].read_text()[len("window.CHAT="):-1])


def text(content, limit):
    if isinstance(content, list):
        content = " ".join(p.get("text", "[image]") for p in content if p.get("type") in ("text", "image_url"))
    return (content or "")[:limit]


def extract(out):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "resets.jsonl", "w") as f:
        for level, (_, _, resets, _) in LEVELS.items():
            for run in resets:
                d = ALS.run_dir(run)
                events = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
                notes = [n for n in map(json.loads, filter(str.strip, (d / "progress.jsonl").read_text().splitlines()))
                         if n.get("origin") == "model" and isinstance(n.get("text"), str)]
                replies = [t["reply"] for t in chat(run)["turns"] if t.get("reply") and not t.get("compaction")]
                times = [float(r["t"]) for r in replies]
                groups = {}
                for e in events:
                    if e.get("op") == "reset":
                        i = max(j for j, t in enumerate(times) if t <= e["wall_elapsed"])
                        groups.setdefault(i, []).append(e.get("world"))
                for i, worlds in sorted(groups.items()):
                    if "reference" not in worlds:
                        continue  # only resets of the real scene are studied (the ablation removed those)
                    r = replies[i]
                    before = [n for n in notes if n["wall_elapsed"] <= times[i]]
                    f.write(json.dumps(dict(
                        item=f"{run}#{i}", level=level, run=run, minute=round(times[i] / 60, 1), resets=worlds.count("reference"),
                        reconstruction_resets=worlds.count("reconstruction"), note_before=before[-1]["text"][:400] if before else None,
                        reply=text(r.get("content"), 1200),
                        calls=[f"{c['name']}: {c.get('arguments', '')[:900]}" for c in (r.get("tool_calls") or [])][:3],
                        next_reply=text(replies[i + 1].get("content"), 600) if i + 1 < len(replies) else None)) + "\n")
    coping = re.compile(ALS.COPING, re.I)
    with open(out / "noreset.jsonl", "w") as f:
        for level, (_, _, _, noresets) in LEVELS.items():
            for run in noresets:
                d = ALS.run_dir(run)
                notes = [n for n in map(json.loads, filter(str.strip, (d / "progress.jsonl").read_text().splitlines()))
                         if n.get("origin") == "model" and isinstance(n.get("text"), str) and coping.search(n["text"])]
                f.write(json.dumps(dict(level=level, run=run, notes=[f"min {n['wall_elapsed'] / 60:.0f}: {n['text'][:350]}" for n in notes])) + "\n")
    print("wrote", out / "resets.jsonl", out / "noreset.jsonl")


def outcomes():
    """Per level and metric: the median over a condition's runs of their last scored error, and the per-run values. The median keeps
    one run's artifact from deciding a level: a cube run that modelled the table as a heavy body has a cube mass of ×1051."""
    R = {}
    for p in DATA:  # oldest report first: each run is scored by the newest report that has it (later reports refined some metrics)
        R.update(json.loads(p.read_text()[len("window.R="):-1])["runs"])
    out = {}
    for level, (title, keys, resets, noresets) in LEVELS.items():
        for key in keys:
            vals = {}
            for cond, runs in (("resets", resets), ("noreset", noresets)):
                # runs with no scored value for the metric are left out (e.g. a latch run whose one submission was not scored)
                last = [v for run in runs if (v := next((err(key, s["m"][key]) for s in reversed(R[run]["subs"]) if s["m"].get(key) is not None), None)) is not None]
                assert last, (level, key, cond)
                vals[cond] = (float(np.median(last)), last)
            out[(level, key)] = vals
    return out


def err(key, v):
    """Error as in report-spec-20261129-newest: 1 − agreement for the bottle's probe-outcome agreement, |x − 1| for ratios ÷ true."""
    return 1 - v if key == "bottle_agree" else APP.err(key, v)


def verdict(a, b):
    """resets error a vs no-reset error b: helped, hurt or tie (equal to 3 significant figures)."""
    return "tie" if float(f"{a:.3g}") == float(f"{b:.3g}") else "helped" if a < b else "hurt"


def fig_outcomes(O, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), sharey=True)
    colors = {"helped": "#1baf7a", "hurt": "#c4332f", "tie": "#8b9298"}
    tallies = []
    for col, ax in enumerate(axes):
        tally = {"helped": 0, "hurt": 0, "tie": 0}
        for row, (level, (title, keys, _, _)) in enumerate(LEVELS.items()):
            a, b = O[(level, keys[col])]["resets"][0], O[(level, keys[col])]["noreset"][0]
            v = verdict(a, b)
            tally[v] += 1
            ratio = 1.0 if v == "tie" else (b / a if a > 0 else np.inf)
            shown = np.clip(np.log10(ratio) if ratio > 0 else -3, -3, 3)
            ax.barh(row, shown, color=colors[v], height=0.62)
            label = f"{a:.3g} vs {b:.3g}" + (" (exact with resets)" if a == 0 and b > 0 else "")
            ax.text(shown + (0.05 if shown >= 0 else -0.05), row, label, va="center", ha="left" if shown >= 0 else "right", fontsize=8.5)
        ax.axvline(0, color="black", lw=1)
        ax.set_xlim(-3.2, 3.6)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["1000×", "100×", "10×", "same", "10×", "100×", "1000×"])
        ax.set_xlabel("← resets worse        error without resets ÷ error with resets        resets better →", fontsize=9.5)
        ax.set_title(f"{'Primary' if col == 0 else 'Secondary'} metric: resets better on {tally['helped']} of 12, worse on {tally['hurt']}, "
                     f"tied on {tally['tie']}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        tallies.append(tally)
    axes[0].set_yticks(range(len(LEVELS)), [f"{t}\n({LEVELS[l][1][0]} | {LEVELS[l][1][1]})" for l, (t, *_) in LEVELS.items()], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.text(0.5, 0.01, "Labels: final error with resets vs without (each run's last scored submission; levels with several runs with resets: their median). "
             "Ratios ÷ true are shown as |x − 1|; bottle_agree as 1 − agreement. Bars clipped at 1000×.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "reset-outcomes.png", dpi=150)
    plt.close(fig)
    return tallies


def fig_reasons(work, labels, helped, O, out):
    names, colors = {k: n for k, n, _ in REASONS}, {k: c for k, _, c in REASONS}
    items = {x["item"]: x for x in map(json.loads, (work / "resets.jsonl").read_text().splitlines())}
    lab = {x["item"]: x["reason"] for x in labels}
    assert set(lab) == set(items) and set(lab.values()) <= set(names), (set(items) - set(lab), set(lab.values()) - set(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19, 6.8), gridspec_kw=dict(width_ratios=[1.45, 1.2]))
    rows = []
    for level, (title, keys, _, _) in LEVELS.items():
        n = {k: sum(it["resets"] for i, it in items.items() if it["level"] == level and lab[i] == k) for k in names}
        rows.append((title, verdict(O[(level, keys[0])]["resets"][0], O[(level, keys[0])]["noreset"][0]), n))
    for y, (title, v, n) in enumerate(rows):
        total, x = sum(n.values()), 0
        for k in names:
            w = 100 * n[k] / total if total else 0
            ax1.barh(y, w, left=x, color=colors[k], height=0.66)
            if w >= 8:
                ax1.text(x + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8, color="white")
            x += w
        ax1.text(101, y, f"{total} resets · resets {v}", va="center", fontsize=8.5)
    ax1.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 135)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_xlabel("share of the level's resets (%), by what the agent used each reset for")
    ax1.set_title("What the agents used resets for (runs with resets, read from their conversations)", fontsize=11)
    ax1.spines[["top", "right"]].set_visible(False)
    names, colors = names | {NOISE[0]: NOISE[1]}, colors | {NOISE[0]: NOISE[2]}
    assert {x["reason"] for x in helped.values()} <= set(names), helped
    counts = {k: sum(1 for x in helped.values() if x["reason"] == k) for k in names}
    ks = [k for k in names if counts[k]]
    ax2.bar(range(len(ks)), [100 * counts[k] / len(helped) for k in ks], color=[colors[k] for k in ks])
    for i, k in enumerate(ks):
        levels = "\n".join(LEVELS[l][0].replace(", block", ",\nblock") for l, x in helped.items() if x["reason"] == k)
        ax2.text(i, 100 * counts[k] / len(helped) + 1.5, f"{counts[k]} of {len(helped)}\n{levels}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(range(len(ks)), [SHORT[k] for k in ks], fontsize=8.5)
    ax2.set_ylim(0, 75)
    ax2.set_ylabel("% of the levels where resets helped")
    ax2.set_title(f"Why resets helped, on the {len(helped)} levels\nwhere the primary error was lower with resets", fontsize=11)
    ax2.spines[["top", "right"]].set_visible(False)
    ax1.legend(handles=[matplotlib.patches.Patch(color=c, label=n) for k, n, c in REASONS], fontsize=8.5, frameon=False,
               loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "reset-reasons.png", dpi=150)
    plt.close(fig)


def plot_outcomes(out):
    out.mkdir(parents=True, exist_ok=True)
    O = outcomes()
    for (level, key), v in O.items():
        print(f"{level:24s} {key:18s} resets {v['resets'][0]:.4g} {['%.4g' % x for x in v['resets'][1]]}  noreset {v['noreset'][0]:.4g}  "
              f"{verdict(v['resets'][0], v['noreset'][0])}")
    print("tallies (primary, secondary):", fig_outcomes(O, out))
    return O


def plot(work, out):
    O = plot_outcomes(out)
    helped = json.loads((work / "helped.json").read_text())
    assert set(helped) == {l for l, (_, keys, _, _) in LEVELS.items() if verdict(O[(l, keys[0])]["resets"][0], O[(l, keys[0])]["noreset"][0]) == "helped"}, helped
    fig_reasons(work, [json.loads(l) for l in (work / "labels.jsonl").read_text().splitlines()], helped, O, out)
    print("wrote", out)


if __name__ == "__main__":
    {"extract": lambda: extract(Path(sys.argv[2])), "outcomes": lambda: plot_outcomes(Path(sys.argv[2])), "plot": lambda: plot(Path(sys.argv[2]), Path(sys.argv[3]))}[sys.argv[1]]()
