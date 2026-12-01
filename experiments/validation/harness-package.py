"""Researcher-only combined harness package: wave 25 (touch harness), wave 33 (harness aids, one at a time), wave 38 (summary
compaction vs CLM self-edited context) and wave 41 (world-model "JEPA" protocol). Gemini 4 Neon strict runs, one run per cell.

usage: .venv/bin/python experiments/validation/harness-package.py OUT_DIR   (matplotlib only; login node is fine)
writes OUT_DIR/{index.html, style.css, overview.png, figures/, notes/, reports/} and OUT_DIR.zip.

The overview plots each arm's final error ÷ its reference arm's, per level and on a log scale (left of 1 = better than the reference):
- the error is taken from the last submission (filled marker) and at the matched run-clock minute (hollow);
- ratios ÷ true count as |x − 1| and the bottle's probe agreement as 1 − agreement;
- the metric is the first of the level's family in the wave's own figure config (ablation-configs), except on the spring level in
  wave 33, which uses the table-excluded COM error the later waves use (the evaluator's COM error counts the table body agents add).
Values come from the waves' summaries (harness-aids-summary.py output) and, for wave 25, the report data (data.js, last scored
submission, matched minutes from its summary rows are not available there, so wave 25 shows the last submission only).
The detailed figures, reports and notes are the waves' own outputs, copied unchanged. Each report's run pages also get that run's
recording (run-video.py output), so their recording players work."""
import html
import json
import shutil
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAIN = Path("/n/home00/aejxie/sim2sim")
REPORTS, CONFIGS = MAIN / "experiments/reports", MAIN / "experiments/validation/ablation-configs"
RECORDINGS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments/recordings"),
              Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments/recordings")]
WAVES = [
    dict(wave="25", title="Wave 25: touch harness (local controller + pausable bash) vs control", config="harness-ablation.json", reference="control", attempts=["harness"],
         data=REPORTS / "results-harness-20261127/data.js", figure=REPORTS / "harness-ablation-20261127/harness-ablation.png",
         notes=[REPORTS / "harness-ablation-20261127/README.md", REPORTS / "harness-ablation-20261127/harness-log-study.txt"], report=None,
         about="Shadow hand levels. The harness arm adds a local copy of the reconstruction world (the agent's own model run with the exact "
               "public observations, plus taxel geometry) and pausable bash."),
    dict(wave="33", title="Wave 33: one harness aid at a time vs control", config="harness-aids.json", reference="control", attempts=["replay", "ledger", "skeptic", "coverage", "shortctx"],
         summary=REPORTS / "results-w33-20261129/harness-aids-summary.json", figure=REPORTS / "results-w33-20261129/harness-aids.png",
         notes=[MAIN / "docs/research/harness-aids-results-20261129.md"], report=REPORTS / "results-w33-20261129", primary={"tetra": "abs:com_excl_mm"},
         about="Eight levels; each aid is one sandbox_agent switch on the old harness. Replay: the 6 latest real-scene episodes are replayed "
               "against each loaded model with per-channel residuals. Ledger: a hypothesis/anomaly ledger recited every turn, finish refused "
               "while an anomaly is open. Skeptic: a fresh-context reviewer after each submit. Coverage: a coverage summary of its real-scene "
               "interactions recited every turn. Short context: compaction at 50K instead of 100K tokens."),
    dict(wave="38", title="Wave 38: summary compaction vs CLM self-edited context", config="clm-context.json", reference="summary", attempts=["clm"],
         summary=REPORTS / "results-w38-20261130/clm-context-summary.json", figure=REPORTS / "results-w38-20261130/clm-context.png",
         notes=[], report=REPORTS / "results-w38-20261130",
         about="Three levels from easy to hard; both arms have the same 100K-token context budget. Summary: the harness compacts old turns into "
               "a summary. CLM: the agent edits its own context (Context-Language-Model style). The wave 33 control is a second summary sample."),
    dict(wave="41", title="Wave 41: world-model (\"JEPA\") protocol vs control", config="jepa.json", reference="control", attempts=["jepa-code", "jepa-mjcf"],
         summary=REPORTS / "results-w41-20261201/jepa-summary.json", figure=REPORTS / "results-w41-20261201/jepa.png",
         notes=[], report=REPORTS / "results-w41-20261201",
         about="Four levels; the agent keeps a world model it predicts with before acting and checks after: a learned code model (jepa-code) "
               "or an MJCF model (jepa-mjcf). The JEPA pairs on sapphire started about 5 h after their controls (marble, latch-out, tunnel)."),
]


def err(key, v):
    return None if v is None else 1 - v if key == "bottle_agree" else abs(v - 1) if key.startswith("r:") else v


def values(w):
    """{row title: {arm: (last, at matched or None)}} and the row's metric key."""
    c = json.loads((CONFIGS / w["config"]).read_text())
    rows = {}
    if "summary" in w:
        S = json.loads(w["summary"].read_text())
        for title, fam, sides in c["rows"]:
            key = w.get("primary", {}).get(fam, c["families"][fam][0][0])
            arms = S[title.replace("\n", " ")]["arms"]
            rows[title.replace("\n", " ")] = (key, {arm: (err(key, a["metrics"][key]["last"]), err(key, a["metrics"][key]["at_matched"]))
                                                    for arm, a in arms.items() if key in a["metrics"]})
    else:
        R = json.loads(w["data"].read_text()[len("window.R="):-1])["runs"]
        for title, fam, sides in c["rows"]:
            key = c["families"][fam][0][0]
            rows[title.replace("\n", " ")] = (key, {arm: (err(key, next(s["m"][key] for s in reversed(R[runs[0]]["subs"]) if s["m"].get(key) is not None)), None)
                                                    for arm, runs in sides.items()})
    return c, rows


def all_metrics(w):
    """{level: [(key, label, {arm: last error})]} over every metric of the level's family in the wave's figure config, except the
    excluded table-body mass (a record of what was excluded, not an error)."""
    c = json.loads((CONFIGS / w["config"]).read_text())
    S = json.loads(w["summary"].read_text()) if "summary" in w else None
    R = None if S else json.loads(w["data"].read_text()[len("window.R="):-1])["runs"]
    out = {}
    for title, fam, sides in c["rows"]:
        title = title.replace("\n", " ")
        rows = []
        for key, label, *_ in c["families"][fam]:
            if key == "abs:extra_mass":
                continue
            if S:
                arms = {arm: err(key, a["metrics"][key]["last"]) for arm, a in S[title]["arms"].items() if key in a["metrics"]}
            else:
                arms = {arm: err(key, next((s["m"][key] for s in reversed(R[runs[0]]["subs"]) if s["m"].get(key) is not None), None))
                        for arm, runs in sides.items()}
            rows.append((key, label, arms))
        out[title] = rows
    return c, out


def metric_label(key, label):
    """The bar's label: what the plotted error is."""
    if key == "bottle_agree":
        return "probe outcome disagreement (1 − agreement)"
    if key.startswith("r:"):
        return label.replace(" ÷ true", "") + " error, |÷ true − 1|"
    return label


def attempt_figures(out):
    """One figure per harness attempt: clusters = scenes, bars = that scene's metrics, height = the attempt's last error ÷ the baseline's."""
    files = []
    for w in WAVES:
        c, levels = all_metrics(w)
        names = {x["id"]: x["name"] for x in c["conditions"]}
        for arm in w["attempts"]:
            fig, ax = plt.subplots(figsize=(max(10, 0.62 * sum(len(v) for v in levels.values()) + 3), 8.5))
            x, ticks, labels, centres, tally, skipped = 0.0, [], [], [], [0, 0, 0], []
            for title, rows in levels.items():
                bars = [(key, label, m[arm], m[w["reference"]]) for key, label, m in rows if m.get(arm) is not None and m.get(w["reference"]) is not None]
                if not bars:
                    skipped.append(title)
                    continue
                start = x
                for key, label, a, b in bars:
                    r = 1.0 if a == b else float(np.clip((a + 1e-12) / (b + 1e-12), 1e-3, 1e3))
                    color = "#1baf7a" if r < 0.95 else "#c4332f" if r > 1.05 else "#8b9298"
                    tally[0 if r < 0.95 else 2 if r > 1.05 else 1] += 1
                    ax.bar(x, r - 1, bottom=1, width=0.8, color=color)
                    if abs(r - 1) < 1e-9:  # an exact tie has no bar: mark it
                        ax.plot(x, 1, "s", color=color, ms=7)
                    clipped = r <= 1e-3 or r >= 1e3  # its label goes inside the bar, next to 1
                    y = (1.25 if r >= 1 else 0.8) if clipped else (r * 1.15 if r >= 1 else r / 1.15)
                    ax.text(x, y, f"{a:.3g} vs {b:.3g}", rotation=90, ha="center", va="bottom" if r >= 1 else "top", fontsize=7.5,
                            color="white" if clipped else "black")
                    ticks.append(x)
                    labels.append(metric_label(key, label))
                    x += 1
                centres.append(((start + x - 1) / 2, title))
                ax.axvspan(start - 0.5, x - 0.5, color="#f2f2f2" if len(centres) % 2 else "white", zorder=0)
                x += 0.8
            ax.axhline(1, color="black", lw=1)
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 1e5)
            ax.set_xlim(-0.8, x - 0.6)
            ax.set_xticks(ticks, labels, rotation=55, ha="right", fontsize=8)
            for cx, title in centres:
                ax.text(cx, 1.01, textwrap.fill(title, 18), ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                        transform=matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes))
            ax.set_ylabel("final error with the attempt ÷ baseline (log)\nbelow 1 = better than the baseline")
            ax.set_title(f"Wave {w['wave']}: {names[arm]} vs baseline ({names[w['reference']]})  ·  bars better / same / worse: "
                         f"{tally[0]} / {tally[1]} / {tally[2]}" + (f"\nnot scored: {'; '.join(skipped)}" if skipped else ""), fontsize=11, pad=58)
            ax.spines[["top", "right"]].set_visible(False)
            fig.text(0.01, 0.005, textwrap.fill("Each cluster is a scene; each bar one of its evaluation metrics, labelled below. On the bar: "
                     "last-submission error with the attempt vs the baseline. Green: better by more than 5%; red: worse; grey: within 5% (a grey "
                     "square: exactly equal). Bars clipped at 1000×. One run per cell.", 170), fontsize=8, color="#444")
            fig.tight_layout(rect=(0, 0.02, 1, 1))
            f = f"figures/attempt-wave{w['wave']}-{arm}.png"
            fig.savefig(out / f, dpi=130)
            plt.close(fig)
            files.append((w, arm, names[arm], f))
    return files


def overview(out):
    data = [(w, *values(w)) for w in WAVES]
    heights = [len(rows) + 1.2 for _, _, rows in data]
    fig, axes = plt.subplots(len(data), 1, figsize=(14, sum(heights) * 0.7 + 2.5), gridspec_kw=dict(height_ratios=heights))
    tallies = {}
    for ax, (w, c, rows) in zip(axes, data):
        arms = [x for x in c["conditions"] if x["id"] != w["reference"]]
        colors, names = {x["id"]: x["color"] for x in c["conditions"]}, {x["id"]: x["name"] for x in c["conditions"]}
        ref_name = names[w["reference"]]
        tally = {a["id"]: [0, 0, 0] for a in arms}  # better, same, worse at the last submission
        for y, (title, (key, v)) in enumerate(rows.items()):
            ref = v.get(w["reference"], (None, None))
            if ref[0] is None:
                ax.text(1, y, "no arm scored (nothing opened)", ha="center", va="center", fontsize=8.5, color="grey")
            for j, a in enumerate(arms):
                if a["id"] not in v or ref[0] is None or v[a["id"]][0] is None:
                    continue
                dy = (j - (len(arms) - 1) / 2) * 0.13
                for k, fill in ((1, False), (0, True)):  # hollow first: the last-submission marker stays on top
                    if v[a["id"]][k] is None or ref[k] is None:
                        continue
                    r = float(np.clip((v[a["id"]][k] + 1e-12) / (ref[k] + 1e-12), 1e-3, 1e3))
                    ax.scatter(r, y + dy, s=60 if fill else 45, color=colors[a["id"]] if fill else "white", edgecolor=colors[a["id"]], linewidths=1.6, zorder=3)
                r = (v[a["id"]][0] + 1e-12) / (ref[0] + 1e-12)
                tally[a["id"]][0 if r < 0.95 else 2 if r > 1.05 else 1] += 1
            ax.annotate(key, (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=7.5, color="grey", annotation_clip=False)
        tallies[w["wave"]] = tally
        ax.axvline(1, color="black", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1e3)
        ax.set_yticks(range(len(rows)), list(rows), fontsize=8.5)
        ax.set_ylim(len(rows) - 0.5, -0.7)
        ax.set_title(w["title"] + f"  (reference: {ref_name})", fontsize=10.5, loc="left", pad=34)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[matplotlib.lines.Line2D([], [], marker="o", ls="", color=colors[a["id"]],
                                                   label=f"{names[a['id']]}: better/same/worse {tally[a['id']][0]}/{tally[a['id']][1]}/{tally[a['id']][2]}")
                           for a in arms], fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    axes[-1].set_xlabel("final error ÷ the reference arm's (log; left of 1 = better than the reference)   ·   filled: last submission, "
                        "hollow: at matched run-clock minutes", fontsize=9)
    fig.tight_layout(h_pad=2.2)
    fig.savefig(out / "overview.png", dpi=140)
    plt.close(fig)
    return tallies


def main():
    out = Path(sys.argv[1])
    assert not out.exists(), out
    for sub in ("figures", "notes", "reports"):
        (out / sub).mkdir(parents=True)
    tallies = overview(out)
    attempts = attempt_figures(out)
    e, sections = html.escape, []
    for w in WAVES:
        fig = f"figures/wave{w['wave']}-{w['figure'].name}"
        shutil.copy(w["figure"], out / fig)
        notes = []
        for n in w["notes"]:
            shutil.copy(n, out / "notes" / f"wave{w['wave']}-{n.name}")
            notes.append(f"<a href='notes/wave{w['wave']}-{e(n.name)}'>{e(n.name)}</a>")
        if w["report"]:
            shutil.copytree(w["report"], out / "reports" / f"wave{w['wave']}", ignore=shutil.ignore_patterns("*.zip"))
            for run in sorted((out / "reports" / f"wave{w['wave']}" / "runs").iterdir()):  # each run page's scrubbable recording (run-video.py)
                (rec,) = [r / run.name for r in RECORDINGS if (r / run.name / "recording.json").is_file()]
                (run / "recording").mkdir()
                for f in rec.glob("*.mp4"):
                    shutil.copy(f, run / "recording" / f.name)
                (run / "recording" / "recording.js").write_text("window.RECORDING=" + (rec / "recording.json").read_text() + ";\n")
        t = tallies[w["wave"]]
        sections.append(f"<h2>{e(w['title'])}</h2><p>{e(w['about'])}</p>"
                        f"<p class='note'>Last submission vs {e(w['reference'])}, levels better / same / worse: "
                        + "; ".join(f"<b>{e(a)}</b> {b}/{s}/{x}" for a, (b, s, x) in t.items()) + "</p>"
                        f"<img class='fig' src='{fig}' alt='wave {w['wave']} figure'>"
                        + (f"<p>Full report with every run's conversation and recording: <a href='reports/wave{w['wave']}/index.html'>wave {w['wave']} report</a>.</p>" if w["report"] else "")
                        + (f"<p>Notes: {' · '.join(notes)}</p>" if notes else ""))
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harness Experiments</title><link rel="stylesheet" href="style.css">
<style>img.fig{{width:100%;background:#fff;border-radius:8px}}</style></head><body><main>
<h1>Harness experiments: waves 25, 33, 38 and 41</h1>
<p>Each wave changes only the agent's harness: its tools, prompts, context handling or protocol. The level, the config and the model
(Gemini 4 Neon, strict runs) stay the same. There is one run per cell, so a single level's difference can be run-to-run noise; look for
patterns across levels.</p>
<h2>Overview</h2><img class="fig" src="overview.png" alt="overview">
<p class="note">Each row is a level; each marker is an arm's final error ÷ the reference arm's, on a log scale (left of 1 = better than the
reference). Filled: last submission; hollow: at the run-clock minute every arm of the level reached. The metric name is at the right.
Ratios ÷ true count as |x − 1|. On the spring level in wave 33 the metric is the table-excluded COM error, as in waves 38 and 41.</p>
<h2>Each attempt vs the baseline</h2>
<p class="note">One figure per harness attempt. Each cluster is a scene it ran on, and each bar one of that scene's evaluation metrics (named
under the bar). The bar is the attempt's last-submission error ÷ the baseline's on a log scale: below 1 (green) is better, above 1 (red) is
worse, and within 5% is grey. The two values are printed on the bar. The baseline is the run without that harness change: the control of
the same wave, or summary compaction in wave 38.</p>
{''.join(f"<h3>Wave {w['wave']}: {html.escape(name)}</h3><img class='fig' src='{f}' alt='{html.escape(name)}'>" for w, arm, name, f in attempts)}
{''.join(sections)}
</main></body></html>
""")
    shutil.copy(REPORTS / "results-latest-20261130/style.css", out / "style.css")
    print(json.dumps(tallies))
    print(shutil.make_archive(str(out), "zip", out.parent, out.name))


if __name__ == "__main__":
    main()
