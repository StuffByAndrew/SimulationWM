"""Researcher-only videos of private robot probes where the agent's final model still moves the object unlike the hidden scene:
the evaluator's own probe replayed on the true scene (left) and the agent's submitted model (right), seen from the evaluator's
trusted camera.

usage (compute node): .venv/bin/python experiments/validation/eval-replay.py OUT_DIR
writes OUT_DIR/{index.html, style.css, videos/*.mp4, com/*.png} and OUT_DIR.zip.

Each case is run in a limited dev worker (render_worker.probe_main), which builds both simulations and runs the probe with the
evaluator's own code (evaluation._source_simulation, _candidate_simulation, _probe_targets, _panda_probe):
- the source is the run's hash-verified source snapshot;
- the candidate is the final submission the evaluator scored.
The replay must reproduce the object COM path the evaluator recorded for both worlds (trajectory.json), or the case fails.
Frames are the recorded configurations rendered from each world's trusted camera; the header shows the distance between the two
object COMs at that moment."""
import base64
import html
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

from sim2sim.candidate_history import trusted_evaluation
from sim2sim.devrunner import native_process, stop_native
from sim2sim.inspector import _Session
from sim2sim.runtime import extract_bundle

ROOTS = [Path("/n/holylabs/LABS/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs"), Path("/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments/runs")]
REPORTS = Path("/n/home00/aejxie/sim2sim/experiments/reports")
W, H, FPS = 640, 480, 30
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONT, BOLD = ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 19), ImageFont.truetype(str(FONTS / "DejaVuSans-Bold.ttf"), 19)
# (level, run, probe, why it is shown): per level the run whose final model is worst on its worst probe, and the median run
CASES = [
    ("Shadow hand, smooth shape", "w33-hand-smooth-mesh-replay-20261128-003", "tilt", "worst of 15 runs"),
    ("Shadow hand, smooth shape", "w31-hand-smooth-mesh-noreset-20261125-002", "tilt", "median of 15 runs"),
    ("Shadow hand, two cones", "w33-hand-spiky-replay-20261128-001", "tilt", "worst of 10 runs"),
    ("Shadow hand, two cones", "w25-hand-spiky-control-20261127-001", "tilt", "median of 10 runs"),
    ("Sealed box, heavy ball", "w31-marble-heavy-hint-noreset-20261125-003", "throw_forward", "worst of 20 runs"),
    ("Sealed box, heavy ball", "w34-marble-heavy-hint-realtime-20261129-001", "throw_side", "median of 20 runs"),
    ("Box with a cylinder", "w18-cylinder-20261113-001", "throw_side", "only run"),
    ("Sticky dough", "w40-dough-model-3-20261130-001", "plough", "worst of 3 world-model runs"),
]


def run_dir(run):
    (d,) = [r / run for r in ROOTS if (r / run / "status.json").is_file()]
    return d


def case(level, run, name, why, out, work):
    d = run_dir(run)
    final = sorted(d.glob("version-*/evaluation.json"))[-1]
    report = json.loads(final.read_text())
    (index,) = [i for i, p in enumerate(report["scores"]["arm_probes"]) if p["name"] == name]
    record = report["scores"]["arm_probes"][index]
    artifacts = final.parent / "evaluation/artifacts" / report["version"] / f"arm_probe_{index:03d}"
    stored = json.loads((artifacts / "trajectory.json").read_text())
    config = json.loads((d / "config-private.json").read_text())
    digest = json.loads((d / "manifest.json").read_text())["source_bundle_sha256"]
    evaluation, source = trusted_evaluation(d, config, digest, 600)
    src = work / f"source-{uuid.uuid4().hex}"
    extract_bundle(source, src)
    evaluation["source_dir"] = str(src)
    zip_bytes = (final.parent / "evaluation/versions" / report["version"] / "submission.zip").read_bytes()
    proc = native_process("probe", work / uuid.uuid4().hex, {"development_worker": {"render_backend": "egl", "pin_cpu": False,
                                                                                    "address_space_bytes": 16 * 1024 ** 3, "data_bytes": 8 * 1024 ** 3}}, _Session(3600))
    # one frame per 1/FPS s of scene time; the timestep is the source's (the candidate runs at it too)
    dt = float(mujoco.MjModel.from_xml_path(str(src / evaluation["source_entrypoint"])).opt.timestep)
    every = max(1, round(1 / (FPS * dt)))
    proc.stdin.write(json.dumps({"evaluation": evaluation, "submission_b64": base64.b64encode(zip_bytes).decode(), "probe": index, "every": every,
                                 "width": W, "height": H}).encode() + b"\n")
    proc.stdin.flush()
    frames, coms = {"source": [], "candidate": []}, {"source": [], "candidate": []}
    for line in iter(proc.stdout.readline, b""):
        msg = json.loads(line)
        if msg.get("done"):
            done = msg
            break
        frames[msg["world"]].append(np.frombuffer(base64.b64decode(msg["rgb_b64"]), np.uint8).reshape(H, W, 3))
        coms[msg["world"]].append(msg["com"])
    else:
        raise AssertionError(("probe worker exited", proc.stderr.read().decode(errors="replace")[-3000:]))
    stop_native(proc)
    for world, key in (("source", "source_object_com"), ("candidate", "candidate_object_com")):  # the replay is the evaluated trajectory
        assert np.allclose(done["com"][world], stored[key]["com_m"], atol=1e-9, rtol=0), (run, name, world)
    assert done["timestep"] == dt and len(frames["source"]) == len(frames["candidate"]), (run, name)
    path = out / "videos" / f"{run}-{name}.mp4"
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", macro_block_size=16, ffmpeg_params=["-crf", "23", "-movflags", "+faststart"])
    for k, (a, b) in enumerate(zip(frames["source"], frames["candidate"])):
        canvas = Image.new("RGB", (2 * W, H + 112), (18, 18, 18))
        g = ImageDraw.Draw(canvas)
        g.text((10, 8), f"{level} · {run} · probe {name}", font=BOLD, fill="white")
        g.text((10, 40), f"scene t {k * every * dt:.2f} s · object COM distance now {1000 * np.linalg.norm(np.subtract(coms['source'][k], coms['candidate'][k])):.0f} mm",
               font=FONT, fill="white")
        g.text((10, 70), f"probe mean COM error {1000 * record['object_com']['trajectory_mean_error_m']:.0f} mm, max "
                         f"{1000 * record['object_com']['trajectory_max_error_m']:.0f} mm", font=FONT, fill="white")
        for x, img, cap in ((0, a, "True scene (hidden source)"), (W, b, "Agent's final submitted model")):
            im = Image.fromarray(img)
            ImageDraw.Draw(im).rectangle([0, 0, W, 28], fill=(0, 0, 0))
            ImageDraw.Draw(im).text((8, 3), cap, font=FONT, fill="white")
            canvas.paste(im, (x, 112))
        writer.append_data(np.asarray(canvas))
    writer.close()
    shutil.copy(artifacts / "com.png", out / "com" / f"{run}-{name}.png")
    print("wrote", path, len(frames["source"]), "frames; replay matches the evaluated COM path", flush=True)
    return dict(level=level, run=run, probe=name, why=why, version=final.parent.name, mean_mm=1000 * record["object_com"]["trajectory_mean_error_m"],
                max_mm=1000 * record["object_com"]["trajectory_max_error_m"], source_kg=record["object_com"]["source_mass_kg"],
                candidate_kg=record["object_com"]["candidate_mass_kg"], file=path.name)


def page(C, out):
    e = html.escape
    body = "".join(f"<h3>{e(c['level'])} · probe <code>{e(c['probe'])}</code> · {e(c['why'])}</h3>"
                   f"<p><code>{e(c['run'])}</code>, final submission ({e(c['version'])}). Object COM error over the probe: mean "
                   f"{c['mean_mm']:.0f} mm, max {c['max_mm']:.0f} mm. Free object mass: true {c['source_kg']:.3f} kg, its model "
                   f"{c['candidate_kg']:.3f} kg.</p><video controls preload='metadata' src='videos/{e(c['file'])}'></video>"
                   f"<details><summary>The evaluator's COM plot for this probe</summary><img class='fig' src='com/{e(c['file'][:-4])}.png'></details>"
                   for c in C)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evaluated Trajectories</title><link rel="stylesheet" href="style.css">
<style>video,img.fig{{width:100%;border-radius:8px;background:#000}} img.fig{{background:#fff}}</style></head><body><main>
<h1>Where the agent's model still moves the object differently</h1>
<p>Each video is one private evaluation probe (the agent never saw these), replayed on the true scene (left) and on the agent's final
submitted model (right), from the evaluator's trusted camera. The replay uses the evaluator's own code and reproduces the object COM
path the evaluator recorded for both worlds exactly, so this is the trajectory that was scored. Playback is real time in scene time.</p>
<p class="note">Cases: on the robot levels where models still fail, the run whose final model is worst on its worst probe, and the median
run by that measure; plus the box with a cylinder (its only run) and the worst dough world model. Robot probes on the other robot levels
(throw basket, bricks, hand prism) stay within a few millimetres in the median run.</p>
{body}
</main></body></html>
""")
    shutil.copy(REPORTS / "results-latest-20261130/style.css", out / "style.css")


def main():
    out = Path(sys.argv[1])
    assert not out.exists(), out
    for sub in ("videos", "com"):
        (out / sub).mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="eval-replay-"))
    C = [case(*c, out, work) for c in CASES]
    shutil.rmtree(work)
    page(C, out)
    print(shutil.make_archive(str(out), "zip", out.parent, out.name))


if __name__ == "__main__":
    main()
