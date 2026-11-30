"""Opt-in real sandbox check on a Slurm test node after loading the trusted image.

SIM2SIM_OCI_TEST=1 SIM2SIM_PROCESS_LIMIT_BACKEND=slurm_step sbatch -c 4 --mem=8G --export=ALL scripts/test.slurm tests/test_oci.py
"""
import hashlib
import json
import os
from pathlib import Path
import time
import unittest
import uuid
from unittest.mock import patch

from sim2sim.runtime import AGENT_IMAGE, EVALUATOR_IMAGE

BACKEND = os.environ.get("SIM2SIM_PROCESS_LIMIT_BACKEND", "cgroup")
IMAGE = os.environ.get("SIM2SIM_AGENT_IMAGE", AGENT_IMAGE)
# The in-container agent proves the boundary from inside, then drives the public protocol.
AGENT = r'''
import base64, errno, importlib.util, io, os, resource, socket, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from sim2sim.client import Client
client = Client()
observation = client.observe()
assert os.getuid() == 65532 and "SIM2SIM_TEST_SECRET" not in os.environ and not Path("/opt/sim2sim/environments").exists()
split = sys.argv[2] == "split"  # a split pairing runs the agent image; a pre-split config names one image for both
present = [m for m in ("evaluation", "runtime", "fixture", "die", "primitive_metrics") if importlib.util.find_spec("sim2sim." + m)]
assert (not present) == split, present
assert resource.getrlimit(resource.RLIMIT_NPROC) == (64, 64)
assert "CapEff:\t0000000000000000" in Path("/proc/self/status").read_text()
for attempt in (lambda: resource.setrlimit(resource.RLIMIT_NPROC, (65, 65)), lambda: os.setuid(0),
                lambda: Path("/opt/forbidden").write_text("x"), lambda: socket.create_connection(("1.1.1.1", 53), timeout=.5)):
    try:
        attempt()
        raise AssertionError("sandbox escape succeeded")
    except (ValueError, OSError):
        pass
children = []
while len(children) < 70:
    try:
        pid = os.fork()
    except OSError as exc:
        assert exc.errno == errno.EAGAIN
        break
    if pid == 0:
        time.sleep(10)
        os._exit(0)
    children.append(pid)
assert len(children) < 64
for pid in children:
    os.kill(pid, 9)
    os.waitpid(pid, 0)
if sys.argv[1] == "slurm_step":  # the step cpuset bounds even a widened affinity request
    os.sched_setaffinity(0, range(os.cpu_count()))
    assert len(os.sched_getaffinity(0)) <= 1
image = np.asarray(Image.open(io.BytesIO(base64.b64decode(observation["rgb"]))))
red = (image[:, :, 0].astype(float) > 1.7 * image[:, :, 1]) & (image[:, :, 0].astype(float) > 1.7 * image[:, :, 2]) & (image[:, :, 0] > 90)
y, x = np.nonzero(red)
assert client.grasp([float(np.median(x)), float(np.median(y))])["grasped"]
client.move([0, 0, .1], ticks=10)
client.release(ticks=10)
client.observe(ticks=5)
client.reset()
client.observe(ticks=5)
project = Path("/workspace/project")
project.mkdir()
scene = """<mujoco model="guess"><option timestep="0.002"/><worldbody><light pos="0 0 3"/>
<camera name="fixed" pos="1.2 -1.5 1.2" xyaxes="0.78 0.62 0 -0.35 0.44 0.83"/><geom name="floor" type="plane" size="2 2 0.1"/>
<body name="other" pos="0.15 0.1 0.1"><freejoint/><geom type="box" size="0.07 0.05 0.05" mass="0.3" rgba="0.1 0.3 0.8 1"/></body>
<body name="object" pos="0 0 0.12"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="MASS" rgba="0.8 0.2 0.2 1"/></body>
</worldbody></mujoco>"""
for mass in ("0.5", "0.6"):
    (project / "scene.xml").write_text(scene.replace("MASS", mass))
    client.submit(project)
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class OCIIntegrationTests(unittest.TestCase):
    def test_full_agent_and_private_evaluator(self):
        import imageio.v2 as imageio
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        # Kept for inspection: public test scene only, no credentials.
        output = root / "experiments/validation/sandbox-backend" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {
            "source": {"scene": str(root / "environments/blocks/scene.xml")},
            "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE,
                        "evaluator_image": EVALUATOR_IMAGE,
                        "command": ["python", "-c", AGENT, BACKEND, "split" if IMAGE != EVALUATOR_IMAGE else "one"], "memory": "1g", "cpus": 1, "pids": 64},
            "output_dir": str(output), "record_video": True, "video_fps": 30,
            "budget": {"active_seconds": 180, "physics_ticks": 300, "submissions": 2},
            "simulation": {"camera": "fixed", "width": 320, "height": 240,
                           "rgb": True, "depth": False, "calibration": True},
            "evaluation": {"source_dir": str(root / "environments/blocks"), "camera": "fixed",
                           "width": 160, "height": 120, "timeout_seconds": 120,
                           "correspondence": {"block_red": "object", "block_blue": "other"}},
        }
        with patch.dict(os.environ, {"SIM2SIM_TEST_SECRET": "host-only"}):
            try:
                result = run(config)
            except Exception:
                for log in output.rglob("*.log"):
                    print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
                raise
        self.assertEqual(result["total_ticks"], 30)
        self.assertEqual(result["submissions"], 2)
        termination = json.loads((output / "termination.json").read_text())
        self.assertEqual(termination["status"], "finished")
        manifest = json.loads((output / "manifest.json").read_text())
        if BACKEND == "slurm_step":
            host = manifest["sandbox_verification"]["host"]
            self.assertEqual((host["memory_max"], host["memory_swap_max"], host["cpuset_cpus"], host["nproc"]), (1024 ** 3, 0, 1, ["64", "64"]))
            print("slurm_step verification: " + json.dumps(manifest["sandbox_verification"]))
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        self.assertTrue(all(event.get("ok", True) for event in events))
        self.assertTrue({"grasp", "move", "release", "reset", "submit"}.issubset({event["op"] for event in events}))
        for version in ("version-001", "version-002"):
            report = json.loads((output / version / "evaluation.json").read_text())
            self.assertEqual(report["status"], "ok", report)
            self.assertTrue(report["scores"])
        index = json.loads((output / "video-index.json").read_text())
        self.assertEqual(len(index), 2)
        self.assertEqual(index[0]["end_total_ticks"], 25)
        self.assertEqual(index[1]["start_total_ticks"], 25)
        for segment in index:
            reader = imageio.get_reader(output / segment["file"])
            try:
                self.assertEqual(reader.get_meta_data()["fps"], 30)
                self.assertGreater(reader.get_data(0).size, 0)
            finally:
                reader.close()

    def test_public_panda_fixture_is_hashed_read_only_and_anonymous(self):
        from sim2sim.runtime import (PUBLIC_ROBOT, WallClock, Transport, launch_container, podman_env, public_robot_files,
                                     stage_public_volume, stop_container, paused_containers)
        import subprocess
        files = public_robot_files(Path(__file__).resolve().parents[1] / "environments/panda/robot")
        code = r'''import hashlib, json, os, socket
from pathlib import Path
root = Path(os.environ["ROOT"]) if "ROOT" in os.environ else Path("/opt/public/robot")
try:
    (root / "x").write_text("x"); writable = True
except OSError:
    writable = False
visible = "\n".join([socket.gethostname(), Path("/etc/hosts").read_text(), Path("/proc/self/mountinfo").read_text(), json.dumps(dict(os.environ))])
print(json.dumps({"files": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()},
                  "writable": writable, "visible": visible}), flush=True)
input()
'''
        supervisor = WallClock(300)
        volume = stage_public_volume(files, supervisor)
        name = "sim2sim-fixture-" + uuid.uuid4().hex
        sandbox = {"process_limit_backend": BACKEND, "memory": "1g", "cpus": 1, "pids": 64}
        proc = launch_container(IMAGE, ["python", "-c", code], sandbox, name, Path(os.devnull), supervisor, mounts=((volume, PUBLIC_ROBOT),))
        try:
            result = Transport(proc, 1 << 20).receive(time.monotonic() + 60)
            self.assertEqual(result["files"], {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
            self.assertFalse(result["writable"])
            for private in ("sibling scenes", "blocks", "random_assembly", "panda_small", "experiments/runs", "INFERENCE"):
                self.assertNotIn(private, result["visible"])
            real_run = subprocess.run
            def no_podman(args, *rest, **options):  # pause/resume must use the launch-time step record, never podman
                assert args[0] != "podman", args
                return real_run(args, *rest, **options)
            with patch("sim2sim.runtime.subprocess.run", no_podman), paused_containers([name], BACKEND):
                pass  # freezer state is verified inside the context manager
            print("fixture container: " + json.dumps(proc.verified))
        finally:
            stop_container(proc, name)
            supervisor.close()
            subprocess.run(["podman", "volume", "rm", "--force", volume], capture_output=True, timeout=15, env=podman_env())


    def test_predictor_runner_is_isolated_bounded_and_timed(self):
        """An agent's predictor program in its own worker container: no source, network, credentials or writable root;
        a per-call alarm it cannot swallow, a 1 MiB value bound, and a session timeout that fails every later call."""
        import io, zipfile
        from sim2sim.predictor import calls, container
        from sim2sim.runtime import WallClock
        program = r'''
import json, os, signal, socket
from pathlib import Path
def probe():
    hidden = [str(p) for p in ("/opt/sim2sim/environments", "/workspace/source", "/workspace/output", "/opt/public") if Path(p).exists()]
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=1); network = True
    except OSError:
        network = False
    try:
        Path("/opt/x").write_text("x"); writable = True
    except OSError:
        writable = False
    print("printed text never reaches the protocol")
    return {"hidden": hidden, "network": network, "writable": writable, "secret": "SIM2SIM_TEST_SECRET" in os.environ,
            "files": sorted(p.name for p in Path(__file__).parent.iterdir()), "uid": os.getuid()}
def slow():
    try:
        while True:
            pass
    except Exception:
        return "swallowed"
def huge():
    return [0.5] * 400000
def block():
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
    while True:
        pass
'''
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("predictor.py", program)
        sandbox = {"process_limit_backend": BACKEND, "evaluator_image": EVALUATOR_IMAGE, "memory": "1g", "cpus": 1, "pids": 64}
        output = Path(__file__).resolve().parents[1] / "experiments/validation/sandbox-backend" / ("predictor-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        supervisor = WallClock(600)
        try:
            with patch.dict(os.environ, {"SIM2SIM_TEST_SECRET": "host-only"}):
                def run_predictor(logs, collect, timeout):
                    with container("call", sandbox, logs, supervisor) as proc:
                        return calls(proc, data.getvalue(), "predictor.py", collect, time.monotonic() + timeout, logs / "predictor-calls.json", call_seconds=3)
                replies = run_predictor(output / "a", lambda call: [call("probe"), call("slow"), call("huge"), call("probe")], 120)
                blocked = run_predictor(output / "b", lambda call: [call("block"), call("probe")], 20)
        finally:
            supervisor.close()
        probe = replies[0]["value"]
        self.assertEqual((probe["hidden"], probe["network"], probe["writable"], probe["secret"], probe["uid"]), ([], False, False, False, 65532))
        self.assertIn("predictor.py", probe["files"])
        self.assertIn("CallTimeout", replies[1]["error"])
        self.assertIn("exceeds", replies[2]["error"])
        self.assertTrue(replies[3]["ok"])
        self.assertEqual([r["ok"] for r in blocked], [False, False])
        self.assertTrue(all("predictor worker failed" in r["error"] for r in blocked), blocked)
        self.assertIn("printed text never reaches the protocol", (output / "a/predictor.stderr.log").read_text())
        print("predictor isolation: " + json.dumps(probe))


    def test_fixture_level_predictor_submission_end_to_end(self):
        """A strict run on the rigid fixture: fixture actions, a predictor submission run by the isolated predictor worker and
        scored by the evaluator container against real releases (a reduced private table keeps it short)."""
        import shutil
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/sandbox-backend" / ("fixture-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        source = output.with_name(output.name + "-source")
        for name in ("robot", "fixture_rigid"):
            shutil.copytree(root / "environments/panda_small" / name, source / name)
        manifest = (source / "fixture_rigid/manifest.toml").read_text()
        manifest = manifest[:manifest.index("settings = [")] + 'settings = [[8.0, 3.0], [5.0, 5.0]]\nrepeats = 2\nchosen_repeats = 2\nsamples = 20\n' + \
            manifest[manifest.index("max_release_ticks"):]
        (source / "fixture_rigid/manifest.toml").write_text(manifest)
        agent = r'''
import json
from pathlib import Path
from sim2sim.client import Client
client = Client()
task = client.task
assert task["submission"]["entrypoint"] == "predictor.py" and set(task["submission"]["predictor"]["functions"]) == {"predict", "settings"}
cocked = client.request("reset_carriage")["observation"]
assert cocked["fixture"]["carriage_cocked"] and set(cocked["fixture"]) == {"compression_dial", "pressure_dial", "carriage_cocked"}
released = client.request("release_carriage", ticks=300)["observation"]
assert not released["fixture"]["carriage_cocked"] and "seed" not in json.dumps(task) + json.dumps(released)
project = Path("/workspace/project")
project.mkdir()
(project / "predictor.py").write_text("def predict(compression, pressure, n):\n    return [12.0 * compression - 4.0 * pressure] * n\n"
                                      "def settings():\n    return {'target': {'compression': 8, 'pressure': 3}, 'narrow_target': {'compression': 5, 'pressure': 5}}\n")
client.submit(project)
client.finish()
'''
        config = {
            "source": {"scene": str(source / "fixture_rigid/scene.xml")},
            "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                        "command": ["python", "-c", agent], "memory": "2g", "cpus": 1, "pids": 64},
            "output_dir": str(output), "record_video": False,
            "budget": {"active_seconds": 300, "physics_ticks": 2000, "submissions": 1, "wall_seconds": 1200},
            "simulation": {"robot": "panda", "rgb": False, "depth": False, "calibration": False},
            "evaluation": {"source_dir": str(source), "source_entrypoint": "fixture_rigid/scene.xml", "manifest": "fixture_rigid/manifest.toml",
                           "entrypoint": "predictor.py", "metrics": ["fixture"], "timeout_seconds": 600},
        }
        try:
            result = run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual((result["status"], result["submissions"]), ("finished", 1))
        report = json.loads((output / "version-001/evaluation.json").read_text())
        self.assertEqual(report["status"], "ok", report)
        scores = report["scores"]["fixture"]
        self.assertEqual(scores["prediction"]["status"], "ok")
        self.assertEqual(scores["targets"]["target"]["trials"], 2)
        calls = json.loads((output / "predictor-001/predictor-calls.json").read_text())
        self.assertEqual([c["function"] for c in calls], ["<load>", "settings", "predict", "predict", "predict", "predict"])
        self.assertTrue((output / "version-001/evaluation" / scores["view"]["path"]).is_file())
        print("fixture end to end: " + json.dumps({k: scores["prediction"][k] for k in ("crps_mm", "oracle_crps_mm")}))


# Runs as the agent in a strict container: a tool is usable exactly when enabled, and otherwise absent.
TOOLS_AGENT = r'''
import base64, importlib.util, json, resource, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from sim2sim.client import Client
client = Client()
enabled = json.loads(sys.argv[1])
report = {"enabled": enabled}
for name in ("segmentation", "planning"):
    assert Path("/opt/public/tools", name).is_dir() == (name in enabled) and ("/opt/public/tools/" + name in client.task["task"]) == (name in enabled), name
assert importlib.util.find_spec("mobile_sam") is None and importlib.util.find_spec("plan") is None
names = [str(p) for root in ("/opt", "/usr", "/workspace", "/tmp", "/home") for p in Path(root).rglob("*") if p.name.startswith("mobile_sam")]
assert bool(names) == ("segmentation" in enabled), names
assert Path("/opt/public/tools").exists() == bool(enabled)
observation = client.observe()
Path("/workspace/reference.png").write_bytes(base64.b64decode(observation["rgb"]))
def tool(*args):
    before, clock = resource.getrusage(resource.RUSAGE_CHILDREN), time.perf_counter()
    out = subprocess.run(["python3", *args], capture_output=True, text=True, timeout=900)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout), {"process_wall_s": round(time.perf_counter() - clock, 2),
                                    "process_cpu_s": round(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 2)}
for name in enabled:
    try:
        Path("/opt/public/tools", name, "x").write_text("x")
        raise AssertionError("tool volume is writable")
    except OSError:
        pass
if "segmentation" in enabled:
    image = np.asarray(Image.open("/workspace/reference.png").convert("RGB")).astype(float)
    red = (image[..., 0] > 1.7 * image[..., 1]) & (image[..., 0] > 1.7 * image[..., 2]) & (image[..., 0] > 90)
    y, x = np.nonzero(red)
    seg = "/opt/public/tools/segmentation/segment.py"
    point, point_cost = tool(seg, "/workspace/reference.png", "/workspace/seg-point", "--point", "%d,%d" % (np.median(x), np.median(y)))
    box, box_cost = tool(seg, "/workspace/reference.png", "/workspace/seg-box", "--box", "%d,%d,%d,%d" % (x.min(), y.min(), x.max(), y.max()))
    fit = {}
    for name in ("point", "box"):  # the strict red threshold misses shaded cube faces: check recall and a tight box
        mask = np.load("/workspace/seg-%s/masks.npz" % name)["masks"][0]
        my, mx = np.nonzero(mask)
        fit[name] = {"red_recall": round(float((mask & red).sum() / red.sum()), 3),
                     "bbox_offset_px": int(np.abs(np.array([mx.min(), my.min(), mx.max(), my.max()]) - [x.min(), y.min(), x.max(), y.max()]).max())}
        assert fit[name]["red_recall"] > .9 and fit[name]["bbox_offset_px"] <= 3, fit
    auto, auto_cost = tool(seg, "/workspace/reference.png", "/workspace/seg-auto", "--auto")
    assert len(auto["masks"]) >= 2, auto
    report["segmentation"] = {"image_size": point["size"], "cpus": len(__import__("os").sched_getaffinity(0)), "red_block_fit": fit,
                              "point": {**point["timing"], **point_cost}, "box": {**box["timing"], **box_cost}, "auto_masks": len(auto["masks"]), "auto": {**auto["timing"], **auto_cost}}
if "planning" in enabled:
    project = Path("/workspace/project")
    shutil.copytree("/opt/public/robot", project / "robot")
    (project / "scene.xml").write_text("""<mujoco model="candidate"><compiler angle="radian" autolimits="true" meshdir="robot/assets"/>
<option timestep="0.002" integrator="implicitfast"/><worldbody><light pos="0 -1 3" dir="0 0 -1"/>
<geom name="floor" type="plane" size="3 3 .1"/><geom name="table" type="box" pos="0 0 .35" size=".65 .5 .05"/>
<geom name="pedestal" type="box" pos="0 -.65 .2" size=".13 .13 .2"/>
<body name="guess" pos="-.15 0 .46"><freejoint/><geom type="box" size=".06 .06 .06" mass=".3"/></body>
</worldbody><include file="robot/panda.xml"/></mujoco>""")
    planner, scene = "/opt/public/tools/planning/plan.py", str(project / "scene.xml")
    ik, ik_cost = tool(planner, scene, "ik", "--target", "-0.15", "0", "0.62", "--quat", "0", "1", "0", "0")
    assert ik["converged"] and ik["collision_free"], ik
    start = observation["proprioception"]["joint_positions_rad"]
    path, path_cost = tool(planner, scene, "plan", "--start", *map(str, start), "--goal", *map(str, ik["joint_targets"]))
    for q in path["joint_targets"]:
        client.arm_target(q, .08, ticks=20)
    final = client.observe(ticks=300)["proprioception"]["joint_positions_rad"]
    error = max(abs(a - b) for a, b in zip(final, ik["joint_targets"]))
    assert error < .05, (final, ik)
    report["planning"] = {"ik": {"position_error_m": ik["position_error_m"], **ik_cost}, "plan": {k: path[k] for k in ("method", "corners", "collision_checks", "seconds")},
                          "plan_process": path_cost, "waypoints": len(path["joint_targets"]), "reference_tracking_error_rad": round(error, 4)}
client.progress(json.dumps(report), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_TOOLS_OCI_TEST") == "1", "requires the tools image (trusted-image-tools.json) and explicit opt-in")
class AgentToolsOCITests(unittest.TestCase):
    """SIM2SIM_TOOLS_OCI_TEST=1 SIM2SIM_OCI_TEST=1 SIM2SIM_TRUSTED_IMAGE_RECORD=experiments/images/trusted-image-tools.json
    SIM2SIM_PROCESS_LIMIT_BACKEND=slurm_step sbatch -c 8 --mem=16G -t 40 --export=ALL scripts/test.slurm tests/test_oci.py"""
    def run_agent(self, tools):
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/agent-tools" / "-".join([os.environ.get("SLURM_JOB_ID", "local"), *(tools or ["none"]), uuid.uuid4().hex[:8]])
        config = {
            "source": {"scene": str(root / "environments/panda/blocks/scene.xml")}, "tools": {name: True for name in tools},
            "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE, "command": ["python", "-c", TOOLS_AGENT, json.dumps(tools)],
                        "memory": "8g", "cpus": 4, "pids": 256, "workspace": "1g"},
            "output_dir": str(output), "record_video": False,
            "budget": {"active_seconds": 1200, "physics_ticks": 20000, "submissions": 1},
            "simulation": {"robot": "panda", "camera": "fixed", "width": 320, "height": 240, "rgb": True, "depth": False, "calibration": True},
            "evaluation": {"source_dir": str(root / "environments/panda"), "source_entrypoint": "blocks/scene.xml", "manifest": "blocks/manifest.toml",
                           "camera": "fixed", "width": 160, "height": 120, "timeout_seconds": 120},
        }
        try:
            result = run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished", result)
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line][-1]
        print("agent tools %s: %s" % (tools, report["text"]))
        return json.loads(report["text"])

    def test_enabled_tools_work_and_disabled_tools_are_absent(self):
        report = self.run_agent(["segmentation", "planning"])
        self.assertGreater(report["segmentation"]["red_block_fit"]["box"]["red_recall"], .9)
        self.assertLess(report["planning"]["reference_tracking_error_rad"], .05)
        self.assertEqual(self.run_agent([]), {"enabled": []})


SAM3D_AGENT = r'''
import base64, io, json
from pathlib import Path
import numpy as np
from PIL import Image
from sim2sim.client import Client
client = Client()
assert "sam3d" in client.task["actions"] and "sam3d" in client.task["action_schema"] and "controller action sam3d" in client.task["task"]
assert not Path("/opt/public/tools").exists() and not any("spool" in p.name for p in Path("/opt").rglob("*"))
found = sorted(str(p) for p in Path("/opt").rglob("*sam3d*"))
assert all(p.endswith(("/sim2sim/sam3d.py", "/sim2sim/__pycache__/sam3d.cpython-312.pyc")) for p in found), found  # package module only
observation = client.observe()
mask = np.zeros((240, 320), np.uint8)
mask[100:140, 140:180] = 255
data = io.BytesIO()
Image.fromarray(mask).save(data, "PNG")
result = client.request("sam3d", image_png_b64=observation["rgb"], mask_png_b64=base64.b64encode(data.getvalue()).decode(), seed=7)["sam3d"]
report = {"keys": sorted(result), "faces": result["faces"], "ply_header": base64.b64decode(result["mesh_ply_b64"])[:3].decode(), "model": result["model"]}
try:
    client.request("sam3d", image_png_b64=observation["rgb"], mask_png_b64=observation["rgb"])
    raise AssertionError("an RGB mask was accepted")
except RuntimeError as exc:
    report["rejected"] = str(exc)
client.progress(json.dumps(report), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class Sam3dRelayOCITests(unittest.TestCase):
    """The strict controller relays the agent's sam3d action to a (fake-model) service over a private spool."""
    def test_sam3d_relay_round_trip_is_audited(self):
        import tempfile, threading
        import numpy as np
        from sim2sim.audit import read_audit
        from sim2sim.runtime import run
        from sim2sim.sam3d import serve
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/sam3d-relay" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        spool, stop = Path(tempfile.mkdtemp()), threading.Event()
        model = lambda rgb, mask, seed: (np.eye(3).tolist() + [[0, 0, 0]], [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], [[9, 9, 9]] * 4,
                                         {"rotation_wxyz": [1, 0, 0, 0], "translation": [0, 0, 2], "scale": [seed] * 3})
        service = threading.Thread(target=serve, args=(spool, model, {"name": "fake"}, stop))
        service.start()
        time.sleep(.5)
        config = {"source": {"scene": str(root / "environments/blocks/scene.xml")}, "tools": {"sam3d": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", SAM3D_AGENT], "memory": "1g", "cpus": 1, "pids": 64},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 180, "physics_ticks": 300, "submissions": 1},
                  "simulation": {"camera": "fixed", "width": 320, "height": 240, "rgb": True, "depth": False, "calibration": True},
                  "evaluation": {"source_dir": str(root / "environments/blocks"), "camera": "fixed", "width": 160, "height": 120, "timeout_seconds": 120}}
        try:
            with patch.dict(os.environ, {"SIM2SIM_SAM3D_SPOOL": str(spool)}):
                run(config)
        finally:
            stop.set()
            service.join()
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = json.loads([json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line][-1]["text"])
        print("sam3d relay: " + json.dumps(report))
        self.assertEqual(report["keys"], ["faces", "frame", "layout", "mesh_ply_b64", "model", "seed", "vertices"])
        self.assertEqual((report["faces"], report["ply_header"], report["model"]), (4, "ply", "fake"))
        self.assertIn("grayscale", report["rejected"])
        self.assertEqual(json.loads((output / "manifest.json").read_text())["sam3d_service"]["model"], {"name": "fake"})
        calls = [event for _, event in read_audit(output) if event.get("kind") == "sam3d_call"]
        self.assertEqual([(call["ok"], call["seed"]) for call in calls], [(True, 7)])
        self.assertFalse(list(spool.rglob("*.json")))


CAMERA_AGENT = r'''
import numpy as np
from pathlib import Path
from sim2sim.client import Client
client = Client()
assert "camera" in client.task["actions"] and client.task["public_tool_config"]["movable_camera"] is True
project = Path("/workspace/project")
project.mkdir()
(project / "scene.xml").write_text("""<mujoco><worldbody><light pos="0 0 3"/><camera name="fixed" pos="1 -1 1" xyaxes="0.7 0.7 0 -0.4 0.4 0.8"/>
<geom name="floor" type="plane" size="2 2 0.1"/><body name="object" pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.1 0.1"/></body></worldbody></mujoco>""")
client.load_reconstruction(project)
for world in ("reference", "reconstruction"):
    observation = client.request("camera", world=world, pos=[0, -1.4, 1.1], lookat=[0, 0, 0.1])["observation"]
    pose = np.array(observation["calibration"]["world_from_camera"])
    assert np.allclose(pose[:3, 3], [0, -1.4, 1.1], atol=1e-6) and observation["total_ticks"] == 0, (world, pose, observation["total_ticks"])
client.submit(project)
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class MovableCameraOCITests(unittest.TestCase):
    """simulation.movable_camera: the agent re-aims both worlds' observation cameras through the strict controller."""
    def test_camera_action_in_both_worlds_without_ticks(self):
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/movable-camera" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(root / "environments/blocks/scene.xml")},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", CAMERA_AGENT], "memory": "1g", "cpus": 1, "pids": 64},
                  "output_dir": str(output), "budget": {"active_seconds": 180, "physics_ticks": 100, "submissions": 1},
                  "simulation": {"camera": "fixed", "width": 160, "height": 120, "rgb": True, "calibration": True, "movable_camera": True},
                  "evaluation": {"source_dir": str(root / "environments/blocks"), "camera": "fixed", "width": 80, "height": 60,
                                 "timeout_seconds": 120}}
        result = run(config)
        self.assertEqual((result["total_ticks"], result["submissions"]), (0, 1))
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        cameras = [event for event in events if event.get("op") == "camera"]
        self.assertEqual(len(cameras), 2)
        self.assertTrue(all(event.get("ok", True) for event in events))


# Runs as the agent in a strict Shadow-hand container: the local_controller tool reproduces the reconstruction world exactly,
# and the pausable-bash process control (subreaper, /proc, SIGSTOP/SIGKILL of a detached tree) works without capabilities.
TOUCH_AGENT = r'''
import ctypes, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
sys.path[:0] = ["/opt/public/tools/local_controller", "/opt/agent"]
import localsim, sandbox_agent
from sim2sim.client import Client
from sim2sim.robots import HAND_ACTUATORS, HAND_HOME
client = Client()
assert "/opt/public/tools/local_controller" in client.task["task"]
assert json.loads(Path("/opt/public/tools/local_controller/public_tool_config.json").read_text()) == client.task["public_tool_config"]
project = Path("/workspace/project")
shutil.copytree("/opt/public/robot", project / "robot", copy_function=shutil.copyfile)  # fresh mtimes: the fixture's predate ZIP's 1980
(project / "scene.xml").write_text("""<mujoco model="guess"><compiler angle="radian" autolimits="true" meshdir="robot/assets"/>
<worldbody><camera name="fixed" pos="0.58 -0.42 0.38" xyaxes="0.8229 0.5682 0 -0.3213 0.4654 0.8247"/>
<geom name="floor" type="plane" pos="0 0 -0.1" size="1 1 .05"/>
<body name="guess" pos="0.3 0 0.04"><freejoint/><geom type="box" size=".03 .02 .015" density="500"/></body>
</worldbody><include file="robot/shadow_hand.xml"/></mujoco>""")
client.load_reconstruction(project)
home = [HAND_HOME.get(n.replace("_A_", "_")[:-1] + "1", 0) + HAND_HOME.get(n.replace("_A_", "_")[:-1] + "2", 0) if n.endswith("J0")
        else HAND_HOME.get(n.replace("_A_", "_"), 0) for n in HAND_ACTUATORS]
curl = [1.5708 if n[-3:] == "FJ3" else 3.0 if n[-3:] == "FJ0" else v for n, v in zip(HAND_ACTUATORS, home)]
steps = [{"op": "observe", "ticks": 10}, {"op": "hand_target", "actuator_targets": curl, "ticks": 200}, {"op": "reset"}, {"op": "observe"}]
remote = [client.request(s["op"], world="reconstruction", **{k: v for k, v in s.items() if k != "op"})["observation"] for s in steps]
local = localsim.LocalController(project)
assert [local.act(s) for s in steps] == remote, "local copy differs from the reconstruction world"
cells = localsim.taxels(remote[1]["proprioception"]["joint_positions_rad"])
assert len(cells) == 6 and all(c["surface_point_m"] for c in cells["middle"]["cells"][1])
assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
job = subprocess.Popen(["bash", "-c", "(setsid bash -c 'while :; do echo x >> /tmp/d; sleep .05; done' &); while :; do echo x >> /tmp/f; sleep .05; done"],
                       start_new_session=True)
time.sleep(1)
size = lambda: [os.path.getsize("/tmp/" + n) for n in "fd"]
sandbox_agent.signal_tree(signal.SIGSTOP)
paused, before = sandbox_agent.descendants(), size()
time.sleep(.5)
assert len(paused) >= 3 and all(s in "tT" for s in paused.values()) and size() == before, (paused, before, size())
sandbox_agent.signal_tree(signal.SIGCONT)
time.sleep(.5)
assert all(a > b for a, b in zip(size(), before))
sandbox_agent.signal_tree(signal.SIGKILL)
job.wait()
sandbox_agent.reap()
assert sandbox_agent.descendants() == {}
client.progress(json.dumps({"exact_steps": len(steps), "paused_processes": len(paused)}), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class TouchHarnessOCITests(unittest.TestCase):
    def test_local_controller_matches_reconstruction_world_and_bash_tree_control(self):
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/touch-harness" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(root / "environments/shadow_hand/hand_prism/scene.xml")}, "tools": {"local_controller": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", TOUCH_AGENT], "memory": "4g", "cpus": 2, "pids": 128, "workspace": "1g"},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 600, "physics_ticks": 5000, "submissions": 1},
                  "simulation": {"robot": "shadow_hand", "camera": "fixed", "width": 320, "height": 240, "rgb": False, "depth": False,
                                 "calibration": False, "tactile": True},
                  "evaluation": {"source_dir": str(root / "environments/shadow_hand"), "source_entrypoint": "hand_prism/scene.xml",
                                 "manifest": "hand_prism/manifest.toml", "camera": "fixed", "width": 80, "height": 60, "timeout_seconds": 120}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        print("touch harness: " + report[-1]["text"])

    def test_panda_shadow_touch_level_end_to_end(self):
        """The arm-mounted hand fixture on the L3 bin level: both actions, the local copy, a scene + parameters.json submission."""
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/touch-harness" / ("oci-arm-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(root / "environments/panda_shadow/bin_spiky/scene.xml")}, "tools": {"local_controller": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", ARM_SHADOW_AGENT], "memory": "3g", "cpus": 2, "pids": 128, "workspace": "1g",
                              "worker": {"memory": "2g", "cpus": 1}},  # agent + reconstruction worker + evaluator fit the 4-CPU 8G job
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 600, "physics_ticks": 5000, "submissions": 1},
                  "simulation": {"robot": "panda_shadow", "camera": "fixed", "width": 320, "height": 240, "rgb": False, "depth": False,
                                 "calibration": False, "tactile": True},
                  "evaluation": {"source_dir": str(root / "environments/panda_shadow"), "source_entrypoint": "bin_spiky/scene.xml",
                                 "manifest": "bin_spiky/manifest.toml", "metrics": ["objects", "identification"], "camera": "fixed",
                                 "width": 80, "height": 60, "timeout_seconds": 180}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        print("panda_shadow touch level: " + report[-1]["text"])

    def test_no_reset_run_harness_offers_no_reset_tool(self):
        """resets = false: the agent image's harness builds no reset tool, and a reset request is rejected."""
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/touch-harness" / ("oci-noreset-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(root / "environments/blocks/scene.xml")},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", NO_RESET_AGENT], "memory": "3g", "cpus": 2, "pids": 128, "workspace": "1g",
                              "worker": {"memory": "2g", "cpus": 1}},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 300, "physics_ticks": 1000, "submissions": 1},
                  "simulation": {"camera": "fixed", "width": 80, "height": 60, "resets": False},
                  "evaluation": {"source_dir": str(root / "environments"), "source_entrypoint": "blocks/scene.xml",
                                 "manifest": "blocks/manifest.toml", "camera": "fixed", "width": 80, "height": 60, "timeout_seconds": 120}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        print("no-reset harness: " + report[-1]["text"])


    def test_weld_grasp_rotates_and_senses_torque_in_agent_container(self):
        """grasp = "weld": inside the agent image, the harness offers move's rotation; a welded block lifted and turned in
        the reference and the reconstruction world reads a wrench with the weld's couple; refreshing it costs no ticks."""
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/touch-harness" / ("oci-weld-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(root / "environments/blocks/scene.xml")},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", WELD_AGENT], "memory": "3g", "cpus": 2, "pids": 128, "workspace": "1g",
                              "worker": {"memory": "2g", "cpus": 1}},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 300, "physics_ticks": 3000, "submissions": 1},
                  "simulation": {"camera": "fixed", "width": 160, "height": 120, "wrench": True, "grasp": "weld", "grasp_slip_rad": 1.0},
                  "evaluation": {"source_dir": str(root / "environments"), "source_entrypoint": "blocks/scene.xml",
                                 "manifest": "blocks/manifest.toml", "camera": "fixed", "width": 160, "height": 120, "timeout_seconds": 120}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        print("weld harness: " + report[-1]["text"])


WELD_AGENT = r'''
import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
client = Client()
tools = {tool["name"]: tool["parameters"] for tool in sandbox_agent.tool_schemas(client.task)}
assert client.task["public_tool_config"]["grasp"] == "weld" and "rotation" in tools["move"]["properties"], tools["move"]
project = Path("/workspace/project")
project.mkdir(parents=True, exist_ok=True)
(project / "scene.xml").write_text("""<mujoco><option timestep="0.002"/>
<worldbody><camera name="fixed" pos="1.4 -1.8 1.5" xyaxes="0.789 0.614 0 -0.330 0.424 0.843" fovy="45"/>
<geom type="plane" size="3 3 .1"/><geom type="box" pos="0 0 .35" size=".65 .5 .05"/>
<body name="red" pos="-.15 0 .46"><freejoint/><geom type="box" size=".06 .06 .06" mass=".25" rgba=".85 .15 .12 1"/></body>
</worldbody></mujoco>""")
client.load_reconstruction(project)
readings = {}
for world in ("reference", "reconstruction"):
    rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(client.observe(world=world)["rgb"]))).convert("RGB")).astype(int)
    vs, us = np.nonzero((rgb[..., 0] > 60) & (rgb[..., 0] > 2 * rgb[..., 1]) & (rgb[..., 0] > 2 * rgb[..., 2]))
    assert len(us), world
    assert client.grasp([int(np.median(us)), int(np.median(vs))], world=world)["grasped"], world
    client.move([0, 0, .15], ticks=300, rotation=[.8, 0, 0], world=world)
    held = client.observe(ticks=200, world=world)
    again = client.observe(world=world)
    assert held["grasped"] and again["total_ticks"] == held["total_ticks"] and again["wrench"] == held["wrench"], world
    wrench = held["wrench"]
    assert wrench["active"] and -2.6 < wrench["force"][2] < -2.3 and np.linalg.norm(wrench["torque"]) > .02, (world, wrench)
    readings[world] = wrench
client.progress(json.dumps({"move_tool": tools["move"]["properties"]["rotation"], "readings": readings}), origin="agent")
client.finish()
'''


NO_RESET_AGENT = r'''
import json, sys
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
client = Client()
names = [tool["name"] for tool in sandbox_agent.tool_schemas(client.task)]
assert "reset" not in client.task["actions"] and "reset" not in names and "observe" in names, names
try:
    client.request("reset")
    raise AssertionError("reset was accepted")
except RuntimeError as exc:
    assert "reset is not available" in str(exc), exc
client.request("observe", ticks=1)
client.progress(json.dumps({"tools": names}), origin="agent")
client.finish()
'''


ARM_SHADOW_AGENT = r'''
import json, shutil, sys
from pathlib import Path
sys.path[:0] = ["/opt/public/tools/local_controller"]
import localsim
from sim2sim.client import Client
from sim2sim.robots import ARM_HOME, HAND_ACTUATORS, joints
client = Client()
assert {"arm_target", "hand_target"} <= set(client.task["actions"]) and "grasp" not in client.task["actions"], client.task["actions"]
project = Path("/workspace/project")
shutil.copytree("/opt/public/robot", project / "robot", copy_function=shutil.copyfile)
(project / "scene.xml").write_text("""<mujoco model="guess"><compiler angle="radian" autolimits="true" meshdir="robot/assets"/>
<worldbody><camera name="fixed" pos="0 -1.2 1.0" xyaxes="1 0 0 0 0.6 0.8"/><geom name="table" type="box" pos="0 -0.08 0.39" size=".38 .34 .01"/>
<body name="ball" pos="0 -0.12 0.44"><freejoint/><geom type="sphere" size=".024" density="1000"/></body>
</worldbody><include file="robot/panda_shadow.xml"/></mujoco>""")
(project / "parameters.json").write_text(json.dumps({"spiky_ball_xyz": [0, -0.12, 0.44]}))
client.load_reconstruction(project)
arm = list(ARM_HOME["panda_shadow"])
arm[0] += .1
steps = [{"op": "observe", "ticks": 10}, {"op": "arm_target", "joint_targets": arm, "ticks": 100},
         {"op": "hand_target", "actuator_targets": [0.] * len(HAND_ACTUATORS), "ticks": 50}, {"op": "reset"}, {"op": "observe"}]
remote = [client.request(s["op"], world="reconstruction", **{k: v for k, v in s.items() if k != "op"})["observation"] for s in steps]
local = localsim.LocalController(project)
assert [local.act(s) for s in steps] == remote, "local copy differs from the reconstruction world"
reference = client.request("arm_target", joint_targets=arm, ticks=100)["observation"]
assert "rgb" not in reference and "depth" not in reference and "tactile" in reference and len(reference["proprioception"]["joint_positions_rad"]) == len(joints("panda_shadow"))
assert client.submit(project)["status"] == "ok"
client.progress(json.dumps({"exact_steps": len(steps), "joints": len(reference["proprioception"]["joint_positions_rad"])}), origin="agent")
client.finish()
'''


DIE_AGENT = r'''
import base64, io, json, time, zipfile
from sim2sim.client import Client
client = Client()
task = client.task
assert task["submission"]["kind"] == "predictor" and "throw" in task["actions"] and "load_reconstruction" not in task["actions"]
thrown = client.request("throw", protocol="spin")["observation"]
time.sleep(.3)
frames = client.request("frames", since=thrown["frame"] - 1, limit=10)["frames"]
assert all(abs(f["time"] - .04 * i) < 1e-9 for i, f in enumerate(frames)) and len(frames) >= 4, [f["time"] for f in frames]
import subprocess, sys, types  # the channel tool in the agent image: the harness relays a program's request
sys.path.insert(0, "/opt/agent")
import sandbox_agent
shim = types.SimpleNamespace(task=task, client=client, channel_requests=0)
channel = sandbox_agent.ControllerChannel(shim)
channel.serve(True)
relayed = subprocess.run([sys.executable, "-c", "from sim2sim.client import Channel; print(len(Channel().request('frames', since=0, limit=2)['frames']))"],
                         capture_output=True, text=True, timeout=60)
channel.close()
assert relayed.stdout.strip() == "2" and shim.channel_requests == 1, relayed
PREDICT ="""import json, os, socket, sys
from pathlib import Path
hits = [str(p) for root in ("/opt", "/workspace", "/tmp", "/home", "/usr/local", "/etc", "/srv", "/mnt", "/var") if Path(root).is_dir()
        for p in Path(root).rglob("*") if p.name in ("manifest.toml", "scene.xml", "trials.json") or "die_slug" in p.name]
try:
    socket.create_connection(("1.1.1.1", 53), timeout=.5); network = True
except OSError:
    network = False
print(json.dumps({"isolation": {"uid": os.getuid(), "hits": hits, "network": network, "controller": Path("/tmp/sim2sim-controller.sock").exists(),
                                "cwd": os.getcwd(), "env": sorted(os.environ)}}), file=sys.stderr, flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if m["type"] == "start":
        faces = m["faces"]
        print(json.dumps({"type": "ready"}), flush=True)
    elif m["type"] == "frame" and m["index"] == 0:
        assert "rgb" in m and "depth" in m
        print(json.dumps({"type": "prediction", "trial": m["trial"], "probabilities": [1 / faces] * faces}), flush=True)
    elif m["type"] == "end":
        break
"""
bundle = io.BytesIO()
with zipfile.ZipFile(bundle, "w") as archive:
    archive.writestr("predict.py", PREDICT)
assert client.request("submit", project_b64=base64.b64encode(bundle.getvalue()).decode())["status"] == "ok"
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class DieRealtimeOCITests(unittest.TestCase):
    """A real-time die run: the agent throws and reads frames, and its predictor runs in its own isolated container."""
    def test_predictor_runs_isolated_on_real_time_streams(self):
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        output = root / "experiments/validation/die-oci" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        scene = root / "environments/die_biased/scene.xml"
        config = {"source": {"scene": str(scene)}, "tools": {"channel": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE, "command": ["python", "-c", DIE_AGENT],
                              "memory": "1g", "cpus": 1, "pids": 64},
                  "output_dir": str(output), "record_video": False, "budget": {"wall_only": True, "wall_seconds": 900},
                  "simulation": {"camera": "fixed", "width": 160, "height": 120, "rgb": True, "depth": True, "calibration": True,
                                 "realtime": True, "frame_rate": 25},
                  "evaluation": {"source_dir": str(scene.parent), "metrics": ["die"], "entrypoint": "predict.py", "die": {"trials_per_protocol": 2, "empirical_throws": 3}}}
        result = run(config)
        self.assertEqual((result["status"], result["submissions"]), ("finished", 1))
        report = json.loads((output / "version-001/evaluation.json").read_text())
        self.assertEqual((report["status"], report["predictor_ready"], report["scores"]["die"]["on_time"]), ("ok", True, 8), report)
        self.assertAlmostEqual(report["scores"]["die"]["brier"], 11 / 12)
        self.assertEqual(report["scores"]["die"]["baselines"]["oracle"]["brier"], 0)
        isolation = json.loads([line for line in (output / "predictor-001/predictor.stderr.log").read_text().splitlines() if "isolation" in line][0])["isolation"]
        print("predictor isolation: " + json.dumps(isolation))
        self.assertEqual((isolation["uid"], isolation["hits"], isolation["network"], isolation["controller"]), (65532, [], False, False))
        self.assertTrue((output / "die-view.html").is_file())
        self.assertIsNone(json.loads((output / "termination.json").read_text())["realtime_world"]["error"])


# Runs as the agent in a real-time run with realtime_reply = "finish" and realtime_reconstruction = true: the harness keeps
# the world field and adds its one sentence, the reconstruction world is lock-step, and a real-time move replies after its
# last tick. The project is the level's own scene text, so the host-computed pixel hits the red block in both worlds.
BOTH_WORLDS_AGENT = r'''
import json, sys, time
from pathlib import Path
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
SCENE, PIXEL = __DATA__
client = Client()
task = client.task
assert task["worlds"]["available"] == ["reference", "reconstruction"] and task["public_tool_config"]["realtime_reply"] == "finish"
tools = {tool["name"]: tool["parameters"] for tool in sandbox_agent.tool_schemas(task)}
assert all("world" in tools[op]["required"] for op in ("observe", "move", "sequence")) and "world" not in tools["frames"]["properties"]
assert sandbox_agent.REALTIME_RECONSTRUCTION in sandbox_agent.prompts(task)[0]
project = Path("/workspace/project")
project.mkdir()
(project / "scene.xml").write_text(SCENE)
client.load_reconstruction(project)
settled = client.observe(500, world="reconstruction")
time.sleep(.5)
still = client.observe(world="reconstruction")
grasp = client.grasp(PIXEL, world="reconstruction")
moved = client.move([0, 0, .1], 100, world="reconstruction")
released = client.release(10, world="reconstruction")
reference = client.grasp(PIXEL)
sent = time.monotonic()
lifted = client.move([0, 0, .1], 300)
elapsed = time.monotonic() - sent
dropped = client.release()
try:
    client.request("frames", world="reconstruction")
    frames_rejected = False
except RuntimeError:
    frames_rejected = True
frames = client.request("frames", since=lifted["frame"] - 1, limit=3)["frames"]
client.progress(json.dumps({"reconstruction": [o["total_ticks"] for o in (settled, still, grasp, moved, released)],
                            "grasped": [o["grasped"] for o in (grasp, moved, released, reference, lifted, dropped)], "elapsed": elapsed,
                            "frames": [f["frame"] for f in frames], "lifted_frame": lifted["frame"], "frames_rejected": frames_rejected}), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class RealtimeReconstructionOCITests(unittest.TestCase):
    def test_finish_replies_beside_a_lockstep_reconstruction_world(self):
        from sim2sim.audit import read_audit
        from sim2sim.runtime import run
        from sim2sim.simulation import Simulation
        import numpy as np
        root = Path(__file__).resolve().parents[1]
        scene = root / "environments/blocks/scene.xml"
        simulation = {"camera": "fixed", "width": 160, "height": 120, "rgb": True, "calibration": True}
        sim = Simulation(scene, simulation)
        sim.action({"op": "observe", "ticks": 500}, render=False)  # where the red block rests
        calibration = sim.calibration()
        pose, k = np.array(calibration["world_from_camera"]), np.array(calibration["intrinsics"])
        c = pose[:3, :3].T @ (sim._data.xpos[sim._model.body("block_red").id] - pose[:3, 3])
        pixel = [round(float(k[0, 2] + k[0, 0] * c[0] / -c[2])), round(float(k[1, 2] - k[1, 1] * c[1] / -c[2]))]
        sim.close()
        output = root / "experiments/validation/realtime-reconstruction-oci" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(scene)}, "tools": {"sequence": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", BOTH_WORLDS_AGENT.replace("__DATA__", repr((scene.read_text(), pixel)))],
                              "memory": "1g", "cpus": 1, "pids": 64},
                  "output_dir": str(output), "record_video": False, "budget": {"wall_only": True, "wall_seconds": 600},
                  "simulation": {**simulation, "realtime": True, "frame_rate": 25, "realtime_reply": "finish", "realtime_reconstruction": True},
                  "evaluation": {"source_dir": str(scene.parent), "camera": "fixed", "width": 80, "height": 60, "timeout_seconds": 120}}
        try:
            result = run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(result["status"], "finished", (output / "termination.json").read_text())
        report = json.loads([json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line][-1]["text"])
        print("realtime reconstruction: " + json.dumps(report))
        self.assertEqual(report["reconstruction"], [500, 500, 500, 600, 610])
        self.assertEqual(report["grasped"], [True, True, False, True, True, False])
        self.assertTrue(report["frames_rejected"] and report["frames"][0] == report["lifted_frame"])
        self.assertGreaterEqual(report["elapsed"], 300 * .002)  # the reply arrives only after the move's 300 ticks
        events = [event for _, event in read_audit(output)]
        applied = [e["state"]["total_ticks"] for e in events if e.get("kind") == "applied"]
        finished = [e["state"]["total_ticks"] for e in events if e.get("kind") == "finished"]
        self.assertEqual(finished, [applied[1] + 300])
        self.assertIsNone(json.loads((output / "termination.json").read_text())["realtime_world"]["error"])


# Runs as the agent on the childproof bottle level with two weld grasps (environments/bottle_contents): both grasps take
# grasp_index and the harness requires it; it holds the bottle with grasp 1, pushes the cap past its preload with grasp 0,
# turns it a quarter turn, lifts it off, sets it aside and looks into the open bottle, then submits a crude closed model.
BOTTLE_AGENT = r'''
import json, sys
from pathlib import Path
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
SHELL, BOTTLE = __PIXELS__
client = Client()
task = client.task
assert task["public_tool_config"]["point_grasps"] == 2 and "point_grasps" in task["observation_contract"]
tools = {tool["name"]: json.dumps(tool) for tool in sandbox_agent.tool_schemas(task)}
assert all("grasp_index" in tools[op] for op in ("grasp", "move", "release")), tools["grasp"]
assert client.grasp(BOTTLE, grasp_index=1)["grasped"] == [False, True]
observation = client.grasp(SHELL, grasp_index=0)
assert observation["grasped"] == [True, True] and len(observation["wrench"]) == 2
push = client.move([0, 0, -.008], ticks=300, grasp_index=0)
client.move([0, 0, 0], ticks=500, grasp_index=0, rotation=[0, 0, 1.5707963])
client.move([0, 0, .008], ticks=300, grasp_index=0)
client.release(grasp_index=1)
client.move([0, 0, .06], ticks=400, grasp_index=0)
client.move([.08, 0, 0], ticks=400, grasp_index=0)
client.release(ticks=200, grasp_index=0)
client.request("camera", pos=[0.0, -0.03, 0.62], lookat=[0.0, 0.0, 0.42])
project = Path("/workspace/project")
project.mkdir()
(project / "scene.xml").write_text("""<mujoco model="guess"><worldbody><light pos="0 0 3"/>
<camera name="fixed" pos="0.17 -0.24 0.6" xyaxes="0.82 0.58 0 -0.3 0.42 0.86"/><geom name="table" type="box" pos="0 0 .35" size=".3 .3 .05"/>
<body name="bottle" pos="0 0 .44"><freejoint/><geom type="cylinder" size=".0225 .04" density="300"/></body>
<body name="cap" pos="0 0 .495"><freejoint/><geom type="cylinder" size=".0255 .012" density="300"/></body>
</worldbody></mujoco>""")
assert client.submit(project)["status"] == "ok"
client.progress(json.dumps({"push_wrench": push["wrench"], "grasped": push["grasped"]}), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class BottleOCITests(unittest.TestCase):
    def test_two_weld_grasps_open_the_bottle_end_to_end(self):
        """Two weld grasps through the strict controller open the childproof bottle; the private bottle metric and the
        post-run behaviour pass see the opening and the contents."""
        import tomllib
        from sim2sim import bottle
        from sim2sim.audit import read_audit
        from sim2sim.runtime import run
        from sim2sim.simulation import Simulation
        root = Path(__file__).resolve().parents[1]
        level = root / "environments/bottle_contents"
        table = tomllib.loads((level / "manifest.toml").read_text())["bottle"]
        simulation = {"camera": "fixed", "width": 320, "height": 240, "rgb": True, "depth": True, "calibration": True, "wrench": True,
                      "movable_camera": True, "point_grasps": 2, "grasp": "weld"}
        source = Simulation(level / "scene.xml", simulation)
        pixels = bottle.pixels(source, table)
        source.close()
        output = root / "experiments/validation/bottle-oci" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(level / "scene.xml")}, "tools": {"sequence": True},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", BOTTLE_AGENT.replace("__PIXELS__", repr(pixels))], "memory": "3g", "cpus": 2,
                              "pids": 128, "workspace": "1g", "worker": {"memory": "2g", "cpus": 1}},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 900, "physics_ticks": 5000, "submissions": 1},
                  "simulation": simulation,
                  "evaluation": {"source_dir": str(level), "metrics": ["bottle", "objects"], "camera": "fixed", "width": 320, "height": 240,
                                 "timeout_seconds": 900}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        behaviour = bottle.analyse(output)
        self.assertTrue(behaviour["opened"] and behaviour["contents_seen"], behaviour)
        reports = [event["report"] for _, event in read_audit(output) if event.get("kind") == "evaluation" and event.get("report")]
        self.assertTrue(reports and reports[-1]["status"] == "ok", reports[-1:])
        scores = reports[-1]["scores"]
        self.assertIsNotNone(scores["bottle"]["outcome_agreement"])
        self.assertEqual({r["name"] for r in scores["objects"]["per_object"] if r["candidate_body"] is None}, {"cube", "rod", "ball"})
        print("bottle: " + report[-1]["text"] + " " + json.dumps(behaviour))


# Runs as the agent of a two-phase blocks run ([phases]): explore, begin_task, then the task phase without resets.
PHASES_AGENT = r'''
import json, sys
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
client = Client()
task = client.task
names = [tool["name"] for tool in sandbox_agent.tool_schemas(task)]
assert task["phases"]["current"] == "explore" and "begin_task" in names and "reset" in names and "Stack" not in json.dumps(task), names
assert sandbox_agent.prompts(task)[0] == sandbox_agent.SYSTEM_PHASES % sandbox_agent.PHASES_WORLDS["lockstep"]
client.observe(ticks=5)
client.reset()
reply = client.begin_task()
phase = client.phase
try:
    client.reset()
    rejected = None
except RuntimeError as exc:
    rejected = str(exc)
task_tools = [tool["name"] for tool in sandbox_agent.tool_schemas({**task, "actions": phase["actions"], "worlds": phase["worlds"]})]
after = client.observe(ticks=2)
client.progress(json.dumps({"status": reply["status"], "phase": {k: v for k, v in phase.items() if k != "observation"},
                            "rgb": "rgb" in phase["observation"], "rejected": rejected, "tools": task_tools, "ticks": after["total_ticks"]}), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class TwoPhaseOCITests(unittest.TestCase):
    def test_begin_task_phase_block_and_task_rules_in_agent_container(self):
        from sim2sim.audit import read_audit
        from sim2sim.runtime import run
        root = Path(__file__).resolve().parents[1]
        scene = root / "environments/blocks/scene.xml"
        statement = "Stack the red block on the blue block."
        output = root / "experiments/validation/phases-oci" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(scene)},
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", PHASES_AGENT], "memory": "1g", "cpus": 1, "pids": 64},
                  "output_dir": str(output), "record_video": False, "budget": {"wall_only": True, "wall_seconds": 120},
                  "simulation": {"camera": "fixed", "width": 160, "height": 120, "rgb": True, "calibration": True},
                  "phases": {"explore_seconds": 60, "task_seconds": 60, "task": statement, "task_resets": False},
                  "evaluation": {"source_dir": str(scene.parent), "camera": "fixed", "width": 80, "height": 60, "timeout_seconds": 120}}
        try:
            result = run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(result["status"], "finished", (output / "termination.json").read_text())
        report = json.loads([json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line][-1]["text"])
        print("two-phase: " + json.dumps(report))
        self.assertEqual((report["status"], report["phase"]["task"], report["phase"]["resets"]), ("task phase started", statement, False))
        self.assertTrue(report["rgb"] and 0 < report["phase"]["remaining_wall_seconds"] <= 60)
        self.assertEqual(report["rejected"], "reset is not available in the task phase")
        self.assertFalse({"reset", "begin_task"} & set(report["tools"]))
        self.assertEqual(report["ticks"], 7)
        events = [event for _, event in read_audit(output)]
        self.assertEqual([(e["phase"], e.get("trigger")) for e in events if e.get("kind") == "phase_start"], [("explore", None), ("task", "begin_task")])
        replies = [json.dumps(e["payload"]) for e in events if e.get("kind") == "boundary" and e["direction"] == "response"]
        switch = next(i for i, reply in enumerate(replies) if '"phase"' in reply)
        self.assertTrue(all(statement not in reply for reply in replies[:switch]) and statement in replies[switch])
        self.assertEqual(json.loads((output / "termination.json").read_text())["phases"]["reached"], "task")


# Runs as the agent on the cable tangle with a hidden loop (environments/cable_tangle_pair) and two weld grasps: it grips both
# free ends by pixel, lifts them, twists one end's grip, reads both wrenches, and submits a parameters.json answer.
CABLE_AGENT = r'''
import json, sys
from pathlib import Path
sys.path[:0] = ["/opt/agent"]
import sandbox_agent
from sim2sim.client import Client
END_A, END_B, ANSWER = __INPUTS__
client = Client()
task = client.task
assert task["public_tool_config"]["point_grasps"] == 2 and task["public_tool_config"]["grasp"] == "weld"
assert task["submission"]["kind"] == "parameters" and "twist_stiffness_n_m2" in task["task"]
tools = {tool["name"]: tool for tool in sandbox_agent.tool_schemas(task)}
assert "grasp_index" in tools["move"]["parameters"]["required"] and "rotation" in tools["move"]["parameters"]["properties"]
assert client.grasp(END_A, grasp_index=0)["grasped"] == [True, False]
assert client.grasp(END_B, grasp_index=1)["grasped"] == [True, True]
client.move([0, 0, .06], ticks=200, grasp_index=0)
client.move([0, 0, .06], ticks=200, grasp_index=1)
twisted = client.move([0, 0, 0], ticks=200, grasp_index=0, rotation=[.4, 0, 0])
project = Path("/workspace/project")
project.mkdir()
(project / "parameters.json").write_text(json.dumps(ANSWER))
assert client.submit(project)["status"] == "ok"
client.progress(json.dumps({"wrench": twisted["wrench"]}), origin="agent")
client.finish()
'''


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class CableOCITests(unittest.TestCase):
    def test_two_weld_grasps_twist_the_cable_and_the_answer_is_scored(self):
        """Two weld grasps through the strict controller grip and twist the cable tangle; the cable answer metric scores the
        submitted parameters.json in the evaluator image (exact answer: every piece and property right)."""
        import mujoco
        import numpy as np
        import tomllib
        from sim2sim import cable
        from sim2sim.audit import read_audit
        from sim2sim.runtime import run
        from sim2sim.simulation import Simulation
        root = Path(__file__).resolve().parents[1]
        level = root / "environments/cable_tangle_pair"
        table = tomllib.loads((level / "manifest.toml").read_text())["cable"]
        simulation = {"camera": "fixed", "width": 320, "height": 240, "rgb": True, "depth": True, "calibration": True, "wrench": True,
                      "movable_camera": True, "point_grasps": 2, "grasp": "weld"}
        source = Simulation(level / "scene.xml", simulation)
        renderer = mujoco.Renderer(source._model, 240, 320)
        renderer.enable_segmentation_rendering()
        renderer.update_scene(source._data, camera=source._camera_id)
        ids = renderer.render()[:, :, 0]
        renderer.close()
        ends = []
        for name in ("cable_s0", "cable_s%d" % (sum(source._model.body(b).name.startswith("cable_s") for b in range(source._model.nbody)) - 1)):
            pixels = np.argwhere(ids == source._model.body_geomadr[mujoco.mj_name2id(source._model, mujoco.mjtObj.mjOBJ_BODY, name)])
            v, u = pixels[np.argmin(np.linalg.norm(pixels - pixels.mean(0), axis=1))]
            ends.append([int(u), int(v)])
        answer = {"pieces": [{k: t[k] for k in ("closed_loop", *cable.PROPERTIES)} for t in cable.truth(source._model, table)]}
        source.close()
        output = root / "experiments/validation/cable-oci" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        config = {"source": {"scene": str(level / "scene.xml")}, "task": "Report the cable pieces in parameters.json, with twist_stiffness_n_m2.",
                  "sandbox": {"process_limit_backend": BACKEND, "image": IMAGE, "evaluator_image": EVALUATOR_IMAGE,
                              "command": ["python", "-c", CABLE_AGENT.replace("__INPUTS__", repr((ends[0], ends[1], answer)))], "memory": "3g",
                              "cpus": 2, "pids": 128, "workspace": "1g", "worker": {"memory": "2g", "cpus": 1}},
                  "output_dir": str(output), "record_video": False, "budget": {"active_seconds": 900, "physics_ticks": 2000, "submissions": 1},
                  "simulation": simulation,
                  "evaluation": {"source_dir": str(level), "metrics": ["cable"], "entrypoint": "parameters.json", "camera": "fixed",
                                 "width": 320, "height": 240, "timeout_seconds": 600}}
        try:
            run(config)
        except Exception:
            for log in output.rglob("*.log"):
                print(str(log.relative_to(output)) + ":\n" + log.read_text(errors="replace"))
            raise
        self.assertEqual(json.loads((output / "termination.json").read_text())["status"], "finished")
        report = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines() if '"origin": "agent"' in line]
        self.assertTrue(report, "agent script did not reach its report; see agent.stderr.log")
        wrench = json.loads(report[-1]["text"])["wrench"]
        self.assertTrue(all(w["active"] for w in wrench) and any(abs(t) > 0 for t in wrench[0]["torque"]), wrench)
        reports = [event["report"] for _, event in read_audit(output) if event.get("kind") == "evaluation" and event.get("report")]
        self.assertTrue(reports and reports[-1]["status"] == "ok", reports[-1:])
        scores = reports[-1]["scores"]["cable"]
        self.assertTrue(scores["status"] == "ok" and scores["pieces_correct"], scores)
        self.assertTrue(all(scores[k + "_mean_log_error"] < 1e-9 for k in cable.PROPERTIES), scores)
        print("cable: " + json.dumps(wrench))


# The scripted model of the minimal-prompt run: one bash call that looks for the robot fixture and runs a code skill over the
# controller channel, then begin_task, then finish (refused once by the finish guard), then finish.
MINIMAL_SKILL = ("from sim2sim.client import Channel\n"
                 "reply = Channel().request('arm_target', joint_targets=[0, 0, 0, -1.57079, 0, 1.57079, -0.7853], gripper_width_m=0.08, ticks=50)\n"
                 "print('joints', len(reply['observation']['proprioception']['joint_positions_rad']))\n")
MINIMAL_CALLS = [("bash", {"command": "cat > skill.py <<'EOF'\n" + MINIMAL_SKILL + "EOF\n(test -e /opt/public/robot && echo ROBOT_PRESENT) || echo "
                                      "ROBOT_ABSENT; find /opt /workspace /tmp -name 'panda*.xml' 2>/dev/null; python3 skill.py"}),
                 ("begin_task", {}), ("finish", {})]


@unittest.skipUnless(os.environ.get("SIM2SIM_OCI_TEST") == "1", "requires explicit rootless OCI integration opt-in")
class MinimalPromptOCITests(unittest.TestCase):
    def scripted_run(self, config, run_id, out_dir):
        """Prepare config and run it end to end with the real harness in the agent image and a scripted local model service
        (MINIMAL_CALLS; only the inference route and container sizes differ from the prepared config). Returns the harness's
        first inference request, the provider requests, the audit events and the private config; saves the rendered first
        request (images replaced by their size and hash) as out_dir/first-request.json."""
        import base64, http.server, re, tempfile, threading
        from sim2sim.audit import read_audit
        from sim2sim.experiments import prepare_experiment, start_experiment
        root = Path(__file__).resolve().parents[1]
        scratch = root / "experiments/validation/minimal-prompt" / ("oci-" + os.environ.get("SLURM_JOB_ID", "local") + "-" + uuid.uuid4().hex[:8])
        prepared = prepare_experiment(root / config, scratch, run_id)
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                name, args = MINIMAL_CALLS[min(len(seen), len(MINIMAL_CALLS)) - 1]
                data = json.dumps({"model": "fake-minimal", "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": "Scripted step.", "tool_calls": [{"id": "call-%d" % len(seen), "type": "function",
                                                                                       "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        record = Path(tempfile.mkdtemp()) / "service.json"  # owner-only directory and file, heartbeat kept fresh
        stop = threading.Event()

        def heartbeat():
            while True:
                record.write_text(json.dumps({"endpoint": "http://127.0.0.1:%d/v1/chat/completions" % server.server_port, "model": "fake-minimal",
                                              "token": "local-test", "heartbeat_unix": time.time()}))
                os.chmod(record, 0o600)
                if stop.wait(20):
                    return
        threading.Thread(target=heartbeat, daemon=True).start()
        self.addCleanup(stop.set)
        while not record.exists():
            time.sleep(.1)
        run_dir = Path(prepared["run_dir"])
        private = json.loads((run_dir / "config-private.json").read_text())
        private["sandbox"].update(process_limit_backend=BACKEND, image=IMAGE, evaluator_image=EVALUATOR_IMAGE, memory="3g", cpus=2, pids=128,
                                  worker={"memory": "2g", "cpus": 1})
        private["inference"] = {"api": "local_openai", "endpoint": str(record), "model": "fake-minimal", "reasoning_effort": "medium",
                                "max_output_tokens": 16384, "max_request_bytes": 12582912, "max_response_bytes": 1048576, "timeout_seconds": 60}
        (run_dir / "config-private.json").write_text(json.dumps(private, indent=2))
        status = start_experiment(prepared["id"], scratch, refresh_dashboard=False)
        if status["status"] != "completed":
            for log in run_dir.rglob("*.log"):
                print(str(log.relative_to(run_dir)) + ":\n" + log.read_text(errors="replace"))
        self.assertEqual((status["status"], status["result"]["status"], status["result"]["reason"]), ("completed", "finished", "agent_finish"), status)
        termination = json.loads((run_dir / "termination.json").read_text())
        self.assertEqual((termination["phases"]["reached"], termination["submissions"]), ("task", 0))
        events = [event for _, event in read_audit(run_dir)]
        wire = [e["payload"] for e in events if e.get("kind") == "boundary" and e["direction"] == "request" and e["payload"].get("op") == "inference"]
        first, provider = wire[0], seen[0]
        opening = first["messages"][1]["content"]
        self.assertEqual(opening[-1]["type"], "image_url")
        # The provider request the model receives: the host's transport note, then exactly the harness's system prompt, the
        # first user message and the same tools.
        systems = ["".join(part["text"] for part in m["content"]) for m in provider["messages"] if m["role"] == "system"]
        self.assertEqual(systems[1:], [first["messages"][0]["content"]])
        self.assertEqual([tool["function"] for tool in provider["tools"]], first["tools"])
        out_dir.mkdir(parents=True, exist_ok=True)
        image = base64.b64decode(opening[-1]["image_url"]["url"].split(",", 1)[1])
        (out_dir / "first-observation.png").write_bytes(image)
        scrub = lambda value: json.loads(re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", lambda match: "data:image/png;base64,<%d bytes, sha256 %s>" % (
            len(base64.b64decode(match.group(0).split(",", 1)[1])), hashlib.sha256(base64.b64decode(match.group(0).split(",", 1)[1])).hexdigest()),
            json.dumps(value)))
        (out_dir / "first-request.json").write_text(json.dumps({
            "source": "prepared run %s (%s); only the inference route and container sizes were replaced for this scripted test" % (prepared["id"], config),
            "harness_request": {"system": first["messages"][0]["content"], "first_user_message": scrub(opening), "tools": first["tools"]},
            "provider_request": scrub(provider)}, indent=1))
        print("first request saved to " + str(out_dir / "first-request.json"))
        return first, seen, events, private

    def agent(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sandbox_agent", Path(__file__).resolve().parents[1] / "examples/sandbox_agent.py")
        agent = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(agent)
        return agent

    def assert_minimal(self, agent, first, seen, events, system, task):
        """The minimal prompt's first request carries exactly system, and neither it, the first user message nor the tools
        array names MuJoCo, a submission or a reconstruction; the robot fixture is absent; the code channel works."""
        self.assertFalse([event for event in events if event.get("kind") in ("public_fixture", "evaluation")])
        self.assertEqual(first["messages"][0], {"role": "system", "content": system})
        opening = first["messages"][1]["content"]
        self.assertTrue(opening[0]["text"].startswith(task + "\n\n{\"actions\":") and opening[3]["type"] == "image_url", opening[0])
        self.assertEqual([tool["name"] for tool in first["tools"]], list(agent.MINIMAL_TOOLS))
        shown = (system + "".join(part.get("text", "") for part in opening)).lower()
        self.assertEqual([word for word in ("mujoco", "mjcf", "scene.xml", "submit", "reconstruction") if word in shown], [])
        self.assertEqual([word for word in agent.MINIMAL_FORBIDDEN if word in json.dumps(seen[0]["tools"]).lower()], [])
        result = "".join(part.get("text", "") for m in seen[1]["messages"][3:] for part in m["content"] if isinstance(m["content"], list))
        self.assertIn("ROBOT_ABSENT", result)
        self.assertIn("joints 7", result)
        self.assertNotIn("panda.xml", result)
        self.assertGreaterEqual(len(seen), 4)

    def test_minimal_two_phase_skills_run_end_to_end(self):
        """The prepared wave-37 config ([harness] prompt = "minimal") end to end (scripted_run): SYSTEM_MINIMAL exactly, no
        fixture, channel and task switch work. Saves the first request under experiments/validation/minimal-prompt."""
        agent, config = self.agent(), "experiments/configs/wave37-20261129/w37-throw-skills-minimal-1.toml"
        out = Path(__file__).resolve().parents[1] / "experiments/validation/minimal-prompt" / ("w37-" + os.environ.get("SLURM_JOB_ID", "local"))
        first, seen, events, private = self.scripted_run(config, "w37-throw-skills-minimal-1-oci", out)
        self.assert_minimal(agent, first, seen, events, agent.SYSTEM_MINIMAL, private["task"])

    def test_wave39_bricks_first_requests(self):
        """The prepared wave-39 pair 1 end to end (scripted_run). A (minimal prompt with the bricks scene and goal): the minimal
        system prompt with only its first sentence changed, no fixture, channel works. B (phases prompt, reconstruction world):
        the lock-step phases system prompt, the robot fixture offered. Saves both first requests for review as
        experiments/validation/bricks-prompt/first-request-{A,B}.json."""
        agent, root = self.agent(), Path(__file__).resolve().parents[1]
        out = root / "experiments/validation/bricks-prompt"
        first, seen, events, private = self.scripted_run("experiments/configs/wave39-20261130/w39-bricks-skills-1.toml", "w39-bricks-skills-1-oci", out / "A")
        bricks = agent.SYSTEM_MINIMAL.replace("balls on it", private["harness"]["scene"]).replace("throwing the balls to targets", private["harness"]["goal"])
        self.assertNotEqual(bricks, agent.SYSTEM_MINIMAL)
        self.assert_minimal(agent, first, seen, events, bricks, private["task"])
        first, seen, events, _ = self.scripted_run("experiments/configs/wave39-20261130/w39-bricks-model-1.toml", "w39-bricks-model-1-oci", out / "B")
        self.assertEqual(first["messages"][0]["content"], agent.SYSTEM_PHASES % agent.PHASES_WORLDS["lockstep"])
        self.assertIn("load_reconstruction", [tool["name"] for tool in first["tools"]])
        self.assertTrue([event for event in events if event.get("kind") == "public_fixture"])
        for arm in ("A", "B"):
            (out / f"first-request-{arm}.json").write_text((out / arm / "first-request.json").read_text())

    def test_wave40_dough_first_requests(self):
        """The prepared wave-40 pair 1 end to end (scripted_run), as wave 39: A the minimal system prompt with only the dough
        sentence changed, no fixture, channel works; B the lock-step phases prompt with the fixture. Saves both first requests
        for review as experiments/validation/dough-prompt/first-request-{A,B}.json."""
        agent, root = self.agent(), Path(__file__).resolve().parents[1]
        out = root / "experiments/validation/dough-prompt"
        first, seen, events, private = self.scripted_run("experiments/configs/wave40-20261130/w40-dough-skills-1.toml", "w40-dough-skills-1-oci", out / "A")
        dough = agent.SYSTEM_MINIMAL.replace("balls on it", private["harness"]["scene"]).replace("throwing the balls to targets", private["harness"]["goal"])
        self.assertNotEqual(dough, agent.SYSTEM_MINIMAL)
        self.assert_minimal(agent, first, seen, events, dough, private["task"])
        first, seen, events, _ = self.scripted_run("experiments/configs/wave40-20261130/w40-dough-model-1.toml", "w40-dough-model-1-oci", out / "B")
        self.assertEqual(first["messages"][0]["content"], agent.SYSTEM_PHASES % agent.PHASES_WORLDS["lockstep"])
        self.assertIn("load_reconstruction", [tool["name"] for tool in first["tools"]])
        self.assertTrue([event for event in events if event.get("kind") == "public_fixture"])
        for arm in ("A", "B"):
            (out / f"first-request-{arm}.json").write_text((out / arm / "first-request.json").read_text())
