"""Researcher-only re-rendering of recorded world states; native MJCF parsing stays in this limited process (dev_worker role
"render", started with devrunner.native_process on a Slurm test or sapphire node). Not part of the agent protocol.

Reads one JSON setup line: inspector_worker.load's {kind (source or candidate), archive_b64, entrypoint, simulation}, plus:
- placement: a recorded task-phase placement [{body, pos}], applied with Simulation.place_static as the runtime did;
- view {lookat, distance, azimuth, elevation, fovy}: a MuJoCo free camera;
- width and height.
Then it reads one JSON line per frame {arrays: {qpos, mocap_pos, mocap_quat}}, holding recorded snapshot_simulation arrays, and
answers each with one line {rgb_b64} (raw RGB, height x width x 3). Kinematics only (mj_forward): nothing is stepped, so the image
shows exactly the recorded configuration."""
from __future__ import annotations
import base64
import json
import sys

import mujoco
import numpy as np

from .inspector_worker import load

MAX_SETUP = 96 * 1024 * 1024
MAX_FRAME = 4 * 1024 * 1024
KEYS = ("qpos", "mocap_pos", "mocap_quat")


def main(*, workspace):
    setup = json.loads(sys.stdin.buffer.readline(MAX_SETUP))
    sim = load(workspace, setup)
    for item in setup.get("placement", []):
        sim.place_static(item["body"], item["pos"])
    m, d, (w, h), view = sim._model, sim._data, (int(setup["width"]), int(setup["height"])), setup["view"]
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    m.vis.global_.fovy = float(view["fovy"])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = view["lookat"], view["distance"], view["azimuth"], view["elevation"]
    renderer = mujoco.Renderer(m, h, w)
    for line in iter(lambda: sys.stdin.buffer.readline(MAX_FRAME), b""):
        arrays = json.loads(line)["arrays"]
        for key in KEYS:
            value = arrays.get(key)
            # inspector_worker.load adds point-grasp handles (mocap bodies) that a run without them never recorded
            if key == "qpos" or (value is not None and value["shape"][0]):
                target = getattr(d, key)
                assert list(target.shape) == value["shape"], (key, target.shape, value["shape"])
                target[...] = np.frombuffer(base64.b64decode(value["data_b64"]), dtype=value["dtype"]).reshape(value["shape"])
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        sys.stdout.buffer.write(json.dumps({"rgb_b64": base64.b64encode(renderer.render().tobytes()).decode()}).encode() + b"\n")
        sys.stdout.buffer.flush()
    renderer.close()
    sim.close()
