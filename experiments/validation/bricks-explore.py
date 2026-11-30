"""Tuning aid for the brick clutch (Slurm only): free bricks on a static studded patch, driven by applied forces (no robot).
For each contact setting: rest height on unpressed studs, press-in force (downward ramp), whether a pressed brick stays
seated, pull-off force (upward ramp), tip force at the top edge, seating under lateral offsets, a three-high stack's drift
over 30 s and ticks/s. PYTHONPATH=src .venv/bin/python experiments/validation/bricks-explore.py [KEY=VALUE ...] (overrides of
bricks-scenes.py constants, comma-separated values form a grid)."""
import importlib.util
import itertools
import json
import sys
import time

import mujoco
import numpy as np

spec = importlib.util.spec_from_file_location("bricks_scenes", "experiments/validation/bricks-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def scene(bricks):
    """A plane, a static 6 x 6 stud patch with its top at z = 0 and the given (name, kind, pos, yaw) bricks."""
    plate = [f'<geom name="patch" class="abs" type="box" pos="0 0 -.0016" size=".024 .024 .0016"/>']
    plate += [f'<geom name="patch_stud{i}_{j}{s}" class="abs" type="{t}" pos="{gen.fmt(p)}" size="{gen.fmt(z)}"/>'
              for i in range(6) for j in range(6) for s, t, p, z in gen.stud(((i - 2.5) * gen.PITCH, (j - 2.5) * gen.PITCH), 0)]
    pad = ('<body name="pad" pos="0 0 .05" gravcomp="1"><joint name="pad_z" type="slide" axis="0 0 1" damping="50"/>'
           '<geom name="pad" type="box" size=".0085 .0095 .005" friction=".8 .01 .001" mass=".1"/></body>')
    return f'''<mujoco><option {gen.OPTION}/>
<default>{gen.abs_default()}</default><worldbody><geom type="plane" size="1 1 .1" pos="0 0 -.0032"/>
{chr(10).join(plate)}
{chr(10).join(gen.brick_xml(n, k, ".8 .2 .2 1", p, y) for n, k, p, y in bricks)}
{pad}
</worldbody><actuator><position name="pad" joint="pad_z" kp="5000"/></actuator></mujoco>'''


def make(bricks):
    model = mujoco.MjModel.from_xml_string(scene(bricks))
    return model, mujoco.MjData(model)


def ramp(model, data, body, force, seconds, stop, point=None):
    """Apply force (world vector, N) ramped from 0 at the body origin (or a world point) and return the applied magnitude
    when stop(data) first holds, or None."""
    n = int(seconds / model.opt.timestep)
    for k in range(n):
        f = np.asarray(force) * k / n
        data.xfrc_applied[body, :3] = f
        data.xfrc_applied[body, 3:] = np.cross(np.asarray(point) - data.xipos[body], f) if point is not None else 0
        mujoco.mj_step(model, data)
        if stop(data):
            data.xfrc_applied[body] = 0
            return float(np.linalg.norm(f))
    data.xfrc_applied[body] = 0
    return None


def run(steps, model, data):
    for _ in range(steps):
        mujoco.mj_step(model, data)


def tilt(data, body):
    return float(np.degrees(np.arccos(np.clip(data.xmat[body][8], -1, 1))))


def centre(kind):
    """Brick origin over the patch's stud grid (studs at half-pitch offsets from the origin)."""
    nx, ny, _ = gen.KINDS[kind]
    return (nx % 2) * gen.PITCH / 2, (ny % 2) * gen.PITCH / 2


def pad_test(kind, dx=0., dy=0., depth=.002):
    """Brick dropped onto the studs offset by (dx, dy), then a stiff fingertip-like pad (no lateral give, friction 0.8)
    pressed down to `depth` below the seated stud tops on a 5000 N/m servo over 1 s and lifted: final height, offset, tilt
    and the peak pad force."""
    cx, cy = centre(kind)
    model, data = make([("b", kind, (cx + dx, cy + dy, gen.STUD_H + .0005), 0.)])
    b, h = model.body("b").id, gen.KINDS[kind][2]
    run(250, model, data)
    top = h + gen.STUD_H + .005  # pad centre when its bottom touches seated stud tops
    peak = 0.
    for k in range(500):
        data.ctrl[0] = (top - depth - .05) * k / 500  # the pad joint's zero is its centre at z = 0.05
        mujoco.mj_step(model, data)
        peak = max(peak, float(-data.actuator_force[0]))
    for k in range(250):
        mujoco.mj_step(model, data)
        peak = max(peak, float(-data.actuator_force[0]))
    data.ctrl[0] = 0
    run(500, model, data)
    return {"z_mm": round(float(data.xpos[b][2]) * 1e3, 3), "xy_mm": ((data.xpos[b][:2] - (cx, cy)) * 1e3).round(3).tolist(),
            "tilt_deg": round(tilt(data, b), 2), "peak_n": round(peak, 2)}


def press_test(kind, dx=0., dy=0., press=20.):
    """Brick dropped onto the studs offset by (dx, dy): rest height, press-in force, final offset and whether it seats."""
    cx, cy = centre(kind)
    model, data = make([("b", kind, (cx + dx, cy + dy, gen.STUD_H + .0005), 0.)])
    b = model.body("b").id
    run(250, model, data)
    rest = float(data.xpos[b][2])
    force = ramp(model, data, b, (0, 0, -press), 1., lambda d: d.xpos[b][2] < 3e-4)
    run(500, model, data)
    return {"rest_z_mm": round(rest * 1e3, 3), "press_n": force, "z_mm": round(float(data.xpos[b][2]) * 1e3, 3),
            "xy_mm": (data.xpos[b][:2] * 1e3).round(3).tolist(), "tilt_deg": round(tilt(data, b), 2)}


def seated(kind, bricks=None):
    model, data = make(bricks or [("b", kind, (*centre(kind), 0), 0.)])
    run(250, model, data)
    return model, data


def clutch_test(kind):
    model, data = seated(kind)
    b = model.body("b").id
    z0 = float(data.xpos[b][2])
    pull = ramp(model, data, b, (0, 0, 10), 2., lambda d: d.xpos[b][2] > z0 + 5e-4)
    model, data = seated(kind)
    nx, ny, h = gen.KINDS[kind]
    tip = ramp(model, data, b, (2, 0, 0), 2., lambda d: tilt(d, b) > 2, point=(nx * gen.PITCH / 2, 0, h))
    model, data = seated(kind)
    shear = ramp(model, data, b, (5, 0, 0), 2., lambda d: abs(d.xpos[b][0]) > 5e-4)
    return {"seated_z_mm": round(z0 * 1e3, 4), "pull_off_n": pull, "tip_n": tip, "shear_n": shear}


def stack_test(kinds=("brick_2x2", "brick_2x2", "brick_2x2"), seconds=30.):
    z, bricks = 0., []
    for k, kind in enumerate(kinds):
        bricks.append((f"b{k}", kind, (0, 0, z), 0.))
        z += gen.KINDS[kind][2]
    model, data = make(bricks)
    ids = [model.body(n).id for n, *_ in bricks]
    run(500, model, data)
    start = data.xpos[ids].copy()
    began = time.time()
    run(int(seconds / model.opt.timestep), model, data)
    rate = seconds / model.opt.timestep / (time.time() - began)
    drift, ncon, top = (np.abs(data.xpos[ids] - start).max(axis=0) * 1e3).round(4).tolist(), int(data.ncon), ids[-1]
    # Pull the top brick: which interface lets go first.
    z_top = [float(data.xpos[i][2]) for i in ids]
    pull = ramp(model, data, top, (0, 0, 10), 2., lambda d: d.xpos[top][2] > z_top[-1] + 5e-4)
    lifted = [bool(data.xpos[i][2] > z0 + 3e-4) for i, z0 in zip(ids, z_top)]
    return {"drift_mm": drift, "ticks_per_s": round(rate), "ncon": ncon, "top_pull_n": pull, "lifted": lifted}


def cantilever_test(seconds=60.):
    """A 2x4 seated across a 2x2 one stud off centre (four studs held, a long overhang), a 1x2 seated on its overhanging end:
    drift of every brick over the first 10 s and the remaining time at rest (creep under the overhang's torque)."""
    p = gen.PITCH
    model, data = make([("b0", "brick_2x2", (0, 0, 0), 0.), ("b1", "brick_2x4", (p / 2 + p / 2, 0, gen.BRICK_H), 0.),
                        ("b2", "brick_1x2", (2.5 * p, 0, 2 * gen.BRICK_H), np.pi / 2)])
    ids = [model.body(n).id for n in ("b0", "b1", "b2")]
    run(500, model, data)
    start = data.xpos[ids].copy()
    run(5000, model, data)
    early = data.xpos[ids].copy()
    began = time.time()
    run(int(seconds / model.opt.timestep) - 5000, model, data)
    rate = (seconds / model.opt.timestep - 5000) / (time.time() - began)
    return {"drift_first_10s_um": (np.linalg.norm(early - start, axis=1) * 1e6).round(2).tolist(),
            "drift_rest_um": (np.linalg.norm(data.xpos[ids] - early, axis=1) * 1e6).round(2).tolist(), "ticks_per_s": round(rate)}


if __name__ == "__main__":
    grid = {k: v.split(",") for k, v in (a.split("=", 1) for a in sys.argv[1:])}
    for values in itertools.product(*grid.values()):
        for key, value in zip(grid, values):
            setattr(gen, key, type(getattr(gen, key))(value) if not isinstance(getattr(gen, key), str) else value)
        label = dict(zip(grid, values))
        result = {"params": label}
        for kind in gen.KINDS:
            result[kind] = {**clutch_test(kind), "press": press_test(kind), "pad": pad_test(kind)}
        result["offsets"] = {f"{dx * 1e3:g},{dy * 1e3:g}": press_test("brick_2x2", dx, dy)
                             for dx, dy in ((.0003, 0), (.0006, 0), (.001, 0), (.0015, 0), (.004, 0), (.004, .004))}
        result["pad_offsets"] = {f"{dx * 1e3:g},{dy * 1e3:g}": pad_test("brick_2x2", dx, dy)
                                 for dx, dy in ((.0003, 0), (.0006, 0), (.001, 0), (.0015, 0), (.001, .001), (.004, 0), (.004, .004))}
        result["stack"] = stack_test()
        result["stack_mixed"] = stack_test(("brick_2x4", "brick_2x2", "plate_2x2"), 5.)
        result["cantilever"] = cantilever_test()
        print(json.dumps(result), flush=True)
