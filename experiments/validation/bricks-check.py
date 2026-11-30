"""Check the toy-brick level on a Slurm test node (never the login node), from the repository root:
PYTHONPATH=src .venv/bin/python experiments/validation/bricks-check.py OUTDIR PART, PART one of
- physics: files equal bricks-scenes.py output; masses; the loose bricks rest; ticks/s and contacts of the full scene; per kind,
  a scripted Franka (public arm_target actions, IK from the public planner) picks the brick and carries it 10 cm while turning
  the hand (in-hand slip reported); again, picks it, sets it on the baseplate
  studs (resting unpressed, not seated) and presses it with the closed fingertips (seated); then, from that state, the pull-off,
  tip and shear forces at which it lets go, and whether re-gripping and lifting it pulls it off; a brick pressed half a stud
  off does not seat; previews.
- assemble: the scripted Franka builds each practice and task configuration from the initial layout in its listed order;
  sim2sim.bricks counts 0 correct before, a partial count midway (reported after every step), and all at the end; the finished structure then
  rests 60 s (drift per interval, still all correct, ticks/s, contacts).
- margins: the position error each step tolerates: a brick released with an xy offset, a yaw offset, or pressed to a lesser
  depth, still ends correct (2x2, 2x4, 1x2 and plate on the baseplate, and a 2x4 bridging two 2x2).
- probes: the private arm probes replay open loop as pinned in bricks-scenes.py and end as designed; the evaluator scores a
  copy of the source as exact and a scene with nearly frictionless bricks (no clutch) as wrong.
Results: OUTDIR/<PART>.json and previews."""
import importlib.util
import json
import sys
import time
import tomllib
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, "tools/planning")
from plan import Panda  # noqa: E402
from sim2sim import bricks as outcome  # noqa: E402
from sim2sim.simulation import Simulation  # noqa: E402

OUT, PART = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location("bricks_scenes", "experiments/validation/bricks-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
SCENE = Path("environments/panda_small/bricks/scene.xml")
TABLE = tomllib.loads((SCENE.parent / "manifest.toml").read_text())["bricks"]
CONFIG = {"robot": "panda", "width": 320, "height": 240, "depth": True, "camera": "fixed", "movable_camera": True}
HOME = [0, 0, 0, -1.57079, 0, 1.57079, -.7853]
TIP = .0089      # m, finger tips (collision mesh) below the panda_ee site; the pad boxes end at 8 mm
GRIP_Z = .0006   # m, finger tips above a held brick's bottom (0.3 mm let the tips catch the table)
HOVER = .0004    # m, released brick bottom above the stud tops
SAFE_Z = gen.TOP + .12  # m, panda_ee height for moves between places
PRESS = .0003    # m, closed fingertips pressed below the seated brick's stud tops (deeper presses push hard enough to sink
                 # bricks unevenly into the soft contacts and leave them tilted)
ASIDE = .0005    # m, a brick is released this far from adjacent bricks (0.2 mm away when seated); the press centres it
CONFIGS = {**{f"practice-{k}": gen.generate(s) for k, s in enumerate(gen.PRACTICE_SEEDS, 1)},
           **{f"task-{k}": gen.generate(s) for k, s in enumerate(gen.task_seeds(), 1)}}


def quat(psi):
    return [0, np.cos(psi / 2), np.sin(psi / 2), 0]


def yaw(rotation):
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def wrap(angle, period):
    return (angle + period / 2) % period - period / 2


class Arm:
    """A scripted Franka on a Simulation: every motion is a public arm_target action; poses are read from the private state
    (the feasibility proof uses perfect perception)."""

    def __init__(self, sim):
        self.sim, self.planner, self.q, self.width, self.log, self.retries = sim, Panda(str(SCENE)), np.array(HOME, float), .08, [], 0
        self.psi = yaw(self.planner.pose(self.q)[1])  # quat(psi) turns the site x axis to (cos psi, sin psi, 0)
        self.site = mujoco.mj_name2id(sim._model, mujoco.mjtObj.mjOBJ_SITE, "panda_ee")

    def body(self, name):
        index = mujoco.mj_name2id(self.sim._model, mujoco.mjtObj.mjOBJ_BODY, name)
        assert index >= 0, name
        return index

    def pose(self, name):
        b = self.body(name)
        return self.sim._data.xpos[b].copy(), self.sim._data.xmat[b].reshape(3, 3).copy()

    def ee(self):
        return self.sim._data.site_xpos[self.site].copy(), self.sim._data.site_xmat[self.site].reshape(3, 3).copy()

    def act(self, q, width, ticks):
        self.q, self.width = np.asarray(q, float), width
        self.log.append(([round(float(v), 6) for v in q], round(float(width), 6), int(ticks)))
        self.sim.action({"op": "arm_target", "joint_targets": [float(v) for v in q], "gripper_width_m": float(width), "ticks": int(ticks)}, render=False)

    def goto(self, point, psi, width, ticks):
        """Fingertips-down IK for the panda_ee site at point with jaw yaw psi or psi + pi (the same jaw axis; the planner's
        small-angle orientation error cannot tell a half turn), keeping the solution that really has that orientation and
        moves the joints least; then one arm_target."""
        found = []
        for p in (psi, psi - np.pi, psi + np.pi):
            result = self.planner.ik(point, quat(p), start=self.q, restarts=8, collision_free=False)
            q = np.array(result["joint_targets"])
            rotation = self.planner.pose(q)[1]
            if result["converged"] and np.trace(_matrix(quat(p)).T @ rotation) > 1 + 2 * np.cos(.02):
                found.append((float(np.abs(q - self.q).max()), p, q))
        assert found, f"no IK for {point} psi {psi}"
        _, self.psi, q = min(found, key=lambda f: f[0])
        return self.act(q, width, ticks)

    def transit(self, point, psi, width):
        """Up to SAFE_Z, across to above point and turned to psi there (a joint-space move between low poses can sweep the
        fingers through loose bricks)."""
        e = self.ee()[0]
        self.goto([e[0], e[1], SAFE_Z], self.psi, width, 400)
        self.goto([point[0], point[1], SAFE_Z], psi, width, 800)

    def servo(self, command, psi, width, ticks, goal, measure, rounds=3):
        """Command the site so that measure() reaches goal: goto, then correct the command by the remaining error (gravity sag
        of the position servo, the held brick's offset); returns the final command and error."""
        command = np.array(command, float)
        for k in range(rounds):
            self.goto(command, psi, width, ticks if k == 0 else 150)
            self.observe(250)  # let the servo settle before measuring (an unsettled reading overshoots the correction)
            command += goal - measure()
        return command, measure() - goal

    def observe(self, ticks):
        """Wait, holding the current targets: an arm_target to the same targets (the same physics as observe, and it is
        logged, so a recorded sequence replays open loop)."""
        self.act(self.q, self.width, ticks)

    def pick(self, name, closing):
        """Grip a resting brick across its local closing axis ("x" or "y") and lift it, checking that it came up (one retry
        from where it lies, as a closed-loop robot would); returns the jaw yaw used and the span."""
        kind = gen.kind_of(name)
        nx, ny, _ = gen.KINDS[kind]
        span = (ny if closing == "y" else nx) * gen.PITCH - 2 * gen.PLAY
        for attempt in range(2):
            p, r = self.pose(name)
            psi = yaw(r) + (np.pi / 2 if closing == "y" else 0) + np.pi / 2
            grip = np.array([p[0], p[1], p[2] + GRIP_Z + TIP])
            self.transit(grip, psi, span + .008)
            self.goto(grip + [0, 0, .06], psi, span + .008, 600)
            command, _ = self.servo(grip, psi, span + .008, 600, grip, lambda: self.ee()[0])
            self.goto(command, psi, 0., 300)
            self.goto(command + [0, 0, .05], psi, 0., 500)
            if self.pose(name)[0][2] > p[2] + .04:
                self.retries += attempt
                return psi, span
            self.goto(command + [0, 0, .05], psi, span + .008, 300)
            self.observe(500)
        raise AssertionError((name, "not lifted"))

    def place(self, name, target, rotation_deg, axis, span, depth=PRESS, press_at=None, aside=(0., 0.)):
        """Set the held brick on the studs at target (its seated bottom centre) with rotation 0/90, the jaws closing along
        world axis "x"/"y", release it resting on the stud tops, then (depth not None) press it with the closed fingertips
        that far below its seated stud tops, over press_at (world xy; default its centre). The brick is lowered and released
        `aside` (world xy, m) off its target, away from adjacent bricks 0.2 mm off, and the press centres it on the studs;
        returns the release errors (m, rad) and the jaw yaw."""
        kind = gen.kind_of(name)
        h, sym = gen.KINDS[kind][2], np.pi / 2 if gen.KINDS[kind][0] == gen.KINDS[kind][1] else np.pi
        psi = (0. if axis == "x" else np.pi / 2) + np.pi / 2
        target, goal_yaw = np.asarray(target, float), np.radians(rotation_deg)
        p, _ = self.pose(name)
        e, R = self.ee()
        # hover with the held brick's bottom 1 mm above the stud tops of same-level neighbours (0.2 mm away when adjacent), so the
        # xy servo there touches nothing; then straight down
        offset, hover = R.T @ (p - e), target + [*aside, h + 2 * gen.STUD_H + .001]  # offset: the held brick's origin in the hand frame
        self.transit(hover - _matrix(quat(psi)) @ offset, psi, 0.)
        for k in range(3):  # turn the hand until the held brick's yaw matches
            self.goto(hover - _matrix(quat(psi)) @ offset + [0, 0, .03], psi, 0., 300 if k else 1200)
            self.observe(250)
            psi += wrap(goal_yaw - yaw(self.pose(name)[1]), sym)
        command, _ = self.servo(hover - _matrix(quat(psi)) @ offset, psi, 0., 600, hover, lambda: self.pose(name)[0])
        low = target + [*aside, gen.STUD_H + HOVER]
        command, error = self.servo(command + low - hover, psi, 0., 400, low, lambda: self.pose(name)[0])
        yaw_error = wrap(yaw(self.pose(name)[1]) - goal_yaw, sym)
        self.goto(command, psi, span + .008, 300)  # release
        self.goto(command + [0, 0, .03], psi, span + .008, 300)
        if depth is not None:
            # the closed fingers (14.4 mm either side along the closing axis, 9 mm across) press along the long side
            self.press(target if press_at is None else [*press_at, target[2]], h, np.radians(rotation_deg) + np.pi / 2, depth)
        return error, yaw_error, psi

    def regrip(self, target, span, kind):
        """Grip the brick seated at target (rotation 0) across its y side again and lift the hand 5 cm."""
        top = np.asarray(target, float) + [0, 0, GRIP_Z + TIP]
        self.goto(top + [0, 0, .03], np.pi, span + .008, 400)
        self.goto(top, np.pi, span + .008, 300)
        self.goto(top, np.pi, 0., 300)
        self.goto(top + [0, 0, .05], np.pi, 0., 500)

    def press(self, target, h, psi, depth=PRESS):
        top = np.array([target[0], target[1], target[2] + h + gen.STUD_H + TIP])
        self.goto(top + [0, 0, .008], psi, 0., 400)
        self.goto(top - [0, 0, depth], psi, 0., 300)
        self.observe(200)
        self.goto(top + [0, 0, .04], psi, 0., 400)


def _matrix(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def cells(brick):
    return gen.cells(brick)


def target_of(config, k):
    t = outcome.targets(config, TABLE)[k]
    return t["pos"]


def closing_local(axis, rotation):
    """The brick's local closing axis that is world axis `axis` after placing it at rotation 0/90."""
    return axis if rotation == 0 else {"x": "y", "y": "x"}[axis]


def state(sim):
    return sim._data.qpos.copy(), sim._data.qvel.copy()


def score(sim, config):
    model = sim._model
    return outcome.score(model, mujoco.MjData(model), *state(sim), config, TABLE, outcome.addresses(model, TABLE))


def save(sim, name, camera=None):
    import base64
    if camera:
        sim.action({"op": "camera", "pos": camera[0], "lookat": camera[1]}, render=False)
    (OUT / name).write_bytes(base64.b64decode(sim.observe()["rgb"]))


def assemble(sim, arm, config, inventory=None):
    """Build config in its order from the loose bricks; returns per step the brick used, hover errors and correct count."""
    loose = {kind: [n for n, *_ in gen.LOOSE if gen.kind_of(n) == kind] for kind in gen.KINDS} if inventory is None else inventory
    bottoms, steps = gen.heights(config), []
    rest = {n: arm.pose(n)[0] for names in loose.values() for n in names}
    for k, brick in enumerate(config):
        name, axis = loose[brick["type"]].pop(0), gen.grip_axis(config, k, bottoms)
        rest.pop(name)
        _, span = arm.pick(name, closing_local(axis, brick["rotation"]))
        cx, cy = gen.support_centre(config, k)
        press_at = np.array(TABLE["origin"][:2]) + gen.PITCH * (np.array([cx, cy]) - .5)
        here = np.array(cells(brick)[:2]) + np.subtract(cells(brick)[2:], cells(brick)[:2]) / 2
        away = sum((here - (np.array(cells(b)[:2]) + np.subtract(cells(b)[2:], cells(b)[:2]) / 2) for j, b in enumerate(config[:k])
                    if bottoms[j] == bottoms[k] and gen.overlap(cells(b), cells(brick), grow=.5) and not gen.overlap(cells(b), cells(brick))), np.zeros(2))
        aside = ASIDE * away / np.linalg.norm(away) if np.linalg.norm(away) else np.zeros(2)
        error, yaw_error, _ = arm.place(name, target_of(config, k), brick["rotation"], axis, span, press_at=press_at, aside=aside)
        arm.observe(250)  # half a second for the pressed brick to come to rest
        now = score(sim, config[:k + 1])
        steps.append({"brick": name, "axis": axis, "hover_error_mm": (error * 1e3).round(3).tolist(), "yaw_error_deg": round(float(np.degrees(yaw_error)), 2),
                      "correct": now["correct"], "misses": [m for m in now["nearest_misses"] if m],
                      "loose_moved_mm": {n: round(float(np.linalg.norm(arm.pose(n)[0] - p)) * 1e3, 3) for n, p in rest.items()
                                         if np.linalg.norm(arm.pose(n)[0] - p) > 1e-4}})
        print("step", json.dumps(steps[-1]), flush=True)
    return steps


def ramp(sim, body, force, seconds, stop, point=None):
    """Applied world force on a body ramped from zero (at its origin, or a world point); the magnitude when stop() first
    holds, or None."""
    m, d = sim._model, sim._data
    n = int(seconds / m.opt.timestep)
    for k in range(n):
        f = np.asarray(force, float) * k / n
        d.xfrc_applied[body, :3] = f
        d.xfrc_applied[body, 3:] = np.cross(np.asarray(point) - d.xipos[body], f) if point is not None else 0
        mujoco.mj_step(m, d)
        if stop():
            d.xfrc_applied[body] = 0
            return round(float(np.linalg.norm(f)), 3)
    d.xfrc_applied[body] = 0
    return None


def tilt(rotation):
    return float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))


def physics():
    assert all(path.read_text() == text for path, text in gen.outputs().items()), "environment files differ from bricks-scenes.py output"
    result, sim = {}, Simulation(SCENE, CONFIG)
    arm = Arm(sim)
    result["mass_g"] = {name: round(float(sim._model.body_mass[arm.body(name)]) * 1e3, 4) for name, *_ in gen.LOOSE}
    start = {name: arm.pose(name)[0] for name, *_ in gen.LOOSE}
    began = time.time()
    arm.observe(2500)
    result["rest"] = {"ticks_per_s": round(2500 / (time.time() - began)), "contacts": int(sim._data.ncon),
                      "drift_mm": round(max(float(np.linalg.norm(arm.pose(n)[0] - p)) for n, p in start.items()) * 1e3, 4)}
    assert result["rest"]["drift_mm"] < .05, result["rest"]
    save(sim, "initial-fixed.png")
    save(sim, "initial-close.png", ((.01, -.05, .60), (.01, -.2, .40)))
    print("rest", json.dumps(result["rest"]), flush=True)
    sim.close()
    result["kinds"] = {}
    for name in ("brick_2x2_a", "brick_2x4_a", "brick_1x2_a"):
        kind = gen.kind_of(name)
        config = [{"type": kind, "colour": gen.COLOURS[kind][0], "x": 4, "y": 4, "layer": 0, "rotation": 0}]
        # Carry: picked, then 10 cm sideways and up over 3 s while the hand turns 90 deg; reported (in-hand slip, still held).
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        arm.pick(name, "y")
        in_hand = lambda: arm.ee()[1].T @ (arm.pose(name)[0] - arm.ee()[0])  # noqa: E731
        grip = in_hand()
        arm.goto(arm.ee()[0] + [0, .1, .05], arm.psi + np.pi / 2, 0., 1500)
        arm.observe(200)
        carry = {"slip_mm": round(float(np.linalg.norm(in_hand() - grip)) * 1e3, 3), "held": bool(np.linalg.norm(in_hand()) < .03),
                 "tilt_deg": round(tilt(arm.pose(name)[1]), 2)}
        sim.close()
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        _, span = arm.pick(name, "y")
        target, h = target_of(config, 0), gen.KINDS[kind][2]
        # Released on the studs without pressing: resting, not seated.
        error, _, psi = arm.place(name, target, 0, "y", span, depth=None)
        arm.observe(500)
        resting = {"bottom_above_seat_mm": round(float(arm.pose(name)[0][2] - target[2]) * 1e3, 3), "correct": score(sim, config)["correct"],
                   "xy_error_mm": ((arm.pose(name)[0][:2] - target[:2]) * 1e3).round(3).tolist()}
        save(sim, f"resting-{kind}.png", ((target[0] + .12, target[1] + .1, target[2] + .1), tuple(target)))
        arm.press(target, h, np.pi / 2)
        arm.goto(arm.ee()[0] + [0, 0, .06], np.pi / 2, 0., 400)
        arm.observe(500)
        seated = {"bottom_above_seat_mm": round(float(arm.pose(name)[0][2] - target[2]) * 1e3, 3), "xy_error_mm": ((arm.pose(name)[0][:2] - target[:2]) * 1e3).round(3).tolist(),
                  "correct": score(sim, config)["correct"]}
        assert resting["correct"] == 0 and resting["bottom_above_seat_mm"] > 1 and seated["correct"] == 1, (name, resting, seated)
        save(sim, f"seated-{kind}.png", ((target[0] + .12, target[1] + .1, target[2] + .1), tuple(target)))
        snap = mujoco.MjData(sim._model)
        mujoco.mj_copyData(snap, sim._model, sim._data)
        b, z0 = arm.body(name), float(arm.pose(name)[0][2])
        nx, ny, _ = gen.KINDS[kind]
        forces = {}
        for label, force, point, stop in (
                ("pull_off_n", (0, 0, 12), None, lambda: arm.pose(name)[0][2] > z0 + 5e-4),
                ("tip_n", (4, 0, 0), target + [nx * gen.PITCH / 2, 0, h], lambda: tilt(arm.pose(name)[1]) > 2),
                ("shear_n", (0, 8, 0), None, lambda: abs(arm.pose(name)[0][1] - target[1]) > 5e-4)):
            mujoco.mj_copyData(sim._data, sim._model, snap)
            forces[label] = ramp(sim, b, force, 2., stop, point)
        mujoco.mj_copyData(sim._data, sim._model, snap)
        arm.regrip(target, span, kind)
        regrip = {"brick_rise_mm": round(float(arm.pose(name)[0][2] - z0) * 1e3, 3), "still_correct": score(sim, config)["correct"] == 1}
        result["kinds"][kind] = {"carry": carry, "release_error_mm": (error * 1e3).round(3).tolist(), "resting": resting,
                                 "seated": seated, **forces, "regrip_lift": regrip}
        print("kind", kind, json.dumps(result["kinds"][kind]), flush=True)
        sim.close()
    # Half a stud off: pressed but not seated.
    config = [{"type": "brick_2x2", "colour": "blue", "x": 4, "y": 4, "layer": 0, "rotation": 0}]
    for dx, dy in ((gen.PITCH / 2, 0), (gen.PITCH / 2, gen.PITCH / 2)):
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        _, span = arm.pick("brick_2x2_a", "y")
        target = target_of(config, 0) + [dx, dy, 0]
        arm.place("brick_2x2_a", target, 0, "y", span)
        arm.observe(500)
        p = arm.pose("brick_2x2_a")[0]
        row = {"offset_mm": [dx * 1e3, dy * 1e3], "bottom_above_seat_mm": round(float(p[2] - target[2]) * 1e3, 3), "correct": score(sim, config)["correct"]}
        result.setdefault("half_stud", []).append(row)
        print("half stud", json.dumps(row), flush=True)
        assert row["correct"] == 0 and row["bottom_above_seat_mm"] > 1, row
        sim.close()
    return result


def assemble_all():
    result = {}
    for label, config in CONFIGS.items():
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        before = score(sim, config)["correct"]
        began = time.time()
        steps = assemble(sim, arm, config)
        arm.goto(arm.ee()[0] + [0, 0, .1], np.pi / 2, .08, 600)
        build_ticks = sim.total_ticks
        final = score(sim, config)
        assert None not in final["matched"], (label, steps, final)
        positions = lambda: {n: arm.pose(n)[0] for n in final["matched"]}  # noqa: E731
        start, rest_began = positions(), time.time()
        arm.observe(2500)
        settled = positions()
        arm.observe(12500)
        late = positions()
        arm.observe(15000)
        rate, end = 30000 / (time.time() - rest_began), positions()
        after = score(sim, config)
        drift = lambda a, b: {n: ((b[n] - a[n]) * 1e3).round(4).tolist() for n in a}  # noqa: E731
        row = {"config": config, "before": before, "steps": steps, "final": final, "pick_retries": arm.retries, "build_ticks": build_ticks, "build_seconds": round(time.time() - began, 1),
               "rest_60s": {"correct": after["correct"], "drift_0_5s_mm": drift(start, settled), "drift_5_30s_mm": drift(settled, late), "drift_30_60s_mm": drift(late, end),
                            "ticks_per_s": round(rate), "contacts": int(sim._data.ncon),
                            "height_above_seat_mm_tilt_deg": {n: [round(float(arm.pose(n)[0][2] - target_of(config, k)[2]) * 1e3, 4), round(tilt(arm.pose(n)[1]), 3)]
                                                              for k, n in enumerate(final["matched"])}}}
        partial = [s["correct"] for s in steps]
        save(sim, f"{label}-fixed.png")
        t = target_of(config, 0)
        save(sim, f"{label}-close.png", ((t[0] + .13, t[1] + .13, t[2] + .12), (t[0] + .02, t[1] + .02, t[2])))
        print(label, json.dumps({k: v for k, v in row.items() if k != "steps"}), flush=True)
        assert before == 0 and 0 < partial[len(config) // 2 - 1] < len(config) and final["correct"] == len(config) and not final["extra_on_baseplate"], row
        assert after["correct"] == len(config) and max(np.linalg.norm(v) for v in row["rest_60s"]["drift_30_60s_mm"].values()) < .1, row  # a brick left a little high or tilted sinks home slowly
        result[label] = row
        sim.close()
    return result


def margins():
    """Release offsets (xy, yaw) and press depths that still end correct, from one held-brick snapshot per case."""
    cases = {"brick_2x2": ([], "brick_2x2_a"), "brick_2x4": ([], "brick_2x4_a"), "brick_1x2": ([], "brick_1x2_a"),
             "bridge_2x4": ([{"type": "brick_2x2", "x": 2, "y": 4}, {"type": "brick_2x2", "x": 4, "y": 4}], "brick_2x4_b")}
    result = {}
    for label, (below, name) in cases.items():
        kind = gen.kind_of(name)
        config = [{"type": b["type"], "colour": gen.COLOURS[b["type"]][0], "x": b["x"], "y": b["y"], "layer": 0, "rotation": 0} for b in below]
        config.append({"type": kind, "colour": gen.COLOURS[kind][0], "x": 2 if below else 4, "y": 4, "layer": 1 if below else 0, "rotation": 0})
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        if below:
            assemble(sim, arm, config[:-1], {"brick_2x2": ["brick_2x2_c", "brick_2x2_d"]})
        _, span = arm.pick(name, "y")
        snap, q = mujoco.MjData(sim._model), arm.q.copy()
        mujoco.mj_copyData(snap, sim._model, sim._data)
        target, h = target_of(config, len(config) - 1), gen.KINDS[kind][2]

        def trial(offset=(0, 0), turn=0., depth=PRESS):
            mujoco.mj_copyData(sim._data, sim._model, snap)
            arm.q = q.copy()
            arm.place(name, target + [*offset, 0], np.degrees(turn), "y", span, depth)
            arm.observe(300)
            return score(sim, config)["correct"] == len(config)
        row = {"x_mm": max([d for d in (.3, .6, .9, 1.2, 1.5, 2.) if trial((d / 1e3, 0))] or [0]),
               "y_mm": max([d for d in (.3, .6, .9, 1.2, 1.5, 2.) if trial((0, d / 1e3))] or [0]),
               "yaw_deg": max([d for d in (1, 2, 3, 5, 8) if trial(turn=np.radians(d))] or [0]),
               "min_press_mm": min([d for d in (2., 1., .6, .3, 0.) if trial(depth=d / 1e3)] or [None])}
        result[label] = row
        print("margin", label, json.dumps(row), flush=True)
        sim.close()
    return result


def probes():
    """The private arm probes (dynamics metric): each scripted pick-place(-press)-regrip, recorded as its public arm_target
    steps, must replay open loop to the same state, equal the generator's pinned PROBES, and end as designed (pressed: seated
    and still correct after the regrip lift; unpressed: lifted off). The real evaluator then scores a copy of the source as
    exact and a candidate with nearly frictionless bricks (no clutch) as wrong."""
    import io
    import shutil
    import zipfile
    from sim2sim.evaluation import evaluate_submission
    result = {}
    for label, (name, stud, pressed) in gen.PROBE_PLANS.items():
        kind = gen.kind_of(name)
        config = [{"type": kind, "colour": gen.COLOURS[kind][0], "x": stud[0], "y": stud[1], "layer": 0, "rotation": 0}]
        sim = Simulation(SCENE, CONFIG)
        arm = Arm(sim)
        _, span = arm.pick(name, "y")
        target = target_of(config, 0)
        arm.place(name, target, 0, "y", span, depth=PRESS if pressed else None)
        arm.regrip(target, span, kind)
        arm.observe(gen.PROBE_SETTLE)
        recorded, final = arm.log, state(sim)
        (OUT / f"probe-{label}-steps.json").write_text(json.dumps(recorded))
        row = {"steps": len(recorded), "rise_mm": round(float(arm.pose(name)[0][2] - target[2]) * 1e3, 3), "correct": score(sim, config)["correct"]}
        sim.close()
        replays = []
        for _ in range(2):  # the pinned steps open loop (6-decimal targets), twice
            replay = Simulation(SCENE, CONFIG)
            for q, width, ticks in gen.PROBES.get(label, []):
                replay.action({"op": "arm_target", "joint_targets": q, "gripper_width_m": width, "ticks": ticks}, render=False)
            replay.action({"op": "observe", "ticks": gen.PROBE_SETTLE}, render=False)
            replays.append((state(replay)[0], float(replay._data.xpos[arm.body(name)][2] - target[2]) * 1e3, score(replay, config)["correct"]))
            replay.close()
        row.update(pinned_equal_recorded=[tuple(s) for s in gen.PROBES.get(label, [])] == [tuple(s) for s in recorded],
                   replay_deterministic=bool(np.array_equal(replays[0][0], replays[1][0])), replay_rise_mm=round(replays[0][1], 3),
                   replay_correct=replays[0][2], replay_vs_closed_loop_max_qpos_diff=float(np.abs(replays[0][0] - final[0]).max()))
        result[label] = row
        print("probe", label, json.dumps(row), flush=True)
        for correct, rise in ((row["correct"], row["rise_mm"]), (row["replay_correct"], row["replay_rise_mm"])):
            assert (correct == 1) if pressed else (correct == 0 and rise > 20), row
    assert all(row["pinned_equal_recorded"] and row["replay_deterministic"] for row in result.values()), result

    def candidate(text):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("scene.xml", text.replace("../robot/", "robot/"))
            for path in sorted((SCENE.parent.parent / "robot").rglob("*")):
                if path.is_file():
                    archive.writestr("robot/" + path.relative_to(SCENE.parent.parent / "robot").as_posix(), path.read_bytes())
        return buffer.getvalue()
    source = SCENE.read_text()
    # nearly frictionless ABS (sliding 0.02 instead of 0.37): the same squeeze holds almost nothing
    saved, gen.FRICTION = gen.FRICTION, ".02 .004 .0001"
    slippery = gen.scene()
    gen.FRICTION = saved
    assert slippery != source
    for label, text in (("copy", source), ("slippery", slippery)):
        out = OUT / f"eval-{label}"
        shutil.rmtree(out, ignore_errors=True)
        report = evaluate_submission(candidate(text), {
            "source_dir": str(SCENE.parent.parent), "source_entrypoint": "bricks/scene.xml", "manifest": "bricks/manifest.toml",
            "output_dir": str(out), "metrics": ["dynamics", "chamfer", "center_of_mass", "objects"],
            "source_config": {"robot": "panda", "rgb": True, "depth": True, "calibration": True, "width": 320, "height": 240},
            "camera": "fixed", "width": 320, "height": 240, "reconstruction": {"samples": 2048, "seed": 20261029}})
        assert report["status"] == "ok", report.get("error")
        scores = report["scores"]
        result[f"eval_{label}"] = {"probes": {p["name"]: {"com_mean_error_m": p["object_com"]["trajectory_mean_error_m"], "com_max_error_m": p["object_com"]["trajectory_max_error_m"],
                                                         "source_contact_ticks": p["source_target_contact_ticks"]} for p in scores["arm_probes"]},
                                   "chamfer_m": scores["reconstruction"].get("chamfer_distance_m"), "com_error_m": scores["reconstruction"].get("center_of_mass_error_m"),
                                   "objects_found_fraction": scores["objects"]["found_fraction"]}
        print("metric", label, json.dumps(result[f"eval_{label}"]), flush=True)
    copy, wrong = result["eval_copy"], result["eval_slippery"]
    assert all(p["com_max_error_m"] < 1e-4 and p["source_contact_ticks"] > 0 for p in copy["probes"].values()) and copy["chamfer_m"] < 1e-9, copy
    assert wrong["probes"]["press_fit"]["com_max_error_m"] > .002, wrong  # the composite COM of 12 bricks dilutes the lifted one
    return result


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    began = time.time()
    result = {"physics": physics, "assemble": assemble_all, "margins": margins, "probes": probes}[PART]()
    result["seconds"] = round(time.time() - began, 1)
    (OUT / f"{PART}.json").write_text(json.dumps(result, indent=1, default=float))
    print("PASS", PART, OUT)
