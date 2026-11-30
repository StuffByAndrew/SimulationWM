"""Check the dough-shaping level on a Slurm node (never the login node), from the repository root:
PYTHONPATH=src .venv/bin/python experiments/validation/dough-check.py OUTDIR MODE [ARG]

MODE physics: files equal the generator output; the settled lump rests (30 s); pressing flattens it and the dent persists for
  30 s; ploughing moves dough and it stays; a lump is cut in two, pushed apart and pushed back together (contact components);
  the fingers pick up more dough the deeper they press; the scraper protocol wipes them clean; no particle tunnels through the
  table or explodes (penetration, speed); simulation speed, contacts and audit bytes per tick; sim2sim.dough on real states.
MODE shape NAME: a scripted Panda program (public arm_target actions; planning reads the private particle state) shapes the
  initial lump into a practice shape (practice0..2) or a task shape (a TASK_SEEDS seed); IoU and the outcome measures by time.
MODE recovery: shape practice0, make a deliberate mistake (a deep press lifted away and a stroke out of the work area), recover
  with the same program, and report the cost in time, operations and IoU.
Results: OUTDIR/<mode>[-ARG].json and previews."""
import base64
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
from sim2sim import dough  # noqa: E402
from sim2sim.candidate_worker import snapshot_simulation  # noqa: E402
from sim2sim.simulation import Simulation  # noqa: E402

spec = importlib.util.spec_from_file_location("dough_scenes", "experiments/validation/dough-scenes.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
OUT, MODE, ARG = Path(sys.argv[1]), sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
OUT.mkdir(parents=True, exist_ok=True)
SCENE = Path("environments/panda_small/dough/scene.xml")
TABLE = tomllib.loads((SCENE.parent / "manifest.toml").read_text())["dough"]
R, TOP, FINGER, CELL = gen.P["radius"], gen.TOP, gen.FINGER, gen.CELL
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -.7853])
LOW = TOP + FINGER + .002   # fingertips site for strokes: finger bottom 2 mm above the table
TRAVEL = TOP + .09
ORIGIN, SHAPE, (BI, BJ) = dough.grid(TABLE, CELL, (gen.CELLS, gen.CELLS))
CY, CX = np.meshgrid(ORIGIN[1] + (np.arange(SHAPE[0]) + .5) * CELL, ORIGIN[0] + (np.arange(SHAPE[1]) + .5) * CELL, indexing="ij")
RESULT = {"mode": MODE, "arg": ARG}
BASE = np.array([0., -.65])  # Franka base axis (robot/panda.xml link0)


def reachable(xy):
    """xy clipped to the table 2 cm inside its edges and at least 0.32 m from the Franka's base axis."""
    xy = np.clip(xy, [TABLE["table_x"][0] + .02, TABLE["table_y"][0] + .02], [TABLE["table_x"][1] - .02, TABLE["table_y"][1] - .02])
    r = xy - BASE
    return BASE + r * max(1., .32 / np.linalg.norm(r))


def down(yaw=0.):
    psi = np.pi / 2 + yaw
    return [0, np.cos(psi / 2), np.sin(psi / 2), 0]


class Rig:
    """The level through Simulation and public arm_target actions (fingers closed), with private state for planning."""

    def __init__(self):
        self.sim = Simulation(SCENE, {"robot": "panda", "width": 480, "height": 360, "depth": True})
        m = self.sim._model
        self.scorer = dough.Scorer(m, TABLE)
        self.ids = self.scorer.particles
        self.planner = Panda(str(SCENE), ignore_bodies=[m.body(b).name for b in self.ids])
        self.fingers = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in gen.STICKY and m.geom_contype[g]]
        self.q, self.wall, self.ticks, self.ops, self.maxpen = HOME.copy(), 0., 0, 0, {}
        self.particle_set = set(int(b) for b in self.ids)
        self.sim._callback = self._tick

    def arm(self, q, ticks):
        t = time.perf_counter()
        self.sim.action({"op": "arm_target", "joint_targets": [float(v) for v in q], "gripper_width_m": 0., "ticks": int(ticks)}, render=False)
        self.wall += time.perf_counter() - t
        self.ticks += int(ticks)
        self.q = np.array(q)

    def _tick(self, sim):
        """Every physics tick: the deepest contact so far per pair kind (dough-dough, dough-robot, dough-static), with its
        geoms, scene time and operation."""
        m, d = sim._model, sim._data
        for c in d.contact[:d.ncon]:
            if c.dist >= -.004:
                continue
            a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            kinds = sorted("dough" if x in self.particle_set else "robot" if self.scorer.robot[x] else "static" for x in (a, b))
            kind = "-".join(kinds)
            if -c.dist > self.maxpen.get(kind, (0.,))[0]:
                self.maxpen[kind] = (round(float(-c.dist), 4), m.geom(c.geom1).name or m.body(a).name, m.geom(c.geom2).name or m.body(b).name,
                                     round(float(d.time), 3), self.ops)

    def wait(self, seconds):
        self.arm(self.q, int(round(seconds / .002)))

    def plan(self, points, yaw):
        """Joint paths for the fingertips site: IK to points[0], then straight lines through the rest (top-down, yaw), or None
        if a line is unreachable. The closed finger pair is symmetric under a half turn, so callers try yaw and yaw + pi."""
        first = self.planner.ik(np.asarray(points[0], float), down(yaw), start=self.q, restarts=10, collision_free=False)
        if not first["converged"]:
            return None
        q, paths = np.array(first["joint_targets"]), [[first["joint_targets"]]]
        for point in points[1:]:
            path = self.planner.linear(q, np.asarray(point, float), quat=down(yaw), step=.005)
            if not path["reached"]:
                return None
            paths.append(path["joint_targets"])
            q = np.array(path["joint_targets"][-1])
        return paths

    def move(self, points, speeds, yaw=0., required=True):
        """Jump (400 ticks) to points[0], then straight lines to the rest at speeds (m/s); a wrist flip turns at most 1 rad/s.
        An unreachable motion fails, or with required=False is skipped (returns False)."""
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        paths = self.plan(points, yaw) or self.plan(points, yaw - np.pi if yaw > 0 else yaw + np.pi)
        assert paths or not required, ("unreachable", points, yaw)
        if not paths:
            return False
        self.arm(paths[0][0], 400)
        for a, b, path, speed in zip(points, points[1:], paths[1:], speeds):
            ticks = max(1, int(np.linalg.norm(np.subtract(b, a)) / len(path) / speed / .002))
            for q in path:
                self.arm(q, max(ticks, int(np.abs(np.subtract(q, self.q)).max() / .002)))
        return True

    def stroke(self, a, b, height=LOW, speed=.04):
        """Finger bottom down at a (x, y), along the table to b, and up: plough the dough from a toward b."""
        a, b = reachable(a), reachable(b)
        d = np.subtract(b, a)
        if np.linalg.norm(d) > .005 and self.move([[*a, TRAVEL], [*a, height], [*b, height], [*b, TRAVEL]], (.1, speed, .08),
                                                  float(np.arctan2(d[1], d[0])), required=False):
            self.ops += 1

    def press(self, xy, height, hold=.2):
        self.move([[*xy, TRAVEL], [*xy, height]], (.05,))
        self.wait(hold)
        self.move([[*xy, height], [*xy, TRAVEL]], (.08,))
        self.ops += 1

    def extent(self, axis):
        """(min, max) of the closed fingers' collision geometry along a world axis, relative to the fingertips site, now."""
        m, d = self.sim._model, self.sim._data
        site = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "panda_ee")]
        values = []
        for g in self.fingers:
            rot = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                local = m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]]
            else:
                local = np.array(np.meshgrid(*[[-s, s] for s in m.geom_size[g]])).reshape(3, -1).T
            values.extend((d.geom_xpos[g] + local @ rot.T - site) @ axis)
        return min(values), max(values)

    def wipe(self):
        """The scraper protocol: fingertips over the blade's top edge twice (pads across, then along it), then each of the closed
        fingers' four outer faces past the blade's vertical end edge, 1.5 mm from the blade face."""
        (sx, sy), (hx, hy, hz) = gen.SCRAPER
        edge = TOP + 2 * hz
        for yaw in (0., np.pi / 2):
            self.move([[sx, sy + .04, edge + .04], [sx, sy + .04, edge + FINGER + .002], [sx, sy - .04, edge + FINGER + .002],
                       [sx, sy - .04, edge + .04]], (.05, .04, .05), yaw)
        for yaw in (0., np.pi / 2):
            self.move([[sx + hx + .05, sy, edge + .04]], (), yaw)
            self.wait(.3)
            ylo, yhi = self.extent(np.array([0, 1., 0]))
            xlo, xhi = self.extent(np.array([1., 0, 0]))
            for side in (1, -1):
                y = sy + hy + .0015 - ylo if side > 0 else sy - hy - .0015 - yhi
                x0 = sx + hx + .005 - xlo
                self.move([[x0, y, edge + .04], [x0, y, TOP + FINGER + .004], [sx + hx - .03, y, TOP + FINGER + .004],
                           [sx + hx - .03, y, edge + .04]], (.05, .04, .05), yaw)
        self.ops += 1

    def pts(self):
        return self.sim._data.xpos[self.ids].copy()

    def carried(self):
        return dough.contacts(self.sim._model, self.sim._data, self.ids, self.scorer.robot)[0]

    def hmap(self):
        h, cover = dough.heights(self.pts()[~self.carried()], R, TOP, ORIGIN, CELL, SHAPE)
        return h, cover >= dough.FILLED

    def components(self):
        m, d = self.sim._model, self.sim._data
        index = {int(b): k for k, b in enumerate(self.ids)}
        parent = list(range(len(self.ids)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for c in d.contact[:d.ncon]:
            a, b = index.get(int(m.geom_bodyid[c.geom1])), index.get(int(m.geom_bodyid[c.geom2]))
            if a is not None and b is not None:
                parent[find(a)] = find(b)
        sizes = {}
        for k in range(len(self.ids)):
            sizes[find(k)] = sizes.get(find(k), 0) + 1
        return sorted(sizes.values(), reverse=True)

    def snapshot(self):
        data = mujoco.MjData(self.sim._model)
        mujoco.mj_copyData(data, self.sim._model, self.sim._data)
        return data, self.q.copy()

    def restore(self, snap):
        mujoco.mj_copyData(self.sim._data, self.sim._model, snap[0])
        self.q = snap[1].copy()
        mujoco.mj_forward(self.sim._model, self.sim._data)

    def render(self, name):
        (OUT / f"{MODE}{'-' + ARG if ARG else ''}-{name}.png").write_bytes(base64.b64decode(self.sim.observe()["rgb"]))

    def speed(self):
        """ms of wall time per tick since the last call."""
        value = 1000 * self.wall / max(self.ticks, 1)
        self.wall, self.ticks = 0., 0
        return round(value, 3)


def save():
    path = OUT / f"{MODE}{'-' + ARG if ARG else ''}.json"
    path.write_text(json.dumps(RESULT, indent=1))
    print(json.dumps({k: v for k, v in RESULT.items() if k not in ("log",)}), flush=True)


def window(h, xy, cells=1):
    """Mean cell height of the (2 cells + 1)^2 block around xy."""
    i, j = int((xy[1] - ORIGIN[1]) // CELL), int((xy[0] - ORIGIN[0]) // CELL)
    return float(h[i - cells:i + cells + 1, j - cells:j + cells + 1].mean())


def physics():
    for target, text in gen.outputs().items():
        assert target.read_text() == text, f"{target} differs from the generator output"
    rig = Rig()
    m = rig.sim._model
    RESULT["particles"], RESULT["particle_mass_kg"] = len(rig.ids), float(m.body_mass[rig.ids[0]])
    RESULT["model"] = {"nq": m.nq, "nv": m.nv, "nu": m.nu, "ngeom": m.ngeom}
    RESULT["audit_state_bytes_per_tick"] = len(json.dumps(snapshot_simulation(rig.sim)))
    rig.wait(2.)
    p0, (h0, occ0) = rig.pts(), rig.hmap()
    rig.speed()
    rig.wait(30.)
    p1, (h1, _) = rig.pts(), rig.hmap()
    RESULT["rest"] = {"ms_per_tick": rig.speed(), "ncon": int(rig.sim._data.ncon), "nefc": int(rig.sim._data.nefc),
                      "max_particle_drift_30s_m": float(np.linalg.norm(p1 - p0, axis=1).max()),
                      "max_cell_change_30s_m": float(np.abs(h1 - h0).max()), "top_m": float(h0.max()), "occupied_cells": int(occ0.sum()),
                      "volume_m3": float(h0.sum() * CELL ** 2)}
    rig.render("rest")
    base = rig.snapshot()
    lump = p0[:, :2].mean(0)
    height = float(p0[:, 2].max() + R - TOP)

    # press: the lump centre to 45% of its height, hold, lift 15 cm, wait 30 s
    before = window(h0, lump)
    rig.move([[*lump, TOP + .15], [*lump, TOP + FINGER + height + .01], [*lump, TOP + FINGER + .45 * height]], (.05, .03))
    rig.wait(.5)
    rig.move([[*lump, TOP + FINGER + .45 * height], [*lump, TOP + .15]], (.05,))
    rig.wait(.5)
    rig.render("press")
    ha, _ = rig.hmap()
    rig.wait(30.)
    hb, _ = rig.hmap()
    RESULT["press"] = {"window_height_before_m": before, "after_lift_m": window(ha, lump), "after_30s_m": window(hb, lump),
                       "max_cell_change_30s_m": float(np.abs(hb - ha).max()), "carried": int(rig.carried().sum()), "ms_per_tick": rig.speed()}

    # plough: finger bottom 2 mm above the table, from 4 cm beyond the lump's +x edge through it to its -x side
    rig.restore(base)
    rig.stroke(lump + [gen.P["lump_size"][0] + .04, 0], lump - [.03, 0])
    rig.wait(.5)
    pa, (ha, _) = rig.pts(), rig.hmap()
    c = ~rig.carried()
    rig.wait(30.)
    hb, _ = rig.hmap()
    RESULT["plough"] = {"centroid_shift_m": (pa[c].mean(0) - p0.mean(0)).round(4).tolist(), "max_cell_change_30s_m": float(np.abs(hb - ha).max()),
                        "carried": int((~c).sum()), "ms_per_tick": rig.speed()}
    rig.render("plough")

    # split: three adjacent cuts along y through the middle, the +x half pushed 6 cm away by strokes covering its width; then
    # pushed back past the cut line and pressed along the seam
    rig.restore(base)
    for dx in (-.01, 0., .01):
        rig.stroke(lump + [dx, -.09], lump + [dx, .09])
    for dy in np.arange(-.06, .061, .015):
        rig.stroke(lump + [.012, dy], lump + [.07, dy])
    rig.wait(1.)
    split = rig.components()
    rig.render("split")
    for dy in np.arange(-.06, .061, .015):
        rig.stroke(lump + [.16, dy], lump + [-.005, dy])
    for dy in np.arange(-.04, .041, .02):  # knead the seam: presses along the cut line to 15 mm
        rig.press(lump + [0, dy], TOP + FINGER + .015)
    rig.wait(1.)
    merged = rig.components()
    rig.render("merge")
    RESULT["split_merge"] = {"after_split": split[:5], "after_merge": merged[:5], "carried": int(rig.carried().sum())}

    # pick-up: touch the top, press to 35% and 70% of the height; lift 15 cm and count the particles carried
    for label, depth in (("touch", 0.), ("deep", .35), ("very_deep", .7)):
        rig.restore(base)
        bottom = [*lump, TOP + FINGER + (1 - depth) * height]
        rig.move([[*lump, TOP + .15], [*lump, TOP + FINGER + height + .01], bottom], (.05, .02))
        rig.wait(.3)
        rig.move([bottom, [*lump, TOP + .15]], (.05,))
        rig.wait(1.)
        RESULT.setdefault("pick", {})[label] = int(rig.carried().sum())
    rig.render("pick")
    loaded = rig.snapshot()

    # wipe: the scraper protocol from the very deep pick
    rig.restore(loaded)
    before = int(rig.carried().sum())
    t0 = float(rig.sim._data.time)
    rig.wipe()
    rig.move([[.0, -.3, TOP + .25]], ())
    rig.wait(1.)
    RESULT["wipe"] = {"carried_before": before, "carried_after": int(rig.carried().sum()), "scene_seconds": float(rig.sim._data.time) - t0,
                      "on_table_or_scraper": int(sum(1 for p in rig.pts() if p[2] > TOP - R)), "ms_per_tick": rig.speed()}
    rig.render("wipe")

    # robustness over everything above: penetration and particles below the table top
    RESULT["robust"] = {"max_penetration": rig.maxpen, "particles": len(rig.ids),
                        "below_table_top": int((rig.pts()[:, 2] < TOP).sum()), "finite": bool(np.isfinite(rig.sim._data.qpos).all())}

    # scorer on real states: the initial lump vs practice0, the loaded pick state's carried particles
    rig.restore(base)
    cell, target = dough.parse_target(json.dumps(gen.shapes(TABLE["volume_m3"])["practice"][0]))
    initial = rig.scorer.measure(rig.sim._data.qpos.copy(), cell, target)
    rig.restore(loaded)
    picked = rig.scorer.measure(rig.sim._data.qpos.copy(), cell, target)
    RESULT["scorer"] = {"initial_vs_practice0": initial, "loaded_pick": picked}
    assert initial["iou"] == 0 and initial["gripper"] == 0 and initial["table"] == 1, initial
    assert abs(picked["gripper"] * len(rig.ids) - RESULT["pick"]["very_deep"]) < .5, (picked, RESULT["pick"])
    save()


def target_of(name):
    shapes = gen.shapes(TABLE["volume_m3"])
    return shapes["practice"][int(name[-1])] if name.startswith("practice") else shapes["task"][int(name)]


class Shaper:
    """Scripted shaping in cycles on the private height map: gather the lump at the target with one sweep, then repeat
    (herd) plough every occupied cell outside the target, farthest first, to its nearest target cell, skipping cells a stroke
    of this cycle already crossed; (flatten) press every target cell more than 5 mm above its target height down to it,
    highest first; wipe the fingers at the scraper when 3 or more particles are carried. Stops when a cycle changes nothing
    or the IoU reaches stop."""

    def __init__(self, rig, spec):
        self.rig, (self.cell, self.target) = rig, dough.parse_target(json.dumps(spec))
        self.G = np.zeros(SHAPE)
        self.G[BI:BI + gen.CELLS, BJ:BJ + gen.CELLS] = self.target
        self.goal, self.log = self.G > 0, []

    def record(self, label):
        r = self.rig
        m = r.scorer.measure(r.sim._data.qpos.copy(), self.cell, self.target)
        h, occ = r.hmap()
        rows = slice(max(BI - 4, 0), BI + gen.CELLS + 4)
        cols = slice(max(BJ - 4, 0), BJ + gen.CELLS + 8)
        ascii = ["".join("#" if o and g else "o" if o else "." if g else " " for o, g in zip(orow, grow))
                 for orow, grow in zip(occ[rows, cols][::-1], self.goal[rows, cols][::-1])]
        entry = {"op": r.ops, "label": label, "scene_s": round(float(r.sim._data.time), 2),
                 **{k: round(v, 4) for k, v in m.items() if k != "scraper_contact"}, "map": ascii}
        self.log.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "map"}), flush=True)
        return entry

    def clean(self):
        if self.rig.carried().sum() >= 3:
            self.rig.wipe()

    def centre(self, cell):
        return np.array([CX[tuple(cell)], CY[tuple(cell)]])

    def gather(self, sweeps=4):
        """Sweeps toward the target until the dough's centroid is within 3 cm of the target's: parallel strokes 15 mm apart
        across the dough's width, each from behind the dough to 2 cm inside the target's near edge, their lateral offsets
        clipped to the target's width less a cell."""
        gc = np.array([CX[self.goal].mean(), CY[self.goal].mean()])
        for _ in range(sweeps):
            p = self.rig.pts()[~self.rig.carried()]
            if np.linalg.norm(p[:, :2].mean(0) - gc) < .03:
                return
            self.sweep(p, gc)

    def sweep(self, p, gc):
        p = p[p[:, 2] > TOP - R]
        dc = p[:, :2].mean(0)
        d = (gc - dc) / np.linalg.norm(gc - dc)
        n = np.array([-d[1], d[0]])
        cells = np.stack([CX[self.goal], CY[self.goal]], 1) - gc
        reach, half = float((cells @ -d).max()), float(np.abs(cells @ n).max()) - CELL / 2
        back = float(np.percentile((p[:, :2] - dc) @ -d, 95)) + R + .025
        lateral = (p[:, :2] - dc) @ n
        for off in np.arange(lateral.min(), lateral.max() + .001, .015):
            self.rig.stroke(dc - d * back + n * off, gc - d * (reach - .02) + n * np.clip(off, -half, half))
            self.clean()
        self.record("gather")

    def herd(self):
        h, occ = self.rig.hmap()
        gi = np.argwhere(self.goal)
        outside = np.argwhere(occ & ~self.goal)
        dist = np.min(np.linalg.norm(outside[:, None] - gi[None], axis=2), axis=1) if len(outside) else []
        done = []
        for o in outside[np.argsort(dist)[::-1]]:
            a = self.centre(o)
            if any(abs(np.subtract(b, s0)[0] * (a - s0)[1] - np.subtract(b, s0)[1] * (a - s0)[0]) / np.linalg.norm(b - s0) < .012
                   and -.01 < (a - s0) @ (b - s0) / np.linalg.norm(b - s0) < np.linalg.norm(b - s0) + .01 for s0, b in done):
                continue
            b = self.centre(gi[np.argmin(np.linalg.norm(gi - o, axis=1))])
            d = (b - a) / np.linalg.norm(b - a)
            self.rig.stroke(a - d * .025, b)
            done.append((a - d * .025, b))
            self.clean()
        return len(done)

    def flatten(self):
        h, occ = self.rig.hmap()
        excess = np.where(self.goal, h - self.G, 0)
        cells = [c for c in np.argwhere(excess > .005)]
        for c in sorted(cells, key=lambda c: -excess[tuple(c)]):
            self.rig.press(self.centre(c), TOP + FINGER + self.G[tuple(c)] - .002)
            self.clean()
        return len(cells)

    def run(self, cycles=8, stop=.9):
        self.gather()
        for k in range(cycles):
            herded = self.herd()
            self.record(f"herd{k}")
            flattened = self.flatten()
            self.record(f"flatten{k}")
            if not herded and not flattened or self.log[-1]["iou"] >= stop:
                break
        return self.finish()

    def finish(self):
        self.rig.move([[.0, -.3, TOP + .25]], ())
        self.rig.wait(2.)
        return self.record("final")


def shape(name):
    rig = Rig()
    rig.wait(1.)
    shaper = Shaper(rig, target_of(name))
    shaper.record("start")
    final = shaper.run()
    rig.render("final")
    best = max(shaper.log, key=lambda e: e["iou"])
    RESULT.update(final=final, best_iou=best["iou"], best_at_scene_s=best["scene_s"], ops=rig.ops, scene_seconds=float(rig.sim._data.time),
                  ms_per_tick=round(1000 * rig.wall / max(rig.ticks, 1), 3), max_penetration=rig.maxpen, log=shaper.log)
    save()


def recovery():
    rig = Rig()
    rig.wait(1.)
    shaper = Shaper(rig, target_of("practice0"))
    before = shaper.run()
    t0, ops0 = float(rig.sim._data.time), rig.ops
    # the mistake: a deep press at the shape's centre lifted and carried 25 cm away, then a stroke from the centre out of the area
    centre = np.array([CX[shaper.goal].mean(), CY[shaper.goal].mean()])
    rig.press(centre, TOP + FINGER + .004, hold=.5)
    rig.move([[centre[0] + .25, centre[1] + .1, TOP + .15]], ())
    rig.wait(1.)
    rig.stroke(centre, centre + [0, .14])
    mistake = shaper.record("mistake")
    rig.render("mistake")
    for k in range(8):
        herded, flattened = shaper.herd(), shaper.flatten()
        shaper.record(f"recover{k}")
        if not herded and not flattened or shaper.log[-1]["iou"] >= before["iou"]:
            break
    after = shaper.finish()
    rig.render("recovered")
    RESULT.update(before=before, mistake=mistake, recovered=after, recovery_scene_seconds=float(rig.sim._data.time) - t0,
                  recovery_ops=rig.ops - ops0, iou_loss=before["iou"] - mistake["iou"], residual_iou_loss=before["iou"] - after["iou"],
                  log=shaper.log)
    save()


{"physics": physics, "shape": lambda: shape(ARG), "recovery": recovery}[MODE]()
