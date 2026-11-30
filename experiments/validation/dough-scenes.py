"""Write the dough-shaping level environments/panda_small/dough/ (2026-11-30, wave 39): the Franka (unchanged shared fixture) on
the panda_small table with one lump of sticky dough beside a marked square work area, and a fixed scraper blade for wiping the
fingers. The dough is a particle aggregate in plain MJCF: spheres on three slide joints each (no rotation), with high friction
and noslip iterations (plastic: a pressed or pushed shape stays, no creep), cohesion and finger stickiness from
body-transmission actuators with a constant bias force and no control input (MuJoCo's adhesion mechanism: a body's force is
shared among its contacts within the geom margin, gap contacts included, and pulls each contact pair together), one per
particle and one per finger. Design and validation: docs/level-designs/dough-shaping-20261130.md.

Two steps (all values and reasons below):
  python experiments/validation/dough-scenes.py --settle   (Slurm: drop the lattice lump, record the settled particle centres
                                                           and the arm probes' IK joint targets in SETTLED)
  python experiments/validation/dough-scenes.py            (pure text: scene.xml and manifest.toml from SETTLED)"""
import json
import sys
from pathlib import Path

import numpy as np

TOP, TABLE = .40, (-.38, .38, -.42, .26)  # table top z and x/y extent, as in panda_small
# Physical parameters: the level's hidden properties, non-round so they cannot be guessed from round design values.
P = dict(
    radius=.0071,        # m particle radius: 14.2 mm spheres, 116 in the lump (speed: ~1 ms per 2 ms tick on a test node)
    density=1130.,       # kg/m^3 of the lump's bulk: particle mass = density * (2 radius)^3 (one lattice cell), 3.2 g
    friction=1.15,       # sliding friction of dough contacts (no rolling: particles cannot rotate)
    solref=(.004, 1.),   # stiff, critically damped dough contacts (2 timesteps)
    solimp=(.95, .99, .001),  # hard impedance: a light particle squeezed by the arm penetrates little
    priority=1,          # dough contact parameters win in every dough contact (table, scraper, fingers)
    damping=.0047,       # N s/m slide-joint damping per particle
    cohesion=.071,       # N constant adhesion force of each particle, shared among its contacts
    stick=.83,           # N constant adhesion force of each finger, shared among its contacts
    reach=.0017,         # m adhesion range: geom margin = gap, so contacts this close attract without colliding
    lump=(.155, -.165),  # m lump centre on the table
    lump_size=(.06, .055),   # m half-width and height of the unsettled dome
    # Solver: pyramidal cones (MuJoCo's adhesion with elliptic cones let the lump fall apart in tests), CG (twice as fast as
    # Newton here), and noslip iterations, which remove the soft-contact creep that otherwise slumps a pressed shape by ~1 cm
    # in 30 s.
    solver="CG", cone="pyramidal", noslip=10, iterations=20, tolerance=1e-5,
)
AREA = ((-.065, -.165), .1)      # work area centre (x, y) and half-width (m), marked on the table
SCRAPER = ((.265, -.33), (.065, .0025, .025))  # scraper blade centre (x, y) and half-sizes (m), standing on the table
STICKY = ("left_finger", "right_finger")  # the dough adheres to the fingers
CENTER, EXTENT = (0., -.15, .4), 1.2
EYE, TARGET, FOVY = np.array([.35, .25, 1.2]), np.array([.02, -.2, .4]), 50  # high, from the far side of the table
SETTLED = Path("experiments/validation/dough-settled.json")
SETTLE_S = 10.  # s of settling with the robot at home; the settled lump then drifts < 1 mm in 30 s (dough-check.py)
FINGER = .0089  # m from the public fingertips site (panda_ee) down to the finger bottom, fingers closed and pointing down
# Private arm probes for the `dynamics` metric (fingers closed, top-down, yaw 0): press the lump's centre to PRESS_DEPTH of its
# height and lift; plough through it 2 mm above the table; press deep and lift 15 cm (dough sticks and is carried).
PRESS_DEPTH, PICK_DEPTH, PROBE_HOLD = .45, .7, 250


def fmt(v):
    return " ".join(f"{float(x):.6f}" for x in v)


def xyaxes(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(forward, [0, 0, 1]); x /= np.linalg.norm(x)
    return fmt([*x, *np.cross(x, forward)])


def lattice(p=P):
    """Unsettled particle centres: a cubic lattice of pitch 2.3 radii with seeded horizontal jitter of a tenth of a radius
    (never overlapping), clipped to a dome of the lump's half-width and height."""
    r, (cx, cy), (a, h) = p["radius"], p["lump"], p["lump_size"]
    pitch, rng, out = 2.3 * r, np.random.default_rng(20261130), []
    n = int(a / pitch) + 1
    for k in range(int(h / pitch) + 1):
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x, y, z = pitch * i, pitch * j, pitch * k
                if (x * x + y * y) / a ** 2 + (z / h) ** 2 <= 1:
                    out.append(np.array([cx + x, cy + y, TOP + r + .001 + z]) + rng.uniform(-r / 10, r / 10, 3) * (1, 1, 0))
    return [tuple(v) for v in out]


def scene(points, p=P):
    r = p["radius"]
    mass = p["density"] * (2 * r) ** 3
    bodies = "\n".join(f'    <body name="dough{k}" pos="{fmt(x)}" childclass="dough"><joint axis="1 0 0"/><joint axis="0 1 0"/>'
                       f'<joint axis="0 0 1"/><geom name="dough{k}_geom"/></body>' for k, x in enumerate(points))
    force = lambda name, body, f: f'    <general name="{name}" body="{body}" gainprm="0" biastype="affine" biasprm="{f:g} 0 0"/>'  # noqa: E731
    actuators = "\n".join([force(f"cohesion{k}", f"dough{k}", p["cohesion"]) for k in range(len(points))]
                          + [force(f"stick_{b}", b, p["stick"]) for b in STICKY])
    (ax, ay), half = AREA
    (sx, sy), size = SCRAPER
    return f'''<mujoco model="panda_small_dough">
  <!-- Researcher-only. Dough-shaping level (experiments/validation/dough-scenes.py): {len(points)} dough particles of {2000 * r:g} mm
       on slide joints; cohesion and finger stickiness from constant-force body-transmission (adhesion) actuators. -->
  <compiler angle="radian" autolimits="true" meshdir="../robot/assets"/>
  <option timestep="0.002" integrator="implicitfast" solver="{p["solver"]}" cone="{p["cone"]}" noslip_iterations="{p["noslip"]}" iterations="{p["iterations"]}" tolerance="{p["tolerance"]:g}"/>
  <statistic center="{fmt(CENTER)}" extent="{EXTENT:g}"/>
  <visual><map znear=".01" zfar="10"/></visual>
  <default>
    <geom friction=".8 .01 .001"/>
    <default class="dough">
      <joint type="slide" damping="{p["damping"]:g}"/>
      <geom type="sphere" size="{r:g}" mass="{mass:.6g}" friction="{p["friction"]:g} .005 .0001" condim="3" priority="{p["priority"]}" solref="{fmt(p["solref"])}" solimp="{fmt(p["solimp"])}" margin="{p["reach"]:g}" gap="{p["reach"]:g}" rgba=".93 .83 .6 1"/>
    </default>
  </default>
  <worldbody>
    <light name="key" directional="true" pos="-1 -2 3" dir="1 1 -2" diffuse=".8 .78 .74"/>
    <light name="fill" directional="true" pos="2 1 3" dir="-1 -.5 -2" diffuse=".3 .34 .4" castshadow="false"/>
    <camera name="fixed" pos="{fmt(EYE)}" xyaxes="{xyaxes(EYE, TARGET)}" fovy="{FOVY}"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".15 .17 .2 1"/>
    <geom name="table" type="box" pos="{(TABLE[0] + TABLE[1]) / 2:g} {(TABLE[2] + TABLE[3]) / 2:g} {TOP - .05:g}" size="{(TABLE[1] - TABLE[0]) / 2:g} {(TABLE[3] - TABLE[2]) / 2:g} .05" rgba=".65 .52 .37 1"/>
    <geom name="panda_pedestal" type="box" pos="0 -.65 {TOP / 2:g}" size=".13 .13 {TOP / 2:g}" rgba=".25 .28 .32 1"/>
    <geom name="work_area" type="box" pos="{ax:g} {ay:g} {TOP + .0003:g}" size="{half:g} {half:g} .0003" contype="0" conaffinity="0" rgba=".86 .88 .9 1"/>
    <geom name="scraper" type="box" pos="{sx:g} {sy:g} {TOP + size[2]:g}" size="{fmt(size)}" rgba=".55 .58 .62 1"/>
{bodies}
  </worldbody>
  <include file="../robot/panda.xml"/>
  <actuator>
{actuators}
  </actuator>
</mujoco>
'''


# Target shapes: heights (m above the table) on the work area's CELLS x CELLS grid of CELL, rows along y and columns along x from
# the area's corner with the smallest x and y. Each holds the settled lump's height-map volume (sim2sim.dough cell heights),
# rounded to whole millimetres. Practice shapes are fixed and shown in the explore statement of every run; held-out task shapes
# come from seeded draws (the same seed k in both arms' run k) and must differ from every practice shape (footprint IoU < 0.5).
CELL, CELLS = .02, 10
PRACTICE = (("disc", dict(centre=(.1, .1), radius=.065)),
            ("bar", dict(centre=(.1, .1), half_length=.075, half_width=.035, angle=0.)),
            ("two_lumps", dict(centres=((.05, .1), (.15, .1)), radius=.04)))
TASK_SEEDS = (391, 7724, 50163)
# No target cell is thinner than 1.5 particle diameters: thinner dough can only be made by squeezing particles against the
# table, where the stiff arm drives transient overlaps of up to ~2.7 cm (design note, "Overlap limit").
THIN, TALL = 1.5 * 2 * P["radius"], .042  # TALL: at most three particle layers, about the settled lump's height


def mask(kind, q):
    """Footprint (CELLS x CELLS bool) and relative height profile of a parametric shape, at cell centres (m from the corner)."""
    c = (np.arange(CELLS) + .5) * CELL
    v, u = np.meshgrid(c, c, indexing="ij")
    if kind in ("disc", "two_lumps"):
        centres = [q["centre"]] if kind == "disc" else q["centres"]
        inside = np.any([(u - a) ** 2 + (v - b) ** 2 <= q["radius"] ** 2 for a, b in centres], axis=0)
        return inside, np.ones_like(u)
    a = (u - q["centre"][0]) * np.cos(q["angle"]) + (v - q["centre"][1]) * np.sin(q["angle"])
    b = -(u - q["centre"][0]) * np.sin(q["angle"]) + (v - q["centre"][1]) * np.cos(q["angle"])
    inside = (np.abs(a) <= q["half_length"]) & (np.abs(b) <= q["half_width"])
    return inside, (1 - .35 * np.abs(b) / q["half_width"]) if kind == "ridge" else np.ones_like(u)


def apart(q):
    """Two lumps whose footprints have at least one empty cell between them (no touching, also diagonally)."""
    one = [mask("disc", dict(centre=c, radius=q["radius"]))[0] for c in q["centres"]]
    grown = np.zeros_like(one[0])
    for i, j in np.argwhere(one[0]):
        grown[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] = True
    return not (grown & one[1]).any()


def heights(kind, q, volume):
    inside, profile = mask(kind, q)
    h = np.where(inside, profile, 0.)
    return np.round(h * volume / (h.sum() * CELL ** 2), 3)


def draw(seed, volume):
    """A held-out task shape: kind and parameters from random.Random(seed), redrawn until it has at least 28 cells, no cell
    thinner than THIN, and a footprint that differs from every practice footprint."""
    import random
    rng = random.Random(seed)
    practice = [mask(kind, q)[0] for kind, q in PRACTICE]
    while True:
        kind = rng.choice(("disc", "bar", "ridge", "two_lumps"))
        if kind == "disc":
            q = dict(centre=(rng.uniform(.07, .13), rng.uniform(.07, .13)), radius=rng.uniform(.05, .068))
        elif kind == "two_lumps":
            angle, gap = rng.uniform(0, np.pi), rng.uniform(.1, .12)
            d = np.array([np.cos(angle), np.sin(angle)]) * gap / 2
            q = dict(centres=(tuple(.1 - d), tuple(.1 + d)), radius=rng.uniform(.035, .042))
        else:
            q = dict(centre=(rng.uniform(.08, .12), rng.uniform(.08, .12)), half_length=rng.uniform(.06, .085),
                     half_width=rng.uniform(.03, .045), angle=rng.choice((0., np.pi / 4, np.pi / 2, 3 * np.pi / 4)))
        inside, h = mask(kind, q)[0], heights(kind, q, volume)
        if (h[inside].min() >= THIN and h.max() <= TALL and inside.sum() >= 20 and (kind != "two_lumps" or apart(q))
                and all((inside & m).sum() / (inside | m).sum() < .5 for m in practice)):
            return kind, q


def shapes(volume):
    """Practice and task targets as public specs (sim2sim.dough.parse_target format)."""
    spec = lambda kind, q: {"cell_m": CELL, "heights_m": heights(kind, q, volume).tolist()}  # noqa: E731
    for kind, q in PRACTICE:
        assert heights(kind, q, volume)[mask(kind, q)[0]].min() >= THIN and (kind != "two_lumps" or apart(q)), kind
    return {"practice": [spec(*s) for s in PRACTICE], "task": {seed: spec(*draw(seed, volume)) for seed in TASK_SEEDS}}


def manifest(settled):
    names = [f"dough{k}" for k in range(len(settled["points"]))]
    quoted = ", ".join(f'"{n}"' for n in names)
    probes = "".join(f'''
[[arm_probes]]
name = "{name}"
{"".join(f"""[[arm_probes.steps]]
joint_targets = [{", ".join(f"{v:.6f}" for v in q)}]
gripper_width_m = 0
ticks = {ticks}
""" for q, ticks in steps)}''' for name, steps in settled["probes"].items())
    (ax, ay), half = AREA
    return f'''name = "panda_small_dough"
scene = "scene.xml"
camera = "fixed"
graspable_bodies = []
object_bodies = [{quoted}]
object_geoms = [{", ".join(f'"{n}_geom"' for n in names)}]

# Private outcome geometry for src/sim2sim/dough.py (generated by experiments/validation/dough-scenes.py).
[dough]
prefix = "dough"
particles = {len(names)}
radius = {P["radius"]}
top = {TOP}
table_x = [{TABLE[0]}, {TABLE[1]}]
table_y = [{TABLE[2]}, {TABLE[3]}]
area_centre = [{ax}, {ay}]
area_half_width = {half}
volume_m3 = {settled["volume_m3"]:.6g}

# Private arm probes (dynamics metric): press the lump, plough through it, press deep and lift (fingers closed, top-down).
{probes}'''


def settle():
    """Slurm only: settle the lattice lump with the robot at home, then plan the probes on the settled scene."""
    sys.path.insert(0, "src")
    sys.path.insert(0, "tools/planning")
    from plan import Panda
    from sim2sim import dough
    from sim2sim.simulation import Simulation
    path = Path("environments/panda_small/dough/scene.xml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scene(lattice()))
    sim = Simulation(path, {"robot": "panda"})
    home = [0, 0, 0, -1.57079, 0, 1.57079, -.7853]
    sim.action({"op": "arm_target", "joint_targets": home, "gripper_width_m": .08, "ticks": int(SETTLE_S / .002)}, render=False)
    names = [f"dough{k}" for k in range(len(lattice()))]
    points = np.round(sim._data.xpos[[sim._model.body(n).id for n in names]], 6)
    path.write_text(scene(points))
    table = {"top": TOP, "radius": P["radius"], "table_x": TABLE[:2], "table_y": TABLE[2:], "area_centre": AREA[0], "area_half_width": AREA[1]}
    origin, shape, _ = dough.grid(table, CELL, (CELLS, CELLS))
    h, _ = dough.heights(points, P["radius"], TOP, origin, CELL, shape)
    planner = Panda(str(path), ignore_bodies=names)
    centre, height = points[:, :2].mean(0), float(points[:, 2].max() + P["radius"] - TOP)
    down = [0, np.cos(np.pi / 4), np.sin(np.pi / 4), 0]

    def ik(xyz, start):
        result = planner.ik(np.asarray(xyz, float), down, start=start, restarts=10, collision_free=False)
        assert result["converged"], result
        return np.round(result["joint_targets"], 6).tolist()
    above = ik([*centre, TOP + .15], home)
    touch = ik([*centre, TOP + FINGER + height + .01], above)
    side = centre + [P["lump_size"][0] + .04, 0]
    beyond = centre - [P["lump_size"][0] + .02, 0]
    probes = {"press": [(above, 800), (touch, 300), (ik([*centre, TOP + FINGER + (1 - PRESS_DEPTH) * height], touch), 600),
                        (ik([*centre, TOP + FINGER + (1 - PRESS_DEPTH) * height], touch), PROBE_HOLD), (above, 800)],
              "plough": [(ik([*side, TOP + .15], home), 800), (ik([*side, TOP + FINGER + .002], above), 600),
                         (ik([*beyond, TOP + FINGER + .002], above), 2500), (ik([*beyond, TOP + .15], above), 800)],
              "pick": [(above, 800), (touch, 300), (ik([*centre, TOP + FINGER + (1 - PICK_DEPTH) * height], touch), 800),
                       (ik([*centre, TOP + FINGER + (1 - PICK_DEPTH) * height], touch), PROBE_HOLD), (above, 1500), (above, 500)]}
    SETTLED.write_text(json.dumps({"params": P, "settle_s": SETTLE_S, "points": points.tolist(), "volume_m3": float(h.sum() * CELL ** 2),
                                   "probes": probes}, indent=1))
    print("settled", len(points), "particles, volume", float(h.sum() * CELL ** 2), "m^3 ->", SETTLED)


def outputs():
    settled = json.loads(SETTLED.read_text())
    assert settled["params"] == json.loads(json.dumps(P)), "dough-settled.json is stale: rerun --settle on Slurm"
    root = Path("environments/panda_small/dough")
    return {root / "scene.xml": scene(settled["points"]), root / "manifest.toml": manifest(settled)}


if __name__ == "__main__":
    if sys.argv[1:] == ["--settle"]:
        settle()
    for target, text in outputs().items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print("wrote", target)
