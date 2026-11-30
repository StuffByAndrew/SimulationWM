"""Write the toy-brick level environments/panda_small/bricks/ (2026-11-30): the Franka (unchanged shared fixture) at the
panda_small table with a fixed studded baseplate and twelve loose LEGO-style bricks of three kinds. Bricks connect only by
contact: each stud is squeezed between the walls and tubes (or pin) of the brick above with a slight geometric interference,
and the soft contact's normal force times ABS friction holds them (no welds, equalities or adhesion). Pure text generation,
no MuJoCo: PYTHONPATH=src python experiments/validation/bricks-scenes.py"""
import functools
import json
from pathlib import Path
import numpy as np
from sim2sim.bricks import cells as _cells, heights as _heights, overlap, supports

TOP, TABLE = .40, (-.38, .38, -.42, .26)  # table top z and x/y extent, as in panda_small
# LEGO system dimensions (m). Outer size is n pitches minus a 0.1 mm play per side; the 1.5 mm walls put their inner faces at
# the outer studs' edges; tubes (6.51 mm outside, 4.8 mm inside) touch the four studs around them; the 1xN pin (3.2 mm)
# touches the two studs beside it.
PITCH, PLAY, BRICK_H, PLATE_H = .008, .0001, .0096, .0032
STUD_R, STUD_H, WALL, TOP_T = .0024, .0017, .0015, .001
TUBE_R, TUBE_IN, PIN_R = .003255, .0024, .0016
# Clutch: walls, tubes and pins stand INTERFERENCE into each stud they touch; the soft ABS contact (SOLREF time constant,
# constant impedance SOLIMP) turns it into a squeeze force and friction into clutch. A shallow DOME rounds the stud tops as
# the lead-in of real studs, so a pressed brick centres itself from up to ~0.6 mm off. Builder values from the force-driven
# sweep experiments/validation/bricks-explore.py (job 64906850: interference 0.05/0.1 mm x time constant 6/10 ms x dome
# 0/0.3/0.6 mm), chosen for a 2x2 clutch in the real 1-3 N range with the widest lead-in; non-round on purpose.
INTERFERENCE = .000097
DOME = .0003
DENSITY = 1046.                  # kg/m^3, ABS (1.03-1.07 g/cm^3); masses follow from the geometry
FRICTION = ".37 .004 .0001"      # ABS on ABS sliding friction ~0.3-0.45
SOLREF, SOLIMP = ".0094 1", ".99 .99 .001 .5 2"
OPTION = 'timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"'  # elliptic cones, impratio 10: the weak fixture grip
# Three kinds of brick. No plates: the fixture's finger pads start 0.9 mm above the finger tips, so a 3.2 mm plate is held by a
# strip under 2.3 mm high and pivots about the jaw axis in the hand (check jobs 64931546, 64931884: a gripped plate ended
# upright against a finger or stuck to it on release).
KINDS = {  # name: (studs along the brick's long axis x, studs across y, height)
    "brick_2x4": (4, 2, BRICK_H), "brick_2x2": (2, 2, BRICK_H), "brick_1x2": (2, 1, BRICK_H)}


def fmt(v):
    return " ".join(f"{float(x):.6g}" for x in v)


def studs(nx, ny):
    """Stud centres (x, y) in the brick frame, row-major from the minimum corner."""
    return [((i - (nx - 1) / 2) * PITCH, (j - (ny - 1) / 2) * PITCH) for j in range(ny) for i in range(nx)]


def geoms(kind):
    """(suffix, type, pos, size, density) of one brick's geoms in its frame: origin at the bottom centre, x along the long
    side. Tubes are solid cylinders at the density of the hollow tube's material."""
    nx, ny, h = KINDS[kind]
    hx, hy, wall_h = nx * PITCH / 2 - PLAY, ny * PITCH / 2 - PLAY, h - TOP_T
    t = WALL + INTERFERENCE  # walls reach INTERFERENCE into the outer studs of the brick below
    out = [("top", "box", (0, 0, h - TOP_T / 2), (hx, hy, TOP_T / 2), DENSITY),
           ("wall_ylo", "box", (0, -hy + t / 2, wall_h / 2), (hx, t / 2, wall_h / 2), DENSITY),
           ("wall_yhi", "box", (0, hy - t / 2, wall_h / 2), (hx, t / 2, wall_h / 2), DENSITY),
           ("wall_xlo", "box", (-hx + t / 2, 0, wall_h / 2), (t / 2, hy - t, wall_h / 2), DENSITY),
           ("wall_xhi", "box", (hx - t / 2, 0, wall_h / 2), (t / 2, hy - t, wall_h / 2), DENSITY)]
    radius, hollow = (TUBE_R, 1 - (TUBE_IN / TUBE_R) ** 2) if ny == 2 else (PIN_R, 1.)
    for k in range(nx - 1):
        out.append((f"tube{k}", "cylinder", ((k - (nx - 2) / 2) * PITCH, 0, wall_h / 2), (radius + INTERFERENCE, wall_h / 2), DENSITY * hollow))
    return out + [(f"stud{k}{s}", t, p, z, DENSITY) for k, xy in enumerate(studs(nx, ny)) for s, t, p, z in stud(xy, h)]


def stud(xy, z0):
    """(suffix, type, pos, size) of one stud standing on z0: a cylinder, and with DOME a rounded top (a flat ellipsoid
    slightly inside the cylinder's radius, so only the cylinder takes the squeeze) as the lead-in of real studs."""
    x, y = xy
    body = ("", "cylinder", (x, y, z0 + (STUD_H - DOME) / 2), (STUD_R, (STUD_H - DOME) / 2))
    return [body] + ([("_top", "ellipsoid", (x, y, z0 + STUD_H - DOME), (STUD_R - 2 * INTERFERENCE, STUD_R - 2 * INTERFERENCE, DOME))] if DOME else [])


def brick_xml(name, kind, rgba, pos, yaw=0., indent="    "):
    q = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    lines = [f'{indent}<body name="{name}" pos="{fmt(pos)}" quat="{fmt(q)}">', f'{indent}  <freejoint name="{name}_free"/>']
    lines += [f'{indent}  <geom name="{name}_{s}" class="abs" type="{t}" pos="{fmt(p)}" size="{fmt(z)}" density="{d:.6g}" rgba="{rgba}"/>'
              for s, t, p, z, d in geoms(kind)]
    return "\n".join(lines + [f"{indent}</body>"])


def abs_default():
    return f'<default class="abs"><geom friction="{FRICTION}" condim="4" solref="{SOLREF}" solimp="{SOLIMP}"/></default>'


# Scene. The static baseplate (BASE_STUDS x BASE_STUDS studs, a plate's thickness) lies axis-aligned on the table in front of
# the Franka (base axis at y = -0.65); stud (0, 0) is its corner stud with the smallest world x and y. Its centre is
# deliberately off any round value.
BASE_STUDS, BASE_CENTRE = 10, (.0137, -.1923)
BASE_RGBA, TABLE_RGBA = ".72 .74 .76 1", ".65 .52 .37 1"
COLOURS = {"brick_2x4": ("red", ".80 .13 .11 1"), "brick_2x2": ("blue", ".10 .33 .78 1"), "brick_1x2": ("yellow", ".95 .76 .12 1")}
# Twelve loose bricks standing on the table left and right of the baseplate, 0.40-0.52 m from the base axis, at least 48 mm
# apart (the open jaws of one pick clear the neighbours), turned to assorted yaws (deg). Same layout in both phases.
LOOSE = (("brick_2x4_a", -.1523, -.2571, 8.), ("brick_2x2_a", -.0912, -.2534, 90.), ("brick_1x2_a", -.1487, -.2047, 95.),
         ("brick_2x2_b", -.0938, -.1985, 17.), ("brick_2x2_e", -.1532, -.1462, 0.), ("brick_2x4_b", -.0921, -.1448, -12.),
         ("brick_2x2_c", .1196, -.2563, -7.), ("brick_1x2_b", .1788, -.2512, 3.), ("brick_2x4_c", .1213, -.1993, 84.),
         ("brick_2x2_d", .1802, -.1957, 31.), ("brick_1x2_c", .1224, -.1427, -24.), ("brick_1x2_d", .1795, -.1455, 102.))
INVENTORY = {kind: sum(name.startswith(kind) for name, *_ in LOOSE) for kind in KINDS}
# Fixed camera: across the table from the Franka, looking down at the baseplate and both groups of bricks (~1.5 mm per pixel
# at 320 x 240); the arm reaches in from the far side.
EYE, TARGET, FOVY = np.array([.012, .12, .74]), np.array([.012, -.205, .40]), 45


def origin():
    """World position of baseplate stud (0, 0) at the baseplate top (the bottom of a layer-0 brick standing on it)."""
    return np.array([BASE_CENTRE[0] - (BASE_STUDS - 1) / 2 * PITCH, BASE_CENTRE[1] - (BASE_STUDS - 1) / 2 * PITCH, TOP + PLATE_H])


def xyaxes(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(forward, [0, 0, 1]); x /= np.linalg.norm(x)
    return fmt([*x, *np.cross(x, forward)])


def baseplate_xml():
    """The baseplate as world geoms (fixed like the table, so the evaluator treats it as scenery, not as an object)."""
    cx, cy = BASE_CENTRE
    geoms_ = [f'    <geom name="baseplate_plate" class="abs" type="box" pos="{cx:g} {cy:g} {TOP + PLATE_H / 2:g}" size="{BASE_STUDS * PITCH / 2 - PLAY:g} '
              f'{BASE_STUDS * PITCH / 2 - PLAY:g} {PLATE_H / 2:g}" rgba="{BASE_RGBA}"/>']
    geoms_ += [f'    <geom name="baseplate_stud{i}_{j}{s}" class="abs" type="{t}" pos="{fmt(p)}" size="{fmt(z)}" rgba="{BASE_RGBA}"/>'
               for j in range(BASE_STUDS) for i in range(BASE_STUDS)
               for s, t, p, z in stud((cx + (i - (BASE_STUDS - 1) / 2) * PITCH, cy + (j - (BASE_STUDS - 1) / 2) * PITCH), TOP + PLATE_H)]
    return "\n".join(geoms_)


def kind_of(name):
    return name[:-2]


def scene():
    bricks = "\n".join(brick_xml(name, kind_of(name), COLOURS[kind_of(name)][1], (x, y, TOP), np.radians(yaw)) for name, x, y, yaw in LOOSE)
    return f'''<mujoco model="panda_small_bricks">
  <!-- Researcher-only. Toy-brick level: a fixed {BASE_STUDS}x{BASE_STUDS} baseplate and twelve loose ABS bricks; bricks hold by stud
       press-fit (interference + soft contact + friction) only. Elliptic cones with impratio 10 for the weak fixture grip. -->
  <compiler angle="radian" autolimits="true" meshdir="../robot/assets"/>
  <option {OPTION}/>
  <default><geom friction=".8 .01 .001"/>{abs_default()}</default>
  <worldbody>
    <light name="key" directional="true" pos="-2 -3 4" dir="1 1 -2" diffuse=".85 .82 .76"/>
    <light name="fill" directional="true" pos="2 1 3" dir="-1 -1 -2" diffuse=".3 .36 .45" castshadow="false"/>
    <camera name="fixed" pos="{fmt(EYE)}" xyaxes="{xyaxes(EYE, TARGET)}" fovy="{FOVY}"/>
    <geom name="ground" type="plane" pos="0 0 0" size="3 3 .1" rgba=".55 .57 .58 1"/>
    <geom name="table" type="box" pos="{(TABLE[0] + TABLE[1]) / 2:g} {(TABLE[2] + TABLE[3]) / 2:g} {TOP - .05:g}" size="{(TABLE[1] - TABLE[0]) / 2:g} {(TABLE[3] - TABLE[2]) / 2:g} .05" rgba="{TABLE_RGBA}"/>
    <geom name="panda_pedestal" type="box" pos="0 -.65 {TOP / 2:g}" size=".13 .13 {TOP / 2:g}" rgba=".25 .28 .32 1"/>
{baseplate_xml()}
{bricks}
  </worldbody>
  <include file="../robot/panda.xml"/>
</mujoco>
'''


# Configurations (public JSON in the task texts): bricks in baseplate stud coordinates, listed in a legal build order.
# x, y: the baseplate stud under the brick's stud with the smallest x and y; rotation 0 puts the brick's x (long) side along
# world x, 90 along world y; layer 0 stands on the baseplate, layer k on bricks of layer k-1 (all its supports share one top).
# Legality and geometry are sim2sim.bricks' (the scorer's).
FINGER_CELLS = 3  # stud cells beside a held brick that the open jaws and fingers occupy (4 mm clearance + 14.4 mm finger), along the closing axis
MAX_LAYER = 2     # at most three levels


def cells(brick):
    return _cells(brick, KINDS)


def heights(config):
    return _heights(config, KINDS)


def support_centre(config, k):
    """Centre (stud-cell units) of the cells on which brick k rests (its own centre on the baseplate), or None when the
    brick's centre lies less than half a cell inside them: an unpressed brick set there would tip over."""
    x0, y0, x1, y1 = cells(config[k])
    if config[k]["layer"] == 0:
        return (x0 + x1) / 2, (y0 + y1) / 2
    held = [(max(x0, c[0]), max(y0, c[1]), min(x1, c[2]), min(y1, c[3])) for c in (cells(config[j]) for j in supports(config, KINDS, k))]
    bx0, by0, bx1, by1 = min(c[0] for c in held), min(c[1] for c in held), max(c[2] for c in held), max(c[3] for c in held)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return ((bx0 + bx1) / 2, (by0 + by1) / 2) if bx0 + .5 <= cx <= bx1 - .5 and by0 + .5 <= cy <= by1 - .5 else None


def solid(config, k, cell):
    """Stud cell (i, j) of brick k is held from below all the way down to the baseplate (not an overhang)."""
    i, j = cell
    return config[k]["layer"] == 0 or any(overlap(cells(config[s]), (i, j, i + 1, j + 1)) and solid(config, s, cell) for s in supports(config, KINDS, k))


def on_solid(config, k):
    """Brick k rests only on solid cells of its supports: pressing a brick onto an overhang tilts the overhang and leaves
    the brick unseated at one end."""
    x0, y0, x1, y1 = cells(config[k])
    return all(solid(config, s, (i, j)) for s in supports(config, KINDS, k) for i in range(x0, x1) for j in range(y0, y1)
               if overlap(cells(config[s]), (i, j, i + 1, j + 1)))


def grip_axis(config, k, bottoms):
    """A closing axis ("x" or "y", world) along which the jaws can hold brick k while it is lowered onto its studs: no
    earlier brick within FINGER_CELLS beyond either side (over the jaw width) stands taller than the held brick's bottom plus
    a stud (the finger pads grip above that); and no earlier brick around it rises above its stud tops (where the closed
    fingers press). Only axes across which the brick spans two studs (15.8 mm between the jaws) count: a 1x2 gripped across
    its 7.8 mm side is pinched half as hard and turns in the hand, and a 2x4 held by its ends pitches in the hand. None if
    no such axis is free."""
    x0, y0, x1, y1 = cells(config[k])
    h = KINDS[config[k]["type"]][2]
    tall = lambda j, limit: bottoms[j] + KINDS[config[j]["type"]][2] > limit + 1e-9  # noqa: E731
    if any(tall(j, bottoms[k] + h) for j in range(k) if overlap(cells(config[j]), (x0, y0, x1, y1), grow=1)):
        return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # The jaw faces lie flush with the brick's sides, so a zone reaches a quarter stud back over the brick: a neighbour whose
    # face is flush with the gripped side (the finger's edge would slide along it) also blocks.
    zones = {"y": [(cx - 1.25, y0 - FINGER_CELLS, cx + 1.25, y0 + .25), (cx - 1.25, y1 - .25, cx + 1.25, y1 + FINGER_CELLS)],
             "x": [(x0 - FINGER_CELLS, cy - 1.25, x0 + .25, cy + 1.25), (x1 - .25, cy - 1.25, x1 + FINGER_CELLS, cy + 1.25)]}
    for axis in [a for a, span in (("y", y1 - y0), ("x", x1 - x0)) if span == 2]:
        if not any(tall(j, bottoms[k] + STUD_H) for j in range(k) for zone in zones[axis] if overlap(cells(config[j]), zone)):
            return axis
    return None


@functools.cache
def _generate(seed):
    """A seeded random legal configuration of 4-6 bricks from the loose inventory with at least two layers and at least one
    bridging brick (resting on two bricks below), within baseplate cells 1-8, every brick holdable by the jaws in build order."""
    import random
    rng = random.Random(seed)
    n = rng.randint(4, 6)
    while True:
        config, used = [], dict.fromkeys(KINDS, 0)
        for _ in range(200):
            if len(config) == n:
                break
            kind = rng.choice([k for k in KINDS if used[k] < INVENTORY[k]])
            rotation = 0 if KINDS[kind][0] == KINDS[kind][1] else rng.choice((0, 90))
            layer = rng.choice(sorted({0} | {b["layer"] + 1 for b in config if b["layer"] < MAX_LAYER}))
            nx, ny, _ = KINDS[kind]
            w, d = (nx, ny) if rotation == 0 else (ny, nx)
            brick = {"type": kind, "colour": COLOURS[kind][0], "x": rng.randint(1, 9 - w), "y": rng.randint(1, 9 - d), "layer": layer, "rotation": rotation}
            trial = sorted(config + [brick], key=lambda b: (b["layer"], KINDS[b["type"]][2]))
            try:
                bottoms = heights(trial)
            except AssertionError:
                continue
            if all(support_centre(trial, k) and on_solid(trial, k) and grip_axis(trial, k, bottoms) for k in range(len(trial))):
                config, used[kind] = trial, used[kind] + 1
        if len(config) < n or max(b["layer"] for b in config) < 1:
            continue
        edges = [(j, k) for k, b in enumerate(config) for j in range(k) if config[j]["layer"] == b["layer"] - 1 and overlap(cells(config[j]), cells(b))]
        bridges = [k for k in range(len(config)) if sum(e[1] == k for e in edges) >= 2]
        group = {0}
        for _ in config:
            group |= {b for a, b in edges if a in group} | {a for a, b in edges if b in group}
        if bridges and len(group) == len(config):
            return config


def generate(seed):
    """_generate(seed), a fresh copy (rejection sampling is slow, so each seed is drawn once)."""
    return json.loads(json.dumps(_generate(seed)))


PRACTICE_SEEDS = (1130, 2260, 3390)


def task_seeds(count=3):
    """Held-out seeds: draws of random.Random(20261130).randrange(1, 10**6) whose configuration differs from every practice
    configuration and earlier task configuration (as a set of bricks)."""
    import random
    rng, seen, seeds = random.Random(20261130), [canonical(generate(s)) for s in PRACTICE_SEEDS], []
    while len(seeds) < count:
        seed = rng.randrange(1, 10 ** 6)
        if canonical(generate(seed)) not in seen:
            seeds.append(seed)
            seen.append(canonical(generate(seed)))
    return seeds


def canonical(config):
    return sorted(tuple(sorted(b.items())) for b in config)


# Private arm probes (dynamics metric; experiments/validation/bricks-check.py probes): a scripted pick of one brick, set on the
# baseplate at a stud (pressed or not), re-gripped and lifted, then PROBE_SETTLE ticks held. Pressed, the clutch keeps the
# brick seated; unpressed, it lifts off with the hand. PROBES pins each probe's arm_target steps (joint targets, gripper
# width, ticks) as the check records them from the scripted Franka.
PROBE_PLANS = {"press_fit": ("brick_2x4_a", (3, 1), True), "unpressed": ("brick_2x2_a", (4, 4), False)}
PROBE_SETTLE = 500
PROBES = {
    "press_fit": (
        ([0.0, 0.342137, -0.0, -2.207423, -0.0, 2.549564, -0.7853], 0.0238, 400),
        ([0.220255, 0.04897, 0.146472, -2.661359, -0.01698, 2.70975, -0.543055], 0.0238, 800),
        ([0.227521, 0.210311, 0.123519, -2.647003, -0.090998, 2.854635, -0.489383], 0.0238, 600),
        ([0.271713, 0.411777, 0.05966, -2.598314, -0.179311, 3.007334, -0.42091], 0.0238, 600),
        ([0.271713, 0.411777, 0.05966, -2.598314, -0.179311, 3.007334, -0.42091], 0.0238, 250),
        ([0.269345, 0.410584, 0.062997, -2.590979, -0.177314, 2.998644, -0.42236], 0.0238, 150),
        ([0.269345, 0.410584, 0.062997, -2.590979, -0.177314, 2.998644, -0.42236], 0.0238, 250),
        ([0.268456, 0.407603, 0.064749, -2.59016, -0.176275, 2.994764, -0.422696], 0.0238, 150),
        ([0.268456, 0.407603, 0.064749, -2.59016, -0.176275, 2.994764, -0.422696], 0.0238, 250),
        ([0.267569, 0.405651, 0.065798, -2.589948, -0.17568, 2.992558, -0.423213], 0.0, 300),
        ([0.203966, 0.239975, 0.141291, -2.630869, -0.123553, 2.866549, -0.464812], 0.0, 500),
        ([0.15329, 0.050136, 0.213382, -2.660649, -0.025249, 2.709557, -0.535703], 0.0, 400),
        ([-0.056308, 0.076526, 0.024448, -2.621246, -0.004199, 2.697739, -0.813551], 0.0, 800),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 1200),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 250),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 300),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 250),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 300),
        ([-0.053715, 0.273264, 0.018691, -2.600502, -0.019056, 2.873675, -0.802739], 0.0, 250),
        ([-0.049751, 0.370739, 0.013341, -2.578174, -0.025231, 2.948828, -0.798058], 0.0, 600),
        ([-0.049751, 0.370739, 0.013341, -2.578174, -0.025231, 2.948828, -0.798058], 0.0, 250),
        ([-0.050702, 0.363686, 0.014331, -2.568188, -0.024476, 2.931808, -0.798874], 0.0, 150),
        ([-0.050702, 0.363686, 0.014331, -2.568188, -0.024476, 2.931808, -0.798874], 0.0, 250),
        ([-0.050749, 0.363463, 0.014362, -2.567813, -0.02445, 2.931182, -0.79892], 0.0, 150),
        ([-0.050749, 0.363463, 0.014362, -2.567813, -0.02445, 2.931182, -0.79892], 0.0, 250),
        ([-0.048884, 0.401944, 0.012116, -2.557533, -0.026161, 2.959391, -0.797511], 0.0, 400),
        ([-0.048884, 0.401944, 0.012116, -2.557533, -0.026161, 2.959391, -0.797511], 0.0, 250),
        ([-0.048884, 0.401944, 0.012116, -2.557533, -0.026161, 2.959391, -0.797511], 0.0, 150),
        ([-0.048884, 0.401944, 0.012116, -2.557533, -0.026161, 2.959391, -0.797511], 0.0, 250),
        ([-0.048854, 0.401993, 0.012127, -2.557231, -0.026151, 2.959136, -0.797482], 0.0, 150),
        ([-0.048854, 0.401993, 0.012127, -2.557231, -0.026151, 2.959136, -0.797482], 0.0, 250),
        ([-0.048854, 0.401993, 0.012127, -2.557231, -0.026151, 2.959136, -0.797482], 0.0238, 300),
        ([-0.054127, 0.304967, 0.018377, -2.581664, -0.021877, 2.886532, -0.800935], 0.0238, 300),
        ([-0.393499, 0.376037, 0.274517, -2.564553, -0.440539, 2.905954, -2.063673], 0.0, 400),
        ([-0.372447, 0.401994, 0.248766, -2.555439, -0.462605, 2.924037, -2.045842], 0.0, 300),
        ([-0.372447, 0.401994, 0.248766, -2.555439, -0.462605, 2.924037, -2.045842], 0.0, 200),
        ([-0.483927, 0.276302, 0.385731, -2.593698, -0.345263, 2.833469, -2.137498], 0.0, 400),
        ([-0.105747, 0.317501, 0.05827, -2.590844, -0.07833, 2.907147, -0.759588], 0.0238, 400),
        ([-0.090167, 0.415679, 0.03861, -2.564698, -0.096651, 2.979362, -0.744849], 0.0238, 300),
        ([-0.090167, 0.415679, 0.03861, -2.564698, -0.096651, 2.979362, -0.744849], 0.0, 300),
        ([-0.123287, 0.253252, 0.078096, -2.603995, -0.069276, 2.855885, -0.766611], 0.0, 500),
        ([-0.123287, 0.253252, 0.078096, -2.603995, -0.069276, 2.855885, -0.766611], 0.0, 500),
    ),
    "unpressed": (
        ([0.0, 0.342137, -0.0, -2.207423, -0.0, 2.549564, -0.7853], 0.0238, 400),
        ([-0.038778, 0.016277, 0.262772, -2.707147, -0.010421, 2.722848, -2.122711], 0.0238, 800),
        ([-0.029865, 0.188501, 0.221987, -2.691082, -0.155497, 2.871962, -2.017917], 0.0238, 600),
        ([0.056334, 0.398871, 0.096891, -2.634726, -0.33086, 3.025682, -1.881737], 0.0238, 600),
        ([0.056334, 0.398871, 0.096891, -2.634726, -0.33086, 3.025682, -1.881737], 0.0238, 250),
        ([0.050625, 0.397338, 0.103573, -2.627812, -0.327054, 3.01671, -1.885325], 0.0238, 150),
        ([0.050625, 0.397338, 0.103573, -2.627812, -0.327054, 3.01671, -1.885325], 0.0238, 250),
        ([0.045783, 0.395131, 0.109031, -2.623298, -0.323886, 3.009549, -1.888463], 0.0238, 150),
        ([0.045783, 0.395131, 0.109031, -2.623298, -0.323886, 3.009549, -1.888463], 0.0238, 250),
        ([0.045417, 0.392298, 0.109386, -2.626631, -0.323849, 3.010049, -1.888402], 0.0, 300),
        ([-0.079129, 0.222142, 0.257181, -2.67275, -0.219959, 2.881824, -1.971393], 0.0, 500),
        ([-0.176551, 0.018932, 0.399892, -2.704699, -0.018092, 2.722078, -2.116395], 0.0, 400),
        ([-0.225248, 0.132398, 0.18501, -2.542302, -0.053668, 2.671885, -0.779356], 0.0, 800),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 1200),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 250),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 300),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 250),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 300),
        ([-0.203096, 0.317774, 0.144181, -2.521048, -0.148155, 2.832563, -0.710207], 0.0, 250),
        ([-0.17803, 0.408937, 0.110834, -2.498506, -0.185804, 2.901222, -0.681262], 0.0, 600),
        ([-0.17803, 0.408937, 0.110834, -2.498506, -0.185804, 2.901222, -0.681262], 0.0, 250),
        ([-0.181387, 0.402459, 0.117103, -2.488082, -0.180549, 2.884089, -0.684425], 0.0, 150),
        ([-0.181387, 0.402459, 0.117103, -2.488082, -0.180549, 2.884089, -0.684425], 0.0, 250),
        ([-0.181603, 0.402243, 0.117271, -2.487663, -0.180384, 2.883421, -0.684659], 0.0, 150),
        ([-0.181603, 0.402243, 0.117271, -2.487663, -0.180384, 2.883421, -0.684659], 0.0, 250),
        ([-0.170357, 0.438171, 0.103492, -2.477464, -0.19171, 2.909473, -0.675465], 0.0, 400),
        ([-0.170357, 0.438171, 0.103492, -2.477464, -0.19171, 2.909473, -0.675465], 0.0, 250),
        ([-0.170357, 0.438171, 0.103492, -2.477464, -0.19171, 2.909473, -0.675465], 0.0, 150),
        ([-0.170357, 0.438171, 0.103492, -2.477464, -0.19171, 2.909473, -0.675465], 0.0, 250),
        ([-0.17033, 0.438252, 0.103574, -2.477073, -0.191638, 2.909156, -0.675451], 0.0, 150),
        ([-0.17033, 0.438252, 0.103574, -2.477073, -0.191638, 2.909156, -0.675451], 0.0, 250),
        ([-0.17033, 0.438252, 0.103574, -2.477073, -0.191638, 2.909156, -0.675451], 0.0238, 300),
        ([-0.201368, 0.347851, 0.141118, -2.501426, -0.163378, 2.842343, -0.697936], 0.0238, 300),
        ([-0.194915, 0.359054, 0.133628, -2.511705, -0.171635, 2.863945, -0.689932], 0.0238, 400),
        ([-0.167019, 0.450895, 0.098233, -2.485691, -0.2053, 2.930389, -0.663086], 0.0238, 300),
        ([-0.167019, 0.450895, 0.098233, -2.485691, -0.2053, 2.930389, -0.663086], 0.0, 300),
        ([-0.224086, 0.299448, 0.16712, -2.524723, -0.154165, 2.816678, -0.703479], 0.0, 500),
        ([-0.224086, 0.299448, 0.16712, -2.524723, -0.154165, 2.816678, -0.703479], 0.0, 500),
    ),
}


def probe(label):
    steps = [*PROBES[label], (PROBES[label][-1][0], PROBES[label][-1][1], PROBE_SETTLE)]
    head = f'\n[[arm_probes]]\nname = "{label}"\ntarget_body = "{PROBE_PLANS[label][0]}"\n'
    return head + "".join(f'[[arm_probes.steps]]\njoint_targets = [{", ".join(f"{v:.6f}" for v in q)}]\ngripper_width_m = {width:g}\nticks = {ticks}\n'
                          for q, width, ticks in steps)


def manifest():
    names = [name for name, *_ in LOOSE]
    quoted = ", ".join(f'"{n}"' for n in names)
    geoms_ = [f"{name}_{s}" for name in names for s, *_ in geoms(kind_of(name))]
    kinds = ", ".join(f'{k} = [{nx}, {ny}, {h}]' for k, (nx, ny, h) in KINDS.items())
    return f'''name = "panda_small_bricks"
scene = "scene.xml"
camera = "fixed"
graspable_bodies = [{quoted}]
object_bodies = [{quoted}]
object_geoms = [{", ".join(f'"{g}"' for g in geoms_)}]

[correspondence]
{chr(10).join(f'{n} = "{n}"' for n in names)}

# Private scoring geometry for src/sim2sim/bricks.py (generated by experiments/validation/bricks-scenes.py): the baseplate's
# world geoms (name prefix), stud (0, 0) at its top surface (world m), the stud pitch, each kind's studs along its long side,
# across it and its height (m, without studs), and each loose brick's kind.
[bricks]
baseplate_prefix = "baseplate_"
origin = [{", ".join(f"{v:.6f}" for v in origin())}]
studs = {BASE_STUDS}
pitch = {PITCH}
stud_height = {STUD_H}
kinds = {{ {kinds} }}
bricks = {{ {", ".join(f'{n} = "{kind_of(n)}"' for n in names)} }}
''' + "".join(probe(label) for label in PROBES)


def outputs():
    level = Path("environments/panda_small/bricks")
    return {level / "scene.xml": scene(), level / "manifest.toml": manifest()}


if __name__ == "__main__":
    for target, text in outputs().items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print("wrote", target)
