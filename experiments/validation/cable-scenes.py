"""Write the cable-tangle levels (2026-11-24; docs/level-designs/cable-tangle-20261124.md), point grasp:
environments/cable_knot_single (C1: one open 1.6 m cable tied in an overhand knot and crumpled into a ball) and
environments/cable_tangle_pair (C2: a 1.0 m open cable with the same knot crumpled together with a 0.6 m closed loop of the
identical cable, not linked with it). Both show exactly two free ends; same material, colour, diameter and ball size.

Cable model: a chain of capsule segments (SEG long, Ø 2·RADIUS), each child joined to its parent by three hinges about
orthonormal axes with equal stiffness EI/SEG and damping C/SEG (an isotropic bend-and-twist joint), so the cable's bending
stiffness is EI (N m²) and its bending damping C (N m² s, moment per curvature rate). The loop's last segment end is joined to
its first segment start by a site connect. The tangle is the compiled initial state: every body sits at its settled pose with
all hinges at zero (no keyframe), and each joint's springref rotates it back to straight, so the cable's rest shape is
straight. Hinges rather than ball joints because a ball joint's spring rest is its authored pose, which would give the
cable an elastic memory of the tangle. The generator ties the knot (an opened trefoil with its tails wound on spheres), lays
the loop below it and tangles it first, then tangles everything inside a private confining sphere with seeded random stirring
(gravity off), releases it onto the table, settles it, then rebuilds the scene at the settled poses until the rebuilt scene
stays at rest. Deterministic; needs MuJoCo physics, so run it on a Slurm test node:
PYTHONPATH=src python experiments/validation/cable-scenes.py

Chosen (2026-11-26): EI 1e-5 N m² (= GJ), friction 2.0 on a 0.4 table, elliptic cones (impratio 100), stirring seed 1 of the
seed sweep (Slurm 63753133): C1 14.5 x 13.9 x 4.4 cm, C2 8.5 x 9.1 x 5.8 cm, both creep < 1 mm in 1 s; C2's loop passes the
traceability criterion over the check's 97 views (mean visible 0.42, longest contiguous visible run 20 of 36 against the user's
60% limit of 2026-11-27, no whole-path view). Both levels are turned about the vertical so their free ends face the camera."""
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

SEG = 1 / 60                # m segment length (joint spacing): 96 / 60 / 36 segments for 1.6 / 1.0 / 0.6 m
RADIUS = .004               # m capsule radius: Ø 8 mm, graspable from a close movable-camera view
LINEAR_DENSITY = .06        # kg/m, a Ø 8 mm rubber-sheathed cable: 1.6 m weighs 96 g
EI = 1e-5                   # N m² bending stiffness: bending length (EI / (λ g))^(1/3) = 2.6 cm, a soft rope-like cable that stays heaped
C = 5e-7                    # N m² s bending damping (Kelvin-Voigt time C / EI = 0.05 s)
MU, TABLE_MU = 2., .4       # sliding friction (soft silicone rubber): the table's is lower, so the cable's governs every contact
SOLREF = ".004 1"           # stiff rubber contact (time constant 2 timesteps): strands pressed together sink < 1 mm, not ~4 mm
CONE, IMPRATIO, NOSLIP = "elliptic", 100, 0 # elliptic cone, high frictional impedance ratio: far less creep than pyramidal
RGBA = ".42 .45 .50 1"      # one matte blue-grey for every piece
TOP = .40                   # table top z (as the cloth levels)
BALL, LOOP_BALL = .035, .025 # m radii of the private spheres confining the tangle and, first, the loop
CENTER = np.array([0., 0., TOP + BALL])  # their centre: the tangle forms resting on the table
FORM_GRAVITY = 0            # 1: gravity acts while the tangle forms (the cable is pressed onto the loop from above)
KNOT_LENGTH = .40           # m of cable in the loose initial overhand knot (opened trefoil)
KNOT_GAP = .3               # trefoil parameter removed at the cut, so the two cut ends are clear of each other
KNOT_LIFT = .25             # m the initial knot sits above CENTER (its tails' spheres clear the loop)
TAIL_SPHERES = (.08, .11)   # m radii of the spheres the two tails are initially wound on (clear of the knot and of each other)
SPIRAL_PITCH = .03          # m between turns of a tail's spiral
END_FREE = .10              # m at each free end never confined or stirred, so both ends stick out of the tangle
LOOP_CENTRE = CENTER        # the initial flat loop, tangled first in the core, below the knot's tails (not threaded)
PULL, CORE = .1, .03        # N confining force per segment outside its sphere; the loop's pull to the core is linear inside CORE m
LOOP_CORE = 1               # the loop's pull to the core while everything is stirred, as a multiple of PULL (keeps it inside the heap)
STIR, STIR_PERIOD = .5, .2  # seeded random force per segment (fraction of PULL), redrawn every STIR_PERIOD s: strands interweave
DRAG_SPEED = .3             # m/s terminal speed of a pulled segment (drag PULL / DRAG_SPEED), slow enough never to tunnel
SEED = 1                    # stirring seed: the best traceability margin and rest of the 2026-11-25 seed sweep (Slurm 63753133)
PHASES = (("loop", 2.0), ("all", 8.0), ("release", 1.0), ("settle", 15.0))  # (stage, seconds); C1 skips the loop stage
REST_SPEED = 2e-4           # m/s: settled when no segment moves faster (2e-3 stopped while the heap still sagged ~1 mm/s)
DRIFT = 1e-3                # m: a rebuilt scene is at rest when no segment moves more than this in REBUILD_SECONDS
REBUILD_SECONDS, REBUILDS = 1., 6
EYE, TARGET, FOVY = np.array([0., -.42, .78]), np.array([0., 0., TOP + .02]), 50
LOOP_LENGTH = .6            # m C2's closed loop; its open cable is the rest of C1's 1.6 m
LEVELS = {"cable_knot_single": (("cable", 1.6, False),), "cable_tangle_pair": (("cable", 1.6 - LOOP_LENGTH, False), ("loop", LOOP_LENGTH, True))}
ROOT = Path(__file__).resolve().parents[2] / "environments"


def fmt(values, digits=9):
    return " ".join(f"{float(x):.{digits}f}" for x in values)


def rotation(a, b):
    """Minimal rotation matrix taking unit a to unit b."""
    v, c = np.cross(a, b), float(a @ b)
    assert c > -.9, "polyline turns back on itself"
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def chain(points):
    """First segment start and twist-free (parallel-transported) frames, x along the segment, of the exact-SEG chain that
    follows a polyline of len(points) - 1 segments from its first point."""
    d = np.diff(points, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    y = np.cross([0, 0, 1.], d[0]) if abs(d[0, 2]) < .9 else np.cross([0, 1., 0], d[0])
    y /= np.linalg.norm(y)
    frames = [np.column_stack([d[0], y, np.cross(d[0], y)])]
    for a, b in zip(d[:-1], d[1:]):
        frames.append(rotation(a, b) @ frames[-1])
    return points[0].copy(), np.array(frames)


def resample(polyline, count):
    """count + 1 points equally spaced by arc length along a polyline."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))])
    t = np.linspace(0, s[-1], count + 1)
    return np.column_stack([np.interp(t, s, polyline[:, k]) for k in range(3)])


def trefoil(t):
    return np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], -1)


def tail(end, radius, length, sense):
    """A tail from a cut end of the knot (relative to the knot centre): radially out to a sphere of the given radius, then a
    spherical spiral at SPIRAL_PITCH (turning about z, climbing for sense +1, descending for -1) until it is length long."""
    direction = end / np.linalg.norm(end)
    radial = end + np.linspace(0, radius - np.linalg.norm(end), 50)[:, None] * direction
    turns = np.linspace(0, 4 * np.pi, 20001)
    azimuth = np.arctan2(direction[1], direction[0]) + sense * turns
    latitude = np.arcsin(direction[2]) + sense * SPIRAL_PITCH / radius * turns / (2 * np.pi)
    spiral = radius * np.column_stack([np.cos(latitude) * np.cos(azimuth), np.cos(latitude) * np.sin(azimuth), np.sin(latitude)])
    path = np.vstack([radial, spiral[1:]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    assert s[-1] > length, "spiral too short"
    return path[s <= length]


def initial(length):
    """Open cable of the given length: the overhand knot (a trefoil cut at its lobe tip (0, -3s, 0)) KNOT_LIFT above CENTER,
    its two tails wound on concentric spheres (TAIL_SPHERES) around it, one climbing, one descending."""
    arc = trefoil(np.linspace(np.pi + KNOT_GAP, 3 * np.pi - KNOT_GAP, 4001))
    arc *= KNOT_LENGTH / np.linalg.norm(np.diff(arc, axis=0), axis=1).sum()
    rest = (length - KNOT_LENGTH) / 2
    polyline = np.vstack([tail(arc[0], TAIL_SPHERES[0], rest, 1)[::-1], arc, tail(arc[-1], TAIL_SPHERES[1], rest, -1)])
    return chain(resample(polyline + CENTER + [0, 0, KNOT_LIFT], round(length / SEG)))


def initial_loop(length):
    """Closed loop: a horizontal regular polygon of side SEG at LOOP_CENTRE (its first point repeated at the end)."""
    n = round(length / SEG)
    angles = 2 * np.pi * np.arange(n + 1) / n
    return chain(LOOP_CENTRE + SEG / (2 * np.sin(np.pi / n)) * np.column_stack([np.cos(angles), np.sin(angles), 0 * angles]))


def joint_axes(q):
    """Hinge axes (u, v, w) and springrefs that return relative rotation q (child in parent frame) to straight (identity):
    u is q's rotation axis with springref -angle, v and w complete an orthonormal basis with springref 0."""
    vector = np.zeros(3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, q.ravel())
    mujoco.mju_quat2Vel(vector, quat, 1)
    angle = float(np.linalg.norm(vector))
    u = vector / angle if angle > 1e-12 else np.array([0, 1., 0])
    e = np.eye(3)[np.argmin(np.abs(u))]
    v = e - (e @ u) * u
    v /= np.linalg.norm(v)
    return (u, v, np.cross(u, v)), (-angle, 0., 0.)


def quaternion(matrix):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(matrix).ravel())
    return quat


def scene(name, pieces):
    """MJCF text with every piece's segments at the given world frames: pieces = [(prefix, closed, frames)], the first
    segment at start position frames[0] (a (position, rotations) pair)."""
    mass = LINEAR_DENSITY * SEG
    total = sum(len(rotations) for _, _, (_, rotations) in pieces) * SEG
    lines = [f'<mujoco model="{name}">',
             f'  <!-- Researcher-only. Cable level "{name}" (experiments/validation/cable-scenes.py): '
             + ", ".join(f"{prefix} {len(rotations) * SEG:.2f} m {'closed loop' if closed else 'open'}" for prefix, closed, (_, rotations) in pieces)
             + f"; {total:.2f} m in all. Segment {SEG:.6f} m, diameter {2 * RADIUS} m, {LINEAR_DENSITY} kg/m, bending stiffness EI {EI} N m^2, "
             f"bending damping {C} N m^2 s, friction {MU} (table {TABLE_MU}). -->",
             '  <compiler angle="radian" autolimits="true"/>',
             f'  <option timestep="0.002" cone="{CONE}" impratio="{IMPRATIO}" noslip_iterations="{NOSLIP}"/>',
             '  <visual><map znear="0.01" zfar="12"/></visual>',
             f'  <asset><material name="cable" rgba="{RGBA}" specular="0" shininess="0" reflectance="0"/></asset>',
             '  <default>',
             '    <default class="cable">',
             f'      <geom type="capsule" fromto="0 0 0 {SEG:.9f} 0 0" size="{RADIUS}" mass="{mass:.9f}" material="cable" friction="{MU} 0.005 0.0001" solref="{SOLREF}"/>',
             f'      <joint type="hinge" stiffness="{EI / SEG:.9f}" damping="{C / SEG:.9f}"/>',
             '    </default>',
             '  </default>',
             '  <worldbody>',
             '    <light name="key" directional="true" pos="-2 -3 4" dir="1 1 -2" diffuse=".85 .82 .76"/>',
             '    <light name="fill" directional="true" pos="2 1 3" dir="-1 -1 -2" diffuse=".3 .36 .45" castshadow="false"/>']
    forward = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    lines += [f'    <camera name="fixed" pos="{fmt(EYE, 3)}" xyaxes="{fmt([*right, *np.cross(right, forward)])}" fovy="{FOVY}"/>',
              '    <geom name="ground" type="plane" size="3 3 .1" rgba=".70 .72 .73 1"/>',
              f'    <geom name="table" type="box" pos="0 0 {TOP - .025}" size="0.36 0.36 .025" rgba=".62 .55 .47 1" friction="{TABLE_MU} 0.005 0.0001"/>']
    contact = []
    for prefix, closed, (start, rotations) in pieces:
        depth = 2
        for i, frame in enumerate(rotations):
            indent = "  " * depth
            if i == 0:
                lines.append(f'{indent}<body name="{prefix}_s0" childclass="cable" pos="{fmt(start)}" quat="{fmt(quaternion(frame))}">'
                             '<freejoint/>')
            else:
                axes, refs = joint_axes(rotations[i - 1].T @ frame)
                lines.append(f'{indent}<body name="{prefix}_s{i}" pos="{SEG:.9f} 0 0" quat="{fmt(quaternion(rotations[i - 1].T @ frame))}">'
                             + "".join(f'<joint axis="{fmt(a)}" springref="{r:.9f}"/>' for a, r in zip(axes, refs)))
            lines.append(f'{indent}  <geom name="{prefix}_g{i}"/>')
            if closed and i == 0:
                lines.append(f'{indent}  <site name="{prefix}_head" pos="0 0 0"/>')
            if closed and i == len(rotations) - 1:
                lines.append(f'{indent}  <site name="{prefix}_tail" pos="{SEG:.9f} 0 0"/>')
            depth += 1
        lines += ["  " * d + "</body>" for d in range(depth - 1, 1, -1)]
        if closed:
            contact.append((prefix, len(rotations) - 1))
    lines.append('  </worldbody>')
    if contact:
        lines += ['  <contact>'] + [f'    <exclude body1="{p}_s{last}" body2="{p}_s0"/>' for p, last in contact] + ['  </contact>',
                  '  <equality>'] + [f'    <connect name="{p}_closure" site1="{p}_tail" site2="{p}_head"/>' for p, _ in contact] + ['  </equality>']
    lines.append('</mujoco>')
    return "\n".join(lines) + "\n"


def bodies(model, pieces):
    return [[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_s{i}") for i in range(len(rotations))]
            for prefix, _, (_, rotations) in pieces]


def state(model, data, pieces):
    """The pieces at the current poses of their segment bodies."""
    return [(prefix, closed, (data.xpos[ids[0]].copy(), data.xmat[ids].reshape(-1, 3, 3).copy()))
            for (prefix, closed, _), ids in zip(pieces, bodies(model, pieces))]


def settle(name, pieces, log):
    """Crumple, drop and settle the pieces; returns their settled state and diagnostics."""
    from scipy.spatial import cKDTree
    samples = np.concatenate([start + SEG * np.cumsum(np.vstack([np.zeros(3), r[:-1, :, 0]]), axis=0)[:, None] + np.linspace(0, SEG, 5)[:, None] * r[:, None, :, 0]
                              for _, _, (start, r) in pieces]).reshape(-1, 3)
    segment = np.concatenate([[(k, i) for i in range(len(r)) for _ in range(5)] for k, (_, _, (_, r)) in enumerate(pieces)])
    def apart(k, gap):  # segments along one piece (around a closed one)
        return min(gap, len(pieces[k][2][1]) - gap) if pieces[k][1] else gap
    close = [(a, b) for a, b in cKDTree(samples).query_pairs(2.5 * RADIUS)
             if segment[a][0] != segment[b][0] or apart(segment[a][0], abs(segment[a][1] - segment[b][1])) > 2]
    assert not close, f"{name}: initial strands closer than {2.5 * RADIUS} m"
    model = mujoco.MjModel.from_xml_string(scene(name, pieces))
    data = mujoco.MjData(model)
    ids = bodies(model, pieces)
    everything = np.concatenate(ids)
    rng = np.random.default_rng(SEED)
    gravity = model.opt.gravity.copy()
    pulled =np.concatenate([[closed or END_FREE <= SEG * (i + .5) <= len(group) * SEG - END_FREE for i in range(len(group))]
                             for (_, closed, _), group in zip(pieces, ids)])
    loop = np.concatenate([[closed] * len(group) for (_, closed, _), group in zip(pieces, ids)])
    drag, dt = PULL / DRAG_SPEED, model.opt.timestep
    mujoco.mj_forward(model, data)
    previous = data.xipos[everything].copy()
    deepest, started, report = 0., time.time(), {}
    for stage, seconds in PHASES:
        if stage == "loop" and not loop.any():
            continue
        steps = round(seconds / dt)
        model.opt.gravity[:] = gravity if stage in ("release", "settle") or FORM_GRAVITY else 0
        for step in range(steps):
            com = data.xipos[everything]
            velocity = (com - previous) / dt
            previous = com.copy()
            force = np.zeros((len(everything), 3))
            if stage != "settle":
                if step % round(STIR_PERIOD / dt) == 0:
                    stir = rng.normal(size=(len(everything), 3))
                    stir *= STIR * PULL / np.linalg.norm(stir, axis=1)[:, None]
                active = loop if stage == "loop" else pulled
                offset = com - CENTER
                distance = np.linalg.norm(offset, axis=1)[:, None]
                confine = -PULL * offset / distance * (distance > (LOOP_BALL if stage == "loop" else BALL))
                core = -LOOP_CORE * PULL * offset / np.maximum(distance, CORE) * (loop[:, None] & (stage == "all"))  # loop biased to the core
                fade = 1 - step / steps if stage == "release" else 1
                hold = -model.body_mass[everything][:, None] * model.opt.gravity * (~loop[:, None] & (stage == "loop"))  # cable waits
                force = fade * (active[:, None] * (confine + core + stir) - drag * velocity) + hold
            data.xfrc_applied[everything, :3] = force
            mujoco.mj_step(model, data)
            pairs = data.contact.geom[:data.ncon]  # cable-cable contacts between segments not next-but-one along a chain
            strands = np.flatnonzero(model.geom_bodyid[pairs].all(1) & (np.abs(pairs[:, 0] - pairs[:, 1]) > 2))
            if len(strands) and data.contact.dist[strands].min() < deepest:
                worst = strands[int(np.argmin(data.contact.dist[strands]))]
                deepest = float(data.contact.dist[worst])
                pair = [model.geom(int(g)).name for g in data.contact.geom[worst]]
                assert deepest > -RADIUS, f"{name}: {stage} step {step}: contact {pair} {deepest:.4f} m deep: strands may have crossed"
            if stage == "settle" and step % 50 == 49 and np.abs(velocity).max() < REST_SPEED:
                break
        core = data.xipos[everything[pulled]]
        report[stage] = {"seconds": round((step + 1) * dt, 3), "max_speed_m_s": float(np.linalg.norm(velocity, axis=1).max()),
                         "ball_extent_m": (core.max(0) - core.min(0) + 2 * RADIUS).round(4).tolist()}
        log(f"{name}: {stage} {report[stage]} contacts {data.ncon} wall {time.time() - started:.1f} s")
    data.xfrc_applied[:] = 0
    report.update(deepest_contact_m=deepest, step_ms=1000 * (time.time() - started) / max(1, data.time / dt))
    return state(model, data, pieces), report


def rebuild(name, pieces, log, draft=False):
    """Rebuild the scene at the given poses until it stays at rest by itself (DRIFT over REBUILD_SECONDS); a draft takes the
    last rebuild as it is."""
    for attempt in range(REBUILDS):
        text = scene(name, pieces)
        model = mujoco.MjModel.from_xml_string(text)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        everything = np.concatenate(bodies(model, pieces))
        start = data.xpos[everything].copy()
        for _ in range(round(REBUILD_SECONDS / model.opt.timestep)):
            mujoco.mj_step(model, data)
        drift = float(np.linalg.norm(data.xpos[everything] - start, axis=1).max())
        log(f"{name}: rebuild {attempt} drift {drift * 1000:.3f} mm")
        if drift < DRIFT:
            return text, {"rebuilds": attempt + 1, "drift_m": drift}
        pieces = state(model, data, pieces)
    assert draft, f"{name}: the rebuilt scene keeps moving ({drift:.4f} m)"
    return text, {"rebuilds": REBUILDS, "drift_m": drift}


def manifest(name, pieces):
    prefix, _, (_, rotations) = pieces[0]  # the knotted open cable
    probes = "".join(f'\n[[probes]]\nname = "lift_end_{side}"\nbody = "{body}"\nlocal_point = [{SEG / 2:.9f}, 0, 0]\n'
                     'displacement = [0, 0, 0.2]\nticks = 400\n'
                     for body, side in ((f"{prefix}_s0", "a"), (f"{prefix}_s{len(rotations) - 1}", "b")))
    return (f'name = "{name}"\nscene = "scene.xml"\ncamera = "fixed"\n'
            "# graspable_bodies: automatic, every cable segment\n\n"
            "# Private cable answer metric (src/sim2sim/cable.py): pieces by segment body-name prefix; truth comes from the scene.\n"
            f"[cable]\npieces = [{', '.join(f'{chr(34)}{p}{chr(34)}' for p, _, _ in pieces)}]\n\n"
            "# dynamics probes (scene submissions): lift each free end of the knotted cable by 0.2 m.\n" + probes)


def face_camera(name, pieces):
    """The pieces turned rigidly about the vertical axis through CENTER by the smallest multiple of 15 degrees at which both
    free ends of the open cable are in plain sight of the fixed camera (rays to three points along each end segment hit it
    first), and that angle. The table top is flat and the tangle far from its edges, so the turn changes no contact."""
    for yaw in range(0, 360, 15):
        turn = np.array([[np.cos(np.deg2rad(yaw)), -np.sin(np.deg2rad(yaw)), 0], [np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw)), 0], [0, 0, 1]])
        turned = [(prefix, closed, (CENTER + turn @ (start - CENTER), turn @ rotations)) for prefix, closed, (start, rotations) in pieces] \
            if yaw else pieces  # no turn: the exact settled state (the rebuilds are chaotic in its last bits)
        model = mujoco.MjModel.from_xml_string(scene(name, turned))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "fixed")
        ends = bodies(model, turned)[0][::len(turned[0][2][1]) - 1]
        geom = np.array([-1], np.int32)
        seen = [mujoco.mj_ray(model, data, data.cam_xpos[cam], (point - data.cam_xpos[cam]) / np.linalg.norm(point - data.cam_xpos[cam]),
                              None, 1, -1, geom) > 0 and model.geom_bodyid[geom[0]] == body
                for body in ends for point in data.xpos[body] + np.outer([.25, .5, .75], data.xmat[body].reshape(3, 3)[:, 0] * SEG)]
        if all(seen):
            return turned, yaw
    raise AssertionError(f"{name}: no turn shows both free ends to the fixed camera")


def outputs(log=lambda text: None, levels=LEVELS, draft=False):
    """{path: text} of the levels' scene.xml and manifest.toml (runs the settling physics). A draft skips the rest checks."""
    result = {}
    for name in levels:
        pieces = [(prefix, closed, initial_loop(length) if closed else initial(length)) for prefix, length, closed in LEVELS[name]]
        settled, report = settle(name, pieces, log)  # rest is asserted on the rebuilt scene (DRIFT)
        settled, report["yaw_deg"] = face_camera(name, settled)
        text, rest = rebuild(name, settled, log, draft)
        log(f"{name}: {report} {rest}")
        result[ROOT / name / "scene.xml"] = text
        result[ROOT / name / "manifest.toml"] = manifest(name, pieces)
    return result


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(LEVELS)
    for path, text in outputs(lambda text: print(text, flush=True), names, "--draft" in sys.argv).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print("wrote", path, flush=True)
    sys.exit(0)
