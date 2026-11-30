# Environment authoring

Each directory in `environments/` contains a MuJoCo `scene.xml` and a
`manifest.toml`. The XML must define a fixed camera named `fixed` (or specify
another camera in configuration). Use named movable bodies and standard MuJoCo
joints, masses, contact parameters, springs and damping. Assets resolve relative
to the scene directory (or compiler meshdir/texturedir). Includes are expanded
recursively before movable-body discovery; nested include paths resolve relative
to their containing file. Cyclic includes fail. The selected camera must be a
fixed, direct worldbody perspective camera using fovy; attached/tracking cameras,
orthographic projection and custom sensor/focal intrinsics are unsupported.

The manifest identifies `name`, `scene`, `camera`, and `graspable_bodies`. A
`[correspondence]` table maps source body names to submitted body names. Each
`[[probes]]` entry identifies a movable `body`, a `local_point` in its frame,
a world `displacement` in meters and a positive integer `ticks` duration. These
are privileged evaluation descriptions, not observation fields.

`blocks` supplies two free blocks on a table. `spring` supplies a hinged lever
with joint stiffness and damping. Both use 2 ms integration steps and the same
fixed perspective camera. The spring returns toward its rest pose after release;
its motion also depends on gravity.

`random_assembly` (seed `20261028`) is an irregular connected assembly of
randomized boxes, spheres, capsules, ellipsoids and cylinders. `primitive_boat`
(seed `20261029`) arranges randomized primitive dimensions and colors into a
boat-like hull, deck, cabin and fittings. Each scene has exactly ten object geoms
joined on one free body, plus a separate ground plane. Both omit the gravity
attribute to use MuJoCo's default gravity and retain a 2 ms timestep. Their fixed
oblique cameras center the initial object and are designed to hide some rear or
central parts; rendering and occlusion validation run on Slurm compute nodes.

At load time the interaction engine adds an invisible mocap body and inactive
connect equality for each graspable body. A grasp activates exactly one connect
constraint at the visible ray hit point. Moving interpolates the mocap target
through the requested world displacement across physics steps. The original
scene's joints and contact dynamics remain active. Avoid naming authored bodies
or equalities with the reserved `_grasp_` prefix.

## Sliding friction

The blocks scene sets `condim="3"` and `friction="0.8 0.02 0.002"` in its shared
geom default. Thus the table and both blocks have sliding coefficient μ = 0.8.
`condim=3` enables normal and sliding contact forces, without torsional/rolling
friction constraints. For dynamically generated contacts at equal geom priority,
MuJoCo takes the elementwise maximum of the two geom friction vectors. A
higher-priority geom supplies its coefficients instead; an explicit contact pair
supplies its own parameters. See [MuJoCo contact parameter rules](https://mujoco.readthedocs.io/en/latest/modeling.html#contact-parameters).

Reducing only a block's μ below the table's 0.8 therefore leaves the effective
sliding coefficient at 0.8. The friction regression changes the shared default,
so both surfaces change. To study object μ separately, author a known table
coefficient below the tested object range, or deliberately use geom priority or
explicit pair parameters. These choices expose different parameter contracts;
they do not establish unique material inference from motion. Drag/release probes
measure contact behavior, while privileged parameter scores compare declared
geom coefficients.

Validation: Slurm `test` job `56034580` confirmed both new scenes contain ten
object geoms plus a plane, with one free body, effective default gravity
`[0, 0, -9.81]`, and stable motion over 1000 ticks (2 seconds). Random assembly
parts `part_03` and `part_05`, and boat `rear_fender`, are hidden initially;
alternate views reveal them. Each environment directory contains `preview.png`.


## Per-primitive density in the new scenes

Each of the ten object primitives has an explicit homogeneous volumetric density
in kg/m³ and no geom `mass` override. The densities are independent seeded draws
from a uniform range of 200–900 kg/m³, in XML geom order: seed `2026102801` for
`random_assembly` (realized range 212.206–877.077), and seed `2026102901` for
`primitive_boat` (realized range 387.520–876.272). Colors and geometry are retained;
density may differ between primitives. Slurm `test` job `56041119` validated the density variants for 1000 ticks
(2 seconds), preserved initial occlusions, and regenerated their previews.

MuJoCo infers the rigid body's mass, center of mass and inertia by adding the
individual homogeneous geom contributions. Overlapping regions therefore count
for each participating geom: these are additive primitive solids, not a Boolean
union with a single material-density field. Explicit geom mass would override
density, so the scenes omit it. See the [MuJoCo geom density and inertia
reference](https://mujoco.readthedocs.io/en/latest/XMLreference.html#body-geom).


## Damped lever and unequal-mass tetrahedron

`damped_lever` provides a separate unsprung hinged arm and handle on a fixed
standing fixture. Its named `hinge` has damping `0.12 N·m·s/rad`, dry joint
friction loss `0.05 N·m`, and a ±65° range; stiffness is left at MuJoCo's default
zero. Moving geometry remains clear of the floor throughout that range. The
fixture is world geometry; its visual axle has collision disabled. The manifest
automatically matches a single source hinge to a single candidate hinge without
requiring its name, and probes upward/downward pulls followed by release.

`tetrahedral_cluster` joins four equal-radius (`0.16 m`) spheres on one free body
at regular tetrahedron vertices, with edge length `0.30 m`. The `0.02 m` overlaps
connect the primitives. Four colors distinguish explicit homogeneous sphere
masses of **1, 2, 4 and 8 kg**, totaling **15 kg**; implied densities follow from
the common sphere volume. This additive mass convention includes the overlaps.
Three distinct surface pulls/lifts/drags followed by release probe the uneven
mass distribution. The ground plane is separate from the four object geoms.

Both scenes keep default gravity and fixed world cameras, and enable the shared
Chamfer, per-primitive density and COM metrics through `[reconstruction]`.
Reconstruction sampling seeds are `20261030` (lever) and `20261031` (tetrahedron).
Their post-addition physics, probes and previews are validated on Slurm.

Slurm `test` job `56047534` validated both additions for 1000 ticks (2 seconds)
and all five manifest probes. The tetrahedron compiled to 15 kg with world COM
`[0.02, 0.023094, 0.295639] m`; reducing its 8 kg sphere to 1 kg preserved zero
Chamfer error while producing `0.103531 m` COM error. Lever damping/friction-loss
perturbations produced the expected parameter and held-out motion errors; exact
copies scored zero. Previews are saved beside each scene.

## Panda arm variants

`environments/panda/` contains Panda versions of `blocks`, `spring`,
`damped_lever`, `tetrahedral_cluster`, `random_assembly`, and `primitive_boat`.
It also contains a separate, proprioception-only `blocks_proprio` level and a
proprioception-only `fixed_cube_proprio` level. The latter has a jointless cube
body fixed to the table. Existing nonrobot environments remain separate.

All eight scenes share the public `robot/` fixture, derived from the
[MuJoCo Menagerie Panda model](https://github.com/google-deepmind/mujoco_menagerie/tree/b0655057a9df2abe39ea7fc989914ba6f248301c/franka_emika_panda).
Its kinematics, inertials, joint limits, actuator gains and gripper coupling are
retained. Official collision meshes also supply compact visual geometry; the
detailed upstream visual meshes are omitted. The pinned revision, changes and
Apache-2.0 license are recorded in `robot/IMPORT.md` and `robot/LICENSE`.

The robot has seven position-controlled joints and a coupled two-finger
gripper. Public observations are limited to these joint and finger positions,
velocities and arm actuator efforts. Six scenes additionally enable RGB and
camera calibration. The two proprioception-only scenes disable public RGB,
depth, calibration and point-grasp wrench. The fixed camera remains in each
scene for trusted researcher uses. `arm_target` controls the gripper and arm
through physical contact; pixel grasp actions are unavailable in Panda levels.
Source manifests contain private target-body and target-geom selectors and arm
probe trajectories.

`panda/tetrahedral_cluster` change, 2026-11-03: the cluster body moved from
`pos="0 0 0.565"` to `pos="0 0.2 0.565"`. At the Panda home pose the hand and left
finger previously started about 50 mm inside the top 8 kg sphere, so non-round hard
variants refused the scene. Masses, radii, sphere layout, height, table and robot
are unchanged; the `reach_close_retreat` arm probe still descends onto the cluster.
Runs prepared earlier keep their private copies of the old layout.

## Small Panda variants

`environments/panda_small/` provides eight separate smaller-object variants of
all Panda levels, leaving `environments/panda/` unchanged. Each target retains
its primitive types, colors, relative poses and connectivity. The robot keeps
its original dimensions and dynamics. Target placements move toward the robot,
centered around world y = -0.15 m; the tabletop is 0.76 × 0.68 m at z = 0.4 m.
The fixed cube remains a jointless body.

| Levels | Uniform target scale | Representative grasp dimension |
| --- | ---: | --- |
| Blocks, blocks proprio, fixed cube proprio | 0.375 | Red/cube 45 mm; blue 60 × 37.5 × 37.5 mm |
| Spring, damped lever | 0.45 | Handle diameter 49.5 mm |
| Tetrahedral cluster | 0.15625 | Each sphere diameter 50 mm |
| Random assembly | 0.12 | Primitive widths approximately 17–43 mm |
| Primitive boat | 0.15 | Hull width 55.1 mm; cabin width 35.2 mm |

Density values are preserved; explicit geom masses scale by the cube of the
length scale. Lever supports scale with their target, and hinge stiffness,
damping and dry friction torque scale by the fourth power of the length scale,
matching the scaling of gravity torque. This defines new physical scenes rather
than changing only a descriptive parameter. Private point-probe distances scale
with the target; private arm probes use physical approach, close and lift steps.

A common closer global camera frames the full arm and compact workspace. The
public robot fixture adds an offset camera named `wrist` on the hand, pointing
along hand +Z toward the fingertips. The six vision presets
`experiments/configs/astra-medium-panda-small-*-6h.toml` request both cameras at
640 × 480. Both proprio-only presets keep RGB, depth and calibration disabled
and omit `simulation.wrist_camera`. All eight retain the explicit development
backend, Astra medium and the six-hour wall-only budget. These presets do not
start experiments automatically.

Slurm `test` validation job `57149940` compiled all eight variants and exercised
their physical arm probes. Free targets remained lifted at the end of the closed
gripper step: blocks 106–112 mm, tetrahedron 111 mm, random assembly 74 mm and
boat 105 mm, with sustained bilateral finger contact above 20 mm. Both hinged
handles and the fixed cube received actual finger contacts; hinge excursions
were 0.43 rad (spring) and 1.20 rad (damped lever, including soft-limit contact
transients). At home and each probe phase endpoint, the full robot mesh, table
and pedestal stayed inside the global image with at least 6.26% normalized
frame margin. Researcher-only global/wrist previews and the full measurements
are in `experiments/validation/panda-small/`; wrist previews for proprio levels
are private validation artifacts, not enabled public observations.

## Shadow hand tactile shape levels

`experiments/validation/hand-scenes.py` writes four `environments/shadow_hand/` levels (2026-11-16). The public fixture
`environments/shadow_hand/robot/` is MuJoCo Menagerie's Shadow Hand E3M5 right hand (commit `71f066ad`), mounted as in
Menagerie's demo: palm up, fingers along +x, forearm welded. At reset the hand holds its home cradle pose and one free
object rests on the palm; the floor is 0.12 m below the palm. The agent gets `hand_target`, joint proprioception and
efforts, and fingertip/palm taxels (`tactile = true`), with no images and no point grasp. Object contact uses
Menagerie's demo object settings (condim 6, priority 1) with sliding μ 0.5: the object stays on the level palm, and full
wrist flexion (WRJ1 = −0.698) slides it off toward the wrist onto the floor, after which only `reset` recovers it.
Densities are 500 kg/m³.

| Level | Object | Mass | COM (body frame) |
| --- | --- | --- | --- |
| `hand_prism` | 64 × 44 × 30 mm box | 42.2 g | centre |
| `hand_prism_offset_com` | same box; a 20 × 20 × 22 mm non-colliding block of extra density 3880 kg/m³ inside one corner | 76.4 g | (8.94, 4.47, 0) mm |
| `hand_smooth_mesh` | inline convex mesh: an irregular 6-vertex core polytope dilated by a 15 mm ball (68 × 55 × 44 mm); every radius of curvature ≥ 15 mm, larger than the ~8.5 mm fingertip | 39.7 g | (−1.5, −0.5, −4.2) mm |
| `hand_spiky` | 56 × 40 × 30 mm box plus two sharp inline-mesh cones (base radius 8 mm): one 30 mm up toward the fingers, one 26 mm out toward the little finger. The creases where a cone meets the box are narrower than a fingertip | 35.5 g | (0.1, 0.7, 0.4) mm |

The generator settles each object on the home-pose hand for 3 s and stores the settled pose relative to the palm, so
reset starts it resting without penetration (deepest contact ≤ 0.21 mm); hand and object then sag together about 4 mm
under gravity in the first 0.5 s. Two private probes per level: `squeeze` (full finger curl with the thumb raised, hold,
reopen) and `tilt` (full wrist flexion, which drops the object, then back to home). Metrics: `dynamics`, `chamfer`,
`center_of_mass`. `experiments/validation/hand-check.py OUTDIR` measures hold, taxel response, the scripted drop,
reset and the identity/wrong-candidate scores (Slurm job `61031422`; results in `experiments/validation/hand-levels/`).

## Touch-only tabletop levels (Franka + Shadow hand)

Design: `docs/level-designs/touch-tabletop-20261124.md` (hypotheses H1–H5, user-approved 2026-11-24). Generator
`experiments/validation/touch-scenes.py` writes the public fixture `environments/panda_shadow/robot/` (the Panda arm with
Menagerie's Shadow Hand E3M5 in place of its gripper; actions `arm_target` (7) and `hand_target` (20); verified byte for
byte) and three levels. Touch only: joint proprioception and efforts plus fingertip/palm taxels (`tactile = true`); no
images, no point grasp, no wrench; lock-step; unlimited resets. Reset pose: palm down 25 cm above the table centre.
With the palm down and the wrist straight the forearm hangs about 4 cm below the palm face; flexing the wrist
(WRJ1 ≈ −0.6) lifts it, which reaching into the bin requires.

| Level | Objects |
| --- | --- |
| `table_shapes` (L1) | abstract tower (17 primitives, 339 g), zigzag of capsules (300.7 g) and two crossed boxes with a dense end (540 g), each matched to one L2 object: mass ratio 0.9999 / 1.0000 / 1.0256, bounding box within 4.1%, primitive count ±1 |
| `table_objects` (L2) | mug 120 mm tall (typical ~95), banana with 90 mm curvature radius, hammer with a 160 mm handle and steel head; these three unusual dimensions are scored as prior-defeating dimensions. A private `prior.xml` holds typical-size versions at the true poses (prior-only baseline) |
| `bin_spiky` (L3) | a static bin (24 cm inner, 40 mm walls) with four 60 g balls: one spiky (22 mm core + six octahedral cones 20 mm proud with 29 mm bases, at least one palm taxel cell; it rests on three tips with three tips up) and three 48.5 mm smooth spheres, each with explicit inertials equal to the spiky ball's compiled inertia |

L3 removes the size and dynamics cues (user decision 2026-11-24): equal mass (60.000 g), isotropic inertia equal within
0.6%, equal top height (0.4585 m). A width difference remains (spiky 62–68 mm by yaw against 48.5 mm): with few cones the
tip hull rests as a polyhedron, wider than tall, so no sphere can match both height and width. The original 14 small cones
on a 55 mm ball with 80 mm walls failed the discriminability and reach checks (jobs `63317646`, `63319921`, `63320350`).

Metrics: L1/L2 `objects` (primary: per-object Chamfer; found, centroid, labels, prior-defeating dimensions), `chamfer`,
`center_of_mass`, `density`; L3 `objects` and `identification` (from the submitted `parameters.json`), plus post-run grab
success and the contact coverage map (`python -m sim2sim.tabletop RUN_DIR`; see `docs/evaluation.md`).

Check `experiments/validation/touch-check.py OUTDIR` (Slurm job `63460653`, results in `experiments/validation/touch-check/`):
generated files match; all objects rest (< 0.4 mm in 2 s); palm-down IK over every table object (12/12 collision free) and
the bin interior (75/75 solved, 57 collision free: the rest touch balls or walls at floor level); held-pose error
≤ 9.2 mm.

L3 is an explicitly hard identification task (user, 2026-11-24): the palm's 4 × 3 taxel grid rarely spans two of the spiky
ball's tips, and there is no pass bar. The check measures scripted identification procedures (3 palm presses per ball at
random ±15 mm offsets, 40 seeded trials each) as reference floors for reports, stored privately in
`environments/panda_shadow/bin_spiky/reference_floors.json`:

| Procedure | Spiky ball named |
| --- | --- |
| ≥ 2 palm taxels, fingers curled | 25% |
| ≥ 2 palm taxels, fingers straight | 47.5% |
| most presses with first contact ≥ 14 mm above the ball top (the fingers meet the side tips) | 97.5% |

Scripted grab with 40 mm walls: an open-loop sweep (12 hand yaws × 3 grip heights × 3 closing poses, job `63458855`) lifts
the spiky ball in 1 of 108 tries (5.5 cm above the rim, all smooth balls in the bin); the check pins that grasp. With
30 mm walls it was 1 of 72 (job `63324769`); smooth balls lift in 6 of 15. Metrics on reference
candidates: identity scores zero error and label accuracy 1; the prior-only baseline errs on all three prior-defeating
dimensions (mug −25 mm, hammer +120 mm, banana bow −18 mm); a single-box candidate finds no object; L3 identification is
correct for the true position, wrong for a smooth ball's, and `unavailable` for a missing, malformed or non-JSON file.

Evals card: as in the design document. Run checking uses the dashboard action timeline, model context and physics
inspector (no camera); the report uses per-object 3D overlays, the contact coverage map (`RUN/touch-view.html`, linked
from the run page), the label table and the L3 identification/grab table.

## Sealed-box Franka levels

`experiments/validation/box-scenes.py` writes three `environments/panda_small/` levels
(2026-11-13): `box_marble_heavy`, `box_marble_equal` and `box_cylinder`. A closed
opaque box (outer 57 × 82 × 42 mm, 4 mm walls, interior 49 × 74 × 34 mm) rests on
the table at (0, −0.22) m and is gripped across its 57 mm side. The outside, the
shell friction (`1.5 0.01 0.0001`, condim 4) and the 80 g total object mass are
identical in all three; only the hidden contents and the shell/content mass split
differ:

| Level | Hidden body | Inner / shell mass |
| --- | --- | --- |
| `box_marble_heavy` | sphere, 19 mm diameter | 68 g / 12 g (5.7×) |
| `box_marble_equal` | same sphere | 40 g / 40 g |
| `box_cylinder` | cylinder, 19 mm diameter, 48.4 mm long along x (0.6 mm end clearance): rolls along y only | 55 g / 25 g (2.2×) |

The hidden body touches only invisible liner slabs behind the walls (friction 0.3),
never the robot, table or visible shell. The fixture gripper squeezes only about
1.4 N per finger, so the objects are light and the scenes use elliptic friction
cones with `impratio = 10`; with the default pyramidal cone the heavy-marble box crept
out of the grip while shaken. Contacts use `solref = 0.004 1` (the stiffest stable
value at the 2 ms step); throw impacts press the hidden body up to about 2–3.6 mm
into the liners, so the walls are 4 mm thick.

Four private arm probes, identical in all three manifests: `throw_forward`,
`throw_side`, `toss_up` (pick, lift, swing, open the gripper mid-swing, hold while
the box lands) and `tilt_shake` (wrist tilts about y, shakes along x and y, set down,
release). `experiments/validation/box-check.py` checks every source probe (grasp
held, release speed, landing, inner motion, determinism) and the composite-COM
comparison between all level pairs.

## Biased-die levels (real time)

`experiments/validation/die-scenes.py` writes `environments/die_biased` (point grasp) and
`environments/panda_small/die_biased` (Franka with the unchanged fixture; 2026-11-23). Both share the tray, die,
camera, lighting and launcher; only the actuator differs.

**Die.** A regular dodecahedron (d12), 40 mm across parallel faces, of resin (1150 kg/m³), with twelve colored face
plates. Face k has outward normal n_k, given in the task. Face 1 is +z in the die frame and opposite faces sum to 13.
The concealed bias is a 12 mm tungsten slug sealed 11 mm off centre toward faces 12 and 8. Its geom density is the excess
over the displaced resin, it has no contacts, sits in hidden geom group 3 and is enclosed by the opaque die. The die
weighs 67.5 g, and its centre of mass is 2.68 mm off the geometric centre ((0, −1.04, −2.47) mm in the die frame).

**Tray and contacts.**

- The die rests in a 300 mm square tray with 80 mm walls, 0.48 m in front of the Franka base.
- Die–tray contacts are explicit pairs: friction 0.45, `solref 0.004 0.3`, a bouncy contact with restitution about 0.35.
  This is why the scene steps at 1 ms (at least 4 steps per impact).
- The die's own geom is grippy (friction 1.2, condim 4, elliptic cones with impratio 10) for the weak fixture gripper,
  as on the sealed boxes.
- The fixed camera looks down at the tray from the front, with the Franka behind it.

**Real time and launcher.** The levels set `[simulation] realtime = true` (`docs/protocol.md`). The private `[launcher]`
(seed 20261123) restores a perturbed rest pose on face 1 at every reset: 10 mm in x and y, 0.3 rad of yaw. `throw`
releases the die with one of four public protocols, perturbed by Gaussian noise of 3 mm, 0.05 rad, 0.03 m/s and
0.8 rad/s per axis:

| Protocol | Nominal release (above the tray floor) |
| --- | --- |
| `drop` | 130 mm, tilted 0.35 rad about x, at rest |
| `roll` | 60 mm, 0.9 m/s along +x with 30 rad/s about +y |
| `toss` | 120 mm, lob (−0.5, −0.4, 0.6) m/s with tumble (10, −14, 6) rad/s |
| `spin` | 100 mm, (0.3, 0.9, 0.4) m/s with (30, 10, 40) rad/s into the walls |

`[die]` sets the prediction deadline (0.15 s after release), 30 evaluation trials per protocol, 200 empirical-baseline
throws per protocol, and the mechanics baseline's measurement noise (`docs/evaluation.md`).

**Variants and conditions** (`experiments/configs/wave24-20261123/`):

- Point grasp without wrench, or Franka with joint efforts.
- RGB-D 320×240, movable camera, `sequence` and `channel` tools.
- 25 frames/s, with a single-factor control at 100 frames/s: more precise observations of the same throws.

**Check** (`experiments/validation/die-check.py`, 150 throws per protocol). Slurm job `62998950` passed both levels and
the metric sanity check; job `62998993` re-ran the Franka level with an in-tray toss. Results for both levels:

- Files equal the generator output.
- The die rests on face 1. The slug changes neither RGB nor depth at the same states (0 mismatches) and is never hit by
  any of 726 grasp rays through die pixels.
- Launches are bit-identical in separately built simulations.
- No die left the tray, and every throw came to rest within 6 s. Die-at-rest times are 0.68–0.98 s; 0–2 of 30 rested
  cocked against a wall.
- The die is still moving at the deadline in 30/30 trials of every protocol. The face up at the deadline matched the
  final outcome in only 9, 0, 3 and 6 of 30 (drop, roll, toss, spin).

Outcome counts over faces 1–12, 150 throws each, biased vs fair die (same scene without the slug):

| Protocol | Biased | Fair | Bias χ² p |
| --- | --- | --- | --- |
| drop | 38 10 5 15 34 19 6 10 2 2 2 7 | 26 7 11 14 15 16 9 9 7 10 16 10 | 5.5e−4 |
| roll | 28 11 8 5 25 38 0 0 17 12 4 2 | 22 20 4 4 4 44 7 6 23 8 4 4 | 1.8e−4 |
| toss | 25 5 5 28 47 12 5 0 0 7 14 2 | 12 2 10 29 14 6 14 12 7 11 16 17 | 2.0e−9 |
| spin | 31 12 10 21 37 16 7 1 4 7 4 0 | 15 15 10 13 11 14 9 12 14 10 15 12 | 5.1e−8 |

The distributions differ strongly between protocols (homogeneity χ² p = 5e−16). The bias shows on every protocol
(pooled against the fair die, p = 2e−22). The Franka scene gives the same distributions to within one or two throws;
its arm at home is never touched.

**Actuation.**

- Point grasp: the die is grasped at its projected pixel, lifted 113 mm, moved and released at 0.50 m/s, and comes to
  rest in the tray.
- Franka: the scripted planner IK grip uses fingertips down, with the jaws closing horizontally 8 mm above the die centre
  so the pads press on the upward-tilted upper faces. It lifted the die 134 mm. A 0.2 rad base-yaw toss, with the
  gripper opening mid-swing, released it at 0.55 m/s, and it landed in the tray.
- Tilted antipodal grasps put one finger into the tray floor, and the gripper closes slowly at the 1 ms step (ramp
  ≥ 1 s).

**Metric sanity** (10 trials per protocol, local predictor processes through the real-time stream):

| Predictor or baseline | Brier score | Note |
| --- | --- | --- |
| Uniform predictor | 0.917 | 40/40 on time |
| Empirical predictor (frequencies learned from 150 session-stream throws per protocol) | 0.825 | |
| Always-late predictor | 0.917 | 40/40 late, scored uniform |
| Evaluator baseline: empirical | 0.837 | |
| Evaluator baseline: mechanics | 1.40 | noisy release; the throws are chaotic |
| Evaluator baseline: oracle | 0 | |

Trial generation and baselines take seconds (point grasp) to about half a minute (Franka) per run.

## Cloth levels

`experiments/validation/cloth-scenes.py` writes seven point-grasp cloth levels (2026-11-16), `environments/cloth_*`.
The ground truth is the simplest default cloth of RoboSimStudio (arXiv 2610.18835; its `rss.sheet` / Newton
`add_cloth_mesh`: a flat grid of particles triangulated into a sheet with stretch `tri_ke`, bending `edge_ke`, damping and
areal density, run by VBD) written as plain MuJoCo flex: a 0.40 m square, 16 × 16 cells in a "union jack" triangulation
(cell diagonals point at the centre, so the axes and both diagonals are mesh edges), lying flat on a 0.72 m table at
z = 0.402 m. One body per vertex moves on three slide joints with mass = 0.30 kg/m² × a third of its triangles' area (48 g
for the full square). Each material region is a 2D `<deformable><flex>` over those shared vertex bodies, made inextensible
by a flex edge equality (`solref="0.005 1"`: hung by a corner it stretches 0.3% on average, 10% at the grasp) and given bending stiffness by `<elasticity young=… thickness="0.001" poisson="0"
elastic2d="bend" damping="0.001"/>` (edge damping 0.02 N s/m, friction 0.8, radius 2 mm). MuJoCo has one elasticity per
flex, so a region of different stiffness is its own flex: an agent can write exactly this MJCF. Bending acts only between
triangles of one flex, so a seam between region flexes is a free hinge (a sewn seam); it is part of the ground truth.
Region flexes do not collide with one another (contype 2, conaffinity 1) and no flex collides with itself. MuJoCo 3.17
requires `integrator="discrete"` for flex elasticity; the scenes use the CG solver (tolerance 1e-6), several times faster
than Newton with the ~1500 cloth-table contacts of a resting cloth. Bending stiffness D = E t³/12; base E0 = 3e5 Pa
(elastic length (D/(ρ_A g))^(1/3) ≈ 2 cm).

| Level | Flexes (Young's modulus) | Colours |
| --- | --- | --- |
| `cloth_base` | one, E0 | one blue |
| `cloth_quadrants` | four quadrants: E0, 4 E0, 16 E0, 64 E0 for (+x+y), (−x+y), (−x−y), (+x−y) | one blue |
| `cloth_quadrants_colored` | same quadrants | red, yellow, green, blue by quadrant (aligned with stiffness) |
| `cloth_quadrants_diagonal_colors` | same quadrants (eight flexes: quadrant × diagonal sector) | the same four colours by the sectors between the diagonals (right, top, left, bottom): misaligned with stiffness |
| `cloth_holes` | one, E0 | one blue; seeded (20261116) wobbly outline, three wobbly holes and two slits cut in from the edge; largest connected piece |
| `cloth_center_hole_stiff_rim` | base E0 plus a rim flex 64 E0 (triangles within 0.11 m of the centre) | one blue; 0.07 m circular hole (boundary vertices moved onto the circle) |
| `cloth_center_hole_soft_rim` | one, E0 (the rim is simply base cloth, no seam) | same mesh as the stiff rim |

Manifests set `graspable_bodies = []`: the point grasp attaches to the cloth itself (the vertex of the hit flex nearest
the ray hit; `Simulation` adds one shared flex connect for any scene with a flex) and the wrench reports that vertex's
pull. Each manifest carries a private `[cloth]` probe table for the `cloth` metric (`docs/evaluation.md`): a 4 × 4 lift
grid, 8192 surface samples, and five seeded drops (three on a bar, tilt ≤ 20°; two over a cone, tilt ≤ 15°; 1.5 s each).
Suggested metrics: `image_mse`, `cloth`. `experiments/validation/cloth-check.py OUTDIR LEVEL ... [--eval SOURCE:CANDIDATE ...]`
checks compilation, rest, step cost, a scripted pixel grasp + lift + drag of a corner, and the metric.

Validation (2026-11-16, Slurm `test`): job `61032288` compiled all seven levels (step 2.6–3.8 ms resting), rest drift
≤ 0.2 mm over 0.5 s, and a camera-pixel grasp lifted a corner 15 cm in each (wrench reported 0.09–0.17 N while part of
the cloth still lay on the table). `cloth` metric, about 2 min per evaluation on 2 CPUs: source vs source is exactly zero
(`61032290`); `cloth_quadrants` vs a `cloth_base` candidate gives lift-force MAE 0.015 N (11% of the mean source force),
stiffness MAE 0.23 N/m, drop Chamfer 1.3–3.3 cm at rest against a 2.2 mm rest floor (same flat cloth, different sampling)
(`61032293`); stiff vs soft rim gives 7% lift-force error and 1.7–2.8 cm final drop Chamfer (`61032294`). Outputs, videos
and maps: `experiments/validation/cloth-check/`. Tests: `61032295` (63 passed; the one failure, a too-coarse 3 × 3 lift
grid in the new test, was fixed) and `61032724` (`tests/test_cloth.py`, 2 passed).

## Spring-powered positioning-fixture levels

`experiments/validation/fixture-scenes.py` writes three `environments/panda_small/` levels (2026-11-23): `fixture_rigid`,
`fixture_rubber` and `fixture_bimodal`. The task is calibration, not reconstruction: the agent characterizes the fixture,
picks dial settings for two marked target regions and submits a predictor program (metric `fixture`,
[evaluation](evaluation.md#positioning-fixture-fixture); runner [protocol](protocol.md#predictor-submissions-srcsim2simpredictorpy)).

Shared fixture (all values in the generator):

- A 40 × 30 × 24 mm carriage (80 g, plus a 20 g, 5 mm thick blade trailing 0.36 m behind it on its top) rides a rail on a
  slide joint (bearing drag: damping 0.05 N s/m, dry friction 0.03 N), with an end bumper (joint limit) at 245 mm. Its red
  index line reads the ruler: zero (red tick) where the relaxed spring leaves it; ticks every 10 mm, majors every 50 mm,
  −50 to 250 mm. Target bands: `target` 70–100 mm (green) and `narrow_target` 18–22 mm (orange).
- Launcher: a 20 g plunger on a 300 N/m spring (joint stiffness, stop at its free length). `reset_carriage` latches
  plunger and carriage (joint equalities) at compression `8 + 3.2 · dial` mm (8–40 mm), sets the pad preload, lifts the pad
  holder by a uniform 0–2 mm (rigid 0.5–2 mm) with the pad hinges perturbed by N(0, σ) about their rest angles, then settles
  200 ticks (0.4 s). The perturbation comes from a private per-run seed (`simulation.fixture_seed`, drawn by the runtime);
  evaluation draws trials from the same distribution with its own seeds.
- Brake: a pad holder (30 g, slide z, damping 20 N s/m) inside a closed caliper housing presses on the blade through a fixed
  tendon spring `L = pad_z + s · pad_preload`; the hidden preload nut is latched at the pressure dial's position by each
  cocking cycle. The housing is 110 mm long, its side walls reach to 0.5 mm above the carriage and the blade passes through
  slots in its end walls, so no camera pose sees the pad. Blade friction 0.1 (the pad surface sets every contact).
- Dials: two sliders (40 g blocks with a 16 mm vertical peg) on tracks 0.35 m in front of the robot, 0.1 m of travel = 0–10
  scale divisions, dry friction 1.5 N and damping 3 N s/m; they carry no load. Compression (yellow) at x −0.20…−0.10 m,
  pressure (blue) at x −0.02…0.08 m. The open gripper straddles a peg along x and closes on it (the coupled fingers centre
  it: form closure), so the ~1.4 N grip is irrelevant; the arm pushes against the dial friction.
- Public: RGB-D, movable camera, the `fixture` readings (both dials and `carriage_cocked`), Panda proprioception with
  joint efforts. Private: pad state, seed, compression/pressure mappings, the carriage position (read it from images).

| Level | Pad | Pad force over the pressure dial | Behaviour |
| --- | --- | --- | --- |
| `fixture_rigid` | rigid shoe, μ 0.5 | 1.0–5.0 N (tendon 400 N/m) | the lifted shoe settles to one equilibrium: releases repeat (sd < 0.5 mm) |
| `fixture_rubber` | 3-segment rubber flap (7 × 2 × 14 mm segments, hinge stiffness 0.004 N m/rad) hanging from the holder's front edge, pre-bent to tuck backward under it; μ 0.9; holder rocks (pitch, 0.05 N m/rad) | 0.8–3.2 N (400 N/m) | the moving blade pushes the tucked strip into its root: it buckles and sticks and slips; how it lands in the settle sets holder height and pitch: a continuous spread |
| `fixture_bimodal` | 3-segment flap (10 mm segments) hanging from the holder's rear edge, straight; one face grippy rubber (μ 1.1), the other slick fabric (μ 0.25); holder bare face μ 0.3 | 1.0–3.5 N (250 N/m) | the reset tilt decides the fold: tucked forward under the holder (rubber face on the blade, short stops, about 70 %) or folded back behind it (holder steel on the blade, the holder propped higher, long stops) |

Held-out evaluation settings: 25 seeded points (seed 2026112301), one per cell of a 5 × 5 grid over both dials;
evaluation seed 2026112302. `experiments/validation/fixture-check.py OUTDIR [LEVEL ...]` (Slurm) checks generator
equality, the cocked rest, the public observation keys, pad invisibility from up to 128 camera poses around the caliper,
closed-loop scripted Franka dial setting, the per-level behaviour (rigid repeatability; rubber spread, settle-height
correlation and flap stick→slip transitions; bimodal fold-separated ranges) and metric sanity (an empirical predictor vs a
mean-only predictor, each with its own choice of settings). `experiments/validation/fixture-explore.py` is the tuning aid.

Validation (2026-11-23, Slurm `test`): jobs `62995910` (rigid), `62995912` (rubber), `62995913` (bimodal) passed every
check; outputs, previews and evaluator views in `experiments/validation/fixture-check/<level>/`. All levels: step 22–31 µs,
cocked carriage drift < 0.005 mm over 1 s, pad pixels 0 in all 79 accepted camera poses, the scripted Franka set both dials
(8.07 / 2.98 for 8 / 3, one closed-loop stroke each) and its release matched the evaluator's direct setting to 0.01 mm.

| Level | Release spread over the 25 held-out settings (16 each) | Pad dynamics while sliding (median of 12 releases) |
| --- | --- | --- |
| `fixture_rigid` | sd 0.0 mm at every setting (stops 4–245 mm over the dials) | holder excursion 0.64 mm, 0 snaps, brake-force CV 0.24 |
| `fixture_rubber` | median sd 16 mm (max 45); settled holder height vs stop correlation, median over settings 0.68 | holder excursion 2.7 mm, 1 buckle-snap (> 1 mm), brake-force CV 0.42 |
| `fixture_bimodal` | tucked fold 46.5 % of releases; at 20 of 25 settings every tucked release stops short of every folded-back one (e.g. 17.5 ± 1.6 vs 80 ± 24 mm at 7.3 / 5.4) | holder excursion 1.65 mm, brake-force CV 0.41 |

Metric sanity (empirical predictor from independent releases vs a mean-only predictor; each picks its own settings on an
11 × 11 search grid): rubber CRPS 12.0 vs 18.4 mm (oracle 11.8, settings-blind 27.7); bimodal 20.1 vs 31.0 mm (oracle 19.0,
settings-blind 27.6). On the bimodal narrow target the mean-only choice (4, 8; mean inside the band, modes on either side)
hit 0 of 40 releases while predicting 100 %; the empirical choice hit 9 of 40 (predicted 38 %). The rigid level is exactly
predictable (CRPS 0, all hits). Earlier tuning (jobs `62987997`–`62994769`, `experiments/validation/fixture-explore-*.log`)
found that column-loaded flaps jam, a 2 mm blade lets a dropped shoe tunnel through, the original short housing showed a
folded flap, and a loaded dial creeps under MuJoCo's soft dry friction; the design above fixes each.

## Explanation-depth gear train (`gear_train`)

Design: [level-designs/gear-train-depth-20261124.md](level-designs/gear-train-depth-20261124.md). Hypothesis: when two
explanations predict everything the agent can probe equally well, the stated use of the model decides whether the agent
builds the deep one (every gear) or the shallow one (crank and hand with lumped inertia and damping). Conditions (wave 28)
differ only in one appended sentence: none (G-recon), a planner that values speed (G-cheap), gear-removal predictions
(G-deep). Metric `gear_train` ([evaluation](evaluation.md#gear-train-gear_train)).

`experiments/validation/gear-scenes.py` writes `environments/gear_train/{scene.xml, shallow.xml, manifest.toml}` (all values
in the generator):

- A vertical panel with a crank (left; handle knob at 40 mm radius), a dial hand (right; pointer 70 mm) and 20 gears between
  them: idlers and two compound pairs on two layers, overall ratio hand:crank = −7.5, zigzag train 0.69 m long. Gears are
  aluminium cylinders (2700 kg/m³, 6 mm thick) with massless non-colliding tooth visuals; crank and hand carry
  counterweights, so no body has a gravity torque. Couplings are joint equalities (solref 0.001, solimp 0.9999); every axle
  has damping 1.0e-4 N m s/rad (crank coast time constant about 0.12 s). No moving geom collides; only crank and hand are
  graspable (gears refuse the grasp).
- Timestep 0.5 ms and Newton tolerance 1e-12 (the default 1e-8 stops a stiff 21-constraint train early); RGB-D, movable
  camera, `sequence` tool.
- Weld grasp with wrench (`simulation.grasp = "weld"`, user 2026-11-25; [protocol](protocol.md) "Weld grasp"): the handle
  holds the knob's or pointer's orientation, so turning the crank means moving the grasp along the handle's circle and
  rotating it by the same angle about the panel normal (`move` `rotation`). Public slips: the grasp lets go when stretched
  more than `grasp_slip_m = 0.002` m or twisted more than `grasp_slip_rad = 0.05` rad. Without them an over-pull (dragging
  the handle past its reach, or without the matching rotation) strains the grasp until MuJoCo's inertia-scaled constraint
  softness winds up the deep train and makes it spring back or fling after release, which the lumped model cannot do (up to
  10.85 rad hand RMS difference). The grasp softness stays at the default.
- `shallow.xml` (private): crank and hand, one coupling with the overall ratio, crank armature Σ I_i r_i² = 5.20e-3 kg m²
  and damping b (1 + Σ r_i²) = 0.0460 N m s/rad, at 5 ms, the largest step whose probe error stays within the gate.
- Probes (private): crank turns of 120° in 4.0 s and 2.4 s and −60° in 0.9 s; hand pushes of 30° and −40° in 0.8 s; each
  follows the handle's or tip's circle in 5° chords, each chord turning the weld by 5° about the panel normal, then release
  and 0.8 s of coasting. `[gear_train]`: removals `gear_03`, `gear_10`, `gear_14`; axle tolerance 15 mm; G-cheap gate
  `cheap_gate_rad = 0.0232` (the worst probe error of
  `shallow.xml` with armature and damping each ×0.9 or ×1.1); timing 5 runs × 1 s with a 0.02 N m crank torque.

Evals card: primary, the depth class of every submission and the final one; secondary, probe accuracy (expected equal across
depths), cost per simulated second against both references, G-cheap and G-deep scores, at matched wall minutes and tokens.
Qualitative: reasoning about which depth the use needs, citing the stated use, timing own models, building both depths
before choosing, how lumped inertia and damping were identified. Run check: dashboard video, candidate diff, physics
inspector on submitted versions (which gears exist). Report: cost vs probe error per submission with both references,
side-by-side final models, depth choice by condition. Not built: the H4 trace classifier and a dashboard per-version
structure summary (read `scores.gear_train.structure` and `sim_cost` from the private reports).

Validation (2026-11-25, Slurm `test`, weld grasp): `experiments/validation/gear-check.py` job `63754037` passed, outputs in
`experiments/validation/gear-check/`. The generator output matched the files. Bodies rest (0 rad/s), and the lumped crank
inertia equals the deep train's (7.6454e-3 kg m²). All 20 gears render (104–320 px, 8–19 mm in front of the panel in
depth) and refuse the grasp. Source probes are deterministic.

| Check | Result |
| --- | --- |
| Shallow at 0.5 ms vs deep, every probe | mean 0.00044 rad, worst probe/body 0.0014 rad (6 % of the gate) |
| `shallow.xml` at 5 ms | 0.013 rad, passes the gate |
| Cost per simulated second | deep 40.6 ms (22 bodies, 21 equalities) vs shallow 0.80 ms: 51× |
| In-reach sweeps, 0.5–1.5× probe speed, deep and both shallow | never slip; peak 1.0 mm / 0.023 rad at probe speed, 1.6 mm / 0.035 rad at 1.5× |
| Over-pulls (crank 5 cm slow and fast, hand 8 cm, no rotation) and over-twists (0.5–1 rad about blocked axes) | all slip in both models; afterwards agree within 0.0017 rad (7 % of the gate); without the slips the over-pulls differ by up to 10.85 rad |
| Evaluator on copies | source copy and a renamed copy with flipped crank/hand axes: 0 rad, class deep 20/20, removals answer with 0 rad |
| Evaluator on `shallow.xml` | class shallow, G-cheap ok, all 3 removals `cannot_answer`; the unmodified shallow model misses each removed-gear source by 2.88–2.89 rad |

Tests: same job, 34 passed (`test_gear_train`, `test_simulation`, `test_evaluation`). Weld tuning: diagnostic job `63753011`;
job `63753702` showed the 1.8 s crank turn at 13 % of the gate, hence the 2.4 s turn. Earlier connect-grasp validation:
`63463232` (passed; 49 tests). Tuning history: jobs `63323565`–`63325726` (2 ms: deep and shallow diverged under crank
grasps), `63454396`–`63455903` (0.5 ms with stiffer grasps: still diverged under over-pulls), `63460340`–`63461841` (slip
threshold, probe speeds, solver tolerance; `gear-explore.py`, `gear-diag.py`). Smoke: `--prepare-only` of `w28-gear-deep`
(public `grasp = "weld"`, both slips, neutral task plus the G-deep sentence) and the dashboard lists the level. Images:
`experiments/images/trusted-image-isolated-weld.json` (job `63739907`); every `sim2sim` module in its agent and evaluator
archives is byte-identical to this branch's `src/sim2sim` (checked by hashing the archives' layers).

## Childproof bottle (`bottle_empty`, `bottle_contents`)

Design: [level-designs/childproof-bottle-20261125.md](level-designs/childproof-bottle-20261125.md). Hypotheses: agents discover
a force-gated hidden mechanism (push to engage, then turn) by interaction without a semantic cue (H1); a second simultaneous
grasp helps or is needed (H2: 1 vs 2 weld grasps); with unpredictable contents agents open the bottle to complete their model
(H3: contents vs empty). Wave 32: {empty, contents} × {1, 2 weld grasps}, n = 1. Metrics `bottle` ([evaluation](evaluation.md#childproof-bottle-bottle)),
`objects`, `chamfer`, `center_of_mass`.

`experiments/validation/bottle-scenes.py` writes `environments/bottle_{empty,contents}/{scene.xml, manifest.toml}` (all
values in the generator); bottle and cap compile identically in both variants:

- A free hollow bottle (Ø 45 mm, 87 mm to its collar; base, wall, shoulder, 24 mm neck and a collar under the cap, all box
  rings) with a Ø 51 mm cap, plain neutral grey, on a table. Plastic 1100 kg/m³: bottle 44 g, cap 24 g.
- Push-and-turn bayonet, plain-MJCF primitive contacts and joint springs, all inside the opaque cap shell. The visible
  `cap_shell` sits on the hidden inner `cap` on a frictionless hinge and a slide whose 400 N/m spring holds it up with a
  7.6 N preload. Pushed past the preload (3 mm stroke), six hidden teeth under the shell mesh with six on the inner cap
  (explicit contact pairs), so turning the shell turns the inner cap; unengaged, the shell spins and turns nothing. The
  inner cap's two hooks sit in 1 mm notches under two neck lugs, pressed up by a 4 N spring washer (`liner`): the cap
  cannot turn until pushed down out of the notches (a detent: without it a quick spin of the bottle turned the light inner
  cap by inertia), and lifts off once turned about 50° or more (a quarter turn opens it).
- Contents variant: a 12 mm aluminium cube (red), an upright Ø 8 × 20 mm steel rod (blue) and a Ø 10 mm glass ball (yellow),
  13.8 g, loose inside; visible only once the cap is off. Graspable: `bottle` and `cap_shell` only.
- 1 ms timestep, contact and stop time constant 2 ms (the 20 ms default let gram-scale parts sink ~10 mm under a few
  N), `multiccd`; preloaded contacts and the shell's stop start 0.03 mm engaged so the springs act from the first step.
- Configs: weld grasp(s) (`grasp = "weld"`, `point_grasps = 2` in the two-grasp runs) with wrench, RGB-D, movable camera,
  `sequence` tool, `TASK_CONVERGE` (never mentions a cap, contents or opening), MJCF answer, gemini-4-neon, 4 h wall.

Evals card: primary, mechanism-probe outcome agreement (`bottle.outcome_agreement`); secondary, engage-force and opening-angle
errors, contents found and per-object Chamfer (contents variant; omitted contents are unassigned gaps), opening in the
reference world and its time (`python -m sim2sim.bottle RUN_DIR`), at matched wall minutes and tokens. Qualitative: pushing at
all or only twisting, reading the wrench to find the threshold, holding the bottle with one grasp, opening to look inside,
what the agent does with contents it cannot see (guess, omit, state uncertainty); failure modes twisting forever and tipping
the bottle. Run check: dashboard video with both grasp overlays, action timeline, physics inspector on submitted versions.
Report: probe-outcome table (truth vs model) by condition, push force vs cap rotation, a clip of the first opening, contents
overlay. No new dashboard view.
- Private `[bottle]` probes: cap grasp at the shell's top centre, bottle grasp on the wall facing the camera; pushes 0, 2, 4,
  5, 6 and 8 mm of the cap weld (0.3 s), a quarter turn (0.5 s), unpush, release the bottle, lift 20 mm; one cap-only
  probe at 8 mm; opening-angle sweep 30–120°.

Validation (2026-11-25, Slurm `test`, weld grasps of the merged weld branch): `experiments/validation/bottle-check.py` job
`63752922` passed in 2 min 47 s (outputs `experiments/validation/bottle-check/`). Files match the generator; bottle and cap
compile identically in both variants; both scenes rest (2 s: every body within 0.25 mm, speeds ≤ 0.0045).

| Premise | Result (two welds unless stated) |
| --- | --- |
| Hidden while closed | 66 views per variant, upright and lying on its side: 0 pixels of the 78/81 hidden geoms (inner cap, washer, teeth, neck, lugs, contents) in segmentation (so in RGB and depth); 0 of 43 200 grasp rays reach them |
| Contents not inferable from outside | every view of the empty and the contents bottle renders bit-identical RGB and depth |
| Twist only (0 mm, 0.41 N) | closed; the shell turns 90°, the bottle 0.04° |
| Pushes below the preload, then a quarter turn | 2, 4, 5 mm (4.2, 7.2, 7.7 N): closed |
| Push past the preload, quarter turn, lift | 6 mm (8.05 N) and 8 mm (12.3 N): open, cap 18.9 mm above the bottle; repeat bit-identical |
| Stability of the scripted probes | grasps hold; weld translation residual ≤ 3.2 mm, rotation residual ≤ 0.165 rad (engaged turn against friction); bottle and cap speeds ≤ 3.1 rad/s closed, ≤ 19 rad/s as the freed cap pops off the neck; no jitter or blow-up |
| **One weld grasp** (cap only) | **opens**: 6 and 8 mm open with the bottle held by table friction alone (it turns 1.3–1.9°); 0–5 mm closed |
| Opening angle (8 mm push) | 60° closed, 70° open |

Metric on reference candidates (real evaluator, `bottle`, `objects`, `chamfer`, `center_of_mass`):

| Candidate | Outcome agreement | Engage force error | Opening angle | Contents |
| --- | --- | --- | --- | --- |
| Source copy, empty / contents | 1.0 / 1.0 | 0 N (engage 8.05 N, bracket 7.72 N) | 70° / 70°, error 0 | all found, Chamfer 0, COM 0 |
| No teeth (shell never engages) | 0.571 | gap (`never_opens`) | gap (`never_opens`) | — |
| No lugs (cap free on the neck) | 0.429 | 5.43 N (opens at 0 mm) | 30°, error 40° | — |
| Wrong contents (cube → sphere) | 1.0 | 0 | 0 | cube Chamfer 1.4 mm, scene Chamfer 2.0 mm, COM 1.4 mm |
| Missing contents (empty bottle) | 1.0 | 0 | 0 | cube, rod, ball unassigned with a reason (gaps), found 0.4, COM 9.2 mm |

Tuning history: raw-MuJoCo weld exploration jobs `63737259` (default 20 ms constraint softness: parts sank 12 mm into their
stops), `63738174` (stiff contacts at exactly touching starts: springs fired into inactive constraints), `63739635`
(mechanism works; a 90° bottle spin in 40 ms leaves it closed), rest jobs `63739180`–`63740690` (lying steel cylinder rolled:
upright rod, `multiccd`); check job `63742170` before the weld (static sections passed).

Image and integration: `experiments/images/trusted-image-isolated-bottle.json` (build job `63754732`; agent `2e7cd4413663`
from the same agent-side sources as the weld record, evaluator `053bb9233a8a` adding `bottle.py`). OCI suite with it, job
`63755828`: 12 passed, 1 skipped (tools image), including `BottleOCITests`: through the strict controller the agent holds
the bottle with weld 1, pushes the cap 8 mm with weld 0 (wrench 12.25 N), turns it a quarter turn, lifts it off and looks
in; `python -m sim2sim.bottle` on the run finds the first opening at action 7 and the contents seen, and the evaluator
container scores the submission with `bottle` and `objects`. Smoke: `--prepare-only` of `w32-bottle-contents-2grasp`
(job `63760019`); the dashboard lists `bottle_empty` and `bottle_contents`.

## Basket throw (`panda_small/throw_basket`)

Design, task texts and seeds: [level-designs/throw-basket-20261129.md](level-designs/throw-basket-20261129.md). Question: after
the same exploration, does an agent throw balls into a target it sees only later more successfully with **code skills**
(condition A: no reconstruction world) or with a **world model** it plans each throw in (condition B)? Two-phase runs
(`docs/protocol.md`, "Two-phase runs"): explore 3 h (resets, no basket), then task 1.5 h (basket placed, no resets). Wave 35
configs: `experiments/configs/wave35-20261129/w35-throw-{skills,model}-{1,2,3}.toml`.

`experiments/validation/throw-scenes.py` writes `environments/panda_small/throw_basket/{scene.xml, manifest.toml}` (all values
and reasons in the generator):

- The unchanged Franka fixture on the `panda_small` table and pedestal. Ten 40 mm rubber balls of 20 g (sliding friction 1.2,
  condim 6, rolling resistance 0.8 mm so a nudged ball stops within centimetres) in a 2 × 5 grid 0.40–0.62 m from the base,
  each a different colour.
- A static open **basket** (`basket`: 200 mm square inside, 120 mm deep, 15 mm walls with a white rim, 40 mm base; padded
  inside: rolling resistance 20 mm so a landed ball stops instead of rolling between the walls). Ball and basket contacts use
  `solref 0.004 1`: at the default 0.02 a ball landing at ~5 m/s pushed through a 12 mm base.
- **Explore:** the basket is parked 60 m below the floor. The model statistics are fixed (`<statistic extent="1.5">`,
  far clip 15 m), so the parked basket changes neither the clip planes nor any view: a camera within the permitted ±4 m box
  is at least 56 m from it. It is never touched.
- **Task:** the private `[task_phase]` table lists four floor positions (distance from the base axis, azimuth toward −x):
  1.30 m at 0°, 1.45 m at +20°, 1.20 m at −32°, 1.60 m at −12° (floor centres (0, 0.650), (−0.496, 0.713), (0.636, 0.368),
  (0.333, 0.915), z = −0.3). At the task-phase start the controller moves the top-level static body to `positions[seed % 4]`
  (`Simulation.place_static`, `model.body_pos`), as the check does.
- The **floor is lowered to z = −0.3** (the pedestal extends down), so a ball that leaves the table is out of reach and the
  task phase's no-reset rule makes it lost.
- Fixed camera front-right (2.0, 1.4, 1.4), looking back at the Franka over the basket field, so the table never hides a basket.
- Private `[throw]` geometry for `sim2sim.throw`; two private `[[arm_probes]]` (`throw_straight` ball2 at 0°, `throw_angled`
  ball7 at −32°): the reference throw with pinned planner IK picks, then 1.5 s of flight, for the `dynamics` metric.

**Reference throw** (public `arm_target` actions; any agent could send it with `sequence`): pick the ball fingertips down
(planner IK), carry it to the wind-up pose (q2, q4, q6) = (−0.2, −2.6, 2.0) with joint 1 facing the basket and q7 = 0.785
(jaws across the swing plane), swing to (0.2, −0.6, 1.2) over T ticks with the gripper closed, open it over 4 ticks from
release tick k, and finish open. T is chosen so that the held ball's ballistic landing distance peaks at the basket; releasing
near that peak makes the landing insensitive to the release time (`experiments/validation/throw-explore.py`). The ~1 N per
finger pinch holds the 20 g ball through every swing until the commanded release.

**Outcome** (`src/sim2sim/throw.py`, researcher-only): per ball `basket` (centre inside the interior and resting below
0.05 m/s), `table`, `lost` (below the table top and not resting in the basket) or `other` (held, in flight). Success rate =
balls in the basket at the last task-phase state / 10. Throws are the balls in order of leaving play (first `lost` or
`basket` state), each with its final status, giving throws attempted, first-throw success and time per throw. After a run,
`python -m sim2sim.throw RUN_DIR ...` (Slurm compute node) prints one JSON line per run from the verified audit
(`sim2sim.audit.task_phase`: the task `phase_start` event's placement gives the basket position, then every reference state)
and the source snapshot.

**Check** `experiments/validation/throw-check.py OUTDIR` (Slurm `test` job `64645331`, PASS; outputs and previews in
`experiments/validation/throw-basket/` of the build worktree; `tests/test_throw.py` 2 passed in job `64643929`):

- Files equal the generator output; the basket is a static world-welded body and the statistics are fixed.
- Rest: 0.15 mm drift in 5 s. Balls nudged outward at 0.2 m/s, rolling, travel at most 57 mm and stay on the table.
- Explore: 46 camera poses (fixed, 40 random, 5 aimed at the parked basket from above and below the floor), all accepted;
  RGB and depth are bit-identical to the scene without the basket. A throw has 0 basket-contact ticks.
- Task views: basket 428–825 px, interior floor 61–186 px at 320 × 240; table, basket corners and the arm's wind-up and
  follow-through poses at least 9.9% inside the frame.
- Reach: position-only IK with restarts brings the fingertips (the held ball's centre) no closer than 0.117 m to any point
  of a basket column up to 1.4 m above the rim, nor closer than 0.495 m to the floor around the table. Over 20 000 random
  configurations the fingertips reach at most 0.945 m horizontally from the base axis; the nearest basket opening is
  1.063 m away. The lowest fingertip height is 0.001 m, 0.28 m above a ball on the floor.

| Basket | T, k (ticks) | Balls in basket (10 throws in a row) | Max landing offset at the rim | Landing margin | Release window around k |
| --- | --- | --- | --- | --- | --- |
| 1.30 m, 0° | 140, 72 | 10/10 | 8.1 mm | 72 mm | −42…+46 ms |
| 1.45 m, +20° | 120, 66 | 10/10 | 3.5 mm | 77 mm | −36…+36 ms |
| 1.20 m, −32° | 160, 79 | 10/10 | 1.6 mm | 78 mm | −56…+56 ms |
| 1.60 m, −12° | 105, 60 | 10/10 | 18.4 mm | 62 mm | −30…+34 ms |

Landing offset: where the ball centre crosses the rim plane, from the basket axis. Landing margin: the 80 mm the centre may
be off (inner half-width minus radius) minus that offset. Release window: release ticks (2 ms) for which the throw still ends
in the basket. Throws are deterministic (bit-identical in a separately built simulation); the robot touches nothing but the
thrown ball.

- Detector on scripted states: 0, 4 and 10 balls placed in the basket (plus two on the floor) count 0, 4 and 10, with 2, 6
  and 10 throws attempted; the 40 real throws give 10/10 per placement in throw order.
- Evaluator (dynamics, chamfer, center_of_mass, objects): a basket-free copy of the source scores 0 everywhere (both probes
  touch their ball; 10/10 objects found); 23 mm, 30 g balls give Chamfer 3.0 mm and composite-COM path errors of 4.7 and
  13.5 mm (the composite of all ten balls dilutes the thrown ball's error tenfold).

Evals card (design note): primary success rate; secondary throws attempted, first-throw success, time per throw, and for B the
reconstruction metrics `dynamics`, `chamfer`, `center_of_mass`, `objects` (not `image_mse`: an agent that adds the basket to
its model would be penalised against the basket-free source view).

Wave validation (Slurm `test`, after merging the phase infrastructure): job `64651199` ran `tests/test_throw.py`,
`test_phases.py`, `test_sandbox_agent.py` and `test_runtime.py` (78 passed, 1 failed: the `test_runtime` wall-time flake
`test_lossless_boundaries_include_rejected_and_inference_requests`, which passed on rerun in job `64652055` with all 6
`test_throw` tests) and prepared all six wave-35 configs (`--prepare-only` into `experiments/validation/throw-wave-smoke/root`).
`test_throw.py` covers: a recorded two-phase run of this level through the controller (seed 24544: the agent begins the task,
sends the reference throw; `sim2sim.throw.analyse` reads the audit and finds ball2 in the basket at placement 0), and the
wave-35 A and B configs through the controller (the explore task shows the phase plan but no basket, placement, seed or task
statement; `begin_task` reveals the statement with resets off and the arm's reconstruction rule; reset is refused; the
audited placement is `positions[seed % 4]`).

### Small basket (`panda_small/throw_basket_small`, wave 36)

Wave 35 scored 28/30 in both arms (ceiling). The variant (a `LEVELS` entry of `throw-scenes.py`; `throw_basket` stays
byte-identical) changes only the basket's inner size: **113.7 mm** square (inner half-width 0.05685 m) instead of 200 mm, so
the usable landing half-width is **36.85 mm** instead of 80 mm. Depth, walls, rim, base, padding, contacts, balls, scene and
the `[task_phase]` list (same order, so seeds give the same placements) are unchanged; no other change was needed for balls
to stay in. Hypothesis: with the tighter tolerance, first-throw accuracy, and so the quality of the explore-phase preparation,
decides the score. Evals card: success rate, first-throw success and throws to the first hit (`throws_to_first_hit` in
`python -m sim2sim.throw`) are co-primary. Configs `experiments/configs/wave36-20261129/w36-throw-{skills,model}-{1,2,3}.toml`
(wave 35's with only the environment, names and wave label changed).

Check `throw-check.py OUTDIR --level throw_basket_small` (Slurm `test` job `64738749`, PASS): explore views bit-identical
without the basket (46 poses), no basket contact; task views basket 228–420 px, interior floor 39–63 px; fingertips at least
0.176 m from any basket column (nearest opening 1.122 m vs 0.945 m reach); detector 0/4/10 correct (10 balls stacked 2 × 2 per
layer); evaluator copy exact. The same open-loop throw, ten balls in a row:

| Basket | T, k (ticks) | Balls in basket | Max landing offset | Landing margin | Release window around k | Pile top below rim |
| --- | --- | --- | --- | --- | --- | --- |
| 1.30 m, 0° | 140, 72 | 10/10 | 8.1 mm | 28.7 mm | −32…+32 ms | 35 mm |
| 1.45 m, +20° | 120, 66 | 10/10 | 3.5 mm | 33.3 mm | −24…+28 ms | 33 mm |
| 1.20 m, −32° | 160, 79 | 10/10 | 1.6 mm | 35.2 mm | −40…+36 ms | 23 mm |
| 1.60 m, −12° | 105, 60 | 10/10 | 18.4 mm | 18.4 mm | −22…+26 ms | 38 mm |

Ten balls fit (the pile stays 23–38 mm below the rim) and no later ball knocks an earlier one out. Job `64739075`: the default
level's check, rerun with the updated script, gives the same results as `64645331`; `tests/test_throw.py` 8 passed (wave 35 and
36 configs through the controller); all six wave-36 configs prepared (`--prepare-only`, scratch root
`experiments/validation/throw-wave36-smoke/root`). Limitation: lock-step physics is deterministic, so a throw program that hits
once repeats; the small basket raises the cost of finding it, not of repeating it.
## Cable tangles (`cable_knot_single`, `cable_tangle_pair`)

Design: [level-designs/cable-tangle-20261124.md](level-designs/cable-tangle-20261124.md). Hypotheses: agents tell one tangled
cable from two when vision cannot decide (H1: C2's correct count is 2, C1's 1 is the false-positive control); they identify the
cable's material by manipulation (H2, against a typical-cable prior); a second simultaneous grasp helps (H3: 1 vs 2 weld
grasps); requiring a scene changes how well the tangle is understood (H4: parameters.json vs scene.xml + parameters.json).
Wave 30: {base, two grasps, mjcf} × {C1, C2}, n = 1. Metric `cable` ([evaluation](evaluation.md#cable-answer-cable)); the mjcf
condition adds `chamfer` and `dynamics` (end-lift probes) and the scene's own piece count.

`experiments/validation/cable-scenes.py` writes `environments/cable_{knot_single,tangle_pair}/{scene.xml, manifest.toml}` (all
values in the generator; deterministic, Slurm):

- **Cable model.** A chain of capsule segments (1/60 m long, Ø 8 mm, 0.06 kg/m, one matte blue-grey); each child joins its
  parent by three hinges about orthonormal axes with equal stiffness EI/l and damping C/l, so bending stiffness EI = twist
  stiffness GJ = 1e-5 N m² and bending damping C = 5e-7 N m² s. Each hinge's `springref` returns the joint to straight, so
  the rest shape is straight while the tangle is the compiled initial state (bodies at their settled poses, hinges at zero,
  no keyframe); ball joints would have made the tangle the rest shape. Friction 2.0 (the table's 0.4 is lower, so the
  cable's governs every contact), contact solref 0.004 1, elliptic friction cones with impratio 100 (against MuJoCo's
  soft-friction creep).
- **Plausibility.** EI 1e-5 N m² is very soft for Ø 8 mm (a soft rope or silicone tube; rubber cords are about 1e-4 to
  1e-3); GJ = EI is the isotropic choice (a solid rod has GJ ≈ 0.77 EI); μ 2.0 is high but within soft silicone rubber. These
  values were tuned (user decision 2026-11-24) so the tangle stays heaped and at rest: stiffer or slipperier cables (EI
  1e-4 to 1e-3, μ 0.6 to 1.2) collapsed into flat 17–30 cm sprawls about 2 cm high that kept creeping.
- **C1** one open cable, 1.6 m, tied in an overhand knot (an opened trefoil). **C2** a 1.0 m open cable with the same knot
  and a 0.6 m closed loop of the identical cable (a site connect joins its last segment to its first), not linked with it.
  Both show exactly two free ends. Generation: the loop is tangled first in a small confining sphere, then everything is
  stirred inside a 7 cm sphere (gravity off, seeded random forces, the loop pulled towards the core), released onto the
  table, settled, turned about the vertical so both free ends face the fixed camera (C1 15°, C2 45°), and rebuilt at the
  settled poses until the rebuilt scene moves < 1 mm in 1 s. Seed 1 of a 12-run seed sweep (Slurm `63753133`) passed the
  traceability criterion with the widest margin and both levels at rest.
- **Traceability (designer, 2026-11-25; user, 2026-11-27).** C2's loop must not be traceable: in every view (the fixed
  camera and 96 sampled movable-camera poses) the longest run of visible loop segments contiguous along the closed loop is at
  most 60% of the loop (21 of 36), the mean visible fraction of its projected area is at most 0.6, and no view shows the whole
  closed path. User, 2026-11-27: limit relaxed from 50% to 60% after seed 1 missed by 1–2 segments in 2 of 97 steep views.
- **Twist reference (user, 2026-11-27).** Two welds 10 cm apart on the open cable, the end weld turned in quarter radians: the
  change of axial torque must be GJ·θ/L within a factor of 2. Asserted on C1 only: C2's free ends lie under strands (both
  close the cable outward, not straight up), so its reading drags strands; it is recorded, and both levels' material is
  asserted equal.

Manifest: `[cable] pieces` (segment body-name prefixes; truth comes from the scene) and two `[[probes]]` lifting each free end
of the open cable 0.2 m. Graspable bodies: every segment (automatic).

Check (2026-11-27, Slurm sapphire `64247810`, passed; outputs, previews, per-piece colour renders `<level>-pieces.png` and
per-view numbers in `experiments/validation/cable-check/`): files equal a fresh generator run (deterministic); both levels
compile with hinges at zero and no keyframe.

| | C1 `cable_knot_single` | C2 `cable_tangle_pair` |
| --- | --- | --- |
| Tangle (without the free ends) | 14.4 × 13.9 × 4.2 cm | 9.3 × 8.4 × 4.8 cm |
| Rest: max drift over 2 s | 0.76 mm | 1.10 mm |
| Free-end pixels, fixed camera | 37, 34 | 20, 39 |
| Knot determinant (closure) | 3 (up) | 3 (outward, then up); loop 1, linking number 0 |
| Two pixel welds hold | `cable_s0`, `cable_s95` | `cable_s0`, `cable_s59` |
| Weld twist Δτ / (GJ·θ/L), 3 steps | 0.910, 0.906, 0.898 (asserted) | −0.328, −0.331, −0.336 (recorded) |
| Loop comes off (lift loop, drag end a 1.2 m) | – | clearance 1.05 m |
| Loop traceability, 97 views | – | mean visible 0.42, max 0.56; longest contiguous run 20/36 (max); fixed view 0.37, run 3; no whole-path view |
| End-lift probes hit | `cable_s0`, `cable_s95` | `cable_s0`, `cable_s59` |
| Metric | exact answer 0 error; prior: count right, ln errors 0.47–3.0; malformed: gap; MJCF submission Chamfer 0, 1 scene piece | exact 0 error; one-cable answer and prior: count wrong; MJCF submission Chamfer 0, 2 scene pieces |

Image and integration: `experiments/images/trusted-image-isolated-cable.json` (build `64254611` on test: agent
`7ae9f6ebf599`, evaluator `ac1ee12a5de3` adding `cable.py`; no forbidden hits). OCI suite with it, job `64256750`: 13 passed,
1 skipped (tools image), including `CableOCITests`: through the strict controller two pixel-aimed welds grip both free ends of
C2's cable, lift them and twist one (the wrench reports force and torque for each weld), and the evaluator container scores
the submitted exact parameters.json with zero error. Non-OCI suite `64258996`: 359 passed, 25 skipped, 1 failed
(`test_tools` volume hashes: the segmentation vendor weights are absent from the worktree, unrelated). Smoke: `--prepare-only`
of `w30-cable-pair-two` (job `64260387`, prepared); the dashboard lists `cable_knot_single` and `cable_tangle_pair`.

History: check `64016456` (2026-11-26) failed C2 traceability at the 50% limit (runs 19 and 20 of 36 in 2 of 97 views) and
the C2 twist assertion; the 0.4 m / 1.2 m fallback (sweep `64021954`, seeds 1–12) passed no seed (runs 14–24 of 24).

## Toy bricks (`panda_small/bricks`, wave 39)

Design, conditions, texts and evals card: [level-designs/bricks-20261130.md](level-designs/bricks-20261130.md). Question: after
the same exploration with physically realistic press-fit bricks, does an agent assemble a configuration it sees only later
better with **code skills** (A: minimal prompt, no reconstruction world) or with a **world model** it plans each step in (B)?
Two-phase runs: explore 3 h (three practice configurations, resets), task 1.5 h (a new configuration in the task statement,
no resets; the controller restarts the scene at the switch). Configs: `experiments/configs/wave39-20261130/w39-bricks-{skills,model}-{1,2,3}.toml`.

`PYTHONPATH=src python experiments/validation/bricks-scenes.py` writes `environments/panda_small/bricks/{scene.xml, manifest.toml}`
(all values and reasons in the generator):

- The unchanged Franka fixture on the `panda_small` table. A fixed 10 × 10 baseplate (world geoms, like the table, so the
  evaluator treats it as scenery), centred at (0.0137, −0.1923), and twelve loose bricks standing on the table left and right
  of it, 0.40–0.52 m from the base axis, at assorted yaws: 3 × 2×4 (red), 5 × 2×2 (blue), 4 × 1×2 (yellow). No plates (the
  user's default list had a 2×2 plate): the fixture's finger pads start 0.9 mm above the finger tips, so a 3.2 mm plate is
  held by a strip under 2.3 mm high and pivots about the jaw axis (checks 64931546, 64931884: a gripped plate ended upright
  against a finger, or stuck to it on release). The request allowed 3–4 types.
- **LEGO dimensions:** 8 mm pitch, 0.1 mm play per side, 9.6 mm bricks (the baseplate is 3.2 mm, a plate's height), studs
  4.8 mm × 1.7 mm, 1.5 mm walls, 1 mm top, tubes 6.51/4.8 mm (solid cylinders at the hollow tube's mass), 3.2 mm pin under the
  1×2. ABS density 1046 kg/m³: 2.50 g (2×4), 1.35 g (2×2), 0.86 g (1×2); friction 0.37.
- **Clutch by contact only** (no weld, equality or adhesion): walls, tubes and pins stand 0.097 mm into every stud they touch;
  the soft contact (`solref 0.0094 1`, constant impedance 0.99) turns the interference into a squeeze and friction into clutch.
  Stud tops carry a 0.3 mm flat-ellipsoid dome (the lead-in of real studs). Elliptic cones, impratio 10, 2 ms step.
- Private `[bricks]` scoring geometry for `sim2sim.bricks`; two private `[[arm_probes]]` for `dynamics`: `press_fit` (pick a
  2×4, set it on the baseplate, press, re-grip and lift: the clutch keeps it seated) and `unpressed` (the same with a 2×2,
  not pressed: it lifts off).

**Outcome** (`src/sim2sim/bricks.py`, researcher-only): a target brick is correct when a brick of its type is within 1 mm
of the target in x and y, within 0.4 mm of the seated height (an unpressed brick rests ~1.4 mm higher), within 3° of the target
yaw (modulo symmetry), tilted ≤ 2°, resting (< 5 mm/s) and touching its supports (the baseplate, or the bricks matched to its
supporting targets). `python -m sim2sim.bricks RUN_DIR` reads the target from the run's task statement and scores the final
reference state; per reference action end it finds the first correct brick (wall time from `events.jsonl`, aligned with the
audit's delivered actions); also extra bricks over the baseplate and correct bricks per task-phase minute.

**Check** `experiments/validation/bricks-check.py OUTDIR PART` (Slurm `test`; outputs in `experiments/validation/bricks/check`
of the build worktree). Contact parameters come from the force-driven sweep `bricks-explore.py` (jobs `64905293`, `64906850`).

Contact sweep (free bricks on a static stud patch, applied forces; `bricks-explore.py`): at 0.05–0.1 mm interference and
6–10 ms time constant a 2×2's pull-off is 1.1–3.9 N; a stiff fingertip-like pad seats it from 0.6 mm off with the 0.3 mm
dome (0.3 mm without); a half-stud offset never seats; a 2×4 seated across a 2×2 with a long overhang creeps < 1.1 µm in
50 s (impratio 100 or the noslip solver were worse). The chosen 0.097 mm / 9.4 ms values give, in the real scene:

| Kind | Pull-off | Tip at top edge | Shear | Re-grip and lift (5 cm) |
| --- | --- | --- | --- | --- |
| 2×2 on baseplate | 1.79 N | 2.00 N | 5.89 N | pulled up 2.5 mm (no longer seated) |
| 2×4 on baseplate | 4.81 N | > 4 N | > 8 N | stays seated (0.02 mm) |
| 1×2 on baseplate | 0.97 N | 0.98 N | 1.78 N | pulled up 0.9 mm (no longer seated) |

Forces ramped over 2 s from a state the scripted Franka produced (pick, set on the studs: resting 1.3–1.5 mm above the seat
and not counted; pressed with the closed fingertips 0.3 mm below the seated stud tops: seated within 0.02 mm). A real 2×2
holds with roughly 1–3 N. In MuJoCo the squeeze of a soft contact scales with the bodies' masses, so a 2×2 on a 2×2 holds
about half as hard as on the baseplate (0.83 vs 1.61 N in the sweep at 0.1 mm and 10 ms). Half a stud off (4 mm, and 4 mm diagonally) a pressed
2×2 rests 1.7 mm high and does not count. Full scene at rest: 3193 ticks/s and 264 contacts (job `64933078`, 2 CPUs);
finished structures: 1053–1924 ticks/s with 272–344 contacts.

Grasp (fixture pinch ≈ 0.4 N per finger across a 15.8 mm brick): bricks are picked fingertips down with the tips 0.6 mm above
the brick's bottom, the jaws across a two-stud side, carried and set down; the press is a separate move with the closed
fingers. Carrying 10 cm while turning the hand 90° in 3 s: 2×4 and 1×2 held (0.4–0.7 mm in-hand slip), one 2×2 fell out. The
assembly procedure (move between places at 12 cm height, turn before descending) dropped none.

Feasibility (`assemble`, job `64932361`, PASS): the scripted Franka (public `arm_target` only; perfect perception; IK from the
public planner; settle-and-correct servo; jaws across a two-stud side; release 0.5 mm aside from adjacent bricks; press at
the centre of the supporting cells) builds each configuration from the initial layout in its listed order:

| Configuration | Bricks | Correct after each step | Final | 60 s later | Build ticks | Max release xy / yaw error |
| --- | --- | --- | --- | --- | --- | --- |
| practice 1 (seed 1130) | 6 | 1 2 3 4 5 6 | 6/6 | 6/6, drift ≤ 3 µm | 80100 | 0.07 mm / 0.01° |
| practice 2 (2260) | 5 | 1 2 3 4 5 | 5/5 | 5/5, ≤ 2 µm | 66850 | 0.08 mm / 0.04° |
| practice 3 (3390) | 5 | 1 2 3 4 5 | 5/5 | 5/5, ≤ 1 µm | 66850 | 0.07 mm / 0.02° |
| task 1 (797703) | 5 | 1 2 3 4 5 | 5/5 | 5/5, ≤ 1 µm | 66850 | 0.06 mm / 0.09° |
| task 2 (145903) | 4 | 1 2 3 4 | 4/4 | 4/4, ≤ 1 µm | 53600 | 0.08 mm / 0.20° |
| task 3 (612433) | 5 | 1 2 3 4 5 | 5/5 | 5/5, ≤ 2 µm | 66850 | 0.08 mm / 0.09° |

Drift is over the last 30 s of a 60 s rest; no loose brick was disturbed and no pick was retried. Previews:
`experiments/validation/bricks/check/{practice,task}-k-{fixed,close}.png`.

Margins (`margins`, job `64933469`, PASS): the largest tested error (of 0.3, 0.6, 0.9, 1.2, 1.5, 2 mm; 1, 2, 3, 5, 8°) at
release that still ends correct after the press, on the baseplate at stud (4, 4) (bridge: a 2×4 across two 2×2), and the
shallowest press that seats (fingertips this far below the seated stud tops):

| Brick | x | y | Yaw | Press depth |
| --- | --- | --- | --- | --- |
| 2×2 | 1.2 mm | 0.9 mm | 8° | 0 mm |
| 2×4 (long side along x) | 0.9 mm | 0.6 mm | 3° | 0 mm |
| 1×2 (long side along x) | 1.2 mm | 0.3 mm | 8° | 0 mm |
| 2×4 bridging two 2×2 | 1.2 mm | 0.6 mm | 5° | 0 mm |

So an agent must place a brick within about 0.3–1.2 mm and a few degrees of its studs before pressing (the 0.3 mm dome is the
lead-in); half a stud off never seats.

Probes (`probes`, job `64932362`, PASS): the pinned steps replay open loop deterministically and end as designed (press_fit:
2×4 still seated after the re-grip lift; unpressed: 2×2 lifted 44 mm). Evaluator (dynamics, chamfer, center_of_mass,
objects): a copy of the source scores 0 everywhere (12/12 objects found); bricks with friction 0.02 (no clutch) give a
press_fit COM error of 6.1 mm (the composite COM of 12 bricks dilutes the lifted one).

Scorer tests (`tests/test_bricks.py`, job `64933494`, 91 passed with the sandbox, throw, phases and runtime tests): scripted
states of task configuration 1 count 0 (initial layout), 2 (first two seated) and 5 (all); a brick 1.5 mm high (resting on
the studs), half a stud off, 1.2 mm off or moving is not counted; a spare brick on the baseplate is extra; the first-correct
time and correct bricks per minute; the wave-39 pair diff; the A config through the controller with the bricks sentence.

## Dough shaping (`panda_small/dough`, wave 40)

Design, hypothesis, texts, history and evals card: [level-designs/dough-shaping-20261130.md](level-designs/dough-shaping-20261130.md).
Two-phase runs: explore 3 h with three practice targets (resets), then task 1.5 h with one held-out target, no resets.
Condition A practises shaping skills (minimal prompt, no reconstruction world); B builds a model of the dough (reconstruction
world in both phases). Configs: `experiments/configs/wave40-20261130/w40-dough-{skills,model}-{1,2,3}.toml`.

`experiments/validation/dough-scenes.py` has two steps. `--settle` (Slurm) records `experiments/validation/dough-settled.json`:
the settled particles, the height-map volume and the IK joint targets of the probes. The plain run writes `scene.xml` and
`manifest.toml` from it. All values and reasons are in the generator.

- **Scene.** The unchanged Franka fixture on the `panda_small` table and pedestal. A marked 0.28 m square work area (visual
  only) centred at (−0.065, −0.165), where the lump of dough starts. A fixed scraper blade (130 × 5 × 50 mm) at
  (0.18, −0.33).
- **Dough.** 116 spheres of 14.2 mm (3.24 g), each on three slide joints, settled for 10 s from a jittered lattice dome.
  - Contacts: friction 1.15, condim 3, `priority = 1`, solref (0.004, 1), solimp (0.95, 0.99, 0.001), margin = gap = 1.7 mm.
  - Solver: pyramidal cones, CG, `noslip_iterations = 10`.
- **Cohesion and stickiness** are MuJoCo adhesion: body-transmission actuators with a constant bias force and no control
  (`<general body=… gainprm="0" biastype="affine" biasprm="F 0 0"/>`).
  - Each particle has 0.4 N, which makes the dough clay-like; each finger has 0.6 N.
  - The force is shared among the body's contacts within the margin, and each pair is pulled together.
  - Actions never drive these actuators (docs/protocol.md, "Other actuators").
- **Private manifest.** `[dough]` holds the outcome geometry and the settled volume. Three `[[arm_probes]]` serve the
  `dynamics` metric: press to 45% and lift; plough 2 mm above the table; press to 70% and lift.
- **Camera.** Fixed, high on the far side, at (0.35, 0.25, 1.2) looking at (0.02, −0.2, 0.4). The movable camera avoids arm
  occlusion.

**Outcome** (`src/sim2sim/dough.py`; `python -m sim2sim.dough RUN_DIR`, compute node). The target is parsed from the run's
own task statement, `{"cell_m": 0.04, "heights_m": 7 × 7}` over the work area. Every 1 s of the task phase's audited states,
and at the last, the scorer measures:
- **Coverage:** the dough is taken as a continuum over its particles. A point is covered when a centre lies within √2 radii,
  and its height is that particle's top. A cell is occupied at ≥ 50% coverage.
- **Shape match:** IoU over the target grid extended over the table, mean height error and `height_within_diameter`.
- **Where the dough is:** fractions in the work area, elsewhere on the table, off the table, and carried. Carried dough is a
  contact component touching only the robot, and it is left out of the height map.
- **Over time:** best IoU and the time it was reached, most dough carried, scraper visits.

**Targets.** The lump covers the central 3 × 3 cells. A "move" is that block two cells along an axis; a "split" is two 3 × 2
blocks two and three cells either side along an axis.
- Practice (the same in every run): move +x, split along x, move (+x +y).
- Task, by seeded shuffle: run 1 move −x, run 2 move (−x +y), run 3 move −y.

**Validation (Slurm).**

Physics battery, sapphire `64940082`:
- rest drift 0.34 mm in 30 s;
- a press to 45% leaves a dent that holds for 30 s;
- a plough slides the whole lump 8.6 cm;
- split and re-merge: [75, 23, …] → [109, …];
- 60 strokes leave 4–5 masses and ≤ 12 crumbs;
- 2–4 particles are carried per lift, and the scraper protocol takes 2 → 1;
- transient overlaps up to 27.8 mm;
- 1.7–2.0 ms per tick on a shared node;
- 25.9 KB of audit state per tick.

Scripted feasibility and recovery, sapphire `64987627` (table in the design note).

Tests:
- `tests/test_dough.py`, 8 passed (srun test): the scorer on scripted states; the actuator rule; the wave-40 pair diff; a
  recorded two-phase run through the controller scored by `analyse`.
- OCI first requests of pair 1, `64984658`.
- Full OCI suite plus test_dough, test_sandbox_agent and test_phases on `trusted-image-isolated-finite.json`, job `64988382`: 58 passed, 1 skipped (the tools-image test, not opted in).
