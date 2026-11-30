# Dough shaping: skills vs world model, no resets (design, 2026-11-30)

User request (2026-11-30), built by the level builder; calls marked *coordinator* were made by the parent session under the
user's authorisation. Level, physics and evals: `docs/environments.md`, "Dough shaping". Generator
`experiments/validation/dough-scenes.py`, check `experiments/validation/dough-check.py`, outcome `src/sim2sim/dough.py`,
configs wave 40 (`experiments/configs/wave40-20261130/`, `generate-waves.py` `RUNS_W40`). Two-phase infrastructure:
`docs/protocol.md`, "Two-phase runs".

## Question and hypothesis

After the same exploration time with the same Franka, does an agent shape sticky dough into a target it sees only later more
successfully when it spent the exploration practising **shaping skills** (A) or building a **world model** of the dough (B)?

Hypothesis (user): the dough sticks to the fingers, so every lift can carry dough away and every slip is hard to undo; with
no resets in the task phase, planning in a local model should beat trial and error because recovering from mistakes in the
real world is costly.

## Run structure

Two-phase, 4.5 h wall (`wall_only`): explore 10800 s (resets allowed), then task 5400 s (`task_resets = false`). The task
phase restarts the reference world from the initial lump (no `[task_phase]` placement; the target is only text). Both
explore statements carry the same three practice targets; the task statement carries one held-out target, the same for A-k
and B-k.

| Condition | Prompt | Reconstruction world | Tools | Metrics, model constraints |
| --- | --- | --- | --- | --- |
| A skills | `[harness] prompt = "minimal"`, scene "a lump of dough on it", goal "shaping the dough into target shapes" | none | channel | none |
| B world model | phases prompt (`SYSTEM_PHASES`) | both phases | channel | `dynamics` (private probes: press, plough, deep press and lift), `chamfer`, `center_of_mass`; dough constraints |

Shared: Franka (`panda_small` fixture), lock-step, RGB-D 320×240, movable camera, joint efforts, gemini-4-neon on
`GEMINI_API_KEY_BYCOST` (pool `gemini-bycost`), provider and budget holds as wave 37, 64 GiB audit.

## Physics design

The reference dough is plain MJCF that an agent can write (`dough-scenes.py`, values and reasons there):
- 116 spheres (14.2 mm, 3.24 g) on three slide joints each, settled from a jittered lattice into a lump at the work area's
  centre;
- friction 1.15 with `noslip_iterations = 10` (plastic: a pressed or pushed shape stays), pyramidal cones, CG solver, dough
  contact `priority = 1`, solref (0.004, 1), solimp (0.95, 0.99, 0.001);
- cohesion and stickiness are MuJoCo adhesion, body-transmission actuators with a constant bias force and no control
  (`<general body=… gainprm="0" biastype="affine" biasprm="F 0 0"/>`). The force is shared among the body's contacts within
  margin = gap = 1.7 mm: **0.4 N per particle** (cohesion) and **0.6 N per finger** (stickiness).

**Control rule (public, docs/protocol.md "Other actuators"; stated in B's model constraints):** robot actions drive only the
robot fixture's actuators; every other actuator keeps control 0 at load, after actions, after reset and at the task restart,
so constant forces go in the bias. No Simulation change; no existing scene has non-robot actuators.
`tests/test_dough.py::test_scene_actuators_hold_their_bias_force_without_control` checks it on this scene.

How the parameters were reached (Slurm lab and check jobs; the design history matters for reading results):
- *Elliptic cones* broke the adhesion (the lump fell apart). *No noslip*: soft-contact creep slumped a pressed dent 3–18 mm
  in 30 s. *Newton*: 2–4.5 ms per tick. *Harder solimp*: the lump fell apart. *164 smaller particles*: 1.8 ms per tick.
- *Cohesion 0.071 N, stick 0.83 N* (first gate, job `64916247`) passed every single-operation test, but under tens of
  operations the dough crumbled into separate particles that never rejoin (the adhesion range is 1.7 mm), and no scripted
  shaper exceeded IoU 0.52 (jobs `64913711`–`64933282`).
- *Longer adhesion range* (3–7 mm) made the lump explode while settling (`64929171` and a settle probe).
- *Clay* (*coordinator*): cohesion 0.15–0.4 N keeps the dough in one or a few masses (`64930199`). At stick 2 N each lift tore
  the lump; **stick 0.6 N** keeps it whole (`64939524`).
- flexcomp soft bodies were not tried (elastic).

## Physics battery (final parameters; `dough-check.py OUTDIR physics`, sapphire job `64940082`, reproduced bit for bit in `64987627`)

| Requirement | Result |
| --- | --- |
| Rest | max particle drift 0.34 mm, max cell height change 2.0 mm in 30 s |
| Press to 45% of the lump height | local height 39.4 → 31.6 mm after lift → 31.8 mm after 30 s (max cell change 2.4 mm); 3 particles carried |
| Plough 2 mm above the table | the whole lump slides 8.6 cm; max cell change in the next 30 s 5.0 mm |
| Split / merge | cut and pushed apart: [75, 23, 7, …]; pushed back and kneaded: [109, 3, 3, 1] (re-merged) |
| Endurance (60 seeded strokes through the dough, wipes as needed) | contact masses ≥ 5 particles / crumbs every 10 strokes: [50, 24, 18, 10, 9]/5, [39, 31, 19, 9, 6]/12, [39, 37, 19, 9, 6]/6, [40, 36, 19, 9, 6]/6, [40, 32, 19, 9, 9]/7, [49, 30, 19, 9]/9 — strokes cut it into a few masses, never crumbs |
| Pick-up on lift | touch 4, press to 35% 3, press to 70% 2 particles (the clay holds together; stickiness is a few particles per lift, not depth dependent) |
| Scraper wipe (2 top-edge passes, 4 face passes along the blade's end edge; 43 s of scene time) | 2 → 1 carried |
| Robustness | all states finite, nothing below the table top at the end; deepest overlaps: dough–table 27.8 mm, dough–dough 11.3 mm, dough–robot 9.4 mm (transient, below) |
| Speed (sapphire, 9 checks sharing the node) | 1.7–2.0 ms per 2 ms tick (about 1.0–1.2× real time); 304 contacts, about 1040 constraint rows at rest |
| Audit | 25.9 KB of state JSON per tick |

**Overlap limit.** When the stiff arm squeezes particles against the table or a finger with less than one particle diameter
of clearance, soft contacts let them overlap transiently (up to 27.8 mm dough–table); they recover and none passes through
the table. No target needs dough thinner than 1.5 particle diameters (21.3 mm; targets are 30–39 mm), and the scorer reports
`height_within_diameter` beside the mean height error.

**Audit size** (*coordinator*: 64 GiB cap). The throw runs used 20k–40k ticks (waves 35/36) and 98k–128k (wave 37, channel).
At 25.9 KB per tick: 130k ticks 3.4 GB, 500k 13 GB, 1M 26 GB raw; one 10,000-tick action reserves 1.6 GB transiently.
Netscratch had about 5 TiB free (45.0/50.0 TiB); lab is at its cap. Not implemented, if needed: the per-tick snapshot also
stores constant arrays (`ctrl`, `qfrc_applied`, `xfrc_applied`), about 40% of the bytes.

## Scoring (`sim2sim.dough`)

The scorer treats the dough as a continuum over its particles: a sample point is covered when a particle centre lies within
√2 radii horizontally (half a cubic packing cell's diagonal), and its height is that particle's top. With plain sphere
footprints, a packed lump covered only 36–64% of the 4 cm cells beneath it, an artefact. A cell is occupied at ≥ 50% coverage.
IoU is on the target grid extended over the table; dough carried by the gripper is left out.

## Targets (*coordinator*: built from what the primitives make; scripted ≥ 0.6 and start ≤ 0.3 on every shape)

4 cm cells, 7 × 7 over the 28 cm work area. The settled lump covers the central 3 × 3 cells. "move": the lump's 3 × 3 block
two cells along an axis (39 mm). "split": two 3 × 2 blocks two and three cells either side of the centre along an axis
(30 mm). Practice: move +x, split along x, move diagonally (+x +y). Task (seeded shuffle `TASK_SEED`): run 1 move −x, run 2
move (−x +y), run 3 move −y. A split along y reached only IoU 0.56 scripted (parts toward and away from the robot), so it was
left out.

## Feasibility and recovery (`dough-check.py OUTDIR shape NAME | recovery`)

Scripted Panda program (public `arm_target` actions; it plans on the private particle state):
- move: push the lump in 2.5 cm bites (a deeper stroke cuts the mass in two), along x and then along y, with strokes on its
  centre line and 2.5 cm either side;
- split: five adjacent cuts, then alternate bites on the two halves;
- both: gather stray masses (tracked by contact component) and centre each part.

Sapphire job `64987627`. Each check ran alone on one CPU with 9 checks sharing the node, at 1.75–1.94 ms per tick.

| Shape | Start IoU | Scripted IoU (final; best) | Operations, scene time | Gap |
| --- | --- | --- | --- | --- |
| practice 1: move +x | 0.20 | 0.89; 0.89 | 3, 22 s | 0.69 |
| practice 2: split along x | 0.00 | 0.64; 0.71 | 67, 698 s | 0.64 |
| practice 3: move (+x +y) | 0.06 | 0.67; 0.67 | 39, 302 s | 0.61 |
| task 1: move −x | 0.20 | 0.89; 0.89 | 3, 21 s | 0.69 |
| task 2: move (−x +y) | 0.06 | 0.67; 0.73 | 40, 394 s | 0.61 |
| task 3: move −y | 0.20 | 0.80; 0.90 | 3, 21 s | 0.60 |

Final states:
- up to 2.6% of the dough is off the table and up to 3.5% on the gripper;
- mean height error 10–16 mm, under one particle diameter (14.2 mm).

The diagonal and split programs need many operations: the lump cracks into two or more masses, and the gathering pushes them
back together. A straight move takes three strokes.

Normalised score per shape (evals card): (IoU − start) / (scripted − start).

**Recovery cost** (`recovery`, same job): practice 1 is shaped first (IoU 0.89, 22 s). Then the mistake:
- a press to 4 mm above the table at the lump, lifted and carried 25 cm away;
- a stroke dragging the lump 14 cm.

The mistake drops the IoU to 0.20 and cracks the lump into [43, 35, 28, 9]. The same primitives recover it in 9 operations
and 95 s of scene time, to 0.54. The residual loss is 0.35 IoU (dough left elsewhere and a lumpier mass). So recovery is
possible, but it costs about four times the original shaping time and does not get back to where it was.

## Texts (as generated; no dough properties)

The scene/goal sentence (A): "You control a simulated Franka Panda robot arm at a table with a lump of dough on it. Later in
this session you will be tasked with shaping the dough into target shapes."

The explore statements tell A to develop skills that press, push and split the dough into a target shape, and B to
reconstruct the scene in MuJoCo so that it predicts how the dough responds to pressing, pushing and splitting. *Coordinator*:
neither arm is told that the dough sticks (an earlier draft told only B), and no agent-visible text mentions sticking,
adhesion, cohesion or clay (`tests/test_dough.py` pins this for the statements, model constraints and harness sentence), so
both arms must discover the stickiness. Apart from the condition's own lines (prompt, tools, reconstruction world, metrics,
model constraints, explore and task framing), the pair texts are identical. Both list the three practice targets as
`cell_m = 0.04, heights_m = [...]` (no braces), and both carry the frame text: H[i][j] covers the cell from (x0 + j·c,
y0 + i·c) to (x0 + (j+1)·c, y0 + (i+1)·c), where (x0, y0) is the marked area's corner with the smallest x and y in the
camera calibration's frame. The task statement carries the one JSON target that the scorer parses; B's adds "plan each
motion in your reconstruction world first". B's model constraint states the control rule. First requests of pair 1:
`experiments/validation/dough-prompt/first-request-{A,B}.json` (OCI jobs `64988382`; B refreshed in `64994773` after the sticking hint was removed; image record `trusted-image-isolated-finite.json`).

## Evals card

- **Primary:** task-phase IoU of the final reference state (`python -m sim2sim.dough RUN_DIR`), paired A-k vs B-k, reported
  raw and normalised as (IoU − start) / (scripted − start) with the per-shape start and scripted values above.
- **Secondary:**
  - mean height error and `height_within_diameter`;
  - dough lost (`off_table`, plus `table` outside the area);
  - dough on the gripper at the end and at most;
  - recovery: scraper visits, and the IoU drops and recoveries over the task phase;
  - best IoU and the scene time to reach it;
  - for B, the reconstruction metrics of its last explore submission.
- **Qualitative:**
  - whether A builds reusable push/split/wipe primitives, and whether B's model captures cohesion, stickiness and plasticity
    and is used before each motion;
  - how agents notice and clean stuck dough;
  - task-phase mistakes and their recovery.
- **Post hoc secondaries (added 2026-11-30 after wave 40 ran; label them as post hoc):** the primary is coarse (one 4 cm cell
  moves it by about 0.1, so runs tie) and lenient (a thin smear occupies a cell; lost dough is not penalised; w40 skills-2 lost
  53% off the table at IoU 0.556). `point_iou` repeats the IoU over the 5 x 5 sample points of each cell; `volume_iou` is the
  height-map overlap sum(min(h, target)) / sum(max(h, target)) over those points. Wave 40 rescored with them: rescore job
  `65068956` (scorer tests 8 passed), `experiments/validation/w40-dough/dough-outcomes-20261130-secondaries.jsonl`.
- **Wave 40 observation:** IoU is not monotone in the task phase. w40 model-2 slid the whole lump onto the target in 0.25 s of
  scene time (IoU 0.06 → 1.0 by t = 0.85 s), then kept acting and ended at 0.455; best_iou (1.0) is real, not a sampling
  artefact (per-tick trace, job `65068595`). The scripted values are therefore feasibility points, not ceilings.
- **Run checking:** dashboard action timeline and video; task-phase states through the scorer (IoU over time).
- **Limitations:** the scripted program reads private state; stickiness at 0.6 N is a few particles per lift; strokes cut
  the clay into a few masses; transient overlaps when squeezed (above).
