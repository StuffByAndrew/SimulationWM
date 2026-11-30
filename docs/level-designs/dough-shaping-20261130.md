# Dough shaping: skills vs world model, no resets (design, 2026-11-30)

User request (2026-11-30), built by the level builder. Level, physics validation and evals: `docs/environments.md`, "Dough
shaping". Generator `experiments/validation/dough-scenes.py`, check `experiments/validation/dough-check.py`, outcome
`src/sim2sim/dough.py`. Two-phase infrastructure: `docs/protocol.md`, "Two-phase runs". Planned as wave 39 (configs pending
the minimal-prompt generalisation from the LEGO build).

## Question and hypothesis

After the same exploration time with the same Franka, does an agent shape sticky dough into a target it sees only later more
successfully when it spent the exploration practising **shaping skills** (A) or building a **world model** of the dough (B)?

Hypothesis (user): the dough sticks to the fingers, so every lift can carry dough away and every slip is hard to undo; with
no resets in the task phase, planning in a local model should beat trial and error because recovering from mistakes in the
real world is costly.

## Run structure

Two-phase, 4.5 h wall (`wall_only`): explore 10800 s (resets allowed), then task 5400 s (`task_resets = false`). The task
phase restarts the reference world from the initial lump (no `[task_phase]` placement: the scene is unchanged; the target is
only text). The explore statement of both arms carries the same three practice targets; the task statement carries one
held-out target (seed k for both arms' run k).

| Condition | Prompt | Reconstruction world | Tools |
| --- | --- | --- | --- |
| A skills | `[harness] prompt = "minimal"` | none (`[simulation] reconstruction = false`) | channel |
| B world model | standard phases prompt (`SYSTEM_PHASES`) | both phases (`task_reconstruction = true`) | channel |

Shared: Franka (`panda_small` fixture), lock-step, RGB-D 320×240, movable camera, joint efforts, gemini-4-neon on
`GEMINI_API_KEY_BYCOST` (pool `gemini-bycost`), provider holds and budget hold as wave 37. B metrics (submissions):
`dynamics` (three private arm probes: press, plough, deep press and lift), `chamfer`, `center_of_mass`; no `image_mse`.

## Physics design (candidate a: particle aggregate)

The reference dough is plain MJCF that an agent can write: 116 spheres (14.2 mm, 3.24 g) on three slide joints each, high
friction (1.15) with noslip iterations for plasticity, and MuJoCo adhesion for cohesion (0.071 N per particle) and
stickiness (0.83 N per finger). Adhesion here is a body-transmission actuator with a constant bias force, so it needs no
control. Values and reasons: `experiments/validation/dough-scenes.py`; summary: docs/environments.md, "Dough shaping".

**Control rule (public, docs/protocol.md "Other actuators"):**
- Actions drive only the robot fixture's actuators.
- Every other actuator keeps control 0 at load, after actions, after reset and at the task restart.
- Constant actuator forces therefore go in the bias.
- No Simulation change was needed, and no existing scene has non-robot actuators.
- `tests/test_dough.py::test_scene_actuators_hold_their_bias_force_without_control` checks the rule on this scene: zero
  control and the bias force at load, after `arm_target` and after reset.

**Rejected alternatives (Slurm lab jobs 64905933, 64907819/64908217, 64909981, 64911558, 64914506, 64915456):**
- Elliptic cones: with adhesion the lump fell apart (pieces, particles below the table).
- No noslip: soft-contact creep. Rest drift was 3–18 mm and a pressed dent refilled 3 mm in 30 s.
- Newton solver: 2–4.5 ms per tick.
- Harder solimp (0.99/0.999): the lump fell apart.
- Lower friction (0.6–0.8) did not reduce the overlaps (below) and slumped the lump.
- 164 smaller particles (12.4 mm): 1.8 ms per tick.
- flexcomp soft bodies (candidate b) were not tried: they are elastic, and the particle aggregate met the gate.

## Validation (physics gate; Slurm `test`, `dough-check.py OUTDIR physics`)

Job `64916247` (final parameters; c3 job `64914147` agrees):

| Requirement | Result |
| --- | --- |
| Rest | max particle drift 3.9 mm (one surface particle), max cell height change 1.8 mm in 30 s |
| Press to 45% of the lump height | local height 31.5 → 15.1 mm after lift → 15.7 mm after 30 s (max cell change 3.5 mm); 5 particles carried |
| Plough 2 mm above the table | centroid moved 4.2 cm; max cell change in the next 30 s 3.3 mm |
| Split / merge | cut and pushed apart into pieces (largest 32 of 116); pushing back and kneading the seam does **not** re-merge reliably ([32, 32, 27, …]) |
| Pick-up vs contact | touch 5, press to 35% 7, press to 70% 8 particles carried on lift (c3: 6 / 8 / 15) |
| Scraper wipe (2 top-edge passes, 4 face passes along the blade's end edge; 33 s of scene time) | 8 → 3 carried (c3: 15 → 1) |
| Robustness | all states finite, no particle below the table top at the end; deepest overlaps by kind below |
| Speed (test node, Xeon 8480CL) | 1.0–1.4 ms per 2 ms tick at rest and while working (about 1.4–2× real time); 240–260 contacts, about 800 constraint rows at rest |
| Audit | 25.9 KB of state JSON per tick (cloth: similar) |

**Overlap limit.** When the stiff arm squeezes particles against the table or a finger with less than one particle
diameter of clearance, the soft contacts let particles overlap transiently. Particles recover, and none passes through the
table. Deepest overlaps per contact kind in job `64916247` (all during the press to 45%):

| Contact kind | Deepest overlap |
| --- | --- |
| dough–table | 14.4 mm |
| dough–robot | 7.7 mm |
| dough–dough | 8.4 mm |

The friction and impedance lab rounds reached 20–27 mm, dough–table, in ploughs 2 mm above the table. Mitigation by
design:
- no target cell is thinner than 1.5 particle diameters (21.3 mm), so no target needs squeezed dough;
- the scorer reports `height_within_diameter`, a tolerance of one particle diameter, beside the mean height error.

**Audit size.** The throw runs used 20k–40k ticks (waves 35/36) and 98k–128k ticks (wave 37, channel tool). At 25.9 KB per
tick:

| Ticks | Raw state |
| --- | --- |
| 130k | 3.4 GB |
| 500k (about the scripted shaper's scene time for one shape) | 13 GB |
| 1M | 26 GB |

The action reservation is (ticks + 4) × (6 × state bytes + 8 KiB), so one 10,000-tick action reserves 1.6 GB transiently.
The dough configs therefore set `audit` to 64 GiB instead of the throw's 16 GiB. Storage:
- netscratch has about 5 TiB free under the group quota (45.0/50.0 TiB);
- lab is at its 3.8 TiB cap;
- each run writes one blob file per tick until it is compacted (FILES% netscratch 75%).

Option if this proves too large, not implemented: the per-tick snapshot also stores constant arrays (`ctrl`, `qfrc_applied`,
`xfrc_applied` of every body), about 40% of the bytes here. Recording them only when they change is a generic audit change.

## Draft texts (no dough properties; configs pending the LEGO minimal-prompt keys)

`FRAME` is the same in every text:
> A target is a JSON object {"cell_m": c, "heights_m": H}: H[i][j] is the wanted dough height in metres above the table top
> over the square cell spanning x from x0 + j·c to x0 + (j+1)·c and y from y0 + i·c to y0 + (i+1)·c, where (x0, y0) is the
> corner of the marked work area with the smallest x and y in the frame of the camera calibration; 0 means no dough there.

`PRACTICE` lists the three practice targets as `Target 1: {…}`, `Target 2: {…}`, `Target 3: {…}` (generated JSON from
`dough-scenes.py shapes()`, the same in both arms). The scorer parses the task statement's single JSON object.

A, minimal-prompt scene and goal sentences (the user's draft, for the generalised `[harness]` key):
> You control a simulated Franka Panda robot arm at a table with a lump of dough on it. Later in this session you will be
> tasked with shaping the dough into target shapes.

A, explore:
> Develop skills for shaping the dough: programs that press, push and split it into a target shape on the marked work area.
> Practise on these targets: PRACTICE. FRAME Later in this session you will be given a new target; the scene will then
> restart from its initial lump and can no longer be reset, so make your skills reliable. Use the permitted observations and
> interactions to build and test them; you may reset the scene in this phase. Call begin_task when your skills are ready.

A, task:
> The scene has restarted from its initial lump. Use your skills to shape the dough into this target on the marked work
> area: {spec}. FRAME Resets are no longer available. Call finish when the dough matches the target as well as you can make it.

B, explore (TASK_CONVERGE style):
> Reconstruct the observed scene and its physical behavior as a self-contained MuJoCo scene.xml project, using the permitted
> observations and interactions: load your candidate into the reconstruction world, run the same experiments in both worlds,
> compare quantitatively, refine, and submit your reconstruction whenever it improves. Only submitted reconstructions are
> evaluated, by hidden tests from unobserved viewpoints and under interactions you have not tried. Later in this session you
> will be given a target shape for the dough and will have to shape it with the robot without resets, planning each motion in
> your reconstruction, so make sure your reconstruction predicts how the dough responds to pressing, pushing and splitting
> and whether it sticks to the fingers. Targets of the kind you will get: PRACTICE. FRAME You may reset the world in this
> phase. Call begin_task when you believe nothing about your reconstruction differs from the reference world.

B, task:
> The scene has restarted from its initial lump. Shape the dough into this target on the marked work area: {spec}. FRAME Plan
> each motion in your reconstruction first, and execute it in the reference world only once your reconstruction predicts
> that it brings the dough closer to the target. Resets are no longer available. Call finish when the dough matches the
> target as well as you can make it.

B model constraints:
> Model the dough with standard MuJoCo bodies, joints, geoms, actuators and contact parameters; preserve the provided Panda
> robot fixture unchanged. Robot actions set only the robot fixture's actuator controls; any other actuator in your scene
> keeps zero control.

Plus the standard ZIP constraint. This states the public control rule. It names actuators as a permitted part of a model
but no dough property.

Pair difference (as waves 35–37):
- prompt and tools as in the table above;
- the explore statements;
- B tells the agent the dough may stick ("whether it sticks to the fingers"), as the user's B text asks for a model that
  predicts sticking; A is not told;
- reconstruction settings, metrics and model constraints (A: none).

## Evals card

- **Primary:** task-phase IoU of the final reference state (`python -m sim2sim.dough RUN_DIR`), paired A-k vs B-k.
- **Secondary:**
  - mean height error and `height_within_diameter`;
  - dough lost (`off_table`, plus `table` outside the area);
  - dough on the gripper at the end and at most;
  - recovery actions: scraper visits, and the IoU drops and recoveries over the task phase;
  - best IoU and the scene time to reach it;
  - for B, the reconstruction metrics of its last explore submission.
- **Reference points:**
  - the trivial baseline (finish at once) is IoU 0;
  - the scripted shaper (below) is the feasibility point, not a ceiling.
- **Qualitative:**
  - whether A builds reusable press/push/wipe primitives, and whether B's model captures stickiness and plasticity and is
    used before each motion;
  - how agents notice and clean stuck dough;
  - task-phase mistakes and their recovery.
- **Run checking:** dashboard action timeline and video; task-phase states through the scorer (IoU over time).
