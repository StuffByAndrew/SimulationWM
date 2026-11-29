# Basket throw: code skills vs world model (design, 2026-11-29)

User request (2026-11-29), built by the level builder; settings below are the user's. The level is built and checked
(`docs/environments.md`, "Basket throw"); the configs wait for the explore/task phase infrastructure, which another builder
is implementing in parallel.

## Question

Given the same exploration time with the same Franka, does an agent throw balls into a target it sees only later more
successfully when it spent the exploration building **code skills** (aimable throwing programs), or when it spent it building
a **world model** (a MuJoCo reconstruction it then plans each throw in)?

## Run structure

Each run has two phases (phase infrastructure, `[phases]`):

- **Explore** (3 h): as in current runs; resets allowed. The basket is absent: parked out of every view, unreachable and
  untouched, so the agent cannot practise the basket shot.
- **Task** (1.5 h): starts with `begin_task` (or at the end of the explore time). The controller resets the reference world
  and places the static basket at a seeded position (private `[task_phase]` table); the task statement is revealed. No
  resets: a ball that leaves the table is gone (the floor is out of the arm's reach).

## Conditions (2 × n = 3, pairs share the basket seed k)

| Condition | Reconstruction world | Explore text | Task text |
| --- | --- | --- | --- |
| A "skills" | none in either phase (`[simulation] reconstruction = false`) | develop throwing skills (programs) for a target given later | throw as many of the 10 balls as possible into the basket with your skills; no resets |
| B "world model" | kept in both phases (`task_reconstruction = true`) | reconstruct the scene (TASK_CONVERGE style), knowing a throwing task follows | plan each throw in your reconstruction before executing it; no resets |

Shared settings: Franka (`panda_small` fixture), lock-step, RGB-D 320×240, movable camera, `sequence` tool, joint efforts
(default), gemini-4-neon (NEON options), 4.5 h wall (explore 3 h + task 1.5 h), provider holds as recent waves. A-k and B-k
use the same private seed, so the same basket placement.

## Draft task texts (no masses, sizes, positions or the basket position; the agent perceives the basket)

A, explore:
> Develop code skills: programs that make the robot pick up a ball from the table and throw it so that it lands at a given
> target position. Later in this session a target will appear and you will have to throw the balls at it using your skills,
> so make them reliable and easy to aim. Use the permitted observations and interactions to build and test them; you may
> reset the world in this phase. Call begin_task when your skills are ready.

A, task:
> A basket is now in the scene. Use your skills to throw as many of the 10 balls as you can into the basket. Resets are no
> longer available, and a ball that leaves the table cannot be recovered. Call finish when you are done.

B, explore (TASK_CONVERGE with its final sentence replaced, since `finish` would end the whole run):
> Reconstruct the observed scene and its physical behavior as a self-contained MuJoCo scene.xml project, using the permitted
> observations and interactions. Hidden tests evaluate your submissions from unobserved viewpoints and under interactions you
> have not tried, so run discriminating comparison experiments in both worlds, refine, and resubmit whenever your
> reconstruction improves. Later in this session a target will appear and you will have to throw the balls from the table
> into it, planning each throw in your reconstruction, so make sure your reconstruction predicts how the robot picks up and
> throws the balls and where they land. Call begin_task when you believe nothing about your reconstruction differs from the
> reference world.

B, task:
> A basket is now in the scene. Throw as many of the 10 balls as you can into it. Plan each throw in your reconstruction world
> first (add the basket to your reconstruction as you observe it), and execute it in the reference world only once your
> reconstruction predicts that it lands in the basket. Resets of the reference world are no longer available, and a ball that
> leaves the table cannot be recovered. Call finish when you are done.

The wording of `begin_task`/`finish` follows the phase infrastructure's final interface.

## Evals card

- **Primary:** success rate = balls resting in the basket at the end of the task phase / 10 (`sim2sim.throw.outcome` on
  the audited task-phase reference states, last state).
- **Secondary:** throws attempted (balls that left play), first-throw success, time per throw (mean interval between balls
  leaving play, from the task start); for B also the reconstruction metrics of its last explore submission: `dynamics` (two
  private throw probes: the reference throw of one ball, compared as joint and object-COM trajectories), `chamfer`,
  `center_of_mass`, `objects`. Report A vs B per seed (paired) and pooled, at matched wall minutes and tokens.
- **Reference points:** a scripted open-loop throw lands 10/10 at every placement (ceiling); no throw is 0.
- **Qualitative:** A: skill structure (parametrised throw, calibration table, closed-loop aiming from images); B: what the
  model fits (ball mass, friction, gripper release) and whether planning in the reconstruction is actually used before each
  throw; both: how the basket is localised (RGB-D, movable camera), adaptation after a miss, balls lost by fumbling.
- **Run checking:** dashboard action timeline and video around each throw; the task-phase reference states.
- **Limitation:** a throw's time is when its ball first drops below the table top, at the resolution of the audited states.
