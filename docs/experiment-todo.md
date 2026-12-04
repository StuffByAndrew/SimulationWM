# Experiment TODO (handoff)

What remains to run or build, so the next agent can continue. Dated log of what has
run: [experiment-log.md](experiment-log.md). Current plan and pre-registered
hypotheses: [experiments/plan-20261102.md](../experiments/plan-20261102.md).
Keep this list current: strike items when a log entry covers them.

## Standing constraints
- Strict OCI sandbox only for comparable results. Development-mode runs are not
  comparable: no filesystem boundary and a different harness.
- Model: `gemini-4-neon` is the default since 2026-11-23 (AGENTS.md "Gemini models"); `gpt-6-astra` only if Gemini rate
  limits would be hit. Medium reasoning.
- One run per condition. **No replicates until the user says so** (user, 2026-11-24; this supersedes the 2026-11-05
  n=3 rule). Reruns of runs killed by infrastructure are not replicates and continue.
- Strict runs on CPU partitions only: `kempner_cpu` (`--account=kempner_qianqian_lab`, 32 CPUs / 128 GB per user = 4 runs
  at 8 CPUs; die runs need 16), `test` (12 h; only for runs that cannot outlast an outage) and `sapphire` (give 14–20 h
  limits, not 3 days, so backfill places them). At most 2 jobs per node. GPU only for self-hosted model services
  (kempner_gpu_priority A100s, never H100/H200).
- Cost: Gemini on `GEMINI_API_KEY` is unlimited (accounting-only caps); `GEMINI_API_KEY_BYCOST` has a $15000 lifetime
  pool; astra keeps its $200 per ET day. Agents never see spend. The orchestrator launches the next wave without asking.
- Only the declared factor may differ between paired runs. Since wave 6 the task is `TASK_CONVERGE` (finish when nothing
  differs); compare new-prompt runs only with new-prompt baselines.
- Storage: every strict job compacts its runs at the end (`sim2sim.compact`). Check `my_storage.sh` FILES% before large
  batches; FILE quotas, not bytes, killed runs on 11-24/25.
- Gemini keys: about 40 concurrent Neon runs exhausted `GEMINI_API_KEY`'s daily quota (HTTP 429, resets about 08:00
  UTC). Spread big batches across it and `GEMINI_API_KEY_BYCOST` (lifetime pool `gemini-bycost`, $15000). Use
  `bycost()` in `generate-waves.py` for key-only variants.

## Roles (user, 2026-11-24)
- Level building belongs to the "s2s builder role" session; the runner session (this log's author) orchestrates runs:
  it prepares, queues, reviews holds and logs batches once a builder hands over merged configs and an image record.
  Touch-tabletop (wave 27, WIP branch `worktree-agent-a873b0bc2546edb50`) and gear-train (wave 28) were handed over.

## Storage (2026-11-26)
- After the audit-compaction bulk pass, lab has about 2.55M free files (7.45M/10M) and netscratch about 19.4M free. Every
  strict job compacts its runs at the end. Lab, netscratch and home are all usable again; probe the roots and check
  `my_storage.sh` (FILES%) before large batches.
- 2026-11-29: lab is at the user-approved 3.8 TiB cap after the infra move of finished runs (101 moved, 226 still on
  netscratch). Do not place new runs on lab while it is at the cap; prepare on netscratch or home.
- 2026-12-03 (maintenance): netscratch qianqian_lab is at 48.1/50 TiB and rising about 0.7 TiB per 6 h from other
  lab members. Check `my_storage.sh` DISK% before any launch. A full quota kills runs writing there. Lab is at
  3.8/4.0 TiB (small runs only); home has about 24 GB.
- 2026-12-04 06:47 (maintenance, URGENT): netscratch at 49.3/50 TiB (+1.5 TiB in 6 h). Launch nothing on netscratch until it
  drops. Lab is at its 3.9 TiB cap, so there is no roomy root for long runs.
- 2026-12-04 12:47 (maintenance): all clear. Netscratch is down to 43.5/50 TiB (files 75.5M/100M), so launches there are fine again.
  Lab is still at its cap. Maintenance will warn again past about 48 TiB.

## Wave 33 harness aids (2026-11-28): two batches, single factor
- [ ] Batch A (24 runs) then batch B (24 runs): `experiments/configs/wave33-20261128/batch-{a,b}/`, image record
  `experiments/images/trusted-image-isolated-aids.json`, 4 h wall, Neon; see the 2026-11-28 log entry for the arms and the
  pre-registered outcomes.
- [ ] Report by component: for each arm vs control, the primary outcome per level, last vs best, time to first submission
  and plateau fraction; plus component-use counts.
- [ ] Not tested yet (from the harness study): forced tool call after a text-only turn (broker `tool_choice`), a raised
  `max_output_tokens` for Carbon, auto-submit at the wall deadline, and the replay knife-edge (parameter perturbation)
  check.

## 2026-11-23 to 27 batch: all runs finished; analysis to do
Every condition has one complete run (n=1; no replicates by user rule). Killed or truncated attempts are infrastructure
failures and are discarded (user rule); the experiment log records each one and its rerun.
- [ ] **Reports** (results explorer): Carbon vs Neon/Hydrogen/astra (hard five); Inkling 2 Mini (0 submissions; the
  tool-call loop study is done); wave 31 resets vs no resets; wave 28 depth (deep/shallow/deep) with accuracy, sim_cost and
  the G-cheap/G-deep scores; wave 26 low-rank vs MJCF; wave 29 low-rank prompt vs baselines; wave 25 touch harness;
  wave 27 touch-tabletop (H1–H5; L3 grab succeeded in both runs); wave 24 die (Brier vs baselines); wave 23 fixture
  (rigid, rubber, bimodal); wave 32 bottle (3 of 4 opened). Several sets mix the two Gemini keys; only the key differs.
- [ ] **Recordings:** runs from jobs submitted before a1a65b1 (2026-11-24 about 07:30 UTC) have no recording. Run
  `experiments/validation/run-video.py RUN_DIR` on a test node before reporting them.
- [ ] **Wrench bug, earlier runs (user decision 2026-11-28):** flag the 35 runs in
  `experiments/validation/wrench-affected-runs.json` in reports. Withdraw only the conclusions about those levels (damped
  lever, spring lever, mass-spring(-damper), early gear-train). The wave 6–8 lever and spring with-wrench vs
  without-wrench ablations are reported as invalid. Force-sensing conclusions from free-body levels (tunnels, blocks,
  cloth, boxes) stand.
- [ ] **Not built:** the H4 trace classifier and the dashboard structure summary for gear-train (builder deferred).
- **Hydrogen: do not run** (user, 2026-11-28). The wave 23/24 Hydrogen configs stay unlaunched.

## Analysis handoff for waves 34–36 (builder notes, 2026-11-29; the builder is no longer waiting on these runs)
Analysis and visualization belong to the analysis agent, not the builder or the runner. The runner forwards these notes
with the results once the runs finish.
- [ ] **Replicates 2026-12-01 (user: 3 more runs per arm of model vs minimal-prompt skills on throw, bricks and dough):**
  these are `<stem>-k-20261201-001`. Outcome files are `experiments/validation/rep-20261201/{throw,bricks,dough}-outcomes-20261202.jsonl`
  (sapphire 65459807).
  - Pool each arm with its original (w36 model, w37 skills-minimal, w39 and w40 files).
  - Seed k is the same placement as the original seed k, so report within-seed spread.
  - Caveat: the throw "skills" arm is w37 minimal, not w36 skills.
  - Raw pooled totals:
    - throw: 56/60 vs 40/60;
    - bricks: 26/28 vs 11/28;
    - dough mean IoU: 0.74 vs 0.82;
    - dough volume_iou: 0.49 vs 0.49.
  - Dough skills-1 replicate has 51% of its dough off the table, so its primary IoU is lenient.
- [ ] **Wave 42 (cloth without force sensing (connect grasp), Neon, n = 1 per arm):** outcome file
  `experiments/validation/w42-cloth/cloth-outcomes-20261202.jsonl` gives last and best-drop metrics.
  - Controls: w42 `-wrench` twins for stiff-rim and quadrants, and `w22-cloth-holes-neon-2026111{9,20}-001` for holes.
  - The w22 stiff-rim and quadrants originals are gpt-6-astra, so they are not the matched control.
  - Without the wrench, stiffness error is 0.8–3.2 vs 0.0003–0.12 with it.
  - Drop error is worse only on quadrants (22.6 vs 2.6 mm).
  - Extended 2026-12-02 (log entry): 7 more runs give matched pairs on base, quadrants and quadrants-diagonal-colors,
    plus a matched with-force-sensing twin for holes (`w42-cloth-holes-wrench-20261202-001`). Score all pairs together.
    Done 2026-12-03, but evaluations on node holy8a28503 failed for infrastructure reasons (see the log). Wait for the
    builder's post-hoc re-evaluation before scoring. The table is `experiments/validation/w42-cloth/table.py`.
  - Third arm, Panda arm (user: "force sensing vs no force sensing vs panda arm"): requested from the builder on 2026-12-02.
    It covers the same 5 levels without the single-hole ones, and the runner launches it when the builder hands over configs.
    BLOCKED at the builder's feasibility gate (2026-12-02; branch worktree-agent-a24d5f11d20303ca4): the gripper squeezes
    0.05–0.09 N per finger against 0.26–0.47 N of cloth, and all 20 scripted pinches dropped it. The far edge is 5–7 cm out of
    reach, and the arm hides up to 63% of the cloth from the fixed camera. Waiting on the user's choice: stronger gripper,
    idealised pinch, push-only, or drop the arm.
    DROPPED by the user (2026-12-04, via the builder). Wave 42 stays force sensing vs no force sensing.
- [ ] **Wave 34 (real-time vs lock-step):** score each level on its wave 33 primary metric against that level's w33 control
  (pre-registration in the wave 34 log entry).
  - Marble compares against `w33-marble-heavy-hint-control-20261128-002`. That run is on BYCOST while w34 marble used the
    main key; only the key differs.
  - Behaviour already visible: the latch-out real-time agent sent bursts of 10–37 moves about 0.4 s apart from code, and
    requested `frames` after releases.
  - Real-time accounting: ticks that elapse while the model reasons are charged to the next action's `executed_ticks`.
- [ ] **Wave 35 (two-phase throw):** the result is in [level-designs/throw-basket-20261129.md](level-designs/throw-basket-20261129.md):
  28/30 in both arms, a ceiling.
  - B ran every task-phase throw in its reconstruction first.
  - B's Chamfer and COM errors are trivially 0 because the agents rounded to the level's round design values.
- [ ] **Wave 40 (sticky dough, two-phase skills vs model):** outcome JSON `experiments/validation/w40-dough/dough-outcomes-20261130.jsonl`
  (sapphire 65067555). Report IoU raw and normalised, (IoU − start)/(scripted − start), using the per-shape values in
  [level-designs/dough-shaping-20261130.md](level-designs/dough-shaping-20261130.md). Secondary metrics are listed in that doc.
  - Caveats (builder): stickiness is weak (2–4 particles per lift); the scripted shaper reads private state, so it is a
    feasibility point, not a ceiling; transient overlaps occur when dough is squeezed against the table; neither arm is told
    about sticking.
  - The primary IoU is coarse by design: 4 cm cells, 9-cell targets, about 0.1 IoU per cell.
  - Post-hoc secondaries (builder 7d48b95, labelled post-hoc in the evals card; the primary is unchanged):
    - `point_iou`: the same IoU over the 5×5 sample points of each cell.
    - `volume_iou`: sum(min(h, target)) / sum(max(h, target)), which penalises smears and lost dough.
    - File: `experiments/validation/w40-dough/dough-outcomes-20261130-secondaries.jsonl` (job 65068956).
    - volume_iou: skills 0.501, 0.287, 0.513; model 0.630, 0.370, 0.552. Model is higher in all 3 pairs.
  - model-2 **reached IoU 1.0, then degraded** (per-tick trace, job 65068595): it slid the whole lump onto the target in
    about 0.25 s of scene time (1.0 by t = 0.85 s), kept acting, and ended at 0.455 with 30% of the dough outside the area.
  - skills-2's primary IoU is lenient: 53% of its dough is off the table but the rest still covers 5 cells. Its volume_iou is
    0.287.
- [ ] **Wave 39 (toy bricks, two-phase skills vs model):** outcome JSON `experiments/validation/w39-bricks/bricks-outcomes-20261130.jsonl`
  (sapphire 64977579). Primary: fraction of target bricks correct. Also: complete, extra bricks, time to first correct brick,
  bricks per task minute. Caveats: placement tolerance is about 0.3–1.2 mm from 320×240 RGB-D; brick-on-brick clutch is about
  half of brick-on-baseplate (a MuJoCo artefact); no plates. skills-2 -001 ended 636 s early when the agent's own code sent
  NaN: superseded as an infrastructure failure by `w39-bricks-skills-2-20261130-002` (sapphire 64988136). Use -002 for
  that cell; done: -002 scored 2/4 and replaced -001 in the outcomes file.
- [ ] **Wave 37 (minimal harness, w36 skills arm rerun):** outcome JSON `experiments/validation/w37-throw/throw-outcomes-20261129.jsonl`
  (sapphire 64880151): 1/10, 10/10 and 9/10 in basket for seeds 1–3. Compare with w36 skills-k and model-k on the same seed,
  and report each run's local-simulation share of the run clock. It is a harness-framing contrast (prompt plus tool), not a
  single factor. The results explorer was unreachable on 2026-11-30, so this entry is the handoff.
- [ ] **Wave 36 (small basket):** compare with wave 35 pair by pair (same seeds, so the same basket positions).
  - Co-primary metrics: success rate, first-throw success, `throws_to_first_hit`.
  - Outcome JSON (sapphire job 64773091): `experiments/validation/w36-throw/throw-outcomes-20261129.jsonl`; wave 35's is
    `experiments/validation/w35-throw/throw-outcomes-20261129.jsonl`.

## Wave 39 toy bricks (user, 2026-11-30): READY TO LAUNCH after the user reviews the first requests; builder reports
- Level `panda_small/bricks` (press-fit LEGO-style bricks; clutch by contact only), design, texts, configurations and evals
  card: [level-designs/bricks-20261130.md](level-designs/bricks-20261130.md), docs/environments.md "Toy bricks". Check jobs:
  assemble `64932361`, probes `64932362`, physics `64933078` (all PASS), margins `64933469`; pytest `64933494` (91 passed).
  (The request said wave 38; that name is the CLM-context batch.)
- [ ] **User review first:** `experiments/validation/bricks-prompt/first-request-{A,B}.json` (system prompt, first user
  message, tools array of A-1 and B-1, from the OCI test `64935030`: 17 passed, 1 skipped = the tools-image test; the wave-37 minimal test passed on this image).
- [ ] **Launch** 6 two-phase runs (explore 3 h + task 1.5 h = 4.5 h wall, lock-step, Franka, RGB-D, movable camera,
  `[tools] channel` in both arms, gemini-4-neon on `GEMINI_API_KEY_BYCOST`, pool `gemini-bycost`, provider and budget holds):
  configs `experiments/configs/wave39-20261130/w39-bricks-{skills,model}-{1,2,3}.toml`, run IDs `<config stem>-20261130-001`.
  A-k (skills: minimal prompt with the bricks sentence, no reconstruction world, no metrics) and B-k (world model: phases
  prompt, reconstruction world in both phases, dynamics/chamfer/COM/objects) share task configuration k; run each pair in one
  allocation. New image record `experiments/images/trusted-image-isolated-bricks.json` (image job `64933877`: agent `bec5bea177aa…`, evaluator `afda781d1762…`; the harness
  changed: `[harness] scene`/`goal`). Wave 37's minimal rendering is byte-identical on it, so no baseline needs a rerun for
  the prompt; the throw waves ran on earlier records. From the repository root:

  ```sh
  export SIM2SIM_EXPERIMENTS_ROOT=/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments
  export SIM2SIM_TRUSTED_IMAGE_RECORD=$PWD/experiments/images/trusted-image-isolated-bricks.json
  sbatch -p sapphire -c 2 --mem 4G -t 0:30:00 --wrap 'for c in experiments/configs/wave39-20261130/*.toml; do .venv/bin/python -m sim2sim.cli experiment $c --id $(basename $c .toml)-20261130-001 --prepare-only --root $SIM2SIM_EXPERIMENTS_ROOT || exit 1; done'
  for k in 1 2 3; do sbatch -p sapphire -t 3-00:00:00 --export=ALL scripts/experiment-strict.slurm w39-bricks-skills-$k-20261130-001 w39-bricks-model-$k-20261130-001; done
  ```
- [ ] **Watch** in the first runs: `begin_task` vs the explore deadline; A never offered submit, MuJoCo or the fixture; B
  submissions in the explore phase; reset refusals in the task phase; how agents localise bricks and whether they press them
  (an unpressed brick does not count); plates are absent by design.
- [ ] **Outcome** after the runs (compute node): `sbatch -p sapphire -c 2 --mem 8G -t 1:00:00 --wrap 'PYTHONPATH=src
  .venv/bin/python -m sim2sim.bricks $SIM2SIM_EXPERIMENTS_ROOT/runs/w39-bricks-*-20261130-001'` (one JSON line per run:
  fraction correct, complete, extras, first-correct time, correct per minute, nearest misses). Report per the evals card.
- Known limitations: perfect-perception scripted feasibility only (agents must localise 16 mm bricks from 320x240 RGB-D and
  place within about 0.6–1.2 mm); MuJoCo's mass-scaled contact softness makes brick-on-brick clutch about half the
  brick-on-baseplate clutch; the re-grip of a seated 2x2 or 1x2 pulls it partly off.

## Wave 40 dough shaping (user, 2026-11-30): READY TO LAUNCH after the user reviews the first requests; builder reports
- **Level:** `panda_small/dough`, clay-like sticky dough: 116 particles with constant-force adhesion actuators. Design,
  history, texts and evals card: [level-designs/dough-shaping-20261130.md](level-designs/dough-shaping-20261130.md);
  docs/environments.md "Dough shaping".
- **Validation:**
  - physics battery: sapphire `64940082`, reproduced in `64987627`;
  - scripted feasibility and recovery: `64987627`. On every shape the start IoU is ≤ 0.2 and the scripted IoU is ≥ 0.64.
    Recovering from a deliberate mistake costs 95 s of scene time and leaves 0.35 IoU of the 0.69 lost;
  - OCI and focused tests: `64988382`, 58 passed and 1 skipped (the tools-image test, not opted in); after removing the
    sticking hint from B (*coordinator*), `64994773`: test_dough plus the wave-40 first-request OCI test, 9 passed;
  - `--prepare-only` smoke of all six configs: `64992136`, prepared.
- **Known limits:** transient particle overlaps up to 2.8 cm when the arm squeezes dough against the table;
  stickiness is only 2–4 particles per lift; simulation runs at 1.6–1.9 ms per 2 ms tick on a busy node.
- [ ] **User review first:** `experiments/validation/dough-prompt/first-request-{A,B}.json`, from OCI `64988382`.
- [ ] **Launch** 6 two-phase runs on image record `experiments/images/trusted-image-isolated-finite.json`. No dough-specific
  image change; the scorer runs on the host.
  - Setup: explore 3 h + task 1.5 h = 4.5 h wall, lock-step, Franka, RGB-D, movable camera, `[tools] channel` in both arms,
    gemini-4-neon on `GEMINI_API_KEY_BYCOST` (pool `gemini-bycost`), provider and budget holds, 64 GiB audit.
  - Configs: `experiments/configs/wave40-20261130/w40-dough-{skills,model}-{1,2,3}.toml`; run IDs
    `<config stem>-20261130-001`.
  - Arms: A-k is skills (minimal prompt with the dough sentence, no reconstruction world, no metrics). B-k is world model
    (phases prompt, reconstruction world in both phases, dynamics/chamfer/COM, the dough model constraints). They share task
    target k; run each pair in one allocation.
  - Place runs on netscratch (lab is at its cap). Expect about 26 KB of audit state per tick, one blob file per tick until
    compaction.

  ```sh
  export SIM2SIM_EXPERIMENTS_ROOT=/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments
  export SIM2SIM_TRUSTED_IMAGE_RECORD=$PWD/experiments/images/trusted-image-isolated-finite.json
  sbatch -p sapphire -c 2 --mem 4G -t 0:30:00 --wrap 'for c in experiments/configs/wave40-20261130/*.toml; do .venv/bin/python -m sim2sim.cli experiment $c --id $(basename $c .toml)-20261130-001 --prepare-only --root $SIM2SIM_EXPERIMENTS_ROOT || exit 1; done'
  for k in 1 2 3; do sbatch -p sapphire -t 3-00:00:00 --export=ALL scripts/experiment-strict.slurm w40-dough-skills-$k-20261130-001 w40-dough-model-$k-20261130-001; done
  ```
- [ ] **Watch** in the first runs:
  - simulation speed and audit growth;
  - `begin_task` vs the explore deadline;
  - whether agents find the work-area frame from the calibration, push in small bites or cut the lump, and use the
    scraper;
  - B's submissions and whether it plans before each task-phase motion.
- [ ] **Outcome** after the runs: `sbatch -p sapphire -c 2 --mem 8G -t 2:00:00 --wrap 'PYTHONPATH=src .venv/bin/python -m
  sim2sim.dough $SIM2SIM_EXPERIMENTS_ROOT/runs/w40-dough-*-20261130-001'`.
  - Report IoU raw and normalised, (IoU − start) / (scripted − start), with the per-shape values in the design note.

## Wave 35 basket throw (user, 2026-11-29): RUN AND SCORED; builder reports
- Level `panda_small/throw_basket` (check job `64645331` PASS), design, texts, seeds and evals card:
  [level-designs/throw-basket-20261129.md](level-designs/throw-basket-20261129.md), docs/environments.md "Basket throw".
- [x] **Launched** 2026-11-29 (sapphire 64653103/04/05); all six ended by `finish`. 6 two-phase runs (explore 3 h + task 1.5 h = 4.5 h wall, lock-step, Franka, RGB-D, movable camera,
  `sequence`, gemini-4-neon on `GEMINI_API_KEY_BYCOST`, pool `gemini-bycost`): configs
  `experiments/configs/wave35-20261129/w35-throw-{skills,model}-{1,2,3}.toml`, run IDs `<config stem>-20261129-001`. A-k
  ("skills", no reconstruction world) and B-k ("model", reconstruction world in both phases) share basket seed k; run each
  pair in one allocation. Image record `experiments/images/trusted-image-isolated-phases.json` (no image code changed since;
  `sim2sim.throw` is host-side only). From the repository root:

  ```sh
  export SIM2SIM_EXPERIMENTS_ROOT=/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments
  export SIM2SIM_TRUSTED_IMAGE_RECORD=$PWD/experiments/images/trusted-image-isolated-phases.json
  sbatch -p sapphire -c 2 --mem 4G -t 0:30:00 --wrap 'for c in experiments/configs/wave35-20261129/*.toml; do .venv/bin/python -m sim2sim.cli experiment $c --id $(basename $c .toml)-20261129-001 --prepare-only --root $SIM2SIM_EXPERIMENTS_ROOT || exit 1; done'
  for k in 1 2 3; do sbatch -p sapphire -t 3-00:00:00 --export=ALL scripts/experiment-strict.slurm w35-throw-skills-$k-20261129-001 w35-throw-model-$k-20261129-001; done
  ```
- [ ] **Watch** in the first runs: `begin_task` vs the explore deadline, the phase block reaching the agent, B submissions
  in the explore phase, A never loading a reconstruction (rejected by the controller), task-phase reset refusals.
- [x] **Outcome** (test job 64736114, `experiments/validation/w35-throw/throw-outcomes-20261129.jsonl`; sent to the
  builder, which reports to the user) after the runs (compute node): `sbatch -p sapphire -c 2 --mem 8G -t 1:00:00 --wrap 'PYTHONPATH=src
  .venv/bin/python -m sim2sim.throw $SIM2SIM_EXPERIMENTS_ROOT/runs/w35-throw-*-20261129-001'` (one JSON line per run:
  success rate, throws attempted, first-throw success, time per throw, basket position). Report per the evals card: A vs B per
  seed and pooled, plus B's reconstruction metrics.

## Wave 36 small-basket throw (user, 2026-11-29): RUN AND SCORED 2026-11-29 (sapphire 64741014/15/16)
- Wave 35 hit the ceiling (28/30 both arms). Wave 36 = the same six runs on `panda_small/throw_basket_small` (113.7 mm basket
  inside instead of 200 mm; check job `64738749` PASS: the scripted throw still lands 10/10 at every placement with 18–35 mm
  margin). Only environment, names and wave label differ from wave 35. Co-primary: success rate, first-throw success, throws to
  the first hit. See the design note's "Small basket" section and docs/environments.md.
- [x] **Launch** (image record `experiments/images/trusted-image-isolated-cable-phases.json`, built at 6c637df; check its OCI
  job `64737674` first). Run IDs `w36-throw-{skills,model}-k-20261129-001`, k = 1..3, each pair in one allocation:

  ```sh
  export SIM2SIM_EXPERIMENTS_ROOT=/n/netscratch/qianqian_lab/Lab/aejxie/sim2sim-experiments
  export SIM2SIM_TRUSTED_IMAGE_RECORD=$PWD/experiments/images/trusted-image-isolated-cable-phases.json
  sbatch -p sapphire -c 2 --mem 4G -t 0:30:00 --wrap 'for c in experiments/configs/wave36-20261129/*.toml; do .venv/bin/python -m sim2sim.cli experiment $c --id $(basename $c .toml)-20261129-001 --prepare-only --root $SIM2SIM_EXPERIMENTS_ROOT || exit 1; done'
  for k in 1 2 3; do sbatch -p sapphire -t 3-00:00:00 --export=ALL scripts/experiment-strict.slurm w36-throw-skills-$k-20261129-001 w36-throw-model-$k-20261129-001; done
  ```
- [ ] **Outcome:** `sbatch -p sapphire -c 2 --mem 8G -t 1:00:00 --wrap 'PYTHONPATH=src .venv/bin/python -m sim2sim.throw
  $SIM2SIM_EXPERIMENTS_ROOT/runs/w36-throw-*-20261129-001'` (now also prints `throws_to_first_hit`). Report vs wave 35 per pair.

## Cable tangles, wave 30 (user, 2026-11-24; built 2026-11-27): LAUNCHED 2026-11-29 on BYCOST (see log)
- [x] Launched (BYCOST variants in `experiments/configs/bycost-20261129/`) `experiments/configs/wave30-20261124/` (6 runs, n = 1): {base: 1 weld grasp + parameters.json, two: 2 weld grasps +
  parameters.json, mjcf: 1 weld grasp + scene.xml + parameters.json} × {C1 `cable_knot_single`, C2 `cable_tangle_pair`}.
  - gemini-4-neon, 14400 s `wall_only`, hold 129600, `provider_hold_seconds` 129600, no checkpoint hold, accounting-only caps,
    pool `gemini-20261124-cable` (wave name "Wave 30"). Weld grasp with wrench (force + torque), RGB-D, movable camera,
    sequence tool, lock-step, reference interaction, resets; metric `cable` (+ `chamfer`, `dynamics` in mjcf).
  - Image: `experiments/images/trusted-image-isolated-cable.json` (build `64254611`: agent `7ae9f6ebf599`, evaluator
    `ac1ee12a5de3` with `cable.py`). No baseline reruns: wave 30 has its own base conditions.
  - Validation: cable-check `64247810` passed both levels; OCI `64256750` 13 passed, 1 skipped (tools image), including
    `CableOCITests` (two welds grip and twist the cable through the strict controller; the evaluator scores the exact answer
    with zero error); non-OCI suite `64258996` 359 passed (the 1 failure, `test_tools`, is the worktree's missing segmentation weights);
    `--prepare-only` smoke `64260387` prepared.
  - **Launch image (2026-11-29):** the cable branch was merged onto main with two-phase runs and real-time options (924861d);
    launch with `SIM2SIM_TRUSTED_IMAGE_RECORD=experiments/images/trusted-image-isolated-cable-phases.json` (build
    `64736375` at 6c637df: agent `4dd359ddb9b0`, evaluator `fd1082141700`; OCI `64737674` 15 passed, 1 skipped, incl. `CableOCITests` and
    `TwoPhaseOCITests`; focused cable/phases/throw/harness/runtime/realtime/evaluation tests `64736591` 108 passed). The older
    cable record predates main's harness and must not be used.
  - Weakened premises (user, 2026-11-27): C2's traceability limit is 60% of the loop (seed 1 has a 20/36 run in one steep
    view); the weld-twist reference is asserted on C1 only (C2's free ends lie under strands). Material is very soft
    (EI = GJ 1e-5 N m²) and grippy (μ 2.0) so the tangle stays heaped and at rest.
  - Watch in the first runs: whether agents find and grip the ends (both visible to the fixed camera), the weld twist and the
    wrench torques they read, piece counts in the submission history (`cable.piece_count_correct`, `pieces_correct`), and
    evaluation time of the mjcf runs (96-segment chamfer and two end-lift probes; timeout 600 s).

## Wave 16 tunnel levels (user, 2026-11-08): standing review rules
- [ ] When the runs end or hold, review each automatically (audit progress notes, submitted models, `force_profile`):
  1. If an agent never probes or discovers that something is at the far end of the tunnel, rerun that condition with a
     hint in the task that the tunnel hides a mechanism (the original prompt never mentions it). The user's message read
     "do try to or discover"; it is interpreted as "do not", since hinting runs that already found it adds nothing.
  2. If runs reach their spend cap (budget hold) while still working on identifying the mechanism, resume all held wave-16
     runs with a raised cap, up to the 6 h wall budget they had from the start (`hold-decision.json`). Stop runs that are no
     longer working on it. Keep the $1000/ET-day rule for money spent after resuming.
  3. For reports, plot each run's ground-truth vs reconstructed force-position profile
     (`experiments/validation/plot-force-profiles.py`), the latch included (loading and unloading strokes are separate).
- The original task must stay complete: the agent should finish only when nothing differs between its model and the world.
- Status 2026-11-10:
  - [x] Holds reviewed: 7 resumed, 7 stopped (see the log).
  - [x] latch-franka and curved-franka finished at 6 h.
  - [x] In-run `force_profile` missed most candidates and was replaced by a pixel grasp:
    - agents build in shifted frames;
    - Franka candidates that include the robot first hid their bodies from `graspable_bodies`, fixed in `simulation.py`.
  - [x] Rescored and plotted waves 16–17 (206 submissions, job `59840356`).
  - [ ] Rebuild the image before any further tunnel wave: the probe changed again after image `b986371a2e38`.
  - [x] Wave 17 hinted reruns done; all 8 found the mechanism.
  - [x] Review and rescore `w17-nonlinear-grasp-hint-20261110-002` (job `59831896`; watcher running), which replaces the -001 run that was cut short.
  - [ ] Write the tunnel results report (by ablation: hint, sequence tool, Franka vs point grasp; with force-profile plots).
  - [ ] Scene fixes for any later tunnel wave:
    - the plunger hard stop is soft (an agent drove it to 39–60 mm against a 30 mm stroke; curved to 0.158 rad against 0.12);
    - a strong pull drags the "captive" collar out through the lip.

## Waiting on the user (do not start without an answer)
- [x] ~~Spring levels review~~ Launched 2026-11-06 23:20 UTC (wave 11, four levels, movable camera).
- [ ] **Lab-storage copy.** Copy finished runs from home to lab only after the user states lab quota headroom (details
  under "Comparisons at equal budget").
- [ ] **Results report for waves 7–9.** The 2026-11-04 report covers wave 6 and earlier. Rebuild with
  `experiments/validation/build-results-report.py` plus a new spec file when the user wants it.
- [x] ~~SAM-3D weights~~ Fetched and lock-pinned 2026-11-06; wave 12 (boat undirected/directed, assembly directed) launched.
- [ ] **Netscratch → lab:** replicates live on netscratch, which purges after 90 days. Copy them to lab after quota headroom is confirmed.
- [ ] Retro-score earlier final submissions with `friction`/`expert`/`policy_transfer` (needs a metrics override in
  `candidate_history` or `baselines`-style tool). This would show whether scale errors (lever ×0.33) matter downstream.

## Config-only ablations (no new infrastructure)
- [x] `movecam` (movable observation camera, 2026-11-06) vs fixed camera: run on a geometry scene (boat or assembly)
  and on a spring level, now that the option exists. Spring levels: wave 13 done (2026-11-07). Fixed camera was worse in
  both: Chamfer 0.5→3.6 and 0.7→1.3 mm, block-level stiffness ×1.01→×1.38. Done at n=3 (2026-11-07): movable camera better geometry 5/6 pairs and reliable
  block-level stiffness (3/3 within 15% vs 0/3); cluster COM unaffected. Boat/assembly:
  no detectable effect (n=1, within noise).
- [ ] Franka load sensing without effort: the position controller's joint sag acts as a scale (w11 agents used it). To
  ablate force information fully, also hide or quantize joint positions under load, or raise the controller gains.
  Needs a user decision before any change.
- [x] ~~Wrench (force sensing at the connect grasp) off vs on~~ Done: lever, spring, blocks, assembly, tetra (waves 2–3, 6–8).
  - damped_lever (hinge damping and friction loss)
  - random_assembly and blocks (COM)
- [ ] Prompt: "match appearance from all angles": random_assembly done (w2); primitive_boat still open
  (Chamfer, image_mse).
- [ ] Prompt: explicitly name the hinge parameters. Done on damped_lever (w1, w2, w3, w8); spring still open.
- [x] ~~Depth vs RGB~~ Done: random_assembly (w1), primitive_boat (w3, no gain).
- [x] ~~Tetrahedral cluster, colored vs `[perturbation] colors = "uniform_gray"`~~ Done (w2)
  (tests spatial memory).
- [x] ~~Panda arm vs ideal point grasp~~ Done on the hard lever (w3).
- [x] ~~Multiview: Panda `wrist_camera` plus fixed camera, vs fixed only~~ Done on panda_small assembly (w3).
- [ ] Vision vs proprio-only on more scenes. Every blind run must use
  `colors = "random"` canaries, and colors must be excluded from blind scoring.
- [x] ~~primitive_boat sandboxed baseline~~ Done (w3).

- [x] ~~Saturation~~ Hard variants used from wave 2 on: wave 1 recovered round-valued blocks/spring/lever exactly. Use `physics = "nonround"` hard
  variants for further contrasts on those scenes.
- [x] ~~Bug: `environments/panda/tetrahedral_cluster` starts with the Panda hand ~50 mm inside the top sphere at
  reset.~~ Fixed 2026-11-03 (cluster +0.2 m in y; Slurm 57300325: ≤1 mm reset penetration, nonround prepares).
- [x] ~~Wave 3 candidates~~ Run except boat all-angles: boat base vs all-angles, assembly without wrench, multiview (`panda_small` fixed vs
  fixed + wrist), boat with depth.

- [x] ~~Metric bug: per-primitive `density` reads geom densities only.~~ Fixed 2026-11-03: such densities are
  now gaps with `unavailable_reason` (explicit inertial, massless geom, visual-only geom with massless collision
  twin). Still open: deriving per-primitive masses from COM and total mass, and retro-scoring wave-1/2 tetra. A candidate that models a rigid
  cluster with a body `<inertial>` and massless collision geoms scores ~540% error even when correct.
  `w1-tetra-base-20261102-003` final: mass 15.007 vs 15 kg, COM error 0.3 mm. Mark density *unavailable*
  in that case, and derive per-primitive masses from COM and total mass where they are identifiable.
  This needs a trusted-image rebuild, because evaluation runs in the image. Retro-score wave-1 and
  wave-2 tetra submissions with `center_of_mass`.

- [x] ~~Canary colors: draw them far from common palette colors (red, blue, green, yellow, orange, gray),
  not only from the source. Score blind runs per object, matched by geometry, instead of the
  nearest color anywhere in the scene (`wave1-summary.py`).~~ Done 2026-11-03: `perturbation.PALETTE`
  (0.35 RGB) and geometry-matched per-object canary distances in `experiments/validation/run-summary.py`.

- [ ] Information-limited or hidden-physics scenes. Simulation-based fitting recovers any parameter whose
  signal is observable, so harder benchmarks must limit the signal (no wrench, occlusion, proprio-only on
  hinges) or add hidden dynamics.
- [ ] Assembly is noisy at n=1: across three baseline runs, final COM error ranges 0.004–0.028 m (7×) and
  Chamfer 0.014–0.019 m (wave 3c log entry). Assembly contrasts (depth, all-angles, segmentation) need ≥3 runs per arm
  before any claim. The hinge-wrench effect (75% vs exact; 1.97× common factor) is far outside the spread.
- [ ] After wave 3b: replicate the strongest effect (hinge wrench) on more hinge scenes and seeds, once
  the user allows replicates.

- [x] Hinge stiffness is now in the `hinges` metric (2026-11-03). It takes effect after the next image rebuild
  (`sbatch scripts/build-image.slurm`); rebuild before any spring run. `springref` is still unscored.
  w3-spring-hard stiffness was checked statically.

## Needs new infrastructure
- [x] Segmentation-model tool inside the image (MobileSAM, CPU, offline; tools image `ea7d5678…`). Wave 3c:
  the agent never invoked it. Next: a condition whose task says when segmentation helps (e.g., per-part
  masks for primitive fitting), and record tool calls per run as an outcome. The planning tool will need the same.
- [x] SAM-3D tool. SAM 3D Objects needs an NVIDIA GPU with ≥32 GB VRAM and gated Hugging Face checkpoints. GPU approved
  2026-11-05: a `kempner_gpu_priority` service (A100-40GB or RTX Pro 6000, never H100/H200), relayed by the controller, so
  agent containers stay CPU-only and offline. Merged 2026-11-05 (log 06:30); weights fetched 2026-11-06.
  Wave 12 (2026-11-07): 0 calls in 3 runs, even when the task said when it helps. Next, if wanted: a stronger
  instruction (e.g. "call sam3d on each part before modeling it") to measure the tool's effect, separately from whether agents choose it. Wave 15 (2026-11-07): with use required, 10 and 11 calls, all ok; Chamfer 14.7 mm (boat) and 12.6 mm (assembly) vs 10.0–19.7 mm across the no-call runs: no detectable effect at n=1. Not worth replicates unless meshes become a submission format.
- [x] Robot planning tools (2026-11-04): `tools/planning/plan.py` gains `grasp` (antipodal parallel-jaw candidates
  with pregrasp/approach), `linear` (Cartesian straight line) and `fk` (pose, contacts, clearance), adapted from
  RoboSimStudio (Apache-2.0; `tools/planning/NOTICE`). Tool files are mounted per run, so no image rebuild is needed. The
  planning task text changed, so a new planning condition is not comparable with `w4-panda-lever-hard-planning`.
- [x] Tactile-only observation mode (2026-11-04): `[simulation] tactile = true` (Panda) adds 3×3 finger-pad taxels plus
  whole-finger normal force; tactile-only = `rgb = depth = calibration = false` (`generate-waves.py` option `tactile`).
  Needs the main and tools images rebuilt before a strict run.
- [x] Friction-coefficient metric (2026-11-04): selector `friction`, geometry-matched per primitive, geom μ and the
  effective μ against the world support. Evaluator change: rebuild the images first.
- [x] Expert-manipulation video metric (2026-11-04): selector `expert`, `[[expert_trajectories]]` in the six
  point-grasp manifests (none for Panda yet); side-by-side MP4 per trajectory. Rebuild the images first.
- [x] Policy-transfer metric (2026-11-04): selector `policy_transfer`, CEM fling policy trained in the candidate and
  run in the source, against a source-trained oracle; `[[transfer_tasks]]` in five manifests (point grasp only).
  Rebuild the images first.
- [x] Metric normalization against trivial baselines (2026-11-04): `sbatch scripts/baselines.slurm experiments/runs/ID`
  writes `baseline-scores.json` (empty and bounding-box candidates); `sim2sim.baselines.normalize`. Scored for all 53
  reported runs (2026-11-05); not yet added to the results report. Score wave 10 and the replicates when they finish.
- [ ] Replicates (deferred by user). Both `physics = "nonround"` hard variants and `pose = "jitter"` (2026-11-04: one
  rigid planar offset ±3 cm and yaw ±15° of the object group) now exist. Pose jitter refuses hinged/welded objects
  and Panda scenes.
- [ ] Longer term:
  - deformables
  - hidden dynamics (balls or liquid in a container)
  - fluids
  - other agent models
  - other simulators
  - real-world inputs

## Prompt policy change (2026-11-03, user)
- [x] Agents must not be told to use up their wall time; they finish when they believe their model matches the reference.
  New task text `TASK_CONVERGE` (experiments/configs/generate-waves.py) and rewritten harness prompt/finish guard
  (examples/sandbox_agent.py) need the rebuilt images (main build job `57592918`, tools image after it). All results so
  far used the "use the full budget" prompt, so new ablations need their baselines rerun under the new prompt before comparing.
  Time to finish then becomes an outcome (when does the agent believe it is done?).

## Comparisons at equal budget (2026-11-04, user)
- [ ] Report every ablation at matched wall time (e.g. 2 h of 4 h) and at matched cumulative tokens, not only at the final
  checkpoint. Use `experiments/validation/checkpoint-index.py` (run on a compute node) and add both axes to the results report.
- [ ] Copy finished runs from home (hot storage) to lab storage one run at a time, after confirming the lab quota has headroom
  (2026-11-03 incident: a bulk copy filled the shared quota and killed 16 runs). The quota is not visible from the cluster
  (`df` shows the 2 PB filesystem; no `lfs`); ask the user for headroom before copying.

## Scale identifiability (2026-11-04, from the no-interaction results)
- [x] ~~Does one stated mass fix the scale?~~ Wave 6: yes for the spring (exact); blocks only anchor the named block.
  Wave 7: also exact for the no-interaction spring; the lever's mass/inertia/damping follow it, but friction loss stays 0.
- [x] ~~Lever friction loss 0 under the new prompt without force~~ Wave 8: with force it is exact; without force the hinge
  hint recovers it (×0.257 near the ×0.30 common factor). Friction is identifiable but overlooked without a hint (n=1).
- [x] ~~Lever with stated mass AND hinge hint~~ Wave 9: near-full identification without force (friction ×0.93) and
  no-interaction (friction ×1.18).
- [ ] Scale anchor via a second object: the stated red-block mass did not propagate to blue through collisions (×1.41).
  A "non-verbal" anchor is not possible without force sensing. Any anchor must be a stated mass, so the open question is
  propagation across bodies.
- [ ] Blocks mass ratio was lost under the new prompt without force sensing (old prompt recovered it). Replicate before
  claiming a prompt effect (n=1); it may just be noise.
- [ ] Agents default to round masses (0.1 kg, 0.2 kg) when the scale is unidentifiable. Report it as a behavior. Also
  check that their uncertainty is visible (do they say the scale is unknown?).
- [ ] The no-interaction and no-force ablations under the new convergence prompt, if the prompt changes behavior.
- [ ] Time to finish is an outcome under `TASK_CONVERGE`. Spring base finished at 56 min; lever base was exact at 40 min
  but kept testing to 235 of 240 min (n=1 each). Report it, and check what the agent was testing after it was exact.

## Wave 18 sealed boxes (user, 2026-11-13)
- [ ] Review holds with the wave 16 rule: resume toward 6 h while the agent is working out the box contents; otherwise
  stop.
- [ ] After the runs end:
  - compare the final models' composite CoM trajectories per probe (plots under `version-*/evaluation/artifacts`);
  - check whether each agent found a body inside, and its mass ratio;
  - inspect the models with the new property editor.
- [x] Fixed `test_dashboard_physics_tab_with_live_backend`: headless Chromium's virtual clock stalls with live Viser viewers, so the check now polls the page in real time. Inspector and dashboard 47 passed (job `60359870`).
- [x] Wave 19 (hinted marble boxes): `-001` is invalid (camera clipping). Of `-002`, heavy is valid (it inferred the ball) and equal is invalid (it carried the box around the camera). The equal rerun is `-003`, job `60555357`. Review holds as before: review holds under the same rule. After the runs, compare the
  CoM errors with wave 18 and with the solid-box baseline.
- [ ] The wrist camera is exempt from the covered-lens rule. Design a rule before using it with sealed boxes.

## Wave 20 (user, 2026-11-16): outside-start tunnels, point-grasp tetra/cube springs, 1D spring–mass(–damper), lighting ablation
- [ ] Launch when the three level builders report back:
  - tunnel_{spring,latch}_out: point grasp with wrench, RGBD, `sequence`, fixed camera.
  - tetra/cube spring levels:
    - point grasp without force, RGBD, movable camera, `sequence`;
    - the prompt stresses identifying the inertial properties of the cluster or cube and states that the spring is ideal;
    - give k in the spring + object levels, and the block mass in the + block levels.
  - msd_{spring,damper}_{visible,hidden}: point grasp with wrench, RGBD, movable camera, `sequence`.
  - All runs: 6 h visible budget with a 4 h wall checkpoint hold (new `checkpoint_wall_seconds`), plus the $44 hold.
- [ ] **Lighting ablation (user):**
  - The basic level of each family (tunnel_spring_out, tetra_spring, cube_spring, msd_spring_visible) gets a twin run
    whose prompt also gives the ground-truth lighting: the exact `<light>`/`<headlight>` MJCF from the scene.
  - Next report: does the given lighting reduce the time agents spend on lighting/appearance (share of wall time and
    of experiments, from progress notes and actions), and does that time go to the physics instead (physics metrics at
    matched time)? The user cares about physics, not appearance fitting.
- [ ] After launch: build the dex-hand tactile levels (Shadow Hand, no vision, resets; 4 objects; com + chamfer).
- [ ] **Cloth levels (user, 2026-11-16).** Being built in a worktree; merge when done.
  - Levels:
    - base square, uniform stiffness;
    - quadrant stiffnesses with uniform colours;
    - quadrant stiffnesses with quadrant colours;
    - quadrant stiffnesses with colours split by the diagonals;
    - an odd shape with random holes and cuts;
    - a centre circle hole with a stiff rim;
    - a centre circle hole with a soft rim.
  - Ground truth: a simple triangle mesh, modelled on "RoboSim studio" default cloths.
  - Evaluation:
    - a local stiffness map with the cloth laid flat;
    - drops onto a bar from random angles;
    - a drop with the centre over a cone;
    - videos of every evaluation.
  - Conditions: RGBD, `sequence`, movable camera, point grasp with wrench, no Panda.
- [ ] **Dex-hand levels.** Being built in a separate worktree (Shadow Hand fixture); merge when done.
- [ ] **Budget (user, 2026-11-16):** $2000 for 2026-11-16 only. From 2026-11-17, a HARD cap of $200 per ET day across all pools; spend after midnight ET from older pools counts toward the new day.
- [ ] Controller hang:
  - The controller waited 13 h on a crashed inference child (`ModuleNotFoundError`) and the wall watchdog did not end
    the run. Make `InferenceBroker.call` fail loudly when the child exits without replying, and check why `WallClock`
    did not fire.
  - Launches now freeze `src/` per job, which removes this trigger.
- [ ] **Node-packing hang (2026-11-16):** with three strict jobs (six runs) on one node, every run hung at its first
  candidate-change evaluation (pause plus evaluator step).
  - Find the cause: the shared per-UID nproc limit, or rootless Podman contention.
  - Until then, keep at most two strict jobs per node.
  - Make the controller fail loudly on a stalled pause or step launch.
  - Redo the lost replicates as the $200/day budget allows: cylinder, marble heavy and equal hint, spring-out,
    msd-spring-visible-lit, hand prism, offset-com and smooth.
- [ ] **Image-load hang (2026-11-17/18):** strict jobs on sapphire nodes holy8a24208 and holy8a26105 hung inside
  `podman-job.sh`/`load_trusted_image` for 10–12 h.
  - Add timeouts to the podman init and load (fail fast so Slurm frees the node), and log each step.
  - Find out what state on a node causes it (stale pause process or lock?).


