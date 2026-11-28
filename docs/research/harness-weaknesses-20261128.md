# Where the harness fails, and what to build: an independent analysis

sim2sim research note · 28 November 2026 · All strict runs through the completed 27 November batch

This is a fresh analysis. It does not build on the 27 November study (`physical-agent-harness-20261127.md`). Where the two agree or
disagree, that is noted at the end.

## Bottom line

The agents are competent at coding, fitting and simulation. They fail mostly at **science management**: deciding what could be
wrong, what to test next, whether a change made things better, and when to stop. The current harness is a plain tool loop. It leaves all
of that bookkeeping inside one long, self-conditioned context.

The largest losses come from four places:

1. **Closed hypothesis space.**
   - In 7 of 9 unhinted hidden-structure runs that were read in full, the agent measured the anomaly. It then explained it away with a
     nuisance parameter and spent hours fitting that parameter.
   - A one-sentence hint that "something is there" fixed 8 of 8 tunnel conditions. It added no capability. It only widened the hypothesis
     space.
2. **Stalled runs.**
   - The median run spends 49% of its wall time after its primary score is already within 10% of its final best.
   - The median longest stretch without a >10% improvement is 116 minutes.
   - Nothing in the loop provokes a new line of inquiry once the agent's own checks pass.
3. **Narrow validation.**
   - Agents validate on the trajectory they tuned against.
   - On dynamic probes, 5 of 30 runs ended more than 1.5× worse than their best checkpoint. Four runs had a >10× jump between consecutive
     submissions.
   - In one case, a friction change of 0.480 → 0.475 turned a 3.6 mm tilt-path error into 1,145 mm.
4. **Protocol failures that confound the model comparisons.**
   - 31% of Carbon turns and 15–19% of the 11-19/20 Neon and Hydrogen turns were `MAX_TOKENS` replies with no tool call.
   - Neon had essentially none from 11-24 on, on the same levels.
   - Inkling was text-only in 91% of turns.
   - Neon's median first submission is at 40% of the wall clock, Carbon's at 95%.

The best-supported fixes from recent agent research all **move epistemic bookkeeping out of the model's context into the harness**:
- automatic replay of the agent's own experiments against every candidate;
- a harness-owned ledger of rival hypotheses and unexplained anomalies, recited every turn;
- a fresh-context skeptic that sees raw data rather than the agent's narrative;
- context resets from that structured state instead of model-written summaries.

These are cheap to build on the existing `sequence`, `local_controller` and compaction code.

**Recommended build order:**

| # | Change | Targets | Size |
|---|---|---|---|
| 0 | Protocol hygiene: per-model `MAX_TOKENS` handling, forced tool call after a text-only turn, auto-submit at the wall deadline as at a budget stop, a correct termination label | protocol failures, confounded model comparisons | hours |
| 1 | Automatic experiment registry + replay table on every load/submit, with a knife-edge (perturbation) check | narrow validation, regressions | 1–2 days |
| 2 | Harness-owned hypothesis/anomaly ledger, recited each turn, with an invariance-test rule for new fitted parameters | closed hypothesis space | 1 day |
| 3 | Fresh-context skeptic call on each submission and at plateaus; replaces the one-shot finish guard | fixation, plateaus, overclaiming | 1 day |
| 4 | Coverage map from the registry (directions, ranges, speeds, timescales, repeats, releases) | unexplored regimes | 1 day |
| 5 | Context reset from structured state instead of summary + last 8 turns | self-conditioning, summary decay | hours, after 1–2 |
| 6 | k parallel fresh attempts with cross-prediction selection (at matched tokens) | plateaus, variance | orchestration only |

Items 0–2 are the minimum. They are generic (no level knowledge) and use only public data the agent already collected.

---

## 1. What was analysed

**Population:**
- 478 strict IDs: `execution_mode = strict_oci`, nothing from `excluded-runs.json`.
- 391 started. 381 have at least one model turn.
- 105 started runs have no `termination.json`. These were killed by quota or outages, and they are excluded from the finish statistics.

**Four independent passes:**

1. **Quantitative scan.**
   - Covers every started run.
   - Audit envelopes only, never blobs. Slurm `test` job 64393918.
   - Per-turn time split (model latency, physical actions per world, bash, load/submit), submission dynamics, compaction, the finish guard,
     provider errors.
2. **Qualitative trace reading.**
   - 26 runs reconstructed from their audits (Slurm `test` job 64393500): model text, tool calls, every compaction summary, and private
     scores per submission.
   - The sample spans astra, Neon, Carbon, Hydrogen and Inkling, and both failures and successes.
3. **Dynamic-metric check.**
   - Final versus best `trajectory_mean_error_m` over every submission's `evaluation.json`.
   - `metric-history.json` holds only static scores, so pass 1's "primary metric" for hand and box levels missed the dynamic probes.
4. **Web research.**
   - Two literature passes: LLM-agent harness design, and LLM agents that learn world models and design experiments.
   - The research agents opened each cited abstract or post.
   - Many 2026 items are unreviewed preprints. Treat their numbers as indicative and spot-check before citing externally.

**Scripts, CSVs and the 26 run timelines:** `experiments/reports/harness-analysis-20261128/` (gitignored, researcher-only):
- `quant/runs.csv`: one row per run, about 150 columns.
- `quant/subs.csv`: one row per submission transition.
- `dyn/dyn.csv`
- `qual/tl/*`

**Confounds that limit every comparison below:**
- **Model is confounded with wave.** astra ran waves 1–22 and Neon mostly 23–32. All five models appear together only on the "hard five"
  levels.
- **Conditions are n=1.**
- **The prompt changed at wave 6.**
- **Wrench-bug runs.** 30 runs got wrong wrench readings. Excluding them changes no submission statistic.
- **Sample selection.** The trace sample was selected towards known failures. Its frequencies describe the sample, not the population.

### A bookkeeping error that affects existing reports

`termination.json` reports `reason = agent_finish` both when the model calls `finish` and when the harness ends the session at the
6-minute reserve (`examples/sandbox_agent.py:417-421` calls `client.finish()` itself). Among started runs:

| Model | Model called finish | Harness auto-end at reserve | Budget stop |
|---|---|---|---|
| astra (230) | 61 | 52 | 67 |
| neon (132) | 44 | 7 | 2 |
| carbon / hydrogen / inkling | 1 / 4 / 0 | 4 / 2 / 3 | 0 |

The experiment log's "agent finish" therefore overstates voluntary finishing, especially for astra. The same deadline path also **does
not submit unsubmitted project changes**, which `budget_stop` does. Example: `w23-fixture-rubber` had 0 submissions at its 4 h checkpoint.
It submitted a near-oracle predictor (CRPS 13.1 mm vs oracle 11.7) only because the orchestrator resumed it. A deadline at that point would
have scored nothing.

---

## 2. The weaknesses, ranked

### W1. The hypothesis space closes on what is visible; anomalies are absorbed into nuisance parameters

**What happens:** the agent measures the anomaly, then explains it with a static fudge, for example:
- a fixed COM offset;
- contact softness;
- adhesion;
- solver settings;
- "controller conventions".

It fits that fudge for hours and never tests whether it stays constant across conditions.

**Evidence:**
- **`w16-latch-grasp-seq`.** It measured −1.9, −3.8 and −5.9 N at +4, +5 and +6 cm (a clean spring), then −522 N.
  - At 1:14 it wrote: *"The inward push reaches a strong stop near the housing entrance."*
  - The audit shows the plunger fully compressed and the latch toggled.
  - At 2:13 its summary celebrates an inertia fit with cost 2.5e-27. At 3:16: *"I'll fit the surface illumination."*
- **`w16-nonlinear-grasp`, `w16-damper-grasp`.** Every probe was an outward pull or collar fitting. Four point-grasp runs never touched
  the plunger, and six spent their whole budget on the stick, collars and lip.
- **`w18-marble-equal` and `w18-marble-heavy`.**
  - Both noticed the off-centre load within 45 minutes and modelled it as a fixed COM offset: *"I'll add an explicit center of mass."*
  - They then swept adhesion, solver and collision settings.
  - Their final models score worse than a solid empty box on the dynamic throws.
- **`w32-bottle-contents-1grasp`.** It never named a lock mechanism. It modelled the cap as a compliant second body and the contents as
  12 beads, and it never opened the bottle.

**Contrast:**
- **All 4 hinted reruns that were read** ran a discriminating test within minutes. The hinted marble at 0:25: *"This distinguishes a fixed
  off-center mass from contents that move under gravity."*
- **The unhinted `w18-cylinder`** succeeded the same way. It noticed that *"the load shifts with tilt in a way that could indicate a movable
  internal mass,"* then ran an orthogonal tilt to check, and audited whether the effect was a pose artefact.
- **The successful bottle run** wrote its rival mechanisms at 0:06 (*"unlocked (bayonet or quarter-turn) or still locked (push-and-turn or
  multi-turn screw)"*) and opened the cap at 0:12.

**Reading:** the single clearest difference between success and failure was whether the agent wrote down a rival hypothesis and tested
it. The amount of data mattered less. The hint helped by widening the hypothesis space; it added no skill.

**Literature:** this failure is universal, not specific to our levels.
- DiscoverPhysics agents "lock in a candidate law early and refine its parameters rather than revise"
  ([arXiv 2605.26087](https://arxiv.org/abs/2605.26087)).
- RE-bench agents "make stubborn and incorrect assumptions" and do better with periodic context wipes
  ([Wijk et al. 2024](https://arxiv.org/abs/2411.15114)).
- LLMs choose confirming tests in Wason-style tasks. Asking for counterexamples raised discovery from 42% to 56%
  ([Failing to Falsify](https://arxiv.org/abs/2604.02485)).
- Code tools made strong models explore less on NewtonBench ([arXiv 2510.07172](https://arxiv.org/abs/2510.07172)).
- Domain priors hurt on BoxingGym because models did not revise them ([arXiv 2501.01540](https://arxiv.org/abs/2501.01540)).
- AutumnBench models keep rules even while acknowledging contradicting observations
  ([arXiv 2510.19788](https://arxiv.org/abs/2510.19788)).

### W2. Runs stall: long plateaus, effort sinks, nothing provokes a new line of inquiry

**Data, primary metric, 249 runs with at least 2 scored submissions:**
- **Median 49% of wall time after convergence.** That is time after the primary score is already within 10% of its final best. 93 of 249
  runs spent at least half their time this way.
  - Worst families: marble 0.81, lever 0.75, tetra 0.73 of the run.
  - `w16-latch-grasp` was within 10% at minute 14 of 5.9 h. `w18-marble-heavy` was within 10% at minute 26 of 6 h.
- **Late best, long plateaus.** The best score arrives at a median of 70% of wall time. The median longest plateau is 116 minutes.
- **Little late improvement.** Of the 129 runs that used their whole budget, only 34 (26%) improved by >10% in the final quarter.

**Where the plateau time goes (trace sample):**
- **Precision on what is observable** (inertia, geometry, lighting) while the dominant discrepancy stays open. Appearance and lighting
  words made up 21–44% of astra turns, and 59% in `w22-cloth-base`.
- **Hold reviews kept finding the same drift.** The 11-16 reviews stopped six runs that were on lighting or headlight fitting. The lighting
  ablation cut appearance notes without changing final physics.
- **Model latency dominates.** It takes about 48% of wall time (Neon 59%, Carbon 91%). There are 1.09 tool calls per turn, so nothing
  runs while the model thinks.

**Reading:** the agent's own checks pass, so it polishes. Plateau time is the single largest pool of unused budget. It is better spent on
adversarial testing (W1) or on independent attempts (R6) than on more of the same context.

### W3. Validation is narrow, so dynamic regressions go unnoticed

**Static metrics are fine:**
- On primary static metrics (mostly Chamfer, force profile, parameters), the last submission is the best in 167 of 249 runs.
- Final is more than 1.5× worse than best in only 16 of 249 (6.4%).
- Choosing which checkpoint to submit is not the weak point there.

**Dynamic probes are not:**
- Of 30 runs with at least 2 dynamic-scored submissions, 5 (17%) ended more than 1.5× worse than their best. Four had a >10× jump between
  consecutive submissions.
- **`w25-hand-spiky`.** Submission 4 changed only μ from 0.480 to 0.475 (*"88/107 exact"*). The tilt probe went from 3.6 mm to 1,145 mm
  (the object fell). The agent: *"Submission #4 confirmed optimal."*
- **`w25-hand-spiky-control`.** Submissions 2–6 were near 1.5 m on the tilt; submissions 7–8 were 53 mm.
- **`w25-hand-smooth-mesh`.** Tilt error went 13 → 1,892 → 1,032 → 7 mm.
- **`w17-nonlinear-grasp-hint-002`.** Force RMS went from 2.6 N to 483 N after the agent checked one release trajectory.
- **COM.** Final is more than 1.5× worse than best in 22 of 169 runs (13%).
- **Bimodal caveat.** The hand tilt probe is held-or-dropped, which amplifies small differences. That is itself the point: these outcomes
  are knife-edge, and nothing warns the agent.

**Contributing causes:**
- **The reconstruction world is used little.**
  - 35 of 266 scene runs never advanced it.
  - The median reconstruction:reference tick ratio is 0.40 (astra 0.53, Neon 0.19).
  - Neon's median time to its first reconstruction action is 96 minutes.
  - Agents check in their own offline replicas, which can be wrong. In `w17-nonlinear` the note *"controller move may interpolate"*
    survived four compactions, untested for four hours: *"old local tests used instantaneous mocap movement, causing wrong fits."*
- **Static success is a poor proxy.**
  - The wave-10 assembly predicted a 12 mm miss and missed by 146 mm.
  - All 11 cloth runs matched the 16-point lift test within 5% while holes-and-cuts drop shape was 11 mm off.
- **The same pattern appears outside our project.**
  - "Right look, wrong physics" in WorldSolver ([arXiv 2610.08720](https://arxiv.org/abs/2610.08720)).
  - Continuous-physics code world models predict at 0.40 versus 0.91 for discrete ones, with errors clustered on rare events
    ([CWMB, arXiv 2405.15383](https://arxiv.org/abs/2405.15383)).

### W4. Stopping is uninformed; the finish guard is a speed bump

**The guard does not change outcomes:**
- It fired in 66 runs, with a median of 137 minutes left. Runs ended a median of 13 minutes later.
- Only 1 of 65 improved its primary score by >10% afterwards. 8 ran no physical action at all.
- Compliance is perfunctory. Hydrogen cloth-holes listed two unvalidated items, ran one, then said *"No unvalidated discrepancies remain."*
- `w24-die-grasp` claimed *"every physical and algorithmic assumption checked."* Its final Brier was worse than its own submission 4, and
  that choice rested on a 0.705 vs 0.710 difference inside its own ±0.011 seed spread.

**Overclaiming:**
- Neon overclaims. astra usually hedged accurately (for example, *"the exact hidden contents are not uniquely identified"*).
- The literature agrees that self-reports cannot be trusted for this. Agents predicted 73–77% success against true rates of 22–35% on
  SWE-bench Pro, with AUROC 0.51–0.64 ([Kaddour et al., ICLR 2026](https://arxiv.org/abs/2602.06948)).

**But pushing agents to keep going is not the fix.** Late work rarely helps (26% improve in the final quarter), and the user's finish
policy is right: an agent that matches should stop. The fix is to make the stop decision **informed**:
- by measured replay error (R1);
- by an outside skeptic (R3);
- by a coverage map (R4).

Time freed by earlier, justified stops can fund independent attempts (R6).

### W5. Protocol failures in non-astra models, which also confound the model comparisons

**Truncated replies (`MAX_TOKENS`) with no tool call:**
- 623 of 624 Gemini `MAX_TOKENS` replies carried no tool call. All runs used the same `max_output_tokens = 16384` and medium effort.

| Model, period | `MAX_TOKENS` turns |
|---|---|
| Carbon (11-23 to 11-25) | 243 / 775 (31%; 23% of its wall time) |
| Hydrogen (11-19/20) | 147 / 953 (15%) |
| Neon, hard five (11-19/20) | 233 / 1,198 (19%); up to 108 / 159 in `w21-hand-smooth-mesh-neon-20261120` |
| Neon, same hard levels (11-25 on) | 0 (for example 0 / 330, 0 / 198) |
| astra | 0 / 61,256 |

- The broker's Gemini request (`runtime.py:1174-1175`) did not change in that window. So the change is most likely provider-side, or in
  how thinking tokens count toward `maxOutputTokens`. Carbon was still affected on 11-25.
- **Consequence:** the 11-20 Gemini-vs-astra comparison and the Carbon comparison measured models that lost up to a fifth to a third of
  their turns to a transport artefact.

**Text-only turns:**
- Inkling was text-only in 91% of 3,570 turns, with a longest streak of 690 turns (116 minutes). It made 0 submissions in 5 of 5 runs.
  Typical reply: *"Let me try the camera tool now."*
- Carbon hand: 84 of 127 turns text-only, each about 10 minutes.
- The fixed "No tool was called" nudge never broke a loop.

**Late first submissions:**

| Model | Median first submission (share of wall) | First submission after half the wall |
|---|---|---|
| astra | 11% | 1% of runs |
| Neon | 40% | 31% of runs |
| Carbon | 95% | 5 of 6 runs |

The fixture-rubber summaries repeat *"Must submit an initial checkpoint soon"* from 2:28 to 4:56 before it submitted.

**Errors are not the problem:** harness schema errors were zero, and controller rejections about 1.3 per 100 turns.

### W6. Memory degrades, but the measured harm is small (so far)

**Coarse metrics show nothing:**
- 279 of 381 runs compacted at least once (median 2, max 19).
- The next submission regressed in 5.6% of transitions that crossed a compaction, against 3.7% otherwise. That is within noise.
- Exact repeats of whole experiments were *rarer* after compaction.

**Summaries do decay, though:**
- astra's successive summaries become telegraphic: characters per space go from 9 to 30 (*"Currentrampcontrollercheckpoint8(…),excellent.
  Sameafterdeepinsertion=>NOTlatch."*).
- Open questions linger across compactions (the interpolation note in W3).
- Neon re-reads `NOTES.md` within 5 calls of a compaction in 49% of cases, astra in 94%.

**The literature says the harm is real but subtle:**
- Context rot from length alone, even with perfect retrieval ([Chroma 2025](https://www.trychroma.com/research/context-rot);
  [arXiv 2510.05381](https://arxiv.org/abs/2510.05381)).
- Self-conditioning on one's own earlier errors ([arXiv 2509.09677](https://arxiv.org/abs/2509.09677)).
- Collapse of repeatedly rewritten summaries: 18K → 122 tokens, scoring below no memory at all
  ([ACE, arXiv 2510.04618](https://arxiv.org/abs/2510.04618)).

**Reading:** this is not the bottleneck by itself. Once a harness-owned state exists (R1, R2), replacing summary-compaction with a reset
from that state is nearly free and removes the fixation carrier.

### W7. Stochastic levels: noise is over-read

In 2 of 2 predictor traces the agent over-read small samples:
- Fixture-rubber chased an "ultra-low variance" from 5 trials. About 40 provider summaries open with "hold on a second!".
- The die run selected a version on a difference inside its own seed spread.

The predictors themselves are decent: all four die runs beat the empirical Brier baseline. The gap is statistical discipline, not
modelling.

### What is *not* a weakness

- **Tool-call schema errors and controller rejections:** both rare.
- **Checkpoint selection on static metrics:** the last submission is usually best.
- **Tool use when tools sit in the agent's normal path.** The local controller took 66–82% of tool calls in wave 25. Tools that are offered
  but optional (MobileSAM, SAM-3D) go unused, a pattern that matches "Agents Explore but Agents Ignore": injected solutions were found in
  79–81% of runs but used in only 37–50% ([arXiv 2604.17609](https://arxiv.org/abs/2604.17609)). The lesson is to put tools in the path.
  Offering more tools does not help.
- **Geometry.** It is already at millimetre level on most levels.

---

## 3. What the research says works, in one paragraph

Across coding agents, scientific agents and world-model learners, the same pattern recurs:

- **Generation is cheap and selection is the bottleneck.** Coverage rises with samples while unverified selection plateaus
  ([Large Language Monkeys](https://arxiv.org/abs/2407.21787)).
- **Execution-based checks are what close that gap.**
  - Agentless's reproduction tests: 27% → 32% on SWE-bench Lite ([arXiv 2407.01489](https://arxiv.org/abs/2407.01489)).
  - R2E-Gym's hybrid verifier: 51% ([arXiv 2504.07164](https://arxiv.org/abs/2504.07164)).
- **Self-critique without external feedback is weak or harmful** ([Huang et al.](https://arxiv.org/abs/2310.01798);
  [Stechly et al.](https://arxiv.org/abs/2402.08115)).
- **A separately tuned, skeptical evaluator is "far more tractable"** than making the generator self-critical
  ([Anthropic, harness design for long-running apps, 2026](https://www.anthropic.com/engineering/harness-design-long-running-apps)).
- **Judges anchor on the narrative they are handed.** A single false note overturned up to 40% of correct verdicts
  ([arXiv 2611.05662](https://arxiv.org/abs/2611.05662)). So reviewers should see raw data, not the agent's story.
- **For world-model learning, the methods that beat plain LLM agents keep rival models and their evidence outside the context.** They score
  those models by prediction on logged interactions, and they choose experiments by where the rivals disagree:
  - MDA: RMSLE 0.033 vs 0.750 for an LLM-only agent ([arXiv 2608.09696](https://arxiv.org/abs/2608.09696));
  - BED-LLM ([arXiv 2508.21184](https://arxiv.org/abs/2508.21184));
  - PoE-World ([arXiv 2505.10819](https://arxiv.org/abs/2505.10819));
  - Schema: replay the whole interaction history after each edit ([arXiv 2609.39140](https://arxiv.org/abs/2609.39140)).
- **Fresh contexts beat accumulated ones** for long tasks: RE-bench's 30-minute wipes, and Anthropic's resets with structured handoff files
  ([effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)).
- **Parallel independent attempts pay off only together with a verifier.** MLE-bench pass@8 is about 2× pass@1
  ([arXiv 2410.07095](https://arxiv.org/abs/2410.07095)).

---

## 4. Recommendations

Every item below uses only data the agent already obtained through the public interface, its own candidates and public robot geometry. No
source model, private score, hidden pose or contact enters the agent. Each item applies identically to every condition, so ablations stay
clean. Items are ordered by expected value per unit of effort.

### R0. Protocol hygiene (do before any further model comparison)

1. **`MAX_TOKENS` with no tool call.** Raise the output ceiling for all models.
   - astra never came close to it, so its arm is unaffected and the "same config" rule holds in effect.
   - Count these turns as their own category in reports.
   - Re-running the hard-five Carbon (and optionally the 11-20 Neon and Hydrogen) under the raised ceiling would make the model comparison
     interpretable. That is a user decision (a rerun, not a replicate).
2. **Forced tool call after a text-only turn.**
   - On the next call, set `tool_choice = "required"` (OpenAI-compatible routes, and llama.cpp's grammar-constrained tool calls for
     Inkling), or Gemini `functionCallingConfig.mode = "ANY"`.
   - Exempt the compaction turn, which must be text.
   - Do not use this on providers that reject forced tool choice with extended thinking (Anthropic Opus/Sonnet 5.5 do).
   - This is deterministic: it is not a repair fallback. Report text-only turns before and after.
   - For Inkling, the decisive metric is valid useful submissions, not call validity.
3. **Auto-submit at the deadline.** The wall-deadline path should submit unsubmitted project changes exactly as `budget_stop` does. The
   termination record should distinguish `model_finish` from `harness_deadline`.
4. **First-submission reminder.** Add the share of wall time elapsed and the submission count to the remaining-time stamp, for example
   *"0 submissions; 45% of wall time used."* This is information, not a hint.

### R1. Automatic experiment registry and replay table ("CI for the model")

**What it is:**
- **Automatic recording.** The harness records every reference-world episode: actions from the last reset or a recorded starting
  observation, plus the non-image observations (and image paths). It already does half of this for `sequence`. The agent does not opt in.
- **Replay on every `load_reconstruction` and `submit`.** The harness replays the registry against the candidate in the exact public
  replica (`local_controller`, generalised from the hand to every embodiment; this costs no reference ticks). It returns a compact table:
  - per-episode residual by channel, in physical units;
  - first divergent event (for example *"candidate contact at step 21; reference unloaded through step 24"*);
  - delta versus the best previous candidate;
  - a list of episodes that got worse.
- **Knife-edge check.** Re-run the replay with each fitted parameter perturbed by a small amount, for example ±2% on friction, mass and
  `solref`. Flag any episode whose outcome changes qualitatively: contact gained or lost, held or dropped, latched or not.
  - The 0.480 → 0.475 friction change on the hand would have been flagged before submission.
  - The agent still decides what to do with the flag.
- **Reserved holdout.** The harness sets aside a random 20–25% of episodes. Their residuals count in the table only as an aggregate, so
  the agent cannot fit to them. This gives an honest public validation number for comparing checkpoints and for deciding to stop.

**Why:**
- W3 (dynamic regressions, little use of the reconstruction world, untested replicas).
- W4 (stopping without measurement).
- It is also the substrate for R2–R4 and R6.
- Precedent: Agentless, Schema, CWMB's held-out-trajectory scoring, Vid2Sid's best-so-far.

**Notes:**
- Keep "the last submission counts" so the deliverable semantics are unchanged. The table makes regressions visible and leaves the decision
  to the agent.
- A best-so-far auto-submit would be stronger, but it changes the task. Treat it as an ablation, not a default.
- Image episodes: replay non-image channels first, then depth or silhouettes.

### R2. Harness-owned hypothesis and anomaly ledger, recited every turn

**What it is:**
- **A `ledger` tool.** It edits a JSON file, `/workspace/LEDGER.json`, with an append/edit-field interface. It is JSON because models
  overwrite JSON less readily than Markdown (Anthropic's long-running harness). The ledger holds:
  - **hypotheses**: id, mechanism in one sentence, status (open / supported / refuted), and the experiment that would discriminate it from
    each rival;
  - **anomalies**: an observation the current model does not reproduce, with its age in minutes and its resolution;
  - **fitted nuisance parameters**: parameters introduced to absorb a residual, each with whether it was tested under a *different*
    condition.
- **Seeding rules.**
  - Before the first submission, the ledger needs at least 3 hypotheses for the dominant behaviour.
  - At least one of them must posit structure not directly observed.
  - Any residual in the R1 table above the agent's own repeat-noise is auto-added as an anomaly.
- **Recitation.** After every tool result, the harness appends a 5–10 line summary: open hypotheses, the oldest unresolved anomaly,
  untested nuisance parameters, the best replay score so far and the elapsed share of wall time. This is the Manus "recitation" pattern.
- **Finish gate.** `finish` with open anomalies or untested nuisance parameters returns the list. A justified "cannot resolve" entry is
  allowed. This replaces the generic guard text with something checkable.

**Why:**
- W1: the success/failure divide in the traces is exactly whether a rival was written down and tested.
- The invariance rule targets the observed failure directly: a COM offset that should move with tilt, or a "strong stop" that should not
  depend on push history.
- Precedent:
  - Chamberlin's method of multiple working hypotheses (1890) and Platt's strong inference (1964);
  - Hypothesis Search (ARC 17% → 30%);
  - EvoBelief's pre-registered falsification criteria;
  - BED-LLM's finding that beliefs updated only in context become inconsistent.

**Fairness caveat:**
- "One hypothesis must posit unobserved structure" is a generic prior, not a level hint. It does still change unhinted conditions.
- Run it identically in every arm.
- Include negative-control levels (a plain solid box, a tunnel with no mechanism) to measure invented latches and contents.

### R3. Fresh-context skeptic on each submission and at plateaus

**What it is:**
- **Trigger and input.** On every `submit`, and whenever R1's best replay score has not improved by more than 10% for 45 minutes, the
  harness makes one extra model call with a fresh context. It sees:
  - the task statement;
  - the current MJCF;
  - the R1 table;
  - the R4 coverage map;
  - the ledger's anomalies and nuisance parameters.

  It does **not** see `NOTES.md`, the summary or the conversation.
- **Instruction.** Name the three experiments most likely to break this model, the regimes never exercised, and any residual explained by
  a fudge parameter.
- **Delivery.** The reply is delivered as a user message. Its items are added to the ledger as hypotheses or anomalies.
- **Same model as the agent** (for clean model comparisons). It cannot act: it only proposes.
- **Replaces the one-shot finish guard.** An early `finish` triggers the skeptic.

**Why:**
- W1, W2, W4.
- Self-critique in the same context is weak and anchors on its own story. Separate skeptical evaluators work. Narratives bias judges, so
  give raw data.
- In our data, a single sentence from outside (the hint) was enough to flip 8 of 8 tunnel conditions. The skeptic is a generic, data-driven
  version of that outside sentence.

**Cost:** about 5–10 calls per run, a few percent of tokens. Charge them to the run's clock and token count.

### R4. Coverage map

**What it is:**
- **Computed from the registry, no model needed.**
  - For each controllable DOF and direction: maximum excursion, maximum load, speeds used.
  - Count of releases, drops and tilts in each axis.
  - Repeats from identical starts, wait-and-watch episodes, and the longest horizon.
- **Shown in the recitation and to the skeptic.**
- **A small library of generic `sequence` templates:** ramp-hold-release, reversal, the same excursion at two speeds, repeat without
  reset, tilt in two axes, wait-and-watch.

**Why:**
- W1, W2.
- In wave 16, *"into-housing direction: 0 mm excursion"* would have been glaring in four runs that never pushed.
- AutumnBench humans spend about 25% of actions on resets and no-ops; models spend under 7%.
- DiscoverPhysics failures came from probing a single timescale.
- System identification has long relied on persistently exciting inputs (Swevers et al.; ASID).

**Fairness:** the map reports what the agent did. It never says what exists. Embodiment-restricted conditions keep their restrictions
because the map is computed from permitted actions only.

### R5. Context reset from structured state

**What it is:** at the compaction threshold, start the next context from:
- the system prompt and task;
- the ledger;
- the R1 table and the submissions with their replay scores;
- the coverage map;
- a file index;
- a short model handoff (at most 2K characters);
- at most 2 recent turns.

This drops the 8 verbatim turns and the free-form summary as the primary memory. Also test lowering the threshold from 100K to about 50K
tokens. 100K is well into the context-rot regime.

**Why:** W6 and the self-conditioning carrier of W1. The data show no gross compaction harm, so do this only after R1–R2 exist; it is then
nearly free.

### R6. k parallel fresh attempts with cross-prediction selection

**What it is:**
- Run k = 2–3 independent agents on the same hidden scene, each with its own reference world.
- Select the final model by **cross-prediction**: each agent's registry is held-out data for the others' candidates.
- Optionally, give a final short "merge" agent the union of registries.
- This is purely orchestration on top of R1.

**Why:**
- W2: about half of each run is plateau, and the best score arrives at 70% of wall time. Independent restarts plus verified selection beat
  one long context when a verifier exists.
- It also yields the run-to-run variance our n=1 design lacks.
- Compare to a single agent at **matched total tokens**.

**Note:** this needs user approval, because it is effectively replicates within a condition.

### Smaller items worth doing

- **Statistics helper for stochastic levels.** Bootstrap confidence intervals over repeated trials, and per-setting baselines. Surface it
  automatically in the predictor's replay table rather than offering it as an optional tool (W7).
- **Identifiability readout in the R1 table.**
  - A finite-difference sensitivity SVD of the replayed observations with respect to the candidate's fitted parameters. Report flat
    directions, for example *"mass scale and k are jointly unconstrained by your data."*
  - This targets the mass/stiffness scale ambiguity.
  - Precedent: [LLM-IDEA](https://arxiv.org/abs/2610.11253), ASID.
- **A per-category time readout** in the recitation (physics / geometry / appearance), from the agent's own status tags. This is optional;
  try it only if R2–R3 leave the appearance sink in place.

### Considered and deprioritised

- **Debate or tournament multi-agent systems, MCTS over trajectories, evolutionary MJCF search.** They are expensive, and the evidence for
  debate over self-consistency is weak ([Smit et al.](https://arxiv.org/abs/2311.17371)).
- **VLM judges of rendered side-by-sides.** Articulate-Anything's critic overestimates success. Use numeric gates instead.
- **More level-specific prompting or hints.** These change the question being asked.
- **A stronger model as reviewer.** It confounds model comparisons. A cross-family skeptic is a separate ablation.
- **Making SAM-3D or another 3D prior a default step.** Required use showed no gain, and geometry is not the bottleneck.

---

## 5. How to test it

**Stage 0: retrospective, no model calls.**
- Build R1's replay on the recorded wave-25, wave-16/17 and wave-31 runs, using only each run's public observations up to each
  submission.
- Questions:
  - Would the replay table and the knife-edge check have flagged the hand regressions (spiky submission 4, smooth-mesh submissions 2–3)?
  - Would the coverage map have shown the unexplored push direction in the four never-touched tunnel runs?
- This validates the components cheaply and can falsify the knife-edge idea.

**Stage 1: harness v2 = R0 + R1 + R2 + R4 against the current harness.**
- **Model:** Neon.
- **Panel of failure-revealing levels, one run per level per arm:**
  - an unhinted tunnel latch (point grasp);
  - unhinted marble-equal;
  - hand spiky;
  - cloth holes;
  - fixture rubber;
  - bottle contents with one grasp.
- **Two negative controls:** a no-mechanism tunnel and a solid box.
- **Pre-registered outcomes:**
  - mechanism or contents present in the final model (with false positives on the controls);
  - final-vs-best dynamic error;
  - private primary error at matched minutes and tokens;
  - time to first submission;
  - plateau fraction.

**Stage 2: add R3 (the skeptic) as a single-factor ablation on the same panel.**

**Stage 3:**
- R5 (context reset) as an ablation.
- R6 (k = 3 at matched tokens), if the user approves within-condition replicates.

The panel is small, so treat differences of one level as noise. Discovery rate across levels and the negative-control false positives are
the decisive readouts.

---

## 6. Relation to the 27 November study

**Agreement:**
- A saved-experiment regression suite comes first (R1).
- Discriminating experiments matter.
- Text-only recovery is needed for Inkling.
- Leakage and accounting rules carry over unchanged.

**Differences, from this data:**
- **Checkpoint selection on static metrics is not a problem; dynamic knife-edges are.** So R1 adds the perturbation check and the reserved
  holdout.
- **The largest lever is widening the hypothesis space** (ledger, invariance rule, fresh skeptic). The 27 November study ranked a
  probe-selection optimiser and a 3D measurement pipeline higher. The traces show agents already produce the evidence and then explain it
  away; they rarely lack the measurement.
- **The 3D pipeline is deprioritised.** Geometry is already at millimetre level, and required SAM-3D gave no gain.
- **New:**
  - the `MAX_TOKENS` transport artefact that confounds the Gemini and Carbon comparisons;
  - the mislabelled `agent_finish`;
  - the missing auto-submit at the deadline;
  - the plateau statistics that motivate restarts and parallel attempts;
  - the evidence that the finish guard has no effect.
