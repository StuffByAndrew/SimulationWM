# Wave 33: harness aids tested one at a time

sim2sim research note · 29 November 2026 · 48 strict runs · Gemini 4 Neon · 4 h wall · n=1 per cell

## Bottom line

**No component improved results consistently across levels.** With one run per cell, all of this is suggestive, not established.

- **Replay and coverage:** never worse than the control on the four levels that are neither hand levels nor at the
  ceiling. Each was better on 3 of them (latch-out, cloth, marble). These two are worth replicating.
- **Skeptic (in this form): harmful.** It was worse than the control on 6 of 7 scoreable levels. Its reviews arrive
  after a submission, and two runs then ended far worse than their own best checkpoint: latch-out last/best ×467,
  cloth ×2.6.
- **Short context:** neutral to negative.
- **Ledger:** mixed. Best on latch-out and tetra, worst on marble.
- **Replay did not stop late regressions:** it ended ×2.8, ×46 and ×77 worse than its own best on three levels.
- **Uninformative levels:**
  - The bottle: no arm opened it.
  - The cube: the control hit the ceiling (stiffness ×1.001, mass ×0.998), so every arm could only do worse.
- The hand levels have a bimodal path metric (object held or dropped in the tilt probe). The control held the object
  on both hand levels, and most aids dropped it.

## Design

The **arms**: control, `--replay`, `--ledger`, `--skeptic`, `--coverage`, and shortctx (`--compact-tokens 50000
--keep-turns 2`).

- Each arm's config is its level's baseline Neon config with only `[sandbox] command` changed. The spec asserts this from
  each run's private config.
- The **levels**: latch-out, hand-smooth-mesh, cloth-holes, cube-spring-block-mjcf, marble-heavy-hint, tetra-spring-k,
  bottle-contents-1grasp, hand-spiky.
- The **reruns**: 8 runs (all marble arms, tetra coverage and shortctx) are BYCOST reruns after the main key's 429 hold.
  They differ from their level's other runs only in API key.
- The **replay arm** ran on a derived agent image that changes only `sandbox_agent.py`; the evaluator is unchanged. Its
  batch-A runs are `-003` (see the experiment log for the two replay fixes).

## Primary outcome at the last submission

Better or worse means a change of more than 10% against the control.

| Level (metric, lower is better) | control | replay | ledger | skeptic | coverage | shortctx |
|---|---|---|---|---|---|---|
| Latch-out (force-profile error ÷ true) | 0.578 | **0.495** | **0.330** | 2749 ✗ | **0.476** | 0.587 |
| Hand smooth (path mm; ≥350 = dropped) | 9.2 | 1909 ✗ | 594 ✗ | **5.4** | 889 ✗ | 940 ✗ |
| Hand two-cones (path mm) | 3.1 | 666 ✗ | 18.3 ✗ | 6.1 ✗ | 18.5 ✗ | 11.4 ✗ |
| Cloth holes (lift-force error ÷ true) | 0.112 | **0.067** | **0.076** | 0.191 ✗ | **0.063** | **0.061** |
| Cube, full MJCF (\|stiffness ÷ true − 1\|) | 0.001 | 0.118 ✗ | 0.145 ✗ | 0.207 ✗ | 0.018 ✗ | 0.205 ✗ |
| Marble box (composite COM path, mm) | 12.4 | **7.7** | 30.6 ✗ | 17.5 ✗ | **10.0** | 14.4 ✗ |
| Tetra (cluster COM mm, table bodies excluded) | 8.7 | 8.4 | **4.1** | 11.6 ✗ | 9.0 | 8.0 |
| Bottle, contents, 1 grasp (opened?) | no | no | no | no | no | no |
| **Better / same / worse vs control (7 levels)** | | 3 / 1 / 3 | 3 / 0 / 4 | 1 / 0 / 6 | 3 / 1 / 3 | 1 / 2 / 4 |

**Secondary metrics:**

- **Cloth drop shape** (Chamfer over 5 drops, mm): control 10.1; every aid 7.1–8.9.
- **Cube mass ratio:** control 0.998; replay 1.002; ledger 0.855; skeptic 1.21; coverage 0.998; shortctx 1.10. Four arms
  added a 50–104 kg table body, which is excluded from the part masses.
- **Ledger cube run:** its stiffness and mass are both ×0.855, the known mass–stiffness scale ambiguity.
- **Tetra:** every run added a 44–105 kg table, so the evaluator's own COM error measures the table. The table above uses
  COM with table bodies excluded.

Full last / best / matched-minute values are in `experiments/reports/results-w33-20261129/harness-aids-summary.json`,
the figure in `harness-aids.png` (same folder).

## Component use

| Component | Use per run |
|---|---|
| replay tables | latch-out 5, hand smooth 1, cloth 13, cube 10, marble 7, tetra **0**, bottle 10, hand two-cones 8 |
| ledger tool calls | 4–28 per run; the finish refusal (an open anomaly) never fired |
| skeptic reviews | 2–5 per run |
| compactions, shortctx vs control | 7–29 vs 3–11 |

- Replay was usable on rigid levels. On cloth, episodes were cut short by the 150 s cap. The tetra replay run never
  received a table (cause not yet checked).
- The ledger was adopted readily, but agents resolved or never logged anomalies, so its finish gate never constrained them.

## Readings and caveats

- **n=1.** On the hand levels a single dropped or held tilt probe flips the result by two orders of magnitude, so the
  hand rows mostly measure luck in that probe.
- **Slices are post hoc.** The "non-hand, non-ceiling" view (latch-out, cloth, marble, tetra) was chosen after seeing the
  data. On it, replay and coverage go 3 better and 1 same, ledger 3 better and 1 worse, skeptic 0 better and 4 worse.
- **Skeptic timing:** the reviews come after a submit, and the agent then keeps editing. In two runs the last submission
  was catastrophically worse than its earlier best. A review before submission, or one the agent must answer with a
  regression check, is a different design.
- **Replay measures the agent's own experiments, not the hidden probes.** Agents' recorded episodes rarely include the
  release or tilt events that broke the hand models, so replay could not flag those regressions.

## Next steps (proposed; replicates need the user's approval)

1. Replicate replay and coverage against control (n=3) on latch-out, cloth and marble, plus one new mechanism level.
2. Add the missing guard against late regressions: let the agent designate its final checkpoint, or show the last-vs-best
   replay comparison at `finish`. Replay alone did not prevent them.
3. Redesign or drop the skeptic, for example a pre-submit review.
4. Retire the cube (control at ceiling) and the bottle (no arm opened it) as discriminating levels for harness tests.
