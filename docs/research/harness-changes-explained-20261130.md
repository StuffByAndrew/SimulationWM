# Harness changes we tested, and where the ideas came from

sim2sim research note · 30 November 2026

## What "the harness" is

An agent run has three parts:
- a language model;
- the hidden simulated scene it is studying (the "reference world");
- the **harness** between them: `examples/sandbox_agent.py`.

The harness turns the model's replies into tool calls (bash, camera, grasp, move, load, submit and so on). It sends the results back, keeps the conversation within the model's context window, and decides when the session ends. The model, the scene and the scoring stay fixed. The harness is the part we can redesign.

**The baseline harness**, used by every run before 28 November and by every control run since, does five things:
1. **Tool loop.** The model replies, its tool calls run, and the results are appended to the conversation.
2. **Summary compaction.** When a call's prompt passes 100,000 tokens, the model writes a summary of its work. Everything except that summary and the last 8 turns is deleted.
3. **Notes.** The system prompt advises keeping `/workspace/NOTES.md`.
4. **Finish guard.** The first early `finish` is intercepted once, with a request to list anything still unvalidated.
5. **Checkpoints.** Every `submit` is a checkpoint. The last submission is the one that counts.

The analysis of all earlier runs ([harness-weaknesses-20261128.md](harness-weaknesses-20261128.md)) found that agents rarely fail at coding or fitting. They fail at managing the science:
- **They explain anomalies away.** In 7 of 9 hidden-mechanism runs, the agent absorbed a measured anomaly into a fudge parameter.
- **They stall.** The median run spends about half its time after its score has stopped improving.
- **Late changes break dynamics.** Unnoticed late changes wreck dynamic behaviour.
- **Context management is crude.** It is one rule-based summary.

Each change below targets one of these. Each is a **single command-line switch, off by default**, so a run differs from its control in exactly one factor. A pinned-hash test (`tests/test_sandbox_agent.py`) checks that the default harness stays byte-identical.

| Wave | Switch | One-line idea | Status |
|---|---|---|---|
| 33 | `--replay` | Re-run the agent's own past experiments against every new model | tested, 8 levels |
| 33 | `--ledger` | A written list of rival hypotheses and open anomalies | tested, 8 levels |
| 33 | `--skeptic` | A fresh reviewer that tries to break the model after each submission | tested, 8 levels |
| 33 | `--coverage` | A running summary of which interactions have been tried | tested, 8 levels |
| 33 | `--compact-tokens 50000 --keep-turns 2` | A shorter context | tested, 8 levels |
| 38 | `--context clm` | The model edits its own context instead of being summarized | tested, 3 levels |
| 41 | `--jepa code` / `--jepa mjcf` | Encoder plus world model, checked around every action | running, 4 levels |

---

## Wave 33: five aids, each tested alone

### 1. Replay (`--replay`)

**What it does.** The harness records every episode the agent runs in the real scene: its actions since the start or a reset, and the sensor readings it got back. Whenever the agent loads a new candidate model, the harness re-runs the most recent episodes against that model, up to 6, within 15,000 simulated ticks and 150 s. It shows a table for each episode:
- how far the model's readings differ from the real ones, per sensor channel;
- the first step where they diverge;
- the end-of-episode depth-image error;
- whether this model is worse than the agent's best earlier one.

The replay runs in the sandbox's own copy of the simulator, using the same code and public settings as the agent's reconstruction world. It never touches the real scene and costs no simulation ticks.

**Why.** Late submissions often broke dynamic behaviour the agent never re-checked. In one hand run, a friction change from 0.480 to 0.475 turned a 3.6 mm tilt error into 1,145 mm. In software terms, this is an automatic regression-test suite: the agent's own experiments are the tests.

**Inspired by:**
- Agentless: generate a test that reproduces a bug, then filter candidate patches by regression and reproduction tests. On SWE-bench Lite this raised accuracy from 27.0% to 32.0%. Xia et al. 2024, https://arxiv.org/abs/2407.01489
- Code World Models Benchmark / GIF-MCTS: score candidate world-model programs by how well they predict held-out logged trajectories. Dainese et al. 2024, https://arxiv.org/abs/2405.15383
- Schema: replay the whole interaction history against the current model after every edit. Zeng et al. 2026, https://arxiv.org/abs/2609.39140
- Vid2Sid: keep the best-so-far parameters, because later iterations can be worse. Qiu et al. 2026, https://arxiv.org/abs/2602.19359
- Our own wave-25 `local_controller` tool, an exact local copy of the reconstruction world. It provided the mechanism.

**What we found.** It was better than the control on 3 of 7 scoreable levels: latch tunnel, cloth and sealed box. It never helped on the hand levels. It did not stop late regressions: three runs ended 3–77× worse than their own best checkpoint. The hidden tests use releases and tilts the agents never recorded, so replay had nothing to compare there. On cloth, the 150 s cap left episodes partial.

**Implementation note.** The first version replayed through the controller's reconstruction world. Every reload triggered a 10-minute private evaluation, and each controller action took about 4 s. Both problems were fixed before the reported runs, by moving replay into the sandbox's local simulator copy.

### 2. Hypothesis and anomaly ledger (`--ledger`)

**What it does.** A `ledger` tool keeps `/workspace/LEDGER.json`, and a short summary of it is appended to every turn. The agent is asked to:
- keep at least three rival hypotheses about the behaviour that matters most, one of them involving structure it has not directly observed;
- record the experiment that would tell them apart;
- log every observation its model does not reproduce;
- when it adds a parameter to absorb a discrepancy, test whether that parameter stays constant under a different condition.

`finish` is refused while any anomaly is open.

**Why.** The biggest failure: agents measured a hidden latch or a loose ball, then explained it away with a fixed parameter such as a "strong stop" or a centre-of-mass offset. They never wrote down an alternative. The successful runs were the ones that named a rival hypothesis and tested it.

**Inspired by:**
- T. C. Chamberlin (1890), "The method of multiple working hypotheses", *Science* 15, and J. R. Platt (1964), "Strong inference", *Science* 146: keep several explanations alive and design experiments that discriminate between them.
- Hypothesis Search: propose several natural-language hypotheses, then implement and test each. ARC accuracy went from 17% to 30%. Wang et al., ICLR 2024, https://arxiv.org/abs/2309.05660
- EvoBelief: register a prediction and a falsification criterion before each experiment. Wang et al. 2026, https://arxiv.org/abs/2610.12789
- BED-LLM: beliefs updated only inside the model's context drift and become inconsistent, so keep them in an external store. Choudhury et al., ICLR 2026, https://arxiv.org/abs/2508.21184
- Recitation from Manus's context-engineering lessons: re-state the plan or state at the end of every turn, so it stays in recent attention. Ji 2025, https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- The JSON feature list in Anthropic's long-running agent harness, which models overwrite less readily than prose notes. Young 2025, https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents

**What we found.** Agents adopted it readily, with 4–28 ledger calls per run. The finish gate never fired: agents resolved their anomalies or never logged them. It was better than the control on 3 levels (latch, cloth, tetra) and worse on 4.

### 3. Fresh-context skeptic (`--skeptic`)

**What it does.** After every `submit`, and when the agent tries to finish early, the harness makes one extra model call with a fresh context. That call sees only:
- the task;
- the submitted project files;
- the list of physical actions run in the real scene.

It does not see the agent's notes or conversation. It must name:
- the three experiments most likely to break the model;
- the regimes never exercised;
- any parts that look like fudge parameters.

Its answer is appended to the tool result.

**Why.** Agents fixate on their first explanation and talk themselves out of anomalies. In the tunnel levels, a single outside sentence (the hint that "something is there") flipped 8 of 8 conditions from missing the mechanism to finding it.

**Inspired by:**
- Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet", ICLR 2024 (https://arxiv.org/abs/2310.01798), and Stechly et al., ICLR 2025 (https://arxiv.org/abs/2402.08115): self-critique in the same context is weak, and the gains come from an outside check.
- Anthropic, "Harness design for long-running application development" (2026): a separately tuned, skeptical evaluator is "far more tractable" than making the generator critical of itself. https://www.anthropic.com/engineering/harness-design-long-running-apps
- "Grounded but Not Immune": tool-using judges anchor on the narrative they are given. So the reviewer gets raw data, not the agent's story. Brown et al. 2026, https://arxiv.org/abs/2611.05662
- The reflection and review agents of Google's AI co-scientist. Gottweis et al. 2025, https://arxiv.org/abs/2502.18864

**What we found.** It was worse than the control on 6 of 7 levels. The reviews arrive after a submission, and the agent keeps editing in response. Two runs ended far worse than their own best checkpoint: the latch tunnel 467×, cloth 2.6×. Any future version should review before a submission, not after.

### 4. Coverage map (`--coverage`)

**What it does.** Every turn, the harness appends a short summary of what the agent has done in the real scene, computed from its recorded actions:
- number of episodes and repeats of identical episodes;
- action counts;
- how far each axis of the grasp point has moved;
- the fastest move;
- waits and releases;
- actuator target ranges;
- distinct camera views.

It reports only what the agent did, never what exists in the scene.

**Why.** Four tunnel agents never pushed the stick inward at all, which a line like "into-housing excursion: 0 mm" would have made obvious. Agents probed one speed and one timescale.

**Inspired by:**
- AutumnBench / WorldTest: humans spend about 25% of their actions on resets and on simply watching, and models under 7%. Warrier et al. 2025, https://arxiv.org/abs/2510.19788
- DiscoverPhysics: agents that probed only short timescales missed time-dependent forces. Wiemann et al. 2026, https://arxiv.org/abs/2605.26087
- System identification needs "persistently exciting" inputs. Swevers et al. (1997), "Optimal robot excitation and identification", *IEEE Trans. Robotics and Automation* 13(5). ASID applies the same idea to choosing exploration actions. Memmel et al., ICLR 2024, https://arxiv.org/abs/2404.12308

**What we found.** It was better than the control on the same 3 levels as replay, and never worse on the tunnel, cloth, box and tetra levels. It was worse on both hand levels. Replay and coverage are the two candidates worth replicating.

### 5. Shorter context (`--compact-tokens 50000 --keep-turns 2`)

**What it does.** It uses the existing summary compaction at half the threshold, keeping 2 recent turns instead of 8. No code change.

**Why.** Long contexts degrade model performance, and a long history of the agent's own wrong guesses can reinforce them.

**Inspired by:**
- "Context Rot": accuracy falls with input length across 18 models. Hong et al. (Chroma) 2025, https://www.trychroma.com/research/context-rot
- Length alone hurts, even with perfect retrieval. Du et al. 2025, https://arxiv.org/abs/2510.05381
- Self-conditioning on one's own earlier errors. Sinha et al., ICLR 2026, https://arxiv.org/abs/2509.09677
- RE-bench: an agent did better when its context was wiped every 30 minutes, "suggesting it accumulated false assumptions". Wijk et al. 2024, https://arxiv.org/abs/2411.15114

**What we found.** It was neutral to negative: better on 1 level, the same on 2, worse on 4. A shorter context alone, without better structured memory, does not help.

---

## Wave 38: Context Language Model self-editing (`--context clm`)

**What it does.** The harness no longer summarizes the context at 100K tokens. The model manages its own context instead:
1. **Mirror.** Before every bash command, the conversation after the system prompt and task is written to `/tmp/.live_ctx/LIVE_CTX_MAIN.txt`, one `[[CTX_TURN n role=…]]` block per message.
2. **Rebuild.** If the agent edits that file with its own code, the next context is rebuilt from it. The agent can delete or rewrite any past turn; a turn whose text is emptied is dropped, and images stay attached to turns that survive.
3. **Budget.** The budget is 100K tokens, the same limit at which the summary arm compacts. Nudges arrive at 25%, 50% and 75%, then an urgent "compact now" when headroom runs low. Above half the budget, the nudges warn against wiping: edits that keep less than a quarter of the text tend to be followed by redoing the deleted work.
4. **Overflow.** If the context still overflows, the newest turns are rolled back, and a protected notice lists the commands whose results were dropped.

**Why.** Summary compaction is the model writing one free-form summary at a fixed moment, after which everything older is gone. The open question was whether letting the model choose what to keep, and when, works better.

**Inspired by:** R. Shao et al. (2026), "Context Language Models", arXiv 2609.37725, https://arxiv.org/abs/2609.37725, code https://github.com/facebookresearch/context-language-models.
- We re-implemented their zero-shot method in our own wording: the code is CC BY-NC.
- We did not reproduce their server-side cache reuse or their trained models.
- Their reported results: on BrowseComp-Plus, 11.4% higher accuracy with 21.5% fewer FLOPs; on a 12-hour EdgeBench subset, 5% higher scores with 59% fewer FLOPs, both against summary-based compaction.

**What we found.** One run per cell:

| Level | Summary, last submission | CLM, last submission | Tokens, CLM vs summary |
|---|---|---|---|
| tetra-spring-k (easy), cluster COM error | 2.7 mm | 8.0 mm | 13.9M vs 17.5M |
| marble-heavy-hint (medium), path error | 16.0 mm | 15.8 mm (best 7.35) | 7.2M vs 17.8M |
| latch-out (hard), force error ÷ true | 0.366 | 0.319 | 14.3M vs 15.5M |

- **Accuracy:** mixed.
- **Tokens:** CLM used 8–60% fewer on every level, and its peak context stayed at 65–91K tokens instead of about 105–110K.
- **Wiping:** about half of its 50 edits still cut the context to under a quarter of its turns, despite the guidance. After a few edits all three agents settled into a single summary block plus the newest turns, which in practice is close to summary compaction.
- **Timing caveat:** the CLM arm started about 4 hours after its summary pair.

---

## Wave 41: a JEPA-style world-model protocol (`--jepa code` / `--jepa mjcf`)

**What it does.** It forces the agent to learn the scene as an encoder plus a world model, checked around every action.

1. **Encoder.** The agent writes `/workspace/jepa/encoder.py`, mapping an observation (sensor readings plus image paths) to a low-dimensional state of named physical quantities with units, for example `{"stick_y": [0.12, "m"], "grasped": [1, "flag"]}`. Every action in the real scene is refused until this script works on the current observation.
2. **Cycle.** Around every real-scene action except reset, the harness:
   - encodes the observation before (s_t);
   - runs the action;
   - encodes the observation after (s_t+1);
   - predicts ŝ_t+1 with the agent's world model;
   - reports ŝ_t+1 − s_t+1 per variable;
   - logs the transition to `/workspace/jepa/transitions.jsonl`.
3. **The world model**, in one of two arms:
   - **jepa-code:** the agent's own `dynamics.py` predicts one step from s_t and the action, written as rules, equations or fitted functions.
   - **jepa-mjcf:** the agent's MuJoCo project is the world model. The harness replays the episode's actions in an exact local copy of the simulator, and the agent's `state.py` (`get_state(model, data)`) reads the predicted state. We replay rather than "set the simulator to s_t", because a low-dimensional state cannot restore an active grasp.
4. **`jepa_eval`.** This tool re-scores every recorded transition with the current encoder and world model. It also checks the encoder on images rendered from the agent's own model, where the true state is known.
5. **Deliverable.** The submitted MuJoCo project is still what is scored.

The encoder check against the agent's own renders is our guard against the classic JEPA failure. An encoder can make prediction trivially easy by encoding less: collapsing to a constant, or discarding whatever the simulator gets wrong. Asking for physical quantities with units, checked against renders at known states, keeps the state honest.

**Why.** Earlier agents rarely tested their model's predictions in a structured way, and their scene representations were implicit. This protocol makes prediction the centre of the loop. Every interaction becomes a labelled training example (s_t, a_t, s_t+1) for both the encoder and the world model, and the agent's experiments must be chosen to be informative instead of random.

**Inspired by:**
- **Joint-embedding predictive architectures.** Learn an encoder and a predictor that forecast the representation of the next observation, with the loss in representation space rather than pixel space. Our version keeps that structure: a predictor in state space, trained against the encoder's output for the next observation. Two changes:
  - the representation is written as code, not learned weights;
  - the actions are chosen by the agent to explore, not randomly masked or sampled.

  Sources:
  - Y. LeCun (2022), "A Path Towards Autonomous Machine Intelligence", https://openreview.net/forum?id=BZ5a1r-kVsf
  - M. Assran et al. (2023), "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture" (I-JEPA), CVPR 2023, https://arxiv.org/abs/2301.08243
  - A. Bardes et al. (2024; ICLR 2025), "Revisiting Feature Prediction for Learning Visual Representations from Video" (V-JEPA), https://arxiv.org/abs/2404.08471
  - M. Assran et al. (2025), "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning", https://arxiv.org/abs/2506.09985. This version adds an action-conditioned predictor for robot planning, closest to our setting.
- **Code world models written by an LLM**, the precedent for the jepa-code arm:
  - WorldCoder: an LLM writes a Python transition model from interaction. Tang, Key, Ellis, NeurIPS 2024, https://arxiv.org/abs/2402.12275
  - PoE-World: world models as products of small programmatic experts, fitted by likelihood. Piriyakulkij et al., NeurIPS 2025, https://arxiv.org/abs/2505.10819
  - Code World Models Benchmark: predictive accuracy of LLM-written code drops from 0.91 on discrete environments to 0.40 on continuous physics. Dainese et al. 2024, https://arxiv.org/abs/2405.15383
- **LLM-driven model discovery with predictive checks**: Model Discovery Agent, a hypothesis pool weighted by predictive evidence. Murphy 2026, https://arxiv.org/abs/2608.09696
- **Using one's own simulator to validate perception**, the precedent for checking the encoder on the agent's own renders: Articulate-Anything compares rendered and observed video in an actor–critic loop. Le et al., ICLR 2025, https://arxiv.org/abs/2410.13882

**What we found so far.** In 40-minute smoke runs on latch-out:
- **jepa-code:** ran 22 cycles. Its dynamics code missed a 3 cm recoil after release, and the cycle report surfaced the miss.
- **jepa-mjcf:** ran 21 cycles and called `jepa_eval` on its own. 20 of 21 transitions were predicted. In the one that failed, its model lost the grasp, and the report named it. The encoder was about 1 cm off on its own renders.

The 12-run comparison is running: control, jepa-code and jepa-mjcf on tetra-spring-block, marble-heavy-hint, latch-out and tunnel-nonlinear.

---

## Reading these results

- **Sample size.** Every cell so far is a single run, and the same agent can score very differently on repeats. "Better on 3 of 7 levels" describes a direction, not an established effect.
- **Bimodal hand metric.** The hand levels' path score is effectively whether the object stayed in the hand during the tilt probe. It flips by two orders of magnitude on a single outcome.
- **Fair comparisons.** Every arm ran the same configs, model (Gemini 4 Neon), budget and evaluator image as its control, with only the switch different. Where an arm needed a new agent image, it was derived from the control's image with only the harness script replaced.
- **Results and data:**
  - Wave 33: [harness-aids-results-20261129.md](harness-aids-results-20261129.md), experiments/reports/results-w33-20261129/.
  - Wave 38: experiments/reports/results-w38-20261130/.
  - Run details: [experiment-log.md](../experiment-log.md).
