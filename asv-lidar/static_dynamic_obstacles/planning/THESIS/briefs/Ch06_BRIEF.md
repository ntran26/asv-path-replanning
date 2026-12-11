# Chapter 6 brief: Runtime safety layer (2026-12-10)

**Superseded as a chapter brief on 2026-12-11.** The runtime safety layer is Section 5.9 of
Chapter 5 (user decision). This brief's section 2, the rules for the layer, still applies to
Section 5.9. Its structure and budgets are replaced by `corrections/Ch05_v5_corrections.md`
(AQ1-AQ2). Chapter 6 is now the field chapter (`Ch07_BRIEF.md`).

**Chat:** `Ch06 Runtime safety layer`, a new Claude desktop chat. **Budget:** 6,000 words.
**Draft file:** `D\Ch06_runtime-safety-layer_vK.md`. No earlier draft exists.

The chapter answers the third research question (RQ3): what does an engineered runtime safety
layer add to the learned policy, and at what cost? It describes the one reported layer in more
detail than Paper 3 and reports its evaluation on the test and validation sets. The layer is reported apart from the policy and is never credited to it.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\briefs\Ch06_sources\P3_revR_safety_2.3.4_4.4.md`: Paper 3 rev. R Sections 2.3.4
   (with Algorithm 3 and Table 7) and 4.4 (with Table 13), and the two sentences of Section 6
   on the layer.
2. `P\THESIS\briefs\Ch06_sources\Ch06_safety_record.md`: the condensed safety record, with
   the design detail, protocol, results, limits and run time. Every number it gives
   names its source file.
3. `P\THESIS\THESIS_FACTS.md` sections 5 (the layer, C-7), 9 and 10.
4. `P\THESIS\THESIS_PLAN.md` section 3, Chapter 6 (items 1-10) and section 2 (RQ3).
5. The latest drafts of Chapters 3 and 5, for terms, symbols and section numbers:
   - Chapter 3: the identified model with its delay and lag (Section 3.2); no astern for the
     policy, reverse thrust for the layer only; the test and validation sets (Section 3.11).
   - Chapter 5: the stopping test, its two profiles and the R-2 gate (Section 5.4); the
     previous executed action (Section 5.5); the test-set results with the layer off
     (Section 5.7); the failures (Section 5.8).

## 2. Rules for this chapter

These add to the project instructions.

- **What the layer is.**
  - One layer is described as the reported design: the predictive filter with the permanent
    emergency stop triggered by the boundary and the targets, W = 2.5 s (record section 1).
  - Only this layer is described (user decision 2026-12-10). No earlier version, no other
    stop configuration, no design history, and no figures from them.
  - No version labels (V16, E1, V20) in the text: "the runtime safety layer", "the predictive
    filter" and "the emergency stop".
- **Purpose and wording.**
  - The layer reduces own-vessel collisions. Never write that it raises success, guarantees
    safety, or makes the vessel safe (`THESIS_FACTS.md` sections 9-10).
  - "Goals 865 → 868" is stated as a side result, not as an aim.
  - No "about 91 %" (a development figure on test set v2).
- **Reported apart.**
  - Every learned-policy result in the thesis is with the layer off.
  - The layer's interventions are never credited to the policy.
  - The policy's success is never quoted with the layer on, except in the layer-off/on
    comparison of Section 6.5.
- **Rule 8(e) in two layers** (C-7). The policy can slacken speed: the coast, credited by the
  reward where it clears (Chapter 5). Only the layer can take all way off by reversing the
  propeller. State the rule as the formulation encodes it. Quote Rule 8(e) only from the
  official COLREGs text once it is in `briefs/Ch05_sources/`; until then use
  `[CHECK: COLREGs text]`.
- **No guarantee.**
  - The banks, horizons and models are finite. The layer is evaluated empirically and gives no
    guarantee.
  - Section 6.6 lists what a formal guarantee would need (record section 8) and why
    collisions remain.
  - Predictive safety filters, backup controllers and control barrier functions are named
    there only to say which of their conditions this layer does not meet.
- **Development on the test set.** State it as Paper 3 Section 4.4 does, where the results
  are given: the layer was chosen on the validation set, but the test set had been used during
  its development, so its test-set figures are not a fully held-out estimate.
- **Results the chapter may state.** Only those in the two source files and `THESIS_FACTS.md`
  section 5. The registered prediction (validation intervention rate of at most 5 %) is stated
  as not met.
- **Field.** Shadow mode and its run-time reason belong here (Section 6.6). Shadow-mode
  results (C-20) belong to Chapter 7: one pointer.
- **Citations.**
  - `{de Boer, 2005}` for the cross-entropy search; `{Fox, 1997}` if the dynamic window is
    mentioned.
  - Everything in record section 10 is a `[NEW REF: author, year]` until the references session
    checks it.
  - Paper 3 is [REF NEEDED: Paper 3] once per section, as in Chapters 3-5.
- **Terms.** "Own vessel"; "target"; "panel"; "the deployed policy"; "validation set"; "test
  set"; "coupled"/"decoupled"; "own-vessel collision"; "target strike on the stopped own
  vessel"; "stopped"; "changed decision". Australian/British spelling.
- **Figures.** New thesis figures are marked `[Figure: content, source]` and not invented.
  The architecture figure is drawn in draw.io (`results/paper_figures_draft/Paper3_schematics.drawio`,
  a new page). The intervention timeline is generated from the decision traces of the final
  run.
- **Not in this chapter.** The bridge's software (Section 7.1); field results (Chapter 7);
  learned-policy results beyond the layer-off column (Chapter 5).

## 3. Structure and budgets

| Section | Words | Main sources |
|---|---|---|
| Chapter introduction | 350 | `THESIS_PLAN.md` (RQ3; Chapter 6) |
| 6.1 Requirements and position | 700 | P3 Section 2.3.4; record sections 1-2; C-7 |
| 6.2 The layer's own perception | 650 | P3 Section 2.3.4; record section 2 |
| 6.3 The predictive filter | 1,350 | P3 Algorithm 3 and Table 7; record section 3 |
| 6.4 The permanent emergency stop | 850 | P3 Table 7; record section 4 |
| 6.5 Evaluation protocol and results | 1,400 | P3 Section 4.4 and Table 13; record sections 6-7 |
| 6.6 Run time, shadow mode and limits | 550 | Record sections 8-9; P3 Section 6.2 |
| Chapter summary | 150 | Link to Chapter 7 |
| **Total** | **6,000** | |

### Chapter introduction

- RQ3, and why a layer separate from the policy: the policy cannot reverse; its reward bounds
  are not a guarantee; the layer is reported apart.
- The sources (Paper 3 rev. R; the safety records); the order of the sections.

### 6.1 Requirements and position

- Rule 8(e) in two layers; the purpose (fewer own-vessel collisions); onboard information
  only; never credited to the policy.
- Where it sits: between the policy and the actuators, before the environment applies its
  command limits; the executed command enters the next observation.
- When it is on: off in training and in selection; on in the evaluation of Section 6.5; in
  shadow mode on the water.
- `[Figure 6.1: the layer between the policy and the actuators, with its snapshot (observer, static memory, target hypotheses, hull completion), the filter and the stop; source: to draw in draw.io]`

### 6.2 The layer's own perception

- The snapshot: the motion observer; static memory with free-space clearing; target hypotheses
  admitted on observed motion with bounded persistence; hull completion along the motion axis.
- Static points within 2 m of a track left out; the policy's observation unchanged.

### 6.3 The predictive filter

- Hazard in reach; the rollouts (1 s first command, recovery to 8 s, identified model with
  delay and lag, constant-velocity targets).
- The first commands and recoveries; the pass test with its gaps and terminal run-out; the
  choice rule; the cross-entropy search; the stored plan; the unchecked branches, and that
  the remaining collisions follow them.
- `[Algorithm 6.1: the runtime safety layer, adapted from Paper 3 Algorithm 3]`
- `[Table 6.1: parameters of the layer, adapted from Paper 3 Table 7]`

### 6.4 The permanent emergency stop

- When it is tested; the first commands and continuations; the two reverse-thrust models;
  contact on the collision hull with the boundary and targets; W = 2.5 s and the rule that
  chose it (most contacts caught with no false alarm, fixed before any episode); the
  permanent commitment.
- The full-astern profile and the coast, by pointer to Section 5.4; only the layer reverses.

### 6.5 Evaluation protocol and results

- The protocol: paired runs, layer off and on; the target braking convention; the stopped
  outcome; what counts against the layer and what is reported apart; the changed-decision
  rate.
- The results: Table 13 with the paired transitions; decoupled and coupled; the validation
  set; the prediction not met; development on the test set stated here.
- `[Table 6.2: the layer on the test set, layer off and on, source: Paper 3 Table 13]`
- `[Figure 6.2: intervention timeline of one test episode (policy command, issued command, the branch taken, distance to the nearest hazard against time), source: to generate from results/safety_dev/testset_v4_main/runs/ts4_final_e1_c*; episode to choose]`

### 6.6 Run time, shadow mode and limits

- Run time with the layer in the loop and the consequence: shadow mode on the water.
- What can be claimed; what a guarantee would need; why collisions remain; the braking
  convention; development on the test set.

### Chapter summary

Three to four sentences: what the layer is, what it changed on the test set, what it costs and
does not claim. Chapter 7 carries the policy and the layer to the vessel.

## 4. Drafting order

1. 6.1-6.4 (requirements, perception, filter, stop).
2. 6.5-6.6 (protocol and results; run time and limits), then the introduction and summary.

One group per request. Prompt for the first: "Read the Chapter 6 brief and draft Sections
6.1-6.4."

## 5. Open items for the candidate

- **One layer only.** Resolved 2026-12-10: the chapter reports E1 alone, as Paper 3 does. The
  reason for the choice stays in `planning_records/SAFETY_V21_PLAN.md` section 15, for
  reference only.
- **The timeline episode** for Figure 6.2 is to be chosen, and the figure generated from the
  traces.
- **References.** Record section 10 goes to the references session (item E).
- **Paper 3's final text.** If Section 4.4 changes before submission, Section 6.5 is checked
  against it.
