# Chapter 5 brief: COLREGs-aware encounters (2026-12-10)

**Chat:** `Ch05 COLREGs-aware encounters`; from draft v6, `Ch05 COLREGs-aware encounters (2)`.
**Budget:** 12,000 words (10,000 before the merge of 2026-12-11). **Draft file:**
`D\Ch05_colregs-encounters_vK.md`.

**Change of 2026-12-27.** The development record (Section 5.10) is removed from the thesis: no test-set versions, no
count of replaced episodes, no targeted variant, no collapsed seed. Every line on it below is void.

**Change of 2026-12-11 (user decision).** The runtime safety layer, briefed as Chapter 6
(`Ch06_BRIEF.md`), is now Section 5.9 of this chapter, after the failure analysis. The
development record becomes Section 5.10. Chapter 5 now answers RQ3 and carries C4 as well. The
structure, budgets and rules for Section 5.9 are in `corrections/Ch05_v5_corrections.md`
(AQ1-AQ2) and `Ch06_BRIEF.md` section 2. Where this brief says the safety layer belongs to
Chapter 6, read Section 5.9. Where it says Chapter 7 (the bridge), read Section 6.1; Chapter 8
(the trials), read Chapter 6; Chapter 9, read Chapter 7.

The chapter answers the second research question (RQ2): can the same policy resolve two-vessel
encounters among static obstacles in basins and channels with encounter-consistent,
COLREGs-aware behaviour, and how does it compare with classical comparators and with other
learners trained on the same formulation? It describes the target, encounter and COLREGs parts
of the final formulation, which Chapter 4 left out, and reports the test-set results. It
completes contributions C1 and C2 and reports the evaluation of C3.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\briefs\Ch05_sources\P3_revR_Sections2.2-2.3_3_4_6.md`: Paper 3's latest draft
   (rev. R, 9 Dec 2026), Sections 2.2 (rule scope, classification, engagement, geometric
   framework), 2.3.1-2.3.3 (perception, observation, reward), 2.3.5-2.3.6 (curriculum, reward
   check), 3 (training, comparators, evaluation design), 4.1-4.3 (results) and 6 (discussion).
   Section 2.3.4 and 4.4 (the safety layer) belong to Chapter 6.
2. `P\THESIS\briefs\Ch03_sources\P3_Sections2-3_and_5_rev09Dec.md`, Section 2.1.4 only
   (traffic and target models).
3. `P\THESIS\THESIS_FACTS.md` sections 3 (COLREGs scope, learners, data sets, scenario
   families, comparators), 4 (results and claims C-1 to C-14), 8 (development record), 9 and 10.
4. `P\FORMULATION_EQUATIONS.md` sections 3 (target and context features), 4 (encounter
   geometry) and 5 (domain and COLREGs terms).
5. `P\RULE9_SIGNIFICANCE.md` sections 1-3: why narrow channels and Rule 9 matter for a survey
   mission, the limits stated with it, and where each point goes (decision 2026-12-10).
6. `P\THESIS\briefs\Ch04_sources\Ch04_static_results.md` section 2 (the null-encounter
   episodes and their engagement), for the failure analysis.
7. The Chapter 3 draft (`D\Ch03_vessel-simulation-learning_v8.md`, or the latest) and the
   Chapter 4 draft (`D\Ch04_path-following-static_v5.md`, or the latest), for terms, symbols,
   equation and section numbers.

## 2. Rules for this chapter

These add to the project instructions.

- **Scope.**
  - In scope: the two-vessel scope and the rules as the reward encodes them; the ship domain,
    the CPA and the collision-risk index; classification, engagement and the held encounter;
    the geometric framework for constrained responses; tracking; the target (16) and encounter
    (14) features, including the previous executed action (2); the ship-domain term and the
    COLREGs terms; the test-set results; the failure analysis; the development record.
  - Chapter 4 described the range-sensor, boundary, motion and path features and the static and
    path reward terms: point to it, do not repeat them. The range-sensor features include the
    target's hull (Section 4.2); say so once where the target features are introduced.
  - The runtime safety layer (Paper 3 Sections 2.3.4 and 4.4) is Chapter 6: one sentence and a
    pointer. Every result here is with the layer off.
  - The vessel, simulator, curriculum, learners, checkpoint selection, data sets, target
    behaviours and comparators are set out in Chapter 3: point to it.
  - Equation numbers are the thesis's own, (5.1) onwards.
- **COLREGs wording.**
  - "COLREGs-aware", never "compliant"; no compliance rate and no per-rule compliance table.
  - Each rule is stated as the reward and the classification encode it: the formulation's
    interpretation, not a claim of compliance (Paper 3 Section 2.2.1).
  - The narrow-channel convention (giving way to a crossing target from either side, passing
    astern) is an adopted convention. Where it is defined (Section 5.1), it is anchored in Rule
    9(b): a vessel of less than 20 m shall not impede the passage of a vessel that can safely
    navigate only within a narrow channel, and the survey vessel is far below 20 m
    (`RULE9_SIGNIFICANCE.md` point 3). Both qualifications are always stated with it, without
    a rule number:
    - "not to impede" is a duty to act early and leave room; the formulation implements it as
      giving way;
    - the other vessel keeps its own duties; the formulation simplifies by placing the burden
      on the own vessel.
  - "Narrow" is defined for the vessel, not in law: a channel is narrow when the vessel cannot
    reverse its course in it by a steady turn (point 4; the turning diameter is given in Section
    3.4). The basin's navigable width lies in the same range, which is why the convention also
    applies in the basin.
  - Only the rules embedded in the training baseline are cited (`RULE9_SIGNIFICANCE.md` section
    1a). Rules 3(g) and 8(f) are not cited, and Schmidt's Rule 3 discussion is not used.
    Schmidt's advice to follow the spirit of the COLREGs, the proactive prevention of
    collisions, where rules written for crewed vessels cannot be met {Schmidt, 2020}, may be
    cited beside "COLREGs-aware".
  - Sources (`REFERENCES.md` section 3, Rule 9 sources): {International Maritime Organization,
    1972} for Rules 8, 9, 13-17; {Schmidt, 2020}; {Burmeister, 2021} for the finding only, never
    a count. Ships' survey practice and the IMO scoping exercise belong to Chapters 1, 2 and 9.
  - **Rule wording.** Each rule is stated as the formulation encodes it (section 1a). Rule text
    is quoted only from the official COLREGs text (IMO consolidated edition, the International
    Rules, not the US Inland Rules), once a copy is in `briefs/Ch05_sources/`; Rule 9(a), 9(b)
    and 9(d) may be quoted now, as the IMO summary page quotes them. Any other quotation carries
    `[CHECK: COLREGs text]`. Nothing is worded from memory.
  - Rule scope as `THESIS_FACTS.md` section 3: 8(a), (b), (d) and (e); 9(a), (b), (d) and (e);
    13; 14; 15 and 16 under the narrow-channel convention; 17(a)(i), with the hold penalty
    released in extremis. Restricted visibility, lights and sound signals, multi-vessel
    encounters and independent action by a stand-on vessel are excluded.
  - Behaviour is shown by snapshots checked against the track-based rule conditions (Paper 3
    Section 3.4.3), stated as a selection, not a sample.
- **The geometric framework** (Paper 3 Section 2.2.4) is design reasoning. The width thresholds
  (for example, W ≥ 3.80 m for a head-on pass) are not predictions tested by a study. Do not
  mention the withdrawn width sweep. No width at which Rule 9 applies in law is claimed.
- **Learners.**
  - Every learner result carries its seed range. Differences below about 0.05 are not
    interpreted. No ranking of SAC over TQC.
  - SAC is the deployed learner by the registered rule (better three-seed mean of SAC and TQC),
    and seed 0 by its validation score (+0.411). The learner family was chosen on the test set,
    and the text says so; the field trials (Chapter 8) are the independent evaluation of the
    deployed policy.
  - The formulation was developed with PPO and references no algorithm.
- **Comparators.** LOS-DWA and the encounter-specific VO, after Thyri and Breivik
  {Thyri, 2022}[ES-VO]; the VO results describe this study's interpretation of the method, not
  the original (Paper 3 Section 4.1). Strata are described by geometry only, never as
  "challenging for classical methods".
- **Results the chapter may state:** Paper 3 rev. R Sections 4.1-4.3 (Tables 11 and 12, the
  McNemar tests, success by encounter type, the snapshot descriptions) and `THESIS_FACTS.md`
  section 4 (C-1, C-8, C-10 to C-14, final models). No other number.
  - The reward check (C-14): the COLREGs and ship-domain rows of Paper 3 Section 2.3.6; Chapter
    4 Section 4.7.4 reported the static rows.
  - The development record: `THESIS_FACTS.md` section 8 only (test set v1-v4 with the v1
    figures, baseline-v4.3 trained and not adopted, 0.833 against 0.865; COLREGs-VO replaced on
    2026-10-20; the RecurrentPPO seed 1 collapse, reported and not replaced; TQC seed 2 resumed
    from its 750k checkpoint).
- **Failure analysis.** From the stated numbers only:
  - the coupled episodes as the main difficulty (obstacle collisions 0.167 and target
    collisions 0.077 of the 336);
  - the coupled crossing from port (19 of 51; 16 target and 15 obstacle collisions; SAC 0.490
    over three seeds, range 0.37-0.67);
  - one speed change in the coupled part (0.808 to 0.620; 35 obstacle, 16 target and 6 boundary
    endings of 150);
  - the noncompliant head-on target (60 of 66; five target collisions);
  - the null-encounter episodes, where an overtaking encounter was engaged in 57 of 75 and all
    four failures fell among them (`Ch04_static_results.md` section 2).
  Paper 3 Section 6 gives the reading: when the panels take the room an avoiding turn needs,
  the slow yaw response and long stopping distance leave few feasible manoeuvres. Any further
  causal reading is `[CHECK: candidate's interpretation]`.
- **Citations.**
  - Paper 3's [n] map to keys through `REFERENCES.md`; the "Paper 3 numbering" table holds for
    rev. R as well (its reference list was checked on 2026-12-10: [1]-[78] unchanged).
  - Paper 3's own placeholders (`[CITE: ...]`, for example the ship-domain review) are
    `[NEW REF]` here, checked before use.
  - Paper 3's `[CHECK — ...]` notes are not carried into the thesis: resolve them from the
    sources, or keep them as `[CHECK: ...]`.
- **Terms.** "Own vessel" (Paper 3's "own ship" becomes "own vessel"); "target"; "panel";
  "coupled"/"decoupled"; "the test set"; "validation set"; "the deployed policy"; "reference
  layouts L1-L3"; "required turn sense"; "held encounter". Australian/British spelling.
- **Additional Material.** Not cited in text or captions; a source in the facts lists only.
- **Not in this chapter:**
  - the safety layer (Chapter 6);
  - the field trials (Chapter 8);
  - Run 1 and the static task (Chapter 4);
  - the withdrawn studies (width sweep, perception degradation, encounter-feature ablation).

## 3. Structure and budgets

| Section | Words | Main sources |
|---|---|---|
| Chapter introduction | 400 | `THESIS_PLAN.md` sections 2-3 (RQ2; Chapter 5) |
| 5.1 The two-vessel scope and the rules as encoded | 1,100 | P3 Section 2.2.1; `THESIS_FACTS.md` section 3; `RULE9_SIGNIFICANCE.md` points 3-4 |
| 5.2 Encounter assessment: classification, CPA, ship domain and collision risk | 1,000 | P3 Section 2.2.2, Eqs. 9-12, Table 2 |
| 5.3 Engagement and the held encounter | 600 | P3 Section 2.2.3, Eq. 13, Figure 2 |
| 5.4 Geometric framework for constrained encounter responses | 1,000 | P3 Section 2.2.4 |
| 5.5 Tracking and the target and encounter features | 1,000 | P3 Sections 2.3.1-2.3.2 |
| 5.6 Ship-domain and COLREGs reward terms | 1,300 | P3 Section 2.3.3 (Eqs. 25, 28b, 29 onward; Table 6 rows) |
| 5.7 Results | 2,200 | P3 Sections 2.3.6 and 4.1-4.3; `THESIS_FACTS.md` section 4 |
| 5.8 Failure analysis | 700 | P3 Sections 4.1, 4.3 and 6; `Ch04_static_results.md` section 2 |
| 5.9 Development record | 500 | `THESIS_FACTS.md` section 8 |
| Chapter summary | 200 | Link to Chapter 6 |
| **Total** | **10,000** | |

### Chapter introduction

- RQ2, and what the chapter adds to C1, C2 and C3 (`THESIS_PLAN.md` section 2).
- The parts Chapter 4 described, by pointer; the sources (Paper 3 rev. R).
- The order of the sections.

### 5.1 The two-vessel scope and the rules as encoded

- One target vessel among static obstacles, in basins and channels.
- Each rule in scope as the reward and the classification encode it; what is excluded.
- The narrow-channel convention, anchored in Rule 9(b), with both qualifications (section 2).
- "Narrow" for this vessel (pointer to Section 3.4), and why the convention also holds in the
  basin.
- What is not claimed: a width at which Rule 9 applies in law. The other limits (channels tested in simulation only; the IMO's unsettled
  position on uncrewed vessels) are stated in Chapter 9.

### 5.2 Encounter assessment

- The steps in order, as Paper 3's Algorithm 1 runs them (pseudo-code may be adapted).
- Bearing and heading-crossing angle against the path tangent, so that an avoidance turn does
  not relabel the encounter; the class bands (after Waltz and Okhrin {Waltz, 2023}); overtaking
  tested first.
- TCPA and DCPA from the tracks; the asymmetric ship domain (2L ahead, L astern, b abeam;
  3.14, 1.57 and 1.25 m), why it is compressed; d_req = 2.5 m; the collision-risk index.
- `[Table 5.1: class bands and encounter constants, adapted from Paper 3 Table 2]`

### 5.3 Engagement and the held encounter

- The engagement condition; what is held at engagement and why (tracker noise cannot reverse
  the required turn); clearing and re-engagement; the release after N_clr steps.
- `[Figure 5.1: the engagement state machine, source: Paper 3 Figure 2 (to draw)]`

### 5.4 Geometric framework for constrained encounter responses

- The required lateral offset and the proximity weight; Rule 9 precedence; the room on each
  side; the width thresholds as design reasoning (section 2).

### 5.5 Tracking and the target and encounter features

- The tracker in one paragraph: gated scan, segmentation, motion compensation, association,
  constant-velocity Kalman filter, the static/moving test (Paper 3 Section 2.3.1).
- The target features (16) and the encounter features (14, the previous action included):
  each group, its encoding and why the policy needs it.
- That the target also appears in the range-sensor sectors (Chapter 4).

### 5.6 Ship-domain and COLREGs reward terms

- The ship-domain term (weight 12.5) and the COLREGs group (weight 9.0, perceived and held
  encounter, engaged only), each term with its rule and its bound.
- The exceptions R-5 and R-2 (Eq. 25) that Chapter 4 named; the smoothness relaxation after
  engagement.
- The hierarchy and the 300 > 180 bound by pointer to Section 4.5.
- `[Table 5.2: the COLREGs and ship-domain terms, adapted from Paper 3 Table 6]`

### 5.7 Results

- The evaluation set-up by pointer to Section 3.11; safety layer off.
- Overall: Table 11 and the McNemar tests against both comparators (C-1).
- Basin against channel in the decoupled part (C-8).
- By encounter type, and the six snapshots with the rule conditions (C-10).
- Learners and seeds (C-11, C-12), with the final-model check.
- Target behaviours (C-13; Table 12).
- The reward check, COLREGs and domain rows (C-14).
- `[Table 5.3: principal results on the test set, source: Paper 3 Table 11]`
- `[Table 5.4: success by target behaviour, source: Paper 3 Table 12]`
- `[Figure 5.2: success by encounter type, source: results/baseline_v3/figures_draft/fig_a_success_by_encounter.png]`
- `[Figure 5.3: six encounter snapshots, source: Paper 3 Figure 7; results/paper_snapshots/]`
- `[Figure 5.4: learning curves of the four learners, source: results/baseline_v3/figures_draft/fig_b_learning_curves.png]`

### 5.8 Failure analysis

- As in section 2: where and how the policy fails, from the stated numbers.

### 5.9 Development record

- As in section 2, in the order: test set versions; COLREGs-VO replaced; baseline-v4.3 not
  adopted; the RecurrentPPO seed 1 collapse and the TQC seed 2 resumption.

### Chapter summary

Three to five sentences: the encounter parts of the formulation; the result against the
comparators and across learners; where the policy fails. Chapter 6 adds the safety layer.

## 4. Drafting order

1. 5.1-5.4 (rules, assessment, engagement, framework).
2. 5.5-5.6 (features and reward terms).
3. 5.7 (results).
4. 5.8-5.9, then the chapter introduction and summary.

One group per request. Prompt for the first: "Read the Chapter 5 brief and draft Sections
5.1-5.4." When the chat has grown long (two groups plus a revision round), continue in
`Ch05 COLREGs-aware encounters (2)`.

## 5. Open items for the candidate

- **Paper 3's final text.** The source is rev. R. If Paper 3 changes before submission, the
  numbers in Section 5.7 are checked against the final text.
- **The COLREGs text.** The official consolidated text of the International Rules (Rules 8, 9,
  13-17) is needed in `briefs/Ch05_sources/` before any rule other than 9(a), 9(b) and 9(d) is
  quoted.
- **The coupled crossing from port** is the weakest case; Section 5.8 states it without a cause
  beyond Paper 3's reading.
