# Thesis plan (agreed 2026-11-21)

The plan of record for the thesis. It supersedes the completion plan in the Year 3 report
(15 Nov 2026) and `PhD/0 Thesis/THESIS_STRUCTURE.md` (revision 2, 8 Sep 2026). The reasoning
behind it is in `THESIS_PLAN_REVIEW.md`. Facts, numbers and terminology are in `THESIS_FACTS.md`;
the sources for each chapter are in `CHAPTER_SOURCES.md`; format and style rules are in
`FORMAT_AND_STYLE.md`.

## 1. Principles

1. **One study per chapter.** Chapters 4-6 each carry their own method and results, as in the
   two AMC theses used for reference (King 2024, Goh 2023). Chapter 3 holds what they share.
2. **The final formulation is the main source.** Paper 3's formulation, the corrected version,
   is described throughout, including the static-obstacle part in Chapter 4. Components that
   Paper 3 carries over unchanged, or with stated changes, are cited to Paper 2. The main
   examples are the feasibility sector pooling (Paper 2, Algorithm 1), the path-relative frame
   and the joint rudder and propulsion action. Paper 1, mostly open water, appears as
   development only.
3. **Evidence first.** Every number comes from `THESIS_FACTS.md` or the files it names. No claim
   goes beyond `PAPER3_CLAIMS_AND_TABLES.md` or the thesis-level questions below.
4. **Thesis-only depth goes where the papers were compressed:**
   - the vessel model;
   - the runtime safety layer;
   - the deployment bridge;
   - the field programme;
   - the development record, including negative results (dropped 2026-12-27; Section 5.10 is removed).

## 2. Governing question, research questions, contributions

**Governing question.** How can an autonomous surface vessel follow survey legs,
avoiding static obstacles and another vessel with COLREGs-aware behaviour from onboard
sensing alone, and how well does a policy learned in simulation transfer to a physical vessel?

| | Research question | Chapters |
|---|---|---|
| RQ1 | What observation and reward let one learned policy follow a leg, avoid static obstacles and keep to navigable water, from onboard range sensing, own-vessel state and path geometry? | 3, 4 |
| RQ2 | Can the same policy resolve two-vessel encounters among static obstacles in basins and channels with encounter-consistent, COLREGs-aware behaviour? How does it compare with classical comparators and with other learners trained on the same formulation? | 5 |
| RQ3 | What does an engineered runtime safety layer add to the learned policy, and at what cost? | 5 |
| RQ4 | How does the policy perform on a physical vessel? How large is the simulation-to-field gap, and is it due to the vessel's dynamics or to perception and localisation? | 6 |

| | Contribution | Chapters |
|---|---|---|
| C1 | One formulation for leg following, static-obstacle avoidance, boundary keeping and two-vessel COLREGs-aware encounters, with narrow-channel (Rule 9) precedence encoded geometrically and a reward whose bounded terms enforce the intended hierarchy | 4, 5 |
| C2 | An onboard-perception observation: feasibility sector pooling (Paper 2), extended with the map-derived boundary, the tracked target and the encounter context | 4, 5 |
| C3 | An evaluation design: a feasibility-checked, held-out 1,000-episode test set; checkpoint selection on the validation set; four learners with three seeds each; two classical comparators | 3, 5 |
| C4 | A runtime safety layer: a predictive filter plus a permanent emergency stop, which reduces own-vessel collisions and is evaluated apart from the policy | 5 |
| C5 | A simulation-to-real pipeline, consisting of: an identified vessel model with domain randomisation; a deployment bridge that reproduces the simulator's observations and decisions exactly; and static and encounter basin trials with the gap measured at three levels | 3, 6 |

The survey mission is the frame of the thesis, not a research question. Coverage planning
decomposes a survey area into straight legs, and the thesis studies the local layer that
follows each leg.

## 3. Chapters

| Ch | Title | Words |
|---|---|---|
| 1 | Introduction | 5,000 |
| 2 | Literature review | 7,500 |
| 3 | Vessel, simulation and learning setup | 8,000 |
| 4 | Path following and static obstacle avoidance | 6,500 |
| 5 | COLREGs-aware encounters (Section 5.9, the runtime safety layer, about 2,700) | 12,000 |
| 6 | Field validation and simulation-to-field transfer (Section 6.1, the deployment bridge, 4,000) | 11,500 |
| 7 | Discussion and conclusions | 5,500 |
| | **Body text** | **56,000** |

Two chapters were merged on 2026-12-11 (user decisions), so the thesis has seven chapters:
- the deployment bridge is Section 6.1 of the field chapter;
- the runtime safety layer is Section 5.9 of Chapter 5.

**State (2026-12-27).** Every section that does not wait for the water is in the Word master, Chapters 1
to 7 and Appendices A to I (AW35). The calibration sessions are part of Section 3.4 since AW35, so Sections
6.3–6.7 became 6.2–6.6. The calibration part of Section 3.4, Appendix A.8, Sections 6.4–6.6 and the trial parts
of Chapter 7 are markers; the abstract is still to be written.

The renumbering of the drafts is listed in `corrections/Renumbering_2026-12-11.md`.

Front matter, tables, references and appendices fall outside the UTAS word count.

**Chapter 1, Introduction.**
1. Motivation: survey legs with limited room to manoeuvre, and why narrow channels and
   Rule 9 matter for a survey mission (`planning/RULE9_SIGNIFICANCE.md` points 1, 2 and 5;
   decision 2026-12-10): surveys are run where channels are; the legs follow the channel, so
   each leg is a reach of it; Paper 3 adds traffic to the restricted water of Paper 2, and Rule
   9 governs traffic there; and narrow channels are seldom addressed in collision-avoidance
   research (point 6, {Burmeister, 2021}, finding only). Sources: {International Hydrographic
   Organization, 2020} (edition to confirm), {Specht, 2024}, {Schmidt, 2020}. C1 is unchanged.
2. The survey mission and the two-level architecture. Coverage planning gives straight legs;
   the local layer follows them. This is why the policy is trained on straight legs.
3. Scope and its evolution since Confirmation of Candidature:
   - the sonar payload is out of scope;
   - the WAM-V with radar became the model-scale Bluefin with a 2D range sensor;
   - MOOS-IvP and Gazebo became a custom simulator;
   - environmental disturbance (CoC RQ2) is out of scope, because the trials run in a calm
     basin.
4. Governing question, research questions, contributions.
5. Publications and how they map to chapters.
6. Thesis outline.

**Chapter 2, Literature review.**
1. Survey missions and coverage path planning, briefly.
2. Classical guidance and collision avoidance for surface vessels: LOS, APF, DWA, VO, MPC and
   rule-based methods.
3. Deep reinforcement learning for ASV navigation, including COLREGs-aware learning.
4. COLREGs in restricted waters: Rule 9, narrow channels, and constrained manoeuvres, with the
   encounter rules embedded in the formulation (`RULE9_SIGNIFICANCE.md` section 1a; no Rule 3(g)
   or 8(f)); ASV survey practice; the IMO regulatory scoping exercise for autonomous
   ships (`RULE9_SIGNIFICANCE.md` sections 1, 2 and 4; added to the complete draft by
   `corrections/Ch02_v10_corrections.md`, AD1-AD2).
5. Simulation-to-real transfer for learned marine control: identification, randomisation,
   onboard perception and field validation.
6. Gap analysis, leading to RQ1-RQ4.

**Chapter 3, Vessel, simulation and learning setup.**
1. The Bluefin platform and its sensors.
2. The 3-DOF manoeuvring model and the actuator model.
3. Identification: method and calibrated parameters (Appendix A).
4. The turning circle and the minimum leg spacing it implies for a survey.
5. Workspace: basin, channels and the reference layouts L1-L3.
6. The simulator: episode structure, sensor model, staleness, target vessel models.
7. Domain randomisation.
8. Learners and network.
9. Curriculum.
10. Training protocol and checkpoint selection.
11. Evaluation design:
    - the validation set;
    - test set v4 and the feasibility check;
    - target behaviours;
    - metrics and statistics;
    - the classical comparators (LOS-DWA, encounter-specific VO).

**Chapter 4, Path following and static obstacle avoidance.** Paper 3 is the main source;
unchanged components are cited to Paper 2.
1. The path-relative frame and the leg-following task.
2. The lidar branch: feasibility sector pooling (Paper 2, Algorithm 1) and the four changes in
   the final version (map-gated input, 27 non-uniform sectors, true beam spacing).
3. The boundary branch.
4. Ego and path features.
5. Static and path-following reward terms, and the bounded-term hierarchy, as Paper 3's reward
   only (Paper 2's reward is not shown; decision 2026-12-10).
6. Terminal conditions.
7. Results:
   - the deployed policy on the test set's no-target and null-encounter episodes;
   - path-following quality;
   - the static evaluation by obstacle count (section 5, item 1).
8. Development: the raw LiDAR beams with global position and heading (Paper 1, open water) to
   the pooled sectors and path-relative frame (Paper 2) to the final observation, with what
   changed and why. (Corrected 2026-12-10: Paper 1 used raw beams, not a grid observation.)

**Chapter 5, COLREGs-aware encounters.**
1. The two-vessel scope.
2. The ship domain.
3. The rules as the reward encodes them (`RULE9_SIGNIFICANCE.md` section 1a): 8(a), (b), (d)
   and (e); 9(a), (b), (d) and (e); 13; 14; 15 and 16 under the narrow-channel convention;
   17(a)(i). The convention is anchored in Rule 9(b), with both qualifications, stated without a
   rule number (point 3).
4. Encounter classification, engagement and the latched encounter.
5. The geometric framework for constrained encounter responses (Rule 9 precedence and width
   thresholds, as design reasoning).
6. Tracking, and the target and context branches.
7. The COLREGs reward terms.
8. Results:
   - the test set against the comparators (C-1);
   - basin against channel (C-8);
   - snapshots by encounter type with the rule conditions (C-10);
   - learners and seeds (C-11, C-12);
   - target behaviours (C-13);
   - the reward scale audit (C-14).
9. Failure analysis.
10. Runtime safety layer (Section 5.9; the former Chapter 6, merged 2026-12-11), in more detail
    than Paper 3 (`corrections/Ch05_v5_corrections.md` AQ1-AQ2):
    - purpose and position: Rule 8(e) in two layers; reduce own-vessel collisions; onboard
      information only; between the policy and the actuators; never credited to the policy;
    - the layer's perception and the predictive filter, with one algorithm;
    - the permanent emergency stop: the 2.5 s trigger, full astern, the commitment;
    - the evaluation rule and the results on the test and validation sets, layer off against
      on (C-7);
    - what the layer does not claim: no guarantee, the braking convention, development on the
      test set.
    The parameters, the two reverse-thrust models and the stopping profiles go to Appendix F.
    Run time and shadow mode on the vessel are in Section 6.1.
11. (Dropped 2026-12-27.) The development record: test set v1 to v4, baseline-v4.3 not adopted, COLREGs-VO replaced,
    the RecurrentPPO seed 1 collapse.

**Chapter 6, Field validation and simulation-to-field transfer.** The deployment bridge is its
first section (merged 2026-12-11).
1. Section 6.1, the deployment bridge (4,000 words; `briefs/Ch07_BRIEF.md`):
   - the system and the link: vessel-control computer and shore laptop, the vessel's UDP stream
     and the ROS 2 relay, message formats, the 2 Hz decision cycle;
   - the observation adapter: the simulator's own environment class with its sensors replaced
     by the measured scan and pose, so the same perception code runs on real data;
   - pose synchronisation, the ego-motion estimate over the decision interval, stale frames;
   - command mapping and the sign conventions;
   - the safety layer in shadow mode (the worker) and in active mode, and why its run time
     keeps it in shadow mode on the water (T-14); the operator stop;
   - logging on one clock, and offline replay;
   - verification:
     - parity with the simulator (32/32 runs, 1,497 decisions exactly equal, on three
       computers);
     - replays of the July logs (in process and over loopback UDP) and the February logs (in
       process);
     - the relay and lab checks;
     - run time on three computers.
2. Calibration sessions S1 and S2: sensor and model checks, identification runs.
3. The trial protocol, safety and run validity, with the gate before the trials. The gate
   includes the bridge's open issues: phantom moving tracks, telemetry resolution, the pose
   source and reference point, the map frame.
4. Scenario families A, B and C, and the 15-case field test suite.
5. Results F1-F5: runs by scenario, encounter behaviour, the sim-to-field comparison, the
   vessel model, perception on the water (C-15 to C-20).
6. Shadow-mode safety layer on the water (C-20).
7. The gap across the Paper 2 static campaign and the Paper 3 campaign.

**Chapter 7, Discussion and conclusions.**
1. Answers to RQ1-RQ4, each tied to tables and figures.
2. Cross-study synthesis:
   - what the observation needed;
   - why off-policy learners led;
   - what the safety layer can and cannot do;
   - where the gap came from.
3. Limitations, stated as design consequences, including the Rule 9 limits
   (`RULE9_SIGNIFICANCE.md` section 2): channels tested in simulation only; the IMO's position
   on the COLREGs for uncrewed vessels unsettled ({International Maritime Organization, 2021}); no legal applicability of Rule 9 at model scale and no width as a
   legal criterion; channels narrower than tested.
4. Implications for survey.
5. Future work: multi-vessel encounters; Rule 17(a)(ii); disturbance; the sonar payload and
   survey-quality replanning; fine-tuning from field data.
6. Concluding remarks.

**Appendices.**

| | Content |
|---|---|
| A | Vessel model: parameters, identification, fit statistics |
| B | Reward specification |
| C | Encounter classification thresholds |
| D | Learner hyperparameters and curriculum schedule |
| E | Evaluation sets: composition, digests, feasibility check |
| F | Classical comparators; safety-layer parameters, the two reverse-thrust models and the stopping profiles |
| G | Full results tables with intervals |
| H | Field trial run sheet, log index and data management |
| I | Data and code availability |

## 4. What the thesis does not claim

- COLREGs compliance, legal or per rule. The behaviour is COLREGs-aware, and no compliance rate
  is reported.
- Behaviour in channels narrower than those tested, or a width at which Rule 9 applies in law.
- Robustness to perception poorer than nominal, to wind, waves or current, or with a sensor
  other than the 2D LiDAR.
- That the rule-related behaviour is learned rather than supplied: no ablation separates them.
- A ranking of SAC over TQC, or any learner difference below about 0.05.
- That the safety layer guarantees collision avoidance or raises success.
- A field success rate comparable with the test set's.
- Multi-vessel encounters, or operation outside one calm basin.
- Coverage completeness.

## 5. Work still to run for the thesis

| # | Item | Status | Chapter |
|---|---|---|---|
| 1 | Static evaluation of the deployed policy by obstacle count, against LOS-DWA: evaluation only, no training | Done 2026-12-10 (Run 1, set v1.1; `THESIS_FACTS.md`) | 4 |
| 2 | Field trials and calibration sessions | Planned; next basin booking | 3, 6 |
| 3 | Simulated multi-leg survey with coverage completeness under avoidance (turns by a waypoint controller) | Not run (decided 2026-12-24, T3) | - |
| 4 | Encounter-context ablation (one variant, three seeds) | Only if Paper 3's reviewers ask for it | 5 |

## 6. Writing order

| Period | Chapters | Waiting on |
|---|---|---|
| Now to mid-Dec 2026 | 2; 4 (Run 1 done 2026-12-10); Section 6.1 (the bridge), since the bench work is done; the frame section of 1 | Nothing |
| Dec 2026 to Jan 2027 | 5, with the safety layer as Section 5.9, 3 as the calibration sessions report | Paper 3's final text; session S1 |
| Jan to Feb 2027 | 6 (Sections 6.4 to 6.6) | Sessions T1 and T2 |
| Feb to mid-Mar 2027 | 7, 1 in full, abstract and front matter. Intention to Submit by 19 Mar 2027, with an abstract of at most 2,000 characters and a 40-word summary | Everything above |
| Mar 2027 | Full draft to supervisors | |
| Mar to May 2027 | Revision, formatting, submission on 14 May 2027 | |

## 7. Open decisions

**Setting (2026-12-24).** The thesis's own statements no longer use "confined water(s)", which is
not in the project title. The setting is a survey leg with limited room on either side, which the
vessel follows closely; "restricted water" and "narrow channel" stay for the literature and for
Rule 9. "Confined" stays only where it describes a cited work. Papers 2 and 3 keep their wording.

**Paper 3 (2026-12-24)** is submitted after the field trials, not in December 2026 to January 2027.
Its status when the thesis is submitted (14 May 2027) depends on the trial dates.

| # | Decision | Status |
|---|---|---|
| T1 | Title, from the candidates below | "in Confined Waters" dropped 2026-12-24, because it is not in the project title; working title below, to be put to the supervisors |
| T2 | Citation style (numeric or author-year) and typesetting (Word with EndNote, or LaTeX) | Typesetting decided 2026-12-11: Word with EndNote. First built from the drafts by `build/build_thesis_docx.py`; since 2026-12-11 `PhD/0 Thesis/Thesis_master.docx` is the master, edited with tracked changes (`PROJECT_SETUP.md`). Citation style decided 2026-12-24: Vancouver (numeric) for now |
| T3 | Whether the optional multi-leg survey (section 5, item 3) is in scope | Decided 2026-12-24: no. The boustrophedon survey is mentioned only as the bridge from the mission to the single leg; no multi-leg run is made or promised |
| T4 | How generative-AI assistance is disclosed under UTAS rules | Decided 2026-12-24: the thesis text does not mention it. The current rules of UTAS and of the journal are still to be checked before submission; no text states that no such tool was used |
| T5 | Run 1, the static evaluation | Done 2026-12-10; reported in Section 4.7.5 |

**Title candidates.** "LiDAR" stays out of the title, as for Papers 2-3.
- Proposed (2026-12-24, candidate 2 without "in Confined Waters"; working title, to be put to the supervisors): *Deep
  Reinforcement Learning for COLREGs-Aware Navigation of an Autonomous Survey Vessel*.
- Title registered at Confirmation of Candidature (September 2024): *Machine Learning based in-situ
  path coverage replanning and control algorithm for an ASV to carry out surface/bathymetric survey
  missions using sonar and navigation sensors*. Neither coverage planning nor sonar is part of the
  work as carried out (Section 1.3).
