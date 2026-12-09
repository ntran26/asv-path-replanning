# Chapter 3 brief: Vessel, simulation and learning setup (2026-12-09)

**Chat:** `Ch03 Vessel, simulation and learning setup`. **Budget:** 8,000 words. **Draft file:**
`D\Ch03_vessel-simulation-learning_vK.md`. No earlier draft exists.

The chapter sets out everything the later chapters run on: the vessel, its model and how the
model was identified, the workspace, the simulator, and how the policies were trained, selected
and evaluated. It states no result of Chapters 4-8.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\briefs\Ch03_sources\P3_Sections2-3_and_5_rev09Dec.md`: Paper 3 Sections 2-3 and
   5.1-5.2 from the current draft (9 December), with tracked changes accepted. The main source
   for the final design. It replaces the Paper 3 file in project knowledge, which is older.
2. `P\THESIS\briefs\Ch03_sources\P3_Additional_Material_rev09Dec.md`: the paper's supporting
   tables and algorithms (target speeds, episode generation, comparators, seed ranges).
3. `P\THESIS\briefs\Ch03_sources\P3_AppendicesB_E_rev23Nov.md`: run histories and the seed
   blocks of the episode sets, which the condensed draft dropped.
4. `P\THESIS\briefs\Ch03_sources\bluefin_REPORT.md`: how the training model was identified from
   the July 2026 field logs.
5. `P\MASTER_ARTIFACT_FACTS.md` sections 1 (vessel and dynamics), 2 (classical comparators),
   3 (learners and training), 4 (perception, sensor model only) and 6 (scenarios, curriculum,
   data sets).
6. `P\CURRICULUM_AND_DATA_BRIEF.md`: curriculum, scenario generation, seed namespaces, the three
   data sets.
7. `P\FIELD_CALIBRATION_PLAN.md` sections 1-2: what the identified model leaves unmeasured.
8. `P\FIELD_SESSIONS_PLAN.md`, the S1-D rows only: the model's predicted turning circles.
9. `P\FORMULATION_EQUATIONS.md`: the action, the decision process and the equations of the model
   as implemented.
10. Project knowledge: the Paper 2 PDF, Sections 2-3, for the components carried over (platform,
    path-relative frame, joint rudder and propulsion action, staged curriculum).

## 2. Rules for this chapter

These add to the project instructions.

- **One model, the one the policies trained on.** The chapter describes the vessel model
  identified from the July 2026 logs, with the values of Paper 3 Table 1. The calibration
  sessions S1 and S2, and any model refitted from them, belong to Chapter 8. Where Chapter 3 needs
  them, it says so in one sentence ("Chapter 8 compares this model with measurements on the
  vessel") and states no field value.
- **What is identified and what is assumed.** Keep the distinction of Paper 3 Section 2.1.2 and
  `FIELD_CALIBRATION_PLAN.md` section 2. Identified: the parameters of Table 1, from 14 July runs,
  validated on 6 held-out runs, with 28 run-level bootstrap resamples. Assumed, not identified:
  sustained turns (priors), the square thrust law away from 12 RPM, reverse thrust (efficiency
  0.5, used only by the safety layer), and the actuator split inside the 0.73 s delay. The
  identification data centre on about 1.14 m/s at 12 RPM, and the policy cruises at 0.558 m/s
  (6 RPM): manoeuvring at the operating speed is an extrapolation, and the text says so.
- **MMG.** The rudder force follows the MMG form (Eqs. 6-7 of the source). The report records
  that the nondimensional MMG hull derivatives of the earlier model were numerically inert
  (`bluefin_REPORT.md` section 1.3); the hull terms of the current model are the identified
  coefficients of Table 1. Describe the model as in `THESIS_FACTS.md` (3-DOF, Fossen form,
  MMG-style hydrodynamic and rudder terms), and never present an MMG derivative table as
  governing the model. Section 1 and 2 of the report are development history: at most two
  sentences, in 3.3.
- **Turning circle and leg spacing (3.4).** The model's turning is a prior, not a measurement:
  at full rudder, radius 5.3 m at both 6 and 12 RPM (radius 3.05 L imposed as a constraint),
  10.0 deg/s at 12 RPM. Radio-control turns logged on the vessel in February 2026 were tighter,
  radius 2.4 m at 0.85 m/s and 3.9 m at 1.34 m/s, about 19 deg/s (`FIELD_SESSIONS_PLAN.md`,
  S1-D; `FIELD_CALIBRATION_PLAN.md` O-3). State both, say that Chapter 8 reports the measured
  circles, and give the survey consequence in these terms: the turning circle limits how closely
  adjacent legs can be joined by a single turn; closer legs need a wider turn or skipped legs.
  No leg-spacing value is stated as a result.
- **Sensor model and staleness (3.6).** The simulated LiDAR casts exact rays, without per-beam
  range noise or dropout; the pose and motion estimate carries noise (Paper 3 Table 4). The
  simulator can also reproduce pose staleness as measured on the July bridge: 443 of 1,085 frames
  (0.408) were computed with the previous frame's pose. The current bridge waits for each frame's
  pose (0 of 1,085 stale in replay), so training used a staleness probability of 0
  (`src/constants.py`, `POSE_STALE_PROB = 0.0`, `MEASURED_POSE_STALE_PROB = 0.408`; copied here
  because the chat cannot read `src/`). Tracking, encounter classification and the observation
  branches belong to Chapters 4 and 5: Chapter 3 gives the sensor model and the perception
  parameters only, and points forward.
- **Own work.** Carried over from Paper 2 and cited to it once where introduced: the platform and
  its mass and added masses, the path-relative frame, the joint rudder and propulsion action, the
  staged propulsion curriculum (`CHAPTER_SOURCES.md`, citation table). The first study's choice of
  SAC over PPO is cited to Paper 1 in one sentence (3.8). Paper 3 components (the final
  formulation, the test set and its feasibility check, the comparators) are cited to Paper 3 once
  per section, not sentence by sentence.
- **Learners.** Four learners, three seeds each, one shared network, no per-learner tuning.
  The deployed policy (SAC seed 0) and how it was chosen are stated in 3.10 with the rule of
  `THESIS_FACTS.md` section 9: the learner family was chosen on the test set, and the text says
  so; the field trials are the independent evaluation. No test-set result appears in this
  chapter; the selection is described, not its numbers.
- **Terms.** "Own vessel" (the paper's "own ship"); "validation set"; "coupled"/"decoupled";
  "the test set" (its digest once, in 3.11); "reference layouts L1-L3"; "deployed policy".
  Propulsion in RPM. Australian/British spelling.
- **Numbers.** Only from the files of section 1, `THESIS_FACTS.md` and
  `PAPER3_CLAIMS_AND_TABLES.md`. Paper 3's reference numbers [n] map to keys through
  `REFERENCES.md` (P3[n]). A missing fact is `[CHECK: what is needed]`; anything that waits on the
  calibration sessions is `[PENDING: S1]`.
- **Additional Material.** Paper 3 has no supplementary material; its Additional Material is an
  uncited working file. Use it as a source in the facts lists only; text and captions cite
  Paper 3 itself, never its tables S1-S20 or algorithms S2-S14.
- **Not in this chapter:** test-set results, learning curves (Chapter 5), the reward and its
  check (Chapters 4 and 5), the safety layer (Chapter 6), the bridge (Chapter 7), field results
  (Chapter 8), the Froude scaling paragraph beyond two sentences.

## 3. Structure and budgets

| Section | Words | Main sources |
|---|---|---|
| Chapter introduction | 200 | `THESIS_PLAN.md` section 3 (Chapter 3) |
| 3.1 The Bluefin platform and its sensors | 500 | `THESIS_FACTS.md` section 2; MAF section 1; P2 Section 2; P3 Section 5.1 |
| 3.2 The manoeuvring model and actuator model | 1,000 | P3 Section 2.1.2 and Table 1; `FORMULATION_EQUATIONS.md` |
| 3.3 Identification | 800 | `bluefin_REPORT.md`; `FIELD_CALIBRATION_PLAN.md` sections 1-2 |
| 3.4 The turning circle and survey leg spacing | 400 | `FIELD_SESSIONS_PLAN.md` S1-D; `FIELD_CALIBRATION_PLAN.md` O-3 |
| 3.5 Workspace: basin, channels and reference layouts | 700 | P3 Sections 2.1.3-2.1.4; MAF sections 6 and 7.6; `CURRICULUM_AND_DATA_BRIEF.md` section 3 |
| 3.6 The simulator | 1,000 | P3 Sections 2.1.1, 2.1.4, 2.3.1 (sensor), Table 4; Additional Material Tables S1-S4, Algorithm S2 |
| 3.7 Domain randomisation | 400 | P3 Section 2.1.2 and Table 1; `bluefin_REPORT.md` (`sample_params`) |
| 3.8 Learners and network | 800 | P3 Section 3.1 and Table 9; Appendix B; MAF section 3 |
| 3.9 Curriculum | 500 | P3 Section 2.3.5 and Table 8; `CURRICULUM_AND_DATA_BRIEF.md` section 4 |
| 3.10 Training protocol and checkpoint selection | 500 | P3 Section 3.2; Appendix B (run histories) |
| 3.11 Evaluation design | 1,000 | P3 Sections 3.3-3.4 and Table 10; Appendix E; Additional Material Tables S11-S16 |
| Chapter summary | 200 | Link to Chapter 4 |
| **Total** | **8,000** | |

### Chapter introduction

What the chapter sets out, in the order of the sections, and that Chapters 4-8 run on it.

### 3.1 The Bluefin platform and its sensors

- The vessel: dimensions, mass, one propeller and a stern rudder (±40°); the 360° 2D LiDAR at
  the bow, 720 beams at 0.5°, range 1.0-16 m; localisation by registering the scan to the map.
- The basin: 25 m × 10 m, indoor, calm water; the 2 Hz decision cycle.
- One sentence pointing to Chapter 7 for the computers and the link.
- `[Figure: the Bluefin vessel with the LiDAR, source: Paper 2 Figure 1 or a new photograph]`

### 3.2 The manoeuvring model and actuator model

- Kinematics and the 3-DOF dynamics with the rudder and propeller forces, in the source's sign
  conventions (heading from the y axis, sway positive to starboard); the rudder normal force and
  inflow; the thrust law; the actuator chain (transport delay, rate limit, first-order lag).
- The action mapping: rudder command and propulsion command in RPM, no astern for the policy;
  cruise at 6 RPM and 0.558 m/s on the nominal model.
- Table 3.1: vessel and simulation parameters (Paper 3 Table 1, with the identified values and
  their bootstrap intervals).

### 3.3 Identification

- Data: the July 2026 field logs, 14 runs fitted (2 July), 6 held out (3 July); the replay and
  what had to be corrected first (two sentences at most).
- Method: the fit, the 28 run-level bootstrap resamples, and the acceptance tests.
- What the data do not cover, as assumptions: sustained turns, thrust away from 12 RPM, reverse
  thrust, the actuator split, low-speed sway and yaw decay. Why weakly identified, correlated
  parameters led to blending whole bootstrap vectors (3.7).
- One sentence: the calibration sessions measure these, and Chapter 8 reports them.

### 3.4 The turning circle and survey leg spacing

- The model's predicted full-rudder turning circle at the cruise and identification settings,
  as a prior; the tighter February radio-control turns; Chapter 8 for the measured circles.
- The survey consequence, worded as in section 2.
- `[Figure: predicted turning circles of the model against the February radio-control turns,
  source: field_sessions_figures/cal_03_turning_circles.png]`

### 3.5 Workspace: basin, channels and reference layouts

- Basin mode: start and goal lines, slanted legs, the navigable polygon inset 0.40 m, the walls
  registered beyond it.
- Channel mode: variable width, the path stationed to starboard, used only for head-on, crossing
  and overtaking.
- The navigable boundary from the map, not the sensor.
- The reference layouts L1-L3 (MAF section 7.6): their panels and legs, and that they come from
  the basin layouts of Paper 2.
- `[Figure: workspace geometries, basin, channel and a coupled layout, source: P3 Figure 1]`

### 3.6 The simulator

- The decision process: one action per 0.5 s, physics at 0.1 s, the episode cap, goal and
  collision conditions, the discount.
- Episode generation by encounter class: types and shares, speed bands, time to CPA and miss
  distance, solved backward for the spawn (Additional Material Algorithm S2, Tables S1-S4).
- Static panels: decoupled placement and the three coupled motifs; the A* route check and the
  space-time solvability check.
- Target vessel models: constant velocity in training, one speed change in stage 7; reactive and
  noncompliant targets in evaluation only (pointer to 3.11).
- The sensor model and pose noise (Table 4 values), and the staleness model as in section 2.
- Ground truth is used for the physical reward terms only; the policy input comes from onboard
  perception (pointer to Chapters 4 and 5).

### 3.7 Domain randomisation

- Per episode: a blend of two of the 28 bootstrap vectors with Gaussian jitter of 5 % of each
  parameter's bootstrap standard deviation; why whole vectors.
- What is not randomised: sensor ranges (exact rays), disturbances (calm basin).
- The question this leaves for the field, without an answer here: whether the vessel lies inside
  the randomised range (Chapter 8, C-19).

### 3.8 Learners and network

- PPO, recurrent PPO, SAC and TQC, one paragraph each on what the method does, citing its paper;
  PPO and SAC from Stable-Baselines3, recurrent PPO and TQC from SB3-Contrib.
- The shared network: scene encoder, target-slot encoder gated by the presence bit, actor and
  critic heads.
- Table 3.2: learner settings (P3 Table 9). No per-learner tuning; why PPO's settings come from
  the formulation's development.
- The earlier SAC-over-PPO choice in Papers 1 and 2, one sentence.
- `[Figure: network diagram, source: P3 Section 3.1]`

### 3.9 Curriculum

- The seven stages over 3.0 M steps (Table 3.3, from P3 Table 8); the slow-start share; why
  reactive targets are excluded from training.
- The staged propulsion curriculum of Paper 2, and what changed.

### 3.10 Training protocol and checkpoint selection

- Ten parallel simulators, 3.0 M steps, three seeds; validation every 200,000 steps with the
  safety layer off; score goal rate − 2 × collision rate; best checkpoint per seed; the final
  model also tested.
- The deployed policy: the family by the three-seed test mean, the seed by validation score;
  the test set therefore chose the family, and the field trials are the independent evaluation.
- Run histories: seed 0 in two parts, TQC seed 2 resumed after an interruption; the rule that no
  run is retrained for its result (Appendix B).

### 3.11 Evaluation design

- The validation set (270: 120 decoupled, 150 coupled) and its uses.
- The test set: 1,000 held-out episodes (664 decoupled, 336 coupled), digest once, composition
  by class (`THESIS_FACTS.md` section 3), disjoint seed ranges, the feasibility check and the
  67 episodes replaced. Table 3.4: composition of the validation and test sets (P3 Table 10).
- Target behaviours in the test set: constant speed, reactive (VO rule), noncompliant head-on,
  one speed change.
- Metrics and statistics: the metric list, snapshots against track-based rule conditions instead
  of per-rule rates, three-seed means with the seed range, pooled rates and interquartile means.
- The classical comparators: LOS-DWA and the encounter-specific VO, on the same onboard inputs,
  tuned on the validation set; one paragraph each.

### Chapter summary

Three to five sentences: the vessel and its model with what is identified and what is assumed,
the simulator and training, and the evaluation design; Chapter 4 begins the results with path
following and static obstacles.

## 4. Drafting order

1. 3.1-3.4 (the vessel and its model).
2. 3.5-3.7 (workspace, simulator, randomisation).
3. 3.8-3.10 (learning).
4. 3.11.
5. The chapter introduction and summary last.

One group per request. Prompt for the first: "Read the Chapter 3 brief and draft Sections
3.1-3.4." When the chat has grown long (two groups plus a revision round), continue in
`Ch03 Vessel, simulation and learning setup (2)`.

## 5. Open items for the candidate

- Calibration sessions S1 and S2: Chapter 3 waits on nothing from them, but if the policies are
  retrained on a refitted model, Table 3.1 and 3.3-3.4 change.
- Table S8 of the Additional Material (identification procedure and fit statistics) is still a
  placeholder in Paper 3; 3.3 is written from `bluefin_REPORT.md`, and the two should agree once
  Table S8 is written.
- Photograph of the vessel for 3.1, if Paper 2's figure is not reused.
