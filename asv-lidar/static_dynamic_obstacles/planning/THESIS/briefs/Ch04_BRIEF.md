# Chapter 4 brief: Path following and static obstacle avoidance (2026-12-10)

**Chat:** `Ch04 Path following and static obstacles`. **Budget:** 6,500 words. **Draft file:**
`D\Ch04_path-following-static_vK.md`. No earlier draft exists.

The chapter is the first study chapter. It answers the first research question (RQ1): what
observation and reward let one learned policy follow a leg, avoid static obstacles and keep to
navigable water in confined water, from onboard range sensing, own-vessel state and path
geometry. It describes the static and path parts of the final formulation and the evidence for
them. Chapter 5 covers the target, the encounter and the COLREGs parts of the same formulation.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\briefs\Ch03_sources\P3_Sections2-3_and_5_rev09Dec.md`, Sections 2.1.1, 2.3.1-2.3.3
   and 2.3.6 only: the task and decision process, perception, observation, reward and reward
   check. Later drafts (blocks P-R) did not change these sections.
2. `P\THESIS\briefs\Ch04_sources\Ch04_static_results.md`: the results this chapter may state,
   computed from the recorded test-set runs.
3. `P\THESIS\briefs\Ch04_sources\Ch04_run1_static_eval.md`: Run 1, the static evaluation by
   obstacle count (800 episodes, three methods), with what the chapter may state (section 6).
4. `P\FORMULATION_EQUATIONS.md` sections 1, 3.1-3.4, 5 (path, progress, smoothness, obstacle,
   boundary and terminal terms only), 6 and 7.
5. `P\THESIS\THESIS_FACTS.md` sections 3 (observation, reward), 4 ("Static-only" row) and 9.
6. Project knowledge: the Paper 2 PDF (Section 2: Algorithm 1, the observation, the path-relative
   frame, Eqs. 19-26 and Table 2), and the Paper 1 PDF (Section II-B, observation; Section II-D,
   reward), for the development section.
7. The Chapter 3 draft (`D\Ch03_vessel-simulation-learning_v8.md`, or the latest), for the terms,
   symbols and section numbers this chapter refers to.

## 2. Rules for this chapter

These add to the project instructions.

- **Scope: the static and path parts.**
  - In scope: the range-sensor (27), boundary (7), own-vessel motion (3) and path (3) features.
  - The previous action (2) is named and left to Chapter 5's encounter group, where Paper 3
    places it.
  - The target (16) and encounter (14) features, the tracker, the encounter assessment, the
    ship-domain term and the COLREGs terms are stated to exist in one sentence each and pointed
    to Chapter 5. The safety layer is pointed to Chapter 6.
  - Equation numbers are the thesis's own, (4.1) onwards.
- **The range-sensor features include the target.** The pooled sectors hold every gated return
  over ±135°, the target's hull included, because pooling comes before segmentation and
  tracking (`THESIS_FACTS.md` section 3). Never write that the branch holds static obstacles
  only. The aft 90° is left to the tracker.
- **Feasibility pooling: who did what.** Cite the idea to Meyer et al.
  {Meyer, 2020}[Taming] and the form to Paper 2's Algorithm 1 {Tran, 2026}[Drones]. The three
  changes of the final version (map-gated input; 27 non-uniform sectors assigned by bearing;
  the true beam spacing of 0.5°, against Paper 2's 25 uniform sectors and 1.205°) are cited to
  Paper 3 [REF NEEDED: Paper 3]. State that pooled values are not comparable between the two
  studies. Wording as in `CHAPTER_SOURCES.md` ("Citation of the candidate's own papers").
- **The path-relative frame and the joint action** were introduced in Paper 2 and are cited to it
  once. State the changes:
  - the cross-track error is now positive to starboard, the reverse of Paper 2;
  - it is normalised by the distance to the boundary on the vessel's side, so ±1 marks the
    navigable edge at any width;
  - no global position or heading and no clearance cue are observed, so the passing side is
    learned rather than supplied (Paper 3 Section 2.3.2). Paper 2's published observation has
    no clearance feature; attribute none to it.
- **The reward in this chapter:** path following, progress, time penalty, smoothness, the
  static-obstacle and boundary terms, and the terminal rewards (Paper 3 Eqs. 23-24 and 26-28,
  excluding 28b, the domain term).
  - State the bounded-term rule and the full hierarchy. Name the ship-domain and COLREGs places
    in the hierarchy and point to Chapter 5.
  - Exceptions R-5 and R-2 (Eq. 25) are encounter-dependent: name them in one sentence and point
    to Chapter 5.
  - Figure 4 of Paper 3 (the reward drawn from the code, no policy run) belongs here.
- **Only Paper 3's reward is shown** (candidate's decision, 2026-12-10). Paper 2's reward is not
  described, compared, quantified or plotted in this chapter: Paper 3's reward replaces it.
  - Section 4.5 presents the bounded-term rule as a property of the final reward: every term is
    bounded before weighting, so each weight is that term's largest per-step contribution. The
    hierarchy follows by construction, and the realised scales were checked with the deployed
    policy (Paper 3 Section 2.3.6).
  - Section 4.8 may say in one sentence that the reward was rebuilt with bounded terms when the
    formulation was redesigned, with no Paper 2 numbers.
  - Where any Paper 2 parameter is cited elsewhere, Paper 2's published text is the only source,
    never its code or the repository notes.
- **Terminal conditions.**
  - Goal: within 0.5 m of the goal point, or within 1.25 m of the end along the path with
    |e_y| ≤ 1.60 m and no overshoot beyond 1.60 m.
  - Collision: of the hull enlarged by 0.15 m, with a panel, the boundary or the target's hull:
    −300.
  - Truncation at 180 decisions (90 s) with no terminal reward, the learner bootstrapping the
    value of the final state.
  - Why truncation carries no terminal reward: reaching the time limit is not a failure state,
    so the learner bootstraps the value of the final state rather than treating it as terminal.
    No contrast with Paper 2's terminal values. A citation on time limits in reinforcement
    learning is a `[NEW REF]`, checked before use; none is in `REFERENCES.md`.
- **Results: what the chapter may state** (all from `Ch04_static_results.md`):
  - **The no-target episodes (30).** Three panels each, in the coupled part. The deployed policy
    reaches the goal in 28 (two panel collisions), LOS-DWA in 21 and the encounter-specific VO
    in 26.
  - **Path-following quality, stated plainly.** The deployed policy travels faster than the
    0.558 m/s reference (mean speed 0.749 m/s on the test set) and finishes sooner. It follows
    the path more loosely than both comparators: RMS cross-track error 1.42 m on the whole test
    set against 0.51 m for LOS-DWA, and 1.34 m against 0.11 m on the 27 null-encounter episodes
    with no panel, where it starts on the path. The departure has no consistent side.
    State the looser line keeping in wide water as a consequence of an intended design choice
    (confirmed from the formulation records, 2026-12-10):
    - The path term's cross-track error is divided by h_side, the clearance from the path to the
      boundary on the side of the deviation, clipped to 0.60-5.00 m (`src/constants.py`,
      `BASIN_H_SIDE_CLIP`). In a channel this is exactly half the width.
    - The recorded purpose: ±1 marks the navigable edge at any width, so the term means the same
      thing, with the same range, in every channel and in the basin.
    - The consequence: in the basin (half-width about 4.6 m) a given offset in metres costs far
      less than in a narrow channel, and the per-step sum of path following, progress and time
      stays positive out to 0.48 of the half-width (Paper 3 Figure 4b), about ±2.2 m.
    - That the policy can then use the corridor to avoid is an effect, and may be said as one; it
      is not the recorded motive.
    - Also relevant: the speed gate is withdrawn only above 1.2 U_ref, and progress realises a
      larger per-step magnitude than path following (1.45 against 1.37).

    Do not give Paper 2's path term as the reason, and do not mention the withdrawn width sweep.
    Chapter 9 lists survey-grade line keeping as a limitation (pointer only here).
  - **The null-encounter episodes (75): 71 reach the goal (0.947).** Their target is drawn never
    to meet the own vessel, yet the policy's perception engaged an overtaking encounter in 57 of
    them, and all four failures are among those 57. Report this and point the failures to
    Chapter 5. These episodes are not clean evidence of static avoidance.
  - **Run 1** (the static evaluation by obstacle count) is the main static result: 800
    target-free episodes, basin and channels with 0-3 panels, the deployed policy against both
    comparators (`Ch04_run1_static_eval.md`, run 2026-12-10). State only what its section 6
    allows. Figure: `results/static_eval/static_eval_by_panels.png`.
  - **One policy.** The chapter reports the deployed policy (a single run) and the two
    comparators (deterministic, run once). It reports no other learner, because learner results
    need their seed spread and Paper 3 gives ranges only for success. Learner comparisons are in
    Chapter 5.
  - No test-set number beyond those of `Ch04_static_results.md`.
- **Development (4.8).**
  - **Paper 1:** raw LiDAR beams over 270° with the vessel's global position, heading and yaw
    rate, the distance to the path and the bearing to the goal, on a simulated 500 kg vessel
    model with rudder-only control. It considered a grid map and rejected it as slow to train
    (Paper 1 Section II-B).
  - **Paper 2:** feasibility-pooled sectors, the path-relative frame and the joint rudder and
    propulsion action (its published observation, Eq. 13).
  - **The final version:** the map gate, non-uniform sectors, the boundary ray-cast, the
    width-normalised path features, and no clearance cue.
  - For each step, say what changed and why, from the sources only. Paper 1 is "the first study
    {Tran, 2026}[ICMCR]". It did not use a grid observation.
- **Terms.**
  - "Own vessel"; "panel" for a static obstacle where Paper 3 uses it; "coupled"/"decoupled";
    "the test set"; "validation set"; "deployed policy"; "reference layouts L1-L3".
  - The no-target episodes are "the no-target episodes of the coupled part", never by their
    identifier prefixes.
  - Australian/British spelling.
- **Numbers.**
  - Only from the files of section 1.
  - Paper 3's [n] map to keys through `REFERENCES.md`, with the "Paper 3 numbering" table for
    [74]-[78].
  - A missing fact is `[CHECK: what is needed]`.
- **Additional Material.** Not cited in text or captions; used as a source in the facts lists
  only.
- **Not in this chapter:**
  - the tracker and encounter logic (Chapter 5);
  - the learner comparison and learning curves (Chapter 5);
  - the safety layer (Chapter 6);
  - the vessel model and training set-up (Chapter 3, by pointer);
  - field results (Chapter 8).

## 3. Structure and budgets

| Section | Words | Main sources |
|---|---|---|
| Chapter introduction | 300 | `THESIS_PLAN.md` sections 2-3 (RQ1; Chapter 4); `FORMAT_AND_STYLE.md` ("Chapters") |
| 4.1 The leg-following task and the path-relative frame | 600 | P3 Section 2.1.1; P2 Section 2 |
| 4.2 Range-sensor features: feasibility pooling and its three changes | 1,000 | P3 Section 2.3.1 (second paragraph) and Table 4; P2 Algorithm 1; `FORMULATION_EQUATIONS.md` §3.1 |
| 4.3 Boundary features | 400 | P3 Sections 2.3.1-2.3.2; `FORMULATION_EQUATIONS.md` §3.2 |
| 4.4 Own-vessel motion and path features | 500 | P3 Section 2.3.2, Eqs. 21-22; `FORMULATION_EQUATIONS.md` §3.3-3.4 |
| 4.5 Path-following and static-safety reward | 1,200 | P3 Section 2.3.3 (Eqs. 23-24, 26-28; Table 6; Figure 4); P2 Section 2.4.4 |
| 4.6 Terminal conditions | 300 | P3 Section 2.1.1 and Table 6 (terminal row); P2 Table 2 |
| 4.7 Results | 1,300 | `Ch04_static_results.md`; P3 Sections 2.3.6 and 4.1 |
| 4.8 Development: from raw beams to the final observation | 700 | P1 Section II; P2 Section 2; `THESIS_FACTS.md` section 3 |
| Chapter summary | 200 | Link to Chapter 5 |
| **Total** | **6,500** | |

### Chapter introduction

- RQ1 and what the chapter contributes to C1 and C2 (`THESIS_PLAN.md` section 2).
- The publications it draws on: Paper 3 Sections 2.1.1, 2.3.1-2.3.3, 2.3.6 and 4.1; Paper 2 for
  the components carried over; Paper 1 for the development record.
- The order of the sections.

### 4.1 The leg-following task and the path-relative frame

- The task:
  - one policy at 2 Hz, with no separate avoidance mode;
  - the decision process as a partially observed problem, by pointer to Section 3.6;
  - the action and Eq. (3.8), by pointer.
- The path-relative frame (from Paper 2): cross-track and course errors on the path tangent; the
  look-ahead course error.
- Why path-relative: the policy generalises across legs and layouts and needs no global
  position.
- `[Figure: the path-relative frame: path tangent, cross-track error positive to starboard,
  course and look-ahead course errors, distance to the boundary on the vessel's side, source:
  new schematic]`

### 4.2 Range-sensor features: feasibility pooling and its three changes

- **The map gate:** returns outside the map polygon are removed, because the sensor sees beyond
  the basin edge.
- **Feasibility pooling:** within each sector, the pooled range is the largest range at which
  an opening wider than the safe width (0.80 m, the hull inflated by 0.15 m each side) exists.
  The arc between beams at range ρ is Δθ ρ.
- **The 27 sectors and the encoding:** 15 × 6° within ±45°, 8 × 11.25° abeam, 4 × 22.5° on the
  quarters; c_k = clip(1 − ρ̄_k/16 m, 0, 1).
- **The three changes from Paper 2, and why each was made.**
- **The target in the sectors:** the target's hull is included, and the aft 90° is left to the
  tracker (Chapter 5).
- `[Figure: one scan, the map gate, and the 27 pooled sectors around the own vessel, source:
  new figure from the simulator]`

### 4.3 Boundary features

- Seven rays at −90° to +90° from the map polygon at the estimated pose, up to 16 m.
- Why the boundary comes from the map, not the sensor: walls beyond the gate, and wall returns
  that would otherwise read as obstacles.
- Localisation error enters these features (Section 3.6).

### 4.4 Own-vessel motion and path features

- Eqs. 21-22: estimated surge, sway and yaw rate scaled by U_s = 1.116 m/s and 180°/s; the
  cross-track error over h_side; the course and look-ahead course errors over 180°.
- What is not observed, and why: global position and heading, and any clearance cue.
- The noise on the estimates (Section 3.6, by pointer).

### 4.5 Path-following and static-safety reward

- **The bounded-term rule and the hierarchy** (as in section 2).
- **The terms of this chapter:**
  - r_pf: width-normalised cross-track error, course blend 0.25/0.75, the speed gate, and its
    withdrawal above 1.2 U_ref;
  - r_prog: sums to a constant over a completed path, so slowing costs no progress reward;
  - the time penalty;
  - r_smooth;
  - r_obs: exponential, decay 0.6 m, zero beyond 2.0 m hull clearance, nearest panel within
    ±135°;
  - r_bnd: squared hinge from 0.35 m;
  - their weights (Table 6 rows).
- **Ground truth enters only the reward:** the safety terms read true clearances, the
  observation never does.
- **Paper 3 Figure 4,** with its numbers: at contact −15, −11; −3 for path following; +1.25 per
  step on the path at cruise; the sign changes at 0.48 and 0.31 of the half-width.
- `[Table 4.1: reward terms of this chapter, weight, range, input and constants, adapted from
  Paper 3 Table 6]`
- `[Figure: the reward drawn from the code, safety terms against distance and the path sum
  against cross-track error, source: Paper 3 Figure 4]`

### 4.6 Terminal conditions

- Goal, collision and truncation as in section 2.

### 4.7 Results

- The evaluation set-up, by pointer to Section 3.11: the deployed policy and the comparators on
  the test set, safety layer off; rates as counts; continuous metrics as interquartile means.
- The no-target episodes; path-following quality; the null-encounter episodes; the reward-check
  rows for the static terms; Run 1 as a frame (section 2).
- `[Table 4.2: no-target and null-encounter episodes, deployed policy against LOS-DWA and the
  encounter-specific VO, source: Ch04_static_results.md sections 1-2]`
- `[Figure: a no-target episode, trajectory among three panels, source:
  results/paper_snapshots/FS-NT-010.png]`

### 4.8 Development: from raw beams to the final observation

- As in section 2. Keep the order: Paper 1, then Paper 2, then the final version, with the
  reason for each change.

### Chapter summary

Three to five sentences:
- the observation and reward of the static task;
- what the results show, including the looser path following;
- what waits on Run 1.

Chapter 5 adds the target and the COLREGs-aware encounters.

## 4. Drafting order

1. 4.1-4.4 (the task and the observation).
2. 4.5-4.6 (reward and terminal conditions).
3. 4.7-4.8 (results and development).
4. The chapter introduction and summary last.

One group per request. Prompt for the first: "Read the Chapter 4 brief and draft Sections
4.1-4.4." When the chat has grown long (two groups plus a revision round), continue in
`Ch04 Path following and static obstacles (2)`.

## 5. Open items for the candidate

- **Run 1:** the static evaluation by obstacle count (`THESIS_PLAN.md` section 5, item 1;
  decision T5). Done (set v1.1, 2026-12-10); Section 4.7.5 and the summary marker are written
  from `Ch04_run1_static_eval.md`.
- **The null episodes:** the perceived overtaking engagement in 57 of 75 is a Chapter 5 matter;
  Chapter 4 only reports it.
