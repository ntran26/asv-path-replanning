# Paper 3: review of draft Z32 (2026-12-27)

**Text reviewed:** `Paper3_condensed_Z_tracked.docx` at Z32 (SHA-256 `06fcd8d6...`), all tracked
changes accepted, from a temporary copy. Most weight on the passages changed in Z25-Z32 and on
Section 5. Compared with `Thesis_master.docx`, Sections 5.4, 5.9 and 6.1-6.7. Nothing but this file was
written.

**Result:** 17 findings: 4 high, 4 medium, 9 low. Three high findings (R1, R3, R4) are statements about
the trials that no longer match the field plan or the thesis; the fourth (R2) is the contradiction between
Sections 5.1 and 5.2. No wrong result was found in Section 4.

High: a reader or reviewer would be misinformed, or two sections contradict each other. Medium: a claim is
stronger than its evidence, or a needed statement is missing. Low: reference, symbol, wording, length.

**Status after Z34 (2026-12-27):** 15 findings applied (R1, R3, R7, R9-R13, R15 and R17 in Z33; R4, R5,
R8, R14 and R16 in Z34). R2 is on hold. R6 is not applied, by the author's decision. R17
is applied for the status line and the list headings; the markers it names stay.

## Overview

| ID | Section | Subject | Severity | Decision needed | Status |
|---|---|---|---|---|---|
| R1 | 2.3.4 | Safety layer still in shadow mode only | High | no | applied, Z33 |
| R2 | 5.1, 5.2 | Definitions committed before the trials, and pending | High | yes | on hold |
| R3 | 5.1, 2.3.4 | Which stop is the operator stop | High | no (wording to confirm) | applied, Z33 |
| R4 | 5.1 | Pose from registering the scan to the map | High | yes | applied, Z34 |
| R5 | 2.3.3 | "The longest encounter assumed" is shorter than real ones | Medium | yes | applied, Z34 |
| R6 | 5.3, 1.3, 6.2 | Target hull drawn into the scan, not stated as a limitation | Medium | yes | not applied, by decision |
| R7 | 5.2-5.4, 6.1 | Which runs count, now that some have the layer in control | Medium | no | applied, Z33 |
| R8 | 2.2.4 | Crossing width holds for one crossing side only | Medium | yes | applied, Z34 |
| R9 | 2.3.2 | Eq. (23): one 16 m left beside R_max | Low | no | applied, Z33 |
| R10 | 2.1.1 | δ_max used in Eq. (2) without a definition | Low | no | applied, Z33 |
| R11 | 5 | Wrong section reference for the independent evaluation | Low | no | applied, Z33 |
| R12 | 5.1 | "Such decisions" has no clear antecedent | Low | no | applied, Z33 |
| R13 | 5.1 | Two bench figures attributed to the wrong set of logs | Low | no | applied, Z33 |
| R14 | 5.1 | Implementation detail the reader does not need | Low | yes | applied, Z34 |
| R15 | 3.2, 5, 6.1, 6.2 | "Independent evaluation" stated four times | Low | no | applied, Z33 |
| R16 | 2.2.4 | Crossing sentence hard to read | Low | with R8 | applied, Z34 |
| R17 | front and end matter | Status line, marker labels, abstract, conclusion | Low | no | applied, Z33 |

## High

### R1. Section 2.3.4 still says that the layer runs in shadow mode only (applied, Z33)

- **Current text:** "In the field trials it runs in shadow mode, deciding and logging at every decision step without commanding the vessel, and an operator stop is the physical safety (Section 5.1)."
- **Problem:** Z32 changed Section 5.1 to a choice per run; this sentence was not changed and contradicts it.
- **Evidence:** log, Z32; `planning/FIELD_TRIALS_PLAN.md`, decision D-4 (revised 2026-12-27); thesis Section 5.9.1, which already has the per-run text.
- **Proposed text:** "In the field runs that evaluate the policy, it runs in shadow mode, deciding and logging at every decision step without commanding the vessel; it is in control only in further runs, which are reported apart (Section 5.1)."
- The clause on the operator stop is left out here, because Section 5.1 gives it (see R3).

### R2. Definitions: committed before the first trial (5.1), pending (5.2) (on hold)

- **Current text, 5.1:** "the scenario list, metric definitions, analysis scripts, and empty result tables are committed before the first trial, and invalid runs are reported as invalid."
- **Current text, 5.2:** "[PENDING — analysis definitions, confirmed at pre-registration]"
- **Problem:** 5.1 promises definitions fixed in advance, while the decision of 2026-12-27 holds the definitions back until the trials are over. The marker's own label ("confirmed at pre-registration") also contradicts that decision. The thesis (Section 6.3) says "the definitions used in the analysis, written after the field trials", which a reader can take as definitions chosen after the results.
- **Evidence:** the definitions exist and are in the scripts: `field_deployment/DYNAMIC/trial_analysis/README_TRIAL_ANALYSIS.md`, "Definitions fixed here". Its status of 2026-12-27 reads "adopted as written for the trials ... to be reviewed after all field trials", and a definition changed after results are seen "is dated here with its reason, and the texts then call it revised, not pre-registered". The pass criteria of the field claims are also written down (`planning/PAPER3_CLAIMS_AND_TABLES.md`, C-15 to C-20). Pre-registration itself is still open (`FIELD_TRIALS_SESSIONS.md`, G-10).
- **Judgment:** the 5.1 sentence can stay true, because what is held back is the text of the definitions, not the definitions. It has to say what happens if one is changed.
- **Proposed text, 5.1:** "the scenario list, the analysis scripts with the definitions they apply, and the empty result tables are committed before the first trial; a definition changed afterwards is reported as revised, and invalid runs are reported as invalid."
- **Proposed marker, 5.2:** "[PENDING — analysis definitions, as applied, stated after the field trials]", also in the list of open items.
- **Decision needed:** whether the paper makes this commitment. If it does, the scripts and definitions have to be committed in the state used before T1 starts. If it does not, "metric definitions" has to leave 5.1, and the paper cannot call the analysis fixed in advance. The first option is the stronger one and costs nothing now.
- **Thesis:** the same wording would settle its marker in Section 6.3.

### R3. The operator stop is not the one that Section 5.1 describes (applied, Z33)

- **Current text:** "The operator stop is always armed, and a second stop does not depend on the shore laptop [PENDING — independent stop, tested on the bench]."
- **Problem:** the text presents the bridge's stop as the main one and the independent stop as the second. The plan is the reverse. The radio-control override is the operator stop in every session. The bridge's stop key commands full astern and is not used until a stop by reversal has worked on the water, so it is not "always armed" as a stop that can be relied on.
- **Evidence:** `FIELD_TRIALS_SESSIONS.md`, section 3 ("The radio-control override is the main stop for all sessions") and G-5 ("until a crash stop has worked, no E key"); thesis Sections 6.1.4, 6.3.2 and 6.3.6. "Always armed" comes from the older `README_P3_BRIDGE.md:34` and `FIELD_TRIALS_PLAN.md`, section 2.
- **Proposed text:** "The operator can take over by radio control at any moment, independently of the shore laptop [PENDING — override confirmed on the vessel]."
- That the override wins over the command line is itself unconfirmed (G-4), so the marker has to stay until it is.

### R4. The source of the pose (applied, Z34)

- **Current text:** "The pose comes from registering the scan to the map on surveyed fixed features, so that the navigable polygon is the map's"
- **Problem:** this is one of the options still open, stated as fact. Two things are undecided. The first is the pose source: SLAM pose or filtered odometry. The second is the frame: registered on a survey, or anchored at the start mark of each run. With the odometry pose or the start anchor, the sentence is false.
- **Evidence:** `FIELD_TRIALS_SESSIONS.md`, G-3 (both sources kept, one chosen before T1) and section 2.3 (the default is the start anchor; the survey is the alternative); thesis Section 6.1.3, "Pose source" and "Frame and start".
- **Proposed text:** "The pose comes from the vessel's onboard localization and is expressed in the frame of the map that holds the reference path and the navigable polygon [PENDING — pose source and frame]"
- This is true for every option and does not mention a switch. The marker "[PENDING — telemetry rate and pose resolution]" could be merged into it.
- **Decision needed:** the wording now; the choice before T1. If the start anchor is used, the final text has to say that the virtual path and boundary are only as accurate as the placement on the mark (limits 0.2 m and 5°, Section 5.3). If the odometry pose is used, it has to give its drift: the thesis reports a median of 0.9 m and 3° after 60 s, which is large beside the wall clearance of 0.65 m.

## Medium

### R5. "The longest encounter assumed in the design" is not the longest encounter (applied, Z34)

- **Current text, 2.3.3:** "A collision costs more than the largest COLREGs penalty over an encounter: 300 > 9 × 20 = 180, the group bound over 20 decision steps, the longest encounter assumed in the design."
- **Problem:** 20 steps are 10 s, but the engagement horizon is 25 s (Table 6), or 50 steps, and 9 × 50 = 450 > 300. The first clause is therefore not shown by the inequality.
- **Evidence:** `src/constants.py`, `MAX_ENCOUNTER_STEPS = steps_for(10.0)` and `T_ENGAGE = 25.0`. In `results/test_set/v4/sacs0_bl3_metrics/episodes.csv` (deployed policy, layer off), `engaged_frames` exceeds 20 in 290 of the 1,000 episodes and reaches 51. The conclusion still holds in practice: the largest COLREGs total of any episode is 135 (column `colregs_integral`), below 300.
- **Origin:** the words "the longest encounter assumed in the design" were added in Z23.
- **Applied text (Z34):** "A collision costs 300, more than twice the largest COLREGs total in any test episode of the deployed policy, 135."
- **Related, corrected in Z35:** the sentence after Eq. (25) in Section 2.3.3 said that the hierarchy "holds by construction: a rule-consistent collision always scores worse than a near miss that departs from the rules". Over a whole encounter the weights do not guarantee this (34 steps at the bound of −9 exceed 300). It now says that the order holds by construction at each step, and that the collision penalty exceeds the COLREGs total of every test episode of the deployed policy.
- **First proposal:** "A collision costs more than the COLREGs group at its bound over 20 decision steps, 300 > 9 × 20 = 180, and more than the group's largest total in any test episode of the deployed policy, 135."
- **Decision needed:** a new result enters the text. Without it, end the sentence at "180".
- **Thesis:** the same argument is in Sections 4.5 and 5.6 and in Appendix B.3, where "the longest encounter considered" has the same problem.

### R6. The target's hull is drawn into the scan (not applied, by decision)

- **Current text, 5.3:** "because the scan then holds only the pipe, the bridge draws the target's measured outline at the tracked pipe before perception, so that the scan the policy receives holds a hull as in simulation". Section 1.3: "Target information comes only from onboard perception"; contribution: "with its observation built from the real LiDAR scan and pose by the same perception modules". Section 5.1: "with only the sensor models replaced by the measured scan, pose, and own-ship motion".
- **Problem:** 5.3 is open about the drawn hull, but the other three statements read as if the scan were only measured, and Section 6.2 does not list the consequence: the trials do not test the detection of a real hull. One option for the drawn heading is the run sheet's heading when the target is slow, which would not be onboard perception.
- **Evidence:** `FIELD_TRIALS_PLAN.md`, D-1; `FIELD_SESSIONS_PLAN.md`, B-4 (not built yet); thesis Section 6.3.6, "The target platform".
- **Proposed text, 5.1:** after "own-ship motion", add "(and the target's outline drawn at its tracked position, Section 5.3)".
- **Proposed text, 6.2**, after the sentence on constant-velocity targets: "The LiDAR sees only the target's pipe, and its hull is drawn into the scan, so the trials test the tracking of a target but not the detection of a hull."
- **Decision needed:** the limitation, and that the drawn heading comes from the track only. The thesis needs the same limitation; none was found in it.

### R7. Sections 5.2-5.4 and 6.1 do not say which runs count (applied, Z33)

- **Current text:** 5.2 "each field run is set beside its simulated twin"; 5.3 "Each scenario is run three times"; 5.4 "for every run, with every operator stop counted apart from the policy's behavior"; 6.1 "reported per scenario as counts of successes over valid runs".
- **Problem:** since Z32 some runs have the safety layer in control. Read literally, these runs enter the twins, the metrics and the success counts of the policy.
- **Evidence:** `README_TRIAL_ANALYSIS.md`, row "Runs with the safety layer in control": left out of F1-F3 and of every claim; `FIELD_TRIALS_SESSIONS.md`, section 5.4; thesis Section 6.3.1.
- **Proposed text:**
  - 5.2: "each valid run that evaluates the policy is set beside its simulated twin".
  - 5.3: "Each scenario is run three times with the runtime safety layer in shadow mode, from the same marks".
  - 5.4 placeholder: add "; the runs with the runtime safety layer in control are reported in a table of their own; stops by the bridge are counted apart as well".
  - 6.1: "counts of successes over the valid runs that evaluate the policy".

### R8. The crossing width holds for a crossing from starboard only (applied, Z34)

- **Current text, 2.2.4:** "A give-way alteration in a crossing, from the own ship's starboard station a quarter of the width from the wall and with half the required distance already given by the projected pass, needs W ≥ 4(b + dwall) = 8.60 m (17.2 breadths)."
- **Problem:** the formula takes the room on the starboard side, W/4. The turn is to starboard only when the target crosses from starboard. For a target from port, Table 2 requires a turn to port (σ = −1), where the room is 3W/4, so the same condition gives 4(b + dwall)/3 = 2.87 m. The quarter-width station is also an assumption of the calculation: the generator places the path at +0.12 of the half-width on average, about 0.44 W from the starboard wall.
- **Evidence:** Table 2 and Eqs. (16)-(17) of the draft; `planning/MASTER_ARTIFACT_FACTS.md:541-545` (path offset) and `:646-657` (derivation, "starboard room").
- **Proposed text:** "For a target crossing from starboard, a give-way alteration by an own ship a quarter of the width from the starboard wall needs W ≥ 4(b + dwall) = 8.60 m (17.2 breadths) if the projected pass already gives half the required distance, and more on a collision course."
- **Decision needed:** the narrower claim. The value 8.60 m does not change. Thesis Section 5.4 and its table of reference widths (row "Crossing") need the same restriction.

## Low

### R9. Eq. (23) keeps one 16 m (applied, Z33)

- **Current text:** first entry of x_TS: clip(d_dom / 16 m, 0, 1); the DCPA_dom entry of the same equation has R_max.
- **Problem:** the log (Z29) says that 16 m is R_max in Eqs. (20) and (23); one of the two places in Eq. (23) was missed.
- **Evidence:** `word/document.xml`, no tracked change on this term; `src/constants.py`, `D_SCALE = LIDAR_RANGE`.
- **Proposed text:** clip(d_dom / R_max, 0, 1).

### R10. δ_max in Eq. (2) is not defined in the text (applied, Z33)

- **Current text:** "where δc is the commanded rudder angle, positive to port in the identified vessel model, ..."
- **Problem:** since Z29, Eq. (2) uses δ_max, which first appears with a meaning in Table 1 and is not in the paper's Nomenclature. It is in the long list of `PAPER3_NOMENCLATURE.md:170`.
- **Proposed text:** "where δmax is the rudder angle limit (Table 1), δc is the commanded rudder angle, ..."

### R11. Section 5, reference for the independent evaluation (applied, Z33)

- **Current text:** "The basin trials are its independent evaluation (Section 1.2.3)"
- **Problem:** Section 1.2.3 says only that the trials are reported separately. The independence follows from the choice of the learner on the test set, in Section 3.2.
- **Proposed text:** "(Section 3.2)".

### R12. The limit on phantom tracks (applied, Z33)

- **Current text, 5.1:** "... and the shadow layer would stop in 15 of the 19 replays, so the deployed policy first runs through the bridge without a target, and the trials start only if the share of such decisions stays below a limit set after these runs and before the first trial; the share is reported."
- **Problem:** "such decisions" follows a clause on stops, two clauses after the decisions with a phantom track.
- **Proposed text:** "... The deployed policy therefore first runs through the bridge without a target. The trials start only if the share of decisions with a phantom track is below a limit set after these runs and before the first trial, and the share is reported."
- The rule itself agrees with the thesis (6.3.6) and with `FIELD_TRIALS_PLAN.md`, section 3.

### R13. Bench figures and the logs they come from (applied, Z33)

- **Current text, 5.1:** "0.05 s from LiDAR frame to command on those logs"; "On the shore laptop, 4 % of the layer's decisions take longer than the interval, with a 99th percentile of 0.70 s".
- **Problem:** the first figure was measured on three of the 19 logs (133 decisions). The second was measured on test-set streams on the bench, which the text does not say.
- **Evidence:** `README_P3_BRIDGE.md`, part B of the replays and the timing section (51 ms; 0.70 s, 3.9 %); thesis Table 6.3.
- **Proposed text:** "on three of those logs"; "On test-set streams on the shore laptop, 4 % ...".

### R14. Detail in Section 5.1 beyond Paper 2's level (applied, Z34)

- **Candidates to cut:**
  - "that checks the checkpoint's hash and configuration";
  - "its brake request is cleared, its rudder model follows the command actually issued, and its first would-be stop is permanent, as an active stop would be";
  - "(32 runs, 1,497 decisions) on two computers" and "(1,085 decisions)";
  - "61 % of these within 1 m of the map boundary or beyond it".
- **To keep:** exact agreement with the simulator, the phantom-track share of 42 %, the 15 of 19 replays, and the late decisions, because they are limitations or carry the claim that the policy runs unchanged.
- **Proposed text for the bench sentence:** "Replaying 16 test-set episodes with the layer in shadow mode and in control reproduces the simulator's observation, action, command, and every safety-layer decision exactly, and all 19 field logs of the previous study's policy [13] replay without error."

### R15. Repetition of "independent evaluation" (applied, Z33)

- **Where:** Sections 3.2, 5 (opening), 6.1 and 6.2, each time with the reason.
- **Proposed:** keep it in 3.2 (the rule) and 6.2 (the limitation). In Section 5, keep the clause and drop the reason. In 6.1, delete the last sentence of the second answer ("The deployed learner was chosen on the test set (Section 6.2), which is why the field trials are its independent evaluation.").

### R16. The crossing sentence (applied, Z34)

- One sentence carries the station, the condition and the formula, and "already given by the projected pass" is not explained. The text proposed in R8 settles it.

### R17. Front and end matter (applied, Z33)

- **Status line:** dated 11 December 2026.
- **Markers to check:** "[PENDING — telemetry rate and pose resolution]" and "[PENDING — latency of the link to the vessel]" have bench and lab data now (`FIELD_SCRIPTS_GUIDE.md`, pose lines at 50-86 per second through the relay; thesis Table 6.2, LiDAR line to command sent, 95th percentile 159 ms with the vessel on its stand). These are lab figures and do not close the markers by themselves.
- **Abstract and conclusion:** the draft has no abstract, and Section 7 is a placeholder. When they are written, they should follow Sections 5 and 6.2: counts per scenario and no success rate, one basin, calm water, constant-velocity targets, no channels, the policy's own behavior only from the runs in shadow mode.

## Do Sections 1, 5 and 6 agree on what the trials show?

| Point | 1.2.3, 1.3 | 5 | 6 | Agreement |
|---|---|---|---|---|---|
| Reported apart from the simulation | yes | yes | yes | yes |
| Constant-velocity targets only | not stated | 5.3 | 6.1, 6.2 | yes |
| No channels | not stated | 5.1, 5.3 (basin only) | 6.2; also 2.1.3 | yes |
| Counts per scenario, no rate | not stated | 5.2 | 6.1 | yes |
| Safety layer per run | - | 5.1 | not stated; 2.3.4 contradicts | **no: R1, R7** |
| Scan and perception | real scan | hull drawn in (5.3) | not stated | **no: R6** |

## Comparison with the thesis

| Passage | Paper | Thesis | Result |
|---|---|---|---|
| Safety layer per run | 5.1 yes, 2.3.4 no | 5.9.1, 6.1.5, 6.3.1 | R1 |
| Main stop | bridge stop, "always armed" | radio-control override | R3 |
| Pose and frame | registered scan | open, two sources, two frames | R4 |
| Definitions | committed before | "written after the field trials" | R2 |
| Phantom tracks, 42 %, 15 of 19, limit after the rehearsal | same | same | agree |
| Late decisions, 4 %, 0.70 s | same | 3.9 %, 0.697 s | agree |
| Replayed logs | 19 | 23 (19 at 2 Hz, 4 at 10 Hz) | agree |
| 15 scenarios, three runs each, rounds, L1, then L2 and L3 | same | same (L3 before L2) | agree |
| Reference widths 4.30, 6.80, 8.60 m | same | same | agree; R8 applies to both |

## Checked and found correct

- **Z25:** the statement that [2,34] set the distance to the target by the room available, against both full texts ([2], Eqs. (7)-(8); [34], Eq. (11) and the text before it). Reference 14 is cited as Edition 6.2.0 (2024) in the list.
- **Z26:** ground truth "enters only the training reward" agrees with Section 2.3.3.
- **Z27, Z29:** no old symbol (c for the angle, ρ_pk, v_r8) is left in the text, equations, Algorithm 1 or Nomenclature. Plain C appears only as C_T. T_eng in Eq. (24) and R_max in Eq. (20) match `src/observation.py:155` and `src/constants.py`. d_req and d_clr have their values in Table 6. The one exception is R9.
- **Z30:** no trace of the replaced episodes is left.
- **Z32:** the decision on the layer, the reversal condition and the late commands agree with D-4, G-5 and `README_P3_BRIDGE.md`.
- **Arithmetic of Section 2.2.4:** d_wall = 0.25 + 0.65 = 0.90 m; 4.30, 6.80 and 8.60 m; the breadths.
- **Section 4:** the deployed policy's outcomes (865 goals; 70, 12 and 53 collisions; 618 and 247 goals in the two parts), the channel widths 6.9-10.6 m, and Table 10 with its paired counts, against `episodes.csv` and `planning/master_artifact_results.json`. The McNemar pairs agree with the success rates.
- **References:** 82 entries, all cited, in order of first citation. All section, equation, table and figure references point to existing items.
- **House terms:** no "compliant" for the policy, no "development set", no replaced-episode count, no session dates, no risk assessment, no mention of the pose switch.
- **Reject view:** rejecting all changes still gives the accepted block Y text, equations included.

**Correction (2026-12-27):** this review missed an error in Section 4. The sentence on "the 29
successful being-overtaken episodes with a CPA of 1.2-4.5 m" was wrong: there are 124, and 29 counts only
those in which the target has also passed by the end of the episode. Corrected in Z33.

## Speed when being overtaken: proposed text, on hold

Of the 132 successful being-overtaken episodes, the deployed policy holds its course in 89 and both course
and speed in 14 (limits of Section 3.4.3). Section 4 now says so; Sections 6.1 and 6.2 do not. Both should:
Section 6.1 names being overtaken as the most successful type, which can be read as holding course and
speed, and Section 6.2 names the competition of the terms without its result.

- **Section 6.1**, after "to 0.943 for being overtaken (Figure 5)": ", where the own ship reaches the goal but mostly does not hold its speed (Section 4.2)".
- **Section 6.2**, after "whose weight (12.5) exceeds the cap of the COLREGs group (9.0)": "; in most successful being-overtaken episodes, the deployed policy speeds up instead of holding its speed (Section 4.2)".
- **Consistency:** Section 3.4.3 says that COLREGs-aware behavior is not shown "by per-rule compliance rates", as decided on 2026-10-08, and the new sentence in Section 4 is a count for one rule. It replaces an earlier count and reports a shortfall, so it can stay, but the author should know of the exception.

## Not checked

- The text of S-44 Edition 6.2.0 (only Edition 6.0.0 is in the reference folder) and the COLREGs text of Rule 9(b), which has its own marker.
- The p-values, the per-learner rows of Tables 8 and 9 and the values of Figure 6, which were not recomputed.
- The Section 1.2 statements on cited works, apart from [2] and [34].
- The tracker, reward and safety-layer descriptions in Section 2.3 against `src/`, beyond the constants named above.
- The page layout in Word.

One standing decision was respected and is not listed as a finding: the text does not say how the 15 field scenarios were selected.
