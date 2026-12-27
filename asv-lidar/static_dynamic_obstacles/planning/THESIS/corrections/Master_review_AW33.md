# Review of the sections inserted in AW33 (master at AW34), 2026-12-27

**Scope.** `PhD/0 Thesis/Thesis_master.docx` at AW34, all tracked changes accepted: Sections 1.4-1.6, the Chapter 6 introduction, 6.3-6.4, Chapter 7 and Appendices A-I, read against Chapters 3-6. The review was read-only, on a temporary copy. Nothing in the master, the logs or any other file was changed.

**Sources.** `src/`, the results files, the field plans and scripts, and the published text of Paper 2. Paths are relative to `static_dynamic_obstacles/` unless they start with `field_deployment/`.

**Division of work (27 Dec, after this review was written).** Appendix A and Sections 3.2-3.4 belong to `Ship_model_review_AW33.md`, and the citations and sources to `Reference_pass_AW33.md`. Where a finding here touches those parts, the other review decides (L6). The checks of Appendix A listed at the end were made before the split and stand as an extra check only.

**Conventions.** "Current text" is quoted from the accepted text; mathematics is written in plain characters. Printed page = PDF page of the accepted copy minus 24.

**Severity.** High: a wrong fact or number that an examiner would act on. Medium: a contradiction, an unclear method, or a claim that does not match its source. Low: wording, repetition, missing entries, layout.

## Summary

| Severity | Count | Findings |
|---|---|---|
| High | 0 | - |
| Medium | 9 | M1-M9 |
| Low | 19 | L1-L19 |

**Decisions of the user, 27 December:** M4, the target is described only as a dynamic obstacle, remotely controlled to match the scenario as closely as possible (on hold, see below; not applied; the wording of AW39 stays). M5, the number of runs stays pending. L9 needs a decision only if the added clause is wanted.

No wrong result value was found in the inserted sections.

## Medium

### M1. Section 1.2: leg spacing is said to be derived in 3.4
- **Current text:** "Third, the vessel's turning circle sets the minimum spacing of adjacent legs that a single turn can join; Section 3.4 derives it for the vessel used here."
- **Problem:** Section 3.4 says the opposite: "No leg spacing is derived here, because the radius that would set it is the quantity the calibration sessions measure." Section 7.4 also says that the spacing waits for the measured circles.
- **Evidence:** master, Sections 3.4 and 7.4.
- **Proposed text:** "Third, the vessel's turning circle sets the minimum spacing of adjacent legs that a single turn can join; Section 3.4 explains how, and the calibration sessions measure the circle."
- **Decision:** no.

### M2. Section 7.1.3: the stated purpose of the safety layer
- **Current text:** "The layer therefore removed about half of the own-vessel collisions and left success unchanged, which was its stated purpose (Section 5.9.1)."
- **Problem:** the sentence can be read as making unchanged success the purpose. Section 5.9.1 gives one purpose, fewer own-vessel collisions, and says the layer "is not required to raise the success rate". Goals also moved from 865 to 868.
- **Evidence:** master, Section 5.9.1, first paragraph, and Table 5.5.
- **Proposed text:** "The layer therefore removed about half of the own-vessel collisions, which was its stated purpose, and left success almost unchanged, which it was not required to raise (Section 5.9.1)."
- **Decision:** no.

### M3. Section 6.3.2: who stops a run by radio control
- **Current text:** "The operator stops a run, by the radio-control override, when the telemetry stops for longer than three decision intervals"
- **Problem:** two paragraphs earlier, the safety person holds the radio-control transmitter "and is never the same person as the operator during an autonomous run". The operator cannot use the override.
- **Evidence:** `field_deployment/DYNAMIC/FIELD_TRIALS_SESSIONS.md:122` (safety person: the transmitter, on the abort call or at their own judgement), `:126` (always two people), `:145-147` (abort conditions).
- **Proposed text:** "The safety person stops a run with the radio-control override, on a call from the operator or the target driver or at their own judgement: when the telemetry stops for longer than the limit of Table H.3, when the vessel is about to strike a wall, a panel or the target and no avoiding action has begun, or when it leaves the navigable area by more than the limit of that table."
- **Also:** in Section 6.1.4, "the radio-control override is the operator stop" becomes "the radio-control override, held by the safety person, is the main stop". The outcome name "operator stop" can stay, because Table H.2 defines it as a stop by the operator or the safety person.
- **Decision:** no.

### M4. Section 6.3.4: the source of the target's true track
- **On hold (decision of 2026-12-27, later the same day):** the description of the target may still change. Nothing is applied to the thesis, Paper 3 or the field plans until it is settled; the wording below is a draft only.
- **Current text:** "The ground truth of both vessels and of the panels is therefore estimated by the operators during the set-up of each trial."
- **Problem:** the sentence before it says that the range, the DCPA and the passing side "need the target's true track". An estimate made during the set-up gives start positions and panel positions, not a track during the run. Three other places rely on a track: the twin in 6.3.5 has "the target scripted along its measured track"; the perception metrics in 6.3.5 use errors "against the ground truth"; and H.4 stores the estimates "as tracks". The validity limits on the target's speed and line (6.3.3) need one too.
- **Evidence:** decision D-2, `planning/FIELD_TRIALS_PLAN.md:225` and `:144-147`. The plan has the same gap and leaves the details until after the calibration sessions.
- **Decided by the user, 2026-12-27 (earlier the same day; now on hold, see above):** the target's track does not need to be specified in detail. The target is treated as a dynamic obstacle, remotely controlled by its operator to match the scenario as closely as possible.
- **Proposed text (section numbers since AW35):**
  - 6.2.4: replace the sentences from "The target metrics, the range, the DCPA" to "it is kept outside the bridge." with "The panels and both vessels are set at their marks before each trial. The target is a dynamic obstacle, steered by radio control to match its scenario as closely as possible. Its path is not measured independently, so the range, the DCPA and the passing side are estimates." The heading becomes "6.2.4 Measurement".
  - 6.3, families: "driven on its line at a set throttle" becomes "steered by radio control to match the scenario as closely as possible", and "Every target holds a constant velocity" becomes "Every scenario gives the target a constant velocity".
  - 6.2.5, twin: "with the target scripted along its estimated track" becomes "with the target moving as its scenario prescribes".
  - 6.2.5, perception metrics: delete "the track's position and heading errors against the ground truth", which has no reference to be measured against.
  - 6.2.3 and Table H.3: replace the limits on the target's speed and line with "when the target keeps close to its scenario until the closest approach, as judged by the operators"; delete the two rows and the [CHECK: target tolerances] marker.
  - 6.1.6: delete "; target ground truth is kept outside the bridge". H.3, "Ground truth": delete "and the estimated track of the target".
- **Decision:** on hold; the wording up to AW42 stays. The last four edits follow from it but were not named by the user.

### M5. Sections 6.3.3, 6.3.5 and 6.4.3: run counting is stated although it is pending
- **Current text:** (6.3.3) "Each case is run three times and needs at least two valid runs."; (6.3.5) "With three runs per case they do not form a success rate comparable with the test set's, and none is claimed."; (6.4.3) "At three runs per case, the 15 cases make 45 runs."
- **Problem:** the decision of 27 December keeps "how runs are counted" [PENDING] until the trials are over, and 6.3.5 carries that marker. The number of runs, the minimum of valid runs and the n of N form are nevertheless stated as fixed.
- **Evidence:** `corrections/WORD_MASTER_LOG.md`, rows AW28-AW34; master, the [PENDING] marker in 6.3.5.
- **Decided by the user, 2026-12-27:** the number of runs is decided later. It depends on how the supervisor can set up the environment; for now all scenarios are being proposed to the supervisor.
- **Proposed text:**
  - Section numbers below are those of AW34; since AW35 they are 6.2.3, 6.2.5 and 6.3.3.
  - 6.3.3: replace "Each case is run three times and needs at least two valid runs." with "[PENDING: the number of runs per case and the minimum of valid runs, fixed once the set-up of the basin is agreed.]" In the last sentences of the paragraph, "a case left with fewer than two valid runs" becomes "a case left with too few valid runs".
  - 6.3.5: "With three runs per case they do not form ..." becomes "With few runs per case they do not form ...".
  - 6.4.3: delete "At three runs per case, the 15 cases make 45 runs."; "any case with fewer than two valid runs" becomes "any case with too few valid runs".
- **Decision:** made; applied as AW41 (2026-12-27).

### M6. Section 6.3.5: four of the six registered claims are not stated as claims
- **Current text:** "The trials address six claims, registered before the first calibration session:" followed by, among others, "the coupled encounters, against their simulated twins;" and "the shadow safety layer on the water."
- **Problem:** the first two bullets state a claim. The other four name topics, so a reader cannot tell what was registered or what result would refute it.
- **Evidence:** claims C-15 to C-20, `planning/PAPER3_CLAIMS_AND_TABLES.md:240-245`; `planning/THESIS/THESIS_FACTS.md:311-317` (registered 2026-11-07).
- **Proposed text for the last four bullets:**
  - "that the coupled encounters succeed on the water about as often as their simulated twins;"
  - "that the simulation-to-field gap can be measured at the three levels and attributed to the dynamics or to perception, localisation and disturbance;"
  - "that the vessel's identified dynamics lie inside the randomisation on which the policy was trained;"
  - "that the safety layer's would-be interventions can be measured on the water in shadow mode, with no prediction of their number."
- **Note:** C-17 also has a registered criterion (line 242: the pooled count is not below the 95 % binomial lower bound of the simulated rate). It depends on the number of runs, so it waits with M5.
- **Decision:** no for the wording.

### M7. Table 6.4: rule labels
- **Current text:** "crossing from port (17)" (easy_3, medium_3, hard_3); "being overtaken, stand on (13)" (easy_5) against "being overtaken (13)" (medium_5, hard_5).
- **Problem:** (a) the text of 6.4.1 and Section 5.1 say that the formulation gives way to a crossing from port and that Rule 17 applies only in open water, so the label (17) names the rule that is not applied. (b) Three cases of the same encounter carry two labels. (c) The duty to stand on is Rule 17(a)(i) in Section 5.1, while 6.4.1 writes "in which the own vessel stands on (Rule 13)".
- **Evidence:** master, Section 5.1 (list of rules and the narrow-channel convention) and Section 6.4.1, first paragraph.
- **Proposed text:** "crossing from port (give way, Section 5.1)" for the three crossings; "being overtaken (13, 17)" for the three being-overtaken cases; in 6.4.1, "and 5 is being overtaken, in which the own vessel stands on (Rules 13 and 17)".
- **Decision:** no.

### M8. Appendix F: symbols that already have another meaning
The Nomenclature says that where a symbol is reused each meaning is listed, and duplicated symbols are to be avoided. These reuses are neither listed nor avoided:

| Symbol in Appendix F | Meaning there | Meaning elsewhere | Proposed symbol |
|---|---|---|---|
| d_bnd (F.6, Algorithm F.2, Table F.4) | engagement distance to the boundary, 1.0 m | hull-to-boundary distance, Eq. (4.11) | R_eng,bnd |
| k_e (Algorithm F.2, Table F.4) | heading PID scale, 35° per unit rudder | sharpness of the cross-track part, Eq. (4.8b) | k_P |
| k_r, k_i (same places) | PID scales | none; renamed with k_e | k_D, k_I |
| w_χ (Algorithm F.1, Table F.3) | course weight of the VO cost | course weight of the path quality, Eq. (4.8b) | w_crs |
| w_s (Algorithm F.2) | smoothness weight of LOS-DWA | safe width, Eq. (4.2) | w_sm |
| 𝒮 (Algorithms F.1, F.2) | the comparators' snapshot, Table F.2 | the safety layer's snapshot, Algorithm 5.2 | 𝒮_c |
| H (Algorithm F.2) | the controller's copy of the rudder delay line | held encounter state (Algorithm 5.1); actuator history (Algorithm 5.2) | H_c |

- **Evidence:** master, Tables F.3 and F.4, Algorithms F.1 and F.2, and the Nomenclature rows for d_bnd, w_χ, k_e, w_s, H and 𝒮. The values themselves are correct (`src/constant_temp.py:17-89`).
- **Note:** the proposed symbols should be checked against the Nomenclature when they are applied.
- **Decision:** no.

### M9. Table C.1: two tracker entries differ from the code
- **Current text:** "neighbour distance 0.35 m; at least 4 returns" and "2 associated updates; 3 missed updates (1.5 s)".
- **Problem:** (a) the break threshold is 0.35 m **plus the arc between neighbouring beams**, so it grows with the range, as Section 5.5 says. (b) A track is kept while its misses are 3 or fewer, so it is dropped at the fourth consecutive miss (2 s). Table 5.1 is correct on this point, so the two tables disagree.
- **Evidence:** `src/tracking.py:108` and `:116` (beam arc added to the threshold); `:564` (`t.misses <= self.max_misses`).
- **Proposed text:** "neighbour distance 0.35 m plus the arc between neighbouring beams at that range; at least 4 returns" and "2 associated updates; more than 3 consecutive missed updates".
- **Decision:** no.

## Low

### L1. Sections 6.3, 6.3.3 and 6.3.6: order of the runs
- **Current text:** (6.3) "The case list and its order are fixed before the first trial session" and (6.3.3) "with the order changed from round to round".
- **Problem:** the two read as a contradiction.
- **Evidence:** `planning/FIELD_TRIALS_PLAN.md:191` (the list and order are registered before the first session).
- **Proposed text:** (6.3) "The case list and the order of the cases in every round are fixed before the first trial session". The same words in the last gate condition of 6.3.6.
- **Decision:** no.

### L2. Section 6.3.2: limits given as numbers in the text
- **Current text:** "when no decision has been made for three decision intervals, when three decisions in a row have no fresh pose"
- **Problem:** AW28 took these limits out of the text (6.1.4 says "a set time" and "several decisions in a row"). They have no recorded reason in the thesis, so by the values rule they belong in a table.
- **Evidence:** `field_deployment/DYNAMIC/udp_live_p3.py:36-60`; `corrections/WORD_MASTER_LOG.md`, row AW28.
- **Proposed text:** "when no decision has been made for a set time, when several decisions in a row have no fresh pose (Table H.3)", with two rows added to Table H.3: "No decision made, for an automatic stop: 1.5 s" and "Decisions in a row without a fresh pose, for an automatic stop: 3". The telemetry limit of the manual stop (M3) is a third row, 1.5 s.
- **Decision:** no.

### L3. Eq. (4.3): missing overbar
- **Current text:** c_k = clip(1 − d_k/R_max, 0, 1)
- **Problem:** the pooled range is d̄_k in Eq. (4.2), the text and the Nomenclature; d_k without the bar is not defined.
- **Evidence:** PDF page 83 of the accepted copy, viewed enlarged.
- **Proposed text:** c_k = clip(1 − d̄_k/R_max, 0, 1).
- **Decision:** no.

### L4. Nomenclature and Abbreviations: missing entries
- **Problem:** not listed: τ_TS (6.4.2), T_w (Table C.1), the constant δ̄_c of A.1, and the comparator symbols of Algorithms F.1 and F.2 (among them Δ_LOS, χ_LOS, T_trk, T_st, T_rel, t_d, ω_max, w_U, w_dom, w_Δ, w_st, R_eng, T_p, T_win, d_win, g, e_I). GAE (Chapter 2 and Table D.1) is missing from the Abbreviations.
- **Proposed text:** add rows for τ_TS, T_w and δ̄_c. For the comparators, one sentence before the table is enough: "The symbols of Algorithms F.1 and F.2 that are used only there are defined in Tables F.2-F.4." Add "GAE: generalised advantage estimation". Note that w_dom is also one of the reward weights w_pf, ..., w_col, so it needs a new name together with M8.
- **Decision:** no.

### L5. Section C.1: the persistence of the moving label is not given
- **Problem:** Table C.1 lists the evidence that counts as motion but not how long it must last: 2 consecutive updates with evidence before a track becomes moving, 4 without before it becomes static again. Without it the tracker cannot be reproduced.
- **Evidence:** `src/constants.py:283-284`; `src/tracking.py:477-480`.
- **Proposed text:** a row in Table C.1: "Change of label | to moving after 2 consecutive updates with evidence; to static after 4 without".
- **Decision:** no.

### L6. Section A.7: a limit that Table A.7 does not show
- **Current text:** "Two limits of the fit follow from Table A.7." and "On the fitted runs, moreover, the position error at 5 s and 10 s is slightly larger than that of the earlier model"
- **Problem:** the table has no 5 s row for the fitted runs and no column for the earlier model, so the second limit does not follow from it. The thesis also describes only the current ship model.
- **Proposed text:** "One limit of the fit follows from Table A.7.", and delete the sentence that starts "On the fitted runs, moreover". To keep the limitation without the comparison: "The objective also traded some position accuracy over the window for the turn-rate and drift-angle terms."
- **Overlap:** `Ship_model_review_AW33.md`, S-13, adds to the first limit in the same paragraph. The two agree if the first limit is taken from S-13 and the second is deleted or reworded as here; the ship model review decides.
- **Decision:** no.

### L7. Section 7.1.1: where the differences arose
- **Current text:** "The differences arose with two and three panels, where the room between obstacles is smallest."
- **Problem:** with one panel the comparators already lose a few episodes: 199 and 198 of 200, against 200.
- **Evidence:** Table G.6; `results/static_eval/summary_table.csv`.
- **Proposed text:** "Nearly all of the differences arose with two and three panels, where the room between obstacles is smallest."
- **Decision:** no.

### L8. Section 6.4.1: "in these cells"
- **Current text:** "None of the library's manoeuvres therefore passes in accordance with the rules in these cells"
- **Problem:** the library was run on the two cases, not on every scenario of the two cells.
- **Evidence:** `results/field_suite/rule_feasibility.json`.
- **Proposed text:** "... in these two cases".
- **Decision:** no.

### L9. Sections 6.1.4 and 6.3.2: the stop at the goal
- **Current text:** (6.1.4) "No automatic stop commands astern: the vessel coasts, so the goal must leave room to the wall."
- **Problem:** the field notes record that the room left, about 4 m, is less than the expected coast from the cruise speed, and that the safety person therefore stops the vessel at the goal by radio, with reverse. The text gives the requirement but not that it is unmet, or how it is handled.
- **Evidence:** `field_deployment/DYNAMIC/FIELD_TRIALS_SESSIONS.md:139-143`.
- **Proposed text:** "No automatic stop commands astern, so the vessel coasts; where the room beyond the goal is short, the safety person stops it by radio control."
- **Decision:** only if the clause is wanted before the coast-down is measured.

### L10. Section 1.4, contribution C3
- **Current text:** "each claim is tied to the result that decides it, with the field claims registered before the first calibration session"
- **Problem:** AW25 took the pre-registered claims out of Chapter 5. Chapters 3 and 5 now show a registered deployment rule and one registered prediction, not a claim-by-claim scheme.
- **Evidence:** master, Sections 3.10, 5.7 and 5.9.4; `corrections/WORD_MASTER_LOG.md`, row AW25.
- **Proposed text:** "... on which checkpoints are selected, the deployed policy is chosen by a rule registered in advance, and the field claims were registered before the first calibration session."
- **Decision:** no.

### L11. Section 7.4 (and 3.2): "often the only feasible response"
- **Current text:** "Where room is limited, slackening speed is often the only feasible response that the rules allow, and the policy used it"
- **Problem:** no result counts how often this is so, and the evidence offered is one selected episode, which also turned to port.
- **Proposed text:** "Where the room does not allow a turn, slackening speed is the response that the rules leave, and the policy used it together with a turn". In 3.2, "often" becomes "sometimes".
- **Decision:** no.

### L12. Repetition
- **Shadow mode or in control:** stated in 5.9.1, 6.1.5, 6.3.1, 6.3.5 and 6.3.6. Keep 6.1.5 (how) and 6.3.1 (which runs). In 6.3.5, delete "The safety layer's would-be interventions are reported apart from the policy's behaviour, which they never alter in shadow mode."
- **Late commands of the layer:** in 6.1.5 and again after the list in 6.3.6 (and in 7.2.3, where it is a conclusion). Delete the paragraph in 6.3.6 that starts "On the bench, a small share of the safety layer's decisions".
- **The bridge's stops:** described in full in 6.1.4 and 6.3.2. Keep 6.1.4 and refer to it from 6.3.2.
- **Limits of the safety layer:** the argument about two situations with the same observations is in 5.9.5 and 7.2.3. In 7.2.3 the reference alone is enough.
- **Decision:** no.

### L13. Detail that a thesis reader does not need
- 6.3.6: "and the load on the vessel-control computer (Section 6.1.1) is raised with the vessel's operator" is a task, not a condition. Delete it.
- H.2 and Table H.4 (session record: people, water level, draughts, who copied the records) are a form. One sentence in H.1 is enough.
- **Decision:** no.

### L14. Figure 6.2 and Table C.2 are never cited in the text
- **Proposed text:** in 6.4.2, after "12 of the 15 cases reach the goal on every seed (Table 6.5)", add "Figure 6.2 shows one seed of each case". Open C.3 with "Table C.2 gives the constants that Table 5.1 does not."
- **Decision:** no.

### L15. Tables G.4 and G.6: second halves without a caption
- **Problem:** the RMS and clearance part of Table G.4 and the collision-type part of Table G.6 are separate Word tables with no caption (printed pages 174-177), so they read as unnamed tables.
- **Proposed text:** "Table G.4 (continued)." and "Table G.6 (continued)." above them, not numbered as new tables.
- **Decision:** no.

### L16. Layout (for the final pass, once the text is stable)
- The header row of Table A.1 stands alone at the foot of printed page 143. Set "keep with next" on its first rows.
- Table G.7 leaves one row on printed page 178, and Table B.5 splits after four rows (pages 153-154).
- Printed pages 142, 164 and 178 are nearly empty.
- **Decision:** no.

### L17. Chapter 6 introduction: tense
- **Current text:** "the conditions that had to hold before the first trial"
- **Problem:** Section 6.3.6 lists the conditions as open ("as they stand before the trials"), so the past tense claims that they were met.
- **Proposed text:** "the conditions that must hold before the first trial".
- **Decision:** no.

### L18. Table E.1: the seeds of the field test suite
- **Current text:** "from 650,000 and from 800,000 (generated motifs)", with 6.4.1: "from seeds that no other set uses".
- **Problem:** the table has no row for the field test suite, and "from 800,000" has no end, so the claim in 6.4.1 cannot be checked in the thesis.
- **Evidence:** `src/field_test_cases.py:120-121`; `results/field_suite/README.md:28-29` (generator seeds from 860,000 and episode seeds from 880,000, 1,000 per cell).
- **Proposed text:** a row "Field test suite" with its seed blocks, and an upper end for the test-set block.
- **Decision:** no.

### L19. Appendices A, B and C are never cited in Chapters 3-6
- **Problem:** the only references to Appendix A outside itself are the outline in 1.6 ("Appendices A to I") and Appendix I. Both are correct, but Chapter 3 never sends the reader to it. The same holds for Appendices B and C in Chapters 4 and 5. Appendices D-H are cited where they are needed.
- **Evidence:** search of the accepted text for "Appendix" and "Appendices", Chapters 1-7.
- **Proposed text:** one pointer each. End of the model description in 3.2: "Appendix A gives the equations as integrated and every parameter with its origin." In 4.5: "Appendix B collects the coefficients and the conditions they satisfy." In 5.2: "Appendix C gives the remaining thresholds of the tracker and the encounter assessment."
- **Note:** the pointer in 3.2 falls in the ship model review's part.
- **Decision:** no.

## Checked and found correct

- **6.4, Tables 6.4 and 6.5:** every value, against `results/field_suite/selection.csv`, its `README.md` and `both_from_rest/summary.csv`. The counts in the text (1,229 candidates; 337 and 81 manoeuvres; 194 of 224; nine that hold the route; 11 of 15; 12 of 15 from rest) agree too.
- **6.3 and 6.1.4:** the stop rules against `field_deployment/DYNAMIC/udp_live_p3.py`; 42 % and 15 of 19 against `planning/FIELD_CALIBRATION_PLAN.md:110`; the stop key's status against `FIELD_TRIALS_SESSIONS.md`.
- **Appendix A:** Table A.2 against `bluefin/params_final.json`; Table A.7 and the statistics after it against `bluefin/validation.json`; mass, added masses and rudder limit against the published Paper 2, Table A1.
- **Appendix B:** weights and constants against `src/constants.py`; Tables B.4 and B.5 against `results/baseline_v3/reward_scale_audit.md`, including −24.67.
- **Appendix C:** the collision-risk, motion-evidence and hull-fit constants, except M9 and L5.
- **Appendix D:** the discount, batch, rollout, buffer, warm-up, target smoothing, KL and LSTM settings against `configs/baseline_v3.json`; test-set success of the best and final models recomputed from `episodes.csv`.
- **Appendix E:** Table E.2 against `results/test_set/v4/definition.csv`; both digests; the manoeuvre library against `src/oracle_feasibility.py`; the channel rule and the 800 static episodes.
- **Appendix F:** Tables F.1-F.4 against `src/safety_v2.py`, `src/safety_trajectory_search.py`, `src/constant_temp.py`, `src/classical/common.py` and `src/classical/los_dwa.py`, except the items listed below.
- **Appendix G:** Tables G.1-G.4 against `results/baseline_v3/paper_table.md`; all 136 Wilson intervals recomputed; Table G.5 recomputed from the three runs; Table G.7 and the 39/36 split.
- **Chapter 7:** the numbers of 7.1.1-7.1.3 and 7.2.1-7.2.2 against Chapters 4 and 5 and Appendix G. Recomputed from the episode files: 19 of 51 and 0.490; 0.938 against 0.906; and the target- and obstacle-collision rates of the four learners. "Three places" in 7.3 agrees with the order in B.4.
- **Six registered claims:** they exist, dated 2026-11-07, before the first calibration session.
- **Text:** the inserted sections equal the checked drafts, except for the logged changes of AW33 and AW34 (Sections 1.4-1.6 were read, not compared by script). No reference points to a missing section, table, figure, algorithm or equation. None of the excluded subjects or words appears.
- **Rendering:** all 962 equations hold content, and on the rendered pages viewed (Chapter 6 and the appendices) the equations, algorithms, lists and tables are intact, apart from L15 and L16.

**Observation, no change needed.** The reference-width function in `src/constants.py:52-66` takes d_wall = c_wall and so returns 3.8, 6.3 and 6.8 m, where Table C.3 has 4.30, 6.80 and 8.60 m with d_wall = B/2 + c_wall. Table C.3 is consistent with its own definition and with Section 5.4, and the room test reads neither. It matters only if a figure or another text takes the widths from the code.

## Not checked

- Table A.4 and, in A.6, "12 of 12" and the other results that need the model to be run again.
- The training times and the generator settings of Tables D.2 and D.3 against the code in this pass (they equal the drafts audited earlier).
- The objective weights of LOS-DWA in Table F.4, and the tuning results of both comparators beyond the score recorded in `src/constant_temp.py:85-86`.
- Table H.5 against the logs themselves.
- Chapter 2, the reference list and the citations (a separate pass, `Reference_pass_AW33.md`), and the wording of the COLREGs against the rule text.
- Chapters 3-5 beyond the passages needed to test consistency.
- The two points already with the user: the stand-on limits, and the dates of the July logs and February turns.
