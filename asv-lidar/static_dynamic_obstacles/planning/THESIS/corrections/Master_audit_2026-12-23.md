# Thesis master audit, 2026-12-23

**Scope.** `PhD/0 Thesis/Thesis_master.docx` as at 15 Dec 2026 (after AW9), read with all tracked changes accepted: front matter lists, Chapters 1-6 (about 49,000 words). Chapter 7 and the appendices are placeholders, except Table F.1.

**Sources.** Every number, parameter, equation, symbol, algorithm step, table cell, cross-reference and claim was checked against these sources, not against earlier check reports:
- `src/` and `configs/`;
- the results files under `results/`;
- `planning/THESIS/THESIS_FACTS.md` and the chapter source records in `planning/THESIS/briefs/`;
- Paper 3 `Paper3_condensed_X_tracked.docx` (16 Dec 2026), with all changes accepted;
- Paper 2, published text only.

Line numbers like "m.399" refer to the accepted master converted to Markdown (`pandoc --track-changes=accept`). Each finding also names its chapter and section.

**Severity.**
- **High:** a wrong fact, number or claim that a reader or examiner would act on.
- **Medium:** a stale or broken reference, an inconsistency between chapters, or a claim stated more strongly than its source.
- **Low:** wording, typography or a wording-rule slip.

**Status.**
- **Fixed AWn:** applied in the master as a tracked change, logged in `WORD_MASTER_LOG.md`.
- **For the user:** changes a claim, an interpretation or the structure.
- **Referencing pass:** a [REF NEEDED]/[NEW REF] item, left to the referencing-manager session.

**Resume note.** Progress is recorded at the end of this file after each chapter.

## Summary

**Findings by severity.** 26 findings carry a severity (C5-1 among them, since withdrawn); C2-4 was checked and needs no change.

| Severity | Count | Findings | Fixed in AW10 | For the user |
|---|---|---|---|---|
| High | 4 (2 issues) | X2 (with C1-5 and C3-1, the same claim in Chapters 1 and 3), C4-1 | 0 | 4 |
| Medium | 5 | X1, C1-2, C3-4, C4-2, C4-3 | 3 (X1, C4-2, C4-3) | 2 |
| Low | 17 | C1-1, C1-3, C1-4, C2-1, C2-2, C2-3, C3-2, C3-3, C4-4, C4-5, C4-6, C5-2, C5-3, C6-1, C6-2, C6-3, and C5-1 (withdrawn) | 4 (C1-1, C2-2, C4-4, C4-5) | 12 |

**Fixed in the master: AW10, 23 Dec 2026, 16 tracked changes,** logged in `WORD_MASTER_LOG.md`.
- Eight Paper 3 item numbers in captions and figure markers (X1).
- "at most one moving target vessel" (C1-1). This edit sits inside the AW5 insertion of Chapter 1, which is not yet accepted, so it has no mark of its own.
- "Section 3.4" for the turning circle (C2-2).
- The deployed policy's test-set speed: 0.743 m/s in Section 4.7.2, and "about 0.74 m/s" in Sections 3.1 and 3.3 and the Chapter 3 summary (C4-2, C4-4).
- Its saturation fraction, 0.053 (C4-3).
- "0.15 m to port" (C4-5).

**Update, 2026-12-24:** item 1 below (X2, C1-5, C3-1, C4-1) was approved after all and is closed for those passages: master log AW24 and AW25, Paper 3 log Z26.

**Left for the user, in order of weight:**
1. **X2, C1-5, C3-1, C4-1 and C5-2: where ground truth enters the reward.** *Declined by the user on 2026-12-23 ("Don't need to add the ground-truth statement"): the master's wording and Table 4.1 stay as they are. Appendix B (draft) follows the code and notes the difference.*
   - The thesis says, in Chapters 1, 3 and 4 and in Table 4.1, that the reward reads the estimated pose, or that ground truth enters only the collision and clearance terms.
   - The code computes the path terms, the progress term, the speed gate and the yaw-rate parts of the COLREGs terms from the true pose and motion. Only the target-related COLREGs inputs are perceived.
   - The wording in X2 and C4-1 is proposed for the user to approve. It changes a stated claim, so it is not applied.
   - Paper 3 (Sections 1.3 and 6.2) needs the same change.
2. **C3-4.** The Paper 1 figures (90.0-95.5 % against 49.4-67.4 %) have no source in the repo. Check them against the published Paper 1.
3. **C4-6.** `THESIS_FACTS.md` section 2 gives the deployed policy's speed as 0.749. It should be 0.743, the SAC seed 0 value; 0.749 is the SAC pooled value. The facts file is planning material and was not edited by this audit.
4. **Structure (C1-2, C1-3, C1-4, C2-1).** Passages repeated between Chapters 1 and 2 and within Chapter 2: the IHO, Schmidt and Specht passage; the leg definition; the Negenborn opening; "Fewer studies isolate ...". Keep one copy of each.
5. **Claim scope and wording (C2-3, C5-3).** Section 2.4.1's "four situations" omits Rule 8. "Its run time exceeds the decision interval" holds at the 99th percentile only.
6. **Pending or optional (C3-2, C3-3, C6-1, C6-2, C6-3).**
   - C3-2: the delay as applied, 0.75 s.
   - C3-3: the contribution labels, which wait for Section 1.4.
   - C6-1: the "Source:" lines in table captions that name planning records (with the § sign and the old "Ch07" file name). Replace or drop them at final formatting.
   - C6-2: the forward references in Chapter 6, which point to sections not yet drafted.
   - C6-3: the aft mask, which has zero width in the deployed configuration.

**For the referencing pass.** AW10 removed one [REF NEEDED: Paper 3] marker: the one in the Figure 5.1 placeholder, whose state machine has no counterpart in Paper 3. Every other [REF NEEDED]/[NEW REF]/[CHECK] marker was left as it was.

**Checked with no finding.** Every recomputable result was recomputed from the raw episode files, and they all match:
- Tables 4.2-4.4 and 5.3-5.5;
- the McNemar tests;
- the per-class and per-variant rates;
- the final-model check;
- the reward audits;
- the safety-layer transitions.

Every constant of Chapters 3-5 and Table F.1 matches `src/`. The wording rules hold throughout:
- "COLREGs-aware";
- coupled/decoupled;
- "validation set";
- one safety layer only;
- no caveat about how the field suite was picked.

## Findings across chapters

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| X1 | Captions citing Paper 3 items: Figure 4.3 (m.1135), Figure 5.1 (m.1426), Table 5.3 (m.1593), Figure 5.2 (m.1629), Figure 5.3 (m.1635), Table 5.4 (m.1653), Table 5.5 (m.1770), Table F.1 (m.2016) | "Paper 3 Figure 4"; "Paper 3 Figure 2 (to draw)"; "Paper 3 Table 11"; "Paper 3 Figure 6"; "Paper 3 Figure 7"; "Paper 3 Table 12"; "Paper 3 Table 13"; "Paper 3 Table 7" | Paper 3 X captions: Figure 3 is the reward design drawn from the code; Figure 2 the perception pipeline (no state-machine figure); Table 8 the principal results; Figure 5 success by encounter type; Figure 6 the trajectories; Table 9 success by target behaviour; Table 10 the safety layer on the test set; Table 4 the safety layer parameters | Figure 4 → Figure 3; Table 11 → Table 8; Figure 6 → Figure 5; Figure 7 → Figure 6; Table 12 → Table 9; Table 13 → Table 10; Table 7 → Table 4. Figure 5.1: drop "Paper 3 Figure 2 (to draw)", since the state machine is thesis-only | Medium | Fixed AW10 |
| X2 | Ch1 Section 1.2 (m.399); Ch3 Section 3.6 (m.855); Ch4 Section 4.5 (m.1107); Paper 3 Sections 1.3 and 6.2 (p3 lines 45, 1064) | "in training, simulator ground truth enters only the collision and clearance terms of the reward"; "Ground truth enters training only through the physical reward terms, the clearances ..."; "This is the only place where ground truth enters training" | `src/env.py` 1165-1166 and 1476-1505: the reward state takes the cross-track, course and look-ahead errors and the along-path advance from the true position (`self.asv_x`, `self.asv_y`), and surge, sway and yaw rate from the true motion (`u_body`, `v_body`, `asv_w`). `src/reward/terms.py` 47-51 ("own-ship motion (ground truth; the physical terms read it)"). So r_pf, r_prog, the speed gate and the yaw-rate parts of v_port and v_hold read true own-vessel state; only the target-related COLREGs inputs and the latch comparisons are perceived. The observation is built from sensing only, as stated | State it as the code does, for example: "The observation is built from onboard sensing only. The reward is computed from the simulator's state: the clearances, the ship domain and the own vessel's motion and path errors are true values, while the COLREGs group reads the perceived, held encounter." The same correction applies to Paper 3 | High | Declined by the user, 2026-12-23: master wording and Table 4.1 kept |

## Chapter 1. Introduction

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C1-1 | Section 1.3, first paragraph (m.431) | "Each scenario holds one moving target vessel and up to three static obstacles." | Test set v4 holds 30 no-target episodes (`results/test_set/v4/definition.csv`; THESIS_FACTS section 3); field family A has no target | "Each scenario holds at most one moving target vessel and up to three static obstacles." | Low | Fixed AW10 |
| C1-2 | Section 1.1, paragraph 4 (m.379), and Section 2.4.2, paragraph 3 (m.567) | IHO S-44 Special Order examples, Schmidt (2020) harbour areas and Specht and Śliwińska (2024) marina survey, given twice in almost the same words; also Schmidt's "spirit" and the IMO scoping exercise (m.385 and m.567) | Repeated passage | Keep the full statement in Section 2.4.2. In Section 1.1, keep one sentence that points to it ("survey standards place their most demanding order in harbours and channels, and uncrewed vessels already survey such water (Section 2.4.2)") | Medium | For the user (structure) |
| C1-3 | Section 1.2, paragraphs 1-2 (m.389-391), and Section 2.1, paragraphs 4-5 (m.463-465) | The definition of a leg ("one straight segment of that pattern, from its start point to its end point, which the vessel follows while it collects data") and the two-level split are given in both, with the boustrophedon references | Repeated passage | Define the leg once, in Section 1.2. In Section 2.1, refer back to that definition and keep only the literature | Low | For the user (structure) |
| C1-4 | Section 1.1, paragraph 1 (m.371), and Section 2.4, opening (m.553), with Section 2.1, opening (m.459) | "Autonomous surface vessels are approaching routine operation {Negenborn, 2023}" opens Sections 1.1 and 2.1, and Section 2.4 restates it; Sections 1.1 and 2.4 also both say that a course alteration "may be blocked by a bank, a [quay] wall or a stationary object" | Repeated passage | Keep it in Section 1.1. Open Sections 2.1 and 2.4 on their own topics | Low | For the user (structure) |
| C1-5 | Section 1.2, paragraph 5 (m.399) | "in training, simulator ground truth enters only the collision and clearance terms of the reward, never the observation" | `src/env.py` 1476-1505 | See X2 | High | Declined by the user, 2026-12-23: master wording and Table 4.1 kept |

No other Chapter 1 findings. Checked: the cross-references (Sections 1.2-1.6, 2.4, 2.4.5, 2.5, 2.6, 3.4, 4.6, 5.1 and 6.1, 6.1.3); the vessel length 1.725 m; the basin, 25 m × 10 m; the channel widths, 7.5-10 m nominal; the rule paraphrases 9(a), 9(b) and 9(d); the Burmeister finding, which is cited without rule numbers; the four learners and two comparators; Table 1.1 against the same facts.

## Chapter 2. Literature review

Claims about cited work were checked against the chapter brief and its source records (`briefs/Ch02_BRIEF.md`, `briefs/Ch02_sources/`) and `REFERENCES.md`, not against the papers themselves. Statements about the thesis's own formulation were checked against the code.

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C2-1 | Section 2.3.3, last paragraph of the range-sensing part (m.531), and Section 2.6, paragraph 2 (m.615) | "Fewer studies isolate and evaluate the static-hazard problem in constrained water, where avoiding an obstacle can immediately increase the risk of boundary contact, than address dynamic obstacles and COLREGs encounters." appears word for word in both | Repeated passage | Keep it in Section 2.6. In Section 2.3.3, end on the Lin and Wu studies | Low | For the user (structure) |
| C2-2 | Section 2.1, paragraph 4 (m.463), and Section 1.2, paragraph 4 (m.395) | Section 2.1: the turning circle is set out "in Chapter 3". Section 1.2: "Section 3.4 derives it" | Section 3.4 is "The turning circle and survey leg spacing" | "which Section 3.4 sets out for the vessel used here" | Low | Fixed AW10 |
| C2-3 | Section 2.4.1 (m.557) | "This thesis treats four situations: overtaking (Rule 13); the head-on situation (Rule 14); crossing situations ... (Rules 15 to 17); and navigation in narrow channels (Rule 9)." | THESIS_FACTS section 3 (COLREGs scope), and Section 5.1 of the thesis: Rule 8 (8(a), 8(b), 8(d), 8(e)) is also encoded. Rule 17 is encoded only as 17(a)(i), and Rule 16 is encoded as well | Add "and the general requirements of Rule 8 for the action taken"; Section 5.1 states the subparagraphs | Low | Fixed in AW12, 2026-12-23 ("(Rule 8)" added after "readily apparent action") |
| C2-4 | Section 2.4.2, paragraph 1 (m.563), and Section 2.6, paragraph 3 (m.617) | "In their review of 48 collision-avoidance approaches, Burmeister and Constapel found that nearly none addressed navigation in narrow channels or traffic separation schemes" | `planning/RULE9_SIGNIFICANCE.md` 45-50: cite the finding, not the review's rule labels. The 48 is the review's total, which is allowed. The Ch02 brief (line 40) gives "two of 48 ... address Rule 9 even in part", which the chapter correctly does not use, because the review's R9/R10 labels are reversed | No change. This is a checked pass, recorded here so it is not raised again | - | No change |

No other Chapter 2 findings. Checked:
- the cross-references (Sections 2.2.5, 2.3.1, 2.3.2, 2.3.5, 2.4.4, 2.5.3, 2.5.5 and 5.9; Chapters 3-6);
- the comparator descriptions against `briefs/Ch02_sources/P3_Section1_rev23Nov.md` and THESIS_FACTS section 3;
- the Paper 2 basin result (once in each of three layouts, every obstacle avoided; THESIS_FACTS section 1, from the published paper);
- the Sánchez-González figures 855/464/29 (Ch02 brief line 39);
- Table 2.1 against the Ch02 brief;
- the wording: "COLREGs-aware" throughout; "compliant" appears only as the cited authors' own description.

**Resume note (after Chapter 2).** Chapters 1 and 2 are done, as are the cross-chapter items X1 and X2. The next chapter is Chapter 3, at m.659. Master edits are not yet applied: AW10 is to hold X1, C1-1 and C2-2, together with the clear errors of Chapters 3-6.

## Chapter 3. Vessel, simulation and learning setup

Checked against `bluefin/dynamics.py`, `bluefin/params_final.json`, `bluefin/REPORT.md`, `src/ship.py`, `src/constants.py`, `src/constant_temp.py`, `src/scenario.py`, `src/corridor.py`, `src/train_formulation.py`, `src/classical/`, `OBSERVATION_SPEC.md`, the frozen test set (`results/test_set/v4/set_v4.0.pkl`) and Paper 3 X. The pandoc text garbles the tracked equations, so Eqs. (3.3a), (3.4) and (3.7) and Table 3.1 were read from an XML-accepted copy.

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C3-1 | Section 3.6, Perception (m.855) | "Ground truth enters training only through the physical reward terms, the clearances to the boundary, the static obstacles and the own vessel's ship domain" | `src/env.py` 1165-1166, 1476-1505 | See X2 | High | Declined by the user, 2026-12-23: master wording and Table 4.1 kept |
| C3-2 | Section 3.2, Actuator chain (m.719), and Table 3.1 | "The identified delay is 0.730 s" | `src/ship.py` 219-233: the delay is a FIFO of round(τ_d/h) sub-steps, so the simulator applies 15 × 0.05 s = 0.75 s for the nominal model. Randomised draws round in the same way | Optional: add "applied as a whole number of 0.05 s sub-steps (0.75 s for the nominal model)". The identified value is stated correctly as it stands | Low | Fixed in AW12, 2026-12-23 (placed after "and the lag 0.895 s") |
| C3-3 | Chapter 3 introduction (m.661); Chapter 5 introduction (m.1277) | "two contributions ...: the evaluation design (C3) and the identified vessel model with its domain randomisation (C5)" | Section 1.4, which defines C1-C5, is still [PENDING] | When Section 1.4 is drafted, check that C3 and C5 carry these meanings | Low | For the user (pending Section 1.4) |
| C3-4 | Section 3.8, paragraph 4 (m.881) | Paper 1: "90.0--95.5 % of 1,000 static-obstacle episodes against 49.4--67.4 % for PPO over five reward weightings" | Paper 1's text is not in the repository. These figures appear in no source record (`THESIS_FACTS.md`, the Ch03 brief and its sources) | Check against the published Paper 1 (ICMCR 2026) | Medium | Verified 2026-12-23, no change: published Paper 1 (ICMCR 2026, DOI 10.1109/ICMCR69541.2026.11533898) Table III, SAC 90.0-95.5 %, PPO 49.4-67.4 %, lambda 0.5-0.9, 1,000 episodes; 500 kg and rudder-only also confirmed |

Checked with no finding:
- **Vessel and model.** The geometry and masses (m11 = 68.21, m22 = 127.29, m33 = 10.23); the Munk term −59.1 uv; the lever 1.207 m; every identified value and bracket in Table 3.1 against `params_final.json`; Eqs. (3.1) and (3.3)-(3.8) against `dynamics.py`.
- **Speeds.** 0.558 m/s at 6 RPM and 1.116 m/s at 12 RPM, from T = X_uu u².
- **Scaling.** Froude 0.14; 78.5 m and 7.7 kn at scale 50.
- **Identification.** The figures (20 runs, 11 min, 18 of 20 at 12 RPM, 3.5/8.7°/s, 28 bootstraps, 7/7 tests, 7.90/9.40°, 0.262/0.501 m, 6/6 with p = 0.016, −0.79/−3.89 m on 20.9 m); the turn priors (2.2/5.0/7.7/10.0°/s, 3.05 L_OA, 0.82, rudder area ratio 2.7 % on L_OA).
- **Turning and sensor.** The February turns; the LiDAR (720 beams, 0.5°, 1.0-16 m).
- **Episode settings.** The physics step of 0.1 s; the cap of 180 decisions; γ = 0.99⁵ = 0.951; the goal test; the 0.15 m hull margin.
- **Workspace and generator.**
  - The workspace: x ∈ [2.5, 7.5], slant 14°, inset 0.40 m.
  - The channels: ratio [1.0, 1.8] over 2-4 control points; offset N(0.12, 0.15) clipped to ±0.30.
  - The class shares and Table 3.2: every band, the TCPA bands scaled by 0.55/0.558, and the head-on spawn 13.8 m.
  - The realised target speeds 0.22-1.10 m/s on the test set, and the share of unescapable crossings, 0.20.
  - The obstacles: CPA guard ±0.4 T₀; A* route ≤ 2.25 × the leg; separation 1.3 m in the space-time check.
- **Noise and staleness.** Pose noise 0.03 m / 0.2°; ego noise 0.05 m/s / 1°/s; staleness 443/1,085 = 0.408.
- **Learners and network.**
  - The settings in Table 3.3 against `train_formulation.py` 120-175. TQC: two critics in the library, five in its paper; the thesis is right, and the code comment is wrong.
  - The network inputs 42 + 28 = 70.
  - The curriculum boundaries: 6.4-80 % of 2.5 M gives 0.16-2.0 M.
- **Test set.** Its composition (664/336; 340/258/66; 156/150/30; 228/108; crossings from port 166 and from starboard 135, from `ct_deg`); 424 basin and 240 channel decoupled episodes.
- **Comparators.** LOS-DWA: 9 × 3 × 2 + 2 = 56 candidates, 16 s, 9 m, 0.20 m. LOS look-ahead 2.5 m. VO: ±90°, five speeds, 20 s, weight 0.3 → 0.8.

**Resume note (after Chapter 3).** Chapters 1-3 are done. The next chapter is Chapter 4, at m.985. AW10 holds the clear errors found so far: X1, C1-1 and C2-2.

## Chapter 4. Path following and static obstacle avoidance

Checked against `src/env.py`, `src/reward/terms.py`, `src/constants.py`, `src/path.py`, `OBSERVATION_SPEC.md`, and the raw episode files `results/test_set/v4/{sacs0_bl3,sacs0_bl3_metrics,los_dwa_v2,encounter_vo_v2}/episodes.csv` and `results/static_eval/*/episodes.csv`, recomputed (script `chk_results.py`), together with `results/baseline_v3/{paper_table.md,reward_scale_audit.md}`.

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C4-1 | Section 4.5, Path following, last sentence (m.1101), and Table 4.1, row "Path following", column "Input" (m.1117) | "The term reads the estimated pose and surge, so it scores what the policy can perceive."; "Estimated pose and surge; every step" | `src/env.py` 396, 1165-1174 and 1386 (path errors from the true `asv_x`, `asv_y`), 1476-1505 (`u=self.u_body`, `e_y=self.cross_track_error`); `src/reward/terms.py` 210-213 (gate on `state.u`). The observation's path features use the estimated pose (`env.py` 1077-1092), but r_pf and r_prog read the true pose and surge | Sentence: "The term reads the true pose and surge from the simulator, like the safety terms; the policy observes the estimated ones (Section 4.4)." Table 4.1: "True pose and surge; every step". Progress: "True along-path position". See X2 for the paragraph "Ground truth in the reward only" (m.1107) | High | Declined by the user, 2026-12-23: master wording and Table 4.1 kept |
| C4-2 | Section 4.7.2, paragraph 1 (m.1187) | "Over the whole test set its mean speed is 0.749 m/s" | `sacs0_bl3_metrics/episodes.csv`: the seed-0 IQM of `mean_speed` is 0.743 (plain mean 0.731). 0.749 is the three-seed SAC pooled IQM (`paper_table.md` line 26). LOS-DWA's 0.495 is its own IQM, so only the policy's figure is wrong | "0.743 m/s" | Medium | Fixed AW10 |
| C4-3 | Section 4.7.2, paragraph 1 (m.1187) | "a saturation fraction of 0.050 against 0.279 for LOS-DWA" | Seed-0 mean of `rudder_saturation_fraction`: 0.053. 0.050 is the SAC three-seed pooled value (`paper_table.md` line 37); LOS-DWA's 0.279 is its own | "0.053" | Medium | Fixed AW10 |
| C4-4 | Section 3.1, paragraph 3 (m.671); Section 3.3, paragraph 5 (m.787); Chapter 3 summary (m.983) | "its mean speed on the test set is about 0.75 m/s"; "travels at about 0.75 m/s"; "at about 0.75 m/s in simulation" | As C4-2: the seed-0 IQM is 0.743 | "about 0.74 m/s" in all three places | Low | Fixed AW10 |
| C4-5 | Section 4.7.2, paragraph 1 (m.1187) | "the median signed mean offset is +0.15 m, positive to port" | Eq. (4.1) defines e_y as positive to starboard, so "+... positive to port" reverses the thesis's own sign convention within one paragraph | "the median signed mean offset is 0.15 m to port" | Low | Fixed AW10 |
| C4-6 | `planning/THESIS/THESIS_FACTS.md` section 2, row "Cruise reference" (planning file, not the master) | "the deployed policy travels faster in simulation, mean speed 0.749 m/s on the test set" | As C4-2 | 0.743 m/s (the SAC three-seed figure is 0.749). Paper 3 X line 936 says "SAC: a mean speed of 0.749 m/s", which is the three-seed value, so it is correct there | Low | Fixed in `THESIS_FACTS.md`, 2026-12-23 |

Checked with no finding:
- **Formulation.** Eqs. (4.1)-(4.12) and every weight and constant of Table 4.1, against `constants.py` 925-1076 and `terms.py`. Checked in particular: the weights (W = 3.0/1.5/0.25/0.5/11/15/12.5/9), N_ref = 20/(0.558 × 0.5) = 71.7, the 0.7/0.3 split, γ_e = 4, ω_LA = 0.25, the over-speed tolerance and span 0.2/0.5, the smoothness scales 0.25/0.30, D_SAFE = 0.35, D_OA = 0.6 and 180 = 9 × 20.
- **Path term.** h_side is the side clearance, clipped to 0.60-5.00 m (`env.local_channel_width`, `BASIN_H_SIDE_CLIP`). D_LA = max(2, 0.25 L).
- **Observation.** The 27 sectors against `OBSERVATION_SPEC.md`; w_s = 0.80 m.
- **Results.**
  - The no-target and null groups (28/21/26 and 71/73/70, recomputed; IQM speed 0.749/0.515/0.534 and RMS cross-track error 2.15/0.66/0.59 on the no-target group).
  - The test-set RMS cross-track error 1.42/0.51/0.45 m.
  - The static evaluation (783/751/747 and every cell of Table 4.3; collisions 16/1, 17/32, 37/16; IQM speed 0.729/0.542/0.542; RMS cross-track error 1.42/0.88/0.55 m).
  - The reward audit (9.16/2.70, 3.32/1.82, 2.06, 97.3 %/43.5 %, 1.45/1.37, +26.2/−361.1).
- **Citations.** The Paper 3 section citations (2.1.1, 2.3.1-2.3.3, 2.3.6 and 4.1 exist in X).

**Resume note (after Chapter 4).** Chapters 1-4 are done. The next chapter is Chapter 5, at m.1275. AW10 is to hold X1, C1-1, C2-2, C4-2, C4-3, C4-4 and C4-5.

## Chapter 5. COLREGs-aware encounters

Checked against:
- `src/constants.py` (classification, domain, CRI, engagement, room and stopping tests, COLREGs weights and deadbands, tracker);
- `src/reward/terms.py` and `src/safety_v20_contingency.py`;
- the raw episode files of all 12 learner runs, the 12 final-model runs and both comparators (recomputed);
- `results/baseline_v3/reward_scale_audit.md`;
- `results/safety_dev/testset_v4_main/reports/ts4_final/report.md`;
- Paper 3 X, Tables 8-10.

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C5-1 | Section 5.8, "The null-encounter episodes", near the end (m.1693) | "the deployed policy ran at 0.713 m/s in these episodes (Section 4.7.3)" | 0.713 is given in Table 4.2, not in the text of Section 4.7.3 | "(Table 4.2)" | Low | Withdrawn: Section 4.7.3 cites Table 4.2, so the reference holds |
| C5-2 | Section 5.6, paragraph 1 (m.1499), and Section 5.5, last paragraph (m.1495) | "The COLREGs group reads the perceived, held encounter ..., the same object the policy observes" | `src/env.py` 1480: the reward's yaw rate `r` is the true `asv_w`, and Eqs. (5.13) and (5.16) use it (no hat), while ψ̂ and û are perceived. The encounter itself is perceived, as stated | Add: "together with the vessel's true yaw rate" (see X2). The equations are already right | Low | Declined by the user, 2026-12-23: master wording and Table 4.1 kept |
| C5-3 | Section 5.9.1, last paragraph (m.1711) | "because its run time exceeds the decision interval on the shore computers" | Table 6.3: p99 0.70-0.89 s, but only 1.9-5.0 % of decisions exceed 0.5 s | "because its run time exceeds the decision interval at the 99th percentile on the shore computers" | Low | Fixed in AW12, 2026-12-23 |

Checked with no finding:
- **Classification.** Every value in Table 5.1 (bands, 3° hysteresis, two-step persistence, domain 3.14/1.57/1.25 m, d_req = 2.5 m, CRI 4 m/5 m/20 s/6 s/1.3/45°, T_eng = 25 s, κ_eng = 1.5, κ_rel = 2.5, N_clr = 6, T_ext = 5 s, c_wall = 0.65 m, d_clr = 1.76 m). The required turn senses, with −1 for overtaking in every case.
- **Tracker.** Gate 0.70 m = 2.5 × 0.558 × 0.5; at least four points; at most three misses; a 2 s window.
- **COLREGs terms.** The group weights 0.55/0.55/0.40/0.45/0.50, the deadbands, V_HOLD_CAP = 3 and DU_MIN = 0.167 m/s. The widths 3.80/6.30/7.60/4.26 m.
- **Table 5.3.** Every cell for the deployed policy and the comparators, and the learner means and ranges (0.846/0.830/0.750/0.717), recomputed.
- **Paired tests.** McNemar overall and by part: 176/81 (p = 3.0e-9), 75/35 (1.7e-4), 101/46 (6.7e-6), 249/59 (6.3e-29), 133/29 (4.1e-17), 116/30 (3.9e-13). Wilson 0.84-0.88.
- **Section 5.7.2.** 254 basin and 240 channel episodes; 0.906 and 0.938.
- **By encounter type.** 0.914/0.735/0.778/0.877/0.943.
- **Table 5.4.** Every deployed-policy and comparator cell, recomputed from the stratum and variant counts. Noncompliant head-on 60/66.
- **Final models.** SAC 0.841 and TQC 0.830; the largest change is 0.039 (PPO seed 0); the order is unchanged.
- **Reward check.** 0.63/0.20, 0.47, 8.4 %, 2.34, coupled 2.44/2.35, −24.7.
- **Safety layer.**
  - Table 5.5 against the paired report: 868 goals; 45/17/8 own-vessel collisions; 9 strikes; 52 stops; 1 timeout; 70 own-vessel collisions.
  - The episode-by-episode transitions: 39 + 32 + 3 + 61 = 135; 829 + 20 + 9 + 6 + 1 = 865; 74 collisions removed, 9 added.
  - Collisions by part: decoupled 46 and coupled 89 with the layer off.
  - Reverse-thrust models: weak 0.25 with 0.75 s, strong 0.5 with no delay.
  - Target braking: 1.1 m and 2.1 s at 0.471 m/s².
  - The intervention rates 8.9 %/36.1 % and the validation-set figures appear in the paired report only as part of other tables, so they were checked against THESIS_FACTS section 5 and Paper 3 X Table 10, not recomputed.
- **Wording.** Clean throughout: "compliant" appears only for cited authors' own descriptions and for "noncompliant targets"; "E1" and no other layer version appear; no field-suite caveat.

## Chapter 6. Field validation (Section 6.1, the deployment bridge)

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C6-1 | Captions of Tables 4.2, 4.3, 4.4, 6.1, 6.2 and 6.3 | "Source: `Ch04_static_results.md` sections 1--2"; "`briefs/Ch07_sources/Ch07_bridge_record.md` §4" (§7) | These are internal planning records. The bridge record still carries the old "Ch07" name (the bridge has been Section 6.1 since 2026-12-11), and the § sign is used | At final formatting, replace them with the results files (`results/test_set/v4/`, `results/static_eval/`, `field_deployment/README_P3_BRIDGE.md`) or drop the source lines | Low | For the user (format) |
| C6-2 | Chapter 6 | No chapter introduction. "later in this chapter" points to the gate before the trials, the simulation-to-field gap and the would-be interventions of the shadow layer, none of which is drafted yet | Pending sections | Check these references when Sections 6.2 onward are drafted | Low | For the user (pending) |
| C6-3 | Section 6.1.2, paragraph 1 (m.1848) | "passes through the simulator's own 1 m dead zone and aft mask" | `src/constants.py` 431: `LIDAR_AFT_MASK_HALF_DEG = 0.0`, so the mask has zero width in the deployed configuration | Optional: "and aft mask (of zero width in the deployed configuration, pending a static-spin log)" | Low | Fixed in AW12, 2026-12-23 (without "pending a static-spin log") |

Checked with no finding:
- the February decisions, 418 + 162 + 156 + 443 = 1,179;
- the July logs, 19 logs and 1,085 decisions, 443 of them stale (0.408);
- parity, 32/32 runs and 1,497 decisions;
- the command path p99 of 86/92/51 ms, within T-14;
- the layer p99 of 0.89 s on test-set streams (THESIS_FACTS section 6);
- S2 = n/24 × 100;
- the rudder sign −1 (lab, 2026-12-01);
- the SHA-256 refusal.

## Appendix F (Table F.1)

Checked against `src/safety_v20_contingency.py` 57-58 (weak 0.25 with 0.75 s, strong 0.5 with no delay) and the text of Section 5.9; it agrees with Sections 5.9.2-5.9.3. No findings.

**Resume note (after Chapter 6).** The audit of the chapters is done. Next: apply AW10, then write the summary.

**Resume note (final, 23 Dec 2026).** The audit is complete. AW10 is applied and logged. The findings for the user are listed in the Summary. Next: Appendices B-G drafts (task 3).

## Addendum (23 Dec 2026, found while drafting Appendix E)

One more finding, which raises the Low count in the Summary from 17 to 18 (13 for the user).

| ID | Location | Text | Source | Proposed fix | Severity | Status |
|---|---|---|---|---|---|---|
| C3-5 | Section 3.11, feasibility check | "a fixed library of up to 574 manoeuvres", started from the moment the target is first tracked (about 2 s) | `src/oracle_feasibility.py`: 82 manoeuvres per start time (7 alterations, none included, × 4 throttle commands × 3 minimum durations of 4, 8 and 14 s, less the 2 that repeat the route at cruise); start times 0, 2, 4, 6, 8, 11, 14 and 18 s plus the tracking time; only starts at or after tracking count. That gives 7 × 82 = 574 when tracking falls on the 2 s grid time, 656 when it is earlier than 2 s and off the grid, and up to 738 rollouts in all (`results/feasibility/oracle_test.csv`). The median tracking time of 2.0 s (quartiles 1.5 and 2.5 s, 965 target episodes) is right | "a fixed library of 82 manoeuvres, started at each of several times from the moment the target is first tracked (about 2 s)". Paper 3 (line 888) and `MASTER_ARTIFACT_FACTS.md` (line 675) carry the same figure. Appendix E (draft) gives the construction | Low | Fixed in AW11, 2026-12-23 (Paper 3: block Y, not this session) |

**Resume note (task 3 done, 23 Dec 2026).** Appendices B-G are drafted as Markdown in `PhD/0 Thesis/drafts` (`AppB_reward-specification_v1.md` to `AppG_full-results_v1.md`) and are not in the master. Each ends with notes for the candidate. Appendix B states the reward inputs as the code computes them; it agrees with Table 4.1 only once X2/C4-1 is settled.

**Update (23 Dec 2026, after the user's decision).** X2, C1-5, C3-1, C4-1 and C5-2 are declined by the user and stay unapplied. C3-5 is applied as AW11 (Section 3.11; logged in `WORD_MASTER_LOG.md`). Of the 19 findings left for the user (4 High, 2 Medium and 13 Low, C3-5 included), 5 are now declined and 1 is fixed, so 13 remain open: Medium C1-2 and C3-4; Low C1-3, C1-4, C2-1, C2-3, C3-2, C3-3, C4-6, C5-3, C6-1, C6-2 and C6-3. The Summary gives their order.

## Update 2 (23 Dec 2026): open findings after AW12

Applied, because a source settles them: C2-3, C3-2, C5-3 and C6-3 in the master (AW12, logged in `WORD_MASTER_LOG.md`); C4-6 in `THESIS_FACTS.md`. C3-4 was checked against the published Paper 1 (`PhD/Publications`) and is correct as it stands.

Seven remain open. Each needs a choice, or a section that is not yet written:

| ID | Why not applied | Question |
|---|---|---|
| C1-2 | Structure: which copy to keep | Shorten the S-44, Schmidt (2020) and Specht and Śliwińska (2024) passage in Section 1.1 to one sentence that points to Section 2.4.2, and keep the full statement there? Or keep both, or keep the full statement in Section 1.1? |
| C1-3 | Structure: which copy to keep | Define the survey leg and the two-level split only in Section 1.2, and have Section 2.1 refer back to it and keep only the literature? |
| C1-4 | Structure, and new opening sentences are needed | Keep "Autonomous surface vessels are approaching routine operation {Negenborn, 2023}" and the "bank, quay wall or stationary object" sentence only in Section 1.1, and give Sections 2.1 and 2.4 new opening sentences on their own topics? |
| C2-1 | The Section 2.3.3 copy has changed ("Within the marine work, fewer studies ..."), and it now closes a paragraph that ends on Arce (2023) | Delete the sentence from Section 2.3.3 and keep it only in Section 2.6? Or keep both? |
| C3-3 | Section 1.4 is not drafted | When Section 1.4 is written, should C3 stay "the evaluation design" and C5 "the identified vessel model with its domain randomisation", as the introductions of Chapters 3 and 5 say? |
| C6-1 | Format choice | For the "Source:" lines under Tables 4.2-4.4 and 6.1-6.3: replace each with the results file it rests on, or drop the source lines? Either way the section sign and the old "Ch07" path disappear. |
| C6-2 | Sections 6.2 onward are not in the master | No question. Recheck "later in this chapter" and add a Chapter 6 introduction when Sections 6.2-6.4 go into the master (Sections 6.3-6.4 are being drafted in `PhD/0 Thesis/drafts`). |

The declined ground-truth findings (X2, C1-5, C3-1, C4-1, C5-2) stay declined.

## Update 3 (23 Dec 2026): stand-on limits, found while checking the Sections 6.3-6.4 draft

| ID | Where | Finding | Question |
|---|---|---|---|
| C5-4 | Section 5.7.3 (and Section 3.11) | Section 5.7.3 calls course and speed held "within 0.15 m and 0.15 m/s until the target is within 2.5 m" a condition of Section 3.11, but Section 3.11 gives no number. The check that gives the verdicts for the field suite (`tools/diagnostics/colregs_compliance.py`) allows 1.0 m lateral and 0.15 m/s, until within 2.5 m or the CPA. On the suite's nominal runs, easy_5 departs 0.152 m (0.061 m/s), medium_5 0.058 m (0.014 m/s) and hard_5 0.736 m (0.373 m/s): 11 of 15 meet the conditions at 1.0 m, 10 of 15 at 0.15 m (easy_5 would just miss); hard_5 misses on speed alone either way. The Sections 6.3-6.4 draft states the 1.0 m limit in Section 6.4.1. Master not edited | Give both limits and say which result uses which (recommended), or use one limit everywhere (which one)? |

## Update (27 Dec 2026)

C1-2, C1-3, C1-4, C2-1 and C6-1 are applied as recommended (AW28 in `WORD_MASTER_LOG.md`; for C6-1 the lines are
removed). C5-4 is closed by AW35: one limit everywhere, 1.0 m and 0.15 m/s (user, 27 Dec 2026), stated in
Section 3.11.

**C3-3 closed (27 Dec 2026).** Section 1.4 is in the master (AW33). C3 is the evaluation design (Chapters 3 and 5) and C5
the simulation-to-field pipeline with the identified model and its domain randomisation (Chapters 3 and 6), as the
introductions of Chapters 3 and 5 say. No edit was needed.
