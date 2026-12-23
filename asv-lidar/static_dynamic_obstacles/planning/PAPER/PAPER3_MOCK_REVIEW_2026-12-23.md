# Paper 3 mock peer review (2026-12-23)

**Resume note:** complete (Parts A–C and the summary); the user's decisions and the prepared answers are Part D (2026-12-23); the text changes are block Y in PAPER3_PROMPTS.md.

**Text reviewed:** `Paper3_condensed_X_tracked.docx` with all changes accepted (39 pages in Word). It was read fresh, from the accepted text, not from the earlier block-check reports.

**Results files recomputed** (read only; script `scratchpad/review/recompute.py`, not kept in the repo):
- `results/test_set/v4/*/episodes.csv`
- `results/baseline_v3/paper_table.md`, `paper_table_paired.csv` and `reward_scale_audit.md`
- `results/safety_dev/testset_v4_main/runs/ts4_final_e1_c*/episodes.csv`

**Scope:**
- Section 5 is reviewed only for what its design promises to show.
- The draft has no abstract and no conclusion yet (the conclusion is a placeholder). Part B therefore checks the contributions, results and discussion, and gives the claims the abstract and conclusion may make.

**Rules respected in Part C:**
- No appendices or supplementary material; 40 pages.
- E1 only.
- No per-rule compliance table.
- Rule 9 kept.
- No caveat on how the field suite was picked.
- The ablation only if reviewers ask.

---

## Part A. Review reports

### Reviewer 1: marine control, ship maneuvering and COLREGs

**Summary.**
- **What the manuscript proposes:** a single deep reinforcement learning policy (SAC) that controls rudder and propulsion of a 1.7 m model-scale vessel. It follows a path, avoids up to three static panels and resolves one encounter with a moving vessel, in a 10 × 25 m basin and in simulated variable-width channels.
- **Perception:** target information comes from a simulated two-dimensional LiDAR with segmentation and a Kalman tracker. The navigable boundary comes from a map.
- **Rule logic:** a rule-based encounter module classifies the encounter, holds it, and computes a room test and a stopping test. Its outputs feed both the observation and a COLREGs reward group.
- **Results:** on a 1,000-episode test set, the deployed policy reaches 0.865 success, against 0.770 for LOS guidance with a dynamic window and 0.675 for an encounter-specific VO method. A predictive runtime safety layer halves own-vessel collisions.
- **Field trials:** designed but not yet reported.

The problem is relevant and the engineering is careful. The paper is unusually explicit about what it does not claim. My concerns are about whether the confined-water and rule-related claims are supported at the widths and in the encounters actually tested, and about the fidelity of the vessel model on which both the policy and the safety layer rely.

**Major points.**

1. **The channels tested are not narrow in the sense the paper defines.**
   - Section 2.2.4 derives reference widths:
     - 3.80 m for a head-on pass with the target on its own side;
     - 4.26 m for overtaking;
     - 6.30 m for a head-on pass against a target on the centerline;
     - 7.60 m for a give-way alteration in a crossing.
   - Section 4.1 then concludes that "the channel itself is not the difficulty". That conclusion is drawn from decoupled channel episodes whose nominal (mean) widths are 6.85–10.58 m, with a median of 8.74 m.
     - With the stated width ratio of up to 1.8, the narrowest section of any test channel is no less than about 4.9 m.
     - In none of these channels does a head-on or overtaking alteration stop fitting.
     - Only 16 of the 240 channel episodes have a nominal width below 7.6 m.
   - Training reached 3.5 m; the test set does not.
   - The finding is therefore that channels of 7–10 m are no harder than the 10 m basin. That is a weaker statement, and it leaves the geometric framework of contribution 2 without a test.
   - The limitation is acknowledged in Section 6.2. The conclusion and contribution 2 should still be worded to match it. Otherwise, add a narrow-channel test cell (see Part C).

2. **The narrow-channel convention is applied beyond its premise.**
   - The own ship gives way to every crossing target, from either side, passing astern (Table 2, Section 2.2.3). The justification is Rule 9(b): a vessel under 20 m shall not impede a vessel that can navigate safely only within the channel.
   - But the target is "of the same class and hull outline as the own ship" (Section 2.1.4), so it is itself under 20 m and not restricted to the channel. The convention is also applied in the open basin, which is not a channel or fairway.
   - As written, Rule 15 is replaced everywhere: the own ship is never the stand-on vessel in a crossing. Rule 17 is exercised only when being overtaken.
   - This is a defensible design choice for a survey vessel. It should be stated as an operating policy (the vessel treats every crossing vessel as one it must not impede), not derived from Rule 9(b), which does not apply between two small vessels.
   - Because the VO comparator shares the convention, no result measures what the convention costs or gains. The paper says this.

3. **Head-on in a narrow channel: "without alteration" needs care.**
   - Table 3 says keeping to the starboard side "satisfies the head-on rule without alteration". Rule 14 requires each vessel to alter course to starboard when risk of collision exists. Rule 9(a) keeping to starboard does not remove that duty where a risk of collision remains.
   - The reward charges the wrong side (Eq. 34a), not the absence of an alteration. Figure 6b shows a 48° alteration, which is fine.
   - Rephrase Table 3 as "pass port to port; alter to starboard where the room allows".

4. **Fidelity of the vessel model.**
   - The model was identified around 1.14 m/s at 12 RPM and is used at 0.558 m/s (Section 2.1.2). Several yaw and sway parameters have bootstrap intervals that include zero or span two orders of magnitude (Table 1):
     - Nr 0.014–8.69;
     - Nrr 0–5.85;
     - Yv 0–5.96;
     - Xrr 0–13.38.
   - The rudder rate limit is 2,985 °/s, which is not a physical servo rate. The text calls it "effectively non-binding"; the bridge applies 20 °/s, which the simulation does not.
   - The randomization (bootstrap blends with 5 % jitter) spans only the identification uncertainty at the identification speed. It does not span the extrapolation error at half that speed.
   - The runtime safety layer rolls out the same identified model. Its performance in simulation is therefore partly self-consistent by construction: the plant and the safety layer's rollouts share one model, randomized only within its bootstrap spread.
   - Requested before acceptance:
     - a maneuvering check at the operating speed (a turning circle or zig-zag at 6 RPM), or the field results of Section 5;
     - the rudder rate limit either measured or removed from Table 1.

5. **Path-following accuracy against the survey motivation.**
   - The introduction motivates the work with survey legs in trafficked channels and with the IHO Special and Exclusive Orders (Section 1.1). Yet the deployed policy's RMS cross-track error is 1.42 m (Table 8), about three breadths and 14 % of the basin width, and it travels at 0.75 m/s against a 0.558 m/s reference. LOS-DWA keeps 0.51 m.
   - This error is taken over whole episodes, including avoidance, so it is not a survey-line metric. But no number in the paper shows that the policy keeps a survey line when nothing needs avoiding. The no-target coupled cell does not isolate this.
   - Either report the cross-track error on the no-target and null episodes, or soften the survey framing in Section 1.1.

6. **COLREGs-aware behavior is shown by six chosen episodes.**
   - Section 4.2 is "a selection, not a sample". A COLREGs reviewer will want to know how often the behavior shown is the behavior obtained.
   - The paper defines track-based rule conditions (Section 3.4.3) and applies them only to the six panels. Requested: the fraction of encounter episodes that meet them, for the deployed policy and the two comparators, even as one sentence and not as a per-rule table. Six passing panels, chosen by the authors, cannot show that the behavior is typical. See Part C: the results files answer this question, and the answer is not favorable.

7. **The runtime safety layer moves risk rather than only removing it.**
   - With the layer on (Table 10):
     - own-vessel collisions fall from 135 to 70;
     - boundary collisions rise from 12 to 17;
     - 52 episodes end stopped, often in a channel or in front of a target;
     - in 9, the target strikes the stopped own ship.
   - That count depends on a braking convention favorable to the own ship: every target brakes at 0.471 m/s² after a stop.
   - The layer was developed with the test set in view (Section 4.4). Its 99th-percentile decision time of 0.70 s exceeds the 0.5 s decision interval (Section 5.1), so it cannot run active on the vessel.
   - The paper is candid about each point. The discussion should still not describe the layer as "removing about half of the collisions" (Section 6.1) without the stops and target strikes next to that figure.

8. **Comparator strength.**
   - The encounter-specific VO is the authors' interpretation and performs worst of all methods. It is below the rule-blind LOS-DWA, with the highest boundary-collision rate (0.079) and the smallest target clearance (0.96 m).
   - A reader will suspect the implementation before the method. Neither comparator was tuned on coupled episodes. LOS-DWA keeps its defaults, and the VO tuning moved one weight.
   - MPC is the established method for restricted waters (refs. 2, 5, 28, 29), and no MPC comparator is included.
   - At least, state why MPC is not compared (for example, computational budget at 2 Hz, or the shared perception interface), and show that the VO's failures are not dominated by boundary handling.

**Minor points.**
- The domain semi-axes (af = 2Lpp, aa = Lpp, b = 1.25 m) are scaled from ship length ahead and astern but fixed abeam. Give the source or the reasoning for b. The [CITE] in Section 2.2.2 is still open.
- The wall clearance of 0.65 m is marked [CHECK — wall-margin convention]. The hull margin of 0.15 m is applied in collision, the domain term and the safety layer. Say whether these margins are model-scale equivalents of a full-scale practice.
- Rule 8 asks for action "large enough to be readily apparent". The give-way credit counts 20° of heading change or 0.167 m/s of speed loss as full action (Eq. 36b). State why 20° counts as readily apparent at this scale.
- Eq. (13) engages only when DCPA < 1.5 dreq and TCPA ≤ 25 s. A crossing target with a DCPA just above 3.75 m never engages the rules. Say whether the test set holds such near-misses and how they are scored.
- Section 2.1.4: training targets never give way and hold constant velocity. The reactive test target uses the open-water roles (Section 3.4.2), which conflicts with the own ship's narrow-channel convention in crossings. Both vessels may then give way at once. Say whether this is intended as a stress case.
- Section 5.3: the target's hulls sit below the scan plane, and the bridge draws a hull at the tracked pipe. The field trials therefore do not test hull perception of the target. State this in Section 5 as a deviation from the simulated sensing.
- The 2,985 °/s figure and its interval appear to come from an unconstrained fit. Report the bridge's 20 °/s limit as the effective value.
- Table 2: "own ship in the target's stern arc, 112.5°–247.5° from the target's bow" uses a different reference from the other rows. Add a note.

**Recommendation: major revision.** The formulation is careful and honestly bounded, but the confined-water claims are not yet tested at confining widths, and the transfer evidence is pending. With a narrow-channel cell, a model check at the operating speed, and the field results, this would be a solid contribution.

---

### Reviewer 2: reinforcement learning and evaluation methodology

**Summary.**
- The paper presents an observation and reward formulation for a combined path-following and COLREGs-aware encounter task, trained with four learners (SAC, TQC, PPO, recurrent PPO) at three seeds each on a seven-stage curriculum, for 3 × 10⁶ steps.
- It evaluates on a 1,000-episode test set with decoupled and coupled scenarios and three target behaviors.
- Checkpoints are selected on a separate validation set. The deployed policy is SAC seed 0.
- Off-policy learners beat on-policy ones. The deployed policy beats two classical comparators by exact McNemar tests.

The evaluation protocol is more careful than most in this area: it uses held-out seeds, reports seed ranges and the final models, uses paired tests, and states its own selection on the test set. My concerns are about what the learned part of the system actually contributes, the statistical status of the headline figures, and robustness.

**Major points.**

1. **Novelty and the share of the decision supplied by the rule module.**
   - The closest prior work combines DRL path following with range-based obstacle avoidance and COLREGs encounters:
     - Meyer et al. [38,39];
     - Waltz et al. [4], with a learned planner in restricted waterways;
     - Hart et al. [51], who supplied a risk estimate;
     - Lin et al. [11], with LiDAR-based perception at evaluation.
   - The novelty here is the combination: a tracker in the training loop, map boundaries, explicit encounter features and physical trials. The paper should say so plainly.
   - More importantly, the encounter features (Eq. 24) give the policy the engaged and clearing flags, the required turn sense σ, the room test, the coasting test, the action still required, the proximity weight and the in-extremis flag. Much of the response is computed by the rule module, not learned.
   - The paper says the classifier "supplies the encounter class and the policy learns the response" (contribution 1). That understates what is supplied: σ already encodes the response direction, and areq its size.
   - Without an ablation that hides these features (listed as future work in Section 6.3), the reader cannot tell how much of the 0.865 is learned. Requested:
     - at least one ablation (encounter features hidden, rewards kept);
     - otherwise, rewording contribution 1 to say the rule module supplies the class, turn sense and feasibility, and the policy learns the execution.

2. **The status of the test set.**
   - The test set is described as held out and "run once per policy". Yet:
     - it chose the deployed learner family (Section 3.2);
     - it was used during the development of the safety layer (Section 4.4);
     - its 664 decoupled episodes are drawn from the same generator settings and scenario families on which the formulation was developed.
   - The authors are open about the first two points. The field trials are the declared independent evaluation, but they are pending and small: 15 scenarios × 3 runs, constant-velocity targets only.
   - A second held-out set for the family choice is listed as future work. At present, the 0.865 and the comparisons against the classical methods are figures on a set that took part in the selection.
   - Requested: say this wherever the 0.865 is reported (abstract, contributions, conclusion), not only in Sections 3.2 and 6.2.

3. **The headline figure is the best of three seeds.**
   - The deployed policy was chosen by validation score, and it happens to be the best of the three SAC seeds on the test set: 0.865 against 0.845 and 0.827.
   - Leading every table and the discussion with this seed reports a maximum, not an expectation. Against the other SAC seeds, its advantage is not significant in one case:
     - against seed 2, McNemar p = 0.12;
     - against seed 1, p = 0.004.
   - The comparisons with the classical methods hold for the three-seed mean as well: SAC mean 0.846 against 0.770 and 0.675.
   - Requested:
     - lead with the learner means and their intervals, and present the deployed seed as the fielded instance;
     - state the comparisons against the classical methods for the SAC mean as well.

4. **The intervals ignore seed variance.**
   - The stratified bootstrap intervals of the results table pool 3,000 episodes over three seeds as if they were independent (`paper_table.md`). The seed-to-seed spread is larger than the episode-level interval:
     - for recurrent PPO, 0.638–0.757 against an interval of ±0.015;
     - for SAC, a standard deviation of 0.019 across seeds against ±0.012.
   - Table 8 rightly reports seed ranges, not these intervals. Keep it that way.
   - Three seeds support "every off-policy seed beats every on-policy seed": six against six with complete separation, permutation p ≈ 0.002. They do not support ordering SAC and TQC (Welch t = 1.2 on 3 v 3). The paper draws exactly these conclusions, which is good.

5. **Robustness to target speed changes.**
   - In the coupled part, a single speed change of the target lowers the deployed policy's success from 0.808 to 0.620 (126/156 to 93/150; z = 3.6). The comparators barely change: LOS-DWA 0.564 to 0.553, VO 0.455 to 0.427.
   - This happens although 30 % of the coupled targets of stage 7 changed speed in training. Over the three SAC seeds, the drop is 0.776 to 0.662.
   - This is the clearest sign of a learned weakness: the policy appears to commit to a gap predicted at constant velocity. It deserves more than one sentence. Requested: an analysis of when the speed changes occur relative to the CPA, and whether the failures follow a commitment made before the change. Compare the obstacle-collision share of these failures (35 of 57) with the constant-speed cell.

6. **Reward complexity and sensitivity.**
   - The reward has nine weighted terms, five COLREGs subterms with their own weights (0.55, 0.55, 0.40, 0.45, 0.50), two speed-reference exceptions, deadbands and scales.
   - The paper shows that the reward prefers a correct crossing turn (Section 2.3.6) and audits the realized term magnitudes. It does not show how sensitive the learned behavior is to the weights.
   - The formulation was developed with PPO, and the PPO hyperparameters were set during that development (Section 3.1). Yet PPO is the weakest learner. A reader may ask whether the reward was tuned to PPO's failure modes.
   - A full sensitivity study is expensive. At least state:
     - how the weights were chosen (iterations, against which set);
     - that no weight was changed after the baseline runs began.

7. **Training length.**
   - Every SAC and TQC run reached its best validation score at 2.8 × 10⁶ steps or later, out of 3.0 × 10⁶ (Section 3.1). The off-policy learners may not have converged, and the on-policy ones may simply need more samples.
   - Show the validation learning curves (the figure exists as a draft: `fig_b_learning_curves`). Otherwise, state the comparison as one at equal sample budget. The paper partly does this.

8. **Simulated perception is idealized in the dimensions that matter for transfer.**
   - Ranges are exact ray casts with no range noise or beam dropout (Section 2.3.1). Pose noise is 0.03 m and 0.2°. The target's hull is a clean polygon.
   - The bench replays in Section 5.1 show that the real logs carry a phantom moving track in 42 % of decisions, which the simulator never produces.
   - "Driven by onboard perception" is true of the pipeline, not of its error characteristics. The transfer claim rests entirely on the field trials. Until they are in, the sim-to-field contribution (contribution 5) is a design, not a result.

**Minor points.**
- **γ = 0.951 per decision** gives an effective horizon of about 10 s. Engagement starts at TCPA ≤ 25 s, so the policy's value horizon is shorter than the encounter. Discuss this, or show that it does not matter (the being-overtaken and crossing cases are the long ones).
- **Truncation at 180 steps:** the learner bootstraps the value of the final state. Say how Stable-Baselines3 is told the episode was truncated rather than terminated, since its handling differs between learners.
- **The 67 replaced test episodes** (Section 3.4.1) failed a feasibility check run with perfect knowledge. Report the success of each method on the 67 removed episodes, or at least state that the replacement does not depend on any policy.
- **Recurrent PPO seed 1 (0.638)** is an outlier. Say whether it failed to train, rather than leaving it in the mean without comment.
- **Encounter features include the previous action** (Eq. 24), which also enters the scene encoder (Section 3.1). Say whether it is used twice or split.
- **The network gating by the presence bit** is described in words only. Give its form, for reproducibility.
- **Data and code availability** is a placeholder. The feasibility library, the scenario seeds and the checkpoints are needed to reproduce the evaluation.
- **"Learner comparisons are sensitive to hyperparameters"** (Section 1.2.3): the paper applies library defaults except for Table 6. State that no learner-specific tuning was done for SAC, TQC or recurrent PPO.

**Recommendation: major revision.** The evaluation design is a strength, and the paper avoids most overclaiming. Before acceptance:
- clarify what the learned policy contributes beyond the supplied encounter features, by an ablation or by reworded contributions;
- lead with learner means rather than the best seed;
- analyze the speed-change weakness;
- complete the field results.

---

## Part B. Claim check

**Verdicts:**
- **S**: supported.
- **O**: overstated.
- **U**: unsupported, or contradicted by the results files.

**Sources:**
- *Recomputed* means recomputed here from the episode files.
- *Spot-checked* means the figure was compared with the results file but not regenerated.
- *Not recomputed* names the source that would settle it.

### B1. Rule-condition rates in the results files (context for B3 and B5)

`tools/diagnostics/colregs_compliance.py` applies track-based rule conditions to every target encounter of the test set. Its outputs are the `compliance.csv` files in `results/test_set/v4/`: 895 encounters per run. Its conditions are close to those of Section 3.4.3:
- the side of the first lateral departure of 0.5 m;
- the passing side at the CPA;
- crossing ahead;
- course and speed held within 1.0 m and 0.15 m/s when being overtaken.

These thresholds are looser than the 0.15 m and 0.15 m/s used for Figure 6f.

| Run | All encounters | Rule 14 (head-on) | Rules 15–16 (crossing from starboard) | Crossing from port | Rule 13 (overtaking) | Rule 17 (being overtaken) | Non-compliant head-on |
|---|---|---|---|---|---|---|---|
| Deployed (SAC seed 0) | 0.40 | 0.42 | 0.34 | 0.48 | 0.45 | 0.10 | 0.65 |
| SAC seed 1 | 0.47 | 0.77 | 0.48 | 0.43 | 0.50 | 0.14 | 0.39 |
| SAC seed 2 | 0.46 | 0.47 | 0.28 | 0.59 | 0.56 | 0.16 | 0.71 |
| TQC seed 0 | 0.43 | 0.70 | 0.32 | 0.47 | 0.43 | 0.05 | 0.56 |
| Encounter-specific VO | 0.42 | 0.58 | 0.27 | 0.37 | 0.09 | 0.81 | 0.64 |

Each rate includes "no collision", so it is bounded above by the success in that class.

**Head-on passing side:**
- In the 177 head-on encounters with a compliant target, the deployed policy passes starboard to starboard in 71 (0.40).
- Its first lateral departure is to port in 91 of them.
- SAC seed 1 passes starboard to starboard in 27 and TQC seed 0 in 26.
- The deployed seed has the most starboard-to-starboard passes of the learner runs checked. It was chosen by goal rate − 2 × collision rate, which does not look at the passing side.

**Being overtaken:** the deployed policy departs more than 1.0 m laterally before the target closes to d_req in 46 of 140 encounters.

The paper does not report these rates; the decision of 2026-10-08 was to show COLREGs-aware behavior by snapshots. They are listed here because several claims below imply typical behavior, and a reviewer who asks will be owed these figures.

### B2. Abstract (not yet written)

The draft has no abstract. The claims it should and should not make:

| Claim the abstract may make | Verdict if made | Wording that the evidence supports |
|---|---|---|
| "0.865 success on a held-out test set" | O | "0.865 on a 1,000-episode test set (three-seed SAC mean 0.846), which also chose the deployed learner family" |
| "outperforms classical methods" | S, if paired | "succeeds more often than an LOS-DWA and an encounter-specific VO comparator on the same episodes (exact McNemar, p < 10⁻⁸)"; true for the SAC mean too (0.846 against 0.770 and 0.675) |
| "COLREGs-compliant" | U | Never use it; keep "COLREGs-aware, shown by encounter snapshots" |
| "behaves according to the COLREGs in confined water" | U | See B1. At most: "learns encounter responses shaped by a COLREGs reward; selected episodes show rule-consistent passes" |
| "validated in narrow channels" | U | "in channels of 7–10 m nominal width" |
| "a safety layer halves collisions" | O | "a runtime safety layer lowers own-vessel collisions from 135 to 70, at the cost of 52 stopped episodes and 9 target strikes on the stopped vessel" |
| "deployed on a real vessel" | pending | Only once Section 5.4 has results |

### B3. Contributions (Section 1.3)

| # | Claim | Evidence | Verdict | Proposed wording |
|---|---|---|---|---|
| C1 | "the classifier supplies the encounter class and the policy learns the response" | Eq. (24) supplies σ (turn sense), A, Scoast, areq, ρ, iext | O | "the encounter module supplies the class, the required turn sense and the feasibility tests, and the policy learns how and when to execute the response together with path following and obstacle avoidance" |
| C1 | "reward shaping is not treated as a safety guarantee" | Sections 2.3.3, 6.2 | S | — |
| C2 | "A room test and a stopping test relate the available space to course alteration, holding astern, or speed reduction, and reference widths state … where each open-water maneuver stops fitting" | Section 2.2.4 (design reasoning). Test channels have nominal widths of 6.85–10.58 m (median 8.74 m; recomputed), so no tested channel goes below the head-on (3.80 m) or overtaking (4.26 m) widths | S, as a design; untested | Add "as design reasoning, not tested by a width sweep" to the contribution sentence, as Section 2.2.4 already says |
| C3 | Deployed SAC policy benchmarked against PPO, recurrent PPO and TQC (three seeds each) and two classical methods, "all with the same perception" | Tables 8–9; recomputed: every success, collision and McNemar figure matches | S | — |
| C3 | (implied) the deployed learner is the best | SAC and TQC not ranked (Welch t = 1.2, 3 v 3); the text says so | S | — |
| C4 | The evaluation design separates task completion, safety and robustness to target behavior | Tables 7–9 | S | — |
| C5 | Physical encounter trials | Section 5 is a design; 5.4 is a placeholder | pending | Keep the contribution; the conclusion must not restate it until 5.4 exists |

### B4. Results (Section 4)

| Section | Claim | Source | Verdict |
|---|---|---|---|
| 4 | SAC mean 0.846 > TQC 0.830, so SAC is deployed; seed 0 has the best validation score (+0.411) | Recomputed 0.846 / 0.830. Validation score not recomputed (training validation logs) | S |
| 4.1 | Deployed 0.865, SAC mean 0.846 (0.827–0.865) | Recomputed | S |
| 4.1 | Coupled: 0.167 obstacle and 0.077 target collisions for the deployed policy | Recomputed 56/336 and 26/336 | S |
| 4.1 | Decoupled basin and channel differ by at most 0.03 for every method except the VO (SAC 0.905 / 0.893; LOS-DWA 0.880 / 0.854; VO 0.800 / 0.729) | Recomputed for three-seed means: SAC 0.012, TQC 0.010, PPO 0.004, recurrent PPO 0.027, LOS-DWA 0.026. Single seeds reach 0.073 (PPO s1) and 0.078 (recurrent PPO s2) | S, for means; say "for the three-seed means" |
| 4.1 | McNemar against LOS-DWA: 176/81 (p = 3.0 × 10⁻⁹); decoupled 75/35 (1.7 × 10⁻⁴); coupled 101/46 (6.7 × 10⁻⁶) | Recomputed exactly | S |
| 4.1 | McNemar against the VO: 249/59 (6.3 × 10⁻²⁹); 133/29 (4.1 × 10⁻¹⁷); 116/30 (3.9 × 10⁻¹³) | Recomputed exactly | S |
| 4.1 | Mean speed SAC 0.749, LOS-DWA 0.495 m/s; rudder saturation 0.050 … 0.279 | `paper_table.md`, spot-checked | S |
| 4.1 | Every off-policy seed > every on-policy seed (0.815 against 0.757) | Recomputed; complete separation of 6 v 6, permutation p ≈ 0.002 | S |
| 4.1 | Target collisions and domain intrusions "roughly double" from off- to on-policy | Target collisions 0.063 / 0.067 against 0.154 / 0.184 (2.3–2.9×); intrusions 0.112 / 0.125 against 0.239 / 0.251 (about 2×) | S; "more than double" for target collisions would be exact |
| 4.1 | Final models: SAC 0.841, TQC 0.830 | Recomputed | S |
| 4.1 | By type, deployed: head-on 0.914, port crossing 0.735, starboard crossing 0.778, overtaking 0.877, being overtaken 0.943 | Recomputed 222/243, 122/166, 105/135, 185/211, 132/140 | S |
| 4.1 | Coupled port crossing 19/51 (16 target, 15 obstacle collisions); SAC 0.490 (0.37–0.67) | Recomputed (plus 1 boundary collision) | S |
| 4.1 | Crossings are the weakest type for every learner and for LOS-DWA (SAC 0.741 / 0.743; LOS-DWA 0.699 / 0.630) | Recomputed for all four learners and LOS-DWA | S |
| 4.2 | The six panels pass the track-based rule conditions | Selection, stated as such | S, as stated. **O by implication** wherever it is read as typical (B1) |
| 4.2 | "The small room it then gives … appears in each of the 29 successful being-overtaken episodes with a CPA of 1.2–4.5 m" | Not recomputed (trajectories). B1 shows lateral departures above 1.0 m in 46 of 140 being-overtaken encounters | Check: "small room" may understate it |
| 4.3 | Table 9, every cell | Recomputed (deployed, LOS-DWA, VO by episode; learners as three-seed means) | S |
| 4.3 | Reactive targets leave the deployed policy "essentially unchanged" (0.941 against 0.922) | Recomputed | S |
| 4.3 | Non-compliant head-on: 60/66, five of the rest target collisions | Recomputed (5 target, 1 obstacle) | S |
| 4.3 | The speed change lowers the deployed policy more than the classical comparators; 35 obstacle, 16 target, 6 boundary collisions | Recomputed: 0.808 → 0.620 (z = 3.6) against LOS-DWA 0.564 → 0.553 and VO 0.455 → 0.427 | S |
| 4.4 | Table 10, every cell, and the paired transitions (39 / 32 / 3 / 61; 829 / 20 / 9 / 6 / 1) | Recomputed from `ts4_final_e1_c*` | S |
| 4.4 | Validation set: 53 → 24 collisions, 217 → 222 goals, 23 stops, 13.5 % and 4.6 % of decisions | Not recomputed (safety-layer validation runs) | — |
| 2.3.6 | Reward audit: 9.16 / 2.70, 3.32 / 1.82, 0.63 / 0.20; −24.7; 0.47 of 12.5; 2.34 / 2.06; 1.45 / 1.37; coupled 97.3 %, 2.44 against 2.35; decoupled 43.5 %; returns +26.2 / −361.1 | `reward_scale_audit.md`, spot-checked (2.346, 2.444, 1.452, 1.373, 0.470, −361.11 match) | S |
| 2.3.6 | Scripted 30° crossing turn: return 61 higher | Not recomputed | — |
| 3.1 | Every SAC and TQC run reaches its best validation score at 2.8 × 10⁶ or later | Not recomputed (validation logs). The claims file gives 3.0 M for SAC and TQC seed 0 | — |
| 3.4.1 | 108 coupled episodes on L1–L3; 166 port and 135 starboard crossings; 67 replaced | Recomputed 54 + 27 + 27 and 166 / 135; the 67 not recomputed | S |
| 3.4.1 | The test set "has 1,000 held-out episodes and is run once per policy" | Held out from training and checkpoint selection. But it chose the deployed family (stated), it was used in safety-layer development (stated), and its README records that test set v4 "overlaps earlier v2/v3 development exposure, so it is not wholly unseen" (`results/safety_dev/testset_v4_main/README.md`) | **O.** "1,000 episodes from seed ranges disjoint from training and validation, run once per final policy; earlier versions of the set were used while the formulation and the safety layer were developed (Section 6.2)" |

### B5. Discussion (Section 6.1) and conclusions

| Claim | Verdict | Reason | Proposed wording |
|---|---|---|---|
| "The deployed policy completes the task with encounter-consistent behavior in most test episodes" | **U** | Completion in most episodes is supported (0.865). "Encounter-consistent behavior in most test episodes" is not measured in the paper, and the repository's own evaluator gives 0.40 of encounters meeting the rule conditions, with starboard-to-starboard passes in 0.40 of head-on encounters (B1) | "The deployed policy completes 0.865 of the test episodes; its limit lies where the encounter and the static obstacles meet." Drop "with encounter-consistent behavior in most test episodes" |
| "basin and channel encounters differ in success by at most 0.03 … so the channel itself is not the difficulty" | O | The channels are 6.85–10.58 m nominal (B3, C2) | "… so channels of the tested widths (about 7–10 m) are not the difficulty; narrower channels were not tested (Section 6.2)" |
| "the encounter episodes of Figure 6 … meet the track-based rule conditions" | S | Stated as a selection | Keep "a selection rather than a sample" |
| "obstacle collisions become the main failure (0.167 of the 336, against 0.077 target collisions)", "19 of 51", "0.620" | S | Recomputed | — |
| "When the panels take the room an avoiding turn needs, the vessel's slow yaw response and long stopping distance leave few feasible maneuvers" | O (interpretation) | Plausible. But the feasibility check found a solution for every test episode (Section 3.4.1), so the maneuvers exist; the policy does not find them | "… leave few feasible maneuvers, which the policy finds less often than in the decoupled episodes" |
| "The runtime safety layer lowers own-vessel collisions from 135 to 70 while goals stay at 865–868, removing about half of the collisions without the policy's success depending on it" | O | The figures are right. But "removing" omits the 52 stops and 9 target strikes, and "without the policy's success depending on it" is unclear | "… lowers own-vessel collisions from 135 to 70, with 52 episodes ending stopped and 9 target strikes on the stopped vessel, while goals stay at 865–868" |
| "succeeds more often than both classical comparators and avoids the target better … the off-policy learners lead the on-policy ones" | S | Recomputed | — |
| "SAC and TQC are not ranked, because their seed ranges overlap" | S | — | — |
| Section 6.1, field answer | pending | — | — |
| Section 7, conclusion | placeholder | The brief in the placeholder ("no claim that a table or figure does not support") is the right rule. Apply B2–B5 to it | — |

### B6. Limitations (Section 6.2): complete?

Covered:
- model scale;
- the speed band of the identification;
- calm water and a single target;
- the stand-on scope;
- untested widths;
- the nominal perception noise;
- test-set selection;
- constant-velocity field targets;
- three seeds;
- the training budget;
- the safety layer's status;
- the VO interpretation;
- the convention not measured;
- the supplied rule regime;
- ground-truth rewards;
- feasibility with perfect knowledge.

Missing, by what the results files show:
- the passing-side and hold rates of B1, if the user decides to report them (Part C);
- the earlier exposure of test-set versions during development (B4, 3.4.1);
- the drop under a single speed change, which is reported in Section 4.3 but not named as a limitation.

---

## Part C. Action list

Costs use `results/baseline_v3/compute_budget.md`:
- about 46 h to train one SAC seed to 3.0 M and 57 h for one TQC seed;
- about 0.9 h of evaluation per policy for the full post-training set;
- 9 min per policy for one pass of the test set.

Nothing here has been changed in the paper. No block is written until the user has read this review.

### C1. Fix in the text now (no new run, no decision needed)

1. **Section 6.1, first sentence (B5, unsupported).** Drop "with encounter-consistent behavior in most test episodes"; keep the completion figure and the limit.
2. **"The channel itself is not the difficulty"** (Sections 4.1 and 6.1): add "at the tested widths (nominal 7–10 m)", and say "for the three-seed means" for the 0.03 bound.
3. **Contribution 1:** state that the encounter module supplies the class, the required turn sense and the feasibility tests, and that the policy learns the execution (B3).
4. **Contribution 2:** add "as design reasoning, not tested by a width sweep", the wording already used in Section 2.2.4.
5. **"Held-out" test set** (Section 3.4.1): use the wording of B4. In Section 6.2, add one clause that earlier versions of the set were evaluated while the formulation and the safety layer were developed.
6. **Safety-layer sentence of Section 6.1:** put the 52 stops and 9 target strikes beside "135 to 70" (B5).
7. **Table 3, head-on, narrow channel:** "pass port to port; alter to starboard where the room allows" instead of "satisfies the head-on rule without alteration" (Reviewer 1, point 3).
8. **Section 4.1, the 0.865:** add one clause that the classical comparisons also hold for the SAC mean (0.846 against 0.770 and 0.675), so that the result does not rest on the best seed (Reviewer 2, point 3).
9. **Section 4.1:** "more than double" for the target collisions (B4).
10. **Section 6.2:** name the single-speed-change drop (0.808 to 0.620, against no change for the comparators) as a limitation of the learned policy, not only a result.
11. **Section 6.1 interpretation sentence:** "… leave few feasible maneuvers, which the policy finds less often …" (B5). The feasibility check shows that the maneuvers exist.
12. **Table 1, rudder rate limit:** label the 2,985 °/s as the fitted bound, with the 20 °/s of the bridge as the effective limit, or drop the row (Reviewer 1, point 4).
13. **Reproducibility sentences** (Section 3.1, about one line each; Reviewer 2, minor points):
    - how Stable-Baselines3 is told of the truncation at 180 steps;
    - the form of the presence-bit gate;
    - that the previous action enters the scene encoder only;
    - that no learner-specific tuning was done beyond Table 6;
    - that the reward weights were frozen before the baseline runs (if true, as the formulation-freeze sentence of Section 2 implies).
14. **One sentence on why no MPC comparator** (Section 3.3): for example, the shared perception interface and the 2 Hz budget (Reviewer 1, point 8).
15. **Recurrent PPO seed 1 (0.638):** one clause on whether it trained normally.
16. **Abstract (to write):** follow B2. It should contain no "compliant", no "narrow channels" without the widths, the SAC mean beside the 0.865, and the safety layer's cost beside its gain.

Page cost of C1: about +0.2 page, offset by shortening Sections 6.1 and 6.2.

### C2. Decisions for the user

1. **Rule-condition rates (B1).**
   - The decision of 2026-10-08 stands: no per-rule compliance table. But the repository's own evaluator gives:
     - 0.40 of the deployed policy's encounters meeting the track-based conditions;
     - starboard-to-starboard passes in 71 of its 177 head-on encounters, with the first departure to port in 91;
     - lateral departures above 1.0 m in 46 of 140 being-overtaken encounters.
   - The deployed seed is the worst of the learner runs checked on head-on passing side (SAC seed 1: 27; TQC seed 0: 26).
   - Options:
     - (a) keep snapshots only, and remove every sentence that implies typical behavior (C1, item 1 does this for the main one);
     - (b) add one sentence with the aggregate rate and the head-on passing-side rate for the deployed policy and the comparators, as a limitation;
     - (c) keep the snapshots and add the passing-side rate only, since it is the condition the reward charges directly (Eq. 34a).
   - **A reviewer would still object to (a):** six chosen panels for a COLREGs-aware claim is the first thing a COLREGs reviewer questions (Reviewer 1, point 6). The figures above are what an honest answer to that question would be.
   - **Field trials:** the deployed policy is fixed by the rule of 2026-10-25. The head-on field scenarios should be expected to show starboard-to-starboard passes in a sizable share of runs. Decide whether the pre-registered analysis definitions ([PENDING] in Section 5.2) record the passing side, so that the field result is not a surprise.
2. **The basis of the crossing convention (Reviewer 1, point 2).**
   - Rule 9 is kept, by the decision of 2026-12-10. The question is only the justification: Rule 9(b) protects a vessel that can navigate safely only within the channel, and the target here is a small vessel of the same class.
   - Option: keep the convention, but state it as the survey vessel's operating policy that its rule interpretation then motivates, and not as following from Rule 9(b) between two small vessels.
   - A COLREGs reviewer will raise this whichever wording is chosen; the rewording makes the answer short.
3. **A narrow-channel test cell (Reviewer 1, point 1).**
   - No test channel goes below the head-on (3.80 m) or overtaking (4.26 m) reference widths. Nominal widths are 6.85–10.58 m; the narrowest sections are at least about 4.9 m.
   - Options:
     - (a) reword only (C1, items 2 and 4);
     - (b) evaluate the fixed policies, without retraining, on a new cell of channel episodes at nominal widths of 3.5–6 m, inside the training range.
   - Cost of (b): generating and checking the cell (feasibility check included) is about 1–2 h. Evaluation is about 2–3 min per policy per 100 episodes: under 1 h for the 12 learner runs and two comparators.
   - Page cost of (b): one table row or a sentence.
   - It would be reported as a separate cell, not a change to the test set.
   - A reviewer would still note that the cell was added after the test set was fixed. State that it was.
4. **The encounter-feature ablation (Reviewer 2, point 1).**
   - The decision is: only if reviewers ask. Reviewer 2 asks for it as a major point, and the rewording of contribution 1 (C1, item 3) is the minimum answer.
   - Cost if requested: 46 h per SAC seed; 138 h for three seeds, sequential on this machine, plus 3 h of evaluation.
   - One seed (46 h) would answer "how much is learned" only weakly, because the SAC seed spread is 0.827–0.865.
5. **Where the 0.865 leads (Reviewer 2, point 3).** Keep the deployed policy first in the tables, which is consistent with the deployment framing, but add the mean comparison (C1, item 8). Alternatively, lead Section 4.1 with the SAC mean. This is a framing choice.
6. **Survey framing against path accuracy (Reviewer 1, point 5).**
   - In successful episodes without an encounter (no target or null, which still have panels), the deployed policy's median RMS cross-track error is 1.74 m. For comparison: the other SAC seeds 1.35–1.41 m, LOS-DWA 0.71 m, VO 0.49 m (recomputed from `rms_cte`).
   - Options:
     - (a) soften the survey motivation in Section 1.1 to transit along a survey leg;
     - (b) report this figure and explain it by speed (0.75 m/s against 0.56 m/s) and obstacle offsets.
   - A hydrography reviewer will raise it under either option.

### C3. Needs a new run or analysis (with cost)

| Item | What | Cost | Needed for |
|---|---|---|---|
| R1 | Narrow-channel cell (C2, decision 3, option b) | ~1–2 h build, <1 h evaluation | Reviewer 1, point 1 |
| R2 | Speed-change analysis from the saved trajectories (`trajectories_off.npz`): time of the change relative to the CPA, and whether failures follow a commitment made before it | ~2–3 h analysis, no simulation | Reviewer 2, point 5; one or two sentences in Section 4.3 |
| R3 | Maneuvering check at 6 RPM: a turning circle and zig-zag in simulation against the field data | minutes in simulation; the field side comes from the trials (calibration session) | Reviewer 1, point 4; Section 5 |
| R4 | The 67 replaced episodes: run the deployed policy and the comparators on them (`replacement_candidates.csv` holds the replacements; the removed definitions are in the v4 build) | ~10 min | Reviewer 2, minor point; answer only if asked |
| R5 | Encounter-feature ablation (C2, decision 4) | 46–138 h of training | Only if a reviewer asks |
| R6 | A second held-out set for the family choice (Section 6.3) | ~1,000 episodes × 14 policies ≈ 2.5 h of evaluation after building the set | Answers Reviewer 2, point 2. Possible now, but the deployed policy is already fixed. Answer only if asked |
| R7 | Validation learning curves (`fig_b_learning_curves`, draft exists) | no run; about 1/3 page | Reviewer 2, point 7. Uses page budget, so only if asked |

### C4. Answer only if a reviewer raises it

- **Seed-variance intervals:** Table 8 already reports seed ranges, not pooled intervals. Say so.
- **Reward-weight sensitivity:** the reward check of Section 2.3.6 and the audit are the evidence. A sweep is out of budget.
- **The γ horizon against the 25 s engagement:** the encounter features carry the engagement state, so the policy does not need to see the CPA within its horizon. The held features stand in for the long horizon.
- **Domain abeam semi-axis b = 1.25 m, the 0.65 m wall clearance and the 0.15 m hull margin:** model-scale choices. Close the [CITE] and [CHECK] markers first.
- **Rule 8 and 20° as readily apparent:** the evaluator uses the same threshold. It is a scale choice.
- **Near-miss encounters that never engage** (DCPA ≥ 1.5 dreq): every test encounter is drawn with DCPA < dreq (`colregs_compliance.py`, docstring), so none falls outside engagement by construction.
- **Reactive target with open-water roles against the own ship's convention:** intended as a stress case. Say so.
- **The VO's weakness:** this study's interpretation, tuned on the 120 decoupled validation episodes, with the coordinate-descent result reported. A reference implementation is future work.
- **Target strikes on the stopped vessel and the braking convention:** stated in Section 4.4.
- **The bridge draws the target's hull:** stated in Section 5.3.

### C5. Decisions already made that a reviewer would still object to (each said once)

- **No per-rule compliance table:** see C2, decision 1. The objection is likely, and the answer the files give is weak.
- **No appendices or supplementary material:** reviewers of an RL paper usually expect the full hyperparameter and parameter tables. Table 6 covers most of them, so the objection is minor.
- **E1 only:** no objection expected, as long as Section 4.4 keeps its "not fully held out" sentence.
- **Rule 9 kept:** see C2, decision 2. The objection is to the Rule 9(b) basis, not to keeping the rule.
- **No caveat on how the field suite was picked:** no reviewer can see that selection from the text. No objection is expected, and none is raised here.
- **The ablation only if asked:** Reviewer 2 asks. Expect it in the first round.
- **40 pages:** at 39 pages before Section 5.4 and the conclusion, any of R1, R2 or R7 needs offsetting cuts.

---

## Summary

- **Reviewer 1 (marine control, COLREGs): major revision.** The confined-water claims are not tested at confining widths. The crossing convention rests on Rule 9(b) between two small vessels. The vessel model is used below its identification speed. COLREGs-aware behavior is shown by six chosen episodes only.
- **Reviewer 2 (RL, evaluation): major revision.** It is unclear how much of the response is learned rather than supplied by the encounter features (no ablation). The headline figure is the best of three seeds, on a test set that also chose the learner family. A single target speed change costs the deployed policy 0.19 of coupled success while the comparators lose almost nothing.

**The three weakest points:**
1. **Rule-consistent behavior is not representative of the snapshots.** By the repository's own track-based evaluator, the deployed policy meets the rule conditions in 0.40 of encounters. It passes starboard to starboard in 71 of 177 head-on encounters, the most of the learner runs checked. Section 6.1's "encounter-consistent behavior in most test episodes" is contradicted by these files.
2. **The narrow-channel framework is untested.** Test channels have nominal widths of 6.85–10.58 m, so no tested width goes below the head-on or overtaking reference widths. "The channel itself is not the difficulty" holds only for 7–10 m channels.
3. **The learned contribution and the headline figure.**
   - The encounter module supplies class, turn sense, feasibility and the action still required.
   - The 0.865 is the best SAC seed, on a set that chose the family and whose earlier versions were seen in development.
   - No ablation separates the learned part.

**Unsupported claim found:** Section 6.1, "completes the task with encounter-consistent behavior in most test episodes" (B5). Overstated, with proposed wording in Part B:
- "held-out test set" (3.4.1);
- "the channel itself is not the difficulty" (6.1);
- contribution 1's "the policy learns the response";
- the safety layer "removing about half of the collisions" without the stops;
- the interpretation sentence on feasible maneuvers.

Every recomputed headline number in Tables 8–10 and in Sections 4.1–4.4 matches the results files.

---

## Part D. Decisions of the user (2026-12-23) and prepared answers

### Decisions

1. **Rule-condition rates: snapshots kept.**
   - Every case of the test set cannot be shown. COLREGs-aware behavior is shown by the encounter snapshots of Section 4.2, discussed in Section 6.
   - In the field, the trajectories are compared directly with their simulated twins (Section 5.2), as in Paper 2.
   - No rate is added to the paper. The rates of B1 stay in this file for the reply to reviewers.
2. **Head-on, crossing and narrow-channel claims reduced** to what the evidence supports: block Y (PAPER3_PROMPTS.md), with the C1 fixes that need no decision.
3. **Encounter-feature ablation left out:** the paper is at its length limit. The prepared answer is below.

Not taken up from Part C:
- the narrow-channel test cell (decision 2, option b);
- the speed-change analysis (R2);
- the MPC sentence;
- the reproducibility sentences.

For the reproducibility sentences, Section 3.1 already states that the previous action goes to the scene encoder only, and Section 2 that the formulation was frozen before training. The [66] citation fix (the reference session's finding 10) waits until the full text of Peng et al. (2018) is checked.

### Prepared answer: the encounter-feature ablation

If a reviewer asks how much of the behavior is learned when the encounter features are given:

1. **The features are part of the formulation, not a shortcut around it.**
   - The observation reports the same encounter judgment that the COLREGs reward scores (Section 2.3.2), so the policy is never scored on a role it was not shown.
   - Hiding the features while keeping the reward would train against reward terms whose variables the policy cannot observe. That is a different, mismatched formulation rather than a measure of what this one learns.
2. **The supplied regime does not solve the task.**
   - The encounter-specific VO reads the same encounter assessment, with the same class, turn sense, feasibility tests and convention (Section 3.3). It succeeds in 0.675 of the test episodes against 0.846 for the SAC mean.
   - PPO and recurrent PPO receive the same features and reach 0.750 and 0.717.
   - What separates the methods is therefore the execution: timing, the size of the alteration and of the speed change, and the trade against path following, static obstacles and the boundary.
3. **The supplied part is stated.**
   - Section 6.2 says that "the classifier supplies the rule regime, so rule-related behavior is partly supplied rather than learned".
   - Contribution 1 (block Y) says that the module supplies the class, turn sense and feasibility tests, and that the policy learns how and when to act on them.
   - Section 6.3 lists the ablation as future work.
4. **Cost.** One SAC seed takes about 46 h to train to 3.0 × 10⁶ steps. A three-seed ablation takes about 138 h, and its result would have to be compared within the SAC seed spread (0.827–0.865).
   - If the reviewer insists, the ablation is feasible for the revision: three seeds and one evaluation pass of the test set.
   - It would be reported in the response and in one sentence of Section 4.1. It adds no table.

### Prepared answer: rule-condition rates

If a reviewer asks for rates rather than snapshots:

1. **The paper's position.**
   - The paper shows COLREGs-aware behavior through encounter snapshots and claims no compliance (Sections 1.3 and 2.2.1). Snapshots are how the previous study reported behavior, with the field trajectories set beside their simulated twins.
   - Rule conditions judged on the track depend on thresholds the evaluator sets (lateral departure, passing distance, hold tolerances). An automatic evaluation encodes the evaluator's interpretation [8].
2. **If the reviewer insists.**
   - The figures of B1 are the honest answer: 0.40 of encounters meet all conditions, and head-on encounters pass port to port in 106 of 177.
   - These should then go in as one sentence in Section 4.2, with the comparators' rates beside them, and as a limitation. Not as a per-rule table.
   - Do not give rates for the deployed policy alone: on head-on passing side, it is the weakest of the learner runs checked.
