# Chapters 3 to 6: values and passages to decide (24 Dec 2026)

**Decided and applied on 27 December 2026 (AW29, AW30).** Part A: all cut, and A9 in full, without the three items
proposed to stay. Part B: applied. Part C1: reasons added. Part C2: each value is a symbol in a table, or is not mentioned.
The sensor and its noise are two rows of Table 3.1 (AW31). The lists below are the proposals as they were made.

The clear cases are already in as tracked changes
(AW18 in `WORD_MASTER_LOG.md`: 77 values in 36 paragraphs). A short answer is enough, such as
"A all, B all but B4, C1 keep".

## A. Passages to cut or move

Measure of detail: the published Paper 2. Results, limitations and what is needed to repeat the method stay.

| No. | Section | What would go | Why |
|---|---|---|---|
| A1 | 3.1 | The 78.5 m ship at 7.7 kn and the scale factor of 50. Keep the Froude number and "every result is stated at model scale" | An illustration that no later argument uses; it also needs a reference not yet found |
| A2 | 3.6, 6.1.3 | The 443 of 1,085 stale frames in 3.6. Keep "training used no staleness" and the account in 6.1.3 | Told twice |
| A3 | 3.8 | Library version numbers; how the PPO settings were reached during development. Keep that no setting was tuned per learner | Versions go to Appendix J, history is documentation |
| A4 | 3.10, 3.11 | The configuration and test-set digests; seed ranges; the contents of the 82-manoeuvre library | Identifiers and recipes; Appendices D and E hold them |
| A5 | 3.11 | Comparator settings (9 m, 56 candidates, 16 s, 20 s and so on). Keep what each method is, its inputs and how it was tuned | Table F.2 onwards holds them |
| A6 | 4.2 | The beam-spacing comparison with Paper 2 (1.205°, 225 beams, 2.4 times). Keep "uses the sensor's true beam spacing" | A correction to an earlier implementation, not part of this method |
| A7 | 5.2 | The 10⁻¹² guard on the relative speed. Say "for equal velocities" instead | A programming detail |
| A8 | 5.9.3 | The count of 112 continuations. Keep the four kinds | The kinds explain the test, the count does not |
| A9 | 5.10 | Test-set versions 1 to 3 and the v1 results; the first velocity-obstacle comparator; the name baseline-v4.3; the disk-full interruption. Keep the 67 replaced episodes, the variant that was not adopted, and the collapse of recurrent PPO seed 1 | Version history. The three kept items affect how the results are read |
| A10 | 6.1.1 | Which laptop was used when; the dates of the two links. Keep one description of the link in use, and the 15-30 % scan loss as the reason for the relay | A log, not a method |
| A11 | 6.1.3 | The two pose-line layouts and the February replay figures. Keep the convention in use and the comparison of the two pose sources | Appendix H |
| A12 | 6.1.5, 6.1.6 | The cache figures (0.55 s, 32 of 49, 203 to 51 ms); the contents of the five log files; the count of 53,058 lines | Appendix H; the text needs only that the table is precomputed and that every decision can be reconstructed |
| A13 | 6.1.7 | Dates and per-laptop figures that Tables 6.2 and 6.3 already give | Repeats the tables |
| A14 | 6.1.7 | The labels C-15 and T-14 | Planning labels with no meaning for a reader |
| A15 | Tables 4.2-4.4, 6.1-6.3 | The "Source: ...md" notes | Working notes. **Done 2026-12-27 (AW28)** |

## B. Values with a table row but no symbol

With a symbol, or a pointer to the table, the number can leave the text.

| No. | Value | Where repeated | Proposal |
|---|---|---|---|
| B1 | Rudder limit 40° | 3.1, 3.11, 4.1, Eq. 3.8 | Symbol $\delta_{max}$, as in Paper 3 |
| B2 | Hull margin 0.15 m | 3.6, 4.2, 4.6, 5.9 | New symbol, in Table 3.1, the same in Paper 3 |
| B3 | Episode cap 180 decisions (90 s) | 3.6, 4.6 | Symbol $T_{ep}$, as in Paper 3 |
| B4 | Goal distances 0.5, 1.25 and 1.60 m | 3.6, 4.6 | Pointer to Table 3.1 |
| B5 | Bridge limiter 20°/s | 3.2, 3.3, 6.1.4 | Give it once, in Table 3.1 |
| B6 | Curriculum percentages and widths | 3.5, 3.9 | Pointer to Table 3.4 |
| B7 | Learner settings | 3.8, 3.10 | Pointer to Table 3.3 |
| B8 | Class bands and hysteresis | 5.2 | Pointer to Table 5.1; keep the angles that come from the rules |
| B9 | Deadbands and scales of the COLREGs terms | 5.6 | Pointer to Table 5.2 |
| B10 | Ranges, gaps, grid and search size of the safety layer | 5.9.2 | Pointer to Table F.1 |

These have **no table row** yet. Proposal: one small table in Chapter 3 for the sensor and its noise
(720 beams, 0.5°, 1 to 16 m, position 0.8625 m, the noise levels; symbol $R_{max}$ for 16 m, as in Paper 3),
and one row each for the workspace limits, the channel offset and width ratio, and the tracker constants.
The safe width $w_s$ goes into Table 4.1.

## C. Values whose reason is not in the text

**C1. A reason is on record and could be added in a few words:**

| Value | Reason on record |
|---|---|
| $b$ = 1.25 m | LiDAR dead zone (1.0 m) plus half the beam: a smaller domain would lie where the sensor is blind |
| Boundary penalty from 0.35 m | Must start nearer the wall than the clearance the room test accepts, so a permitted manoeuvre is not penalised |
| $\kappa_{eng}$ = 1.5 | The encounter engages before the required distance is broken |
| TCPA limit 40 s in the observation | Nothing beyond engagement at 25 s can be acted on, so a longer range wastes the feature |
| Action horizon 15 s (Rule 8 term) | A 30° alteration needs about 12 to 13 s to open 2.5 m at the cruise speed, plus a margin |
| Collision reward -300 | A collision stays worse than an encounter handled against the rules throughout |
| Head-on band ±10° | At ±5° a small heading error changes the class |
| Tracker gate 0.70 m; 2 hits | The distance a target at 2.5 $U_{ref}$ covers in one decision; the fewest hits that give a velocity |
| Rudder smoothness scale 0.25 | The largest change per decision under the bridge's 20°/s limiter |
| Pose noise 0.03 m | The rounding of the pose to 0.1 m; the other noise levels are nominal |

**C2. No reason found** in the thesis, the papers, `src/` or `planning/` so far. Proposal: call them design choices, or
assumed values, in one sentence per table, unless a reason is remembered:

- Encounter: $T_{eng}$ 25 s, $\kappa_{rel}$ 2.5, $N_{clr}$ 6, $T_{ext}$ 5 s, and the risk-index lengths 4 m and 5 m.
- Reward: obstacle decay 0.6 m and limit 2.0 m; the mixes 0.7/0.3 and 0.25/0.75; the speed band 1.2 to 1.7 $U_{ref}$; throttle
  scale 0.30; the in-group COLREGs weights (0.55 to 0.40); the reduced speed reference 0.4 $U_{ref}$.
- Observation: the sector layout (that it is finer ahead is explained, the widths are not); goal distances.
- Training: channel offset 0.12 and 0.15; episode shares; the stage steps and the 25 % and 45 % coupled shares.
- Test set: the clearance of 0.2 m in the feasibility check.
- Comparators and safety layer: ranges, gaps, horizon $T_h$ 8 s, $c_{keep}$, $c_{tol}$, search size. ($T_{stop}$ has its reason, in Section 5.9.3.)

**C3. Wall clearance $c_{wall}$ = 0.65 m needs a look before any reason is written.** The recorded reason is half the beam
(0.25 m) plus a 0.40 m margin. The room test of Eq. (5.8) subtracts half the beam as well, so that reason would count it
twice. The thesis describes the test as it is coded, and no result changes; the value should then be called assumed.
