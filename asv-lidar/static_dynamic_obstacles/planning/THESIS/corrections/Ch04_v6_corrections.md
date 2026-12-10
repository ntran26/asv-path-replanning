# Chapter 4 draft v6: corrections (2026-12-10)

Checked: `D\Ch04_path-following-static_v6.md` against v5 (Section 4.7.5 written, the summary
marker filled, the offset to port added to Section 4.7.2), with every number of Section 4.7.5
recomputed from `results/static_eval/` (each run's `episodes.csv`, `summary_table.csv`,
`zero_panel_path_offset.csv`, `trajectories_off.npz`) and the null-episode offset recomputed
from `results/test_set/v4/sacs0_bl3_metrics/trajectories_off.npz`.

## What checked out

- Section 4.7.5, set description: 800 episodes, eight cells of 100; decoupled layouts of stage 5
  with the panels along the leg; the channel rule (nominal 7.5-10 m, varying, no bends);
  realised widths 6.65-10.98 m (median 8.72 m) against 6.85-10.58 m in the test set; the
  acceptance rule; no replacement; separate seeds; no timeouts.
- Table 4.3: all 27 counts match `episodes.csv`.
- Table 4.4: every value matches `summary_table.csv`.
- The text: 783/751/747; three panels 97/88/83 and 93/82/84; 16 of 17 failures on panels; the
  11 channel failures all on panels at 6.92-8.77 m; LOS-DWA 32 of 49 at the boundary; VO 37 of
  53 on panels; panel clearance by count 1.13/0.79/0.59 m against 1.14/0.95/0.86 m; RMS
  cross-track error 0.79 to 1.91 m against 0.08 to 1.88 m; the zero-panel offsets 0.23 m and
  0.28 m, to port in 73 and 71 of 100.
- No claim on channels narrower than the test set's; no other learner.
- Section 4.7.2: the added sentences on the offset to port with no target and no panel.
- The chapter summary: the filled marker and the null-episode sentence.
- Length: the section totals give 6,546 words against the chapter's 6,500; the overrun of
  Section 4.7 is taken up elsewhere and needs no cut.

## Corrections

### AB1. Section 4.7.2 (line 319) and its facts used (line 382): the sign of the +0.15 m

The [CHECK] is resolved. Recomputed from the deployed policy's test-set trajectories with the
method of the static evaluation (lateral offset from the straight leg, positive to port), the
27 null episodes without a panel give a median signed mean offset of +0.147 m, positive in
51.9 % (14 of 27). The +0.15 m is therefore positive to port, the same convention as Section
4.7.5, and the opposite of e_y in Eq. (4.1). `Ch04_static_results.md` section 2 now states the
convention.

Line 319. Replace:

> the median signed mean offset is +0.15 m [CHECK: sign convention of this offset; Eq. (4.1) takes e_y positive to starboard, while the static evaluation reports offsets positive to port], and the vessel lay to port in 52 % of these episodes.

With:

> the median signed mean offset is +0.15 m, positive to port, and the vessel lay to port in 52 % of these episodes.

Line 382. Replace:

> Sign convention of the +0.15 m not stated in `Ch04_static_results.md`, hence [CHECK].

With:

> Offset positive to port, recomputed from the test-set trajectories: `Ch04_static_results.md` §2.

### AB2. Section 4.7.5 (line 339) and its facts used (line 390): the offset does not account for most of the error

The sentence came from `Ch04_run1_static_eval.md` section 4, which was wrong; that file is
corrected. Recomputed per episode from `trajectories_off.npz` with no panel, the squared median
offset is a median 0.42 (basin) and 0.33 (channel) of the episode's mean-square lateral offset;
the rest is variation about the offset (per-episode standard deviation, median 0.55 m and
0.64 m). The offset is a part of the zero-panel cross-track error, not most of it.

Line 339. Replace:

> This offset accounts for most of its cross-track error with no panel.

With:

> This offset is only part of its cross-track error with no panel, about a third to two-fifths of the mean square; the rest is variation about it.

Line 390. Replace:

> accounts for most of the zero-panel cross-track error; no cause given

With:

> about a third (channel) to two-fifths (basin) of the zero-panel mean-square lateral offset, the rest variation about it; no cause given

### AB3. Section 4.7.5 (line 341): the Wilson intervals

The intervals exist in `results/static_eval/summary_table.csv` (`success_lo`, `success_hi`),
and Appendix G holds full results with intervals (`THESIS_PLAN.md` section 3), so the [CHECK]
becomes a pointer.

Replace:

> rather than giving precise rates [CHECK: Wilson 95 % intervals for each cell, from the source tables, to be added to Appendix G].

With:

> rather than giving precise rates; Appendix G gives the Wilson 95 % interval of each cell.

## Not changed

- The section's length (1,804 words against a budget of 1,300, set while it was a frame): the
  chapter is within about 1 % of its budget.
- "No consistent side" for the null episodes (52 % to port) beside the consistent offset to
  port with no target (71-73 %): both stand, as the brief asks; no cause is given.

## Instruction

Apply AB1-AB3 to v6, update the header note, and save as
`D\Ch04_path-following-static_v7.md`. No other change.
