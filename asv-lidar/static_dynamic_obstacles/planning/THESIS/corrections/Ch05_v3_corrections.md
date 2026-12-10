# Chapter 5 draft v3: corrections (2026-12-10)

Checked: `D\Ch05_colregs-encounters_v3.md`. AH1-AH3 are applied exactly. The new Section 5.7
was checked against Paper 3 rev. R Sections 2.3.6 and 4.1-4.3 with Tables 11 and 12
(`briefs/Ch05_sources/P3_revR_Sections2.2-2.3_3_4_6.md`), `THESIS_FACTS.md` §4,
`PAPER3_CLAIMS_AND_TABLES.md` (C-8, C-10), `results/baseline_v3/reward_scale_audit.md` and
`results/paper_snapshots/README.txt`.

## What checked out

- Tables 5.3 and 5.4: every cell equals Paper 3 Tables 11 and 12; the notes match.
- Wilson 95 % interval for 0.865 of 1,000: 0.842-0.885, so 0.84-0.88 (recomputed).
- Exact McNemar p-values, recomputed from the discordant counts: 3.0 × 10⁻⁹ (176/81),
  1.7 × 10⁻⁴ (75/35), 6.7 × 10⁻⁶ (101/46), 6.3 × 10⁻²⁹ (249/59), 4.1 × 10⁻¹⁷ (133/29),
  3.9 × 10⁻¹³ (116/30).
- The registered rule, SAC 0.846 against TQC 0.830, seed 0 at +0.411, and the 0.016 gap;
  the honest statement that the learner family was chosen on the test set.
- The encounter-type figures, the six snapshots with every value, the off-/on-policy
  comparison, the final models (0.039; 0.841 against 0.830), and the target-behaviour
  figures (60 of 66; 0.808 to 0.620; 30 % in stage 7).
- The reward check: 865/135; 0.63 against 0.20; 8.4 %; 2.34 above 2.06; 97.3 %, 2.44 above
  2.35; 43.5 %; −24.7, about a twelfth of −300 (300/24.7 = 12.1).

## Corrections

### AI1. Section 5.7.2: basin and channel ([CHECK 7] resolved)

The per-method figures share C-8's basis, the classes both strata hold
(`PAPER3_CLAIMS_AND_TABLES.md` C-8: deployed 0.906 against 0.938, SAC three-seed pool 0.905
against 0.893, every method within about 0.03 except the VO). The deployed policy's gap is
0.032, so Paper 3's "at most 0.03" is slightly too strong, and the draft's "about 0.03 or less"
is the accurate form. Keep it.

Replace:

> and LOS-DWA 0.880 and 0.854 [CHECK 7].

With:

> and LOS-DWA 0.880 and 0.854.

Facts used (5.7), basin and channel row: replace "see [CHECK 7]" with "per-method figures on the
same basis as C-8 (`PAPER3_CLAIMS_AND_TABLES.md` C-8); Paper 3's 'at most 0.03' not followed,
since the deployed policy's gap is 0.032". Remove [CHECK 7] from the open items.

### AI2. Section 5.7.3: the 29 being-overtaken episodes ([CHECK 8] resolved)

The 29 are a subset: the successful being-overtaken episodes whose CPA lies between 1.2 and
4.5 m. The snapshot selection used that range to mark a real encounter rather than a distant
pass. Measured to 4 s after the CPA, none of the 29 holds course and speed within 0.15 m and
0.15 m/s through the whole pass (`results/paper_snapshots/README.txt`). The wording should
make the subset and the test explicit.

Replace:

> The small room it gives near the CPA appears in each of the 29 successful being-overtaken episodes with a CPA of 1.2–4.5 m [CHECK 8].

With:

> The small room it gives near the CPA is not peculiar to this episode. Of the successful being-overtaken episodes, 29 have a CPA of 1.2–4.5 m, the range used to mark a real encounter rather than a distant pass, and none of them holds course and speed within 0.15 m and 0.15 m/s from the onset of the encounter to 4 s after the CPA.

Facts used (5.7), the small-room row: replace "See [CHECK 8]." with "The 29 are the successful being-overtaken episodes with a CPA of 1.2–4.5 m; none holds within 0.15 m and 0.15 m/s to 4 s after the CPA (0 of 29): `results/paper_snapshots/README.txt` (selection step 1 and panel (f) note); `PAPER3_CLAIMS_AND_TABLES.md` C-10." Remove [CHECK 8] from the open items.

### AI3. Section 5.7.1: a source for McNemar's test

Replace:

> [REF NEEDED: McNemar's test for paired proportions]

With:

> [NEW REF: McNemar, 1947]

The proposed source is McNemar, Q. Note on the sampling error of the difference between
correlated proportions or percentages. *Psychometrika* 1947, 12, 153-157. It is to be checked
by the references session (`briefs/REFERENCES_SESSION_BRIEF.md`, item D) before it enters
`REFERENCES.md`. Update the open item to match.

### AI4. Section 5.7.6: per-step magnitudes, not fractions of the weight

The audit reports 0.470 and 2.337 as the mean magnitude per active step, in reward units
(`results/baseline_v3/reward_scale_audit.md`, "Per step when active"). "0.47 of its weight"
can be read as 47 % of 12.5.

Replace:

> Over all episodes it realised 0.47 of its weight of 12.5 per active step and was nonzero in 8.4 % of the episodes. The COLREGs group realised 2.34 of its 9.0, above the 2.06 of the obstacle term, whose weight is 11.0;

With:

> Over all episodes it averaged 0.47 per active step, against its weight of 12.5, and was nonzero in 8.4 % of the episodes. The COLREGs group averaged 2.34 per active step, against its weight of 9.0, above the 2.06 of the obstacle term, whose weight is 11.0;

## Not changed

- The opening paragraph's statement that the learner family was chosen on the test set and
  that the field trials are the independent evaluation: kept.
- The VO paragraph ("this thesis's interpretation ... not the original"): kept.

## Instruction

Apply AI1-AI4 to v3, update the header note, the open items and the word counts, and save as
`D\Ch05_colregs-encounters_v4.md`. Then draft Sections 5.8-5.9 (group 4 of the brief), and the
chapter introduction and summary, in the same file.
