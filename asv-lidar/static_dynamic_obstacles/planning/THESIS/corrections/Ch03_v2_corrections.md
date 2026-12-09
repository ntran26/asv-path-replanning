# Chapter 3, v2 corrections (Sections 3.5-3.7), 2026-12-09

Fact check of `Ch03_vessel-simulation-learning_v2.md`, Sections 3.5-3.7. R1-R7 were checked as
applied. Checked against:
- the brief and its sources (Paper 3 Sections 2.1, 2.3.1, 3.4 and Tables 1, 4, 8 and 10; the
  Additional Material Tables S1, S3 and S4 and Algorithm S2);
- `MASTER_ARTIFACT_FACTS.md` sections 1 and 7.6;
- the simulator and test-set code (`src/env.py`, `src/paper2_set.py`, `tools/tiers/test_set.py`);
- the published Paper 2 PDF.

Apply the corrections exactly and save v3. Line numbers refer to v2. Then draft Sections
3.8-3.10.

**What checked out.**
- The workspace geometry: start and goal lines, the 14° slant, the 0.40 m inset, and the
  channel width ratio and offset.
- The stage widths and the 108 reference-layout episodes.
- Every cell of Table 3.2 against Table S3, and Eq. (3.9) against Algorithm S2.
- The type shares and the escape check.
- The null-target rule and the A* and space-time parameters.
- The target behaviours, the truncation rule and the horizon (1/(1 − 0.951) ≈ 20 decisions,
  about 10 s).
- The perception parameters.
- The randomisation scheme, including the kept sign, scale 1.0 and test A5 at 12/12.
- The panel gaps of about 1.5-3 m and the alternating port and starboard passes (Paper 2
  Section 3.4.1).

## Corrections

**S1. Sway noise (line 285).** The simulator adds the same noise to sway as to surge: `_sample_ego`
in `src/env.py` draws `ego_speed_noise` (0.05 m/s) for both u and v.
- Replace: "0.05 m/s on surge speed and 1°/s on yaw rate [CHECK: whether the estimated sway
  carries noise]."
- With: "0.05 m/s on surge and on sway speed, and 1°/s on yaw rate."
- In "Facts used (3.6)", change the noise row to "Pose and motion noise 0.03 m, 0.2°, 0.05 m/s
  on surge and sway, 1°/s yaw rate: P3 rev09Dec Table 4; sway noise from the simulator
  (`src/env.py`, `_sample_ego`, checked 2026-12-09)".

**S2. Reference-layout legs (line 229).** The check is resolved: the test set builds its L1-L3
cells from `src/paper2_set.py`, whose panels and legs are those of the list (lines 72-77 of that
file).
- Delete the line "[CHECK: that the test set's reference-layout episodes use these legs, as
  `src/field_test_cases.py` does for the field cases]".
- Add to "Facts used (3.5)": "Test-set reference layouts use the same panels and legs:
  `src/paper2_set.py` (checked 2026-12-09)."

**S3. No citation of the Additional Material (line 269).** Paper 3 will be published without
supplementary material; its Additional Material is a working file for reviewers and is never
cited. A thesis caption or sentence may cite Paper 3 itself, but not its Additional Material,
its tables S1-S20 or its algorithms S2-S14. The facts lists may keep them as sources.
- Replace: "Adapted from [REF NEEDED: Paper 3], Additional Material Table S3."
- With: "Adapted from [REF NEEDED: Paper 3]."
- Apply this rule to every later section, including 3.11 (the comparators and the seed ranges).

**S4. Facts list (line 29).** "Basin 20 beams wide" becomes "Basin 20 breadths wide", matching
R1.

## Not changed

- The sentence on {Slawik, 2024} in 3.7 matches the abstract in `REFERENCES.md` ("domain
  randomisation significantly improved performance on the real hardware"). The full text has
  not been read: the candidate is to provide it, as already requested for Chapter 2. The
  sentence stands unless the full text says otherwise.
- The CPA guard of the decoupled scenarios is 0.4 T₀ in stages 1-5, 0.2 T₀ in stage 6 and none
  in stage 7. The draft gives the stage 1-5 value, as Paper 3 Section 2.1.4 does. If 3.9 lists
  the stages, it can add the other two there.
- Word counts are within budget: 632, 1,061 and 392 against 700, 1,000 and 400.
