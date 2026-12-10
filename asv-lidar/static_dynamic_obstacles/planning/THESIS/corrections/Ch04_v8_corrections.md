# Chapter 4 draft v8: corrections (2026-12-10)

Checked: `D\Ch04_path-following-static_v8.md` against v7. AC1 is applied exactly, and the
Section 4.7 word-count note is updated. One wording fix follows the Chapter 5 check
(`Ch05_v1_corrections.md`, AE4): the ship domain is the own vessel's, oriented by its heading
(`src/cpa_cri.py`, `distance_to_domain`; `src/env.py`, domain margin). No number changes.

## Corrections

### AG1. Section 4.5 (line 192) and its facts used (line 250): whose domain

Line 192. Replace:

> which keeps the own vessel out of an asymmetric domain around the target

With:

> which keeps the target out of an asymmetric ship domain around the own vessel

Line 250. Replace:

> domain asymmetric around the target: P3 rev09Dec Table 6 and Eq. (10);

With:

> domain asymmetric around the own vessel, oriented by its heading: P3 rev09Dec Table 6 and Eq. (10); `src/cpa_cri.py` (`distance_to_domain`); `Ch05_v1_corrections.md` AE4;

## Instruction

Apply AG1 to v8, update the header note, and save as `D\Ch04_path-following-static_v9.md`.
No other change.
