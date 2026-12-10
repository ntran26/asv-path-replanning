# Chapter 3 draft v10: corrections (2026-12-10)

Checked: `D\Ch03_vessel-simulation-learning_v10.md` against v9. AF1-AF2 are applied exactly. In
the header note, a comma is missing before "`Ch03_v8_corrections.md` (AA1-AA2)"; fix it with
this version. One wording fix follows the Chapter 5 check (`Ch05_v4_corrections.md`, AJ3).

## Corrections

### AK1. Section 3.6 (line 279): the null class

A null target is placed, not drawn to never meet the own vessel. It is set on a near-parallel
course at a similar speed, and kept only if its projected closest approach, with the own vessel
on its leg at the cruise speed, is at least 4 m or outside the episode (`src/scenario.py`,
`_place_null`; `src/constants.py`, `NULL_MIN_DCPA` = 4.0). A policy that leaves its leg or
speeds up can still close on it.

Replace:

> null (a target that never meets the own vessel)

With:

> null (a target on a near-parallel course whose projected closest approach is at least 4 m)

Add to the facts used of the section: "Null placement: `src/scenario.py` (`_place_null`); `src/constants.py` (`NULL_MIN_DCPA`)."

## Instruction

Apply AK1 and the header fix to v10, and save as `D\Ch03_vessel-simulation-learning_v11.md`.
No other change.
