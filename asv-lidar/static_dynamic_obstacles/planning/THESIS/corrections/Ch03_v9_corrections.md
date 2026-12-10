# Chapter 3 draft v9: corrections (2026-12-10)

Checked: `D\Ch03_vessel-simulation-learning_v9.md` against v8. AA1-AA2 are applied exactly.
Two wording fixes follow the Chapter 5 check (`Ch05_v1_corrections.md`, AE4): the ship domain is
the own vessel's, oriented by its heading (`src/cpa_cri.py`, `src/env.py`), and "narrow" now has
the meaning of Section 3.4.

## Corrections

### AF1. The ship domain is the own vessel's (lines 306 and 510)

Line 306. Replace:

> the static obstacles and the target's domain;

With:

> the static obstacles and the own vessel's ship domain;

Line 510. Replace:

> and, for the safety of the target, the rate of intrusion into its ship domain and the minimum hull-to-hull clearance.

With:

> and, for the safety of the target, the rate at which the target enters the own vessel's ship domain and the minimum hull-to-hull clearance.

### AF2. Section 3.5 (line 234): "narrow" in the sense of Section 3.4

Replace:

> At 10 m, or 20 vessel breadths, the basin is already narrow in the sense used throughout this thesis: a ship domain of open-water proportions would fill most of it (Chapter 5).

With:

> At 10 m, or 20 vessel breadths, the basin is already narrow in the sense of Section 3.4: its navigable water, 9.2 m wide once the 0.40 m inset from each wall is taken off, is less than the model's steady turning diameter, and a ship domain of open-water proportions would fill most of it (Chapter 5).

Add to the facts used of Section 3.5: "Navigable width 9.2 m (10 m less 2 × 0.40 m inset): `src/constants.py` (`BASIN_NAV_INSET_M`); `RULE9_SIGNIFICANCE.md` §1 point 4."

Check that the 0.40 m inset is already stated in Section 3.5; if it is, refer to it rather than
restating it.

## Instruction

Apply AF1-AF2 to v9, update the header note, and save as
`D\Ch03_vessel-simulation-learning_v10.md`. No other change.
