# Chapter 4 draft v9: corrections (2026-12-10)

Checked: `D\Ch04_path-following-static_v9.md` against v8. AG1 is applied exactly. One wording
fix follows the Chapter 5 check (`Ch05_v4_corrections.md`, AJ3): a null target is placed so
that its projected closest approach, with the own vessel on its leg at the cruise speed, is at
least 4 m. It is not drawn never to meet the own vessel.

## Corrections

### AL1. Section 4.7.3 (line 327): the null target

Replace:

> Although the target never meets the own vessel, the policy's perception engaged

With:

> Although the target is placed so that, with the own vessel on its leg at the cruise speed, it would pass at least 4 m away, the policy's perception engaged

Add to the facts used of Section 4.7.3: "Null placement (projected DCPA at least 4 m, own vessel at the cruise speed): `src/scenario.py` (`_place_null`); `src/constants.py` (`NULL_MIN_DCPA`); Chapter 5 Section 5.8 gives the likely reason for the engagements."

## Instruction

Apply AL1 to v9 and save as `D\Ch04_path-following-static_v10.md`. No other change.
