# Chapter 4 draft v10: corrections (2026-12-11)

Checked: `D\Ch04_path-following-static_v10.md`, against the seven-chapter structure of 2026-12-11
(`Renumbering_2026-12-11.md`) and Chapter 6 draft v4, Section 6.1 (`D\Ch06_field-validation_v4.md`).

Corrections are numbered AV1-AV2.

**The thesis now has seven chapters:**
- the runtime safety layer is Section 5.9 of Chapter 5;
- the deployment bridge is Section 6.1;
- the field chapter is Chapter 6;
- the discussion is Chapter 7.

## What checked out

- `Ch04_v9_corrections.md` AL1 is applied in v10. Section 4.7.3 states the null target's
  placement.

## Corrections

**AV1. Chapter numbers.** Change only the numbers; the sentences around them stay.

| Line | Replace | With |
|---|---|---|
| 13 | "is described in Chapter 6." | "is described in Section 5.9." |
| 18 (facts) | "Chapters 4–8 each carry their own study" | "Chapters 4–6 each carry their own study" |
| 27 (facts) | "described in Chapter 6:" | "described in Section 5.9:" |
| 92 | "runs on the measured scan (Chapter 7)." | "runs on the measured scan (Section 6.1.2)." |
| 134 | "which remain to be confirmed before the trials (Chapter 7)." | "which remain to be confirmed before the trials (Section 6.1.3)." |
| 290 | "with the runtime safety layer off (Chapter 6)" | "with the runtime safety layer off (Section 5.9)" |
| 321 | "and Chapter 9 lists survey-grade line keeping as a limitation." | "and Chapter 7 lists survey-grade line keeping as a limitation." |
| 383 (facts) | "a Chapter 9 limitation" | "a Chapter 7 limitation" |
| 426 | "as a limitation (Chapter 9)." | "as a limitation (Chapter 7)." |
| 436 (facts) | "a Chapter 9 limitation" | "a Chapter 7 limitation" |

Lines 92 and 134 point to the subsections that describe them:
- the observation adapter (6.1.2);
- the pose, the frame and the map registration (6.1.3).

**AV2. Header note (line 3).** The note still describes v9.

Replace the header paragraph's opening:
> *Draft v9, 10 December 2026. v8 with the correction of `Ch04_v8_corrections.md` (AG1) applied to Section 4.5: the ship domain is the own vessel's.

With:
> *Draft v11, 11 December 2026. Corrections applied: `Ch04_v8_corrections.md` (AG1, Section 4.5: the ship domain is the own vessel's), `Ch04_v9_corrections.md` (AL1, Section 4.7.3: the null target's placement) and `Ch04_v10_corrections.md` (AV1-AV2: the chapter numbers of the seven-chapter structure).

The rest of the note stays: Paper 3's marker, the [NEW REF] in Section 4.6 and the numbering of
equations, figures and tables.

## Not changed

- **References to Chapters 3 and 5 and to Sections 3.x and 5.x** are unchanged.
- **"P3 rev. R Section 6.x"** is Paper 3's numbering and stays.

## Instruction

Apply AV1-AV2 to v10 and save as `D\Ch04_path-following-static_v11.md`. No other change.
