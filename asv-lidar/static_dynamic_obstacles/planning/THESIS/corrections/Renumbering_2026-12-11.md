# Chapter renumbering of 2026-12-11: seven chapters

**Decisions (user, 2026-12-11).** Two merges:
1. The deployment bridge became the first section of the field chapter.
2. The runtime safety layer became Section 5.9 of Chapter 5.

The thesis has seven chapters. Drafts written before the merges carry the old numbers:

| Old number in the drafts | New |
|---|---|
| Chapter 6, Runtime safety layer | Section 5.9 of Chapter 5 (old Sections 6.1-6.6 → 5.9.1-5.9.5) |
| Chapter 7, Deployment bridge | Section 6.1 of Chapter 6 |
| Chapter 8, Field validation and simulation-to-field transfer | Chapter 6 |
| Chapter 9, Discussion and conclusions | Chapter 7 |

Apply the replacements below at each chapter's next round, with that round's corrections. Line
numbers are those of the drafts named. Each change touches only the chapter number, or the
words that state it; the sentence around it stays. "P3 rev. R Section 6.x" is Paper 3's
numbering and is never changed.

## Chapter 2, draft v11

- Line 696: "Chapter 6 applies the second" → "Section 5.9 applies the second".
- Line 742 (table row 24): "(Chapter 6)" → "(Section 5.9)".
- Line 959: "Chapters 3 and 4 address RQ1, Chapter 5 RQ2, Chapter 6 RQ3, and Chapters 7 and 8
  RQ4." → "Chapters 3 and 4 address RQ1, Chapter 5 RQ2 and RQ3, and Chapter 6 RQ4."
- Line 1005 (facts list): "RQ1 Chapters 3-4, RQ2 Chapter 5, RQ3 Chapter 6, RQ4 Chapters 7-8" →
  "RQ1 Chapters 3-4, RQ2 and RQ3 Chapter 5, RQ4 Chapter 6".

## Chapter 3, draft v11

- Line 9: "Chapters 4–8" → "Chapters 4–6".
- Lines 109, 174 and 460: "the runtime safety layer of Chapter 6" or "(… Chapter 6)" → "Section
  5.9".
- Lines 512 and 542: "outside Chapter 6" → "outside Section 5.9".
- Line 34: "the deployment bridge in Chapter 7" → "the deployment bridge in Section 6.1".
- Line 305: "(Chapter 7)" → "(Section 6.1)".
- Every "Chapter 8" → "Chapter 6". These are at lines 178, 180, 203, 211, 226, 247, 350, 363,
  468, 552 and 557.

## Chapter 4, draft v10

- Line 13: "is described in Chapter 6" → "is described in Section 5.9".
- Lines 27 and 290: "Chapter 6" → "Section 5.9".
- Lines 92 and 134: "(Chapter 7)" → "(Section 6.1)".
- Lines 321, 383, 426 and 436: "Chapter 9" → "Chapter 7".

## Chapter 5, draft v5

Handled by `Ch05_v5_corrections.md` AQ4, together with the merge.

## Chapter 6 (old), draft v3

Merged into Chapter 5 by `Ch05_v5_corrections.md`. No further rounds.

## The field chapter (the bridge, draft v2)

Draft v3 (`Ch07_field-validation_v3.md`) was saved with the numbers of the first merge: Chapter
7, Section 7.1. It is renumbered at its check (`Ch07_v3_corrections.md`): Chapter 7 → Chapter 6,
Section 7.1.x → 6.1.x, Figure 7.1 → 6.1, Tables 7.1-7.3 → 6.1-6.3, and "Chapter 6" (the safety
layer) → "Section 5.9". v4 is saved as `Ch06_field-validation_v4.md`.

## Planning files

Updated on 2026-12-11:
- `THESIS_PLAN.md`;
- `CHAPTER_SOURCES.md`;
- `THESIS_FACTS.md`;
- `PROJECT_SETUP.md`;
- `briefs/Ch05_BRIEF.md`;
- `briefs/Ch06_BRIEF.md` (superseded as a chapter brief);
- `briefs/Ch07_BRIEF.md` (now the field chapter, Chapter 6);
- `build/build_thesis_docx.py`.
