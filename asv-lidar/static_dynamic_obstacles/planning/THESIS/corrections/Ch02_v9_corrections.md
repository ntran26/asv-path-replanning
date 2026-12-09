# Chapter 2, v9 corrections (introduction, Section 2.1, summary; Table 2.1), 2026-12-09

Fact check of `Ch02_literature-review_v9.md`: the new chapter introduction, Section 2.1 and the
chapter summary, checked against the brief, `THESIS_PLAN.md`, the Paper 1 and Paper 2
introductions and the checked records in `REFERENCES.md` section 3. v9 was drafted from v8
before the Table 2.1 cell check, so that check (`Ch02_v8_corrections.md`) is applied here as
well. Apply both files exactly and save v10. Line numbers below refer to v9.

## Table 2.1 (from `Ch02_v8_corrections.md`)

Apply P1 and P2 of `Ch02_v8_corrections.md` to v9: the caption is at v9 lines 923-925 and the
nine rows from {Meyer, 2020}[Taming] to {Slawik, 2024} at lines 929-937. Update "Facts used
(Section 2.6)" rows 19-27 and the Table 2.1 open marker as that file says.

## Corrections

**Q1. Leg spacing and the turning circle (line 103-104).** The turning circle does not bound the
spacing between legs as such: closer legs can be joined by wider turns or by skipping legs. It
limits how closely adjacent legs can be joined by a single turn.
- Replace: "The survey level plans the legs before the vessel sets out; the spacing between legs
  is bounded below by the vessel's turning circle, which Chapter 3 sets out for the vessel used
  here."
- With: "The survey level plans the legs before the vessel sets out, and the vessel's turning
  circle, which Chapter 3 sets out for the vessel used here, limits how closely adjacent legs can
  be joined by a single turn."

**Q2. Summary: narrow channels (line 996-997).** Section 2.4.2 and its sources treat channel
geometry and inland conditions as established topics in learned navigation; the figure of
Burmeister and Constapel concerns Rule 9.
- Replace: "Rule 9 and narrow channels have received little attention,"
- With: "Rule 9 has received little attention,"

**Q3. Repeated expansions (lines 157, 165-166 and 276).** ASV, COLREGs and DRL are now expanded
in the chapter introduction.
- Replace: "Classical navigation of an autonomous surface vessel (ASV) usually"
- With: "Classical navigation of an ASV usually"
- Replace: "navigation under the International Regulations for Preventing Collisions at Sea
  (COLREGs) cover the wider field"
- With: "navigation under the COLREGs cover the wider field"
- Replace: "Deep reinforcement learning (DRL) does not remove the fourth difficulty"
- With: "DRL does not remove the fourth difficulty"

## Facts used and markers

- Section 2.1 Facts row 10 to Q1; chapter summary Facts row 5 to Q2 ("Rule 9 has received little
  attention", {Burmeister, 2021}).
- "Open markers (Section 2.6)": remove the item "'Leg' in RQ1 is defined in Section 2.1, which is
  not drafted yet."
- "Open markers (chapter introduction)": remove the repeat-expansion item (done by Q3).
- Header: "Changes from v9" lists `Ch02_v8_corrections.md` P1-P2 and Q1-Q3.

## Checked and correct

Chapter introduction: order and scope match `Ch02_BRIEF.md` and `THESIS_PLAN.md` section 3; survey
planning only as the frame, sonar processing out of scope. Section 2.1: {Negenborn, 2023} as in
Paper 3; {Devaraju, 2018} as in Paper 1; the confined-water sentence and "avoiding an obstacle
can immediately increase the risk of boundary contact or excessive deviation from the survey
path" from Paper 2 Introduction, paragraph 1; {Galceran, 2013}, {Choset, 2000} and {Zhao, 2024}
within their checked records in `REFERENCES.md` section 3; the leg definition and the two-level
frame from `THESIS_PLAN.md` section 2. Chapter summary: the four gaps and RQ1-RQ4 as in Section
2.6; physical trials of learned policies mostly on path following and static obstacles, as in
Sections 2.5.4 and 2.6. Lengths: introduction 190 of 200, Section 2.1 502 of 500, summary 204 of
200 (201 after Q2).

## For the candidate

- `[CHECK: decision T3]` in Section 2.1 stays until T3 (the optional multi-leg survey) is decided.
- `REFERENCES.md`: the {Zhao, 2024} author initials and the {Choset, 2000} DOI
  (10.1023/A:1008958800904, from an index record) are unconfirmed with the publishers.
- `THESIS_PLAN.md` section 3, Chapter 3 item 4 reads "the minimum leg spacing it implies"; Q1
  suggests "for a single turn between adjacent legs" when Chapter 3 is briefed.
