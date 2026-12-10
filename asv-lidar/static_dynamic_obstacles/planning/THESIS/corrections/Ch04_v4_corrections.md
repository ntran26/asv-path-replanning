# Chapter 4 v4 corrections (introduction and summary), checked 2026-12-10

Draft: `D\Ch04_path-following-static_v4.md`. Label Z1. Line numbers refer to v4. Y1-Y2 were applied correctly to Section 4.7 and Table 4.2.

## What checked out

- Introduction: RQ1 worded as `THESIS_PLAN.md` §2; the chapter's share of C1 (leg following, static avoidance, boundary keeping, bounded-term hierarchy) and C2 (pooled range-sensor features, map-derived boundary), with the target, encounter and COLREGs parts left to Chapter 5; sources named (Paper 3 sections, Paper 2 for what is carried over, the first study for the development record only); section order; safety layer off and pointed to Chapter 6. 299 words.
- Summary: the formulation in one sentence with the citations as `CHAPTER_SOURCES.md` sets them; 28 of 30 against 21 and 26; 1.42 m against 0.51 m over the whole test set; survey-grade line keeping pointed to Chapter 9; Run 1 named as the main static result still to run, and why the null-encounter episodes cannot replace it (57 of 75 engaged, all four failures among them); the link to Chapter 5 with "COLREGs-aware".

## Corrections

### Z1. Chapter summary: the looser line keeping has more than one source in the reward (line 387)

Replace:

> a consequence of the width normalisation of the path term, which leaves

With:

> a consequence of the reward's design, including the width normalisation of the path term, which leaves

Section 4.7.2 states the width normalisation as the intended choice and names two further properties of the reward that point the same way (the over-speed gate and progress realising more than path following). The summary should not reduce this to one cause. In the Facts used of the summary, add "Section 4.7.2 (two further properties)" to the line on the looser line keeping.

## Not changed

- The summary at 218 words against 200: within tolerance.
- The `[PENDING: Run 1]` markers in Section 4.7.5 and the summary stay until the Run 1 results file is placed in `Ch04_sources/`; a short correction round will fill them.
- The [NEW REF] (Pardo et al., 2018) in Section 4.6 is to be added to `REFERENCES.md` when the chapter is imported.

## Instruction

Apply Z1 to v4 and save as `D\Ch04_path-following-static_v5.md`. The chapter is then complete apart from the Run 1 frame.
