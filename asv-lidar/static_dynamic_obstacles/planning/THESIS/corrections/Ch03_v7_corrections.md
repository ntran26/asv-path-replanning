# Chapter 3, v7 corrections (introduction and summary), 2026-12-10

Fact check of `Ch03_vessel-simulation-learning_v7.md`: the chapter introduction, the chapter
summary and the U1-U6 changes. Checked against `THESIS_PLAN.md` sections 2-3,
`FORMAT_AND_STYLE.md` (chapter structure), `Ch03_BRIEF.md` (introduction and summary) and the
chapter's own Sections 3.2-3.11.

Apply the corrections exactly and save v8. Line numbers refer to v7. With them, Chapter 3 is
complete in draft.

**What checked out.**
- U1-U6 are applied as written, including the Facts rows. U5 left one sentence out of order
  (V1); the fault is in U5's wording.
- Introduction:
  - RQ1 in Chapters 3 and 4;
  - C3 (evaluation design) in Chapters 3 and 5;
  - C5 (identified vessel model with domain randomisation) in Chapters 3, 7 and 8, with only
    the model and its randomisation claimed here;
  - the section order matches the plan;
  - the thesis-only depth on the vessel model follows `THESIS_PLAN.md` §1, principle 4.
- Summary:
  - logs near 12 RPM;
  - the five assumed parts as in Section 3.3, apart from the wording of one (V3);
  - the 6 RPM cruise as an extrapolation tested in Chapter 8;
  - per-episode randomisation of the identified parameters (Section 3.7);
  - the deployment rule and the field trials as the independent evaluation;
  - the 1,000- and 270-episode sets;
  - the link to Chapter 4;
  - five sentences, within the brief's three to five;
  - no new facts.
- The header lists `Ch03_v6_corrections.md` (U1-U6).

## Corrections

**V1. LOS-DWA sentence order (line 513).** In U5's wording, "including the rudder delay and
servo lag" follows "LOS heading control at two speeds" and reads as part of it. The candidates
go in a sentence of their own.
- Replace: "it simulates 56 candidates for 16 s through the identified vessel model, namely nine
  yaw-rate set-points at three speeds, each held for 3 or 6 s, and LOS heading control at two
  speeds, including the rudder delay and servo lag, so that the window holds trajectories the
  vessel can actually fly."
- With: "it simulates 56 candidates for 16 s through the identified vessel model, including the
  rudder delay and servo lag, so that the window holds trajectories the vessel can actually fly.
  The candidates are nine yaw-rate set-points at three speeds, each held for 3 or 6 s, and LOS
  heading control at two speeds."

**V2. "No results" (line 11).** Sections 3.3 and 3.4 report the identification (fit, weakly
identified parameters, bootstrap) and the model's turning circle. The chapter states no
results of the policies or the comparators.
- Replace: "The chapter states no results."
- With: "Apart from the identification and the model's turning circle, the chapter states no
  results; those of the policies and the comparators begin in Chapter 4."
- In "Facts used (introduction)", replace "- No results in this chapter:" with "- No policy or
  comparator results in this chapter (identification and turning circle in Sections 3.3-3.4):".

**V3. The actuator split (line 549).** Section 3.3 defines the assumed split as the division of
the response between delay, lag and rate limit, which trade off against one another. It is not a
split of the delay.
- Replace: "the split of the actuator delay"
- With: "the division of the actuator response between delay, lag and rate limit"

**V4. Where the formulation is (line 549).** The chapter introduces the formulation as that of
Chapters 4 and 5 (Section 3.8, first sentence). The summary should point there.
- Replace: "were trained on the formulation of Paper 3 [REF NEEDED: Paper 3]"
- With: "were trained on the formulation of Chapters 4 and 5 [REF NEEDED: Paper 3]"

## Not changed

- The summary's second sentence is long (about 70 words) but reads in order. It may be split at
  "and SAC seed 0 was deployed" if the candidate prefers.
- The introduction's word count (204) fits a chapter opening; the brief sets no budget for it.

## Next

- Chapter 3 is complete in draft after v8. A full read by the candidate is the next step for it.
  The open items in `Ch03_BRIEF.md` §5 and the [REF NEEDED: Paper 3] markers stay until Paper 3
  has an EndNote key.
- Chapter 4 has no brief yet; it is written in the repository session before drafting starts.
