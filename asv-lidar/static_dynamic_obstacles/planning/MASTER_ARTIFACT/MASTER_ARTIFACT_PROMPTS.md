# Explainer artifact: edit instructions (kept current)

> **Kept current.** Last updated 2026-12-24 (direct edit of the widths, pooling and 10.5 count; no block pending). This file holds the next edit instructions for the
> explainer artifact (https://claude.ai/artifact/S1Bm5Lf1199eXx2fC41hYF), each as a block to paste
> into the chat that holds the artifact. The blocks name planning files by path. That chat reads
> them from the synced project, so each push needs a Sync before the next block is sent. Only files
> outside `planning/` are attached. Blocks already applied move to the log at the end.

## 1. State of the artifact

Last checked on 2026-12-24, at version 1798039689-a356. The edit of 2026-12-24 was made
directly, without a block. A copy of the edited page was rendered locally before the edit was
applied: no console error, the changed figure and the sliders work. The live page was not
rendered, because the browser pane needs a claude.ai sign-in.

- **Edit of 2026-12-24 (direct, at the main session's request):**
  - Section 8.8: the reference widths are measured from the hull side, with
    d_wall = c_wall + B/2 = 0.90 m (c_wall = 0.65 m, assumed):
    - crossing 8.60 m;
    - head-on 4.30 m, or 6.80 m with the target on the centreline;
    - overtaking "slightly more than the head-on width", with no value and no drift formula;
    - the crossing condition is stated;
    - the width figure and the worked example are redone.
  - Section 1: the widths in breadths (8.6 and 17.2).
  - Section 2: c_wall is marked as assumed.
  - Section 6: the four pooling changes from Paper 2, and the 6° sector sentence (below about
    7.6 m the pooled value is the shortest range).
  - 10.5 and the embedded results data: "110 of 240 below 8.60 m".
  - No S-44 citation is in the page, so nothing was changed for it.

- **Built:** Sections 0–12.
- **Section 11:** brought to the field plans of 2026-12-08 and the lab session of 2026-12-03 by
  block I:
  - the relay route and the lab checks, marked as link tests;
  - one-hour bookings, roles, one run, abort criteria and run validity;
  - the gates G-1 to G-12, all open;
  - release offsets in the case viewer;
  - the comparison's conditional place in the paper.
  No field result and no simulated case outcome.
- **Section 10:** complete (10.1–10.14) on the results data of 2026-10-26:
  - all twelve runs, the deployed policy (SAC seed 0) and both comparators at v2;
  - 10.12, the reward scale audit;
  - 10.13, the safety layer on, presenting the reported layer only.
  - Regenerated on 2026-12-10: identical apart from the date, so no data refresh is needed.
- **Section 9:** the reported safety layer and the evaluation design, with no result values.
- **Section 4:** at comparators v2, with no flags left.
- **Sections 0 and 1:** framed as a formulation and a deployed policy.
- **Not checked in block I:** the X_δ value in Section 3 (0.116), and step 13's search of
  Sections 0, 1 and 10.
- **Still to come**, read from the data: the COLREGs trajectory snapshots for the deployed policy,
  and the field trials' results.

## 2. Next

No block is pending. The next block follows:
- the next pool session's record;
- a change to the field plans;
- any regeneration of the results files.

## 3. Log of applied blocks

| Date | Block | Artifact version after it | Check |
|---|---|---|---|
| 2026-10-22/23 | Section 10 structure, data and 10.1–10.3; Step 3 text replacements | — | checked 2026-10-23 at 1792735046-6b37 |
| 2026-10-23 | Section 10.4–10.8 | 1792735046-6b37 | numbers and sentences match the results files |
| 2026-10-23 | Section 10.9–10.12, takeaways, nomenclature | 1792753290-a232 | matches; three small fixes passed to the next block |
| 2026-10-24 | Width sweep and perception study removed; three small fixes | 1792804596-231b | applied in full |
| 2026-10-24 | Section 4 rewritten for the encounter-specific VO (done without a block) | 1792804596-231b | values match facts 2.3–2.4; head-on test wrong; two flags open (block A) |
| 2026-10-24 | Block A: Section 4 head-on test (\|β\| ≤ 22.5°), domain depth, reactive-target settings | 1792859529-ce15 | applied in full; Figure 4.6 caption and the opening of 4.9 also aligned |
| 2026-11-05 | Block B: results data of 2026-10-26 (all twelve runs, deployed policy, both comparators at v2, reward audit, safety layer); two-comparator wording | 1793818813-fe0e | data verbatim; every changed sentence matches the results file; console clean; no overflow at 375 px |
| 2026-11-05 | Blocks C–G: Section 4 at comparators v2; Sections 0–1 framing; 10.12 reward audit; Section 9 built; 10.13 safety layer on | 1793854625-a135 | applied in full; every number matches the results file and the facts; no flags left in Section 4; console clean |
| 2026-12-01/10 | Block H: Section 11 built (field trials and the link, from the facts of 2026-12-01); Sections 0, 1 and 10.14 updated | 1796100043-58c9 | Section 11 read in the source, not rendered: rules kept, no simulated case outcome, the 15 cases' set-up matches the case tables; the Section 12 takeaway still says "Sections 0 to 8 and 10" (block I); Sections 0, 1 and 10 not re-checked |
| 2026-12-10 | Block I: Section 11 to the field plans of 2026-12-08 and the lab session of 2026-12-03; X_δ 0.116; Section 12 takeaway | 1796822666-193c | Section 11 and Section 12 read in the source, not rendered: every item of the block present; release offsets match facts 7.6; new terms and SLAM registered; timeline CSS widened to 9 sessions with a "next" state; Section 3 X_δ and the search of Sections 0, 1 and 10 not checked |
| 2026-12-24 | Direct edit (no block), asked by the main session for the user: reference widths from the hull side (8.60, 4.30/6.80 m, overtaking without a value), crossing condition, c_wall assumed; four pooling changes from Paper 2 and the 6° sentence; 10.5 count 110 of 240 below 8.60 m | 1798039689-a356 | 25 edits; local render of the edited page without console errors; live page byte-identical to the tested copy (line endings aside); no old width, 0.0101 or 22.8 left; no S-44 citation in the page |
| 2026-12-24 | Direct edit (no block): symbols of the current Paper 3: C_T, v_act, ρ_max, r_time/w_time, η_t, ω_bow, a_done, ranges d_j and pooled range d̄_k, boundary ray length ℓ_i | 1798091836-4946 | 81 lines; Sections 2, 6, 7, 8 and 12 rendered from a local copy without equation or console errors; no old symbol left in them; the equation numbers are still those of the earlier draft, to be renumbered when Paper 3 is final |
