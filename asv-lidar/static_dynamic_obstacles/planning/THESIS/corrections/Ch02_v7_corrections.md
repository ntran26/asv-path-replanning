# Chapter 2, v7 corrections (Section 2.6), 2026-12-09

Fact check of `Ch02_literature-review_v7.md`: the new Section 2.6 and Table 2.1, checked against
Paper 3 Sections 1.1-1.2, the Paper 2 Introduction, the brief, `THESIS_PLAN.md` section 2,
`REFERENCES.md` and the full text of {Wang, 2025}. Apply the corrections below exactly and save
v8. Line numbers refer to v7. Everything not listed here was checked and stands.

## Corrections

**O1. The static-hazard gap (line 751-754).** One run-on sentence, and the "fewer studies" clause
has lost what it is compared with and the wording of L4 (Section 2.3.3). Split it and restore both.
- Replace: "was evaluated only in simulation and in open water, without boundary clearance
  (Section 2.3.3), and fewer studies isolate the static-hazard problem in constrained water, where
  avoiding an obstacle can bring the vessel closer to the boundary."
- With: "was evaluated only in simulation and in open water, without boundary clearance
  (Section 2.3.3). Fewer studies isolate and evaluate the static-hazard problem in constrained
  water, where avoiding an obstacle can immediately increase the risk of boundary contact, than
  address dynamic obstacles and COLREGs encounters."

**O2. Navigable limits (line 754-755).** The source says these limits are generally not observable
with range sensors, and names them; "cannot be sensed" overstates it.
- Replace: "Navigable limits cannot be sensed by range sensors (Section 2.5.3),"
- With: "Navigable limits such as dredged-channel edges and depth contours are generally not
  observable with range sensors (Section 2.5.3),"

**O3. Burmeister and Constapel (line 763).** "Few of the reviewed approaches" reads as the
studies reviewed in this chapter; the figure belongs to their review, and it counts Rule 9.
- Replace: "Few of the reviewed approaches address narrow channels {Burmeister, 2021}, and how
  lateral clearance changes the feasible response remains an open question (Sections 2.4.2 and
  2.4.5)."
- With: "Of the 48 collision-avoidance approaches reviewed by Burmeister and Constapel
  {Burmeister, 2021}, only two addressed Rule 9, even in part, and how lateral clearance changes
  the feasible response remains an open question (Sections 2.4.2 and 2.4.5)."

**O4. Physical encounter trials: marker resolved (line 781-782).** Checked: the physical trials
reviewed in Section 2.5 are path following {Slawik, 2024}, mapless navigation {Wang, 2022},
trajectory tracking {Wang, 2023} and static obstacles {Tran, 2026}[Drones]; the pool tests of
{Wang, 2025} cover path following and static obstacles only, its head-on, crossing and
overtaking encounters being simulated, and it does not consider the COLREGs (`REFERENCES.md`,
{Wang, 2025}, full text). Woo and Kim {Woo, 2020} report "collision avoidance experiments"
without saying in the abstract whether a real vessel met a target vessel. "Rare among the
reviewed studies" therefore stands.
- Replace: "are rare [CHECK: physical encounter trials]."
- With: "are rare."

**O5. Table 2.1, row {Wang, 2025} (line 807).** Fill from the full text (`REFERENCES.md`).
- Replace the row with:
  "| {Wang, 2025} | No (open-water training) | Yes in simulation (64-beam LiDAR); not in the
  physical tests | No (CPA-based risk; COLREGs left to future work) | Yes | Yes (rudder angle and
  propeller speed) | Yes (1:300 tanker model in a pool; path following and static obstacles only) |"

## Table 2.1

Table 2.1 still has 35 `[CHECK]` cells after O5. Keep it in v8 as a placeholder, not cited in the
text as evidence, until the cell-by-cell check the brief requires is done in a separate pass. Its
filled cells were checked against the source rows given in "Facts used" rows 19-29 and stand.

## Facts used and markers

- Rows 4, 5, 9, 16 and 28 to O1, O2, O3, O4 and O5; row 9 source to P3 Section 1.2.3, paragraph 1.
- "Open markers (Section 2.6)": remove the first item (physical encounter trials); change the
  Table 2.1 item to "35 `[CHECK]` cells; checked in a separate pass before use". Keep the RQ3 and
  "leg" items. The two Section 2.2 `[CHECK]`s (Breivik 2004, Fossen 2003) stay.

## Checked and correct

RQ1-RQ4 match `THESIS_PLAN.md` section 2 word for word, and so does the chapter mapping (RQ1
Chapters 3-4, RQ2 Chapter 5, RQ3 Chapter 6, RQ4 Chapters 7-8). Paper 3 Section 1.2.5,
paragraph 2: the gap at the intersection of sensing, constrained manoeuvring and evaluation;
classical methods and their dependence on tuned rules and accurate prediction; learned policies
on idealised or noise-perturbed target states in open or loosely bounded water; the formulation
rarely fixed independently of the learner. Section 1.2.1 for extracted obstacle geometry and the
reward-against-enforcement distinction; Section 1.2.4 for the static-obstacle limit. Paper 2 for
Meyer et al. (Taming). Krautwig et al. as worded in Section 2.3.5. The RQ3 paragraph claims no
literature gap and states no result; the safety layer is kept apart from the policy. Length:
561 words against 600; the corrections add about 30.

## For the candidate

- Paper 3 Section 1.2.5 carries `[VERIFY against Section 1.2.4]` on the same "physical encounter
  trials ... remain rare" clause. O4 resolves it for Paper 3 too: Wang et al. 2025 ran its
  encounters in simulation only.
