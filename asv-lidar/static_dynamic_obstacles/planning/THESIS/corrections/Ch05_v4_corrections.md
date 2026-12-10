# Chapter 5 draft v4: corrections (2026-12-10)

Checked: `D\Ch05_colregs-encounters_v4.md`. AI1-AI4 are applied exactly. The new chapter
introduction, Sections 5.8-5.9 and the chapter summary were checked against Paper 3 rev. R
Sections 4.1, 4.3 and 6.1, `THESIS_FACTS.md` §§4 and 8, `PAPER3_CLAIMS_AND_TABLES.md`,
`00_CURRENT_STATE.md`, `briefs/Ch04_sources/Ch04_static_results.md`, and the code where the
records are silent (`tools/tiers/test_set.py`, `src/scenario.py`, `src/constants.py`).

## What checked out

- Introduction: RQ2 as in the plan; C1-C3 as the plan assigns them; the scope pointers.
- Section 5.8: 135 failures; the coupled figures (0.735, 0.167, 0.077); the coupled crossing
  from port (19 of 51, 16 target and 15 obstacle collisions, SAC 0.490, 0.37-0.67); the
  speed-change breakdown (35, 16, 6 of 150); the noncompliant head-on target (60 of 66, five
  target collisions); the null-encounter figures (71 of 75, 57 engaged, 18 all goals, 4.08 m,
  0.18 m); the room test computed from the map boundary only.
- Section 5.9: v2 (15 L1 being-overtaken starts); the v1 figures; the recurrent PPO seed 1
  collapse (258 of 273 updates); the TQC seed 2 resumption.
- Summary: every figure and claim is in Sections 5.2-5.8.

## Corrections

### AJ1. Section 5.8, the coupled crossing from port

The interpretation can be narrowed with a figure already in Section 5.7.3. Over all crossings,
the three SAC seeds complete crossings from port and from starboard alike (0.741 and 0.743), so
the turn to port does not by itself lower success.

Replace:

> Whether the direction of the turn contributes to the failures, beyond the shared difficulty of the coupled layouts, is not established [CHECK: candidate's interpretation].

With:

> Over all crossings, however, the three SAC seeds complete those from port and from starboard alike, 0.741 and 0.743 (Section 5.7.3), so the turn to port does not by itself lower success; whether it contributes in the coupled layouts, where the panels also take room, is not established.

Facts used (5.8), crossing-from-port row: add "SAC 0.741 (port) and 0.743 (starboard) over all crossings: P3 rev. R Section 4.1; Section 5.7.3."

### AJ2. Section 5.8, the speed change

The sentence already states that the effect is not measured, so the marker can go.

Replace:

> is not measured here [CHECK: candidate's interpretation].

With:

> is not measured here.

### AJ3. Section 5.8, the null-encounter episodes: how the target is placed

A null target is not drawn "never to meet" the own vessel. It is placed 8-15 m away, at a
bearing of 20-160° to either side, on a course within ±20° of the own vessel's and at
0.85-1.15 times the cruise speed. It is accepted only if, with the own vessel holding its
heading at the cruise speed of 0.558 m/s, the projected DCPA is at least 4 m or the CPA falls
outside the episode (`src/scenario.py`, `_place_null`; `src/constants.py`, `NULL_MIN_DCPA` = 4.0,
`class_spawn_range("null")` = (8, 15) m, `CLASS_SPEED_RATIO["null"]` = (0.85, 1.15)).

The deployed policy ran at 0.713 m/s in these episodes (Section 4.7.3), not at 0.558 m/s, and
off its leg, so it could close on a near-parallel target ahead. An engaged encounter in which
the own vessel is the faster is classed as overtaking, which matches the 57 engagements.
Engagement needs a perceived DCPA below 3.75 m (Section 5.3), inside the 4 m placement margin.
This is the likely mechanism, but it is not established episode by episode, and the text
should say so.

Replace:

> whose target is drawn never to meet the own vessel,

With:

> whose target is placed on a near-parallel course at a similar speed, so that its projected closest approach, with the own vessel on its leg at the cruise speed of 0.558 m/s, is at least 4 m or falls outside the episode,

Replace:

> Why a target drawn not to meet the own vessel came within the engagement distance is not established [CHECK: candidate's interpretation].

With:

> The placement assumes the cruise speed, whereas the deployed policy ran at 0.713 m/s in these episodes (Section 4.7.3) and away from its leg, so it could close on a target ahead of it; an encounter in which the own vessel is the faster is classed as overtaking, as all 57 were. That this accounts for each engagement has not been checked episode by episode.

Facts used (5.8), null-encounter row: replace "never meet the own vessel" with "placed 8-15 m away at a bearing of 20-160°, course within ±20°, speed 0.85-1.15 × U_ref, accepted if the projected DCPA (own vessel on its heading at 0.558 m/s) is at least 4 m or the CPA is outside the episode: `src/scenario.py` (`_place_null`); `src/constants.py` (`NULL_MIN_DCPA`, `class_spawn_range`, `CLASS_SPEED_RATIO`). Mean speed 0.713 m/s in the null episodes: `Ch04_static_results.md` §2; Chapter 4 draft v9 Section 4.7.3. Engagement threshold DCPA < 3.75 m: Section 5.3. Mechanism stated as likely, not checked per episode." Remove the null-engagement [CHECK] from the open items.

### AJ4. Section 5.9, test set v3

`tools/tiers/test_set.py` (module docstring) records each version. v3 (2026-10-03) introduced
the generated coupled layouts, because the field runs follow straight survey lanes:
- one third of the episodes of each L1 cell, and two thirds on L2 and L3, became new
  three-panel arrangements, three quarters of them on straight legs;
- 17 slanted basin episodes that keep three panels became straight-leg episodes of the same
  class;
- for balance, overtaking episodes without a static obstacle gave way to episodes without a
  target and to dense overtaking layouts.

v4 (2026-10-04) replaced 67 episodes: 35 solvable only below the clearance margin, 25 decided
before the target can be seen, and 7 unsolvable. Each was replaced by a fresh episode of the
same cell that passes the check.

Replace:

> can solve once the target is first tracked [CHECK: the change made at v3, which `THESIS_FACTS.md` §8 does not record].

With:

> can solve once the target is first tracked: 67 episodes, of which 35 could be solved only below the clearance margin, 25 were decided before the target could be seen and 7 could not be solved at all, each replaced by a fresh episode of the same cell that passes the check. Version 3 had introduced the generated coupled layouts, because the field runs follow straight survey lanes: a third of the episodes on reference layout L1 and two thirds on L2 and L3 became new three-panel arrangements, three quarters of them on straight legs, 17 slanted basin episodes with three panels became straight-leg episodes of the same class, and, for balance, overtaking episodes without a static obstacle gave way to episodes without a target and to dense overtaking layouts.

The chat may reorder the paragraph so that v3 comes before v4, provided the content stays.

Facts used (5.9), test-set row: replace "Change at v3 not recorded: see [CHECK]." with "v3 (2026-10-03) and v4 (2026-10-04, 67 replaced: 35 tight, 25 decided before tracking, 7 unsolvable): `tools/tiers/test_set.py` (module docstring); `THESIS_FACTS.md` §8." Remove the v3 [CHECK] from the open items.

### AJ5. Section 5.9, the reason for replacing COLREGs-VO

The recorded reason (decision S18, 2026-10-20; `00_CURRENT_STATE.md`,
`PAPER3_CLAIMS_AND_TABLES.md`) is the one the draft already gives: the encounter-specific VO
shares the formulation's encounter assessment and narrow-channel convention, so that the
comparison measures the method, not the rule set.

Replace:

> on 20 October 2026 [CHECK: the recorded reason for the replacement]. The replacement reads the formulation's encounter assessment and follows its narrow-channel convention (Section 3.11), so that its comparison with the learned policy isolates the method from the rule set.

With:

> on 20 October 2026. The reason recorded for the replacement is that the encounter-specific VO reads the formulation's encounter assessment and follows its narrow-channel convention (Section 3.11), so that its comparison with the learned policy measures the method, not the rule set.

Facts used (5.9), VO row: replace "Not stated as the reason: see [CHECK]." with "Recorded reason: decision S18, `00_CURRENT_STATE.md` (Comparators) and `PAPER3_CLAIMS_AND_TABLES.md` (velocity-obstacle comparator)." Remove the VO [CHECK] from the open items.

### AJ6. Section 5.9, baseline-v4.3

`PAPER3_CLAIMS_AND_TABLES.md` records the result as SAC seed 0 of baseline-v4.3 on test set
v4: 0.833. The comparison is therefore between two single SAC seed-0 runs on the same test set.

Replace:

> It reached 0.833, against 0.865 for the deployed policy, and was not adopted [CHECK: that 0.833 is the test-set success, as the comparison with 0.865 implies].

With:

> Its SAC seed 0 reached 0.833 on the test set, against 0.865 for the deployed policy, SAC seed 0 of the frozen formulation, and it was not adopted.

Facts used (5.9), baseline-v4.3 row: replace "the set of the 0.833 is not stated in §8: see [CHECK]" with "0.833 is SAC seed 0 on test set v4: `PAPER3_CLAIMS_AND_TABLES.md` (results table)." Remove the v4.3 [CHECK] from the open items.

### AJ7. Section 5.1: COLREGs expanded once

The introduction now expands the abbreviation, so Section 5.1 should not.

Replace:

> The encounter rules of the International Regulations for Preventing Collisions at Sea (COLREGs) {International Maritime Organization, 1972} are written

With:

> The encounter rules of the COLREGs {International Maritime Organization, 1972} are written

Remove the "COLREGs expanded twice" open item.

## Not changed

- The coupled part described as "each with three panels": correct (Chapter 3 Table 3.5,
  three-obstacle layouts).
- The "common reading" paragraph of Section 5.8 is hedged as untested: kept.

## Instruction

Apply AJ1-AJ7 to v4, update the header note, the open items and the word counts (Section 5.8
may run slightly over its 700; trim elsewhere in 5.8 if needed), and save as
`D\Ch05_colregs-encounters_v5.md`.
