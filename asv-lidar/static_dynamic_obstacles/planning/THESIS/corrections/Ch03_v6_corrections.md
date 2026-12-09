# Chapter 3, v6 corrections (Section 3.11), 2026-12-09

Fact check of `Ch03_vessel-simulation-learning_v6.md`, Section 3.11, and of the T1-T4 changes.
Checked against:
- the brief and its sources (Paper 3 Sections 3.3-3.4 and Table 10; Appendix E; Additional
  Material Tables S11-S16, as sources only);
- `THESIS_FACTS.md` sections 3 and 9, `CURRICULUM_AND_DATA_BRIEF.md` sections 2 and 5,
  `REFERENCES.md` ("Paper 3 numbering");
- the test-set definition (`results/test_set/v4/definition.csv` and `definition.json`) and the
  seed namespaces in the code (`src/constants.py`, `src/paper2_set.py`).

Apply the corrections exactly and save v7. Line numbers refer to v6. Then draft the chapter
introduction and the chapter summary.

**What checked out.**
- T1, T2 and T4 are applied as written, with Facts rows 383, 388 and 432 updated. T3 is applied
  except for one full stop (U1).
- The validation set: 270 = 120 decoupled (20 per type, stage-5 setting) + 150 coupled
  (20 + 5 × (20 + 6)); its uses; the space-time solvability check.
- The test set: 1,000 held out; v4 and its digest, given once; 664 decoupled and 336 coupled;
  156 constant-speed, 150 varying-speed and 30 no-target coupled episodes; 228 motif episodes
  and 108 on L1-L3. The class counts (301, of which 166 from port and 135 from starboard; 243;
  211; 140; 75; 30) sum to 1,000 and match `definition.csv`.
- The feasibility check: 574 manoeuvres, the −70° to +70° and −1 to +1 ranges, holds of 4, 8
  and 14 s, the start about 2 s in, the 0.2 m clearance, and the 67 episodes replaced.
- Table 3.5 against Paper 3 Table 10, apart from the decoupled row (U4).
- The reactive target's rule and settings; the noncompliant head-on target; the coupled
  targets' single speed change.
- The metrics; the snapshots against track-based rule conditions, with no per-rule rates;
  three-seed means with the seed range; pooled rates; interquartile means; the 0.05 threshold
  (`THESIS_FACTS.md` section 9); the stratified bootstrap in Appendix G.
- The comparators:
  - the onboard inputs and the actuator limits (Table S11);
  - the 2.5 m look-ahead;
  - LOS-DWA's 9 m and 1.0 m engagement, 16 s prediction with the rudder delay and servo lag,
    the 0.20 m gap, the five score terms, and the kept defaults ("scored the same", Table S15);
  - the encounter-specific VO's ±90° at five speeds, 20 s sweep, 0.20 m hull gap, passing-side
    constraint and course-change weight 0.3 to 0.8 (Table S13).
- Citation keys: {Fossen, 2021}, {Fossen, 2003}, {Fox, 1997}, {Thyri, 2022}[ES-VO],
  {Fiorini, 1998}, {Kuwata, 2014}, {Agarwal, 2021}, {Patterson, 2024}. No Additional Material
  is cited in the text or captions; Tables S11, S14-S16 appear only in the Facts lists.
- No test-set or comparator result is stated.

## Corrections

**U1. Missing full stop (line 404).** T3 removed the marker together with the full stop.
- Replace: "to twice the cruise setting Slowing down"
- With: "to twice the cruise setting. Slowing down"

**U2. What a seed fixes (line 473).** The generator seed fixes the scenario. Each episode is
also run with its own run seed (`episode_seed` in `definition.csv`: from 400,000 for the
decoupled part and from 470,000 for the coupled part). The run seed is separate from the
generator namespaces (`src/constants.py`; `src/paper2_set.py`, `SEED_BASE = 310_000`). The
sentence should name the scenario.
- Replace: "Because an episode is a seed passed through a deterministic generator, the sets are
  defined by seed ranges:"
- With: "Because the generator is deterministic, a scenario is fixed by its seed, and the sets are
  defined by seed ranges:"
- In "Facts used (3.11)", row 504, after "Additional Material Table S16 (source only)", add:
  "; scenario seeds from the generator namespaces (`src/constants.py`, `SEED_NAMESPACES`;
  `src/paper2_set.py`, `SEED_BASE = 310_000`), distinct from the run seed of each test episode
  (`episode_seed` in `results/test_set/v4/definition.csv`), which Appendix E lists
  (checked 2026-12-09)".

**U3. What the feasibility check removes (line 479).** The library is finite: an episode that
none of its 574 manoeuvres completes might still be solvable by another controller. The draft's
sentence before it says the check shows a solution exists; the converse holds only for the
library.
- Replace: "it removes only the episodes that no controller could complete once the target is
  first tracked."
- With: "it removes only the episodes that none of its manoeuvres could complete once the target
  is first tracked."
- In "Facts used (3.11)", replace row 513 with: "Removes the episodes that no manoeuvre of the
  library completes (a finite library does not show that no controller could):
  `THESIS_FACTS.md` §3 ("no manoeuvre can solve"); `src/oracle_feasibility.py`;
  `CURRICULUM_AND_DATA_BRIEF.md` §5.2 ("the fairness check"); P3 rev09Dec Section 3.4.1."
  (`THESIS_FACTS.md` section 8, test set versions, was corrected to the same wording.)

**U4. Each decoupled scenario has one target behaviour (lines 487 and 490).** The decoupled part
holds 664 distinct scenarios, each once. The trimming collapsed twins, that is, the same
scenario with only the target's behaviour changed (`CURRICULUM_AND_DATA_BRIEF.md` section 5.2).
`definition.csv` gives 340 constant-velocity, 258 reactive and 66 noncompliant head-on episodes
(664 distinct `origin_id`). "The same scenarios are run with three targets" would mean every
scenario three times.
- In Table 3.5, replace: "with constant-velocity targets and, in the same scenarios, reactive
  and noncompliant head-on targets; near-duplicates removed"
- With: "each with one target: constant-velocity (340), reactive (258) or, in head-on
  encounters, noncompliant (66); near-duplicates removed"
- In the text, replace: "In the decoupled part, the same scenarios are run with three targets:
  one that holds a constant velocity; a reactive one that avoids"
- With: "In the decoupled part, each scenario appears once, with one of three targets: one that
  holds a constant velocity (340 episodes); a reactive one (258) that avoids"
- Replace: "and, in head-on encounters, a noncompliant one that turns to port"
- With: "and, in head-on encounters, a noncompliant one (66) that turns to port"
- In "Facts used (3.11)", after row 515, add: "- Each decoupled scenario once, with one target
  behaviour (twins collapsed in the trimming): constant velocity 340, reactive 258,
  noncompliant 66 (head-on, basin and channel); 664 distinct scenarios:
  `results/test_set/v4/definition.csv` (`variant` and `origin_id` columns, counted
  2026-12-09); `CURRICULUM_AND_DATA_BRIEF.md` §5.2 (Trimming)."

**U5. LOS-DWA's 56 candidates (line 496).** The 56 candidates are not combinations of set-point
and speed alone, which would give 9 × 3 = 27. They are nine yaw-rate set-points at three speeds,
each held for 3 or 6 s (54), plus LOS heading control at two speeds (Table S15).
- Replace: "it simulates 56 candidate combinations of yaw-rate set-point and speed for 16 s
  through the identified vessel model"
- With: "it simulates 56 candidates for 16 s through the identified vessel model, namely nine
  yaw-rate set-points at three speeds, each held for 3 or 6 s, and LOS heading control at two
  speeds"
- In "Facts used (3.11)", row 523, replace "56 candidates (yaw-rate set-points and speeds)" with
  "56 candidates (9 yaw-rate set-points × 3 speeds × holds of 3 and 6 s, plus LOS-PID at 2
  speeds: Additional Material Table S15, source only)".

**U6. The VO cost's clearance term (line 498).** Paper 3 Section 3.3 names "static clearance".
Clearance to the target is not a cost term: it is the hard 0.20 m gap.
- Replace: "course deviation, speed loss, domain intrusion, course change and clearance."
- With: "course deviation, speed loss, domain intrusion, course change and clearance to static
  obstacles."

## Not changed

- The word count of 1,035 against 1,000 is acceptable; U4 and U5 add about 30 words.
- The citation syntax: Chapter 3 writes `{Fossen, 2021; Fossen, 2003}`, while Chapter 2 writes
  adjacent braces. EndNote reads both; this can be unified at formatting.
- "Its defaults were kept, because a coordinate-descent search found no setting that scored
  better" matches Table S15 ("scored the same as the defaults").
- "Every policy and comparator is evaluated on ... two fixed sets": the comparators are tuned on
  the validation set and evaluated on the test set, as the comparators paragraph says.

## Next

- Header of v7: list `Ch03_v6_corrections.md` (U1-U6).
- Chapter introduction: the opening of the chapter, before 3.1. It states what the chapter
  sets up (the vessel and its identified model, the simulator and its randomisation, the
  learners and their training, the evaluation design), so that Chapters 4-8 can report results
  against it. No results.
- Chapter summary: three to five sentences, as `Ch03_BRIEF.md` describes (the vessel and its
  model, with what is identified and what is assumed; the simulator and training; the
  evaluation design; Chapter 4 begins the results with path following and static obstacles).
  No new facts and no citations beyond those in the chapter.

## For the candidate

- Paper 3 Table 10, decoupled row (and Appendix E Table A4): "with constant-velocity targets and,
  in the same scenarios, reactive targets and noncompliant head-on targets" reads as every
  scenario run three times. The test set holds each scenario once (340, 258 and 66). "With
  constant-velocity, reactive or noncompliant head-on targets" would match.
- Paper 3 Section 3.3: "56 candidate yaw-rate set-points and speeds" also counts the hold times
  and the two LOS-PID candidates (Table S15).
