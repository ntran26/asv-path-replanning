# Chapter 6 draft v2: corrections (2026-12-11)

Checked: `D\Ch06_runtime-safety-layer_v2.md` (the complete chapter), against:
- Paper 3 rev. R;
- the condensed record;
- `results/safety_dev/testset_v4_main/reports/ts4_final/report.md`;
- `planning/FIELD_CALIBRATION_PLAN.md`;
- `THESIS_PLAN.md`;
- Chapter 5 v5;
- `REFERENCES.md` and `REFERENCE_LIST.md` (the Referencing manager's list, 2026-12-11).

Corrections are numbered AN1-AN6.

## What checked out

- AM1-AM5 are applied as written.
- The figures in Table 6.2 and Section 6.5 match Paper 3 Table 13 and the final report, and the
  arithmetic holds:
  - 868 + 70 + 9 + 52 + 1 = 1,000;
  - 39 + 32 + 3 = 74 removed, with 9 added, a net of −65;
  - 20 + 9 + 6 + 1 = 36 goals lost;
  - 35 of the 74 removed end in a stop or strike;
  - the braking figures are 1.06 m and 2.12 s.
- The validation figures, the registered prediction and its non-fulfilment are stated
  correctly.
- The run-time figures match `FIELD_CALIBRATION_PLAN.md` (P-10, T-14), and July 2026 is the
  right year for the logs.
- C4 is worded as in `THESIS_PLAN.md` section 2.
- Development on the test set is worded as in Paper 3.
- The one-layer rule is kept: no version labels, no other configuration and no design
  history.
- The wording rules are kept. The goals are a side result; there is no "raises success" and no
  guarantee; strikes are reported apart.

## Corrections

**AN1. Chapter introduction, section pointer.** The deployed policy's test results are in
Section 5.7 (Table 5.3). Section 5.8 is the failure analysis.

Replace:
> reaches the goal in 865 of the 1,000 test episodes and collides in the other 135 (Section 5.8).

With:
> reaches the goal in 865 of the 1,000 test episodes and collides in the other 135 (Section 5.7).

In the introduction's facts list, change "Chapter 5 draft v5 Section 5.8" to "Section 5.7 (Table 5.3)".

**AN2. Chapter introduction, the reward bound.** Chapter 5 Section 5.6 ("Bound and preference")
states a narrower property: the COLREGs group costs at most 180 over 20 decisions, less than
the 300 of a collision. So a collision that follows the rules scores worse than a near miss that
departs from them. "Bounds every term, so that a collision always scores worse than a near miss"
overstates this. "Flies" is also not a word for a vessel.

Replace:
> Its reward bounds every term, so that a collision always scores worse than a near miss, but that is a property of the reward, not a guarantee about the trajectories a trained policy flies (Section 5.6).

With:
> Its reward is bounded so that a collision always scores worse than a near miss that departs from the rules, but that is a property of the reward, not a guarantee about the trajectories a trained policy follows (Section 5.6).

**AN3. Section 6.3, "Unchecked branches", an overstated claim.**
- What the record supports: on the validation set, most of the contacts that the filter alone
  failed to prevent ended after runs of unchecked decisions (`SAFETY_V21_PLAN.md` section 3).
- What is not recorded: a breakdown of the reported layer's 70 test-set collisions by what came
  before them.
- Contacts after a committed stop, while the vessel brakes or drifts, also count as own-vessel
  collisions (Section 6.5).
- The condensed record's wording ("Collisions follow runs of decisions ...") overstated this
  and has been corrected (record section 3).

Replace:
> The own-vessel collisions that remain with the layer on follow runs of such decisions, at which the policy's command is executed with no plan behind it.

With:
> On the validation set, most of the contacts that the filter failed to prevent followed runs of such decisions, at which the policy's command is executed with no plan behind it.

In the 6.3 facts list, change the source of that sentence to "record section 3 ('Where the
stop comes in'), from `SAFETY_V21_PLAN.md` section 3 (filter alone, validation set; no count
given in the text)".

**AN4. Section 6.6, "Why collisions remain", the same overstated claim.**

Replace:
> The 70 collisions that remain follow decisions without a checked plan (Section 6.3), and the records trace them to limitations that act together:

With:
> The records trace the collisions that remain to limitations that act together:

In the 6.6 facts list, delete "Remaining collisions follow decisions without a checked plan:
record §3 (Where the stop comes in). 70 remaining: Table 6.2."

**AN5. Section 6.6, the safety-literature citations** (`REFERENCE_LIST.md` F3 and F4).
- Bastani's published version is the 2021 American Control Conference, so the key is
  `{Bastani, 2021}`, still a [NEW REF] until its full text is read.
- `{Chen, 2021}` and `{Ames, 2017}` are now in `REFERENCES.md`. Chen's claim was checked
  against its abstract.
- "Certified safe set" is not Ames et al.'s term. The paper states safety as forward invariance
  of a set.
- Wabersich and Zeilinger (2021, *Automatica*) stays a [NEW REF] until its full text is read.

Replace:
> Predictive safety filters require a terminal safe set [NEW REF: Wabersich, 2021], backup controllers and backup control barrier functions require a backup that keeps the system safe indefinitely [NEW REF: Bastani, 2020; NEW REF: Chen, 2021], and control barrier functions require a certified safe set [NEW REF: Ames, 2017].

With:
> Predictive safety filters require a terminal safe set [NEW REF: Wabersich, 2021]; model predictive shielding requires a backup policy that keeps the system safe indefinitely [NEW REF: Bastani, 2021], and backup control barrier functions a backup policy whose control invariant set keeps it safe {Chen, 2021}; and control barrier functions require a barrier function whose conditions make the safe set forward invariant {Ames, 2017}.

In "Open items in this version", replace the "[NEW REF] proposals (Section 6.6)" bullet with:
> - **[NEW REF] (Section 6.6).** Wabersich and Zeilinger (2021, *Automatica* 129, 109597) and Bastani (2021, ACC, 3488–3494) wait for their full texts to confirm the claims (`REFERENCE_LIST.md`). `{Chen, 2021}` and `{Ames, 2017}` are in `REFERENCES.md`.

**AN6. Section 6.5, "Cost".** 36.1 % is more than a third.

Replace:
> A third of the episodes thus carry at least one command that the policy did not choose,

With:
> More than a third of the episodes thus carry at least one command that the policy did not choose,

## Not changed

- "(Section 5.8)" after "the coupled episodes, where the encounter and the panels meet": kept.
  Section 5.8 is where Chapter 5 discusses the coupled failures.
- The permanence of the stop and the COLREGs text: still open, as listed.
- Budgets: the chapter is 4,495 of 6,000 words. Figure 6.2, once its episode is chosen, is the
  intended use of the remainder (Sections 6.3 and 6.5). No padding before then.

## Instruction

Apply AN1-AN6 and save as `D\Ch06_runtime-safety-layer_v3.md`. Set the header to "Draft v3, 11
December 2026" and add "Corrections applied: `Ch06_v2_corrections.md` (AN1-AN6)". Update the
word counts for the sections that changed.
