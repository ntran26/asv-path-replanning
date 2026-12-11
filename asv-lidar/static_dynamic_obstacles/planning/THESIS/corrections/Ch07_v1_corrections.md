# Chapter 7 draft v1: corrections (2026-12-11)

Checked: `D\Ch07_deployment-bridge_v1.md` (Sections 7.1-7.4), against:
- the condensed bridge record and Paper 3 Section 5.1;
- the lab session Results (`field_deployment/DYNAMIC/LAB_SESSION_2026-12-01.md`);
- the Paper 3 code (`src/constants.py`, `field_deployment/DYNAMIC/p3_bridge.py`);
- Chapter 3 v11.

Corrections are numbered AO1-AO4.

## What checked out

- Every figure in Sections 7.1-7.4 matches the record:
  - the line formats and the stream's 2 Hz and 15-30 % loss;
  - the relay rates;
  - the 0.4 s rule and the 0.49/0.59 s intervals;
  - the hash check;
  - the pose layouts and why the November layout was adopted;
  - the LiDAR at 0.63 m facing aft;
  - the pose-source jump and drift figures;
  - the February ego-motion figures;
  - the heading creep;
  - the S2 mapping;
  - the zero commands, the goal stop and the operator stop.
- The cross-references are right:
  - Eq. (3.1) for the compass convention;
  - Eq. (3.8), δ_c = −40° · a_δ and n_c = clip(6 + 6a_n, 0, 12);
  - the 20°/s bridge limiter not applied in simulation (Chapter 3 Table 3.1);
  - no beam dropout in training (Section 3.6);
  - truth only in the physical reward terms (Section 3.6);
  - Sections 4.2-4.3 and 5.2-5.5.
- The scope rules are kept:
  - bench and lab results are marked as such;
  - Paper 2 is cited only for its study;
  - the open items are stated as open;
  - commands and option names stay in the facts lists.

## Corrections

**AO1. Section 7.3, stale frames (resolves the note).** The 443 of 1,085 figure in Chapter 3
comes from `src/constants.py` (comment on `MEASURED_POSE_STALE_PROB`, from
`bluefin/REVIEW.md` section 3.4):
- The bridge as run in July latched the pose line, and the LiDAR line sometimes arrived
  first, so 443 of 1,085 frames used the previous frame's pose.
- The pose synchronisation was added to the July bridge's code afterwards. The Paper 3 bridge
  copied it unchanged.
- Replayed through every July log, it gives 0 of 1,085 stale frames, at 6 ms worst added
  latency.

The two chapters agree once this is stated. As drafted, "the synchronisation logic of the July
bridge" reads as if the July runs had it.

Replace:
> Each LiDAR frame is paired with its own pose line, by the synchronisation logic of the July bridge, copied unchanged.

With:
> Each LiDAR frame is paired with its own pose line. The bridge that ran in July 2026 used the latest pose line it held, and because the LiDAR line sometimes arrived first, 443 of its 1,085 frames were computed with the previous frame's pose. The synchronisation logic added to that bridge afterwards, and copied unchanged into the present one, waits for each frame's own pose: replayed through every July log, none of the 1,085 frames is stale, at a worst added latency of 6 ms. Training therefore used no staleness (Section 3.6).

Add to the 7.3 facts list:
> - July stale frames 443 of 1,085 (pose line latched, LiDAR line sometimes first); synchronisation added afterwards; 0 of 1,085 in replay, 6 ms worst added latency; training staleness 0: `src/constants.py` (`MEASURED_POSE_STALE_PROB`, `POSE_STALE_PROB` and comment, from `bluefin/REVIEW.md` §3.4); Chapter 3 draft v11 Section 3.6.

**AO2. Section 7.4, the rudder check (resolves the [CHECK]).** The lab record gives the lines
sent. The bridge command −100 % went out as `$CMD,100.00,0.00` and turned the rudder to port;
+100 % went out as `$CMD,-100.00,0.00` and turned it to starboard. The percentages are
therefore the bridge's commands. This agrees with Eq. (3.8): a positive a_δ turns to starboard.

Replace:
> and the sign of −1 was kept [CHECK: whether these percentages are the bridge command or the value sent to the vessel].

With:
> and the sign of −1 was kept. The percentages are the bridge's commands, sent to the vessel with their sign reversed, in agreement with Eq. (3.8), under which a positive $a_\delta$ turns to starboard.

In the 7.4 facts list, replace "Which quantity the percentages refer to is not stated in the
record: [CHECK]." with:
> Bridge command −100 % sent as `$CMD,100.00,0.00` (port), +100 % as `$CMD,-100.00,0.00` (starboard): `LAB_SESSION_2026-12-01.md` Results (C2_3).

**AO3. Section 7.2, reward on the vessel (resolves the [CHECK]).** The adapter's own note
says: "Nothing is simulated: no physics, no targets, no reward" (`p3_bridge.py`, `LiveEnv`).
The clause stays.

In the 7.2 facts list, replace "\"No reward to compute on the vessel\": drafting statement
(the bridge runs no episode scoring); [CHECK: whether the bridge computes or logs reward
terms]." with:
> No reward computed on the vessel: `field_deployment/DYNAMIC/p3_bridge.py` (`LiveEnv` docstring: "no physics, no targets, no reward").

**AO4. Notes for the candidate.**
- Delete the notes on stale frames, the rudder confirmation and the reward. They are resolved
  by AO1-AO3.
- In the note "Pose source in Chapter 3", add: "Answered: Chapter 3 Section 3.1 is corrected at
  its next round to say that the pose comes from the vessel's SLAM or its filtered odometry,
  the source and frame chosen before the trials (Section 7.3)."
- Keep the notes on the word counts, the aft mask and the software references.

## Not changed

- Section 7.3 is 908 words against 850, and AO1 adds about 60. The group's total stays within
  its budget. Shorten only if the chapter total is exceeded after the second group.
- "So that the vessel's side needed no change" (7.1): kept as a reading.

## Instruction

**Superseded.** Draft v2 was saved to the first form of this instruction. The restructuring is
now in `Ch07_v2_corrections.md`.

**Changed on 2026-12-11.** The bridge is now Section 7.1 of the field chapter, Chapter 7
(`Ch07_BRIEF.md`, re-issued the same day; `corrections/Renumbering_2026-12-11.md`).

1. Apply AO1-AO4.
2. Restructure the four sections as one section with subsections:
   - Section 7.1, "The deployment bridge";
   - 7.1.1 The system and the link;
   - 7.1.2 The observation adapter;
   - 7.1.3 Pose, ego motion and stale frames;
   - 7.1.4 Command mapping and stops.
3. Condense them to the budgets of `Ch07_BRIEF.md` section 3, 1,750 words in all, with the
   priorities given there. Change "in Chapter 8" to "later in this chapter" (draft v1 line 47).
4. Draft the opening paragraph of Section 7.1 and subsections 7.1.5-7.1.7, to the brief.
5. There is no "open before the trials" subsection: those items go to the gate later in the
   chapter.
6. Draft no chapter introduction or summary yet.
7. Save as `D\Ch07_field-validation_v2.md`. Set the header to "Draft v2, 11 December 2026:
   Section 7.1 (the deployment bridge); the field sections follow after the trials" and add
   "Corrections applied: `Ch07_v1_corrections.md` (AO1-AO4)". Update the word counts.
