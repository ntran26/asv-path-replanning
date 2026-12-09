# Explainer artifact: edit instructions (kept current)

> **Kept current.** Last updated 2026-12-10 (block I: Section 11 brought to the field plans of 2026-12-08). This file holds the next edit instructions for the
> explainer artifact (https://claude.ai/artifact/S1Bm5Lf1199eXx2fC41hYF), each as a block to paste
> into the chat that holds the artifact. The blocks name planning files by path. That chat reads
> them from the synced project, so each push needs a Sync before the next block is sent. Only files
> outside `planning/` are attached. Blocks already applied move to the log at the end.

## 1. State of the artifact

Last checked on 2026-12-10, at version 1796100043-58c9 (14,617 lines). Section 11 was read in the
source; the page was not rendered.

- **Built:** Sections 0–12. Block H built Section 11 (field trials) from the facts of 2026-12-01.
- **Section 11:** the design, the link and the status, with no field result and no simulated case
  outcome. Out of date against the field plans of 2026-12-08 and the lab session of 2026-12-03;
  block I updates it.
- **Section 10:** complete (10.1–10.14) on the results data of 2026-10-26:
  - all twelve runs, the deployed policy (SAC seed 0) and both comparators at v2;
  - 10.12, the reward scale audit;
  - 10.13, the safety layer on, presenting the reported layer only.
  - Regenerated on 2026-12-10: identical apart from the date, so no data refresh is needed.
- **Section 9:** the reported safety layer and the evaluation design, with no result values.
- **Section 4:** at comparators v2, with no flags left.
- **Sections 0 and 1:** framed as a formulation and a deployed policy.
- **Still to come**, read from the data: the COLREGs trajectory snapshots for the deployed policy,
  and the field trials' results.

## 2. Next: block I (Section 11 to the field plans of 2026-12-08)

`MASTER_ARTIFACT_FACTS.md` section 7 was updated on 2026-12-10 from:
- the lab session of 2026-12-03;
- `field_deployment/DYNAMIC/FIELD_TRIALS_SESSIONS.md` (the trials in one-hour bookings, gates
  G-1 to G-12) and `POOL_SESSION_S1.md` (the next pool session);
- the conditional place of the sim-to-field comparison in Paper 3 (claims C-18 and C-19,
  2026-12-09).

The facts also carry the X_δ rounding fix (0.116498 → 0.116). The brief's Section 11 spec was
updated to match. Needs the commit with both files, synced. No attachments: the field files'
points are copied into the facts.

### Block I: Section 11 updated; X_δ and two small fixes

```
Update Section 11 of the Master Artifact (sec11.js) to planning/MASTER_ARTIFACT_FACTS.md section 7, updated on 2026-12-10, following the Section 11 spec in planning/MASTER_ARTIFACT/MASTER_ARTIFACT_BRIEF.md (updated 2026-12-10).

Keep the section's rules, with two added:
- the lab sessions' numbers are about the link and its timing; the policy's commands in the lab are not described as behavior;
- the sim-to-field comparison is described as planned, with its conditional place in the paper stated.

Edits in sec11.js:

1. Status, in the box at the top and in 11.9: as of 2026-12-10.
   - Calibration is under way: D0 on 2026-11-26, and lab sessions on 2026-12-01 and 2026-12-03.
   - The procedure for one-hour pool bookings is written.
   - No trial run has taken place.
   - In 11.9, mark "the bridge on the relay's stream, with the LiDAR working" as done (2026-12-03), and replace the open items with those of facts 7.9.

2. 11.1, the fixed-settings table (facts 7.2):
   - add the rows Telemetry, Start frame, End of a run and Recording;
   - change the Physical safety row to the four stops in order of use;
   - change the Map row.

3. 11.2, the link (facts 7.3):
   - The relay is the route for the trials, and the direct link is Paper 2's. Move the D0 finding (2 Hz resample, no IMU lines, 15–30 % of LiDAR lines lost) from 11.9 to here, as the reason for the relay route.
   - The link animation:
     - the route control offers the relay first, as the default, and the direct link second;
     - the relay box loses its "optional" label;
     - the line rates follow the route: through the relay, poses 50 per second and a LiDAR line every 0.5 s; on the direct link, one pair every 0.5 s.
   - Registration: the bridge sends START to the stream's port, which is the vessel side on the direct link, or the relay.
   - Add the lab checks of 2026-12-03:
     - the relay checked against the vessel's recording;
     - the bridge's timing, without and with sending;
     - the rudder and propeller following the commands;
     - the IMU finding;
     - the note that the policy's commands in the lab say nothing about its behavior in the basin.

4. 11.4, the safety layer on the water: the physical safety is the stops in order of use, and the full-astern key waits for gate G-5.

5. 11.5, the target and ground truth:
   - the target driver and the speed table per throttle setting (pending);
   - the ground-truth method is gate G-9.

6. 11.6, the trial cases:
   - add each case's release offset (facts 7.6) to the case viewer's readout;
   - the no-target runs are on the open leg and on each layout's leg.

7. 11.7, procedure and sessions (facts 7.7):
   - The opening sentence: calibration first, then the trials in pool bookings of about one hour. This replaces "three trial sessions of about 4 h each".
   - The timeline, with its status dated 2026-12-10:
     - D0, done 2026-11-26;
     - Lab, done 2026-12-01;
     - Lab, done 2026-12-03;
     - Pool, next: the S1 core, the pose source, and the policy on a 12 m leg with no obstacle and no target;
     - the rest of S1;
     - S2;
     - T1 (3–4 bookings), T2 (3–4 bookings), T3 (4 bookings).
     Pre-registration moves into the gates.
   - Add:
     - a booking;
     - the four roles;
     - one run: the release counted from the bridge's first decision until a release gate exists, the goal stop and the far wall;
     - the abort criteria.
   - Run validity is unchanged; invalid runs are repeated if time allows.
   - Runs: 3 valid runs per case aimed for, 2 the minimum; about 45 case runs and 6 no-target runs over 10–12 bookings.
   - The gates G-1 to G-12 as a table, each marked open. For G-10: scripts written, definitions to confirm.

8. 11.8:
   - the closed-loop twin runs in both the training model and the calibrated model;
   - add the "In the paper" paragraph of facts 7.8.

9. The takeaways:
   - the link goes through the ROS 2 relay;
   - the trials run in one-hour bookings;
   - no trial has run.

10. Nomenclature: register "pose source", "goal stop" and "release gate" as terms, with Section 11 as first use, only if they are used as terms. Register SLAM as an abbreviation if it is used.

Elsewhere:

11. Section 3, the identified parameter table: X_δ 0.117 → 0.116 (0.116498 rounded to three decimals). Change it wherever 0.117 is given for X_δ.

12. Section 12, the takeaways: "as cited in Sections 0 to 8 and 10" → "as cited in Sections 0 to 11".

13. Search Sections 0, 1 and 10 for anything that says:
    - the trials run in sessions of about 4 h;
    - the relay is optional;
    - the bridge on the relay's stream is untested.
    Bring each one in line with facts section 7.

Then check:
- no field result and no simulated case outcome appear anywhere, and no lab number is presented as the policy's behavior;
- every number in Section 11 is in facts section 7 or in the set-up columns of the case tables;
- the link animation works on both routes, by keyboard and at 375 px;
- the timeline has every session, each in the right state;
- light and dark mode work;
- the console is clean.
```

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
