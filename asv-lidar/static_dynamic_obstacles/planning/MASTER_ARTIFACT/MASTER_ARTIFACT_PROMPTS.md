# Explainer artifact: edit instructions (kept current)

> **Kept current.** Last updated 2026-12-01 (block H for Section 11). This file holds the next edit instructions for the
> explainer artifact (https://claude.ai/artifact/S1Bm5Lf1199eXx2fC41hYF), each as a block to paste
> into the chat that holds the artifact. The blocks name planning files by path. That chat reads
> them from the synced project, so each push needs a Sync before the next block is sent. Only files
> outside `planning/` are attached. Blocks already applied move to the log at the end.

## 1. State of the artifact

The artifact was last checked on 2026-11-05, at version 1793854625-a135 (14,161 lines), rendered
locally.

- **Built:** Sections 0–10 and 12. Section 11 (field trials) is the only titled placeholder; block H
  builds it.
- **Section 10:** complete (10.1–10.14) on the results data of 2026-10-26:
  - all twelve runs, the deployed policy (SAC seed 0) and both comparators at v2;
  - 10.12, the reward scale audit;
  - 10.13, the safety layer on, presenting the reported layer only.
- **Section 9:** the reported safety layer and the evaluation design, with no result values.
- **Section 4:** at comparators v2, with no flags left.
- **Sections 0 and 1:** framed as a formulation and a deployed policy.
- **Still to come**, read from the data: the COLREGs trajectory snapshots for the deployed policy,
  and the field trials (Section 11, waiting for the field-trial plan).

## 2. Next: block H (Section 11, the field trials)

The field-trial plan is final (2026-12-01). `MASTER_ARTIFACT_FACTS.md` section 7 was rewritten from
`FIELD_TRIALS_PLAN.md`, `FIELD_SESSIONS_PLAN.md`, `FIELD_CALIBRATION_PLAN.md` and the bridge
record. The brief's Section 11 spec was rewritten to match. Needs the commit with both files,
synced. No attachments.

### Block H: Section 11 built; Sections 0, 1 and 10 updated

```
Replace the Section 11 placeholder of the Master Artifact ("Field trials and the vessel–computer link", at present a titled list in secs.js) with the built section, as specified under "### 11. Field trials and the vessel–computer link" in the project's planning/MASTER_ARTIFACT/MASTER_ARTIFACT_BRIEF.md (rewritten 2026-12-01).

Sources:
- the facts: planning/MASTER_ARTIFACT_FACTS.md, section 7 (rewritten 2026-12-01);
- the trial cases' set-up: planning/FIELD_SESSIONS_PLAN.md, sections 8–10. Take only the target's start, heading and speed, and the own ship's start where one is given. Leave out the simulated columns.

Build:
- Put the section in a new module, sec11.js, before secs.js.
- Remove Section 11 from the placeholder list, and its "Later stage" mark from the rail.
- Follow the artifact's existing patterns: H2 subsections, figures, widgets with .seg controls, T(), AB() and XS(), the "In this section" box and three takeaways.
- It must work in light and dark mode, at 375 px and by keyboard.

Rules for the section (the brief's list):
- no field result exists, and none is estimated;
- no simulated outcome from the case tables is shown;
- the trial cases are named by layout and encounter, with nothing said about how they were chosen;
- the safety layer runs in shadow mode only on the water;
- the ground truth is known to the operators and never reaches the policy;
- open items are marked as open.

Subsections 11.1–11.9 as the brief lists them, with three widgets:
- the link animation (11.2);
- the case viewer (11.6);
- the session timeline (11.7).

Then these edits elsewhere:
1. Section 1, contribution 5: "The trial design is still to come [TBD: field-trial design (target vessel, encounter types, layouts, number of runs)]." → "The trial design is fixed (" + XS(11) + "); the trials themselves are still to come."
2. Section 0: "Section 11 is being written in a later stage; its page already lists what it will contain." → "Section 11 describes the field trials, whose results are still to come."
3. Section 10, the status board's field-trials card: "Paper 2’s basin trials and the vessel–computer link, in Section 11; Paper 3’s physical encounter trials are planned." → "The trial design and the vessel–computer link are in Section 11; the trials' results are still to come."
4. 10.14 Still to come, the field-trials item: "The field trials: Paper 2’s basin trials and the vessel–computer link are in Section 11; Paper 3’s physical encounter trials are planned." → "The field trials' results: the trials are described in Section 11 and have not run yet."
5. Search every other section for statements that the trial design is open, or that Section 11 is a placeholder, and update them the same way. If a quoted string above has changed, update its present equivalent.
6. Nomenclature: register the new terms, with Section 11 as first use: shadow mode (unless already registered), ROS 2 relay, pose sync, virtual hull, closed-loop twin, run validity. Register the abbreviations used: UDP, ROS, IMU.

Then check:
- no field result and no simulated case outcome appear anywhere;
- every number in Section 11 is in facts section 7 or in the set-up columns of the case tables;
- the case viewer draws each of the 15 cases at scale, on its layout and leg;
- the rail and pager reach Section 11;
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
