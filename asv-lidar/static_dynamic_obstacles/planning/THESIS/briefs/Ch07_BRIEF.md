# Field chapter brief (Chapter 6): Field validation and simulation-to-field transfer, Section 6.1 The deployment bridge (2026-12-11)

**Chat:** `Ch07 Deployment bridge`, the chat already in use.
**Budget:** Section 6.1, 4,000 words; the whole chapter, 11,500.
**Draft file:** `D\Ch06_field-validation_vK.md` from v4. Drafts v1 and v2 are
`D\Ch07_deployment-bridge_vK.md`, and v3 is `D\Ch07_field-validation_v3.md`.

**Change of 2026-12-11.** At the user's decision, the deployment bridge is no longer a chapter
of its own. It is the first section of the field chapter. A second merge the same day moved the
runtime safety layer into Chapter 5 (Section 5.9). The field chapter is therefore Chapter 6,
the bridge is Section 6.1, discussion and conclusions is Chapter 7, and the thesis has seven
chapters. This file keeps its name, `Ch07_BRIEF.md`. Draft v3 was saved as
`D\Ch07_field-validation_v3.md`, still numbered as Chapter 7; from v4 the drafts are
`D\Ch06_field-validation_vK.md`.

Section 6.1 describes how the deployed policy is run on the Bluefin without retraining or
modification. It covers:
- the link to the vessel;
- the observation adapter that lets the simulator's own perception and observation code run on
  measured data;
- the conventions at the boundary between simulation and field;
- the command mapping;
- the safety layer in shadow mode;
- logging;
- the verification on the bench and in the lab.

It supports the bench part of C-15 (the policy runs unchanged).

Sections 6.2 onward are the field programme: calibration, protocol and gate, scenario families,
results and the gap. They are briefed after the trials. The chapter introduction and summary
are drafted with them.

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\briefs\Ch07_sources\Ch07_bridge_record.md`: the condensed bridge record:
   - the system and the link (the vessel's UDP stream and the ROS 2 relay);
   - the adapter;
   - the conventions, pose and ego motion;
   - commands and stops;
   - the safety layer on the bridge;
   - logging;
   - verification;
   - open items.
   Every number in it names its source file.
2. `P\THESIS\briefs\Ch07_sources\P3_rev09Dec_Section5.1.md`: Paper 3 Section 5.1 (platform and
   set-up), with its [PENDING] markers as they stand.
3. `P\THESIS\THESIS_FACTS.md` sections 2, 6, 7, 9 and 10.
4. `P\THESIS\THESIS_PLAN.md` section 3, Chapter 6 (item 1 is this section).
5. The latest drafts of Chapters 3 and 5, for terms, symbols and section numbers:
   - Chapter 3: the vessel and its sensors (Section 3.1), the action mapping Eq. (3.8)
     (Section 3.2), perception and the staleness model (Section 3.6).
   - Chapter 5: the tracker, the encounter features and the stopping test (Sections 5.4-5.5).
   - Chapter 5 Section 5.9: the safety layer (`Ch05_colregs-encounters_v6.md` once saved;
     until then Chapter 6 draft v3, whose Sections 6.1-6.6 become 5.9.1-5.9.5).

## 2. Rules for this section

These add to the project instructions.

- **Scope.**
  - Section 6.1 covers the bridge, the link and the bench and lab checks.
  - The calibration sessions, the gate before the trials and the trials are later sections of
    the same chapter. Point to them as "later in this chapter" until their numbers are fixed.
  - Facts from the data-collection session of 2026-11-26 that define the link are used here:
    the vessel's UDP stream, the pose layout and the frame of the pose. Its manoeuvre data is
    not.
- **Open items.**
  - Items still open before the trials (record section 8) are named in Section 6.1 only where
    the text needs them, for example where the pose source is described.
  - They are listed in full at the gate before the trials, in the protocol section of this
    chapter. Section 6.1 has no "open issues" subsection.
  - Do not predict their outcome.
- **Bench and lab are not field results.** Say so where they are given, as Paper 3 does. The
  lab runs had the vessel on its stand, not on the water.
- **Paper 2 code is not a source.** What the bridge keeps from the July 2026 bridge is stated
  from the Paper 3 documents (record section 1). Paper 2 is cited for its published method and
  field set-up only: `{Tran, 2026}[Drones]`, as in Chapter 3.
- **The safety layer.**
  - Describe it as Section 5.9 does: the one reported layer, no version labels in the text.
  - On the water it runs in shadow mode. Active mode exists in the bridge, but is not used: the
    layer does not meet the run-time limit and the reversing of the ESC is unconfirmed (record
    sections 5 and 8).
  - Never write that the layer protects the vessel in the trials. The physical safety is the
    operator's override.
- **Run-time figures.** Name the computer for every figure (record section 7):
  - the development laptop;
  - the personal laptop;
  - the Ubuntu lab laptop, the main field computer since 2026-11-25.
  Do not set a command-path figure from one computer beside a layer figure from another.
- **The relay.**
  - The ROS 2 relay is part of the link from 2026-11-28. Describe the two links in the order
    they were used: the vessel's own UDP stream, then the relay.
  - The pose source and the frame are not yet chosen; say so where they are described.
- **Citations.**
  - Paper 3 is [REF NEEDED: Paper 3] once per subsection.
  - ROS 2, `slam_toolbox` and the EKF package are software, cited only if `REFERENCES.md` holds
    them; otherwise `[NEW REF: software, name]` for the Referencing manager.
- **Terms.**
  - "Own vessel", "target", "the deployed policy", "the runtime safety layer", "shadow mode",
    "shore laptop", "vessel-control computer", "the bridge", "the relay", "decision".
  - The July 2026 and February 2026 logs are named by month.
  - Australian/British spelling.
- **Figures.**
  - New figures are marked `[Figure: content, source]` and not invented.
  - The data-path figure is drawn in draw.io (`results/paper_figures_draft/Paper3_schematics.drawio`,
    a new page).
- **Not in this section.**
  - The safety layer's design (Section 5.9).
  - Calibration and field results (later sections of this chapter).
  - Shell commands, option lists and file paths beyond what a reader needs to reproduce the
    checks. Option names may appear in a facts list, not in the text.

## 3. Structure and budgets of Section 6.1

| Subsection | Words | Main sources |
|---|---|---|
| 6.1 opening paragraph | 150 | P3 Section 5.1 |
| 6.1.1 The system and the link | 600 | Record section 1 |
| 6.1.2 The observation adapter | 450 | Record section 2; P3 Section 5.1 |
| 6.1.3 Pose, ego motion and stale frames | 750 | Record section 3 |
| 6.1.4 Command mapping and stops | 450 | Record section 4 |
| 6.1.5 The safety layer on the bridge | 500 | Record section 5; P3 Section 5.1 |
| 6.1.6 Logging on one clock, and offline replay | 300 | Record section 6 |
| 6.1.7 Verification on the bench and in the lab | 800 | Record section 7 |
| **Section 6.1** | **4,000** | |

The budget was raised from 3,000 to 4,000 words on 2026-12-11 (`Ch07_v2_corrections.md`, Not
changed): the bridge is one of the parts where the thesis goes deeper than the paper.
Draft v2's Sections 7.1-7.7 (4,685 words) become 6.1.1-6.1.7, condensed as
`Ch07_v2_corrections.md` AP4 sets out.

### 6.1 opening paragraph

The problem: a policy trained in simulation must run on the vessel with no change to its
observation, its network or its command mapping. The approach: the simulator's own code runs on
measured data. The order of the subsections.

### 6.1.1 The system and the link

- The two computers; the July link kept.
- The vessel's 2 Hz UDP stream and its losses; the ROS 2 relay and what it changes.
- The 2 Hz decision cycle; the policy check by hash and configuration.
- `[Figure 6.1: data path, as in draft v1]`

### 6.1.2 The observation adapter

The environment class with its sensor models replaced; what runs unchanged; no physics,
targets or reward; why the same code on both sides.

### 6.1.3 Pose, ego motion and stale frames

The pose layouts; the hull pose and the LiDAR facing aft; synchronisation and the July
staleness; the ego window and its 10 Hz evidence; the frame.

### 6.1.4 Command mapping and stops

The mappings with Table 6.1; the rudder sign confirmed; zero commands and the goal stop; the
operator stop and the override.

### 6.1.5 The safety layer on the bridge

- Shadow mode: what is cleared, what follows the issued command, the permanent would-be stop.
- The worker off the command path; active mode and why it is not used; the stopping-profile
  table.

### 6.1.6 Logging on one clock, and offline replay

The two clocks; the run folder; offline reproduction of the shadow decisions; unknown line
types.

### 6.1.7 Verification on the bench and in the lab

- Parity on three computers and two Python versions, and what it does not cover.
- The July and February replays; the relay checks; the lab runs with the vessel on its stand.
- Run time per computer and T-14.
- `[Table 6.2: bench and lab checks and their results]`
- `[Table 6.3: run time per decision (p99, share above 0.5 s) on the three computers]`

## 4. Drafting order

1. Draft v1 (Sections 7.1-7.4) and draft v2 (a complete bridge chapter, written before the
   merge) exist.
2. Apply `Ch07_v2_corrections.md`: restructure v2 into Section 6.1, condensed to the budgets
   above. Save as `Ch07_field-validation_v3.md`.
3. The field sections, the chapter introduction and the summary: after the trials, from a new
   brief.

## 5. Open items for the candidate

- **Sessions after 2026-12-11.** The next pool session settles several gate items: the pose
  source, the override, the odometry reset and path following. Its results go to the field
  sections of this chapter. Section 6.1 changes only where a described option is fixed, for
  example the pose source.
- **Paper 3 Section 5.1** still has [PENDING] markers, and quotes the layer's run time "on the
  shore laptop" as 0.89 s, the personal laptop's figure. The main field computer is the Ubuntu
  lab laptop (0.70 s). The section uses the record's per-computer figures. The main session
  has been told.
- **Figure 6.1** is to be drawn in draw.io.
- **Renumbering in other chapters:** `corrections/Renumbering_2026-12-11.md`, applied at each
  chapter's next round.
