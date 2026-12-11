# Chapter 1 brief: Introduction, the framing sections (2026-12-11)

**Chat:** a new `Ch01 Introduction` chat in the Thesis project.
**Budget:** 5,000 words for the chapter. This round drafts the opening and Sections 1.1-1.3,
3,150 words. Sections 1.4-1.6 follow in February 2027 with Chapter 7 (`THESIS_PLAN.md` §6).
**Draft file:** `D\Ch01_introduction_vK.md`, from v1.

**The Word master.** From 2026-12-11 the thesis is `PhD/0 Thesis/Thesis_master.docx`. A chat
drafts new text in Markdown, with facts lists as for every chapter. The repository session
checks the draft and inserts the checked text into the master. Later fixes are made in the
master, not by new chat versions (`PROJECT_SETUP.md`).

## 1. Files to read

In this order, before drafting:

1. `P\THESIS\THESIS_PLAN.md` §2 (governing question, RQ1-RQ4, C1-C5), §3 (Chapter 1) and §4
   (what the thesis does not claim).
2. `P\RULE9_SIGNIFICANCE.md` §1, §1a and §2: the significance argument for narrow channels and
   Rule 9 in a survey mission, the rules cited, and the limits stated with it.
3. `P\THESIS\briefs\Ch01_sources\P3_revS_Section1.1_1.3.md`: Paper 3 rev. S (10 Dec 2026)
   Sections 1.1 and 1.3, with citation keys. The main source for Section 1.1.
4. `P\THESIS\briefs\Ch01_sources\Ch01_frame_record.md`: the proposal at Confirmation of
   Candidature and the scope changes, condensed from two Word files. The main source for
   Section 1.3.
5. `P\THESIS\REFERENCES.md`: the citation keys. Read the notes on the Rule 9 sources in
   section 3: Schmidt, Specht, the IHO standard and Burmeister.
6. `P\THESIS\THESIS_FACTS.md` §2 (vessel, sensor, basin) and §9 (wording).
7. `D\Ch02_literature-review_v12.md`, Sections 2.1 (coverage path planning) and 2.4 (COLREGs in
   restricted waters). Read these to point to them rather than repeat them.

## 2. Rules for this chapter

These add to the project instructions.

- **Chapter 1 motivates; Chapter 2 reviews.**
  - Cite only what the argument needs. The literature goes to Chapter 2, with a pointer
    (Sections 2.1, 2.4).
  - Each source is described only as the files above describe it.
- **The Rule 9 argument (decision 2026-12-10)** uses points 1, 2, 5 and 6 of
  `RULE9_SIGNIFICANCE.md` §1:
  - surveys are run where channels are;
  - the legs follow the channel;
  - the step after Paper 2;
  - the gap in the literature.

  Points 3 and 4 (Rule 9(b) and the crossing convention; "narrow" defined for the vessel) belong
  to Chapter 5. Chapter 1 gives at most a one-sentence pointer to Section 5.1.
- **The limits of §2 are stated with the argument:**
  - the channels are tested in simulation only;
  - the IMO's position on the COLREGs for uncrewed vessels is not settled
    `{International Maritime Organization, 2021}`;
  - Rule 9 has no legal applicability at model scale;
  - no channel width is a legal criterion.

  The behaviour is "COLREGs-aware", never "compliant". Schmidt's point that an ASV can follow
  only the spirit of the COLREGs may be cited (REFERENCES §3 note).
- **The IHO standard.**
  - Follow the REFERENCES note: Edition 6.0.0 gives berthing areas, harbours and critical areas
    of fairways and shipping channels as examples of Special Order areas. Order 1a names no such
    examples.
  - Paper 3's wording ("among the areas surveyed to its most demanding orders, Order 1a and the
    Special Order") is therefore not copied.
  - Keep the marker `[CHECK: S-44 edition]` after the citation, as in Chapter 2: Edition 6.0.0
    has been superseded.
- **Rule wording.** Rule 9(a), 9(b) and 9(d) may be paraphrased. Do not quote rule text
  (REFERENCES §3).
- **No results in Sections 1.1-1.3.** Numbers from Chapters 4-6 appear in Sections 1.4-1.6 or
  not at all. The only numbers here are scope facts: the vessel, the sensor, the basin, the
  channel widths and the CoC date.
- **The three papers:**
  - Paper 1 is `{Tran, 2026}[ICMCR]` and Paper 2 is `{Tran, 2026}[Drones]`;
  - Paper 3 is [REF NEEDED: Paper 3], once per section;
  - Paper 3 is not described as submitted or published.
- **The candidature documents** (CoC report, Year 3 report) are not cited. Section 1.3 states
  their content as facts of the candidature, for example "the research proposal at Confirmation
  of Candidature (September 2024)".
- **Scope changes are stated as decisions with their reasons, in a few sentences each.**
  - There is no narrative of the development.
  - The change of thesis organisation (Year 3 change 4) is not mentioned.
  - The CoC governing question is paraphrased, not quoted. Its word "COLREGs-Compliant" is not
    repeated.
- **Field trials.** They are planned in the basin. State what they test, not what they will
  show.

## 3. Sections and budgets

**Opening (150).** What the chapter does: it motivates the problem, places it in the survey
mission, and states the scope and how it changed. It also gives the questions and the outline
(Sections 1.4-1.6).

**1.1 Motivation: autonomous survey in confined and restricted waters (1,300).**
1. ASVs are approaching routine operation, much of it in restricted water `{Negenborn, 2023}`.
   There, path following, boundaries, fixed hazards and traffic are coupled, and the room to
   manoeuvre is part of the problem (P3 Section 1.1, paragraph 1).
2. The COLREGs were written for human mariners. Expressing them algorithmically needs
   interpretive choices (P3 Section 1.1, paragraph 2).
3. Perception: the target must be estimated from onboard range sensing, so the whole
   sensing-to-action chain is to be evaluated (P3 Section 1.1, paragraph 3).
4. Survey practice places the most demanding surveys in harbours and channels.
   - The IHO note above applies.
   - Uncrewed surface vessels already survey harbour waters `{Schmidt, 2020}` `{Specht, 2024}`.
   - A survey vessel proceeding along a narrow channel is subject to Rule 9. In a trafficked
     channel the legs follow its axis, so each leg is a reach of the channel and the encounter
     happens on the leg (Rule 9 points 1 and 2).
5. The step after Paper 2: restricted water without traffic there, with traffic here (point 5).
6. The gap: narrow channels and lane-oriented areas are seldom addressed `{Burmeister, 2021}`
   (finding only, point 6).
7. The limits stated with the argument (§2 above).

**1.2 The survey mission and the two-level architecture (900).**
1. **Coverage planning** decomposes a survey area into straight legs, the boustrophedon pattern
   `{Choset, 2000}` `{Galceran, 2013}`. Point to Section 2.1.
2. **The two levels.**
   - A global level plans the legs.
   - A local level follows each leg, avoids static obstacles and traffic, and keeps to navigable
     water.
   - The thesis studies the local level.
3. **Consequences:**
   - the policy is trained and evaluated on one straight leg per episode;
   - turns between legs are left to a waypoint controller and are not part of the policy;
   - the turning circle sets the minimum spacing of the legs (Section 3.4).
4. **What the policy sees.** Only what the vessel senses:
   - the LiDAR scan;
   - its own motion;
   - the path geometry;
   - the navigable boundary from a map;
   - no AIS and no ground truth.

   This is why the field trials test the sensing-to-action chain on the vessel.

**1.3 Scope and its evolution since Confirmation of Candidature (800).**
1. **The scope as carried out:** the frame record §4, in prose. Table 1.1 is optional.
2. **The proposal at CoC:** its aim and questions in one paragraph (record §1). State where each
   CoC question went: the right column of the record's table.
3. **The changes, each with its reason** (record §2, changes 1-3):
   - MOOS-IvP, then Gazebo, replaced by a Python simulator;
   - the WAM-V with radar replaced by the model-scale Bluefin with a 2D LiDAR;
   - static and dynamic avoidance merged into one formulation;
   - environmental disturbance out of scope, because the trials run in a calm indoor basin;
   - the sonar payload out of scope: the thesis concerns the vessel's navigation, not the
     survey data.
4. **What did not change:**
   - learned navigation from onboard sensing for a survey vessel;
   - path following with collision avoidance;
   - COLREGs-aware behaviour;
   - validation on a real vessel.

**Held for February 2027 (not drafted now):**
- 1.4 Governing question, research questions and contributions (1,000);
- 1.5 Publications and how they map to the chapters (350);
- 1.6 Thesis outline (500).

## 4. Figures and tables

- **Figure 1.1** (Section 1.2): the two-level architecture.
  - A survey area decomposed into parallel legs, with one leg as a reach of a channel.
  - The global level (coverage planner) hands one leg to the local level (the learned policy).
  - The policy takes the LiDAR scan, own-vessel motion, the path and the map boundary, and gives
    rudder and propulsion commands.
  - Static obstacles and a target vessel on the leg.
  - Source: to draw in draw.io, `results/paper_figures_draft/Paper3_schematics.drawio`, new page.
- **Table 1.1** (optional, Section 1.3): the scope at CoC against the scope carried out.
  - Rows: platform, sensor, simulator, obstacles and traffic, rules, disturbance, payload, field
    site, learners.
  - Source: the frame record §1, §2 and §4.

## 5. Output

- **Format:** the same as the other chapters.
  - A header line with the draft version and the sources.
  - "Chapter introduction" for the opening, then 1.1-1.3.
  - After each section: `*Words: N … Budget B.*` and `**Facts used (1.x)**`, with every claim
    tied to a file and section.
  - Notes for the candidate at the end.
- **Language:** British spelling. Impersonal voice. Abbreviations expanded at first use in the
  chapter: ASV, COLREGs, LiDAR, DRL, IHO, AIS.
- **Save** as `D\Ch01_introduction_v1.md`.

Prompt for the chat:
> Read `P\THESIS\briefs\Ch01_BRIEF.md` and draft the chapter opening and Sections 1.1-1.3.
