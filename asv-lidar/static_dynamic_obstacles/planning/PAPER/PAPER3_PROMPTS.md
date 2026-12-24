# Paper 3 draft: edit instructions (kept current)

> **Kept current.** Last updated 2026-12-23. This file holds the next edit instructions for the
> Paper 3 draft, each as a block to paste into the chat that writes the paper. The blocks name
> planning files by path; that chat reads them from the synced project, so each push needs a Sync
> before the next block is sent. Only files outside `planning/` are attached: the .docx draft,
> kept in `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/`. Blocks already applied move
> to the log at the end.
>
> **Chat per block (rule of 2026-12-09).** Every block attaches the full .docx, so one long chat
> holds every earlier version of the paper: each message re-sends them all, and superseded
> wording can leak into a later block. Each block therefore opens its attachments line with the
> chat it goes in (continue the current chat, or start a new one in the same Claude project,
> which keeps the project instructions and knowledge) and the one file to attach. New chats are
> named "Paper 3 — block X", or "Paper 3 (2)", "(3)" for a chat that covers several blocks. A new
> chat starts every one or two blocks, always before a block that reworks a section already
> revised in the current chat, and sooner if the chat quotes superseded wording, slows down, or
> the app warns about the conversation length. Every block is written to stand alone in a fresh
> chat: no "as before" or references to an earlier block's text that only the old chat holds.
> A finished chat is renamed and kept as a record, not deleted.

## 1. State of the draft

Current files: `Paper3_condensed_Z_tracked.docx` (blocks N–Y accepted; block Z as tracked changes
dated 24 December 2026) and `Paper3_Additional_Material_rev11Dec_U.docx` (items S1–S21, not cited by
the paper) in `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/`, with the logs of blocks
N–Z: checked on 2026-12-09 to 2026-12-23 (log, entries 12–24). The paper has no appendices (decision of
2026-12-08).

- **Drafted:** Sections 1–4 (4.4 is the runtime safety layer; the reward check is 2.3.6),
  the opening of 5, 5.1–5.3, Discussion 6.1 (first two answers) and 6.2–6.3. Tables 1–10 (1 vessel, 2 encounter classes, 3 responses, 4 safety layer, 5 curriculum, 6 parameters, 7 data sets, 8–10 results), Algorithms 1–3, Figures 1–6, Eqs. (1)–(36); Abbreviations (25) and Nomenclature (53 rows) after the Data Availability
  Statement, from PAPER3_NOMENCLATURE.md. 40 pages in Word with all changes accepted (Z23); the references end on p. 39, and the rest is
  the internal list of open markers, which leaves before submission.
- **Placeholders:** the opening of Section 5, 5.3, 5.4, 6.1 and 7; the fit statistics in S1;
  Figures 5 and 6 (final images to insert) and Figures 1–2 (drafts).
- **Applied and checked:** everything through block G, the clean version, and blocks I, H, K, L and N–Z
  (log, entries 1–24).
- **References:** 1–82, first cited in order (block S added 14 IHO S-44, 15 Schmidt 2020, 16 Specht
  and Sliwinska 2024 and 82 IMO MSC.1/Circ.1638, and moved the old 14–78 to 17–81); 13 is Paper 2,
  18 Burmeister and Constapel, 65 Paper 1 (ICMCR 2026), 71 de Boer et al. (2005), 72–75 SAC, PPO,
  LSTM and TQC, 77 Schulman et al. 2016, 78 Haarnoja et al. 2018b, 79 Fossen 2021, 80 Fossen,
  Breivik and Skjetne, 81 Fiorini and Shiller.
- **Markers left:** [PENDING — field-trial design] (1.2.3, 1.3, 5, 5.3); eight [PENDING] platform
  markers in 5.1–5.2 (IMU, telemetry, pose reference point, independent stop, reversal test,
  latency of the link to the vessel, target ground truth, analysis definitions);
  [CHECK — official COLREGs text] (2.2.1); [CHECK — S-44 edition] (status list only);
  [VERIFY] (1.2.3); one [CITE] (ship-domain review); comments 0, 1, 4, 5
  and 7 (comment 4 gives the reference history; the [80] comment deleted in block T).

## 2. Next: the hard-copy review of block X (state of 2026-12-23)

**Hard-copy baseline.** The author is reviewing a printed copy of block X. That version is frozen in
`Revision/Baseline_X_hardcopy/` (read-only: the .docx, SHA-256 CC81D8DB..., PDFs with and without
markup, the accepted text, and a paragraph-to-page list; 39 pages in every view). Notes from the
hard copy are located by its page and wording, then mapped to the newest version before a block is
written: a passage already changed by block Y or later is answered against its current wording. The
comparison is not put into the Word files.

**Small changes.** From 2026-12-23 (author's instruction), small wording and typeface fixes are made
directly in the newest .docx as tracked changes and added to its log, not sent as a block. Nothing is
carried over: the four points left by block Z are in `Paper3_condensed_Z_tracked.docx` as Z11–Z14.

**Decisions of 2026-12-24, applied in the same file as Z15–Z17.** The pooling differs from Paper 2 in
four ways, the fourth being the safe width (0.80 m against 0.50 m, published Table 2); the Data
Availability Statement takes the form of Paper 2's and names no repository (the generator, test sets
and policies are released only if the publisher asks); the policies are not retrained after the
calibration, so the marker on Table 1 is gone. The paper is submitted after the field trials; the
journal is chosen then with the supervisors, and formatting and reference style follow it.

**Second pass of 2026-12-24 (Z18–Z23, same file).** The reference widths of Section 2.2.4 are measured
from the hull side (4.30, 6.80 and 8.60 m, as formulas; overtaking has no value); one sentence
explains pooling where a sector is narrower than the safe width. Standing rules from now on (author):
the paper is a publication, not a documentation, with the published Paper 2 as the measure of detail;
a value the reader does not need is cut, a needed one is a symbol in the text and a number in a table,
and one that must stay in the text gets its reason. Stated limitations are never cut. These rules
replace the table rule of block T where they differ. The values cut are in the log (Z23); those left
without a recorded reason and the constants inside equations are in
`PAPER3_VALUES_LIST_2026-12-24.md`.

The mock peer review of block X (PAPER3_MOCK_REVIEW_2026-12-23.md) and the decisions of 2026-12-23
(snapshots kept, claims reduced, encounter-feature ablation left out with a prepared answer) are
applied by block Y; block Z closed the points its log left open.

State before the review (2026-12-16):

Blocks W and X were applied and checked (log, entries 21–22): 39 pages, the symbol and
abbreviation work closed. Small typeface points for the next block that touches Section 2: the
Latin estimates û, v̂, r̂ and êy are upright in the prose while ψ̂ is now italic (set them italic).
The remaining open item is the page budget once the field-trial text is in.

Block V was applied and checked (log, entry 20): 39 pages in Word, the two back-matter lists
taking pp. 32–34. Block W is ready to send (text at the end of the file), with
`Paper3_condensed_V_tracked.docx` attached: it closes the mismatches the chat's own check of V10
found (bold action and observation vectors as in the thesis, Tep for the episode length, words for
x, y, nu, Teng, kappa_eng, dclr, Rmax and areq, italic LOA in the equations, LOS-DWA and COLREGs
wording, no n in Table 9) and updates the list rows from the corrected PAPER3_NOMENCLATURE.md.
Pages: 39 of 40 before the field results, Figures 1–2 and the conclusion; the trim decisions come
back once the field-trial text is known.

Block U was applied and checked (log, entry 19): 37 pages in Word, Table 6 down to 85 rows but
still on pp. 21–23. Block V is ready to send (text at the end of the file), with
`Paper3_condensed_U_tracked.docx` attached. Block U background: the user chose on 2026-12-11 to
compact the row spacing of Tables 1 and 6 (option A) and to drop the six Table 6 rows that repeat
the text (option C), not a side-by-side layout; the vessel fit statistics are now item S1 of the
additional file (was S8). Not done, for a later block if pages are needed: the paragraph marks of
Tables 1 and 6 are 11 pt against 9 pt cell text, so every row is one 11 pt line high; setting them
to 9 pt would shorten both tables further (a font change, outside block U).

Block V (text at the end of the file) follows block U: one meaning per symbol, symbols matched to
the thesis (THESIS/NOMENCLATURE.md, AW4 and AW6), abbreviations at first use, and the Abbreviations
and Nomenclature back-matter lists from PAPER3_NOMENCLATURE.md (requested by the user through the
thesis session, 2026-12-13). The user chose the shorter nomenclature on 2026-12-13: 52
symbol rows (symbols used in more than one place) and 25 abbreviations, about 1.5 pages; the full
list of about 105 rows stays in the file for checks and the thesis, not in the paper. Background of block T: Section 2 shortened by the user's decisions
of 2026-12-11 on the trim list (38 pages against the 40-page limit, Section 2 taking pp. 5-23 with
5,909 text words and 3,328 in tables and algorithms; PAPER3_CONTENTS.md). Decisions: safety layer
keeps its two paragraphs and Algorithm 3, with a five-row table in the paper and the full parameter
table in the additional file; Algorithms 1 and 2 shortened without losing steps; observation and
reward described in text and equations (Tables 5 and 6 deleted, as in Paper 2); parameter tables
in the Paper 2 Table 2 layout (Parameter | Notation | Value | Unit, category rows), one for the
vessel in 2.1.2 and one for everything else in Section 3.1 (old Tables 2, 4, 9 numerics merged);
Section 2.1.5 (Scaling) cut; the generator paragraph stays as prose. Block T also carries every
carry-over below (comment 4, the [80] comment, status-line dates, the [14], [18] and [61] fixes, the
5.1 run times) and one notation fix found while specifying Table 1: L meant the length overall in
Eq. (5a) and the length between perpendiculars in the domain (2L = 3.14 m). After block T, the
table numbers in this file change: data sets Table 10 -> 7, results 11-13 -> 8-10, curriculum 8 -> 5.
Still for the user to decide: whether Tables 3 (constrained responses), 7 (data sets) and the new
Table 4 (safety layer) stay as tables or become prose.


Blocks N–S are applied and checked (log, entries 12–17). Every section that can be written from
the repository is drafted; the next blocks wait on inputs from outside the paper (list below).

Block S (applied 2026-12-10, entry 17) left out the engagement state machine and renumbered the
figures; figure numbers in this file follow the new order: Figure 1 workspace, Figure 2 perception
pipeline, Figures 3–4 reward design and check, Figure 5 success by encounter type, Figure 6
trajectories. It also added the survey significance of narrow channels and Rule 9 (Sections 1.1,
2.2.1, 6.2) with four references.

Carry-overs for the next block sent:
- Table 10 ("108 on three fixed reference layouts") and the Figure 6 caption ("two of the three
  fixed reference layouts") use the labels L1–L3, the caption
  naming the layout of panels (b) and (d); the layouts of those two episodes come from the
  trajectory-figure build, so this goes with its final image.
- Saving to Revision: block S saved both the .docx and the log to the Revision folder with the
  device file-transfer tool; keep that wording, with a download only as the fall-back.
- Word comment 4 on the References heading (reference history, 2026-09-28) still says "All 78
  works cited" and gives the old numbers (31, 62, 63–67, 68, 69–78). Comments cannot be tracked, so
  the next block asks the chat to rewrite it for 82 entries: +3 on every number from 14, and a line
  for the four entries of block S (14–16, 82).
- The status line ("condensed draft (9 December 2026)") and the heading "Markers remaining in
  Sections 1–2 (as of 9 December 2026)" keep the old date; update both in the next block.
- Two factual fixes found by the reference check of 2026-12-11 (PAPER3_REFERENCES.md):
  - Section 1.1, S6 paragraph [14]: "its most demanding orders, Order 1a and the Special Order"
    is wrong. Edition 6.0.0 added the stricter Exclusive Order, and Order 1a ranks below the
    Special Order. The standard gives "berthing areas, harbours, and critical areas of fairways and
    shipping channels" as example areas for the Special Order, and the same areas for the Exclusive
    Order (S-44 Ed. 6.0.0, 1.5 and 1.6). Fact for the fix: S-44 names harbors, berthing areas and
    critical areas of fairways and channels as the areas for its two most demanding orders, the
    Special Order and the Exclusive Order; drop Order 1a. The fault was in the block S brief, not
    the chat.
  - Section 1.2.2 [18]: "of 48 approaches reviewed ..., only two addressed the narrow-channel rule,
    even in part" is wrong. The review's Table 1 marks two approaches as addressing Rule 9 and two
    as addressing it in part, four in all (the review's prose swaps the labels R9 and R10). Fact
    for the fix: four of the 48 addressed it, two of them only in part.
  - [80] pages 211–216 confirmed by Crossref: the 22 October comment on its pages can be closed;
    the publisher location of [79] stays open.
  - Section 1.2.3 [61] Wang et al. 2025: "a soft actor–critic policy commanding rudder and
    propeller speed was tested on a model-scale vessel [61]" is wrong. The pool tests ran the
    rudder-only path-following policy with the propeller at a fixed setting, on a 1:300 VLCC model;
    the rudder-and-propeller avoidance policy was tested in simulation only. Fact for the fix: a
    SAC path-following policy commanding the rudder was tested on a 1:300 model-scale tanker in a
    pool [61] (or drop [61] from the transfer list).
  - Not a fix, for judgment when the results wording is next touched: [64] Patterson et al. state
    that five runs are in almost all cases too few for strong claims; the learner comparisons rest
    on three seeds each, so their wording stays measured.
- Section 5.1 run-time figures come from the personal laptop (2026-11-14, block K); the shore
  computer has been the Ubuntu lab laptop since 2026-11-25 (THESIS/briefs/Ch07_sources/
  Ch07_bridge_record.md, Run time table, p3_timing.py, 61 test-set episodes, 2,590 decisions).
  Replacements in the accepted text of `Paper3_condensed_S_tracked.docx`:
  - "the layer's 99th percentile on the shore laptop is 0.89 s per decision, with 5 % of
    decisions above the interval" -> 0.70 s and 4 % (lab laptop 0.697 s, 3.9 %);
  - "the 99th percentile of the command path is 0.03 s per decision on test-set streams" ->
    0.02 s (18.4 ms);
  - "and 0.09 s from LiDAR frame to command on those logs" -> 0.05 s (lab laptop, July logs over
    UDP loopback, with the stopping-profile table; the 0.09 s was the personal laptop's 92 ms).
  The relay runs of 2026-12-03 (LiDAR line to command sent through the ROS 2 relay, p50 132 ms,
  p95 159 ms, 193 decisions) stay out of Paper 3 (user decision 2026-12-11; the thesis Chapter 7
  carries them); the [PENDING — latency of the link to the vessel] marker stays.

Decisions of 2026-12-09 that later blocks keep: Section 5.2 compares field and simulation as
Paper 2 does; the refitted model enters only if the field results need it (claims C-18, C-19
conditional); Table 1 always shows the model the reported policies were trained on; neither the
refit nor a retraining is mentioned in the paper; the field starts from rest get no stated reason.

Revision log written in place (decided 2026-12-09): from block O on, the Paper 3 chat has
Filesystem access to `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision` (requested per
chat) and writes its revision log there directly; each block names the log file and says "write
it to the Revision folder with the Filesystem tool". The .docx outputs remain downloads: the author leaves them in
Downloads, and the liaison moves them to Revision under the names the block gives before the check.

Standing style rule for every block after N (2026-12-09; point 7 of the block L request):
paste this paragraph at the head of the next block, after its opening paragraph.

```
Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.
```

Queued (each waits on the input named; figure numbers after block S):
- Figures 1–2: the placeholder texts and captions follow the final drawings, both redrawn in
  draw.io (results/paper_figures_draft/Paper3_schematics.drawio, built by
  tools/paper_schematics_drawio.py; draw.io is the figure tool from 2026-12-10, Figma retired). Figure 1 becomes a line-art schematic, not a
  simulator plot, so it does not repeat the look of the trajectory figures. Its caption drops the
  ship-domain sentence and states no scale; the drawing has no domain outline and no LiDAR rays
  (user, 2026-12-10: the domain is defined only in Section 2.2.2, after Figure 1 is cited). Figure 2
  (perception pipeline) is redrawn in the column style of Paper 2's Figure 1, with no parameter
  values in the drawing (they stay in Table 4 and Algorithm 2).
- Rule 9 significance: applied in block S as S6–S9 (2026-12-10). Rules 3(g) and 8(f) are not
  cited (decision 2026-12-10: only the embedded rules 8, 9, 13–17). Still open after it: the official
  COLREGs text (the two 9(b) qualifications) and S-44 Edition 6.2.0, each to clear its [CHECK]; the
  turning-diameter argument of RULE9_SIGNIFICANCE.md point 4 is not used (the 3.05 L radius is a
  model prior, not a measurement, and the February radio-control turns were tighter).
- Section 6.1, third answer (field trials), after 5.4.
- Section 5.4 after the trials.
- The vessel model: fit statistics in S8. Table 1 and 2.1.2 stay as they are: the policies are not
  retrained after the calibration (2026-12-24).
- Figures 3 and 4 (reward design and check): swap in the regenerated images once
  `tools/paper_reward_figures_draft.py` says "time penalty" and "realized" (item N6, not done).
- Figures 5 and 6 (success by encounter type, trajectories): insert the final images (the
  placeholders stand in the condensed draft).
- Section 7, the abstract and the conclusion, after the field trials.

## 3. Log of applied blocks

1. **2026-10-22, ten corrections** (3.1 learner settings; Algorithm 3 centroid and track deletion;
   3.4.1 crossing counts and the coupled composition; 3.4.3 metric list; 6.2 "entirely above";
   Algorithm A2 rudder delay; Appendix E validation-set digest; references 76 and 72). Applied in
   `Paper3_Sections1-3_with_placeholders_rev22Oct_corrected_tracked.docx` with three consistency
   edits; checked on 2026-10-24, all ten present.
2. **2026-10-24, blocks A and B, sent together** (A: the 30 no-target coupled layouts in 1.3, 3.4.1
   and Table A4; the 2.2.4 width sentence; "root-mean-square (RMS)" and the multi-axis sentence in
   3.4.3 with an Appendix G placeholder; the fixed-layout branch of Algorithm 4; the Appendix E
   digest sentence; "Stable-Baselines3 or sb3-contrib" in 3.1; the marker list. B, decision S19:
   3.4.4 and 4.4 deleted, 4.5 and 4.6 renumbered 4.4 and 4.5, the 4.4 placeholder for the deployed
   policy only, the 6.1 marker deleted, the 6.2 limitation and a 6.3 ablation sentence, the marker
   list). Applied in `Paper3_Sections1-3_with_placeholders_rev24Oct_tracked.docx`; checked on
   2026-10-25, all seventeen present, no ablation, 3.4.4, Section 4.6, Table R6 or random-policy
   reference left outside 6.2–6.3. The full text of both blocks is in commit a32381c7.

3. **2026-10-25, blocks C, D and E, sent together** (Section 4 introduction, 4.1–4.4 with Tables
   9–12 and Figures 4–6 placeholders, Appendix G Tables A6–A8, Algorithm A1, the 3.3 tuning text,
   and the 3.2, 3.4.3, 6.2 and 1.2.2 edits). Applied in
   `Paper3_Sections1-4_with_placeholders_rev25Oct_tracked.docx`; checked on 2026-10-26. Deviations
   from the blocks, all correct against the sources: "obstacle collisions become the main failure"
   in coupled episodes is stated for the deployed policy only (PPO and recurrent PPO collide more
   with the target there); the ship-domain intrusion and the rudder saturation fraction are named as
   rates in the table notes; "q" in Algorithm A1 is written "domain distance" and "/π" as "/180°".
   Flags raised by the log, both taken into block F: the comparator named "LOS-DWA" (3.3,
   Appendix F) and "LOS-PID + DWA" (21 times, Section 4); Algorithm A2's tuning row without the
   earlier build. The full text of blocks C, D and E is in commit 690a175c.

4. **2026-10-26, block F** (the runtime safety layer: 2.3.4 rewritten, Algorithm A3, Section 4.5
   with Table 13, and the 1.3, Algorithm 1, 2.2.4 and 6.2 edits; LOS-DWA throughout; the A2
   tuning row). Applied in `Paper3_Sections1-4_with_placeholders_rev26Oct_tracked.docx`; checked on
   2026-11-04: every item as given, Table 13 equal to `planning/MASTER_ARTIFACT_RESULTS.md`
   section 18. Comments 8 and 9 added (which parts of the layer run on the vessel). The log's
   three flags are block G; its "not checkable" items are confirmed by
   `planning_records/SAFETY_V21_PLAN.md`. The full text of block F is in commit d43db7e0.

5. **2026-11-05, block G** (G1 Table 13's 0.361 and 36.1 % in 4.5; G2 the stop-latch clause after
   Eq. (18) removed; G3 de Boer et al. (2005) as reference 67, cited in 2.3.4 and Algorithm A3,
   references 68–77 renumbered; G4–G6 the texts of Figures 4–6). Applied in
   `Paper3_Sections1-4_with_placeholders_rev05Nov_tracked.docx`; checked on 2026-11-05: every item
   as given, the reference list 1–77 in order of first citation. The log flagged panel (f)'s
   "up to 0.52 m off its path" against the README's "beyond the path band": the trace of
   BAS-BO-CV-039 gives an offset from the track of 0.51 m at 4 s after the CPA (13.5 s), the end
   of the pass, so the text stands; the offset reaches 0.67 m later, on the way to the goal.
   Comment 10 recorded the renumbering. Full text of block G and its checks below.
6. **2026-11-05, clean version.** Every tracked change accepted, Track Changes off, comment 4
   updated to 77 references, comment 10 deleted: `Paper3_Sections1-4_clean_rev05Nov.docx`.
   Checked on 2026-11-05: no revision element in any part; the text equals the accepted view of
   the 5 November file (2,509 non-empty blocks, 0 differences); comments 0, 1 and 4–9 on the
   same anchors; references 1–77 in order of first citation; 30 highlighted markers, as in the
   input.

7. **2026-11-23, block I** (the deployed-policy framing: 1.3 first paragraph and contribution 3;
   Section 3 retitled, 3.1 rewritten around SAC with Papers 1 and 2, 3.2 and 3.3 shortened with
   their details moved to Appendices B and F; the Section 4 opening; 4.1 reordered with the
   deployed policy first; 4.3 prose; 6.1–6.2; Paper 1 added as reference 62). Output
   `Paper3_Sections1-4_rev23Nov_tracked.docx`, checked 2026-11-23:
   - Rejecting the 23 November changes gives back the 5 November clean text (773 blocks; one tab
     in a reference entry differs). Comments 0, 1 and 4–9 keep their anchors; 6 and 7 now sit on
     references 78 and 74.
   - Numbers: the only new ones are the Paper 1 and Paper 2 figures, which match the PDFs (Paper 1
     Table III: SAC 90.0–95.5 %, PPO 49.4–67.4 %, five weightings 0.5–0.9, 1,000 episodes; Paper 2
     Table 5: SAC three seeds 92.4 %, PPO 90.5 %, 500 episodes; Section 2.5.2: same observation,
     action, reward, terminations and curriculum). No existing number changed. Gone from the text:
     the VO closest approach 2.05 m (still 2.054 in Table A6) and the SAC noncompliant head-on
     seed range 0.79–0.97 (an example of a wide range in the 4.3 note).
   - The three statements hold: the SAC/TQC choice on the test set with the field trials as the
     independent evaluation (3.2, 6.2); the SAC three-seed mean and range beside seed 0 (4.1,
     Table 9); the formulation developed with PPO (3.1, 4.1, Appendix B).
   - References 1–78 first cited in order; every unchanged paragraph cites the same works after
     renumbering. Tables 10–13 are now A9 and 10–12, Figures 5–6 now A1 and 5; every
     cross-reference follows.
   - Main text, Sections 1–7: prose 20,708 to 19,735 words (−973, as the revision log gives);
     with tables, 26,209 to 24,845. Appendices 7,571 to 9,061.
   - Carry-overs, folded into block H as H6: the "other encounter types" phrase in 4.1, the
     Table 9 header, the serial comma in contribution 3, the Appendix B heading.

8. **2026-11-23, block H** (2.3.4 shadow-mode sentence; 5.1 platform, bridge, localization,
   shadow mode, bench checks, phantom tracks, logging and pre-registration; 5.2 retitled, the two
   sessions, fit and validation, the four uses, the three comparison levels; the 5.3 phrase; the
   2.1.3 channel sentence; the four carry-overs of block I as H6; the marker lists). Output
   `Paper3_Sections1-5_rev11Nov_tracked.docx` (saved to Downloads), checked 2026-11-23:
   - Rejecting the 11 November changes gives back block I's text with its changes accepted
     (776 blocks, 0 differences). Comments 8 and 9 deleted as asked; 0, 1 and 4–7 unchanged.
   - Every number in 5.1 and 5.2 matches the plans and the bridge record as committed (all five
     sources last changed by 2026-11-20 and clean in the working tree): bench parity 32/32 and
     1,497 decisions, 19 July replays and 1,085 decisions, command path 0.04 s and 0.09 s, E1
     0.89–2.06 s, phantom tracks 42 %, 61 % and 15 of 19; the sessions (about 5 h and 4 h), S1-A
     positions, surge 6–24 RPM, crash stops at 9, 12 and 15 RPM and from a turn at 12 RPM,
     turning circles and zig-zags at 12, 6 and 18 RPM as amended, three crash stops in the
     holdout. Localization by scan-to-map registration on surveyed features and the registered
     map frame match `FIELD_CALIBRATION_PLAN.md` P-7 and `FIELD_TRIALS_PLAN.md` section 2; the
     phantom-track condition matches T-15.
   - H6 carry-overs all applied. References still first cited in order 1–78.
   - Main-text prose, Sections 1–7: 19,735 to 21,017 words by the liaison count (the revision log
     gives 19,559 to 20,841 by its own count; both +1,282).
   - Outdated since 2026-11-14, corrected by block K: the shore laptop is the personal laptop and
     is measured, so the active-block condition is known to fail there and the shore laptop's
     command-path figures exist. Also K3: 5.2 names "the July 2026 logs" as the provenance
     without linking them to 2.1.2.
   - Revision-log flag, not edited: a facts file of that chat asks the paper not to name the
     identification data files; the text names the July 2026 campaign, not files, as 2.1.2 and
     5.1 already do.

9. **2026-11-23, block K** (the shore laptop in 5.1: the active-block condition, the parity
   replay repeated on it, its command-path figures 0.03 s and 0.09 s with the link to the vessel
   excluded; the July 2026 campaign tied to the identification data of 2.1.2; the marker list).
   Output `Paper3_Sections1-5_rev23Nov_tracked.docx`, checked 2026-11-24: rejecting the
   23 November changes gives back block H's text with its changes accepted (788 blocks, 0
   differences); the four changes are exactly K1–K4 and nothing else changed; comments 0, 1 and
   4–7 kept. The revision log's sources (O-10, P-9, P-10, T-14 and the bridge record's run-time and
   parity tables) hold. The header's history line is not extended for this block. Main-text words
   20,841 to 20,893 by the revision log's count.
10. **2026-12-08, block L1** (Sections 1–2 condensed; three algorithms in pseudo-code; Tables A2
    and A3 merged into Tables 6 and 2, Algorithm A3 into 2.3.4 as Algorithm 3 with Table 7; terms
    of L1-B; the rule list of L1-C; seven items to the additional file). Outputs
    `Paper3_condensed_L1_rev08Dec.docx` and `Paper3_Additional_Material_L1_rev08Dec.docx`, checked
    2026-12-09:
    - Numbers: none new; 26 values left the paper, 22 of them in the additional file; the other
      four (6.4, 14.4 and 80 % of the stage list, and "since 2023") are the cuts the revision log
      lists, the stage boundaries remaining in Table 8.
    - References: 78, cited in first-citation order, none dropped; markers all kept (the generic
      list of the header line rewritten; the Figure 2 [CHECK] reworded).
    - Terms: one-hot, ego, latch, carve-out, existence, hinge, proximity gate, lateral deficit and
      admissib* at 0; "branch" only in reference [25]'s "branching-course". Rule numbers: 13
      mentions (2.2.1, Table 3 and its note, 3.4.2).
    - Algorithms 1–3: 20, 18 and 16 lines, Require/Ensure, named function, ← assignments, no
      prose; parameters in Tables 2, 4 and 7.
    - Sections 3–7: only the renames and cross-references the log lists (appendices relettered
      E→C, F→D, G→E; Tables A4–A9 → A2–A7); one typo, a double comma in 3.1, fixed by L2-T.
    - Prose of Sections 1–2: 12,482 to 6,400 words (revision log's count A); 1.2 at 1,170 and 2.2
      at 1,203 (with the 70-word wall-margin marker) are slightly above their targets.
11. **2026-12-08, block L2** (Sections 3–7 condensed; Figures 4 and 5 for the reward design and the
    reward check, the new 2.3.6; 4.4 and Table 11 deleted, old 4.5 now 4.4; the appendices
    dissolved: learner settings Table 9 in 3.1, set composition Table 10 in 3.4.1, the rest to
    the additional file as S8–S21). Outputs `Paper3_condensed_rev08Dec.docx` and
    `Paper3_Additional_Material_rev08Dec.docx`, checked 2026-12-09:
    - Numbers: the six new values in the paper are those of L2-R (9.16, 2.70, 1.82, 0.63, −24.7,
      −361.1, rounded from the audit CSV). Of the values that left the paper, all are in the
      additional file except four restatements: 8.9 % and 36.1 % (Table 13 keeps 0.089 and
      0.361), "6.75" of a listed set (S15 states the steps) and 306 targets (Table 10 gives
      156 + 150). No L1 item of the additional file lost a number.
    - No "Appendix", "supplementary", "additional file" or S-number left in the paper; no
      replaced term back; rule-number mentions still 13; markers 24/7/2/4/2 as after L1.
    - References: 78 in first-citation order; 74–78 renumbered (Schulman 2016 to 74, Haarnoja
      2018b to 75, Fossen 2021 to 76, Fossen–Breivik–Skjetne to 77, Fiorini–Shiller to 78),
      matched by entry text; every reference still cited.
    - Figures 4 and 5 embedded; the L2-R numbers and the guarantee 300 > 180 in the text.
    - Reframing statements kept (3.2, 4.1, 6.2; PPO row of Table 9).
    - Size: 37 pages from 48; main-text prose 10,779 words (Section 3 about 12 % over target).
    - Error found: 2.1.2 attributes the model's identification to [13] (from L1), and the 5.2
      provenance sentence was cut (L2); block N presents the model in full
      instead (author's decision of 2026-12-09: no identification history, cite [13] only). Figure labels
      "existence" and "realised" in the PNGs are for the figure build.
    - `PAPER3_CLAIMS_AND_TABLES.md` updated to the condensed numbering (C-14 and R7 point to
      Figure 5 and Table S9).
12. **2026-12-09, block N** (the vessel model in full; no identification or calibration history).
    Outputs `Paper3_condensed_rev09Dec_tracked.docx` (557 tracked changes) and
    `Paper3_Additional_Material_rev09Dec.docx`, with the addendum at the end of
    `PAPER3_REVISION_LOG_2026-12-08_L2.md` (downloaded; moved into Revision by the liaison).
    Checked 2026-12-09:
    - The reject view equals `Paper3_condensed_rev08Dec.docx` exactly.
    - 2.1.2: Eqs. (3)–(8) as asked (kinematics, matrix form, surge, sway and yaw, rudder normal
      force, inflow and angle of attack, thrust), checked in the equation markup (dot accents,
      square root of n/12); the actuator, weak-identification and assumptions sentences present;
      the placeholder replaced by the [PENDING] marker. Table 1 values as in block N.
    - Equations renumbered: old (3)–(28c) are new (9)–(34c); every "Eq." reference and all 15 Eq.
      entries of Table 6 shift by six; the additional file's S5 and S7 references follow
      (34, 11, 25, 20); no reference without a label.
    - No "July", "February", "November" (as a log date), "identified in" or "calibration" in the
      text, apart from two 5.1 markers and "field-calibrated simulator" (future work, generic).
    - 5.1 and 5.2 as asked; the duplicate IMU marker went with its paragraph (5.1 keeps one).
    - S21 deleted; the first line reads S1–S20.
    - N6 not done (no new figure files).
    - Found: Table 1 keeps Paper 2's yaw inertia 10.45 kg·m² beside m33 = 10.23 kg m² (the model
      has Iz = 9.60 kg m²); lR described as a flow-straightening length; 5.1 points to a dress
      rehearsal in 5.2 and two markers name calibration sessions. Block O corrects these.
13. **2026-12-09, block O** (tone rule; Table 1 inertia; lR; 5.1 leftovers; 2.1.2 marker; 5.2 as
    in Paper 2). Output `Paper3_condensed_rev09Dec_O_tracked.docx` (block N accepted, then 15
    insertions and 28 deletions), log `PAPER3_REVISION_LOG_2026-12-09_O.md` written in Revision by
    the chat (first block to use the Filesystem extension there; a copy was also downloaded).
    Checked 2026-12-09:
    - The reject view equals the accepted view of `Paper3_condensed_rev09Dec_tracked.docx`.
    - O1–O6 exactly as asked; besides them only the end-of-paper marker list changed (O4 renames,
      the new 5.2 marker, the IMU entry now Section 5.1 only).
    - No "10.45", "kg·m²", "calibration session", "dress rehearsal" or "flow-straightening" left;
      "calibrated" only in "field-calibrated simulator" (future work).
    - New 5.2 paragraph: setting, problem, what is done, in the Paper 2 manner; 185 words.
    - Carry-overs to the next block: the O5 marker missing from the Sections 1–2 marker list;
      "Section 3.4" in 5.2 to read "Section 3.4.3".
14. **2026-12-09, block P** (Section 6.1, first two answers and a marker for the third; 6.2 sentence
    on the water runs; marker lists; 5.2 reference to 3.4.3). Output
    `Paper3_condensed_P_tracked.docx` (block O accepted, then 12 insertions and 11 deletions), log
    `PAPER3_REVISION_LOG_P.md` written in Revision by the chat. Checked 2026-12-09:
    - The reject view equals the accepted view of `Paper3_condensed_rev09Dec_O_tracked.docx`; the
      only changes are P1–P4.
    - Every number of 6.1 is printed in Section 4 or Tables 11–13 (the chat's ledger, checked
      against Section 4); "about half" describes 70 of 135.
    - The chat corrected the brief: Figure 7 has five encounter panels, not six (panel (a) has no
      target), so 6.1 says "the encounter episodes of Figure 7" without a count.
    - 6.1 is 447 words against about 400; accepted (the evidence items of the brief).
    - No "compliant" or "compliance" added.
    - Carry-overs: the reference layouts in 5.1 and 6.2 (the chat asked); marker-list headings
      dated 8 December.
15. **2026-12-09, block Q** (Section 5.3; field-trial-design markers resolved; layouts in 5.1 and
    6.2; marker-list dates). Output `Paper3_condensed_Q_tracked.docx`, log
    `PAPER3_REVISION_LOG_Q.md` written in Revision by the chat; the first block sent in a new chat
    ("Paper 3 — block Q"). Checked 2026-12-09:
    - The reject view equals the accepted view of `Paper3_condensed_P_tracked.docx`; the only
      changes are Q1–Q4.
    - 5.3 carries only the facts of Q1 (15 scenarios, 0.56 m/s, three runs, 0.2 m, 5°, 1 s) and
      the two new markers; no scenario names, selection rule or simulated success. The chat
      added one clause, "because the scan then holds only the pipe" (true: D-1).
    - No [PENDING — field-trial design ...] left; no "compliant" added (seven uses, all in
      reference titles, "noncompliant" or the Figure 2 [CHECK]).
    - 5.3 is 339 words against about 300; accepted.
    - Open points of the chat, taken into block R: 0.56 against 0.558 m/s; L1–L3 named only in
      5.3; the status line at the top still lists 5.3 and 6.1 as placeholders.
16. **2026-12-09, block R** (opening of Section 5; 0.558 m/s in 5.3; L1–L3 named in 3.4.1 and 5.1;
    status line). Output `Paper3_condensed_R_tracked.docx`, log `PAPER3_REVISION_LOG_R.md`
    (written in Revision with the device file-transfer tool, the Filesystem tool being limited to
    the asv-lidar folder). Checked 2026-12-09:
    - The reject view equals the accepted view of `Paper3_condensed_Q_tracked.docx`; the only
      changes are R1–R4.
    - R1 adds no number; no "0.56 m/s" left; L1–L3 named in 3.4.1 with [13] (already first cited
      in Section 1); the [CHECK] entry shortened and its Word comment marked resolved.
    - Open points of the chat: Table 10 and the Figure 7 caption still give the layouts without
      labels (carried over to the final Figure 7).
17. **2026-12-10, block S** (Figure 2 left out, Figures 3–7 renumbered 2–6; survey significance of
    narrow channels and Rule 9 in 1.1, 2.2.1 and 6.2; four references). Output
    `Paper3_condensed_S_tracked.docx`, log `PAPER3_REVISION_LOG_2026-12-10_S.md`, both written to
    Revision by the chat with the device file-transfer tool. Checked 2026-12-10:
    - The reject view equals the accepted view of `Paper3_condensed_R_tracked.docx` (529 lines, 0
      differing).
    - With every citation mapped back (1–13 kept, 17–81 to 14–78), the accepted view differs from
      R only by S1–S9: "(Algorithm 1, Table 2)", the state-machine placeholder and caption gone,
      the figure digits, the new paragraphs, the four entries, the two status entries, "reference 80"
      and "reference 79" in the open-items list, and "Figures 5 and 6" in the status list.
    - Reference entries 17–81 are word for word the old 14–78; the references are first cited in
      the order 1–82; the figures are first cited 1–6; no "3(g)" or "8(f)" anywhere; the interval
      "[2,676, 2,998]" in Table 1 untouched.
    - S6 is five sentences (Specht cited only for the harbor basin; [18] not repeated); S7 four
      sentences, no rule number on the two qualifications, the [CHECK — official COLREGs text]
      marker in the text; S8 two sentences, no rule cited.
    - One clause beyond the brief, accepted: S6 opens "restricted water carries the strictest
      survey requirements", which restates the S-44 fact that follows.
    - Open points of the chat, carried over (section 2): Word comment 4 on the References heading
      still gives the old numbers; the status-line date and the "as of 9 December 2026" heading.
18. **2026-12-11, block T** (Section 2 shortened; vessel table and one parameter table in the
    Paper 2 layout; Tables 4–6 dissolved, Table 7 condensed with the full table in the additional
    file as S9; Section 2.1.5 cut; fixes to [14], [18], [61], 5.1 run times, comments, dates).
    Output `Paper3_condensed_T_tracked.docx`, `Paper3_Additional_Material_rev11Dec.docx`, log
    `PAPER3_REVISION_LOG_2026-12-11_T.md`, written to Revision by the chat. Checked 2026-12-11:
    - The reject view equals the accepted view of `Paper3_condensed_S_tracked.docx` (the only
      differences are empty paragraphs and one math run that the text extractor shows for
      paragraph-mark revisions); the additional file's reject view equals rev09Dec.
    - Every number of the old Tables 1, 2, 4, 5, 6, 7 and 9 and of the old Algorithms 1–2 is in
      the accepted paper or the additional file (script check).
    - Tables 1–10 cited in order, Table 6 not cited in Section 2, no "2.1.5", no Froude [CITE];
      Eqs. 23 (x_TS) and 24 (x_enc) new, old 23–34 now 25–36; Algorithms 1 and 2 keep every step
      and render cleanly in Word; the five fixes and the 5.1 values as given; comment of 22 October
      on [80] deleted; dates 11 December 2026.
    - Pages (Word, all changes accepted): 38, the same as block S. Section 2 runs pp. 5–20 (was
      5–23), but Table 6 (91 rows, Paper 2 row spacing) takes pp. 21–23, so Section 3 grew by about
      two pages. References pp. 33–37, status list from p. 37.
    - Path-following input: the chat flagged that the old Table 6 said "estimated pose and surge"
      while the text says ground truth. The code reads ground truth (env.py RewardState: u_body,
      e_y from the true position), so the text is right.
    - Open points carried to the next block (section 2): merge the two "bounded before weighting"
      sentences after Eq. (25); define kappa_rel, kappa_eng and T_ext in words where they first
      appear; collisions checked at every 0.1 s physics step (lost from old Table 1); comma in
      "of Table 1, and delta the rudder angle"; comment 4 still names the Froude [CITE] and "the
      learner-settings table"; additional file: stale reference numbers from block S ([35] -> [38],
      [76,77] -> [79,80], [60] -> [63]) and S8 (supports 2.1.2) out of section order.
19. **2026-12-13, block U** (Tables 1 and 6 compacted; six Table 6 rows dropped; open points of
    entry 18 closed). Output `Paper3_condensed_U_tracked.docx`,
    `Paper3_Additional_Material_rev11Dec_U.docx`, log `PAPER3_REVISION_LOG_2026-12-11_U.md`, written
    to Revision by the chat. Checked 2026-12-14:
    - The reject view equals the accepted view of `Paper3_condensed_T_tracked.docx`, except empty
      paragraphs from paragraph-mark revisions and Eq. (13), whose deleted math runs the text
      extractor does not read; the XML shows "25 s" and "1.5" as tracked deletions with T_eng and
      kappa_eng inserted, as specified.
    - U1: paragraph spacing 0 pt and single line spacing set explicitly, top and bottom cell
      margins 50 -> 28 dxa (0.019 in), all tracked; no row heights existed. U2: the six rows gone
      (Normalization and Parallel simulators kept); their facts remain in the text (gamma = 0.951
      in 2.1.1; three seeds, 3.0 x 10^6 steps and the network in 3.1; score goal rate - 2 x
      collision rate and the 2.5 x 10^6 evaluation in 3.2). U3–U6 as given. U7: comment 4 names
      only the ship-domain [CITE] and "the parameter table of Section 3.1 (Table 6)"; the one
      [CITE] is still in 2.2.2.
    - U8: [38], [79,80] and [63] in the additional file, [13] and [71] unchanged; identification
      item now S1, S2–S8 renumbered with their internal cross-references.
    - Pages (Word, all changes accepted): 37 (block T 38). Table 6 still spans pp. 21–23
      (Table 7 on p. 24); References from p. 32 (was 33).
20. **2026-12-15, block V** (one meaning per symbol, symbols matched to the thesis, abbreviations
    at first use, Abbreviations and Nomenclature in the back matter). Output
    `Paper3_condensed_V_tracked.docx`, log `PAPER3_REVISION_LOG_2026-12-13_V.md`, written to
    Revision by the chat; the additional file unchanged. Checked 2026-12-15:
    - The reject view equals the accepted view of `Paper3_condensed_U_tracked.docx`, except the
      tracked math deletions in Eqs. (6), (23) and (24), which the text extractor does not read.
    - V1–V9 as given. Two deviations, accepted: the matched pairs are set as plain script M
      (U+2133), not the bold script letter of the brief, to match the other set letters; AIS was
      changed in Section 1.2.2, where its first use is, not 1.2.3. a1 and a2 were set bold, while
      the text set the other actions italic (closed by block W, which sets them all bold).
    - V10: 25 abbreviations and 52 symbol rows as in PAPER3_NOMENCLATURE.md, borderless,
      Times New Roman 10 pt, after the Data Availability Statement. The chat's check found twelve
      rows that did not match the text (symbols without words at first use: x, y, u, r, Teng,
      dclr, Rmax, areq; n used before its definition; upright LOA in two equations; italic
      actions against bold rows; the tau row's meaning), LOS-DWA not defined at first use,
      "COLREG" in 1.2.1, and two letters with two meanings (T for episode length and thrust; n
      also the episode count of Table 9). All are closed by block W and the corrected source file.
      The chat also listed symbols used in an algorithm or equation and again only as a value in
      Table 6 (the tracker parameters, Nper, Ts, dsafe); the list's opening sentence now says that
      Table 6 does not count as a second place.
    - Pages (Word, all changes accepted): 39 (block U 37); Abbreviations from p. 32, Nomenclature
      p. 33, References from p. 34.
21. **2026-12-16, block W** (closing the V10 check: bold action and observation vectors, Tep,
    words for x, y, nu, Teng, kappa_eng, dclr, Rmax and areq, italic LOA, LOS-DWA and COLREGs
    wording, no n in Table 9, list rows from the corrected source file). Output
    `Paper3_condensed_W_tracked.docx`, log `PAPER3_REVISION_LOG_2026-12-15_W.md`. Checked
    2026-12-16:
    - The reject view equals the accepted view of `Paper3_condensed_V_tracked.docx`, except the
      tracked math deletions in Eqs. (1), (5a), (18b) and (19).
    - W1–W12 as given; every quoted sentence found once in the accepted text. Beyond the brief,
      accepted: line 16 of Algorithm 3 also set bold (the brief said lines 2–14). The lists keep
      52 rows and 25 abbreviations.
    - The chat's repeat check left four points, all in block X: Table 6 still writes T and n for
      the episode cap and cruise setting; the Table 9 note now opens in lower case; the LOS-DWA
      wording at first use differs from the row; tau has no words at either use. It also noted
      upright Greek letters in the prose (X6). (·)OS, (·)TS and UOS, UTS stay without words, as
      clear from context.
    - Pages (Word, all changes accepted): 39; Abbreviations p. 32, Nomenclature p. 33, References
      from p. 34.
22. **2026-12-16, block X** (last points of the symbol check: Table 6 Tep and nc, Table 9 note,
    LOS-DWA wording, tau in words, Greek scalars italic). Output `Paper3_condensed_X_tracked.docx`,
    log `PAPER3_REVISION_LOG_2026-12-16_X.md`. Checked 2026-12-16:
    - The reject view equals the accepted view of `Paper3_condensed_W_tracked.docx` exactly; the
      accepted view differs only in the seven paragraphs of X1–X5 (wording as given).
    - X6: 49 Greek letters set italic, formatting only (sigma 12, rho 7, psi-hat 6, alpha 5, theta 4,
      phi 3, and others), none in reference titles; Delta as operator, subscripts and bold vectors
      left as they were. Left upright by the chat, accepted: Delta_brk (reads as a gap) and the
      stored plan Pi (not a scalar, like the other set letters).
    - Still open, accepted as clear from context: (·)OS, (·)TS and UOS, UTS without words; IMU and
      DOI only inside markers. Typeface point carried to section 2: Latin û, v̂, r̂, êy upright.
    - Pages (Word, all changes accepted): 39; Abbreviations p. 32, Nomenclature p. 33, References
      from p. 34.

23. **2026-12-23, block Y** (claims reduced after the mock review, Y1–Y12). Output
    `Paper3_condensed_Y_tracked.docx`, log `PAPER3_REVISION_LOG_2026-12-23_Y.md`. Checked 2026-12-23:
    - The reject view equals the accepted view of `Paper3_condensed_X_tracked.docx` exactly; the
      accepted view differs only in the 14 paragraphs and cells of Y1–Y12, with the wording as given.
    - "Narrow-channel convention" was expected to be gone but remains in Sections 3.3 and 6.2: the
      brief did not name those two places. Closed by block Z (Z4).
    - Eight further points reported by the chat, all taken into block Z.
    - Pages (Word, all changes accepted): 39.

24. **2026-12-23, block Z** (points left open by block Y, Z1–Z10; changes dated 24 December). Output
    `Paper3_condensed_Z_tracked.docx`, log `PAPER3_REVISION_LOG_2026-12-24_Z.md`. Checked 2026-12-23:
    - The reject view equals the accepted view of `Paper3_condensed_Y_tracked.docx` exactly; the
      accepted view differs only in the 16 paragraphs and cells of Z1–Z9, with the wording as given.
    - Z10: û, v̂, r̂ and êy italic at every place named; the bold vectors unchanged.
    - "Encounter-consistent", "narrow-channel convention", "final policy" and "once per policy" are
      gone; "held out" remains only where the text denies it (Sections 4.4 and 6.2).
    - Pages (Word, all changes accepted): 40, one more than block Y. The references end on p. 39; the
      overflow is 11 lines of the internal list of open markers. LibreOffice gives 39.
    - Z11–Z14 added directly in the .docx on 2026-12-23 (the off-policy advantage in 4.1, "for the
      headline evaluation" in 3.4.1, the operating convention stated in 2.2.1, the pooled range
      italic). The reject view still equals the accepted block Y text.
    - Z15–Z17 added directly in the .docx on 2026-12-24 (four pooling changes in 2.3.1; the Data
      Availability Statement; the Table 1 marker of 2.1.2 and two status-list entries deleted). The
      reject view still equals the accepted block Y text; 40 pages, the references end on p. 39.
    - Z18–Z23 added the same day (reference widths, pooling sentence, values cut or moved).
      The reject view still equals the accepted block Y text; 40 pages, the references end on p. 39.

### Text of block G (sent 2026-11-05)

Checked on 2026-11-04: section 18 gives 361 of 1,000 episodes with a change (0.361). The clause
"g_u = 1 while the runtime stop is latched" is in `src/reward/terms.py` (`estop_active`), set in
`src/env.py` from `self.estop`, the in-extremis stop of `src/emergency_stop.py`; the reported
layer's stop (`src/safety_estop.py`, `_stop`) sets `_v2_brake` and `emergency_stop_committed`,
not that latch, and the layer is off in training, so the clause applies to no reported run. The
reference is the standard tutorial on the method (the author checks it, as every reference). Also
verified, for the log's "not checkable" items: `planning_records/SAFETY_V21_PLAN.md` gives the
validation figures (section 15) and states that the layer-off run reproduces the test-set run of
the deployed policy in all 1,000 episodes (outcome and steps identical, returns equal to
rounding).

```
Apply the following changes to the attached Paper3_Sections1-4_with_placeholders_rev26Oct_tracked.docx as tracked changes dated 5 November 2026 (author "Claude"), keeping every earlier tracked change and comment, and save the result as Paper3_Sections1-4_with_placeholders_rev05Nov_tracked.docx. G1–G3 resolve three flags of the 26 October log; G4–G6 bring the text of Figures 4–6 in line with the final figures. Figures 1–3 are not touched. Report each change in a short revision-log addendum.

G1. Table 13, last row: replace "0.36" with "0.361" (361 of the 1,000 episodes; planning/MASTER_ARTIFACT_RESULTS.md, section 18). In the Section 4.5 text, replace "and in 36 % of the episodes" with "and in 36.1 % of the episodes".

G2. Section 2.3.3, after Eq. (18): replace "Ueff is Uref except under a carve-out (Eq. 19), and gu = 1 while the runtime stop is latched." with "Ueff is Uref except under a carve-out (Eq. 19)." The clause refers to a stop latch that no reported run sets: the layer is off in training, and the stop of the layer of Section 2.3.4 does not use that latch.

G3. Section 2.3.4: cite the cross-entropy method at "a cross-entropy search", with the reference "de Boer, P.-T.; Kroese, D.P.; Mannor, S.; Rubinstein, R.Y. A tutorial on the cross-entropy method. Ann. Oper. Res. 2005, 134, 19–67." Insert it in the reference list in order of first citation, renumber every later reference and its citations, and cite it also in the "Search" row of Algorithm A3's parameter table.

G4. Figure 4. The figure groups the null and no-target episodes as "No encounter" and adds the whole test set as "All". Replace the placeholder text with "[Figure 4 placeholder] Success by encounter type on the test set (no encounter, that is, null and no-target episodes; head-on; crossing from port; crossing from starboard; overtaking; being overtaken; and all episodes): grouped bars, learners as the three-seed mean with the individual seeds and the seed range, LOS-DWA and the encounter-specific VO hatched without an interval." Keep the caption.

G5. Figure 5 plots the validation-set success rate, not the selection score.
 (a) Replace "Figure 5 shows the validation-set score during training. Every SAC and TQC run reaches its best validation score at 2.8 × 10⁶ steps or later and scores higher at 3.0 × 10⁶ than at 2.0 × 10⁶ steps; the best scores range from +0.300 to +0.411 for SAC, from +0.267 to +0.378 for TQC, from −0.033 to +0.100 for PPO, and from −0.289 to +0.033 for recurrent PPO." with "Figure 5 shows the validation-set success rate during training. Every SAC and TQC run reaches its best validation score (goal rate − 2 × collision rate, Section 3.2) at 2.8 × 10⁶ steps or later and scores higher at 3.0 × 10⁶ than at 2.0 × 10⁶ steps; the best scores range from +0.300 to +0.411 for SAC, from +0.267 to +0.378 for TQC, from −0.033 to +0.100 for PPO, and from −0.289 to +0.033 for recurrent PPO (Table 10)."
 (b) Replace the placeholder text with "[Figure 5 placeholder] Validation-set success rate every 2 × 10⁵ steps for the four learners: three-seed mean, individual seeds and seed-range band, with the curriculum stage boundaries marked."
 (c) Replace the caption "Validation-set score of the four learners during training." with "Validation-set success rate of the four learners during training."

G6. Figure 6, panel (f), now a different episode with a constant-velocity target.
 (a) Section 4.2: replace the sentence beginning "When being overtaken (f), in the basin on a slanted leg without panels and by a reactive target (Section 3.4.2), …" and ending "… and once the target is past, it regains the path and speeds up." with "When being overtaken (f), in the basin on a slanted leg without panels and by a constant-velocity target, the own ship keeps within 0.10 m of its track and within 0.074 m/s of its speed until the target is within 2.5 m, at 0.53–0.60 m/s; as the target passes on its port side (CPA 1.9 m at 9.5 s), the own ship moves up to 0.52 m off its path, and once the target is past, it speeds up to about 0.9 m/s and reaches the goal at 18.5 s."
 (b) In the same paragraph, replace "In panel (f), the speed change of +0.14 m/s is inside that band but above the 0.10 m/s at which the speed part of the hold term grows linearly (Eq. (27)), and the turn and the slowing come once the target is close; both reflect the competition between stand-on course keeping and the ship-domain term stated in Section 6.2." with "Panel (f) stays inside the 0.10 m/s at which the speed part of the hold term grows linearly (Eq. (27)) until the target is within 2.5 m; the room it then gives is small, and some such room appears in each of the 29 successful being-overtaken episodes with a CPA of 1.2–4.5 m, and it reflects the competition between stand-on course keeping and the ship-domain term stated in Section 6.2."
 (c) In the Figure 6 caption, replace "The target of panel (f) is reactive (Section 3.4.2); the other targets keep their course and do not give way, and the target of panel (d) changes speed once." with "The targets keep their course and do not give way; the target of panel (d) changes speed once."
 (d) The figure's panel titles now read "Crossing from port" and "Crossing from starboard"; the caption already uses these terms.
```

### Text of block I (sent 2026-11-23)

Requested 2026-11-23. The paper reports the formulation and the deployed policy first. The other
learners and the classical methods are baselines, described enough to justify the choice of
learner, with one comparison table.

The block touches Sections 1.3, 3, 4.1, 4.3 and 6, Appendices B, F and G, and the references. It
leaves Section 2 and Sections 4.2, 4.4, 4.5 and 5 unchanged. Block H touches only Sections 2.1.3,
2.3.4 and 5, so the two blocks are independent: either can run first, the second on the first's
output after its changes are accepted. Section 6.1 moves to block J.

**Attachments** (four):
1. `Paper3_Sections1-4_clean_rev05Nov.docx`, or block H's output with its changes accepted.
2. `static_dynamic_obstacles/planning/PAPER3_CLAIMS_AND_TABLES.md`. Attach it until the
   2026-11-23 version is pushed and synced. It holds the restated Q2, C-11, C-12 and C-13 and the
   section "Why SAC".
3. `PhD/Publications/Autonomous_Surface_Vessels_Path_Following_and_Static_Obstacle_Collision_Avoidance_using_Deep_Reinforcement_Learning.pdf`
   (Paper 1, ICMCR 2026).
4. `PhD/Publications/Deep Reinforcement Learning Control for Path Following and Static Obstacle Avoidance for Autonomous Surface Vessels.pdf`
   (Paper 2, reference [13]).

Output: `Paper3_Sections1-4_rev23Nov_tracked.docx`, or `Sections1-5` if block H has been applied.

Checked on 2026-11-23 against the two papers:
- **Paper 1, Table III:** over 1,000 randomized static-obstacle episodes, SAC succeeds in
  90.0-95.5 % and PPO in 49.4-67.4 %, across five reward weightings (0.5-0.9). The study used raw
  LiDAR beams and rudder-only control.
- **Paper 2, Section 3.3.2:** it restates the Paper 1 figures.
- **Paper 2, Section 2.5.1:** it gives three reasons for SAC: continuous rudder and propulsion
  commands, off-policy sample efficiency over randomized layouts, and entropy-driven exploration.
- **Paper 2, Section 2.5.2 and Table 5:** a PPO baseline with the same observation, action, reward,
  terminations and curriculum, over 500 episodes. The three SAC seeds reach 92.4 % and the three
  PPO seeds 90.5 %; the deployed SAC policy alone reaches 95.0 %.
- **Paper 1 reference details:** the authors are those of [13] in the same order; the venue is the
  2026 4th International Conference on Mechatronics, Control and Robotics (ICMCR), Tokyo, Japan,
  20-22 March 2026, pages 81-87, doi 10.1109/ICMCR69541.2026.11533898. The location and dates
  come from the DOI's Crossref record; the pages match the PDF.
- **Paper 1 contradicts itself:** its abstract names λ = 0.5 as the best trade-off, but its text
  names 0.7. The block cites only the success ranges.

```
Apply the following changes to the attached Paper 3 draft as tracked changes dated 23 November 2026 (author "Claude"), keeping every existing comment, and save the result as Paper3_Sections1-4_rev23Nov_tracked.docx (Sections1-5 if Section 5 is already written). The block reframes the paper around the formulation and the deployed policy: the deployed policy is reported first, and the other learners and the classical methods are baselines, described as far as they justify the choice of learner and summarized in one comparison table. Follow the attached claim ledger (PAPER3_CLAIMS_AND_TABLES.md, Part 1: the central questions, the section "Why SAC", and rows C-1, C-11, C-12 and C-13). Change no number that is already in the draft, and add no number except the Paper 1 and Paper 2 figures given in I3. Report each change in a short revision-log addendum, and give the main-text word count (Sections 1-7) before and after.

Rules: impersonal voice; American spelling; COLREGs-aware, never compliant; validation set, coupled and decoupled as in the draft. No internal identifiers in the paper text: no claim numbers, file names or code names. Keep these three statements, which the reframing must not lose:
- The choice between SAC and TQC used the test set, and the field trials are the independent evaluation.
- The SAC three-seed mean and seed range are reported beside the deployed seed.
- The formulation was developed with PPO.

I1. Section 1.3, first paragraph.
- Replace "Four learners—PPO, recurrent PPO, soft actor–critic (SAC), and truncated quantile critics (TQC)—are trained on the same frozen formulation; the deployed policy is the better of SAC and TQC on the held-out test set, and the remaining learners and two classical methods serve as baselines on the same set." with "The deployed policy is trained with soft actor–critic (SAC), the learner of the authors' earlier studies on the same vessel [P1,13]; three further deep reinforcement learning learners, trained on the same frozen formulation under one protocol, and two classical methods serve as baselines on the same held-out test set."
- Replace the central-question sentence with: "The central questions are whether the deployed policy completes the navigation task while producing encounter-consistent behavior, including in channels and among static obstacles where the room to maneuver is limited; how it compares with the learned and classical baselines on the same episodes; and how it performs in physical basin trials."
Here and below, [P1] stands for the new reference of I10.

I2. Section 1.3, contribution 3. Replace the bullet with: "A deployed policy and its benchmark. The deployed policy is trained with SAC, the learner of the authors' earlier studies [P1,13], and is benchmarked on the held-out test set. The baselines are PPO, recurrent PPO and truncated quantile critics (TQC), trained under the same protocol (3.0 million environment steps, three training seeds, checkpoints selected on a separate validation set), and two classical methods: an encounter-specific velocity-obstacle method [31], and line-of-sight guidance with proportional–integral–derivative heading control and a dynamic-window avoidance layer [21]. All of them use the same perception pipeline. Seed variability is reported with every learner result."
In the paragraph "The remainder of the paper…", replace "Section 3 describes the learners, the training protocol, the classical comparators, and the evaluation design." with "Section 3 describes the deployed learner and the baselines, the training protocol, and the evaluation design."

I3. Section 3.
- Retitle it "Training, baselines, and evaluation design", and retitle 3.1 "Deployed learner, baselines, and policy architecture". Adjust the section's opening paragraph to match.
- Replace the first paragraph of 3.1 with a paragraph that makes these points, in this order:
  (a) The deployed policy is trained with SAC [70], an off-policy maximum-entropy actor–critic method.
  (b) SAC is the learner of the authors' earlier studies on the same vessel. It was chosen there for continuous rudder and propulsion commands, for the sample efficiency of off-policy learning over randomized layouts, and for entropy-driven exploration [13].
  (c) In the first study, with raw LiDAR beams and rudder-only control, SAC completed 90.0–95.5 % of 1,000 randomized static-obstacle episodes against 49.4–67.4 % for PPO, across five reward weightings [P1].
  (d) In the second study, against a PPO baseline trained on the same observation, action, reward and curriculum, the three SAC seeds reached 92.4 % against 90.5 % for PPO on 500 episodes [13].
  (e) Both studies concern path following among static obstacles without a target vessel, so they motivate the choice for this task rather than establish it.
  (f) Three further learners are therefore trained on the frozen formulation under the same protocol as baselines: proximal policy optimization (PPO) [68], recurrent PPO with long short-term memory (LSTM) [69], and TQC [71], a distributional variant of SAC.
  (g) Keep the existing statements, shortened: the library versions [72]; training from scratch with no warm start from [13], whose observation and reward differ; library defaults except the common discount and reward normalization, with every setting in Appendix B (the PPO rollout and Kullback–Leibler settings and the SAC/TQC warm-up go there only); no setting tuned per learner or per seed; and "The formulation was developed with PPO, but it refers to no learning algorithm."
- Keep the network paragraph, and make clear that it is the deployed policy's network, shared by the baselines.

I4. Section 3.2. Keep, in about half the length:
- the protocol: three seeds, 3.0 × 10⁶ steps on the curriculum of Section 2.3.5, 10 simulators;
- validation every 2 × 10⁵ steps with the layer off, scored as goal rate − 2 × collision rate, with each seed represented by its best checkpoint;
- the final models evaluated beside them, as decided before any final model was tested;
- "Every trained seed is reported";
- the two-step deployment rule and the sentence that the test set decides the deployed learner family as well as measuring it, with the field trials as the independent evaluation.
Move to Appendix B: the run histories (seed 0 trained to 2.5 × 10⁶ steps and continued; TQC seed 2 resumed from its 7.5 × 10⁵-step checkpoint; the extra SAC and TQC check at 2.5 × 10⁶ steps) and the retraining rule (only for a documented defect; seeds added for every learner).

I5. Section 3.3, about half the length.
Keep:
- that both comparators see only what the policy sees and act through the same actuator limits;
- the shared LOS guidance [73];
- one or two sentences each on what LOS-DWA does: a dynamic window simulated through the identified vessel model, knowing obstacles but no rules;
- and what the encounter-specific VO does: this study's interpretation of [31], not their implementation, which reads the formulation's encounter assessment and convention and treats the passing side as a hard constraint while engaged;
- that both are tuned on the decoupled part of the validation set with the learners' score and fixed before the test set;
- the sentence on Kuwata et al. [19].
Move to Appendix F, beside Algorithms A1 and A2, where they are not already there:
- the mechanics (the 9 m and 1.0 m triggers, the 56 candidates, the rejection gaps, the scoring terms, the candidate sweep and the domain penalty);
- the tuning grids and scores.

I6. Section 4, opening paragraph. Shorten it. Keep the reporting conventions in one sentence, then state the deployed policy and why in two sentences: SAC is retained by the rule of Section 3.2 (three-seed mean 0.846 against 0.830 for TQC), and seed 0 has the best validation score of the SAC seeds (+0.411). Drop the comparison of seed 0's test-set success with the other SAC seeds here; 4.1 gives it.

I7. Section 4.1, rewritten in this order.
(a) The deployed policy first. Give its success overall, decoupled and coupled; its collisions by type; its ship-domain intrusions; and its hull-to-hull clearance, all from Table 9. Give beside them the SAC three-seed mean and range (0.846, 0.827–0.865), so that the single seed is read against its family. Then the coupled episodes as its main difficulty, with obstacle collisions as the main coupled failure, and the basin and channel comparison.
(b) Against the classical comparators: keep the LOS-DWA and encounter-specific VO comparisons with their exact McNemar tests, overall, decoupled and coupled. Shorten the VO paragraph to its overall result, its boundary-collision rate and its clearance; move its per-type figures and its weakest case to the notes of Appendix G.
(c) Against the learned baselines, one paragraph:
- every off-policy seed succeeds more often than every on-policy seed (lowest 0.815 against highest 0.757);
- the gap lies in target collisions and domain intrusions, not obstacle collisions;
- this agrees with the authors' earlier SAC-over-PPO results [P1,13], obtained with earlier formulations, although the formulation was developed with PPO;
- the SAC and TQC means differ by less than their seed spread, so no ranking between them is claimed;
- the final models change no conclusion and would also select SAC (one sentence, pointing to the per-run table now in Appendix G);
- every SAC and TQC run reaches its best validation score at 2.8 × 10⁶ steps or later (one sentence, pointing to the learning curves now in Appendix B).
(d) Encounter types (Figure 4) for the deployed policy, with the other methods in one sentence.
Keep Table 9 as the single comparison table. Order its columns as deployed policy, SAC (three seeds), TQC, PPO, recurrent PPO, LOS-DWA and encounter-specific VO, and give the seed range under each learner's success.
Move Table 10 to Appendix G and Figure 5 to Appendix B, with their notes and captions. Remove the paragraph on recurrent PPO seed 1 and keep it as one sentence in the note of the moved table.

I8. Section 4.3. Report the deployed policy and the two classical comparators in the prose, and leave the other learners to Table 11. Keep:
- the noncompliant head-on result (60 of 66 against 65 of 66);
- the speed-change result (0.808 to 0.620, against LOS-DWA 0.564 to 0.553 and the encounter-specific VO 0.455 to 0.427);
- the episodes without a target;
- the note that differences below about 0.05 are not interpreted.

I9. Section 6.
- 6.1 placeholder: restate the three central questions as in I1.
- 6.2: shorten the learner sentences to one: three seeds give a limited estimate of training variability, so no ranking between SAC and TQC is drawn. Keep the sentence that the deployed learner family is chosen on the test set and that the field trials are the independent evaluation.
- 6.3: keep "Choosing the deployed learner on a second held-out set…".

I10. References. Add Paper 1 at its first citation, renumbering the later references and every citation to them: "Tran, N.H.; Nguyen, H.D.; King, P.; Tran, M. Autonomous surface vessels path following and static obstacle collision avoidance using deep reinforcement learning. In Proceedings of the 2026 4th International Conference on Mechatronics, Control and Robotics (ICMCR), Tokyo, Japan, 20–22 March 2026; pp. 81–87. https://doi.org/10.1109/ICMCR69541.2026.11533898." Renumber the tables and figures that follow the moved ones, and update every cross-reference.
```

### Text of block H (sent 2026-11-23)

Requested 2026-11-11; amended 2026-11-14 (gyro bias tied to the IMU marker; turns at the
cruise setting added to the calibration). The field-trial and calibration plans are final apart from the open
platform items (target vessel D-1, ground-truth method D-2, IMU O-2, telemetry O-1/P-1, pose
reference point O-9, shore laptop P-10/P-11, independent stop P-12), which the text marks
[PENDING]. 5.3, 5.4, 6.1 and 6.2 are out of this block except for the 5.3 phrase in H4.

**Attachments** (six). The planning files are attached as well as synced, because the synced
project lacks the 2026-11-07 registration of C-15 to C-20 (uncommitted), and `field_deployment/`
is outside `planning/`:
1. `Paper3_Sections1-4_rev23Nov_tracked.docx` (`PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/`),
   the output of block I; the block accepts its changes first
2. `static_dynamic_obstacles/planning/FIELD_TRIALS_PLAN.md`
3. `static_dynamic_obstacles/planning/FIELD_CALIBRATION_PLAN.md` (the 2026-11-14 version, with the
   RPM 6 turns; uncommitted)
4. `field_deployment/README_P3_BRIDGE.md`
5. `static_dynamic_obstacles/planning/PAPER3_CLAIMS_AND_TABLES.md` (working copy)
6. `field_deployment/trial_analysis/README_TRIAL_ANALYSIS.md` (working copy, uncommitted)

Output: `Paper3_Sections1-5_rev11Nov_tracked.docx`.

Checked on 2026-11-11 against the code and the plans:
- Training applies no per-beam range noise, beam dropout, grazing no-return or aft mask:
  `LIDAR_DROPOUT_P = 0.0`, `LIDAR_NO_RETURN_GRAZING_DEG = 0.0` and `LIDAR_AFT_MASK_HALF_DEG = 0.0`
  in `src/constants.py` and `configs/baseline_v3.json`; ranges are exact ray casts with the 1 m
  dead zone. "Which training does not model" therefore holds for range noise, dropout, the
  black-wall return rate and aft self-occlusion; 2.3.1 already says so.
- The trial families (A no target, B open basin, C on the reference layouts) contain no channel
  layout, so the 5.1 channel sentence and the last sentence of 2.1.3 change (H2, H5).
- The bench figures in H2 are those of `README_P3_BRIDGE.md` (development laptop, 2026-11-05):
  parity 32/32 runs and 1,497 decisions; staleness 6/6; July logs 19 replays and 1,085 decisions;
  command path p99 37.9 ms on test-set streams and 86 ms from the LiDAR line to the sent command
  on the July logs; E1 in the loop p99 0.89 s and 2.06 s; phantom tracks on 42 % of decisions,
  61 % of them within 1 m of the map boundary or beyond, stops in 15 of 19 replays.
- Since 2026-11-14 session 1 runs turning circles at helm 50 and 100 %, both signs, and a 20/20
  zig-zag (2 repeats, both initial directions) at the cruise setting RPM 6, beside the RPM 12 sets
  (four helm settings, both signs; 20/20 and 10/10 zig-zags) and the RPM 18 pair; the crash stops
  stay at RPM 9-15 and the surge sweep starts at RPM 6. Session 1 is about 4 h 50 min ("about
  5 h"), session 2 about 4 h. The coverage groups of `README_TRIAL_ANALYSIS.md` include the RPM 6
  turns; H3(c) names the two speeds and gives no numbers.
- Gyro bias exists only if an IMU is fitted (O-2 open), so H3(a) ties it to the IMU marker.
- The "Definitions fixed here" table of `README_TRIAL_ANALYSIS.md` is not yet confirmed: H3
  describes the comparison levels and leaves the counting rules, seed counts and the twin's
  success rule to the pre-registration.

```
First accept every tracked change of 23 November 2026 in the attached Paper3_Sections1-4_rev23Nov_tracked.docx. Then apply the following changes as tracked changes dated 11 November 2026 (author "Claude"), keeping comments 0, 1 and 4–7, and save the result as Paper3_Sections1-5_rev11Nov_tracked.docx. The block writes Sections 5.1 and 5.2 from the attached field-trial plan (FIELD_TRIALS_PLAN.md, sections 2–7 and 10), calibration plan (FIELD_CALIBRATION_PLAN.md, sections 1–7 and 9), bridge record (README_P3_BRIDGE.md), claim ledger (PAPER3_CLAIMS_AND_TABLES.md, Part 1 section 2 and the F tables of Part 2) and trial-analysis record (README_TRIAL_ANALYSIS.md); where a synced copy differs, the attached copy holds. Sections 5.3 and 5.4 stay placeholders except for H4. Report each change in a short revision-log addendum, with every number in 5.1 and 5.2 traced to its file and section.

Rules for the new text: methods only, in the present tense, as a design that the sessions carry out; no field result, since none exists yet; impersonal voice; American spelling (localization, behavior, maneuver, centered), although the attached files use British spelling; COLREGs-aware, never compliant; "rule-consistent" for the track-based conditions of Section 3.4.3, although the analysis code calls them compliance; validation set, coupled and decoupled as in the draft. No internal identifiers in the paper text: no E1, D-4, P-7, S1-A, T-14, C-20 or file names; write "the runtime safety layer (Section 2.3.4)", "the pre-committed thresholds", "the dress rehearsal". The safety layer's would-be interventions are always reported apart from the policy. Open platform items are written as highlighted markers, not stated.

H1. Section 2.3.4, last paragraph. Delete "In the field trials, the same code also serves as an operator-latched stop (Section 5)." At the end of the paragraph, after "…between learned behavior and externally enforced intervention.", add: "In the field trials, the layer runs in shadow mode: it decides at every decision step and every decision is logged, but none of its commands reaches the vessel, and an operator stop is the physical safety (Section 5.1)." Delete comment 8, which this resolves.

H2. Section 5.1 (Platform and setup): replace the placeholder with method text covering, in this order:
 (a) The vessel, its two-dimensional LiDAR and the 10 × 25 m basin of the previous study [13]; the deployed policy (SAC seed 0, the best validation checkpoint) is used unchanged, and the bridge refuses any other file (it checks the checkpoint's hash and its configuration against the code).
 (b) The shore-side bridge makes one decision per LiDAR frame at 2 Hz. The observation is built by the simulator's own environment code with only its sensor models replaced by the measured scan, the estimated pose and the measured ego motion, so the map gate, the 27 pooled sectors, the seven boundary rays, clustering, tracking, the encounter classification and latch, and the 70-value observation are the code of Section 2.3, unchanged; no physics or target is simulated. The command mapping is the training one (Section 2.1.1): no rudder command limiter, propulsion from zero to twice the cruise setting, no astern from the policy.
 (c) Localization: a scan-to-map pose anchored on surveyed fixed features of the facility, with the bridge running in the registered map frame, so that the navigable polygon is the map's, as in simulation (Section 2.1.3). Markers: [PENDING — IMU on the vessel and its clock]; [PENDING — telemetry rate and pose resolution]; [PENDING — pose reference point, hull or LiDAR, settled in the first calibration session].
 (d) The safety layer in shadow mode. The layer of Section 2.3.4 runs in a separate process off the command path, so it never delays a command. It decides at every decision and each decision is logged; its brake request is cleared, and its model of its own rudder is advanced with the command actually issued, so that it judges the vessel the policy is steering; its first would-be stop is permanent, as an active stop would be, so later decisions report the stop. The learned behavior on the water is therefore the policy's own, as in Section 4, and the layer's would-be interventions are measured on the water and reported apart. The operator stop on the bridge is always armed, and a second stop does not depend on the shore laptop [PENDING — independent stop, tested on the bench]. An optional block with the layer active is run only if the layer decides within the 0.5 s decision interval on the shore laptop (its 99th percentile was 0.89–2.06 s per decision on a development computer) and the speed controller reverses [PENDING — reversal test]; otherwise no active run is made.
 (e) Bench checks, stated as bench results and not as field results: replaying 16 test-set episodes through the bridge in shadow and in active mode, 32 runs and 1,497 decisions, gives the simulator's observation, action, issued command and every safety-layer decision exactly; all 19 logs of the July 2026 campaign replay in shadow mode (1,085 decisions) without error; the command path's 99th percentile is 0.04 s per decision on test-set streams and 0.09 s from the LiDAR frame to the sent command on the July logs, on a development computer [PENDING — the shore laptop's figures].
 (f) Phantom moving tracks, as a bench finding that conditions the trials (in 5.1 or in 5.4, at the author's choice; never as a trial result): in the July logs, which hold no target and were run open loop by the previous study's policy at about twice the deployed cruise speed, 42 % of decisions carry a moving track, 61 % of them within 1 m of the map boundary or beyond it, and the shadow layer would commit a stop in 15 of the 19 replays. The trials start only once the dress rehearsal shows that the registered map frame removes them; otherwise their remaining rate is reported with its effect on the target branch.
 (g) What is logged per decision on one clock: the raw ranges, the pose and ego estimates fed to perception, the observation, the policy action, the issued command, the tracks and encounter contexts, every safety-layer decision, and operator stops; target ground truth, video and the run sheet are kept beside them [PENDING — target ground-truth method, fixed after the calibration sessions].
 (h) Pre-registration: the scenario list and order, the metric definitions, the analysis scripts and the empty result tables are committed before the first trial session; invalid runs are kept and reported as invalid.
 Replace "Channel layouts can be staged inside the basin with virtual boundaries (Section 2.1.3); which layouts are run is part of the pending trial design." with a sentence stating that the trials use the three fixed reference layouts (the previous study's basin layouts [13], with 1.0 m panels) and open basin legs, that no channel layout is run on the water, and that Section 5.3 gives the scenarios. Delete comment 9, which (d) resolves.

H3. Section 5.2: retitle it "Vessel-model calibration and sim-to-field comparison" and replace the placeholder with method text covering:
 (a) Two basin calibration sessions before the trials, the first of about 5 h and the second of about 4 h. The first identifies: a sensing baseline, stationary at surveyed poses mid-basin and near the light and the matte black walls (gyro bias if an IMU is fitted [PENDING — IMU on the vessel and its clock]; localization drift at rest, range noise, the return rate against the black wall, aft self-occlusion; training models none of these LiDAR effects, Section 2.3.1); rudder steps that separate servo rate, lag and transport delay; a surge sweep from rest at 6–24 RPM and coast-downs, for the thrust curve and drag; crash stops at full astern with the rudder centered, from straight runs at 9, 12 and 15 RPM and from a steady turn at 12 RPM; turning circles of two full turns from settled speed, at four helm settings at 12 RPM and at helm 50 and 100 % at the cruise setting of 6 RPM, each to both sides, and at helm 50 and 100 % at 18 RPM; and 20/20 and 10/10 zig-zags at 12 RPM and a 20/20 zig-zag at 6 RPM. It ends with a check against pre-committed acceptance thresholds, so that a failed block is repeated the same day. The second session validates on data the fit has not seen: repeatability without refitting; an open-loop replay holdout that includes three crash stops; and a closed-loop dress rehearsal of the deployed policy through the bridge, in the trial configuration, on the reference layouts and an open leg with no target.
 (b) The fit uses the first session only, and the validation the second only; if a block has to be refitted with second-session data, the paper says so. The July 2026 logs remain the provenance of the model used in training; they lie at about twice the cruise speed (Section 2.1.2), so the first session's surge sweep starts at the cruise setting, and turning circles and a zig-zag are also run at it, the speed of the trials.
 (c) The four uses of the calibration: model provenance (an archived identification data set and the standard maneuvering quantities, reported in Appendix A); coverage, the identified dynamics against the plant randomization the policy trained on, with the turns compared at 12 RPM and at the cruise setting, and with the field results read as out-of-distribution transfer if they lie outside it; a calibrated analysis model for the comparison in (d); and the safety layer's physical assumptions, the measured reverse response and the drift after a stop from a turn against the weak and strong reverse models of its stop test (Section 2.3.4). The training simulator stays frozen: the calibrated model is an analysis model only, and no result of Section 4 changes.
 (d) The sim-to-field comparison at three levels. Open loop: the logged command sequences replayed through the training model and the calibrated model, with heading and position error against horizon. Closed-loop twin: each run re-simulated from its logged start, with the target scripted along its measured track and the same frozen policy, in both models and over several sensor-noise seeds, compared by outcome agreement and by each metric's field value against the twins' distribution. Population: field successes per family and cell against the test set's same cells, reported as counts with the small-sample caveat. If the calibrated twin reproduces the field better than the training model, the gap is attributed to the dynamics; otherwise, to perception, localization or disturbance; either outcome is reported. Do not state the counting rules, the number of seeds or the twin's success rule: they are fixed at the pre-registration [PENDING — analysis definitions, confirmed at pre-registration].
 This resolves [TBC — logs for the replay]; delete that marker.

H4. Section 5.3: replace "run by the deployed policy with the latched stop available to the operator" with "run by the deployed policy with the operator stop armed and the runtime safety layer in shadow mode (Section 5.1)". The rest of 5.3 and its [PENDING] marker stay.

H5. Section 2.1.3, last sentence: replace "Because the boundary is virtual, every channel width used here can also be staged inside the physical basin (Section 5)." with "Because the boundary is virtual, a channel narrower than the basin could also be staged inside it; the field trials of Section 5 run no channel layout."

H6. Four carry-overs from the 23 November revision. (a) Section 4.1, last paragraph: replace "against 0.859–0.901 for the other encounter types" with "against 0.859–0.901 for the head-on, overtaking, and being-overtaken episodes", as in the 5 November text (Figure 4 also has a no-encounter group). (b) Table 9, header of the third column: "SAC (three seeds)". (c) Section 1.3, contribution 3: "PPO, recurrent PPO, and truncated quantile critics (TQC)", with the serial comma used elsewhere. (d) Appendix B heading: "Learner settings and training runs", since it now holds the run histories and Figure A1.

H7. Marker lists at the end: delete the two [CHECK] entries of 26 October on the operator-latched stop and the [TBC — logs for the model replay] entry; add the [PENDING] markers of H2 and H3 under Sections 3–7, dated 11 November 2026; extend the header line's history with "Sections 5.1 and 5.2 written and the field role of the safety layer settled 11 November 2026".
```

### Text of block K (sent 2026-11-23)

Block H's text uses the development laptop's run times and leaves the shore laptop's figures
pending. The shore laptop is chosen and measured: the personal laptop, linked to the laptop that
controls the vessel as in July (`FIELD_CALIBRATION_PLAN.md` P-10, P-11 and T-14, 2026-11-14;
`field_deployment/README_P3_BRIDGE.md`, "Run time" and the parity table). On it the command path
meets the 0.5 s interval (p99 27.2 ms on test-set streams; LiDAR line to sent command p99 92 ms on
the July logs over loopback UDP, which the plan gives as 0.03 s and 0.09 s), the parity replay
passes again (32/32, 1,497 decisions), and E1 in the loop does not meet it (p99 0.887 s, 5.0 % of
decisions above 0.5 s). The vessel-link latency is in none of these figures, and the laptop-to-laptop
link is not tested on the bench. K3 ties "the July 2026 logs" of 5.2 to the identification data
of Section 2.1.2, which do not name the campaign.

**Attachment** (one): `Paper3_Sections1-5_rev11Nov_tracked.docx`, moved from Downloads to
`PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/`.

Output: `Paper3_Sections1-5_rev23Nov_tracked.docx`.

```
First accept every tracked change in the attached Paper3_Sections1-5_rev11Nov_tracked.docx. Then apply the following changes as tracked changes dated 23 November 2026 (author "Claude"), keeping comments 0, 1 and 4–7, and save the result as Paper3_Sections1-5_rev23Nov_tracked.docx. The shore laptop has now been chosen and measured, so two sentences of Section 5.1 change. Report each change in a short revision-log addendum.

K1. Section 5.1, safety-layer paragraph. Replace "An optional block with the layer active is run only if the layer decides within the 0.5 s decision interval on the shore laptop, where its 99th percentile was 0.89–2.06 s per decision on a development computer, and if the speed controller reverses [PENDING — reversal test]; otherwise, no active run is made." with "An optional block with the layer active would need the layer to decide within the 0.5 s decision interval on the shore laptop and the speed controller to reverse [PENDING — reversal test]. On the shore laptop, the layer's 99th percentile is 0.89 s per decision, with 5 % of decisions above the interval, so the first condition is not met, and no active run is made unless it is."

K2. Section 5.1, bench paragraph.
- Replace "Replaying 16 test-set episodes through the bridge in shadow and in active mode, 32 runs and 1,497 decisions, gives" with "Replaying 16 test-set episodes through the bridge in shadow and in active mode, 32 runs and 1,497 decisions, on a development computer and again on the shore laptop, gives".
- Replace "The 99th percentile of the command path is 0.04 s per decision on test-set streams and 0.09 s from the LiDAR frame to the sent command on the July logs, on a development computer [PENDING — the shore laptop's figures]." with "On the shore laptop, the 99th percentile of the command path is 0.03 s per decision on test-set streams and 0.09 s from the LiDAR frame to the sent command on the July logs replayed through the bridge's network interface; the link to the vessel is not included [PENDING — latency of the link to the vessel]."

K3. Section 5.2, second paragraph. Replace "The July 2026 logs remain the provenance of the model used in training." with "The field logs from which the training model was identified (Section 2.1.2), those of the July 2026 campaign, remain its provenance."

K4. Marker list at the end: replace the entry "[PENDING — the shore laptop's figures] (11 November 2026): Section 5.1." with "[PENDING — latency of the link to the vessel] (23 November 2026): Section 5.1."
```

### Text of block L (L1 and L2 sent 2026-12-08)

Requested 2026-12-08 after the author read `Paper3_Sections1-5_rev23Nov_tracked.docx`. Six points:
1. the draft is too long; cut it while keeping it credible and reproducible;
2. the algorithm boxes are too wordy; use conventional pseudo-code, as in Paper 2;
3. too many COLREGs rules are named; keep the main ones (narrow channel, head-on, crossing,
   give-way, overtaking), since the results show five encounter scenarios;
4. "one-hot" and "ego" are unfamiliar in this literature;
5. follow the two papers of Meyer et al. (references [35] and [36] of the draft) for overall
   writing and algorithm format;
6. the reward scale audit becomes figures in the reward design section, before the results.

Added 2026-12-09 (point 7, tone): keep the narrative tone close to Paper 2. Meyer et al. stay
the model for density, structure and algorithm format (point 5); Paper 2 is the model for tone
and narrative, as in the thesis `FORMAT_AND_STYLE.md` section 3:
- explanatory prose in full paragraphs, each moving from the setting to the problem to what was
  done;
- the physical reason stated plainly (slow yaw response, long stopping distance, rudder and
  thrust limits);
- cited studies described by what their authors did and showed;
- gaps and contributions stated directly ("Two gaps remain ...", "This work extends ...");
- measured claims, no promotional words.

Added the same day: the paper has no appendices and no supplementary material, and never refers
to either. Material that a reviewer may ask for goes to a separate file,
`Paper3_Additional_Material_rev08Dec.docx` (own numbering S1, S2, …; not cited by the paper);
what the paper cannot do without moves into the main text. Placement decided here: the reward
constants (Table A2) merge into Table 7 and the encounter thresholds (Table A3) into Table 3;
the safety layer's algorithm (A3) moves to 2.3.4 with a compact parameter table; the learner
settings (Table A1) become a compact table in 3.1; the set composition (Table A4) moves to 3.4;
the identified vessel parameters (Appendix A) become rows of Table 1. To the additional file:
Table 3a, the 2.2.4 width derivation, the episode generator, the pooling box, the comparator
algorithms A1–A2 with Table A5 and their parameter tables, the run histories and Figure A1,
Table 11 and Tables A6–A9; the paper keeps one sentence for each where a conclusion rests on it.

Point 6's figures were built on 2026-12-08 by `tools/paper_reward_figures_draft.py`: a reward
design figure from `src/reward/terms.py` at the deployed weights, and a reward check from
`results/baseline_v3/reward_scale_audit.csv` (run `sacs0_bl3_audit`; `MASTER_ARTIFACT_RESULTS.md`
section 17). Checked here against the CSV and `src/constants.py`: collision-episode per-step
values boundary 9.16, obstacle 3.32, domain 0.63 against goal-episode 2.70, 1.82, 0.20; COLREGs
integral in collision episodes −24.67; mean returns +26.16 (goal) and −361.11 (collision);
`R_COLLISION = -300`, `W_COL = 9.0` and `MAX_ENCOUNTER_STEPS = steps_for(10.0)` = 20, so
300 > 180; `D_SAFE = 0.35`. Item L2-R places them.

**Measured on 2026-12-08** (liaison count: body paragraphs only; tables, algorithm boxes and
display equations excluded):
- Main text, Sections 1–7: about 20,900 words of prose and 5,100 in tables and algorithm boxes.
  Appendices B–G: 9,061 words, 7,000 of them in tables and boxes. References: 78.
- Meyer et al., "Taming an autonomous surface vehicle…" (IEEE Access 2020): about 12,100 words
  with references, 3 algorithms, 2 tables, 12 figures. "COLREG-compliant collision avoidance…"
  (IEEE Access 2020): about 14,900 words with references, 2 algorithms, 5 tables, 23 figures.
  Neither uses appendices or subsections in the literature review.
- Algorithm boxes: seven (1–4 in Section 2; A1–A3 in Appendix F), 335–919 words each, with
  sentences inside the lines and parameter tables inside the boxes. Meyer et al. and Paper 2 use
  Require/Ensure lists of symbols, a named procedure, and one short statement per line with
  assignments by "←" and no prose; parameters stay outside the box.
- Rule numbers: 66 mentions of 19 different rules or paragraphs (Rule 8: 10; 9: 7; 9(a): 7;
  14: 5; 9(b), 8(e), 17(a)(i), 17(a)(ii), 17(b): 4 each; then 15, 18, 13, 9(e), 19, 2, 5, 7,
  13(d), 17), 13 of them in 2.2.1 with Table 2 and 13 in 2.2.4.
- Terms: "one-hot" 2 and "ego" 7 in the draft; neither appears in Meyer et al. (both papers),
  Paper 2, Woo and Kim (2020), Chun et al. (2021), or the two restricted-water PPO papers in
  `References/`. Meyer et al. build an "observation vector" from "navigation features" and
  "perception features". Other terms of the draft not used in those papers: "branch" (31),
  "latch(ed)" (28), "admissible/admissibility" (30), "carve-out" (5), "proximity gate" (4),
  "existence term" (2), "hinge" (2). "In extremis" (12), CRI (5) and "interquartile mean" (4)
  are standard in COLREGs and RL-evaluation writing and stay.

**Two parts, sent one after the other in the same chat**, each checked here before the next:
L1 rewrites Sections 1 and 2 (except the reward check) and every algorithm, and starts the
additional file; L2 rewrites Sections 3–7, adds the reward figures to Section 2.3, and dissolves
the appendices into the main text or the additional file. A cut this size is
unreadable as tracked changes, so each part saves a clean file and a revision log with a
paragraph-by-paragraph ledger (kept, condensed, moved to, cut) and the list of every number that
leaves the paper.

**Attachments**:
- L1: `Paper3_Sections1-5_rev23Nov_tracked.docx` (Revision folder; if the chat holds a newer
  draft, that one), Paper 2 (`PhD/Publications/Deep Reinforcement Learning Control for Path
  Following and Static Obstacle Avoidance for Autonomous Surface Vessels.pdf`), and the two Meyer
  et al. papers (`PhD/asv-path-replanning/References/Taming_an_Autonomous_Surface_Vehicle_for_Path_Following_and_Collision_Avoidance_Using_Deep_Reinforcement_Learning.pdf`,
  `…/References/COLREG-Compliant_Collision_Avoidance_for_Unmanned_Surface_Vehicle_Using_Deep_Reinforcement_Learning.pdf`).
- L2: `Paper3_condensed_L1_rev08Dec.docx` and `Paper3_Additional_Material_L1_rev08Dec.docx` (Revision folder) and the two reward figures, `static_dynamic_obstacles/results/paper_figures_draft/fig_r1_reward_design.png`
  and `fig_r2_reward_check.png` (built by `tools/paper_reward_figures_draft.py`; PDFs beside them).

Outputs: L1 `Paper3_condensed_L1_rev08Dec.docx` and `Paper3_Additional_Material_L1_rev08Dec.docx`;
L2 `Paper3_condensed_rev08Dec.docx` and `Paper3_Additional_Material_rev08Dec.docx`.

```
BLOCK L1 — condensing Sections 1 and 2 and every algorithm

Accept every tracked change in the attached Paper3_Sections1-5_rev23Nov_tracked.docx, then condense it as below and save a clean file (no tracked changes) as Paper3_condensed_L1_rev08Dec.docx, keeping comments 0, 1 and 4–7 where their text survives. The paper will have no appendices and no supplementary material, and it never refers to either. Material that a reviewer may ask for, but that the paper does not need, goes to a separate file, saved as Paper3_Additional_Material_L1_rev08Dec.docx: a first line stating that it accompanies the paper for review, then its items in the order of the paper, numbered S1, S2, … (tables, figures and algorithms), each with the paper section it supports. Material that the paper cannot do without stays in or moves into the main text. In this part, Sections 3–7 and the appendices are not touched, except for the appendix tables that L1-E moves into Section 2, the safety-layer algorithm that L1-A moves into 2.3.4, and the cross-references that these changes require; part L2 dissolves the remaining appendices. The attached papers of Meyer et al. are the model for density and structure, and they with Paper 2 are the model for algorithm format.

Aim: a paper that is concise, credible and reproducible. Cut repetition, rationale stated twice, restatements of tables in prose, design history (what the previous study did differently, unless it changes how a result is read), and forward and backward references that do not help the reader. Keep in the main text every parameter value needed to reproduce the formulation and the deployed policy (in the text or a table); every claim's limiting condition; the [PENDING], [CHECK], [VERIFY], [CITE] and [TBC] markers; and the house terms (COLREGs-aware, never compliant; rule-consistent; required turn sense; coupled and decoupled; validation set). Change no number. Every number that leaves the paper is listed in the log, marked as moved to the additional file or cut.

Length targets (body prose, excluding tables, algorithm boxes, display equations and captions; now → target):
- 1.1 Problem statement: 550 → 350.
- 1.2 Literature review: 2,370 → 1,100, as three paragraphs or three short subsections: classical and constrained collision avoidance; deep reinforcement learning for path following and COLREGs-aware navigation, with restricted waters; onboard sensing and physical validation, ending in the gap. Keep every reference cited at least once where it still supports a sentence; if a reference is dropped, renumber and list it in the log.
- 1.3 Scope, objective and contributions: 1,170 → 500. State the objective, the three central questions, the scope in three or four sentences (one vessel, one target, up to three panels, basin and channels, 2 Hz; perception-only target information; the COLREGs subset as in L1-C), and the five contributions at one or two sentences each. The test-set composition, the training-target behavior and the safety-layer separation are stated where they belong (Sections 2.1.4, 2.3.4 and 3.4) and not here. Drop the roadmap paragraph or cut it to one sentence.
- Section 2 opening and 2.1: 2,740 → 1,300. Move Table 3a to the additional file and keep the speed bands as one sentence.
- 2.2: 2,840 → 1,100 (see L1-C).
- 2.3.1 Perception: 840 → 450. 2.3.2 Observation: 730 → 400. 2.3.4 Runtime safety layer: 630 → 300. 2.3.5 Curriculum: 330 → 150, with Table 8 kept and no prose that repeats it.
- 2.3.3 Reward: condense the term definitions only (1,090 → 600); the reward check of point L2-R is added in part L2.

L1-A. Algorithms. Rewrite every algorithm box in the conventional format of the attached Paper 2 (Algorithm 1) and Meyer et al. (Algorithms 2 and 3): a title line "Algorithm n: Name"; "Require:" and "Ensure:" listing symbols with a few words each; a named procedure or function; numbered lines, one short statement each, with assignments by ← and the notation of the equations; if/for/while/return; a "▷" comment only to cite an equation or table. No full sentences inside the box, no parameter tables inside the box, and at most about 20 lines per algorithm. Parameter values go to a table beside the box and the box names the symbols only. The paper keeps three algorithms:
 - Section 2.2: Algorithm 1, encounter assessment (classification, engagement and holding of the class, room and stopping tests), with the merged encounter table of L1-E beside it.
 - Section 2.3.1: Algorithm 2, detection and tracking, with a perception parameter table beside it.
 - Section 2.3.4: Algorithm 3, the runtime safety layer (now Algorithm A3 in Appendix F), with a compact parameter table beside it (hazard in reach, filter rollout, first commands and recoveries, hard gaps, terminal run-out, policy kept, selection, search, and the stop's window, continuations, reverse thrust, contact and action). Delete Algorithm A3 from Appendix F.
 Moved out of the paper:
 - Feasibility pooling (now Algorithm 2): delete the box from the paper; cite the previous study's algorithm [13] and Meyer et al. [35], and keep in one or two sentences the three changes (map-gated input with every gated return, target hull included; 27 non-uniform sectors assigned by bearing; the true beam spacing of 0.5°). Its parameters (swath and sector layout, safe width, beam spacing, maximum range) go to the perception parameter table; the box goes to the additional file in the new format.
 - Episode generation (now Algorithm 4): to the additional file, in the same format, with its class table. Section 2.1.4 keeps in two sentences what the generator draws (encounter classes, speed bands, panel layouts and motifs).
 - Algorithms A1 and A2 (the comparators, Appendix F) are left for part L2.
 Renumber algorithms and tables, and update every cross-reference.

L1-B. Terms. Replace across the whole paper (also in tables, captions and figure placeholders):
 - "one-hot" → "the encounter class as five binary indicators" (or "a binary indicator per class").
 - "ego" and "ego branch" → "own-ship motion" and "own-ship motion features".
 - "branch" (the six parts of the observation) → "features", following Meyer et al.: the observation vector is the concatenation of range-sensor features (the 27 pooled sectors), boundary features (seven rays), own-ship motion features, path features, target features and encounter features (the present "context branch"). Rename Table 6's rows to match.
 - "latch", "latched" → "hold", "held" (the class, crossing side and required turn sense are fixed at engagement and held until the encounter clears); define once.
 - "carve-out" → "exception"; "existence term" → "time penalty"; "hinge" → "penalty"; "proximity gate" → "proximity weight"; "lateral deficit" → "required lateral offset".
 - "admissible", "admissibility test" → "feasible", "room test", and "turn admissible" → "turn feasible", unless the sentence defines the test.
 Keep "in extremis", CRI, "interquartile mean", "decision step", COLREGs-aware, and the names of the methods and learners. List every replacement in the log with its count.

L1-C. COLREGs rules. The paper names only the rules that the formulation implements and the results show:
 - Rule 9 (narrow channels): keeping to the starboard side and not impeding, in words, without paragraph letters;
 - Rule 13 (overtaking), Rule 14 (head-on), Rule 15 (crossing), Rule 16 (give-way action), Rule 17 (stand-on, for the vessel being overtaken);
 - Rule 8 only as "give-way action under Rules 8 and 16", where the reward charges late or insufficient action, and for slowing down; no paragraph letters.
 In 2.2.1, replace Table 2 and its paragraphs by three sentences: the rules implemented (the list above); that each is implemented as the reward and the encounter classification encode it, not as a claim of compliance [8]; and the exclusions in one sentence (restricted visibility, lights and sound signals, multi-vessel encounters, and independent action by a stand-on vessel). Elsewhere, drop the mentions of Rules 2, 5, 6, 7, 18 and 19, of 13(d), 17(a)(ii), 17(b) and of the sound signals of 9(e); where a sentence needs the content, say it in words. Keep the narrow-channel crossing convention (the own ship gives way to a crossing target from either side) with its motivation in one sentence. Table 5 keeps its four encounter rows with the rule column reduced to rule numbers without paragraph letters. In 2.2.4, keep the room test, the stopping test and the three reference widths in one sentence each; move the width derivation (head-on 3.80 and 6.30 m, crossing 7.60 m, overtaking 4.26 m, and the test-set widths against them) to the additional file, and keep the [CHECK — wall-margin convention] marker beside the room test's wall clearance in the main text. Target: no more than about 15 rule-number mentions in the whole paper.

L1-D. Figure placeholders 1–3 follow the new terms (Figure 3's labels: range-sensor, boundary, own-ship motion, path, target and encounter features).

L1-E. Appendix tables into Section 2. (a) Merge Table A2 (Appendix C) into Table 7: one reward table with the term, its equation, weight, range, when it is active, and its constants; delete Table A2 and Appendix C's prose, keeping any sentence the paper needs in 2.3.3. (b) Merge Table A3 (Appendix D) into Table 3: one table of encounter parameters (classification bands and test order, bearing hysteresis and class persistence, engagement, held quantities, clearing and release, required passing distance and domain, in extremis, room and stopping tests); delete Table A3 and Appendix D's prose.

Report in a revision log: the word count per section before and after, the ledger of paragraphs (kept, condensed, moved into the main text, moved to the additional file, cut), the list of numbers that left the paper, the term replacements with counts, the rule mentions before and after, and the new numbering of algorithms, tables and figures.
```

```
BLOCK L2 — condensing Sections 3–7, the reward figures in Section 2.3, and the appendices dissolved

Condense the attached Paper3_condensed_L1_rev08Dec.docx as below and save a clean file as Paper3_condensed_rev08Dec.docx. Add what this part moves out of the paper to the attached Paper3_Additional_Material_L1_rev08Dec.docx, in the same form, and save it as Paper3_Additional_Material_rev08Dec.docx. When this part is done, the paper has no appendices and no reference to an appendix, to supplementary material or to the additional file. Same rules as block L1 (concise, credible, reproducible; no number changed; every number that leaves the paper listed; markers and house terms kept; the term replacements of L1-B and the rule list of L1-C apply to these sections too). Keep the three statements of the 23 November reframing: the choice between SAC and TQC used the test set and the field trials are the independent evaluation; the SAC three-seed mean and range stand beside the deployed seed; the formulation was developed with PPO.

Length targets (body prose; now → target):
- Section 3: 1,890 → 1,000, not counting the tables that L2-S moves in. 3.1 keeps the Papers 1 and 2 evidence for SAC in two sentences; 3.4 keeps the test-set composition and the feasibility check.
- Section 4 without 4.4: 2,520 → 1,700. Keep Table 9 as the single comparison table and Table 10 by target behavior; the prose interprets and does not restate table rows; keep the McNemar tests and the numbers that no table shows.
- 5.1 and 5.2: 1,470 → 800, keeping every [PENDING] marker, the shadow-mode description, the bench checks as bench results, and the three comparison levels.
- 6.2 and 6.3: 910 → 550.

L2-R. Reward design and reward check in Section 2.3 (point 6), with the two attached figures fig_r1_reward_design.png and fig_r2_reward_check.png. Insert them as figures; if images cannot be inserted, write placeholders with the captions below. Delete Section 4.4 and Table 11 (the reward scale audit), and renumber Section 4, the safety-layer table and the figures (the two new figures follow Figure 3; the results figures follow them).
 (a) Reward design figure, in 2.3.3 after the reward equations. It is drawn from the reward code at the deployed weights; no policy is run. Panel (a): the weighted safety terms against distance. At contact, the boundary term reaches −15, the ship-domain term −12.5 and the static-obstacle term −11, all below the COLREGs-group bound of −9 and the path-following bound of −3, so the order of the weights is visible. Each term is exactly zero beyond its range: the boundary term beyond 0.35 m from the hull to the boundary; the obstacle term beyond 2.0 m of hull clearance (decay scale 0.6 m); the domain term beyond 1.25 m with the target abeam and 3.14 m with it ahead (center to center). Panel (b): the sum of path following, progress and the time penalty at cruise speed, against the cross-track error divided by half the local width, for course errors of 0°, 45° and 90°: +1.25 per step on the path and heading along it; negative beyond 0.48 of the half-width at 0° and beyond 0.31 at 45°; negative everywhere at 90° (−0.70 on the path). The text states the design guarantee that a collision always costs more than the largest COLREGs penalty over an encounter: |r_collision| = 300 > 9 × 20 = 180, the COLREGs-group bound over 20 decision steps (10 s). The scripted-turn check (a 30° turn in the required direction earns a discounted return 61 higher than the same turn made the wrong way) stays beside this figure.
 (b) Reward check figure, as the last subsection of Section 2.3 ("Reward check"), evaluated with the deployed policy of Section 4 on the test set (1,000 episodes; 865 goal and 135 collision episodes). Panel (a): each term's weight, its largest per-step value, against its mean magnitude per step when active, for goal and collision episodes: no term exceeds its weight, and the safety terms are larger in collision episodes (boundary 9.16 against 2.70, static obstacle 3.32 against 1.82, ship domain 0.63 against 0.20). Panel (b): the mean episode integral of each term and of the terminal reward, by outcome: the −300 collision reward is about 12 times the COLREGs group's integral in collision episodes (−24.7). Mean return: +26.2 in goal episodes and −361.1 in collision episodes (caption or text; not drawn). Keep from the present 4.4, in two or three sentences: the realized order over all episodes and its three departures from the order of the weights (the domain term realizes 0.47 of its 12.5 and is nonzero in 8.4 % of the episodes; the COLREGs group, 2.34 of 9.0, lies above the obstacle term, 2.06 of 11.0; progress, 1.45, lies above path following, 1.37), and the dependence on the scenario (in the coupled episodes the obstacle term is nonzero in 97.3 % of the episodes and its per-step value, 2.44, exceeds the COLREGs group's 2.35; in the decoupled episodes it is nonzero in 43.5 %). Table 11 goes to the additional file; the numbers above stay in the text or the captions.

L2-S. Appendices dissolved. Remove every appendix and every reference to one:
 - Appendix A (vessel model, placeholder): a placeholder sentence in Section 2.1 and placeholder rows in Table 1 for the identified parameters with their bootstrap spread; the identification procedure and fit statistics go to the additional file as a placeholder.
 - Appendix B: Table A1 becomes a compact table in Section 3.1, with the settings common to all four learners and, per learner, only its own settings. The run histories, the retraining rule and Figure A1 go to the additional file; Section 3.1 keeps one sentence on the runs (three seeds per learner, all to 3.0 × 10⁶ steps) and one on the learning curves (every SAC and TQC run reaches its best validation score at 2.8 × 10⁶ steps or later).
 - Appendix C (evaluation sets): Table A2 becomes Section 3.4's table of the validation and test sets, replacing prose that repeats it; Section 3.4 keeps one sentence stating that training, validation and test episodes are drawn from disjoint seed ranges, and the seed ranges themselves go to the additional file.
 - Appendix D (classical comparators): Section 3.3 describes each comparator in one paragraph, with its citations, candidate set, horizon, cost or objective terms and tuning (coordinate descent on the decoupled validation episodes for the VO comparator; defaults kept for LOS-DWA, with the reason in one sentence), and states that both act on onboard quantities only. Algorithms A1 and A2 in the format of L1-A, their parameter tables, Table A3 and the mechanics paragraph go to the additional file.
 - Appendix E (full results): Tables A4–A7 go to the additional file. Sentences that point to them keep their conclusion without the pointer (the final models change no conclusion and would also select SAC); the VO per-type figures and its weakest case go with the tables.
 Number the moved items S8 onward, after the S1–S7 of part L1.

L2-T. Two small fixes. (a) Section 3.1: replace "12 of the 14 encounter features, all but the previous action,, 28 inputs" with "12 of the 14 encounter features (all but the previous action), 28 inputs". (b) Update the header's status line for the condensed paper, with no mention of appendices or of the additional file.

Report in a revision log as for L1, plus the final page count, the main-text word count (Sections 1–7) and the additional file's word count.
```

Checks to run on return (liaison): numbers before and after (set difference, with the log's list of
removed numbers, each marked moved or cut, and the additional file searched for the moved ones);
the three reframing statements; in the main text, every parameter of Tables 1, 2, 4, 5, 6, 7 and
8 (L1 numbering), the set composition of Table A2, and the common and per-learner settings of
Table A1; in the additional file, S1–S7, Tables A3–A7 and 11, the comparator algorithms and
their parameters;
no "Appendix", "supplementary" or "additional file" left in the paper; the figure numbers of L2-R; after L2,
claim C-14 and table R7 of `PAPER3_CLAIMS_AND_TABLES.md` point to the reward check figure; reference order and citations; rule mentions and the term list; algorithm format
and length; comment anchors.

### Text of block N (sent 2026-12-09)

Decision of the author, 2026-12-09: the paper presents the complete vessel model (and, if the
model is refitted after the calibration sessions, the refitted one) and cites Paper 2 only. It
gives no history of the identification or the calibration and names no session and no field logs
by date (February, July or November). Block M (a July 2026 wording) is superseded and was not sent.

Found in the check of block L: 2.1.2 says the model was "identified in that study [13]", and
Table 1 gives the actuator dynamics "as in Tran et al. [13]". Paper 2's model (its Appendix A:
mass, added masses, yaw inertia 10.45 kg m², linear damping, rudder arm 1.05 m, 20°/s rate limit)
lists actuator delay among the unmodeled effects; the training model is a different one. Block N
presents that model without saying when or from which logs it was identified, and keeps [13] for
the vessel, its mass and its added masses, which the two models share (64.55, 3.66, 62.74 kg;
added yaw inertia 0.63 kg m²).

Model facts (checked 2026-12-09 against `bluefin/dynamics.py`, `bluefin/ship_model_v3.py` and
`bluefin/MODEL_EXPLAINED.md` sections 3, 5, 6, 7 and 9): equations and constants as in N1; the 15
identified parameters with their 5–95 % run-level bootstrap intervals (28 resamples); sustained
turns, the square thrust law away from 12 RPM and reverse thrust (efficiency 0.5) are priors, not
measurements; the yaw inertia m33 = 10.2347 kg m² differs from Paper 2's.

Section 5.2's comparison keeps a model refitted to field data beside the training model (the
"calibrated twin" of claim C-18) without the session narrative; if the author also drops the
refitted model, C-18 changes and 5.2 shrinks to the training model only.

Figure files (for the figure build, not this block): the PNGs of Figures 4 and 5 still label the
time penalty "existence" (4b axis; 5a and 5b rows) and 5a's title spells "realised". Once
`tools/paper_reward_figures_draft.py` is rerun with "time penalty" and "realized", item N6 swaps
the images; without new images, N6 is left out.

**Attachments:** `Paper3_condensed_rev08Dec.docx` and `Paper3_Additional_Material_rev08Dec.docx`
(Revision folder); for N6, the regenerated `fig_r1_reward_design.png` and `fig_r2_reward_check.png`.

```
BLOCK N — the vessel model in full; no identification or calibration history

Edit the attached Paper3_condensed_rev08Dec.docx as tracked changes dated 9 December 2026 and save it as Paper3_condensed_rev09Dec_tracked.docx; edit the attached Paper3_Additional_Material_rev08Dec.docx as N5 says and save it as Paper3_Additional_Material_rev09Dec.docx. Report the changes in a short addendum to PAPER3_REVISION_LOG_2026-12-08_L2.md.

Rule for this block and from now on: the paper presents the complete vessel model and cites the previous study [13] for the vessel only. It gives no account of when, from which field logs, or in which sessions the model was identified or calibrated, and names no field logs by date. The model was not identified in [13]; do not write that it was.

N1. Section 2.1.2, first paragraph and the placeholder sentence after the second paragraph. Present the model as follows, in the style of the other equations (display equations numbered in sequence; renumber every later equation and every cross-reference to an equation, and give the old-to-new mapping in the addendum):
 - Opening: the own ship is the model-scale Bluefin ASV of the previous study [13]; it is simulated with a three-degree-of-freedom (surge, sway, yaw) maneuvering model in matrix form with explicit actuator dynamics, with the parameters of Table 1. Its mass and added masses are those of [13].
 - Kinematics, with the heading ψ measured from the y axis toward the x axis and the sway v positive to starboard: ẋ = u sin ψ + v cos ψ, ẏ = u cos ψ − v sin ψ, ψ̇ = r.
 - Dynamics: M ν̇ + C(ν)ν + D(ν)ν = τR + τP, with ν = [u, v, r], M = diag(m11, m22, m33), and, written out, with u replaced by max(u, 0) in every speed-scaled term:
   m11 u̇ = T(n) − Xuu u|u| − Xvv v² − Xrr (L r)² − Xδ |FN| |sin δ| + m22 v r
   m22 v̇ = −Yv u v − Yvv v|v| − (1 + aH) kR FN cos δ − m11 u r
   m33 ṙ = −Nr u r − Nrr r|r| − Nuv u v + (m11 − m22) u v − |xR + aH xH| kR FN cos δ
 - Rudder normal force: FN = ½ ρ AR fα uR² sin αR, with uR = max(0.05 m/s, (1 − wR) max(u, 0) + krace √(n/12)) and αR = δ − atan2(v + lR r, uR).
 - Thrust: T(n) = T12 (n/12)², with n the propulsion command of Eq. (2).
 - Actuator, in one sentence: the commanded rudder angle of Eq. (2) passes through a transport delay τd, a rate limit and a first-order servo lag τδ to give δ; thrust follows the command without lag.
 - One sentence: several hull parameters are weakly identified and correlated (wide intervals in Table 1), which is why the randomization below blends whole bootstrap vectors rather than drawing parameters independently.
 - Keep the randomization sentence and the second paragraph (the identification data center on about 1.14 m/s at 12 RPM; extrapolation at the operating speed), and add to it, in one sentence: sustained turns, the square thrust law at settings other than 12 RPM, and reverse thrust (efficiency 0.5, used only by the runtime safety layer) are assumed rather than identified.
 - Delete "[Placeholder] The identified parameters of the vessel model, with their bootstrap spread, are listed in Table 1." Add after the paragraph the marker [PENDING — Table 1 updated if the model is refitted before submission].

N2. Table 1. Row "Dynamics": replace "with actuator dynamics (servo rate limit, first-order lag, transport delay, thrust map), as in Tran et al. [13]; identified from field logs;" with "with actuator dynamics (transport delay, servo rate limit, first-order lag) and a quadratic thrust law (Section 2.1.2);". Replace the two placeholder rows "Identified hydrodynamic parameters" and "Identified actuator parameters" with three rows:
 - "Inertia": m = 64.55 kg [13]; m11 = 68.21 kg, m22 = 127.29 kg, m33 = 10.23 kg m².
 - "Fixed rudder and hull constants": ρ = 1000 kg/m³; AR = 0.0091 m²; fα = 2.693; wR = 0.22; lR = −0.777 m; aH = 0.444; xH = −0.776 m; xR = −0.8625 m; L = LOA; rudder angle limit 40°.
 - "Identified parameters, fit [5 %, 95 % bootstrap interval]": T12 = 16.06 [14.74, 18.61] N; Xuu = 12.89 [11.31, 15.11], Xvv = 50.64 [47.67, 54.78], Xrr = 0.058 [0, 13.38], Yv = 0.924 [0, 5.96] and Yvv = 220.98 [205.67, 236.02] kg/m; Xδ = 0.116 [0, 0.555] and kR = 2.18 [1.14, 2.55] (dimensionless); krace = 0.0135 [0, 0.211] m/s; Nuv = −83.97 [−86.80, −55.34] kg; Nr = 1.04 [0.014, 8.69] kg m; Nrr = 0.017 [0, 5.85] kg m²; τd = 0.730 [0.670, 0.780] s; τδ = 0.895 [0.872, 0.982] s; rate limit 2,985 [2,676, 2,998] °/s (effectively non-binding).
 Keep the rows "Thrust map" and "Servo rate limit" only where they add something the new rows do not state (the 20°/s command limiter of the vessel's bridge not applied in simulation); otherwise merge them into the new rows.

N3. Section 5.1. Replace "all 19 logs of the July 2026 campaign replay in shadow mode" with "all 19 field logs recorded with the previous study's policy [13] replay in shadow mode", and "on the July logs" with "on those logs".

N4. Section 5.2. Retitle it "Sim-to-field comparison". Delete the paragraph on the two calibration sessions, moving its marker [PENDING — IMU on the vessel and its clock] to the platform description of 5.1. Replace the paragraph "The calibration serves four uses: …" with one sentence: field responses are compared with the plant randomization of Section 2.1.2, so that results outside it are read as out-of-distribution transfer, and the measured reverse response is compared with the weak and strong reverse models of the runtime safety layer (Table 7). In the three-levels paragraph, replace "the training and calibrated models" with "the model of Section 2.1.2 and a model refitted to field data of the platform", and "the calibrated twin" with "the refitted twin"; keep the paragraph otherwise, with its marker.

N5. Additional file: delete Table S21 (calibration sessions) and every mention of it, including in the first line ("S1–S20"). Table S8 stays as a placeholder for the fit statistics only.

N6. Only if the two figure files are attached: replace the images of Figures 4 and 5 with the attached fig_r1_reward_design.png and fig_r2_reward_check.png, keeping the captions.

Change nothing else.
```

Checks on return: rejecting the 9 December changes gives back `Paper3_condensed_rev08Dec.docx`;
equations and Table 1 values against `bluefin/dynamics.py` and `ship_model_v3.py`; the equation
renumbering against every "Eq." in text, tables and algorithms; no "July", "February", "November"
(as a log date), "calibration session" or "identified in" [13] left; [13] still first cited where
it was; S21 gone from the additional file.

### Text of block O (sent 2026-12-09)

Found in the check of block N (log, entry 12):
- Table 1 keeps the row "Mass / yaw moment of inertia: 64.55 kg / 10.45 kg·m²". 10.45 kg m² is
  Paper 2's yaw inertia; the training model uses Iz = 9.6038 kg m² plus the added yaw inertia
  0.6309 kg m² (`bluefin/dynamics.py`, `IZ_JZ = 10.2347`; `MODEL_EXPLAINED.md` section 3), hence
  m33 = 10.23 kg m². The chat flagged the clash. The row merges into "Inertia", and the unit
  becomes "kg m²" throughout (the paper had one "kg·m²").
- 2.1.2 calls lR "the flow-straightening length"; the model has no flow-straightening factor
  (`MODEL_EXPLAINED.md`, table of departures from MMG: lR is the inflow lever in αR).
- 5.1 still points to "the dress rehearsal (Section 5.2)", which block N removed, says the bench
  checks "precede the sessions", and keeps two markers that name calibration sessions.
- Decided by the author, 2026-12-09: after the calibration the vessel model is refitted and the
  policies may be retrained on it; the paper mentions neither the refit nor a retraining. 5.2
  compares field and simulation as Paper 2 does (its Section 3.4.2: overlaid trajectories and a
  table of trajectory metrics, simulation against field, per scenario). The refitted model enters
  5.2 only if the field results need it to attribute the gap to dynamics or to perception,
  localization and disturbance; until the calibration and trial results exist it is a [PENDING]
  marker. Claims C-18 and C-19 are conditional on that (`PAPER3_CLAIMS_AND_TABLES.md`).
- Consequence for 2.1.2: Table 1 always shows the model the reported policies were trained on.
  If the policies are retrained on the refitted model, Table 1 takes the refitted values and every
  Section 4 result, figure and the deployed-policy rule come from the retrained runs; if not,
  Table 1 keeps the present values. Block N's marker is reworded to say so (O5).

**Attachments:** `Paper3_condensed_rev09Dec_tracked.docx` (Revision folder). The chat needs
Filesystem access to the Revision folder for the log (access prompt of 2026-12-09).

```
BLOCK O — follow-ups to block N

First: call list_allowed_directories; if C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\3 Second Journal Paper - Dynamic Obstacle\Revision is not covered, request it (device_request_folder_access) and wait for approval. In that folder write only Markdown revision logs, with the Filesystem tool; never overwrite or delete another file there.

Edit the attached Paper3_condensed_rev09Dec_tracked.docx. Accept all tracked changes of 9 December 2026 first, then make the changes below as new tracked changes dated 9 December 2026, and save the result as Paper3_condensed_rev09Dec_O_tracked.docx (offer it as a download). Write the report as a new file PAPER3_REVISION_LOG_2026-12-09_O.md in the Revision folder with the Filesystem tool.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

O1. Table 1. Delete the row "Mass / yaw moment of inertia" (64.55 kg / 10.45 kg·m²); 10.45 kg m² is not the yaw inertia of this model. Make the "Inertia" row read: "m = 64.55 kg [13]; yaw moment of inertia Iz = 9.60 kg m²; m11 = 68.21 kg, m22 = 127.29 kg, m33 = 10.23 kg m², with the added masses of [13]". Write the unit "kg m²" everywhere in the paper.

O2. Section 2.1.2, the sentence after Eq. (7). Replace "lR the flow-straightening length" with "lR the effective longitudinal position of the rudder in the inflow angle".

O3. Section 5.1, bench paragraph. Replace "precede the sessions" with "precede the trials", and "so the trials start only once the dress rehearsal (Section 5.2) shows that the registered map frame removes these tracks" with "so the trials start only once a closed-loop rehearsal of the deployed policy through the bridge shows that the registered map frame removes these tracks".

O4. Section 5.1, markers. "[PENDING — pose reference point, hull or LiDAR, settled in the first calibration session]" becomes "[PENDING — pose reference point, hull or LiDAR]"; "[PENDING — target ground-truth method, fixed after the calibration sessions]" becomes "[PENDING — target ground-truth method]"; "before the first session" becomes "before the first trial".

O5. Section 2.1.2, the marker after the second paragraph. "[PENDING — Table 1 updated if the model is refitted before submission]" becomes "[PENDING — Table 1 updated only if the policies are retrained on a refitted model]".

O6. Section 5.2 (title kept). Replace its two paragraphs with one paragraph that compares simulation and field in the manner of the previous study [13]: each field run is set beside its simulated twin in the model of Section 2.1.2, re-simulated from the logged start with the target scripted along its measured track and the same frozen policy; the two are shown as overlaid trajectories and compared in a table of the trajectory metrics of Section 3.4 (simulation and field, per scenario); at the population level, field successes per scenario family and cell are set against the same test-set cells, as counts with the caveat of small samples. Keep the marker [PENDING — analysis definitions, confirmed at pre-registration]. Add at the end: [PENDING — a model refitted to field data, to attribute the gap to dynamics or to perception, localization and disturbance, and the measured responses against the plant randomization and the safety layer's reverse models (Table 7); included only if the field results need it]. Do not describe how a refitted model is obtained.

Change nothing else. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_rev09Dec_tracked.docx`; O1–O4 exactly; no "10.45", "kg·m²", "calibration
session", "dress rehearsal" or "flow-straightening" left; the log file written in Revision; 5.2 names no refitted, calibrated or twin model outside the
O6 marker.

### Text of block P (sent 2026-12-09)

Section 6.1 answers the three central questions of Section 1.3. The first two rest on Section 4
and can be written now; the third waits for the field results and stays a marker. Every number in
the block is quoted from `Paper3_condensed_rev09Dec_O_tracked.docx` as printed (Sections 4.1–4.4,
Tables 11–13, Figure 6 text); 6.1 adds no number that Section 4 does not give. The 6.2 sentence on
the water runs follows `FIELD_TRIALS_PLAN.md` section 4 (constant-velocity targets only;
families A–C use layouts L1–L3 and open basin legs, no channel). The block also carries the two
carry-overs found in the check of block O.

Decisions of 2026-12-09 that later blocks keep: Section 5.2 compares field and simulation as
Paper 2 does; the refitted model enters only if the field results need it (claims C-18, C-19
conditional); Table 1 always shows the model the reported policies were trained on; neither the
refit nor a retraining is mentioned in the paper.

**Attachments:** `Paper3_condensed_rev09Dec_O_tracked.docx` (Revision folder).

```
BLOCK P — Section 6.1, the answers to the central questions

First: call list_allowed_directories; if C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\3 Second Journal Paper - Dynamic Obstacle\Revision is not covered, request it (device_request_folder_access) and wait for approval. In that folder write only Markdown revision logs, with the Filesystem tool; never overwrite or delete another file there.

Edit the attached Paper3_condensed_rev09Dec_O_tracked.docx. Accept all its tracked changes first, then make the changes below as new tracked changes dated the day of the edit, and save the result as Paper3_condensed_P_tracked.docx (offer it as a download). Write the report as a new file PAPER3_REVISION_LOG_P.md in the Revision folder with the Filesystem tool, including a ledger of every number added to the paper with the table, figure or section it comes from.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

P1. Section 6.1. Replace the placeholder paragraph with three paragraphs, one per central question of Section 1.3, about 400 words in all. Each answer states the answer first, then the evidence, citing the table or figure it rests on; use only numbers that Section 4 prints, as printed, and restate few of them (the reader has Table 11). Do not repeat the limitations of Section 6.2; refer to it where an answer depends on one.
 (a) Navigation task with encounter-consistent behavior, including where the room is limited. The deployed policy completes 0.865 of the test episodes (Table 11): 0.931 of the decoupled and 0.735 of the coupled ones. In the decoupled episodes, basin and channel encounters differ in success by at most 0.03 for the learned policies (Section 4.1), so the channel itself is not the difficulty. By encounter type (Figure 6), success ranges from 0.735 for crossings from port to 0.943 for being overtaken, and the six episodes of Figure 7 meet the track-based rule conditions of Section 3.4.3 (a selection, not a sample). The limit is where the encounter and the obstacles meet: in the coupled episodes obstacle collisions become the main failure (0.167 of the 336, against 0.077 target collisions), the coupled crossing from port is the weakest case (19 of 51), and a target that changes speed once lowers coupled success to 0.620 (Table 12). State the physical reason in one sentence: when the panels take the room an avoiding turn needs, the vessel's slow yaw response and long stopping distance leave few feasible maneuvers. Close with the runtime safety layer: own-vessel collisions fall from 135 to 70 while goals stay at 865–868 (Table 13), so the layer removes about half of the collisions without the policy's success depending on it.
 (b) Comparison with the learned and classical baselines on the same episodes. The deployed policy succeeds more often than LOS-DWA (0.770) and the encounter-specific VO (0.675) on the same 1,000 episodes, paired by episode: 176 against 81 episodes completed by only one of the deployed policy and LOS-DWA (p = 3.0 × 10⁻⁹), and 249 against 59 for the encounter-specific VO (Section 4.1); it also collides with the target less often (0.053 against 0.080 and 0.116) and keeps a larger clearance to it (1.69 m against 1.33 m and 0.96 m). LOS-DWA follows the path more closely (RMS cross-track error 0.51 m against 1.42 m) and more slowly, and both classical comparators gain against reactive targets, which also avoid the own ship (Table 12). Among the learners, every off-policy seed succeeds more often than every on-policy seed, the gap lying in target collisions and ship-domain intrusions; SAC and TQC are not ranked, because their seed ranges overlap. The deployed learner was chosen on the test set (Section 6.2), which is why the field trials are its independent evaluation.
 (c) Physical basin trials: one short paragraph that states what the answer will report and keeps a marker: the field runs per scenario as counts n/N, set beside their simulated twins (Section 5.2), under the conditions of the trials (one basin, calm water, constant-velocity targets). End it with [PENDING — field results, Section 5.4].

P2. Section 6.2, second paragraph. After "the field trials are the independent evaluation of the deployed policy." insert: "The trials use constant-velocity targets only, because reactive, noncompliant, and speed-changing targets cannot be reproduced with the control available on the water, and they use the basin layouts and open legs but no channel; behavior against such targets and in channels therefore rests on simulation alone."

P3. The "Markers remaining in Sections 1–2" list at the end of the paper: add "[PENDING — Table 1 updated only if the policies are retrained on a refitted model] (9 December 2026): Section 2.1.2." The "Open items in Sections 3–7" list: add the new 6.1 marker [PENDING — field results, Section 5.4] with the date of the edit.

P4. Section 5.2: replace "the trajectory metrics of Section 3.4" with "the trajectory metrics of Section 3.4.3".

Change nothing else. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_rev09Dec_O_tracked.docx`; every number in 6.1 found in Sections 4.1–4.4 as
printed (number set-difference against Section 4); no "compliant" or "compliance"; P2–P4 exactly;
the log written in Revision with its number ledger.

### Text of block Q (sent 2026-12-09)

Section 5.3 states the trial design, which is fixed: `FIELD_TRIALS_PLAN.md` sections 4, 8, 9 and
10 (D-1, D-3, D-5) and `FIELD_SESSIONS_PLAN.md` sections 7–10. Facts used:
- one target at constant velocity (D-3); five encounter types (head-on, crossing from starboard,
  crossing from port, overtaking, being overtaken) in three settings: the open basin with no panel
  near the encounter, reference layout L1, and reference layouts L2 or L3; 15 scenarios
  (`easy_1`–`easy_5`, `medium_1`–`medium_5`, `hard_1`–`hard_5`; the names stay out of the paper);
- staged: target alone in the open basin first, then panels on L1, then L2 and L3 (D-5);
  no-target runs on the open leg and on each layout as a same-day baseline;
- overtaking needs a target slower than the own ship's 0.56 m/s cruise, being overtaken a faster
  one (D-1); both ships start from rest at their marks, and the target is released at a set offset
  from the own ship, chosen by geometry so that the closest approach matches the designed
  encounter (sessions plan 7.1);
- 3 runs per scenario, in rounds with the order changed each round; run validity: own start
  within 0.2 m and 5° of its mark, target released within 1 s of its time, target speed within
  0.05 m/s and on its line within 0.5 m until the closest approach (the last two proposed, to be
  confirmed: marker);
- target platform (D-1): a low twin-hull catamaran whose hulls sit below the LiDAR's scan plane,
  with a vertical pipe the LiDAR sees; the bridge draws the target's measured outline at the
  tracked pipe before perception, so the scan the policy receives holds a hull as in simulation;
  dimensions pending (marker).
Not in the paper (rule of 2026-11-20): how the 15 scenarios were picked, and any simulated success
of them; 5.4 reports each field result beside its simulated twin.
Also not in the paper (author, 2026-12-09): a reason for starting from rest (common practice), the
training mix of starts from rest and at speed, and any retraining of the deployed policy on a
refitted model; domain and ship-parameter randomization (2.1.2) is what the paper states.

The block also resolves the [PENDING — field-trial design ...] markers that 5.3 answers and
carries the three carry-overs found in the check of block P.

Decisions of 2026-12-09 that later blocks keep: Section 5.2 compares field and simulation as
Paper 2 does; the refitted model enters only if the field results need it (claims C-18, C-19
conditional); Table 1 always shows the model the reported policies were trained on; neither the
refit nor a retraining is mentioned in the paper.

**Chat and attachment:** start a new chat in the Paper 3 project, named "Paper 3 — block Q"; attach
`Paper3_condensed_P_tracked.docx` (Revision folder) and paste the block. The block stands alone.

```
BLOCK Q — Section 5.3, the encounter trials

First: call list_allowed_directories; if C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\3 Second Journal Paper - Dynamic Obstacle\Revision is not covered, request it (device_request_folder_access) and wait for approval. In that folder write only Markdown revision logs, with the Filesystem tool; never overwrite or delete another file there.

Edit the attached Paper3_condensed_P_tracked.docx. Accept all its tracked changes first, then make the changes below as new tracked changes dated the day of the edit, and save the result as Paper3_condensed_Q_tracked.docx (offer it as a download). Write the report as a new file PAPER3_REVISION_LOG_Q.md in the Revision folder with the Filesystem tool, including a ledger of every number added to the paper and the item of this block it comes from.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

Q1. Section 5.3. Replace the placeholder paragraph with two paragraphs, about 300 words in all, no table. Use only the facts below; add no number of your own.
 (a) Scenarios. The trials use one target that holds a constant velocity (Section 6.2 gives the reason). Each of five encounter types (head-on, crossing from starboard, crossing from port, overtaking, and being overtaken) is set in three settings of increasing difficulty: the open basin, with no panel near the encounter; reference layout L1; and reference layout L2 or L3, where the panels take more of the room to maneuver. This gives 15 scenarios, each defined by the own ship's start and goal and the target's start, heading, speed, and release time. The trials are staged: the target alone in the open basin first, then the panels of L1, then those of L2 and L3. No-target runs on the open leg and on each layout give a same-day baseline for path keeping and for phantom tracks. Overtaking needs a target slower than the own ship's cruise speed of 0.56 m/s, and being overtaken a faster one. Both ships start from rest at marked positions, and the target is released at a set offset from the own ship, chosen so that the closest approach takes place where the scenario places it.
 (b) Runs and target. Each scenario is run three times from the same marks, in rounds whose order changes from round to round, so that a lost hour leaves every scenario with runs and slow changes in battery or water do not fall on one scenario. A run counts as valid when the own ship starts within 0.2 m and 5° of its mark and the target is released within 1 s of its time [PENDING — target speed and line tolerances]. The target is a low twin-hull catamaran whose hulls sit below the LiDAR's scan plane, with a vertical pipe that the LiDAR sees; the bridge draws the target's measured outline at the tracked pipe before perception, so that the scan the policy receives holds a hull as in simulation [PENDING — target dimensions and the source of the drawn hull's heading].
 Do not state how the scenarios were chosen or how they perform in simulation; Section 5.4 reports each field result beside its simulated twin.

Q2. The [PENDING — field-trial design: target vessel, encounter types, layouts, number of runs] markers, now answered by Section 5.3: delete the one at the end of the first paragraph of Section 1.2.3; in Section 1.3, delete the one after the central questions and the one at the end of contribution 5, adding "(Section 5.3)" after "evaluated in encounters with a moving target"; in the opening placeholder of Section 5, replace it with "(Section 5.3)". In the two marker lists at the end of the paper, delete its two entries and add the two new markers of Q1 under "Open items in Sections 3–7", with the date of the edit.

Q3. Section 5.1, last sentence of the first paragraph: replace "The trials use the three fixed reference layouts, the basin layouts of the previous study with 1.0 m panels, and open basin legs (Section 5.3)." with "The trials use the three fixed reference layouts, which are the basin layouts of the previous study with 1.0 m panels, and open basin legs (Section 5.3)." In Section 6.2, replace "they use the basin layouts and open legs but no channel" with "they use the reference layouts and open basin legs but no channel".

Q4. The headings of the two marker lists at the end of the paper: replace "as of 8 December 2026" and "8 December 2026" with the date of the edit.

Change nothing else. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_P_tracked.docx`; the numbers of 5.3 are those of Q1 only (15, 0.56 m/s, 0.2 m,
5°, 1 s, three runs); no scenario names, selection rule or simulated success in 5.3; no
[PENDING — field-trial design ...] left; Q3 and Q4 exactly; the log written in Revision.

### Text of block R (sent 2026-12-09)

The opening of Section 5 is writable now: it introduces 5.1–5.4 and the role of the trials. The
rest follows the open points of block Q's log (entry 15):
- 5.3 prints the cruise speed as 0.56 m/s; Table 1, 2.1.2 and 4.1 print 0.558 m/s;
- the labels L1–L3 appear only in 5.3; the three fixed reference layouts are introduced in 3.4.1
  (and Table 10) without names or source, and the [CHECK] comment of 22 October 2026 asks for
  their naming. They are Paper 2's basin layouts (`src/paper2_set.py`; `FIELD_TRIALS_PLAN.md`
  section 4);
- the status line at the top of the paper still lists 5.3 and 6.1 as placeholders.

**Chat and attachment:** start a new chat in the Paper 3 project, named "Paper 3 — block R";
attach `Paper3_condensed_Q_tracked.docx` (Revision folder) and paste the block. The block stands
alone.

```
BLOCK R — the opening of Section 5 and three small fixes

First: call list_allowed_directories; if C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\3 Second Journal Paper - Dynamic Obstacle\Revision is not covered, request it (device_request_folder_access) and wait for approval. In that folder write only Markdown revision logs, with the Filesystem tool; never overwrite or delete another file there.

Edit the attached Paper3_condensed_Q_tracked.docx. Accept all its tracked changes first, then make the changes below as new tracked changes dated the day of the edit, and save the result as Paper3_condensed_R_tracked.docx (offer it as a download). Write the report as a new file PAPER3_REVISION_LOG_R.md in the Revision folder with the Filesystem tool, including a ledger of every number added to or removed from the paper.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

R1. Opening of Section 5. Replace the placeholder paragraph with one paragraph of about 100 words and no number: Section 4 evaluates the deployed policy in simulation, on the test set on which its learner was chosen; the basin trials are its independent evaluation (Section 1.2.3) and test whether the behavior survives real perception, localization, vessel response, and disturbance. Their results are reported apart from the simulation results. Then say what each subsection gives: the platform and the bridge that runs the unchanged policy on the vessel (5.1), how field and simulation are compared (5.2), the trial design (5.3), and the results (5.4).

R2. Section 5.3: replace "cruise speed of 0.56 m/s" with "cruise speed of 0.558 m/s".

R3. Name the reference layouts where they are introduced. In Section 3.4.1, replace "108 on three fixed reference layouts" with "108 on three fixed reference layouts, L1–L3, which are the basin layouts of the previous study [13]"; in Section 5.1, replace "The trials use the three fixed reference layouts, which are the basin layouts of the previous study with 1.0 m panels" with "The trials use the reference layouts L1–L3 (Section 3.4.1), with 1.0 m panels". In the open-items list at the end of the paper, remove "naming the three fixed reference layouts (Section 3.4.1)" from the [CHECK] comments of 22 October 2026, keeping the rest of that entry, and resolve the matching Word comment if there is one.

R4. The status line at the top of the paper: make it read "Paper 3 — condensed draft (9 December 2026): Sections 1–4, 5.1–5.3 and 6.2–6.3 complete, and Section 6.1 except its field answer; placeholders for Sections 5.4 and 7 and the Data Availability Statement." (If R1 is made, the opening of Section 5 is no longer a placeholder.)

Change nothing else. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_Q_tracked.docx`; R1 adds no number; no "0.56 m/s" left; L1–L3 named in 3.4.1
with [13]; the status line as in R4; reference [13] first cited where it was; the log written in
Revision.

### Text of block S (sent 2026-12-10)

Chat: start a new chat named "Paper 3 — block S" in the same project. Attach: `Paper3_condensed_R_tracked.docx` (from the Revision folder).

```
Block S. Leave out Figure 2 and renumber the figures; state the significance of narrow channels and Rule 9 for a survey mission. Work on the attached Paper3_condensed_R_tracked.docx: first accept all tracked changes of block R, then make the changes below as tracked changes dated 10 December 2026, and change nothing else.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

S1. Section 2.2.3, first paragraph after Eq. (13): replace "(Fig. 2, Table 2)" with "(Algorithm 1, Table 2)". Algorithm 1 already carries the held state (class, side, σ, ψe, ue, te) and Table 2 every threshold, so the sentence needs no other change.

S2. Delete the paragraph "[Figure 2 placeholder] State machine with three states. ..." and the caption "Figure 2. Engagement state machine and the quantities held from engagement."

S3. Renumber the remaining figures in their captions, placeholders and every citation, including panel references:
 - Figure 3 becomes Figure 2: the two "(Fig. 3)" in Section 2.3.1, its placeholder and its caption;
 - Figure 4 becomes Figure 3, with "Figure 4a" and "Figure 4b";
 - Figure 5 becomes Figure 4, with "Figure 5a" and "Figure 5b";
 - Figure 6 becomes Figure 5 (Section 4 and Section 6.1);
 - Figure 7 becomes Figure 6 (Section 4 and Section 6.1).

S4. Status list at the end: delete the entry "[CHECK — Figure 2 placeholder terminology]: ..."; change "Figures 6 and 7 (Section 4) are placeholders for figures to insert" to "Figures 5 and 6 (Section 4) are placeholders for figures to insert".

S5. Check that the figures now run 1–6 in order of first citation, with no number left over from the old order.

S6–S8 state why narrow channels and Rule 9 matter for a survey vessel. They add motivation and limits only; the formulation, results and every number stay as they are. Write them from the facts given here and from the attached text, not from other knowledge of the rules: where a fact carries a [CHECK] marker, keep the marker in the text. Use American spelling in the prose ("harbor"); reference titles keep their own spelling.

S6. Section 1.1: add one paragraph of four or five sentences after the paragraph that ends "... deploys a policy trained in simulation on the model-scale vessel in that basin." Keep that paragraph's clause "such bounds motivate the problem but are not assumed to make the narrow-channel rule legally applicable"; the new paragraph speaks of full-scale survey practice and must not contradict it. Facts, in this order:
 - The IHO survey standard places harbors, berthing areas, fairways and channels among the areas surveyed to its most demanding orders (Order 1a; Special Order for berthing areas, harbors and critical areas of fairways and shipping channels) [S-44].
 - Hydrographic offices increasingly use uncrewed surface vessels for systematic seafloor survey, in settings that range to harbor areas where other vessels are sure to be met [Schmidt]; a USV has surveyed a marina harbor basin at the harbor master's request [Specht]. Cite Specht only for USV survey of harbor waters, not for trafficked channels.
 - A vessel proceeding along a narrow channel or fairway is subject to Rule 9, and a vessel shall not cross such a channel if the crossing impedes a vessel that can navigate safely only within it (Rule 9(d)) [6]. In a trafficked channel the survey lines therefore run along its axis: each survey leg is a reach of the channel and the encounter happens on the leg, so replanning the leg and acting under the channel rule are one problem.
 - This is the step after the previous study [13]: restricted water without traffic there; restricted water with traffic here, the situation Rule 9 governs.
 The gap that narrow channels are seldom addressed is already stated in Section 1.2.1 with [15]; do not repeat it here.

S7. Section 2.2.1: add a short paragraph (three or four sentences) after the paragraph that ends "... and independent action by a stand-on vessel are excluded." Facts:
 - Rule 9(b): a vessel of less than 20 m in length shall not impede the passage of a vessel that can safely navigate only within a narrow channel or fairway [6]. The survey vessel is far below 20 m; this is the basis of the crossing convention of Section 2.2.3 (give way to a crossing target from either side). Refer to that convention; do not restate it.
 - Two qualifications go with it, with no rule number attached (the paper cites only the rules the formulation embeds: 8, 9, 13–17). First, "not to impede" is a duty to act early and leave sufficient sea room for the other vessel's safe passage [6]; the formulation implements it as giving way. Second, the vessel whose passage is not to be impeded keeps its own duties [6] [CHECK — official COLREGs text]; the formulation simplifies by placing the burden on the own ship.
 - Rule 9 sets no width. "Narrow" is used in the geometric sense of Section 2.2.4, where the open-water responses stop fitting, not as a legal criterion (one clause; Section 2.2.4 already gives the reference widths).

S8. Section 6.2, first paragraph: after the sentence "Channel width was not varied, so behavior in channels narrower than those of the test set is not established, ..." (keep it), add at most two sentences. Cite no rule outside 8, 9 and 13–17. Facts:
 - How the COLREGs apply to uncrewed ships is still being settled: the IMO's regulatory scoping exercise keeps the COLREGs in their current form as the reference point and lists gaps that include lights, shapes and sound signals and the role of the master [MSC.1/Circ.1638].
 - No legal applicability is claimed at model scale (Section 1.1). The behavior is COLREGs-aware, in line with the view that an uncrewed survey vessel can follow the spirit of the rules rather than the letter written for human operators [Schmidt].
 The next paragraph already states that the field trials run no channel; leave it as it is.

S9. References: add these four entries, number them in order of first citation, and renumber every citation in the text, tables, algorithms and the reference list to match. [6] (COLREGs) and [15] (Burmeister and Constapel) already exist; do not add them again.
 - International Hydrographic Organization. IHO Standards for Hydrographic Surveys, S-44, Edition 6.0.0; IHO: Monaco, 2020.
 - Schmidt, V. Hydrographic survey with autonomous surface vehicles. Int. Hydrogr. Rev. 2020, November, 189–201.
 - Specht, C.; Śliwińska, D. Hydrographic inspection using a USV of a harbour bottom deepened by the periodic actuation of SAR vessel propellers. Remote Sens. 2024, 16, 2522. https://doi.org/10.3390/rs16142522.
 - International Maritime Organization. Outcome of the Regulatory Scoping Exercise for the Use of Maritime Autonomous Surface Ships (MASS); MSC.1/Circ.1638; IMO: London, UK, 2021.
 Status list: add "[CHECK — official COLREGs text]: the two qualifications of Rule 9(b) in Section 2.2.1 rest on the IMO summary of the rules; check them against the consolidated text" and "[CHECK — S-44 edition]: the text was checked in Edition 6.0.0 (2020); Edition 6.2.0 (October 2024) is current; cite it once its order-area text is checked".

Save the result as Paper3_condensed_S_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-10_S.md to the same folder the same way, listing S1–S9, the old-to-new reference numbers, and any citation that could not be matched. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_R_tracked.docx`; no "Fig. 2" or "Figure 2" for the state machine left; "Fig. 2"
now only for the perception pipeline; Figures 1–6 in order of first citation; the Figure 2 [CHECK]
gone from the status list; S6 one paragraph in 1.1 (four or five sentences), S7 one short
paragraph in 2.2.1, S8 at most two sentences in 6.2, each fact as specified, the two [CHECK]
markers (official COLREGs text, S-44 edition) in the status list and the first in 2.2.1; no Rule 3(g)
or 8(f) anywhere; Specht cited only for harbor survey; the four new
references in order of first citation and every citation renumbered (spot-check [13], [15] and the
last reference against the log's map); nothing else changed.

### Text of block T (to send)

Chat: start a new chat named "Paper 3 — block T" in the same project. Attach: `Paper3_condensed_S_tracked.docx` and `Paper3_Additional_Material_rev09Dec.docx` (both from the Revision folder).

```
Block T. Shorten Section 2 and gather the parameter values into two tables; make five factual fixes. Work on the attached Paper3_condensed_S_tracked.docx: first accept all tracked changes of block S, then make the changes below as tracked changes dated 11 December 2026, and change nothing else. The paper is about 38 pages against a limit of 40 with the field results still to come, and Section 2 takes 18 of them. The aim is to remove repetition, not content: every value and every step needed to reproduce the formulation stays in the paper or, where stated, moves to the additional file. Equation, table and algorithm numbers below are those of the accepted block S text.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

Table rule, for this block and from now on. Parameter tables have four columns, Parameter | Notation | Value | Unit, with each category as a full-width row above its parameters (Table 2 of the previous study [13], with its Category column turned into category rows). Notation is the symbol used in the equations and algorithms, left empty where the paper uses none; Unit is left empty for dimensionless values. There are two parameter tables: the vessel in Section 2.1.2 (T2) and everything else in Section 3.1 (T11). Section 2 never cites Table 6 (its opening paragraph points to Section 3.1, T1) and cites Table 1 in Section 2.1.2 as now; each symbol is defined where it first appears. A constant written as a number inside an equation stays there and is not listed; the text keeps a number only where its argument needs it.

T1. Section 2, opening paragraph: add one sentence at its end: "Symbols are defined where they first appear; parameter values that the equations do not show are collected in Section 3.1, and the vessel parameters in Table 1."

T2. Section 2.1.2 and Table 1.
 - Rebuild Table 1 as "Table 1. Vessel parameters." in the format of the table rule, with three category rows:
   Principal particulars and inertia: length overall LOA 1.725 m; length between perpendiculars L 1.57 m; breadth B 0.50 m; draft 0.193 m; mass m 64.55 kg [13]; yaw moment of inertia Iz 9.60 kg m²; surge, sway and yaw inertia including added mass m11 68.21 kg, m22 127.29 kg, m33 10.23 kg m².
   Rudder and hull constants: water density ρ 1000 kg/m³; rudder area AR 0.0091 m²; rudder lift-gradient coefficient fα 2.693; wake fraction at the rudder wR 0.22; effective longitudinal rudder position in the inflow angle lR −0.777 m; rudder–hull interaction factor aH 0.444; longitudinal position of the hull's interaction force xH −0.776 m; longitudinal rudder position xR −0.8625 m; rudder angle limit 40°.
   Identified parameters, value [5 %, 95 % bootstrap interval]: thrust at 12 RPM T12 16.06 [14.74, 18.61] N; surge resistance Xuu 12.89 [11.31, 15.11] kg/m; sway-induced surge resistance Xvv 50.64 [47.67, 54.78] kg/m; yaw-induced surge resistance Xrr 0.058 [0, 13.38] kg/m; linear sway damping Yv 0.924 [0, 5.96] kg/m; quadratic sway damping Yvv 220.98 [205.67, 236.02] kg/m; rudder drag coefficient Xδ 0.116 [0, 0.555]; rudder force factor kR 2.18 [1.14, 2.55]; propeller-race inflow krace 0.0135 [0, 0.211] m/s; sway–surge yaw coefficient Nuv −83.97 [−86.80, −55.34] kg; linear yaw damping Nr 1.04 [0.014, 8.69] kg m; quadratic yaw damping Nrr 0.017 [0, 5.85] kg m²; rudder transport delay τd 0.730 [0.670, 0.780] s; rudder servo lag τδ 0.895 [0.872, 0.982] s; rudder rate limit 2,985 [2,676, 2,998] °/s (effectively non-binding).
   The rows Dynamics, Bridge rudder limiter, Integration step, Decision rate, Rudder command, Propulsion, Cruise, Episode cap, Goal, Collision, Discount and Domain randomization leave Table 1: the integration step and the domain randomization go to the table of T11, the goal criterion to Section 2.1.1 (T3), and the rest is already in Eq. (2) and Section 2.1.1.
 - Notation: L is the length between perpendiculars throughout (the domain semi-axes 2L and L of Section 2.2.2 use it). In Eq. (5a), write LOA in place of L in the term Xrr(Lr)²; in the sentence after Eq. (5c), "with the coefficients and constants of Table 1, δ the rudder angle, and L = LOA", delete ", and L = LOA" and put "and" before "δ".
 - After the sentence that ends "... and a first-order servo lag τδ to give δ; thrust follows the command without lag.", add: "The vessel's bridge also limits the rudder command to 20°/s, which the simulation does not apply."
 - In the randomization sentence, replace "and each parameter then receives a small Gaussian jitter (Table 1)" with "and each parameter then receives a Gaussian jitter of 5 % of its bootstrap standard deviation".
 - "whereas the formulation operates the vessel at 0.558 m/s (Section 2.1.5)" becomes "(Section 2.1.1)".

T3. Section 2.1.1: in "with a static obstacle, the navigable boundary, or the target's hull (Table 1), with the terminal rewards of Section 2.3.3", delete "(Table 1)". After that sentence's clause on the goal, state the goal criterion once: the own ship reaches the goal when it is within 0.5 m of the goal point, or within 1.25 m of the end along the path with |ey| ≤ 1.60 m and no overshoot beyond 1.60 m past the endpoint.

T4. Delete Section 2.1.5 (Scaling) with its [CITE: Froude scaling ...] marker, and delete that marker's entry in the status list. In Section 6.2, replace "It is posed at model scale and read at full scale under Froude similarity, which does not scale viscous effects, sensor range, perception latency, or actuator time constants (Section 2.1.5);" with "It is posed at model scale, and no full-scale equivalence is claimed;". Check that no other "Section 2.1.5" remains.

T5. Table 2 becomes the encounter-classification table, placed where it is first cited in Section 2.2.2. Caption: "Table 2. Encounter classes, tested in the order listed; a geometry that meets an earlier test takes that class. Angles are measured against the path tangent at the own ship. The bands follow Waltz and Okhrin [44], with the head-on band widened from ±5° and 175–185° and the two crossing sides one class, its side kept for the turn sense." Columns: Class | Relative bearing α | Heading-crossing angle c | Speed condition | Required turn sense σ. Rows, in test order:
   Overtaking | own ship in the target's stern arc, 112.5°–247.5° from the target's bow | [−67.5°, 67.5°] | UOS > UTS + 0.15 Uref | −1 (pass to port of the target)
   Being overtaken | [112.5°, 247.5°] | [−67.5°, 67.5°] | UTS > UOS + 0.15 Uref | 0 (hold course and speed)
   Head-on | [−10°, 10°] | [170°, 190°] | — | +1 (starboard)
   Crossing from starboard | [10°, 112.5°] | [190°, 292.5°] | — | +1
   Crossing from port | [247.5°, 350°] | [67.5°, 170°] | — | −1 (pass astern of the target, never ahead)
   None | otherwise | | | 0
 Every other row of the old Table 2 leaves it: the bearing hysteresis, class persistence, CRI time scale, engagement, clearing and release factors, domain semi-axes, required passing distance, in-extremis horizon, wall clearance, room-test band and stopping-test margin go to the table of T11; the reference direction, the held quantities and the engagement condition are already in the text and Eq. (13).
 Text references: in Section 2.2.2, keep "The class bands (Table 2)"; change "and b abeam (Table 2)" to "and b = 1.25 m abeam"; change "with the time scale Ts and the bow factor fbow of Table 2." to "with the time scale Ts and the bow factor fbow = 1 + 0.3(1 − φ/45°) when the own ship lies within φ < 45° of the target's bow, φ being its bearing from the target's heading, and fbow = 1 otherwise." In Section 2.2.3, change "(Algorithm 1, Table 2)" to "(Algorithm 1)"; keep "σ ∈ {+1, 0, −1} (Table 2)". In Section 2.2.4, change "Algorithm 1 runs these steps in order at each decision step, with the parameters of Table 2." to "Algorithm 1 runs these steps in order at each decision step." Table 3's "(Table 2)" stays.

T6. Algorithm 1: replace its body with the shorter version below, which keeps every step and condition. Format as now (Require / Ensure / Function, numbered lines, ▷ comments).
   Require: p̂OS, ψ̂, v̂OS, û: estimated own-ship position, heading, velocity, and surge; ψp, s0: path tangent and along-path position at the own ship; pTS, vTS, ψTS: a confirmed moving track; ℋ: its held state (state, class, side, σ, ψe, ue, te, count n, ρpk), initially idle
   Ensure: 𝒞, σ, A, Sstop, Scoast, areq, ρ, ρpk, extremis
   Function: AssessEncounter(p̂OS, ψ̂, v̂OS, û, pTS, vTS, ℋ)
   1: 𝒞* ← Classify(α, c, UOS, UTS), with the bands of the held class widened by 3°; 𝒞held ← 𝒞* once 𝒞* has held for Nper steps    ▷ Table 2
   2: (DCPA, TCPA) ← CPA(p, v); compute Δyreq, areq, ρ, and ρpk ← max(ρpk, ρ)    ▷ Eqs. (9), (14), (15), (34a)
   3: for side ∈ {stbd, port}: Aside ← RoomTest(Rside, Δyreq, Aside)    ▷ Eqs. (16), (17)
   4: Sstop ← [Dstop ≥ dclr] for the full-astern stop; Scoast ← [Dstop ≥ dclr] for coasting at zero RPM    ▷ Eq. (18)
   5: if state = idle and Eq. (13) holds for 𝒞held then state ← engaged; hold 𝒞held, side, σ ← Sense(𝒞held, side), ψe ← ψ̂, ue ← û, te ← t
   6: else if state = engaged and (TCPA < 0 or DCPA > κrel dreq) then state ← clearing; n ← 0
   7: else if state = clearing then: if TCPA ≥ 0 and DCPA ≤ κrel dreq then state ← engaged; else n ← n + 1 if TCPA < 0 and range > dreq, otherwise n ← 0; state ← idle once n ≥ Nclr
   8: (𝒞, σ) ← the held values unless state = idle, else (𝒞held, Sense(𝒞held, side))
   9: A ← Astbd, Aport, or 1 for σ = +1, −1, or 0; extremis ← [DCPA < dreq and 0 ≤ TCPA < Text]
   10: return 𝒞, σ, A, Sstop, Scoast, areq, ρ, ρpk, extremis

T7. Section 2.2.4: shorten the inline marker after "cwall = 0.65 m is the wall clearance" to "[CHECK — wall-margin convention]"; the status list entry already carries the widths measured from the hull.

T8. Section 2.3.1 and Table 4. Delete Table 4; its values go to the table of T11 (Perception), except the boundary rays (already in Eq. 20) and the update period (the decision period). Change "a 360° two-dimensional LiDAR (Table 4)" to "a 360° two-dimensional LiDAR". Replace Algorithm 2's body with the shorter version below, which keeps every step and condition:
   Require: 𝐆, 𝐑: gated and raw scan of one revolution; p̂, ψ̂: estimated pose; 𝒯: tracks, each with state [x, y, vx, vy], covariance, hits, misses, motion flag, and window W
   Ensure: 𝒯m: confirmed moving tracks
   Function: Track(𝐆, 𝐑, p̂, ψ̂, 𝒯)
   1: 𝒟 ← centroids of the clusters with at least nmin points of Segment(world positions of the returns of 𝐆 short of Rmax, Δbrk + Δθ · range)
   2: Predict every τ ∈ 𝒯 by Δt; M ← greedy nearest-neighbor pairs (τ, z) within the gate g
   3: KalmanUpdate each pair of M, with hits ← hits + 1 and misses ← 0; misses ← misses + 1 for each unmatched track; a new track with zero velocity at each unmatched z
   4: F ← free-space record of 𝐑
   5: for each (τ, z) ∈ M do
   6:   (F0, Z0) ← oldest entry of W(τ); moved ← [Appear(z, F0) + Vacate(Z0, F) ≥ max(nmv, fmv · points compared)]
   7:   moving ← true after non consecutive moved updates, false after noff without; append (F, z) to W(τ)
   8: remove the tracks with misses > nmiss
   9: return the tracks with hits ≥ nhit and moving
 In the Figure 2 placeholder, leave the parameter values as they are (the figure is redrawn later).

T9. Section 2.3.2 and Table 5. Delete Table 5 and describe the target and encounter features in the text with two equations, in the manner of Eqs. (20)–(22), which stay as they are.
 - Eq. (19) paragraph: delete "(Table 5)" after "70 values in total".
 - Range-sensor paragraph: state the sector layout once: 15 sectors of 6° within ±45°, 8 of 11.25° abeam, and 4 of 22.5° on the quarters.
 - Target features: replace "The target features describe the single tracked vessel (Table 5) and are zero, ..." so that the paragraph opens with the equation
   xTS = [clip(ddom/16 m, 0, 1), sin α, cos α, sin c, cos c, clip(UTS/Us, 0, 1), clip(vrel/Us, 0, 1), clip(DCPAdom/16 m, 0, 1), clip(TCPA/40 s, −1, 1), CRI, e𝒞, p]
   with ddom and DCPAdom from Eq. (11), CRI from Eq. (12), vrel = |vTS − vOS| the relative speed, e𝒞 ∈ {0, 1}⁵ the class as five binary indicators (none, head-on, crossing, overtaking, being overtaken), and p the presence bit. The rest of the paragraph stays (zero with p = 0 when no track is held, velocity-blind pooling, the indexed slot).
 - Encounter features: the paragraph "The encounter features make the reward's judgment ..." gets the equation
   xenc = [ieng, iclr, σ, wrap(ψ̂ − ψe)/180°, clip((û − ue)/Us, −1, 1), A, Scoast, k, areq, ρ, iext, clip((t − te)Δt/25 s, 0, 1), aδ,t−1, an,t−1]
   with ieng and iclr the engaged and clearing flags, A the room test of Eq. (17) for the required side, Scoast the coasting test of Eq. (18), k = 1 when the room test was evaluated against a boundary, areq from Eq. (34a), ρ from Eq. (15), iext the in-extremis flag, and at−1 the previous executed action, after any override. The heading change, the speed change and the engagement age are zero when no encounter is held. Keep the paragraph's sentences on the shared encounter object, the coasting versus full-astern exception, and the in-extremis flag.
 - Renumber the equations from here on.

T10. Section 2.3.3 and Table 6. Delete Table 6; the reward is described by Eq. (23) and the term equations, as in the previous study [13].
 - After Eq. (23): replace "with the weights, ranges, and constants of Table 6; the time penalty is ..." with "where the time penalty is ...", and add: "Each dense term is bounded before weighting, to [−1, 0], or [−1, 1] for progress, and the terminal reward rterm is +100 at the goal and −300 on collision; a truncated episode receives none." Keep the rest of the paragraph (hierarchy, perceived versus ground-truth inputs).
 - Check that each term's activity, given only in Table 6, is in its sentence: domain term only with a target present; vport in the give-way classes (σ ≠ 0); vbow in crossing and overtaking; vside in head-on and in overtaking with Aport = 1; vhold when being overtaken, not in extremis; vr8 in the give-way classes. Add a clause only where one is missing.
 - Replace the paragraph "Figure 3 shows the reward at the deployed weights, ..." with: "Figure 3 shows the reward at the deployed weights, drawn from the reward code with no policy run. At contact, each safety term reaches its weight, below the COLREGs-group bound of −9 and the path-following bound of −3, and each is zero beyond its range (Figure 3a). At cruise speed, path following, progress, and the time penalty sum to +1.25 per step on the path; the sum turns negative beyond 0.48 of the half-width at a course error of 0° and beyond 0.31 at 45°, and it is negative everywhere at 90° (Figure 3b). A collision costs more than the largest COLREGs penalty over an encounter: 300 > 9 × 20 = 180, the group bound over 20 decision steps (10 s)." The caption of Figure 3 is unchanged.
 - Move the paragraph "The preference that Eqs. (23)–(34) encode was verified directly, ..." (the scripted 30° crossing turn) to the start of Section 2.3.6, unchanged except for its equation numbers, so that 2.3.6 runs from the check before training to the check with the deployed policy.

T11. Section 2.3.4 and Table 7. Keep both paragraphs and Algorithm 3. Replace Table 7 with this table, numbered as it falls (Table 4), titled "Table 4. Runtime safety layer (Algorithm 3)." with two columns, Element | Setting:
   Hazard in reach | a track or a static return within 7 m, static returns at most 1 m astern; the map boundary within 1.5 m
   Rollouts | the first command held T1 = 1 s, then a recovery to Th = 8 s, on the identified model with its rudder delay and servo lag; target hulls at constant velocity. First commands 𝒜: the policy's command, rudder {−1, −0.5, 0, 0.5, 1} × propulsion {floor, cruise, ceiling}, a command that rejoins the path, and, with a track within 7 m, full astern at rudder {−1, 0, 1}. Recoveries ℛ: a hard turn, then the rudder centered; the rudder centered at low propulsion; full astern
   Acceptance | hard gaps of the hull inflated by 0.15 m: 0.05 m to static returns, 0.02 m to the boundary, 0.10 m to target hulls; the policy's command is kept when its clearance is at least ckeep = 0.15 m, otherwise the passing command nearest to it (rudder difference² + 2 × propulsion difference²) whose clearance is at least min(ckeep, best − ctol), ctol = 0.20 m
   Search | cross-entropy method [71], 3 rounds of 64 sampled sequences, 8 elites
   Emergency stop | tested only at a decision without a checked plan, over first commands 𝒜′ (the policy's command, the filter's command, the grid of 𝒜, and the full-astern commands) and continuations 𝒦 (hold; stop; turn, then stop; turn, cruise, then stop); committed when every sequence makes contact within Tstop = 2.5 s under both a weak (25 %, 0.75 s delay) and a strong (50 %, no delay) reverse-thrust model; then full astern with the rudder centered to the end of the episode
 Change "(Algorithm 3, Table 7)" in the first paragraph to "(Algorithm 3, Table 4)" and every "▷ Table 7" in Algorithm 3 to "▷ Table 4". The old Table 7, complete, moves to the additional file (T14). In Section 5.2, the marker "[PENDING — a model refitted to field data, ... the safety layer's reverse models (Table 7); ...]" and its status-list entry change "(Table 7)" to "(Table 4)".

T12. Section 3.1: Table 9 becomes the parameter table of the formulation and the learners. Title: "Table 6. Parameters of the simulation, perception, encounter assessment, reward, and learners." Format of the table rule, category rows in this order, each value as now in the draft:
   Simulation and episode: physics step 0.1 s, with RK4 sub-steps of at most 0.05 s; decision period Δt 0.5 s; episode cap T 180 decisions (90 s); hull margin for collision 0.15 m; cruise propeller speed 6 RPM and reference speed Uref 0.558 m/s; speed scale Us 1.116 m/s; domain randomization: blend of two of 28 bootstrap parameter sets, weight uniform on [0, 1], Gaussian jitter of 5 % of each parameter's bootstrap standard deviation.
   Perception: beams per revolution 720 at angular spacing Δθ 0.5°; range 1.0–16 m (Rmax 16 m); pose noise 0.03 m and 0.2°; surge-speed noise 0.05 m/s; yaw-rate noise 1°/s (all standard deviations); pooling swath ±135°; safe width ws 0.80 m (the hull inflated by 0.15 m on each side); segmentation break threshold Δbrk 0.35 m plus Δθ × range, clusters across the ±180° seam merged; minimum cluster size nmin 4 points; association gate g 0.70 m; process noise 0.10 m/s² (piecewise-constant white acceleration); measurement noise 0.05 m; initial velocity variance 0.50 (m/s)²; confirmation nhit 2 hits; deletion nmiss after more than 3 misses (coasting up to 1.5 s); motion window W 4 updates (2 s); motion evidence nmv 3 points and fmv 10 % of the points compared; "saw through" tolerance 0.25 m (the larger of 0.25 m and 5√2 times the pose noise); "near" radius 0.30 m; promote non after 2 updates with motion; demote noff after 4 without.
   Encounter assessment: bearing hysteresis 3°; class persistence Nper 2 steps; CRI time scale Ts 20 s for TCPA ≥ 0 and 6 s for TCPA < 0; engagement horizon Teng 25 s; engagement factor κeng 1.5; clearing factor κrel 2.5; release Nclr 6 steps (3 s); domain semi-axes af 3.14 m (2L), aa 1.57 m (L), b 1.25 m; required passing distance dreq 2.5 m; in-extremis horizon Text 5 s; wall clearance cwall 0.65 m; room-test band ±0.15 m; stopping-test margin dsafe 0.35 m, clearance dclr 1.76 m.
   Reward weights: wpf 3.0; wprog 1.5; wtime 0.25; wsmooth 0.5; wobs 11.0; wbnd 15.0; wdom 12.5; wcol 9.0; terminal reward +100 (goal) and −300 (collision).
   Training, all learners: discount γ 0.951 per decision; reward normalization only (running scale, clipped at 10); parallel simulators 10; environment steps 3.0 × 10⁶; seeds 3; validation-set evaluation every 2 × 10⁵ steps (SAC and TQC also at 2.5 × 10⁶); checkpoint score goal rate − 2 × collision rate; the network of Section 3.1.
   PPO [73]: learning rate 3 × 10⁻⁴; rollout 512 steps × 10 simulators per update; minibatch 512; epochs 10; generalized advantage estimation [77], smoothing factor 0.95; clipping range 0.2; target Kullback–Leibler divergence 0.03.
   Recurrent PPO [74]: the PPO settings, with one 256-unit LSTM layer for the actor and a separate one for the critic.
   SAC [72]: learning rate 3 × 10⁻⁴; replay buffer 10⁶ transitions; batch 256; target smoothing coefficient 0.005; random warm-up 10⁴ steps; automatic entropy temperature, target entropy −2, the negative dimension of the action, as in the library default [78]; one gradient step per environment step.
   TQC [75]: the SAC settings, with 2 critics × 25 quantiles and the top 2 quantiles of each critic dropped.
 Below the table, one line: "The PPO rollout length, minibatch size, and Kullback–Leibler limit were set while the formulation was developed with PPO." In the text of Section 3.1, change "except for the settings of Table 9" to "except for the settings of Table 6", and add one sentence where the table is first cited: "Table 6 also collects the parameter values of the formulation of Section 2 that its equations do not show."

T13. Renumbering. Tables now run: 1 vessel (2.1.2), 2 encounter classes (2.2.2), 3 constrained responses (2.2.4), 4 runtime safety layer (2.3.4), 5 curriculum (2.3.5, the old Table 8), 6 parameters (3.1), 7 data sets (3.4.1, the old Table 10), 8–10 the results tables (the old 11–13). Renumber every table and equation citation in the text, captions, algorithms, the status list and Sections 3–7, and check that tables and equations run in order of first citation with no old number left. Section 2 cites Table 6 nowhere (T1 points to Section 3.1).

T14. Additional file (Paper3_Additional_Material_rev09Dec.docx), as tracked changes of the same date: add the old Table 7, complete and unchanged except for its number and caption, as "Parameters of the runtime safety layer (Algorithm 3), in full. Supports Section 2.3.4.", in its place by paper section, and renumber the items S1–S21 in the order of the paper, updating the first line ("items are numbered S1–S21"). Update every paper table and equation number the file cites to the new numbering.

T15. Factual fixes in Sections 1 and 5 (each as a tracked change):
 - Section 1.1, the survey paragraph: replace "places harbors, berthing areas, fairways, and channels among the areas surveyed to its most demanding orders, Order 1a and the Special Order, the latter for berthing areas, harbors, and critical areas of fairways and shipping channels [14]" with "places harbors, berthing areas, and critical areas of fairways and shipping channels among the areas surveyed to its two most demanding orders, the Exclusive Order and the Special Order [14]".
 - Section 1.2.2: replace "only two addressed the narrow-channel rule, even in part" with "only four addressed the narrow-channel rule, two of them only in part".
 - Section 1.2.3: replace "a soft actor–critic policy commanding rudder and propeller speed was tested on a model-scale vessel [61]" with "a soft actor–critic path-following policy commanding the rudder was tested on a 1:300 model-scale tanker in a pool [61]".
 - Section 5.1: replace "the layer's 99th percentile on the shore laptop is 0.89 s per decision, with 5 % of decisions above the interval" with "the layer's 99th percentile on the shore laptop is 0.70 s per decision, with 4 % of decisions above the interval"; and in "the 99th percentile of the command path is 0.03 s per decision on test-set streams and 0.09 s from LiDAR frame to command on those logs", change 0.03 s to 0.02 s and 0.09 s to 0.05 s.

T16. Comments and status list (comments cannot be tracked; edit them directly and list each edit in the log):
 - Comment 4 on the References heading (reference history): change "All 78 works cited" to "All 82 works cited", add 3 to every reference number in it that is 14 or higher, and add the line "11 December 2026: 14 (IHO S-44), 15 (Schmidt 2020), 16 (Specht and Śliwińska 2024) and 82 (IMO MSC.1/Circ.1638) added; the former 14–78 are now 17–81."
 - Delete the comment of 22 October 2026 on the pages of reference 80 (211–216, confirmed); keep the one on the publisher location of reference 79. In the status list, the last entry becomes "[CHECK] comment of 22 October 2026: the publisher location of reference 79 (References)."
 - Status line: "condensed draft (9 December 2026)" becomes "condensed draft (11 December 2026)"; the headings "Markers remaining in Sections 1–2 (as of 9 December 2026)" and "Open items in Sections 3–7 (9 December 2026)" take 11 December 2026.

Save the results as Paper3_condensed_T_tracked.docx and Paper3_Additional_Material_rev11Dec.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer them as downloads. Write the log PAPER3_REVISION_LOG_2026-12-11_T.md to the same folder the same way, listing T1–T16, the old-to-new table and equation numbers, every value that moved and where it went, and any value of the old Tables 1, 2, 4, 5, 6, 7 or 9 that is in neither the new tables, the text nor the additional file.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_S_tracked.docx`; every value of the old Tables 1, 2, 4, 5, 6, 7 and 9 is in
the new Table 1, 2, 4 or 6, the text, an equation or the additional file (script check against
`scratchpad/revS/sA.txt`); Tables 1–10 and the equations in order of first citation, no Section 2
citation of Table 6; Algorithms 1 and 2 keep every condition of the old versions; Section 2.1.5
and the Froude [CITE] gone, 6.2 reworded; L = LOA only in Eq. (5a); the five fixes worded as
given; comment 4 says 82; page count with all changes accepted (Word COM) against the 38 pages
before.

### Text of block U (sent 2026-12-13)

Chat: start a new chat named "Paper 3 — block U" in the same project. Attach: `Paper3_condensed_T_tracked.docx` and `Paper3_Additional_Material_rev11Dec.docx` (both from the Revision folder).

```
Block U. Compact the two parameter tables, drop six rows of Table 6 that repeat the text, and close the open points of block T. Work on the attached Paper3_condensed_T_tracked.docx and Paper3_Additional_Material_rev11Dec.docx: first accept all tracked changes of block T in both, then make the changes below as tracked changes dated 11 December 2026, and change nothing else. Section and equation numbers below are those of the accepted block T text.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

U1. Row spacing of Tables 1 and 6. In every cell of both tables, including the header and the category rows: single line spacing, 0 pt before and after each paragraph, no minimum or exact row height, and top and bottom cell margins of at most 0.02 in, so that each row is one text line high wherever its text fits on one line. Keep the font, the column widths, the borders and the italic category rows. Apply this as tracked formatting changes; where a property cannot be tracked, apply it directly and list it in the log. Do not change the other tables.

U2. Table 6, category "Training, all learners": delete the six rows that repeat Sections 2.1.1, 3.1 and 3.2: Discount per decision; Seeds; Environment steps; Validation-set evaluation; Checkpoint score; Network. Keep Normalization and Parallel simulators. The only value of these rows not stated in the text is the extra evaluation of SAC and TQC at 2.5 × 10⁶ steps: in Section 3.2, change "Every 2 × 10⁵ steps, each policy is evaluated" to "Every 2 × 10⁵ steps, and for SAC and TQC also at 2.5 × 10⁶ steps, each policy is evaluated".

U3. Section 2.3.3, after Eq. (25): the two sentences "Each dense term is bounded before weighting, to [−1, 0], or [−1, 1] for progress, and the terminal reward rterm is +100 at the goal and −300 on collision; a truncated episode receives none." and "Every dense term is bounded before weighting, so each weight is the term's largest per-step contribution, and the hierarchy ... holds by construction: a rule-consistent collision always scores worse than a near miss that departs from the rules." become: "Each dense term is bounded before weighting, to [−1, 0], or [−1, 1] for progress, so each weight is the term's largest per-step contribution, and the hierarchy collision ≫ boundary ≫ ship domain and obstacle clearance ≫ COLREGs ≫ path following ≫ smoothness holds by construction: a rule-consistent collision always scores worse than a near miss that departs from the rules. The terminal reward rterm is +100 at the goal and −300 on collision; a truncated episode receives none." The sentence on perceived and ground-truth inputs that follows stays.

U4. Define three symbols in words where they first appear in the text:
 - Section 2.2.3: "The encounter passes to clearing when TCPA < 0 or DCPA > κreldreq" becomes "The encounter passes to clearing when TCPA < 0 or DCPA > κreldreq, with κrel the clearing factor,".
 - Section 2.2.4, after Eq. (15): "where ρ rises from zero at the engagement distance to one at zero miss distance" becomes "where κeng is the engagement factor of Eq. (13), so that ρ rises from zero at the engagement distance κengdreq to one at zero miss distance". In Eq. (13), write κengdreq in place of 1.5dreq and Teng in place of 25 s, so that the equation and Table 6 use the same symbols; Table 6 keeps both values.
 - Section 2.2.4: "Algorithm 1 runs these steps in order at each decision step." becomes "Algorithm 1 runs these steps in order at each decision step and flags the encounter as in extremis when DCPA < dreq and 0 ≤ TCPA < Text, the in-extremis horizon."

U5. Section 2.1.1: "or on collision of its hull, enlarged by a 0.15 m margin, with a static obstacle, the navigable boundary, or the target's hull," becomes "or on collision of its hull, enlarged by a 0.15 m margin, with a static obstacle, the navigable boundary, or the target's hull, checked at every physics step,".

U6. Section 2.1.2, the sentence after Eq. (5c): "with the coefficients and constants of Table 1, and δ the rudder angle." becomes "with the coefficients and constants of Table 1 and δ the rudder angle."

U7. Comment 4 on the References heading (edit it directly; comments cannot be tracked): "The two remaining [CITE] markers in Section 2 (Froude scaling; ship-domain review) are not yet references." becomes "The remaining [CITE] marker in Section 2 (ship-domain review) is not yet a reference."; "the learner-settings table of Section 3.1" becomes "the parameter table of Section 3.1 (Table 6)".

U8. Additional file:
 - References: the renumbering of block S (every reference from 14 on moved up by 3) was never applied to the items that predate it. Change exactly three citations: [35] → [38] (Meyer et al., in the note to the feasibility-pooling algorithm), [76,77] → [79,80] (Fossen; Fossen, Breivik and Skjetne, in the comparator table) and [60] → [63] (Agarwal et al., in the notes to the full-results table). Leave [13] and the [71] of the safety-layer table (added in block T, already in the new numbering) unchanged. Check each against the paper's reference list.
 - Order: the item "Identification procedure and fit statistics of the vessel model", which supports Section 2.1.2, now S8, moves to the front as S1; the items before it become S2–S8. Renumber its caption and every "S" number the file uses (captions, "▷ Table S…" comments, cross-references between items), keeping the first line ("items are numbered S1–S21").

Save the results as Paper3_condensed_U_tracked.docx and Paper3_Additional_Material_rev11Dec_U.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer them as downloads. Write the log PAPER3_REVISION_LOG_2026-12-11_U.md to the same folder the same way, listing U1–U8, every formatting property changed in U1 and whether it is tracked, the old-to-new S numbers, and every reference number changed in the additional file.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_T_tracked.docx` (and of the additional file); Table 6 has 85 rows (91 less the six),
"Training, all learners" holding Normalization and Parallel simulators only; the 2.5 × 10⁶
evaluation in 3.2; Eq. (13) with κeng and Teng; the merged reward sentences; comment 4 without
"Froude"; additional file [38], [79,80] and [63], [71] unchanged, and the identification item first as S1; page
count with all changes accepted (Word COM) against the 38 pages of block T, with Table 6's
pages.

### Text of block V (sent 2026-12-15)

Chat: start a new chat named "Paper 3 — block V" in the same project. Attach: `Paper3_condensed_U_tracked.docx` (from the Revision folder). Sync the project first: V10 reads `static_dynamic_obstacles/planning/PAPER/PAPER3_NOMENCLATURE.md`.

```
Block V. One meaning per symbol, symbols matched to the author's thesis, abbreviations defined at first use, and the Abbreviations and Nomenclature lists of the back matter. Work on the attached Paper3_condensed_U_tracked.docx: first accept all tracked changes of block U, then make the changes below as tracked changes dated 13 December 2026, and change nothing else. Section, equation, table and algorithm numbers are those of the accepted block U text; no equation is renumbered. Set every symbol in the typeface the paper uses for its kind: italic scalars, bold vectors and matrices, calligraphic sets, upright subscripts that are labels.

Tone, for this block and from now on: keep the narrative tone close to the previous study [13]. Meyer et al. remain the model for density, structure and algorithm format; [13] is the model for tone. Write explanatory prose in full paragraphs, each moving from the setting to the problem to what was done; state the physical reason plainly (slow yaw response, long stopping distance, rudder and thrust limits); describe cited studies by what their authors did and showed; state gaps and contributions directly ("Two gaps remain ...", "This work extends ..."); keep claims measured, with no promotional words.

V1. Section 2.1.1: delete the tuple "⟨S, A, P, R, Ω, O, γ⟩ " so that the sentence reads "The task is posed as a partially observable Markov decision process (POMDP) with state, action, transition, reward, observation, and observation-model components and discount factor γ; ...". S and A are the stopping test and the turn feasibility of Section 2.2.4.

V2. Section 2.1.1, first paragraph: "One policy issues continuous rudder and propulsion commands at 2 Hz for the whole task" becomes "One policy issues continuous rudder and propulsion commands at 2 Hz, one per decision interval Δt = 0.5 s, for the whole task". In the goal criterion, "with |ey| ≤ 1.60 m" becomes "with a cross-track error |ey| ≤ 1.60 m". After Eq. (2), "and nc is the propeller speed in revolutions per minute (RPM)" becomes "and nc is the commanded propeller setting in revolutions per minute (RPM), the setting of the vessel's motor controller rather than a measured shaft speed". In Table 6, "Cruise propeller speed" becomes "Cruise propeller setting".

V3. Hull length and water density, as in the thesis:
 - L, the length between perpendiculars, becomes Lpp: in Table 1 (its Notation cell), in Section 2.2.2 ("with semi-axes af = 2Lpp ahead, aa = Lpp astern, and b = 1.25 m abeam") and in Table 6 ("3.14 (2Lpp)", "1.57 (Lpp)"). LOA stays as it is.
 - The water density ρ becomes ρw: in Eq. (6), in the where-clause after Eq. (7) ("where ρw is the water density"), and in Table 1. ρ remains only the proximity weight of Eq. (15).
 - Table 1: fill the Notation cells of "Rudder angle limit" with δmax and of "Rudder rate limit (effectively non-binding)" with δ̇max.

V4. Section 2.2.2: "Collision risk is quantified from the CPA." becomes "Collision risk is quantified from the time to the CPA (TCPA) and the distance at the CPA (DCPA)."

V5. Algorithm 1: the release count n becomes nclr, in the Require line ("count nclr") and in lines 6 and 7 ("nclr ← 0", "nclr ← nclr + 1", "otherwise nclr ← 0", "once nclr ≥ Nclr"). n is the propeller setting.

V6. Algorithm 2: a track τ becomes ξ, the matched pairs M become 𝓜, the free-space records F and F0 become ℱ and ℱ0, the motion window W becomes 𝒲, and the estimated pose p̂ becomes p̂OS, everywhere in the algorithm, including the Require line ("𝒯: tracks, each with ... and window 𝒲") and the Function line. In Table 6, the notation of "Motion window" becomes 𝒲. τ remains the time variable of Eqs. (15) and (18), M the inertia matrix, W the channel width of Section 2.2.4.

V7. Algorithm 3: the recovery r becomes a2 (line 3 "for each first command a1 ∈ 𝒜 and recovery a2 ∈ ℛ do", line 4 "then a2 to Th", line 5 "for some a2"), the continuation k becomes ζ and the reverse-thrust model m becomes μ (line 13 "for each a1 ∈ 𝒜′, continuation ζ ∈ 𝒦, and reverse-thrust model μ do", line 14 "tc(a1, ζ, μ)"). r is the yaw rate, k the sector index, m the mass. Set a1 and a2 in bold, as the action a is.

V8. Observation flags: in Eq. (23), the presence bit p becomes ipres, and its where-clause and the next sentence follow ("and ipres the presence bit", "The target features are zero, with ipres = 0, when no track is held"). In Eq. (24), k becomes iroom, and its where-clause "k = 1 when the room test was evaluated against a boundary" becomes "iroom = 1 when the room test was evaluated against a boundary". Bold p remains the relative position of Eq. (9), and p the p-value of the tests in Sections 4.1 and 6.1; k remains the sector index.

V9. Wording:
 - Section 6.1: "reported per scenario as counts n/N beside their simulated twins" becomes "reported per scenario as counts of successes over valid runs beside their simulated twins".
 - Section 1.2.3: "derived from AIS traffic data" becomes "derived from automatic identification system (AIS) traffic data".
 - Section 3.4.3: "the RMS cross-track error" becomes "the root-mean-square (RMS) cross-track error".
 - Table 6: "0.1, with RK4 sub-steps of at most 0.05" becomes "0.1, with fourth-order Runge–Kutta (RK4) sub-steps of at most 0.05".
 - "actor–critic" with an en dash becomes "actor-critic" with a hyphen in the text (Sections 1.2.3, 1.3 and 3.1), as in the thesis and the previous study [13]; reference titles keep their published spelling.

V10. Back matter: after the Data Availability Statement and before the References, add two sections in the format of the previous study [13]: "Abbreviations", opening "The following abbreviations are used in this manuscript:", then a borderless two-column list; and "Nomenclature", opening with the sentence given in the source file, then a borderless three-column list (symbol, meaning, where defined). Take both lists, rows and order unchanged, from the sections "# Abbreviations" and "# Nomenclature" of static_dynamic_obstacles/planning/PAPER/PAPER3_NOMENCLATURE.md (symbols there are in LaTeX notation; set them as in the text). Before inserting, check every row against the text: each symbol and abbreviation must appear in the text with the meaning and at the place the row gives. The Nomenclature is the shorter list: it holds the symbols used in more than one place, and a symbol used only within one equation group, algorithm, or table is defined there and has no row. List in the log any row that does not match, any abbreviation of the text that has no row, any symbol used in more than one section that has no row, and any letter that still has two meanings; do not change the lists to resolve them. The section "# Full symbol list" of the same file is not inserted.

Save the result as Paper3_condensed_V_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-13_V.md to the same folder the same way, listing V1–V10 and the results of the V10 check. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_U_tracked.docx`; no tuple in 2.1.1; no bare L, no ρ for the density, no n, τ,
M, F, W, r, k, m or p left in the algorithms and Eqs. (23)–(24) with their old meanings; TCPA,
DCPA, AIS, RMS and RK4 expanded at first use; "actor-critic" with a hyphen in the text only; the two
lists equal the "# Abbreviations" and "# Nomenclature" sections of PAPER3_NOMENCLATURE.md row for row
(52 symbol rows, 25 abbreviations); page count in Word against block U.

### Text of block W (sent 2026-12-15)

Chat: start a new chat named "Paper 3 — block W" in the same project. Attach: `Paper3_condensed_V_tracked.docx` (from the Revision folder). Sync the project first: W12 reads `static_dynamic_obstacles/planning/PAPER/PAPER3_NOMENCLATURE.md`, corrected on 15 December 2026.

```
Block W. Close the points found by the check of block V, so that every row of the Abbreviations and Nomenclature lists matches the text and no letter has two meanings. Work on the attached Paper3_condensed_V_tracked.docx: first accept all tracked changes of block V, then make the changes below as tracked changes dated 15 December 2026, and change nothing else. Section, equation, table and algorithm numbers are those of the accepted block V text; no equation is renumbered. Set every symbol in the typeface the paper uses for its kind, as in block V.

W1. Actions and observations are vectors and are set bold, as a1 and a2 already are after block V and as in the author's thesis: ot, at, aπ, the executed command a of Algorithm 3, and at−1 become bold (subscripts upright, not bold) everywhere they denote the vector: Section 2.1.1 ("π(at|ot)", "the observation ot", "a continuous action at = [aδ, an]"), the left side of Eq. (19), Algorithm 3 (Require, Ensure and Function lines and lines 2–14) and Section 2.3.4, and the where-clause of Eq. (24) and Section 2.3.4 for at−1. The components aδ, an, aδ,t−1 and an,t−1 stay italic. The semi-axis a of Eq. (10) stays italic.

W2. Episode length: T in Eq. (1) becomes Tep (upright subscript), and its where-clause "where T ≤ 180 is the episode length in decision steps" becomes "where Tep ≤ 180 is the episode length in decision steps". T(n) remains the propeller thrust.

W3. Section 2.1.1, after Eq. (2): "Cruise, n = 6 RPM, gives Uref = 0.558 m/s on the nominal model." becomes "The cruise setting nc = 6 RPM gives Uref = 0.558 m/s on the nominal model." The sentence after Eq. (8), "with n the propulsion command of Eq. (2)", becomes "with n the propeller setting, equal to the command nc of Eq. (2)".

W4. Section 2.1.2, before Eq. (3): "With the heading ψ measured from the y axis toward the x axis and the sway velocity v positive to starboard, the kinematics are" becomes "With the position (x, y) in the basin-fixed frame, x to the east and y to the north, the heading ψ measured from the y axis toward the x axis, and the body-fixed velocity ν = [u, v, r]ᵀ of surge u, sway v, positive to starboard, and yaw rate r, the kinematics are". Set ν bold, as in Eq. (4).

W5. LOA in Eqs. (5a) and (18b) is set as italic L with the upright subscript OA, as in Table 1 (block V left the upright letters "LOA").

W6. Section 2.2.3, before Eq. (13): "the encounter engages when" becomes "the encounter engages, with the engagement horizon Teng and the engagement factor κeng, when". After Eq. (15), "where κeng is the engagement factor of Eq. (13), so that ρ rises" becomes "so that ρ rises".

W7. Section 2.2.3: "the heading ψe = ψ̂, the speed ue = û, and the time te are fixed" becomes "the heading ψe, equal to the estimated heading ψ̂, the speed ue, equal to the estimated surge û, and the time te are fixed".

W8. After Eq. (18b): "where the minimum is taken over the braking maneuver and then over the CPA with the own ship stopped, and dsafe is a safety margin." becomes "where the minimum is taken over the braking maneuver and then over the CPA with the own ship stopped, dclr is the clearance the test requires, and dsafe is a safety margin."

W9. After Eq. (20): "where Rmax = 16 m." becomes "where the maximum range Rmax = 16 m."

W10. After Eq. (36c): "where the speed credit is normalized by Δumin = 0.30 Uref = 0.167 m/s, and the heading change counts" becomes "where areq is the action still required and adone the action taken since engagement; the speed credit is normalized by Δumin = 0.30 Uref = 0.167 m/s, and the heading change counts".

W11. Abbreviations and wording:
 - Section 1.3: "line-of-sight guidance with a dynamic-window layer [24]" becomes "line-of-sight guidance with a dynamic-window layer (LOS-DWA) [24]".
 - Section 1.2.1: "constraint programming has verified the COLREG safety of decision logic [33]" becomes "constraint programming has verified the safety of decision logic under the COLREGs [33]". The title of reference 33 keeps "COLREG".
 - Table 9: the column heading "n" becomes "Episodes", and "n: episodes per run; " is deleted from the note.

W12. Back matter: bring the two lists into line with the corrected source file, static_dynamic_obstacles/planning/PAPER/PAPER3_NOMENCLATURE.md (sections "# Abbreviations" and "# Nomenclature"; corrected 15 December 2026), as tracked changes to the rows and the opening sentence only; keep the layout of block V. The changes are: the opening sentence ("..., apart from its value in Table 6, is defined there"); the rows rt, Tep; δc, nc (motor-controller wording moved here); the row n deleted after δc, nc and inserted before LOA, LPP, B, with "Eqs. (5a), (8)"; x, y, ψ; τ; Δθ, Rmax ("Section 2.3.1, Eq. (20)"). The list keeps 52 symbol rows and 25 abbreviations. Then repeat the check of block V: list in the log any row that still does not match the text, any abbreviation of the text that has no row, any symbol used in more than one section (not counting its value in Table 6) that has no row, and any letter that still has two meanings; do not change the lists to resolve them.

Save the result as Paper3_condensed_W_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-15_W.md to the same folder the same way, listing W1–W12, the places changed under W1, and the result of the W12 check. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_V_tracked.docx` (math deletions are not read by the text extractor; check them in
the XML); bold ot, at, aπ, a, at−1 everywhere in the text and Algorithm 3; Tep in Eq. (1); italic
LOA in Eqs. (5a) and (18b); the W3–W11 wording; the lists equal PAPER3_NOMENCLATURE.md row for row
(52 and 25); the W12 check finds nothing new; page count in Word against block V (39).

### Text of block X (sent 2026-12-16)

Chat: start a new chat named "Paper 3 — block X" in the same project. Attach: `Paper3_condensed_W_tracked.docx` (from the Revision folder). Sync the project first: X5 reads `static_dynamic_obstacles/planning/PAPER/PAPER3_NOMENCLATURE.md`, corrected on 16 December 2026.

```
Block X. Close the last points of the symbol check of block W. Work on the attached Paper3_condensed_W_tracked.docx: first accept all tracked changes of block W, then make the changes below as tracked changes dated 16 December 2026, and change nothing else. Numbers are those of the accepted block W text; no equation is renumbered.

X1. Table 6: the notation of "Episode cap" becomes Tep (upright subscript), and the notation of "Cruise propeller setting" becomes nc, as in Eq. (1) and Section 2.1.1.

X2. Table 9 note: "learners as three-seed means." becomes "Learners as three-seed means." (capital L, now that the note opens with it).

X3. Section 1.3: "line-of-sight guidance with a dynamic-window layer (LOS-DWA) [24]" becomes "line-of-sight guidance with a dynamic-window avoidance layer (LOS-DWA) [24]", as in Section 3.3 and the Abbreviations row.

X4. τ defined in words at both uses:
 - After Eq. (15): "and ρpk is its peak since engagement" becomes "and ρpk is its peak over the steps τ since engagement".
 - Before Eq. (18a): "With the target on its constant-velocity track pTS(τ) and the own ship braking along its heading, at pb(τ)," becomes "With τ the time ahead of the present step, the target on its constant-velocity track pTS(τ), and the own ship braking along its heading, at pb(τ),".

X5. Nomenclature row τ: its Meaning becomes "Time: a step since engagement in Eq. (15); time ahead along the braking maneuver in Eq. (18a)", as in the source file. No other row changes.

X6. Typeface of Greek symbols in running text, tables and algorithms: a Greek letter that denotes a scalar quantity is set italic, as in the equations and the Nomenclature (for example σ, ρ, ρpk, α, ψ, ψ̂, ψe, γ, κeng, φ, δ, ξ, ζ, μ, and the policy π); subscripts stay upright, including the π of aπ. Leave upright: Δ as a difference operator (Δt, Δyreq, Δθ keep an upright Δ with an italic letter after it), units and the degree sign, and Greek letters inside reference titles. Bold vectors (ν) stay bold. Make each change a tracked formatting change on the letter only, and list in the log the number changed per section.

Save the result as Paper3_condensed_X_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-16_X.md to the same folder the same way, listing X1–X6 and anything found that was left unchanged. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_W_tracked.docx`; Tep and nc in Table 6; the X2–X5 wording; X6 formatting only
(no text change), no Greek in reference titles touched; page count in Word against block W (39).

### Text of block Y (sent 2026-12-23)

Chat: start a new chat named "Paper 3 — block Y" in the same project. Attach: `Paper3_condensed_X_tracked.docx` (from the Revision folder).

```
Block Y. Reduce the claims on head-on, crossing and narrow-channel behavior, and the results statements, to what the evidence supports. Work on the attached Paper3_condensed_X_tracked.docx: first accept all tracked changes of block X, then make the changes below as tracked changes dated 23 December 2026, and change nothing else. Numbers are those of the accepted block X text; no equation, table or reference is renumbered. Keep the tone of the previous study [13]: measured claims, no promotional words.

Y1. Section 1.3, contribution 1: "the classifier supplies the encounter class and the policy learns the response, and reward shaping is not treated as a safety guarantee." becomes "the encounter module supplies the class, the required turn sense, and the feasibility tests, the policy learns how and when to act on them together with path following and obstacle avoidance, and reward shaping is not treated as a safety guarantee."

Y2. Section 1.3, contribution 2: "and reference widths state in ship breadths where each open-water maneuver stops fitting, without inferring legal precedence from width." becomes "and reference widths state in ship breadths where each open-water maneuver stops fitting, as design reasoning rather than a tested prediction and without inferring legal precedence from width."

Y3. Crossing convention, stated as an operating convention:
 - Section 2.2.1: "the own ship is far below that length, and this is the basis of the crossing convention of Section 2.2.3." becomes "the own ship is far below that length. The crossing convention of Section 2.2.3 extends this duty, as an operating convention of the survey vessel, to every crossing target, including small vessels that Rule 9(b) does not protect."
 - Section 2.2.3: "Under an adopted narrow-channel convention, the own ship gives way to a crossing target from either side, passing astern of it, because it should not impede a vessel that can navigate safely only within the channel; under the open-water roles, it would stand on for a target from port." becomes "Under this operating convention, the own ship gives way to a crossing target from either side, passing astern of it, in the basin as in channels; under the open-water roles, it would stand on for a target from port."

Y4. Head-on in a narrow channel:
 - Section 2.2.4, before Table 3: "in a narrow channel, vessels that keep to their starboard sides pass head-on port to port without altering course" becomes "in a narrow channel, vessels that keep to their starboard sides pass head-on port to port with little or no alteration".
 - Table 3, Head-on, Narrow channel: "Hold the starboard side; keeping to it satisfies the head-on rule without alteration" becomes "Keep to the starboard side and pass port to port, altering to starboard where the room allows".

Y5. Section 3.4.1: "The test set has 1,000 held-out episodes and is run once per policy;" becomes "The test set has 1,000 episodes from seed ranges disjoint from those of training and validation and is run once per final policy;".

Y6. Section 4.1, channel widths: "In the decoupled episodes, success in basin and channel encounters differs by at most 0.03 for every method except the encounter-specific VO (0.800 in the basin and 0.729 in channels);" becomes "In the decoupled episodes, whose channels are 6.9–10.6 m wide on average, success in basin and channel encounters differs by at most 0.03 for the three-seed means of the learners and for LOS-DWA, but not for the encounter-specific VO (0.800 in the basin and 0.729 in channels);".

Y7. Section 4.1, after "The deployed policy also collides with the target less often, enters its domain less often, and keeps a larger clearance." insert "The three-seed SAC mean, 0.846, also exceeds the success of both comparators (Table 8), so the comparison does not rest on the deployed seed."

Y8. Section 4.1: "The gap lies in the target collisions and the ship-domain intrusions, which roughly double from the off-policy to the on-policy learners," becomes "The gap lies in the target collisions, which more than double from the off-policy to the on-policy learners, and the ship-domain intrusions, which roughly double,".

Y9. Section 6.1:
 - "The deployed policy completes the task with encounter-consistent behavior in most test episodes; its limit lies where the encounter and the static obstacles meet." becomes "The deployed policy completes most test episodes; its limit lies where the encounter and the static obstacles meet."
 - "In the decoupled episodes, basin and channel encounters differ in success by at most 0.03 for the learned policies (Section 4.1), so the channel itself is not the difficulty." becomes "In the decoupled episodes, basin and channel encounters differ in success by at most 0.03 for the learned policies (Section 4.1), so channels of the tested widths, 6.9–10.6 m on average, add no difficulty over the basin; narrower channels were not tested (Section 6.2)."
 - "When the panels take the room an avoiding turn needs, the vessel's slow yaw response and long stopping distance leave few feasible maneuvers." becomes "When the panels take the room an avoiding turn needs, the vessel's slow yaw response and long stopping distance leave few feasible maneuvers, which the policy finds less often than in the decoupled episodes."
 - "The runtime safety layer lowers own-vessel collisions from 135 to 70 while goals stay at 865–868 (Table 10), removing about half of the collisions without the policy's success depending on it." becomes "The runtime safety layer lowers own-vessel collisions from 135 to 70 while goals stay at 865–868 (Table 10), with 52 episodes ending stopped and 9 target strikes on the stopped own ship."

Y10. Section 6.2, second paragraph:
 - "The deployed learner family was chosen on the test set, so its test-set figures include that choice; the field trials are the independent evaluation of the deployed policy." becomes "The deployed learner family was chosen on the test set, so its test-set figures include that choice, and earlier versions of the set were evaluated while the formulation and the runtime safety layer were developed; the field trials are the independent evaluation of the deployed policy."
 - After "behavior against such targets and in channels therefore rests on simulation alone." insert "In coupled layouts, a single speed change of the target lowers the deployed policy's success from 0.808 to 0.620, against little change for the classical comparators (Table 9), although such changes occur in training."

Y11. Table 1: "Rudder rate limit (effectively non-binding)" becomes "Rudder rate limit (fitted; effectively non-binding)". The value is unchanged; the 20°/s limit of the bridge is already stated in Section 2.1.2.

Y12. Section 3.4.1, feasibility check: "some maneuver of a library of up to 574 within the policy's action space" becomes "some maneuver of a library of 82 within the policy's action space", and "started once the onboard perception first tracks the target, about 2 s into the episode," becomes "started at one of several times from when the onboard perception first tracks the target, about 2 s into the episode,", and "between −70° and +70° or a throttle command between −1 and +1" becomes "between −70° and +70° and a throttle command between −1 and +1". The rest of the sentence is unchanged.

Save the result as Paper3_condensed_Y_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-23_Y.md to the same folder the same way, listing Y1–Y12. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_X_tracked.docx`; each Y1–Y12 wording found once in the accepted text; no
"encounter-consistent behavior in most", "the channel itself is not the difficulty", "held-out
episodes", "removing about half", "without alteration", "narrow-channel convention" or "574" left; page
count in Word against block X (39).

### Text of block Z (sent 2026-12-23)

Chat: start a new chat named "Paper 3 — block Z" in the same project. Attach: `Paper3_condensed_Y_tracked.docx` (from the Revision folder).

```
Block Z. Close the points left open by block Y: one name for the crossing convention, one description of the test set, one source for the supplied rule regime, the citation of [66], and one missing fact about recurrent PPO. Work on the attached Paper3_condensed_Y_tracked.docx: first accept all tracked changes of block Y, then make the changes below as tracked changes dated 24 December 2026, and change nothing else. Numbers are those of the accepted block Y text; no equation, table or reference is renumbered.

Z1. Test set, no longer called held-out:
 - Section 1.2.3: "checkpoint selection is separated from held-out evaluation" becomes "checkpoint selection is separated from the test-set evaluation".
 - Section 1.3, contribution 3: "is benchmarked on a held-out test set against" becomes "is benchmarked on a test set of 1,000 episodes against".
 - Section 6.3: "a second held-out set for choosing" becomes "a separate set for choosing".

Z2. Section 1.3, first central question: "completes the navigation task with encounter-consistent behavior, including in channels" becomes "completes the navigation task and how it behaves in each type of encounter, including in channels".

Z3. Section 2.1.2: "The dynamics are randomized in every training episode [66], which has improved the transfer of learned path following to a model-scale vessel [60]:" becomes "The dynamics are randomized in every training episode, a use of domain randomization [66] that has improved the transfer of learned path following to a model-scale vessel [60]:".

Z4. One name for the convention:
 - Section 2.2.3: "Under this operating convention, the own ship" becomes "Under the operating convention of Section 2.2.1, the own ship".
 - Section 3.3: "follows its narrow-channel convention:" becomes "follows the same operating convention:".
 - Section 6.2: "the effect of the narrow-channel convention is not measured" becomes "the effect of the operating convention is not measured".

Z5. Section 3.1: "gated by the presence bit" becomes "its inputs and output multiplied by the presence bit".

Z6. Number of test runs:
 - Section 3.4.1: "and is run once per final policy;" becomes "and is run once per tested checkpoint or comparator;".
 - Table 7, both test-set rows: "Headline evaluation, once per policy" becomes "Headline evaluation, once per tested checkpoint or comparator".

Z7. Channel widths:
 - Section 4.1: "whose channels are 6.9–10.6 m wide on average," becomes "whose channels have mean widths of 6.9–10.6 m,".
 - Section 6.1: "for the learned policies (Section 4.1), so channels of the tested widths, 6.9–10.6 m on average, add" becomes "for the three-seed means of the learners (Section 4.1), so channels of the tested mean widths, 6.9–10.6 m, add".
 - Section 6.2: "Channel width was not varied, so" becomes "Channel width was not varied systematically, so".

Z8. Section 4.1, after "whereas the obstacle collisions are similar for all four (0.065–0.082)." insert "One recurrent PPO seed, 0.638, lies well below the other two: the Kullback–Leibler limit stopped most of its updates at the first epoch between about 0.8 and 2.3 × 10⁶ steps. No fault was found in the run, so it is reported with the others."

Z9. Section 6.2: "the classifier supplies the rule regime" becomes "the encounter module supplies the rule regime".

Z10. Formatting only: set the scalar estimates û, v̂, r̂ and êy italic where they are still upright in the text, as ψ̂ already is: û in Section 2.2.3 ("equal to the estimated surge û"), û in the sentence after Eq. (16) ("s0 + max(TCPA, 0) û"), and û, v̂, r̂ (twice) and êy in the sentence after Eq. (22). Subscripts keep their typeface, and the bold vectors (position and velocity estimates) are not changed.

Save the result as Paper3_condensed_Z_tracked.docx in the Revision folder (PhD/3 Second Journal Paper - Dynamic Obstacle/Revision) with the device file-transfer tool; if that tool cannot write there, offer it as a download. Write the log PAPER3_REVISION_LOG_2026-12-24_Z.md to the same folder the same way, listing Z1–Z10. The additional file is not changed.
```

Checks on return: rejecting the new changes gives back the accepted view of
`Paper3_condensed_Y_tracked.docx`; each Z1–Z9 wording found in the accepted text; no
"encounter-consistent", "held-out test set", "narrow-channel convention", "final policy" or "once
per policy" left; Z10 changes formatting only; page count in Word against block Y (39).
