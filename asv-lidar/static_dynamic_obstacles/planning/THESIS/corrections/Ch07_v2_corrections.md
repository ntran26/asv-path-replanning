# Chapter 7 draft v2: corrections and restructuring (2026-12-11)

Checked: `D\Ch07_deployment-bridge_v2.md` (introduction, Sections 7.1-7.8, summary), against:
- the condensed bridge record;
- `field_deployment/DYNAMIC/README_P3_BRIDGE.md`;
- the bridge code (`p3_bridge.py`, `src/stopping.py`);
- `THESIS_FACTS.md`.

Corrections are numbered AP1-AP4.

**Why v2 needs restructuring.** Draft v2 was written to the first instruction of
`Ch07_v1_corrections.md`, before the user's decision of 2026-12-11 that merged the bridge into
the field chapter. That instruction asked for a complete bridge chapter. The bridge is now
Section 7.1 of Chapter 7, "Field validation and simulation-to-field transfer"
(`Ch07_BRIEF.md`, re-issued 2026-12-11). AP4 restructures v2 into that section.

**Second merge, same day.** The runtime safety layer then moved into Chapter 5 as Section 5.9
(`Ch05_v5_corrections.md`). The field chapter is therefore Chapter 6 and the bridge Section 6.1.
The numbers below were updated for it, but draft v3 had already been saved (09:52) from the
earlier form of this file. It is `D\Ch07_field-validation_v3.md`, with Chapter 7, Section 7.1,
subsections 7.1.1-7.1.7, Figure 7.1 and Tables 7.1-7.3. The renumbering to Chapter 6 is made at
the check of v3 (`Ch07_v3_corrections.md`), and v4 is saved as `Ch06_field-validation_v4.md`.

## What checked out

- AO1-AO4 are applied as written.
- Every figure in the new Sections 7.5-7.8 and Tables 7.2-7.3 matches the record (sections
  5-8). This includes:
  - the shadow, worker and active modes;
  - the stopping-profile table (about 0.55 s per value; 203 ms against 51 ms on the lab laptop);
  - the five log files;
  - the 53,058 LiDAR lines;
  - the parity runs on three computers and two Python versions;
  - the July, February and relay replays;
  - the lab runs R2 and C6;
  - the three run-time rows;
  - the loopback figures (86, 92 and 51 ms; 2.06 s);
  - the phantom-track and telemetry-resolution figures.
- The safety layer is described as the safety-layer chapter, now Section 5.9, describes it: no version labels, shadow mode on the
  water, and the operator's override as the physical safety.
- Run-time figures name their computer throughout.
- The July speed is compared with the cruise reference of 0.558 m/s, not with a policy speed.
  This is correct (`THESIS_FACTS.md` §2).

## Corrections

**AP1. The stopping-profile table, "both modes" (resolves the note).** The two modes are the two
stops of the slowdown test:
- `latch`, full astern;
- `coast`, the policy's slowdown setting.

Sources: `p3_bridge.py`, `build_stopping_table`, which loops over `("latch", "coast")`, and
`src/stopping.py`, `_profile`.

Replace:
> a table of the function's own results for 0–300 cm/s in both modes

With:
> a table of the function's own results for 0–300 cm/s, for both stops of the slowdown test, full astern and coasting (Eq. 5.10)

In the facts list, replace "in both modes" with "in both modes, full astern (`latch`) and
coasting (`coast`): `p3_bridge.py` (`build_stopping_table`); `src/stopping.py` (`_profile`)".

**AP2. "32 of 49 decisions over 0.5 s" (resolves the note).** The bridge README gives the same
sentence (`README_P3_BRIDGE.md`, "Stopping-profile table"). It follows the statement that each
new surge value costs about 0.55 s. Read it as decisions held beyond the 0.5 s interval by the
cold cache.

Replace:
> new values are frequent: on the July logs this held 32 of 49 decisions over 0.5 s.

With:
> new values are frequent: on the July logs, the cold cache held 32 of 49 decisions beyond 0.5 s.

Add `README_P3_BRIDGE.md` ("Stopping-profile table") as the source in the facts list.

**AP3. Telemetry resolution, 0.53 (resolves the [CHECK]).** The bridge README's issue table
gives the same wording: "on average by 0.11-0.16 (ego), 0.03-0.09 (path), up to 0.40 (target) and
0.53 (context)". "Up to" governs both of the last two figures. The text stands.
- In the facts list, delete "[CHECK: whether 0.53 is a mean or a maximum]" and add the source
  `README_P3_BRIDGE.md` (open-issues table, "Telemetry resolution").
- The item itself moves out of Section 6.1 under AP4.

**AP4. Restructure into Section 6.1 of the field chapter.**

1. **Title and header.**
   - The chapter title becomes "# Chapter 6. Field validation and simulation-to-field
     transfer".
   - Below it, the header: "Draft v3, 11 December 2026: Section 6.1 (the deployment bridge);
     the chapter introduction, Sections 6.2 onward and the summary follow after the trials.
     Corrections applied: `Ch07_v1_corrections.md` (AO1-AO4) and `Ch07_v2_corrections.md`
     (AP1-AP4)."
2. **Structure.**

   | v2 | v3 | Budget (words) |
   |---|---|---|
   | Introduction | 6.1, opening paragraph | 150 |
   | 7.1 The system and the link | 6.1.1 | 600 |
   | 7.2 The observation adapter | 6.1.2 | 450 |
   | 7.3 Pose, ego motion and stale frames | 6.1.3 | 750 |
   | 7.4 Command mapping and stops | 6.1.4 | 450 |
   | 7.5 The safety layer on the bridge | 6.1.5 | 500 |
   | 7.6 Logging on one clock, and offline replay | 6.1.6 | 300 |
   | 7.7 Verification on the bench and in the lab | 6.1.7 | 800 |
   | 7.8 Open before the trials | out of 6.1 (step 6) | — |
   | Chapter summary | out (step 7) | — |
   | **Section 6.1** | | **4,000** |

   Headings: "## 6.1 The deployment bridge", then "### 6.1.1 The system and the link" and so
   on. Figure 7.1 becomes Figure 6.1, and Tables 7.1-7.3 become Tables 6.1-6.3.
3. **The opening paragraph of 6.1 (150 words)** is drawn from the v2 introduction. It covers:
   - the problem: the policy runs with no change to its observation, network or command
     mapping;
   - the approach: the simulator's own code on measured data, so that a difference between a
     field observation and its simulated counterpart can come only from the data;
   - the order of the subsections.

   The research question, contribution and source sentences go to the chapter introduction,
   drafted after the trials.
4. **Condense from 4,685 words of text to 3,850, plus the 150-word opening.** Cut descriptive
   detail first; keep every figure that a later chapter or table relies on.
   - **6.1.1:** shorten the overload signs and the relay's listener arrangements. Keep:
     - the link formats;
     - the stream's 2 Hz rate and 15-30 % loss;
     - the relay's rates;
     - the 0.4 s rule and the 0.49/0.59 s intervals;
     - the hash check.
   - **6.1.3:** shorten the pose-source and February paragraphs, to their figures. Keep:
     - the pose layouts and why the November layout was adopted;
     - the LiDAR at 0.63 m facing aft;
     - the July staleness (AO1);
     - the 0.5 s ego window;
     - the frame options;
     - the heading creep.
   - **6.1.4:** keep Table 6.1 (v2's Table 7.1) and the rudder check. Keep the open items (astern, override,
     loss of commands) as one sentence pointing to the gate before the trials later in this
     chapter.
   - **6.1.5:** apply AP1-AP2.
   - **6.1.6:** the five files as one list sentence; the unknown-line-type paragraph to two
     sentences.
   - **6.1.7:** the parity paragraph to the facts that Table 7.2 does not hold: what was
     compared, the lab laptop's 10⁻⁹ difference and its cause, and what parity does not cover.
     Shorten the other paragraphs where Table 7.2 or Table 7.3 holds the figures.
5. **Cross-references inside the section.**
   - "Section 7.x" becomes "Section 6.1.x".
   - "Section 7.8" becomes "the gate before the trials, later in this chapter".
   - "Chapter 8", for the field results and the gap, becomes "later in this chapter".
   - "Chapter 6", the safety layer, becomes "Section 5.9". Its sections map as follows:
     - 6.1 → 5.9.1;
     - 6.2-6.3 → 5.9.2;
     - 6.4 → 5.9.3;
     - 6.5 → 5.9.4;
     - 6.6 → 5.9.5.
   - References to Chapters 3-5 are unchanged.
   - **6.1.5** now carries the vessel side of the old Chapter 6 Section 6.6. Check that it
     states the consequence once: the layer's run time exceeds the decision interval on the
     shore computers (Section 6.1.7), so it runs in shadow mode, and the operator's override is
     the physical safety.
6. **The v2 Section 7.8** is not part of Section 6.1. Move its seven items, with their facts
   list and AP3 applied, to the end of the file under "## Held for the gate before the trials
   (not part of Section 6.1)". They are drafted into the protocol section after the trials,
   when their outcomes are known.
7. **The v2 chapter summary** is dropped. The chapter summary is drafted after the trials.
8. **Notes for the candidate.**
   - Delete the notes on "both modes", "32 of 49" and the 0.53 figure: resolved by AP1-AP3.
   - Delete the Chapter 6 note: the merge of the safety layer into Chapter 5 handles it
     (`Ch05_v5_corrections.md` AQ8).
   - Keep the notes on the aft mask, the software references, the July speed, Paper 3
     Section 5.1 and Figure 6.1.
   - Update the word counts.

## Not changed

- **The budget for Section 6.1 is 4,000 words**, against 3,000 in the brief of the same morning.
  The plan keeps the bridge among the parts where the thesis goes deeper than the paper
  (`THESIS_PLAN.md` section 1, item 4). A 3,000-word section would cut that depth by 35 %.
  - The brief and the plan are updated: the field chapter, now Chapter 6, is 11,500 words, of which Section 6.1 is
    4,000.
- **"So that the vessel's side needed no change" (6.1.1):** kept as a reading.

## Instruction

Apply AP1-AP4 to `D\Ch07_deployment-bridge_v2.md` and save as
`D\Ch06_field-validation_v3.md`. Keep a "Facts used" list and a word count for each subsection.
