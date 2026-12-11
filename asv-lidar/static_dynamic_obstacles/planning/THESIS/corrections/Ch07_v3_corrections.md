# Field chapter draft v3: corrections and renumbering to Chapter 6 (2026-12-11)

Checked: `D\Ch07_field-validation_v3.md` (Section 7.1 and the held items), against draft v2,
`Ch07_v2_corrections.md` (AP1-AP4) and the bridge record.

Corrections are numbered AR1-AR3.

**Why it is renumbered.** Draft v3 was saved before the second merge of 2026-12-11. That merge
moved the runtime safety layer into Chapter 5 as Section 5.9, so the field chapter is now
Chapter 6 and the bridge Section 6.1 (`Renumbering_2026-12-11.md`; `Ch07_BRIEF.md`, which keeps
its file name).

## What checked out

- AP1-AP4 are applied as written.
- **AP1-AP3 are in the text:**
  - the stopping table for full astern and coasting;
  - the cold cache holding 32 of 49 decisions beyond 0.5 s;
  - "up to" for the 0.53 figure.
- **The structure is as asked:**
  - the opening paragraph and subsections 7.1.1-7.1.7;
  - no chapter introduction or summary;
  - the gate items held at the end of the file.
- **Within budget:** Section 7.1 is 3,743 of 4,000 words.
- **The condensation kept every figure that a later section or table relies on.** The parity
  details, the replay counts, the relay counts and the lab latencies now sit in Tables 7.2 and
  7.3, and the text points to them.
- **Every run-time figure names its computer.**
- **The vessel side of the old Chapter 6 Section 6.6 is covered by 7.1.5 and 7.1.7.** The layer's
  run time exceeds the decision interval on every computer tested, so it runs in shadow mode,
  and the operator's override is the physical safety. Nothing needs adding.
- **The held items are eight, as the draft says.** The "seven" in AP4 step 6 was a miscount in
  the corrections file.

## Corrections

**AR1. Renumber to Chapter 6.**

- **Titles and headings:**
  - "# Chapter 7. Field validation and simulation-to-field transfer" → "# Chapter 6. Field
    validation and simulation-to-field transfer";
  - "## 7.1 The deployment bridge" → "## 6.1 The deployment bridge";
  - "### 7.1.x" → "### 6.1.x" (x = 1-7).
- **In the text, the tables and the held items:**
  - "Section 7.1.x" → "Section 6.1.x"; "Sections 7.1.2–7.1.4" → "Sections 6.1.2–6.1.4";
  - Figure 7.1 → Figure 6.1;
  - Tables 7.1, 7.2, 7.3 → Tables 6.1, 6.2, 6.3;
  - "(not part of Section 7.1)" → "(not part of Section 6.1)".
- **The safety layer, now Section 5.9 (subsection 7.1.5):**
  - "The runtime safety layer of Chapter 6 runs on the bridge with the settings reported there"
    → "The runtime safety layer of Section 5.9 runs on the bridge with the settings reported
    there";
  - "in the order of the simulator's step (Section 6.1)" → "(Section 5.9.1)";
  - "as an active stop would be (Section 6.4)" → "(Section 5.9.3)";
  - "the layer sits between the policy and the command, as in Section 6.1" → "as in Section
    5.9.1".
- **Facts lists:**
  - "(Section 7.1.x)" and "(7.1.x)" → "(6.1.x)";
  - "`THESIS_PLAN.md` §3 (Chapter 7)" → "(Chapter 6)";
  - "Position in the step: Chapter 6 draft v3 Section 6.1" → "Position in the step: Chapter 6
    draft v3 Section 6.1, now Section 5.9.1 (`Ch05_v5_corrections.md`)".
- **Unchanged:** references to Chapters 3, 4 and 5 and to Sections 3.x, 4.x and 5.x (5.2-5.5,
  5.4, Eq. 5.10), and "P3 rev09Dec Section 5.1", which is Paper 3's numbering.

**AR2. Facts list of 7.1.5 (old wording).**

Replace:
> on the July logs this held 32 of 49 decisions over 0.5 s

With:
> on the July logs the cold cache held 32 of 49 decisions beyond 0.5 s (reading of `Ch07_v2_corrections.md` AP2)

This matches the text.

**AR3. The held items' heading note.** Replace "(eight bullets, all moved; AP4 step 6 speaks of
seven)" with "(all eight)".

## Not changed

- **7.1.7 is 618 of 800 words,** because Tables 7.2 and 7.3 carry its figures. It is not
  lengthened.
- **"Every branch of the observation is computed at the estimated pose" (7.1.3).** The range
  sectors are gated against the map at that pose, so the statement holds for the range branch
  too.
- **The notes for the candidate stand:**
  - the Chapter 3 pose source;
  - the aft mask;
  - the software references;
  - the July speed;
  - Paper 3 Section 5.1;
  - Figure 6.1, after AR1.

## Instruction

Apply AR1-AR3 and save as `D\Ch06_field-validation_v4.md`.
- Header: "Draft v4, 11 December 2026: Section 6.1 (the deployment bridge); the chapter
  introduction, Sections 6.2 onward and the summary follow after the trials."
- Corrections applied: `Ch07_v1_corrections.md` (AO1-AO4), `Ch07_v2_corrections.md` (AP1-AP4)
  and `Ch07_v3_corrections.md` (AR1-AR3, renumbering to Chapter 6).
- In the sources sentence, after "Chapter 6 draft v3", add "(now Section 5.9)".
- No other text changes.
