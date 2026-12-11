# Chapter 5 draft v5: the runtime safety layer merged in as Section 5.9 (2026-12-11)

**Decision (user, 2026-12-11).** The runtime safety layer is no longer a chapter of its own. It
becomes Section 5.9 of Chapter 5, directly after the failure analysis, so that the failures
lead into it. The thesis has seven chapters:

| Old | New |
|---|---|
| Chapter 6, Runtime safety layer | Section 5.9 of Chapter 5 |
| Chapter 7, Field validation (with the bridge as Section 7.1) | Chapter 6 (the bridge is Section 6.1) |
| Chapter 8, Discussion and conclusions | Chapter 7 |

**Chat:** a new Claude desktop chat, `Ch05 COLREGs-aware encounters (2)`. The first Chapter 5
chat has done its drafting groups and four revisions, and this round joins a second chapter.

**Files to read, in this order:**
1. `D\Ch05_colregs-encounters_v5.md`: the chapter as it stands.
2. `D\Ch06_runtime-safety-layer_v3.md`: the source of Section 5.9. Its text and facts lists
   were checked through three rounds (`Ch06_v1_corrections.md`, `Ch06_v2_corrections.md`).
   Take its figures as they stand.
3. `P\THESIS\briefs\Ch06_sources\Ch06_safety_record.md`, and
   `P\THESIS\briefs\Ch06_sources\P3_revR_safety_2.3.4_4.4.md`: for any fact the condensation
   needs to recheck.
4. `P\THESIS\briefs\Ch05_BRIEF.md` and `P\THESIS\briefs\Ch06_BRIEF.md`. Section 2 of the
   Chapter 6 brief holds the rules for the safety layer, which still apply to Section 5.9.
5. `P\THESIS\THESIS_FACTS.md` sections 5 and 9.

Corrections are numbered AQ1-AQ8.

## AQ1. Structure and budgets

| v5 / Ch06 v3 | v6 | Budget (words) |
|---|---|---|
| Introduction | Introduction, with RQ3 and C4 added (AQ3) | 450 |
| 5.1-5.8 | 5.1-5.8, unchanged apart from AQ4 and AQ6 | as v5 (7,706) |
| Ch06 6.1 Requirements and position, and the Ch06 introduction | 5.9 opening paragraph and 5.9.1 Purpose and position | 100 + 400 |
| Ch06 6.2 The layer's own perception, and 6.3 The predictive filter | 5.9.2 Perception and the predictive filter | 900 |
| Ch06 6.4 The permanent emergency stop | 5.9.3 The permanent emergency stop | 450 |
| Ch06 6.5 Evaluation protocol and results | 5.9.4 Evaluation and results | 650 |
| Ch06 6.6, "What can be claimed", "Why collisions remain", "Conventions" | 5.9.5 What the layer does not claim | 200 |
| Ch06 6.6, "Run time" | Not in Chapter 5 (AQ2, 5.9.1) | — |
| 5.9 Development record | 5.10 Development record, unchanged | as v5 (509) |
| Chapter summary | Chapter summary (AQ5) | 250 |
| **Chapter** | | **about 11,600; budget 12,000** |

- Sections 5.1-5.8 are not shortened: the chapter stays under 12,000 words without it.
- The whole saving is in the safety layer, from 4,405 words of text in Ch06 v3 to 2,700. The
  parameters and two of its explanations move to Appendix F (AQ2).

## AQ2. Section 5.9, "Runtime safety layer"

Condense Ch06 v3 subsection by subsection. Keep every number, as Ch06 v3 states it, that
5.9.4 or a later chapter relies on.

The Chapter 6 rules still apply:
- One layer is reported, with no earlier versions, other configurations, design history or
  version labels.
- The layer reduces own-vessel collisions. It is never credited to the policy and never said
  to raise success or guarantee safety.
- Target strikes on the stopped own vessel are reported apart.
- On the water the layer runs in shadow mode only.

**Opening paragraph (100 words).** The failures of Section 5.8 lead to the layer: Rule 8(e)
asks for taking all way off when needed, and the policy cannot reverse (Section 5.1). Then the
order of the subsections.

**5.9.1 Purpose and position (400).** From Ch06 v3, the introduction and Section 6.1:
- Rule 8(e) in two layers;
- the objective (fewer own-vessel collisions; success need not rise; strikes on the stopped
  own vessel reported apart);
- the position between the policy and the actuators, with Figure 5.5;
- when the layer is on, and that it is never credited to the policy;
- the brake-to-zero conversion;
- one sentence on the vessel: the layer runs there in shadow mode, because its run time exceeds
  the decision interval on the shore computers (Section 6.1.5).

The run-time figures themselves are not in Chapter 5. They are in the bridge section,
Section 6.1.7 (Table 6.3, per computer), which already reports them.

**5.9.2 Perception and the predictive filter (900).** Condense Ch06 v3 Sections 6.2 and 6.3:
- the layer's own perception and why it needs geometry, not the observation;
- the hazards in reach;
- the plan bank, the rollouts, the pass test and margins, the choice rule and hull completion;
- Algorithm 5.2, Ch06 v3's Algorithm 6.1 renumbered, unchanged.

Move Table 6.1 (parameters) to the Appendix F material at the end of the file (step below),
as Table F.1, and point to it once.

**5.9.3 The permanent emergency stop (450).** From Ch06 v3 Section 6.4:
- when the stop is tested;
- the trigger W = 2.5 s;
- full astern with the rudder centred;
- the commitment and its consequence for the leg.

The two reverse-thrust models and the stopping profiles go to the Appendix F material. Keep
one sentence each in the text:
- reverse thrust was not identified, so the stop is tested under a weak and a strong model;
- the full-astern stop is the braking profile assumed by S_stop (Section 5.4).

**5.9.4 Evaluation and results (650).** From Ch06 v3 Section 6.5:
- what counts against the layer and what is reported apart;
- the paired comparison on the test set, layer off against on, with Table 5.5 (Ch06 v3's
  Table 6.2 renumbered, unchanged);
- the validation-set result, as in Ch06 v3;
- Figure 5.6, Ch06 v3's Figure 6.2 renumbered.

The figures stay as Ch06 v3 states them:
- test set, own-vessel collisions 135 → 70;
- goals 865 → 868;
- 52 stops;
- the validation-set figures.

**5.9.5 What the layer does not claim (200).** Condense Ch06 v3 Section 6.6 to:
- no guarantee, and the conditions a guarantee would need, with the four citations kept;
- the causes of the remaining collisions, in one sentence;
- the information trade-off, in one sentence;
- the braking convention, and the test set used during development.

**Appendix F material.** At the end of the file, under "## Held for Appendix F (not part of
Chapter 5)", place:
- Table F.1, the layer's parameters (Ch06 v3 Table 6.1, unchanged);
- the paragraph on the two reverse-thrust models;
- the paragraph on the stopping profiles and the precomputed table;
- their facts lists.

## AQ3. Introduction

- Add the third research question (RQ3): what an engineered runtime safety layer adds to the
  learned policy, and at what cost. Add the fourth contribution (C4): the predictive filter
  with a permanent emergency stop, which reduces own-vessel collisions and is evaluated apart
  from the policy.
- Add Paper 3 Sections 2.3.4 and 4.4 to the sources sentence.

Replace:
> The runtime safety layer is off in every result of this chapter; Chapter 6 describes and evaluates it.

With:
> The runtime safety layer is off in every result of Sections 5.7 and 5.8; Section 5.9 describes it and evaluates it apart from the policy.

Add the new subsection to the order of the chapter if the introduction lists it.

## AQ4. Cross-references in Sections 5.1-5.8 and 5.10

Section numbers of v5:
- 5.1, line 33: "the runtime safety layer of Chapter 6" → "the runtime safety layer of Section
  5.9".
- 5.1, line 42: "(Chapter 9)" → "(Chapter 7)".
- 5.4, line 241: "the runtime safety layer (Chapter 6)" → "the runtime safety layer (Section
  5.9.3)".
- 5.5, line 276: "(Chapter 7)" → "(Section 6.1)".
- 5.5, line 303: "the runtime safety layer (Chapter 6)" → "the runtime safety layer (Section
  5.9)".
- 5.7, line 429:
  - "Chapter 6 reports the layer" → "Section 5.9 reports the layer";
  - "the field trials of Chapter 8" → "the field trials of Chapter 6".
- 5.7, line 478: "Chapter 9 discusses" → "Chapter 7 discusses".
- 5.8, line 556: replace "Chapter 6 reports which of these collisions the runtime safety layer
  removes; Chapter 9 returns to the limits." with:
  > Section 5.9 reports which of these collisions the runtime safety layer removes; Chapter 7 returns to the limits.
- Facts lists: "Chapter 6" (the thesis chapter) → "Section 5.9"; "Chapter 9" → "Chapter 7".
- Leave "P3 rev. R Section 6.x" as it is. Those are Paper 3's sections.

## AQ5. Summary and the development record

- The development record (v5 Section 5.9) becomes Section 5.10 without change.
- The summary (250 words) adds one sentence on the layer: it reduces own-vessel collisions on
  the test set from 135 to 70, is not credited to the policy, and is no guarantee. Its last
  sentence leads to Chapter 6, where the deployed policy goes to the vessel.
- Replace "Chapter 6 adds the runtime safety layer, which acts on such failures, and evaluates
  it apart from the policy." accordingly.

## AQ6. Citation key inside a marker (Section 5.2, line 93)

The [NEW REF] on the ship-domain review holds the key `{Szlapczynski, 2017}` in braces. EndNote
would read it as a citation. Inside the marker, write it as "the entry Szlapczynski 2017",
without braces. The check of its support for compressed domains is still open; the Referencing
manager has asked for its full text.

## AQ7. Numbering inside the merged text

| Ch06 v3 | v6 |
|---|---|
| Figure 6.1 | Figure 5.5 |
| Figure 6.2 | Figure 5.6 |
| Algorithm 6.1 | Algorithm 5.2 |
| Table 6.1 | Table F.1 (Appendix F material) |
| Table 6.2 | Table 5.5 |
| Section 6.1 | Section 5.9.1 |
| Sections 6.2-6.3 | Section 5.9.2 |
| Section 6.4 | Section 5.9.3 |
| Section 6.5 | Section 5.9.4 |
| Section 6.6 | Section 5.9.5, or Section 6.1 for the vessel |
| Chapter 7 (the bridge) | Section 6.1 |
| Chapter 8 (the trials) | Chapter 6 |

## AQ8. Items carried from the Chapter 6 rounds

- `{Chen, 2021}` and `{Ames, 2017}` are in `REFERENCES.md`. Cite them by key; do not call them
  NEW REFs in a facts list.
- [NEW REF: Wabersich, 2021] and [NEW REF: Bastani, 2021] stay as markers. The Referencing
  manager has asked for their full texts.
- Ch06 v3's run-time sentence set the development laptop's command path (0.04 s) beside the
  personal laptop's layer figure (0.89 s). It leaves Chapter 5 under AQ2. Section 6.1.7 gives
  every figure per computer.

## Not changed

- Sections 5.1-5.8 and the development record keep their v5 text, apart from AQ4 and AQ6.
- The open items of v5 (McNemar's full text, the ship-domain review, Paper 3's final text) stay
  open.

## Instruction

Apply AQ1-AQ8 and save as `D\Ch05_colregs-encounters_v6.md`.
- Header: "Draft v6, 11 December 2026: Chapter 5 with the runtime safety layer as Section 5.9
  (merged from Chapter 6 draft v3). Corrections applied: `Ch05_v5_corrections.md` (AQ1-AQ8)."
- Keep a "Facts used" list and a word count for each section and subsection of 5.9. Carry the
  Ch06 v3 facts entries for every fact kept.
- Update the open items and the word counts.
