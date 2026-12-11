# Chapter 5 draft v6: corrections (2026-12-11)

Checked: `D\Ch05_colregs-encounters_v6.md` against draft v5, Chapter 6 draft v3 (the runtime safety
layer), `Ch05_v5_corrections.md` (AQ1-AQ8) and Chapter 6 draft v4 (`D\Ch06_field-validation_v4.md`).

Corrections are numbered AS1-AS2.

## What checked out

- **AQ1-AQ8 are applied.**
  - Section 5.9 sits after 5.8, and the development record is now 5.10.
  - The introduction states RQ3 and C4 and names Paper 3 Sections 2.3.4 and 4.4.
  - The summary closes on the safety layer and points to Chapter 6.
  - Figures 5.5 and 5.6, Algorithm 5.2, Table 5.5 and Table F.1 are renumbered.
- **Sections 5.1-5.8 and 5.10 match v5 word for word,** apart from:
  - the cross-references of AQ4 (Chapter 6 → Section 5.9 or 5.9.3, Chapter 7 → Section 6.1,
    Chapter 8 → 6, Chapter 9 → 7, the development record → Section 5.10);
  - the Szłapczyński entry inside its marker, now written without braces (AQ6).
- **Section 5.9 condenses Chapter 6 v3 without changing a figure.**
  - Table 5.5 equals Ch06 v3 Table 6.2.
  - The paired transitions add up (868 + 70 + 9 + 52 + 1 = 1,000).
  - The validation-set figures, the 2.5 s window, the 68 traces and the 9 caught contacts are
    unchanged.
- **No run-time figure appears in Section 5.9;** Section 6.1.7 carries them (AQ2, AQ8).
- **The layer is described as required:**
  - the claims follow the binding wording: fewer own-vessel collisions, not credited to the policy,
    no rise in success claimed, no guarantee;
  - one layer only, with no version labels;
  - target strikes on the stopped own vessel reported apart;
  - the test-set caveat kept.
- **"Section 3.11" for the classical comparators is correct:** Chapter 3 v11 Section 3.11
  describes them.
- **Word counts:**
  - Section 5.9 is 2,684 of 2,700;
  - the chapter is 11,575 of 12,000.
- **The Appendix F material is held at the end of the file, unchanged apart from cross-references.**

## Corrections

**AS1. Why the layer runs in shadow mode (Section 5.9.1, last paragraph).**

Chapter 6 v4 Section 6.1.5 gives two conditions for active mode on the water, and neither holds:
- reversal through the command line is unconfirmed;
- the layer's run time exceeds the decision interval.

Section 5.9.1 names only the second. It also calls the physical safety "an operator stop", whereas
Section 6.1.5 names the radio-control override.

Replace:
> because its run time exceeds the decision interval on the shore computers (Section 6.1.5); an operator stop is the physical safety.

With:
> because its run time exceeds the decision interval on the shore computers and reversal of the propeller through the vessel's command line is not yet confirmed (Section 6.1.5); the operator's radio-control override is the physical safety.

In the facts list of 5.9.1, extend the shadow-mode bullet with:
> Second condition, reversal through the command line unconfirmed (G-5, P-8), and the radio-control override as the physical safety: Chapter 6 draft v4 Section 6.1.5 (Active mode; Shadow mode) and Section 6.1.4.

**AS2. Introduction, first paragraph.** Two sentences in a row begin "It also".

Replace:
> It also presents the fourth contribution (C4):

With:
> Section 5.9 presents the fourth contribution (C4):

## Not changed

- **The rise in boundary collisions (12 → 17)** is stated and left unanalysed, as in Ch06 v3. No
  breakdown is recorded.
- **The quoted old wording in the facts list of Section 5.1** ("Chapter 6 [now Section 5.9]")
  stays. It is a quotation of Chapter 3 draft v8.
- **The open items stand:**
  - McNemar;
  - the ship-domain review;
  - Wabersich and Bastani;
  - the COLREGs text;
  - why the stop is permanent;
  - Figures 5.5 and 5.6;
  - Paper 3's final text;
  - the Appendix F material.

## Instruction

Apply AS1-AS2 and save as `D\Ch05_colregs-encounters_v7.md`.
- Header: "Draft v7, 11 December 2026".
- Corrections applied: add `Ch05_v6_corrections.md` (AS1-AS2).
- Update the word counts of the introduction and of 5.9.1 in their lines and in the open items.
- No other text changes.
