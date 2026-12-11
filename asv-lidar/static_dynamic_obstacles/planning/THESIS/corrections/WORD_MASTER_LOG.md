# Word master: edit log

`PhD/0 Thesis/Thesis_master.docx` is the master for Chapters 2-7 from 2026-12-11 (user decision), and for Chapter 1 from its insertion the same day (AW5).

The Markdown drafts are frozen as the record of the drafting rounds:
- Ch01 v1;
- Ch02 v12;
- Ch03 v12;
- Ch04 v11;
- Ch05 v7;
- Ch06 v4.

**How edits are made:**
- Every fix or addition to drafted text is made in the master as a Word tracked change (author
  "Thesis corrections"), with `build/word_tracked_edit.py` (text) or `build/word_tracked_insert.py` (whole sections).
- Each edit is listed here.
- The draft line numbers refer to the frozen drafts.
- The candidate accepts or rejects the changes in Word.

Identifiers continue the corrections sequence: AW1, AW2, ...

| ID | Date | Chapter, section | Change in the master | Source or reason |
|---|---|---|---|---|
| AW1 | 2026-12-11 | Ch2, Section 2.2 (draft v12 lines 192-193) | "corrected directly [CHECK: verify in {Fossen, 2003}]" → "corrected directly {Fossen, 2003} [CHECK: verify the definition in the paper]" | Citation key inside a marker, as AT2 for Breivik; missed in `Ch02_v11_corrections.md` because the marker spans a line break. The check stays until the full text is in hand |
| AW2 | 2026-12-11 | Ch3, Section 3.8, learner table, SAC row (draft v12 line 390) | "target entropy −2, the library default {Haarnoja, 2018}[SAC applications]" → "target entropy −2 {Haarnoja, 2018}[SAC applications], the library default {Raffin, 2021}" | As AU4 for the prose of line 373; the table row was missed in `Ch03_v11_corrections.md`. `{Raffin, 2021}` in `REFERENCES.md` |
| AW3 | 2026-12-11 | Front matter, Nomenclature and Abbreviations | Placeholders "[To be compiled from the chapters]" replaced by the two lists in the format of Paper 2: an opening sentence each; symbols in a borderless three-column table (symbol, meaning, where defined; 110 rows in order of first use, each reused symbol with every meaning); abbreviations in a borderless two-column table (44 rows, alphabetical). Inserted with `build/word_tracked_insert.py` from `NOMENCLATURE.md`; one [CHECK] on the expansion of MMG. Reinserted after AW4, with the symbols of AW4 and CoC, GPS and INS from Chapter 1 | User request, 11 Dec 2026. Compiled from Ch1 v1, Ch2 v12, Ch3 v12, Ch4 v11, Ch5 v7, Ch6 v4 and Appendix F as in the master |
| AW4 | 2026-12-11 | Ch3, Sections 3.2-3.4 and Table 3.1; Ch5, Section 5.2 and Table 5.1 | Distinct symbols. Hull length: L → $L_{OA}$ in Eq. (3.3a) (the clause "and L is taken as the length overall" and "L = $L_{OA}$" in Table 3.1 deleted) and in "3.05 $L_{OA}$" twice; L → $L_{pp}$ in Section 5.2 ($a_f = 2L_{pp}$, $a_a = L_{pp}$, "where $L_{pp}$ is the length between perpendiculars") and Table 5.1; $L_{pp}$ added to the Table 3.1 row "Length overall $L_{OA}$ / between perpendiculars $L_{pp}$". Water density: ρ → $\rho_w$ in Eq. (3.4), its definition and Table 3.1. Eq. (3.7): Δt → $h$ and k → $j$, with the sentence "Here $j$ counts the integration sub-steps of the simulator and $h$ is their length, 0.05 s (Table 3.1)." before "The identified delay". Eqs. (3.3a)-(3.3c): leading tab removed, so that each equation starts at the margin and fits on one line beside its number (also fixes Eq. (3.3c) running into its number) | User decision, 11 Dec 2026: symbols clear and consistent throughout. L meant $L_{OA}$ in Chapter 3 (3.05 × 1.725 m = 5.3 m) and $L_{pp}$ in Chapter 5 (2 × 1.57 m = 3.14 m). The rudder model is advanced at the integration sub-step (`src/ship.py`, sub-steps of at most 0.05 s), not at the 0.5 s decision interval Δt of Table 3.1 and Eq. (4.9). Equations replaced whole, as tracked deletion and insertion, with `build/word_tracked_edit.py` ("math" edits) |
| AW5 | 2026-12-11 | Ch1, opening and Sections 1.1-1.3; headings 1.4-1.6 | Placeholder "[Not yet drafted]" replaced by the checked draft v1 (header, word counts, facts lists and notes removed by `build_thesis_docx.clean`), with Table 1.1 and the marker for Figure 1.1. Two edits on insertion: caption "Table 1.1" → "Table 1.1." as in the other chapters; "soft actor–critic" → "soft actor-critic" as in Chapter 2 and the Abbreviations. Headings 1.4-1.6 added, each with "[PENDING: drafted in February 2027, with Chapter 7]". Inserted with `build/word_tracked_insert.py` | Brief `briefs/Ch01_BRIEF.md`; draft checked 11 Dec 2026 against the brief, `Ch01_frame_record.md`, P3 rev. S Section 1.3 and `REFERENCES.md` §3. Two [CHECK] markers wait on the candidate: the reason for the platform change (Section 1.3) and decision T3 (Sections 1.2, 1.3) |

**Not yet done in the master:**
- Figures 5.5, 5.6 and 6.1 are placeholders.
- EndNote citations are not yet resolved; the citation style is still open.
- One bare symbol still has two meanings: ρ, the candidate range of feasibility pooling (Eq. (4.2)) and the proximity weight of an engaged encounter (Eq. (5.7)). The Nomenclature lists both.
- Figure 1.1 (two-level architecture) is a placeholder, to draw in draw.io.
