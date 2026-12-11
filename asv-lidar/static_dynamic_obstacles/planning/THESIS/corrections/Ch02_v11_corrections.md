# Chapter 2 draft v11: corrections (2026-12-11)

Checked: `D\Ch02_literature-review_v11.md`, against the seven-chapter structure of 2026-12-11
(`Renumbering_2026-12-11.md`) and the Referencing manager's note on citation keys inside markers.

Corrections are numbered AT1-AT3.

**The thesis now has seven chapters:**
- the runtime safety layer is Section 5.9 of Chapter 5;
- the deployment bridge is Section 6.1;
- the field chapter is Chapter 6;
- the discussion is Chapter 7.

RQ3 is now answered in Chapter 5 and RQ4 in Chapter 6.

## Corrections

**AT1. Chapter numbers.** Change only the numbers; the sentences around them stay.

1. **Line 696:**
   - Replace: "Chapter 6 applies the second to the runtime safety layer of this thesis"
   - With: "Section 5.9 applies the second to the runtime safety layer of this thesis"
2. **Line 742,** "Facts used" table, row 24:
   - "(Chapter 6) |" in the second column → "(Section 5.9) |";
   - "`THESIS_PLAN.md` section 3 (Chapter 6)" in the third column → "`THESIS_PLAN.md` section 3
     (Chapter 5, item 10)".
3. **Line 959:**
   - Replace: "Chapters 3 and 4 address RQ1, Chapter 5 RQ2, Chapter 6 RQ3, and Chapters 7 and 8 RQ4."
   - With: "Chapters 3 and 4 address RQ1, Chapter 5 RQ2 and RQ3, and Chapter 6 RQ4."
4. **Line 1005,** "Facts used" table, row 18:
   - Replace: "RQ1 Chapters 3-4, RQ2 Chapter 5, RQ3 Chapter 6, RQ4 Chapters 7-8"
   - With: "RQ1 Chapters 3-4, RQ2 and RQ3 Chapter 5, RQ4 Chapter 6".

**AT2. A citation key inside a marker (line 185).**

EndNote reads `{Breivik, 2004}` inside the marker as a citation, and the marker then hides it.
Move the key out of the marker. The check stays, because the full text is still owed.

- Replace: "a schedule for where it must be at a given time [CHECK: verify in {Breivik, 2004}]."
- With: "a schedule for where it must be at a given time {Breivik, 2004} [CHECK: verify the definition in the paper]."

**AT3. Marker joined to a citation (line 650).**

The marker follows the citation with no space, as the paper labels in `{Tran, 2026}[Drones]` do.
Separate it, so that the build and EndNote treat it as a marker.

- Replace: "{International Hydrographic Organization, 2020}[CHECK: S-44 edition]"
- With: "{International Hydrographic Organization, 2020} [CHECK: S-44 edition]"

## Not changed

- **Every other chapter reference in Chapter 2 is correct:**
  - Chapter 3, Chapter 4 and Chapter 5 in Section 2.6 and the summary;
  - the Section 2.x references.
- **"P3 rev. R Section 6.x" in the facts lists** is Paper 3's numbering and stays.
- **`[CHECK: verify in {Fossen, 2003}]`,** listed in `Ch02_v10_corrections.md`, is no longer in v11.
  Nothing to do.
- **`{Tran, 2026}[Drones]` and `{Tran, 2026}[ICMCR]` stay as written.** They are told apart when
  the EndNote library is built (record numbers), for the whole thesis at once.

## Instruction

Apply AT1-AT3 to v11 and save as `D\Ch02_literature-review_v12.md`.
- First line: "(draft v12)".
- After the "Changes from v10" paragraph, add: "**Changes from v11** (`corrections/Ch02_v11_corrections.md`): AT1-AT3 applied as written. AT1: chapter numbers of the seven-chapter structure (lines 696, 742, 959, 1005). AT2: `{Breivik, 2004}` moved out of its [CHECK] marker. AT3: space between the IHO citation and its marker."
- No other change.
