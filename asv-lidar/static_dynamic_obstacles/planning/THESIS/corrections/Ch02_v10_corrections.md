# Chapter 2 draft v10: corrections (2026-12-10)

Scope: two targeted corrections to `D\Ch02_literature-review_v10.md`, not a re-check of v10.
Both follow the decision of 2026-12-10 to state the significance of narrow channels and Rule 9
for a survey mission (`P\RULE9_SIGNIFICANCE.md`), whose sources were read on 2026-12-10 (PDFs;
entries in `P\THESIS\REFERENCES.md` section 3).

## Corrections

### AD1. Burmeister and Constapel (2021): the finding, not the count

The review's rule labels are reversed relative to the COLREGs: it labels traffic separation
schemes R9 and narrow channels R10. Its Table 1 shows, under column 9, two approaches addressing
and two partly addressing the rule, and under column 10 one. "Only two addressed Rule 9, even in
part" therefore matches no reading of the table. Its text supports the finding: nearly no paper
addressed operations in traffic separation schemes or narrow channels, and decision-making in
lane-oriented areas such as narrow channels is seldom addressed (Section 4.6 and the
conclusions). The 48 approaches are correct.

Lines 616-618. Replace:

> Restricted water has received comparatively little attention. Of the 48 collision-avoidance approaches reviewed by Burmeister and Constapel {Burmeister, 2021}, only two addressed Rule 9, even in part, and the review identified incomplete rule coverage and the treatment of narrow channels as issues needing closer attention.

With:

> Restricted water has received comparatively little attention. In their review of 48 collision-avoidance approaches, Burmeister and Constapel {Burmeister, 2021} found that nearly none addressed navigation in narrow channels or traffic separation schemes, and that decision-making in such lane-oriented areas was seldom addressed; they identified incomplete rule coverage and the treatment of narrow channels as issues needing closer attention.

Lines 900-901. Replace:

> Of the 48 collision-avoidance approaches reviewed by Burmeister and Constapel {Burmeister, 2021}, only two addressed Rule 9, even in part, and how

With:

> Burmeister and Constapel {Burmeister, 2021} found decision-making in narrow channels seldom addressed among 48 collision-avoidance approaches, and how

Facts used (Section 2.4), row 10. Replace:

> | 10 | {Burmeister, 2021}: two of 48 approaches addressed Rule 9 even in part; incomplete rule coverage and narrow channels need closer attention |

With:

> | 10 | {Burmeister, 2021}: of 48 approaches, nearly none addressed narrow channels or traffic separation schemes; decision-making in lane-oriented areas seldom addressed; incomplete rule coverage and narrow channels need closer attention. No count: the review's R9/R10 labels are reversed relative to the COLREGs |

and set its source to: `Burmeister_Constapel_2021` full text, Section 4.6 and conclusions (read 2026-12-10); `REFERENCES.md` section 3 (Rule 9 sources).

Facts used (Section 2.6), row 9. Replace:

> | 9 | Of 48 approaches reviewed by {Burmeister, 2021}, only two addressed Rule 9, even in part |

With:

> | 9 | {Burmeister, 2021}: decision-making in narrow channels seldom addressed among 48 approaches |

with the same source as row 10 of Section 2.4.

### AD2. Section 2.4.2: why narrow channels matter for a survey vessel

Only the rules embedded in the training baseline are cited (`P\RULE9_SIGNIFICANCE.md` section
1a; decision 2026-12-10): no Rule 3(g) or 8(f), and Schmidt's Rule 3 discussion is not used.
Section 2.4.1 already sets out the encounter rules; this paragraph adds Rule 9 for a survey
vessel.

Insert a new paragraph before the paragraph that begins "A geometric bound is not the same as a
legal one" (line 639):

> Narrow channels matter for survey because surveys are run in them. The IHO survey standard gives berthing areas, harbours and critical areas of fairways and shipping channels as examples of areas that may need its most demanding order of survey {International Hydrographic Organization, 2020}[CHECK: S-44 edition]; guidance on ASV survey practice includes harbour areas, where other vessels are sure to be encountered {Schmidt, 2020}; and uncrewed surface vessels already do this work, as in the survey of a marina harbour reported by Specht and Śliwińska {Specht, 2024}. In such water a survey vessel is subject to Rule 9 like any other vessel: it keeps as near to the outer limit of the channel on its starboard side as is safe and practicable (Rule 9(a)), and, being less than 20 m in length, it does not impede the passage of a vessel that can safely navigate only within the channel (Rule 9(b)) {International Maritime Organization, 1972}. Schmidt {Schmidt, 2020} also observes that no ASV can meet every requirement of rules written for crewed vessels, and recommends following the spirit of the COLREGs, the proactive prevention of collisions. How the COLREGs apply to uncrewed vessels is itself unsettled: the IMO's regulatory scoping exercise keeps them as the reference point at every degree of autonomy while identifying gaps in terminology, lights, shapes and sound signals and the role of the master {International Maritime Organization, 2021}.

Add to Facts used (Section 2.4):

> | 26 | S-44: berthing areas, harbours and critical areas of fairways and shipping channels as examples of Special Order areas; edition to confirm | S-44 Ed. 6.0.0 section 1.5 (read 2026-12-10); `REFERENCES.md` section 3 |
> | 27 | {Specht, 2024}: USV survey of a marina harbour (Gdańsk); cited for USVs in harbour survey only | Full text (read 2026-12-10); `REFERENCES.md` section 3 |
> | 28 | Rule 9(a): as near to the outer limit of the channel on the starboard side as is safe and practicable; Rule 9(b): vessel under 20 m not to impede a vessel that can safely navigate only within the channel. Only rules embedded in the training baseline are cited; no 3(g) or 8(f) | IMO summary page (`IMO_COLREGs_summary_page.pdf`), which quotes 9(a) and 9(b); `RULE9_SIGNIFICANCE.md` §1 point 3 and §1a |
> | 29 | {Schmidt, 2020}: harbour areas, where other vessels are sure to be encountered, among ASV survey environments; no ASV can comply with all requirements of rules written for crewed vessels; follow the spirit of the COLREGs, the proactive prevention of collisions. Its Rule 3 discussion is not used | Full text p. 190 (environments) and p. 196 (spirit) (read 2026-12-10) |
> | 30 | {International Maritime Organization, 2021}: COLREG in its current form stays the reference point; gaps: terminology, lights, shapes and sound signals, role of master (and remote operator at higher degrees) | MSC.1/Circ.1638 Annex p. 87 (read 2026-12-10) |

Add to Open markers (Section 2.4):

> - `[CHECK: S-44 edition]`: Edition 6.2.0 (2024) is current; confirm the Special Order examples in it, or cite Edition 6.0.0 as read.

Update the Section 2.4 word count (about +210 words, against a budget of 1,200); the overrun is
accepted, as this paragraph carries the thesis's survey argument for Rule 9.

## Instruction

Apply AD1-AD2 to v10, update the header note, and save as `D\Ch02_literature-review_v11.md`.
No other change.
