# Format and style (status 2026-11-21, revised 2026-12-09)

## 1. UTAS requirements

Taken from the HDR Examinations Procedure, version 8 (Feb 2026), as excerpted in a search.
Confirm against the current PDF and the HDR Thesis Presentation and Formatting Guidelines
before final formatting.

**Word limit.**
- A PhD thesis may have at most 100,000 words.
- Chapters and footnotes count. The preamble, tables, bibliography, datasets and appendices do
  not.
- An over-length thesis needs prior approval from the Pro Vice-Chancellor (Graduate Research).

**Intention to Submit.**
- Due at least 8 weeks before submission. For a submission on 14 May 2027, that is
  19 March 2027.
- It needs an abstract of at most 2,000 characters, spaces included, and a 40-word summary.

**Examination.**
- At least two external examiners, normally over three to six months.
- Check whether an oral examination applies.

**Generative AI.** Check the current UTAS guidance on generative-AI assistance in HDR theses,
and follow it. The thesis text does not mention such assistance (2026-12-24).

**Copyright.**
- P2 is MDPI, CC BY: reuse with citation.
- P1 is IEEE: thesis reuse is allowed with IEEE's credit line on the reused material. Check
  IEEE's current wording.

## 2. Pattern of the two AMC theses

The two theses are King (2024) and Goh (2023). They set the format and the pace of the thesis:
front matter, chapter structure, chapter openings and summaries, and the length given to each
part. The tone and the narrative follow Paper 2 instead (section 3).

**Front matter, in this order:**
1. title page;
2. Declaration of Originality;
3. Authority of Access;
4. Statement Regarding Published Work;
5. Statement of Co-Authorship;
6. Abstract;
7. Acknowledgements;
8. Contents;
9. List of Figures;
10. List of Tables;
11. Nomenclature (symbols);
12. Abbreviations;
13. the generative-AI disclosure, if UTAS requires one.

**Statement of Co-Authorship.** It lists every co-author with their affiliation, then for each
paper:
- the full citation and the chapter it appears in;
- each contribution (underlying research, experiments or field work, analysis, supervision,
  writing).

King's statement is signed by the candidate, the primary supervisor and the centre director.

**Statement Regarding Published Work.** It names the chapters that contain published material
and states who holds the copyright. Goh adds one sentence on the unavoidable repetition between
chapters.

**Chapters.**
- Each study chapter opens with a short paragraph naming its research question and the
  publications it draws on, for example "This chapter draws on [P3] Sections 2-4…".
- Each ends with a chapter summary that links to the next chapter.
- One primary question, with research questions answered chapter by chapter (King: 1 + 3).

## 3. Language and voice

- **Tone and narrative:** close to Paper 2 (P2 PDF in the project knowledge; its introduction in
  `briefs/Ch02_sources/P2_Introduction.md`). In practice:
  - explanatory prose in full paragraphs; each paragraph moves from the setting to the problem to
    what was done about it;
  - the physical reason is stated plainly where it matters (slow yaw response, long stopping
    distance, rudder and thrust limits);
  - a cited study is described by what its authors did and what it showed ("Woo and Kim
    targeted ... proposed ... evaluated ...");
  - gaps and contributions are stated directly ("Two gaps remain ...", "This work extends ...");
  - measured claims, no promotional words.
- **Spelling:** Australian/British (normalise, behaviour, manoeuvre, modelling). Reused P2 and
  P3 text, which follows MDPI's American spelling, is converted.
- **Voice:** impersonal, using "this thesis", "this chapter" and "the policy", with the passive
  where natural. "The author" is used only to separate the candidate's work from co-authors'.
  No "we".
- **Tense:** past for what was done; present for what a table, figure or result shows.
- **Definitions:** each technical term is defined once, at first use, and kept the same
  throughout. Terms follow `THESIS_FACTS.md` section 9.
- **Abbreviations:** expanded at first use in each chapter as well as in the list.
- **Claims:**
  - Every number comes from `THESIS_FACTS.md` or a results file it names.
  - Rates have three decimals in tables (0.865) and may be percentages in prose (86.5 %).
  - Every learner result carries its seed spread.
- **Limitations** are stated as design consequences, not apologies.

## 4. Citations and references

Decision T2, typesetting: Word with EndNote (2026-12-11). Citation style: Vancouver,
numeric, for now (2026-12-24).

**Word with EndNote** (the P2 library exists):
- Drafts carry EndNote temporary citations, `{FirstAuthor, Year}`, for example
  `{Meyer, 2020}`.
- Update Citations and Bibliography turns them into the chosen style.
- An unresolved citation shows up as an EndNote error instead of a silent gap.

**Rules for any style:**
- Only sources in `planning/THESIS/REFERENCES.md` are cited: the P1-P3 reference lists, the
  reading list, and thesis-only sources (topics the papers do not cover), each checked against
  the publisher before it is added.
- A drafting chat proposes a new source as `[NEW REF: authors, year, title, venue, DOI]`; the
  repository session checks and adds it. A claim with no source in hand is marked
  `[REF NEEDED: what]`. A reference is never constructed from memory.
- Vancouver (numeric, as in King and the papers), one style throughout.

## 5. Figures, tables and equations

**Numbers in the text (2026-12-24).** A parameter appears in the text as its symbol, and its value
in a table. A number stays in the text only where it cannot be a symbol (a reference width, a
result) or where another symbol would burden the reader, and then the sentence says why it has
that value. An assumed value is called assumed; a reason that is not known is marked, not invented.

**Not a documentation (2026-12-24).** The thesis and the papers do not record everything. Paper 2 is
the baseline for the level of detail: what the reader does not need is cut before it is moved to a
table or explained. What is needed to reproduce the method, and every limitation, stays.

- Figures and tables are generated from repository data (`CHAPTER_SOURCES.md`). Captions are
  self-contained.
- Numbering is by chapter: Figure 4.2, Table 5.3, Eq. (5.7).
- A draft marks a missing figure as `[Figure: content, source]`. Values are never invented.
- Equations follow `planning/FORMULATION_EQUATIONS.md`. Symbols are entered in the
  nomenclature once.

## 6. Drafts

- One file per chapter version: `PhD/0 Thesis/drafts/ChNN_<short-title>_vK.md`, in Markdown
  until typesetting (`PROJECT_SETUP.md` section 4). A new version is a new file; earlier
  versions are not edited.
- Every drafted section ends with a **Facts used** list: each number and factual statement,
  with the source file it came from. The list is removed only after the fact check.
