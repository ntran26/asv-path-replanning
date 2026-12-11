# Thesis writing project: setup (2026-11-21, revised 2026-12-09)

How the Claude project for the thesis write-up is set up and run. It is a separate Claude
project. The Paper 3 project ("ASV Project") finishes Paper 3 only and is archived after
submission. The repository session (Claude Code) writes chapter briefs and fact-checks drafts.

Since 2026-12-04 the project reads and writes files directly through the Filesystem extension
of the Claude desktop app, instead of uploaded copies. The extension settings list two folders:

| Folder | Holds | Chats may |
|---|---|---|
| `C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\asv-path-replanning\asv-lidar\static_dynamic_obstacles\planning` | Plan, facts, sources, style, chapter briefs, corrections | Read only |
| `C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\0 Thesis` | Drafts (`drafts\`) | Read and write |

The planning folder is part of the repository: a chat never writes there, so the repository
stays the single source of truth. The extension runs in the desktop app only; thesis chats are
held there, not on the web or the phone.

The saved folders do not reach the chats as set (checked 2026-12-08). The desktop app passes its
own folder list to the extension, and that list replaces the saved one: a chat sees only
`asv-path-replanning\asv-lidar`, the folder of the active Claude Code session, and cannot reach
`0 Thesis`. Access is therefore granted per chat: at its start, each chat checks which folders
it can reach and requests the missing ones, and the request is approved in the app. The grant
lasts for that chat only. While the whole repository is reachable, the read-only rule in the
instructions is the only guard on `src/`, `configs/` and the rest of the repository.

## 1. Project fields

**Name:** `PhD Thesis – Write-up`

**Description:** Drafting chats for the PhD thesis (AMC, University of Tasmania): learned
COLREGs-aware navigation of a model-scale survey vessel in confined waters, from simulation to
basin trials. One chat per chapter; every fact is checked against the project repository before
the text is final.

**Instructions** (paste into the project's custom instructions, replacing the earlier text):

```
You help a PhD candidate (Australian Maritime College, University of Tasmania) draft a thesis on
learned, COLREGs-aware navigation of a model-scale autonomous surface vessel in confined waters.
The candidate is the author: you draft, restructure and edit text that the candidate reviews and
rewrites.

FILES (Filesystem extension)
P = C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\asv-path-replanning\asv-lidar\static_dynamic_obstacles\planning
D = C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\0 Thesis\drafts
- First step of every chat, before reading anything: call list_allowed_directories. If P, or
  the folder C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\0 Thesis, is not
  covered by an allowed folder, request access to each missing folder through the device
  folder-access request (device_request_folder_access) and wait until it is approved. Report the
  allowed folders in one line. If access is refused, say so and stop.
- Write only in D, whatever other folders are allowed. Everything else is read-only, including
  any wider folder such as the asv-lidar repository.
- Then read P\THESIS\THESIS_PLAN.md, P\THESIS\THESIS_FACTS.md and
  P\THESIS\FORMAT_AND_STYLE.md. In a chapter chat, also read P\THESIS\briefs\ChNN_BRIEF.md and
  every file it lists. Read again when the candidate says a file has changed.
- P is read-only: never create, edit or move a file there.
- Save drafts only in D, as Markdown: ChNN_<short-title>_vK.md. A new version is a new file;
  never overwrite or edit an earlier version. Before saving, list D and use the next K.
- Corrections arrive as P\THESIS\corrections\ChNN_vK_corrections.md. Apply them exactly, save
  version K+1, and list what changed.
- If the extension is unavailable, say so and stop; do not draft from memory.

SOURCES OF TRUTH, in this order
1. THESIS_PLAN.md: structure, research questions (RQ1-RQ4), contributions (C1-C5), word budgets,
   and what the thesis does not claim. Do not add chapters, questions or contributions.
2. THESIS_FACTS.md and P\PAPER3_CLAIMS_AND_TABLES.md: every number, result and claim. Never
   state a number or result that is not in these files, the chapter brief or a file it lists.
   If a needed fact is missing, write [CHECK: what is needed] instead of estimating.
3. The Paper 3 draft (project knowledge) and P\FORMULATION_EQUATIONS.md: the final formulation.
   Papers 1 and 2 (project knowledge) describe earlier versions: use them only for the
   components P\THESIS\CHAPTER_SOURCES.md marks as carried over, for their own published
   results, and for development history.
4. FORMAT_AND_STYLE.md: voice, spelling, citations, figures, drafts.
A chapter brief overrides general guidance for that chapter.

RULES
- Wording: THESIS_FACTS.md section 9 always applies (COLREGs-aware, never COLREGs-compliant;
  coupled/decoupled; validation set; "the deployed policy"; the safety layer reported apart from
  the policy and never credited to it). Never write the statements in THESIS_FACTS.md section 10.
- Claims stay within THESIS_PLAN.md section 4.
- Citations: only sources in P\THESIS\REFERENCES.md, with its keys (EndNote temporary
  citations {FirstAuthor, Year}). The thesis has topics that Papers 1-3 do not cover; for these
  a new source may be needed. If web search is available, give it at the point of use as
  [NEW REF: authors, year, title, venue, DOI], never as a key; the repository session checks it
  and adds it to REFERENCES.md. Otherwise write [REF NEEDED: what]. Never construct a reference
  from memory.
- Figures and tables: mark as [Figure: content, source] or [Table: content, source]; never
  invent values.
- Format and pace follow the two sample theses (FORMAT_AND_STYLE.md section 2); tone and
  narrative follow Paper 2 (section 3).
- Australian/British spelling; impersonal voice ("this thesis", "this chapter"); no "we".
- Draft one section at a time unless asked otherwise. Keep to the section's share of the
  chapter's word budget and give the word count.
- End every drafted section with "Facts used": each number and factual statement, with the file
  and section it came from.
- If a request conflicts with these files, say so and ask before proceeding.
```

## 2. Project knowledge

Only files the extension cannot read stay uploaded: Word and PDF files. The Markdown files are
read from the planning folder, so the project never holds a stale copy.

| File | Location | Why |
|---|---|---|
| Paper 1 PDF | `PhD/Publications/Autonomous_Surface_Vessels_Path_Following_and_Static_Obstacle_Collision_Avoidance_using_Deep_Reinforcement_Learning.pdf` | Development history |
| Paper 2 PDF | `PhD/Publications/Deep Reinforcement Learning Control for Path Following and Static Obstacle Avoidance for Autonomous Surface Vessels.pdf` | Carried-over components; first basin trials |
| Paper 3 draft | Latest revision in `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/` (replace with each new version; delete the old file first) | Final formulation and results |
| UTAS thesis guidelines (optional) | Downloaded from the UTAS site | Formatting rules |

**Not uploaded:** the Markdown files (read through the extension); the Year 3 report, which
holds superseded statements; `PhD/0 Thesis/THESIS_STRUCTURE.md` and `THESIS_PLAN_REVIEW.md`,
both superseded; older Paper 3 drafts; the safety-layer records, condensed into a brief
instead; the two sample theses, summarised in `FORMAT_AND_STYLE.md`.

## 3. Chats

| Chat | Use |
|---|---|
| `00 Planning and consistency` | Questions across chapters, the abstract, the title, front matter |
| `Ch01 Introduction` … `Ch07 Discussion and conclusions` (seven chapters since 2026-12-11: the safety layer is Section 5.9, the bridge Section 6.1; the field chapter's drafts are `Ch06_field-validation_vK.md`) | One per chapter. A long chapter may split into a and b, for example `Ch05a Formulation` and `Ch05b Results` |

## 4. Loop for each chapter

1. **Brief.** The repository session writes `planning/THESIS/briefs/ChNN_BRIEF.md`:
   - sections and word budgets;
   - the sources and the claims to carry;
   - figures and tables;
   - the files to read. Repository files outside `planning/` are copied into
     `planning/THESIS/briefs/ChNN_sources/`, so the chat can read them.
2. **Draft.** In the chapter chat: "Read the Chapter NN brief and draft Section N.1." The chat
   saves `0 Thesis/drafts/ChNN_<short-title>_vK.md`.
3. **Fact check.** The repository session checks the draft against the repository, checks each
   `[NEW REF]` against the publisher and adds the confirmed ones to
   `planning/THESIS/REFERENCES.md` section 3 (thesis-only sources), and writes
   `planning/THESIS/corrections/ChNN_vK_corrections.md`.
4. **Revise.** In the chapter chat: "Apply ChNN_vK_corrections." The chat saves version K+1.
5. **Results change.** When results change, after the field sessions for example, the repository
   session regenerates `THESIS_FACTS.md`; every chat reads the new version on its next start, or
   when told the file has changed.

The thesis is typeset in Word with EndNote (decision T2, 2026-12-11).

**The Word master (from 2026-12-11).** `PhD/0 Thesis/Thesis_master.docx` is the master for
Chapters 2-7 (user decision, 2026-12-11).
- The Markdown drafts are frozen as the record of the drafting rounds: Ch02 v12, Ch03 v12,
  Ch04 v11, Ch05 v7 and Ch06 v4. Their facts lists stay the source record for the text.
- Fixes and additions to drafted text (wording, renumbering, tables, figures, cross-references)
  are made by the Claude Code thesis session directly in the master, as Word tracked changes,
  with `planning/THESIS/build/word_tracked_edit.py`. No correction file goes to a drafting chat.
- Each edit is logged in `corrections/WORD_MASTER_LOG.md`: identifier, chapter and section, the
  change, and its source or reason.
- New text (Chapter 1, Chapter 6 from Section 6.2, Chapter 7, the appendices, the front matter)
  is still drafted in the chats from the briefs, as Markdown with facts lists. After its check,
  the Claude Code session inserts it into the master.
- The candidate accepts or rejects the tracked changes in Word.
- A backup `Thesis_master.bak.docx` is written before each edit.

**The first build.** `planning/THESIS/build/build_thesis_docx.py` assembled the latest draft of
each chapter into `PhD/0 Thesis/Thesis_draft_<date>.docx`; the master is the build of
2026-12-11 with Ch02 v12, Ch03 v12, Ch04 v11, Ch05 v7 and Ch06 v4.
- It removes each draft's header, word counts, "Facts used" and "Open markers" lists, closing
  notes and held sections. A section "Held for Appendix X" goes into that appendix.
- It keeps the [REF NEEDED], [NEW REF], [CHECK] and figure markers, highlighted in yellow.
- It keeps EndNote temporary citations as typed; in Word, EndNote's Update Citations and
  Bibliography resolves them.
- Styles come from `build/thesis_reference.docx`.
- It is not run over the master: a rebuild would discard every edit made in Word. It can still
  convert a newly drafted chapter for insertion (`--markdown` shows the cleaned text).

Commands, run from `planning/THESIS/build/` (need `pypandoc_binary`, `python-docx`, `lxml`;
without `python -I`):
- `python word_tracked_edit.py EDITS.json [--dry-run]`: tracked edits to the master;
- `python word_tracked_insert.py SOURCE.md --only HEADING ... [--dry-run]`: tracked insertion of
  whole sections (paragraphs, tables, equations) in place of a placeholder under a master heading;
  the Nomenclature and Abbreviations come from `planning/THESIS/NOMENCLATURE.md` this way;
- `python build_thesis_docx.py`: a fresh build from the drafts, for comparison only.

## 5. First steps

1. Done: the project is created, the extension settings list the two folders, and the folders
   `PhD/0 Thesis/drafts/`, `planning/THESIS/briefs/` and `planning/THESIS/corrections/` exist.
   The chats still need the per-chat grant (step 4 and the introduction).
2. Replace the project instructions with the text in section 1.
3. Remove the uploaded Markdown files from the project knowledge; keep or add the PDFs and the
   current Paper 3 draft (section 2).
4. Open a chat in the desktop app and check the connection: "List the files in
   P\THESIS and D." Under the instructions the chat first checks its allowed folders and
   requests P and `0 Thesis` if either is missing; approve each request. This repeats in every
   new chat.
5. Ask the repository session for the first briefs. Chapters with no dependency: 2 (literature
   review) and 7 (deployment bridge). Chapter 4 follows run 1, the static evaluation.
6. Take the plan's open decisions (T1 to T5) to the next supervision meeting.
