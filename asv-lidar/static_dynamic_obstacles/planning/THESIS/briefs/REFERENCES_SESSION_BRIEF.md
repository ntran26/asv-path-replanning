# Thesis references session: brief (2026-12-10)

To start a new Claude Code session for the thesis references, paste: "Read
`static_dynamic_obstacles/planning/THESIS/briefs/REFERENCES_SESSION_BRIEF.md` and do the task."

## Context

- The thesis is on an RL policy for COLREGs-aware path following of a small autonomous surface
  vessel (1.725 m long) in narrow channels. Paper 3 is the main source.
- The thesis-writing loop:
  - Claude desktop chats write chapter drafts in `D`.
  - The thesis-check session fact-checks the drafts and writes `P\THESIS\corrections\` and
    `P\THESIS\briefs\`.
  - `P\THESIS\REFERENCES.md` is the only list of citable sources. A source not in it is a
    [NEW REF].
- Paths:
  - `P` = `C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\asv-path-replanning\asv-lidar\static_dynamic_obstacles\planning`
  - `D` = `C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\0 Thesis\drafts`

## Rules

- Planning files use CRLF line endings. Write them with Python, `newline=''`, and check with
  `file`.
- Never run recursive find, grep, du or reads over OneDrive folders; list with non-recursive
  PowerShell `Get-ChildItem`. Never delete permanently.
- If unsure about a source (paywalled, abstract only), say so and ask for the PDF. Download
  nothing; the user supplies the files.
- Never open Paper 2 code (`static_obstacles/`).
- Wording: "COLREGs-aware", never "compliant".
- Documentation voice is impersonal.
- The user commits; give the file list and a commit bullet. No Co-Authored-By trailer and no
  "Generated with Claude Code" line.
- Do not edit the drafts in `D`. The thesis-check session turns the findings into
  corrections.

## Step 1: ask for the three files in one message

Ask the user for all four files, each saved to `P\THESIS\briefs\Ch05_sources\`:

1. S-44 Edition 6.2.0 PDF (free from iho.int, Standards and Specifications).
2. The official COLREGs text, Rules 8, 9 and 13-17. Any one of these will do:
   - the IMO COLREG Consolidated Edition 2018 (likely in the UTAS/AMC library; scans of those
     rules are enough);
   - the USCG *Navigation Rules and Regulations Handbook* (International Rules);
   - the UK MCA MSN 1781.
3. Szłapczyński and Szłapczyńska (2017), "Review of ship safety domains: models and
   applications", *Ocean Engineering* 145, 277-289 (PDF).

4. McNemar (1947), *Psychometrika* 12, 153-157 (PDF; item D).

Work on each one as its file arrives.

## A. S-44 edition

- `REFERENCES.md` §3 cites `{International Hydrographic Organization, 2020}`: S-44 Edition
  6.0.0, September 2020.
- 6.0.0 has been superseded by 6.1.0 (2022) and 6.2.0 (October 2024, adoption announced in IHO
  CL 21/2025).
- The thesis uses one fact from it. Edition 6.0.0 section 1.5 lists berthing areas, harbours,
  and critical areas of fairways and shipping channels as examples of Special Order areas.
  Order 1a names no such examples. The fact supports the point that surveys happen in narrow
  channels (Chapter 1 significance; `P\RULE9_SIGNIFICANCE.md`).
- Check that 6.2.0 still lists those examples, and give the section and page.
- If it does, update the `REFERENCES.md` entry and note to 6.2.0, and list the draft fixes to
  remove `[CHECK: S-44 edition]`.
- If 6.2.0 drops or changes the examples, report that and leave the entry unchanged.

## B. Official COLREGs text

- `{International Maritime Organization, 1972}` is cited.
- Rule text may be quoted only from the official text. The IMO summary page
  (`IMO_COLREGs_summary_page.pdf`) covers only 9(a), 9(b) and 9(d), and is not itself cited.
- Write the text of Rules 8, 9 and 13-17 to `P\THESIS\briefs\Ch05_sources\COLREGs_rules_8_9_13-17.md`,
  with the edition and page of each rule.
- Compare the rule statements in the latest Chapter 5 draft against the text: Sections 5.1 and
  5.6, including the rule column of Table 5.2. The draft is `D\Ch05_colregs-encounters_vN.md`;
  take the highest N. List each departure from the official wording, with line, current text
  and the exact fix.
- Rules cited are only those embedded in the training baseline: 8(a, b, d, e); 9(a, b, d, e);
  13; 14; 15-16; 17(a)(i). Rules 3(g) and 8(f) are not cited, and 17(a)(ii), 17(b) and 18 are
  out of scope.
- Add the edition read to the `REFERENCES.md` note for the IMO 1972 entry.

## C. Ship-domain review

- `{Szlapczynski, 2017}` is already listed as citable in `REFERENCES.md`.
- Chapter 5 Section 5.2 marks a [NEW REF] where Paper 3 suggests this review, for the claim
  that ship domains are compressed in confined or restricted water.
- Report whether the review supports that claim, with page and a short quote (under 15 words).
- If it does not, say so plainly. Suggest a source already in `REFERENCES.md` if one fits, or
  mark a new one as [NEW REF] for the user to supply.

## D. McNemar's test

- Chapter 5 Section 5.7.1 uses the exact McNemar test for paired success counts and marks
  [NEW REF: McNemar, 1947]: McNemar, Q. Note on the sampling error of the difference between
  correlated proportions or percentages. *Psychometrika* 1947, 12, 153-157.
- Ask the user for the PDF with the other three. Confirm the bibliographic details and DOI,
  and that the paper is the standard source for the test on paired proportions. The exact
  (binomial) form used here is a variant; say whether a second source for it is advisable.
- If confirmed, add `{McNemar, 1947}` to `REFERENCES.md`. Paper 3 also uses the test
  without a citation; report that for Paper 3.

## E. Safety-layer literature (Chapter 6)

- `P\THESIS\briefs\Ch06_sources\Ch06_safety_record.md` section 10 lists candidate sources for
  Chapter 6 (predictive safety filters, model predictive shielding, backup and predictive
  control barrier functions, branching-course MPC, inevitable collision states).
- For each: confirm the bibliographic details (the published version where an arXiv preprint
  is listed) and the claim it is cited for. Ask the user for any PDF that is not open access.
- Add the confirmed ones to `REFERENCES.md` with keys in the house form `{Author, year}`, and
  report which remain unchecked.

## Output

- A findings note at `P\THESIS\briefs\Ch05_sources\REFERENCES_CHECK_2026-12-10.md`, plus the
  `REFERENCES.md` edits.
- In the final report, list:
  - what changed;
  - the exact draft fixes needed;
  - any finding that also affects Paper 3 (its S-44 and ship-domain citations; Section 1.2.3);
  - the files to commit and a one-line commit bullet.
