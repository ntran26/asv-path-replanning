# Reference pass on the master after AW33 (2026-12-27)

**Text checked.** `Thesis_master.docx` as saved 2026-12-27 02:29 (after AW34), read from a temporary
copy with all tracked changes accepted. The master was not edited. Table numbers and sections are
those of that version.

**Result.** The master cites 128 keys. 127 match `REFERENCES.md` exactly; the only one without an
entry was `{Wilson, 1927}`, now added. No key is misspelled and no source has two keys. No entry
became uncited through AW28 to AW32 except the S-44 2020 edition, which the 2024 edition had already
replaced. Eleven findings follow: 3 medium, 8 low.

**Severity.** Medium: a citation or statement that its source does not carry, or a contradiction
between sections. Low: placement, precision or form.

## 1. Findings in the sections inserted in AW33

### R1. Wilson marker (medium)

- **Section G.3, current:** "Table G.5 gives the deployed policy and the two comparators with 95 %
  Wilson score intervals {Wilson, 1927}[NEW REF: Wilson 1927, JASA 22(158), 209–212]."
- **Problem:** the entry now exists, so the marker is stale. Wilson intervals are also used earlier,
  in Sections 4.7.5 and 5.7.1, without a citation.
- **Proposed, G.3:** "... with 95 % Wilson score intervals {Wilson, 1927}."
- **Proposed, 4.7.5 (first use), current:** "Appendix G gives the Wilson 95 % interval of each cell."
  **Proposed:** "Appendix G gives the Wilson 95 % interval of each cell {Wilson, 1927}."
- **Evidence:** Crossref record only. No abstract exists and the text was not read.

### R2. Paper 1 described as "mostly in open water" (medium)

- **Section 1.5, current:** "Paper 1 {Tran, 2026}[ICMCR], ... compares PPO with SAC for path following
  and static-obstacle avoidance on a simulated vessel with rudder-only control, mostly in open water."
- **Problem:** the published paper trains in a 400 m by 600 m map with closed boundaries, and
  penalises a collision with the boundary. Its introduction mentions open waters only in general.
- **Proposed:** "... on a simulated vessel with rudder-only control, in a wide, closed area without
  channels."
- **Same wording, outside AW33:** Section 1.1 ("for a simulated vessel, mostly in open water"),
  Section 2.3.3 ("in mostly open water") and Section 4.8 ("mostly in open water"). Change all four
  together.
- **Evidence:** published text read.

### R3. "The rules of the earlier field trials" (medium)

- **Section 6.4.1, current:** "Each case was drawn by the scenario generator of Section 3.6 under the
  rules of the earlier field trials {Tran, 2026}[Drones], from seeds that no other set uses."
- **Problem:** the published Paper 2 states no rules for drawing scenarios. It describes three fixed
  layouts, each run once. The citation does not support the clause, and the reader cannot find the
  rules.
- **Proposed:** "Each case was drawn by the scenario generator of Section 3.6, from seeds that no
  other set uses." If particular rules are meant, state them here instead of citing them.
- **Evidence:** published text read.

### R4. Counts of the identification logs, and the key in Table H.5 (low)

- **Section A.7, current:** "They hold 20 usable runs, about 11 minutes of motion. The 14 runs of
  2 July were fitted, and the 6 runs of 3 July were held back ..." (Section 3.3 also has 20 runs.)
- **Table H.5, row "Earlier study, field trials", current:** "19 logs (13 and 6), videos ..."
- **Problem:** 14 and 6 runs against 13 and 6 logs read as a contradiction. Both are right: one file
  of 2 July holds two launches (`AppA_vessel-model_v1.md`, "Data" and note 6). The explanation was
  lost in the condensed version.
- **Proposed, A.7:** "They hold 20 usable runs in 19 log files, since one file holds two runs, about 11
  minutes of motion."
- **Key placement in the same table.** The key stands in the row "Earlier study {Tran, 2026}[Drones],
  first trials". Paper 2 reports only one run in each of three layouts, so the key implies that the
  first trials were published. **Proposed:** remove it there and write "Earlier study, field trials
  {Tran, 2026}[Drones]" in the later row, which the first draft of Appendix H names as the field
  trials of Paper 2.

### R5. Rule attribution of the stand-on cases (low)

- **Section 6.4.1, current:** "and 5 is being overtaken, in which the own vessel stands on (Rule 13).
  In open water the own vessel would stand on for a crossing from port (Rule 17);"
- **Problem:** Rule 13 places the duty on the overtaking vessel. The duty to hold course and speed is
  in Rule 17(a)(i), and the crossing roles are in Rule 15.
- **Proposed:** "and 5 is being overtaken, in which the own vessel stands on (Rules 13 and 17). In
  open water the own vessel would also stand on for a crossing from port (Rules 15 and 17);"
- **Evidence:** the official text of the rules is not held; confirm with it.

### R6. Look-ahead distance seems to be cited (low)

- **Table F.2, row "LOS course", current:** "χLOS=ψp+atan2(−ey,2.5 m), a look-ahead of 2.5 m, about
  1.6 Lpp {Fossen, 2021; Fossen, 2003}"
- **Problem:** the sources give the steering law, not the 2.5 m. The position of the key suggests
  that the distance comes from them.
- **Proposed:** "χLOS=ψp+atan2(−ey,2.5 m) {Fossen, 2021; Fossen, 2003}, with a look-ahead of 2.5 m,
  about 1.6 Lpp"
- **Evidence:** the law is in the 2011 edition of the handbook, Section 10.3, from Eq. (10.72). The
  2021 edition and the 2003 paper were not read.

### R7. Earlier studies named without their keys (low)

- **Section 7.2.2, current:** "and it agrees with both earlier studies, in which SAC outperformed PPO
  on static obstacles."
- **Proposed:** "and it agrees with both earlier studies, in which SAC outperformed PPO on static
  obstacles {Tran, 2026}[ICMCR]{Tran, 2026}[Drones]."
- **Evidence:** both published texts support it: SAC over 90 % and ahead of PPO in Paper 1; 92.4 %
  for the SAC seeds against 90.5 % for PPO in Paper 2. Chapter 7 has no citation at present.

## 2. Findings elsewhere, met on the way

### R8. The two checks in Section 2.2.1 can probably be closed (low)

- **Current:** "Path following requires the vessel to converge to a geometric path and travel along
  it, without a schedule for where it must be at a given time {Breivik, 2004} [CHECK: verify the
  definition in the paper]." and "LOS guidance steers the vessel towards a point a look-ahead distance
  along the path, ... {Fossen, 2003} [CHECK: verify the definition in the paper]."
- **Finding:** the Fossen handbook states both points: path following is independent of time, and
  look-ahead steering aims at a point ahead of the projection on the path. The held copy is the 2011
  edition (Section 10.3); the thesis cites the 2021 edition.
- **Proposed, once the 2021 edition is confirmed:** cite `{Fossen, 2021}` in both places and remove
  the markers. The two papers then need not be obtained for these points.

### R9. Local minima of the dynamic window (low)

- **Section 2.2.5, current:** "Third, reactive potential-field and dynamic-window schemes consider only
  a short horizon and can stall in local minima when obstacles and boundaries are close {Huang,
  2020}{Öztürk, 2022}, ..."
- **Problem:** Öztürk et al. state local minima for potential fields (their Section 4.7). Their
  section on the dynamic window (4.9) names neither local minima nor a short horizon. Huang et al.
  (2020) was not read.
- **Proposed:** keep the sentence if Huang et al. support it for the dynamic window. Otherwise:
  "Third, potential-field schemes can stall in local minima when obstacles and boundaries are close
  {Öztürk, 2022}, and dynamic-window schemes consider only a short horizon, ..."

### R10. Form of the citations before the EndNote step (low)

- **Grouped citations** have two forms: 17 groups of adjacent keys, such as "{Choset, 2000}{Galceran,
  2013}" (Section 1.2), and 6 combined ones, such as "{Choset, 2000; Galceran, 2013}" (Section 3.4).
  One form is easier to check; the combined one keeps a group in one pair of delimiters.
- **House tags.** 80 citations carry a tag such as "[Drones]" outside the braces. EndNote does not
  read it: it would stay in the text, and the two 2026 papers would remain ambiguous. Replace each
  tag with the EndNote record number inside the braces when the citations are linked.
- **Other braces.** The text also uses braces for sets and labels, such as "{shadow, active}" and
  "{1, 0.75, 0.5, 0.25, 0}". EndNote may offer them as unmatched citations; skip them.

### R11. Dates in Section 3.3 and Section A.7 (low, not a reference matter)

- **Current:** "the basin sessions of 2 and 3 July 2026" (A.7) and "logs recorded in the basin on 2
  and 3 July 2026" (3.3).
- **Problem:** the decision of 27 December keeps session dates out of the thesis, and Table H.5
  follows it.
- **Proposed:** "two basin sessions on consecutive days", with "first" and "second session" for the
  two dates.

## 3. Support for the citations in the AW33 sections

| Section | Key | Point | Read | Result |
|---|---|---|---|---|
| 1.4 | `{Tran, 2026}[Drones]` | Feasibility sector pooling introduced in Paper 2 | Published text | Supported |
| 1.5 | `{Tran, 2026}[ICMCR]` | PPO against SAC, simulated vessel, rudder only | Published text | Supported, except "mostly in open water" (R2) |
| 1.5 | `{Tran, 2026}[Drones]` | Pooling, path-relative frame, joint action, basin tests without traffic | Published text | Supported |
| 6, introduction | `{Tran, 2026}[Drones]` | One run in each of three layouts; every obstacle avoided; RMS cross-track error 0.69 m to 1.14 m; path length 19.49 m to 21.11 m | Published text | Supported, all four values |
| 6.4.1 | `{Tran, 2026}[Drones]` | "Rules of the earlier field trials" | Published text | Not supported (R3) |
| 7.2.1 | none | First study: raw beams with a global pose; Paper 2: pooled sectors and path-relative errors | Published texts | Correct |
| A.2 | `{Tran, 2026}[Drones]` | Table 6: 1.73 m and 1.57 m | Published text | Supported |
| A.7 | `{Tran, 2026}[Drones]` | Policy that ran while the logs were recorded | Published text | Supported for the policy; the logs themselves are not described in the paper |
| D.1 | `{Raffin, 2021}` | Stable-Baselines3 and SB3-Contrib | Full text | Supported; the paper names TQC but not recurrent PPO |
| F.1 | `{de Boer, 2005}` | Cross-entropy method | Title and record only | Suitable as the method's tutorial |
| F.4 | `{Fossen, 2021; Fossen, 2003}` | LOS steering law | 2011 edition of the handbook | Law supported; see R6 |
| F.5 | `{Thyri, 2022}[ES-VO]` | Origin of the encounter-specific VO | Full text | Supported. The section calls its version an interpretation, and the differences it lists are its own |
| F.6 | `{Fox, 1997}` | Dynamic-window approach | Abstract | Supported as the origin; the "arcs of constant curvature" are not in the abstract |
| G.3 | `{Wilson, 1927}` | Wilson score interval | Record only | Suitable as the origin; text not read (R1) |
| H.3 | `{Tran, 2026}[Drones]` | First trials of the earlier study | Published text | Not supported in that row (R4) |
| I | `{Raffin, 2021}` | Libraries | Full text | Supported |
| I | `{Macenski, 2022}` | ROS 2 | Abstract | Supported |

Section 6.3, Chapter 7 and Appendices B, C and E cite no published source.

## 4. Markers still open

- `[REF NEEDED: Paper 3]`: 70 (Chapters 1, 3, 4, 5, 6 and Appendix F). They need a decision on how a
  paper in preparation is listed in the Vancouver style, once its status at submission is known.
- `[CHECK: COLREGs text]`, Section 5.9.1: needs the official text.
- `[CHECK: verify the definition in the paper]`, Section 2.2.1, twice: see R8.
- `[NEW REF: software, the EKF package on the vessel]`, Section 6.1.1: needs the package name from the
  vessel.

## 5. Changes made to the two lists

**`REFERENCES.md`:** `{Wilson, 1927}` added; `{Fossen, 2002}` title and place corrected from the title
page of the held book; `{Hu, 2022}` title artefact removed; section numbers of the Chen and Ames notes
updated to 5.9.5; the S-44 2020 entry and three Paper 1 entries (`{Chu, 2023}`, `{Lixandru, 2024}`,
`{Xu, 2021}`) marked as not cited. No entry was deleted.

**`REFERENCE_LIST.md`:** re-scanned from the master. "Cited in" follows the current numbering; seven
rows added; statuses updated from the full texts found in the reference folders; markers, findings
and the full-text list brought up to date.

**Not changed:** `{Skjetne, 2004}`, which joins the title of one paper to the venue of another. The
user chooses the version (`REFERENCE_LIST.md`, F7).

## 6. Full texts needed

1. The official COLREGs text, Rules 8, 9 and 13-17.
2. The guidance chapter of the Fossen handbook, 2021 edition. It would settle both markers in 2.2.1.
3. Fossen, Breivik and Skjetne (2003), cited in 2.2.1, 3.11 and F.4.
4. Breivik and Fossen (2004), only if it stays the source of the definition in 2.2.1.
5. Optional: McNemar (1947) and Wilson (1927), cited as the origin of a method.

Twenty-one further sources carry points taken second-hand; `REFERENCE_LIST.md`, Section 6, lists them
with the point to check in each. Six earlier requests are withdrawn, because the PDFs are already in
the reference folders.
