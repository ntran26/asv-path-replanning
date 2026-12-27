# Paper 3 references: review of draft Z32 (27 December 2026)

**Draft reviewed.** `Revision/Paper3_condensed_Z_tracked.docx` (saved 27 December 2026, 2:22 AM;
block Z up to Z32). Read from a temporary copy, with all tracked changes accepted (insertions kept,
deletions and moved-from text dropped). The Word file and its log were not edited.

**Baseline for "changed since block W".** `Revision/Paper3_condensed_W_tracked.docx` was read the
same way, and the two reference lists and every citing sentence were compared. The block X, Y and
Z logs were read for the reasons behind each change.

**Sources.** Full texts in `PhD/3 Second Journal Paper - Dynamic Obstacle/Reference/`. Also used,
from outside that folder:
- the published Paper 2, `PhD/2 First Journal Paper - Static Obstacle/drones-10-00680-v2.pdf`;
- two PDFs in the repository's `References/` folder: Slawik et al. 2024 [60], and Breivik and
  Fossen 2004, which Paper 3 does not cite.

Bibliographic details come from the Crossref records. The S-44 edition date comes from the IHO
pages. Nothing was downloaded.

**Severity.**
- **High:** a citation does not support its sentence, or a reference is missing or misnumbered.
- **Medium:** the wording differs from the source, or an open check rests on a source that is not
  held.
- **Low:** an incomplete entry, a record-keeping point, or an optional precision.

---

## 1. Final view: completeness, numbering, duplicates, details

**Checked and found correct.**
- **Count.** There are 82 entries, and all 82 are cited. No citation points to a number without an
  entry.
- **Order.** Numbering follows first citation exactly, from 1 to 82.
- **Ranges.** Every citation range expands to valid numbers. The bracketed intervals [0, 1],
  [0, 3] and [2,676, 2,998] are not citations and were excluded.
- **Duplicates.** No two entries share a DOI or a title.
- **Changes since block W.** Only entry [14] changed (Edition 6.0.0, 2020 → Edition 6.2.0, 2024).
  No number moved, so no Reference-folder file needed renaming.
- **Edition date of [14].** Edition 6.2.0 is dated October 2024. The IHO announced its adoption in
  Circular Letter 21/2025, so "IHO: Monaco, 2024" matches the document.
- **[13] (Paper 2).** Title, authors, journal, year, volume, article number and DOI match the
  published PDF.
- **[80].** Pages 211–216 and the year 2003 match the Crossref record of
  doi:10.1016/S1474-6670(17)37809-6.
- **[66].** Pages 23–30 match the Crossref record.
- **Removed markers.** The [CITE: ship-domain review] marker (Section 2.2.2) and the S-44 edition
  marker are gone from the text and from the status list.

### Finding 1.1. Entries without a DOI (low)

- **Current text.** Of the 33 entries without a DOI, 23 have one on Crossref or arXiv:
  - [1] Negenborn et al. 2023
  - [17] Huang et al. 2020
  - [19] Öztürk et al. 2022
  - [24] Fox et al. 1997
  - [28] Eriksen et al. 2019
  - [36] Zhao et al. 2021
  - [37] Deraj et al. 2023
  - [45] Zheng et al. 2023
  - [46] Lou et al. 2024
  - [52] Zhang et al. 2022
  - [54] Kim et al. 2024
  - [66] Tobin et al. 2017
  - [67] Hart et al. 1968
  - [68] Borges and Aldon 2004
  - [69] Kalman 1960
  - [70] Bar-Shalom et al. 2001
  - [71] de Boer et al. 2005
  - [73] Schulman et al. 2017
  - [74] Hochreiter and Schmidhuber 1997
  - [78] Haarnoja et al. 2018
  - [79] Fossen 2021
  - [80] Fossen et al. 2003
  - [81] Fiorini and Shiller 1998
- **Problem.** MDPI style, and most target journals, give the DOI where one exists. The other 49
  DOI-bearing entries already carry one.
- **Evidence.** Each DOI below was taken from the Crossref (or arXiv) record that has the same
  title, authors, venue and pages. They are listed per entry in `PAPER3_REFERENCES.md`, marked
  "found".
- **Proposed text.** Append to each entry, in the form used by the other entries:

  | Entry | DOI |
  |---|---|
  | [1] | https://doi.org/10.1038/d41586-023-00557-5 |
  | [17] | https://doi.org/10.1016/j.ssci.2019.09.018 |
  | [19] | https://doi.org/10.1016/j.oceaneng.2022.111010 |
  | [24] | https://doi.org/10.1109/100.580977 |
  | [28] | https://doi.org/10.1002/rob.21900 |
  | [36] | https://doi.org/10.1109/TITS.2020.2989352 |
  | [37] | https://doi.org/10.1016/j.oceaneng.2023.113937 |
  | [45] | https://doi.org/10.1016/j.ocecoaman.2023.106689 |
  | [46] | https://doi.org/10.1109/TITS.2024.3478319 |
  | [52] | https://doi.org/10.1109/TITS.2021.3086033 |
  | [54] | https://doi.org/10.1002/rob.22262 |
  | [66] | https://doi.org/10.1109/IROS.2017.8202133 |
  | [67] | https://doi.org/10.1109/TSSC.1968.300136 |
  | [68] | https://doi.org/10.1023/B:JINT.0000038945.55712.65 |
  | [69] | https://doi.org/10.1115/1.3662552 |
  | [70] | https://doi.org/10.1002/0471221279 |
  | [71] | https://doi.org/10.1007/s10479-005-5724-z |
  | [73] | https://doi.org/10.48550/arXiv.1707.06347 |
  | [74] | https://doi.org/10.1162/neco.1997.9.8.1735 |
  | [78] | https://doi.org/10.48550/arXiv.1812.05905 |
  | [79] | https://doi.org/10.1002/9781119575016 |
  | [80] | https://doi.org/10.1016/S1474-6670(17)37809-6 |
  | [81] | https://doi.org/10.1177/027836499801700706 |

  The other ten have no DOI and stay as they are: [6], [14], [15] and [82] are standards,
  conventions or a magazine article; [63], [64], [72], [75], [76] and [77] are in the NeurIPS,
  JMLR, PMLR or ICLR proceedings.
- **Note on [70].** Crossref dates the online edition 2002; the entry gives the print year, 2001.
  Either can be kept, but the year and the DOI should name the same edition.
- **Severity.** Low; this can wait until the journal is chosen.

### Finding 1.2. [66] has no conference location or date (low)

- **Current text.** "In Proceedings of the IEEE/RSJ International Conference on Intelligent Robots
  and Systems (IROS), 2017; pp. 23–30."
- **Problem.** The other conference entries ([65], [72], [75], [77]) give the location and dates.
- **Evidence.** The Crossref event record of doi:10.1109/IROS.2017.8202133 gives "Vancouver, BC",
  24–28 September 2017.
- **Proposed text.** "In Proceedings of the 2017 IEEE/RSJ International Conference on Intelligent
  Robots and Systems (IROS), Vancouver, BC, Canada, 24–28 September 2017; pp. 23–30.
  https://doi.org/10.1109/IROS.2017.8202133."
- **Severity.** Low.

### Finding 1.3. [79]: publisher location and edition still open (low)

- **Current text.** "Fossen, T.I. Handbook of Marine Craft Hydrodynamics and Motion Control, 2nd
  ed.; Wiley: Chichester, UK, 2021." The status list also keeps "[CHECK] comment of 22 October
  2026: the publisher location of reference 79", and the Word comment reads "[CHECK — publisher
  location on the title page]".
- **Problem.** The publisher location has not been checked.
- **Evidence.** The Crossref record of doi:10.1002/9781119575016 gives the publisher (Wiley) and the
  date (16 April 2021), but no location. It also gives edition number 1, which disagrees with the
  entry's "2nd ed.". The record may simply be incomplete. No location is proposed here without the
  title page.
- **Proposed text.** None until the title page and its verso (the copyright page) are read. Then
  set the location and edition from them and close the comment.
- **Severity.** Low.

### Finding 1.4. [80]: the issue number in brackets (low, style)

- **Current text.** "IFAC Proc. Vol. 2003, 36(21), 211–216."
- **Problem.** This is the only entry that gives an issue number. MDPI style gives the year, the
  volume and the pages.
- **Evidence.** The other journal entries, for example "IFAC-PapersOnLine 2022, 55, 37–43" ([34]).
- **Proposed text.** "IFAC Proc. Vol. 2003, 36, 211–216.
  https://doi.org/10.1016/S1474-6670(17)37809-6." Alternatively, keep the issue number if the
  chosen journal's style wants it.
- **Severity.** Low; decide when the journal is chosen.

---

## 2. Passages changed since block W: does each source support the sentence?

Every citing sentence whose text differs between block W and draft Z32 is listed below.

| Ref. | Section | Change | Source read | Result |
|---|---|---|---|---|
| [2], [34] | 2.2.2 | New: "other methods likewise set the distance to the target by the room available" (Z25) | Full text, both | Supported (below) |
| [6] | 2.2.1 | Rule 9(b) sentence shortened (Y3, Z13) | IMO summary page only | Supported; finding 2.3 for the [CHECK] |
| [13] | 2.1.1 | New: "with the same effective horizon as in the previous study [13], about 10 s" (Z21) | Published Paper 2 | Supported (below) |
| [13] | 2.1.3 | Coordinates, slant and inset cut (Z23) | Published Paper 2 | Supported: 10.0 × 25.0 m workspace |
| [13], [38] | 2.3.1 | "with four changes … the safe width ws is the hull breadth with the collision margin added on each side, instead of the breadth alone" (Z15, Z20) | Paper 2; [38] full text | Supported (below) |
| [13] | 3.1 | New: "Each learner is trained with three seeds, as in the previous study [13]" (Z29) | Published Paper 2 | Supported: SAC and PPO with three seeds each (its Tables 4–5) |
| [13] | 3.4.1 | "held-out" removed; "for the headline evaluation … tested checkpoint or comparator" (Y5, Z1, Z6, Z12) | Published Paper 2 | Supported: the three fixed three-obstacle layouts of its field trials (its Figure 7) |
| [13], [65] | 1.3, 4.1 | "test set of 1,000 episodes"; "The off-policy advantage agrees with …" (Z1, Z11) | Paper 2 only; [65] not held | [13] supported (SAC 92.4 % vs PPO 90.5 %); [65] not checked |
| [22] | 3.4.2 | "hard gap of 0.75 m" cut (Z23) | Conference version only | Nothing new attributed; the earlier finding on the version stands |
| [24], [34] | 1.3 | "dynamic-window avoidance layer"; "test set of 1,000 episodes" (X3, Z1) | [34] full text; [24] not held | No new claim on either source |
| [24] | 3.3 | Values cut (Z23) | Not held | No new claim; the DWA attribution is unchanged |
| [60], [66] | 2.1.2 | "a use of domain randomization [66] that has improved the transfer of learned path following to a model-scale vessel [60]" (Z3, Z21) | [66] preprint; [60] full text (repository copy) | [66] supported; [60] findings 2.1 and 2.2 |
| [79], [80] | 3.3 | "a 2.5 m look-ahead" → "a fixed look-ahead"; "120" cut (Z21, Z23) | Neither held | Not checked (Section 3 of this review) |
| [81] | 3.3 | "follows the same operating convention"; values cut (Z4, Z23) | Not held | No new claim on [81]; the VO definition is unchanged |

**Supported, with the evidence.**
- **[2] and [34], Section 2.2.2.** Both sources size the separation from the target by the
  available free space, r_free.
  - In [2], the target-ship domain size l grows with r_free, the space between the target and
    static obstacles on the passing side. It is capped by r_free max, "and hence saturates the
    domain size in unrestricted waters" (its Section 3.2, after Eq. 8).
  - In [34], "the acceptable DCPA is very much dependent on the available space to maneuver",
    and the domain radius r_B is made a function of r_free (its Section 3.3).
  - The first clause of the sentence ("The domain is smaller than open-water domains, which would
    fill most of a 10 m channel") is the paper's own comparison. It no longer carries a source of
    its own. The saturation statement in [2] (larger domains in unrestricted water) is consistent
    with it, and no further citation is needed.
- **[13], Section 2.1.1.**
  - Paper 2: discount factor γ = 0.99 (its Table 2) at the 10 Hz control period ("700 control
    steps, equivalent to 70 s at the 10 Hz control period", its Section 3.1). That gives
    1/(1 − γ) = 100 steps, or 10 s.
  - Paper 3: γ = 0.951 (Table 6) at Δt = 0.5 s (Nomenclature). That gives 1/(1 − 0.951) ≈ 20.4
    decisions, or about 10.2 s.
  - "About 10 s" holds. Paper 2 does not itself state an effective horizon, but the sentence does
    not say it does.
- **[13], Section 2.3.1.** In Paper 2, "Safety-adjusted vessel width" Ws = 0.50 (its Table 2)
  equals the breadth of 0.50 m (its Table 6), so "instead of the breadth alone" is correct. In
  Paper 3, ws = 0.80 m = 0.50 m + 2 × 0.15 m (Table 6), which agrees with "breadth with the
  collision margin added on each side".
- **[66], Section 2.1.2.** Tobin et al. introduce domain randomization as randomizing the simulator
  "to expose the model to a wide range of environments at training time". They note that it could
  in principle apply to any component of the reality gap, and they mention dynamics ensembles in
  related work. Since Z3 the sentence cites [66] for the method only, which this supports. Finding
  10 of `PAPER3_REFERENCES.md` (images, not dynamics) is closed by Z3.

### Finding 2.1. [60] is a small-scale ASV, not a model-scale vessel (medium)

- **Current text (Section 2.1.2).** "The dynamics are randomized in every training episode, a use of
  domain randomization [66] that has improved the transfer of learned path following to a
  model-scale vessel [60]: two of the bootstrap solutions …"
- **Problem.** The source's vessel is a small ASV in its own right, not a scale model of a ship.
  Section 1.2.3 describes the same source correctly: "domain randomization improved a
  path-following policy on a small vessel in a basin [60]".
- **Evidence.** Slawik et al., Section 1: "the smallscale ASV Altus Niriis", tested in "a 23 m ×
  19 m test basin". Section 5.1: "a length of 135 cm, a breadth of 38 cm, and a weight of 10.5 kg".
  The source contains no scale factor and does not describe the vessel as a model.
- **Proposed text.** "… that has improved the transfer of learned path following to a small vessel
  in a basin [60]: two of the bootstrap solutions …"
- **Severity.** Medium.

### Finding 2.2. In [60], the gain from randomization was smallest for SAC (low, optional)

- **Current text.** As in finding 2.1.
- **Problem.** None in the statement itself. However, the paper's deployed learner is SAC, and for
  SAC the source found only a slight benefit, so a reader may take the sentence as stronger support
  than the source gives for this learner.
- **Evidence.** Slawik et al., Section 5.2: randomization reduced the real-hardware tracking error
  "by a substantial amount for both DDPG and PPO"; for SAC it "merely led to minor improvements in
  our setting, even though it had a huge effect in simulation". The Conclusion says domain
  randomization "was in general able to improve the tracking error".
- **Proposed text (optional, the author's call).** "… that has improved the transfer of learned
  path following to a small vessel in a basin, though least for SAC [60]: …" Alternatively, leave
  the sentence as it is. The general claim is supported.
- **Severity.** Low.

### Finding 2.3. [6]: the retained duties and the Rule 14 wording rest on text not held (medium, open)

- **Current text (Section 2.2.1).** "The vessel whose passage is not to be impeded keeps its own
  duties [6] [CHECK — official COLREGs text]; the formulation simplifies by placing the burden on
  the own ship."
- **Current text (Table 3, Head-on, Narrow channel; changed in Y4).** "Keep to the starboard side
  and pass port to port, altering to starboard where the room allows". The rule column gives "14".
- **Problem.** The held source for [6] is the IMO summary page. It summarizes:
  - Rule 9(a): keep to the starboard outer limit;
  - Rule 9(b): the 20 m length and not impeding;
  - Rule 8(f): early action leaving sufficient sea room, also when the steering and sailing rules
    apply.

  It does not carry Rule 8(f)(iii), the retained duties of the vessel that is not to be impeded.
  Of Rule 14 it says only that the rule "deals with head-on situations". The port-to-port passing
  in Table 3 is Rule 14(a) wording.
- **Evidence.** `[6] COLREGs - IMO summary page.pdf`, the paragraphs on Rules 8, 9 and 14.
- **Proposed text.** None until the official text is read. If Rule 8(f)(iii) reads as expected, the
  marker goes and the sentence stays. The Rule 9(b) sentence just before it ("Under Rule 9(b), a
  vessel of less than 20 m in length shall not impede … [6]; the own ship is far below that
  length.") is supported by the summary page as it stands, and so is "including small vessels that
  Rule 9(b) does not protect".
- **Severity.** Medium. This is open from earlier blocks, not new in Z.

---

## 3. Open source items: still needed, and for which sentence

1. **Official COLREGs text** (IMO Consolidated Edition, or a government print of the International
   Rules; the US Inland Rules do not serve).
   - **Paper 3: still needed.**
     - Section 2.2.1, the [CHECK] on the retained duties (Rule 8(f)(iii); finding 2.3).
     - Table 3 and Section 2.2.4, wherever a cell restates rule wording beyond the summary page
       (Rule 14(a), port to port; Rules 15–17).
     - Section 2.2.1, the Rule 9(b) and 8(f) sentences. The summary page supports these, so the
       official text would only confirm them.
   - **Thesis.** The same text serves the thesis marker on Rule 8(e) (Reference pass of 23 December
     2026, #66).
2. **Breivik and Fossen 2004**, "Path following for marine surface vessels", OCEANS '04.
   - **Paper 3: not cited and not needed.** No Paper 3 sentence rests on it.
   - **Thesis: now held, in the repository's `References/` folder** (`Path Following for Marine
     Surface Vessels.pdf`).
     - The title and authors match. The PDF carries no venue footer, so the venue and pages come
       from the DOI record, not from the file.
     - Its Section II supports the thesis's timing clause (Ch2, Section 2.2.1, Reference pass #9).
       It states the primary objective of path following as restricting the vehicle's position to
       the desired geometric path "without any temporal requirements". The thesis sentence can
       keep "without a schedule for where it must be at a given time" with this source.
     - Slawik et al. [60], Section 2.1, says the same: path following, unlike trajectory tracking,
       "does not define temporal constraints".
   - **Owner.** This belongs to the thesis reference list, which the Referencing-manager session
     keeps. It is reported here for that session to apply.
3. **Fossen, Breivik and Skjetne 2003** ([80]), IFAC Proceedings Volumes 36.
   - **Paper 3: still needed.** Section 3.3 cites it: "follow the path by line-of-sight (LOS)
     guidance with a fixed look-ahead [79,80]". Neither [79] nor [80] is held, and the Crossref
     record has no abstract.
     - Breivik and Fossen (2004) name the look-ahead distance of LOS guidance along straight
       lines and cite [80] among their references, but that does not show what [80] itself
       contains.
     - Either the [80] PDF or the LOS-guidance chapter of [79] would settle the sentence.
     - The [79] title page is also needed for finding 1.3.
   - **Thesis.** The same PDF serves the thesis marker (Reference pass #10).

---

## 4. Also checked

- **Word comment on [4]** ("check that the Expert Systems with Applications version reports them
  the same way"). The held journal version reports the APF comparison for the local path-planning
  task (its Section 7.2 and Table 2). Its Section 7 validates the full architecture "in validation scenarios on
  real AIS data". The comment can be closed.
- **Word comment on the L1–L3 layouts** ("name the reference layouts as the three static layouts
  of the previous study's basin trials [13], or keep them unnamed"). Paper 2 defines three test
  scenarios with three obstacles each, run once in the field (its Section 3.4 and Figure 7), so
  either wording is supported. The choice is the author's.
- **[14], Section 1.1.** In Edition 6.0.0 (held), Section 1.5 (Special Order) and Section 1.6
  (Exclusive Order) name berthing areas, harbors and critical areas of fairways and channels.
  Block Z log Z25 records the same for Edition 6.2.0, read in full. The 6.2.0 PDF is not in the
  Reference folder.

---

## 5. Not checked

- **Not held:** [22] (journal version), [24], [65], [79], [80] and [81]. For each, the citing
  sentence changed since block W only in values or wording that attribute nothing new to the
  source.
- **Unchanged since block W:** citing sentences that did not change were not re-read in this pass.
  Their earlier results are in `PAPER3_REFERENCES.md`.

---

## Summary

**Findings by severity:** 0 high, 2 medium, 5 low (7 in total).
- **Medium:**
  - 2.1: [60] is described as model-scale in Section 2.1.2.
  - 2.3: the retained duties and the Rule 14 wording rest on the official COLREGs text, which is
    not held; open from earlier blocks.
- **Low:**
  - 1.1: 23 DOIs are missing from entries.
  - 1.2: [66] has no location or date.
  - 1.3: [79] publisher location and edition.
  - 1.4: [80] issue number (style).
  - 2.2: SAC benefited least in [60] (optional).

The reference list is complete and in first-citation order, with no duplicates. The numbering did
not change since block X, so no Reference-folder file was renamed.

**PDFs needed from the user:**
1. **Official COLREGs text**, Rules 8, 9 and 13–17 (finding 2.3; also thesis #66).
2. **Fossen, Breivik and Skjetne 2003** [80], doi:10.1016/S1474-6670(17)37809-6 (Section 3.3; thesis
   #10). Alternatively, the LOS chapter of Fossen 2021 [79] together with its title page, which
   also settles finding 1.3.
3. **IHO S-44 Edition 6.2.0**, to place in the Reference folder as
   `[14] IHO Standards for Hydrographic Surveys, S-44, Edition 6.2.0.pdf`. It is free from iho.int.
   This is a record-keeping step only; Z25 records that it was read.

**Proposed, not done (needs approval).** Copy into the Reference folder, under the naming rule,
the full texts that are already on this machine but outside it:
- [13] (the published Paper 2 PDF);
- from the repository's `References/` folder: [20], [42], [49] and [60].
