# How the cited works report COLREGs compliance (2026-12-27)

**Question:** how the works cited in Paper 3 with COLREGs results report rule compliance: a rate per rule or
encounter type, an overall rate, example encounters, the reward only, or nothing.

**Reference numbers:** those of the Paper 3 draft at Z34. No text of a source is quoted; the entries are
paraphrases.

**How each source was read**

- **Full text, results read:** the paper itself is held, and its results sections were read, not every page.
- **Preprint, results read:** the published paper is not held; the arXiv version was read online. Numbers must
  be checked against the published version before they are cited.
- **Abstract only:** the entry says what the abstract states. How compliance was judged is not known.
- **Not held:** neither the text nor an abstract was read.

"Space" is the approximate length of the passages, figures and tables on rule-related behavior.

## Results papers

| Ref. | Read | Reports | Where | How compliance was judged | Runs | Space |
|---|---|---|---|---|---|---|
| [39] Meyer et al. 2020 | full text, results read | **rate per encounter type**, plus examples | Section V-A, Table 5, Fig. 16; examples in Figs. 20 and 21 | Success or failure per episode; the numerical criterion is not given. Examples judged by reading the tracks: starboard turn in head-on, passing astern in crossing | 3 scenarios × 100 episodes, angles varied by ±5°; 100% in all three (head-on, crossing from starboard, from port). No rate for overtaking; the crossing from port is discussed under the give-way rules, not as holding course and speed | about 1 page, table of three rows; 1-2 more pages of examples |
| [43] Heiberg et al. 2022 | preprint, results read | **rate per encounter type**, plus examples | Section 5.1.1, Table 3, Fig. 13; examples in Figs. 12 and 14 | As in [39]; the text says that the result does not guarantee the same behavior in complex scenarios | 3 × 100 episodes, small variation of the angles; 100% in all three | one short subsection, table of three rows, one figure |
| [32] Krasowski and Althoff 2024 | preprint, results read | **overall violation count**, not per rule | Table III, Fig. 8 | By program, from rules formalized in temporal logic: each step in which the stand-on duty is violated, and each give-way, overtaking or head-on encounter without a proper maneuver | 600 constructed and 49 recorded scenarios, 10 seeds. On the constructed ones, 0 violations per episode with verification; 2.65 and 2.24 for the two agents without it | one column of one table, one panel of one figure |
| [2] Thyri and Breivik 2022 (MIC) | full text, results read | examples only, in batches | Section 5.1, Figs. 9-14; Section 5.2, Figs. 15-18 | By reading the superimposed tracks and one course profile: starboard turn, passing side, target domain not entered | 1,312 two-vessel simulations, a subset shown in five batches (give-way crossing twice, stand-on crossing, overtaking, head-on); three complex cases | about 5 pages |
| [34] Thyri and Breivik 2022 (IFAC) | full text, results read | examples only, in batches | Section 4.2, Figs. 6-8; Section 4.3, Figs. 9-12 | By reading the tracks against Rules 13-15 and 17 | batches of parallel paths 10 m apart for crossing, head-on and overtaking; three complex cases | about 2 pages |
| [44] Waltz and Okhrin 2023 | full text, results read | examples only | Sections 6.2-6.4, Figs. 10-15 and C.1 | By reading the tracks and rudder angles: starboard turns, no bow crossing, clear action under Rule 8. Distances are plotted | 24 single-ship cases, the Imazu problems, two Star problems; one run each | about 5 pages, mostly figures |
| [4] Waltz et al. 2025 | full text, results read | examples only; inland rules, not COLREGs | Section 7.2, Figs. 10-12; Fig. 17 (recorded traffic); Appendix E | By reading the tracks: overtaking on the port side, making room when overtaken. Table 2 gives distance and path error, not rules | 6 scenarios per river shape; four encounters from recorded traffic at three speeds | about 3 pages and an appendix |
| [42] Chun et al. 2024 | full text, results read | overall avoidance result; compliance in one remark | Section 4, Tables 6-15, Fig. 8 | COLREGs enter the reward as +1 or −1. The text notes that the ship turns to starboard in most scenarios; no count | 20 Imazu scenarios, one complex scenario, two random tests | one or two sentences on the rules |
| [49] Teitgen et al. 2023 | full text, results read | examples only; collision rates without rules | Fig. 9 and its text; collision rates in Tables 3 and 4 | By reading the tracks. The authors say that the examples do not show compliance in all situations | four examples (head-on, overtaking, crossing with and without priority) | about 1 page |
| [55] Hao et al. 2024 | full text, results read | examples only | Section 4.3.1, Fig. 9, Table 3; Sections 4.3.2-4.3.4 | By reading tracks, rudder angle, speed and distance | four single encounters (head-on, crossing give-way and stand-on, overtaking), then one five-, one six- and one seven-ship case, the first in a narrow channel | about 6 pages |
| [53] Hansen et al. 2022 | full text, results read | examples only, for the decision and not the maneuver | Section 5, Fig. 8 | Whether Rule 9 is applied when the target cannot leave the channel, and not applied when it can | two simulations of a ferry crossing | about 1 page |
| [56] Han et al. 2020, field | full text, results read | examples only | Section 5, Fig. 15 | By description: starboard turns for a crossing from starboard and a head-on vessel; a departure from the stand-on duty is explained | one trial with three encounters in the compliance passage (the other trial is on tracking) | about 1 page |
| [22] Kuwata et al. 2014, field | **precursor read** (IROS 2011, held); the cited 2014 paper is not held | precursor: examples only | precursor: Figs. 6-11 | precursor: by description of the tracks and of the times at which the rules switch on and off | precursor: two on-water cases in detail and six snapshots | precursor: about 2 pages |
| [5] He et al. 2025 | abstract only, from a database record | successful avoidance in a confined setting is reported; no rate is named | - | - | - | - |
| [30] Sonntag et al. 2025 | abstract only | effectiveness under several scenarios is reported; no rate is named | - | - | - | - |
| [40] Zhao and Roh 2019 | abstract only | collision-free paths for several ships in simulated scenarios; no rate is named | - | - | - | - |
| [41] Sawada et al. 2021 | abstract only | all Imazu scenarios passed; no compliance rate is named | - | - | - | - |
| [27] Johansen et al. 2016 | abstract only | simulated scenarios; compliance enters the cost of each candidate maneuver | - | - | - | - |
| [28] Eriksen et al. 2019, field | abstract only | full-scale trials and simulations; the abstract states which rules the method follows (8, 13, 17) and which it favors (14, 15) | - | - | - | - |
| [57] Kufoalor et al. 2020, field | abstract only | sea trials; behavior in most scenarios close to what an experienced mariner expects | - | - | - | - |
| [48] Wang et al. 2024 | not held; a search summary only | an avoidance success rate in training (91.3%) is mentioned there; to be checked | - | - | - | - |
| [29], [45], [46], [47], [50] | not held | not assessed | - | - | - | - |

**No COLREGs result to compare:** [38] has static obstacles only (held). [36] is on path following (abstract
only), and [37] has a title on ship control and was not read. [61] (held) gives the minimum distances for
encounters named head-on, crossing and overtaking (Table 6), without judging the rules.

## Reviews and evaluation methods

| Ref. | Read | What it contributes |
|---|---|---|
| [9] Sánchez-González et al. 2026 | abstract only | Assesses published algorithms against 12 operational rules with explicit indicators. None complies with all; none complies with the rules on geographical restrictions and vessel priorities; compliance is very low for common encounters; 29 recurring error patterns. The numbers 855 and 464 used in the paper are not in the abstract |
| [18] Burmeister and Constapel 2021 | full text, one section read | Section 4.6 and Table 1 mark which rules each method addresses, fully or partly. The authors say that this is not a judgment of compliance |
| [8] Hagen et al. 2023 | abstract only | A method that scores maneuvers automatically for safety and for a subset of the rules. The parameters and weights are the authors' reading of the rules |
| [33] Vain et al. 2025 | abstract only | Formal check of the rules themselves for cases that lead to unsafe behavior. No compliance result for a controller |
| [7] García Maza and Poo Argüelles 2022 | not held | not assessed |

## Summary

- **Examples are the usual form.** Of the 12 results papers read in full text or as a preprint, eight show example
  encounters and describe them, and one ([42]) gives an avoidance result with a remark on the rules. The
  precursor of [22] also shows examples.
- **Three give numbers.** [39] and [43] give a success rate for each of three encounter types, over 100 nearly
  identical episodes each, without a numerical criterion. [32] counts violations by program, summed over the
  rules. None of the three gives a rate for each rule, and none states one for holding course and speed
  as the stand-on vessel.
- **None of the field works read gives a rate** ([56] and the precursor of [22]); each describes a few encounters.
- **Length:** the numbers take little space, a table of three rows in [39] and [43] and one column in [32]. The
  examples take one to six pages.
- **Place of Paper 3:** the draft shows snapshots of selected encounters and counts, for being overtaken, how
  often course and speed are held within stated limits (Section 4.2). That is within the practice above, and the
  stated limits are more explicit than the criterion in [39] and [43].
- **Limits of this review:** 12 papers and one precursor cannot stand for the field. The entries marked abstract
  only do not show that a paper has no rate; its text may contain one. The full texts most worth obtaining are
  [9], [30], [40], [5] and the published [32] and [43].

**Sources read online:** abstracts through OpenAlex and Semantic Scholar;
[32] https://arxiv.org/abs/2402.08502; [43] https://arxiv.org/abs/2112.00115;
[5] https://marineinfo.org/id/publication/409155; [48] https://researchonline.ljmu.ac.uk/id/eprint/23970/.
