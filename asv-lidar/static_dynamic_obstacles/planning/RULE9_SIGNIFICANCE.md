# Narrow channels and Rule 9: significance (Paper 3 and thesis)

Decision 2026-12-10: narrow channels and COLREGs Rule 9 stay in Paper 3 and in the thesis, and
both documents state their significance for a survey mission explicitly. Nothing in the
formulation, the trained policies, the results or the field plans changes; this file governs
wording and motivation only.

The concern it answers: Paper 2 framed the problem as restricted waters but tested a bounded
basin with static obstacles only, and the project is stated as survey (boustrophedon) path
planning turned into multi-leg replanning. A reader can ask why a survey vessel needs narrow
channels. The argument below is the answer, and it is given in the Introduction of Paper 3, in
thesis Chapter 1 and again where the encounter rules are defined.

## 1. The significance argument

1. **Surveys are run where channels are.** The IHO survey standard names harbours, berthing
   areas, fairways and channels as the areas that need its most demanding survey orders (S-44
   Ed. 6, sections 1.4-1.6). Uncrewed surface vessels already survey harbour waters, including at
   a harbour master's request (Specht and Sliwinska 2024), and ASV survey operations range into
   harbour areas and traffic channels (Schmidt 2020). These are the places where a survey vessel
   shares a narrow channel with traffic. A survey vessel proceeding along the channel is subject
   to Rule 9 like any other vessel.
2. **The legs follow the channel.** In a trafficked channel the survey lines run along its axis;
   cross-channel lines conflict with traffic and with Rule 9(d). The multi-leg replanning
   problem and the channel geometry are therefore one problem: each leg is a reach of the
   channel, and the encounters happen on the leg.
3. **Rule 9(b) fits the vessel.** A vessel under 20 m shall not impede the passage of a vessel
   that can safely navigate only within the channel. The survey ASV is far below 20 m. This is
   the anchor for the formulation's crossing convention (the own ship acts in every crossing,
   whichever side the target comes from). Two qualifications are always stated with it:
   - "not to impede" is a duty to act early and leave room; the formulation implements it as
     giving way;
   - the other vessel's own duties under the steering rules remain; the formulation simplifies
     by placing the burden on the own ship.
   Neither qualification is tied to a rule number (decision 2026-12-10, section 1a).
4. **"Narrow" is defined for this vessel, not in law.** Rule 9 gives no width. The operational
   definition: a channel is narrow for the vessel when the vessel cannot reverse course by a
   steady turn within it. The identified steady-turn radius is 3.05 L (5.3 m), a turning
   diameter of about 10.6 m; the test channels are 7.5-10 m nominal (at least 6.85 m), so
   nearly all are narrower than the turning diameter. The ratio carries over to full-size
   ships. The basin's navigable width (9.2 m) lies in the same range, which is why the
   crossing convention is also applied in the basin (A17).
5. **It is the step after Paper 2.** Paper 2 handled restricted water without traffic; Paper 3
   adds traffic, and Rule 9 is the rule that governs traffic in restricted water.
6. **It fills a stated gap.** A survey of collision-avoidance research found that most methods
   cover only overtaking, head-on and crossing in free water, that decision-making in
   lane-oriented areas such as narrow channels is seldom addressed, and that handling narrow
   channels and fairways is needed (Burmeister and Constapel 2021). Cite the finding, not their
   rule numbers: the review labels narrow channels R10 and traffic separation schemes R9, the
   reverse of the COLREGs.

## 1a. Rules cited

Decision 2026-12-10: the papers cite only the rules embedded in the training baseline
(`src/encounter.py`, `src/reward/terms.py`, `src/targets.py`, `src/corridor.py`):

| Rule | As the formulation encodes it |
| --- | --- |
| 8 | action to avoid collision: early action (8(a)), a large, readily apparent alteration (8(b), resolved against path keeping by the reward), keep clear until finally past (8(d)), slow down when an alteration is not possible (8(e), `U_ref_eff`) |
| 9 | narrow channels: starboard station (9(a)), small vessel not to impede (9(b)), crossing targets are not channel users (9(d)), overtaking in the channel (9(e)) |
| 13 | overtaking: keep clear of the vessel overtaken |
| 14 | head-on: alter to starboard, subject to width |
| 15, 16 | crossing and give-way: give way, from either side under 9(b) |
| 17(a)(i) | being overtaken: hold course and speed |

Not cited for now: Rule 3(g) (restricted in ability to manoeuvre) and Rule 8(f) (meaning of
"not to impede"). Rules 17(a)(ii), 17(b) and 18 stay out of scope as before.

## 2. Limits stated with it

- Field trials are in the basin only; parallel-walled channels with the starboard (9(a)) offset
  are tested in simulation only.
- Whether and how the COLREGs apply to uncrewed vessels is still being settled at the IMO. The
  regulatory scoping exercise (MSC.1/Circ.1638) keeps the COLREGs in their current form as the
  reference point and lists the gaps as terminology, lights, shapes and sound signals, and the
  role of the master and responsible person. Schmidt (2020) adds that no ASV can comply with the
  COLREGs as written for human operators, only with their spirit; this matches "COLREGs-aware".
- No legal applicability of Rule 9 at model scale, and no channel width as a legal criterion
  (unchanged from `PAPER3_CLAIMS_AND_TABLES.md` section 3). Behaviour is "COLREGs-aware", not
  "compliant".

## 3. Where it goes

| Document | Place | Content |
| --- | --- | --- |
| Paper 3 | Section 1 (Introduction) | one paragraph: points 1, 2 and 5 |
| Paper 3 | Section 2.2 (encounter rules) | point 3 with both qualifications; point 4 |
| Paper 3 | Section 6.2 (limitations) | the limits of section 2, briefly |
| Thesis | Chapter 1 | points 1, 2, 5 and 6 as motivation, with the limits of section 2 (Section 1.1); C1 unchanged |
| Thesis | Chapter 2 (Rule 9 literature section) | Rule 9 and the encounter rules of section 1a; ASV survey practice; IMO scoping; the gap (point 6) |
| Thesis | Chapter 3 | the turning diameter beside the steady-turn radius (point 4) |
| Thesis | Chapters 4 and 5 | channel as a reach of the survey leg (4); point 3 where the crossing convention is defined (5) |
| Thesis | Chapter 7 (discussion) | the limits of section 2, and channels narrower than tested |

Paper 3 keeps Meyer-level density: the Introduction paragraph is four or five sentences, and
Section 2.2 adds no more than a short paragraph.

## 4. Sources

Read 2026-12-10 (text extracted from the PDFs); copies in `PhD/3 Second Journal Paper - Dynamic
Obstacle/Reference/` under the file names below.

| Point | Source | File | What it supports |
| --- | --- | --- | --- |
| 3 | IMO, COLREGs 1972 summary page (imo.org) | `IMO_COLREGs_summary_page.pdf` | quotes Rule 9(a), 9(b) and 9(d). **Not the rules' full text** |
| limits | IMO (2021), MSC.1/Circ.1638 | `IMO_2021_MSC.1-Circ.1638_MASS_scoping.pdf` | COLREG stays the reference point at every degree of autonomy; gaps in terminology, lights, shapes, sound signals, role of master |
| 1, limits | Schmidt, V. (2020), Hydrographic survey with autonomous surface vehicles, International Hydrographic Review, Nov. 2020, pp. 189 ff. | `Schmidt_2020_IHR_ASV_hydrographic_survey.pdf` | harbour areas and traffic channels as ASV survey settings; "spirit of COLREGs". Its Rule 3 discussion is not used (section 1a) |
| 1 | Specht, C.; Sliwinska, D. (2024), Hydrographic inspection using a USV of a harbour bottom deepened by the periodic actuation of SAR vessel propellers, Remote Sensing 16, 2522, doi:10.3390/rs16142522 | `Specht_Sliwinska_2024_RemoteSens_USV_harbour.pdf` | USV survey of a marina harbour at the Harbour Master's request (Gdansk). A marina, not a trafficked channel: cite it for USVs in harbour survey only |
| 1 | IHO (2020), S-44 Standards for Hydrographic Surveys, Edition 6.0.0, September 2020 | `IHO_2020_S-44_Ed6.0.0.pdf` | harbours, berthing areas, fairways and channels as Order 1a and Special Order areas. A later edition (6.1.0 or 6.2.0) may exist: confirm the current one before citing |
| 6 | Burmeister, H.-C.; Constapel, M. (2021), Autonomous collision avoidance at sea: a survey, Frontiers in Robotics and AI 8, 739013 | `Burmeister_Constapel_2021_FrontRobotAI_survey.pdf` | narrow channels seldom addressed; handling them is needed |

Rules are cited by number to the COLREGs (IMO 1972, as amended). The official text is
preferred before any rule is quoted beyond the summary page's Rule 9 wording; the IMO
consolidated edition is sold, and a free government publication of the full International Rules
would also serve. The US 33 CFR 83 text is the Inland Rules and does not serve.
Dropped: USACE EM 1110-2-1003 (not obtained; S-44 and Schmidt cover point 1) and the Steamship
Mutual guidance (optional). Trade-press reports are background only and are not cited.
