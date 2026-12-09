# Chapter 2, v1 corrections (Section 2.2), 2026-12-09

Fact check of `Ch02_literature-review_v1.md` against the repository, the Chapter 2 sources and the
checked records in `REFERENCES.md` section 3. Apply the corrections below exactly and save v2. Line
numbers refer to v1. Everything not listed here was checked and stands.

## Corrections

**K1. Guan and Wang: what was improved (line 54-55).** The title is "improved A-star and dynamic
window approach algorithms": the A-star is the improved part.
- Replace: "for example A-star with an improved DWA {Guan, 2023}"
- With: "for example an improved A-star combined with the DWA {Guan, 2023}"

**K2. Khatib: unconfirmed clause (line 59-61).** The checked records confirm the potential-field
approach for manipulators and mobile robots and its extension to moving obstacles through a
time-varying field; the clause on moving collision avoidance from planning into the control loop
was not confirmed.
- Replace: "Artificial potential fields (APF) were proposed for real-time obstacle avoidance by
  manipulators and mobile robots, moving collision avoidance from high-level planning into the
  control loop; the same paper extended the approach to moving obstacles through a time-varying
  field {Khatib, 1986}."
- With: "Artificial potential fields (APF) were proposed for real-time obstacle avoidance by
  manipulators and mobile robots, and extended to moving obstacles through a time-varying field
  {Khatib, 1986}."

**K3. Attraction and repulsion: marker resolved (line 61-63).** Koren and Borenstein describe the
approach in these terms (introduction, citing Khatib).
- Replace: "and the vehicle follows the resulting virtual force [CHECK: verify in
  {Khatib, 1986}]."
- With: "and the vehicle follows the resulting virtual force {Khatib, 1986}{Koren, 1991}."

**K4. Koren and Borenstein: the four problems (line 63-66).** Checked in the full text: the
abstract reports experiments on a real mobile robot, and Section 5 lists four problems. The draft
merges two of them.
- Replace: "these include trap situations caused by local minima and oscillation between closely
  spaced obstacles and in narrow passages [CHECK: verify in {Koren, 1991}, Section 5; not stated
  in the abstract]."
- With: "the four it identifies are trap situations caused by local minima, no passage between
  closely spaced obstacles, and oscillation in the presence of obstacles and in narrow passages."

**K5. Lyu and Yin: new source accepted (line 67-71).** Checked: the DOI resolves to the Cambridge
Core record; authors H. Lyu and Y. Yin, *The Journal of Navigation* 72(3), 588-608, 2019. Added to
`REFERENCES.md` section 3 as `{Lyu, 2019}`.
- Replace: "Lyu and Yin [NEW REF: Lyu, H.; Yin, Y., 2019, COLREGS-constrained real-time path
  planning for autonomous ships using modified artificial potential fields, The Journal of
  Navigation 72(3), 588–608, doi:10.1017/S0373463318000796]"
- With: "Lyu and Yin {Lyu, 2019}"

**K6. Hansen et al. placed with sampling-based planning (line 93-96).** {Hansen, 2022} assesses
whether Rule 9 applies from manoeuvrability; it is not a planner, and the brief describes it in
Section 2.4. Keep the claim and its two sources (Paper 2 cites both for it), without describing
Hansen et al. here.
- Replace: "Together with work on assessing the narrow-channel rules from vessel manoeuvrability
  {Hansen, 2022}, such studies show that boundary constraints and nearby static structures change
  the decision problem compared with open water, and that confined water calls for methods of its
  own."
- With: "Work on navigation in confined waters emphasises that boundary constraints and nearby
  static structures change the decision problem compared with open water, and that confined water
  calls for methods of its own {Hansen, 2022}{Enevoldsen, 2021}."

**K7. Unsupported generalisation (line 114-116).** No source states that all four limitations
are sharper in confined water; the fourth (rule implementation errors) is not shown to depend on
confinement. The third paragraph already makes the confined-water point for short horizons.
- Replace: "Four recurring limitations nevertheless motivate learning-based alternatives, and each
  is sharper in confined water than in open water."
- With: "Four recurring limitations nevertheless motivate learning-based alternatives."

**K8. What learning can reduce (line 141-142).** Paper 3 groups short horizons with the prediction
assumptions and states that learning can reduce both. With the limitations split into four, the
claim covers the first three.
- Replace: "but it can reduce the first two by learning the response from interaction"
- With: "but it can reduce the first three by learning the response from interaction"

## Markers that stay

- `[CHECK: verify in {Breivik, 2004}]` (line 22) and `[CHECK: verify in {Fossen, 2003}]`
  (line 27-28): the indexed records give no abstract text for either definition. They stay for
  the candidate to confirm in the papers, or the sentences are rewritten with no claim attributed
  to a source beyond its title.

## For later versions

- Abbreviations ASV, COLREGs, LiDAR, DRL and PID are expanded in Section 2.2. Once the chapter
  introduction and Section 2.1 are drafted, each is expanded at its first use in the chapter only.
- Update the "Facts used" rows 12, 13, 15 and 16 to the checked records in `REFERENCES.md`
  section 3, and remove the resolved items from "Open markers".

## Checked and correct

Repository facts: one propeller and a stern rudder (`THESIS_FACTS.md`, Vessel); the look-ahead
course error in the observation (`FORMULATION_EQUATIONS.md`); the two comparators and their
description (`THESIS_FACTS.md`; Chapter 3 placement, `THESIS_PLAN.md`). Literature statements
taken from Paper 3 Section 1.2.1 and 1.2.4 and the Paper 2 Introduction: velocity obstacles, DWA,
the MPC realisations, NMPC with LiDAR, Villa et al., Kim et al., the review sentence with
{Vagale, 2021}{Burmeister, 2021}, and the 855/464/29 figures of {Sánchez-González, 2026}. Authors'
own compliance claims are reported as theirs, as the brief requires. Spelling is
Australian/British. Length: 1,401 words against 1,500.
