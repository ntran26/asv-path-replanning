# Chapter 2, v5 corrections (Section 2.5), 2026-12-09

Fact check of `Ch02_literature-review_v5.md`: corrections M1-M2 to Section 2.4 (applied in v4)
and the new Section 2.5, checked against the Paper 2 Introduction, Paper 3 Section 1, the brief,
`REFERENCES.md`, `THESIS_FACTS.md`, `THESIS_PLAN.md` and the publisher or index records of three
sources. Apply the corrections below exactly and save v6. Line numbers refer to v5. Everything
not listed here was checked and stands.

Section 2.4: M1 and M2 are applied as written (v4). No further change.

## Corrections

**N1. Yasukawa: what the MMG method is (line 599-600).** Checked (`REFERENCES.md`,
{Yasukawa, 2015}): the abstract gives no expansion of MMG, so the acronym stays unexpanded and
the method is identified by who proposed it.
- Replace: "The MMG standard method {Yasukawa, 2015} sets out a method for ship manoeuvring
  prediction, including a form for the hydrodynamic forces on the hull."
- With: "The MMG standard method, proposed by a research committee of the Japan Society of Naval
  Architects and Ocean Engineers {Yasukawa, 2015}, combines a manoeuvring simulation model with
  the captive model tests and the analysis that determine its hydrodynamic force coefficients."

**N2. Slawik et al.: marker resolved (line 614-617).** Checked in the abstract (`REFERENCES.md`,
{Slawik, 2024}): the trained controllers were tested on the small-scale vessel Altus-LSA Niriis
in a maritime test basin, and domain randomisation significantly improved performance on that
hardware. Paper 3 is correct here; the Paper 2 sentence that the evaluation "remains in
simulation" is not, so Paper 2 is not followed on this point.
- Replace: "and showed on a small-scale vessel in a test basin that domain randomisation improved
  performance on the real hardware [CHECK: verify in {Slawik, 2024} whether the evaluation
  included the physical vessel]."
- With: "and tested the controllers on a small-scale vessel in a test basin, where training with
  domain randomisation significantly improved performance on the hardware."

**N3. Wang et al. 2023: marker resolved (line 621-623).** Checked in arXiv 2302.08100 (abstract
and Section II-A; `REFERENCES.md`, {Wang, 2023}): a small vessel of 0.90 m × 0.45 m and about
15 kg, field-tested on the Charles River against a nonlinear model predictive controller. The
Paper 2 word "full-scale" is wrong and is not used.
- Replace: "and Wang et al. {Wang, 2023} deployed a learned tracking controller on a vessel in
  natural waters [CHECK: verify the vessel's scale in {Wang, 2023}]."
- With: "and Wang et al. {Wang, 2023} deployed a learned trajectory-tracking controller on a small
  surface vessel in river field tests, where it tracked with lower error than a nonlinear model
  predictive controller."

**N4. What the transfer studies show (line 623-625).** That residual dynamics mismatch "remains
the principal obstacle" is the Paper 2 reading of these studies; none of the checked abstracts
states it. What they do show is that their means of transfer target the dynamics: randomised
dynamics {Slawik, 2024}{Peng, 2018} and training under modelled wind, waves and currents
{Wang, 2023}.
- Replace: "Taken together, these studies indicate that transfer is achievable for this class of
  vessel, while residual mismatch in the dynamics remains the principal obstacle to it."
- With: "Taken together, these studies indicate that transfer is achievable for this class of
  vessel, and the means they use, randomised dynamics and training under modelled disturbances,
  are aimed at the mismatch between the simulated and the physical dynamics."

**N5. The two locations of the gap (line 680-682).** Follows N4.
- Replace: "in residual mismatch of the dynamics for the transfer studies above,"
- With: "in the dynamics for the transfer studies above, whose methods target that mismatch,"

## Facts used and markers

- Facts rows: row 3 to N1 (`REFERENCES.md`, abstract checked); row 9 to N2 (`REFERENCES.md`,
  DFKI record; P3 Section 1.2.4, paragraph 3), without the conflict note; row 11 to N3
  (`REFERENCES.md`, arXiv record); row 12 to N4 (checked abstracts of {Slawik, 2024} and
  {Wang, 2023}; {Peng, 2018} title); row 30 to N5.
- Remove from "Open markers (Section 2.5)": the Slawik conflict, the Wang 2023 `[CHECK]` and the
  MMG item. Keep the Chapter 3 and 5 pointer note and the note on rows 5 and 13. The two
  Section 2.2 `[CHECK]`s (Breivik 2004, Fossen 2003) stay.

## Checked and correct

Paper 2 Introduction: Slawik et al. (distribution of dynamics and sensing parameters; DDPG, PPO
and SAC), Lambert et al., Wang et al. 2022, the shift towards physical platforms with most
evaluations in simulation, Kim et al. (spurious returns and partial occlusion). Paper 3
Section 1.1: target estimation before risk and encounter type, the four stages, occlusion
affecting the encounter classification, navigable limits from charts; Section 1.3: boundaries at
the estimated own-ship pose. Paper 3 Section 1.2.4: Han et al. (claim of compliance reported as
the authors'), Eriksen et al. and Kufoalor et al., Helgesen et al., Lin et al., Wang et al. 2025,
He et al. (with Section 1.2.1 for static and moving obstacles), the earlier static-obstacle trials
and the synthetic-range limit. Titles in `REFERENCES.md`: Fossen 2021, Skjetne et al., Tobin et
al., Peng et al., Kalman, Bar-Shalom et al. `THESIS_FACTS.md`: the vessel model (3-DOF, Fossen
form, MMG-style terms, identified parameters), the Paper 2 basin trials (25 m × 10 m, once in each
of three layouts, every obstacle avoided). `THESIS_PLAN.md`: sensor model in Chapter 3, tracker
in Chapter 5, RQ4 as the last research question. No result of this thesis is stated; the closing
paragraph frames RQ4 without anticipating it. Length: 1,143 words against 1,200; the corrections
add about 40.

## For the candidate

- `REFERENCES.md` lists Kirchner as a fourth author of {Slawik, 2024}; the DFKI record lists
  three (Slawik, Wehbe, Christensen). Confirm against the IFAC-PapersOnLine version.
- Paper 2 (published) describes the Slawik et al. evaluation as remaining in simulation and the
  Wang et al. 2023 vessel as full-scale; neither is repeated in the thesis or Paper 3.
