# Chapter 3, v1 corrections (Sections 3.1-3.4), 2026-12-09

Fact check of `Ch03_vessel-simulation-learning_v1.md`, Sections 3.1-3.4. Checked against:
- the brief and its sources;
- the simulator code (`bluefin/dynamics.py`, `bluefin/ship_model_v3.py`, `bluefin/params_final.json`, `bluefin/fit_model.py`);
- the Paper 3 docx (equation XML);
- the published Paper 2 PDF.

Apply the corrections exactly and save v2. Line numbers refer to v1. Then draft Sections 3.5-3.7
in the same version or the next, as the chat prefers.

**What checked out.** Every number in Table 3.1 matches the identified parameter file. So do:
- the hold-out results, the priors and the steady-turn result in 3.3 (`bluefin_REPORT.md` sections 3-9);
- the Froude figures in 3.1 (0.558/√(9.81 × 1.57) = 0.142; 78.5 m; 7.7 kn);
- the rudder lever, 1.207 m (|−0.8625 + 0.444 × (−0.776)|);
- the Munk coefficient, −59.1;
- the February turns in 3.4.

Paper 2 Table 6 confirms the RPLidar C1, rf2o laser odometry and calm water with no generated
waves or current.

## Corrections

**R1. "Beams" in 3.1 (line 9).** The section also uses "beams" for the LiDAR's 720 beams, so the
same word for the vessel's breadth confuses.
- Replace: "which in a basin 20 beams wide is a substantial share"
- With: "which in a basin 20 vessel breadths wide is a substantial share"

**R2. The race term (line 76).** The square root is correct:
- the simulator computes `k_race * sqrt(max(rpm, 0) / 12)` (`bluefin/dynamics.py`, line 231);
- Paper 3 Eq. (7) has the radical in the Word equation, and the text extraction dropped it.

Changes:
- Delete the [CHECK: square root in the race term; ...] marker and its contents.
- In "Facts used (3.2)", replace the race-term row's "race term form `MASTER_ARTIFACT_FACTS.md`
  §1 [CHECK]" with "race term √(n/12): `MASTER_ARTIFACT_FACTS.md` §1; simulator
  `bluefin/dynamics.py` (checked 2026-12-09)".

**R3. The RPM unit (line 92).** The simulator code records that the vessel's "RPM" is a command
unit on a 0-24 scale, not shaft speed (`bluefin/dynamics.py`, comment at the race term). The
brief keeps "RPM" as the unit; say what it is once.
- Replace: "The propulsion command is in RPM [CHECK: `bluefin_REPORT.md` §2, defect 5, describes
  the vessel's RPM as a command unit on a 0-24 scale rather than shaft speed; confirm the
  wording]."
- With: "The propulsion command is expressed in RPM, as in the earlier study; the unit is the
  setting of the vessel's motor controller, on a scale of 0 to 24, not a measured shaft speed."
- Add to "Facts used (3.2)": "RPM as a 0-24 command setting, not shaft speed: `bluefin_REPORT.md`
  §2; simulator `bluefin/dynamics.py`."

**R4. Weakly identified parameters (line 162).** $X_\delta$ = 0.116 [0, 0.555] also has an
interval wider than its value.
- Replace: "The intervals of $X_{rr}$, $N_{rr}$, $Y_v$, $N_r$ and $k_\mathrm{race}$"
- With: "The intervals of $X_{rr}$, $X_\delta$, $N_{rr}$, $Y_v$, $N_r$ and $k_\mathrm{race}$"

**R5. Where 3.05 L comes from (line 190).** The identification did not impose 3.05 L. It imposed a
band of 1.5 to 4 vessel lengths, and the fit settled at 3.05 L inside it (`bluefin_REPORT.md`
section 7; 3.3 already says this correctly). The brief's wording, "radius 3.05 L imposed as a
constraint", was wrong; this corrects it.
- Replace: "These figures are a prior, not a prediction from data: the radius follows from the
  3.05 L that the identification imposed as a constraint, because the July logs contain no
  sustained turn (Section 3.3)."
- With: "These figures are a prior, not a prediction from data: because the July logs contain no
  sustained turn, the identification constrained the steady radius to between 1.5 and 4 vessel
  lengths, and the fit settled at 3.05 L, or 5.3 m (Section 3.3)."
- In "Facts used (3.4)", replace "Radius 3.05 L imposed as a constraint" with "Radius band 1.5-4 L
  imposed as a constraint; fit at 3.05 L".

**R6. Differential evolution (line 149).** Replace "[REF NEEDED: differential evolution]" with
`{Storn, 1997}` [NEW REF]. Add it to "Facts used (3.3)":
- Entry: Storn, R.; Price, K. Differential evolution – a simple and efficient heuristic for global
  optimization over continuous spaces. *Journal of Global Optimization* 1997, 11, 341–359.
  https://doi.org/10.1023/A:1008202821328.
- Checked 2026-12-09.
- The fit uses this scheme (`bluefin/fit_model.py`: population 64, F = 0.7, CR = 0.9).

**R7. Notes for review (lines 212-220).** Delete the whole block. The notes are resolved as
follows:
1. **Yaw inertia.** Keep $I_z$ = 9.60 kg m² and $m_{33}$ = 10.23 kg m². The simulator uses
   $I_z + J_z$ = 9.6038 + 0.6309 = 10.2347 kg m² (`bluefin/MODEL_EXPLAINED.md`; `bluefin/dynamics.py`),
   and the current Paper 3 draft has corrected its earlier 10.45. Add no note to the text. The
   candidate checks the 10.45 printed in Paper 2 Table 6.
2. **$X_\delta$.** 0.116 is correct (0.1165 in the parameter file). The 0.117 in
   `MASTER_ARTIFACT_FACTS.md` was a rounding slip and is corrected there.
3. **Race term.** Resolved by R2.
4. **RPM.** Resolved by R3.
5. **Superseded July settings.** Agreed: leave them out.
6. **Citations.**
   - Keep [REF NEEDED: Paper 3] until Paper 3 has a key.
   - Keep [REF NEEDED: Froude scaling of ship manoeuvring models]; Paper 3 has the same open
     citation.
   - Differential evolution is resolved by R6.
7. **Table S8.** It stays an open item of the brief. Nothing changes in the text.

## Not changed

- The [PENDING: S1] on the pose reference point (3.1) stays. Paper 3 Section 5.1 has the same
  open item.
- The steady-turn speed ratio stays 0.82 in 3.3, as in `bluefin_REPORT.md`. The 0.83 in
  `FIELD_SESSIONS_PLAN.md` is a separate model prediction; 3.4 quotes no ratio, so nothing
  depends on the difference.
- Word counts are within budget (2,525 against 2,700 for 3.1-3.4).
