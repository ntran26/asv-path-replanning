# Ship model review after AW33 (thesis Sections 3.2–3.4, 3.7, Table 3.1, Appendix A; Paper 3 Section 2.1.2)

Date: 2026-12-27. Read-only review. No Word file, log or code was changed.

## Sources read

- **Thesis.** `PhD/0 Thesis/Thesis_master.docx`, last written 27/12/2026 02:29, read from a temporary copy with all tracked changes accepted (deletions dropped, insertions kept).
- **Paper 3.** `PhD/3 Second Journal Paper - Dynamic Obstacle/Revision/Paper3_condensed_Z_tracked.docx`, last written 27/12/2026 02:22, read the same way.
- **Equations.** Read from the Office Math markup, with accents, radicals and fractions kept.
- **Code and results.**
  - Model and simulator: `src/ship.py`, `src/constants.py`, `src/env.py`, `src/curriculum.py`, `src/emergency_stop.py`.
  - Model sources: `bluefin/dynamics.py`, `bluefin/ship_model_v3.py`, `bluefin/params_final.json`.
  - Fit and tests: `bluefin/simulate.py`, `bluefin/fit_final.py`, `bluefin/acceptance.py`, `bluefin/validation.json`.
  - Reports: `bluefin/REPORT.md`, `bluefin/REVIEW.md`, `bluefin/MODEL_EXPLAINED.md`, `bluefin/explain/explain_numbers.txt`, `bluefin/feb2026/REPORT_FEB2026.md`, `bluefin/feb2026/feb_analysis.txt`.
  - Bridge: `field_deployment/DYNAMIC/p3_bridge.py`.
- **Recomputation.** Derived values were recomputed in scratch scripts that are not in the repository.
  - Bootstrap percentiles and ranges: `numpy.percentile` over the 28 vectors in `params_final.json`.
  - Steady turns: `simulate.steady_turn`, 30 s from rest, at a 0.1 s step. The same results came from `src/ship.ShipModel` with 0.05 s sub-steps.
  - Prior penalty: for the nominal model and the 28 vectors.
  - Correlations across the 28 vectors.
  - Analytic steady speeds, (n/12)·√(T12/Xuu).
  - Braking force and deceleration.
  - Delay sub-step counts.
  - Acceptance test A5 at spread 1.0 and 1.5.

Severity:
- **major**: a statement that is wrong, or that a reader with the code or the cited method would find wrong;
- **minor**: imprecise or incomplete, but not wrong in substance;
- **nit**: wording or presentation.

## Findings

### S-1. February turn figures (major, no decision)

- **Location:** thesis Section 3.4, second paragraph.
- **Current text:** "Full-rudder turns made under radio control in February 2026 and logged on the vessel had a radius of 2.4 m at 0.85 m/s and 3.9 m at 1.34 m/s, both at about 19°/s. … they suggest that the vessel turns about twice as fast as the model".
- **Problem:**
  - The starboard turn settled at 1.32 m/s, not 1.34 m/s; 1.34 m/s is the speed at the entry to the port turn.
  - Both settled rates are about 20°/s (20.2 and 19.6°/s), not 19°/s.
  - "About twice as fast" holds for the port turn only. At the same speed, the model's yaw rate is lower by a factor of 2.2 to port and 1.4 to starboard.
  - The two turns are on opposite sides, so the radii differ by side as well as by speed.
- **Evidence:** `bluefin/feb2026/REPORT_FEB2026.md` lines 24–28, 82–84 and 99–100; `feb2026/feb_analysis.txt` lines 73–74. Port turn: U/r = 2.42 m, circle fit 2.42 m, 20.2°/s, 0.85 m/s, model 9.2°/s at that speed. Starboard turn: U/r = 3.85 m, circle fit 3.93 m, 19.6°/s, 1.32 m/s, model 14.0°/s.
- **Proposed text:** "…had a radius of 2.4 m to port at 0.85 m/s and 3.9 m to starboard at 1.32 m/s, both at about 20°/s. … they suggest that the vessel turns faster than the model, by a factor of 2.2 to port and 1.4 to starboard at the same speed, and that its measured circles will lie well inside the model's (Figure 3.2)."

### S-2. "None as tight as the radio-control turns" (major, no decision)

- **Location:** thesis Appendix A.6, the sentence after Table A.4.
- **Current text:** "The bootstrap vectors therefore reach tighter turns than the nominal model, though none as tight as the radio-control turns of Section 3.4."
- **Problem:** By radius this is false.
  - At 12 RPM the tightest vector turns on 3.07 m, which is inside the 3.9 m starboard turn.
  - At 6 RPM one vector turns on 2.25 m, which is inside the 2.4 m port turn.
  - What none of them reaches is the turn *rate*.
- **Evidence:** recomputed full-helm turns over the 28 vectors:

  | RPM | Yaw rate | Radius u/r | Speed ratio |
  | --- | --- | --- | --- |
  | 12 | 10.00–13.51°/s | 3.07–5.31 m | 0.56–0.83 |
  | 6 | 5.00–8.10°/s | 2.25–5.26 m (1.31–3.05 LOA) | 0.56–0.83 |

  The February turns ran at 19.6–20.2°/s (S-1).
- **Proposed text:** "The bootstrap vectors therefore reach tighter turns than the nominal model, but none turns as fast as the vessel did under radio control: the fastest full-helm turn among them is 13.5°/s at 12 RPM, against about 20°/s in the turns of Section 3.4."
- **Optional:** fill the dashes of Table A.4 at 6 RPM from the values above. Training runs around 6 RPM, so this is the spread the policy saw.

### S-3. Correlation of kR, Nr and Nuv (major, no decision)

- **Locations:**
  - thesis Section 3.3, last paragraph: "kR, Nr and Nuv are strongly correlated, because all three scale the yaw response";
  - Section 3.7: "Several intervals are wider than the parameter's own value, and kR, Nr and Nuv move together";
  - Appendix A.3, by reference to Section 3.3;
  - Paper 3 Section 2.1.2: "Several hull parameters are weakly identified and correlated, as their wide intervals in Table 1 show".
- **Problem:** Across the 28 bootstrap vectors only Nr and Nuv are strongly correlated. kR is almost uncorrelated with either. The claim goes back to `REPORT.md` section 8, which states it without a computation. In the Paper 3 sentence, wide intervals do not show a correlation.
- **Evidence:** Pearson correlation over the 28 vectors of `params_final.json`:

  | Pair | Correlation |
  | --- | --- |
  | Nr–Nuv | +0.81 |
  | kR–Nr | −0.13 |
  | kR–Nuv | −0.17 |

- **Proposed text:**
  - **Thesis 3.3:** "…and Nr and Nuv are strongly correlated across the bootstrap (correlation coefficient 0.81); together with kR they set the yaw response."
  - **Thesis 3.7:** "…and Nr and Nuv move together."
  - **Paper 3:** "Several hull parameters are weakly identified, as their wide intervals in Table 1 show, and the linear yaw damping and the drift moment are strongly correlated across the bootstrap, which is why…"

### S-4. Parameters at the bounds of the search (major, no decision)

- **Location:** thesis Appendix A.3, paragraph after Table A.2.
- **Current text:** "Two parameters also touch the bounds of the search: the fit of Nuv lies close to its lower bound, and δ̇max reaches its upper bound in two of the 28 vectors."
- **Problem:** Incomplete.
  - The fit itself has δ̇max = 2,984.7 against a bound of 3,000 °/s. That is within 1 % of the range, which `fit_final.py` flags as "at bound".
  - Xrr, Xδ, Yv, krace, Nr and Nrr all reach their lower bound of zero in some bootstrap vectors.
  - Xvv reaches 59.22 against a cap of 60.
  - `REVIEW.md` section 4 counts seven of the fifteen free parameters within 3 % of a bound at the fit, and Nuv at 1.8 % of the range from its bound.
  - Later refits moved Nuv off the bound (to about −47; `REVIEW.md` section 8.3). So the bound shaped Nuv, and through it the yaw trio. The refits themselves stay out of the thesis.
- **Evidence:**
  - Bounds: `bluefin/fit_final.py` lines 37–55, 185.
  - Ranges: `params_final.json` and Table A.2's own Range column (zeros for six parameters; Xvv up to 59.22).
  - `REVIEW.md` lines 154–162.
- **Proposed text:** "Several values lie on the bounds of the search. Xrr, Xδ, Yv, krace, Nr and Nrr reach their lower bound of zero in some bootstrap vectors, which is a physical limit. δ̇max lies at its upper bound in the fit and in two of the 28 vectors, which is immaterial because the rate limit never binds. Nuv lies within 2 % of the range from its lower bound, so its value, and with it those of Nr and kR, is set partly by the search range and not only by the data."

### S-5. Wilcoxon p-value one-sided; two near-ties (major, no decision)

- **Locations:** thesis Section 3.3, third paragraph ("…in all six runs (Wilcoxon p = 0.016)"); Appendix A.7, after Table A.7 ("its heading error at 3 s is lower in all six runs (Wilcoxon signed-rank test, p = 0.016)").
- **Problem:** With n = 6 and all differences of one sign, p = 1/64 = 0.016 is the exact *one-sided* value; the two-sided value is 0.031. In two of the six runs the improvement is 0.15° and 0.16° on errors of about 13° and 6.6°.
- **Evidence:** `bluefin/validation.json` `v3_holdout`: p = 0.015625; per-run 3 s heading errors v2 against v3: 8.97/6.70, 12.99/12.84, 10.59/6.14, 9.91/7.76, 6.73/6.57, 5.97/5.47. `REVIEW.md` lines 144–148.
- **Proposed text:** "…lower in all six runs, by less than 0.2° in two of them (one-sided Wilcoxon signed-rank test, p = 0.016)". Section 3.3 can state "one-sided" and leave the ties to A.7.

### S-6. Command limiter of the bridge (major, no decision)

- **Locations:**
  - Paper 3 Section 2.1.2: "The vessel's bridge also limits the rudder command to 20°/s, which the simulation does not apply."
  - Thesis Table 3.1, row "Bridge rudder limiter": "the 20°/s command limiter of the vessel's bridge, not applied in simulation".
  - Thesis Table A.3, row "Bridge rudder limiter": "50 % of full deflection per second (20°/s), not applied in simulation".
- **Problem:** The deployment bridge of the trials issues the rudder command unlimited and refuses to run with the limiter on. The limiter belonged to the July bridge. The Paper 3 sentence, in the present tense, is false. The two thesis rows read as if the trial bridge limits. Section 3.2 has it right ("The command limiter of the earlier bridge").
- **Evidence:** `field_deployment/DYNAMIC/p3_bridge.py` line 27 ("with no limiter (`RUDDER_COMMAND_LIMIT = False`)"), lines 481–482 and 528–529 (error if the limiter is on); `src/constants.py` `RUDDER_COMMAND_LIMIT = False`; `bluefin/REVIEW.md` section 8.4.
- **Proposed text:**
  - **Paper 3:** "The bridge of the previous study limited the rudder command to 20°/s; neither the simulation nor the bridge of this study applies that limit."
  - **Thesis Table 3.1:** "Rudder command limiter | 20°/s on the bridge of the earlier study; applied neither in simulation nor by the deployment bridge (Section 6.1.4)".
  - **Thesis Table A.3:** the same wording in the Value column: "50 % of full deflection per second (20°/s) on the earlier bridge; not applied in simulation or on the deployment bridge".

### S-7. Rate limiter in the identification logs (minor, no decision)

- **Locations:**
  - thesis Section 3.3, first paragraph ("the rudder command actually transmitted, which had passed the bridge's rate limiter");
  - Section 3.3, fourth paragraph ("Because the bridge already limited the rate of the command (Table 3.1), the servo's own rate cannot be identified unless it is slower than that limit");
  - Appendix A.7 ("Each run was replayed with the rudder command that had actually been transmitted, after the bridge's rate limiter").
- **Problem:** The limiter was active in most July runs, not all: 8 of the 19 logs never had it.
- **Evidence:** `bluefin/REPORT.md` section 1.1 ("The rate limiter was live for most runs"; `limited_rudder` equals the transmitted value in 100 % of samples); `REVIEW.md` lines 340–344.
- **Proposed text:**
  - **3.3, first paragraph:** "…which in most runs had passed the bridge's rate limiter".
  - **3.3, fourth paragraph:** "Because the bridge limited the rate of the command in most of the logged runs…".
  - **A.7:** "…the rudder command that had actually been transmitted, after the bridge's rate limiter where it was active."

### S-8. Acceptance test "Actuator and timing equal to those of the vessel's bridge" (major, no decision)

- **Location:** thesis Table A.6, last row ("Actuator and timing equal to those of the vessel's bridge | pass").
- **Problem:** What test A7 actually checks:
  - the identification simulator `bluefin/vessel_sim.VesselSim` *can* apply a 50 %/s command limit and can be run without it;
  - the transport delay is positive;
  - a one-frame-stale observation can be produced.

  The training simulator applies neither the limiter (Table 3.1, Table A.3) nor a stale pose, and the deployment bridge has neither (S-6; `REVIEW.md` section 8.4: the bridge now waits for each frame's own pose). The row as written contradicts Table A.3.
- **Evidence:** `bluefin/acceptance.py` lines 160–185; `src/constants.py` `RUDDER_COMMAND_LIMIT = False`.
- **Proposed text:** "Actuator chain: transport delay present; the earlier bridge's command limiter and stale pose reproducible when enabled | pass". Alternatively, drop the row and write "six tests" in Section 3.3, with the reason in a sentence.

### S-9. Yaw inertia in Paper 3 Table 1 (major, decision needed)

- **Location:** Paper 3 Table 1, row "Yaw moment of inertia | Iz | 9.60 | kg m²". Also Paper 3 Section 2.1.2: "its mass and added masses are those of [13]".
- **Problem:**
  - The thesis deleted the same row in AW13 because the value has no citable source.
  - Iz enters no equation.
  - The published Paper 2 gives 10.45 + 0.63 = 11.08 kg m² for the effective yaw inertia, whereas the model uses m33 = 10.23 kg m².
  - The 9.60 is the earlier manoeuvring model's value (9.6038 + 0.6309 = 10.2347; `MODEL_EXPLAINED.md` line 75), which neither text may name.
  - "Added masses" in Paper 3 also covers the yaw added inertia, which is not that of [13].
- **Evidence:** `WORD_MASTER_LOG.md` AW13; `bluefin/dynamics.py` `IZ_JZ = 10.2347`.
- **Proposed text:**
  - Delete the Iz row of Paper 3 Table 1.
  - Change Section 2.1.2 to "its mass and its added masses in surge and sway are those of [13]; the effective yaw inertia and the rudder and hull-interaction constants are held fixed", as thesis Section 3.2.
- **Decision for the user:** whether the thesis or Paper 3 should note that m33 differs from the 11.08 kg m² of Paper 2. The AW13 wording did; the AW26–AW31 wording does not. A reader who compares the two papers will find the difference.

### S-10. Rudder sway force and the MMG form (major, decision needed)

- **Locations:**
  - thesis Eqs. (3.3b), (3.3c), (A.2);
  - Section 3.2: "with hydrodynamic and rudder terms of the form used in the MMG standard method" and "its yaw moment acts at the effective lever |xR+aHxH|";
  - Paper 3 Eqs. (5b), (5c).
- **Problem:** The equations reproduce the code faithfully. Because of the absolute value, however, the rudder's sway force and its yaw moment have the same sign, so the force acts as if 0.836 m *ahead* of midship.
  - In the MMG form of Yasukawa and Yoshimura (2015), N_R = −(xR + aH xH) F_N cos δ with xR + aH xH = −1.207 m, so the force acts aft and the two have opposite signs.
  - An examiner who checks the cited method against Eq. (3.3c) will see the difference.
  - The trained model is what it is: this is a description question, not a code change.
- **Evidence:** `bluefin/dynamics.py` lines 282 and 288; `bluefin/explain/explain_numbers.txt`, "Rudder geometry and the sign of the rudder sway force"; `MODEL_EXPLAINED.md` section 4. At full helm at 12 RPM, a stern-acting force would leave the hull 15.65 N of sway force to supply instead of 6.20 N.
- **Options:**
  - (a) Keep the equations and add one sentence after Eq. (3.3): "The rudder's side force enters with the sign of its yaw moment, so that it acts as if ahead of midship; kR and the sway damping were identified with this form, and the calibration refit tests the MMG sign (Appendix A.8)."
  - (b) Keep the equations and narrow the claim in the first sentence of Section 3.2 to "hydrodynamic terms of the form used in the MMG standard method", with the rudder terms described as the model's own.
  - (c) Leave as is. Not recommended.

  Paper 3 would follow the same choice.

### S-11. Reverse thrust labelled only as assumed (minor, decision needed)

- **Location:** thesis Table A.3, row "Reverse thrust" ("Assumed: no identification run commanded astern"); Section 3.3, "Reverse thrust" item.
- **Problem:** True for the identification data. However, the February radio-control logs, which Section 3.4 already uses as an indication, show full reverse braking at 15–19 N (mean 16.8 N). That is 0.26 of T(24), the weak end of the two models of Appendix F; the simulator's assumption gives 32.1 N.
- **Evidence:** `bluefin/feb2026/REPORT_FEB2026.md`, section on the thrust curve and reverse; notes file `vessel_model_2026-11-24.md`.
- **Decision for the user:** whether Section 3.3 or Appendix A.4 should mention this indication, as Section 3.4 does for the turns. Suggested, if yes: "Radio-control logs of February 2026 suggest a braking force near the weak model of Appendix F."

### S-12. Path-length error reported as a signed mean (minor, no decision)

- **Locations:** thesis Section 3.3, third paragraph, and Appendix A.7 ("the mean error in path length is −0.79 m on a measured 20.9 m").
- **Problem:** The signed mean benefits from cancellation: run 1 is +2.91 m and the other five are negative. The mean absolute error is 1.76 m.
- **Evidence:** `validation.json` `v5_holdout.v3_err` = +2.91, −2.28, −2.12, −1.30, −1.15, −0.79; mean −0.79, mean absolute 1.76; `REVIEW.md` lines 150–153.
- **Proposed text (A.7):** "…the mean error in path length is −0.79 m, and the mean absolute error 1.76 m, on a measured 20.9 m". Section 3.3 can keep the signed figure or switch to the absolute one.

### S-13. Fitted-run limits not stated in full (minor, no decision)

- **Location:** thesis Appendix A.7, last paragraph ("Two limits of the fit follow from Table A.7…").
- **Problem:** On the fitted runs, the frozen heading also beats the model at 10 s (19.28° against 21.22°) and over the free run (34.01° against 37.77°). The paragraph names this only for the held-out free run.
- **Evidence:** Table A.7 itself; `validation.json` `v1_train`.
- **Proposed text:** "…and over the free run no predictor improves on the frozen heading, on either set of runs; on the fitted runs this already holds at 10 s."

### S-14. Radius definition and caption of Table A.4 (minor, no decision)

- **Location:** thesis Table A.4 and its caption ("Steady values after 30 s at constant command from rest"); Section 3.4 radii; Table A.5 "Turning radius at full helm".
- **Problem:**
  - The radius is surge speed over yaw rate (u/r), as in the fit's prior. With speed over ground over yaw rate (U/r), the full-helm radius at 12 RPM is 5.34 m (3.09 LOA), not 5.25 m.
  - The February radii of Section 3.4 and Figure 3.2 are U/r, or a circle fit.
  - The straight-line speeds in the table (0.558 and 1.116 m/s) are the thrust-equals-drag values. After 30 s from rest the speed is 0.556 m/s at 6 RPM.
- **Evidence:** `bluefin/simulate.py` `prior_penalty` (radius = u / r / L); recomputed, 12 RPM full helm: u/r = 5.253 m, U/r = 5.338 m; 6 RPM: 5.168 and 5.253 m.
- **Proposed caption:** "Steady values after 30 s at constant command from rest, with the radius taken as surge speed over yaw rate; straight-line speeds are those at which thrust equals drag." The 1.6 % difference does not change any conclusion.

### S-15. Nomenclature entry for Iz (minor, no decision)

- **Location:** thesis Nomenclature, row "m, Iz | Mass and yaw moment of inertia | Table 3.1".
- **Problem:** Iz is no longer in Table 3.1 or any equation since AW13; the row points to nothing.
- **Proposed text:** "m | Mass | Table 3.1".

### S-16. Square root of a negative setting (nit, no decision)

- **Location:** thesis Eqs. (3.5) and (A.4); Paper 3 Eq. (7): k_race √(n/12).
- **Problem:** Under the astern command of the safety layer n < 0, and the root is undefined. The code uses √(max(n, 0)/12), and Eq. (A.5) already writes max(n, 0) for the thrust.
- **Evidence:** `bluefin/dynamics.py` line 231.
- **Proposed text:** k_race √(max(n,0)/12) in Eq. (A.4) at least.

### S-17. Jitter "keeps its sign" (nit, no decision)

- **Location:** thesis Section 3.7 ("and keeps its sign") and Appendix A.6 ("and is kept from changing sign").
- **Problem:** A jittered value that would cross zero is set to zero. This happens to the parameters whose bootstrap vectors reach zero.
- **Evidence:** `bluefin/ship_model_v3.py` line 170.
- **Proposed text:** "and is clipped at zero rather than changing sign".

### S-18. m33 rounded two ways (nit, no decision)

- **Location:** thesis Table A.1 "10.235"; Table 3.1 and Paper 3 Table 1 "10.23".
- **Evidence:** `dynamics.py` `IZ_JZ = 10.2347`.
- **Proposed text:** 10.23 kg m² throughout.

### S-19. Rudder area ratio (nit, no decision)

- **Location:** thesis Section 3.3 and Appendix A.7 ("a hull with a rudder area ratio of 2.7 %").
- **Problem:** 2.7 % is A_R / (LOA d). On the usual base, Lpp d, it is 3.0 %.
- **Evidence:** 0.0091 / (1.725 × 0.193) = 2.73 %; 0.0091 / (1.57 × 0.193) = 3.00 %.
- **Proposed text:** "a rudder area of 2.7 % of the product of length overall and draft", or 3.0 % on Lpp.

### S-20. Wider-spread randomisation test (pending)

- **Location:** thesis Appendix A.6, second paragraph ("…whereas with the spread enlarged by half, two of 12 gave unphysical vessels"); Section 3.7 ("12 of 12 passed").
- **Status: confirmed, no change needed.** No record of the enlarged-spread run was found in `REPORT.md`, `REVIEW.md` or `MODEL_EXPLAINED.md`, so test A5 (`bluefin/acceptance.py` `a5_randomisation`, seed 0) was rerun for this review. At spread 1.0, 12 of 12 draws were usable; at spread 1.5, 10 of 12, so two of 12 failed. Both statements in the text are reproduced. The source of record is now this rerun, so the main session may wish to note it in the log.

## Checked and found correct

- **Equations.** Thesis Eqs. (3.1)–(3.8) and (A.1)–(A.6) against `dynamics.py`, `ship.py` and `env.py`:
  - kinematics with max(u, 0);
  - the three force balances, term by term, including the Munk moment (m11 − m22)uv and the even cross-flow terms;
  - F_N with axial inflow only;
  - u_R with the 0.05 m/s floor;
  - α_R = δ − atan2(v + lR r, u_R);
  - thrust T12 (n/12)² (the low-speed boost exists in the code with t_boost = 0 in the fit and in all 28 vectors, so it is inactive);
  - the exact lag with the rate clamp and the angle clamp;
  - the delay as round(τd/h) sub-steps, with the queue filled with the first command;
  - RK4 with the rudder at its mid-step value;
  - state limits, then braking.
- **Action mapping and signs.** δc = −δmax aδ, with δ positive to port and positive aδ to starboard. nc = clip(6 + 6an, 0, 12) is the final propulsion stage (`curriculum.PROPULSION_STAGE = 4`, `constants._RPM_STAGES_AT_12[4]`).
- **Paper 3 against the thesis.** Paper 3 Eqs. (2)–(8) are identical to the thesis in form, symbols and signs, including the accents. Paper 3 Tables 1 and 6 agree with thesis Table 3.1 in every value except the Iz row (S-9).
- **Fixed parameters (Table A.1 and Table 3.1).** LOA 1.725, Lpp 1.57, B 0.50, draft 0.193, m 64.55, added masses 3.662 and 62.737, m11 68.21, m22 127.29, m33 10.23, m11 − m22 = −59.07, ρw, AR, fα 2.693, wR, lR −0.777, aH 0.444, xH, xR = −LOA/2, |xR + aH xH| = 1.207 m, δmax 40°.
- **Identified parameters (Tables 3.1, A.2 and Paper 3 Table 1).** Every fit value, every 5 % and 95 % bound (`numpy.percentile` reproduces the stored intervals), every range over the 28 vectors, every search bound and every unit.
- **Derived values.**
  - Uref = 0.558 m/s at 6 RPM; 1.116 m/s at 12 RPM; the 28-vector range at 6 RPM 0.518–0.608 m/s.
  - Full-helm yaw rates 2.22/4.98/7.71/10.00°/s at 12 RPM and 1.12/2.52/3.90/5.06°/s at 6 RPM.
  - Full-helm radius 5.25 m at 12 RPM, which is 3.05 LOA (5.253/1.725 = 3.045), and 5.17 m (3.00 LOA) at 6 RPM; diameter about 10.5 m.
  - Speed ratio 0.82 at both settings.
  - Over the 28 vectors at 12 RPM: full helm 10.0–13.5°/s and radius 3.07–5.31 m (1.78–3.08 LOA).
  - Braking 0.5 T(24) = 32.1 N, deceleration 32.12/68.21 = 0.47 m/s² before drag.
  - Delay 15 sub-steps at the fit and 12–16 over the bootstrap range.
  - Froude number on Lpp 0.142.
- **Priors.** The penalty is zero for the nominal model and for every one of the 28 vectors, so "every bootstrap vector satisfied … its manoeuvring constraints" holds. Table A.5 bands and the nominal values match. The full-helm rate is at the lower edge, 10.00°/s.
- **Objective (A.7).**
  - The mean of six terms: windows at 3 s and 10 s with resets of heading, position, yaw rate and surge; free run scaled by 4; p90 of |r|; IQR of drift; prior with weight 10.
  - Scales 10° and 1 m.
  - Three starts; local polish.
  - Objective 1.041.
  - Bootstrap re-optimised locally from the optimum.
- **Table A.7.** Every held-out and fitted-run value against `validation.json`; KS 0.171; drift standard deviation 4.78° against 5.68°.
- **Signal quality and data.** 0.34°, 0.026 m, +2.2° and IQR 7.8° (`REPORT.md` section 3); 20 runs, 14 fitted and 6 held out; 18 of 20 at 12 RPM; 1.14 m/s median at 12 RPM (`constants.U_REF_LOG_MEDIAN`).
- **Table A.3 rows.**
  - h = 0.05 s and the 0.5 m drift of a 0.1 s step;
  - state limits 5 m/s, 3 m/s, 160°/s;
  - least inflow 0.05 m/s;
  - reverse efficiency 0.5 with no delay;
  - full astern at −24 as the linear S2 map (`emergency_stop.s2_to_rpm`);
  - surge clipped at zero.
- **Randomisation (3.7, A.6, Paper 3 Table 6).**
  - Two of 28 vectors, drawn independently with replacement.
  - λ uniform on [0, 1].
  - Jitter 0.05 of the bootstrap standard deviation.
  - Spread scale 1.0 (`VESSEL_RANDOMISATION_SCALE`).
  - Drawn at every reset (`env.py` line 186).
  - All identified parameters, the actuator among them; the fixed constants not randomised.
- **Appendix F.** It does give the two reverse-thrust models that Table A.3 and A.4 refer to: weak, 25 % with a 0.75 s delay; strong, 50 % with no delay.
- **Labels.**
  - "Derived" (m11, m22, m11 − m22, the lever) and "Geometry" (xR) are true.
  - "Held fixed, not identified" is true for m33, AR, fα, wR, lR, aH and xH: none is in the parameter vector, the fit or the randomisation.
  - "Assumed" is true for ρw, the reverse efficiency and full astern at −24.
  - "Modelling choice" is true for surge clipped at zero.
  - "Chosen" is true for h and the physics step.

## Not checked

- **Paper 2 citations.** The "Source: Paper 2, Table 6 / Table A1" labels for LOA, Lpp, B, draft, m, the added masses and δmax were not checked against the published PDF, which was not opened. The code values agree with the rounded figures that Table A.1 quotes.
- **Decision-interval label.** The Table A.3 label "Measured: the median interval of 1,085 decisions" was not recomputed. The count of 1,085 July frames is confirmed (`REVIEW.md` section 3.4, `constants.py` line 138), as is the 2 Hz rate (`REPORT.md` section 3), but not the median itself.
- **Rows of Table 3.1 outside the vessel model.** Goal, collision, channels, LiDAR (except the 0.8625 m offset and the 0.15 m margin, which are correct), range sectors, noise, the discount (0.99⁵ = 0.951 is correct), episode cap.
- **Channel widths.** Section 3.4: test-set channel widths of 6.85–10.58 m.
- **Figure 3.2.** Not drawn yet, so not checked.
- **Paper 3 outside Section 2.1.** Not read beyond Tables 1 and 6 and the platform paragraph of Section 5.1.

## Summary

- **Count:** 19 findings; the pending item S-20 is confirmed correct.
  - Major: 9 (S-1 to S-6, S-8, S-9, S-10).
  - Minor: 6 (S-7, S-11, S-12, S-13, S-14, S-15).
  - Nit: 4 (S-16 to S-19).
  - S-9 and S-10 need a decision from the user, and so does the minor S-11.
- **Most important:**
  - **S-1 and S-2:** the February speed and rate figures, and a sentence about the randomised range that is false by radius.
  - **S-6 and S-8:** both texts imply a rudder limiter on the trial bridge, which has none.
  - **S-9:** Paper 3 still lists Iz = 9.60 kg m², which the thesis removed as unsourced.
  - **S-10:** the rudder sway force sign departs from the MMG form the text cites.
  - **S-4 and S-5:** bounds and the one-sided p-value, both of which an examiner can check from the tables.
