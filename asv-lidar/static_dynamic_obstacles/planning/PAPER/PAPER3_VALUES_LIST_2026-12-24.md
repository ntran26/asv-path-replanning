# Paper 3: values cut and values left (2026-12-24)

Rules of the author (2026-12-24): the paper is a publication, not a documentation, with the published
Paper 2 as the measure of detail; values are symbols in the text and numbers in tables; a value that
must stay in the text gets its reason. The pass covered Sections 2, 3 and 5.1 of
`Paper3_condensed_Z_tracked.docx` (log Z18-Z23). Results, quantities quoted from cited work, the
rules' own angles, Table 2 and Section 4 were left alone. No reason was invented.

**Decided on 27 December 2026 (log Z29).** Section 1: nothing is restored. Section 2: the values stay; the sectors and
the speed loss are called chosen, the three seeds refer to the previous study, and the selection score is explained.
Section 3: only constants with an existing symbol changed: Eqs. (2), (11), (18b), (20), (23), (24).

## 1. Values cut (any can be restored)

- 2.1.1: "at 2 Hz" and 0.5 s (now Δt); the limits that define the goal region (0.5 m; 1.25 m along the path; cross-track error and overshoot 1.60 m); 0.99⁵ per physics step.
- 2.1.2: reverse-thrust efficiency 0.5 (still stated as assumed).
- 2.1.3: start and goal coordinates; the 14° slant; basin inset 0.40 m; channel path length 25 m; channel width factor 1.8 and its two to four control points; path-offset distribution (mean +0.12, standard deviation 0.15, clip ±0.30 of the half-width).
- 2.1.4: realized target speeds 0.22–1.11 m/s; the CPA guard ±0.4 T0.
- 2.2.2: the numerical threshold |v|² < 10⁻¹².
- 2.2.4: the overtaking width.
- 2.3.3: N_ref = 71.7; the obstacle cut-off 2.0 m, which Eq. (30c) already shows.
- 2.3.5: slow starts, 15 % of episodes at up to half the cruise speed (now "some episodes start from rest or below the cruise speed").
- 3.1: input counts of the network, 42, 28 and 160.
- 3.3: LOS look-ahead 2.5 m; LOS-DWA 9 m, 1.0 m, 56 candidates, 16 s, 0.20 m; VO ±90°, five speeds, 20 s, 0.20 m, course-change weight from 0.3 to 0.8.
- 3.4.1: feasibility check, 82 maneuvers, −70° to +70°, −1 to +1, 4, 8 or 14 s, about 2 s, clearance 0.2 m.
- 3.4.2: the reactive target's hard gap 0.75 m.
- 5.1: "with 1.0 m panels" (the size is in 2.1.4).
- Table 6, four rows: speed scale (2 U_ref, in the text), initial velocity variance 0.50 (m/s)², "saw through" tolerance 0.25 m, "near" radius 0.30 m.

## 2. Values left in the text without a recorded reason

| Section | Value | Why it stays |
|---|---|---|
| 2.3.2 | Sectors 15 of 6°, 8 of 11.25°, 4 of 22.5°; boundary rays at 30° spacing | define the observation; purpose given (fine at the bow), sizes not |
| 2.3.3 | η_t = 0.25 for four steps | defines the reward; purpose given, size not |
| 2.3.3 | Δu_min = 0.30 U_ref | defines the reward |
| 2.3.6 | Scripted 30° crossing turn | defines the check |
| 3.1 | Three seeds | as in Paper 2; Section 3.4.3 states the limit it sets |
| 3.2 | Validation every 2 × 10⁵ steps, SAC and TQC also at 2.5 × 10⁶ | the extra point is a difference between the learners |
| 3.2 | Selection score: goal rate − 2 × collision rate | defines the selection |

The rudder rate limit of the bridge (20 °/s, 2.1.2) is that of Paper 2's Table 2.

## 3. Constants inside equations that would need a symbol or a table row

Not changed. "Has" means that the symbol or row exists and only the equation would change.

| Equation | Constants |
|---|---|
| (2) | 40° (has δ_max, Table 1); 6 and 12 RPM (6 has n_c, Table 6) |
| (7), (8) | 0.05 m/s floor of the rudder inflow; 12 RPM, the setting of T_12 |
| (11) | 2.5 m (has d_req, Table 6) |
| (12b) and f_bow | 4 m, 5 m; 0.3 and 45° |
| (17) | ±0.15 m (row "Room-test band", no symbol) |
| (18b) | 0.15 m (the collision margin, no symbol); 1.76 m (has d_clr) |
| (20), (23) | 16 m (has R_max); 40 s |
| (24) | 25 s (has T_eng) |
| (26a)–(26c) | 0.25 and 0.75; 0.7, 0.3 and 4; 1.2 and 0.5 |
| (27a), (27b) | 0.2 m/s; 0.4 |
| (29) | 0.25, 0.30 and the factor 0.5 |
| (30a), (30c) | 0.35 m (the value of d_safe); 0.6 m and 2.0 m |
| (31) | 0.55, 0.55, 0.40, 0.45, 0.50 |
| (32b), (33b) | 0.02 and 0.2 rad/s, 5° and 20°; 67.5° (the overtaking limit of Table 2) |
| (35) | 0.05 rad/s, 0.10 m/s, cap 2 |
| (36b), (36c) | 0.167 m/s (0.30 U_ref) and 20°; 15 s |

`src/constants.py` gives reasons for the decay scales of (12b) (anchored to the sensor range), 40 s in
(23), the speed gate of (26c), 0.25 in (29) (the rudder rate limit per decision), 0.35 m in (30a),
5° in (32b) and 15 s in (36c). They can be used if these constants are given symbols. The 3° of
Algorithm 1 has the row "Bearing hysteresis".

## 4. To check: the crossing width against the room test

The crossing width asks for one semi-axis b (1.25 m) beside the wall. The room test of Eq. (17) asks
for d_req − DCPA, which is up to 2b (2.5 m) when the CPA is a contact. With 2b the width would be
4(d_req + d_wall) = 13.6 m. The b of the formula comes from the generator specification and is kept as
decided; a reviewer may ask for the difference.
