# Chapter 2, v8 corrections (Table 2.1 cell check), 2026-12-09

Cell-by-cell check of Table 2.1 in `Ch02_literature-review_v8.md`, as the brief requires. v8
applies O1-O5 as written. Apply the corrections below exactly and save v9. Line numbers refer to
v8. Everything not listed here was checked and stands.

## Sources of the check

| Study | Record read |
|---|---|
| {Meyer, 2020}[Taming] | arXiv 1912.08578 full text |
| {Meyer, 2020}[COLREG] | arXiv 2006.09540 full text |
| {Heiberg, 2022} | arXiv 2112.00115 full text |
| {Waltz, 2023} | arXiv 2211.01004v2 full text |
| {Waltz, 2025} | arXiv 2307.16769v3 full text |
| {Hao, 2024} | MDPI full text (open access) |
| {Lin, 2025} | arXiv 2412.09466 full text |
| {Wu, 2025}[risk-aware] | Abstract only (Semantic Scholar); full text closed |
| {Slawik, 2024} | Abstract only (DFKI RIC record 14904); full text not reachable |
| {Wang, 2025} | MDPI full text (corrections O5) |

The arXiv versions precede the journal versions; details were not compared with the published
PDFs. Cells for {Wu, 2025}[risk-aware] and {Slawik, 2024} that the abstract does not give read
"Not stated".

## Corrections

**P1. Caption (line 798-800).**
- Replace: ""Yes" and "No" are entered only where the source files state them; every other cell
  is to be checked against the cited study."
- With: "Entries follow the cited studies; "Not stated" marks an element that the published
  abstract does not report."

**P2. Table rows (line 804-812).** Replace the nine rows from {Meyer, 2020}[Taming] to
{Slawik, 2024} with the rows below. The {Wang, 2025} and {Tran, 2026}[Drones] rows stay.

| Study | Confined water or Rule 9 | Onboard range sensing | COLREGs-aware encounters | Static obstacles | Learned rudder and propulsion | Physical trials |
|---|---|---|---|---|---|---|
| {Meyer, 2020}[Taming] | No (open water) | Yes (rangefinders) | No (non-moving obstacles) | Yes | Yes (propeller thrust and rudder) | No (simulation) |
| {Meyer, 2020}[COLREG] | No in training; fjord terrain with recorded traffic in testing; Rule 9 not addressed | Yes (rangefinders) | Yes (described by its authors as COLREG-compliant) | Yes | Yes (surge force and yaw moment) | No (simulation) |
| {Heiberg, 2022} | No in training; fjord terrain with recorded traffic in testing; Rule 9 not addressed | Yes (rangefinders; target velocities taken from the simulator) | Yes (risk-based, in the reward) | Yes | Yes (surge force and yaw moment) | No (simulation) |
| {Waltz, 2023} | No (open water) | No (target-ship states) | Yes (encounter information, several vessels; own ship give-way only) | No | No (rudder only) | No (simulation) |
| {Waltz, 2025} | Yes (inland waterways); Rule 9 not addressed | No (target-ship states; bank distances from the waterway geometry) | Partly (inland traffic regulations for overtaking) | No in training | No (rudder only; speed not learned) | No (simulation; recorded AIS traffic in validation) |
| {Hao, 2024} | Yes (restricted waters); Rule 9 not addressed | Yes (simulated radar lines) | Yes | Yes | Yes (rudder angle and speed) | No (simulation) |
| {Lin, 2025} | No (congested water with buoys) | Yes (LiDAR) | Yes (COLREGs-related preferences) | Yes | Yes (two thrusters; steering by differential thrust) | No (simulation) |
| {Wu, 2025}[risk-aware] | Not stated | Yes (LiDAR) | Not stated | Yes (simulated island regions) | Not stated | No (simulation) |
| {Slawik, 2024} | No (path following) | Not stated | No (path following) | No (path following) | Not stated | Yes (small-scale vessel, test basin) |

Notes on the changed cells:
- {Heiberg, 2022}: the velocities of the nearest moving obstacle in each sector are taken from
  the simulator; estimating them from real sensing is left to future work (arXiv Section 4.2.3).
- {Waltz, 2023}: rudder changes only, propeller fixed; full-scale tanker model; no static
  obstacles (static obstacles named as future work).
- {Waltz, 2025}: the "Yes (traffic regulation of the waterway)" entry in v8 overstated the rule
  coverage. The rules are the German inland waterway regulations for overtaking and being
  overtaken, not the COLREGs; Rule 9 is not addressed. The path-following level outputs rudder
  changes only; speed is sampled per episode. Validation on the lower Elbe with recorded AIS
  trajectories, in simulation. One validation scenario adds static obstacles that the agent was
  not trained on.
- {Hao, 2024}: 37 simulated radar lines in the state; rudder angle in [-25°, 25°] and speed in
  [0, 20] kn. The narrow-channel scenarios invoke the departure clause (Rule 2), not Rule 9.
  Simulation only, in Python with OpenAI Gym, on scenarios named after Chinese coastal areas.
- {Lin, 2025}: the WAM-V model has no rudder; the action changes the left and right thrusts.
  LiDAR clusters are converted to object states before they enter the policy.

## Facts used and markers

- Rows 19-27 of "Facts used (Section 2.6)": source each row to the record in "Sources of the
  check" above, with "corrections P2"; row 23 ({Waltz, 2025}) to the revised cells.
- "Open markers (Section 2.6)": replace the Table 2.1 item with "Table 2.1 checked cell by cell
  (corrections P1-P2); five cells for {Wu, 2025}[risk-aware] and {Slawik, 2024} read 'Not
  stated' (abstracts only)."

## For the candidate

- **Hao et al. 2024 is closer to this thesis than the text suggests.** Restricted waters,
  simulated range sensing (radar lines), COLREGs, static obstacles and a learned rudder and speed
  action, in simulation only. Section 2.6 already holds: no physical trials, and no Rule 9. Paper 3
  Section 1.2.3 describes it by ship domain, restricted operating areas and the COLREGs only;
  consider naming its range-line state there.
- Wu et al. 2025 and Slawik et al. 2024 are closed or unreachable here. Through UTAS access, the
  five "Not stated" cells can be filled from the PDFs.
