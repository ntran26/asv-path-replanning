# Chapter 4 sources: Run 1, static evaluation by obstacle count (set v1.1, 2026-12-10)

Computed by the repository session from `results/static_eval/` (`summary_table.csv`,
`zero_panel_path_offset.csv`, each run's `episodes.csv`); the headline counts were recomputed
from the `episodes.csv` files by this session. Safety layer off. The channel cells follow the
Paper 3 test set's channel rule; an earlier draw with narrower channels (set v1.0) is
superseded and is not reported, in Chapter 4 or in Chapter 9 (decision 2026-12-10: Run 1
was redone with the test set's channel rule).

## 1. The set

- 800 episodes with no target: the basin and channels, each with 0, 1, 2 and 3 panels, 100 episodes per cell (eight cells).
- Drawn from the frozen scenario generator at curriculum stage 5 (the decoupled layouts: panels placed along the leg, not the coupled motifs). The formulation and the deployed policy are unchanged; no training.
- Channels drawn with the Paper 3 test set's rule: nominal width uniform on 7.5-10 m, varying along the leg; realised widths 6.65-10.98 m (median 8.72 m), as the test set's channels span 6.85-10.58 m. No bends. Basin legs slanted more than 2° in 296 of 400.
- Acceptance: every requested panel placed, the own hull at least 0.30 m from every panel at the start, and the layout solvable by the oracle with 0.20 m clearance. Every draw passed; none was replaced.
- Seed blocks separate from training, validation, test and every earlier study (basin from 2,000,000, channels from 3,000,000); set digest 2bd983449bf184f1.
- Runs: the deployed policy (SAC seed 0, best validation-set checkpoint), LOS-DWA and the encounter-specific VO at the settings of the test-set runs; each method once on all 800 episodes.
- Statistics as in `Ch04_static_results.md`: counts of episodes; IQM for continuous metrics (RMS cross-track error, mean speed and boundary clearance over all episodes; time over successful episodes; panel clearance over episodes with panels); rudder saturation as a plain mean over episodes. Wilson 95 % intervals are in the source tables.
- No episode timed out for any method.

## 2. Success by geometry and panel count (goal episodes)

| Geometry | Panels | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|---|
| Basin | 0 | 100 of 100 | 100 of 100 | 100 of 100 |
| Basin | 1 | 100 of 100 | 99 of 100 | 100 of 100 |
| Basin | 2 | 97 of 100 | 92 of 100 | 89 of 100 |
| Basin | 3 | 97 of 100 | 88 of 100 | 83 of 100 |
| Basin | all | 394 of 400 | 379 of 400 | 372 of 400 |
| Channel | 0 | 100 of 100 | 100 of 100 | 100 of 100 |
| Channel | 1 | 100 of 100 | 100 of 100 | 98 of 100 |
| Channel | 2 | 96 of 100 | 90 of 100 | 93 of 100 |
| Channel | 3 | 93 of 100 | 82 of 100 | 84 of 100 |
| Channel | all | 389 of 400 | 372 of 400 | 375 of 400 |
| Both | all | 783 of 800 | 751 of 800 | 747 of 800 |

## 3. Failures and continuous metrics, by geometry (all panel counts)

| Geometry | Metric | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|---|
| Basin | Collisions (panel, boundary) | 5, 1 | 9, 12 | 19, 9 |
| | RMS cross-track error (m) | 1.47 | 0.89 | 0.55 |
| | Mean speed (m/s) | 0.736 | 0.542 | 0.538 |
| | Time, successful episodes (s) | 27.0 | 35.9 | 35.7 |
| | Minimum panel clearance (m) | 0.88 | 1.06 | 0.39 |
| | Minimum boundary clearance (m) | 0.84 | 0.84 | 0.84 |
| | Rudder saturation (mean) | 0.023 | 0.146 | 0.116 |
| Channel | Collisions (panel, boundary) | 11, 0 | 8, 20 | 18, 7 |
| | RMS cross-track error (m) | 1.38 | 0.88 | 0.55 |
| | Mean speed (m/s) | 0.721 | 0.543 | 0.546 |
| | Time, successful episodes (s) | 27.0 | 35.2 | 34.7 |
| | Minimum panel clearance (m) | 0.78 | 0.94 | 0.39 |
| | Minimum boundary clearance (m) | 0.72 | 0.71 | 0.72 |
| | Rudder saturation (mean) | 0.027 | 0.142 | 0.121 |
| All 800 | Collisions (panel, boundary) | 16, 1 | 17, 32 | 37, 16 |
| | RMS cross-track error (m) | 1.42 | 0.88 | 0.55 |
| | Mean speed (m/s) | 0.729 | 0.542 | 0.542 |
| | Time, successful episodes (s) | 27.2 | 35.7 | 35.2 |
| | Minimum panel clearance (m) | 0.82 | 1.00 | 0.39 |
| | Minimum boundary clearance (m) | 0.77 | 0.76 | 0.76 |
| | Rudder saturation (mean) | 0.025 | 0.144 | 0.119 |

Per panel count, all 800 (deployed policy; LOS-DWA):

| Panels | RMS cross-track error (m) | Minimum panel clearance (m) | Mean speed (m/s) |
|---|---|---|---|
| 0 | 0.79; 0.08 | — | 0.602; 0.556 |
| 1 | 1.26; 0.86 | 1.13; 1.14 | 0.735; 0.542 |
| 2 | 1.62; 1.27 | 0.79; 0.95 | 0.750; 0.537 |
| 3 | 1.91; 1.88 | 0.59; 0.86 | 0.753; 0.527 |

The deployed policy's 11 channel failures are all panel collisions, at realised widths 6.92-8.77 m. In the channels LOS-DWA fails mostly at the boundary (20 of 28) and the VO mostly on panels (18 of 25).

## 4. Offset from the path with no panel and no target (100 episodes per geometry)

IQM over episodes of each episode's median lateral offset, positive to port.

| Geometry | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|
| Basin | +0.23 m; to port in 73 of 100 | -0.01 m; to port in 45 of 100 | -0.00 m; to port in 48 of 100 |
| Channel | +0.28 m; to port in 71 of 100 | -0.01 m; to port in 41 of 100 | -0.01 m; to port in 42 of 100 |

- With nothing to avoid, the deployed policy holds a small, consistent offset to port (about 0.2-0.3 m), which is only part of its cross-track error at zero panels (the squared offset is a median 0.42 of an episode's mean-square lateral offset in the basin and 0.33 in channels; the rest is variation about it); the comparators stay within about 0.01 m of the line.
- This qualifies the test-set statement that the departure has no consistent side, which concerns the 27 null-encounter episodes without a panel (`Ch04_static_results.md` section 2), where a target was present (an overtaking encounter was engaged in 57 of the 75 null episodes). Report both; give no cause unless marked `[CHECK: candidate's interpretation]`.
- The deployed policy is slower with no panel (0.602 m/s over the 200) than with panels.

## 5. What the chapter may state

- The deployed policy reaches the goal more often than both comparators: 783 of 800, against 751 for LOS-DWA and 747 for the VO.
- With no panel or one panel all three methods succeed in nearly every episode; the differences appear at two and three panels, where the deployed policy leads in both geometries (three panels: basin 97, 88 and 83; channels 93, 82 and 84).
- Its failures are almost all panel collisions (16 of 17); LOS-DWA's are mostly at the boundary (32 of 49), the VO's mostly on panels (37 of 53).
- It passes panels closer than LOS-DWA and travels faster, and saturates the rudder far less (see section 3).
- It follows the path more loosely than both comparators, and with no panel it holds a small consistent offset to port.
- Channels narrower than those of the Paper 3 test set are outside the evaluation, as they are outside Paper 3; no claim is made about them.
- No other learner; no number beyond this file and `Ch04_static_results.md`.

**Figure:** `results/static_eval/static_eval_by_panels.png` (success and RMS cross-track error by panel count and geometry, three methods).
