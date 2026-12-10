# Static evaluation by panel count (thesis plan section 5, item 1)

Built 2026-12-10 12:25 by `tools/tiers/static_eval.py`; tables by `tools/tiers/static_eval_report.py`. Evaluation only: formulation baseline-v3 (digest 03a9c0c22f53ee0b) unchanged, safety layer off, no target.

## Set

* 800 episodes: basin and channel x 0-3 panels, 100 per cell; manifest digest `71474e9ef74c136608e6ec542001c24494f5c751030b64d7e770086064182e57` (first 16: `71474e9ef74c1366`; recipe: sha256 of sorted JSON {test_id: [scenario digest, episode seed, panel polygons]}).
* Generator: scenario.ScenarioGenerator(stage=5), encounter_class no_target, geometry forced per stratum; channels at the stage-5 setting (widths 3.5-10.0 m, varying width). Realised channel widths 3.16-10.85 m (median 6.90; 7 of 400 outside 3.5-10 m, the varying-width profile's nominal value); channel legs with a bend: 0 of 400 (bends are off in the frozen formulation, `CORRIDOR_BENDS = False`). In training, no-target episodes are always drawn in the basin (`scenario._sample_geometry`: the channel share applies to head-on, crossing and overtaking only), so the channel stratum here is a static case the policy met only with a target present. Basin legs slanted more than 2 degrees: 296 of 400.
* Seed block: generator seeds 2,000,000 + cell x 10,000 + k, episode seeds 2,500,000 + cell x 10,000 + k (cell order basin-0p, basin-1p, basin-2p, basin-3p, channel-0p, channel-1p, channel-2p, channel-3p); no training, validation, test or study draw uses 2,000,000 or above.
* Acceptance: every requested panel placed, own hull 0.3 m clear of every panel at reset, oracle solved after tracking with 0.2 m margin. 818 draws, 18 replaced by the next draw of the cell (`replacements.csv`):
  * channel-2p | oracle: tight: 1
  * channel-3p | oracle: tight: 13
  * channel-3p | oracle: unsolvable: 4

## Runs

* Deployed policy (SAC seed 0): `runs/sac_formulation_seed0_bl3/kept_best_3M/best_model.zip` (best validation checkpoint); rows `sacs0_bl3/episodes.csv`, trajectories `sacs0_bl3/trajectories_off.npz`.
* LOS-PID + DWA: LOS-PID + DWA at comparators-v2 (digest 617782d1483005d7), the settings of `results/test_set/v4/los_dwa_v2`; rows `los_dwa_v2/episodes.csv`, trajectories `los_dwa_v2/trajectories_off.npz`.
* Encounter-specific VO: encounter-specific VO at comparators-v2 (digest 617782d1483005d7), the settings of `results/test_set/v4/encounter_vo_v2`; rows `encounter_vo_v2/episodes.csv`, trajectories `encounter_vo_v2/trajectories_off.npz`.

Metric conventions (Paper 3 tables): IQM = interquartile mean (25 % trimmed each side, `metrics.iqm`). RMS cross-track error (XTE), mean speed and minimum boundary clearance over all episodes; time over successful episodes; minimum obstacle clearance over episodes with panels; rudder saturation = share of steps at the rudder limit, mean over episodes. Success interval: Wilson 95 %. Every number below is in `summary_table.csv`, computed from the `episodes.csv` files.

## Policy against LOS-PID + DWA

| Stratum | Panels | Success, policy | Success, LOS-DWA | RMS XTE policy (m) | RMS XTE LOS-DWA (m) | Mean speed policy | Mean speed LOS-DWA |
|---|---|---|---|---|---|---|---|
| basin | 0 | 100/100 (100 %) | 100/100 (100 %) | 0.77 | 0.09 | 0.602 | 0.557 |
| basin | 1 | 100/100 (100 %) | 99/100 (99 %) | 1.33 | 0.88 | 0.738 | 0.542 |
| basin | 2 | 97/100 (97 %) | 92/100 (92 %) | 1.68 | 1.31 | 0.752 | 0.534 |
| basin | 3 | 97/100 (97 %) | 88/100 (88 %) | 1.99 | 1.94 | 0.758 | 0.524 |
| basin | all | 394/400 (98 %) | 379/400 (95 %) | 1.47 | 0.89 | 0.736 | 0.542 |
| channel | 0 | 99/100 (99 %) | 100/100 (100 %) | 0.66 | 0.07 | 0.534 | 0.557 |
| channel | 1 | 90/100 (90 %) | 99/100 (99 %) | 0.91 | 0.70 | 0.696 | 0.543 |
| channel | 2 | 84/100 (84 %) | 85/100 (85 %) | 1.17 | 0.99 | 0.700 | 0.533 |
| channel | 3 | 74/100 (74 %) | 82/100 (82 %) | 1.50 | 1.52 | 0.716 | 0.528 |
| channel | all | 347/400 (87 %) | 366/400 (92 %) | 0.99 | 0.70 | 0.669 | 0.542 |
| both | 0 | 199/200 (100 %) | 200/200 (100 %) | 0.71 | 0.08 | 0.567 | 0.557 |
| both | 1 | 190/200 (95 %) | 198/200 (99 %) | 1.15 | 0.79 | 0.725 | 0.543 |
| both | 2 | 181/200 (90 %) | 177/200 (88 %) | 1.49 | 1.14 | 0.734 | 0.534 |
| both | 3 | 171/200 (86 %) | 170/200 (85 %) | 1.78 | 1.73 | 0.745 | 0.526 |
| both | all | 741/800 (93 %) | 745/800 (93 %) | 1.24 | 0.79 | 0.708 | 0.542 |

## Deployed policy (SAC seed 0)

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.77 | 32.3 | 0.602 | -- | 0.84 | 0.062 |
| basin | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 1.33 | 26.8 | 0.738 | 1.27 | 0.84 | 0.008 |
| basin | 2 | 100 | 97/100 (97 %) | 92-99 % | 2 | 1 | 0 | 1.68 | 26.6 | 0.752 | 0.81 | 0.84 | 0.011 |
| basin | 3 | 100 | 97/100 (97 %) | 92-99 % | 3 | 0 | 0 | 1.99 | 26.5 | 0.758 | 0.64 | 0.85 | 0.012 |
| basin | all | 400 | 394/400 (98 %) | 97-99 % | 5 | 1 | 0 | 1.47 | 27.0 | 0.736 | 0.88 | 0.84 | 0.023 |
| channel | 0 | 100 | 99/100 (99 %) | 95-100 % | 0 | 1 | 0 | 0.66 | 36.2 | 0.534 | -- | 0.68 | 0.078 |
| channel | 1 | 100 | 90/100 (90 %) | 83-94 % | 10 | 0 | 0 | 0.91 | 27.6 | 0.696 | 0.78 | 0.71 | 0.012 |
| channel | 2 | 100 | 84/100 (84 %) | 76-90 % | 16 | 0 | 0 | 1.17 | 27.5 | 0.700 | 0.47 | 0.69 | 0.024 |
| channel | 3 | 100 | 74/100 (74 %) | 65-82 % | 26 | 0 | 0 | 1.50 | 26.9 | 0.716 | 0.24 | 0.68 | 0.027 |
| channel | all | 400 | 347/400 (87 %) | 83-90 % | 52 | 1 | 0 | 0.99 | 28.6 | 0.669 | 0.52 | 0.70 | 0.035 |
| both | 0 | 200 | 199/200 (100 %) | 97-100 % | 0 | 1 | 0 | 0.71 | 34.5 | 0.567 | -- | 0.77 | 0.070 |
| both | 1 | 200 | 190/200 (95 %) | 91-97 % | 10 | 0 | 0 | 1.15 | 27.0 | 0.725 | 1.05 | 0.77 | 0.010 |
| both | 2 | 200 | 181/200 (90 %) | 86-94 % | 18 | 1 | 0 | 1.49 | 26.8 | 0.734 | 0.65 | 0.75 | 0.017 |
| both | 3 | 200 | 171/200 (86 %) | 80-90 % | 29 | 0 | 0 | 1.78 | 26.6 | 0.745 | 0.53 | 0.76 | 0.019 |
| both | all | 800 | 741/800 (93 %) | 91-94 % | 57 | 2 | 0 | 1.24 | 27.5 | 0.708 | 0.71 | 0.77 | 0.029 |

## LOS-PID + DWA

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.09 | 34.0 | 0.557 | -- | 0.84 | 0.000 |
| basin | 1 | 100 | 99/100 (99 %) | 95-100 % | 1 | 0 | 0 | 0.88 | 35.9 | 0.542 | 1.19 | 0.84 | 0.136 |
| basin | 2 | 100 | 92/100 (92 %) | 85-96 % | 3 | 5 | 0 | 1.31 | 37.0 | 0.534 | 0.97 | 0.83 | 0.199 |
| basin | 3 | 100 | 88/100 (88 %) | 80-93 % | 5 | 7 | 0 | 1.94 | 38.2 | 0.524 | 0.96 | 0.82 | 0.248 |
| basin | all | 400 | 379/400 (95 %) | 92-97 % | 9 | 12 | 0 | 0.89 | 35.9 | 0.542 | 1.06 | 0.84 | 0.146 |
| channel | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.07 | 33.7 | 0.557 | -- | 0.72 | 0.014 |
| channel | 1 | 100 | 99/100 (99 %) | 95-100 % | 1 | 0 | 0 | 0.70 | 35.3 | 0.543 | 0.82 | 0.71 | 0.139 |
| channel | 2 | 100 | 85/100 (85 %) | 77-91 % | 11 | 4 | 0 | 0.99 | 36.1 | 0.533 | 0.63 | 0.70 | 0.207 |
| channel | 3 | 100 | 82/100 (82 %) | 73-88 % | 10 | 8 | 0 | 1.52 | 36.6 | 0.528 | 0.50 | 0.61 | 0.220 |
| channel | all | 400 | 366/400 (92 %) | 88-94 % | 22 | 12 | 0 | 0.70 | 35.1 | 0.542 | 0.65 | 0.71 | 0.145 |
| both | 0 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 0.08 | 33.9 | 0.557 | -- | 0.77 | 0.007 |
| both | 1 | 200 | 198/200 (99 %) | 96-100 % | 2 | 0 | 0 | 0.79 | 35.5 | 0.543 | 1.03 | 0.77 | 0.137 |
| both | 2 | 200 | 177/200 (88 %) | 83-92 % | 14 | 9 | 0 | 1.14 | 36.5 | 0.534 | 0.81 | 0.75 | 0.203 |
| both | 3 | 200 | 170/200 (85 %) | 79-89 % | 15 | 15 | 0 | 1.73 | 37.4 | 0.526 | 0.73 | 0.71 | 0.234 |
| both | all | 800 | 745/800 (93 %) | 91-95 % | 31 | 24 | 0 | 0.79 | 35.3 | 0.542 | 0.86 | 0.76 | 0.145 |

## Encounter-specific VO

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.10 | 34.9 | 0.544 | -- | 0.84 | 0.094 |
| basin | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.48 | 35.7 | 0.539 | 0.44 | 0.84 | 0.129 |
| basin | 2 | 100 | 89/100 (89 %) | 81-94 % | 9 | 2 | 0 | 0.81 | 36.3 | 0.534 | 0.40 | 0.84 | 0.128 |
| basin | 3 | 100 | 83/100 (83 %) | 74-89 % | 10 | 7 | 0 | 1.20 | 36.6 | 0.534 | 0.32 | 0.83 | 0.115 |
| basin | all | 400 | 372/400 (93 %) | 90-95 % | 19 | 9 | 0 | 0.55 | 35.7 | 0.538 | 0.39 | 0.84 | 0.116 |
| channel | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.06 | 34.2 | 0.551 | -- | 0.72 | 0.080 |
| channel | 1 | 100 | 94/100 (94 %) | 88-97 % | 6 | 0 | 0 | 0.42 | 34.7 | 0.545 | 0.39 | 0.72 | 0.127 |
| channel | 2 | 100 | 83/100 (83 %) | 74-89 % | 15 | 2 | 0 | 0.68 | 35.4 | 0.538 | 0.27 | 0.72 | 0.130 |
| channel | 3 | 100 | 80/100 (80 %) | 71-87 % | 19 | 1 | 0 | 0.86 | 35.8 | 0.535 | 0.20 | 0.71 | 0.144 |
| channel | all | 400 | 357/400 (89 %) | 86-92 % | 40 | 3 | 0 | 0.44 | 34.9 | 0.543 | 0.30 | 0.72 | 0.120 |
| both | 0 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 0.08 | 34.4 | 0.547 | -- | 0.77 | 0.087 |
| both | 1 | 200 | 194/200 (97 %) | 94-99 % | 6 | 0 | 0 | 0.45 | 35.1 | 0.542 | 0.41 | 0.77 | 0.128 |
| both | 2 | 200 | 172/200 (86 %) | 81-90 % | 24 | 4 | 0 | 0.74 | 35.7 | 0.536 | 0.35 | 0.76 | 0.129 |
| both | 3 | 200 | 163/200 (82 %) | 76-86 % | 29 | 8 | 0 | 1.02 | 36.2 | 0.534 | 0.27 | 0.75 | 0.129 |
| both | all | 800 | 729/800 (91 %) | 89-93 % | 59 | 12 | 0 | 0.49 | 35.2 | 0.540 | 0.35 | 0.76 | 0.118 |

## Channel episodes by width

Nominal channel width (m). The test set's channel episodes span 6.85-10.58 m, so the two lower bins are new ground. Data: `channel_width_breakdown.csv`.

| Controller | Width (m) | Success, all | Success, with panels | Coll. obstacle | Coll. boundary |
|---|---|---|---|---|---|
| Deployed policy (SAC seed 0) | < 5 | 62/88 (70 %) | 31/57 (54 %) | 26 | 0 |
| Deployed policy (SAC seed 0) | 5-7 | 98/118 (83 %) | 75/95 (79 %) | 20 | 0 |
| Deployed policy (SAC seed 0) | 7-9 | 129/135 (96 %) | 98/104 (94 %) | 6 | 0 |
| Deployed policy (SAC seed 0) | >= 9 | 58/59 (98 %) | 44/44 (100 %) | 0 | 1 |
| LOS-PID + DWA | < 5 | 76/88 (86 %) | 45/57 (79 %) | 11 | 1 |
| LOS-PID + DWA | 5-7 | 110/118 (93 %) | 87/95 (92 %) | 7 | 1 |
| LOS-PID + DWA | 7-9 | 122/135 (90 %) | 91/104 (88 %) | 4 | 9 |
| LOS-PID + DWA | >= 9 | 58/59 (98 %) | 43/44 (98 %) | 0 | 1 |
| Encounter-specific VO | < 5 | 70/88 (80 %) | 39/57 (68 %) | 18 | 0 |
| Encounter-specific VO | 5-7 | 106/118 (90 %) | 83/95 (87 %) | 12 | 0 |
| Encounter-specific VO | 7-9 | 123/135 (91 %) | 92/104 (88 %) | 9 | 3 |
| Encounter-specific VO | >= 9 | 58/59 (98 %) | 43/44 (98 %) | 1 | 0 |

## Episodes without panels: offset from the path

Median signed lateral offset of each episode from the straight reference path, positive to port (from `trajectories_off.npz`). Data: `zero_panel_path_offset.csv`.

| Controller | Stratum | n | Median offset, IQM (m) | Absolute median offset, IQM (m) | Episodes held to port |
|---|---|---|---|---|---|
| Deployed policy (SAC seed 0) | basin | 100 | +0.23 | 0.41 | 73/100 |
| Deployed policy (SAC seed 0) | channel | 100 | +0.25 | 0.31 | 81/100 |
| LOS-PID + DWA | basin | 100 | -0.01 | 0.03 | 45/100 |
| LOS-PID + DWA | channel | 100 | -0.00 | 0.02 | 45/100 |
| Encounter-specific VO | basin | 100 | -0.00 | 0.02 | 48/100 |
| Encounter-specific VO | channel | 100 | -0.00 | 0.02 | 47/100 |

## Figure

`static_eval_by_panels.png` / `.pdf`: success rate (Wilson 95 %) and RMS cross-track error (IQM, bootstrap 95 %) by panel count, deployed policy against LOS-PID + DWA, basin solid and channel dashed. Data: `figure_data.csv`.
