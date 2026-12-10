# Static evaluation by panel count (thesis plan section 5, item 1)

Built 2026-12-10 14:06 by `tools/tiers/static_eval.py`; tables by `tools/tiers/static_eval_report.py`. Evaluation only: formulation baseline-v3 (digest 03a9c0c22f53ee0b) unchanged, safety layer off, no target.

## Set

* 800 episodes: basin and channel x 0-3 panels, 100 per cell; manifest digest `2bd983449bf184f16d78849135a209d057a471f10174dd545d45512f260dacb0` (first 16: `2bd983449bf184f1`; recipe: sha256 of sorted JSON {test_id: [scenario digest, episode seed, panel polygons]}).
* Generator: scenario.ScenarioGenerator(stage=5), encounter_class no_target, geometry forced per stratum. Basin legs as the stage-5 generator draws them (296 of 400 slanted more than 2 degrees). Channels by the Paper 3 test set's rule: nominal width uniform on suite.width_strata()['channel'] = [7.5, 10.0] m, default_rng(generator seed + 7).uniform (test_set._frozen_episode), varying-width profile kept; realised nominal widths 6.65-10.98 m (median 8.72; test set v4 channels 6.85-10.58 m); no bends (0 of 400; `CORRIDOR_BENDS = False` in the frozen formulation). In training, no-target episodes are always drawn in the basin (`scenario._sample_geometry`: the channel share applies to head-on, crossing and overtaking only), so the policy met channels only with a target present.
* Version 1.1, superseding 1.0 (channels drawn at the stage-5 width 3.5-10 m; results/static_eval/superseded_narrow_channels/). Basin cells: identical to v1.0 (400 basin episodes: ids, scenario digests, episode seeds, panel polygons).
* Seed blocks: basin generator seeds 2,000,000 + cell x 10,000 + k, episode seeds 2,500,000 + cell x 10,000 + k; channel generator seeds 3,000,000 + cell x 10,000 + k, episode seeds 3,500,000 + cell x 10,000 + k (cell order basin-0p, basin-1p, basin-2p, basin-3p, channel-0p, channel-1p, channel-2p, channel-3p). Used: basin generator 2,000,000-2,030,099; basin episode 2,500,000-2,530,099; channel generator 3,040,000-3,070,099; channel episode 3,540,000-3,570,099. no training, validation, test or study draw uses 2,000,000 or above.
* Acceptance: every requested panel placed, own hull 0.3 m clear of every panel at reset, oracle solved after tracking with 0.2 m margin. 800 draws, 0 replaced by the next draw of the cell (`replacements.csv`):
  * none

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
| channel | 0 | 100/100 (100 %) | 100/100 (100 %) | 0.80 | 0.07 | 0.602 | 0.555 |
| channel | 1 | 100/100 (100 %) | 100/100 (100 %) | 1.20 | 0.84 | 0.730 | 0.542 |
| channel | 2 | 96/100 (96 %) | 90/100 (90 %) | 1.56 | 1.22 | 0.748 | 0.539 |
| channel | 3 | 93/100 (93 %) | 82/100 (82 %) | 1.84 | 1.82 | 0.745 | 0.529 |
| channel | all | 389/400 (97 %) | 372/400 (93 %) | 1.38 | 0.88 | 0.721 | 0.543 |
| both | 0 | 200/200 (100 %) | 200/200 (100 %) | 0.79 | 0.08 | 0.602 | 0.556 |
| both | 1 | 200/200 (100 %) | 199/200 (100 %) | 1.26 | 0.86 | 0.735 | 0.542 |
| both | 2 | 193/200 (96 %) | 182/200 (91 %) | 1.62 | 1.27 | 0.750 | 0.537 |
| both | 3 | 190/200 (95 %) | 170/200 (85 %) | 1.91 | 1.88 | 0.753 | 0.527 |
| both | all | 783/800 (98 %) | 751/800 (94 %) | 1.42 | 0.88 | 0.729 | 0.542 |

## Deployed policy (SAC seed 0)

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.77 | 32.3 | 0.602 | -- | 0.84 | 0.062 |
| basin | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 1.33 | 26.8 | 0.738 | 1.27 | 0.84 | 0.008 |
| basin | 2 | 100 | 97/100 (97 %) | 92-99 % | 2 | 1 | 0 | 1.68 | 26.6 | 0.752 | 0.81 | 0.84 | 0.011 |
| basin | 3 | 100 | 97/100 (97 %) | 92-99 % | 3 | 0 | 0 | 1.99 | 26.5 | 0.758 | 0.64 | 0.85 | 0.012 |
| basin | all | 400 | 394/400 (98 %) | 97-99 % | 5 | 1 | 0 | 1.47 | 27.0 | 0.736 | 0.88 | 0.84 | 0.023 |
| channel | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.80 | 32.0 | 0.602 | -- | 0.72 | 0.070 |
| channel | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 1.20 | 26.6 | 0.730 | 1.01 | 0.72 | 0.008 |
| channel | 2 | 100 | 96/100 (96 %) | 90-98 % | 4 | 0 | 0 | 1.56 | 26.2 | 0.748 | 0.78 | 0.72 | 0.013 |
| channel | 3 | 100 | 93/100 (93 %) | 86-97 % | 7 | 0 | 0 | 1.84 | 26.3 | 0.745 | 0.54 | 0.71 | 0.017 |
| channel | all | 400 | 389/400 (97 %) | 95-98 % | 11 | 0 | 0 | 1.38 | 27.0 | 0.721 | 0.78 | 0.72 | 0.027 |
| both | 0 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 0.79 | 32.3 | 0.602 | -- | 0.78 | 0.066 |
| both | 1 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 1.26 | 26.8 | 0.735 | 1.13 | 0.77 | 0.008 |
| both | 2 | 200 | 193/200 (96 %) | 93-98 % | 6 | 1 | 0 | 1.62 | 26.5 | 0.750 | 0.79 | 0.76 | 0.012 |
| both | 3 | 200 | 190/200 (95 %) | 91-97 % | 10 | 0 | 0 | 1.91 | 26.5 | 0.753 | 0.59 | 0.77 | 0.014 |
| both | all | 800 | 783/800 (98 %) | 97-99 % | 16 | 1 | 0 | 1.42 | 27.2 | 0.729 | 0.82 | 0.77 | 0.025 |

## LOS-PID + DWA

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.09 | 34.0 | 0.557 | -- | 0.84 | 0.000 |
| basin | 1 | 100 | 99/100 (99 %) | 95-100 % | 1 | 0 | 0 | 0.88 | 35.9 | 0.542 | 1.19 | 0.84 | 0.136 |
| basin | 2 | 100 | 92/100 (92 %) | 85-96 % | 3 | 5 | 0 | 1.31 | 37.0 | 0.534 | 0.97 | 0.83 | 0.199 |
| basin | 3 | 100 | 88/100 (88 %) | 80-93 % | 5 | 7 | 0 | 1.94 | 38.2 | 0.524 | 0.96 | 0.82 | 0.248 |
| basin | all | 400 | 379/400 (95 %) | 92-97 % | 9 | 12 | 0 | 0.89 | 35.9 | 0.542 | 1.06 | 0.84 | 0.146 |
| channel | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.07 | 33.8 | 0.555 | -- | 0.72 | 0.003 |
| channel | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.84 | 35.6 | 0.542 | 1.07 | 0.72 | 0.153 |
| channel | 2 | 100 | 90/100 (90 %) | 83-94 % | 3 | 7 | 0 | 1.22 | 36.2 | 0.539 | 0.92 | 0.71 | 0.186 |
| channel | 3 | 100 | 82/100 (82 %) | 73-88 % | 5 | 13 | 0 | 1.82 | 36.8 | 0.529 | 0.76 | 0.66 | 0.224 |
| channel | all | 400 | 372/400 (93 %) | 90-95 % | 8 | 20 | 0 | 0.88 | 35.2 | 0.543 | 0.94 | 0.71 | 0.142 |
| both | 0 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 0.08 | 33.8 | 0.556 | -- | 0.77 | 0.002 |
| both | 1 | 200 | 199/200 (100 %) | 97-100 % | 1 | 0 | 0 | 0.86 | 35.6 | 0.542 | 1.14 | 0.77 | 0.145 |
| both | 2 | 200 | 182/200 (91 %) | 86-94 % | 6 | 12 | 0 | 1.27 | 36.4 | 0.537 | 0.95 | 0.75 | 0.192 |
| both | 3 | 200 | 170/200 (85 %) | 79-89 % | 10 | 20 | 0 | 1.88 | 37.3 | 0.527 | 0.86 | 0.72 | 0.236 |
| both | all | 800 | 751/800 (94 %) | 92-95 % | 17 | 32 | 0 | 0.88 | 35.7 | 0.542 | 1.00 | 0.76 | 0.144 |

## Encounter-specific VO

| Stratum | Panels | n | Success | 95 % CI | Coll. obstacle | Coll. boundary | Timeout | RMS XTE (m) | Time, successes (s) | Mean speed (m/s) | Min obstacle clr. (m) | Min boundary clr. (m) | Rudder sat. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| basin | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.10 | 34.9 | 0.544 | -- | 0.84 | 0.094 |
| basin | 1 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.48 | 35.7 | 0.539 | 0.44 | 0.84 | 0.129 |
| basin | 2 | 100 | 89/100 (89 %) | 81-94 % | 9 | 2 | 0 | 0.81 | 36.3 | 0.534 | 0.40 | 0.84 | 0.128 |
| basin | 3 | 100 | 83/100 (83 %) | 74-89 % | 10 | 7 | 0 | 1.20 | 36.6 | 0.534 | 0.32 | 0.83 | 0.115 |
| basin | all | 400 | 372/400 (93 %) | 90-95 % | 19 | 9 | 0 | 0.55 | 35.7 | 0.538 | 0.39 | 0.84 | 0.116 |
| channel | 0 | 100 | 100/100 (100 %) | 96-100 % | 0 | 0 | 0 | 0.06 | 34.2 | 0.551 | -- | 0.72 | 0.106 |
| channel | 1 | 100 | 98/100 (98 %) | 93-99 % | 2 | 0 | 0 | 0.49 | 35.0 | 0.546 | 0.42 | 0.72 | 0.127 |
| channel | 2 | 100 | 93/100 (93 %) | 86-97 % | 6 | 1 | 0 | 0.77 | 35.1 | 0.544 | 0.38 | 0.72 | 0.133 |
| channel | 3 | 100 | 84/100 (84 %) | 76-90 % | 10 | 6 | 0 | 1.16 | 35.8 | 0.539 | 0.34 | 0.72 | 0.116 |
| channel | all | 400 | 375/400 (94 %) | 91-96 % | 18 | 7 | 0 | 0.55 | 34.7 | 0.546 | 0.39 | 0.72 | 0.121 |
| both | 0 | 200 | 200/200 (100 %) | 98-100 % | 0 | 0 | 0 | 0.08 | 34.4 | 0.548 | -- | 0.77 | 0.100 |
| both | 1 | 200 | 198/200 (99 %) | 96-100 % | 2 | 0 | 0 | 0.48 | 35.2 | 0.542 | 0.43 | 0.77 | 0.128 |
| both | 2 | 200 | 182/200 (91 %) | 86-94 % | 15 | 3 | 0 | 0.79 | 35.7 | 0.539 | 0.39 | 0.76 | 0.131 |
| both | 3 | 200 | 167/200 (84 %) | 78-88 % | 20 | 13 | 0 | 1.18 | 36.2 | 0.537 | 0.33 | 0.75 | 0.115 |
| both | all | 800 | 747/800 (93 %) | 91-95 % | 37 | 16 | 0 | 0.55 | 35.2 | 0.542 | 0.39 | 0.76 | 0.119 |

## Episodes without panels: offset from the path

Median signed lateral offset of each episode from the straight reference path, positive to port (from `trajectories_off.npz`). Data: `zero_panel_path_offset.csv`.

| Controller | Stratum | n | Median offset, IQM (m) | Absolute median offset, IQM (m) | Episodes held to port |
|---|---|---|---|---|---|
| Deployed policy (SAC seed 0) | basin | 100 | +0.23 | 0.41 | 73/100 |
| Deployed policy (SAC seed 0) | channel | 100 | +0.28 | 0.39 | 71/100 |
| LOS-PID + DWA | basin | 100 | -0.01 | 0.03 | 45/100 |
| LOS-PID + DWA | channel | 100 | -0.01 | 0.02 | 41/100 |
| Encounter-specific VO | basin | 100 | -0.00 | 0.02 | 48/100 |
| Encounter-specific VO | channel | 100 | -0.01 | 0.02 | 42/100 |

## Figure

`static_eval_by_panels.png` / `.pdf`: success rate (Wilson 95 %) and RMS cross-track error (IQM, bootstrap 95 %) by panel count, deployed policy against LOS-PID + DWA, basin solid and channel dashed. Data: `figure_data.csv`.
