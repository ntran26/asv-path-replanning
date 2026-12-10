# Chapter 4 sources: static-task results from the recorded test-set runs (2026-12-10)

Computed by the repository session from the recorded runs on test set v4 (digest
a8c40beb234ea7f9), safety layer off. No policy was rerun.

**Runs:**
- the deployed policy (SAC seed 0, best validation checkpoint):
  `results/test_set/v4/sacs0_bl3_metrics/` (`episodes.csv`, `trajectories_off.npz`);
- LOS-DWA: `results/test_set/v4/los_dwa_v2/`;
- the encounter-specific VO: `results/test_set/v4/encounter_vo_v2/`.

**Episode attributes:** `results/test_set/v4/definition.csv` (panels, leg).

**Statistics:**
- Rates are counts of episodes.
- Continuous metrics are interquartile means (IQM, the 25 % trimmed mean) over the episodes.
  Where "goal only" is stated, the IQM covers only the episodes that reached the goal.
- Cross-track error is the RMS over each episode, in metres, from `src/metrics.py`.

**Scope:** the deployed policy is a single run, and the comparators are deterministic and run
once. No learner other than the deployed policy is reported here.

## 1. No-target episodes (30)

Composition: 30 coupled layouts with three panels each, 27 in the motifs and 1 on each of the
reference layouts L1-L3. The basin width is 9.20-9.48 m. 22 legs are straight and 8 slanted.
None has a target.

| | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|
| Goal | 28 of 30 | 21 of 30 | 26 of 30 |
| Collisions | 2 obstacle | 9 obstacle | 4 obstacle |
| RMS cross-track error (m), IQM | 2.15 | 0.66 | 0.59 |
| Mean speed (m/s), IQM | 0.749 | 0.514 | 0.534 |
| Completion time (s), IQM, all episodes | 26.9 | 35.1 | 35.7 |

Deployed policy, further detail:
- The two collisions are `FS-NT-014` (step 28) and `FS-NT-023` (step 34), both with a panel.
- Completion time: 27.0 s (IQM, goal only).
- Path-length ratio: 1.014 (IQM).
- Minimum hull clearance to a panel: 0.49 m (IQM, all episodes); 0.52 m (goal only).
- Minimum clearance to the boundary: 0.86 m (IQM).

The episode identifiers carry the generator's prefixes (FS, P2). In text, the episodes are "the
no-target episodes of the coupled part". The prefixes are not used as names.

Figure available: `results/paper_snapshots/FS-NT-010.png` (trajectory, with
`FS-NT-010_trace.csv`).

## 2. Null-encounter episodes (75)

Composition: all in the basin (decoupled part). Panels: 0, 1, 2 and 3 in 27, 22, 13 and 13
episodes. 48 legs are slanted and 27 straight. A null target is placed on a near-parallel course at a
similar speed, so that its projected DCPA, with the own vessel on its leg at the cruise speed,
is at least 4 m or the CPA falls outside the episode (`src/scenario.py`, `_place_null`).

| | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|
| Goal | 71 of 75 (0.947) | 73 of 75 | 70 of 75 |
| Collisions | 3 boundary, 1 obstacle | 2 boundary | 5 boundary |
| RMS cross-track error (m), IQM | 1.53 | 0.65 | 0.44 |
| Mean speed (m/s), IQM | 0.713 | 0.540 | 0.538 |
| Completion time (s), IQM | 28.4 | 35.7 | 35.6 |

**Engagement:**
- The deployed policy's perception engaged an encounter, classed as overtaking, in 57 of the 75
  episodes.
- The four failures are all among those 57: `BAS-NU-CV-043`, `-049`, `-066` (boundary) and
  `BAS-NU-CV-S003` (obstacle).
- The 18 episodes with no engagement all reached the goal.
- The minimum clearance to the target has a median of 4.08 m. In one failure (`BAS-NU-CV-049`)
  it was 0.18 m.
- The null failures therefore involve the encounter logic of Chapter 5, not static avoidance
  alone.

**The 27 null episodes with no panel:**

| | Deployed policy | LOS-DWA | Encounter-specific VO |
|---|---|---|---|
| Goal | 25 of 27 (2 boundary collisions: `-049`, `-066`) | 27 of 27 | 27 of 27 |
| RMS cross-track error (m), IQM | 1.34 | 0.11 | 0.10 |
| Mean speed (m/s), IQM | 0.688 | 0.553 | 0.542 |
| Completion time (s), IQM | 29.7 | 34.3 | 34.9 |

In these 27 episodes the deployed policy starts on the path, with a cross-track error of 0 at
the first step in all 27. It then departs from the path by 1-3 m (median RMS 1.20 m) with no
consistent side: the median signed mean offset is +0.15 m (lateral offset from the straight leg,
positive to port, as in `Ch04_run1_static_eval.md` section 4), to port in 52 % of the episodes.

## 3. The whole test set (Paper 3 Section 4.1, Table 11)

| | Deployed policy | SAC (three seeds) | TQC | PPO | Recurrent PPO | LOS-DWA | Encounter-specific VO |
|---|---|---|---|---|---|---|---|
| RMS cross-track error (m), IQM | 1.42 | 1.37 | 1.27 | 0.99 | 0.90 | 0.51 | 0.45 |
| Completion time, successful episodes (s), IQM | 26.2 | 25.8 | 27.3 | 30.1 | 31.0 | 36.5 | 35.2 |

- The learner columns are three-seed means. Paper 3 gives seed ranges only for success, so the
  learner columns of this table are not used in Chapter 4.
- The RMS cross-track error is taken over all episodes, so a collision that ends an episode early
  can lower it.
- Mean speed: deployed policy 0.749 m/s (IQM over the 1,000 episodes: 0.743); LOS-DWA 0.495 m/s.
  The cruise reference is 0.558 m/s (6 RPM).
- Rudder saturation fraction: deployed policy (SAC) 0.050; LOS-DWA 0.279.

## 4. Reward check, static and path terms (Paper 3 Section 2.3.6, `reward_scale_audit.md`)

Over the 1,000 episodes of the deployed policy:

**Per step when the term is active, collision episodes against goal episodes:**
- boundary 9.16 against 2.70;
- static obstacle 3.32 against 1.82.

**Realised per-step magnitudes, all episodes:**
- progress 1.45 lies above path following 1.37, the reverse of the order of their weights
  (1.5 and 3.0);
- static obstacle 2.06 of 11.0.

**How often the obstacle term is nonzero:** in 97.3 % of the coupled episodes and 43.5 % of the
decoupled ones.

**Mean return:** +26.2 in goal episodes; −361.1 in collision episodes.

## 5. Not yet available

Run 1 (`THESIS_PLAN.md` section 5, item 1) was run on 2026-12-10; its results are in
`Ch04_run1_static_eval.md`.
