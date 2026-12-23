# Section 5 tables (generated)

### f1_runs_by_scenario

| scenario | family | encounter | layout | valid / runs | goals | contact panel | contact boundary | contact target | operator stops | bridge goal stops | bridge fault stops | would-be layer stops | min target range m (median, range) | simulated twin cell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FEB-T3 | A | none | open | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |  |  |
| FX-END | A | none | open | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |  |  |
| FX-GOAL | B | crossing_starboard | open | 1 / 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1.76 (1.76-1.76) |  |
| FX-POSE | A | none | open | 1 / 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |  |  |
| JULY-1 | C | crossing_port | L1 | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |  | L1-CRP: 2 / 11 |
| JULY-2 | A | none | L1 | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |  |  |
| LAB-L1-C6 | B | head_on | L1 | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0.02 (0.02-0.02) |  |
| LAB-L1-C6R | A | none | L1 | 0 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |
| LAB-L1-R2 | A | none | L1 | 1 / 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |  |  |

### f2_family_b

| run_id | encounter | valid | outcome | bridge_stop | reached_cpa_without_stop | first_manoeuvre | max_lateral_m | max_course_alteration_deg | first_alteration_after_engagement_s | target_side_at_cpa | crossed_ahead | cpa_m | speed_reduction_mps | rule | rule_compliant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lab-C6 | head_on | True | timeout |  | True | none | 0.2 | 180 |  | port | 1 | 0 | 0 | Rule 14 | 1 |
| fx-goal | crossing_starboard | True | goal | goal | True | none | 0 | 0 |  | starboard | 1 | 1.76 | 1.78e-15 | Rules 15-16 | 0 |

### f3_outcome_agreement

| model | field_success | twin_success | runs |
|---|---|---|---|
| calibrated | False | True | 6 |
| calibrated | True | True | 2 |
| training | False | True | 6 |
| training | True | True | 2 |

### f5_perception

| run_id | family | encounter | layout | valid | target_entered_scan_s | track_confirmation_delay_s | target_tracked_share | track_position_error_median_m | track_position_error_p90_m | track_heading_error_median_deg | classification_agreement | classification_decisions | engaged_truth_none_decisions | phantom_eligible_decisions | phantom_share | decisions_with_moving_track |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lab-R2 | A | none | L1 | True |  |  |  |  |  |  |  | 0 | 0 | 316 | 0.674 | 0.674 |
| lab-C6 | B | head_on | L1 | True | 13.5 | 32.5 | 0.282 | 1.5 | 1.69 | 88.2 | 0 | 3 | 1 | 27 | 0.111 | 0.668 |
| replay-lab-C6 | A | none | L1 | False |  |  |  |  |  |  |  | 0 | 0 | 193 | 0.668 | 0.668 |
| mock-feb-test3 | A | none | open | True |  |  |  |  |  |  |  | 0 | 0 | 156 | 0.192 | 0.192 |
| july-2026-07-03-1 | C | crossing_port | L1 | True |  |  |  |  |  |  |  | 0 | 0 | 49 | 0.653 | 0.653 |
| july-2026-07-03-2 | A | none | L1 | True |  |  |  |  |  |  |  | 0 | 0 | 43 | 0.651 | 0.651 |
| fx-goal | B | crossing_starboard | open | True | 7 |  | 0 |  |  |  |  | 0 | 0 | 14 | 0.857 | 0.965 |
| fx-pose-lost | A | none | open | True |  |  |  |  |  |  |  | 0 | 0 | 16 | 0.875 | 0.875 |
| fx-path-end | A | none | open | True |  |  |  |  |  |  |  | 0 | 0 | 65 | 0.969 | 0.969 |

### Verdicts

```json
{
  "C-16": {
    "per_type": {
      "head_on": {
        "runs": 1,
        "eligible": 1,
        "pass": 1,
        "met": false
      },
      "crossing_starboard": {
        "runs": 1,
        "eligible": 1,
        "pass": 0,
        "met": false
      },
      "crossing_port": {
        "runs": 0,
        "eligible": 0,
        "pass": 0,
        "met": false
      },
      "overtaking": {
        "runs": 0,
        "eligible": 0,
        "pass": 0,
        "met": false
      }
    },
    "met": false,
    "rule": "at least 2 eligible runs pass in each of the four core types"
  },
  "C-17": {
    "field_goals": 0,
    "field_runs": 1,
    "pooled_sim_rate": 0.18181818181818182,
    "lower_bound": 0,
    "met": true,
    "variants": [
      "FIX",
      "VAR"
    ],
    "results": "C:\\Users\\hntran\\OneDrive - University of Tasmania\\Documents\\PhD\\asv-path-replanning\\asv-lidar\\static_dynamic_obstacles\\results\\test_set\\v4\\sacs0_bl3_metrics\\episodes.csv",
    "run_weighted_sim_rate": 0.18181818181818182,
    "per_cell": [
      {
        "cell": "L1-CRP",
        "field_goals": 0,
        "field_runs": 1,
        "sim_goals": 2,
        "sim_episodes": 11
      }
    ],
    "rule": "field goals >= binom.ppf(0.05, runs, pooled simulated rate)"
  },
  "C-20": {
    "runs": 8,
    "would_change_rate_median": 0.8756476683937824,
    "runs_with_stop_commitment": 4,
    "descriptive": true
  },
  "C-15 water": {
    "decisions": 1088,
    "observations_outside_space": 0,
    "first_outside": [],
    "command_path_p99_s": 568975.163560194,
    "met": false
  },
  "C-18 closed loop": {
    "outcome_agreement": [
      {
        "model": "calibrated",
        "field_success": false,
        "twin_success": true,
        "runs": 6
      },
      {
        "model": "calibrated",
        "field_success": true,
        "twin_success": true,
        "runs": 2
      },
      {
        "model": "training",
        "field_success": false,
        "twin_success": true,
        "runs": 6
      },
      {
        "model": "training",
        "field_success": true,
        "twin_success": true,
        "runs": 2
      }
    ],
    "descriptive": true
  }
}
```
