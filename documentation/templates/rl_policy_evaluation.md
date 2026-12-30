# RL policy: evaluation

Code reference for how a trained policy is tested in simulation: the test set, the episode runner and
its metrics, the published field layouts, the field test suite run on the water, and the tools for
watching a policy. Paths are under `asv-lidar/static_dynamic_obstacles/`.

| File | Role |
| --- | --- |
| `tools/tiers/test_set.py` | the evaluation of a policy on test set v4 |
| `tools/tiers/test_set_builder.py` | how the 1,000 episodes of the test set were built |
| `tools/tiers/common.py` | the policies that can be run, one evaluation episode, and the process pool |
| `tools/tiers/episode_record.py` | the metrics recorded in an episode |
| `src/metrics.py` | exact clearance geometry, and the summary statistics of the Paper 2 comparison |
| `src/paper2_set.py` | the three published field layouts L1–L3 and the field rules for a sailable target |
| `src/field_test_cases.py` | the field test suite: 15 named cases, easy_1 … hard_5 |
| `tools/tiers/field_suite.py` | the search that produced the field test suite's cases |
| `src/setups.py` | loads a test-set episode or a field case by name, in one format |
| `src/test_asv.py` | watches a policy on any set, optionally recorded as MP4 |
| `src/trained_runs.py` | finds a trained policy, its learner and its formulation |
| `src/episode_viewer.py` | the window, its keys and the video of `test_asv.py` |
| `src/reference_controller.py` | a predictive line-of-sight comparator using onboard measurements only |
| `src/play.py`, `src/render.py` | manual driving, and the window with its telemetry panel |

Training and the validation set are in `rl_policy_training.md`; the environment, its `info` keys and
the panel's source (`_panel_view`) in `rl_policy_env.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Measure a trained policy on scenarios it has not seen, and watch it. |
| **Input** | a model file and a test set |
| **Output** | one row per episode (`episodes.csv`) and summary tables |
| **Run** | `python src/test_asv.py easy_1` shows one episode; `python tools/tiers/test_set.py` runs the test set (from `static_dynamic_obstacles/`) |
| **Read first** | [rl_policy_env.md](rl_policy_env.md) |
| **Read next** | [safety_layer.md](safety_layer.md) |

## Contents

1. Purpose and conventions
2. Test set v4 (`test_set_builder.py`, `test_set.py`)
3. One evaluation episode (`common.py`, `episode_record.py`)
4. Clearance geometry and summary statistics (`metrics.py`)
5. The published field layouts (`paper2_set.py`)
6. The field test suite (`field_test_cases.py`, `field_suite.py`)
7. Set-ups by name (`setups.py`)
8. Watching a policy (`test_asv.py`)
9. The reference controller (`reference_controller.py`)
10. Manual driving and the window (`play.py`, `render.py`)
11. Glossary

---

## 1. Purpose and conventions

A policy is judged on scenarios it never saw in training or checkpoint selection. Every evaluation
here follows the same rules:

- **Deterministic actions**: the mean of the policy's action distribution (`EpisodeActor`, see
  `rl_policy_training.md`, section 4.10).
- **Fixed scenarios and seeds**: each episode is a stored scenario plus an episode seed, which fixes
  sensor noise and, where the plant is randomised, the hull parameters. The same policy on the same
  episode gives the same result, so a result can be reproduced and compared row by row.
- **Safety layer off** unless asked for: the result then belongs to the policy alone.
- **No reward normalisation**: `VecNormalize` only scaled training rewards, so evaluation loads the
  model without it.
- **Plants**: the **randomised** plant draws the hull parameters from the training randomisation per
  episode seed (test set v4); the **identified** plant is the vessel model identified from the July
  field runs, without randomisation (field test suite).
- **Outcome**: a collision counts before a goal, as in the reward; otherwise goal or time-out.

**Coupled / decoupled.** Coupled scenarios generate the encounter with three panels in place, so it can
happen beside a panel; decoupled scenarios keep panels clear of the encounter. In the code, coupled
scenarios are named "field" or "FS-" (field set); the name refers to the layout family.

---

## 2. Test set v4 (`test_set_builder.py`, `test_set.py`)

### 2.1 Composition

The test set merges two sources, neither used for training or tuning:

- the **frozen suite**: 800 constant-velocity scenarios in eight cells (basin: head-on, crossing,
  overtaking, being overtaken, null; channel: head-on, crossing, overtaking), plus the same scenarios
  rerun with a reactive target and, for head-ons, a non-compliant one;
- the **Paper 2 set**: the three published field layouts (L1–L3) × five encounters × 20 draws, each
  with a fixed-speed (`FIX`) and a varying-speed (`VAR`) twin, plus 10 no-target runs per layout.

It was refined in four versions; each keeps the previous one except for the listed change:

| Version | Change |
| --- | --- |
| 1 | twins collapsed (each underlying scenario once, its variant rotating across the cell); near-duplicates removed until 1,000 remain, no cell losing more than 25 % |
| 2 | episodes whose own hull started in contact with a panel replaced (on L1 the being-overtaken start fell on a panel) |
| 3 | straight survey lanes and more panel arrangements: part of each layout cell replaced by new coupled arrangements (`FS-` cells), slanted basin episodes by straight ones, and no-target and dense overtaking episodes added for balance |
| 4 | the 67 episodes that no manoeuvre could solve after the target is first tracked, with 0.2 m clearance, replaced by fresh episodes of the same cell that pass the same test |

**Near-duplicate removal (version 1).** Each scenario becomes a feature vector (own start pose, path
midpoint, slant and bend, channel width; target spawn, heading, speed, DCPA, TCPA, crossing angle;
panel centres), standardised over the pool. Repeatedly, the scenario whose nearest neighbour in its own
cell is closest is removed.

**The oracle test (version 4).** `oracle_feasibility.py` rolls out a library of manoeuvres with
perfect foresight, the true vessel model and the policy's action space. An episode stays only if some
manoeuvre that starts at or after the moment the onboard perception first tracks the target reaches
the goal while keeping 0.2 m clearance. Episodes failing it fell in three groups: tight (solvable only
below the margin, 35), decided before the target can be seen (25) and unsolvable (7).

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py | OUT = ROOT | V4_ROUNDS

The constants: the target size and largest cut per cell, the frozen suite's seed base, the start gap of
regenerated episodes, the L1 being-overtaken start fix, the version 3 replacement shares, and for each
version its own seed blocks, unused by any other set, so no test episode can coincide with a training,
validation or other test episode.

### 2.2 Shared parts of the builder

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::build

Dispatches to the build of the selected version.

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_load

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_save

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_manifest_digest

A built version is cached and reused as long as its digest matches the recorded definition. The
**manifest digest** is the SHA-256 of every episode's scenario digest: any change to any episode changes
it.

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_start_clear

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_features

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_trim

The start check of version 2, and the feature vector and near-duplicate removal of version 1
(section 2.1).

### 2.3 Building version 4

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_oracle_init

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_oracle_job

Each process of the oracle pool holds one environment (safety layer off).

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_verdict

The oracle's verdict on a version 3 episode: `unsolvable`, `decided before tracking`, `tight` or `ok`.

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::build_v4

1. Version 3 is built and the oracle's verdict on each of its episodes is read. Every episode not `ok`
   opens a replacement slot.
2. The slots are filled (`_fill_slots`).
3. Each replacement gets an identifier ending in `-R<nnn>` and records which episode it replaces and why.
4. The new set is version 3 minus the dropped episodes plus the replacements. The set and its report are
   cached.

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_Replacements

`draw` makes one replacement candidate of the same kind: a frozen-suite episode (straight or slanted)
of the same class and target behaviour, a coupled `FS-` episode of the same encounter, speed variant
and leg type, or a layout episode of the same cell, each from version 4's own seed blocks.

@code static_dynamic_obstacles/tools/tiers/test_set_builder.py::_fill_slots

Up to 8 rounds: two candidates per open slot are drawn and graded by the oracle in parallel; the first
candidate that is solved after tracking, with the margin kept, fills the slot. The build stops with an
error if any slot is still open.

### 2.4 Records and evaluation (`test_set.py`)

@code static_dynamic_obstacles/tools/tiers/test_set.py::write_definition

`definition.csv` lists every episode (identifier, source, cell, class, variant, episode seed, panel
count, leg type, scenario digest); `definition.json` holds the build report and the manifest digest.

@code static_dynamic_obstacles/tools/tiers/common.py | OUTCOME_COLUMNS = | return pd.DataFrame(table).round(3)

Per group: the episode count, success rate, target-collision rate, other-collision rate (boundary or
panel), and the further columns asked for; the test set adds the time-out rate.

@code static_dynamic_obstacles/tools/tiers/test_set.py::main

The default is version 4, the current set (`--version` selects an earlier one). With `--model` it evaluates a policy,
with `--policy` one or more classical comparators, with neither it only writes the definition.

@code static_dynamic_obstacles/tools/tiers/test_set.py::_reusable

Evaluation is deterministic, so rows of the previous version are reused for episodes whose identifier
and scenario digest are unchanged; only new episodes are run.

@code static_dynamic_obstacles/tools/tiers/test_set.py::evaluate

For each safety-layer mode: run every episode in the pool (section 3) with the safety layer switched in
every worker, keep each episode's true trajectories in `trajectories_<mode>.npz` (for the offline
COLREGs checks), and write `episodes.csv` and `summary.txt` (overall, by source, by cell and by
variant) to `results/test_set/v4/<tag>/`.

---

## 3. One evaluation episode (`common.py`, `episode_record.py`)

### 3.1 The policies

@code static_dynamic_obstacles/tools/tiers/common.py | CONTROLLERS = | "wrong_way":

@code static_dynamic_obstacles/tools/tiers/common.py::make_controller

@code static_dynamic_obstacles/tools/tiers/common.py::make_policy

The comparators a test can run instead of a model: line-of-sight with a dynamic window (`los_dwa`), two
velocity-obstacle controllers (`colregs_vo`, `encounter_vo`) and the reference controller (section 9).
Three **scripted** policies serve checks of the reward: a path follower, and the same follower turning the
compliant way or the wrong way when it gives way. `make_policy` turns any of them, or a trained model,
into one function from the observation to the action.

### 3.2 `run_episode` and its record

@code static_dynamic_obstacles/tools/tiers/common.py::run_episode

Resets the environment on the stored scenario and seed, runs the policy to the end of the episode and
returns the record's row. `keep_traj` adds the true own and target tracks, for the per-rule COLREGs checks
computed offline.

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord.__init__

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord.add

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord._add_reward

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord._add_clearances

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord._add_encounters

Each step accumulates:

- the return, and every reward term's weighted integral and active steps (the reward scale audit);
- the frames and integral of each COLREGs violation part;
- the rudder command, and the exact hull clearances to panels, walls and targets (section 4);
- the ship-domain intrusion (deepest and time inside), from the reward's state;
- the engaged encounters and how often the compliant turn was to port outside an overtake;
- emergency stops and their reasons, and the closest range to any target.

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord.trajectories

@code static_dynamic_obstacles/tools/tiers/episode_record.py::EpisodeRecord.row

The result row. Beside the outcome and classification it holds the metrics of the results table:

| Metric | Definition |
| --- | --- |
| `completion_time_s` | steps × 0.5 s |
| `path_length_m`, `path_efficiency` | length of the sailed track, and its ratio to the reference path length |
| `rms_cte` | $\sqrt{\frac{1}{N}\sum e_k^2}$ of the cross-track error $e_k$ |
| `min_obstacle_clearance`, `min_boundary_clearance`, `min_target_clearance` | smallest hull-to-surface distances over the episode |
| `mean_abs_rudder_rate` | $\frac{1}{N-1}\sum \lvert\delta_{k+1}-\delta_k\rvert / 0.5$ s, with $\delta$ the commanded angle in degrees |
| `rudder_saturation_fraction` | share of steps with $\lvert a_0\rvert \ge 0.99$ |
| `control_effort` | $\sum a_{0,k}^2 \times 0.5$ s, the squared normalised rudder command integrated over time |
| `domain_intrusion_max`, `domain_time_s` | deepest intrusion into the target's ship domain (fraction of its radius), and time inside it |
| `colregs_violation_time_s` | time with any COLREGs penalty term active |

### 3.3 The pool

@code static_dynamic_obstacles/tools/tiers/common.py::_init_worker

Each worker process holds one environment and the model, limited to one PyTorch thread. `overrides`
set `constants` values in every worker, for A/B switches such as the safety layer. A run trained with
run-time switches is evaluated with them.

@code static_dynamic_obstacles/tools/tiers/common.py::load_model

Loads a model with the learner its run recorded.

@code static_dynamic_obstacles/tools/tiers/common.py::run_pool

Runs the episode jobs in a process pool, one episode per task, results in job order.

---

## 4. Clearance geometry and summary statistics (`metrics.py`)

The environment does not report true clearances: the nearest value it exports is a LiDAR beam range,
measured from a sensor 0.86 m ahead of the vessel origin, which on a spot check read 0.52 m where the
hull was 0.09 m from the panel. The clearances are therefore computed exactly from the polygons.

@code static_dynamic_obstacles/src/metrics.py::_point_segment_distances

The distance from every point to every segment, vectorised. With $a, b$ a segment's ends and $p$ a
point, the closest point is $a + t(b-a)$ with
$t = \operatorname{clip}\!\left(\frac{(p-a)\cdot(b-a)}{\lVert b-a\rVert^2}, 0, 1\right)$.

@code static_dynamic_obstacles/src/metrics.py::polygon_distance

For two convex polygons that do not overlap, the minimum distance is attained between a vertex of one
and an edge of the other, so the smallest vertex-to-edge distance in both directions is exact. Overlap
gives 0.

@code static_dynamic_obstacles/src/metrics.py::min_obstacle_clearance

@code static_dynamic_obstacles/src/metrics.py::lateral_border_clearance

The hull's distance to the nearer side wall. The all-wall clearance is dominated by the start pose
(the start line is 2 m from the end wall), so the lateral component is the one that measures corridor
keeping.

@code static_dynamic_obstacles/src/metrics.py::iqm

The interquartile mean: the mean of the values between the 25th and 75th percentiles, robust to a few
extreme episodes.

@code static_dynamic_obstacles/src/metrics.py::stratified_bootstrap_ci

A percentile bootstrap confidence interval: the statistic is recomputed on 10,000 resamples, each drawn
with replacement **within each stratum** (obstacle count), and the 2.5th and 97.5th percentiles are
returned. Resampling within strata keeps the set's design, since difficulty varies with obstacle count.

`EpisodeRecorder` and `summarise` are the per-episode recorder and per-method summary of the Paper 2
comparison; the Paper 3 runner (section 3) uses the same definitions through the functions above.

---

## 5. The published field layouts (`paper2_set.py`)

@code static_dynamic_obstacles/src/paper2_set.py | LAYOUTS: | EPISODE_SEED_BASE

The three layouts of the published field trials, measured from the published figure (calibrated on the
10 × 25 m workspace, ±0.02 m) and rounded to 0.1 m. Each has a leg from $y = 2$ to $y = 22$ m and three
1 m square panels. L1 is straight; L2 and L3 are slanted by 14°.

| Layout | Leg | Panel centres (m) |
| --- | --- | --- |
| L1 | (5, 2) → (5, 22) | (5.0, 8.0), (7.2, 15.7), (2.0, 16.5) |
| L2 | (3, 2) → (8, 22) | (2.0, 8.5), (7.2, 9.3), (6.0, 17.0) |
| L3 | (7, 2) → (2, 22) | (1.5, 8.5), (6.5, 8.5), (5.0, 17.0) |

`ENCOUNTERS` maps the five codes (HO, CRP, CRS, OT, BO) to the generator's class and crossing side.

@code static_dynamic_obstacles/src/paper2_set.py::panel_polygons

@code static_dynamic_obstacles/src/paper2_set.py::stop_box

**The field rules.** A target scenario must be one a second model vessel can actually sail in the
basin:

- the target hull starts at least the wall margin inside the walls;
- it holds **one heading** for the whole run;
- it stops short of the wall (the stop box), and the encounter is over a set time before it does;
- its speed, and a varying-speed twin's final speed, lie in 0.20–1.10 m/s.

@code static_dynamic_obstacles/src/paper2_set.py::nominal_check

Runs the scenario once with the own ship holding its leg at cruise (`nominal_encounter`) and returns the
target hull's closest approach to a panel, how far its heading turned, when it stopped at the wall, and
the time of the closest point of approach.

@code static_dynamic_obstacles/src/paper2_set.py::field_feasible

Applies the field rules to that run: panel clearance, heading change, and the stop after the encounter.

@code static_dynamic_obstacles/src/paper2_set.py::speed_profile

The varying-speed twin's single speed change: at a random fraction of the drawn TCPA, to a slower or
faster speed (even odds, the other direction if one does not fit the field range), ramped at the model
vessel's acceleration. It depends only on the scenario's seed, so the twin is reproducible.

@code static_dynamic_obstacles/src/paper2_set.py::varying_twin

The same scenario with the speed profile: only the target's speed differs, so the pair isolates its
effect.

---

## 6. The field test suite (`field_test_cases.py`, `field_suite.py`)

The suite is what is run on the water: 15 named cases, three modes × the five encounters.

| Mode | Static scene |
| --- | --- |
| `easy` | open basin, straight leg (5, 2) → (5, 22), no panels |
| `medium` | layout L1 |
| `hard` | layout L2 or L3 (stated per case) |

| Number | Encounter | Own ship's obligation |
| --- | --- | --- |
| 1 | head-on | Rule 14: both alter to starboard |
| 2 | crossing, target to starboard | Rules 15 and 16: give way |
| 3 | crossing, target to port | Rule 17: stand on |
| 4 | overtaking | Rule 13: the own ship overtakes a slower target |
| 5 | being overtaken | Rule 13: a faster target overtakes; the own ship stands on |

So `easy_1` is the open-basin head-on, and `hard_3` the crossing from port on L2 or L3.

### 6.1 Building a case

@code static_dynamic_obstacles/src/field_test_cases.py | MODES = ( | GENERATOR_NAMESPACE

The modes, encounter numbering, layouts per mode, the open leg, the L1 being-overtaken start fix (the
default start would place the own ship on the (5, 8) panel), and the generator stage and seed namespace.

@code static_dynamic_obstacles/src/field_test_cases.py::flags_for

The generator flags of a case: the leg, the panels as fixed obstacles, the target stop box, the
start fix where it applies, and the crossing side.

@code static_dynamic_obstacles/src/field_test_cases.py::build

The generator's draw for a case, a constant-velocity target on the fixed layout. The same call builds
the candidates during the search and the cases here, so a case is rebuilt exactly.

### 6.2 The case records

@code static_dynamic_obstacles/src/field_test_cases.py | # --- The | "nominal_min_target_range_m

Each record holds:

- **the draw**: layout, encounter, generator seed, episode seed and the scenario digest;
- **the field set-up**: the own ship's position and heading at $t = 0$ (at cruise), the target's start,
  heading and speed, and the predicted TCPA and DCPA, with times counted from the moment the own ship
  passes `own_at_t0`;
- **the simulated verification** of the deployed policy: `nominal` (identified plant, over 10
  sensor-noise seeds), `robust` (randomised plant, start and target launch perturbed), whether the
  nominal run meets the rule conditions of the COLREGs check, its duration and closest target range.

The records are written by `field_suite.py --write` between the `BEGIN CASES` and `END CASES` markers.

### 6.3 The selection (`field_suite.py`)

Each cell draws candidates under the field rules and the test set's start check (own hull 0.30 m clear
of every panel), from its own seed block. A candidate is kept when the deployed policy reaches the goal
on the identified plant on every nominal seed. The **robust** score repeats the case with the plant
drawn from the training randomisation, the start heading and lateral position perturbed and the target
launched early or late, the set-up errors of the field. Per case the selection takes the most robust
kept candidate, then one whose nominal run meets the rule conditions, then the smallest drawn DCPA, the
encounter that most needs a manoeuvre.

### 6.4 Access

@code static_dynamic_obstacles/src/field_test_cases.py::TestCase

The interface the field bridge reads (the same as the July bridge's `TestCase`): the case names by mode,
the leg, the panels, the target, the scenario with its episode seed (rebuilt and checked against the
recorded digest, so a changed generator or constant is detected), and the **field sheet**: what the
crew sets up for the run (leg, panel centres, own ship and target starts, target heading and speed, the
wall margin at which the target stops, and the closest-approach time).

@code static_dynamic_obstacles/src/field_test_cases.py::simulate

One episode of a case with the deployed policy, as the suite was verified: identified plant (unless
`randomised`), the environment's emergency stop off, the start at cruise. `main()` lists the cases,
prints a field sheet, or simulates cases over several seeds (exit status 1 if any fails); without a case
name it simulates the case of its CONFIG section.

---

## 7. Set-ups by name (`setups.py`)

@code static_dynamic_obstacles/src/setups.py | """Scenarios by name | FIELD_NAME

A **set-up** is everything `ASVLidarEnv.reset` needs to replay an episode: the scenario, the episode
seed, the class, a description, the set and the plant. Test-set episodes and field cases load through
the same format, so the simulator viewer (`test_asv.py`) and the field bridge
(`field_deployment/DYNAMIC/udp_live_p3.py --scenario`) read them the same way.

@code static_dynamic_obstacles/src/setups.py::which

@code static_dynamic_obstacles/src/setups.py::_test_set

Loads the built test set v4 and refuses it if its digest differs from the recorded definition.

@code static_dynamic_obstacles/src/setups.py::load

One set-up by name: a field case (`easy_1` … `hard_5`) or a test-set identifier (an optional `TS4:`
prefix is accepted). A test episode whose cached scenario differs from the definition's digest is
refused.

@code static_dynamic_obstacles/src/setups.py::suite

@code static_dynamic_obstacles/src/setups.py::env_kwargs

The environment arguments for a plant: identified (no randomisation) or randomised (the training
scale).

---

## 8. Watching a policy (`test_asv.py`)

`test_asv.py` loads a policy and runs it on a chosen set in the window, optionally recording MP4. It
changes nothing on disk except the videos and the validation-set cache.

```bash
python src/test_asv.py                                  # the case and the choices of CONFIG
python src/test_asv.py easy_1 medium_2 hard_5
python src/test_asv.py --set test --encounter crossing --episodes 3
python src/test_asv.py BAS-CR-CV-003 --save-mp4 --headless
```

@code static_dynamic_obstacles/src/test_asv.py | # CONFIG | FPS =

The usual choices are set once in the **CONFIG** section at the top of the script, with the allowed values
beside each name. They are the defaults of the options, so an option in the command replaces them for that
run only. The other scripts with options have the same section.

@code static_dynamic_obstacles/src/command_line.py::parse_args

@code static_dynamic_obstacles/src/test_asv.py | SETS = | TRAINING_STAGE

@code static_dynamic_obstacles/src/test_asv.py::parse_args

The sets: `test` (test set v4), `field` (the 15 cases, every case in order unless
`--episodes` is given), `validation` (the 270 episodes as training evaluates them) and `training`
(fresh stage-7 scenarios). `--plant` overrides the set's plant; `--safety on` adds the safety layer.

### 8.1 Finding the policy (`trained_runs.py`)

@code static_dynamic_obstacles/src/trained_runs.py::find_model

The run's `best_model.zip` from `--algo` and `--seed`, or a named run folder or `.zip`.

@code static_dynamic_obstacles/src/trained_runs.py::run_config

@code static_dynamic_obstacles/src/trained_runs.py::learner_of

@code static_dynamic_obstacles/src/trained_runs.py::run_label

@code static_dynamic_obstacles/src/trained_runs.py::frozen_baseline

@code static_dynamic_obstacles/src/trained_runs.py::install_overlay

The validation and training sets are built with the formulation overlay the run trained with; the test
set and the field suite run without it, as their own scripts run them.

### 8.2 Choosing the episodes

@code static_dynamic_obstacles/src/test_asv.py::choose_episodes

The named episodes in order, or a random choice from the filtered set (printed, so an episode can be
replayed by name).

@code static_dynamic_obstacles/src/test_asv.py::validation_set

The validation set as `FieldEvalCallback` builds and seeds it (episode $i$ with seed $900{,}000 + i$),
named `DEV-<class>-<nn>` for the decoupled part and by case identifier for the coupled part. Building it
takes several minutes, so it is cached per formulation digest.

@code static_dynamic_obstacles/src/test_asv.py::vessel_model

### 8.3 Running and showing them

@code static_dynamic_obstacles/src/test_asv.py::main

Resolves the model and its learner, installs the overlay where needed, chooses the episodes and the
plant, and builds the environment (window only when shown or recorded). One line per episode reports the
outcome, steps, duration and return.

@code static_dynamic_obstacles/src/test_asv.py::run_episode

Resets on the set-up, then steps with deterministic actions while the viewer handles the keys and appends
each frame to the video.

@code static_dynamic_obstacles/src/episode_viewer.py::EpisodeViewer

@code static_dynamic_obstacles/src/episode_viewer.py::_FrameClock

Keys: SPACE pause, N next, 1–7 panel blocks, `,` `.` `L` panel history, ESC or Q quit. The last frame is
held for 1.5 s. The renderer's own clock is replaced, so the window runs at the asked rate and a recording
without a window does not wait.

---

## 9. The reference controller (`reference_controller.py`)

A comparator independent of any trained policy, and a check that the scenarios can be solved from
onboard information. It uses only what the vessel can know: the path and map, the estimated pose and
velocities, the gated LiDAR scan and the tracks. Simulator truth never enters its choice. It is a
diagnostic comparator, not a certified COLREGs controller.

@code static_dynamic_obstacles/src/reference_controller.py::hull_separation

A conservative gap between two inflated vessel rectangles by the separating-axis test: for each of the
four rectangle axes, the projected centre distance minus both half-extents. A positive maximum
separates the hulls, and is a lower bound on the true distance.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | def action | return self

The current state from estimates: pose, velocities, the path's tangent and starboard normal, the lateral
offset from the path and the distance remaining. With nothing in sensor range and no tracks it simply
follows the path at cruise.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | overtaking | terminal_lateral

**Candidates.** A grid of lateral offsets (−3.5 to 3.5 m in 0.5 m steps) × speed fractions (stop to
cruise, up to 1.5 × cruise when overtaking) × return times (6 s, 10 s, never). Each is rolled out over
16 s with the identified manoeuvring model (`dyn.rk4_step`), starting from the measured state, with the
rudder servo state, its dead time and the command rate limit, and with a line-of-sight steering law to
the offset path.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | cost = 0 | feasible &

**Cost and feasibility.** The base cost prefers small and steady offsets, progress and a return to the
path:

$$J = 0.6\,o^2 + 0.25\,(o - o_{prev})^2 - 1.6\,\text{progress} + 1.4\,y_{end}^2.$$

A heavy penalty stops a candidate from crossing the goal gate off the path. The predicted hull must
keep 0.10 m from every wall, using the oriented hull's support distance to each wall's half-plane.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | mask = ranges | feasible

**Static returns.** Scan points (with returns near tracks removed) are kept for 20 frames, thinned to a
0.25 m grid, and scored by an elliptic clearance around the predicted hull,
$\ell = \sqrt{(x_{long}/1.40)^2 + (y_{lat}/1.10)^2}$; a candidate needs $\ell \ge 1$.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | target_gaps | cost -= 18

**Targets.** Each track is predicted at constant velocity. A candidate must keep a separating-axis
hull gap of 0.4 m; a centre distance below 2.6 m adds cost. When the own ship gives way, the compliant
side is latched per target and only offsets on that side are allowed while the encounter is engaged.
When being overtaken, offsets are expensive (stand on). When overtaking, the cost commits to a complete
pass instead of returning to the path too early.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController.action | eligible | return self

**Selection.** While standing on, holding the path at cruise wins if it is feasible. With no feasible
rule-compliant candidate, the rule is relaxed in extremis; otherwise the least-cost permitted candidate
is taken and marked as a fallback in the diagnostics, never presented as safe.

@code static_dynamic_obstacles/src/reference_controller.py::ReferenceController._command

The command for the chosen offset and speed: a line-of-sight heading to the offset path, corrected for
measured sideslip, a proportional-derivative rudder on the heading error and yaw rate, and the
throttle for the speed fraction. The controller also advances its own copy of the rudder servo, so the
next rollout starts from the rudder's actual state.

---

## 10. Manual driving and the window (`play.py`, `render.py`)

`play.py` drives the environment by hand (arrow keys: the helm holds where it is set, so a steady rate
of turn can be held) or with random actions. Both modes check the observation contract on every step,
so a shape, type or range error appears at once instead of deep into a training run.

@code static_dynamic_obstacles/src/play.py::check_observation

Every observation key must have the declared shape and type, be finite and lie within its declared
bounds; each violation is returned as a message.

`render.py` draws the basin on the right and a telemetry panel on the left. **The panel shows only
values the environment put in `info`** (assembled once in `env._panel_view`), never a separate
computation, so the panel and the logs cannot disagree. Each COLREGs sub-term is shown with the reason
it holds its value, so a zero can be told apart from a stuck gate.

@code static_dynamic_obstacles/src/render.py | CLIP_WARN | HISTORY =

Seven blocks, toggled by the number keys (run, ego, perception, COLREGs, reward, observation health,
clearance); COLREGs and reward are open by default. Colour has four meanings only: red for a class
mismatch or a clip rate above 10 %, amber for an engaged encounter or a COLREGs sub-term above 0.5. The
last 200 steps are kept for scrubbing back and forward.

@code static_dynamic_obstacles/src/render.py::Renderer.draw

Draws a frame: the walls, panels, targets with their heading markers, LiDAR beams and boundary rays,
the path, the path-target, look-ahead and goal markers, the own ship with its collision hull, and the
telemetry panel; then waits for the frame rate and, when recording, writes the frame.

---

## 11. Glossary

| Term | Meaning |
| --- | --- |
| **cell** | a group of test episodes of one source, scene and encounter (for example basin head-on, or L2 crossing from port) |
| **DCPA / TCPA** | distance at and time to the closest point of approach |
| **digest** | a SHA-256 fingerprint of a scenario's parameters; a changed scenario has a different digest |
| **episode seed** | the seed that fixes an episode's sensor noise and, for a randomised plant, its hull parameters |
| **field rules** | the conditions for a target a model vessel can sail in the basin: one heading, speed 0.20–1.10 m/s, starts inside and stops short of the walls after the encounter |
| **field sheet** | the set-up of a field case for the crew: leg, panels, own and target starts, target heading and speed |
| **FIX / VAR** | a target at constant speed / the same target with one speed change |
| **identified / randomised plant** | the vessel model identified from field data / drawn per episode from the training randomisation |
| **IQM** | interquartile mean, the mean of the middle 50 % |
| **manifest digest** | the fingerprint of a whole set, over every episode's digest |
| **oracle test** | the check that some manoeuvre starting after the target is first tracked reaches the goal with 0.2 m clearance |
| **separating-axis test** | two convex shapes are apart if their projections on some axis do not overlap |
| **stratified bootstrap** | resampling with replacement within each group, to estimate a confidence interval |
