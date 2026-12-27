# Field trials: the trial analysis

Code reference for `asv-lidar/field_deployment/DYNAMIC/trial_analysis/`. These scripts turn the
field-trial sessions' logs into the tables F1 to F6 of Paper 3's field-results section, and into
the verdicts of the field claims C-15 to C-20. They read files only; the bridge
(`udp_live_p3.py`, `field_trials_bridge.md`) writes the logs during the trials, and the analysis
runs afterwards.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Turn the logs of the field trials into results. |
| **Input** | a session folder: run sheet, bridge logs and measured tracks |
| **Output** | tables F1 to F6 (F6: runs with the safety layer in control) and a verdict for every field claim |
| **Run** | `python twin.py <session>`, then `python make_tables.py <session>` (from `trial_analysis/`) |
| **Read first** | [field_trials_bridge.md](field_trials_bridge.md), section 8 |
| **Related** | [rl_policy_evaluation.md](rl_policy_evaluation.md): the same measures in simulation |

## Contents

1. Purpose and the claims
2. Inputs and the order of use
3. `trial_io.py`: loading a session
4. `trial_metrics.py`: per-run metrics, rule checks, perception and the shadow layer
5. `twin.py`: the closed-loop twin of each run
6. `open_loop.py`: logged commands through the vessel models
7. `coverage.py`: the identified vessel against the training randomisation
8. `make_tables.py`: tables and verdicts
9. `synthetic.py` and `selftest.py`: testing the analysis
10. Glossary

---

## 1. Purpose and the claims

The field trials test whether the simulated behaviour carries over to the water. Each claim has a
registered test, fixed before the trials:

| Claim | Question | Computed by |
| --- | --- | --- |
| C-15 (water part) | Was every observation valid, and did every command go out in time? | `make_tables.c15_water` |
| C-16 | In each core encounter type, did the runs satisfy the COLREGs conditions the reward encodes? | `trial_metrics.c16_verdict` |
| C-17 | Is the field success rate consistent with the simulated rate of the same cells? | `make_tables.c17` |
| C-18 | Does the calibrated vessel model predict the field better than the training model? | `open_loop.py` (open loop), `twin.py` (closed loop) |
| C-19 | Does the real vessel lie inside the range of vessels the policy trained on? | `coverage.py` |
| C-20 | How often would the shadow safety layer have intervened? | `make_tables.c20` (descriptive) |

The field runs come in three **families**:

- **A:** no target: path following and static obstacles;
- **B:** encounters in the open basin;
- **C:** the test-set layouts L1 to L3 with a target, comparable cell by cell with simulation.

## 2. Inputs and the order of use

```text
<session>/run_sheet.csv
<session>/runs/<run_id>/decisions.jsonl, shadow.jsonl    (the bridge's logs, unchanged)
<session>/ground_truth/<run_id>_target.csv               (the target's measured track)
<session>/ground_truth/<run_id>_own.csv                  (optional: the own ship's measured track)
```

- **Run sheet:** one row per run, invalid runs kept and flagged. Columns: run ID, session,
  scenario, family, encounter, layout, repeat, valid (1/0), the operator's outcome, notes.
- **Ground-truth track:** a time column (`t_run`, seconds from the run's first decision, or
  `t_unix`), then `x` and `y` in the registered map frame. Optional columns are `heading_deg` and
  `speed`.

```bash
python twin.py <session> --calibrated <fit>.json
python make_tables.py <session> [<session2>] --calibrated <fit>.json
python open_loop.py --bluefin-data <calibration logs> --sessions <session-2 folder> --calibrated <fit>.json
python coverage.py --identified <fit>.json --intervals <sets>.json
```

The analysis compares like with like: every field metric is computed as the simulator computes
it, using the simulator's own functions wherever they exist.

---

## 3. `trial_io.py`: loading a session

### 3.1 Paths and constants

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py | HERE = Path | "contact_target

- The simulator's sources go first on the import path.
- Next comes the identified vessel model (`bluefin/`), placed **ahead of the installed packages**.
  Its module `validate` has the same name as a module of `configobj`, which Ubuntu's Python 3.12
  installs system-wide.
- The diagnostics and the field folder (for `p3_bridge`) follow, and last the July folder
  (`../STATIC/`), whose Paper 2 hull `ship_model` the vessel model's `validate` imports through
  `baseline_v2` for its comparison with v2.
- `DT` is the decision interval, 0.5 s.
- The allowed values of each run-sheet column are listed. The mappings translate between the run
  sheet's names and the simulator's: encounter to class and crossing side, encounter to the test
  set's cell code, and the operator's outcome to the simulator's outcome string.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::load_module

Imports a file under a unique module name, for files whose names would clash with another module
(the tiers' `common.py`).

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::wrap180

### 3.2 A run's logs: `FieldRun` and `load_run`

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::FieldRun

One bridge run, with one array entry per decision:

- the geometry: path, boundary, panels, start, goal;
- the times;
- the pose and ego motion that perception read;
- the policy's action, and the issued rudder (simulator and vessel conventions), rpm and S2;
- who issued each command (the policy, the layer, the operator's stop or an automatic stop), and the
  operator-stop state;
- the command the vessel last received (`tx_vessel_rudder`, `tx_rpm`) and whether each one was sent. This
  differs from the issued command after a failed send and after an automatic stop;
- the bridge's automatic stop, if there was one: its kind, reason and decision;
- the tracks and encounter contexts, and the shadow layer's records;
- the observations, and the command latency.

`pauses` counts the presses of the pause key, and `start_press_s` is the time from the first decision back to
the press that started the policy. A paused run is kept and reported, but `load_session` marks it not valid.

`policy_span` is the number of decisions before the first command not from the policy or the layer: a
pause, the operator's stop or the bridge's automatic stop. Everything after it is no longer the policy's behaviour.
`stop_kind` names what ended it (`goal`, `path end`, `pose lost`, `telemetry lost`, `operator`, `paused`, `layer` for a
stop by the safety layer in control, or empty when the log ends under the policy). `bridge_stop_k` is the
first decision stopped by the operator or the bridge: the layer's own figures end there. `no_send` marks a run in which nothing reached the vessel.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::load_run

1. It reads `decisions.jsonl`, takes the header, and sorts the decisions by index. The shadow
   layer's records are indexed by decision.
2. **Times.** `t` counts from the first decision. `t_unix` converts each decision's release time
   to UTC: the header's wall-clock start, plus the decision's release time, minus the clock value
   at the start. The bridge records that start value as `perf_counter_at_start` (its release times
   are `time.perf_counter()` readings); the synthetic session records it as `monotonic_at_start`,
   and either is read.
3. The pose and ego motion are taken from the perception record (what perception actually used),
   or from the sensor frame if absent.
4. **Automatic stops.** The stop is read from its own record, or from `summary.json`. They begin at the first decision whose
   record names one (`auto_stop`): a layer in control may still brake after the goal. In the decisions
   that follow, `sent_message` holds the zero command sent in place of the policy's, and the source
   becomes `auto stop: <kind>`. `parse_cmd` reads rudder and propulsion from the text sent.
5. Every column is filled as an array.

### 3.3 The run sheet

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::load_run_sheet

Reads the sheet and normalises the spelling (family in capitals, encounter and outcome in lower
case). `valid` is read as a yes/no value. Any value outside the allowed lists stops the analysis
with the run and the field named: a typo cannot silently drop a run from a claim.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::sim_cell

The test set cell of a family C run (for example `L1-HO`), used to look up the simulated rate of
the same cell.

### 3.4 Tracks

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::Track

A measured track on the run's time base. `at(times)` interpolates position, heading and speed
linearly. The heading is stored unwrapped, so that interpolating between 359° and 1° gives 0°, not
180°. `covers` tells whether a time lies inside the track.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::ground_speed

Speed by **centred differences**: for each sample, the distance between the samples about 0.5 s
before and after it, divided by their time difference (a 1 s span). At the ends of the track the
nearest pair is used.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::make_track

Sorts the samples by time and computes the speed if none is given. Without a heading column, the
heading is the direction of motion, `atan2(Δx, Δy)` between neighbouring samples. Below 0.05 m/s
the direction is meaningless, so the last known heading is held there.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::load_track

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::own_track

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::uniform_grid

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::nearest_decision

- `load_track` reads a ground-truth file. With `t_unix`, the times are shifted by the run's first
  decision's UTC time.
- `own_track` is the own ship's ground truth if given, otherwise the pose the bridge logged.
- `uniform_grid` builds an evenly spaced 0.5 s time grid over the run.
- `nearest_decision` gives the last decision at or before each time: the state the vessel was
  acting on.

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::TrialInputs

@code field_deployment/DYNAMIC/trial_analysis/trial_io.py::load_session

Every run of the sheet with its logs and ground truth. A missing log is an error. A missing target
track is an error only when required.

---

## 4. `trial_metrics.py`: per-run metrics

### 4.1 Imports and the field-only choices

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py | import trial_io | TRACK_HEADING_MIN_SPEED

- The simulator's geometry, compliance, encounter, metrics, targets and hull modules are imported.
- `ASSOC_GATE_M` is the simulator's track-to-target pairing radius (one hull length, 1.73 m).
- A rudder reversal needs both commands to be at least 5 % of full scale.
- Track headings are compared only above 0.10 m/s.

### 4.2 Geometry

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::own_hull

The rectangle the simulator's metrics use: length and beam each plus twice the hull margin,
centred on the position and rotated by the heading. A corner at (forward f, lateral l) lies at
$(x + f\sin\psi - l\cos\psi,\; y + f\cos\psi + l\sin\psi)$.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::boundary_clearance

The distance from the hull to the boundary polygon, as the simulator computes it. It is 0 as soon
as any corner lies outside.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::project

For each position, the arc length along the path of the nearest path point. The work is vectorised
over all positions and all path segments at once:

- the parameter t ∈ [0, 1] on each segment is the clipped projection
  $t = \frac{(p - a)\cdot(b - a)}{|b - a|^2}$;
- the nearest segment wins;
- s = the length up to that segment plus t × its length.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::path_course

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::reached_goal

The simulator's goal test at each position. The goal is reached either within `GOAL_RADIUS` of the
goal point, or with both the remaining path length within `GOAL_ALONG_DIST` and the cross-track
error within `GOAL_CTE_RADIUS`. A position past the end of the path (positive along the last
segment's tangent) and outside the lateral radius does not count.

### 4.3 One run's metrics

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::scored_window

The states the simulator scores run from the first state after the start to the goal capture or,
without a goal, to the last decision under the policy. The decisions whose actions led to those
states are returned as well. The goal test includes the state at the first decision not from the policy:
the bridge's goal stop is taken on that very state, which the policy still reached.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::run_metrics

For each run:

- the own track at the decision times, the goal test, and the scored window;
- **clearances:** the hull to the panels and to the boundary at each scored state;
- **path following:** the RMS cross-track error, and the path efficiency (distance sailed over the
  path length);
- **speed:** mean and minimum;
- **rudder:**
  - the mean rudder rate, as the change of the rudder angle per decision;
  - saturation, the share of commands at or above the saturation threshold;
  - control effort, the sum of a0² × Δt;
  - reversals, sign changes between consecutive commands of at least 5 %;
- **geometric contacts**, reported beside the operator's outcome;
- **the stop:** its kind, reason and decision, and how many commands were sent;
- **`log_check`:** where the run sheet and the log disagree;
- the target and shadow metrics below.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::log_check

The run sheet's outcome stays the reported one. `log_check` lists contradictions for the operator to
resolve, for example a goal in the sheet for a run the bridge ended on a lost pose, or `auto_stop` in the sheet
for a run without an automatic stop in its log, or any outcome but `layer_stop` for a run that a safety layer
in control has stopped.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::target_metrics

With a target track:

- the closest range and its time;
- the smallest hull-to-hull clearance, using the target's traced outline;
- whether there was a contact;
- how much of the run the target track covers.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::shadow_metrics

From the layer's records, up to and including the first decision stopped by the operator or the bridge.
What the layer makes of the coast after the goal is not counted.

- how often it would have changed the command, and its reasons;
- its brake requests;
- whether, and when, it would have committed to a stop.

### 4.4 Encounter behaviour and C-16

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::encounter_behaviour

1. The own track and the target track are put on a uniform 0.5 s grid up to the end of the policy's
   span, with each grid point's engagement taken from the nearest decision.
2. **The rule conditions** come from the simulator's own `colregs_compliance.episode`, fed these
   tracks, so the field is judged by the identical code.
3. Extras for table F2:
   - the time from engagement to the first alteration (the first lateral departure of at least
     `LATERAL_M` beyond the position at engagement);
   - the largest course alteration, as the course over ground across `COG_STEPS` against the path
     bearing;
   - the speed at engagement, and the speed reduction to the closest approach.
4. **Closest approach reached without a stop:** the minimum true range over the whole log lies
   before its end and inside the policy's span, so neither the operator nor the bridge had stopped the
   run. Only such runs count for C-16.

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::c16_verdict

For each of the four core encounter types, among the valid family B runs that reached the closest
approach without a stop: the type is met when at least 2 pass the rule conditions. The claim is met
when all four types are.

### 4.5 Perception on the water (F5)

@code field_deployment/DYNAMIC/trial_analysis/trial_metrics.py::perception

At each decision:

1. **In scan:** the target's true position is covered by its track, inside the boundary and within
   the LiDAR range. The first such decision is when it entered the scan.
2. **Association:** among the dynamic tracks, the nearest to the true target position, if within
   the pairing radius, is the target track. Every other dynamic track is a **phantom**. Phantoms
   are counted over family A runs, and over the decisions before the target enters the scan.
3. For the target track:
   - its position error;
   - its heading error, when both it and the target move at 0.1 m/s or more;
   - **classification agreement:** the class of its engaged encounter context against the class the
     simulator's classifier gives on the true geometry (own course taken as the path's, decision
     A19). Engaged decisions whose true geometry has no class are counted apart.

The results are the confirmation delay, the share of in-scan decisions tracked, the position and
heading errors, the agreement, and the phantom share.

---

## 5. `twin.py`: the closed-loop twin of each run

### 5.1 Purpose

Each field run is re-simulated in the simulator that evaluated the policy, as a "twin":

- the same scenario (rebuilt from the bridge's header and checked against the logged path);
- the own ship started at the logged pose and speed;
- the target moved along its **measured** track;
- the same frozen policy with the layer off;
- the simulator's sensor models with 10 noise seeds;
- the plant: the training model, and the session-1 calibrated fit, both without randomisation and
  sharing their seeds, so the two twins differ only in their parameters.

Comparing the field run with its twins shows how much of any difference is due to the vessel model
(claim C-18, closed loop).

### 5.2 Code

@code field_deployment/DYNAMIC/trial_analysis/twin.py | tiers = tio | "mean_abs_rudder_rate

The seeds start at 910,000, a block no other evaluation uses. The compared metrics are listed.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::ScriptedTarget

@code field_deployment/DYNAMIC/trial_analysis/twin.py::scripted_target

A target whose `step` ignores any behaviour model and places itself on the measured track at the
current time.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::TwinEnv

A subclass of the environment, so nothing in the simulator's own code changes:

- fixed plant parameters (or the training randomisation, for the self-test);
- the scripted target installed after the scenario loads;
- the own ship placed at the twin's start pose and surge, both in the environment's variables and
  in the vessel model's state vector.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::bridge_scenario

Rebuilds the scenario the bridge ran from the options in its header: a named set-up, a test case, a
layout, a July case, or the logged start and goal.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::twin_spec

The twin's inputs: the start pose and speed, the encounter class, the target track, and the logged
path and boundary for the check. The start speed is the ground speed of the own track, not the bridge's
logged estimate, which is zero at the first decision because no pose window exists yet.

@code field_deployment/DYNAMIC/trial_analysis/twin.py | _W: Dict | return row

Worker-process functions:

- `_init` loads the policy once per process, with one thread, and applies any constant overrides
  recorded with the model.
- `_env` keeps one environment per plant.
- `_twin_job` runs one episode through `tiers.common.run_episode`, the same function as the test-set
  runs, so every metric and trajectory is computed identically. It checks that the rebuilt path
  equals the logged one within 0.1 mm.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::load_params

@code field_deployment/DYNAMIC/trial_analysis/twin.py::run_twins

@code field_deployment/DYNAMIC/trial_analysis/twin.py::save

One job per run, plant and seed, run in a process pool. The results are saved per run and plant as a
CSV of metrics and a compressed file of trajectories.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::compare

The field run against its twins:

- the twins' goal share, with "twin success" meaning at least half reach the goal;
- whether that agrees with the field outcome;
- for each metric, the field value's **percentile** among the twins (ties counted half) and its
  difference from their median.

@code field_deployment/DYNAMIC/trial_analysis/twin.py::main

Runs the twins of every valid run of one session (or the listed ones), except those with the safety layer
in control. It refuses any policy file other than the
deployed one.

---

## 6. `open_loop.py`: logged commands through the vessel models

### 6.1 Purpose

The **open-loop** test of C-18: the logged command sequence (rudder and rpm, each held until the
next) drives each vessel model with no feedback. The predicted heading and position are compared
with the measured ones. The state is reset to the measurement every H seconds (H = 1, 2, 3, 5,
10 s), and once at the start for the free run, so the error is reported against the prediction
horizon. The calibrated model must beat the training model at every horizon.

### 6.2 Code

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::bluefin_run

Converts a trial run into the identified model's `Run` format, from the first command sent up to the
first one not from the policy (an operator stop uses astern, which the identified dynamics do not
model). A run without any command sent is skipped.

- the times, positions (relative to the start) and unwrapped heading from the ground truth, or from
  the logged pose;
- the rudder and rpm commands the vessel received, held over a failed send.

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::simulate_from_state

The identified model's simulation for one parameter set. Its one change is that the first window
starts from the measured surge and yaw rate, not from rest, because a trial run starts moving.

- The rudder command is delayed by the model's transport delay (a whole number of steps) and
  converted from percent to an angle.
- The 7-element state holds surge, sway, yaw rate, heading, rudder angle, x and y. It is set from
  the measurement.
- Each step uses the 4th-order Runge-Kutta integrator (`rk4_step`). Every `stride` steps, heading,
  position, yaw rate and surge are reset to the measured values.
- The predicted heading and position are returned at the measurement times.

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::horizon_table

For each horizon and model, the RMS heading and position errors (skipping the sample right after
each reset). Two naive predictors are included for reference: heading frozen, and constant turn
rate.

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::per_run_table

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::c18_open_loop_verdict

Met when the calibrated model has lower heading **and** position errors than the training model at
every horizon, the free run included. The horizons where it does not are listed.

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::load_models

@code field_deployment/DYNAMIC/trial_analysis/open_loop.py::main

The source is either a trial session or calibration logs in the July format (`--bluefin-data`,
read by the identified model's loader, moving runs only). The registered C-18 test uses the
session-2 holdout.

---

## 7. `coverage.py`: the identified vessel against the training randomisation

### 7.1 Purpose

The policy was trained on randomised vessels. Their parameters were drawn around the July
identification, so the trained behaviour holds for vessels in that range. This script checks
whether the newly identified vessel falls inside the range (claim C-19, table F4). It compares
**manoeuvring quantities** rather than raw parameters, because different parameter combinations
can produce the same behaviour.

### 7.2 Code

@code field_deployment/DYNAMIC/trial_analysis/coverage.py | # (rpm, helms | GROUPS =

The steady-turn points: the S1-D turning circles at rpm 12 (helm ±25 to ±100 %), and the cruise
setting rpm 6 (helm ±50 and ±100 %). Then the thrust-curve rpms, and the four registered groups.

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::quantities

For each parameter vector:

- **turn rate and turning radius** in a steady turn, at each turn point. The radius is
  R = u / r, with r in rad/s;
- **thrust curve:** the steady straight speed at each rpm;
- **actuator lag:** the transport delay, the first-order lag, and their sum (the time to 63 % of a
  step without the rate limit);
- the servo rate limit (reported, not registered).

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::training_draws

2,000 vessels drawn exactly as in training (`ship.sample_params` at the training randomisation
scale), with a fixed seed.

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::read_params

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::coverage

For each quantity:

- the identified value;
- the training distribution's central 95 % interval (2.5th to 97.5th percentiles) and median;
- the identified value's percentile within it, and whether it lies inside;
- with bootstrap or day-to-day parameter sets, their spread.

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::c19_verdict

Met when every quantity of the four registered groups is inside.

@code field_deployment/DYNAMIC/trial_analysis/coverage.py::main

---

## 8. `make_tables.py`: tables and verdicts

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py | TEST_SET_RESULTS | C17_LOWER_QUANTILE

- `TEST_SET_RESULTS` holds the deployed policy's simulated episodes on test set v4: the reference
  for C-17 and F1.
- 0.5 s is the command-path limit (T-14).
- 0.05 is the lower quantile of the one-sided 95 % bound.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::c15_water

Every logged observation is checked against the environment's observation space: shape, finite
values and limits, with a 10⁻⁶ allowance for float rounding. The 99th percentile of the LiDAR-line
to command times must be below 0.5 s.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::c17

**Binomial test of the success rate.**

1. The valid family C field runs give n runs with k goals.
2. The simulated episodes of the same cells (layer off, the chosen target variants) give the pooled
   simulated rate p.
3. If the field behaved like the simulation, k would follow a binomial distribution B(n, p). Its
   5th percentile, `binom.ppf(0.05, n, p)`, is the lowest count that is not significantly worse at
   the one-sided 95 % level.

The claim is met when k is at least that bound. A rate weighted by the runs per cell is reported
beside it.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::c20

Descriptive: the median would-change rate over the valid runs with the layer in shadow, and the number of runs where the layer
would have committed to a stop.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::f1

**Table F1**, one row per scenario:

- the valid and total runs;
- the outcome counts (goals, contacts, operator stops, automatic stops of the bridge); runs with the
  safety layer in control are not counted here but listed in table F6;
- the bridge's automatic stops, at the goal and on a fault;
- the would-be layer stops;
- the minimum target range (median and range);
- the simulated twin cell's goals over episodes, layer off, for the target variants in `--variants` (the
  same as for C-17).

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py | F2_COLUMNS | return pd

- **F2** lists the encounter behaviour columns of the family B runs.
- **F3** puts each valid run beside its twins (via `twin.compare`), read from the run's own session folder,
  names the valid runs without twins, and its open-loop errors, and
  tabulates field against twin success per model.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::markdown

Writes a table as Markdown, with floats to three significant figures and empty cells for NaN.

@code field_deployment/DYNAMIC/trial_analysis/make_tables.py::main

1. It loads every session (a run identifier that occurs twice is refused) and computes the per-run metrics, the encounter behaviour and the
   perception.
2. It computes the open-loop rows and the twin comparison.
3. It computes the verdicts (C-16, C-17, C-20, C-15 unless skipped, and C-18 closed loop when twins
   exist).
4. It writes every table as CSV, plus `verdicts.json` and `tables.md`.

---

## 9. `synthetic.py` and `selftest.py`: testing the analysis

The analysis must be correct before the trials, when no field data exist. The test builds a
**synthetic session from the simulator**, where every quantity has an exact reference, and checks
the analysis against it.

### 9.1 `synthetic.py`

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::default_cases

Twelve test set v4 episodes: the L1 to L3 cells with each encounter type, the open-basin encounter
types (both crossing sides), and a layout without a target.

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::sheet_fields

Derives the run-sheet fields from the test case:

- **encounter:** the class, with the crossing side taken from the crossing angle;
- **layout and family:** A without a target, C on a layout, B in the open basin;
- **scenario ID.**

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::simulate

Runs the episode (layer off) and records each decision's sensor frame and the **true** own and
target states, which become the ground truth. It also records the episode's plant parameters.

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::bridge_logs

Replays the sensor stream through the bridge core with the shadow layer inline, and writes the
records in the live bridge's format. It adds a synthetic clock (`monotonic_at_start` = 1000) and
the header with a `synthetic` flag.

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::write_jsonl

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::write_track

@code field_deployment/DYNAMIC/trial_analysis/synthetic.py::main

Writes the session folder: runs, ground truth (own, target, and the simulator's reference with
outcome, plant and engagement), and the run sheet.

### 9.2 `selftest.py`

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::check_rules

The rule checks on the logged run and its ground truth must agree with `colregs_compliance.episode`
on the simulator's own trajectory (compliance, first manoeuvre, target side at the closest
approach, crossing ahead).

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::check_twins

The twin of each run, with the **episode's own plant draw and seed**, must reproduce the episode:
the same outcome and the same track (the largest deviation is reported). The field metrics of the
run are compared with the twin's.

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::check_open_loop

The logged commands through the episode's own plant must predict the track far better than through
the identified parameters or another random draw.

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::check_layer

One logged run is given a goal stop five decisions before its end, and a layer stop before or after it. Only
the one before counts, in shadow and in control.

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::check_twins_by_session

Two runs with twins in two different session folders must both find them.

@code field_deployment/DYNAMIC/trial_analysis/selftest.py::main

The report goes to `selftest_report.json` beside the session. Result on 2026-11-28: rule checks
agree in every run, twin outcomes equal 12 of 12, largest twin track deviation 0.18 m.

---

## 10. Glossary

| Term | Meaning |
| --- | --- |
| Family A, B, C | trial run types: no target; open-basin encounters; test-set layouts with a target |
| Cell | a test-set group of scenarios with the same layout and encounter type (for example `L1-HO`) |
| Ground truth | an independent measurement of a vessel's track, not the bridge's own estimate |
| Twin | a simulation of a field run with the same scenario, start and measured target track |
| Open loop | the logged commands replayed through a model without feedback |
| Phantom | a dynamic track that is not the target (a static object taken as moving) |
| CPA | closest point of approach between the two vessels |
| Binomial lower bound | the smallest success count consistent with the simulated rate at the 95 % level |
| Percentile among twins | the share of twins with a smaller metric value than the field run |
