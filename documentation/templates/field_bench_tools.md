# Field trials: bench and check tools

Code reference for the tools that check the Paper 3 bridge and the telemetry link without the
vessel. All are in `asv-lidar/field_deployment/DYNAMIC/` and write their results under
`p3_bench/`.

| Tool | Question it answers |
| --- | --- |
| `p3_parity_replay.py` | Does the bridge decide exactly as the simulator does, decision by decision? |
| `p3_shadow_replay.py` | Does the bridge run cleanly on real field logs, in process and over UDP, and can its logs be replayed offline? |
| `p3_timing.py` | How long does each part of a decision take on this computer? |
| `ros2_relay_check.py` | Does the ROS 2 relay reproduce the vessel's own log? |
| `ego_estimate_check.py` | How good are the possible estimates of surge, sway and yaw rate? |
| `p3_closed_loop.py` | Does the bridge steer a vessel that answers its commands to the goal? |
| `position_check.py` | How far off are the two pose topics at the end of a run? |
| `p3_disturbance_study.py` | How do pose jumps and false moving objects change those runs? |
| `p3_stop_tests.py`, `field_script_tests.py`, `calibration_tests.py` | Do the automatic stops, the link programs and the calibration report work? |

The bridge itself is described in `field_trials_bridge.md`, and the relay in
`field_trials_link.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Test the bridge and the link on a laptop, without the vessel. |
| **Input** | test-set episodes, saved logs or a simulated vessel |
| **Output** | tables and `summary.json` files under `p3_bench/` |
| **Run** | `python p3_parity_replay.py`, then `python p3_closed_loop.py` |
| **Read first** | [field_trials_bridge.md](field_trials_bridge.md) |
| **Read next** | [field_trial_analysis.md](field_trial_analysis.md) |

## Contents

1. `p3_parity_replay.py`: the bridge against the simulator
2. `p3_shadow_replay.py`: the bridge on the July logs
3. `p3_timing.py`: run time per decision
4. `ros2_relay_check.py`: relay log against the vessel's log
5. `ego_estimate_check.py`: own-motion estimates
6. `p3_closed_loop.py`: the bridge steering a simulated vessel
7. `p3_disturbance_study.py`: the same runs, disturbed
8. `position_check.py`: the two pose topics against the walls
9. The test scripts
10. Reading the results

---

## 1. `p3_parity_replay.py`: the bridge against the simulator

### 1.1 Purpose and method

The bridge replaces the simulator's sensors with measured data. If the replacement is right, then
feeding the bridge **the simulator's own sensor stream** must reproduce the simulator's decisions
exactly. For each selected episode of test set v4:

1. **Simulator pass.** The episode is run in `ASVLidarEnv`. At every decision the sensor stream is
   recorded as the environment perceived it: the scan after the sensor model, the estimated pose,
   the measured ego motion and the staleness flag. So are the observation, the action, the command
   and the safety layer's decision.
2. **Bridge pass.** A `Bridge` is fed only that sensor stream.
3. **Comparison**, required at every decision:
   - the observation, all 70 values, **exactly equal**;
   - the action, the issued command and the executed action, equal;
   - the safety layer's decision: branch, command, brake, stop commitment, plan and every
     diagnostic, run times excepted.

Two safety configurations are run per episode:

- **`shadow`:** the simulator with the layer off (the reported behaviour), and E1 in shadow beside
  it. On the bridge side the shadow layer runs inline, and again through the worker's code path
  (`ShadowRunner`).
- **`active`:** E1 in the loop under the stop protocol. Here the simulator side is also checked
  against the **recorded traces** of the reported E1 runs, so the reference is the configuration
  the paper reports.

A separate **telemetry check** (reported, not required) encodes the stream as vessel telemetry
lines and decodes it again, to test the beam order, the axes and the sign of each ego component,
and to measure how much the field's 0.1 m resolution moves the observation.

```bash
python p3_parity_replay.py
python p3_parity_replay.py --cases TS4:BAS-CR-CV-013,TS4:FS-NT-023 --modes shadow
```

Result on this laptop: 32 of 32 runs pass, 1,497 decisions, traces 16 of 16.

### 1.2 Imports and cases

@code field_deployment/DYNAMIC/p3_parity_replay.py | from __future__ | )

- `p3_bridge` comes first (simulator modules ahead of the field folder's).
- `estop_protocol` is the simulator-side stop protocol of the reported E1 runs, loaded from the
  safety diagnostics folder.
- `DEFAULT_CASES` are 16 episodes chosen for coverage: stops, target contacts, interventions, every
  encounter class, the basin layouts L1 to L3, a channel, a null encounter and a leg without a
  target.

@code field_deployment/DYNAMIC/p3_parity_replay.py::restart_track_ids

Track identifiers come from one counter shared by the whole program. It is restarted before every
pass, so the simulator pass and the bridge pass number their tracks the same way, as two separate
programs would.

@code field_deployment/DYNAMIC/p3_parity_replay.py::comparable

Prepares a decision's diagnostics for comparison: converted to JSON form, with run times (any key
ending in `seconds`) and the bulky keys removed.

@code field_deployment/DYNAMIC/p3_parity_replay.py | # Tolerance | TRACE_FLOAT_TOL

@code field_deployment/DYNAMIC/p3_parity_replay.py::first_difference

Walks two nested structures in parallel and returns a description of the first difference found,
with its path (for example `.details.plan[3]`), or `None` if they are equal. With a tolerance,
floats may differ by at most `tol` relative to their size. The tolerance is used only against the
recorded traces: those were recorded on Windows, where the maths library rounds the last digits
(15th to 17th significant digit) of a few clearances differently. Everything that reaches a
command is always compared exactly.

### 1.3 The simulator reference pass

@code field_deployment/DYNAMIC/p3_parity_replay.py::sensor_from_env

The sensor frame as the environment perceived it, which is exactly what the bridge would receive
on the water.

@code field_deployment/DYNAMIC/p3_parity_replay.py::simulate

1. The track counter is restarted, and the safety version chosen (21 for active, 1 for off).
2. The environment is created and reset on the scenario. In active mode the E1 filter is installed
   in it, with the stop protocol.
3. At every step:
   - the sensor frame, the previous executed action, the observation and the **true** state are
     recorded;
   - the policy acts;
   - in shadow mode, the shadow layer decides before the step and is told the issued command after
     it;
   - in active mode, the protocol processes the step result, and the layer's decision is read back
     from the environment;
   - the command (rudder, rpm) and the executed action are recorded.
4. The episode ends at termination or truncation. The outcome is recorded: the protocol's outcome,
   a collision (and with what), the goal, or a time-out.

`pose_stale_prob` above 0 turns on the environment's own staleness model, to exercise the bridge's
stale-pose path. It is 0 in every reported run.

### 1.4 The bridge pass

@code field_deployment/DYNAMIC/p3_parity_replay.py::replay

The bridge receives each recorded sensor frame and nothing else of the simulator run. In shadow
mode an inline shadow layer decides after each command.

@code field_deployment/DYNAMIC/p3_parity_replay.py::replay_worker_path

The shadow worker's code path, fed the bridge's own decision inputs.

### 1.5 Comparisons

@code field_deployment/DYNAMIC/p3_parity_replay.py::compare_decision

Two layer decisions are equal when these all match: the reason, the mode, whether the action was
changed, the brake, and the stop commitment; the command (in shadow mode); the plan (with
not-a-number values counted equal); and all diagnostics.

@code field_deployment/DYNAMIC/p3_parity_replay.py::compare

For each decision: observation, action, command (rudder, rpm, executed action), layer, and, in
shadow mode, the worker's decision and observation. Each check counts mismatches and keeps the
first one with its decision index. The run passes only with no mismatch of any kind and equal
lengths.

### 1.6 The recorded traces

@code field_deployment/DYNAMIC/p3_parity_replay.py::recorded_trace

Finds the recorded E1 run of the case: each attempt's identity file names its case and mode, and
the matching compressed trace is read.

@code field_deployment/DYNAMIC/p3_parity_replay.py::compare_trace

Compares the simulator pass with the trace, decision by decision: the observation, the policy
action, the rudder and rpm commands, changed and brake, and the filter diagnostics (within the
float tolerance).

### 1.7 The telemetry check

@code field_deployment/DYNAMIC/p3_parity_replay.py::telemetry_lines

The inverse of the decoder: one cycle written as the vessel sends it.

- The pose line holds (−y, x, −heading). The decoder's July layout gives back x = B, y = −A,
  heading = −C.
- The scan is in decimetres, counter-clockwise, with 0 for no return.
- The LiDAR line is stamped 3 ms after the pose line.

@code field_deployment/DYNAMIC/p3_parity_replay.py::decode

Encodes every recorded frame and decodes it with `log_parser` and `frame_to_sensor`, at a chosen
number of decimals. `truth_pose` sends the true pose instead of the estimate. `pose_point="sensor"`
sends the LiDAR's position (0.86 m forward) and decodes it as such. The decoder's top-speed
messages are silenced.

@code field_deployment/DYNAMIC/p3_parity_replay.py::telemetry_check

Three measurements:

1. **Full precision** (6 decimals, true pose). It checks the largest range, position and heading
   errors. For the ego motion, each decoded component is fitted against the simulator's true one.
   A slope near +1 confirms the sign and axis of u, v and r.
2. **Sensor pose point.** The position and sway recovered from a LiDAR-point pose.
3. **Field resolution** (1 decimal, the estimated pose). The decoded frames drive a `LiveEnv` on
   the simulator's executed actions, and the largest and mean observation differences are reported
   per observation key. This measures how far 0.1 m rounding moves the observation.

### 1.8 Main

@code field_deployment/DYNAMIC/p3_parity_replay.py::main

For each case and mode:

1. the simulator pass, with the real stopping function (`native_stopping`);
2. the bridge pass, with the precomputed table, so the table is checked too;
3. the worker pass (shadow mode only);
4. the comparison;
5. in active mode, the trace check;
6. the timings.

The results go to `p3_bench/parity/<tag>/`: `summary.json`, `cases.csv` (one row per run) and
`timing.csv` (percentiles of observation, policy and layer times). The exit status is 0 only if
every run passed.

---

## 2. `p3_shadow_replay.py`: the bridge on the July logs

### 2.1 Purpose

A bench rehearsal of the shadow session on real field data, the July 2026 logs:

- **Part A, in process, every log.** The lines go through the bridge's own per-frame path
  (`FrameHandler`), with the log's stamps used as arrival times. Checks: every frame decided,
  every observation finite and inside its space, one shadow decision per decision, the shadow
  layer's perception equal to the bridge's, no errors.
- **Part B, over UDP, selected logs.** `fake_vessel_replay.py` streams the log in real time, and
  `udp_live_p3.py` runs headless with the shadow layer in its worker process, as on the water.
  Checks:
  - the same decisions as part A;
  - the decision log alone reproduces every shadow decision offline;
  - the timings of the real path, including the UDP link and the pose wait.

The July runs had no target vessel, so any dynamic track is a *phantom* (a static object briefly
taken as moving). These are counted. `--heading walls` runs both parts with the heading measured on the
pool walls.

A bridge run's own `telemetry.log` can be replayed as well: its first line holds the run's options and `#P3START` the moment of SPACE, so
part A gives the run's decisions again. With `--correct-heading` the same run shows what that option would have done;
`position_check.py` on both run folders compares them.

```bash
python p3_shadow_replay.py
python p3_shadow_replay.py --udp-logs 2026-07-03/1.log --skip-inproc
python p3_shadow_replay.py --logs "data/test_*.log" --udp-logs data/test_3.log --test-case 0
python p3_shadow_replay.py --logs "p3_runs/S1-PF-*/telemetry.log" --udp-logs "" --correct-heading --tag S1-PF-corrected
```

### 2.2 Helpers

@code field_deployment/DYNAMIC/p3_shadow_replay.py | from __future__ | "--pose-

- `udp_live_p3` is imported first, which imports `p3_bridge` first in turn.
- `line_time` reads a stamp as `fake_vessel_replay` does; unstamped lines are not sent.
- `log_test_case` takes the July case number from the log's `#CONFIG` line (written by the July
  bridge), or from `--test-case` for logs without one.
- `run_id_for` names a run after its log, for example `july-2026-07-03-1`.
- `args_for` builds the live bridge's options for a replay: the case, the run, the logs' pose
  layout (`--pose-map`, `july` by default here, for the July and February logs; `nov2026` for the
  vessel's logs since November 2026), shadow mode, no-send, headless. For a bridge run's own log they are the recorded ones.

@code field_deployment/DYNAMIC/p3_shadow_replay.py::recorded_args

### 2.3 Part A

@code field_deployment/DYNAMIC/p3_shadow_replay.py::RunnerShadow

@code field_deployment/DYNAMIC/p3_shadow_replay.py::replay_inproc

The live bridge's set-up, with the shadow sink replaced by `RunnerShadow`: the worker's code path in
this process, so the replay can check that the worker's environment reproduces the bridge's
observation. Each stamped
line is fed through `handler.take` with its log time as "now", so the pose sync waits on the log's
clock. Each released frame is handled with a `send` that sends nothing.

@code field_deployment/DYNAMIC/p3_shadow_replay.py::read_jsonl

@code field_deployment/DYNAMIC/p3_shadow_replay.py::check_run

Reads a run's two logs and checks it:

- **Errors:** the summary's error count must be zero.
- **Observation space:** every branch of every observation must be finite and inside the space the
  policy was trained on.
- **One shadow decision per decision**, with the same indices.
- **The shadow layer's own perception** equal to the bridge's.

It also reports:

- the counts of each layer reason;
- how many decisions had a dynamic track, an encounter context, an engaged context or a non-zero
  target branch. All of these are phantoms on target-free runs;
- whether, and from when, the layer would have changed the command or stopped;
- the stale poses and the backlog.

### 2.4 Part B

@code field_deployment/DYNAMIC/p3_shadow_replay.py::replay_udp

1. The stand-in vessel is started on the bench port with the log, and the bridge runs as a separate
   program (headless, no-send, shadow, stopping after 5 s without data).
2. Both programs' console output goes to one file.
3. The run is checked as in part A, and a non-zero exit code of the bridge is a failure.

@code field_deployment/DYNAMIC/p3_shadow_replay.py::same_decisions

Part A's and part B's runs are compared decision by decision: observation, action, command text
and sensor input, and the shadow decisions without their run times.

@code field_deployment/DYNAMIC/p3_shadow_replay.py::strip_seconds

@code field_deployment/DYNAMIC/p3_shadow_replay.py::offline_from_log

**Replayability.** A fresh shadow runner is fed only what `decisions.jsonl` records: sensor
frames, executed actions, actions and commands. It must reproduce `shadow.jsonl` exactly, run
times aside. This proves that the decision log holds everything needed to re-run the safety layer
after a field session.

### 2.5 Timing and main

@code field_deployment/DYNAMIC/p3_shadow_replay.py::percentiles

@code field_deployment/DYNAMIC/p3_shadow_replay.py::timing

Percentiles (50, 95, 99, maximum, in ms) of each timed component over part B's decisions. Decision
0 is left out, because it also loads the map.

| Component | Meaning |
| --- | --- |
| `observation`, `policy`, `command` | the three parts of the command path |
| `release_to_sent` | from the frame's release by the pose sync to the command sent |
| `lidar_line_to_sent` | from the LiDAR line's arrival to the command sent, the pose wait included |
| `pose_wait` | how long frames waited for their pose line |
| `shadow_handoff` | putting the decision on the worker's queue |
| `shadow_layer`, `shadow_behind_frame` | the layer's run time, and how far behind the bridge it ran |

@code field_deployment/DYNAMIC/p3_shadow_replay.py::main

Runs part A on every log matched by `--logs`, then part B on each `--udp-logs` file, with its
comparisons with part A and the offline replay. It writes `summary.json` and `timing.csv` and
prints PASSED or FAILED. The bench ports 15050 and 15000 are used by default.

---

## 3. `p3_timing.py`: run time per decision

### 3.1 Purpose

Measures each part of a decision on encounter-rich episodes, with nothing else running. The
requirement (T-14) is a 99th percentile below the 0.5 s decision interval, communication
included.

| Component | Meaning |
| --- | --- |
| `observation` | the simulator's perception on the frame |
| `policy` | the policy network |
| `command` | command resolution |
| `command_path` | the three together: what delays a command in shadow mode |
| `layer` | one E1 decision |
| `layer_in_loop` | command path plus layer: what an active layer would add before the command |
| `worker_lag` | from a frame to its shadow decision, for a worker receiving one decision every 0.5 s |

### 3.2 Code

@code field_deployment/DYNAMIC/p3_timing.py::select_cases

A stratified pick: for each cell of test set v4 (a combination of encounter type, layout and
speed), `per_cell` episodes evenly spaced in the sorted list.

@code field_deployment/DYNAMIC/p3_timing.py::timed_pass

The bridge on a simulated episode's sensor stream, with the shadow layer inline, recording each
part's time, the layer's reason, and the numbers of tracks and encounter contexts.

@code field_deployment/DYNAMIC/p3_timing.py::worker_lag

How far behind a worker would run, by **Lindley's recursion** for a single-server queue. Each
decision brings work s_k (the worker's own perception plus the layer), and a new decision arrives
every T = 0.5 s. The waiting work before decision k is

$$W_{k+1} = \max(0,\; W_k + s_k - T),$$

and decision k's lag from its frame is $W_k + s_k$. A long decision delays the next ones until the
queue drains.

@code field_deployment/DYNAMIC/p3_timing.py::percentile_row

@code field_deployment/DYNAMIC/p3_timing.py::main

For each episode, the simulator pass is followed by the timed pass. The first decision of each
episode (which loads the map) is kept apart. It reports:

- the percentiles of every component;
- the worker lag;
- the first-decision times;
- the layer's time on decisions with an encounter context.

The machine and thread settings are recorded with the results.

---

## 4. `ros2_relay_check.py`: relay log against the vessel's log

### 4.1 Purpose

Shows that the relay reproduces the vessel's own text lines. For each pose and LiDAR line of the
vessel's log inside the relay log's time span, it checks whether the relay log holds **the
identical text** within a time window: 0.15 s for poses, 0.3 s for LiDAR. The IMU is compared by
correlation, because the relay's IMU is a different sensor from the vessel's.

```bash
python ros2_relay_check.py relay_from_bag.log 2026-11-26/RAW_LOG.log --out p3_bench/relay_check/summary.json
```

### 4.2 Code

@code field_deployment/DYNAMIC/ros2_relay_check.py | RE = re. | return out

`read` sorts a log's stamped lines by kind: a bracketed body is LiDAR, three signed numbers are a
pose, and labelled lines are IMU or servo values. Midnight is handled as in the other tools, and
each list is sorted by time.

@code field_deployment/DYNAMIC/ros2_relay_check.py::match_text

1. The relay lines are indexed by their text. Each text maps to the sorted list of its times.
2. For each vessel line inside the relay's span, the relay times of the same text are searched by
   **bisection** (`bisect_left` finds where t − window would go in the sorted list), and the
   nearest within the window is taken.
3. It reports the share of vessel lines matched, the stamp offsets of the matches (median, 5th and
   95th percentiles), and the times of the first misses.

@code field_deployment/DYNAMIC/ros2_relay_check.py::compare_imu

For each vessel IMU sample in the span, the relay sample at or after it (`searchsorted`) is
paired with it. Per axis:

- the correlation coefficient;
- the slope of a straight-line fit of vessel on relay (1 means the same scale);
- the root-mean-square difference.

@code field_deployment/DYNAMIC/ros2_relay_check.py::main

Prints the identical-line shares and the IMU correlations, and counts the vessel's servo lines,
which have no ROS source. On the recording of 2026-11-26: poses 99.99 % identical, LiDAR 99.92 %,
yaw-rate correlation 0.985 with slope 1.02.

---

## 5. `ego_estimate_check.py`: own-motion estimates

### 5.1 Purpose

The policy's ego input is surge u, sway v and yaw rate r at each decision. In training it received
the true values plus small noise (0.05 m/s, 1.0°/s), never a delay or an offset. This tool
compares possible **causal** estimates with a **reference** taken from the same log.

- **Causal** estimates use only data up to the decision, as a bridge must.
- The **reference** is non-causal. Full-precision poses are differenced over ±0.25 s around the
  instant, which gives no lag, smoothed over 0.5 s.

| Estimate | Description |
| --- | --- |
| pose 0.1 m, 0.5 s | today's bridge: poses rounded to 0.1 m, newest against the one nearest 0.5 s older |
| pose full, 0.5 s | the same from full-precision poses (the relay's `--pose-decimals 3`) |
| pose full, 0.25 s | full precision, a 0.25 s window |
| gyro | r only: the gyro's yaw axis minus its at-rest bias, over the last sample, 0.1 s or 0.25 s |

```bash
python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log full.log --pose-decimals 4 --imu-hz 0 --stamp header
python ego_estimate_check.py full.log --out p3_bench/ego_estimate_check
```

The log is in the relay's vessel layout: A, B = map x, y and C = yaw, counter-clockwise.

### 5.2 Code

@code field_deployment/DYNAMIC/ego_estimate_check.py | SIM_NOISE | return P

`read` collects the pose lines (time, x, y, yaw) and the gyro's z values (yaw rate) as arrays sorted
by time.

@code field_deployment/DYNAMIC/ego_estimate_check.py::unwrap_deg

@code field_deployment/DYNAMIC/ego_estimate_check.py::body

- `unwrap_deg` removes 360° jumps from a heading series (numpy's `unwrap` works in radians).
- `body` projects a map-frame velocity onto the vessel's axes for a counter-clockwise yaw ψ:
  $u = v_x\cos\psi + v_y\sin\psi$ (forward) and $v = -v_x\sin\psi + v_y\cos\psi$ (to port).

@code field_deployment/DYNAMIC/ego_estimate_check.py::reference

The reference at the evaluation instants T. Position and heading are linearly interpolated at
T − 0.25 s and T + 0.25 s and differenced: a *centred difference*, which has no time lag.

@code field_deployment/DYNAMIC/ego_estimate_check.py::pose_window

The bridge's estimate, vectorised over all instants:

1. `searchsorted` finds, for each T, the newest pose at or before it (i), and the pose whose time
   is nearest t_i − window (j, choosing between its two neighbours).
2. The velocity is the difference quotient between them. With `decimals`, the poses are first
   rounded as the vessel prints them.

@code field_deployment/DYNAMIC/ego_estimate_check.py::gyro_mean

The mean of the gyro samples in the last `span` seconds, minus the bias. It uses a cumulative sum,
so the sum over any range is the difference of two entries, computed for all instants at once.

@code field_deployment/DYNAMIC/ego_estimate_check.py::stats

@code field_deployment/DYNAMIC/ego_estimate_check.py::best_delay

`best_delay` shifts the reference by −1 s to +1 s in 0.1 s steps and keeps the shift with the
smallest median absolute error. A positive delay means the estimate lags. The median is used
because SLAM jumps produce a few very large errors.

@code field_deployment/DYNAMIC/ego_estimate_check.py::main | def main | gyro_info[

1. The evaluation instants are every 0.1 s, at least 1 s inside the log.
2. The reference is computed, and the instants classified as **at rest** (speed under 0.02 m/s,
   turn rate under 1°/s) or **moving** (speed over 0.1 m/s or turn rate over 3°/s).
3. The pose estimates are computed.
4. For the gyro: the bias (the median of the 0.1 s mean at rest), the noise at rest, the sample
   rate, and the scale against the reference while moving.

@code field_deployment/DYNAMIC/ego_estimate_check.py::main | refs = { | "heading_deg_median

**SLAM jumps.** Consecutive poses implying more than 3 m/s or 90°/s cannot be real motion: they
are SLAM corrections. Instants from 0.3 s before to 0.8 s after a jump are marked as near it (the
reference spans ±0.25 s, an estimate 0.5 s). The jump count, rate and sizes are reported. The
statistics are given both for all moving instants and for those away from jumps.

@code field_deployment/DYNAMIC/ego_estimate_check.py::main | out = {" | print("\nwritten

For each estimate and component, the statistics of the error are computed:

- moving, moving away from jumps, and at rest;
- the share of errors larger than the simulator's noise;
- the best delay (for u and r).

They are printed and written to `summary.json`, together with the figure.

@code field_deployment/DYNAMIC/ego_estimate_check.py::figure

Plots the reference, today's estimate and the better estimate for r and u over the 40 s window with
the most turning. That window is found by a moving sum (`np.convolve` with a box of ones) of |r|.

### 5.3 Findings on the recording of 2026-11-26

- **u, v:** the 0.1 m rounding is the main noise away from jumps. With full precision, the median
  |error| falls from 0.060 to 0.011 m/s, and the share above the simulator's noise from 57 % to
  6 %.
- **r:** the gyro (mean of the last 0.1 s) has no delay, whereas the pose estimate lags by 0.2 s.
  The gyro's 95th-percentile error is 1.07°/s against 1.9°/s, its scale against SLAM is 1.007, and
  it is unaffected by jumps.
- **SLAM jumps:** about 23 per minute, median 0.13 m, at most 2.5 m. Every pose-based estimate
  spikes for 0.5 s after one. This is the largest error source.

---

## 6. `p3_closed_loop.py`: the bridge steering a simulated vessel

The replays above feed the bridge a fixed stream, so they cannot show how the vessel answers its
commands. Here the simulator plays the vessel and the target, and the real bridge drives it: its own
`setup`, `take` and `handle` read telemetry lines in the vessel's format, and its `$CMD` text drives the
identified model.

```bash
python p3_closed_loop.py                                   # the 20 m pool leg and the 15 field cases
python p3_closed_loop.py --cases leg,easy_1 --heading-error 3
python p3_closed_loop.py --cases easy_1 --live             # the whole program over UDP, in real time
```

@code field_deployment/DYNAMIC/p3_closed_loop.py::Vessel

- Both ships start from rest. `own_release` and `target_release` hold one of them back, by the offsets
  that restore the planned encounter from a standing start.
- `obey` reads a `$CMD` message and undoes the vessel's rudder sign.
- `lines` writes the pose from the start mark (x along the pool, y left; turned by `--frame-turn`) at 10 Hz, and a scan at 2 Hz. With `--scans 10`
  it writes the scans between as well, each cast from where the ships are then.
- With `--pillar` the target is the field platform, 1.48 m x 0.65 m, and the LiDAR sees only its pillar; `--target-hull` lets the bridge
  draw the hull. `hull_error` compares the drawn hull with the true one, as seen from the vessel.
- With `--static-pillar` the layout's obstacles are pillars as well, for the LiDAR and for contacts. `square_errors` compares the drawn squares with
  them, and `clearances` measures the own hull's distance to the pillars and to 1 m squares in their place.
- `--losses` takes a pillar out of a scan as often, by range, as in the July or the November recordings, each scan drawn on its own.
  With `--losses-in-runs` the draws hang together over seconds, as those of D0-6 did: at 6-8 m a pillar was in 0.38 of the scans and in at least
  one of five for 0.70 of the decisions, where independent draws give 0.91.
- `--drift DEG` lets the odometry's heading drift by that much in 60 s, to starboard in the even repeats and to port in the odd ones.
  Its x and y are summed up from steps along that heading, as on 2026-11-26. With `--pose-source map` x and y come from a map without errors
  and the heading from that odometry. `--correct-heading` is the bridge's option.
- `--keep DIR` keeps each run's log and adds `truth.jsonl`, the true poses and shapes per decision.
- `step` moves both ships by 0.1 s and returns what the own ship's hull touches. Collisions therefore
  use the true positions.

@code field_deployment/DYNAMIC/p3_closed_loop.py::run

One case in simulated time: decisions take effect at once and no socket is opened.

1. The live program's options and `setup` build the bridge, as on the water, with
   `--stop-at-goal` and `--heading received`, for the simulated vessel's ideal pose, or `--heading walls` when asked;
   `--frame-turn` turns the pose frame against the pool.
2. `sensor_frame` wraps the bridge's `frame_to_sensor`. It adds the pose noise of training (0.03 m, 0.2°)
   and, with `--ego`, replaces the own-motion input to compare estimates.
3. The run ends at the bridge's own stop, a contact or 150 s. After a stop the vessel coasts on, and what
   it then touches is recorded (`after_stop`): the time left to take over by radio.

@code field_deployment/DYNAMIC/p3_closed_loop.py::run_live

The same, with `udp_live_p3.py` started as its own program and the vessel simulated in real time on a
free loopback port. `--link-down FROM TO` cuts the link both ways for a time, and `--silence` says what
the vessel then does with its last command.

Result: with 10 noise draws per case, 141 of 150 runs of the 15 field cases reach the goal.

---

## 7. `p3_disturbance_study.py`: the same runs, disturbed

@code field_deployment/DYNAMIC/p3_disturbance_study.py | JUMPS_PER_MIN | CONDITIONS

@code field_deployment/DYNAMIC/p3_disturbance_study.py::run

The class `Disturbed` changes only what the bridge receives. The vessel, the target, the walls and every
contact stay the simulator's.

- **`jumps`:** the pose error is drawn anew at random times, 23 per minute with a median step of 0.13 m,
  as the SLAM pose jumped on 2026-11-26. `jumps_x3` makes them three times as large.
- **`shift`:** one sideways jump of 0.9 m that stays.
- **`ghost`:** a small moving return just inside the map's side edge, 5 s on and 5 s off, as the false
  tracks of the July logs.
- **`_filt`:** the same disturbance with the bridge's `--ego-jump-m 0.15`.

`watched` counts how often a moving track lies away from the true target. The random numbers depend on
the case and the repeat only, so every condition meets the same draws.

| Condition | Runs reaching the goal, of 150 |
| --- | --- |
| none | 141 |
| jumps as measured | 137 |
| jumps three times as large | 113 |
| lasting shift of 0.9 m | 114 |
| false moving object | 120 |

---

## 8. `position_check.py`: the two pose topics against the walls

@code field_deployment/DYNAMIC/position_check.py | POOL_M | SPAN_S

@code field_deployment/DYNAMIC/position_check.py::read

@code field_deployment/DYNAMIC/position_check.py::by_walls

@code field_deployment/DYNAMIC/position_check.py::check

The run is placed as the bridge does it: both topics start at the path's start, and the map's frame is turned by the
difference of the headings at SPACE. The line `bridge` is the pose the policy was given, with the error of its heading against the
walls: a replay with `--correct-heading` beside the run itself shows the effect of that option. The error is the median over the last 3 s of the log, scan by scan, so slow
motion at the end does not enter.

## 9. The test scripts

Tests are kept apart from the programs that run on the water. All use free loopback ports, never the
field ports.

| Script | Content |
| --- | --- |
| `p3_stop_tests.py` | the bridge's automatic stops, frame by frame and with the whole program against a stand-in vessel; the speed estimate with queued pose lines; the reading of CONFIG |
| `field_script_tests.py` | the relay, the manoeuvre sender and the raw logger (link document, sections 6.9 and 7.7; manoeuvre document, section 8) |
| `calibration_tests.py` | the calibration report on a simulated vessel whose parameters are known (manoeuvre document, section 10) |

```bash
python p3_stop_tests.py
python field_script_tests.py
python calibration_tests.py
```

@code field_deployment/DYNAMIC/p3_stop_tests.py::frame_tests

The bridge and the deployed policy on synthetic telemetry. Each check names the item of
`FIELD_CODE_REVIEW_2026-12-23.md` it covers: a lost pose stops the run and a returned one does not restart
it; single stale frames do not stop it; the goal and the end of the path stop it; E still commands astern
after an automatic stop; the watchdog acts after 1.5 s and repeats its zeros.

@code field_deployment/DYNAMIC/p3_stop_tests.py::config_tests

A start by hand is stopped once its options are settled, so nothing is opened. The tests write their own values into CONFIG (`PLAN`) and
do not depend on those in the file.

@code field_deployment/DYNAMIC/p3_stop_tests.py::queue_tests

A stand-in for the shadow worker holds back some of its answers, so the end of the run has decisions left, once three and once none.

@code field_deployment/DYNAMIC/p3_stop_tests.py::live_tests

The live program itself (`udp_live_p3.main`), sending to a stand-in vessel: a LiDAR lost for some seconds,
a network drop, an end by signal, and a port already in use.

---

## 10. Reading the results

| Folder | Written by | Key files |
| --- | --- | --- |
| `p3_bench/parity/<tag>/` | `p3_parity_replay.py` | `summary.json` (runs, passed, traces), `cases.csv`, `timing.csv` |
| `p3_bench/shadow_replay/<tag>/` | `p3_shadow_replay.py` | `summary.json` (parts A and B, `passed`), `timing.csv`, `inproc/` and `udp/` run folders |
| `p3_bench/timing/<tag>/` | `p3_timing.py` | `summary.json`, `timing.csv`, `decisions.csv` |
| `p3_bench/relay_check/` | `ros2_relay_check.py` | `summary.json`, `live_logger_summary.json` |
| `p3_bench/ego_estimate_check/` | `ego_estimate_check.py` | `summary.json`, `ego_estimates.png` |
| `p3_bench/closed_loop/` | `p3_closed_loop.py` | `<tag>.json`, one row per run |
| `p3_bench/disturbance/` | `p3_disturbance_study.py` | `<tag>.json`, one row per run |

Percentiles: p50 is the median, and p99 is the value 99 % of the decisions stay below. The p99 is
the figure checked against the 0.5 s decision interval.
