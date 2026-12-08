# Field trials after calibration: experimental plan

The trials of Paper 3, Section 5, as they will be run with the present tools and bookings. The
design (cases, claims, metrics, analysis) is `static_dynamic_obstacles/planning/FIELD_TRIALS_PLAN.md`
and sections 7 to 12 of `FIELD_SESSIONS_PLAN.md`; this file turns it into a procedure for
**bookings of about one hour**, through the ROS 2 relay and the bridge's present options.

What changed against `FIELD_SESSIONS_PLAN.md` sections 7-10 (written for 4 h sessions):

| Item | There | Here |
| --- | --- | --- |
| Session length | about 4 h per trial session (T1, T2, T3) | one-hour bookings; each trial session spans several (section 5) |
| Telemetry | the vessel's UDP stream (2 Hz) | `ros2_relay.py` (poses 50 Hz, LiDAR 2 Hz, IMU 10 Hz), the pose source chosen after `POOL_SESSION_S1.md` |
| Start of the policy | the registered map frame | the own ship placed on its start mark, pointing along the path; the bridge anchors position and heading there (`--anchor-heading`), or the registered frame (`--origin map`) if the survey is done (section 2.3) |
| End of a run | operator | the bridge's goal stop (`--stop-at-goal`): zero commands from the goal on |
| Operator stop | the E key (full astern) | the radio-control override, until astern through `$CMD` is confirmed (section 3) |
| Video | optional | the bridge's panel recorded by default (`display.mp4`) |

## 1. Before the first trial booking (gate)

Every item below is met, or its open state recorded with its consequence, before T1 starts.

| Item | What | Where it is settled | Status (2026-12-08) |
| --- | --- | --- | --- |
| G-1 | Calibration session 1 fitted; thresholds T-1 to T-13 checked | S1 bookings, `FIELD_CALIBRATION_PLAN.md` 4, 7 | open |
| G-2 | Calibration session 2: validation on holdout runs, closed-loop rehearsal with no target, phantom-track check T-15 | S2 bookings | open |
| G-3 | Pose source chosen (`/map_odom` or `/odometry/filtered`) | `POOL_SESSION_S1.md` block D and section 8 | open |
| G-4 | Radio-control override wins over `$CMD` (Q8) | `POOL_SESSION_S1.md` block A | open |
| G-5 | Astern through `$CMD` (negative S2): accepted by the vessel's program and reversing the ESC. ESC reverse under radio control was seen on 2026-11-26 | a lab test with the propeller in water or clear | open; until met, no E key |
| G-6 | Unit mapping: `$CMD` rudder % and S2 % against the servo outputs (`SRVO`) and the rudder angle | lab test, vessel on its stand | open |
| G-7 | Target platform: outline and pipe position measured; speed table per throttle setting (S2-D); the tracker accepts the pipe | S2 | open |
| G-8 | Virtual hull of the target at the tracked pipe in the bridge (B-4) | bench, after G-7 | open |
| G-9 | Ground-truth method for both ships (D-2, B-5), writing `<session>/ground_truth/<run_id>_target.csv` | after G-7 | open |
| G-10 | Pre-registration: scenario order, metric definitions (`trial_analysis/README_TRIAL_ANALYSIS.md`), empty tables (B-6) | desk | scripts written; definitions to confirm |
| G-11 | Release gate: a way to start the own ship at a set moment against the target's launch (section 4.4) | bench | open |
| G-12 | The case geometry on the water: start, goal and launch marks taped; layout panels on their marks for T2 and T3 | the first booking of each layout | open |

## 2. Fixed configuration

### 2.1 What runs

- The deployed policy (SAC seed 0, `runs/sac_formulation_seed0_bl3/best_model.zip`), decisions at
  2 Hz, the E1 safety layer in **shadow** (it logs what it would do; it changes nothing).
- Rudder sign -1 (confirmed 2026-12-01). Pose layout `nov2026` (the relay's).
- The relay with the chosen pose source (G-3), 3 decimals; the bridge on it.
- Everything recorded: relay log, bridge run folder (`decisions.jsonl`, `shadow.jsonl`,
  `telemetry.log`, `summary.json`, `display.mp4`), the vessel's bag of every topic, a side camera,
  and the run sheet.

### 2.2 Commands

The session folder and variables, in every tab (`T` the session, `PORT` the relay of the chosen
pose source: 5051 for map, 5052 for odom):

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

```bash
T=trials_$(date +%F); mkdir -p $T/runs $T/ground_truth; SIGN=-1; PORT=5052
```

Tab 1, the relay (ROS tab: `source /opt/ros/jazzy/setup.bash`, `export ROS_DOMAIN_ID=0`):

```bash
python ros2_relay.py --pose-source odom --pose-decimals 3 --listen-port 5052 --log $T/relay.log
```

(`--pose-source map --listen-port 5051` if G-3 chose the map.) Tab 2, a logger on the relay for
the whole booking:

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port $PORT --local-port 5001 --out $T/session.log
```

Tab 3, the bridge, one run at a time (the case by name, `RUN` its identifier):

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port $PORT --local-port 5003 --scenario easy_1 --anchor-heading --stop-at-goal --rudder-sign $SIGN --out-dir $T/runs --run-id T1-easy_1-r1
```

The no-target leg of each layout: `--start 5,2 --goal 5,22` (open basin and L1), `--layout L2` or
`--layout L3` with no target on the water.

The field sheet of a case (start, goal, target start, heading and speed), from
`static_dynamic_obstacles/`:

```bash
python src/field_test_cases.py sheet easy_1
```

### 2.3 Frame

The bridge places the first pose at the case's own start (for example (5, 2), or (5.0, 8.9) in
`easy_5`) and, with `--anchor-heading`, turns the frame so that the first heading is the path's.
The simulated map (path, panels, boundary) then sits on the basin only as well as the vessel sits
on its mark: hence the validity limits of section 4.3 (0.2 m, 5 deg). The physical panels (T2, T3)
and the target are seen by the LiDAR, so a placement error moves only the virtual path and
boundary against them.

If the landmark survey (P-7) gives a registered frame, the alternative is `--origin map
--map-rotation <deg> --map-offset <dx,dy>` (no anchoring), which removes the dependence on
placement. The choice is made at S2's dress rehearsal and kept for all trials.

## 3. Roles, stops and abort

| Role | During a run |
| --- | --- |
| Operator | the bridge: starts and ends each run (Esc), watches the panel, calls the abort |
| Safety | the own ship's radio-control transmitter: takes over on the abort call or at their own judgement |
| Target driver | the target on its line and speed from its launch mark; stops it on the abort call |
| Recorder | run sheet, camera, launch timing (count-down), battery readings |

The operator and the safety person are always two people.

**Stops, in order of use:**
1. the radio-control override of the own ship (G-4);
2. Esc in the bridge window or Ctrl+C in its terminal: `$CMD,0.00,0.00` three times, the vessel
   coasts;
3. the goal stop (`--stop-at-goal`): zero commands once the goal is reached;
4. the E key (full astern until stopped) **only once G-5 is met**.

**The far wall.** Every goal is at y = 22 of the 25 m basin, and the goal test passes up to
1.25 m before it, so about 4 m remain to the wall when the commands go to zero. Without astern the
vessel coasts, and the model's coast-downs take about 11 m to fall from 0.84 to 0.1 m/s; from the
cruise speed (0.56 m/s) the distance is shorter but still more than 4 m. **Until G-5 is met, the
safety person takes the vessel over by radio at the goal and turns it away from the wall**; once
G-5 is met, the E key stops it. The coast-down measured in S1 gives the actual distance.

**Abort** (`FIELD_SESSIONS_PLAN.md` 2.5): telemetry lost for more than 1.5 s (`NO TELEMETRY` on the
panel); a strike on a wall, panel or the target coming with no avoiding action begun; more than
0.5 m outside the navigable area; any call from the safety person or the target driver.

## 4. One run, step by step (about 6-8 min)

### 4.1 Before

1. **Own ship on its start mark**, bow along the path (the sheet's `own_heading_deg`), still.
2. If the pose source is odom: the odometry reset (as in `POOL_SESSION_S1.md` section 4).
3. **Target on its launch mark**, heading set, the driver ready with the speed from the speed table
   (G-7).
4. The run identifier read out: `<session>-<case>-r<n>` (for example `T1-easy_3-r2`).

### 4.2 Run

1. Tab 3: the bridge command. It prints the case, `[P3] heading anchored: ...`, and starts deciding
   on the first LiDAR line.
2. The target launched at the case's release offset (the tables of section 5; for example "target
   5 s before own ship"), by the recorder's count-down (section 4.4).
3. The operator watches: the track against the green path, the target's track, the command line.
4. `[P3] goal reached at decision k`: zero commands from there. The operator presses **Esc** once
   the vessel has slowed; the bridge prints `[UDP] exit: $CMD,0.00,0.00 sent 3 times` and its
   summary.
5. The target driver stops the target at the end of its line.

### 4.3 Validity

A run is valid when, at the start: the own ship within 0.2 m and 5 deg of its mark; the target's
launch within 1 s of its offset; and, until the closest approach, the target within 0.05 m/s of its
speed and 0.5 m of its line (the last two to be confirmed at S2-D). An invalid run is kept, written
on the sheet with its reason, and repeated if time allows.

### 4.4 Release timing (G-11)

The bridge decides from its first LiDAR line, a few seconds after its command is entered (model
load), and the policy acts at once. Until a release gate exists, the own ship's release is **the
bridge's first decision**: the operator calls "go" when the panel shows the first decision, and the
recorder counts the target's launch from that call (or before it, for the cases whose target
leaves first). The bridge log has the first decision's time; the camera has the target's launch;
the offset actually achieved is written on the sheet. A start key in the bridge (commands held at
zero until a key, with the key's time logged) would remove this uncertainty: bench item, to build
before T1 if the offsets prove hard to hit in S2's rehearsal.

### 4.5 After

- The run sheet row (section 7.2), filled at once.
- The own ship back to its mark under radio control; the target back to its launch mark.

## 5. Bookings

One booking is about one hour: 12 min set-up and checks, 6 runs of 6-8 min, 5 min to close.
Each booking runs **one round**: every case of the session once, in a different order each
round, so that a lost booking leaves every case with runs and slow changes (battery, water) do
not fall on one case. Three valid runs per case are the aim, two the minimum.

**Every booking, first 12 min:** relay and logger up; link (`pose 50/s, LiDAR 2.0/s`); the clock and
IMU push at the start mark (`FIELD_SESSIONS_PLAN.md` 2.4); the override tried once at low speed;
the target driven once along one case's line at the table speed (speed check).
**Last 5 min:** the push again; Ctrl+C in the relay and logger tabs; the vessel's bag copied whole
(folder and `metadata.yaml`); the run sheet saved.

### 5.1 T1: target only, open basin (3-4 bookings)

Open basin, no panels, leg (5, 2) to (5, 22).

| Booking | Runs |
| --- | --- |
| T1-1 | readiness: frame check on the marks, abort rehearsed with the target; no-target leg (`--start 5,2 --goal 5,22`, run `T1-open-r1`); round 1 as far as it goes |
| T1-2 | round 1 finished, round 2 |
| T1-3 | round 3; a second no-target leg (`T1-open-r2`) |
| T1-4 (if needed) | repeats of invalid runs; a 4th round |

Round orders: 1: easy_1, easy_2, easy_3, easy_4, easy_5; 2: easy_3, easy_5, easy_2, easy_1,
easy_4; 3: easy_4, easy_1, easy_5, easy_3, easy_2.

| Case | Encounter (rule) | Target: start, heading, speed | Release | Expected (simulation, both from rest, 10 seeds) |
| --- | --- | --- | --- | --- |
| `easy_1` | head-on (14) | (4.69, 16.01), 181.1 deg, 0.57 m/s | target 5 s before own ship | goal 10/10; closest approach 3.16 m (median); alteration to starboard, port-to-port passing |
| `easy_2` | crossing, target to starboard, own ship gives way (15, 16) | (8.63, 6.29), 292.1 deg, 0.52 m/s | target 8 s after own ship | goal 8/10; 2.33 m; gives way without crossing ahead |
| `easy_3` | crossing, target to port, own ship stands on (17) | (1.70, 10.03), 119.4 deg, 0.57 m/s | target 10 s before own ship | goal 10/10; 1.95 m; holds course and speed |
| `easy_4` | overtaking (13) | (7.16, 8.07), 354.6 deg, 0.25 m/s | target 11 s before own ship | goal 10/10; 2.84 m; passes the slower target clear |
| `easy_5` | being overtaken, own ship stands on (13); own ship starts at (5.0, 8.9) | (3.94, 4.62), 358.9 deg, 0.93 m/s | target 3 s after own ship | goal 10/10; 1.80 m; holds course and speed |

### 5.2 T2: target and static obstacles, layout L1 (3-4 bookings)

Layout L1: three 1 m panels at (5.0, 8.0), (7.2, 15.7), (2.0, 16.5) on their surveyed marks; leg
(5, 2) to (5, 22). T2-1 starts with the panels placed and checked against the map (15 min) and a
no-target run on L1 (`--start 5,2 --goal 5,22`, run `T2-L1-r1`, the panels physical).

Round orders: 1: medium_1 to medium_5; 2: medium_3, medium_5, medium_2, medium_1, medium_4;
3: medium_4, medium_1, medium_5, medium_3, medium_2.

| Case | Encounter (rule) | Target: start, heading, speed | Release | Expected (both from rest) |
| --- | --- | --- | --- | --- |
| `medium_1` | head-on (14) | (5.18, 20.64), 174.0 deg, 0.68 m/s | target 3 s before own ship | 10/10; 4.00 m; turns to port first around the panel on the leg, starboard-to-starboard passing |
| `medium_2` | crossing, target to starboard (15, 16) | (7.73, 8.95), 221.1 deg, 0.40 m/s | target 4 s before own ship | 9/10; 2.63 m; turns to port and crosses ahead |
| `medium_3` | crossing, target to port (17) | (2.32, 9.00), 143.8 deg, 0.34 m/s | target 7 s before own ship | 10/10; 2.86 m; turns to starboard and crosses ahead |
| `medium_4` | overtaking (13) | (6.87, 7.88), 352.6 deg, 0.29 m/s | target 7 s before own ship | 9/10; 2.94 m; passes clear |
| `medium_5` | being overtaken (13); own ship starts at (5.0, 10.0) | (4.03, 4.11), 357.3 deg, 0.98 m/s | target 7 s after own ship | 10/10; 5.97 m; stands on |

### 5.3 T3: target and static obstacles, layouts L3 and L2 (4 bookings)

L3: panels at (1.5, 8.5), (6.5, 8.5), (5.0, 17.0), leg (7, 2) to (2, 22). L2: panels at (2.0, 8.5),
(7.2, 9.3), (6.0, 17.0), leg (3, 2) to (8, 22). Two bookings on L3, then two on L2 (one layout per
booking: a change takes about 15 min). Each layout's first booking starts with a no-target run
(`--layout L3`, `--layout L2`).

| Case | Layout | Encounter (rule) | Target: start, heading, speed | Release | Expected (both from rest) |
| --- | --- | --- | --- | --- | --- |
| `hard_1` | L3 | head-on (14) | (3.97, 16.30), 171.5 deg, 0.57 m/s | target 4 s before own ship | 10/10; 3.17 m |
| `hard_2` | L3 | crossing, target to starboard (15, 16) | (6.58, 11.65), 207.1 deg, 0.40 m/s | target 4 s before own ship | 10/10; 2.87 m |
| `hard_3` | L3 | crossing, target to port (17) | (2.87, 9.70), 153.9 deg, 0.49 m/s | target 4 s before own ship | 10/10; 3.21 m |
| `hard_4` | L2 | overtaking (13) | (4.77, 10.65), 23.5 deg, 0.23 m/s | target 10 s before own ship | 10/10; 3.48 m |
| `hard_5` | L2 | being overtaken (13); own ship starts at (4.67, 8.70) | (3.69, 4.55), 21.5 deg, 0.94 m/s | target 1 s before own ship | 10/10; 3.34 m |

Expected results: `FIELD_SESSIONS_PLAN.md` sections 8-10 (deployed policy, identified plant, both
ships from rest, the target released at its offset; `results/field_suite/both_from_rest/`).
The routes: `planning/field_sessions_figures/trial_T1_easy.png`, `trial_T2_medium.png`,
`trial_T3_hard.png`.

### 5.4 Totals and dropping

About 45 case runs (15 cases x 3) and 6 no-target runs over 10-12 bookings. When a booking runs
short: the round in progress stops where it is (the next booking continues it); a case with fewer
than 2 valid runs after its session moves into the next session's first booking. The optional
active-layer block (E1 in the command path) runs only after G-5 and the run-time threshold T-14,
on the hardest cases, after T3.

## 6. Measured per run

Outcome (goal, contact by type, operator stop, timeout); minimum range to the target and its DCPA;
passing side; first alteration (side, size, time after the target is first tracked); speed change;
cross-track error; the shadow layer's would-change decisions and stops; the tracker against the
ground truth; a trajectory snapshot. Encounter behaviour is described against the rule conditions
of Section 3.4.3 (COLREGs-aware, no per-rule compliance table). Definitions:
`trial_analysis/README_TRIAL_ANALYSIS.md`.

## 7. Data

### 7.1 Folder of a session

```
trials_<date>/
  relay.log, session.log (+ .arrivals.csv, .meta.json, .mp4)
  runs/<run_id>/decisions.jsonl, shadow.jsonl, telemetry.log, summary.json, display.mp4
  ground_truth/<run_id>_target.csv   (and _own.csv if measured)
  run_sheet.csv
  bag/  (the vessel's bag, copied whole)
```

`--out-dir $T/runs` puts the bridge's run folders where `trial_analysis` reads them.

### 7.2 Run sheet

`run_sheet.csv`, one row per run, invalid runs kept; the columns `trial_analysis/trial_io.py` reads:

```
run_id,session,scenario_id,family,encounter,layout,repeat,valid,outcome,notes
T1-easy_1-r1,T1,easy_1,B,head_on,open,1,1,goal,release offset achieved -5.4 s
```

`family`: A (no target), B (target only, T1), C (target and panels, T2, T3). `encounter`: none,
head_on, crossing_starboard, crossing_port, overtaking, being_overtaken. `outcome`: goal,
contact_panel, contact_boundary, contact_target, operator_stop, timeout. Notes: the achieved
release offset, the start placement, any take-over and its reason, battery.

### 7.3 After each booking

The same day: logs, bag, video and run sheet copied off the laptops unchanged; a short record
(runs done, valid, invalid with reasons, deviations, battery, conditions); the open items of
section 1 updated.

## 8. Analysis after the trials

From `trial_analysis/` (`README_TRIAL_ANALYSIS.md`), with the calibration fit of S1:

```bash
python trial_analysis/twin.py <session> --calibrated <S1 fit>.json
```

```bash
python trial_analysis/make_tables.py <session T1> <session T2> <session T3> --calibrated <S1 fit>.json
```

Each run is compared with its closed-loop twin (the same start and the target's measured track,
re-simulated in the training model and in the calibrated model): outcome agreement, and each
metric against the twins' spread. A difference that the calibrated model reproduces and the
training model does not lies in the dynamics; otherwise in perception, localisation or
disturbance.

## Results

| Session | Bookings | Valid runs per case | Notes |
| --- | --- | --- | --- |
| T1 | | | |
| T2 | | | |
| T3 | | | |
