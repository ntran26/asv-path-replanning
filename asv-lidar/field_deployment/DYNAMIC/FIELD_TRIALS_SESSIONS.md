# Field trials after calibration: experimental plan

The trials of Paper 3, Section 5, as they will be run with the present tools and bookings. The
design (cases, claims, metrics, analysis) is `static_dynamic_obstacles/planning/FIELD_TRIALS_PLAN.md`
and sections 7 to 12 of `FIELD_SESSIONS_PLAN.md`; this file turns it into a procedure for
**bookings of about one hour**, through the ROS 2 relay and the bridge's present options.

What changed against `FIELD_SESSIONS_PLAN.md` sections 7-10 (written for 4 h sessions):

| Item | There | Here |
| --- | --- | --- |
| Session length | about 4 h per trial session (T1, T2, T3) | one-hour bookings; each trial session spans several (section 5) |
| Telemetry | the vessel's UDP stream (2 Hz) | `ros2_relay.py` (poses 50 Hz, LiDAR 2 Hz, IMU 10 Hz; with `--all-scans` the other eight scans a second, for the hull), one relay per pose source, both up; the bridge takes x and y from the chosen one (`--pose-source`, G-3) and the heading from the odometry; both are in every log |
| Start of the policy | the registered map frame | the own ship on its start mark; the bridge puts the path's start there. The heading is the odometry's, zeroed with the bow up the pool and checked against the pool walls (`--heading received`, section 2.3) |
| End of a run | operator | the bridge's goal stop (`--stop-at-goal`): zero commands from the goal on |
| Operator stop | the E key (full astern) | the radio-control override, in every session (section 3) |
| Video | optional | the bridge's panel recorded by default (`display.mp4`) |

## 1. Before the first trial booking (gate)

Every item below is met, or its open state recorded with its consequence, before T1 starts.

| Item | What | Where it is settled | Status (2026-12-27) |
| --- | --- | --- | --- |
| G-1 | Calibration session 1 fitted; thresholds T-1 to T-13 checked | S1 bookings, `FIELD_CALIBRATION_PLAN.md` 4, 7 | open |
| G-2 | Calibration session 2: validation on holdout runs, closed-loop rehearsal with no target, phantom-track check T-15 | S2 bookings | open |
| G-3 | Pose source. Heading: `/odometry/filtered` until the calibration data are in (decided 2026-12-27; drift measured 2026-12-30, section 2.3), then the source that works best on the data. x and y: `/odometry/filtered` and `/map_odom` compared in the calibration sessions, one chosen before T1 by the position error at the end of the runs and the largest jump | `POOL_SESSION_S1.md` block D and section 8, S2 | both open until after the calibration sessions |
| G-4 | Radio-control override wins over `$CMD` (Q8) | `POOL_SESSION_S1.md` block A | open |
| G-5 | Astern through `$CMD` (negative S2), also straight from full ahead. ESC reverse under radio control was seen on 2026-11-26 | the crash stops S1-C2 on the water | open; no bench test first (decided 2026-12-27); until a crash stop has worked, no E key and no run with the safety layer in control |
| G-6 | Unit mapping: `$CMD` rudder % and S2 % against the servo outputs (`SRVO`). The rudder angle itself cannot be measured: full rudder stays the estimated +/-40 deg (decided 2026-12-27) | lab test, vessel on its stand | open |
| G-7 | Target platform: hull measured (1.48 x 0.65 m, 2026-12-28); one tall square pillar in the middle of the hull, 0.3 to 0.5 m a side and much higher than the scan plane, seen from every side, its side length to be measured; speed table per throttle setting (S2-D); the tracker accepts the pillar and finds it beyond 8 m (July's static obstacles, tall black pillars of the same kind, gave a cluster in 64 % of scans at 4-6 m and 21 % at 6-8 m: the likely case until measured; `FIELD_TRIALS_PLAN.md` D-1) | S2 | open |
| G-8 | Virtual hull of the target drawn around its pillar in the bridge (B-4), and kept for 2 s after the pillar is lost: `--target-hull`, `--pillar-side` (0.4 m until measured). The target is chosen by the case's start mark, line and speed, **once it moves**; at rest on its mark it has no hull. The same option draws a 1 m square around each static pillar found within 0.8 m of its layout mark (`--static-pillar-side`, 0.4 m until measured). Since 2026-12-29 the pillars are looked for in all ten scans a second (relay with `--all-scans`); the policy keeps its two | bench, then on the water with the target | built, bench checked 2026-12-29; the relay's `--all-scans` to be tried with ROS on the Ubuntu laptop (steps in `README_P3_BRIDGE.md`), then all on the water |
| G-9 | Ground-truth method for both ships (D-2, B-5), writing `<session>/ground_truth/<run_id>_target.csv` | estimated from the target's start mark, line and speed (decided 2026-12-27; no overhead video): the file is written after each run from the run sheet. How large the error is stays open until S2-D |
| G-10 | Pre-registration: scenario order, metric definitions (`trial_analysis/README_TRIAL_ANALYSIS.md`), empty tables (B-6) | desk | scripts written; definitions to confirm |
| G-11 | Release gate: a way to start the own ship at a set moment against the target's launch (section 4.4) | bench | built 2026-12-27: SPACE in the bridge's window; to be tried on the Ubuntu laptop |
| G-12 | The case geometry on the water: start, goal and launch marks taped; layout panels on their marks for T2 and T3 | the first booking of each layout | open |

## 2. Fixed configuration

### 2.1 What runs

- The deployed policy (SAC seed 0, `runs/sac_formulation_seed0_bl3/best_model.zip`), decisions at
  2 Hz, the E1 safety layer in **shadow** (it logs what it would do; it changes nothing) unless a run is
  chosen to have it in control (section 5.4).
- Rudder sign -1 (confirmed 2026-12-01). Pose layout `nov2026` (the relay's).
- Two relays, one per pose source (map on port 5051, odom on 5052), 3 decimals; the bridge on
  the chosen one (G-3; `odom` in the commands below, `map` if it is chosen). Every log holds both poses.
- Everything recorded: both relay logs, bridge run folder (`decisions.jsonl`, `shadow.jsonl`,
  `telemetry.log`, `summary.json`, `display.mp4`), the vessel's bag of every topic, a side camera,
  and the run sheet.

### 2.2 Commands

The session folder, in every tab:

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

```bash
T=trials_$(date +%F); mkdir -p $T/runs $T/ground_truth
```

**The shore laptop runs on battery at the pool.**

- Start the session fully charged, and look at the charge before each block of runs.
- Do not start a run near 20 %: there Ubuntu's power saver slows the processor (to about 0.8 GHz on 2026-12-30), and commands left up to 4.6 s
  after their scan. Above 20 % they left after 35 / 68 / 70 ms (median / 99 % / largest; bench, `medium_1`, x and y from the odometry).
- Under the bench load the charge fell by about 30 % per hour (89 % to 77 % in 25 minutes), so roughly 2.7 h from full to 20 %. The load at the
  pool may differ: note the charge and the time in the first session.
- Charge in the breaks if there is a socket.

Once per session, the settings of the bridge: the CONFIG section at the top of `udp_live_p3.py`, where every allowed value is written
beside its setting. The run's folder and the session's name change each time (`T1`, `T2` or `T3`):

```python
OUT_DIR = "trials_2027-01-15/runs"
RUN_PREFIX = "T1-"
```

The rest stands as decided: pose source `odom` (G-3), heading `received` without wall correction, safety `shadow`, commands sent, target
hull on with pillars of 0.4 m (the measured sides go in here), stop at the goal, rudder sign -1, port 5003.

Tabs 1 and 2, the relays (ROS tabs: `source /opt/ros/jazzy/setup.bash`, then
`unset ROS_AUTOMATIC_DISCOVERY_RANGE; export ROS_DOMAIN_ID=0`). Both forward commands to the vessel:

```bash
python ros2_relay.py --pose-source map --log $T/relay-map.log
```

```bash
python ros2_relay.py --pose-source odom --log $T/relay-odom.log
```

Both send poses with 3 decimals and all scans, as the CONFIG section of `ros2_relay.py` says; the first line printed names both.

Tab 3, a logger on the odom relay for the whole booking (each relay keeps its own log as well):

```bash
python udp_raw_logger.py --out $T/session.log
```

Tab 4, the bridge, one run at a time, by the case's name:

```bash
python udp_live_p3.py easy_1
```

The target's hull and the squares are drawn from the first run on (decided 2026-12-30). G-8 stays on the readiness list, and the first run with
the target checks it on the water: the relay sends all scans, and the outline lies on the target while it moves. If it does not, the run is
ended and the pillar's side is measured again.

The run is named by itself: `T1-easy_1-r1`, then `T1-easy_1-r2`. The terminal lists every setting in use, with a `*` at those from the command
line, and the panel repeats the main ones until SPACE: **the case, the hull and the safety layer are read there before the press.** One
setting is changed for one run on the command line, for example `medium_1 --safety active`. The command with every option written
out is in `FIELD_SCRIPTS_GUIDE.md` section 5.1.

Before SPACE the panel has to say `hull and squares from 10 scans/s`; a warning about few scans means a relay without `--all-scans`.
A run is not started with it, since runs with two and with ten scans a second are not the same setting. The panel then reads `TARGET HULL: WAITING` or `NOT FOUND` until the target moves, then
`target hull: found`, and the outline has to lie on the target. In medium and hard cases it also names the three layout marks: each has to
read `found` once its pillar is in view, with the purple square around the pillar. `NOT FOUND` with the pillar in view means that it
stands more than 0.8 m from its mark, or that the start position is wrong: then the policy sees the thin pillar only. The setting
stays the same for all runs that are compared.

**`--safety active` has two conditions** (decided 2026-12-27): a crash stop has worked on the water (G-5),
and the target-free runs of the same layout, with the layer in shadow, show no stop by the layer. A
layout whose target-free runs show one is run in shadow only. The stop is read from table F6 of the
analysis (section 8, column "layer stop"), not from the bridge's summary: the shadow layer often stops
after the goal, close to the wall, and that does not count.

**Switching the safety layer on or off** is one option between two runs (decided 2026-12-27): `--safety active` puts
the layer in control, and the run's name then ends with `-L`; without it the layer only records what it would do. The panel, the window's title and
`summary.json` (`safety`) show it. Section 5.4 says when each is used.

The no-target leg of each layout, with no target on the water: `--start 5,2 --goal 5,22` for the open
basin; `--layout L1`, `--layout L2` or `--layout L3` with the panels in place, so that the log holds
them. They take the place of the case, and the hull is off (runs `T1-open-r1`, `T2-L1-r1`).

The field sheet of a case (start, goal, target start, heading and speed), from
`static_dynamic_obstacles/`:

```bash
python src/field_test_cases.py sheet easy_1
```

### 2.3 Frame

The bridge places the pose at the press of SPACE at the case's own start (for example (5, 2), or (5.0, 8.9) in
`easy_5`). This start-mark frame is used for all trials (decided 2026-12-27; no landmark survey). The
position sits on the basin as well as the vessel sits on its mark: 0.2 m (section 4.3).

**The heading is the odometry's, as received** (`--pose-source odom --heading received`, decided 2026-12-27).
It comes from `/odometry/filtered` with either pose source. Only x and y are set at SPACE:
the pose of that moment becomes the case's start. The heading is not turned, so **the odometry reset sets
the path's direction**: it is done with the bow straight up the pool, before every run (section 4.1). After the
reset the vessel may drift or turn; the odometry follows it, and the path stays straight up the pool.

**With `--pose-source map`**, x and y come from `/map_odom`. That frame is turned against the odometry's (by about
60 deg on 2026-11-26), so the bridge turns the displacement by the difference of the two headings, taken at SPACE
and fixed for the run. A jump of the map then moves x and y only. Without an odometry heading within 0.05 s of
the map pose `READY` is refused, in words. It is also refused until the two topics have kept the same angle (within
2 deg) and position (within 0.3 m) against each other for 10 s: a reset of the odometry sends `/map_odom` to zero as well, and
SLAM needed up to 8 s to put it back (lab, 2026-12-03). The two limits are assumed values, to be checked at the first pool session.

**The pool walls check the reset.** The bridge fits the walls in the scans before the start and compares
their direction with the received heading. The panel, the start message and `summary.json`
(`start_press.walls`) give the result:

- `walls agree within 1.2 deg`;
- a warning above 3 deg: the path would lie slanted by that angle, so the odometry is reset again with
  the bow up the pool. The bridge does not refuse the start;
- `walls not read`, with the reason: no check, the start is possible.

A scan cannot tell one wall from the next, so a reset 90 deg off would read as agreement. The panel
therefore says the vessel's angle in words (`vessel points 90 deg to STARBOARD of the path`) and draws the
vessel, its scan, the path and the boundary. The operator compares both with the vessel on the water
before SPACE.

The check assumes that the marked path is parallel to the pool's long walls and that the LiDAR is mounted
without an angle to the hull; both are confirmed at the pool session.

**How far the heading drifts in a run** (measured 2026-12-30 on the recordings, against the pool walls;
`p3_bench/heading_check_20261126/RESULTS.md`). Change over 60 s, vessel driving, 26 November from D0-4 on:

| Heading | Median | 95 % | Largest |
| --- | --- | --- | --- |
| `/odometry/filtered` | 3.3 deg | 10.7 deg | 20.7 deg |
| `/map_odom` | 1.2 deg | 6.0 deg | 10.7 deg |

- The odometry's heading drifts with time, not with turning, and follows the LiDAR odometry (`/laser_odom`). A reset
  before every run removes what has built up, not the drift during the run. The panel checks the heading before SPACE only.
- `/map_odom` was not settled in the first 10 min, and it jumps (at most 21 deg and 2.5 m).
- The settings of the odometry were changed between 26 November and 3 December. No recording on the water exists
  with the new ones, so these figures may no longer hold. The same check on the first run of S1 tells.

**Fallback:** `--heading walls` takes the heading from the walls instead. It refuses `READY` when they cannot be
read, and needs a pose frame that points up the pool within 35 deg, or its rough angle as `--map-rotation`.

**Against the drift during a run:** `--correct-heading` follows the heading along the walls from SPACE on (2026-12-30). On the recording of 26 November it
brings the drift in 60 s from 3.3 to 0.3 deg (median; 95 % from 11.2 to 1.3 deg), and the error across the pool from 0.34 to 0.14 m (median, x and y from the
odometry); along the pool that recording decides nothing (`p3_bench/ubuntu_heading_correction_20261230/RESULTS.md`). It is off by
default and not in the trial commands; whether it is used is decided with the heading source, after the calibration sessions, from their
runs replayed with and without it (`POOL_SESSION_S1.md` section 8; `p3_bench/heading_correction_20261230/RESULTS.md`).

The physical panels (T2, T3)
and the target are seen by the LiDAR, so a placement error moves only the virtual path and
boundary against them.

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
   coasts. SPACE sends zero commands at once too, but the run is then lost (section 4.2). **Neither
   is a brake**: in simulation a vessel paused at 0.98 m/s reached the boundary 12 s later at 0.31 m/s;
3. the goal stop (`--stop-at-goal`): zero commands once the goal is reached;
4. the E key (full astern until stopped) as a back-up, **only once G-5 is met**.

The radio-control override is the main stop for all sessions, also once G-5 is met (decided
2026-12-27). The E key acts only while the bridge runs and its window has the focus.

**After any take-over, Esc (or SPACE, the pause) before the transmitter is released**: the bridge is
still sending, and its commands reach the vessel again as soon as the radio lets go. Esc is the surer
of the two, because a second SPACE continues the run; after a SPACE the panel must read `PAUSED`
before the radio lets go.

**The far wall.** Every goal is at y = 22 of the 25 m basin, and the goal test passes up to
1.25 m before it: the vessel then has about 3 m to go before its bow is at the wall line (0.4 m inside
the wall; `POOL_SESSION_S1.md` section 6). Without astern it coasts into it, since the model's
coast-downs take about 11 m to fall from 0.84 to 0.1 m/s. **The safety person stops the vessel by
radio at the call `goal reached`, with reverse, within 3 m counted from the call** (decided
2026-12-27), so the reaction time is part of the 3 m. The coast-down measured in S1 gives the actual distance.

**Abort** (`FIELD_SESSIONS_PLAN.md` 2.5): telemetry lost for more than 1.5 s (`NO TELEMETRY` on the
panel); a strike on a wall, panel or the target coming with no avoiding action begun; more than
0.5 m outside the navigable area; any call from the safety person or the target driver.

## 4. One run, step by step (about 6-8 min)

### 4.1 Before

1. **Own ship on its start mark**, bow along the path (the sheet's `own_heading_deg`), still.
2. **The odometry reset, bow straight up the pool** (as in `POOL_SESSION_S1.md` section 4), before every run: it
   sets the path's direction. The vessel may drift or turn afterwards. About 10 s of waiting follow, for `/map_odom` to
   settle.
3. **Target on its launch mark**, heading set, the driver ready with the speed from the speed table
   (G-7).
4. The run identifier read out once the bridge has printed it: `<session>-<case>-r<n>` (for example `T1-easy_3-r2`), with `-L` at the
   end for a run with the safety layer in control. An identifier is never used twice.

### 4.2 Run

1. **Everyone keeps clear of the vessel from the moment the command is entered.** Tab 4: the bridge
   command. It loads for 30 s to a minute, sends zero commands only, and shows its checks: the relay
   and its pose topic, LiDAR scans at 2 a second, fresh poses, the vessel's angle to the path in words
   (within 10 deg for a start: `turn the vessel to within 10 deg to start`), the check against the pool walls with the distances to them, the layer's mode, and
   whether commands are sent.
2. The own ship's placement looked at once more: it drifts while it waits. The distances to the walls
   on the panel show by how much, against those noted when it was on its mark. **The angle in words and the
   drawing agree with the vessel on the water**; if not, or with a wall warning, no SPACE: Esc and the odometry reset again (section 2.3). The panel turns green,
   `READY ... PRESS SPACE TO START`. A SPACE before that is refused, with the missing check named.
3. The target launched and **SPACE** pressed at the case's release offset (the tables of section 5; for
   example "target 5 s before own ship"), by the recorder's count-down (section 4.4). The bridge prints
   `[P3] heading as received: ...` with the wall check, and `STARTED`; the vessel drives off within half a second.
4. The operator watches: the track against the green path, the target's track, the command line.
   A second SPACE pauses the run, which is then not valid (section 4.3) and is not continued: **Esc, the
   vessel back on its mark, a new run with a new run id.**
5. `[P3] goal reached at decision k`: zero commands from there. The operator presses **Esc** once
   the vessel has stopped, and before the transmitter is released; the bridge prints `[UDP] exit: $CMD,0.00,0.00 sent 3 times` and its
   summary. The program then stays open for another 14 to 28 s while the shadow layer works off its queue; it says so, with the
   decisions left, and closes by itself.
6. The target driver stops the target at the end of its line.

### 4.3 Validity

A run is valid when, at the start: the own ship within 0.2 m of its mark and 10 deg of the path (decided 2026-12-27); the target's
launch within 1 s of its offset; and, until the closest approach, the target within 0.05 m/s of its
speed and 0.5 m of its line (the last two to be confirmed at S2-D). In simulation from rest, starts 5 to 10 deg off
reach the goal as often as starts within 5 deg (555 and 543 of 600 runs, `results/field_suite/start_error/`); `hard_2`
is the exception (32 against 39 of 40), so its bow is set as straight as possible. The bridge reads them from the odometry, refuses a start beyond them, and logs the
value with the wall check (`start_press` in `summary.json`). A run paused with SPACE is invalid; the analysis marks it by itself. An invalid run is kept, written
on the sheet with its reason, and repeated if time allows.

### 4.4 Release timing (G-11)

The own ship's release is **the press of SPACE**, once the panel reads `READY`; the first decision is
the next LiDAR scan, at most half a second later. The recorder counts down to both: the target leaves
first or second, by the case's offset. The press is in `summary.json` (`start_press`, with its UTC
time `t_unix`), the camera has the target's launch, and the offset actually achieved is written on the
sheet.

### 4.5 After

- The run sheet row (section 7.2), filled at once.
- The own ship back to its mark under radio control; the target back to its launch mark.

## 5. Bookings

One booking is about one hour: 12 min set-up and checks, 6 runs of 6-8 min, 5 min to close.
Each booking runs **one round**: every case of the session once, in a different order each
round, so that a lost booking leaves every case with runs and slow changes (battery, water) do
not fall on one case. Three valid runs per case are the aim, two the minimum
(**pending**: section 5.4).

**Every booking, first 12 min:** relay and logger up; link (`pose 50/s, second pose 50/s, LiDAR 2.0/s`); the clock and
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
no-target run on L1 (`--layout L1`, run `T2-L1-r1`).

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

**Pending (2026-12-27):** all 15 cases will be attempted, but the number of cases and of runs per case depends on what
the supervisor can set up. As planned: about 45 case runs (15 cases x 3) and 6 no-target runs over 10-12 bookings. When a booking runs
short: the round in progress stops where it is (the next booking continues it); a case with fewer
than 2 valid runs after its session moves into the next session's first booking. 

**Runs with the safety layer in control** (`--safety active`, decided 2026-12-27) start once G-5 is met,
because the layer's stop is full astern, and only on a layout whose target-free runs show no stop by
the layer in shadow (section 2.2). They are extra repeats: the runs of a case with the layer in shadow
come first, since they alone show the policy's own behaviour and carry the claims. The analysis
reports them apart (table F6). Expect about 4 % of the layer's decisions to take longer than the
0.5 s interval on the Ubuntu laptop (at most 1.2 s on the bench); those commands go out late, and
the keys and the window wait for them too: the radio control does not. A SPACE or Esc pressed meanwhile
takes effect before the late command goes, so zeros go instead of it. A stop by the layer is for good.
Its braking also works after the goal stop, except with the pose or the telemetry lost, and ends in
zero commands once the vessel has stopped or after 8 s; the simulation has no such limit. In a pause
the layer cannot brake.
The panel shows `SAFETY LAYER STOP` and the terminal rings: the safety person takes over by radio, the
operator presses Esc, and the sheet says `layer_stop`.

## 6. Measured per run

Outcome (goal, contact by type, operator stop, automatic stop of the bridge, stop by the safety layer in
control, timeout); minimum range to the target and its DCPA;
passing side; first alteration (side, size, time after the target is first tracked); speed change;
cross-track error; the shadow layer's would-change decisions and stops; the tracker against the
ground truth; a trajectory snapshot. Encounter behaviour is described against the rule conditions
of Section 3.4.3 (COLREGs-aware, no per-rule compliance table). Definitions:
`trial_analysis/README_TRIAL_ANALYSIS.md`.

## 7. Data

### 7.1 Folder of a session

```
trials_<date>/
  relay-map.log, relay-odom.log, session.log (+ .arrivals.csv, .meta.json, .mp4)
  runs/<run_id>/decisions.jsonl, shadow.jsonl, telemetry.log, summary.json, display.mp4
  ground_truth/<run_id>_target.csv   (and _own.csv if measured)
  run_sheet.csv
  bag/  (the vessel's bag, copied whole)
```

A run ended before SPACE leaves `runs/<run_id>-not-started-<time>/`; its identifier can be used again.

**The target's ground truth is an estimate** (decided 2026-12-27; there is no place for an overhead
camera): its start mark, its line and its speed from the speed table, with the launch time from the
side camera or the recorder. `<run_id>_target.csv` holds that track, and the ranges computed from it
are called estimated. The same holds for the tracker's error against it.

`--out-dir $T/runs` puts the bridge's run folders where `trial_analysis` reads them.

### 7.2 Run sheet

`run_sheet.csv`, one row per run, invalid runs kept; the columns `trial_analysis/trial_io.py` reads:

```
run_id,session,scenario_id,family,encounter,layout,repeat,valid,outcome,notes
T1-easy_1-r1,T1,easy_1,B,head_on,open,1,1,goal,release offset achieved -5.4 s
```

`family`: A (no target), B (target only, T1), C (target and panels, T2, T3). `encounter`: none,
head_on, crossing_starboard, crossing_port, overtaking, being_overtaken. `outcome`: goal,
contact_panel, contact_boundary, contact_target, operator_stop, auto_stop (the bridge stopped the run
by itself, other than at the goal), layer_stop (the safety layer, in control, stopped it), timeout.
A run paused with SPACE
is counted as not valid whatever the sheet says. Notes: the achieved
release offset, the start placement, any take-over and its reason, battery.

### 7.3 After each booking

The same day: logs, bag, video and run sheet copied off the laptops unchanged; a short record
(runs done, valid, invalid with reasons, deviations, battery, conditions); the open items of
section 1 updated.

## 8. Analysis after the trials

With the calibration fit of S1 (`trial_analysis/README_TRIAL_ANALYSIS.md`). First each booking's folder
on its own:

```bash
python trial_analysis/twin.py trials_<date> --calibrated <S1 fit>.json
```

Then all of them together; a valid run without twins is named:

```bash
python trial_analysis/make_tables.py trials_<date 1> trials_<date 2> trials_<date 3> --calibrated <S1 fit>.json
```

Each run is compared with its closed-loop twin (the same start and the target's estimated track,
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
