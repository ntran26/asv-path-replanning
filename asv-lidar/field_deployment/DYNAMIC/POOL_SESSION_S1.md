# Next pool session: S1 core, path following (under 1 hour)

Three aims in one booking of less than an hour of pool time:

1. **Calibration session 1 (S1), its core.** The blocks of `FIELD_SESSIONS_PLAN.md` section 5 that
   fit, chosen by the calibration plan's priority (`FIELD_CALIBRATION_PLAN.md` section 8): the
   in-water command check, rudder steps (S1-B) and full-rudder turning circles at RPM 12 and 6
   (S1-D). The rest of S1 waits for the next booking (section 7).
2. **Pose source for x and y.** The heading always comes from `/odometry/filtered` (decided 2026-12-27). x and y
   come from `/odometry/filtered` and from `/map_odom` in turn, two path runs each; the source is chosen afterwards.
   On 2026-11-26 the odometry's heading drifted by 3.3 deg in 60 s (median; largest 20.7 deg). The same wall check on this
   session's bag tells whether the changed settings cure it (`p3_bench/heading_check_20261126/RESULTS.md`, last section).
3. **Path following by the deployed policy.** The policy drives the vessel through the Paper 3
   bridge (commands sent) along a straight leg with no obstacle and no target.

Planned time: 58 min. Laptop set-up, self-tests and the operator's answers come before the
booking (section 1).

| Block | Time | Content |
| --- | --- | --- |
| A Start checks | 10 min | relays and loggers up for the whole session; link; clock and IMU push; **radio-control override over `$CMD`** (must pass) |
| B Odometry reset and command check | 5 min | reset at the start mark S; `hold` and `turn` in the water (rudder sign) |
| C S1 core | 25 min | S1-B rudder steps (held at the side); S1-D full-rudder circles, RPM 12 and RPM 6, both sides |
| D Path following | 15 min | the policy on the leg (5, 2) to (5, 22): x and y from odom, map, odom, map |
| E End | 3 min | clock and IMU push again; everything stopped; the bag copied |

## 0. Safety for this session

- **No astern through `$CMD` in this session.** It is first tried in the crash stops (S1-C2) of the
  next booking, on the water, with no bench test before it (decided 2026-12-27). Until then no
  `--allow-astern`, and **the bridge's E key is not used**: its stop commands full astern
  (S2 = -100). The radio control is the main stop, in this session and in all later ones.
- **The stops:**
  1. the **radio-control override**, in the safety person's hand for every commanded run; block A
     confirms that it wins over `$CMD` (question Q8 of `LAB_SESSION_2026-12-01.md`), and no
     commanded run starts without that;
  2. **Esc** in the bridge's window or **Ctrl+C** in a tool's terminal: the tool sends
     `$CMD,0.00,0.00` three times and the vessel coasts (closing a system terminal does the same
     on Ubuntu; confirmed for the bridge in the dry run of 2026-12-23). Esc needs the bridge's window in
     front: the panel shows `KEYS OFF` when it is not. **SPACE** pauses the bridge (zero commands, the
     vessel coasts just the same); the run is then ended with Esc and started again;
  3. the manoeuvre sender's fence and watchdog (1.5 s without telemetry, or without a pose when a
     fence is given), and the bridge's automatic stops (block D).
- Without reverse, the vessel stops by coasting: from 1.1 m/s the model needs about 13 m to fall to
  0.1 m/s. The safety person turns the vessel away from a wall rather than waiting for it to slow.
  Reverse **by radio control** worked at D0 (2026-11-26: from 0.66 m/s, surge 0 about 3 s after full
  reverse); it is the safety person's stop at the end of block D's leg, where 3 m are left.
- The operator and the safety person are two people during every commanded run.
- One program per port: `pgrep` and `ss` before each (`RELAY_LAB_TEST_PLAN.md` section 0).
- Rudder sign -1 (confirmed on the stand 2026-12-01).

## 1. Before the booking

At the desk, the day before:

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

```bash
python field_script_tests.py
```

```bash
python p3_stop_tests.py
```

The first prints `PASSED` five times (relay, change of relay, manoeuvre sender, logger, CONFIG), the second once. Batteries charged (two sets), the shore laptop charged and its
charger packed, tape, marks for S (5, 2): on the centreline,
2 m from the near-end wall; a mark on both side walls at y = 21 (block D's goal line).

Questions for the operator, answered before the booking:

| | Question | Answer |
| --- | --- | --- |
| R-3 | What is the angle between the LiDAR's zero and the bow, if any? Do the side walls run parallel to the taped centreline? | |
| R-1 | How is the odometry reset to zero (the command used on 2026-12-03)? How long does it take? | |
| R-2 | Will the vessel record a bag of every topic (`ros2 bag record -a`) for the whole session? It must hold `/laser_odom`, `/laser_odom_cov` and `/tf` too, for the heading check | |
| R-4 | What was changed in the odometry's settings between 26 November and 3 December? Is its heading meant to follow the LiDAR odometry that closely (`/laser_odom_cov` yaw variance 0.01, now 0.0001)? Can be asked at the session | |
| Q8 | Does the radio-control override win over `$CMD` at all times, and how is it engaged? | |
| Q6 | When `$CMD` stops arriving, does the vessel hold the last command or return to neutral? If it holds, only the radio control stops it after a lost link (block D, rehearsal) | |

## 2. Set-up at the pool (inside block A)

**Every program runs in Ubuntu's own terminal, never in the Terminal panel of the Claude app:**
closing a tab there kills the program with no zero command, and the vessel may keep its last one.

Every tab:

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

**The shore laptop runs on battery at the pool.**

- Start the session fully charged, and look at the charge before each block of runs.
- Do not start a run near 20 %: there Ubuntu's power saver slows the processor (to about 0.8 GHz on 2026-12-30), and commands left up to 4.6 s
  after their scan. Above 20 % they left after 35 / 68 / 70 ms (median / 99 % / largest; bench, `medium_1`, x and y from the odometry).
- Under the bench load the charge fell by about 30 % per hour (89 % to 77 % in 25 minutes), so roughly 2.7 h from full to 20 %. The load at the
  pool may differ: note the charge and the time in the first session.
- Charge in the breaks if there is a socket.

```bash
S=pool_$(date +%F); mkdir -p $S
```

ROS tabs (1 and 2):

```bash
source /opt/ros/jazzy/setup.bash
```

```bash
unset ROS_AUTOMATIC_DISCOVERY_RANGE; export ROS_DOMAIN_ID=0
```

```bash
ros2 topic list | tee $S/topics.txt
```

`/map_odom`, `/odometry/filtered`, `/scan` and `/imu/data_raw` must be listed. `/odom` is not
expected (absent from every recording so far); if it is there, note it.

Four tabs stay up for the whole session:

| Tab | Program | Port |
| --- | --- | --- |
| 1 | relay, **map** source | 5051 |
| 2 | relay, **odom** source | 5052 |
| 3 | logger on the map relay | local 5001 |
| 4 | logger on the odom relay | local 5002 |
| 5 | the manoeuvre sender, then the bridge (one at a time) | local 5003 |

Tab 1:

```bash
python ros2_relay.py --pose-source map --no-all-scans --log $S/relay-map.log
```

Tab 2:

```bash
python ros2_relay.py --pose-source odom --no-all-scans --log $S/relay-odom.log
```

Each forwards the tools' `$CMD` to the vessel (192.168.8.198:5050 by default) and prints its pose
source first. A tool reads its own relay only, so tab 5 keeps local port 5003 for both sources; the
relay it has left goes on counting it as listening for 10 s. Tab 3:

```bash
python udp_raw_logger.py --pose-source map --out $S/session-map.log
```

Tab 4:

```bash
python udp_raw_logger.py --local-port 5002 --out $S/session-odom.log
```

The rest comes from the CONFIG section at the top of each script: 3 decimals in the relays, port 5001 for the logger, and for the manoeuvre sender
the odom relay, port 5003 and rudder sign -1. Each program prints what it uses at its start.

The two loggers record both sources for every minute of the session, with their windows as video
(`<out>.mp4`).

## 3. Block A: start checks (10 min)

1. **Link:** both relays report `pose 50/s, second pose 50/s, LiDAR 2.0/s, IMU 30.0/s; 1 listening`; both logger
   windows show the vessel.
2. **Clock and IMU push** (`FIELD_SESSIONS_PLAN.md` 2.4, and the rest part of S1-A): the vessel
   at S, bow up the basin, 60 s still, one sharp yaw push by hand, 30 s still. Note the time.
3. **Radio-control override (Q8).** Tab 5 holds the rudder at 50 % with propulsion off, and the
   safety person takes over by radio during the hold:

```bash
python udp_manoeuvre.py --out $S/A-override.log hold --rpm 0 --rudder 50 --duration-s 20
```

Enter starts it. Pass: the rudder goes to 50 %, then follows the transmitter while it is
engaged, and the `hold` ends with the rudder centred. **If the transmitter does not win, no run
of blocks C and D starts with propulsion.**

## 4. Block B: odometry reset and command check (5 min)

**Reset.** The vessel at S, **bow straight up the basin**: the heading of this moment is the path's direction in the runs of block D. The operator resets the odometry (R-1). Then, in a
ROS tab:

```bash
ros2 topic echo --once /odometry/filtered --field pose.pose
```

Pass: position within a few centimetres of zero, orientation `z` near 0 and `w` near 1. In the
odom relay's frame S is then (0, 0) and the basin is x from -5 to 5, y from -2 to 23: the fence
below. The odometry may drift (by how much is not known: on 2026-11-26 it and `/map_odom` differed by 0.9 m and
3 deg, median, after a minute of driving, while `/map_odom` itself jumped by up to 2.5 m), so
**the reset is repeated at S before every commanded run**, after 10 s still at S (those 10 s also
give the drift of both sources since the last reset).

**Command check in the water** (S1a's first check), from S:

```bash
python udp_manoeuvre.py --fence=-5,5,-2,23 --out $S/S1-check-01.log hold --rpm 6 --duration-s 10
```

```bash
python udp_manoeuvre.py --fence=-5,5,-2,23 --out $S/S1-check-02.log turn --rpm 6 --rudder 50 --duration-s 5
```

Pass: the hold runs straight up the basin; the turn reports turning to **starboard** (positive
rudder, sign -1). Otherwise stop: the sign is checked before anything else runs.

## 5. Block C: S1 core (25 min)

All from tab 5 on the odom relay, with the reset at S before each run (block B) and
`--fence=-5,5,-2,23` (margin 1.5 m). Run identifiers `S1-<block>-<nn>`.

**S1-B rudder steps** (4 min). The vessel held at the side (the servo needs no headway); no fence,
since a held vessel sits inside the margin. A phone films the rudder for its timing only (delay and
time to settle); its angle cannot be measured, and full rudder stays the estimated +/-40 deg:

```bash
python udp_manoeuvre.py --out $S/S1-B-01.log steps --rpm 0 --rudder 25 50 100 --repeats 2 --hold-s 4
```

**S1-D full-rudder circles** (18 min, two full turns each). The run-up along the side opposite the
turn: starboard turns start from x = -2.5 (2.5 m left of the centreline), port turns from x = 2.5,
the vessel driven there by radio after the reset at S.

| Run | Command (after the common options) | Model (`FIELD_SESSIONS_PLAN.md` 5.1) |
| --- | --- | --- |
| S1-D-01 | `turn --rpm 12 --rudder 100 --heading-change 720` | radius 5.3 m, 10.0 deg/s; February radio-control turns 2.4-3.9 m, about 19 deg/s |
| S1-D-02 | `turn --rpm 12 --rudder -100 --heading-change 720` | as -01, to port |
| S1-D-03 | `turn --rpm 6 --rudder 100 --heading-change 720 --max-s 240` | radius 5.3 m, 5.1 deg/s, about 155 s with the run-up |
| S1-D-04 | `turn --rpm 6 --rudder -100 --heading-change 720 --max-s 240` | as -03, to port |

For example:

```bash
python udp_manoeuvre.py --fence=-5,5,-2,23 --out $S/S1-D-01.log turn --rpm 12 --rudder 100 --heading-change 720
```

A circle that the fence ends is kept as the largest settled arc. **If time is left** (3 min), a
coast-down from S: `coast --rpm 12 --runup-s 10`, out `$S/S1-C-01.log`.

## 6. Block D: path following by the policy (15 min)

The deployed policy (SAC seed 0) sends rudder and propulsion through the relay. The leg runs from
(5, 2) to (5, 22), straight up the centreline: 20 m, the length of every training leg, which leaves
3 m to the far wall. A shorter leg puts the policy outside its training: its look-ahead point is a
quarter of the path length ahead, and on a 12 m leg a third of the simulated runs missed the goal
(expected result below). The 3 m are not enough for a coast or a turn: **at `goal reached` the
safety person stops the vessel by radio control with reverse** (section 0). No obstacle and no
target; the safety layer runs in shadow (it logs what it would do and changes nothing).

Two settings of the bridge for this block, both on in the CONFIG section at the top of `udp_live_p3.py`; the settings in use are listed in
the terminal at the start (pose source, heading, stop at the goal, rudder sign -1, target hull off, commands sent):

- `--heading received` (the default): the pose at the press of SPACE is placed at the path start, and the
  heading is the odometry's as received, zeroed at the reset with the bow up the pool. The path is straight
  up the pool whichever way the vessel points at SPACE. The pool walls in the last 3 s of scans check it: `walls
  agree within 1.2 deg`, or a warning above 3 deg (reset again). Fallback: `--heading walls`.
- `--stop-at-goal`: once the simulator's goal test passes (within 0.5 m of the goal, or within
  1.25 m of the path's end and 1.6 m of the path), every later command is `$CMD,0.00,0.00`; the
  bridge prints `goal reached` and `summary.json` keeps the decision (`goal_stop_at_decision`).

**Before the first run, the reverse stop is rehearsed once by radio control** (no program in tab 5):
from S up the centreline to about 0.8 m/s, full reverse near mid-basin (y about 12), at least 8 m
from the far wall. The operator calls, and the safety person reverses at the call. Pass: the vessel
stops within 3 m counted from the call (decided 2026-12-27), on a heading the safety person can hold. The
time goes on the run sheet; the loggers record the distance. If it does not
stop within 3 m, block D is not run: nothing else stops the vessel after the goal.

**Everyone keeps clear of the vessel from the moment the bridge's command is entered.** The bridge loads
for 30 s to a minute, then sends zero commands only and shows its checks. When the panel reads
`READY ... PRESS SPACE TO START`, **SPACE** starts the policy, and the vessel drives off within half a
second. The frame is placed at the pose of that moment, so the vessel's placement is looked at once
more before the press.

Before each run: the vessel at S, 10 s still, **the odometry reset with the bow straight up the pool** (it sets the
path's direction), then **about 10 s of waiting**: the reset also sends `/map_odom` to zero, and SLAM needed up to 8 s to put it
back (lab, 2026-12-03). In a map run the bridge refuses `READY` until the two topics have been steady against each other for
10 s, and says so. At SPACE the vessel is within 0.2 m of S and within 10 deg of the path, the words, the
drawing and the wall check on the panel compared with the vessel, the safety person ready.

Odom run (tab 5): x, y and heading from `/odometry/filtered`.

```bash
python udp_live_p3.py --start 5,2 --goal 5,22 --run-id S1-PF-odom-r1
```

Map run: x and y from `/map_odom`, the heading from `/odometry/filtered`. The bridge turns the map's displacement by the
difference of the two headings at SPACE, and refuses `READY` in words without a fresh odometry heading or while `/map_odom` has not settled.

```bash
python udp_live_p3.py --pose-source map --start 5,2 --goal 5,22 --run-id S1-PF-map-r1
```

| Run | x and y | Port |
| --- | --- | --- |
| S1-PF-odom-r1 | odom | 5052 |
| S1-PF-map-r1 | map | 5051 |
| S1-PF-odom-r2 | odom | 5052 |
| S1-PF-map-r2 | map | 5051 |

Both topics are in every run's `telemetry.log`, so every run compares them on the same motion.

**At the end of each run**, once the vessel lies still: 3 s more with the bridge running, for the wall distances; then
Esc; then at once the tape from the pose point (the point that lay on the mark at S) to the goal mark; only then back to S.

Since 2026-12-23 the bridge also sends zeros for the rest of the run, with a large banner and a
bell, when telemetry or the pose is lost for 1.5 s, or when the vessel passes the end of the path
without the goal (`FIELD_CODE_REVIEW_2026-12-23.md`). It only cuts propulsion: the take-over by
radio control is the same as at `goal reached`. **After any take-over, Esc (or SPACE, the pause) before
the transmitter is released.** Esc is the surer: a second SPACE continues the run. A paused run does not
count: Esc, the vessel back at S, a new run with a new run id.

During the run: the operator watches the panel (track against the green path, the command line)
and calls `goal reached` aloud; the safety person takes over at any sign of the vessel heading for
a wall, **at the call, and when the bow passes the y = 21 marks without it**, and stops the vessel
with reverse. After 3 s at rest **Esc** ends the run: the zero commands go out at once, and the program stays open for another
14 to 28 s while the shadow layer works off its queue (it says so, with the decisions left). It is not closed by hand. The tape is taken, and the safety person brings the vessel back to S. Each run
records `p3_runs/<run-id>/display.mp4`.

Pass, per run: the bridge logs decisions 0.49 to 0.60 s apart with every pose fresh; the policy
holds the vessel near the path and the goal stop triggers. Observed: the cross-track error, the
time to the goal, the speed the policy chooses, the distance from the goal stop to the take-over,
and any take-over before the goal (with its reason).

**Expected result (simulation, 2026-12-19).** `static_dynamic_obstacles/tools/diagnostics/pool_leg_sim.py`
runs the leg as the bridge builds it (`p3_bridge.field_scenario`), with the bridge's environment
settings, the deployed policy (deterministic), from rest. After the goal test passes, the plant
continues with the goal-stop command (rudder 0 %, propulsion 0) for up to 60 s. Conditions:
identified plant (10 noise seeds), randomised plant (30, scale 1.0 as in training), start 0.3 m to
either side (3 each), start heading 10 deg to either side (3 each). Results in
`results/field_suite/pool_leg/goal_y22/` (figure `pool_leg.png`); the legs ending at y = 14 (the
leg first planned) and y = 18 in `goal_y14/` and `goal_y18/` for comparison.

| Leg | Goal, identified plant | Goal, randomised | Time to goal | Max. cross-track error | Speed at the goal | Coast after the goal stop |
| --- | --- | --- | --- | --- | --- | --- |
| (5, 2) to (5, 14) | 9/10 | 20/30 | 31 s (23.5-34) | 0.9 m (0.8-3.8) | 0.47 m/s (0.23-0.79) | 9.7 m in 60 s; 14 of 40 reach the wall line, at 0.08-0.12 m/s |
| (5, 2) to (5, 18) | 10/10 | 25/30 | 34 s (29.5-48) | 1.4 m (0.9-2.3) | 0.73 m/s | every run reaches the wall line, at 0.11-0.23 m/s |
| **(5, 2) to (5, 22), this block** | 10/10 | 30/30 | 40 s (34.5-48) | 2.1 m (1.0-2.4) | 0.77 m/s | every run reaches the wall line after 3 m, at 0.40-0.46 m/s |

Medians, with the range in brackets; the wall line is the simulator's navigable boundary, 0.4 m
inside the far wall. All start offsets reach the goal on the 18 m and 20 m legs; on the 12 m leg
one of the six heading-offset runs misses it.

What to expect on the water:
- **A weaving track.** The policy steers hard on an empty leg: mean rudder 50-70 % of full, often
  at the stops, and the track swings 1-2 m about the line (maximum cross-track error about 2 m on
  this leg). The same happens when the leg starts at cruise speed instead of from rest, so it is
  the policy's behaviour on an empty basin leg, not an effect of the start. The speed rises to
  0.75-0.8 m/s in about 10 s and stays there (mean RPM 5.6).
- **`goal reached` at y = 20.7-21.0, about 40 s after the start**, by the end-zone part of the goal
  test (within 1.25 m of the path's end), at 0.74-0.80 m/s. The 20 m leg missed no goal in 52 runs.
  The shorter legs are outside training: the look-ahead point is a quarter of the path length ahead
  (`src/path.py`), 3 m on a 12 m leg against 5 m here, and on the 12 m leg the goal was missed in
  1 of 10 runs on the identified plant and 10 of 30 on randomised plants; the goal test then never
  passes, the goal stop never fires, and the policy drives on to the far wall.
- **In the model, nothing but reverse stops the vessel within the 3 m.** The coast meets the wall
  line 3.1 m after the goal stop at 0.40-0.46 m/s. A full-rudder take-over at `goal reached` meets
  it too, in all 40 runs: at 0.23-0.45 m/s with propulsion 0, at 0.4-0.9 m/s with RPM 6 or 12; a
  full-rudder turn starting at y = 16 still meets a wall in 8 of 40 runs (scratch check, not kept).
  The model's full-rudder turn is about twice as wide as the vessel's at D0 (radius 2.8-3.1 m at
  0.6 m/s), so the real vessel turns tighter, but the margin is not known before S1-D. Reverse by
  radio control stopped the vessel from 0.66 m/s in about 3 s at D0, about 1 m at this speed; it is
  the take-over at `goal reached` (section 0).

**Rehearsal with the bridge itself (simulation, 2026-12-23).** `p3_closed_loop.py`: the simulated
vessel answers the bridge's commands (`p3_bench/closed_loop/`).

- **Start heading.** With the path turned to the vessel's heading, as the bridge did until 2026-12-27, an
  error at S gave 1.15 m of position error by the end of the leg for 3 deg, 1.9 m for 5 deg, and the bridge
  still reported `goal reached`. With the heading measured on the walls the error stays below 0.1 m for a start 5 or 10 deg off.
- **Lost link.** In real time over UDP, link cut 15 s into the leg. Cut for 3 s: the bridge stops the
  run and its zeros arrive once the link is back. Cut for good, vessel holding its last command:
  the zeros cannot arrive and the vessel reaches the wall line at 0.21 m/s. Cut for good, vessel
  going to neutral after 1 s: it coasts and touches nothing. **On a lost link the safety person takes
  over at once.**
- **Decision time** in the same runs: at most 46 ms from the LiDAR line to the command (UTAS laptop).

## 7. Block E and what waits

**End (3 min):** the clock and IMU push again at S (drift over the session); Ctrl+C in tabs 1 to 4;
the vessel's bag copied **whole, with its folder and `metadata.yaml`** (a bare `.mcap` lacks its
index).

Not in this session, for the next booking (`FIELD_SESSIONS_PLAN.md` 5.2): S1-A at three positions
(25 min), S1-C surge (45 min), S1-C2 crash stops, S1-D partial helm and RPM 18,
S1-E zig-zags, and the fit with S1-F at the desk.

If this session runs short, drop in this order: the coast-down; S1-D-04 then S1-D-03 (RPM 6); the
r2 path runs; S1-B. Never dropped: block A with the override test, block B's command check,
S1-D-01 and -02, and one path run per source.

## 8. Afterwards

From the bag (`ros2_relay.py --bag <folder> --pose-source map|odom --pose-decimals 3 --log ...`)
and the session logs:

- **All manoeuvre logs together:** `python calibration_report.py $S/S1-[BCD]-*.log --out $S/calibration`
  (about a minute; run at the pool with `--no-fit`, it shows whether a circle was long enough to
  count while there is still time to repeat it). `report.md` holds the measures beside the present
  model, the fitted parameters with intervals, and the thresholds met.
- **S1:** the circles' steady turn rate, radius and speed loss against the model; the rudder
  steps' delay and lag (S1-B), with the rudder video.
- **Pose source for x and y:** `python position_check.py p3_runs/S1-PF-*` prints, for each topic in each run, the
  end position, its distance from the goal (beside the tape's), the error against the pool walls and the largest jump.
  The reference is the LiDAR's distance to the walls ahead, astern, left and right, at the start and at the end;
  `--pool` takes the measured size of the pool. **The figure that decides is the position error at the end**, the median
  over the four runs, for the two topics; the largest jump comes second. Simulation
  (2026-12-23, `FIELD_CODE_REVIEW_2026-12-23.md`) gives the order: jumps of the size seen on 2026-11-26 cost the
  policy little, a lasting 0.9 m error costs much more. The walls are read to about 0.1 m; a smaller difference between
  the topics decides nothing. The map's turn is taken from one pair of headings at SPACE: 1 deg of error in it moves
  the map's end position by 0.35 m sideways over the 20 m, and counts as the map's error.
- **Heading:** on each path run, the walls' direction in the scans against the received heading shows how good
  the reset was (`start_press.walls.difference_deg`) and how far the odometry's heading drifts to the end; the
  course over ground on a straight stretch against that heading shows an angle of the LiDAR
  mount; the tape shows whether S and the goal lie parallel to the side walls. The pool's own size is
  measured too: the July scans give 14.3 m between the side walls and 26.7 m along.
- **Heading with and without the wall correction** (`--correct-heading`, off in the runs of this session). No extra run is needed:
  the recorded runs are replayed with the option on. Same scans, same poses; only the heading, and x and y with it, differ. On the recording of
  26 November the position across the pool gained from it (median error over 60 s 0.34 to 0.14 m, x and y from the odometry); **along the pool that
  recording decides nothing, so these runs and their tape have to.**

  ```bash
  python p3_shadow_replay.py --logs "p3_runs/S1-PF-*/telemetry.log" --udp-logs "" --tag S1-PF-as-run
  python p3_shadow_replay.py --logs "p3_runs/S1-PF-*/telemetry.log" --udp-logs "" --correct-heading --tag S1-PF-corrected
  python position_check.py p3_bench/shadow_replay/S1-PF-as-run/inproc/* p3_bench/shadow_replay/S1-PF-corrected/inproc/*
  ```

  The line `bridge` of each run gives the position error at the end and the heading error, both against the pool walls; the
  tape to the goal mark is compared with its distance to the goal. The correction's own course is in each run's `summary.json`
  (`heading_correction`: at the end, since the start, largest step, decisions kept and why). The heading error is measured on
  the walls that the correction follows, so it shows that the correction works, not that the walls are right: the position error and the
  tape are the independent figures. A replay shows what the policy would have been told, not how the vessel would have gone.
- **Path following:** cross-track error along the leg, time and speed to the goal, the policy's
  rudder and RPM, against the same leg in simulation from rest.

## 9. Run sheet

| Run | Source | Reset at (time) | Start | End | Notes (take-over, fence, miss at S) |
| --- | --- | --- | --- | --- | --- |
| A-override | odom | — | | | Q8: |
| S1-check-01 | odom | | | | |
| S1-check-02 | odom | | | | turned to: |
| S1-B-01 | odom | | | | |
| S1-D-01 | odom | | | | |
| S1-D-02 | odom | | | | |
| S1-D-03 | odom | | | | |
| S1-D-04 | odom | | | | |
| Reverse stop by radio control | — | — | | | stopped in (s, m): |
| S1-PF-odom-r1 | odom | | | | tape to goal (m): |
| S1-PF-map-r1 | map | | | | tape to goal (m): |
| S1-PF-odom-r2 | odom | | | | tape to goal (m): |
| S1-PF-map-r2 | map | | | | tape to goal (m): |

## Results

| Test | Date | Pass | Numbers and notes |
| --- | --- | --- | --- |
| A Override (Q8) | | | |
| B Reset and command check | | | |
| S1-B | | | |
| S1-D | | | |
| Path following | | | |
| Pose source | | | |
