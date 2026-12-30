# Paper 3 field bridge

The live UDP bridge that runs Paper 3's deployed policy on the Bluefin vessel, with the E1
safety layer in shadow, in control or off, chosen for each run. Design: `static_dynamic_obstacles/planning/FIELD_TRIALS_PLAN.md`
sections 3 and 5; bench items P-9 and P-10 of `planning/FIELD_CALIBRATION_PLAN.md`.
This folder holds only the November 2026 (Paper 3) tools. The July 2026 bridge (`udp_live_rl.py`,
Paper 2 observation) and its modules are in `../STATIC/`, unchanged; the Paper 3 bridge keeps two of
its parts in `p3_link.py` and reads `../STATIC/test_run.py` only for `--test-case`.

| File | Role |
| --- | --- |
| `p3_bridge.py` | Core, no sockets or display: `LiveEnv` (observation adapter), `Policy`, `resolve_command`, `SafetyLayer` (E1, shadow or active), `ShadowRunner` and `shadow_worker`, logging helpers, the stopping-profile table |
| `udp_live_p3.py` | The live bridge: UDP, pose sync, operator stop, display, logs; three zero commands (`$CMD,0.00,0.00`) on any exit unless `--no-send` |
| `p3_link.py` | `PoseSync` (each LiDAR frame paired with its own pose line) and `apply_emergency_stop` (the stop latch per frame), copied unchanged from the July bridge |
| `p3_parity_replay.py` | Bench parity test on simulated test set v4 episodes (P-9) |
| `p3_shadow_replay.py` | Bench shadow session on the July logs, in process and over UDP with `fake_vessel_replay.py` |
| `p3_timing.py` | Run time per decision on this computer (P-10, T-14) |
| `p3_stopping_profiles.pkl` | Precomputed stopping profiles (built by `python p3_bridge.py --build-stopping-table`) |
| `udp_raw_logger.py` | Handshake and raw log only, no decoder, no command; standard library only (data-collection sessions, a new line type such as the IMU's) |
| `pool_walls.py` | The vessel's heading against the pool walls, from the LiDAR scan: the check of the received heading, its source (`--heading walls`), or its correction during the run (`--correct-heading`) |
| `target_hull.py` | The target's hull and 1 m squares for the static obstacles, drawn into the scan around their pillars (`--target-hull`, B-4) |
| `p3_target_hull_study.py` | Bench study of it: real logs without a target, and test set v4 in the simulator |
| `position_check.py` | After a run: `/odometry/filtered` and `/map_odom` against the pool walls, from the run's own log |
| `field_common.py` | Shared by the field scripts: port binding, and a clean stop when a terminal closes |
| `field_script_tests.py`, `p3_stop_tests.py` | Tests, apart from the field scripts: the relay, the manoeuvre sender and the logger; the bridge's automatic stops |
| `udp_manoeuvre.py` | Scripted calibration manoeuvres over the same link (hold, coast, rudder steps, ramp, turn, zig-zag on the measured heading, crash stop with `--allow-astern`, a command sequence from a file); raw telemetry with every `#CMD` on one clock; Ctrl+C, a telemetry watchdog and a time limit send zero commands; standard library only; tests in `field_script_tests.py` (`planning/FIELD_SESSIONS_PLAN.md`, B-2) |
| `p3_bench/` | Bench outputs |

## What the bridge runs

| Item | Setting |
| --- | --- |
| Policy | `static_dynamic_obstacles/runs/sac_formulation_seed0_bl3/best_model.zip`, refused unless its SHA-256 is `993db156...c2bdc8` and its `config.json` agrees with the code (schema `a25-v3-context`, 70 values, propulsion stage 4, recorded constants) |
| Decision rate | one decision per LiDAR frame, 2 Hz |
| Rudder | `100 * clip(a0)`, no limiter (`RUDDER_COMMAND_LIMIT = False`; the bridge refuses to run with it on); vessel sign reversed (`--rudder-sign -1`) |
| Propulsion | `CRUISE_RPM + RPM_DELTA * a1` clipped to 0-12 rpm-units, `S2 = rpm / 24 * 100` (0-50); negative S2 only from a stop |
| Safety layer | `safety_v21.SafetyFilterV21EC(estop_window_s=2.5, use_static_points=False, braking_fallback=False)`, shadow mode by default |
| Stop on the water | the radio-control override, in every session; the E key (full astern) only as a back-up, once a crash stop has worked |

### Observation adapter

`p3_bridge.LiveEnv` is `ASVLidarEnv` itself (a subclass, `env.py` unchanged) with its sensor
models replaced by the supplied frame: the raycast by the measured scan (passed through the
simulator's 1 m dead zone and aft mask, dropout off), the pose estimate and the ego measurement
by the measured ones, the staleness draw by the pose-sync flag. The environment's own
`_perceive` and `_get_obs` then run unchanged: the gate against the map polygon, the 27 pooled
sectors, the 7 boundary rays at the estimated pose, clustering, the tracker, encounter
classification and latch, and the 70-value observation. No physics and no targets are
simulated; the attributes the environment would hold as truth hold the estimate.

Conventions at the field boundary (`frame_to_sensor`):

* pose lines `[ts]A,B,C` are read in the layout of `--pose-map`: `nov2026` (default since
  2026-11-30; x = -B, y = A, heading = -C), the vessel's and the relay's output since November
  2026, or `july` (x = B, y = -A, heading = -C) for the July and February logs; the LiDAR order is
  the same in both;
* the decoder's 720 beams run clockwise from `--lidar-index0-deg` (0 in the July logs), the
  simulator's from dead ahead; the scan is rolled accordingly;
* the decoder's sway is positive to port, the simulator's to starboard: its sign is reversed;
  surge and yaw rate (compass sense, deg/s) pass through;
* `--origin start` (default) anchors the first pose at the path start, as the July bridge did,
  with the telemetry axes taken as the basin's; `--origin map` takes telemetry in the map frame
  up to `--map-rotation` (deg, clockwise) and `--map-offset dx,dy` (kept, not used in the plan since
  2026-12-27);
* `--pose-source map`: x and y from `/map_odom`, the heading from `/odometry/filtered` (`MapPosition`, 2026-12-27). The relay
  sends both; the bridge joins them because only it knows the moment of SPACE. The map's steps are turned by the difference
  of the two headings, fixed at SPACE. A map pose without an odometry heading within 0.05 s is not used,
  and a start needs the two topics steady against each other for 10 s (2 deg, 0.3 m; an odometry reset sends `/map_odom` to
  zero for up to 8 s);
* `--heading received`, with `--origin start` (the default, and the setting for all trials,
  2026-12-27): the odometry's heading as it is, plus `--map-rotation`. The odometry reset, bow up the pool, sets
  the path's direction. The pool walls in the scans are the check (`walls_say`, a warning above 3 deg);
* `--heading walls`, the fallback: the rotation
  from the pose frame to the pool is the median over the last 3 s of wall heading minus received
  heading (`pool_walls.py`), fixed at the start. Of the four values that fit the walls, the one nearest to
  `--map-rotation` (0 by default) is taken, so the pose topic's zero has to point up the pool within 35 deg, or
  `--map-rotation` says roughly how it is turned; the vessel may point any way. The vessel keeps its true heading, and the
  path is straight along the pool;
* `--correct-heading` (2026-12-30, off by default): that rotation is followed from SPACE on, so the drift of the received heading
  is taken out during the run (section "The heading corrected by the pool walls");
* `--pose-point origin` (default, the July assumption) takes the telemetry pose as the
  simulator's vessel reference point; `--pose-point sensor` takes it as the LiDAR's, 0.8625 m
  ahead on the centreline, and moves it back (and removes the lever arm from the sway);
* a frame released without its own pose line is stale: the environment holds the previous pose
  and ego estimate and does not feed the tracker, as its staleness model does; a lost frame
  makes the tracker predict over the whole gap;
* every released frame is processed in order (a backlog is caught up, never dropped), and a
  frame closer than `--min-decision-interval` (0.4 s) to the last decision is logged but not
  acted on, so a faster telemetry stream (P-1) is decimated to the 2 Hz the policy and the
  tracker assume;
* the ego motion (surge, sway, yaw rate) is the difference between the newest pose line and
  the one whose age is nearest `--ego-window-s` (0.5 s, the decision interval), with the
  decoder's conventions and arithmetic (`EgoWindow` in `udp_live_p3.py`, 2026-11-20), not the
  decoder's difference between consecutive lines. At 2 Hz that is the previous line: on the
  19 July logs every frame's ego motion equals the decoder's, and the shadow replay (in process,
  all 19 logs; over UDP loopback, three) gives decisions and shadow decisions equal to the
  2026-11-05 run. At the vessel's 10 Hz stream (the February 2026 logs, `data/test_1-4.log`)
  consecutive lines are 0.1 s apart and the 0.1 m pose is unchanged on 26-62 % of them: the
  decoder's speed read zero on 18-46 % of the frames moving faster than 0.2 m/s, which the
  operator stop takes for "stopped", and peaked at 2.2-2.3 m/s against at most 1.8 m/s over
  1 s. Over 0.5 s the speed's error against the speed over 1 s is 0.08-0.10 m/s RMS (decoder
  0.39-0.44), no moving frame reads zero, and the in-process replay of the four logs passes
  (1,179 decisions). The `HDG` lines (0.01 deg, 10 Hz) are logged but not used: their rate
  follows the pose heading's (slope 0.93-1.01), while their offset from it drifts within a run
  (standard deviation 4-102 deg), so they come from another heading source, not yet identified.

### Safety layer: shadow mode, or in control (D-4)

The layer reads the bridge's environment as its environment interface (estimated pose,
measured ego motion, tracks and encounter contexts, `boundary_polygon`, the gated scan) and is
told the issued command through `observe_issued_command`, in the order of `env.step`. In
shadow mode nothing it decides reaches the vessel: its brake request is cleared, and its model
of its own rudder (`actuators`) is advanced with the command actually issued (the policy's)
whenever its proposal differs. Its plan memory and its stop commitment remain its own, so the
first would-be stop is permanent, as an active stop would be; later decisions then report
`emergency stop`.

By default the layer runs in a worker process (`p3_bridge.shadow_worker`) with its own
`LiveEnv` fed the same frames, so its run time never delays a command; each worker decision
checks that its observation equals the bridge's. `--shadow-inline` runs it in the bridge
process after the command has gone.

`--safety active` puts E1 between the policy and the command, with its brake as full astern
(S2 = -100) above the stop speed and zero below it. It is chosen run by run
(decided 2026-12-27), once a crash stop through `$CMD` has worked on the water (S1-C2); some of its
decisions exceed the 0.5 s interval, and those commands go out late (see Timing).

### Stopping-profile table

The encounter context's slowdown test integrates a stop on the identified hull
(`stopping._profile`), cached per cm/s of measured surge, at about 0.55 s per new value. A
simulation warms that cache over many steps; a bridge starts cold, and surge measured from
0.1 m poses jumps between values. On the July logs this held 32 of 49 decisions over 0.5 s.
`p3_stopping_profiles.pkl` holds the function's own results for 0-300 cm/s in both modes; the
bridge and its worker serve them in the function's place at start-up, after checking a
fingerprint of the sources and constants it depends on (`stopping.py`, `ship.py`,
`emergency_stop.py`, `constants.py`, `bluefin/*.py|*.json` and the stop-test constants) and
recomputing some entries. Only model sources sit at the top level of
`static_dynamic_obstacles/bluefin/`: a script added there changes the fingerprint and the table is
refused (explainers and analyses go in subfolders, as `bluefin/explain/` since 2026-11-25). A key outside the table still goes to the function. After any change
to those sources the bridge warns and runs without it; rebuild with

```bash
python p3_bridge.py --build-stopping-table
```

## Running it

Live, on the shore laptop (one bridge process per run), a case by its name, or a layout without a target:

```bash
python udp_live_p3.py hard_3
```

```bash
python udp_live_p3.py --layout L1
```

### The settings: CONFIG (2026-12-30)

The section after the imports of `udp_live_p3.py` holds the settings of a run, each with its allowed values. Rules:

- The command line wins over CONFIG. A setting that is on is turned off for one run by `--no-target-hull`, `--no-correct-heading`,
  `--no-stop-at-goal`, `--no-record-video` or `--no-send`; `--send` sends although CONFIG says `SEND = False`.
- `--start`/`--goal`, `--layout`, `--case` and `--test-case` replace the case, and the hull is then off (it needs a field case).
  `--server-ip` or `--server-port` replace the pose source, and the local port is 5000 again unless given. `--origin map` takes the map
  source and the received heading.
- CONFIG holds for runs started by hand. `--start-now`, the tests, the replays, the parity check and the closed loop do not read it.
- A wrong value ends the start at once, with the name in CONFIG and the allowed values.
- Without `--run-id` the run is named after the case, with the number after the highest one in the output folder: `hard_3-r1`, `open-r1`
  (a leg by `--start` and `--goal`), `L1-r1`; `RUN_PREFIX` stands in front, `-L` at the end with the safety layer in control.
- The settings in use are printed at the start, `*` marking those from the command line, and kept in `summary.json` (`settings`,
  `from_command_line`). The panel shows the main ones until SPACE.

The procedure on the water is in `POOL_SESSION_S1.md` and `FIELD_TRIALS_SESSIONS.md`. `--pose-source`
reads the relay of that source on this laptop (`ros2_relay.py`), and refuses a relay that sends another
topic. The bridge listens to that relay only, whatever else still streams to its port, and tells it
every 2 s that it is still there.

With `--server-ip` or `--server-port` the link is the July one: the bridge listens on 5000 and sends to 5050 on the
laptop that controls the vessel (`--server-ip`). When the server turns out to be the relay of `/map_odom`, the
bridge warns in the terminal and on the panel that the heading is that topic's (2026-12-30). The command line keeps the July
bridge's (`../STATIC/udp_live_rl.py`) names and defaults for the options both share: `--bind-ip`
(0.0.0.0), `--local-port` (5000), `--server-ip`, `--server-port` (5050), `--test-case`,
`--lidar-index0-deg`, `--rudder-sign`, `--no-pose-sync`, `--pose-wait-s`, the `--estop-*`
options and `--record-video`/`--out-video`/`--video-fps` (the panel video, `display.mp4` in the
run folder, recorded by default here whenever the window is open; `--no-record-video` turns it
off); `--model-path` keeps its name, with the deployed model as its default; `--shadow` is
accepted for `--no-send`. Abbreviated options are refused, so a July option this bridge does
not take stops it at start-up instead of matching a longer option (the July `--shadow` would
otherwise have matched `--shadow-inline`, and commands would have been sent). Not carried over: `--record-log` (every received line is logged to
`telemetry.log` in the run folder), `--fixed-rpm` and the RPM, S2 and
rudder-scale options (the command is resolved as the simulator resolves it), the Paper 2
observation options and the display options.

Geometry, one of: `--scenario <name>` (a set-up by name through `static_dynamic_obstacles/src/setups.py`,
the format `src/test_asv.py` also loads: a field test case, `easy_1` ... `hard_5`, with its target
set-up printed at start-up, or a test set v4 ID),
`--layout L1|L2|L3` (Paper 2's basin layouts, `paper2_set.LAYOUTS`),
`--case <test set v4 ID>` (the simulated twin's map and path, e.g. `P2-L1-HO-FIX-03`),
`--start x,y --goal x,y` (a basin leg), `--test-case N` (the July bridge's cases, read from `../STATIC/test_run.py`).

Shadow session on the bench, against a July log:

```bash
python fake_vessel_replay.py --log 2026-07-03/1.log --port 15050
```

```bash
python udp_live_p3.py --server-port 15050 --local-port 15000 --pose-map july --test-case 1 --heading received --run-id bench-0703-1 --no-send --start-now
```

Keys: SPACE starts the policy, pauses it and continues it (next section); E operator stop (full astern until the measured surge reads stopped, then zero
propulsion), R release after the minimum hold, ESC quit. The key acts only while the bridge
runs and its window has focus; a stop that does not depend on the shore laptop is outside the
bridge. A frame the bridge cannot process is logged and answered with `$CMD,0.00,0.00`.

The start-up takes about half a minute for the imports and as long again for the shadow
worker; START goes out only once both are ready, and again every 2 s until the first line arrives. **On
the water, everyone keeps clear of the vessel from the moment the command is entered.**

### Start, pause and continue: SPACE (2026-12-27)

1. **Before the start** the bridge decides nothing. It sends `$CMD,0.00,0.00` every 0.5 s, logs what it
   receives, and shows its checks on the panel:

   | Check | Passes when |
   | --- | --- |
   | link | the server is heard; with `--pose-source`, the relay has described itself (another topic ends the run) |
   | LiDAR | at least 5 scans in the last 3 s, the last one less than 1 s ago, with at least one return |
   | pose | the last two scans came with a new pose |
   | start mark, `--heading walls` | walls at least 5 m long found in at least 4 scans of the last 3 s; the rotation scatters by at most 2 deg and is within 35 deg of `--map-rotation`; the heading is within 10 deg of the path (`StartKey.HEADING_DEG`, which only limits the start). The angle is said in words, and the vessel, its scan and the path are drawn. The distances to the walls are shown; the position is judged by eye |
   | start mark, `--heading received` | the received heading is within 10 deg of the path's (read before the first SPACE only); the position is judged by eye. A line for information gives the check against the walls: agreement, a warning above 3 deg (the banner says so too), or not read |
   | start mark, `--origin map` | the pose is within 0.2 m and 10 deg of the path's start |

   The layer's mode and whether commands are sent are shown for information. All passed: `READY ...
   PRESS SPACE TO START`. An earlier SPACE is refused, with the missing check named.
2. **SPACE starts.** The frame is anchored at the pose of that moment, not at the first one received.
   The bridge, its tracker and its observation begin with the next LiDAR scan, as an episode does in
   simulation. The press is logged (`start_press` in `summary.json`, `#P3START` in `telemetry.log`):
   the target's release is timed on it.
3. **SPACE pauses.** A zero command goes out at the press, not at the next scan. Perception, tracker and
   decisions go on and are logged with the zero command as the executed one, so that the policy can go
   on without a jump. **It is not a brake**: the vessel coasts. The watchdog, the automatic stops and E
   stay armed. The safety layer cannot brake in a pause.
   On the water a paused run is not continued: Esc, the vessel back on its mark, a new run with a new run id.
4. **SPACE continues**, if the link, LiDAR and pose checks pass. It is ignored after an automatic stop,
   the goal stop or a stop by the layer, and while E holds. After E and R a paused run is still paused.

A held key counts once, and two presses must be 0.5 s apart. A run with a pause is marked in
`summary.json` (`paused`, `pauses`), and the analysis counts it as not valid. A run ended before its
start keeps its folder as `<run-id>-not-started-<time>`, and the identifier stays free.
`--start-now` (bench only) starts at the first LiDAR scan without checks or key, as before this change;
`--headless` needs it.

### The safety layer in control

A slow decision (about 4 % of them on the Ubuntu laptop, at most 1.2 s) also holds back the keys and
the window until it is done; the radio control does not wait. SPACE and Esc are read again before its
command goes out, so the late command is replaced by zeros. The layer was not moved to a thread of its
own: two threads would then change the state the next decision starts from.

The layer may still brake after the goal stop and after the stop past the path's end, but not once the
pose or the telemetry is lost. Its braking ends in zero commands when the measured surge reads stopped
(`--estop-stop-speed`) or after `--estop-max-brake-s` (8 s). This limit belongs to the bridge
(`Bridge.decide`, argument `adjust`): the simulator and its layer have none, and the parity checks run
without it.

A stop by the layer shows `SAFETY LAYER STOP` on the panel and rings the terminal's bell; the run is then
ended with Esc.

### Unexpected line types (added 2026-11-23)

The decoder (`log_parser.BluefinStreamDecoder`) reads four line types: pose, LiDAR scan, `HDG`
and RC. Any other line is skipped, except one in the scan's shape: every `[time][...]` line is
read as a scan. A bracketed line of another kind, such as an IMU record, would make the decoder
raise (values that are not integers, an empty list), which stopped the bridge, or would pass as a
scan when its values are integers (six values stretched to 720 beams). The bridge therefore keeps
from the decoder any bracketed line that is not 720 integers (`--lidar-raw-beams`, 0 for any
length), and catches any decoder error. Such a line is still written to `telemetry.log`, listed
under `other_lines` in the next decision record with the reason, counted in `summary.json`
(`lines_not_decoded`, `decode_errors`, `line_kinds`) and printed once per reason. All 53,058
LiDAR lines of the April, May, July and February logs and the bench runs hold 720 integers, so
the change leaves their decisions unchanged. If a new firmware appends fields to the pose line,
the decoder no longer finds a pose, the bridge makes no decision, and the display shows the
count of pose, LiDAR and other lines received while it waits. The July bridge
(`../STATIC/udp_live_rl.py`, unchanged) still stops on such a bracketed line.

`udp_raw_logger.py` records a session with no decoder at all: the handshake, then every datagram
as received, written to disk before anything reads it, with its arrival time in a CSV beside it.
It prints each new line kind with an example and with what the decoder would do with it (read,
ignored, taken as a scan, decoder error). It needs only Python 3.6 or later and
`field_common.py` beside it. `python field_script_tests.py logger` runs a loopback test with a stand-in
vessel, and `--check <log>` gives the line kinds of a saved log.

```bash
python udp_raw_logger.py --server-ip 192.168.8.198 --out imu_test_1.log
```

## Logs (one clock)

Everything is keyed to the frame's telemetry time (`t_frame`, seconds from the first line; the
vessel's `ts` string kept) and to the bridge's monotonic clock; the header records both clocks
at start. Per run, under `p3_runs/<run-id>/`:

| File | Content |
| --- | --- |
| `decisions.jsonl` | a header (run identifier, checkpoint and config hashes, layer class and options, constants, geometry: boundary polygon, path, panels; arguments; source hashes; git head), then one record per decision: the 720 ranges and the pose, ego and staleness fed to perception, the previous executed action, the 70-value observation by branch, the policy action, the issued command (rudder, rpm, S2, vessel rudder, source, `$CMD` text, sent), the tracker's tracks and the encounter contexts, the raw telemetry pose and its pose-sync age and wait, any unrecognised line received since the last decision (an IMU line would appear here), the operator-stop state, the timings |
| `shadow.jsonl` | one record per decision: branch (`why`), mode, would-change, brake, stop commitment, the command it would issue, the detector's T*, the checked clearances, its plan, its diagnostics (bulky keys dropped unless `--full-filter-trace`), its run time and its lag behind the frame |
| `telemetry.log` | every received line, as received, with `#P3` lines for the commands; readable by `log_parser.py` and replayable by `fake_vessel_replay.py` |
| `summary.json` | counts, pose-sync statistics, the shadow layer's totals (decisions, would-change, first change, stop), operator stops, the panel video's summary |
| `display.mp4` | the operator panel as shown, whenever the window is open (`--no-record-video` turns it off) |

The decision log alone reproduces every shadow decision offline (`ShadowRunner` fed
`decisions.jsonl`; checked in part B of the shadow replay). Target ground truth (D-2), video and
the run sheet are kept outside the bridge.

## Bench results

Measured 2026-11-05 on the development laptop (Intel Family 6 Model 154, 12 logical CPUs,
Windows 11, Python 3.10.11, one native thread). Outputs under `p3_bench/`.

### Parity with the simulator (`p3_parity_replay.py`, P-9)

| Run | Result |
| --- | --- |
| 16 test set v4 episodes (stops, target contacts, interventions, every class, L1-L3, a channel, a null encounter, a no-target leg) x {shadow, active} | **32/32 pass, 1,497 decisions**: observation (all 70 values), policy action, issued command, executed action and the layer's decision (branch, command, brake, stop, plan, every diagnostic) exactly equal; in shadow mode the worker's code path equal too (`parity/ts4_selection16_table/`, with the stopping table; `parity/ts4_selection16/` without it, same result) |
| Simulator reference against the recorded E1 traces of the same episodes (`ts4_final_e1_*`) | 16/16 equal, decision by decision |
| Same 16 episodes x {shadow, active} on the personal laptop (2026-11-14) | 32/32 pass, 1,497 decisions, recorded E1 traces 16/16 equal (`parity/personal_i7_shadow/`, `parity/personal_i7_active/`, with the stopping table) |
| Same 16 episodes x {shadow, active} on the Ubuntu lab laptop (2026-11-25, Python 3.10.11, B-8) | 32/32 pass, 1,497 decisions, every count equal to the UTAS laptop's, recorded E1 traces 16/16 within 1e-9 (`parity/ubuntu_i5_table/`, with the stopping table, at b87cc9bed). The traces are not equal bit for bit: in 2-31 decisions per active run one filter clearance differs in the 15th-17th significant digit (the Linux maths library against the Windows one), with observation, action, command, changed and brake exactly equal, so the trace check compares float diagnostics within 1e-9 (`TRACE_FLOAT_TOL`). A first run at b210f6939, with the table refused (see the stopping-table note), gave the same counts |
| Same on the Ubuntu lab laptop on Python 3.12.3 (2026-11-28, same pins as on 3.10.11) | 32/32 pass, 1,497 decisions, recorded E1 traces 16/16 equal, with the stopping table (`parity/ubuntu_i5_py312/`); the same model hash. Loading the checkpoint saved under 3.10 prints SB3's "Could not deserialize object lr_schedule" (a training-only object; the policy's actions on 256 sampled observations are bit-identical to 3.10.11's). Run time on the same laptop (`timing/ubuntu_i5_py312/`, 61 episodes, 2,590 decisions): command path p50 10.8 ms, p95 17.6 ms; E1 layer p50 47.6 ms, p95 364 ms; against 11.1 / 17.1 ms and 47.7 / 359 ms on 3.10.11 (`timing/ubuntu_i5_table/`) |
| Same on the UTAS laptop on Python 3.12.10 (2026-12-04, python.org build replacing the Store's 3.10.11, same pins) | 32/32 pass, 1,497 decisions, recorded E1 traces 16/16 equal, with the stopping table (`parity/utas_py312/`). Against 3.10.11 on the same laptop: the policy's actions on 256 sampled observations bit-identical, and the 66 decodable field logs (70,217 frames) decoded identically |
| 3 episodes x {shadow, active} with the environment's staleness model on (p = 0.2, 49 stale frames) | 6/6 pass (`parity/stale02/`) |
| Telemetry encoding, full precision | ranges within the 0.05 m quantisation, pose within 5e-7 m; decoded u, v, r against the simulator's motion: slopes 0.91-1.18 (signs agree); a LiDAR-point pose decoded with `--pose-point sensor` recovers the reference point within 5e-7 m |

Not covered by the comparison: lost frames (the simulator never drops one; the gap logic is
the bridge's), the operator stop, and the conversion from real telemetry, which only the
vessel can show (S1-A: stationary at a known pose and heading).

### Shadow session on the July logs (`p3_shadow_replay.py`)

| Part | Result |
| --- | --- |
| A, in process, all 19 July logs (1,085 decisions) | pass: every frame decided, every observation finite and inside the space, one shadow decision per decision, the worker path's perception equal to the bridge's, no errors (`shadow_replay/july_inproc/`) |
| B, UDP over loopback, `fake_vessel_replay.py` -> `udp_live_p3.py` (headless, worker), 2026-07-03 logs 1-3 (133 decisions) | pass: decisions and shadow decisions equal to part A's; the decision log alone reproduces every shadow decision offline (`shadow_replay/july_udp/`). Repeated 2026-11-14 on the personal laptop, bridge on its live port 5000 (`shadow_replay/udp_personal_i7/`): same result, part A and part B equal to the development laptop's. Repeated 2026-11-25 on the Ubuntu lab laptop: part A (19 logs, 1,085 decisions) equal on every field to the personal laptop's; part B with the stopping table (`shadow_replay/udp_ubuntu_i5_table/`) the same, and reproduced offline |

The July runs are open loop for Paper 3: the vessel followed the Paper 2 policy at RPM 12,
about 1.1-1.3 m/s against the deployed policy's 0.56 m/s, with no target. Their shadow
decisions test the pipeline, not the trials.

### Run time (`p3_timing.py`, `p3_shadow_replay.py` part B; P-10, T-14)

Test set v4, 2 episodes per cell (61 episodes, 2,590 decisions, the first of each apart):

| Component | p50 | p95 | p99 | max | > 0.5 s |
| --- | --- | --- | --- | --- | --- |
| observation | 7.4 ms | 23.5 ms | 35.7 ms | 56.6 ms | 0 % |
| policy | 0.8 ms | 2.1 ms | 3.2 ms | 4.3 ms | 0 % |
| command path (observation + policy + command) | 8.4 ms | 25.9 ms | 37.9 ms | 58.7 ms | 0 % |
| E1 layer, one decision | 33 ms | 293 ms | 880 ms | 1.87 s | 1.8 % |
| E1 in the loop (command path + layer) | 42 ms | 302 ms | 890 ms | 1.90 s | 1.9 % |
| shadow worker, frame to decision at 2 Hz | 41 ms | 318 ms | 1.29 s | 7.6 s | 2.5 % |

Personal laptop, 2026-11-14 (Intel Core i7-6600U, 2 cores / 4 logical CPUs, 7.9 GB, Windows 10,
Python 3.10.11; `timing/personal_i7/`), same 61 episodes and 2,590 decisions:

| Component | p50 | p95 | p99 | max | > 0.5 s |
| --- | --- | --- | --- | --- | --- |
| observation | 14.3 ms | 20.7 ms | 25.6 ms | 32.3 ms | 0 % |
| policy | 1.2 ms | 2.0 ms | 2.7 ms | 4.8 ms | 0 % |
| command path (observation + policy + command) | 15.6 ms | 22.1 ms | 27.2 ms | 34.2 ms | 0 % |
| E1 layer, one decision | 60 ms | 480 ms | 872 ms | 1.65 s | 5.0 % |
| E1 in the loop (command path + layer) | 76 ms | 496 ms | 887 ms | 1.67 s | 5.0 % |
| shadow worker, frame to decision at 2 Hz | 75 ms | 783 ms | 2.08 s | 3.67 s | 6.9 % |

Ubuntu lab laptop, the main field computer since 2026-11-25 (Intel Core i5-8350U, 4 cores / 8
logical CPUs, 15 GB, Python 3.10.11, with the stopping table; B-8), same 61 episodes and 2,590
decisions (values not reported are left blank):

| Component | p50 | p95 | p99 | max | > 0.5 s |
| --- | --- | --- | --- | --- | --- |
| command path (observation + policy + command) | 11.1 ms | | 18.4 ms | 20.8 ms | 0 % |
| E1 in the loop (command path + layer) | 59 ms | 371 ms | 697 ms | 1.18 s | 3.9 % |
| shadow worker, frame to decision at 2 Hz | | | 1.16 s | 2.28 s | 4.5 % |

July logs over loopback UDP (130 decisions): observation p99 75 ms (real scans hold about 550
returns); frame release to `$CMD` sent p50 34 ms, p99 79 ms; LiDAR line to sent (pose-sync
wait included) p99 86 ms; E1 layer p50 149 ms, p95 1.55 s, p99 2.06 s; the worker fell up to
13 s behind the frames and caught up after each run. Personal laptop (`shadow_replay/
udp_personal_i7/`, bridge on port 5000): observation p99 80 ms; frame release to `$CMD` sent
p50 34 ms, p99 85 ms; LiDAR line to sent p50 39 ms, p99 92 ms, max 103 ms; E1 layer p50 83 ms,
p95 759 ms, p99 962 ms. Ubuntu lab laptop with the stopping table (`shadow_replay/
udp_ubuntu_i5_table/`): observation p99 46 ms; LiDAR line to sent p50 21 ms, p99 51 ms, max
54 ms. Without the table (its first run) the observation p99 was 199 ms and LiDAR line to sent
p99 203 ms: the cold stopping cache, which the table removes.

**T-14.** The command path meets it with a wide margin: p99 about 0.09 s from the LiDAR line
to the command, against 0.5 s. **E1 in the loop does not**: its p99 is 0.89 s on test-set
streams and 2.06 s on the July logs. On the Ubuntu lab laptop, the main field computer, the
command path p99 is 18 ms and the LiDAR line to sent p99 51 ms; E1 in the loop p99 is 0.70 s
(3.9 % of decisions above 0.5 s), lower than the personal laptop's at every percentile but
still above the interval. Shadow mode is unaffected, because the worker runs it
off the command path and its decisions do not depend on when they are computed. The
vessel-link latency is not in these figures: the bench has no vessel.

## The target's hull drawn from its pillar (B-4, 2026-12-28)

`--target-hull` (`target_hull.py`): the pillar is found in the scan and a hull of 1.48 x 0.65 m drawn around it, before the sensor model and
perception. Off, nothing changes: parity 32 of 32, and the decisions of five closed-loop runs equal those of the program before the change.

Test set v4 in the simulator, the 421 episodes with a constant-speed target, the LiDAR seeing the pillar only
(`p3_target_hull_study.py episodes`, `p3_bench/target_hull/b4.json`). "Losses as in July": the pillar missing from the scan as often, by
range, as the black obstacles in July 2026.

| Pillar 0.4 m | Success | Target collisions |
| --- | --- | --- |
| always found, hull drawn | 0.886 | 0.052 |
| always found, no hull | 0.846 | 0.074 |
| losses as in July, hull drawn | 0.827 | 0.119 |
| losses as in July, no hull | 0.793 | 0.143 |

- The hull raises the success in both (paired test, p = 0.01 and 0.02). The fall in target collisions is not significant (p = 0.15 and 0.05).
- **Finding the pillar matters more than drawing the hull:** with July's losses the hull does not bring back what the losses cost.
- With a 0.35 m pillar: 0.884 / 0.050 always found, 0.824 / 0.121 with the losses.
- The drawn hull: centre within 0.08 m and heading within 6 deg in 95 % of the decisions with the pillar found; no hull on a static
  obstacle. While kept, 95 % within 0.34 m, and up to 3 m when the target turned or stopped unseen.
- The 15 field cases in closed loop (`p3_closed_loop.py --pillar 0.4 --target-hull`, 5 repeats) do not show a gain: 68 of 75 at the goal with
  the hull, 69 without, 70 with the whole hull visible; with the losses 62 and 60. No hull on a static obstacle in 525 runs, 225 of them
  with a pillar 0.8 m beside the target's line.
- Real logs without a target, two scans a second, each read with all 15 cases: no hull in the 19 logs of July 2026 (32,550 readings). In 9 raw logs of February
  and November 2026, two of 135 pairs of log and case gave one. Both objects moved against the pool walls as well: something
  moving in or beside the pool, not a static obstacle. The rules were adjusted on these same logs, so they are no independent test.
- Time per scan on the UTAS laptop: 7 ms on average, 10 ms at most (461 real scans), 12 ms with three squares; the decision interval is 0.5 s.

### The static obstacles' squares

The same option draws a 1 m square around each static pillar found near a layout mark (`target_hull.Square`; guide, section 5.10). The ten
medium and hard field cases in closed loop, 10 repeats each, both ships from rest, target and obstacles of the same pillar size
(`p3_closed_loop.py --pillar 0.4 --static-pillar 0.4 --target-hull --repeats 10`; `p3_bench/closed_loop/squares_*.json`). Contacts with
an obstacle are with the pillar itself.

| Seen by the LiDAR | Drawn | Goal, of 100 | Contact obstacle / target / basin edge | 1 m square touched, runs |
| --- | --- | --- | --- | --- |
| 1 m obstacles, whole hull | nothing | 92 | 8 / 0 / 0 | 8 |
| pillars 0.4 m | hull and squares | 97 | 1 / 2 / 0 | 5 |
| pillars 0.25 m | hull and squares | 95 | 2 / 2 / 1 | 18 |
| pillars 0.5 m | hull and squares | 89 | 8 / 2 / 1 | 14 |
| pillars 0.4 m | hull only | 75 | 15 / 10 / 0 | 47 |
| pillars 0.4 m | nothing | 79 | 13 / 7 / 0 | 50 |
| pillars 0.4 m, losses as in July | hull and squares | 77 | 5 / 17 / 0 | 6 |
| pillars 0.25 m, losses as in July | hull and squares | 76 | 4 / 19 / 1 | 7 |
| pillars 0.5 m, losses as in July | hull and squares | 76 | 3 / 21 / 0 | 4 |
| pillars 0.4 m, losses as in July | hull only | 76 | 6 / 17 / 0 | 16 |
| pillars 0.4 m, losses as in July | nothing | 71 | 3 / 25 / 0 | 14 |

Runs not in the last columns ended beside the goal. The 98 of 100 of `results/field_suite/static_pillars/` comes from the simulator alone;
through the bridge the same cases with 1 m obstacles give 92, and 96 with the true speeds in place of the bridge's estimate (a difference
that chance could explain).

- **With every pillar detected the squares bring the result back** to that of 1 m obstacles: 97 against 75 without them (paired test, p < 0.001).
- **With July's losses they do not raise the success** (77 against 76). Most failures left are contacts with the target, whose pillar is
  missing from too many scans. The own hull enters a 1 m square less often (6 against 16 runs, p = 0.02).
- Place of the squares: 0.03 m from the pillar in the median, within 0.06 m in 95 % of the decisions with the pillar in the scan and 0.11 m
  without, 0.35 m at most.
- Found 1 s after the release in the median with full detection, and always; with July's losses after 5 s in the median, and 7 to 9 % never.
- No exchange in 800 runs with squares: no square on the target, no hull on a static pillar.
- Pose frame turned by 3 deg, July's losses, 0.4 m: 58 and 64 of 100 with the drawing, 55 and 66 without; still no exchange.
- Real pillars of July 2026: 16 logs, marks set 0.5 m beside the 46 pillars in the scans. All 46 found, no hull drawn, the
  square 0.08 m from the pillar in the median and 0.21 m in 95 %, steps of 0.2 m at most. The gain of the following was chosen on
  these logs. The layouts that these logs name do not match: most of the pillars stand 1 to 2 m from the nearest mark,
  where they would get no square.

### All ten scans a second for the hull and the squares (2026-12-29)

The LiDAR gives ten scans a second and the policy decides on two. With `ros2_relay.py --all-scans` (the CONFIG of the relay) the eight between go to the search for the
pillars and nowhere else (guide, section 5.10). The decisions keep their times, number and measured scans.

**The hull is in view more often; the runs do not succeed more often.** The 15 field cases in closed loop, target and obstacles as 0.4 m
pillars, the same seeds at both rates (`p3_closed_loop.py --pillar 0.4 --static-pillar 0.4 --target-hull --scans 10`;
`p3_bench/closed_loop/scans_*.json`, the two-scan rows without losses, and with July's, for medium and hard in `squares_p0.4_*.json`):

| Pillars missing from the scan | Repeats | Goal, 2 scans/s: easy / medium and hard | Goal, 10 scans/s | Hull drawn after the first sighting, 2 / 10 scans/s |
| --- | --- | --- | --- | --- |
| never | 0-9 | 49 of 50 / 97 of 100 | 48 of 50 / 97 of 100 | 84 / 85 % |
| never | 10-29 | 94 of 100 / 180 of 200 | 93 of 100 / 189 of 200 | 85 / 85 % |
| as in July, each scan on its own | 0-9 | 39 of 50 / 77 of 100 | 43 of 50 / 76 of 100 | 70 / 81 % |
| as in July, in runs | 0-9 | 39 of 50 / 71 of 100 | 41 of 50 / 67 of 100 | 63 / 74 % |
| as in November, each scan on its own | 0-9 | 48 of 50 / 85 of 100 | 48 of 50 / 92 of 100 | 80 / 86 % |
| as in November, in runs | 0-9 | 49 of 50 / 88 of 100 | 49 of 50 / 82 of 100 | 76 / 85 % |
| as in November, in runs | 10-29 | - / 165 of 200 | - / 165 of 200 | 73 / 83 % |

- With losses 661 of 800 runs reach the goal with two scans a second and 663 with ten; without losses 420 and 427 of 450. No row differs
  by more than chance (paired test, p = 0.12 or more). The share of decisions with the hull includes the time after the target has passed.
- **"In runs"**: in D0-6 a lost pillar mostly stayed lost for seconds. At 6-8 m it was in 0.38 of the scans and in one of five or more for
  0.70 of the decisions; losses that were independent from scan to scan would give 0.91. The rows with independent losses are therefore too favourable.
- Repeats 10-29 were added after the first results, for two reasons: 48 of 50 in the easy cases, one less than before, and 12 contacts with
  an obstacle in place of 2 with November's losses in runs. Neither came back at that size (93 against 94 of 100; 12 against 7 contacts).
  In the six runs looked at, the square lay within 0.14 m of the pillar well before the contact: the policy saw it and steered too close.
- No hull on a static obstacle and no square on the target in any run.
- **The real target of D0-6** (0.25 m cylinder, 26 November; `p3_bench/target_hull/d0_6_target.py`), five stretches in which it went straight: hull
  in 0.55 of the decisions instead of 0.52. In the two stretches with the pillar in half of the scans or fewer, 0.41 for 0.34 and 0.45 for 0.38, first drawn after 8.0 s at the
  latest instead of 9.3 s, and 10.9 s instead of 14.0 s. In the last stretch the target all but stood still, so no hull is right; two scans a second drew one in 0.11.
- **Real logs without a target.** July 2026 (two scans a second): no hull, as before. November, ten scans a second: one hull, in D0-6, on
  an object that also gets one with two. February 2026 (`data/test_1` to `test_4`): hulls in two logs, on objects that move against the
  pool walls as well; ten scans a second see such objects sooner and further away, up to 10 m.
- **A scan between is left out while the received heading is off by more than 2 deg** against the pool walls. Without this rule D0-2 gave two
  hulls on things at rest: the vessel turned on the spot and its heading drifted by up to 13 deg. The rule was made on that log; the February
  logs, read afterwards, gave the same with and without it.
- **Time on the UTAS laptop** (the live program in real time with its window, `hard_4`, sockets in memory; three runs each of 58 decisions): the
  command leaves 18 ms after its scan has arrived in the median, 22 to 23 ms in 99 %, with two scans a second as with ten (single commands up to 56 ms at two and 54 ms at ten). Without
  the drawing 8 ms. Each scan between takes 8 ms, 14 ms in 99 %, 22 ms at most, while nothing else waits.

Not run yet, for lack of ROS and of a usable UDP port on the UTAS laptop. On the Ubuntu laptop, in this order:

1. The tests on real sockets: `python p3_stop_tests.py`, then `python field_script_tests.py`.
2. The relay from the recorded bag: the LiDAR lines have to be the same as without `--all-scans`, with about four SCAN lines to each.

   ```bash
   python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --pose-source map --pose-decimals 3 --all-scans --log all_scans_bag.log
   ```

3. The relay live, vessel on its stand. Its report has to show about `LiDAR 2.0/s, scan between 8.0/s`.

   ```bash
   python ros2_relay.py --pose-source odom --log relay-odom.log
   ```

4. The bridge on it without sending. Before SPACE the panel has to say `hull and squares from 10 scans/s`; with the relay restarted with
   `--no-all-scans` it has to warn. The time to the command is `release_to_sent` in `decisions.jsonl`, that of the scans between `seconds_between`.

   ```bash
   python udp_live_p3.py medium_1 --no-send --run-id lab-all-scans
   ```

## The heading corrected by the pool walls (`--correct-heading`, 2026-12-30)

Off by default, and not in the trial commands: the heading source is chosen after the calibration sessions. Without the option every
decision is the same as before (parity 32 of 32; 64 comparisons on the recorded logs). Figures: `p3_bench/heading_correction_20261230/RESULTS.md`.

On 2026-11-26 the odometry's heading drifted by 3.3 deg in 60 s (median; 95 % 10.7 deg), and its x and y with it. With the option,
`pool_walls.WallCorrection` follows the rotation between the received heading and the walls: once per decision, on the scan as measured, before a hull or
a square is drawn, by the median of the last six decisions.

- **The start is that of `--heading walls`,** whichever `--heading` is given: `READY` needs the walls, and a reset with the bow
  off the pool's axis is corrected as well. The rule of 2026-12-27, that the reset sets the path's direction, holds without the option.
- **x and y from the odometry** are steps along its own heading, so they are turned as well, about the vessel's present place: no
  jump. **From `/map_odom`** they do not follow the odometry's heading: only the heading is corrected, and surge and sway are resolved along it.
- **Surge, sway and yaw rate** never contain a change of the correction.
- **Kept** as it is while the scan shows no walls, fewer than 4 of 6 scans did, the readings scatter by more than 8 deg, or the pose is stale. The
  panel then shows `KEPT` with the reason. Not caught: four of six readings wrong by less than
  8 deg, or six in a row wrong by more that agree with each other.
- **Logged** per decision (`heading_correction`: `deg`, `since_start_deg`, `reading_deg`, `problem`) and in `summary.json`.

| Closed loop, 15 field cases, 20 repeats | Goal, off | Goal, on |
| --- | --- | --- |
| no drift | 257 of 300 | 262 (within chance) |
| 3.3 deg in 60 s | 268 | 263 (within chance) |
| 10.7 deg in 60 s | 243 | 262 (p = 0.007; boundary contacts 15 to 1) |
| 10.7 deg in 60 s, x and y from the map | 251 | 271 (p = 0.002; target contacts 34 to 19) |

It helps against the large drifts, not against the typical one. It costs 9 ms per decision on the UTAS laptop and about 12 ms on the Ubuntu laptop.

On the whole recording of 2026-11-26 (`p3_bench/ubuntu_heading_correction_20261230/RESULTS.md`), change over 60 s:

| Against the pool walls | Off | On |
| --- | --- | --- |
| Heading, median / 95 % / largest | 3.28 / 11.18 / 21.02 deg | 0.33 / 1.28 / 5.11 deg |
| Position across the pool, x and y from the odometry, median | 0.34 m | 0.14 m |

Along the pool the recording does not decide it, because few scans see both ends.

## Open items

| Item | Finding | Consequence |
| --- | --- | --- |
| E1 run time (T-14) | p99 0.89-2.06 s per decision, above the 0.5 s interval | active mode (`--safety active`) misses the 2 Hz on some decisions; on the Ubuntu shore laptop p99 0.70 s, about 4 % of decisions above 0.5 s, at most 1.2 s. Accepted for the runs with the layer in control (2026-12-27) |
| Phantom tracks | on the July logs (no target), 42 % of decisions carry a dynamic track; 61 % of these lie within 1 m of the map boundary or outside it, 35 % elsewhere, 4 % near a panel; median speed 0.23 m/s, p90 0.65 m/s. They reach the target branch, and the shadow layer would commit a stop in 15 of 19 replays (as early as decision 2, on a phantom 3.3 m away given 1.08 m/s) | most look like basin-wall returns surviving the gate under the start-anchored map frame and 0.1 m / 0.1 deg poses; the S2-C dress rehearsal measures what is left (T-15). **Tested 2026-12-27** on the same logs with the frame turned by the walls' heading: 37.5 % instead of 42.4 % of 1,085 decisions, the layer's stops unchanged (15 of 19). The frame explains a small part only: in the logs whose rotation is 5 deg or more the share falls from 40 to 28 %, in the others it stays (46 %) (`p3_shadow_replay.py --heading walls`, `p3_bench/shadow_replay/walls_on_20261227` and `walls_off_20261227`) |
| Telemetry resolution (P-1, O-2) | at the July resolution (pose 0.1 m and 0.1 deg at 2 Hz, ego by pose differences), the observation moves from the simulator's on average by 0.11-0.16 (ego), 0.03-0.09 (path), up to 0.40 (target) and 0.53 (context), in normalised units | higher pose resolution, or an ego estimate from the IMU, before the trials. The rate itself is set on the vessel: the July logs carry frames exactly 0.5 s apart by the vessel's own time stamps, with `hey` lines and no `HDG` or RC lines; the February logs (radio-controlled) 0.1 s apart, with `HDG` and RC lines and no `hey`; a receiver cannot thin a stream that regularly or remove line types, so the difference is the onboard program's mode or setting. Since 2026-11-20 the ego estimate spans the decision interval at either rate (`--ego-window-s`) |
| Pose point | the July bridge took the telemetry pose as the vessel reference point; whether the localisation reports the LiDAR's (0.86 m ahead) is not established | settle at S1-A, then `--pose-point` |
| Map frame | `--origin start` alone assumes the telemetry axes are the basin's; in the July logs they were off by 3 deg or more in 9 of 19, up to 22 deg (the walls against the received heading at the start). In simulation (4 cases, vessel tilted by -5, 0 and 5 deg, `p3_closed_loop.py --frame-turn 10`), a pose frame turned by 10 deg gives 7 of 12 goals and position errors up to 3.9 m with the received heading, and 11 of 12 and 0.09 m with the walls, the same as with an ideal pose | the odometry reset with the bow up the pool, checked against the walls; `--heading walls` as fallback; the position still depends on the start mark |
| UDP ports on this laptop | UDP 5000, 5001 and 5050 are held by system services (`nidmsrv.exe`, `lktsrv.exe`, `svchost.exe`); the July bridge listened on 5000 | free ports, or another laptop, before a session; UDP itself is blocked on this laptop's network (UTAS). Personal laptop (2026-11-14), the shore laptop for the link to the laptop that controls the vessel: 5000 free, 5050 held by `svchost.exe` (CDPSvc), which affects only a fake vessel on the same machine; UDP not restricted on its networks; step 6 of `UDP_BENCH_HANDOVER.md` not run (the link is not between two bench laptops; loopback taken as the bench test); the link is first tested at step 7, at the next basin booking, with the July ports |
| Operator stop | the E key acts only while the bridge runs and has focus, and waits for a slow decision of a safety layer in control | the radio-control override is the main stop in every session |
| Active stop | full astern (S2 = -100) | first tried by the crash stops S1-C2 on the water, without a bench test (2026-12-27, T-12); the radio control is the main stop |
| Target's hull and static squares (B-4) | checked in simulation and on logs without a target only; no scan of the target's pillar exists; the squares need each pillar within 0.8 m of its mark | first run with the target: the outline against the target, and the pillar's side measured |
| Target footprint (D-1) | the tracker's admission gates and the layer's hull completion assume a target of the own ship's size | measure the real target's detected footprint on the bench |
| Start-up | about 30 s of imports, and as long again for the worker; the stopping table removes the cold-cache delays | start the bridge before the vessel is released |
