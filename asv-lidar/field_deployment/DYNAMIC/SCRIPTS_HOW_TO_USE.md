# Field deployment scripts: how to use each one

A short reference for every script in `field_deployment/DYNAMIC/`: what it is for, when it is
used, the command, the options that matter and what it writes. The detail (design, checks,
measured figures) is in `FIELD_SCRIPTS_GUIDE.md`, `README_P3_BRIDGE.md` and the code documents
under `documentation/`.

Every command runs from this folder, with the project's Python (`python`, 3.12):

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

Each script prints its full option list with `--help`.

Field programs run in the system's own terminal, never in the Terminal panel of the Claude app: a
tab closed there kills the program before it can send its zero commands.

## 0. Overview

| Script | Use | When |
| --- | --- | --- |
| `ros2_relay.py` | the vessel's ROS 2 topics to the tools as raw-log lines over UDP; commands forwarded to the vessel | every session |
| `udp_raw_logger.py` | records the stream unchanged, with a live window | every session |
| `udp_manoeuvre.py` | scripted calibration manoeuvres (exact commands at exact times) | calibration |
| `udp_live_p3.py` | the Paper 3 bridge: the deployed policy on the vessel | path following, dress rehearsal, trials |
| `log_replay_view.py` | replays a saved log in the live window | after a session |
| `fake_vessel_replay.py` | a stand-in vessel streaming a saved log over UDP | bench tests |
| `ros2_relay_check.py` | a relay log against the vessel's own log | after a relay session |
| `ego_estimate_check.py` | the bridge's own-motion estimates against a reference | pose and IMU studies |
| `p3_parity_replay.py` | the bridge against the simulator, decision by decision | bench, after code changes |
| `p3_shadow_replay.py` | the bridge with the safety layer on saved logs: the July ones, or a run's own `telemetry.log`, with and without `--correct-heading` | bench, after code changes; after a session |
| `p3_timing.py` | the bridge's run time per decision | bench, on a new computer |
| `p3_closed_loop.py` | the bridge steering the simulated vessel, on the pool leg and the 15 field cases (`--cases`, `--repeats`, `--heading-error`, `--drift`); `--live` runs the whole program over UDP in real time, `--link-down 15 18` cuts the link | bench, after code changes |
| `p3_target_hull_study.py` | the target's hull and the static squares drawn from their pillars: on real logs without a target (`logs`; `--scans 10` for recordings with every scan), and on test set v4 in the simulator (`episodes`) | bench, after changes of `target_hull.py` |
| `position_check.py` | after path runs: each topic's position against the pool walls, its largest jump, and the error of the bridge's heading: `python position_check.py p3_runs/S1-PF-odom-r1` |
| `p3_disturbance_study.py` | the same rehearsal with pose jumps, a lasting pose shift or false moving tracks (about 10 minutes for the full study) | bench, pose-source and tracking studies |
| `calibration_report.py` | manoeuvre logs to measured behaviour, a fitted vessel model and the thresholds (`calibration_report.py $S/*.log --out $S/calibration`; `--no-fit` for the measures alone; tests in `calibration_tests.py`) | after a calibration session |
| `trial_analysis/*.py` | trial logs to the Paper 3 tables and claim verdicts | after the trials |
| `p3_bridge.py`, `p3_link.py`, `target_hull.py`, `log_parser.py`, `telemetry_view.py` | modules used by the scripts above | not run directly |

### Ports

Only one program may receive on a port. Before starting one, nothing is listening on it:

```bash
pgrep -af "udp_|ros2_relay|fake_vessel"
```

```bash
ss -lunp | grep -E ":(5000|5001|5002|5003|5050|5051|5052)\b"
```

| Port | Who |
| --- | --- |
| 5050 | the vessel's command and stream port (on the vessel-control computer) |
| 5000 | a tool on the direct link to the vessel (one at a time) |
| 5051, 5052 | relays (map and odom pose sources) |
| 5001, 5002, 5003 | tools on the relays (`--local-port`) |
| 15000-15099 | bench tests only, never the live ports |

### Typical session

```
tab 1  ros2_relay.py      --pose-source map|odom  --log <folder>/relay.log
tab 2  udp_raw_logger.py  --out <folder>/session.log
tab 3  udp_manoeuvre.py   (calibration)  or  udp_live_p3.py  (policy runs)
```

What stands in no command comes from the CONFIG section at the top of each of these four scripts: plain names with the allowed values
beside them. An option in the command replaces CONFIG for that run only. The logger and the manoeuvre sender use CONFIG's relay and
port unless `--server-ip` or `--server-port` is given; then they go to the vessel's own link, port 5050 and local port 5000, as before.
CONFIG is part of a tracked file: a change on the field laptop has to be committed or put back before the next `git pull`.

The plans: `POOL_SESSION_S1.md` (next pool session), `FIELD_TRIALS_SESSIONS.md` (trials).

## 1. Live tools

### 1.1 `ros2_relay.py`: the ROS 2 relay

Subscribes to the vessel's topics (pose, `/scan`, `/imu/data_raw`) on the shore laptop and serves
them to the tools as the vessel's raw-log lines: a tool sends `START` to the relay's port, the
relay answers `hey` and streams. Several tools can listen at once. A tool's `$CMD` datagrams are
forwarded to the vessel (`--vessel`, 192.168.8.198:5050 by default).

Needs ROS 2 loaded, in the same tab:

```bash
source /opt/ros/jazzy/setup.bash
```

```bash
export ROS_DOMAIN_ID=0
```

Live:

```bash
python ros2_relay.py --pose-source odom --log pool/relay-odom.log
```

| Option | Meaning |
| --- | --- |
| `--pose-source map` / `odom` | `/map_odom` (SLAM map of the pool; jumps) or `/odometry/filtered` (smooth; zero at the odometry's last reset). The other pose goes along as a second line (`ODOM,` or `MAP,`) |
| `--pose-topic` | any other `nav_msgs/Odometry` topic (overrides `--pose-source`) |
| `--pose-decimals` | decimals of the poses (CONFIG: 3, finer than the vessel's 0.1 m; 1 for a bag or a bench port) |
| `--listen-port` | where tools send `START` (by default 5051 for map, 5052 for odom; 5000 and 5050 refused) |
| `--vessel IP:PORT` | where `$CMD` goes (192.168.8.198:5050; `""`, and by default a `--listen-port` of 15000 and up: nowhere) |
| `--all-scans`, `--no-all-scans` | (CONFIG: on; off for a bag or a bench port) also the scans between the LiDAR lines, under a name of their own (`SCAN`): for a run with the bridge's `--target-hull` |
| `--lidar-hz` | LiDAR lines per second (2; 0 for every scan, 10 Hz: for logs only, never for a run of the bridge) |
| `--imu-hz` | IMU samples per second (10; 0 for all, -1 for none) |
| `--log FILE` | every line also written here (appended), after a `#RELAY,{...}` line naming the source |

Prints its pose source, then every 10 s the rates (`pose 50/s, second pose 50/s, LiDAR 2.0/s, IMU 30.0/s`), the
number of listening tools and the commands forwarded. With no pose it names `ROS_DOMAIN_ID` to
check. Ctrl+C stops it.

A run with the target's hull and the static squares needs every scan, which is what CONFIG sends.

Offline, a recorded bag to a raw log (no network):

```bash
python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --pose-source map --pose-decimals 3 --log bag-map.log
```

A bag folder (with `metadata.yaml`) or a bare `.mcap` file. Self-test, no ROS needed:

```bash
python field_script_tests.py relay
```

### 1.2 `udp_raw_logger.py`: the raw logger

Sends the handshake and writes every datagram unchanged; never decodes on the way to the file and
never sends a command, so an unknown line cannot stop it. Shows a window (track, heading, LiDAR)
and records it.

On the odom relay (CONFIG), or with `--pose-source map` on the other:

```bash
python udp_raw_logger.py --out pool/R1.log
```

On the direct link to the vessel:

```bash
python udp_raw_logger.py --server-ip 192.168.8.198 --out pool/D1.log --duration-s 120
```

| Option | Meaning |
| --- | --- |
| `--out FILE` | the log (an existing name gets `_2`, `_3`, ...) |
| `--pose-source map` / `odom` | the relay to record |
| `--local-port` | this logger's port (CONFIG: 5001); a second logger at the same time takes 5002 |
| `--duration-s N` | stop after N s (0: until Ctrl+C) |
| `--no-render` | no window |
| `--no-record-video` | no `<out>.mp4` |
| `--pose-map` | how the window reads poses (`nov2026` default; the recording is raw either way) |
| `--no-summary` | no line-kind table (very fast streams) |

Writes `<out>`, `<out>.arrivals.csv`, `<out>.meta.json` and `<out>.mp4`. Ctrl+C stops it; each
datagram is on disk when it arrives. Closing the window does not stop the recording.

Line kinds of a saved log, and the self-test:

```bash
python udp_raw_logger.py --check pool/R1.log
```

```bash
python field_script_tests.py logger
```

### 1.3 `udp_manoeuvre.py`: scripted manoeuvres

Sends exact `$CMD` rudder and propulsion values at exact times and logs the raw telemetry on the
same clock. Enter in the terminal starts the manoeuvre once telemetry flows; Ctrl+C, the watchdog
(1.5 s without telemetry), the time limit and the fence all end it with the zero command.

```bash
python udp_manoeuvre.py --fence=-5,5,-2,23 --out pool/S1-D-01.log turn --rpm 12 --rudder 100 --heading-change 720
```

Common options (before the manoeuvre name):

| Option | Meaning |
| --- | --- |
| `--pose-source map` / `odom`, `--local-port` | the relay and this tool's port (CONFIG: odom, 5003) |
| `--server-ip`, `--server-port` | the direct link instead: the vessel at 5050 with local port 5000 |
| `--rudder-sign` | vessel rudder = sign x rudder (CONFIG: -1, confirmed) |
| `--fence=XMIN,XMAX,YMIN,YMAX` | the basin in the pose frame; written with `=`; stops 1.5 m from an edge |
| `--out FILE` | the log |
| `--dry-run` | log the commands, send none |
| `--allow-astern` | permit negative S2 (only after the astern test) |
| `--no-render`, `--no-record-video` | no window, no video |
| `--max-s`, `--watchdog-s` | time limit (180 s), telemetry watchdog (1.5 s) |

Manoeuvres (rudder in % of full, positive to starboard; RPM 0-24, cruise 6):

| Manoeuvre | Example | Does |
| --- | --- | --- |
| `hold` | `hold --rpm 6 --rudder 0 --duration-s 10` | a constant command |
| `coast` | `coast --rpm 12 --runup-s 10` | run-up, then zero propulsion (`--coast-s`, 20 s) |
| `steps` | `steps --rpm 0 --rudder 25 50 100 --repeats 2 --hold-s 4` | rudder steps 0, +a, 0, -a, 0 (`--reversal` adds +a, -a) |
| `ramp` | `ramp --rpm 0 --rate 10 --to 100` | rudder ramp at `--rate` %/s |
| `turn` | `turn --rpm 6 --rudder 50 --duration-s 5` | run-up, then a fixed rudder until `--heading-change` or `--duration-s`; reports the side turned |
| `zigzag` | `zigzag --rpm 12 --delta 20 --psi 20 --switches 2` | zig-zag switching on the measured heading |
| `stop` | `stop --rpm 12 --allow-astern` | crash stop, full astern until stopped (after the astern test only) |
| `sequence` | `sequence --file seq.csv` | commands from a CSV (`t_s, rudder_pct, rpm`) |

Writes `<out>` (telemetry with `#CMD` and `#MAN` lines), `<out>.arrivals.csv`,
`<out>.commands.csv`, `<out>.meta.json` and `<out>.mp4`. Self-test:

```bash
python field_script_tests.py manoeuvre
```

The zero command, when a vessel is left on a command (port 5000 free):

```bash
python udp_manoeuvre.py --server-ip 192.168.8.198 --no-render --out pool/zero.log hold --rpm 0 --rudder 0 --duration-s 2
```

### 1.4 `udp_live_p3.py`: the Paper 3 bridge

Runs the deployed policy (SAC seed 0) on the vessel: per LiDAR line (2 Hz) it builds the
simulator's observation, the policy acts, and `$CMD` goes out; the safety layer runs in shadow
(logs, never acts) unless `--safety active` puts it in control. The window shows the map, path, tracks and command.
The bridge first sends zeros and shows its checks; **SPACE** starts the policy once the panel reads `READY`. Esc or Ctrl+C ends a run
with the zero command three times.

A trial case (`easy_1` ... `hard_5`; without a name, the case in CONFIG):

```bash
python udp_live_p3.py hard_3
```

One setting changed for this run only, and a path-following run without a target:

```bash
python udp_live_p3.py easy_1 --no-target-hull
```

```bash
python udp_live_p3.py --start 5,2 --goal 5,22 --run-id S1-PF-odom-r1
```

**The settings are in the CONFIG section at the top of the script**, each with its allowed values: case, pose source, heading, wall
correction, safety layer, sending, target hull and pillar sides, stop at the goal, video, output folder and the prefix of the run's name. An option on the
command line always wins. All settings in use are printed at the start (`*`: from the command line) and kept in `summary.json`; the panel
shows the main ones until SPACE. A misspelt value stops the start with the allowed ones. Bench runs (`--start-now`) do not read CONFIG.
The "default" of an option below is that of a bench run where CONFIG says something else.

| Option | Meaning |
| --- | --- |
| geometry, one of | `easy_1` or `--scenario easy_1` (a field case by name), `--layout L1`, `--start x,y --goal x,y`, `--case <test set ID>`, `--test-case N` (July) |
| `--pose-source map` / `odom` | where x and y come from: the relay to read, in place of `--server-ip` and `--server-port`; a relay with another topic is refused. The heading comes from the odometry in both |
| `--heading received` (default) | the pose topic's heading as it is: the odometry reset, bow up the pool, sets the path's direction. The panel checks it against the pool walls and warns above 3 deg. The vessel may start up to 10 deg off the path |
| `--heading walls` | fallback: the heading measured on the pool walls. The pose topic's zero has to point up the pool within 35 deg |
| `--correct-heading` | the heading follows the pool walls during the run too, which takes the odometry's drift out. Off by default. Starts as `--heading walls` does; the panel shows the present correction, or `KEPT` with the reason |
| `--map-rotation 40` | with `--heading walls`, otherwise: how the pose frame is turned against the pool, roughly (deg, clockwise, pose to pool) |
| `--target-hull` | draw the target's hull (1.48 x 0.65 m) into the scan, around the pillar it carries, and a 1 m square around each static pillar found near a layout mark; field cases only (`--scenario easy_1` ... `hard_5`). The hull appears once the target moves. The relay runs with `--all-scans`, so that the pillars are looked for in ten scans a second. On in CONFIG |
| `--pillar-side 0.4`, `--hull-hold-s 2` | with it: the side of the target's pillar (m), and how long the hull is drawn after the pillar was last seen (s) |
| `--static-pillar-side 0.4`, `--square-side 1` | with it: the side of the static pillars, and of the square drawn around them (m; 0 for no squares) |
| `--stop-at-goal` | zero commands once the goal is reached, or once the vessel is past the end of the path |
| `--origin map --map-rotation --map-offset` | a registered frame instead of anchoring at the start (map pose source and `--heading received` only; not used in the plan) |
| `--no-send` (alias `--shadow`) | decide and log, send nothing |
| `--safety shadow` / `off` / `active` | the safety layer: records only, left out, or in control (only once a crash stop has worked on the water, and on a layout whose target-free runs show no stop by the layer) |
| `--rudder-sign -1` | as confirmed |
| `--pose-map` | `nov2026` (default; the relay's and the vessel's) or `july` (July and February logs) |
| `--run-id`, `--out-dir` | the run folder (by default `p3_runs/` and the case with the next number: `hard_3-r1`, `hard_3-r2`; `-L` at the end with the safety layer in control; a run ID is never reused) |
| `--no-target-hull`, `--no-correct-heading`, `--no-stop-at-goal`, `--no-record-video`, `--send` | off, or sending again, for one run, where CONFIG says otherwise |
| `--start-now`, `--headless`, `--max-frames`, `--idle-exit-s` | bench only: start at the first scan without SPACE; no window (needs `--start-now`); end after so many decisions, or so many seconds without a line |

Keys in the window: SPACE starts, pauses (zero commands; the vessel coasts, it is not a brake) and
continues, but a paused run does not count: Esc, back to the mark, a new run with a new run id; Esc ends the run; E requests the operator stop (full astern; **not used until a
crash stop has worked on the water**, and then only behind the radio control); R releases it.

Writes `<out-dir>/<run-id>/`: `decisions.jsonl` (every decision: sensor input, observation,
action, command sent), `shadow.jsonl`, `telemetry.log` (every line received), `summary.json`
(counts, the start and the pauses, goal stop, anchor rotation, operator stops) and `display.mp4`.

## 2. Viewing and replaying logs

### 2.1 `log_replay_view.py`

Plays a saved log in the live window at the pace of its stamps; no network, no command. Takes the
logger's, the manoeuvre sender's, a bridge's `telemetry.log`, a relay log, or the vessel's own
`RAW_LOG`.

```bash
python log_replay_view.py lab_2026-12-03/R2.log
```

```bash
python log_replay_view.py 2026-11-26/D0-5.log --rate 0 --full-track --save-png d0_5.png --exit-at-end
```

| Option | Meaning |
| --- | --- |
| `--rate` | replay speed (2: twice as fast; 0: as fast as it draws) |
| `--start-s`, `--end-s` | part of the log |
| `--full-track` | the whole trajectory at the end |
| `--fence=...` | draw a fence |
| `--save-png`, `--save-video FILE.mp4` | the final view, or the window as a video |
| `--pose-map july` | for July and February logs |

Space pauses, Esc quits.

### 2.2 `fake_vessel_replay.py`: a stand-in vessel

Waits for `START`, then streams a saved log line by line at its own pace, as the vessel would.
Used to run the bridge or the logger on a saved session, on bench ports:

```bash
python fake_vessel_replay.py --log p3_runs/lab-C6/telemetry.log --port 15050
```

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 15050 --local-port 15000 --layout L1 --heading received --no-send --start-now --run-id replay-test
```

Options: `--speed` (replay speed), `--loop`, `--ignore-rc`. It reads no command. It ends at the
end of the log (or with Ctrl+C).

To watch a past bridge run again, its `display.mp4` is in the run folder (recorded by default
since 2026-12-03).

## 3. Checks on recorded data

### 3.1 `ros2_relay_check.py`

A relay log (or a bag converted by the relay) against the vessel's own log of the same minutes:
the share of pose and LiDAR lines reproduced.

```bash
python ros2_relay_check.py relay_from_bag.log 2026-11-26/RAW_LOG.log --out p3_bench/relay_check/summary.json
```

### 3.2 `ego_estimate_check.py`

The bridge's own-motion estimates (surge, sway, yaw rate) against a reference, on a
full-precision raw log made from a bag:

```bash
python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log full.log --pose-decimals 4 --imu-hz 0 --stamp header
```

```bash
python ego_estimate_check.py full.log --out p3_bench/ego_estimate_check
```

Writes `summary.json` and `ego_estimates.png`.

## 4. Bench tests of the bridge (before sessions, after code changes)

| Script | Command | Pass |
| --- | --- | --- |
| `p3_parity_replay.py` | `python p3_parity_replay.py` | every decision equal to the simulator's (32 runs, 1,497 decisions) |
| `p3_shadow_replay.py` | `python p3_shadow_replay.py` | the July logs through the bridge and the shadow layer: `PASSED` (part A in process, part B over UDP on 15000/15050) |
| `p3_timing.py` | `python p3_timing.py` | command path p99 below 0.5 s (threshold T-14) |

Quick forms: `python p3_shadow_replay.py --logs "2026-07-03/1.log" --udp-logs ""` (one log, in
process only); `python p3_parity_replay.py --cases TS4:BAS-CR-CV-013 --modes shadow`. Outputs under
`p3_bench/`.

## 5. Trial analysis (`trial_analysis/`)

After the trials; reads files only. Details: `trial_analysis/README_TRIAL_ANALYSIS.md`.

| Script | Command | Output |
| --- | --- | --- |
| `twin.py` | `python trial_analysis/twin.py <session> --calibrated <S1 fit>.json` | each run re-simulated from its start in the training and calibrated models |
| `make_tables.py` | `python trial_analysis/make_tables.py <session T1> <session T2> --calibrated <S1 fit>.json` | tables F1, F2, F3, F5 and the claim verdicts |
| `open_loop.py` | `python trial_analysis/open_loop.py --bluefin-data <logs> --sessions <S2 folder> --calibrated <fit>.json` | logged commands through both models, error against horizon (C-18) |
| `coverage.py` | `python trial_analysis/coverage.py --identified <fit>.json --intervals <sets>.json` | the identified dynamics against the training randomisation (F4, C-19) |
| `synthetic.py`, `selftest.py` | `python trial_analysis/synthetic.py`, then `python trial_analysis/selftest.py` | a simulated session and the analysis checked against it |

A session folder for the analysis: `<session>/runs/<run_id>/` (the bridge's `--out-dir`),
`<session>/run_sheet.csv`, `<session>/ground_truth/<run_id>_target.csv`
(`FIELD_TRIALS_SESSIONS.md` section 7).

## 6. Modules (imported, not run)

| Module | Holds |
| --- | --- |
| `p3_bridge.py` | the bridge core: the live environment, the policy, the safety layer, the command and the decision records |
| `p3_link.py` | the pose sync (each LiDAR frame paired with its pose) and the operator stop, kept from the July bridge |
| `log_parser.py` | the line decoder (pose layouts `nov2026` and `july`, LiDAR, IMU, servo lines) |
| `telemetry_view.py` | the live window of the logger, the manoeuvre sender and the replay viewer, and its video recorder |

## 7. When something goes wrong

| Symptom | Likely cause | Check |
| --- | --- | --- |
| Relay: `no /map_odom message` | wrong `ROS_DOMAIN_ID`, ROS not loaded, not on the vessel's network | `ros2 topic list`; `ip -brief addr` |
| A tool: `Address already in use` | another program on the port | `pgrep` and `ss` of section 0 |
| A tool waits for telemetry forever | wrong relay port, relay not running, vessel stream stopped | the relay's rate report |
| `NO TELEMETRY` banner | stream stopped for 1.5 s | the relay tab; abort the run |
| The rudder turns the wrong way | rudder sign | `--rudder-sign -1`; the `turn` check |
| The vessel keeps the last command after a crash | a killed program sends no zero | the zero command of 1.3 |
| Bridge: the vessel starts turning hard at once | the frame's heading differs from the path's | the odometry reset with the bow up the pool; the wall check on the panel |
| `lr_schedule` / `Axes3D` warnings | Python 3.10 model on 3.12; two Matplotlib copies | harmless |
