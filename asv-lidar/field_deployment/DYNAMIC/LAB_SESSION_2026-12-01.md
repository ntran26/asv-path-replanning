# Lab session, Tuesday 2026-12-01: topics, relay stream and commands

The Bluefin's computer is powered in the lab, on the network that will be used at the basin, with
the operator present. Three blocks, in order; each must pass before the next:

1. **Subscribe**: the vessel's ROS 2 topics reach this laptop at their rates.
2. **Relay stream**: `ros2_relay.py` feeds the logger and the Paper 3 bridge (`--no-send`).
3. **Commands**: `$CMD` reaches the vessel and moves the rudder, first over the direct UDP link,
   then through the relay, then from the bridge itself.

Blocks 1 and 2 are tests B1, B2 and B4 of `RELAY_LAB_TEST_PLAN.md`; block 3 is new. Planned time:
about 2.5 h (setup 20 min, block 1 15 min, block 2 40 min, block 3 60 min, wrap-up 15 min).

## 0. Safety rules for the whole session

- The vessel stays on its stand, out of the water. **Propulsion off or physically isolated** for
  every test unless a step says otherwise and the operator agrees. The radio-control override
  is in the operator's hand whenever a command can be sent.
- Rudder-only commands use `--rpm 0` (S2 = 0). Astern (`--allow-astern`, S2 < 0) is not used.
- Only one program receives on a port. Before every program, section 0 of
  `RELAY_LAB_TEST_PLAN.md`: `pgrep` and `ss` print nothing for the ports about to be used.
- **Zero on exit.** Both `udp_manoeuvre.py` and `udp_live_p3.py` (since 2026-11-30, unless
  `--no-send`) send `$CMD,0.00,0.00` three times as they stop: Ctrl+C, Escape, a limit, the
  sender's watchdog, or an error. A process killed outright (`kill -9`, a crash of the laptop)
  sends nothing, and the vessel then keeps the last command unless its own program times out
  (test C3 finds out). The zero command of section 3.6 covers that case.

## 1. Before the lab (this evening, on the recording)

Part A of `RELAY_LAB_TEST_PLAN.md` on this laptop alone, at least A1, A2 and A4. The commands are
the same as tomorrow's except the ports (150xx) and the source (`ros2 bag play`), so tomorrow
starts with commands already typed once. Results go in that plan's table.

**Rehearsal of block 3 on loopback.** `nc` listening on 15050 stands in for the vessel's command
port and prints every `$CMD` it receives; the bag stands in for the vessel's topics. Tabs 1 to 3
need section 3.3's ROS lines with the private domain
(`export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).

Tab 1, the stand-in command port:

```bash
nc -u -l 127.0.0.1 15050
```

Tab 2, the relay forwarding to it:

```bash
python ros2_relay.py --listen-port 15051 --vessel 127.0.0.1:15050
```

Tab 3, the vessel's topics:

```bash
ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --topics /map_odom /scan /imu/data_raw --start-offset 900
```

Tab 4, C2 on bench ports (Enter once telemetry flows):

```bash
python udp_manoeuvre.py --server-ip 127.0.0.1 --server-port 15051 --local-port 15003 --out rehearsal_C2.log steps --rpm 0 --rudder 25 --repeats 1 --hold-s 2
```

Tab 1 prints `$CMD,0.00,0.00`, `$CMD,-25.00,0.00`, `$CMD,25.00,0.00`; the relay's report shows
`commands forwarded` rising, `dropped 0` (checked on this laptop on 2026-11-30: 55 forwarded, 0
dropped). Then C3 (`pkill -9 -f udp_manoeuvre.py` during a `hold`: tab 1 stops printing, no zero
arrives) and C6 with the bridge on a second relay (`--listen-port 15052
--vessel 127.0.0.1:15050`; `udp_live_p3.py --server-ip 127.0.0.1 --server-port 15052 --local-port
15002 --layout L1 --run-id rehearsal-C6`): tab 1 shows the policy's commands about twice a second,
and three `$CMD,0.00,0.00` after Ctrl+C, then nothing. `nc` keeps only the first sender's address, so tab 1 is restarted before
C6 (its commands come from the second relay). Stop every program before leaving (section 0's `pgrep` prints nothing).

## 2. Questions for the operator (answers on the run sheet before block 1)

| # | Question | Answer |
| --- | --- | --- |
| Q1 | ROS_DOMAIN_ID of the vessel's nodes | |
| Q2 | RMW (DDS vendor): Fast DDS (Jazzy default) or Cyclone DDS | |
| Q3 | Which computer runs the ROS nodes, and its IP | |
| Q4 | Which computer and port take `$CMD` (on 2026-11-26 the UDP stream answered START from 192.168.8.198:5050) | |
| Q5 | Does that program take `$CMD` from an address that never sent START (needed for commands through the relay) | |
| Q6 | What it does when commands stop: hold the last one, or return to neutral after a timeout (how long) | |
| Q7 | SRVO in the vessel's raw log: S1 = rudder, S2 = thruster? Neutral 1500? Microseconds per percent? | |
| Q8 | Does the radio-control override win over `$CMD` at all times | |
| Q9 | Propulsion isolated how (ESC unplugged, switch, propeller removed) | |

## 3. Set-up in the lab (20 min)

### 3.1 Network and folder

```bash
cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
```

```bash
ip -brief addr
```

The Wi-Fi line shows an address on the vessel's network (192.168.8.x on 2026-11-26).

```bash
mkdir -p lab_2026-12-01
```

### 3.2 Variables (set in every tab that uses them)

```bash
IP_CMD=192.168.8.198 SIGN=-1
```

`IP_CMD` is the answer to Q4 (replace if different). `SIGN` is the rudder sign of the bridges.

```bash
ping -c 3 $IP_CMD
```

### 3.3 ROS tabs (blocks 1 and 2, and every relay)

```bash
source /opt/ros/jazzy/setup.bash
```

```bash
unset ROS_AUTOMATIC_DISCOVERY_RANGE; export ROS_DOMAIN_ID=<Q1>
```

If Q2 is Cyclone DDS:

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

### 3.4 Ports used today

| Port | Program |
| --- | --- |
| 5051 | relay for the logger and the sender (vessel layout) |
| 5052 | relay for the bridge |
| 5001, 5002, 5003 | logger, bridge, sender on the relays |
| 5000 | any tool on the direct link to `IP_CMD` (one at a time) |
| 5050 | the vessel's command port at `IP_CMD` |

### 3.5 Self-tests

```bash
python ros2_relay.py --selftest
```

```bash
python udp_manoeuvre.py --selftest
```

```bash
python udp_raw_logger.py --selftest
```

Each prints `PASSED`.

### 3.6 The zero command (keep this tab ready)

Sends rudder 0 and propulsion 0 for 2 s through the direct link, with the handshake, then stops:

```bash
python udp_manoeuvre.py --server-ip $IP_CMD --no-render --out lab_2026-12-01/zero.log hold --rpm 0 --rudder 0 --duration-s 2
```

Enter starts it once telemetry flows. It needs port 5000 free: stop any tool on the direct link
first.

## 4. Block 1: subscribe (15 min)

```bash
ros2 topic list
```

```bash
ros2 topic info -v /map_odom
```

```bash
ros2 topic hz /map_odom
```

```bash
ros2 topic hz /scan
```

```bash
ros2 topic hz /imu/data_raw
```

```bash
ros2 topic echo --once /map_odom
```

```bash
ros2 topic echo --once --no-arr /scan
```

Pass:
- `/map_odom`, `/scan` and `/imu/data_raw` listed within 10 s;
- about 86, 10 and 100 Hz, no gap of 1 s or more over 1 min each (`hz` prints min and max
  intervals);
- `info -v` shows the publisher's QoS; the relay subscribes best effort, which receives from a
  reliable or a best-effort publisher alike;
- `echo --once /map_odom`: `frame_id: map`, `child_frame_id: base_link`; the pose changes when the
  vessel is moved by hand.

If nothing shows: `ROS2_BASICS.md`, "Nothing shows up", then Q1 to Q3 again. `ros2 daemon stop`
clears a stale topic list.

Optional: record the session's topics for later analysis (section 7 of
`ROSBAG_ANALYSIS_GUIDE.md`), in its own tab for the whole of blocks 2 and 3:

```bash
ros2 bag record -s mcap -o lab_2026-12-01/bag /map_odom /scan /imu/data_raw /tf /tf_static
```

## 5. Block 2: relay stream (40 min)

### 5.1 Relay to the logger, vessel carried (10 min) = B2

Tab 1:

```bash
python ros2_relay.py --listen-port 5051 --log lab_2026-12-01/R1-relay.log
```

Tab 2:

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 5051 --local-port 5001 --out lab_2026-12-01/R1.log --duration-s 600
```

The vessel is carried along a wall and turned on the spot both ways, twice.

Pass (as B2): relay reports pose about 86/s, LiDAR 2.0/s, IMU 30/s (10 samples × 3 lines), `1 listening`; the window's
heading follows the turns; `GYRO` changes sign with the turn direction; the scan shows the lab
walls; the logger's end table has no `decoder error`.

### 5.2 Relay to the bridge, no-send (5 min) = B4

Tab 1 stays. Tab 3, a second relay for the bridge (the vessel's layout, which the bridge reads by
default since 2026-11-30):

```bash
python ros2_relay.py --listen-port 5052 --log lab_2026-12-01/R2-relay.log
```

Tab 4:

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 5052 --local-port 5002 --layout L1 --run-id lab-R2 --no-send
```

Pass: decisions 0.49 to 0.60 s apart and every pose fresh (`p3_runs/lab-R2/summary.json`), with
the vessel still and while carried; logger and bridge windows both live.

### 5.3 The vessel's own UDP stream beside the relay (10 min, optional) = B3

Only if the operator's 2 Hz stream runs today. Tab 5, on the direct link:

```bash
python udp_raw_logger.py --server-ip $IP_CMD --out lab_2026-12-01/R3-udp.log --duration-s 600
```

Pass: both loggers run without disturbing each other. Afterwards, with the vessel's raw log of
these minutes from the operator:

```bash
python ros2_relay_check.py lab_2026-12-01/R1.log <vessel RAW_LOG of today>
```

Stop everything (Ctrl+C in every tab) before block 3 except the relay of 5.1, which is restarted
there with `--vessel`.

## 6. Block 3: commands (60 min)

The order goes from the least to the most that can go wrong. Each test is watched in three places:
the rudder itself, the sender's terminal (`#CMD` lines, `.commands.csv`), and the vessel's raw
log (`SRVO` lines, from the operator afterwards).

**Rudder sign on the stand.** In the simulator's convention a positive rudder turns the vessel to
starboard. Seen from behind the vessel, a rudder that turns it to starboard has its trailing edge
swung to **starboard** (right). With `SIGN=-1` the vessel receives the negative of the percent
sent; the blade must still swing right for a positive simulator percent.

### C0. Dry run (2 min)

Telemetry over the direct link, commands logged and not sent:

```bash
python udp_manoeuvre.py --server-ip $IP_CMD --rudder-sign $SIGN --dry-run --out lab_2026-12-01/C0.log steps --rpm 0 --rudder 25 --repeats 1 --hold-s 3
```

Pass: the handshake answers; the `#CMD` lines in `C0.log` follow the sequence 0 → +25 → 0 → −25
→ 0 in the simulator's convention, so the text sent reads `$CMD,-25.00,0.00` for the +25 % step
and `$CMD,25.00,0.00` for the −25 % step (`SIGN=-1`); nothing moves.

### C1. Rudder steps over the direct link (5 min)

```bash
python udp_manoeuvre.py --server-ip $IP_CMD --rudder-sign $SIGN --out lab_2026-12-01/C1.log steps --rpm 0 --rudder 25 50 100 --repeats 1 --hold-s 3
```

Pass:
- the rudder moves for every step and returns to centre between steps;
- for +25, +50, +100 % the trailing edge swings to starboard, for the negative steps to port;
- the motion grows with the amplitude;
- S2 stays at neutral in `SRVO` (no propulsion);
- the time from a command to visible motion is under about 0.5 s.

If nothing moves: the program at `IP_CMD` is not taking `$CMD`. Check with the operator (Q4),
then go on with blocks 1 and 2 only. If the rudder swings the wrong way: note it, finish the
remaining steps with `SIGN=1`, and repeat C1 as `C1b`.

### C2. Rudder steps through the relay (10 min)

Tab 1, the relay forwarding commands:

```bash
python ros2_relay.py --listen-port 5051 --vessel $IP_CMD:5050 --log lab_2026-12-01/C2-relay.log
```

Tab 2, the sender on the relay (pose layout of the relay's default: nov2026):

```bash
python udp_manoeuvre.py --server-ip 127.0.0.1 --server-port 5051 --local-port 5003 --rudder-sign $SIGN --out lab_2026-12-01/C2.log steps --rpm 0 --rudder 25 50 --repeats 1 --hold-s 3
```

Pass: as C1; the relay's 10 s report shows `cmd_forwarded` rising and `cmd_dropped` 0. This answers
Q5. If the relay forwards and the rudder does not move, the vessel takes `$CMD` only from the
address that sent START: commands then stay on the direct link (as in July), with the relay for
data only. Note it; the bridge option to send commands to a separate address is then a follow-up,
and C6 runs on the direct link (see C6).

### C3. What happens when commands stop (5 min)

Answers Q6. The sender holds 25 % rudder for 20 s and is killed without its zero command:

```bash
python udp_manoeuvre.py --server-ip $IP_CMD --rudder-sign $SIGN --no-render --out lab_2026-12-01/C3.log hold --rpm 0 --rudder 25 --duration-s 20
```

After about 5 s of holding, in another tab:

```bash
pkill -9 -f udp_manoeuvre.py
```

Watch the rudder for 15 s and note: stays at 25 % (no timeout), or returns to centre after N s.
Then run the zero command (section 3.6). The answer says what a killed or crashed program leaves
the vessel on: the bridge and the sender now send zero on any normal exit, not on `kill -9`.

### C4. Safety paths of the sender (5 min)

Each with C1's command, rudder only:

| Action | Expected |
| --- | --- |
| Ctrl+C during a +50 % step | three `$CMD,0.00,0.00`; rudder back to centre |
| Ctrl+C on the relay during C2 (telemetry stops) | watchdog after 1.5 s: zero sent (over the relay, so it is dropped with the relay gone); note what the rudder does, then run the zero command |
| Operator takes radio control during a step | the rudder follows the radio; note whether `$CMD` regains it after release |

### C5. Propulsion, small (5 min; only with the operator's agreement, propeller clear)

```bash
python udp_manoeuvre.py --server-ip $IP_CMD --rudder-sign $SIGN --out lab_2026-12-01/C5.log hold --rpm 2 --rudder 0 --duration-s 3
```

`--rpm 2` gives S2 = 8.3 %. Pass: the motor turns slowly in the ahead direction for 3 s and stops;
`SRVO` S2 moves off neutral for those 3 s only. Skip it if propulsion cannot be made safe.

### C6. The bridge sending (10 min; optional, propulsion isolated)

The policy commands rudder and propulsion (S2 up to 50 %), so this runs only with propulsion
isolated (Q9). The bridge reads poses in the November layout (x = −B, y = A, heading = −C) by
default since 2026-11-30 (`--pose-map nov2026`), the layout of both the relay and the vessel's own
stream, so it can take either. Never combine it with a relay in `--pose-layout july`: the vessel
would reach it mirrored, seen moving stern first.

Tab 1, the relay with command forwarding:

```bash
python ros2_relay.py --listen-port 5052 --vessel $IP_CMD:5050 --log lab_2026-12-01/C6-relay.log
```

Tab 2, the bridge without `--no-send`, for 60 s:

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 5052 --local-port 5002 --layout L1 --run-id lab-C6 --rudder-sign $SIGN
```

If C2 failed (the vessel takes `$CMD` only from the address that sent START), skip tab 1 and run
the bridge on the direct link instead, with port 5000 free:

```bash
python udp_live_p3.py --server-ip $IP_CMD --layout L1 --run-id lab-C6 --rudder-sign $SIGN
```

Then Ctrl+C: the bridge prints `[UDP] exit: $CMD,0.00,0.00 sent 3 times` and the rudder returns
to centre. If it does not, run the zero command (section 3.6) at once.

Pass: the rudder moves with the policy's commands (the window's last command matches the blade);
`p3_runs/lab-C6/decisions.jsonl` shows the command source `policy` and the sent text; decisions
0.49 to 0.60 s apart. Pressing E in the window engages the operator stop: S2 = -100 (full astern)
until the measured speed reads stopped, which on the stand is at once; then hold. Only press it
with propulsion isolated. `p3_runs/lab-C6/summary.json` holds `exit_zero_sent: 3`.

## 7. Before leaving (15 min)

1. Every program stopped; the zero command sent last.
2. From the operator: the vessel's raw log of the session (`RAW_LOG`, with `SRVO`), and any bag
   recorded on the vessel. Copy into `lab_2026-12-01/`.
3. Answers to Q1 to Q9 on the run sheet.
4. Results below; `RELAY_LAB_TEST_PLAN.md`'s table for B1, B2, B3, B4.

Afterwards (not on the day): commands against `SRVO` in the vessel's log, as in
`ROSBAG_ANALYSIS_GUIDE.md`, section 6, to get the servo mapping (Q7) and the command delay.

## Results

2026-12-01: **the vessel's LiDAR did not work (technical issue)**, so no scan and no SLAM pose;
every test that needs them was left for the next session. Logs in `lab_2026-12-01/` and
`manoeuvre_logs/`.

| Test | Pass | Numbers and notes |
| --- | --- | --- |
| Q1-Q9 | part | Q1: `ROS_DOMAIN_ID` 0 (default). Q5: **yes**, the vessel takes `$CMD` forwarded by the relay from a socket that never sent START (C2). Others open |
| Self-tests | | |
| Block 1 | part | only `/imu/data_raw`: 110,296 messages in 1,103 s (100.0 Hz), recorded in `lab_2026-12-01/bag`; `/scan` and `/map_odom` absent (LiDAR down) |
| R1 (B2) | part | relay to logger 12:23-12:25, 784 datagrams: `hey` answered, IMU at 10 samples/s (GYRO, ACCEL, QUAT 245 each); no pose or LiDAR lines; ran smoothly |
| R2 (B4) | not run | the bridge needs the LiDAR |
| R3 (B3) | not run | |
| C0 | pass | five dry runs on the direct link (`manoeuvre_logs/`, 12:30-12:34). Without the LiDAR the vessel's stream sends placeholders at 2 Hz, an empty pose `[ts]` and an empty scan `[ts][0.]`; enough for the sender to start, no data |
| C1 | pass | rudder steps over the direct link passed (reported on 2026-12-03); propulsion was tried in the same block (C5). The five runs logged in `manoeuvre_logs/` are dry runs (C0); no sending log of C1 was kept |
| C2 | pass | through the relay (12:36-12:41): `C2` rudder steps 25/50 % at rpm 0 complete; `C2_3` -100 then +100 %, sign -1: **-100 % turns to port, +100 % to starboard** (sent as `$CMD,100.00,0.00` and `$CMD,-100.00,0.00`); `C2_4` the same with sign +1 for comparison (reversed); **rudder sign stays -1** |
| C3 | not run | timeout when commands stop: open |
| C4 | | |
| C5 | done | `C2_2`: rpm 10 (S2 41.7) through the relay, rudder steps 25/50 %; propeller and rudder observed |
| C6 | not run | the bridge needs the LiDAR |

2026-12-03: **the LiDAR worked**; the session was run again on this plan. Logs in
`lab_2026-12-03/`, bridge runs in `p3_runs/lab-R2/` and `p3_runs/lab-C6/`, the vessel's bag
`lab_2026-12-03/rosbag2_2026_12_03-11_17_30_0.mcap` (11:17:30-11:26:01, during and after C6), and
an overview figure `lab_2026-12-03/analysis_overview.png`. Servo and propeller behaviour judged by
observation; the vessel's own raw log (SRVO lines) was not collected.

| Test | Pass | Numbers and notes |
| --- | --- | --- |
| Q1-Q9 | part | no new answers recorded; Q2-Q4 and Q6-Q9 still open |
| Block 1 | pass | the bag holds 15 topics: `/scan` 10 Hz (720 beams, -179 to +180 deg, `lidar_frame`), `/map_odom` **50 Hz** (86 Hz on 2026-11-26), `/imu/data_raw` 100 Hz, `/laser_odom` 10 Hz, `/odometry/filtered` 50 Hz, `/map` 1 Hz, `/tf`, `/tf_static` (`lidar_frame` 0.63 m ahead, yaw 180 deg; `imu_frame` 0.31 m ahead, 0.13 m to starboard) and the new `/Robot_Euler_Orientation` (degrees: roll, pitch, 360 - IMU yaw). No gap over 0.42 s. The bag has no `metadata.yaml` and no index (copied or stopped before it was closed) but reads normally |
| R1 (B2) | pass | `R1.log` 10:45-10:49 (16,756 datagrams) and `R1-1.log` 10:50-10:52: pose 50/s (the plan's 86/s no longer applies), LiDAR 2.0/s, IMU 10 samples/s, no decoder error; vessel carried and turned (243 deg in R1); `GYRO` z follows the heading change (correlation +0.95, same sign 96 %); scans show the lab walls (about 575 of 720 beams return). Every line the relay logged reached the logger, none lost |
| R2 (B4) | pass | `lab-R2` 11:04-11:06, no-send: 316 decisions 0.50 s apart (93 % within 0.49-0.60 s, all within 0.47-0.61 s), every pose fresh (age about 10 ms), LiDAR line to decision p50 112 ms, p95 156 ms; vessel still and carried. Logger `R2.log` (10:53) ran before it, not at the same time |
| R3 (B3) | not run | no log of the vessel's UDP stream |
| C0-C1 | pass (2026-12-01) | run and passed on 2026-12-01 (table above), not repeated |
| C2 | pass | `C2.log` 11:16:51-11:17:24 through the relay (5051): rudder steps 25/50 % at rpm 0, 57 commands sent, complete; rudder moved as commanded (observed) |
| C3 | not run | timeout when commands stop: still open (Q6) |
| C4 | part | Ctrl+C: the rudder returns to centre (observed). Ctrl+C on the relay (watchdog) and the radio-control take-over not tested |
| C5 | done (2026-12-01) | propulsion tried on 2026-12-01 (table above), not repeated |
| C6 | pass | `lab-C6` 11:19-11:20, sending through the relay: 193 decisions 0.50 s apart (93 % within 0.49-0.60 s), every pose fresh, LiDAR line to command sent p50 132 ms, p95 159 ms; 193 policy commands, rudder and propulsion (rpm up to 12, S2 up to 50 %), and the servos and propeller followed them (observed); `exit_zero_sent: 3`; E key not tried. In the lab the walls 1.1-1.5 m away become 30-40 tracks, so the policy often holds full rudder (44 % of decisions) and the shadow layer latches its emergency stop after 12 s: expected in this room, not a trial result. The summary's `the shadow worker did not finish` is a reporting gap: all 193 shadow records were written |

Checked against the bag (C6 minutes): the relay's 6,655 pose lines equal `/map_odom` to the format's
0.1 m / 0.1 deg rounding, and its 266 LiDAR lines equal the vessel's scans (`ros2_relay.lidar_values`)
exactly. Other observations:

- **IMU orientation unreliable indoors:** the IMU's orientation yaw (and `/Robot_Euler_Orientation`)
  jumps by several degrees with the vessel still and misses rotations (-7 deg against -14 deg from
  SLAM); the integrated gyro matches SLAM within about 4 deg per move. Yaw rate from the gyro only.
- **Heading creep at rest:** SLAM, filtered and laser odometry all creep -1.1 deg/min with the
  vessel still (slam_toolbox does not correct while the vessel does not move).
- **Vessel side:** the whole ROS stream stopped 10:58:47-10:59:58; at 11:02:55 the pose restarted
  at (0, 0, 0) and settled at (-2.0, -1.0) within 8 s (the SLAM software restarted; to confirm with
  the operator). Starting the C6 relay at 11:18:29 coincided with a 0.19 s `/map_odom` gap and
  warnings from `ekf` and `rf2o_laser_odometry`: start the relays before a run.
- `R2-relay.log` was written by two relays from 10:57 (lines doubled); no data lost.
