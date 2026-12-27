# ROS 2 relay: lab test plan (before the basin)

Purpose: confirm in the lab that data acquisition through `ros2_relay.py` and the displays run
smoothly, before the relay replaces the vessel's 2 Hz UDP stream at the basin. No command reaches
the vessel in any test here: the relays use bench ports, where commands are counted and dropped, and
the bridge runs with `--no-send`.

- Part A: the recording of 2026-11-26 on the Ubuntu lab laptop alone (no vessel, no network).
- Part B: the vessel's computer powered in the lab, on the network that will be used at the basin,
  with the operator present.

Part A must pass before Part B. Each test has a pass rule; results go in the table at the end.
Reference numbers come from the bench test of 2026-11-28 (FIELD_SCRIPTS_GUIDE.md, section 2.1).

## 0. Before every session

1. Folder and code:

   ```bash
   cd ~/asv-path-replanning/asv-lidar/field_deployment/DYNAMIC
   ```

   ```bash
   git pull
   ```

2. No field tool already running, and the ports free:

   ```bash
   pgrep -af "udp_raw_logger|udp_manoeuvre|udp_live_p3|ros2_relay"
   ```

   ```bash
   ss -ulpn | grep -E ":(5000|5001|5002|5050|5051|5052|15000|15001|15051|15052)\b"
   ```

   Both print nothing.

3. A folder for the session's logs:

   ```bash
   mkdir -p lab_$(date +%F)
   ```

4. In every new tab for Part A (private domain, this laptop only):

   ```bash
   source /opt/ros/jazzy/setup.bash
   ```

   ```bash
   export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
   ```

   Tabs that only run `udp_raw_logger.py`, `udp_live_p3.py` or `log_replay_view.py` need neither.

## Part A: the recording, this laptop only

Ports: relays on 15051 (for the logger) and 15052 (for the bridge), both in the vessel's layout,
which the bridge reads by default since 2026-11-30; logger on 15000,
bridge on 15001. The bag is `~/rosbag2_2026_11_26-11_08_31`.

### A1. Self-tests

```bash
python field_script_tests.py relay
```

```bash
python field_script_tests.py logger
```

Pass: both print `PASSED`.

### A2. Relay to the logger, with the window (5 min)

Tab 1, the relay:

```bash
python ros2_relay.py --listen-port 15051 --log lab_$(date +%F)/A2-relay.log
```

Tab 2, the logger and its window:

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 15051 --local-port 15000 --out lab_$(date +%F)/A2.log --duration-s 300
```

Tab 3, the recording (from minute 15, 5 min):

```bash
ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --start-offset 900 --playback-duration 300
```

Pass:
- the relay's 10 s report: pose about 86/s, LiDAR 2.0/s, IMU 30/s (10 samples a second, three lines
  each: GYRO, ACCEL, QUAT), `1 listening`;
- the logger answers `hey` and its status line keeps "last ... ago" under 1 s while the bag plays;
- the window draws the track and the scan without freezing; the scan turns with the heading;
- the logger's table at the end: pose, LiDAR scan (720) and IMU lines `read` or `ignored`, no
  `decoder error`, no `taken as a scan`.

### A3. The logger's log against the vessel's own log (2 min)

The same three tabs, with the relay at every scan and the messages' own stamps:

```bash
python ros2_relay.py --listen-port 15051 --lidar-hz 0 --stamp header
```

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 15051 --local-port 15000 --out lab_$(date +%F)/A3.log --duration-s 140
```

```bash
ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --start-offset 900 --playback-duration 130
```

Then:

```bash
python ros2_relay_check.py lab_$(date +%F)/A3.log 2026-11-26/RAW_LOG.log --out lab_$(date +%F)/A3_check.json
```

Pass: pose lines identical at 99.9 % or more, LiDAR lines at 99.9 % or more (2026-11-28: 99.99 %
and 99.92 %).

### A4. Logger and bridge at once (5 min)

Two relays (both in Part A tabs), the logger on the first, the bridge on the second:

```bash
python ros2_relay.py --listen-port 15051 --log lab_$(date +%F)/A4-relay-logger.log
```

```bash
python ros2_relay.py --listen-port 15052 --log lab_$(date +%F)/A4-relay-bridge.log
```

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 15051 --local-port 15000 --out lab_$(date +%F)/A4.log --duration-s 330
```

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 15052 --local-port 15001 --layout L1 --run-id lab-A4 --no-send --start-now
```

```bash
ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --start-offset 900 --playback-duration 300
```

The bridge is stopped with Ctrl+C after the bag ends.

Pass:
- both windows draw at the same time without stalls;
- the bridge decides about 2 times a second: in `p3_runs/lab-A4/summary.json`, decisions about
  600 in 300 s, 0.49 to 0.60 s apart, every pose fresh (2026-11-28: 254 decisions in 127 s,
  0.494 to 0.598 s apart);
- no `decoder error` and no start-up refusal (model hash, constants).

### A5. Interruptions

With A4's set-up running, one at a time:

| Action | Expected |
| --- | --- |
| Space in the bag tab (pause 20 s), then Space again | relay reports 0/s and names the domain to check; logger "last ... ago" grows; the bridge waits; all resume without a restart when play resumes |
| Ctrl+C on the logger, then start it again with a new `--out` | the relay drops to 1 listening after 10 s, then back to 2; the bridge carries on |
| Ctrl+C on each relay, then start it again | since 2026-12-27 both tools say every 2 s that they are still there, so both resume by themselves within 2 s of the relay's return (a run under way stays stopped by its watchdog). Before that change neither resumed. |
| Ctrl+C on each program at the end | clean exit, no traceback; the logs end with the last line received |

Pass: every row as expected, or the observed behaviour written down. The start order for the basin
follows from row 3: relay first, then the tools, and every tool restarted after any relay restart.

### A6. Endurance: the whole recording (28 min)

A4's set-up with the bag played from the start, without `--start-offset` and
`--playback-duration`; logger without `--duration-s` (Ctrl+C after the bag ends). In another tab:

```bash
top -o %CPU
```

Pass: rates in the relay's reports stay steady to the end; the bridge's decision intervals stay
within 0.49 to 0.60 s over the whole run; CPU of the relays, logger and bridge stays below 100 %
of one core each; no window falls behind (track drawn up to the current pose).

### A7. Offline replay of the lab logs

```bash
python log_replay_view.py lab_$(date +%F)/A4.log --rate 4 --full-track
```

Pass: the track and the scans replay as recorded (window as in the live test).

## Part B: the vessel's computer in the lab

Needs the operator. Before the session, from the operator: ROS_DOMAIN_ID, RMW (DDS vendor),
discovery range, which computer runs the ROS nodes, the vessel's IP. The vessel stays in the lab
(on its stand or carried by hand); its propulsion is off or isolated.

Every tab for Part B (no LOCALHOST: the laptop listens to the vessel's computer):

```bash
source /opt/ros/jazzy/setup.bash
```

```bash
unset ROS_AUTOMATIC_DISCOVERY_RANGE; export ROS_DOMAIN_ID=<the vessel's>
```

Ports: relay on 5051; the logger on the relay at 5001, the bridge at 5002; the logger on the
vessel's own UDP stream on 5000 (as on the D0 day). Section 0's checks first.

### B1. Discovery and rates over the network

```bash
ros2 topic list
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

Pass: the vessel's topics are listed within 10 s; about 86, 10 and 100 Hz, with no gaps of a
second or more over 1 min each. If nothing shows: ROS2_BASICS.md, "Nothing shows up", then the
domain and RMW with the operator.

### B2. Relay to the logger, vessel moved by hand (10 min)

```bash
python ros2_relay.py --log lab_$(date +%F)/B2-relay.log
```

```bash
python udp_raw_logger.py --server-ip 127.0.0.1 --server-port 5051 --local-port 5001 --out lab_$(date +%F)/B2.log --duration-s 600
```

The vessel is carried along a wall and turned on the spot, both ways, at least twice.

Pass: as A2; the heading in the window follows the turns with no visible delay; the gyro lines
(`GYRO`, deg/s) change sign with the turn direction; the scan shows the lab walls where they are.

### B3. Relay and the vessel's UDP stream side by side (10 min)

B2's relay and logger, plus the operator's 2 Hz stream logged as on the D0 day:

```bash
python udp_raw_logger.py --server-ip <vessel IP> --out lab_$(date +%F)/B3-udp.log --duration-s 600
```

Afterwards, the vessel's own log of those minutes (RAW_LOG from the operator) against the relay's:

```bash
python ros2_relay_check.py lab_$(date +%F)/B2.log <RAW_LOG of the session>
```

Pass: both loggers run at once without disturbing each other; the relay log's pose and LiDAR
lines match the vessel's log at 99 % or more (a lower share over Wi-Fi is written down, with the
drop rate from the relay's reports); the UDP log shows its usual 2 Hz.

### B4. Bridge on the relay, no-send (5 min)

```bash
python ros2_relay.py --listen-port 5052 --log lab_$(date +%F)/B4-relay.log
```

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 5052 --local-port 5002 --layout L1 --run-id lab-B4 --no-send --start-now
```

Pass: as A4 (decisions 0.49 to 0.60 s apart, every pose fresh), with the vessel still and while
it is carried.

### B5. Wi-Fi range and reconnection

With B2's set-up running, the laptop is carried to the distance expected at the basin's shore
station, and the Wi-Fi is switched off for 10 s and on again.

Pass: rates hold at the basin distance; after the Wi-Fi gap the relay's reports and the logger
resume by themselves (time to resume written down), or the restart needed is noted.

## Not in this plan

- Commands through the relay (`--vessel`, given explicitly on a bench port): whether the vessel accepts `$CMD` from a sender that
  never sent START is a question for the operator, tested at the basin with the vessel in the
  water and the operator's stop at hand.
- The bridge's switch to full-precision poses and the gyro yaw rate (bridge item B-3): once that
  lands, A4 and B4 are repeated with the relay's `--pose-decimals 3`. The November pose layout is
  done (2026-11-30: `udp_live_p3.py --pose-map nov2026`, the default), so the bridge's relay no
  longer needs `--pose-layout july`.

## Results

| Test | Date | Pass | Numbers and notes |
| --- | --- | --- | --- |
| A1 | | | |
| A2 | | | |
| A3 | | | |
| A4 | | | |
| A5 | | | |
| A6 | | | |
| A7 | | | |
| B1 | 2026-12-01 | part | domain 0; `/imu/data_raw` 100 Hz; `/scan` and `/map_odom` absent (the vessel's LiDAR not working); bag `lab_2026-12-01/bag` |
| B2 | 2026-12-01 | part | relay to logger 2 min 24 s, `R1.log`: IMU lines only (10 samples/s), `hey` answered, ran smoothly; no pose or LiDAR |
| B3 | 2026-12-01 | not run | LiDAR down |
| B4 | 2026-12-01 | not run | the bridge needs the LiDAR |
| B1 | 2026-12-03 | pass | `/scan` 10 Hz, `/map_odom` 50 Hz, `/imu/data_raw` 100 Hz, no gap over 0.42 s; bag `lab_2026-12-03/rosbag2_2026_12_03-11_17_30_0.mcap` (no `metadata.yaml`) |
| B2 | 2026-12-03 | pass | `R1.log`, `R1-1.log`: pose 50/s, second pose 50/s, LiDAR 2.0/s, IMU 10 samples/s, no decoder error, none lost; heading followed the turns; `GYRO` z same sign as the turn (96 %); scans show the walls; relayed lines equal the bag's poses (to the rounding) and scans (exactly) |
| B3 | 2026-12-03 | not run | |
| B4 | 2026-12-03 | pass | `lab-R2`: 316 decisions 0.50 s apart (93 % within 0.49-0.60 s, all within 0.47-0.61 s), every pose fresh; vessel still and carried. Sending run `lab-C6` the same (193 decisions); servos and propeller followed the policy (observed) |
| B5 | | | |
