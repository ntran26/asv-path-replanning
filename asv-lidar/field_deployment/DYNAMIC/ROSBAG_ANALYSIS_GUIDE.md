# Analysing a session: rosbag2 folder, the vessel's raw log and the shore logs

How the findings on the recording of 2026-11-26 were obtained (relay check, own-motion estimates,
SLAM pose jumps, IMU comparison), and the operations for an in-depth look at any session. Every
command runs from `field_deployment/DYNAMIC/`. Commands that use ROS need, in that tab:

```bash
source /opt/ros/jazzy/setup.bash
```

## 1. What each file is

| File | Written by | Holds | Clock |
| --- | --- | --- | --- |
| `rosbag2_<date>/metadata.yaml` | `ros2 bag record` (on the vessel) | the bag's index: storage format, duration, start, end, every topic with type, message count and QoS | nanoseconds since 1970 (UTC) |
| `rosbag2_<date>/<name>_0.mcap` | `ros2 bag record` | every message of every recorded topic, serialised (CDR), in MCAP chunks with an index | each message: the time it was **received** by the recorder; inside: the message's own `header.stamp` |
| `RAW_LOG.log` (or `D0-x-RAW.log`) | the vessel's own program | text lines: pose, LiDAR, and its on-board IMU (`GYRO`, `ACCEL`, `QUAT`) and servo outputs (`SRVO`) | `[HH:MM:SS.ffffff]` local time of the vessel's computer (no date), plus a millisecond counter on IMU lines |
| `<run>.log` (logger, sender) | `udp_raw_logger.py`, `udp_manoeuvre.py` | every datagram received, unchanged; the sender adds `#CMD` and `#MAN` lines | the vessel's stamps inside lines; `#CMD` lines carry this laptop's `t_unix` |
| `<run>.log.arrivals.csv`, `.meta.json` | the same | arrival time of each datagram on this laptop; options and how the run ended | this laptop's clock |
| relay `--log` file | `ros2_relay.py` | the lines the relay sent | this laptop's clock (`--stamp receive`) or the message stamps (`--stamp header`) |
| `p3_runs/<run>/decisions.jsonl`, `shadow.jsonl`, `telemetry.log` | `udp_live_p3.py` | one JSON line per decision; the shadow layer; every line received | `perf_counter` values, with the wall-clock start in the header |

The bag of 2026-11-26 (`~/rosbag2_2026_11_26-11_08_31`): MCAP, 1.4 GiB, 28 min (1,680 s),
1,121,503 messages on 23 topics, 15 with messages. The ones the field tools use:

| Topic | Type | Messages | Rate |
| --- | --- | --- | --- |
| `/map_odom` | `nav_msgs/msg/Odometry` | 144,658 | 86 Hz (144,658 / 1,680 s) |
| `/scan` | `sensor_msgs/msg/LaserScan` | 16,790 | 10 Hz |
| `/imu/data_raw` | `sensor_msgs/msg/Imu` | 167,790 | 100 Hz |
| `/odometry/filtered`, `/laser_odom`, `/pose` | Odometry, PoseWithCovarianceStamped | 144,587, 16,643, 1,233 | 86, 10, 0.7 Hz |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | 243,146, 2 | |
| `/map`, `/map_metadata` | OccupancyGrid, MapMetaData | 1,661 each | 1 Hz |
| `/Robot_Euler_Orientation` | `geometry_msgs/msg/Vector3` | 167,790 | 100 Hz |
| `/rosout`, `/diagnostics` | logs | 195,560, 1,678 | |

## 2. How the 2026-11-26 findings were obtained

```text
metadata.yaml ──ros2 bag info──▶ topics, types, counts → rates, duration, QoS
.mcap ──ros2_relay.py --bag──▶ relay_from_bag.log (the vessel's line format, 0.1 m)
       └─────────────────────▶ full.log (--pose-decimals 4, IMU 100 Hz, --stamp header)
relay_from_bag.log + RAW_LOG.log ──ros2_relay_check.py──▶ identical lines: pose 99.99 %, LiDAR 99.92 %;
                                                            IMU yaw-rate correlation 0.97
full.log ──ego_estimate_check.py──▶ u, v, r estimates against a reference; SLAM jumps 23/min
RAW_LOG.log ──udp_raw_logger.py --check──▶ line kinds and rates
```

1. **The index.** `ros2 bag info` (section 3) gave the topics and counts; counts over the
   duration gave the rates; the QoS told how the relay must subscribe.
2. **Bag to text.** `ros2_relay.py --bag` reads the MCAP with `rosbag2_py` (section 4.3), turns
   `/map_odom`, `/scan` and `/imu/data_raw` into the vessel's own line format, and writes them
   with the bag's receive times as stamps. No ROS graph and no network are involved.
3. **Against the vessel's log.** `ros2_relay_check.py` looks, for each pose and LiDAR line of
   `RAW_LOG.log`, for a relay line with the same text within 0.15 s (pose) or 0.3 s (LiDAR).
   Identical text means the relay formats exactly as the vessel does. The IMU lines differ (the
   vessel's `GYRO` comes from its own on-board IMU, not `/imu/data_raw`), so they are compared by
   correlation per axis.
4. **Own motion.** With poses at 4 decimals and stamps from the messages' headers,
   `ego_estimate_check.py` differences poses over ±0.25 s as a lag-free reference, and compares
   the bridge's estimates (0.1 m poses over 0.5 s, full-precision poses, the gyro) against it.
   Pose jumps from SLAM show as spikes in every pose-based estimate.

The commands, as run:

```bash
python3 ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log relay_from_bag.log --lidar-hz 0
```

```bash
python ros2_relay_check.py relay_from_bag.log 2026-11-26/RAW_LOG.log --out p3_bench/relay_check/summary.json
```

```bash
python3 ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log full.log --pose-decimals 4 --imu-hz 0 --stamp header
```

```bash
python ego_estimate_check.py full.log --out p3_bench/ego_estimate_check
```

## 3. `metadata.yaml`: the index

```bash
ros2 bag info ~/rosbag2_2026_11_26-11_08_31
```

Prints the storage, size, duration, start and end, and per topic the type and count. The YAML
itself has more: per topic the publisher's **QoS** (reliability, durability, history) and a type
hash. Read it directly for those:

```bash
less ~/rosbag2_2026_11_26-11_08_31/metadata.yaml
```

What to take from it:

- **Rate** of a topic = message count / duration (seconds). A topic far below its expected rate
  dropped messages during the recording.
- **Empty topics** (count 0) were subscribed but never published (`/slam_toolbox/update`).
- **QoS**: a reliable publisher can be read by a best-effort subscriber; a best-effort publisher
  cannot be read by a reliable one. The relay subscribes best effort (`--reliable` to change).
- **Start time** in nanoseconds since 1970: as a date,

  ```bash
  date -d @1795651711.653
  ```

- `version` and `storage_identifier` (`mcap`) say which reader is needed. An older bag may be
  `sqlite3` (`.db3` file); `ros2_relay.py --bag` handles both.

The YAML is rewritten if the bag is re-indexed (`ros2 bag reindex <folder>`), which repairs a
bag whose recording was cut off before the YAML was written.

## 4. The `.mcap` file: the messages

The file is binary (do not open it in an editor; 1.4 GiB). Three ways in.

### 4.1 Play it back into ROS, and inspect live

Tab 1 (a private domain, so the playback stays on this laptop):

```bash
export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

```bash
ros2 bag play ~/rosbag2_2026_11_26-11_08_31 --topics /map_odom /scan /imu/data_raw --start-offset 900 --rate 1.0
```

Useful options: `--start-offset S` (skip S seconds), `--playback-duration S`, `--rate 2.0` (twice
as fast), `-l` (loop), `--clock` (publish `/clock` for nodes using simulated time). Space pauses,
the right arrow steps one message while paused.

Tab 2, same two lines of set-up, then any of:

```bash
ros2 topic list
```

```bash
ros2 topic hz /scan
```

```bash
ros2 topic echo --once /map_odom
```

```bash
ros2 topic echo /imu/data_raw --field angular_velocity
```

```bash
rviz2
```

In RViz: Fixed Frame `map`, Add → By topic → `/scan` (LaserScan) and `/map_odom` (Odometry). The
field tools run on a playback exactly as on the vessel (`RELAY_LAB_TEST_PLAN.md`, Part A).

### 4.2 Turn it into the vessel's text lines

```bash
python3 ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log bag.log --lidar-hz 0 --imu-hz 0
```

Every line tool then works on it: `udp_raw_logger.py --check`, `log_replay_view.py`,
`ros2_relay_check.py`, `ego_estimate_check.py`. Options: `--pose-decimals 4` for full-precision
poses (the vessel writes 0.1 m), `--stamp header` for the messages' own times instead of the
recorder's, `--pose-layout july` for a reader in the July layout (the July bridge, or
`udp_live_p3.py --pose-map july`).

### 4.3 Read it in Python (any field of any topic)

`rosbag2_py` comes with ROS 2 Jazzy; run with `python3` after sourcing ROS. A template that
writes chosen fields of `/map_odom` to CSV:

```python
import csv, os
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

bag = os.path.expanduser("~/rosbag2_2026_11_26-11_08_31")
reader = rosbag2_py.SequentialReader()
reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="mcap"),
            rosbag2_py.ConverterOptions("cdr", "cdr"))
types = {t.name: t.type for t in reader.get_all_topics_and_types()}
reader.set_filter(rosbag2_py.StorageFilter(topics=["/map_odom"]))
msg_type = get_message(types["/map_odom"])

with open("map_odom.csv", "w", newline="") as fh:
    out = csv.writer(fh)
    out.writerow(["t_receive_s", "t_header_s", "x", "y", "qz", "qw", "vx", "wz"])
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        m = deserialize_message(data, msg_type)
        p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
        out.writerow([t_ns * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                      p.x, p.y, q.z, q.w, tw.linear.x, tw.angular.z])
```

Saved as `bag_to_csv.py` and run with `python3 bag_to_csv.py`. Other topics: change the topic
name and the fields (`ros2 interface show sensor_msgs/msg/LaserScan` lists a type's fields). For
`/scan`, `m.ranges` is the list of 720 ranges in metres (`inf` = no return), `m.angle_min` and
`m.angle_increment` give each beam's angle (counter-clockwise from the LiDAR's x axis). The yaw
from a quaternion: `math.degrees(2 * math.atan2(q.z, q.w))` for a vessel that stays level.

Each message has **two times**: `t_ns` from `read_next()` is when the recorder received it;
`header.stamp` is when the sensor or node produced it. Latency = the difference. Use
`header.stamp` for dynamics (velocities, rates), the receive time to judge the network.

### 4.4 Other tools (optional, installed by the user)

- **Foxglove** (desktop app) opens `.mcap` directly: plots of any field over time, the scan in
  3D, a timeline. The quickest way to browse a bag by eye.
- The **`mcap` command-line tool** (`mcap info`, `mcap cat --topics /map_odom --json`) prints
  messages as JSON without ROS.
- `ros2 bag convert` writes a filtered copy (selected topics or a time range) to a new bag, with
  an output YAML that names them; useful to share a small part of a large bag.

## 5. The vessel's raw log (`RAW_LOG.log`)

### 5.1 Line kinds and rates

```bash
python udp_raw_logger.py --check 2026-11-26/RAW_LOG.log
```

For 2026-11-26 (28 min): pose 147,146 lines (85 per s), LiDAR 17,064 (9.9 per s), and `GYRO`,
`ACCEL`, `QUAT`, `SRVO` 16,562 each (9.5 per s). One line held two records run together (a pose
and a `GYRO` without a line break), counted as "stamped, other".

| Line | Fields |
| --- | --- |
| pose `[ts]A,B,C` | position (m, 0.1 m steps) and heading (deg); since November 2026 `A, B` = map x, y and `C` = yaw counter-clockwise (`--pose-map nov2026`) |
| LiDAR `[ts][r0, ..., r719]` | range × 10, truncated; 0 = no return or 1.0 m or less |
| `[ts]<ms>,GYRO,x,y,z` | the on-board IMU's angular rate, deg/s |
| `[ts]<ms>,ACCEL,x,y,z` | acceleration, m/s² |
| `[ts]<ms>,QUAT,x,y,z,w` | orientation |
| `[ts]<ms>,SRVO,s1,s2,f1,f2` | servo outputs (about 1000-2000, neutral 1500) and two flags; s1, s2 = rudder, thruster (to be confirmed with the operator) |

### 5.2 Quick looks in the terminal

Start and end of the recording:

```bash
head -1 2026-11-26/RAW_LOG.log; tail -1 2026-11-26/RAW_LOG.log
```

Only the servo lines, as CSV (time, s1, s2):

```bash
grep ",SRVO," 2026-11-26/RAW_LOG.log | sed -E 's/^\[([^]]+)\][0-9]+,SRVO,([0-9]+),([0-9]+),.*/\1,\2,\3/' > srvo.csv
```

When the servos left neutral:

```bash
awk -F, '$2!=1500 || $3!=1500' srvo.csv | head
```

Only the gyro's z axis (yaw rate):

```bash
grep ",GYRO," 2026-11-26/RAW_LOG.log | awk -F, '{print $1","$5}' | head
```

### 5.3 Watch it

```bash
python log_replay_view.py 2026-11-26/RAW_LOG.log --pose-map nov2026 --rate 4 --full-track
```

`--start-s` and `--end-s` select a part; `--save-png` writes the last frame.

### 5.4 Decode it in Python

`log_parser.py` gives one frame per LiDAR line, with the pose, a speed from successive poses and
the 720 ranges in metres:

```python
from log_parser import BluefinStreamDecoder, frames_from_file

dec = BluefinStreamDecoder(pose_map="nov2026")
for f in frames_from_file("2026-11-26/RAW_LOG.log", dec):
    print(f.ts_str, round(f.x_m, 2), round(f.y_m, 2), round(f.yaw_deg, 1), round(f.speed_mps, 2), f.lidar_m.min())
    break
```

## 6. Commands against the servos (after the lab session)

The question: did each `$CMD` reach the rudder, with what mapping and what delay.

1. **Commands sent:** the `#CMD` lines of the sender's log, or `<run>.log.commands.csv` (time,
   rudder percent, S2, the text sent).

   ```bash
   grep "^#CMD" lab_2026-12-01/C1.log | head
   ```

2. **Servo outputs:** the `SRVO` lines of the vessel's raw log of the same minutes (section 5.2).
3. **Common clock.** The vessel's lines are stamped by the vessel's computer; the `#CMD` lines by
   this laptop. The pose lines appear in both logs with identical text (the sender's log holds the
   vessel's lines as received). Matching them gives the offset between the two clocks, as
   `ros2_relay_check.py` does for the relay:

   ```bash
   python ros2_relay_check.py lab_2026-12-01/C1.log <vessel RAW_LOG of the session>
   ```

   Its summary gives the stamp offset of the matched lines.
4. **Mapping:** for each step, the steady s1 against the commanded rudder percent (and s2 against
   S2): a straight line through 1500 gives microseconds per percent, and its sign confirms the
   rudder sign.
5. **Delay:** time of the first `SRVO` change after each `#CMD` change, on the common clock. The
   raw log has `SRVO` at about 10 Hz, so the delay is known to about ±0.1 s.

## 7. Recording a session for later

A bag on this laptop, beside the relay, of only what the field tools use:

```bash
ros2 bag record -s mcap -o lab_2026-12-01/bag /map_odom /scan /imu/data_raw /tf /tf_static
```

Ctrl+C ends it and writes `metadata.yaml`. Everything is analysed as in sections 3 and 4. With
`ros2 bag record -a` every topic is recorded (as the vessel did on 2026-11-26: 1.4 GiB for
28 min).

## 8. Pitfalls

- **Three clocks.** Bag receive time (UTC ns), message header stamps (the vessel's ROS clock), and
  `[HH:MM:SS]` lines (local time, no date). Line stamps are local time: 11:08 in the raw log of
  2026-11-26 is 00:08 UTC (UTC+11).
- **Pose layout.** The vessel's lines changed layout in November 2026 (`nov2026`); July and
  February logs are `july`. The wrong layout mirrors the track.
- **LiDAR zeros** mean "nothing" and also "1.0 m or closer". Ranges are truncated to 0.1 m.
- **0.1 m pose steps** make speeds from consecutive poses noisy (section 2, item 4); difference
  over 0.5 s, or use full-precision poses from the bag.
- **SLAM jumps**: the map pose jumps (median 0.13 m, up to 2.5 m, about 23 per minute on
  2026-11-26); every pose-based speed spikes for 0.5 s after one.
- **Two IMUs**: `/imu/data_raw` (ROS) is not the source of the raw log's `GYRO`; they agree on yaw
  rate only.
