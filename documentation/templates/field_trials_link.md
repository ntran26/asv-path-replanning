# Field trials: the telemetry link

Code reference for the scripts that bring the vessel's data to the shore laptop, record it and
show it: `log_parser.py`, `fake_vessel_replay.py`, `ros2_relay.py`, `udp_raw_logger.py`,
`telemetry_view.py` and `log_replay_view.py`. All of them live in
`asv-lidar/field_deployment/DYNAMIC/` and are run from that folder.

The bridge that runs the policy on this data (`p3_bridge.py`, `udp_live_p3.py`) is described in
`field_trials_bridge.md`, and the calibration sender (`udp_manoeuvre.py`) in
`field_trials_manoeuvre.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Bring the vessel's data to the shore laptop, record it and show it. |
| **Input** | text lines over UDP, ROS 2 topics or a recorded bag |
| **Output** | a raw log, and `BluefinFrame` objects: one LiDAR scan with pose and motion |
| **Run** | `python udp_raw_logger.py --out <log>` records the odom relay; `python log_replay_view.py <log>` replays |
| **Read first** | nothing; this is the first document of the field trials |
| **Read next** | [field_trials_bridge.md](field_trials_bridge.md) |

## Contents

1. Purpose and scope
2. System overview
3. Conventions: line formats, frames, units and ports
4. `log_parser.py`: the decoder
5. `fake_vessel_replay.py`: a stand-in vessel
6. `ros2_relay.py`: the ROS 2 relay
7. `udp_raw_logger.py`: the raw logger
8. `telemetry_view.py`: the live window
9. `log_replay_view.py`: replaying a saved log
10. Glossary

---

## 1. Purpose and scope

The vessel (the Bluefin) runs its own computer with ROS 2. Its pose comes from SLAM on the LiDAR
(`slam_toolbox`), and its LiDAR and IMU are published as ROS topics. The shore laptop receives
these data in one of two ways:

- **The vessel's UDP stream.** The vessel-control laptop (operator side) sends text lines over
  UDP, about two per second, after a handshake. This is the link used in February, July and
  November 2026.
- **The ROS 2 relay.** The shore laptop subscribes to the ROS topics itself and turns them into
  the same text lines, with more precise poses, true time stamps and the IMU.

Every downstream tool (logger, manoeuvre sender, bridge) reads the same text format, so either
source can feed them without code changes. This document explains that format and every line of
the code that produces, records, decodes and displays it.

## 2. System overview

```text
  Vessel computer (ROS 2)                       Shore laptop
  ───────────────────────                       ────────────
  /map_odom  (86 Hz)  ─┐
  /scan      (10 Hz)  ─┼─ ROS 2 network ──▶ ros2_relay.py ──┐  text lines over UDP
  /imu/data_raw (100) ─┘                       (port 5051)  │  (one line per datagram)
                                                            ▼
  Vessel-control laptop ── UDP 2 Hz ──────────────────▶ udp_raw_logger.py ──▶ <out>.log
  (port 5050, after START)                              udp_manoeuvre.py       (raw, unchanged)
                                                        udp_live_p3.py ──▶ $CMD back to 5050
                                                            │
                                                            ▼
                                     log_parser.BluefinStreamDecoder ──▶ BluefinFrame
                                     telemetry_view.TelemetryView    ──▶ window

  Offline:  fake_vessel_replay.py  (a saved log played as the vessel's UDP stream)
            log_replay_view.py     (a saved log played into the window)
            ros2_relay.py --bag    (a recorded ROS bag written as a raw log)
```

The handshake is the same everywhere: a tool sends the text `START` to the vessel's port, and the
vessel (or the relay, or the stand-in vessel) replies with `hey` and starts sending lines to the
address the `START` came from. A relay adds its description (the `#RELAY` line), and the tool then says
`HERE` every 2 s, so that the relay can forget a tool that has ended or moved to the other relay. A tool
reads the datagrams of its own server only (`field_common.Server`, `field_trials_bridge.md`,
section 5.3).

## 3. Conventions

### 3.1 Line formats

Every line begins with a time stamp in brackets, `[HH:MM:SS.ffffff]` (hours, minutes, seconds,
microseconds, local clock of the computer that wrote it).

| Kind | Example | Meaning |
| --- | --- | --- |
| Pose | `[11:08:36.543843]-000.0,+000.0,-005.6` | three signed numbers A, B, C: position (m) and heading (deg); the mapping to x, y and heading is the *pose layout* (section 3.3) |
| LiDAR | `[11:08:36.543843][  0, 95,152, ...]` | 720 integers: range in decimetres, truncated; 0 means no return or a return of 1.0 m or less |
| IMU (vessel log) | `[11:08:36.543843]006685016,GYRO,+000.000000,+000.000000,-000.062500` | a millisecond counter, then GYRO (deg/s), ACCEL (m/s²), QUAT (x, y, z, w) or SRVO (servo values) |
| HDG (July) | `[13:32:07.817313][01935] HDG:350.75` | a reference heading with a sequence number |
| RC (July) | `[13:32:07.817313][01936] S1:1500 S2:1500 RC` | radio-control servo values: S1 rudder, S2 thruster |
| Handshake reply | `hey` | the vessel's answer to `START`, repeated about twice a second |
| Command (to the vessel) | `$CMD,-0.10,50` | rudder and throttle; written only by the manoeuvre sender and the bridge |

### 3.2 Frames and angles

- **Map frame (ROS).** `/map_odom` gives the vessel's position `base_link` in the `map` frame,
  x and y in metres, yaw counter-clockwise from +x (the usual ROS convention, right-handed, z up).
- **Pose frame (field tools).** The field tools use x to the right and y "up the basin", with
  heading measured **clockwise from +y** (a compass-like convention, 0° = +y, 90° = +x). This is
  also the simulator's convention.
- A heading ψ clockwise from +y has the forward unit vector (sin ψ, cos ψ) and the starboard
  (right-hand) unit vector (cos ψ, −sin ψ).
- **LiDAR beam order.** After decoding, beam i lies i × 0.5° clockwise from the bow
  (720 beams × 0.5° = 360°).

### 3.3 Pose layouts

The three numbers of a pose line, A, B and C, are read in one of two ways:

| Layout | x | y | heading (clockwise from +y) | Used by |
| --- | --- | --- | --- | --- |
| `july` | B | −A | −C | the February and July 2026 logs; `log_parser`'s default; the bridge with `--pose-map july` |
| `nov2026` | −B | A | −C | the vessel's output since November 2026; the logger, manoeuvre sender, window and Paper 3 bridge by default |

With the November output, A is the map x, B the map y and C the map yaw (counter-clockwise). The
`nov2026` reading therefore puts the field +y along the map +x axis, the field +x along the map
−y axis, and turns a counter-clockwise yaw into a clockwise heading. Reading a November log with
the July layout rotates everything by 180°: the vessel appears to move stern first.

### 3.4 Ports

| Port | Who listens | Note |
| --- | --- | --- |
| 5050 | the vessel (or `fake_vessel_replay.py`) | receives `START` and `$CMD` |
| 5000 | the shore tool (logger, manoeuvre sender or bridge) | receives the stream; one tool at a time |
| 5051, 5052 | `ros2_relay.py` with the map and the odometry pose | each receives `START` from several tools at once |
| 5001 to 5003 | the shore tools on the relays | one tool per port; the same port serves either relay |
| 15000, 15050, 15051 | bench tests | kept apart from the live ports |

---

## 4. `log_parser.py`: the decoder

### 4.1 Purpose

Turns a stream of text lines into **frames**. A frame is produced each time a LiDAR line arrives
and carries the LiDAR scan together with the latest pose, the speeds derived from the poses, and
the latest IMU, servo, HDG and RC values. The July bridge, the Paper 3 bridge and the analysis
tools all decode through this class.

| Input | Output |
| --- | --- |
| text lines, one at a time (`feed(line)`), or a log file (`frames_from_file`) | `BluefinFrame` objects, one per LiDAR line, once a pose has been seen |

Two behaviours are available:

- **Default (July 2026):** July pose layout; velocity from two consecutive pose lines; IMU lines
  are read but nothing depends on them.
- **`BluefinStreamDecoder.raw_format()` (the vessel's raw log, November 2026):** `nov2026` layout;
  velocity from the pose about 0.5 s earlier. The raw log repeats pose lines in bursts about 1 ms
  apart with 0.1 m steps, so a difference between consecutive lines would be mostly rounding
  noise.

### 4.2 Module header and imports

@code field_deployment/DYNAMIC/log_parser.py | from __future__ | import time

- `from __future__ import annotations` lets type hints refer to classes defined later in the file.
- `re` provides regular expressions, used to recognise each line format.
- `numpy` holds the LiDAR scan as an array and does the vector arithmetic.
- `dataclass` generates the constructor and printing for the frame container.
- `time` is used only by the demonstration at the end of the file.

### 4.3 The frame container: `BluefinFrame`

@code field_deployment/DYNAMIC/log_parser.py::BluefinFrame

A `@dataclass` is a class whose fields are declared with type hints; Python writes the
`__init__` from them. The fields, in groups:

- **Time.** `t_sec` is seconds since the first stamped line of the run (the decoder's time
  origin); `ts_str` is the original stamp text, kept for logging.
- **Pose.** `x_m`, `y_m` in metres and `yaw_deg` in degrees, already in the pose frame of
  section 3.2 (heading clockwise from +y).
- **World-frame velocity.** `vx_mps`, `vy_mps` are the rates of change of x and y;
  `speed_mps` = √(vx² + vy²).
- **Yaw rate.** `yaw_rate` in degrees per second, positive clockwise (the same sign as the heading).
- **Body-frame velocity.** `u_body_mps` is the speed along the bow (surge) and `v_body_mps` the
  speed across it (sway), positive to port (see section 4.8).
- **LiDAR.** `lidar_m` holds the ranges in metres, one per beam.
- **Latched July values.** `hdg_ref_deg`, `s1`, `s2` and `seq` hold the latest HDG and RC
  lines, or `None` when the stream has none.
- **Latched raw-log values.** `gyro_dps`, `accel_mps2`, `quat_xyzw` and `srvo` hold the latest
  IMU and servo lines. `imu_t_sec` is the time of the latest one on the run's clock, and
  `imu_counter_ms` is its millisecond counter. All are `None` on a stream without them.

### 4.4 Small helpers

@code field_deployment/DYNAMIC/log_parser.py::_ts_to_seconds

Splits `HH:MM:SS.ffffff` into its parts and returns seconds of the day:

$$t = 3600\,h + 60\,m + s + \frac{\mu s}{10^6}$$

@code field_deployment/DYNAMIC/log_parser.py::_wrap_360

@code field_deployment/DYNAMIC/log_parser.py::_wrap_180

- `_wrap_360` maps any angle into [0, 360). The extra `+ 360` and second `% 360` guard against
  negative results in languages where `%` can be negative; in Python one `%` already suffices.
- `_wrap_180` maps an angle *difference* into [−180, 180), the shortest signed turn. For example,
  from 359° to 1° the difference is +2°, not −358°.

@code field_deployment/DYNAMIC/log_parser.py::_parse_int_list_csv

Splits the text between the LiDAR brackets at the commas, strips the spaces, skips empty pieces
and builds an `int32` array with `np.fromiter`, without an intermediate Python list.

@code field_deployment/DYNAMIC/log_parser.py::_rotate_lidar_by_degrees

Rotates a 720-beam scan by a whole number of beams. One beam is 0.5°, so a rotation of d degrees
is 2d beams; `np.roll` shifts the array circularly. The rotation corrects a different zero index
between the real sensor and the simulator (`lidar_angle_offset_deg`, 0 by default).

@code field_deployment/DYNAMIC/log_parser.py::_downsample_stride

Keeps `out_n` evenly spaced beams: indices ⌊k·n/out_n⌋ for k = 0 … out_n−1. With
`out_n` = 720 (the default) the scan is returned unchanged.

### 4.5 Pose layouts

@code field_deployment/DYNAMIC/log_parser.py | # Streaming | }

`POSE_MAPS` holds one small function per layout (section 3.3). Each takes the three numbers
(A, B, C) and returns (x, y, heading). `lambda a, b, c: (b, -a, -c)` is an unnamed function, the
same as a three-line `def`.

### 4.6 The line patterns

@code field_deployment/DYNAMIC/log_parser.py | _re_hdg | < def __init__

Each pattern is compiled once, when the class is defined. The pieces:

- `^` and `$` anchor the pattern to the start and end of the line, so a partial match is refused.
- `\[` and `\]` match literal brackets; `\d{2}` exactly two digits; `\d+` one or more.
- `(?P<name>...)` is a named group: the matched text is later read with `m.group("name")`.
- `[-+]\d+\.\d+` is a signed decimal number such as `-000.0`. A pose line is exactly three of
  them, separated by commas.
- `_re_lidar` accepts any text between the second pair of brackets (`.*`); the values are checked
  when they are parsed.
- `_re_vessel` matches the vessel's IMU and servo lines: a counter, one of four labels, then
  numbers.

The groups of `_re_pose` are named `y`, `x`, `yaw` for historical reasons (the July reading). The
code passes them on in the order they appear, as A, B, C, and the layout function decides what
they mean.

### 4.7 Construction

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.__init__

The keyword-only arguments (after `*`) configure the decoding:

| Argument | Default | Effect |
| --- | --- | --- |
| `lidar_out_beams` | 720 | beams kept after downsampling |
| `lidar_angle_offset_deg` | 0 | rotation of the scan (section 4.4) |
| `lidar_max_m` | 16 | the sensor's maximum range; ranges are clipped to it |
| `lidar_unit_scale` | 0.1 | decimetres to metres |
| `lidar_out_of_range` | True | a 0 (no return) becomes `lidar_max_m`, the simulator's value for "nothing seen" |
| `pose_map` | `"july"` | the pose layout |
| `velocity_window_s` | 0 | 0: speeds from consecutive poses; more than 0: from the pose this long before |

The rest of the constructor creates the state that persists between lines:

- the pose history for the windowed speed;
- the unwrapped heading, which keeps counting past 360° so that differences stay continuous;
- the latched IMU, HDG and RC values;
- the time origin `_t0`;
- the last pose and its time, the last velocity tuple, and the highest speed seen so far.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.raw_format

A `@classmethod` is called on the class itself (`BluefinStreamDecoder.raw_format()`). It sets
the two raw-log defaults with `setdefault`, so a caller can still override either one, and
builds the decoder.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder._real_time

Seconds since the first line that sets the origin. The first such line defines `_t0`; every
later time is relative to it.

### 4.8 Feeding one line: `feed`

`feed` tries the patterns in a fixed order. Every kind except LiDAR only updates the stored
state and returns `None`; a LiDAR line returns a frame.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.feed | def feed | < # 0. RC

- Blank lines are skipped.
- **IMU and servo lines.** The values are converted to floats, and a malformed line is ignored.
  Depending on the label, the three-axis gyro (deg/s), the three-axis acceleration (m/s²), the
  four-component quaternion or the four servo integers are stored. A wrong number of values
  makes the line ignored.
- The time of the IMU line is taken relative to the origin **without setting it**. The origin
  stays the first pose, LiDAR, RC or HDG line, as it was before IMU lines were read. This keeps
  every earlier result unchanged.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.feed | # 0. RC | < # 2. Pose

RC and HDG lines (July) latch their sequence number and values.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.feed | # 2. Pose | return None

**Pose line, windowed speeds** (`velocity_window_s` > 0):

1. The line's time is converted, and the layout function turns (A, B, C) into (x, y, ψ).
2. The heading is *unwrapped*: each new heading adds the shortest turn from the previous one,
   so a pass through north gives 359 → 361 instead of 359 → 1.
3. The pose is appended to a history. Old entries are dropped while the second-oldest is still
   at least one window old, so the oldest entry stays the newest pose that is at least one window
   back.
4. If that entry is at least half a window old, the velocity is the difference quotient over
   it:

$$v_x = \frac{x - x_0}{\Delta t},\quad v_y = \frac{y - y_0}{\Delta t},\quad r = \frac{\psi_{unwrapped} - \psi_0}{\Delta t}$$

5. The body-frame components project the world velocity onto the bow and across it:

$$u = v_x \sin\psi + v_y \cos\psi,\qquad v = -v_x\cos\psi + v_y\sin\psi$$

   u is the component along the forward vector (sin ψ, cos ψ). v is the component along
   (−cos ψ, sin ψ), the port direction, so a vessel sliding to port has v > 0.

6. A new highest speed is printed (a diagnostic kept from July), and the pose is stored as the
   latest.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.feed | # Velocity and | return None

**Pose line, consecutive speeds** (default, July). The same formulas, applied to the previous
pose line. The time step must exceed 1 µs, which guards against duplicate stamps. The heading
change goes through `_wrap_180` because the July path does not unwrap.

@code field_deployment/DYNAMIC/log_parser.py::BluefinStreamDecoder.feed | # 3. LiDAR

**LiDAR line.** This is the only branch that returns a frame.

1. The integers are parsed and scaled to metres (× 0.1).
2. `[::-1]` reverses the array. The vessel lists the beams counter-clockwise; reversed, beam i
   lies i × 0.5° clockwise from the bow, the simulator's order.
3. Zeros (no return, or a return of 1.0 m or less) become the maximum range, and every value is
   clipped to [0, 16] m.
4. The optional rotation and downsampling are applied.
5. Without a pose yet, no frame can be built, and `None` is returned.
6. Otherwise a `BluefinFrame` is filled from the latest pose, the latest velocity tuple and every
   latched value.

The LiDAR time stamp is the frame's time. The pose inside the frame is the latest one received
*before* the scan, so a frame pairs a scan with a slightly older pose. The Paper 3 bridge pairs
scans and poses more carefully (`field_trials_bridge.md`).

### 4.9 Reading a whole file

@code field_deployment/DYNAMIC/log_parser.py::frames_from_file

A *generator*: `yield` hands back one frame at a time while the file is read line by line, so a
long log never has to fit in memory. `errors="ignore"` drops bytes that are not valid text
instead of stopping.

### 4.10 The July observation dictionary

@code field_deployment/DYNAMIC/log_parser.py::frame_to_gym_obs

Builds the Paper 2 (July) policy's observation dictionary from a frame. With `origin_xyh` the
pose is made relative to a starting pose. `tgt` and `target_heading` are placeholders (0); the
July bridge fills them itself. The Paper 3 policy does not use this function: its 70-value
observation is built by the simulator's own code (`field_trials_bridge.md`).

### 4.11 Command-line demonstration

@code field_deployment/DYNAMIC/log_parser.py | if __name__ | print(f"Decoded

`python log_parser.py test_1.log` decodes `data/test_1.log` and prints each frame's pose, speeds
and LiDAR extremes, at about ten frames per second.

---

## 5. `fake_vessel_replay.py`: a stand-in vessel

### 5.1 Purpose

Plays a saved log over UDP as the vessel would, so the shore tools can be tested without the
vessel. It waits for `START` and then sends each line of the log to the sender, paced by the
lines' own time stamps.

```bash
python fake_vessel_replay.py --log 2026-07-03/1.log --port 15050 --bind-ip 127.0.0.1
```

### 5.2 Code

@code field_deployment/DYNAMIC/fake_vessel_replay.py | # Timestamp | return hh

The stamp at the start of a line is converted to seconds of the day. A line without a stamp
returns `None` and is not sent. The variable named `ms` holds microseconds, hence the division by
10⁶.

@code field_deployment/DYNAMIC/fake_vessel_replay.py | def main | print("[FAKE VESSEL] Ignoring

- The options give the address to listen on (`--bind-ip`, `--port`), the log, the replay speed,
  whether to drop RC lines, and whether to loop.
- `bind_udp` takes the port for this program alone (`field_common.py`, bridge document, section 5.3).
- The loop waits for a datagram whose text is exactly `START` and remembers the address it came
  from; anything else is printed and ignored. The format strings print their `{}` literally,
  since `print` is given extra arguments and not `.format`.

@code field_deployment/DYNAMIC/fake_vessel_replay.py | def replay_once | time.sleep(1

`replay_once` reads the log line by line. For each stamped line it sleeps for the gap since the
previous line, divided by `--speed`, then sends the line with its newline. Lines are sent one per
datagram, as the vessel does. Unlike the vessel, it sends no `hey`: the July logs contain none.
With `--loop` the log restarts after a one-second pause.

---

## 6. `ros2_relay.py`: the ROS 2 relay

### 6.1 Purpose

Subscribes to the vessel's ROS 2 topics on the shore laptop and serves the field tools as the
vessel's UDP link does: a tool sends `START`, the relay answers `hey` and streams lines in the
vessel's own text format. Several tools can listen at once.

| ROS topic | Message type | Line written | Rate |
| --- | --- | --- | --- |
| `/map_odom` (`--pose-source map`, default) or `/odometry/filtered` (`--pose-source odom`) | `nav_msgs/Odometry` | pose | every message (86 Hz on 2026-11-26, 50 Hz on 2026-12-03) |
| the other of the two | `nav_msgs/Odometry` | second pose: `ODOM,` or `MAP,` before the values | every message |
| `/scan` | `sensor_msgs/LaserScan` | LiDAR | `--lidar-hz` (default 2; 0: every scan, 10 Hz) |
| `/scan`, with all scans (CONFIG) | `sensor_msgs/LaserScan` | `SCAN` before the values | the scans between the LiDAR lines, 8 Hz |
| `/imu/data_raw` | `sensor_msgs/Imu` | GYRO, ACCEL, QUAT | `--imu-hz` (default 10; 0: every message; −1: none) |

Two modes:

- **live:** ROS subscriptions;
- **`--bag`:** a recorded bag written as a raw log, without a network.

Its tests are in a script of their own (section 6.9).

**Pose source.** `--pose-source map` takes `/map_odom`: base_link in the SLAM map of the pool, tied
to its walls, with SLAM's corrections (jumps of up to 2.5 m on 2026-11-26). `--pose-source odom`
takes `/odometry/filtered`: base_link in the odom frame of the vessel's EKF, smooth, with its zero (heading included) wherever the odometry was last reset. The vessel
publishes no `/odom` topic. `--pose-topic` takes any other `nav_msgs/Odometry` topic. Each relay also
sends the other source's pose, so every log holds both, and the bridge's `--pose-source map` takes its heading
from it. The two positions are compared at the pool (`POOL_SESSION_S1.md`).

It needs ROS 2 Jazzy loaded (`source /opt/ros/jazzy/setup.bash`) and Python 3.12 (`python`). The relay is
checked against the vessel's own log of 2026-11-26: every pose line and 99.9 % of the LiDAR lines
are reproduced character for character.

### 6.2 Imports and constants

@code field_deployment/DYNAMIC/ros2_relay.py | import argparse | IMU_COUNTER_MOD

- The standard library covers the network (`socket`), times and dates, and the command line.
  `numpy` converts the LiDAR array.
- The ROS modules (`rclpy`, message types, `rosbag2_py`) are imported **inside** the functions
  that need them, so `--help` and the tests work without ROS.
- `SESSION` names the current session's folder.
- `RELAY_PORTS` (`field_common.py`) gives each pose source its own port, 5051 for the map and 5052 for
  the odometry, so that both relays run together. Both keep off the tools' 5000 and the vessel's 5050.
- `POSE_SOURCES` maps `--pose-source` to its topic: `map` to `/map_odom`, `odom` to
  `/odometry/filtered`.
- `LIDAR_MIN_M = 1.0`: the vessel writes 0 for returns of 1.0 m or less, and the relay copies that
  rule.
- `VESSEL` is where commands go unless `--vessel` says otherwise. From `BENCH_PORT` up, a relay forwards
  none by default, so that a bench test cannot reach the vessel.
- `IMU_COUNTER_MOD` keeps the millisecond counter at nine digits, as the vessel prints it.

### 6.3 Line formatting functions

@code field_deployment/DYNAMIC/ros2_relay.py::stamp_text

Formats a Unix time (seconds since 1970) as `[HH:MM:SS.ffffff]` in the laptop's local time zone,
which is how the vessel stamps its own log.

@code field_deployment/DYNAMIC/ros2_relay.py::yaw_deg

Extracts the heading (rotation about the vertical axis) from an orientation quaternion
(x, y, z, w), the standard yaw of the Z-Y-X Euler angles:

$$\text{yaw} = \operatorname{atan2}\bigl(2(wz + xy),\; 1 - 2(y^2 + z^2)\bigr)$$

The result is in degrees, counter-clockwise from the map +x axis.

@code field_deployment/DYNAMIC/ros2_relay.py::pose_line

- `layout="vessel"` writes the position and yaw as they are: A = x, B = y, C = yaw. This is what
  the vessel itself writes since November 2026.
- `layout="july"` negates x and y, giving −A, −B, C. A reader in the July layout then decodes
  x = B′ = −B and y = −A′ = A, the same position as a `nov2026` reader of the vessel layout. A
  reader in the July layout (the July bridge, or the Paper 3 bridge with `--pose-map july`) can
  therefore read relay lines correctly; the Paper 3 bridge's default needs the vessel layout.
- The format `%+05.1f` (for one decimal) prints a sign, at least five characters and one decimal
  place, as in `-000.0`. `--pose-decimals 3` gives millimetres, which removes the vessel's 0.1 m
  rounding (`ego_estimate_check.py` measured the effect).

@code field_deployment/DYNAMIC/ros2_relay.py::lidar_values

Copies the vessel's conversion exactly:

1. The ranges are converted to 32-bit floats, as in the ROS message, so every comparison rounds
   the same way.
2. A range that is infinite or not-a-number (no return), or not above 1.0 m, becomes 0.
3. The rest is multiplied by 10 and truncated (`floor`) to an integer number of decimetres.

`np.where(condition, a, b)` picks `a` where the condition holds and `b` elsewhere, element by
element.

@code field_deployment/DYNAMIC/ros2_relay.py::lidar_line

Joins the integers, each printed three characters wide (`%3d`), inside brackets after the stamp.

@code field_deployment/DYNAMIC/ros2_relay.py::imu_lines

Writes three lines from one IMU message, all sharing the stamp and a counter. The counter is the
message's own time in milliseconds, modulo 10⁹, printed with nine digits. The gyro is converted
from rad/s (ROS) to deg/s (the vessel's unit). Each value is printed as `%+011.6f`: a sign, 11
characters wide, six decimals.

### 6.4 The rate gate: `RateGate`

@code field_deployment/DYNAMIC/ros2_relay.py::RateGate

**Problem.** The bridge decides once per LiDAR line and ignores a line that comes less than
0.4 s after the previous decision. The LiDAR publishes at about 10 Hz (scans about 0.098 s
apart), and the policy expects a decision every 0.5 s, so the relay must pass one scan in five,
evenly.

**How it works.** `due` is the time from which the next message may pass. A message passes when
two conditions both hold:

1. its time has reached `due`;
2. it is at least 0.85 periods after the last one passed (`MIN_SPACING`).

Each pass moves `due` forward by exactly one period, not to "now plus a period". Over many
messages the average rate is therefore exactly `hz`, and no drift builds up. With scans every
0.098 s the passed intervals alternate between 0.49 s and 0.59 s (5 or 6 scans), and two passes
are never closer than 0.425 s, which is above the bridge's 0.4 s limit.

The first `if` restarts the gate in three cases: on the first message, after a gap of more than
two periods (a pause), and when the clock jumps back (a bag restarted). `hz` = 0 passes every
message. The times are the messages' own stamps, so the gate behaves the same live and on a bag.

### 6.5 The UDP side: `UdpLink`

@code field_deployment/DYNAMIC/ros2_relay.py::UdpLink.__init__

- One UDP socket is bound to the listening address and set non-blocking, so `poll` can check for
  datagrams without waiting. `getsockname()[1]` reads back the port actually bound, which matters
  when 0 (any free port) is given in the tests.
- A second socket is created only when there is a vessel address, for forwarding commands. `last_cmd` keeps the last
  command passed on.
- `clients` holds the address of each tool that sent a handshake, with the time it was last heard.
- `header` is the `#RELAY` line that answers a handshake.
- `log` is an optional text file, line-buffered (`buffering=1`) so each line reaches the disk at
  once.
- `counts` holds the totals shown in the reports.

@code field_deployment/DYNAMIC/ros2_relay.py::UdpLink.poll

Called every 10 ms by a ROS timer:

1. Reads every waiting datagram. `BlockingIOError` means none is left. `ConnectionResetError`
   (Windows, after a send to a closed port) is skipped.
2. A datagram starting with `$` is a command, and also a sign of life. With a vessel address it is forwarded unchanged to the
   vessel's command port; otherwise it is counted and dropped, and the first drop is reported. If the
   network to the vessel is down, the failed send is counted and the relay goes on: `poll` runs in a
   ROS timer, where an error would end the program.
3. Any other datagram is a handshake or a sign of life. A new sender is added to `clients` and gets
   `hey` and the `#RELAY` line at once, and so does a known sender that starts again. `HERE` from a known
   sender only renews its time.
4. A client silent for `CLIENT_SILENT_S` is forgotten. The relay of one pose source thus stops streaming
   to a port soon after the tool there has moved to the other.
5. Every `1/hey_hz` seconds each client gets another `hey`, as the vessel sends them.

@code field_deployment/DYNAMIC/ros2_relay.py::UdpLink._send

Sends one line with its newline. A send error (a client gone) is counted, never raised, so one
lost client cannot stop the relay.

@code field_deployment/DYNAMIC/ros2_relay.py::UdpLink.emit

Counts the line by kind, writes it to the log file, and sends it to every client. `list(...)`
takes a copy, so the list may change while it is being walked.

@code field_deployment/DYNAMIC/ros2_relay.py::UdpLink.close

Closes the log and both sockets. If the last command passed on was not zero, the zero command is sent
to the vessel three times first: once the relay has ended, the tools' own zero commands can no longer
reach it.

### 6.6 Turning messages into lines: `Formatter`

@code field_deployment/DYNAMIC/ros2_relay.py::Formatter

- The constructor creates one rate gate for the LiDAR and one for the IMU.
- `msg_stamp` reads a message's own time from its header: seconds plus nanoseconds × 10⁻⁹.
- `line_time` chooses the time written on the line. `--stamp receive` (default) uses the laptop's
  clock at arrival, as the vessel stamps its own lines. `--stamp header` uses the message's time,
  which makes a bag's output comparable with the vessel's log of the same minutes.
- `pose` reads the position and orientation from an `Odometry` message and returns one pose
  line. Poses are never gated.
- `scan` passes the LiDAR through its gate, judged on the message's own time, and returns one
  LiDAR line or none. With `--all-scans` a scan that the gate holds back goes out as a `SCAN` line. The LiDAR lines are the same
  with and without the option, so a tool that does not know the name notices nothing.
- `imu` returns nothing when the IMU is off (`--imu-hz -1`) or gated; otherwise it returns the
  three IMU lines.

Each method returns a list of `(kind, line)` pairs, so the caller treats every topic the same way.

### 6.7 Live mode: `run_live`

@code field_deployment/DYNAMIC/ros2_relay.py::header_line

The first line of `--log`, and the answer to a handshake: `#RELAY,` and a JSON object with the pose source and topic, the
decimals, the layout, the scan and IMU topics and rates, whether all scans are sent, the stamp, and the listening address,
command target and `ROS_DOMAIN_ID` (live) or the bag (bag mode). A relay log therefore says which
source it carries. The line starts with `#`, so every tool that reads logs skips it as a comment.

@code field_deployment/DYNAMIC/ros2_relay.py::run_live | def run_live | return f

1. The ROS modules are imported here. Without ROS loaded, the program stops with the command that
   loads it.
2. The UDP link is created with the header line, which is also written to the log; then the formatter, and ROS
   is initialised with one node named `asv_shore_relay`.
3. **Quality of service (QoS).** By default the relay uses ROS's sensor-data profile (best effort,
   recent messages only), which accepts both best-effort and reliable publishers. `--reliable`
   asks for reliable delivery.
4. `cb(kind_fn)` builds a callback for one topic: each message is formatted with the arrival time
   `time.time()`, and every resulting line is emitted.

@code field_deployment/DYNAMIC/ros2_relay.py::run_live | node.create_subscription | rclpy.shutdown

5. One subscription per topic; the IMU is skipped with `--imu-hz -1`.
6. A 10 ms timer runs `link.poll`, so handshakes and commands are handled between messages.
7. Every `--report-s` seconds, `report` prints the rate of each kind since the previous report,
   the number of listening tools and the command counts. If no pose arrived, it names the
   `ROS_DOMAIN_ID` to check: a wrong domain is the most common reason for silence.
   The start-up lines name the pose source and topic first (with odom: heading 0 is the
   odometry's last reset), then the address, topics, rates, layout, domain and command target.
8. `rclpy.spin(node)` runs the callbacks until Ctrl+C or a closed terminal (`stop_on_signals`). Both ways ROS can end (a keyboard
   interrupt or an external shutdown) are caught, so the program ends without an error trace.
   The `finally` block prints the totals and closes everything.

### 6.8 Bag mode: `run_bag`

@code field_deployment/DYNAMIC/ros2_relay.py::run_bag

Writes a recorded bag as a raw log, without a ROS network:

1. The storage format is read from the bag's `metadata.yaml` (`mcap` or `sqlite3`); a bare
   `.mcap` file (a bag copied without its folder) is read as `mcap`.
2. A `SequentialReader` opens the bag, and the type of each topic is listed.
3. A handler is chosen per topic (the same `Formatter` methods as live). A missing topic stops the
   program with its name.
4. `get_message` turns a type name such as `nav_msgs/msg/Odometry` into the Python class, and
   `deserialize_message` turns the stored bytes into a message.
5. The header line (`header_line`, mode `bag`) is written first. Messages are then read in
   recorded order. The bag's receive time (nanoseconds) is the arrival time, so the written
   stamps match what a live relay would have written during the recording.

### 6.9 Tests: `field_script_tests.py relay`

@code field_deployment/DYNAMIC/field_script_tests.py::test_relay | def test_relay | < # The parser

The tests are kept apart from the deployed scripts and need no ROS. This one compares the output with lines taken from the vessel's own log of
2026-11-26:

- pose lines in both layouts;
- LiDAR values at the edge cases: inf, 0.99 m, exactly 1.0 m, 1.0005 m, nan;
- the IMU line format, including the counter and the rad/s to deg/s conversion;
- the rate gate on scans 0.0977 s apart: 12 passes in 60 scans, intervals between 0.425 s and
  0.6 s.

@code field_deployment/DYNAMIC/field_script_tests.py::test_relay | # The parser | < # UDP: two tools

It then feeds the relay's own lines to `log_parser` in raw-log mode and checks the result:
exactly one frame, the gyro value read, and the pose decoded as x = −2, y = 1, heading 330°.
That is what the `nov2026` reading of (A, B, C) = (1, 2, 30) must give.

@code field_deployment/DYNAMIC/field_script_tests.py::test_relay | # UDP: two tools | return 0

Finally, the UDP link, on loopback ports chosen by the system:

1. Two stand-in tools send `START`.
2. Each must receive `hey` followed by every emitted line, in order.
3. A `$CMD` from one tool must arrive unchanged at a stand-in vessel socket.
4. The network to the vessel drops and returns: one error is counted, and the next command arrives.
5. The relay ends while a tool commands propulsion: the vessel must receive three zero commands, also
   when further signals arrive during them (`second_signal`).
6. Without `--vessel`, commands go to the vessel from a live port and nowhere from a bench port.

Problems are collected in a list, and the result is reported as PASSED or FAILED with the
reasons.

@code field_deployment/DYNAMIC/field_script_tests.py::test_switch

Two relays stream at the same time, with different positions. The logger runs four times in turn on the
two, always from one local port. Each log must hold the lines of its own relay only, and after the last
run that relay must still know the tool while the other has forgotten it.

@code field_deployment/DYNAMIC/field_script_tests.py::test_config

Each program is started with one command and one CONFIG, and stopped where it would open its link. The options it arrives with must be the
expected ones: CONFIG where the command is silent, the command where it speaks, and the former ports with a server of its own. A wrong
value in CONFIG must end the start with its name.

### 6.10 Command line

@code field_deployment/DYNAMIC/ros2_relay.py::main

`allow_abbrev=False` refuses shortened option names, so a typo cannot select a different option.
`--pose-topic`, when given, overrides `--pose-source`. Without `--vessel`, commands go to `VESSEL`, or
nowhere on a bench port. The poses' decimals and the scans between come from the CONFIG section at the top of the script (3 decimals, all
scans) unless the command says otherwise; a bag and a bench port keep 1 decimal and no scans between. The relay refuses ports 5000 and 5050, which belong to a field tool and to the vessel. It then
runs bag mode or live mode.

---

## 7. `udp_raw_logger.py`: the raw logger

### 7.1 Purpose

Records the vessel's stream **exactly as received**. It sends the handshake, then writes every
datagram to a file before looking at it. Nothing in the recording path decodes, so an unexpected
line (a new IMU format, binary data) cannot stop it. It never sends a command. A summary of line
kinds and an optional window are computed after the data is on disk, inside guards.

```bash
python udp_raw_logger.py --out pool/session.log                              # the relay in CONFIG, odom
python udp_raw_logger.py --server-ip 10.201.205.110 --out 2026-11-26/D0-1.log  # the vessel's own link
python udp_raw_logger.py --check 2026-11-26/D0-1.log
```

| File | Content |
| --- | --- |
| `<out>` | every datagram as received, one per line |
| `<out>.arrivals.csv` | arrival number, wall-clock time, time since start, size |
| `<out>.meta.json` | options, start and end times, counts and rates of each line kind, the video's summary |
| `<out>.mp4` | the window as shown, in real time (by default; `--no-record-video` turns it off, `--out-video` names another file) |

The program uses only the Python standard library, so it can be copied alone to any computer;
`telemetry_view.py` beside it adds the window, and the window's video also needs numpy and
opencv-python. Without any of these, one message is printed and the log is recorded as usual.

### 7.2 Constants and patterns

@code field_deployment/DYNAMIC/udp_raw_logger.py | HELLO = " | MAX_KINDS

- `HELLO` is the handshake text.
- The five line patterns are **copies** of the decoder's (section 4.6). The tests check that
  they are still identical whenever `log_parser` can be imported.
- `RE_TS` reads the stamp with any number of fraction digits.
- `RE_INT`, `RE_NUMBERS`, `RE_SEQ_WORD` and `RE_WORD` describe lines the decoder does not know, to
  give them readable names in the table.
- `MAX_KINDS` caps the table at 40 kinds, so a stream of random data cannot fill the memory.

### 7.3 Classifying a line

@code field_deployment/DYNAMIC/udp_raw_logger.py::vessel_seconds

Seconds of the day from a line's stamp, or `None`. The fraction is divided by 10 to the power of
its number of digits, so both `.5` and `.500000` read as half a second.

@code field_deployment/DYNAMIC/udp_raw_logger.py::classify

Returns the line's kind and what the bridges' decoder would do with it:

- **`read`:** a format the decoder understands: RC, HDG, a three-value pose, a vessel IMU or servo
  line, or a LiDAR line of exactly 720 integers.
- **`taken as a scan`:** a bracketed list of integers of another length. The decoder would accept
  it as a LiDAR scan of the wrong size, which is dangerous, and this verdict flags it.
- **`decoder error`:** a bracketed list that is empty or holds non-integers. The decoder's integer
  conversion would raise. The July bridge stops on that; the Paper 3 bridge refuses such lines
  before decoding.
- **`ignored`:** anything else (a `hey`, a stamped line of another shape, a comment). For these,
  the remaining branches only build a descriptive name: the word after a sequence number, a count
  of numbers, or the first word.

The order of the tests matters: the LiDAR pattern accepts any bracketed text, so it is tried
after the more specific patterns.

### 7.4 Counting kinds: `Kinds`

@code field_deployment/DYNAMIC/udp_raw_logger.py::Kinds

- `rows` is an ordered dictionary (kind → statistics), so the table lists kinds in the order they
  first appeared.
- `add` classifies the line and updates the count, the latest arrival and the first and last
  vessel stamps. A new kind keeps its first line as an example. Beyond `MAX_KINDS`, new kinds are
  lumped together. The return value is the new row only on a kind's first line, so the caller can
  announce it.
- `rate` gives lines per second: (count − 1) divided by the time from the first to the last line.
  It uses the vessel's stamps when the kind has them, otherwise the arrival times. The vessel's
  stamps measure how often the vessel produced the lines, not how they bunched up on the network.
- `table` formats the console table, and `as_dict` exports the rows with their rates for the
  meta file.

### 7.5 Recording

@code field_deployment/DYNAMIC/udp_raw_logger.py::free_name

Never overwrites: if the file exists, `_2`, `_3`, … is added before the extension.

@code field_deployment/DYNAMIC/udp_raw_logger.py::record | def record | write_meta

Set-up, in order:

1. `say` prints a message and also passes it to the window, if there is one. `view_box` is a
   one-element list so that the inner function can see a window created later.
2. The UDP socket is bound (`bind_udp`) and given a 4 MB receive buffer (room for bursts; the
   system may grant less). Binding fails if another program holds the port, and the message says
   so.
3. The output file is opened **unbuffered** (`buffering=0`): each write goes straight to the
   operating system. The arrivals file is line-buffered.
4. The meta file is written at once, with `finished_utc` empty, so even a crash leaves a record of
   the options.

@code field_deployment/DYNAMIC/udp_raw_logger.py::record | say("[RAW] recording | return lines

5. The window is opened inside `try`. Any failure (no pygame, no screen) prints one line, and the
   recording goes on without it. Unless `--no-record-video` is given, the window is also recorded
   to `<out>.mp4` (or `--out-video`), and the video's path goes into the meta record at once.
6. The counters and clocks are set up. `time.monotonic()` never jumps when the system clock is
   adjusted, so it is used for every interval. The socket waits at most 0.2 s per receive, so the
   loop keeps running (status, deadline) when nothing arrives.
7. `view_status` builds the window's status panel: elapsed time, datagram count and rate, time
   since the last datagram, whether `hey` was seen, and the seven most frequent kinds.

@code field_deployment/DYNAMIC/udp_raw_logger.py::record | while True: | say(kinds

The main loop:

1. It stops on the stop event (tests), the deadline (`--duration-s`) or Ctrl+C.
2. `link.greet` sends the handshake, again every `--hello-every-s` seconds until the first datagram
   arrives, and after that a sign of life to a relay. A relay that restarts therefore finds the logger
   again; the vessel's own program does not, and the logger has to be restarted with it.
3. `recvfrom` returns one datagram; one from another sender is dropped (`link.accepts`). Time-outs and network errors leave `data` as `None`, and the
   loop goes on.
4. **On disk first:** the datagram is written unchanged, with a newline added if it lacks one,
   and its arrival is logged.
5. **Then the summary**, inside `try`: each line of the datagram is classified. The first `hey`
   and each new kind are announced. An error here is reported once and never touches the
   recording.
6. **Then the window:** each line is fed to it, and it redraws when due. `SafeView` (section 8.5)
   ensures that no drawing error comes back.
7. Every `--status-s` seconds a status line is printed: count, rate, data volume and time since
   the last datagram, with `NO DATA` after 2 s of silence. Every `--table-s` seconds the table of
   kinds is printed.

@code field_deployment/DYNAMIC/udp_raw_logger.py::record | except KeyboardInterrupt | return meta

The `finally` block always runs, after Ctrl+C or an error. It closes the window (which finishes
the video, whose summary replaces the path in the meta record), the socket and both files,
completes the meta file (end time, reason for stopping, totals, the kinds) and prints
the final table.

### 7.6 Checking a saved log

@code field_deployment/DYNAMIC/udp_raw_logger.py::check_file

Classifies every line of a saved file, with no network. A first pass finds the first stamp, so
that unstamped lines before it get a time. The second pass counts kinds, using the last stamp
seen for unstamped lines. It prints the table and one example per kind.

### 7.7 Tests: `field_script_tests.py logger`

@code field_deployment/DYNAMIC/field_script_tests.py | SAMPLE_LINES = | < def test_logger

Thirteen sample lines and the verdict each must get. They cover every branch of `classify`,
including IMU formats that were considered before the vessel's real one was known.

@code field_deployment/DYNAMIC/field_script_tests.py::test_logger

1. The copied patterns are compared with `log_parser`'s, when it can be imported.
2. Each sample line is classified and compared with its expected verdict.
3. A stand-in vessel thread answers the handshake and sends the samples, a binary datagram and a
   datagram holding two lines. The logger records into a temporary folder.
4. The log must equal the bytes sent exactly. The datagram count, the `hey` detection and the
   arrivals file must agree.

### 7.8 Command line

@code field_deployment/DYNAMIC/udp_raw_logger.py::build_parser

@code field_deployment/DYNAMIC/udp_raw_logger.py::main

The link is the relay in CONFIG with local port 5001, or the server given in the command (`field_common.relay_link`, bridge document,
section 5.3).

Without `--out`, the log goes to `raw_logs/raw_<date>_<time>.log`. `--pose-map` affects only how
the window draws poses; the recording is raw either way.

---

## 8. `telemetry_view.py`: the live window

### 8.1 Purpose

The pygame window used by the raw logger, the manoeuvre sender and the replay tool. Its left
panel shows the tool's status, its recent console messages and a `NO TELEMETRY` banner after
1.5 s of silence. The right side is a map in the pose frame with:

- the track and the hull outline at its heading;
- the latest LiDAR returns;
- the basin fence and its margin, if given.

It only reads lines the tool has already recorded and never sends anything.

### 8.2 Constants and pose reading

@code field_deployment/DYNAMIC/telemetry_view.py | RE_POSE = | FENCE, MARGIN

- The pose and LiDAR patterns are copies of the decoder's. The LiDAR pattern here accepts only
  digits, commas and spaces, because the window draws only real scans.
- `POSE_MAPS` and `read_pose` decode a pose line in the chosen layout (section 3.3).
- `LOA, BEAM = 1.725, 0.50` are the hull's length overall and breadth in metres, used to draw it.
- `TRAIL_MAX` caps the stored track at 50,000 points.
- The colours are (red, green, blue) triples.

### 8.3 The window: `TelemetryView`

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.__init__

Stores the pygame module, the screen and the settings. `period` is the minimum time between two
redraws. The track is a `deque` with a maximum length: appending beyond it drops the oldest
point. `bounds` is the visible area, which only grows (section 8.3, `_view`).

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.open

Opens pygame and a window, and returns `(view, None)`, or `(None, reason)` on any failure. pygame
is imported here, so a tool without pygame still imports this module.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.note

Keeps the last eight console messages that start with `[`, such as `[RAW] ...`. Tables and
continuation lines stay in the terminal only.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.feed

- Any stamped line marks the time of the last telemetry, used for the `NO TELEMETRY` banner.
- A pose line updates the current pose. It is added to the track only when it has moved more than
  1 cm (0.01² = 10⁻⁴ m²), so a vessel at rest does not fill the track with copies.
- A LiDAR line of exactly 720 values is reversed (section 4.8) and stored as
  (bearing from the bow, range in metres) for each beam with a return.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.tick

Draws only when a frame is due (rate limit), unless `force` is set. Every call also handles the
window's events, so a click on the close box takes effect. The status lines may be a list or a
function that builds one, so the tool's status is computed only when a frame is actually drawn.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView._view

Chooses the visible area and returns a world-to-screen conversion:

1. The area must contain the track, a 5 m square around the current pose and the fence, plus a
   1 m border.
2. It only ever grows, so the map does not jump as the vessel moves.
3. One scale for both axes keeps the shapes undistorted; it is the larger scale that still fits.
4. `w2s` maps a world point (x, y) to pixels. Screen y grows downwards, so world y is subtracted.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView._draw

1. **Left panel:** the title, the banner, the status lines (a line may carry its own colour) and
   the console messages at the bottom.
2. **Grid:** 1 m lines on maps under 30 m wide, otherwise 5 m, labelled every 5 m.
3. **Fence and margin:** two rectangles. The margin is drawn only if it leaves an inside.
4. **Track:** a line through the stored poses.
5. **LiDAR:** each return at bearing b and range r is drawn at
   (x + r·sin(ψ + b), y + r·cos(ψ + b)), from the pose point. The LiDAR's 0.63 m mounting offset
   is not applied: whether the vessel's pose is at the LiDAR or the hull reference was an open
   calibration question (O-9).
6. **Hull:** a five-point outline built from the forward and starboard unit vectors (section
   3.2). The points are the stern corners, the shoulders at 32 % of the length forward of
   midships, and the bow point.
7. `display.flip()` shows the finished frame.

8. With a recorder, the finished frame is offered to it (section 8.4).

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.start_video

Starts the recorder, or returns why it cannot (no OpenCV or numpy, a file that cannot be
written); the window then runs unrecorded.

@code field_deployment/DYNAMIC/telemetry_view.py::TelemetryView.close

Closing the window finishes the video first and keeps its summary in `video`, then prints where
it was saved. Whether the owner closed the window or the tool ended, the video ends there.

### 8.4 The window's video: `VideoRecorder`

@code field_deployment/DYNAMIC/telemetry_view.py::VideoRecorder

The window as drawn, to MP4 (OpenCV, `mp4v`), so that a session can be rewatched. The design
follows the bridge's panel recorder (Paper 3 bridge, section 7.6), with one difference: the video
runs on the wall clock.

- `offer` copies the window at most once per 1/fps, as raw RGB bytes (`pygame.image.tobytes`,
  about 5 ms), with the time of the copy. The queue holds at most two seconds of copies; when it is full the newest is dropped and
  counted.
- `_write` runs in a writer thread. The video should hold ⌊(t − t₀)·fps⌋ + 1 frames by the time t
  of a copy, so each copy is written as many times as the frames it covers. The tools redraw only
  between socket waits, so a redraw can come late; without the repeats the video would run fast
  over quiet stretches. One copy never fills more than 600 s.
- `close` adds a last marker with the closing time, so the last picture is held until then: the
  video lasts as long as the window was open. It returns the path, fps, frames written, redraws
  copied, copies dropped and the length in seconds.
- An error in the writer stops the recording, never the tool; it is reported in the summary.

### 8.5 Protecting the tool: `SafeView` and `open_view`

@code field_deployment/DYNAMIC/telemetry_view.py::SafeView

A wrapper with the same methods. Every call goes through `_guard`, which runs the real method
inside `try`:

- if the window was closed by its owner, the wrapper keeps the video's summary, switches off and
  says the log continues;
- if anything raises, the window is closed and switched off first (so the message cannot raise
  again), then one message is printed.

After either, every method does nothing. A drawing problem therefore never reaches the recording
loop.

@code field_deployment/DYNAMIC/telemetry_view.py::open_view

The function the tools call. It returns a `SafeView`, or `None` after printing why no window
could be opened. With `video_path`, it also starts the recorder and prints where the video goes,
or why it does not. `SafeView.close` detaches the window before closing it, so the closing
message cannot re-enter the wrapper.

---

## 9. `log_replay_view.py`: replaying a saved log

### 9.1 Purpose

Plays a saved log into the same window as the live tools, at the pace of its stamps, with no
network. It accepts the shore tools' logs and the vessel's own logs (IMU and servo lines are
counted and skipped).

```bash
python log_replay_view.py 2026-11-26/D0-5.log
python log_replay_view.py 2026-11-26/D0-5-RAW.log --rate 4 --full-track
python log_replay_view.py 2026-07-03/1.log --pose-map july
```

### 9.2 Code

@code field_deployment/DYNAMIC/log_replay_view.py | import telemetry_view | return "other

- `stamp` reads a line's time in seconds of the day.
- `kind` names a line for the panel's counts: pose, LiDAR, the vessel's labels (GYRO, …), `hey`,
  or the first four characters of a comment line such as `#CMD`.

@code field_deployment/DYNAMIC/log_replay_view.py::load

Reads every stamped line. A stamp more than 12 hours earlier than the previous one is taken as
a pass through midnight and moved forward a day. The rows are then sorted by time: the vessel's
own logs are not strictly in time order, because several threads write them.

@code field_deployment/DYNAMIC/log_replay_view.py::main | def main | return lines

1. The options are read, the log is loaded and the rows are cut to `--start-s`/`--end-s`.
2. The window is opened directly (no `SafeView`: the replay *is* the window, so without one the
   program stops). `--save-video FILE` records it, in real time, from here until it closes. It
   is off by default, unlike the live tools, because the log itself can be replayed at any time;
   a pause is recorded as a still picture, and at `--rate 2` the video runs at twice the log's
   pace.
3. The whole track is collected in advance for `--full-track`.
4. `status` builds the panel: log time, rate, current pose, and the counts of each kind.

@code field_deployment/DYNAMIC/log_replay_view.py::main | wall0, | < if not view.closed

**Playback loop.**

- Space pauses. On resume, the clock is reset so that playback continues where it stopped.
- The log time "due now" is `log0 + (now − wall0) × rate`. With `--rate 0` everything is due at
  once.
- Lines up to that time are fed to the window, in batches of at most 20 ms, so the window keeps
  responding.
- The last-telemetry time is kept current, so the `NO TELEMETRY` banner never appears in a replay.
- When ahead of the log, the loop sleeps briefly (at most 10 ms).

@code field_deployment/DYNAMIC/log_replay_view.py::main | if not view | print("[REPLAY] done

At the end of the log:

- with `--full-track`, the stored track is replaced by the whole trajectory and the view is
  refitted to it;
- `--save-png` saves the final frame;
- without `--exit-at-end`, the window stays open until closed;
- the counts of each kind are printed.

---

## 10. Glossary

| Term | Meaning |
| --- | --- |
| Datagram | one UDP packet; here, one text line |
| Handshake | the `START` a tool sends and the `hey` the vessel answers |
| Pose layout | the rule that turns a pose line's A, B, C into x, y, heading (section 3.3) |
| SLAM | simultaneous localisation and mapping: the vessel estimates its pose by matching LiDAR scans to a map it builds |
| QoS | ROS 2 quality of service: delivery rules (best effort or reliable, how many messages kept) |
| `ROS_DOMAIN_ID` | a number that separates ROS 2 networks; only nodes with the same number see each other |
| Surge u, sway v, yaw rate r | the vessel's speed along the bow, across it (positive to port in `log_parser`) and its turn rate |
| Bag | a ROS 2 recording of topics (`ros2 bag record`), here in MCAP format |
| Monotonic clock | a clock that never jumps back, used for measuring intervals |
