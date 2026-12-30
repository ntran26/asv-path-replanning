<!-- Built by documentation/tools/build_code_docs.py from templates/field_trials_link.md and the source code; edit the template or templates/descriptions, not this file. -->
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

- [1. Purpose and scope](#1-purpose-and-scope)
- [2. System overview](#2-system-overview)
- [3. Conventions](#3-conventions)
- [4. `log_parser.py`: the decoder](#4-log_parserpy-the-decoder)
- [5. `fake_vessel_replay.py`: a stand-in vessel](#5-fake_vessel_replaypy-a-stand-in-vessel)
- [6. `ros2_relay.py`: the ROS 2 relay](#6-ros2_relaypy-the-ros-2-relay)
- [7. `udp_raw_logger.py`: the raw logger](#7-udp_raw_loggerpy-the-raw-logger)
- [8. `telemetry_view.py`: the live window](#8-telemetry_viewpy-the-live-window)
- [9. `log_replay_view.py`: replaying a saved log](#9-log_replay_viewpy-replaying-a-saved-log)
- [10. Glossary](#10-glossary)
- [Index](#index)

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

- `from __future__ import annotations` lets type hints refer to classes defined later in the file.
- `re` provides regular expressions, used to recognise each line format.
- `numpy` holds the LiDAR scan as an array and does the vector arithmetic.
- `dataclass` generates the constructor and printing for the frame container.
- `time` is used only by the demonstration at the end of the file.

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L33), lines 33–37</sub>

```python
from __future__ import annotations
import os
import re
import sys
import time
```

### 4.3 The frame container: `BluefinFrame`

<a id="log_parser.BluefinFrame"></a>

#### `class BluefinFrame`

One LiDAR scan with the vessel's latest pose, speed and readings.

```python
class BluefinFrame(
    t_sec, ts_str, x_m, y_m, yaw_deg, vx_mps, vy_mps, speed_mps, yaw_rate, u_body_mps,
    v_body_mps, lidar_m, hdg_ref_deg=None, s1=None, s2=None, seq=None, gyro_dps=None,
    accel_mps2=None, quat_xyzw=None, srvo=None, imu_t_sec=None, imu_counter_ms=None)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `t_sec` | `float` |  | time since the start of the run [s] |
| `ts_str` | `str` |  | the original time stamp |
| `x_m`, `y_m` | `float` |  | position [m] |
| `yaw_deg` | `float` |  | heading [deg], 0 to 360 |
| `vx_mps`, `vy_mps` | `float` |  | velocity on the map [m/s] |
| `speed_mps` | `float` |  | speed over ground [m/s] |
| `yaw_rate` | `float` |  | yaw rate [deg/s] |
| `u_body_mps` | `float` |  | surge speed [m/s] |
| `v_body_mps` | `float` |  | sway speed [m/s], positive to port |
| `lidar_m` | `np.ndarray` |  | range of every beam [m] |
| `hdg_ref_deg` | `Optional[float]` | `None` | heading of the vessel's `HDG` line [deg], or None |
| `s1` | `Optional[int]` | `None` | receiver channel S1, propulsion |
| `s2` | `Optional[int]` | `None` | receiver channel S2, rudder |
| `seq` | `Optional[int]` | `None` | sequence number of the receiver line |
| `gyro_dps` | `Optional[Tuple[float, float, float]]` | `None` | angular rates [deg/s] |
| `accel_mps2` | `Optional[Tuple[float, float, float]]` | `None` | accelerations [m/s²] |
| `quat_xyzw` | `Optional[Tuple[float, float, float, float]]` | `None` | orientation quaternion |
| `srvo` | `Optional[Tuple[int, int, int, int]]` | `None` | servo values |
| `imu_t_sec` | `Optional[float]` | `None` | time of the latest IMU line [s] |
| `imu_counter_ms` | `Optional[int]` | `None` | the IMU's own counter [ms] |

**How it works**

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

**Used by** `BluefinStreamDecoder.feed`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L44"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 44–95 (52 lines)</summary>

```python
@dataclass
class BluefinFrame:
    """
    A single frame for Bluefin is 2 Hz

    Time
        t_sec: seconds since the start of the run
        ts_str: original HH:MM:SS.microseconds string from the log

    Pose
        x_m, y_m: position (m)
        yaw_deg: yaw/heading normalized to [0,360]

    Velocity (derived from position and time)
        vx_mps, vy_mps: velocity in world frame
        speed_mps: U = sqrt(vx^2 + vy^2)
    
    Range sensor
        lidar_m: LiDAR ranges (m), shape=(N,)
    
    """

    t_sec: float
    ts_str: str

    x_m: float
    y_m: float
    yaw_deg: float

    vx_mps: float
    vy_mps: float
    speed_mps: float
    yaw_rate: float

    # body frame
    u_body_mps: float
    v_body_mps: float

    lidar_m: np.ndarray

    hdg_ref_deg: Optional[float] = None
    s1: Optional[int] = None
    s2: Optional[int] = None
    seq: Optional[int] = None

    # The vessel's raw-log lines (None when the stream carries none): the latest value of each
    gyro_dps: Optional[Tuple[float, float, float]] = None
    accel_mps2: Optional[Tuple[float, float, float]] = None
    quat_xyzw: Optional[Tuple[float, float, float, float]] = None
    srvo: Optional[Tuple[int, int, int, int]] = None
    imu_t_sec: Optional[float] = None
    imu_counter_ms: Optional[int] = None
```

</details>

### 4.4 Small helpers

<a id="log_parser._ts_to_seconds"></a>

#### `_ts_to_seconds()`

Convert HH:MM:SS.microsec to seconds (float)

```python
_ts_to_seconds(ts_str) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ts_str` | `str` | time stamp, `HH:MM:SS.ffffff` |

**Returns** `float`

**Example**

```python
>>> _ts_to_seconds("01:00:02.500000")
3602.5
```

**How it works**

Splits `HH:MM:SS.ffffff` into its parts and returns seconds of the day:

$$t = 3600\,h + 60\,m + s + \frac{\mu s}{10^6}$$

**Used by** [`BluefinStreamDecoder._real_time`](#log_parser.BluefinStreamDecoder._real_time), `BluefinStreamDecoder.feed`, [`position_check.read`](field_bench_tools.md#position_check.read), [`position_check.check`](field_bench_tools.md#position_check.check), `udp_live_p3.EgoWindow._time` and 1 more

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L99), lines 99–108</sub>

```python
def _ts_to_seconds(ts_str: str) -> float:
    """
    Convert HH:MM:SS.microsec to seconds (float)

    Example: 13:32:07.817313 = 13*3600 + 32*60
    """
    hh, mm, rest = ts_str.split(":")
    ss, micros = rest.split(".")
    seconds = int(hh)*3600 + int(mm)*60 + int(ss) + int(micros) / 1e6
    return seconds
```

**`_wrap_360` and `_wrap_180`**

- `_wrap_360` maps any angle into [0, 360). The extra `+ 360` and second `% 360` guard against
  negative results in languages where `%` can be negative; in Python one `%` already suffices.
- `_wrap_180` maps an angle *difference* into [−180, 180), the shortest signed turn. For example,
  from 359° to 1° the difference is +2°, not −358°.

<a id="log_parser._wrap_360"></a>

#### `_wrap_360()`

Bring an angle to the range 0 to 360.

```python
_wrap_360(deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `deg` | `float` | angle [deg] |

**Returns** `float`

**Example**

```python
>>> _wrap_360(-90.0)
270.0
```

**Used by** [`frame_to_gym_obs`](#log_parser.frame_to_gym_obs)

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L110), lines 110–114</sub>

```python
def _wrap_360(deg: float) -> float:
    """
    Normalize angle to [0,360]
    """
    return (deg % 360 + 360) % 360
```

<a id="log_parser._wrap_180"></a>

#### `_wrap_180()`

Bring an angle difference to the range -180 to 180.

```python
_wrap_180(deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `deg` | `float` | angle [deg] |

**Returns** `float`

**Example**

```python
>>> _wrap_180(350.0)
-10.0
```

**Used by** `BluefinStreamDecoder.feed`, `udp_live_p3.EgoWindow._jump`, `udp_live_p3.EgoWindow._update`

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L116), lines 116–121</sub>

```python
def _wrap_180(deg: float) -> float:
    """
    Normalize angle difference to [-180, 180]
    Useful for shortest signed angular difference
    """
    return (deg + 180.0) % 360.0 - 180.0
```

<a id="log_parser._parse_int_list_csv"></a>

#### `_parse_int_list_csv()`

The values of a LiDAR line as an array.

```python
_parse_int_list_csv(text) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | numbers separated by commas |

**Returns** `np.ndarray`

**How it works**

Splits the text between the LiDAR brackets at the commas, strips the spaces, skips empty pieces
and builds an `int32` array with `np.fromiter`, without an intermediate Python list.

**Used by** `BluefinStreamDecoder.feed`

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L123), lines 123–130</sub>

```python
def _parse_int_list_csv(text: str) -> np.ndarray:
    """
    Parse a list of integers into a numpy array
    Use for LiDAR list inside [...]
    """
    parts = text.split(",")
    out = np.fromiter((int(p) for p in (x.strip() for x in parts) if p != ""), dtype=np.int32)
    return out
```

<a id="log_parser._rotate_lidar_by_degrees"></a>

#### `_rotate_lidar_by_degrees()`

Shift a scan so that another beam comes first.

```python
_rotate_lidar_by_degrees(lidar_m, degrees) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `lidar_m` | `np.ndarray` | range of every beam [m] |
| `degrees` | `float` | shift [deg]; positive moves every beam to a higher index |

**Returns** `np.ndarray`

**How it works**

Rotates a 720-beam scan by a whole number of beams. One beam is 0.5°, so a rotation of d degrees
is 2d beams; `np.roll` shifts the array circularly. The rotation corrects a different zero index
between the real sensor and the simulator (`lidar_angle_offset_deg`, 0 by default).

**Used by** `BluefinStreamDecoder.feed`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L132"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 132–144 (13 lines)</summary>

```python
def _rotate_lidar_by_degrees(lidar_m: np.ndarray, degrees: float) -> np.ndarray:
    """
    Rotate a 360 degree LiDAR scan

    720 beams over 360 deg, each beam = 0.5 deg
    shift_beams = degrees/0.5 = degrees*2

    Use when LiDAR's initial index differs from simulation
    """
    if degrees == 0:
        return lidar_m
    shift = int(round(degrees*2))
    return np.roll(lidar_m, shift)
```

</details>

<a id="log_parser._downsample_stride"></a>

#### `_downsample_stride()`

Take evenly spaced elements of an array.

```python
_downsample_stride(arr, out_n) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `arr` | `np.ndarray` | the array |
| `out_n` | `int` | number of elements to keep |

**Returns** `np.ndarray`

**Raises** `ValueError`

**How it works**

Keeps `out_n` evenly spaced beams: indices ⌊k·n/out_n⌋ for k = 0 … out_n−1. With
`out_n` = 720 (the default) the scan is returned unchanged.

**Used by** `BluefinStreamDecoder.feed`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L146"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 146–158 (13 lines)</summary>

```python
def _downsample_stride(arr: np.ndarray, out_n: int) -> np.ndarray:
    """
    Stride downsampling using evenly spaced indices
    Works even if out_n doesn't divide len(arr)
    """
    n = len(arr)
    if out_n == n:
        return arr
    if out_n <= 0:
        raise ValueError("out_n must be > 0")
    step = n / out_n
    idx = (np.arange(out_n) * step).astype(int)
    return arr[idx]
```

</details>

### 4.5 Pose layouts

`POSE_MAPS` holds one small function per layout (section 3.3). Each takes the three numbers
(A, B, C) and returns (x, y, heading). `lambda a, b, c: (b, -a, -c)` is an unnamed function, the
same as a three-line `def`.

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L160), lines 160–168</sub>

```python
# Streaming Decoder
# Pose layouts: a pose line [ts]A,B,C as (x, y, heading deg clockwise from +y).
#   july    x = B,  y = -A, heading = -C   July 2026 and February 2026 logs (the default here)
#   nov2026 x = -B, y = A,  heading = -C   the vessel's output since November 2026 (D0 logs and
#                                          videos of 2026-11-26; as --pose-map in the field tools)
POSE_MAPS = {
    "july": lambda a, b, c: (b, -a, -c),
    "nov2026": lambda a, b, c: (-b, a, -c),
}
```

### 4.6 The line patterns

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

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L197"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 197–220 (24 lines)</summary>

```python
_re_hdg = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<seq>\d+)\]\s*HDG:(?P<hdg>[-+]?\d+(?:\.\d+)?)\s*$"
)

# Re-check sensor orientation (-Y, X, -Yaw)
_re_pose = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$"
)

_re_rc = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<seq>\d+)\]\s*"
    r"S1:(?P<s1>\d+)\s*S2:(?P<s2>\d+)\s*RC\s*$"
)

_re_lidar = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<body>.*)\]\s*$"
)

# The vessel's raw log: [ts]<counter ms>,<GYRO|ACCEL|QUAT|SRVO>,<values>
_re_vessel = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\](?P<counter>\d+),(?P<kind>GYRO|ACCEL|QUAT|SRVO),"
    r"(?P<vals>[-+0-9.,]+)\s*$"
)
```

</details>

### 4.7 Construction

<a id="log_parser.BluefinStreamDecoder.__init__"></a>

#### `BluefinStreamDecoder.__init__()`

Set how the lines are read.

```python
BluefinStreamDecoder.__init__(
    lidar_out_beams=720, lidar_angle_offset_deg=0, lidar_max_m=16, lidar_unit_scale=0.1,
    lidar_out_of_range=True, pose_map='nov2026', velocity_window_s=0.0) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `lidar_out_beams` | `int` | `720` | number of beams to give out |
| `lidar_angle_offset_deg` | `float` | `0` | shift of the scan [deg] |
| `lidar_max_m` | `float` | `16` | LiDAR range [m] |
| `lidar_unit_scale` | `float` | `0.1` | metres per unit in the LiDAR line |
| `lidar_out_of_range` | `bool` | `True` | replace a zero (no return) by the LiDAR range |
| `pose_map` | `str` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |
| `velocity_window_s` | `float` | `0.0` | time over which the pose is differenced [s]; 0 takes consecutive poses |

**Raises** `ValueError`

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L222"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 222–282 (61 lines)</summary>

```python
def __init__(
        self,
        *,
        lidar_out_beams: int = 720,
        lidar_angle_offset_deg: float = 0,
        lidar_max_m: float = 16,
        lidar_unit_scale: float = 0.1,
        lidar_out_of_range: bool = True,
        pose_map: str = "nov2026",
        velocity_window_s: float = 0.0) -> None:
    """
    lidar_out_beams:
        Output beam count after optional downsampling
    lidar_angle_offset_deg:
        Circular shift to align LiDAR index convention with simulation
    lidar_max_m:
        Sensor max range
    lidar_unit_scale:
        Convert integers to meters (dm -> m)
    lidar_out_of_range:
        if True, replace zeros with lidar_max_m
    pose_map:
        "july" or "nov2026" (default): how a pose line [ts]A,B,C is read (POSE_MAPS)
    velocity_window_s:
        0 (default): velocity and yaw rate from consecutive pose lines, as in July;
        > 0: from the pose about this long before (the vessel's raw log repeats pose lines
        in bursts about 1 ms apart, with 0.1 m steps, so consecutive differences are noise)
    """
    if pose_map not in POSE_MAPS:
        raise ValueError("pose_map must be one of %s" % sorted(POSE_MAPS))
    self.pose_map = pose_map
    self._pose_fn = POSE_MAPS[pose_map]
    self.velocity_window_s = float(velocity_window_s)
    self._pose_hist = []            # (t, x, y, unwrapped yaw) within the window
    self._yaw_unwrapped = None
    # The vessel's raw-log values, latched
    self._gyro = self._accel = self._quat = self._srvo = None
    self._imu_t = None
    self._imu_counter = None
    self.lidar_out_beams = int(lidar_out_beams)
    self.lidar_angle_offset_deg = float(lidar_angle_offset_deg)
    self.lidar_max_m = float(lidar_max_m)
    self.lidar_unit_scale = float(lidar_unit_scale)
    self.lidar_out_of_range = bool(lidar_out_of_range)

    # Time origin
    self._t0: Optional[float] = None

    # Latched values
    self._last_hdg_ref: Optional[float] = None
    self._last_seq: Optional[int] = None
    self._last_s1: Optional[int] = 0
    self._last_s2: Optional[int] = 0

    # Pose + velocity state
    self._last_pose: Optional[Tuple[float, float, float]] = None
    self._last_pose_t: Optional[float] = None
    # self._last_vel: Tuple[float, float, float] = (0, 0, 0)                # (x, y, yaw)
    # self._last_vel: Tuple[float, float, float, float] = (0, 0, 0, 0)      # add yaw_rate
    self._last_vel: Tuple[float, float, float, float] = (0, 0, 0, 0, 0, 0)  # add u and v
    self._max_spd: Optional[float] = 0
```

</details>

<a id="log_parser.BluefinStreamDecoder.raw_format"></a>

#### `BluefinStreamDecoder.raw_format()`

A decoder for the vessel's raw log (and a stream in its format): November 2026 pose layout, speeds over 0.5 s.

```python
BluefinStreamDecoder.raw_format(**kw) -> 'BluefinStreamDecoder'
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `**kw` | further options, passed on unchanged |

**Returns** `'BluefinStreamDecoder'`

**How it works**

A `@classmethod` is called on the class itself (`BluefinStreamDecoder.raw_format()`). It sets
the two raw-log defaults with `setdefault`, so a caller can still override either one, and
builds the decoder.

**Used by** `field_script_tests.test_relay`

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L284), lines 284–290</sub>

```python
@classmethod
def raw_format(cls, **kw) -> "BluefinStreamDecoder":
    """A decoder for the vessel's raw log (and a stream in its format): November 2026 pose
    layout, speeds over 0.5 s.  Any argument may still be given."""
    kw.setdefault("pose_map", "nov2026")
    kw.setdefault("velocity_window_s", 0.5)
    return cls(**kw)
```

<a id="log_parser.BluefinStreamDecoder._real_time"></a>

#### `BluefinStreamDecoder._real_time()`

Convert timestamp to seconds since start of the run

```python
BluefinStreamDecoder._real_time(ts_str) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ts_str` | `str` | time stamp, `HH:MM:SS.ffffff` |

**Returns** `float`

**How it works**

Seconds since the first line that sets the origin. The first such line defines `_t0`; every
later time is relative to it.

**Used by** `BluefinStreamDecoder.feed`

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L293), lines 293–300</sub>

```python
def _real_time(self, ts_str: str) -> float:
    """
    Convert timestamp to seconds since start of the run
    """
    sec = _ts_to_seconds(ts_str)
    if self._t0 is None:
        self._t0 = sec
    return sec - self._t0
```

### 4.8 Feeding one line: `feed`

`feed` tries the patterns in a fixed order. Every kind except LiDAR only updates the stored
state and returns `None`; a LiDAR line returns a frame.

- Blank lines are skipped.
- **IMU and servo lines.** The values are converted to floats, and a malformed line is ignored.
  Depending on the label, the three-axis gyro (deg/s), the three-axis acceleration (m/s²), the
  four-component quaternion or the four servo integers are stored. A wrong number of values
  makes the line ignored.
- The time of the IMU line is taken relative to the origin **without setting it**. The origin
  stays the first pose, LiDAR, RC or HDG line, as it was before IMU lines were read. This keeps
  every earlier result unchanged.

<details>
<summary>Source: <code>BluefinStreamDecoder.feed</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L302"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 302–336 (35 lines)</summary>

```python
def feed(self, line: str) -> Optional[BluefinFrame]:
    """
    Feed one complete line
    Return:
        None if no frame completed
        BluefinFrame if a LiDAR scan appears
    """
    line = line.strip()
    if not line:
        return None
    
    # 0a. The vessel's IMU and servo lines (raw log)
    m = self._re_vessel.match(line)
    if m:
        try:
            vals = [float(v) for v in m.group("vals").split(",") if v != ""]
        except ValueError:
            return None
        kind = m.group("kind")
        if kind == "GYRO" and len(vals) == 3:
            self._gyro = tuple(vals)
        elif kind == "ACCEL" and len(vals) == 3:
            self._accel = tuple(vals)
        elif kind == "QUAT" and len(vals) == 4:
            self._quat = tuple(vals)
        elif kind == "SRVO" and len(vals) == 4:
            self._srvo = tuple(int(v) for v in vals)
        else:
            return None
        # Time since the run's origin, without setting it: the origin stays the first pose,
        # LiDAR, RC or HDG line, as before IMU lines were read
        sec = _ts_to_seconds(m.group("ts"))
        self._imu_t = None if self._t0 is None else sec - self._t0
        self._imu_counter = int(m.group("counter"))
        return None
```

</details>

RC and HDG lines (July) latch their sequence number and values.

<details>
<summary>Source: <code>BluefinStreamDecoder.feed</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L338"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 338–351 (14 lines)</summary>

```python
# 0. RC line
m = self._re_rc.match(line)
if m:
    self._last_seq = int(m.group("seq"))
    self._last_s1 = int(m.group("s1"))
    self._last_s2 = int(m.group("s2"))
    return None

# 1. HDG line
m = self._re_hdg.match(line)
if m:
    self._last_seq = int(m.group("seq"))
    self._last_hdg_ref = float(m.group("hdg"))
    return None
```

</details>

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

<details>
<summary>Source: <code>BluefinStreamDecoder.feed</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L353"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 353–386 (34 lines)</summary>

```python
# 2. Pose line (updates pose + velocity)
m = self._re_pose.match(line)
if m:
    ts_str = m.group("ts")
    t = self._real_time(ts_str)

    x, y, yaw_deg = self._pose_fn(float(m.group("y")), float(m.group("x")), float(m.group("yaw")))

    # Velocity over a window (raw-log streams): from the pose about velocity_window_s ago
    if self.velocity_window_s > 0:
        if self._yaw_unwrapped is None:
            self._yaw_unwrapped = yaw_deg
        else:
            self._yaw_unwrapped += _wrap_180(yaw_deg - self._last_pose[2])
        self._pose_hist.append((t, x, y, self._yaw_unwrapped))
        while len(self._pose_hist) > 2 and t - self._pose_hist[1][0] >= self.velocity_window_s:
            self._pose_hist.pop(0)
        t0, x0, y0, h0 = self._pose_hist[0]
        dt = t - t0
        if dt >= 0.5 * self.velocity_window_s:
            vx = (x - x0) / dt
            vy = (y - y0) / dt
            spd = np.hypot(vx, vy)
            yaw_rate = (self._yaw_unwrapped - h0) / dt
            yaw_rad = np.deg2rad(yaw_deg)
            u_body = vx * np.sin(yaw_rad) + vy * np.cos(yaw_rad)
            v_body = -vx * np.cos(yaw_rad) + vy * np.sin(yaw_rad)
            self._last_vel = (vx, vy, spd, u_body, v_body, yaw_rate)
            if spd > self._max_spd:
                self._max_spd = spd
                print(f"Max velocity: {spd:.3f} m/s")
        self._last_pose = (x, y, yaw_deg)
        self._last_pose_t = t
        return None
```

</details>

**Pose line, consecutive speeds** (default, July). The same formulas, applied to the previous
pose line. The time step must exceed 1 µs, which guards against duplicate stamps. The heading
change goes through `_wrap_180` because the July path does not unwrap.

<details>
<summary>Source: <code>BluefinStreamDecoder.feed</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L388"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 388–412 (25 lines)</summary>

```python
# Velocity and heading rate
if self._last_pose is not None and self._last_pose_t is not None:
    dt = t - self._last_pose_t
    if dt > 1e-6:
        prev_x, prev_y, prev_yaw = self._last_pose
        vx = (x - prev_x) / dt
        vy = (y - prev_y) / dt
        spd = np.hypot(vx, vy)
        yaw_rate = (_wrap_180(yaw_deg - prev_yaw)) / dt
        yaw_rad = np.deg2rad(yaw_deg)

        # body frame velocity
        u_body = vx * np.sin(yaw_rad) + vy * np.cos(yaw_rad)
        v_body = -vx * np.cos(yaw_rad) + vy * np.sin(yaw_rad)

        self._last_vel = (vx, vy, spd, u_body, v_body, yaw_rate)                  

        # show max speed
        if spd > self._max_spd:
            self._max_spd = spd
            print(f"Max velocity: {spd:.3f} m/s")

self._last_pose = (x, y, yaw_deg)
self._last_pose_t = t
return None
```

</details>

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

<details>
<summary>Source: <code>BluefinStreamDecoder.feed</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L414"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 414–461 (48 lines)</summary>

```python
# 3. LiDAR line
m = self._re_lidar.match(line)
if m:
    ts_str = m.group("ts")
    t = self._real_time(ts_str)

    lidar_int = _parse_int_list_csv(m.group("body"))
    lidar_m = lidar_int.astype(np.float32) * self.lidar_unit_scale
    lidar_m = lidar_m[::-1]     # reverse lidar scan direction (clockwise)

    if self.lidar_out_of_range:
        lidar_m = np.where(lidar_m <= 0, self.lidar_max_m, lidar_m)
    
    lidar_m = np.clip(lidar_m, 0, self.lidar_max_m)
    lidar_m = _rotate_lidar_by_degrees(lidar_m, self.lidar_angle_offset_deg)
    lidar_m = _downsample_stride(lidar_m, self.lidar_out_beams)

    if self._last_pose is None:
        return None
    
    x, y, yaw_deg = self._last_pose
    vx, vy, spd, u_body, v_body, yaw_rate = self._last_vel

    return BluefinFrame(
        t_sec = t,
        ts_str = ts_str,
        x_m = x,
        y_m = y,
        yaw_deg = yaw_deg,
        vx_mps = vx,
        vy_mps = vy,
        speed_mps = spd,
        yaw_rate = yaw_rate,
        u_body_mps = u_body,
        v_body_mps = v_body,
        lidar_m = lidar_m,
        hdg_ref_deg = self._last_hdg_ref,
        s1 = self._last_s1,
        s2 = self._last_s2,
        seq = self._last_seq,
        gyro_dps = self._gyro,
        accel_mps2 = self._accel,
        quat_xyzw = self._quat,
        srvo = self._srvo,
        imu_t_sec = self._imu_t,
        imu_counter_ms = self._imu_counter
    )
return None
```

</details>

### 4.9 Reading a whole file

<a id="log_parser.frames_from_file"></a>

#### `frames_from_file()`

Read a log and give its frames one after another.

```python
frames_from_file(filepath, decoder=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `filepath` | `str` |  | the log file |
| `decoder` | `Optional[BluefinStreamDecoder]` | `None` | the line decoder (`BluefinStreamDecoder`); None makes one |

**Returns** a generator of `BluefinFrame`

**How it works**

A *generator*: `yield` hands back one frame at a time while the file is read line by line, so a
long log never has to fit in memory. `errors="ignore"` drops bytes that are not valid text
instead of stopping.

<sub>Source: [`field_deployment/DYNAMIC/log_parser.py`](../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L464), lines 464–472</sub>

```python
def frames_from_file(filepath: str, decoder: Optional[BluefinStreamDecoder] = None):
    if decoder is None:
        decoder = BluefinStreamDecoder()
    
    with open(filepath, "r", errors="ignore") as f:
        for line in f:
            frame = decoder.feed(line)
            if frame is not None:
                yield frame
```

### 4.10 The July observation dictionary

<a id="log_parser.frame_to_gym_obs"></a>

#### `frame_to_gym_obs()`

The frame as the observation of Paper 2.

```python
frame_to_gym_obs(frame, origin_xyh=None) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `frame` | `BluefinFrame` |  | one scan with its pose (`BluefinFrame`) |
| `origin_xyh` | `Optional[Tuple[float, float, float]]` | `None` | x [m], y [m] and heading [deg] taken as zero, or None |

**Returns** `Dict[str, Any]`

**How it works**

Builds the Paper 2 (July) policy's observation dictionary from a frame. With `origin_xyh` the
pose is made relative to a starting pose. `tgt` and `target_heading` are placeholders (0); the
July bridge fills them itself. The Paper 3 policy does not use this function: its 70-value
observation is built by the simulator's own code (`field_trials_bridge.md`).

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L475"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 475–505 (31 lines)</summary>

```python
def frame_to_gym_obs(
        frame: BluefinFrame,
        *,
        origin_xyh: Optional[Tuple[float, float, float]] = None
    ) -> Dict[str, Any]:
    """
    Convert frame -> Gym MultiInput dict
    If origin_xyh is provided, set (x, y, yaw) as (0,0,0)
    """
    x = frame.x_m
    y = frame.y_m
    yaw = frame.yaw_deg
    dhdg = frame.yaw_rate

    if origin_xyh is not None:
        x0, y0, yaw0 = origin_xyh
        x -= x0
        y -= y0
        yaw = _wrap_360(yaw - yaw0)
    
    obs: Dict[str, Any] = {
        "lidar": frame.lidar_m.astype(np.float32),
        "pos": np.array([x,y], dtype=np.float32),
        "hdg": np.array([yaw], dtype=np.float32),
        "dhdg": np.array([dhdg], dtype=np.float32),
        "speed": np.array([frame.speed_mps], dtype=np.float32),
        "tgt": np.array([0.0], dtype=np.float32),
        "target_heading": np.array([0.0], dtype=np.float32),
    }        

    return obs
```

</details>

### 4.11 Command-line demonstration

`python log_parser.py test_1.log` decodes `data/test_1.log` and prints each frame's pose, speeds
and LiDAR extremes, at about ten frames per second.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_parser.py#L507"><code>field_deployment/DYNAMIC/log_parser.py</code></a>, lines 507–532 (26 lines)</summary>

```python
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python log_parser.py test_1.log")
        raise SystemExit(1)
    
    decoder = BluefinStreamDecoder(lidar_out_beams=720)
    origin = None
    count = 0

    test_dir = 'data'
    test_file = sys.argv[1]
    filename = os.path.join(test_dir, test_file)

    for frame in frames_from_file(filename, decoder):
        if origin is None:
            origin = (frame.x_m, frame.y_m, frame.yaw_deg)
        
        obs = frame_to_gym_obs(frame, origin_xyh=origin)

        if count:
            print(f"Frame {count}: t={frame.t_sec:.3f}s pos={obs['pos']} yaw={obs['hdg']} dhdg={obs['dhdg']} spd={obs['speed']}")
            print(f" lidar shape: {obs['lidar'].shape}, min/max: {obs['lidar'].min():.2f}/{obs['lidar'].max():.2f}")
            time.sleep(0.1)
        count += 1
    
    print(f"Decoded {count} frames.")
```

</details>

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

The stamp at the start of a line is converted to seconds of the day. A line without a stamp
returns `None` and is not sent. The variable named `ms` holds microseconds, hence the division by
10⁶.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/fake_vessel_replay.py#L12"><code>field_deployment/DYNAMIC/fake_vessel_replay.py</code></a>, lines 12–28 (17 lines)</summary>

```python
# Timestamp
TS_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]")

def ts_to_seconds(line: str):
    """
    Extract HH:MM:SS.microseconds from the start of a log line and convert to seconds
    Return None if the line does not start with a timestamp in brackets
    """
    m = TS_RE.match(line)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    ss = int(m.group(3))
    ms = int(m.group(4))
    
    return hh*3600 + mm*60 + ss + ms/1e6
```

</details>

- The options give the address to listen on (`--bind-ip`, `--port`), the log, the replay speed,
  whether to drop RC lines, and whether to loop.
- `bind_udp` takes the port for this program alone (`field_common.py`, bridge document, section 5.3).
- The loop waits for a datagram whose text is exactly `START` and remembers the address it came
  from; anything else is printed and ignored. The format strings print their `{}` literally,
  since `print` is given extra arguments and not `.format`.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/fake_vessel_replay.py#L30"><code>field_deployment/DYNAMIC/fake_vessel_replay.py</code></a>, lines 30–53 (24 lines)</summary>

```python
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind-ip", default="0.0.0.0")     # IP to bind
    ap.add_argument("--port", type=int, default=5050)     # UDP port to listen on
    ap.add_argument("--log", required=True)     # Path to log file to replay
    ap.add_argument("--speed", type=float, default=1.0)     # Replay speed: 1x = real time
    ap.add_argument("--ignore-rc", action="store_true")     # ignore RC line
    ap.add_argument("--loop", action="store_true")  # loop log forever
    args = ap.parse_args()

    sock = bind_udp(args.bind_ip, args.port)

    print("[FAKE VESSEL] Listening on {}:{}", args.bind_ip, args.port)
    print("[FAKE VESSEL] Waiting for START...")

    # Wait for handshake
    while True:
        data, addr = sock.recvfrom(4096)
        if data.strip() == b"START":
            client_addr = addr
            print("[FAKE VESSEL] Got START from {}, streaming will start", client_addr)
            break
        else:
            print("[FAKE VESSEL] Ignoring packet from {}: {}", addr, data)
```

</details>

`replay_once` reads the log line by line. For each stamped line it sleeps for the gap since the
previous line, divided by `--speed`, then sends the line with its newline. Lines are sent one per
datagram, as the vessel does. Unlike the vessel, it sends no `hey`: the July logs contain none.
With `--loop` the log restarts after a one-second pause.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/fake_vessel_replay.py#L55"><code>field_deployment/DYNAMIC/fake_vessel_replay.py</code></a>, lines 55–90 (36 lines)</summary>

```python
def replay_once():
    t0 = None
    last_t = None 

    with open(args.log, "r", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue

            if args.ignore_rc and " RC" in line and "S1:" in line and "S2:" in line:
                continue

            t = ts_to_seconds(line)
            if t is None:
                continue

            if t0 is None:
                t0 = t
                last_t = t
            
            dt = (t - last_t) / max(args.speed, 1e-9)
            if dt > 0:
                time.sleep(dt)
            
            payload = (line + "\n").encode("utf-8", errors="replace")
            sock.sendto(payload, client_addr)
            last_t = t

while True:
    replay_once()
    if not args.loop:
        print("[FAKE VESSEL] End of log reached. Exiting.")
        break
    print("[FAKE VESSEL] Looping log...")
    time.sleep(1.0)
```

</details>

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

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L72"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 72–95 (24 lines)</summary>

```python
import argparse
import datetime
import json
import math
import os
import socket
import sys
import time

import numpy as np

from field_common import CLIENT_SILENT_S, RELAY_HEADER, RELAY_PORTS, SECOND_POSE, STILL_HERE, stop_on_signals, uninterrupted

# CONFIG: the lines of a relay during a session.  An option in the command replaces them for that run only.
# Not used with --bag and on a bench port (15000 and up): there 1 decimal and no scans between.
POSE_DECIMALS = 3       # decimals of the pose lines: 1 (as the vessel), 2, 3, ...
ALL_SCANS = True        # True: also the scans between, which the bridge's target hull needs; False: two scans a second

SESSION = "lab_2026-12-03"
POSE_SOURCES = {"map": "/map_odom", "odom": "/odometry/filtered"}
VESSEL = "192.168.8.198:5050"
BENCH_PORT = 15000             # from here up, a relay forwards commands only when --vessel is given
LIDAR_MIN_M = 1.0              # the vessel writes 0 for returns of this or less (RAW_LOG, 2026-11-26)
IMU_COUNTER_MOD = 1_000_000_000
```

</details>

### 6.3 Line formatting functions

<a id="ros2_relay.stamp_text"></a>

#### `stamp_text()`

[HH:MM:SS.ffffff] in this computer's local time, as the vessel stamps its lines.

```python
stamp_text(t) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time stamp [s since 1970] |

**Returns** `str`

**How it works**

Formats a Unix time (seconds since 1970) as `[HH:MM:SS.ffffff]` in the laptop's local time zone,
which is how the vessel stamps its own log.

**Used by** [`pose_line`](#ros2_relay.pose_line), [`lidar_line`](#ros2_relay.lidar_line), [`imu_lines`](#ros2_relay.imu_lines)

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L99), lines 99–101</sub>

```python
def stamp_text(t: float) -> str:
    """[HH:MM:SS.ffffff] in this computer's local time, as the vessel stamps its lines."""
    return datetime.datetime.fromtimestamp(t).strftime("[%H:%M:%S.%f]")
```

<a id="ros2_relay.yaw_deg"></a>

#### `yaw_deg()`

Heading angle of an orientation quaternion [deg].

```python
yaw_deg(qx, qy, qz, qw) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `qx`, `qy`, `qz`, `qw` | `float` | the quaternion |

**Returns** `float`

**Example**

```python
>>> round(yaw_deg(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)), 6)
90.0
```

**How it works**

Extracts the heading (rotation about the vertical axis) from an orientation quaternion
(x, y, z, w), the standard yaw of the Z-Y-X Euler angles:

$$\text{yaw} = \operatorname{atan2}\bigl(2(wz + xy),\; 1 - 2(y^2 + z^2)\bigr)$$

The result is in degrees, counter-clockwise from the map +x axis.

**Used by** `Formatter.pose`

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L104), lines 104–105</sub>

```python
def yaw_deg(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
```

<a id="ros2_relay.pose_line"></a>

#### `pose_line()`

A pose line from the map-frame position (m) and yaw (deg, counter-clockwise).

```python
pose_line(t, x, y, yaw, layout='vessel', decimals=1) -> str
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `t` | `float` |  | time stamp [s since 1970] |
| `x`, `y` | `float` |  | position [m] |
| `yaw` | `float` |  | heading [deg], counter-clockwise |
| `layout` | `str` | `'vessel'` | `vessel` or `july`, the order and signs of the values |
| `decimals` | `int` | `1` | number of decimals |

**Returns** `str`

**How it works**

- `layout="vessel"` writes the position and yaw as they are: A = x, B = y, C = yaw. This is what
  the vessel itself writes since November 2026.
- `layout="july"` negates x and y, giving −A, −B, C. A reader in the July layout then decodes
  x = B′ = −B and y = −A′ = A, the same position as a `nov2026` reader of the vessel layout. A
  reader in the July layout (the July bridge, or the Paper 3 bridge with `--pose-map july`) can
  therefore read relay lines correctly; the Paper 3 bridge's default needs the vessel layout.
- The format `%+05.1f` (for one decimal) prints a sign, at least five characters and one decimal
  place, as in `-000.0`. `--pose-decimals 3` gives millimetres, which removes the vessel's 0.1 m
  rounding (`ego_estimate_check.py` measured the effect).

**Used by** `field_script_tests.test_relay`, `field_script_tests.Streaming.run`, `Formatter.pose`

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L108), lines 108–113</sub>

```python
def pose_line(t: float, x: float, y: float, yaw: float, layout: str = "vessel", decimals: int = 1) -> str:
    """A pose line from the map-frame position (m) and yaw (deg, counter-clockwise)."""
    if layout == "july":
        x, y = -x, -y
    f = "%+0{}.{}f".format(5 + decimals, decimals)
    return stamp_text(t) + ",".join(f % v for v in (x, y, yaw))
```

<a id="ros2_relay.lidar_values"></a>

#### `lidar_values()`

The vessel's LiDAR values: range x 10 truncated; no return (inf, nan) and <= 1.0 m give 0.

```python
lidar_values(ranges) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ranges` | range of every beam [m] |

**Returns** `np.ndarray`

**Example**

```python
>>> lidar_values(np.array([3.27, 0.8, np.inf])).tolist()
[32, 0, 0]
```

**How it works**

Copies the vessel's conversion exactly:

1. The ranges are converted to 32-bit floats, as in the ROS message, so every comparison rounds
   the same way.
2. A range that is infinite or not-a-number (no return), or not above 1.0 m, becomes 0.
3. The rest is multiplied by 10 and truncated (`floor`) to an integer number of decimetres.

`np.where(condition, a, b)` picks `a` where the condition holds and `b` elsewhere, element by
element.

**Used by** `field_script_tests.test_relay`, [`lidar_line`](#ros2_relay.lidar_line)

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L116), lines 116–120</sub>

```python
def lidar_values(ranges) -> np.ndarray:
    """The vessel's LiDAR values: range x 10 truncated; no return (inf, nan) and <= 1.0 m give 0."""
    r = np.asarray(ranges, dtype=np.float32)
    r = np.where(np.isfinite(r) & (r > np.float32(LIDAR_MIN_M)), r, np.float32(0.0))
    return np.floor(r * np.float32(10.0)).astype(np.int64)
```

<a id="ros2_relay.lidar_line"></a>

#### `lidar_line()`

A LiDAR line in the vessel's format.

```python
lidar_line(t, ranges) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time stamp [s since 1970] |
| `ranges` |  | range of every beam [m] |

**Returns** `str`

**How it works**

Joins the integers, each printed three characters wide (`%3d`), inside brackets after the stamp.

**Used by** `field_script_tests.test_relay`, `Formatter.scan`

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L123), lines 123–124</sub>

```python
def lidar_line(t: float, ranges) -> str:
    return stamp_text(t) + "[" + ",".join("%3d" % v for v in lidar_values(ranges)) + "]"
```

<a id="ros2_relay.imu_lines"></a>

#### `imu_lines()`

GYRO (deg/s), ACCEL (m/s^2) and QUAT lines with a millisecond counter from the message stamp.

```python
imu_lines(t, stamp_s, gyro_rad_s, accel_m_s2, quat_xyzw)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time stamp [s since 1970] |
| `stamp_s` | `float` | time stamp of the ROS message [s] |
| `gyro_rad_s` |  | angular rates [rad/s] |
| `accel_m_s2` |  | accelerations [m/s²] |
| `quat_xyzw` |  | orientation quaternion |

**Returns** the three lines

**How it works**

Writes three lines from one IMU message, all sharing the stamp and a counter. The counter is the
message's own time in milliseconds, modulo 10⁹, printed with nine digits. The gyro is converted
from rad/s (ROS) to deg/s (the vessel's unit). Each value is printed as `%+011.6f`: a sign, 11
characters wide, six decimals.

**Used by** `field_script_tests.test_relay`, `Formatter.imu`

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L127), lines 127–134</sub>

```python
def imu_lines(t: float, stamp_s: float, gyro_rad_s, accel_m_s2, quat_xyzw):
    """GYRO (deg/s), ACCEL (m/s^2) and QUAT lines with a millisecond counter from the message stamp."""
    counter = "%09d" % (int(round(stamp_s * 1000.0)) % IMU_COUNTER_MOD)
    v = lambda vals: ",".join("%+011.6f" % float(x) for x in vals)
    ts = stamp_text(t)
    return [ts + counter + ",GYRO," + v(math.degrees(g) for g in gyro_rad_s),
            ts + counter + ",ACCEL," + v(accel_m_s2),
            ts + counter + ",QUAT," + v(quat_xyzw)]
```

### 6.4 The rate gate: `RateGate`

<a id="ros2_relay.RateGate"></a>

#### `class RateGate`

Passes one message per 1/hz s on average, by the messages' own stamps (0: every message), never two closer than 0.85/hz: at 2 Hz from scans 0.098 s apart, intervals of 0.49 or 0.59 s (the bridge skips a LiDAR line less than 0.4 s after the last decision's).

```python
class RateGate(hz)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `hz` | `float` | messages per second to pass; 0 passes all |

**How it works**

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

**Used by** `field_script_tests.test_relay`, `Formatter.__init__`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L137"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 137–160 (24 lines)</summary>

```python
class RateGate:
    """Passes one message per 1/hz s on average, by the messages' own stamps (0: every message),
    never two closer than 0.85/hz: at 2 Hz from scans 0.098 s apart, intervals of 0.49 or 0.59 s
    (the bridge skips a LiDAR line less than 0.4 s after the last decision's)."""

    MIN_SPACING = 0.85

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / hz if hz > 0 else 0.0
        self.due = None
        self.last = None

    def __call__(self, t: float) -> bool:
        if self.period <= 0:
            return True
        if self.due is None or t - self.due > 2 * self.period or t < self.due - 2 * self.period:
            self.due, self.last = t, None        # start, a gap, or the clock jumped back
        if t + 1e-6 < self.due:
            return False
        if self.last is not None and t - self.last < self.MIN_SPACING * self.period:
            return False
        self.due += self.period
        self.last = t
        return True
```

</details>

### 6.5 The UDP side: `UdpLink`

<a id="ros2_relay.UdpLink.__init__"></a>

#### `UdpLink.__init__()`

Open the sockets and the log.

```python
UdpLink.__init__(
    listen_ip, listen_port, vessel=None, hey_hz=2.0, log_path=None, say=print, header=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `listen_ip` | `str` |  | address to listen on |
| `listen_port` | `int` |  | port to listen on |
| `vessel` |  | `None` | address of the vessel (IP, port), or None when no commands are passed on |
| `hey_hz` | `float` | `2.0` | greetings per second sent to every connected program; 0 only answers theirs |
| `log_path` |  | `None` | file that keeps every line, or None |
| `say` |  | `print` | function that prints a message |
| `header` |  | `None` | the relay's description, sent in answer to a handshake |

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L167"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 167–183 (17 lines)</summary>

```python
def __init__(self, listen_ip: str, listen_port: int, vessel=None, hey_hz: float = 2.0, log_path=None,
             say=print, header=None) -> None:
    self.header = header                # the #RELAY line, the answer to START
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.sock.bind((listen_ip, listen_port))
    self.sock.setblocking(False)
    self.port = self.sock.getsockname()[1]
    self.vessel = vessel
    self.last_cmd = None                # the last command passed on: not left standing on exit
    self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if vessel else None
    self.clients = {}                   # address of each tool: when it was last heard
    self.hey_period = 1.0 / hey_hz if hey_hz > 0 else 0.0
    self.t_hey = 0.0
    self.say = say
    self.log = open(log_path, "a", buffering=1) if log_path else None
    self.counts = {"pose": 0, "second pose": 0, "LiDAR": 0, "scan between": 0, "IMU": 0, "sent": 0, "cmd_forwarded": 0, "cmd_dropped": 0,
                   "cmd_errors": 0, "send_errors": 0}
```

</details>

<a id="ros2_relay.UdpLink.poll"></a>

#### `UdpLink.poll()`

Handshakes and commands from the tools; the periodic "hey".

```python
UdpLink.poll() -> None
```

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L185"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 185–229 (45 lines)</summary>

```python
def poll(self) -> None:
    """Handshakes and commands from the tools; the periodic "hey"."""
    while True:
        try:
            data, addr = self.sock.recvfrom(65535)
        except (BlockingIOError, InterruptedError):
            break
        except ConnectionResetError:
            continue
        text = data.decode("utf-8", errors="replace").strip()
        if text.startswith("$"):
            if addr in self.clients:
                self.clients[addr] = time.monotonic()
            if self.cmd_sock is not None:
                try:                    # a network drop must not end the relay (this runs in a ROS timer)
                    self.cmd_sock.sendto(data, self.vessel)
                    self.counts["cmd_forwarded"] += 1
                    if text.startswith("$CMD"):
                        self.last_cmd = text
                except OSError as exc:
                    self.counts["cmd_errors"] += 1
                    if self.counts["cmd_errors"] == 1:
                        self.say("[RELAY] a command could not be sent to the vessel (%s); still trying" % exc)
            else:
                self.counts["cmd_dropped"] += 1
                if self.counts["cmd_dropped"] == 1:
                    self.say("[RELAY] a command arrived and was dropped (no --vessel): %s" % text[:60])
            continue
        new = addr not in self.clients
        self.clients[addr] = time.monotonic()
        if new:
            self.say("[RELAY] %s from %s:%d; streaming to it (%d listening)" % (text[:20] or "datagram",
                                                                               addr[0], addr[1], len(self.clients)))
        if new or text != STILL_HERE:
            self._send("hey", addr)
            if self.header:
                self._send(self.header, addr)
    now = time.monotonic()
    for addr in [a for a, heard in self.clients.items() if now - heard > CLIENT_SILENT_S]:
        del self.clients[addr]
        self.say("[RELAY] %s:%d has been silent for %.0f s: no longer streaming to it" % (addr[0], addr[1], CLIENT_SILENT_S))
    if self.hey_period and now - self.t_hey >= self.hey_period:
        self.t_hey = now
        for addr in list(self.clients):
            self._send("hey", addr)
```

</details>

<a id="ros2_relay.UdpLink._send"></a>

#### `UdpLink._send()`

Send one line and count it.

```python
UdpLink._send(line, addr) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `line` | `str` | one line of text |
| `addr` |  | address (IP, port) |

**How it works**

Sends one line with its newline. A send error (a client gone) is counted, never raised, so one
lost client cannot stop the relay.

**Used by** [`UdpLink.poll`](#ros2_relay.UdpLink.poll), [`UdpLink.emit`](#ros2_relay.UdpLink.emit)

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L231), lines 231–236</sub>

```python
def _send(self, line: str, addr) -> None:
    try:
        self.sock.sendto((line + "\n").encode(), addr)
        self.counts["sent"] += 1
    except OSError:
        self.counts["send_errors"] += 1
```

<a id="ros2_relay.UdpLink.emit"></a>

#### `UdpLink.emit()`

Send one line to every connected program.

```python
UdpLink.emit(kind, line) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `kind` | `str` | kind of line, for the counts |
| `line` | `str` | one line of text |

**How it works**

Counts the line by kind, writes it to the log file, and sends it to every client. `list(...)`
takes a copy, so the list may change while it is being walked.

**Used by** `field_script_tests.test_relay`, `field_script_tests.Streaming.run`, `run_live`

<sub>Source: [`field_deployment/DYNAMIC/ros2_relay.py`](../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L238), lines 238–243</sub>

```python
def emit(self, kind: str, line: str) -> None:
    self.counts[kind] += 1
    if self.log is not None:
        self.log.write(line + "\n")
    for addr in list(self.clients):
        self._send(line, addr)
```

<a id="ros2_relay.UdpLink.close"></a>

#### `UdpLink.close()`

Send zero commands if needed, then close the sockets and the log.

```python
UdpLink.close() -> None
```

**How it works**

Closes the log and both sockets. If the last command passed on was not zero, the zero command is sent
to the vessel three times first: once the relay has ended, the tools' own zero commands can no longer
reach it.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L245"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 245–259 (15 lines)</summary>

```python
def close(self) -> None:
    if self.last_cmd not in (None, "$CMD,0.00,0.00"):
        with uninterrupted():
            for _ in range(3):          # the tools' own zero commands can no longer pass
                try:
                    self.cmd_sock.sendto(b"$CMD,0.00,0.00", self.vessel)
                except OSError:
                    pass
                time.sleep(0.02)
        self.last_cmd = None
    if self.log is not None:
        self.log.close()
    self.sock.close()
    if self.cmd_sock is not None:
        self.cmd_sock.close()
```

</details>

### 6.6 Turning messages into lines: `Formatter`

<a id="ros2_relay.Formatter"></a>

#### `class Formatter`

Turns ROS messages into the vessel's text lines.

```python
class Formatter(args)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**How it works**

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

**Used by** `field_script_tests.test_relay`, `run_live`, [`run_bag`](#ros2_relay.run_bag)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L263"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 263–300 (38 lines)</summary>

```python
class Formatter:
    def __init__(self, args) -> None:
        self.args = args
        self.lidar_gate = RateGate(args.lidar_hz)
        self.imu_gate = RateGate(args.imu_hz)

    @staticmethod
    def msg_stamp(msg) -> float:
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def line_time(self, msg, t_arrival: float) -> float:
        return self.msg_stamp(msg) if self.args.stamp == "header" else t_arrival

    def pose(self, msg, t_arrival):
        p = msg.pose.pose
        q = p.orientation
        return [("pose", pose_line(self.line_time(msg, t_arrival), p.position.x, p.position.y,
                                   yaw_deg(q.x, q.y, q.z, q.w), self.args.pose_layout, self.args.pose_decimals))]

    def second(self, msg, t_arrival):
        """The other source's pose, named, so that no reader takes it for the pose."""
        line = self.pose(msg, t_arrival)[0][1]
        cut = line.index("]") + 1
        return [("second pose", line[:cut] + SECOND_POSE[self.args.pose_source] + "," + line[cut:])]

    def scan(self, msg, t_arrival):
        due = self.lidar_gate(self.msg_stamp(msg))
        if not due and not self.args.all_scans:
            return []
        line = lidar_line(self.line_time(msg, t_arrival), msg.ranges)
        return [("LiDAR", line) if due else ("scan between", line.replace("]", "]SCAN", 1))]

    def imu(self, msg, t_arrival):
        if self.args.imu_hz < 0 or not self.imu_gate(self.msg_stamp(msg)):
            return []
        g, a, q = msg.angular_velocity, msg.linear_acceleration, msg.orientation
        return [("IMU", s) for s in imu_lines(self.line_time(msg, t_arrival), self.msg_stamp(msg),
                                              (g.x, g.y, g.z), (a.x, a.y, a.z), (q.x, q.y, q.z, q.w))]
```

</details>

### 6.7 Live mode: `run_live`

<a id="ros2_relay.header_line"></a>

#### `header_line()`

The `#RELAY,{...}` line at the head of --log: which pose topic and options the lines carry.

```python
header_line(args, mode) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `mode` | `str` | `live` or `bag` |

**Returns** `str`

**How it works**

The first line of `--log`, and the answer to a handshake: `#RELAY,` and a JSON object with the pose source and topic, the
decimals, the layout, the scan and IMU topics and rates, whether all scans are sent, the stamp, and the listening address,
command target and `ROS_DOMAIN_ID` (live) or the bag (bag mode). A relay log therefore says which
source it carries. The line starts with `#`, so every tool that reads logs skips it as a comment.

**Used by** `run_live`, [`run_bag`](#ros2_relay.run_bag)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L304"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 304–316 (13 lines)</summary>

```python
def header_line(args, *, mode: str) -> str:
    """The `#RELAY,{...}` line at the head of --log: which pose topic and options the lines carry."""
    info = {"program": "ros2_relay.py", "mode": mode, "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "pose_source": args.pose_source if args.pose_topic == POSE_SOURCES.get(args.pose_source) else "topic",
            "pose_topic": args.pose_topic, "second_pose_topic": args.second_topic, "pose_decimals": args.pose_decimals, "pose_layout": args.pose_layout,
            "scan_topic": args.scan_topic, "lidar_hz": args.lidar_hz, "all_scans": args.all_scans, "imu_topic": args.imu_topic, "imu_hz": args.imu_hz,
            "stamp": args.stamp}
    if mode == "live":
        info.update(listen="%s:%d" % (args.listen_ip, args.listen_port), vessel=args.vessel,
                    ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0 (not set)"))
    else:
        info.update(bag=os.path.abspath(os.path.expanduser(args.bag)))
    return RELAY_HEADER + json.dumps(info, separators=(",", ":"))
```

</details>

1. The ROS modules are imported here. Without ROS loaded, the program stops with the command that
   loads it.
2. The UDP link is created with the header line, which is also written to the log; then the formatter, and ROS
   is initialised with one node named `asv_shore_relay`.
3. **Quality of service (QoS).** By default the relay uses ROS's sensor-data profile (best effort,
   recent messages only), which accepts both best-effort and reliable publishers. `--reliable`
   asks for reliable delivery.
4. `cb(kind_fn)` builds a callback for one topic: each message is formatted with the arrival time
   `time.time()`, and every resulting line is emitted.

<details>
<summary>Source: <code>run_live</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L319"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 319–346 (28 lines)</summary>

```python
def run_live(args) -> None:
    try:                                # inside: ROS 2 is on the Ubuntu laptop only; the tests load this file without it
        import rclpy
        from rclpy.node import Node
        from rclpy.executors import ExternalShutdownException
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, LaserScan
    except ImportError as exc:
        sys.exit("[RELAY] ROS 2 is not loaded (%s): run `source /opt/ros/jazzy/setup.bash` first" % exc)
    vessel = parse_addr(args.vessel) if args.vessel else None
    header = header_line(args, mode="live")
    link = UdpLink(args.listen_ip, args.listen_port, vessel, args.hey_hz, args.log, header=header)
    if link.log is not None:
        link.log.write(header + "\n")
    fmt = Formatter(args)
    rclpy.init()
    node = Node("asv_shore_relay")
    if args.reliable:
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    else:
        qos = qos_profile_sensor_data

    def cb(kind_fn):
        def f(msg):
            for kind, line in kind_fn(msg, time.time()):
                link.emit(kind, line)
        return f
```

</details>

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

<details>
<summary>Source: <code>run_live</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L348"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 348–387 (40 lines)</summary>

```python
node.create_subscription(Odometry, args.pose_topic, cb(fmt.pose), qos)
if args.second_topic:
    node.create_subscription(Odometry, args.second_topic, cb(fmt.second), qos)
node.create_subscription(LaserScan, args.scan_topic, cb(fmt.scan), qos)
if args.imu_hz >= 0:
    node.create_subscription(Imu, args.imu_topic, cb(fmt.imu), qos)
node.create_timer(0.01, link.poll)
last = {"t": time.monotonic(), "c": dict(link.counts)}

def report():
    now, c = time.monotonic(), dict(link.counts)
    dt = now - last["t"]
    rates = ", ".join("%s %.1f/s" % (k, (c[k] - last["c"][k]) / dt) for k in ("pose", "second pose", "LiDAR", "scan between", "IMU"))
    print("[RELAY] %s; %d listening; commands forwarded %d, dropped %d, FAILED %d" % (
        rates, len(link.clients), c["cmd_forwarded"], c["cmd_dropped"], c["cmd_errors"]))
    for kind, topic in (("pose", args.pose_topic), ("second pose", args.second_topic)):
        if topic and c[kind] == last["c"][kind]:
            print("[RELAY] no %s message in the last %.0f s: check ROS_DOMAIN_ID (%s), the network and "
                  "`ros2 topic list`" % (topic, dt, os.environ.get("ROS_DOMAIN_ID", "0, not set")))
    last["t"], last["c"] = now, c

node.create_timer(args.report_s, report)
print("[RELAY] pose source %s: %s, %d decimal(s)%s" % (
    args.pose_source if args.pose_topic == POSE_SOURCES.get(args.pose_source) else "topic", args.pose_topic,
    args.pose_decimals, "; heading 0 = the odometry's last reset" if args.pose_topic == POSE_SOURCES["odom"] else ""))
print("[RELAY] listening for START on %s:%d; topics %s, %s, %s; LiDAR %s, IMU %s; pose layout %s; "
      "ROS_DOMAIN_ID %s; commands %s" % (args.listen_ip, link.port, args.pose_topic, args.scan_topic,
                                         args.imu_topic, rate_text(args.lidar_hz) + (" and the scans between" if args.all_scans else ""), rate_text(args.imu_hz),
                                         args.pose_layout, os.environ.get("ROS_DOMAIN_ID", "0 (not set)"),
                                         "GO TO THE VESSEL at %s:%d" % vessel if vessel else "dropped (no --vessel)"))
try:
    rclpy.spin(node)
except (KeyboardInterrupt, ExternalShutdownException):
    pass
finally:
    link.close()                        # the zero commands first
    print("[RELAY] stopped: %s" % ", ".join("%s %d" % kv for kv in link.counts.items()))
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
```

</details>

### 6.8 Bag mode: `run_bag`

<a id="ros2_relay.run_bag"></a>

#### `run_bag()`

Turn a recorded ROS bag into a text log.

```python
run_bag(args) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**How it works**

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

**Used by** [`main`](#ros2_relay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L391"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 391–427 (37 lines)</summary>

```python
def run_bag(args) -> None:
    try:                                # inside: as in run_live
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as exc:
        sys.exit("[RELAY] ROS 2 is not loaded (%s): run `source /opt/ros/jazzy/setup.bash` first" % exc)
    if not args.log:
        sys.exit("[RELAY] --bag needs --log")
    meta = os.path.join(os.path.expanduser(args.bag), "metadata.yaml")
    storage = "mcap" if os.path.exists(meta) and "mcap" in open(meta).read() else "sqlite3"
    if args.bag.endswith(".mcap"):             # a bare .mcap file (no folder or metadata.yaml)
        storage = "mcap"
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=os.path.expanduser(args.bag), storage_id=storage),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    fmt = Formatter(args)
    handlers = {args.pose_topic: fmt.pose, args.scan_topic: fmt.scan}
    if args.imu_hz >= 0:
        handlers[args.imu_topic] = fmt.imu
    missing = [t for t in handlers if t not in types]
    if missing:
        sys.exit("[RELAY] not in the bag: %s" % ", ".join(missing))
    if args.second_topic in types:
        handlers[args.second_topic] = fmt.second
    classes = {t: get_message(types[t]) for t in handlers}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(handlers)))
    counts = {"pose": 0, "second pose": 0, "LiDAR": 0, "scan between": 0, "IMU": 0}
    with open(args.log, "w") as out:
        out.write(header_line(args, mode="bag") + "\n")
        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            for kind, line in handlers[topic](deserialize_message(data, classes[topic]), t_ns * 1e-9):
                out.write(line + "\n")
                counts[kind] += 1
    print("[RELAY] %s -> %s: %s" % (args.bag, args.log, ", ".join("%s %d" % kv for kv in counts.items())))
```

</details>

### 6.9 Tests: `field_script_tests.py relay`

The tests are kept apart from the deployed scripts and need no ROS. This one compares the output with lines taken from the vessel's own log of
2026-11-26:

- pose lines in both layouts;
- LiDAR values at the edge cases: inf, 0.99 m, exactly 1.0 m, 1.0005 m, nan;
- the IMU line format, including the counter and the rad/s to deg/s conversion;
- the rate gate on scans 0.0977 s apart: 12 passes in 60 scans, intervals between 0.425 s and
  0.6 s.

<details>
<summary>Source: <code>test_relay</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L100"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 100–148 (49 lines)</summary>

```python
def test_relay() -> int:
    """ros2_relay.py: line formats, the parser, the LiDAR gate, the UDP link, zero commands on exit."""
    problems = []
    t = datetime.datetime(2026, 11, 26, 11, 8, 36, 543843).timestamp()
    # Formats, against lines of the vessel's own log
    if relay.pose_line(t, -0.04, 0.0, -5.6) != "[11:08:36.543843]-000.0,+000.0,-005.6":
        problems.append("pose line: %s" % relay.pose_line(t, -0.04, 0.0, -5.6))
    if relay.pose_line(t, 8.94, -3.81, 21.94, "july") != "[11:08:36.543843]-008.9,+003.8,+021.9":
        problems.append("pose line, July layout")
    v = relay.lidar_values([float("inf"), 0.99, 1.0, 1.0005, 9.57, 15.29, float("nan"), 0.3])
    if v.tolist() != [0, 0, 0, 10, 95, 152, 0, 0]:
        problems.append("LiDAR values %s" % v.tolist())
    if not relay.lidar_line(t, [9.5, 0.2, 10.0]).endswith("[ 95,  0,100]"):
        problems.append("LiDAR line %s" % relay.lidar_line(t, [9.5, 0.2, 10.0]))
    g = relay.imu_lines(t, 6685.016, (0.0, 0.0, math.radians(-0.0625)), (0.03, 0.03, -0.01), (-0.037537, -0.017395, 0.737122, 0.674438))
    want = ["[11:08:36.543843]006685016,GYRO,+000.000000,+000.000000,-000.062500",
            "[11:08:36.543843]006685016,ACCEL,+000.030000,+000.030000,-000.010000",
            "[11:08:36.543843]006685016,QUAT,-000.037537,-000.017395,+000.737122,+000.674438"]
    if g != want:
        problems.append("IMU lines %s" % g)
    gate = relay.RateGate(2.0)
    passed = [round(k * 0.0977, 4) for k in range(60) if gate(k * 0.0977)]
    if len(passed) != 12 or max(np.diff(passed)) > 0.6 or min(np.diff(passed)) < 0.425:
        problems.append("LiDAR gate %s" % passed)
    # The other pose topic goes along as a named line, which no reader takes for the pose
    message = NS(pose=NS(pose=NS(position=NS(x=1.0, y=2.0), orientation=NS(x=0.0, y=0.0, z=math.sin(math.radians(15.0)), w=math.cos(math.radians(15.0))))))
    for source, name in (("map", "ODOM"), ("odom", "MAP")):
        fmt = relay.Formatter(NS(lidar_hz=2.0, all_scans=False, imu_hz=10.0, stamp="receive", pose_layout="vessel", pose_decimals=3, pose_source=source))
        (kind, line), = fmt.second(message, t)
        if (kind, line) != ("second pose", "[11:08:36.543843]%s,+001.000,+002.000,+030.000" % name):
            problems.append("second pose line %s" % line)
        m = field_common.SECOND_POSE_LINE.match(line)
        if m is None or m.group("name") != name or log_parser.BluefinStreamDecoder._re_pose.match(line):
            problems.append("second pose line read as %s" % m)
    # --all-scans: the LiDAR lines stay as they are, the scans between them go along under a name no other reader takes
    out = {}
    for every in (False, True):
        fmt = relay.Formatter(NS(lidar_hz=2.0, all_scans=every, imu_hz=10.0, stamp="receive"))
        out[every] = [q for k in range(60) for q in fmt.scan(NS(header=NS(stamp=NS(sec=100, nanosec=int(k * 97.7e6))), ranges=[5.0 + 0.1 * k] * 720), t + 0.0977 * k)]
    between = [line for kind, line in out[True] if kind == "scan between"]
    if [q for q in out[True] if q[0] == "LiDAR"] != out[False] or len(out[False]) != 12 or len(between) != 48:
        problems.append("--all-scans: %d LiDAR lines, %d between" % (len(out[False]), len(between)))
    dec = log_parser.BluefinStreamDecoder()
    dec.feed(relay.pose_line(t, 1.0, 2.0, 30.0))
    for line in between:
        m = field_common.BETWEEN_LINE.match(line)
        if m is None or dec.feed(line) is not None or dec.feed(m["stamp"] + m["body"]) is None or logger.classify(line) != ("stamped SCAN", "ignored"):
            problems.append("SCAN line read as %s: %s" % (m, line[:40]))
            break
```

</details>

It then feeds the relay's own lines to `log_parser` in raw-log mode and checks the result:
exactly one frame, the gyro value read, and the pose decoded as x = −2, y = 1, heading 330°.
That is what the `nov2026` reading of (A, B, C) = (1, 2, 30) must give.

<details>
<summary>Source: <code>test_relay</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L149"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 149–163 (15 lines)</summary>

```python
# The parser reads every kind
dec = log_parser.BluefinStreamDecoder.raw_format()
lines = [relay.pose_line(t, 1.0, 2.0, 30.0)] + g + [relay.lidar_line(t + 0.05, [5.0] * 720)]
frames = []
with contextlib.redirect_stdout(io.StringIO()):
    for line in lines:
        fr = dec.feed(line)
        if fr is not None:
            frames.append(fr)
if len(frames) != 1 or frames[0].gyro_dps is None or abs(frames[0].gyro_dps[2] + 0.0625) > 1e-9:
    problems.append("log_parser did not read the relay's lines as expected")
else:
    x, y, h = frames[0].x_m, frames[0].y_m, frames[0].yaw_deg
    if (round(x, 3), round(y, 3), round(h % 360, 3)) != (-2.0, 1.0, 330.0):
        problems.append("log_parser nov2026 reading of the pose: %s" % ((x, y, h),))
```

</details>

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

<details>
<summary>Source: <code>test_relay</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L164"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 164–256 (93 lines)</summary>

```python
# UDP: two tools, handshake, streaming, command forwarding
vessel = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
vessel.bind(("127.0.0.1", 0))
vessel.settimeout(1.0)
link = relay.UdpLink("127.0.0.1", 0, vessel.getsockname(), hey_hz=0, say=lambda s: None)
tools = []
for _ in range(2):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.settimeout(1.0)
    s.sendto(b"START\n", ("127.0.0.1", link.port))
    tools.append(s)
time.sleep(0.05)
link.poll()
for line in lines:
    link.emit("pose", line)
for k, s in enumerate(tools):
    got = []
    try:
        while len(got) < 1 + len(lines):
            got.append(s.recvfrom(65535)[0].decode().rstrip("\n"))
    except socket.timeout:
        pass
    if got != ["hey"] + lines:
        problems.append("tool %d received %d of %d lines" % (k, len(got), 1 + len(lines)))
tools[0].sendto(b"$CMD,-0.10,50", ("127.0.0.1", link.port))
time.sleep(0.05)
link.poll()
try:
    fwd = vessel.recvfrom(65535)[0]
except socket.timeout:
    fwd = b""
if fwd != b"$CMD,-0.10,50":
    problems.append("command forwarded as %r" % fwd)
# The network to the vessel drops, then returns: the relay carries on and forwards again
real_sock = link.cmd_sock

class Down:
    def sendto(self, *_):
        raise OSError(101, "Network is unreachable")

try:
    link.cmd_sock = Down()
    tools[0].sendto(b"$CMD,0.00,25.00", ("127.0.0.1", link.port))
    time.sleep(0.05)
    link.poll()
    link.cmd_sock = real_sock
    tools[0].sendto(b"$CMD,0.00,0.00", ("127.0.0.1", link.port))
    time.sleep(0.05)
    link.poll()
    after = vessel.recvfrom(65535)[0]
except OSError as exc:                  # socket.timeout included
    after = repr(exc).encode()
    link.cmd_sock = real_sock
if after != b"$CMD,0.00,0.00" or link.counts["cmd_errors"] != 1:
    problems.append("after a network drop: %r, %d errors counted" % (after, link.counts["cmd_errors"]))
# The relay ends while a tool commands propulsion: the vessel is left on zero
tools[0].sendto(b"$CMD,0.00,25.00", ("127.0.0.1", link.port))
time.sleep(0.05)
link.poll()
link.close()
left = []
try:
    while len(left) < 4:
        left.append(vessel.recvfrom(65535)[0])
except OSError:
    pass
if left != [b"$CMD,0.00,25.00"] + [b"$CMD,0.00,0.00"] * 3:
    problems.append("on exit the vessel got %r" % left)
# Where commands go when --vessel is not given: to the vessel, but nowhere on a bench port
live, given = relay.run_live, []
relay.run_live = lambda args: given.append(args.vessel)
argv = sys.argv
try:
    for extra in ([], ["--listen-port", "15051"], ["--listen-port", "15051", "--vessel", "127.0.0.1:9"], ["--vessel", ""]):
        sys.argv = ["ros2_relay.py"] + extra
        relay.main()
finally:
    relay.run_live, sys.argv = live, argv
if given != [relay.VESSEL, "", "127.0.0.1:9", ""]:
    problems.append("commands forwarded to %s" % given)
problems += second_signal()
vessel.close()
for s in tools:
    s.close()
if problems:
    print("[TEST] FAILED:\n  " + "\n  ".join(problems))
    return 1
print("[TEST] PASSED: pose, LiDAR and IMU lines as the vessel's log writes them (and the July "
      "layout), log_parser reads them, LiDAR rate gate, handshake and streaming to two tools, "
      "command forwarding, also after a network drop, and none from a bench port by default; zero commands on exit, also "
      "with further signals during them")
return 0
```

</details>

<a id="field_script_tests.test_switch"></a>

#### `test_switch()`

Two relays and one local port: each run reads its own relay only, and a relay forgets a tool that has gone.

```python
test_switch() -> int
```

**Returns** `int`

**How it works**

Two relays stream at the same time, with different positions. The logger runs four times in turn on the
two, always from one local port. Each log must hold the lines of its own relay only, and after the last
run that relay must still know the tool while the other has forgotten it.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L279"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 279–321 (43 lines)</summary>

```python
def test_switch() -> int:
    """Two relays and one local port: each run reads its own relay only, and a relay forgets a tool that has gone."""
    problems = []
    folder = tempfile.mkdtemp(prefix="relay_switch_test_")
    free = field_common.bind_udp("127.0.0.1", 0)
    port = free.getsockname()[1]
    free.close()
    before = field_common.START_EVERY_S, relay.CLIENT_SILENT_S
    field_common.START_EVERY_S, relay.CLIENT_SILENT_S = 0.2, 1.0
    relays = {"odom": Streaming("odom", 1.0), "map": Streaming("map", 2.0)}
    try:
        for k, name in enumerate(("odom", "map", "odom", "map")):
            args = logger.build_parser().parse_args(["--bind-ip", "127.0.0.1", "--local-port", str(port), "--server-ip", "127.0.0.1",
                                                     "--server-port", str(relays[name].link.port), "--no-render",
                                                     "--duration-s", "0.6" if k < 3 else "2.0",
                                                     "--out", os.path.join(folder, "%d_%s.log" % (k, name))])
            meta = logger.record(args, out=Quiet())
            with open(meta["log"], encoding="utf-8") as fh:
                got = [line.split("]")[1].split(",")[0] for line in fh if line.startswith("[")]
            want = "%+06.1f" % relays[name].x
            if len(got) < 10 or set(got) != {want}:
                problems.append("run %d on %s: %d lines, x %s, expected %s only" % (k, name, len(got), sorted(set(got)), want))
            if k and not meta["datagrams_ignored"]:
                problems.append("run %d: the other relay was not streaming, nothing tested" % k)
            if (meta["relay"] or {}).get("pose_source") != name:
                problems.append("run %d: relay named as %s" % (k, meta["relay"]))
        # The last run took twice the silence limit: its own relay kept it, the other forgot it
        if relays["odom"].link.clients or not relays["map"].link.clients:
            problems.append("after 2 s on the map relay: odom %s, map %s" % (relays["odom"].link.clients, relays["map"].link.clients))
        if any("silent" in s for s in relays["map"].said[-1:]):
            problems.append("the map relay dropped a tool that was listening")
    finally:
        field_common.START_EVERY_S, relay.CLIENT_SILENT_S = before
        for r in relays.values():
            r.over.set()
            r.join(2.0)
            r.link.close()
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: four runs in turn on two relays from one local port, each with its own relay's "
          "lines only; a relay keeps the tool that listens and forgets the one that has gone")
    return 0
```

</details>

<a id="field_script_tests.test_config"></a>

#### `test_config()`

Check the CONFIG of the relay, the logger and the manoeuvre sender.

```python
test_config() -> int
```

**Returns** `int` – 0 when all passed

**How it works**

Each program is started with one command and one CONFIG, and stopped where it would open its link. The options it arrives with must be the
expected ones: CONFIG where the command is silent, the command where it speaks, and the former ports with a server of its own. A wrong
value in CONFIG must end the start with its name.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L587"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 587–653 (67 lines)</summary>

```python
def test_config() -> int:
    """What a command means with CONFIG, and that a command with a server of its own means what it did before."""
    seen, problems, argv = [], [], sys.argv

    class Kept:
        def __init__(self, args):
            seen.append(args)

        def run(self):
            return None

    kept = [(relay, "run_live", seen.append), (relay, "run_bag", seen.append), (logger, "record", seen.append), (man, "Runner", Kept),
            (relay, "POSE_DECIMALS", 3), (relay, "ALL_SCANS", True), (logger, "POSE_SOURCE", "odom"), (logger, "LOCAL_PORT", 5001),
            (man, "POSE_SOURCE", "odom"), (man, "LOCAL_PORT", 5003), (man, "RUDDER_SIGN", -1)]
    before = [(module, name, getattr(module, name)) for module, name, _ in kept]

    def started(tool, words, **config):
        for module, name, value in kept:
            setattr(module, name, value)
        for name, value in config.items():
            setattr(tool, name, value)
        sys.argv, out = [tool.__name__ + ".py", *words.split()], io.StringIO()
        seen.clear()
        try:
            with contextlib.redirect_stderr(out):
                tool.main()
        except SystemExit:
            return out.getvalue().strip().split("\n")[-1]
        return seen[0]

    link, hold = ("server_ip", "server_port", "local_port"), " hold --rpm 0 --duration-s 1"
    lines = ("listen_port", "pose_decimals", "all_scans")
    try:
        for tool, words, config, names, want in (
                (logger, "", {}, link, ("127.0.0.1", 5052, 5001)),
                (logger, "--pose-source map", {}, link, ("127.0.0.1", 5051, 5001)),
                (logger, "--local-port 5002", {"POSE_SOURCE": "map"}, link, ("127.0.0.1", 5051, 5002)),
                (logger, "--server-ip 192.168.8.198", {}, link, ("192.168.8.198", 5050, 5000)),
                (logger, "--server-ip 127.0.0.1 --server-port 5051", {}, link, ("127.0.0.1", 5051, 5000)),
                (man, hold, {}, link + ("rudder_sign",), ("127.0.0.1", 5052, 5003, -1.0)),
                (man, "--local-port 5004 --rudder-sign -1" + hold, {"RUDDER_SIGN": 1}, link + ("rudder_sign",), ("127.0.0.1", 5052, 5004, -1.0)),
                (man, hold + " --pose-source map --rudder-sign 1", {}, link + ("rudder_sign",), ("127.0.0.1", 5051, 5003, 1.0)),
                (man, "--server-ip 192.168.8.198" + hold, {}, link + ("rudder_sign",), ("192.168.8.198", 5050, 5000, -1.0)),
                (relay, "--pose-source odom", {}, lines, (5052, 3, True)),
                (relay, "--no-all-scans --pose-decimals 2", {}, lines, (5051, 2, False)),
                (relay, "", {"POSE_DECIMALS": 1, "ALL_SCANS": False}, lines, (5051, 1, False)),
                (relay, "--listen-port 15051", {}, lines, (15051, 1, False)),
                (relay, "--bag b --log l", {}, lines, (5051, 1, False)),
                (relay, "--bag b --log l --pose-decimals 3 --all-scans", {}, lines, (5051, 3, True))):
            args = started(tool, words, **config)
            got = args if isinstance(args, str) else tuple(getattr(args, name) for name in names)
            if got != want:
                problems.append("%s %s with %s: %s, not %s" % (tool.__name__, words, config, got, want))
        for tool, words, config, says in ((logger, "", {"POSE_SOURCE": "odometry"}, "CONFIG: POSE_SOURCE = 'odometry'; allowed: 'map', 'odom'"),
                                          (man, hold, {"RUDDER_SIGN": 0}, "CONFIG: RUDDER_SIGN = 0; allowed: -1, 1"),
                                          (man, "--pose-source map --server-port 5052" + hold, {}, "not both"),
                                          (relay, "", {"POSE_DECIMALS": 0}, "in CONFIG"), (relay, "", {"ALL_SCANS": "no"}, "in CONFIG")):
            got = started(tool, words, **config)
            if not isinstance(got, str) or says not in got:
                problems.append("%s %s with %s: %s" % (tool.__name__, words, config, got))
    finally:
        sys.argv = argv
        for module, name, value in before:
            setattr(module, name, value)
    print("[TEST] FAILED:\n  " + "\n  ".join(problems) if problems else "[TEST] PASSED: CONFIG of the relay, the logger and the manoeuvre "
          "sender, the command over it, and the former link with --server-ip")
    return int(bool(problems))
```

</details>

### 6.10 Command line

<a id="ros2_relay.main"></a>

#### `main()`

Relay the ROS 2 topics, or turn a recorded bag into a log.

```python
main() -> None
```

**How it works**

`allow_abbrev=False` refuses shortened option names, so a typo cannot select a different option.
`--pose-topic`, when given, overrides `--pose-source`. Without `--vessel`, commands go to `VESSEL`, or
nowhere on a bench port. The poses' decimals and the scans between come from the CONFIG section at the top of the script (3 decimals, all
scans) unless the command says otherwise; a bag and a bench port keep 1 decimal and no scans between. The relay refuses ports 5000 and 5050, which belong to a field tool and to the vessel. It then
runs bag mode or live mode.

**Used by** `field_script_tests.test_relay`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay.py#L442"><code>field_deployment/DYNAMIC/ros2_relay.py</code></a>, lines 442–491 (50 lines)</summary>

```python
def main() -> None:
    stop_on_signals()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.set_defaults(second_topic=None)
    ap.add_argument("--listen-ip", default="127.0.0.1", help="where the tools send START (0.0.0.0: other computers too)")
    ap.add_argument("--listen-port", type=int, default=None, help="default: 5051 with --pose-source map, 5052 with odom")
    ap.add_argument("--vessel", default=None, metavar="IP:PORT",
                    help="forward the tools' $CMD datagrams here (default %s, and nowhere on a bench port, %d "
                         "and up); \"\": drop them" % (VESSEL, BENCH_PORT))
    ap.add_argument("--log", default=None, help="also write every line to this file (appended; with --bag: written)")
    ap.add_argument("--lidar-hz", type=float, default=2.0, help="LiDAR lines per second (0: every scan)")
    ap.add_argument("--all-scans", action=argparse.BooleanOptionalAction, default=None,
                    help="also send the scans between the LiDAR lines, as SCAN lines: for a run with the bridge's --target-hull")
    ap.add_argument("--imu-hz", type=float, default=10.0, help="IMU samples per second (0: every message, -1: none)")
    ap.add_argument("--pose-layout", choices=("vessel", "july"), default="vessel")
    ap.add_argument("--pose-decimals", type=int, default=None, help="1: as the vessel; more for finer positions (default: CONFIG; 1 for a bag or a bench port)")
    ap.add_argument("--stamp", choices=("receive", "header"), default="receive")
    ap.add_argument("--hey-hz", type=float, default=2.0, help="'hey' lines per second to each tool (0: only in reply)")
    ap.add_argument("--reliable", action="store_true", help="reliable QoS (default: best effort, as sensor data)")
    ap.add_argument("--pose-source", choices=tuple(POSE_SOURCES), default="map",
                    help="map: /map_odom (SLAM map, tied to the pool, with jumps); odom: /odometry/filtered "
                         "(smooth; zero at the odometry's last reset); the other one goes along as a second line")
    ap.add_argument("--pose-topic", default=None, help="any other nav_msgs/Odometry topic; overrides --pose-source")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--imu-topic", default="/imu/data_raw")
    ap.add_argument("--report-s", type=float, default=10.0, help="seconds between rate reports")
    ap.add_argument("--bag", default=None, help="write this recorded bag as a raw log (--log) and exit")
    args = ap.parse_args()
    if args.listen_port is None:
        args.listen_port = RELAY_PORTS[args.pose_source]
    if args.listen_port in (5000, 5050):
        ap.error("--listen-port %d is a field tool's or the vessel's port; use another (default %d)"
                 % (args.listen_port, RELAY_PORTS[args.pose_source]))
    if args.vessel is None:
        args.vessel = "" if args.listen_port >= BENCH_PORT else VESSEL
    session = not args.bag and args.listen_port < BENCH_PORT
    if args.pose_decimals is None:
        args.pose_decimals = POSE_DECIMALS if session else 1
    if args.all_scans is None:
        args.all_scans = session and ALL_SCANS
    if not isinstance(args.pose_decimals, int) or args.pose_decimals < 1 or not isinstance(args.all_scans, bool):
        ap.error("--pose-decimals, or POSE_DECIMALS in CONFIG, must be a whole number from 1; ALL_SCANS in CONFIG True or False")
    if args.pose_topic in (None, POSE_SOURCES[args.pose_source]):
        args.second_topic = next(t for name, t in POSE_SOURCES.items() if name != args.pose_source)
    args.pose_topic = args.pose_topic or POSE_SOURCES[args.pose_source]
    if args.bag:
        run_bag(args)
    else:
        run_live(args)
```

</details>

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

- `HELLO` is the handshake text.
- The five line patterns are **copies** of the decoder's (section 4.6). The tests check that
  they are still identical whenever `log_parser` can be imported.
- `RE_TS` reads the stamp with any number of fraction digits.
- `RE_INT`, `RE_NUMBERS`, `RE_SEQ_WORD` and `RE_WORD` describe lines the decoder does not know, to
  give them readable names in the table.
- `MAX_KINDS` caps the table at 40 kinds, so a stream of random data cannot fill the memory.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L64"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 64–90 (27 lines)</summary>

```python
HELLO = "START"
LIDAR_RAW_BEAMS = 720

# The decoder's four line formats, as in log_parser.BluefinStreamDecoder (copied so that this
# program needs nothing outside the standard library; field_script_tests.py checks they
# are still equal).
RE_HDG = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<seq>\d+)\]\s*HDG:(?P<hdg>[-+]?\d+(?:\.\d+)?)\s*$")
RE_POSE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$")
RE_RC = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<seq>\d+)\]\s*"
    r"S1:(?P<s1>\d+)\s*S2:(?P<s2>\d+)\s*RC\s*$")
RE_LIDAR = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<body>.*)\]\s*$")
# The vessel's own log adds IMU and servo lines; log_parser reads them since 2026-11-27.
RE_VESSEL = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\](?P<counter>\d+),(?P<kind>GYRO|ACCEL|QUAT|SRVO),"
    r"(?P<vals>[-+0-9.,]+)\s*$")

RE_TS = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d+)\]")
RE_INT = re.compile(r"[-+]?\d+")
RE_NUMBERS = re.compile(r"^[-+]?\d+(?:\.\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?)+\s*$")
RE_SEQ_WORD = re.compile(r"^\[\d+\]\s*([A-Za-z_][A-Za-z0-9_]*)")
RE_WORD = re.compile(r"^\s*#?\s*([A-Za-z_][A-Za-z0-9_]*)")
MAX_KINDS = 40
```

</details>

### 7.3 Classifying a line

<a id="udp_raw_logger.vessel_seconds"></a>

#### `vessel_seconds()`

Seconds of day from the vessel's [HH:MM:SS.ffffff] stamp, or None.

```python
vessel_seconds(line)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `line` | one line of text |

**Returns** the time [s], or None

**Example**

```python
>>> vessel_seconds("[00:01:02.500000]1.0,2.0,3.0")
62.5
```

**How it works**

Seconds of the day from a line's stamp, or `None`. The fraction is divided by 10 to the power of
its number of digits, so both `.5` and `.500000` read as half a second.

**Used by** `Kinds.add`, [`check_file`](#udp_raw_logger.check_file)

<sub>Source: [`field_deployment/DYNAMIC/udp_raw_logger.py`](../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L96), lines 96–102</sub>

```python
def vessel_seconds(line):
    """Seconds of day from the vessel's [HH:MM:SS.ffffff] stamp, or None."""
    m = RE_TS.match(line)
    if m is None:
        return None
    hh, mm, ss, frac = m.groups()
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(frac) / 10.0 ** len(frac)
```

<a id="udp_raw_logger.classify"></a>

#### `classify()`

(kind, what the bridges' decoder does with the line).

```python
classify(line)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `line` | one line of text |

**Returns** the kind of line, and `read` or `ignored`

**How it works**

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

**Used by** `field_script_tests.test_relay`, [`field_script_tests.test_logger`](#field_script_tests.test_logger), `Kinds.add`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L105"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 105–148 (44 lines)</summary>

```python
def classify(line):
    """(kind, what the bridges' decoder does with the line)."""
    s = line.strip()
    if not s:
        return "empty line", "ignored"
    if RE_RC.match(s):
        return "RC", "read"
    if RE_HDG.match(s):
        return "HDG", "read"
    if RE_POSE.match(s):
        return "pose (3 values)", "read"
    m = RE_VESSEL.match(s)
    if m:
        return "vessel %s (%d values)" % (m.group("kind"), len([v for v in m.group("vals").split(",") if v])), "read"
    m = RE_LIDAR.match(s)
    if m:
        values = [p.strip() for p in m.group("body").split(",")]
        values = [p for p in values if p]
        if not values:
            return "empty bracketed list", "decoder error"
        if all(RE_INT.fullmatch(p) for p in values):
            if len(values) == LIDAR_RAW_BEAMS:
                return "LiDAR scan (720)", "read"
            return "bracketed list of %d integers" % len(values), "taken as a scan"
        word = RE_SEQ_WORD.match(m.group(0)[m.end("ts") + 1:])
        label = word.group(1) if word else "values"
        return "bracketed %s line" % label, "decoder error"
    t = RE_TS.match(s)
    if t:
        rest = s[t.end():]
        word = RE_SEQ_WORD.match(rest)
        if word:
            return "[seq] %s" % word.group(1), "ignored"
        if RE_NUMBERS.match(rest):
            n = len(rest.split(","))
            return "numbers (%d values)" % n, "ignored"
        word = RE_WORD.match(rest)
        return ("stamped %s" % word.group(1)) if word else "stamped, other", "ignored"
    if s.lower() == "hey":
        return "hey", "ignored"
    word = RE_WORD.match(s)
    if word:
        return ("#%s" % word.group(1)) if s.startswith("#") else word.group(1), "ignored"
    return "other", "ignored"
```

</details>

### 7.4 Counting kinds: `Kinds`

<a id="udp_raw_logger.Kinds"></a>

#### `class Kinds`

Counts, first example and rate of each line kind.

**How it works**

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

**Used by** `record`, [`check_file`](#udp_raw_logger.check_file)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L151"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 151–197 (47 lines)</summary>

```python
class Kinds:
    """Counts, first example and rate of each line kind."""

    def __init__(self):
        self.rows = collections.OrderedDict()

    def add(self, line, t_arrival):
        kind, verdict = classify(line)
        if kind not in self.rows and len(self.rows) >= MAX_KINDS:
            kind, verdict = "other (kind limit reached)", "?"
        row = self.rows.get(kind)
        new = row is None
        if new:
            row = self.rows[kind] = {"verdict": verdict, "count": 0, "example": line.strip()[:300],
                                     "first_arrival": t_arrival, "last_arrival": t_arrival,
                                     "first_vessel": None, "last_vessel": None}
        row["count"] += 1
        row["last_arrival"] = t_arrival
        tv = vessel_seconds(line.strip())
        if tv is not None:
            if row["first_vessel"] is None:
                row["first_vessel"] = tv
            row["last_vessel"] = tv
        return (kind, row) if new else None

    @staticmethod
    def rate(row):
        """Lines per second, by the vessel's stamps when the kind carries them."""
        n = row["count"]
        if n < 2:
            return None
        if row["first_vessel"] is not None and row["last_vessel"] is not None:
            span = row["last_vessel"] - row["first_vessel"]
        else:
            span = row["last_arrival"] - row["first_arrival"]
        return (n - 1) / span if span > 0 else None

    def table(self):
        out = ["  %-34s %8s %9s  %s" % ("line kind", "count", "rate /s", "decoder")]
        for kind, row in self.rows.items():
            r = self.rate(row)
            out.append("  %-34s %8d %9s  %s" % (kind[:34], row["count"], "-" if r is None else "%.1f" % r,
                                                row["verdict"]))
        return "\n".join(out)

    def as_dict(self):
        return {k: dict(v, rate_per_s=self.rate(v)) for k, v in self.rows.items()}
```

</details>

### 7.5 Recording

<a id="udp_raw_logger.free_name"></a>

#### `free_name()`

`path`, or `path` with _2, _3, ... before the extension if it exists.

```python
free_name(path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `path` | the wanted file name |

**Returns** a name that does not exist yet

**How it works**

Never overwrites: if the file exists, `_2`, `_3`, … is added before the extension.

**Used by** `record`

<sub>Source: [`field_deployment/DYNAMIC/udp_raw_logger.py`](../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L203), lines 203–211</sub>

```python
def free_name(path):
    """`path`, or `path` with _2, _3, ... before the extension if it exists."""
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 2
    while os.path.exists("%s_%d%s" % (stem, k, ext)):
        k += 1
    return "%s_%d%s" % (stem, k, ext)
```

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

<details>
<summary>Source: <code>record</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L218"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 218–259 (42 lines)</summary>

```python
def record(args, *, on_bound=None, stop_event=None, out=sys.stdout):
    """Run the handshake and record until Ctrl+C, --duration-s or `stop_event`.  Returns the meta dict."""
    view_box = [None]                       # the window, when there is one

    def say(text):
        try:
            out.write(text + "\n")
            out.flush()
        except Exception:
            pass
        if view_box[0] is not None:
            view_box[0].note(text)

    try:
        sock = bind_udp(args.bind_ip, args.local_port)
    except OSError as exc:
        say("[RAW] cannot listen on %s:%d (%s).  Another program holds the port: close the other bridge "
            "or viewer, or give --local-port." % (args.bind_ip, args.local_port, exc))
        return None
    local_port = sock.getsockname()[1]
    if on_bound is not None:
        on_bound(local_port)
    link = Server(sock, args.server_ip, args.server_port, args.hello, args.hello_every_s, say)

    out_path = free_name(args.out)
    folder = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(folder, exist_ok=True)
    log = open(out_path, "wb", buffering=0)
    arrivals = open(out_path + ".arrivals.csv", "w", encoding="utf-8", buffering=1)
    arrivals.write("n,t_unix_s,t_since_start_s,bytes\n")
    meta_path = out_path + ".meta.json"
    meta = {"program": "udp_raw_logger.py", "log": os.path.abspath(out_path), "started_utc": utc_now(),
            "options": vars(args), "python": sys.version.split()[0], "finished_utc": None}

    def write_meta():
        try:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=1)
        except Exception as exc:
            say("[RAW] could not write %s: %s" % (meta_path, exc))

    write_meta()
```

</details>

5. The window is opened inside `try`. Any failure (no pygame, no screen) prints one line, and the
   recording goes on without it. Unless `--no-record-video` is given, the window is also recorded
   to `<out>.mp4` (or `--out-video`), and the video's path goes into the meta record at once.
6. The counters and clocks are set up. `time.monotonic()` never jumps when the system clock is
   adjusted, so it is used for every interval. The socket waits at most 0.2 s per receive, so the
   loop keeps running (status, deadline) when nothing arrives.
7. `view_status` builds the window's status panel: elapsed time, datagram count and rate, time
   since the last datagram, whether `hey` was seen, and the seven most frequent kinds.

<details>
<summary>Source: <code>record</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L260"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 260–309 (50 lines)</summary>

```python
say("[RAW] recording to %s" % os.path.abspath(out_path))
say("[RAW] listening on %s:%d; handshake '%s' to %s:%d; no command is ever sent; Ctrl+C stops"
    % (args.bind_ip, local_port, args.hello, args.server_ip, args.server_port))
if getattr(args, "render", False):
    try:
        import telemetry_view               # inside: optional, the log is written without a window too
        video = None
        if getattr(args, "record_video", False):
            video = args.out_video or out_path + ".mp4"
            meta["video"] = {"path": os.path.abspath(video)}
        view_box[0] = telemetry_view.open_view("Raw logger  " + os.path.basename(out_path), say,
                                               fps=getattr(args, "render_fps", 10.0),
                                               pose_map=getattr(args, "pose_map", "nov2026"),
                                               video_path=video, video_fps=getattr(args, "video_fps", 10.0))
    except Exception as exc:
        say("[VIEW] no display (%s: %s); recording continues without the window" % (type(exc).__name__, exc))

kinds = Kinds() if not args.no_summary else None
summary_errors = 0
n = 0
n_bytes = 0
hey_seen = False
t_start = time.monotonic()
t_first = None
t_last = None
t_status = t_start
t_table = t_start
deadline = t_start + args.duration_s if args.duration_s > 0 else None
sock.settimeout(0.2)
stopped_by = "ctrl+c"

def view_status():
    now_ = time.monotonic()
    lines = [os.path.basename(out_path), "elapsed %.0f s" % (now_ - t_start)]
    if t_first is None:
        lines.append(("waiting for the vessel (START sent %d x)" % link.hellos, (255, 200, 60)))
    else:
        span = (t_last - t_first) if t_last is not None else 0.0
        lines.append("datagrams %d  (%.1f/s)  %.0f kB" % (n, (n - 1) / span if n > 1 and span > 0 else 0.0,
                                                        n_bytes / 1e3))
        lines.append("last datagram %.1f s ago" % (now_ - t_last))
    lines.append("vessel answered hey: %s" % ("yes" if hey_seen else "no"))
    if kinds is not None and kinds.rows:
        lines.append("line kinds:")
        for kind, row in sorted(kinds.rows.items(), key=lambda kv: -kv[1]["count"])[:7]:
            rate = kinds.rate(row)
            lines.append("  %-20s %6d %s" % (kind[:20], row["count"], "" if rate is None else "%5.1f/s" % rate))
    lines.append(("no command is ever sent", (150, 156, 170)))
    lines.append(("Ctrl+C in the terminal stops", (150, 156, 170)))
    return lines
```

</details>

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

<details>
<summary>Source: <code>record</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L312"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 312–382 (71 lines)</summary>

```python
while True:
    now = time.monotonic()
    if stop_event is not None and stop_event.is_set():
        stopped_by = "stop event"
        break
    if deadline is not None and now >= deadline:
        stopped_by = "--duration-s"
        break
    if link.greet(now) and t_first is None and link.hellos > 1:
        say("[RAW] nothing received yet; handshake sent again (%d so far)" % link.hellos)
    try:
        data, sender = sock.recvfrom(65535)
        if not link.accepts(data, sender):
            data = None
    except socket.timeout:
        data = None
    except ConnectionResetError:        # Windows: an earlier datagram found no listener
        data = None
    except OSError as exc:
        say("[RAW] receive error (%s); still listening" % exc)
        data = None

    now = time.monotonic()
    if data is not None:
        # 1. On disk first, exactly as received.
        log.write(data if data.endswith(b"\n") else data + b"\n")
        n += 1
        n_bytes += len(data)
        arrivals.write("%d,%.6f,%.6f,%d\n" % (n, time.time(), now - t_start, len(data)))
        if t_first is None:
            t_first = now
            say("[RAW] first datagram after %.1f s" % (now - t_start))
        t_last = now
        # 2. Then, for the screen only, the line kinds.
        if kinds is not None:
            try:
                text = data.decode("utf-8", errors="replace")
                for line in text.splitlines() or [""]:
                    if not hey_seen and line.strip().lower() == "hey":
                        hey_seen = True
                        say("[RAW] the vessel answered: hey")
                    new = kinds.add(line, now)
                    if new is not None:
                        kind, row = new
                        say("[RAW] new line kind: %s  (decoder: %s)\n      %s"
                            % (kind, row["verdict"], row["example"][:200]))
            except Exception as exc:
                summary_errors += 1
                if summary_errors == 1:
                    say("[RAW] summary error (the recording continues): %r" % (exc,))
        # 3. Then the window, if any (SafeView: no error reaches this loop).
        if view_box[0] is not None:
            for line in data.decode("utf-8", errors="replace").splitlines():
                view_box[0].feed(line, now)
    if view_box[0] is not None:
        view_box[0].tick(view_status)

    if now - t_status >= args.status_s:
        t_status = now
        if t_first is None:
            say("[RAW] %5.1f s  waiting for the vessel: nothing received" % (now - t_start))
        else:
            span = (t_last - t_first) if t_last is not None else 0.0
            rate = (n - 1) / span if n > 1 and span > 0 else 0.0
            quiet = now - t_last
            say("[RAW] %5.1f s  datagrams %d (%.1f/s)  %.1f kB  last %.1f s ago%s"
                % (now - t_start, n, rate, n_bytes / 1e3, quiet,
                   "   NO DATA" if quiet > 2.0 else ""))
    if kinds is not None and args.table_s > 0 and now - t_table >= args.table_s and n:
        t_table = now
        say(kinds.table())
```

</details>

The `finally` block always runs, after Ctrl+C or an error. It closes the window (which finishes
the video, whose summary replaces the path in the meta record), the socket and both files,
completes the meta file (end time, reason for stopping, totals, the kinds) and prints
the final table.

<details>
<summary>Source: <code>record</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L383"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 383–404 (22 lines)</summary>

```python
except KeyboardInterrupt:
    stopped_by = "ctrl+c"
finally:
    if view_box[0] is not None:
        view_box[0].close()
        if view_box[0].video is not None:
            meta["video"] = view_box[0].video
        view_box[0] = None
    sock.close()
    log.close()
    arrivals.close()
    meta.update(finished_utc=utc_now(), stopped_by=stopped_by, datagrams=n, bytes=n_bytes,
                handshakes_sent=link.hellos, datagrams_ignored=link.ignored, relay=link.relay, vessel_answered_hey=hey_seen,
                seconds_to_first_datagram=None if t_first is None else t_first - t_start,
                seconds_recorded=time.monotonic() - t_start, summary_errors=summary_errors,
                line_kinds=kinds.as_dict() if kinds is not None else None)
    write_meta()
    if kinds is not None and n:
        say(kinds.table())
    say("[RAW] stopped (%s): %d datagrams, %.1f kB in %s" % (stopped_by, n, n_bytes / 1e3,
                                                            os.path.abspath(out_path)))
return meta
```

</details>

### 7.6 Checking a saved log

<a id="udp_raw_logger.check_file"></a>

#### `check_file()`

Count the kinds of lines in a saved log.

```python
check_file(path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `path` | the log file |

**Returns** the exit status, 0

**How it works**

Classifies every line of a saved file, with no network. A first pass finds the first stamp, so
that unstamped lines before it get a time. The second pass counts kinds, using the last stamp
seen for unstamped lines. It prints the table and one example per kind.

**Used by** [`main`](#udp_raw_logger.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L410"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 410–429 (20 lines)</summary>

```python
def check_file(path):
    kinds = Kinds()
    t = 0.0                                 # a line without a stamp takes the last stamp seen
    with open(path, "rb") as fh:            # (or the first one, before any)
        for raw in fh:
            tv = vessel_seconds(raw.decode("utf-8", errors="replace").strip())
            if tv is not None:
                t = tv
                break
    with open(path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            tv = vessel_seconds(line.strip())
            t = tv if tv is not None else t
            kinds.add(line, t)
    print("%s: %d lines" % (path, sum(r["count"] for r in kinds.rows.values())))
    print(kinds.table())
    for kind, row in kinds.rows.items():
        print("  %s: %s" % (kind, row["example"][:160]))
    return 0
```

</details>

### 7.7 Tests: `field_script_tests.py logger`

Thirteen sample lines and the verdict each must get. They cover every branch of `classify`,
including IMU formats that were considered before the vessel's real one was known.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L481"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 481–497 (17 lines)</summary>

```python
SAMPLE_LINES = [
    "hey",
    "[10:00:00.000000]-000.0,+000.1,-007.6",
    "[10:00:00.010000][" + ",".join(["%3d" % (100 + i % 50) for i in range(logger.LIDAR_RAW_BEAMS)]) + "]",
    "[10:00:00.020000][00123] IMU:0.012,-0.034,9.810,0.10,-0.20,0.30",
    "[10:00:00.030000][0.012,-0.034,9.810,0.10,-0.20,0.30]",
    "[10:00:00.040000][12,-3,981,1,2,3]",
    "[10:00:00.050000][00124] IMU:[0.012,-0.034]",
    "[10:00:00.060000]-000.0,+000.1,-007.6,+0.012,-0.034",
    "[10:00:00.070000][]",
    "IMU,0.012,-0.034,9.810",
    "[10:00:00.080000][01935] HDG:350.75",
    "[10:00:00.090000][01936] S1:1500 S2:1500 RC",
    "[10:00:00.095000]006685016,GYRO,+000.250000,+000.062500,-000.062500",
]
SAMPLE_VERDICTS = ["ignored", "read", "read", "ignored", "decoder error", "taken as a scan", "decoder error",
                   "ignored", "decoder error", "ignored", "read", "read", "read"]
```

</details>

<a id="field_script_tests.test_logger"></a>

#### `test_logger()`

udp_raw_logger.py: line formats, line kinds, and every datagram logged byte for byte.

```python
test_logger() -> int
```

**Returns** `int`

**How it works**

1. The copied patterns are compared with `log_parser`'s, when it can be imported.
2. Each sample line is classified and compared with its expected verdict.
3. A stand-in vessel thread answers the handshake and sends the samples, a binary datagram and a
   datagram holding two lines. The logger records into a temporary folder.
4. The log must equal the bytes sent exactly. The datagram count, the `hey` detection and the
   arrivals file must agree.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_script_tests.py#L500"><code>field_deployment/DYNAMIC/field_script_tests.py</code></a>, lines 500–578 (79 lines)</summary>

```python
def test_logger() -> int:
    """udp_raw_logger.py: line formats, line kinds, and every datagram logged byte for byte."""
    problems = []

    # 1. The copied formats against log_parser's.
    for name in ("_re_hdg", "_re_pose", "_re_rc", "_re_lidar", "_re_vessel"):
        if getattr(log_parser.BluefinStreamDecoder, name).pattern != getattr(logger, name[1:].upper()).pattern:
            problems.append("format %s differs from log_parser's" % name)

    # 2. The verdicts on the sample lines.
    for line, want in zip(SAMPLE_LINES, SAMPLE_VERDICTS):
        kind, got = logger.classify(line)
        if got != want:
            problems.append("classify(%r) -> %s, expected %s" % (line[:40], got, want))

    # 3. Loopback: a stand-in vessel answers the handshake and streams the samples, a binary
    #    datagram and a two-line datagram; the log must hold every byte sent.
    vessel = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    vessel.bind(("127.0.0.1", 0))
    vessel.settimeout(10.0)
    sent = []
    stop = threading.Event()

    def run_vessel():
        try:
            data, client = vessel.recvfrom(4096)
            if data.strip() != logger.HELLO.encode():
                problems.append("vessel got %r, not the handshake" % data)
            payloads = [(line + "\n").encode() for line in SAMPLE_LINES]
            payloads += [b"\x00\xff\xfe binary \x81\n", b"[10:00:00.100000][00125] IMU:1,2,3\n[10:00:00.100100]-000.0,+000.1,-007.6\n"]
            for p in payloads:
                vessel.sendto(p, client)
                sent.append(p)
                time.sleep(0.01)
            time.sleep(0.3)
        except Exception as exc:
            problems.append("vessel: %r" % (exc,))
        finally:
            stop.set()

    folder = tempfile.mkdtemp(prefix="udp_raw_logger_test_")
    args = argparse.Namespace(bind_ip="127.0.0.1", local_port=0, server_ip="127.0.0.1",
                              server_port=vessel.getsockname()[1], hello=logger.HELLO,
                              out=os.path.join(folder, "test.log"), hello_every_s=1.0, duration_s=15.0,
                              no_summary=False, status_s=60.0, table_s=0.0)
    thread = threading.Thread(target=run_vessel, daemon=True)
    thread.start()

    meta = logger.record(args, stop_event=stop, out=Quiet())
    thread.join(5.0)
    vessel.close()
    if meta is None:
        problems.append("the logger could not listen on a loopback port")
    else:
        with open(meta["log"], "rb") as fh:
            got = fh.read()
        if got != b"".join(sent):
            problems.append("the log differs from the bytes sent")
        if meta["datagrams"] != len(sent):
            problems.append("%d datagrams logged, %d sent" % (meta["datagrams"], len(sent)))
        if not meta["vessel_answered_hey"]:
            problems.append("the 'hey' answer was not noticed")
        with open(meta["log"] + ".arrivals.csv", encoding="utf-8") as fh:
            if len(fh.read().splitlines()) != len(sent) + 1:
                problems.append("arrivals.csv has the wrong number of rows")

    # 4. A port held by another program: refused with a message, no log.
    held = field_common.bind_udp("127.0.0.1", 0)
    args.local_port, args.out = held.getsockname()[1], os.path.join(folder, "port_held.log")
    if logger.record(args, out=Quiet()) is not None or os.path.exists(args.out):
        problems.append("a port held by another program was not refused")
    held.close()
    print("[TEST] files in %s" % folder)
    if problems:
        print("[TEST] FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("[TEST] PASSED: handshake, %d datagrams logged byte for byte (LiDAR, pose, IMU variants, "
          "binary, two lines in one datagram), line kinds as expected" % len(sent))
    return 0
```

</details>

### 7.8 Command line

**`build_parser` and `main`**

The link is the relay in CONFIG with local port 5001, or the server given in the command (`field_common.relay_link`, bridge document,
section 5.3).

Without `--out`, the log goes to `raw_logs/raw_<date>_<time>.log`. `--pose-map` affects only how
the window draws poses; the recording is raw either way.

<a id="udp_raw_logger.build_parser"></a>

#### `build_parser()`

The command-line options.

**Returns** the parser

**Used by** [`field_script_tests.test_switch`](#field_script_tests.test_switch), [`main`](#udp_raw_logger.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L433"><code>field_deployment/DYNAMIC/udp_raw_logger.py</code></a>, lines 433–463 (31 lines)</summary>

```python
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=5000)
    ap.add_argument("--server-ip", default="192.168.8.198", help="the vessel-control computer")
    ap.add_argument("--server-port", type=int, default=5050)
    ap.add_argument("--pose-source", choices=tuple(RELAY_PORTS), default=None,
                    help="the relay of this pose source on this computer, in place of --server-ip and --server-port (default: CONFIG)")
    ap.add_argument("--hello", default=HELLO, help="handshake text (default START, as in July)")
    ap.add_argument("--hello-every-s", type=float, default=2.0,
                    help="send the handshake again this often until the first datagram arrives; 0: once")
    ap.add_argument("--out", default=None,
                    help="log file (default raw_logs/raw_<date>_<time>.log); an existing name gets _2, _3, ...")
    ap.add_argument("--duration-s", type=float, default=0.0, help="stop after this long; 0: until Ctrl+C")
    ap.add_argument("--no-summary", action="store_true", help="no line kinds: record and status line only")
    ap.add_argument("--status-s", type=float, default=2.0, help="seconds between status lines")
    ap.add_argument("--table-s", type=float, default=10.0, help="seconds between line-kind tables; 0: at the end only")
    ap.add_argument("--no-render", dest="render", action="store_false",
                    help="no window: terminal only (the window is on by default)")
    ap.add_argument("--render-fps", type=float, default=10.0, help="window redraws per second")
    ap.add_argument("--no-record-video", dest="record_video", action="store_false",
                    help="do not record the window (it is recorded by default to <out>.mp4)")
    ap.add_argument("--out-video", default=None, help="MP4 file for the window (default <out>.mp4)")
    ap.add_argument("--video-fps", type=float, default=10.0, help="frames per second of the window video")
    ap.add_argument("--pose-map", choices=("nov2026", "july"), default="nov2026",
                    help="how the window reads a pose line [ts]A,B,C: nov2026 x=-B, y=A, heading=-C (the "
                         "vessel since November 2026); july x=B, y=-A, heading=-C (July and February logs). "
                         "The recording is raw either way")
    ap.add_argument("--check", metavar="LOG", default=None, help="print the line kinds of a saved log and exit")
    return ap
```

</details>

<a id="udp_raw_logger.main"></a>

#### `main()`

Record the vessel's telemetry, or check a saved log.

**Returns** the exit status, 0 for success

<sub>Source: [`field_deployment/DYNAMIC/udp_raw_logger.py`](../asv-lidar/field_deployment/DYNAMIC/udp_raw_logger.py#L466), lines 466–476</sub>

```python
def main():
    stop_on_signals()
    ap = build_parser()
    args = ap.parse_args()
    if args.check:
        return check_file(args.check)
    relay_link(ap, args, POSE_SOURCE, LOCAL_PORT)
    if args.out is None:
        args.out = os.path.join("raw_logs", time.strftime("raw_%Y%m%d_%H%M%S.log"))
    meta = record(args)
    return 0 if meta is not None else 2
```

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

- The pose and LiDAR patterns are copies of the decoder's. The LiDAR pattern here accepts only
  digits, commas and spaces, because the window draws only real scans.
- `POSE_MAPS` and `read_pose` decode a pose line in the chosen layout (section 3.3).
- `LOA, BEAM = 1.725, 0.50` are the hull's length overall and breadth in metres, used to draw it.
- `TRAIL_MAX` caps the stored track at 50,000 points.
- The colours are (red, green, blue) triples.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L44"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 44–68 (25 lines)</summary>

```python
RE_POSE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$")
RE_LIDAR = re.compile(r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]\[(?P<body>[\d,\s]*)\]\s*$")
LIDAR_UNIT_M = 0.1
POSE_MAPS = {
    "nov2026": lambda a, b, c: (-b, a, -c),
    "july": lambda a, b, c: (b, -a, -c),
}


def read_pose(line, pose_map="nov2026"):
    """(x, y, heading_deg) from a pose line under the given layout, or None."""
    m = RE_POSE.match(line.strip())
    if m is None:
        return None
    return POSE_MAPS[pose_map](float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
LIDAR_BEAMS = 720
LOA, BEAM = 1.725, 0.50
TRAIL_MAX = 50000

BG, PANEL, INK, DIM = (18, 20, 26), (28, 31, 40), (232, 234, 240), (150, 156, 170)
GRID, GRID_TXT = (40, 44, 55), (110, 116, 130)
TRAIL, HULL, SCAN = (90, 160, 255), (255, 255, 255), (235, 220, 110)
FENCE, MARGIN, WARN, ALERT = (220, 90, 90), (150, 80, 80), (255, 200, 60), (255, 90, 90)
```

</details>

### 8.3 The window: `TelemetryView`

<a id="telemetry_view.TelemetryView.__init__"></a>

#### `TelemetryView.__init__()`

Set up the window's content.

```python
TelemetryView.__init__(pg, screen, title, fps, fence, fence_margin_m, pose_map='nov2026')
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `pg` |  | the `pygame` module |
| `screen` |  | the window |
| `title` |  | title of the window |
| `fps` |  | frames per second |
| `fence` |  | the allowed area (xmin, xmax, ymin, ymax) [m], or None |
| `fence_margin_m` |  | distance to the fence that already counts as outside [m] |
| `pose_map` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |

**How it works**

Stores the pygame module, the screen and the settings. `period` is the minimum time between two
redraws. The track is a `deque` with a maximum length: appending beyond it drops the oldest
point. `bounds` is the visible area, which only grows (section 8.3, `_view`).

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L162"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 162–182 (21 lines)</summary>

```python
def __init__(self, pg, screen, title, fps, fence, fence_margin_m, pose_map="nov2026"):
    self.pg, self.screen, self.title = pg, screen, title
    self.pose_map = pose_map
    self.period = 1.0 / max(1.0, float(fps))
    self.fence = fence                    # (xmin, xmax, ymin, ymax) in the pose frame, or None
    self.margin = float(fence_margin_m or 0.0)
    self.font = pg.font.SysFont("dejavusansmono,liberationmono,monospace", 15)
    self.small = pg.font.SysFont("dejavusansmono,liberationmono,monospace", 12)
    self.big = pg.font.SysFont("dejavusans,liberationsans,sans", 19, bold=True)
    self.trail = collections.deque(maxlen=TRAIL_MAX)
    self.pose = None                      # (x, y, heading_deg)
    self.scan = []                        # [(bearing_deg_from_bow, range_m)]
    self.messages = collections.deque(maxlen=8)
    self.t_next = 0.0
    self.t_last_line = None
    self.bounds = None                    # expand-only view box (xmin, xmax, ymin, ymax)
    self.closed = False
    self.frames = 0
    self.recorder = None                  # VideoRecorder while the window is being recorded
    self.video = None                     # the recorder's summary once the window has closed
    self.say = None                       # set by open_view: where the video messages go
```

</details>

<a id="telemetry_view.TelemetryView.open"></a>

#### `TelemetryView.open()`

Open the window.

```python
TelemetryView.open(
    title, fps=10.0, fence=None, fence_margin_m=0.0, size=(1180, 720), pose_map='nov2026')
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `title` |  | title of the window |
| `fps` | `10.0` | frames per second |
| `fence` | `None` | the allowed area (xmin, xmax, ymin, ymax) [m], or None |
| `fence_margin_m` | `0.0` | distance to the fence that already counts as outside [m] |
| `size` | `(1180, 720)` | width and height of the window [pixels] |
| `pose_map` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |

**Returns** the view and None, or None and the reason it cannot be opened

**How it works**

Opens pygame and a window, and returns `(view, None)`, or `(None, reason)` on any failure. pygame
is imported here, so a tool without pygame still imports this module.

**Used by** `log_replay_view.main`, [`p3_parity_replay.recorded_trace`](field_bench_tools.md#p3_parity_replay.recorded_trace), [`ros2_relay.run_bag`](#ros2_relay.run_bag), [`open_view`](#telemetry_view.open_view)

<sub>Source: [`field_deployment/DYNAMIC/telemetry_view.py`](../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L184), lines 184–195</sub>

```python
@classmethod
def open(cls, title, fps=10.0, fence=None, fence_margin_m=0.0, size=(1180, 720), pose_map="nov2026"):
    try:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame                     # inside: optional, the tool goes on without a window
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode(size)
        pygame.display.set_caption(title)
        return cls(pygame, screen, title, fps, fence, fence_margin_m, pose_map), None
    except Exception as exc:              # no pygame, no screen (SSH, no DISPLAY), any other failure
        return None, "%s: %s" % (type(exc).__name__, exc)
```

<a id="telemetry_view.TelemetryView.note"></a>

#### `TelemetryView.note()`

Show a console message in the window.

```python
TelemetryView.note(text)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `text` | the message |

**How it works**

Keeps the last eight console messages that start with `[`, such as `[RAW] ...`. Tables and
continuation lines stay in the terminal only.

<sub>Source: [`field_deployment/DYNAMIC/telemetry_view.py`](../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L198), lines 198–201</sub>

```python
def note(self, text):
    for line in str(text).splitlines():          # tables and continuation lines stay in the terminal
        if line.startswith("["):
            self.messages.append(line.strip()[:110])
```

<a id="telemetry_view.TelemetryView.feed"></a>

#### `TelemetryView.feed()`

Take one telemetry line for the drawing.

```python
TelemetryView.feed(line, now=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `line` |  | one line of text |
| `now` | `None` | time of the call on the computer's monotonic clock [s] |

**How it works**

- Any stamped line marks the time of the last telemetry, used for the `NO TELEMETRY` banner.
- A pose line updates the current pose. It is added to the track only when it has moved more than
  1 cm (0.01² = 10⁻⁴ m²), so a vessel at rest does not fill the track with copies.
- A LiDAR line of exactly 720 values is reversed (section 4.8) and stored as
  (bearing from the bow, range in metres) for each beam with a return.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L203"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 203–222 (20 lines)</summary>

```python
def feed(self, line, now=None):
    s = line.strip()
    if not s:
        return
    if s.startswith("["):
        self.t_last_line = time.monotonic() if now is None else now
    m = RE_POSE.match(s)
    if m:
        x, y, h = POSE_MAPS[self.pose_map](float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
        self.pose = (x, y, h)
        if not self.trail or (x - self.trail[-1][0]) ** 2 + (y - self.trail[-1][1]) ** 2 > 1e-4:
            self.trail.append((x, y))
        return
    m = RE_LIDAR.match(s)
    if m:
        vals = [int(v) for v in m.group("body").replace(" ", "").split(",") if v]
        if len(vals) == LIDAR_BEAMS:
            vals.reverse()
            step = 360.0 / LIDAR_BEAMS
            self.scan = [(i * step, v * LIDAR_UNIT_M) for i, v in enumerate(vals) if v > 0]
```

</details>

<a id="telemetry_view.TelemetryView.tick"></a>

#### `TelemetryView.tick()`

Draw if a frame is due.

```python
TelemetryView.tick(status_lines, banner=None, force=False)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `status_lines` |  | the text of the left panel, or a function that returns it |
| `banner` | `None` | text and colour of the banner, or None |
| `force` | `False` | draw even if no frame is due |

**How it works**

Draws only when a frame is due (rate limit), unless `force` is set. Every call also handles the
window's events, so a click on the close box takes effect. The status lines may be a list or a
function that builds one, so the tool's status is computed only when a frame is actually drawn.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L225"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 225–241 (17 lines)</summary>

```python
def tick(self, status_lines, banner=None, force=False):
    """Draw if a frame is due.  `status_lines` is a list, or a function returning one."""
    if self.closed:
        return
    now = time.monotonic()
    if not force and now < self.t_next:
        return
    self.t_next = now + self.period
    for event in self.pg.event.get():
        if event.type == self.pg.QUIT:
            self.close()
            return
    lines = status_lines() if callable(status_lines) else status_lines
    if banner is None and self.t_last_line is not None and now - self.t_last_line > 1.5:
        banner = ("NO TELEMETRY FOR %.1f s" % (now - self.t_last_line), WARN)
    self._draw(lines, banner)
    self.frames += 1
```

</details>

<a id="telemetry_view.TelemetryView._view"></a>

#### `TelemetryView._view()`

Choose the area shown and the scale.

```python
TelemetryView._view(rect)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rect` | the part of the window for the map |

**Returns** the function from metres to pixels, the scale [pixels/m] and the area shown

**How it works**

Chooses the visible area and returns a world-to-screen conversion:

1. The area must contain the track, a 5 m square around the current pose and the fence, plus a
   1 m border.
2. It only ever grows, so the map does not jump as the vessel moves.
3. One scale for both axes keeps the shapes undistorted; it is the larger scale that still fits.
4. `w2s` maps a world point (x, y) to pixels. Screen y grows downwards, so world y is subtracted.

**Used by** [`TelemetryView._draw`](#telemetry_view.TelemetryView._draw)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L243"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 243–263 (21 lines)</summary>

```python
def _view(self, rect):
    pts = list(self.trail)
    if self.pose is not None:
        x, y, _ = self.pose
        pts += [(x - 5.0, y - 5.0), (x + 5.0, y + 5.0)]
    if self.fence is not None:
        pts += [(self.fence[0], self.fence[2]), (self.fence[1], self.fence[3])]
    if not pts:
        pts = [(-5.0, -5.0), (5.0, 5.0)]
    b = (min(p[0] for p in pts) - 1.0, max(p[0] for p in pts) + 1.0,
         min(p[1] for p in pts) - 1.0, max(p[1] for p in pts) + 1.0)
    if self.bounds is not None:                      # expand only, so the map does not jitter
        b = (min(b[0], self.bounds[0]), max(b[1], self.bounds[1]),
             min(b[2], self.bounds[2]), max(b[3], self.bounds[3]))
    self.bounds = b
    scale = min(rect.width / (b[1] - b[0]), rect.height / (b[3] - b[2]))
    cx, cy = (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0

    def w2s(p):
        return (int(rect.centerx + (p[0] - cx) * scale), int(rect.centery - (p[1] - cy) * scale))
    return w2s, scale, b
```

</details>

<a id="telemetry_view.TelemetryView._draw"></a>

#### `TelemetryView._draw()`

Draw one frame.

```python
TelemetryView._draw(lines, banner)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `lines` | the text of the left panel |
| `banner` | text and colour of the banner, or None |

**How it works**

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

**Used by** [`TelemetryView.tick`](#telemetry_view.TelemetryView.tick)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L265"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 265–338 (74 lines)</summary>

```python
def _draw(self, lines, banner):
    pg, scr = self.pg, self.screen
    W, H = scr.get_size()
    scr.fill(BG)
    panel = pg.Rect(0, 0, 450, H)
    pg.draw.rect(scr, PANEL, panel)
    y = 12
    scr.blit(self.big.render(self.title, True, INK), (14, y))
    y += 34
    if banner is not None:
        scr.blit(self.big.render(banner[0], True, banner[1]), (14, y))
        y += 30
    for s in lines:
        colour = INK
        if isinstance(s, tuple):
            s, colour = s
        scr.blit(self.font.render(str(s)[:52], True, colour), (14, y))
        y += 21
    y = max(y + 10, H - 22 - 18 * len(self.messages))
    if self.messages:
        scr.blit(self.small.render("console:", True, DIM), (14, y - 18))
    for s in self.messages:
        scr.blit(self.small.render(s[:68], True, DIM), (14, y))
        y += 18

    rect = pg.Rect(panel.right + 20, 20, W - panel.right - 40, H - 50)
    w2s, scale, b = self._view(rect)
    step = 1.0 if (b[1] - b[0]) < 30 else 5.0
    gx = math.floor(b[0] / step) * step
    while gx <= b[1]:
        p0, p1 = w2s((gx, b[2])), w2s((gx, b[3]))
        pg.draw.line(scr, GRID, p0, p1, 1)
        if abs(gx / 5.0 - round(gx / 5.0)) < 1e-6:
            scr.blit(self.small.render("%g" % gx, True, GRID_TXT), (p0[0] - 6, rect.bottom + 4))
        gx += step
    gy = math.floor(b[2] / step) * step
    while gy <= b[3]:
        p0, p1 = w2s((b[0], gy)), w2s((b[1], gy))
        pg.draw.line(scr, GRID, p0, p1, 1)
        if abs(gy / 5.0 - round(gy / 5.0)) < 1e-6:
            scr.blit(self.small.render("%g" % gy, True, GRID_TXT), (rect.left - 30, p0[1] - 7))
        gy += step
    scr.blit(self.small.render("pose frame, m (x right, y up), layout %s" % self.pose_map, True, GRID_TXT),
             (rect.left, rect.bottom + 20))

    if self.fence is not None:
        x0, x1, y0, y1 = self.fence
        pg.draw.rect(scr, FENCE, pg.Rect(w2s((x0, y1)), (int((x1 - x0) * scale), int((y1 - y0) * scale))), 2)
        m = self.margin
        if m > 0 and x1 - x0 > 2 * m and y1 - y0 > 2 * m:
            pg.draw.rect(scr, MARGIN, pg.Rect(w2s((x0 + m, y1 - m)),
                                              (int((x1 - x0 - 2 * m) * scale), int((y1 - y0 - 2 * m) * scale))), 1)
    if len(self.trail) > 1:
        pg.draw.lines(scr, TRAIL, False, [w2s(p) for p in self.trail], 2)
    if self.pose is not None:
        x, y, h = self.pose
        for bearing, r in self.scan:
            a = math.radians(h + bearing)
            q = w2s((x + r * math.sin(a), y + r * math.cos(a)))
            if rect.collidepoint(q):
                scr.set_at(q, SCAN)
        hr = math.radians(h)
        fwd, side = (math.sin(hr), math.cos(hr)), (math.cos(hr), -math.sin(hr))
        hull = []
        for a_, s_ in ((-0.5 * LOA, -0.5 * BEAM), (0.32 * LOA, -0.5 * BEAM), (0.5 * LOA, 0.0),
                       (0.32 * LOA, 0.5 * BEAM), (-0.5 * LOA, 0.5 * BEAM)):
            hull.append(w2s((x + a_ * fwd[0] + s_ * side[0], y + a_ * fwd[1] + s_ * side[1])))
        pg.draw.polygon(scr, HULL, hull, 2)
        pg.draw.circle(scr, HULL, w2s((x, y)), 3)
    else:
        scr.blit(self.font.render("waiting for a pose line", True, DIM), (rect.left + 10, rect.top + 10))
    pg.display.flip()
    if self.recorder is not None:
        self.recorder.offer(pg, scr)
```

</details>

<a id="telemetry_view.TelemetryView.start_video"></a>

#### `TelemetryView.start_video()`

Record the window to `path` from now until it closes; None, or the reason it cannot.

```python
TelemetryView.start_video(path, fps=10.0)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `path` |  | the video file (MP4) |
| `fps` | `10.0` | frames per second |

**Returns** None, or the reason

**How it works**

Starts the recorder, or returns why it cannot (no OpenCV or numpy, a file that cannot be
written); the window then runs unrecorded.

**Used by** `log_replay_view.main`, [`open_view`](#telemetry_view.open_view)

<sub>Source: [`field_deployment/DYNAMIC/telemetry_view.py`](../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L340), lines 340–347</sub>

```python
def start_video(self, path, fps=10.0):
    """Record the window to `path` from now until it closes; None, or the reason it cannot."""
    try:
        self.recorder = VideoRecorder(path, fps, self.screen.get_size())
        return None
    except Exception as exc:              # no opencv/numpy, a path that cannot be written, ...
        self.recorder = None
        return "%s: %s" % (type(exc).__name__, exc)
```

<a id="telemetry_view.TelemetryView.close"></a>

#### `TelemetryView.close()`

Finish the video and close the window.

**How it works**

Closing the window finishes the video first and keeps its summary in `video`, then prints where
it was saved. Whether the owner closed the window or the tool ended, the video ends there.

**Used by** [`TelemetryView.tick`](#telemetry_view.TelemetryView.tick)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L349"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 349–369 (21 lines)</summary>

```python
def close(self):
    if not self.closed:
        self.closed = True
        if self.recorder is not None:
            recorder, self.recorder = self.recorder, None
            try:
                self.video = recorder.close()
            except Exception as exc:
                self.video = {"path": os.path.abspath(recorder.path), "error": "%s: %s" % (type(exc).__name__, exc)}
            if self.say is not None:
                v = self.video
                if "frames" in v:
                    self.say("[VIDEO] saved %s: %.0f s, %d frames at %g fps%s" % (
                        v["path"], v["video_s"], v["frames"], v["fps"],
                        "" if "error" not in v else " (writer stopped early: %s)" % v["error"]))
                else:
                    self.say("[VIDEO] %s not finished: %s" % (v["path"], v["error"]))
        try:
            self.pg.display.quit()
        except Exception:
            pass
```

</details>

### 8.4 The window's video: `VideoRecorder`

<a id="telemetry_view.VideoRecorder"></a>

#### `class VideoRecorder`

The window to MP4 (OpenCV, mp4v) on the wall clock, so the video plays in real time.

```python
class VideoRecorder(path, fps, size)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `path` | the video file (MP4) |
| `fps` | frames per second |
| `size` | width and height of the window [pixels] |

**How it works**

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

**Used by** [`TelemetryView.start_video`](#telemetry_view.TelemetryView.start_video)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L71"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 71–156 (86 lines)</summary>

```python
class VideoRecorder:
    """The window to MP4 (OpenCV, mp4v) on the wall clock, so the video plays in real time.

    The window is copied after each redraw (at most once per 1/fps, as raw RGB bytes: about 5 ms
    for 1180 x 720, against about 25 ms for `surfarray.array3d`); the colour conversion and the
    encoding run in a writer thread, so recording never delays the tool.  A redraw that comes late
    (the tool waited on its socket) is written as many times as the frames it covers, and the last
    picture is held until the window closes, so the video lasts as long as the window was open.
    When the writer falls behind, the newest copy is dropped and counted rather than queued
    without bound.  Needs numpy and opencv-python; without them the window runs unrecorded.
    """

    MAX_REPEAT_S = 600.0                      # one late redraw never fills more than this

    def __init__(self, path, fps, size):
        import cv2                            # inside, with numpy: optional, the window also runs unrecorded
        import numpy
        self.cv2, self.np = cv2, numpy
        self.path, self.fps = path, float(fps)
        self.period = 1.0 / self.fps
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (int(size[0]), int(size[1])))
        if not self.writer.isOpened():
            raise RuntimeError("cv2.VideoWriter could not open %s" % path)
        self.size = (int(size[0]), int(size[1]))
        self.tobytes = None                   # pygame.image.tobytes (tostring before pygame 2.1.3)
        self.frames = self.redraws = self.dropped = 0
        self.t_first = self.t_next = None
        self.error = None
        self.queue = queue.Queue(maxsize=max(2, int(2 * self.fps)))
        self.thread = threading.Thread(target=self._write, name="video-writer", daemon=True)
        self.thread.start()

    def offer(self, pg, surface):
        if self.error is not None:
            return
        if self.tobytes is None:
            self.tobytes = getattr(pg.image, "tobytes", None) or pg.image.tostring
        now = time.monotonic()
        if self.t_next is not None and now < self.t_next:
            return
        self.t_next = now + self.period
        try:
            self.queue.put_nowait((self.tobytes(surface, "RGB"), now))    # a copy, rows of RGB, ~5 ms
        except queue.Full:
            self.dropped += 1

    def _write(self):
        last = None
        while True:
            item = self.queue.get()
            if item is None:
                return
            frame, t = item
            try:
                if self.t_first is None:
                    self.t_first = t
                due = int((t - self.t_first) * self.fps) + 1          # frames the video should hold by t
                repeat = min(due - self.frames, int(self.MAX_REPEAT_S * self.fps))
                if frame is not None:
                    rgb = self.np.frombuffer(frame, self.np.uint8).reshape(self.size[1], self.size[0], 3)
                    last = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
                    self.redraws += 1
                    repeat = max(repeat, 1)
                for _ in range(repeat if last is not None else 0):
                    self.writer.write(last)
                    self.frames += 1
            except Exception as exc:                                   # stop recording, never the tool
                self.error = "%s: %s" % (type(exc).__name__, exc)
                return

    def close(self):
        """Hold the last picture to now, finish the file; a summary dict."""
        try:
            self.queue.put((None, time.monotonic()), timeout=5.0)
            self.queue.put(None, timeout=5.0)
        except queue.Full:
            pass
        self.thread.join(timeout=60.0)
        self.writer.release()
        out = {"path": os.path.abspath(self.path), "fps": self.fps, "frames": self.frames,
               "redraws": self.redraws, "dropped": self.dropped, "video_s": round(self.frames / self.fps, 2)}
        if self.error is not None:
            out["error"] = self.error
        return out
```

</details>

### 8.5 Protecting the tool: `SafeView` and `open_view`

<a id="telemetry_view.SafeView"></a>

#### `class SafeView`

Wraps a TelemetryView so that no drawing error can reach the tool: the first error closes the window with one message; feed/tick/note/close are then no-ops.

```python
class SafeView(view, say)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `view` | the window (`TelemetryView`) |
| `say` | function that prints a message |

**How it works**

A wrapper with the same methods. Every call goes through `_guard`, which runs the real method
inside `try`:

- if the window was closed by its owner, the wrapper keeps the video's summary, switches off and
  says the log continues;
- if anything raises, the window is closed and switched off first (so the message cannot raise
  again), then one message is printed.

After either, every method does nothing. A drawing problem therefore never reaches the recording
loop.

**Used by** [`open_view`](#telemetry_view.open_view)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L372"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 372–418 (47 lines)</summary>

```python
class SafeView:
    """Wraps a TelemetryView so that no drawing error can reach the tool: the first error closes the
    window with one message; feed/tick/note/close are then no-ops."""

    def __init__(self, view, say):
        self.view, self.say = view, say
        self.video = None                     # the recorder's summary once the window has closed

    def _guard(self, fn, *a, **k):
        if self.view is None:
            return
        try:
            fn(*a, **k)
            if self.view is not None and self.view.closed:
                self.video = self.view.video
                self.view = None
                self.say("[VIEW] window closed; the log continues (Ctrl+C in the terminal stops)")
        except Exception as exc:
            view, self.view = self.view, None          # off first, so the message below cannot re-enter
            try:
                view.close()
            except Exception:
                pass
            self.video = view.video
            self.say("[VIEW] display stopped after an error, recording continues: %s: %s" % (type(exc).__name__, exc))

    def feed(self, line, now=None):
        self._guard(lambda: self.view.feed(line, now))

    def note(self, text):
        self._guard(lambda: self.view.note(text))

    def tick(self, status_lines, banner=None, force=False):
        self._guard(lambda: self.view.tick(status_lines, banner, force))

    def close(self):
        if self.view is not None:
            view, self.view = self.view, None          # off first: the video message must not re-enter
            try:
                view.close()
            except Exception:
                pass
            self.video = view.video

    @property
    def frames(self):
        return 0 if self.view is None else self.view.frames
```

</details>

<a id="telemetry_view.open_view"></a>

#### `open_view()`

A SafeView, or None with the reason printed once.

```python
open_view(
    title, say, fps=10.0, fence=None, fence_margin_m=0.0, pose_map='nov2026',
    size=(1180, 720), video_path=None, video_fps=10.0)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `title` |  | title of the window |
| `say` |  | function that prints a message |
| `fps` | `10.0` | frames per second |
| `fence` | `None` | the allowed area (xmin, xmax, ymin, ymax) [m], or None |
| `fence_margin_m` | `0.0` | distance to the fence that already counts as outside [m] |
| `pose_map` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |
| `size` | `(1180, 720)` | width and height of the window [pixels] |
| `video_path` | `None` | the video file (MP4), or None |
| `video_fps` | `10.0` | frames per second of the video |

**Returns** the window, or None

**How it works**

The function the tools call. It returns a `SafeView`, or `None` after printing why no window
could be opened. With `video_path`, it also starts the recorder and prints where the video goes,
or why it does not. `SafeView.close` detaches the window before closing it, so the closing
message cannot re-enter the wrapper.

**Used by** `udp_manoeuvre.Runner.run`, `udp_raw_logger.record`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/telemetry_view.py#L421"><code>field_deployment/DYNAMIC/telemetry_view.py</code></a>, lines 421–438 (18 lines)</summary>

```python
def open_view(title, say, fps=10.0, fence=None, fence_margin_m=0.0, pose_map="nov2026", size=(1180, 720),
              video_path=None, video_fps=10.0):
    """A SafeView, or None with the reason printed once.  With `video_path`, the window is also
    recorded to that MP4 until it closes; if it cannot be, the window runs unrecorded."""
    view, why = TelemetryView.open(title, fps=fps, fence=fence, fence_margin_m=fence_margin_m, size=size,
                                   pose_map=pose_map)
    if view is None:
        say("[VIEW] no display (%s); recording continues without the window" % why)
        return None
    say("[VIEW] display open (closing the window does not stop the recording)")
    if video_path:
        why = view.start_video(video_path, video_fps)
        if why is None:
            view.say = say
            say("[VIDEO] recording the window to %s at %g fps" % (os.path.abspath(video_path), video_fps))
        else:
            say("[VIDEO] window not recorded (%s); the log is unaffected" % why)
    return SafeView(view, say)
```

</details>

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

- `stamp` reads a line's time in seconds of the day.
- `kind` names a line for the panel's counts: pose, LiDAR, the vessel's labels (GYRO, …), `hey`,
  or the first four characters of a comment line such as `#CMD`.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_replay_view.py#L33"><code>field_deployment/DYNAMIC/log_replay_view.py</code></a>, lines 33–56 (24 lines)</summary>

```python
import telemetry_view as tv

RE_STAMP = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2}\.\d+)\]")


def stamp(line):
    m = RE_STAMP.match(line)
    return None if m is None else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def kind(line):
    s = line.strip()
    if tv.RE_POSE.match(s):
        return "pose"
    if tv.RE_LIDAR.match(s):
        return "LiDAR"
    m = re.match(r"^\[[\d:.]+\]\d+,([A-Z]+),", s)
    if m:
        return m.group(1)                       # GYRO, ACCEL, QUAT, SRVO (vessel logs)
    if s.lower() == "hey":
        return "hey"
    if s.startswith("#"):
        return s[:4]                            # #CMD, #MAN (manoeuvre logs)
    return "other"
```

</details>

<a id="log_replay_view.load"></a>

#### `load()`

(stamp, line) for every stamped line, in stamp order (vessel logs are not strictly ordered).

```python
load(path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `path` | the log file |

**Returns** the lines with their time stamps [s]

**How it works**

Reads every stamped line. A stamp more than 12 hours earlier than the previous one is taken as
a pass through midnight and moved forward a day. The rows are then sorted by time: the vessel's
own logs are not strictly in time order, because several threads write them.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/log_replay_view.py#L59"><code>field_deployment/DYNAMIC/log_replay_view.py</code></a>, lines 59–73 (15 lines)</summary>

```python
def load(path):
    """(stamp, line) for every stamped line, in stamp order (vessel logs are not strictly ordered)."""
    rows, last = [], None
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            t = stamp(line)
            if t is None:
                continue
            if last is not None and t < last - 43200:          # past midnight
                t += 86400
            rows.append((t, line))
            last = t
    rows.sort(key=lambda r: r[0])
    return rows
```

</details>

1. The options are read, the log is loaded and the rows are cut to `--start-s`/`--end-s`.
2. The window is opened directly (no `SafeView`: the replay *is* the window, so without one the
   program stops). `--save-video FILE` records it, in real time, from here until it closes. It
   is off by default, unlike the live tools, because the log itself can be replayed at any time;
   a pause is recorded as a still picture, and at `--rate 2` the video runs at twice the log's
   pace.
3. The whole track is collected in advance for `--full-track`.
4. `status` builds the panel: log time, rate, current pose, and the counts of each kind.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_replay_view.py#L76"><code>field_deployment/DYNAMIC/log_replay_view.py</code></a>, lines 76–134 (59 lines)</summary>

```python
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("log")
    ap.add_argument("--rate", type=float, default=1.0, help="replay speed; 0: as fast as the window draws")
    ap.add_argument("--pose-map", choices=("nov2026", "july"), default="nov2026")
    ap.add_argument("--start-s", type=float, default=0.0, help="start this far into the log")
    ap.add_argument("--end-s", type=float, default=0.0, help="stop this far into the log; 0: the end")
    ap.add_argument("--full-track", action="store_true",
                    help="at the end, draw the whole trajectory fitted to the window and keep it open")
    ap.add_argument("--fence", default=None, metavar="XMIN,XMAX,YMIN,YMAX",
                    help="draw this fence (pose frame of --pose-map); write it with '='")
    ap.add_argument("--fence-margin-m", type=float, default=1.5)
    ap.add_argument("--render-fps", type=float, default=20.0)
    ap.add_argument("--save-png", default=None, help="save the final view to this PNG")
    ap.add_argument("--save-video", default=None, metavar="MP4",
                    help="record the window to this MP4, in real time from start to close (off by default: "
                         "the log itself replays at any time)")
    ap.add_argument("--video-fps", type=float, default=10.0, help="frames per second for --save-video")
    ap.add_argument("--exit-at-end", action="store_true", help="end the program when the log ends")
    args = ap.parse_args()

    rows = load(args.log)
    if not rows:
        sys.exit("no stamped line in %s" % args.log)
    t0 = rows[0][0]
    rows = [r for r in rows if r[0] - t0 >= args.start_s and (args.end_s <= 0 or r[0] - t0 <= args.end_s)]
    fence = tuple(float(v) for v in args.fence.split(",")) if args.fence else None
    view, why = tv.TelemetryView.open("Replay  " + os.path.basename(args.log), fps=args.render_fps,
                                      fence=fence, fence_margin_m=args.fence_margin_m, pose_map=args.pose_map)
    if view is None:
        sys.exit("no display: %s" % why)
    if args.save_video:
        why = view.start_video(args.save_video, args.video_fps)
        if why is None:
            view.say = print
            print("[VIDEO] recording the window to %s at %g fps" % (os.path.abspath(args.save_video), args.video_fps))
        else:
            print("[VIDEO] window not recorded: %s" % why)
    pg = view.pg
    counts, last_pose = {}, None
    track = []                                  # the whole trajectory, for --full-track
    for t, line in rows:
        p = tv.read_pose(line, args.pose_map)
        if p is not None:
            track.append(p[:2])
    duration = rows[-1][0] - rows[0][0]
    print("[REPLAY] %s: %d stamped lines, %.1f s, pose layout %s" % (args.log, len(rows), duration, args.pose_map))

    def status(t_now):
        lines = [os.path.basename(args.log), "log time %.1f / %.1f s   rate %s" % (t_now - rows[0][0], duration,
                                                                                    args.rate or "max")]
        if last_pose is not None:
            lines.append("pose x %+.1f  y %+.1f  heading %.1f" % (last_pose[0], last_pose[1], last_pose[2] % 360))
        lines.append("line kinds:")
        for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:8]:
            lines.append("  %-10s %7d" % (k, n))
        lines.append(("Space pauses, Esc quits", (150, 156, 170)))
        return lines
```

</details>

**Playback loop.**

- Space pauses. On resume, the clock is reset so that playback continues where it stopped.
- The log time "due now" is `log0 + (now − wall0) × rate`. With `--rate 0` everything is due at
  once.
- Lines up to that time are fed to the window, in batches of at most 20 ms, so the window keeps
  responding.
- The last-telemetry time is kept current, so the `NO TELEMETRY` banner never appears in a replay.
- When ahead of the log, the loop sleeps briefly (at most 10 ms).

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_replay_view.py#L136"><code>field_deployment/DYNAMIC/log_replay_view.py</code></a>, lines 136–167 (32 lines)</summary>

```python
wall0, paused, quit_ = time.monotonic(), False, False
log0 = rows[0][0]
i = 0
while i < len(rows) and not quit_:
    for event in pg.event.get():
        if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
            quit_ = True
        elif event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
            paused = not paused
            if not paused:                  # resume the clock where it stopped
                wall0 = time.monotonic() - (rows[i][0] - log0) / args.rate if args.rate > 0 else wall0
    if paused:
        view.tick(status(rows[i][0]), ("PAUSED", (255, 200, 60)), force=True)
        time.sleep(0.05)
        continue
    now = time.monotonic()
    due = rows[-1][0] if args.rate <= 0 else log0 + (now - wall0) * args.rate
    batch_end = time.monotonic() + 0.02
    while i < len(rows) and rows[i][0] <= due and time.monotonic() < batch_end:
        t, line = rows[i]
        k = kind(line)
        counts[k] = counts.get(k, 0) + 1
        view.feed(line, now=now)
        if k == "pose":
            last_pose = view.pose
        i += 1
    view.t_last_line = time.monotonic()     # replay: no NO TELEMETRY banner
    view.tick(status(rows[min(i, len(rows) - 1)][0]))
    if args.rate > 0 and i < len(rows) and rows[i][0] > due:
        time.sleep(min(0.01, rows[i][0] - due))
    if view.closed:
        quit_ = True
```

</details>

At the end of the log:

- with `--full-track`, the stored track is replaced by the whole trajectory and the view is
  refitted to it;
- `--save-png` saves the final frame;
- without `--exit-at-end`, the window stays open until closed;
- the counts of each kind are printed.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/log_replay_view.py#L169"><code>field_deployment/DYNAMIC/log_replay_view.py</code></a>, lines 169–187 (19 lines)</summary>

```python
if not view.closed:
    if args.full_track and track:
        view.trail.clear()
        view.trail.extend(track)
        view.bounds = None                  # fit the view to the whole trajectory
        banner = ("END OF LOG: full trajectory (%d poses)" % len(track), (120, 230, 140))
    else:
        banner = ("END OF LOG", (120, 230, 140))
    view.tick(status(rows[-1][0]), banner, force=True)
    if args.save_png:
        pg.image.save(view.screen, args.save_png)
        print("[REPLAY] saved %s" % os.path.abspath(args.save_png))
    while not args.exit_at_end and not view.closed:
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                view.close()
        time.sleep(0.05)
    view.close()
print("[REPLAY] done: %s" % ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1])))
```

</details>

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

---

## Index

Every class and function explained above, by file.

**`field_deployment/DYNAMIC/log_parser.py`**

| Name | Purpose |
| --- | --- |
| [`class BluefinFrame`](#log_parser.BluefinFrame) | One LiDAR scan with the vessel's latest pose, speed and readings. |
| [`_ts_to_seconds()`](#log_parser._ts_to_seconds) | Convert HH:MM:SS.microsec to seconds (float) |
| [`_wrap_360()`](#log_parser._wrap_360) | Bring an angle to the range 0 to 360. |
| [`_wrap_180()`](#log_parser._wrap_180) | Bring an angle difference to the range -180 to 180. |
| [`_parse_int_list_csv()`](#log_parser._parse_int_list_csv) | The values of a LiDAR line as an array. |
| [`_rotate_lidar_by_degrees()`](#log_parser._rotate_lidar_by_degrees) | Shift a scan so that another beam comes first. |
| [`_downsample_stride()`](#log_parser._downsample_stride) | Take evenly spaced elements of an array. |
| [`BluefinStreamDecoder.__init__()`](#log_parser.BluefinStreamDecoder.__init__) | Set how the lines are read. |
| [`BluefinStreamDecoder.raw_format()`](#log_parser.BluefinStreamDecoder.raw_format) | A decoder for the vessel's raw log (and a stream in its format): November 2026 pose layout, speeds over 0.5 s. |
| [`BluefinStreamDecoder._real_time()`](#log_parser.BluefinStreamDecoder._real_time) | Convert timestamp to seconds since start of the run |
| [`frames_from_file()`](#log_parser.frames_from_file) | Read a log and give its frames one after another. |
| [`frame_to_gym_obs()`](#log_parser.frame_to_gym_obs) | The frame as the observation of Paper 2. |

**`field_deployment/DYNAMIC/ros2_relay.py`**

| Name | Purpose |
| --- | --- |
| [`stamp_text()`](#ros2_relay.stamp_text) | [HH:MM:SS.ffffff] in this computer's local time, as the vessel stamps its lines. |
| [`yaw_deg()`](#ros2_relay.yaw_deg) | Heading angle of an orientation quaternion [deg]. |
| [`pose_line()`](#ros2_relay.pose_line) | A pose line from the map-frame position (m) and yaw (deg, counter-clockwise). |
| [`lidar_values()`](#ros2_relay.lidar_values) | The vessel's LiDAR values: range x 10 truncated; no return (inf, nan) and <= 1.0 m give 0. |
| [`lidar_line()`](#ros2_relay.lidar_line) | A LiDAR line in the vessel's format. |
| [`imu_lines()`](#ros2_relay.imu_lines) | GYRO (deg/s), ACCEL (m/s^2) and QUAT lines with a millisecond counter from the message stamp. |
| [`class RateGate`](#ros2_relay.RateGate) | Passes one message per 1/hz s on average, by the messages' own stamps (0: every message), never two closer than 0.85/hz: at 2 Hz from scans 0.098 s apart, intervals of 0.49 or 0.59 s (the bridge skips a LiDAR line less than 0.4 s after the last decision's). |
| [`UdpLink.__init__()`](#ros2_relay.UdpLink.__init__) | Open the sockets and the log. |
| [`UdpLink.poll()`](#ros2_relay.UdpLink.poll) | Handshakes and commands from the tools; the periodic "hey". |
| [`UdpLink._send()`](#ros2_relay.UdpLink._send) | Send one line and count it. |
| [`UdpLink.emit()`](#ros2_relay.UdpLink.emit) | Send one line to every connected program. |
| [`UdpLink.close()`](#ros2_relay.UdpLink.close) | Send zero commands if needed, then close the sockets and the log. |
| [`class Formatter`](#ros2_relay.Formatter) | Turns ROS messages into the vessel's text lines. |
| [`header_line()`](#ros2_relay.header_line) | The `#RELAY,{...}` line at the head of --log: which pose topic and options the lines carry. |
| [`run_bag()`](#ros2_relay.run_bag) | Turn a recorded ROS bag into a text log. |
| [`main()`](#ros2_relay.main) | Relay the ROS 2 topics, or turn a recorded bag into a log. |

**`field_deployment/DYNAMIC/field_script_tests.py`**

| Name | Purpose |
| --- | --- |
| [`test_switch()`](#field_script_tests.test_switch) | Two relays and one local port: each run reads its own relay only, and a relay forgets a tool that has gone. |
| [`test_config()`](#field_script_tests.test_config) | Check the CONFIG of the relay, the logger and the manoeuvre sender. |
| [`test_logger()`](#field_script_tests.test_logger) | udp_raw_logger.py: line formats, line kinds, and every datagram logged byte for byte. |

**`field_deployment/DYNAMIC/udp_raw_logger.py`**

| Name | Purpose |
| --- | --- |
| [`vessel_seconds()`](#udp_raw_logger.vessel_seconds) | Seconds of day from the vessel's [HH:MM:SS.ffffff] stamp, or None. |
| [`classify()`](#udp_raw_logger.classify) | (kind, what the bridges' decoder does with the line). |
| [`class Kinds`](#udp_raw_logger.Kinds) | Counts, first example and rate of each line kind. |
| [`free_name()`](#udp_raw_logger.free_name) | `path`, or `path` with _2, _3, ... before the extension if it exists. |
| [`check_file()`](#udp_raw_logger.check_file) | Count the kinds of lines in a saved log. |
| [`build_parser()`](#udp_raw_logger.build_parser) | The command-line options. |
| [`main()`](#udp_raw_logger.main) | Record the vessel's telemetry, or check a saved log. |

**`field_deployment/DYNAMIC/telemetry_view.py`**

| Name | Purpose |
| --- | --- |
| [`TelemetryView.__init__()`](#telemetry_view.TelemetryView.__init__) | Set up the window's content. |
| [`TelemetryView.open()`](#telemetry_view.TelemetryView.open) | Open the window. |
| [`TelemetryView.note()`](#telemetry_view.TelemetryView.note) | Show a console message in the window. |
| [`TelemetryView.feed()`](#telemetry_view.TelemetryView.feed) | Take one telemetry line for the drawing. |
| [`TelemetryView.tick()`](#telemetry_view.TelemetryView.tick) | Draw if a frame is due. |
| [`TelemetryView._view()`](#telemetry_view.TelemetryView._view) | Choose the area shown and the scale. |
| [`TelemetryView._draw()`](#telemetry_view.TelemetryView._draw) | Draw one frame. |
| [`TelemetryView.start_video()`](#telemetry_view.TelemetryView.start_video) | Record the window to `path` from now until it closes; None, or the reason it cannot. |
| [`TelemetryView.close()`](#telemetry_view.TelemetryView.close) | Finish the video and close the window. |
| [`class VideoRecorder`](#telemetry_view.VideoRecorder) | The window to MP4 (OpenCV, mp4v) on the wall clock, so the video plays in real time. |
| [`class SafeView`](#telemetry_view.SafeView) | Wraps a TelemetryView so that no drawing error can reach the tool: the first error closes the window with one message; feed/tick/note/close are then no-ops. |
| [`open_view()`](#telemetry_view.open_view) | A SafeView, or None with the reason printed once. |

**`field_deployment/DYNAMIC/log_replay_view.py`**

| Name | Purpose |
| --- | --- |
| [`load()`](#log_replay_view.load) | (stamp, line) for every stamped line, in stamp order (vessel logs are not strictly ordered). |
