<!-- Built by documentation/tools/build_code_docs.py from templates/field_trials_bridge.md and the source code; edit the template or templates/descriptions, not this file. -->
# Field trials: the Paper 3 bridge

Code reference for the program that runs the deployed policy on the vessel:

- `p3_bridge.py`, the core: no sockets, no window;
- `udp_live_p3.py`, the live program built on it;
- `p3_link.py`, the two parts of the July 2026 bridge it keeps, copied unchanged from
  `../STATIC/udp_live_rl.py`;
- `target_hull.py`, the target's hull and the static obstacles' squares drawn into the scan around their pillars (`--target-hull`);
- `field_common.py`, how the field programs end and take their UDP port;
- the operator's stop latch (`static_dynamic_obstacles/src/emergency_stop.py`).

The bridge files are in `asv-lidar/field_deployment/DYNAMIC/`.

The telemetry it reads is described in `field_trials_link.md`. The policy's observation,
environment and training are described in the `rl_policy_*.md` documents, and the E1 safety
layer in `safety_layer.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Run the trained policy on the vessel. |
| **Input** | the telemetry lines, and a scenario: map, path and panels |
| **Output** | `$CMD` messages to the vessel; `decisions.jsonl`, `shadow.jsonl`, `telemetry.log` and `summary.json` |
| **Run** | `python udp_live_p3.py hard_3`, with the settings in CONFIG at the top of the script; add `--no-send` to send nothing |
| **Read first** | [field_trials_link.md](field_trials_link.md) and [rl_policy_env.md](rl_policy_env.md) |
| **Read next** | [field_bench_tools.md](field_bench_tools.md) |

## Contents

- [1. Purpose](#1-purpose)
- [2. How one decision is made](#2-how-one-decision-is-made)
- [3. Conventions at the field boundary](#3-conventions-at-the-field-boundary)
- [4. `p3_bridge.py`](#4-p3_bridgepy)
- [5. Kept from the July bridge (`p3_link.py`)](#5-kept-from-the-july-bridge-p3_linkpy)
- [6. The operator stop latch: `emergency_stop.py`](#6-the-operator-stop-latch-emergency_stoppy)
- [7. `udp_live_p3.py`](#7-udp_live_p3py)
- [8. Output files](#8-output-files)
- [9. Glossary](#9-glossary)
- [Index](#index)

---

## 1. Purpose

The policy was trained in a simulator (`static_dynamic_obstacles/src/env.py`). At sea it must see
exactly what it saw in training: a 70-value observation built from the LiDAR, the vessel's pose
and motion, and the tracked target. Its two actions (rudder, throttle) must become the same
commands the simulator would have issued.

The bridge does this **without copying any perception code**. It uses the simulator's own
environment class, with only the sensor models replaced by the measured data (`LiveEnv`). The
observation is therefore computed by the identical code that built the training observations.
The bench tools check this decision by decision (`field_bench_tools.md`).

```bash
python udp_live_p3.py hard_3
python udp_live_p3.py --layout L1 --no-send
```

The settings of a run are in the CONFIG section of the script (section 7.1), and an option on the command line changes one of them for
one run. `POSE_SOURCE` or `--pose-source` picks the relay the bridge listens to: `map` (port 5051) or `odom` (port 5052) on this
computer. With both relays running, the next run changes source by changing this one word; the window's
title and `summary.json` (`pose_source`) say which was used. The source gives x and y; the heading comes from the
odometry in both. For another computer or port, give
`--server-ip` and `--server-port` instead.

## 2. How one decision is made

```text
 UDP line ─▶ FrameHandler.take ─▶ log to telemetry.log ─▶ not_decodable? ─yes─▶ kept, not decoded
                                          │no
                                          ▼
                          EgoWindow.feed (pose history)
                          PoseSync.push ─▶ BluefinStreamDecoder.feed ─▶ BluefinFrame on a LiDAR line,
                                          │                             held until its own pose arrives
                                          ▼ released frame
                          EgoWindow.apply (u, v, r over 0.5 s)
                                          ▼
 FrameHandler._handle:  decimate to one per 0.4 s
                        PoseTransform (the pose at the start key anchored at the path start)
                        frame_to_sensor ─▶ SensorFrame (simulator frame and units)
                        operator stop latch ─▶ override S2 or None
                        Bridge.decide:
                            LiveEnv.begin / observe ─▶ 70-value observation (simulator perception)
                            Policy.act ─────────────▶ action (a0 rudder, a1 throttle) in [-1, 1]
                            [SafetyLayer, active mode only]
                            resolve_command ────────▶ Command
                            FrameHandler._issue: zeros in a pause, or when the layer's braking has ended
                        automatic stop? ─▶ "$CMD,0.00,0.00", otherwise "$CMD,<rudder>,<S2>" sent
                        shadow layer (worker process) ◀── the same inputs, after the command has gone
                        decisions.jsonl, shadow.jsonl, telemetry.log
```

Decisions follow the LiDAR lines, one every 0.5 s (`UPDATE_RATE`), the simulator's step.

## 3. Conventions at the field boundary

| Quantity | Decoder (`BluefinFrame`) | Simulator (`SensorFrame`) | Conversion |
| --- | --- | --- | --- |
| Pose line `[ts]A,B,C` | read in the layout of `--pose-map`: `nov2026` (default; x = −B, y = A, heading = −C), or `july` (x = B, y = −A, heading = −C) for the July and February logs | — | `log_parser.POSE_MAPS`, in the decoder and in `EgoWindow` |
| LiDAR order | 720 beams, clockwise from `lidar_index0_deg` | 720 beams, bin 0 dead ahead, clockwise, 0.5° | circular shift by `lidar_index0_deg` / 0.5 |
| Position | pose frame (m) | map frame of the scenario (m) | `PoseTransform` (rotation, then offset) |
| Heading | degrees clockwise from +y | the same (compass degrees) | plus the rotation |
| Surge u | forward positive | forward positive | none |
| Sway v | **positive to port** | **positive to starboard** | sign flipped |
| Yaw rate r | deg/s, clockwise positive | the same | none |
| Rudder | — | +100 % turns to starboard | the vessel's sign is −1 |
| Propulsion | — | rpm units (cruise 6) | S2 = rpm / 24 × 100 |

---

## 4. `p3_bridge.py`

### 4.1 Start-up: threads, paths and the simulator's modules

The safety layer was evaluated with one numerical thread, so the thread-count variables of the
maths libraries are set to 1. They must be set before `numpy` is imported, because the libraries
read them when they load. `setdefault` keeps any value already set.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L37), lines 37–44</sub>

```python
from __future__ import annotations

import os

# The evaluated configuration of the safety layer runs one native thread (the V21 records);
# set before numpy loads.  An environment that already sets them keeps its values.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
```

- `HERE` is this file's folder; `SIM_ROOT` the simulator project (`../../static_dynamic_obstacles`);
  `SIM_SRC` its source folder.
- **Module shadowing.** The field folder also holds Paper 2's own `asv_lidar.py` and
  `lidar_pooling.py`. Python imports the first module of a name it finds on its search path
  (`sys.path`), so the simulator's source is put **first**. If one of those modules was already
  imported from the wrong folder, the import is refused rather than mixing two versions. For this
  reason every bridge script imports `p3_bridge` before anything else.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L47"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 47–78 (32 lines)</summary>

```python
import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import math
import multiprocessing
import pickle
import queue
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "static_dynamic_obstacles"))
SIM_SRC = os.path.join(SIM_ROOT, "src")

# This directory carries Paper 2's own `asv_lidar.py` and `lidar_pooling.py`.  The
# simulator's modules of the same names must win, so its source goes first on the path, and
# an import that already resolved to this directory's copies is refused rather than mixed.
if SIM_SRC not in sys.path:
    sys.path.insert(0, SIM_SRC)
for _name in ("asv_lidar", "lidar_pooling"):
    _mod = sys.modules.get(_name)
    if _mod is not None and os.path.dirname(os.path.abspath(_mod.__file__)) != os.path.abspath(SIM_SRC):
        raise ImportError(f"{_name} is already imported from {_mod.__file__}; import p3_bridge first")
```

</details>

- The simulator modules used:
  - `asv_lidar` (the LiDAR model), `constants` (`cfg`), `corridor` (basin geometry), `curriculum`;
  - `emergency_stop` (the latch, section 6), `observation`;
  - the safety layer (`safety_estop`, `safety_v21`), `scenario`;
  - `train_formulation` (the training set-up and policy loading), and the environment class.
- `curriculum.apply_stage(tf.PROPULSION_STAGE)` sets the propulsion constants of the deployed
  policy's final training stage: throttle range 0 to 12 rpm units about the cruise value 6. Every
  evaluation of the policy applies the same stage.
- `DEFAULT_MODEL` is the deployed checkpoint (SAC, seed 0). `EXPECTED_MODEL_SHA256` is its
  fingerprint: any other file is refused (section 4.6).
- `E1_CLASS` and `E1_OPTIONS` select the safety layer configuration E1: the V21 filter with a
  2.5 s prediction window, triggered by the boundary and targets, without the braking fallback.
- `COMPACT_DROP` lists bulky diagnostic fields left out of the logs by default.
- `RUDDER_SIGN = -1`: the vessel's rudder command has the opposite sign to the simulator's.
  `S2_LIMITS` is the vessel's propulsion range, −100 (full astern) to +100.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L80"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 80–113 (34 lines)</summary>

```python
import asv_lidar as sim_lidar  # noqa: E402
import constants as cfg  # noqa: E402
import corridor as corr  # noqa: E402
import curriculum  # noqa: E402
import emergency_stop as estop_mod  # noqa: E402
import observation as obsmod  # noqa: E402
import paper2_set  # noqa: E402
import safety_estop  # noqa: E402
import safety_v21  # noqa: E402
import scenario as scn  # noqa: E402
import stopping  # noqa: E402
import train_formulation as tf  # noqa: E402
from env import ASVLidarEnv  # noqa: E402
from ship import LIDAR_OFFSET_M  # noqa: E402

# The deployed policy's propulsion stage (0-12 rpm-units about CRUISE_RPM = 6), as every
# evaluation of it applies.
curriculum.apply_stage(tf.PROPULSION_STAGE)

DEFAULT_MODEL = os.path.join(SIM_ROOT, "runs", "sac_formulation_seed0_bl3", "best_model.zip")
EXPECTED_MODEL_SHA256 = "993db1568929639903547a70087e5e913954318b9111f5a28413423a27c2bdc8"
TEST_SET_DIR = os.path.join(SIM_ROOT, "results", "test_set", "v4")

# E1: V16 with the permanent stop, boundary-and-targets trigger, collision-hull detector,
# W = 2.5 s (FIELD_TRIALS_PLAN.md section 2; mode `v21_e1_estop_bt` of the V21 records).
E1_CLASS = safety_v21.SafetyFilterV21EC
E1_OPTIONS = {"estop_window_s": 2.5, "use_static_points": False, "braking_fallback": False}
# Bulky per-decision diagnostics left out of the decision log unless asked for
# (the compact traces of the V21 records drop the same keys).
COMPACT_DROP = ("risk_monitor", "track_persistence", "motion_axis_geometry", "policy_search",
                "escape_search", "v11_track_admission", "v11_track_persistence")

RUDDER_SIGN = -1.0          # the vessel's rudder command has the opposite sign to the simulator's
S2_LIMITS = (estop_mod.S2_FULL_ASTERN, 100.0)
```

</details>

### 4.2 Sensor frames and the live environment

<a id="p3_bridge.SensorFrame"></a>

#### `class SensorFrame`

One decision's sensor input, in the simulator's frame and units.

```python
class SensorFrame(t, ranges, pose, ego, pose_stale=False, missed_cycles=0, drawn=None)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `t` | `float` |  | time [s] on the vessel's clock |
| `ranges` | `np.ndarray` |  | range of every beam [m], beam 0 dead ahead, clockwise |
| `pose` | `Tuple[float, float, float]` |  | estimated x [m], y [m] and heading [deg] |
| `ego` | `Tuple[float, float, float]` |  | measured surge [m/s], sway [m/s] and yaw rate [deg/s] |
| `pose_stale` | `bool` | `False` | no new pose arrived for this scan |
| `missed_cycles` | `int` | `0` | decision intervals skipped since the last frame |
| `drawn` | `Optional[np.ndarray]` | `None` | the ranges with the target's hull and the static squares drawn in [m], or None; perception reads them in place of `ranges` |

**How it works**

One decision's input, already in the simulator's frame and units:

- `t`: the frame time;
- `ranges`: 720 ranges (m);
- `pose`: (x, y, heading);
- `ego`: (surge, sway to starboard, yaw rate);
- `pose_stale`: no new pose line arrived for this frame, so the previous pose was reused;
- `missed_cycles`: how many whole decision intervals were skipped since the previous frame.

**Used by** [`frame_to_sensor`](#p3_bridge.frame_to_sensor), [`logged_sensor`](#p3_bridge.logged_sensor), [`p3_parity_replay.sensor_from_env`](field_bench_tools.md#p3_parity_replay.sensor_from_env), `p3_stop_tests.hull_tests`, `p3_target_hull_study.episode` and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L119"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 119–138 (20 lines)</summary>

```python
@dataclasses.dataclass
class SensorFrame:
    """One decision's sensor input, in the simulator's frame and units.

    ranges        (720,) m, the simulator's beam order: bin 0 dead ahead, clockwise, 0.5 deg
    pose          estimated (x, y) in the map frame, m, and heading, compass deg
    ego           measured surge, sway (positive to starboard), m/s, and yaw rate, deg/s
                  (positive clockwise)
    pose_stale    the frame carries the previous frame's pose (no new pose line arrived)
    missed_cycles whole decision intervals since the previous frame, less one
    drawn         the ranges with the target's hull and the static squares drawn in (`target_hull.py`), or None; perception
                  reads these in place of `ranges`, which stay as measured
    """
    t: float
    ranges: np.ndarray
    pose: Tuple[float, float, float]
    ego: Tuple[float, float, float]
    pose_stale: bool = False
    missed_cycles: int = 0
    drawn: Optional[np.ndarray] = None
```

</details>

<a id="p3_bridge._Draw"></a>

#### `class _Draw`

Stands in for the staleness stream: staleness is supplied, never drawn.

```python
class _Draw(value)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `value` | `float` | the value every draw returns |

**How it works**

The environment decides whether a pose is "stale" by drawing a random number and comparing it
with `pose_stale_prob`. `_Draw` is a stand-in random generator that always returns the same value
(0.0). Combined with `pose_stale_prob` set to 1 or 0 (below), the draw then says "stale" exactly
when the bridge knows the pose is stale.

**Used by** [`LiveEnv.__init__`](#p3_bridge.LiveEnv.__init__), [`LiveEnv.begin`](#p3_bridge.LiveEnv.begin)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L141), lines 141–148</sub>

```python
class _Draw:
    """Stands in for the staleness stream: staleness is supplied, never drawn."""

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def random(self) -> float:
        return self.value
```

<a id="p3_bridge.LiveEnv.__init__"></a>

#### `LiveEnv.__init__()`

The simulator's environment, fed with measurements.

```python
LiveEnv.__init__(**kwargs) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `**kwargs` | further options, passed on unchanged |

**How it works**

`LiveEnv` **inherits** from the simulator's `ASVLidarEnv`: it is the same class with a few methods
replaced. The constructor turns off everything that simulates the sensors' imperfections or
randomises the vessel:

- the emergency-stop layer of training;
- vessel randomisation and slow starts;
- LiDAR beam dropout, detection dropout, track velocity noise and random pose staleness.

The real data already carry their own imperfections. It then:

- disables the pose noise;
- **replaces the LiDAR's `scan` method** with `_supplied_scan`;
- installs the fixed draw.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L160), lines 160–168</sub>

```python
def __init__(self, **kwargs) -> None:
    super().__init__(render_mode=None, emergency_stop=False, vessel_randomisation=None,
                     low_speed_start_frac=0.0, lidar_dropout_p=0.0, detection_dropout_p=0.0,
                     track_velocity_noise=0.0, pose_stale_prob=0.0, **kwargs)
    self._pose_noise = None                 # the supplied pose is already the estimate
    self.lidar.scan = self._supplied_scan
    self._stale_rng = _Draw(0.0)
    self._frame: Optional[SensorFrame] = None
    self.frames = 0
```

<a id="p3_bridge.LiveEnv._supplied_scan"></a>

#### `LiveEnv._supplied_scan()`

The raycast's place: the measured scan through the simulator's sensor model (the 1 m dead zone and the aft mask; dropout is off), then pooled.

```python
LiveEnv._supplied_scan(pos, heading_deg, obstacles=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `pos` |  |  | sensor position; not used, the scan is measured |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `obstacles` |  | `None` | not used, the scan is measured |

**Returns** `np.ndarray` – range of every beam after the sensor model [m]

**Raises** `ValueError`

**How it works**

In simulation, `lidar.scan` casts rays against the scene. Here it takes the measured ranges
instead:

1. It checks there are 720 finite values.
2. It passes them through the simulator's own sensor model: `apply_min_range`, the 1 m dead zone
   (closer returns read as nothing), and `_degrade`, the aft mask where the hull blocks the view
   (dropout being off).
3. It pools them into sectors (`_pool`), exactly as a simulated scan is processed.

The environment's perception code then reads `lidar.ranges` without knowing where the scan came
from.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L171), lines 171–182</sub>

```python
def _supplied_scan(self, pos, heading_deg: float, obstacles=None) -> np.ndarray:
    """The raycast's place: the measured scan through the simulator's sensor model
    (the 1 m dead zone and the aft mask; dropout is off), then pooled."""
    lidar = self.lidar
    lidar.heading = float(heading_deg)
    frame = self._frame
    ranges = np.asarray(frame.ranges if frame.drawn is None else frame.drawn, dtype=np.float64)
    if ranges.shape != (cfg.LIDAR_BEAMS,) or not np.all(np.isfinite(ranges)):
        raise ValueError(f"a scan needs {cfg.LIDAR_BEAMS} finite ranges, got shape {ranges.shape}")
    lidar.ranges = lidar._degrade(sim_lidar.apply_min_range(ranges))
    lidar._pool()
    return lidar.ranges
```

<a id="p3_bridge.LiveEnv._sample_ego"></a>

#### `LiveEnv._sample_ego()`

The measured own motion, without added noise.

```python
LiveEnv._sample_ego() -> Tuple[float, float, float]
```

**Returns** `Tuple[float, float, float]`

**How it works**

In simulation, the measured ego motion is the true motion plus noise. Here the stored values
already *are* the measurement, so they are returned as they are.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L184), lines 184–185</sub>

```python
def _sample_ego(self) -> Tuple[float, float, float]:
    return self.u_body, self.v_body, self.asv_w
```

<a id="p3_bridge.LiveEnv._load_generated"></a>

#### `LiveEnv._load_generated()`

Load the map and path, without simulated targets.

```python
LiveEnv._load_generated(built=None, _depth=0) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  | `None` | the generated episode (`Scenario`) |
| `_depth` | `int` | `0` | not used; kept so that the call matches the simulator's |

**How it works**

Loading a scenario normally creates simulated target vessels. On the water the target is real and
seen only through the LiDAR, so the list of simulated targets is emptied.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L187), lines 187–189</sub>

```python
def _load_generated(self, built=None, _depth: int = 0) -> None:
    super()._load_generated(built, _depth)
    self.targets = []                        # the target is real; the scene holds none
```

<a id="p3_bridge.LiveEnv._perceive"></a>

#### `LiveEnv._perceive()`

Put the frame's pose and motion in place, then run the simulator's perception.

```python
LiveEnv._perceive() -> None
```

**Raises** `RuntimeError`

**How it works**

Runs before the environment's own perception step:

1. **Pose and ego.** When the frame's pose is fresh, it overwrites the environment's pose and ego
   attributes; on a stale frame the previous ones stay. The environment never treats its first
   frame as stale, so the first frame's pose is always used.
2. **Staleness.** `pose_stale_prob` becomes 1 for a stale frame and 0 otherwise. With the fixed
   draw of 0.0, the environment's own staleness rule (draw < probability) gives exactly the
   bridge's flag.
3. **Missed frames.** For each missed decision interval, the tracker's prediction time grows by
   one step (`UPDATE_RATE`, 0.5 s), so the tracks are extrapolated over the whole gap.
4. The environment's own `_perceive` then runs unchanged:
   - the gate against the map polygon;
   - the 27 pooled sectors;
   - the boundary rays;
   - clustering and the tracker;
   - encounter classification.

**Used by** [`LiveEnv.observe`](#p3_bridge.LiveEnv.observe)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L191"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 191–205 (15 lines)</summary>

```python
def _perceive(self) -> None:
    frame = self._frame
    if frame is None:
        raise RuntimeError("supply a sensor frame before perceiving")
    # The environment never treats its first frame as stale, so that frame's pose is used
    # whatever the flag says (it is the latest the decoder holds).
    if not frame.pose_stale or not self._has_frame:
        self.asv_x, self.asv_y, self.asv_h = (float(v) for v in frame.pose)
        self.u_body, self.v_body, self.asv_w = (float(v) for v in frame.ego)
    # The environment's staleness rule, with the flag supplied instead of drawn.
    self.pose_stale_prob = 1.0 if frame.pose_stale else 0.0
    # A lost frame: the tracker predicts over the whole gap, as over a stale frame.
    self._tracker_dt += cfg.UPDATE_RATE * int(frame.missed_cycles)
    super()._perceive()
    self.frames += 1
```

</details>

<a id="p3_bridge.LiveEnv.begin"></a>

#### `LiveEnv.begin()`

Load the scenario's map and path and perceive the first frame (the reset observation).

```python
LiveEnv.begin(built, frame, seed=None) -> Dict[str, np.ndarray]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `frame` | `SensorFrame` |  | the frame of one LiDAR scan with its pose (`BluefinFrame`) |
| `seed` | `Optional[int]` | `None` | seed of the random numbers |

**Returns** `Dict[str, np.ndarray]`

**How it works**

The first decision: the scenario (map, path, panels) is loaded through the environment's normal
`reset`, given a copy of the scenario. The reset perceives the first frame and returns the first
observation. A seeded reset installs a new random stream, so the fixed draw is put back afterwards.

**Used by** `Bridge.decide`, `ShadowRunner.process`, [`p3_parity_replay.telemetry_check`](field_bench_tools.md#p3_parity_replay.telemetry_check)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L208), lines 208–213</sub>

```python
def begin(self, built, frame: SensorFrame, *, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Load the scenario's map and path and perceive the first frame (the reset observation)."""
    self._frame = frame
    obs, _ = self.reset(seed=seed, options={"generated": copy.deepcopy(built)})
    self._stale_rng = _Draw(0.0)             # a seeded reset replaces the stream
    return obs
```

<a id="p3_bridge.LiveEnv.observe"></a>

#### `LiveEnv.observe()`

Perceive the next frame; `executed_action` is the command issued since the last one.

```python
LiveEnv.observe(frame, executed_action) -> Dict[str, np.ndarray]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `frame` | `SensorFrame` | the frame of one LiDAR scan with its pose (`BluefinFrame`) |
| `executed_action` |  | command issued since the last frame, in [-1, 1]: (rudder, throttle) |

**Returns** `Dict[str, np.ndarray]`

**How it works**

Every later decision. It is the environment's `step`, without the physics:

1. It stores the frame and the action that was **executed** since the last decision; the
   observation includes that action.
2. It advances the clock and step count, counting any missed intervals.
3. It perceives, builds the observation (`_get_obs`), and records the observation's health
   statistics, as `step` does.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L215), lines 215–225</sub>

```python
def observe(self, frame: SensorFrame, executed_action) -> Dict[str, np.ndarray]:
    """Perceive the next frame; `executed_action` is the command issued since the last one."""
    self._frame = frame
    self._executed_action = np.asarray(executed_action, dtype=np.float32).reshape(2).copy()
    self.elapsed_time += cfg.UPDATE_RATE * (1 + int(frame.missed_cycles))
    self.step_count += 1
    self._perceive()
    obs = self._get_obs()
    self._obs_hold = self._obs_fresh
    self._record_obs_health(obs)
    return obs
```

### 4.3 Precomputed stopping profiles

The encounter classification asks, at every decision, whether slowing down would clear the target
(`colregs.context.slowdown_clears`). That test integrates a stop of the identified vessel model
(`stopping._profile`) from the measured surge, rounded to 1 cm/s, and caches the result. A long
simulation fills the cache early. A bridge starts with it empty, and the measured surge jumps
between values, so every new value cost about 0.55 s once. In the July logs, 32 of 49 decisions
took longer than 0.5 s for this reason.

The fix is a table of the function's own results for every surge from 0 to 300 cm/s, computed in
advance and loaded at start-up.

- `_stopping_sources` lists the files the profiles depend on: the stopping, ship, emergency-stop
  and constants modules, and the identified model's files in `bluefin/`.
- `stopping_fingerprint` is a SHA-256 hash over those files' names and contents and over the
  relevant constants. A table built from older sources has a different fingerprint and is refused.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L239"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 239–258 (20 lines)</summary>

```python
STOPPING_TABLE = os.path.join(HERE, "p3_stopping_profiles.pkl")
STOPPING_TABLE_MAX_CMPS = 300
_STOPPING_CONSTANTS = ("STOP_TEST_DT_S", "ESTOP_MAX_BRAKE_S", "ESTOP_STOP_SPEED", "POLICY_SLOWDOWN_RPM",
                       "SLOWDOWN_TEST_MAX_S")


def _stopping_sources() -> List[str]:
    files = [os.path.join(SIM_SRC, n) for n in ("stopping.py", "ship.py", "emergency_stop.py", "constants.py")]
    bluefin = os.path.join(SIM_ROOT, "bluefin")
    return files + sorted(os.path.join(bluefin, n) for n in os.listdir(bluefin) if n.endswith((".py", ".json")))


def stopping_fingerprint() -> str:
    h = hashlib.sha256()
    for path in _stopping_sources():
        h.update(os.path.relpath(path, SIM_ROOT).replace(os.sep, "/").encode())
        with open(path, "rb") as fh:
            h.update(fh.read())
    h.update(repr([(n, getattr(cfg, n)) for n in _STOPPING_CONSTANTS]).encode())
    return h.hexdigest()
```

</details>

<a id="p3_bridge._TabledProfile"></a>

#### `class _TabledProfile`

`stopping._profile` with precomputed results; keys outside the table go to the function.

```python
class _TabledProfile(native, table)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `native` |  | the function that computes a stopping profile |
| `table` | `Dict` | results by (speed [cm/s], stopping mode) |

**How it works**

A callable object that replaces `stopping._profile`. It answers from the table, and passes any key
outside the table (a surge above 3 m/s, an unknown mode) to the real function. It counts hits and
misses.

**Used by** [`use_stopping_table`](#p3_bridge.use_stopping_table)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L261"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 261–274 (14 lines)</summary>

```python
class _TabledProfile:
    """`stopping._profile` with precomputed results; keys outside the table go to the function."""

    def __init__(self, native, table: Dict) -> None:
        self.native, self.table = native, table
        self.hits = self.misses = 0

    def __call__(self, u0_cmps: int, mode: str = "latch"):
        hit = self.table.get((int(u0_cmps), mode))
        if hit is None:
            self.misses += 1
            return self.native(u0_cmps, mode)
        self.hits += 1
        return hit
```

</details>

**`_native_profile` and `build_stopping_table`**

Computes every entry with the real function, for both stopping modes (`latch`, the emergency stop;
`coast`, propulsion off), and saves it with its fingerprint (`python p3_bridge.py
--build-stopping-table`, a few minutes).

<a id="p3_bridge._native_profile"></a>

#### `_native_profile()`

The function that computes a stopping profile, behind the table.

**Returns** the function

**Used by** [`build_stopping_table`](#p3_bridge.build_stopping_table), `_NativeStopping.__enter__`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L277), lines 277–279</sub>

```python
def _native_profile():
    f = stopping._profile
    return f.native if isinstance(f, _TabledProfile) else f
```

<a id="p3_bridge.build_stopping_table"></a>

#### `build_stopping_table()`

Compute the stopping profiles for all speeds and save them.

```python
build_stopping_table(path=STOPPING_TABLE, max_cmps=STOPPING_TABLE_MAX_CMPS) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` | `str` | `STOPPING_TABLE` | file to write |
| `max_cmps` | `int` | `STOPPING_TABLE_MAX_CMPS` | highest speed in the table [cm/s] |

**Returns** `Dict`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L282), lines 282–292</sub>

```python
def build_stopping_table(path: str = STOPPING_TABLE, max_cmps: int = STOPPING_TABLE_MAX_CMPS) -> Dict:
    native = _native_profile()
    table = {}
    start = time.perf_counter()
    for mode in ("latch", "coast"):
        for u in range(int(max_cmps) + 1):
            t, s = native(u, mode)
            table[(u, mode)] = (np.array(t), np.array(s))
    with open(path, "wb") as fh:
        pickle.dump({"fingerprint": stopping_fingerprint(), "max_cmps": int(max_cmps), "table": table}, fh)
    return {"path": path, "entries": len(table), "seconds": time.perf_counter() - start}
```

<a id="p3_bridge.use_stopping_table"></a>

#### `use_stopping_table()`

Serve `stopping._profile` from the table; spot-check some entries against the function.

```python
use_stopping_table(path=STOPPING_TABLE, spot_checks=3) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` | `str` | `STOPPING_TABLE` | file of the table |
| `spot_checks` | `int` | `3` | number of entries computed again to test the table |

**Returns** `Dict`

**How it works**

Installs the table if it exists and its fingerprint matches. Before installing, it **spot-checks**
three entries spread over the table against the real function, and refuses the table if any
differs. The returned dictionary goes into the run's log, so each run records whether the table
was used.

**Used by** [`shadow_worker`](#p3_bridge.shadow_worker), [`p3_parity_replay.main`](field_bench_tools.md#p3_parity_replay.main), [`p3_timing.main`](field_bench_tools.md#p3_timing.main), [`udp_live_p3.setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L295"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 295–312 (18 lines)</summary>

```python
def use_stopping_table(path: str = STOPPING_TABLE, *, spot_checks: int = 3) -> Dict:
    """Serve `stopping._profile` from the table; spot-check some entries against the function."""
    if isinstance(stopping._profile, _TabledProfile):
        return {"installed": True, "path": path, "already": True}
    if not os.path.exists(path):
        return {"installed": False, "reason": f"no table at {path}"}
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    if data.get("fingerprint") != stopping_fingerprint():
        return {"installed": False, "reason": "the table predates a change to its sources or constants"}
    native, table = stopping._profile, data["table"]
    keys = sorted(table)
    for key in [keys[int(i)] for i in np.linspace(0, len(keys) - 1, max(0, spot_checks)).round()]:
        t, s = native(*key)
        if not (np.array_equal(t, table[key][0]) and np.array_equal(s, table[key][1])):
            return {"installed": False, "reason": f"entry {key} differs from the function"}
    stopping._profile = _TabledProfile(native, table)
    return {"installed": True, "path": path, "entries": len(table), "max_cmps": data["max_cmps"]}
```

</details>

A *context manager* (used as `with native_stopping(): ...`) that puts the real function back for
the duration of a block, for the bench's simulator reference runs, and restores whatever was
installed afterwards.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L315"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 315–331 (17 lines)</summary>

```python
@dataclasses.dataclass
class _NativeStopping:
    """Context manager: the function itself, for a simulator reference pass."""
    saved: Any = None

    def __enter__(self):
        self.saved = stopping._profile
        stopping._profile = _native_profile()
        return self

    def __exit__(self, *exc):
        stopping._profile = self.saved
        return False


def native_stopping() -> _NativeStopping:
    return _NativeStopping()
```

</details>

### 4.4 Scenario geometry

<a id="p3_bridge.field_scenario"></a>

#### `field_scenario()`

A basin leg from start to goal, as the simulator builds one (`corridor.build_basin`).

```python
field_scenario(start, goal, panels=(), case_id='field') -> scn.Scenario
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `start` |  |  | start of the path (x, y) [m] |
| `goal` |  |  | end of the path (x, y) [m] |
| `panels` | `Sequence` | `()` | static panels, each a list of corners (x, y) [m] |
| `case_id` | `str` | `'field'` | name of the episode in the logs |

**Returns** `scn.Scenario`

**How it works**

Builds a basin scenario from a start and a goal, the way the simulator builds one:

- `corridor.build_basin` makes the channel (boundary and reference path);
- the own ship's heading points from start to goal, with $\psi = \operatorname{atan2}(\Delta x, \Delta y)$,
  which gives degrees clockwise from +y;
- there are no simulated targets (`no_target`).

Known panels are stored for the log and the window only: perception sees them through the real
scan.

**Used by** [`layout_scenario`](#p3_bridge.layout_scenario), `p3_target_hull_study.log_frames`, [`udp_live_p3.scenario_from_args`](#udp_live_p3.scenario_from_args), [`udp_live_p3.test_case_scenario`](#udp_live_p3.test_case_scenario), [`twin.bridge_scenario`](field_trial_analysis.md#twin.bridge_scenario)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L337"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 337–350 (14 lines)</summary>

```python
def field_scenario(start, goal, *, panels: Sequence = (), case_id: str = "field") -> scn.Scenario:
    """A basin leg from start to goal, as the simulator builds one (`corridor.build_basin`).

    `panels` (polygons) are the layout's known panels; perception does not read them (the
    scan does), they are kept for the log and the display.
    """
    channel = corr.build_basin(tuple(map(float, start)), tuple(map(float, goal)))
    dx, dy = float(goal[0]) - float(start[0]), float(goal[1]) - float(start[1])
    flags = {"fixed_obstacles": [[tuple(map(float, p)) for p in poly] for poly in panels]} if len(panels) else {}
    built = scn.Scenario(case_id=case_id, encounter_class="no_target", seed=0, n_obstacles=0,
                         flags=flags, geometry_mode="basin",
                         own_heading=math.degrees(math.atan2(dx, dy)) % 360.0)
    built.channel = channel
    return built
```

</details>

<a id="p3_bridge.layout_scenario"></a>

#### `layout_scenario()`

Paper 2's basin layouts L1-L3 (`paper2_set.LAYOUTS`), the field trials' layouts.

```python
layout_scenario(name) -> scn.Scenario
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | `L1`, `L2` or `L3` |

**Returns** `scn.Scenario`

**How it works**

Paper 2's basin layouts L1 to L3, the field trials' obstacle layouts.

**Used by** [`udp_live_p3.scenario_from_args`](#udp_live_p3.scenario_from_args), [`twin.bridge_scenario`](field_trial_analysis.md#twin.bridge_scenario)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L353), lines 353–357</sub>

```python
def layout_scenario(name: str) -> scn.Scenario:
    """Paper 2's basin layouts L1-L3 (`paper2_set.LAYOUTS`), the field trials' layouts."""
    layout = paper2_set.LAYOUTS[name.upper()]
    return field_scenario(layout["start"], layout["goal"], panels=paper2_set.panel_polygons(name.upper()),
                          case_id=f"layout-{name.upper()}")
```

<a id="p3_bridge.load_test_case"></a>

#### `load_test_case()`

A test set v4 scenario and its episode seed, checked against the set's definition.

```python
load_test_case(test_id) -> Tuple[scn.Scenario, int]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `test_id` | `str` | ID in test set v4 |

**Returns** `Tuple[scn.Scenario, int]`

**Raises** `KeyError`, `ValueError`

**How it works**

A scenario from the simulator's test set v4, by its ID, with its episode seed. The cached scenario
is checked against the set's definition file (a digest of the scenario, and the seed), so a stale
cache cannot be used by mistake.

**Used by** [`p3_parity_replay.main`](field_bench_tools.md#p3_parity_replay.main), [`p3_timing.main`](field_bench_tools.md#p3_timing.main), [`udp_live_p3.scenario_from_args`](#udp_live_p3.scenario_from_args), [`synthetic.main`](field_trial_analysis.md#synthetic.main), [`twin.bridge_scenario`](field_trial_analysis.md#twin.bridge_scenario)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L360"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 360–373 (14 lines)</summary>

```python
def load_test_case(test_id: str) -> Tuple[scn.Scenario, int]:
    """A test set v4 scenario and its episode seed, checked against the set's definition."""
    test_id = test_id.split(":", 1)[-1]
    with open(os.path.join(TEST_SET_DIR, "definition.csv"), newline="", encoding="utf-8") as fh:
        rows = {row["test_id"]: row for row in csv.DictReader(fh)}
    if test_id not in rows:
        raise KeyError(f"{test_id} is not in test set v4")
    with open(os.path.join(TEST_SET_DIR, "set_v4.0.pkl"), "rb") as fh:
        kept, _ = pickle.load(fh)
    entry = next(item for item in kept if item["test_id"] == test_id)
    built, seed = entry["built"], int(entry["episode_seed"])
    if built.digest() != rows[test_id]["digest"] or seed != int(rows[test_id]["episode_seed"]):
        raise ValueError(f"{test_id}: cached scenario does not match the set definition")
    return built, seed
```

</details>

<a id="p3_bridge.geometry_record"></a>

#### `geometry_record()`

The map, path and panels, for the run's log.

```python
geometry_record(env) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` | `LiveEnv` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `Dict[str, Any]`

**How it works**

The geometry written to the run's header: the case, start and goal, the boundary polygon, the path
and the panels.

**Used by** [`run_header`](#p3_bridge.run_header)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L376), lines 376–384</sub>

```python
def geometry_record(env: LiveEnv) -> Dict[str, Any]:
    built = env.scenario
    return {"case_id": getattr(built, "case_id", None),
            "encounter_class": getattr(built, "encounter_class", None),
            "start": [env.start_x, env.start_y], "goal": [env.goal_x, env.goal_y],
            "path_start_s": env.path_start_s,
            "boundary_polygon": jsonable(env.boundary_polygon),
            "path": jsonable(np.asarray(env.path.points)),
            "panels": jsonable(env.obstacles)}
```

### 4.5 From telemetry to a sensor frame

<a id="p3_bridge.PoseTransform"></a>

#### `class PoseTransform`

Localisation frame -> map frame: rotate clockwise by `rotation_deg` about the origin, then translate by (dx, dy).

```python
class PoseTransform(rotation_deg=0.0, dx=0.0, dy=0.0)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rotation_deg` | `float` | `0.0` | clockwise rotation from telemetry to map [deg] |
| `dx`, `dy` | `float` | `0.0` | translation after the rotation [m] |

**Example**

```python
>>> PoseTransform(rotation_deg=90.0).apply(0.0, 1.0, 0.0)[2]
90.0
```

**Methods**

| Name | Purpose |
| --- | --- |
| `anchored` | The transform that puts `telemetry_xy` at `map_xy` (Paper 2's origin rule). |
| `turned` | With another rotation, about the vessel: `telemetry_xy` stays where it is on the map. |

**How it works**

Maps the vessel's localisation frame (SLAM's map) onto the scenario's map frame: a clockwise
rotation by θ about the origin, then a shift:

$$x_m = x\cos\theta + y\sin\theta + d_x,\qquad y_m = -x\sin\theta + y\cos\theta + d_y,\qquad \psi_m = \psi + \theta$$

`anchored` builds the transform that puts one telemetry position exactly at one map position. This
is the July rule: the first pose received is placed at the path start.

**Used by** [`p3_parity_replay.decode`](field_bench_tools.md#p3_parity_replay.decode), `p3_stop_tests.map_position_tests`, `p3_stop_tests.correction_tests`, [`udp_live_p3.setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L390"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 390–412 (23 lines)</summary>

```python
@dataclasses.dataclass
class PoseTransform:
    """Localisation frame -> map frame: rotate clockwise by `rotation_deg` about the origin,
    then translate by (dx, dy).  Headings gain `rotation_deg`."""
    rotation_deg: float = 0.0
    dx: float = 0.0
    dy: float = 0.0

    def apply(self, x: float, y: float, heading_deg: float) -> Tuple[float, float, float]:
        a = math.radians(self.rotation_deg)
        xm = float(x) * math.cos(a) + float(y) * math.sin(a) + self.dx
        ym = -float(x) * math.sin(a) + float(y) * math.cos(a) + self.dy
        return xm, ym, (float(heading_deg) + self.rotation_deg) % 360.0

    @classmethod
    def anchored(cls, telemetry_xy, map_xy, rotation_deg: float = 0.0) -> "PoseTransform":
        """The transform that puts `telemetry_xy` at `map_xy` (Paper 2's origin rule)."""
        base = cls(rotation_deg=rotation_deg).apply(telemetry_xy[0], telemetry_xy[1], 0.0)
        return cls(rotation_deg, float(map_xy[0]) - base[0], float(map_xy[1]) - base[1])

    def turned(self, telemetry_xy, rotation_deg: float) -> "PoseTransform":
        """With another rotation, about the vessel: `telemetry_xy` stays where it is on the map."""
        return self.anchored(telemetry_xy, self.apply(telemetry_xy[0], telemetry_xy[1], 0.0)[:2], rotation_deg)
```

</details>

**`turned` and `frame_to_sensor`**

Turns a decoded frame into a `SensorFrame`, applying the conventions of section 3:

1. The scan must have 720 beams. It is rotated so that bin 0 is dead ahead.
2. The pose goes through the transform.
3. The sway's sign is flipped (port positive → starboard positive).
4. `pose_point="sensor"`: if the telemetry pose belongs to the LiDAR, mounted `LIDAR_OFFSET_M`
   ahead of the reference point, the position is moved back along the heading. The sway also loses
   the lever-arm term: a point ahead of the turning centre moves sideways at r·L, so
   $v_{ref} = v_{sensor} - r L$ (r in rad/s). Whether the vessel's pose is the LiDAR's or the hull's
   was a calibration question (O-9); `origin` (default) assumes the hull reference.

<a id="p3_bridge.PoseTransform.turned"></a>

#### `PoseTransform.turned()`

With another rotation, about the vessel: `telemetry_xy` stays where it is on the map.

```python
PoseTransform.turned(telemetry_xy, rotation_deg) -> 'PoseTransform'
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `telemetry_xy` |  | the point that stays in its place, in the telemetry's frame [m] |
| `rotation_deg` | `float` | the new clockwise rotation from telemetry to map [deg] |

**Returns** `'PoseTransform'` – the turned transform

**Example**

```python
>>> t = PoseTransform(0.0, 5.0, 2.0).turned((0.0, 10.0), 90.0)
>>> [round(v, 6) for v in t.apply(0.0, 10.0, 0.0)]
[5.0, 12.0, 90.0]
```

**Used by** [`udp_live_p3.FrameHandler._follow_walls`](#udp_live_p3.FrameHandler._follow_walls)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L410), lines 410–412</sub>

```python
def turned(self, telemetry_xy, rotation_deg: float) -> "PoseTransform":
    """With another rotation, about the vessel: `telemetry_xy` stays where it is on the map."""
    return self.anchored(telemetry_xy, self.apply(telemetry_xy[0], telemetry_xy[1], 0.0)[:2], rotation_deg)
```

<a id="p3_bridge.frame_to_sensor"></a>

#### `frame_to_sensor()`

A decoded `log_parser.BluefinFrame` in the simulator's frame and conventions.

```python
frame_to_sensor(
    frame, transform, lidar_index0_deg=0.0, pose_stale=False, missed_cycles=0,
    pose_point='origin') -> SensorFrame
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `frame` |  |  | the frame of one LiDAR scan with its pose (`BluefinFrame`) |
| `transform` | `PoseTransform` |  | telemetry position to map position (`PoseTransform`); None anchors the first pose at the start |
| `lidar_index0_deg` | `float` | `0.0` | bearing of the scan's first beam [deg], clockwise from the bow |
| `pose_stale` | `bool` | `False` | no new pose arrived for this scan |
| `missed_cycles` | `int` | `0` | decision intervals skipped since the last frame |
| `pose_point` | `str` | `'origin'` | the point the pose belongs to: `origin` (the vessel's reference point) or `sensor` (the LiDAR) |

**Returns** `SensorFrame`

**Raises** `ValueError`

**Used by** [`p3_parity_replay.decode`](field_bench_tools.md#p3_parity_replay.decode), `p3_target_hull_study.log_frames`, [`udp_live_p3.FrameHandler._sensor`](#udp_live_p3.FrameHandler._sensor), `udp_live_p3.StartKey.preview`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L415"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 415–438 (24 lines)</summary>

```python
def frame_to_sensor(frame, transform: PoseTransform, *, lidar_index0_deg: float = 0.0,
                    pose_stale: bool = False, missed_cycles: int = 0, pose_point: str = "origin") -> SensorFrame:
    """A decoded `log_parser.BluefinFrame` in the simulator's frame and conventions.

    `pose_point` names the point the telemetry pose belongs to: "origin", the simulator's
    vessel reference point (the July bridge's assumption), or "sensor", the LiDAR,
    `LIDAR_OFFSET_M` ahead of it on the centreline; a sensor pose is moved back to the
    reference point and its sway freed of the lever arm's `r * offset`.
    """
    lidar = np.asarray(frame.lidar_m, dtype=np.float32)
    if lidar.shape != (cfg.LIDAR_BEAMS,):
        raise ValueError(f"the decoder must emit {cfg.LIDAR_BEAMS} beams, got {lidar.shape}")
    shift = int(round(float(lidar_index0_deg) / cfg.LIDAR_BEAM_RES_DEG))
    ranges = np.roll(lidar, shift).astype(np.float64)
    x, y, h = transform.apply(frame.x_m, frame.y_m, frame.yaw_deg)
    u, v, r = float(frame.u_body_mps), -float(frame.v_body_mps), float(frame.yaw_rate)
    if pose_point == "sensor":
        a = math.radians(h)
        x, y = x - LIDAR_OFFSET_M * math.sin(a), y - LIDAR_OFFSET_M * math.cos(a)
        v -= math.radians(r) * LIDAR_OFFSET_M
    elif pose_point != "origin":
        raise ValueError(f"pose_point {pose_point!r}")
    return SensorFrame(t=float(frame.t_sec), ranges=ranges, pose=(x, y, h), ego=(u, v, r),
                       pose_stale=bool(pose_stale), missed_cycles=int(missed_cycles))
```

</details>

<a id="p3_bridge.missed_cycles"></a>

#### `missed_cycles()`

Number of decision intervals skipped between two frames.

```python
missed_cycles(t_now, t_prev) -> int
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t_now` | `float` | time of this frame [s] |
| `t_prev` | `Optional[float]` | time of the last frame [s]; None for the first |

**Returns** `int`

**Example**

```python
>>> missed_cycles(10.0, 9.5), missed_cycles(10.0, 8.5)
(0, 2)
```

**How it works**

The number of whole decision intervals skipped: the gap divided by 0.5 s, rounded, less one. A
normal 0.5 s gap gives 0, and a 1.0 s gap gives 1.

**Used by** `udp_live_p3.FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L441), lines 441–444</sub>

```python
def missed_cycles(t_now: float, t_prev: Optional[float]) -> int:
    if t_prev is None:
        return 0
    return max(0, int(round((float(t_now) - float(t_prev)) / cfg.UPDATE_RATE)) - 1)
```

### 4.6 The policy

<a id="p3_bridge.sha256_file"></a>

#### `sha256_file()`

The SHA-256 hash of a file.

```python
sha256_file(path) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the file |

**Returns** `str`

**How it works**

Hashes a file in 1 MB blocks, so even a large file never has to fit in memory at once.

**Used by** `Policy.__init__`, [`source_hashes`](#p3_bridge.source_hashes), [`twin.main`](field_trial_analysis.md#twin.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L450), lines 450–455</sub>

```python
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
```

<a id="p3_bridge.Policy"></a>

#### `class Policy`

The deployed checkpoint, refused unless it is the one Paper 3 reports.

```python
class Policy(path=DEFAULT_MODEL, expected_sha256=EXPECTED_MODEL_SHA256)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` | `str` | `DEFAULT_MODEL` | file of the trained policy (`.zip`) |
| `expected_sha256` | `str` | `EXPECTED_MODEL_SHA256` | hash the file must have; None accepts any |

**How it works**

Loads the checkpoint with every safeguard:

1. PyTorch uses one thread (stable timing).
2. The file's hash must equal the expected one: the checkpoint Paper 3 reports, nothing else.
3. The run's `config.json` beside it is read and compared with the code's constants
   (`check_formulation`).
4. The model is loaded with the training code's algorithm table (SAC) on the CPU.
5. Its observation space must have the same keys and shapes as the code's.
6. `EpisodeActor` wraps the model the way evaluation runs it: deterministic actions, and any
   per-episode state handled.

`act` returns the two actions as a float32 array.

**Used by** [`p3_parity_replay.main`](field_bench_tools.md#p3_parity_replay.main), [`p3_timing.main`](field_bench_tools.md#p3_timing.main), [`udp_live_p3.setup`](#udp_live_p3.setup), [`synthetic.main`](field_trial_analysis.md#synthetic.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L458"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 458–482 (25 lines)</summary>

```python
class Policy:
    """The deployed checkpoint, refused unless it is the one Paper 3 reports."""

    def __init__(self, path: str = DEFAULT_MODEL, *, expected_sha256: str = EXPECTED_MODEL_SHA256) -> None:
        torch.set_num_threads(1)
        self.path = os.path.abspath(path)
        self.sha256 = sha256_file(self.path)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError(f"{self.path}: SHA-256 {self.sha256[:8]}..., expected {expected_sha256[:8]}...")
        config_path = os.path.join(os.path.dirname(self.path), "config.json")
        self.config = json.load(open(config_path)) if os.path.exists(config_path) else {}
        self.config_sha256 = sha256_file(config_path) if os.path.exists(config_path) else None
        problems = check_formulation(self.config)
        if problems:
            raise ValueError("the checkpoint's recorded formulation differs from the code: " + "; ".join(problems))
        self.model = tf.ALGORITHMS[self.config.get("algo", "sac")].load(self.path, device="cpu")
        space = obsmod.observation_space(cfg.N_MAX_TARGETS)
        got = {k: tuple(v.shape) for k, v in self.model.observation_space.spaces.items()}
        want = {k: tuple(v.shape) for k, v in space.spaces.items()}
        if got != want:
            raise ValueError(f"policy observation space {got} is not the code's {want}")
        self.actor = tf.EpisodeActor(self.model)

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        return np.asarray(self.actor(obs), dtype=np.float32).reshape(2)
```

</details>

<a id="p3_bridge.check_formulation"></a>

#### `check_formulation()`

The run record against the constants the bridge runs with.

```python
check_formulation(config) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `config` | `Dict` | the run's `config.json` |

**Returns** `List[str]` – one message per difference; empty when all agree

**How it works**

Compares the run record with the constants the bridge runs with:

- the rudder limiter must be off;
- the observation schema and its size (70) must match;
- the propulsion stage and its parameters (delta, floor, ceiling) must match;
- every recorded constant that the code also defines must be equal.

Any difference stops the program at start-up with the list of problems. A wrong constant never
reaches the water.

**Used by** `Policy.__init__`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L485"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 485–504 (20 lines)</summary>

```python
def check_formulation(config: Dict) -> List[str]:
    """The run record against the constants the bridge runs with."""
    problems = []
    if bool(cfg.RUDDER_COMMAND_LIMIT):
        problems.append("RUDDER_COMMAND_LIMIT is on; the bridge issues the command unlimited")
    if not config:
        return problems + ["no config.json beside the checkpoint"]
    if config.get("observation_schema") != cfg.OBSERVATION_SCHEMA_VERSION:
        problems.append(f"observation schema {config.get('observation_schema')!r}")
    if int(config.get("observation_dim", -1)) != 70:
        problems.append(f"observation dim {config.get('observation_dim')!r}")
    if int(config.get("propulsion_stage", -1)) != int(cfg.RPM_STAGE):
        problems.append(f"propulsion stage {config.get('propulsion_stage')!r}, applied {cfg.RPM_STAGE}")
    params = config.get("rpm_stage_params")
    if params is not None and [float(v) for v in params] != [cfg.RPM_DELTA, cfg.RPM_FLOOR, cfg.RPM_CEIL]:
        problems.append(f"rpm stage params {params}, code {[cfg.RPM_DELTA, cfg.RPM_FLOOR, cfg.RPM_CEIL]}")
    for name, value in (config.get("constants") or {}).items():
        if hasattr(cfg, name) and getattr(cfg, name) != value:
            problems.append(f"{name}: run {value!r}, code {getattr(cfg, name)!r}")
    return problems
```

</details>

### 4.7 Command resolution

<a id="p3_bridge.Command"></a>

#### `class Command`

One command to the vessel.

```python
class Command(rudder_pct, rpm, s2, executed, source)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `rudder_pct` | `float` | simulator convention, +-100 |
| `rpm` | `float` | rpm-units; negative under a stop override |
| `s2` | `float` | propulsion command S2 |
| `executed` | `np.ndarray` | the executed action the next observation carries |
| `source` | `str` | "policy", "layer" (active mode), "layer brake", "operator" |

**How it works**

The issued command:

- the rudder in the simulator's convention (±100 %);
- the rpm (negative under a stop);
- the S2 value;
- the **executed action**: the action that the next observation reports as carried out;
- the source of the command: the policy, the layer, the layer's brake, or the operator.

`message()` writes `$CMD,<vessel rudder>,<S2>` with the vessel's rudder sign, and S2 clipped to
[−100, 100].

**Used by** [`resolve_command`](#p3_bridge.resolve_command), `p3_stop_tests.layer_brake_tests`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L510"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 510–523 (14 lines)</summary>

```python
@dataclasses.dataclass
class Command:
    rudder_pct: float           # simulator convention, +-100
    rpm: float                  # rpm-units; negative under a stop override
    s2: float                   # propulsion command S2
    executed: np.ndarray        # the executed action the next observation carries
    source: str                 # "policy", "layer" (active mode), "layer brake", "operator"

    @property
    def vessel_rudder(self) -> float:
        return RUDDER_SIGN * self.rudder_pct

    def message(self) -> str:
        return f"$CMD,{self.vessel_rudder:.2f},{float(np.clip(self.s2, *S2_LIMITS)):.2f}"
```

</details>

<a id="p3_bridge.resolve_command"></a>

#### `resolve_command()`

`ASVLidarEnv.step` from the (filtered) action to the issued command, without physics.

```python
resolve_command(
    action, brake=False, observed_surge=0.0, override_s2=None, source='policy') -> Command
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `action` |  |  | action in [-1, 1]: (rudder, throttle) |
| `brake` | `bool` | `False` | the safety layer asks for a stop (active mode only) |
| `observed_surge` | `float` | `0.0` | measured surge [m/s] |
| `override_s2` | `Optional[float]` | `None` | S2 of the operator's stop [%]; None while it is idle |
| `source` | `str` | `'policy'` | who gives the command, for the log |

**Returns** `Command`

**Raises** `RuntimeError`

**How it works**

This is exactly how the simulator's `step` turns an action into a command, without the physics:

1. Both actions are clipped to [−1, 1].
2. **Rudder** = 100 × a0. The rudder rate limiter must be off, as in training.
3. **Propulsion** = cruise + delta × a1, clipped to [floor, ceiling] (or fixed at cruise when the
   throttle is disabled).
4. **Overrides.** The operator's latch wins when it holds. Otherwise, in active mode, a layer brake
   commands full astern while the measured surge is above the stop speed, and zero below it. An
   override sets S2 directly, and the rpm is derived from it.
5. **Executed action** = the rudder and rpm actually commanded, mapped back to [−1, 1]. Under a
   stop, the observation therefore shows the policy what really happened, as in training.

**Used by** `Bridge.decide`, [`udp_live_p3.zero_command`](#udp_live_p3.zero_command)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L526"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 526–553 (28 lines)</summary>

```python
def resolve_command(action, *, brake: bool = False, observed_surge: float = 0.0,
                    override_s2: Optional[float] = None, source: str = "policy") -> Command:
    """`ASVLidarEnv.step` from the (filtered) action to the issued command, without physics.

    `override_s2` is the operator stop latch's S2 when it holds; otherwise the layer's brake
    (active mode only) commands full astern above the stop speed and zero below it.
    """
    rudder_cmd = float(np.clip(action[0], -1.0, 1.0))
    throttle_cmd = float(np.clip(action[1], -1.0, 1.0))
    if cfg.RUDDER_COMMAND_LIMIT:
        raise RuntimeError("RUDDER_COMMAND_LIMIT is on; the bridge implements the unlimited command only")
    rudder = rudder_cmd * 100.0
    policy_rpm = cfg.CRUISE_RPM if cfg.FIXED_RPM else float(np.clip(
        cfg.CRUISE_RPM + cfg.RPM_DELTA * throttle_cmd, cfg.RPM_FLOOR, cfg.RPM_CEIL))
    override = None if override_s2 is None else float(override_s2)
    if override is not None:
        source = "operator"
    elif brake:
        override = (estop_mod.S2_FULL_ASTERN if float(observed_surge) > cfg.ESTOP_STOP_SPEED else 0.0)
        source = "layer brake"
    if override is None:
        rpm, s2 = policy_rpm, estop_mod.rpm_to_s2(policy_rpm)
    else:
        s2, rpm = float(override), estop_mod.s2_to_rpm(override)
    executed = np.array([np.clip(rudder / 100.0, -1.0, 1.0),
                         np.clip((rpm - cfg.CRUISE_RPM) / max(cfg.RPM_DELTA, 1e-6), -1.0, 1.0)],
                        dtype=np.float32)
    return Command(rudder_pct=rudder, rpm=rpm, s2=s2, executed=executed, source=source)
```

</details>

### 4.8 The safety layer in shadow or active mode

<a id="p3_bridge.SafetyDecision"></a>

#### `class SafetyDecision`

One decision of the safety layer.

```python
class SafetyDecision(out, changed, brake, why, mode, committed, seconds, details, plan)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `out` | `np.ndarray` | the command the layer issues (active) or would issue (shadow) |
| `changed` | `bool` | differs from the policy's (brake included) |
| `brake` | `bool` | the layer asks for a stop |
| `why` | `str` | result of the check |
| `mode` | `str` | state of the layer, `nominal` or `recovery` |
| `committed` | `Optional[int]` | decision index of the stop commitment, if any |
| `seconds` | `float` | run time [s] |
| `details` | `Dict[str, Any]` | diagnostics for the log |
| `plan` | `Optional[np.ndarray]` | the checked plan, one (rudder, throttle) per decision |

**How it works**

One decision of the layer:

- the command it issues (active) or would issue (shadow), and whether that differs from the
  policy's;
- whether it braked, why, and its mode;
- the decision index of a stop commitment;
- its run time, its diagnostics and its planned trajectory.

**Used by** [`SafetyLayer.decide`](#p3_bridge.SafetyLayer.decide), [`p3_parity_replay.simulate`](field_bench_tools.md#p3_parity_replay.simulate)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L559), lines 559–569</sub>

```python
@dataclasses.dataclass
class SafetyDecision:
    out: np.ndarray             # the command the layer issues (active) or would issue (shadow)
    changed: bool               # differs from the policy's (brake included)
    brake: bool
    why: str
    mode: str
    committed: Optional[int]    # decision index of the stop commitment, if any
    seconds: float
    details: Dict[str, Any]
    plan: Optional[np.ndarray]
```

<a id="p3_bridge.SafetyLayer.__init__"></a>

#### `SafetyLayer.__init__()`

Create the layer in its E1 configuration.

```python
SafetyLayer.__init__(mode='shadow') -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `mode` | `str` | `'shadow'` | `shadow` (observe only) or `active` |

**Raises** `ValueError`

**How it works**

Checks that E1's options are still those of the boundary-and-targets trigger, then creates the
filter.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L575), lines 575–586</sub>

```python
def __init__(self, mode: str = "shadow") -> None:
    if mode not in ("shadow", "active"):
        raise ValueError(f"safety mode {mode!r}")
    if dict(safety_estop.BOUNDARY_TARGET_OPTIONS, braking_fallback=False) != E1_OPTIONS:
        raise ValueError("E1's options no longer match the boundary-and-targets trigger")
    self.mode = mode
    self.filter = E1_CLASS(**E1_OPTIONS)
    self._before = None
    self._last: Optional[SafetyDecision] = None
    self.decisions = 0
    self.changes = 0
    self.first_change: Optional[int] = None
```

<a id="p3_bridge.SafetyLayer.decide"></a>

#### `SafetyLayer.decide()`

One decision on the environment's current perception (as `env.step` calls it).

```python
SafetyLayer.decide(env, action) -> SafetyDecision
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** `SafetyDecision`

**How it works**

1. It saves a copy of the layer's own actuator model before deciding (needed in `issued`).
2. It runs the filter on the environment's current perception and the policy's action, and times
   it.
3. The brake flag is read from the environment. In **shadow** mode it is cleared at once: nothing
   the layer decides is acted on.
4. It packs the result and keeps counts: decisions, changes, and the first decision at which it
   would have intervened.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L588"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 588–608 (21 lines)</summary>

```python
def decide(self, env, action) -> SafetyDecision:
    """One decision on the environment's current perception (as `env.step` calls it)."""
    self._before = copy.deepcopy(self.filter.actuators)
    start = time.perf_counter()
    out, changed = self.filter.filter(env, action)
    seconds = time.perf_counter() - start
    brake = bool(getattr(env, "_v2_brake", False))
    if self.mode == "shadow":
        env._v2_brake = False                # never acted on
    last = self.filter.last
    decision = SafetyDecision(
        out=np.asarray(out, dtype=np.float32).reshape(2).copy(), changed=bool(changed), brake=brake,
        why=str(last.get("why", "idle")), mode=str(last.get("mode", "idle")),
        committed=self.filter.estop_committed_decision, seconds=seconds, details=last,
        plan=None if getattr(self.filter, "plan", None) is None else np.array(self.filter.plan))
    if decision.changed and self.first_change is None:
        self.first_change = self.decisions
    self.decisions += 1
    self.changes += int(decision.changed)
    self._last = decision
    return decision
```

</details>

<a id="p3_bridge.SafetyLayer.issued"></a>

#### `SafetyLayer.issued()`

The command that went out after this decision (`env.step`'s issued-command call).

```python
SafetyLayer.issued(env, rudder_pct, rpm) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `rudder_pct` | `float` | issued rudder [%], simulator sign |
| `rpm` | `float` | issued propeller command [rpm-units], negative astern |

**How it works**

Tells the layer what command actually went out, as the simulator's `step` does after every
decision.

In shadow mode the layer may have proposed a different rudder than the one sent (the policy's).
The layer models its own rudder actuator, so that model must follow the command really issued.
The actuator state is therefore restored to its copy from before the decision, and advanced with
the issued rudder instead.

The layer's plan memory and its stop commitment stay its own. Once it would have stopped, it keeps
believing it stopped, as it would on the water.

**Used by** `Bridge.decide`, [`shadow_inline`](#p3_bridge.shadow_inline), [`p3_parity_replay.simulate`](field_bench_tools.md#p3_parity_replay.simulate)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L610), lines 610–618</sub>

```python
def issued(self, env, rudder_pct: float, rpm: float) -> None:
    """The command that went out after this decision (`env.step`'s issued-command call)."""
    rudder = float(rudder_pct) / 100.0
    if (self.mode == "shadow" and self._last is not None
            and abs(rudder - float(self._last.out[0])) > 1e-9):
        # The layer's model of its own rudder follows the command issued, not its proposal.
        self.filter.actuators = copy.deepcopy(self._before)
        self.filter.actuators.issue(env, rudder)
    self.filter.observe_issued_command(rudder, float(rpm))
```

### 4.9 The bridge and the shadow runner

**`Decision` and `Bridge`**

`Bridge.decide` is the whole decision for one sensor frame:

1. **Observation.** On the first frame the environment is started (`begin`). On every later frame,
   the next observation is built with the previous decision's executed action (`observe`).
2. **Policy.** The action is computed from the observation.
3. **Active layer** (only if given): the layer may change the action or brake.
4. **Command**, resolved as in section 4.7, with the operator's override if the latch holds.
5. **The live program's last word** (`adjust`, only if given): the command may be replaced, by the pause
   or by the limit on the layer's braking (section 7.5). The simulator has no such step, so the parity
   checks run without it.
6. In active mode the layer is told about the issued command.
7. The executed action is kept for the next observation. The time of each part is recorded.

Shadow mode does **not** go through here. The shadow layer reads the same inputs after the command
has gone, so its run time (up to about 1 s on hard decisions) never delays a command.

<a id="p3_bridge.Decision"></a>

#### `class Decision`

Everything about one decision.

```python
class Decision(k, sensor, executed_prev, obs, action, command, safety, seconds)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `k` | `int` | number of the decision |
| `sensor` | `SensorFrame` | the sensor input (`SensorFrame`) |
| `executed_prev` | `np.ndarray` | command issued before this decision, in [-1, 1]: (rudder, throttle) |
| `obs` | `Dict[str, np.ndarray]` | the observation, by branch |
| `action` | `np.ndarray` | action in [-1, 1]: (rudder, throttle) |
| `command` | `Command` | the command issued (`Command`) |
| `safety` | `Optional[SafetyDecision]` | the safety layer's decision, or None |
| `seconds` | `Dict[str, float]` | run time of each part [s] |

**Used by** `Bridge.decide`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L624), lines 624–633</sub>

```python
@dataclasses.dataclass
class Decision:
    k: int
    sensor: SensorFrame
    executed_prev: np.ndarray
    obs: Dict[str, np.ndarray]
    action: np.ndarray
    command: Command
    safety: Optional[SafetyDecision]
    seconds: Dict[str, float]
```

<a id="p3_bridge.Bridge"></a>

#### `class Bridge`

Perception, policy and command for each sensor frame.

```python
class Bridge(built, policy, seed=None, layer=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `policy` | `Policy` |  | the deployed policy (`Policy`) |
| `seed` | `Optional[int]` | `None` | seed of the random numbers |
| `layer` | `Optional[SafetyLayer]` | `None` | the safety layer (`SafetyLayer`), or None |

**Used by** [`p3_parity_replay.replay`](field_bench_tools.md#p3_parity_replay.replay), `p3_stop_tests.key_tests`, [`p3_timing.timed_pass`](field_bench_tools.md#p3_timing.timed_pass), [`udp_live_p3.warm_up`](#udp_live_p3.warm_up), [`udp_live_p3.setup`](#udp_live_p3.setup) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L636"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 636–685 (50 lines)</summary>

```python
class Bridge:
    """Perception, policy and command for each sensor frame.

    `layer` given in active mode puts E1 between the policy and the command.  Shadow mode
    does not pass through here: the shadow layer reads the bridge's environment after the
    command has gone (`ShadowRunner` or `shadow_inline`), so its run time never delays it.
    """

    def __init__(self, built, policy: Policy, *, seed: Optional[int] = None,
                 layer: Optional[SafetyLayer] = None) -> None:
        if layer is not None and layer.mode != "active":
            raise ValueError("only an active layer sits in the command path")
        self.built = built
        self.seed = seed
        self.policy = policy
        self.layer = layer
        self.env = LiveEnv()
        self.executed = np.zeros(2, dtype=np.float32)
        self.k = 0

    def decide(self, sensor: SensorFrame, *, override_s2: Optional[float] = None,
               adjust: Optional[Callable[[Command], Command]] = None) -> Decision:
        """`adjust`: the live program's last word on the command (its pause, its limit on the layer's
        braking), before the layer and the next observation are told what was issued.  The simulator
        has no such step, and without it the decision is the simulator's (`p3_parity_replay.py`)."""
        t0 = time.perf_counter()
        executed_prev = self.executed.copy()
        obs = (self.env.begin(self.built, sensor, seed=self.seed) if self.k == 0
               else self.env.observe(sensor, executed_prev))
        t1 = time.perf_counter()
        action = self.policy.act(obs)
        t2 = time.perf_counter()
        safety, out, brake = None, action, False
        if self.layer is not None:
            safety = self.layer.decide(self.env, action)
            out, brake = safety.out, safety.brake
        t3 = time.perf_counter()
        command = resolve_command(out, brake=brake, observed_surge=self.env._observed_surge,
                                  override_s2=override_s2,
                                  source="layer" if safety is not None and safety.changed else "policy")
        if adjust is not None:
            command = adjust(command)
        if self.layer is not None:
            self.layer.issued(self.env, command.rudder_pct, command.rpm)
        self.executed = command.executed.copy()
        seconds = {"observation": t1 - t0, "policy": t2 - t1, "layer_active": t3 - t2,
                   "command": time.perf_counter() - t3}
        decision = Decision(self.k, sensor, executed_prev, obs, action, command, safety, seconds)
        self.k += 1
        return decision
```

</details>

<a id="p3_bridge.ShadowRunner"></a>

#### `class ShadowRunner`

E1 in shadow from decision inputs: its own `LiveEnv`, fed the bridge's frames.

```python
class ShadowRunner(built, seed=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `seed` | `Optional[int]` | `None` | seed of the random numbers |

**How it works**

The shadow layer with its own `LiveEnv`, fed the bridge's frames and actions. Perception is
deterministic, so the same inputs give the same environment state. The runner's observation is
compared with the bridge's, and any difference is reported (`obs_matches_bridge`).

**Used by** [`shadow_worker`](#p3_bridge.shadow_worker), [`p3_parity_replay.replay_worker_path`](field_bench_tools.md#p3_parity_replay.replay_worker_path), `p3_shadow_replay.RunnerShadow.__init__`, [`p3_shadow_replay.offline_from_log`](field_bench_tools.md#p3_shadow_replay.offline_from_log)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L688"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 688–711 (24 lines)</summary>

```python
class ShadowRunner:
    """E1 in shadow from decision inputs: its own `LiveEnv`, fed the bridge's frames.

    The bridge's worker process and the offline replay of a decision log both run this.
    Perception is deterministic, so its environment holds the bridge's state exactly; `obs`
    given is checked against its own.
    """

    def __init__(self, built, *, seed: Optional[int] = None) -> None:
        self.built, self.seed = built, seed
        self.env = LiveEnv()
        self.layer = SafetyLayer("shadow")
        self.k = 0

    def process(self, sensor: SensorFrame, executed_prev, action, rudder_pct: float, rpm: float,
                obs: Optional[Dict[str, np.ndarray]] = None) -> Tuple[SafetyDecision, bool, float]:
        start = time.perf_counter()
        mine = (self.env.begin(self.built, sensor, seed=self.seed) if self.k == 0
                else self.env.observe(sensor, executed_prev))
        perceive = time.perf_counter() - start
        same = obs is None or obs_equal(mine, obs)
        decision = shadow_inline(self.layer, self.env, action, rudder_pct, rpm)
        self.k += 1
        return decision, same, perceive
```

</details>

<a id="p3_bridge.shadow_inline"></a>

#### `shadow_inline()`

The shadow layer's decision on the environment's current perception, then the issued command it is told about (the order of `env.step`).

```python
shadow_inline(layer, env, action, rudder_pct, rpm) -> SafetyDecision
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `layer` | `SafetyLayer` | the safety layer (`SafetyLayer`), or None |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` |  | action in [-1, 1]: (rudder, throttle) |
| `rudder_pct` | `float` | issued rudder [%], simulator sign |
| `rpm` | `float` | issued propeller command [rpm-units], negative astern |

**Returns** `SafetyDecision`

**How it works**

The layer's decision, then the issued command it is told about: the order of the simulator's `step`.

**Used by** `ShadowRunner.process`, [`p3_parity_replay.replay`](field_bench_tools.md#p3_parity_replay.replay), [`p3_timing.timed_pass`](field_bench_tools.md#p3_timing.timed_pass), `udp_live_p3.InlineShadow.__call__`, [`synthetic.bridge_logs`](field_trial_analysis.md#synthetic.bridge_logs)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L714), lines 714–719</sub>

```python
def shadow_inline(layer: SafetyLayer, env, action, rudder_pct: float, rpm: float) -> SafetyDecision:
    """The shadow layer's decision on the environment's current perception, then the issued
    command it is told about (the order of `env.step`)."""
    decision = layer.decide(env, action)
    layer.issued(env, rudder_pct, rpm)
    return decision
```

<a id="p3_bridge.shadow_worker"></a>

#### `shadow_worker()`

Worker process: the shadow layer off the control path, one record per decision.

```python
shadow_worker(inbox, path, built, seed, header, outbox=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `inbox` |  |  | queue with one item per decision, None to finish |
| `path` | `str` |  | the log file to write |
| `built` |  |  | the generated episode (`Scenario`) |
| `seed` | `Optional[int]` |  | seed of the random numbers |
| `header` | `Dict` |  | first line of that log |
| `outbox` |  | `None` | queue for messages to the bridge, or None |

**How it works**

The function run in a separate process (section 7.3):

1. It installs the stopping table and builds the runner, then says `ready`.
2. It writes a header line, then one record per decision: the layer's decision, whether the
   observations matched, and the timings. `queue_wait` is how long the item waited in the queue;
   `behind_frame` is how far the layer is behind the bridge.
3. It sends a short summary of each decision back for the window. A `None` in the queue ends the
   worker, which then reports its totals.
4. Ctrl+C and a closed terminal reach this process too. It ignores them and lets the bridge end it
   once the queue is empty. If the bridge was killed, the worker notices within 5 s that its parent
   is gone and ends.

`time.time()` is used for the times that cross processes, because it is the same clock in every
process.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L722"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 722–768 (47 lines)</summary>

```python
def shadow_worker(inbox, path: str, built, seed: Optional[int], header: Dict, outbox=None) -> None:
    """Worker process: the shadow layer off the control path, one record per decision.

    `inbox` carries one dict per decision (`shadow_item`) and None to finish; `outbox`, if
    given, receives "ready" once loaded and a short summary per decision for the display.
    `t_queued` is `time.time()`, comparable across processes.  Ctrl+C or a closed terminal reaches
    this process too: it is left to the bridge, which ends the worker once its queue is empty.
    """
    for name in ("SIGINT", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.SIG_IGN)
    table = use_stopping_table()
    runner = ShadowRunner(built, seed=seed)
    if outbox is not None:
        outbox.put({"type": "ready", "stopping_table": table})
    with open(path, "a", encoding="utf-8", buffering=1) as out:
        out.write(json.dumps(jsonable(dict(header, type="shadow_header")), allow_nan=False) + "\n")
        while True:
            try:
                item = inbox.get(timeout=5.0)
            except queue.Empty:
                parent = multiprocessing.parent_process()
                if parent is not None and not parent.is_alive():
                    break                           # the bridge was killed: do not stay behind
                continue
            if item is None:
                break
            received = time.time()
            decision, same, perceive = runner.process(
                item["sensor"], item["executed_prev"], item["action"], item["rudder_pct"], item["rpm"],
                obs=item.get("obs"))
            record = {"type": "shadow", "run_id": header.get("run_id"), "k": item["k"],
                      "t_frame": item["sensor"].t, "obs_matches_bridge": bool(same),
                      "seconds": {"perception": perceive, "layer": decision.seconds,
                                  "queue_wait": max(0.0, received - float(item.get("t_queued", received))),
                                  "behind_frame": time.time() - float(item.get("t_queued", received))},
                      "safety": safety_record(decision, compact=bool(header.get("compact", True)))}
            out.write(json.dumps(jsonable(record), allow_nan=False) + "\n")
            if outbox is not None:
                outbox.put({"type": "shadow", "k": item["k"], "why": decision.why, "changed": decision.changed,
                            "brake": decision.brake, "committed": decision.committed,
                            "t_star": decision.details.get("estop_t_star"), "seconds": decision.seconds,
                            "obs_matches_bridge": bool(same)})
    if outbox is not None:
        outbox.put({"type": "done", "decisions": runner.layer.decisions, "changes": runner.layer.changes,
                    "first_change": runner.layer.first_change,
                    "committed": runner.layer.filter.estop_committed_decision})
```

</details>

<a id="p3_bridge.shadow_item"></a>

#### `shadow_item()`

What the shadow worker needs from one bridge decision (and the observation to check).

```python
shadow_item(decision) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `decision` | `'Decision'` | one decision with its inputs and outputs (`Decision`) |

**Returns** `Dict[str, Any]`

**How it works**

What the worker needs from one decision: the sensor frame, the previous executed action, the
policy's action, the issued rudder and rpm, the observation to compare with, and the time it was
queued.

**Used by** `udp_live_p3.WorkerShadow.__call__`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L771), lines 771–776</sub>

```python
def shadow_item(decision: "Decision") -> Dict[str, Any]:
    """What the shadow worker needs from one bridge decision (and the observation to check)."""
    c = decision.command
    return {"k": decision.k, "sensor": decision.sensor, "executed_prev": decision.executed_prev,
            "action": decision.action, "rudder_pct": c.rudder_pct, "rpm": c.rpm, "obs": decision.obs,
            "t_queued": time.time()}
```

### 4.10 Logging helpers

<a id="p3_bridge.jsonable"></a>

#### `jsonable()`

JSON-ready copy: arrays to lists, non-finite floats to strings, dataclasses to dicts.

```python
jsonable(value)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `value` | any value |

**Returns** the copy

**Example**

```python
>>> jsonable({"a": np.array([1.0, float("inf")])})
{'a': [1.0, 'inf']}
```

**How it works**

Makes any value writable as JSON:

- dictionaries, lists and dataclasses are converted recursively;
- arrays become lists;
- infinite and not-a-number floats become strings (JSON has no such numbers);
- anything else becomes its text representation.

**Used by** [`geometry_record`](#p3_bridge.geometry_record), [`shadow_worker`](#p3_bridge.shadow_worker), [`perception_record`](#p3_bridge.perception_record), [`safety_record`](#p3_bridge.safety_record), [`constants_record`](#p3_bridge.constants_record) and 15 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L782"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 782–796 (15 lines)</summary>

```python
def jsonable(value):
    """JSON-ready copy: arrays to lists, non-finite floats to strings, dataclasses to dicts."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)
```

</details>

**`without_keys`, `obs_equal`, `obs_record`, `track_record` and `perception_record`**

- `without_keys` drops the bulky diagnostic keys.
- `obs_equal` compares two observations key by key, exactly.
- `obs_record` writes an observation as lists of floats.
- `track_record` writes one tracked object: identifier, position, velocity, speed, course, whether
  it is confirmed and dynamic, and its hit, miss and age counts.
- `perception_record` writes all tracks and every encounter context. The context fields ending in
  `_true` (ground truth, which exists only in simulation) are left out.

<a id="p3_bridge.without_keys"></a>

#### `without_keys()`

A copy of a nested dictionary without some keys.

```python
without_keys(value, drop)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `value` |  | the dictionary |
| `drop` | `Sequence[str]` | the keys to leave out |

**Returns** the copy

**Example**

```python
>>> without_keys({"a": 1, "b": {"c": 2, "d": 3}}, ["c"])
{'a': 1, 'b': {'d': 3}}
```

**Used by** [`safety_record`](#p3_bridge.safety_record), [`p3_parity_replay.comparable`](field_bench_tools.md#p3_parity_replay.comparable)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L799), lines 799–802</sub>

```python
def without_keys(value, drop: Sequence[str]):
    if isinstance(value, dict):
        return {k: without_keys(v, drop) for k, v in value.items() if k not in drop}
    return value
```

<a id="p3_bridge.obs_equal"></a>

#### `obs_equal()`

Are two observations exactly equal?

```python
obs_equal(a, b) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `a`, `b` | `Dict[str, np.ndarray]` | the two observations |

**Returns** `bool`

**Used by** `ShadowRunner.process`, [`p3_parity_replay.compare`](field_bench_tools.md#p3_parity_replay.compare)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L805), lines 805–806</sub>

```python
def obs_equal(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> bool:
    return set(a) == set(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
```

<a id="p3_bridge.obs_record"></a>

#### `obs_record()`

An observation as plain lists.

```python
obs_record(obs) -> Dict[str, List[float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `obs` | `Dict[str, np.ndarray]` | one observation: the arrays of its branches by name |

**Returns** `Dict[str, List[float]]`

**Used by** [`decision_record`](#p3_bridge.decision_record), [`p3_parity_replay.compare_trace`](field_bench_tools.md#p3_parity_replay.compare_trace)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L809), lines 809–810</sub>

```python
def obs_record(obs: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    return {k: np.asarray(v, dtype=np.float32).tolist() for k, v in obs.items()}
```

<a id="p3_bridge.track_record"></a>

#### `track_record()`

One track as plain values.

```python
track_record(track, dynamic_ids) -> Dict[str, Any]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `track` | the track (`Track`) |
| `dynamic_ids` | ids of the tracks that count as moving |

**Returns** `Dict[str, Any]`

**Used by** [`perception_record`](#p3_bridge.perception_record)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L813), lines 813–817</sub>

```python
def track_record(track, dynamic_ids) -> Dict[str, Any]:
    return {"id": int(track.id), "position": track.position.tolist(), "velocity": track.velocity.tolist(),
            "speed": track.speed, "course_deg": track.course_deg, "confirmed": bool(track.confirmed),
            "dynamic": int(track.id) in dynamic_ids, "hits": int(track.hits), "misses": int(track.misses),
            "age": int(track.age), "fit_heading_deg": track.last_fit_heading_deg}
```

<a id="p3_bridge.perception_record"></a>

#### `perception_record()`

The tracker's tracks and the encounter contexts of this decision (truth fields are empty in the field and left out).

```python
perception_record(env) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` | `LiveEnv` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `Dict[str, Any]`

**Used by** `udp_live_p3.FrameHandler._handle`, [`synthetic.bridge_logs`](field_trial_analysis.md#synthetic.bridge_logs)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L820), lines 820–831</sub>

```python
def perception_record(env: LiveEnv) -> Dict[str, Any]:
    """The tracker's tracks and the encounter contexts of this decision (truth fields are
    empty in the field and left out)."""
    dynamic = {int(t.id) for t in env.tracks}
    contexts = {}
    for tid, ctx in env.encounter_contexts.items():
        fields = {f.name: getattr(ctx, f.name) for f in dataclasses.fields(ctx)
                  if not f.name.endswith("_true")}
        contexts[str(tid)] = jsonable(fields)
    return {"tracks": [track_record(t, dynamic) for t in env.tracker.tracks],
            "contexts": contexts, "pose_stale": bool(env.pose_stale),
            "estimated_pose": list(env.estimated_pose()), "measured_ego": list(env._measured_ego())}
```

**`safety_record` and `decision_record`**

One line of `decisions.jsonl`:

- the sensor input (ranges, pose, ego, staleness, missed cycles);
- the previous executed action;
- the full observation and the action;
- the command (simulator values, vessel rudder, S2, source, executed action, message text);
- the timings.

The perception and safety parts are filled in by the caller.

With `--target-hull` the line also has `target_hull`: the target's state and the hull's pose, every static square's state and place, and the
beams changed by the drawing. The ranges of the sensor input stay the measured ones. `logged_sensor` gives the drawn scan back, and
`target_hull.shapes` the drawn shapes.

<a id="p3_bridge.safety_record"></a>

#### `safety_record()`

A decision of the safety layer as plain values.

```python
safety_record(decision, compact=True) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decision` | `SafetyDecision` |  | the layer's decision (`SafetyDecision`) |
| `compact` | `bool` | `True` | leave out the layer's bulky diagnostics |

**Returns** `Dict[str, Any]`

**Used by** [`shadow_worker`](#p3_bridge.shadow_worker), `p3_shadow_replay.RunnerShadow.__call__`, [`p3_shadow_replay.offline_from_log`](field_bench_tools.md#p3_shadow_replay.offline_from_log), `udp_live_p3.InlineShadow.__call__`, `udp_live_p3.FrameHandler._handle` and 1 more

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L834), lines 834–839</sub>

```python
def safety_record(decision: SafetyDecision, *, compact: bool = True) -> Dict[str, Any]:
    details = without_keys(decision.details, COMPACT_DROP) if compact else decision.details
    return {"why": decision.why, "mode": decision.mode, "changed": decision.changed,
            "brake": decision.brake, "out": decision.out.tolist(), "committed": decision.committed,
            "estop_t_star": details.get("estop_t_star"), "checked_clearance": details.get("checked_clearance"),
            "seconds": decision.seconds, "plan": decision.plan, "details": jsonable(details)}
```

<a id="p3_bridge.decision_record"></a>

#### `decision_record()`

A decision as one line of `decisions.jsonl`.

```python
decision_record(decision, run_id) -> Dict[str, Any]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `decision` | `Decision` | one decision with its inputs and outputs (`Decision`) |
| `run_id` | `str` | name of the run |

**Returns** `Dict[str, Any]`

**Used by** `udp_live_p3.FrameHandler._handle`, [`synthetic.bridge_logs`](field_trial_analysis.md#synthetic.bridge_logs)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L842"><code>field_deployment/DYNAMIC/p3_bridge.py</code></a>, lines 842–854 (13 lines)</summary>

```python
def decision_record(decision: Decision, *, run_id: str) -> Dict[str, Any]:
    c = decision.command
    s = decision.sensor
    return {"type": "decision", "run_id": run_id, "k": decision.k, "t_frame": s.t,
            "sensor": {"ranges": np.asarray(s.ranges, dtype=np.float64).tolist(), "pose": list(s.pose),
                       "ego": list(s.ego), "pose_stale": bool(s.pose_stale), "missed_cycles": int(s.missed_cycles)},
            "executed_prev": decision.executed_prev.tolist(),
            "observation": obs_record(decision.obs),
            "action": decision.action.tolist(),
            "command": {"rudder_pct": c.rudder_pct, "rpm": c.rpm, "s2": c.s2, "vessel_rudder": c.vessel_rudder,
                        "source": c.source, "executed": c.executed.tolist(), "message": c.message()},
            "perception": None, "safety": None,
            "seconds": dict(decision.seconds)}
```

</details>

**`logged_sensor`, `source_hashes`, `git_head`, `constants_record` and `run_header`**

The first line of every run log. It records:

- the model (path and hashes) and the safety configuration;
- the constants that define the formulation;
- the geometry;
- the repository version (`git_head`) and the SHA-256 of every Python source file in the
  simulator and the field folder.

A run can therefore be traced to the exact code and model that produced it.

<a id="p3_bridge.logged_sensor"></a>

#### `logged_sensor()`

The sensor frame of a logged decision, with the target's hull and the static squares, if drawn.

```python
logged_sensor(record) -> SensorFrame
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `record` | `Dict[str, Any]` | one decision of `decisions.jsonl` |

**Returns** `SensorFrame` – the sensor frame (`SensorFrame`), with the target's hull and the static squares, if drawn

**Used by** [`p3_shadow_replay.offline_from_log`](field_bench_tools.md#p3_shadow_replay.offline_from_log), `p3_stop_tests.hull_tests`

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L857), lines 857–866</sub>

```python
def logged_sensor(record: Dict[str, Any]) -> SensorFrame:
    """The sensor frame of a logged decision, with the target's hull and the static squares, if drawn."""
    s, hull = record["sensor"], record.get("target_hull") or {}
    ranges = np.asarray(s["ranges"], dtype=np.float64)
    drawn = None
    if hull.get("beam_index") is not None:
        drawn = ranges.copy()
        drawn[hull["beam_index"]] = hull["beam_range"]
    return SensorFrame(t=record["t_frame"], ranges=ranges, pose=tuple(s["pose"]), ego=tuple(s["ego"]),
                       pose_stale=bool(s["pose_stale"]), missed_cycles=int(s["missed_cycles"]), drawn=drawn)
```

<a id="p3_bridge.source_hashes"></a>

#### `source_hashes()`

The SHA-256 hash of every source file the bridge uses.

```python
source_hashes() -> Dict[str, str]
```

**Returns** `Dict[str, str]`

**Used by** [`run_header`](#p3_bridge.run_header), [`udp_live_p3.setup`](#udp_live_p3.setup), [`synthetic.main`](field_trial_analysis.md#synthetic.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L869), lines 869–879</sub>

```python
def source_hashes() -> Dict[str, str]:
    out = {}
    for base in (SIM_SRC, HERE):
        for root, _dirs, files in os.walk(base):
            if "__pycache__" in root:
                continue
            for name in sorted(files):
                if name.endswith(".py"):
                    path = os.path.join(root, name)
                    out[os.path.relpath(path, os.path.dirname(SIM_ROOT)).replace(os.sep, "/")] = sha256_file(path)
    return out
```

<a id="p3_bridge.git_head"></a>

#### `git_head()`

The commit of the repository, or `unknown`.

```python
git_head() -> str
```

**Returns** `str`

**Used by** [`run_header`](#p3_bridge.run_header), [`p3_parity_replay.main`](field_bench_tools.md#p3_parity_replay.main), [`p3_shadow_replay.main`](field_bench_tools.md#p3_shadow_replay.main), [`p3_timing.main`](field_bench_tools.md#p3_timing.main), [`udp_live_p3.setup`](#udp_live_p3.setup) and 1 more

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L882), lines 882–887</sub>

```python
def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"
```

<a id="p3_bridge.constants_record"></a>

#### `constants_record()`

The constants that define the observation and the commands.

```python
constants_record() -> Dict[str, Any]
```

**Returns** `Dict[str, Any]`

**Used by** [`run_header`](#p3_bridge.run_header)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L890), lines 890–895</sub>

```python
def constants_record() -> Dict[str, Any]:
    names = ("UPDATE_RATE", "CRUISE_RPM", "RPM_STAGE", "RPM_DELTA", "RPM_FLOOR", "RPM_CEIL", "FIXED_RPM",
             "RUDDER_COMMAND_LIMIT", "ESTOP_STOP_SPEED", "LIDAR_BEAMS", "LIDAR_RANGE", "LIDAR_MIN_RANGE",
             "LIDAR_AFT_MASK_HALF_DEG", "LIDAR_SECTORS", "BOUNDARY_RAYS", "MOTION_CLASSIFIER",
             "OBSERVATION_SCHEMA_VERSION", "N_MAX_TARGETS", "EGO_SPEED_NOISE")
    return {n: jsonable(getattr(cfg, n, None)) for n in names}
```

<a id="p3_bridge.run_header"></a>

#### `run_header()`

The first line of a run's log.

```python
run_header(run_id, policy, env, safety, extra=None) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_id` | `str` |  | name of the run |
| `policy` | `Policy` |  | the deployed policy (`Policy`) |
| `env` | `LiveEnv` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `safety` | `str` |  | safety mode: `shadow`, `active` or `off` |
| `extra` | `Optional[Dict]` | `None` | further entries |

**Returns** `Dict`

**Used by** `udp_live_p3.FrameHandler._handle`, [`synthetic.bridge_logs`](field_trial_analysis.md#synthetic.bridge_logs)

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L898), lines 898–905</sub>

```python
def run_header(*, run_id: str, policy: Policy, env: LiveEnv, safety: str, extra: Optional[Dict] = None) -> Dict:
    return jsonable({
        "type": "header", "run_id": run_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"path": policy.path, "sha256": policy.sha256, "config_sha256": policy.config_sha256},
        "safety": {"mode": safety, "class": f"{E1_CLASS.__module__}.{E1_CLASS.__name__}", "options": E1_OPTIONS},
        "constants": constants_record(), "geometry": geometry_record(env),
        "git_head": (extra or {}).get("git_head") or git_head(),
        "source_sha256": (extra or {}).get("source_sha256") or source_hashes(), **(extra or {})})
```

Run as a program, the module only builds (and then checks) the stopping table.

<sub>Source: [`field_deployment/DYNAMIC/p3_bridge.py`](../asv-lidar/field_deployment/DYNAMIC/p3_bridge.py#L908), lines 908–916</sub>

```python
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="p3_bridge utilities")
    ap.add_argument("--build-stopping-table", action="store_true",
                    help=f"precompute stopping._profile for 0..{STOPPING_TABLE_MAX_CMPS} cm/s (a few minutes)")
    ap.add_argument("--max-cmps", type=int, default=STOPPING_TABLE_MAX_CMPS)
    cli = ap.parse_args()
    if cli.build_stopping_table:
        print(build_stopping_table(max_cmps=cli.max_cmps))
        print(use_stopping_table(spot_checks=5))
```

---

## 5. Kept from the July bridge (`p3_link.py`)

`udp_live_p3.py` uses two pieces of the July 2026 bridge (`udp_live_rl.py`, kept as it was flown in
`../STATIC/`). They are copied unchanged into `p3_link.py`, so the Paper 3 folder holds no July
module and the bridge does not import the July bridge's display, model and test-case files.

The stop latch is imported from the simulator's source (section 6), appended to the path so the
field folder's own modules keep precedence. The policy's S2 is 0 to 100 (forward only); only the
latch can command down to full astern (−100).

<sub>Source: [`field_deployment/DYNAMIC/p3_link.py`](../asv-lidar/field_deployment/DYNAMIC/p3_link.py#L24), lines 24–35</sub>

```python
# The stop latch is imported from the simulator's source, not copied: it has no
# simulator dependency, and one implementation is the only way the stop a policy
# was trained around is the stop the vessel performs.  Appended to the path, so
# every module of this directory keeps precedence.
_SIM_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", "static_dynamic_obstacles", "src"))
if _SIM_SRC not in sys.path:
    sys.path.append(_SIM_SRC)
import emergency_stop as estop_mod  # noqa: E402

S2_MAX_CMD = 100.0    # policy propulsion command S2 range: 0-100 (forward only)
S2_ESTOP_FLOOR = estop_mod.S2_FULL_ASTERN        # -100
```

### 5.1 Pose pairing: `PoseSync`

**Problem.** The decoder makes a frame when the LiDAR line arrives and gives it the pose it last
saw. The vessel sends each cycle's pose line a few milliseconds before or after the LiDAR line. On
the cycles where the pose came second (443 of 1,085 in July), the policy acted on the previous
cycle's pose, 0.5 s old.

**Rule.** A frame waits for a pose stamped within `POSE_MATCH_S` (0.1 s) of it. If none comes
within `POSE_WAIT_S` (0.3 s) of wall time, it goes ahead with the old pose and is counted stale. A
lost pose line therefore costs one stale frame, never a stalled controller.

<sub>Source: [`field_deployment/DYNAMIC/p3_link.py`](../asv-lidar/field_deployment/DYNAMIC/p3_link.py#L37), lines 37–44</sub>

```python
# Pose/LiDAR pairing.  Telemetry sends one pose line and one LiDAR line per
# 0.5 s cycle, stamped a few milliseconds apart and arriving in either order;
# the previous cycle's pose is 0.5 s off.  0.1 s separates the two with margin.
POSE_MATCH_S = 0.10
# Wall time a frame may wait for its pose line before it is used with the
# latched pose and counted stale -- a lost pose line costs one stale frame, not
# a stalled controller.
POSE_WAIT_S = 0.30
```

<a id="p3_link.PoseSync"></a>

#### `class PoseSync`

Pair each LiDAR frame with its own pose line before the policy sees it.

```python
class PoseSync(decoder, enabled=True, match_s=POSE_MATCH_S, wait_s=POSE_WAIT_S)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decoder` |  |  | the line decoder (`BluefinStreamDecoder`) |
| `enabled` | `bool` | `True` | hold a scan until its pose arrives; False passes it on at once |
| `match_s` | `float` | `POSE_MATCH_S` | largest time between a scan and its pose [s] |
| `wait_s` | `float` | `POSE_WAIT_S` | longest wait for the pose [s] |

**How it works**

- `_matches`: the decoder's latest pose time is within 0.1 s of the frame's time.
- `_with_latest_pose`: a copy of the frame with the decoder's latest pose and velocity.
  `dataclasses.replace` copies a dataclass with some fields changed.
- `_account`: counts the release (and whether it was stale), and records how long the frame waited
  and how old its pose is.
- `push(line, now)` feeds one line to the decoder, then:
  - **sync off:** every frame is released at once, and its freshness is still recorded, so both
    modes can be compared from the logs;
  - **a new frame:** a frame still held is discarded (`superseded`). The new frame is released at
    once if its pose already matches, otherwise it is held;
  - **a new pose while a frame is held:** if the pose matches, the held frame is released with it
    (fresh);
  - **the wait expired:** the held frame is released with the old pose (stale).

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), `p3_stop_tests.Case.__init__`, `p3_stop_tests.hull_tests`, `p3_stop_tests.between_tests`, `p3_target_hull_study.log_frames` and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_link.py#L47"><code>field_deployment/DYNAMIC/p3_link.py</code></a>, lines 47–124 (78 lines)</summary>

```python
class PoseSync:
    """Pair each LiDAR frame with its own pose line before the policy sees it.

    `BluefinStreamDecoder` emits a frame on the LiDAR line with whatever pose
    it last latched.  Telemetry sends the cycle's pose line a few milliseconds
    before or after the LiDAR line, so on the cycles where it came second -- 443
    of 1,085 in July (`bluefin/REVIEW.md` §3.4) -- the policy acted on the
    previous cycle's pose, 0.5 s old.

    This holds a frame until a pose line stamped within `match_s` of it has
    arrived, then gives the frame that pose and its velocity.  A frame still
    waiting after `wait_s` of wall time is released with the latched pose and
    counted stale; a newer LiDAR frame supersedes a held one.  With
    `enabled=False` frames pass straight through, as before, and are still
    counted, so the two modes can be compared from the logs.
    """

    def __init__(self, decoder, *, enabled: bool = True,
                 match_s: float = POSE_MATCH_S, wait_s: float = POSE_WAIT_S) -> None:
        self.decoder = decoder
        self.enabled = bool(enabled)
        self.match_s = float(match_s)
        self.wait_s = float(wait_s)
        self._pending = None
        self._pending_since = 0.0
        self.released = 0
        self.stale = 0
        self.superseded = 0
        self.last_fresh = True
        self.last_wait_s = 0.0
        self.last_pose_age_s = 0.0

    def _matches(self, frame) -> bool:
        t_pose = self.decoder._last_pose_t
        return t_pose is not None and abs(t_pose - frame.t_sec) <= self.match_s

    def _with_latest_pose(self, frame):
        x, y, yaw = self.decoder._last_pose
        vx, vy, spd, u, v, r = self.decoder._last_vel
        return dataclasses.replace(frame, x_m=x, y_m=y, yaw_deg=yaw, vx_mps=vx,
                                   vy_mps=vy, speed_mps=spd, u_body_mps=u,
                                   v_body_mps=v, yaw_rate=r)

    def _account(self, frame, since: float, now: float, fresh: bool):
        self.released += 1
        self.stale += int(not fresh)
        self.last_fresh = bool(fresh)
        self.last_wait_s = max(0.0, float(now) - float(since))
        t_pose = self.decoder._last_pose_t
        self.last_pose_age_s = float(frame.t_sec - t_pose) if t_pose is not None else float("nan")
        return frame

    def push(self, line: str, now: float):
        """Feed one telemetry line.  Returns a frame ready for the policy, or None."""
        pose_before = self.decoder._last_pose_t
        frame = self.decoder.feed(line)

        if not self.enabled:
            return None if frame is None else self._account(frame, now, now, self._matches(frame))

        if frame is not None:
            if self._pending is not None:
                self.superseded += 1
                self._pending = None
            if self._matches(frame):
                return self._account(frame, now, now, True)
            self._pending, self._pending_since = frame, float(now)
            return None

        if self._pending is None:
            return None
        if self.decoder._last_pose_t != pose_before and self._matches(self._pending):
            held, since, self._pending = self._pending, self._pending_since, None
            return self._account(self._with_latest_pose(held), since, now, True)
        if float(now) - self._pending_since >= self.wait_s:
            held, since, self._pending = self._pending, self._pending_since, None
            return self._account(held, since, now, False)
        return None
```

</details>

### 5.2 The stop latch, per frame: `apply_emergency_stop`

<a id="p3_link.apply_emergency_stop"></a>

#### `apply_emergency_stop()`

Advance the operator's stop by one frame, and give the propulsion it asks for.

```python
apply_emergency_stop(
    latch, policy_s2, t, dt, u, request=None, release=False) -> Tuple[float, str]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `latch` |  |  | the operator's stop latch (`EmergencyStop`) |
| `policy_s2` | `float` |  | S2 the policy asks for [%] |
| `t` | `float` |  | time [s] on the vessel's clock |
| `dt` | `float` |  | time since the last frame [s] |
| `u` | `float` |  | measured surge [m/s], negative astern |
| `request` | `Optional[str]` | `None` | reason for a new stop, or None |
| `release` | `bool` | `False` | the operator allows the stop to end |

**Returns** `Tuple[float, str]`

**How it works**

Runs the latch (section 6) once per frame:

1. A pending request (the E key) starts a stop.
2. `update` advances the latch and returns the S2 override, or `None` when idle.
3. When idle, the policy's S2 passes through, clipped to the forward range. Under a stop, the
   override is clipped to the allowed range.

The speed given is the **signed** surge, not the speed over ground. Moving astern must read as
"stopped or less", or a latch reading unsigned speed would keep commanding astern while the vessel
gathers sternway.

**Used by** `udp_live_p3.FrameHandler._handle`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_link.py#L127"><code>field_deployment/DYNAMIC/p3_link.py</code></a>, lines 127–143 (17 lines)</summary>

```python
def apply_emergency_stop(latch, policy_s2: float, *, t: float, dt: float, u: float,
                         request: Optional[str] = None,
                         release: bool = False) -> Tuple[float, str]:
    """Run the stop latch for one frame.  Returns (S2 to transmit, latch state).

    `u` is **signed** surge from the decoder (`u_body_mps`), not speed over
    ground: astern motion must read as stopped-or-less, or a latch reading the
    unsigned speed would keep commanding full astern while the vessel gathers
    sternway.  With the latch idle the policy's command passes through,
    clipped to the forward range exactly as before.
    """
    if request is not None:
        latch.request(request, t=t, speed=u)
    override = latch.update(t=t, dt=dt, speed=u, release_ok=bool(release))
    if override is None:
        return float(np.clip(policy_s2, 0.0, S2_MAX_CMD)), latch.state
    return float(np.clip(override, S2_ESTOP_FLOOR, S2_MAX_CMD)), latch.state
```

</details>

### 5.3 Shared exits: `field_common.py`

Not from July: written on 2026-12-23 and shared with the relay, the logger and the manoeuvre sender.

<a id="field_common.stop_on_signals"></a>

#### `stop_on_signals()`

End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C.

```python
stop_on_signals() -> None
```

**How it works**

A closed terminal or `kill` ends the program as Ctrl+C does, through its own exit path.

**Used by** `field_script_tests.second_signal`, [`ros2_relay.main`](field_trials_link.md#ros2_relay.main), `udp_live_p3.main`, [`udp_manoeuvre.main`](field_trials_manoeuvre.md#udp_manoeuvre.main), [`udp_raw_logger.main`](field_trials_link.md#udp_raw_logger.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L28"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 28–47 (20 lines)</summary>

```python
def stop_on_signals() -> None:
    """End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C.

    Each program's KeyboardInterrupt path sends its zero commands and closes its logs; without
    this, closing the terminal tab ends the process at once and the vessel keeps the last command.
    Main thread only.  Windows gives no such signal for a closed console: stop with Esc or Ctrl+C.
    A closed terminal sends SIGHUP twice, about 1.5 ms apart (measured on Ubuntu, 2026-12-23): only
    the first one counts, or the second would cut the exit path short.
    """
    def end(signum, _frame):
        for name in ("SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_IGN)
        if signum == getattr(signal, "SIGHUP", None):       # the terminal is gone: printing would fail
            sys.stdout = sys.stderr = open(os.devnull, "w")
        raise KeyboardInterrupt

    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), end)
```

</details>

<a id="field_common.uninterrupted"></a>

#### `uninterrupted()`

Ctrl+C, a closed terminal and `kill` are ignored inside: for the zero commands of an exit.

**Returns** a context manager: use it in a `with` statement

**How it works**

Used around the zero commands of an exit.

**Used by** [`ros2_relay.UdpLink.close`](field_trials_link.md#ros2_relay.UdpLink.close), [`udp_live_p3.send_zero_on_exit`](#udp_live_p3.send_zero_on_exit), [`udp_manoeuvre.Runner.zero`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.zero)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L50"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 50–63 (14 lines)</summary>

```python
@contextlib.contextmanager
def uninterrupted():
    """Ctrl+C, a closed terminal and `kill` are ignored inside: for the zero commands of an exit."""
    held = {}
    if threading.current_thread() is threading.main_thread():       # only there can handlers change
        for name in ("SIGINT", "SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                held[name] = signal.signal(getattr(signal, name), signal.SIG_IGN)
    try:
        yield
    finally:
        for name, handler in held.items():
            if handler is not None:                                 # None: not set from Python
                signal.signal(getattr(signal, name), handler)
```

</details>

<a id="field_common.options_given"></a>

#### `options_given()`

The names of the options that stand in the command.

```python
options_given(parser, argv=None) -> set
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `parser` |  | the parser of the program; it is spent afterwards |
| `argv` | `None` | the words of the command line; None takes those of the program |

**Returns** `set` – the names of the options that were given

**How it works**

Tells an option that stands in the command from one that has its default: only the first replaces CONFIG.

**Used by** [`relay_link`](#field_common.relay_link), `udp_live_p3.main`, [`udp_manoeuvre.main`](field_trials_manoeuvre.md#udp_manoeuvre.main)

<sub>Source: [`field_deployment/DYNAMIC/field_common.py`](../asv-lidar/field_deployment/DYNAMIC/field_common.py#L66), lines 66–70</sub>

```python
def options_given(parser, argv=None) -> set:
    """The names of the options that stand in the command.  The parser is spent afterwards: it has no defaults left."""
    for action in parser._actions:
        action.default = argparse.SUPPRESS
    return set(vars(parser.parse_args(argv)))
```

<a id="field_common.relay_link"></a>

#### `relay_link()`

Point a tool at a relay on this computer, unless the command names a server.

```python
relay_link(parser, args, pose_source, local_port) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `parser` |  | the parser of the program; it is spent afterwards |
| `args` |  | the parsed options, changed in place |
| `pose_source` | `str` | POSE_SOURCE of CONFIG, `odom` or `map` |
| `local_port` | `int` | LOCAL_PORT of CONFIG |

**How it works**

The link of the logger and the manoeuvre sender: the relay of `--pose-source` or of CONFIG on this computer. With `--server-ip` or
`--server-port` the parser's own defaults stay, which is the direct link to the vessel (5050, local port 5000).

**Used by** [`udp_manoeuvre.main`](field_trials_manoeuvre.md#udp_manoeuvre.main), [`udp_raw_logger.main`](field_trials_link.md#udp_raw_logger.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L73"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 73–86 (14 lines)</summary>

```python
def relay_link(parser, args, pose_source: str, local_port: int) -> None:
    """The relay of --pose-source, or of CONFIG, and CONFIG's own port.  A command with --server-ip or --server-port
    keeps the defaults of the parser: the link to the vessel itself."""
    given = options_given(parser)
    if given & {"server_ip", "server_port"}:
        if args.pose_source:
            parser.error("give --pose-source, or --server-ip and --server-port, not both")
        return
    args.pose_source = args.pose_source or pose_source
    if args.pose_source not in RELAY_PORTS:
        parser.error("CONFIG: POSE_SOURCE = %r; allowed: %s" % (args.pose_source, ", ".join(map(repr, RELAY_PORTS))))
    args.server_ip, args.server_port = "127.0.0.1", RELAY_PORTS[args.pose_source]
    if "local_port" not in given:
        args.local_port = local_port
```

</details>

<a id="field_common.bind_udp"></a>

#### `bind_udp()`

A UDP socket that owns its port: a second program on it gets an OSError.

```python
bind_udp(ip, port) -> socket.socket
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ip` | `str` | address to listen on |
| `port` | `int` | port to listen on |

**Returns** `socket.socket`

**How it works**

The socket owns its port. A second program on the same port gets an error at its start, instead of
silently receiving nothing.

**Used by** `fake_vessel_replay.main`, [`field_script_tests.test_switch`](field_trials_link.md#field_script_tests.test_switch), [`field_script_tests.test_logger`](field_trials_link.md#field_script_tests.test_logger), `udp_live_p3.main`, `udp_manoeuvre.Runner.run` and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L89"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 89–103 (15 lines)</summary>

```python
def bind_udp(ip: str, port: int) -> socket.socket:
    """A UDP socket that owns its port: a second program on it gets an OSError.

    SO_REUSEADDR is left out on purpose: with it two programs can hold one port, and only one of
    them receives.  UDP needs no such option to restart quickly.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):          # Windows: also against a program that sets it
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((ip, port))
    except OSError:
        sock.close()
        raise
    return sock
```

</details>

<a id="field_common.Server.__init__"></a>

#### `Server.__init__()`

The tool's side of the link: whom it listens to.

```python
Server.__init__(sock, ip, port, hello='START', every_s=START_EVERY_S, say=print) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sock` |  |  | the tool's socket |
| `ip` | `str` |  | address of the vessel or the relay |
| `port` | `int` |  | its port |
| `hello` | `str` | `'START'` | text of the handshake |
| `every_s` | `float` | `START_EVERY_S` | time between two handshakes until the first answer [s]; 0 sends one only |
| `say` |  | `print` | prints the messages |

**Raises** `SystemExit`

**How it works**

The tool's side of the link. Both relays run for a whole session, and a relay goes on streaming for some
seconds to a tool that has left it.

<sub>Source: [`field_deployment/DYNAMIC/field_common.py`](../asv-lidar/field_deployment/DYNAMIC/field_common.py#L114), lines 114–125</sub>

```python
def __init__(self, sock, ip: str, port: int, hello: str = "START", every_s: float = START_EVERY_S, say=print) -> None:
    self.sock, self.hello, self.every_s, self.say = sock, hello, every_s, say
    self.address = (ip, port)
    try:
        self.host = socket.gethostbyname(ip)
    except OSError as exc:
        raise SystemExit("[UDP] --server-ip %s is not an address (%s)" % (ip, exc))
    self.heard = False                  # a datagram of this server has arrived
    self.relay = None                   # the relay's own description (its #RELAY line)
    self.ignored = 0                    # datagrams of other senders
    self.hellos = 0
    self.t_hello = None
```

<a id="field_common.Server.accepts"></a>

#### `Server.accepts()`

Whether a datagram comes from this server.

```python
Server.accepts(data, sender) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `data` | `bytes` | the datagram |
| `sender` |  | its address (IP, port) |

**Returns** `bool`

**How it works**

Only the server's own datagrams are read. On this computer the port has to match, because the relays
differ in nothing else. The vessel is recognised by its address alone: the port it answers from has not
been measured.

**Used by** `udp_live_p3.main`, [`udp_manoeuvre.Runner.receive`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.receive), `udp_raw_logger.record`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L127"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 127–139 (13 lines)</summary>

```python
def accepts(self, data: bytes, sender) -> bool:
    if sender[0] != self.host or (self.host.startswith("127.") and sender[1] != self.address[1]):
        self.ignored += 1
        if self.ignored == 1:
            self.say("[UDP] datagrams from %s:%d are ignored: this run listens to %s:%d only" % (sender[:2] + self.address))
        return False
    self.heard = True
    if data.startswith(RELAY_HEADER.encode()):
        try:
            self.relay = json.loads(data.decode()[len(RELAY_HEADER):])
        except ValueError:
            pass
    return True
```

</details>

<a id="field_common.Server.greet"></a>

#### `Server.greet()`

Send the handshake or the sign of life when it is due.

```python
Server.greet(now) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `now` | `float` | the time on the program's clock [s] |

**Returns** `bool` – whether it was sent

**How it works**

`START` is repeated until the first answer. A relay is then told `HERE` every `START_EVERY_S`; the
vessel's own program gets nothing more.

**Used by** `udp_live_p3.main`, [`udp_manoeuvre.Runner.receive`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.receive), `udp_manoeuvre.Runner.run`, `udp_raw_logger.record`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/field_common.py#L141"><code>field_deployment/DYNAMIC/field_common.py</code></a>, lines 141–153 (13 lines)</summary>

```python
def greet(self, now: float) -> bool:
    """START until the first answer; then, to a relay only, a sign of life.  True when sent."""
    every_s = START_EVERY_S if self.relay else 0.0 if self.heard else self.every_s
    if self.t_hello is not None and (every_s <= 0 or now - self.t_hello < every_s):
        return False
    self.t_hello = now
    try:
        self.sock.sendto(((STILL_HERE if self.relay else self.hello) + "\n").encode(), self.address)
    except OSError as exc:
        self.say("[UDP] handshake not sent (%s): check --server-ip and the network" % exc)
        return False
    self.hellos += self.relay is None
    return True
```

</details>

---

## 6. The operator stop latch: `emergency_stop.py`

In shadow mode this is the only stop the program itself can command: the operator presses E.
COLREGs Rule 8(e) allows a vessel to "take all way off by stopping or reversing her means of
propulsion".

The module is designed as a *latch*, a small state machine, rather than an action available to the
policy. The policy's action space is forward-only, and reversing is a rare, explicit event with a
single entry. The module imports nothing from the simulator, so the identical code runs in training
and in the bridge.

```text
 IDLE ──request──▶ BRAKING  (S2 = −100 until speed ≤ stop_speed, at most max_brake_s)
                       │
                       ▼
                   HOLDING  (S2 = 0; after min_hold_s with release, or after max_hold_s)
                       │
                       ▼
                   IDLE     (control returns to the policy)
```

The three state names and the two S2 values used: full astern, and zero.

<sub>Source: [`static_dynamic_obstacles/src/emergency_stop.py`](../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L17), lines 17–22</sub>

```python
IDLE = "idle"
BRAKING = "braking"
HOLDING = "holding"

S2_FULL_ASTERN = -100.0
S2_STOP = 0.0
```

<a id="emergency_stop.StopEvent"></a>

### `class StopEvent`

One completed or in-progress stop, for metrics and the panel.

```python
class StopEvent(
    reason, t_request, speed_at_request, t_stopped=None, t_released=None,
    distance_braking_m=0.0, gave_up=False)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `reason` | `str` |  | why the stop was asked for |
| `t_request` | `float` |  | time of the request [s] |
| `speed_at_request` | `float` |  | speed at the request [m/s] |
| `t_stopped` | `Optional[float]` | `None` | speed first <= stop_speed |
| `t_released` | `Optional[float]` | `None` | time the stop ended [s] |
| `distance_braking_m` | `float` | `0.0` | travelled from request to stopped |
| `gave_up` | `bool` | `False` | braking timed out |

**How it works**

A record of one stop: why, when and at what speed it was requested, when the vessel stopped and
was released, the distance covered while braking, and whether braking gave up. `time_to_stop_s`
is derived.

**Used by** `EmergencyStop.request`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L25"><code>static_dynamic_obstacles/src/emergency_stop.py</code></a>, lines 25–41 (17 lines)</summary>

```python
@dataclass
class StopEvent:
    """One completed or in-progress stop, for metrics and the panel."""

    reason: str
    t_request: float
    speed_at_request: float
    t_stopped: Optional[float] = None       # speed first <= stop_speed
    t_released: Optional[float] = None
    distance_braking_m: float = 0.0         # travelled from request to stopped
    gave_up: bool = False                   # braking timed out

    @property
    def time_to_stop_s(self) -> Optional[float]:
        if self.t_stopped is None:
            return None
        return self.t_stopped - self.t_request
```

</details>

<a id="emergency_stop.EmergencyStop"></a>

### `class EmergencyStop`

The operator's stop: full astern until the vessel has stopped, then a hold until it may end.

```python
class EmergencyStop(
    stop_speed=0.05, min_hold_s=2.0, max_hold_s=10.0, max_brake_s=8.0, state=IDLE,
    events=field(default_factory=list), _t_state=0.0)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `stop_speed` | `float` | `0.05` | speed that counts as stopped [m/s] |
| `min_hold_s` | `float` | `2.0` | shortest hold after the vessel has stopped [s] |
| `max_hold_s` | `float` | `10.0` | hold after which the stop ends by itself [s]; 0 waits for the operator |
| `max_brake_s` | `float` | `8.0` | longest time astern [s] |
| `state` | `str` | `IDLE` | `idle`, `braking` or `holding` |
| `events` | `List[StopEvent]` | `field(default_factory=list)` | the stops so far (`StopEvent`) |
| `_t_state` | `float` | `0.0` | time spent in the present state [s] |

**Methods**

| Name | Purpose |
| --- | --- |
| `request` | Ask for a stop; True if a new one started. |
| `update` | Advance one step; returns the propulsion command S2, or None while idle. |

**How it works**

- **Parameters.**
  - `stop_speed` (0.05 m/s): what counts as stopped;
  - `min_hold_s` (2 s): the shortest hold before release is allowed;
  - `max_hold_s` (10 s): an unconditional release, so a target stopped dead ahead cannot pin the
    vessel for ever;
  - `max_brake_s` (8 s): braking gives up after this, in case reverse thrust is weaker than
    modelled or the speed reads wrong.
- **`request`** starts a stop only from IDLE. A request during a stop is absorbed: restarting it
  would reset the hold timer at every step and the `max_hold_s` exit would never be reached.
- **`update`**, once per control step:
  1. adds the time step to the time spent in the current state;
  2. in BRAKING, moves to HOLDING when the speed is at or below `stop_speed`, or when braking has
     lasted `max_brake_s` (marked "gave up");
  3. in HOLDING, returns to IDLE after `min_hold_s` if release is allowed, or after `max_hold_s`
     regardless;
  4. returns −100 while braking, 0 while holding, and `None` when idle.
- `stop_speed` is not zero, because a speed estimated from 0.1 m poses never reads exactly zero.

**Used by** `env.ASVLidarEnv.__init__`, [`udp_live_p3.make_latch`](#udp_live_p3.make_latch)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L44"><code>static_dynamic_obstacles/src/emergency_stop.py</code></a>, lines 44–111 (68 lines)</summary>

```python
@dataclass
class EmergencyStop:
    """The stop latch.  Call `update` once per control step."""

    stop_speed: float = 0.05
    min_hold_s: float = 2.0
    max_hold_s: float = 10.0
    max_brake_s: float = 8.0

    state: str = IDLE
    events: List[StopEvent] = field(default_factory=list)
    _t_state: float = 0.0

    def reset(self) -> None:
        self.state = IDLE
        self.events = []
        self._t_state = 0.0

    @property
    def active(self) -> bool:
        return self.state != IDLE

    @property
    def current(self) -> Optional[StopEvent]:
        return self.events[-1] if self.events and self.state != IDLE else None

    def request(self, reason: str, t: float, speed: float) -> bool:
        """Ask for a stop; True if a new one started.  Ignored while already stopping."""
        if self.state != IDLE:
            return False
        self.state = BRAKING
        self._t_state = 0.0
        self.events.append(StopEvent(reason=str(reason), t_request=float(t),
                                     speed_at_request=float(speed)))
        return True

    def update(self, *, t: float, dt: float, speed: float,
               distance_step_m: float = 0.0,
               release_ok: bool = False) -> Optional[float]:
        """Advance one step; returns the propulsion command S2, or None while idle."""
        self._t_state += float(dt)
        event = self.current

        if self.state == BRAKING:
            event.distance_braking_m += float(distance_step_m)
            if speed <= self.stop_speed:
                event.t_stopped = float(t)
                self._enter(HOLDING)
            elif self._t_state >= self.max_brake_s:
                event.gave_up = True
                self._enter(HOLDING)

        elif self.state == HOLDING:
            held = self._t_state
            if (held >= self.min_hold_s and release_ok) or held >= self.max_hold_s:
                event.t_released = float(t)
                self._enter(IDLE)
                return None

        if self.state == BRAKING:
            return S2_FULL_ASTERN
        if self.state == HOLDING:
            return S2_STOP
        return None

    def _enter(self, state: str) -> None:
        self.state = state
        self._t_state = 0.0
```

</details>

**`s2_to_rpm` and `rpm_to_s2`**

The linear map between S2 and the simulator's rpm units, S2 = rpm / 24 × 100, extended through
zero: full astern (−100) is −24 rpm units. How much reverse thrust that gives is a separate,
unmeasured property (`ship.REVERSE_THRUST_EFFICIENCY`).

<a id="emergency_stop.s2_to_rpm"></a>

### `s2_to_rpm()`

Propulsion command S2 [%] on the simulator's RPM scale: -100 is -24.

```python
s2_to_rpm(s2, rpm_max=24.0, s2_max=100.0) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `s2` | `float` |  | propulsion command S2 [%], negative astern |
| `rpm_max` | `float` | `24.0` | rpm-units at full propulsion |
| `s2_max` | `float` | `100.0` | S2 at full propulsion [%] |

**Returns** `float`

**Example**

```python
>>> s2_to_rpm(-100.0)
-24.0
```

**Used by** [`env.ASVLidarEnv._set_commands`](rl_policy_env.md#env.ASVLidarEnv._set_commands), `stopping._profile`, [`p3_bridge.resolve_command`](#p3_bridge.resolve_command)

<sub>Source: [`static_dynamic_obstacles/src/emergency_stop.py`](../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L114), lines 114–116</sub>

```python
def s2_to_rpm(s2: float, rpm_max: float = 24.0, s2_max: float = 100.0) -> float:
    """Propulsion command S2 [%] on the simulator's RPM scale: -100 is -24."""
    return float(s2) / float(s2_max) * float(rpm_max)
```

<a id="emergency_stop.rpm_to_s2"></a>

### `rpm_to_s2()`

The simulator's rpm-units as the vessel's S2 [%].

```python
rpm_to_s2(rpm, rpm_max=24.0, s2_max=100.0) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rpm` | `float` |  | issued propeller command [rpm-units], negative astern |
| `rpm_max` | `float` | `24.0` | rpm-units at full propulsion |
| `s2_max` | `float` | `100.0` | S2 at full propulsion [%] |

**Returns** `float`

**Example**

```python
>>> rpm_to_s2(12.0)
50.0
```

**Used by** [`env.ASVLidarEnv._set_commands`](rl_policy_env.md#env.ASVLidarEnv._set_commands), [`p3_bridge.resolve_command`](#p3_bridge.resolve_command)

<sub>Source: [`static_dynamic_obstacles/src/emergency_stop.py`](../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L119), lines 119–120</sub>

```python
def rpm_to_s2(rpm: float, rpm_max: float = 24.0, s2_max: float = 100.0) -> float:
    return float(rpm) / float(rpm_max) * float(s2_max)
```

<a id="emergency_stop.stop_required"></a>

### `stop_required()`

The reason why the vessel must stop now, or None.

```python
stop_required(contexts) -> Optional[str]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `contexts` | the encounter contexts by track id (`EncounterContext`) |

**Returns** `Optional[str]`

**How it works**

The trigger used by training's safety layer, not by the operator. It fires only when an encounter
meets all of these:

- it is **engaged**;
- the own ship **gives way**;
- it is **in extremis** (closest approach inside the required distance, under 5 s away);
- the **compliant turn is not admissible**;
- **stopping actually clears** the target. A head-on target runs onto a stopped ship, so stopping
  there would not help.

It deliberately does not stop a vessel that could still turn, does not stop when being overtaken,
and reads perceived data only, never ground truth.

**Used by** [`env.ASVLidarEnv._emergency_stop_override`](rl_policy_env.md#env.ASVLidarEnv._emergency_stop_override)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L127"><code>static_dynamic_obstacles/src/emergency_stop.py</code></a>, lines 127–141 (15 lines)</summary>

```python
def stop_required(contexts) -> Optional[str]:
    """The reason to stop, or None.

    Stops only when a give-way encounter is about to end in a collision (`in_extremis`), there is
    no room for the required turn, and the target would pass clear of the stopped ship.  It does
    not stop in front of an overtaking vessel, and it uses perceived values only.
    """
    for ctx in contexts:
        if (getattr(ctx, "engaged", False) and getattr(ctx, "gives_way", False)
                and getattr(ctx, "in_extremis", False)
                and not getattr(ctx, "turn_admissible", True)
                and getattr(ctx, "stop_clears", True)):
            return (f"8(e) in extremis: {ctx.cls}, compliant alteration "
                    f"inadmissible (DCPA {ctx.dcpa:.2f} m, TCPA {ctx.tcpa:.1f} s)")
    return None
```

</details>

<a id="emergency_stop.danger_passed"></a>

### `danger_passed()`

True when no active encounter is still close and closing.

```python
danger_passed(contexts) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `contexts` | the encounter contexts by track id (`EncounterContext`) |

**Returns** `bool`

**How it works**

True when no engaged encounter is still in extremis and closing. A negative TCPA means the closest
approach is already behind.

**Used by** [`env.ASVLidarEnv._emergency_stop_override`](rl_policy_env.md#env.ASVLidarEnv._emergency_stop_override)

<sub>Source: [`static_dynamic_obstacles/src/emergency_stop.py`](../asv-lidar/static_dynamic_obstacles/src/emergency_stop.py#L144), lines 144–147</sub>

```python
def danger_passed(contexts) -> bool:
    """True when no active encounter is still close and closing."""
    return not any(getattr(ctx, "engaged", False) and getattr(ctx, "in_extremis", False)
                   and getattr(ctx, "tcpa", -1.0) >= 0.0 for ctx in contexts)
```

---

## 7. `udp_live_p3.py`

### 7.1 Imports and module constants

`p3_bridge` is imported **first**, so the simulator's modules take precedence (section 4.1). The
rest is the standard library, numpy, simulator modules, the decoder and `p3_link` (section 5).

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L76"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 76–113 (38 lines)</summary>

```python
from __future__ import annotations

import p3_bridge as pb  # first: puts the simulator's modules ahead of this directory's

import argparse
import collections
import contextlib
import dataclasses
import datetime
import io
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import socket
import sys
import textwrap
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import pygame

import constants as cfg
import emergency_stop as estop_mod
import field_test_cases as ftc
import log_parser
import pool_walls
import scenario as scn
import setups
import tracking
from field_common import BETWEEN_LINE, RELAY_PORTS, SECOND_POSE_LINE, Server, bind_udp, options_given, stop_on_signals, uninterrupted
from log_parser import BluefinStreamDecoder
from p3_link import POSE_MATCH_S, POSE_WAIT_S, PoseSync, apply_emergency_stop
```

</details>

The settings of a run started by hand, each with its allowed values. The rudder sign, the port and the pose layout are not to be
changed on the water without a check. Section 7.11 shows how they are read.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L117"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 117–158 (42 lines)</summary>

```python
# CONFIG: the choices of a run started by hand.  An option in the command replaces them for that run only:
#   python udp_live_p3.py                             the case below
#   python udp_live_p3.py hard_3                      another case
#   python udp_live_p3.py hard_3 --correct-heading    one choice changed; --no-correct-heading: off
# Bench runs (--start-now), the tests and the replays do not read CONFIG.

# What to run
CASE = "easy_1"             # "easy_1" to "easy_5" (open pool), "medium_1" to "medium_5" (layout L1),
                            # "hard_1" to "hard_3" (L3), "hard_4", "hard_5" (L2); in each group the target is
                            # 1 head-on, 2 from starboard, 3 from port, 4 overtaken, 5 overtaking
                            # without a target, in the command: --start 5,2 --goal 5,22, or --layout L1

# Position and heading
POSE_SOURCE = "odom"        # x and y from: "odom" (smooth, drifts slowly), "map" (tied to the pool, jumps)
HEADING = "received"        # "received" (the odometry, reset with the bow up the pool), "walls" (the pool walls at SPACE)
CORRECT_HEADING = False     # True: follow the heading along the pool walls during the run; False

# Commands
SAFETY = "shadow"           # safety layer: "shadow" (records only), "off",
                            # "active" (in control; only after a crash stop has worked on the water)
SEND = True                 # True: the policy drives after SPACE; False: decide and record only
STOP_AT_GOAL = True         # True: zero commands at the goal or past the end of the path; False

# Target and obstacles, drawn into the scan around their pillars (relay with all scans)
TARGET_HULL = True          # True: hull and squares drawn; False: the policy sees the thin pillars only
PILLAR_SIDE = 0.4           # m, the target's pillar as measured
STATIC_PILLAR_SIDE = 0.4    # m, the obstacles' pillars as measured
SQUARE_SIDE = 1.0           # m, the squares drawn around the obstacles' pillars; 0: none

# Output
RECORD_VIDEO = True         # True: display.mp4 of the window; False
OUT_DIR = "p3_runs"         # a folder, counted from the folder of this script, e.g. "trials_2027-01-15/runs"
RUN_PREFIX = ""             # in front of the run's name: "T1-" gives T1-easy_1-r1, T1-easy_1-r2, ...

# Rarely changed.  NOT ON THE WATER WITHOUT A CHECK: RUDDER_SIGN, LOCAL_PORT, POSE_MAP
RUDDER_SIGN = -1            # -1 (confirmed on the vessel), 1
LOCAL_PORT = 5003           # this program's port; the loggers have 5001 and 5002
POSE_MAP = "nov2026"        # pose lines: "nov2026" (vessel and relays since November 2026), "july" (older logs)
WATCHDOG_S = 1.5            # s without a decision before zero commands for the rest of the run; 0: off
MAX_STALE_FRAMES = 3        # decisions without a new pose before the same; 0: off
HULL_HOLD_S = 2.0           # s, the hull is drawn on after its pillar was last seen
ESTOP_MAX_BRAKE_S = 8.0     # s, full astern at most (E key and safety layer)
```

</details>

- `JULY_DIR` is the July folder (`../STATIC/`), read only by `--test-case` for the July test
  cases.
- `LINE_KINDS` names the decoder's line patterns, for counting.
- `OTHER_LINES_MAX` caps how many unrecognised lines are kept per decision record. All of them are
  in `telemetry.log` anyway.

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L161), lines 161–171</sub>

```python
# The July 2026 bridge's test cases (`test_run.TestCase`), read from the July folder when a July
# log is replayed with --test-case.  Nothing else of the July experiment is used.
JULY_DIR = os.path.normpath(os.path.join(pb.HERE, "..", "STATIC"))

LINE_KINDS = (("rc", BluefinStreamDecoder._re_rc), ("hdg", BluefinStreamDecoder._re_hdg),
              ("pose", BluefinStreamDecoder._re_pose), ("lidar", BluefinStreamDecoder._re_lidar),
              ("second pose", SECOND_POSE_LINE))
RECOGNISED = tuple(rx for _, rx in LINE_KINDS)
LIDAR_RAW_BEAMS = 720       # values in a vessel LiDAR line (0.5 deg over 360 deg), as the decoder assumes
OTHER_LINES_MAX = 2000      # unrecognised lines kept per decision record (all are in telemetry.log)
_INTEGER = re.compile(r"[-+]?\d+")
```

<a id="udp_live_p3.not_decodable"></a>

#### `not_decodable()`

Why a line the decoder would read as a LiDAR scan must not reach it, or None.

```python
not_decodable(line, raw_beams=LIDAR_RAW_BEAMS) -> Optional[str]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `line` | `str` |  | one received line of text |
| `raw_beams` | `int` | `LIDAR_RAW_BEAMS` | number of values a scan must have; 0 accepts any |

**Returns** `Optional[str]` – the reason, or None when the line may be decoded

**How it works**

Protects the decoder. It reads every bracketed line as a LiDAR scan, so an IMU record in brackets
would raise inside it, or pass as a scan of the wrong size. This function returns a reason to
refuse such a line:

- an empty list;
- values that are not integers;
- a count other than 720.

Every real LiDAR line logged so far (53,058 lines) has exactly 720 integers, so no real scan is
refused.

**Used by** [`FrameHandler.note_line`](#udp_live_p3.FrameHandler.note_line), [`FrameHandler._keep_between`](#udp_live_p3.FrameHandler._keep_between)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L174"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 174–193 (20 lines)</summary>

```python
def not_decodable(line: str, raw_beams: int = LIDAR_RAW_BEAMS) -> Optional[str]:
    """Why a line the decoder would read as a LiDAR scan must not reach it, or None.

    `BluefinStreamDecoder` reads every `[time][...]` line as a scan.  A bracketed line of another
    kind (an IMU record, say) would raise inside the decoder (values that are not integers, an
    empty list) or pass as a scan of the wrong size, stretched to 720 beams.  Every LiDAR line
    logged so far (53,058 in the April, May, July and February 2026 logs and the bench runs)
    holds exactly 720 integers, so this rejects none of them.  raw_beams = 0 accepts any count.
    """
    m = BluefinStreamDecoder._re_lidar.match(line.strip())
    if m is None:
        return None
    values = [p for p in (v.strip() for v in m.group("body").split(",")) if p]
    if not values:
        return "an empty bracketed list"
    if not all(_INTEGER.fullmatch(p) for p in values):
        return "bracketed values that are not integers"
    if raw_beams and len(values) != raw_beams:
        return f"{len(values)} bracketed integers, not the {raw_beams} of a LiDAR scan"
    return None
```

</details>

### 7.2 Geometry from the command line

<a id="udp_live_p3.scenario_from_args"></a>

#### `scenario_from_args()`

The scenario the command line names.

```python
scenario_from_args(args) -> Tuple[object, Optional[int], str]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**Returns** `Tuple[object, Optional[int], str]` – the scenario, its seed or None, and a text naming it

**Raises** `SystemExit`

**How it works**

Exactly one geometry source:

- `--scenario`: a named set-up (`setups.py`). A field test case prints its sheet: the encounter
  type, the layout, where the own ship passes at cruise, and the target's start, heading and speed.
- `--case`: a test set v4 scenario and its seed.
- `--layout`: L1 to L3.
- `--test-case`: the July cases (`../STATIC/test_run.py`), for replaying July logs.
- `--start` and `--goal`: a basin leg.

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), [`p3_closed_loop.run_live`](field_bench_tools.md#p3_closed_loop.run_live), [`setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L201"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 201–219 (19 lines)</summary>

```python
def scenario_from_args(args) -> Tuple[object, Optional[int], str]:
    if getattr(args, "scenario", None):
        setup = setups.load(args.scenario)
        if setup["set"] == "field":
            s = ftc.TestCase().field_sheet(setup["id"])
            print(f"[P3] field case {setup['id']}: {s['encounter']}, {s['layout']}; own ship passes "
                  f"{s['own_at_t0']} at cruise, heading {s['own_heading_deg']} deg, at t = 0; target from "
                  f"{s['target_start']}, heading {s['target_heading_deg']} deg, {s['target_speed_mps']} m/s")
        return setup["built"], setup["seed"], f"{setup['set']} {setup['id']}"
    if args.case:
        built, seed = pb.load_test_case(args.case)
        return built, seed, f"test set v4 {args.case}"
    if args.layout:
        return pb.layout_scenario(args.layout), None, f"layout {args.layout.upper()}"
    if args.test_case is not None:
        return test_case_scenario(args.test_case), None, f"test_run case {args.test_case}"
    if args.start and args.goal:
        return pb.field_scenario(_xy(args.start), _xy(args.goal), case_id="leg"), None, "leg"
    raise SystemExit("give --scenario, --case, --layout, --test-case, or --start and --goal")
```

</details>

**`test_case_scenario`, `goal_reached`, `path_heading`, `path_start` and `make_latch`**

- `goal_reached` is the simulator's goal test (`ASVLidarEnv._reached_goal`) on the current
  estimated pose: within 0.5 m of the goal, or within 1.25 m of the path's end and 1.6 m of the
  path, and not past the end. The bridge never steps its environment, so the environment's own
  goal distance and path errors are not kept up; the test projects the pose onto the path
  without changing anything. `--stop-at-goal` uses it.
- `path_heading` is the path's direction at the own ship's start, in the bridge's convention
  (degrees clockwise from +y), for the check of the start heading.
- `path_start` is where the environment starts the own ship on the path, which is where the first
  pose is anchored.
- `make_latch` builds the operator's stop latch from the options. An auto-release of 0 means
  never.

<a id="udp_live_p3.test_case_scenario"></a>

#### `test_case_scenario()`

The July bridge's start, goal and panels (`field_deployment/STATIC/test_run.py`).

```python
test_case_scenario(number)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `number` | `int` | number of the case |

**Returns** the scenario

**Used by** [`p3_shadow_replay.main`](field_bench_tools.md#p3_shadow_replay.main), `p3_target_hull_study.log_frames`, [`scenario_from_args`](#udp_live_p3.scenario_from_args)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L222), lines 222–232</sub>

```python
def test_case_scenario(number: int):
    """The July bridge's start, goal and panels (`field_deployment/STATIC/test_run.py`)."""
    sys.path.insert(0, JULY_DIR)
    try:
        from test_run import TestCase  # inside: ../STATIC/ also has a log_parser and is on the path here only.  pyright: ignore[reportMissingImports]
    finally:
        sys.path.pop(0)
    case = TestCase()
    sx, sy, gx, gy = case.position(test_case=number)
    return pb.field_scenario((sx, sy), (gx, gy), panels=case.obstacles(test_case=number),
                             case_id=f"test_run-{number}")
```

<a id="udp_live_p3.goal_reached"></a>

#### `goal_reached()`

`ASVLidarEnv._reached_goal` on the current estimated pose, without changing the environment (the bridge never steps it, so its own path errors and goal distance are not kept up).

```python
goal_reached(env) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `bool`

**Used by** `FrameHandler._handle`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L235"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 235–247 (13 lines)</summary>

```python
def goal_reached(env) -> bool:
    """`ASVLidarEnv._reached_goal` on the current estimated pose, without changing the environment
    (the bridge never steps it, so its own path errors and goal distance are not kept up)."""
    x, y, heading = env.estimated_pose()
    if math.hypot(x - env.goal_x, y - env.goal_y) <= cfg.GOAL_RADIUS:
        return True
    end = env.path.points[-1]
    delta = np.array([x - end[0], y - end[1]])
    if float(delta @ env.path.tangent(len(env.path) - 1)) > 0.0 and float(np.linalg.norm(delta)) > cfg.GOAL_CTE_RADIUS:
        return False
    state = env.path.project(x, y, heading)
    remaining = env.path.length - float(env.path.s[state.closest_idx])
    return remaining <= cfg.GOAL_ALONG_DIST and abs(state.cross_track_error) <= cfg.GOAL_CTE_RADIUS
```

</details>

<a id="udp_live_p3.path_heading"></a>

#### `path_heading()`

The path's heading at the own ship's start, deg clockwise from +y (the bridge's convention).

```python
path_heading(built) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `built` | the generated episode (`Scenario`) |

**Returns** `float`

**Used by** [`FrameHandler.anchor`](#udp_live_p3.FrameHandler.anchor), `StartKey.mark`, [`warm_up`](#udp_live_p3.warm_up), [`setup`](#udp_live_p3.setup)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L260), lines 260–264</sub>

```python
def path_heading(built) -> float:
    """The path's heading at the own ship's start, deg clockwise from +y (the bridge's convention)."""
    points = built.channel.reference_path_points(start_s=scn.own_start_s(built.encounter_class, built.channel))
    (x0, y0), (x1, y1) = points[0][:2], points[min(1, len(points) - 1)][:2]
    return math.degrees(math.atan2(float(x1) - float(x0), float(y1) - float(y0))) % 360.0
```

<a id="udp_live_p3.path_start"></a>

#### `path_start()`

Where `ASVLidarEnv._load_generated` starts the path (the own ship's start).

```python
path_start(built) -> Tuple[float, float]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `built` | the generated episode (`Scenario`) |

**Returns** `Tuple[float, float]`

**Used by** `p3_target_hull_study.log_frames`, [`setup`](#udp_live_p3.setup)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L267), lines 267–270</sub>

```python
def path_start(built) -> Tuple[float, float]:
    """Where `ASVLidarEnv._load_generated` starts the path (the own ship's start)."""
    points = built.channel.reference_path_points(start_s=scn.own_start_s(built.encounter_class, built.channel))
    return float(points[0][0]), float(points[0][1])
```

<a id="udp_live_p3.make_latch"></a>

#### `make_latch()`

The operator's stop latch with the options of the command line.

```python
make_latch(args) -> estop_mod.EmergencyStop
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**Returns** `estop_mod.EmergencyStop`

**Used by** [`setup`](#udp_live_p3.setup)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L273), lines 273–277</sub>

```python
def make_latch(args) -> estop_mod.EmergencyStop:
    return estop_mod.EmergencyStop(
        stop_speed=args.estop_stop_speed, min_hold_s=args.estop_min_hold_s,
        max_hold_s=args.estop_auto_release_s if args.estop_auto_release_s > 0 else float("inf"),
        max_brake_s=args.estop_max_brake_s)
```

### 7.3 Where the shadow layer runs

Two interchangeable *sinks* receive each decision for the shadow layer. Both have the same methods
(`__call__`, `poll`, `close`). The bench replay adds a third of its own (`p3_shadow_replay.py`):

<a id="udp_live_p3.InlineShadow"></a>

#### `class InlineShadow`

The shadow layer in this process, on the bridge's own environment.

```python
class InlineShadow(bridge, path, run_id, compact)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `bridge` | `pb.Bridge` | the bridge (`Bridge`) |
| `path` | `str` | the log file to write |
| `run_id` | `str` | name of the run |
| `compact` | `bool` | leave out the layer's bulky diagnostics |

**How it works**

In this process, on the bridge's own environment, after the command has gone (`--shadow-inline`).
Simple, but its run time delays the next frame.

**Used by** [`setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L283"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 283–308 (26 lines)</summary>

```python
class InlineShadow:
    """The shadow layer in this process, on the bridge's own environment."""

    def __init__(self, bridge: pb.Bridge, path: str, run_id: str, compact: bool) -> None:
        self.bridge, self.run_id, self.compact = bridge, run_id, compact
        self.layer = pb.SafetyLayer("shadow")
        self.out = open(path, "a", encoding="utf-8", buffering=1)
        self.last: Dict = {}

    def __call__(self, decision: pb.Decision) -> None:
        c = decision.command
        sd = pb.shadow_inline(self.layer, self.bridge.env, decision.action, c.rudder_pct, c.rpm)
        record = {"type": "shadow", "run_id": self.run_id, "k": decision.k, "t_frame": decision.sensor.t,
                  "obs_matches_bridge": True, "seconds": {"layer": sd.seconds},
                  "safety": pb.safety_record(sd, compact=self.compact)}
        self.out.write(json.dumps(pb.jsonable(record), allow_nan=False) + "\n")
        self.last = {"k": decision.k, "why": sd.why, "changed": sd.changed, "committed": sd.committed,
                     "t_star": sd.details.get("estop_t_star"), "seconds": sd.seconds}

    def poll(self) -> None:
        pass

    def close(self) -> Dict:
        self.out.close()
        return {"decisions": self.layer.decisions, "changes": self.layer.changes,
                "first_change": self.layer.first_change, "committed": self.layer.filter.estop_committed_decision}
```

</details>

<a id="udp_live_p3.WorkerShadow"></a>

#### `class WorkerShadow`

The shadow layer in a worker process (`p3_bridge.shadow_worker`).

```python
class WorkerShadow(built, seed, path, run_id, compact, timeout_s=180.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `seed` |  |  | seed of the random numbers |
| `path` | `str` |  | the log file to write |
| `run_id` | `str` |  | name of the run |
| `compact` | `bool` |  | leave out the layer's bulky diagnostics |
| `timeout_s` | `float` | `180.0` | longest wait for the process to start [s] |

**How it works**

**The default.** The layer runs in a separate process (`spawn`: a fresh Python interpreter), fed
through a queue:

- the constructor starts the process and waits for `ready` (up to 180 s, while it loads);
- each decision is just put on the queue, which takes microseconds;
- `poll` collects the worker's summaries for the window without waiting;
- `close` sends the end marker, says how many decisions are left (after a run of the usual length the wait is 14 to 28 s), waits for the worker to process every queued decision (up to
  15 min), and returns its totals.

The command path never waits for the layer.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L311"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 311–362 (52 lines)</summary>

```python
class WorkerShadow:
    """The shadow layer in a worker process (`p3_bridge.shadow_worker`)."""

    def __init__(self, built, seed, path: str, run_id: str, compact: bool, *, timeout_s: float = 180.0) -> None:
        ctx = mp.get_context("spawn")
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue()
        self.process = ctx.Process(target=pb.shadow_worker, daemon=True,
                                   args=(self.inbox, path, built, seed, {"run_id": run_id, "compact": compact},
                                         self.outbox))
        self.process.start()
        self.last: Dict = {}
        self.done: Optional[Dict] = None
        self.mismatches = self.waiting = 0          # waiting: decisions the layer has not looked at yet
        try:
            ready = self.outbox.get(timeout=timeout_s)
        except queue.Empty:
            raise SystemExit("the shadow worker did not start")
        if ready.get("type") != "ready":
            raise SystemExit(f"unexpected message from the shadow worker: {ready}")

    def __call__(self, decision: pb.Decision) -> None:
        self.inbox.put(pb.shadow_item(decision))
        self.waiting += 1

    def _take(self, msg: Dict) -> None:
        if msg.get("type") == "shadow":
            self.last = msg
            self.waiting -= 1
            self.mismatches += int(not msg.get("obs_matches_bridge", True))
        elif msg.get("type") == "done":
            self.done = msg

    def poll(self) -> None:
        while True:
            try:
                self._take(self.outbox.get_nowait())
            except queue.Empty:
                return

    def close(self, drain_s: float = 900.0) -> Dict:
        self.inbox.put(None)
        self.poll()
        if self.waiting:
            print(f"[P3] the run has ended; the shadow layer still has {self.waiting} decisions to look at, then the program closes", flush=True)
        deadline = time.monotonic() + drain_s
        while self.done is None and self.process.is_alive() and time.monotonic() < deadline:
            try:
                self._take(self.outbox.get(timeout=1.0))
            except queue.Empty:
                pass
        self.process.join(timeout=10.0)
        return dict(self.done or {"error": "the shadow worker did not finish"}, obs_mismatches=self.mismatches)
```

</details>

### 7.4 Ego motion over the decision interval: `EgoWindow`

<a id="udp_live_p3.EgoWindow"></a>

#### `class EgoWindow`

Ego motion (surge, sway, yaw rate) from the pose lines over about one decision interval.

```python
class EgoWindow(window_s, keep_s=5.0, pose_map='nov2026', jump_m=0.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `window_s` | `float` |  | time over which the pose is differenced [s]; 0 takes consecutive poses |
| `keep_s` | `float` | `5.0` | poses older than this are dropped [s] |
| `pose_map` | `str` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |
| `jump_m` | `float` | `0.0` | a step of the position above this is not counted as motion [m]; 0 switches this off |

**Methods**

| Name | Purpose |
| --- | --- |
| `feed` | Every received line, in arrival order, as the decoder sees them. |
| `apply` | The frame with this window's ego motion, if its pose is the newest pose line's. |

**How it works**

**Problem.** The decoder differences each pose against the previous one. At the July stream rate
(2 Hz) that spans the 0.5 s decision interval. A 10 Hz stream spans only 0.1 s, and with positions
rounded to 0.1 m the position is unchanged on a quarter to over half of consecutive samples. The
speed then jumps between zero and about 1.4 times the true speed.

**Method.** Keep the last few seconds of pose lines and difference the newest against the line
whose age is nearest `window_s` (0.5 s by default), with the decoder's own formulas (section 4.8 of
`field_trials_link.md`). At 2 Hz that is the previous line, so the result equals the decoder's.

- `feed` takes every line in arrival order. Pose lines are read in the bridge's layout
  (`pose_map`, through `log_parser.POSE_MAPS`, the decoder's own definitions): `nov2026` by
  default, `july` for the July and February logs. LiDAR lines only set the time origin, as in
  the decoder.
- `_update` walks back through the stored poses, newest first, and keeps the one whose age is
  nearest the window. It stops once older lines can only be further away. Without any earlier
  pose, the last velocity is kept, as the decoder does.
- `apply` replaces a frame's velocities with the window's, but only if the frame's pose is the
  newest pose line. Otherwise the frame is left unchanged and the mismatch is counted. It runs when
  the frame is released, before newer pose lines are read (section 7.5).
- `_jump` looks for a jump of the position estimate: a step between two pose lines that the vessel
  cannot have made. The SLAM correction makes such steps. A jump enters the speed for one window, so
  the median jump of 0.13 m (recording of 2026-11-26) reads as 0.26 m/s. By default jumps are only
  counted; `--ego-jump-m` takes larger steps out of the speed by moving the older poses with them.

The yaw rate comes from the pose heading. The separate HDG readings are not used, because their
offset from the pose heading drifts within a run.

**Used by** [`position_check.check`](field_bench_tools.md#position_check.check), [`FrameHandler.__init__`](#udp_live_p3.FrameHandler.__init__)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L368"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 368–475 (108 lines)</summary>

```python
class EgoWindow:
    """Ego motion (surge, sway, yaw rate) from the pose lines over about one decision interval.

    `BluefinStreamDecoder` differences each pose line against the one before it.  At the July
    rate (2 Hz) that spans the 0.5 s decision interval.  At the vessel's 10 Hz stream (the
    February 2026 logs) it spans 0.1 s, and with the pose quantised to 0.1 m the position is
    unchanged on 26-62 % of consecutive samples, so the speed jumps between zero and up to about
    1.4 times the speed over 1 s.  This keeps the pose lines of the last few seconds and
    differences the newest against the one whose age is nearest `window_s`, with the decoder's
    own time base, pose layout (`pose_map`), conventions and arithmetic; at 2 Hz that is the previous line, so the result
    is the decoder's.  `window_s = 0` gives the decoder's consecutive differences at any rate.
    The yaw rate comes from the pose heading; the separate `HDG` readings are not used (their
    offset from the pose heading drifts within a run).

    A jump of the position estimate (a step between consecutive pose lines that the vessel cannot
    have made: more than `JUMP_M` beyond `JUMP_SPEED`) is counted.  It enters the speed for one
    window: 0.13 m, the median on the bag of 2026-11-26, reads as 0.26 m/s.  With `jump_m` > 0,
    steps above that size are taken out of the speed: the older poses are moved by the step.
    """

    JUMP_M, JUMP_SPEED = 0.15, 1.5          # m (above the 0.1 m pose step) and m/s

    def __init__(self, window_s: float, *, keep_s: float = 5.0, pose_map: str = "nov2026",
                 jump_m: float = 0.0) -> None:
        self.jump_m = float(jump_m)
        self.jumps, self.jump_max_m = 0, 0.0
        self.window_s = max(0.0, float(window_s))
        self._pose_fn = log_parser.POSE_MAPS[pose_map]      # the decoder's layouts, one definition
        self.keep_s = max(float(keep_s), 2.0 * self.window_s)
        self._t0: Optional[float] = None
        self._poses: Deque[Tuple[float, float, float, float]] = collections.deque()
        self._vel: Tuple[float, ...] = (0, 0, 0, 0, 0, 0)       # (vx, vy, speed, u, v_port, yaw rate)
        self.dt_s = float("nan")                                # span of the last estimate
        self.mismatches = 0                                     # frames whose pose is not the newest line's

    def _time(self, ts: str) -> float:
        sec = log_parser._ts_to_seconds(ts)
        if self._t0 is None:
            self._t0 = sec
        return sec - self._t0

    def feed(self, line: str) -> None:
        """Every received line, in arrival order, as the decoder sees them."""
        line = line.strip()
        if not line or BluefinStreamDecoder._re_rc.match(line) or BluefinStreamDecoder._re_hdg.match(line):
            return
        m = BluefinStreamDecoder._re_pose.match(line)
        if m:
            t = self._time(m.group("ts"))
            x, y, yaw_deg = self._pose_fn(float(m.group("y")), float(m.group("x")), float(m.group("yaw")))
            self._jump(t, x, y, yaw_deg)
            self._update(t, x, y, yaw_deg)
            self._poses.append((t, x, y, yaw_deg))
            while len(self._poses) > 2 and t - self._poses[0][0] > self.keep_s:
                self._poses.popleft()
            return
        m = BluefinStreamDecoder._re_lidar.match(line)
        if m:
            self._time(m.group("ts"))

    def _jump(self, t: float, x: float, y: float, yaw_deg: float) -> None:
        if not self._poses:
            return
        t_prev, x_prev, y_prev, yaw_prev = self._poses[-1]
        dt = t - t_prev
        if dt <= 1e-6:
            return
        dx, dy = x - x_prev - self._vel[0] * dt, y - y_prev - self._vel[1] * dt
        step = math.hypot(dx, dy)
        if step <= (self.jump_m or self.JUMP_M) + self.JUMP_SPEED * dt:
            return
        self.jumps += 1
        self.jump_max_m = max(self.jump_max_m, step)
        if self.jump_m > 0.0:
            dyaw = log_parser._wrap_180(yaw_deg - yaw_prev) - self._vel[5] * dt
            self._poses = collections.deque((a, b + dx, c + dy, d + dyaw) for a, b, c, d in self._poses)

    def _update(self, t: float, x: float, y: float, yaw_deg: float) -> None:
        best = None
        for prev in reversed(self._poses):
            dt = t - prev[0]
            if dt <= 1e-6:
                continue
            if best is not None and dt - self.window_s > abs(best[0] - self.window_s):
                break                       # older lines only move further from the window
            if best is None or abs(dt - self.window_s) < abs(best[0] - self.window_s):
                best = (dt, prev)
        if best is None:
            return                          # as the decoder: keep the last velocity
        dt, (_, prev_x, prev_y, prev_yaw) = best
        vx = (x - prev_x) / dt
        vy = (y - prev_y) / dt
        spd = np.hypot(vx, vy)
        yaw_rate = (log_parser._wrap_180(yaw_deg - prev_yaw)) / dt
        yaw_rad = np.deg2rad(yaw_deg)
        u_body = vx * np.sin(yaw_rad) + vy * np.cos(yaw_rad)
        v_body = -vx * np.cos(yaw_rad) + vy * np.sin(yaw_rad)
        self._vel = (vx, vy, spd, u_body, v_body, yaw_rate)
        self.dt_s = float(dt)

    def apply(self, frame):
        """The frame with this window's ego motion, if its pose is the newest pose line's."""
        if not self._poses or tuple(self._poses[-1][1:]) != (frame.x_m, frame.y_m, frame.yaw_deg):
            self.mismatches += 1
            return frame
        vx, vy, spd, u, v, r = self._vel
        return dataclasses.replace(frame, vx_mps=vx, vy_mps=vy, speed_mps=spd, u_body_mps=u,
                                   v_body_mps=v, yaw_rate=r)
```

</details>

### 7.5 One frame, from line to logged decision: `FrameHandler`

<a id="udp_live_p3.MapPosition"></a>

#### `class MapPosition`

--pose-source map: x and y from /map_odom, the heading from /odometry/filtered (2026-12-27).

**Methods**

| Name | Purpose |
| --- | --- |
| `line` | The line for the decoder: a pose line rewritten, or empty where it cannot be used. |
| `unsteady` | Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start. |

**How it works**

Used with `--pose-source map` and `--origin start` only. The relay sends both poses; the join is made here, because
only the bridge knows the moment of SPACE. Working in steps, not in positions, keeps the noise of the two headings
before the start from showing as a false speed.

**Used by** [`setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L478"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 478–549 (72 lines)</summary>

```python
class MapPosition:
    """--pose-source map: x and y from /map_odom, the heading from /odometry/filtered (2026-12-27).

    The two frames are turned against each other, so each step of the map position is turned by the
    odometry's heading minus the map's; otherwise the vessel would seem to move sideways.  That angle
    follows the two headings until the start, and `fix` keeps it from then on: a map jump moves x and y
    only.  A map pose without an odometry pose stamped within `MATCH_S` is not used, so the pose goes stale.

    A reset of the odometry also sends /map_odom to zero, and SLAM puts it back within 8 s (lab session of
    2026-12-03).  A start in that time would keep a wrong angle, so the two topics have to agree for
    `STEADY_S` before it: long enough that a map at rest on zero cannot pass.
    """

    MATCH_S = 0.05
    STEADY_S = 10.0
    STEADY_DEG, STEADY_M = 2.0, 0.3     # most the headings and the positions may move against each other meanwhile

    def __init__(self) -> None:
        self.odom: Optional[Tuple[float, ...]] = None       # (time, A, B, C) of the last odometry pose
        self.seen: Deque = collections.deque()              # before the start: (time, turn, map minus odometry position)
        self.last: Optional[Tuple[float, float]] = None     # the last map position used
        self.x = self.y = 0.0                               # the same, its steps turned
        self.turn_deg = 0.0                                 # counter-clockwise, as in the pose lines
        self.fixed = False
        self.problem = "no pose from /map_odom yet"

    def fix(self) -> None:
        self.fixed = True

    def line(self, line: str) -> str:
        """The line for the decoder: a pose line rewritten, or empty where it cannot be used."""
        m = SECOND_POSE_LINE.match(line.strip())
        if m:
            if m.group("name") == "ODOM":
                self.odom = (log_parser._ts_to_seconds(m.group("ts")), *(float(v) for v in m.group("a", "b", "c")))
            return ""
        m = BluefinStreamDecoder._re_pose.match(line.strip())
        if m is None:
            return line
        t = log_parser._ts_to_seconds(m.group("ts"))
        lag = None if self.odom is None else abs(t - self.odom[0])
        if lag is None or lag > self.MATCH_S:
            self.problem = ("/map_odom without a heading from /odometry/filtered" if lag is None else
                            f"the heading from /odometry/filtered is {lag:.2f} s away from the /map_odom pose (limit {self.MATCH_S:g} s)")
            return ""
        self.problem = ""
        a, b, c = (float(m.group(q)) for q in ("y", "x", "yaw"))
        if not self.fixed:
            self.turn_deg = pool_walls.wrap(self.odom[3] - c)
        da, db = (0.0, 0.0) if self.last is None else (a - self.last[0], b - self.last[1])
        cos, sin = math.cos(math.radians(self.turn_deg)), math.sin(math.radians(self.turn_deg))
        self.x, self.y, self.last = self.x + cos * da - sin * db, self.y + sin * da + cos * db, (a, b)
        if not self.fixed and (not self.seen or not 0.0 <= t - self.seen[-1][0] < 0.1):
            self.seen.append((t, self.turn_deg, self.x - self.odom[1], self.y - self.odom[2]))
            while not 0.0 <= t - self.seen[0][0] <= self.STEADY_S + 0.5:
                self.seen.popleft()
        return f"[{m.group('ts')}]{self.x:+.6f},{self.y:+.6f},{self.odom[3]:+.6f}"

    def unsteady(self) -> str:
        """Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start."""
        if self.fixed:
            return ""
        watched = self.seen[-1][0] - self.seen[0][0] if self.seen else 0.0
        turns = [pool_walls.wrap(s[1] - self.seen[-1][1]) for s in self.seen] or [0.0]
        turn = max(turns) - min(turns)
        moved = max((math.hypot(s[2] - self.seen[-1][2], s[3] - self.seen[-1][3]) for s in self.seen), default=0.0)
        if turn > self.STEADY_DEG or moved > self.STEADY_M:
            return (f"/map_odom has not settled: against the odometry it moved {moved:.1f} m and turned {turn:.0f} deg in the last "
                    f"{self.STEADY_S:g} s (limits {self.STEADY_M:g} m, {self.STEADY_DEG:g} deg); after an odometry reset wait about 10 s")
        if watched < self.STEADY_S - 0.5:
            return f"/map_odom and the odometry watched for {watched:.0f} of {self.STEADY_S:g} s, to see that they are steady"
        return ""
```

</details>

**`line`, `fix` and `unsteady`**

The map is compared with the odometry, not with itself, so a vessel that drifts while it waits counts as steady.
`STEADY_S` is longer than the 8 s SLAM needed after a reset; `STEADY_DEG` and `STEADY_M` are assumed values.

<a id="udp_live_p3.MapPosition.line"></a>

#### `MapPosition.line()`

The line for the decoder: a pose line rewritten, or empty where it cannot be used.

```python
MapPosition.line(line) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `line` | `str` | a received line |

**Returns** `str` – the line for the decoder; empty when it cannot be used

**Used by** [`render.Renderer.draw`](rl_policy_evaluation.md#render.Renderer.draw), `render.Renderer._draw_lidar`, `render.Renderer._draw_boundary`, [`telemetry_view.TelemetryView._draw`](field_trials_link.md#telemetry_view.TelemetryView._draw), [`FrameHandler.take`](#udp_live_p3.FrameHandler.take) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L507"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 507–534 (28 lines)</summary>

```python
def line(self, line: str) -> str:
    """The line for the decoder: a pose line rewritten, or empty where it cannot be used."""
    m = SECOND_POSE_LINE.match(line.strip())
    if m:
        if m.group("name") == "ODOM":
            self.odom = (log_parser._ts_to_seconds(m.group("ts")), *(float(v) for v in m.group("a", "b", "c")))
        return ""
    m = BluefinStreamDecoder._re_pose.match(line.strip())
    if m is None:
        return line
    t = log_parser._ts_to_seconds(m.group("ts"))
    lag = None if self.odom is None else abs(t - self.odom[0])
    if lag is None or lag > self.MATCH_S:
        self.problem = ("/map_odom without a heading from /odometry/filtered" if lag is None else
                        f"the heading from /odometry/filtered is {lag:.2f} s away from the /map_odom pose (limit {self.MATCH_S:g} s)")
        return ""
    self.problem = ""
    a, b, c = (float(m.group(q)) for q in ("y", "x", "yaw"))
    if not self.fixed:
        self.turn_deg = pool_walls.wrap(self.odom[3] - c)
    da, db = (0.0, 0.0) if self.last is None else (a - self.last[0], b - self.last[1])
    cos, sin = math.cos(math.radians(self.turn_deg)), math.sin(math.radians(self.turn_deg))
    self.x, self.y, self.last = self.x + cos * da - sin * db, self.y + sin * da + cos * db, (a, b)
    if not self.fixed and (not self.seen or not 0.0 <= t - self.seen[-1][0] < 0.1):
        self.seen.append((t, self.turn_deg, self.x - self.odom[1], self.y - self.odom[2]))
        while not 0.0 <= t - self.seen[0][0] <= self.STEADY_S + 0.5:
            self.seen.popleft()
    return f"[{m.group('ts')}]{self.x:+.6f},{self.y:+.6f},{self.odom[3]:+.6f}"
```

</details>

<a id="udp_live_p3.MapPosition.fix"></a>

#### `MapPosition.fix()`

Keep the present angle between the two frames for the rest of the run.

```python
MapPosition.fix() -> None
```

**Used by** [`FrameHandler.anchor`](#udp_live_p3.FrameHandler.anchor)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L504), lines 504–505</sub>

```python
def fix(self) -> None:
    self.fixed = True
```

<a id="udp_live_p3.MapPosition.unsteady"></a>

#### `MapPosition.unsteady()`

Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start.

```python
MapPosition.unsteady() -> str
```

**Returns** `str`

**Used by** `StartKey.streams`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L536"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 536–549 (14 lines)</summary>

```python
def unsteady(self) -> str:
    """Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start."""
    if self.fixed:
        return ""
    watched = self.seen[-1][0] - self.seen[0][0] if self.seen else 0.0
    turns = [pool_walls.wrap(s[1] - self.seen[-1][1]) for s in self.seen] or [0.0]
    turn = max(turns) - min(turns)
    moved = max((math.hypot(s[2] - self.seen[-1][2], s[3] - self.seen[-1][3]) for s in self.seen), default=0.0)
    if turn > self.STEADY_DEG or moved > self.STEADY_M:
        return (f"/map_odom has not settled: against the odometry it moved {moved:.1f} m and turned {turn:.0f} deg in the last "
                f"{self.STEADY_S:g} s (limits {self.STEADY_M:g} m, {self.STEADY_DEG:g} deg); after an odometry reset wait about 10 s")
    if watched < self.STEADY_S - 0.5:
        return f"/map_odom and the odometry watched for {watched:.0f} of {self.STEADY_S:g} s, to see that they are steady"
    return ""
```

</details>

<a id="udp_live_p3.FrameHandler.__init__"></a>

#### `FrameHandler.__init__()`

Set up one run: logs, counters and stops.

```python
FrameHandler.__init__(
    bridge, policy, run_id, run_dir, start_xy, transform, map_rotation, lidar_index0_deg,
    latch, safety_mode, compact, config, shadow=None, pose_point='origin', min_interval_s=0.4,
    ego_window_s=cfg.UPDATE_RATE, ego_jump_m=0.0, lidar_raw_beams=LIDAR_RAW_BEAMS,
    pose_map='nov2026', walls=None, heading='received', map_position=None, stop_at_goal=False,
    max_stale_frames=0, target_hull=None, correct_heading=False) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bridge` | `pb.Bridge` |  | the bridge (`Bridge`) |
| `policy` | `pb.Policy` |  | the deployed policy (`Policy`) |
| `run_id` | `str` |  | name of the run |
| `run_dir` | `str` |  | folder of the run |
| `start_xy` |  |  | start of the path on the map (x, y) [m] |
| `transform` | `Optional[pb.PoseTransform]` |  | telemetry position to map position (`PoseTransform`); None anchors the first pose at the start |
| `map_rotation` | `float` |  | clockwise rotation from telemetry to map [deg] |
| `lidar_index0_deg` | `float` |  | bearing of the scan's first beam [deg], clockwise from the bow |
| `latch` | `estop_mod.EmergencyStop` |  | the operator's stop latch (`EmergencyStop`) |
| `safety_mode` | `str` |  | `shadow`, `active` or `off` |
| `compact` | `bool` |  | leave out the layer's bulky diagnostics |
| `config` | `Dict` |  | options and versions written at the head of the log |
| `shadow` |  | `None` | function called after every decision, or None |
| `pose_point` | `str` | `'origin'` | the point the pose belongs to: `origin` (the vessel's reference point) or `sensor` (the LiDAR) |
| `min_interval_s` | `float` | `0.4` | a scan that comes sooner after the last decision is skipped [s] |
| `ego_window_s` | `float` | `cfg.UPDATE_RATE` | `window_s` and `jump_m` of `EgoWindow` |
| `ego_jump_m` | `float` | `0.0` | `window_s` and `jump_m` of `EgoWindow` |
| `lidar_raw_beams` | `int` | `LIDAR_RAW_BEAMS` | number of values a scan must have; 0 accepts any |
| `pose_map` | `str` | `'nov2026'` | how a pose line is read: `july` or `nov2026` |
| `walls` | `Optional[pool_walls.WallHeading]` | `None` | headings measured on the pool walls (`WallHeading`), or None |
| `heading` | `str` | `'received'` | `received`, or `walls` to take the heading from them |
| `map_position` | `Optional[MapPosition]` | `None` | joins the two pose topics (`MapPosition`), or None |
| `stop_at_goal` | `bool` | `False` | send zero commands once the goal is reached |
| `max_stale_frames` | `int` | `0` | stop after this many decisions without a new pose; 0 switches this off |
| `target_hull` | `Optional[TargetHull]` | `None` | draws the target's hull and the static squares into the scan (`TargetHull`), or None |
| `correct_heading` | `bool` | `False` | follow the heading along the walls during the run |

**How it works**

Shared by the live loop and the bench replay. It holds the bridge, the transform (`None` until the
first pose under `--origin start`, or the start key), the wall headings (`walls`, section 7.9), the state of the automatic
stops, the pause, the latch, the shadow sink, the ego window, the counters and
the two log files. Its first line in `telemetry.log` is the run's configuration (`#P3CONFIG`).

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L555"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 555–615 (61 lines)</summary>

```python
def __init__(self, *, bridge: pb.Bridge, policy: pb.Policy, run_id: str, run_dir: str, start_xy,
             transform: Optional[pb.PoseTransform], map_rotation: float, lidar_index0_deg: float,
             latch: estop_mod.EmergencyStop, safety_mode: str, compact: bool, config: Dict,
             shadow=None, pose_point: str = "origin", min_interval_s: float = 0.4,
             ego_window_s: float = cfg.UPDATE_RATE, ego_jump_m: float = 0.0, lidar_raw_beams: int = LIDAR_RAW_BEAMS,
             pose_map: str = "nov2026", walls: Optional[pool_walls.WallHeading] = None,
             heading: str = "received", map_position: Optional[MapPosition] = None,
             stop_at_goal: bool = False, max_stale_frames: int = 0,
             target_hull: Optional[TargetHull] = None, correct_heading: bool = False) -> None:
    self.bridge, self.policy, self.run_id = bridge, policy, run_id
    self.start_xy, self.transform, self.map_rotation = start_xy, transform, map_rotation
    self.walls, self.heading = walls, heading   # the pool walls in the scans: a check of the received heading, or its source
    self.map_position = map_position            # --pose-source map: joins the two pose topics
    self.target_hull = target_hull              # --target-hull: draws the target's hull into the scan
    self.between: Deque = collections.deque(maxlen=600)     # frames of the scans between two decisions, for the hull only
    self.between_s: List[float] = []            # what they took since the last decision
    self.anchor_rotation: Optional[float] = None
    self.correct_heading = correct_heading      # --correct-heading: the rotation of the start is followed along the walls
    self.correction: Optional[pool_walls.WallCorrection] = None     # from the start on
    self.settings: List[str] = []               # the settings in words, on the panel until the start
    self.warning = ""                           # stays on the panel for the whole run
    self.stop_at_goal = stop_at_goal            # --stop-at-goal: zero commands once the goal is reached
    self.goal_k: Optional[int] = None
    self.max_stale_frames = int(max_stale_frames)   # 0: off
    self.stale_run = 0                          # decisions in a row without a fresh pose
    self.stopped: Optional[Dict] = None         # the first automatic stop: zero commands from then on
    self.layer_stopped = False                  # a safety layer in control has stopped the vessel for good
    self.stamps_are_local = False               # the frames carry this computer's own clock (a relay's arrival time)
    self.poll_keys: Optional[Callable[[], None]] = None     # the window's keys, read again before a command goes
    self.map_env = None                         # the map alone, for the panel before the start
    self.start_press: Optional[Dict] = None     # when and where SPACE started the policy
    self.paused = self.ending = False           # SPACE: zero commands until the next one; Esc: until the end
    self.pauses: List[Dict] = []
    self.brake_since: Optional[float] = None    # the layer's braking: when it began,
    self.brake_over = False                     # and that it has reached its end
    self.lost = False                           # stopped by the watchdog: overrides the operator's latch
    self.last_message: Optional[str] = None
    self.lidar_index0_deg = lidar_index0_deg
    self.latch, self.safety_mode, self.compact, self.config = latch, safety_mode, compact, config
    self.shadow = shadow
    self.pose_point, self.min_interval_s = pose_point, float(min_interval_s)
    self.ego = EgoWindow(ego_window_s, pose_map=pose_map, jump_m=ego_jump_m)
    self.skipped = 0
    self.decisions = open(os.path.join(run_dir, "decisions.jsonl"), "a", encoding="utf-8", buffering=1)
    self.raw = open(os.path.join(run_dir, "telemetry.log"), "a", encoding="utf-8", buffering=1)
    self.raw.write("#P3CONFIG," + json.dumps(pb.jsonable(config)) + "\n")
    self.header_written = False
    self.t_prev: Optional[float] = None
    self.request: Optional[str] = None
    self.release = False
    self.other_lines: List[Dict] = []
    self.trail: List[Tuple[float, float]] = []
    self.frames = 0
    self.errors = 0
    self.last: Optional[pb.Decision] = None
    self.lidar_raw_beams = int(lidar_raw_beams)
    self.line_kinds: collections.Counter = collections.Counter()
    self.not_decoded = 0                # lines kept from the decoder (`not_decodable`)
    self.decode_errors = 0              # lines the decoder raised on
    self.other_dropped = 0
    self._noticed: set = set()
```

</details>

<a id="udp_live_p3.FrameHandler.note_line"></a>

#### `FrameHandler.note_line()`

Log a received line as received.

```python
FrameHandler.note_line(line, now) -> Optional[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `line` | `str` | one received line of text |
| `now` | `float` | time of the call on the computer's monotonic clock [s] |

**Returns** `Optional[str]` – why the line must not be decoded, or None

**How it works**

Every received line is written to `telemetry.log` **first**, as received. A line that must not be
decoded is kept with its reason and announced once per reason; the function returns why. Every
other line is counted by kind. Unrecognised lines (IMU, anything new)
are kept for the decision record.

**Used by** [`FrameHandler.take`](#udp_live_p3.FrameHandler.take)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L708"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 708–723 (16 lines)</summary>

```python
def note_line(self, line: str, now: float) -> Optional[str]:
    """Log a received line as received.  Returns why it must not be decoded, or None."""
    self.raw.write(line + "\n")
    stripped = line.strip()
    why = not_decodable(stripped, self.lidar_raw_beams)
    if why is not None:
        self.not_decoded += 1
        self.line_kinds["not decoded"] += 1
        self._keep_other({"t_wall": now, "line": stripped, "not_decoded": why})
        self._notice(why, stripped)
        return why
    kind = next((k for k, rx in LINE_KINDS if rx.match(stripped)), "other") if stripped else "empty"
    self.line_kinds[kind] += 1
    if kind == "other":
        self._keep_other({"t_wall": now, "line": stripped})        # IMU, or anything new
    return None
```

</details>

<a id="udp_live_p3.FrameHandler.take"></a>

#### `FrameHandler.take()`

One received line (socket or log): logged, then decoded if it can be.

```python
FrameHandler.take(line, now, pose_sync) -> Optional[object]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `line` | `str` | one received line of text |
| `now` | `float` | time of the call on the computer's monotonic clock [s] |
| `pose_sync` |  | the pairing of scans and poses (`PoseSync`) |

**Returns** `Optional[object]` – a frame ready for the policy, or None

**How it works**

1. Logs the line, then feeds it to the pose sync. A refused line is replaced by an empty one, so
   that a frame waiting for its pose still times out on schedule.
2. When a frame is released, its velocities are set from the ego window here, not in `handle`.
   Several datagrams may be waiting, and newer pose lines read before the frame is handled would
   shift the window.
3. A decoder exception is caught, counted and kept, never raised: an unexpected line type cannot
   stop a session.
4. A scan between two decisions (`SCAN`, from a relay with `--all-scans`) is logged and counted first of all, and leaves here. It never
   reaches the pose sync or the ego window: ten plain LiDAR lines a second would make the decisions uneven, and
   a frame that waits for its pose would be replaced by the next one, so that a lost pose no longer shows. With `--target-hull` it is kept
   for `look_between`.

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `p3_stop_tests.Case.frame`, `p3_stop_tests.between_tests`, `p3_stop_tests.speed_test` and 1 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L725"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 725–753 (29 lines)</summary>

```python
def take(self, line: str, now: float, pose_sync) -> Optional[object]:
    """One received line (socket or log): logged, then decoded if it can be.

    Returns the frame `pose_sync` releases, or None.  A line the decoder cannot use is logged
    and counted, never raised, so an unexpected line type cannot stop a session.  Such a line
    still gives `pose_sync` an empty line, so a frame held for its pose times out on time.
    """
    between = BETWEEN_LINE.match(line.strip())
    if between is not None:                     # a scan between two decisions: the lines below never see it
        self.raw.write(line + "\n")
        self.line_kinds["scan between"] += 1
        if self.target_hull is not None:
            self._keep_between(between["stamp"] + between["body"], pose_sync)
        return None
    if self.note_line(line, now) is not None:
        line = ""
    elif self.map_position is not None:
        line = self.map_position.line(line)
    self.ego.feed(line)
    try:
        frame = pose_sync.push(line, now)
        # Here, not in `handle`: newer pose lines may be read before the frame is handled.
        return None if frame is None else self.ego.apply(frame)
    except Exception as exc:
        self.decode_errors += 1
        why = f"decoder error, {type(exc).__name__}"
        self._keep_other({"t_wall": now, "line": line.strip(), "not_decoded": f"{why}: {exc}"})
        self._notice(why, line.strip())
        return None
```

</details>

**`_keep_between` and `look_between`**

- They are looked at in the order of time, before the decision scan that follows them is drawn, also after a backlog.
- The live loop calls it as soon as nothing else waits, so that the next command need not wait for them. When they are looked at does not
  change what is found.
- An error in one of them is noted and costs that scan only. It sends no command.

<a id="udp_live_p3.FrameHandler._keep_between"></a>

#### `FrameHandler._keep_between()`

A scan between two decisions, with the last pose if that is as near as a decision's must be; dropped otherwise.

```python
FrameHandler._keep_between(line, pose_sync) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `line` | `str` | the line without its name, as a LiDAR line |
| `pose_sync` |  | pairs scans with poses; its decoder holds the last pose |

**Used by** [`FrameHandler.take`](#udp_live_p3.FrameHandler.take)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L755), lines 755–765</sub>

```python
def _keep_between(self, line: str, pose_sync) -> None:
    """A scan between two decisions, with the last pose if that is as near as a decision's must be; dropped otherwise."""
    decoder = pose_sync.decoder
    try:
        if decoder._last_pose is None or not_decodable(line, self.lidar_raw_beams):
            return
        frame = decoder.feed(line)              # a LiDAR line changes nothing in the decoder
        if abs(frame.t_sec - decoder._last_pose_t) <= pose_sync.match_s:
            self.between.append(frame)
    except Exception as exc:
        self._notice(f"scan between, {type(exc).__name__}", line)
```

<a id="udp_live_p3.FrameHandler.look_between"></a>

#### `FrameHandler.look_between()`

The scans between two decisions, up to this time, to the hull and the squares.

```python
FrameHandler.look_between(before=math.inf) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `before` | `float` | `math.inf` | only the scans from before this time [s] |

**Used by** `p3_stop_tests.between_tests`, `FrameHandler._handle`, `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L767), lines 767–778</sub>

```python
def look_between(self, before: float = math.inf) -> None:
    """The scans between two decisions, up to this time, to the hull and the squares.  Those from before the first
    decision are left out, as that decision starts the run."""
    while self.between and self.between[0].t_sec < before:
        frame, start = self.between.popleft(), time.perf_counter()
        if self.t_prev is None or frame.t_sec <= self.t_prev:
            continue
        try:
            self.target_hull.look(self._sensor(frame))
        except Exception as exc:                # one scan less; the decisions go on
            self._notice(f"scan between, {type(exc).__name__}: {exc}", frame.ts_str)
        self.between_s.append(time.perf_counter() - start)
```

<a id="udp_live_p3.FrameHandler.handle"></a>

#### `FrameHandler.handle()`

Make one decision and send its command.

```python
FrameHandler.handle(
    frame, fresh, pose_age_s, pose_wait_s, t_release, send) -> Optional[pb.Decision]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `frame` |  | the frame of one LiDAR scan with its pose (`BluefinFrame`) |
| `fresh` | `bool` | the pose in the frame belongs to this scan |
| `pose_age_s` | `float` | age of the pose at the scan [s] |
| `pose_wait_s` | `float` | time the scan waited for its pose [s] |
| `t_release` | `float` | time the frame was released to the policy [s] |
| `send` | `Callable[[str], bool]` | function that sends one message to the vessel and says whether it went out |

**Returns** `Optional[pb.Decision]` – the decision, or None when the frame was skipped or failed

**How it works**

Any error while handling a frame is logged, and **zero propulsion is sent**
(`$CMD,0.00,0.00`); the program carries on with the next frame.

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `p3_stop_tests.Case.frame`, `p3_stop_tests.between_tests`, `p3_stop_tests.speed_test` and 1 more

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L780), lines 780–790</sub>

```python
def handle(self, frame, *, fresh: bool, pose_age_s: float, pose_wait_s: float, t_release: float,
           send: Callable[[str], bool]) -> Optional[pb.Decision]:
    try:
        return self._handle(frame, fresh, pose_age_s, pose_wait_s, t_release, send)
    except Exception as exc:            # a frame the bridge cannot use: stop propulsion, carry on
        self.errors += 1
        print(f"[P3 ERROR] {type(exc).__name__}: {exc}")
        self.decisions.write(json.dumps({"type": "error", "run_id": self.run_id, "t_frame": frame.t_sec,
                                         "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        send("$CMD,0.00,0.00")
        return None
```

1. **Decimation.** A frame less than 0.4 s after the last decision is skipped (counted). A faster
   telemetry stream is thus reduced to the decision rate.
2. **Anchor.** Without a start key, the first frame anchors the transform (`anchor`, below); with one,
   that was done at the press.
3. **Sensor frame** in the simulator's conventions, with the staleness flag and the missed
   intervals. With `--correct-heading` the heading correction is brought up to date first (`_follow_walls`).
4. **Operator latch.** It is run with the time step since the last decision and the measured surge.
   A pending E request starts a stop. A pending release is consumed once the latch leaves HOLDING.
   State changes are printed. While the latch is active, its S2 becomes the override.

With `--target-hull`, the scans between are looked at before step 3, with the correction of the decision before them. After it the target's hull and the static squares are drawn into the
sensor frame (section 7.10).

<details>
<summary>Source: <code>FrameHandler._handle</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L792"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 792–822 (31 lines)</summary>

```python
def _handle(self, frame, fresh, pose_age_s, pose_wait_s, t_release, send):
    # One decision per decision interval: a faster telemetry stream (P-1) is decimated.
    if self.t_prev is not None and frame.t_sec - self.t_prev < self.min_interval_s:
        self.skipped += 1
        return None
    if self.transform is None:                  # no start key: the first pose received
        if self.walls is not None:
            self.walls.add(t_release, frame.lidar_m, frame.yaw_deg)
        self.anchor(frame.x_m, frame.y_m, frame.yaw_deg)
    if self.target_hull is not None:
        self.look_between(frame.t_sec)          # placed with the heading correction of the decision before them
    if self.correction is not None:
        self._follow_walls(frame, fresh)
    sensor = self._sensor(frame, pose_stale=not fresh, missed_cycles=pb.missed_cycles(frame.t_sec, self.t_prev))
    if self.target_hull is not None:
        t_draw = time.perf_counter()
        sensor = self.target_hull.draw(sensor)
        self.target_hull.report["seconds"] = time.perf_counter() - t_draw
        if self.between_s:
            self.target_hull.report["seconds_between"], self.between_s = self.between_s, []
    dt_cmd = cfg.UPDATE_RATE if self.t_prev is None else max(1e-3, frame.t_sec - self.t_prev)
    self.t_prev = frame.t_sec
    before = self.latch.state
    s2_latch, state = apply_emergency_stop(self.latch, 0.0, t=frame.t_sec, dt=dt_cmd, u=sensor.ego[0],
                                              request=self.request, release=self.release)
    self.request = None
    if state != estop_mod.HOLDING:
        self.release = False
    if state != before:
        print(f"[E-STOP] {before} -> {state} at t={frame.t_sec:.2f}s")
    override = s2_latch if self.latch.active else None
```

</details>

5. **Decision.** `Bridge.decide`, with `_issue` (below) as its last step.
6. **Automatic stops** (section 7.7). With `--stop-at-goal`, the goal test and the end-of-path test
   run on this frame's pose. A number of decisions in a row without a fresh pose
   (`--max-stale-frames`) also stops the run.
7. **Command.** While the run is stopped, `$CMD,0.00,0.00` replaces the policy's command, which is
   still logged. The operator's latch comes before an automatic stop, because its astern command
   would be lost otherwise, and so does the braking of a safety layer in control (`_layer_may_brake`). The message is sent at once and the send time taken.
8. On the first decision, the run header is written.
9. The decision is handed to the shadow sink, after the command has gone.

<details>
<summary>Source: <code>FrameHandler._handle</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L824"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 824–856 (33 lines)</summary>

```python
decision = self.bridge.decide(sensor, override_s2=override, adjust=self._issue)
c = decision.command
self.stale_run = 0 if fresh else self.stale_run + 1
if self.stop_at_goal and self.stopped is None:
    if goal_reached(self.bridge.env):       # the simulator's goal test, on this frame's pose
        self.goal_k = decision.k
        self.stop("goal", f"goal reached at decision {decision.k}")
    elif past_path_end(self.bridge.env):
        self.stop("path end", "past the end of the path, goal missed")
if self.max_stale_frames and self.stale_run >= self.max_stale_frames:
    self.stop("pose lost", f"no fresh pose for {self.stale_run} decisions"
              + (f" ({self.map_position.problem})" if self.map_position is not None and self.map_position.problem else ""))
# The operator's latch comes before an automatic stop (its astern would be lost otherwise),
# and so does the braking of a safety layer in control.
message = c.message()
if self.stopped is not None and (self.lost or not (self.latch.active or self._layer_may_brake(c))):
    message = EXIT_ZERO
self.last_message = message
sent = send(message)
t_sent = time.perf_counter()
since_stamp = seconds_since(frame.ts_str) if self.stamps_are_local else None
if decision.safety is not None and decision.safety.committed is not None and not self.layer_stopped:
    self.layer_stopped = True
    print(f"\a[P3] *** SAFETY LAYER STOP at decision {decision.k}: the layer holds the vessel for the rest of "
          "the run; take over by radio control, then Esc ***")
if not self.header_written:
    header = pb.run_header(run_id=self.run_id, policy=self.policy, env=self.bridge.env,
                           safety=self.safety_mode, extra=self.config)
    self.decisions.write(json.dumps(header, allow_nan=False) + "\n")
    self.header_written = True
if self.shadow is not None:
    self.shadow(decision)
t_shadow = time.perf_counter()
```

</details>

10. **A stop by a safety layer in control** is announced once, with a bell. From then on the panel shows it.
11. **The decision record**, on the frame's clock:
   - the bridge's record plus the perception (tracks, contexts) and the active layer's decision;
   - the raw telemetry values, including the decoder's sway with its port-positive sign;
   - how fresh the pose was, how long the frame waited, and the span of the ego estimate;
   - the unrecognised lines since the last decision;
   - the latch state, whether the command was sent, the message actually sent (`sent_message`), the
     kind of automatic stop (`auto_stop`, and `goal_stop` for the goal), and the timings.
     `lidar_line_to_sent` is the time from the LiDAR line's arrival to the command, including the wait for the pose.
     `stamp_to_sent` starts at the scan's arrival at the relay instead, so that it includes the time a
     frame waited behind a slow decision; it is logged only when the relay stamps with this computer's
     clock.
12. A one-line `#P3` summary goes into `telemetry.log` (decision index, stamp, actions, command,
    source, latch state; the message actually sent, with the kind of an automatic stop as its source), so
    the raw log alone shows what was sent.
13. The estimated position is added to the window's track.

<details>
<summary>Source: <code>FrameHandler._handle</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L858"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 858–897 (40 lines)</summary>

```python
record = pb.decision_record(decision, run_id=self.run_id)
record["perception"] = pb.perception_record(self.bridge.env)
if self.target_hull is not None:
    record["target_hull"] = self.target_hull.report
if self.correction is not None:
    record["heading_correction"] = {"deg": self.correction_deg(), "since_start_deg": self.correction.rotation - self.correction.start,
                                    "reading_deg": self.correction.readings[-1], "problem": self.correction.problem}
if decision.safety is not None:
    record["safety"] = pb.safety_record(decision.safety, compact=self.compact)
record["telemetry"] = {
    "ts": frame.ts_str, "seq": frame.seq, "x": frame.x_m, "y": frame.y_m, "yaw": frame.yaw_deg,
    "u": frame.u_body_mps, "v_port": frame.v_body_mps, "yaw_rate": frame.yaw_rate, "speed": frame.speed_mps,
    "s1": frame.s1, "s2": frame.s2, "hdg_ref": frame.hdg_ref_deg, "pose_fresh": bool(fresh),
    "pose_age_s": pose_age_s, "pose_wait_s": pose_wait_s, "ego_dt_s": self.ego.dt_s, "imu": None}
record["other_lines"], self.other_lines = self.other_lines, []
if self.other_dropped:
    record["other_lines_dropped"], self.other_dropped = self.other_dropped, 0
record["operator_stop"] = {"state": self.latch.state,
                           "reason": self.latch.events[-1].reason if self.latch.active else ""}
record["sent"] = bool(sent)
record["sent_message"] = message
record["goal_stop"] = self.goal_k is not None
record["auto_stop"] = None if self.stopped is None else self.stopped["kind"]
record["paused"] = self.paused
record["clock"] = {"t_wall_released": t_release, "t_wall_sent": t_sent}
record["seconds"].update(release_to_sent=t_sent - t_release,
                         lidar_line_to_sent=(t_sent - t_release) + float(pose_wait_s),
                         shadow_handoff=t_shadow - t_sent)
if since_stamp is not None:                 # from the scan's arrival at the relay, waiting time included
    record["seconds"]["stamp_to_sent"] = since_stamp
self.decisions.write(json.dumps(pb.jsonable(record), allow_nan=False) + "\n")
self.raw.write(f"#P3,k={decision.k},ts={frame.ts_str},a0={decision.action[0]:+.6f},"
               f"a1={decision.action[1]:+.6f},cmd='{message}',sent={int(bool(sent))},"
               f"source={self.stopped['kind'] if message == EXIT_ZERO and self.stopped else c.source},"
               f"estop={self.latch.state}\n")
x, y, _ = self.bridge.env.estimated_pose()
self.trail.append((x, y))
self.frames += 1
self.last = decision
return decision
```

</details>

<a id="udp_live_p3.FrameHandler.anchor"></a>

#### `FrameHandler.anchor()`

--origin start: this telemetry pose becomes the path's start.

```python
FrameHandler.anchor(x, y, yaw_deg) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `x`, `y` | `float` | position in the telemetry's frame [m] |
| `yaw_deg` | `float` | heading in the telemetry's frame [deg] |

**Raises** `ValueError`

**How it works**

Builds the transform that puts this pose at the path start. The path is never turned to the vessel. With
`--heading walls`, the rotation is the
one measured on the pool walls (section 7.9), so the vessel starts at its true heading; without a wall in the
scans it raises an error and nothing is anchored. With `--heading received` (the default) the rotation is
`--map-rotation`, 0 by default, and the heading passes unchanged. The rotation is printed and kept in the
summary as `anchor_rotation_deg`. With `--correct-heading` the start is that of `--heading walls`, whichever is given, and the
correction starts from its rotation.

**Used by** `FrameHandler._handle`, `StartKey.start`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L627"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 627–645 (19 lines)</summary>

```python
def anchor(self, x: float, y: float, yaw_deg: float) -> None:
    """--origin start: this telemetry pose becomes the path's start.  The path is never turned to the vessel:
    the heading is the received one, or the one measured on the pool walls (--heading)."""
    rotation = self.map_rotation
    if self.heading == "walls":
        rotation = self.walls.rotation()
        if rotation is None:
            raise ValueError("--heading walls: no pool wall in the scan")
    off = pool_walls.wrap(yaw_deg + rotation - path_heading(self.bridge.built))
    print(f"[P3] heading {'from the pool walls' if self.heading == 'walls' else 'as received'}: {off:+.1f} deg off the path, {points(off)}; "
          f"received {yaw_deg:.1f} deg, rotation {rotation:+.1f} deg"
          + (f"; {walls_say(self.walls)}" if self.walls else ""))
    if self.map_position is not None:
        self.map_position.fix()
        print(f"[P3] x and y from /map_odom, turned by {-self.map_position.turn_deg:+.1f} deg to the odometry's heading, fixed for the run")
    self.anchor_rotation = rotation
    self.transform = pb.PoseTransform.anchored((x, y), self.start_xy, rotation)
    if self.correct_heading:
        self.correction = pool_walls.WallCorrection(rotation, self.lidar_index0_deg, [s[1] for s in self.walls.scans])
```

</details>

**`_follow_walls` and `_sensor`**

The correction reaches the policy, the hull, the squares and the scans between through this one place.

| Source of x and y | Steps of x and y | Heading | Surge and sway | Yaw rate |
| --- | --- | --- | --- | --- |
| odometry | turned by the correction, about the vessel's present place | turned | unchanged: steps and heading turn together | unchanged |
| `/map_odom` | the rotation of the start: they do not follow the odometry's heading | turned | resolved anew along the corrected heading | unchanged |

The yaw rate never contains the correction: it is formed from the received headings.

<a id="udp_live_p3.FrameHandler._follow_walls"></a>

#### `FrameHandler._follow_walls()`

--correct-heading, once per decision.

```python
FrameHandler._follow_walls(frame, fresh) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `frame` |  | the decision's frame, as decoded |
| `fresh` | `bool` | False when the frame came without its own pose |

**Used by** `FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L647), lines 647–653</sub>

```python
def _follow_walls(self, frame, fresh: bool) -> None:
    """--correct-heading, once per decision.  The odometry's x and y are steps along its own heading, so they turn with
    it, about the vessel's present place: it does not jump.  The steps of /map_odom do not follow the odometry's
    heading: they keep the rotation of the start, and `_sensor` turns the heading alone."""
    self.correction.add(frame.lidar_m, frame.yaw_deg, fresh)
    if self.map_position is None:
        self.transform = self.transform.turned((frame.x_m, frame.y_m), self.correction.rotation)
```

<a id="udp_live_p3.FrameHandler._sensor"></a>

#### `FrameHandler._sensor()`

The frame on the map.

```python
FrameHandler._sensor(frame, **about)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `frame` | a decoded frame |
| `**about` | `pose_stale` and `missed_cycles` of a decision |

**Returns** the frame on the map, for the policy (`SensorFrame`)

**Used by** [`FrameHandler.look_between`](#udp_live_p3.FrameHandler.look_between), `FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L655), lines 655–661</sub>

```python
def _sensor(self, frame, **about):
    """The frame on the map."""
    if self.correction is not None and self.correction.rotation != self.transform.rotation_deg:
        turn = self.correction.rotation - self.transform.rotation_deg       # surge and sway anew, along the corrected heading
        cos, sin, u, port = math.cos(math.radians(turn)), math.sin(math.radians(turn)), frame.u_body_mps, frame.v_body_mps
        frame = dataclasses.replace(frame, yaw_deg=frame.yaw_deg + turn, u_body_mps=u * cos - port * sin, v_body_mps=port * cos + u * sin)
    return pb.frame_to_sensor(frame, self.transform, lidar_index0_deg=self.lidar_index0_deg, pose_point=self.pose_point, **about)
```

**`correction_deg` and `_issue`**

Called by `Bridge.decide` between the resolved command and everything that is told about it, so the
layer and the next observation see what really went out:

- the window's keys are read once more, so a key pressed during a slow decision acts on this command;
- the operator's stop passes unchanged;
- the braking of a safety layer in control ends in zero commands, once the measured surge is at the
  latch's stop speed or after the latch's longest braking time (8 s). It stays ended until the layer
  stops asking for it;
- in a pause, and once Esc was pressed, zeros go.

<a id="udp_live_p3.FrameHandler.correction_deg"></a>

#### `FrameHandler.correction_deg()`

What --correct-heading adds to the received heading now, deg clockwise (--map-rotation is not part of it).

```python
FrameHandler.correction_deg() -> float
```

**Returns** `float`

**Used by** `FrameHandler._handle`, [`status_lines`](#udp_live_p3.status_lines), [`finish`](#udp_live_p3.finish)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L663), lines 663–665</sub>

```python
def correction_deg(self) -> float:
    """What --correct-heading adds to the received heading now, deg clockwise (--map-rotation is not part of it)."""
    return pool_walls.wrap(self.correction.rotation - self.map_rotation)
```

<a id="udp_live_p3.FrameHandler._issue"></a>

#### `FrameHandler._issue()`

The command that goes out: the pause and the end of the layer's braking replace it by zeros.

```python
FrameHandler._issue(command) -> pb.Command
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `command` | `pb.Command` | the command as resolved (`Command`) |

**Returns** `pb.Command` – the command that goes out

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L674"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 674–690 (17 lines)</summary>

```python
def _issue(self, command: pb.Command) -> pb.Command:
    """The command that goes out: the pause and the end of the layer's braking replace it by zeros."""
    if self.poll_keys is not None:
        self.poll_keys()
    if command.source == "operator":
        return command
    if command.source != "layer brake" or self.paused:      # a pause does not use up its time
        self.brake_since, self.brake_over = None, False
    elif not self.brake_over:
        self.brake_since = self.t_prev if self.brake_since is None else self.brake_since
        surge, braked = self.bridge.env._observed_surge, self.t_prev - self.brake_since
        if surge <= self.latch.stop_speed or braked >= self.latch.max_brake_s:
            self.brake_over = True
            print(f"[P3] the layer's braking ends after {braked:.1f} s at {surge:+.2f} m/s: zero commands")
    if self.paused or self.ending:
        return zero_command("paused" if self.paused else "ending")
    return zero_command("layer brake over") if self.brake_over else command
```

</details>

<a id="udp_live_p3.FrameHandler._layer_may_brake"></a>

#### `FrameHandler._layer_may_brake()`

After the goal or the path's end, but never on a pose that is no longer measured.

```python
FrameHandler._layer_may_brake(command) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `command` | `pb.Command` | the command of this decision (`Command`) |

**Returns** `bool` – True when the layer's braking goes out although the run has stopped

**How it works**

After the goal or the end of the path the layer may still brake, on a pose that is still measured.

**Used by** `FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L692), lines 692–695</sub>

```python
def _layer_may_brake(self, command: pb.Command) -> bool:
    """After the goal or the path's end, but never on a pose that is no longer measured."""
    pose_lost = self.max_stale_frames and self.stale_run >= self.max_stale_frames
    return command.source == "layer brake" and self.stopped["kind"] in ("goal", "path end") and not pose_lost
```

**`note_event` and `zero_command`**

The zero command with its executed action, (0, −1): what the next observation carries.

<a id="udp_live_p3.FrameHandler.note_event"></a>

#### `FrameHandler.note_event()`

A key press that changed the run: in `decisions.jsonl` and in `telemetry.log`.

```python
FrameHandler.note_event(kind, **details) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `kind` | `str` | `pause` or `continue` |
| `**details` |  | further fields of the line |

**Used by** `StartKey.press`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L667), lines 667–672</sub>

```python
def note_event(self, kind: str, **details) -> None:
    """A key press that changed the run: in `decisions.jsonl` and in `telemetry.log`."""
    k = None if self.last is None else self.last.k
    text = json.dumps(pb.jsonable({"type": kind, "run_id": self.run_id, "after_decision": k, **details}))
    self.decisions.write(text + "\n")
    self.raw.write(f"#P3{kind.upper()},{text}\n")
```

<a id="udp_live_p3.zero_command"></a>

#### `zero_command()`

Rudder centred, propulsion off, as a command the next observation carries.

```python
zero_command(source) -> pb.Command
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `source` | `str` | what asked for it, kept in the log |

**Returns** `pb.Command`

**Used by** [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), [`FrameHandler._issue`](#udp_live_p3.FrameHandler._issue), `StartKey.press`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1138), lines 1138–1142</sub>

```python
def zero_command(source: str) -> pb.Command:
    """Rudder centred, propulsion off, as a command the next observation carries."""
    # The rudder's sign keeps "-0.00" out of the message.
    return dataclasses.replace(pb.resolve_command(np.zeros(2), override_s2=0.0), rudder_pct=0.0 * pb.RUDDER_SIGN,
                               source=source)
```

### 7.6 Video and the operator panel

<a id="udp_live_p3.VideoRecorder"></a>

#### `class VideoRecorder`

The operator panel to MP4 (OpenCV, mp4v), as the July bridge's --record-video.

```python
class VideoRecorder(path, fps, size)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the video file (MP4) |
| `fps` | `float` | frames per second |
| `size` |  | width and height of the window [pixels] |

**How it works**

Records the panel to MP4 without slowing the commands. It is on by default whenever the window
is open (`display.mp4` in the run folder); `--no-record-video` turns it off.

- at most one frame per 1/fps is copied from the window, as raw RGB bytes
  (`pygame.image.tobytes`: about 5 ms for 1280 × 720, against about 25 ms for
  `surfarray.array3d`, with the same pixels);
- the colour conversion (the bytes read as a height × width × 3 array, pygame's RGB to OpenCV's
  BGR) and the encoding run in a writer thread;
- the queue holds at most two seconds of frames. When it is full, the newest frame is dropped and
  counted, instead of memory growing without bound.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L907"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 907–965 (59 lines)</summary>

```python
class VideoRecorder:
    """The operator panel to MP4 (OpenCV, mp4v), as the July bridge's --record-video.

    A frame is copied from the window at most once per 1/fps, as raw RGB bytes (about 5 ms for
    1280 x 720, against about 25 ms for `surfarray.array3d`); the colour conversion and the
    encoding run in a writer thread, so recording never delays a command.  When the writer falls
    behind, the newest frame is dropped and counted rather than queued without bound.
    """

    def __init__(self, path: str, fps: float, size) -> None:
        import cv2                      # inside: optional, only a recorded window needs it
        self.cv2 = cv2
        self.path, self.fps = path, float(fps)
        self.period = 1.0 / self.fps
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (int(size[0]), int(size[1])))
        if not self.writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter could not open {path}")
        self.size = (int(size[0]), int(size[1]))
        self.tobytes = None                     # pygame.image.tobytes (tostring before pygame 2.1.3)
        self.frames = self.dropped = 0
        self.next_due: Optional[float] = None
        self.t_first: Optional[float] = None
        self.t_last: Optional[float] = None
        self.queue = queue.Queue(maxsize=max(2, int(2 * self.fps)))
        self.thread = threading.Thread(target=self._write, name="video-writer", daemon=True)
        self.thread.start()

    def offer(self, pg, surface) -> None:
        now = time.perf_counter()
        if self.next_due is not None and now < self.next_due:
            return
        self.next_due = max(now, (self.next_due or now) + self.period)
        self.t_first = now if self.t_first is None else self.t_first
        self.t_last = now
        if self.tobytes is None:
            self.tobytes = getattr(pg.image, "tobytes", None) or pg.image.tostring
        try:
            self.queue.put_nowait(self.tobytes(surface, "RGB"))      # a copy, rows of RGB
        except queue.Full:
            self.dropped += 1

    def _write(self) -> None:
        while True:
            frame = self.queue.get()
            if frame is None:
                return
            rgb = np.frombuffer(frame, np.uint8).reshape(self.size[1], self.size[0], 3)
            bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
            self.writer.write(bgr)
            self.frames += 1

    def close(self) -> Dict:
        self.queue.put(None)
        self.thread.join(timeout=60.0)
        self.writer.release()
        wall = 0.0 if self.t_first is None else self.t_last - self.t_first + self.period
        return {"path": os.path.abspath(self.path), "fps": self.fps, "frames": self.frames,
                "dropped": self.dropped, "video_s": round(self.frames / self.fps, 2),
                "wall_s": round(wall, 2)}
```

</details>

<a id="udp_live_p3.Display"></a>

#### `class Display`

A plain operator panel: map, scan, tracks, command, stop and shadow state.

```python
class Display(title)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `title` | `str` | window title |

**How it works**

The operator's window (1280 × 720):

- keys: SPACE starts, pauses and continues (section 7.8), Esc quits, E requests the stop, R releases it;
- left side: the status lines;
- right side, the map, with the scenario's fixed size scaled to fit:
  - the boundary, the panels, the reference path and the track;
  - the LiDAR returns, drawn from the sensor's mounting position (`tracking.sensor_origin`);
  - each track as a circle, orange if dynamic, with a 2 s velocity vector;
  - the own ship with its heading;
- a banner in large type with a frame around the window for a stop or lost telemetry (section 7.7);
- a warning when another window has the keyboard, because the keys then do not reach this one.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L971"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 971–1051 (81 lines)</summary>

```python
class Display:
    """A plain operator panel: map, scan, tracks, command, stop and shadow state."""

    def __init__(self, title: str) -> None:
        self.pg = pygame
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((1280, 720))
        self.font = pygame.font.SysFont("consolas", 17) or pygame.font.Font(None, 17)
        self.big = pygame.font.SysFont("consolas", 40, bold=True) or pygame.font.Font(None, 40)
        self.clock = pygame.time.Clock()
        self.recorder: Optional[VideoRecorder] = None

    def events(self) -> List[str]:
        out = []
        for event in self.pg.event.get():
            if event.type == self.pg.QUIT:
                out.append("quit")
            elif event.type == self.pg.KEYDOWN:
                out.append({self.pg.K_ESCAPE: "quit", self.pg.K_e: "stop", self.pg.K_r: "release",
                            self.pg.K_SPACE: "space"}.get(event.key, ""))
        return out

    def draw(self, lines: List[str], env, trail, banner, waiting: bool = False, preview=None, drawn=()) -> None:
        """`waiting`: before the start `env` is the map only, and `preview` the vessel and its scan, if known.
        `drawn`: the hull and the squares as drawn into the scan (`target_hull.shapes`)."""
        pg, screen = self.pg, self.screen
        screen.fill((20, 20, 25))
        y = 10
        if banner is not None:
            for text in banner[0].split("\n"):
                screen.blit(self.big.render(text, True, banner[1]), (10, y))
                y += 46
            pg.draw.rect(screen, banner[1], screen.get_rect(), 8)
        for s in (part for line in lines for part in textwrap.wrap(line, 88, subsequent_indent="       ", drop_whitespace=False)):
            screen.blit(self.font.render(s, True, (235, 235, 245)), (10, y))
            y += 21
        if not pg.key.get_focused():                # the keys reach the window in front only
            screen.blit(self.font.render("KEYS OFF: click this window for SPACE, Esc, E and R", True, (255, 200, 60)), (10, y))
        if env is not None:
            rect = pg.Rect(840, 0, 440, 720)
            scale = min(rect.width / (cfg.MAP_WIDTH + 1.0), rect.height / (cfg.MAP_HEIGHT + 1.0))

            left = rect.x + 0.5 * (rect.width - cfg.MAP_WIDTH * scale)      # room for the pool's walls, outside the map

            def w2s(p):
                return (int(left + float(p[0]) * scale), int(rect.bottom - (float(p[1]) + 0.5) * scale))

            pg.draw.polygon(screen, (160, 80, 80), [w2s(p) for p in env.boundary_polygon], 2)
            for poly in env.obstacles:
                pg.draw.polygon(screen, (200, 60, 60), [w2s(p) for p in poly], 0)
            pg.draw.lines(screen, (80, 220, 120), False, [w2s(p) for p in env.path.points], 2)
            if len(trail) > 1:
                pg.draw.lines(screen, (90, 160, 255), False, [w2s(p) for p in trail], 2)
            pose, ranges = (env.estimated_pose(), env.raw_ranges) if not waiting else (preview.pose, preview.ranges) if preview else (None, ())
        if env is not None and pose is not None:
            x, y_, h = pose
            ranges = np.asarray(ranges)
            mask = ranges < cfg.LIDAR_RANGE - 1e-5
            sx, sy = tracking.sensor_origin(x, y_, h)
            ang = np.radians(np.asarray(env.lidar.bearings)[mask] + h)
            for px, py in zip(sx + ranges[mask] * np.sin(ang), sy + ranges[mask] * np.cos(ang)):
                q = w2s((px, py))
                if rect.collidepoint(q):
                    screen.set_at(q, (230, 230, 120))
            for kind, corners in drawn:
                pg.draw.polygon(screen, (90, 220, 230) if kind == "hull" else (200, 120, 230), [w2s(p) for p in corners], 2)
            for t in [] if waiting else env.tracker.tracks:
                colour = (255, 120, 40) if t.is_dynamic else (120, 120, 120)
                pg.draw.circle(screen, colour, w2s(t.position), 6, 2)
                pg.draw.line(screen, colour, w2s(t.position), w2s(t.position + 2.0 * t.velocity), 2)
            a = math.radians(h)
            pg.draw.circle(screen, (255, 255, 255), w2s((x, y_)), 5)
            pg.draw.line(screen, (255, 255, 255), w2s((x, y_)), w2s((x + 0.9 * math.sin(a), y_ + 0.9 * math.cos(a))), 2)
        pg.display.flip()
        if self.recorder is not None:
            self.recorder.offer(pg, screen)
        self.clock.tick(60)

    def close(self) -> None:
        self.pg.quit()
```

</details>

<a id="udp_live_p3.status_lines"></a>

#### `status_lines()`

The text of the operator's panel.

```python
status_lines(handler, run_id, geometry, safety, send, stats, pose_sync) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `handler` | `FrameHandler` | the frame handler (`FrameHandler`) |
| `run_id` |  | name of the run |
| `geometry` |  | text naming the scenario, for the panel and the summary |
| `safety` |  | safety mode |
| `send` |  | whether commands are sent |
| `stats` |  | counts of the program's loop |
| `pose_sync` |  | the pairing of scans and poses (`PoseSync`) |

**Returns** `List[str]` – the lines

**How it works**

The panel's text:

- the run, its geometry, the safety mode and whether commands are sent;
- the line, decision, backlog, stale and error counts;
- the latest pose, ego motion, action and command (with the vessel's rudder value and its source),
  marked NOT SENT when something else went out, and the message last sent;
- the tracks and the encounter contexts;
- with `--correct-heading`, the present correction, and why it is kept when the walls cannot be followed;
- the timings and the operator stop's state;
- the layer's latest decision: its reason, whether it would change the command, its stop
  commitment, and how many decisions the shadow worker is behind.

**Used by** [`p3_stop_tests.frame_tests`](field_bench_tools.md#p3_stop_tests.frame_tests), `p3_stop_tests.hull_tests`, [`p3_stop_tests.config_tests`](field_bench_tools.md#p3_stop_tests.config_tests), `p3_stop_tests.correction_tests`, `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1054"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1054–1092 (39 lines)</summary>

```python
def status_lines(handler: FrameHandler, *, run_id, geometry, safety, send, stats, pose_sync) -> List[str]:
    d = handler.last
    lines = [f"run {run_id}  {geometry}  safety={safety}  send={'yes' if send else 'no'}",
             f"lines={stats['lines']} decisions={handler.frames} backlog={stats['backlog_frames']} "
             f"stale={pose_sync.stale}/{pose_sync.released} errors={handler.errors} "
             f"not_decoded={handler.not_decoded + handler.decode_errors}"]
    lines += [f"WARNING: {handler.warning}"] if handler.warning else []
    if d is None:
        k = handler.line_kinds
        return handler.settings + lines + [f"lines so far: pose {k['pose']}, LiDAR {k['lidar']}, other {k['other']}, "
                        f"not decoded {handler.not_decoded + handler.decode_errors}"]
    env, c, s = handler.bridge.env, d.command, d.sensor
    x, y, h = env.estimated_pose()
    lines += [f"t={s.t:.2f}s  pose x={x:+.2f} y={y:+.2f} hdg={h:6.1f}  "
              f"ego u={s.ego[0]:+.2f} v={s.ego[1]:+.2f} r={s.ego[2]:+.1f}",
              f"action a0={d.action[0]:+.3f} a1={d.action[1]:+.3f}",
              f"command rudder={c.rudder_pct:+.1f}% (vessel {c.vessel_rudder:+.1f}) rpm={c.rpm:.2f} "
              f"S2={c.s2:.1f} [{c.source}]" + (" NOT SENT" if handler.last_message != c.message() else ""),
              f"last sent {handler.last_message}" + ("" if send else " (--no-send)")
              + (f"  [{handler.stopped['kind']} stop]" if handler.stopped else ""),
              f"tracks={len(env.tracker.tracks)} dynamic={len(env.tracks)} "
              f"contexts={[(k, v.cls, v.state) for k, v in env.encounter_contexts.items()]}",
              f"timing obs={1e3 * d.seconds['observation']:.0f} ms policy={1e3 * d.seconds['policy']:.1f} ms",
              f"OPERATOR STOP: {handler.latch.state.upper()}   (E stop, R release)"]
    if handler.correction is not None:
        q = handler.correction
        lines.append(f"heading correction by the walls {handler.correction_deg():+.1f} deg, {q.rotation - q.start:+.1f} since the start"
                     + (f"; KEPT, {q.problem.upper()}" if q.problem else ""))
    if handler.target_hull is not None:
        lines += handler.target_hull.say()
    if d.safety is not None:
        lines.append(f"E1 ACTIVE: {d.safety.why} changed={d.safety.changed} brake={d.safety.brake} "
                     f"stop={d.safety.committed} {1e3 * d.safety.seconds:.0f} ms")
    elif handler.shadow is not None and handler.shadow.last:
        last = handler.shadow.last
        lines.append(f"E1 shadow k={last['k']} (lag {d.k - int(last['k'])}): {last['why']} "
                     f"would change={last['changed']} stop={last['committed']} T*={last.get('t_star')} "
                     f"{1e3 * last['seconds']:.0f} ms")
    return lines
```

</details>

### 7.7 Automatic stops and the watchdog

Two faults and two ends of a run make the bridge send `$CMD,0.00,0.00` for the rest of the run:

| Kind | Condition | Option |
| --- | --- | --- |
| telemetry lost | no decision for 1.5 s, after the first one | `--watchdog-s` |
| pose lost | 3 decisions in a row without a fresh pose | `--max-stale-frames` |
| goal | the goal reached | `--stop-at-goal` |
| path end | the vessel past the end of the path without reaching the goal | `--stop-at-goal` |

None commands astern. After the goal and the end of the path a safety layer in control may still brake. The vessel coasts, and the radio-control override stops it.

<a id="udp_live_p3.FrameHandler.stop"></a>

#### `FrameHandler.stop()`

Zero rudder and propulsion for the rest of the run.

```python
FrameHandler.stop(kind, reason) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `kind` | `str` | kind of stop, which selects the banner |
| `reason` | `str` | text for the console and the log |

**How it works**

Only the first stop counts. It is printed with a bell, written to `decisions.jsonl` as a line of type
`stop`, and kept for the summary.

**Used by** `FrameHandler._handle`, `Watchdog.check`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L617), lines 617–625</sub>

```python
def stop(self, kind: str, reason: str) -> None:
    """Zero rudder and propulsion for the rest of the run.  The first stop is the one kept."""
    if self.stopped is not None:
        return
    k = None if self.last is None else self.last.k
    self.stopped = {"kind": kind, "reason": reason, "after_decision": k}
    print(f"\a[P3] *** {reason.upper()}: rudder and propulsion zero from now on; "
          "the vessel coasts, stop it by radio control ***")
    self.decisions.write(json.dumps({"type": "stop", "run_id": self.run_id, **self.stopped}) + "\n")
```

**`past_path_end` and `panel_banner`**

The banner of an automatic stop comes first, because the operator then has to act on the vessel; then the
operator's own stop, then a stop by the safety layer, then the pause.

<a id="udp_live_p3.past_path_end"></a>

#### `past_path_end()`

The vessel is beyond the end of the path, at any cross-track distance.

```python
past_path_end(env) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `bool`

**Used by** `FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L250), lines 250–257</sub>

```python
def past_path_end(env) -> bool:
    """The vessel is beyond the end of the path, at any cross-track distance.  Tested after
    `goal_reached`, which leaves the case where it passes the end too wide for the goal."""
    x, y, heading = env.estimated_pose()
    if env.path.project(x, y, heading).closest_idx != len(env.path) - 1:
        return False                        # a bent path: the end's tangent says nothing earlier on
    end = env.path.points[-1]
    return float(np.array([x - end[0], y - end[1]]) @ env.path.tangent(len(env.path) - 1)) > 0.0
```

<a id="udp_live_p3.panel_banner"></a>

#### `panel_banner()`

The banner to show: an automatic stop first (the operator has to act on it), then the latch.

```python
panel_banner(handler, quiet_s)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `handler` | `FrameHandler` | the frame handler (`FrameHandler`) |
| `quiet_s` | `Optional[float]` | time since the last line [s], or None |

**Returns** the text and its colour, or None

**Used by** `p3_stop_tests.key_tests`, [`p3_stop_tests.frame_tests`](field_bench_tools.md#p3_stop_tests.frame_tests), `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1145"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1145–1157 (13 lines)</summary>

```python
def panel_banner(handler: FrameHandler, quiet_s: Optional[float]):
    """The banner to show: an automatic stop first (the operator has to act on it), then the latch."""
    if handler.stopped is not None:
        return STOP_BANNERS[handler.stopped["kind"]]
    if handler.latch.active:
        return "OPERATOR STOP ENGAGED", (255, 80, 80)
    if handler.layer_stopped:
        return STOP_BANNERS["layer"]
    if handler.paused:
        return "PAUSED, VESSEL COASTS\nNOT A BRAKE. SPACE CONTINUES", (255, 200, 60)
    if quiet_s is not None and quiet_s > 1.5:
        return "NO TELEMETRY FOR > 1.5 s", (255, 200, 60)
    return None
```

</details>

<a id="udp_live_p3.seconds_since"></a>

#### `seconds_since()`

Seconds from a line's time stamp (HH:MM:SS.ffffff, this computer's clock) to now.

```python
seconds_since(stamp) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `stamp` | `str` | time stamp of a line, HH:MM:SS with fractions, in brackets or without |

**Returns** `float`

**How it works**

The stamp carries no date, so the difference is taken to the nearest half day.

**Used by** `FrameHandler._handle`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1103), lines 1103–1108</sub>

```python
def seconds_since(stamp: str) -> float:
    """Seconds from a line's time stamp (HH:MM:SS.ffffff, this computer's clock) to now."""
    now = datetime.datetime.now()
    h, m, s = stamp.strip("[]").split(":")
    then = 3600 * int(h) + 60 * int(m) + float(s)
    return (3600 * now.hour + 60 * now.minute + now.second + 1e-6 * now.microsecond - then + 43200.0) % 86400.0 - 43200.0
```

<a id="udp_live_p3.Watchdog"></a>

#### `class Watchdog`

The live loop's check between frames, when the frame handler is not running.

```python
class Watchdog(handler, limit_s)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `handler` | `FrameHandler` | the frame handler (`FrameHandler`) |
| `limit_s` | `float` | longest time without a decision [s]; 0 switches the check off |

**How it works**

The frame handler only runs when a frame arrives, so it cannot notice that no frame arrives. The
watchdog is called once per pass of the main loop instead:

- `check` stops the run when no decision was made for the limit. It covers a lost LiDAR, a lost link,
  repeated errors and a clock stepped back.
- While a run is stopped, the zero command is repeated every 0.75 s, so one lost datagram does not
  matter. The period is longer than a decision interval, so a repeat never falls between the commands
  of two frames.
- Lost telemetry also overrides the operator's latch, which needs the measured surge to end its
  braking. When telemetry returns, the run stays stopped but the E key works again (`decided`).

**Used by** [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `p3_stop_tests.Case.__init__`, `p3_stop_tests.between_tests`, `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1160"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1160–1193 (34 lines)</summary>

```python
class Watchdog:
    """The live loop's check between frames, when the frame handler is not running.

    `decided` after each decision, `sent` after each command, `check` once per loop pass.  No
    decision for `limit_s` after the first one stops the run; while a run is stopped the zero
    command is repeated, so one lost datagram or a short network drop does not matter.
    """

    REPEAT_S = 0.75                 # longer than a decision interval: never between two frames' commands

    def __init__(self, handler: FrameHandler, limit_s: float) -> None:
        self.handler, self.limit_s = handler, float(limit_s)
        self.t_decided: Optional[float] = None
        self.t_sent: Optional[float] = None

    def decided(self, now: float) -> None:
        self.t_decided = now
        self.handler.lost = False           # telemetry is back: the run stays stopped, but E works again

    def sent(self, now: float) -> None:
        self.t_sent = now

    def check(self, now: float, send: Callable[[str], bool]) -> None:
        h = self.handler
        if self.limit_s > 0 and not h.lost and self.t_decided is not None and now - self.t_decided > self.limit_s:
            h.lost = True
            h.stop("telemetry lost", f"no decision for {now - self.t_decided:.1f} s")
            self.t_sent = None
        if h.stopped is None or (h.latch.active and not h.lost):
            return
        if self.t_sent is None or now - self.t_sent >= self.REPEAT_S:
            h.last_message = EXIT_ZERO
            send(EXIT_ZERO)
            self.t_sent = now
```

</details>

### 7.8 Start, pause and continue: `StartKey`

<a id="udp_live_p3.StartKey"></a>

#### `class StartKey`

SPACE in the window: start, pause, continue (FR-14, B-7; 2026-12-27).

```python
class StartKey(
    handler, link, pose_sync, watchdog, send, pose_source=None, sending=True, waiting=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `handler` | `FrameHandler` |  | the frame handler of the run |
| `link` | `Server` |  | the connection to the relay or the vessel (`Server`) |
| `pose_sync` |  |  | pairs scans with poses; its decoder holds the latest pose |
| `watchdog` | `Watchdog` |  | armed at the start (`Watchdog`) |
| `send` |  |  | sends one message |
| `pose_source` | `Optional[str]` | `None` | `map`, `odom` or None; with a name, the relay must have described itself |
| `sending` | `bool` | `True` | False when the run sends nothing |
| `waiting` | `bool` | `True` | False starts with the first LiDAR scan |

**Methods**

| Name | Purpose |
| --- | --- |
| `look` | Every released frame, for the checks. |
| `streams` | What a start and a continue both need. |
| `mark` | The vessel against its start mark, as far as telemetry can tell. |
| `preview` | The last scan where the start would put it, for the panel; None without a scan, or a wall in it. |
| `hull_scans` | Scans per second for --target-hull, over the last LOOK_S; None without it, or before the first scans. |
| `tick` | Once per loop pass: the zero commands before the start, and the word when it is ready. |

**How it works**

One key, SPACE, with three meanings:

| State | SPACE |
| --- | --- |
| waiting | starts the policy when every check passes, otherwise refused with the missing check named |
| running | pauses: a zero command at once, decisions go on with the zero command as the executed one |
| paused | continues, if the link, the LiDAR and the pose are fresh |

It is ignored after an automatic stop or a stop by the layer, and while the operator's stop holds.

- `look` sees every released frame. It keeps the last 3 s for the checks, and says whether the bridge
  decides on the frame: not while waiting, and after the start only on scans newer than the pose the
  frame was anchored at.
- `streams` and `mark` are the checks. With the frame anchored at the start, the placement on the mark
  is judged by eye, helped by the distances to the walls. The heading, measured on the walls
  or as received, has to lie within 10° of the path (`HEADING_DEG`). It is read before the first SPACE only; no heading stops a run. `points` says the angle in words.
- `preview` places the last scan as a start would, so that the panel shows the vessel and the pool before the start.
- `tick` sends the zero commands while waiting.
- `press` drops a press less than 0.5 s after the last one. A held key keeps renewing that time, so it
  counts once.
- `start` anchors the frame at the latest pose, logs the press and arms the watchdog.
- `lines` and `banner` are its part of the panel.

A pause is not a brake: the vessel coasts, and a safety layer in control cannot brake meanwhile.

**Used by** [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `p3_stop_tests.Case.__init__`, `p3_stop_tests.between_tests`, `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1196"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1196–1398 (203 lines)</summary>

```python
class StartKey:
    """SPACE in the window: start, pause, continue (FR-14, B-7; 2026-12-27).

    Until the start the bridge decides nothing and sends zero commands.  The first SPACE is taken
    only when the checks pass.  It anchors the frame at the pose of that moment, and the bridge, its
    tracker and its observation begin with the next LiDAR frame, as an episode does in simulation.
    A pause sends zeros at once; decisions go on and are logged, with the zero command as the
    executed one.  `waiting=False` (--start-now) starts with the first LiDAR frame.
    """

    GAP_S = 0.5                     # between two presses; a held key keeps renewing it and counts once
    ZERO_EVERY_S = 0.5
    LOOK_S = 3.0                    # the checks look at this much telemetry
    MARK_M = 0.2                    # placement at the start (FR-17)
    HEADING_DEG = 10.0              # how far off the path the policy may start, read before the first SPACE only

    def __init__(self, handler: FrameHandler, link: Server, pose_sync, watchdog: Watchdog, send, *,
                 pose_source: Optional[str] = None, sending: bool = True, waiting: bool = True) -> None:
        self.handler, self.link, self.pose_sync, self.watchdog, self.send = handler, link, pose_sync, watchdog, send
        self.pose_source, self.sending, self.waiting = pose_source, sending, waiting
        self.seen: Deque = collections.deque()      # (arrival, fresh pose, frame) of the last LOOK_S
        self.t_key = self.t_zero = self.t_from = None
        self.ready, self.note = False, ""

    def look(self, frame, fresh: bool, now: float) -> bool:
        """Every released frame, for the checks.  True if the bridge decides on it."""
        self.seen.append((now, bool(fresh), frame))
        while now - self.seen[0][0] > self.LOOK_S:
            self.seen.popleft()
        if self.waiting and self.handler.walls is not None:
            self.handler.walls.add(now, frame.lidar_m, frame.yaw_deg)
        return not self.waiting and (self.t_from is None or frame.t_sec > self.t_from)

    def streams(self, now: float) -> List[Tuple[Optional[bool], str]]:
        """What a start and a continue both need.  True: passed, False: not yet, None: for information."""
        relay, seen = self.link.relay, [s for s in self.seen if now - s[0] <= self.LOOK_S]
        if relay:
            link = (True, f"link: relay on {self.link.address[1]}, pose topic {relay.get('pose_topic')}, commands to "
                          f"{relay.get('vessel') or 'NOBODY'}")
        else:
            link = (self.link.heard and not self.pose_source, f"link: {self.link.address[0]}:{self.link.address[1]} "
                    + ("heard" if self.link.heard else "not heard") + (", no relay" if self.pose_source else ""))
        steady = len(seen) >= 5 and now - seen[-1][0] < 1.0
        rate = (len(seen) - 1) / (seen[-1][0] - seen[0][0]) if len(seen) > 1 and seen[-1][0] > seen[0][0] else 0.0
        beams = int(np.count_nonzero(np.asarray(seen[-1][2].lidar_m) < cfg.LIDAR_RANGE - 1e-5)) if seen else 0
        fresh = sum(s[1] for s in seen)
        joined = self.handler.map_position
        problem = (joined.problem or joined.unsteady()) if joined is not None else ""
        return [link, (steady and beams > 0, f"LiDAR: {rate:.1f} scans/s, {beams} beams with a return"),
                (False, f"pose: {problem}") if problem else
                (steady and seen[-1][1] and seen[-2][1], f"pose: fresh on {fresh} of the last {len(seen)} scans")]

    def limit(self, off_deg: float) -> str:
        return (f" (start limit {self.HEADING_DEG:g} deg)" if abs(off_deg) <= self.HEADING_DEG else
                f": turn the vessel to within {self.HEADING_DEG:g} deg to start")

    def mark(self) -> Tuple[bool, str]:
        """The vessel against its start mark, as far as telemetry can tell."""
        if not self.seen:
            return False, "start mark: no pose yet"
        h, frame = self.handler, self.seen[-1][2]
        path = path_heading(h.bridge.built)
        if h.heading == "walls":
            problem = h.walls.problem()
            if problem:
                return False, problem
            off = h.walls.scans[-1][2]
            return abs(off) <= self.HEADING_DEG, (
                f"{points(off)}, by the walls{self.limit(off)}; LiDAR to walls: {distances(h.walls)}"
                + (". Not so on the water? Then the pose frame is turned: --map-rotation" if abs(off) > 45.0 else ""))
        if h.transform is None:
            off, text = 0.0, f"by eye: {self.MARK_M:g} m"
            heading = frame.yaw_deg + h.map_rotation
        else:
            x, y, heading = h.transform.apply(frame.x_m, frame.y_m, frame.yaw_deg)
            off = math.hypot(x - h.start_xy[0], y - h.start_xy[1])
            text = f"{off:.2f} m off (limit {self.MARK_M:g})"
        turn = (heading - path + 180.0) % 360.0 - 180.0
        return off <= self.MARK_M and abs(turn) <= self.HEADING_DEG, (
            f"start mark: {text}, {points(turn)}, as received{self.limit(turn)}")

    def preview(self):
        """The last scan where the start would put it, for the panel; None without a scan, or a wall in it."""
        h = self.handler
        if not self.waiting or not self.seen:
            return None
        frame, transform = self.seen[-1][2], h.transform
        if transform is None:
            rotation = h.walls.scans[-1][1] if h.heading == "walls" else h.map_rotation
            if rotation is None:
                return None
            transform = pb.PoseTransform.anchored((frame.x_m, frame.y_m), h.start_xy, rotation)
        return pb.frame_to_sensor(frame, transform, lidar_index0_deg=h.lidar_index0_deg, pose_point=h.pose_point)

    def checks(self, now: float) -> List[Tuple[Optional[bool], str]]:
        h = self.handler
        walls = [(None, walls_say(h.walls))] if h.heading != "walls" and h.walls is not None and h.walls.scans else []
        return self.streams(now) + [self.mark(), *walls, *self.hull_say(), (None, f"safety layer: {self.handler.safety_mode}; commands: "
                                                  + ("sent" if self.sending else "NOT SENT (--no-send)"))]

    def hull_scans(self) -> Optional[float]:
        """Scans per second for --target-hull, over the last LOOK_S; None without it, or before the first scans."""
        if self.handler.target_hull is None or len(self.seen) < 2:
            return None
        t0, t1 = self.seen[0][2].t_sec, self.seen[-1][2].t_sec
        return (len(self.seen) - 1 + sum(t0 < f.t_sec < t1 for f in list(self.handler.between)[-60:])) / max(t1 - t0, 1e-3)

    def hull_say(self) -> List[Tuple[None, str]]:
        rate = self.hull_scans()
        if rate is None:
            return []
        return [(None, f"hull and squares from {rate:.0f} scans/s" if rate >= HULL_SCANS else
                 f"WARNING: hull and squares from {rate:.0f} scans/s only: start the relay with --all-scans")]

    def say(self, text: str) -> None:
        self.note = text
        print(f"[P3] {text}")

    def tick(self, now: float) -> None:
        """Once per loop pass: the zero commands before the start, and the word when it is ready."""
        if not self.waiting:
            return
        if self.t_zero is None or now - self.t_zero >= self.ZERO_EVERY_S:
            self.t_zero = now
            self.send(EXIT_ZERO)
        ready = all(ok is None or ok for ok, _ in self.checks(now))
        if ready != self.ready:
            self.ready = ready
            self.say("READY: SPACE starts the policy" if ready else "not ready any more")

    def press(self, now: float) -> None:
        last, self.t_key = self.t_key, now
        if last is not None and now - last < self.GAP_S:
            return
        h = self.handler
        if self.waiting:
            missing = [text for ok, text in self.checks(now) if ok is not None and not ok]
            if missing:
                self.say("SPACE refused, not ready: " + "; ".join(missing))
            else:
                self.start(now)
            return
        held = (f"the run has stopped ({h.stopped['kind']})" if h.stopped is not None else
                "the operator's stop is engaged" if h.latch.active else
                "the safety layer has stopped the vessel" if h.layer_stopped else "")
        if held:
            self.say(f"SPACE ignored: {held}")
        elif not h.paused:
            h.paused = True
            h.last_message = EXIT_ZERO
            self.send(EXIT_ZERO)                    # now, not at the next frame
            h.bridge.executed = zero_command("paused").executed.copy()
            h.pauses.append({"t_unix": time.time(), "t_perf": now, "seconds": None})
            h.note_event("pause", t_unix=h.pauses[-1]["t_unix"], t_perf=now)
            self.say("PAUSED: zero commands. Not a brake: the vessel coasts")
        else:
            missing = [text for ok, text in self.streams(now) if ok is not None and not ok]
            if missing:
                self.say("still paused, SPACE refused: " + "; ".join(missing))
                return
            h.paused = False
            h.pauses[-1]["seconds"] = now - h.pauses[-1]["t_perf"]
            h.note_event("continue", t_unix=time.time(), t_perf=now)
            self.say("CONTINUED: the policy commands again from the next LiDAR frame")

    def start(self, now: float) -> None:
        h, decoder = self.handler, self.pose_sync.decoder
        x, y, yaw = decoder._last_pose
        self.waiting, self.t_from = False, decoder._last_pose_t
        if h.transform is None:
            h.anchor(x, y, yaw)
        h.start_press = {"t_unix": time.time(), "t_perf": now, "t_frame": self.t_from, "telemetry_pose": [x, y, yaw]}
        if h.map_position is not None:
            h.start_press["map_turn_deg"] = -h.map_position.turn_deg
        if h.walls is not None:
            _, _, off, walls = h.walls.scans[-1]
            h.start_press["walls"] = {"heading_off_path_deg": off, "rotation_deg": h.walls.rotation(), "scatter_deg": h.walls.scatter(),
                                      "difference_deg": h.walls.difference(), "lidar_to_walls_m": walls}
        h.config["start_press"] = h.start_press
        h.raw.write("#P3START," + json.dumps(pb.jsonable(h.start_press)) + "\n")
        # The run's own counts begin here; everything received before is in telemetry.log.
        h.other_lines, h.other_dropped, h.ego.jumps, h.ego.jump_max_m = [], 0, 0, 0.0
        self.pose_sync.released = self.pose_sync.stale = self.pose_sync.superseded = 0
        self.watchdog.decided(now)
        self.say("STARTED: the policy decides from the next LiDAR frame")

    def lines(self, now: float) -> List[str]:
        out = []
        if self.waiting:
            out = [{True: "[ok] ", False: "[  ] ", None: "     "}[ok] + text for ok, text in self.checks(now)]
        return out + ([self.note] if self.note else [])

    def banner(self):
        if not self.waiting:
            return None
        off = self.handler.walls.difference() if self.handler.walls is not None else None
        if self.ready and self.handler.heading != "walls" and off is not None and abs(off) > WALLS_DEG:
            return f"READY, BUT PATH SLANTED {abs(off):.0f} deg\nRESET ODOMETRY, BOW UP POOL", (255, 200, 60)
        if self.ready and (self.hull_scans() or HULL_SCANS) < HULL_SCANS:
            return "READY, BUT FEW SCANS FOR THE HULL\nRELAY WITH --all-scans", (255, 200, 60)
        if self.ready:
            return "READY, ZERO COMMANDS\nPRESS SPACE TO START", (80, 230, 120)
        return "NOT READY, ZERO COMMANDS", (255, 200, 60)
```

</details>

<a id="udp_live_p3.warm_up"></a>

#### `warm_up()`

Three decisions of a bridge of its own on an empty scan, so that the first real one is not slow.

```python
warm_up(handler) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `handler` | `FrameHandler` | the frame handler of the run; only its bridge's set-up is used |

**How it works**

The first decision loads the map and the policy's kernels, which takes longer than the later ones. It
is made on a second bridge, so the run's own bridge begins fresh. Its environment stays, as the map that the
panel draws before the start (`map_env`).

**Used by** `p3_stop_tests.waiting_case`, `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1401), lines 1401–1410</sub>

```python
def warm_up(handler: FrameHandler) -> None:
    """Three decisions of a bridge of its own on an empty scan, so that the first real one is not slow.
    Its environment then holds the map that the panel draws before the start."""
    layer = pb.SafetyLayer("active") if handler.bridge.layer is not None else None
    spare = pb.Bridge(handler.bridge.built, handler.policy, seed=handler.bridge.seed, layer=layer)
    pose = (*handler.start_xy, path_heading(handler.bridge.built))
    for k in range(3):
        spare.decide(pb.SensorFrame(t=k * cfg.UPDATE_RATE, ranges=np.full(cfg.LIDAR_BEAMS, float(cfg.LIDAR_RANGE)), pose=pose,
                                    ego=(0.0, 0.0, 0.0), pose_stale=False, missed_cycles=0))
    handler.map_env = spare.env
```

### 7.9 The heading from the pool walls: `pool_walls.py`

The vessel drifts between being let go and the start, so its heading in the pool is measured from the LiDAR
scan. With `--heading received`, the default, this is a check: `walls_say` gives the difference in words, a warning above
`WALLS_DEG` (3°), and it never refuses the start. With `--heading walls`, the fallback, the frame is turned by it.

**`wrap`, `renamed` and `scan_walls`**

1. **Coarse.** The points are turned by angles 0.5° apart. At the walls' own angle they pile up in few
   cells of 0.1 m across the walls; the angle with the highest pile is kept.
2. **Fine.** For each of the four sides, a line is fitted to the points of the fullest cell. It counts as a wall
   from 5 m of length, which a panel or a hull does not reach.
3. The heading is the mean of the walls' angles, weighted by points and length squared.

<a id="pool_walls.wrap"></a>

#### `wrap()`

The angle nearest zero, deg.

```python
wrap(angle, period=360.0) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `angle` | `float` |  | an angle [deg] |
| `period` | `float` | `360.0` | 360, or 90 for a heading known from walls only [deg] |

**Returns** `float` – the angle, between minus and plus half a period

**Used by** `p3_stop_tests.walls_tests`, [`scan_walls`](#pool_walls.scan_walls), [`WallHeading.add`](#pool_walls.WallHeading.add), `WallHeading.rotation`, [`WallHeading.scatter`](#pool_walls.WallHeading.scatter) and 10 more

<sub>Source: [`field_deployment/DYNAMIC/pool_walls.py`](../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L31), lines 31–33</sub>

```python
def wrap(angle: float, period: float = 360.0) -> float:
    """The angle nearest zero, deg."""
    return (angle + period / 2.0) % period - period / 2.0
```

<a id="pool_walls.renamed"></a>

#### `renamed()`

The same walls, named from a direction that many quarter turns anticlockwise.

```python
renamed(walls, quarter_turns) -> Dict[str, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `walls` | `Dict[str, float]` | distance to each wall [m], by name |
| `quarter_turns` | `int` | how many quarter turns anticlockwise the new direction lies |

**Returns** `Dict[str, float]`

**Used by** [`scan_walls`](#pool_walls.scan_walls), [`WallHeading.add`](#pool_walls.WallHeading.add)

<sub>Source: [`field_deployment/DYNAMIC/pool_walls.py`](../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L36), lines 36–39</sub>

```python
def renamed(walls: Dict[str, float], quarter_turns: int) -> Dict[str, float]:
    """The same walls, named from a direction that many quarter turns anticlockwise."""
    sides = ("ahead", "right", "astern", "left")
    return {sides[(sides.index(name) + quarter_turns) % 4]: d for name, d in walls.items()}
```

<a id="pool_walls.scan_walls"></a>

#### `scan_walls()`

(heading against the walls, deg in [-45, 45); distance to each wall found, m), from ranges clockwise with beam 0 dead ahead.

```python
scan_walls(ranges, unbroken=False) -> Tuple[Optional[float], Dict[str, float]]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | one scan, clockwise from dead ahead [m] |
| `unbroken` | `bool` | `False` | count only lines with a return on half their length or more |

**Returns** `Tuple[Optional[float], Dict[str, float]]` – heading against the walls [deg] and distance to each wall found [m]; None and {} without walls

**Used by** `p3_stop_tests.walls_tests`, [`WallHeading.add`](#pool_walls.WallHeading.add), [`WallCorrection.add`](#pool_walls.WallCorrection.add), [`target_hull.TargetHull.look`](#target_hull.TargetHull.look)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L42"><code>field_deployment/DYNAMIC/pool_walls.py</code></a>, lines 42–94 (53 lines)</summary>

```python
def scan_walls(ranges, unbroken: bool = False) -> Tuple[Optional[float], Dict[str, float]]:
    """(heading against the walls, deg in [-45, 45); distance to each wall found, m), from ranges clockwise with
    beam 0 dead ahead.  The walls are named as seen from a vessel on that heading: ahead, right, astern,
    left; distances are from the LiDAR.  (None, {}) without walls.  `unbroken`: only lines with a return on
    half their length or more; a few objects in a row between two side walls are none (`target_hull.py`)."""
    r = np.asarray(ranges, dtype=float)
    a = np.arange(len(r)) * (2.0 * math.pi / len(r))
    keep = (r > MIN_RANGE_M) & (r < MAX_RANGE_M)
    right, ahead = r[keep] * np.sin(a[keep]), r[keep] * np.cos(a[keep])
    if len(right) < 2 * MIN_POINTS:
        return None, {}

    # Coarse: at the walls' own angle the points pile up in few cells across them.
    def turned(h):
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
        return right * c + ahead * s, ahead * c - right * s

    def piled(h):
        total = 0.0
        for q in turned(h):
            n = np.bincount(((q + 20.0) / CELL_M).astype(int), minlength=401).astype(float)
            total += float((np.sort(n[:-1] + n[1:])[-6:] ** 2).sum())
        return total

    h = max(np.arange(-45.0, 45.0, COARSE_DEG), key=piled)
    # Fine: a line through the points of each wall.
    x, y = turned(h)
    slopes, weights, walls = [], [], {}
    for name, across, along, sign in (("right", x, y, 1), ("left", x, y, -1), ("ahead", y, x, 1), ("astern", y, x, -1)):
        side = across * sign
        beyond = side > 0.8
        if beyond.sum() < MIN_POINTS:
            continue
        n = np.bincount((side[beyond] / CELL_M).astype(int), minlength=201)
        on = np.abs(side - CELL_M * (np.argmax(n[:-1] + n[1:]) + 1)) < 0.25
        for _ in range(4):
            if on.sum() < MIN_POINTS or np.ptp(along[on]) < MIN_LENGTH_M:
                break
            fit = np.polyfit(along[on], across[on], 1)
            on = np.abs(across - np.polyval(fit, along)) < NEAR_M
        else:
            length, covered = np.ptp(along[on]), len(np.unique(np.round(along[on])))    # m of it with a return
            if (on.sum() >= MIN_POINTS and length >= MIN_LENGTH_M
                    and not (unbroken and covered < max(MIN_LENGTH_M, 0.5 * length))):
                angle = math.degrees(math.atan(fit[0]))
                slopes.append(angle if name in ("ahead", "astern") else -angle)
                weights.append(on.sum() * np.ptp(along[on]) ** 2)
                walls[name] = abs(float(fit[1])) * math.cos(math.atan(fit[0]))
    if not slopes:
        return None, {}
    fine = h + float(np.average(slopes, weights=weights))
    heading = wrap(fine, 90.0)
    return heading, renamed(walls, round((heading - fine) / 90.0))
```

</details>

**`WallHeading`, `add` and `scatter`**

- `rotation` is the wall heading minus the received heading of the same scan. It does not depend on how
  the vessel turns meanwhile, so a drifting vessel gives a steady value.
- The walls give the heading up to a multiple of 90°. Of the four rotations that fit, the one nearest
  to `--map-rotation` (0 by default) is taken. The vessel may point any way; the pose frame has to be known
  within 45°.
- `difference` is the check of the received heading. It is known up to 90°, so a frame a quarter turn off reads as
  agreement.
- With `--heading walls`, `problem` refuses the start with fewer than 4 scans with walls in the last 3 s, no wall in the last scan, a rotation
  more than 35° from the expected one (at 45° two walls fit equally well), or one that scatters by more than 2°. A frame
  turned by more than 55° looks like one turned the other way and is not noticed: the operator sees it on the panel.
- An angle between the LiDAR's zero and the bow would go straight into the heading.

<a id="pool_walls.WallHeading"></a>

#### `class WallHeading`

The rotation from the pose's frame to the pool, from the scans of the last `SPAN_S`.

```python
class WallHeading(path_deg, beam0_deg=0.0, expected_deg=0.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path_deg` | `float` |  | heading of the path in the pool [deg] |
| `beam0_deg` | `float` | `0.0` | bearing of the scan's first beam, clockwise from the bow [deg] |
| `expected_deg` | `float` | `0.0` | rotation from the pose frame to the pool, as far as it is known (`--map-rotation`) [deg] |

**Methods**

| Name | Purpose |
| --- | --- |
| `rotation` | deg clockwise, telemetry -> pool: the median of the scans with walls; None without any. |
| `difference` | Between the walls and the received heading, deg, in [-45, 45); None while the walls cannot be read. |
| `problem` | Why the walls cannot be used yet; empty when they can. |

**Used by** [`position_check.by_walls`](field_bench_tools.md#position_check.by_walls), [`udp_live_p3.setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L97"><code>field_deployment/DYNAMIC/pool_walls.py</code></a>, lines 97–154 (58 lines)</summary>

```python
class WallHeading:
    """The rotation from the pose's frame to the pool, from the scans of the last `SPAN_S`.

    Of the four rotations that fit the walls, the one nearest to `expected_deg` is taken: the pose's frame as
    far as it is known beforehand (0: its zero points up the pool).  `path_deg` is the path's heading in
    the pool; it names the angle and the walls, and plays no part in the rotation.
    """

    SPAN_S = 3.0
    MIN_SCANS = 4
    SCATTER_DEG = 2.0           # largest minus smallest rotation: more means a turn, or a wrong wall
    FRAME_DEG = 35.0            # from the expected rotation; at 45 deg two walls fit equally well

    def __init__(self, path_deg: float, beam0_deg: float = 0.0, expected_deg: float = 0.0) -> None:
        self.path_deg, self.beam0_deg, self.expected_deg = float(path_deg), float(beam0_deg), float(expected_deg)
        self.scans: Deque = collections.deque()     # (arrival, rotation or None, heading off the path, walls)

    def add(self, now: float, ranges, yaw_deg: float) -> None:
        against_walls, walls = scan_walls(ranges)
        rotation = off = None
        if against_walls is not None:
            rotation = wrap(self.expected_deg + wrap(against_walls - self.beam0_deg - yaw_deg - self.expected_deg, 90.0))
            off = wrap(yaw_deg + rotation - self.path_deg)
            # the walls as seen along the path, not from the vessel
            walls = renamed(walls, round((off + self.beam0_deg - against_walls) / 90.0))
        self.scans.append((now, rotation, off, walls))
        while now - self.scans[0][0] > self.SPAN_S:
            self.scans.popleft()

    def rotation(self) -> Optional[float]:
        """deg clockwise, telemetry -> pool: the median of the scans with walls; None without any."""
        found = [s[1] for s in self.scans if s[1] is not None]
        if not found:
            return None
        return wrap(found[-1] + float(np.median([wrap(r - found[-1], 90.0) for r in found])))

    def scatter(self) -> float:
        found = [s[1] for s in self.scans if s[1] is not None]
        turns = [wrap(r - found[-1], 90.0) for r in found]
        return max(turns) - min(turns) if turns else math.inf

    def difference(self) -> Optional[float]:
        """Between the walls and the received heading, deg, in [-45, 45); None while the walls cannot be read."""
        return None if self.problem(choose=False) else wrap(self.rotation() - self.expected_deg)

    def problem(self, choose: bool = True) -> str:
        """Why the walls cannot be used yet; empty when they can.  `choose`: also to tell one wall from the next."""
        found = sum(s[1] is not None for s in self.scans)
        if found < self.MIN_SCANS or self.scans[-1][1] is None:
            return f"pool walls found in {found} of the last {len(self.scans)} scans"
        far = max((s[1] for s in self.scans if s[1] is not None), key=lambda q: abs(wrap(q - self.expected_deg)))
        if choose and abs(wrap(far - self.expected_deg)) > self.FRAME_DEG:
            other = wrap(far - math.copysign(90.0, wrap(far - self.expected_deg)))
            return (f"pose frame turned by {far:+.0f} or {other:+.0f} deg against the pool, the walls cannot tell which: "
                    f"give the right one, --map-rotation {far:.0f} or {other:.0f}, or reset the pose with the bow up the pool")
        if self.scatter() > self.SCATTER_DEG:
            return f"heading from the walls scatters by {self.scatter():.1f} deg (limit {self.SCATTER_DEG:g}): is the vessel turning?"
        return ""
```

</details>

<a id="pool_walls.WallHeading.add"></a>

#### `WallHeading.add()`

Measure one scan against the walls, and drop those older than `SPAN_S`.

```python
WallHeading.add(now, ranges, yaw_deg) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `now` | `float` | arrival time of the scan [s] |
| `ranges` |  | the scan, clockwise [m] |
| `yaw_deg` | `float` | heading received with the scan [deg] |

<sub>Source: [`field_deployment/DYNAMIC/pool_walls.py`](../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L114), lines 114–124</sub>

```python
def add(self, now: float, ranges, yaw_deg: float) -> None:
    against_walls, walls = scan_walls(ranges)
    rotation = off = None
    if against_walls is not None:
        rotation = wrap(self.expected_deg + wrap(against_walls - self.beam0_deg - yaw_deg - self.expected_deg, 90.0))
        off = wrap(yaw_deg + rotation - self.path_deg)
        # the walls as seen along the path, not from the vessel
        walls = renamed(walls, round((off + self.beam0_deg - against_walls) / 90.0))
    self.scans.append((now, rotation, off, walls))
    while now - self.scans[0][0] > self.SPAN_S:
        self.scans.popleft()
```

<a id="pool_walls.WallHeading.scatter"></a>

#### `WallHeading.scatter()`

How far the measured rotations lie apart.

```python
WallHeading.scatter() -> float
```

**Returns** `float` – largest minus smallest rotation of the scans held [deg]

**Used by** `WallHeading.problem`, `udp_live_p3.StartKey.start`

<sub>Source: [`field_deployment/DYNAMIC/pool_walls.py`](../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L133), lines 133–136</sub>

```python
def scatter(self) -> float:
    found = [s[1] for s in self.scans if s[1] is not None]
    turns = [wrap(r - found[-1], 90.0) for r in found]
    return max(turns) - min(turns) if turns else math.inf
```

**`WallCorrection` and `add`**

- Only with `--correct-heading`, off by default. One scan is used per decision, as measured, before a hull or a square is drawn.
- `problem` and `counts` name why the rotation was kept: no fresh heading, no walls, fewer than 4 of 6 scans with walls, or scatter.
- The median is 1.25 s old on average: a drift of 20° in 60 s leaves an error of 0.4°.
- A step of the heading by less than the scatter limit is followed after four decisions; a larger one after six.

<a id="pool_walls.WallCorrection"></a>

#### `class WallCorrection`

The rotation from the pose's frame to the pool during the run: the median over the scans of the last decisions.

```python
class WallCorrection(rotation, beam0_deg=0.0, readings=())
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rotation` | `float` |  | clockwise rotation from the pose frame to the pool at the start [deg] |
| `beam0_deg` | `float` | `0.0` | bearing of the scan's first beam, clockwise from the bow [deg] |
| `readings` |  | `()` | the rotations measured before the start [deg], oldest first |

**Used by** [`udp_live_p3.FrameHandler.anchor`](#udp_live_p3.FrameHandler.anchor)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L157"><code>field_deployment/DYNAMIC/pool_walls.py</code></a>, lines 157–199 (43 lines)</summary>

```python
class WallCorrection:
    """The rotation from the pose's frame to the pool during the run: the median over the scans of the last decisions.

    It starts at the rotation of the start, with the readings taken before it.  Each new reading is taken as the one of the
    four that fit the walls which is nearest to the present rotation, so the drift may add up to any angle.  The
    rotation stays as it is while a scan shows no walls, or its readings scatter; `problem` then says so.

    The limits, from the logs (`p3_bench/heading_correction_20261230/RESULTS.md`): six decisions are the 3 s of the method
    tried on the bag.  With four of them needed, one wrong wall never decides.  Six readings lay within 3 deg of
    each other on the odometry's heading, mostly within 7 deg in the turns of July 2026.  8 deg lets those through, and the
    fastest change of the odometry (7 deg in 2 s), and keeps out a wall misread by more until all six readings agree on it.
    """

    SCANS, MIN_SCANS = 6, 4
    SCATTER_DEG = 8.0

    def __init__(self, rotation: float, beam0_deg: float = 0.0, readings=()) -> None:
        self.start = self.rotation = float(rotation)        # deg clockwise, telemetry -> pool; not wrapped
        self.beam0_deg = float(beam0_deg)
        self.readings: Deque[Optional[float]] = collections.deque(
            (None if r is None else self._nearest(r) for r in readings), maxlen=self.SCANS)
        self.problem = ""
        self.largest_step = 0.0
        self.counts: collections.Counter = collections.Counter()

    def _nearest(self, rotation: float) -> float:
        return self.rotation + wrap(rotation - self.rotation, 90.0)

    def add(self, ranges, yaw_deg: float, fresh: bool = True) -> None:
        """The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one."""
        against_walls = scan_walls(ranges)[0] if fresh else None
        self.readings.append(None if against_walls is None else self._nearest(against_walls - self.beam0_deg - yaw_deg))
        found = [r for r in self.readings if r is not None]
        kept = ("pose stale" if not fresh else "no walls" if against_walls is None else "few scans" if len(found) < self.MIN_SCANS else
                "scatter" if max(found) - min(found) > self.SCATTER_DEG else "")
        self.counts[kept or "followed"] += 1
        self.problem = {"": "", "pose stale": "no fresh heading", "no walls": "no pool walls in the scan",
                        "few scans": f"walls in {len(found)} of the last {len(self.readings)} scans"}.get(
                            kept, f"walls scatter by {max(found, default=0.0) - min(found, default=0.0):.0f} deg")
        if not kept:
            step = float(np.median(found)) - self.rotation
            self.rotation += step
            self.largest_step = max(self.largest_step, abs(step))
```

</details>

<a id="pool_walls.WallCorrection.add"></a>

#### `WallCorrection.add()`

The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one.

```python
WallCorrection.add(ranges, yaw_deg, fresh=True) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | the scan, clockwise [m] |
| `yaw_deg` | `float` |  | heading received with the scan [deg] |
| `fresh` | `bool` | `True` | False when that heading is an old one |

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/pool_walls.py#L185"><code>field_deployment/DYNAMIC/pool_walls.py</code></a>, lines 185–199 (15 lines)</summary>

```python
def add(self, ranges, yaw_deg: float, fresh: bool = True) -> None:
    """The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one."""
    against_walls = scan_walls(ranges)[0] if fresh else None
    self.readings.append(None if against_walls is None else self._nearest(against_walls - self.beam0_deg - yaw_deg))
    found = [r for r in self.readings if r is not None]
    kept = ("pose stale" if not fresh else "no walls" if against_walls is None else "few scans" if len(found) < self.MIN_SCANS else
            "scatter" if max(found) - min(found) > self.SCATTER_DEG else "")
    self.counts[kept or "followed"] += 1
    self.problem = {"": "", "pose stale": "no fresh heading", "no walls": "no pool walls in the scan",
                    "few scans": f"walls in {len(found)} of the last {len(self.readings)} scans"}.get(
                        kept, f"walls scatter by {max(found, default=0.0) - min(found, default=0.0):.0f} deg")
    if not kept:
        step = float(np.median(found)) - self.rotation
        self.rotation += step
        self.largest_step = max(self.largest_step, abs(step))
```

</details>

### 7.10 The target's hull and the static squares: `target_hull.py`

The target's hull lies below the LiDAR's plane. The scan meets only the square pillar in its middle, much
smaller than the hulls the policy was trained with. With `--target-hull` (off by default) the pillar is looked for in each scan, and a
hull of 1.48 m x 0.65 m is drawn around it before the sensor model and perception. The static obstacles are pillars too, thinner
than the 1 m squares of training, so a 1 m square is drawn around each. The measured scan is kept and logged beside it.

**`TargetHull` and `look`**

Every scan is looked at, and only a decision's scan is drawn into. The scans between two decisions add sightings; their returns
are not merged into the policy's scan. What counts scans or goes in steps does so once per decision, whatever the number of scans:

| | Per decision |
| --- | --- |
| `turns`, the median of the walls' heading | the decision's scan only |
| `Still.learn` | all scans up to a decision count as one |
| `Square.move` | one step, to the mean of the findings since the last |
| `Track.moves_along` | the largest step left out is the largest within `STEP_S`, one decision interval |

A scan between two decisions is left out while the received heading differs from the walls' by more than `MOVED_DEG`. When the frame's
heading drifts, a pillar at rest seems to move; two sightings a second lose it, ten would follow it.

<a id="target_hull.TargetHull"></a>

#### `class TargetHull`

The hull of one field case's target, and the squares of its static obstacles.

```python
class TargetHull(sheet, panels=(), pillar_m=0.4, hold_s=2.0, static_pillar_m=0.4, square_m=1.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sheet` | `Dict` |  | the target's start mark, heading and speed in the field case |
| `panels` | `Sequence` | `()` | outlines of the layout's panels |
| `pillar_m` | `float` | `0.4` | side of the target's pillar [m] |
| `hold_s` | `float` | `2.0` | how long the hull is drawn after the last sighting [s] |
| `static_pillar_m` | `float` | `0.4` | side of the static obstacles' pillars [m] |
| `square_m` | `float` | `1.0` | side of the square drawn around them [m]; 0 for none |

**Methods**

| Name | Purpose |
| --- | --- |
| `draw` | The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw. |
| `look` | One scan, in the order of time: where the pillars are. |
| `_in_pool` | True for a beam that ends clear of the walls in this scan, or gives nothing to tell by. |
| `_heading_error` | What the received heading lacks in this scan, deg: the walls' reading against its median over the last decisions. |
| `_on_its_way` | Inside the box in which the case's target runs and stops. |
| `_look` | The pillars of one scan to the tracks, then the choice of the target. |
| `_is_target` | Nearer to the target than to any layout mark; the target waits at its start mark until it is found. |
| `_learn` | Everything but the target, and its mark while it may be waiting there, is there to stay. |
| `pillars` | The middle of every group of returns that could be a pillar of this side; `points` in the scan's order. |
| `_turn` | The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump. |
| `say` | For the operator's panel. |

**Used by** `p3_stop_tests.setup_streaming`, `p3_stop_tests.hull_tests`, `p3_target_hull_study.logs`, `p3_target_hull_study.episode`, [`udp_live_p3.setup`](#udp_live_p3.setup)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L237"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 237–438 (202 lines)</summary>

```python
class TargetHull:
    """The hull of one field case's target, and the squares of its static obstacles.  `sheet`: the target's start mark
    (x, y), heading and speed, as `field_test_cases.TestCase.target` gives them; `panels`: the layout's panels, as
    polygons.  `pillar_m`, `static_pillar_m`: the pillars' sides; `square_m`: 0 for no squares."""

    def __init__(self, sheet: Dict, panels: Sequence = (), *, pillar_m: float = 0.4, hold_s: float = 2.0,
                 static_pillar_m: float = 0.4, square_m: float = 1.0) -> None:
        self.pillar_m, self.hold_s = float(pillar_m), float(hold_s)
        self.static_pillar_m, self.square_m = float(static_pillar_m), float(square_m)
        self.mark, self.sheet_heading = np.array(sheet["start"], dtype=float), float(sheet["heading_deg"])
        a = math.radians(self.sheet_heading)
        self.ahead = np.array([math.sin(a), math.cos(a)])
        self.speed = float(sheet["speed_mps"])
        self.still = Still(panels)
        self.squares = [Square(np.mean(poly, axis=0), self.speed) for poly in panels] if square_m > 0 else []
        self.target: Optional[Track] = None
        self.others: List[Track] = []               # on the case's line, not yet seen to move
        self.heading, self.t = self.sheet_heading, None
        self.turns: Deque[float] = collections.deque(maxlen=20)     # the walls' heading minus the received one, per decision
        self.times: Deque[float] = collections.deque(maxlen=30)     # of the last scans used
        self.caster = sim_lidar.Lidar()             # the simulator's own raycast
        self.report: Dict = {"state": "not found", "pose": None, "beams": 0}
        self.counts: collections.Counter = collections.Counter()

    def draw(self, sensor: "pb.SensorFrame") -> "pb.SensorFrame":
        """The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw."""
        t, seen = float(sensor.t), self.look(sensor, deciding=True)
        for square in self.squares:
            square.move()
        unseen_s = None if self.target is None else t - self.target.t
        waiting = any(np.hypot(*(k.at(t) - self.mark)) <= MARK_M for k in self.others)
        state = ("found" if seen else "kept" if unseen_s is not None and unseen_s <= self.hold_s else
                 "lost" if self.counts["found"] else "waiting" if waiting else "not found")
        self.counts[state] += 1
        self._turn(t)
        self.t = t
        self.report = {"state": state, "pose": None, "beams": 0, "unseen_s": unseen_s}
        if self.squares:
            self.report.update(square_m=self.square_m, squares=[s.report(t) for s in self.squares])
        if state in ("found", "kept"):
            x, y = self.target.path[-1][1:] if seen else self.target.at(t)
            self.report.update(pose=[float(x), float(y), self.heading], speed=float(np.hypot(*self.target.velocity())))
        drawn = sensor.ranges.copy()
        for kind in ("hull", "square"):
            scene = [corners for name, corners in shapes(self.report) if name == kind]
            if scene:
                ranges = self.caster.scan(sensor.pose[:2], sensor.pose[2] + self.late, obstacles=scene)
                self.report["beams" if kind == "hull" else "square_beams"] = int(np.sum(ranges < drawn))
                drawn = np.minimum(drawn, ranges)
        if not shapes(self.report):
            return sensor
        nearer = np.flatnonzero(drawn < sensor.ranges)
        self.report.update(beam_index=nearer.tolist(), beam_range=drawn[nearer].tolist())
        return dataclasses.replace(sensor, drawn=drawn)

    def look(self, sensor: "pb.SensorFrame", deciding: bool = False) -> bool:
        """One scan, in the order of time: where the pillars are.  True if the target is in it."""
        self.times.append(float(sensor.t))
        against_walls, walls = scan_walls(sensor.ranges, unbroken=True)
        off = self._heading_error(against_walls, sensor.pose[2], deciding)
        self.late = off if abs(off) <= LATE_DEG else 0.0
        if sensor.pose_stale:                       # an old position would put every return in the wrong place
            return False
        if not deciding and abs(off) > MOVED_DEG:   # a drifting heading moves a still pillar, and ten sightings a second follow it
            return False
        return self._look(self.times[-1], sensor, self._in_pool(sensor.ranges, against_walls, walls), deciding)

    def _in_pool(self, ranges, against_walls: Optional[float], walls: Dict[str, float]) -> np.ndarray:
        """True for a beam that ends clear of the walls in this scan, or gives nothing to tell by."""
        inside = np.ones(len(ranges), dtype=bool)
        if against_walls is not None:
            a = np.radians(self.caster.bearings + against_walls)
            right, ahead = ranges * np.sin(a), ranges * np.cos(a)
            for name, reach in (("right", right), ("left", -right), ("ahead", ahead), ("astern", -ahead)):
                inside &= reach < walls.get(name, math.inf) - WALL_M
        return inside

    def _heading_error(self, against_walls: Optional[float], heading: float, deciding: bool) -> float:
        """What the received heading lacks in this scan, deg: the walls' reading against its median over the last decisions."""
        if against_walls is None:
            return 0.0
        now = against_walls - heading
        if deciding:
            self.turns.append(now)
        off = [wrap(turn - now, 90.0) for turn in self.turns or [now]]
        return -float(np.median(off))

    def _on_its_way(self, place: np.ndarray) -> bool:
        """Inside the box in which the case's target runs and stops."""
        x0, x1, y0, y1 = STOP_BOX
        return bool(x0 <= place[0] <= x1 and y0 <= place[1] <= y1)

    def _look(self, t: float, sensor, in_pool: np.ndarray, deciding: bool) -> bool:
        """The pillars of one scan to the tracks, then the choice of the target.  True if it is in this scan."""
        x, y, heading = sensor.pose[0], sensor.pose[1], sensor.pose[2] + self.late
        origin = np.array(tracking.sensor_origin(x, y, heading))
        ranges = np.where(in_pool, sim_lidar.apply_min_range(sensor.ranges), cfg.LIDAR_RANGE)
        points = tracking.scan_to_points(ranges, self.caster.bearings, *origin, heading)
        pillars = self.pillars(points[~self.still.holds(points)], origin, self.pillar_m)

        tracks = self.others + ([self.target] if self.target is not None else [])
        pairs = [(float(np.hypot(*(p - k.at(t)))), i, j) for j, k in enumerate(tracks) for i, p in enumerate(pillars)]
        free, waiting = set(range(len(pillars))), set(range(len(tracks)))
        for distance, i, j in sorted(pairs):        # the nearest pair first; a still neighbour keeps its own returns
            if i in free and j in waiting and distance <= tracks[j].gate(t):
                tracks[j].add(t, pillars[i])
                free.remove(i)
                waiting.remove(j)
        for i in free:
            off = pillars[i] - self.mark
            along, across = float(off @ self.ahead), abs(float(off[0] * self.ahead[1] - off[1] * self.ahead[0]))
            if along > -MARK_M and across <= STRIP_M:
                self.others.append(Track(t, pillars[i], 0.5 * self.speed * self.ahead))     # still or moving: in between

        if self.target is not None and not self.target.alive(t):
            self.target = None
        for k in self.others:
            settled = self.target is not None and t - self.target.t <= self.hold_s
            if not settled and k.t == t and self._on_its_way(k.at(t)) and k.moves_along(self.ahead, self.speed, float(np.hypot(*(k.at(t) - origin)))):
                self.target, k.assumed = k, self.speed * self.ahead
                for square in self.squares:         # taken for a static obstacle while it waited
                    if square.place is not None and min(np.hypot(*(np.array(k.path)[:, 1:] - square.place).T)) < AT_REST_M:
                        square.reset()
                        self.counts["squares withdrawn"] += 1
        self.others = [k for k in self.others if k is not self.target and t - k.t <= FOLLOW_S]
        self._learn(t, points, deciding)
        if self.squares:
            static = [p for p in self.pillars(points, origin, self.static_pillar_m) if not self._is_target(t, p)]
            for square in self.squares:
                square.look(t, static)
        return self.target is not None and self.target.t == t

    def _is_target(self, t: float, pillar: np.ndarray) -> bool:
        """Nearer to the target than to any layout mark; the target waits at its start mark until it is found."""
        target = self.mark if self.target is None else self.target.at(t)
        return np.hypot(*(pillar - target)) < min(np.hypot(*(pillar - (s.mark if s.place is None else s.place))) for s in self.squares)

    def _learn(self, t: float, points: np.ndarray, deciding: bool) -> None:
        """Everything but the target, and its mark while it may be waiting there, is there to stay."""
        keep = np.ones(len(points), dtype=bool)
        if self.target is not None:
            keep &= np.hypot(*(points - self.target.at(t)).T) > self.pillar_m + 0.1
        if self.target is None:
            keep &= np.hypot(*(points - self.mark).T) > MARK_M + self.pillar_m
        self.still.learn(points[keep], t, deciding)

    def pillars(self, points: np.ndarray, origin: np.ndarray, side: float) -> List[np.ndarray]:
        """The middle of every group of returns that could be a pillar of this side; `points` in the scan's order.

        The returns come from the near faces.  Seen from any side, a square's middle lies on average
        side^2 / (2 width) behind them, its width across the beams being between the side and the diagonal.
        """
        if len(points) < MIN_BEAMS:
            return []
        diagonal = math.sqrt(2.0) * side
        away = points - origin
        reach = np.hypot(*away.T)
        apart = np.hypot(*(points - np.roll(points, 1, axis=0)).T) > SPLIT_M + BEAM_RAD * reach    # from the return before
        groups = np.split(np.arange(len(points)), np.flatnonzero(apart[1:]) + 1)
        if len(groups) > 1 and not apart[0]:        # an object dead ahead has the scan's first and last beams
            groups[0] = np.concatenate((groups.pop(), groups[0]))
        found = []
        for g in groups:
            if len(g) < MIN_BEAMS:
                continue
            ahead = away[g].mean(axis=0) / np.hypot(*away[g].mean(axis=0))
            across = np.array([ahead[1], -ahead[0]])
            depth, offset = away[g] @ ahead, away[g] @ across
            beam_m = BEAM_RAD * float(depth.mean())
            width = float(np.ptp(offset)) + beam_m
            if width > diagonal + 0.15 + beam_m or np.ptp(depth) > side + 0.15:
                continue
            behind = side ** 2 / (2.0 * min(max(width, side), diagonal))
            found.append(origin + (depth.mean() + behind) * ahead + 0.5 * (offset.min() + offset.max()) * across)
        return found

    def _turn(self, t: float) -> None:
        """The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump."""
        aim = self.sheet_heading
        if self.target is not None:
            vx, vy = self.target.velocity()
            share = min(max((math.hypot(vx, vy) - SLOW_MPS) / (MOVING_MPS - SLOW_MPS), 0.0), 1.0)
            aim += share * wrap(math.degrees(math.atan2(vx, vy)) - aim)
        most = 0.0 if self.t is None else TURN_DPS * max(0.0, t - self.t)
        self.heading = (self.heading + min(max(wrap(aim - self.heading), -most), most)) % 360.0

    def say(self) -> List[str]:
        """For the operator's panel."""
        r = self.report
        rate = (len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-9) if self.times else 0.0
        if r["pose"] is None:
            lines = [f"TARGET HULL: {r['state'].upper()}, no hull drawn"]
        else:
            x, y, heading = r["pose"]
            lines = [f"target hull: {r['state']}" + (f" for {r['unseen_s']:.1f} s unseen" if r["state"] == "kept" else "")
                     + f", x={x:.2f} y={y:.2f} hdg={heading:.0f} {r['speed']:.2f} m/s, {r['beams']} beams"]
        lines[0] += f" [{rate:.0f} scans/s]"
        if self.squares:
            lines.append("static squares: " + "; ".join(
                "mark ({:.1f}, {:.1f}) ".format(*s["mark"]) + ("NOT FOUND" if s["place"] is None else "{} at ({:.2f}, {:.2f})".format(s["state"], *s["place"]))
                for s in r.get("squares", ())))
        return lines
```

</details>

<a id="target_hull.TargetHull.look"></a>

#### `TargetHull.look()`

One scan, in the order of time: where the pillars are.

```python
TargetHull.look(sensor, deciding=False) -> bool
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sensor` | `'pb.SensorFrame'` |  | the sensor frame (`SensorFrame`) |
| `deciding` | `bool` | `False` | the policy decides on this scan |

**Returns** `bool` – True when the target is in this scan

**Used by** [`TargetHull.draw`](#target_hull.TargetHull.draw)

<sub>Source: [`field_deployment/DYNAMIC/target_hull.py`](../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L292), lines 292–302</sub>

```python
def look(self, sensor: "pb.SensorFrame", deciding: bool = False) -> bool:
    """One scan, in the order of time: where the pillars are.  True if the target is in it."""
    self.times.append(float(sensor.t))
    against_walls, walls = scan_walls(sensor.ranges, unbroken=True)
    off = self._heading_error(against_walls, sensor.pose[2], deciding)
    self.late = off if abs(off) <= LATE_DEG else 0.0
    if sensor.pose_stale:                       # an old position would put every return in the wrong place
        return False
    if not deciding and abs(off) > MOVED_DEG:   # a drifting heading moves a still pillar, and ten sightings a second follow it
        return False
    return self._look(self.times[-1], sensor, self._in_pool(sensor.ranges, against_walls, walls), deciding)
```

<a id="target_hull.TargetHull.draw"></a>

#### `TargetHull.draw()`

The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw.

```python
TargetHull.draw(sensor) -> 'pb.SensorFrame'
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `sensor` | `'pb.SensorFrame'` | the sensor frame (`SensorFrame`) |

**Returns** `'pb.SensorFrame'` – the same frame, with `drawn` set where there is something to draw

**How it works**

1. The pool walls are read from the scan. They show by how much the received heading is late or early in this scan
   (`_heading_error`), and which returns lie on a wall (`_in_pool`).
2. The rest of the scan is searched for pillars, and the target chosen among them (`_look`). A frame without a fresh pose is
   not searched.
3. The state follows: `found` in this scan; `kept`, unseen for up to `--hull-hold-s`, with the hull carried on along its track;
   `lost` after that; before the first sighting `waiting`, a pillar at rest near the start mark, or `not found`.
4. The simulator's own raycast gives the range of the hull (while found or kept) and of the squares on every beam, and the
   nearest of these and the measurement is taken.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L261"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 261–290 (30 lines)</summary>

```python
def draw(self, sensor: "pb.SensorFrame") -> "pb.SensorFrame":
    """The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw."""
    t, seen = float(sensor.t), self.look(sensor, deciding=True)
    for square in self.squares:
        square.move()
    unseen_s = None if self.target is None else t - self.target.t
    waiting = any(np.hypot(*(k.at(t) - self.mark)) <= MARK_M for k in self.others)
    state = ("found" if seen else "kept" if unseen_s is not None and unseen_s <= self.hold_s else
             "lost" if self.counts["found"] else "waiting" if waiting else "not found")
    self.counts[state] += 1
    self._turn(t)
    self.t = t
    self.report = {"state": state, "pose": None, "beams": 0, "unseen_s": unseen_s}
    if self.squares:
        self.report.update(square_m=self.square_m, squares=[s.report(t) for s in self.squares])
    if state in ("found", "kept"):
        x, y = self.target.path[-1][1:] if seen else self.target.at(t)
        self.report.update(pose=[float(x), float(y), self.heading], speed=float(np.hypot(*self.target.velocity())))
    drawn = sensor.ranges.copy()
    for kind in ("hull", "square"):
        scene = [corners for name, corners in shapes(self.report) if name == kind]
        if scene:
            ranges = self.caster.scan(sensor.pose[:2], sensor.pose[2] + self.late, obstacles=scene)
            self.report["beams" if kind == "hull" else "square_beams"] = int(np.sum(ranges < drawn))
            drawn = np.minimum(drawn, ranges)
    if not shapes(self.report):
        return sensor
    nearer = np.flatnonzero(drawn < sensor.ranges)
    self.report.update(beam_index=nearer.tolist(), beam_range=drawn[nearer].tolist())
    return dataclasses.replace(sensor, drawn=drawn)
```

</details>

<a id="target_hull.TargetHull.pillars"></a>

#### `TargetHull.pillars()`

The middle of every group of returns that could be a pillar of this side; `points` in the scan's order.

```python
TargetHull.pillars(points, origin, side) -> List[np.ndarray]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | returns on the map, in the scan's order [m] |
| `origin` | `np.ndarray` | position of the LiDAR on the map [m] |
| `side` | `float` | side of the pillars looked for [m] |

**Returns** `List[np.ndarray]` – the middle of every pillar-sized group [m]

**How it works**

A group is too wide or too deep for a pillar when it exceeds the diagonal, or the side, by 0.15 m. The returns lie on the near faces, so
the middle is set behind them, by an amount that follows from the known side.

**Used by** [`TargetHull._look`](#target_hull.TargetHull._look)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L383"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 383–411 (29 lines)</summary>

```python
def pillars(self, points: np.ndarray, origin: np.ndarray, side: float) -> List[np.ndarray]:
    """The middle of every group of returns that could be a pillar of this side; `points` in the scan's order.

    The returns come from the near faces.  Seen from any side, a square's middle lies on average
    side^2 / (2 width) behind them, its width across the beams being between the side and the diagonal.
    """
    if len(points) < MIN_BEAMS:
        return []
    diagonal = math.sqrt(2.0) * side
    away = points - origin
    reach = np.hypot(*away.T)
    apart = np.hypot(*(points - np.roll(points, 1, axis=0)).T) > SPLIT_M + BEAM_RAD * reach    # from the return before
    groups = np.split(np.arange(len(points)), np.flatnonzero(apart[1:]) + 1)
    if len(groups) > 1 and not apart[0]:        # an object dead ahead has the scan's first and last beams
        groups[0] = np.concatenate((groups.pop(), groups[0]))
    found = []
    for g in groups:
        if len(g) < MIN_BEAMS:
            continue
        ahead = away[g].mean(axis=0) / np.hypot(*away[g].mean(axis=0))
        across = np.array([ahead[1], -ahead[0]])
        depth, offset = away[g] @ ahead, away[g] @ across
        beam_m = BEAM_RAD * float(depth.mean())
        width = float(np.ptp(offset)) + beam_m
        if width > diagonal + 0.15 + beam_m or np.ptp(depth) > side + 0.15:
            continue
        behind = side ** 2 / (2.0 * min(max(width, side), diagonal))
        found.append(origin + (depth.mean() + behind) * ahead + 0.5 * (offset.min() + offset.max()) * across)
    return found
```

</details>

<a id="target_hull.TargetHull._look"></a>

#### `TargetHull._look()`

The pillars of one scan to the tracks, then the choice of the target.

```python
TargetHull._look(t, sensor, in_pool, deciding) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time of the scan [s] |
| `sensor` |  | the sensor frame (`SensorFrame`) |
| `in_pool` | `np.ndarray` | for every beam, whether it ends clear of the pool walls |
| `deciding` | `bool` | the policy decides on this scan |

**Returns** `bool` – True when the target is in this scan

**How it works**

- Every pillar near the field case's line is followed. The nearest pairs of track and pillar are joined first, so an obstacle beside the
  target keeps its own returns.
- A followed pillar becomes the target when it moves along the case's line, at half the case's speed or more, inside the box
  where the case's target runs. **At rest it gets no hull, not even on the start mark:** one scan
  cannot tell it from an obstacle.
- Something else that moves along the line at about that speed is taken for the target.

**Used by** [`TargetHull.look`](#target_hull.TargetHull.look)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L329"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 329–367 (39 lines)</summary>

```python
def _look(self, t: float, sensor, in_pool: np.ndarray, deciding: bool) -> bool:
    """The pillars of one scan to the tracks, then the choice of the target.  True if it is in this scan."""
    x, y, heading = sensor.pose[0], sensor.pose[1], sensor.pose[2] + self.late
    origin = np.array(tracking.sensor_origin(x, y, heading))
    ranges = np.where(in_pool, sim_lidar.apply_min_range(sensor.ranges), cfg.LIDAR_RANGE)
    points = tracking.scan_to_points(ranges, self.caster.bearings, *origin, heading)
    pillars = self.pillars(points[~self.still.holds(points)], origin, self.pillar_m)

    tracks = self.others + ([self.target] if self.target is not None else [])
    pairs = [(float(np.hypot(*(p - k.at(t)))), i, j) for j, k in enumerate(tracks) for i, p in enumerate(pillars)]
    free, waiting = set(range(len(pillars))), set(range(len(tracks)))
    for distance, i, j in sorted(pairs):        # the nearest pair first; a still neighbour keeps its own returns
        if i in free and j in waiting and distance <= tracks[j].gate(t):
            tracks[j].add(t, pillars[i])
            free.remove(i)
            waiting.remove(j)
    for i in free:
        off = pillars[i] - self.mark
        along, across = float(off @ self.ahead), abs(float(off[0] * self.ahead[1] - off[1] * self.ahead[0]))
        if along > -MARK_M and across <= STRIP_M:
            self.others.append(Track(t, pillars[i], 0.5 * self.speed * self.ahead))     # still or moving: in between

    if self.target is not None and not self.target.alive(t):
        self.target = None
    for k in self.others:
        settled = self.target is not None and t - self.target.t <= self.hold_s
        if not settled and k.t == t and self._on_its_way(k.at(t)) and k.moves_along(self.ahead, self.speed, float(np.hypot(*(k.at(t) - origin)))):
            self.target, k.assumed = k, self.speed * self.ahead
            for square in self.squares:         # taken for a static obstacle while it waited
                if square.place is not None and min(np.hypot(*(np.array(k.path)[:, 1:] - square.place).T)) < AT_REST_M:
                    square.reset()
                    self.counts["squares withdrawn"] += 1
    self.others = [k for k in self.others if k is not self.target and t - k.t <= FOLLOW_S]
    self._learn(t, points, deciding)
    if self.squares:
        static = [p for p in self.pillars(points, origin, self.static_pillar_m) if not self._is_target(t, p)]
        for square in self.squares:
            square.look(t, static)
    return self.target is not None and self.target.t == t
```

</details>

**`Track`, `moves_along` and `Still`**

Every place that has given returns for 4 s holds something static, and its returns are left out of the search. The slowest target leaves a
place within 3 s.

<a id="target_hull.Track"></a>

#### `class Track`

The sightings of one pillar-sized object.

```python
class Track(t, centre, velocity)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time of the first sighting [s] |
| `centre` | `np.ndarray` | its place on the map [m] |
| `velocity` |  | velocity assumed until the sightings give one [m/s] |

**Methods**

| Name | Purpose |
| --- | --- |
| `motion` | (time, position then, velocity) of the line through the last sightings. |
| `moves_along` | It goes on in the direction `ahead`, about as fast as the case says, and in more than one step, which a jump of the pose would show too. |

**Used by** [`TargetHull._look`](#target_hull.TargetHull._look)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L125"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 125–175 (51 lines)</summary>

```python
class Track:
    """The sightings of one pillar-sized object."""

    def __init__(self, t: float, centre: np.ndarray, velocity) -> None:
        self.path: Deque[Tuple[float, float, float]] = collections.deque([(t, *centre)])
        self.assumed = np.asarray(velocity, dtype=float)    # until the sightings give one

    @property
    def t(self) -> float:
        return self.path[-1][0]

    def add(self, t: float, centre: np.ndarray) -> None:
        self.path.append((t, *centre))
        while len(self.path) > 3 and t - self.path[0][0] > 2 * FIT_S:
            self.path.popleft()

    def motion(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """(time, position then, velocity) of the line through the last sightings."""
        path = np.array(self.path)
        path = path[max(0, min(len(path) - 3, int(np.searchsorted(path[:, 0], self.t - FIT_S)))):]
        if path[-1, 0] - path[0, 0] < 1.0:
            return self.t, path[-1, 1:], self.assumed
        middle = path.mean(axis=0)
        off = path - middle
        return middle[0], middle[1:], off[:, 0] @ off[:, 1:] / (off[:, 0] @ off[:, 0])

    def velocity(self) -> np.ndarray:
        return self.motion()[2]

    def at(self, t: float) -> np.ndarray:
        t0, position, velocity = self.motion()
        return position + (t - t0) * velocity

    def gate(self, t: float) -> float:
        return min(GATE_M + GATE_GROWTH_MPS * (t - self.t), GATE_MAX_M)

    def alive(self, t: float) -> bool:
        return t - self.t <= FOLLOW_S or float(np.hypot(*self.velocity())) < SLOW_MPS

    def moves_along(self, ahead: np.ndarray, speed: float, reach: float) -> bool:
        """It goes on in the direction `ahead`, about as fast as the case says, and in more than one step,
        which a jump of the pose would show too.  `reach`: its range, m."""
        path = np.array(self.path)
        gone = (path[:, 1:] - path[0, 1:]) @ np.column_stack((ahead, (ahead[1], -ahead[0])))
        along, across = gone[-1]
        enough = max(MOVED_M, math.radians(MOVED_DEG) * reach)
        after = np.searchsorted(path[:, 0], path[:-1, 0] + STEP_S, side="right") - 1
        steps = gone[np.maximum(after, np.arange(1, len(path))), 0] - gone[:-1, 0]
        return bool(path[-1, 0] - path[0, 0] >= MOVED_S and along >= enough and abs(across) <= 0.5 * along and along - steps.max() >= 0.3 * enough
                    and LEAST_SHARE * speed <= along / (path[-1, 0] - path[0, 0]) <= 2.0 * speed + 0.2
                    and self.velocity() @ ahead >= LEAST_SHARE * speed)
```

</details>

<a id="target_hull.Track.moves_along"></a>

#### `Track.moves_along()`

It goes on in the direction `ahead`, about as fast as the case says, and in more than one step, which a jump of the pose would show too.

```python
Track.moves_along(ahead, speed, reach) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ahead` | `np.ndarray` | direction of the case's line, as a unit vector |
| `speed` | `float` | the target's speed in the field case [m/s] |
| `reach` | `float` | distance from the LiDAR [m] |

**Returns** `bool` – True when it moves along the line as the target would

**Used by** [`TargetHull._look`](#target_hull.TargetHull._look)

<sub>Source: [`field_deployment/DYNAMIC/target_hull.py`](../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L164), lines 164–175</sub>

```python
def moves_along(self, ahead: np.ndarray, speed: float, reach: float) -> bool:
    """It goes on in the direction `ahead`, about as fast as the case says, and in more than one step,
    which a jump of the pose would show too.  `reach`: its range, m."""
    path = np.array(self.path)
    gone = (path[:, 1:] - path[0, 1:]) @ np.column_stack((ahead, (ahead[1], -ahead[0])))
    along, across = gone[-1]
    enough = max(MOVED_M, math.radians(MOVED_DEG) * reach)
    after = np.searchsorted(path[:, 0], path[:-1, 0] + STEP_S, side="right") - 1
    steps = gone[np.maximum(after, np.arange(1, len(path))), 0] - gone[:-1, 0]
    return bool(path[-1, 0] - path[0, 0] >= MOVED_S and along >= enough and abs(across) <= 0.5 * along and along - steps.max() >= 0.3 * enough
                and LEAST_SHARE * speed <= along / (path[-1, 0] - path[0, 0]) <= 2.0 * speed + 0.2
                and self.velocity() @ ahead >= LEAST_SHARE * speed)
```

<a id="target_hull.Still"></a>

#### `class Still`

The places that hold something static: the layout's panels, and all that has given returns for `STILL_S`.

```python
class Still(panels=())
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `panels` | `Sequence` | `()` | outlines of the layout's panels |

**Methods**

| Name | Purpose |
| --- | --- |
| `cells` | (cell of each point, clipped to the grid; whether the point is on it). |
| `holds` | True for a point at such a place, or beyond the map's edge. |
| `learn` | The scans up to a decision count as one. |

**Used by** `TargetHull.__init__`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L82"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 82–122 (41 lines)</summary>

```python
class Still:
    """The places that hold something static: the layout's panels, and all that has given returns for `STILL_S`."""

    CELL_M, EDGE_M = 0.1, 1.0       # cells of the grid; the grid reaches this far beyond the map
    STILL_S, SCANS = 4.0, 4         # the slowest target (0.23 m/s) leaves a place within 3 s
    PANEL_M = 0.25                  # around the layout's panels, for their placing and the pose

    def __init__(self, panels: Sequence = ()) -> None:
        shape = tuple(int(round((side + 2 * self.EDGE_M) / self.CELL_M)) + 1 for side in (cfg.MAP_WIDTH, cfg.MAP_HEIGHT))
        self.first, self.count = np.full(shape, np.inf), np.zeros(shape, dtype=int)
        self.still, self.hit = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)     # hit: since the last decision
        x, y = (np.arange(n) * self.CELL_M - self.EDGE_M for n in shape)
        for poly in panels:
            (x0, y0), (x1, y1) = np.min(poly, axis=0) - self.PANEL_M, np.max(poly, axis=0) + self.PANEL_M
            self.still[np.ix_((x >= x0) & (x <= x1), (y >= y0) & (y <= y1))] = True

    def cells(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(cell of each point, clipped to the grid; whether the point is on it)."""
        cells = np.rint((points + self.EDGE_M) / self.CELL_M).astype(int)
        top = np.array(self.still.shape) - 1
        return np.clip(cells, 0, top), np.all((cells >= 0) & (cells <= top), axis=1)

    def holds(self, points: np.ndarray) -> np.ndarray:
        """True for a point at such a place, or beyond the map's edge."""
        cells, inside = self.cells(points)
        return ~inside | self.still[cells[:, 0], cells[:, 1]]

    def learn(self, points: np.ndarray, t: float, deciding: bool) -> None:
        """The scans up to a decision count as one."""
        cells, inside = self.cells(points)
        hit = self.hit
        for dx in (-1, 0, 1):                   # with their neighbours: the returns scatter by a cell
            for dy in (-1, 0, 1):
                near = np.clip(cells[inside] + (dx, dy), 0, np.array(hit.shape) - 1)
                hit[near[:, 0], near[:, 1]] = True
        if not deciding:
            return
        self.first[hit] = np.minimum(self.first[hit], t)
        self.count[hit] += 1
        self.still[hit] |= (self.count[hit] >= self.SCANS) & (t - self.first[hit] >= self.STILL_S)
        hit[:] = False
```

</details>

**`Square` and `look`**

1. Before it is found, only pillars within 0.8 m of the layout mark count, and not those nearer to the target than to the mark
   (`_is_target`). The pillar must stand still for as long as the target would need for 0.3 m, and 1 s at least. The square then appears at the
   pillar, not at the mark.
2. After that it stays to the end of the run. The new findings move it once per decision (`Square.move`), by a share of the difference, 0.2 m at most.

If the target is later found on the track that a square was given to, the square is withdrawn.

<a id="target_hull.Square"></a>

#### `class Square`

One static obstacle: a pillar near its layout mark, from its first finding to the end of the run.

```python
class Square(mark, target_speed)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `mark` | `np.ndarray` | the layout mark [m] |
| `target_speed` | `float` | the target's speed in the field case [m/s] |

**Methods**

| Name | Purpose |
| --- | --- |
| `look` | The pillars of one scan, without the target. |
| `move` | Once per decision: towards the findings since the last one. |

**Used by** `TargetHull.__init__`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L178"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 178–225 (48 lines)</summary>

```python
class Square:
    """One static obstacle: a pillar near its layout mark, from its first finding to the end of the run."""

    def __init__(self, mark: np.ndarray, target_speed: float) -> None:
        self.mark, self.speed = mark, target_speed
        self.reset()

    def reset(self) -> None:
        self.place: Optional[np.ndarray] = None     # of its middle; None: not found yet
        self.sightings: List[Tuple[float, np.ndarray]] = []         # until it is found
        self.recent: List[np.ndarray] = []                          # findings since the last decision
        self.n, self.t = 0, None                    # findings, and the last one's time

    def look(self, t: float, pillars: List[np.ndarray]) -> None:
        """The pillars of one scan, without the target."""
        around = self.place if self.place is not None else self.sightings[-1][1] if self.sightings else self.mark
        if self.place is None:
            pillars = [p for p in pillars if np.hypot(*(p - self.mark)) <= NEAR_MARK_M]
        else:
            reach = min(GATE_M + 0.1 * (t - self.t), GATE_MAX_M)
            pillars = [p for p in pillars if np.hypot(*(p - self.place)) <= reach]
        if not pillars:
            return
        seen = min(pillars, key=lambda p: np.hypot(*(p - around)))
        if self.place is not None:
            self.recent.append(seen)
        else:
            if self.sightings and np.hypot(*(seen - around)) > AT_REST_M:
                self.sightings = []                 # another one, or one that moves
            self.sightings.append((t, seen))
            t0, first = self.sightings[0]
            if t - t0 < max(1.0, AT_REST_M / self.speed) or np.hypot(*(seen - first)) > REST_SHARE * self.speed * (t - t0):
                return
            self.place, self.n = np.mean([p for _, p in self.sightings], axis=0), len(self.sightings)
        self.t = t

    def move(self) -> None:
        """Once per decision: towards the findings since the last one."""
        if self.recent:
            self.n += 1
            step = max(1.0 / self.n, SMALLEST_GAIN) * (np.mean(self.recent, axis=0) - self.place)
            self.place = self.place + step * min(1.0, STEP_M / max(float(np.hypot(*step)), 1e-9))
            self.recent = []

    def report(self, t: float) -> Dict:
        found = self.place is not None
        return {"mark": self.mark.tolist(), "state": "not found" if not found else "found" if self.t == t else "kept",
                "place": self.place.tolist() if found else None, "unseen_s": t - self.t if found else None}
```

</details>

<a id="target_hull.Square.look"></a>

#### `Square.look()`

The pillars of one scan, without the target.

```python
Square.look(t, pillars) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time of the scan [s] |
| `pillars` | `List[np.ndarray]` | the middles of the pillars in this scan, without the target [m] |

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L191"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 191–212 (22 lines)</summary>

```python
def look(self, t: float, pillars: List[np.ndarray]) -> None:
    """The pillars of one scan, without the target."""
    around = self.place if self.place is not None else self.sightings[-1][1] if self.sightings else self.mark
    if self.place is None:
        pillars = [p for p in pillars if np.hypot(*(p - self.mark)) <= NEAR_MARK_M]
    else:
        reach = min(GATE_M + 0.1 * (t - self.t), GATE_MAX_M)
        pillars = [p for p in pillars if np.hypot(*(p - self.place)) <= reach]
    if not pillars:
        return
    seen = min(pillars, key=lambda p: np.hypot(*(p - around)))
    if self.place is not None:
        self.recent.append(seen)
    else:
        if self.sightings and np.hypot(*(seen - around)) > AT_REST_M:
            self.sightings = []                 # another one, or one that moves
        self.sightings.append((t, seen))
        t0, first = self.sightings[0]
        if t - t0 < max(1.0, AT_REST_M / self.speed) or np.hypot(*(seen - first)) > REST_SHARE * self.speed * (t - t0):
            return
        self.place, self.n = np.mean([p for _, p in self.sightings], axis=0), len(self.sightings)
    self.t = t
```

</details>

<a id="target_hull.shapes"></a>

#### `shapes()`

[("hull" or "square", its corners on the map)] as drawn into one scan; `report` as in the log (`target_hull`).

```python
shapes(report) -> List[Tuple[str, List[Tuple[float, float]]]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `report` | `Optional[Dict]` | `target_hull` of one logged decision |

**Returns** `List[Tuple[str, List[Tuple[float, float]]]]` – kind and corners [m] of every drawn shape

**Used by** `p3_stop_tests.hull_tests`, [`TargetHull.draw`](#target_hull.TargetHull.draw), `udp_live_p3.main`

<sub>Source: [`field_deployment/DYNAMIC/target_hull.py`](../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L228), lines 228–234</sub>

```python
def shapes(report: Optional[Dict]) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """[("hull" or "square", its corners on the map)] as drawn into one scan; `report` as in the log (`target_hull`)."""
    report = report or {}
    drawn = [] if report.get("pose") is None else [("hull", hull_polygon(*report["pose"], OUTLINE))]
    h = 0.5 * report.get("square_m", 0.0)
    return drawn + [("square", [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)])
                    for x, y in (s["place"] for s in report.get("squares", ()) if s["place"] is not None)]
```

<a id="target_hull.TargetHull._turn"></a>

#### `TargetHull._turn()`

The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump.

```python
TargetHull._turn(t) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time of the scan [s] |

**Used by** [`TargetHull.draw`](#target_hull.TargetHull.draw)

<sub>Source: [`field_deployment/DYNAMIC/target_hull.py`](../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L413), lines 413–421</sub>

```python
def _turn(self, t: float) -> None:
    """The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump."""
    aim = self.sheet_heading
    if self.target is not None:
        vx, vy = self.target.velocity()
        share = min(max((math.hypot(vx, vy) - SLOW_MPS) / (MOVING_MPS - SLOW_MPS), 0.0), 1.0)
        aim += share * wrap(math.degrees(math.atan2(vx, vy)) - aim)
    most = 0.0 if self.t is None else TURN_DPS * max(0.0, t - self.t)
    self.heading = (self.heading + min(max(wrap(aim - self.heading), -most), most)) % 360.0
```

<a id="target_hull.TargetHull.say"></a>

#### `TargetHull.say()`

For the operator's panel.

```python
TargetHull.say() -> List[str]
```

**Returns** `List[str]` – the hull's state in words, and the squares'

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/target_hull.py#L423"><code>field_deployment/DYNAMIC/target_hull.py</code></a>, lines 423–438 (16 lines)</summary>

```python
def say(self) -> List[str]:
    """For the operator's panel."""
    r = self.report
    rate = (len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-9) if self.times else 0.0
    if r["pose"] is None:
        lines = [f"TARGET HULL: {r['state'].upper()}, no hull drawn"]
    else:
        x, y, heading = r["pose"]
        lines = [f"target hull: {r['state']}" + (f" for {r['unseen_s']:.1f} s unseen" if r["state"] == "kept" else "")
                 + f", x={x:.2f} y={y:.2f} hdg={heading:.0f} {r['speed']:.2f} m/s, {r['beams']} beams"]
    lines[0] += f" [{rate:.0f} scans/s]"
    if self.squares:
        lines.append("static squares: " + "; ".join(
            "mark ({:.1f}, {:.1f}) ".format(*s["mark"]) + ("NOT FOUND" if s["place"] is None else "{} at ({:.2f}, {:.2f})".format(s["state"], *s["place"]))
            for s in r.get("squares", ())))
    return lines
```

</details>

### 7.11 Options, CONFIG, set-up and the main loop

<a id="udp_live_p3.build_parser"></a>

#### `build_parser()`

The command-line options.

```python
build_parser() -> argparse.ArgumentParser
```

**Returns** `argparse.ArgumentParser`

**How it works**

The network options keep the July bridge's names and defaults. Abbreviations are off, so a July
option that this bridge lacks fails instead of silently matching another. `--heading received`
(the default) takes the pose topic's heading as it is, so the odometry reset sets the path's direction;
`--heading walls` (2026-12-27) measures it on the pool walls (section 7.9), and `--correct-heading` (2026-12-30) goes on
following them during the run. `--stop-at-goal` sends zero commands once the goal is reached; without
astern the vessel then coasts. The stop limits of section 7.7 and
`--ego-jump-m` were added on 2026-12-23. `--start-now` (bench only) starts the policy at the first LiDAR
scan without the start key.

`build_parser` knows nothing of CONFIG, so the bench tools and the tests, which call it, have the defaults written here.

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), [`p3_closed_loop.run_live`](field_bench_tools.md#p3_closed_loop.run_live), `p3_shadow_replay.args_for`, `p3_stop_tests.Case.__init__`, `p3_stop_tests.walls_tests` and 5 more

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1413"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1413–1524 (112 lines)</summary>

```python
def build_parser() -> argparse.ArgumentParser:
    # Network options, their defaults and the shared flags keep the July bridge's (../STATIC/udp_live_rl.py)
    # names.  No abbreviations: a July option this bridge lacks must fail, not match a longer one.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--local-port", type=int, default=5000)
    ap.add_argument("--server-ip", default=None, help="the vessel, or a relay (default 127.0.0.1)")
    ap.add_argument("--server-port", type=int, default=None, help="default 5050")
    ap.add_argument("--pose-source", choices=tuple(RELAY_PORTS), default=None,
                    help="read the relay of this pose source on this computer (map: port 5051, odom: 5052), in "
                         "place of --server-ip and --server-port; both relays run, so the next run can use the other. "
                         "It is the source of x and y; the heading comes from the odometry in both")
    ap.add_argument("--run-id", default=None, help="run identifier (default: the case and the next free number, e.g. "
                                                   "easy_1-r2, with RUN_PREFIX of CONFIG in front; --start-now: a time stamp)")
    ap.add_argument("--out-dir", default=os.path.join(pb.HERE, "p3_runs"))
    g = ap.add_argument_group("geometry")
    g.add_argument("case_name", nargs="?", default=None, metavar="CASE", help="the test case, e.g. hard_3: the same as --scenario hard_3")
    g.add_argument("--scenario", default=None,
                   help="a set-up by name (static_dynamic_obstacles/src/setups.py): a field test case, e.g. "
                        "easy_1, medium_5, hard_3, or a test set v4 ID, e.g. P2-L1-HO-FIX-03")
    g.add_argument("--case", default=None, help="test set v4 ID, e.g. P2-L1-HO-FIX-03")
    g.add_argument("--layout", default=None, help="L1, L2 or L3")
    g.add_argument("--test-case", type=int, default=None, help="the July bridge's test_run case")
    g.add_argument("--start", default=None, help="x,y in the map frame")
    g.add_argument("--goal", default=None, help="x,y in the map frame")
    g.add_argument("--origin", choices=("start", "map"), default="start",
                   help="start: the first pose is placed at the path start (the July rule); "
                        "map (map pose source only): telemetry is in the map frame up to --map-rotation and --map-offset")
    g.add_argument("--map-rotation", type=float, default=0.0, help="deg, clockwise, telemetry -> map; with --heading walls the rough value, to tell the walls apart")
    g.add_argument("--stop-at-goal", action=argparse.BooleanOptionalAction, default=False,
                   help="once the simulator's goal test passes (within 0.5 m of the goal, or at its end of the path), "
                        "or the vessel passes the end of the path without it, send $CMD,0.00,0.00 for every "
                        "later decision (rudder centred, propulsion off)")
    g.add_argument("--heading", choices=("received", "walls"), default="received",
                   help="the vessel's heading in the pool, with --origin start. received: the pose topic's, as it is (plus "
                        "--map-rotation): its zero sets the path's direction, so the odometry is reset with the bow up the "
                        "pool; the pool walls in the scans check it. walls: measured against the pool walls in "
                        "the last scans before the start, the frame turned by its difference from the received heading; the "
                        "path is straight up the pool whichever way the vessel points, if the pose's zero points up the pool "
                        "within 35 deg, or --map-rotation says how it is turned (the fallback)")
    g.add_argument("--correct-heading", action=argparse.BooleanOptionalAction, default=False,
                   help="follow the heading along the pool walls during the run too, which takes the drift out; starts as "
                        "--heading walls does, whichever --heading is given; needs --origin start")
    g.add_argument("--target-hull", action=argparse.BooleanOptionalAction, default=False,
                   help="draw the target's hull (1.48 x 0.65 m) into the scan around the pillar it carries, and a square "
                        "around each static pillar found near a layout mark, before perception; needs a field case "
                        "(--scenario), whose start mark, heading and speed select the target.  Without it the policy sees "
                        "the pillars only")
    g.add_argument("--pillar-side", type=float, default=0.4, help="m; the side of the target's square pillar")
    g.add_argument("--static-pillar-side", type=float, default=0.4, help="m; the side of the static obstacles' pillars")
    g.add_argument("--square-side", type=float, default=1.0,
                   help="m; the side of the square drawn around a static pillar, whatever the pillar's; 0: no squares")
    g.add_argument("--hull-hold-s", type=float, default=2.0,
                   help="s; the hull is drawn on along the target's track for this long after the pillar was last seen")
    g.add_argument("--map-offset", default="0,0", help="dx,dy, m, applied after the rotation (--origin map)")
    ap.add_argument("--lidar-raw-beams", type=int, default=LIDAR_RAW_BEAMS,
                    help="values in a vessel LiDAR line; a bracketed line of another length or with values "
                         "that are not integers (an IMU record, say) is logged, not decoded; 0: any length")
    ap.add_argument("--pose-map", choices=tuple(sorted(log_parser.POSE_MAPS)), default="nov2026",
                    help="pose layout of the stream: nov2026 (x=-B, y=A, heading=-C), the vessel's and the "
                         "relay's since November 2026; july (x=B, y=-A, heading=-C) for the July and "
                         "February 2026 logs")
    ap.add_argument("--lidar-index0-deg", type=float, default=0.0,
                    help="bearing of the decoder's beam 0, deg clockwise from the bow (July logs: 0)")
    ap.add_argument("--pose-point", choices=("origin", "sensor"), default="origin",
                    help="the point the telemetry pose belongs to: the vessel reference point (the July "
                         "assumption) or the LiDAR, LIDAR_OFFSET_M ahead of it")
    ap.add_argument("--min-decision-interval", type=float, default=0.4,
                    help="s; frames closer than this to the last decision are logged but not acted on")
    ap.add_argument("--ego-window-s", type=float, default=cfg.UPDATE_RATE,
                    help="s; surge, sway and yaw rate from the pose lines this far apart (nearest line), "
                         "the decision interval by default; 0: consecutive lines, as the decoder")
    ap.add_argument("--model-path", default=pb.DEFAULT_MODEL)
    ap.add_argument("--safety", choices=("shadow", "active", "off"), default="shadow")
    ap.add_argument("--shadow-inline", action="store_true",
                    help="run the shadow layer in this process after each command, not in a worker")
    ap.add_argument("--full-filter-trace", action="store_true", help="keep the layer's bulky diagnostics")
    ap.add_argument("--no-send", "--shadow", dest="no_send", action="store_true",
                    help="compute and log, but send no $CMD (--shadow: the July bridge's name)")
    ap.add_argument("--send", dest="no_send", action="store_false", default=False, help="send the commands, although CONFIG says SEND = False")
    ap.add_argument("--rudder-sign", type=float, default=pb.RUDDER_SIGN)
    ap.add_argument("--ego-jump-m", type=float, default=0.0,
                    help="take position steps above this size (m) out of the speed estimate; 0: only count them "
                         "(pose_jumps in summary.json)")
    ap.add_argument("--watchdog-s", type=float, default=1.5,
                    help="s without a decision, after the first one, before zero commands are sent for the rest "
                         "of the run; 0: off")
    ap.add_argument("--max-stale-frames", type=int, default=3,
                    help="decisions in a row without a fresh pose before zero commands are sent for the rest of "
                         "the run; 0: off")
    ap.add_argument("--no-pose-sync", action="store_true")
    ap.add_argument("--pose-wait-s", type=float, default=POSE_WAIT_S)
    ap.add_argument("--estop-stop-speed", type=float, default=0.05)
    ap.add_argument("--estop-min-hold-s", type=float, default=2.0)
    ap.add_argument("--estop-max-brake-s", type=float, default=8.0)
    ap.add_argument("--estop-auto-release-s", type=float, default=0.0)
    ap.add_argument("--headless", action="store_true", help="no window and no keys (bench only; needs --start-now)")
    ap.add_argument("--start-now", action="store_true",
                    help="bench only: the policy starts at the first LiDAR frame, without the checks and SPACE")
    ap.add_argument("--record-video", dest="record_video", action="store_true", default=None,
                    help="record the operator panel to MP4 (the default whenever the window is open; "
                         "the July bridge's option name)")
    ap.add_argument("--no-record-video", dest="record_video", action="store_false",
                    help="do not record the operator panel")
    ap.add_argument("--out-video", default=None,
                    help="MP4 file for the panel video (default <out-dir>/<run-id>/display.mp4)")
    ap.add_argument("--video-fps", type=float, default=10.0, help="frames per second of the panel video")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many decisions (bench)")
    ap.add_argument("--idle-exit-s", type=float, default=0.0,
                    help="stop when no line has arrived for this long after the first line (bench)")
    return ap
```

</details>

**`config_table` and `read_config`**

Every wrong value is listed at once, with its name in CONFIG and the allowed values, before anything is opened.

<a id="udp_live_p3.config_table"></a>

#### `config_table()`

What each name in CONFIG stands for.

```python
config_table() -> Dict[str, Tuple[str, object]]
```

**Returns** `Dict[str, Tuple[str, object]]` – for each name, the option it sets and its allowed values: a tuple, or words

**Used by** [`p3_stop_tests.config_tests`](field_bench_tools.md#p3_stop_tests.config_tests), [`read_config`](#udp_live_p3.read_config)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1532), lines 1532–1542</sub>

```python
def config_table() -> Dict[str, Tuple[str, object]]:
    """{name in CONFIG: (option, allowed values)}."""
    return {"CASE": ("scenario", tuple(ftc.TestCase().names())), "POSE_SOURCE": ("pose_source", tuple(RELAY_PORTS)),
            "HEADING": ("heading", ("received", "walls")), "CORRECT_HEADING": ("correct_heading", YES_NO),
            "SAFETY": ("safety", ("shadow", "active", "off")), "SEND": ("no_send", YES_NO), "TARGET_HULL": ("target_hull", YES_NO),
            "PILLAR_SIDE": ("pillar_side", ABOVE_0), "STATIC_PILLAR_SIDE": ("static_pillar_side", ABOVE_0),
            "SQUARE_SIDE": ("square_side", AT_LEAST_0), "STOP_AT_GOAL": ("stop_at_goal", YES_NO), "RECORD_VIDEO": ("record_video", YES_NO),
            "OUT_DIR": ("out_dir", "a folder name"), "RUN_PREFIX": ("", "text without / and \\"), "RUDDER_SIGN": ("rudder_sign", (-1, 1)),
            "LOCAL_PORT": ("local_port", "a whole number from 1 to 65535"), "POSE_MAP": ("pose_map", tuple(sorted(log_parser.POSE_MAPS))),
            "WATCHDOG_S": ("watchdog_s", AT_LEAST_0), "MAX_STALE_FRAMES": ("max_stale_frames", "a whole number, 0 or more"),
            "HULL_HOLD_S": ("hull_hold_s", AT_LEAST_0), "ESTOP_MAX_BRAKE_S": ("estop_max_brake_s", ABOVE_0)}
```

<a id="udp_live_p3.read_config"></a>

#### `read_config()`

Read CONFIG and check every value.

```python
read_config() -> Dict[str, object]
```

**Returns** `Dict[str, object]` – the value of each option

**Raises** `SystemExit`

**Used by** [`apply_config`](#udp_live_p3.apply_config)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1545"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1545–1563 (19 lines)</summary>

```python
def read_config() -> Dict[str, object]:
    """CONFIG as {option: value}; a value that is not allowed ends the program in words."""
    def fits(value, allowed) -> bool:
        if isinstance(allowed, tuple):
            return type(value) in {type(v) for v in allowed} | ({float} if allowed == (-1, 1) else set()) and value in allowed
        if allowed == "a folder name" or allowed.startswith("text"):
            return isinstance(value, str) and (bool(value.strip()) if allowed == "a folder name" else not re.search(r"[/\\]", value))
        if type(value) not in ((int,) if "whole" in allowed else (int, float)) or not math.isfinite(value):
            return False
        return value > 0 if allowed == ABOVE_0 else 1 <= value <= 65535 if "65535" in allowed else value >= 0

    table = config_table()
    wrong = [f"  {name} = {globals()[name]!r}; allowed: " + (", ".join(map(str if allowed in (YES_NO, (-1, 1)) else repr, allowed))
                                                              if isinstance(allowed, tuple) else allowed)
             for name, (_, allowed) in table.items() if not fits(globals()[name], allowed)]
    if wrong:
        raise SystemExit("[P3] wrong value in CONFIG, at the top of udp_live_p3.py; nothing was started:\n" + "\n".join(wrong))
    values = {option: globals()[name] for name, (option, _) in table.items() if option}
    return dict(values, no_send=not SEND, record_video=None if RECORD_VIDEO else False, out_dir=os.path.join(pb.HERE, OUT_DIR))
```

</details>

<a id="udp_live_p3.apply_config"></a>

#### `apply_config()`

Fill in the options that the command line leaves open with the values of CONFIG.

```python
apply_config(args, given) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | the parsed options, changed in place |
| `given` | `set` | the names of the options on the command line |

**How it works**

Called only when the script runs as a program and without `--start-now`. The hull needs a field case, so another geometry on the
command line switches it off unless `--target-hull` is given too. An own server brings back the July link with its port 5000.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1566"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1566–1583 (18 lines)</summary>

```python
def apply_config(args, given: set) -> None:
    """CONFIG's value for every option that is not on the command line.  What the command line replaces takes the settings
    that belong to it along: another geometry the case, and the hull if that is no field case; an own server the pose source and its port;
    --origin map the heading, and the source that has no fixed frame."""
    values = read_config()
    if given & set(GEOMETRY):
        del values["scenario"]
        if not setups.FIELD_NAME.match((args.scenario or "").strip()):
            values["target_hull"] = False
    if given & {"server_ip", "server_port"}:
        del values["pose_source"], values["local_port"]
    if args.origin == "map":
        del values["heading"], values["correct_heading"]
        if "pose_source" in values:
            values["pose_source"] = "map"
    for option, value in values.items():
        if option not in given:
            setattr(args, option, value)
```

</details>

**`geometry_name`, `next_run_id`, `settings_table`, `say_settings`, `settings_lines`, `target_hull_problem` and `setup`**

Everything except the socket and the window, shared with the bench replay:

1. The rudder sign is applied, and the stopping table installed (or a warning printed).
2. The run folder is created. A run ID used before is refused, so no run overwrites another.
3. The scenario, the policy (with its checks) and the bridge are built, with an active layer only
   for `--safety active`.
4. The shadow sink is chosen. A caller can give its own (`make_shadow`), as the bench replay does.
5. The transform is set up for `--origin map`.
6. The configuration record (options, geometry, seed, start point, clocks, code version and
   hashes) is written.
7. The frame handler is built.

<a id="udp_live_p3.geometry_name"></a>

#### `geometry_name()`

The case in the run's name: hard_3, L1, open (a leg by --start and --goal), july-1.

```python
geometry_name(args) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the parsed options |

**Returns** `str` – the case, the layout, `july-<n>`, or `open` for a leg by its ends

**Used by** [`next_run_id`](#udp_live_p3.next_run_id), [`settings_table`](#udp_live_p3.settings_table)

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1586), lines 1586–1589</sub>

```python
def geometry_name(args) -> str:
    """The case in the run's name: hard_3, L1, open (a leg by --start and --goal), july-1."""
    return re.sub(r"[^\w.-]", "-", (args.scenario or args.case or "").strip()) or (args.layout or "").upper() or (
        f"july-{args.test_case}" if args.test_case is not None else "open")
```

<a id="udp_live_p3.next_run_id"></a>

#### `next_run_id()`

Name a run after its case and the next number in the output folder.

```python
next_run_id(args) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the parsed options |

**Returns** `str` – the run identifier

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1592), lines 1592–1597</sub>

```python
def next_run_id(args) -> str:
    """The case and the number after the highest one in the output folder; -L with the safety layer in control, as on the run sheet.
    A run ended before SPACE was renamed, so its number is free again."""
    name = RUN_PREFIX + geometry_name(args)
    runs = [re.fullmatch(re.escape(name) + r"-r(\d+)(-L)?", d) for d in (os.listdir(args.out_dir) if os.path.isdir(args.out_dir) else ())]
    return f"{name}-r{1 + max((int(m[1]) for m in runs if m), default=0)}" + ("-L" if args.safety == "active" else "")
```

<a id="udp_live_p3.settings_table"></a>

#### `settings_table()`

The settings in use: (what, value, options it depends on).

```python
settings_table(args) -> List[Tuple[str, str, Tuple[str, ...]]]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the parsed options |

**Returns** `List[Tuple[str, str, Tuple[str, ...]]]` – for each setting its name, its value in words and the options it depends on

**Used by** [`say_settings`](#udp_live_p3.say_settings), [`settings_lines`](#udp_live_p3.settings_lines)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1600"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1600–1615 (16 lines)</summary>

```python
def settings_table(args) -> List[Tuple[str, str, Tuple[str, ...]]]:
    """The settings in use: (what, value, options it depends on)."""
    yes = lambda on: "yes" if on else "no"
    link = f"{args.server_ip}:{args.server_port}"
    return [("case", geometry_name(args) + (f" ({args.start} to {args.goal})" if geometry_name(args) == "open" else ""), GEOMETRY),
            ("x and y from", f"{args.pose_source}, relay {link}" if args.pose_source else f"the server {link}", ("pose_source", "server_ip", "server_port")),
            ("heading", "walls, for the wall correction" if args.correct_heading else args.heading, ("heading",)), ("wall correction", "on" if args.correct_heading else "off", ("correct_heading",)),
            ("safety layer", args.safety, ("safety",)), ("commands", "NOT SENT" if args.no_send else "sent", ("no_send",)),
            ("target hull", f"on, pillar {args.pillar_side:g} m, obstacles' pillars {args.static_pillar_side:g} m, squares {args.square_side:g} m, "
             f"kept {args.hull_hold_s:g} s" if args.target_hull else "off", ("target_hull", "pillar_side", "static_pillar_side", "square_side", "hull_hold_s")),
            ("stop at the goal", yes(args.stop_at_goal), ("stop_at_goal",)), ("video", yes(args.record_video), ("record_video",)),
            ("rudder sign", f"{args.rudder_sign:g}", ("rudder_sign",)), ("own port", str(args.local_port), ("local_port",)),
            ("pose layout", args.pose_map, ("pose_map",)),
            ("stops", f"{args.watchdog_s:g} s without a decision, {args.max_stale_frames} without a pose, astern {args.estop_max_brake_s:g} s at most",
             ("watchdog_s", "max_stale_frames", "estop_max_brake_s")),
            ("run", args.run_id or "a time stamp", ("run_id",)), ("folder", os.path.abspath(args.out_dir), ("out_dir",))]
```

</details>

<a id="udp_live_p3.say_settings"></a>

#### `say_settings()`

Print all settings in use, those of the command line marked.

```python
say_settings(args, given) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | the parsed options |
| `given` | `set` | the names of the options on the command line |

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1618), lines 1618–1626</sub>

```python
def say_settings(args, given: set) -> None:
    """All settings in use, before anything starts; * marks what the command line changed."""
    table = settings_table(args)
    print("[P3] SETTINGS OF THIS RUN    (* from the command line)" + ("; --start-now: CONFIG is not used" if args.start_now else ""))
    for what, value, options in table:
        print(f"[P3] {'*' if given & set(options) else ' '} {what:<17s}{value}")
    rest = given - {option for _, _, options in table for option in options} - {"case_name"}
    if rest:
        print("[P3] * also: " + ", ".join(f"--{option.replace('_', '-')} {getattr(args, option)}" for option in sorted(rest)))
```

<a id="udp_live_p3.settings_lines"></a>

#### `settings_lines()`

The settings that decide a run, for the panel until the start.

```python
settings_lines(args) -> List[str]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the parsed options |

**Returns** `List[str]` – two lines for the panel

**Used by** [`p3_stop_tests.config_tests`](field_bench_tools.md#p3_stop_tests.config_tests), `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1629), lines 1629–1634</sub>

```python
def settings_lines(args) -> List[str]:
    """The settings that decide a run, for the panel until the start."""
    said = {what: value for what, value, _ in settings_table(args)}
    return [f"CASE {said['case']} | x, y {(args.pose_source or 'server').upper()} | heading {'WALLS' if args.correct_heading else args.heading.upper()}, wall correction "
            f"{said['wall correction'].upper()}",
            f"safety {args.safety.upper()} | hull {'ON' if args.target_hull else 'OFF'} | commands {said['commands'].upper()}"]
```

<a id="udp_live_p3.target_hull_problem"></a>

#### `target_hull_problem()`

Why --target-hull cannot be used with these arguments; empty when it can.

```python
target_hull_problem(args) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the parsed options |

**Returns** `str` – why `--target-hull` cannot be used; empty when it can

**Used by** `p3_stop_tests.hull_tests`, `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1637), lines 1637–1644</sub>

```python
def target_hull_problem(args) -> str:
    """Why --target-hull cannot be used with these arguments; empty when it can."""
    if not args.target_hull:
        return ""
    if not args.scenario or not setups.FIELD_NAME.match(args.scenario.strip()):
        return "--target-hull needs a field case (easy_1 ... hard_5): its sheet says where the target starts"
    return "" if min(args.pillar_side, args.static_pillar_side) > 0 and min(args.hull_hold_s, args.square_side) >= 0 else \
        "--pillar-side and --static-pillar-side must be positive, --hull-hold-s and --square-side not negative"
```

<a id="udp_live_p3.setup"></a>

#### `setup()`

Everything but the socket and the window.

```python
setup(args, make_shadow=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `make_shadow` | `None` | replacement for the shadow layer's process, for tests |

**Returns** the frame handler, the run folder and the text naming the scenario

**Raises** `SystemExit`

**Used by** [`p3_closed_loop.run`](field_bench_tools.md#p3_closed_loop.run), [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `p3_stop_tests.Case.__init__`, `p3_stop_tests.between_tests`, `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1647"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1647–1698 (52 lines)</summary>

```python
def setup(args, *, make_shadow=None):
    """Everything but the socket and the window.  `make_shadow` replaces the shadow layer's process."""
    pb.RUDDER_SIGN = float(args.rudder_sign)
    table = pb.use_stopping_table()
    if not table["installed"]:
        print(f"[P3] WARNING: stopping-profile table not used ({table['reason']}); each new surge value "
              "costs ~0.5 s once.  Build it: python p3_bridge.py --build-stopping-table")
    run_id = args.run_id or time.strftime("p3-%Y%m%d-%H%M%S")
    run_dir = os.path.join(args.out_dir, run_id)
    if os.path.exists(run_dir):
        raise SystemExit(f"[P3] run {run_id} exists already ({run_dir}): give another --run-id")
    os.makedirs(run_dir)
    built, seed, geometry = scenario_from_args(args)
    hull, sheet = None, None
    if args.target_hull:
        sheet = ftc.TestCase().target(args.scenario.strip())
        hull = TargetHull(sheet, built.flags.get("fixed_obstacles", ()), pillar_m=args.pillar_side, hold_s=args.hull_hold_s,
                          static_pillar_m=args.static_pillar_side, square_m=args.square_side)
    policy = pb.Policy(args.model_path)
    bridge = pb.Bridge(built, policy, seed=seed,
                       layer=pb.SafetyLayer("active") if args.safety == "active" else None)
    compact = not args.full_filter_trace
    shadow_path = os.path.join(run_dir, "shadow.jsonl")
    kind = "runner" if make_shadow else "inline" if args.shadow_inline else "worker"
    shadow = None
    if args.safety == "shadow":
        shadow = (InlineShadow(bridge, shadow_path, run_id, compact) if kind == "inline"
                  else (make_shadow or WorkerShadow)(built, seed, shadow_path, run_id, compact))
    transform = None
    if args.origin == "map":
        dx, dy = _xy(args.map_offset)
        transform = pb.PoseTransform(args.map_rotation, dx, dy)
    config = {"bridge": "udp_live_p3", "geometry_source": geometry, "seed": seed, "args": vars(args),
              "shadow": kind if shadow is not None else None, "start_xy": path_start(built),
              "wall_utc_at_start": time.time(), "perf_counter_at_start": time.perf_counter(),
              "git_head": pb.git_head(), "source_sha256": pb.source_hashes(),
              "pose_match_s": POSE_MATCH_S, "pose_map": args.pose_map, "rudder_sign": pb.RUDDER_SIGN, "compact": compact,
              "stopping_table": table}
    if hull is not None:
        config["target_sheet"] = sheet
    handler = FrameHandler(bridge=bridge, policy=policy, run_id=run_id, run_dir=run_dir, target_hull=hull,
                           start_xy=path_start(built), transform=transform, map_rotation=args.map_rotation,
                           lidar_index0_deg=args.lidar_index0_deg, latch=make_latch(args),
                           safety_mode=args.safety, compact=compact, config=config, shadow=shadow,
                           pose_point=args.pose_point, min_interval_s=args.min_decision_interval,
                           ego_window_s=args.ego_window_s, ego_jump_m=args.ego_jump_m, lidar_raw_beams=args.lidar_raw_beams,
                           pose_map=args.pose_map,
                           walls=pool_walls.WallHeading(path_heading(built), args.lidar_index0_deg, args.map_rotation),
                           heading="walls" if args.correct_heading else args.heading, correct_heading=args.correct_heading,
                           map_position=MapPosition() if args.pose_source == "map" and args.origin == "start" else None,
                           stop_at_goal=args.stop_at_goal, max_stale_frames=args.max_stale_frames)
    return handler, run_dir, geometry
```

</details>

<a id="udp_live_p3.finish"></a>

#### `finish()`

Close the logs and write `summary.json`.

```python
finish(handler, run_dir, args, geometry, stats, pose_sync) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `handler` | `FrameHandler` | the frame handler (`FrameHandler`) |
| `run_dir` | `str` | folder of the run |
| `args` |  | parsed command-line options |
| `geometry` | `str` | text naming the scenario, for the panel and the summary |
| `stats` | `Dict` | counts of the program's loop |
| `pose_sync` |  | the pairing of scans and poses (`PoseSync`) |

**Returns** `Dict` – the summary

**How it works**

Closes the shadow sink (waiting for its backlog) and writes `summary.json`:

- the settings in use (`settings`) and the names of those from the command line (`from_command_line`);
- the counts of lines, decisions, skips, errors and lines not decoded;
- the pose sync's released, stale and superseded counts;
- the shadow and active layer totals;
- the press of the start key (`start_press`) and the pauses (`paused`, `pauses`);
- every operator stop;
- the position jumps (`pose_jumps`, `pose_jump_max_m`);
- the automatic stop (`auto_stop`: kind, reason and decision);
- the pose source, the relay's description (`relay`) and the datagrams of other senders
  (`datagrams_ignored`);
- `anchor_rotation_deg` and `goal_stop_at_decision` (`None` when unused).

**Used by** [`p3_shadow_replay.replay_inproc`](field_bench_tools.md#p3_shadow_replay.replay_inproc), `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1701"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1701–1729 (29 lines)</summary>

```python
def finish(handler: FrameHandler, run_dir: str, *, args, geometry: str, stats: Dict, pose_sync) -> Dict:
    shadow = handler.shadow.close() if handler.shadow is not None else None
    layer = handler.bridge.layer
    summary = {"run_id": handler.run_id, "geometry": geometry, "safety": args.safety,
               "pose_source": args.pose_source, "pose_map": args.pose_map, "settings": vars(args),
               "from_command_line": handler.config.get("from_command_line"), "anchor_rotation_deg": handler.anchor_rotation,
               "pose_jumps": handler.ego.jumps, "pose_jump_max_m": round(handler.ego.jump_max_m, 3),
               "start_press": handler.start_press, "paused": bool(handler.pauses), "pauses": handler.pauses,
               "goal_stop_at_decision": handler.goal_k, "auto_stop": handler.stopped, **stats,
               "decisions": handler.frames, "frames_skipped": handler.skipped, "errors": handler.errors,
               "line_kinds": dict(handler.line_kinds), "lines_not_decoded": handler.not_decoded,
               "decode_errors": handler.decode_errors,
               "pose_sync": {"released": pose_sync.released, "stale": pose_sync.stale,
                             "superseded": pose_sync.superseded},
               "shadow": shadow,
               "active_layer": None if layer is None else {"decisions": layer.decisions, "changes": layer.changes,
                                                           "first_change": layer.first_change,
                                                           "committed": layer.filter.estop_committed_decision},
               "operator_stops": [dataclasses.asdict(e) for e in handler.latch.events]}
    if handler.target_hull is not None:
        summary["target_hull"] = dict(handler.target_hull.counts, scans_between=handler.line_kinds["scan between"])
    if handler.correction is not None:
        q = handler.correction
        summary["heading_correction"] = {"end_deg": handler.correction_deg(), "since_start_deg": q.rotation - q.start,
                                         "largest_step_deg": q.largest_step, "decisions": dict(q.counts)}
    handler.close()
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(pb.jsonable(summary), fh, indent=1)
    return summary
```

</details>

<a id="udp_live_p3.send_zero_on_exit"></a>

#### `send_zero_on_exit()`

Rudder centred and zero propulsion, three times; returns how many went out.

```python
send_zero_on_exit(sock, server, enabled) -> int
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `sock` |  | the open UDP socket |
| `server` |  | address of the vessel (IP, port) |
| `enabled` | `bool` | False sends nothing |

**Returns** `int` – number of messages sent

**How it works**

The zero command on exit: `$CMD,0.00,0.00` (rudder centred, zero propulsion) three times, 50 ms
apart, unless the run is in no-send mode. A send that fails is reported and the others still go.
Ctrl+C and a closed terminal are ignored meanwhile (`field_common.uninterrupted`). It returns the count sent, which the summary
records as `exit_zero_sent`. Without it the vessel would be left on the last command the policy
issued. A process killed outright (`kill -9`, power loss) sends nothing, so the radio-control
override and the operator remain the stop of last resort.

**Used by** [`p3_stop_tests.live_tests`](field_bench_tools.md#p3_stop_tests.live_tests), `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1737"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1737–1752 (16 lines)</summary>

```python
def send_zero_on_exit(sock, server, *, enabled: bool) -> int:
    """Rudder centred and zero propulsion, three times; returns how many went out."""
    if not enabled:
        return 0
    sent = 0
    with uninterrupted():                          # a second Ctrl+C does not skip the zeros
        for i in range(EXIT_ZERO_REPEATS):
            try:
                sock.sendto(EXIT_ZERO.encode(), server)
                sent += 1
            except OSError as exc:
                print(f"[UDP] zero command {i + 1} not sent: {exc}")
            if i < EXIT_ZERO_REPEATS - 1:
                time.sleep(EXIT_ZERO_GAP_S)
    print(f"[UDP] exit: {EXIT_ZERO} sent {sent} times to {server[0]}:{server[1]}")
    return sent
```

</details>

<a id="udp_live_p3.note_relay"></a>

#### `note_relay()`

The relay's own description: logged with the run, and checked against --pose-source.

```python
note_relay(relay, handler, pose_source) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `relay` | `Dict` | the relay's description |
| `handler` | `FrameHandler` | the frame handler of the run |
| `pose_source` | `Optional[str]` | `map`, `odom` or None (not checked) |

**Raises** `SystemExit`

**How it works**

Called when the relay's `#RELAY` line arrives. A relay with another pose source than `--pose-source` ends
the run before a frame is decided. The map relay read without `--pose-source` gives a warning, in the terminal and on the panel for the
whole run: the heading then comes from `/map_odom`. Nothing is refused, so the July use of `--server-port` stays as it was.

**Used by** `p3_stop_tests.correction_tests`, `main`

<sub>Source: [`field_deployment/DYNAMIC/udp_live_p3.py`](../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1755), lines 1755–1765</sub>

```python
def note_relay(relay: Dict, handler: FrameHandler, pose_source: Optional[str]) -> None:
    """The relay's own description: logged with the run, and checked against --pose-source."""
    if pose_source and relay.get("pose_source") != pose_source:
        raise SystemExit(f"[UDP] the relay on this port sends {relay.get('pose_topic')}, not the {pose_source} pose "
                         "source: run ended; start that relay with the right --pose-source")
    handler.config["relay"] = relay
    handler.stamps_are_local = relay.get("stamp") == "receive"
    if not pose_source and relay.get("pose_source") == "map" and not handler.warning:
        handler.warning = "heading from /map_odom, not from the odometry: this is the map relay; give --pose-source map"
        print(f"\a[UDP] *** WARNING: {handler.warning} ***")
    print(f"[UDP] relay: pose topic {relay.get('pose_topic')}, commands to {relay.get('vessel') or 'nobody (dropped)'}")
```

1. The case as a word is `--scenario`; a misspelt one is refused with the names. CONFIG then fills in what the command line leaves
   open (`by_hand`), the run gets its name, and all settings are printed. Option checks: the panel video is on whenever the window is open (`--no-record-video` turns
   it off); `--record-video` with `--headless` is an error, and so are `--headless` without `--start-now`, `--heading walls` or `--correct-heading` with
   `--origin map`, `--pose-source` together with `--server-ip` or `--server-port`, and
   `--pose-source odom` with `--origin map`.
2. The port is tried before the set-up, which takes several seconds, so a port held by another
   program is known at once. Then the set-up, the warm-up, the socket, and the first `START`.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1768"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1768–1828 (61 lines)</summary>

```python
def main(by_hand: bool = False) -> int:
    """`by_hand`: started as a program, so CONFIG fills in what the command line leaves open."""
    stop_on_signals()
    ap = build_parser()
    args, given = ap.parse_args(), options_given(build_parser())
    if args.case_name:
        if given & set(GEOMETRY):
            ap.error(f"the case {args.case_name} and a second one, or another geometry, on the command line: give one")
        args.scenario = args.case_name
        given.add("scenario")
    if args.scenario:
        names, kind = ftc.TestCase().names(), setups.which(args.scenario)
        if kind is None or kind == "field" and args.scenario.strip() not in names:
            ap.error(f"no case {args.scenario!r}: one of {', '.join(names)}, or a test set v4 ID")
    if by_hand and not args.start_now:
        apply_config(args, given)
    if args.pose_source:
        if args.server_ip is not None or args.server_port is not None:
            ap.error("give --pose-source, or --server-ip and --server-port, not both")
        args.server_port = RELAY_PORTS[args.pose_source]
    args.server_ip = args.server_ip or "127.0.0.1"
    args.server_port = 5050 if args.server_port is None else args.server_port
    if args.record_video and args.headless:
        ap.error("--record-video records the window, which --headless turns off")
    if args.headless and not args.start_now:
        ap.error("--headless has no window, so no SPACE to start with: add --start-now (bench only)")
    if args.origin == "map" and (args.heading == "walls" or args.correct_heading):
        ap.error("--origin map takes the frame's rotation from --map-rotation: it needs --heading received, without --correct-heading")
    if args.origin == "map" and args.pose_source == "odom":
        ap.error("--origin map needs the map pose source: the odometry's zero is wherever it was last reset")
    if target_hull_problem(args):
        ap.error(target_hull_problem(args))
    if args.record_video is None:                # the default: record whenever there is a window
        args.record_video = not args.headless
    if args.record_video and args.video_fps <= 0:
        ap.error("--video-fps must be positive")
    if by_hand and not args.start_now and not args.run_id:
        args.run_id = next_run_id(args)
    say_settings(args, given)
    try:
        bind_udp(args.bind_ip, args.local_port).close()     # known before the long start-up, not after it
    except OSError as exc:
        raise SystemExit(f"[UDP] cannot listen on {args.bind_ip}:{args.local_port} ({exc}): "
                         "another program holds the port; close it or give --local-port")
    handler, run_dir, geometry = setup(args)
    handler.settings, handler.config["from_command_line"] = settings_lines(args), sorted(given - {"case_name"})
    print(f"[P3] run {handler.run_id}: {geometry}, safety={args.safety}, send={'no' if args.no_send else 'yes'}")
    if args.safety == "active":
        print("[P3] WARNING: E1 is in the command path; its stop commands full astern.")
    if args.start_now and not args.no_send:
        print("[P3] WARNING: --start-now: the policy drives from the first LiDAR frame. Bench only.")
    with contextlib.redirect_stdout(io.StringIO()):
        warm_up(handler)

    sock = bind_udp(args.bind_ip, args.local_port)
    if handler.target_hull is not None:             # five times the scans may wait while a decision is made
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    server = (args.server_ip, args.server_port)
    link = Server(sock, *server)
    link.greet(time.perf_counter())
    print(f"[UDP] START sent to {server[0]}:{server[1]}; listening on {args.bind_ip}:{args.local_port}")
```

</details>

3. `send` sends a message, or does nothing in no-send mode. A failed send is counted and does not end
   the bridge.
4. The decoder (the layout of `--pose-map`, 720 beams) and the pose sync are created, then the
   window and its recorder (on by default). If the video cannot be opened, the run goes on without it.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1830"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1830–1859 (30 lines)</summary>

```python
def send(message: str) -> bool:
    if args.no_send:
        return False
    try:
        sock.sendto(message.encode(), server)
    except OSError as exc:                      # a network drop must not end the bridge
        stats["send_errors"] += 1
        if stats["send_errors"] == 1:
            print(f"[UDP] a command could not be sent ({exc}); still trying")
        return False
    watchdog.sent(time.perf_counter())
    return True

decoder = BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map=args.pose_map)
pose_sync = PoseSync(decoder, enabled=not args.no_pose_sync, wait_s=args.pose_wait_s)
display = None if args.headless else Display(f"Paper 3 bridge [{handler.run_id}] safety={args.safety}"
                                             + (f" pose={args.pose_source}" if args.pose_source else ""))
stats = {"lines": 0, "backlog_frames": 0, "backlog_max": 0, "send_errors": 0}
watchdog = Watchdog(handler, args.watchdog_s)
key = StartKey(handler, link, pose_sync, watchdog, send, pose_source=args.pose_source, sending=not args.no_send,
               waiting=not args.start_now)
if display is not None and args.record_video:
    out_video = args.out_video or os.path.join(run_dir, "display.mp4")
    try:
        display.recorder = VideoRecorder(out_video, args.video_fps, display.screen.get_size())
        print(f"[VIDEO] recording the panel to {os.path.abspath(out_video)} at {args.video_fps:g} fps")
    except Exception as exc:                 # the run goes on without a video
        stats["video"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"[VIDEO] not recording: {type(exc).__name__}: {exc}")
last_line: Optional[float] = None
```

</details>

5. **The loop.** `keys` reads the window's keys. It is called once per pass, and again by the frame handler
   before a command goes out.
   1. The keys, then the zero commands while waiting for the start.
   2. `START` is repeated until something arrives, with a hint at what may be missing.
   3. **Drain the socket:** every datagram waiting is read (the first wait is 20 ms, then none). Those of
      another sender are dropped, the others passed through `take`. Frames released by the pose sync are collected.
   4. **Act on every released frame, in order**, once the policy has started. After the first decision (which loads the map) a
      backlog can build up. It is caught up, never dropped, because the tracker and the
      observation assume one scan per decision interval. The backlog size is counted.
   5. The watchdog is checked, then the shadow summaries are collected.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1859"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1859–1927 (69 lines)</summary>

```python
last_line: Optional[float] = None

def keys() -> None:
    for ev in display.events():
        if ev == "quit":
            handler.ending = True
        elif ev == "space":
            key.press(time.perf_counter())
        elif ev in ("stop", "release") and key.waiting:
            key.say("E and R act once the policy has started; the commands are zero")
        elif ev == "stop":
            handler.request = "manual (E key)"
            print("[E-STOP] requested: full astern at the next frame")
        elif ev == "release":
            handler.release = True

if display is not None:
    handler.poll_keys = keys
try:
    while not handler.ending:
        if display is not None:
            keys()
        key.tick(time.perf_counter())
        # Drain every waiting datagram, then act on every frame released, in order: a
        # backlog (the first decision loads the map) is caught up, never dropped, because
        # the tracker and the observation assume each decision interval's scan.
        released_frames = []
        if link.greet(time.perf_counter()) and not link.heard:
            print(f"[UDP] nothing from {server[0]}:{server[1]} yet, START sent again ({link.hellos}): is "
                  + (f"the relay with --pose-source {args.pose_source} running?" if args.pose_source
                     else "the vessel's program running, and the address right?"))
        sock.settimeout(0.02)
        while True:
            try:
                msg, sender = sock.recvfrom(65535)
            except (socket.timeout, BlockingIOError):
                break
            except ConnectionResetError:          # Windows: an earlier datagram found no listener
                continue
            sock.settimeout(0.0)                  # also after an ignored one: the watchdog must get its turn
            known = link.relay
            if not link.accepts(msg, sender):
                continue
            if link.relay is not known:
                note_relay(link.relay, handler, args.pose_source)
            now = time.perf_counter()
            line = msg.decode("utf-8", errors="replace").rstrip("\r\n")
            stats["lines"] += 1
            last_line = now
            released = handler.take(line, now, pose_sync)
            if released is not None:
                released_frames.append((released, now, pose_sync.last_fresh, pose_sync.last_pose_age_s,
                                        pose_sync.last_wait_s))
        if len(released_frames) > 1:
            stats["backlog_frames"] += len(released_frames) - 1
            stats["backlog_max"] = max(stats["backlog_max"], len(released_frames))
        for frame, t_release, fresh, age, wait in released_frames:
            if handler.ending:
                break
            if not key.look(frame, fresh, t_release):
                continue
            if handler.handle(frame, fresh=fresh, pose_age_s=age, pose_wait_s=wait, t_release=t_release,
                              send=send) is not None:
                watchdog.decided(time.perf_counter())
        watchdog.check(time.perf_counter(), send)
        if handler.target_hull is not None and not key.waiting:     # now, so that the next command need not wait for it
            handler.look_between(math.inf if pose_sync._pending is None else pose_sync._pending.t_sec)
        if handler.shadow is not None:
            handler.shadow.poll()
```

</details>

6. The window is redrawn, with the checks before the start and the banner of section 7.7 or 7.8.
   7. Bench limits (`--max-frames`, `--idle-exit-s`) can end the loop.
6. **Ending** (Ctrl+C, Esc, a closed terminal, a limit or an error): the zero command goes out three times (not in
   no-send mode), then the socket is closed, the video finished, the summary written and the
   window closed. The folder of a run that never started is renamed, so its identifier stays free.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/udp_live_p3.py#L1930"><code>field_deployment/DYNAMIC/udp_live_p3.py</code></a>, lines 1930–1964 (35 lines)</summary>

```python
            banner = key.banner() or panel_banner(handler, None if last_line is None else now - last_line)
            display.draw(status_lines(handler, run_id=handler.run_id, geometry=geometry, safety=args.safety,
                                      send=not args.no_send, stats=stats, pose_sync=pose_sync) + key.lines(now),
                         handler.map_env if key.waiting else handler.bridge.env if handler.frames else None,
                         handler.trail, banner, key.waiting, key.preview(),
                         shapes(handler.target_hull.report) if handler.target_hull is not None else ())
        if args.max_frames and handler.frames >= args.max_frames:
            handler.ending = True
        if args.idle_exit_s and last_line is not None and time.perf_counter() - last_line > args.idle_exit_s:
            handler.ending = True
except KeyboardInterrupt:
    pass
finally:
    # Leave the vessel on rudder 0 and zero propulsion, not on the last command: the vessel
    # holds a command until the next one arrives (as far as known before the lab test C3).
    stats["exit_zero_sent"] = send_zero_on_exit(sock, server, enabled=not args.no_send)
    sock.close()
    stats["datagrams_ignored"] = link.ignored
    stats["relay"] = link.relay
    if display is not None and display.recorder is not None:
        stats["video"] = display.recorder.close()
        display.recorder = None
        print(f"[VIDEO] saved {stats['video']['path']}: {stats['video']['frames']} frames "
              f"({stats['video']['video_s']} s at {stats['video']['fps']:g} fps), "
              f"{stats['video']['dropped']} dropped")
    summary = finish(handler, run_dir, args=args, geometry=geometry, stats=stats, pose_sync=pose_sync)
    if display is not None:
        display.close()
    if key.waiting:                             # ended before SPACE: the run identifier stays free
        try:
            run_dir = shutil.move(run_dir, f"{run_dir}-not-started-{time.strftime('%H%M%S')}")
        except OSError as exc:
            print(f"[P3] the folder of this run could not be renamed ({exc}): give the next one another --run-id")
    print(f"[P3] {summary['decisions']} decisions logged to {run_dir}; shadow: {summary['shadow']}")
return 0
```

</details>

---

## 8. Output files

All under `p3_runs/<run-id>/`:

| File | Content |
| --- | --- |
| `decisions.jsonl` | a header line (model, safety configuration, constants, geometry, code hashes), then one line per decision: sensor input, observation, action, command, perception, timings, latch state; a line of type `stop`, `pause` or `continue` where one happened |
| `shadow.jsonl` | a header, then one line per shadow decision of the safety layer |
| `telemetry.log` | `#P3CONFIG`, then every received line as received, with a `#P3` summary line after each decision, and `#P3START`, `#P3PAUSE` and `#P3CONTINUE` lines |
| `summary.json` | totals for the run |
| `display.mp4` | the operator panel as shown, whenever the window is open (`--no-record-video` turns it off) |

`.jsonl` ("JSON lines") files hold one JSON object per line, so they can be read line by line and
survive an interrupted run.

## 9. Glossary

| Term | Meaning |
| --- | --- |
| Decision interval | 0.5 s (`UPDATE_RATE`), the simulator's step and the policy's control period |
| Executed action | the action that was actually carried out (after overrides), mapped back to [−1, 1]; part of the next observation |
| Shadow mode | the safety layer decides and is logged but never acts (decision D-4) |
| Active mode | the safety layer sits between the policy and the command |
| E1 | the safety layer configuration evaluated for Paper 3 (`safety_v21.SafetyFilterV21EC`, 2.5 s window) |
| Pose sync | pairing each LiDAR frame with the pose line of the same cycle |
| Stale pose | a frame whose own pose line never arrived; the previous pose is used |
| Stopping profile | the time and distance of a simulated stop from a given surge |
| Latch | a state machine that, once triggered, stays in its state until its own exit conditions hold |

---

## Index

Every class and function explained above, by file.

**`field_deployment/DYNAMIC/p3_bridge.py`**

| Name | Purpose |
| --- | --- |
| [`class SensorFrame`](#p3_bridge.SensorFrame) | One decision's sensor input, in the simulator's frame and units. |
| [`class _Draw`](#p3_bridge._Draw) | Stands in for the staleness stream: staleness is supplied, never drawn. |
| [`LiveEnv.__init__()`](#p3_bridge.LiveEnv.__init__) | The simulator's environment, fed with measurements. |
| [`LiveEnv._supplied_scan()`](#p3_bridge.LiveEnv._supplied_scan) | The raycast's place: the measured scan through the simulator's sensor model (the 1 m dead zone and the aft mask; dropout is off), then pooled. |
| [`LiveEnv._sample_ego()`](#p3_bridge.LiveEnv._sample_ego) | The measured own motion, without added noise. |
| [`LiveEnv._load_generated()`](#p3_bridge.LiveEnv._load_generated) | Load the map and path, without simulated targets. |
| [`LiveEnv._perceive()`](#p3_bridge.LiveEnv._perceive) | Put the frame's pose and motion in place, then run the simulator's perception. |
| [`LiveEnv.begin()`](#p3_bridge.LiveEnv.begin) | Load the scenario's map and path and perceive the first frame (the reset observation). |
| [`LiveEnv.observe()`](#p3_bridge.LiveEnv.observe) | Perceive the next frame; `executed_action` is the command issued since the last one. |
| [`class _TabledProfile`](#p3_bridge._TabledProfile) | `stopping._profile` with precomputed results; keys outside the table go to the function. |
| [`_native_profile()`](#p3_bridge._native_profile) | The function that computes a stopping profile, behind the table. |
| [`build_stopping_table()`](#p3_bridge.build_stopping_table) | Compute the stopping profiles for all speeds and save them. |
| [`use_stopping_table()`](#p3_bridge.use_stopping_table) | Serve `stopping._profile` from the table; spot-check some entries against the function. |
| [`field_scenario()`](#p3_bridge.field_scenario) | A basin leg from start to goal, as the simulator builds one (`corridor.build_basin`). |
| [`layout_scenario()`](#p3_bridge.layout_scenario) | Paper 2's basin layouts L1-L3 (`paper2_set.LAYOUTS`), the field trials' layouts. |
| [`load_test_case()`](#p3_bridge.load_test_case) | A test set v4 scenario and its episode seed, checked against the set's definition. |
| [`geometry_record()`](#p3_bridge.geometry_record) | The map, path and panels, for the run's log. |
| [`class PoseTransform`](#p3_bridge.PoseTransform) | Localisation frame -> map frame: rotate clockwise by `rotation_deg` about the origin, then translate by (dx, dy). |
| [`PoseTransform.turned()`](#p3_bridge.PoseTransform.turned) | With another rotation, about the vessel: `telemetry_xy` stays where it is on the map. |
| [`frame_to_sensor()`](#p3_bridge.frame_to_sensor) | A decoded `log_parser.BluefinFrame` in the simulator's frame and conventions. |
| [`missed_cycles()`](#p3_bridge.missed_cycles) | Number of decision intervals skipped between two frames. |
| [`sha256_file()`](#p3_bridge.sha256_file) | The SHA-256 hash of a file. |
| [`class Policy`](#p3_bridge.Policy) | The deployed checkpoint, refused unless it is the one Paper 3 reports. |
| [`check_formulation()`](#p3_bridge.check_formulation) | The run record against the constants the bridge runs with. |
| [`class Command`](#p3_bridge.Command) | One command to the vessel. |
| [`resolve_command()`](#p3_bridge.resolve_command) | `ASVLidarEnv.step` from the (filtered) action to the issued command, without physics. |
| [`class SafetyDecision`](#p3_bridge.SafetyDecision) | One decision of the safety layer. |
| [`SafetyLayer.__init__()`](#p3_bridge.SafetyLayer.__init__) | Create the layer in its E1 configuration. |
| [`SafetyLayer.decide()`](#p3_bridge.SafetyLayer.decide) | One decision on the environment's current perception (as `env.step` calls it). |
| [`SafetyLayer.issued()`](#p3_bridge.SafetyLayer.issued) | The command that went out after this decision (`env.step`'s issued-command call). |
| [`class Decision`](#p3_bridge.Decision) | Everything about one decision. |
| [`class Bridge`](#p3_bridge.Bridge) | Perception, policy and command for each sensor frame. |
| [`class ShadowRunner`](#p3_bridge.ShadowRunner) | E1 in shadow from decision inputs: its own `LiveEnv`, fed the bridge's frames. |
| [`shadow_inline()`](#p3_bridge.shadow_inline) | The shadow layer's decision on the environment's current perception, then the issued command it is told about (the order of `env.step`). |
| [`shadow_worker()`](#p3_bridge.shadow_worker) | Worker process: the shadow layer off the control path, one record per decision. |
| [`shadow_item()`](#p3_bridge.shadow_item) | What the shadow worker needs from one bridge decision (and the observation to check). |
| [`jsonable()`](#p3_bridge.jsonable) | JSON-ready copy: arrays to lists, non-finite floats to strings, dataclasses to dicts. |
| [`without_keys()`](#p3_bridge.without_keys) | A copy of a nested dictionary without some keys. |
| [`obs_equal()`](#p3_bridge.obs_equal) | Are two observations exactly equal? |
| [`obs_record()`](#p3_bridge.obs_record) | An observation as plain lists. |
| [`track_record()`](#p3_bridge.track_record) | One track as plain values. |
| [`perception_record()`](#p3_bridge.perception_record) | The tracker's tracks and the encounter contexts of this decision (truth fields are empty in the field and left out). |
| [`safety_record()`](#p3_bridge.safety_record) | A decision of the safety layer as plain values. |
| [`decision_record()`](#p3_bridge.decision_record) | A decision as one line of `decisions.jsonl`. |
| [`logged_sensor()`](#p3_bridge.logged_sensor) | The sensor frame of a logged decision, with the target's hull and the static squares, if drawn. |
| [`source_hashes()`](#p3_bridge.source_hashes) | The SHA-256 hash of every source file the bridge uses. |
| [`git_head()`](#p3_bridge.git_head) | The commit of the repository, or `unknown`. |
| [`constants_record()`](#p3_bridge.constants_record) | The constants that define the observation and the commands. |
| [`run_header()`](#p3_bridge.run_header) | The first line of a run's log. |

**`field_deployment/DYNAMIC/p3_link.py`**

| Name | Purpose |
| --- | --- |
| [`class PoseSync`](#p3_link.PoseSync) | Pair each LiDAR frame with its own pose line before the policy sees it. |
| [`apply_emergency_stop()`](#p3_link.apply_emergency_stop) | Advance the operator's stop by one frame, and give the propulsion it asks for. |

**`field_deployment/DYNAMIC/field_common.py`**

| Name | Purpose |
| --- | --- |
| [`stop_on_signals()`](#field_common.stop_on_signals) | End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C. |
| [`uninterrupted()`](#field_common.uninterrupted) | Ctrl+C, a closed terminal and `kill` are ignored inside: for the zero commands of an exit. |
| [`options_given()`](#field_common.options_given) | The names of the options that stand in the command. |
| [`relay_link()`](#field_common.relay_link) | Point a tool at a relay on this computer, unless the command names a server. |
| [`bind_udp()`](#field_common.bind_udp) | A UDP socket that owns its port: a second program on it gets an OSError. |
| [`Server.__init__()`](#field_common.Server.__init__) | The tool's side of the link: whom it listens to. |
| [`Server.accepts()`](#field_common.Server.accepts) | Whether a datagram comes from this server. |
| [`Server.greet()`](#field_common.Server.greet) | Send the handshake or the sign of life when it is due. |

**`static_dynamic_obstacles/src/emergency_stop.py`**

| Name | Purpose |
| --- | --- |
| [`class StopEvent`](#emergency_stop.StopEvent) | One completed or in-progress stop, for metrics and the panel. |
| [`class EmergencyStop`](#emergency_stop.EmergencyStop) | The operator's stop: full astern until the vessel has stopped, then a hold until it may end. |
| [`s2_to_rpm()`](#emergency_stop.s2_to_rpm) | Propulsion command S2 [%] on the simulator's RPM scale: -100 is -24. |
| [`rpm_to_s2()`](#emergency_stop.rpm_to_s2) | The simulator's rpm-units as the vessel's S2 [%]. |
| [`stop_required()`](#emergency_stop.stop_required) | The reason why the vessel must stop now, or None. |
| [`danger_passed()`](#emergency_stop.danger_passed) | True when no active encounter is still close and closing. |

**`field_deployment/DYNAMIC/udp_live_p3.py`**

| Name | Purpose |
| --- | --- |
| [`not_decodable()`](#udp_live_p3.not_decodable) | Why a line the decoder would read as a LiDAR scan must not reach it, or None. |
| [`scenario_from_args()`](#udp_live_p3.scenario_from_args) | The scenario the command line names. |
| [`test_case_scenario()`](#udp_live_p3.test_case_scenario) | The July bridge's start, goal and panels (`field_deployment/STATIC/test_run.py`). |
| [`goal_reached()`](#udp_live_p3.goal_reached) | `ASVLidarEnv._reached_goal` on the current estimated pose, without changing the environment (the bridge never steps it, so its own path errors and goal distance are not kept up). |
| [`path_heading()`](#udp_live_p3.path_heading) | The path's heading at the own ship's start, deg clockwise from +y (the bridge's convention). |
| [`path_start()`](#udp_live_p3.path_start) | Where `ASVLidarEnv._load_generated` starts the path (the own ship's start). |
| [`make_latch()`](#udp_live_p3.make_latch) | The operator's stop latch with the options of the command line. |
| [`class InlineShadow`](#udp_live_p3.InlineShadow) | The shadow layer in this process, on the bridge's own environment. |
| [`class WorkerShadow`](#udp_live_p3.WorkerShadow) | The shadow layer in a worker process (`p3_bridge.shadow_worker`). |
| [`class EgoWindow`](#udp_live_p3.EgoWindow) | Ego motion (surge, sway, yaw rate) from the pose lines over about one decision interval. |
| [`class MapPosition`](#udp_live_p3.MapPosition) | --pose-source map: x and y from /map_odom, the heading from /odometry/filtered (2026-12-27). |
| [`MapPosition.line()`](#udp_live_p3.MapPosition.line) | The line for the decoder: a pose line rewritten, or empty where it cannot be used. |
| [`MapPosition.fix()`](#udp_live_p3.MapPosition.fix) | Keep the present angle between the two frames for the rest of the run. |
| [`MapPosition.unsteady()`](#udp_live_p3.MapPosition.unsteady) | Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start. |
| [`FrameHandler.__init__()`](#udp_live_p3.FrameHandler.__init__) | Set up one run: logs, counters and stops. |
| [`FrameHandler.note_line()`](#udp_live_p3.FrameHandler.note_line) | Log a received line as received. |
| [`FrameHandler.take()`](#udp_live_p3.FrameHandler.take) | One received line (socket or log): logged, then decoded if it can be. |
| [`FrameHandler._keep_between()`](#udp_live_p3.FrameHandler._keep_between) | A scan between two decisions, with the last pose if that is as near as a decision's must be; dropped otherwise. |
| [`FrameHandler.look_between()`](#udp_live_p3.FrameHandler.look_between) | The scans between two decisions, up to this time, to the hull and the squares. |
| [`FrameHandler.handle()`](#udp_live_p3.FrameHandler.handle) | Make one decision and send its command. |
| [`FrameHandler.anchor()`](#udp_live_p3.FrameHandler.anchor) | --origin start: this telemetry pose becomes the path's start. |
| [`FrameHandler._follow_walls()`](#udp_live_p3.FrameHandler._follow_walls) | --correct-heading, once per decision. |
| [`FrameHandler._sensor()`](#udp_live_p3.FrameHandler._sensor) | The frame on the map. |
| [`FrameHandler.correction_deg()`](#udp_live_p3.FrameHandler.correction_deg) | What --correct-heading adds to the received heading now, deg clockwise (--map-rotation is not part of it). |
| [`FrameHandler._issue()`](#udp_live_p3.FrameHandler._issue) | The command that goes out: the pause and the end of the layer's braking replace it by zeros. |
| [`FrameHandler._layer_may_brake()`](#udp_live_p3.FrameHandler._layer_may_brake) | After the goal or the path's end, but never on a pose that is no longer measured. |
| [`FrameHandler.note_event()`](#udp_live_p3.FrameHandler.note_event) | A key press that changed the run: in `decisions.jsonl` and in `telemetry.log`. |
| [`zero_command()`](#udp_live_p3.zero_command) | Rudder centred, propulsion off, as a command the next observation carries. |
| [`class VideoRecorder`](#udp_live_p3.VideoRecorder) | The operator panel to MP4 (OpenCV, mp4v), as the July bridge's --record-video. |
| [`class Display`](#udp_live_p3.Display) | A plain operator panel: map, scan, tracks, command, stop and shadow state. |
| [`status_lines()`](#udp_live_p3.status_lines) | The text of the operator's panel. |
| [`FrameHandler.stop()`](#udp_live_p3.FrameHandler.stop) | Zero rudder and propulsion for the rest of the run. |
| [`past_path_end()`](#udp_live_p3.past_path_end) | The vessel is beyond the end of the path, at any cross-track distance. |
| [`panel_banner()`](#udp_live_p3.panel_banner) | The banner to show: an automatic stop first (the operator has to act on it), then the latch. |
| [`seconds_since()`](#udp_live_p3.seconds_since) | Seconds from a line's time stamp (HH:MM:SS.ffffff, this computer's clock) to now. |
| [`class Watchdog`](#udp_live_p3.Watchdog) | The live loop's check between frames, when the frame handler is not running. |
| [`class StartKey`](#udp_live_p3.StartKey) | SPACE in the window: start, pause, continue (FR-14, B-7; 2026-12-27). |
| [`warm_up()`](#udp_live_p3.warm_up) | Three decisions of a bridge of its own on an empty scan, so that the first real one is not slow. |
| [`build_parser()`](#udp_live_p3.build_parser) | The command-line options. |
| [`config_table()`](#udp_live_p3.config_table) | What each name in CONFIG stands for. |
| [`read_config()`](#udp_live_p3.read_config) | Read CONFIG and check every value. |
| [`apply_config()`](#udp_live_p3.apply_config) | Fill in the options that the command line leaves open with the values of CONFIG. |
| [`geometry_name()`](#udp_live_p3.geometry_name) | The case in the run's name: hard_3, L1, open (a leg by --start and --goal), july-1. |
| [`next_run_id()`](#udp_live_p3.next_run_id) | Name a run after its case and the next number in the output folder. |
| [`settings_table()`](#udp_live_p3.settings_table) | The settings in use: (what, value, options it depends on). |
| [`say_settings()`](#udp_live_p3.say_settings) | Print all settings in use, those of the command line marked. |
| [`settings_lines()`](#udp_live_p3.settings_lines) | The settings that decide a run, for the panel until the start. |
| [`target_hull_problem()`](#udp_live_p3.target_hull_problem) | Why --target-hull cannot be used with these arguments; empty when it can. |
| [`setup()`](#udp_live_p3.setup) | Everything but the socket and the window. |
| [`finish()`](#udp_live_p3.finish) | Close the logs and write `summary.json`. |
| [`send_zero_on_exit()`](#udp_live_p3.send_zero_on_exit) | Rudder centred and zero propulsion, three times; returns how many went out. |
| [`note_relay()`](#udp_live_p3.note_relay) | The relay's own description: logged with the run, and checked against --pose-source. |

**`field_deployment/DYNAMIC/pool_walls.py`**

| Name | Purpose |
| --- | --- |
| [`wrap()`](#pool_walls.wrap) | The angle nearest zero, deg. |
| [`renamed()`](#pool_walls.renamed) | The same walls, named from a direction that many quarter turns anticlockwise. |
| [`scan_walls()`](#pool_walls.scan_walls) | (heading against the walls, deg in [-45, 45); distance to each wall found, m), from ranges clockwise with beam 0 dead ahead. |
| [`class WallHeading`](#pool_walls.WallHeading) | The rotation from the pose's frame to the pool, from the scans of the last `SPAN_S`. |
| [`WallHeading.add()`](#pool_walls.WallHeading.add) | Measure one scan against the walls, and drop those older than `SPAN_S`. |
| [`WallHeading.scatter()`](#pool_walls.WallHeading.scatter) | How far the measured rotations lie apart. |
| [`class WallCorrection`](#pool_walls.WallCorrection) | The rotation from the pose's frame to the pool during the run: the median over the scans of the last decisions. |
| [`WallCorrection.add()`](#pool_walls.WallCorrection.add) | The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one. |

**`field_deployment/DYNAMIC/target_hull.py`**

| Name | Purpose |
| --- | --- |
| [`class TargetHull`](#target_hull.TargetHull) | The hull of one field case's target, and the squares of its static obstacles. |
| [`TargetHull.look()`](#target_hull.TargetHull.look) | One scan, in the order of time: where the pillars are. |
| [`TargetHull.draw()`](#target_hull.TargetHull.draw) | The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw. |
| [`TargetHull.pillars()`](#target_hull.TargetHull.pillars) | The middle of every group of returns that could be a pillar of this side; `points` in the scan's order. |
| [`TargetHull._look()`](#target_hull.TargetHull._look) | The pillars of one scan to the tracks, then the choice of the target. |
| [`class Track`](#target_hull.Track) | The sightings of one pillar-sized object. |
| [`Track.moves_along()`](#target_hull.Track.moves_along) | It goes on in the direction `ahead`, about as fast as the case says, and in more than one step, which a jump of the pose would show too. |
| [`class Still`](#target_hull.Still) | The places that hold something static: the layout's panels, and all that has given returns for `STILL_S`. |
| [`class Square`](#target_hull.Square) | One static obstacle: a pillar near its layout mark, from its first finding to the end of the run. |
| [`Square.look()`](#target_hull.Square.look) | The pillars of one scan, without the target. |
| [`shapes()`](#target_hull.shapes) | [("hull" or "square", its corners on the map)] as drawn into one scan; `report` as in the log (`target_hull`). |
| [`TargetHull._turn()`](#target_hull.TargetHull._turn) | The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump. |
| [`TargetHull.say()`](#target_hull.TargetHull.say) | For the operator's panel. |
