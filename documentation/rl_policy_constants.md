<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_constants.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: constants, the frozen baseline and the propulsion stage

Code reference for the files that fix every number of the Paper 3 formulation:

- `static_dynamic_obstacles/src/constants.py`: every constant, in one file;
- `static_dynamic_obstacles/src/baseline_config.py`: freezes the formulation and checks code and
  runs against it;
- `static_dynamic_obstacles/src/curriculum.py`: sets the propulsion stage.

The other `rl_policy_*.md` documents describe the modules that consume these values.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Hold every value of the formulation in one place, and stop a run whose code differs from it. |
| **Input** | `configs/baseline_v3.json`, the frozen configuration |
| **Output** | constants that every other module imports |
| **Run** | `python src/baseline_config.py --check` (from `static_dynamic_obstacles/`) |
| **Read first** | nothing; this is the first document |
| **Read next** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) |

## Contents

- [1. Purpose and conventions](#1-purpose-and-conventions)
- [2. `constants.py`, section by section](#2-constantspy-section-by-section)
- [3. `curriculum.py`: the propulsion stage](#3-curriculumpy-the-propulsion-stage)
- [4. `baseline_config.py`: the frozen formulation](#4-baseline_configpy-the-frozen-formulation)
- [5. Glossary](#5-glossary)
- [Index](#index)

---

## 1. Purpose and conventions

`constants.py` is the **single source of truth** for the formulation. No other module may contain a
"magic number": a value used anywhere in perception, reward, scenario generation or evaluation is
named here and imported. A value that is not yet final carries a `TODO(...)` marker naming the
planning document that owns it (`TODO(05)` for the vessel-model and sim-to-real work, and so on).

Two conventions run through the file:

- **Durations, not step counts.** The simulator decides at 2 Hz (0.5 s per step), but several
  specifications were written at 10 Hz. Every step count is therefore derived from a duration with
  `steps_for(seconds)`, and every per-step reward weight is scaled by `REWARD_DT_SCALE`. Each term
  keeps its per-second rate whatever the step length.
- **Derived, not written down.** Wherever a value follows from others (a speed scale from the
  cruise speed, a threshold from the ship domain), it is computed in the file. Changing the
  underlying value then updates everything that depends on it.

Units: metres, seconds, degrees, m/s, unless stated otherwise. Positive rudder turns to starboard.
Headings are degrees clockwise from +y.

The literature behind several values:

- Waltz & Okhrin (2023), *Neural Networks* 165:634–653: the collision risk index and the
  encounter-class thresholds;
- Chun et al.: the ship-domain proportions, compressed here for confined water;
- the planning documents of this project (01 perception, 02 reward and COLREGs, 03/04 scenarios,
  05 vessel model and sim-to-real), cited in the comments as "01 section 4" and so on.

---

## 2. `constants.py`, section by section

### 2.1 Vessel reference lengths

| Name | Value | Meaning |
| --- | --- | --- |
| `LOA` | 1.725 m | length overall, from `ship.py`; used for the collision hull and the LiDAR mount |
| `LBP` | 1.57 m | length between perpendiculars; the unit for ship-domain and risk scaling, as in the literature |
| `BREADTH` | 0.50 m | hull breadth; the unit in which channel widths are expressed (10 m = 20 B) |

The hull dynamics and the collision hull live in `ship.py` (`rl_policy_vessel_sensors.md`).

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L9), lines 9–19</sub>

```python
from __future__ import annotations

import numpy as np

from ship import (MAX_RUD_ANGLE, MAX_RUD_RATE_DPS,  # noqa: F401
                  VESSEL_LENGTH, VESSEL_WIDTH, steady_speed)

# --- 1. Vessel reference lengths -------------------------------------------------------------
LOA = float(VESSEL_LENGTH)  # length overall [m]; sets the collision hull and the LiDAR position
LBP = 1.57  # length between perpendiculars [m]; scales the ship domain and the collision risk
BREADTH = float(VESSEL_WIDTH)            # breadth [m]
```

### 2.2 Simulation rate and workspace

| Name | Value | Meaning |
| --- | --- | --- |
| `OBSERVATION_SCHEMA_VERSION` | `a25-v3-context` | the observation layout a checkpoint was trained against; a checkpoint with another schema cannot be loaded |
| `UPDATE_RATE` | 0.5 s | the decision period (2 Hz), equal to the vessel's measured LiDAR rate (median 0.500 s over 1,085 July frames) |
| `DESIGN_DT` | 0.1 s | the step length the specifications were written for |
| `PHYSICS_DT` | 0.1 s | collision is tested every 0.1 s inside a decision step; otherwise hulls could pass through each other between decisions (up to 1.3 m of closing per step) |

- `steps_for(seconds)` converts a duration into a whole number of decision steps, at least one.
- `discount(γ)` converts a discount factor chosen at 10 Hz to the same time horizon at 2 Hz:
  $\gamma_{2\,Hz} = \gamma_{10\,Hz}^{\,0.5/0.1}$. A γ of 0.99 per 0.1 s is a horizon of about 10 s.
  Kept at 0.99 per 0.5 s step, the horizon would grow to 50 s.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L21"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 21–40 (20 lines)</summary>

```python
# --- 2. Simulation and workspace -------------------------------------------------------------
OBSERVATION_SCHEMA_VERSION = "a25-v3-context"  # observation layout a policy was trained on
UPDATE_RATE = 0.5                        # decision period [s], as on the vessel (one LiDAR frame)

DESIGN_DT = 0.1                          # step the reward weights were designed for [s]


def steps_for(seconds: float) -> int:
    """Duration in seconds as a whole number of decision steps (at least one)."""
    return max(1, int(round(float(seconds) / UPDATE_RATE)))


def discount(gamma_at_design_rate: float) -> float:
    """Discount factor with the same time horizon at `UPDATE_RATE` as at `DESIGN_DT`."""
    return float(gamma_at_design_rate) ** (UPDATE_RATE / DESIGN_DT)


# Collisions are tested at this step, so that two hulls cannot pass through each other
# between decisions.
PHYSICS_DT = 0.1                         # [s]
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `MAX_EPISODE_STEPS` | 180 | the episode cap, 90 s. It is long enough that a lawful Rule 8(e) slowdown (0.2 m/s for 20 s or more) never turns into a time-out |
| `RENDER_FPS`, `RENDER_SCALE` | 2, 25 px/m | display only |
| `MAP_WIDTH`, `MAP_HEIGHT` | 10 m, 25 m | the workspace, equal to the basin, so every simulated geometry can be reproduced on the water |

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L42), lines 42–48</sub>

```python
# Long enough for a vessel that slows down for a give-way manoeuvre to still finish.
MAX_EPISODE_STEPS = steps_for(90.0)      # 90 s
RENDER_FPS = int(round(1.0 / UPDATE_RATE))  # real time
RENDER_SCALE = 25                        # pixels per metre

MAP_WIDTH = 10.0                         # basin size [m]
MAP_HEIGHT = 25.0
```

| Name | Value | Meaning |
| --- | --- | --- |
| `CORRIDOR_WIDTHS_M` | 10 … 3.5 m | the channel widths of the width study (Study 1), from 20 to 7 breadths |
| `HEAD_ON_WALL_CLEARANCE` | 0.65 m | clearance kept to each wall (`c_wall`); provisional, to be measured |
| `OVERTAKING_PRUDENCE` | 1.15 | a pass that only just fits is not attempted: the geometric width is enlarged by 15 % |

`predicted_thresholds()` computes, for each encounter class, the channel width below which the
COLREGs-compliant manoeuvre no longer fits. It is derived from the required separation
$d_{req} = 2\,d_{abeam}$ (two vessels abeam), the wall clearance and the breadth:

| Class | Width needed |
| --- | --- |
| crossing | $2(d_{req} + c_{wall} + B/2)$ |
| head-on, target on the centreline | $2 d_{req} + 2 c_{wall}$ (the own ship makes the whole separation) |
| head-on, compliant target | $d_{req} + 2 c_{wall}$ |
| overtaking | prudence × $(d_{req} + 2 c_{wall} + B)$ |

It is a function rather than a list because every input will move when the turning circle is
measured. `widths_in_breadths()` expresses the widths in hull breadths.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L50"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 50–76 (27 lines)</summary>

```python
CORRIDOR_WIDTHS_M = (10.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.5)  # channel widths of the width sweep [m]

def predicted_thresholds(d_abeam=None, c_wall=None, breadth=None) -> dict:
    """Channel width [m] below which each encounter leaves no room for the usual manoeuvre.

    `d_abeam` is the lateral ship-domain radius and `c_wall` the clearance to each wall.
    """
    d_abeam = DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    c_wall = HEAD_ON_WALL_CLEARANCE if c_wall is None else float(c_wall)
    b = BREADTH if breadth is None else float(breadth)
    d_req = 2.0 * d_abeam
    return {
        "crossing": 2.0 * (d_req + c_wall + 0.5 * b),
        "head_on_centreline_target": 2.0 * d_req + 2.0 * c_wall,
        "overtaking": OVERTAKING_PRUDENCE * (d_req + 2.0 * c_wall + b),
        "head_on_compliant_target": d_req + 2.0 * c_wall,
    }


def widths_in_breadths(widths=CORRIDOR_WIDTHS_M) -> tuple:
    """Channel widths in ship breadths."""
    return tuple(round(w / BREADTH, 2) for w in widths)


HEAD_ON_WALL_CLEARANCE = 0.65            # clearance to each wall in a head-on [m], provisional

OVERTAKING_PRUDENCE = 1.15               # margin on the overtaking width, provisional
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `PATH_MODE`, `CURVE_PROB` | straight, 0 | reference paths are straight |
| `LOOKAHEAD_FRACTION` | 0.25 | where along the path the look-ahead point sits |
| `CURVATURE_EPS` | 10⁻⁴ 1/m | curvature below this reads as straight; float32 path points leave about 2·10⁻⁵ of noise |
| `VERTICAL_PATH_PROB`, `START_Y`, `GOAL_Y_MARGIN`, `START_X_MARGIN_*` | | where legs start and end in the basin |
| `GOAL_RADIUS` | 0.5 m | reaching within this of the goal point counts |
| `GOAL_ALONG_DIST`, `GOAL_CTE_RADIUS` | 1.25 m, 1.60 m | or: within 1.25 m of the path's end along it and within 1.60 m across it |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L78"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 78–95 (18 lines)</summary>

```python
# Reference path
PATH_MODE = "straight"                   # "straight" | "curve" | "mixed"
CURVE_PROB = 0.0
LOOKAHEAD_FRACTION = 0.25

# Path points are float32, so a straight path shows about 2e-5 1/m of curvature noise.
CURVATURE_EPS = 1e-4                     # below this the path counts as straight [1/m]

VERTICAL_PATH_PROB = 0.70
START_Y = 2.0
GOAL_Y_MARGIN = 3.0
START_X_MARGIN_FRAC = 0.25
START_X_MARGIN_MIN = 2.0

# Goal acceptance region [m]
GOAL_RADIUS = 0.5
GOAL_ALONG_DIST = 1.25
GOAL_CTE_RADIUS = 1.60
```

</details>

### 2.3 Actuation, the emergency stop and plant randomisation

The action is `[rudder, throttle]`, both in [−1, 1].

| Name | Value | Meaning |
| --- | --- | --- |
| `CRUISE_RPM` | 6 rpm units | the cruise setting; 0.558 m/s on the identified hull |
| `FIXED_RPM` | False | the throttle action is live |
| `RPM_STAGES` | stages 1–4 | (delta, floor, ceiling) of the propulsion range per curriculum stage, scaled to cruise 6. **Stage 4 is 0 to 12**: from stopped to twice cruise. The deployed policy runs at stage 4 |
| `RPM_DELTA`, `RPM_FLOOR`, `RPM_CEIL` | stage 1 values | rebound at run time by `curriculum.apply_stage` |
| `REVERSE_AVAILABLE` | False | the action space is forward-only; astern exists only through the emergency stop |
| `RUDDER_COMMAND_LIMIT` | False | no rudder rate limiter. The identified model predicts unlimited commands at least as well, and the bridge must agree |

Propulsion command = cruise + delta × throttle, clipped to [floor, ceiling].

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L97"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 97–118 (22 lines)</summary>

```python
# --- 3. Actuation ----------------------------------------------------------------------------
# Action = [rudder, throttle], both in [-1, 1].
CRUISE_RPM = 6.0                         # RPM command at the operating speed of 0.56 m/s
FIXED_RPM = False

# Throttle authority: each stage gives (change around cruise, lowest, highest) RPM.  Only
# stage 4 reaches 0 RPM, which slowing down under Rule 8(e) needs.
RPM_STAGE = 1                            # first stage; stage 4 is the last
_RPM_STAGES_AT_12 = {                    # designed around 12 RPM, rescaled to CRUISE_RPM below
    1: (3.0, 9.0, 15.0),
    2: (4.0, 8.0, 16.0),
    3: (6.0, 6.0, 18.0),
    4: (12.0, 0.0, 24.0),
}
RPM_STAGES = {stage: tuple(v * CRUISE_RPM / 12.0 for v in vals)
              for stage, vals in _RPM_STAGES_AT_12.items()}
RPM_DELTA, RPM_FLOOR, RPM_CEIL = RPM_STAGES[RPM_STAGE]

REVERSE_AVAILABLE = False  # the policy never commands reverse; the emergency stop does

# --- Rudder command limiter ------------------------------------------------------------------
RUDDER_COMMAND_LIMIT = False  # slew limit on the rudder command; must agree with the bridge
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `EMERGENCY_STOP_ENABLED` | True | the stop latch (`emergency_stop.py`) exists in the environment |
| `ESTOP_TRIGGER` | `supervisor` | the latch fires automatically when a give-way encounter is in extremis and the compliant turn is inadmissible. It was briefly `manual` while the tracker produced phantom vessels |
| `ESTOP_STOP_SPEED` | 0.05 m/s | speed counted as stopped |
| `ESTOP_MIN_HOLD_S`, `ESTOP_MAX_HOLD_S` | 2 s, 10 s | the shortest hold before release, and the unconditional release |
| `ESTOP_MAX_BRAKE_S` | 8 s | full astern for at most this long |

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L120), lines 120–127</sub>

```python
# --- Emergency stop (Rule 8(e) "take all way off") -------------------------------------------
# Emergency stop: full astern until stopped, a short hold, then control returns to the policy.
EMERGENCY_STOP_ENABLED = True
ESTOP_TRIGGER = "supervisor"             # "supervisor" (the safety layer may stop) | "manual"
ESTOP_STOP_SPEED = 0.05                  # speed at which braking becomes holding [m/s], provisional
ESTOP_MIN_HOLD_S = 2.0                   # hold at least this long [s]
ESTOP_MAX_HOLD_S = 10.0                  # then return control regardless [s]
ESTOP_MAX_BRAKE_S = 8.0                  # longest full astern [s]
```

| Name | Value | Meaning |
| --- | --- | --- |
| `VESSEL_RANDOMISATION_SCALE` | 1.0 | each training episode's hull is a blend of two of the 28 bootstrap parameter vectors of the identification, at this spread; `None` gives the nominal hull |
| `DEPLOYED_DECISION_DT` | 0.5 s | the bridge's measured decision interval; asserted equal to `UPDATE_RATE` |
| `MEASURED_POSE_STALE_PROB` | 0.408 | the July bridge's share of frames computed with the previous pose (443 of 1,085) |
| `POSE_STALE_PROB` | 0 | the default, now that the bridge waits for each frame's pose (`PoseSync`) |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L129"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 129–141 (13 lines)</summary>

```python
# --- Plant randomisation and deployment timing (bluefin/REPORT.md section 9) -----------------
# Each training episode draws its hull from blends of the bootstrap parameter sets of the
# identified model; None keeps the nominal hull.  1.0 is the widest spread that gave only
# physical hulls.
VESSEL_RANDOMISATION_SCALE = 1.0

DEPLOYED_DECISION_DT = 0.5               # measured on the vessel [s]
assert abs(UPDATE_RATE - DEPLOYED_DECISION_DT) < 1e-9, "the simulator runs at the vessel's rate"

# Share of frames that repeat the previous pose.  The July bridge did this on 443 of 1,085
# frames; the current bridge waits for the pose of each frame.
MEASURED_POSE_STALE_PROB = 0.408         # the old bridge: 443 of 1,085 frames
POSE_STALE_PROB = 0.0
```

</details>

### 2.4 The reference speed `U_REF`

| Name | Value | Meaning |
| --- | --- | --- |
| `U_REF_LOG_MEDIAN` | 1.14 m/s | median speed over ground at 12 rpm units in 18 field logs, a check on the hull fit |
| `U_REF` | 0.558 m/s | **the** reference speed: the identified hull's steady speed at `CRUISE_RPM`. Every speed scale, time window and spawn geometry is derived from it |
| `U_CRUISE`, `U_NOM` | = `U_REF` | other names kept for readability |
| `GRAVITY` | 9.81 m/s² | |

- `froude(speed, length)` gives the Froude number $Fr = U / \sqrt{g L_{pp}}$, the scale-free speed
  (0.14 at cruise).
- `full_scale(λ)` gives the full-scale equivalents at geometric scale λ. Speeds and times scale
  with √λ, lengths with λ. At λ = 50 the Bluefin is a 78.5 m vessel in a 175–500 m fairway.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L143"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 143–174 (32 lines)</summary>

```python
# --- U_REF -----------------------------------------------------------------------------------
U_REF_LOG_MEDIAN = 1.14                  # median speed over ground at 12 RPM in the July logs [m/s]
U_REF = steady_speed(CRUISE_RPM)         # reference speed: steady speed at CRUISE_RPM [m/s]

U_CRUISE = U_REF

U_NOM = U_REF                            # nominal speed of the scenario generator

GRAVITY = 9.81


def froude(speed: float = None, length: float = None) -> float:
    """Froude number `U / sqrt(g * Lpp)`."""
    u = U_NOM if speed is None else float(speed)
    lbp = LBP if length is None else float(length)
    return float(u / np.sqrt(GRAVITY * lbp))


def full_scale(lam: float = 50.0, speed: float = None) -> dict:
    """Full-scale equivalents at the geometric scale `lam` (Froude scaling)."""
    u = U_NOM if speed is None else float(speed)
    root = float(np.sqrt(lam))
    return {
        "lambda": float(lam),
        "Lpp_m": LBP * lam,
        "speed_mps": u * root,
        "speed_kn": u * root * 1.94384,
        "froude": froude(u),
        "corridor_wide_m": 10.0 * lam,
        "corridor_narrow_m": 3.5 * lam,
        "horizon_s": MAX_EPISODE_STEPS * UPDATE_RATE * root,
    }
```

</details>

### 2.5 Raw LiDAR

| Name | Value | Meaning |
| --- | --- | --- |
| `LIDAR_BEAMS`, `LIDAR_SWATH` | 720, 360° | the sensor's beams over a full turn |
| `LIDAR_BEAM_RES_DEG` | 0.5° | angle between beams |
| `LIDAR_RANGE` | 16 m | maximum range; "no return" reads as this |
| `LIDAR_MIN_RANGE` | 1.0 m | the sensor returns nothing closer: a dead zone modelled in simulation |
| `LIDAR_DROPOUT_P`, `LIDAR_NO_RETURN_GRAZING_DEG` | 0 | per-beam dropout and grazing-angle loss; not yet measured |
| `LIDAR_AFT_MASK_HALF_DEG` | 0 | a blind arc astern, if the mount has one; not yet measured |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L177"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 177–189 (13 lines)</summary>

```python
# --- 4. Raw LiDAR (RPLidar C1) ---------------------------------------------------------------
LIDAR_BEAMS = 720                        # RPLidar C1: 720 beams per revolution
LIDAR_SWATH = 360.0
LIDAR_BEAM_RES_DEG = LIDAR_SWATH / LIDAR_BEAMS  # 0.5 deg
LIDAR_RANGE = 16.0                       # maximum range [m]

LIDAR_MIN_RANGE = 1.0                    # the sensor returns nothing closer than this [m]

LIDAR_DROPOUT_P = 0.0                    # probability that a beam returns nothing, provisional
# incidence angle below which a surface returns nothing [deg], provisional
LIDAR_NO_RETURN_GRAZING_DEG = 0.0

LIDAR_AFT_MASK_HALF_DEG = 0.0  # half-width of the masked arc dead astern [deg], provisional
```

</details>

### 2.6 Sector pooling

The 720 beams are pooled into **27 sectors** covering ±135° about the bow (the aft 90° is left to
the tracker). The sectors are narrow ahead and wide on the quarters:

| Band | Sector width | Sectors |
| --- | --- | --- |
| −135° to −90° (port outer) | 22.5° | 2 |
| −90° to −45° (port mid) | 11.25° | 4 |
| −45° to +45° (bow) | 6° | 15 |
| +45° to +90° (starboard mid) | 11.25° | 4 |
| +90° to +135° (starboard outer) | 22.5° | 2 |

`sector_edges()` builds the 28 edges from this table, so the allocation has one definition. The
`assert` lines check at import time that there are exactly 27 sectors spanning ±135° in increasing
order. `FEASIBILITY_SAFE_WIDTH_MARGIN` (0.15 m, the hull margin) widens the vessel for the
pooling's feasibility test.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L191"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 191–221 (31 lines)</summary>

```python
# --- 5. Sector pooling -----------------------------------------------------------------------
# The scan is pooled into sectors that are narrow ahead and wide on the sides; the 90 deg
# astern is left to the tracker.
POOL_SWATH_HALF_DEG = 135.0              # pooled span is +/-135 deg

POOL_BANDS = (                           # (from, to, sector width) [deg], port to starboard
    (-135.0, -90.0, 22.5),               # 2 sectors
    (-90.0, -45.0, 11.25),               # 4 sectors
    (-45.0, 45.0, 6.0),                  # 15 sectors
    (45.0, 90.0, 11.25),                 # 4 sectors
    (90.0, 135.0, 22.5),                 # 2 sectors
)
LIDAR_SECTORS = 27

# added to the breadth when testing whether a gap is passable [m]; = ship.HULL_MARGIN
FEASIBILITY_SAFE_WIDTH_MARGIN = 0.15


def sector_edges() -> np.ndarray:
    """Sector boundaries in degrees, ascending (`LIDAR_SECTORS + 1` values)."""
    edges = [POOL_BANDS[0][0]]
    for lo, hi, width in POOL_BANDS:
        n = int(round((hi - lo) / width))
        edges.extend(lo + width * (k + 1) for k in range(n))
    return np.asarray(edges, dtype=np.float64)


_EDGES = sector_edges()
assert len(_EDGES) == LIDAR_SECTORS + 1, f"{len(_EDGES) - 1} sectors, expected {LIDAR_SECTORS}"
assert _EDGES[0] == -POOL_SWATH_HALF_DEG and _EDGES[-1] == POOL_SWATH_HALF_DEG
assert np.all(np.diff(_EDGES) > 0.0), "sector edges must be strictly increasing"
```

</details>

### 2.7 Boundary branch

The channel boundary is often invisible to a LiDAR (a depth contour, a buoyed line). The policy
therefore receives 7 **virtual rays** cast against the known boundary polygon from the estimated
pose.

| Name | Value | Meaning |
| --- | --- | --- |
| `BOUNDARY_BEARINGS_DEG` | −90° … +90° every 30° | the seven ray bearings relative to the bow |
| `BOUNDARY_MAX_RANGE` | 16 m | same normaliser as the LiDAR sectors |
| `BOUNDARY_GATE_MARGIN` | 0.30 m | LiDAR returns beyond the boundary plus this margin are removed before tracking (walls, people on deck) |
| `BOUNDARY_POSE_NOISE_XY`, `_HEADING_DEG` | 0.03 m, 0.2° | pose noise added to the virtual rays in training, from the vessel's 0.1 m / 0.1° quantisation |
| `BOUNDARY_POSE_NOISE_WALK` | 0 | no drift: scan-to-map localisation does not drift |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L223"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 223–237 (15 lines)</summary>

```python
# --- 6. Boundary branch ----------------------------------------------------------------------
# Range to the edge of the navigable water along fixed bearings, cast on the map from the
# estimated pose, because a LiDAR cannot see a channel limit.
BOUNDARY_BEARINGS_DEG = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
BOUNDARY_RAYS = len(BOUNDARY_BEARINGS_DEG)
BOUNDARY_MAX_RANGE = LIDAR_RANGE         # same scale as the LiDAR sectors

# Returns beyond the water's edge (facility walls, people on the deck) are removed before
# tracking.
BOUNDARY_GATE_MARGIN = 0.30              # [m], provisional

# Pose noise in training, one standard deviation.
BOUNDARY_POSE_NOISE_XY = 0.03            # [m], provisional
BOUNDARY_POSE_NOISE_HEADING_DEG = 0.2    # [deg], provisional
BOUNDARY_POSE_NOISE_WALK = 0.0           # random walk [m per step], provisional
```

</details>

### 2.8 Target tracking

| Name | Value | Meaning |
| --- | --- | --- |
| `CLUSTER_EPS` | 0.35 m | returns closer than this join one cluster |
| `CLUSTER_MIN_POINTS` | 4 | smaller clusters are ignored (a rope gives 1–2 returns) |
| `TRACK_GATE_DIST` | 0.70 m | a cluster within this of a track's prediction updates it: 2.5 × the distance covered at cruise in one step |
| `TRACK_MAX_MISSES` | 3 | updates missed (1.5 s) before a track is dropped |
| `TRACK_MIN_HITS` | 2 | updates before a track is confirmed: the fewest that give a velocity |
| `KF_PROCESS_NOISE_ACCEL`, `KF_MEAS_NOISE_POS`, `KF_INIT_VEL_VAR` | 0.10 m/s², 0.05 m, 0.5 (m/s)² | the constant-velocity Kalman filter's noise settings |
| `TRACK_MEASUREMENT` | `centroid` | the filter is fed the mean of the cluster's returns; a hull fit was tried and rejected (worse course at 6–9 m) |
| `TRACK_FIT_*` | | settings of the hull fit, kept for diagnostics |
| `STOP_TEST_USES_HULL_FIT`, `STOP_TEST_FIT_RANGE_M` | False, 4 m | the stop test uses the centroid |
| `DYNAMIC_SPEED_ON`, `_OFF` | 0.15, 0.08 m/s | the old speed-based static/dynamic split, with hysteresis |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L239"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 239–269 (31 lines)</summary>

```python
# --- 7. Target tracking pipeline -------------------------------------------------------------
CLUSTER_EPS = 0.35                       # clustering distance [m]
CLUSTER_MIN_POINTS = 4  # a taut rope returns on one or two beams and must not form a cluster

TRACK_GATE_DIST = max(2.5 * U_REF * UPDATE_RATE, 0.30)  # association gate [m]
TRACK_MAX_MISSES = steps_for(1.5)        # missed updates before a track is dropped
TRACK_MIN_HITS = 2                       # fewest updates that give a velocity

# Constant-velocity Kalman filter
KF_PROCESS_NOISE_ACCEL = 0.10            # [m/s^2], provisional
KF_MEAS_NOISE_POS = 0.05                 # [m], provisional
KF_INIT_VEL_VAR = 0.50                   # [(m/s)^2]

# Position given to the filter: "centroid" of the visible returns, or "hull_fit", the centre
# of a hull rectangle fitted to them.  The fit is better at close range but worsens the course
# estimate at the distance where encounters are classified.
TRACK_MEASUREMENT = "centroid"
TRACK_FIT_STEP_DEG = 2.0                 # orientation step of the fit
TRACK_FIT_AMBIGUOUS_M = 0.15             # below BREADTH + this extent the length axis is ambiguous
TRACK_FIT_FULL_EXTENT_TOL_M = 0.15       # extent within this of the dimension counts as fully seen
TRACK_FIT_PRIOR_SPEED = 0.15             # speed above which the course gives the length axis [m/s]
TRACK_FIT_DEAD_ZONE_TOL_M = 0.10         # an end this close to LIDAR_MIN_RANGE was cut off by it
TRACK_FIT_MIN_POINTS = 8                 # with fewer returns the previous offset is kept
TRACK_FIT_OFFSET_GAIN = 0.5              # blend of a new fit into the track's offset

STOP_TEST_USES_HULL_FIT = False          # use the fitted hull centre in the emergency-stop test
STOP_TEST_FIT_RANGE_M = 4.0              # within this distance [m]

# Thresholds of the "speed" motion classifier, with hysteresis
DYNAMIC_SPEED_ON = 0.15                  # static -> dynamic [m/s], provisional
DYNAMIC_SPEED_OFF = 0.08                 # dynamic -> static [m/s], provisional
```

</details>

**The free-space motion classifier.** A track counts as moving only when it violates free space:

- **appear:** a return now where, 2 s ago, a ray passed through with room to spare;
- **vacate:** a return 2 s ago where a ray now passes through.

A static surface can do neither from any viewpoint, so centroid sliding (the visible face changing
as the own ship passes) no longer creates phantom vessels.

| Name | Value | Meaning |
| --- | --- | --- |
| `MOTION_CLASSIFIER` | `free_space` | the classifier in use |
| `MOTION_WINDOW_S`, `_STEPS` | 2 s, 4 | the look-back window |
| `MOTION_PASS_TOL_M` | 0.25 m | how clearly a ray must pass a point; at least $5\sqrt{2}\,\sigma_p$ |
| `MOTION_EXPLAIN_M` | 0.30 m | a return this close to the point "explains" it |
| `MOTION_MIN_POINTS`, `MOTION_MIN_FRAC` | 3, 10 % | violations needed in one update |
| `DYNAMIC_PROMOTE_STEPS`, `_DEMOTE_STEPS` | 2, 4 | 0.8 s of evidence to promote, 2 s without to demote |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L271"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 271–285 (15 lines)</summary>

```python
# --- classify by free-space consistency, not by centroid speed -------------------------------
# "free_space": an object moves if it occupies space that was seen to be empty, or leaves
# space that is now seen through.  A static panel can do neither, whereas its apparent
# centroid speed ("speed") overlaps that of slow vessels.
MOTION_CLASSIFIER = "free_space"         # "free_space" | "speed"
MOTION_WINDOW_S = 2.0                    # compare with the scan this long ago [s]
MOTION_WINDOW_STEPS = steps_for(MOTION_WINDOW_S)          # 4 at 2 Hz
# tolerance for pose error [m]
MOTION_PASS_TOL_M = max(0.25, 5.0 * np.sqrt(2.0) * BOUNDARY_POSE_NOISE_XY)
MOTION_EXPLAIN_M = max(0.30, MOTION_PASS_TOL_M)  # a return this near explains a point [m]
MOTION_MIN_POINTS = 3                    # points in one update that count as motion
MOTION_MIN_FRAC = 0.10                   # and their share of the points compared
DYNAMIC_PROMOTE_STEPS = steps_for(0.8)   # consecutive evidence before a track becomes dynamic
DYNAMIC_DEMOTE_STEPS = steps_for(2.0)    # and without evidence before it becomes static
DYNAMIC_HOLD_STEPS = DYNAMIC_PROMOTE_STEPS  # hold time of the "speed" classifier
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `DETECTION_DROPOUT_P`, `TRACK_VELOCITY_NOISE` | 0 | degradation axes for the robustness study (Study 2) |
| `EGO_SPEED_NOISE` | 0.05 m/s | noise on the measured surge and sway in training |
| `EGO_YAW_RATE_NOISE_DPS` | 1.0°/s | noise on the measured yaw rate |

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L287), lines 287–293</sub>

```python
# --- Study 2 degradation axes ----------------------------------------------------------------
# Perception errors, varied in the degradation study
DETECTION_DROPOUT_P = 0.0                # probability that a track misses an update, provisional
TRACK_VELOCITY_NOISE = 0.0               # [m/s], one standard deviation, provisional

EGO_SPEED_NOISE = 0.05  # own surge and sway [m/s], one standard deviation, provisional
EGO_YAW_RATE_NOISE_DPS = 1.0             # own yaw rate [deg/s], one standard deviation, provisional
```

### 2.9 Ship domain

The **ship domain** is the area around the own ship that another vessel should not enter.

| Name | Value | Meaning |
| --- | --- | --- |
| `DOMAIN_ABEAM_FLOOR` | 1.25 m | the smallest abeam extent: the sensor's 1 m dead zone plus half a breadth. A smaller domain would lie inside the blind zone, and the reward could not be learned from what the sensor sees |
| `DOMAIN_FORE`, `DOMAIN_AFT` | 3.14 m, 1.57 m | 2 Lpp ahead, 1 Lpp astern (provisional) |
| `DOMAIN_LATERAL` | 1.25 m | max(0.75 Lpp, floor); the floor binds |
| `DOMAIN_RADIUS_DCPA` | 1.25 m | the observation's unit for distance at closest approach |
| `PREDICTED_THRESHOLDS_M` | | `predicted_thresholds()` at this domain |

`check_domain(d)` returns the problems with a proposed abeam extent instead of raising, so candidate
domains can be screened in a loop.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L295"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 295–318 (24 lines)</summary>

```python
# --- 8. Ship domain --------------------------------------------------------------------------
# The LiDAR returns nothing inside LIDAR_MIN_RANGE, so a smaller domain could not be observed.
DOMAIN_ABEAM_FLOOR = LIDAR_MIN_RANGE + 0.5 * BREADTH  # 1.25 m

DOMAIN_FORE = 2.00 * LBP                 # [m], provisional
DOMAIN_AFT = 1.00 * LBP                  # [m], provisional
DOMAIN_LATERAL = max(0.75 * LBP, DOMAIN_ABEAM_FLOOR)  # [m], provisional


def check_domain(d_abeam=None) -> list:
    """Problems with a proposed lateral domain radius; empty if it is valid."""
    d = DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    problems = []
    if d < DOMAIN_ABEAM_FLOOR:
        problems.append(
            f"d_abeam {d:.3f} m is below the sensor-resolution floor "
            f"{DOMAIN_ABEAM_FLOOR:.3f} m (= LIDAR_MIN_RANGE + B/2): the domain "
            f"would sit inside the sensor blind zone and r_dom becomes "
            f"unlearnable (02b section 3.1)")
    return problems

DOMAIN_RADIUS_DCPA = DOMAIN_LATERAL  # scales the DCPA feature: closest approach is mostly beam-on

PREDICTED_THRESHOLDS_M = predicted_thresholds()  # values at the current domain
```

</details>

### 2.10 Collision risk index

The collision risk (CR) feature follows Waltz & Okhrin. It is 1 inside the ship domain, otherwise
$\max(CR_{CPA}, CR_{ED})$. Their scales, re-derived in ship lengths, would exceed the 16 m sensor
horizon, so they are anchored to the horizon instead. The observation uses these values; the reward
does not.

| Name | Value | Meaning |
| --- | --- | --- |
| `CRI_DCPA_SCALE` | 4 m | decay of risk with distance at closest approach |
| `CRI_TCPA_SCALE_BEFORE`, `_AFTER` | 20 s, 6 s | decay with time to closest approach, before and after it: risk falls quickly once the approach is past |
| `CRI_ED_SCALE` | 5 m | plain distance risk, for near-parallel tracks where CPA-based risk fails |
| `CRI_BOW_CROSSING_GAIN`, `_HALF_DEG` | 1.3, 45° | extra risk when the own ship would cross the target's bow |

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L320), lines 320–330</sub>

```python
# --- 9. Collision Risk Index -----------------------------------------------------------------
# Risk is 1 inside the ship domain, otherwise max(CPA term, distance term), after Waltz and
# Okhrin (2023).  The decay lengths follow the sensor range rather than the ship length.
CRI_DCPA_SCALE = 4.0                     # [m]
CRI_TCPA_SCALE_BEFORE = 20.0             # approaching the CPA [s]
CRI_TCPA_SCALE_AFTER = 6.0               # past the CPA [s]

CRI_ED_SCALE = 5.0  # distance term, needed when courses are nearly parallel [m]

CRI_BOW_CROSSING_GAIN = 1.3              # higher risk when the CPA is across the target's bow
CRI_BOW_CROSSING_HALF_DEG = 45.0
```

### 2.11 Encounter classifier

The classifier uses two angles: α, the bearing of the target from the own ship, and CT, the angle
between the two headings.

| Name | Value | Meaning |
| --- | --- | --- |
| `HEAD_ON_BEARING_HALF_DEG`, `HEAD_ON_CT_HALF_DEG` | 10° | head-on band (widened from the source's 5°, so heading noise does not flip the class) |
| `CROSSING_STBD_MAX_DEG`, `CROSSING_PORT_MIN_DEG` | 112.5°, 247.5° | sector edges (22.5° abaft the beam, as in the COLREGs) |
| `OVERTAKING_CT_HALF_DEG` | 67.5° | heading band for overtaking |
| `BEING_OVERTAKEN_BEARING_MIN/MAX_DEG` | 112.5°, 247.5° | the stern arc |
| `BEING_OVERTAKEN_SPEED_MARGIN` | 0.15 U_REF | the target must be this much faster |
| `ENCOUNTER_HOLD_STEPS` | 2 | a new class must persist 0.8 s |
| `ENCOUNTER_BEARING_HYSTERESIS_DEG` | 3° | band around every threshold |
| `ENCOUNTER_CLASSES` | none, head_on, crossing, overtaking, being_overtaken | the frozen order of the one-hot encoding; every checkpoint depends on it |

Port and starboard crossings are one class: under Rule 9(b) the own ship gives way either way. The
side is still computed for the reward.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L334"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 334–362 (29 lines)</summary>

```python
# Thresholds of Waltz and Okhrin (2023), with a wider head-on band.  Bearing: own ship to
# target; CT: angle between the headings.
HEAD_ON_BEARING_HALF_DEG = 10.0          # was 5.0 in the source table
HEAD_ON_CT_HALF_DEG = 10.0

CROSSING_STBD_MAX_DEG = 112.5
CROSSING_PORT_MIN_DEG = 247.5
OVERTAKING_CT_HALF_DEG = 67.5

BEING_OVERTAKEN_BEARING_MIN_DEG = 112.5  # stern arc
BEING_OVERTAKEN_BEARING_MAX_DEG = 247.5  # ... upper bound
# the target must be this much faster [m/s], provisional
BEING_OVERTAKEN_SPEED_MARGIN = 0.15 * U_REF

# Hysteresis of the classifier, shared by the observation and the reward
ENCOUNTER_HOLD_STEPS = steps_for(0.8)    # 0.8 s before a new class is adopted
ENCOUNTER_BEARING_HYSTERESIS_DEG = 3.0   # band around every threshold

# Order of the one-hot code; trained policies depend on it.  Both crossing sides share one
# class, because the own ship gives way to either.
ENCOUNTER_CLASSES = (
    "none",
    "head_on",
    "crossing",
    "overtaking",
    "being_overtaken",
)
N_ENCOUNTER_CLASSES = len(ENCOUNTER_CLASSES)
assert N_ENCOUNTER_CLASSES == 5
```

</details>

### 2.12 Target slot and observation scales

| Name | Value | Meaning |
| --- | --- | --- |
| `N_MAX_TARGETS` | 1 | one target slot; kept as a parameter for a multi-vessel extension |
| `TARGET_FEATURES` | 16 | 15 features and a presence bit |
| `D_SCALE` | 16 m | distances are divided by the sensor horizon |
| `TCPA_CLIP` | 40 s | time to closest approach is clipped here; beyond 30 s nothing is actionable |
| `SPEED_SCALE` | 2 U_REF | speeds are divided by twice cruise |
| `DCPA_CLIP_DOMAINS` | 12.8 | distance at closest approach, in domain radii, clipped at the sensor horizon |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L364"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 364–376 (13 lines)</summary>

```python
# --- 11. Target slot and observation scales --------------------------------------------------
N_MAX_TARGETS = 1                        # target ships in the observation

TARGET_FEATURES = 16                     # 15 features and a presence bit (OBSERVATION_SPEC.md)

D_SCALE = LIDAR_RANGE                    # distance scale [m]

TCPA_CLIP = 40.0                         # symmetric clip [s]

SPEED_SCALE = 2.0 * U_REF                # [m/s]

# DCPA is clipped at the sensor range, in domain radii
DCPA_CLIP_DOMAINS = LIDAR_RANGE / DOMAIN_RADIUS_DCPA
```

</details>

### 2.13 Policy architecture

The observation branches are concatenated into the policy network. The encoder sizes are kept for a
multi-target extension. `USE_RECURRENCE = False`: the main policy is feedforward, so that the
perception contribution is not confounded with memory. Recurrence appears only in the RecurrentPPO
comparator.

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L378), lines 378–384</sub>

```python
# --- 12. Policy architecture -----------------------------------------------------------------
# Feed-forward network; the target branch has its own small encoder.
SCENE_ENCODER_HIDDEN = 128
SLOT_ENCODER_HIDDEN = (64, 64)
SLOT_EMBED_DIM = 32

USE_RECURRENCE = False
```

### 2.14 Reward

The reward has eight dense terms and three terminal payoffs. Every dense term is normalised to
[−1, 0] (progress to [−1, +1]) before weighting, so **each weight is that term's largest possible
contribution per step**, and the priority order holds by construction.

| Name | Value | Meaning |
| --- | --- | --- |
| `R_COLLISION` | −300 | collision; large enough that a COLREGs-compliant collision is worse than a non-compliant near-miss |
| `R_GOAL` | +100 | goal reached |
| `R_TIMEOUT` | 0 | **must be zero**: at the step limit the episode is *truncated* and its value bootstrapped, so running out of time is not catastrophic and loitering earns nothing |
| `R_ESTOP` | −20 | once per emergency stop: far better than a collision, never free |

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L386), lines 386–394</sub>

```python
# --- 13. Reward ------------------------------------------------------------------------------
# Dense terms are normalised to [-1, 0] (progress to [-1, 1]), so each weight is the largest
# contribution per step.  Rewards at the end of an episode:
R_COLLISION = -300.0
R_GOAL = 100.0

R_TIMEOUT = 0.0  # a timeout is truncated, so the value of the last state is bootstrapped

R_ESTOP = -20.0                          # charged once per emergency stop
```

The priority order of the weights:

$$\text{collision} \gg w_{bnd} > w_{dom} > w_{obs} > w_{col} > w_{pf} > w_{prog} > w_{smooth} > w_{exist}$$

| Weight | Per 0.1 s | Per 0.5 s step | Term |
| --- | --- | --- | --- |
| `W_BND` | 3.00 | 15.0 | channel boundary |
| `W_DOM` | 2.50 | 12.5 | target inside the ship domain |
| `W_OBS` | 2.20 | 11.0 | static obstacle proximity |
| `W_COL` | 1.80 | 9.0 | COLREGs violations (group, clipped) |
| `W_PF` | 0.60 | 3.0 | path following |
| `W_PROG` | 0.30 | 1.5 | progress |
| `W_SMOOTH` | 0.10 | 0.5 | action smoothness |
| `W_EXIST` | 0.05 | 0.25 | existence cost per step |

`REWARD_DT_SCALE = 5` converts the 10 Hz weights to the 2 Hz step. `MAX_ENCOUNTER_STEPS` (20 steps,
10 s) is the encounter length that the ordering check
$|R_{collision}| > w_{col} \times 20$ guards.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L396"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 396–409 (14 lines)</summary>

```python
# --- 13.1 Weights ----------------------------------------------------------------------------
# The weights were designed for a 0.1 s step; the scale keeps the same reward per second.
REWARD_DT_SCALE = UPDATE_RATE / DESIGN_DT  # 5.0
W_BND = 3.00 * REWARD_DT_SCALE           # channel boundary
W_DOM = 2.50 * REWARD_DT_SCALE           # target's ship domain
W_OBS = 2.20 * REWARD_DT_SCALE           # static obstacles
W_COL = 1.80 * REWARD_DT_SCALE           # COLREGs group
W_PF = 0.60 * REWARD_DT_SCALE            # path following
W_PROG = 0.30 * REWARD_DT_SCALE          # progress
W_SMOOTH = 0.10 * REWARD_DT_SCALE        # action smoothness
W_EXIST = 0.05 * REWARD_DT_SCALE         # time

# longest encounter for which a collision must stay the worst outcome
MAX_ENCOUNTER_STEPS = steps_for(10.0)
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `PF_GAMMA_E` | 4.0 | cross-track decay, on the error divided by the **local half-width**, so the gradient is the same in every channel width |
| `PF_W_E`, `PF_OMEGA_LA` | 0.70, 0.25 | weighting of cross-track against course error, and the look-ahead share |
| `U_REF_SLOW_FACTOR` | 0.40 | when a give-way vessel cannot turn lawfully, the speed reference drops to 40 %, so slowing under Rule 8(e) is not penalised |
| `PF_OVERSPEED_TOL`, `_SPAN` | 0.20, 0.50 | the speed gate falls from 1.2 to 1.7 × U_REF; at 1.9 × cruise the path term is fully negative, so speeding is not free |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L411"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 411–423 (13 lines)</summary>

```python
# --- 13.2 Path following, r_pf ---------------------------------------------------------------
# The cross-track error is divided by the local half-width of the water.
PF_GAMMA_E = 4.0                         # cross-track decay
PF_W_E = 0.70                            # share of the cross-track term; the rest is course
PF_OMEGA_LA = 0.25                       # look-ahead share of the course error

# Slowing down for a give-way vessel (Rule 8(e)) is not charged as poor path following: the
# speed reference drops by this factor.
U_REF_SLOW_FACTOR = 0.40

# Above U_REF * (1 + TOL) the path reward falls to zero over U_REF * SPAN.
PF_OVERSPEED_TOL = 0.20
PF_OVERSPEED_SPAN = 0.50
```

</details>

| Name | Value | Meaning |
| --- | --- | --- |
| `D_SAFE` | 0.35 m | where the boundary penalty begins; it must stay below `c_wall − B/2` (0.40 m) |
| `D_OA` | 0.60 m | decay length of the static-obstacle penalty |
| `SPAWN_INSET_M` | about 1.41 m | the own ship spawns this far along the corridor, so its stern starts outside the boundary band |
| `GOAL_END_INSET_M` | 0.37 m (the code comment says about 0.45) | how far short of the corridor's end the path stops, so the bow cannot hit the end wall within the last step |
| `ESTOP_CLEAR_DCPA_M` | about 1.76 m | stopping must clear the target by this much (half length + half beam + two hull margins + D_SAFE) |
| `STOP_TEST_DT_S` | 0.05 s | time step of the braking-path test |
| `POLICY_SLOWDOWN_RPM`, `SLOWDOWN_TEST_MAX_S` | 0, 20 s | the policy's own slowdown (coasting) and its test length |
| `R2_SLOWDOWN_TEST` | `stop` | which "does slowing clear" test the reward reads: the braking path under full astern |
| `LOW_SPEED_START_ZERO_SHARE` | 0.5 | of the slow starts, half are from rest |
| `D_CUT` | 2 m | beyond this the obstacle penalty is exactly zero |
| `OBS_SWATH_HALF_DEG` | 135° | obstacles are scored over the same arc as the LiDAR sectors |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L425"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 425–450 (26 lines)</summary>

```python
# --- 13.3 Safety geometry --------------------------------------------------------------------
# distance at which the boundary penalty begins [m]; below HEAD_ON_WALL_CLEARANCE - BREADTH / 2
D_SAFE = 0.35
D_OA = 0.60                              # decay length of the obstacle penalty [m]

# The own ship starts clear of the penalty band at the end of the corridor.
SPAWN_INSET_M = 0.5 * LOA + 0.15 + D_SAFE + 0.05  # 0.15 = ship.HULL_MARGIN

# The path stops short of the end edge, so the bow stays inside on the step that reaches the
# goal.
GOAL_END_INSET_M = max(0.0, 0.5 * LOA + 0.15 - GOAL_ALONG_DIST
                       + steady_speed(2.0 * CRUISE_RPM) * UPDATE_RATE + 0.05)

# An emergency stop (or slowing down) is the answer only if the target then passes the stopped
# ship at this distance, for the worst orientation of the hulls.
ESTOP_CLEAR_DCPA_M = 0.5 * LOA + 0.5 * BREADTH + 2.0 * 0.15 + D_SAFE  # about 1.76 m

STOP_TEST_DT_S = 0.05                    # step of the braking profile [s]

POLICY_SLOWDOWN_RPM = 0.0                # slowest the policy can command: coasting
SLOWDOWN_TEST_MAX_S = 20.0               # longest coasting profile [s]
R2_SLOWDOWN_TEST = "stop"  # "stop" (braking path) | "coast" (the policy's own slowdown)

LOW_SPEED_START_ZERO_SHARE = 0.5  # of the low-speed starts: from rest; the others below 0.5 U_NOM
D_CUT = 2.00                             # beyond this the obstacle penalty is zero [m]
OBS_SWATH_HALF_DEG = POOL_SWATH_HALF_DEG  # same arc as the pooled LiDAR
```

</details>

**Progress.** $r_{prog} = \operatorname{clip}(N_{ref}\,(s_t - s_{t-1}) / L_{path}, -1, +1)$, where s is
the arc length along the path. Without clipping it sums to exactly $N_{ref}$ over a whole path
whatever the speed, so slowing costs no progress reward and speeding gains none.
$N_{ref} = L_{ref} / (U_{ref}\,\Delta t)$ = 71.7 is derived so that the clip binds only above cruise.

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L452), lines 452–456</sub>

```python
# --- 13.4 Progress, r_prog -------------------------------------------------------------------
# r_prog = clip(N_REF_PROG * advance / path length, -1, 1).  Derived from U_REF, so that the
# clip does not bind at cruise and slowing down costs no progress reward.
L_REF_PATH = 20.0                        # [m]
N_REF_PROG = L_REF_PATH / (U_REF * UPDATE_RATE)  # steps along the path at U_REF
```

| Name | Value | Meaning |
| --- | --- | --- |
| `KAPPA_DELTA` | 0.25 | rudder change per step that saturates the smoothness term: the servo's 20°/s over 0.5 s, as a fraction of the 40° maximum |
| `KAPPA_N`, `SMOOTH_W_N` | 0.30, 0.50 | throttle rate scale and share |
| `SIGMA_ENC`, `N_FREE_STEPS` | 0.25, 4 | for 2 s after engagement the smoothness cost is a quarter, so one decisive alteration (Rule 8(b)) is affordable while dithering is not |
| `T_ENGAGE` | 25 s | an encounter engages when the time to closest approach is within this |
| `KAPPA_ENG`, `KAPPA_REL` | 1.5, 2.5 | engage at 1.5 × d_req, clear at 2.5 × d_req of distance at closest approach |
| `N_CLEAR_STEPS` | 6 | 3 s in "clearing" before returning to idle |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L458"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 458–474 (17 lines)</summary>

```python
# --- 13.5 Smoothness, r_smooth ---------------------------------------------------------------
# rudder change per step at the actuator's limit
KAPPA_DELTA = MAX_RUD_RATE_DPS * UPDATE_RATE / MAX_RUD_ANGLE
KAPPA_N = 0.30                           # throttle change scale, provisional
SMOOTH_W_N = 0.50                        # share of the throttle

# Rule 8(b) asks for one large alteration: the first steps of an encounter are charged at a
# reduced rate.
SIGMA_ENC = 0.25
N_FREE_STEPS = steps_for(2.0)            # 2.0 s

# --- 13.6 Encounter state machine ------------------------------------------------------------
T_ENGAGE = 25.0                          # TCPA within which an encounter starts [s]
KAPPA_ENG = 1.5  # DCPA below this multiple of the required distance starts it
KAPPA_REL = 2.5                          # DCPA above this multiple ends it
N_CLEAR_STEPS = steps_for(3.0)           # 3.0 s
N_SWITCH_STEPS = steps_for(1.0)          # unused: an active encounter keeps its class
```

</details>

The COLREGs penalty sub-weights:

| Name | Value | Violation |
| --- | --- | --- |
| `V_PORT_W` | 0.55 | turning the wrong way (to port) while giving way |
| `V_BOW_W` | 0.55 | crossing ahead of the target |
| `V_SIDE_W` | 0.40 | passing on the wrong side |
| `V_HOLD_W` | 0.45 | failing to hold course and speed while standing on |
| `V_R8_W` | 0.50 | late or too small an alteration (Rule 8) |

Thresholds and switches:

- `R_REF`, `R_DEAD` (0.20, 0.02 rad/s): yaw rate at full severity, and the rate below which a turn
  is not a turn.
- `V_PORT_HEADING_DEAD_DEG` (5°): a heading held the wrong way since engagement is also charged,
  beyond this dead band.
- `V_PORT_LATCHED_RHO` (True): a wrong-way manoeuvre is weighted by the peak risk since engagement.
  Otherwise the swerve itself would lower the risk and discount its own penalty.
- `V_PORT_HEADING_NEEDS_ADMISSIBLE` (False): a switch tried and kept off in the baseline.
- `BETA_BOW_DEG` (67.5°): the bow arc for the crossing-ahead severity.
- `R_HOLD`, `DU_HOLD` (0.05 rad/s, 0.10 m/s): the stand-on tolerances.
- `V_HOLD_GROWS`, `V_HOLD_EXCESS_SPAN`, `V_HOLD_CAP` (True, 0.10 m/s, 3): the speed part of the
  stand-on penalty keeps growing beyond the tolerance, up to 3 × full severity.
- `T_EXTREMIS` (5 s): inside this, standing on is released (Rule 17(b)).
- `DPSI_MIN_DEG`, `DU_MIN` (20°, 0.3 U_REF): the alteration that counts as "one" under Rule 8.
- `T_ACT` (15 s): the time within which it must be made.
- `U_MIN_REACHABLE` (0.20 m/s): the lowest steady speed without reverse.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L476"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 476–505 (30 lines)</summary>

```python
# --- 13.7 COLREGs sub-weights and thresholds -------------------------------------------------
# Severity of each violation; the group is clipped at 1.
V_PORT_W = 0.55                          # turning the wrong way while giving way
V_BOW_W = 0.55                           # crossing ahead of the target
V_SIDE_W = 0.40                          # passing on the wrong side
V_HOLD_W = 0.45                          # not holding course and speed while standing on
V_R8_W = 0.50                            # late or insufficient action

R_REF = 0.20                             # yaw rate of full severity [rad/s], provisional
R_DEAD = 0.02                            # below this it is not a turn [rad/s], provisional
# heading held the wrong way since the start counts beyond this [deg], provisional
V_PORT_HEADING_DEAD_DEG = 5.0
V_PORT_LATCHED_RHO = True                # weigh the wrong turn by the peak risk of the encounter
# charge the held heading only where the usual turn has room
V_PORT_HEADING_NEEDS_ADMISSIBLE = False
BETA_BOW_DEG = 67.5                      # bow arc of the crossing-ahead term
R_HOLD = 0.05                            # yaw-rate tolerance while standing on [rad/s]
DU_HOLD = 0.10                           # speed tolerance while standing on [m/s], provisional
# The speed part keeps growing beyond DU_HOLD: +1 per SPAN of further change, up to CAP.
V_HOLD_GROWS = True
V_HOLD_EXCESS_SPAN = 0.10                # [m/s]
V_HOLD_CAP = 3.0                         # times full severity
T_EXTREMIS = 5.0  # TCPA below which the stand-on vessel may act (Rule 17(b)) [s]

# Rule 8: the smallest change of course or speed that counts as action, and the time left to act
DPSI_MIN_DEG = 20.0                      # [deg]
DU_MIN = 0.30 * U_REF                    # [m/s]
T_ACT = 15.0                             # [s]

U_MIN_REACHABLE = 0.20                   # lowest steady speed without reverse [m/s]
```

</details>

`W_REF_OPEN_WATER` (10 m) is the width used where no channel exists, equal to the widest trained
channel, so open-water scores are comparable with the widest channel.

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L507), lines 507–508</sub>

```python
# --- 13.8 Open-water fallback ----------------------------------------------------------------
W_REF_OPEN_WATER = 10.0  # width used where there is no channel: the widest one trained [m]
```

### 2.15 Static obstacles

Paper 2's obstacle sampler:

- up to 3 panels of 1 m, with 0–3 panels drawn at the given probabilities;
- five layout modes: normal, beside the target, the field repair layout, a gate, and off the path;
- for each mode, the range of positions along the path and the lateral offsets.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L510"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 510–545 (36 lines)</summary>

```python
# --- 14. Static obstacles --------------------------------------------------------------------
MAX_OBS = 3                              # static obstacles per episode, at most
OBSTACLE_SIZE = 1.0                      # [m]

TRAIN_OBS_COUNTS = [0, 1, 2, 3]
TRAIN_OBS_PROBS = [0.20, 0.25, 0.35, 0.20]

TRAIN_SCENARIO_MODES = ["normal", "target_side", "field_repair", "gate", "offpath"]
TRAIN_SCENARIO_PROBS = [0.40, 0.35, 0.15, 0.05, 0.05]

OBSTACLE_PATH_START_FRAC = 0.25
OBSTACLE_PATH_END_FRAC = 0.70
OBSTACLE_CENTER_PROB = 0.30
OBSTACLE_LATERAL_OFFSET_MIN = 0.25
OBSTACLE_LATERAL_OFFSET_MAX = 0.95

GATE_GAP_RANGE = (1.35, 2.25)
GATE_PATH_FRAC_RANGE = (0.35, 0.70)
GATE_CENTER_JITTER_ALONG = 0.45
GATE_CENTER_JITTER_LATERAL = 0.20
GATE_LATERAL_EXTRA = (0.05, 0.30)

FIELD_REPAIR_PATH_FRACS = (0.43, 0.66, 0.66)
FIELD_REPAIR_LATERALS = (0.0, +1.95, -1.95)
FIELD_REPAIR_FRAC_JITTER = 0.035
FIELD_REPAIR_LAT_JITTER = 0.25

TARGET_SIDE_PATH_FRAC_RANGE = (0.38, 0.68)
TARGET_SIDE_CORRIDOR_OFFSET_RANGE = (0.65, 1.05)
TARGET_SIDE_BLOCKED_OFFSET_RANGE = (1.40, 2.30)
TARGET_SIDE_ALONG_JITTER = 0.45
TARGET_SIDE_LATERAL_JITTER = 0.20
TARGET_SIDE_RIGHT_PROB = 0.50

OFFPATH_LATERAL_MIN = 1.4
OFFPATH_LATERAL_MAX = 3.2
```

</details>

### 2.16 Dynamic target

| Name | Value | Meaning |
| --- | --- | --- |
| `TARGET_SPAWN_BEYOND_RANGE`, `TARGET_SPAWN_MARGIN` | True, 1 m | targets appear from beyond the sensor's range where the geometry allows |
| `TARGET_SPEED_RANGE` | 0.35–1.35 U_REF | brackets cruise, so a target can also overtake |
| `TARGET_MATCH_RADIUS` | 1.725 m | for perception metrics only: a track within one hull length of the true target counts as it |
| `NO_TARGET_EPISODE_PROB` | 0.25 | share of training episodes without a target |
| `TARGET_COMPLIANT_SPAWN_PROB` | 0.5 | share of spawns already on a compliant side, so the policy learns *when* to alter, not "always" |

The target moves at constant velocity in training. Reactive and non-compliant targets appear only in
evaluation, because a reactive opponent makes training non-stationary.

<sub>Source: [`static_dynamic_obstacles/src/constants.py`](../asv-lidar/static_dynamic_obstacles/src/constants.py#L547), lines 547–558</sub>

```python
# --- 15. Dynamic target ----------------------------------------------------------------------
TARGET_SPAWN_BEYOND_RANGE = True         # let the sensor pick it up as it approaches
TARGET_SPAWN_MARGIN = 1.0                # beyond LIDAR_RANGE [m]
# Must include speeds above cruise, or the own ship is never overtaken.
TARGET_SPEED_RANGE = (0.35 * U_REF, 1.35 * U_REF)  # [m/s]

TARGET_MATCH_RADIUS = LOA  # a track within this distance is "the target" (metrics only)

NO_TARGET_EPISODE_PROB = 0.25            # training episodes without a target

# targets that keep to their own starboard side, where holding course is right
TARGET_COMPLIANT_SPAWN_PROB = 0.5
```

### 2.17 Corridor

Three polygons are kept distinct:

- the **corridor**, a map polygon and hard constraint, invisible to the LiDAR;
- the **basin envelope**, the physical water;
- the **facility walls**, 1.5 m beyond the basin, which the LiDAR sees and the gate removes.

Facility walls are simulated (`SIMULATE_FACILITY_WALLS`), so the gate does the same work in
simulation as on the water.

| Name | Value | Meaning |
| --- | --- | --- |
| `CORRIDOR_LENGTH_M`, `SPAWN_SPAN_M`, `REF_PATH_LENGTH_M` | 25, 21, 20 m | corridor and path lengths |
| `CORRIDOR_WIDTH_RANGE`, `_VARIATION`, `_CONTROL_POINTS` | 3.5–10 m, 1.0–1.8, 2–4 | sampled width and its piecewise-linear variation along the corridor |
| `CORRIDOR_BENDS`, `STRAIGHT_REFERENCE_PATH` | False, True | straight paths only (decision F59); the bend code is kept for tests |
| `PATH_OFFSET_FRAC_RANGE`, `PATH_OFFSET_MEAN_FRAC` | ±0.30, +0.12 | the path's lateral offset as a fraction of the half-width; positive (starboard), as Rule 9(a) asks |
| `BOUNDARY_DECORRELATION_MAX` | 0.90 | a test requires the boundary rays not to be a simple function of the cross-track error |
| `CORRIDOR_BASIN_MARGIN` | 0.25 m | slack when fitting a corridor into the basin |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L561"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 561–589 (29 lines)</summary>

```python
# --- 16. Corridor and the out-of-corridor world ----------------------------------------------
# Corridor: hard limit for the own ship, invisible to the LiDAR.  Facility walls: seen by the
# LiDAR and removed by the boundary gate.
FACILITY_WALL_MARGIN = 1.5               # walls stand this far outside the basin [m]
SIMULATE_FACILITY_WALLS = True


CORRIDOR_LENGTH_M = MAP_HEIGHT           # length of the basin
SPAWN_SPAN_M = 21.0                      # usable length for spawning [m]
REF_PATH_LENGTH_M = L_REF_PATH           # 20 m, unchanged from Paper 2

# --- 16.1 Generator ranges -------------------------------------------------------------------
CORRIDOR_WIDTH_RANGE = (3.50, 10.00)     # [m]
CORRIDOR_WIDTH_VARIATION = (1.0, 1.8)    # widest / narrowest
CORRIDOR_WIDTH_CONTROL_POINTS = (2, 4)   # piecewise linear along the corridor
CORRIDOR_BEND_RANGE_DEG = (0.0, 60.0)    # total change of heading
CORRIDOR_BEND_MIN_DEG = 20.0             # smallest change that counts as a bend
CORRIDOR_BENDS = False                   # straight paths only; the bend code is kept for tests
STRAIGHT_REFERENCE_PATH = True
CORRIDOR_BEND_FRACTION = 0.40 if CORRIDOR_BENDS else 0.0  # share of episodes with a bend
CORRIDOR_BEND_CENTRE_FRAC = (0.30, 0.70)  # position of the bend along the corridor
CORRIDOR_BEND_SPAN_FRAC = 0.40           # share of the length it takes
PATH_OFFSET_FRAC_RANGE = (-0.30, 0.30)   # of the local half-width; positive = starboard
PATH_OFFSET_MEAN_FRAC = 0.12             # positive: Rule 9(a) keeps the vessel to starboard

# highest correlation between cross-track error and a boundary ray
BOUNDARY_DECORRELATION_MAX = 0.90

CORRIDOR_BASIN_MARGIN = 0.25             # slack when fitting a bend into the basin [m]
```

</details>

### 2.18 Scenario generator and curriculum

Each encounter class is drawn from class-specific ranges:

| Class | Crossing angle CT | Speed ratio k = U_target / U_own |
| --- | --- | --- |
| head-on | 170°–190° | 0.70–1.30 |
| crossing | 67.5°–175° or 185°–292.5° | 0.60–1.40 |
| overtaking | −67.5° to 67.5° | 0.40–0.55 (floor set by the motion classifier's latency, ceiling by the basin length) |
| being overtaken | −67.5° to 67.5° | 1.50–2.20 |
| null (similar course and speed) | −20° to 20° | 0.85–1.15 |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L593"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 593–613 (21 lines)</summary>

```python
ENCOUNTER_SAMPLE_CLASSES = ("head_on", "crossing", "overtaking",
                            "being_overtaken", "null", "no_target")

# --- 17.1 Class-conditional intervals --------------------------------------------------------
# Ranges per encounter class: heading intersection angle CT and speed ratio k = target / own.
CLASS_CT_DEG = {
    "head_on": (170.0, 190.0),
    "crossing": ((67.5, 175.0), (185.0, 292.5)),
    "overtaking": (-67.5, 67.5),
    "being_overtaken": (-67.5, 67.5),
    "null": (-20.0, 20.0),
}
CLASS_SPEED_RATIO = {
    "head_on": (0.70, 1.30),
    "crossing": (0.60, 1.40),
    "overtaking": (0.40, 0.55),          # slower targets cannot be told from static objects
    "being_overtaken": (1.50, 2.20),
    "null": (0.85, 1.15),
}
# The TCPA ranges below were written for this speed [m/s].
_TCPA_REF_SPEED = 0.55
```

</details>

- `class_tcpa_range(name)`: the spawn time-to-closest-approach interval. The table was written at
  0.55 m/s and is rescaled by 0.55 / U_nom, because the same geometry takes proportionally less time
  at a higher speed.
- `class_spawn_range(name, k)`: the spawn distance. Only head-on targets can start outside the
  sensor's range. For the other classes, the closing speed is a difference of speeds and the basin
  is too short.
- `LIDAR_RANGE_EFFECTIVE` (12 m): the range the spawn rule assumes (the sensor's practical range on
  dark walls).
- `CLASS_DCPA_MAX`, `NULL_MIN_DCPA`: the largest distance at closest approach per class; the null
  class needs more than 4 m.
- Being-overtaken draws are floored at a contact-free hull clearance plus `D_SAFE`
  (`BEING_OVERTAKEN_*`), with no draws below the floor since baseline-v2.
- Confined classes keep near-parallel courses (±10°, `CONFINED_CT_*`).
- Crossings are accepted only if a lawful escape works after a 1.5 s detection delay
  (`CROSSING_ESCAPE_*`), except a labelled 20 % last-moment share.
- `CLASS_SAMPLE_WEIGHTS`: how often each class is drawn.
- `GENERATOR_MAX_ATTEMPTS`: 200 tries per draw.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L616"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 616–685 (70 lines)</summary>

```python
def class_tcpa_range(name: str, u_nom: float = None) -> tuple:
    """Range of the TCPA at the start of an episode [s], scaled to the operating speed."""
    u = U_NOM if u_nom is None else float(u_nom)
    base = {
        "head_on": (12.5, 17.3),
        "crossing": (8.0, 15.0),
        "overtaking": (20.0, 32.0),
        "being_overtaken": (10.0, 16.0),
        "null": (0.0, 0.0),
    }[name]
    scale = _TCPA_REF_SPEED / max(u, 1e-6)
    return (base[0] * scale, base[1] * scale)


def class_spawn_range(name: str, k: float = None, u_nom: float = None) -> tuple:
    """Range of the distance at which a target starts [m].

    Only a head-on target can start outside sensor range; the other classes close too slowly
    for the length of the basin.
    """
    if name == "head_on":
        return (1.15 * LIDAR_RANGE_EFFECTIVE, 19.0)
    if name == "crossing":
        return (5.0, 10.0)               # limited by the basin's width
    if name == "overtaking":
        kk = 0.5 if k is None else float(k)
        return (6.0, min(12.0, 16.0 * (1.0 - kk)))
    if name == "being_overtaken":
        return (4.0, 6.0)                # water astern of the own ship's start
    if name == "null":
        return (8.0, 15.0)
    raise ValueError(f"unknown class {name!r}")


LIDAR_RANGE_EFFECTIVE = 12.0             # range the head-on spawn is based on [m], provisional

CLASS_DCPA_MAX = {                       # [m]
    "head_on": 2.0, "crossing": 2.5, "overtaking": 2.0,
    "being_overtaken": 2.0, "null": None,  # a null target passes wide instead (below)
}
NULL_MIN_DCPA = 4.0

# Being overtaken: DCPA starts at the distance where the hulls cannot touch, plus a margin, so
# that holding course is safe.
BEING_OVERTAKEN_BELOW_FLOOR_FRAC = 0.0   # share drawn below that distance
BEING_OVERTAKEN_FLOOR_MARGIN = D_SAFE    # [m]
BEING_OVERTAKEN_ABOVE_FLOOR_SPAN = 0.50  # [m]

# Targets that keep to the channel run nearly parallel to it, and stay inside up to the CPA.
CONFINED_CT_HALF_DEG = 10.0
CONFINED_CT_CLASSES = ("overtaking", "being_overtaken", "null")
CONFINED_TRACK_CHECK_DT_S = 0.5

# A crossing is accepted only if the own ship can still escape, by coasting to a stop or by
# turning, after a delay at cruise.
CROSSING_ESCAPE_DELAY_S = 1.5            # [s]
CROSSING_ESCAPE_TURN_DEG = 60.0          # size of the turn
CROSSING_ESCAPE_STOP_RPM = 0.0           # coasting
CROSSING_ESCAPE_TAIL_S = 6.0             # simulated beyond the TCPA [s]
CROSSING_ESCAPE_DT_S = 0.1               # physics step [s]
CROSSING_UNESCAPABLE_FRAC = 0.20         # share kept although no escape works (labelled)
NULL_TRACK_CHECK_S = 15.0                # [s]

# "null": a target on a similar course that never comes close; the right action is to hold.
CLASS_SAMPLE_WEIGHTS = {
    "head_on": 0.20, "crossing": 0.22, "overtaking": 0.16,
    "being_overtaken": 0.14, "null": 0.11, "no_target": 0.17,
}

GENERATOR_MAX_ATTEMPTS = 200             # draws before a scenario is given up
```

</details>

`OBSTACLE_CPA_GUARD_FRAC` keeps the water around the closest approach clear of panels.
`OCCLUSION_DURATIONS_S` are the occlusion lengths of the robustness study.

**Curriculum stages** (`CURRICULUM_STAGES`):

| Stage | Widths | Classes | Clutter | Basin share |
| --- | --- | --- | --- | --- |
| 1 | 8–10 m, constant | no target | 0–1 panels | 100 % |
| 2 | 5–10 m, varying | no target | 0–3 | 100 % |
| 3 | 7–10 m | head-on, crossing, null, no target | 0–1 | 85 % |
| 4 | 4.5–10 m | all | 0–2 | 75 % |
| 5 | 3.5–10 m | all | 0–3 | 75 % |

Stage 3 introduces encounters only where the compliant manoeuvre always fits.
`CROSSING_PORT_SHARE_TRAINING` (0.60) draws crossings from port more often in training only.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L687"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 687–716 (30 lines)</summary>

```python
# --- 17.2 Static obstacles -------------------------------------------------------------------
OBSTACLE_CPA_GUARD_FRAC = 0.40           # share of the TCPA around the CPA kept free of panels
OCCLUSION_DURATIONS_S = (1.0, 2.0, 4.0)

# --- 17.3 Curriculum -------------------------------------------------------------------------
A31_STAGE3_WEIGHTS = False               # stage 3 draws crossings as often as head-ons
STAGE3_CROSSING_WEIGHTS = {"head_on": 0.35, "crossing": 0.35, "null": 0.15, "no_target": 0.15}

# width [m], classes and number of panels per stage; "p_basin": share of episodes in the full
# basin; "slant_max": largest slant of the path [deg] (None: no limit); "tcpa": "full" range
# or its "upper" half.
CURRICULUM_STAGES = {
    1: {"width": (8.0, 10.0), "vary": False, "bend": False,
        "classes": ("no_target",), "clutter": (0, 1), "tcpa": "full",
        "p_basin": 1.00, "slant_max": 6.0},
    2: {"width": (5.0, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ("no_target",), "clutter": (0, 3), "tcpa": "full",
        "p_basin": 1.00, "slant_max": None},
    3: {"width": (7.0, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ("head_on", "crossing", "null", "no_target"), "clutter": (0, 1),
        "tcpa": "upper", "p_basin": 0.85, "slant_max": None,
        "weights": STAGE3_CROSSING_WEIGHTS if A31_STAGE3_WEIGHTS else None},
    4: {"width": (4.5, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ENCOUNTER_SAMPLE_CLASSES, "clutter": (0, 2), "tcpa": "full",
        "p_basin": 0.75, "slant_max": None},
    5: {"width": (3.5, 10.0), "vary": True, "bend": CORRIDOR_BENDS,
        "classes": ENCOUNTER_SAMPLE_CLASSES, "clutter": (0, 3), "tcpa": "full",
        "p_basin": 0.75, "slant_max": None},
}
CROSSING_PORT_SHARE_TRAINING = 0.60      # training crossings that come from port
```

</details>

- `DEFAULT_GEOMETRY_MODE = "basin"`: Paper 2's open basin is the default. Channels are used only for
  the classes whose rule depends on width (`CHANNEL_CLASSES`).
- The basin's navigable polygon is inset by 0.40 m. Legs run from y = 2 to y = 22 m, with x drawn
  in 2.5–7.5 m at both ends.
- In basin mode, being-overtaken episodes start the own ship further along the leg, so the target
  has water astern.
- Null and being-overtaken channels are at least 4.26 m wide.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L718"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 718–735 (18 lines)</summary>

```python
# A narrower channel is drawn only for the classes whose rule depends on its width.
DEFAULT_GEOMETRY_MODE = "basin"
CHANNEL_CLASSES = ("head_on", "crossing", "overtaking")

# --- 17.4 Basin mode -------------------------------------------------------------------------
# Basin: the path is straight between a fixed start line and goal line, with both x drawn
# independently, as in Paper 2.
GEOMETRY_MODES = ("basin", "channel")
BASIN_NAV_INSET_M = D_SAFE + 0.05        # navigable area: the basin shrunk by this [m]
BASIN_START_Y = START_Y                  # [m]
BASIN_GOAL_Y = MAP_HEIGHT - GOAL_Y_MARGIN  # [m]
BASIN_X_RANGE = (2.5, 7.5)               # [m]
BASIN_H_SIDE_CLIP = (0.60, 5.00)         # clip of the clearance to each side [m]
BASIN_BEING_OVERTAKEN_START_S = 6.0 + 0.5 * LOA  # starts further along the path, for water astern

CHANNEL_NARROW_EDGE_M = 4.26             # below this only classes that depend on the width [m]
CHANNEL_MIN_WIDTH_BY_CLASS = {"null": CHANNEL_NARROW_EDGE_M,
                              "being_overtaken": CHANNEL_NARROW_EDGE_M}
```

</details>

- **Static feasibility (Paper 2's A\* filter).** Every layout must leave a route: an A\* search on a
  0.25 m grid with the walls and panels inflated by the hull half-breadth plus margins, and the
  route no longer than 2.25 × the leg. A failing layout is redrawn up to 20 times, then thinned.
- `CURRICULUM_STAGE_FRACTIONS`: stages switch at fixed fractions of the training budget (0, 8, 18,
  32, 50 %), so different learners see the same curriculum at any budget.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L737"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 737–755 (19 lines)</summary>

```python
# --- 17.5 Static feasibility (Paper 2's A* filter) -------------------------------------------
# Every layout must leave a route: A* on a grid, with inflated walls and panels, and a route no
# longer than MAX_ROUTE_RATIO times the path.  A failed layout is redrawn, then thinned.
FEASIBILITY_GRID_M = 0.25
FEASIBILITY_WALL_INFLATION_M = 0.5 * VESSEL_WIDTH + 0.15  # 0.15 = ship.HULL_MARGIN
FEASIBILITY_OBSTACLE_INFLATION_M = FEASIBILITY_WALL_INFLATION_M + 0.05
FEASIBILITY_MAX_ROUTE_RATIO = 2.25
FEASIBILITY_REDRAWS = 20
# (share of the training budget, stage)
CURRICULUM_STAGE_FRACTIONS = ((0.00, 1), (0.08, 2), (0.18, 3), (0.32, 4), (0.50, 5))
CURRICULUM_STAGE_STEPS = CURRICULUM_STAGE_FRACTIONS

# Values that wait for a basin measurement
DEFERRED_TODOS = {
    "04-1": "w_wall from measured pose drift -- basin session 1 (B4); nominal 0.65 m",
    "04-2": "D_max effective, black-wall side -- basin session 1; nominal 12.0 m",
}

NO_TARGET_TRAINING_FRACTION = (0.15, 0.20)
```

</details>

### 2.19 Evaluation suite

| Name | Meaning |
| --- | --- |
| `W_WALL`, `RHO_POSE_DRIFT` | wall clearance and an implied pose drift, for the width thresholds |
| `STUDY1_WIDTHS_M`, `STUDY1_BASE_CONSTELLATIONS` | the width study's levels and scenarios per level |
| `TIER_B_*`, `TIER_A_ROLLOUTS`, `AROUND_THE_CLOCK_*` | sizes of the evaluation tiers |
| `STUDY2_MULTIPLIERS`, `STUDY2_AXES` | the robustness study's degradation levels and axes |
| `SEED_NAMESPACES` | disjoint seed ranges for training, validation (code name `development`), frozen evaluation and the studies; the validation set must never share scenarios with the reported test |
| `SUITE_VERSION` | changes whenever the generator changes |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/constants.py#L757"><code>static_dynamic_obstacles/src/constants.py</code></a>, lines 757–789 (33 lines)</summary>

```python
# --- 18. Evaluation suite --------------------------------------------------------------------
# --- 18.1 Width thresholds -------------------------------------------------------------------
W_WALL = HEAD_ON_WALL_CLEARANCE          # [m], provisional

RHO_POSE_DRIFT = 0.0101                  # pose drift in the overtaking margin [m/s], provisional

# --- 18.2 Study 1 ----------------------------------------------------------------------------
STUDY1_WIDTHS_M = (10.0, 8.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.5)  # width sweep [m]
STUDY1_BASE_CONSTELLATIONS = 12

# --- 18.3 Tier B strata ----------------------------------------------------------------------
TIER_B_EPISODES_PER_CELL = 20            # 48 cells x 20 = 960 episodes
TIER_B_BEHAVIOURS = ("cv", "re", "nc")
TIER_A_ROLLOUTS = 10
AROUND_THE_CLOCK_SPOKES = 24
AROUND_THE_CLOCK_WIDTHS_M = (10.0, 6.0, 4.26)

# --- 18.4 Study 2 ----------------------------------------------------------------------------
STUDY2_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0)
STUDY2_AXES = ("pose_drift", "dropout_rate", "occlusion_duration",
               "velocity_noise")

# --- 18.5 Seed namespaces --------------------------------------------------------------------
# Seeds never overlap, so no evaluation scenario is seen in training.
SEED_NAMESPACES = {
    "training": (0, 99_999),
    "development": (200_000, 209_999),
    "frozen_eval": (300_000, 309_999),
    "study1": (400_000, 409_999),
    "study2": (500_000, 509_999),
}

SUITE_VERSION = "3.0"                    # changes with every change of the generator
```

</details>

---

## 3. `curriculum.py`: the propulsion stage

The environment reads the propulsion constants (`FIXED_RPM`, `RPM_DELTA`, `RPM_FLOOR`, `RPM_CEIL`)
from the `constants` module **each time it steps**. A stage can therefore be changed by rebinding
those module attributes, without touching the environment. The Paper 3 bridge calls
`apply_stage(tf.PROPULSION_STAGE)` at import to put every evaluation at the deployed policy's
stage 4.

**`stage_params` and `apply_stage`**

- Stages 1 to 4 are the rows of `constants.RPM_STAGES`. Stage 4, the one trained and deployed, lets the
  policy command anything from stopped to twice the cruise speed.
- Stage 0 holds the cruise speed and ignores the throttle. Its delta is defined only so that divisions by
  it stay valid.
- `apply_stage` rebinds the five constants in this process and returns the values, for logging.

An earlier schedule that widened the propulsion range during training is not used by any Paper 3 run. It
is kept in `archive/src/rpm_curriculum.py`.

<sub>Source: [`static_dynamic_obstacles/src/curriculum.py`](../asv-lidar/static_dynamic_obstacles/src/curriculum.py#L13), lines 13–14</sub>

```python
PROPULSION_STAGE = 4                # Paper 3: from stopped to twice the cruise speed
STAGE_0 = tuple(rpm * cfg.CRUISE_RPM / 12.0 for rpm in (3.0, 9.0, 15.0))
```

<a id="curriculum.stage_params"></a>

### `stage_params()`

(RPM_DELTA, RPM_FLOOR, RPM_CEIL) of a propulsion stage.

```python
stage_params(stage) -> Tuple[float, float, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `stage` | `int` | number of the propulsion stage, 0 to 4 |

**Returns** `Tuple[float, float, float]`

**Used by** [`apply_stage`](#curriculum.apply_stage), [`train_formulation.run_record`](rl_policy_training.md#train_formulation.run_record)

<sub>Source: [`static_dynamic_obstacles/src/curriculum.py`](../asv-lidar/static_dynamic_obstacles/src/curriculum.py#L17), lines 17–19</sub>

```python
def stage_params(stage: int) -> Tuple[float, float, float]:
    """(RPM_DELTA, RPM_FLOOR, RPM_CEIL) of a propulsion stage."""
    return STAGE_0 if stage == 0 else cfg.RPM_STAGES[int(stage)]
```

<a id="curriculum.apply_stage"></a>

### `apply_stage()`

Set the propeller limits of this process.

```python
apply_stage(stage) -> Dict[str, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `stage` | `int` | number of the propulsion stage, 0 to 4 |

**Returns** `Dict[str, float]` – the settings that are now in force

**Used by** [`field_test_cases.simulate`](rl_policy_evaluation.md#field_test_cases.simulate), [`test_asv.main`](rl_policy_evaluation.md#test_asv.main), [`training_support.make_env`](rl_policy_training.md#training_support.make_env), [`validation.FormulationEvalCallback.__init__`](rl_policy_training.md#validation.FormulationEvalCallback.__init__), [`common._init_worker`](rl_policy_evaluation.md#common._init_worker) and 10 more

<sub>Source: [`static_dynamic_obstacles/src/curriculum.py`](../asv-lidar/static_dynamic_obstacles/src/curriculum.py#L22), lines 22–28</sub>

```python
def apply_stage(stage: int) -> Dict[str, float]:
    """Set the propeller limits of this process."""
    stage = int(stage)
    cfg.RPM_STAGE, cfg.FIXED_RPM = stage, stage == 0
    cfg.RPM_DELTA, cfg.RPM_FLOOR, cfg.RPM_CEIL = stage_params(stage)
    return {"stage": stage, "fixed_rpm": cfg.FIXED_RPM,
            "delta": cfg.RPM_DELTA, "floor": cfg.RPM_FLOOR, "ceil": cfg.RPM_CEIL}
```

---

## 4. `baseline_config.py`: the frozen formulation

### 4.1 Purpose

Every learner in the comparison (PPO, RecurrentPPO, SAC, TQC) must train on the **same formulation**
and differ only in the algorithm. `configs/baseline_v2.json` records that formulation, and this
module can:

- check that the code still matches it (`--check`);
- check that a finished run trained on it (`--verify-run`);
- freeze a new version (`--write`, `--write-v3`).

```bash
python src/baseline_config.py --check
python src/baseline_config.py --verify-run runs/sac_formulation_seed0_bl3
```

### 4.2 Code

- The config file and its identifier.
- `RUN_ARGS`: the frozen training arguments:
  - 2 M steps on 10 environments;
  - evaluation every 200 k steps with 20 episodes per class;
  - the safety layer off in training;
  - 15 % slow starts;
  - checkpoints every 250 k steps.
- The learners and seeds of the campaign.
- `CHECKPOINT`: each seed is represented by its best development-set checkpoint.

<sub>Source: [`static_dynamic_obstacles/src/baseline_config.py`](../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L26), lines 26–37</sub>

```python
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "baseline_v2.json"
CONFIG_ID = "baseline-v2"

# Run arguments of the frozen formulation; they differ from the command-line defaults.
RUN_ARGS = {"timesteps": 2_000_000, "num_envs": 10, "eval_freq": 200_000,
            "eval_per_class": 20, "train_supervisor": "off", "eval_supervisor": "both",
            "low_speed_start_frac": 0.15, "checkpoint_every": 250_000}
ALGOS = ["ppo", "recurrent_ppo", "sac", "tqc"]
TAG = "bl2"                        # run-directory suffix for this formulation
SEEDS = [0, 1, 2]
CHECKPOINT = "best_model.zip"      # best on the validation set, safety layer off
```

<a id="baseline_config._plain"></a>

#### `_plain()`

JSON-normalised copy, so tuples, numpy scalars and lists compare equal.

```python
_plain(value)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `value` | any value that JSON can hold |

**Returns** the copy

**How it works**

Converts a value to its JSON form, so a tuple, a list and a NumPy number compare equal.

**Used by** [`_constants`](#baseline_config._constants), [`formulation`](#baseline_config.formulation), [`learners`](#baseline_config.learners), `snapshot`, [`verify_run`](#baseline_config.verify_run)

<sub>Source: [`static_dynamic_obstacles/src/baseline_config.py`](../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L40), lines 40–42</sub>

```python
def _plain(value):
    """JSON-normalised copy, so tuples, numpy scalars and lists compare equal."""
    return json.loads(json.dumps(value, default=str, sort_keys=True))
```

<a id="baseline_config._constants"></a>

#### `_constants()`

Every upper-case setting in `constants.py`: a changed number anywhere in the formulation is a mismatch; a changed comment is not.

```python
_constants(cfg) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `cfg` | `ModuleType` | the `constants` module |

**Returns** `Dict` – the settings by name

**How it works**

Every upper-case name in `constants.py`, read from a **fresh copy** of the file rather than the
loaded module. `apply_stage` rewrites the rpm constants in memory, and reading the loaded module
would report a difference that the source does not have. Functions and modules are skipped. A
changed number anywhere is a mismatch; a changed comment is not.

**Used by** [`formulation`](#baseline_config.formulation)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L45"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 45–59 (15 lines)</summary>

```python
def _constants(cfg: ModuleType) -> Dict:
    """Every upper-case setting in `constants.py`: a changed number anywhere in the
    formulation is a mismatch; a changed comment is not.  Read from a fresh load
    of the file, not the live module: `curriculum.apply_stage` rewrites the RPM
    settings in memory (propulsion stage 4, recorded separately), so a check made
    after staging would otherwise report a drift the source does not have."""
    spec = importlib.util.spec_from_file_location("_constants_as_written", cfg.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    out = {}
    for name, value in vars(fresh).items():
        if not name.isupper() or callable(value) or isinstance(value, ModuleType):
            continue
        out[name] = value
    return _plain(out)
```

</details>

**`formulation` and `learners`**

The formulation block (switches, observation schema, curriculum, propulsion stage, constants) and
each learner's hyperparameters. The networks have two hidden layers of 256 units. Off-policy
learners take one gradient step per collected transition.

<a id="baseline_config.formulation"></a>

#### `formulation()`

Everything in the code that defines the learning problem.

```python
formulation(cfg, tf) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `cfg` | `ModuleType` | the `constants` module |
| `tf` | `ModuleType` | the `train_formulation` module |

**Returns** `Dict` – switches, observation version, curriculum, propulsion stage and constants

**Used by** `snapshot`

<sub>Source: [`static_dynamic_obstacles/src/baseline_config.py`](../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L62), lines 62–67</sub>

```python
def formulation(cfg: ModuleType, tf: ModuleType) -> Dict:
    return _plain({"switches": tf.formulation_switches(),
                   "observation_schema": cfg.OBSERVATION_SCHEMA_VERSION,
                   "curriculum_schedule": tf.STAGE_SCHEDULE,
                   "propulsion_stage": tf.PROPULSION_STAGE,
                   "constants": _constants(cfg)})
```

<a id="baseline_config.learners"></a>

#### `learners()`

The hyperparameters and network sizes of each learner.

```python
learners(tf, num_envs) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `tf` | `ModuleType` | the `train_formulation` module |
| `num_envs` | `int` | number of parallel environments |

**Returns** `Dict` – settings by learner

**Used by** `snapshot`

<sub>Source: [`static_dynamic_obstacles/src/baseline_config.py`](../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L70), lines 70–81</sub>

```python
def learners(tf: ModuleType, num_envs: int) -> Dict:
    on_policy_arch = {"pi": [256, 256], "vf": [256, 256]}
    off_policy_arch = {"pi": [256, 256], "qf": [256, 256]}
    grad = {"gradient_steps": int(num_envs)}
    return _plain({
        "ppo": {"hyperparameters": tf.PPO_HYPERPARAMS, "net_arch": on_policy_arch},
        "recurrent_ppo": {"hyperparameters": tf.PPO_HYPERPARAMS, "net_arch": on_policy_arch,
                          "policy": tf.RECURRENT_PPO_POLICY},
        "sac": {"hyperparameters": dict(tf.SAC_HYPERPARAMS, **grad), "net_arch": off_policy_arch},
        "tqc": {"hyperparameters": dict(tf.SAC_HYPERPARAMS, **grad, **tf.TQC_HYPERPARAMS),
                "net_arch": off_policy_arch, "policy": tf.TQC_POLICY},
    })
```

- `OVERLAYS` names the formulation overlays: baseline-v3 and v4 modify the curriculum without
  changing a constant.
- `snapshot` builds everything the code decides, applying the overlay first when the saved config
  names one.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L84"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 84–112 (29 lines)</summary>

```python
OVERLAYS = {"baseline-v3": "formulation_v3"}


def overlay_module(saved: Dict):
    """The overlay module a saved config names (False for baseline-v1/v2)."""
    ov = (saved or {}).get("formulation", {}).get("overlay")
    return OVERLAYS[ov["id"]] if ov else False


def snapshot(cfg: ModuleType, tf: ModuleType, overlay=False) -> Dict:
    """Everything the code decides; `--check` compares exactly this.

    `overlay`: True or "formulation_v3" installs that overlay first and records it.  The constants
    are read as written in `constants.py`, so an overlay does not change them.
    """
    run_args, tag = dict(RUN_ARGS), TAG
    if overlay:
        fv = importlib.import_module("formulation_v3" if overlay is True else str(overlay))
        fv.apply(cfg)
        tf.STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS
        run_args["timesteps"], tag = fv.TIMESTEPS, getattr(fv, "TAG", "bl3")
    body = {"formulation": formulation(cfg, tf), "run_args": _plain(run_args),
            "learners": learners(tf, run_args["num_envs"]),
            "campaign": {"algos": ALGOS, "seeds": SEEDS, "checkpoint": CHECKPOINT,
                         "tag": tag,
                         "off_policy_gradient_steps_per_transition": 1.0}}
    if overlay:
        body["formulation"]["overlay"] = _plain(fv.snapshot())
    return body
```

</details>

- `_git` and `_code_dirty` record the repository version and whether source files had uncommitted
  changes.
- `digest` is a 16-character SHA-256 of a block, used as the formulation's fingerprint.
- `diff` walks two nested dictionaries and lists each differing key with both values.
- `check` compares the saved config with a fresh snapshot.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L115"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 115–152 (38 lines)</summary>

```python
def _git(*cmd) -> str:
    try:
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _code_dirty() -> bool:
    """True if `src/` has uncommitted changes, bytecode aside."""
    lines = _git("status", "--porcelain", "--", "src").splitlines()
    return any("__pycache__" not in line for line in lines)


def digest(block: Dict) -> str:
    return hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()[:16]


def diff(saved: Dict, now: Dict, prefix: str = "") -> List[str]:
    out = []
    for key in sorted(set(saved) | set(now)):
        a, b = saved.get(key, "<absent>"), now.get(key, "<absent>")
        if isinstance(a, dict) and isinstance(b, dict):
            out += diff(a, b, f"{prefix}{key}.")
        elif a != b:
            out.append(f"{prefix}{key}: saved {a!r}, code {b!r}")
    return out


def load() -> Dict:
    with open(CONFIG_PATH) as fh:
        return json.load(fh)


def check(cfg: ModuleType, tf: ModuleType, saved: Dict | None = None) -> List[str]:
    saved = saved if saved is not None else load()
    now = snapshot(cfg, tf, overlay=overlay_module(saved))
    return diff({k: saved[k] for k in now}, now)
```

</details>

<a id="baseline_config.verify_run"></a>

#### `verify_run()`

A finished run's own record against the baseline: switches, schema, hyperparameters and run arguments.

```python
verify_run(run_dir, saved) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `Path` | folder of the run |
| `saved` | `Dict` | the frozen configuration |

**Returns** `List[str]` – the differences, empty when there are none

**How it works**

Checks a finished run's `config.json` against the baseline:

- the switches (one the run predates must be off);
- the observation schema;
- the hyperparameters;
- the run arguments (the evaluation setting may be overridden for reporting);
- the curriculum.

**Used by** [`main`](#baseline_config.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L155"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 155–181 (27 lines)</summary>

```python
def verify_run(run_dir: Path, saved: Dict) -> List[str]:
    """A finished run's own record against the baseline: switches, schema,
    hyperparameters and run arguments.  Switches the run predates must be off."""
    with open(run_dir / "config.json") as fh:
        run = json.load(fh)
    problems = []
    switches = saved["formulation"]["switches"]
    recorded = run.get("switches", {})
    for key, value in switches.items():
        have = recorded.get(key, None)
        if key not in recorded and value in (False, None):
            continue                     # predates the switch; it was off by construction
        if _plain(have) != value:
            problems.append(f"switch {key}: run {have!r}, baseline {value!r}")
    if run.get("observation_schema") != saved["formulation"]["observation_schema"]:
        problems.append(f"observation_schema: run {run.get('observation_schema')!r}")
    learner = saved["learners"][run["algo"]]["hyperparameters"]
    if _plain(run.get("hyperparameters")) != learner:
        problems.append(f"hyperparameters differ: {diff(learner, _plain(run['hyperparameters']))}")
    for key, value in saved["run_args"].items():
        if key == "eval_supervisor" and run.get("eval_supervisor_override"):
            continue                     # affects the reports only
        if key in run and _plain(run[key]) != value:
            problems.append(f"run arg {key}: run {run[key]!r}, baseline {value!r}")
    if _plain(run.get("scenario_schedule")) != saved["formulation"]["curriculum_schedule"]:
        problems.append("curriculum schedule differs")
    return problems
```

</details>

<a id="baseline_config.write"></a>

#### `write()`

Write the frozen configuration file from the present code.

```python
write(cfg, tf) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `cfg` | `ModuleType` | the `constants` module |
| `tf` | `ModuleType` | the `train_formulation` module |

**Returns** `Dict` – the configuration

**How it works**

The `write_v3` and `write_v4` functions do the same for the overlay versions, with their own
provenance text. Each file records:

- when it was frozen, and the git version (with the dirty flag);
- what it is a formulation of and why;
- its known limits;
- the fingerprint, and the full snapshot.

**Used by** [`main`](#baseline_config.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L214"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 214–240 (27 lines)</summary>

```python
def write(cfg: ModuleType, tf: ModuleType) -> Dict:
    body = snapshot(cfg, tf)
    config = {
        "id": CONFIG_ID,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": {"head": _git("rev-parse", "HEAD"),
                "dirty": _code_dirty()},
        "provenance": {
            "formulation_of": "baseline-v1 (run 11) with A15's below-floor "
                              "being-overtaken draws removed (S5, decision 2026-09-23)",
            "why": "PROJECT_STATE.md F92/F93/F96: run 11 was best on every development-set "
                   "class and consistent across two seeds (run 12's F91 and A31 are off); "
                   "the Rule 17(b) draws S5 put out of scope left training and the suite",
            "reproduces": [],
            "known_limits": [
                "crossing opening direction is not side-conditioned (A32)",
                "narrow-channel head-ons where starboard has no room: 0.36 collisions (F91, A33)",
            ],
        },
        "formulation_digest": digest(body["formulation"]),
        **body,
    }
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", newline="\n") as fh:
        json.dump(config, fh, indent=1, sort_keys=False)
        fh.write("\n")
    return config
```

</details>

<a id="baseline_config.main"></a>

#### `main()`

Command line: write the configuration, check the code against it, or verify finished runs.

```python
main() -> int
```

**Returns** `int` – exit status: 0 when everything matches

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/baseline_config.py#L243"><code>static_dynamic_obstacles/src/baseline_config.py</code></a>, lines 243–282 (40 lines)</summary>

```python
def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    import constants as cfg                     # here: train_formulation itself imports this module
    import train_formulation as tf
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--verify-run", type=Path, nargs="+")
    group.add_argument("--write-v3", action="store_true",
                       help="write configs/baseline_v3.json (the v3 overlay on baseline-v2)")
    ap.add_argument("--config", type=Path, default=None,
                    help="check against this config instead of baseline-v2 (e.g. configs/baseline_v3.json)")
    args = ap.parse_args()
    if args.write_v3:
        config = write_v3(cfg, tf)
        print(f"wrote {V3_PATH.relative_to(ROOT)} ({config['id']}, "
              f"formulation {config['formulation_digest']})")
        return 0
    if args.check and args.config:
        saved = json.loads(args.config.read_text())
        problems = check(cfg, tf, saved)
        print("code matches " + saved["id"] if not problems else "\n".join(problems))
        return 1 if problems else 0
    if args.write:
        config = write(cfg, tf)
        print(f"wrote {CONFIG_PATH.relative_to(ROOT)} ({config['id']}, "
              f"formulation {config['formulation_digest']})")
        return 0
    if args.check:
        problems = check(cfg, tf)
        print("code matches " + CONFIG_ID if not problems else "\n".join(problems))
        return 1 if problems else 0
    saved, bad = load(), 0
    for run_dir in args.verify_run:
        problems = verify_run(run_dir, saved)
        bad += bool(problems)
        print(f"{run_dir.name}: " + ("matches " + CONFIG_ID if not problems
                                     else "\n  " + "\n  ".join(problems)))
    return 1 if bad else 0
```

</details>

---

## 5. Glossary

| Term | Meaning |
| --- | --- |
| Rpm unit | the simulator's propulsion unit, 0–24; cruise is 6 (0.558 m/s) |
| Propulsion stage | the allowed throttle range; stage 4 (0–12 rpm units) is the deployed policy's |
| d_req | the required separation between two vessels abeam, twice the domain's abeam extent |
| DCPA, TCPA | distance and time at the closest point of approach, assuming both keep course and speed |
| Engagement | the point at which an encounter becomes active for the reward and observation |
| Give way, stand on | the vessel that must keep out of the way, and the one that must keep its course and speed |
| Rule 8(e) | "slacken speed or take all way off": the lawful response when no lawful turn is possible |
| Truncated episode | ended by the time limit: its value is estimated (bootstrapped), not treated as a terminal outcome |
| Overlay | a formulation module that changes what training sees (curriculum, scenarios) without changing a constant |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/curriculum.py`**

| Name | Purpose |
| --- | --- |
| [`stage_params()`](#curriculum.stage_params) | (RPM_DELTA, RPM_FLOOR, RPM_CEIL) of a propulsion stage. |
| [`apply_stage()`](#curriculum.apply_stage) | Set the propeller limits of this process. |

**`static_dynamic_obstacles/src/baseline_config.py`**

| Name | Purpose |
| --- | --- |
| [`_plain()`](#baseline_config._plain) | JSON-normalised copy, so tuples, numpy scalars and lists compare equal. |
| [`_constants()`](#baseline_config._constants) | Every upper-case setting in `constants.py`: a changed number anywhere in the formulation is a mismatch; a changed comment is not. |
| [`formulation()`](#baseline_config.formulation) | Everything in the code that defines the learning problem. |
| [`learners()`](#baseline_config.learners) | The hyperparameters and network sizes of each learner. |
| [`verify_run()`](#baseline_config.verify_run) | A finished run's own record against the baseline: switches, schema, hyperparameters and run arguments. |
| [`write()`](#baseline_config.write) | Write the frozen configuration file from the present code. |
| [`main()`](#baseline_config.main) | Command line: write the configuration, check the code against it, or verify finished runs. |
