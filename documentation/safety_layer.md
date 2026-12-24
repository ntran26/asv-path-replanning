<!-- Built by documentation/tools/build_code_docs.py from templates/safety_layer.md and the source code; edit the template or templates/descriptions, not this file. -->
# Safety layer (E1)

Code reference for the safety layer evaluated with the deployed policy, configuration **E1**:
`safety_v21.SafetyFilterV21EC` with a 2.5 s window, the boundary-and-targets stop trigger and no braking
fallback. Paths are under `asv-lidar/static_dynamic_obstacles/src/`.

The layer grew in versions, each a subclass of the previous one (`safety_v2.py` to `safety_v21.py`), so
E1 runs code from many files. This document explains in full the parts every E1 decision executes (the
prediction, the check, the decision rule and the stop detector) and summarises the rest: the
experimental branches and perception adapters added between versions 7 and 16, whose files carry their
own method notes and references.

How the field bridge runs the layer, in shadow mode on the water, is in `field_trials_bridge.md`
(section 4.8); the environment's own emergency-stop latch (`emergency_stop.py`) is described there too.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Check every command of the policy, and replace it when it leads to a collision. |
| **Input** | the policy's action, and the environment's perception (never its true state) |
| **Output** | the command to execute, and the reason |
| **Used by** | the simulator (active) and the field bridge (shadow: it only records) |
| **Read first** | [rl_policy_env.md](rl_policy_env.md) |
| **Related** | [field_trials_bridge.md](field_trials_bridge.md), section 4.8 |

## Contents

- [1. Purpose and the E1 configuration](#1-purpose-and-the-e1-configuration)
- [2. One decision at a glance](#2-one-decision-at-a-glance)
- [3. Shared pieces (`classical/common.py`)](#3-shared-pieces-classicalcommonpy)
- [4. The predictive check (`safety_v2.py`)](#4-the-predictive-check-safety_v2py)
- [5. The committed plan and recovery mode (`safety_v3.py`)](#5-the-committed-plan-and-recovery-mode-safety_v3py)
- [6. The ego observer and the scan memory (`safety_v4.py`)](#6-the-ego-observer-and-the-scan-memory-safety_v4py)
- [7. The decision rule E1 runs (`safety_v6.py`)](#7-the-decision-rule-e1-runs-safety_v6py)
- [8. Versions 7 to 16](#8-versions-7-to-16)
- [9. The emergency-stop detector (`safety_estop.py`, `safety_v20_contingency.py`)](#9-the-emergency-stop-detector-safety_estoppy-safety_v20_contingencypy)
- [10. V21 and E1 (`safety_v21.py`)](#10-v21-and-e1-safety_v21py)
- [11. Files not used by E1](#11-files-not-used-by-e1)
- [12. Glossary](#12-glossary)
- [Index](#index)

---

## 1. Purpose and the E1 configuration

The policy was trained without a safety layer. The layer sits between the policy and the vessel and, at
every 0.5 s decision, asks a physical question:

> If the vessel takes this command now, is there still a manoeuvre afterwards that keeps the hull clear
> for the rest of the look-ahead?

When the policy's command passes, it is executed unchanged. When it does not, the layer replaces it
with the nearest command that passes. When nothing passes and a contact is predicted to be certain
within the window, E1 commits to a **permanent stop**: full astern with the rudder centred for the rest
of the run.

The layer's objective is fewer collisions of the own vessel; a higher success rate is not required.

**Inputs.** Only what the vessel can know: the estimated pose, the measured surge, sway and yaw rate,
the gated LiDAR scan, the tracks and their encounter contexts, the map polygon and the layer's own model
of the rudder (the commands it issued). Simulator truth, scenario identity and outcomes are never read.

**E1** (`field_deployment/DYNAMIC/p3_bridge.py`):

```python
E1_CLASS = safety_v21.SafetyFilterV21EC
E1_OPTIONS = {"estop_window_s": 2.5, "use_static_points": False, "braking_fallback": False}
```

- `estop_window_s = 2.5`: the stop fires when every candidate is predicted to collide within 2.5 s;
- `use_static_points = False`: the stop detector checks the map boundary and the targets
  (boundary-and-targets trigger), not the remembered LiDAR points; the decision rule itself still
  checks the points;
- `braking_fallback = False`: V21's extra search is off, so E1's decisions are V16's, plus the stop
  detector on the scored collision hull.

---

## 2. One decision at a glance

```text
filter(env, action)                                  (V4: keeps the pre-command rudder history)
 └─ V21EC._filter
     ├─ stop already committed?  → full astern, rudder centred                      ("emergency stop")
     ├─ V16 … V6 decision (section 7)
     │   ├─ snapshot: pose, observer-corrected ego, static points, tracks, map polygon
     │   ├─ nothing within reach?  → the policy's command                           ("idle")
     │   ├─ candidates: policy, 15-command grid, path-rejoin, (brakes when a target < 7 m)
     │   │   × recoveries: turn, straighten, slow, (brake)
     │   ├─ roll out 8 s with the identified hull and rudder; check hull clearances
     │   └─ branches: nominal / handback / turn / continue / brake / searched … (checked)
     │                last certificate / no escape                               (unchecked)
     └─ unchecked branch → stop detector (section 9)
         ├─ every first command × every continuation, rolled out for the window,
         │   under two reverse-thrust models
         └─ T* ≤ 2.5 s  → commit the permanent stop
```

---

## 3. Shared pieces (`classical/common.py`)

The prediction and geometry are shared with the classical comparators.

A `TrackView` is one tracked target as the layer sees it: position, velocity, heading (the fitted hull
heading when available, else the velocity direction) and its encounter context. A `Snapshot` is the
state for one decision: pose, ego motion, the path frame (tangent, starboard normal, lateral offset,
distance remaining), the static points, the tracks and the map polygon as edges.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L71"><code>static_dynamic_obstacles/src/classical/common.py</code></a>, lines 71–109 (39 lines)</summary>

```python
@dataclass
class TrackView:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    heading: float                  # rad, compass
    ctx: object = None              # EncounterContext, or None before it exists

    @property
    def speed(self) -> float:
        return float(np.hypot(*self.velocity))


@dataclass
class Snapshot:
    x: float
    y: float
    heading: float                  # rad, compass (0 = +y, clockwise)
    u: float
    v: float
    r: float                        # rad/s
    tangent: np.ndarray
    right: np.ndarray
    centre: np.ndarray
    base_heading: float             # rad
    lateral: float                  # m, +ve to starboard of the path
    remaining: float                # m along the path to its end
    points: np.ndarray              # (P, 2) static scan returns, world frame
    tracks: List[TrackView] = field(default_factory=list)
    edges_a: np.ndarray = None      # (E, 2) map polygon edge starts
    edges_b: np.ndarray = None

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def sideslip(self) -> float:
        return float(np.clip(math.atan2(self.v, max(0.15, self.u)), -MAX_SIDESLIP_RAD, MAX_SIDESLIP_RAD))
```

</details>

<a id="common.Perception"></a>

### `class Perception`

Builds one `Snapshot` per decision from onboard-available state only.

```python
class Perception(memory_frames=SCAN_MEMORY_FRAMES)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `memory_frames` | `int` | `SCAN_MEMORY_FRAMES` | number of past scans kept |

**How it works**

Builds the snapshot. The gated scan's returns are converted to world points from the LiDAR's mounting
position; returns near a track are the target's own and are dropped. Points are remembered over many
frames (the layer uses 90 s), because inside the 1 m dead zone at the bow the LiDAR loses an obstacle it
is about to hit. Remembered points near where a target has since moved are dropped, and the memory is
thinned to a 0.25 m grid.

**Used by** `safety_v2.SafetyFilterV2.__init__`, `colregs_vo.ColregsVOController.__init__`, `encounter_vo.EncounterVOController.__init__`, `los_dwa.LosDwaController.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L112"><code>static_dynamic_obstacles/src/classical/common.py</code></a>, lines 112–160 (49 lines)</summary>

```python
class Perception:
    """Builds one `Snapshot` per decision from onboard-available state only."""

    def __init__(self, memory_frames: int = SCAN_MEMORY_FRAMES):
        self.memory_frames = int(memory_frames)
        self.memory: List[Tuple[int, np.ndarray]] = []
        self.frames = 0

    def snapshot(self, env) -> Snapshot:
        x, y, heading_deg = env.estimated_pose()
        u, v, yaw_dps = env._measured_ego()
        heading = math.radians(heading_deg)
        state = env.path.project(x, y, heading_deg)
        tangent = env.path.tangent(state.closest_idx).astype(float)
        right = np.array([tangent[1], -tangent[0]])
        centre = np.asarray(state.target, dtype=float)
        lateral = float((np.array([x, y]) - centre) @ right)
        remaining = float((env.path.points[-1] - [x, y]) @ tangent)

        tracks = []
        for t in env.tracks:
            fitted = getattr(t, "last_fit_heading_deg", None)
            vel = np.asarray(t.velocity, dtype=float)
            track_heading = (math.radians(fitted) if fitted is not None
                             else math.atan2(vel[0], vel[1]) if np.hypot(*vel) > 0.05 else 0.0)
            tracks.append(TrackView(int(t.id), np.asarray(t.position, dtype=float), vel, track_heading,
                                    env.encounter_contexts.get(t.id)))

        ranges = np.asarray(getattr(env, "gated_ranges", env.lidar.ranges), dtype=float)
        mask = ranges < cfg.LIDAR_RANGE - 1e-5
        bearings = np.radians(np.asarray(env.lidar.bearings)[mask]) + heading
        origin = np.array([x, y]) + LIDAR_OFFSET_M * np.array([math.sin(heading), math.cos(heading)])
        pts = origin + ranges[mask, None] * np.stack([np.sin(bearings), np.cos(bearings)], axis=1)
        pts = _drop_near_tracks(pts, tracks, TRACK_EXCLUSION_M)
        self.frames += 1
        if len(pts):
            self.memory.append((self.frames, pts))
        self.memory = [(k, p) for k, p in self.memory if self.frames - k < self.memory_frames]
        pts = np.concatenate([p for _, p in self.memory]) if self.memory else np.empty((0, 2))
        # Remembered returns can lie where a target has since moved to.
        pts = _drop_near_tracks(pts, tracks, TRACK_EXCLUSION_M + 0.2)
        if len(pts):
            _, keep = np.unique(np.round(pts / 0.25).astype(int), axis=0, return_index=True)
            pts = pts[keep]

        poly = np.asarray(env.boundary_polygon, dtype=float)
        return Snapshot(float(x), float(y), heading, float(u), float(v), math.radians(yaw_dps),
                        tangent, right, centre, math.atan2(tangent[0], tangent[1]),
                        lateral, remaining, pts, tracks, poly, np.roll(poly, -1, axis=0))
```

</details>

<a id="common.Actuators"></a>

### `class Actuators`

The controller's model of its own rudder: delay line, then servo.

**How it works**

The layer's model of its own rudder: each issued command enters a delay line (the identified dead time),
then a rate-limited servo. A prediction therefore starts from the rudder angle and the in-flight commands
the vessel will actually execute.

**Used by** `safety_v2.SafetyFilterV2.__init__`, `colregs_vo.ColregsVOController.__init__`, `encounter_vo.EncounterVOController.__init__`, `los_dwa.LosDwaController.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L235"><code>static_dynamic_obstacles/src/classical/common.py</code></a>, lines 235–259 (25 lines)</summary>

```python
class Actuators:
    """The controller's model of its own rudder: delay line, then servo.

    Advanced with every command issued, so a rollout starts from the rudder
    angle and the in-flight commands the vessel will actually execute.
    """

    def __init__(self):
        self.buffer: Optional[List[float]] = None
        self.servo = 0.0
        self.executed = 0.0

    def issue(self, env, rudder: float) -> None:
        if bool(getattr(env, "command_rate_limit", False)):
            self.executed += float(np.clip(rudder - self.executed, -0.25, 0.25))
        else:
            self.executed = float(rudder)
        delta = -MAX_RUDDER_RAD * self.executed
        if self.buffer is None:
            self.buffer = [delta] * DELAY_STEPS
        for _ in range(SUBSTEPS):
            self.buffer.append(delta)
            delayed = self.buffer.pop(0)
            self.servo = float(dyn.advance_rudder(np.array([self.servo]), np.array([delayed]),
                                                  IDENTIFIED, PRED_DT)[0])
```

</details>

<a id="common.point_clearance"></a>

### `point_clearance()`

Distance from the inflated own-hull rectangle to the nearest scan point.

```python
point_clearance(positions, headings, points, reach=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `positions` | `np.ndarray` |  | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | `np.ndarray` |  | predicted own headings, (K, n) [rad] |
| `points` | `np.ndarray` |  | obstacle points of the scan, (P, 2) [m] |
| `reach` | `float` | `None` | only points this far from the predicted positions are used [m]; None uses all |

**Returns** `np.ndarray` – the clearance [m], (K, n)

**How it works**

The distance from the inflated own hull (a rectangle with half-sizes $L_h, W_h$) to the nearest point.
With $(x_{lon}, y_{lat})$ the point in hull axes,

$$d_{lon} = \lvert x_{lon}\rvert - L_h,\quad d_{lat} = \lvert y_{lat}\rvert - W_h,\quad
d = \sqrt{\max(d_{lon},0)^2 + \max(d_{lat},0)^2} + \min(\max(d_{lon}, d_{lat}), 0),$$

the signed distance to a rectangle: positive outside, negative inside.

**Used by** `safety_recovery.evaluate`, `safety_risk_monitor._clearance_channels`, [`safety_v2.SafetyFilterV2._evaluate`](#safety_v2.SafetyFilterV2._evaluate), `safety_v20_contingency.ContingencyChecker._slack`, `safety_v21.evaluate_level` and 3 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L305"><code>static_dynamic_obstacles/src/classical/common.py</code></a>, lines 305–326 (22 lines)</summary>

```python
def point_clearance(positions: np.ndarray, headings: np.ndarray, points: np.ndarray,
                    reach: float = None) -> np.ndarray:
    """Distance from the inflated own-hull rectangle to the nearest scan point.

    `positions` (K, n, 2), `headings` (K, n); returns (K, n).
    """
    K, n = headings.shape
    if len(points) == 0:
        return np.full((K, n), np.inf)
    if reach is not None:
        centre = positions.reshape(-1, 2)
        lo, hi = centre.min(axis=0) - reach, centre.max(axis=0) + reach
        points = points[np.all((points >= lo) & (points <= hi), axis=1)]
        if len(points) == 0:
            return np.full((K, n), np.inf)
    rel = points[None, None, :, :] - positions[:, :, None, :]
    s, c = np.sin(headings)[..., None], np.cos(headings)[..., None]
    lon = np.abs(rel[..., 0] * s + rel[..., 1] * c) - HALF_L
    lat = np.abs(rel[..., 0] * c - rel[..., 1] * s) - HALF_W
    outside = np.hypot(np.maximum(lon, 0.0), np.maximum(lat, 0.0))
    inside = np.minimum(np.maximum(lon, lat), 0.0)
    return np.min(outside + inside, axis=-1)
```

</details>

<a id="common.boundary_clearance"></a>

### `boundary_clearance()`

Distance from the hull to the map polygon, (K, n), per edge along its normal.

```python
boundary_clearance(positions, headings, a, b) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `positions` | `np.ndarray` | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | `np.ndarray` | predicted own headings, (K, n) [rad] |
| `a` | `np.ndarray` | start of every edge of the map polygon, (E, 2) [m] |
| `b` | `np.ndarray` | end of every edge of the map polygon, (E, 2) [m] |

**Returns** `np.ndarray` – the clearance [m], (K, n)

**How it works**

Per map edge: the hull centre's distance to the edge, less the hull's support along the edge normal
(how far the rectangle reaches toward the edge at its heading).

**Used by** `safety_recovery.evaluate`, `safety_risk_monitor._clearance_channels`, [`safety_v2.SafetyFilterV2._threat_in_reach`](#safety_v2.SafetyFilterV2._threat_in_reach), [`safety_v2.SafetyFilterV2._evaluate`](#safety_v2.SafetyFilterV2._evaluate), `safety_v20_contingency.ContingencyChecker._slack` and 5 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L329"><code>static_dynamic_obstacles/src/classical/common.py</code></a>, lines 329–341 (13 lines)</summary>

```python
def boundary_clearance(positions: np.ndarray, headings: np.ndarray,
                       a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from the hull to the map polygon, (K, n), per edge along its normal."""
    edge = b - a
    length2 = np.maximum(np.sum(edge * edge, axis=1), 1e-12)
    normal = np.stack([-edge[:, 1], edge[:, 0]], axis=1) / np.sqrt(length2)[:, None]
    rel = positions[:, :, None, :] - a                          # (K, n, E, 2)
    t = np.clip(np.sum(rel * edge, axis=-1) / length2, 0.0, 1.0)
    dist = np.linalg.norm(rel - t[..., None] * edge, axis=-1)
    fwd = np.stack([np.sin(headings), np.cos(headings)], axis=-1)       # (K, n, 2)
    stbd = np.stack([np.cos(headings), -np.sin(headings)], axis=-1)
    support = HALF_L * np.abs(fwd @ normal.T) + HALF_W * np.abs(stbd @ normal.T)
    return np.min(dist - support, axis=-1)
```

</details>

<a id="common.target_gap"></a>

### `target_gap()`

SAT gap between the own hull and the track's hull at constant velocity, (K, n).

```python
target_gap(positions, headings, times, track) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `positions` | `np.ndarray` | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | `np.ndarray` | predicted own headings, (K, n) [rad] |
| `times` | `np.ndarray` | the K times [s] |
| `track` | `TrackView` | the target's track (`TrackView`) |

**Returns** `np.ndarray` – the gap [m], (K, n)

**How it works**

The separating-axis gap between the own hull and the target's hull, the target moving at constant
velocity (`reference_controller.hull_separation`, described in `rl_policy_evaluation.md`, section 9).

**Used by** `safety_recovery.evaluate`, `safety_risk_monitor._clearance_channels`, `safety_target_prediction.TargetPredictionEnvelope.clearance`, [`safety_v2.SafetyFilterV2._evaluate`](#safety_v2.SafetyFilterV2._evaluate), `safety_v20_contingency.ContingencyChecker._slack` and 2 more

<sub>Source: [`static_dynamic_obstacles/src/classical/common.py`](../asv-lidar/static_dynamic_obstacles/src/classical/common.py#L344), lines 344–348</sub>

```python
def target_gap(positions: np.ndarray, headings: np.ndarray, times: np.ndarray,
               track: TrackView) -> np.ndarray:
    """SAT gap between the own hull and the track's hull at constant velocity, (K, n)."""
    future = track.position + times[:, None] * track.velocity             # (K, 2)
    return hull_separation(positions, headings, future[:, None, :], track.heading, margin=HULL_MARGIN)
```

---

## 4. The predictive check (`safety_v2.py`)

V2 introduced the question of section 1. Its prediction and check are used unchanged by every later
version; its selection rule was replaced in V3 and V6.

### 4.1 Settings

| Setting | Value | Meaning |
| --- | --- | --- |
| `COMMIT_S`, `HORIZON_S` | 1 s, 8 s | a candidate is held for 1 s, then a recovery manoeuvre runs to 8 s |
| `ENGAGE_RANGE_M` | 7 m | the layer acts only with something this close; braking is allowed only with a target this close |
| `GAP_STATIC_M`, `GAP_BOUNDARY_M`, `GAP_TARGET_M` | 0.05, 0.02, 0.10 m | clearance required beyond the inflated hull |
| `TRIGGER_MARGIN_M` | 0.15 m | the policy's command passes only with this much clearance |
| `ROOM_SLACK_M` | 0.20 m | an alternative may have this much less than the best one available |
| `TERMINAL_M`, `TERMINAL_S` | 2 m, 3 s | a hull still moving at the horizon needs this run clear ahead |
| `RUDDERS`, `THROTTLES` | 5 × 3 | the command grid (rudder −1 … 1; propulsion floor, cruise, ceiling) |
| `RECOVERY`, `RECOVERY_TURN_S` | 6, 2 s | the recovery manoeuvres: hard turn either way at cruise, slow ahead, brake with three rudders; the rudder centred after 2 s |
| `W_THROTTLE` | 2 | in the distance between commands, a throttle change costs twice a rudder change |
| `EGO_SMOOTHING` | 0.3 | weight of a new ego measurement |
| `BRAKE_EFFICIENCY`, `BRAKE_DELAY_S` | 0.25, 0.75 s | the pessimistic reverse-thrust model |

**Reverse thrust is not identified**: no field log commands astern. The simulator assumes half the
forward thrust law with no delay. The layer's own prediction assumes a quarter and nothing for the first
0.75 s, so it chooses a brake only if the brake would still work were reverse thrust weaker and slower.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L49"><code>static_dynamic_obstacles/src/safety_v2.py</code></a>, lines 49–89 (41 lines)</summary>

```python
COMMIT_S = 1.0                       # the candidate is held this long ...
HORIZON_S = 8.0                      # ... then a recovery manoeuvre, to here
ENGAGE_RANGE_M = 7.0                 # filter only with something this close
GAP_STATIC_M = 0.05                  # hull (with its margin) to a static return
GAP_BOUNDARY_M = 0.02                # hull to the map polygon (exact, so tighter)
GAP_TARGET_M = 0.10                  # hull to the target hull
MARGIN_M = 0.10                      # "safe only by a hair" for the hysteresis
TRIGGER_MARGIN_M = 0.15              # the policy passes only with this much turning margin
ROOM_SLACK_M = 0.20                  # ... or with this little less than the best candidate
TERMINAL_M = 2.0                     # clear run required ahead of a hull still moving at the horizon ...
TERMINAL_S = 3.0                     # ... or this many seconds of its speed there, if less (a fixed
                                     # 2 m deadlocked a slow hull beside an obstacle: only braking passed)
TERMINAL_STOP_SPEED = 0.10           # m/s: slower than this counts as stopped
TERMINAL_BOUNDARY = False            # the run-out against the map boundary too (dev set: 105 -> 109 goals off)
RUDDERS = (-1.0, -0.5, 0.0, 0.5, 1.0)
THROTTLES = (-1.0, 0.0, 1.0)         # propulsion floor, cruise, ceiling
BRAKE = None                         # marker: full astern through the latch
BRAKE_RUDDERS = (-1.0, 0.0, 1.0)
# Turning recoveries keep cruise propulsion: the rudder only bites in the
# propeller's wash, and coasting with the rudder hard over barely turns this hull.
RECOVERY = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0),        # (rudder, throttle) after the commit,
            (-1.0, BRAKE), (0.0, BRAKE), (1.0, BRAKE))    # or full astern ...
RECOVERY_TURN_S = 2.0                # ... held this long, then the rudder centred
MEMORY_S = 90.0                      # static returns are remembered the whole episode: inside the 1 m
                                     # dead zone at the bow the LiDAR loses an obstacle it is about to hit
W_THROTTLE = 2.0                     # distance to the policy action: rudder^2 + w * throttle^2 -- a turn
                                     # is preferred to cutting the throttle, which costs steerage
EGO_SMOOTHING = 0.3                  # EMA weight of a new ego sample: the measured yaw rate's noise
                                     # (1 deg/s) alone swings the predicted margin by +-0.4 m over 8 s
W_PREVIOUS = 0.3                     # ... plus this times the distance to the last override
HOLD_BACK_GAIN_S = 1.0
HOLD_STEPS = 2
ASTERN_RPM = estop_mod.s2_to_rpm(estop_mod.S2_FULL_ASTERN)
# Reverse thrust is **not identified**: no field log commands S2 < 0, and the
# simulator assumes 0.5 x the forward law with no reversal delay
# (`ship.REVERSE_THRUST_EFFICIENCY`, basin crash stops S1-C2 to measure it).  The
# filter's own prediction is pessimistic -- a quarter of the forward law, and
# nothing for the first 0.75 s (about the rudder's effective delay) -- so it only
# chooses a brake that would still work if reverse turns out weaker and slower.
BRAKE_EFFICIENCY = 0.25
BRAKE_DELAY_S = 0.75
```

</details>

### 4.2 Prediction

<a id="safety_v2._rpm"></a>

#### `_rpm()`

Throttle to rpm-units; NaN (the brake marker) to full astern.

```python
_rpm(throttle) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `throttle` | throttle in [-1, 1], or NaN for the brake |

**Returns** `np.ndarray`

**How it works**

Throttle to propeller command; the brake marker (NaN) is full astern.

**Used by** `safety_feedback._feedback_bank`, `safety_prediction.rollout_seq`, [`rollout`](#safety_v2.rollout), [`safety_v20_contingency.rollout_states`](#safety_v20_contingency.rollout_states), `safety_v3.rollout_seq`

<sub>Source: [`static_dynamic_obstacles/src/safety_v2.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L92), lines 92–97</sub>

```python
def _rpm(throttle) -> np.ndarray:
    """Throttle to rpm-units; NaN (the brake marker) to full astern."""
    t = np.asarray(throttle, dtype=float)
    fwd = (np.full_like(t, cfg.CRUISE_RPM) if cfg.FIXED_RPM else
           np.clip(cfg.CRUISE_RPM + cfg.RPM_DELTA * np.nan_to_num(t), cfg.RPM_FLOOR, cfg.RPM_CEIL))
    return np.where(np.isnan(t), ASTERN_RPM, fwd)
```

<a id="safety_v2.rollout"></a>

#### `rollout()`

`classical.common.rollout` with reverse braking: columns whose rpm is negative coast on the identified dynamics and lose surge to `ship.braking_thrust`.

```python
rollout(snap, act, controls_commit, controls_after, commit_s, horizon_s)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `snap` |  | what the vessel sees now (`Snapshot`) |
| `act` |  | the rudder's present state and its commands on the way (`Actuators`) |
| `controls_commit` |  | (rudder, throttle) of every candidate during the first part, (n, 2) |
| `controls_after` |  | (rudder, throttle) of the recovery that follows, (n, 2) |
| `commit_s` | `float` | length of the first part [s] |
| `horizon_s` | `float` | length of the prediction [s] |

**Returns** the predicted trajectories (`Rollout`)

**How it works**

Rolls out every candidate column at once, at the prediction step of 0.125 s with the identified 3-DOF
model (`dyn.rk4_step`), from the snapshot's state and the rudder model's state:

1. the candidate command for the commit time, then the recovery for 2 s, then the recovery's propulsion
   with the rudder centred (holding hard rudder to the horizon would turn the hull in a circle);
2. each rudder command passes through the delay line;
3. a braking column coasts on the dynamics with zero forward thrust and, after the brake delay, loses
   surge at the braking deceleration $a_b = T_b / m_{11}$ ($T_b$ the reverse thrust, $m_{11}$ the surge
   mass including added mass), never below zero.

**Used by** [`SafetyFilterV2.filter`](#safety_v2.SafetyFilterV2.filter)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L100"><code>static_dynamic_obstacles/src/safety_v2.py</code></a>, lines 100–141 (42 lines)</summary>

```python
def rollout(snap, act, controls_commit, controls_after, commit_s: float, horizon_s: float):
    """`classical.common.rollout` with reverse braking: columns whose rpm is negative
    coast on the identified dynamics and lose surge to `ship.braking_thrust`.  The
    recovery `controls_after` is held for `RECOVERY_TURN_S`, then its rudder is
    centred (holding hard rudder to the horizon would put the hull in a circle)."""
    n = len(controls_commit)
    decisions = int(math.ceil(horizon_s / cfg.UPDATE_RATE))
    commit_k = int(round(commit_s / cfg.UPDATE_RATE))
    turn_k = commit_k + int(round(RECOVERY_TURN_S / cfg.UPDATE_RATE))
    straight_after = controls_after.copy()
    straight_after[:, 0] = 0.0
    state = np.zeros((7, n))
    state[0:4] = np.array([max(0.0, snap.u), snap.v, snap.r, snap.heading])[:, None]
    state[4] = act.servo
    state[5], state[6] = snap.x, snap.y
    params = {k: np.full(n, v) for k, v in cc.IDENTIFIED.items()}
    pending = [np.full(n, d) for d in act.buffer] if act.buffer is not None else None
    K = decisions * cc.SUBSTEPS
    pos, hdg, spd = np.empty((K, n, 2)), np.empty((K, n)), np.empty((K, n))
    brake_decel = shipmod.braking_thrust(ASTERN_RPM, efficiency=BRAKE_EFFICIENCY) / shipmod.M11
    brake_since = np.full(n, np.inf)                 # time each column started braking
    j = 0
    for k in range(decisions):
        ctrl = controls_commit if k < commit_k else (controls_after if k < turn_k else straight_after)
        rpm = _rpm(ctrl[:, 1])
        delta = -cc.MAX_RUDDER_RAD * ctrl[:, 0]
        braking = rpm < 0.0
        if pending is None:
            pending = [delta.copy() for _ in range(cc.DELAY_STEPS)]
        for _ in range(cc.SUBSTEPS):
            pending.append(delta)
            state = cc.dyn.rk4_step(state, np.maximum(rpm, 0.0), pending.pop(0), params, cc.PRED_DT)
            t_now = (j + 1) * cc.PRED_DT
            brake_since = np.where(braking, np.minimum(brake_since, t_now), np.inf)
            active = braking & (t_now - brake_since >= BRAKE_DELAY_S)
            if active.any():
                state[0] = np.where(active, np.maximum(0.0, state[0] - brake_decel * cc.PRED_DT), state[0])
            pos[j] = state[5:7].T
            hdg[j] = state[3]
            spd[j] = np.hypot(state[0], state[1])
            j += 1
    return cc.Rollout(pos, hdg, spd, cc.PRED_DT * np.arange(1, K + 1))
```

</details>

### 4.3 Is anything within reach?

<a id="safety_v2.SafetyFilterV2._threat_in_reach"></a>

#### `SafetyFilterV2._threat_in_reach()`

Is anything close enough for the check to be needed?

```python
SafetyFilterV2._threat_in_reach(snap) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |

**Returns** `bool`

**How it works**

The layer acts only with a target within 7 m, a static point within 7 m that is not more than 1 m behind,
or the boundary within 1.5 m. Otherwise the policy has the helm.

**Used by** [`SafetyFilterV2.filter`](#safety_v2.SafetyFilterV2.filter)

<sub>Source: [`static_dynamic_obstacles/src/safety_v2.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L153), lines 153–163</sub>

```python
def _threat_in_reach(self, snap) -> bool:
    if any(np.hypot(*(t.position - snap.position)) < ENGAGE_RANGE_M for t in snap.tracks):
        return True
    if len(snap.points):
        rel = snap.points - snap.position
        ahead = rel @ np.array([math.sin(snap.heading), math.cos(snap.heading)])
        if np.any((np.linalg.norm(rel, axis=1) < ENGAGE_RANGE_M) & (ahead > -1.0)):
            return True
    pos = snap.position[None, None, :]
    return bool(cc.boundary_clearance(pos, np.array([[snap.heading]]),
                                      snap.edges_a, snap.edges_b)[0, 0] < 1.5)
```

### 4.4 The check

<a id="safety_v2.SafetyFilterV2._evaluate"></a>

#### `SafetyFilterV2._evaluate()`

(time of first violation or inf, minimum clearance) per rollout column.

```python
SafetyFilterV2._evaluate(snap, ro) -> Tuple[np.ndarray, np.ndarray]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |
| `ro` | the predicted trajectories (`Rollout`) |

**Returns** `Tuple[np.ndarray, np.ndarray]`

**How it works**

For each predicted sample, the clearance is the smallest of: the point clearance less 0.05 m, the
boundary clearance less 0.02 m, and each target gap less 0.10 m. A column **passes** when the clearance
stays non-negative throughout; the result is the first violation time ($\infty$ when it passes) and the
minimum clearance.

**The terminal run-out.** A fixed horizon would reward slowing down: less distance run, so the obstacle
falls past the end of the prediction. A hull still moving at the horizon must therefore have
$\min(2\ \text{m},\ 3\ \text{s} \times \text{speed})$ clear ahead of it among the static points.

**Used by** [`SafetyFilterV2.filter`](#safety_v2.SafetyFilterV2.filter)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L165"><code>static_dynamic_obstacles/src/safety_v2.py</code></a>, lines 165–194 (30 lines)</summary>

```python
def _evaluate(self, snap, ro) -> Tuple[np.ndarray, np.ndarray]:
    """(time of first violation or inf, minimum clearance) per rollout column."""
    c = cc.point_clearance(ro.positions, ro.headings, snap.points,
                           reach=cc.HALF_L + 1.0) - GAP_STATIC_M
    c = np.minimum(c, cc.boundary_clearance(ro.positions, ro.headings,
                                            snap.edges_a, snap.edges_b) - GAP_BOUNDARY_M)
    for track in snap.tracks:
        c = np.minimum(c, cc.target_gap(ro.positions, ro.headings, ro.times, track) - GAP_TARGET_M)
    bad = c < 0.0
    first = np.where(bad.any(axis=0), ro.times[np.argmax(bad, axis=0)], np.inf)
    clear = c.min(axis=0)
    # Terminal check: a hull still under way at the horizon must have the next
    # TERMINAL_M clear along its heading.  Without it a fixed time horizon
    # rewards slowing -- less distance run, so the obstacle falls past the end.
    moving = ro.speeds[-1] > TERMINAL_STOP_SPEED
    if moving.any():
        run = np.minimum(TERMINAL_M, TERMINAL_S * ro.speeds[-1][moving])
        d = np.linspace(1 / 8, 1.0, 8)[:, None, None] * run[None, :, None]
        hdg = ro.headings[-1][moving]
        ext = ro.positions[-1][moving][None] + d * np.stack([np.sin(hdg), np.cos(hdg)], axis=1)[None]
        hk = np.broadcast_to(hdg, ext.shape[:2])
        ce = cc.point_clearance(ext, hk, snap.points, reach=cc.HALF_L + 1.0) - GAP_STATIC_M
        if TERMINAL_BOUNDARY:
            ce = np.minimum(ce, cc.boundary_clearance(ext, hk, snap.edges_a, snap.edges_b) - GAP_BOUNDARY_M)
        ce = ce.min(axis=0)
        cm = np.full(len(clear), np.inf)
        cm[moving] = ce
        first = np.where(np.isinf(first) & (cm < 0.0), ro.times[-1], first)
        clear = np.minimum(clear, cm)
    return first, clear
```

</details>

### 4.5 V2's selection rule

<a id="safety_v2.SafetyFilterV2.filter"></a>

#### `SafetyFilterV2.filter()`

Return (action to execute, whether the filter changed it); a chosen brake is requested from the environment's stop latch.

```python
SafetyFilterV2.filter(env, action) -> Tuple[np.ndarray, bool]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** `Tuple[np.ndarray, bool]`

**How it works**

Kept for reference; V6 (section 7) replaced it. The candidates are the policy's command, the grid and
three brakes; each is paired with every recovery. Braking is allowed only with a target within 7 m: a
target moves on, a wall stays, and a hull stopped beside a wall has no way out. The rule prefers, in
order: the policy's command when a turning recovery keeps it clear with 0.15 m; the nearest roomy
non-braking command; the brake. With nothing safe, an alternative is taken only if it delays the first
contact by at least 1 s (the hold-back), else the policy's command stands.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v2.py#L196"><code>static_dynamic_obstacles/src/safety_v2.py</code></a>, lines 196–293 (98 lines)</summary>

```python
def filter(self, env, action) -> Tuple[np.ndarray, bool]:
    """Return (action to execute, whether the filter changed it); a chosen brake
    is requested from the environment's stop latch."""
    action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
    snap = self.perception.snapshot(env)
    raw = np.array([snap.u, snap.v, snap.r])
    self.ego = raw if self.ego is None else self.ego + EGO_SMOOTHING * (raw - self.ego)
    snap.u, snap.v, snap.r = (float(z) for z in self.ego)
    env._v2_brake = False
    if not self._threat_in_reach(snap):
        self.actuators.issue(env, float(action[0]))
        self.last, self.hold, self.previous = {"mode": "idle"}, 0, None
        return action.astype(np.float32), False

    grid = [(r, t) for r in RUDDERS for t in THROTTLES]
    brakes = [(r, np.nan) for r in BRAKE_RUDDERS]
    cands = np.array([tuple(action)] + grid + brakes, dtype=float)    # row 0 = policy
    if self.previous is not None:
        cands = np.vstack([cands, np.asarray(self.previous, dtype=float)[None, :]])
    rec = np.array([(r, np.nan if t is BRAKE else t) for r, t in RECOVERY], dtype=float)
    m, nrec = len(cands), len(rec)
    ro = rollout(snap, self.actuators, np.repeat(cands, nrec, axis=0), np.tile(rec, (m, 1)),
                 COMMIT_S, HORIZON_S)
    first, clear = self._evaluate(snap, ro)
    first, clear = first.reshape(m, nrec), clear.reshape(m, nrec)
    turn_rec = ~np.isnan(rec[:, 1])
    is_brake = np.isnan(cands[:, 1])
    if not any(np.hypot(*(t.position - snap.position)) < ENGAGE_RANGE_M for t in snap.tracks):
        # Braking only for traffic: a target moves on, a wall or obstacle stays put,
        # and with no astern motion a hull stopped beside one is trapped (the dev
        # set's boundary collisions, iteration 5).  It also leans less on the
        # unidentified reverse thrust.
        first[:, ~turn_rec] = 0.0
        first[is_brake, :] = 0.0
    safe_turn = np.isinf(first[:, turn_rec]).any(axis=1)                # a turning recovery exists
    safe = np.isinf(first).any(axis=1)                                  # some recovery, braking included
    margin = np.where(np.isinf(first[:, turn_rec]), clear[:, turn_rec], -np.inf).max(axis=1)
    latest = first.max(axis=1)

    def dist(rows):
        thr = np.where(np.isnan(cands[rows, 1]), -1.5, cands[rows, 1])  # a brake sits beyond the floor
        d = (cands[rows, 0] - action[0]) ** 2 + W_THROTTLE * (thr - action[1]) ** 2
        if self.previous is not None:
            prev_thr = -1.5 if np.isnan(self.previous[1]) else self.previous[1]
            d = d + W_PREVIOUS * ((cands[rows, 0] - self.previous[0]) ** 2
                                  + W_THROTTLE * (thr - prev_thr) ** 2)
        return d

    # Braking is the reserve: an action passes if a *turning* recovery keeps it
    # clear; a turn that keeps one is preferred to the policy's action when the
    # latter needs the brake; the brake itself only when no turn works.
    idx = np.arange(m)
    choice = 0
    if self.hold > 0 and self.previous is not None and safe_turn[-1] and margin[0] < TRIGGER_MARGIN_M:
        choice = m - 1                                                  # hysteresis: keep the override
                                                                        # until the policy's own action is roomy
    elif safe_turn[0] and margin[0] >= TRIGGER_MARGIN_M:
        choice = 0
    else:
        pool = idx[safe_turn & ~is_brake]
        if len(pool):
            # The nearest action whose margin is roomy, or near the best on offer
            # (insisting on the full trigger margin would only ever pick slowing,
            # which buys margin now and costs steerage later).
            floor = min(TRIGGER_MARGIN_M, float(margin[pool].max()) - ROOM_SLACK_M)
            pool = pool[margin[pool] >= floor]
            choice = int(pool[np.argmin(dist(pool))])                  # the policy itself, if it is in it
        elif safe[0]:
            choice = 0                                                  # the brake is still in reserve
        else:
            pool = idx[safe & is_brake]
            if len(pool):
                choice = int(pool[np.argmin(dist(pool))])              # brake now
            else:
                best = int(np.lexsort((-clear.max(axis=1), -latest))[0])
                if latest[best] - latest[0] >= HOLD_BACK_GAIN_S:        # else hold back: the policy stands
                    choice = best
    changed = choice != 0 and not np.allclose(cands[choice], action, equal_nan=False)
    out = cands[choice].copy()
    brake = bool(np.isnan(out[1]))
    env._v2_brake = brake        # full astern this step only, under the filter's control (no latch)
    if brake:
        out[1] = -1.0
    out = out.astype(np.float32)
    self.actuators.issue(env, float(out[0]))
    if changed:
        self.previous, self.hold = (float(out[0]), np.nan if brake else float(out[1])), HOLD_STEPS
    else:
        self.hold = max(0, self.hold - 1)
        if self.hold == 0:
            self.previous = None
    nb = ~is_brake
    self.last = {"mode": "filter", "policy_margin": round(float(margin[0]), 2),
                 "best_turn_margin": round(float(margin[nb].max()), 2), "n_safe_turn": int((safe_turn & nb).sum()),
                 "policy_safe": bool(safe_turn[0]), "any_safe": bool(safe.any()),
                 "changed": bool(changed), "brake": brake, "chosen": out.tolist()}

    return out, bool(changed)
```

</details>

---

## 5. The committed plan and recovery mode (`safety_v3.py`)

V2 discarded its certified escape when a step later nothing passed, and handed the helm back the moment
the policy's command passed again, often slow, off the path and beside a wall, a state the policy rarely
saw in training. V3 adds:

- **the committed plan** (model-predictive shielding): the chosen command's whole certified plan (the
  command, then its recovery) is stored and re-checked every step as one more candidate (the
  **continuation**). When nothing new passes, the stored plan may be followed for up to 2 s
  (`LAST_CERT_MAX_STEPS`), the "last certificate";
- **recovery mode**: after an override the layer stays in charge until the policy's own command passes
  with 0.30 m, the hull has steerage (0.30 m/s), its heading is within 30° of the path, and the recovery
  has lasted at least 2 s.

The path-rejoin command: a line-of-sight course to the path at cruise, one more candidate.

<sub>Source: [`static_dynamic_obstacles/src/safety_v3.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v3.py#L54), lines 54–64</sub>

```python
HANDBACK_MARGIN_M = 0.30             # the policy's action must pass with this much room ...
HANDBACK_SPEED = 0.30                # ... the hull have steerage way (m/s) ...
HANDBACK_HEADING_DEG = 30.0          # ... head within this of the path ...
MIN_RECOVERY_STEPS = 4               # ... and the recovery have lasted 2 s
REJOIN_THROTTLE = 0.0                # the rejoin action's propulsion: cruise
W_CONTINUE = 0.25                    # preference for continuing the stored plan (distance units)
RECOVERY_REFERENCE = "policy"        # the action a recovery stays nearest to: "policy" or "rejoin" (dev set,
                                     # 2 Oct: rejoin 95 goals, policy 108 -- L1-L3 paths run through the panels)
REJOIN_LOOKAHEAD_M = cc.LOS_LOOKAHEAD_M   # LOS look-ahead of the rejoin action
LAST_CERT_MAX_STEPS = 4              # a stored plan that no longer passes is followed at most 2 s;
                                     # the first version followed expired plans for 13-140 steps
```

<a id="safety_v3.SafetyFilterV3._rejoin"></a>

### `SafetyFilterV3._rejoin()`

The command that steers back to the path at cruise.

```python
SafetyFilterV3._rejoin(snap) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |

**Returns** `np.ndarray`

**Used by** [`safety_v21.SafetyFilterV21._fallback`](#safety_v21.SafetyFilterV21._fallback), `SafetyFilterV3.filter`, `safety_v4.SafetyFilterV4._filter`, `safety_v5.SafetyFilterV5._filter`, `safety_v6.SafetyFilterV6._filter`

<sub>Source: [`static_dynamic_obstacles/src/safety_v3.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v3.py#L141), lines 141–143</sub>

```python
def _rejoin(self, snap) -> np.ndarray:
    err = cc.wrap_pi(cc.los_heading(snap, lookahead=REJOIN_LOOKAHEAD_M) - snap.heading)
    return np.array([float(cc.course_rudder(err, snap.r)), REJOIN_THROTTLE])
```

**`_handback_state`, `plan_for` and `continuation`**

A plan is a (decisions × 2) array of (rudder, throttle) per 0.5 s, NaN throttle for full astern. The
continuation is the stored plan advanced by one decision.

<a id="safety_v3.SafetyFilterV3._handback_state"></a>

### `SafetyFilterV3._handback_state()`

Is the vessel fast and straight enough to give the helm back to the policy?

```python
SafetyFilterV3._handback_state(snap) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |

**Returns** `bool`

**Used by** `SafetyFilterV3.filter`, `safety_v4.SafetyFilterV4._filter`, `safety_v5.SafetyFilterV5._filter`, `safety_v6.SafetyFilterV6._filter`

<sub>Source: [`static_dynamic_obstacles/src/safety_v3.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v3.py#L145), lines 145–147</sub>

```python
def _handback_state(self, snap) -> bool:
    off = abs(math.degrees(cc.wrap_pi(snap.heading - snap.base_heading)))
    return snap.u >= HANDBACK_SPEED and off <= HANDBACK_HEADING_DEG
```

<a id="safety_v3.plan_for"></a>

### `plan_for()`

(D, 2) controls: the candidate for the commit, the escape for its turn, then the escape's propulsion with the rudder centred.

```python
plan_for(cand, rec) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `cand` | the candidate command (rudder, throttle) |
| `rec` | the escape command (rudder, throttle) |

**Returns** `np.ndarray`

**Used by** `SafetyFilterV3.filter`, `safety_v4.plan_for`

<sub>Source: [`static_dynamic_obstacles/src/safety_v3.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v3.py#L74), lines 74–82</sub>

```python
def plan_for(cand, rec) -> np.ndarray:
    """(D, 2) controls: the candidate for the commit, the escape for its turn, then
    the escape's propulsion with the rudder centred."""
    d, commit, turn = _decisions()
    seq = np.empty((d, 2))
    seq[:commit] = cand
    seq[commit:turn] = rec
    seq[turn:] = (0.0, rec[1])
    return seq
```

<a id="safety_v3.continuation"></a>

### `continuation()`

The stored plan one step on (its certified steps only; empty when spent), padded to the horizon for checking with the rudder centred and coasting propulsion -- never a brake held past the plan.

```python
continuation(plan) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `plan` | `np.ndarray` | the plan of the last decision, one (rudder, throttle) per decision |

**Returns** `np.ndarray`

**Used by** `SafetyFilterV3.filter`, `safety_v4.SafetyFilterV4._filter`, `safety_v5.SafetyFilterV5._filter`, `safety_v6.SafetyFilterV6._filter`

<sub>Source: [`static_dynamic_obstacles/src/safety_v3.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v3.py#L85), lines 85–93</sub>

```python
def continuation(plan: np.ndarray) -> np.ndarray:
    """The stored plan one step on (its certified steps only; empty when spent),
    padded to the horizon for checking with the rudder centred and coasting
    propulsion -- never a brake held past the plan."""
    d = _decisions()[0]
    rest = plan[1:]
    last = 0.0 if not len(rest) or np.isnan(rest[-1, 1]) else rest[-1, 1]
    pad = np.tile((0.0, last), (d - len(rest), 1))
    return np.vstack([rest, pad]) if len(rest) else pad
```

---

## 6. The ego observer and the scan memory (`safety_v4.py`)

- **Model ego observer** (`safety_observer.EgoObserver`): the previous ego estimate is advanced with the
  identified model and the issued command, and a fresh measurement corrects it with the weight 0.3. A
  plain moving average lags after a turn or a brake; the model prior does not.
- **Free-space memory** (`safety_perception.SafetyPerception`): a remembered point is removed only when
  the current scan returned from beyond it, within the tracker's pose tolerance and with no supporting
  return nearby. Rays without a return, occlusions and the dead zone never clear memory.
- `sequence_bank` builds every candidate × recovery plan in candidate-major order.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v4.py#L24"><code>static_dynamic_obstacles/src/safety_v4.py</code></a>, lines 24–54 (31 lines)</summary>

```python
COUNTERSTEER_RECOVERY = False
RETAIN_NOMINAL_PLAN = False
DUAL_BRAKE_PREDICTION = False       # development ablation; see safety_prediction.py
FREE_SPACE_MEMORY = True           # clear only old returns contradicted by fresh finite rays
MODEL_EGO_OBSERVER = True           # model prior + existing .3 measurement correction


def recovery_templates(recoveries):
    """Keep v3 templates in order, followed by their countersteering variants."""
    result = [(np.asarray(rec, dtype=float), False) for rec in recoveries]
    if COUNTERSTEER_RECOVERY:
        result += [(np.asarray(rec, dtype=float), True) for rec in recoveries
                   if rec[0] != 0.0 and not np.isnan(rec[1])]
    return result


def plan_for(candidate, recovery, countersteer=False):
    """Build a v3 plan, optionally reversing its recovery turn before centring."""
    plan = v3.plan_for(candidate, recovery)
    if countersteer:
        _, commit, turn_end = v3._decisions()
        counter_end = min(len(plan), turn_end + (turn_end - commit))
        plan[turn_end:counter_end] = (-recovery[0], recovery[1])
    return plan


def sequence_bank(candidates, templates):
    """Candidate-major plans; retain this ordering for selecting the checked plan."""
    return np.asarray([plan_for(candidate, recovery, countersteer)
                       for candidate in candidates
                       for recovery, countersteer in templates])
```

</details>

<a id="safety_v4.SafetyFilterV4.filter"></a>

### `SafetyFilterV4.filter()`

Check the policy's action and replace it if needed.

```python
SafetyFilterV4.filter(env, action) -> Tuple[np.ndarray, bool]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** `Tuple[np.ndarray, bool]` – the action to execute, and whether it was changed

**How it works**

The entry point of every later version. It saves the rudder model **before** this decision's command is
issued, so the observer and the stop detector start from the history the vessel actually has.

<sub>Source: [`static_dynamic_obstacles/src/safety_v4.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v4.py#L82), lines 82–90</sub>

```python
def filter(self, env, action) -> Tuple[np.ndarray, bool]:
    if self.observer is None:
        return self._filter(env, action)
    # Actuators.issue advances the command history during selection. The
    # observer must start from the history before this command was issued.
    self._observer_actuators = copy.deepcopy(self.actuators)
    out, changed = self._filter(env, action)
    self.last["model_ego_observer"] = True
    return out, changed
```

<a id="safety_v4.SafetyFilterV4.observe_issued_command"></a>

### `SafetyFilterV4.observe_issued_command()`

Advance the prior after the bridge resolves limiting and stop/astern.

```python
SafetyFilterV4.observe_issued_command(rudder, rpm)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rudder` | issued rudder in [-1, 1] |
| `rpm` | issued propeller command [rpm-units], negative astern |

**How it works**

Called after the command is finally resolved (limits, the stop, astern): the observer's prior advances
with the command actually issued, never with plant state.

**Used by** [`env.ASVLidarEnv._set_commands`](rl_policy_env.md#env.ASVLidarEnv._set_commands), [`p3_bridge.SafetyLayer.issued`](field_trials_bridge.md#p3_bridge.SafetyLayer.issued)

<sub>Source: [`static_dynamic_obstacles/src/safety_v4.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v4.py#L92), lines 92–99</sub>

```python
def observe_issued_command(self, rudder, rpm):
    """Advance the prior after the bridge resolves limiting and stop/astern.

    Inputs are the issued normalized rudder and signed RPM, never plant
    state. The environment calls this before physics advances.
    """
    if self.observer is not None:
        self.observer.predict(self._observer_snapshot, self._observer_actuators, rudder, rpm)
```

---

## 7. The decision rule E1 runs (`safety_v6.py`)

V6's `_filter` is the decision core of V7 to V21; later versions add branches around it (section 8).

Switches in effect: provisional tracks with motion evidence, the fitted track centre, the hull-return
mask and the trajectory search are on; calibrated braking, fitted-hull perception and track history are
off, so the braking model is V2's pessimistic one.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L33"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 33–48 (16 lines)</summary>

```python
CALIBRATED_BRAKING = False
FITTED_HULL_PERCEPTION = False
FITTED_TRACK_CENTRE = True
HULL_RETURN_MASK = True
PROVISIONAL_TRACKS = True
PROVISIONAL_MOTION_EVIDENCE = True
TRAJECTORY_SEARCH = True
TRACK_HISTORY = False
# Latent-start, measured-state prediction-error fit on 53 development pulses:
# effective deceleration 0.4652061638 m/s^2 / identified unit-efficiency thrust.
# Source: results/safety_dev/brake_calibration/latent_delay_profile/.
# This is an effective response at -24 RPM only; delay and force are not
# separately identifiable. Zero is an equivalent immediate impulse model.
BRAKE_EFFICIENCY = 0.49389942357454414
BRAKE_DELAY_S = 0.0
CALIBRATION_RPM = -24.0
```

</details>

The snapshot, the observer-corrected ego motion (a stale pose gives no fresh measurement), and the idle
case: nothing within reach, so the recovery ends and the policy's command goes through unchanged.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L118"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 118–135 (18 lines)</summary>

```python
def _filter(self, env, action) -> Tuple[np.ndarray, bool]:
    action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
    snap = self.perception.snapshot(env)
    raw = np.array([snap.u, snap.v, snap.r])
    self._raw_ego = raw.copy()
    if self.observer is not None:
        self.ego = self.observer.update(raw, fresh=not bool(getattr(env, "pose_stale", False)))
    else:
        self.ego = raw if self.ego is None else self.ego + v2.EGO_SMOOTHING * (raw - self.ego)
    snap.u, snap.v, snap.r = (float(z) for z in self.ego)
    self._observer_snapshot = snap
    env._v2_brake = False
    if not self._threat_in_reach(snap):
        self._release()
        self.actuators.issue(env, float(action[0]))
        self.last = {"mode": "idle", "plan_steps": 0,
                     "selection_floor": None, "selection_best_clearance": None, "selection_branch": None}
        return action.astype(np.float32), False
```

</details>

**Candidates and rollout.** The candidates are the policy's command (row 0), the 15-command grid and the
rejoin command, plus three brakes when a target is within 7 m. Each is paired with every recovery (the
braking ones only with traffic). The stored plan's continuation is appended. All are rolled out and
checked in one call.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L137"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 137–163 (27 lines)</summary>

```python
traffic = any(np.hypot(*(t.position - snap.position)) < v2.ENGAGE_RANGE_M
              for t in snap.tracks)
rejoin = self._rejoin(snap)
rows = [tuple(action)] + [(r, t) for r in v2.RUDDERS for t in v2.THROTTLES] + [tuple(rejoin)]
if traffic:
    rows += [(r, np.nan) for r in v2.BRAKE_RUDDERS]
candidates = np.asarray(rows, dtype=float)
recoveries = [(r, np.nan if t is v2.BRAKE else t)
              for r, t in v2.RECOVERY if traffic or t is not v2.BRAKE]
templates = v4.recovery_templates(recoveries)
count, nrec = len(candidates), len(templates)
bank = v4.sequence_bank(candidates, templates)
continuation = (v3.continuation(self.plan)
                if self.plan is not None and len(self.plan) > 1 else None)
sequences = (np.concatenate((bank, continuation[None]), axis=0)
             if continuation is not None else bank)
dual_count, fast_rejections = 0, 0
if v4.DUAL_BRAKE_PREDICTION:
    from safety_prediction import evaluate_sequences
    envelope = evaluate_sequences(snap, self.actuators, sequences, self._evaluate)
    first, clear = envelope.first, envelope.clear
    dual_count = envelope.dual_count
    fast_rejections = int((np.isinf(envelope.weak_first)
                           & ~np.isinf(envelope.fast_first)).sum())
else:
    rollout = self._rollout(snap, self.actuators, sequences)
    first, clear = self._evaluate(snap, rollout)
```

</details>

Per candidate: whether some recovery passes (`safe`), the best clearance among passing recoveries
(`margin`) and which recovery gives it.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L164"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 164–190 (27 lines)</summary>

```python
cont_first, cont_clear = ((first[-1], clear[-1]) if continuation is not None
                          else (0.0, -np.inf))
first = first[:count * nrec].reshape(count, nrec)
clear = clear[:count * nrec].reshape(count, nrec)
ok = np.isinf(first)
safe = ok.any(axis=1)
margin = np.where(ok, clear, -np.inf).max(axis=1)
best_rec = np.argmax(np.where(ok, clear, -np.inf), axis=1)
is_brake = np.isnan(candidates[:, 1])
cont_ok = bool(np.isinf(cont_first))
diagnostics = {
    "selection_floor": None, "selection_best_clearance": None, "selection_branch": None,
    "continuation_checked": continuation is not None,
    "continuation_ok": cont_ok,
    "continuation_clearance": float(cont_clear),
    "policy_safe": bool(safe[0]), "any_safe": bool(safe.any() or cont_ok),
    "n_safe_candidates": int(safe.sum()),
    "countersteer_recovery_enabled": bool(v4.COUNTERSTEER_RECOVERY),
    "dual_brake_sequences": dual_count,
    "fast_brake_rejections": fast_rejections,
    "calibrated_braking": bool(CALIBRATED_BRAKING),
    "fitted_hull_perception": bool(FITTED_HULL_PERCEPTION),
    "provisional_tracks": bool(PROVISIONAL_TRACKS),
    "provisional_motion_evidence": bool(PROVISIONAL_MOTION_EVIDENCE),
    "trajectory_search": bool(TRAJECTORY_SEARCH),
    "track_history": bool(TRACK_HISTORY),
}
```

</details>

**Trajectory search** (`safety_trajectory_search.py`, a cross-entropy search). When the policy's margin
is below 0.15 m, the search first looks for a plan that keeps the policy's command and passes with the
trigger margin ("searched policy"); failing that, and if no primitive has the margin, for any passing
escape seeded from the best primitives ("searched escape"). The search only adds candidates; every
returned plan passed the same check.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L192"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 192–218 (27 lines)</summary>

```python
# CEM augments the finite primitive bank; it never relaxes a check.
# Zheng et al. (2022), https://arxiv.org/abs/2102.12124 . Search before
# accepting a millimetre-clearance fallback, while escape may exist.
if TRAJECTORY_SEARCH and margin[0] < v2.TRIGGER_MARGIN_M:
    from safety_trajectory_search import search
    policy_seeds = bank[:nrec]
    if continuation is not None:
        policy_seeds = np.concatenate((policy_seeds, continuation[None]))
    result = search(snap, self.actuators, action, policy_seeds,
                    self._rollout, self._evaluate, self._search_rng,
                    fixed_policy=True, traffic=traffic)
    diagnostics["policy_search"] = result.diagnostics
    if result.plan is not None:
        return self._accept_search(env, action, result, diagnostics)
    best_original = max(float(margin.max()), cont_clear if cont_ok else -np.inf)
    if best_original < v2.TRIGGER_MARGIN_M:
        # Include strongest primitive seeds even if none is feasible.
        order = np.lexsort((-clear.ravel(), -first.ravel()))[:16]
        seeds = bank[order]
        if continuation is not None:
            seeds = np.concatenate((seeds, continuation[None]))
        result = search(snap, self.actuators, action, seeds,
                        self._rollout, self._evaluate, self._search_rng,
                        fixed_policy=False, traffic=traffic)
        diagnostics["escape_search"] = result.diagnostics
        if result.plan is not None:
            return self._accept_search(env, action, result, diagnostics)
```

</details>

**Passing the policy.** In recovery mode the helm returns when the handback conditions hold
("handback"). Otherwise the policy's command passes when it is safe with 0.15 m ("nominal"). The
distance used next is $\Delta = (\delta - \delta_{ref})^2 + 2\,(\tau - \tau_{ref})^2$ with a brake
counted as throttle −1.5; the reference is the policy's command.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L220"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 220–241 (22 lines)</summary>

```python
def checked_policy(why):
    index = int(best_rec[0])
    details = dict(diagnostics, recovery_template=(
        "countersteer" if templates[index][1] else "v3"))
    return self._pass_checked(env, action, margin, why, bank[index], details)

if self.mode == "recovery":
    self.recovery_steps += 1
    if (safe[0] and margin[0] >= v3.HANDBACK_MARGIN_M
            and self.recovery_steps >= v3.MIN_RECOVERY_STEPS
            and self._handback_state(snap)):
        return checked_policy("handback")
    reference = rejoin if v3.RECOVERY_REFERENCE == "rejoin" else action
else:
    if safe[0] and margin[0] >= v2.TRIGGER_MARGIN_M:
        return checked_policy("nominal")
    reference = action

def distance(indices):
    throttle = np.where(np.isnan(candidates[indices, 1]), -1.5, candidates[indices, 1])
    return ((candidates[indices, 0] - reference[0]) ** 2
            + v2.W_THROTTLE * (throttle - reference[1]) ** 2)
```

</details>

**The branches**, in order:

| Branch | When | Action |
| --- | --- | --- |
| `turn` | some non-braking candidate passes | the nearest one with at least $\min(0.15,\ \text{best} - 0.20)$ m |
| `continue` | the stored plan still passes with that floor and is nearer (a bonus of 0.25) | its next command |
| `brake` | only braking candidates pass, with traffic | the nearest passing brake |
| `last certificate` | nothing passes; a stored plan exists and has been followed unchecked for under 2 s | its next command (unchecked) |
| `no escape` | nothing passes and no hold-back gain (V8 disables hold-back) | the policy's command (unchecked) |

If the nearest passing candidate is the policy's own command in nominal mode, it passes as "nominal".

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L243"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 243–292 (50 lines)</summary>

```python
indices = np.arange(count)
pool = indices[safe & ~is_brake]
out, plan, why = None, None, ""
chosen_clearance = -np.inf
template_name = None
if len(pool) or cont_ok:
    best = max(float(margin[pool].max()) if len(pool) else -np.inf,
               cont_clear if cont_ok else -np.inf)
    floor = min(v2.TRIGGER_MARGIN_M, best - v2.ROOM_SLACK_M)
    diagnostics.update(selection_branch="ordinary", selection_floor=float(floor),
                       selection_best_clearance=float(best))
    pool = pool[margin[pool] >= floor]
    score = distance(pool) if len(pool) else np.array([])
    use_continuation = False
    if cont_ok and cont_clear >= floor:
        command = continuation[0]
        throttle = -1.5 if np.isnan(command[1]) else command[1]
        cont_score = ((command[0] - reference[0]) ** 2
                      + v2.W_THROTTLE * (throttle - reference[1]) ** 2 - v3.W_CONTINUE)
        use_continuation = not len(pool) or cont_score <= score.min()
    if use_continuation:
        out, plan, why = continuation[0].copy(), self.plan[1:].copy(), "continue"
        chosen_clearance, template_name = float(cont_clear), "continuation"
    else:
        chosen = int(pool[np.argmin(score)])
        if self.mode == "nominal" and chosen == 0:
            return checked_policy("nominal")
        rec = int(best_rec[chosen])
        out = candidates[chosen].copy()
        plan, why = bank[chosen * nrec + rec].copy(), "turn"
        chosen_clearance = float(margin[chosen])
        template_name = "countersteer" if templates[rec][1] else "v3"
elif traffic and (safe & is_brake).any():
    pool = indices[safe & is_brake]
    chosen = int(pool[np.argmin(distance(pool))])
    rec = int(best_rec[chosen])
    out = candidates[chosen].copy()
    plan, why = bank[chosen * nrec + rec].copy(), "brake"
    chosen_clearance, template_name = float(margin[chosen]), "v3"
elif continuation is not None and self.uncertified_steps < v3.LAST_CERT_MAX_STEPS:
    out, plan, why = continuation[0].copy(), self.plan[1:].copy(), "last certificate"
    self.uncertified_steps += 1
    chosen_clearance, template_name = float(cont_clear), "continuation"
else:
    latest = first.max(axis=1)
    chosen = int(np.lexsort((-clear.max(axis=1), -latest))[0])
    if latest[chosen] - latest[0] < self._hold_back_gain_s():
        return self._pass_checked(env, action, margin, "no escape", None, diagnostics)
    out, plan, why = candidates[chosen].copy(), None, "hold back"
    chosen_clearance = float(clear[chosen].max())
```

</details>

**Committing.** The layer enters recovery mode with the chosen plan stored; a brake is requested from the
environment (`env._v2_brake`) for this step only; the rudder model advances with the issued rudder; the
decision and its diagnostics go to `self.last`.

<details>
<summary>Source: <code>SafetyFilterV6._filter</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v6.py#L293"><code>static_dynamic_obstacles/src/safety_v6.py</code></a>, lines 293–319 (27 lines)</summary>

```python
if why != "last certificate":
    self.uncertified_steps = 0

self.mode, self.plan = "recovery", plan
brake = bool(np.isnan(out[1]))
env._v2_brake = brake
if brake:
    out[1] = -1.0
out = out.astype(np.float32)
self.actuators.issue(env, float(out[0]))
# NaN becomes policy-space throttle -1 for transport, but full astern
# still changes propulsion when the policy already requested its floor.
changed = brake or not np.allclose(out, action)
self.last = {
    "mode": "recovery", "why": why,
    "policy_margin": round(float(margin[0]), 2),
    "best_margin": round(float(margin[~is_brake].max()), 2),
    "checked_clearance": chosen_clearance,
    "recovery_template": template_name,
    "changed": bool(changed), "brake": brake, "chosen": out.tolist(),
    "recovery_steps": self.recovery_steps,
    "uncertified_steps": self.uncertified_steps,
    "nominal_plan_retained": False,
    "plan_steps": 0 if self.plan is None else len(self.plan),
    **diagnostics,
}
return out, bool(changed)
```

</details>

---

## 8. Versions 7 to 16

Each version adds an option to V6's decision or to its perception; all options listed are on in E1
unless marked off.

| Version | Addition | In E1 |
| --- | --- | --- |
| V7 | **policy-prefix repair**: before an override, the proposed plan's first command is replaced by the policy's and the plan rechecked; if it passes with the trigger margin, the policy keeps control ("policy prefix repaired"). A risk monitor records evidence only | on |
| V8 | **hold-back disabled**: replacing the policy's command with one that only delays the first contact rescued 3 episodes and broke 8 at first fire | on |
| V9 | the policy keeps control when its command with the proposal's backup passes and has at least the proposal's clearance ("policy margin dominates"); target turn-rate hypotheses | on; turn rate 0 (off) |
| V10 | the policy keeps control when only its plan passes ("feasible policy backup") or it has the larger clearance | on |
| V11 | **track admission and persistence** (`safety_track_persistence.py`): a target is admitted from coherent translation of both hull ends over three nearly full-length clusters, and kept for up to 8 s through partial visibility or a lost tracker ID | on |
| V13 | **partial-hull continuity** (`safety_consistent_tracks.py`): a partly seen hull constrains the predicted centre to an interval; one representation per raw track ID | on |
| V14 | the persistent estimate is preferred whenever that track ID has a valid anchor | on |
| V15 | **conditional policy-prefix search** (`safety_policy_prefix.py`): only the first 0.5 s decision is fixed to the policy's command and the backup is searched, when the parent proposal fails or passes below the trigger margin ("policy prefix searched") | on |
| V16 | **motion-axis hull geometry** (`safety_motion_axis.py`): for a moving partial hull, the centre is placed along the measured course after coherent translation and beam-extent checks | on |

The perception adapters wrap one another, so the snapshot every decision reads is built in this order:

```text
classical Perception → SafetyPerception (free-space memory, V4) → provisional tracks (V6)
  → TrackPersistencePerception (V11) → ConsistentTrackPerception (V13)
  → PreferredPersistentPerception (V14) → MotionAxisPerception (V16)
```

None of them changes the shared tracker, the policy's observation or the encounter classification; they
change only what the safety prediction sees.

**`SafetyFilterV8` and `SafetyFilterV16`**

V16 wraps the perception in the motion-axis adapter and records its statistics with each decision.

<a id="safety_v8.SafetyFilterV8"></a>

### `class SafetyFilterV8`

V7 with the hold-back fallback disabled.

<sub>Source: [`static_dynamic_obstacles/src/safety_v8.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v8.py#L33), lines 33–37</sub>

```python
class SafetyFilterV8(v7.SafetyFilterV7):
    """V7 with the hold-back fallback disabled."""

    def _hold_back_gain_s(self):
        return math.inf
```

<a id="safety_v16.SafetyFilterV16"></a>

### `class SafetyFilterV16`

The layer with obstacle points placed along the measured motion.

```python
class SafetyFilterV16(motion_axis_geometry=None, **v15_options)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `motion_axis_geometry` | `None` | place the points along the measured motion; None takes the module's setting |
| `**v15_options` |  | options of the earlier versions |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v16.py#L18"><code>static_dynamic_obstacles/src/safety_v16.py</code></a>, lines 18–35 (18 lines)</summary>

```python
class SafetyFilterV16(v15.SafetyFilterV15):
    def __init__(self, *, motion_axis_geometry=None, **v15_options):
        super().__init__(**v15_options)
        self.motion_axis_geometry = (MOTION_AXIS_GEOMETRY if motion_axis_geometry is None
                                     else bool(motion_axis_geometry))
        self.motion_axis_perception = None
        if self.motion_axis_geometry:
            self.motion_axis_perception = MotionAxisPerception(self.perception)
            self.perception = self.motion_axis_perception
        # Keep self.track_persistence pointing to the inner V14 adapter: inherited
        # filter diagnostics read it directly after the outer snapshot returns.

    def _filter(self, env, action):
        result = super()._filter(env, action)
        self.last["v16_motion_axis_geometry"] = self.motion_axis_geometry
        self.last["motion_axis_geometry"] = (copy.deepcopy(self.motion_axis_perception.last_motion_axis_stats)
            if self.motion_axis_perception is not None else {})
        return result
```

</details>

---

## 9. The emergency-stop detector (`safety_estop.py`, `safety_v20_contingency.py`)

The detector acts only at a decision where V16 has **no checked plan** (`last certificate` or
`no escape`). There it asks whether every way out is predicted to end in contact.

### 9.1 Settings

The window is 1.5 s by default and 2.5 s for the boundary-and-targets trigger (E1). The true hull is
used here (no inflation, no margins): "certain contact" means physical contact.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L28"><code>static_dynamic_obstacles/src/safety_estop.py</code></a>, lines 28–40 (13 lines)</summary>

```python
# Contact predicted within this time triggers the stop
ESTOP_WINDOW_S = 1.5
# The trigger that looks at the boundary and the targets only
BOUNDARY_TARGET_OPTIONS = {"estop_window_s": 2.5, "use_static_points": False}
MAX_WINDOW_S = 6.0
TRUE_HALF_L = 0.5 * ship.VESSEL_LENGTH
TRUE_HALF_W = 0.5 * ship.VESSEL_WIDTH
CHUNK_COLUMNS = 256
# Hazards overlapping the hull at the current estimate are estimation errors.
EXCLUDE_CURRENT_OVERLAPS = False
# Remembered static LiDAR points in the contact check. The map boundary and
# target tracks are always checked.
USE_STATIC_POINTS = True
```

</details>

### 9.2 What is rolled out

**`tails` and `extended_tails`**

The continuation tails after the first command: stop at once with three rudders; turn (four rudders, at
cruise or ceiling, for 0.5 to 3 s) then stop; turn, continue at cruise for 0 to 6 s, then stop (with
traffic, stopping where a target will pass is not safe, so continuing first lets it pass).

<a id="safety_v20_contingency.tails"></a>

#### `tails()`

The 43 contingency tails, shape (43, decisions - 1, 2), from decision 1 on.

```python
tails(decisions=DECISIONS) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decisions` | `int` | `DECISIONS` | length of the prediction in decisions of 0.5 s |

**Returns** `np.ndarray`

**Used by** [`extended_tails`](#safety_v20_contingency.extended_tails)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L64"><code>static_dynamic_obstacles/src/safety_v20_contingency.py</code></a>, lines 64–78 (15 lines)</summary>

```python
def tails(decisions: int = DECISIONS) -> np.ndarray:
    """The 43 contingency tails, shape (43, decisions - 1, 2), from decision 1 on."""
    length = decisions - 1
    rows = []
    for rudder in STOP_RUDDERS:
        tail = np.tile((0.0, np.nan), (length, 1))
        tail[0, 0] = rudder
        rows.append(tail)
    for rudder in TURN_RUDDERS:
        for throttle in TURN_THROTTLES:
            for n in TURN_DECISIONS:
                tail = np.tile((0.0, np.nan), (length, 1))
                tail[:n] = (rudder, throttle)
                rows.append(tail)
    return np.asarray(rows, dtype=float)
```

</details>

<a id="safety_v20_contingency.extended_tails"></a>

#### `extended_tails()`

Stop tails plus turn-then-cruise-then-stop tails, (71, decisions - 1, 2).

```python
extended_tails(decisions=DECISIONS) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `decisions` | `int` | `DECISIONS` | length of the prediction in decisions of 0.5 s |

**Returns** `np.ndarray`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L84"><code>static_dynamic_obstacles/src/safety_v20_contingency.py</code></a>, lines 84–104 (21 lines)</summary>

```python
def extended_tails(decisions: int = DECISIONS) -> np.ndarray:
    """Stop tails plus turn-then-cruise-then-stop tails, (71, decisions - 1, 2).

    With traffic, stopping where a constant-velocity target will pass is not a
    safe terminal; continuing at cruise for 0-6 s after an optional turn lets
    the target pass before the stop (fail-safe manoeuvres that continue before
    braking, as in Pek et al. 2020, https://doi.org/10.1038/s42256-020-0225-y).
    The first three rows are the immediate-stop tails of `tails()`.
    """
    length = decisions - 1
    rows = list(tails(decisions)[:len(STOP_RUDDERS)])
    for rudder in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for n in (1, 2, 4, 6):
            if rudder == 0.0 and n > 1:
                continue
            for cruise in (0, 4, 8, 12):
                tail = np.tile((0.0, np.nan), (length, 1))
                tail[:n] = (rudder, 0.0)
                tail[n:n + cruise] = (0.0, 0.0)
                rows.append(tail)
    return np.asarray(rows, dtype=float)
```

</details>

**`continuation_bank` and `sequences`**

The bank, cut to the window: hold the first command throughout, the stop tails and the turn-cruise-stop
tails. Every first command is combined with every tail.

<a id="safety_estop.continuation_bank"></a>

#### `continuation_bank()`

(tails, decisions - 1, 2): stop, turn-then-stop and turn-cruise-stop tails, truncated.

```python
continuation_bank(decisions) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `decisions` | `int` | length of the prediction in decisions of 0.5 s |

**Returns** `np.ndarray`

**Used by** [`sequences`](#safety_estop.sequences)

<sub>Source: [`static_dynamic_obstacles/src/safety_estop.py`](../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L43), lines 43–51</sub>

```python
def continuation_bank(decisions: int) -> np.ndarray:
    """(tails, decisions - 1, 2): stop, turn-then-stop and turn-cruise-stop tails, truncated.

    A NaN rudder marks "hold the first command" and is filled per sequence.
    """
    stop = sc.TAILS[:, :decisions - 1]
    cruise = sc.EXTENDED_TAILS[len(sc.STOP_RUDDERS):, :decisions - 1]
    hold = np.full((1, decisions - 1, 2), np.nan)
    return np.concatenate([hold, stop, cruise], axis=0)
```

<a id="safety_estop.sequences"></a>

#### `sequences()`

Combine every first command with every way to go on.

```python
sequences(first_commands, decisions) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `first_commands` |  | commands to try in the first decision, each (rudder, throttle) |
| `decisions` | `int` | length of the prediction in decisions of 0.5 s |

**Returns** `np.ndarray` – the command sequences, (first commands x tails, decisions, 2)

**Used by** [`escape_time`](#safety_estop.escape_time), [`safety_v21.collision_escape_time`](#safety_v21.collision_escape_time)

<sub>Source: [`static_dynamic_obstacles/src/safety_estop.py`](../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L54), lines 54–64</sub>

```python
def sequences(first_commands, decisions: int) -> np.ndarray:
    first = np.asarray(first_commands, dtype=float).reshape(-1, 2)
    bank = continuation_bank(decisions)
    seqs = np.empty((len(first) * len(bank), decisions, 2))
    for i, command in enumerate(first):
        block = slice(i * len(bank), (i + 1) * len(bank))
        seqs[block, 0] = command
        tails = bank.copy()
        tails[0] = command                      # hold the first command throughout
        seqs[block, 1:] = tails
    return seqs
```

The two reverse-thrust models: **weak** (V2's: a quarter of the forward law after 0.75 s) and **strong**
(the simulator's: half, without delay).

<sub>Source: [`static_dynamic_obstacles/src/safety_v20_contingency.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L57), lines 57–58</sub>

```python
WEAK = (v2.BRAKE_EFFICIENCY, v2.BRAKE_DELAY_S)          # 0.25, 0.75 s
STRONG = (ship.REVERSE_THRUST_EFFICIENCY, 0.0)          # simulator assumption 0.5, no delay
```

<a id="safety_v20_contingency.rollout_states"></a>

#### `rollout_states()`

`safety_prediction.rollout_seq` returning the full state, with the current state as sample 0.

```python
rollout_states(snap, actuators, sequences, efficiency, delay_s) -> StateRollout
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |
| `actuators` | the rudder's present state and its commands on the way (`Actuators`) |
| `sequences` | commands to simulate, (n, decisions, 2); a throttle of NaN is full astern |
| `efficiency` | share of the astern thrust that is effective |
| `delay_s` | delay before the astern thrust acts [s] |

**Returns** `StateRollout`

**How it works**

The same prediction as V2's rollout (identified model, rudder model, 0.125 s step, the braking law),
returning the full state with the current state as sample 0.

**Used by** [`safety_estop.escape_time`](#safety_estop.escape_time), `safety_v20.SafetyFilterV20._observed_free`, `ContingencyChecker.evaluate`, [`safety_v21.collision_escape_time`](#safety_v21.collision_escape_time)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L138"><code>static_dynamic_obstacles/src/safety_v20_contingency.py</code></a>, lines 138–182 (45 lines)</summary>

```python
def rollout_states(snap, actuators, sequences, efficiency, delay_s) -> StateRollout:
    """`safety_prediction.rollout_seq` returning the full state, with the current state as sample 0.

    Same identified parameters, actuator history, 0.125 s step and operator-split
    braking as the inherited predictors, so a contingency is checked with the
    model V16 uses for its own plans. `efficiency` and `delay_s` may be scalars
    or per-column arrays, so both reverse models can share one vectorised call.
    """
    sequences = np.asarray(sequences, dtype=float)
    n, decisions = sequences.shape[:2]
    state = np.zeros((7, n))
    state[:4] = np.array([max(0.0, snap.u), snap.v, snap.r, snap.heading])[:, None]
    state[4] = actuators.servo
    state[5], state[6] = snap.x, snap.y
    params = {key: np.full(n, value) for key, value in cc.IDENTIFIED.items()}
    pending = ([np.full(n, value) for value in actuators.buffer]
               if actuators.buffer is not None else None)
    samples = decisions * cc.SUBSTEPS + 1
    pos = np.empty((samples, n, 2))
    hdg, uu, vv, rr, sv = (np.empty((samples, n)) for _ in range(5))
    pos[0], hdg[0], uu[0], vv[0], rr[0], sv[0] = state[5:7].T, state[3], state[0], state[1], state[2], state[4]
    unit = ship.braking_thrust(v2.ASTERN_RPM, efficiency=1.0) / ship.M11
    deceleration = np.broadcast_to(np.asarray(efficiency, dtype=float) * unit, (n,))
    delay_s = np.broadcast_to(np.asarray(delay_s, dtype=float), (n,))
    brake_since = np.full(n, np.inf)
    sample = 0
    for decision in range(decisions):
        control = sequences[:, decision]
        rpm = v2._rpm(control[:, 1])
        rudder = -cc.MAX_RUDDER_RAD * control[:, 0]
        braking = rpm < 0.0
        if pending is None:
            pending = [rudder.copy() for _ in range(cc.DELAY_STEPS)]
        for _ in range(cc.SUBSTEPS):
            pending.append(rudder)
            state = cc.dyn.rk4_step(state, np.maximum(rpm, 0.0), pending.pop(0), params, cc.PRED_DT)
            now = (sample + 1) * cc.PRED_DT
            brake_since = np.where(braking, np.minimum(brake_since, now), np.inf)
            active = braking & (now - brake_since >= delay_s)
            if active.any():
                state[0] = np.where(active, np.maximum(0.0, state[0] - deceleration * cc.PRED_DT), state[0])
            sample += 1
            pos[sample] = state[5:7].T
            hdg[sample], uu[sample], vv[sample], rr[sample], sv[sample] = state[3], state[0], state[1], state[2], state[4]
    return StateRollout(cc.PRED_DT * np.arange(samples), pos, hdg, uu, vv, rr, sv)
```

</details>

### 9.3 Contact

**`true_point_clearance`, `corners_outside`, `corners` and `inside_polygon`**

Contact with a static point (signed rectangle distance below zero), with the boundary (a hull corner
outside the map polygon), or with a target (separating-axis gap below zero at constant velocity).

<a id="safety_estop.true_point_clearance"></a>

#### `true_point_clearance()`

Distance from the true (uninflated) hull rectangle to the nearest point, (K, n).

```python
true_point_clearance(positions, headings, points)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `positions` | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | predicted own headings, (K, n) [rad] |
| `points` | obstacle points of the scan, (P, 2) [m] |

**Returns** the distance [m], (K, n)

**Used by** `current_overlap_free`, [`first_contact_times`](#safety_estop.first_contact_times)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L67"><code>static_dynamic_obstacles/src/safety_estop.py</code></a>, lines 67–84 (18 lines)</summary>

```python
def true_point_clearance(positions, headings, points):
    """Distance from the true (uninflated) hull rectangle to the nearest point, (K, n)."""
    K, n = headings.shape
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(points):
        return np.full((K, n), np.inf)
    centre = positions.reshape(-1, 2)
    lo, hi = centre.min(axis=0) - (TRUE_HALF_L + 1.0), centre.max(axis=0) + (TRUE_HALF_L + 1.0)
    points = points[np.all((points >= lo) & (points <= hi), axis=1)]
    if not len(points):
        return np.full((K, n), np.inf)
    rel = points[None, None, :, :] - positions[:, :, None, :]
    s, c = np.sin(headings)[..., None], np.cos(headings)[..., None]
    lon = np.abs(rel[..., 0] * s + rel[..., 1] * c) - TRUE_HALF_L
    lat = np.abs(rel[..., 0] * c - rel[..., 1] * s) - TRUE_HALF_W
    outside = np.hypot(np.maximum(lon, 0.0), np.maximum(lat, 0.0))
    inside = np.minimum(np.maximum(lon, lat), 0.0)
    return np.min(outside + inside, axis=-1)
```

</details>

<a id="safety_estop.corners_outside"></a>

#### `corners_outside()`

True where any true-hull corner lies outside the map polygon, (K, n).

```python
corners_outside(positions, headings, edges_a) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `positions` | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | predicted own headings, (K, n) [rad] |
| `edges_a` | start of every edge of the map polygon, (E, 2) [m] |

**Returns** `np.ndarray`

**Used by** [`first_contact_times`](#safety_estop.first_contact_times)

<sub>Source: [`static_dynamic_obstacles/src/safety_estop.py`](../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L87), lines 87–90</sub>

```python
def corners_outside(positions, headings, edges_a) -> np.ndarray:
    """True where any true-hull corner lies outside the map polygon, (K, n)."""
    pts = sc.corners(positions, headings, TRUE_HALF_L, TRUE_HALF_W)
    return ~sc.inside_polygon(pts, edges_a).all(axis=-1)
```

<a id="safety_v20_contingency.corners"></a>

#### `corners()`

Inflated hull corners, (..., 4, 2).

```python
corners(positions, headings, half_l=cc.HALF_L, half_w=cc.HALF_W) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `positions` | `np.ndarray` |  | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | `np.ndarray` |  | predicted own headings, (K, n) [rad] |
| `half_l` | `float` | `cc.HALF_L` | half the hull length [m] |
| `half_w` | `float` | `cc.HALF_W` | half the hull width [m] |

**Returns** `np.ndarray`

**Used by** [`safety_estop.corners_outside`](#safety_estop.corners_outside), `signed_corner_clearance`, `observed_free_fraction`, [`safety_v21.collision_contact_times`](#safety_v21.collision_contact_times)

<sub>Source: [`static_dynamic_obstacles/src/safety_v20_contingency.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L201), lines 201–208</sub>

```python
def corners(positions: np.ndarray, headings: np.ndarray, half_l: float = cc.HALF_L,
            half_w: float = cc.HALF_W) -> np.ndarray:
    """Inflated hull corners, (..., 4, 2)."""
    fwd = np.stack([np.sin(headings), np.cos(headings)], axis=-1)
    stbd = np.stack([np.cos(headings), -np.sin(headings)], axis=-1)
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=float)
    return (positions[..., None, :] + signs[:, 0, None] * half_l * fwd[..., None, :]
            + signs[:, 1, None] * half_w * stbd[..., None, :])
```

<a id="safety_v20_contingency.inside_polygon"></a>

#### `inside_polygon()`

Point-in-polygon for the map polygon whose vertices are `edges_a` in order.

```python
inside_polygon(points, edges_a) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | obstacle points of the scan, (P, 2) [m] |
| `edges_a` | `np.ndarray` | start of every edge of the map polygon, (E, 2) [m] |

**Returns** `np.ndarray`

**Used by** [`safety_estop.corners_outside`](#safety_estop.corners_outside), `signed_corner_clearance`, [`safety_v21.collision_contact_times`](#safety_v21.collision_contact_times)

<sub>Source: [`static_dynamic_obstacles/src/safety_v20_contingency.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v20_contingency.py#L211), lines 211–215</sub>

```python
def inside_polygon(points: np.ndarray, edges_a: np.ndarray) -> np.ndarray:
    """Point-in-polygon for the map polygon whose vertices are `edges_a` in order."""
    shape = points.shape[:-1]
    path = _PolygonPath(np.asarray(edges_a, dtype=float))
    return path.contains_points(points.reshape(-1, 2)).reshape(shape)
```

<a id="safety_estop.first_contact_times"></a>

#### `first_contact_times()`

First sample time of predicted physical contact per column; inf if none.

```python
first_contact_times(
    snap, ro, exclude_current_overlaps=EXCLUDE_CURRENT_OVERLAPS,
    use_static_points=USE_STATIC_POINTS) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `snap` |  |  | what the vessel sees now (`Snapshot`) |
| `ro` |  |  | the predicted trajectories (`Rollout`) |
| `exclude_current_overlaps` | `bool` | `EXCLUDE_CURRENT_OVERLAPS` | ignore an obstacle that already overlaps the hull, as an error of the estimate |
| `use_static_points` | `bool` | `USE_STATIC_POINTS` | count the scan points as obstacles |

**Returns** `np.ndarray`

**How it works**

The first predicted contact time of each sequence, or $\infty$.

**Used by** [`escape_time`](#safety_estop.escape_time)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L109"><code>static_dynamic_obstacles/src/safety_estop.py</code></a>, lines 109–134 (26 lines)</summary>

```python
def first_contact_times(snap, ro, exclude_current_overlaps: bool = EXCLUDE_CURRENT_OVERLAPS,
                        use_static_points: bool = USE_STATIC_POINTS) -> np.ndarray:
    """First sample time of predicted physical contact per column; inf if none.

    With ``exclude_current_overlaps`` a hazard that already overlaps the true
    hull at the current estimated pose is treated as an estimation error and
    left out: static points inside the hull, a polygon that already excludes a
    hull corner, and target hulls that already overlap.
    """
    points = snap.points if use_static_points else np.empty((0, 2))
    points = current_overlap_free(snap, points) if exclude_current_overlaps else points
    contact = true_point_clearance(ro.positions, ro.headings, points) < 0.0
    poly = np.asarray(snap.edges_a, dtype=float)
    if poly.ndim == 2 and len(poly) >= 3:
        outside = corners_outside(ro.positions, ro.headings, poly)
        if not (exclude_current_overlaps and outside[0].any()):
            contact |= outside
    for track in snap.tracks:
        future = track.position + ro.times[:, None] * track.velocity
        gap = hull_separation(ro.positions, ro.headings, future[:, None, :], track.heading, margin=0.0)
        if exclude_current_overlaps and (gap[0] < 0.0).any():
            continue
        contact |= gap < 0.0
    hit = contact.any(axis=0)
    first = np.argmax(contact, axis=0)
    return np.where(hit, ro.times[first], np.inf)
```

</details>

### 9.4 The escape time and the stop

<a id="safety_estop.escape_time"></a>

#### `escape_time()`

T*: the longest predicted time before contact over all candidate sequences.

```python
escape_time(
    snap, actuators, first_commands, window_s=MAX_WINDOW_S, exclude_current_overlaps=None,
    use_static_points=None) -> tuple
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `snap` |  |  | what the vessel sees now (`Snapshot`) |
| `actuators` |  |  | the rudder's present state and its commands on the way (`Actuators`) |
| `first_commands` |  |  | commands to try in the first decision, each (rudder, throttle) |
| `window_s` | `float` | `MAX_WINDOW_S` | length of the prediction [s] |
| `exclude_current_overlaps` | `bool` | `None` | ignore an obstacle that already overlaps the hull, as an error of the estimate |
| `use_static_points` | `bool` | `None` | count the scan points as obstacles |

**Returns** `tuple` – the longest time before contact [s] (inf when contact is avoided), and details for the log

**How it works**

For each sequence the contact time is the **later** of the two reverse models' (a sequence without astern
does not depend on the model). The **escape time** is the longest over all sequences:

$$T^* = \max_{\text{sequences } s}\ \max_{m \in \{\text{weak},\text{strong}\}} t_{contact}(s, m).$$

$T^* = \infty$ when some sequence avoids contact for the whole window.

**Used by** `EmergencyStopMixin._filter`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L137"><code>static_dynamic_obstacles/src/safety_estop.py</code></a>, lines 137–163 (27 lines)</summary>

```python
def escape_time(snap, actuators, first_commands, window_s: float = MAX_WINDOW_S,
                exclude_current_overlaps: bool = None, use_static_points: bool = None) -> tuple:
    """T*: the longest predicted time before contact over all candidate sequences.

    Each sequence's time is the later of its two reverse-model contact times
    (sequences without astern thrust do not depend on the model). Returns
    (T*, details); T* is inf when some sequence avoids contact for the window.
    """
    decisions = int(math.ceil(window_s / 0.5))
    seqs = sequences(first_commands, decisions)
    braking = np.isnan(seqs[:, :, 1]).any(axis=1)
    best = np.full(len(seqs), -np.inf)
    for efficiency, delay in (sc.WEAK, sc.STRONG):
        columns = np.arange(len(seqs)) if efficiency == sc.WEAK[0] else np.flatnonzero(braking)
        for start in range(0, len(columns), CHUNK_COLUMNS):
            cols = columns[start:start + CHUNK_COLUMNS]
            ro = sc.rollout_states(snap, actuators, seqs[cols], efficiency, delay)
            keep = ro.times <= window_s + 1e-9
            ro = sc.StateRollout(ro.times[keep], ro.positions[keep], ro.headings[keep], ro.u[keep],
                                 ro.v[keep], ro.r[keep], ro.servo[keep])
            best[cols] = np.maximum(best[cols], first_contact_times(
                snap, ro, EXCLUDE_CURRENT_OVERLAPS if exclude_current_overlaps is None
                else bool(exclude_current_overlaps),
                USE_STATIC_POINTS if use_static_points is None else bool(use_static_points)))
    i = int(np.argmax(best))
    return float(best[i]), {"sequences": int(len(seqs)), "best_sequence_first_command": seqs[i, 0].tolist(),
                            "best_sequence_index": i}
```

</details>

<a id="safety_estop.EmergencyStopMixin"></a>

#### `class EmergencyStopMixin`

Commit to a permanent centred full-astern stop when contact is predicted certain.

```python
class EmergencyStopMixin(estop_window_s=None, use_static_points=None, **options)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `estop_window_s` | `None` | length of the contact prediction [s]; None takes `ESTOP_WINDOW_S` |
| `use_static_points` | `None` | count the scan points as obstacles; None takes the module's setting |
| `**options` |  | options of the filter below |

**How it works**

- Once committed, every later decision is the stop: rudder centred, throttle −1 with the brake flag,
  plan cleared.
- Otherwise the wrapped filter decides first. An idle decision or a checked branch passes through.
- At an unchecked branch the first commands are the policy's, the one the filter issued, the 15-command
  grid and the three brakes. When $T^* \le$ window, every way out is predicted to collide within the
  window, and the stop is committed for the rest of the run.

The bank and model are finite, so "certain" means certain within them, not a proof.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_estop.py#L166"><code>static_dynamic_obstacles/src/safety_estop.py</code></a>, lines 166–221 (56 lines)</summary>

```python
class EmergencyStopMixin:
    """Commit to a permanent centred full-astern stop when contact is predicted certain."""

    def __init__(self, *, estop_window_s=None, use_static_points=None, **options):
        super().__init__(**options)
        self.estop_use_static_points = (USE_STATIC_POINTS if use_static_points is None
                                        else bool(use_static_points))
        window = ESTOP_WINDOW_S if estop_window_s is None else estop_window_s
        if window is None or not math.isfinite(float(window)) or not 0.0 < float(window) <= MAX_WINDOW_S:
            raise ValueError("estop_window_s must be in (0, MAX_WINDOW_S]")
        self.estop_window_s = float(window)
        self.estop_committed_decision = None
        self._estop_decisions = 0

    def _stop(self, env, before):
        self.actuators = copy.deepcopy(before)
        self.actuators.issue(env, 0.0)
        env._v2_brake = True
        env.emergency_stop_committed = True
        self.plan = None
        return np.array([0.0, -1.0], dtype=np.float32)

    def _filter(self, env, action):
        self._estop_decisions += 1
        before = copy.deepcopy(self.actuators)
        if self.estop_committed_decision is not None:
            out = self._stop(env, before)
            self.last = {"why": "emergency stop", "mode": "emergency stop",
                         "estop_committed_decision": self.estop_committed_decision}
            return out, True
        out, changed = super()._filter(env, action)
        why = self.last.get("why", v20.IDLE)
        if why == v20.IDLE or why in v20.CHECKED_BRANCHES:
            return out, changed
        snap = getattr(self, "_observer_snapshot", None)
        if snap is None or bool(getattr(env, "command_rate_limit", False)):
            self.last["estop_skipped"] = "no snapshot" if snap is None else "command limit"
            return out, changed
        started = time.perf_counter()
        sac = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
        brake = bool(getattr(env, "_v2_brake", False))
        issued = np.array([float(out[0]), np.nan if brake else float(out[1])])
        grid = [(r, t) for r in v2.RUDDERS for t in v2.THROTTLES] + [(r, np.nan) for r in v2.BRAKE_RUDDERS]
        firsts = np.vstack([sac[None], issued[None], np.asarray(grid, dtype=float)])
        t_star, details = escape_time(snap, before, firsts,
                                      use_static_points=self.estop_use_static_points)
        self.last.update(estop_t_star=t_star, estop_window_s=self.estop_window_s,
                         estop_use_static_points=self.estop_use_static_points,
                         estop_seconds=time.perf_counter() - started, estop_details=details)
        if t_star <= self.estop_window_s:
            self.estop_committed_decision = self._estop_decisions
            out = self._stop(env, before)
            self.last.update(why="emergency stop", mode="emergency stop", estop_v16_why=why,
                             estop_committed_decision=self.estop_committed_decision, changed=True)
            return out, True
        return out, changed
```

</details>

---

## 10. V21 and E1 (`safety_v21.py`)

### 10.1 The V21 options

V21 adds a braking fallback, graded buffers and two perception corrections. **All four are off in E1**
(`braking_fallback=False` is passed; the others default to off), which reproduces V16's decisions.

<sub>Source: [`static_dynamic_obstacles/src/safety_v21.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L57), lines 57–65</sub>

```python
BRAKING_FALLBACK = True
GRADED_BUFFERS = False
SCORED_BOUNDARY = False
TRACK_TRAIL = False
FALLBACK_BRANCHES = ("no escape",)
LABEL = "braking fallback"
GRADED_LABEL = "graded buffers"
# (name, scale of the extra gaps, terminal run-out) tried in order after the full checker.
GRADED_LEVELS = (("no run-out", 1.0, False), ("half gaps", 0.5, False), ("no gaps", 0.0, False))
```

<a id="safety_v21.SafetyFilterV21.__init__"></a>

#### `SafetyFilterV21.__init__()`

Set the four additions of this version; E1 has all four off.

```python
SafetyFilterV21.__init__(
    braking_fallback=None, graded_buffers=None, scored_boundary=None, track_trail=None,
    fallback_branches=None, **v16_options)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `braking_fallback` | `None` | at `no escape`, search again with braking allowed |
| `graded_buffers` | `None` | at `no escape`, search again with smaller distances |
| `scored_boundary` | `None` | use the boundary as the collision test sees it |
| `track_trail` | `None` | drop scan points left behind by a moving target |
| `fallback_branches` | `None` | results of the check that start the fallback |
| `**v16_options` |  | options of the earlier versions |

**Raises** `ValueError`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L69"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 69–86 (18 lines)</summary>

```python
def __init__(self, *, braking_fallback=None, graded_buffers=None, scored_boundary=None, track_trail=None,
             fallback_branches=None, **v16_options):
    super().__init__(**v16_options)
    self.braking_fallback = BRAKING_FALLBACK if braking_fallback is None else bool(braking_fallback)
    self.graded_buffers = GRADED_BUFFERS if graded_buffers is None else bool(graded_buffers)
    self.scored_boundary = SCORED_BOUNDARY if scored_boundary is None else bool(scored_boundary)
    self.track_trail = TRACK_TRAIL if track_trail is None else bool(track_trail)
    # Outermost wrappers: every V16 decision, and the fallback, read the corrected snapshot.
    if self.scored_boundary:
        from safety_v21_boundary import ScoredBoundaryPerception
        self.perception = ScoredBoundaryPerception(self.perception)
    if self.track_trail:
        from safety_v21_trail import TrailExclusionPerception
        self.perception = TrailExclusionPerception(self.perception)
    branches = FALLBACK_BRANCHES if fallback_branches is None else tuple(fallback_branches)
    if not set(branches) <= {"no escape", "last certificate"}:
        raise ValueError("fallback_branches must name unchecked V16 branches")
    self.fallback_branches = branches
```

</details>

<a id="safety_v21.SafetyFilterV21._filter"></a>

#### `SafetyFilterV21._filter()`

Check the action; try the fallback when no safe candidate was found.

```python
SafetyFilterV21._filter(env, action)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** the action to execute, and whether it was changed

**How it works**

With the fallback and graded buffers off, the fallback is never called, and the result is V16's.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L88"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 88–102 (15 lines)</summary>

```python
def _filter(self, env, action):
    out, changed = super()._filter(env, action)
    why = self.last.get("why", "idle")
    self.last["v21_braking_fallback"] = self.braking_fallback
    self.last["v21_graded_buffers"] = self.graded_buffers
    if self.track_trail:
        self.last["v21_trail"] = dict(getattr(self.perception, "last_trail", {}))
    if self.scored_boundary:
        self.last["v21_scored_boundary"] = True
    if (self.braking_fallback or self.graded_buffers) and why in self.fallback_branches:
        result = self._fallback(env, action, why)
        if result is not None:
            return result
        self.last["v21_fallback_found"] = False
    return out, changed
```

</details>

<a id="safety_v21.SafetyFilterV21._fallback"></a>

#### `SafetyFilterV21._fallback()`

Search again for a safe plan with braking or smaller distances.

```python
SafetyFilterV21._fallback(env, action, v16_why)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `action` | action in [-1, 1]: (rudder, throttle) |
| `v16_why` | the result of the check that failed |

**Returns** the action and whether it was changed, or None without a safe plan

**How it works**

For reference: at a `no escape` decision, the same candidate bank with braking included is checked from
the snapshot V16 used, and a passing plan is committed with V6's selection rule.

**Used by** [`SafetyFilterV21._filter`](#safety_v21.SafetyFilterV21._filter)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L104"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 104–165 (62 lines)</summary>

```python
def _fallback(self, env, action, v16_why):
    snap = getattr(self, "_observer_snapshot", None)
    before = getattr(self, "_observer_actuators", None)
    if snap is None or before is None:
        return None
    action = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
    traffic = any(np.hypot(*(t.position - snap.position)) < v2.ENGAGE_RANGE_M for t in snap.tracks)
    braking = self.braking_fallback or traffic
    rows = ([tuple(action)] + [(r, t) for r in v2.RUDDERS for t in v2.THROTTLES]
            + [tuple(self._rejoin(snap))] + ([(r, np.nan) for r in v2.BRAKE_RUDDERS] if braking else []))
    candidates = np.asarray(rows, dtype=float)
    templates = v4.recovery_templates([(r, np.nan if t is v2.BRAKE else t)
                                       for r, t in v2.RECOVERY if braking or t is not v2.BRAKE])
    count, nrec = len(candidates), len(templates)
    bank = v4.sequence_bank(candidates, templates)
    rollout = self._rollout(snap, copy.deepcopy(before), bank)
    levels = ([("checker", None)] if self.braking_fallback else []) + (
        [(name, (scale, terminal)) for name, scale, terminal in GRADED_LEVELS] if self.graded_buffers else [])
    for level, setting in levels:
        first, clear = (self._evaluate(snap, rollout) if setting is None
                        else evaluate_level(snap, rollout, *setting))
        first, clear = first.reshape(count, nrec), clear.reshape(count, nrec)
        ok = np.isinf(first)
        safe = ok.any(axis=1)
        if safe.any():
            break
    else:
        return None
    margin = np.where(ok, clear, -np.inf).max(axis=1)
    best_rec = np.argmax(np.where(ok, clear, -np.inf), axis=1)
    # V6's selection: the passing candidate closest to SAC within the room floor.
    pool = np.flatnonzero(safe)
    floor = min(v2.TRIGGER_MARGIN_M, float(margin[pool].max()) - v2.ROOM_SLACK_M)
    pool = pool[margin[pool] >= floor]
    throttle = np.where(np.isnan(candidates[pool, 1]), -1.5, candidates[pool, 1])
    score = (candidates[pool, 0] - action[0]) ** 2 + v2.W_THROTTLE * (throttle - action[1]) ** 2
    chosen = int(pool[np.argmin(score)])
    rec = int(best_rec[chosen])

    # Replace V16's command as V6 commits a checked plan; the actuator history
    # restarts from before V16 issued SAC's rudder.
    self.actuators = copy.deepcopy(before)
    self.mode, self.plan = "recovery", bank[chosen * nrec + rec].copy()
    self.uncertified_steps = 0
    out = candidates[chosen].copy()
    brake = bool(np.isnan(out[1]))
    env._v2_brake = brake
    if brake:
        out[1] = -1.0
    out = out.astype(np.float32)
    self.actuators.issue(env, float(out[0]))
    changed = brake or not np.allclose(out, action)
    self.last.update({
        "mode": "recovery", "why": LABEL if level == "checker" else GRADED_LABEL,
        "v21_level": level, "v21_replaced": v16_why, "v21_fallback_found": True,
        "changed": bool(changed), "brake": brake, "chosen": out.tolist(),
        "checked_clearance": float(margin[chosen]), "selection_floor": float(floor),
        "v21_plan_brakes": bool(np.isnan(self.plan[:, 1]).any()),
        "v21_safe_candidates": int(safe.sum()), "plan_steps": len(self.plan),
        "uncertified_steps": 0, "recovery_steps": self.recovery_steps,
    })
    return out, bool(changed)
```

</details>

**`_CheckedLabel` and `SafetyFilterV21E`**

A fallback plan passed the checker, so the stop detector sees it as the checked `brake` branch; the
original label is restored afterwards for the logs.

<a id="safety_v21._CheckedLabel"></a>

#### `class _CheckedLabel`

Presents a V21 fallback plan to the stop detector as the checked `brake` branch.

<sub>Source: [`static_dynamic_obstacles/src/safety_v21.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L196), lines 196–204</sub>

```python
class _CheckedLabel(SafetyFilterV21):
    """Presents a V21 fallback plan to the stop detector as the checked `brake` branch."""

    def _filter(self, env, action):
        out, changed = super()._filter(env, action)
        if self.last.get("why") in (LABEL, GRADED_LABEL):
            self.last["v21_why"] = self.last["why"]
            self.last["why"] = "brake"
        return out, changed
```

<a id="safety_v21.SafetyFilterV21E"></a>

#### `class SafetyFilterV21E`

V21 with the permanent emergency stop; a V21 fallback plan counts as checked (a plan that passes at any level also clears the detector's uninflated-hull contact test).

<sub>Source: [`static_dynamic_obstacles/src/safety_v21.py`](../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L207), lines 207–216</sub>

```python
class SafetyFilterV21E(estop.EmergencyStopMixin, _CheckedLabel):
    """V21 with the permanent emergency stop; a V21 fallback plan counts as checked (a plan
    that passes at any level also clears the detector's uninflated-hull contact test)."""

    def _filter(self, env, action):
        out, changed = super()._filter(env, action)
        restored = self.last.pop("v21_why", None)
        if restored and self.last.get("why") == "brake":
            self.last["why"] = restored
        return out, changed
```

### 10.2 The detector on the scored collision hull

The protocol detector of section 9 counts contact with the uninflated hull. The environment scores a
collision when the hull **inflated by 0.15 m** (`HULL_MARGIN`) meets an obstacle, the boundary or a
target's hull. E1's detector uses the inflated hull, so its "certain contact" is the contact the episode
would score.

**`_rect_point_clearance`, `collision_contact_times` and `collision_escape_time`**

As `first_contact_times` and `escape_time`, with the inflated half-sizes and the margin in the
separating-axis gap.

<a id="safety_v21._rect_point_clearance"></a>

#### `_rect_point_clearance()`

Distance from a rectangle of any size to the nearest scan point.

```python
_rect_point_clearance(positions, headings, points, half_l, half_w)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `positions` | predicted own positions, (K, n, 2) [m]: K times, n candidates |
| `headings` | predicted own headings, (K, n) [rad] |
| `points` | obstacle points of the scan, (P, 2) [m] |
| `half_l` | half the hull length [m] |
| `half_w` | half the hull width [m] |

**Returns** the distance [m], (K, n)

**Used by** [`collision_contact_times`](#safety_v21.collision_contact_times)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L231"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 231–247 (17 lines)</summary>

```python
def _rect_point_clearance(positions, headings, points, half_l, half_w):
    K, n = headings.shape
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(points):
        return np.full((K, n), np.inf)
    centre = positions.reshape(-1, 2)
    lo, hi = centre.min(axis=0) - (half_l + 1.0), centre.max(axis=0) + (half_l + 1.0)
    points = points[np.all((points >= lo) & (points <= hi), axis=1)]
    if not len(points):
        return np.full((K, n), np.inf)
    rel = points[None, None, :, :] - positions[:, :, None, :]
    s, c = np.sin(headings)[..., None], np.cos(headings)[..., None]
    lon = np.abs(rel[..., 0] * s + rel[..., 1] * c) - half_l
    lat = np.abs(rel[..., 0] * c - rel[..., 1] * s) - half_w
    outside = np.hypot(np.maximum(lon, 0.0), np.maximum(lat, 0.0))
    inside = np.minimum(np.maximum(lon, lat), 0.0)
    return np.min(outside + inside, axis=-1)
```

</details>

<a id="safety_v21.collision_contact_times"></a>

#### `collision_contact_times()`

First predicted scored-collision time per column (inflated own hull); inf if none.

```python
collision_contact_times(snap, ro, use_static_points) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `snap` |  | what the vessel sees now (`Snapshot`) |
| `ro` |  | the predicted trajectories (`Rollout`) |
| `use_static_points` | `bool` | count the scan points as obstacles |

**Returns** `np.ndarray`

**Used by** [`collision_escape_time`](#safety_v21.collision_escape_time)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L250"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 250–266 (17 lines)</summary>

```python
def collision_contact_times(snap, ro, use_static_points: bool) -> np.ndarray:
    """First predicted scored-collision time per column (inflated own hull); inf if none."""
    import safety_v20_contingency as sc
    from reference_controller import hull_separation
    half_l, half_w = estop.TRUE_HALF_L + cc.HULL_MARGIN, estop.TRUE_HALF_W + cc.HULL_MARGIN
    points = snap.points if use_static_points else np.empty((0, 2))
    contact = _rect_point_clearance(ro.positions, ro.headings, points, half_l, half_w) < 0.0
    poly = np.asarray(snap.edges_a, dtype=float)
    if poly.ndim == 2 and len(poly) >= 3:
        pts = sc.corners(ro.positions, ro.headings, half_l, half_w)
        contact |= ~sc.inside_polygon(pts, poly).all(axis=-1)
    for track in snap.tracks:
        future = track.position + ro.times[:, None] * track.velocity
        contact |= hull_separation(ro.positions, ro.headings, future[:, None, :], track.heading,
                                   margin=cc.HULL_MARGIN) < 0.0
    hit = contact.any(axis=0)
    return np.where(hit, ro.times[np.argmax(contact, axis=0)], np.inf)
```

</details>

<a id="safety_v21.collision_escape_time"></a>

#### `collision_escape_time()`

safety_estop.escape_time with the scored collision geometry.

```python
collision_escape_time(snap, actuators, first_commands, window_s, use_static_points)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `snap` | what the vessel sees now (`Snapshot`) |
| `actuators` | the rudder's present state and its commands on the way (`Actuators`) |
| `first_commands` | commands to try in the first decision, each (rudder, throttle) |
| `window_s` | length of the prediction [s] |
| `use_static_points` | count the scan points as obstacles |

**Returns** the longest time before contact [s] (inf when contact is avoided), and details for the log

**Used by** `SafetyFilterV21EC._filter`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L269"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 269–288 (20 lines)</summary>

```python
def collision_escape_time(snap, actuators, first_commands, window_s, use_static_points):
    """safety_estop.escape_time with the scored collision geometry."""
    import math
    import safety_v20_contingency as sc
    decisions = int(math.ceil(window_s / 0.5))
    seqs = estop.sequences(first_commands, decisions)
    braking = np.isnan(seqs[:, :, 1]).any(axis=1)
    best = np.full(len(seqs), -np.inf)
    for efficiency, delay in (sc.WEAK, sc.STRONG):
        columns = np.arange(len(seqs)) if efficiency == sc.WEAK[0] else np.flatnonzero(braking)
        for start in range(0, len(columns), estop.CHUNK_COLUMNS):
            cols = columns[start:start + estop.CHUNK_COLUMNS]
            ro = sc.rollout_states(snap, actuators, seqs[cols], efficiency, delay)
            keep = ro.times <= window_s + 1e-9
            ro = sc.StateRollout(ro.times[keep], ro.positions[keep], ro.headings[keep], ro.u[keep],
                                 ro.v[keep], ro.r[keep], ro.servo[keep])
            best[cols] = np.maximum(best[cols], collision_contact_times(snap, ro, use_static_points))
    i = int(np.argmax(best))
    return float(best[i]), {"sequences": int(len(seqs)), "best_sequence_first_command": seqs[i, 0].tolist(),
                            "best_sequence_index": i, "geometry": "collision hull"}
```

</details>

<a id="safety_v21.SafetyFilterV21EC"></a>

#### `class SafetyFilterV21EC`

V21E whose detector predicts the scored collision (E1).

**How it works**

**The E1 decision.**

1. Count the decision; if the stop is committed, issue it.
2. Run the V21 decision (V16's in E1), with the checked label.
3. Idle or checked: issue it.
4. No snapshot, or the command rate limiter on: issue it, noting that the detector was skipped.
5. Otherwise compute $T^*$ over the policy's command, the issued command, the grid and the brakes, with
   static points excluded (E1), and commit the stop when $T^* \le 2.5$ s.

In shadow mode on the water the bridge clears the brake request and advances the rudder model with the
policy's command, so the layer decides and is logged without acting; its plan memory and stop commitment
remain its own.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/safety_v21.py#L291"><code>static_dynamic_obstacles/src/safety_v21.py</code></a>, lines 291–336 (46 lines)</summary>

```python
class SafetyFilterV21EC(SafetyFilterV21E):
    """V21E whose detector predicts the scored collision (E1).

    The decision logic is the protocol mixin's (safety_estop.EmergencyStopMixin._filter):
    only at a decision with no checked plan, the longest predicted time before contact
    over every first command and continuation is compared with the window; only the
    contact geometry differs."""

    def _filter(self, env, action):
        import time
        self._estop_decisions += 1
        before = copy.deepcopy(self.actuators)
        if self.estop_committed_decision is not None:
            out = self._stop(env, before)
            self.last = {"why": "emergency stop", "mode": "emergency stop",
                         "estop_committed_decision": self.estop_committed_decision}
            return out, True
        out, changed = super(estop.EmergencyStopMixin, self)._filter(env, action)   # V21, checked label
        why = self.last.get("why", "idle")
        restored = self.last.pop("v21_why", None)
        if why == "idle" or why in estop.v20.CHECKED_BRANCHES:
            if restored and why == "brake":
                self.last["why"] = restored
            return out, changed
        snap = getattr(self, "_observer_snapshot", None)
        if snap is None or bool(getattr(env, "command_rate_limit", False)):
            self.last["estop_skipped"] = "no snapshot" if snap is None else "command limit"
            return out, changed
        started = time.perf_counter()
        sac = np.clip(np.asarray(action, dtype=float).reshape(2), -1.0, 1.0)
        brake = bool(getattr(env, "_v2_brake", False))
        issued = np.array([float(out[0]), np.nan if brake else float(out[1])])
        grid = [(r, t) for r in v2.RUDDERS for t in v2.THROTTLES] + [(r, np.nan) for r in v2.BRAKE_RUDDERS]
        firsts = np.vstack([sac[None], issued[None], np.asarray(grid, dtype=float)])
        t_star, details = collision_escape_time(snap, before, firsts, self.estop_window_s,
                                                self.estop_use_static_points)
        self.last.update(estop_t_star=t_star, estop_window_s=self.estop_window_s,
                         estop_use_static_points=self.estop_use_static_points,
                         estop_seconds=time.perf_counter() - started, estop_details=details)
        if t_star <= self.estop_window_s:
            self.estop_committed_decision = self._estop_decisions
            out = self._stop(env, before)
            self.last.update(why="emergency stop", mode="emergency stop", estop_v16_why=why,
                             estop_committed_decision=self.estop_committed_decision, changed=True)
            return out, True
        return out, changed
```

</details>

---

## 11. Files not used by E1

| File | Content |
| --- | --- |
| `safety_v5.py` | ablations of V4 (one-decision commitment, soft recovery, feedback backups); not in the chain |
| `safety_v12.py` | track fallback on V11; V13 builds on V11 directly |
| `safety_v17.py`, `safety_v18.py`, `safety_v19.py` | V16 variants (fresh yaw observer, heading memory, source points) |
| `safety_v20.py`, `safety_v20_tubes.py` | the stop-terminal contingency certificate filter (V20); E1 uses only its rollout helpers |
| `safety_v21_boundary.py`, `safety_v21_trail.py` | V21's scored boundary and track-trail perception corrections (off in E1) |
| `safety_course_backup.py`, `safety_feedback.py`, `safety_recovery.py`, `safety_prediction.py`, `safety_hull_perception.py`, `safety_track_history.py`, `safety_track_fallback.py`, `safety_heading_memory.py`, `safety_source_points.py`, `safety_yaw_observer.py`, `safety_target_prediction.py` | options and ablations off in E1 (target prediction is imported, with turn rate 0) |

---

## 12. Glossary

| Term | Meaning |
| --- | --- |
| **candidate** | a first command the layer considers: the policy's, a grid command, the rejoin command or a brake |
| **checked branch** | a decision whose issued plan passed the check at that decision |
| **continuation** | the stored plan advanced by one decision, rechecked as a candidate |
| **E1** | the evaluated configuration: V21EC, 2.5 s window, boundary-and-targets trigger, no braking fallback |
| **escape time** $T^*$ | the latest predicted first contact over every candidate sequence and both reverse models |
| **inflated hull** | the hull enlarged by 0.15 m on each side, the geometry a collision is scored with |
| **margin** | the smallest predicted clearance of a passing plan |
| **plan** | a sequence of (rudder, throttle) commands per 0.5 s decision; NaN throttle is full astern |
| **recovery** | the manoeuvre after a candidate's commit time: turn, straighten, slow or brake |
| **recovery mode** | the state after an override, until the handback conditions hold |
| **rejoin command** | a line-of-sight course back to the path at cruise |
| **separating-axis gap** | the largest gap between the projections of two rectangles on their axes; positive means apart |
| **shadow mode** | the layer decides and is logged at every decision, but nothing it decides reaches the vessel |
| **snapshot** | the layer's view of one decision, from onboard estimates only |
| **trigger margin** | the clearance (0.15 m) the policy's command needs to pass untouched |
| **unchecked branch** | `last certificate` or `no escape`: the issued command did not pass the check |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/classical/common.py`**

| Name | Purpose |
| --- | --- |
| [`class Perception`](#common.Perception) | Builds one `Snapshot` per decision from onboard-available state only. |
| [`class Actuators`](#common.Actuators) | The controller's model of its own rudder: delay line, then servo. |
| [`point_clearance()`](#common.point_clearance) | Distance from the inflated own-hull rectangle to the nearest scan point. |
| [`boundary_clearance()`](#common.boundary_clearance) | Distance from the hull to the map polygon, (K, n), per edge along its normal. |
| [`target_gap()`](#common.target_gap) | SAT gap between the own hull and the track's hull at constant velocity, (K, n). |

**`static_dynamic_obstacles/src/safety_v2.py`**

| Name | Purpose |
| --- | --- |
| [`_rpm()`](#safety_v2._rpm) | Throttle to rpm-units; NaN (the brake marker) to full astern. |
| [`rollout()`](#safety_v2.rollout) | `classical.common.rollout` with reverse braking: columns whose rpm is negative coast on the identified dynamics and lose surge to `ship.braking_thrust`. |
| [`SafetyFilterV2._threat_in_reach()`](#safety_v2.SafetyFilterV2._threat_in_reach) | Is anything close enough for the check to be needed? |
| [`SafetyFilterV2._evaluate()`](#safety_v2.SafetyFilterV2._evaluate) | (time of first violation or inf, minimum clearance) per rollout column. |
| [`SafetyFilterV2.filter()`](#safety_v2.SafetyFilterV2.filter) | Return (action to execute, whether the filter changed it); a chosen brake is requested from the environment's stop latch. |

**`static_dynamic_obstacles/src/safety_v3.py`**

| Name | Purpose |
| --- | --- |
| [`SafetyFilterV3._rejoin()`](#safety_v3.SafetyFilterV3._rejoin) | The command that steers back to the path at cruise. |
| [`SafetyFilterV3._handback_state()`](#safety_v3.SafetyFilterV3._handback_state) | Is the vessel fast and straight enough to give the helm back to the policy? |
| [`plan_for()`](#safety_v3.plan_for) | (D, 2) controls: the candidate for the commit, the escape for its turn, then the escape's propulsion with the rudder centred. |
| [`continuation()`](#safety_v3.continuation) | The stored plan one step on (its certified steps only; empty when spent), padded to the horizon for checking with the rudder centred and coasting propulsion -- never a brake held past the plan. |

**`static_dynamic_obstacles/src/safety_v4.py`**

| Name | Purpose |
| --- | --- |
| [`SafetyFilterV4.filter()`](#safety_v4.SafetyFilterV4.filter) | Check the policy's action and replace it if needed. |
| [`SafetyFilterV4.observe_issued_command()`](#safety_v4.SafetyFilterV4.observe_issued_command) | Advance the prior after the bridge resolves limiting and stop/astern. |

**`static_dynamic_obstacles/src/safety_v8.py`**

| Name | Purpose |
| --- | --- |
| [`class SafetyFilterV8`](#safety_v8.SafetyFilterV8) | V7 with the hold-back fallback disabled. |

**`static_dynamic_obstacles/src/safety_v16.py`**

| Name | Purpose |
| --- | --- |
| [`class SafetyFilterV16`](#safety_v16.SafetyFilterV16) | The layer with obstacle points placed along the measured motion. |

**`static_dynamic_obstacles/src/safety_v20_contingency.py`**

| Name | Purpose |
| --- | --- |
| [`tails()`](#safety_v20_contingency.tails) | The 43 contingency tails, shape (43, decisions - 1, 2), from decision 1 on. |
| [`extended_tails()`](#safety_v20_contingency.extended_tails) | Stop tails plus turn-then-cruise-then-stop tails, (71, decisions - 1, 2). |
| [`rollout_states()`](#safety_v20_contingency.rollout_states) | `safety_prediction.rollout_seq` returning the full state, with the current state as sample 0. |
| [`corners()`](#safety_v20_contingency.corners) | Inflated hull corners, (..., 4, 2). |
| [`inside_polygon()`](#safety_v20_contingency.inside_polygon) | Point-in-polygon for the map polygon whose vertices are `edges_a` in order. |

**`static_dynamic_obstacles/src/safety_estop.py`**

| Name | Purpose |
| --- | --- |
| [`continuation_bank()`](#safety_estop.continuation_bank) | (tails, decisions - 1, 2): stop, turn-then-stop and turn-cruise-stop tails, truncated. |
| [`sequences()`](#safety_estop.sequences) | Combine every first command with every way to go on. |
| [`true_point_clearance()`](#safety_estop.true_point_clearance) | Distance from the true (uninflated) hull rectangle to the nearest point, (K, n). |
| [`corners_outside()`](#safety_estop.corners_outside) | True where any true-hull corner lies outside the map polygon, (K, n). |
| [`first_contact_times()`](#safety_estop.first_contact_times) | First sample time of predicted physical contact per column; inf if none. |
| [`escape_time()`](#safety_estop.escape_time) | T*: the longest predicted time before contact over all candidate sequences. |
| [`class EmergencyStopMixin`](#safety_estop.EmergencyStopMixin) | Commit to a permanent centred full-astern stop when contact is predicted certain. |

**`static_dynamic_obstacles/src/safety_v21.py`**

| Name | Purpose |
| --- | --- |
| [`SafetyFilterV21.__init__()`](#safety_v21.SafetyFilterV21.__init__) | Set the four additions of this version; E1 has all four off. |
| [`SafetyFilterV21._filter()`](#safety_v21.SafetyFilterV21._filter) | Check the action; try the fallback when no safe candidate was found. |
| [`SafetyFilterV21._fallback()`](#safety_v21.SafetyFilterV21._fallback) | Search again for a safe plan with braking or smaller distances. |
| [`class _CheckedLabel`](#safety_v21._CheckedLabel) | Presents a V21 fallback plan to the stop detector as the checked `brake` branch. |
| [`class SafetyFilterV21E`](#safety_v21.SafetyFilterV21E) | V21 with the permanent emergency stop; a V21 fallback plan counts as checked (a plan that passes at any level also clears the detector's uninflated-hull contact test). |
| [`_rect_point_clearance()`](#safety_v21._rect_point_clearance) | Distance from a rectangle of any size to the nearest scan point. |
| [`collision_contact_times()`](#safety_v21.collision_contact_times) | First predicted scored-collision time per column (inflated own hull); inf if none. |
| [`collision_escape_time()`](#safety_v21.collision_escape_time) | safety_estop.escape_time with the scored collision geometry. |
| [`class SafetyFilterV21EC`](#safety_v21.SafetyFilterV21EC) | V21E whose detector predicts the scored collision (E1). |
