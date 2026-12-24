<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_world.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: the world, from path to scenario

Code reference for the modules that build each training and evaluation episode's world:

| File | Role |
| --- | --- |
| `src/path.py` | the reference path: arc length, cross-track error, course error, curvature |
| `src/corridor.py` | the navigable geometry: a channel, or a leg across the open basin, and the facility walls |
| `src/targets.py` | the target vessel: hull outline, behaviour models, confinement to the fairway |
| `src/obstacles.py` | Paper 2's random static-panel layouts |
| `src/scenario.py` | the scenario generator: encounter class, geometry, a target placed to produce a chosen closest approach |
| `src/feasibility.py` | is there any route through the static layout? (A\* search) |
| `src/feasibility_st.py` | is there any route that also avoids the moving target? (space-time reachability) |
| `src/nominal.py` | both tracks when the own ship simply holds its leg |

All paths are under `asv-lidar/static_dynamic_obstacles/`. The constants are in
`rl_policy_constants.md`, and the environment that uses all this is in `rl_policy_env.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Build the scene of an episode: path, channel, panels and target. |
| **Input** | a random seed and the settings of the curriculum stage |
| **Output** | one `Scenario`: everything the environment needs to start an episode |
| **Used by** | the environment, the validation set and the test set |
| **Read first** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) |
| **Read next** | [rl_policy_perception.md](rl_policy_perception.md) |

## Contents

- [1. Concepts](#1-concepts)
- [2. The reference path (`path.py`)](#2-the-reference-path-pathpy)
- [3. The navigable geometry (`corridor.py`)](#3-the-navigable-geometry-corridorpy)
- [4. The target vessel (`targets.py`)](#4-the-target-vessel-targetspy)
- [5. Static panels (`obstacles.py`)](#5-static-panels-obstaclespy)
- [6. The scenario generator (`scenario.py`)](#6-the-scenario-generator-scenariopy)
- [7. Feasibility checks](#7-feasibility-checks)
- [8. The nominal encounter (`nominal.py`)](#8-the-nominal-encounter-nominalpy)
- [9. Glossary](#9-glossary)
- [Index](#index)

---

## 1. Concepts

An **episode** places the own ship at the start of a straight **reference path** (its "leg") to a
goal, inside a **navigable area**, with up to three static **panels** and at most one **target**
vessel. The scenario generator decides all of this from a seed, so a seed reproduces the episode
exactly.

- **Geometry modes.**
  - In **basin** mode (the default), the navigable area is the 10 m × 25 m basin inset by 0.40 m,
    and the leg runs obliquely from y = 2 m to y = 22 m, as in Paper 2's field trials.
  - In **channel** mode, the navigable area is a narrower corridor of varying width. It is used
    only for the encounter classes whose COLREGs rules depend on width.
- **Encounter classes:** head-on, crossing, overtaking (the own ship overtakes), being overtaken,
  null (a target on a similar course that needs no action), and no target.
- **Backward solving.** The generator does not place the target at random and hope for an
  encounter. It chooses the closest-approach distance (DCPA) and time (TCPA) it wants, and works
  back to where the target must start.

---

## 2. The reference path (`path.py`)

- `wrap180` maps an angle into [−180°, 180°).
- `bearing_deg` is the compass bearing from one point to another: atan2(Δx, Δy), 0° = +y,
  clockwise.
- `PathState` holds where the vessel sits relative to the path:
  - the nearest path point;
  - the **cross-track error** (positive to **starboard** of the path);
  - the course error;
  - the look-ahead point and its course error;
  - the continuous arc length s.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L16"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 16–34 (19 lines)</summary>

```python
def wrap180(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def bearing_deg(from_xy, to_xy) -> float:
    """Compass-style bearing (0 deg = +y, clockwise positive)."""
    return math.degrees(math.atan2(float(to_xy[0] - from_xy[0]), float(to_xy[1] - from_xy[1])))


class PathState(NamedTuple):
    """Where the vessel sits relative to the reference path."""
    closest_idx: int
    cross_track_error: float      # signed; positive = STARBOARD of the path
    course_error: float           # deg
    target: tuple                 # closest point on the path
    lookahead_idx: int
    lookahead: tuple
    lookahead_course_error: float  # deg
    s_along: float                 # m, continuous arclength at the projection
```

</details>

### 2.1 `ReferencePath`

<a id="path.ReferencePath.__init__"></a>

#### `ReferencePath.__init__()`

Store the points of the path and the distance along it.

```python
ReferencePath.__init__(points, lookahead_fraction=cfg.LOOKAHEAD_FRACTION) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `points` |  |  | points of the path (x, y) [m] |
| `lookahead_fraction` | `float` | `cfg.LOOKAHEAD_FRACTION` | look-ahead distance as a share of the path's length; at least 2 m |

**Raises** `ValueError`

**How it works**

The path is a polyline of float32 points. `s` holds the cumulative arc length at each point. The
look-ahead distance is a quarter of the path length, at least 2 m.

<sub>Source: [`static_dynamic_obstacles/src/path.py`](../asv-lidar/static_dynamic_obstacles/src/path.py#L40), lines 40–48</sub>

```python
def __init__(self, points, lookahead_fraction: float = cfg.LOOKAHEAD_FRACTION) -> None:
    self.points = np.asarray(points, dtype=np.float32)
    if self.points.ndim != 2 or len(self.points) < 2:
        raise ValueError("a reference path needs at least two (x, y) points")

    seg_len = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
    self.s = np.concatenate(([0.0], np.cumsum(seg_len))).astype(np.float32)
    self.length = float(self.s[-1])
    self.lookahead_distance = max(2.0, lookahead_fraction * self.length)
```

<a id="path.ReferencePath.tangent"></a>

#### `ReferencePath.tangent()`

Unit tangent at a path index, by central difference where possible.

```python
ReferencePath.tangent(idx) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `idx` | `int` | index of the point on the path |

**Returns** `np.ndarray` – unit vector (x, y)

**How it works**

The unit direction of the path at a point, by **central difference** (the points either side). The
end points use one-sided differences.

**Used by** `ReferencePath.left_normal`, `ReferencePath.frame_at_frac`, [`ReferencePath.project`](#path.ReferencePath.project)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L53"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 53–66 (14 lines)</summary>

```python
def tangent(self, idx: int) -> np.ndarray:
    """Unit tangent at a path index, by central difference where possible."""
    idx = int(np.clip(idx, 0, len(self.points) - 1))
    if idx == 0:
        vec = self.points[1] - self.points[0]
    elif idx == len(self.points) - 1:
        vec = self.points[-1] - self.points[-2]
    else:
        vec = self.points[idx + 1] - self.points[idx - 1]

    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.array([0.0, 1.0], dtype=np.float32)
    return (vec / norm).astype(np.float32)
```

</details>

<a id="path.ReferencePath.curvature"></a>

#### `ReferencePath.curvature()`

Signed curvature at a vertex [1/m], positive to starboard (Menger curvature).

```python
ReferencePath.curvature(idx) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `idx` | `int` | index of the point on the path |

**Returns** `float`

**How it works**

**Menger curvature**: the curvature of the circle through three consecutive points a, b, c is

$$\kappa = \frac{2\,(\vec{ab}\times\vec{bc})}{|ab|\,|bc|\,|ac|}$$

It is negated so that a starboard turn is positive, matching the yaw-rate sign. Values below
10⁻⁴ 1/m are set to zero, because float32 rounding on a straight path leaves about 2·10⁻⁵ of noise.

**Used by** [`ReferencePath.yaw_rate_for_tracking`](#path.ReferencePath.yaw_rate_for_tracking)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L68"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 68–86 (19 lines)</summary>

```python
def curvature(self, idx: int) -> float:
    """Signed curvature at a vertex [1/m], positive to starboard (Menger curvature)."""
    n = len(self.points)
    if n < 3:
        return 0.0
    i = int(np.clip(idx, 1, n - 2))
    a, b, c = (self.points[i - 1].astype(np.float64),
               self.points[i].astype(np.float64),
               self.points[i + 1].astype(np.float64))
    ab, bc, ac = b - a, c - b, c - a
    cross = float(ab[0] * bc[1] - ab[1] * bc[0])
    denom = float(np.linalg.norm(ab) * np.linalg.norm(bc) * np.linalg.norm(ac))
    if denom < 1e-12:
        return 0.0
    kappa = -2.0 * cross / denom
    # Deadband: see `constants.CURVATURE_EPS`.  float32 vertex storage
    # leaves ~2e-5 1/m on a straight path, which would otherwise make
    # `r_path` non-zero everywhere.
    return 0.0 if abs(kappa) < cfg.CURVATURE_EPS else float(kappa)
```

</details>

<a id="path.ReferencePath.yaw_rate_for_tracking"></a>

#### `ReferencePath.yaw_rate_for_tracking()`

Yaw rate that follows the path at `speed` [rad/s]: `u * kappa`.

```python
ReferencePath.yaw_rate_for_tracking(idx, speed) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `idx` | `int` | index of the point on the path |
| `speed` | `float` | speed along the path [m/s] |

**Returns** `float`

**How it works**

The yaw rate needed to follow the path at a given speed, $r_{path} = u\,\kappa$. The COLREGs
penalties use $r - r_{path}$, so following a bend is never scored as an evasive turn.

**Used by** [`env.ASVLidarEnv._build_observation`](rl_policy_env.md#env.ASVLidarEnv._build_observation), [`env.ASVLidarEnv._update_path_errors`](rl_policy_env.md#env.ASVLidarEnv._update_path_errors)

<sub>Source: [`static_dynamic_obstacles/src/path.py`](../asv-lidar/static_dynamic_obstacles/src/path.py#L88), lines 88–90</sub>

```python
def yaw_rate_for_tracking(self, idx: int, speed: float) -> float:
    """Yaw rate that follows the path at `speed` [rad/s]: `u * kappa`."""
    return float(speed) * self.curvature(idx)
```

<a id="path.ReferencePath.arclength"></a>

#### `ReferencePath.arclength()`

Arc length of the vessel's projection on the path [m].

```python
ReferencePath.arclength(x, y, closest_idx=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | `float` |  | position of the vessel [m] |
| `closest_idx` | `int` | `None` | index of the closest point on the path |

**Returns** `float` – distance along the path [m]

**How it works**

The **continuous** arc length at the vessel's projection onto the path. The nearest vertex alone
would not do: vertices are about 0.2 m apart and a step at cruise covers about 0.11 m, so the
nearest vertex would advance on some steps and not others, and the progress reward would jump. The
vessel is projected onto the two segments next to the nearest vertex, and the better fit is kept.
The projection parameter on a segment from a with direction d is
$t = \operatorname{clip}\bigl((p - a)\cdot d / |d|^2,\ 0,\ 1\bigr)$.

**Used by** [`ReferencePath.project`](#path.ReferencePath.project)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L92"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 92–120 (29 lines)</summary>

```python
def arclength(self, x: float, y: float, closest_idx: int = None) -> float:
    """Arc length of the vessel's projection on the path [m].

    Projected onto the two segments next to the nearest vertex, so that it grows smoothly: the
    vertices are further apart than one step of motion.
    """
    pos = np.array([x, y], dtype=np.float64)
    if closest_idx is None:
        closest_idx = int(np.argmin(np.linalg.norm(self.points - pos.astype(np.float32),
                                                   axis=1)))
    i = int(np.clip(closest_idx, 0, len(self.points) - 1))

    best_s, best_d = float(self.s[i]), float("inf")
    for j in (i - 1, i):
        if j < 0 or j + 1 >= len(self.points):
            continue
        a = self.points[j].astype(np.float64)
        seg = self.points[j + 1].astype(np.float64) - a
        len_sq = float(seg @ seg)
        if len_sq < 1e-18:
            continue
        t = float(np.clip((pos - a) @ seg / len_sq, 0.0, 1.0))
        foot = a + t * seg
        d = float(np.linalg.norm(pos - foot))
        if d < best_d:
            best_d = d
            best_s = float(self.s[j]) + t * math.sqrt(len_sq)

    return float(np.clip(best_s, 0.0, self.length))
```

</details>

- `left_normal` is the tangent rotated a quarter turn to port.
- `index_at_frac` and `frame_at_frac` give the point, tangent and normal at a fraction of the path
  length.

<sub>Source: [`static_dynamic_obstacles/src/path.py`](../asv-lidar/static_dynamic_obstacles/src/path.py#L122), lines 122–133</sub>

```python
def left_normal(self, idx: int) -> np.ndarray:
    t = self.tangent(idx)
    return np.array([-t[1], t[0]], dtype=np.float32)

def index_at_frac(self, frac: float) -> int:
    s = float(np.clip(frac, 0.0, 1.0)) * self.length
    return int(np.clip(np.searchsorted(self.s, s, side="left"), 0, len(self.points) - 1))

def frame_at_frac(self, frac: float):
    """Return (point, tangent, left_normal) at a fraction of the arc length."""
    idx = self.index_at_frac(frac)
    return self.points[idx].astype(np.float32), self.tangent(idx), self.left_normal(idx)
```

<a id="path.ReferencePath.project"></a>

#### `ReferencePath.project()`

Locate the vessel on the path and compute the tracking errors.

```python
ReferencePath.project(x, y, course_deg) -> PathState
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `x`, `y` | `float` | position of the vessel [m] |
| `course_deg` | `float` | course of the vessel [deg] |

**Returns** `PathState` – the closest point, cross-track error [m], course errors [deg] and distance along the path [m]

**How it works**

1. It finds the nearest path point.
2. **Cross-track error:** the sign comes from the 2-D cross product of the tangent and the offset
   from the path. A positive cross product means the vessel is to the **left** (port) of the path,
   so the sign is flipped: positive is starboard, the usual line-of-sight guidance convention
   (Paper 2 used the opposite).
3. **Course error:** the path course minus the vessel's course, wrapped.
4. **Look-ahead:** the point one look-ahead distance further along, and the bearing error to it.
5. The continuous arc length.

**Used by** [`env.ASVLidarEnv._build_observation`](rl_policy_env.md#env.ASVLidarEnv._build_observation), [`env.ASVLidarEnv._update_path_errors`](rl_policy_env.md#env.ASVLidarEnv._update_path_errors), [`env_scenarios.ScenarioMixin._obstacles_clear_of_encounter`](rl_policy_env.md#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter), `reference_controller.ReferenceController.action`, `common.Perception.snapshot` and 3 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L135"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 135–163 (29 lines)</summary>

```python
def project(self, x: float, y: float, course_deg: float) -> PathState:
    """Locate the vessel on the path and compute the tracking errors."""
    pos = np.array([x, y], dtype=np.float32)
    distances = np.linalg.norm(self.points - pos, axis=1)
    closest_idx = int(np.argmin(distances))

    tangent = self.tangent(closest_idx)
    offset = pos - self.points[closest_idx]
    cross_z = float(tangent[0] * offset[1] - tangent[1] * offset[0])
    # Positive to starboard; `cross_z > 0` means that the vessel is left of the path.
    sign = -1.0 if cross_z > 0.0 else (1.0 if cross_z < 0.0 else 0.0)
    cte = sign * float(distances[closest_idx])

    path_course = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))

    s_target = min(self.length, float(self.s[closest_idx]) + self.lookahead_distance)
    lookahead_idx = int(np.clip(np.searchsorted(self.s, s_target, side="left"), 0, len(self.points) - 1))
    lookahead = self.points[lookahead_idx]

    return PathState(
        closest_idx=closest_idx,
        cross_track_error=cte,
        course_error=wrap180(path_course - course_deg),
        target=(float(self.points[closest_idx][0]), float(self.points[closest_idx][1])),
        lookahead_idx=lookahead_idx,
        lookahead=(float(lookahead[0]), float(lookahead[1])),
        lookahead_course_error=wrap180(bearing_deg(pos, lookahead) - course_deg),
        s_along=self.arclength(float(x), float(y), closest_idx),
    )
```

</details>

### 2.2 Building points

<a id="path.straight_points"></a>

#### `straight_points()`

Points of a straight path.

```python
straight_points(start_x, start_y, goal_x, goal_y) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start_x`, `start_y` | `float` | start of the path [m] |
| `goal_x`, `goal_y` | `float` | goal of the path [m] |

**Returns** `np.ndarray` – array (n, 2) of points (x, y) [m]

**How it works**

At least 40 points, about 5 per metre, spaced evenly from start to goal.

**Used by** [`env_scenarios.ScenarioMixin._build_path`](rl_policy_env.md#env_scenarios.ScenarioMixin._build_path), [`curved_points`](#path.curved_points)

<sub>Source: [`static_dynamic_obstacles/src/path.py`](../asv-lidar/static_dynamic_obstacles/src/path.py#L166), lines 166–171</sub>

```python
def straight_points(start_x: float, start_y: float, goal_x: float, goal_y: float) -> np.ndarray:
    n = max(40, int(np.hypot(goal_x - start_x, goal_y - start_y) * 5.0))
    return np.column_stack((
        np.linspace(start_x, goal_x, n, dtype=np.float32),
        np.linspace(start_y, goal_y, n, dtype=np.float32),
    )).astype(np.float32)
```

<a id="path.curved_points"></a>

#### `curved_points()`

Quadratic Bezier curve with a random control point (path modes "curve" and "mixed").

```python
curved_points(start_x, start_y, goal_x, goal_y, map_width, map_height) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start_x`, `start_y` | `float` | start of the path [m] |
| `goal_x`, `goal_y` | `float` | goal of the path [m] |
| `map_width`, `map_height` | `float` | size of the map [m] |

**Returns** `np.ndarray` – array (n, 2) of points (x, y) [m]

**How it works**

A quadratic Bézier curve, $B(t) = (1 - t)^2 P_0 + 2(1 - t)\,t\,C + t^2 P_1$, with the control point C
offset sideways at random. It is unused in Paper 3 (straight paths only).

**Used by** [`env_scenarios.ScenarioMixin._build_path`](rl_policy_env.md#env_scenarios.ScenarioMixin._build_path)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/path.py#L174"><code>static_dynamic_obstacles/src/path.py</code></a>, lines 174–193 (20 lines)</summary>

```python
def curved_points(start_x: float, start_y: float, goal_x: float, goal_y: float,
                  map_width: float, map_height: float) -> np.ndarray:
    """Quadratic Bezier curve with a random control point (path modes "curve" and "mixed")."""
    start = np.array([start_x, start_y], dtype=np.float32)
    goal = np.array([goal_x, goal_y], dtype=np.float32)
    vec = goal - start
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return straight_points(start_x, start_y, goal_x, goal_y)

    tangent = vec / length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    offset = float(np.random.uniform(-0.18 * map_width, 0.18 * map_width))
    control = 0.5 * (start + goal) + offset * normal
    control[0] = float(np.clip(control[0], 1.5, map_width - 1.5))
    control[1] = float(np.clip(control[1], 1.5, map_height - 1.5))

    t = np.linspace(0.0, 1.0, max(60, int(length * 5.0)), dtype=np.float32)[:, None]
    pts = (1 - t) ** 2 * start[None, :] + 2 * (1 - t) * t * control[None, :] + t ** 2 * goal[None, :]
    return pts.astype(np.float32)
```

</details>

---

## 3. The navigable geometry (`corridor.py`)

### 3.1 Three geometries

| Polygon | Role | Seen by the LiDAR? |
| --- | --- | --- |
| Corridor (or basin leg area) | hard constraint for the own ship; leaving it ends the episode | no: it is a map |
| Basin envelope | the physical water, 10 m × 25 m | no |
| Facility walls | the room, 1.5 m beyond the basin | yes, then gated out |

The centreline is sampled every 5 cm, fine enough to differentiate twice. The **polygon** is thinned
to 0.5 m spacing, because every consumer iterates its edges (720 gated beams, the boundary rays,
hull tests). At full resolution the environment ran 250 times slower.

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L29), lines 29–33</sub>

```python
STATION_SPACING_M = 0.05

# The centreline is sampled at 5 cm, which the path curvature needs; the polygon is coarser,
# because every range test loops over its edges.  At 0.5 m the error is about 3 mm.
POLYGON_SPACING_M = 0.5
```

### 3.2 The `Corridor` class

A corridor holds its centreline stations, the width at each, the arc length, the bend (realised and
requested), the reference path's lateral offset (positive to starboard), and the basin size. The
derived properties are the length, the mean width, the width ratio (widest over narrowest), whether
it has a bend, and whether the basin forced a smaller bend than requested.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L36"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 36–70 (35 lines)</summary>

```python
@dataclass
class Corridor:
    """A navigable channel: centreline, width profile, and what they imply."""

    centre: np.ndarray                  # (N, 2) centreline stations
    width: np.ndarray                   # (N,) channel width at each station
    s: np.ndarray                       # (N,) arclength along the centreline
    bend_deg: float = 0.0               # realised total heading change
    bend_requested_deg: float = 0.0      # before the limit of the basin
    offset_frac: float = 0.0            # reference-path offset, +ve to starboard
    basin: Tuple[float, float] = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT)

    # Not a dataclass field.
    mode = "channel"

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @property
    def nominal_width(self) -> float:
        return float(np.mean(self.width))

    @property
    def width_ratio(self) -> float:
        return float(np.max(self.width) / max(np.min(self.width), 1e-9))

    @property
    def has_bend(self) -> bool:
        return abs(self.bend_deg) >= cfg.CORRIDOR_BEND_MIN_DEG

    @property
    def was_clamped(self) -> bool:
        """True when the basin forced a smaller bend than was sampled."""
        return abs(self.bend_requested_deg) - abs(self.bend_deg) > 0.5
```

</details>

The tangent, the port normal, and the station, width and frame at an arc length.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L72"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 72–97 (26 lines)</summary>

```python
def tangent(self, index: int) -> np.ndarray:
    i = int(np.clip(index, 0, len(self.centre) - 1))
    if i == 0:
        vec = self.centre[1] - self.centre[0]
    elif i == len(self.centre) - 1:
        vec = self.centre[-1] - self.centre[-2]
    else:
        vec = self.centre[i + 1] - self.centre[i - 1]
    norm = float(np.linalg.norm(vec))
    return np.array([0.0, 1.0]) if norm < 1e-9 else vec / norm

def left_normal(self, index: int) -> np.ndarray:
    t = self.tangent(index)
    return np.array([-t[1], t[0]])

def index_at_s(self, s_query: float) -> int:
    return int(np.clip(np.searchsorted(self.s, float(s_query)),
                       0, len(self.s) - 1))

def width_at_s(self, s_query: float) -> float:
    return float(np.interp(float(s_query), self.s, self.width))

def frame_at_s(self, s_query: float):
    """(point, tangent, left_normal) at an arclength station."""
    i = self.index_at_s(s_query)
    return self.centre[i].copy(), self.tangent(i), self.left_normal(i)
```

</details>

<a id="corridor.Corridor.polygon"></a>

#### `Corridor.polygon()`

The navigable polygon: left edge forward, right edge back.

```python
Corridor.polygon(spacing=POLYGON_SPACING_M) -> list
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `spacing` | `float` | `POLYGON_SPACING_M` | distance between the points of each edge [m] |

**Returns** `list` – corners (x, y) [m]

**How it works**

The navigable polygon: the port edge going forward, then the starboard edge coming back, thinned. The
last station is kept explicitly, or the corridor could end short of its own goal.

**Used by** `Corridor.contains`

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L99), lines 99–107</sub>

```python
def polygon(self, spacing: float = POLYGON_SPACING_M) -> list:
    """The navigable polygon: left edge forward, right edge back."""
    left, right = self.edges()
    step = max(1, int(round(float(spacing) / STATION_SPACING_M)))
    # Keep the last station explicitly, or the channel is truncated by up to
    # one decimation step and the goal can sit outside its own corridor.
    keep = np.unique(np.append(np.arange(0, len(left), step), len(left) - 1))
    return ([tuple(p) for p in left[keep]]
            + [tuple(p) for p in right[keep][::-1]])
```

- `tangents` and `normals` are vectorised over all stations: `np.gradient` gives central differences
  in one call.
- `edges` gives the two channel limits, the centreline plus or minus the normal times the half-width.
- `lateral_extent` is how wide the corridor is across the basin.
- `min_radius` is 1 / max|κ|.
- `curvature` is the Menger curvature at every station, vectorised.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L109"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 109–152 (44 lines)</summary>

```python
def tangents(self) -> np.ndarray:
    """Unit tangents at every station, (N, 2)."""
    vec = np.gradient(self.centre, axis=0)
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return np.divide(vec, norm, out=np.tile([0.0, 1.0], (len(vec), 1)),
                     where=norm > 1e-9)

def normals(self) -> np.ndarray:
    """Unit port-side normals at every station, (N, 2)."""
    t = self.tangents()
    return np.column_stack([-t[:, 1], t[:, 0]])

def edges(self) -> Tuple[np.ndarray, np.ndarray]:
    """The two channel limits as (N, 2) arrays: (port edge, starboard edge)."""
    half = (0.5 * self.width)[:, None]
    n = self.normals()
    return self.centre + n * half, self.centre - n * half

def lateral_extent(self) -> float:
    """Width of the corridor's bounding box across the basin, metres."""
    left, right = self.edges()
    xs = np.concatenate([left[:, 0], right[:, 0]])
    return float(xs.max() - xs.min())

def min_radius(self) -> float:
    """Smallest radius of curvature along the centreline, metres."""
    kappa = np.abs(self.curvature())
    peak = float(np.max(kappa)) if kappa.size else 0.0
    return float("inf") if peak < 1e-9 else 1.0 / peak

def curvature(self) -> np.ndarray:
    """Signed curvature at every station, 1/m, positive to starboard."""
    n = len(self.centre)
    if n < 3:
        return np.zeros(n)
    out = np.zeros(n)
    a, b, c = self.centre[:-2], self.centre[1:-1], self.centre[2:]
    ab, bc, ac = b - a, c - b, c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    denom = (np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1)
             * np.linalg.norm(ac, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:-1] = np.where(denom > 1e-12, -2.0 * cross / denom, 0.0)
    return out
```

</details>

<a id="corridor.Corridor.reference_path_points"></a>

#### `Corridor.reference_path_points()`

The reference path: the centreline offset towards starboard (Rule 9(a)).

```python
Corridor.reference_path_points(length=None, start_s=0.0) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `length` | `float` | `None` | length of the path [m]; None runs to the end of the corridor |
| `start_s` | `float` | `0.0` | distance along the corridor at which the path begins [m] |

**Returns** `np.ndarray` – array (n, 2) of points (x, y) [m]

**How it works**

The reference path is the centreline shifted toward starboard, where Rule 9(a) asks vessels to keep.
With straight paths only, the shift is a constant fraction of the **narrowest** half-width, so the
path stays straight and inside the channel where the width varies. Normals point to port, so a
negative multiple moves to starboard.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L154"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 154–174 (21 lines)</summary>

```python
def reference_path_points(self, length: float = None,
                          start_s: float = 0.0) -> np.ndarray:
    """The reference path: the centreline offset towards starboard (Rule 9(a)).

    `offset_frac` is a fraction of the half-width.
    """
    required = cfg.REF_PATH_LENGTH_M if length is None else float(length)
    start = float(np.clip(start_s, 0.0, max(0.0, self.length - 1.0)))
    keep = (self.s >= start) & (self.s <= min(start + required, self.length))
    if keep.sum() < 2:
        keep = np.ones(len(self.s), dtype=bool)

    # The normals are to port, so a *negative* multiple is to starboard.
    if cfg.STRAIGHT_REFERENCE_PATH:
        # A constant offset, sized on the narrowest section, keeps the path straight where the
        # width varies.
        lateral = np.full_like(self.width, -self.offset_frac * 0.5 * float(np.min(self.width)))
    else:
        lateral = -self.offset_frac * 0.5 * self.width
    points = self.centre + self.normals() * lateral[:, None]
    return points[keep].astype(np.float32)
```

</details>

The interface shared with basin mode:

- `clearances_at_s` gives the starboard and port room (half the width each, in a channel);
- `half_width_on_side` gives the width that normalises the path-following reward;
- `band` gives the water confined targets keep to (the channel itself);
- `fits_basin` checks the corridor lies inside the basin;
- `describe` gives a summary.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L176"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 176–213 (38 lines)</summary>

```python
def contains(self, x: float, y: float) -> bool:
    import boundary_raycast as br
    return br.point_in_polygon(float(x), float(y), self.polygon())

# --- the interface basin mode shares -----------------------------------------------------
# Interface shared with basin mode
def clearances_at_s(self, s_query: float) -> Tuple[float, float]:
    """(starboard, port) clearance at a station: `W/2` each in a channel."""
    half = 0.5 * self.width_at_s(s_query)
    return half, half

def half_width_on_side(self, s_query: float, e_y: float) -> float:
    """Clearance on the side of the deviation: half the width in a channel."""
    return 0.5 * self.width_at_s(s_query)

def band(self) -> "Corridor":
    """The water confined targets keep to: the channel itself."""
    return self

def fits_basin(self, margin: float = 0.0) -> bool:
    left, right = self.edges()
    xs = np.concatenate([left[:, 0], right[:, 0]])
    ys = np.concatenate([left[:, 1], right[:, 1]])
    w, h = self.basin
    return bool(xs.min() >= margin - 1e-9 and xs.max() <= w - margin + 1e-9
                and ys.min() >= -1e-6 and ys.max() <= h + 1e-6)

def describe(self) -> dict:
    return {
        "nominal_width": self.nominal_width,
        "width_ratio": self.width_ratio,
        "bend_deg": self.bend_deg,
        "bend_requested_deg": self.bend_requested_deg,
        "clamped": self.was_clamped,
        "offset_frac": self.offset_frac,
        "length": self.length,
        "min_radius": self.min_radius(),
    }
```

</details>

### 3.3 Building a corridor

<a id="corridor._heading_profile"></a>

#### `_heading_profile()`

Heading along the corridor, from a raised-cosine turn rate.

```python
_heading_profile(s, bend_rad, centre_frac, span_frac) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `s` | `np.ndarray` | distances along the corridor [m] |
| `bend_rad` | `float` | total change of heading [rad] |
| `centre_frac` | `float` | place of the bend, as a share of the length |
| `span_frac` | `float` | length of the bend, as a share of the length |

**Returns** `np.ndarray` – heading at each distance [rad]

**How it works**

A bend is a smooth turn: the turn rate follows a raised cosine, $\frac{\Delta\psi}{L_{span}}(1 - \cos\phi)$
over the bend's span. It integrates to exactly the bend angle, and it starts and ends at zero turn
rate, so the curvature has no jumps (a jump would read as an evasive manoeuvre). The heading is the
running integral, by the trapezoid rule.

**Used by** [`build`](#corridor.build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L217"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 217–233 (17 lines)</summary>

```python
def _heading_profile(s: np.ndarray, bend_rad: float, centre_frac: float,
                     span_frac: float) -> np.ndarray:
    """Heading along the corridor, from a raised-cosine turn rate.

    The rate starts and ends at zero, so the curvature has no step at either end of the bend.
    """
    length = float(s[-1])
    span = max(span_frac * length, 1e-6)
    start = float(np.clip(centre_frac * length - 0.5 * span, 0.0, length - span))
    inside = (s >= start) & (s <= start + span)

    rate = np.zeros_like(s)
    if bend_rad != 0.0:
        phase = 2.0 * np.pi * (s[inside] - start) / span
        # Integrates to exactly `bend_rad` over the span.
        rate[inside] = (bend_rad / span) * (1.0 - np.cos(phase))
    return np.concatenate(([0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(s))))
```

</details>

<a id="corridor._width_profile"></a>

#### `_width_profile()`

Piecewise-linear width over 2-4 control points, honouring `W_max/W_min`.

```python
_width_profile(s, nominal, ratio, n_control, rng) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `s` | `np.ndarray` | distances along the corridor [m] |
| `nominal` | `float` | mean width [m] |
| `ratio` | `float` | largest width over smallest width |
| `n_control` | `int` | number of places at which the width is drawn |
| `rng` |  | random number generator (`numpy.random.Generator`) |

**Returns** `np.ndarray` – width at each distance [m]

**How it works**

A width that varies **piecewise-linearly** over 2–4 control points:

1. Random values are drawn at the knots. The smallest is forced to 0 and the largest to 1, so the
   requested width ratio is actually realised.
2. They are mapped onto [lo, hi], with lo = 2W/(1 + ratio) and hi = ratio × lo, which keeps the
   mean width W.
3. The corners are smoothed with a 1 m Hann window (a bell-shaped weighted average, applied by
   convolution). A kink in the width would otherwise put a false turn into the path.

**Used by** [`build`](#corridor.build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L236"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 236–260 (25 lines)</summary>

```python
def _width_profile(s: np.ndarray, nominal: float, ratio: float,
                   n_control: int, rng) -> np.ndarray:
    """Piecewise-linear width over 2-4 control points, honouring `W_max/W_min`."""
    if ratio <= 1.0 + 1e-9 or n_control < 2:
        return np.full_like(s, nominal)

    knots = np.linspace(0.0, float(s[-1]), int(n_control))
    values = rng.uniform(0.0, 1.0, size=int(n_control))
    # Force the extremes onto the requested ratio so it is realised, not merely
    # bounded: without this a draw of three similar values silently produces a
    # constant-width channel and the boundary branch is decorative again.
    values[int(np.argmin(values))] = 0.0
    values[int(np.argmax(values))] = 1.0

    lo = 2.0 * nominal / (1.0 + ratio)
    hi = ratio * lo
    profile = np.interp(s, knots, lo + values * (hi - lo))

    # Round the corners of the piecewise-linear profile (1 m window): the path follows the width,
    # so a corner in the width would be a spike in the path's curvature.
    span = max(3, int(round(1.0 / STATION_SPACING_M)) | 1)
    window = np.hanning(span)
    window /= window.sum()
    padded = np.pad(profile, span // 2, mode="edge")
    return np.convolve(padded, window, mode="valid")[:len(s)]
```

</details>

<a id="corridor.build"></a>

#### `build()`

Build one corridor from explicit parameters, centred in the basin.

```python
build(
    nominal_width, bend_deg=0.0, width_ratio=1.0, offset_frac=0.0, n_control=3,
    bend_centre_frac=0.5, bend_span_frac=cfg.CORRIDOR_BEND_SPAN_FRAC, length=None, basin=None,
    rng=None) -> Corridor
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `nominal_width` | `float` |  | mean width [m] |
| `bend_deg` | `float` | `0.0` | total change of heading [deg] |
| `width_ratio` | `float` | `1.0` | largest width over smallest width |
| `offset_frac` | `float` | `0.0` | offset of the path towards starboard, as a share of the half-width |
| `n_control` | `int` | `3` | number of places at which the width is drawn |
| `bend_centre_frac` | `float` | `0.5` | place of the bend, as a share of the length |
| `bend_span_frac` | `float` | `cfg.CORRIDOR_BEND_SPAN_FRAC` | length of the bend, as a share of the length |
| `length` | `float` | `None` | length of the corridor [m]; None takes the setting |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |
| `rng` |  | `None` | random number generator (`numpy.random.Generator`) |

**Returns** `Corridor`

**How it works**

Integrates the heading profile into a centreline ($dx = \sin\psi\,ds$, $dy = \cos\psi\,ds$), adds the
width profile, and places the corridor in the basin.

**Used by** `_bend_fits`, [`sample`](#corridor.sample), [`rectangle`](#corridor.rectangle)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L263"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 263–292 (30 lines)</summary>

```python
def build(nominal_width: float, *, bend_deg: float = 0.0,
          width_ratio: float = 1.0, offset_frac: float = 0.0,
          n_control: int = 3, bend_centre_frac: float = 0.5,
          bend_span_frac: float = cfg.CORRIDOR_BEND_SPAN_FRAC,
          length: float = None, basin: Tuple[float, float] = None,
          rng=None) -> Corridor:
    """Build one corridor from explicit parameters, centred in the basin."""
    rng = np.random.default_rng() if rng is None else rng
    basin = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    length = cfg.CORRIDOR_LENGTH_M if length is None else float(length)

    n = max(8, int(round(length / STATION_SPACING_M)) + 1)
    s = np.linspace(0.0, length, n)

    heading = _heading_profile(s, math.radians(bend_deg), bend_centre_frac,
                               bend_span_frac)
    # Heading 0 is +y (north), clockwise positive -- the project convention.
    step = np.diff(s, prepend=s[0])
    dx = np.sin(heading) * step
    dy = np.cos(heading) * step
    centre = np.column_stack([np.cumsum(dx), np.cumsum(dy)])

    width = _width_profile(s, float(nominal_width), float(width_ratio),
                           int(n_control), rng)

    corridor = Corridor(centre=centre, width=width, s=s, bend_deg=float(bend_deg),
                        bend_requested_deg=float(bend_deg),
                        offset_frac=float(offset_frac), basin=tuple(basin))
    _centre_in_basin(corridor)
    return corridor
```

</details>

<a id="corridor._centre_in_basin"></a>

#### `_centre_in_basin()`

Rotate the corridor so that its chord lies on the basin's long axis, then centre it.

```python
_centre_in_basin(corridor) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `corridor` | `Corridor` | the navigable geometry (`Corridor` or `Basin`) |

**How it works**

Rotates the corridor so the line between its ends (the **chord**) runs along the basin's long axis,
then centres it. Aligning the chord instead of the entry heading reduces a bend's sideways excursion
from the whole dog-leg to its sagitta, about $L\,\Delta\psi/8$.

**Used by** [`build`](#corridor.build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L295"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 295–314 (20 lines)</summary>

```python
def _centre_in_basin(corridor: Corridor) -> None:
    """Rotate the corridor so that its chord lies on the basin's long axis, then centre it.

    Aligning the chord rather than the first heading leaves the most room for a bend.
    """
    chord = corridor.centre[-1] - corridor.centre[0]
    norm = float(np.linalg.norm(chord))
    if norm > 1e-9:
        # Rotate the chord onto +y.
        cos_t, sin_t = chord[1] / norm, chord[0] / norm
        rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        corridor.centre = corridor.centre @ rotation.T

    left, right = corridor.edges()
    xs = np.concatenate([left[:, 0], right[:, 0]])
    ys = np.concatenate([left[:, 1], right[:, 1]])
    basin_w, basin_h = corridor.basin
    dx = 0.5 * basin_w - 0.5 * (xs.min() + xs.max())
    dy = 0.5 * basin_h - 0.5 * (ys.min() + ys.max())
    corridor.centre = corridor.centre + np.array([dx, dy])
```

</details>

**The largest bend that fits.** A wide channel cannot bend inside a 10 m basin.
`_solve_max_bend` finds the largest bend that still fits by **bisection**: build a trial corridor at
the midpoint, keep the half that fits, 24 halvings. `_ceiling_table` computes this once per
0.25 m of width and caches it. `max_bend_deg` reads the table, rounding down so it is never
optimistic.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L317"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 317–367 (51 lines)</summary>

```python
# Width grid for the bend-ceiling table.  0.25 m is the basin margin itself, so
# resolving finer than that would be resolving noise.
_CEILING_GRID_M = 0.25


@lru_cache(maxsize=32)
def _ceiling_table(length: float, basin_width: float, margin: float):
    """Largest bend against width, tabulated once per (length, basin, margin)."""
    widths = np.arange(0.5, basin_width + _CEILING_GRID_M, _CEILING_GRID_M)
    ceilings = np.array([_solve_max_bend(float(w), length, basin_width, margin)
                         for w in widths])
    return widths, ceilings


def max_bend_deg(nominal_width: float, *, length: float = None,
                 basin_width: float = None,
                 margin: float = cfg.CORRIDOR_BASIN_MARGIN) -> float:
    """Largest change of heading that fits the basin, rounded down to the table's grid."""
    length = cfg.CORRIDOR_LENGTH_M if length is None else float(length)
    basin_width = cfg.MAP_WIDTH if basin_width is None else float(basin_width)
    widths, ceilings = _ceiling_table(float(length), float(basin_width),
                                      float(margin))
    index = int(np.searchsorted(widths, float(nominal_width)))
    index = int(np.clip(index, 0, len(ceilings) - 1))
    return float(ceilings[index])


def _solve_max_bend(nominal_width: float, length: float, basin_width: float,
                    margin: float) -> float:
    """Largest change of heading that fits the basin, by bisection."""
    if nominal_width >= basin_width - 2.0 * margin:
        return 0.0

    lo, hi = 0.0, float(cfg.CORRIDOR_BEND_RANGE_DEG[1])
    if _bend_fits(hi, nominal_width, length, basin_width, margin):
        return hi
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _bend_fits(mid, nominal_width, length, basin_width, margin):
            lo = mid
        else:
            hi = mid
    return lo


def _bend_fits(bend_deg: float, nominal_width: float, length: float,
               basin_width: float, margin: float) -> bool:
    trial = build(nominal_width, bend_deg=bend_deg, length=length,
                  basin=(basin_width, cfg.MAP_HEIGHT),
                  rng=np.random.default_rng(0))
    return bool(trial.lateral_extent() <= basin_width - 2.0 * margin)
```

</details>

<a id="corridor.sample"></a>

#### `sample()`

Sample one corridor.

```python
sample(
    rng, width_range=None, vary_width=True, allow_bend=True, force_bend=None, length=None,
    basin=None) -> Corridor
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `width_range` | `Tuple[float, float]` | `None` | smallest and largest width [m]; None takes the setting |
| `vary_width` | `bool` | `True` | let the width change along the corridor |
| `allow_bend` | `bool` | `True` | let the corridor bend |
| `force_bend` | `Optional[bool]` | `None` | ask for a bend (True) or for none (False); None leaves it to chance |
| `length` | `float` | `None` | length of the corridor [m]; None takes the setting |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |

**Returns** `Corridor`

**How it works**

Draws one corridor:

- the width, the width ratio and the number of control points;
- a bend (none in Paper 3), clamped to what the peak width admits;
- the reference-path offset, from a normal distribution with a **positive mean** (Rule 9(a): keep
  to starboard), clipped;
- a straight rebuild if a bend's radius would fall below 0.6 × the width, where the offset polygon
  would cross itself.

**Used by** [`env_scenarios.ScenarioMixin._sample_layout`](rl_policy_env.md#env_scenarios.ScenarioMixin._sample_layout), [`scenario.ScenarioGenerator._sample_corridor`](#scenario.ScenarioGenerator._sample_corridor)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L371"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 371–425 (55 lines)</summary>

```python
def sample(rng, *, width_range: Tuple[float, float] = None,
           vary_width: bool = True, allow_bend: bool = True,
           force_bend: Optional[bool] = None,
           length: float = None,
           basin: Tuple[float, float] = None) -> Corridor:
    """Sample one corridor.

    `force_bend` asks for a bend of at least `CORRIDOR_BEND_MIN_DEG`; where the width leaves no
    room for one, the corridor is straight and `was_clamped` is True.
    """
    width_range = cfg.CORRIDOR_WIDTH_RANGE if width_range is None else width_range
    basin = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    length = cfg.CORRIDOR_LENGTH_M if length is None else float(length)

    nominal = float(rng.uniform(*width_range))
    ratio = (float(rng.uniform(*cfg.CORRIDOR_WIDTH_VARIATION))
             if vary_width else 1.0)
    n_control = int(rng.integers(cfg.CORRIDOR_WIDTH_CONTROL_POINTS[0],
                                 cfg.CORRIDOR_WIDTH_CONTROL_POINTS[1] + 1))

    # The width profile's own maximum, not the nominal, is what has to fit.
    peak_width = nominal * (2.0 * ratio / (1.0 + ratio))
    ceiling = max_bend_deg(peak_width, length=length, basin_width=basin[0])

    requested = 0.0
    if allow_bend and cfg.CORRIDOR_BENDS:
        if force_bend:
            requested = float(rng.uniform(cfg.CORRIDOR_BEND_MIN_DEG,
                                          cfg.CORRIDOR_BEND_RANGE_DEG[1]))
        else:
            requested = float(rng.uniform(*cfg.CORRIDOR_BEND_RANGE_DEG))
        requested *= float(rng.choice([-1.0, 1.0]))

    bend = float(np.clip(requested, -ceiling, ceiling))

    # On average the path keeps to the starboard side of the channel (Rule 9(a)).
    spread = 0.5 * (cfg.PATH_OFFSET_FRAC_RANGE[1] - cfg.PATH_OFFSET_FRAC_RANGE[0])
    offset = float(np.clip(rng.normal(cfg.PATH_OFFSET_MEAN_FRAC, 0.5 * spread),
                           *cfg.PATH_OFFSET_FRAC_RANGE))

    corridor = build(nominal, bend_deg=bend, width_ratio=ratio,
                     offset_frac=offset, n_control=n_control,
                     bend_centre_frac=float(rng.uniform(*cfg.CORRIDOR_BEND_CENTRE_FRAC)),
                     length=length, basin=basin, rng=rng)
    corridor.bend_requested_deg = requested

    # Offsetting a curve by half its width self-intersects once the radius of
    # curvature drops below the half-width.  Straighten rather than emit a
    # bow-tie; the clamp above makes this rare, and it is recorded either way.
    if corridor.min_radius() < 0.6 * np.max(corridor.width):
        corridor = build(nominal, bend_deg=0.0, width_ratio=ratio,
                         offset_frac=offset, n_control=n_control,
                         length=length, basin=basin, rng=rng)
        corridor.bend_requested_deg = requested
    return corridor
```

</details>

<a id="corridor.rectangle"></a>

#### `rectangle()`

A straight corridor of constant width.

```python
rectangle(width, length=None, basin=None) -> Corridor
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `width` | `float` |  | width of the corridor [m] |
| `length` | `float` | `None` | length of the corridor [m]; None takes the setting |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |

**Returns** `Corridor`

**Used by** [`env.ASVLidarEnv._init_channel`](rl_policy_env.md#env.ASVLidarEnv._init_channel)

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L428), lines 428–432</sub>

```python
def rectangle(width: float, *, length: float = None,
              basin: Tuple[float, float] = None) -> Corridor:
    """A straight corridor of constant width."""
    return build(float(width), bend_deg=0.0, width_ratio=1.0, offset_frac=0.0,
                 length=length, basin=basin, rng=np.random.default_rng(0))
```

### 3.4 Basin mode

<a id="corridor.nav_polygon"></a>

#### `nav_polygon()`

Navigable polygon of basin mode: the basin shrunk by `inset`.

```python
nav_polygon(basin=None, inset=None) -> list
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |
| `inset` | `float` | `None` | distance kept from the basin's edge [m]; None takes the setting |

**Returns** `list` – corners (x, y) [m]

**Example**

```python
>>> nav_polygon((12.0, 26.0), inset=1.0)
[(1.0, 1.0), (11.0, 1.0), (11.0, 25.0), (1.0, 25.0)]
```

**How it works**

The basin's navigable rectangle, inset by 0.40 m.

**Used by** [`build_basin`](#corridor.build_basin), [`feasibility_st.solvable`](#feasibility_st.solvable), [`field_training._checked`](rl_policy_training.md#field_training._checked)

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L436), lines 436–440</sub>

```python
def nav_polygon(basin: Tuple[float, float] = None, inset: float = None) -> list:
    """Navigable polygon of basin mode: the basin shrunk by `inset`."""
    w, h = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    i = cfg.BASIN_NAV_INSET_M if inset is None else float(inset)
    return [(i, i), (w - i, i), (w - i, h - i), (i, h - i)]
```

<a id="corridor._ray_to_rectangle"></a>

#### `_ray_to_rectangle()`

Distance from each point along `direction` to the rectangle's boundary.

```python
_ray_to_rectangle(points, direction, rect) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | points inside the rectangle (x, y) [m] |
| `direction` | `np.ndarray` | unit vector (x, y) of the rays |
| `rect` |  | corners of the rectangle (x, y) [m] |

**Returns** `np.ndarray` – distances [m]

**How it works**

Distance from points inside a rectangle to its edge along a direction: the smallest positive
crossing of the x and y slabs.

**Used by** [`build_basin`](#corridor.build_basin)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L443"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 443–456 (14 lines)</summary>

```python
def _ray_to_rectangle(points: np.ndarray, direction: np.ndarray, rect) -> np.ndarray:
    """Distance from each point along `direction` to the rectangle's boundary.

    The points lie inside; the exit is the smallest positive slab crossing.
    """
    (x0, y0), _, (x1, y1), _ = rect
    out = np.full(len(points), np.inf)
    for axis, lo, hi in ((0, x0, x1), (1, y0, y1)):
        d = float(direction[axis])
        if abs(d) < 1e-12:
            continue
        bound = hi if d > 0 else lo
        out = np.minimum(out, (bound - points[:, axis]) / d)
    return np.maximum(out, 0.0)
```

</details>

<a id="corridor._clip_convex"></a>

#### `_clip_convex()`

Sutherland-Hodgman: `subject` clipped to the convex, CCW `clip`.

```python
_clip_convex(subject, clip) -> list
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `subject` | `list` | corners of the polygon to clip (x, y) [m] |
| `clip` | `list` | corners of the convex polygon to clip to (x, y) [m] |

**Returns** `list` – corners of the part they share (x, y) [m]

**How it works**

The **Sutherland–Hodgman** algorithm clips a polygon against a convex one, one clip edge at a time.
Each vertex pair of the subject is kept, cut at the edge, or dropped, depending on which side of
the edge its points lie.

**Used by** `Basin.band`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L459"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 459–485 (27 lines)</summary>

```python
def _clip_convex(subject: list, clip: list) -> list:
    """Sutherland-Hodgman: `subject` clipped to the convex, CCW `clip`."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def cut(p, q, a, b):
        dx, dy = q[0] - p[0], q[1] - p[1]
        ex, ey = b[0] - a[0], b[1] - a[1]
        denom = dx * ey - dy * ex
        t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / denom
        return (p[0] + t * dx, p[1] + t * dy)

    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        src, out = out, []
        for j in range(len(src)):
            p, q = src[j], src[(j + 1) % len(src)]
            if inside(q, a, b):
                if not inside(p, a, b):
                    out.append(cut(p, q, a, b))
                out.append(q)
            elif inside(p, a, b):
                out.append(cut(p, q, a, b))
        if not out:
            break
    return [(float(x), float(y)) for x, y in out]
```

</details>

**`_Band` and `Basin`**

A straight leg across the whole basin:

- its centreline is the leg itself;
- `h_plus` and `h_minus` are the clear distances to the basin's navigable edge on the starboard and
  port side at every station, and the width is their sum;
- the polygon is the inset basin;
- `half_width_on_side` normalises path following by the clearance **on the side of the deviation**;
- `band` gives a strip along the leg's line, clipped to the basin, used for head-on traffic to keep
  its side of the fairway.

<a id="corridor._Band"></a>

#### `class _Band`

The strip along the path that head-on targets keep to in basin mode.

```python
class _Band(_clipped=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `_clipped` | `list` | `None` | corners of the strip inside the navigable area (x, y) [m] |

**Used by** `Basin.band`

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L488), lines 488–497</sub>

```python
class _Band(Corridor):
    """The strip along the path that head-on targets keep to in basin mode.

    Constant width, cut off at the navigable polygon.
    """

    _clipped: list = None

    def polygon(self, spacing: float = POLYGON_SPACING_M) -> list:
        return list(self._clipped)
```

<a id="corridor.Basin"></a>

#### `class Basin`

A straight path inside the whole basin.

```python
class Basin(
    h_plus=None, h_minus=None, slant_requested_deg=0.0, slant_realised_deg=0.0, nav=None)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `h_plus` | `np.ndarray` | `None` | starboard clearance to P_nav, per station |
| `h_minus` | `np.ndarray` | `None` | port clearance to P_nav, per station |
| `slant_requested_deg` | `float` | `0.0` | slant of the path that was asked for [deg] |
| `slant_realised_deg` | `float` | `0.0` | slant of the path that resulted [deg] |
| `nav` | `list` | `None` | corners of the navigable area (x, y) [m] |

**Methods**

| Name | Purpose |
| --- | --- |
| `reference_path_points` | The leg from `start_s` to the goal; there is no Rule 9(a) offset to apply, because the leg is already off-centre by its own endpoints. |
| `half_width_on_side` | Clearance on the side of the deviation, clipped to `BASIN_H_SIDE_CLIP`. |

**Used by** [`build_basin`](#corridor.build_basin)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L500"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 500–589 (90 lines)</summary>

```python
@dataclass
class Basin(Corridor):
    """A straight path inside the whole basin.

    `centre` is the path from start to goal and `width` the clear water across it.  The polygon
    is the shrunken basin, not an offset of the path.
    """

    mode = "basin"
    h_plus: np.ndarray = None           # starboard clearance to P_nav, per station
    h_minus: np.ndarray = None          # port clearance to P_nav, per station
    slant_requested_deg: float = 0.0
    slant_realised_deg: float = 0.0
    nav: list = None

    def polygon(self, spacing: float = POLYGON_SPACING_M) -> list:
        return list(self.nav)

    def edges(self) -> Tuple[np.ndarray, np.ndarray]:
        n = self.normals()
        return (self.centre + n * self.h_minus[:, None],
                self.centre - n * self.h_plus[:, None])

    def reference_path_points(self, length: float = None,
                              start_s: float = 0.0) -> np.ndarray:
        """The leg from `start_s` to the goal; there is no Rule 9(a) offset to
        apply, because the leg is already off-centre by its own endpoints."""
        start = float(np.clip(start_s, 0.0, max(0.0, self.length - 1.0)))
        # Points 0.2 m apart: at 5 cm, float32 rounding would look like a bend on a slanted path.
        idx = np.flatnonzero(self.s >= start - 1e-9)
        step = max(1, int(round(0.2 / STATION_SPACING_M)))
        keep = np.unique(np.append(idx[::step], idx[-1]))
        return self.centre[keep].astype(np.float32)

    def clearances_at_s(self, s_query: float) -> Tuple[float, float]:
        s = float(s_query)
        return (float(np.interp(s, self.s, self.h_plus)),
                float(np.interp(s, self.s, self.h_minus)))

    def half_width_on_side(self, s_query: float, e_y: float) -> float:
        """Clearance on the side of the deviation, clipped to `BASIN_H_SIDE_CLIP`."""
        h_plus, h_minus = self.clearances_at_s(s_query)
        h = h_plus if float(e_y) > 0.0 else h_minus
        return float(np.clip(h, *cfg.BASIN_H_SIDE_CLIP))

    def band(self) -> Corridor:
        cached = getattr(self, "_band", None)
        if cached is not None:
            return cached
        half = float(np.min(np.minimum(self.h_plus, self.h_minus)))
        t = self.tangent(0)
        n = np.array([-t[1], t[0]])
        # The leg's line across the whole basin, so a target ahead of the goal
        # or astern of the start is still on the fairway.
        (x0, y0), _, (x1, y1), _ = self.nav
        reach = math.hypot(x1 - x0, y1 - y0)
        a = self.centre[0] - t * reach
        b = self.centre[-1] + t * reach
        strip = [tuple(a - n * half), tuple(b - n * half), tuple(b + n * half), tuple(a + n * half)]
        clipped = _clip_convex(strip, self.nav)
        length = float(np.linalg.norm(b - a))
        n_st = max(8, int(round(length / STATION_SPACING_M)) + 1)
        s = np.linspace(0.0, length, n_st)
        centre = a[None, :] + s[:, None] * t[None, :]
        band = _Band(centre=centre, width=np.full(n_st, 2.0 * half), s=s, basin=self.basin)
        band._clipped = clipped
        self._band = band
        return band

    def fits_basin(self, margin: float = 0.0) -> bool:
        return True

    def describe(self) -> dict:
        out = super().describe()
        out.update({
            "geometry_mode": "basin",
            "slant_requested_deg": self.slant_requested_deg,
            "slant_realised_deg": self.slant_realised_deg,
            "path_start": [float(v) for v in self.centre[0]],
            "path_goal": [float(v) for v in self.centre[-1]],
            "path_midpoint": [float(v) for v in 0.5 * (self.centre[0] + self.centre[-1])],
            "clearance_profile": self.clearance_profile(),
        })
        return out

    def clearance_profile(self) -> dict:
        mid = 0.5 * self.length
        ends = (0.0, mid, self.length)
        return {"h_plus": [round(self.clearances_at_s(s)[0], 3) for s in ends],
                "h_minus": [round(self.clearances_at_s(s)[1], 3) for s in ends]}
```

</details>

**`build_basin` and `sample_basin`**

Paper 2's layout: start y = 2 m and goal y = 22 m, with both x values drawn from 2.5–7.5 m. A
stage's slant cap pulls the goal's x toward the start's, and both the requested and the realised
slant are recorded.

<a id="corridor.build_basin"></a>

#### `build_basin()`

Build a leg across the open basin from its two end points.

```python
build_basin(start, goal, slant_requested_deg=None, basin=None) -> Basin
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `start`, `goal` | `Tuple[float, float]` |  | start and goal of the path (x, y) [m] |
| `slant_requested_deg` | `float` | `None` | slant of the path that was asked for [deg] |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |

**Returns** `Basin`

**Used by** [`sample_basin`](#corridor.sample_basin), [`scenario.ScenarioGenerator._sample_geometry`](#scenario.ScenarioGenerator._sample_geometry), [`p3_bridge.field_scenario`](field_trials_bridge.md#p3_bridge.field_scenario)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L592"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 592–612 (21 lines)</summary>

```python
def build_basin(start: Tuple[float, float], goal: Tuple[float, float], *,
                slant_requested_deg: float = None,
                basin: Tuple[float, float] = None) -> Basin:
    """A basin leg from explicit endpoints."""
    basin = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else tuple(basin)
    p0, p1 = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    length = float(np.linalg.norm(p1 - p0))
    n = max(8, int(round(length / STATION_SPACING_M)) + 1)
    s = np.linspace(0.0, length, n)
    t = (p1 - p0) / max(length, 1e-9)
    centre = p0[None, :] + s[:, None] * t[None, :]
    nav = nav_polygon(basin)
    port = np.array([-t[1], t[0]])
    h_minus = _ray_to_rectangle(centre, port, nav)
    h_plus = _ray_to_rectangle(centre, -port, nav)
    slant = math.degrees(math.atan2(float(t[0]), float(t[1])))
    return Basin(centre=centre, width=h_plus + h_minus, s=s, basin=basin,
                 h_plus=h_plus, h_minus=h_minus,
                 slant_requested_deg=float(slant if slant_requested_deg is None
                                           else slant_requested_deg),
                 slant_realised_deg=float(slant), nav=nav)
```

</details>

<a id="corridor.sample_basin"></a>

#### `sample_basin()`

Basin layout: fixed start and goal lines, both x drawn independently.

```python
sample_basin(rng, slant_max_deg=None, basin=None) -> Basin
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `slant_max_deg` | `Optional[float]` | `None` | largest slant of the path [deg]; None sets no limit |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |

**Returns** `Basin`

**Used by** [`env.ASVLidarEnv._init_channel`](rl_policy_env.md#env.ASVLidarEnv._init_channel), [`env_scenarios.ScenarioMixin._sample_layout`](rl_policy_env.md#env_scenarios.ScenarioMixin._sample_layout), [`scenario.ScenarioGenerator._sample_geometry`](#scenario.ScenarioGenerator._sample_geometry)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/corridor.py#L615"><code>static_dynamic_obstacles/src/corridor.py</code></a>, lines 615–629 (15 lines)</summary>

```python
def sample_basin(rng, *, slant_max_deg: Optional[float] = None,
                 basin: Tuple[float, float] = None) -> Basin:
    """Basin layout: fixed start and goal lines, both x drawn independently.

    With `slant_max_deg`, the goal is moved towards the start until the slant fits; the requested
    and the realised slant are both kept.
    """
    y0, y1 = float(cfg.BASIN_START_Y), float(cfg.BASIN_GOAL_Y)
    x0 = float(rng.uniform(*cfg.BASIN_X_RANGE))
    x1 = float(rng.uniform(*cfg.BASIN_X_RANGE))
    requested = math.degrees(math.atan2(x1 - x0, y1 - y0))
    if slant_max_deg is not None and abs(requested) > float(slant_max_deg):
        x1 = x0 + math.copysign(math.tan(math.radians(float(slant_max_deg))) * (y1 - y0),
                                x1 - x0)
    return build_basin((x0, y0), (x1, y1), slant_requested_deg=requested, basin=basin)
```

</details>

<a id="corridor.facility_walls"></a>

#### `facility_walls()`

The room around the basin, as seen by the LiDAR before the boundary gate.

```python
facility_walls(basin=None, margin=None) -> list
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `basin` | `Tuple[float, float]` | `None` | width and length of the basin [m]; None takes the setting |
| `margin` | `float` | `None` | distance from the basin's edge to the wall [m]; None takes the setting |

**Returns** `list` – corners (x, y) [m]

**How it works**

The room around the basin, 1.5 m beyond it. The simulated LiDAR sees these walls and the gate must
remove them, so the gate does the same work in simulation as at the basin.

**Used by** `env.ASVLidarEnv.__init__`

<sub>Source: [`static_dynamic_obstacles/src/corridor.py`](../asv-lidar/static_dynamic_obstacles/src/corridor.py#L633), lines 633–640</sub>

```python
def facility_walls(basin: Tuple[float, float] = None,
                   margin: float = None) -> list:
    """The room around the basin, as seen by the LiDAR before the boundary gate."""
    basin = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    margin = cfg.FACILITY_WALL_MARGIN if margin is None else float(margin)
    w, h = basin
    return [(-margin, -margin), (w + margin, -margin),
            (w + margin, h + margin), (-margin, h + margin)]
```

---

## 4. The target vessel (`targets.py`)

### 4.1 Behaviours

| Model | Behaviour | Used in |
| --- | --- | --- |
| `T-CV` | constant velocity and heading | training and evaluation |
| `T-RE` | compliant and reactive: the COLREGs velocity-obstacle rule applied from the target's side | evaluation only |
| `T-NC1` | stands on when it should give way | evaluation only |
| `T-NC2` | turns to **port** in a head-on | evaluation only |
| `T-NC3` | keeps the wrong side of the fairway (placed there at spawn) | evaluation only |
| `T-VS` | constant heading, one speed change on the approach | evaluation only (Paper 2 layout set) |

Only constant-velocity targets are used in training. A policy trained against co-operative targets
would learn to rely on co-operation, which COLREGs exists because no vessel can assume.

- The behaviour identifiers.
- Which classes are **confined** to the fairway: all but crossing, because a vessel crossing a
  narrow channel is not a channel user (Rule 9(d)).
- `HULL_OFFSETS`: an 11-point hull outline in the body frame (x forward, y starboard), 1.73 m long
  and 0.50 m wide, shared by the own ship and the target.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L28"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 28–50 (23 lines)</summary>

```python
# Behaviour identifiers
T_CV = "T-CV"
T_RE = "T-RE"
T_NC1 = "T-NC1"
T_NC2 = "T-NC2"
T_NC3 = "T-NC3"
T_VS = "T-VS"

BEHAVIOURS = (T_CV, T_RE, T_NC1, T_NC2, T_NC3, T_VS)
TRAINING_BEHAVIOURS = (T_CV,)
NON_COMPLIANT = (T_NC1, T_NC2, T_NC3)

# Classes whose target stays inside the channel
CONFINED_CLASSES = ("head_on", "overtaking", "being_overtaken", "null")
UNCONFINED_CLASSES = ("crossing",)                 # Rule 9(d)

# Outline of the hull about midships: x forward, y to starboard [m].  Own ship and target are the
# same class of vessel.
HULL_OFFSETS = (
    (0.865, 0.000), (0.780, 0.130), (0.600, 0.215), (0.250, 0.250),
    (-0.550, 0.250), (-0.865, 0.230), (-0.865, -0.230), (-0.550, -0.250),
    (0.250, -0.250), (0.600, -0.215), (0.780, -0.130),
)
```

</details>

<a id="targets.hull_polygon"></a>

#### `hull_polygon()`

`HULL_OFFSETS` placed at a pose; heading 0 is +y, clockwise positive.

```python
hull_polygon(x, y, heading_deg, offsets=HULL_OFFSETS) -> List[Tuple[float, float]]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | `float` |  | position of the vessel [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `offsets` | `Sequence` | `HULL_OFFSETS` | corners of the hull relative to its position, as (ahead, to starboard) [m] |

**Returns** `List[Tuple[float, float]]` – corners (x, y) [m]

**How it works**

Places the outline at a pose: each offset (f, l) goes to
$(x + f\sin\psi + l\cos\psi,\ y + f\cos\psi - l\sin\psi)$, using the forward vector (sin ψ, cos ψ) and the
starboard vector (cos ψ, −sin ψ).

**Used by** [`field_training._straight_clearance`](rl_policy_training.md#field_training._straight_clearance), [`field_training._inside_box`](rl_policy_training.md#field_training._inside_box), [`paper2_set.nominal_check`](rl_policy_evaluation.md#paper2_set.nominal_check), `scenario._contact_free_dcpa_cached`, [`scenario.crossing_escape_feasible`](#scenario.crossing_escape_feasible) and 3 more

<sub>Source: [`static_dynamic_obstacles/src/targets.py`](../asv-lidar/static_dynamic_obstacles/src/targets.py#L53), lines 53–60</sub>

```python
def hull_polygon(x: float, y: float, heading_deg: float,
                 offsets: Sequence = HULL_OFFSETS) -> List[Tuple[float, float]]:
    """`HULL_OFFSETS` placed at a pose; heading 0 is +y, clockwise positive."""
    a = math.radians(float(heading_deg))
    sin_a, cos_a = math.sin(a), math.cos(a)
    return [(float(x) + fwd * sin_a + lat * cos_a,
             float(y) + fwd * cos_a - lat * sin_a)
            for fwd, lat in offsets]
```

### 4.2 The `Target` class

A target has a position, a heading, a speed, a behaviour, its encounter class and confinement, and
optional extras:

- `speed_profile` (`T-VS`): hold the speed until a time, then ramp to a final speed;
- `stop_box`: for field-feasible scenarios, the target stops if its hull would leave this box, as a
  real boat would be stopped short of the wall.

The private fields remember a target's reaction. `velocity` is speed × (sin ψ, cos ψ).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L64"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 64–103 (40 lines)</summary>

```python
@dataclass
class Target:
    """One target ship with a behaviour model."""

    x: float
    y: float
    heading: float                       # deg, compass
    speed: float                         # m/s
    behaviour: str = T_CV
    encounter_class: str = "null"
    confined: bool = True
    corridor: object = None              # set for confined targets
    # T-VS only: (time of the change [s], final speed [m/s], acceleration [m/s^2])
    speed_profile: Optional[Tuple[float, float, float]] = None
    # Field scenarios only: (xmin, xmax, ymin, ymax); a target about to leave it stops for good.
    stop_box: Optional[Tuple[float, float, float, float]] = None
    _stopped: bool = field(default=False, repr=False)

    # Latched on first engagement, for the reactive and non-compliant models.
    _reacted: bool = field(default=False, repr=False)
    _t: float = field(default=0.0, repr=False)
    # Set by `clamp_to_corridor` when the edge stops a target that has manoeuvred; it then keeps
    # the heading of the edge.
    _edge_hold: bool = field(default=False, repr=False)
    _course0: Optional[float] = field(default=None, repr=False)
    _plan_course: Optional[float] = field(default=None, repr=False)
    _next_plan: float = field(default=0.0, repr=False)
    _side_latched: bool = field(default=False, repr=False)

    @property
    def heading_deg(self) -> float:
        return float(self.heading)

    @property
    def velocity(self) -> np.ndarray:
        a = math.radians(self.heading)
        return np.array([self.speed * math.sin(a), self.speed * math.cos(a)])

    def hull(self) -> List[Tuple[float, float]]:
        return hull_polygon(self.x, self.y, self.heading)
```

</details>

<a id="targets.Target.step"></a>

#### `Target.step()`

Move the target ship by one time step, and let it react if its behaviour says so.

```python
Target.step(dt, own=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dt` | `float` |  | time step [s] |
| `own` |  | `None` | state of the own ship, for targets that react to it; None for the others |

**How it works**

One step: advance the time; a stopped target stays put; apply the speed profile; apply the behaviour
model (only non-constant-velocity models, and only with the own ship's state given); move along the
velocity, unless the hull would leave the stop box, in which case it stops for good.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L105"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 105–123 (19 lines)</summary>

```python
def step(self, dt: float, *, own=None) -> None:
    """Advance one step.  `own`, the own-ship state, is needed by the reactive models only."""
    self._t += float(dt)
    if self._stopped:
        return
    if self.speed_profile is not None:
        self._vary_speed(dt)
    if self.behaviour != T_CV and own is not None:
        self._react(dt, own)

    v = self.velocity
    nx, ny = self.x + float(v[0]) * dt, self.y + float(v[1]) * dt
    if self.stop_box is not None:
        x0, x1, y0, y1 = self.stop_box
        xs, ys = zip(*hull_polygon(nx, ny, self.heading))
        if min(xs) < x0 or max(xs) > x1 or min(ys) < y0 or max(ys) > y1:
            self.speed, self._stopped = 0.0, True
            return
    self.x, self.y = nx, ny
```

</details>

<a id="targets.Target._react"></a>

#### `Target._react()`

Behaviours other than constant velocity.

```python
Target._react(dt, own) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `dt` | `float` | time step [s] |
| `own` |  | state of the own ship |

**How it works**

- `T-NC1`, `T-NC3` and `T-VS` hold course.
- `T-RE` uses the velocity-obstacle rule (below).
- `T-NC2` turns to port at 8°/s while a head-on encounter is engaged: closest approach ahead within
  25 s and closer than 1.5 × the required separation.

**Used by** [`Target.step`](#targets.Target.step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L125"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 125–150 (26 lines)</summary>

```python
def _react(self, dt: float, own) -> None:
    """Behaviours other than constant velocity.

    T-NC3 is not here: it starts on the wrong side of the channel and holds its course.
    """
    if self.behaviour in (T_NC1, T_NC3, T_VS):
        return                        # holds course; T-VS varies speed only
    if self.behaviour == T_RE:
        self._react_vo(dt, own)
        return

    import cpa_cri as cc
    p_os = (float(own["x"]), float(own["y"]))
    p_ts = (self.x, self.y)
    dcpa, tcpa = cc.cpa(p_os, own["velocity"], p_ts, self.velocity)

    engaged = 0.0 < tcpa < cfg.T_ENGAGE and dcpa < cfg.KAPPA_ENG * 2.0 * cfg.DOMAIN_LATERAL
    if not engaged:
        return

    if self.behaviour == T_NC2:
        # Turns to port in a head-on, the classic violation of Rule 14.
        if self.encounter_class == "head_on" and not self._edge_hold:
            self._turn(-TURN_RATE_DPS * dt)
            self._reacted = True
        return
```

</details>

**`_vary_speed` and `_react_vo`**

`T-RE` behaves well from its own side. Every 0.5 s it:

1. classifies the encounter with the own ship as *its* traffic;
2. keeps the side rule active from the moment the encounter is live until the target stops closing
   (Rules 8(d) and 16: keep clear until finally past);
3. picks a course with the classical comparator's velocity-obstacle selector: altering to starboard
   and passing astern when giving way, standing on otherwise, returning to its course once clear.

It turns toward that course at 8°/s at most. A confined target that has met the fairway edge stops
manoeuvring and keeps the edge heading.

<a id="targets.Target._vary_speed"></a>

#### `Target._vary_speed()`

T-VS: keep the speed until the time of the change, then approach the final speed.

```python
Target._vary_speed(dt) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `dt` | `float` | time step [s] |

**Used by** [`Target.step`](#targets.Target.step)

<sub>Source: [`static_dynamic_obstacles/src/targets.py`](../asv-lidar/static_dynamic_obstacles/src/targets.py#L152), lines 152–159</sub>

```python
def _vary_speed(self, dt: float) -> None:
    """T-VS: keep the speed until the time of the change, then approach the final speed."""
    t_change, v_final, accel = (float(v) for v in self.speed_profile)
    if self._t < t_change:
        return
    step = float(accel) * float(dt)
    gap = v_final - self.speed
    self.speed = v_final if abs(gap) <= step else self.speed + math.copysign(step, gap)
```

<a id="targets.Target._react_vo"></a>

#### `Target._react_vo()`

T-RE: the COLREGs-VO rule, applied from the target's side.

```python
Target._react_vo(dt, own) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `dt` | `float` | time step [s] |
| `own` |  | state of the own ship |

**Used by** [`Target._react`](#targets.Target._react)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L161"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 161–197 (37 lines)</summary>

```python
def _react_vo(self, dt: float, own) -> None:
    """T-RE: the COLREGs-VO rule, applied from the target's side.

    At every decision the target classifies the encounter with the own ship as its traffic and
    takes the course that `colregs_vo.select_velocity` picks at its own speed.  It returns to
    its course once the pass is clear.  Unlike the comparator, the side to pass on is held
    until the vessels stop closing, and the clearance is `TARGET_RE_HARD_GAP_M`.  It ignores
    static panels, and stops manoeuvring at the channel's edge.
    """
    import constant_temp as ct
    from classical import colregs_vo as kvo
    if self._course0 is None:
        self._course0 = float(self.heading)
    if self._plan_course is None or self._t + 1e-9 >= self._next_plan:
        self._next_plan = self._t + cfg.UPDATE_RATE
        p = np.array([self.x, self.y])
        h = math.radians(self.heading)
        p_own = np.array([float(own["x"]), float(own["y"])])
        v_own = np.asarray(own["velocity"], dtype=float)
        h_own = math.radians(float(own["heading"]))
        cls = kvo.classify(p, h, self.speed, p_own, v_own, h_own)
        other = kvo.Target(p_own, v_own, h_own, cls)
        # Once the encounter is live, keep to the side until past and clear (Rule 8(d)).
        closing, live = kvo.encounter_state(other, p, self.velocity)
        self._side_latched = closing and (live or self._side_latched)
        prev = None if self._plan_course is None else math.radians(self._plan_course)
        choice = kvo.select_velocity(p, h, self.speed, math.radians(self._course0), self.speed,
                                     [other], prev_course=prev, speed_fractions=(1.0,),
                                     side_live=self._side_latched,
                                     hard_gap=ct.TARGET_RE_HARD_GAP_M)
        self._plan_course = math.degrees(choice.course) % 360.0
        if abs(_wrap(self._plan_course - self._course0)) > 1.0:
            self._reacted = True
    if self._edge_hold:
        return                        # the fairway edge ended the manoeuvre
    delta = _wrap(self._plan_course - self.heading)
    self._turn(max(-TURN_RATE_DPS * dt, min(TURN_RATE_DPS * dt, delta)))
```

</details>

<sub>Source: [`static_dynamic_obstacles/src/targets.py`](../asv-lidar/static_dynamic_obstacles/src/targets.py#L199), lines 199–208</sub>

```python
    def _turn(self, delta_deg: float) -> None:
        self.heading = (self.heading + float(delta_deg)) % 360.0


def _wrap(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


# Turn rate of the reactive target
TURN_RATE_DPS = 8.0                      # [deg/s], provisional
```

### 4.3 Confinement

**`is_confined` and `confinement_violation`**

How far a confined target's hull lies outside its fairway: the largest distance from a hull point
outside the polygon to the polygon's edge, or `None` when inside or unconfined. The polygon is
passed in, because rebuilding it at every call was 40 % of the simulator's run time.

<a id="targets.is_confined"></a>

#### `is_confined()`

Does this class keep the target inside the channel?

```python
is_confined(encounter_class) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `encounter_class` | `str` | encounter type: `head_on`, `crossing`, `overtaking`, `being_overtaken`, `null` (an unrelated target) or `no_target` |

**Returns** `bool`

**Used by** [`scenario.ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt), [`scenario.ScenarioGenerator._containment_ok`](#scenario.ScenarioGenerator._containment_ok)

<sub>Source: [`static_dynamic_obstacles/src/targets.py`](../asv-lidar/static_dynamic_obstacles/src/targets.py#L212), lines 212–214</sub>

```python
def is_confined(encounter_class: str) -> bool:
    """Does this class keep the target inside the channel?"""
    return str(encounter_class) not in UNCONFINED_CLASSES
```

<a id="targets.confinement_violation"></a>

#### `confinement_violation()`

How far a confined target is outside its channel [m]; None if inside or unconfined.

```python
confinement_violation(target, corridor, polygon=None) -> Optional[float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `target` | `Target` |  | the target vessel (`Target`) |
| `corridor` |  |  | the navigable geometry (`Corridor` or `Basin`) |
| `polygon` |  | `None` | corners of the polygon, (x, y) [m] |

**Returns** `Optional[float]` – distance [m], or None

**Used by** [`scenario.ScenarioGenerator._track_inside`](#scenario.ScenarioGenerator._track_inside), [`clamp_to_corridor`](#targets.clamp_to_corridor)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L217"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 217–234 (18 lines)</summary>

```python
def confinement_violation(target: Target, corridor,
                          polygon=None) -> Optional[float]:
    """How far a confined target is outside its channel [m]; None if inside or unconfined."""
    if not target.confined or corridor is None:
        return None
    import boundary_raycast as br
    # Pass the polygon when available.  `Corridor.polygon()` rebuilds the
    # outline from 500 stations on every call, and testing the 11 hull vertices
    # one call at a time multiplied that: together they were 40 % of every
    # environment step, the single largest cost in the simulator.
    poly = corridor.polygon() if polygon is None else polygon
    hull = np.asarray(target.hull(), dtype=float)
    inside = np.asarray(br.points_in_polygon(hull[:, 0], hull[:, 1], poly), dtype=bool)
    if inside.all():
        return None
    outside = hull[~inside]
    dist = br.points_boundary_distance(outside[:, 0], outside[:, 1], poly)
    return float(np.max(dist))
```

</details>

<a id="targets.clamp_to_corridor"></a>

#### `clamp_to_corridor()`

Keep a confined target inside the channel by turning it towards the channel's direction.

```python
clamp_to_corridor(target, corridor, polygon=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `target` | `Target` |  | the target vessel (`Target`) |
| `corridor` |  |  | the navigable geometry (`Corridor` or `Basin`) |
| `polygon` |  | `None` | corners of the polygon, (x, y) [m] |

**How it works**

Keeps a confined target in the fairway without making it reactive:

1. Its heading is set to the channel's direction at the nearest centreline station, keeping its own
   direction of travel.
2. It is nudged inward only as far as the breach plus 0.1 m. Snapping it to the centreline would put
   overtakers onto the own ship's track.
3. A target that had already manoeuvred is marked as holding the edge.

**Used by** [`env.ASVLidarEnv._simulate_interval`](rl_policy_env.md#env.ASVLidarEnv._simulate_interval), [`nominal.nominal_encounter`](#nominal.nominal_encounter), `oracle_feasibility.physics_step`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/targets.py#L237"><code>static_dynamic_obstacles/src/targets.py</code></a>, lines 237–262 (26 lines)</summary>

```python
def clamp_to_corridor(target: Target, corridor, polygon=None) -> None:
    """Keep a confined target inside the channel by turning it towards the channel's direction."""
    if not target.confined or corridor is None:
        return
    if confinement_violation(target, corridor, polygon) is None:
        return

    # Nearest centreline station, then adopt its tangent direction.
    violation = confinement_violation(target, corridor, polygon)
    if target._reacted:
        target._edge_hold = True         # the manoeuvre has used up the room
    deltas = corridor.centre - np.array([target.x, target.y])
    index = int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))
    tangent = corridor.tangent(index)
    along = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
    # A target running *against* the channel keeps its own sense of direction.
    if abs(((target.heading - along + 180.0) % 360.0) - 180.0) > 90.0:
        along = (along + 180.0) % 360.0
    target.heading = along
    # Move inward only as far as needed, so that the target keeps its lateral position.
    toward_centre = deltas[index]        # from the target to the centre station
    normal = np.array([-float(tangent[1]), float(tangent[0])])
    lateral = float(np.dot(toward_centre, normal))
    shift = min(abs(lateral), float(violation or 0.0) + 0.1)
    target.x += float(normal[0]) * math.copysign(shift, lateral)
    target.y += float(normal[1]) * math.copysign(shift, lateral)
```

</details>

---

## 5. Static panels (`obstacles.py`)

Paper 2's sampler of 1 m square panels around the path. It draws from NumPy's global random stream,
which the environment seeds at reset, so a seed reproduces the layout.

- `make_box` builds a square.
- `boxes_overlap` tests two boxes' bounding boxes, with padding.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L26"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 26–48 (23 lines)</summary>

```python
# Placement limits shared by several generators.
MIN_START_GOAL_GAP = 2.5      # keep obstacles clear of the start/goal regions
NEAR_PATH_START_GOAL_GAP = 3.0
MAP_EDGE_MARGIN = 0.05


def make_box(cx: float, cy: float, size: float) -> Box:
    """Axis-aligned square obstacle centred on (cx, cy)."""
    h = 0.5 * float(size)
    return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


def boxes_overlap(a: Box, b: Box, pad: float = 0.15) -> bool:
    ax = [p[0] for p in a]
    ay = [p[1] for p in a]
    bx = [p[0] for p in b]
    by = [p[1] for p in b]
    return not (
        max(ax) + pad < min(bx)
        or max(bx) + pad < min(ax)
        or max(ay) + pad < min(by)
        or max(by) + pad < min(ay)
    )
```

</details>

<a id="obstacles.ObstacleSampler.sample"></a>

### `ObstacleSampler.sample()`

Draw a layout of panels from one of five families.

```python
ObstacleSampler.sample(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]` – the panels

**How it works**

Chooses one of five layout families with the configured probabilities:

| Family | Layout |
| --- | --- |
| normal | panels on or beside the path |
| target side | the side the vessel would recover to is left open, the wide side blocked: punishes a wide bypass |
| field repair | perturbations of a recorded layout the earlier policy failed on |
| gate | two panels either side of the path, leaving a passable gap |
| off path | distractors far enough off the path to ignore |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L64"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 64–83 (20 lines)</summary>

```python
def sample(self, num_obs: int) -> List[Box]:
    num_obs = max(0, int(num_obs))
    if num_obs <= 0:
        self.mode_used = "none"
        return []

    probs = np.asarray(cfg.TRAIN_SCENARIO_PROBS, dtype=np.float64)
    probs = probs / np.sum(probs)
    self.mode_used = str(np.random.choice(cfg.TRAIN_SCENARIO_MODES, p=probs))

    if self.mode_used == "target_side":
        return self.target_side(num_obs)
    if self.mode_used == "gate":
        return self.gate(num_obs)
    if self.mode_used == "field_repair":
        return self.field_repair(num_obs)
    if self.mode_used == "offpath":
        layout = self._fill([], num_obs, self.one_offpath, tries=300)
        return layout if len(layout) >= num_obs else self.normal(num_obs)
    return self.normal(num_obs)
```

</details>

- `inside_map` checks a panel lies inside the map.
- `_accept` adds a panel if it fits, does not overlap the others, and is at least 2.5 m from the
  start and the goal.
- `_fill` tops a layout up with a generator.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L86"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 86–117 (32 lines)</summary>

```python
def inside_map(self, obs: Box, margin: float = MAP_EDGE_MARGIN) -> bool:
    xs = [p[0] for p in obs]
    ys = [p[1] for p in obs]
    return (min(xs) >= margin and max(xs) <= self.map_width - margin
            and min(ys) >= margin and max(ys) <= self.map_height - margin)

def _accept(self, layout: List[Box], obs: Box, pad: float = 0.25) -> bool:
    """Append `obs` to `layout` if it fits, does not clash, and clears start/goal."""
    if not self.inside_map(obs):
        return False
    if any(boxes_overlap(obs, existing, pad=pad) for existing in layout):
        return False

    cx = float(np.mean([p[0] for p in obs]))
    cy = float(np.mean([p[1] for p in obs]))
    if np.hypot(cx - self.start[0], cy - self.start[1]) < MIN_START_GOAL_GAP:
        return False
    if np.hypot(cx - self.goal[0], cy - self.goal[1]) < MIN_START_GOAL_GAP:
        return False

    layout.append(obs)
    return True

def _fill(self, layout: List[Box], num_obs: int, make_candidate, tries: int, pad: float = 0.25) -> List[Box]:
    """Top a layout up to `num_obs` using a single-obstacle generator."""
    for _ in range(tries):
        if len(layout) >= num_obs:
            break
        candidate = make_candidate()
        if candidate:
            self._accept(layout, candidate[0], pad=pad)
    return layout
```

</details>

<a id="obstacles.ObstacleSampler.one_near_path"></a>

### `ObstacleSampler.one_near_path()`

One obstacle on or slightly beside the reference path.

```python
ObstacleSampler.one_near_path() -> List[Box]
```

**Returns** `List[Box]`

**How it works**

A panel at a random point between 25 % and 70 % of the path, on the path or offset sideways along
the path's normal, kept clear of the start and goal.

**Used by** [`ObstacleSampler.normal`](#obstacles.ObstacleSampler.normal), [`ObstacleSampler.gate`](#obstacles.ObstacleSampler.gate), [`ObstacleSampler.field_repair`](#obstacles.ObstacleSampler.field_repair)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L120"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 120–150 (31 lines)</summary>

```python
def one_near_path(self) -> List[Box]:
    """One obstacle on or slightly beside the reference path."""
    s_total = self.path.length
    if s_total <= 1e-6:
        return []
    feasible = np.where(
        (self.path.s >= cfg.OBSTACLE_PATH_START_FRAC * s_total)
        & (self.path.s <= cfg.OBSTACLE_PATH_END_FRAC * s_total)
    )[0]
    if feasible.size == 0:
        return []

    for _ in range(100):
        idx = int(np.random.choice(feasible))
        if np.random.rand() < cfg.OBSTACLE_CENTER_PROB:
            lateral = 0.0
        else:
            side = -1.0 if np.random.rand() < 0.5 else 1.0
            lateral = side * float(np.random.uniform(
                cfg.OBSTACLE_LATERAL_OFFSET_MIN, cfg.OBSTACLE_LATERAL_OFFSET_MAX))

        centre = self.path.points[idx].astype(np.float32) + lateral * self.path.left_normal(idx)
        cx, cy = float(centre[0]), float(centre[1])

        margin = 0.5 * cfg.OBSTACLE_SIZE + 0.25
        if not (margin <= cx <= self.map_width - margin and margin <= cy <= self.map_height - margin):
            continue
        if (np.hypot(cx - self.start[0], cy - self.start[1]) > NEAR_PATH_START_GOAL_GAP
                and np.hypot(cx - self.goal[0], cy - self.goal[1]) > NEAR_PATH_START_GOAL_GAP):
            return [make_box(cx, cy, cfg.OBSTACLE_SIZE)]
    return []
```

</details>

**`one_offpath`, `normal` and `gate`**

Two panels either side of a point on the path, with a gap of 1.35–2.25 m between them and small
random shifts. Any further panels are distractors. It falls back to `normal` if no gate fits.

<a id="obstacles.ObstacleSampler.one_offpath"></a>

### `ObstacleSampler.one_offpath()`

One distractor obstacle, far enough off the path to be ignorable.

```python
ObstacleSampler.one_offpath() -> List[Box]
```

**Returns** `List[Box]`

**Used by** [`ObstacleSampler.gate`](#obstacles.ObstacleSampler.gate), [`ObstacleSampler.field_repair`](#obstacles.ObstacleSampler.field_repair)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L152"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 152–165 (14 lines)</summary>

```python
def one_offpath(self) -> List[Box]:
    """One distractor obstacle, far enough off the path to be ignorable."""
    for _ in range(100):
        frac = float(np.random.uniform(cfg.OBSTACLE_PATH_START_FRAC, cfg.OBSTACLE_PATH_END_FRAC))
        centre, tangent, normal_left = self.path.frame_at_frac(frac)
        side = -1.0 if np.random.rand() < 0.5 else 1.0
        lateral = side * float(np.random.uniform(cfg.OFFPATH_LATERAL_MIN, cfg.OFFPATH_LATERAL_MAX))
        along = float(np.random.uniform(-0.50, 0.50))
        p = centre + along * tangent + lateral * normal_left

        obs = make_box(float(p[0]), float(p[1]), cfg.OBSTACLE_SIZE)
        if self.inside_map(obs):
            return [obs]
    return []
```

</details>

<a id="obstacles.ObstacleSampler.normal"></a>

### `ObstacleSampler.normal()`

Independent near-path obstacles, rejecting overlaps.

```python
ObstacleSampler.normal(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]`

**Used by** `boundary_raycast.PoseNoise.perturb`, [`corridor.sample`](#corridor.sample), [`env.ASVLidarEnv._sample_ego`](rl_policy_env.md#env.ASVLidarEnv._sample_ego), [`ObstacleSampler.sample`](#obstacles.ObstacleSampler.sample), [`ObstacleSampler.gate`](#obstacles.ObstacleSampler.gate) and 11 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L168"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 168–181 (14 lines)</summary>

```python
def normal(self, num_obs: int) -> List[Box]:
    """Independent near-path obstacles, rejecting overlaps."""
    num_obs = max(0, int(num_obs))
    layout: List[Box] = []
    for _ in range(300):
        if len(layout) >= num_obs:
            break
        candidate = self.one_near_path()
        if not candidate:
            continue
        if any(boxes_overlap(candidate[0], existing, pad=0.25) for existing in layout):
            continue
        layout.append(candidate[0])
    return layout
```

</details>

<a id="obstacles.ObstacleSampler.gate"></a>

### `ObstacleSampler.gate()`

Two obstacles either side of the path, leaving a drivable gap.

```python
ObstacleSampler.gate(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]`

**Used by** [`ObstacleSampler.sample`](#obstacles.ObstacleSampler.sample), [`ObstacleSampler.target_side`](#obstacles.ObstacleSampler.target_side)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L183"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 183–222 (40 lines)</summary>

```python
def gate(self, num_obs: int) -> List[Box]:
    """Two obstacles either side of the path, leaving a drivable gap."""
    num_obs = max(0, int(num_obs))
    if num_obs <= 0:
        return []
    if num_obs == 1:
        return self.one_near_path()

    layout: List[Box] = []
    for _ in range(80):
        frac = float(np.random.uniform(*cfg.GATE_PATH_FRAC_RANGE))
        centre, tangent, normal_left = self.path.frame_at_frac(frac)

        gap = float(np.random.uniform(*cfg.GATE_GAP_RANGE))
        extra = float(np.random.uniform(*cfg.GATE_LATERAL_EXTRA))
        lateral_mag = 0.5 * gap + 0.5 * cfg.OBSTACLE_SIZE + extra
        along_jitter = float(np.random.uniform(-cfg.GATE_CENTER_JITTER_ALONG, cfg.GATE_CENTER_JITTER_ALONG))
        lat_jitter = float(np.random.uniform(-cfg.GATE_CENTER_JITTER_LATERAL, cfg.GATE_CENTER_JITTER_LATERAL))

        base = centre + along_jitter * tangent
        left = base + (lateral_mag + lat_jitter) * normal_left
        right = base - (lateral_mag - lat_jitter) * normal_left

        trial: List[Box] = []
        left_ok = self._accept(trial, make_box(float(left[0]), float(left[1]), cfg.OBSTACLE_SIZE), pad=0.15)
        if left_ok and self._accept(trial, make_box(float(right[0]), float(right[1]), cfg.OBSTACLE_SIZE), pad=0.15):
            layout = trial
            break

    if len(layout) < min(2, num_obs):
        return self.normal(num_obs)

    # Any extra obstacles are distractors, not new centre blockers.
    for _ in range(200):
        if len(layout) >= num_obs:
            break
        candidate = self.one_offpath() if np.random.rand() < 0.60 else self.one_near_path()
        if candidate:
            self._accept(layout, candidate[0], pad=0.25)
    return layout[:num_obs]
```

</details>

**`field_repair` and `target_side`**

One panel slightly off the path on the side to be blocked, a farther one on that side, and one on
the open side placed to leave a corridor. The open side is chosen at random.

<a id="obstacles.ObstacleSampler.field_repair"></a>

### `ObstacleSampler.field_repair()`

Perturbations of the recorded side-choice failure layout.

```python
ObstacleSampler.field_repair(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]`

**Used by** [`ObstacleSampler.sample`](#obstacles.ObstacleSampler.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L224"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 224–251 (28 lines)</summary>

```python
def field_repair(self, num_obs: int) -> List[Box]:
    """Perturbations of the recorded side-choice failure layout."""
    num_obs = max(0, int(num_obs))
    if num_obs <= 0:
        return []
    if num_obs == 1:
        return self.one_near_path()

    layout: List[Box] = []
    for base_frac, base_lat in list(zip(cfg.FIELD_REPAIR_PATH_FRACS, cfg.FIELD_REPAIR_LATERALS))[:num_obs]:
        jitter = np.random.uniform(-cfg.FIELD_REPAIR_FRAC_JITTER, cfg.FIELD_REPAIR_FRAC_JITTER)
        frac = float(np.clip(base_frac + jitter, 0.25, 0.75))
        centre, tangent, normal_left = self.path.frame_at_frac(frac)

        lateral = float(base_lat + np.random.uniform(-cfg.FIELD_REPAIR_LAT_JITTER, cfg.FIELD_REPAIR_LAT_JITTER))
        along = float(np.random.uniform(-0.35, 0.35))
        p = centre + along * tangent + lateral * normal_left
        size = float(np.random.uniform(0.85, 1.05) * cfg.OBSTACLE_SIZE)
        self._accept(layout, make_box(float(p[0]), float(p[1]), size), pad=0.20)

    for _ in range(200):
        if len(layout) >= num_obs:
            break
        candidate = self.one_near_path() if np.random.rand() < 0.5 else self.one_offpath()
        if candidate:
            self._accept(layout, candidate[0], pad=0.25)

    return layout[:num_obs] if len(layout) >= num_obs else self.normal(num_obs)
```

</details>

<a id="obstacles.ObstacleSampler.target_side"></a>

### `ObstacleSampler.target_side()`

Leave the side towards the path passable and block the wide side.

```python
ObstacleSampler.target_side(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]`

**Used by** [`ObstacleSampler.sample`](#obstacles.ObstacleSampler.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L253"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 253–292 (40 lines)</summary>

```python
def target_side(self, num_obs: int) -> List[Box]:
    """Leave the side towards the path passable and block the wide side."""
    num_obs = max(0, int(num_obs))
    if num_obs <= 0:
        return []
    if num_obs == 1:
        return self._one_target_side(num_obs)

    # For a vertical path the left normal points roughly along -x, so
    # open_sign = -1 leaves a starboard corridor and +1 mirrors the layout.
    open_sign = -1.0 if np.random.rand() < cfg.TARGET_SIDE_RIGHT_PROB else +1.0
    blocked_sign = -open_sign

    start_frac = float(np.random.uniform(*cfg.TARGET_SIDE_PATH_FRAC_RANGE))
    start_centre, start_tangent, start_normal = self.path.frame_at_frac(start_frac)

    # A near-path obstacle that nudges the vessel without closing the
    # corridor, then two farther obstacles that make the wrong side tempting.
    lateral0 = blocked_sign * float(np.random.uniform(0.05, 0.35))
    p0 = start_centre + float(np.random.uniform(-0.25, 0.25)) * start_tangent + lateral0 * start_normal
    candidates = [(p0, float(np.random.uniform(0.85, 1.05) * cfg.OBSTACLE_SIZE))]

    for frac_shift, lat_range, sign in [
        (0.12, cfg.TARGET_SIDE_BLOCKED_OFFSET_RANGE, blocked_sign),
        (0.17, cfg.TARGET_SIDE_CORRIDOR_OFFSET_RANGE, open_sign),
    ]:
        frac = float(np.clip(start_frac + frac_shift + np.random.uniform(-0.035, 0.035), 0.28, 0.78))
        centre, tangent, normal_left = self.path.frame_at_frac(frac)
        lateral = sign * float(np.random.uniform(*lat_range))
        lateral += float(np.random.uniform(-cfg.TARGET_SIDE_LATERAL_JITTER, cfg.TARGET_SIDE_LATERAL_JITTER))
        along = float(np.random.uniform(-cfg.TARGET_SIDE_ALONG_JITTER, cfg.TARGET_SIDE_ALONG_JITTER))
        candidates.append((centre + along * tangent + lateral * normal_left,
                           float(np.random.uniform(0.85, 1.05) * cfg.OBSTACLE_SIZE)))

    layout: List[Box] = []
    for p, size in candidates[:min(num_obs, len(candidates))]:
        self._accept(layout, make_box(float(p[0]), float(p[1]), size), pad=0.20)

    self._fill(layout, num_obs, self.one_offpath, tries=200)
    return layout[:num_obs] if len(layout) >= num_obs else self.gate(num_obs)
```

</details>

<a id="obstacles.ObstacleSampler._one_target_side"></a>

### `ObstacleSampler._one_target_side()`

Single slightly off-centre obstacle, so the clearer side is a choice.

```python
ObstacleSampler._one_target_side(num_obs) -> List[Box]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Box]`

**Used by** [`ObstacleSampler.target_side`](#obstacles.ObstacleSampler.target_side)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/obstacles.py#L294"><code>static_dynamic_obstacles/src/obstacles.py</code></a>, lines 294–307 (14 lines)</summary>

```python
def _one_target_side(self, num_obs: int) -> List[Box]:
    """Single slightly off-centre obstacle, so the clearer side is a choice."""
    layout: List[Box] = []
    for _ in range(80):
        frac = float(np.random.uniform(*cfg.TARGET_SIDE_PATH_FRAC_RANGE))
        centre, tangent, normal_left = self.path.frame_at_frac(frac)
        side_sign = -1.0 if np.random.rand() < cfg.TARGET_SIDE_RIGHT_PROB else +1.0
        lateral = side_sign * float(np.random.uniform(0.35, 0.75))
        along = float(np.random.uniform(-cfg.TARGET_SIDE_ALONG_JITTER, cfg.TARGET_SIDE_ALONG_JITTER))
        p = centre + along * tangent + lateral * normal_left
        size = float(np.random.uniform(0.85, 1.05) * cfg.OBSTACLE_SIZE)
        if self._accept(layout, make_box(float(p[0]), float(p[1]), size), pad=0.20):
            return layout
    return self.normal(num_obs)
```

</details>

---

## 6. The scenario generator (`scenario.py`)

### 6.1 Purpose and order

One generator serves training, the evaluation sets and the studies, under one seed scheme, so their
distributions cannot drift apart. For each seed:

1. the encounter class;
2. the geometry (basin leg or channel);
3. the target's kinematics: crossing angle CT, speed ratio, the wanted DCPA and TCPA;
4. **solve backwards** for the target's spawn position;
5. **validate**: the realised class, containment, range and escape rules. A failure rejects the
   kinematics and draws again (the geometry is kept);
6. the number of static panels;
7. the scenario record.

Every rejection is counted by class, width and reason. The rejection rate per width is itself a
result: it shows at what width an encounter class stops being constructible at all, independently of
any policy.

### 6.2 Records

<a id="scenario.Scenario"></a>

#### `class Scenario`

One generated episode: channel, path, panels, target and the encounter they give.

```python
class Scenario(
    case_id, encounter_class, seed, nominal_width=0.0, width_ratio=1.0, bend_deg=0.0,
    bend_requested_deg=0.0, path_offset_frac=0.0, target_spawn=(0.0, 0.0), target_heading=0.0,
    target_speed=0.0, target_behaviour=tgt.T_CV, target_confined=True, speed_ratio=1.0,
    ct_deg=0.0, dcpa_m=0.0, tcpa_s=0.0, spawn_range_m=0.0, own_spawn=(0.0, 0.0),
    own_heading=0.0, n_obstacles=0, obstacles=(), flags=field(default_factory=dict),
    rejection_count=0, suite_version=cfg.SUITE_VERSION, geometry_mode='channel',
    slant_requested_deg=0.0, slant_realised_deg=0.0, path_midpoint=(0.0, 0.0),
    clearance_profile=field(default_factory=dict), w_eff_at_cpa=0.0, field_replicable=True)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `case_id` | `str` |  | name of the episode in the logs |
| `encounter_class` | `str` |  | encounter type: `head_on`, `crossing`, `overtaking`, `being_overtaken`, `null` (an unrelated target) or `no_target` |
| `seed` | `int` |  | seed of the random numbers |
| `nominal_width` | `float` | `0.0` | mean channel width [m] |
| `width_ratio` | `float` | `1.0` | largest width over smallest width |
| `bend_deg` | `float` | `0.0` | bend of the channel that resulted [deg] |
| `bend_requested_deg` | `float` | `0.0` | bend that was asked for [deg] |
| `path_offset_frac` | `float` | `0.0` | offset of the path towards starboard, as a share of the half-width |
| `target_spawn` | `Tuple[float, float]` | `(0.0, 0.0)` | start of the target (x, y) [m] |
| `target_heading` | `float` | `0.0` | its heading [deg] |
| `target_speed` | `float` | `0.0` | its speed [m/s] |
| `target_behaviour` | `str` | `tgt.T_CV` | how it moves (`T-CV`: constant course and speed) |
| `target_confined` | `bool` | `True` | it stays inside the channel |
| `speed_ratio` | `float` | `1.0` | target speed over own speed |
| `ct_deg` | `float` | `0.0` | heading-crossing angle: target heading less own heading [deg] |
| `dcpa_m` | `float` | `0.0` | drawn distance of the closest point of approach [m] |
| `tcpa_s` | `float` | `0.0` | drawn time to it [s] |
| `spawn_range_m` | `float` | `0.0` | range between the vessels at the start [m] |
| `own_spawn` | `Tuple[float, float]` | `(0.0, 0.0)` | start of the own ship (x, y) [m] |
| `own_heading` | `float` | `0.0` | its heading [deg] |
| `n_obstacles` | `int` | `0` | number of panels asked for |
| `obstacles` | `tuple` | `()` | static obstacles, each a list of corners (x, y) [m] |
| `flags` | `Dict[str, object]` | `field(default_factory=dict)` | fixed choices and labels of the case |
| `rejection_count` | `int` | `0` | draws rejected before this one |
| `suite_version` | `str` | `cfg.SUITE_VERSION` | version of the generator |
| `geometry_mode` | `str` | `'channel'` | `basin` or `channel` |
| `slant_requested_deg` | `float` | `0.0` | slant of the path that was asked for [deg] |
| `slant_realised_deg` | `float` | `0.0` | slant of the path that resulted [deg] |
| `path_midpoint` | `Tuple[float, float]` | `(0.0, 0.0)` | middle of the path (x, y) [m] |
| `clearance_profile` | `Dict[str, list]` | `field(default_factory=dict)` | clear water on each side along the path |
| `w_eff_at_cpa` | `float` | `0.0` | channel width at the own start [m] (the name says CPA, but the start is what is stored) |
| `field_replicable` | `bool` | `True` | the layout can be set up in the basin |

**Methods**

| Name | Purpose |
| --- | --- |
| `to_record` | JSON-ready dict with sorted keys. |
| `digest` | SHA-256 of the record, for the test-set manifest. |

**How it works**

Everything needed to rebuild the episode:

- the corridor parameters;
- the target's spawn, heading, speed, behaviour and confinement, and the drawn speed ratio, CT,
  DCPA, TCPA and spawn range;
- the own ship's spawn and heading;
- the panels;
- flags, the rejection count, the suite version and the geometry mode.

`to_record` gives a JSON-ready dictionary. `digest` is the SHA-256 of its sorted serialisation, used
to check that a cached scenario is unchanged.

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt), [`p3_bridge.field_scenario`](field_trials_bridge.md#p3_bridge.field_scenario)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L38"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 38–90 (53 lines)</summary>

```python
@dataclass
class Scenario:
    """One generated episode."""

    case_id: str
    encounter_class: str
    seed: int
    # corridor
    nominal_width: float = 0.0
    width_ratio: float = 1.0
    bend_deg: float = 0.0
    bend_requested_deg: float = 0.0
    path_offset_frac: float = 0.0
    # target
    target_spawn: Tuple[float, float] = (0.0, 0.0)
    target_heading: float = 0.0
    target_speed: float = 0.0
    target_behaviour: str = tgt.T_CV
    target_confined: bool = True
    speed_ratio: float = 1.0
    ct_deg: float = 0.0
    dcpa_m: float = 0.0
    tcpa_s: float = 0.0
    spawn_range_m: float = 0.0
    # own ship
    own_spawn: Tuple[float, float] = (0.0, 0.0)
    own_heading: float = 0.0
    # scene
    n_obstacles: int = 0
    obstacles: tuple = ()
    flags: Dict[str, object] = field(default_factory=dict)
    rejection_count: int = 0
    suite_version: str = cfg.SUITE_VERSION
    # geometry
    geometry_mode: str = "channel"
    slant_requested_deg: float = 0.0
    slant_realised_deg: float = 0.0
    path_midpoint: Tuple[float, float] = (0.0, 0.0)
    clearance_profile: Dict[str, list] = field(default_factory=dict)
    w_eff_at_cpa: float = 0.0
    field_replicable: bool = True

    def to_record(self) -> dict:
        """JSON-ready dict with sorted keys."""
        record = asdict(self)
        record["obstacles"] = [[list(map(float, p)) for p in poly]
                               for poly in self.obstacles]
        return record

    def digest(self) -> str:
        """SHA-256 of the record, for the test-set manifest."""
        serialised = json.dumps(self.to_record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialised.encode("utf-8")).hexdigest()
```

</details>

**`RejectionLog` and `_width_bucket`**

The ledger counts attempts, rejections and cap-outs (200 attempts without success) by class, width
stratum (wide, intermediate, narrow, or basin) and reason.

<a id="scenario.RejectionLog"></a>

#### `class RejectionLog`

Rejected draws by (class, width group, reason).

```python
class RejectionLog(
    counts=field(default_factory=Counter), attempts=field(default_factory=Counter),
    capped=field(default_factory=Counter))
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `counts` | `Counter` | `field(default_factory=Counter)` | rejected draws by (class, width group, reason) |
| `attempts` | `Counter` | `field(default_factory=Counter)` | draws by (class, width group) |
| `capped` | `Counter` | `field(default_factory=Counter)` | scenarios given up by (class, width group) |

**Used by** `ScenarioGenerator.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L93"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 93–124 (32 lines)</summary>

```python
@dataclass
class RejectionLog:
    """Rejected draws by (class, width group, reason)."""

    counts: Counter = field(default_factory=Counter)
    attempts: Counter = field(default_factory=Counter)
    capped: Counter = field(default_factory=Counter)

    def record(self, encounter_class: str, width: float, reason: str) -> None:
        self.counts[(encounter_class, _width_bucket(width), reason)] += 1

    def attempt(self, encounter_class: str, width: float) -> None:
        self.attempts[(encounter_class, _width_bucket(width))] += 1

    def cap_out(self, encounter_class: str, width: float) -> None:
        self.capped[(encounter_class, _width_bucket(width))] += 1

    def rate(self, encounter_class: str = None) -> float:
        rejects = sum(n for (c, _w, _r), n in self.counts.items()
                      if encounter_class in (None, c))
        tries = sum(n for (c, _w), n in self.attempts.items()
                    if encounter_class in (None, c))
        return 0.0 if tries == 0 else rejects / tries

    def summary(self) -> dict:
        return {
            "by_class_width_reason": {f"{c}|{w}|{r}": n
                                      for (c, w, r), n in sorted(self.counts.items())},
            "attempts": {f"{c}|{w}": n for (c, w), n in sorted(self.attempts.items())},
            "cap_outs": {f"{c}|{w}": n for (c, w), n in sorted(self.capped.items())},
            "overall_rate": self.rate(),
        }
```

</details>

<a id="scenario._width_bucket"></a>

#### `_width_bucket()`

Width group, cut at the predicted thresholds; "basin" is a group of its own.

```python
_width_bucket(width) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `width` | channel width [m], or `basin` |

**Returns** `str`

**Used by** `RejectionLog.record`, `RejectionLog.attempt`, `RejectionLog.cap_out`

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L127), lines 127–136</sub>

```python
def _width_bucket(width) -> str:
    """Width group, cut at the predicted thresholds; "basin" is a group of its own."""
    if isinstance(width, str):
        return width
    w_cross, w_over = width_thresholds()["crossing"], width_thresholds()["overtaking"]
    if width >= w_cross:
        return "wide"
    if width >= w_over:
        return "intermediate"
    return "narrow"
```

<a id="scenario.width_thresholds"></a>

#### `width_thresholds()`

Channel width [m] below which the usual manoeuvre of each class has no room.

```python
width_thresholds(a_abeam=None, w_wall=None, u_nom=None, k=0.5) -> dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `a_abeam` | `float` | `None` | radius of the ship domain abeam [m]; None takes the setting |
| `w_wall` | `float` | `None` | clearance to the wall [m]; None takes the setting |
| `u_nom` | `float` | `None` | own speed [m/s]; None takes the setting |
| `k` | `float` | `0.5` | speed of the overtaken vessel as a share of the own speed |

**Returns** `dict` – width for each class [m], and the time abreast in an overtaking [s]

**How it works**

The predicted widths at which each rule becomes the governing one:

- head-on: 2(a + w), with a the domain's abeam extent and w the wall clearance;
- crossing: 4(a + w), because a vessel keeping to starboard under Rule 9(a) has only a quarter of
  the width on its starboard side;
- overtaking: the head-on width plus the pose drift accumulated while the two vessels are abreast,
  $2\rho\,t_{exp}$, with $t_{exp} = (a_{fore} + a_{aft} + L_{pp})/(U_{OS} - U_{TS})$.

**Used by** [`_width_bucket`](#scenario._width_bucket), `suite.constants_snapshot`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L140"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 140–158 (19 lines)</summary>

```python
def width_thresholds(a_abeam: float = None, w_wall: float = None,
                     u_nom: float = None, k: float = 0.5) -> dict:
    """Channel width [m] below which the usual manoeuvre of each class has no room.

    Crossing: a vessel that keeps to starboard has only a quarter of the width on that side.
    Overtaking: the vessels lie abreast for `t_exp`, over which the pose error grows.
    """
    a = cfg.DOMAIN_LATERAL if a_abeam is None else float(a_abeam)
    w = cfg.W_WALL if w_wall is None else float(w_wall)
    u = cfg.U_NOM if u_nom is None else float(u_nom)

    head_on = 2.0 * a + 2.0 * w
    crossing = 4.0 * (a + w)
    closing = max((1.0 - float(k)) * u, 1e-6)
    t_exp = (cfg.DOMAIN_FORE + cfg.DOMAIN_AFT + cfg.LBP) / closing
    overtaking = head_on + 2.0 * cfg.RHO_POSE_DRIFT * t_exp

    return {"head_on": head_on, "overtaking": overtaking, "crossing": crossing,
            "t_exp_s": t_exp}
```

</details>

### 6.3 Sampling

<a id="scenario.ScenarioGenerator.sample"></a>

#### `ScenarioGenerator.sample()`

One scenario, or None if no draw passed the checks.

```python
ScenarioGenerator.sample(
    seed, case_id='', encounter_class=None, width=None, behaviour=tgt.T_CV, flags=None,
    geometry_mode=None) -> Optional[Scenario]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `seed` | `int` |  | seed of the random numbers |
| `case_id` | `str` | `''` | name of the episode in the logs |
| `encounter_class` | `Optional[str]` | `None` | encounter type: `head_on`, `crossing`, `overtaking`, `being_overtaken`, `null` (an unrelated target) or `no_target` |
| `width` | `Optional[float]` | `None` | channel width [m]; None leaves it to the stage |
| `behaviour` | `str` | `tgt.T_CV` | how the target moves: `T-CV` keeps its course and speed; the others react or change speed |
| `flags` | `Optional[dict]` | `None` | fixed choices of a named case, such as the path, the crossing side or the speed ratio |
| `geometry_mode` | `Optional[str]` | `None` | `basin` or `channel`; None leaves it to the stage |

**Returns** `Optional[Scenario]`

**How it works**

1. A random generator is seeded from the seed.
2. The class is chosen (or forced).
3. For crossings, whether this draw should be one of the labelled 20 % without a lawful escape is
   decided once, not per attempt.
4. The geometry is sampled **once**: a rejection rejects the kinematics, not the channel. Resampling
   the channel would bias the widths toward those that admit a target easily.
5. Up to 200 attempts follow. The first valid one is returned with its rejection count; a cap-out
   is logged and returns `None`.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L172"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 172–212 (41 lines)</summary>

```python
def sample(self, seed: int, *, case_id: str = "",
           encounter_class: Optional[str] = None,
           width: Optional[float] = None,
           behaviour: str = tgt.T_CV,
           flags: Optional[dict] = None,
           geometry_mode: Optional[str] = None) -> Optional[Scenario]:
    """One scenario, or None if no draw passed the checks.

    `geometry_mode` forces "basin" or "channel"; otherwise the stage's `p_basin` decides.  A
    given `width` implies a channel.
    """
    rng = np.random.default_rng(int(seed))
    stage = cfg.CURRICULUM_STAGES[self.stage]
    cls = encounter_class or self._sample_class(rng, stage)
    # Drawn once per scenario; drawn per attempt, rejections would shrink the realised share.
    self._want_unescapable = (cls == "crossing"
                              and bool(rng.uniform() < cfg.CROSSING_UNESCAPABLE_FRAC))

    # The channel is sampled once: repeating it per attempt would favour easy widths.
    flags = dict(flags or {})
    # Optional stage key `dense_straight_share`: this share of the draws with at least
    # `dense_panels` panels gets a straight path.
    self._pre_obstacles, self._force_straight = None, False
    share = stage.get("dense_straight_share")
    if share is not None:
        self._pre_obstacles = self._sample_obstacle_count(rng)
        self._force_straight = (self._pre_obstacles >= int(stage.get("dense_panels", 3))
                                and rng.uniform() < float(share))
    channel = self._sample_geometry(rng, stage, width, cls, geometry_mode, flags)
    key = _ledger_key(channel)

    for attempt in range(cfg.GENERATOR_MAX_ATTEMPTS):
        self.rejections.attempt(cls, key)
        scenario = self._attempt(rng, cls, channel, case_id, int(seed),
                                 behaviour, flags, attempt)
        if scenario is not None:
            scenario.rejection_count = attempt
            return scenario

    self.rejections.cap_out(cls, key)
    return None
```

</details>

<a id="scenario.ScenarioGenerator._sample_geometry"></a>

#### `ScenarioGenerator._sample_geometry()`

Basin or channel for this episode.

```python
ScenarioGenerator._sample_geometry(rng, stage, width, cls, geometry_mode, flags=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `rng` |  | random number generator (`numpy.random.Generator`) |
| `stage` |  | settings of the curriculum stage |
| `width` |  | channel width [m]; None leaves it to the stage |
| `cls` |  | encounter type |
| `geometry_mode` |  | `basin` or `channel`; None leaves it to the stage |
| `flags` | `None` | fixed choices of a named case, such as the path, the crossing side or the speed ratio |

**Returns** the geometry (`Basin` or `Corridor`)

**How it works**

Basin or channel:

- the classes whose rule depends on width use a channel with probability 1 − `p_basin`; the others
  always use the basin;
- named cases may fix the basin leg and the own ship's start;
- channels respect a minimum width per class.

**Used by** [`ScenarioGenerator.sample`](#scenario.ScenarioGenerator.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L214"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 214–244 (31 lines)</summary>

```python
def _sample_geometry(self, rng, stage, width, cls, geometry_mode, flags=None):
    """Basin or channel for this episode.

    Null and being-overtaken targets are not drawn in the narrowest channels.
    """
    mode = geometry_mode
    if mode is None:
        p_basin = (float(stage.get("p_basin", 1.0)) if cls in cfg.CHANNEL_CLASSES
                   else 1.0)
        mode = ("channel" if width else
                "basin" if rng.uniform() < p_basin else "channel")
    flags = flags or {}
    if mode == "basin":
        # A named case fixes its path.
        if flags.get("basin_leg"):
            start, goal = flags["basin_leg"]
            channel = corr.build_basin(tuple(start), tuple(goal))
            # ... and possibly where the own ship starts on it.
            if flags.get("own_start_s") is not None:
                channel.start_s_override = float(flags["own_start_s"])
            return channel
        return corr.sample_basin(rng, slant_max_deg=(0.0 if getattr(self, "_force_straight", False)
                                                     else stage.get("slant_max")))
    if not width:
        lo, hi = stage["width"]
        lo = max(float(lo), float(cfg.CHANNEL_MIN_WIDTH_BY_CLASS.get(cls, 0.0)))
        stage = dict(stage, width=(min(lo, hi), hi))
    channel = self._sample_corridor(rng, stage, width)
    if "offset" in flags:
        channel.offset_frac = float(flags["offset"])
    return channel
```

</details>

**`_sample_class` and `_sample_corridor`**

The bend quota is tracked as a running balance, so the requested share of bends is met exactly
rather than only on average. In Paper 3 bends are off.

<a id="scenario.ScenarioGenerator._sample_class"></a>

#### `ScenarioGenerator._sample_class()`

Draw the encounter type with the weights of the stage.

```python
ScenarioGenerator._sample_class(rng, stage) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rng` | random number generator (`numpy.random.Generator`) |
| `stage` | settings of the curriculum stage |

**Returns** `str` – encounter type

**Used by** [`ScenarioGenerator.sample`](#scenario.ScenarioGenerator.sample)

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L246), lines 246–251</sub>

```python
def _sample_class(self, rng, stage) -> str:
    allowed = stage["classes"]
    # A stage may set its own class weights.
    table = stage.get("weights") or cfg.CLASS_SAMPLE_WEIGHTS
    weights = np.array([table[c] for c in allowed], dtype=float)
    return str(rng.choice(allowed, p=weights / weights.sum()))
```

<a id="scenario.ScenarioGenerator._sample_corridor"></a>

#### `ScenarioGenerator._sample_corridor()`

Channel for this episode.

```python
ScenarioGenerator._sample_corridor(rng, stage, width)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rng` | random number generator (`numpy.random.Generator`) |
| `stage` | settings of the curriculum stage |
| `width` | channel width [m]; None leaves it to the stage |

**Returns** the corridor

**Used by** [`ScenarioGenerator._sample_geometry`](#scenario.ScenarioGenerator._sample_geometry)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L253"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 253–268 (16 lines)</summary>

```python
def _sample_corridor(self, rng, stage, width):
    """Channel for this episode.

    `_bend_debt` counts how far the share of bends is behind its target, because a wide channel
    may not leave room for the bend that was asked for.
    """
    want_bend = stage["bend"] and self._bend_debt >= 0.0
    channel = corr.sample(
        rng,
        width_range=(width, width) if width else stage["width"],
        vary_width=stage["vary"],
        allow_bend=stage["bend"],
        force_bend=want_bend,
    )
    self._bend_debt += (cfg.CORRIDOR_BEND_FRACTION - (1.0 if channel.has_bend else 0.0))
    return channel
```

</details>

### 6.4 One attempt

<a id="scenario.ScenarioGenerator._attempt"></a>

#### `ScenarioGenerator._attempt()`

Draw one candidate and check it.

```python
ScenarioGenerator._attempt(
    rng, cls, channel, case_id, seed, behaviour, flags, attempt) -> Optional[Scenario]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rng` | random number generator (`numpy.random.Generator`) |
| `cls` | encounter type |
| `channel` | the navigable geometry (`Corridor` or `Basin`) |
| `case_id` | name of the episode in the logs |
| `seed` | seed of the random numbers |
| `behaviour` | how the target moves: `T-CV` keeps its course and speed; the others react or change speed |
| `flags` | fixed choices of a named case, such as the path, the crossing side or the speed ratio |
| `attempt` | number of the draw |

**Returns** `Optional[Scenario]` – the scenario, or None when a check failed

**How it works**

1. The own ship starts at the first path point, heading along the path.
2. A no-target scenario only needs its panel count.
3. Otherwise the target is solved backwards (or placed, for null).
4. **Round-trip check:** the encounter class is recomputed from the realised positions and must
   equal the requested one. CT and the bearing are drawn independently, so some draws land in a
   neighbouring class, and without this check they would be mislabelled.
5. **Containment:** confined targets must start, and stay up to the closest approach, inside their
   fairway. Crossing targets have their own rule.
6. **Escape label (crossings):** whether a lawful escape works must match the label drawn for this
   sample.
7. The target fields and labels are filled in.

**Used by** [`ScenarioGenerator.sample`](#scenario.ScenarioGenerator.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L270"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 270–342 (73 lines)</summary>

```python
def _attempt(self, rng, cls, channel, case_id, seed, behaviour, flags,
             attempt) -> Optional[Scenario]:
    width = _ledger_key(channel)
    start_s = own_start_s(cls, channel)
    path_points = channel.reference_path_points(start_s=start_s)
    if len(path_points) < 2:
        self.rejections.record(cls, width, "degenerate_path")
        return None

    own = path_points[0].astype(float)
    tangent = path_points[1] - path_points[0]
    own_heading = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))

    scenario = Scenario(
        case_id=case_id or f"gen-{seed}", encounter_class=cls, seed=seed,
        nominal_width=channel.nominal_width, width_ratio=channel.width_ratio,
        bend_deg=channel.bend_deg,
        bend_requested_deg=channel.bend_requested_deg,
        path_offset_frac=channel.offset_frac,
        own_spawn=(float(own[0]), float(own[1])), own_heading=own_heading,
        target_behaviour=behaviour, flags=dict(flags),
    )
    # An attribute rather than a field, so the record and its hash are unchanged.
    scenario.channel = channel
    _record_geometry(scenario, channel, start_s)

    if cls == "no_target":
        scenario.n_obstacles = self._obstacle_count(rng)
        return scenario

    solved = (self._place_null(rng, own, own_heading) if cls == "null"
              else self._backward_solve(rng, cls, own, own_heading, channel, flags))
    if solved is None:
        self.rejections.record(cls, width, "spawn_unsolvable")
        return None

    # --- the round-trip check ------------------------------------------------------------
    # Check the class of the finished geometry; the classifier calls a null encounter "none".
    expected = enc.NONE if cls == "null" else cls
    realised = self._classify(own, own_heading, solved)
    if realised != expected:
        self.rejections.record(cls, width, f"class_mismatch_{realised}")
        return None

    if not self._containment_ok(cls, solved, channel):
        self.rejections.record(cls, width, "containment")
        return None

    escapable = None
    if cls == "crossing":
        escapable = crossing_escape_feasible(own, own_heading, solved, channel)
        if escapable == bool(getattr(self, "_want_unescapable", False)):
            self.rejections.record(cls, width, "escape_label_mismatch")
            return None

    scenario.target_spawn = (solved["x"], solved["y"])
    scenario.target_heading = solved["heading"]
    scenario.target_speed = solved["speed"]
    scenario.target_confined = tgt.is_confined(cls)
    scenario.speed_ratio = solved["k"]
    scenario.ct_deg = solved["ct"]
    scenario.dcpa_m = solved["dcpa"]
    scenario.tcpa_s = solved["tcpa"]
    scenario.spawn_range_m = solved["range"]
    # Labels, kept out of the record
    scenario.dcpa_below_floor = solved.get("below_floor")
    scenario.dcpa_floor_m = solved.get("floor")
    scenario.crossing_escapable = escapable
    scenario.n_obstacles = self._obstacle_count(rng)
    # Clear width where the encounter happens
    scenario.w_eff_at_cpa = float(channel.width_at_s(
        start_s + cfg.U_NOM * max(float(solved.get("tcpa", 0.0)), 0.0)))
    return scenario
```

</details>

<a id="scenario.ScenarioGenerator._backward_solve"></a>

#### `ScenarioGenerator._backward_solve()`

Find the start of a target that will produce the wanted DCPA and TCPA.

```python
ScenarioGenerator._backward_solve(
    rng, cls, own, own_heading, channel, flags=None) -> Optional[dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `cls` |  |  | encounter type |
| `own` |  |  | own position (x, y) at the start [m] |
| `own_heading` |  |  | own heading at the start [deg] |
| `channel` |  |  | the navigable geometry (`Corridor` or `Basin`) |
| `flags` | `Optional[dict]` | `None` | fixed choices of a named case, such as the path, the crossing side or the speed ratio |

**Returns** `Optional[dict]` – the target's start, or None

**How it works**

The **backward solve**. Given the own ship's position $p_{OS}$, heading unit vector $h_{OS}$ and speed
$U_{OS}$, and the sampled CT, speed ratio k, $T_0$ (TCPA) and $d_0$ (DCPA):

$$\psi_{TS} = \psi_{OS} + CT,\qquad v_{rel} = U_{OS}h_{OS} - U_{TS}h_{TS},\qquad \hat n = \pm\,\perp(v_{rel})/|v_{rel}|$$

$$p_{TS}(T_0) = p_{OS} + U_{OS}T_0\,h_{OS} + d_0\,\hat n,\qquad p_{TS}(0) = p_{TS}(T_0) - U_{TS}T_0\,h_{TS}$$

At the time of closest approach $T_0$, the target sits $d_0$ to one side of where the own ship will
be, perpendicular to the relative motion. The spawn is that point moved back along the target's own
velocity. The spawn range must lie in the class's interval.

The DCPA is **sampled explicitly**. Without it every target would sit on the own ship's projected
track, every encounter would require an alteration, and the policy would learn "always alter"
instead of "alter when needed".

Being-overtaken DCPAs are floored at the contact-free clearance for this angle and speed ratio, plus
`D_SAFE`.

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L344"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 344–404 (61 lines)</summary>

```python
def _backward_solve(self, rng, cls, own, own_heading, channel,
                    flags: Optional[dict] = None) -> Optional[dict]:
    """Start of a target that produces the sampled DCPA `d0` and TCPA `t0`.

        psi_TS    = psi_OS + CT
        v_rel     = U_OS h_OS - U_TS h_TS
        p_TS(t0)  = p_OS(0) + U_OS t0 h_OS + d0 n        n: unit normal of v_rel
        p_TS(0)   = p_TS(t0) - U_TS t0 h_TS

    Sampling the DCPA matters: if every target passed at zero distance, the policy would learn
    to alter always instead of when needed.
    """
    flags = flags or {}
    # Named cases may fix the crossing side and the speed ratio.
    port_share = (cfg.CROSSING_PORT_SHARE_TRAINING
                  if self.seed_namespace == "training" else None)
    ct = _sample_ct(rng, cls, side=flags.get("side"), port_share=port_share)
    k = (float(flags["speed_ratio"]) if flags.get("speed_ratio") is not None
         else float(rng.uniform(*cfg.CLASS_SPEED_RATIO[cls])))
    u_os, u_ts = cfg.U_NOM, k * cfg.U_NOM

    tcpa_lo, tcpa_hi = cfg.class_tcpa_range(cls)
    t0 = float(rng.uniform(tcpa_lo, tcpa_hi)) if tcpa_hi > 0 else 0.0

    dcpa_max = cfg.CLASS_DCPA_MAX[cls]
    below_floor = None
    if dcpa_max is None:
        d0 = float(rng.uniform(cfg.NULL_MIN_DCPA, cfg.NULL_MIN_DCPA + 3.0))
    elif cls == "being_overtaken":
        # DCPA starts where the hulls cannot touch, for this angle and speed ratio.
        floor = contact_free_dcpa(ct, k) + float(cfg.BEING_OVERTAKEN_FLOOR_MARGIN)
        upper = max(float(dcpa_max), floor + float(cfg.BEING_OVERTAKEN_ABOVE_FLOOR_SPAN))
        below_floor = bool(rng.uniform() < cfg.BEING_OVERTAKEN_BELOW_FLOOR_FRAC)
        d0 = float(rng.uniform(0.0, floor) if below_floor
                   else rng.uniform(floor, upper))
    else:
        d0 = float(rng.uniform(0.0, dcpa_max))
    side = float(rng.choice([-1.0, 1.0]))

    psi_ts = (own_heading + ct) % 360.0
    h_os = _unit(own_heading)
    h_ts = _unit(psi_ts)

    v_rel = u_os * h_os - u_ts * h_ts
    speed_rel = float(np.linalg.norm(v_rel))
    if speed_rel < 1e-6:
        return None
    n_hat = side * np.array([v_rel[1], -v_rel[0]]) / speed_rel

    at_cpa = own + u_os * t0 * h_os + d0 * n_hat
    spawn = at_cpa - u_ts * t0 * h_ts
    r0 = float(np.linalg.norm(spawn - own))

    lo, hi = cfg.class_spawn_range(cls, k)
    if not (lo <= r0 <= hi):
        return None

    return {"x": float(spawn[0]), "y": float(spawn[1]), "heading": psi_ts,
            "speed": u_ts, "k": k, "ct": ct, "dcpa": d0, "tcpa": t0,
            "range": r0, "below_floor": below_floor,
            "floor": floor if cls == "being_overtaken" else None}
```

</details>

<a id="scenario.ScenarioGenerator._place_null"></a>

#### `ScenarioGenerator._place_null()`

Place a null target: at range, on a nearly parallel course, without a close approach.

```python
ScenarioGenerator._place_null(rng, own, own_heading) -> Optional[dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rng` | random number generator (`numpy.random.Generator`) |
| `own` | own position (x, y) at the start [m] |
| `own_heading` | own heading at the start [deg] |

**Returns** `Optional[dict]` – the target's start, or None

**How it works**

The null class is **placed, not solved**: there is no closest approach to solve from. The target is
put at 8–15 m, off the bow and stern, on a near-parallel course at a similar speed. The draw is kept
only if the closest approach is either beyond the episode or wider than 4 m, so the correct behaviour
is to hold course.

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L406"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 406–433 (28 lines)</summary>

```python
def _place_null(self, rng, own, own_heading) -> Optional[dict]:
    """Place a null target: at range, on a nearly parallel course, without a close approach.

    It has no CPA to solve backwards from, so it is placed and then checked.
    """
    ct = _sample_ct(rng, "null")
    k = float(rng.uniform(*cfg.CLASS_SPEED_RATIO["null"]))
    lo, hi = cfg.class_spawn_range("null")
    r0 = float(rng.uniform(lo, hi))

    # Neither dead ahead nor dead astern
    bearing = float(rng.uniform(20.0, 160.0)) * float(rng.choice([-1.0, 1.0]))
    psi_ts = (own_heading + ct) % 360.0
    direction = _unit(own_heading + bearing)
    spawn = np.asarray(own, dtype=float) + r0 * direction

    u_os, u_ts = cfg.U_NOM, k * cfg.U_NOM
    dcpa, tcpa = cc.cpa(tuple(own), u_os * _unit(own_heading),
                        tuple(spawn), u_ts * _unit(psi_ts))

    # The CPA must lie beyond the episode or be wide.
    horizon_s = cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE
    if dcpa < cfg.NULL_MIN_DCPA and 0.0 < tcpa < horizon_s:
        return None

    return {"x": float(spawn[0]), "y": float(spawn[1]), "heading": psi_ts,
            "speed": u_ts, "k": k, "ct": ct, "dcpa": float(dcpa),
            "tcpa": float(tcpa), "range": r0}
```

</details>

**`_classify` and `_containment_ok`**

- Confined targets must be inside their fairway, with the whole hull along the whole track to the
  closest approach.
- Crossing targets in basin mode start anywhere in the basin and must stay in the water.
- In a channel narrower than the basin, a crossing target starts outside the corridor.

<a id="scenario.ScenarioGenerator._classify"></a>

#### `ScenarioGenerator._classify()`

Class computed from the finished geometry.

```python
ScenarioGenerator._classify(own, own_heading, solved) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `own` | own position (x, y) at the start [m] |
| `own_heading` | own heading at the start [deg] |
| `solved` | the target's start: position, heading, speed, TCPA and crossing angle |

**Returns** `str`

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt)

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L435), lines 435–439</sub>

```python
def _classify(self, own, own_heading, solved) -> str:
    """Class computed from the finished geometry."""
    return enc.classify(
        (float(own[0]), float(own[1])), own_heading, cfg.U_NOM,
        (solved["x"], solved["y"]), solved["heading"], solved["speed"])
```

<a id="scenario.ScenarioGenerator._containment_ok"></a>

#### `ScenarioGenerator._containment_ok()`

Confined targets start and stay inside the channel; crossing targets start outside it.

```python
ScenarioGenerator._containment_ok(cls, solved, channel) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `cls` | encounter type |
| `solved` | the target's start: position, heading, speed, TCPA and crossing angle |
| `channel` | the navigable geometry (`Corridor` or `Basin`) |

**Returns** `bool`

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L441"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 441–458 (18 lines)</summary>

```python
def _containment_ok(self, cls, solved, channel) -> bool:
    """Confined targets start and stay inside the channel; crossing targets start outside it."""
    import boundary_raycast as br
    band = confinement_geometry(cls, channel)
    poly = band.polygon()
    inside = br.point_in_polygon(solved["x"], solved["y"], poly)
    if tgt.is_confined(cls):
        # The whole hull, along its track up to the CPA
        return bool(inside) and self._track_inside(cls, solved, band, poly)
    # A crossing target (Rule 9(d)) starts in the basin but outside the channel ...
    in_basin = (0.0 <= solved["x"] <= cfg.MAP_WIDTH
                and 0.0 <= solved["y"] <= cfg.MAP_HEIGHT)
    # ... or anywhere, if the channel is the whole basin.
    if channel.mode == "basin":
        envelope = br.rectangle(cfg.MAP_WIDTH, cfg.MAP_HEIGHT)
        return bool(in_basin and self._track_inside(cls, solved, channel, envelope))
    spans_basin = channel.nominal_width >= cfg.MAP_WIDTH - 1e-6
    return bool(in_basin and (spans_basin or not inside))
```

</details>

The panel count is drawn uniformly from the stage's range, or with weights where the stage gives
them.

<a id="scenario.ScenarioGenerator._track_inside"></a>

#### `ScenarioGenerator._track_inside()`

True when the whole hull stays inside the area along the target's track.

```python
ScenarioGenerator._track_inside(cls, solved, channel, poly) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `cls` | encounter type |
| `solved` | the target's start: position, heading, speed, TCPA and crossing angle |
| `channel` | the navigable geometry (`Corridor` or `Basin`) |
| `poly` | corners of the area (x, y) [m] |

**Returns** `bool`

**Used by** [`ScenarioGenerator._containment_ok`](#scenario.ScenarioGenerator._containment_ok)

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L460), lines 460–471</sub>

```python
@staticmethod
def _track_inside(cls, solved, channel, poly) -> bool:
    horizon = (float(cfg.NULL_TRACK_CHECK_S) if cls == "null"
               else max(float(solved.get("tcpa", 0.0)), 0.0))
    heading = float(solved["heading"])
    v = float(solved["speed"]) * _unit(heading)
    for t in np.arange(0.0, horizon + 1e-9, float(cfg.CONFINED_TRACK_CHECK_DT_S)):
        probe = tgt.Target(float(solved["x"] + v[0] * t), float(solved["y"] + v[1] * t),
                           heading, float(solved["speed"]), confined=True)
        if tgt.confinement_violation(probe, channel, poly) is not None:
            return False
    return True
```

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L473"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 473–486 (14 lines)</summary>

```python
def _obstacle_count(self, rng) -> int:
    """Number of panels: drawn with the path if `dense_straight_share` is set, else here."""
    pre = getattr(self, "_pre_obstacles", None)
    return int(pre) if pre is not None else self._sample_obstacle_count(rng)

def _sample_obstacle_count(self, rng) -> int:
    stage = cfg.CURRICULUM_STAGES[self.stage]
    lo, hi = stage["clutter"]
    weights = stage.get("clutter_weights")  # without weights every count is equally likely
    if weights:
        counts = [int(k) for k in sorted(weights, key=int) if lo <= int(k) <= hi]
        p = np.array([float(weights[k]) for k in sorted(weights, key=int) if lo <= int(k) <= hi])
        return int(rng.choice(counts, p=p / p.sum()))
    return int(rng.integers(lo, hi + 1))
```

</details>

### 6.5 Helpers

<a id="scenario.own_start_s"></a>

#### `own_start_s()`

Distance along the corridor at which the own ship starts [m].

```python
own_start_s(encounter_class, channel) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `encounter_class` | `str` | encounter type: `head_on`, `crossing`, `overtaking`, `being_overtaken`, `null` (an unrelated target) or `no_target` |
| `channel` |  | the navigable geometry (`Corridor` or `Basin`) |

**Returns** `float` – distance [m]

**How it works**

How far along the leg the own ship starts:

- in basin mode, at the leg start, except being-overtaken, which starts about 6.9 m along to leave
  water astern;
- in a channel, `SPAWN_INSET_M` along, or further for being-overtaken while keeping the goal inset
  from the far end.

**Used by** [`env_scenarios.ScenarioMixin._load_generated`](rl_policy_env.md#env_scenarios.ScenarioMixin._load_generated), [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt), [`udp_live_p3.path_heading`](field_trials_bridge.md#udp_live_p3.path_heading), [`udp_live_p3.path_start`](field_trials_bridge.md#udp_live_p3.path_start)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L490"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 490–509 (20 lines)</summary>

```python
def own_start_s(encounter_class: str, channel) -> float:
    """Distance along the corridor at which the own ship starts [m].

    When it is overtaken, it starts further along, so that the target has water astern.
    """
    override = getattr(channel, "start_s_override", None)
    if override is not None:
        return float(override)           # a case that fixes its start
    if getattr(channel, "mode", "channel") == "basin":
        # The path starts clear of the walls.
        if encounter_class != "being_overtaken":
            return 0.0
        return float(min(cfg.BASIN_BEING_OVERTAKEN_START_S, 0.5 * channel.length))
    # The stern must start clear of the boundary penalty.
    if encounter_class != "being_overtaken":
        return float(cfg.SPAWN_INSET_M)
    # The goal, too, must stay clear of the end edge.
    spare = max(0.0, channel.length - cfg.REF_PATH_LENGTH_M - cfg.GOAL_END_INSET_M)
    return float(max(cfg.SPAWN_INSET_M,
                     min(spare, cfg.class_spawn_range("being_overtaken")[1])))
```

</details>

<a id="scenario.confinement_geometry"></a>

#### `confinement_geometry()`

The water a confined target keeps to.

```python
confinement_geometry(encounter_class, channel)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `encounter_class` | `str` | encounter type: `head_on`, `crossing`, `overtaking`, `being_overtaken`, `null` (an unrelated target) or `no_target` |
| `channel` |  | the navigable geometry (`Corridor` or `Basin`) |

**Returns** the geometry (`Basin` or `Corridor`)

**How it works**

The water a confined target keeps to: the whole basin in basin mode, except head-on traffic, which
keeps the leg's band; the channel in channel mode.

**Used by** [`env_scenarios.ScenarioMixin._load_generated`](rl_policy_env.md#env_scenarios.ScenarioMixin._load_generated), [`ScenarioGenerator._containment_ok`](#scenario.ScenarioGenerator._containment_ok)

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L512), lines 512–520</sub>

```python
def confinement_geometry(encounter_class: str, channel):
    """The water a confined target keeps to.

    Channel mode: the channel.  Basin mode: the whole basin, except that head-on targets keep to
    the strip along the path.
    """
    if getattr(channel, "mode", "channel") == "basin" and str(encounter_class) != "head_on":
        return channel
    return channel.band()
```

`contact_free_dcpa(ct, k)` is the smallest centre-to-centre closest approach at which an overtaker's
hull never touches the own ship's. It is found by **bisection** on the offset d: slide the target's
hull along the relative motion line at offset d, in 2 cm steps, and test for overlap. Results are
cached at 0.5° and 0.05 of speed ratio, rounded conservatively.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L523"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 523–545 (23 lines)</summary>

```python
def _ledger_key(channel):
    """Width of a channel, or "basin": the key under which rejections are counted."""
    return "basin" if getattr(channel, "mode", "channel") == "basin" else channel.nominal_width


def _record_geometry(scenario: Scenario, channel, start_s: float) -> None:
    """Fill in the geometry fields of the record."""
    scenario.geometry_mode = getattr(channel, "mode", "channel")
    if scenario.geometry_mode == "basin":
        scenario.slant_requested_deg = float(channel.slant_requested_deg)
        scenario.slant_realised_deg = float(channel.slant_realised_deg)
        mid = 0.5 * (channel.centre[0] + channel.centre[-1])
        scenario.path_midpoint = (float(mid[0]), float(mid[1]))
        scenario.clearance_profile = channel.clearance_profile()
        scenario.field_replicable = True
    else:
        scenario.field_replicable = bool(channel.fits_basin(0.0))
    scenario.w_eff_at_cpa = float(channel.width_at_s(start_s))


def _unit(heading_deg: float) -> np.ndarray:
    a = math.radians(float(heading_deg))
    return np.array([math.sin(a), math.cos(a)])
```

</details>

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L548"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 548–588 (41 lines)</summary>

```python
@lru_cache(maxsize=4096)
def _contact_free_dcpa_cached(ct_rounded: float, k_rounded: float) -> float:
    own_half_l = 0.5 * (VESSEL_LENGTH + 2.0 * HULL_MARGIN)
    own_half_w = 0.5 * (VESSEL_WIDTH + 2.0 * HULL_MARGIN)
    own = [(own_half_w, own_half_l), (-own_half_w, own_half_l),
           (-own_half_w, -own_half_l), (own_half_w, -own_half_l)]
    h_ts = _unit(ct_rounded)
    v_rel = k_rounded * h_ts - np.array([0.0, 1.0])
    speed = float(np.linalg.norm(v_rel))
    if speed < 1e-9:
        return 0.0
    v = v_rel / speed
    n = np.array([v[1], -v[0]])
    reach = VESSEL_LENGTH + 2.0

    def touches(d: float) -> bool:
        for s in np.arange(-reach, reach, 0.02):
            p = d * n + s * v
            if polygons_overlap(own, tgt.hull_polygon(float(p[0]), float(p[1]), ct_rounded)):
                return True
        return False

    lo, hi = 0.0, 4.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if touches(mid):
            lo = mid
        else:
            hi = mid
    return hi


def contact_free_dcpa(ct_deg: float, k: float) -> float:
    """Smallest DCPA at which the two hulls (with margin) never touch.

    For a relative course `ct_deg` and speed ratio `k`, rounded to 0.5 deg and 0.05 for the cache.
    """
    ct = ((float(ct_deg) + 180.0) % 360.0) - 180.0
    ct_r = math.copysign(math.ceil(abs(ct) * 2.0) / 2.0, ct)
    k_r = round(float(k) * 20.0) / 20.0
    return float(_contact_free_dcpa_cached(ct_r, k_r))
```

</details>

<a id="polygon_geometry.polygons_overlap"></a>

#### `polygons_overlap()`

Do two convex polygons overlap? (separating-axis test)

```python
polygons_overlap(polygon_a, polygon_b) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `polygon_a`, `polygon_b` | `Sequence` | corners of the two convex polygons, (x, y) [m] |

**Returns** `bool`

**How it works**

The **separating-axis test**: two convex polygons do not overlap exactly when, along some edge
normal of either polygon, their projections do not overlap.

**Used by** [`env.ASVLidarEnv.collision_kind`](rl_policy_env.md#env.ASVLidarEnv.collision_kind), [`metrics.polygon_distance`](rl_policy_evaluation.md#metrics.polygon_distance), [`polygon_gap`](rl_policy_env.md#polygon_geometry.polygon_gap), `scenario._contact_free_dcpa_cached`, [`scenario.crossing_escape_feasible`](#scenario.crossing_escape_feasible)

<sub>Source: [`static_dynamic_obstacles/src/polygon_geometry.py`](../asv-lidar/static_dynamic_obstacles/src/polygon_geometry.py#L14), lines 14–25</sub>

```python
def polygons_overlap(polygon_a: Sequence, polygon_b: Sequence) -> bool:
    """Separating-axis test."""
    for polygon in (polygon_a, polygon_b):
        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]
            axis_x, axis_y = -(y2 - y1), x2 - x1
            a = [p[0] * axis_x + p[1] * axis_y for p in polygon_a]
            b = [p[0] * axis_x + p[1] * axis_y for p in polygon_b]
            if max(a) < min(b) or max(b) < min(a):
                return False
    return True
```

<a id="scenario.crossing_escape_feasible"></a>

#### `crossing_escape_feasible()`

Can the own ship still avoid this crossing by a lawful action?

```python
crossing_escape_feasible(own, own_heading, solved, channel) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `own` |  | own position (x, y) at the start [m] |
| `own_heading` | `float` | own heading at the start [deg] |
| `solved` | `dict` | the target's start: position, heading, speed, TCPA and crossing angle |
| `channel` |  | the navigable geometry (`Corridor` or `Basin`) |

**Returns** `bool`

**How it works**

Can a lawful response clear this crossing? The own ship starts at cruise and holds course for 1.5 s
(the tracker's latency). It then either coasts to a stop, or makes a committed 60° alteration in
the compliant direction: starboard for a target from starboard, port from port. Each response is
simulated on the identified hull, with rudder commands from a proportional heading controller at
the decision rate, until 6 s past the closest approach. It counts as clear only if the hulls never
touch and the own hull stays inside the navigable area.

**Used by** [`ScenarioGenerator._attempt`](#scenario.ScenarioGenerator._attempt)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L591"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 591–659 (69 lines)</summary>

```python
def crossing_escape_feasible(own, own_heading: float, solved: dict, channel) -> bool:
    """Can the own ship still avoid this crossing by a lawful action?

    It holds course for `CROSSING_ESCAPE_DELAY_S`, then either coasts to a stop or turns by
    `CROSSING_ESCAPE_TURN_DEG` to pass astern, on the nominal hull.  An action works if the hulls
    never touch and the own ship stays inside the boundary until `CROSSING_ESCAPE_TAIL_S` after
    the TCPA.
    """
    import boundary_raycast as br
    full = channel.polygon()
    # A coarser outline of a straight corridor is exact enough and much faster.
    poly = (list(full[::8]) + ([full[-1]] if (len(full) - 1) % 8 else [])
            if len(full) > 16 else list(full))
    sense = -1.0 if float(solved["ct"]) < 180.0 else +1.0
    horizon = max(float(solved.get("tcpa", 0.0)), 0.0) + float(cfg.CROSSING_ESCAPE_TAIL_S)
    dt = float(cfg.CROSSING_ESCAPE_DT_S)
    half_l = 0.5 * (VESSEL_LENGTH + 2.0 * HULL_MARGIN)
    half_w = 0.5 * (VESSEL_WIDTH + 2.0 * HULL_MARGIN)
    t_heading = float(solved["heading"])
    t_vel = float(solved["speed"]) * _unit(t_heading)

    def own_hull(x, y, heading):
        a = math.radians(heading)
        s, c = math.sin(a), math.cos(a)
        return [(x + f * s - l * c, y + f * c + l * s)
                for f, l in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w))]

    for response in ("stop", "turn"):
        model = ShipModel()
        model._s[3, 0] = math.radians(float(own_heading))
        model._s[0, 0] = float(cfg.U_NOM)
        x, y, heading = float(own[0]), float(own[1]), float(own_heading)
        clear = True
        per_decision = max(1, int(round(float(cfg.UPDATE_RATE) / dt)))
        rpm, rudder, last_range = float(cfg.CRUISE_RPM), 0.0, float("inf")
        for i in range(int(math.ceil(horizon / dt))):
            t = (i + 1) * dt
            if i % per_decision == 0:
                # Commands change at the decision rate.
                responding = t > float(cfg.CROSSING_ESCAPE_DELAY_S)
                required = float(own_heading)
                rpm = float(cfg.CRUISE_RPM)
                if responding and response == "turn":
                    required = float(own_heading) + sense * float(cfg.CROSSING_ESCAPE_TURN_DEG)
                if responding and response == "stop":
                    rpm = float(cfg.CROSSING_ESCAPE_STOP_RPM)
                error = ((required - heading) + 180.0) % 360.0 - 180.0
                rudder = float(np.clip(error / 20.0, -1.0, 1.0)) * 100.0
            dx, dy, heading, _ = model.update(rpm, rudder, dt)
            x += dx
            y += dy
            hull = own_hull(x, y, heading)
            tx = float(solved["x"]) + float(t_vel[0]) * t
            ty = float(solved["y"]) + float(t_vel[1]) * t
            if polygons_overlap(hull, tgt.hull_polygon(tx, ty, t_heading)):
                clear = False
                break
            rng_now = math.hypot(tx - x, ty - y)
            if t > float(solved.get("tcpa", 0.0)) and rng_now > 3.0 and rng_now > last_range:
                break                    # passed and opening
            last_range = rng_now
            xs = np.array([p[0] for p in hull])
            ys = np.array([p[1] for p in hull])
            if not np.all(br.points_in_polygon(xs, ys, poly)):
                clear = False
                break
        if clear:
            return True
    return False
```

</details>

<a id="scenario._sample_ct"></a>

#### `_sample_ct()`

Draw the heading-crossing angle of an encounter type.

```python
_sample_ct(rng, cls, side=None, port_share=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `cls` | `str` |  | encounter type |
| `side` | `Optional[str]` | `None` | side that a crossing target comes from: `port` or `starboard`; None draws it |
| `port_share` | `Optional[float]` | `None` | probability that a crossing target comes from port; None makes both sides equal |

**Returns** `float` – angle [deg]

**How it works**

The crossing angle: near-parallel for the confined classes. For crossings, one of the two bands (from
port or from starboard), with port drawn 60 % of the time in training only.

**Used by** [`ScenarioGenerator._backward_solve`](#scenario.ScenarioGenerator._backward_solve), [`ScenarioGenerator._place_null`](#scenario.ScenarioGenerator._place_null)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/scenario.py#L662"><code>static_dynamic_obstacles/src/scenario.py</code></a>, lines 662–677 (16 lines)</summary>

```python
def _sample_ct(rng, cls: str, side: Optional[str] = None,
               port_share: Optional[float] = None) -> float:
    if cls in cfg.CONFINED_CT_CLASSES:
        # Users of the channel run nearly parallel to it.
        half = float(cfg.CONFINED_CT_HALF_DEG)
        return float(rng.uniform(-half, half))
    band = cfg.CLASS_CT_DEG[cls]
    if cls == "crossing":
        # First band: from port; second band: from starboard.
        index = (int(rng.integers(0, 2)) if port_share is None
                 else (0 if rng.uniform() < float(port_share) else 1))
        if side in ("port", "starboard"):
            index = 0 if side == "port" else 1
        chosen = band[index]
        return float(rng.uniform(*chosen))
    return float(rng.uniform(*band))
```

</details>

**`seed_for` and `namespaces_are_disjoint`**

Each use (training, validation (code name `development`), frozen evaluation, the studies) draws seeds
from its own range, and the ranges never overlap. The validation set therefore never shares a scenario with the reported
test.

<a id="scenario.seed_for"></a>

#### `seed_for()`

The seed with this index in a namespace.

```python
seed_for(namespace, index) -> int
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `namespace` | `str` | name of the seed range, one per use (training, evaluation, ...) |
| `index` | `int` | number of the seed within the range |

**Returns** `int`

**Used by** [`env_scenarios.ScenarioMixin._draw_scenario`](rl_policy_env.md#env_scenarios.ScenarioMixin._draw_scenario), `suite._build_case`, `suite.build_tier_b`, [`validation.development_set`](rl_policy_training.md#validation.development_set), `common.head_on_width_set` and 2 more

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L680), lines 680–684</sub>

```python
def seed_for(namespace: str, index: int) -> int:
    """The seed with this index in a namespace."""
    lo, hi = cfg.SEED_NAMESPACES[namespace]
    span = hi - lo + 1
    return int(lo + (int(index) % span))
```

<a id="scenario.namespaces_are_disjoint"></a>

#### `namespaces_are_disjoint()`

True when no two seed ranges share a seed.

```python
namespaces_are_disjoint() -> bool
```

**Returns** `bool`

**Used by** `suite.freeze_checklist`

<sub>Source: [`static_dynamic_obstacles/src/scenario.py`](../asv-lidar/static_dynamic_obstacles/src/scenario.py#L687), lines 687–689</sub>

```python
def namespaces_are_disjoint() -> bool:
    spans = sorted(cfg.SEED_NAMESPACES.values())
    return all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
```

---

## 7. Feasibility checks

### 7.1 Static: `feasibility.py`

A layout must leave a route, or it teaches only that collision is unavoidable. The check is
kinematic (a grid route), not a dynamics proof: hard layouts stay, impossible ones do not.

<a id="feasibility.free_grid"></a>

#### `free_grid()`

Boolean occupancy over `nav`'s bounding box: True where the hull fits.

```python
free_grid(nav, obstacles, res=None, wall=None, panel=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `nav` | `Polygon` |  | corners of the navigable area, (x, y) [m] |
| `obstacles` | `Sequence[Polygon]` |  | static obstacles, each a list of corners (x, y) [m] |
| `res` | `float` | `None` | size of a cell [m]; None takes the setting |
| `wall` | `float` | `None` | distance kept from the boundary [m]; None takes the setting |
| `panel` | `float` | `None` | distance kept from the panels [m]; None takes the setting |

**Returns** `(grid, (x0, y0, cell size))`

**How it works**

A 0.25 m occupancy grid over the navigable area. A cell is free if it lies inside the area, at least
the hull half-breadth plus margin (0.40 m) from the edge, and outside every panel inflated by 0.45 m.
Only cells near each panel are tested against it.

**Used by** [`route_length`](#feasibility.route_length), [`feasibility_st.solvable`](#feasibility_st.solvable), `oracle_feasibility.Route.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/feasibility.py#L23"><code>static_dynamic_obstacles/src/feasibility.py</code></a>, lines 23–56 (34 lines)</summary>

```python
def free_grid(nav: Polygon, obstacles: Sequence[Polygon], *,
              res: float = None, wall: float = None, panel: float = None):
    """Boolean occupancy over `nav`'s bounding box: True where the hull fits."""
    res = cfg.FEASIBILITY_GRID_M if res is None else float(res)
    wall = cfg.FEASIBILITY_WALL_INFLATION_M if wall is None else float(wall)
    panel = cfg.FEASIBILITY_OBSTACLE_INFLATION_M if panel is None else float(panel)
    xs = [p[0] for p in nav]
    ys = [p[1] for p in nav]
    x0, y0 = min(xs), min(ys)
    nx = int(math.ceil((max(xs) - x0) / res)) + 1
    ny = int(math.ceil((max(ys) - y0) / res)) + 1
    gx, gy = np.meshgrid(x0 + res * np.arange(nx), y0 + res * np.arange(ny), indexing="ij")
    px, py = gx.ravel(), gy.ravel()
    free = np.asarray(br.points_in_polygon(px, py, list(nav)), dtype=bool)
    idx = np.flatnonzero(free)
    if idx.size:
        clear = np.asarray(br.points_boundary_distance(px[idx], py[idx], list(nav))) >= wall
        free[idx] = clear
    for poly in obstacles:
        poly = list(poly)
        idx = np.flatnonzero(free)
        if not idx.size:
            break
        # Only cells near the panel can be blocked by it.
        poly_x, poly_y = [p[0] for p in poly], [p[1] for p in poly]
        near = ((px[idx] >= min(poly_x) - panel) & (px[idx] <= max(poly_x) + panel)
                & (py[idx] >= min(poly_y) - panel) & (py[idx] <= max(poly_y) + panel))
        idx = idx[near]
        if not idx.size:
            continue
        inside = np.asarray(br.points_in_polygon(px[idx], py[idx], poly), dtype=bool)
        dist = np.asarray(br.points_boundary_distance(px[idx], py[idx], poly))
        free[idx[inside | (dist < panel)]] = False
    return free.reshape(nx, ny), (x0, y0, res)
```

</details>

<a id="feasibility.route_length"></a>

#### `route_length()`

A* route length in metres (8-connected), or None if there is none.

```python
route_length(start, goal, nav, obstacles, **kw) -> Optional[float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start`, `goal` | `Point` | start and goal of the path (x, y) [m] |
| `nav` | `Polygon` | corners of the navigable area, (x, y) [m] |
| `obstacles` | `Sequence[Polygon]` | static obstacles, each a list of corners (x, y) [m] |
| `**kw` |  | options of `free_grid` |

**Returns** `Optional[float]`

**How it works**

**A\* search** on the grid:

- 8-connected moves cost 1 (sideways) or √2 (diagonal);
- the heuristic is the straight-line distance to the goal, which never overestimates, so the first
  path found is the shortest;
- the frontier is a priority queue (`heapq`) ordered by cost plus heuristic;
- diagonal moves may not cut between two blocked cells.

It returns the route length in metres, or `None`.

**Used by** [`layout_feasible`](#feasibility.layout_feasible)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/feasibility.py#L59"><code>static_dynamic_obstacles/src/feasibility.py</code></a>, lines 59–93 (35 lines)</summary>

```python
def route_length(start: Point, goal: Point, nav: Polygon,
                 obstacles: Sequence[Polygon], **kw) -> Optional[float]:
    """A* route length in metres (8-connected), or None if there is none."""
    free, (x0, y0, res) = free_grid(nav, obstacles, **kw)
    nx, ny = free.shape

    def cell(p):
        return (int(round((p[0] - x0) / res)), int(round((p[1] - y0) / res)))

    s, g = cell(start), cell(goal)
    for c in (s, g):
        if not (0 <= c[0] < nx and 0 <= c[1] < ny) or not free[c]:
            return None
    moves = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
             if dx or dy]
    best = {s: 0.0}
    frontier = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
    while frontier:
        _, cost, c = heapq.heappop(frontier)
        if c == g:
            return cost * res
        if cost > best.get(c, math.inf):
            continue
        for dx, dy, step in moves:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                continue
            # No corner-cutting between two blocked cells.
            if dx and dy and not (free[c[0] + dx, c[1]] and free[c[0], c[1] + dy]):
                continue
            new = cost + step
            if new < best.get(n, math.inf):
                best[n] = new
                heapq.heappush(frontier, (new + math.hypot(g[0] - n[0], g[1] - n[1]), new, n))
    return None
```

</details>

**`layout_feasible` and `thin_to_feasible`**

A route must exist and be no longer than 2.25 × the straight leg. A failing layout is thinned,
nearest-the-path panel first, until it passes.

<a id="feasibility.layout_feasible"></a>

#### `layout_feasible()`

A route exists and is no longer than the Paper 2 ratio allows.

```python
layout_feasible(start, goal, nav, obstacles) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start`, `goal` | `Point` | start and goal of the path (x, y) [m] |
| `nav` | `Polygon` | corners of the navigable area, (x, y) [m] |
| `obstacles` | `Sequence[Polygon]` | static obstacles, each a list of corners (x, y) [m] |

**Returns** `bool`

**Used by** [`env_scenarios.ScenarioMixin._feasible_layout`](rl_policy_env.md#env_scenarios.ScenarioMixin._feasible_layout), [`env_scenarios.ScenarioMixin._flagged_panels`](rl_policy_env.md#env_scenarios.ScenarioMixin._flagged_panels), [`thin_to_feasible`](#feasibility.thin_to_feasible), [`feasibility_st.solvable`](#feasibility_st.solvable), [`field_training._checked`](rl_policy_training.md#field_training._checked)

<sub>Source: [`static_dynamic_obstacles/src/feasibility.py`](../asv-lidar/static_dynamic_obstacles/src/feasibility.py#L96), lines 96–103</sub>

```python
def layout_feasible(start: Point, goal: Point, nav: Polygon,
                    obstacles: Sequence[Polygon]) -> bool:
    """A route exists and is no longer than the Paper 2 ratio allows."""
    length = route_length(start, goal, nav, obstacles)
    if length is None:
        return False
    straight = max(math.hypot(goal[0] - start[0], goal[1] - start[1]), 1e-6)
    return length <= float(cfg.FEASIBILITY_MAX_ROUTE_RATIO) * straight
```

<a id="feasibility.thin_to_feasible"></a>

#### `thin_to_feasible()`

Drop panels, nearest the reference path first, until a route exists.

```python
thin_to_feasible(start, goal, nav, obstacles, path_points) -> List[Polygon]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start`, `goal` | `Point` | start and goal of the path (x, y) [m] |
| `nav` | `Polygon` | corners of the navigable area, (x, y) [m] |
| `obstacles` | `List[Polygon]` | static obstacles, each a list of corners (x, y) [m] |
| `path_points` |  | points of the reference path (x, y) [m] |

**Returns** `List[Polygon]` – the panels that remain

**Used by** [`env_scenarios.ScenarioMixin._feasible_layout`](rl_policy_env.md#env_scenarios.ScenarioMixin._feasible_layout)

<sub>Source: [`static_dynamic_obstacles/src/feasibility.py`](../asv-lidar/static_dynamic_obstacles/src/feasibility.py#L106), lines 106–116</sub>

```python
def thin_to_feasible(start: Point, goal: Point, nav: Polygon,
                     obstacles: List[Polygon], path_points) -> List[Polygon]:
    """Drop panels, nearest the reference path first, until a route exists."""
    kept = list(obstacles)
    pts = np.asarray(path_points, dtype=float)
    while kept and not layout_feasible(start, goal, nav, kept):
        dist = [float(np.min(np.hypot(pts[:, 0] - np.mean([p[0] for p in poly]),
                                      pts[:, 1] - np.mean([p[1] for p in poly]))))
                for poly in kept]
        kept.pop(int(np.argmin(dist)))
    return kept
```

### 7.2 Space-time: `feasibility_st.py`

A static route is not enough once a moving target can sweep the only gap when the own ship needs it.
This check asks whether **some** trajectory reaches the goal before the episode ends, clear of the
panels and the target at every instant.

<sub>Source: [`static_dynamic_obstacles/src/feasibility_st.py`](../asv-lidar/static_dynamic_obstacles/src/feasibility_st.py#L22), lines 22–25</sub>

```python
DT_S = 0.5                         # the decision interval
OWN_SPEED_MPS = 1.10               # the own ship's top speed (12 RPM, the July logs)
TARGET_SEPARATION_M = 1.3          # centre to centre; > one hull length (1.725 m) / 2 + beam, margin included
GOAL_TOL_M = cfg.GOAL_RADIUS
```

<a id="feasibility_st.target_track"></a>

#### `target_track()`

(n, 2) target positions every `dt`, as the scenario moves it (no reaction).

```python
target_track(built, horizon_s, dt=DT_S) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `horizon_s` | `float` |  | length of the prediction [s] |
| `dt` | `float` | `DT_S` | time step [s] |

**Returns** `np.ndarray`

**How it works**

The target's positions every 0.5 s, as the scenario moves it (no reaction).

**Used by** [`solvable`](#feasibility_st.solvable)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/feasibility_st.py#L28"><code>static_dynamic_obstacles/src/feasibility_st.py</code></a>, lines 28–43 (16 lines)</summary>

```python
def target_track(built, horizon_s: float, dt: float = DT_S) -> np.ndarray:
    """(n, 2) target positions every `dt`, as the scenario moves it (no reaction)."""
    if built.encounter_class == "no_target":
        return np.zeros((0, 2))
    flags = built.flags or {}
    t = tgt.Target(float(built.target_spawn[0]), float(built.target_spawn[1]),
                   float(built.target_heading), float(built.target_speed),
                   speed_profile=tuple(flags["speed_profile"]) if flags.get("speed_profile") else None,
                   stop_box=tuple(flags["target_stop_box"]) if flags.get("target_stop_box") else None)
    out = [(t.x, t.y)]
    sub = 5
    for _ in range(int(round(horizon_s / dt))):
        for _ in range(sub):
            t.step(dt / sub)                        # own=None: no reaction
        out.append((t.x, t.y))
    return np.asarray(out)
```

</details>

<a id="feasibility_st._dilate"></a>

#### `_dilate()`

Grow the marked area of a grid.

```python
_dilate(mask, r_cells) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `mask` | `np.ndarray` | grid of truth values |
| `r_cells` | `int` | number of cells to grow by |

**Returns** `np.ndarray` – the grown grid

**How it works**

Grows a set of grid cells by r cells: a cell joins if a neighbour (up, down, left, right) is in the
set, repeated r times.

**Used by** [`solvable`](#feasibility_st.solvable)

<sub>Source: [`static_dynamic_obstacles/src/feasibility_st.py`](../asv-lidar/static_dynamic_obstacles/src/feasibility_st.py#L46), lines 46–55</sub>

```python
def _dilate(mask: np.ndarray, r_cells: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r_cells):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out
```

<a id="feasibility_st.solvable"></a>

#### `solvable()`

Is there a trajectory from `start` to `goal` clear of the panels and of the target?

```python
solvable(
    start, goal, panels, built=None, nav=None, horizon_s=None, speed=OWN_SPEED_MPS,
    separation=TARGET_SEPARATION_M, dt=DT_S, domain=False) -> dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `start`, `goal` | `Tuple[float, float]` |  | start and goal of the path (x, y) [m] |
| `panels` | `Sequence` |  | static panels, each a list of corners (x, y) [m] |
| `built` |  | `None` | the generated episode (`Scenario`) |
| `nav` | `Optional[Sequence]` | `None` | corners of the navigable area (x, y) [m]; None takes the basin's |
| `horizon_s` | `Optional[float]` | `None` | longest time to the goal [s]; None takes the length of an episode |
| `speed` | `float` | `OWN_SPEED_MPS` | own speed [m/s] |
| `separation` | `float` | `TARGET_SEPARATION_M` | distance kept between the vessels' centres [m] |
| `dt` | `float` | `DT_S` | time step [s] |
| `domain` | `bool` | `False` | also keep out of the target's ship domain |

**Returns** `dict` – `solvable`, `t_goal_s` [s] and `static_route`

**How it works**

**Forward reachability.** The own ship is treated as a point that can move at up to 1.1 m/s in any
direction, or wait:

1. Start with the start cell reachable.
2. Each 0.5 s step, the reachable set grows by speed × 0.5 s (dilation), is cut to free cells, and
   loses every cell within 1.3 m of the target's position at that time.
3. With `domain=True`, it also loses every cell inside the target's asymmetric ship domain: an
   ellipse longer ahead (3.14 m) than astern (1.57 m) and 1.25 m abeam, oriented with the target's
   heading. Its test is $(a/A)^2 + (c/C)^2 \le 1$ for along-track distance a and cross-track distance c.
4. Solvable as soon as a cell within the goal radius is reached; unsolvable if the set empties or
   the horizon passes.

The check is optimistic (no turning radius or acceleration) and conservative (the target keeps a
large separation). It is a necessary condition: it removes scenarios no controller could solve, and
does not promise the policy solves the rest.

**Used by** `env_scenarios.ScenarioMixin._solvable_in_space_and_time`, [`scenario_solvable`](#feasibility_st.scenario_solvable)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/feasibility_st.py#L58"><code>static_dynamic_obstacles/src/feasibility_st.py</code></a>, lines 58–101 (44 lines)</summary>

```python
def solvable(start: Tuple[float, float], goal: Tuple[float, float], panels: Sequence,
             built=None, *, nav: Optional[Sequence] = None, horizon_s: Optional[float] = None,
             speed: float = OWN_SPEED_MPS, separation: float = TARGET_SEPARATION_M,
             dt: float = DT_S, domain: bool = False) -> dict:
    """Is there a trajectory from `start` to `goal` clear of the panels and of the target?

    Returns {"solvable", "t_goal_s", "static_route"}; `static_route` leaves the target out.  With
    `domain=True` the own ship must also stay out of the target's ship domain, which rules out
    crossing close ahead of it.
    """
    nav = list(nav_polygon((cfg.MAP_WIDTH, cfg.MAP_HEIGHT))) if nav is None else list(nav)
    horizon_s = cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE if horizon_s is None else float(horizon_s)
    free, (x0, y0, res) = feas.free_grid(nav, [list(p) for p in panels])
    nx, ny = free.shape
    gx, gy = np.meshgrid(x0 + res * np.arange(nx), y0 + res * np.arange(ny), indexing="ij")
    goal_mask = np.hypot(gx - goal[0], gy - goal[1]) <= GOAL_TOL_M
    si = int(np.clip(round((start[0] - x0) / res), 0, nx - 1))
    sj = int(np.clip(round((start[1] - y0) / res), 0, ny - 1))
    reach = np.zeros_like(free)
    reach[si, sj] = True                           # the start itself (spawn is valid by construction)
    r_cells = max(1, int(round(speed * dt / res)))

    static = feas.layout_feasible(tuple(start), tuple(goal), nav, [list(p) for p in panels])
    track = target_track(built, horizon_s, dt) if built is not None else np.zeros((0, 2))
    if domain and len(track):
        h = np.radians(float(built.target_heading))
        fore, aft, abeam = cfg.DOMAIN_FORE, cfg.DOMAIN_AFT, cfg.DOMAIN_LATERAL
    steps = int(round(horizon_s / dt))
    for k in range(1, steps + 1):
        reach = _dilate(reach, r_cells) & free
        if len(track):
            px, py = track[min(k, len(track) - 1)]
            reach &= np.hypot(gx - px, gy - py) >= separation
            if domain:
                dx, dy = gx - px, gy - py
                along = dx * np.sin(h) + dy * np.cos(h)
                across = dx * np.cos(h) - dy * np.sin(h)
                a = np.where(along >= 0.0, fore, aft)
                reach &= (along / a) ** 2 + (across / abeam) ** 2 > 1.0
        if (reach & goal_mask).any():
            return {"solvable": True, "t_goal_s": k * dt, "static_route": bool(static)}
        if not reach.any():
            break
    return {"solvable": False, "t_goal_s": None, "static_route": bool(static)}
```

</details>

<a id="feasibility_st.scenario_solvable"></a>

#### `scenario_solvable()`

`solvable` for a generated scenario: its own-ship spawn and leg goal.

```python
scenario_solvable(built, panels, **kw) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `panels` | `Sequence` | static panels, each a list of corners (x, y) [m] |
| `**kw` |  | options of `solvable` |

**Returns** `dict` – as `solvable`

**Used by** [`field_training.sample`](rl_policy_training.md#field_training.sample), `test_set_builder._frozen_straight`

<sub>Source: [`static_dynamic_obstacles/src/feasibility_st.py`](../asv-lidar/static_dynamic_obstacles/src/feasibility_st.py#L104), lines 104–110</sub>

```python
def scenario_solvable(built, panels: Sequence, **kw) -> dict:
    """`solvable` for a generated scenario: its own-ship spawn and leg goal."""
    goal = (built.flags or {}).get("basin_leg", [None, None])[1]
    if goal is None:
        pts = np.asarray(built.channel.reference_path_points(), dtype=float) if hasattr(built.channel, "reference_path_points") else None
        goal = tuple(pts[-1]) if pts is not None else None
    return solvable(tuple(map(float, built.own_spawn)), tuple(map(float, goal)), panels, built, **kw)
```

---

## 8. The nominal encounter (`nominal.py`)

<a id="nominal.nominal_encounter"></a>

### `nominal_encounter()`

Both tracks with the own ship on its path at `U_NOM`; call after `env.reset(...)`.

```python
nominal_encounter(env) -> dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `dict` – both tracks, the closest approach and its time

**How it works**

Both tracks when the own ship **holds its leg at cruise**, for the scenario galleries and for
checking a target's clearance in the Paper 2 layout set:

- the own ship's position is interpolated along the path at $U_{nom}\,t$, every 0.1 s;
- the target is stepped exactly as the environment steps it, seeing the own ship's state and
  clamped to its fairway.

It returns both tracks, the time and range of their closest approach, and the target's largest
heading change.

**Used by** [`paper2_set.nominal_check`](rl_policy_evaluation.md#paper2_set.nominal_check), `field_suite.nominal_check`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/nominal.py#L13"><code>static_dynamic_obstacles/src/nominal.py</code></a>, lines 13–46 (34 lines)</summary>

```python
def nominal_encounter(env) -> dict:
    """Both tracks with the own ship on its path at `U_NOM`; call after `env.reset(...)`."""
    pts = np.asarray(env.path.points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_cum = np.r_[0.0, np.cumsum(seg)]
    length = float(s_cum[-1])
    horizon = min(length / cfg.U_NOM, cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE)
    dt = cfg.PHYSICS_DT
    n = int(round(horizon / dt))
    target = copy.deepcopy(env.targets[0]) if env.targets else None
    own, track = [], []
    for k in range(n + 1):
        s = min(cfg.U_NOM * k * dt, length)
        x, y = np.interp(s, s_cum, pts[:, 0]), np.interp(s, s_cum, pts[:, 1])
        j = min(int(np.searchsorted(s_cum, s, side="right")) - 1, len(seg) - 1)
        tangent = (pts[j + 1] - pts[j]) / max(seg[j], 1e-9)
        heading = math.degrees(math.atan2(tangent[0], tangent[1])) % 360.0
        own.append((x, y, heading))
        if target is not None:
            track.append((target.x, target.y, target.heading))
            if k < n:
                state = {"x": x, "y": y, "velocity": cfg.U_NOM * tangent, "heading": heading}
                target.step(dt, own=state)
                tgt.clamp_to_corridor(target, env._confine_geom or env.channel,
                                      env._confine_poly or env.boundary_polygon)
    own, track = np.array(own), np.array(track)
    out = {"own": own, "target": track, "dt": dt, "cpa_k": None, "cpa_range": float("nan"),
           "turned_deg": 0.0}
    if len(track):
        rng = np.hypot(track[:, 0] - own[:, 0], track[:, 1] - own[:, 1])
        k = int(np.argmin(rng))
        out.update(cpa_k=k, cpa_range=float(rng[k]), cpa_t=k * dt,
                   turned_deg=float(np.max(np.abs((track[:, 2] - track[0, 2] + 180.0) % 360.0 - 180.0))))
    return out
```

</details>

---

## 9. Glossary

| Term | Meaning |
| --- | --- |
| Leg | the straight reference path from start to goal |
| Cross-track error | signed distance from the path, positive to starboard |
| Menger curvature | curvature of the circle through three consecutive points |
| Basin mode, channel mode | the open basin with an oblique leg, or a narrower corridor of varying width |
| Confined target | a target that keeps to the fairway (all classes but crossing) |
| CT | the angle between the two vessels' headings |
| DCPA, TCPA | distance and time of the closest point of approach |
| Backward solve | choosing DCPA and TCPA first, then computing where the target must start |
| Round-trip check | re-classifying the realised encounter to make sure it is the class requested |
| A\* | a shortest-path search guided by an estimate of the remaining distance |
| Reachability | the set of places the own ship could be at each time |
| Separating-axis test | an exact overlap test for convex polygons |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/path.py`**

| Name | Purpose |
| --- | --- |
| [`ReferencePath.__init__()`](#path.ReferencePath.__init__) | Store the points of the path and the distance along it. |
| [`ReferencePath.tangent()`](#path.ReferencePath.tangent) | Unit tangent at a path index, by central difference where possible. |
| [`ReferencePath.curvature()`](#path.ReferencePath.curvature) | Signed curvature at a vertex [1/m], positive to starboard (Menger curvature). |
| [`ReferencePath.yaw_rate_for_tracking()`](#path.ReferencePath.yaw_rate_for_tracking) | Yaw rate that follows the path at `speed` [rad/s]: `u * kappa`. |
| [`ReferencePath.arclength()`](#path.ReferencePath.arclength) | Arc length of the vessel's projection on the path [m]. |
| [`ReferencePath.project()`](#path.ReferencePath.project) | Locate the vessel on the path and compute the tracking errors. |
| [`straight_points()`](#path.straight_points) | Points of a straight path. |
| [`curved_points()`](#path.curved_points) | Quadratic Bezier curve with a random control point (path modes "curve" and "mixed"). |

**`static_dynamic_obstacles/src/corridor.py`**

| Name | Purpose |
| --- | --- |
| [`Corridor.polygon()`](#corridor.Corridor.polygon) | The navigable polygon: left edge forward, right edge back. |
| [`Corridor.reference_path_points()`](#corridor.Corridor.reference_path_points) | The reference path: the centreline offset towards starboard (Rule 9(a)). |
| [`_heading_profile()`](#corridor._heading_profile) | Heading along the corridor, from a raised-cosine turn rate. |
| [`_width_profile()`](#corridor._width_profile) | Piecewise-linear width over 2-4 control points, honouring `W_max/W_min`. |
| [`build()`](#corridor.build) | Build one corridor from explicit parameters, centred in the basin. |
| [`_centre_in_basin()`](#corridor._centre_in_basin) | Rotate the corridor so that its chord lies on the basin's long axis, then centre it. |
| [`sample()`](#corridor.sample) | Sample one corridor. |
| [`rectangle()`](#corridor.rectangle) | A straight corridor of constant width. |
| [`nav_polygon()`](#corridor.nav_polygon) | Navigable polygon of basin mode: the basin shrunk by `inset`. |
| [`_ray_to_rectangle()`](#corridor._ray_to_rectangle) | Distance from each point along `direction` to the rectangle's boundary. |
| [`_clip_convex()`](#corridor._clip_convex) | Sutherland-Hodgman: `subject` clipped to the convex, CCW `clip`. |
| [`class _Band`](#corridor._Band) | The strip along the path that head-on targets keep to in basin mode. |
| [`class Basin`](#corridor.Basin) | A straight path inside the whole basin. |
| [`build_basin()`](#corridor.build_basin) | Build a leg across the open basin from its two end points. |
| [`sample_basin()`](#corridor.sample_basin) | Basin layout: fixed start and goal lines, both x drawn independently. |
| [`facility_walls()`](#corridor.facility_walls) | The room around the basin, as seen by the LiDAR before the boundary gate. |

**`static_dynamic_obstacles/src/targets.py`**

| Name | Purpose |
| --- | --- |
| [`hull_polygon()`](#targets.hull_polygon) | `HULL_OFFSETS` placed at a pose; heading 0 is +y, clockwise positive. |
| [`Target.step()`](#targets.Target.step) | Move the target ship by one time step, and let it react if its behaviour says so. |
| [`Target._react()`](#targets.Target._react) | Behaviours other than constant velocity. |
| [`Target._vary_speed()`](#targets.Target._vary_speed) | T-VS: keep the speed until the time of the change, then approach the final speed. |
| [`Target._react_vo()`](#targets.Target._react_vo) | T-RE: the COLREGs-VO rule, applied from the target's side. |
| [`is_confined()`](#targets.is_confined) | Does this class keep the target inside the channel? |
| [`confinement_violation()`](#targets.confinement_violation) | How far a confined target is outside its channel [m]; None if inside or unconfined. |
| [`clamp_to_corridor()`](#targets.clamp_to_corridor) | Keep a confined target inside the channel by turning it towards the channel's direction. |

**`static_dynamic_obstacles/src/obstacles.py`**

| Name | Purpose |
| --- | --- |
| [`ObstacleSampler.sample()`](#obstacles.ObstacleSampler.sample) | Draw a layout of panels from one of five families. |
| [`ObstacleSampler.one_near_path()`](#obstacles.ObstacleSampler.one_near_path) | One obstacle on or slightly beside the reference path. |
| [`ObstacleSampler.one_offpath()`](#obstacles.ObstacleSampler.one_offpath) | One distractor obstacle, far enough off the path to be ignorable. |
| [`ObstacleSampler.normal()`](#obstacles.ObstacleSampler.normal) | Independent near-path obstacles, rejecting overlaps. |
| [`ObstacleSampler.gate()`](#obstacles.ObstacleSampler.gate) | Two obstacles either side of the path, leaving a drivable gap. |
| [`ObstacleSampler.field_repair()`](#obstacles.ObstacleSampler.field_repair) | Perturbations of the recorded side-choice failure layout. |
| [`ObstacleSampler.target_side()`](#obstacles.ObstacleSampler.target_side) | Leave the side towards the path passable and block the wide side. |
| [`ObstacleSampler._one_target_side()`](#obstacles.ObstacleSampler._one_target_side) | Single slightly off-centre obstacle, so the clearer side is a choice. |

**`static_dynamic_obstacles/src/scenario.py`**

| Name | Purpose |
| --- | --- |
| [`class Scenario`](#scenario.Scenario) | One generated episode: channel, path, panels, target and the encounter they give. |
| [`class RejectionLog`](#scenario.RejectionLog) | Rejected draws by (class, width group, reason). |
| [`_width_bucket()`](#scenario._width_bucket) | Width group, cut at the predicted thresholds; "basin" is a group of its own. |
| [`width_thresholds()`](#scenario.width_thresholds) | Channel width [m] below which the usual manoeuvre of each class has no room. |
| [`ScenarioGenerator.sample()`](#scenario.ScenarioGenerator.sample) | One scenario, or None if no draw passed the checks. |
| [`ScenarioGenerator._sample_geometry()`](#scenario.ScenarioGenerator._sample_geometry) | Basin or channel for this episode. |
| [`ScenarioGenerator._sample_class()`](#scenario.ScenarioGenerator._sample_class) | Draw the encounter type with the weights of the stage. |
| [`ScenarioGenerator._sample_corridor()`](#scenario.ScenarioGenerator._sample_corridor) | Channel for this episode. |
| [`ScenarioGenerator._attempt()`](#scenario.ScenarioGenerator._attempt) | Draw one candidate and check it. |
| [`ScenarioGenerator._backward_solve()`](#scenario.ScenarioGenerator._backward_solve) | Find the start of a target that will produce the wanted DCPA and TCPA. |
| [`ScenarioGenerator._place_null()`](#scenario.ScenarioGenerator._place_null) | Place a null target: at range, on a nearly parallel course, without a close approach. |
| [`ScenarioGenerator._classify()`](#scenario.ScenarioGenerator._classify) | Class computed from the finished geometry. |
| [`ScenarioGenerator._containment_ok()`](#scenario.ScenarioGenerator._containment_ok) | Confined targets start and stay inside the channel; crossing targets start outside it. |
| [`ScenarioGenerator._track_inside()`](#scenario.ScenarioGenerator._track_inside) | True when the whole hull stays inside the area along the target's track. |
| [`own_start_s()`](#scenario.own_start_s) | Distance along the corridor at which the own ship starts [m]. |
| [`confinement_geometry()`](#scenario.confinement_geometry) | The water a confined target keeps to. |
| [`crossing_escape_feasible()`](#scenario.crossing_escape_feasible) | Can the own ship still avoid this crossing by a lawful action? |
| [`_sample_ct()`](#scenario._sample_ct) | Draw the heading-crossing angle of an encounter type. |
| [`seed_for()`](#scenario.seed_for) | The seed with this index in a namespace. |
| [`namespaces_are_disjoint()`](#scenario.namespaces_are_disjoint) | True when no two seed ranges share a seed. |

**`static_dynamic_obstacles/src/polygon_geometry.py`**

| Name | Purpose |
| --- | --- |
| [`polygons_overlap()`](#polygon_geometry.polygons_overlap) | Do two convex polygons overlap? (separating-axis test) |

**`static_dynamic_obstacles/src/feasibility.py`**

| Name | Purpose |
| --- | --- |
| [`free_grid()`](#feasibility.free_grid) | Boolean occupancy over `nav`'s bounding box: True where the hull fits. |
| [`route_length()`](#feasibility.route_length) | A* route length in metres (8-connected), or None if there is none. |
| [`layout_feasible()`](#feasibility.layout_feasible) | A route exists and is no longer than the Paper 2 ratio allows. |
| [`thin_to_feasible()`](#feasibility.thin_to_feasible) | Drop panels, nearest the reference path first, until a route exists. |

**`static_dynamic_obstacles/src/feasibility_st.py`**

| Name | Purpose |
| --- | --- |
| [`target_track()`](#feasibility_st.target_track) | (n, 2) target positions every `dt`, as the scenario moves it (no reaction). |
| [`_dilate()`](#feasibility_st._dilate) | Grow the marked area of a grid. |
| [`solvable()`](#feasibility_st.solvable) | Is there a trajectory from `start` to `goal` clear of the panels and of the target? |
| [`scenario_solvable()`](#feasibility_st.scenario_solvable) | `solvable` for a generated scenario: its own-ship spawn and leg goal. |

**`static_dynamic_obstacles/src/nominal.py`**

| Name | Purpose |
| --- | --- |
| [`nominal_encounter()`](#nominal.nominal_encounter) | Both tracks with the own ship on its path at `U_NOM`; call after `env.reset(...)`. |
