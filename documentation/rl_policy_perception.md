<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_perception.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: perception, encounters and the observation

Code reference for the chain that turns a LiDAR scan and an estimated pose into the policy's
70-value observation:

| File | Role |
| --- | --- |
| `src/tracking.py` | clustering, the Kalman-filter tracker, and the static/dynamic decision |
| `src/cpa_cri.py` | closest-point-of-approach geometry, the ship domain, and the collision risk index |
| `src/encounter.py` | COLREGs encounter classification, with hysteresis |
| `src/colregs/geometry.py` | CPA products, channel room, and whether the compliant turn fits |
| `src/colregs/context.py` | the per-target encounter context and its engagement state machine |
| `src/observation.py` | assembling the observation |
| `src/features_extractor.py` | the network layer that encodes the observation for the policy |

All under `asv-lidar/static_dynamic_obstacles/`. The sensors are described in
`rl_policy_vessel_sensors.md`, and the environment that calls this chain in `rl_policy_env.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Turn sensor data into the 70 numbers the policy reads. |
| **Input** | 720 LiDAR ranges [m], the estimated pose, the measured motion and the map |
| **Output** | the observation, in six branches; the tracks and the encounter contexts |
| **Used by** | the environment, the reward, the safety layer and the field bridge |
| **Read first** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) |
| **Read next** | [rl_policy_reward.md](rl_policy_reward.md) |

## Contents

- [1. The perception pipeline](#1-the-perception-pipeline)
- [2. Tracking (`tracking.py`)](#2-tracking-trackingpy)
- [3. CPA, ship domain and risk (`cpa_cri.py`)](#3-cpa-ship-domain-and-risk-cpa_cripy)
- [4. Encounter classification (`encounter.py`)](#4-encounter-classification-encounterpy)
- [5. The COLREGs package (`colregs/`)](#5-the-colregs-package-colregs)
- [6. The observation (`observation.py`)](#6-the-observation-observationpy)
- [7. The feature extractor (`features_extractor.py`)](#7-the-feature-extractor-features_extractorpy)
- [8. Glossary](#8-glossary)
- [Index](#index)

---

## 1. The perception pipeline

```text
 raw scan (720) ──▶ gate (boundary_raycast.gate_beams) ──▶ pooled sectors c_t (27)      → "lidar"
                          │
                          ▼
                     cluster (segment_scan) ──▶ track (Tracker: Kalman filter, association)
                                                   │
                                                   ▼
                              static or dynamic? (free-space motion evidence)
                                                   │ dynamic tracks
                                                   ▼
                              EncounterContext per track (ContextManager):
                              class, CPA, risk, engagement latch, admissibility
                                                   │
                                                   ▼
                              observation: target slot (16) + context (12) + previous action (2)
 map + estimated pose ──▶ boundary rays (7) → "boundary"; path errors (3) → "path"; ego (3) → "ego"
```

One **encounter context** per target and step is shared by three consumers: the observation, the
reward and the metrics. None of them recomputes the class or the CPA on its own. If two consumers
disagreed at a threshold, the policy would be penalised for a role it was never shown.

The context deliberately mixes three kinds of input:

| Group | Source | Why |
| --- | --- | --- |
| Class, DCPA, TCPA, the gates | **perceived** (the tracker) | the policy is never penalised for a role it was not shown |
| True range, true DCPA, true class | **ground truth** (simulation only, the reward) | the policy pays for hitting things whether or not it saw them |
| Room for the compliant turn | **the map** | where the vessel fits is a physical fact |

The ground-truth fields reach only the reward, which exists only in training. The policy itself
reads only the observation, which carries perceived and map information.

---

## 2. Tracking (`tracking.py`)

### 2.1 Why tracking

The pooled sectors cannot tell a wall 4 m away from a vessel closing at 1 m/s from 4 m away. The
tracker estimates each object's velocity, which the encounter logic needs.

Steps:

1. gate (outside this module);
2. cluster the remaining returns;
3. lift them into the world frame with the **estimated** pose, from the **sensor's** position;
4. associate clusters with tracks;
5. estimate each track's velocity with a Kalman filter;
6. classify static or dynamic.

The pipeline is biased toward **under**-detection: taking a static panel for a vessel is a false
positive with COLREGs consequences, and can trigger an emergency stop.

### 2.2 Clustering

Process-wide counters give tracks and scans unique identifiers. `_MAX_LATERAL_BEAMS` caps a check
in section 2.4.

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L34), lines 34–38</sub>

```python
_next_track_id = itertools.count(1)
_next_scan_serial = itertools.count(1)

# Largest number of beams checked on each side of a point in `ScanFrame.passes_through`.
_MAX_LATERAL_BEAMS = 30
```

<a id="tracking.scan_to_points"></a>

#### `scan_to_points()`

World coordinates of the returns in a scan; empty beams are dropped.

```python
scan_to_points(ranges, bearings_deg, x, y, heading_deg, max_range=cfg.LIDAR_RANGE) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | range of every beam [m] |
| `bearings_deg` |  |  | bearing of every beam from the bow [deg], clockwise |
| `x`, `y` | `float` |  | position of the LiDAR [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `max_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `np.ndarray` – array (n, 2) of positions (x, y) [m]

**Example**

```python
>>> scan_to_points([5.0, 25.0], [0.0, 90.0], x=2.0, y=1.0, heading_deg=0.0)
array([[2., 6.]])
```

**How it works**

Converts each return to a world point: bearing b relative to heading ψ at range r, from sensor
position (x, y), gives $(x + r\sin(\psi + b),\ y + r\cos(\psi + b))$. No-returns are dropped.

**Used by** `safety_track_persistence.TrackPersistencePerception._scan`, [`segment_scan`](#tracking.segment_scan), [`ScanFrame.from_scan`](#tracking.ScanFrame.from_scan), [`target_hull.TargetHull._look`](field_trials_bridge.md#target_hull.TargetHull._look)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L42"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 42–56 (15 lines)</summary>

```python
def scan_to_points(ranges, bearings_deg, x: float, y: float,
                   heading_deg: float, *, max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """World coordinates of the returns in a scan; empty beams are dropped.

    `(x, y)` is the position of the sensor, from the estimated pose.
    """
    r = np.asarray(ranges, dtype=np.float64)
    b = np.asarray(bearings_deg, dtype=np.float64)
    valid = r < float(max_range) - 1e-6
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)

    r, b = r[valid], b[valid]
    a = np.radians(float(heading_deg) + b)
    return np.column_stack((float(x) + r * np.sin(a), float(y) + r * np.cos(a)))
```

</details>

<a id="tracking.sensor_origin"></a>

#### `sensor_origin()`

Position of the LiDAR for a given vessel position and heading.

```python
sensor_origin(x, y, heading_deg, offset=None) -> Tuple[float, float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | `float` |  | position of the vessel [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `offset` | `float` | `None` | distance of the LiDAR ahead of the vessel's reference point [m]; None takes it from the vessel model |

**Returns** `Tuple[float, float]` – position (x, y) [m]

**How it works**

The LiDAR sits 0.86 m ahead of the vessel's reference point. Lifting from the reference point
instead would make every static object appear to move by 0.86 m per radian of heading change.

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive), `safety_hull_perception.HullSafetyPerception.snapshot`, `safety_perception.SafetyPerception.snapshot`, `safety_track_persistence.TrackPersistencePerception._scan`, [`target_hull.TargetHull._look`](field_trials_bridge.md#target_hull.TargetHull._look) and 1 more

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L59), lines 59–66</sub>

```python
def sensor_origin(x: float, y: float, heading_deg: float,
                  offset: float = None) -> Tuple[float, float]:
    """Position of the LiDAR for a given vessel position and heading."""
    if offset is None:
        from ship import LIDAR_OFFSET_M
        offset = LIDAR_OFFSET_M
    a = np.radians(float(heading_deg))
    return float(x) + float(offset) * float(np.sin(a)), float(y) + float(offset) * float(np.cos(a))
```

<a id="tracking.Cluster"></a>

#### `class Cluster`

One segment of the scan: its centroid and returns in the world frame.

```python
class Cluster(centroid, points, origin=None)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `centroid` | `np.ndarray` |  | mean position of the returns (x, y) [m] |
| `points` | `np.ndarray` |  | the returns (x, y) [m] |
| `origin` | `Optional[np.ndarray]` | `None` | position of the LiDAR when they were measured (x, y) [m] |

**How it works**

A cluster's centroid, its world points, and the sensor position they were seen from. The extra
methods let a cluster be used where a plain centroid array is expected.

**Used by** [`segment_scan`](#tracking.segment_scan)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L69"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 69–87 (19 lines)</summary>

```python
@dataclass
class Cluster:
    """One segment of the scan: its centroid and returns in the world frame.

    `origin` is the sensor position; the hull fit uses it to tell near faces from far ones.
    """

    centroid: np.ndarray
    points: np.ndarray
    origin: Optional[np.ndarray] = None

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.centroid, dtype=dtype)

    def __getitem__(self, index):
        return self.centroid[index]

    def __len__(self) -> int:
        return len(self.centroid)
```

</details>

<a id="tracking.segment_scan"></a>

#### `segment_scan()`

Split the scan into clusters of neighbouring returns.

```python
segment_scan(
    ranges, bearings_deg, x, y, heading_deg, eps=cfg.CLUSTER_EPS,
    min_points=cfg.CLUSTER_MIN_POINTS, beam_res_deg=cfg.LIDAR_BEAM_RES_DEG,
    max_range=cfg.LIDAR_RANGE) -> List[Cluster]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | range of every beam [m] |
| `bearings_deg` |  |  | bearing of every beam from the bow [deg], clockwise |
| `x`, `y` | `float` |  | position of the LiDAR [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `eps` | `float` | `cfg.CLUSTER_EPS` | largest gap within one object, besides the arc of one beam [m] |
| `min_points` | `int` | `cfg.CLUSTER_MIN_POINTS` | fewest returns of a cluster; smaller ones are dropped |
| `beam_res_deg` | `float` | `cfg.LIDAR_BEAM_RES_DEG` | angle between neighbouring beams [deg] |
| `max_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `List[Cluster]` – the clusters

**How it works**

**Adaptive-breakpoint segmentation.** The scan is already ordered by bearing, so clustering is one
pass. Two consecutive returns join the same cluster when:

- they are on adjacent beams (a skipped beam is a no-return between them, itself a sign of a gap);
- they are closer than ε + the arc one beam subtends at that range, $\varepsilon + \theta r$. At 0.5°
  that arc is 1.7 cm at 2 m and 14 cm at 16 m, so a fixed threshold would either split distant
  objects or merge near ones.

A cluster spanning the ±180° seam is rejoined. Clusters with fewer than 4 points are discarded
(a rope gives 1–2).

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive), [`cluster_scan`](#tracking.cluster_scan)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L90"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 90–129 (40 lines)</summary>

```python
def segment_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float, *,
                 eps: float = cfg.CLUSTER_EPS,
                 min_points: int = cfg.CLUSTER_MIN_POINTS,
                 beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
                 max_range: float = cfg.LIDAR_RANGE) -> List[Cluster]:
    """Split the scan into clusters of neighbouring returns.

    Two consecutive returns belong together when they are closer than `eps` plus the arc of one
    beam at that range, because the spacing between beams grows with distance.
    """
    r = np.asarray(ranges, dtype=np.float64)
    b = np.asarray(bearings_deg, dtype=np.float64)
    valid = np.flatnonzero(r < float(max_range) - 1e-6)
    if valid.size == 0:
        return []

    pts = scan_to_points(r, b, x, y, heading_deg, max_range=max_range)
    beam_arc = np.radians(float(beam_res_deg)) * r[valid]

    groups: List[List[int]] = [[0]]
    for k in range(1, valid.size):
        # A beam without a return in between marks the edge of an object.
        contiguous = (valid[k] - valid[k - 1]) == 1
        gap = float(np.linalg.norm(pts[k] - pts[k - 1]))
        threshold = float(eps) + float(beam_arc[k])
        if contiguous and gap <= threshold:
            groups[-1].append(k)
        else:
            groups.append([k])

    # Join a cluster that was split at the first and last beam.
    if len(groups) > 1 and (valid[0] % len(r)) == 0 and (valid[-1] == len(r) - 1):
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if gap <= float(eps) + float(beam_arc[-1]):
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    origin = np.array([float(x), float(y)])
    return [Cluster(pts[g].mean(axis=0), pts[g], origin)
            for g in groups if len(g) >= int(min_points)]
```

</details>

### 2.3 Hull fitting (diagnostic)

<a id="tracking.hull_fit_centre"></a>

#### `hull_fit_centre()`

Centre of a hull of known size fitted to the returns from its visible faces.

```python
hull_fit_centre(
    points, origin, length=None, breadth=None, prior_axis_deg=None, step_deg=None,
    return_heading=False)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `points` |  |  | LiDAR returns (x, y) in the world frame [m] |
| `origin` |  |  | position of the LiDAR (x, y) [m] |
| `length` | `float` | `None` | length of the hull [m]; None takes the vessel's |
| `breadth` | `float` | `None` | breadth of the hull [m]; None takes the vessel's |
| `prior_axis_deg` | `Optional[float]` | `None` | course of the track [deg], which tells the length from the breadth; None if not known |
| `step_deg` | `float` | `None` | step of the search over the orientation [deg] |
| `return_heading` | `bool` | `False` | also return the heading of the hull |

**Returns** centre (x, y) [m], or `(centre, heading [deg])` with `return_heading`; None without a reliable fit

**How it works**

A centroid sits on the visible faces, up to half a hull length toward the sensor. This function
fits a known-size rectangle (1.725 m × 0.50 m) to the points:

1. **L-shape fit** (Zhang et al. 2017): try orientations every 2° over 0–90°. For each, score how
   close every point lies to the nearest edge of the bounding rectangle in that orientation (the
   sum of 1 / distance), and keep the best.
2. Decide which axis is the length: from the track's course if known, otherwise the longer extent.
   Too short a cluster gives no answer.
3. For each axis, complete the extent to the known size **away from the sensor**, since the unseen
   faces are the far ones. An end cut off by the 1 m dead zone is not a real end, so the other end
   anchors the fit.

The tracker feeds centroids (`TRACK_MEASUREMENT = "centroid"`). The fit is computed for diagnostics
and an optional stop-test view, both off in the baseline.

**Used by** [`Tracker._fit`](#tracking.Tracker._fit)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L133"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 133–214 (82 lines)</summary>

```python
def hull_fit_centre(points, origin, *, length: float = None, breadth: float = None,
                    prior_axis_deg: Optional[float] = None,
                    step_deg: float = None, return_heading: bool = False):
    """Centre of a hull of known size fitted to the returns from its visible faces.

    The centroid of the returns lies up to half a hull length towards the own ship and moves as
    the view changes.  The orientation is the one that brings the returns closest to the edges
    of a rectangle (L-shape fit, Zhang et al., 2017).  Each side is then completed to `length`
    or `breadth` away from the sensor, since the unseen faces are the far ones.

    `prior_axis_deg` (the track's course) says which axis is the length.  Without it the longer
    side is taken, and None is returned when the cluster is too short to tell.  With
    `return_heading`, returns `(centre, heading)`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    length = float(cfg.LOA if length is None else length)
    breadth = float(cfg.BREADTH if breadth is None else breadth)
    step = float(cfg.TRACK_FIT_STEP_DEG if step_deg is None else step_deg)
    origin = np.asarray(origin, dtype=np.float64)

    best_score, best_theta = -np.inf, 0.0
    for theta in np.radians(np.arange(0.0, 90.0, step)):
        e1 = np.array([np.cos(theta), np.sin(theta)])
        e2 = np.array([-np.sin(theta), np.cos(theta)])
        c1, c2 = pts @ e1, pts @ e2
        d1 = np.minimum(c1 - c1.min(), c1.max() - c1)
        d2 = np.minimum(c2 - c2.min(), c2.max() - c2)
        score = float(np.sum(1.0 / np.maximum(np.minimum(d1, d2), 0.01)))
        if score > best_score:
            best_score, best_theta = score, theta
    e1 = np.array([np.cos(best_theta), np.sin(best_theta)])
    e2 = np.array([-np.sin(best_theta), np.cos(best_theta)])
    ext1 = float(np.ptp(pts @ e1))
    ext2 = float(np.ptp(pts @ e2))

    if prior_axis_deg is not None:
        a = np.radians(float(prior_axis_deg))
        heading = np.array([np.sin(a), np.cos(a)])      # compass -> world
        length_axis_first = abs(float(heading @ e1)) >= abs(float(heading @ e2))
    else:
        if max(ext1, ext2) < breadth + float(cfg.TRACK_FIT_AMBIGUOUS_M):
            return None
        length_axis_first = ext1 >= ext2
    axes = ((e1, length), (e2, breadth)) if length_axis_first else ((e1, breadth), (e2, length))

    centre = np.zeros(2)
    tol = float(cfg.TRACK_FIT_FULL_EXTENT_TOL_M)
    ranges = np.linalg.norm(pts - origin, axis=1)
    clip_at = float(cfg.LIDAR_MIN_RANGE) + float(cfg.TRACK_FIT_DEAD_ZONE_TOL_M)
    for axis, size in axes:
        proj = pts @ axis
        lo, hi = float(proj.min()), float(proj.max())
        mid = 0.5 * (lo + hi)
        s = float(origin @ axis)
        # An end on the edge of the sensor's dead zone is not the end of the hull.
        lo_clipped = bool(np.min(ranges[proj <= lo + 0.05]) <= clip_at)
        hi_clipped = bool(np.min(ranges[proj >= hi - 0.05]) <= clip_at)
        if hi - lo >= size - tol and not (lo_clipped or hi_clipped):
            c = mid
        elif lo_clipped and not hi_clipped:
            c = hi - 0.5 * size
        elif hi_clipped and not lo_clipped:
            c = lo + 0.5 * size
        elif hi - lo >= size - tol:
            c = mid
        elif s <= mid:
            c = lo + 0.5 * size          # sensor on the low side: the unseen faces are high
        else:
            c = hi - 0.5 * size
        centre += c * axis
    if not return_heading:
        return centre
    # Heading of the length axis, pointed along the track's course.
    heading_deg = None
    if prior_axis_deg is not None:
        length_axis = axes[0][0] if axes[0][1] == length else axes[1][0]
        heading_deg = float(np.degrees(np.arctan2(length_axis[0], length_axis[1]))) % 360.0
        if abs(((heading_deg - float(prior_axis_deg)) + 180.0) % 360.0 - 180.0) > 90.0:
            heading_deg = (heading_deg + 180.0) % 360.0
    return centre, heading_deg
```

</details>

<a id="tracking.cluster_scan"></a>

#### `cluster_scan()`

`segment_scan`, but only the centroids.

```python
cluster_scan(ranges, bearings_deg, x, y, heading_deg, **kwargs) -> List[np.ndarray]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ranges` |  | range of every beam [m] |
| `bearings_deg` |  | bearing of every beam from the bow [deg], clockwise |
| `x`, `y` | `float` | position of the LiDAR [m] |
| `heading_deg` | `float` | heading [deg], clockwise from +y |
| `**kwargs` |  | options of `segment_scan` |

**Returns** `List[np.ndarray]` – centroids (x, y) [m]

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L217), lines 217–220</sub>

```python
def cluster_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float,
                 **kwargs) -> List[np.ndarray]:
    """`segment_scan`, but only the centroids."""
    return [c.centroid for c in segment_scan(ranges, bearings_deg, x, y, heading_deg, **kwargs)]
```

### 2.4 Free-space motion evidence

<a id="tracking.ScanFrame.from_scan"></a>

#### `ScanFrame.from_scan()`

Build a `ScanFrame` from the ranges of one revolution.

```python
ScanFrame.from_scan(
    ranges, bearings_deg, origin_xy, heading_deg, max_range=cfg.LIDAR_RANGE) -> 'ScanFrame'
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | range of every beam [m] |
| `bearings_deg` |  |  | bearing of every beam from the bow [deg], clockwise |
| `origin_xy` |  |  | position of the LiDAR (x, y) [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `max_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `'ScanFrame'` – the scan with the world position of every return

**How it works**

One revolution, as the motion test needs it: the sensor origin, heading, all ranges and world
points. It is built from the **raw** scan, walls included, because a ray that ends on a wall has
passed through everything in front of it.

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive), `safety_perception.SafetyPerception.snapshot`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L240"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 240–252 (13 lines)</summary>

```python
@classmethod
def from_scan(cls, ranges, bearings_deg, origin_xy, heading_deg: float, *,
              max_range: float = cfg.LIDAR_RANGE) -> "ScanFrame":
    b = np.asarray(bearings_deg, dtype=np.float64)
    n = b.size
    # The beam lookup assumes that beam 0 points ahead and that bearings increase clockwise.
    assert abs(b[0]) < 1e-9 and abs(((b[1] - b[0]) % 360.0) - 360.0 / n) < 1e-9
    r = np.asarray(ranges, dtype=np.float64).copy()
    origin = np.asarray(origin_xy, dtype=np.float64)
    return cls(origin=origin, heading_deg=float(heading_deg), ranges=r,
               points=scan_to_points(r, b, origin[0], origin[1], heading_deg,
                                     max_range=max_range),
               serial=next(_next_scan_serial), max_range=float(max_range))
```

</details>

<a id="tracking.ScanFrame.passes_through"></a>

#### `ScanFrame.passes_through()`

True where the rays of this scan went at least `tol` beyond each point.

```python
ScanFrame.passes_through(points, tol) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | LiDAR returns (x, y) in the world frame [m] |
| `tol` | `float` | distance that a ray must go beyond the point [m]; it allows for pose error |

**Returns** `np.ndarray` – one truth value per point

**How it works**

For each point: did this scan's rays go **clearly beyond** it (by at least `tol`)?

1. The point's range ρ and bearing are computed relative to the sensor, and the nearest beam found.
2. Points inside the 1 m dead zone are unknown (false).
3. The beam toward the point must have **returned** from beyond ρ + tol. An empty beam certifies
   nothing, because the sensor reports nothing inside 1 m and dark surfaces may not return.
4. Every beam within the angle $\arctan(tol/\rho)$ either side must also reach beyond ρ + tol, so
   the result survives a pose error of `tol` in any direction, not only along the ray.

**Used by** `safety_perception.SafetyPerception._clear_vacated`, `safety_track_persistence.TrackPersistencePerception._contradicted`, [`motion_evidence`](#tracking.motion_evidence)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L254"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 254–278 (25 lines)</summary>

```python
def passes_through(self, points: np.ndarray, tol: float) -> np.ndarray:
    """True where the rays of this scan went at least `tol` beyond each point.

    The beam towards the point must have returned from beyond it.  The beams within `tol` to
    either side must not end short of it, so that a small pose error cannot make a ray graze
    past a corner.  Points inside the dead zone give False.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if pts.size == 0:
        return np.zeros(0, dtype=bool)
    n = self.ranges.size
    rel = pts - self.origin[None, :]
    rho = np.hypot(rel[:, 0], rel[:, 1])
    bearing = np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) - self.heading_deg
    idx = np.rint((bearing % 360.0) / (360.0 / n)).astype(np.int64) % n
    ok = rho >= cfg.LIDAR_MIN_RANGE
    centre = self.ranges[idx]
    ok &= (centre < self.max_range - 1e-6) & (centre > rho + float(tol))
    spread = np.degrees(np.arctan2(float(tol), np.maximum(rho, 1e-6)))
    half = np.clip(np.ceil(spread / (360.0 / n)), 1, _MAX_LATERAL_BEAMS).astype(np.int64)
    for k in range(1, int(half.max()) + 1):
        within = half >= k
        ok &= ~within | ((self.ranges[(idx + k) % n] > rho + float(tol))
                         & (self.ranges[(idx - k) % n] > rho + float(tol)))
    return ok
```

</details>

<a id="tracking.ScanFrame.explains"></a>

#### `ScanFrame.explains()`

True where this scan had a return within `radius` of each point.

```python
ScanFrame.explains(points, radius) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | LiDAR returns (x, y) in the world frame [m] |
| `radius` | `float` | largest distance between the point and a return [m] |

**Returns** `np.ndarray` – one truth value per point

**How it works**

For each point: did this scan have a return within `radius` of it? The scan's points are first
narrowed to the bounding box of the query, then the nearest distances are computed in one array
operation.

**Used by** `safety_perception.SafetyPerception._clear_vacated`, `safety_track_persistence.TrackPersistencePerception._contradicted`, [`motion_evidence`](#tracking.motion_evidence)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L280), lines 280–291</sub>

```python
def explains(self, points: np.ndarray, radius: float) -> np.ndarray:
    """True where this scan had a return within `radius` of each point."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if pts.size == 0 or self.points.size == 0:
        return np.zeros(len(pts), dtype=bool)
    lo = pts.min(axis=0) - radius
    hi = pts.max(axis=0) + radius
    near = self.points[np.all((self.points >= lo) & (self.points <= hi), axis=1)]
    if near.size == 0:
        return np.zeros(len(pts), dtype=bool)
    d2 = np.min(np.sum((pts[:, None, :] - near[None, :, :]) ** 2, axis=-1), axis=1)
    return d2 <= float(radius) ** 2
```

**`MotionEvidence` and `motion_evidence`**

Between a track's observation now and its observation 2 s ago:

- **appear**: a current point where the old scan's rays passed clearly through, and the old scan had
  no return near it. Something now occupies space that was seen to be empty.
- **vacate**: an old point where the current scan's rays pass clearly through, and the current scan
  has no return near it. Something left space that is now seen through.

A static solid can do neither from any viewpoint: a ray through a point of its boundary would have
hit it. A face newly revealed was hidden, not empty, so it does not count. The update counts as
moving with at least 3 violations, making up at least 10 % of the points compared.

<a id="tracking.MotionEvidence"></a>

#### `class MotionEvidence`

Points of a track that appeared or vacated over the window.

```python
class MotionEvidence(appear, vacate, compared)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `appear` | `int` | points now in space that was free at the start of the window |
| `vacate` | `int` | earlier points in space that is free now |
| `compared` | `int` | number of points tested |

**Used by** [`motion_evidence`](#tracking.motion_evidence)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L294"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 294–309 (16 lines)</summary>

```python
@dataclass
class MotionEvidence:
    """Points of a track that appeared or vacated over the window."""

    appear: int
    vacate: int
    compared: int

    @property
    def violations(self) -> int:
        return self.appear + self.vacate

    @property
    def moving(self) -> bool:
        return (self.violations >= cfg.MOTION_MIN_POINTS
                and self.violations >= cfg.MOTION_MIN_FRAC * max(self.compared, 1))
```

</details>

<a id="tracking.motion_evidence"></a>

#### `motion_evidence()`

Count the points that appeared and vacated between two observations of a track.

```python
motion_evidence(
    current_points, current_scan, reference_points, reference_scan, tol=cfg.MOTION_PASS_TOL_M,
    explain=cfg.MOTION_EXPLAIN_M) -> MotionEvidence
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `current_points` | `np.ndarray` |  | the object's returns now (x, y) [m] |
| `current_scan` | `ScanFrame` |  | the scan of this step |
| `reference_points` | `np.ndarray` |  | its returns at the start of the window (x, y) [m] |
| `reference_scan` | `ScanFrame` |  | the scan at the start of the window |
| `tol` | `float` | `cfg.MOTION_PASS_TOL_M` | distance that a ray must go beyond a point to call it free [m] |
| `explain` | `float` | `cfg.MOTION_EXPLAIN_M` | a point this close to a return of the other scan is not counted [m] |

**Returns** `MotionEvidence` – the counts

**Used by** [`Tracker._evidence`](#tracking.Tracker._evidence)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L312"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 312–326 (15 lines)</summary>

```python
def motion_evidence(current_points: np.ndarray, current_scan: ScanFrame,
                    reference_points: np.ndarray, reference_scan: ScanFrame, *,
                    tol: float = cfg.MOTION_PASS_TOL_M,
                    explain: float = cfg.MOTION_EXPLAIN_M) -> MotionEvidence:
    """Count the points that appeared and vacated between two observations of a track."""
    cur = np.atleast_2d(np.asarray(current_points, dtype=np.float64))
    ref = np.atleast_2d(np.asarray(reference_points, dtype=np.float64))
    appear = vacate = 0
    if cur.size:
        appear = int(np.sum(reference_scan.passes_through(cur, tol)
                            & ~reference_scan.explains(cur, explain)))
    if ref.size:
        vacate = int(np.sum(current_scan.passes_through(ref, tol)
                            & ~current_scan.explains(ref, explain)))
    return MotionEvidence(appear, vacate, len(cur) + len(ref))
```

</details>

### 2.5 The Kalman filter: `Track`

<a id="tracking.Track.__init__"></a>

#### `Track.__init__()`

Start a track at a detection, with zero velocity.

```python
Track.__init__(
    position, dt=cfg.UPDATE_RATE, process_accel=cfg.KF_PROCESS_NOISE_ACCEL,
    meas_noise=cfg.KF_MEAS_NOISE_POS) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `position` |  |  | position of the detection (x, y) [m] |
| `dt` | `float` | `cfg.UPDATE_RATE` | time step [s] |
| `process_accel` | `float` | `cfg.KF_PROCESS_NOISE_ACCEL` | standard deviation of the acceleration that the filter allows for [m/s²] |
| `meas_noise` | `float` | `cfg.KF_MEAS_NOISE_POS` | standard deviation of a measured position [m] |

**How it works**

The state is $[x, y, v_x, v_y]$ with covariance P, initialised at the detection with zero velocity
and a velocity variance of 0.5 (m/s)². Also held:

- hit, miss and age counts, and the longest run of misses;
- the observation slot;
- the velocity noise of the robustness study;
- the hull-fit offset;
- the motion classifier's state: the recent points history and the evidence and quiet runs.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L337"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 337–369 (33 lines)</summary>

```python
def __init__(self, position, *, dt: float = cfg.UPDATE_RATE,
             process_accel: float = cfg.KF_PROCESS_NOISE_ACCEL,
             meas_noise: float = cfg.KF_MEAS_NOISE_POS) -> None:
    self.id = next(_next_track_id)
    self.dt = float(dt)
    self.q = float(process_accel) ** 2
    self.r = float(meas_noise) ** 2

    self.state = np.array([position[0], position[1], 0.0, 0.0], dtype=np.float64)
    self.cov = np.diag([self.r, self.r, cfg.KF_INIT_VEL_VAR, cfg.KF_INIT_VEL_VAR])

    self.hits = 1
    self.misses = 0
    self.max_coast = 0
    self.age = 1
    self.slot: Optional[int] = None
    # Error added to the velocity estimate, held for one step.
    self._vel_noise = np.zeros(2, dtype=np.float64)
    # Offset from the cluster's centroid to the centre of the fitted hull.
    self.fit_offset = np.zeros(2, dtype=np.float64)
    self.fit_offset_known = False
    # Latest hull fit, whichever measurement feeds the filter; None without a reliable one.
    self.last_fit_centre: Optional[np.ndarray] = None
    self.last_fit_heading_deg: Optional[float] = None

    # `history`: (scan number, returns) of the last detections in the window, oldest first.
    self.is_dynamic = False
    self._pending: Optional[bool] = None
    self._pending_steps = 0
    self.history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=cfg.MOTION_WINDOW_STEPS)
    self.evidence_run = 0
    self.quiet_run = 0
    self.last_evidence: Optional[MotionEvidence] = None
```

</details>

Position, velocity (with any injected noise), speed, the course of the velocity (atan2(vx, vy),
compass), and `confirmed`: at least 2 hits.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L372"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 372–392 (21 lines)</summary>

```python
@property
def position(self) -> np.ndarray:
    return self.state[:2].copy()

@property
def velocity(self) -> np.ndarray:
    return self.state[2:] + self._vel_noise

@property
def speed(self) -> float:
    return float(np.linalg.norm(self.velocity))

@property
def course_deg(self) -> float:
    """Compass course of the estimated velocity; 0 deg = +y, clockwise."""
    vx, vy = self.velocity
    return float(np.degrees(np.arctan2(vx, vy))) % 360.0

@property
def confirmed(self) -> bool:
    return self.hits >= cfg.TRACK_MIN_HITS
```

</details>

<a id="tracking.Track._matrices"></a>

#### `Track._matrices()`

Transition matrix and process noise of the constant-velocity model.

```python
Track._matrices(dt)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `dt` | `float` | time step [s] |

**Returns** `(F, Q)`, both 4 × 4

**How it works**

The **constant-velocity model**: position advances by velocity × dt,

$$F = \begin{bmatrix}1 & 0 & dt & 0\\ 0 & 1 & 0 & dt\\ 0 & 0 & 1 & 0\\ 0 & 0 & 0 & 1\end{bmatrix}$$

The process noise Q models a random acceleration held constant over each step (variance q = 0.1²).
Per axis its block is $q\begin{bmatrix}dt^4/4 & dt^3/2\\ dt^3/2 & dt^2\end{bmatrix}$.

**Used by** [`Track.predict`](#tracking.Track.predict)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L395), lines 395–405</sub>

```python
def _matrices(self, dt: float):
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    # Piecewise-constant white acceleration.
    q = self.q * np.array([
        [dt ** 4 / 4, 0.0, dt ** 3 / 2, 0.0],
        [0.0, dt ** 4 / 4, 0.0, dt ** 3 / 2],
        [dt ** 3 / 2, 0.0, dt ** 2, 0.0],
        [0.0, dt ** 3 / 2, 0.0, dt ** 2],
    ])
    return f, q
```

<a id="tracking.Track.predict"></a>

#### `Track.predict()`

Move the state forward by one time step.

```python
Track.predict(dt=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dt` | `Optional[float]` | `None` | time step [s]; None takes the track's own |

**How it works**

Prediction: $x \leftarrow Fx$, $P \leftarrow FPF^\top + Q$.

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L407), lines 407–412</sub>

```python
def predict(self, dt: Optional[float] = None) -> None:
    dt = self.dt if dt is None else float(dt)
    f, q = self._matrices(dt)
    self.state = f @ self.state
    self.cov = f @ self.cov @ f.T + q
    self.age += 1
```

<a id="tracking.Track.update"></a>

#### `Track.update()`

Correct the state with a measured position.

```python
Track.update(measurement) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `measurement` | measured position (x, y) [m] |

**How it works**

Correction with a position measurement z, where H picks the position out of the state and
R = 0.05² I:

$$y = z - Hx,\quad S = HPH^\top + R,\quad K = PH^\top S^{-1},\quad x \leftarrow x + Ky,\quad P \leftarrow (I - KH)P$$

K, the Kalman gain, weighs the measurement against the prediction by their uncertainties.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L414"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 414–426 (13 lines)</summary>

```python
def update(self, measurement) -> None:
    h = np.zeros((2, 4))
    h[0, 0] = h[1, 1] = 1.0
    r = self.r * np.eye(2)

    innovation = np.asarray(measurement, dtype=np.float64) - h @ self.state
    s = h @ self.cov @ h.T + r
    gain = self.cov @ h.T @ np.linalg.inv(s)
    self.state = self.state + gain @ innovation
    self.cov = (np.eye(4) - gain @ h) @ self.cov

    self.hits += 1
    self.misses = 0
```

</details>

**`mark_missed`, `set_velocity_noise` and `update_motion_class`**

The original speed-based classifier, kept as the ablation: dynamic above 0.15 m/s, back to static
below 0.08 m/s, each change held for 2 steps.

<a id="tracking.Track.mark_missed"></a>

#### `Track.mark_missed()`

Count a scan in which the object was not detected.

```python
Track.mark_missed() -> None
```

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L428), lines 428–430</sub>

```python
def mark_missed(self) -> None:
    self.misses += 1
    self.max_coast = max(self.max_coast, self.misses)
```

<a id="tracking.Track.set_velocity_noise"></a>

#### `Track.set_velocity_noise()`

Add an error to the velocity estimate for this step (degradation study).

```python
Track.set_velocity_noise(noise) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `noise` | error (x, y) added to the velocity [m/s] |

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L432), lines 432–434</sub>

```python
def set_velocity_noise(self, noise) -> None:
    """Add an error to the velocity estimate for this step (degradation study)."""
    self._vel_noise = np.asarray(noise, dtype=np.float64)
```

<a id="tracking.Track.update_motion_class"></a>

#### `Track.update_motion_class()`

The "speed" classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`.

```python
Track.update_motion_class() -> None
```

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L437"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 437–460 (24 lines)</summary>

```python
def update_motion_class(self) -> None:
    """The "speed" classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`.

    Also used for detections that carry no returns.
    """
    speed = self.speed
    candidate = speed > cfg.DYNAMIC_SPEED_ON if not self.is_dynamic \
        else speed > cfg.DYNAMIC_SPEED_OFF

    if candidate == self.is_dynamic:
        self._pending = None
        self._pending_steps = 0
        return

    if self._pending == candidate:
        self._pending_steps += 1
    else:
        self._pending = candidate
        self._pending_steps = 1

    if self._pending_steps >= cfg.DYNAMIC_HOLD_STEPS:
        self.is_dynamic = candidate
        self._pending = None
        self._pending_steps = 0
```

</details>

<a id="tracking.Track.apply_evidence"></a>

#### `Track.apply_evidence()`

Label the track from the free-space evidence.

```python
Track.apply_evidence(evidence) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `evidence` | `Optional[MotionEvidence]` | result of the free-space test, or None when the track is too young to compare |

**How it works**

The free-space classifier's **asymmetric hysteresis**: promote to dynamic after 2 consecutive
moving updates (0.8 s); demote after 4 consecutive quiet ones (2 s).

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L462"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 462–480 (19 lines)</summary>

```python
def apply_evidence(self, evidence: Optional[MotionEvidence]) -> None:
    """Label the track from the free-space evidence.

    It becomes dynamic after `DYNAMIC_PROMOTE_STEPS` updates in a row with motion, and static
    after `DYNAMIC_DEMOTE_STEPS` without.  None (a track too young to compare) changes nothing.
    """
    self.last_evidence = evidence
    if evidence is None:
        return
    if evidence.moving:
        self.evidence_run += 1
        self.quiet_run = 0
    else:
        self.quiet_run += 1
        self.evidence_run = 0
    if not self.is_dynamic and self.evidence_run >= cfg.DYNAMIC_PROMOTE_STEPS:
        self.is_dynamic = True
    elif self.is_dynamic and self.quiet_run >= cfg.DYNAMIC_DEMOTE_STEPS:
        self.is_dynamic = False
```

</details>

### 2.6 The tracker

<a id="tracking.Tracker.__init__"></a>

#### `Tracker.__init__()`

Set up the tracker without any tracks.

```python
Tracker.__init__(
    dt=cfg.UPDATE_RATE, gate_dist=cfg.TRACK_GATE_DIST, max_misses=cfg.TRACK_MAX_MISSES,
    dropout_p=cfg.DETECTION_DROPOUT_P, velocity_noise=cfg.TRACK_VELOCITY_NOISE,
    classifier=cfg.MOTION_CLASSIFIER, measurement=None, rng=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dt` | `float` | `cfg.UPDATE_RATE` | time step [s] |
| `gate_dist` | `float` | `cfg.TRACK_GATE_DIST` | largest distance between a detection and the track it is given to [m] |
| `max_misses` | `int` | `cfg.TRACK_MAX_MISSES` | scans in a row without a detection after which a track is dropped |
| `dropout_p` | `float` | `cfg.DETECTION_DROPOUT_P` | probability that a detection is lost (degradation study) |
| `velocity_noise` | `float` | `cfg.TRACK_VELOCITY_NOISE` | standard deviation of the error added to each velocity [m/s] (degradation study) |
| `classifier` | `str` | `cfg.MOTION_CLASSIFIER` | how moving objects are told from static ones: `free_space` or `speed` |
| `measurement` | `Optional[str]` | `None` | position given to the filter: `centroid` or `hull_fit`; None takes the setting |
| `rng` | `Optional[np.random.Generator]` | `None` | random number generator (`numpy.random.Generator`) |

**Raises** `ValueError`

**How it works**

A **nearest-neighbour** tracker. At one target, the more elaborate probabilistic association
methods offer nothing once returns from beyond the boundary are gated out. Detection dropout and
velocity noise are the robustness-study degradations, zero by default. The last 5 scans are kept
for the motion test.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L491"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 491–513 (23 lines)</summary>

```python
def __init__(self, *, dt: float = cfg.UPDATE_RATE,
             gate_dist: float = cfg.TRACK_GATE_DIST,
             max_misses: int = cfg.TRACK_MAX_MISSES,
             dropout_p: float = cfg.DETECTION_DROPOUT_P,
             velocity_noise: float = cfg.TRACK_VELOCITY_NOISE,
             classifier: str = cfg.MOTION_CLASSIFIER,
             measurement: Optional[str] = None,
             rng: Optional[np.random.Generator] = None) -> None:
    if classifier not in ("free_space", "speed"):
        raise ValueError(f"unknown motion classifier {classifier!r}")
    self.measurement = cfg.TRACK_MEASUREMENT if measurement is None else measurement
    if self.measurement not in ("centroid", "hull_fit"):
        raise ValueError(f"unknown track measurement {self.measurement!r}")
    self.dt = float(dt)
    self.gate_dist = float(gate_dist)
    self.max_misses = int(max_misses)
    self.dropout_p = float(dropout_p)
    self.velocity_noise = float(velocity_noise)
    self.classifier = classifier
    self.rng = rng if rng is not None else np.random.default_rng()
    self.tracks: List[Track] = []
    self.dropped_detections = 0
    self._scans: Deque[ScanFrame] = deque(maxlen=cfg.MOTION_WINDOW_STEPS + 1)
```

</details>

<a id="tracking.Tracker.update"></a>

#### `Tracker.update()`

Advance one step with the detections of a scan, given in the world frame.

```python
Tracker.update(detections, dt=None, scan=None) -> List[Track]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `detections` | `Sequence` |  | the detections of the scan: `Cluster`s or bare centroids |
| `dt` | `Optional[float]` | `None` | time since the last scan [s]; None takes the tracker's own |
| `scan` | `Optional[ScanFrame]` | `None` | the scan of this step (`ScanFrame`) |

**Returns** `List[Track]` – the confirmed tracks

**How it works**

One step:

1. apply any detection dropout;
2. **predict** every track over dt (more than one step after a lost frame);
3. **associate** detections with tracks;
4. **update** each matched track with its measurement, recording the hull fit;
5. mark unmatched tracks as missed;
6. for matched tracks, compute the **motion evidence** against their observation of 2 s ago, and
   add the new points to their history;
7. start a new track for every unmatched detection;
8. drop tracks with more than 3 misses, draw each track's velocity noise, and run the speed
   classifier where the free-space one cannot;
9. store this scan, and return the confirmed tracks.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L520"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 520–572 (53 lines)</summary>

```python
def update(self, detections: Sequence, dt: Optional[float] = None, *,
           scan: Optional[ScanFrame] = None) -> List[Track]:
    """Advance one step with the detections of a scan, given in the world frame.

    `detections` are `Cluster`s or bare centroids.  The free-space test needs the returns of
    the clusters and this `scan`; without them the speed classifier is used.
    """
    dt = self.dt if dt is None else float(dt)
    detections = self._apply_dropout(detections)

    for track in self.tracks:
        track.predict(dt)

    matches, unmatched = self._associate(detections)
    matched_ids = {id(t) for t, _ in matches}
    for track, det in matches:
        fit = self._fit(det, track, with_heading=True)
        track.last_fit_centre, track.last_fit_heading_deg = fit if fit is not None else (None, None)
        track.update(self._measure(det, track, fitted=None if fit is None else fit[0]))
    for track in self.tracks:
        if id(track) not in matched_ids:
            track.mark_missed()
            track.last_fit_centre = track.last_fit_heading_deg = None

    use_space = self.classifier == "free_space" and scan is not None
    for track, det in matches:
        points = _points(det)
        if use_space and points is not None:
            track.apply_evidence(self._evidence(track, points, scan))
            track.history.append((scan.serial, points))

    for det in unmatched:
        fresh = Track(_centroid(det), dt=dt)
        if self.measurement == "hull_fit":
            fitted = self._fit(det, None)
            if fitted is not None:
                fresh.fit_offset = fitted - _centroid(det)
                fresh.fit_offset_known = True
                fresh.state[:2] = fitted
        points = _points(det)
        if use_space and points is not None:
            fresh.history.append((scan.serial, points))
        self.tracks.append(fresh)

    self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
    for track in self.tracks:
        track.set_velocity_noise(self._draw_velocity_noise())
        if not use_space:
            track.update_motion_class()

    if scan is not None:
        self._scans.append(scan)
    return self.confirmed_tracks()
```

</details>

<a id="tracking.Tracker._evidence"></a>

#### `Tracker._evidence()`

Compare a detection with the track's oldest observation inside the window.

```python
Tracker._evidence(track, points, scan) -> Optional[MotionEvidence]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `track` | `Track` | the tracked object (`Track`) |
| `points` | `np.ndarray` | the returns of the detection (x, y) [m] |
| `scan` | `ScanFrame` | the scan of this step (`ScanFrame`) |

**Returns** `Optional[MotionEvidence]` – the counts, or None when there is nothing to compare with

**How it works**

The track's oldest stored observation inside the window, paired with that scan, against now.

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L574), lines 574–583</sub>

```python
def _evidence(self, track: Track, points: np.ndarray,
              scan: ScanFrame) -> Optional[MotionEvidence]:
    """Compare a detection with the track's oldest observation inside the window."""
    if not track.history:
        return None
    serial, reference_points = track.history[0]
    reference = next((s for s in self._scans if s.serial == serial), None)
    if reference is None:
        return None
    return motion_evidence(points, scan, reference_points, reference)
```

**`_fit` and `_measure`**

The measurement fed to the filter: the centroid (baseline), or with hull fitting, the centroid plus a
learned offset to the fitted centre, blended 50/50 with each new fit.

<a id="tracking.Tracker._fit"></a>

#### `Tracker._fit()`

A reliable hull fit for a detection, or None.

```python
Tracker._fit(detection, track, with_heading=False)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `detection` |  |  | one detection: a `Cluster` or a bare centroid |
| `track` | `Optional[Track]` |  | the track the detection belongs to, or None for a new one |
| `with_heading` | `bool` | `False` | also return the heading |

**Returns** centre (x, y) [m], or `(centre, heading [deg])` with `with_heading`; None without a reliable fit

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L585"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 585–597 (13 lines)</summary>

```python
def _fit(self, detection, track: Optional[Track], *, with_heading: bool = False):
    """A reliable hull fit for a detection, or None.

    Returns the centre, or `(centre, heading)` with `with_heading`.
    """
    if not isinstance(detection, Cluster) or detection.origin is None \
            or len(detection.points) < int(cfg.TRACK_FIT_MIN_POINTS):
        return None
    prior = None
    if track is not None and track.hits >= 2 and track.speed > float(cfg.TRACK_FIT_PRIOR_SPEED):
        prior = track.course_deg
    return hull_fit_centre(detection.points, detection.origin, prior_axis_deg=prior,
                           return_heading=with_heading)
```

</details>

<a id="tracking.Tracker._measure"></a>

#### `Tracker._measure()`

Position given to the Kalman filter for a matched detection.

```python
Tracker._measure(detection, track, fitted=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `detection` |  |  | one detection: a `Cluster` or a bare centroid |
| `track` | `Track` |  | the tracked object (`Track`) |
| `fitted` | `Optional[np.ndarray]` | `None` | centre of the fitted hull (x, y) [m], or None |

**Returns** `np.ndarray` – position (x, y) [m]

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L599"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 599–614 (16 lines)</summary>

```python
def _measure(self, detection, track: Track, *, fitted: Optional[np.ndarray] = None) -> np.ndarray:
    """Position given to the Kalman filter for a matched detection.

    "centroid": the centroid.  "hull_fit": the centroid plus the track's offset to the fitted
    centre.  The offset is updated gradually, since using each fit directly makes the
    position jump whenever a distant cluster falls back to its centroid.
    """
    centroid = _centroid(detection)
    if self.measurement != "hull_fit":
        return centroid
    if fitted is not None:
        fresh = fitted - centroid
        gain = float(cfg.TRACK_FIT_OFFSET_GAIN) if track.fit_offset_known else 1.0
        track.fit_offset = (1.0 - gain) * track.fit_offset + gain * fresh
        track.fit_offset_known = True
    return centroid + track.fit_offset
```

</details>

**`_apply_dropout`, `_draw_velocity_noise` and `_associate`**

**Greedy nearest-neighbour association:**

1. Compute the distance between every track's predicted position and every detection.
2. Take the pairs in order of increasing distance (`argsort` over the whole matrix), skipping any
   track or detection already used.
3. Stop at the first pair beyond the gate (0.70 m): every later pair is further.

The result is stable and easy to inspect, and at one target it agrees with the optimal assignment.

<a id="tracking.Tracker._apply_dropout"></a>

#### `Tracker._apply_dropout()`

Randomly discard detections (degradation study).

```python
Tracker._apply_dropout(detections)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `detections` | the detections of the scan: `Cluster`s or bare centroids |

**Returns** the detections that remain

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L616), lines 616–623</sub>

```python
def _apply_dropout(self, detections):
    """Randomly discard detections (degradation study)."""
    found_detections = list(detections)
    if self.dropout_p <= 0.0 or not found_detections:
        return found_detections
    keep = self.rng.random(len(found_detections)) >= self.dropout_p
    self.dropped_detections += int(len(found_detections) - int(keep.sum()))
    return [d for d, k in zip(found_detections, keep) if k]
```

<a id="tracking.Tracker._draw_velocity_noise"></a>

#### `Tracker._draw_velocity_noise()`

Draw the velocity error of one track for this step.

```python
Tracker._draw_velocity_noise() -> np.ndarray
```

**Returns** `np.ndarray` – error (x, y) [m/s]; zero when the noise is off

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<sub>Source: [`static_dynamic_obstacles/src/tracking.py`](../asv-lidar/static_dynamic_obstacles/src/tracking.py#L625), lines 625–628</sub>

```python
def _draw_velocity_noise(self) -> np.ndarray:
    if self.velocity_noise <= 0.0:
        return np.zeros(2, dtype=np.float64)
    return self.rng.normal(0.0, self.velocity_noise, size=2)
```

<a id="tracking.Tracker._associate"></a>

#### `Tracker._associate()`

Greedy nearest-neighbour assignment of detections to tracks.

```python
Tracker._associate(detections)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `detections` | the detections of the scan: `Cluster`s or bare centroids |

**Returns** `(matches, unmatched)`: pairs (track, detection), and the detections left over

**Used by** [`Tracker.update`](#tracking.Tracker.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L635"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 635–659 (25 lines)</summary>

```python
def _associate(self, detections):
    """Greedy nearest-neighbour assignment of detections to tracks."""
    found_detections = list(detections)
    if not self.tracks or not found_detections:
        return [], found_detections

    centres = np.array([_centroid(d) for d in found_detections])
    cost = np.array([[float(np.linalg.norm(t.position - (c + t.fit_offset))) for c in centres]
                     for t in self.tracks])
    matches = []
    used_t, used_d = set(), set()

    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for ti, di in order:
        ti, di = int(ti), int(di)
        if ti in used_t or di in used_d:
            continue
        if cost[ti, di] > self.gate_dist:
            break
        matches.append((self.tracks[ti], found_detections[di]))
        used_t.add(ti)
        used_d.add(di)

    unmatched = [d for i, d in enumerate(found_detections) if i not in used_d]
    return matches, unmatched
```

</details>

Confirmed, dynamic (the target branch) and static (left to the sector branch) tracks.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/tracking.py#L661"><code>static_dynamic_obstacles/src/tracking.py</code></a>, lines 661–680 (20 lines)</summary>

```python
    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.confirmed]

    def dynamic_tracks(self) -> List[Track]:
        """Tracks that feed the target branch."""
        return [t for t in self.confirmed_tracks() if t.is_dynamic]

    def static_tracks(self) -> List[Track]:
        """Confirmed tracks that are not moving."""
        return [t for t in self.confirmed_tracks() if not t.is_dynamic]


def _centroid(detection) -> np.ndarray:
    if isinstance(detection, Cluster):
        return np.asarray(detection.centroid, dtype=np.float64)
    return np.asarray(detection, dtype=np.float64)


def _points(detection) -> Optional[np.ndarray]:
    return detection.points if isinstance(detection, Cluster) else None
```

</details>

---

## 3. CPA, ship domain and risk (`cpa_cri.py`)

<a id="cpa_cri.cpa"></a>

### `cpa()`

Distance [m] and time [s] of the closest point of approach.

```python
cpa(p_os, v_os, p_ts, v_ts) -> Tuple[float, float]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `p_os` | own position (x, y) [m] |
| `v_os` | own velocity (x, y) [m/s] |
| `p_ts` | target position (x, y) [m] |
| `v_ts` | target velocity (x, y) [m/s] |

**Returns** `Tuple[float, float]` – `(DCPA [m], TCPA [s])`; TCPA is negative once the CPA has passed

**Example**

```python
>>> cpa(p_os=(0, 0), v_os=(0, 1), p_ts=(3, 10), v_ts=(0, -1))
(3.0, 5.0)
```

**How it works**

With relative position p = p_TS − p_OS and relative velocity v = v_TS − v_OS, and both vessels
holding course and speed:

$$TCPA = -\frac{p\cdot v}{|v|^2},\qquad DCPA = |p + v\,TCPA|$$

A positive TCPA means the closest approach is ahead; a negative one means it has passed and the
range is opening. Without relative motion, the closest approach is now.

**Used by** [`cri`](#cpa_cri.cri), [`env_info.InfoMixin._perception_block`](rl_policy_env.md#env_info.InfoMixin._perception_block), [`scenario.ScenarioGenerator._place_null`](rl_policy_world.md#scenario.ScenarioGenerator._place_null), [`targets.Target._react`](rl_policy_world.md#targets.Target._react), [`context.ContextManager._attach_truth`](#context.ContextManager._attach_truth) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L22"><code>static_dynamic_obstacles/src/cpa_cri.py</code></a>, lines 22–40 (19 lines)</summary>

```python
def cpa(p_os, v_os, p_ts, v_ts) -> Tuple[float, float]:
    """Distance [m] and time [s] of the closest point of approach.

        p = p_TS - p_OS,  v = v_TS - v_OS
        TCPA = -(p . v) / |v|^2
        DCPA = |p + v * TCPA|

    A negative TCPA means that the CPA has passed.  Without relative motion TCPA is 0.
    """
    p = np.asarray(p_ts, dtype=np.float64) - np.asarray(p_os, dtype=np.float64)
    v = np.asarray(v_ts, dtype=np.float64) - np.asarray(v_os, dtype=np.float64)

    v_sq = float(v @ v)
    if v_sq < 1e-12:
        return float(np.linalg.norm(p)), 0.0

    tcpa = float(-(p @ v) / v_sq)
    dcpa = float(np.linalg.norm(p + v * tcpa))
    return dcpa, tcpa
```

</details>

**`relative_bearing_deg` and `heading_intersection_deg`**

- `relative_bearing_deg`: the bearing α of the target from the own ship, relative to its heading,
  in [0°, 360°) (0 ahead, 90 abeam to starboard).
- `heading_intersection_deg`: CT, the target's heading minus the own ship's (180 reciprocal, 0 the
  same course).

<a id="cpa_cri.relative_bearing_deg"></a>

### `relative_bearing_deg()`

Bearing of the target relative to the own heading, in [0, 360); 90 is to starboard.

```python
relative_bearing_deg(p_os, heading_os_deg, p_ts) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |

**Returns** `float` – bearing [deg]

**Example**

```python
>>> relative_bearing_deg((0, 0), 0.0, (5, 0))
90.0
```

**Used by** [`distance_to_domain`](#cpa_cri.distance_to_domain), [`bow_crossing_factor`](#cpa_cri.bow_crossing_factor), [`cri`](#cpa_cri.cri), [`encounter.classify`](#encounter.classify), [`encounter.crossing_side`](#encounter.crossing_side) and 5 more

<sub>Source: [`static_dynamic_obstacles/src/cpa_cri.py`](../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L43), lines 43–47</sub>

```python
def relative_bearing_deg(p_os, heading_os_deg: float, p_ts) -> float:
    """Bearing of the target relative to the own heading, in [0, 360); 90 is to starboard."""
    d = np.asarray(p_ts, dtype=np.float64) - np.asarray(p_os, dtype=np.float64)
    absolute = math.degrees(math.atan2(float(d[0]), float(d[1])))
    return (absolute - float(heading_os_deg)) % 360.0
```

<a id="cpa_cri.heading_intersection_deg"></a>

### `heading_intersection_deg()`

Angle between the headings, in [0, 360); 180 means reciprocal courses.

```python
heading_intersection_deg(heading_os_deg, heading_ts_deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `heading_ts_deg` | `float` | target heading [deg], clockwise from +y |

**Returns** `float` – angle [deg]

**Example**

```python
>>> heading_intersection_deg(350.0, 170.0)
180.0
```

**Used by** [`encounter.classify`](#encounter.classify), [`encounter.crossing_side`](#encounter.crossing_side), [`context.ContextManager._attach_stop_view`](#context.ContextManager._attach_stop_view), [`geometry.cpa_products`](#geometry.cpa_products)

<sub>Source: [`static_dynamic_obstacles/src/cpa_cri.py`](../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L50), lines 50–52</sub>

```python
def heading_intersection_deg(heading_os_deg: float, heading_ts_deg: float) -> float:
    """Angle between the headings, in [0, 360); 180 means reciprocal courses."""
    return (float(heading_ts_deg) - float(heading_os_deg)) % 360.0
```

<a id="cpa_cri.domain_scale"></a>

### `domain_scale()`

Radius of the ship domain at a relative bearing.

```python
domain_scale(
    bearing_deg, fore=cfg.DOMAIN_FORE, aft=cfg.DOMAIN_AFT, lateral=cfg.DOMAIN_LATERAL) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bearing_deg` | `float` |  | relative bearing [deg] |
| `fore` | `float` | `cfg.DOMAIN_FORE` | radius ahead [m] |
| `aft` | `float` | `cfg.DOMAIN_AFT` | radius astern [m] |
| `lateral` | `float` | `cfg.DOMAIN_LATERAL` | radius abeam [m] |

**Returns** `float` – radius [m]

**How it works**

The **ship domain** is two half-ellipses sharing the lateral semi-axis: 3.14 m ahead, 1.57 m astern,
1.25 m abeam. At bearing a, with the ahead and abeam components cos a and sin a, the radius is

$$R(a) = \Bigl[(\cos a / L)^2 + (\sin a / W)^2\Bigr]^{-1/2}$$

with L the fore or aft semi-axis and W the lateral one.

**Used by** [`distance_to_domain`](#cpa_cri.distance_to_domain), [`cri`](#cpa_cri.cri), [`env_info.InfoMixin._true_domain_margin`](rl_policy_env.md#env_info.InfoMixin._true_domain_margin), [`context.ContextManager._build`](#context.ContextManager._build), [`terms.domain_intrusion`](rl_policy_reward.md#terms.domain_intrusion)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L56"><code>static_dynamic_obstacles/src/cpa_cri.py</code></a>, lines 56–70 (15 lines)</summary>

```python
def domain_scale(bearing_deg: float, *, fore: float = cfg.DOMAIN_FORE,
                 aft: float = cfg.DOMAIN_AFT,
                 lateral: float = cfg.DOMAIN_LATERAL) -> float:
    """Radius of the ship domain at a relative bearing.

    Half an ellipse ahead and half an ellipse astern, with a common lateral axis (after Chun et
    al., with smaller radii so that it fits the basin).
    """
    a = math.radians(float(bearing_deg))
    # Body frame: +y is ahead, +x is starboard.
    ahead = math.cos(a)
    abeam = math.sin(a)
    longitudinal = fore if ahead >= 0.0 else aft
    denom = (ahead / longitudinal) ** 2 + (abeam / lateral) ** 2
    return float(1.0 / math.sqrt(denom)) if denom > 1e-12 else float(lateral)
```

</details>

**`distance_to_domain` and `inside_domain`**

The distance from the domain's boundary to the target (0 inside), and whether it is inside.

<a id="cpa_cri.distance_to_domain"></a>

### `distance_to_domain()`

Distance from the edge of the ship domain to the target; 0 inside it.

```python
distance_to_domain(p_os, heading_os_deg, p_ts) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |

**Returns** `float` – distance [m]

**Used by** [`inside_domain`](#cpa_cri.inside_domain), [`cri`](#cpa_cri.cri), [`context.ContextManager._build`](#context.ContextManager._build)

<sub>Source: [`static_dynamic_obstacles/src/cpa_cri.py`](../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L73), lines 73–78</sub>

```python
def distance_to_domain(p_os, heading_os_deg: float, p_ts) -> float:
    """Distance from the edge of the ship domain to the target; 0 inside it."""
    d = float(np.linalg.norm(np.asarray(p_ts, dtype=np.float64)
                             - np.asarray(p_os, dtype=np.float64)))
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    return max(0.0, d - domain_scale(bearing))
```

<a id="cpa_cri.inside_domain"></a>

### `inside_domain()`

True when the target is inside the own ship domain.

```python
inside_domain(p_os, heading_os_deg, p_ts) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |

**Returns** `bool`

**Used by** [`cri`](#cpa_cri.cri)

<sub>Source: [`static_dynamic_obstacles/src/cpa_cri.py`](../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L81), lines 81–82</sub>

```python
def inside_domain(p_os, heading_os_deg: float, p_ts) -> bool:
    return distance_to_domain(p_os, heading_os_deg, p_ts) <= 0.0
```

<a id="cpa_cri.bow_crossing_factor"></a>

### `bow_crossing_factor()`

Higher risk when the own ship lies across the target's bow.

```python
bow_crossing_factor(
    p_os, p_ts, heading_ts_deg, gain=cfg.CRI_BOW_CROSSING_GAIN,
    half_deg=cfg.CRI_BOW_CROSSING_HALF_DEG) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `p_os` |  |  | own position (x, y) [m] |
| `p_ts` |  |  | target position (x, y) [m] |
| `heading_ts_deg` | `float` |  | target heading [deg], clockwise from +y |
| `gain` | `float` | `cfg.CRI_BOW_CROSSING_GAIN` | factor straight ahead of the target |
| `half_deg` | `float` | `cfg.CRI_BOW_CROSSING_HALF_DEG` | angle off the target's bow at which the factor falls to 1 [deg] |

**Returns** `float` – factor from 1 to `gain`

**How it works**

Risk is raised when the own ship lies across the target's bow: ×1.3 dead ahead of it, tapering
linearly to ×1 at 45° off its bow. Crossing ahead is more dangerous than astern at the same
distance.

**Used by** [`cri`](#cpa_cri.cri)

<sub>Source: [`static_dynamic_obstacles/src/cpa_cri.py`](../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L86), lines 86–95</sub>

```python
def bow_crossing_factor(p_os, p_ts, heading_ts_deg: float, *,
                        gain: float = cfg.CRI_BOW_CROSSING_GAIN,
                        half_deg: float = cfg.CRI_BOW_CROSSING_HALF_DEG) -> float:
    """Higher risk when the own ship lies across the target's bow."""
    bearing_os_from_ts = relative_bearing_deg(p_ts, heading_ts_deg, p_os)
    off_bow = abs((bearing_os_from_ts + 180.0) % 360.0 - 180.0)
    if off_bow >= float(half_deg):
        return 1.0
    # Linear taper from `gain` dead ahead to 1.0 at the edge of the arc.
    return float(1.0 + (float(gain) - 1.0) * (1.0 - off_bow / float(half_deg)))
```

<a id="cpa_cri.cri"></a>

### `cri()`

How dangerous the encounter is: the collision risk index, from 0 to 1.

```python
cri(p_os, v_os, heading_os_deg, p_ts, v_ts, heading_ts_deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `v_os` |  | own velocity (x, y) [m/s] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |
| `v_ts` |  | target velocity (x, y) [m/s] |
| `heading_ts_deg` | `float` | target heading [deg], clockwise from +y |

**Returns** `float` – risk from 0 (none) to 1 (inside the ship domain)

**How it works**

The **collision risk index** in [0, 1]:

- 1 if the target is inside the ship domain;
- otherwise the larger of:
  - $CR_{CPA} = e^{-DCPA_{eff}/4}\,e^{-|TCPA|/T}\times$ the bow factor, where $DCPA_{eff}$ is the
    DCPA less the domain radius, and T is 20 s before the closest approach and 6 s after, so the
    risk falls quickly once it has passed;
  - $CR_{ED} = e^{-d/5}$, with d the distance to the domain. This covers vessels on near-parallel
    courses, whose closest approach is far away in time although they are close now, the normal
    case in a channel.

**Used by** [`context.ContextManager._build`](#context.ContextManager._build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/cpa_cri.py#L98"><code>static_dynamic_obstacles/src/cpa_cri.py</code></a>, lines 98–119 (22 lines)</summary>

```python
def cri(p_os, v_os, heading_os_deg: float, p_ts, v_ts, heading_ts_deg: float) -> float:
    """Collision risk index in [0, 1].

    1 inside the ship domain, otherwise the larger of the CPA term and the distance term.  The CPA
    term decays with DCPA and |TCPA|, faster once the CPA has passed.
    """
    if inside_domain(p_os, heading_os_deg, p_ts):
        return 1.0

    dcpa, tcpa = cpa(p_os, v_os, p_ts, v_ts)
    # DCPA is measured to the domain boundary, not to the hull.
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    dcpa_eff = max(0.0, dcpa - domain_scale(bearing))

    tcpa_scale = cfg.CRI_TCPA_SCALE_BEFORE if tcpa >= 0.0 else cfg.CRI_TCPA_SCALE_AFTER
    cr_cpa = math.exp(-dcpa_eff / cfg.CRI_DCPA_SCALE) * math.exp(-abs(tcpa) / tcpa_scale)
    cr_cpa *= bow_crossing_factor(p_os, p_ts, heading_ts_deg)

    distance = distance_to_domain(p_os, heading_os_deg, p_ts)
    cr_ed = math.exp(-distance / cfg.CRI_ED_SCALE)

    return float(min(1.0, max(cr_cpa, cr_ed)))
```

</details>

---

## 4. Encounter classification (`encounter.py`)

### 4.1 Classes and their obligations

| Class | Governing rule | Own-ship obligation |
| --- | --- | --- |
| none | — | follow the path |
| head-on | Rule 14 | alter to starboard, if the width allows |
| crossing | Rules 15, 16, 9(b) | give way, from either side |
| overtaking | Rules 13, 16, 9(e) | keep clear of the vessel being overtaken |
| being overtaken | Rules 13, 17(a)(i) | hold course and speed |

The thresholds follow Waltz & Okhrin (2023), with three changes:

- port and starboard crossings are one class (Rule 9(b));
- the head-on band is widened to ±10°;
- the "being overtaken" class is added.

- The class names, in the frozen one-hot order.
- The crossing side labels, which the reward needs but the observation does not.
- `_in_arc(angle, lo, hi, widen)` tests whether an angle lies on the clockwise arc from lo to hi,
  allowing for the wrap at 360° (350° to 10° contains 355°). `widen` enlarges the arc at both
  ends, for the hysteresis.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/encounter.py#L26"><code>static_dynamic_obstacles/src/encounter.py</code></a>, lines 26–49 (24 lines)</summary>

```python
# Public class names, in the frozen one-hot order used by the observation.
CLASSES = cfg.ENCOUNTER_CLASSES
NONE, HEAD_ON, CROSSING, OVERTAKING, BEING_OVERTAKEN = CLASSES
CLASS_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Geometric sub-distinction, retained for 02 but NOT part of the one-hot.
SIDE_NONE = "none"
SIDE_STARBOARD = "starboard"
SIDE_PORT = "port"


# --- Angle helpers ---------------------------------------------------------------------------
def _wrap360(angle: float) -> float:
    return float(angle) % 360.0


def _in_arc(angle: float, lo: float, hi: float, widen: float = 0.0) -> bool:
    """Is `angle` inside the arc from lo clockwise to hi, grown by `widen` at both ends?"""
    lo = _wrap360(lo - widen)
    hi = _wrap360(hi + widen)
    a = _wrap360(angle)
    if lo <= hi:
        return lo <= a <= hi
    return a >= lo or a <= hi          # the arc crosses 0
```

</details>

### 4.2 The classifier

<a id="encounter.classify"></a>

#### `classify()`

Classify one encounter from its geometry; no state.

```python
classify(
    p_os, heading_os_deg, speed_os, p_ts, heading_ts_deg, speed_ts, widen=0.0, sticky=None) -> str
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `p_os` |  |  | own position (x, y) [m] |
| `heading_os_deg` | `float` |  | own heading [deg], clockwise from +y |
| `speed_os` | `float` |  | own speed [m/s] |
| `p_ts` |  |  | target position (x, y) [m] |
| `heading_ts_deg` | `float` |  | target heading [deg], clockwise from +y |
| `speed_ts` | `float` |  | target speed [m/s] |
| `widen` | `float` | `0.0` | degrees added to the arcs of the class `sticky` |
| `sticky` | `Optional[str]` | `None` | class held so far, or None |

**Returns** `str` – name of the encounter class

**Example**

```python
>>> classify((0, 0), 0.0, 1.0, (0, 10), 180.0, 0.8)
'head_on'
```

**How it works**

With α the bearing of the target from the own ship, β the bearing of the own ship from the target,
and CT the heading difference:

1. **Rule 13 first** (overtaking overrides the crossing rules), when the courses are near-parallel
   (CT within ±67.5° of 0):
   - **overtaking:** the own ship is in the target's stern arc (β in 112.5°–247.5°) and faster by
     more than the margin;
   - **being overtaken:** the target is in the own ship's stern arc (α in 112.5°–247.5°) and faster
     by more than the margin.
2. **Head-on:** the target is within ±10° of the bow and the courses are within ±10° of reciprocal.
3. **Crossing:** the target is on the starboard bow and crossing left to right, or on the port bow
   and crossing right to left.
4. Otherwise **none**.

The `sticky` class has its bands widened by `widen`, so a class already held does not flicker at its
own boundary.

**Used by** `EncounterClassifier.update`, [`scenario.ScenarioGenerator._classify`](rl_policy_world.md#scenario.ScenarioGenerator._classify), [`context.ContextManager._attach_truth`](#context.ContextManager._attach_truth), [`trial_metrics.perception`](field_trial_analysis.md#trial_metrics.perception)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/encounter.py#L53"><code>static_dynamic_obstacles/src/encounter.py</code></a>, lines 53–103 (51 lines)</summary>

```python
def classify(p_os, heading_os_deg: float, speed_os: float,
             p_ts, heading_ts_deg: float, speed_ts: float,
             *, widen: float = 0.0, sticky: Optional[str] = None) -> str:
    """Classify one encounter from its geometry; no state.

    `EncounterClassifier` passes the class it holds as `sticky`, whose angular bands are then
    widened by `widen` degrees.
    """
    alpha = relative_bearing_deg(p_os, heading_os_deg, p_ts)          # OS -> TS
    beta = relative_bearing_deg(p_ts, heading_ts_deg, p_os)           # TS -> OS
    ct = heading_intersection_deg(heading_os_deg, heading_ts_deg)

    def w(name: str) -> float:
        return float(widen) if sticky == name else 0.0

    stern_lo = cfg.BEING_OVERTAKEN_BEARING_MIN_DEG                    # 112.5
    stern_hi = cfg.BEING_OVERTAKEN_BEARING_MAX_DEG                    # 247.5
    ct_half = cfg.OVERTAKING_CT_HALF_DEG                              # 67.5
    margin = cfg.BEING_OVERTAKEN_SPEED_MARGIN
    bearing_half = cfg.HEAD_ON_BEARING_HALF_DEG
    ct_head_half = cfg.HEAD_ON_CT_HALF_DEG

    # --- Rule 13 first -----------------------------------------------------------------------
    # Overtaking (Rule 13) comes first: it overrides the crossing rules.
    near_parallel = _in_arc(ct, 360.0 - ct_half, ct_half,
                            w(OVERTAKING) or w(BEING_OVERTAKEN))

    if near_parallel:
        # OS overtaking TS: the OS lies in the TS's stern arc, and is faster.
        if _in_arc(beta, stern_lo, stern_hi, w(OVERTAKING)) and speed_os > speed_ts + margin:
            return OVERTAKING
        # OS being overtaken: the TS lies in the OS's stern arc, and is faster.
        # This is the class the source table has no room for.
        if _in_arc(alpha, stern_lo, stern_hi, w(BEING_OVERTAKEN)) and speed_ts > speed_os + margin:
            return BEING_OVERTAKEN

    # --- Rule 14, head-on --------------------------------------------------------------------
    if (_in_arc(alpha, 360.0 - bearing_half, bearing_half, w(HEAD_ON))
            and _in_arc(ct, 180.0 - ct_head_half, 180.0 + ct_head_half, w(HEAD_ON))):
        return HEAD_ON

    # --- Rule 15 crossing, collapsed under Rule 9(b) -----------------------------------------
    # Both approach sides return the same class.  The own ship gives way either
    # way, so the observation does not need to distinguish them; 02 gets the
    # side from `crossing_side` when the passing-side term needs it.
    if _crossing_starboard(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING
    if _crossing_port(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING

    return NONE
```

</details>

<a id="encounter._crossing_starboard"></a>

#### `_crossing_starboard()`

Target on the starboard bow, crossing from right to left.

```python
_crossing_starboard(alpha, ct, bearing_half, ct_head_half, widen) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `alpha` | relative bearing of the target [deg] |
| `ct` | heading-crossing angle: target heading less own heading [deg] |
| `bearing_half` | half-width of the head-on arc of the bearing [deg] |
| `ct_head_half` | half-width of the head-on arc of the heading-crossing angle [deg] |
| `widen` | degrees added at both ends of each arc |

**Returns** `bool`

**Used by** [`classify`](#encounter.classify), [`crossing_side`](#encounter.crossing_side)

<sub>Source: [`static_dynamic_obstacles/src/encounter.py`](../asv-lidar/static_dynamic_obstacles/src/encounter.py#L106), lines 106–109</sub>

```python
def _crossing_starboard(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the starboard bow, crossing right to left."""
    return (_in_arc(alpha, bearing_half, cfg.CROSSING_STBD_MAX_DEG, widen)
            and _in_arc(ct, 180.0 + ct_head_half, 292.5, widen))
```

<a id="encounter._crossing_port"></a>

#### `_crossing_port()`

Target on the port bow, crossing from left to right.

```python
_crossing_port(alpha, ct, bearing_half, ct_head_half, widen) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `alpha` | relative bearing of the target [deg] |
| `ct` | heading-crossing angle: target heading less own heading [deg] |
| `bearing_half` | half-width of the head-on arc of the bearing [deg] |
| `ct_head_half` | half-width of the head-on arc of the heading-crossing angle [deg] |
| `widen` | degrees added at both ends of each arc |

**Returns** `bool`

**Used by** [`classify`](#encounter.classify), [`crossing_side`](#encounter.crossing_side)

<sub>Source: [`static_dynamic_obstacles/src/encounter.py`](../asv-lidar/static_dynamic_obstacles/src/encounter.py#L112), lines 112–115</sub>

```python
def _crossing_port(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the port bow, crossing left to right."""
    return (_in_arc(alpha, cfg.CROSSING_PORT_MIN_DEG, 360.0 - bearing_half, widen)
            and _in_arc(ct, cfg.OVERTAKING_CT_HALF_DEG, 180.0 - ct_head_half, widen))
```

<a id="encounter.crossing_side"></a>

#### `crossing_side()`

Side the target crosses from: "starboard", "port" or "none".

```python
crossing_side(p_os, heading_os_deg, p_ts, heading_ts_deg) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |
| `heading_ts_deg` | `float` | target heading [deg], clockwise from +y |

**Returns** `str` – `starboard`, `port` or `none`

**Used by** [`context.ContextManager._build`](#context.ContextManager._build)

<sub>Source: [`static_dynamic_obstacles/src/encounter.py`](../asv-lidar/static_dynamic_obstacles/src/encounter.py#L118), lines 118–129</sub>

```python
def crossing_side(p_os, heading_os_deg: float, p_ts, heading_ts_deg: float) -> str:
    """Side the target crosses from: "starboard", "port" or "none"."""
    alpha = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    ct = heading_intersection_deg(heading_os_deg, heading_ts_deg)
    bearing_half = cfg.HEAD_ON_BEARING_HALF_DEG
    ct_head_half = cfg.HEAD_ON_CT_HALF_DEG

    if _crossing_starboard(alpha, ct, bearing_half, ct_head_half, 0.0):
        return SIDE_STARBOARD
    if _crossing_port(alpha, ct, bearing_half, ct_head_half, 0.0):
        return SIDE_PORT
    return SIDE_NONE
```

<a id="encounter.one_hot"></a>

#### `one_hot()`

Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order.

```python
one_hot(name)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | encounter class |

**Returns** array with a one at the class and zeros elsewhere

**Used by** [`observation.slot_features`](#observation.slot_features)

<sub>Source: [`static_dynamic_obstacles/src/encounter.py`](../asv-lidar/static_dynamic_obstacles/src/encounter.py#L132), lines 132–137</sub>

```python
def one_hot(name: str):
    """Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order."""
    import numpy as np
    vec = np.zeros(cfg.N_ENCOUNTER_CLASSES, dtype=np.float32)
    vec[CLASS_INDEX[name]] = 1.0
    return vec
```

### 4.3 Hysteresis: `EncounterClassifier`

<a id="encounter.EncounterClassifier"></a>

#### `class EncounterClassifier`

Holds the class of each track until another one has persisted.

```python
class EncounterClassifier(
    hold_steps=cfg.ENCOUNTER_HOLD_STEPS, widen_deg=cfg.ENCOUNTER_BEARING_HYSTERESIS_DEG)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `hold_steps` | `int` | `cfg.ENCOUNTER_HOLD_STEPS` | updates that a new class must last before it is adopted |
| `widen_deg` | `float` | `cfg.ENCOUNTER_BEARING_HYSTERESIS_DEG` | degrees added to the arcs of the class that is held |

**Methods**

| Name | Purpose |
| --- | --- |
| `forget` | Drop a lost track's history. |
| `classification_latency` | Steps between the first sight of a target and its first class other than `none`. |
| `update` | Classify with hysteresis and return the class now in force. |

**How it works**

Two mechanisms keep the class stable, with state kept per track:

- **sticky bands:** the class currently held is re-tested with its bands widened by 3°;
- **hold steps:** a different class must persist for 2 consecutive updates (0.8 s) before it is
  adopted.

It also records the **classification latency**: the step at which a track first received a class
other than none.

**Used by** [`context.ContextManager.__init__`](#context.ContextManager.__init__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/encounter.py#L141"><code>static_dynamic_obstacles/src/encounter.py</code></a>, lines 141–216 (76 lines)</summary>

```python
class EncounterClassifier:
    """Holds the class of each track until another one has persisted.

    The bands of the held class are widened by `ENCOUNTER_BEARING_HYSTERESIS_DEG`, and a new class
    must last `ENCOUNTER_HOLD_STEPS` updates before it is adopted.
    """

    def __init__(self, *, hold_steps: int = cfg.ENCOUNTER_HOLD_STEPS,
                 widen_deg: float = cfg.ENCOUNTER_BEARING_HYSTERESIS_DEG) -> None:
        self.hold_steps = int(hold_steps)
        self.widen_deg = float(widen_deg)
        self._held: Dict[int, str] = {}
        self._pending: Dict[int, str] = {}
        self._pending_count: Dict[int, int] = {}
        self._first_seen: Dict[int, int] = {}
        self._steps = 0

    def reset(self) -> None:
        self._held.clear()
        self._pending.clear()
        self._pending_count.clear()
        self._first_seen.clear()
        self._steps = 0

    def forget(self, track_id: int) -> None:
        """Drop a lost track's history."""
        self._held.pop(track_id, None)
        self._pending.pop(track_id, None)
        self._pending_count.pop(track_id, None)
        self._first_seen.pop(track_id, None)

    def held(self, track_id: int) -> str:
        return self._held.get(track_id, NONE)

    def classification_latency(self, track_id: int) -> Optional[int]:
        """Steps between the first sight of a target and its first class other than `none`."""
        return self._first_seen.get(track_id)

    def update(self, track_id: int, p_os, heading_os_deg: float, speed_os: float,
               p_ts, heading_ts_deg: float, speed_ts: float) -> str:
        """Classify with hysteresis and return the class now in force."""
        self._steps += 1
        current = self._held.get(track_id)
        observed = classify(p_os, heading_os_deg, speed_os,
                            p_ts, heading_ts_deg, speed_ts,
                            widen=self.widen_deg if current else 0.0,
                            sticky=current)

        if current is None:
            self._held[track_id] = observed
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            if observed != NONE:
                self._first_seen.setdefault(track_id, 0)
            return observed

        if observed == current:
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            return current

        if self._pending.get(track_id) == observed:
            self._pending_count[track_id] += 1
        else:
            self._pending[track_id] = observed
            self._pending_count[track_id] = 1

        if self._pending_count[track_id] >= self.hold_steps:
            self._held[track_id] = observed
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            if observed != NONE:
                self._first_seen.setdefault(track_id, self._steps)
            return observed

        return current
```

</details>

---

## 5. The COLREGs package (`colregs/`)

The package re-exports the classifier from `encounter.py` (one definition of the bands) and the
context classes.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/__init__.py#L11"><code>static_dynamic_obstacles/src/colregs/__init__.py</code></a>, lines 11–32 (22 lines)</summary>

```python
from encounter import (  # noqa: F401
    BEING_OVERTAKEN,
    CLASSES,
    CROSSING,
    HEAD_ON,
    NONE,
    OVERTAKING,
    EncounterClassifier,
    classify,
    crossing_side,
    one_hot,
)

from colregs.context import (  # noqa: F401
    CLEARING,
    ENGAGED,
    GIVE_WAY_CLASSES,
    IDLE,
    ContextManager,
    EncounterContext,
    compliant_turn_sense,
)
```

</details>

### 5.1 Geometry (`colregs/geometry.py`)

<a id="geometry.d_req"></a>

#### `d_req()`

Required distance between the centres of two vessels abeam [m]: `2 * d_abeam`.

```python
d_req(d_abeam=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `d_abeam` | `float` | `None` | radius of the ship domain abeam [m]; None takes the setting |

**Returns** `float` – distance [m]

**How it works**

The **required separation** of two identical vessels abeam: twice the abeam domain, 2.50 m, centre
to centre.

**Used by** [`context.ContextManager.update`](#context.ContextManager.update), [`lateral_deficit`](#geometry.lateral_deficit)

<sub>Source: [`static_dynamic_obstacles/src/colregs/geometry.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L27), lines 27–30</sub>

```python
def d_req(d_abeam: float = None) -> float:
    """Required distance between the centres of two vessels abeam [m]: `2 * d_abeam`."""
    d = cfg.DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    return 2.0 * d
```

<a id="geometry.body_offset"></a>

#### `body_offset()`

`p_to` in the body frame of a vessel at `p_from`, as (ahead, to starboard).

```python
body_offset(p_from, heading_deg, p_to) -> Tuple[float, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_from` |  | position of the vessel (x, y) [m] |
| `heading_deg` | `float` | heading [deg], clockwise from +y |
| `p_to` |  | position of the other point (x, y) [m] |

**Returns** `Tuple[float, float]` – `(ahead, starboard)` [m]

**Example**

```python
>>> [round(v, 6) for v in body_offset((0, 0), 90.0, (4, -1))]
[4.0, 1.0]
```

**How it works**

A point in a vessel's body frame: ahead = Δx sin ψ + Δy cos ψ, starboard = Δx cos ψ − Δy sin ψ.

**Used by** [`cpa_products`](#geometry.cpa_products)

<sub>Source: [`static_dynamic_obstacles/src/colregs/geometry.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L33), lines 33–40</sub>

```python
def body_offset(p_from, heading_deg: float, p_to) -> Tuple[float, float]:
    """`p_to` in the body frame of a vessel at `p_from`, as (ahead, to starboard)."""
    a = math.radians(float(heading_deg))
    dx = float(p_to[0]) - float(p_from[0])
    dy = float(p_to[1]) - float(p_from[1])
    ahead = dx * math.sin(a) + dy * math.cos(a)
    starboard = dx * math.cos(a) - dy * math.sin(a)
    return ahead, starboard
```

<a id="geometry.cpa_products"></a>

#### `cpa_products()`

DCPA, TCPA and two quantities at the predicted CPA.

```python
cpa_products(p_os, v_os, heading_os_deg, p_ts, v_ts, heading_ts_deg) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `v_os` |  | own velocity (x, y) [m/s] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `p_ts` |  | target position (x, y) [m] |
| `v_ts` |  | target velocity (x, y) [m/s] |
| `heading_ts_deg` | `float` | target heading [deg], clockwise from +y |

**Returns** `dict` – `dcpa` [m], `tcpa` [s], `y_rel_cpa` [m], `beta_cpa`, `alpha`, `ct` [deg] and the present `range` [m]

**How it works**

DCPA and TCPA, plus two quantities evaluated **at the projected closest approach**:

- `y_rel_cpa`: the target's lateral offset from the own ship then, positive to starboard. It says
  which side they will pass on;
- `beta_cpa`: the bearing of the own ship from the target then (near 0 means crossing its bow).

It also returns the present bearing, CT and range.

**Used by** [`context.ContextManager._build`](#context.ContextManager._build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L43"><code>static_dynamic_obstacles/src/colregs/geometry.py</code></a>, lines 43–68 (26 lines)</summary>

```python
def cpa_products(p_os, v_os, heading_os_deg: float,
                 p_ts, v_ts, heading_ts_deg: float) -> dict:
    """DCPA, TCPA and two quantities at the predicted CPA.

    `y_rel_cpa`: lateral position of the target in the own ship's frame, positive to starboard.
    `beta_cpa`: bearing of the own ship from the target; near zero means crossing its bow.
    """
    dcpa, tcpa = cc.cpa(p_os, v_os, p_ts, v_ts)

    p_os = np.asarray(p_os, dtype=np.float64)
    p_ts = np.asarray(p_ts, dtype=np.float64)
    os_at = p_os + np.asarray(v_os, dtype=np.float64) * tcpa
    ts_at = p_ts + np.asarray(v_ts, dtype=np.float64) * tcpa

    _, y_rel_cpa = body_offset(os_at, heading_os_deg, ts_at)
    beta_cpa = cc.relative_bearing_deg(ts_at, heading_ts_deg, os_at)

    return {
        "dcpa": float(dcpa),
        "tcpa": float(tcpa),
        "y_rel_cpa": float(y_rel_cpa),
        "beta_cpa": float(beta_cpa),
        "alpha": cc.relative_bearing_deg(p_os, heading_os_deg, p_ts),
        "ct": cc.heading_intersection_deg(heading_os_deg, heading_ts_deg),
        "range": float(np.linalg.norm(p_ts - p_os)),
    }
```

</details>

<a id="geometry.sigma_bow"></a>

#### `sigma_bow()`

Severity of crossing ahead: 1 dead ahead of the target, falling to 0 at the bow arc.

```python
sigma_bow(beta_cpa_deg, beta_bow_deg=cfg.BETA_BOW_DEG) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `beta_cpa_deg` | `float` |  | bearing of the own ship from the target at the CPA [deg] |
| `beta_bow_deg` | `float` | `cfg.BETA_BOW_DEG` | half-width of the bow arc [deg] |

**Returns** `float` – severity from 0 to 1

**How it works**

The severity of crossing ahead of the target, smooth in the bearing:

$$\sigma_{bow} = \operatorname{clip}\!\left(\frac{\cos\beta_{CPA} - \cos 67.5°}{1 - \cos 67.5°},\ 0,\ 1\right)$$

It is 1 dead ahead of the target and 0 at the edge of its bow arc. A sharp beam test would put a
jump in the reward where crossing geometries cluster.

**Used by** [`terms.v_bow`](rl_policy_reward.md#terms.v_bow)

<sub>Source: [`static_dynamic_obstacles/src/colregs/geometry.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L71), lines 71–81</sub>

```python
def sigma_bow(beta_cpa_deg: float, beta_bow_deg: float = cfg.BETA_BOW_DEG) -> float:
    """Severity of crossing ahead: 1 dead ahead of the target, falling to 0 at the bow arc.

        clip((cos beta_CPA - cos beta_bow) / (1 - cos beta_bow), 0, 1)
    """
    cos_bow = math.cos(math.radians(float(beta_bow_deg)))
    denom = 1.0 - cos_bow
    if denom < 1e-9:
        return 0.0
    value = (math.cos(math.radians(float(beta_cpa_deg))) - cos_bow) / denom
    return float(np.clip(value, 0.0, 1.0))
```

<a id="geometry.channel_room"></a>

#### `channel_room()`

Distance to the channel limits abeam, `(starboard, port)` [m], from the map.

```python
channel_room(
    path, polygon, s_from, s_to, cross_track, samples=_ROOM_SAMPLES) -> Tuple[float, float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` |  |  | the reference path (`ReferencePath`) |
| `polygon` |  |  | corners of the polygon, (x, y) [m] |
| `s_from`, `s_to` | `float` |  | stretch of the path to look at, as distances along it [m] |
| `cross_track` | `float` |  | own lateral offset from the path [m], positive to starboard |
| `samples` | `int` | `_ROOM_SAMPLES` | number of places along the stretch at which the room is measured |

**Returns** `Tuple[float, float]` – `(starboard, port)` [m]

**How it works**

The distance from the own ship's centre to the channel's limits on each side, **minimised over the
passage from now to the closest approach**. Nine stations are sampled along the path, carrying the
present cross-track offset forward, and at each a ray is cast to starboard and to port. A turn that
fits now but not by the closest approach does not count (Rule 8(b)).

**Used by** [`context.ContextManager._attach_admissibility`](#context.ContextManager._attach_admissibility)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L85"><code>static_dynamic_obstacles/src/colregs/geometry.py</code></a>, lines 85–108 (24 lines)</summary>

```python
def channel_room(path, polygon, s_from: float, s_to: float, cross_track: float,
                 *, samples: int = _ROOM_SAMPLES) -> Tuple[float, float]:
    """Distance to the channel limits abeam, `(starboard, port)` [m], from the map.

    The minimum over the stretch from now to the CPA, so that a turn that fits only at its start
    does not count.  The present cross-track offset is kept along the stretch.
    """
    lo, hi = (float(s_from), float(s_to)) if s_to >= s_from else (float(s_to), float(s_from))
    lo = float(np.clip(lo, 0.0, path.length))
    hi = float(np.clip(hi, 0.0, path.length))

    d_stbd, d_port = float("inf"), float("inf")
    for s in np.linspace(lo, hi, max(2, int(samples))):
        frac = s / path.length if path.length > 1e-9 else 0.0
        point, tangent, left = path.frame_at_frac(frac)
        # `left_normal` is to port, so the starboard normal is its negation.
        px = float(point[0]) + float(cross_track) * -float(left[0])
        py = float(point[1]) + float(cross_track) * -float(left[1])
        course = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
        d_stbd = min(d_stbd, float(br.raycast_polygon((px, py), course + 90.0, polygon,
                                                      cfg.BOUNDARY_MAX_RANGE)))
        d_port = min(d_port, float(br.raycast_polygon((px, py), course - 90.0, polygon,
                                                      cfg.BOUNDARY_MAX_RANGE)))
    return d_stbd, d_port
```

</details>

<a id="geometry.obstacle_room"></a>

#### `obstacle_room()`

Distance to static obstacles on each side, `(starboard, port)` [m]; inf where clear.

```python
obstacle_room(path, points, s_from, s_to, cross_track, pad=None) -> Tuple[float, float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` |  |  | the reference path (`ReferencePath`) |
| `points` |  |  | static LiDAR returns (x, y) [m] |
| `s_from`, `s_to` | `float` |  | stretch of the path to look at, as distances along it [m] |
| `cross_track` | `float` |  | own lateral offset from the path [m], positive to starboard |
| `pad` | `float` | `None` | extension of the stretch at both ends [m]; None takes half a hull length |

**Returns** `Tuple[float, float]` – `(starboard, port)` [m]

**How it works**

The same for perceived static obstacles beside the passage (an optional switch, off in the
baseline). Each point is placed on the path by its nearest vertex and lateral offset, and the
nearest points on each side within the passage limit the room.

**Used by** [`context.ContextManager._attach_admissibility`](#context.ContextManager._attach_admissibility)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L111"><code>static_dynamic_obstacles/src/colregs/geometry.py</code></a>, lines 111–141 (31 lines)</summary>

```python
def obstacle_room(path, points, s_from: float, s_to: float, cross_track: float,
                  *, pad: float = None) -> Tuple[float, float]:
    """Distance to static obstacles on each side, `(starboard, port)` [m]; inf where clear.

    `points` are static LiDAR returns in the world frame.  Each is placed on the path (arc length
    and lateral offset); those between `s_from` and `s_to`, extended by half a hull length, limit
    the room on their side, measured from the own ship's lateral position `cross_track`.
    """
    if points is None or len(points) == 0:
        return float("inf"), float("inf")
    pts = np.asarray(points, dtype=np.float64)
    ref = np.asarray(path.points, dtype=np.float64)
    idx = np.argmin(((pts[:, None, :] - ref[None, :, :]) ** 2).sum(axis=-1), axis=1)
    lo, hi = (float(s_from), float(s_to)) if s_to >= s_from else (float(s_to), float(s_from))
    pad = 0.5 * float(cfg.VESSEL_LENGTH) if pad is None else float(pad)
    s_q = np.asarray(path.s, dtype=np.float64)[idx]
    keep = (s_q >= lo - pad) & (s_q <= hi + pad)
    if not np.any(keep):
        return float("inf"), float("inf")
    pts, idx = pts[keep], idx[keep]
    next_idx = np.clip(idx + 1, 0, len(ref) - 1)
    prev_idx = np.clip(idx - 1, 0, len(ref) - 1)
    tan = ref[next_idx] - ref[prev_idx]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    off = pts - ref[idx]
    lateral = -(tan[:, 0] * off[:, 1] - tan[:, 1] * off[:, 0])     # positive to starboard
    d = lateral - float(cross_track)
    stbd = d[d > 0.0]
    port = -d[d < 0.0]
    return (float(stbd.min()) if stbd.size else float("inf"),
            float(port.min()) if port.size else float("inf"))
```

</details>

**`usable_room` and `lateral_deficit`**

The **admissibility predicate**:

$$\Delta y_{req} = \max(0,\ d_{req} - DCPA),\qquad r_{stbd} = d_{bnd,stbd} - B/2 - c_{wall}$$

The starboard turn is admissible when $r_{stbd} \ge \Delta y_{req}$, and likewise to port. A pass
already clear of the required separation needs no alteration at all.

<a id="geometry.usable_room"></a>

#### `usable_room()`

Room usable for an alteration: the beam-on distance less hull and margin.

```python
usable_room(d_bnd, c_wall=None, breadth=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `d_bnd` | `float` |  | distance from the vessel's centre to the limit abeam [m] |
| `c_wall` | `float` | `None` | clearance to keep from the limit [m]; None takes the setting |
| `breadth` | `float` | `None` | breadth of the hull [m]; None takes the vessel's |

**Returns** `float` – room [m]; negative when even the present position is too close

**Used by** [`context.ContextManager._attach_admissibility`](#context.ContextManager._attach_admissibility)

<sub>Source: [`static_dynamic_obstacles/src/colregs/geometry.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L144), lines 144–148</sub>

```python
def usable_room(d_bnd: float, *, c_wall: float = None, breadth: float = None) -> float:
    """Room usable for an alteration: the beam-on distance less hull and margin."""
    c_wall = cfg.HEAD_ON_WALL_CLEARANCE if c_wall is None else float(c_wall)
    b = cfg.BREADTH if breadth is None else float(breadth)
    return float(d_bnd) - 0.5 * b - c_wall
```

<a id="geometry.lateral_deficit"></a>

#### `lateral_deficit()`

`max(0, d_req - DCPA)`: lateral distance still needed; 0 if the pass is already clear.

```python
lateral_deficit(dcpa, d_required=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dcpa` | `float` |  | distance of the closest point of approach [m] |
| `d_required` | `float` | `None` | required distance [m]; None takes `d_req()` |

**Returns** `float` – distance [m]

**Example**

```python
>>> lateral_deficit(dcpa=1.0, d_required=2.5)
1.5
```

**Used by** [`context.ContextManager._attach_admissibility`](#context.ContextManager._attach_admissibility)

<sub>Source: [`static_dynamic_obstacles/src/colregs/geometry.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/geometry.py#L151), lines 151–154</sub>

```python
def lateral_deficit(dcpa: float, d_required: float = None) -> float:
    """`max(0, d_req - DCPA)`: lateral distance still needed; 0 if the pass is already clear."""
    d_required = d_req() if d_required is None else float(d_required)
    return max(0.0, d_required - float(dcpa))
```

### 5.2 The encounter context (`colregs/context.py`)

- The three engagement states: idle, engaged, clearing.
- The give-way classes.
- **The compliant turn sense**, as a lookup table:

| Class | Sense |
| --- | --- |
| head-on | +1 (starboard) |
| crossing from starboard | +1 (pass astern of it) |
| crossing from port | −1 (port, to pass astern of it) |
| overtaking | −1 (pass to port of the target) |
| being overtaken, none | 0 (hold course) |

There is no global rule that "port turns are penalised" anywhere in the code, because overtaking
requires one.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L27"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 27–54 (28 lines)</summary>

```python
# Engagement states
IDLE = "idle"
ENGAGED = "engaged"
CLEARING = "clearing"

# The three classes that carry a give-way obligation.  `being_overtaken` is
# stand-on; `none` is nothing.
GIVE_WAY_CLASSES = (enc.HEAD_ON, enc.CROSSING, enc.OVERTAKING)

# Turn that each class asks for: +1 starboard, -1 port, 0 none.
_TURN_SENSE = {
    enc.HEAD_ON: +1,          # alter to starboard, subject to width
    enc.CROSSING: +1,                    # from starboard; -1 from port: pass astern of the target
    enc.OVERTAKING: -1,       # pass to PORT of the target, then regain starboard
    enc.BEING_OVERTAKEN: 0,   # hold course and speed
    enc.NONE: 0,
}


def compliant_turn_sense(encounter_class: str, crossing_side: str = enc.SIDE_NONE) -> int:
    """+1 starboard, -1 port, 0 no alteration required.

    In a crossing the own ship passes astern of the target, so the turn is towards the side the
    target comes from.
    """
    if encounter_class == enc.CROSSING and crossing_side == enc.SIDE_PORT:
        return -1
    return int(_TURN_SENSE.get(encounter_class, 0))
```

</details>

<a id="context.EncounterContext"></a>

#### `class EncounterContext`

Everything the reward, the observation and the metrics need about one target.

```python
class EncounterContext(
    track_id, cls=enc.NONE, alpha=0.0, ct=0.0, dcpa=float('inf'), tcpa=0.0, cri=0.0,
    y_rel_cpa=0.0, beta_cpa=0.0, rng=float('inf'), speed_ts=0.0, d_domain=float('inf'),
    dcpa_domain=float('inf'), v_rel=0.0, stop_rng=None, stop_alpha=None, stop_ct=None,
    u_own=0.0, state=IDLE, psi_engage=0.0, u_engage=0.0, t_engage=-1, compliant_turn_sense=0,
    a_stbd=True, a_port=True, r_stbd=float('inf'), r_port=float('inf'),
    d_bnd_stbd=float('inf'), d_bnd_port=float('inf'), dy_req=0.0, a_req=0.0,
    admissibility_known=False, r_path=0.0, d_ts_true=float('inf'), dcpa_true=float('inf'),
    cls_true=enc.NONE, crossing_side=enc.SIDE_NONE, rho=0.0, rho_latched=0.0, engaged=False,
    in_extremis=False)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `track_id` | `int` |  | identity of the track |
| `cls` | `str` | `enc.NONE` | encounter class as perceived |
| `alpha` | `float` | `0.0` | relative bearing OS->TS, deg |
| `ct` | `float` | `0.0` | heading intersection angle, deg |
| `dcpa` | `float` | `float('inf')` | distance of the closest point of approach [m] |
| `tcpa` | `float` | `0.0` | time to the closest point of approach [s]; negative once it has passed |
| `cri` | `float` | `0.0` | collision risk index, 0 to 1 |
| `y_rel_cpa` | `float` | `0.0` | +ve = TS to starboard at the CPA |
| `beta_cpa` | `float` | `0.0` | bearing of OS from TS at the CPA, deg |
| `rng` | `float` | `float('inf')` | present range, perceived |
| `speed_ts` | `float` | `0.0` | perceived target speed [m/s] |
| `d_domain` | `float` | `float('inf')` | range from the domain boundary to the TS |
| `dcpa_domain` | `float` | `float('inf')` | DCPA less the domain radius at the bearing |
| `v_rel` | `float` | `0.0` | relative speed magnitude, m/s |
| `stop_rng` | `Optional[float]` | `None` | range from the fitted hull, for the stop test [m]; None uses `rng` |
| `stop_alpha` | `Optional[float]` | `None` | relative bearing from the fitted hull [deg] |
| `stop_ct` | `Optional[float]` | `None` | heading-crossing angle from the fitted hull [deg] |
| `u_own` | `float` | `0.0` | own surge speed when the context was built [m/s] |
| `state` | `str` | `IDLE` | engagement state: `idle`, `engaged` or `clearing` |
| `psi_engage` | `float` | `0.0` | OS heading when the encounter engaged, deg |
| `u_engage` | `float` | `0.0` | OS surge when it engaged, m/s |
| `t_engage` | `int` | `-1` | step index at engagement |
| `compliant_turn_sense` | `int` | `0` | turn that the class asks for: +1 starboard, −1 port, 0 none |
| `a_stbd`, `a_port` | `bool` | `True` | there is room for the turn to this side |
| `r_stbd`, `r_port` | `float` | `float('inf')` | usable room on this side [m] |
| `d_bnd_stbd`, `d_bnd_port` | `float` | `float('inf')` | distance to the channel limit on this side [m] |
| `dy_req` | `float` | `0.0` | lateral distance still needed for a clear pass [m] |
| `a_req` | `float` | `0.0` | the same as a share of the required distance, 0 to 1 |
| `admissibility_known` | `bool` | `False` | the room to turn could be judged from the map |
| `r_path` | `float` | `0.0` | yaw rate required to track the path, rad/s |
| `d_ts_true` | `float` | `float('inf')` | true range to the target [m] |
| `dcpa_true` | `float` | `float('inf')` | true DCPA [m] |
| `cls_true` | `str` | `enc.NONE` | class from the true positions |
| `crossing_side` | `str` | `enc.SIDE_NONE` | side that a crossing target comes from: `starboard`, `port` or `none` |
| `rho` | `float` | `0.0` | proximity gate, [0, 1] |
| `rho_latched` | `float` | `0.0` | largest rho since the start of the encounter |
| `engaged` | `bool` | `False` | the encounter is active |
| `in_extremis` | `bool` | `False` | the pass is too close and only seconds away |

**Methods**

| Name | Purpose |
| --- | --- |
| `turn_admissible` | Is there room for the turn that this class asks for? |
| `misclassified` | True when the perceived class differs from the true one. |
| `dcpa_if_stopped` | Perceived DCPA if the own ship made an emergency stop now, along its braking path. |
| `dcpa_if_slowed` | Perceived DCPA if the policy itself slowed down now, coasting without reverse. |
| `slowdown_clears` | Would the policy's own slowdown let the target pass clear? |
| `stop_clears` | Would an emergency stop let the target pass clear? |

**How it works**

Everything known about one target at one step:

- **perceived:** class, bearing, CT, DCPA, TCPA, risk, the CPA products, range, target speed, the
  domain distances, relative speed, and the own surge;
- **latched at engagement:** the state, the own heading, surge and step at engagement, and the
  compliant turn sense;
- **admissibility, from the map:** which turns fit, the room on each side, the deficit, and the
  share of the required separation still owed (`a_req`);
- **ground truth** (reward and metrics only): true range, true DCPA, true class, crossing side;
- **gates:** ρ (proximity), its peak since engagement, engaged, in extremis.

Derived properties:

- `turn_admissible`: whether the compliant turn fits, read off the sense;
- `gives_way` and `misclassified` (perceived class differs from the true one);
- `dcpa_if_stopped`: the target's closest approach along the own ship's braking path
  (`stopping.dcpa_over_stop`), and `stop_clears`: whether that reaches the 1.76 m clearance;
- `dcpa_if_slowed` and `slowdown_clears`: the same for the policy's own coasting slowdown.

**Used by** [`ContextManager._build`](#context.ContextManager._build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L57"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 57–164 (108 lines)</summary>

```python
@dataclass
class EncounterContext:
    """Everything the reward, the observation and the metrics need about one target."""

    track_id: int

    # --- perceived: feeds the observation AND the COLREGs gating -----------------------------
    cls: str = enc.NONE
    alpha: float = 0.0                 # relative bearing OS->TS, deg
    ct: float = 0.0                    # heading intersection angle, deg
    dcpa: float = float("inf")
    tcpa: float = 0.0
    cri: float = 0.0
    y_rel_cpa: float = 0.0             # +ve = TS to starboard at the CPA
    beta_cpa: float = 0.0              # bearing of OS from TS at the CPA, deg
    rng: float = float("inf")          # present range, perceived
    speed_ts: float = 0.0
    # Perceived, measured to the edge of the ship domain
    d_domain: float = float("inf")     # range from the domain boundary to the TS
    dcpa_domain: float = float("inf")  # DCPA less the domain radius at the bearing
    v_rel: float = 0.0                 # relative speed magnitude, m/s
    # Range, bearing and heading angle from the fitted hull, for the stop test at close range;
    # None means that the track's values are used.
    stop_rng: Optional[float] = None
    stop_alpha: Optional[float] = None
    stop_ct: Optional[float] = None
    # Own surge speed when the context was built: the braking path starts from it.
    u_own: float = 0.0

    # --- latched on engagement ---------------------------------------------------------------
    state: str = IDLE
    psi_engage: float = 0.0            # OS heading when the encounter engaged, deg
    u_engage: float = 0.0              # OS surge when it engaged, m/s
    t_engage: int = -1                 # step index at engagement
    compliant_turn_sense: int = 0

    # --- admissibility: from the map, ground truth -------------------------------------------
    a_stbd: bool = True
    a_port: bool = True
    r_stbd: float = float("inf")
    r_port: float = float("inf")
    d_bnd_stbd: float = float("inf")
    d_bnd_port: float = float("inf")
    dy_req: float = 0.0
    a_req: float = 0.0
    admissibility_known: bool = False

    # --- path reference ----------------------------------------------------------------------
    # Yaw rate that the path asks for
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- ground truth: safety terms and metrics only -----------------------------------------
    d_ts_true: float = float("inf")
    dcpa_true: float = float("inf")
    cls_true: str = enc.NONE
    crossing_side: str = enc.SIDE_NONE

    # --- gates -------------------------------------------------------------------------------
    rho: float = 0.0                   # proximity gate, [0, 1]
    rho_latched: float = 0.0             # largest rho since the start of the encounter
    engaged: bool = False
    in_extremis: bool = False

    @property
    def turn_admissible(self) -> bool:
        """Is there room for the turn that this class asks for?"""
        if self.compliant_turn_sense > 0:
            return bool(self.a_stbd)
        if self.compliant_turn_sense < 0:
            return bool(self.a_port)
        return True

    @property
    def misclassified(self) -> bool:
        """True when the perceived class differs from the true one."""
        return self.cls != self.cls_true

    @property
    def gives_way(self) -> bool:
        return self.cls in GIVE_WAY_CLASSES

    @property
    def dcpa_if_stopped(self) -> float:
        """Perceived DCPA if the own ship made an emergency stop now, along its braking path."""
        import stopping
        use_fit = self.stop_rng is not None
        return stopping.dcpa_over_stop(
            self.stop_rng if use_fit else self.rng,
            self.stop_alpha if use_fit else self.alpha,
            self.stop_ct if use_fit else self.ct,
            self.speed_ts, self.u_own)

    @property
    def dcpa_if_slowed(self) -> float:
        """Perceived DCPA if the policy itself slowed down now, coasting without reverse."""
        import stopping
        return stopping.dcpa_over_stop(self.rng, self.alpha, self.ct,
                                       self.speed_ts, self.u_own, mode="coast")

    @property
    def slowdown_clears(self) -> bool:
        """Would the policy's own slowdown let the target pass clear?"""
        return self.dcpa_if_slowed >= cfg.ESTOP_CLEAR_DCPA_M

    @property
    def stop_clears(self) -> bool:
        """Would an emergency stop let the target pass clear?"""
        return self.dcpa_if_stopped >= cfg.ESTOP_CLEAR_DCPA_M
```

</details>

**`__init__` and `update`**

Builds this step's contexts:

1. Latches of tracks that no longer exist are forgotten.
2. **The class is judged against the path's course, not the momentary heading** (decision A19), so
   the own ship's compliant alteration cannot re-label the encounter.
3. For each track: build the context, attach the admissibility, advance the engagement state, attach
   the gates.

<a id="context.ContextManager.__init__"></a>

#### `ContextManager.__init__()`

Store the thresholds and start without encounters.

```python
ContextManager.__init__(
    hold_steps=cfg.ENCOUNTER_HOLD_STEPS, t_engage=cfg.T_ENGAGE, kappa_eng=cfg.KAPPA_ENG,
    kappa_rel=cfg.KAPPA_REL, n_clear=cfg.N_CLEAR_STEPS, n_switch=cfg.N_SWITCH_STEPS,
    t_extremis=cfg.T_EXTREMIS, admissibility_band=0.15) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `hold_steps` | `int` | `cfg.ENCOUNTER_HOLD_STEPS` | updates that a new class must last before it is adopted |
| `t_engage` | `float` | `cfg.T_ENGAGE` | an encounter starts when the TCPA falls below this [s] |
| `kappa_eng` | `float` | `cfg.KAPPA_ENG` | ... and the DCPA is below this multiple of the required distance |
| `kappa_rel` | `float` | `cfg.KAPPA_REL` | an encounter starts to clear when the DCPA exceeds this multiple of the required distance |
| `n_clear` | `int` | `cfg.N_CLEAR_STEPS` | steps in a row that the target must be past and clear before the encounter ends |
| `n_switch` | `int` | `cfg.N_SWITCH_STEPS` | stored, but not used by the present rules |
| `t_extremis` | `float` | `cfg.T_EXTREMIS` | TCPA below which a pass that is too close counts as *in extremis* [s] |
| `admissibility_band` | `float` | `0.15` | margin by which the room must change before the answer does [m] |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L175"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 175–191 (17 lines)</summary>

```python
def __init__(self, *, hold_steps: int = cfg.ENCOUNTER_HOLD_STEPS,
             t_engage: float = cfg.T_ENGAGE,
             kappa_eng: float = cfg.KAPPA_ENG,
             kappa_rel: float = cfg.KAPPA_REL,
             n_clear: int = cfg.N_CLEAR_STEPS,
             n_switch: int = cfg.N_SWITCH_STEPS,
             t_extremis: float = cfg.T_EXTREMIS,
             admissibility_band: float = 0.15) -> None:
    self.classifier = enc.EncounterClassifier(hold_steps=hold_steps)
    self.t_engage = float(t_engage)
    self.kappa_eng = float(kappa_eng)
    self.kappa_rel = float(kappa_rel)
    self.n_clear = int(n_clear)
    self.n_switch = int(n_switch)
    self.t_extremis = float(t_extremis)
    self.band = float(admissibility_band)
    self.reset()
```

</details>

<a id="context.ContextManager.update"></a>

#### `ContextManager.update()`

Build the encounter context of every dynamic track for this step.

```python
ContextManager.update(
    tracks, p_os, v_os, heading_os_deg, u_os=0.0, r_path=0.0, path=None,
    boundary_polygon=None, s_along=None, cross_track=0.0, true_targets=(), open_water=False,
    advance_clock=True, static_points=None) -> Dict[int, EncounterContext]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `tracks` | `Sequence` |  | the confirmed tracks taken for moving vessels |
| `p_os` |  |  | own position (x, y) [m] |
| `v_os` |  |  | own velocity (x, y) [m/s] |
| `heading_os_deg` | `float` |  | own heading [deg], clockwise from +y |
| `u_os` | `float` | `0.0` | own surge speed [m/s] |
| `r_path` | `float` | `0.0` | yaw rate that the path asks for [rad/s] |
| `path` |  | `None` | the reference path (`ReferencePath`) |
| `boundary_polygon` |  | `None` | corners of the navigable area, (x, y) [m]; None in open water |
| `s_along` | `Optional[float]` | `None` | distance along the path [m] |
| `cross_track` | `float` | `0.0` | own lateral offset from the path [m], positive to starboard |
| `true_targets` | `Sequence` | `()` | the targets' true states |
| `open_water` | `bool` | `False` | there is no channel, so both turns have room |
| `advance_clock` | `bool` | `True` | count this call as a new step |
| `static_points` |  | `None` | static LiDAR returns (x, y) [m], used only when obstacles may limit the room to turn |

**Returns** `Dict[int, EncounterContext]` – the contexts by track id

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L205"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 205–243 (39 lines)</summary>

```python
def update(self, *, tracks: Sequence, p_os, v_os, heading_os_deg: float,
           u_os: float = 0.0, r_path: float = 0.0,
           path=None, boundary_polygon=None,
           s_along: Optional[float] = None, cross_track: float = 0.0,
           true_targets: Sequence = (), open_water: bool = False,
           advance_clock: bool = True, static_points=None) -> Dict[int, EncounterContext]:
    """Build this step's contexts; returns `{track_id: EncounterContext}`.

    `path`, `boundary_polygon` and `s_along` are needed to judge the room to turn.  Without
    them both turns count as possible and `admissibility_known` is False.
    """
    if advance_clock:
        self.step_index += 1
    self.static_points = static_points       # fix 1 (`ADMISSIBILITY_STATIC`)

    speed_os = float(np.linalg.norm(np.asarray(v_os, dtype=np.float64)))
    d_required = geo.d_req()

    live = {t.id for t in tracks}
    for track_id in [track_id for track_id in list(self._latch) + list(self._held_adm)
                     if track_id not in live]:
        self.forget(track_id)

    # Classify against the course of the path, so that the own ship's turn cannot change the class.
    heading_cls = self._path_heading(path, s_along, heading_os_deg)

    contexts: Dict[int, EncounterContext] = {}
    for track in tracks:
        ctx = self._build(track, p_os, v_os, heading_os_deg, speed_os,
                          u_os, r_path, true_targets, d_required,
                          heading_cls_deg=heading_cls)
        self._attach_admissibility(ctx, path, boundary_polygon, s_along,
                                   cross_track, u_os, open_water, d_required)
        self._advance_state(ctx, heading_os_deg, u_os, d_required)
        self._attach_gates(ctx, d_required)
        contexts[track.id] = ctx

    self.contexts = contexts
    return contexts
```

</details>

**`attach_truth`, `_path_heading` and `_build`**

Classifies (with hysteresis) against the path course, computes the CPA products from the real
heading and velocities, and fills the perceived fields: risk, domain distances, relative speed and
crossing side.

<a id="context.ContextManager.attach_truth"></a>

#### `ContextManager.attach_truth()`

Add the true geometry when perception and physical state differ.

```python
ContextManager.attach_truth(
    tracks, p_os, v_os, heading_os_deg, true_targets, path=None, s_along=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `tracks` | `Sequence` |  | the confirmed tracks taken for moving vessels |
| `p_os` |  |  | own position (x, y) [m] |
| `v_os` |  |  | own velocity (x, y) [m/s] |
| `heading_os_deg` | `float` |  | own heading [deg], clockwise from +y |
| `true_targets` | `Sequence` |  | the targets' true states |
| `path` |  | `None` | the reference path (`ReferencePath`) |
| `s_along` | `Optional[float]` | `None` | distance along the path [m] |

**Used by** [`env.ASVLidarEnv._build_observation`](rl_policy_env.md#env.ASVLidarEnv._build_observation)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L245"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 245–262 (18 lines)</summary>

```python
def attach_truth(self, *, tracks: Sequence, p_os, v_os,
                 heading_os_deg: float, true_targets: Sequence,
                 path=None, s_along: Optional[float] = None) -> None:
    """Add the true geometry when perception and physical state differ.

    Call after `update(..., true_targets=())`.  Tracks are paired by perceived position; the
    `*_true` fields use the physical states.  The perceived fields do not change.
    """
    speed_os = float(np.linalg.norm(np.asarray(v_os, dtype=np.float64)))
    heading_cls = self._path_heading(path, s_along, heading_os_deg)
    for track in tracks:
        ctx = self.contexts.get(track.id)
        if ctx is None:
            continue
        ctx.d_ts_true = ctx.dcpa_true = float("inf")
        ctx.cls_true = enc.NONE
        self._attach_truth(ctx, track.position, p_os, v_os, heading_cls,
                           speed_os, true_targets)
```

</details>

<a id="context.ContextManager._path_heading"></a>

#### `ContextManager._path_heading()`

Course of the path at the own ship [deg]; the own heading where there is no path.

```python
ContextManager._path_heading(path, s_along, heading_os_deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` |  | the reference path (`ReferencePath`) |
| `s_along` |  | distance along the path [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |

**Returns** `float`

**Used by** [`ContextManager.update`](#context.ContextManager.update), [`ContextManager.attach_truth`](#context.ContextManager.attach_truth)

<sub>Source: [`static_dynamic_obstacles/src/colregs/context.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L264), lines 264–271</sub>

```python
@staticmethod
def _path_heading(path, s_along, heading_os_deg: float) -> float:
    """Course of the path at the own ship [deg]; the own heading where there is no path."""
    if path is None or s_along is None:
        return float(heading_os_deg)
    idx = int(np.clip(np.searchsorted(path.s, float(s_along)), 0, len(path.points) - 1))
    tangent = path.tangent(idx)
    return float(np.degrees(np.arctan2(float(tangent[0]), float(tangent[1]))) % 360.0)
```

<a id="context.ContextManager._build"></a>

#### `ContextManager._build()`

Build the context of one track from its perceived motion.

```python
ContextManager._build(
    track, p_os, v_os, heading_os_deg, speed_os, u_os, r_path, true_targets, d_required,
    heading_cls_deg=None) -> EncounterContext
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `track` |  |  | the tracked object (`Track`) |
| `p_os` |  |  | own position (x, y) [m] |
| `v_os` |  |  | own velocity (x, y) [m/s] |
| `heading_os_deg` |  |  | own heading [deg], clockwise from +y |
| `speed_os` |  |  | own speed [m/s] |
| `u_os` |  |  | own surge speed [m/s] |
| `r_path` |  |  | yaw rate that the path asks for [rad/s] |
| `true_targets` |  |  | the targets' true states |
| `d_required` |  |  | required distance between the vessels' centres [m] |
| `heading_cls_deg` | `Optional[float]` | `None` | heading used for the class [deg]: the course of the path; None takes the own heading |

**Returns** `EncounterContext` – the context, before the room to turn and the engagement state are added

**Used by** [`ContextManager.update`](#context.ContextManager.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L273"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 273–311 (39 lines)</summary>

```python
def _build(self, track, p_os, v_os, heading_os_deg, speed_os, u_os,
           r_path, true_targets, d_required,
           heading_cls_deg: Optional[float] = None) -> EncounterContext:
    p_ts = track.position
    v_ts = track.velocity
    heading_ts = track.course_deg
    # Class and side use the course of the path, the CPA the actual heading and velocity.
    heading_cls = float(heading_os_deg if heading_cls_deg is None else heading_cls_deg)

    cls = self.classifier.update(track.id, p_os, heading_cls, speed_os,
                                 p_ts, heading_ts, track.speed)
    products = geo.cpa_products(p_os, v_os, heading_os_deg,
                                p_ts, v_ts, heading_ts)

    ctx = EncounterContext(
        track_id=track.id,
        cls=cls,
        alpha=products["alpha"],
        ct=products["ct"],
        dcpa=products["dcpa"],
        tcpa=products["tcpa"],
        cri=cc.cri(p_os, v_os, heading_os_deg, p_ts, v_ts, heading_ts),
        y_rel_cpa=products["y_rel_cpa"],
        beta_cpa=products["beta_cpa"],
        rng=products["range"],
        speed_ts=float(track.speed),
        u_own=float(u_os),
        r_path=float(r_path),
        crossing_side=enc.crossing_side(p_os, heading_cls, p_ts, heading_ts),
        d_domain=cc.distance_to_domain(p_os, heading_os_deg, p_ts),
        dcpa_domain=max(0.0, products["dcpa"]
                        - cc.domain_scale(products["alpha"])),
        v_rel=float(np.linalg.norm(np.asarray(v_ts, dtype=np.float64)
                                   - np.asarray(v_os, dtype=np.float64))),
    )
    self._attach_stop_view(ctx, track, p_os, heading_os_deg)
    self._attach_truth(ctx, p_ts, p_os, v_os, heading_cls, speed_os,
                       true_targets)
    return ctx
```

</details>

**`_attach_stop_view` and `_attach_truth`**

Pairs the track with the **nearest** true target within one hull length. Pairing by list position
would quietly turn a phantom track into the real target. An unpaired track keeps infinite true
values, so a safety term reading them adds nothing.

<a id="context.ContextManager._attach_stop_view"></a>

#### `ContextManager._attach_stop_view()`

Add the geometry from the fitted hull, which only the stop test reads.

```python
ContextManager._attach_stop_view(ctx, track, p_os, heading_os_deg) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `track` |  | the tracked object (`Track`) |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |

**Used by** [`ContextManager._build`](#context.ContextManager._build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L313"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 313–327 (15 lines)</summary>

```python
@staticmethod
def _attach_stop_view(ctx, track, p_os, heading_os_deg: float) -> None:
    """Add the geometry from the fitted hull, which only the stop test reads."""
    centre = getattr(track, "last_fit_centre", None)
    if not cfg.STOP_TEST_USES_HULL_FIT or centre is None:
        return
    rng = float(np.linalg.norm(np.asarray(centre, dtype=np.float64)
                               - np.asarray(p_os, dtype=np.float64)))
    if rng > float(cfg.STOP_TEST_FIT_RANGE_M):
        return
    ctx.stop_rng = rng
    ctx.stop_alpha = cc.relative_bearing_deg(p_os, heading_os_deg, centre)
    fit_heading = getattr(track, "last_fit_heading_deg", None)
    ctx.stop_ct = (cc.heading_intersection_deg(heading_os_deg, fit_heading)
                   if fit_heading is not None else ctx.ct)
```

</details>

<a id="context.ContextManager._attach_truth"></a>

#### `ContextManager._attach_truth()`

Pair the track with the nearest true target.

```python
ContextManager._attach_truth(
    ctx, p_ts, p_os, v_os, heading_os_deg, speed_os, true_targets) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |
| `p_ts` | target position (x, y) [m] |
| `p_os` | own position (x, y) [m] |
| `v_os` | own velocity (x, y) [m/s] |
| `heading_os_deg` | own heading [deg], clockwise from +y |
| `speed_os` | own speed [m/s] |
| `true_targets` | the targets' true states |

**Used by** [`ContextManager.attach_truth`](#context.ContextManager.attach_truth), [`ContextManager._build`](#context.ContextManager._build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L329"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 329–353 (25 lines)</summary>

```python
def _attach_truth(self, ctx, p_ts, p_os, v_os, heading_os_deg, speed_os,
                  true_targets) -> None:
    """Pair the track with the nearest true target.

    Paired by distance, so that a panel mistaken for a vessel is not matched to a real target.
    An unpaired track keeps infinite distances and adds nothing to the safety terms.
    """
    if not true_targets:
        return

    px, py = float(p_ts[0]), float(p_ts[1])
    best, best_gap = None, float("inf")
    for target in true_targets:
        gap = float(np.hypot(float(target.x) - px, float(target.y) - py))
        if gap < best_gap:
            best, best_gap = target, gap
    if best is None or best_gap > cfg.TARGET_MATCH_RADIUS:
        return

    p_true = (float(best.x), float(best.y))
    ctx.d_ts_true = float(np.hypot(p_true[0] - float(p_os[0]),
                                   p_true[1] - float(p_os[1])))
    ctx.dcpa_true = float(cc.cpa(p_os, v_os, p_true, best.velocity)[0])
    ctx.cls_true = enc.classify(p_os, heading_os_deg, speed_os,
                                p_true, best.heading_deg, best.speed)
```

</details>

<a id="context.ContextManager._attach_admissibility"></a>

#### `ContextManager._attach_admissibility()`

Work out the lateral distance still needed and whether each side has the room for it.

```python
ContextManager._attach_admissibility(
    ctx, path, polygon, s_along, cross_track, u_os, open_water, d_required) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |
| `path` | the reference path (`ReferencePath`) |
| `polygon` | corners of the polygon, (x, y) [m] |
| `s_along` | distance along the path [m] |
| `cross_track` | own lateral offset from the path [m], positive to starboard |
| `u_os` | own surge speed [m/s] |
| `open_water` | there is no channel, so both turns have room |
| `d_required` | required distance between the vessels' centres [m] |

**How it works**

1. The deficit $\Delta y_{req}$, and $a_{req} = \Delta y_{req}/d_{req}$.
2. Without a boundary (open water), both turns are admissible.
3. Otherwise: the passage runs from here over TCPA × surge; the channel room is minimised over it
   (and the obstacle room, if switched on); and each side's usable room is compared with the
   deficit, through the hysteresis below.

**Used by** [`ContextManager.update`](#context.ContextManager.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L355"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 355–384 (30 lines)</summary>

```python
def _attach_admissibility(self, ctx, path, polygon, s_along, cross_track,
                          u_os, open_water, d_required) -> None:
    ctx.dy_req = geo.lateral_deficit(ctx.dcpa, d_required)
    ctx.a_req = float(np.clip(ctx.dy_req / d_required, 0.0, 1.0))

    if open_water or path is None or polygon is None or s_along is None:
        # Without a boundary there is room on both sides.
        ctx.a_stbd = ctx.a_port = True
        ctx.r_stbd = ctx.r_port = float("inf")
        ctx.d_bnd_stbd = ctx.d_bnd_port = float("inf")
        ctx.admissibility_known = bool(open_water)
        return

    # Smallest room between here and the CPA; once that is past, the room here.
    run = max(0.0, float(ctx.tcpa)) * max(float(u_os), 0.0)
    d_stbd, d_port = geo.channel_room(path, polygon, float(s_along),
                                      float(s_along) + run, float(cross_track))
    ctx.d_bnd_stbd, ctx.d_bnd_port = d_stbd, d_port
    ctx.r_stbd = geo.usable_room(d_stbd)
    ctx.r_port = geo.usable_room(d_port)
    # Optionally, static obstacles also limit the room to turn.
    if getattr(cfg, "ADMISSIBILITY_STATIC", False) and getattr(self, "static_points", None) is not None:
        o_stbd, o_port = geo.obstacle_room(path, self.static_points, float(s_along),
                                           float(s_along) + run, float(cross_track))
        ctx.d_obs_stbd, ctx.d_obs_port = o_stbd, o_port
        ctx.r_stbd = min(ctx.r_stbd, geo.usable_room(o_stbd))
        ctx.r_port = min(ctx.r_port, geo.usable_room(o_port))
    ctx.a_stbd = self._hysteretic(ctx.track_id, "stbd", ctx.r_stbd - ctx.dy_req)
    ctx.a_port = self._hysteretic(ctx.track_id, "port", ctx.r_port - ctx.dy_req)
    ctx.admissibility_known = True
```

</details>

<a id="context.ContextManager._hysteretic"></a>

#### `ContextManager._hysteretic()`

Change the answer only when the margin leaves a +/-`band` metre zone.

```python
ContextManager._hysteretic(track_id, side, margin) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `track_id` | `int` | identity of the track |
| `side` | `str` | `stbd` or `port` |
| `margin` | `float` | room less the distance needed [m] |

**Returns** `bool` – True when the turn has room

**How it works**

A ±0.15 m dead band on the margin (room − deficit): admissible above +0.15 m, inadmissible below
−0.15 m, unchanged in between. Without it, a vessel exactly at the width where a turn just fits
would flip the answer every step.

**Used by** [`ContextManager._attach_admissibility`](#context.ContextManager._attach_admissibility)

<sub>Source: [`static_dynamic_obstacles/src/colregs/context.py`](../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L386), lines 386–397</sub>

```python
def _hysteretic(self, track_id: int, side: str, margin: float) -> bool:
    """Change the answer only when the margin leaves a +/-`band` metre zone."""
    held = self._held_adm.setdefault(track_id, {})
    current = held.get(side)
    if margin >= self.band:
        current = True
    elif margin <= -self.band:
        current = False
    elif current is None:
        current = margin >= 0.0
    held[side] = current
    return bool(current)
```

<a id="context.ContextManager._advance_state"></a>

#### `ContextManager._advance_state()`

Move the encounter between `idle`, `engaged` and `clearing`.

```python
ContextManager._advance_state(ctx, heading_os_deg, u_os, d_required) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |
| `heading_os_deg` | own heading [deg], clockwise from +y |
| `u_os` | own surge speed [m/s] |
| `d_required` | required distance between the vessels' centres [m] |

**How it works**

**The engagement state machine:**

```text
 IDLE ──(class not none, 0 < TCPA ≤ 25 s, DCPA < 1.5 d_req)──▶ ENGAGED
 ENGAGED ──(TCPA < 0 or DCPA > 2.5 d_req)──▶ CLEARING
 CLEARING ──(risk returns)──▶ ENGAGED  (the original latch restored)
 CLEARING ──(passed, range > d_req, held 3 s)──▶ IDLE
```

At engagement, the class, crossing side, turn sense, heading, surge and step are **latched**, and
they stand until the encounter clears (decision A20). The encounter is decided when risk of
collision first develops; re-deciding it from close-range angles let tracker noise turn a head-on
into a crossing and flip the turn sense. While latched, the context reports the latched values.

**Used by** [`ContextManager.update`](#context.ContextManager.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L399"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 399–449 (51 lines)</summary>

```python
def _advance_state(self, ctx, heading_os_deg, u_os, d_required) -> None:
    latch = self._latch.get(ctx.track_id)
    state = latch["state"] if latch else IDLE

    if state == IDLE:
        if (ctx.cls != enc.NONE and 0.0 < ctx.tcpa <= self.t_engage
                and ctx.dcpa < self.kappa_eng * d_required):
            latch = self._engage(ctx, heading_os_deg, u_os)

    elif state == ENGAGED:
        # `TCPA < 0` is exactly "range opening": TCPA is
        # `-(p . v)/|v|^2`, so a negative value and a positive range rate
        # are the same statement about the same two vectors.
        if ctx.tcpa < 0.0 or ctx.dcpa > self.kappa_rel * d_required:
            latch["state"] = CLEARING
            latch["clear_steps"] = 0
    # The class, side and turn at the start of an encounter hold until it is over: near the target,
    # bearing and course errors would otherwise change the class.
    elif state == CLEARING:
        # The encounter ends only after the geometry has stayed safe.  If risk returns, the original
        # encounter continues.
        remains_clear = (ctx.tcpa < 0.0
                         or ctx.dcpa > self.kappa_rel * d_required)
        if not remains_clear:
            latch["state"] = ENGAGED
            latch["clear_steps"] = 0
        else:
            # A predicted safe DCPA is not yet a completed passage.  Keep
            # the original obligation available while closing; release
            # only after continuously opening outside required separation.
            passed_clear = ctx.tcpa < 0.0 and ctx.rng > d_required
            latch["clear_steps"] = (latch.get("clear_steps", 0) + 1
                                    if passed_clear else 0)
            if passed_clear and latch["clear_steps"] >= self.n_clear:
                self._latch.pop(ctx.track_id, None)
                latch = None

    if latch is not None:
        self._latch[ctx.track_id] = latch
        ctx.state = latch["state"]
        ctx.cls = latch["cls"]
        ctx.crossing_side = latch.get("crossing_side", ctx.crossing_side)
        ctx.psi_engage = latch["psi_engage"]
        ctx.u_engage = latch["u_engage"]
        ctx.t_engage = latch["t_engage"]
        ctx.compliant_turn_sense = latch["turn_sense"]
    else:
        ctx.state = IDLE
        ctx.compliant_turn_sense = compliant_turn_sense(ctx.cls, ctx.crossing_side)

    ctx.engaged = ctx.state == ENGAGED
```

</details>

**`_engage` and `_attach_gates`**

- **ρ**, the proximity gate every COLREGs severity is multiplied by:
  $\rho = \operatorname{clip}(1 - DCPA/(1.5\,d_{req}),\ 0,\ 1)$.
- Its **peak since engagement**, so a manoeuvre that opens the DCPA cannot lower the weight of its
  own violation.
- **In extremis:** DCPA below $d_{req}$ and the closest approach under 5 s away.

<a id="context.ContextManager._engage"></a>

#### `ContextManager._engage()`

Start an encounter: record the class, side, heading and speed at this moment.

```python
ContextManager._engage(ctx, heading_os_deg, u_os) -> dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |
| `heading_os_deg` | own heading [deg], clockwise from +y |
| `u_os` | own surge speed [m/s] |

**Returns** `dict` – the record that is held until the encounter ends

**Used by** [`ContextManager._advance_state`](#context.ContextManager._advance_state)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L451"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 451–464 (14 lines)</summary>

```python
def _engage(self, ctx, heading_os_deg, u_os) -> dict:
    latch = {
        "state": ENGAGED,
        "cls": ctx.cls,
        "psi_engage": float(heading_os_deg),
        "u_engage": float(u_os),
        "t_engage": int(self.step_index),
        "turn_sense": compliant_turn_sense(ctx.cls, ctx.crossing_side),
        "crossing_side": ctx.crossing_side,
        "switch_steps": 0,
        "clear_steps": 0,
    }
    self._latch[ctx.track_id] = latch
    return latch
```

</details>

<a id="context.ContextManager._attach_gates"></a>

#### `ContextManager._attach_gates()`

Add the proximity gate and the *in extremis* flag.

```python
ContextManager._attach_gates(ctx, d_required) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |
| `d_required` | required distance between the vessels' centres [m] |

**Used by** [`ContextManager.update`](#context.ContextManager.update)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/colregs/context.py#L466"><code>static_dynamic_obstacles/src/colregs/context.py</code></a>, lines 466–479 (14 lines)</summary>

```python
def _attach_gates(self, ctx, d_required) -> None:
    # `rho_t` -- the proximity gate every COLREGs severity multiplies by.
    # At a compliant pass (DCPA = d_req) it reads 0.33, but every severity
    # is zero there, so nothing accrues at the geometry the agent is being
    # asked to produce.
    ctx.rho = float(np.clip(1.0 - ctx.dcpa / (self.kappa_eng * d_required), 0.0, 1.0))
    # Keep the peak risk, so that a manoeuvre cannot lower the weight of its own violation.
    latch = self._latch.get(ctx.track_id) if ctx.engaged else None
    if latch is not None:
        latch["rho_max"] = max(float(latch.get("rho_max", 0.0)), ctx.rho)
        ctx.rho_latched = latch["rho_max"]
    else:
        ctx.rho_latched = ctx.rho
    ctx.in_extremis = bool(ctx.dcpa < d_required and 0.0 <= ctx.tcpa < self.t_extremis)
```

</details>

---

## 6. The observation (`observation.py`)

### 6.1 Layout

| Branch | Contents | Size |
| --- | --- | --- |
| `lidar` | pooled sector closeness of every gated return: panels and the target hull alike | 27 |
| `boundary` | the 7 virtual boundary rays, as closeness | 7 |
| `ego` | surge u, sway v, yaw rate r | 3 |
| `path` | cross-track error, course error, look-ahead course error | 3 |
| `target` | 15 target features + a presence bit | 16 |
| `context` | 12 encounter-memory features + the previous executed action (2) | 14 |
| **total** | | **70** |

The order of every element is frozen. Every checkpoint depends on it.

The target slot's 16 features and the 12 context features, by name:

| # | Target feature | Value |
| --- | --- | --- |
| 0 | distance to domain | clip(d / 16 m, 0, 1) |
| 1, 2 | bearing sin, cos | of α |
| 3, 4 | CT sin, cos | of CT |
| 5 | target speed | / (2 U_REF) |
| 6 | relative speed | / (2 U_REF) |
| 7 | DCPA | in domain radii, clipped at 12.8, scaled to [0, 1] |
| 8 | TCPA | clipped to ±40 s, scaled to [−1, 1] |
| 9 | risk index | [0, 1] |
| 10–14 | class one-hot | none, head-on, crossing, overtaking, being overtaken |
| 15 | presence | 1 if the slot holds a target |

| # | Context feature | Value |
| --- | --- | --- |
| 0, 1 | engaged, clearing | 0/1 |
| 2 | compliant turn sense | −1, 0, +1 |
| 3 | heading change since engagement | / 180° |
| 4 | speed change since engagement | / (2 U_REF) |
| 5 | compliant turn admissible | 0/1 |
| 6 | slowdown clears | 0/1 |
| 7 | admissibility known | 0/1 |
| 8 | action required (`a_req`) | [0, 1] |
| 9 | proximity gate ρ | [0, 1] |
| 10 | in extremis | 0/1 |
| 11 | engagement age | / 25 s |

Angles enter as sine and cosine, so the jump between +180° and −180° is not a discontinuity the
network must learn around. The **presence bit** is essential: zero is a legitimate bearing and
relative speed, so an empty slot of zeros would read as a target on top of the vessel.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L30"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 30–62 (33 lines)</summary>

```python
# Per-slot feature layout.  Documented in OBSERVATION_SPEC.md; this tuple is the
# machine-readable copy and the two must agree.
SLOT_FEATURE_NAMES = (
    "distance_to_domain",        # 0
    "bearing_sin",               # 1
    "bearing_cos",               # 2
    "ct_sin",                    # 3
    "ct_cos",                    # 4
    "target_speed",              # 5
    "relative_speed",            # 6
    "dcpa",                      # 7
    "tcpa",                      # 8
    "cri",                       # 9
    "class_none",                # 10
    "class_head_on",             # 11
    "class_crossing",            # 12
    "class_overtaking",          # 13
    "class_being_overtaken",     # 14
    "presence",                  # 15
)
assert len(SLOT_FEATURE_NAMES) == cfg.TARGET_FEATURES
PRESENCE_INDEX = SLOT_FEATURE_NAMES.index("presence")
CLASS_SLICE = slice(10, 15)
OBSERVATION_SCHEMA_VERSION = 3
CONTEXT_FEATURE_NAMES = (
    "engaged", "clearing", "compliant_turn_sense", "heading_change",
    "speed_change", "turn_admissible", "slowdown_clears",
    "admissibility_known", "action_required", "proximity_gate",
    "in_extremis", "engagement_age",
)
CONTEXT_FEATURES = len(CONTEXT_FEATURE_NAMES)
PREVIOUS_ACTION_FEATURES = 2
NORMALISED_CONTEXT_INDICES = (3, 4, 11)
```

</details>

`observation_space` declares each branch's shape and limits for Gymnasium: [0, 1] for the lidar and
boundary branches, [−1, 1] for the others. The total is 70 at one slot.

<a id="observation.branch_feature_names"></a>

#### `branch_feature_names()`

Human names for one branch's dimensions, for the panel's drill-down.

```python
branch_feature_names(branch, n_slots=cfg.N_MAX_TARGETS) -> tuple
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `branch` | `str` |  | name of the observation branch |
| `n_slots` | `int` | `cfg.N_MAX_TARGETS` | number of targets that the observation has room for |

**Returns** `tuple` – one name per value

**Used by** [`env_info.InfoMixin._obs_health_rows`](rl_policy_env.md#env_info.InfoMixin._obs_health_rows)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L74"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 74–90 (17 lines)</summary>

```python
def branch_feature_names(branch: str, n_slots: int = cfg.N_MAX_TARGETS) -> tuple:
    """Human names for one branch's dimensions, for the panel's drill-down."""
    if branch == "lidar":
        return tuple(f"sector{i}" for i in range(cfg.LIDAR_SECTORS))
    if branch == "boundary":
        return tuple(f"bnd{b:+.0f}" for b in cfg.BOUNDARY_BEARINGS_DEG)
    if branch == "ego":
        return ("u", "v", "r")
    if branch == "path":
        return ("e_y", "chi", "chi_LA")
    if branch == "target":
        return tuple(f"{name}" for _ in range(n_slots)
                     for name in SLOT_FEATURE_NAMES)
    if branch == "context":
        return (tuple(name for _ in range(n_slots) for name in CONTEXT_FEATURE_NAMES)
                + ("previous_rudder", "previous_throttle"))
    return ()
```

</details>

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L92"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 92–111 (20 lines)</summary>

```python
TARGET_DIM = cfg.N_MAX_TARGETS * cfg.TARGET_FEATURES
CONTEXT_DIM = cfg.N_MAX_TARGETS * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES
OBS_DIM = cfg.LIDAR_SECTORS + cfg.BOUNDARY_RAYS + 3 + 3 + TARGET_DIM + CONTEXT_DIM


def observation_space(n_slots: int = cfg.N_MAX_TARGETS) -> DictSpace:
    """Revision-3 space, with target and context widths derived from slots."""
    n_slots = int(n_slots)
    if n_slots < 1:
        raise ValueError("n_slots must be at least 1")
    return DictSpace({
        "lidar": Box(0.0, 1.0, shape=(cfg.LIDAR_SECTORS,), dtype=np.float32),
        "boundary": Box(0.0, 1.0, shape=(cfg.BOUNDARY_RAYS,), dtype=np.float32),
        "ego": Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        "path": Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        "target": Box(-1.0, 1.0, shape=(n_slots * cfg.TARGET_FEATURES,), dtype=np.float32),
        "context": Box(-1.0, 1.0,
                       shape=(n_slots * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES,),
                       dtype=np.float32),
    })
```

</details>

### 6.2 Features

<a id="observation.slot_features"></a>

#### `slot_features()`

The 16 values of one occupied slot, read from its `EncounterContext`.

```python
slot_features(ctx) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ctx` | `EncounterContext` | the encounter with one target (`EncounterContext`) |

**Returns** `np.ndarray` – array (16,)

**How it works**

A pure read of the encounter context, in the frozen order, with the scalings above. The observation
does not recompute the encounter.

**Used by** [`ObservationBuilder.build`](#observation.ObservationBuilder.build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L115"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 115–138 (24 lines)</summary>

```python
def slot_features(ctx: EncounterContext) -> np.ndarray:
    """The 16 values of one occupied slot, read from its `EncounterContext`.

    Angles enter as sine and cosine to avoid the jump at +/-180 deg.
    """
    a = math.radians(ctx.alpha)
    c = math.radians(ctx.ct)

    kinematics = np.array([
        np.clip(ctx.d_domain / cfg.D_SCALE, 0.0, 1.0),
        math.sin(a),
        math.cos(a),
        math.sin(c),
        math.cos(c),
        np.clip(ctx.speed_ts / cfg.SPEED_SCALE, 0.0, 1.0),
        np.clip(ctx.v_rel / cfg.SPEED_SCALE, 0.0, 1.0),
        np.clip(ctx.dcpa_domain / cfg.DOMAIN_RADIUS_DCPA, 0.0, cfg.DCPA_CLIP_DOMAINS)
        / cfg.DCPA_CLIP_DOMAINS,
        np.clip(ctx.tcpa, -cfg.TCPA_CLIP, cfg.TCPA_CLIP) / cfg.TCPA_CLIP,
        np.clip(ctx.cri, 0.0, 1.0),
    ], dtype=np.float32)

    presence = np.ones(1, dtype=np.float32)
    return np.concatenate([kinematics, enc.one_hot(ctx.cls), presence]).astype(np.float32)
```

</details>

<a id="observation.context_features"></a>

#### `context_features()`

The encounter state that the reward uses, from perceived values and the map only.

```python
context_features(ctx, heading_os_deg, u, step_index) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ctx` | `EncounterContext` | the encounter with one target (`EncounterContext`) |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `u` | `float` | own surge speed [m/s] |
| `step_index` | `int` | number of the present step |

**Returns** `np.ndarray` – array (12,)

**How it works**

The encounter memory the reward also reads, so the policy can see the obligation it is scored on.
The heading and speed changes and the age count only while the encounter is latched. Only perceived
state, the map and the encounter history enter; no ground truth.

**Used by** [`ObservationBuilder.build`](#observation.ObservationBuilder.build)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L141"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 141–156 (16 lines)</summary>

```python
def context_features(ctx: EncounterContext, heading_os_deg: float,
                     u: float, step_index: int) -> np.ndarray:
    """The encounter state that the reward uses, from perceived values and the map only."""
    latched = ctx.state != IDLE
    heading_change = ((heading_os_deg - ctx.psi_engage + 180.0) % 360.0 - 180.0
                      if latched else 0.0)
    age_seconds = (max(0, step_index - ctx.t_engage) * cfg.UPDATE_RATE if latched else 0.0)
    return np.array([
        float(ctx.state == ENGAGED), float(ctx.state == CLEARING),
        float(ctx.compliant_turn_sense), heading_change / 180.0,
        np.clip((u - ctx.u_engage) / cfg.SPEED_SCALE, -1.0, 1.0) if latched else 0.0,
        float(ctx.turn_admissible), float(ctx.slowdown_clears),
        float(ctx.admissibility_known), np.clip(ctx.a_req, 0.0, 1.0),
        np.clip(ctx.rho, 0.0, 1.0), float(ctx.in_extremis),
        np.clip(age_seconds / max(cfg.T_ENGAGE, 1e-9), 0.0, 1.0),
    ], dtype=np.float32)
```

</details>

### 6.3 Slots

<a id="observation.SlotManager"></a>

#### `class SlotManager`

Assigns tracks to observation slots and keeps the assignment while the track lives.

```python
class SlotManager(n_slots=cfg.N_MAX_TARGETS)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n_slots` | `int` | `cfg.N_MAX_TARGETS` | number of targets that the observation has room for |

**How it works**

Assigns tracks to the fixed slots and keeps each assignment until the track is lost, so the
observation changes only at real events. With one slot this is "the first target acquired keeps the
slot". The rest is a hook for several targets: free slots go to the highest-risk targets, and a full
board is contested only by a riskier newcomer.

**Used by** [`ObservationBuilder.__init__`](#observation.ObservationBuilder.__init__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L160"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 160–214 (55 lines)</summary>

```python
class SlotManager:
    """Assigns tracks to observation slots and keeps the assignment while the track lives.

    With several slots, a full board is contested by risk.
    """

    def __init__(self, n_slots: int = cfg.N_MAX_TARGETS) -> None:
        self.n_slots = int(n_slots)
        if self.n_slots < 1:
            raise ValueError("n_slots must be at least 1")
        self.reset()

    def reset(self) -> None:
        self._slot_of: Dict[int, int] = {}
        self._track_in: List[Optional[int]] = [None] * self.n_slots

    @property
    def assignments(self) -> Dict[int, int]:
        return dict(self._slot_of)

    def occupant(self, slot: int) -> Optional[int]:
        return self._track_in[slot]

    def update(self, tracks: Sequence[Track], risks: Sequence[float]) -> Dict[int, int]:
        """Assign slots for this step; returns {track_id: slot}.

        Held slots are kept, free slots go to the targets with the highest risk, and a new target
        replaces the weakest one only if its risk is higher.
        """
        live = {t.id for t in tracks}

        # Release slots whose track is gone.
        for tid in [tid for tid in self._slot_of if tid not in live]:
            self._track_in[self._slot_of.pop(tid)] = None

        risk_of = {t.id: float(r) for t, r in zip(tracks, risks)}
        unassigned = sorted((t for t in tracks if t.id not in self._slot_of),
                            key=lambda t: risk_of[t.id], reverse=True)

        for track in unassigned:
            if None in self._track_in:
                slot = self._track_in.index(None)
            else:
                # Contest the weakest occupant, and take the slot only if this
                # target is genuinely riskier.
                weakest = min(self._slot_of, key=lambda tid: risk_of.get(tid, 0.0))
                if risk_of[track.id] <= risk_of.get(weakest, 0.0):
                    continue
                slot = self._slot_of.pop(weakest)
                self._track_in[slot] = None

            self._slot_of[track.id] = slot
            self._track_in[slot] = track.id

        return dict(self._slot_of)
```

</details>

### 6.4 Assembly

<a id="observation.ObservationBuilder.__init__"></a>

#### `ObservationBuilder.__init__()`

Create the slot manager and the context manager.

```python
ObservationBuilder.__init__(n_slots=cfg.N_MAX_TARGETS) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n_slots` | `int` | `cfg.N_MAX_TARGETS` | number of targets that the observation has room for |

**How it works**

The builder **owns** the context manager, and the reward reads the contexts back from it. The
observation cannot be built without the contexts, so the reward always sees exactly the ones the
observation used.

<sub>Source: [`static_dynamic_obstacles/src/observation.py`](../asv-lidar/static_dynamic_obstacles/src/observation.py#L225), lines 225–229</sub>

```python
def __init__(self, n_slots: int = cfg.N_MAX_TARGETS) -> None:
    self.slots = SlotManager(n_slots)
    self.contexts = ContextManager()
    self.n_slots = int(n_slots)
    self._last: Dict[int, EncounterContext] = {}
```

1. Build this step's contexts.
2. Assign the slots by risk.
3. Fill each occupied slot's target and context features; empty slots stay zero (presence 0).
4. Assemble the branches:
   - `ego`: u / (2 U_REF), v / (2 U_REF), r / 180°/s, each clipped to [−1, 1];
   - `path`: the cross-track error over the normalising width, and the course and look-ahead course
     errors over 180°;
   - `context`: the context features plus the previous **executed** action, clipped to [−1, 1].

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L236"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 236–254 (19 lines)</summary>

```python
@property
def encounters(self):
    """The hysteretic classifier, for callers that held a reference to it."""
    return self.contexts.classifier

@property
def encounter_contexts(self) -> Dict[int, EncounterContext]:
    """`{track_id: EncounterContext}` of the last `build`; the reward's view of the targets."""
    return self._last

@property
def encounter_classes(self) -> Dict[int, str]:
    """`{track_id: class}` as of the last `build`."""
    return {track_id: ctx.cls for track_id, ctx in self._last.items()}

@property
def crossing_sides(self) -> Dict[int, str]:
    """`{track_id: "port" | "starboard" | "none"}` of the last `build`; not observed."""
    return {track_id: ctx.crossing_side for track_id, ctx in self._last.items()}
```

</details>

<a id="observation.ObservationBuilder.build"></a>

#### `ObservationBuilder.build()`

Assemble one observation, building this step's contexts as it goes.

```python
ObservationBuilder.build(
    sector_closeness, boundary_scan, u, v, yaw_rate_degps, cross_track_error,
    course_error_deg, lookahead_course_error_deg, tracks=(), p_os=(0.0, 0.0), v_os=(0.0, 0.0),
    heading_os_deg=0.0, r_path=0.0, path=None, boundary_polygon=None, s_along=None,
    true_targets=(), open_water=False, previous_action=(0.0, 0.0), cross_track_scale=None,
    static_points=None, advance_clock=True) -> Dict[str, np.ndarray]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sector_closeness` |  |  | pooled closeness of the 27 LiDAR sectors |
| `boundary_scan` |  |  | closeness of the water's edge along the 7 rays |
| `u`, `v` | `float` |  | own surge and sway speed [m/s] |
| `yaw_rate_degps` | `float` |  | own yaw rate [deg/s] |
| `cross_track_error` | `float` |  | distance from the path [m], positive to starboard |
| `course_error_deg` | `float` |  | course error to the path [deg] |
| `lookahead_course_error_deg` | `float` |  | course error to the look-ahead point [deg] |
| `tracks` | `Sequence[Track]` | `()` | the confirmed tracks taken for moving vessels |
| `p_os` |  | `(0.0, 0.0)` | own position (x, y) [m] |
| `v_os` |  | `(0.0, 0.0)` | own velocity (x, y) [m/s] |
| `heading_os_deg` | `float` | `0.0` | own heading [deg], clockwise from +y |
| `r_path` | `float` | `0.0` | yaw rate that the path asks for [rad/s] |
| `path` |  | `None` | the reference path (`ReferencePath`) |
| `boundary_polygon` |  | `None` | corners of the navigable area, (x, y) [m]; None in open water |
| `s_along` |  | `None` | distance along the path [m] |
| `true_targets` | `Sequence` | `()` | the targets' true states |
| `open_water` | `bool` | `False` | there is no channel, so both turns have room |
| `previous_action` |  | `(0.0, 0.0)` | the last action that was carried out (rudder, throttle) |
| `cross_track_scale` | `Optional[float]` | `None` | cross-track error that reads as 1 [m]; None takes the longer side of the map |
| `static_points` |  | `None` | static LiDAR returns (x, y) [m], used only when obstacles may limit the room to turn |
| `advance_clock` | `bool` | `True` | count this call as a new step |

**Returns** `Dict[str, np.ndarray]` – the six branches by name

**Raises** `ValueError`

**Used by** [`env.ASVLidarEnv._build_observation`](rl_policy_env.md#env.ASVLidarEnv._build_observation)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/observation.py#L256"><code>static_dynamic_obstacles/src/observation.py</code></a>, lines 256–308 (53 lines)</summary>

```python
def build(self, *, sector_closeness, boundary_scan, u: float, v: float,
          yaw_rate_degps: float, cross_track_error: float,
          course_error_deg: float, lookahead_course_error_deg: float,
          tracks: Sequence[Track] = (), p_os=(0.0, 0.0), v_os=(0.0, 0.0),
          heading_os_deg: float = 0.0,
          r_path: float = 0.0, path=None, boundary_polygon=None,
          s_along=None, true_targets: Sequence = (),
          open_water: bool = False, previous_action=(0.0, 0.0),
          cross_track_scale: Optional[float] = None, static_points=None,
          advance_clock: bool = True) -> Dict[str, np.ndarray]:
    """Assemble one observation, building this step's contexts as it goes."""
    contexts = self.contexts.update(
        tracks=tracks, p_os=p_os, v_os=v_os, heading_os_deg=heading_os_deg,
        u_os=float(u), r_path=float(r_path), path=path,
        boundary_polygon=boundary_polygon, s_along=s_along,
        cross_track=float(cross_track_error), true_targets=true_targets,
        open_water=open_water, advance_clock=advance_clock,
        static_points=static_points,
    )
    self._last = contexts

    assignment = self.slots.update(
        tracks, [contexts[t.id].cri for t in tracks])

    slot_block = np.zeros((self.n_slots, cfg.TARGET_FEATURES), dtype=np.float32)
    context_block = np.zeros((self.n_slots, CONTEXT_FEATURES), dtype=np.float32)
    for track_id, slot in assignment.items():
        slot_block[slot] = slot_features(contexts[track_id])
        context_block[slot] = context_features(
            contexts[track_id], heading_os_deg, u, self.contexts.step_index)

    span = (max(cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if cross_track_scale is None
            else max(float(cross_track_scale), 1e-9))
    previous = np.asarray(previous_action, dtype=np.float32)
    if previous.shape != (PREVIOUS_ACTION_FEATURES,) or not np.all(np.isfinite(previous)):
        raise ValueError("previous_action must contain two finite executed action values")
    return {
        "lidar": np.asarray(sector_closeness, dtype=np.float32),
        "boundary": np.asarray(boundary_scan, dtype=np.float32),
        "ego": np.array([
            np.clip(u / cfg.SPEED_SCALE, -1.0, 1.0),
            np.clip(v / cfg.SPEED_SCALE, -1.0, 1.0),
            np.clip(yaw_rate_degps / 180.0, -1.0, 1.0),
        ], dtype=np.float32),
        "path": np.array([
            np.clip(cross_track_error / span, -1.0, 1.0),
            np.clip(course_error_deg / 180.0, -1.0, 1.0),
            np.clip(lookahead_course_error_deg / 180.0, -1.0, 1.0),
        ], dtype=np.float32),
        "target": slot_block.reshape(-1).astype(np.float32),
        "context": np.concatenate((context_block.reshape(-1),
                                   np.clip(previous, -1.0, 1.0))).astype(np.float32),
    }
```

</details>

<a id="observation.split_target"></a>

#### `split_target()`

Split the `target` branch into (slot features, presence bits).

```python
split_target(target) -> tuple
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `target` | the `target` branch, or a batch of them |

**Returns** `tuple` – `(slot features, presence bits)`

**Raises** `ValueError`

<sub>Source: [`static_dynamic_obstacles/src/observation.py`](../asv-lidar/static_dynamic_obstacles/src/observation.py#L311), lines 311–318</sub>

```python
def split_target(target) -> tuple:
    """Split the `target` branch into (slot features, presence bits)."""
    arr = np.asarray(target, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] % cfg.TARGET_FEATURES:
        raise ValueError("target width must be a multiple of TARGET_FEATURES")
    n_slots = arr.shape[-1] // cfg.TARGET_FEATURES
    slots = arr.reshape(*arr.shape[:-1], n_slots, cfg.TARGET_FEATURES)
    return slots, slots[..., PRESENCE_INDEX]
```

---

## 7. The feature extractor (`features_extractor.py`)

Stable-Baselines3 (SB3) policies first pass the observation through a **feature extractor**, then
through the actor and critic networks (two layers of 256 units here). This extractor:

- concatenates `lidar`, `boundary`, `ego`, `path` and the previous action, and encodes them with a
  small network (128 units);
- encodes each target slot together with its context features with a shared network
  (64 → 64 → 32), **gated by the presence bit**.

<a id="features_extractor._mlp"></a>

### `_mlp()`

Build a multilayer perceptron with ReLU after every layer.

```python
_mlp(in_dim, hidden, out_dim) -> nn.Sequential
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `in_dim` | `int` | number of inputs |
| `hidden` |  | width of each hidden layer |
| `out_dim` | `int` | number of outputs |

**Returns** `nn.Sequential`

**How it works**

A multilayer perceptron: linear layers with ReLU activations (max(0, x)), including after the output
layer.

**Used by** [`ASVFeaturesExtractor.__init__`](#features_extractor.ASVFeaturesExtractor.__init__)

<sub>Source: [`static_dynamic_obstacles/src/features_extractor.py`](../asv-lidar/static_dynamic_obstacles/src/features_extractor.py#L21), lines 21–28</sub>

```python
def _mlp(in_dim: int, hidden, out_dim: int) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Linear(prev, out_dim), nn.ReLU()]
    return nn.Sequential(*layers)
```

<a id="features_extractor.ASVFeaturesExtractor.__init__"></a>

### `ASVFeaturesExtractor.__init__()`

Check the widths of the branches and build the two encoders.

```python
ASVFeaturesExtractor.__init__(
    observation_space, slot_hidden=cfg.SLOT_ENCODER_HIDDEN, slot_embed=cfg.SLOT_EMBED_DIM,
    scene_hidden=cfg.SCENE_ENCODER_HIDDEN, n_slots=None, n_features=cfg.TARGET_FEATURES) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `observation_space` | `gym.spaces.Dict` |  | space of the environment's observation |
| `slot_hidden` |  | `cfg.SLOT_ENCODER_HIDDEN` | widths of the hidden layers of the target encoder |
| `slot_embed` | `int` | `cfg.SLOT_EMBED_DIM` | outputs of the target encoder per slot |
| `scene_hidden` | `int` | `cfg.SCENE_ENCODER_HIDDEN` | width of the scene encoder |
| `n_slots` | `int \| None` | `None` | number of target slots; None takes it from the space |
| `n_features` | `int` | `cfg.TARGET_FEATURES` | values per target slot |

**Raises** `ValueError`

**How it works**

Checks the observation widths, works out the number of slots, and builds the two encoders. The
output size is 128 + 32 × the number of slots: 160.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/features_extractor.py#L38"><code>static_dynamic_obstacles/src/features_extractor.py</code></a>, lines 38–73 (36 lines)</summary>

```python
def __init__(self, observation_space: gym.spaces.Dict, *,
             slot_hidden=cfg.SLOT_ENCODER_HIDDEN,
             slot_embed: int = cfg.SLOT_EMBED_DIM,
             scene_hidden: int = cfg.SCENE_ENCODER_HIDDEN,
             n_slots: int | None = None,
             n_features: int = cfg.TARGET_FEATURES) -> None:
    self.n_features = int(n_features)
    target_width = int(observation_space["target"].shape[0])
    if self.n_features <= PRESENCE_INDEX or target_width % self.n_features:
        raise ValueError("target space width must be a multiple of valid slot features")
    inferred_slots = target_width // self.n_features
    self.n_slots = inferred_slots if n_slots is None else int(n_slots)
    if self.n_slots != inferred_slots:
        raise ValueError("n_slots does not match the target observation space")
    # Original spaces remain readable for explicit baseline construction;
    # a v2 checkpoint still cannot be used with a v3 environment.
    self.has_context = "context" in observation_space.spaces
    if self.has_context:
        expected_context = self.n_slots * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES
        if observation_space["context"].shape != (expected_context,):
            raise ValueError("context width does not match the target slots")

    scene_dim = sum(
        int(observation_space[k].shape[0])
        for k in ("lidar", "boundary", "ego", "path")
    )
    if self.has_context:
        scene_dim += PREVIOUS_ACTION_FEATURES
    super().__init__(observation_space,
                     features_dim=scene_hidden + slot_embed * self.n_slots)

    self.scene_net = _mlp(scene_dim, (scene_hidden,), scene_hidden)
    # One encoder shared by all target slots
    self.slot_encoder = _mlp(
        self.n_features + (CONTEXT_FEATURES if self.has_context else 0),
        slot_hidden, slot_embed)
```

</details>

<a id="features_extractor.ASVFeaturesExtractor.forward"></a>

### `ASVFeaturesExtractor.forward()`

Turn a batch of observations into feature vectors.

```python
ASVFeaturesExtractor.forward(observations) -> torch.Tensor
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `observations` | `Dict[str, torch.Tensor]` | batch of observations by branch |

**Returns** `torch.Tensor` – tensor (batch, features)

**How it works**

1. The scene inputs are concatenated and encoded.
2. The target branch is reshaped into slots, and the presence bit read.
3. Each slot is joined with its context features.
4. The slot inputs are multiplied by the presence bit **before** encoding, and the output again
   after. Gating only the output would still let the encoder's bias terms leak an empty slot through.
5. The scene and slot features are concatenated.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/features_extractor.py#L75"><code>static_dynamic_obstacles/src/features_extractor.py</code></a>, lines 75–98 (24 lines)</summary>

```python
def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
    scene_inputs = [
        observations["lidar"],
        observations["boundary"],
        observations["ego"],
        observations["path"],
    ]
    if self.has_context:
        scene_inputs.append(observations["context"][:, -PREVIOUS_ACTION_FEATURES:])
    scene = torch.cat(scene_inputs, dim=1)
    scene_feat = self.scene_net(scene)

    slots = observations["target"].reshape(-1, self.n_slots, self.n_features)
    presence = slots[..., PRESENCE_INDEX].unsqueeze(-1)
    if self.has_context:
        slot_context = observations["context"][:, :-PREVIOUS_ACTION_FEATURES].reshape(
            -1, self.n_slots, CONTEXT_FEATURES)
        slots = torch.cat((slots, slot_context), dim=-1)

    # Gate the input as well as the output, so that an empty slot contributes nothing.
    embedded = self.slot_encoder(slots * presence) * presence
    target_feat = embedded.reshape(embedded.shape[0], -1)

    return torch.cat([scene_feat, target_feat], dim=1)
```

</details>

<a id="features_extractor.policy_kwargs"></a>

### `policy_kwargs()`

Ready-made `policy_kwargs` for SB3.

```python
policy_kwargs(**kwargs) -> dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `**kwargs` | options of `ASVFeaturesExtractor` |

**Returns** `dict` – dictionary for Stable-Baselines3

<sub>Source: [`static_dynamic_obstacles/src/features_extractor.py`](../asv-lidar/static_dynamic_obstacles/src/features_extractor.py#L101), lines 101–109</sub>

```python
def policy_kwargs(**kwargs) -> dict:
    """Ready-made `policy_kwargs` for SB3.

        model = SAC("MultiInputPolicy", env, policy_kwargs=policy_kwargs())
    """
    return {
        "features_extractor_class": ASVFeaturesExtractor,
        "features_extractor_kwargs": dict(kwargs),
    }
```

---

## 8. Glossary

| Term | Meaning |
| --- | --- |
| Cluster | a group of neighbouring LiDAR returns taken to come from one object |
| Track | an object followed over time, with an estimated position and velocity |
| Kalman filter | a recursive estimator that blends a motion prediction with each new measurement by their uncertainties |
| Association | deciding which cluster belongs to which track |
| Free-space evidence | motion inferred from space becoming occupied or emptied, rather than from centroid speed |
| Hysteresis | thresholds that differ for entering and leaving a state, so it does not flicker |
| Ship domain | the area around a vessel that another should not enter |
| Required separation d_req | twice the domain's abeam extent, 2.50 m |
| Admissible turn | a compliant alteration that fits the channel up to the closest approach |
| Engagement latch | the encounter's class, side and turn sense, fixed when it engages |
| Proximity gate ρ | how close the projected closest approach is, in [0, 1] |
| In extremis | closest approach inside d_req and less than 5 s away |
| Presence bit | 1 when a slot holds a target, so an empty slot is not read as one |
| Feature extractor | the network layer that turns the observation into the policy's input features |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/tracking.py`**

| Name | Purpose |
| --- | --- |
| [`scan_to_points()`](#tracking.scan_to_points) | World coordinates of the returns in a scan; empty beams are dropped. |
| [`sensor_origin()`](#tracking.sensor_origin) | Position of the LiDAR for a given vessel position and heading. |
| [`class Cluster`](#tracking.Cluster) | One segment of the scan: its centroid and returns in the world frame. |
| [`segment_scan()`](#tracking.segment_scan) | Split the scan into clusters of neighbouring returns. |
| [`hull_fit_centre()`](#tracking.hull_fit_centre) | Centre of a hull of known size fitted to the returns from its visible faces. |
| [`cluster_scan()`](#tracking.cluster_scan) | `segment_scan`, but only the centroids. |
| [`ScanFrame.from_scan()`](#tracking.ScanFrame.from_scan) | Build a `ScanFrame` from the ranges of one revolution. |
| [`ScanFrame.passes_through()`](#tracking.ScanFrame.passes_through) | True where the rays of this scan went at least `tol` beyond each point. |
| [`ScanFrame.explains()`](#tracking.ScanFrame.explains) | True where this scan had a return within `radius` of each point. |
| [`class MotionEvidence`](#tracking.MotionEvidence) | Points of a track that appeared or vacated over the window. |
| [`motion_evidence()`](#tracking.motion_evidence) | Count the points that appeared and vacated between two observations of a track. |
| [`Track.__init__()`](#tracking.Track.__init__) | Start a track at a detection, with zero velocity. |
| [`Track._matrices()`](#tracking.Track._matrices) | Transition matrix and process noise of the constant-velocity model. |
| [`Track.predict()`](#tracking.Track.predict) | Move the state forward by one time step. |
| [`Track.update()`](#tracking.Track.update) | Correct the state with a measured position. |
| [`Track.mark_missed()`](#tracking.Track.mark_missed) | Count a scan in which the object was not detected. |
| [`Track.set_velocity_noise()`](#tracking.Track.set_velocity_noise) | Add an error to the velocity estimate for this step (degradation study). |
| [`Track.update_motion_class()`](#tracking.Track.update_motion_class) | The "speed" classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`. |
| [`Track.apply_evidence()`](#tracking.Track.apply_evidence) | Label the track from the free-space evidence. |
| [`Tracker.__init__()`](#tracking.Tracker.__init__) | Set up the tracker without any tracks. |
| [`Tracker.update()`](#tracking.Tracker.update) | Advance one step with the detections of a scan, given in the world frame. |
| [`Tracker._evidence()`](#tracking.Tracker._evidence) | Compare a detection with the track's oldest observation inside the window. |
| [`Tracker._fit()`](#tracking.Tracker._fit) | A reliable hull fit for a detection, or None. |
| [`Tracker._measure()`](#tracking.Tracker._measure) | Position given to the Kalman filter for a matched detection. |
| [`Tracker._apply_dropout()`](#tracking.Tracker._apply_dropout) | Randomly discard detections (degradation study). |
| [`Tracker._draw_velocity_noise()`](#tracking.Tracker._draw_velocity_noise) | Draw the velocity error of one track for this step. |
| [`Tracker._associate()`](#tracking.Tracker._associate) | Greedy nearest-neighbour assignment of detections to tracks. |

**`static_dynamic_obstacles/src/cpa_cri.py`**

| Name | Purpose |
| --- | --- |
| [`cpa()`](#cpa_cri.cpa) | Distance [m] and time [s] of the closest point of approach. |
| [`relative_bearing_deg()`](#cpa_cri.relative_bearing_deg) | Bearing of the target relative to the own heading, in [0, 360); 90 is to starboard. |
| [`heading_intersection_deg()`](#cpa_cri.heading_intersection_deg) | Angle between the headings, in [0, 360); 180 means reciprocal courses. |
| [`domain_scale()`](#cpa_cri.domain_scale) | Radius of the ship domain at a relative bearing. |
| [`distance_to_domain()`](#cpa_cri.distance_to_domain) | Distance from the edge of the ship domain to the target; 0 inside it. |
| [`inside_domain()`](#cpa_cri.inside_domain) | True when the target is inside the own ship domain. |
| [`bow_crossing_factor()`](#cpa_cri.bow_crossing_factor) | Higher risk when the own ship lies across the target's bow. |
| [`cri()`](#cpa_cri.cri) | How dangerous the encounter is: the collision risk index, from 0 to 1. |

**`static_dynamic_obstacles/src/encounter.py`**

| Name | Purpose |
| --- | --- |
| [`classify()`](#encounter.classify) | Classify one encounter from its geometry; no state. |
| [`_crossing_starboard()`](#encounter._crossing_starboard) | Target on the starboard bow, crossing from right to left. |
| [`_crossing_port()`](#encounter._crossing_port) | Target on the port bow, crossing from left to right. |
| [`crossing_side()`](#encounter.crossing_side) | Side the target crosses from: "starboard", "port" or "none". |
| [`one_hot()`](#encounter.one_hot) | Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order. |
| [`class EncounterClassifier`](#encounter.EncounterClassifier) | Holds the class of each track until another one has persisted. |

**`static_dynamic_obstacles/src/colregs/geometry.py`**

| Name | Purpose |
| --- | --- |
| [`d_req()`](#geometry.d_req) | Required distance between the centres of two vessels abeam [m]: `2 * d_abeam`. |
| [`body_offset()`](#geometry.body_offset) | `p_to` in the body frame of a vessel at `p_from`, as (ahead, to starboard). |
| [`cpa_products()`](#geometry.cpa_products) | DCPA, TCPA and two quantities at the predicted CPA. |
| [`sigma_bow()`](#geometry.sigma_bow) | Severity of crossing ahead: 1 dead ahead of the target, falling to 0 at the bow arc. |
| [`channel_room()`](#geometry.channel_room) | Distance to the channel limits abeam, `(starboard, port)` [m], from the map. |
| [`obstacle_room()`](#geometry.obstacle_room) | Distance to static obstacles on each side, `(starboard, port)` [m]; inf where clear. |
| [`usable_room()`](#geometry.usable_room) | Room usable for an alteration: the beam-on distance less hull and margin. |
| [`lateral_deficit()`](#geometry.lateral_deficit) | `max(0, d_req - DCPA)`: lateral distance still needed; 0 if the pass is already clear. |

**`static_dynamic_obstacles/src/colregs/context.py`**

| Name | Purpose |
| --- | --- |
| [`class EncounterContext`](#context.EncounterContext) | Everything the reward, the observation and the metrics need about one target. |
| [`ContextManager.__init__()`](#context.ContextManager.__init__) | Store the thresholds and start without encounters. |
| [`ContextManager.update()`](#context.ContextManager.update) | Build the encounter context of every dynamic track for this step. |
| [`ContextManager.attach_truth()`](#context.ContextManager.attach_truth) | Add the true geometry when perception and physical state differ. |
| [`ContextManager._path_heading()`](#context.ContextManager._path_heading) | Course of the path at the own ship [deg]; the own heading where there is no path. |
| [`ContextManager._build()`](#context.ContextManager._build) | Build the context of one track from its perceived motion. |
| [`ContextManager._attach_stop_view()`](#context.ContextManager._attach_stop_view) | Add the geometry from the fitted hull, which only the stop test reads. |
| [`ContextManager._attach_truth()`](#context.ContextManager._attach_truth) | Pair the track with the nearest true target. |
| [`ContextManager._attach_admissibility()`](#context.ContextManager._attach_admissibility) | Work out the lateral distance still needed and whether each side has the room for it. |
| [`ContextManager._hysteretic()`](#context.ContextManager._hysteretic) | Change the answer only when the margin leaves a +/-`band` metre zone. |
| [`ContextManager._advance_state()`](#context.ContextManager._advance_state) | Move the encounter between `idle`, `engaged` and `clearing`. |
| [`ContextManager._engage()`](#context.ContextManager._engage) | Start an encounter: record the class, side, heading and speed at this moment. |
| [`ContextManager._attach_gates()`](#context.ContextManager._attach_gates) | Add the proximity gate and the *in extremis* flag. |

**`static_dynamic_obstacles/src/observation.py`**

| Name | Purpose |
| --- | --- |
| [`branch_feature_names()`](#observation.branch_feature_names) | Human names for one branch's dimensions, for the panel's drill-down. |
| [`slot_features()`](#observation.slot_features) | The 16 values of one occupied slot, read from its `EncounterContext`. |
| [`context_features()`](#observation.context_features) | The encounter state that the reward uses, from perceived values and the map only. |
| [`class SlotManager`](#observation.SlotManager) | Assigns tracks to observation slots and keeps the assignment while the track lives. |
| [`ObservationBuilder.__init__()`](#observation.ObservationBuilder.__init__) | Create the slot manager and the context manager. |
| [`ObservationBuilder.build()`](#observation.ObservationBuilder.build) | Assemble one observation, building this step's contexts as it goes. |
| [`split_target()`](#observation.split_target) | Split the `target` branch into (slot features, presence bits). |

**`static_dynamic_obstacles/src/features_extractor.py`**

| Name | Purpose |
| --- | --- |
| [`_mlp()`](#features_extractor._mlp) | Build a multilayer perceptron with ReLU after every layer. |
| [`ASVFeaturesExtractor.__init__()`](#features_extractor.ASVFeaturesExtractor.__init__) | Check the widths of the branches and build the two encoders. |
| [`ASVFeaturesExtractor.forward()`](#features_extractor.ASVFeaturesExtractor.forward) | Turn a batch of observations into feature vectors. |
| [`policy_kwargs()`](#features_extractor.policy_kwargs) | Ready-made `policy_kwargs` for SB3. |
