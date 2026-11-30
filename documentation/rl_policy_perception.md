<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_perception.md; edit the template, not this file. -->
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

## Contents

1. The perception pipeline
2. Tracking (`tracking.py`)
3. CPA, ship domain and risk (`cpa_cri.py`)
4. Encounter classification (`encounter.py`)
5. The COLREGs package (`colregs/`)
6. The observation (`observation.py`)
7. The feature extractor (`features_extractor.py`)
8. Glossary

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

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 73-79</sub>

```python
_next_track_id = itertools.count(1)
_next_scan_serial = itertools.count(1)

# The lateral pose margin in `ScanFrame.passes_through` spans `atan(tol/rho)`
# either side of a point; at the 1 m dead-zone edge and 0.25 m that is 14 deg,
# 28 beams.  Capped so a point near the sensor cannot demand a quarter-sweep.
_MAX_LATERAL_BEAMS = 30
```

Process-wide counters give tracks and scans unique identifiers. `_MAX_LATERAL_BEAMS` caps a check
in section 2.4.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 85-102</sub>

```python
def scan_to_points(ranges, bearings_deg, x: float, y: float,
                   heading_deg: float, *, max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Lift a body-frame scan into world coordinates, dropping no-returns.

    `(x, y)` is the **sensor** position.  This is the ego-motion compensation
    step: expressing every return in a common frame is what makes motion
    meaningful across scans.  Pass the **estimated** pose -- see the module
    docstring.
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

Converts each return to a world point: bearing b relative to heading ψ at range r, from sensor
position (x, y), gives $(x + r\sin(\psi + b),\ y + r\cos(\psi + b))$. No-returns are dropped.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 105-112</sub>

```python
def sensor_origin(x: float, y: float, heading_deg: float,
                  offset: float = None) -> Tuple[float, float]:
    """Where the LiDAR sits for a vessel reference point and heading."""
    if offset is None:
        from ship import LIDAR_OFFSET_M
        offset = LIDAR_OFFSET_M
    a = np.radians(float(heading_deg))
    return float(x) + float(offset) * float(np.sin(a)), float(y) + float(offset) * float(np.cos(a))
```

The LiDAR sits 0.86 m ahead of the vessel's reference point. Lifting from the reference point
instead would make every static object appear to move by 0.86 m per radian of heading change.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 115-134</sub>

```python
@dataclass
class Cluster:
    """One segment of the scan: its centroid and the world-frame returns in it.

    `origin` is the sensor position the returns were lifted from, which the
    hull fit needs to know which faces are the near ones (C15).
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

A cluster's centroid, its world points, and the sensor position they were seen from. The extra
methods let a cluster be used where a plain centroid array is expected.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 137-185</sub>

```python
def segment_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float, *,
                 eps: float = cfg.CLUSTER_EPS,
                 min_points: int = cfg.CLUSTER_MIN_POINTS,
                 beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
                 max_range: float = cfg.LIDAR_RANGE) -> List[Cluster]:
    """Adaptive-breakpoint segmentation over the angularly ordered scan.

    Two consecutive returns join the same cluster when they are closer than
    `eps` **plus** the arc a single beam subtends at that range.  The adaptive
    term matters: at 0.5 deg spacing, neighbouring beams are 0.017 m apart at
    2 m but 0.14 m apart at 16 m, so a fixed threshold either over-segments
    distant objects or merges nearby ones.

    Preferred over DBSCAN here because a laser scan is already ordered by
    bearing, which turns the problem into a single linear pass and drops the
    scikit-learn dependency.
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
        # Adjacent in the scan? A skipped beam means a no-return in between,
        # which is itself evidence of a boundary between objects.
        contiguous = (valid[k] - valid[k - 1]) == 1
        gap = float(np.linalg.norm(pts[k] - pts[k - 1]))
        threshold = float(eps) + float(beam_arc[k])
        if contiguous and gap <= threshold:
            groups[-1].append(k)
        else:
            groups.append([k])

    # A full revolution wraps, so a cluster straddling the 180/-180 seam would
    # otherwise be split in two.
    if len(groups) > 1 and (valid[0] % len(r)) == 0 and (valid[-1] == len(r) - 1):
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if gap <= float(eps) + float(beam_arc[-1]):
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    origin = np.array([float(x), float(y)])
    return [Cluster(pts[g].mean(axis=0), pts[g], origin)
            for g in groups if len(g) >= int(min_points)]
```

**Adaptive-breakpoint segmentation.** The scan is already ordered by bearing, so clustering is one
pass. Two consecutive returns join the same cluster when:

- they are on adjacent beams (a skipped beam is a no-return between them, itself a sign of a gap);
- they are closer than ε + the arc one beam subtends at that range, $\varepsilon + \theta r$. At 0.5°
  that arc is 1.7 cm at 2 m and 14 cm at 16 m, so a fixed threshold would either split distant
  objects or merge near ones.

A cluster spanning the ±180° seam is rejoined. Clusters with fewer than 4 points are discarded
(a rope gives 1–2).

### 2.3 Hull fitting (diagnostic)

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 191-283</sub>

```python
def hull_fit_centre(points, origin, *, length: float = None, breadth: float = None,
                    prior_axis_deg: Optional[float] = None,
                    step_deg: float = None, return_heading: bool = False):
    """Centre of a known-size hull fitted to the returns from its visible faces.

    **C15.**  A centroid is the mean of the faces the sensor can see, so it sits
    up to half a hull length toward the own ship, and it slides along the hull
    as the aspect changes and as the 1 m dead zone cuts the near end off.  At
    close range that slide became a false velocity: the perceived
    heading-intersection angle was 21 deg worse than the truth at a median 3.6 m
    (F56), and the stop test's perceived DCPA inherits the same error (F60).

    L-shape fit (Zhang et al., 2017, "Efficient L-shape fitting for vehicle
    detection using laser scanners"): the orientation maximising the closeness
    criterion gives the rectangle's axes.  Each axis's extent is then completed
    to the known dimension **away from the sensor** -- the unseen faces are the
    far ones -- or centred when the full dimension is already visible.  Targets
    and own ship are the same class of vessel (S3), so the dimensions are
    `LOA` x `BREADTH`.

    `prior_axis_deg` (the track's course) says which axis is the length; without
    it the longer observed extent is taken, and a cluster too short to tell
    returns `None` so the caller keeps the centroid.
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
        # An observed end that sits on the dead-zone circle is where the sensor
        # stopped seeing, not where the hull stops; anchor on the other end.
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
    # The length axis as a compass heading, pointed the way the track moves.
    heading_deg = None
    if prior_axis_deg is not None:
        length_axis = axes[0][0] if axes[0][1] == length else axes[1][0]
        heading_deg = float(np.degrees(np.arctan2(length_axis[0], length_axis[1]))) % 360.0
        if abs(((heading_deg - float(prior_axis_deg)) + 180.0) % 360.0 - 180.0) > 90.0:
            heading_deg = (heading_deg + 180.0) % 360.0
    return centre, heading_deg
```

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

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 286-289</sub>

```python
def cluster_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float,
                 **kwargs) -> List[np.ndarray]:
    """`segment_scan`, returning centroids only -- the 01 interface."""
    return [c.centroid for c in segment_scan(ranges, bearings_deg, x, y, heading_deg, **kwargs)]
```

### 2.4 Free-space motion evidence

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 319-332</sub>

```python
@classmethod
def from_scan(cls, ranges, bearings_deg, origin_xy, heading_deg: float, *,
              max_range: float = cfg.LIDAR_RANGE) -> "ScanFrame":
    b = np.asarray(bearings_deg, dtype=np.float64)
    n = b.size
    # The beam lookup below assumes the C1's layout: bin 0 dead ahead,
    # bins advancing clockwise at 360/n.  `lidar_pooling.beam_bearings`.
    assert abs(b[0]) < 1e-9 and abs(((b[1] - b[0]) % 360.0) - 360.0 / n) < 1e-9
    r = np.asarray(ranges, dtype=np.float64).copy()
    origin = np.asarray(origin_xy, dtype=np.float64)
    return cls(origin=origin, heading_deg=float(heading_deg), ranges=r,
               points=scan_to_points(r, b, origin[0], origin[1], heading_deg,
                                     max_range=max_range),
               serial=next(_next_scan_serial), max_range=float(max_range))
```

One revolution, as the motion test needs it: the sensor origin, heading, all ranges and world
points. It is built from the **raw** scan, walls included, because a ray that ends on a wall has
passed through everything in front of it.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 334-371</sub>

```python
def passes_through(self, points: np.ndarray, tol: float) -> np.ndarray:
    """True where this scan's rays went at least `tol` beyond each point.

    The beam toward the point **and both neighbours** must clear it, so a
    point between two beams is judged by the more conservative of them and a
    grazing corner cannot count.  Points inside the dead zone are unknown.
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
    # The beam toward the point must have *returned* from beyond it: that is
    # the only certificate of empty space.  An empty beam certifies nothing
    # but blocks nothing, so the others need only not be short of it --
    # demanding returns from all of them cost 1.5 s of head-on latency,
    # because a 0.5 m beam at 15 m spans four beams and the outer two look
    # past the hull into open water.
    centre = self.ranges[idx]
    ok &= (centre < self.max_range - 1e-6) & (centre > rho + float(tol))
    # **The certificate must survive a pose error of `tol` in any direction,
    # not only along the ray.**  Checking the two adjacent beams guarded the
    # radial direction alone, and T8 with 3 cm of pose noise found the gap at
    # 0.17 % of frames: a panel face seen edge-on, as the vessel runs
    # parallel to it, needs only a centimetre of sideways error for the ray
    # toward a face point to graze past the corner and return from the wall.
    # So every beam within `tol` laterally of the point must clear it too.
    spread = np.degrees(np.arctan2(float(tol), np.maximum(rho, 1e-6)))
    half = np.clip(np.ceil(spread / (360.0 / n)), 1, _MAX_LATERAL_BEAMS).astype(np.int64)
    for k in range(1, int(half.max()) + 1):
        within = half >= k
        ok &= ~within | ((self.ranges[(idx + k) % n] > rho + float(tol))
                         & (self.ranges[(idx - k) % n] > rho + float(tol)))
    return ok
```

For each point: did this scan's rays go **clearly beyond** it (by at least `tol`)?

1. The point's range ρ and bearing are computed relative to the sensor, and the nearest beam found.
2. Points inside the 1 m dead zone are unknown (false).
3. The beam toward the point must have **returned** from beyond ρ + tol. An empty beam certifies
   nothing, because the sensor reports nothing inside 1 m and dark surfaces may not return.
4. Every beam within the angle $\arctan(tol/\rho)$ either side must also reach beyond ρ + tol, so
   the result survives a pose error of `tol` in any direction, not only along the ray.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 373-384</sub>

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

For each point: did this scan have a return within `radius` of it? The scan's points are first
narrowed to the bounding box of the query, then the nearest distances are computed in one array
operation.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 387-402</sub>

```python
@dataclass
class MotionEvidence:
    """One update's verdict on whether a track moved over the window."""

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

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 405-419</sub>

```python
def motion_evidence(current_points: np.ndarray, current_scan: ScanFrame,
                    reference_points: np.ndarray, reference_scan: ScanFrame, *,
                    tol: float = cfg.MOTION_PASS_TOL_M,
                    explain: float = cfg.MOTION_EXPLAIN_M) -> MotionEvidence:
    """Appear and vacate counts between a track's two observations."""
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

Between a track's observation now and its observation 2 s ago:

- **appear**: a current point where the old scan's rays passed clearly through, and the old scan had
  no return near it. Something now occupies space that was seen to be empty.
- **vacate**: an old point where the current scan's rays pass clearly through, and the current scan
  has no return near it. Something left space that is now seen through.

A static solid can do neither from any viewpoint: a ray through a point of its boundary would have
hit it. A face newly revealed was hidden, not empty, so it does not count. The update counts as
moving with at least 3 violations, making up at least 10 % of the points compared.

### 2.5 The Kalman filter: `Track`

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 435-473</sub>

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
    # Velocity-estimate noise (Study 2 axis).  Held for the step rather than
    # resampled per read, so every consumer in one step sees one value.
    self._vel_noise = np.zeros(2, dtype=np.float64)
    # C15: the learned offset from this track's cluster centroid to its
    # hull-fitted centre, applied on every update so the measurement never
    # jumps between the two.
    self.fit_offset = np.zeros(2, dtype=np.float64)
    self.fit_offset_known = False
    # The latest hull fit, whichever measurement mode feeds the filter:
    # the A18 stop test reads it at close range (C15, F66).  None when this
    # update produced no reliable fit.
    self.last_fit_centre: Optional[np.ndarray] = None
    self.last_fit_heading_deg: Optional[float] = None

    # Step 6 state.  `history` holds (scan serial, world points) for the
    # last `MOTION_WINDOW_STEPS` detections, oldest first.
    self.is_dynamic = False
    self._pending: Optional[bool] = None
    self._pending_steps = 0
    self.history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=cfg.MOTION_WINDOW_STEPS)
    self.evidence_run = 0
    self.quiet_run = 0
    self.last_evidence: Optional[MotionEvidence] = None
```

The state is $[x, y, v_x, v_y]$ with covariance P, initialised at the detection with zero velocity
and a velocity variance of 0.5 (m/s)². Also held:

- hit, miss and age counts, and the longest run of misses;
- the observation slot;
- the velocity noise of the robustness study;
- the hull-fit offset;
- the motion classifier's state: the recent points history and the evidence and quiet runs.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 476-496</sub>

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

Position, velocity (with any injected noise), speed, the course of the velocity (atan2(vx, vy),
compass), and `confirmed`: at least 2 hits.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 499-509</sub>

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

The **constant-velocity model**: position advances by velocity × dt,

$$F = \begin{bmatrix}1 & 0 & dt & 0\\ 0 & 1 & 0 & dt\\ 0 & 0 & 1 & 0\\ 0 & 0 & 0 & 1\end{bmatrix}$$

The process noise Q models a random acceleration held constant over each step (variance q = 0.1²).
Per axis its block is $q\begin{bmatrix}dt^4/4 & dt^3/2\\ dt^3/2 & dt^2\end{bmatrix}$.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 511-516</sub>

```python
def predict(self, dt: Optional[float] = None) -> None:
    dt = self.dt if dt is None else float(dt)
    f, q = self._matrices(dt)
    self.state = f @ self.state
    self.cov = f @ self.cov @ f.T + q
    self.age += 1
```

Prediction: $x \leftarrow Fx$, $P \leftarrow FPF^\top + Q$.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 518-530</sub>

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

Correction with a position measurement z, where H picks the position out of the state and
R = 0.05² I:

$$y = z - Hx,\quad S = HPH^\top + R,\quad K = PH^\top S^{-1},\quad x \leftarrow x + Ky,\quad P \leftarrow (I - KH)P$$

K, the Kalman gain, weighs the measurement against the prediction by their uncertainties.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 532-534</sub>

```python
def mark_missed(self) -> None:
    self.misses += 1
    self.max_coast = max(self.max_coast, self.misses)
```

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 536-544</sub>

```python
def set_velocity_noise(self, noise) -> None:
    """Inject velocity-estimate error for this step (Study 2 axis).

    Physically this stands in for scan motion distortion plus filter
    residual: the sweep is captured across a range of poses, so a target's
    apparent displacement between revolutions carries an error that lands
    directly on the one quantity the tracker exists to produce.
    """
    self._vel_noise = np.asarray(noise, dtype=np.float64)
```

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 547-573</sub>

```python
def update_motion_class(self) -> None:
    """01's speed classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`.

    A static track must exceed `DYNAMIC_SPEED_ON` to become dynamic, and a
    dynamic track must fall below `DYNAMIC_SPEED_OFF` to go back.  Kept as
    the ablation of the free-space classifier and for detections that carry
    no points.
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

The original speed-based classifier, kept as the ablation: dynamic above 0.15 m/s, back to static
below 0.08 m/s, each change held for 2 steps.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 575-594</sub>

```python
def apply_evidence(self, evidence: Optional[MotionEvidence]) -> None:
    """03a section 6.3's asymmetric hysteresis, over free-space evidence.

    Promote after `DYNAMIC_PROMOTE_STEPS` consecutive updates showing motion;
    demote after `DYNAMIC_DEMOTE_STEPS` consecutive updates showing none.
    `None` -- a track too young to have a reference -- changes nothing.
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

The free-space classifier's **asymmetric hysteresis**: promote to dynamic after 2 consecutive
moving updates (0.8 s); demote after 4 consecutive quiet ones (2 s).

### 2.6 The tracker

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 622-644</sub>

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

A **nearest-neighbour** tracker. At one target, the more elaborate probabilistic association
methods offer nothing once returns from beyond the boundary are gated out. Detection dropout and
velocity noise are the robustness-study degradations, zero by default. The last 5 scans are kept
for the motion test.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 651-705</sub>

```python
def update(self, detections: Sequence, dt: Optional[float] = None, *,
           scan: Optional[ScanFrame] = None) -> List[Track]:
    """Advance one step against world-frame detections.

    `detections` are `Cluster`s, or bare centroids for callers that have no
    points.  The free-space classifier needs both the clusters' points and
    this revolution's `scan`; without them a track falls back to 01's speed
    classifier for that update.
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

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 707-716</sub>

```python
def _evidence(self, track: Track, points: np.ndarray,
              scan: ScanFrame) -> Optional[MotionEvidence]:
    """Compare against the track's oldest observation inside the window."""
    if not track.history:
        return None
    serial, reference_points = track.history[0]
    reference = next((s for s in self._scans if s.serial == serial), None)
    if reference is None:
        return None
    return motion_evidence(points, scan, reference_points, reference)
```

The track's oldest stored observation inside the window, paired with that scan, against now.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 718-731</sub>

```python
def _fit(self, detection, track: Optional[Track], *, with_heading: bool = False):
    """A reliable hull fit for a detection, or None (C15).

    The centre, or `(centre, heading_deg)` with `with_heading`; the heading
    is None without a course prior to orient the length axis.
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

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 733-751</sub>

```python
def _measure(self, detection, track: Track, *, fitted: Optional[np.ndarray] = None) -> np.ndarray:
    """The Kalman measurement for a matched detection (C15).

    `centroid`: the centroid.  `hull_fit`: the centroid **plus the track's
    learned offset** to the fitted centre.  The offset is refreshed (a
    `TRACK_FIT_OFFSET_GAIN` blend) whenever a fit is reliable and held when
    it is not.  Feeding the fit directly made the measurement jump ~0.7 m
    whenever a sparse far cluster fell back to its centroid, which read as
    velocity, broke associations and made the stop test worse at range.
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

The measurement fed to the filter: the centroid (baseline), or with hull fitting, the centroid plus a
learned offset to the fitted centre, blended 50/50 with each new fit.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 753-760</sub>

```python
def _apply_dropout(self, detections):
    """Randomly discard detections (Study 2 axis)."""
    dets = list(detections)
    if self.dropout_p <= 0.0 or not dets:
        return dets
    keep = self.rng.random(len(dets)) >= self.dropout_p
    self.dropped_detections += int(len(dets) - int(keep.sum()))
    return [d for d, k in zip(dets, keep) if k]
```

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 762-765</sub>

```python
def _draw_velocity_noise(self) -> np.ndarray:
    if self.velocity_noise <= 0.0:
        return np.zeros(2, dtype=np.float64)
    return self.rng.normal(0.0, self.velocity_noise, size=2)
```

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 772-803</sub>

```python
def _associate(self, detections):
    """Greedy nearest-neighbour on the global distance matrix.

    Greedy rather than Hungarian: at three targets the two agree except in
    contrived geometries, and greedy keeps the association order stable and
    inspectable, which matters more here than optimality.
    """
    dets = list(detections)
    if not self.tracks or not dets:
        return [], dets

    # Association compares like with like: each track against the detection
    # as that track would measure it -- centroid plus its learned offset.
    centres = np.array([_centroid(d) for d in dets])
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
        matches.append((self.tracks[ti], dets[di]))
        used_t.add(ti)
        used_d.add(di)

    unmatched = [d for i, d in enumerate(dets) if i not in used_d]
    return matches, unmatched
```

**Greedy nearest-neighbour association:**

1. Compute the distance between every track's predicted position and every detection.
2. Take the pairs in order of increasing distance (`argsort` over the whole matrix), skipping any
   track or detection already used.
3. Stop at the first pair beyond the gate (0.70 m): every later pair is further.

The result is stable and easy to inspect, and at one target it agrees with the optimal assignment.

<sub>`static_dynamic_obstacles/src/tracking.py`, lines 805-824</sub>

```python
    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.confirmed]

    def dynamic_tracks(self) -> List[Track]:
        """Tracks that feed the target branch."""
        return [t for t in self.confirmed_tracks() if t.is_dynamic]

    def static_tracks(self) -> List[Track]:
        """Tracks whose returns continue to feed `c_t`."""
        return [t for t in self.confirmed_tracks() if not t.is_dynamic]


def _centroid(detection) -> np.ndarray:
    if isinstance(detection, Cluster):
        return np.asarray(detection.centroid, dtype=np.float64)
    return np.asarray(detection, dtype=np.float64)


def _points(detection) -> Optional[np.ndarray]:
    return detection.points if isinstance(detection, Cluster) else None
```

Confirmed, dynamic (the target branch) and static (left to the sector branch) tracks.

---

## 3. CPA, ship domain and risk (`cpa_cri.py`)

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 34-55</sub>

```python
def cpa(p_os, v_os, p_ts, v_ts) -> Tuple[float, float]:
    """Return (DCPA, TCPA) in metres and seconds.

    With relative position p = p_TS - p_OS and relative velocity v = v_TS - v_OS:

        TCPA = -(p . v) / |v|^2
        DCPA = |p + v * TCPA|

    TCPA > 0 means the CPA lies ahead; TCPA < 0 means it is already passed and
    the range is opening.  When the relative velocity vanishes the geometry is
    frozen, so the CPA is the current separation, now, and TCPA is 0.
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

With relative position p = p_TS − p_OS and relative velocity v = v_TS − v_OS, and both vessels
holding course and speed:

$$TCPA = -\frac{p\cdot v}{|v|^2},\qquad DCPA = |p + v\,TCPA|$$

A positive TCPA means the closest approach is ahead; a negative one means it has passed and the
range is opening. Without relative motion, the closest approach is now.

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 58-66</sub>

```python
def relative_bearing_deg(p_os, heading_os_deg: float, p_ts) -> float:
    """Bearing of the target from the own ship, relative to its heading.

    Returned in [0, 360): 0 is dead ahead, 90 is abeam to starboard.  This is
    the convention the encounter table in 01 section 5.3 is written in.
    """
    d = np.asarray(p_ts, dtype=np.float64) - np.asarray(p_os, dtype=np.float64)
    absolute = math.degrees(math.atan2(float(d[0]), float(d[1])))
    return (absolute - float(heading_os_deg)) % 360.0
```

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 69-75</sub>

```python
def heading_intersection_deg(heading_os_deg: float, heading_ts_deg: float) -> float:
    """Heading intersection angle CT, in [0, 360).

    CT near 180 means reciprocal courses (head-on); CT near 0 means the two are
    on the same course, which is the overtaking geometry.
    """
    return (float(heading_ts_deg) - float(heading_os_deg)) % 360.0
```

- `relative_bearing_deg`: the bearing α of the target from the own ship, relative to its heading,
  in [0°, 360°) (0 ahead, 90 abeam to starboard).
- `heading_intersection_deg`: CT, the target's heading minus the own ship's (180 reciprocal, 0 the
  same course).

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 81-97</sub>

```python
def domain_scale(bearing_deg: float, *, fore: float = cfg.DOMAIN_FORE,
                 aft: float = cfg.DOMAIN_AFT,
                 lateral: float = cfg.DOMAIN_LATERAL) -> float:
    """Radius of the asymmetric ship domain at a given relative bearing.

    A half-ellipse fore and a half-ellipse aft, sharing the lateral semi-axis,
    after Chun et al. as used by Waltz & Okhrin -- but compressed.  Their
    3*Lpp fore-aft is 4.71 m at LBP = 1.57 m, which does not fit a 10 m channel
    (`constants.py` section 8 carries the reasoning and the TODO).
    """
    a = math.radians(float(bearing_deg))
    # Body frame: +y is ahead, +x is starboard.
    ahead = math.cos(a)
    abeam = math.sin(a)
    longitudinal = fore if ahead >= 0.0 else aft
    denom = (ahead / longitudinal) ** 2 + (abeam / lateral) ** 2
    return float(1.0 / math.sqrt(denom)) if denom > 1e-12 else float(lateral)
```

The **ship domain** is two half-ellipses sharing the lateral semi-axis: 3.14 m ahead, 1.57 m astern,
1.25 m abeam. At bearing a, with the ahead and abeam components cos a and sin a, the radius is

$$R(a) = \Bigl[(\cos a / L)^2 + (\sin a / W)^2\Bigr]^{-1/2}$$

with L the fore or aft semi-axis and W the lateral one.

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 100-109</sub>

```python
def distance_to_domain(p_os, heading_os_deg: float, p_ts) -> float:
    """Range from the domain boundary to the target; 0 when inside.

    DCPA and the distance feature are both measured to the **domain**, not to
    the hull (01 section 5.2).
    """
    d = float(np.linalg.norm(np.asarray(p_ts, dtype=np.float64)
                             - np.asarray(p_os, dtype=np.float64)))
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    return max(0.0, d - domain_scale(bearing))
```

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 112-113</sub>

```python
def inside_domain(p_os, heading_os_deg: float, p_ts) -> bool:
    return distance_to_domain(p_os, heading_os_deg, p_ts) <= 0.0
```

The distance from the domain's boundary to the target (0 inside), and whether it is inside.

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 119-133</sub>

```python
def bow_crossing_factor(p_os, p_ts, heading_ts_deg: float, *,
                        gain: float = cfg.CRI_BOW_CROSSING_GAIN,
                        half_deg: float = cfg.CRI_BOW_CROSSING_HALF_DEG) -> float:
    """Inflate risk when the own ship sits across the target's bow.

    Crossing ahead of a vessel is more dangerous than crossing astern of it at
    the same distance, and COLREGs treats the two very differently.  A plain
    distance metric cannot see the difference.
    """
    bearing_os_from_ts = relative_bearing_deg(p_ts, heading_ts_deg, p_os)
    off_bow = abs((bearing_os_from_ts + 180.0) % 360.0 - 180.0)
    if off_bow >= float(half_deg):
        return 1.0
    # Linear taper from `gain` dead ahead to 1.0 at the edge of the arc.
    return float(1.0 + (float(gain) - 1.0) * (1.0 - off_bow / float(half_deg)))
```

Risk is raised when the own ship lies across the target's bow: ×1.3 dead ahead of it, tapering
linearly to ×1 at 45° off its bow. Crossing ahead is more dangerous than astern at the same
distance.

<sub>`static_dynamic_obstacles/src/cpa_cri.py`, lines 136-161</sub>

```python
def cri(p_os, v_os, heading_os_deg: float, p_ts, v_ts, heading_ts_deg: float) -> float:
    """Collision Risk Index in [0, 1].

        CR = 1                     if the TS is inside the OS ship domain
        CR = max(CR_CPA, CR_ED)    otherwise

    `CR_CPA` decays exponentially in DCPA and |TCPA|, with **different rates
    before and after** the CPA so risk falls away quickly once it is passed.
    `CR_ED` is the Euclidean-distance patch described in the module docstring.
    """
    if inside_domain(p_os, heading_os_deg, p_ts):
        return 1.0

    dcpa, tcpa = cpa(p_os, v_os, p_ts, v_ts)
    # DCPA is measured to the domain boundary, not to the hull (01 section 5.2).
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    dcpa_eff = max(0.0, dcpa - domain_scale(bearing))

    tcpa_scale = cfg.CRI_TCPA_SCALE_BEFORE if tcpa >= 0.0 else cfg.CRI_TCPA_SCALE_AFTER
    cr_cpa = math.exp(-dcpa_eff / cfg.CRI_DCPA_SCALE) * math.exp(-abs(tcpa) / tcpa_scale)
    cr_cpa *= bow_crossing_factor(p_os, p_ts, heading_ts_deg)

    distance = distance_to_domain(p_os, heading_os_deg, p_ts)
    cr_ed = math.exp(-distance / cfg.CRI_ED_SCALE)

    return float(min(1.0, max(cr_cpa, cr_ed)))
```

The **collision risk index** in [0, 1]:

- 1 if the target is inside the ship domain;
- otherwise the larger of:
  - $CR_{CPA} = e^{-DCPA_{eff}/4}\,e^{-|TCPA|/T}\times$ the bow factor, where $DCPA_{eff}$ is the
    DCPA less the domain radius, and T is 20 s before the closest approach and 6 s after, so the
    risk falls quickly once it has passed;
  - $CR_{ED} = e^{-d/5}$, with d the distance to the domain. This covers vessels on near-parallel
    courses, whose closest approach is far away in time although they are close now, the normal
    case in a channel.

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

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 53-83</sub>

```python
# Public class names, in the frozen one-hot order used by the observation.
CLASSES = cfg.ENCOUNTER_CLASSES
NONE, HEAD_ON, CROSSING, OVERTAKING, BEING_OVERTAKEN = CLASSES
CLASS_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Geometric sub-distinction, retained for 02 but NOT part of the one-hot.
SIDE_NONE = "none"
SIDE_STARBOARD = "starboard"
SIDE_PORT = "port"


# ---------------------------------------------------------------------------
# Angle helpers
# ---------------------------------------------------------------------------
def _wrap360(angle: float) -> float:
    return float(angle) % 360.0


def _in_arc(angle: float, lo: float, hi: float, widen: float = 0.0) -> bool:
    """Is `angle` inside the arc [lo, hi], walking clockwise from lo to hi?

    Handles wraparound, so `_in_arc(355, 350, 10)` is True.  `widen` grows the
    arc symmetrically at both ends, which is how the sticky hysteresis below
    keeps a held class from flickering at its own boundary.
    """
    lo = _wrap360(lo - widen)
    hi = _wrap360(hi + widen)
    a = _wrap360(angle)
    if lo <= hi:
        return lo <= a <= hi
    return a >= lo or a <= hi          # the arc crosses 0
```

- The class names, in the frozen one-hot order.
- The crossing side labels, which the reward needs but the observation does not.
- `_in_arc(angle, lo, hi, widen)` tests whether an angle lies on the clockwise arc from lo to hi,
  allowing for the wrap at 360° (350° to 10° contains 355°). `widen` enlarges the arc at both
  ends, for the hysteresis.

### 4.2 The classifier

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 89-144</sub>

```python
def classify(p_os, heading_os_deg: float, speed_os: float,
             p_ts, heading_ts_deg: float, speed_ts: float,
             *, widen: float = 0.0, sticky: Optional[str] = None) -> str:
    """Classify one encounter.  Pure: no state, no side effects.

    `widen` and `sticky` exist only for `EncounterClassifier`.  When `sticky`
    names a class, that class's angular bands are widened by `widen` degrees so
    a held classification survives small excursions across its own threshold.
    Callers wanting a plain geometric answer should pass neither.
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

    # --- Rule 13 first -----------------------------------------------------
    # Overtaking overrides the crossing rules ("notwithstanding anything
    # contained in the Rules of Part B, Sections I and II"), so it is tested
    # before them.  The CT bands are in fact disjoint from the crossing bands,
    # but the precedence should be structural rather than accidental.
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

    # --- Rule 14, head-on --------------------------------------------------
    if (_in_arc(alpha, 360.0 - bearing_half, bearing_half, w(HEAD_ON))
            and _in_arc(ct, 180.0 - ct_head_half, 180.0 + ct_head_half, w(HEAD_ON))):
        return HEAD_ON

    # --- Rule 15 crossing, collapsed under Rule 9(b) -----------------------
    # Both approach sides return the same class.  The own ship gives way either
    # way, so the observation does not need to distinguish them; 02 gets the
    # side from `crossing_side` when the passing-side term needs it.
    if _crossing_starboard(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING
    if _crossing_port(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING

    return NONE
```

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

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 147-150</sub>

```python
def _crossing_starboard(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the starboard bow, crossing left to right."""
    return (_in_arc(alpha, bearing_half, cfg.CROSSING_STBD_MAX_DEG, widen)
            and _in_arc(ct, 180.0 + ct_head_half, 292.5, widen))
```

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 153-156</sub>

```python
def _crossing_port(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the port bow, crossing right to left."""
    return (_in_arc(alpha, cfg.CROSSING_PORT_MIN_DEG, 360.0 - bearing_half, widen)
            and _in_arc(ct, cfg.OVERTAKING_CT_HALF_DEG, 180.0 - ct_head_half, widen))
```

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 159-176</sub>

```python
def crossing_side(p_os, heading_os_deg: float, p_ts, heading_ts_deg: float) -> str:
    """Which bow the target crosses from: "starboard", "port", or "none".

    The observation one-hot deliberately does **not** carry this -- Rule 9(b)
    makes the own ship give way either way, so the side is not a different
    obligation.  02's passing-side reward term does need it, which is why the
    geometric distinction is kept here rather than discarded.
    """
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

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 179-184</sub>

```python
def one_hot(name: str):
    """Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order."""
    import numpy as np
    vec = np.zeros(cfg.N_ENCOUNTER_CLASSES, dtype=np.float32)
    vec[CLASS_INDEX[name]] = 1.0
    return vec
```

### 4.3 Hysteresis: `EncounterClassifier`

<sub>`static_dynamic_obstacles/src/encounter.py`, lines 190-277</sub>

```python
class EncounterClassifier:
    """Holds a class per track until a different one has persisted.

    Two mechanisms, both from `constants.py` section 10:

    * **Sticky bands.**  The currently-held class is re-tested with its angular
      bands widened by `ENCOUNTER_BEARING_HYSTERESIS_DEG`, so a target sitting
      exactly on a threshold does not oscillate.
    * **Hold steps.**  A genuinely different class must persist for
      `ENCOUNTER_HOLD_STEPS` consecutive updates before it is adopted.

    State is keyed by track id, so slot re-use cannot leak one target's history
    into another's.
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
        """Steps between first sight and the first non-`none` class.

        A reported perception metric (04 section 7): classification latency and
        stability are part of the N1 evidence.
        """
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

Two mechanisms keep the class stable, with state kept per track:

- **sticky bands:** the class currently held is re-tested with its bands widened by 3°;
- **hold steps:** a different class must persist for 2 consecutive updates (0.8 s) before it is
  adopted.

It also records the **classification latency**: the step at which a track first received a class
other than none.

---

## 5. The COLREGs package (`colregs/`)

<sub>`static_dynamic_obstacles/src/colregs/__init__.py`, lines 22-43</sub>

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

The package re-exports the classifier from `encounter.py` (one definition of the bands) and the
context classes.

### 5.1 Geometry (`colregs/geometry.py`)

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 38-46</sub>

```python
def d_req(d_abeam: float = None) -> float:
    """Required separation for two identical vessels abeam, metres.

    `2 * d_abeam` -- each vessel keeps its own abeam domain clear, so a
    compliant pass leaves twice the abeam semi-axis between the two centres.
    Centre-to-centre, matching `cpa()` and the engagement gate.
    """
    d = cfg.DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    return 2.0 * d
```

The **required separation** of two identical vessels abeam: twice the abeam domain, 2.50 m, centre
to centre.

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 49-61</sub>

```python
def body_offset(p_from, heading_deg: float, p_to) -> Tuple[float, float]:
    """`p_to` in the body frame of a vessel at `p_from`, as (ahead, starboard).

    Headings are compass-style: 0 deg is +y and rotation is clockwise, so the
    forward unit vector is `(sin psi, cos psi)` and starboard is `(cos psi,
    -sin psi)`.
    """
    a = math.radians(float(heading_deg))
    dx = float(p_to[0]) - float(p_from[0])
    dy = float(p_to[1]) - float(p_from[1])
    ahead = dx * math.sin(a) + dy * math.cos(a)
    starboard = dx * math.cos(a) - dy * math.sin(a)
    return ahead, starboard
```

A point in a vessel's body frame: ahead = Δx sin ψ + Δy cos ψ, starboard = Δx cos ψ − Δy sin ψ.

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 64-98</sub>

```python
def cpa_products(p_os, v_os, heading_os_deg: float,
                 p_ts, v_ts, heading_ts_deg: float) -> dict:
    """DCPA, TCPA and the two geometry products evaluated *at* the CPA.

    `y_rel_cpa` is the lateral offset of the target from the own ship at the
    projected CPA, in the own ship's body frame, **positive when the target is
    to starboard**.  `beta_cpa` is the bearing of the own ship from the target
    at that same moment -- near zero means the own ship is crossing the
    target's bow.

    Both are evaluated at the constant-velocity projected CPA rather than now,
    consistently with DCPA and TCPA, because the question a passing-side term
    has to answer is which side the vessels *will* pass on.  A realised version
    measured at actual minimum range is a reported metric (02a section 6.3) and must
    not be fed back into the reward -- it only exists after the fact.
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

DCPA and TCPA, plus two quantities evaluated **at the projected closest approach**:

- `y_rel_cpa`: the target's lateral offset from the own ship then, positive to starboard. It says
  which side they will pass on;
- `beta_cpa`: the bearing of the own ship from the target then (near 0 means crossing its bow).

It also returns the present bearing, CT and range.

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 101-118</sub>

```python
def sigma_bow(beta_cpa_deg: float, beta_bow_deg: float = cfg.BETA_BOW_DEG) -> float:
    """Severity of crossing ahead, smooth in the bearing (02a section 6.3).

    ```
    sigma_bow = clip( (cos beta_CPA - cos beta_bow) / (1 - cos beta_bow), 0, 1 )
    ```

    1 when the own ship sits dead ahead of the target at the CPA, tapering to 0
    at the edge of the bow arc.  Deliberately smooth rather than a beam test:
    a step at 90 deg would put a discontinuity in the reward exactly where
    crossing geometries cluster.
    """
    cos_bow = math.cos(math.radians(float(beta_bow_deg)))
    denom = 1.0 - cos_bow
    if denom < 1e-9:
        return 0.0
    value = (math.cos(math.radians(float(beta_cpa_deg))) - cos_bow) / denom
    return float(np.clip(value, 0.0, 1.0))
```

The severity of crossing ahead of the target, smooth in the bearing:

$$\sigma_{bow} = \operatorname{clip}\!\left(\frac{\cos\beta_{CPA} - \cos 67.5°}{1 - \cos 67.5°},\ 0,\ 1\right)$$

It is 1 dead ahead of the target and 0 at the edge of its bow arc. A sharp beam test would put a
jump in the reward where crossing geometries cluster.

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 124-159</sub>

```python
def channel_room(path, polygon, s_from: float, s_to: float, cross_track: float,
                 *, samples: int = _ROOM_SAMPLES) -> Tuple[float, float]:
    """Beam-on distance to the channel limits, minimised over the passage.

    Returns `(d_bnd_stbd, d_bnd_port)` in metres, measured from the own ship's
    centre to the boundary polygon abeam, from the **map** -- ground truth,
    per `R-1`, because this is a physical fact about where the vessel fits.

    **Minimised over the along-path interval from now to the projected CPA**,
    not evaluated instantaneously.  The instantaneous value would let the agent
    commit to an alteration that fits where it starts and stops fitting before
    the CPA arrives, which is the manoeuvre Rule 8(b) exists to prevent.  While
    the corridor is a straight inset rectangle the two agree; 03's generator is
    what makes the distinction bite.

    The vessel's current cross-track offset is carried forward along the
    passage rather than assuming it returns to the path, so the room reported
    is the room available to a vessel where it actually is.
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

The distance from the own ship's centre to the channel's limits on each side, **minimised over the
passage from now to the closest approach**. Nine stations are sampled along the path, carrying the
present cross-track offset forward, and at each a ray is cast to starboard and to port. A turn that
fits now but not by the closest approach does not count (Rule 8(b)).

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 162-198</sub>

```python
def obstacle_room(path, points, s_from: float, s_to: float, cross_track: float,
                  *, pad: float = None) -> Tuple[float, float]:
    """Beam-on distance to perceived static obstacles on each side, over the passage.

    Fix 1 (2026-10-01, `ADMISSIBILITY_STATIC`): `channel_room` sees only the
    map boundary, so a static obstacle beside the passage never made the
    compliant turn inadmissible.  `points` are the static LiDAR returns (world
    frame; the tracked target's own returns removed, as the classical
    comparators do).  Each is placed on the path (arc length `s`, lateral offset
    positive to starboard); those along the passage from `s_from` to `s_to`,
    padded by half a hull length, limit the room on their side, measured from
    the own ship's present lateral station `cross_track`.  Returns
    `(d_stbd, d_port)` in metres, `inf` where nothing is in the way.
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
    nxt = np.clip(idx + 1, 0, len(ref) - 1)
    prv = np.clip(idx - 1, 0, len(ref) - 1)
    tan = ref[nxt] - ref[prv]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    off = pts - ref[idx]
    lateral = -(tan[:, 0] * off[:, 1] - tan[:, 1] * off[:, 0])     # positive to starboard
    d = lateral - float(cross_track)
    stbd = d[d > 0.0]
    port = -d[d < 0.0]
    return (float(stbd.min()) if stbd.size else float("inf"),
            float(port.min()) if port.size else float("inf"))
```

The same for perceived static obstacles beside the passage (an optional switch, off in the
baseline). Each point is placed on the path by its nearest vertex and lateral offset, and the
nearest points on each side within the passage limit the room.

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 201-205</sub>

```python
def usable_room(d_bnd: float, *, c_wall: float = None, breadth: float = None) -> float:
    """Room usable for an alteration: the beam-on distance less hull and margin."""
    c_wall = cfg.HEAD_ON_WALL_CLEARANCE if c_wall is None else float(c_wall)
    b = cfg.BREADTH if breadth is None else float(breadth)
    return float(d_bnd) - 0.5 * b - c_wall
```

<sub>`static_dynamic_obstacles/src/colregs/geometry.py`, lines 208-216</sub>

```python
def lateral_deficit(dcpa: float, d_required: float = None) -> float:
    """`Dy_req = max(0, d_req - DCPA)`: how much lateral offset is still owed.

    Zero when the projected pass already clears the required separation -- the
    case `02 section 3.2` calls the normal one in a channel, where Rule 9(a)
    compliance satisfies Rule 14 without any alteration at all.
    """
    d_required = d_req() if d_required is None else float(d_required)
    return max(0.0, d_required - float(dcpa))
```

The **admissibility predicate**:

$$\Delta y_{req} = \max(0,\ d_{req} - DCPA),\qquad r_{stbd} = d_{bnd,stbd} - B/2 - c_{wall}$$

The starboard turn is admissible when $r_{stbd} \ge \Delta y_{req}$, and likewise to port. A pass
already clear of the required separation needs no alteration at all.

### 5.2 The encounter context (`colregs/context.py`)

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 44-78</sub>

```python
# Engagement states (02a section 6.1).
IDLE = "idle"
ENGAGED = "engaged"
CLEARING = "clearing"

# The three classes that carry a give-way obligation.  `being_overtaken` is
# stand-on; `none` is nothing.
GIVE_WAY_CLASSES = (enc.HEAD_ON, enc.CROSSING, enc.OVERTAKING)

# `02 section 3.2`'s precedence table, as a lookup rather than as branching.  **This
# single field is the mechanism that prevents the `02 section 4.2` implementation
# trap** -- overtaking requires a PORT turn, so there is no global "port turns
# are penalised" constant anywhere in this tree, and nothing to miscode.
_TURN_SENSE = {
    enc.HEAD_ON: +1,          # alter to starboard, subject to width
    enc.CROSSING: +1,         # from starboard; -1 from port (A17): pass astern, never ahead
    enc.OVERTAKING: -1,       # pass to PORT of the target, then regain starboard
    enc.BEING_OVERTAKEN: 0,   # hold course and speed
    enc.NONE: 0,
}


def compliant_turn_sense(encounter_class: str, crossing_side: str = enc.SIDE_NONE) -> int:
    """`+1` starboard, `-1` port, `0` no alteration required (02a section 2.1).

    **A17 (decided): a crossing's sense depends on the side it crosses from.**
    S3 keeps the own ship give-way either way, and giving way to a crossing
    vessel means passing astern of it.  From starboard that is a starboard turn;
    from port it is a port turn.  A starboard turn there carries the own ship
    along the target's track: run 2 collided in 0.75 of port crossings at
    DCPA > 1.4 m doing exactly that, because `v_port` paid for it.
    """
    if encounter_class == enc.CROSSING and crossing_side == enc.SIDE_PORT:
        return -1
    return int(_TURN_SENSE.get(encounter_class, 0))
```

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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 81-216</sub>

```python
@dataclass
class EncounterContext:
    """Everything the reward, the observation and the metrics need about one target."""

    track_id: int

    # --- perceived: feeds the observation AND the COLREGs gating -----------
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
    # Both measured to the ship domain rather than to the hull (01 section 5.2), and
    # both perceived.  Held here so `observation.slot_features` is a pure
    # function of the context and cannot drift from the reward's view of the
    # same encounter.
    d_domain: float = float("inf")     # range from the domain boundary to the TS
    dcpa_domain: float = float("inf")  # DCPA less the domain radius at the bearing
    v_rel: float = 0.0                 # relative speed magnitude, m/s
    # The A18 stop test's view at close range (F66): range, bearing and
    # heading-intersection from the hull-fitted centre and axis.  None beyond
    # `STOP_TEST_FIT_RANGE_M`, or without a fit, when the track's own values are used.
    stop_rng: Optional[float] = None
    stop_alpha: Optional[float] = None
    stop_ct: Optional[float] = None
    # Own-ship surge when the context was built: where the braking path of
    # the A23 stop test starts from.
    u_own: float = 0.0

    # --- latched on engagement --------------------------------------------
    state: str = IDLE
    psi_engage: float = 0.0            # OS heading when the encounter engaged, deg
    u_engage: float = 0.0              # OS surge when it engaged, m/s
    t_engage: int = -1                 # step index at engagement
    compliant_turn_sense: int = 0

    # --- admissibility: from the map, ground truth ------------------------
    a_stbd: bool = True
    a_port: bool = True
    r_stbd: float = float("inf")
    r_port: float = float("inf")
    d_bnd_stbd: float = float("inf")
    d_bnd_port: float = float("inf")
    dy_req: float = 0.0
    a_req: float = 0.0
    admissibility_known: bool = False

    # --- path reference (`R-8`) -------------------------------------------
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- ground truth: safety terms and metrics only ----------------------
    d_ts_true: float = float("inf")
    dcpa_true: float = float("inf")
    cls_true: str = enc.NONE
    crossing_side: str = enc.SIDE_NONE

    # --- gates ------------------------------------------------------------
    rho: float = 0.0                   # proximity gate, [0, 1]
    rho_latched: float = 0.0           # F88: the largest rho since engagement
    engaged: bool = False
    in_extremis: bool = False

    @property
    def turn_admissible(self) -> bool:
        """Is the *compliant* alteration for this class admissible?

        `A_stbd` for head-on and crossing, `A_port` for overtaking (02a section 6.6).
        Read off `compliant_turn_sense` rather than off the class name, which
        keeps the `02 section 4.2` trap closed in one more place.
        """
        if self.compliant_turn_sense > 0:
            return bool(self.a_stbd)
        if self.compliant_turn_sense < 0:
            return bool(self.a_port)
        return True

    @property
    def misclassified(self) -> bool:
        """Perceived class differs from the true one.

        `04 section 6` names turning the wrong way after a misclassification as the
        failure that matters, so it is counted rather than inferred.
        """
        return self.cls != self.cls_true

    @property
    def gives_way(self) -> bool:
        return self.cls in GIVE_WAY_CLASSES

    @property
    def dcpa_if_stopped(self) -> float:
        """The target's closest approach if the own ship stopped now, perceived.

        A18 evaluated this with the own ship stationary where it is.  **A23
        (decided, option 1)** evaluates it along the own ship's braking path --
        the safety layer latch's full astern from its present surge `u_own`, then
        stopped (`stopping.dcpa_over_stop`).  At `u_own` below the stop speed
        the two agree exactly.
        """
        import stopping
        # F66 (C15): at close range the stop test can read the hull-fitted
        # centre and axis instead of the centroid track.
        use_fit = self.stop_rng is not None
        return stopping.dcpa_over_stop(
            self.stop_rng if use_fit else self.rng,
            self.stop_alpha if use_fit else self.alpha,
            self.stop_ct if use_fit else self.ct,
            self.speed_ts, self.u_own)

    @property
    def dcpa_if_slowed(self) -> float:
        """The target's closest approach if the policy itself slowed now (F68).

        The same test as `dcpa_if_stopped`, on the policy's own slowdown -- a
        coast at the propulsion floor, with no reverse -- rather than the
        supervisor's full astern.  This is what R-2's carve-out and the Rule 8
        alteration credit ask about: whether *the agent's* slowdown helps.
        """
        import stopping
        return stopping.dcpa_over_stop(self.rng, self.alpha, self.ct,
                                       self.speed_ts, self.u_own, mode="coast")

    @property
    def slowdown_clears(self) -> bool:
        """Would the policy's own slowdown let the target pass clear?  (F68)"""
        return self.dcpa_if_slowed >= cfg.ESTOP_CLEAR_DCPA_M

    @property
    def stop_clears(self) -> bool:
        """Would stopping, alone, let the target pass clear?  (A18)"""
        return self.dcpa_if_stopped >= cfg.ESTOP_CLEAR_DCPA_M
```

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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 233-249</sub>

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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 264-307</sub>

```python
def update(self, *, tracks: Sequence, p_os, v_os, heading_os_deg: float,
           u_os: float = 0.0, r_path: float = 0.0,
           path=None, boundary_polygon=None,
           s_along: Optional[float] = None, cross_track: float = 0.0,
           true_targets: Sequence = (), open_water: bool = False,
           advance_clock: bool = True, static_points=None) -> Dict[int, EncounterContext]:
    """Build this step's contexts.  Returns `{track_id: EncounterContext}`.

    `path`, `boundary_polygon` and `s_along` are what the admissibility
    predicate needs.  When any is absent -- a unit test exercising only the
    perceived half, or `R-10`'s open-water benchmark variant -- the
    predicate degrades to "no lateral constraint", and
    `admissibility_known` records that it did, so a permissive answer can
    never be mistaken for a measured one.
    """
    if advance_clock:
        self.step_index += 1
    self.static_points = static_points       # fix 1 (`ADMISSIBILITY_STATIC`)

    speed_os = float(np.linalg.norm(np.asarray(v_os, dtype=np.float64)))
    d_required = geo.d_req()

    live = {t.id for t in tracks}
    for tid in [tid for tid in list(self._latch) + list(self._held_adm)
                if tid not in live]:
        self.forget(tid)

    # A19: the encounter is classified against the course being kept, not
    # the momentary heading, so the own ship's alteration cannot re-label it.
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

Builds this step's contexts:

1. Latches of tracks that no longer exist are forgotten.
2. **The class is judged against the path's course, not the momentary heading** (decision A19), so
   the own ship's compliant alteration cannot re-label the encounter.
3. For each track: build the context, attach the admissibility, advance the engagement state, attach
   the gates.

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 309-328</sub>

```python
def attach_truth(self, *, tracks: Sequence, p_os, v_os,
                 heading_os_deg: float, true_targets: Sequence,
                 path=None, s_along: Optional[float] = None) -> None:
    """Attach diagnostics using the physical own-ship pose and velocity.

    Call after ``update(..., true_targets=())`` when perception and physical
    state differ.  Pairing still uses each perceived track's position, but
    all ``*_true`` geometry uses physical own-ship and target states.  This
    never changes the perceived obligation or any policy input.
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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 331-348</sub>

```python
@staticmethod
def _path_heading(path, s_along, heading_os_deg: float) -> float:
    """The reference path's course at the own ship, degrees (A19).

    **A19 (decided, option 1).**  Classifying against the instantaneous
    heading let the own ship's compliant starboard alteration move a head-on
    out of its band and re-label it a crossing from port, which A17 then
    paid to turn back toward: 67 % of the run 2 model's head-on episodes
    latched a port sense (F55).  The path tangent is the course the own ship
    is keeping, and an alteration does not move it.  Without a path --
    `R-10`'s open water, or a unit test of the perceived half -- the
    instantaneous heading is all there is.
    """
    if path is None or s_along is None:
        return float(heading_os_deg)
    idx = int(np.clip(np.searchsorted(path.s, float(s_along)), 0, len(path.points) - 1))
    tangent = path.tangent(idx)
    return float(np.degrees(np.arctan2(float(tangent[0]), float(tangent[1]))) % 360.0)
```

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 350-389</sub>

```python
def _build(self, track, p_os, v_os, heading_os_deg, speed_os, u_os,
           r_path, true_targets, d_required,
           heading_cls_deg: Optional[float] = None) -> EncounterContext:
    p_ts = track.position
    v_ts = track.velocity
    heading_ts = track.course_deg
    # Class and side from the kept course (A19); CPA products from the real
    # heading and velocity, which is what the collision geometry is.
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

Classifies (with hysteresis) against the path course, computes the CPA products from the real
heading and velocities, and fills the perceived fields: risk, domain distances, relative speed and
crossing side.

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 391-411</sub>

```python
@staticmethod
def _attach_stop_view(ctx, track, p_os, heading_os_deg: float) -> None:
    """F66 (C15): the stop test's close-range view from the hull fit.

    Only the stop test reads it.  Feeding the fit into the track state
    (F64) cut close-range error but, as a time-varying correction, read as
    velocity at engagement range; a view that only a boolean test consumes
    has no such effect.
    """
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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 414-442</sub>

```python
def _attach_truth(self, ctx, p_ts, p_os, v_os, heading_os_deg, speed_os,
                  true_targets) -> None:
    """Pair the track with the nearest true target: the physical facts.

    Attributed by proximity rather than by list index, for the same reason
    the perception metrics are: a static return promoted to a dynamic track
    by pose drift is a false positive, and pairing it with a real target by
    position in a list would quietly launder that into the ground truth.
    Unpaired tracks keep their `inf` defaults, so a safety term reading them
    contributes nothing rather than something wrong.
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

Pairs the track with the **nearest** true target within one hull length. Pairing by list position
would quietly turn a phantom track into the real target. An unpaired track keeps infinite true
values, so a safety term reading them adds nothing.

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 445-480</sub>

```python
def _attach_admissibility(self, ctx, path, polygon, s_along, cross_track,
                          u_os, open_water, d_required) -> None:
    ctx.dy_req = geo.lateral_deficit(ctx.dcpa, d_required)
    ctx.a_req = float(np.clip(ctx.dy_req / d_required, 0.0, 1.0))

    if open_water or path is None or polygon is None or s_along is None:
        # `R-10`: with no boundary there is no lateral constraint, both
        # alterations are admissible and the room is unbounded.
        ctx.a_stbd = ctx.a_port = True
        ctx.r_stbd = ctx.r_port = float("inf")
        ctx.d_bnd_stbd = ctx.d_bnd_port = float("inf")
        ctx.admissibility_known = bool(open_water)
        return

    # The passage over which the room is minimised: from here to the
    # projected CPA.  Once the CPA is behind, the interval collapses to the
    # present station, which is the right answer -- there is no future
    # passage left to fit into.
    run = max(0.0, float(ctx.tcpa)) * max(float(u_os), 0.0)
    d_stbd, d_port = geo.channel_room(path, polygon, float(s_along),
                                      float(s_along) + run, float(cross_track))
    ctx.d_bnd_stbd, ctx.d_bnd_port = d_stbd, d_port
    ctx.r_stbd = geo.usable_room(d_stbd)
    ctx.r_port = geo.usable_room(d_port)
    # Fix 1 (2026-10-01): perceived static obstacles bound the room too, so a
    # compliant turn blocked by one is inadmissible -- the context says so,
    # and R-2 / the Rule 8 credit pay for slowing.  Off unless switched on.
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

1. The deficit $\Delta y_{req}$, and $a_{req} = \Delta y_{req}/d_{req}$.
2. Without a boundary (open water), both turns are admissible.
3. Otherwise: the passage runs from here over TCPA × surge; the channel room is minimised over it
   (and the obstacle room, if switched on); and each side's usable room is compared with the
   deficit, through the hysteresis below.

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 482-499</sub>

```python
def _hysteretic(self, track_id: int, side: str, margin: float) -> bool:
    """Latch admissibility across a +/-`band` metre dead zone on the margin.

    Without it a vessel holding station at the width where a manoeuvre just
    fits would flip `A_stbd` every step, and `v_r8` would alternate between
    counting the turn and not counting it -- so the Rule 8 obligation would
    appear and vanish at the exact geometry Study 1 is trying to resolve.
    """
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

A ±0.15 m dead band on the margin (room − deficit): admissible above +0.15 m, inadmissible below
−0.15 m, unchanged in between. Without it, a vessel exactly at the width where a turn just fits
would flip the answer every step.

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 502-564</sub>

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
        # **A20 (decided, option 1): no re-engagement on a class switch.**
        # COLREGs decides the situation when risk of collision first
        # develops.  Re-deciding it whenever a different class persisted for
        # `N_SWITCH_STEPS` let close-range bearing drift and tracker course
        # noise turn a head-on into a crossing from port at a median 3.6 m,
        # and, since A17, flip the turn sense (F56).  The class, side and
        # sense latched at engagement stand until the encounter clears.

    elif state == CLEARING:
        # Clearing is a confirmation window, not a grace period in which
        # the vessel may turn back into the encounter without obligation.
        # Require continuous safe geometry.  If risk returns, restore the
        # original latch rather than reclassifying from close-range angles
        # or resetting the heading/speed against which action is judged.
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
        # A20: the latched class is *the* class while the encounter is
        # engaged or clearing, so the observation's one-hot and every
        # reward gate still read one field (01 section 5.3).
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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 566-579</sub>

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

<sub>`static_dynamic_obstacles/src/colregs/context.py`, lines 582-596</sub>

```python
def _attach_gates(self, ctx, d_required) -> None:
    # `rho_t` -- the proximity gate every COLREGs severity multiplies by.
    # At a compliant pass (DCPA = d_req) it reads 0.33, but every severity
    # is zero there, so nothing accrues at the geometry the agent is being
    # asked to produce.
    ctx.rho = float(np.clip(1.0 - ctx.dcpa / (self.kappa_eng * d_required), 0.0, 1.0))
    # F88: remember the risk the encounter reached, so a manoeuvre that opens
    # DCPA cannot lower the weight of its own violation.  Reset with the latch.
    latch = self._latch.get(ctx.track_id) if ctx.engaged else None
    if latch is not None:
        latch["rho_max"] = max(float(latch.get("rho_max", 0.0)), ctx.rho)
        ctx.rho_latched = latch["rho_max"]
    else:
        ctx.rho_latched = ctx.rho
    ctx.in_extremis = bool(ctx.dcpa < d_required and 0.0 <= ctx.tcpa < self.t_extremis)
```

- **ρ**, the proximity gate every COLREGs severity is multiplied by:
  $\rho = \operatorname{clip}(1 - DCPA/(1.5\,d_{req}),\ 0,\ 1)$.
- Its **peak since engagement**, so a manoeuvre that opens the DCPA cannot lower the weight of its
  own violation.
- **In extremis:** DCPA below $d_{req}$ and the closest approach under 5 s away.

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

<sub>`static_dynamic_obstacles/src/observation.py`, lines 54-86</sub>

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

<sub>`static_dynamic_obstacles/src/observation.py`, lines 110-126</sub>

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

<sub>`static_dynamic_obstacles/src/observation.py`, lines 128-147</sub>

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

`observation_space` declares each branch's shape and limits for Gymnasium: [0, 1] for the lidar and
boundary branches, [−1, 1] for the others. The total is 70 at one slot.

### 6.2 Features

<sub>`static_dynamic_obstacles/src/observation.py`, lines 153-185</sub>

```python
def slot_features(ctx: EncounterContext) -> np.ndarray:
    """The 16 values for one occupied slot, in the frozen order.

    **A pure read of the `EncounterContext`.**  Until T4 this recomputed the
    bearing, the CPA products and the risk from the track, which meant the
    observation and the reward each derived the same encounter from the same
    inputs by their own route.  01 section 5.3 asks for one module and two consumers;
    two consumers computing the same thing separately satisfies the letter of
    that and not the point of it -- they would diverge at a threshold eventually,
    and the agent would be penalised for a role it was never shown.

    Angles go in as sin/cos so the wraparound at +/-180 deg is not a
    discontinuity the network has to learn around.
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

A pure read of the encounter context, in the frozen order, with the scalings above. The observation
does not recompute the encounter.

<sub>`static_dynamic_obstacles/src/observation.py`, lines 188-207</sub>

```python
def context_features(ctx: EncounterContext, heading_os_deg: float,
                     u: float, step_index: int) -> np.ndarray:
    """Observable memory of the same obligation the reward reads.

    Only perceived state, known map geometry and retained encounter history
    enter this branch.  Ground-truth target fields never enter policy inputs.
    """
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

The encounter memory the reward also reads, so the policy can see the obligation it is scored on.
The heading and speed changes and the age count only while the encounter is latched. Only perceived
state, the map and the encounter history enter; no ground truth.

### 6.3 Slots

<sub>`static_dynamic_obstacles/src/observation.py`, lines 213-270</sub>

```python
class SlotManager:
    """Maps track ids to fixed observation slots, holding assignments stable.

    At `N_MAX_TARGETS = 1` this reduces to "the first track acquired keeps the
    slot until it is lost".  The contention path below is the extension hook
    (S1) and is not exercised in the two-vessel scope.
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
        """Assign slots for this step and return {track_id: slot}.

        Held assignments survive; free slots go to the highest-risk unassigned
        targets; a full board is contested only when a newcomer out-ranks the
        weakest occupant.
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

Assigns tracks to the fixed slots and keeps each assignment until the track is lost, so the
observation changes only at real events. With one slot this is "the first target acquired keeps the
slot". The rest is a hook for several targets: free slots go to the highest-risk targets, and a full
board is contested only by a riskier newcomer.

### 6.4 Assembly

<sub>`static_dynamic_obstacles/src/observation.py`, lines 293-297</sub>

```python
def __init__(self, n_slots: int = cfg.N_MAX_TARGETS) -> None:
    self.slots = SlotManager(n_slots)
    self.contexts = ContextManager()
    self.n_slots = int(n_slots)
    self._last: Dict[int, EncounterContext] = {}
```

The builder **owns** the context manager, and the reward reads the contexts back from it. The
observation cannot be built without the contexts, so the reward always sees exactly the ones the
observation used.

<sub>`static_dynamic_obstacles/src/observation.py`, lines 304-333</sub>

```python
@property
def encounters(self):
    """The hysteretic classifier, for callers that held a reference to it."""
    return self.contexts.classifier

@property
def encounter_contexts(self) -> Dict[int, EncounterContext]:
    """`{track_id: EncounterContext}` as of the last `build`.

    The reward's only input about the targets.  Returned by reference, not
    copied: the contexts are read within the same step they were built and
    copying eight floats per target per step to protect against a mutation
    nobody makes is not a trade worth making.
    """
    return self._last

@property
def encounter_classes(self) -> Dict[int, str]:
    """`{track_id: class}` as of the last `build`."""
    return {tid: ctx.cls for tid, ctx in self._last.items()}

@property
def crossing_sides(self) -> Dict[int, str]:
    """`{track_id: "port"|"starboard"|"none"}` as of the last `build`.

    Not in the observation -- Rule 9(b) makes the own ship give way from
    either side, so the side is not a different obligation -- but 02a section 6.4's
    passing-side term needs the geometry.
    """
    return {tid: ctx.crossing_side for tid, ctx in self._last.items()}
```

<sub>`static_dynamic_obstacles/src/observation.py`, lines 335-387</sub>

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
    for tid, slot in assignment.items():
        slot_block[slot] = slot_features(contexts[tid])
        context_block[slot] = context_features(
            contexts[tid], heading_os_deg, u, self.contexts.step_index)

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

1. Build this step's contexts.
2. Assign the slots by risk.
3. Fill each occupied slot's target and context features; empty slots stay zero (presence 0).
4. Assemble the branches:
   - `ego`: u / (2 U_REF), v / (2 U_REF), r / 180°/s, each clipped to [−1, 1];
   - `path`: the cross-track error over the normalising width, and the course and look-ahead course
     errors over 180°;
   - `context`: the context features plus the previous **executed** action, clipped to [−1, 1].

<sub>`static_dynamic_obstacles/src/observation.py`, lines 390-401</sub>

```python
def split_target(target) -> tuple:
    """Split the `target` branch into (slot features, presence bits).

    The single place that knows the layout, so the environment, the features
    extractor and any analysis script all agree.
    """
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

<sub>`static_dynamic_obstacles/src/features_extractor.py`, lines 40-47</sub>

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

A multilayer perceptron: linear layers with ReLU activations (max(0, x)), including after the output
layer.

<sub>`static_dynamic_obstacles/src/features_extractor.py`, lines 58-94</sub>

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
    # One encoder applied to every slot -- the weight sharing that makes the
    # multi-vessel extension a retrain rather than a redesign.
    self.slot_encoder = _mlp(
        self.n_features + (CONTEXT_FEATURES if self.has_context else 0),
        slot_hidden, slot_embed)
```

Checks the observation widths, works out the number of slots, and builds the two encoders. The
output size is 128 + 32 × the number of slots: 160.

<sub>`static_dynamic_obstacles/src/features_extractor.py`, lines 96-121</sub>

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

    # Gate the slot's inputs before encoding, so an absent target cannot
    # reach the encoder at all.  Gating only the output would still let the
    # bias terms of an empty slot contribute.
    embedded = self.slot_encoder(slots * presence) * presence
    target_feat = embedded.reshape(embedded.shape[0], -1)

    return torch.cat([scene_feat, target_feat], dim=1)
```

1. The scene inputs are concatenated and encoded.
2. The target branch is reshaped into slots, and the presence bit read.
3. Each slot is joined with its context features.
4. The slot inputs are multiplied by the presence bit **before** encoding, and the output again
   after. Gating only the output would still let the encoder's bias terms leak an empty slot through.
5. The scene and slot features are concatenated.

<sub>`static_dynamic_obstacles/src/features_extractor.py`, lines 124-132</sub>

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
