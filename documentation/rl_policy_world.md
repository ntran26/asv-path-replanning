<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_world.md; edit the template, not this file. -->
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

## Contents

1. Concepts
2. The reference path (`path.py`)
3. The navigable geometry (`corridor.py`)
4. The target vessel (`targets.py`)
5. Static panels (`obstacles.py`)
6. The scenario generator (`scenario.py`)
7. Feasibility checks (`feasibility.py`, `feasibility_st.py`)
8. The nominal encounter (`nominal.py`)
9. Glossary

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

<sub>`static_dynamic_obstacles/src/path.py`, lines 19-37</sub>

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

- `wrap180` maps an angle into [−180°, 180°).
- `bearing_deg` is the compass bearing from one point to another: atan2(Δx, Δy), 0° = +y,
  clockwise.
- `PathState` holds where the vessel sits relative to the path:
  - the nearest path point;
  - the **cross-track error** (positive to **starboard** of the path);
  - the course error;
  - the look-ahead point and its course error;
  - the continuous arc length s.

### 2.1 `ReferencePath`

<sub>`static_dynamic_obstacles/src/path.py`, lines 43-51</sub>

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

The path is a polyline of float32 points. `s` holds the cumulative arc length at each point. The
look-ahead distance is a quarter of the path length, at least 2 m.

<sub>`static_dynamic_obstacles/src/path.py`, lines 56-69</sub>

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

The unit direction of the path at a point, by **central difference** (the points either side). The
end points use one-sided differences.

<sub>`static_dynamic_obstacles/src/path.py`, lines 71-99</sub>

```python
def curvature(self, idx: int) -> float:
    """Signed path curvature at a vertex, 1/m.  **Positive = to starboard.**

    Menger curvature over the three vertices centred on `idx`, signed so it
    matches the vessel's yaw-rate convention (`r > 0` is a starboard turn).
    A straight path returns 0.

    The sign comes from the cross product of the two segment vectors: in
    this frame (+y north, +x east, headings clockwise) a starboard turn
    rotates the tangent from +y toward +x, which gives a *negative* cross
    product -- hence the negation.
    """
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

**Menger curvature**: the curvature of the circle through three consecutive points a, b, c is

$$\kappa = \frac{2\,(\vec{ab}\times\vec{bc})}{|ab|\,|bc|\,|ac|}$$

It is negated so that a starboard turn is positive, matching the yaw-rate sign. Values below
10⁻⁴ 1/m are set to zero, because float32 rounding on a straight path leaves about 2·10⁻⁵ of noise.

<sub>`static_dynamic_obstacles/src/path.py`, lines 101-113</sub>

```python
def yaw_rate_for_tracking(self, idx: int, speed: float) -> float:
    """Yaw rate required to follow the path at `speed`, rad/s.

    `r_path = u * kappa` (02b T3).  02a `R-8` measures every yaw-based
    COLREGs term as `r - r_path`, so that following a channel which bends to
    port is not scored as an evasive port turn -- which is what withdrew
    `R-3` and removed the unwinnable state it was patching.

    Returns rad/s to match `r_ref = 0.20 rad/s` in 02a section 6.2.  Note the
    environment reports its own yaw rate in **degrees** per second; `info`
    emits both in rad/s so the difference cannot be taken in mixed units.
    """
    return float(speed) * self.curvature(idx)
```

The yaw rate needed to follow the path at a given speed, $r_{path} = u\,\kappa$. The COLREGs
penalties use $r - r_{path}$, so following a bend is never scored as an evasive turn.

<sub>`static_dynamic_obstacles/src/path.py`, lines 115-151</sub>

```python
def arclength(self, x: float, y: float, closest_idx: int = None) -> float:
    """Continuous along-path arclength at the vessel's projection, m.

    **`self.s[closest_idx]` is not good enough for `r_prog`.**  The vertex
    spacing is ~0.2 m and a step at cruise covers ~0.11 m, so the nearest
    vertex advances on some steps and not others.  The increment would then
    be 0 or 0.2 m rather than a smooth 0.11, `r_prog` would alternate
    between 0 and its clip, and 02a section 10.4 test 3 -- the direct test of
    `R-9`'s telescoping claim -- would fail for a purely numerical reason.

    Projecting onto the two segments adjacent to the nearest vertex and
    taking the better fit gives an arclength that advances smoothly with the
    vessel, so the sum telescopes exactly.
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

The **continuous** arc length at the vessel's projection onto the path. The nearest vertex alone
would not do: vertices are about 0.2 m apart and a step at cruise covers about 0.11 m, so the
nearest vertex would advance on some steps and not others, and the progress reward would jump. The
vessel is projected onto the two segments next to the nearest vertex, and the better fit is kept.
The projection parameter on a segment from a with direction d is
$t = \operatorname{clip}\bigl((p - a)\cdot d / |d|^2,\ 0,\ 1\bigr)$.

<sub>`static_dynamic_obstacles/src/path.py`, lines 153-164</sub>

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

- `left_normal` is the tangent rotated a quarter turn to port.
- `index_at_frac` and `frame_at_frac` give the point, tangent and normal at a fraction of the path
  length.

<sub>`static_dynamic_obstacles/src/path.py`, lines 166-205</sub>

```python
def project(self, x: float, y: float, course_deg: float) -> PathState:
    """Locate the vessel on the path and compute the tracking errors."""
    pos = np.array([x, y], dtype=np.float32)
    distances = np.linalg.norm(self.points - pos, axis=1)
    closest_idx = int(np.argmin(distances))

    tangent = self.tangent(closest_idx)
    offset = pos - self.points[closest_idx]
    cross_z = float(tangent[0] * offset[1] - tangent[1] * offset[0])
    # Positive to STARBOARD -- the textbook LOS convention (02b C4).
    #
    # Paper 2 used positive-to-port, which its own `verify_los_apf.py`
    # flagged as non-standard.  Flipped here because this paper's
    # contribution is COLREGs *geometry*: 02a section 6.4's passing-side term has
    # two opposite branches keyed on the sign of the lateral offset
    # (head-on penalises one, overtaking the other), and carrying a
    # non-standard lateral sign through them invites exactly the class of
    # error the paper is about.
    #
    # `cross_z > 0` means the vessel lies to the LEFT of the path tangent,
    # hence the negation.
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

1. It finds the nearest path point.
2. **Cross-track error:** the sign comes from the 2-D cross product of the tangent and the offset
   from the path. A positive cross product means the vessel is to the **left** (port) of the path,
   so the sign is flipped: positive is starboard, the usual line-of-sight guidance convention
   (Paper 2 used the opposite).
3. **Course error:** the path course minus the vessel's course, wrapped.
4. **Look-ahead:** the point one look-ahead distance further along, and the bearing error to it.
5. The continuous arc length.

### 2.2 Building points

<sub>`static_dynamic_obstacles/src/path.py`, lines 208-213</sub>

```python
def straight_points(start_x: float, start_y: float, goal_x: float, goal_y: float) -> np.ndarray:
    n = max(40, int(np.hypot(goal_x - start_x, goal_y - start_y) * 5.0))
    return np.column_stack((
        np.linspace(start_x, goal_x, n, dtype=np.float32),
        np.linspace(start_y, goal_y, n, dtype=np.float32),
    )).astype(np.float32)
```

At least 40 points, about 5 per metre, spaced evenly from start to goal.

<sub>`static_dynamic_obstacles/src/path.py`, lines 216-239</sub>

```python
def curved_points(start_x: float, start_y: float, goal_x: float, goal_y: float,
                  map_width: float, map_height: float) -> np.ndarray:
    """Quadratic Bezier with a randomly offset control point.

    Only reachable with path_mode "curve"/"mixed"; the published runs use
    straight reference paths.
    """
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

A quadratic Bézier curve, $B(t) = (1 - t)^2 P_0 + 2(1 - t)\,t\,C + t^2 P_1$, with the control point C
offset sideways at random. It is unused in Paper 3 (straight paths only).

---

## 3. The navigable geometry (`corridor.py`)

### 3.1 Three geometries

| Polygon | Role | Seen by the LiDAR? |
| --- | --- | --- |
| Corridor (or basin leg area) | hard constraint for the own ship; leaving it ends the episode | no: it is a map |
| Basin envelope | the physical water, 10 m × 25 m | no |
| Facility walls | the room, 1.5 m beyond the basin | yes, then gated out |

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 64-77</sub>

```python
STATION_SPACING_M = 0.05

# **The boundary polygon is decimated, and it has to be.**  The centreline is
# sampled at 5 cm because `r_path` differentiates it twice and needs the
# resolution; the *polygon* does not.  Every consumer of the boundary iterates
# its edges -- 720 gated beams, 7 boundary rays, 9 channel-room raycasts per
# target, the hull containment test -- so a 1000-vertex polygon made the
# environment 250x slower than the four-corner rectangle it replaced and dropped
# it to 7 steps/s.
#
# At 0.5 m spacing a 10 m bend radius is represented to within 3 mm, which is
# two orders below the 0.25 m basin margin and four below anything the reward
# measures.
POLYGON_SPACING_M = 0.5
```

The centreline is sampled every 5 cm, fine enough to differentiate twice. The **polygon** is thinned
to 0.5 m spacing, because every consumer iterates its edges (720 gated beams, the boundary rays,
hull tests). At full resolution the environment ran 250 times slower.

### 3.2 The `Corridor` class

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 80-115</sub>

```python
@dataclass
class Corridor:
    """A navigable channel: centreline, width profile, and what they imply."""

    centre: np.ndarray                  # (N, 2) centreline stations
    width: np.ndarray                   # (N,) channel width at each station
    s: np.ndarray                       # (N,) arclength along the centreline
    bend_deg: float = 0.0               # realised total heading change
    bend_requested_deg: float = 0.0     # before the basin clamp (F25)
    offset_frac: float = 0.0            # reference-path offset, +ve to starboard
    basin: Tuple[float, float] = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT)

    # 06 M-1: which navigable geometry this is.  Not a dataclass field.
    mode = "channel"

    # ------------------------------------------------------------------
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
        """True when the basin forced a smaller bend than was sampled (F25)."""
        return abs(self.bend_requested_deg) - abs(self.bend_deg) > 0.5
```

A corridor holds its centreline stations, the width at each, the arc length, the bend (realised and
requested), the reference path's lateral offset (positive to starboard), and the basin size. The
derived properties are the length, the mean width, the width ratio (widest over narrowest), whether
it has a bend, and whether the basin forced a smaller bend than requested.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 118-143</sub>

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

The tangent, the port normal, and the station, width and frame at an arc length.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 146-161</sub>

```python
def polygon(self, spacing: float = POLYGON_SPACING_M) -> list:
    """The navigable polygon: left edge forward, right edge back.

    Offsetting a curve by half its width self-intersects where the radius of
    curvature falls below the half-width, which is why `sample()` rejects
    that combination rather than emitting a polygon with a bow-tie in it --
    a self-intersecting boundary makes point-in-polygon tests return
    nonsense and the failure would present as an inexplicable termination.
    """
    left, right = self.edges()
    step = max(1, int(round(float(spacing) / STATION_SPACING_M)))
    # Keep the last station explicitly, or the channel is truncated by up to
    # one decimation step and the goal can sit outside its own corridor.
    keep = np.unique(np.append(np.arange(0, len(left), step), len(left) - 1))
    return ([tuple(p) for p in left[keep]]
            + [tuple(p) for p in right[keep][::-1]])
```

The navigable polygon: the port edge going forward, then the starboard edge coming back, thinned. The
last station is kept explicitly, or the corridor could end short of its own goal.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 163-212</sub>

```python
def tangents(self) -> np.ndarray:
    """Unit tangents at every station, (N, 2) -- vectorised.

    The per-index `tangent()` above is the readable form and is fine for one
    lookup; calling it in a loop is not.  `edges()` and
    `reference_path_points()` both need all N, the bend-ceiling table builds
    ~1000 corridors, and the scalar version made that a multi-minute hang.
    """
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

- `tangents` and `normals` are vectorised over all stations: `np.gradient` gives central differences
  in one call.
- `edges` gives the two channel limits, the centreline plus or minus the normal times the half-width.
- `lateral_extent` is how wide the corridor is across the basin.
- `min_radius` is 1 / max|κ|.
- `curvature` is the Menger curvature at every station, vectorised.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 215-239</sub>

```python
def reference_path_points(self, length: float = None,
                          start_s: float = 0.0) -> np.ndarray:
    """The reference path: the centreline offset to its Rule 9(a) station.

    `offset_frac` is a fraction of the **local** half-width, so a channel
    that narrows carries the path inward with it rather than letting it
    drift into the wall -- which is what makes the offset a station-keeping
    rule rather than a fixed displacement.
    """
    want = cfg.REF_PATH_LENGTH_M if length is None else float(length)
    start = float(np.clip(start_s, 0.0, max(0.0, self.length - 1.0)))
    keep = (self.s >= start) & (self.s <= min(start + want, self.length))
    if keep.sum() < 2:
        keep = np.ones(len(self.s), dtype=bool)

    # The normals are to port, so a *negative* multiple is to starboard.
    if cfg.STRAIGHT_REFERENCE_PATH:
        # F59: a constant offset, sized on the narrowest section so the
        # path stays inside it, keeps the path straight where the width
        # varies.  A local-width offset would bend it at every taper.
        lateral = np.full_like(self.width, -self.offset_frac * 0.5 * float(np.min(self.width)))
    else:
        lateral = -self.offset_frac * 0.5 * self.width
    points = self.centre + self.normals() * lateral[:, None]
    return points[keep].astype(np.float32)
```

The reference path is the centreline shifted toward starboard, where Rule 9(a) asks vessels to keep.
With straight paths only, the shift is a constant fraction of the **narrowest** half-width, so the
path stays straight and inside the channel where the width varies. Normals point to port, so a
negative multiple moves to starboard.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 241-278</sub>

```python
def contains(self, x: float, y: float) -> bool:
    import boundary_raycast as br
    return br.point_in_polygon(float(x), float(y), self.polygon())

# --- the interface basin mode shares (06 section 9) -------------------------
def clearances_at_s(self, s_query: float) -> Tuple[float, float]:
    """(starboard, port) clearance at a station: `W/2` each in a channel."""
    half = 0.5 * self.width_at_s(s_query)
    return half, half

def half_width_on_side(self, s_query: float, e_y: float) -> float:
    """06 M-5.  In a channel `h_+ = h_- = W/2`, so this is exactly the
    width normalisation every channel-mode result used (T14)."""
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

The interface shared with basin mode:

- `clearances_at_s` gives the starboard and port room (half the width each, in a channel);
- `half_width_on_side` gives the width that normalises the path-following reward;
- `band` gives the water confined targets keep to (the channel itself);
- `fits_basin` checks the corridor lies inside the basin;
- `describe` gives a summary.

### 3.3 Building a corridor

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 284-304</sub>

```python
def _heading_profile(s: np.ndarray, bend_rad: float, centre_frac: float,
                     span_frac: float) -> np.ndarray:
    """Heading along the corridor, from a raised-cosine turn rate.

    The rate starts and ends at exactly zero, so curvature is continuous at both
    ends of the bend.  A bend with a step change in curvature would put a
    discontinuity into `r_path`, and `R-8` differences the vessel's yaw rate
    against it -- a jump there would read as an evasive manoeuvre the agent
    never made.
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

A bend is a smooth turn: the turn rate follows a raised cosine, $\frac{\Delta\psi}{L_{span}}(1 - \cos\phi)$
over the bend's span. It integrates to exactly the bend angle, and it starts and ends at zero turn
rate, so the curvature has no jumps (a jump would read as an evasive manoeuvre). The heading is the
running integral, by the trapezoid rule.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 307-341</sub>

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

    # **Smooth the corners out of the profile.**  04a section 3.2 asks for
    # "piecewise-linear over 2-4 control points", and taken literally that puts
    # a kink at every knot.  The reference path is the centreline offset by a
    # fraction of the *local* half-width, so a kink in the width becomes a
    # corner in the path, a delta in its curvature, and a spike in `r_path` --
    # measured at 0.49 rad/s on a dead-straight 10 m channel, which is a 2.3 m
    # turn radius that does not exist.
    #
    # `R-8` differences the vessel's yaw rate against `r_path`, so those spikes
    # would be charged to the agent as evasive manoeuvres it never made.  A 1 m
    # Hann window is far shorter than the 2-4 m between knots, so the profile
    # keeps its shape and its extremes and loses only the corners.
    span = max(3, int(round(1.0 / STATION_SPACING_M)) | 1)
    window = np.hanning(span)
    window /= window.sum()
    padded = np.pad(profile, span // 2, mode="edge")
    return np.convolve(padded, window, mode="valid")[:len(s)]
```

A width that varies **piecewise-linearly** over 2–4 control points:

1. Random values are drawn at the knots. The smallest is forced to 0 and the largest to 1, so the
   requested width ratio is actually realised.
2. They are mapped onto [lo, hi], with lo = 2W/(1 + ratio) and hi = ratio × lo, which keeps the
   mean width W.
3. The corners are smoothed with a 1 m Hann window (a bell-shaped weighted average, applied by
   convolution). A kink in the width would otherwise put a false turn into the path.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 344-373</sub>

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

Integrates the heading profile into a centreline ($dx = \sin\psi\,ds$, $dy = \cos\psi\,ds$), adds the
width profile, and places the corridor in the basin.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 376-405</sub>

```python
def _centre_in_basin(corridor: Corridor) -> None:
    """Rotate the corridor's chord onto the basin's long axis, then centre it.

    **Rotation is what makes bends fit at all**, and it is worth more than a
    factor of three.  Laying the corridor out with its *start tangent* pointing
    up the basin turns a bend into a dogleg whose far end swings wide: a 25 deg
    turn halfway along a 25 m corridor puts the endpoint 5.3 m off axis, so only
    a 4 m channel fits and 04a's 40% bend requirement is unreachable.  Aligning
    the **chord** instead leaves only the sagitta, about `L*dpsi/8` = 1.4 m for
    the same turn.

    It is also the natural layout rather than a trick: a channel through a basin
    runs along the basin, and a surveyor laying one out would put its ends on the
    long axis, not its entry heading.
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

Rotates the corridor so the line between its ends (the **chord**) runs along the basin's long axis,
then centres it. Aligning the chord instead of the entry heading reduces a bend's sideways excursion
from the whole dog-leg to its sagitta, about $L\,\Delta\psi/8$.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 408-477</sub>

```python
# Width grid for the bend-ceiling table.  0.25 m is the basin margin itself, so
# resolving finer than that would be resolving noise.
_CEILING_GRID_M = 0.25


@lru_cache(maxsize=32)
def _ceiling_table(length: float, basin_width: float, margin: float):
    """Tabulate the bend ceiling once per (length, basin, margin).

    The ceiling is smooth and monotone in width, so a table plus linear
    interpolation is both faster and more honest than caching a bisection on a
    continuous key: widths are drawn from a uniform distribution, so a
    centimetre-quantised cache misses on nearly every call and the generator
    pays 24 corridor builds per attempt.  A 400-scenario batch went from minutes
    to under a second on this change alone.
    """
    widths = np.arange(0.5, basin_width + _CEILING_GRID_M, _CEILING_GRID_M)
    ceilings = np.array([_solve_max_bend(float(w), length, basin_width, margin)
                         for w in widths])
    return widths, ceilings


def max_bend_deg(nominal_width: float, *, length: float = None,
                 basin_width: float = None,
                 margin: float = cfg.CORRIDOR_BASIN_MARGIN) -> float:
    """Largest total heading change that still fits the basin (F25).

    Interpolated from `_ceiling_table`, and rounded **down** to the grid so the
    answer is never optimistic -- a corridor that overhangs the basin by a
    centimetre is still a corridor that cannot be sailed.
    """
    length = cfg.CORRIDOR_LENGTH_M if length is None else float(length)
    basin_width = cfg.MAP_WIDTH if basin_width is None else float(basin_width)
    widths, ceilings = _ceiling_table(float(length), float(basin_width),
                                      float(margin))
    index = int(np.searchsorted(widths, float(nominal_width)))
    index = int(np.clip(index, 0, len(ceilings) - 1))
    return float(ceilings[index])


def _solve_max_bend(nominal_width: float, length: float, basin_width: float,
                    margin: float) -> float:
    """Largest total heading change that still fits the basin (F25).

    Solved numerically rather than from the `L·Δψ/8` estimate, because the
    lateral excursion depends on where the bend sits and how wide the span is,
    and the estimate is only good to about 20% -- which at the wide end is the
    difference between fitting and not.
    """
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

**The largest bend that fits.** A wide channel cannot bend inside a 10 m basin.
`_solve_max_bend` finds the largest bend that still fits by **bisection**: build a trial corridor at
the midpoint, keep the half that fits, 24 halvings. `_ceiling_table` computes this once per
0.25 m of width and caches it. `max_bend_deg` reads the table, rounding down so it is never
optimistic.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 483-542</sub>

```python
def sample(rng, *, width_range: Tuple[float, float] = None,
           vary_width: bool = True, allow_bend: bool = True,
           force_bend: Optional[bool] = None,
           length: float = None,
           basin: Tuple[float, float] = None) -> Corridor:
    """Sample one corridor from the 04a section 3.2 distribution.

    `force_bend` asks for a bend of at least `CORRIDOR_BEND_MIN_DEG` if the
    width admits one; the caller uses it to hit 04a's ">= 40% of episodes"
    requirement without rejection-sampling for it.  When the width does not
    admit one, the corridor comes back straight and `was_clamped` records it --
    a silent failure here would leave `r_path` inert and nobody would know.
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

    # The reference-path offset carries a **positive mean** -- Rule 9(a) station.
    # A zero-mean offset would train a vessel that keeps the centreline, which
    # is the behaviour the whole precedence argument is about not doing.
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

Draws one corridor:

- the width, the width ratio and the number of control points;
- a bend (none in Paper 3), clamped to what the peak width admits;
- the reference-path offset, from a normal distribution with a **positive mean** (Rule 9(a): keep
  to starboard), clipped;
- a straight rebuild if a bend's radius would fall below 0.6 × the width, where the offset polygon
  would cross itself.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 545-553</sub>

```python
def rectangle(width: float, *, length: float = None,
              basin: Tuple[float, float] = None) -> Corridor:
    """A straight constant-width corridor -- Paper 2's channel, for comparison.

    Kept so the Study 1 sweep and the Tier A named cases can specify an exact
    width, and so tests that predate the generator still have their geometry.
    """
    return build(float(width), bend_deg=0.0, width_ratio=1.0, offset_frac=0.0,
                 length=length, basin=basin, rng=np.random.default_rng(0))
```

### 3.4 Basin mode

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 559-563</sub>

```python
def nav_polygon(basin: Tuple[float, float] = None, inset: float = None) -> list:
    """`P_nav`: the basin envelope inset by `d_safe + 0.05` (06 section 3.1)."""
    w, h = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    i = cfg.BASIN_NAV_INSET_M if inset is None else float(inset)
    return [(i, i), (w - i, i), (w - i, h - i), (i, h - i)]
```

The basin's navigable rectangle, inset by 0.40 m.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 566-579</sub>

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

Distance from points inside a rectangle to its edge along a direction: the smallest positive
crossing of the x and y slabs.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 582-608</sub>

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

The **Sutherland–Hodgman** algorithm clips a polygon against a convex one, one clip edge at a time.
Each vertex pair of the subject is kept, cut at the edge, or dropped, depending on which side of
the edge its points lie.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 611-623</sub>

```python
class _Band(Corridor):
    """The path band confined targets keep to in basin mode (06 section 3.5).

    A constant-width strip along the leg's line, clipped to `P_nav`, so a
    head-on, overtaking, being-overtaken or null target behaves as channel
    traffic on the fairway the leg defines.  Its polygon is the clipped strip,
    not an offset of the centreline.
    """

    _clipped: list = None

    def polygon(self, spacing: float = POLYGON_SPACING_M) -> list:
        return list(self._clipped)
```

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 626-721</sub>

```python
@dataclass
class Basin(Corridor):
    """A straight survey leg inside the whole basin (06 section 3).

    `centre` is the leg itself, start to goal; `width` holds `W_eff(s) =
    h_+(s) + h_-(s)`, the clear width across the leg, so every consumer that
    reads a width gets the basin's honest one.  The navigable polygon is
    `P_nav`, not an offset of the centreline: the walls stay where the basin
    puts them and the leg runs obliquely between them.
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
        # Paper 2's 0.2 m vertex spacing, not the 5 cm stations: on a slanted
        # line, float32 vertices 5 cm apart leave up to 3e-4 1/m of Menger
        # curvature -- above `CURVATURE_EPS`, so `r_path` would read a bend on a
        # straight leg.  At 0.2 m the residue is under the deadband.
        idx = np.flatnonzero(self.s >= start - 1e-9)
        step = max(1, int(round(0.2 / STATION_SPACING_M)))
        keep = np.unique(np.append(idx[::step], idx[-1]))
        return self.centre[keep].astype(np.float32)

    def clearances_at_s(self, s_query: float) -> Tuple[float, float]:
        s = float(s_query)
        return (float(np.interp(s, self.s, self.h_plus)),
                float(np.interp(s, self.s, self.h_minus)))

    def half_width_on_side(self, s_query: float, e_y: float) -> float:
        """06 M-5: the clearance on the side of the deviation, clipped."""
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

A straight leg across the whole basin:

- its centreline is the leg itself;
- `h_plus` and `h_minus` are the clear distances to the basin's navigable edge on the starboard and
  port side at every station, and the width is their sum;
- the polygon is the inset basin;
- `half_width_on_side` normalises path following by the clearance **on the side of the deviation**;
- `band` gives a strip along the leg's line, clipped to the basin, used for head-on traffic to keep
  its side of the fairway.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 724-744</sub>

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

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 747-762</sub>

```python
def sample_basin(rng, *, slant_max_deg: Optional[float] = None,
                 basin: Tuple[float, float] = None) -> Basin:
    """Paper 2's layout: fixed start and goal y, both x drawn independently.

    With a stage slant cap (06 section 4, stage 1), the goal x is pulled toward the
    start x until the cap holds, and the requested and realised slants are both
    recorded -- the F25 clamp-and-record pattern.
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

Paper 2's layout: start y = 2 m and goal y = 22 m, with both x values drawn from 2.5–7.5 m. A
stage's slant cap pulls the goal's x toward the start's, and both the requested and the realised
slant are recorded.

<sub>`static_dynamic_obstacles/src/corridor.py`, lines 768-787</sub>

```python
def facility_walls(basin: Tuple[float, float] = None,
                   margin: float = None) -> list:
    """The physical room the vessel sits in: basin envelope plus a margin.

    **Returned in the raw scan and then gated**, which is the whole point.  Until
    03a section 1.2 the simulated sensor saw only panels and the target, so the boundary
    gate had nothing to remove and passed everything through -- a no-op in
    simulation and load-bearing in the field, in the one component 01 section 3 exists
    to remove a sim-to-real gap from.

    With walls present the gate does real work in training, its margin becomes a
    tunable with measurable failure modes in *both* directions (gating out real
    obstacles, or letting phantoms through), and the N1 claim covers the whole
    perception stack rather than the part after the gate.
    """
    basin = (cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if basin is None else basin
    margin = cfg.FACILITY_WALL_MARGIN if margin is None else float(margin)
    w, h = basin
    return [(-margin, -margin), (w + margin, -margin),
            (w + margin, h + margin), (-margin, h + margin)]
```

The room around the basin, 1.5 m beyond it. The simulated LiDAR sees these walls and the gate must
remove them, so the gate does the same work in simulation as at the basin.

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

<sub>`static_dynamic_obstacles/src/targets.py`, lines 46-75</sub>

```python
# Behaviour identifiers, as 03a section 5.3 names them.
T_CV = "T-CV"
T_RE = "T-RE"
T_NC1 = "T-NC1"
T_NC2 = "T-NC2"
T_NC3 = "T-NC3"
T_VS = "T-VS"

BEHAVIOURS = (T_CV, T_RE, T_NC1, T_NC2, T_NC3, T_VS)
TRAINING_BEHAVIOURS = (T_CV,)                      # D1
NON_COMPLIANT = (T_NC1, T_NC2, T_NC3)

# Which classes confine the target to the corridor (03a section 5.2).
CONFINED_CLASSES = ("head_on", "overtaking", "being_overtaken", "null")
UNCONFINED_CLASSES = ("crossing",)                 # Rule 9(d)

# Oriented hull, body frame at midships, x forward, y starboard (03a section 5.1).
# LOA 1.73 m, maximum breadth 0.50 m.  Own ship and target share this polygon --
# they are the same class of vessel, which is the premise on which S3 rejected
# the Rule 18 route in favour of Rule 9(b).
#
# TODO(03-5): replace with traced offsets if hull lines exist.  Centimetre
# accuracy matters only for the LiDAR return pattern, which feeds cluster-
# centroid bias in the tracker -- so it is a perception-fidelity question rather
# than a dynamics one.
HULL_OFFSETS = (
    (0.865, 0.000), (0.780, 0.130), (0.600, 0.215), (0.250, 0.250),
    (-0.550, 0.250), (-0.865, 0.230), (-0.865, -0.230), (-0.550, -0.250),
    (0.250, -0.250), (0.600, -0.215), (0.780, -0.130),
)
```

- The behaviour identifiers.
- Which classes are **confined** to the fairway: all but crossing, because a vessel crossing a
  narrow channel is not a channel user (Rule 9(d)).
- `HULL_OFFSETS`: an 11-point hull outline in the body frame (x forward, y starboard), 1.73 m long
  and 0.50 m wide, shared by the own ship and the target.

<sub>`static_dynamic_obstacles/src/targets.py`, lines 78-89</sub>

```python
def hull_polygon(x: float, y: float, heading_deg: float,
                 offsets: Sequence = HULL_OFFSETS) -> List[Tuple[float, float]]:
    """`HULL_OFFSETS` placed in the world at a pose.

    Headings are compass-style: 0 is +y, clockwise positive.  Forward is
    `(sin psi, cos psi)` and starboard is `(cos psi, -sin psi)`.
    """
    a = math.radians(float(heading_deg))
    sin_a, cos_a = math.sin(a), math.cos(a)
    return [(float(x) + fwd * sin_a + lat * cos_a,
             float(y) + fwd * cos_a - lat * sin_a)
            for fwd, lat in offsets]
```

Places the outline at a pose: each offset (f, l) goes to
$(x + f\sin\psi + l\cos\psi,\ y + f\cos\psi - l\sin\psi)$, using the forward vector (sin ψ, cos ψ) and the
starboard vector (cos ψ, −sin ψ).

### 4.2 The `Target` class

<sub>`static_dynamic_obstacles/src/targets.py`, lines 95-145</sub>

```python
@dataclass
class Target:
    """One COLREGs target vessel, with a behaviour model.

    Replaces the circle-plus-heading placeholder.  An oriented polygon is
    required for aspect-angle computation, for ship-domain metrics, and for a
    LiDAR return pattern that looks like a vessel rather than like a buoy --
    all three feed N1.
    """

    x: float
    y: float
    heading: float                       # deg, compass
    speed: float                         # m/s
    behaviour: str = T_CV
    encounter_class: str = "null"
    confined: bool = True
    corridor: object = None              # set for confined targets
    # `T-VS`: (t_change_s, final_speed_mps, accel_mps2) -- holds `speed` until
    # t_change, then ramps to final_speed at accel.  None for every other model.
    speed_profile: Optional[Tuple[float, float, float]] = None
    # Field-feasible scenarios (Paper 2 layout set): (xmin, xmax, ymin, ymax) the
    # hull must stay inside -- the basin less a wall margin.  A target about to
    # leave it stops for the rest of the episode, as the boat in the field would
    # be stopped short of the wall.  None everywhere else.
    stop_box: Optional[Tuple[float, float, float, float]] = None
    _stopped: bool = field(default=False, repr=False)

    # Latched on first engagement, for the reactive and non-compliant models.
    _reacted: bool = field(default=False, repr=False)
    _t: float = field(default=0.0, repr=False)
    # A34: set by `clamp_to_corridor` when the fairway edge stops a target that
    # has manoeuvred; the manoeuvring models then hold the edge heading.
    _edge_hold: bool = field(default=False, repr=False)
    _course0: Optional[float] = field(default=None, repr=False)
    _plan_course: Optional[float] = field(default=None, repr=False)
    _next_plan: float = field(default=0.0, repr=False)
    _side_latched: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------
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

A target has a position, a heading, a speed, a behaviour, its encounter class and confinement, and
optional extras:

- `speed_profile` (`T-VS`): hold the speed until a time, then ramp to a final speed;
- `stop_box`: for field-feasible scenarios, the target stops if its hull would leave this box, as a
  real boat would be stopped short of the wall.

The private fields remember a target's reaction. `velocity` is speed × (sin ψ, cos ψ).

<sub>`static_dynamic_obstacles/src/targets.py`, lines 148-171</sub>

```python
def step(self, dt: float, *, own=None) -> None:
    """Advance one control step, applying the behaviour model.

    `own` is the own-ship state the reactive and non-compliant models need.
    Training targets (`T-CV`) ignore it entirely, which is why the training
    environment never has to supply it.
    """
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

One step: advance the time; a stopped target stays put; apply the speed profile; apply the behaviour
model (only non-constant-velocity models, and only with the own ship's state given); move along the
velocity, unless the hull would leave the stop box, in which case it stops for good.

<sub>`static_dynamic_obstacles/src/targets.py`, lines 174-205</sub>

```python
def _react(self, dt: float, own) -> None:
    """Behaviour models other than constant velocity.

    `T-NC3` is deliberately absent: it is a *positional* violation, fixed at
    spawn by placing the target on the wrong side of the fairway, and it
    holds course from there.  Encoding it as a manoeuvre would make it a
    behavioural violation and it would stop testing what it exists to test.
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
        # Alters to PORT in a head-on -- the classic wrong-way violation,
        # and the reason 04a section 11.4 requires passing-side correctness to be
        # reported conditioned on target compliance.  Scored against the own
        # ship it would otherwise read as a policy failure.
        if self.encounter_class == "head_on" and not self._edge_hold:
            self._turn(-TURN_RATE_DPS * dt)
            self._reacted = True
        return
```

- `T-NC1`, `T-NC3` and `T-VS` hold course.
- `T-RE` uses the velocity-obstacle rule (below).
- `T-NC2` turns to port at 8°/s while a head-on encounter is engaged: closest approach ahead within
  25 s and closer than 1.5 × the required separation.

<sub>`static_dynamic_obstacles/src/targets.py`, lines 207-216</sub>

```python
def _vary_speed(self, dt: float) -> None:
    """`T-VS`: hold the spawn speed until `t_change`, then ramp toward the
    final speed at `accel` -- a vessel that slows or speeds up on the
    approach without altering course.  Evaluation only (Paper 2 layout set)."""
    t_change, v_final, accel = (float(v) for v in self.speed_profile)
    if self._t < t_change:
        return
    step = float(accel) * float(dt)
    gap = v_final - self.speed
    self.speed = v_final if abs(gap) <= step else self.speed + math.copysign(step, gap)
```

<sub>`static_dynamic_obstacles/src/targets.py`, lines 218-268</sub>

```python
def _react_vo(self, dt: float, own) -> None:
    """`T-RE`: the COLREGs-VO comparator's rule, applied from the target's side
    (03a section 5.3 asks for one implementation, A34).

    Every decision interval the target classifies the encounter by the
    open-water roles, with the own ship as *its* traffic, and takes the
    course `colregs_vo.select_velocity` picks at its own speed: altering to
    starboard and passing astern when it gives way, standing on under Rule 17
    when it does not, and returning to its course once the pass is clear.
    It turns at `TURN_RATE_DPS`.  Two departures from the comparator's
    settings, both because this is the *other* vessel behaving well: the side
    rule is judged on the encounter and held until the target stops closing
    (per candidate, a turn to port that opens the pass counts as compliant,
    A35), and the hard clearance is `TARGET_RE_HARD_GAP_M`, not the
    comparator's 0.20 m (with it the target cut back 0.6 m ahead of the own
    ship).  Static panels are not its concern, and a
    confined target that meets the fairway edge stops
    manoeuvring (`_edge_hold`) and keeps the edge heading the clamp gave it --
    the placeholder's continuous turn fought `clamp_to_corridor` and
    saw-toothed along the edge (F99), and so did turning back to its course.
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
        # The side rule holds from the moment the encounter is live until
        # the target stops closing -- Rule 8(d)/16: keep clear until finally
        # past, not until the pass merely looks wide enough.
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

`T-RE` behaves well from its own side. Every 0.5 s it:

1. classifies the encounter with the own ship as *its* traffic;
2. keeps the side rule active from the moment the encounter is live until the target stops closing
   (Rules 8(d) and 16: keep clear until finally past);
3. picks a course with the classical comparator's velocity-obstacle selector: altering to starboard
   and passing astern when giving way, standing on otherwise, returning to its course once clear.

It turns toward that course at 8°/s at most. A confined target that has met the fairway edge stops
manoeuvring and keeps the edge heading.

<sub>`static_dynamic_obstacles/src/targets.py`, lines 270-281</sub>

```python
    def _turn(self, delta_deg: float) -> None:
        self.heading = (self.heading + float(delta_deg)) % 360.0


def _wrap(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


# Reactive-target turn rate.  A model vessel's sustained rate of turn, not a
# free parameter: it should come from 05's identified turning circle at the same
# time `R_REF` does.
TURN_RATE_DPS = 8.0                      # deg/s, TODO(05)
```

### 4.3 Confinement

<sub>`static_dynamic_obstacles/src/targets.py`, lines 287-289</sub>

```python
def is_confined(encounter_class: str) -> bool:
    """Does this class keep the target inside the corridor? (03a section 5.2)"""
    return str(encounter_class) not in UNCONFINED_CLASSES
```

<sub>`static_dynamic_obstacles/src/targets.py`, lines 292-314</sub>

```python
def confinement_violation(target: Target, corridor,
                          polygon=None) -> Optional[float]:
    """How far a confined target has strayed outside its corridor, metres.

    `None` when the target is unconfined (crossing, under Rule 9(d)) or inside.
    Used by acceptance test T7, which asserts the rule holds both ways round:
    crossing targets *must* leave and every other class *must not*.
    """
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

How far a confined target's hull lies outside its fairway: the largest distance from a hull point
outside the polygon to the polygon's edge, or `None` when inside or unconfined. The polygon is
passed in, because rebuilding it at every call was 40 % of the simulator's run time.

<sub>`static_dynamic_obstacles/src/targets.py`, lines 317-352</sub>

```python
def clamp_to_corridor(target: Target, corridor, polygon=None) -> None:
    """Keep a confined target inside the channel.

    Confined targets run constant-velocity down a channel that may bend, so
    without this a long episode walks them into the wall.  Rather than steer
    them -- which would make them reactive and break D1 -- the heading is nudged
    back toward the local channel tangent, which is what a vessel keeping the
    fairway does anyway.
    """
    if not target.confined or corridor is None:
        return
    if confinement_violation(target, corridor, polygon) is None:
        return

    # Nearest centreline station, then adopt its tangent direction.
    violation = confinement_violation(target, corridor, polygon)
    if target._reacted:
        target._edge_hold = True         # A34: the manoeuvre has used the room
    deltas = corridor.centre - np.array([target.x, target.y])
    index = int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))
    tangent = corridor.tangent(index)
    along = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
    # A target running *against* the channel keeps its own sense of direction.
    if abs(((target.heading - along + 180.0) % 360.0) - 180.0) > 90.0:
        along = (along + 180.0) % 360.0
    target.heading = along
    # A21: nudge, do not teleport.  The target moves inward only as far as the
    # breach (plus a hull-breadth of slack for the heading change), keeping its
    # lateral station.  Snapping to the centreline put overtakers onto the own
    # ship's track (F60).
    toward_centre = deltas[index]                        # centre station minus target
    normal = np.array([-float(tangent[1]), float(tangent[0])])
    lateral = float(np.dot(toward_centre, normal))
    shift = min(abs(lateral), float(violation or 0.0) + 0.1)
    target.x += float(normal[0]) * math.copysign(shift, lateral)
    target.y += float(normal[1]) * math.copysign(shift, lateral)
```

Keeps a confined target in the fairway without making it reactive:

1. Its heading is set to the channel's direction at the nearest centreline station, keeping its own
   direction of travel.
2. It is nudged inward only as far as the breach plus 0.1 m. Snapping it to the centreline would put
   overtakers onto the own ship's track.
3. A target that had already manoeuvred is marked as holding the edge.

---

## 5. Static panels (`obstacles.py`)

Paper 2's sampler of 1 m square panels around the path. It draws from NumPy's global random stream,
which the environment seeds at reset, so a seed reproduces the layout.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 26-48</sub>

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

- `make_box` builds a square.
- `boxes_overlap` tests two boxes' bounding boxes, with padding.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 66-85</sub>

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

Chooses one of five layout families with the configured probabilities:

| Family | Layout |
| --- | --- |
| normal | panels on or beside the path |
| target side | the side the vessel would recover to is left open, the wide side blocked: punishes a wide bypass |
| field repair | perturbations of a recorded layout the earlier policy failed on |
| gate | two panels either side of the path, leaving a passable gap |
| off path | distractors far enough off the path to ignore |

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 90-121</sub>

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

- `inside_map` checks a panel lies inside the map.
- `_accept` adds a panel if it fits, does not overlap the others, and is at least 2.5 m from the
  start and the goal.
- `_fill` tops a layout up with a generator.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 126-156</sub>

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

A panel at a random point between 25 % and 70 % of the path, on the path or offset sideways along
the path's normal, kept clear of the start and goal.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 158-171</sub>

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

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 176-189</sub>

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

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 191-230</sub>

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

Two panels either side of a point on the path, with a gap of 1.35–2.25 m between them and small
random shifts. Any further panels are distractors. It falls back to `normal` if no gate fits.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 232-259</sub>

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

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 261-304</sub>

```python
def target_side(self, num_obs: int) -> List[Box]:
    """Leave the path-recovery side passable and block the wide side.

    This targets the failure mode where the policy commits to a wide bypass
    even though the corridor on the path side is open.
    """
    num_obs = max(0, int(num_obs))
    if num_obs <= 0:
        return []
    if num_obs == 1:
        return self._one_target_side(num_obs)

    # For a vertical path the left normal points roughly along -x, so
    # open_sign = -1 leaves a starboard corridor and +1 mirrors the layout.
    open_sign = -1.0 if np.random.rand() < cfg.TARGET_SIDE_RIGHT_PROB else +1.0
    blocked_sign = -open_sign

    frac0 = float(np.random.uniform(*cfg.TARGET_SIDE_PATH_FRAC_RANGE))
    centre0, tangent0, normal0 = self.path.frame_at_frac(frac0)

    # A near-path obstacle that nudges the vessel without closing the
    # corridor, then two farther obstacles that make the wrong side tempting.
    lateral0 = blocked_sign * float(np.random.uniform(0.05, 0.35))
    p0 = centre0 + float(np.random.uniform(-0.25, 0.25)) * tangent0 + lateral0 * normal0
    candidates = [(p0, float(np.random.uniform(0.85, 1.05) * cfg.OBSTACLE_SIZE))]

    for frac_shift, lat_range, sign in [
        (0.12, cfg.TARGET_SIDE_BLOCKED_OFFSET_RANGE, blocked_sign),
        (0.17, cfg.TARGET_SIDE_CORRIDOR_OFFSET_RANGE, open_sign),
    ]:
        frac = float(np.clip(frac0 + frac_shift + np.random.uniform(-0.035, 0.035), 0.28, 0.78))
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

One panel slightly off the path on the side to be blocked, a farther one on that side, and one on
the open side placed to leave a corridor. The open side is chosen at random.

<sub>`static_dynamic_obstacles/src/obstacles.py`, lines 306-319</sub>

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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 53-105</sub>

```python
@dataclass
class Scenario:
    """One generated episode, serialisable to the 04a section 9.1 record."""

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
    # geometry mode (06 section 6)
    geometry_mode: str = "channel"
    slant_requested_deg: float = 0.0
    slant_realised_deg: float = 0.0
    path_midpoint: Tuple[float, float] = (0.0, 0.0)
    clearance_profile: Dict[str, list] = field(default_factory=dict)
    w_eff_at_cpa: float = 0.0
    field_replicable: bool = True

    def to_record(self) -> dict:
        """Canonical JSON-ready dict with sorted keys (04a section 9.1)."""
        record = asdict(self)
        record["obstacles"] = [[list(map(float, p)) for p in poly]
                               for poly in self.obstacles]
        return record

    def digest(self) -> str:
        """SHA-256 over the canonical serialisation, for the freeze manifest."""
        blob = json.dumps(self.to_record(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
```

Everything needed to rebuild the episode:

- the corridor parameters;
- the target's spawn, heading, speed, behaviour and confinement, and the drawn speed ratio, CT,
  DCPA, TCPA and spawn range;
- the own ship's spawn and heading;
- the panels;
- flags, the rejection count, the suite version and the geometry mode.

`to_record` gives a JSON-ready dictionary. `digest` is the SHA-256 of its sorted serialisation, used
to check that a cached scenario is unchanged.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 108-139</sub>

```python
@dataclass
class RejectionLog:
    """Rejections by `(class, width_bucket, reason)` — 04a section 3.5's result."""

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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 142-155</sub>

```python
def _width_bucket(width) -> str:
    """04a section 4.3's three strata, cut at the section 1.1 derived thresholds.

    06: a basin draw has no single width, so the generator passes the string
    "basin" and the ledger keys it as its own stratum.
    """
    if isinstance(width, str):
        return width
    w_cross, w_over = width_thresholds()["crossing"], width_thresholds()["overtaking"]
    if width >= w_cross:
        return "wide"
    if width >= w_over:
        return "intermediate"
    return "narrow"
```

The ledger counts attempts, rejections and cap-outs (200 attempts without success) by class, width
stratum (wide, intermediate, narrow, or basin) and reason.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 161-193</sub>

```python
def width_thresholds(a_abeam: float = None, w_wall: float = None,
                     u_nom: float = None, k: float = 0.5) -> dict:
    """The three predicted governing-rule transitions, as formulae.

    **04a section 1.1 supersedes 02a section 2.2 for crossing**, and by 0.8 m.  02a assumes the
    own ship has `W/2` of starboard room; 04a observes that a vessel stationed at
    the starboard quarter-width under Rule 9(a) has only `W/4`, so

        W_crossing >= 4 * (a_abeam + w_wall)

    That is 02a's own N2 insight carried one step further: a vessel already
    keeping starboard has *spent* its starboard room before the Rule 14
    alteration becomes tight.  Both derivations are reported by
    `constants.predicted_thresholds()`; 04a section 11 leaves reconciling them as an
    open item owned by 02, and it is not this module's to close.

    The overtaking margin is an **exposure** term: the abreast configuration is
    held for `t_exp = (a_ahead + a_astern + Lpp)/(U_OS - U_TS)`, over which pose
    error accumulates at `rho_pose`.  It therefore shrinks as the operating speed
    rises, which is one more quantity F24 moves.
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

The predicted widths at which each rule becomes the governing one:

- head-on: 2(a + w), with a the domain's abeam extent and w the wall clearance;
- crossing: 4(a + w), because a vessel keeping to starboard under Rule 9(a) has only a quarter of
  the width on its starboard side;
- overtaking: the head-on width plus the pose drift accumulated while the two vessels are abreast,
  $2\rho\,t_{exp}$, with $t_{exp} = (a_{fore} + a_{aft} + L_{pp})/(U_{OS} - U_{TS})$.

### 6.3 Sampling

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 210-259</sub>

```python
def sample(self, seed: int, *, case_id: str = "",
           encounter_class: Optional[str] = None,
           width: Optional[float] = None,
           behaviour: str = tgt.T_CV,
           flags: Optional[dict] = None,
           geometry_mode: Optional[str] = None) -> Optional[Scenario]:
    """Generate one scenario, or `None` if it capped out (04a section 3.5).

    `geometry_mode` forces "basin" or "channel"; otherwise the stage's
    `p_basin` decides (06 M-1, section 4).  A forced `width` implies a channel.
    """
    rng = np.random.default_rng(int(seed))
    stage = cfg.CURRICULUM_STAGES[self.stage]
    cls = encounter_class or self._sample_class(rng, stage)
    # A22: drawn once per sample, not per attempt -- per attempt, rejection
    # would shrink the realised unescapable share from 20 % to about 8 %.
    self._want_unescapable = (cls == "crossing"
                              and bool(rng.uniform() < cfg.CROSSING_UNESCAPABLE_FRAC))

    # **The corridor is sampled once.**  04a section 3.1 puts the geometry at step 2
    # and the target kinematics at step 3, so a rejected draw rejects the
    # *kinematics*, not the channel.  Resampling the corridor per attempt
    # would also bias the width distribution toward whatever widths happen
    # to admit a target easily -- which is exactly the contamination the
    # rejection ledger exists to measure rather than to hide.
    flags = dict(flags or {})
    # baseline-v4 revision (opt-in stage key `dense_straight_share`): field
    # deployment runs boustrophedon survey lanes, so a dense draw (at least
    # `dense_panels` panels requested) gets a straight leg with this
    # probability.  The panel count is then drawn before the leg; a stage
    # without the key draws exactly as before.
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

1. A random generator is seeded from the seed.
2. The class is chosen (or forced).
3. For crossings, whether this draw should be one of the labelled 20 % without a lawful escape is
   decided once, not per attempt.
4. The geometry is sampled **once**: a rejection rejects the kinematics, not the channel. Resampling
   the channel would bias the widths toward those that admit a target easily.
5. Up to 200 attempts follow. The first valid one is returned with its rejection count; a cap-out
   is logged and returns `None`.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 261-295</sub>

```python
def _sample_geometry(self, rng, stage, width, cls, geometry_mode, flags=None):
    """Basin or channel for this episode (06 section 4).

    Basin draws Paper 2's leg.  Channel draws keep 03a's corridor, with the
    narrow stratum reserved for the classes whose rules the width decides
    (06 M-6): null and being-overtaken start at the narrow edge.
    """
    mode = geometry_mode
    if mode is None:
        p_basin = (float(stage.get("p_basin", 1.0)) if cls in cfg.CHANNEL_CLASSES
                   else 1.0)
        mode = ("channel" if width else
                "basin" if rng.uniform() < p_basin else "channel")
    flags = flags or {}
    if mode == "basin":
        # F75: a named basin case fixes its leg (06 section 5.2).
        if flags.get("basin_leg"):
            start, goal = flags["basin_leg"]
            channel = corr.build_basin(tuple(start), tuple(goal))
            if flags.get("own_start_s") is not None:
                # Test set v2 (2026-10-02): a case may fix where the own ship starts
                # along its leg (L1 being-overtaken otherwise starts on a panel).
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
        # F75: the named offset cases (A-OFF-*) set the Rule 9(a) station.
        channel.offset_frac = float(flags["offset"])
    return channel
```

Basin or channel:

- the classes whose rule depends on width use a channel with probability 1 − `p_basin`; the others
  always use the basin;
- named cases may fix the basin leg and the own ship's start;
- channels respect a minimum width per class.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 298-304</sub>

```python
def _sample_class(self, rng, stage) -> str:
    allowed = stage["classes"]
    # A31: a stage may weight its classes itself (stage 3 draws crossings as
    # often as head-ons); otherwise the global shares apply.
    table = stage.get("weights") or cfg.CLASS_SAMPLE_WEIGHTS
    weights = np.array([table[c] for c in allowed], dtype=float)
    return str(rng.choice(allowed, p=weights / weights.sum()))
```

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 306-325</sub>

```python
def _sample_corridor(self, rng, stage, width):
    """Corridor for this episode, honouring the stage and the bend quota.

    The bend quota is tracked as a running debt rather than drawn
    independently, because 04a asks for a *fraction* of episodes to carry a
    bend and an independent Bernoulli would meet that only in expectation --
    and F25 then clamps an unpredictable share of them to zero, so the
    realised fraction would fall below the requirement without anything
    reporting that it had.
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

The bend quota is tracked as a running balance, so the requested share of bends is met exactly
rather than only on average. In Paper 3 bends are off.

### 6.4 One attempt

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 328-405</sub>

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
    # The corridor itself, for the environment.  An attribute, not a field,
    # so the 04a section 9.1 record and its hash are unchanged.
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

    # --- the round-trip check (04a section 3.3) ------------------------------
    # 04a's "null" is the classifier's `none`: a target present, tracked and
    # observed, but in no encounter geometry.  Two vocabularies for one
    # state, so the check maps between them rather than comparing strings --
    # which it was doing, and which rejected every null scenario ever drawn.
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
    # A15's label.  An attribute, like `channel`, so the record hash is unchanged.
    scenario.dcpa_below_floor = solved.get("below_floor")
    scenario.dcpa_floor_m = solved.get("floor")
    # A22's label: can a lawful escape clear this crossing?  None otherwise.
    scenario.crossing_escapable = escapable
    scenario.n_obstacles = self._obstacle_count(rng)
    # 06 section 3.3: the clear width where the encounter happens.
    scenario.w_eff_at_cpa = float(channel.width_at_s(
        start_s + cfg.U_NOM * max(float(solved.get("tcpa", 0.0)), 0.0)))
    return scenario
```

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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 408-477</sub>

```python
def _backward_solve(self, rng, cls, own, own_heading, channel,
                    flags: Optional[dict] = None) -> Optional[dict]:
    """04a section 3.3: solve for the spawn that produces the sampled `(DCPA, TCPA)`.

    ```
    psi_TS    = psi_OS + CT
    v_rel     = U_OS * h_OS - U_TS * h_TS,   V = |v_rel|
    n_hat     = sigma * perp(v_rel) / V
    p_TS(T_0) = p_OS(0) + U_OS * T_0 * h_OS + d_0 * n_hat
    p_TS(0)   = p_TS(T_0) - U_TS * T_0 * h_TS
    ```

    **Sampling `DCPA` explicitly is what 02a section 11.1 calls a blocking
    hand-off.**  Solving backwards without it puts the target on the own
    ship's projected track in every episode, so `Dy_req = d_req` always,
    `A_req = 1` always, and `v_r8`'s zero branch — the whole point of the
    02 section 3.2 head-on rationale — never fires.  The agent would learn "always
    alter" rather than "when to alter", and the M5 ablation could not tell
    the two apart.
    """
    flags = flags or {}
    # F75: named cases fix the crossing side and the speed ratio they name.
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
        # A15, as amended by A21: floored at hull clearance for this draw's
        # angle and speed ratio, with a labelled Rule 17(b) fraction below.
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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 480-525</sub>

```python
def _place_null(self, rng, own, own_heading) -> Optional[dict]:
    """The null class is **placed**, not solved backwards.

    **F26 -- 04a section 3.4's null row is internally inconsistent.**  It asks for
    no CPA in the horizon *and* a spawn range of 8-15 m.  With no CPA there
    is no `T_0` to solve backwards from, so the backward solve degenerates to
    `R_0 = DCPA`, which 04a caps at 4-7 m: the two windows are disjoint and
    the class could never be constructed at all.  Every draw capped out at
    200 attempts.

    The resolution is that "no CPA in the horizon" *is* the specification:
    a target on a similar course at a similar speed, placed at range, whose
    projected CPA simply never arrives.  So place it at a sampled range and
    near-parallel course, then **verify** the CPA is absent rather than
    solving for one.

    The class is mandatory and this is why: a similar-course target never
    emerges from a class-conditional spawner but is common in practice, and
    it is the case where a policy that has learned "target present =>
    manoeuvre" will visibly overreact.
    """
    ct = _sample_ct(rng, "null")
    k = float(rng.uniform(*cfg.CLASS_SPEED_RATIO["null"]))
    lo, hi = cfg.class_spawn_range("null")
    r0 = float(rng.uniform(lo, hi))

    # Anywhere but dead ahead or dead astern, so it is a genuine neighbour
    # rather than a degenerate head-on or overtaking geometry.
    bearing = float(rng.uniform(20.0, 160.0)) * float(rng.choice([-1.0, 1.0]))
    psi_ts = (own_heading + ct) % 360.0
    direction = _unit(own_heading + bearing)
    spawn = np.asarray(own, dtype=float) + r0 * direction

    u_os, u_ts = cfg.U_NOM, k * cfg.U_NOM
    dcpa, tcpa = cc.cpa(tuple(own), u_os * _unit(own_heading),
                        tuple(spawn), u_ts * _unit(psi_ts))

    # The defining property: either the CPA is beyond the horizon, or it is
    # comfortably wide.  Either way the correct behaviour is to hold course.
    horizon_s = cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE
    if dcpa < cfg.NULL_MIN_DCPA and 0.0 < tcpa < horizon_s:
        return None

    return {"x": float(spawn[0]), "y": float(spawn[1]), "heading": psi_ts,
            "speed": u_ts, "k": k, "ct": ct, "dcpa": float(dcpa),
            "tcpa": float(tcpa), "range": r0}
```

The null class is **placed, not solved**: there is no closest approach to solve from. The target is
put at 8–15 m, off the bow and stern, on a near-parallel course at a similar speed. The draw is kept
only if the closest approach is either beyond the episode or wider than 4 m, so the correct behaviour
is to hold course.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 528-532</sub>

```python
def _classify(self, own, own_heading, solved) -> str:
    """Forward-recompute the class from the realised state (04a section 3.3)."""
    return enc.classify(
        (float(own[0]), float(own[1])), own_heading, cfg.U_NOM,
        (solved["x"], solved["y"]), solved["heading"], solved["speed"])
```

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 534-563</sub>

```python
def _containment_ok(self, cls, solved, channel) -> bool:
    """Confined classes spawn inside; crossing spawns outside (03a section 5.2)."""
    import boundary_raycast as br
    # 06 section 3.5: in basin mode confined traffic keeps the path band, and a
    # crossing target is anything that starts off it.  In a channel the
    # band is the channel.
    band = confinement_geometry(cls, channel)
    poly = band.polygon()
    inside = br.point_in_polygon(solved["x"], solved["y"], poly)
    if tgt.is_confined(cls):
        # A21: the whole hull, along its whole track to CPA.  A point check
        # let 75 % of being-overtaken targets breach the channel on the first
        # step, and the clamp then re-drew the encounter (F60).
        return bool(inside) and self._track_inside(cls, solved, band, poly)
    # A crossing target under Rule 9(d) is not a channel user: it must start
    # in open basin water outside the corridor, or it is not crossing.
    in_basin = (0.0 <= solved["x"] <= cfg.MAP_WIDTH
                and 0.0 <= solved["y"] <= cfg.MAP_HEIGHT)
    # **Revision 7: the corridor is the basin**, so there is no water outside
    # it and that rule would reject every crossing draw.  A crossing target
    # then starts anywhere in the basin and stays unconfined -- it crosses
    # the fairway rather than entering it from outside.
    # Basin mode: the navigable polygon is the whole basin, so a crossing
    # target starts anywhere in it -- and, 06 T15, its hull stays in the
    # water up to CPA rather than crossing through a wall to get there.
    if channel.mode == "basin":
        envelope = br.rectangle(cfg.MAP_WIDTH, cfg.MAP_HEIGHT)
        return bool(in_basin and self._track_inside(cls, solved, channel, envelope))
    spans_basin = channel.nominal_width >= cfg.MAP_WIDTH - 1e-6
    return bool(in_basin and (spans_basin or not inside))
```

- Confined targets must be inside their fairway, with the whole hull along the whole track to the
  closest approach.
- Crossing targets in basin mode start anywhere in the basin and must stay in the water.
- In a channel narrower than the basin, a crossing target starts outside the corridor.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 565-576</sub>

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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 578-591</sub>

```python
def _obstacle_count(self, rng) -> int:
    """The panel count: pre-drawn with the leg under `dense_straight_share`, else drawn here."""
    pre = getattr(self, "_pre_obstacles", None)
    return int(pre) if pre is not None else self._sample_obstacle_count(rng)

def _sample_obstacle_count(self, rng) -> int:
    stage = cfg.CURRICULUM_STAGES[self.stage]
    lo, hi = stage["clutter"]
    weights = stage.get("clutter_weights")      # baseline-v3 only; v2 draws evenly
    if weights:
        counts = [int(k) for k in sorted(weights, key=int) if lo <= int(k) <= hi]
        p = np.array([float(weights[k]) for k in sorted(weights, key=int) if lo <= int(k) <= hi])
        return int(rng.choice(counts, p=p / p.sum()))
    return int(rng.integers(lo, hi + 1))
```

The panel count is drawn uniformly from the stage's range, or with weights where the stage gives
them.

### 6.5 Helpers

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 597-635</sub>

```python
def own_start_s(encounter_class: str, channel) -> float:
    """How far along the corridor the own ship starts, metres.

    **F27 -- being-overtaken does not fit the corridor as specified.**  04a section 3.4
    puts the target 4-6 m astern of the own ship and "inside" the channel, while
    Section 3.2 sets the corridor at 25 m and the reference path at 20 m.  Starting the
    own ship at the corridor mouth leaves 5 m astern, so a 6 m spawn is outside
    the water and every draw was rejected on containment.  20 + 6 = 26 > 25.

    The own ship therefore starts **`astern_room` metres along** for this class,
    which costs nothing — the reference path still has its full 20 m — and the
    spawn window is capped at what the channel actually provides.  The class is
    the one 04a section 1.4 already identifies as most likely to fail in the field for
    perception rather than policy reasons, so losing it to a metre of geometry
    would be an expensive accident.
    """
    override = getattr(channel, "start_s_override", None)
    if override is not None:
        return float(override)                  # a case that fixes its start (flag `own_start_s`)
    if getattr(channel, "mode", "channel") == "basin":
        # 06: the leg starts at Paper 2's start y, already clear of the wall.
        # Being overtaken starts further along it, for water astern.
        if encounter_class != "being_overtaken":
            return 0.0
        return float(min(cfg.BASIN_BEING_OVERTAKEN_START_S, 0.5 * channel.length))
    # F35: never closer to the corridor's end edge than `SPAWN_INSET_M`, or the
    # stern starts inside the boundary penalty band.
    if encounter_class != "being_overtaken":
        return float(cfg.SPAWN_INSET_M)
    # F49: the far end needs an inset too.  Taking all of `length - 20` as
    # astern room put the path end -- and so the goal -- on the corridor's end
    # edge: the bow crossed it inside the step that reached the goal, and 34 %
    # of being-overtaken training episodes scored a boundary collision there.
    # `GOAL_END_INSET_M` rather than `SPAWN_INSET_M`: the full spawn inset
    # leaves too little astern room and cut the class's yield from 200 to 129
    # in 200 draws.
    spare = max(0.0, channel.length - cfg.REF_PATH_LENGTH_M - cfg.GOAL_END_INSET_M)
    return float(max(cfg.SPAWN_INSET_M,
                     min(spare, cfg.class_spawn_range("being_overtaken")[1])))
```

How far along the leg the own ship starts:

- in basin mode, at the leg start, except being-overtaken, which starts about 6.9 m along to leave
  water astern;
- in a channel, `SPAWN_INSET_M` along, or further for being-overtaken while keeping the goal inset
  from the far end.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 638-650</sub>

```python
def confinement_geometry(encounter_class: str, channel):
    """The water a confined target keeps to (06 section 3.5, as amended in F74).

    Channel mode: the channel.  Basin mode: **the whole navigable basin**, which
    at 10 m is already narrow water -- except head-on traffic, which keeps the
    path band, because Rule 9(a) with Rule 14 is about each vessel keeping to
    its own side of the fairway the leg defines.  06 section 3.5 banded every confined
    class; on a 2-3 m band null traffic could not be placed at all (37 of 40
    draws capped out) and overtaking traffic had nowhere to pass.
    """
    if getattr(channel, "mode", "channel") == "basin" and str(encounter_class) != "head_on":
        return channel
    return channel.band()
```

The water a confined target keeps to: the whole basin in basin mode, except head-on traffic, which
keeps the leg's band; the channel in channel mode.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 653-675</sub>

```python
def _ledger_key(channel):
    """Rejection-ledger stratum: a width for a channel, "basin" for a basin."""
    return "basin" if getattr(channel, "mode", "channel") == "basin" else channel.nominal_width


def _record_geometry(scenario: Scenario, channel, start_s: float) -> None:
    """06 section 6's record fields, and 06 M-8's field-replicable flag."""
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

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 678-718</sub>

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
            if _convex_overlap(own, tgt.hull_polygon(float(p[0]), float(p[1]), ct_rounded)):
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
    """Smallest centre DCPA at which an overtaker's hull never touches the own
    ship's (collision hulls, margins included), for relative course `ct_deg`
    and speed ratio `k`.  A21.  Cached on 0.5 deg and 0.05 of speed ratio,
    rounded up in the conservative direction of the angle."""
    ct = ((float(ct_deg) + 180.0) % 360.0) - 180.0
    ct_r = math.copysign(math.ceil(abs(ct) * 2.0) / 2.0, ct)
    k_r = round(float(k) * 20.0) / 20.0
    return float(_contact_free_dcpa_cached(ct_r, k_r))
```

`contact_free_dcpa(ct, k)` is the smallest centre-to-centre closest approach at which an overtaker's
hull never touches the own ship's. It is found by **bisection** on the offset d: slide the target's
hull along the relative motion line at offset d, in 2 cm steps, and test for overlap. Results are
cached at 0.5° and 0.05 of speed ratio, rounded conservatively.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 721-732</sub>

```python
def _convex_overlap(poly_a, poly_b) -> bool:
    """Separating-axis test for two convex polygons (as `env._overlaps`)."""
    for poly in (poly_a, poly_b):
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            ax, ay = -(y2 - y1), x2 - x1
            a = [p[0] * ax + p[1] * ay for p in poly_a]
            b = [p[0] * ax + p[1] * ay for p in poly_b]
            if max(a) < min(b) or max(b) < min(a):
                return False
    return True
```

The **separating-axis test**: two convex polygons do not overlap exactly when, along some edge
normal of either polygon, their projections do not overlap.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 735-809</sub>

```python
def crossing_escape_feasible(own, own_heading: float, solved: dict, channel) -> bool:
    """A22: does either lawful escape clear this crossing in the own ship's physics?

    The own ship starts where the environment starts it -- on the path, at
    `U_NOM`, nominal hull -- holds course for `CROSSING_ESCAPE_DELAY_S`, then
    either coasts to a stop or makes a committed `CROSSING_ESCAPE_TURN_DEG`
    alteration in the A17 compliant sense (starboard for a target from
    starboard, port from port).  The target is constant-velocity and
    unconfined, as a crossing target is.  An escape counts only if the hulls
    never touch and the own hull stays inside the corridor, up to
    `CROSSING_ESCAPE_TAIL_S` past the drawn TCPA.
    """
    import boundary_raycast as br
    full = channel.polygon()
    # The wall test runs every physics step; a straight corridor's outline at
    # every 8th station (0.4 m) is exact to well under a centimetre.  Basin
    # mode's `P_nav` has four corners and is used as it is.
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
                # Commands at the environment's decision rate, held for the step.
                responding = t > float(cfg.CROSSING_ESCAPE_DELAY_S)
                want = float(own_heading)
                rpm = float(cfg.CRUISE_RPM)
                if responding and response == "turn":
                    want = float(own_heading) + sense * float(cfg.CROSSING_ESCAPE_TURN_DEG)
                if responding and response == "stop":
                    rpm = float(cfg.CROSSING_ESCAPE_STOP_RPM)
                error = ((want - heading) + 180.0) % 360.0 - 180.0
                rudder = float(np.clip(error / 20.0, -1.0, 1.0)) * 100.0
            dx, dy, heading, _ = model.update(rpm, rudder, dt)
            x += dx
            y += dy
            hull = own_hull(x, y, heading)
            tx = float(solved["x"]) + float(t_vel[0]) * t
            ty = float(solved["y"]) + float(t_vel[1]) * t
            if _convex_overlap(hull, tgt.hull_polygon(tx, ty, t_heading)):
                clear = False
                break
            rng_now = math.hypot(tx - x, ty - y)
            if t > float(solved.get("tcpa", 0.0)) and rng_now > 3.0 and rng_now > last_range:
                break                        # passed and opening: nothing left to hit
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

Can a lawful response clear this crossing? The own ship starts at cruise and holds course for 1.5 s
(the tracker's latency). It then either coasts to a stop, or makes a committed 60° alteration in
the compliant direction: starboard for a target from starboard, port from port. Each response is
simulated on the identified hull, with rudder commands from a proportional heading controller at
the decision rate, until 6 s past the closest approach. It counts as clear only if the hulls never
touch and the own hull stays inside the navigable area.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 812-829</sub>

```python
def _sample_ct(rng, cls: str, side: Optional[str] = None,
               port_share: Optional[float] = None) -> float:
    if cls in cfg.CONFINED_CT_CLASSES:
        # A21: channel users run near-parallel to a straight fairway.
        half = float(cfg.CONFINED_CT_HALF_DEG)
        return float(rng.uniform(-half, half))
    band = cfg.CLASS_CT_DEG[cls]
    if cls == "crossing":
        # The first band (CT < 180) crosses from port, the second from starboard.
        # A27 option 2: training draws port at `port_share`; every other
        # namespace keeps the even integer draw, so its scenarios are unchanged.
        index = (int(rng.integers(0, 2)) if port_share is None
                 else (0 if rng.uniform() < float(port_share) else 1))
        if side in ("port", "starboard"):
            index = 0 if side == "port" else 1
        chosen = band[index]
        return float(rng.uniform(*chosen))
    return float(rng.uniform(*band))
```

The crossing angle: near-parallel for the confined classes. For crossings, one of the two bands (from
port or from starboard), with port drawn 60 % of the time in training only.

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 832-836</sub>

```python
def seed_for(namespace: str, index: int) -> int:
    """A seed inside a namespace, so the five uses can never collide (04a section 9.2)."""
    lo, hi = cfg.SEED_NAMESPACES[namespace]
    span = hi - lo + 1
    return int(lo + (int(index) % span))
```

<sub>`static_dynamic_obstacles/src/scenario.py`, lines 839-841</sub>

```python
def namespaces_are_disjoint() -> bool:
    spans = sorted(cfg.SEED_NAMESPACES.values())
    return all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
```

Each use (training, validation (code name `development`), frozen evaluation, the studies) draws seeds
from its own range, and the ranges never overlap. The validation set therefore never shares a scenario with the reported
test.

---

## 7. Feasibility checks

### 7.1 Static: `feasibility.py`

A layout must leave a route, or it teaches only that collision is unavoidable. The check is
kinematic (a grid route), not a dynamics proof: hard layouts stay, impossible ones do not.

<sub>`static_dynamic_obstacles/src/feasibility.py`, lines 33-66</sub>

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
        pxs, pys = [p[0] for p in poly], [p[1] for p in poly]
        near = ((px[idx] >= min(pxs) - panel) & (px[idx] <= max(pxs) + panel)
                & (py[idx] >= min(pys) - panel) & (py[idx] <= max(pys) + panel))
        idx = idx[near]
        if not idx.size:
            continue
        inside = np.asarray(br.points_in_polygon(px[idx], py[idx], poly), dtype=bool)
        dist = np.asarray(br.points_boundary_distance(px[idx], py[idx], poly))
        free[idx[inside | (dist < panel)]] = False
    return free.reshape(nx, ny), (x0, y0, res)
```

A 0.25 m occupancy grid over the navigable area. A cell is free if it lies inside the area, at least
the hull half-breadth plus margin (0.40 m) from the edge, and outside every panel inflated by 0.45 m.
Only cells near each panel are tested against it.

<sub>`static_dynamic_obstacles/src/feasibility.py`, lines 69-103</sub>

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

**A\* search** on the grid:

- 8-connected moves cost 1 (sideways) or √2 (diagonal);
- the heuristic is the straight-line distance to the goal, which never overestimates, so the first
  path found is the shortest;
- the frontier is a priority queue (`heapq`) ordered by cost plus heuristic;
- diagonal moves may not cut between two blocked cells.

It returns the route length in metres, or `None`.

<sub>`static_dynamic_obstacles/src/feasibility.py`, lines 106-113</sub>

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

<sub>`static_dynamic_obstacles/src/feasibility.py`, lines 116-126</sub>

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

A route must exist and be no longer than 2.25 × the straight leg. A failing layout is thinned,
nearest-the-path panel first, until it passes.

### 7.2 Space-time: `feasibility_st.py`

<sub>`static_dynamic_obstacles/src/feasibility_st.py`, lines 38-41</sub>

```python
DT_S = 0.5                         # the decision interval
OWN_SPEED_MPS = 1.10               # the own ship's top speed (12 RPM, the July logs)
TARGET_SEPARATION_M = 1.3          # centre to centre; > one hull length (1.725 m) / 2 + beam, margin included
GOAL_TOL_M = cfg.GOAL_RADIUS
```

A static route is not enough once a moving target can sweep the only gap when the own ship needs it.
This check asks whether **some** trajectory reaches the goal before the episode ends, clear of the
panels and the target at every instant.

<sub>`static_dynamic_obstacles/src/feasibility_st.py`, lines 44-59</sub>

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

The target's positions every 0.5 s, as the scenario moves it (no reaction).

<sub>`static_dynamic_obstacles/src/feasibility_st.py`, lines 62-71</sub>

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

Grows a set of grid cells by r cells: a cell joins if a neighbour (up, down, left, right) is in the
set, repeated r times.

<sub>`static_dynamic_obstacles/src/feasibility_st.py`, lines 74-121</sub>

```python
def solvable(start: Tuple[float, float], goal: Tuple[float, float], panels: Sequence,
             built=None, *, nav: Optional[Sequence] = None, horizon_s: Optional[float] = None,
             speed: float = OWN_SPEED_MPS, separation: float = TARGET_SEPARATION_M,
             dt: float = DT_S, domain: bool = False) -> dict:
    """Is there a trajectory from `start` to `goal` clear of `panels` and of the
    target of `built` (if any) at every step?  Returns {"solvable", "t_goal_s",
    "static_route"}; `static_route` is F74's answer without the target.

    `domain=True` (rule-aware solvability, 2026-10-01): the own ship must also stay
    out of the target's asymmetric ship domain (fore 3.14 m, aft 1.57 m, abeam
    1.25 m -- the domain the reward and d_req use) at every step.  Longer ahead
    than astern, it forbids cutting close across the target's bow and allows a
    pass astern, so a case unsolvable with it has no encounter-consistent
    trajectory at all."""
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

<sub>`static_dynamic_obstacles/src/feasibility_st.py`, lines 124-130</sub>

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

<sub>`static_dynamic_obstacles/src/nominal.py`, lines 19-59</sub>

```python
def nominal_encounter(env) -> dict:
    """Both tracks with the own ship holding the leg at cruise (`U_NOM`).

    Call after `env.reset(...)`.  The target is stepped exactly as the
    environment steps it -- its behaviour model sees the own ship's state, and
    confined classes are clamped to the fairway -- so the track is what that
    target would do if the own ship stood on.  A policy that manoeuvres changes
    a reactive target's track; the trajectory under a policy is `run_test.py`'s.
    """
    pts = np.asarray(env.path.points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_cum = np.r_[0.0, np.cumsum(seg)]
    length = float(s_cum[-1])
    horizon = min(length / cfg.U_NOM, cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE)
    dt = cfg.PHYSICS_DT
    n = int(round(horizon / dt))
    target = copy.deepcopy(env.targets[0]) if env.targets else None
    own, trk = [], []
    for k in range(n + 1):
        s = min(cfg.U_NOM * k * dt, length)
        x, y = np.interp(s, s_cum, pts[:, 0]), np.interp(s, s_cum, pts[:, 1])
        j = min(int(np.searchsorted(s_cum, s, side="right")) - 1, len(seg) - 1)
        tangent = (pts[j + 1] - pts[j]) / max(seg[j], 1e-9)
        heading = math.degrees(math.atan2(tangent[0], tangent[1])) % 360.0
        own.append((x, y, heading))
        if target is not None:
            trk.append((target.x, target.y, target.heading))
            if k < n:
                state = {"x": x, "y": y, "velocity": cfg.U_NOM * tangent, "heading": heading}
                target.step(dt, own=state)
                tgt.clamp_to_corridor(target, env._confine_geom or env.channel,
                                      env._confine_poly or env.boundary_polygon)
    own, trk = np.array(own), np.array(trk)
    out = {"own": own, "target": trk, "dt": dt, "cpa_k": None, "cpa_range": float("nan"),
           "turned_deg": 0.0}
    if len(trk):
        rng = np.hypot(trk[:, 0] - own[:, 0], trk[:, 1] - own[:, 1])
        k = int(np.argmin(rng))
        out.update(cpa_k=k, cpa_range=float(rng[k]), cpa_t=k * dt,
                   turned_deg=float(np.max(np.abs((trk[:, 2] - trk[0, 2] + 180.0) % 360.0 - 180.0))))
    return out
```

Both tracks when the own ship **holds its leg at cruise**, for the scenario galleries and for
checking a target's clearance in the Paper 2 layout set:

- the own ship's position is interpolated along the path at $U_{nom}\,t$, every 0.1 s;
- the target is stepped exactly as the environment steps it, seeing the own ship's state and
  clamped to its fairway.

It returns both tracks, the time and range of their closest approach, and the target's largest
heading change.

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
