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

@code static_dynamic_obstacles/src/path.py | def wrap180 | s_along:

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

@code static_dynamic_obstacles/src/path.py::ReferencePath.__init__

The path is a polyline of float32 points. `s` holds the cumulative arc length at each point. The
look-ahead distance is a quarter of the path length, at least 2 m.

@code static_dynamic_obstacles/src/path.py::ReferencePath.tangent

The unit direction of the path at a point, by **central difference** (the points either side). The
end points use one-sided differences.

@code static_dynamic_obstacles/src/path.py::ReferencePath.curvature

**Menger curvature**: the curvature of the circle through three consecutive points a, b, c is

$$\kappa = \frac{2\,(\vec{ab}\times\vec{bc})}{|ab|\,|bc|\,|ac|}$$

It is negated so that a starboard turn is positive, matching the yaw-rate sign. Values below
10⁻⁴ 1/m are set to zero, because float32 rounding on a straight path leaves about 2·10⁻⁵ of noise.

@code static_dynamic_obstacles/src/path.py::ReferencePath.yaw_rate_for_tracking

The yaw rate needed to follow the path at a given speed, $r_{path} = u\,\kappa$. The COLREGs
penalties use $r - r_{path}$, so following a bend is never scored as an evasive turn.

@code static_dynamic_obstacles/src/path.py::ReferencePath.arclength

The **continuous** arc length at the vessel's projection onto the path. The nearest vertex alone
would not do: vertices are about 0.2 m apart and a step at cruise covers about 0.11 m, so the
nearest vertex would advance on some steps and not others, and the progress reward would jump. The
vessel is projected onto the two segments next to the nearest vertex, and the better fit is kept.
The projection parameter on a segment from a with direction d is
$t = \operatorname{clip}\bigl((p - a)\cdot d / |d|^2,\ 0,\ 1\bigr)$.

@code static_dynamic_obstacles/src/path.py | def left_normal | return self

- `left_normal` is the tangent rotated a quarter turn to port.
- `index_at_frac` and `frame_at_frac` give the point, tangent and normal at a fraction of the path
  length.

@code static_dynamic_obstacles/src/path.py::ReferencePath.project

1. It finds the nearest path point.
2. **Cross-track error:** the sign comes from the 2-D cross product of the tangent and the offset
   from the path. A positive cross product means the vessel is to the **left** (port) of the path,
   so the sign is flipped: positive is starboard, the usual line-of-sight guidance convention
   (Paper 2 used the opposite).
3. **Course error:** the path course minus the vessel's course, wrapped.
4. **Look-ahead:** the point one look-ahead distance further along, and the bearing error to it.
5. The continuous arc length.

### 2.2 Building points

@code static_dynamic_obstacles/src/path.py::straight_points

At least 40 points, about 5 per metre, spaced evenly from start to goal.

@code static_dynamic_obstacles/src/path.py::curved_points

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

@code static_dynamic_obstacles/src/corridor.py | STATION_SPACING_M | POLYGON_SPACING_M

The centreline is sampled every 5 cm, fine enough to differentiate twice. The **polygon** is thinned
to 0.5 m spacing, because every consumer iterates its edges (720 gated beams, the boundary rays,
hull tests). At full resolution the environment ran 250 times slower.

### 3.2 The `Corridor` class

@code static_dynamic_obstacles/src/corridor.py | @dataclass | return abs(self.bend_requested_deg

A corridor holds its centreline stations, the width at each, the arc length, the bend (realised and
requested), the reference path's lateral offset (positive to starboard), and the basin size. The
derived properties are the length, the mean width, the width ratio (widest over narrowest), whether
it has a bend, and whether the basin forced a smaller bend than requested.

@code static_dynamic_obstacles/src/corridor.py | def tangent | return self

The tangent, the port normal, and the station, width and frame at an arc length.

@code static_dynamic_obstacles/src/corridor.py::Corridor.polygon

The navigable polygon: the port edge going forward, then the starboard edge coming back, thinned. The
last station is kept explicitly, or the corridor could end short of its own goal.

@code static_dynamic_obstacles/src/corridor.py | def tangents | return out

- `tangents` and `normals` are vectorised over all stations: `np.gradient` gives central differences
  in one call.
- `edges` gives the two channel limits, the centreline plus or minus the normal times the half-width.
- `lateral_extent` is how wide the corridor is across the basin.
- `min_radius` is 1 / max|κ|.
- `curvature` is the Menger curvature at every station, vectorised.

@code static_dynamic_obstacles/src/corridor.py::Corridor.reference_path_points

The reference path is the centreline shifted toward starboard, where Rule 9(a) asks vessels to keep.
With straight paths only, the shift is a constant fraction of the **narrowest** half-width, so the
path stays straight and inside the channel where the width varies. Normals point to port, so a
negative multiple moves to starboard.

@code static_dynamic_obstacles/src/corridor.py | def contains | }

The interface shared with basin mode:

- `clearances_at_s` gives the starboard and port room (half the width each, in a channel);
- `half_width_on_side` gives the width that normalises the path-following reward;
- `band` gives the water confined targets keep to (the channel itself);
- `fits_basin` checks the corridor lies inside the basin;
- `describe` gives a summary.

### 3.3 Building a corridor

@code static_dynamic_obstacles/src/corridor.py::_heading_profile

A bend is a smooth turn: the turn rate follows a raised cosine, $\frac{\Delta\psi}{L_{span}}(1 - \cos\phi)$
over the bend's span. It integrates to exactly the bend angle, and it starts and ends at zero turn
rate, so the curvature has no jumps (a jump would read as an evasive manoeuvre). The heading is the
running integral, by the trapezoid rule.

@code static_dynamic_obstacles/src/corridor.py::_width_profile

A width that varies **piecewise-linearly** over 2–4 control points:

1. Random values are drawn at the knots. The smallest is forced to 0 and the largest to 1, so the
   requested width ratio is actually realised.
2. They are mapped onto [lo, hi], with lo = 2W/(1 + ratio) and hi = ratio × lo, which keeps the
   mean width W.
3. The corners are smoothed with a 1 m Hann window (a bell-shaped weighted average, applied by
   convolution). A kink in the width would otherwise put a false turn into the path.

@code static_dynamic_obstacles/src/corridor.py::build

Integrates the heading profile into a centreline ($dx = \sin\psi\,ds$, $dy = \cos\psi\,ds$), adds the
width profile, and places the corridor in the basin.

@code static_dynamic_obstacles/src/corridor.py::_centre_in_basin

Rotates the corridor so the line between its ends (the **chord**) runs along the basin's long axis,
then centres it. Aligning the chord instead of the entry heading reduces a bend's sideways excursion
from the whole dog-leg to its sagitta, about $L\,\Delta\psi/8$.

@code static_dynamic_obstacles/src/corridor.py | # Width grid | return bool

**The largest bend that fits.** A wide channel cannot bend inside a 10 m basin.
`_solve_max_bend` finds the largest bend that still fits by **bisection**: build a trial corridor at
the midpoint, keep the half that fits, 24 halvings. `_ceiling_table` computes this once per
0.25 m of width and caches it. `max_bend_deg` reads the table, rounding down so it is never
optimistic.

@code static_dynamic_obstacles/src/corridor.py::sample

Draws one corridor:

- the width, the width ratio and the number of control points;
- a bend (none in Paper 3), clamped to what the peak width admits;
- the reference-path offset, from a normal distribution with a **positive mean** (Rule 9(a): keep
  to starboard), clipped;
- a straight rebuild if a bend's radius would fall below 0.6 × the width, where the offset polygon
  would cross itself.

@code static_dynamic_obstacles/src/corridor.py::rectangle

### 3.4 Basin mode

@code static_dynamic_obstacles/src/corridor.py::nav_polygon

The basin's navigable rectangle, inset by 0.40 m.

@code static_dynamic_obstacles/src/corridor.py::_ray_to_rectangle

Distance from points inside a rectangle to its edge along a direction: the smallest positive
crossing of the x and y slabs.

@code static_dynamic_obstacles/src/corridor.py::_clip_convex

The **Sutherland–Hodgman** algorithm clips a polygon against a convex one, one clip edge at a time.
Each vertex pair of the subject is kept, cut at the edge, or dropped, depending on which side of
the edge its points lie.

@code static_dynamic_obstacles/src/corridor.py::_Band

@code static_dynamic_obstacles/src/corridor.py::Basin

A straight leg across the whole basin:

- its centreline is the leg itself;
- `h_plus` and `h_minus` are the clear distances to the basin's navigable edge on the starboard and
  port side at every station, and the width is their sum;
- the polygon is the inset basin;
- `half_width_on_side` normalises path following by the clearance **on the side of the deviation**;
- `band` gives a strip along the leg's line, clipped to the basin, used for head-on traffic to keep
  its side of the fairway.

@code static_dynamic_obstacles/src/corridor.py::build_basin

@code static_dynamic_obstacles/src/corridor.py::sample_basin

Paper 2's layout: start y = 2 m and goal y = 22 m, with both x values drawn from 2.5–7.5 m. A
stage's slant cap pulls the goal's x toward the start's, and both the requested and the realised
slant are recorded.

@code static_dynamic_obstacles/src/corridor.py::facility_walls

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

@code static_dynamic_obstacles/src/targets.py | # Behaviour | )

- The behaviour identifiers.
- Which classes are **confined** to the fairway: all but crossing, because a vessel crossing a
  narrow channel is not a channel user (Rule 9(d)).
- `HULL_OFFSETS`: an 11-point hull outline in the body frame (x forward, y starboard), 1.73 m long
  and 0.50 m wide, shared by the own ship and the target.

@code static_dynamic_obstacles/src/targets.py::hull_polygon

Places the outline at a pose: each offset (f, l) goes to
$(x + f\sin\psi + l\cos\psi,\ y + f\cos\psi - l\sin\psi)$, using the forward vector (sin ψ, cos ψ) and the
starboard vector (cos ψ, −sin ψ).

### 4.2 The `Target` class

@code static_dynamic_obstacles/src/targets.py | @dataclass | return hull_polygon

A target has a position, a heading, a speed, a behaviour, its encounter class and confinement, and
optional extras:

- `speed_profile` (`T-VS`): hold the speed until a time, then ramp to a final speed;
- `stop_box`: for field-feasible scenarios, the target stops if its hull would leave this box, as a
  real boat would be stopped short of the wall.

The private fields remember a target's reaction. `velocity` is speed × (sin ψ, cos ψ).

@code static_dynamic_obstacles/src/targets.py::Target.step

One step: advance the time; a stopped target stays put; apply the speed profile; apply the behaviour
model (only non-constant-velocity models, and only with the own ship's state given); move along the
velocity, unless the hull would leave the stop box, in which case it stops for good.

@code static_dynamic_obstacles/src/targets.py::Target._react

- `T-NC1`, `T-NC3` and `T-VS` hold course.
- `T-RE` uses the velocity-obstacle rule (below).
- `T-NC2` turns to port at 8°/s while a head-on encounter is engaged: closest approach ahead within
  25 s and closer than 1.5 × the required separation.

@code static_dynamic_obstacles/src/targets.py::Target._vary_speed

@code static_dynamic_obstacles/src/targets.py::Target._react_vo

`T-RE` behaves well from its own side. Every 0.5 s it:

1. classifies the encounter with the own ship as *its* traffic;
2. keeps the side rule active from the moment the encounter is live until the target stops closing
   (Rules 8(d) and 16: keep clear until finally past);
3. picks a course with the classical comparator's velocity-obstacle selector: altering to starboard
   and passing astern when giving way, standing on otherwise, returning to its course once clear.

It turns toward that course at 8°/s at most. A confined target that has met the fairway edge stops
manoeuvring and keeps the edge heading.

@code static_dynamic_obstacles/src/targets.py | def _turn | TURN_RATE_DPS

### 4.3 Confinement

@code static_dynamic_obstacles/src/targets.py::is_confined

@code static_dynamic_obstacles/src/targets.py::confinement_violation

How far a confined target's hull lies outside its fairway: the largest distance from a hull point
outside the polygon to the polygon's edge, or `None` when inside or unconfined. The polygon is
passed in, because rebuilding it at every call was 40 % of the simulator's run time.

@code static_dynamic_obstacles/src/targets.py::clamp_to_corridor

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

@code static_dynamic_obstacles/src/obstacles.py | # Placement | )

- `make_box` builds a square.
- `boxes_overlap` tests two boxes' bounding boxes, with padding.

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.sample

Chooses one of five layout families with the configured probabilities:

| Family | Layout |
| --- | --- |
| normal | panels on or beside the path |
| target side | the side the vessel would recover to is left open, the wide side blocked: punishes a wide bypass |
| field repair | perturbations of a recorded layout the earlier policy failed on |
| gate | two panels either side of the path, leaving a passable gap |
| off path | distractors far enough off the path to ignore |

@code static_dynamic_obstacles/src/obstacles.py | def inside_map | return layout

- `inside_map` checks a panel lies inside the map.
- `_accept` adds a panel if it fits, does not overlap the others, and is at least 2.5 m from the
  start and the goal.
- `_fill` tops a layout up with a generator.

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.one_near_path

A panel at a random point between 25 % and 70 % of the path, on the path or offset sideways along
the path's normal, kept clear of the start and goal.

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.one_offpath

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.normal

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.gate

Two panels either side of a point on the path, with a gap of 1.35–2.25 m between them and small
random shifts. Any further panels are distractors. It falls back to `normal` if no gate fits.

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.field_repair

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler.target_side

One panel slightly off the path on the side to be blocked, a farther one on that side, and one on
the open side placed to leave a corridor. The open side is chosen at random.

@code static_dynamic_obstacles/src/obstacles.py::ObstacleSampler._one_target_side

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

@code static_dynamic_obstacles/src/scenario.py::Scenario

Everything needed to rebuild the episode:

- the corridor parameters;
- the target's spawn, heading, speed, behaviour and confinement, and the drawn speed ratio, CT,
  DCPA, TCPA and spawn range;
- the own ship's spawn and heading;
- the panels;
- flags, the rejection count, the suite version and the geometry mode.

`to_record` gives a JSON-ready dictionary. `digest` is the SHA-256 of its sorted serialisation, used
to check that a cached scenario is unchanged.

@code static_dynamic_obstacles/src/scenario.py::RejectionLog

@code static_dynamic_obstacles/src/scenario.py::_width_bucket

The ledger counts attempts, rejections and cap-outs (200 attempts without success) by class, width
stratum (wide, intermediate, narrow, or basin) and reason.

@code static_dynamic_obstacles/src/scenario.py::width_thresholds

The predicted widths at which each rule becomes the governing one:

- head-on: 2(a + w), with a the domain's abeam extent and w the wall clearance;
- crossing: 4(a + w), because a vessel keeping to starboard under Rule 9(a) has only a quarter of
  the width on its starboard side;
- overtaking: the head-on width plus the pose drift accumulated while the two vessels are abreast,
  $2\rho\,t_{exp}$, with $t_{exp} = (a_{fore} + a_{aft} + L_{pp})/(U_{OS} - U_{TS})$.

### 6.3 Sampling

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator.sample

1. A random generator is seeded from the seed.
2. The class is chosen (or forced).
3. For crossings, whether this draw should be one of the labelled 20 % without a lawful escape is
   decided once, not per attempt.
4. The geometry is sampled **once**: a rejection rejects the kinematics, not the channel. Resampling
   the channel would bias the widths toward those that admit a target easily.
5. Up to 200 attempts follow. The first valid one is returned with its rejection count; a cap-out
   is logged and returns `None`.

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._sample_geometry

Basin or channel:

- the classes whose rule depends on width use a channel with probability 1 − `p_basin`; the others
  always use the basin;
- named cases may fix the basin leg and the own ship's start;
- channels respect a minimum width per class.

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._sample_class

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._sample_corridor

The bend quota is tracked as a running balance, so the requested share of bends is met exactly
rather than only on average. In Paper 3 bends are off.

### 6.4 One attempt

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._attempt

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

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._backward_solve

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

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._place_null

The null class is **placed, not solved**: there is no closest approach to solve from. The target is
put at 8–15 m, off the bow and stern, on a near-parallel course at a similar speed. The draw is kept
only if the closest approach is either beyond the episode or wider than 4 m, so the correct behaviour
is to hold course.

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._classify

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._containment_ok

- Confined targets must be inside their fairway, with the whole hull along the whole track to the
  closest approach.
- Crossing targets in basin mode start anywhere in the basin and must stay in the water.
- In a channel narrower than the basin, a crossing target starts outside the corridor.

@code static_dynamic_obstacles/src/scenario.py::ScenarioGenerator._track_inside

@code static_dynamic_obstacles/src/scenario.py | def _obstacle_count | return int(rng.integers

The panel count is drawn uniformly from the stage's range, or with weights where the stage gives
them.

### 6.5 Helpers

@code static_dynamic_obstacles/src/scenario.py::own_start_s

How far along the leg the own ship starts:

- in basin mode, at the leg start, except being-overtaken, which starts about 6.9 m along to leave
  water astern;
- in a channel, `SPAWN_INSET_M` along, or further for being-overtaken while keeping the goal inset
  from the far end.

@code static_dynamic_obstacles/src/scenario.py::confinement_geometry

The water a confined target keeps to: the whole basin in basin mode, except head-on traffic, which
keeps the leg's band; the channel in channel mode.

@code static_dynamic_obstacles/src/scenario.py | def _ledger_key | return np

@code static_dynamic_obstacles/src/scenario.py | @lru_cache | return float

`contact_free_dcpa(ct, k)` is the smallest centre-to-centre closest approach at which an overtaker's
hull never touches the own ship's. It is found by **bisection** on the offset d: slide the target's
hull along the relative motion line at offset d, in 2 cm steps, and test for overlap. Results are
cached at 0.5° and 0.05 of speed ratio, rounded conservatively.

@code static_dynamic_obstacles/src/polygon_geometry.py::polygons_overlap

The **separating-axis test**: two convex polygons do not overlap exactly when, along some edge
normal of either polygon, their projections do not overlap.

@code static_dynamic_obstacles/src/scenario.py::crossing_escape_feasible

Can a lawful response clear this crossing? The own ship starts at cruise and holds course for 1.5 s
(the tracker's latency). It then either coasts to a stop, or makes a committed 60° alteration in
the compliant direction: starboard for a target from starboard, port from port. Each response is
simulated on the identified hull, with rudder commands from a proportional heading controller at
the decision rate, until 6 s past the closest approach. It counts as clear only if the hulls never
touch and the own hull stays inside the navigable area.

@code static_dynamic_obstacles/src/scenario.py::_sample_ct

The crossing angle: near-parallel for the confined classes. For crossings, one of the two bands (from
port or from starboard), with port drawn 60 % of the time in training only.

@code static_dynamic_obstacles/src/scenario.py::seed_for

@code static_dynamic_obstacles/src/scenario.py::namespaces_are_disjoint

Each use (training, validation (code name `development`), frozen evaluation, the studies) draws seeds
from its own range, and the ranges never overlap. The validation set therefore never shares a scenario with the reported
test.

---

## 7. Feasibility checks

### 7.1 Static: `feasibility.py`

A layout must leave a route, or it teaches only that collision is unavoidable. The check is
kinematic (a grid route), not a dynamics proof: hard layouts stay, impossible ones do not.

@code static_dynamic_obstacles/src/feasibility.py::free_grid

A 0.25 m occupancy grid over the navigable area. A cell is free if it lies inside the area, at least
the hull half-breadth plus margin (0.40 m) from the edge, and outside every panel inflated by 0.45 m.
Only cells near each panel are tested against it.

@code static_dynamic_obstacles/src/feasibility.py::route_length

**A\* search** on the grid:

- 8-connected moves cost 1 (sideways) or √2 (diagonal);
- the heuristic is the straight-line distance to the goal, which never overestimates, so the first
  path found is the shortest;
- the frontier is a priority queue (`heapq`) ordered by cost plus heuristic;
- diagonal moves may not cut between two blocked cells.

It returns the route length in metres, or `None`.

@code static_dynamic_obstacles/src/feasibility.py::layout_feasible

@code static_dynamic_obstacles/src/feasibility.py::thin_to_feasible

A route must exist and be no longer than 2.25 × the straight leg. A failing layout is thinned,
nearest-the-path panel first, until it passes.

### 7.2 Space-time: `feasibility_st.py`

@code static_dynamic_obstacles/src/feasibility_st.py | DT_S = 0 | GOAL_TOL_M

A static route is not enough once a moving target can sweep the only gap when the own ship needs it.
This check asks whether **some** trajectory reaches the goal before the episode ends, clear of the
panels and the target at every instant.

@code static_dynamic_obstacles/src/feasibility_st.py::target_track

The target's positions every 0.5 s, as the scenario moves it (no reaction).

@code static_dynamic_obstacles/src/feasibility_st.py::_dilate

Grows a set of grid cells by r cells: a cell joins if a neighbour (up, down, left, right) is in the
set, repeated r times.

@code static_dynamic_obstacles/src/feasibility_st.py::solvable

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

@code static_dynamic_obstacles/src/feasibility_st.py::scenario_solvable

---

## 8. The nominal encounter (`nominal.py`)

@code static_dynamic_obstacles/src/nominal.py::nominal_encounter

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
