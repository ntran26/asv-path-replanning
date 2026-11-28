# RL policy: the vessel model and the sensors

Code reference for the simulated vessel and its sensors:

| File | Role |
| --- | --- |
| `static_dynamic_obstacles/bluefin/dynamics.py` | the identified 3-degree-of-freedom manoeuvring model (equations of motion) |
| `static_dynamic_obstacles/bluefin/ship_model_v3.py` | the identified parameters, and the parameter sampler used for randomisation |
| `static_dynamic_obstacles/src/ship.py` | the simulator's vessel: the identified model with sub-stepping and reverse braking |
| `static_dynamic_obstacles/src/stopping.py` | where a stopping vessel actually goes (the stop test) |
| `static_dynamic_obstacles/src/asv_lidar.py` | the simulated 360° LiDAR |
| `static_dynamic_obstacles/src/lidar_pooling.py` | 720 beams pooled into 27 sector closeness values |
| `static_dynamic_obstacles/src/boundary_raycast.py` | the 7 virtual boundary rays, and the gate that removes returns from beyond the boundary |

Constants are explained in `rl_policy_constants.md`.

## Contents

1. Frames and sign conventions
2. The identified vessel model (`bluefin/dynamics.py`)
3. Randomised vessels (`bluefin/ship_model_v3.sample_params`)
4. The simulator's vessel (`ship.py`)
5. The stop test (`stopping.py`)
6. The LiDAR (`asv_lidar.py`)
7. Sector pooling (`lidar_pooling.py`)
8. The boundary branch and the gate (`boundary_raycast.py`)
9. Glossary

---

## 1. Frames and sign conventions

- **World frame:** x to the right across the basin, y up the basin. Headings ψ are measured
  **clockwise from +y** (0° = +y, 90° = +x).
- **Body frame:** surge u forward, sway v **positive to starboard**, yaw rate r positive clockwise
  (turning to starboard).
- Position change: $\dot x = u\sin\psi + v\cos\psi$, $\dot y = u\cos\psi - v\sin\psi$.
- **Rudder:** in the simulator, +100 % turns to starboard. The vessel's transmitted command has the
  opposite sign; the model handles the conversion (section 4).
- **LiDAR beams:** bearing relative to the bow, clockwise positive. Beam 0 is dead ahead, and
  bearings are wrapped to [−180°, 180°).

---

## 2. The identified vessel model (`bluefin/dynamics.py`)

### 2.1 What it is

A **3-degree-of-freedom manoeuvring model** (surge, sway, yaw) identified from the July 2026 field
logs: fitted on 2026-07-02 and validated on 2026-07-03. It follows the MMG style of ship
manoeuvring models: hull, propeller and rudder forces are added separately. Its parameters carry
physical units and were fitted, not assumed. The state of each vessel is the 7-vector

$$s = [u,\ v,\ r,\ \psi,\ \delta,\ x,\ y]$$

with δ the actual rudder angle. The code works on whole batches of vessels at once (shape
(7, N)), which the identification uses. The simulator uses a batch of one.

### 2.2 Parameters

@code static_dynamic_obstacles/bluefin/dynamics.py:162-180

| Group | Parameters | Meaning |
| --- | --- | --- |
| Thrust | `T12`, `t_boost`, `u_boost` | thrust at 12 rpm units, and an optional low-speed boost (0 in the fit) |
| Surge damping | `X_uu`, `X_vv`, `X_rr`, `X_delta` | quadratic drag, cross-flow drag from sway and from yaw, rudder drag |
| Sway damping | `Y_v`, `Y_vv` | speed-dependent and quadratic |
| Rudder | `k_R`, `k_race` | rudder effectiveness, and the propeller race inflow at 12 rpm units |
| Yaw | `N_r`, `N_rr`, `N_uv` | speed-dependent and quadratic yaw damping, and the drift-induced yaw moment |
| Actuator | `rud_rate`, `rud_tau`, `rud_delay` | servo rate limit, first-order lag, and transport delay from command to deflection |

The fixed physical constants (mass 64.55 kg, added masses, yaw inertia, rudder area, geometry)
are defined above these lines. The masses including added mass are $m_{11}$ (surge), $m_{22}$ (sway)
and $m_{33}$ (yaw inertia).

### 2.3 Forces

@code static_dynamic_obstacles/bluefin/dynamics.py::rudder_normal_force

The force normal to the rudder blade:

$$F_N = \tfrac12\,\rho\,A_R\,f_\alpha\,u_R^2\,\sin\alpha_R$$

- The **inflow speed** at the rudder is
  $u_R = \max\bigl(0.05,\ (1 - w_R)\,u + k_{race}\sqrt{n/12}\bigr)$. The second part is the
  propeller race, which keeps the rudder effective at low speed. It scales with the square root of
  the command, following momentum theory.
- The **angle of attack** is the rudder angle minus the flow angle:
  $\alpha_R = \delta - \operatorname{atan2}(v + l_R r,\ u_R)$.
- The dynamic pressure uses the axial inflow only. Using the total inflow would make the force grow
  with the yaw rate squared and diverge in a sustained turn.

@code static_dynamic_obstacles/bluefin/dynamics.py::thrust

$$T = T_{12}\,(n/12)^2\,\bigl(1 + t_{boost}\,e^{-u/u_{boost}}\bigr)$$

with n the command in rpm units, clamped at zero. The square-law exponent is assumed: the July
runs held 12 rpm units almost throughout.

### 2.4 Equations of motion

@code static_dynamic_obstacles/bluefin/dynamics.py::derivatives

With $u^+ = \max(u, 0)$ and L the hull length:

$$m_{11}\dot u = T - X_{uu}u^+|u^+| - X_{vv}v^2 - X_{rr}(Lr)^2 - X_\delta|F_N||\sin\delta| + m_{22}vr$$

$$m_{22}\dot v = -Y_v u^+ v - Y_{vv}v|v| - (1 + a_H)\,k_R F_N\cos\delta - m_{11}u^+ r$$

$$m_{33}\dot r = -N_r u^+ r - N_{rr} r|r| - N_{uv}u^+ v + (m_{11} - m_{22})u^+ v - x_{arm}k_R F_N\cos\delta$$

- The damping terms are **speed-dependent** (they carry a u factor), as in the MMG form.
- The cross-flow drag uses even powers ($v^2$, $(Lr)^2$), so it always resists forward motion.
- $m_{22}vr$ and $-m_{11}ur$ are the Coriolis terms. $(m_{11} - m_{22})uv$ is the **Munk moment**,
  without which the model gains energy in a sustained turn.
- $a_H$ amplifies the rudder's sway force through the hull's reaction. $x_{arm}$ is the rudder's
  effective lever arm.
- The rudder's derivative is zero here, because it is advanced separately (below).

@code static_dynamic_obstacles/bluefin/dynamics.py::advance_rudder

The servo is solved exactly, not as an integrator state:

$$\delta \leftarrow \delta + \operatorname{clip}\bigl((\delta_c - \delta)(1 - e^{-\Delta t/\tau}),\ \pm\,\text{rate}\cdot\Delta t\bigr)$$

That is a first-order approach to the command, limited by the rate limit and clipped to ±40°. A
servo lag of 0.01 s integrated as an ordinary state at a 0.05 s step would be numerically stiff and
settle short of the command.

@code static_dynamic_obstacles/bluefin/dynamics.py::rk4_step

One time step:

1. The rudder is advanced first, and the body dynamics see its mid-step value.
2. The other states are advanced by the classical **4th-order Runge-Kutta** method: four
   derivative evaluations k1–k4, combined as $s + \tfrac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$.
3. The surge is clipped to [0, 5] m/s (no astern motion), and the sway and yaw rate to their
   physical limits.

@code static_dynamic_obstacles/bluefin/dynamics.py::cmd_percent_to_angle

A transmitted command in percent becomes a rudder angle: ±100 % is ±40°.

---

## 3. Randomised vessels (`bluefin/ship_model_v3.sample_params`)

@code static_dynamic_obstacles/bluefin/ship_model_v3.py::sample_params

Training uses a different vessel in each episode, so the policy does not over-fit one parameter
estimate. The identification's **bootstrap** gives 28 parameter vectors: the fit repeated on
resampled runs. A draw:

1. picks two bootstrap vectors and blends them with a random weight w:
   $\theta = w\,\theta_i + (1 - w)\,\theta_k$;
2. widens the spread about the bootstrap mean by `scale` (1.0 in training);
3. adds a small jitter (5 % of each parameter's spread);
4. keeps each parameter's sign.

Whole vectors are blended because the parameters are correlated (`k_R`, `N_r` and `N_uv` all scale
the yaw response). Drawing each parameter independently would produce vessels that are unstable or
turn the wrong way.

---

## 4. The simulator's vessel (`ship.py`)

### 4.1 Purpose

A thin wrapper around the identified model with the same interface as Paper 2's vessel:

```python
model = ShipModel()
dx, dy, heading_deg, yaw_rate_degps = model.update(rpm, rudder_percent, dt)
```

It adds three things and nothing else:

- **sub-stepping:** any dt is split into steps of at most 0.05 s, as the identification requires;
- **reverse braking**, for the emergency stop;
- **cached parameter arrays**, for speed.

Every forward-thrust trajectory is bit-identical to the identified model, which a test asserts.

### 4.2 Imports and constants

@code static_dynamic_obstacles/src/ship.py:55-106

- The `bluefin/` folder is **appended** to the import path, so the project's own modules and the
  standard library keep precedence. The check after the import refuses any other module named
  `dynamics`.
- The geometry, mass and rudder limit are re-exported from the identified model. `LIDAR_OFFSET_M`
  (0.86 m) is the LiDAR's distance forward of the reference point.
- `MAX_RUD_RATE_DPS` (20°/s) is the rudder rate the smoothness reward is scaled on: the July
  bridge's limiter, 50 %/s of 40°.
- `REVERSE_THRUST_EFFICIENCY` (0.5): reverse thrust as a fraction of forward thrust at the same
  command. It is unmeasured, and it decides whether the emergency stop is short enough on the water.
- `SUB_DT` (0.05 s) is the longest integration step.
- `IDENTIFIED`, `BOOTSTRAP` and `sample_params` are re-exported.

### 4.3 Thrust helpers

@code static_dynamic_obstacles/src/ship.py::forward_thrust

@code static_dynamic_obstacles/src/ship.py::braking_thrust

@code static_dynamic_obstacles/src/ship.py::steady_speed

`steady_speed(rpm)` is the straight-line speed where thrust equals drag ($T(n, u) = X_{uu}u^2$).
It is found by **bisection**: the interval [0, 5] m/s is halved 80 times, keeping the half where the
net force changes sign. At 6 rpm units it is 0.558 m/s, which is `U_REF`.

### 4.4 The model

@code static_dynamic_obstacles/src/ship.py::ShipModel.__init__

@code static_dynamic_obstacles/src/ship.py::ShipModel.set_params

Adopts a parameter set (a randomised draw, typically). The actuator delay buffer is cleared,
because its length depends on `rud_delay`, and a stale buffer would carry the previous vessel's
delay into the next episode.

@code static_dynamic_obstacles/src/ship.py::ShipModel.reset

@code static_dynamic_obstacles/src/ship.py::ShipModel.state_dict

The properties read the state vector: `u`, `v`, `yaw_rate` (rad/s), `heading_deg`, `rudder_deg`.
`state_dict` gives them all, with position and speed.

@code static_dynamic_obstacles/src/ship.py::ShipModel._delayed_command

The **transport delay**: a first-in, first-out queue (`deque`) with room for
n = round(delay / dt) commands. A command comes out n steps after it went in. Before the queue is
full, the current command passes straight through, exactly as in the reference model.

@code static_dynamic_obstacles/src/ship.py::ShipModel.update

1. dt is split into n equal sub-steps of at most `SUB_DT`.
2. The simulator's rudder percent is negated (to the transmitted convention) and converted to an
   angle.
3. For a negative rpm (the emergency stop), the braking force is computed.
4. Each sub-step:
   - the command goes through the delay;
   - the identified model advances one RK4 step. For a negative rpm its thrust is zero, which is
     what the model already does;
   - then the braking force removes surge momentum, $u \leftarrow \max(0,\ u - F_{brake}/m_{11}\cdot h)$.
     This splits the step into two parts (*operator splitting*): the identified dynamics, then the
     braking.
5. Any braking impulse applied once the vessel is already stopped is accumulated
   (`last_astern_impulse`). On the real vessel it would drive the boat astern; here surge is held
   at zero.
6. It returns the position change, the heading and the yaw rate in degrees per second.

---

## 5. The stop test (`stopping.py`)

### 5.1 Purpose

The safety layer and the reward ask: "would stopping now clear the target?". A first version
assumed the own ship stops **where it is**. A braking vessel keeps moving forward while it slows,
so that test approved stops the vessel then slid into. The stop test instead computes the closest
approach of the target's constant-velocity track to the own ship **along its braking path**, and
then while it lies stopped.

### 5.2 Code

@code static_dynamic_obstacles/src/stopping.py:35-56

`_profile(u0, mode)` simulates a stop on the nominal hull, from surge u0 in cm/s, in 0.05 s steps:

- **`latch`:** full astern (S2 = −100), at most 8 s: the emergency stop;
- **`coast`:** propulsion at the policy's lowest setting (0), at most 20 s: the policy's own
  slowdown.

It returns the time and the distance travelled until the speed drops to the stop speed.
`@lru_cache` remembers up to 1,024 results, so each speed is simulated once. The field bridge
replaces this function with a precomputed table (`field_trials_bridge.md`, section 4.3).

@code static_dynamic_obstacles/src/stopping.py::braking_profile

@code static_dynamic_obstacles/src/stopping.py::_cpa_from

The **closest point of approach** of a point moving at constant velocity v from relative position
$r_0$: the time of closest approach is $t^* = \max(0, -\,r_0\cdot v / |v|^2)$, and the distance is
$|r_0 + v\,t^*|$. Without relative motion it is the current distance.

@code static_dynamic_obstacles/src/stopping.py::dcpa_over_stop

In the own ship's frame (heading +y):

1. The target starts at range `rng` and relative bearing α, and moves at its speed on relative
   course CT.
2. During braking, the own ship's position is (0, s(t)), and the relative position is
   $r_0 + v\,t - (0, s(t))$. Its minimum over the profile is the closest approach while braking.
3. After the stop, the closest approach of the remaining relative motion is computed in closed
   form.
4. The result is the smaller of the two. A vessel already below the stop speed gives the
   stationary closest approach.

---

## 6. The LiDAR (`asv_lidar.py`)

### 6.1 Purpose

Simulates the RPLidar C1:

- 720 beams over 360° at 0.5°;
- range up to 16 m;
- **nothing reported inside 1 m** (dead zone);
- an optional blind arc astern, and optional per-beam dropout.

It sees obstacles and target hulls only. The channel boundary reaches the policy through the
boundary branch (section 8), never through the LiDAR. After each scan, the beams are pooled into
the 27 sectors of the observation.

### 6.2 Code

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar.__init__

- The beam bearings and sector centres are computed once.
- The aft mask marks the beams within `aft_mask_half_deg` of dead astern, if a mask is set.

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar.reset

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar._pool

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar.repool

`repool` takes **gated** ranges (with returns from beyond the boundary removed) and pools them
again. The sectors must be built from the gated scan. Otherwise the simulated facility walls flood
the obstacle branch.

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar.scan

**Vectorised ray casting.** All 720 beams are intersected with one polygon edge at a time:

1. The sensor origin is `LIDAR_OFFSET_M` forward of the vessel's position, along its heading.
2. Each beam is a segment from the origin with direction
   $(R\sin\phi,\ R\cos\phi)$, where φ = heading + bearing and R = 16 m.
3. For an edge from $e_0$ to $e_1$, beam and edge intersect where
   $o + t\,b = e_0 + s\,(e_1 - e_0)$. Solving with 2-D cross products, with
   $\text{denom} = b \times (e_1 - e_0)$ and $w = e_0 - o$, gives:

   $$t = \frac{w \times (e_1 - e_0)}{\text{denom}},\qquad s = \frac{w \times b}{\text{denom}}$$

   A hit needs both t and s in [0, 1]. A zero denominator means the beam is parallel to the edge.
4. The hit distance is t × R. Each beam keeps the smallest distance over all edges.
5. Misses are zeroed before the distance is computed, so the not-a-number values from parallel
   beams cannot spread.
6. The dead zone and the degradations are applied, then the sectors are pooled.

Static obstacles and target hulls go through the same call. The tracker separates them later, by
their motion, not by how they were drawn.

@code static_dynamic_obstacles/src/asv_lidar.py::Lidar._degrade

Masked beams and dropped beams become "no return" (16 m). That is the unsafe-looking choice, but it
is what the hardware does.

@code static_dynamic_obstacles/src/asv_lidar.py::apply_min_range

A return closer than 1 m is not reported by the real sensor, so it becomes "no return". A policy
trained without the dead zone would rely on returns that never arrive.

@code static_dynamic_obstacles/src/asv_lidar.py::_polygon_edges

---

## 7. Sector pooling (`lidar_pooling.py`)

### 7.1 Purpose

Reduces the 720 ranges to **27 sector values** covering ±135° about the bow, narrow ahead and wide
on the quarters. Each sector's value is not the nearest return but the **farthest distance the
vessel could travel within that sector without its hull width being blocked**: Meyer et al.'s
feasibility pooling, as in Paper 2. The value is then turned into a closeness in [0, 1].

### 7.2 Code

@code static_dynamic_obstacles/src/lidar_pooling.py::beam_bearings

Beam i has bearing i × 0.5°, wrapped to [−180°, 180°): beam 0 is dead ahead and the bearings
increase to starboard.

@code static_dynamic_obstacles/src/lidar_pooling.py::sector_assignment

Assigns each beam to a sector by its **bearing**, using the sector edges. `searchsorted` finds where
each bearing falls among the sorted edges. Sectors are half-open [lo, hi), so no beam is counted
twice. Beams outside ±135° get −1 and belong to the tracker only.

@code static_dynamic_obstacles/src/lidar_pooling.py::sector_centres

@code static_dynamic_obstacles/src/lidar_pooling.py::sector_spans

@code static_dynamic_obstacles/src/lidar_pooling.py::closeness_from_ranges

$$c = \operatorname{clip}(1 - r / 16,\ 0,\ 1)$$

A closeness of 1 means touching and 0 means clear to the maximum range. The boundary branch uses the
same function, so the two normalisations cannot drift apart.

@code static_dynamic_obstacles/src/lidar_pooling.py::feasibility_pool

**Algorithm 1 (feasibility pooling).** For a sector's beams:

1. Try candidate distances ξ, each beam's range in increasing order.
2. At distance ξ, adjacent beams are $\theta\,\xi$ apart (θ = 0.5° in radians: the arc between
   them).
3. Sweep the beams in angular order and accumulate the opening formed by beams that reach **past**
   ξ, each adding one arc. A blocking beam adds half an arc and then closes the opening.
4. If some opening exceeds the vessel's safe width (its breadth plus margins, 0.80 m), the vessel
   fits at distance ξ, so the next ξ is tried.
5. The first ξ at which no opening fits is the sector's value: the vessel cannot get beyond it in
   that sector. If every level fits, the sector is clear to its farthest beam.

A distant gap narrower than the hull therefore does not make a sector look open.

@code static_dynamic_obstacles/src/lidar_pooling.py::pool_to_sectors

Clips the ranges, assigns the beams to sectors, applies Algorithm 1 to each sector (an empty sector
reads as clear), and returns both the sector ranges and their closeness.

---

## 8. The boundary branch and the gate (`boundary_raycast.py`)

### 8.1 Purpose

Two jobs, kept identical in simulation and on the water:

1. **The boundary branch.** 7 rays cast from the **estimated** pose against the known channel
   polygon, at fixed bearings from −90° to +90°, giving the policy the distance to the channel
   edges. In a real channel the edge is often invisible to a LiDAR (a depth contour or a buoyed
   line). In the basin, the sensor sees the facility walls beyond the water's edge.
2. **The gate.** LiDAR returns that fall outside the boundary polygon (walls, people on deck,
   clutter) are removed before tracking. Otherwise a person walking past would become a phantom
   target vessel.

The true boundary is still enforced geometrically for collisions. What the policy sees and what
counts as a collision are kept separate.

### 8.2 Pose noise

@code static_dynamic_obstacles/src/boundary_raycast.py::PoseNoise

The rays are computed from an estimated pose, so they inherit localisation error. Training adds it,
so the policy never sees a perfect boundary:

- per-step jitter, normal with 0.03 m and 0.2° standard deviations;
- an optional slowly drifting offset (a random walk, 0 by default).

`perturb` returns the pose the estimator would have reported.

### 8.3 Ray casting

@code static_dynamic_obstacles/src/boundary_raycast.py::_segments

@code static_dynamic_obstacles/src/boundary_raycast.py::raycast_polygon

The same ray–segment intersection as the LiDAR (section 6.2), for one ray. It keeps the nearest hit
with $0 \le t$ and $0 \le s \le 1$, where t is now in metres because the direction is a unit vector.

@code static_dynamic_obstacles/src/boundary_raycast.py::boundary_scan

The observation's boundary branch: perturb the pose, cast the 7 rays relative to the perturbed
heading, and convert the ranges to closeness with the LiDAR's function.

@code static_dynamic_obstacles/src/boundary_raycast.py::boundary_ranges

### 8.4 Gating

@code static_dynamic_obstacles/src/boundary_raycast.py::points_in_polygon

The **ray-crossing (even-odd) test** for many points at once: a horizontal ray from a point crosses
the polygon's edges an odd number of times exactly when the point is inside. For each edge, the
points whose y lies between the edge's end points are found, and the x where the edge crosses that
y is computed. Each crossing to the right of the point flips its inside flag (`^=`, exclusive or).
The loop runs over the polygon's few edges rather than the hundreds of points.

@code static_dynamic_obstacles/src/boundary_raycast.py::point_in_polygon

@code static_dynamic_obstacles/src/boundary_raycast.py::gate_beams

1. The end point of every beam that returned is computed. Beams at the maximum range hit nothing
   and are left alone.
2. End points inside the polygon are kept.
3. Only the end points outside are tested further: those within the margin (0.30 m) of the boundary
   are also kept, because localisation error can put a real obstacle just outside.
4. The removed beams become "no return".

@code static_dynamic_obstacles/src/boundary_raycast.py::points_boundary_distance

The shortest distance from each point to the polygon's outline, vectorised over all points and all
edges. For each point and edge, the parameter of the nearest point on the edge is the projection
$t = (p - a)\cdot(b - a) / |b - a|^2$, clipped to [0, 1]. The distance is taken to that nearest
point, and the minimum over the edges is kept. `einsum` computes the dot products for all pairs at
once. A true perpendicular distance gives the same margin in every direction, which inflating the
polygon about its centre would not, and it works for non-convex outlines.

@code static_dynamic_obstacles/src/boundary_raycast.py::boundary_distance

@code static_dynamic_obstacles/src/boundary_raycast.py::rectangle

---

## 9. Glossary

| Term | Meaning |
| --- | --- |
| 3-DOF | three degrees of freedom: surge, sway and yaw (no roll, pitch or heave) |
| MMG model | a standard ship-manoeuvring model structure that adds hull, propeller and rudder forces |
| Added mass | the extra inertia from the water moved with the hull |
| Munk moment | the yaw moment from added mass in oblique motion; destabilising |
| RK4 | the classical 4th-order Runge-Kutta integrator |
| Transport delay | a pure time shift between a command and its effect |
| Bootstrap | the fit repeated on resampled data, giving a spread of parameter sets |
| Feasibility pooling | taking a sector's value as the farthest distance the hull could pass, not the nearest return |
| Gate | removing sensor returns outside the known navigable area |
| Dead zone | ranges the sensor cannot report (here, inside 1 m) |
