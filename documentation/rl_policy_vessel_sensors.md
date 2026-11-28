<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_vessel_sensors.md; edit the template, not this file. -->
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

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 162-180</sub>

```python
PARAM_NAMES = (
    "T12",          # thrust at 12 rpm, high-speed limit             [N]
    "t_boost",      # low-speed thrust boost amplitude              [-]
    "u_boost",      # low-speed thrust boost e-folding speed        [m/s]
    "X_uu",         # quadratic surge damping                       [N/(m/s)^2]
    "X_vv",         # cross-flow surge drag from sway               [N/(m/s)^2]
    "X_rr",         # cross-flow surge drag from yaw                [N/(m/s)^2]
    "X_delta",      # rudder-induced surge drag                     [-]
    "Y_v",          # sway damping, speed-dependent                 [N/(m^2/s^2)]
    "Y_vv",         # quadratic sway damping                        [N/(m/s)^2]
    "k_R",          # rudder effectiveness scale                     [-]
    "k_race",       # propeller race inflow at 12 rpm-units           [m/s]
    "N_r",          # yaw damping, speed-dependent                  [N.m/(m/s)/(rad/s)]
    "N_rr",         # quadratic yaw damping                         [N.m/(rad/s)^2]
    "N_uv",         # drift-induced yaw moment                      [N.m/(m^2/s^2)]
    "rud_rate",     # servo rate limit                              [deg/s]
    "rud_tau",      # servo first-order lag                         [s]
    "rud_delay",    # transport delay, command -> deflection        [s]
)
```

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

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 216-238</sub>

```python
def rudder_normal_force(u: np.ndarray, v: np.ndarray, r: np.ndarray,
                        delta: np.ndarray, rpm: np.ndarray,
                        p: Dict[str, float]) -> np.ndarray:
    """Rudder normal force (N), positive for positive angle of attack.

    Inflow keeps v2's propeller-race term so the rudder retains authority near
    zero speed — the field runs all start from rest with the rudder hard over,
    so this part of the model is exercised by the data.
    """
    u_eff = np.maximum(u, 0.0)
    # Propeller race. The `rpm` field is a command unit on a 0-24 scale, not
    # shaft RPM: treating it as rev/s makes the race contribute 0.07 m/s, i.e.
    # nothing, and the rudder then loses all authority as the vessel slows in a
    # turn. `k_race` is the race inflow at the nominal 12 rpm-units, scaled as
    # sqrt of the command ratio (momentum theory: race speed ~ sqrt(thrust)).
    race = p["k_race"] * np.sqrt(np.maximum(rpm, 0.0) / 12.0)
    u_r = np.maximum(MIN_FLOW_SPEED, (1.0 - W_R) * u_eff + race)
    v_r = v + L_R * r
    # Angle of attack uses the flow direction; dynamic pressure uses the axial
    # inflow only. Scaling pressure by (u_r^2 + v_r^2) makes rudder force grow
    # with yaw rate squared and diverges in a sustained turn.
    alpha = delta - np.arctan2(v_r, u_r)
    return 0.5 * RHO * A_R * F_ALPHA * (u_r * u_r) * np.sin(alpha)
```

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

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 241-255</sub>

```python
def thrust(rpm: np.ndarray, u: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    """Propeller thrust (N).

    T = T12 * (rpm/12)^2 * (1 + t_boost * exp(-u / u_boost))

    The low-speed boost shape is retained from v2. `T12` is anchored at 12 rpm
    because 18 of the 20 usable runs held exactly that setting; the square-law
    RPM exponent is carried over unverified and is NOT identifiable from this
    dataset (see the basin test list, test B1).
    """
    u_eff = np.maximum(u, 0.0)
    boost = 1.0 + p["t_boost"] * np.exp(
        -u_eff / np.maximum(np.asarray(p["u_boost"], dtype=float), 1e-6))
    ratio = np.maximum(rpm, 0.0) / 12.0
    return p["T12"] * ratio * ratio * boost
```

$$T = T_{12}\,(n/12)^2\,\bigl(1 + t_{boost}\,e^{-u/u_{boost}}\bigr)$$

with n the command in rpm units, clamped at zero. The square-law exponent is assumed: the July
runs held 12 rpm units almost throughout.

### 2.4 Equations of motion

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 258-300</sub>

```python
def derivatives(s: np.ndarray, rpm: np.ndarray, delta_cmd: np.ndarray,
                p: Dict[str, float]) -> np.ndarray:
    """State derivative. `s` has shape (7, N); returns the same shape."""
    u, v, r, psi, delta, x, y = s

    u_eff = np.maximum(u, 0.0)

    # --- forces ------------------------------------------------------------
    f_n = rudder_normal_force(u, v, r, delta, rpm, p)
    cos_d = np.cos(delta)

    x_prop = thrust(rpm, u, p)
    lr = L * r
    # Cross-flow drag must resist forward motion whatever the sign of sway or
    # yaw rate, so it takes even powers (the MMG form). Writing it as
    # -X_vv*v*|v| makes it odd in v, which turns it into a 100 N *thrust*
    # whenever the vessel drifts to port and diverges in a sustained turn.
    x_damp = (-p["X_uu"] * u_eff * np.abs(u_eff)
              - p["X_vv"] * v * v
              - p["X_rr"] * lr * lr)
    x_rud = -p["X_delta"] * np.abs(f_n) * np.abs(np.sin(delta))
    x_total = x_prop + x_damp + x_rud + M22 * v * r

    y_damp = -p["Y_v"] * u_eff * v - p["Y_vv"] * v * np.abs(v)
    y_rud = -(1.0 + A_H) * p["k_R"] * f_n * cos_d
    y_total = y_damp + y_rud - M11 * u_eff * r

    n_damp = -p["N_r"] * u_eff * r - p["N_rr"] * r * np.abs(r)
    n_drift = -p["N_uv"] * u_eff * v
    n_munk = (M11 - M22) * u_eff * v          # completes the Coriolis triple
    n_rud = -RUD_ARM * p["k_R"] * f_n * cos_d
    n_total = n_damp + n_drift + n_munk + n_rud

    du = x_total / M11
    dv = y_total / M22
    dr = n_total / M33

    dx = u_eff * np.sin(psi) + v * np.cos(psi)
    dy = u_eff * np.cos(psi) - v * np.sin(psi)

    # The rudder is advanced outside the RK4 stages (see rk4_step), so its
    # derivative is zero here and `delta` is held frozen across the stages.
    return np.stack([du, dv, dr, r, np.zeros_like(u), dx, dy])
```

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

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 303-316</sub>

```python
def advance_rudder(delta: np.ndarray, delta_cmd: np.ndarray,
                   p: Dict[str, float], dt: float) -> np.ndarray:
    """Exact first-order approach to the command, clamped by the rate limit.

    Solved analytically rather than as an RK4 state: with a servo time constant
    at or below the integration step the ODE form is stiff and settles short of
    the commanded angle.
    """
    max_rud = np.deg2rad(MAX_RUD_ANGLE_DEG)
    tau = np.maximum(np.asarray(p["rud_tau"], dtype=float), 1e-4)
    rate = np.deg2rad(np.asarray(p["rud_rate"], dtype=float))
    step = (np.clip(delta_cmd, -max_rud, max_rud) - delta) * (1.0 - np.exp(-dt / tau))
    step = np.clip(step, -rate * dt, rate * dt)
    return np.clip(delta + step, -max_rud, max_rud)
```

The servo is solved exactly, not as an integrator state:

$$\delta \leftarrow \delta + \operatorname{clip}\bigl((\delta_c - \delta)(1 - e^{-\Delta t/\tau}),\ \pm\,\text{rate}\cdot\Delta t\bigr)$$

That is a first-order approach to the command, limited by the rate limit and clipped to ±40°. A
servo lag of 0.01 s integrated as an ordinary state at a 0.05 s step would be numerically stiff and
settle short of the command.

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 319-337</sub>

```python
def rk4_step(s: np.ndarray, rpm: np.ndarray, delta_cmd: np.ndarray,
             p: Dict[str, float], dt: float) -> np.ndarray:
    delta_new = advance_rudder(s[4], delta_cmd, p, dt)

    # body dynamics see the rudder at its mid-step value
    s_mid = s.copy()
    s_mid[4] = 0.5 * (s[4] + delta_new)

    k1 = derivatives(s_mid, rpm, delta_cmd, p)
    k2 = derivatives(s_mid + 0.5 * dt * k1, rpm, delta_cmd, p)
    k3 = derivatives(s_mid + 0.5 * dt * k2, rpm, delta_cmd, p)
    k4 = derivatives(s_mid + dt * k3, rpm, delta_cmd, p)
    s1 = s_mid + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    s1[0] = np.clip(s1[0], 0.0, MAX_SURGE_SPEED)
    s1[1] = np.clip(s1[1], -MAX_SWAY_SPEED, MAX_SWAY_SPEED)
    s1[2] = np.clip(s1[2], -MAX_YAW_RATE_RAD, MAX_YAW_RATE_RAD)
    s1[4] = delta_new
    return s1
```

One time step:

1. The rudder is advanced first, and the body dynamics see its mid-step value.
2. The other states are advanced by the classical **4th-order Runge-Kutta** method: four
   derivative evaluations k1–k4, combined as $s + \tfrac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$.
3. The surge is clipped to [0, 5] m/s (no astern motion), and the sway and yaw rate to their
   physical limits.

<sub>`static_dynamic_obstacles/bluefin/dynamics.py`, lines 340-348</sub>

```python
def cmd_percent_to_angle(cmd_percent: np.ndarray) -> np.ndarray:
    """Map a *transmitted* `$CMD` rudder percent to commanded rudder angle (rad).

    See the sign discussion in the module docstring: the transmitted command is
    the negative of the simulator's rudder percent, and `ship_model.py` negates
    its input, so the two negations cancel and this mapping is positive.
    """
    c = np.clip(cmd_percent, -100.0, 100.0)
    return c / 100.0 * np.deg2rad(MAX_RUD_ANGLE_DEG)
```

A transmitted command in percent becomes a rudder angle: ±100 % is ±40°.

---

## 3. Randomised vessels (`bluefin/ship_model_v3.sample_params`)

<sub>`static_dynamic_obstacles/bluefin/ship_model_v3.py`, lines 137-171</sub>

```python
def sample_params(rng=None, scale: float = 1.0, jitter: float = 0.05) -> Dict[str, float]:
    """Draw a parameter set for domain randomisation.

    Draws a convex blend of two bootstrap solutions, plus a small jitter.

    Sampling each parameter independently from its own interval would be wrong
    here. Several parameters are strongly correlated — `k_R`, `N_r` and `N_uv`
    all scale the yaw subsystem, and some have bootstrap intervals wider than
    their own value — so independent draws land off the solution manifold and
    produce simulators that are unstable or turn the wrong way. Blending whole
    bootstrap vectors keeps the correlation structure, and every draw starts
    from a parameter set that actually satisfied the manoeuvring constraints.

    `scale` widens the spread about the bootstrap mean for the case where
    run-to-run variation within one session understates true uncertainty — which
    it does: the bootstrap resamples runs from a single day and re-optimises
    locally from the full-data optimum, so these intervals are a lower bound.
    `scale` > 1 is the honest setting until basin data gives a second estimate.

    Draws are not validated here; `acceptance.py` test A5 checks that a sample
    of them is usable, and that check should be re-run whenever `scale` changes.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = BOOTSTRAP.shape[0]
    i, k = rng.integers(0, n), rng.integers(0, n)
    w = rng.random()
    vec = w * BOOTSTRAP[i] + (1.0 - w) * BOOTSTRAP[k]

    mean = BOOTSTRAP.mean(axis=0)
    vec = mean + (vec - mean) * scale
    if jitter > 0:
        sd = BOOTSTRAP.std(axis=0)
        vec = vec + rng.normal(0.0, jitter * scale, size=vec.shape) * sd
    vec = np.maximum(vec, 0.0) * (mean >= 0) + np.minimum(vec, 0.0) * (mean < 0)
    return {k2: float(v) for k2, v in zip(PARAM_ORDER, vec)}
```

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

<sub>`static_dynamic_obstacles/src/ship.py`, lines 55-106</sub>

```python
_BLUEFIN_DIR = Path(__file__).resolve().parent.parent / "bluefin"
if str(_BLUEFIN_DIR) not in sys.path:
    # Appended, not prepended: `src/` and the standard library keep precedence,
    # and the assertion below catches any other module named `dynamics` that
    # would otherwise win silently.
    sys.path.append(str(_BLUEFIN_DIR))

import dynamics as dyn  # noqa: E402
import ship_model_v3 as _v3  # noqa: E402

if Path(dyn.__file__).resolve().parent != _BLUEFIN_DIR:
    raise ImportError(
        f"`dynamics` resolved to {dyn.__file__}, not the identified model in "
        f"{_BLUEFIN_DIR}. Another module named `dynamics` is shadowing it.")

# --- Geometry, from the identified model -----------------------------------
VESSEL_LENGTH = dyn.VESSEL_LENGTH
VESSEL_WIDTH = dyn.VESSEL_WIDTH
HULL_MARGIN = dyn.HULL_MARGIN
LIDAR_OFFSET_M = dyn.LIDAR_OFFSET_M
MASS = dyn.MASS
M11 = dyn.M11                           # surge mass including added mass

# --- Actuation --------------------------------------------------------------
MAX_RUD_ANGLE = dyn.MAX_RUD_ANGLE_DEG   # 40 deg

# The rudder rate limit that matters is the **bridge's command limiter**, not a
# servo property: `udp_live_rl.py` ramps the transmitted rudder at 50 %/s, and
# the identified servo rate (2985 deg/s) is effectively unconstrained because
# nothing slower than the bridge limit exists to identify (REPORT section 8).
# 50 %/s of a 40 deg rudder is 20 deg/s, the same number v2 carried as a servo
# rate -- which is why `constants.KAPPA_DELTA` does not move.
COMMAND_RATE_PCT_S = 50.0
MAX_RUD_RATE_DPS = COMMAND_RATE_PCT_S / 100.0 * MAX_RUD_ANGLE     # 20 deg/s

# Reverse thrust as a fraction of forward thrust at the same command magnitude.
#
# TODO(05): **unmeasured, and it decides whether the emergency stop meets 03a's
# T9 on the water.**  No July log contains a reverse command.  Fixed-pitch
# propellers typically deliver 50-70 % astern; 0.5 is the conservative end of
# that.  In simulation (0.1 s control step) the stop meets T9 for any value
# >= 0.19.  At the deployment's 2 Hz it needs >= 0.26, and if thrust shares
# the rudder's 0.73 s effective delay, >= 0.56 -- so 0.5 would fail there.
# A crash-stop run in basin session 1 settles both numbers.
REVERSE_THRUST_EFFICIENCY = 0.5

SUB_DT = 0.05                           # REPORT section 9: required <= 0.05

# --- Identified parameters, re-exported ------------------------------------
IDENTIFIED: Dict[str, float] = dict(_v3.IDENTIFIED)
BOOTSTRAP = _v3.BOOTSTRAP
sample_params = _v3.sample_params
```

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

<sub>`static_dynamic_obstacles/src/ship.py`, lines 109-114</sub>

```python
def forward_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   u: float = 0.0) -> float:
    """Identified forward thrust at a command, newtons (zero for rpm <= 0)."""
    p = IDENTIFIED if params is None else params
    pa = {k: np.array([float(v)]) for k, v in p.items()}
    return float(dyn.thrust(np.array([float(rpm)]), np.array([float(u)]), pa)[0])
```

<sub>`static_dynamic_obstacles/src/ship.py`, lines 117-128</sub>

```python
def braking_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   efficiency: float = REVERSE_THRUST_EFFICIENCY) -> float:
    """Magnitude of reverse thrust at a negative command, newtons.

    Mirrors the forward law at the same command magnitude, scaled by the
    reverse efficiency.  The square-law RPM exponent is *assumed* in the forward
    law too (REPORT section 8, `T12` anchored at one operating point), so full astern
    at -24 rpm-units inherits that extrapolation.
    """
    if rpm >= 0.0:
        return 0.0
    return float(efficiency) * forward_thrust(abs(rpm), params, u=0.0)
```

<sub>`static_dynamic_obstacles/src/ship.py`, lines 131-147</sub>

```python
def steady_speed(rpm: float, params: Optional[Dict[str, float]] = None) -> float:
    """Straight-line steady surge at a command, from the identified balance.

    Solved from thrust = drag with sway and yaw at zero.  With the identified
    `t_boost = 0` this reduces to `(rpm/12) * sqrt(T12 / X_uu)` = 1.116 m/s at
    12 rpm-units, but the bisection keeps it correct if a refit brings the
    low-speed boost back.
    """
    p = IDENTIFIED if params is None else params
    if rpm <= 0.0:
        return 0.0
    lo, hi = 0.0, float(dyn.MAX_SURGE_SPEED)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        net = forward_thrust(rpm, p, u=mid) - float(p["X_uu"]) * mid * mid
        lo, hi = (mid, hi) if net > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)
```

`steady_speed(rpm)` is the straight-line speed where thrust equals drag ($T(n, u) = X_{uu}u^2$).
It is found by **bisection**: the interval [0, 5] m/s is halved 80 times, keeping the half where the
net force changes sign. At 6 rpm units it is 0.558 m/s, which is `U_REF`.

### 4.4 The model

<sub>`static_dynamic_obstacles/src/ship.py`, lines 153-159</sub>

```python
def __init__(self, params: Optional[Dict[str, float]] = None, *,
             sub_dt: float = SUB_DT,
             reverse_efficiency: float = REVERSE_THRUST_EFFICIENCY) -> None:
    self.sub_dt = float(sub_dt)
    self.reverse_efficiency = float(reverse_efficiency)
    self.set_params(IDENTIFIED if params is None else params)
    self.reset()
```

<sub>`static_dynamic_obstacles/src/ship.py`, lines 162-172</sub>

```python
def set_params(self, params: Dict[str, float]) -> None:
    """Adopt a parameter set -- a domain-randomisation draw, typically.

    Clears the actuator delay line, because its length is set by
    `rud_delay` and a stale buffer would carry the previous vessel's delay
    into the next episode.
    """
    self.p = {k: float(v) for k, v in params.items()}
    self._pa = {k: np.array([v]) for k, v in self.p.items()}
    self._cmd_buf = deque()
    self._buf_dt = None
```

Adopts a parameter set (a randomised draw, typically). The actuator delay buffer is cleared,
because its length depends on `rud_delay`, and a stale buffer would carry the previous vessel's
delay into the next episode.

<sub>`static_dynamic_obstacles/src/ship.py`, lines 175-180</sub>

```python
def reset(self) -> None:
    self._s = np.zeros((7, 1))
    self._cmd_buf = deque()
    self._buf_dt = None
    self.last_braking_force = 0.0
    self.last_astern_impulse = 0.0
```

<sub>`static_dynamic_obstacles/src/ship.py`, lines 205-216</sub>

```python
def state_dict(self) -> Dict[str, float]:
    return {
        "u_body_mps": self.u,
        "v_body_mps": self.v,
        "yaw_rate_radps": self.yaw_rate,
        "yaw_rate_degps": math.degrees(self.yaw_rate),
        "heading_deg": self.heading_deg,
        "rudder_deg": self.rudder_deg,
        "x_m": float(self._s[5, 0]),
        "y_m": float(self._s[6, 0]),
        "speed_mps": math.hypot(self.u, self.v),
    }
```

The properties read the state vector: `u`, `v`, `yaw_rate` (rad/s), `heading_deg`, `rudder_deg`.
`state_dict` gives them all, with position and speed.

<sub>`static_dynamic_obstacles/src/ship.py`, lines 219-234</sub>

```python
def _delayed_command(self, delta_cmd: float, dt: float) -> float:
    """Pure transport delay as a FIFO sized by dt.

    Copied from `ship_model_v3.ShipModel._delayed_command` line for line,
    including its initial-fill behaviour, so that trajectories match the
    reference model exactly.
    """
    n = int(round(self.p["rud_delay"] / max(dt, 1e-6)))
    if self._buf_dt != dt:
        self._cmd_buf = deque([delta_cmd] * max(n, 0), maxlen=max(n, 1))
        self._buf_dt = dt
    if n <= 0:
        return delta_cmd
    out = self._cmd_buf[0] if len(self._cmd_buf) == self._cmd_buf.maxlen else delta_cmd
    self._cmd_buf.append(delta_cmd)
    return out
```

The **transport delay**: a first-in, first-out queue (`deque`) with room for
n = round(delay / dt) commands. A command comes out n steps after it went in. Before the queue is
full, the current command passes straight through, exactly as in the reference model.

<sub>`static_dynamic_obstacles/src/ship.py`, lines 237-273</sub>

```python
def update(self, rpm: float, rud: float, dt: float) -> Tuple[float, float, float, float]:
    """Advance `dt` seconds; return (dx, dy, heading_deg, yaw_rate_degps)."""
    if dt <= 0.0:
        raise ValueError("dt must be > 0")

    n = max(1, int(math.ceil(float(dt) / self.sub_dt - 1e-9)))
    h = float(dt) / n
    x_prev, y_prev = float(self._s[5, 0]), float(self._s[6, 0])

    # simulator percent -> transmitted convention -> angle (see dynamics.py)
    delta_cmd = float(dyn.cmd_percent_to_angle(np.array([-float(rud)]))[0])
    rpm_arr = np.array([float(rpm)])
    self.last_braking_force = braking_thrust(float(rpm), self.p,
                                             self.reverse_efficiency)
    # Impulse of the reverse thrust applied while surge was already zero:
    # what the clip at zero throws away, and what would drive the real
    # vessel astern.  `impulse / M11` is the astern speed it implies.
    self.last_astern_impulse = 0.0

    for _ in range(n):
        delayed = self._delayed_command(delta_cmd, h)
        self._s = dyn.rk4_step(self._s, rpm_arr, np.array([delayed]), self._pa, h)
        force = self.last_braking_force
        if force > 0.0:
            u = float(self._s[0, 0])
            decel = force / M11
            if u > 0.0:
                self._s[0, 0] = max(0.0, u - decel * h)
                if u < decel * h:
                    self.last_astern_impulse += force * (h - u / decel)
            else:
                self.last_astern_impulse += force * h

    return (float(self._s[5, 0]) - x_prev,
            float(self._s[6, 0]) - y_prev,
            self.heading_deg,
            math.degrees(float(self._s[2, 0])))
```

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

<sub>`static_dynamic_obstacles/src/stopping.py`, lines 35-56</sub>

```python
_MODES = ("latch", "coast")


@lru_cache(maxsize=1024)
def _profile(u0_cmps: int, mode: str = "latch") -> Tuple[np.ndarray, np.ndarray]:
    if mode not in _MODES:
        raise ValueError(f"unknown stopping mode {mode!r}")
    dt = float(cfg.STOP_TEST_DT_S)
    model = ShipModel()
    model._s[0, 0] = u0_cmps / 100.0
    if mode == "latch":
        rpm, cap = estop.s2_to_rpm(estop.S2_FULL_ASTERN), float(cfg.ESTOP_MAX_BRAKE_S)
    else:
        rpm, cap = float(cfg.POLICY_SLOWDOWN_RPM), float(cfg.SLOWDOWN_TEST_MAX_S)
    t, s = [0.0], [0.0]
    travelled = 0.0
    while model.u > float(cfg.ESTOP_STOP_SPEED) and t[-1] < cap:
        dx, dy, _, _ = model.update(rpm, 0.0, dt)
        travelled += math.hypot(dx, dy)
        t.append(t[-1] + dt)
        s.append(travelled)
    return np.asarray(t), np.asarray(s)
```

`_profile(u0, mode)` simulates a stop on the nominal hull, from surge u0 in cm/s, in 0.05 s steps:

- **`latch`:** full astern (S2 = −100), at most 8 s: the emergency stop;
- **`coast`:** propulsion at the policy's lowest setting (0), at most 20 s: the policy's own
  slowdown.

It returns the time and the distance travelled until the speed drops to the stop speed.
`@lru_cache` remembers up to 1,024 results, so each speed is simulated once. The field bridge
replaces this function with a precomputed table (`field_trials_bridge.md`, section 4.3).

<sub>`static_dynamic_obstacles/src/stopping.py`, lines 59-64</sub>

```python
def braking_profile(u0: float, mode: str = "latch") -> Tuple[np.ndarray, np.ndarray]:
    """(time s, distance along the heading m) from surge `u0` until the stop
    speed, on the nominal hull, cached per cm/s -- under the latch's full
    astern, or coasting at the policy's RPM floor.  A vessel already at or below
    the stop speed returns a single point: it is where it is."""
    return _profile(int(round(max(float(u0), 0.0) * 100.0)), mode)
```

<sub>`static_dynamic_obstacles/src/stopping.py`, lines 67-72</sub>

```python
def _cpa_from(r0: np.ndarray, v: np.ndarray) -> float:
    speed_sq = float(v @ v)
    if speed_sq <= 1e-12:
        return float(np.linalg.norm(r0))
    t = max(0.0, -float(r0 @ v) / speed_sq)
    return float(np.linalg.norm(r0 + v * t))
```

The **closest point of approach** of a point moving at constant velocity v from relative position
$r_0$: the time of closest approach is $t^* = \max(0, -\,r_0\cdot v / |v|^2)$, and the distance is
$|r_0 + v\,t^*|$. Without relative motion it is the current distance.

<sub>`static_dynamic_obstacles/src/stopping.py`, lines 75-97</sub>

```python
def dcpa_over_stop(rng: float, alpha_deg: float, ct_deg: float, speed_ts: float, u_own: float,
                   mode: str = "latch") -> float:
    """Closest approach of the target to an own ship that stops now (A23).

    Own-ship frame, heading +y.  The target starts at range `rng`, relative
    bearing `alpha_deg`, and runs at `speed_ts` on relative course `ct_deg`.  The
    own ship follows `braking_profile(u_own)` along +y, then lies stopped; the
    result is the minimum centre distance over both phases.  With `u_own` at or
    below the stop speed this is exactly A18's stationary DCPA.
    """
    rng = float(rng)
    if not np.isfinite(rng):
        return rng
    a, c = math.radians(float(alpha_deg)), math.radians(float(ct_deg))
    r0 = rng * np.array([math.sin(a), math.cos(a)])
    v = float(speed_ts) * np.array([math.sin(c), math.cos(c)])
    t, s = braking_profile(u_own, mode)
    if len(t) == 1:
        return _cpa_from(r0, v)
    rel = r0[None, :] + t[:, None] * v[None, :] - np.column_stack([np.zeros_like(s), s])
    during = float(np.min(np.linalg.norm(rel, axis=1)))
    after = _cpa_from(rel[-1], v)
    return min(during, after)
```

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

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 56-70</sub>

```python
def __init__(self, *, aft_mask_half_deg: float = cfg.LIDAR_AFT_MASK_HALF_DEG,
             dropout_p: float = cfg.LIDAR_DROPOUT_P,
             rng=None) -> None:
    self.bearings = lp.beam_bearings()
    self.sector_angles = lp.sector_centres()
    self.aft_mask_half_deg = float(aft_mask_half_deg)
    self.dropout_p = float(dropout_p)
    self.rng = rng if rng is not None else np.random.default_rng()
    # Beams inside the masked aft arc, precomputed: |bearing| >= 180 - half.
    self.aft_mask = (np.abs(self.bearings) >= 180.0 - self.aft_mask_half_deg
                     if self.aft_mask_half_deg > 0.0
                     else np.zeros_like(self.bearings, dtype=bool))
    self.pos = (0.0, 0.0)
    self.heading = 0.0
    self.reset()
```

- The beam bearings and sector centres are computed once.
- The aft mask marks the beams within `aft_mask_half_deg` of dead astern, if a mask is set.

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 72-76</sub>

```python
def reset(self) -> None:
    self.pos = (0.0, 0.0)
    self.heading = 0.0
    self.ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE, dtype=np.float64)
    self._pool()
```

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 78-83</sub>

```python
def _pool(self) -> None:
    self.sector_ranges, self.sector_closeness = lp.pool_to_sectors(
        self.ranges,
        self.bearings,
        safe_width_m=FEASIBILITY_SAFE_WIDTH,
    )
```

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 85-96</sub>

```python
def repool(self, ranges) -> None:
    """Adopt gated ranges and re-pool the sector branch from them.

    The pooled `c_t` branch must be built from the **post-gate** scan
    (01 section 3.1).  Until 03a section 1.2 put facility walls in the raw scan there was
    nothing for the gate to remove, so pooling from the raw ranges gave an
    identical answer and the ordering error was invisible -- the walls then
    flooded 624 of 720 beams straight into the obstacle branch, and the
    policy would have learned to treat the basin as an obstacle field.
    """
    self.ranges = np.asarray(ranges, dtype=np.float64).copy()
    self._pool()
```

`repool` takes **gated** ranges (with returns from beyond the boundary removed) and pools them
again. The sectors must be built from the gated scan. Otherwise the simulated facility walls flood
the obstacle branch.

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 98-142</sub>

```python
def scan(self, pos, heading_deg: float, obstacles=None) -> np.ndarray:
    """Cast all 720 beams from `pos` against `obstacles`, then repool.

    `obstacles` is a sequence of polygons, each a sequence of (x, y).  Both
    static obstacles and target-ship hulls go in here -- the tracker
    separates them by estimated speed, not by how they were drawn.
    """
    self.heading = float(heading_deg)
    heading_rad = np.radians(self.heading)
    # The sensor is mounted forward of the vessel origin.
    origin_x = float(pos[0]) + LIDAR_OFFSET_M * np.sin(heading_rad)
    origin_y = float(pos[1]) + LIDAR_OFFSET_M * np.cos(heading_rad)
    self.pos = (origin_x, origin_y)

    beam_angles = np.radians(self.heading + self.bearings)
    beam_x = cfg.LIDAR_RANGE * np.sin(beam_angles)
    beam_y = cfg.LIDAR_RANGE * np.cos(beam_angles)
    ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE, dtype=np.float64)

    for (ex0, ey0), (ex1, ey1) in _polygon_edges(obstacles):
        edge_x = ex1 - ex0
        edge_y = ey1 - ey0
        denom = beam_x * edge_y - beam_y * edge_x
        if not np.any(denom != 0.0):
            continue

        to_edge_x = ex0 - origin_x
        to_edge_y = ey0 - origin_y
        with np.errstate(divide="ignore", invalid="ignore"):
            # t runs along the beam, s along the edge; both in [0, 1] on a hit.
            t = (to_edge_x * edge_y - to_edge_y * edge_x) / denom
            s = (to_edge_x * beam_y - to_edge_y * beam_x) / denom

        hit = (denom != 0.0) & (t >= 0.0) & (t <= 1.0) & (s >= 0.0) & (s <= 1.0)
        if not np.any(hit):
            continue

        # Zero the misses so parallel beams cannot spread NaN into the maths.
        t = np.where(hit, t, 0.0)
        dist = np.hypot(t * beam_x, t * beam_y)
        ranges = np.where(hit, np.minimum(ranges, dist), ranges)

    self.ranges = self._degrade(apply_min_range(ranges))
    self._pool()
    return self.ranges
```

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

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 144-157</sub>

```python
def _degrade(self, ranges: np.ndarray) -> np.ndarray:
    """Apply the aft occlusion mask and per-beam dropout.

    Both produce no-returns, which are indistinguishable from "nothing out
    there" and therefore read as max range -- deliberately the
    unsafe-looking choice, because it is what the hardware does.
    """
    r = np.asarray(ranges, dtype=np.float64)
    if np.any(self.aft_mask):
        r = np.where(self.aft_mask, cfg.LIDAR_RANGE, r)
    if self.dropout_p > 0.0:
        dropped = self.rng.random(r.shape) < self.dropout_p
        r = np.where(dropped, cfg.LIDAR_RANGE, r)
    return r
```

Masked beams and dropped beams become "no return" (16 m). That is the unsafe-looking choice, but it
is what the hardware does.

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 160-175</sub>

```python
def apply_min_range(ranges, min_range: float = cfg.LIDAR_MIN_RANGE,
                    max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Model the sensor's near dead zone.

    A real return closer than `min_range` is not reported at all, so it becomes
    a no-return -- which is indistinguishable from "nothing out there" and
    therefore maps to max range.  That is deliberately the unsafe-looking
    choice: it is what the hardware does, and hiding it in simulation would
    train the policy to trust returns it will not get.

    Set `cfg.LIDAR_MIN_RANGE = 0.0` to disable.
    """
    r = np.asarray(ranges, dtype=np.float64)
    if min_range <= 0.0:
        return r
    return np.where(r < float(min_range), float(max_range), r)
```

A return closer than 1 m is not reported by the real sensor, so it becomes "no return". A policy
trained without the dead zone would rely on returns that never arrive.

<sub>`static_dynamic_obstacles/src/asv_lidar.py`, lines 178-182</sub>

```python
def _polygon_edges(obstacles):
    """Yield every (start, end) segment of the given polygons."""
    for poly in obstacles or ():
        for i in range(len(poly)):
            yield poly[i], poly[(i + 1) % len(poly)]
```

---

## 7. Sector pooling (`lidar_pooling.py`)

### 7.1 Purpose

Reduces the 720 ranges to **27 sector values** covering ±135° about the bow, narrow ahead and wide
on the quarters. Each sector's value is not the nearest return but the **farthest distance the
vessel could travel within that sector without its hull width being blocked**: Meyer et al.'s
feasibility pooling, as in Paper 2. The value is then turned into a closeness in [0, 1].

### 7.2 Code

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 41-48</sub>

```python
def beam_bearings(n_beams: int = cfg.LIDAR_BEAMS) -> np.ndarray:
    """Bearing of every raw beam, in degrees, wrapped to [-180, 180).

    Bin 0 is dead ahead and bins advance clockwise (to starboard), matching the
    field logs, whose config line records `lidar_index0_deg=0`.
    """
    raw = np.arange(int(n_beams), dtype=np.float64) * (360.0 / float(n_beams))
    return (raw + 180.0) % 360.0 - 180.0
```

Beam i has bearing i × 0.5°, wrapped to [−180°, 180°): beam 0 is dead ahead and the bearings
increase to starboard.

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 51-66</sub>

```python
def sector_assignment(bearings: np.ndarray | None = None) -> np.ndarray:
    """Sector index for every beam; -1 for beams outside the pooled swath.

    This is the whole of the per-sector-Phi change.  Everything downstream just
    groups by the returned label.
    """
    if bearings is None:
        bearings = beam_bearings()
    edges = cfg.sector_edges()
    # `right=False` puts a beam exactly on an edge into the sector above it, so
    # sectors are half-open [lo, hi) and no beam is double-counted.
    idx = np.searchsorted(edges, np.asarray(bearings, dtype=np.float64), side="right") - 1
    outside = (idx < 0) | (idx >= cfg.LIDAR_SECTORS)
    idx = idx.astype(np.int64)
    idx[outside] = -1
    return idx
```

Assigns each beam to a sector by its **bearing**, using the sector edges. `searchsorted` finds where
each bearing falls among the sorted edges. Sectors are half-open [lo, hi), so no beam is counted
twice. Beams outside ±135° get −1 and belong to the tracker only.

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 69-72</sub>

```python
def sector_centres() -> np.ndarray:
    """Centre bearing of each sector, degrees."""
    edges = cfg.sector_edges()
    return (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
```

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 75-77</sub>

```python
def sector_spans() -> np.ndarray:
    """Angular span Phi of each sector, degrees."""
    return np.diff(cfg.sector_edges()).astype(np.float32)
```

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 80-87</sub>

```python
def closeness_from_ranges(sector_ranges, lidar_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Map ranges to [0, 1] closeness: 1 = touching, 0 = clear to max range.

    Identical to Paper 2, and reused verbatim by the boundary branch so the two
    normalisations cannot drift apart (01 section 3.2).
    """
    ranges = np.clip(np.asarray(sector_ranges, dtype=np.float32), 0.0, float(lidar_range))
    return np.clip(1.0 - ranges / float(lidar_range), 0.0, 1.0).astype(np.float32)
```

$$c = \operatorname{clip}(1 - r / 16,\ 0,\ 1)$$

A closeness of 1 means touching and 0 means clear to the maximum range. The boundary branch uses the
same function, so the two normalisations cannot drift apart.

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 90-133</sub>

```python
def feasibility_pool(sector_ranges, safe_width_m: float, neighbour_angle_rad: float) -> float:
    """Algorithm 1, after Meyer et al.  Unchanged from Paper 2.

    Sort the sector's beams by ascending range.  At each candidate distance
    level `xi`, sweep the sector in angular order and accumulate the widest
    contiguous opening formed by beams reaching past `xi`.  The arc between
    neighbouring beams at that range is `neighbour_angle_rad * xi`.  The first
    level with no opening wider than `safe_width_m` is the maximum feasible
    distance: the vessel cannot fit through anything beyond it.
    """
    x = np.asarray(sector_ranges, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return float(cfg.LIDAR_RANGE)
    if x.size == 1:
        return float(x[0])

    for idx in np.argsort(x):
        xi = float(x[idx])
        if xi <= 0.0:
            continue

        arc = max(neighbour_angle_rad * xi, 0.0)
        opening = 0.5 * arc
        opening_found = False

        for xj in x:
            if xj > xi:
                opening += arc
                if opening > safe_width_m:
                    opening_found = True
                    break
            else:
                # A blocking beam contributes half an arc, then closes the gap.
                opening += 0.5 * arc
                if opening > safe_width_m:
                    opening_found = True
                    break
                opening = 0.0

        if not opening_found:
            return xi

    # Every level was feasible, so the sector is clear out to its farthest beam.
    return float(np.max(x))
```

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

<sub>`static_dynamic_obstacles/src/lidar_pooling.py`, lines 136-164</sub>

```python
def pool_to_sectors(
    raw_ranges,
    bearings: np.ndarray | None = None,
    *,
    safe_width_m: float,
    lidar_range: float = cfg.LIDAR_RANGE,
    beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool a full raw scan into (sector_ranges, sector_closeness).

    `raw_ranges` is the whole revolution (720 beams).  Beams outside the pooled
    +/-135 deg swath are dropped here: the aft 90 deg belongs to the tracker.
    """
    raw = np.clip(np.asarray(raw_ranges, dtype=np.float64).reshape(-1), 0.0, float(lidar_range))
    if bearings is None:
        bearings = beam_bearings(raw.size)
    labels = sector_assignment(bearings)

    # theta is per-beam and constant; only the grouping above varies by sector.
    neighbour_angle = np.radians(float(beam_res_deg))

    pooled = np.full(cfg.LIDAR_SECTORS, float(lidar_range), dtype=np.float32)
    for s in range(cfg.LIDAR_SECTORS):
        beams = raw[labels == s]
        if beams.size:
            pooled[s] = feasibility_pool(beams, float(safe_width_m), neighbour_angle)

    pooled = np.clip(pooled, 0.0, float(lidar_range)).astype(np.float32)
    return pooled, closeness_from_ranges(pooled, lidar_range)
```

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

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 47-89</sub>

```python
class PoseNoise:
    """Localisation error injected into the boundary raycast.

    Holds a slowly-drifting offset plus per-step jitter, because rf2o error is
    dominated by accumulated drift rather than by independent noise -- a fresh
    draw each step would be far easier to average out than the real thing.

    All three magnitudes are `TODO(05)` and default to 0.0, i.e. disabled.  The
    hook exists so no consumer has to change when 05 lands its numbers.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None, *,
                 sigma_xy: float = cfg.BOUNDARY_POSE_NOISE_XY,
                 sigma_heading_deg: float = cfg.BOUNDARY_POSE_NOISE_HEADING_DEG,
                 walk: float = cfg.BOUNDARY_POSE_NOISE_WALK) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()
        self.sigma_xy = float(sigma_xy)
        self.sigma_heading_deg = float(sigma_heading_deg)
        self.walk = float(walk)
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.sigma_xy > 0.0 or self.sigma_heading_deg > 0.0 or self.walk > 0.0

    def reset(self) -> None:
        self._drift = np.zeros(2, dtype=np.float64)

    def perturb(self, x: float, y: float, heading_deg: float) -> Tuple[float, float, float]:
        """Return the pose the estimator would have reported."""
        if not self.enabled:
            return float(x), float(y), float(heading_deg)

        if self.walk > 0.0:
            self._drift += self.rng.normal(0.0, self.walk, size=2)
        jitter = self.rng.normal(0.0, self.sigma_xy, size=2) if self.sigma_xy > 0.0 else 0.0
        dh = self.rng.normal(0.0, self.sigma_heading_deg) if self.sigma_heading_deg > 0.0 else 0.0

        return (
            float(x + self._drift[0] + (jitter[0] if self.sigma_xy > 0.0 else 0.0)),
            float(y + self._drift[1] + (jitter[1] if self.sigma_xy > 0.0 else 0.0)),
            float(heading_deg + dh),
        )
```

The rays are computed from an estimated pose, so they inherit localisation error. Training adds it,
so the policy never sees a perfect boundary:

- per-step jitter, normal with 0.03 m and 0.2° standard deviations;
- an optional slowly drifting offset (a random walk, 0 by default).

`perturb` returns the pose the estimator would have reported.

### 8.3 Ray casting

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 95-99</sub>

```python
def _segments(polygon: Polygon, closed: bool = True):
    n = len(polygon)
    last = n if closed else n - 1
    for i in range(last):
        yield polygon[i], polygon[(i + 1) % n]
```

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 102-124</sub>

```python
def raycast_polygon(origin: Point, bearing_deg: float, polygon: Polygon,
                    max_range: float = cfg.BOUNDARY_MAX_RANGE) -> float:
    """Distance from `origin` along `bearing_deg` to the first polygon edge.

    Bearings are compass-style, matching the rest of the codebase: 0 deg is +y
    and angles increase clockwise.  Returns `max_range` if nothing is hit.
    """
    ox, oy = float(origin[0]), float(origin[1])
    a = np.radians(float(bearing_deg))
    dx, dy = np.sin(a), np.cos(a)

    best = float(max_range)
    for (x0, y0), (x1, y1) in _segments(polygon):
        ex, ey = x1 - x0, y1 - y0
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-12:
            continue                                   # parallel
        wx, wy = x0 - ox, y0 - oy
        t = (wx * ey - wy * ex) / denom                 # along the ray
        s = (wx * dy - wy * dx) / denom                 # along the edge
        if 0.0 <= t < best and 0.0 <= s <= 1.0:
            best = float(t)
    return best
```

The same ray–segment intersection as the LiDAR (section 6.2), for one ray. It keeps the nearest hit
with $0 \le t$ and $0 \le s \le 1$, where t is now in metres because the direction is a unit vector.

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 127-143</sub>

```python
def boundary_scan(x: float, y: float, heading_deg: float, polygon: Polygon, *,
                  bearings_deg: Sequence[float] = cfg.BOUNDARY_BEARINGS_DEG,
                  max_range: float = cfg.BOUNDARY_MAX_RANGE,
                  pose_noise: Optional[PoseNoise] = None) -> np.ndarray:
    """The `boundary` observation branch: 7 rays, normalised to closeness.

    Normalisation is `lidar_pooling.closeness_from_ranges`, the identical
    function `c_t` uses, so the two branches cannot drift apart (01 section 3.2).
    """
    if pose_noise is not None:
        x, y, heading_deg = pose_noise.perturb(x, y, heading_deg)

    ranges = np.array(
        [raycast_polygon((x, y), heading_deg + b, polygon, max_range) for b in bearings_deg],
        dtype=np.float32,
    )
    return closeness_from_ranges(ranges, max_range)
```

The observation's boundary branch: perturb the pose, cast the 7 rays relative to the perturbed
heading, and convert the ranges to closeness with the LiDAR's function.

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 146-153</sub>

```python
def boundary_ranges(x: float, y: float, heading_deg: float, polygon: Polygon, *,
                    bearings_deg: Sequence[float] = cfg.BOUNDARY_BEARINGS_DEG,
                    max_range: float = cfg.BOUNDARY_MAX_RANGE) -> np.ndarray:
    """Raw metric ranges, for tests, rendering and diagnostics."""
    return np.array(
        [raycast_polygon((x, y), heading_deg + b, polygon, max_range) for b in bearings_deg],
        dtype=np.float32,
    )
```

### 8.4 Gating

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 159-177</sub>

```python
def points_in_polygon(px, py, polygon: Polygon) -> np.ndarray:
    """Vectorised ray-crossing test over many points at once.

    Loops over the polygon's edges (a handful) rather than over the points
    (720 per scan), which is what keeps `gate_beams` off the critical path.
    """
    px = np.atleast_1d(np.asarray(px, dtype=np.float64))
    py = np.atleast_1d(np.asarray(py, dtype=np.float64))
    poly = np.asarray(polygon, dtype=np.float64)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)

    inside = np.zeros(px.shape, dtype=bool)
    for i in range(len(poly)):
        straddles = (y0[i] > py) != (y1[i] > py)
        dy = y1[i] - y0[i]
        x_cross = (x1[i] - x0[i]) * (py - y0[i]) / (dy if abs(dy) > 1e-300 else 1e-300) + x0[i]
        inside ^= straddles & (px < x_cross)
    return inside
```

The **ray-crossing (even-odd) test** for many points at once: a horizontal ray from a point crosses
the polygon's edges an odd number of times exactly when the point is inside. For each edge, the
points whose y lies between the edge's end points are found, and the x where the edge crosses that
y is computed. Each crossing to the right of the point flips its inside flag (`^=`, exclusive or).
The loop runs over the polygon's few edges rather than the hundreds of points.

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 180-182</sub>

```python
def point_in_polygon(px: float, py: float, polygon: Polygon) -> bool:
    """Scalar convenience wrapper over `points_in_polygon`."""
    return bool(points_in_polygon(px, py, polygon)[0])
```

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 185-228</sub>

```python
def gate_beams(ranges, bearings_deg, x: float, y: float, heading_deg: float,
               polygon: Polygon, *, margin: float = cfg.BOUNDARY_GATE_MARGIN,
               max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Discard returns whose endpoint falls outside the boundary polygon.

    Applied **identically** in simulation and in the field so the two pipelines
    are equivalent.  In simulation the raycast never sees the border in the
    first place, so this is a no-op there and a real filter in the field --
    which is exactly the property that makes the two comparable.

    The margin is drawn from localisation uncertainty.  Too tight gates out real
    obstacles near the wall; too loose lets beyond-wall clutter through.  Both
    failure modes are worth measuring and reporting: the gate is a load-bearing
    component of the perception stack, not a tidying step.
    """
    r = np.asarray(ranges, dtype=np.float64).copy()
    b = np.asarray(bearings_deg, dtype=np.float64)
    a = np.radians(float(heading_deg) + b)
    ex = float(x) + r * np.sin(a)
    ey = float(y) + r * np.cos(a)

    # A beam at max range never hit anything, so it has nothing to gate.  Only
    # the beams that actually returned need testing, which is usually well
    # under half of them.
    hit = r < float(max_range) - 1e-6
    if not np.any(hit):
        return r

    keep = np.ones(r.shape, dtype=bool)
    px, py = ex[hit], ey[hit]
    inside = points_in_polygon(px, py, polygon)

    # **Only the points that fell outside need a distance.**  A point already
    # inside the polygon is kept whatever the margin says, and the perpendicular
    # distance is the expensive half of this function -- it is O(points x edges),
    # and the corridor polygon has two orders more edges than the rectangle it
    # replaced.  Restricting it to the outside points made the gate 43% of the
    # step instead of the dominant cost.
    if float(margin) > 0.0 and not np.all(inside):
        outside = ~inside
        near = points_boundary_distance(px[outside], py[outside], polygon) <= float(margin)
        inside[outside] = near
    keep[hit] = inside
    return np.where(keep, r, float(max_range))
```

1. The end point of every beam that returned is computed. Beams at the maximum range hit nothing
   and are left alone.
2. End points inside the polygon are kept.
3. Only the end points outside are tested further: those within the margin (0.30 m) of the boundary
   are also kept, because localisation error can put a real obstacle just outside.
4. The removed beams become "no return".

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 231-252</sub>

```python
def points_boundary_distance(px, py, polygon: Polygon) -> np.ndarray:
    """Shortest distance from each point to the polygon's boundary.

    Used instead of inflating the polygon.  Inflation about the centroid gives
    an *anisotropic* margin -- a wall far from the centroid along one axis moves
    mostly along that axis, so the effective margin varies around the outline.
    The gate margin comes from localisation uncertainty, which is isotropic, so
    a true perpendicular distance is the right test.  It is also correct for
    non-convex outlines, which the channel generator in 03 will produce.
    """
    p = np.stack([np.atleast_1d(np.asarray(px, dtype=np.float64)),
                  np.atleast_1d(np.asarray(py, dtype=np.float64))], axis=-1)
    poly = np.asarray(polygon, dtype=np.float64)
    start = poly
    seg = np.roll(poly, -1, axis=0) - poly
    len_sq = np.einsum("ij,ij->i", seg, seg)

    offset = p[:, None, :] - start[None, :, :]                 # (N, M, 2)
    t = np.einsum("nmj,mj->nm", offset, seg) / np.where(len_sq < 1e-18, 1.0, len_sq)
    t = np.clip(t, 0.0, 1.0)
    closest = start[None, :, :] + t[..., None] * seg[None, :, :]
    return np.linalg.norm(p[:, None, :] - closest, axis=-1).min(axis=1)
```

The shortest distance from each point to the polygon's outline, vectorised over all points and all
edges. For each point and edge, the parameter of the nearest point on the edge is the projection
$t = (p - a)\cdot(b - a) / |b - a|^2$, clipped to [0, 1]. The distance is taken to that nearest
point, and the minimum over the edges is kept. `einsum` computes the dot products for all pairs at
once. A true perpendicular distance gives the same margin in every direction, which inflating the
polygon about its centre would not, and it works for non-convex outlines.

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 255-257</sub>

```python
def boundary_distance(px: float, py: float, polygon: Polygon) -> float:
    """Scalar convenience wrapper over `points_boundary_distance`."""
    return float(points_boundary_distance(px, py, polygon)[0])
```

<sub>`static_dynamic_obstacles/src/boundary_raycast.py`, lines 260-262</sub>

```python
def rectangle(width: float, height: float, x0: float = 0.0, y0: float = 0.0) -> Polygon:
    """The Paper 2 basin outline, as a boundary polygon."""
    return [(x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height)]
```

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
