<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_vessel_sensors.md and the source code; edit the template or templates/descriptions, not this file. -->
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

Constants are explained in `rl_policy_constants.md`; the identification of the vessel model, its
validation and the related scripts in `vessel_model.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Move the simulated vessel, and produce what its LiDAR and map would give. |
| **Input** | rudder [%] and propeller command [rpm-units]; the obstacles of the scene |
| **Output** | the vessel's state; 720 ranges [m], 27 sector closeness values and 7 boundary rays |
| **Used by** | the environment, the safety layer and the field bridge |
| **Read first** | [rl_policy_constants.md](rl_policy_constants.md) |
| **Read next** | [rl_policy_world.md](rl_policy_world.md) |

## Contents

- [1. Frames and sign conventions](#1-frames-and-sign-conventions)
- [2. The identified vessel model (`bluefin/dynamics.py`)](#2-the-identified-vessel-model-bluefindynamicspy)
- [3. Randomised vessels (`bluefin/ship_model_v3.sample_params`)](#3-randomised-vessels-bluefinship_model_v3sample_params)
- [4. The simulator's vessel (`ship.py`)](#4-the-simulators-vessel-shippy)
- [5. The stop test (`stopping.py`)](#5-the-stop-test-stoppingpy)
- [6. The LiDAR (`asv_lidar.py`)](#6-the-lidar-asv_lidarpy)
- [7. Sector pooling (`lidar_pooling.py`)](#7-sector-pooling-lidar_poolingpy)
- [8. The boundary branch and the gate (`boundary_raycast.py`)](#8-the-boundary-branch-and-the-gate-boundary_raycastpy)
- [9. Glossary](#9-glossary)
- [Index](#index)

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

A **3-degree-of-freedom manoeuvring model** (surge, sway, yaw) identified from the July 2026 field
logs: fitted on 2026-07-02 and validated on 2026-07-03. Hull, propeller and rudder forces are added
separately, as in the MMG form, with parameters in physical units. The state of each vessel is

$$s = [u,\ v,\ r,\ \psi,\ \delta,\ x,\ y]$$

with δ the actual rudder angle; the code works on batches of vessels (shape (7, N)), and the
simulator uses a batch of one.

$$m_{11}\dot u = T - X_{uu}u^+|u^+| - X_{vv}v^2 - X_{rr}(Lr)^2 - X_\delta|F_N||\sin\delta| + m_{22}vr$$

$$m_{22}\dot v = -Y_v u^+ v - Y_{vv}v|v| - (1 + a_H)\,k_R F_N\cos\delta - m_{11}u^+ r$$

$$m_{33}\dot r = -N_r u^+ r - N_{rr} r|r| - N_{uv}u^+ v + (m_{11} - m_{22})u^+ v - x_{arm}k_R F_N\cos\delta$$

with the thrust $T = T_{12}(n/12)^2$, the rudder's normal force $F_N$ from its angle of attack in
the propeller-and-hull inflow, a transport delay and a first-order servo in front of the rudder,
and one RK4 step per call. The equations, every force term, the identification that produced the
parameters, its validation and its known limits are explained in **`vessel_model.md`**
(sections 3 to 9).

---

## 3. Randomised vessels (`bluefin/ship_model_v3.sample_params`)

Training uses a different vessel in each episode, so the policy does not over-fit one parameter
estimate. A draw blends two of the 28 bootstrap parameter vectors of the identification with a
random weight, widens the spread about their mean by `scale` (1.0 in training), adds a small
jitter (5 % of each parameter's spread) and keeps each parameter's sign. Whole vectors are blended
because the parameters are correlated (`k_R`, `N_r` and `N_uv` all scale the yaw response);
independent draws would produce vessels that are unstable or turn the wrong way. The code is
explained in `vessel_model.md`, section 9.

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/ship.py#L27"><code>static_dynamic_obstacles/src/ship.py</code></a>, lines 27–66 (40 lines)</summary>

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

# --- Geometry, from the identified model -----------------------------------------------------
VESSEL_LENGTH = dyn.VESSEL_LENGTH
VESSEL_WIDTH = dyn.VESSEL_WIDTH
HULL_MARGIN = dyn.HULL_MARGIN
LIDAR_OFFSET_M = dyn.LIDAR_OFFSET_M
MASS = dyn.MASS
M11 = dyn.M11                           # surge mass including added mass

# --- Actuation -------------------------------------------------------------------------------
MAX_RUD_ANGLE = dyn.MAX_RUD_ANGLE_DEG   # 40 deg

# Rate limit of the bridge on the rudder command; 50 %/s of 40 deg is 20 deg/s.
COMMAND_RATE_PCT_S = 50.0
MAX_RUD_RATE_DPS = COMMAND_RATE_PCT_S / 100.0 * MAX_RUD_ANGLE     # 20 deg/s

# Reverse thrust as a share of the forward thrust at the same command.  Assumed: fixed-pitch
# propellers typically give 0.5-0.7 astern.
REVERSE_THRUST_EFFICIENCY = 0.5

SUB_DT = 0.05                            # largest integration step [s]

# --- Identified parameters, re-exported ------------------------------------------------------
IDENTIFIED: Dict[str, float] = dict(_v3.IDENTIFIED)
BOOTSTRAP = _v3.BOOTSTRAP
sample_params = _v3.sample_params
```

</details>

### 4.3 Thrust helpers

**`forward_thrust`, `braking_thrust` and `steady_speed`**

`steady_speed(rpm)` is the straight-line speed where thrust equals drag ($T(n, u) = X_{uu}u^2$).
It is found by **bisection**: the interval [0, 5] m/s is halved 80 times, keeping the half where the
net force changes sign. At 6 rpm units it is 0.558 m/s, which is `U_REF`.

<a id="ship.forward_thrust"></a>

#### `forward_thrust()`

Identified forward thrust at a command, newtons (zero for rpm <= 0).

```python
forward_thrust(rpm, params=None, u=0.0) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rpm` | `float` |  | propulsion command [rpm units]; negative brakes |
| `params` | `Optional[Dict[str, float]]` | `None` | identified parameters of the vessel by name; None takes the shipped set |
| `u` | `float` | `0.0` | surge speed [m/s] |

**Returns** `float` – thrust [N]

**Used by** [`braking_thrust`](#ship.braking_thrust), [`steady_speed`](#ship.steady_speed)

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L69), lines 69–74</sub>

```python
def forward_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   u: float = 0.0) -> float:
    """Identified forward thrust at a command, newtons (zero for rpm <= 0)."""
    p = IDENTIFIED if params is None else params
    pa = {k: np.array([float(v)]) for k, v in p.items()}
    return float(dyn.thrust(np.array([float(rpm)]), np.array([float(u)]), pa)[0])
```

<a id="ship.braking_thrust"></a>

#### `braking_thrust()`

Reverse thrust at a negative command [N], from the forward law and the reverse efficiency.

```python
braking_thrust(rpm, params=None, efficiency=REVERSE_THRUST_EFFICIENCY) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rpm` | `float` |  | propulsion command [rpm units]; negative brakes |
| `params` | `Optional[Dict[str, float]]` | `None` | identified parameters of the vessel by name; None takes the shipped set |
| `efficiency` | `float` | `REVERSE_THRUST_EFFICIENCY` | reverse thrust as a share of the forward thrust |

**Returns** `float` – thrust [N]

**Used by** `safety_feedback._feedback_bank`, `safety_observer.advance_ego`, `safety_prediction.rollout_seq`, [`safety_v2.rollout`](safety_layer.md#safety_v2.rollout), [`safety_v20_contingency.rollout_states`](safety_layer.md#safety_v20_contingency.rollout_states) and 2 more

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L77), lines 77–82</sub>

```python
def braking_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   efficiency: float = REVERSE_THRUST_EFFICIENCY) -> float:
    """Reverse thrust at a negative command [N], from the forward law and the reverse efficiency."""
    if rpm >= 0.0:
        return 0.0
    return float(efficiency) * forward_thrust(abs(rpm), params, u=0.0)
```

<a id="ship.steady_speed"></a>

#### `steady_speed()`

Steady speed on a straight course at a command [m/s], from thrust = drag.

```python
steady_speed(rpm, params=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rpm` | `float` |  | propulsion command [rpm units]; negative brakes |
| `params` | `Optional[Dict[str, float]]` | `None` | identified parameters of the vessel by name; None takes the shipped set |

**Returns** `float` – speed [m/s]

**Example**

```python
>>> steady_speed(0.0)
0.0
```

**Used by** `calibration_tests.main`

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L85), lines 85–95</sub>

```python
def steady_speed(rpm: float, params: Optional[Dict[str, float]] = None) -> float:
    """Steady speed on a straight course at a command [m/s], from thrust = drag."""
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

### 4.4 The model

**`__init__` and `set_params`**

Adopts a parameter set (a randomised draw, typically). The actuator delay buffer is cleared,
because its length depends on `rud_delay`, and a stale buffer would carry the previous vessel's
delay into the next episode.

<a id="ship.ShipModel.__init__"></a>

#### `ShipModel.__init__()`

Create a vessel at rest at the origin, heading +y.

```python
ShipModel.__init__(
    params=None, sub_dt=SUB_DT, reverse_efficiency=REVERSE_THRUST_EFFICIENCY) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, float]]` | `None` | identified parameters of the vessel by name; None takes the shipped set |
| `sub_dt` | `float` | `SUB_DT` | longest integration step [s] |
| `reverse_efficiency` | `float` | `REVERSE_THRUST_EFFICIENCY` | reverse thrust as a share of the forward thrust |

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L101), lines 101–107</sub>

```python
def __init__(self, params: Optional[Dict[str, float]] = None, *,
             sub_dt: float = SUB_DT,
             reverse_efficiency: float = REVERSE_THRUST_EFFICIENCY) -> None:
    self.sub_dt = float(sub_dt)
    self.reverse_efficiency = float(reverse_efficiency)
    self.set_params(IDENTIFIED if params is None else params)
    self.reset()
```

<a id="ship.ShipModel.set_params"></a>

#### `ShipModel.set_params()`

Take over a parameter set and clear the rudder delay line, whose length depends on it.

```python
ShipModel.set_params(params) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `params` | `Dict[str, float]` | identified parameters of the vessel by name; None takes the shipped set |

**Used by** `env.ASVLidarEnv.reset`, [`ShipModel.__init__`](#ship.ShipModel.__init__), `twin.TwinEnv.__init__`

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L110), lines 110–115</sub>

```python
def set_params(self, params: Dict[str, float]) -> None:
    """Take over a parameter set and clear the rudder delay line, whose length depends on it."""
    self.p = {k: float(v) for k, v in params.items()}
    self._pa = {k: np.array([v]) for k, v in self.p.items()}
    self._cmd_buf = deque()
    self._buf_dt = None
```

**`reset` and `state_dict`**

The properties read the state vector: `u`, `v`, `yaw_rate` (rad/s), `heading_deg`, `rudder_deg`.
`state_dict` gives them all, with position and speed.

<a id="ship.ShipModel.reset"></a>

#### `ShipModel.reset()`

Put the vessel back at rest at the origin.

```python
ShipModel.reset() -> None
```

**Used by** [`ShipModel.__init__`](#ship.ShipModel.__init__)

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L118), lines 118–123</sub>

```python
def reset(self) -> None:
    self._s = np.zeros((7, 1))
    self._cmd_buf = deque()
    self._buf_dt = None
    self.last_braking_force = 0.0
    self.last_astern_impulse = 0.0
```

<a id="ship.ShipModel.state_dict"></a>

#### `ShipModel.state_dict()`

The present motion as a dictionary.

```python
ShipModel.state_dict() -> Dict[str, float]
```

**Returns** `Dict[str, float]` – speeds [m/s], yaw rate [rad/s] and [deg/s], heading and rudder angle [deg], position [m]

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L148), lines 148–159</sub>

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

<a id="ship.ShipModel._delayed_command"></a>

#### `ShipModel._delayed_command()`

Pure delay of the rudder command, as in `ship_model_v3.ShipModel`.

```python
ShipModel._delayed_command(delta_cmd, dt) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `delta_cmd` | `float` | commanded rudder angle [rad] |
| `dt` | `float` | time step [s] |

**Returns** `float` – the angle that reaches the rudder now [rad]

**How it works**

The **transport delay**: a first-in, first-out queue (`deque`) with room for
n = round(delay / dt) commands. A command comes out n steps after it went in. Before the queue is
full, the current command passes straight through, exactly as in the reference model.

**Used by** [`ShipModel.update`](#ship.ShipModel.update)

<sub>Source: [`static_dynamic_obstacles/src/ship.py`](../asv-lidar/static_dynamic_obstacles/src/ship.py#L162), lines 162–172</sub>

```python
def _delayed_command(self, delta_cmd: float, dt: float) -> float:
    """Pure delay of the rudder command, as in `ship_model_v3.ShipModel`."""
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

<a id="ship.ShipModel.update"></a>

#### `ShipModel.update()`

Advance `dt` seconds; return (dx, dy, heading_deg, yaw_rate_degps).

```python
ShipModel.update(rpm, rud, dt) -> Tuple[float, float, float, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rpm` | `float` | propulsion command [rpm units]; negative brakes |
| `rud` | `float` | rudder command [%], positive to starboard |
| `dt` | `float` | time step [s] |

**Returns** `Tuple[float, float, float, float]` – `(dx [m], dy [m], heading [deg], yaw rate [deg/s])`

**Raises** `ValueError`

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/ship.py#L175"><code>static_dynamic_obstacles/src/ship.py</code></a>, lines 175–209 (35 lines)</summary>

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
    # Impulse of the reverse thrust after the vessel has stopped, which would drive it astern.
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

</details>

---

## 5. The stop test (`stopping.py`)

### 5.1 Purpose

The safety layer and the reward ask: "would stopping now clear the target?". A first version
assumed the own ship stops **where it is**. A braking vessel keeps moving forward while it slows,
so that test approved stops the vessel then slid into. The stop test instead computes the closest
approach of the target's constant-velocity track to the own ship **along its braking path**, and
then while it lies stopped.

### 5.2 Code

`_profile(u0, mode)` simulates a stop on the nominal hull, from surge u0 in cm/s, in 0.05 s steps:

- **`latch`:** full astern (S2 = −100), at most 8 s: the emergency stop;
- **`coast`:** propulsion at the policy's lowest setting (0), at most 20 s: the policy's own
  slowdown.

It returns the time and the distance travelled until the speed drops to the stop speed.
`@lru_cache` remembers up to 1,024 results, so each speed is simulated once. The field bridge
replaces this function with a precomputed table (`field_trials_bridge.md`, section 4.3).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/stopping.py#L21"><code>static_dynamic_obstacles/src/stopping.py</code></a>, lines 21–42 (22 lines)</summary>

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

</details>

**`braking_profile` and `_cpa_from`**

The **closest point of approach** of a point moving at constant velocity v from relative position
$r_0$: the time of closest approach is $t^* = \max(0, -\,r_0\cdot v / |v|^2)$, and the distance is
$|r_0 + v\,t^*|$. Without relative motion it is the current distance.

<a id="stopping.braking_profile"></a>

#### `braking_profile()`

(time [s], distance along the heading [m]) from surge `u0` until the vessel has stopped.

```python
braking_profile(u0, mode='latch') -> Tuple[np.ndarray, np.ndarray]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `u0` | `float` |  | surge speed at the start [m/s] |
| `mode` | `str` | `'latch'` | how the vessel slows down: `latch` full astern, as in an emergency stop; `coast` the slowest the policy can command |

**Returns** `Tuple[np.ndarray, np.ndarray]` – `(time [s], distance [m])`

**Used by** [`dcpa_over_stop`](#stopping.dcpa_over_stop)

<sub>Source: [`static_dynamic_obstacles/src/stopping.py`](../asv-lidar/static_dynamic_obstacles/src/stopping.py#L45), lines 45–50</sub>

```python
def braking_profile(u0: float, mode: str = "latch") -> Tuple[np.ndarray, np.ndarray]:
    """(time [s], distance along the heading [m]) from surge `u0` until the vessel has stopped.

    Nominal hull, cached per cm/s; a single point if it is already below the stop speed.
    """
    return _profile(int(round(max(float(u0), 0.0) * 100.0)), mode)
```

<a id="stopping._cpa_from"></a>

#### `_cpa_from()`

Closest distance of a point that moves at constant velocity.

```python
_cpa_from(r0, v) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `r0` | `np.ndarray` | position now, relative to the own ship [m] |
| `v` | `np.ndarray` | relative velocity [m/s] |

**Returns** `float` – distance [m]

**Used by** [`dcpa_over_stop`](#stopping.dcpa_over_stop)

<sub>Source: [`static_dynamic_obstacles/src/stopping.py`](../asv-lidar/static_dynamic_obstacles/src/stopping.py#L53), lines 53–58</sub>

```python
def _cpa_from(r0: np.ndarray, v: np.ndarray) -> float:
    speed_sq = float(v @ v)
    if speed_sq <= 1e-12:
        return float(np.linalg.norm(r0))
    t = max(0.0, -float(r0 @ v) / speed_sq)
    return float(np.linalg.norm(r0 + v * t))
```

<a id="stopping.dcpa_over_stop"></a>

#### `dcpa_over_stop()`

Smallest centre distance to a target while the own ship stops and afterwards [m].

```python
dcpa_over_stop(rng, alpha_deg, ct_deg, speed_ts, u_own, mode='latch') -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` | `float` |  | range to the target [m] |
| `alpha_deg` | `float` |  | relative bearing of the target [deg] |
| `ct_deg` | `float` |  | heading-crossing angle: target heading less own heading [deg] |
| `speed_ts` | `float` |  | target speed [m/s] |
| `u_own` | `float` |  | own surge speed now [m/s] |
| `mode` | `str` | `'latch'` | how the vessel slows down: `latch` full astern, as in an emergency stop; `coast` the slowest the policy can command |

**Returns** `float` – distance [m]

**How it works**

In the own ship's frame (heading +y):

1. The target starts at range `rng` and relative bearing α, and moves at its speed on relative
   course CT.
2. During braking, the own ship's position is (0, s(t)), and the relative position is
   $r_0 + v\,t - (0, s(t))$. Its minimum over the profile is the closest approach while braking.
3. After the stop, the closest approach of the remaining relative motion is computed in closed
   form.
4. The result is the smaller of the two. A vessel already below the stop speed gives the
   stationary closest approach.

**Used by** `context.EncounterContext.dcpa_if_stopped`, `context.EncounterContext.dcpa_if_slowed`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/stopping.py#L61"><code>static_dynamic_obstacles/src/stopping.py</code></a>, lines 61–80 (20 lines)</summary>

```python
def dcpa_over_stop(rng: float, alpha_deg: float, ct_deg: float, speed_ts: float, u_own: float,
                   mode: str = "latch") -> float:
    """Smallest centre distance to a target while the own ship stops and afterwards [m].

    Own-ship frame, heading +y.  The target starts at range `rng` and relative bearing `alpha_deg`,
    and runs at `speed_ts` on the relative course `ct_deg`.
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

</details>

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

<a id="asv_lidar.Lidar.__init__"></a>

#### `Lidar.__init__()`

Prepare the beam and sector bearings and an empty scan.

```python
Lidar.__init__(
    aft_mask_half_deg=cfg.LIDAR_AFT_MASK_HALF_DEG, dropout_p=cfg.LIDAR_DROPOUT_P, rng=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `aft_mask_half_deg` | `float` | `cfg.LIDAR_AFT_MASK_HALF_DEG` | half-width of the masked arc astern [deg]; 0 masks nothing |
| `dropout_p` | `float` | `cfg.LIDAR_DROPOUT_P` | probability that a beam is lost |
| `rng` |  | `None` | random number generator (`numpy.random.Generator`) |

**How it works**

- The beam bearings and sector centres are computed once.
- The aft mask marks the beams within `aft_mask_half_deg` of dead astern, if a mask is set.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L30"><code>static_dynamic_obstacles/src/asv_lidar.py</code></a>, lines 30–44 (15 lines)</summary>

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

</details>

**`reset`, `_pool` and `repool`**

`repool` takes **gated** ranges (with returns from beyond the boundary removed) and pools them
again. The sectors must be built from the gated scan. Otherwise the simulated facility walls flood
the obstacle branch.

<a id="asv_lidar.Lidar.reset"></a>

#### `Lidar.reset()`

Clear the scan.

```python
Lidar.reset() -> None
```

**Used by** [`Lidar.__init__`](#asv_lidar.Lidar.__init__)

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L46), lines 46–50</sub>

```python
def reset(self) -> None:
    self.pos = (0.0, 0.0)
    self.heading = 0.0
    self.ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE, dtype=np.float64)
    self._pool()
```

<a id="asv_lidar.Lidar._pool"></a>

#### `Lidar._pool()`

Pool the present ranges into sectors.

```python
Lidar._pool() -> None
```

**Used by** [`Lidar.reset`](#asv_lidar.Lidar.reset), [`Lidar.repool`](#asv_lidar.Lidar.repool), [`Lidar.scan`](#asv_lidar.Lidar.scan), [`p3_bridge.LiveEnv._supplied_scan`](field_trials_bridge.md#p3_bridge.LiveEnv._supplied_scan), `p3_target_hull_study.episode`

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L52), lines 52–57</sub>

```python
def _pool(self) -> None:
    self.sector_ranges, self.sector_closeness = lp.pool_to_sectors(
        self.ranges,
        self.bearings,
        safe_width_m=FEASIBILITY_SAFE_WIDTH,
    )
```

<a id="asv_lidar.Lidar.repool"></a>

#### `Lidar.repool()`

Take over the gated ranges and pool them again, so that walls do not reach the policy.

```python
Lidar.repool(ranges) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ranges` | range of every beam after the boundary gate [m] |

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive)

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L59), lines 59–62</sub>

```python
def repool(self, ranges) -> None:
    """Take over the gated ranges and pool them again, so that walls do not reach the policy."""
    self.ranges = np.asarray(ranges, dtype=np.float64).copy()
    self._pool()
```

<a id="asv_lidar.Lidar.scan"></a>

#### `Lidar.scan()`

Cast all beams from `pos` against `obstacles` (panels and target hulls), then pool.

```python
Lidar.scan(pos, heading_deg, obstacles=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `pos` |  |  | position of the vessel (x, y) [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `obstacles` |  | `None` | static obstacles, each a list of corners (x, y) [m] |

**Returns** `np.ndarray` – range of every beam [m]

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L64"><code>static_dynamic_obstacles/src/asv_lidar.py</code></a>, lines 64–103 (40 lines)</summary>

```python
def scan(self, pos, heading_deg: float, obstacles=None) -> np.ndarray:
    """Cast all beams from `pos` against `obstacles` (panels and target hulls), then pool."""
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

</details>

<a id="asv_lidar.Lidar._degrade"></a>

#### `Lidar._degrade()`

Apply the masked arc astern and the random loss of beams.

```python
Lidar._degrade(ranges) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ranges` | `np.ndarray` | range of every beam [m] |

**Returns** `np.ndarray` – range of every beam [m]

**How it works**

Masked beams and dropped beams become "no return" (16 m). That is the unsafe-looking choice, but it
is what the hardware does.

**Used by** [`Lidar.scan`](#asv_lidar.Lidar.scan), [`p3_bridge.LiveEnv._supplied_scan`](field_trials_bridge.md#p3_bridge.LiveEnv._supplied_scan)

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L105), lines 105–113</sub>

```python
def _degrade(self, ranges: np.ndarray) -> np.ndarray:
    """Apply the masked arc astern and the random loss of beams."""
    r = np.asarray(ranges, dtype=np.float64)
    if np.any(self.aft_mask):
        r = np.where(self.aft_mask, cfg.LIDAR_RANGE, r)
    if self.dropout_p > 0.0:
        dropped = self.rng.random(r.shape) < self.dropout_p
        r = np.where(dropped, cfg.LIDAR_RANGE, r)
    return r
```

<a id="asv_lidar.apply_min_range"></a>

#### `apply_min_range()`

Returns closer than `min_range` are lost, i.e. read as the maximum range.

```python
apply_min_range(ranges, min_range=cfg.LIDAR_MIN_RANGE, max_range=cfg.LIDAR_RANGE) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | range of every beam [m] |
| `min_range` | `float` | `cfg.LIDAR_MIN_RANGE` | closest distance that the sensor measures [m] |
| `max_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `np.ndarray` – ranges [m]

**Example**

```python
>>> apply_min_range([0.4, 3.0], min_range=1.0, max_range=16.0)
array([16.,  3.])
```

**How it works**

A return closer than 1 m is not reported by the real sensor, so it becomes "no return". A policy
trained without the dead zone would rely on returns that never arrive.

**Used by** [`Lidar.scan`](#asv_lidar.Lidar.scan), [`p3_bridge.LiveEnv._supplied_scan`](field_trials_bridge.md#p3_bridge.LiveEnv._supplied_scan), [`target_hull.TargetHull._look`](field_trials_bridge.md#target_hull.TargetHull._look)

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L116), lines 116–122</sub>

```python
def apply_min_range(ranges, min_range: float = cfg.LIDAR_MIN_RANGE,
                    max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Returns closer than `min_range` are lost, i.e. read as the maximum range."""
    r = np.asarray(ranges, dtype=np.float64)
    if min_range <= 0.0:
        return r
    return np.where(r < float(min_range), float(max_range), r)
```

<a id="asv_lidar._polygon_edges"></a>

#### `_polygon_edges()`

Yield every (start, end) segment of the given polygons.

```python
_polygon_edges(obstacles)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `obstacles` | static obstacles, each a list of corners (x, y) [m] |

**Returns** pairs of points (x, y) [m]

**Used by** [`Lidar.scan`](#asv_lidar.Lidar.scan)

<sub>Source: [`static_dynamic_obstacles/src/asv_lidar.py`](../asv-lidar/static_dynamic_obstacles/src/asv_lidar.py#L125), lines 125–129</sub>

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

<a id="lidar_pooling.beam_bearings"></a>

#### `beam_bearings()`

Bearing of every beam [deg], in [-180, 180): beam 0 ahead, then clockwise.

```python
beam_bearings(n_beams=cfg.LIDAR_BEAMS) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n_beams` | `int` | `cfg.LIDAR_BEAMS` | number of beams per revolution |

**Returns** `np.ndarray` – bearings [deg]

**Example**

```python
>>> beam_bearings(4)
array([   0.,   90., -180.,  -90.])
```

**How it works**

Beam i has bearing i × 0.5°, wrapped to [−180°, 180°): beam 0 is dead ahead and the bearings
increase to starboard.

**Used by** [`asv_lidar.Lidar.__init__`](#asv_lidar.Lidar.__init__), [`sector_assignment`](#lidar_pooling.sector_assignment), [`pool_to_sectors`](#lidar_pooling.pool_to_sectors)

<sub>Source: [`static_dynamic_obstacles/src/lidar_pooling.py`](../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L18), lines 18–21</sub>

```python
def beam_bearings(n_beams: int = cfg.LIDAR_BEAMS) -> np.ndarray:
    """Bearing of every beam [deg], in [-180, 180): beam 0 ahead, then clockwise."""
    raw = np.arange(int(n_beams), dtype=np.float64) * (360.0 / float(n_beams))
    return (raw + 180.0) % 360.0 - 180.0
```

<a id="lidar_pooling.sector_assignment"></a>

#### `sector_assignment()`

Sector of every beam; -1 outside the pooled arc.

```python
sector_assignment(bearings=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bearings` | `np.ndarray \| None` | `None` | bearing of every beam from the bow [deg]; None takes the simulated sensor's |

**Returns** `np.ndarray` – sector number per beam

**How it works**

Assigns each beam to a sector by its **bearing**, using the sector edges. `searchsorted` finds where
each bearing falls among the sorted edges. Sectors are half-open [lo, hi), so no beam is counted
twice. Beams outside ±135° get −1 and belong to the tracker only.

**Used by** [`pool_to_sectors`](#lidar_pooling.pool_to_sectors)

<sub>Source: [`static_dynamic_obstacles/src/lidar_pooling.py`](../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L24), lines 24–35</sub>

```python
def sector_assignment(bearings: np.ndarray | None = None) -> np.ndarray:
    """Sector of every beam; -1 outside the pooled arc."""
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

**`sector_centres`, `sector_spans` and `closeness_from_ranges`**

$$c = \operatorname{clip}(1 - r / 16,\ 0,\ 1)$$

A closeness of 1 means touching and 0 means clear to the maximum range. The boundary branch uses the
same function, so the two normalisations cannot drift apart.

<a id="lidar_pooling.sector_centres"></a>

#### `sector_centres()`

Centre bearing of each sector, degrees.

```python
sector_centres() -> np.ndarray
```

**Returns** `np.ndarray`

**Used by** [`asv_lidar.Lidar.__init__`](#asv_lidar.Lidar.__init__)

<sub>Source: [`static_dynamic_obstacles/src/lidar_pooling.py`](../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L38), lines 38–41</sub>

```python
def sector_centres() -> np.ndarray:
    """Centre bearing of each sector, degrees."""
    edges = cfg.sector_edges()
    return (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
```

<a id="lidar_pooling.sector_spans"></a>

#### `sector_spans()`

Angular span Phi of each sector, degrees.

```python
sector_spans() -> np.ndarray
```

**Returns** `np.ndarray`

<sub>Source: [`static_dynamic_obstacles/src/lidar_pooling.py`](../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L44), lines 44–46</sub>

```python
def sector_spans() -> np.ndarray:
    """Angular span Phi of each sector, degrees."""
    return np.diff(cfg.sector_edges()).astype(np.float32)
```

<a id="lidar_pooling.closeness_from_ranges"></a>

#### `closeness_from_ranges()`

Scale ranges to closeness: 1 = touching, 0 = clear to the maximum range.

```python
closeness_from_ranges(sector_ranges, lidar_range=cfg.LIDAR_RANGE) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sector_ranges` |  |  | ranges of the sectors, or of the beams in one sector [m] |
| `lidar_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m] |

**Returns** `np.ndarray` – closeness from 0 to 1

**Example**

```python
>>> [float(c) for c in closeness_from_ranges([0.0, 4.0, 16.0], lidar_range=16.0)]
[1.0, 0.75, 0.0]
```

**Used by** [`boundary_raycast.boundary_scan`](#boundary_raycast.boundary_scan), [`pool_to_sectors`](#lidar_pooling.pool_to_sectors)

<sub>Source: [`static_dynamic_obstacles/src/lidar_pooling.py`](../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L49), lines 49–52</sub>

```python
def closeness_from_ranges(sector_ranges, lidar_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Scale ranges to closeness: 1 = touching, 0 = clear to the maximum range."""
    ranges = np.clip(np.asarray(sector_ranges, dtype=np.float32), 0.0, float(lidar_range))
    return np.clip(1.0 - ranges / float(lidar_range), 0.0, 1.0).astype(np.float32)
```

<a id="lidar_pooling.feasibility_pool"></a>

#### `feasibility_pool()`

Largest distance in a sector that the vessel can still reach (Algorithm 1).

```python
feasibility_pool(sector_ranges, safe_width_m, neighbour_angle_rad) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `sector_ranges` |  | ranges of the sectors, or of the beams in one sector [m] |
| `safe_width_m` | `float` | narrowest opening that the vessel may pass [m] |
| `neighbour_angle_rad` | `float` | angle between neighbouring beams [rad] |

**Returns** `float` – distance [m]

**How it works**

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

**Used by** [`pool_to_sectors`](#lidar_pooling.pool_to_sectors)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L55"><code>static_dynamic_obstacles/src/lidar_pooling.py</code></a>, lines 55–95 (41 lines)</summary>

```python
def feasibility_pool(sector_ranges, safe_width_m: float, neighbour_angle_rad: float) -> float:
    """Largest distance in a sector that the vessel can still reach (Algorithm 1).

    For each range `xi` in ascending order, find the widest opening between beams that reach beyond
    it; neighbouring beams are `neighbour_angle_rad * xi` apart.  The first `xi` without an opening
    wider than `safe_width_m` is the result.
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

</details>

<a id="lidar_pooling.pool_to_sectors"></a>

#### `pool_to_sectors()`

Pool a full scan into (sector ranges, sector closeness); the aft 90 deg are left out.

```python
pool_to_sectors(
    raw_ranges, bearings=None, safe_width_m, lidar_range=cfg.LIDAR_RANGE,
    beam_res_deg=cfg.LIDAR_BEAM_RES_DEG) -> Tuple[np.ndarray, np.ndarray]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `raw_ranges` |  |  | range of every beam [m] |
| `bearings` | `np.ndarray \| None` | `None` | bearing of every beam from the bow [deg]; None takes the simulated sensor's |
| `safe_width_m` | `float` |  | narrowest opening that the vessel may pass [m] |
| `lidar_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m] |
| `beam_res_deg` | `float` | `cfg.LIDAR_BEAM_RES_DEG` | angle between neighbouring beams [deg] |

**Returns** `Tuple[np.ndarray, np.ndarray]` – `(sector ranges [m], sector closeness)`

**How it works**

Clips the ranges, assigns the beams to sectors, applies Algorithm 1 to each sector (an empty sector
reads as clear), and returns both the sector ranges and their closeness.

**Used by** [`asv_lidar.Lidar._pool`](#asv_lidar.Lidar._pool)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/lidar_pooling.py#L98"><code>static_dynamic_obstacles/src/lidar_pooling.py</code></a>, lines 98–122 (25 lines)</summary>

```python
def pool_to_sectors(
    raw_ranges,
    bearings: np.ndarray | None = None,
    *,
    safe_width_m: float,
    lidar_range: float = cfg.LIDAR_RANGE,
    beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool a full scan into (sector ranges, sector closeness); the aft 90 deg are left out."""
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

</details>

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

<a id="boundary_raycast.PoseNoise"></a>

#### `class PoseNoise`

Localisation error of the boundary scan: jitter per step and an optional slow drift.

```python
class PoseNoise(
    rng=None, sigma_xy=cfg.BOUNDARY_POSE_NOISE_XY,
    sigma_heading_deg=cfg.BOUNDARY_POSE_NOISE_HEADING_DEG, walk=cfg.BOUNDARY_POSE_NOISE_WALK)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` | `Optional[np.random.Generator]` | `None` | random number generator (`numpy.random.Generator`) |
| `sigma_xy` | `float` | `cfg.BOUNDARY_POSE_NOISE_XY` | standard deviation of the position error [m] |
| `sigma_heading_deg` | `float` | `cfg.BOUNDARY_POSE_NOISE_HEADING_DEG` | standard deviation of the heading error [deg] |
| `walk` | `float` | `cfg.BOUNDARY_POSE_NOISE_WALK` | standard deviation of the drift added per step [m]; 0 turns it off |

**How it works**

The rays are computed from an estimated pose, so they inherit localisation error. Training adds it,
so the policy never sees a perfect boundary:

- per-step jitter, normal with 0.03 m and 0.2° standard deviations;
- an optional slowly drifting offset (a random walk, 0 by default).

`perturb` returns the pose the estimator would have reported.

**Used by** `env.ASVLidarEnv.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L25"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 25–59 (35 lines)</summary>

```python
class PoseNoise:
    """Localisation error of the boundary scan: jitter per step and an optional slow drift."""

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

</details>

### 8.3 Ray casting

**`_segments` and `raycast_polygon`**

The same ray–segment intersection as the LiDAR (section 6.2), for one ray. It keeps the nearest hit
with $0 \le t$ and $0 \le s \le 1$, where t is now in metres because the direction is a unit vector.

<a id="boundary_raycast._segments"></a>

#### `_segments()`

Yield the edges of a polygon.

```python
_segments(polygon, closed=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `polygon` | `Polygon` |  | corners of the polygon, (x, y) [m] |
| `closed` | `bool` | `True` | also join the last corner to the first |

**Returns** pairs of points (x, y) [m]

**Used by** [`raycast_polygon`](#boundary_raycast.raycast_polygon)

<sub>Source: [`static_dynamic_obstacles/src/boundary_raycast.py`](../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L63), lines 63–67</sub>

```python
def _segments(polygon: Polygon, closed: bool = True):
    n = len(polygon)
    last = n if closed else n - 1
    for i in range(last):
        yield polygon[i], polygon[(i + 1) % n]
```

<a id="boundary_raycast.raycast_polygon"></a>

#### `raycast_polygon()`

Distance from `origin` along a compass bearing to the polygon, or `max_range`.

```python
raycast_polygon(origin, bearing_deg, polygon, max_range=cfg.BOUNDARY_MAX_RANGE) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `origin` | `Point` |  | start of the ray (x, y) [m] |
| `bearing_deg` | `float` |  | compass bearing of the ray [deg], clockwise from +y |
| `polygon` | `Polygon` |  | corners of the polygon, (x, y) [m] |
| `max_range` | `float` | `cfg.BOUNDARY_MAX_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `float` – distance [m]

**Example**

```python
>>> raycast_polygon((5, 5), 90.0, [(0, 0), (12, 0), (12, 20), (0, 20)], max_range=25.0)
7.0
```

**Used by** [`boundary_scan`](#boundary_raycast.boundary_scan), [`boundary_ranges`](#boundary_raycast.boundary_ranges), [`geometry.channel_room`](rl_policy_perception.md#geometry.channel_room)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L70"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 70–88 (19 lines)</summary>

```python
def raycast_polygon(origin: Point, bearing_deg: float, polygon: Polygon,
                    max_range: float = cfg.BOUNDARY_MAX_RANGE) -> float:
    """Distance from `origin` along a compass bearing to the polygon, or `max_range`."""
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

</details>

<a id="boundary_raycast.boundary_scan"></a>

#### `boundary_scan()`

The `boundary` branch: 7 rays, scaled to closeness like the LiDAR sectors.

```python
boundary_scan(
    x, y, heading_deg, polygon, bearings_deg=cfg.BOUNDARY_BEARINGS_DEG,
    max_range=cfg.BOUNDARY_MAX_RANGE, pose_noise=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | `float` |  | position of the vessel [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `polygon` | `Polygon` |  | corners of the polygon, (x, y) [m] |
| `bearings_deg` | `Sequence[float]` | `cfg.BOUNDARY_BEARINGS_DEG` | bearing of each ray from the bow [deg] |
| `max_range` | `float` | `cfg.BOUNDARY_MAX_RANGE` | LiDAR range [m]; a beam without a return reads this value |
| `pose_noise` | `Optional[PoseNoise]` | `None` | localisation error to apply (`PoseNoise`), or None |

**Returns** `np.ndarray` – closeness of each ray, 0 to 1

**How it works**

The observation's boundary branch: perturb the pose, cast the 7 rays relative to the perturbed
heading, and convert the ranges to closeness with the LiDAR's function.

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L91"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 91–103 (13 lines)</summary>

```python
def boundary_scan(x: float, y: float, heading_deg: float, polygon: Polygon, *,
                  bearings_deg: Sequence[float] = cfg.BOUNDARY_BEARINGS_DEG,
                  max_range: float = cfg.BOUNDARY_MAX_RANGE,
                  pose_noise: Optional[PoseNoise] = None) -> np.ndarray:
    """The `boundary` branch: 7 rays, scaled to closeness like the LiDAR sectors."""
    if pose_noise is not None:
        x, y, heading_deg = pose_noise.perturb(x, y, heading_deg)

    ranges = np.array(
        [raycast_polygon((x, y), heading_deg + b, polygon, max_range) for b in bearings_deg],
        dtype=np.float32,
    )
    return closeness_from_ranges(ranges, max_range)
```

</details>

<a id="boundary_raycast.boundary_ranges"></a>

#### `boundary_ranges()`

Raw metric ranges, for tests, rendering and diagnostics.

```python
boundary_ranges(
    x, y, heading_deg, polygon, bearings_deg=cfg.BOUNDARY_BEARINGS_DEG,
    max_range=cfg.BOUNDARY_MAX_RANGE) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `x`, `y` | `float` |  | position of the vessel [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `polygon` | `Polygon` |  | corners of the polygon, (x, y) [m] |
| `bearings_deg` | `Sequence[float]` | `cfg.BOUNDARY_BEARINGS_DEG` | bearing of each ray from the bow [deg] |
| `max_range` | `float` | `cfg.BOUNDARY_MAX_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `np.ndarray` – range of each ray [m]

**Used by** `render.Renderer._draw_boundary`

<sub>Source: [`static_dynamic_obstacles/src/boundary_raycast.py`](../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L106), lines 106–113</sub>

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

<a id="boundary_raycast.points_in_polygon"></a>

#### `points_in_polygon()`

Ray-crossing test for many points at once.

```python
points_in_polygon(px, py, polygon) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `px`, `py` |  | x and y of the points [m] |
| `polygon` | `Polygon` | corners of the polygon, (x, y) [m] |

**Returns** `np.ndarray` – one truth value per point

**How it works**

The **ray-crossing (even-odd) test** for many points at once: a horizontal ray from a point crosses
the polygon's edges an odd number of times exactly when the point is inside. For each edge, the
points whose y lies between the edge's end points are found, and the x where the edge crosses that
y is computed. Each crossing to the right of the point flips its inside flag (`^=`, exclusive or).
The loop runs over the polygon's few edges rather than the hundreds of points.

**Used by** [`point_in_polygon`](#boundary_raycast.point_in_polygon), [`gate_beams`](#boundary_raycast.gate_beams), [`env.ASVLidarEnv._hull_boundary_distance`](rl_policy_env.md#env.ASVLidarEnv._hull_boundary_distance), [`env_scenarios.ScenarioMixin._flagged_panels`](rl_policy_env.md#env_scenarios.ScenarioMixin._flagged_panels), [`feasibility.free_grid`](rl_policy_world.md#feasibility.free_grid) and 4 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L117"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 117–131 (15 lines)</summary>

```python
def points_in_polygon(px, py, polygon: Polygon) -> np.ndarray:
    """Ray-crossing test for many points at once."""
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

</details>

**`point_in_polygon` and `gate_beams`**

1. The end point of every beam that returned is computed. Beams at the maximum range hit nothing
   and are left alone.
2. End points inside the polygon are kept.
3. Only the end points outside are tested further: those within the margin (0.30 m) of the boundary
   are also kept, because localisation error can put a real obstacle just outside.
4. The removed beams become "no return".

<a id="boundary_raycast.point_in_polygon"></a>

#### `point_in_polygon()`

Scalar convenience wrapper over `points_in_polygon`.

```python
point_in_polygon(px, py, polygon) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `px`, `py` | `float` | x and y of the points [m] |
| `polygon` | `Polygon` | corners of the polygon, (x, y) [m] |

**Returns** `bool`

**Used by** `corridor.Corridor.contains`, [`scenario.ScenarioGenerator._containment_ok`](rl_policy_world.md#scenario.ScenarioGenerator._containment_ok)

<sub>Source: [`static_dynamic_obstacles/src/boundary_raycast.py`](../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L134), lines 134–136</sub>

```python
def point_in_polygon(px: float, py: float, polygon: Polygon) -> bool:
    """Scalar convenience wrapper over `points_in_polygon`."""
    return bool(points_in_polygon(px, py, polygon)[0])
```

<a id="boundary_raycast.gate_beams"></a>

#### `gate_beams()`

Remove returns that end more than `margin` outside the boundary polygon.

```python
gate_beams(
    ranges, bearings_deg, x, y, heading_deg, polygon, margin=cfg.BOUNDARY_GATE_MARGIN,
    max_range=cfg.LIDAR_RANGE) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `ranges` |  |  | range of every beam [m] |
| `bearings_deg` |  |  | bearing of every beam from the bow [deg], clockwise |
| `x`, `y` | `float` |  | position of the LiDAR [m] |
| `heading_deg` | `float` |  | heading [deg], clockwise from +y |
| `polygon` | `Polygon` |  | corners of the polygon, (x, y) [m] |
| `margin` | `float` | `cfg.BOUNDARY_GATE_MARGIN` | distance beyond the boundary that is still accepted [m] |
| `max_range` | `float` | `cfg.LIDAR_RANGE` | LiDAR range [m]; a beam without a return reads this value |

**Returns** `np.ndarray` – ranges [m]; removed returns read as the LiDAR range

**Used by** [`env.ASVLidarEnv._perceive`](rl_policy_env.md#env.ASVLidarEnv._perceive)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L139"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 139–170 (32 lines)</summary>

```python
def gate_beams(ranges, bearings_deg, x: float, y: float, heading_deg: float,
               polygon: Polygon, *, margin: float = cfg.BOUNDARY_GATE_MARGIN,
               max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Remove returns that end more than `margin` outside the boundary polygon.

    A small margin removes obstacles near the edge, a large one lets clutter through; it is set
    from the localisation error.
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

    # Only points outside the polygon need a distance, the slow part of this function.
    if float(margin) > 0.0 and not np.all(inside):
        outside = ~inside
        near = points_boundary_distance(px[outside], py[outside], polygon) <= float(margin)
        inside[outside] = near
    keep[hit] = inside
    return np.where(keep, r, float(max_range))
```

</details>

<a id="boundary_raycast.points_boundary_distance"></a>

#### `points_boundary_distance()`

Shortest distance from each point to the polygon.

```python
points_boundary_distance(px, py, polygon) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `px`, `py` |  | x and y of the points [m] |
| `polygon` | `Polygon` | corners of the polygon, (x, y) [m] |

**Returns** `np.ndarray` – distances [m]

**How it works**

The shortest distance from each point to the polygon's outline, vectorised over all points and all
edges. For each point and edge, the parameter of the nearest point on the edge is the projection
$t = (p - a)\cdot(b - a) / |b - a|^2$, clipped to [0, 1]. The distance is taken to that nearest
point, and the minimum over the edges is kept. `einsum` computes the dot products for all pairs at
once. A true perpendicular distance gives the same margin in every direction, which inflating the
polygon about its centre would not, and it works for non-convex outlines.

**Used by** [`gate_beams`](#boundary_raycast.gate_beams), [`boundary_distance`](#boundary_raycast.boundary_distance), [`env.ASVLidarEnv._hull_boundary_distance`](rl_policy_env.md#env.ASVLidarEnv._hull_boundary_distance), [`feasibility.free_grid`](rl_policy_world.md#feasibility.free_grid), [`targets.confinement_violation`](rl_policy_world.md#targets.confinement_violation) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L173"><code>static_dynamic_obstacles/src/boundary_raycast.py</code></a>, lines 173–186 (14 lines)</summary>

```python
def points_boundary_distance(px, py, polygon: Polygon) -> np.ndarray:
    """Shortest distance from each point to the polygon."""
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

</details>

<a id="boundary_raycast.boundary_distance"></a>

#### `boundary_distance()`

Scalar convenience wrapper over `points_boundary_distance`.

```python
boundary_distance(px, py, polygon) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `px`, `py` | `float` | x and y of the points [m] |
| `polygon` | `Polygon` | corners of the polygon, (x, y) [m] |

**Returns** `float` – distance [m]

<sub>Source: [`static_dynamic_obstacles/src/boundary_raycast.py`](../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L189), lines 189–191</sub>

```python
def boundary_distance(px: float, py: float, polygon: Polygon) -> float:
    """Scalar convenience wrapper over `points_boundary_distance`."""
    return float(points_boundary_distance(px, py, polygon)[0])
```

<a id="boundary_raycast.rectangle"></a>

#### `rectangle()`

The Paper 2 basin outline, as a boundary polygon.

```python
rectangle(width, height, x0=0.0, y0=0.0) -> Polygon
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `width`, `height` | `float` |  | sides of the rectangle [m] |
| `x0`, `y0` | `float` | `0.0` | its lower left corner [m] |

**Returns** `Polygon` – corners (x, y) [m]

**Used by** [`scenario.ScenarioGenerator._containment_ok`](rl_policy_world.md#scenario.ScenarioGenerator._containment_ok)

<sub>Source: [`static_dynamic_obstacles/src/boundary_raycast.py`](../asv-lidar/static_dynamic_obstacles/src/boundary_raycast.py#L194), lines 194–196</sub>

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

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/ship.py`**

| Name | Purpose |
| --- | --- |
| [`forward_thrust()`](#ship.forward_thrust) | Identified forward thrust at a command, newtons (zero for rpm <= 0). |
| [`braking_thrust()`](#ship.braking_thrust) | Reverse thrust at a negative command [N], from the forward law and the reverse efficiency. |
| [`steady_speed()`](#ship.steady_speed) | Steady speed on a straight course at a command [m/s], from thrust = drag. |
| [`ShipModel.__init__()`](#ship.ShipModel.__init__) | Create a vessel at rest at the origin, heading +y. |
| [`ShipModel.set_params()`](#ship.ShipModel.set_params) | Take over a parameter set and clear the rudder delay line, whose length depends on it. |
| [`ShipModel.reset()`](#ship.ShipModel.reset) | Put the vessel back at rest at the origin. |
| [`ShipModel.state_dict()`](#ship.ShipModel.state_dict) | The present motion as a dictionary. |
| [`ShipModel._delayed_command()`](#ship.ShipModel._delayed_command) | Pure delay of the rudder command, as in `ship_model_v3.ShipModel`. |
| [`ShipModel.update()`](#ship.ShipModel.update) | Advance `dt` seconds; return (dx, dy, heading_deg, yaw_rate_degps). |

**`static_dynamic_obstacles/src/stopping.py`**

| Name | Purpose |
| --- | --- |
| [`braking_profile()`](#stopping.braking_profile) | (time [s], distance along the heading [m]) from surge `u0` until the vessel has stopped. |
| [`_cpa_from()`](#stopping._cpa_from) | Closest distance of a point that moves at constant velocity. |
| [`dcpa_over_stop()`](#stopping.dcpa_over_stop) | Smallest centre distance to a target while the own ship stops and afterwards [m]. |

**`static_dynamic_obstacles/src/asv_lidar.py`**

| Name | Purpose |
| --- | --- |
| [`Lidar.__init__()`](#asv_lidar.Lidar.__init__) | Prepare the beam and sector bearings and an empty scan. |
| [`Lidar.reset()`](#asv_lidar.Lidar.reset) | Clear the scan. |
| [`Lidar._pool()`](#asv_lidar.Lidar._pool) | Pool the present ranges into sectors. |
| [`Lidar.repool()`](#asv_lidar.Lidar.repool) | Take over the gated ranges and pool them again, so that walls do not reach the policy. |
| [`Lidar.scan()`](#asv_lidar.Lidar.scan) | Cast all beams from `pos` against `obstacles` (panels and target hulls), then pool. |
| [`Lidar._degrade()`](#asv_lidar.Lidar._degrade) | Apply the masked arc astern and the random loss of beams. |
| [`apply_min_range()`](#asv_lidar.apply_min_range) | Returns closer than `min_range` are lost, i.e. read as the maximum range. |
| [`_polygon_edges()`](#asv_lidar._polygon_edges) | Yield every (start, end) segment of the given polygons. |

**`static_dynamic_obstacles/src/lidar_pooling.py`**

| Name | Purpose |
| --- | --- |
| [`beam_bearings()`](#lidar_pooling.beam_bearings) | Bearing of every beam [deg], in [-180, 180): beam 0 ahead, then clockwise. |
| [`sector_assignment()`](#lidar_pooling.sector_assignment) | Sector of every beam; -1 outside the pooled arc. |
| [`sector_centres()`](#lidar_pooling.sector_centres) | Centre bearing of each sector, degrees. |
| [`sector_spans()`](#lidar_pooling.sector_spans) | Angular span Phi of each sector, degrees. |
| [`closeness_from_ranges()`](#lidar_pooling.closeness_from_ranges) | Scale ranges to closeness: 1 = touching, 0 = clear to the maximum range. |
| [`feasibility_pool()`](#lidar_pooling.feasibility_pool) | Largest distance in a sector that the vessel can still reach (Algorithm 1). |
| [`pool_to_sectors()`](#lidar_pooling.pool_to_sectors) | Pool a full scan into (sector ranges, sector closeness); the aft 90 deg are left out. |

**`static_dynamic_obstacles/src/boundary_raycast.py`**

| Name | Purpose |
| --- | --- |
| [`class PoseNoise`](#boundary_raycast.PoseNoise) | Localisation error of the boundary scan: jitter per step and an optional slow drift. |
| [`_segments()`](#boundary_raycast._segments) | Yield the edges of a polygon. |
| [`raycast_polygon()`](#boundary_raycast.raycast_polygon) | Distance from `origin` along a compass bearing to the polygon, or `max_range`. |
| [`boundary_scan()`](#boundary_raycast.boundary_scan) | The `boundary` branch: 7 rays, scaled to closeness like the LiDAR sectors. |
| [`boundary_ranges()`](#boundary_raycast.boundary_ranges) | Raw metric ranges, for tests, rendering and diagnostics. |
| [`points_in_polygon()`](#boundary_raycast.points_in_polygon) | Ray-crossing test for many points at once. |
| [`point_in_polygon()`](#boundary_raycast.point_in_polygon) | Scalar convenience wrapper over `points_in_polygon`. |
| [`gate_beams()`](#boundary_raycast.gate_beams) | Remove returns that end more than `margin` outside the boundary polygon. |
| [`points_boundary_distance()`](#boundary_raycast.points_boundary_distance) | Shortest distance from each point to the polygon. |
| [`boundary_distance()`](#boundary_raycast.boundary_distance) | Scalar convenience wrapper over `points_boundary_distance`. |
| [`rectangle()`](#boundary_raycast.rectangle) | The Paper 2 basin outline, as a boundary polygon. |
