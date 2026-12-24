<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_reward.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: the reward

Code reference for the reward the policy was trained on, the package
`asv-lidar/static_dynamic_obstacles/src/reward/`:

| File | Role |
| --- | --- |
| `reward/config.py` | the coefficients, and checks that refuse an inconsistent reward at construction |
| `reward/terms.py` | every reward term, as a pure function |
| `reward/reward.py` | the weighted sum and the per-step breakdown |
| `reward/audit.py` | per-episode statistics of each term, and the scale audit |

The constants are explained in `rl_policy_constants.md` (section 2.14), and the encounter context the
COLREGs terms read in `rl_policy_perception.md` (section 5).

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Score every decision during training. |
| **Input** | one `RewardState`: the true state, the path errors and the encounter contexts |
| **Output** | the reward, and its value term by term |
| **Used by** | the environment; the deployed policy never reads it |
| **Read first** | [rl_policy_perception.md](rl_policy_perception.md) |
| **Read next** | [rl_policy_env.md](rl_policy_env.md) |

## Contents

- [1. The reward at a glance](#1-the-reward-at-a-glance)
- [2. Configuration and its checks (`config.py`)](#2-configuration-and-its-checks-configpy)
- [3. The state the terms read (`RewardState`)](#3-the-state-the-terms-read-rewardstate)
- [4. The speed reference and its two exceptions](#4-the-speed-reference-and-its-two-exceptions)
- [5. Task and safety terms](#5-task-and-safety-terms)
- [6. COLREGs terms](#6-colregs-terms)
- [7. The weighted sum (`reward.py`)](#7-the-weighted-sum-rewardpy)
- [8. The audit (`audit.py`)](#8-the-audit-auditpy)
- [9. Glossary](#9-glossary)
- [Index](#index)

---

## 1. The reward at a glance

$$r_t = w_{pf}r_{pf} + w_{prog}r_{prog} + w_{exist}r_{exist} + w_{smooth}r_{smooth} + w_{obs}r_{obs} + w_{bnd}r_{bnd} + w_{dom}r_{dom} + w_{col}r_{col} + r_{term}$$

**Every dense term lies in [−1, 0]** (progress in [−1, +1]), so each weight is that term's largest
possible contribution per step. The priority order then holds by construction:

$$\text{collision}\;(-300) \gg w_{bnd} > w_{dom} > w_{obs} > w_{col} > w_{pf} > w_{prog} > w_{smooth} > w_{exist}$$

| Term | Weight / step | Meaning |
| --- | --- | --- |
| `bnd` | 15.0 | too close to the channel boundary |
| `dom` | 12.5 | a target inside the own ship's domain (true positions) |
| `obs` | 11.0 | too close to a static obstacle |
| `col` | 9.0 | COLREGs violations (group, clipped to 1) |
| `pf` | 3.0 | path following, gated by speed |
| `prog` | 1.5 | progress along the path |
| `smooth` | 0.5 | rudder and throttle changes |
| `exist` | 0.25 | a constant cost per step |
| terminal | | −300 collision, +100 goal, 0 time-out, −20 per emergency stop |

Every term is a pure function of the step's state, the encounter contexts and the configuration. A
term can be read, tested and switched off (ablated) in isolation.

---

## 2. Configuration and its checks (`config.py`)

A **frozen** dataclass: its fields cannot be changed after creation, so an ablation is a modified
copy (`with_(...)`) rather than a change that could leak between runs. Every default comes from
`constants.py`, so no value is written down twice. The groups are:

- the weights and the terminal payoffs;
- path following and the speed gate;
- safety geometry;
- the ship domain;
- progress and smoothness;
- the encounter state machine;
- the COLREGs sub-weights and thresholds;
- the switches: open water, the COLREGs terms on or off, and masks selecting which COLREGs and dense
  terms are active.

<details>
<summary>Source: <code>RewardConfig</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reward/config.py#L14"><code>static_dynamic_obstacles/src/reward/config.py</code></a>, lines 14–117 (104 lines)</summary>

```python
@dataclass(frozen=True)
class RewardConfig:
    """Weights, geometry and thresholds of one reward.

    Frozen: a variant is made with `replace(cfg, colregs_terms_enabled=False)`.
    """

    # --- weights -----------------------------------------------------------------------------
    # Weights
    w_pf: float = cfg.W_PF
    w_prog: float = cfg.W_PROG
    w_exist: float = cfg.W_EXIST
    w_smooth: float = cfg.W_SMOOTH
    w_obs: float = cfg.W_OBS
    w_bnd: float = cfg.W_BND
    w_dom: float = cfg.W_DOM
    w_col: float = cfg.W_COL

    # --- terminal ----------------------------------------------------------------------------
    r_goal: float = cfg.R_GOAL
    r_collision: float = cfg.R_COLLISION
    r_timeout: float = cfg.R_TIMEOUT
    r_estop: float = cfg.R_ESTOP
    timeout_bootstrap: bool = True

    # --- path following ----------------------------------------------------------------------
    gamma_e: float = cfg.PF_GAMMA_E
    w_e: float = cfg.PF_W_E
    omega_la: float = cfg.PF_OMEGA_LA
    u_ref: float = cfg.U_REF
    u_ref_slow_factor: float = cfg.U_REF_SLOW_FACTOR
    overspeed_tol: float = cfg.PF_OVERSPEED_TOL
    overspeed_span: float = cfg.PF_OVERSPEED_SPAN

    # --- safety geometry ---------------------------------------------------------------------
    d_safe: float = cfg.D_SAFE
    c_wall: float = cfg.HEAD_ON_WALL_CLEARANCE
    d_oa: float = cfg.D_OA
    d_cut: float = cfg.D_CUT
    obs_swath_deg: float = cfg.OBS_SWATH_HALF_DEG
    breadth: float = cfg.BREADTH

    # --- ship domain (provisional; final from 05) --------------------------------------------
    dom_fore: float = cfg.DOMAIN_FORE
    dom_aft: float = cfg.DOMAIN_AFT
    dom_abeam: float = cfg.DOMAIN_LATERAL

    # --- progress ----------------------------------------------------------------------------
    n_ref_prog: float = cfg.N_REF_PROG

    # --- smoothness --------------------------------------------------------------------------
    kappa_delta: float = cfg.KAPPA_DELTA
    kappa_n: float = cfg.KAPPA_N
    w_n: float = cfg.SMOOTH_W_N
    sigma_enc: float = cfg.SIGMA_ENC
    n_free: int = cfg.N_FREE_STEPS

    # --- encounter state machine -------------------------------------------------------------
    t_engage: float = cfg.T_ENGAGE
    kappa_eng: float = cfg.KAPPA_ENG
    kappa_rel: float = cfg.KAPPA_REL
    n_clear: int = cfg.N_CLEAR_STEPS
    n_switch: int = cfg.N_SWITCH_STEPS

    # --- COLREGs sub-weights -----------------------------------------------------------------
    w_port: float = cfg.V_PORT_W
    w_bow: float = cfg.V_BOW_W
    w_side: float = cfg.V_SIDE_W
    w_hold: float = cfg.V_HOLD_W
    w_r8: float = cfg.V_R8_W

    # --- COLREGs thresholds ------------------------------------------------------------------
    r_ref: float = cfg.R_REF
    r_dead: float = cfg.R_DEAD
    v_port_heading_dead_deg: float = cfg.V_PORT_HEADING_DEAD_DEG
    beta_bow_deg: float = cfg.BETA_BOW_DEG
    r_hold: float = cfg.R_HOLD
    du_hold: float = cfg.DU_HOLD
    v_hold_excess_span: float = cfg.V_HOLD_EXCESS_SPAN
    v_hold_cap: float = cfg.V_HOLD_CAP
    t_extremis: float = cfg.T_EXTREMIS
    dpsi_min_deg: float = cfg.DPSI_MIN_DEG
    du_min: float = cfg.DU_MIN
    t_act: float = cfg.T_ACT

    # --- propulsion --------------------------------------------------------------------------
    # Propulsion
    reverse_available: bool = cfg.REVERSE_AVAILABLE
    u_min_reachable: float = cfg.U_MIN_REACHABLE

    # --- open-water fallback ----------------------------------------------------------------
    # Open water: no channel boundary
    open_water_mode: bool = False
    w_ref_open_water: float = cfg.W_REF_OPEN_WATER

    # --- ablation switches -------------------------------------------------------------------
    # Ablation switches
    colregs_terms_enabled: bool = True
    encounter_feature_enabled: bool = True
    colregs_term_mask: Tuple[str, ...] = ("port", "bow", "side", "hold", "r8")
    dense_term_mask: Tuple[str, ...] = ("pf", "prog", "exist", "smooth",
                                        "obs", "bnd", "dom", "col")

    log_per_term: bool = True
```

</details>

<a id="config.RewardConfig.validate"></a>

### `RewardConfig.validate()`

Raise if the coefficients break the design of the reward.

```python
RewardConfig.validate() -> None
```

**Raises** `ValueError`

**How it works**

The reward is checked **when it is built**, so a broken reward fails at once instead of training for
a week. It refuses:

- a ship domain inside the sensor's blind zone (the abeam extent below 1.25 m);
- `d_safe` not below c_wall − B/2: the geometry of a compliant narrow-channel manoeuvre must not
  itself trigger the boundary penalty;
- weights out of the priority order;
- a collision payoff not larger than a whole encounter of maximal COLREGs penalty
  (300 > 9 × 20), so a compliant collision is always worse than a non-compliant near miss;
- an emergency-stop cost that is free or worse than a collision;
- urgency before engagement (`t_act ≥ t_engage`), engagement at or below the compliant separation
  (`kappa_eng ≤ 1`), or clearing at the engagement range (`kappa_rel ≤ kappa_eng`);
- a missing smoothness scale, or unknown names in the term masks.

**Used by** `RewardConfig.__post_init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/config.py#L136"><code>static_dynamic_obstacles/src/reward/config.py</code></a>, lines 136–202 (67 lines)</summary>

```python
def validate(self) -> None:
    """Raise if the coefficients break the design of the reward."""
    # The domain must be larger than the sensor's dead zone, or intrusions could not be seen.
    if self.dom_abeam < cfg.DOMAIN_ABEAM_FLOOR:
        raise ValueError(
            f"d_abeam {self.dom_abeam:.3f} m is below the sensor-resolution "
            f"floor {cfg.DOMAIN_ABEAM_FLOOR:.3f} m "
            f"(= LIDAR_MIN_RANGE + B/2); r_dom would be unlearnable (02b section 3.1)")

    # The compliant manoeuvre in a narrow channel must not itself be penalised.
    ceiling = self.c_wall - 0.5 * self.breadth
    if not self.d_safe < ceiling:
        raise ValueError(
            f"d_safe {self.d_safe:.3f} m must be below c_wall - B/2 = "
            f"{ceiling:.3f} m (02a section 2 invariant)")

    # The order of the weights
    order = [("w_bnd", self.w_bnd), ("w_dom", self.w_dom),
             ("w_obs", self.w_obs), ("w_col", self.w_col),
             ("w_pf", self.w_pf), ("w_prog", self.w_prog),
             ("w_smooth", self.w_smooth), ("w_exist", self.w_exist)]
    for (n_hi, hi), (n_lo, lo) in zip(order, order[1:]):
        if not hi > lo:
            raise ValueError(f"coefficient ordering violated: {n_hi}={hi} "
                             f"must exceed {n_lo}={lo} (02a section 7)")

    # A collision must be worse than the least compliant episode without one.
    if not abs(self.r_collision) > self.w_col * self.max_encounter_steps:
        raise ValueError(
            f"|r_collision| {abs(self.r_collision)} must exceed "
            f"w_col * max_encounter_steps = "
            f"{self.w_col * self.max_encounter_steps} (02 section 5, `R-7`)")

    # A stop must cost something, but less than a collision.
    if not (self.r_collision < self.r_estop <= 0.0):
        raise ValueError(f"r_estop {self.r_estop} must lie in (r_collision, 0] = "
                         f"({self.r_collision}, 0]: a stop is never free and never "
                         f"worse than hitting something")

    if not self.t_act < self.t_engage:
        raise ValueError(f"t_act {self.t_act} must be below t_engage "
                         f"{self.t_engage}: the obligation cannot become "
                         f"urgent before the encounter has engaged")
    if not self.d_cut > self.d_oa:
        raise ValueError(f"d_cut {self.d_cut} must exceed d_oa {self.d_oa}")

    # An encounter must be active before an obligation applies.
    if not self.kappa_eng > 1.0:
        raise ValueError(f"kappa_eng {self.kappa_eng} must exceed 1.0, or "
                         f"engagement fires at the compliant separation "
                         f"itself (02a section 6.1)")

    if self.kappa_delta is None or self.kappa_delta <= 0.0:
        raise ValueError("kappa_delta must come from the actuator rate "
                         "limit; None means 05 has not delivered it")
    if not self.kappa_rel > self.kappa_eng:
        raise ValueError(f"kappa_rel {self.kappa_rel} must exceed kappa_eng "
                         f"{self.kappa_eng}, or an encounter clears at the "
                         f"same range it engages and the state machine chatters")

    unknown = set(self.colregs_term_mask) - {"port", "bow", "side", "hold", "r8"}
    if unknown:
        raise ValueError(f"unknown COLREGs terms in the mask: {sorted(unknown)}")
    unknown = set(self.dense_term_mask) - {"pf", "prog", "exist", "smooth",
                                           "obs", "bnd", "dom", "col"}
    if unknown:
        raise ValueError(f"unknown dense terms in the mask: {sorted(unknown)}")
```

</details>

---

## 3. The state the terms read (`RewardState`)

<a id="terms.RewardState"></a>

### `class RewardState`

The own ship and the scene in one step, except what belongs to a single target.

```python
class RewardState(
    u=0.0, v=0.0, r=0.0, heading_deg=0.0, perceived_heading_deg=None, perceived_u=None,
    e_y=0.0, chi=0.0, chi_la=0.0, w_local=cfg_mod.MAP_WIDTH, r_path=0.0, ds=0.0, l_path=1.0,
    d_bnd=float('inf'), d_clear=float('inf'), dom_intrusion=0.0, d_rudder=0.0, d_throttle=0.0,
    step_index=0, open_water=False, estop_active=False)
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `u` | `float` | `0.0` | surge, m/s |
| `v` | `float` | `0.0` | sway, m/s |
| `r` | `float` | `0.0` | yaw rate, **rad/s** |
| `heading_deg` | `float` | `0.0` | heading [deg], clockwise from +y |
| `perceived_heading_deg` | `Optional[float]` | `None` | heading as perceived [deg], for comparison with the heading at engagement; None uses the true one |
| `perceived_u` | `Optional[float]` | `None` | surge speed as perceived [m/s]; None uses the true one |
| `e_y` | `float` | `0.0` | cross-track error, m, +ve to starboard |
| `chi` | `float` | `0.0` | course error, rad |
| `chi_la` | `float` | `0.0` | lookahead course error, rad |
| `w_local` | `float` | `cfg_mod.MAP_WIDTH` | local channel width, m |
| `r_path` | `float` | `0.0` | yaw rate required to track the path, rad/s |
| `ds` | `float` | `0.0` | along-path advance this step, m |
| `l_path` | `float` | `1.0` | total path length, m |
| `d_bnd` | `float` | `float('inf')` | hull to channel boundary, m |
| `d_clear` | `float` | `float('inf')` | hull to nearest static obstacle in swath, m |
| `dom_intrusion` | `float` | `0.0` | deepest intrusion of a true target into the ship domain: 0 clear, 1 at the centre |
| `d_rudder` | `float` | `0.0` | change in normalised rudder command |
| `d_throttle` | `float` | `0.0` | change in normalised throttle command |
| `step_index` | `int` | `0` | number of the step in the episode |
| `open_water` | `bool` | `False` | there is no channel |
| `estop_active` | `bool` | `False` | the emergency stop holds the vessel in this step |

**How it works**

Everything about the own ship and the scene that is not about a particular target, assembled by the
environment:

- the **true** motion (u, v, r in rad/s, heading), and optionally the **perceived** heading and
  surge, for terms compared with a value latched from perception;
- the path errors, the local width and the path yaw rate;
- this step's progress and the path length;
- the **true** clearances: hull to boundary, hull to the nearest static obstacle, and the deepest
  intrusion into the ship domain;
- the changes in rudder and throttle;
- the step index, open water, and whether an emergency stop is holding.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L25"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 25–66 (42 lines)</summary>

```python
@dataclass
class RewardState:
    """The own ship and the scene in one step, except what belongs to a single target."""

    # --- own-ship motion (ground truth; the physical terms read it) --------------------------
    u: float = 0.0                     # surge, m/s
    v: float = 0.0                     # sway, m/s
    r: float = 0.0                     # yaw rate, **rad/s**
    heading_deg: float = 0.0

    # --- perceived motion, for terms compared with a perceived latch -------------------------
    # Perceived heading, compared with the perceived heading at the start of an encounter; None uses
    # the physical one.
    perceived_heading_deg: Optional[float] = None
    perceived_u: Optional[float] = None

    # --- path errors -------------------------------------------------------------------------
    e_y: float = 0.0                   # cross-track error, m, +ve to starboard
    chi: float = 0.0                   # course error, rad
    chi_la: float = 0.0                # lookahead course error, rad
    w_local: float = cfg_mod.MAP_WIDTH  # local channel width, m
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- progress ----------------------------------------------------------------------------
    ds: float = 0.0                    # along-path advance this step, m
    l_path: float = 1.0                # total path length, m

    # --- clearances (ground truth, from the map and the true geometry) -----------------------
    d_bnd: float = float("inf")        # hull to channel boundary, m
    d_clear: float = float("inf")      # hull to nearest static obstacle in swath, m
    # Deepest intrusion of a *true* target into the ship domain: 0 clear, 1 at the centre.
    dom_intrusion: float = 0.0

    # --- action ------------------------------------------------------------------------------
    d_rudder: float = 0.0              # change in normalised rudder command
    d_throttle: float = 0.0            # change in normalised throttle command

    # --- bookkeeping -------------------------------------------------------------------------
    step_index: int = 0
    open_water: bool = False
    # The emergency stop holds the vessel in this step.
    estop_active: bool = False
```

</details>

---

## 4. The speed reference and its two exceptions

**`_slowing_clears` and `effective_speed_reference`**

The path term rewards moving at the reference speed $U_{ref}$. Two situations make the lawful action
a slowdown, and the reward must not punish it:

- **While an emergency stop holds**, the speed gate is suspended (inside `r_pf`); the vessel is
  stopping because it was told to.
- **R-5, narrow-channel overtaking where the port pass does not fit:** the lawful fallback is to
  hold astern of the target at its speed. The reference becomes the target's speed (at least the
  lowest reachable speed), and the existence cost is suspended, because holding station is not
  wandering.
- **R-2, a give-way encounter whose compliant turn is inadmissible:** Rule 8(e) says to slow
  down. The reference drops to 40 % of $U_{ref}$, but only if slowing actually clears the target. A
  head-on target runs onto a stopped ship, so there the answer is lateral room, not a stop.

<a id="terms._slowing_clears"></a>

### `_slowing_clears()`

Would slowing down let the target pass clear? (`R2_SLOWDOWN_TEST` chooses the test.)

```python
_slowing_clears(ctx) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ctx` | the encounter with one target (`EncounterContext`) |

**Returns** `bool`

**Used by** [`effective_speed_reference`](#terms.effective_speed_reference), [`r8_parts`](#terms.r8_parts)

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L70), lines 70–73</sub>

```python
def _slowing_clears(ctx) -> bool:
    """Would slowing down let the target pass clear?  (`R2_SLOWDOWN_TEST` chooses the test.)"""
    name = "stop_clears" if cfg_mod.R2_SLOWDOWN_TEST == "stop" else "slowdown_clears"
    return bool(getattr(ctx, name, True))
```

<a id="terms.effective_speed_reference"></a>

### `effective_speed_reference()`

Speed reference of the path term and scale of the time cost, with the reason for each.

```python
effective_speed_reference(state, contexts, cfg) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `dict` – `u_ref_eff` [m/s], `w_exist_scale`, `reason` and `rule`

**Used by** [`r_pf`](#terms.r_pf)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L76"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 76–113 (38 lines)</summary>

```python
def effective_speed_reference(state: RewardState, contexts, cfg) -> dict:
    """Speed reference of the path term and scale of the time cost, with the reason for each.

    Two cases in which the correct action is to slow down:

    * the own ship gives way but has no room to turn (Rule 8(e)): the reference drops to
      `U_REF_SLOW_FACTOR * U_REF`;
    * it overtakes in a channel too narrow to pass: the reference is the target's speed, and the
      time cost is suspended while it stays astern.
    """
    result = {"u_ref_eff": float(cfg.u_ref), "w_exist_scale": 1.0,
              "reason": "nominal", "rule": ""}

    # During an emergency stop only the geometry counts, not the speed.
    if getattr(state, "estop_active", False):
        return {"u_ref_eff": float(cfg.u_ref), "w_exist_scale": 1.0,
                "reason": "emergency stop latched: speed gate suspended",
                "rule": "8(e) stop"}

    for ctx in _iter(contexts):
        if not ctx.engaged:
            continue
        if ctx.cls == ctxmod.enc.OVERTAKING and not ctx.a_port:
            return {"u_ref_eff": max(float(ctx.speed_ts), float(cfg.u_min_reachable)),
                    "w_exist_scale": 0.0,
                    "reason": "hold astern, port pass does not fit",
                    "rule": "R-5"}

    for ctx in _iter(contexts):
        # Slowing down is accepted only if the target then passes clear.
        if (ctx.engaged and ctx.gives_way and not ctx.turn_admissible
                and _slowing_clears(ctx)):
            result = {"u_ref_eff": float(cfg.u_ref) * float(cfg.u_ref_slow_factor),
                      "w_exist_scale": 1.0,
                      "reason": "8(e) slowdown, alteration inadmissible",
                      "rule": "R-2"}
            break
    return result
```

</details>

<a id="terms.overspeed_gate"></a>

### `overspeed_gate()`

1 up to `u_ref * (1 + tol)`, then falling linearly to 0 over `u_ref * span`.

```python
overspeed_gate(u, u_ref, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `u` | `float` | surge speed [m/s] |
| `u_ref` | `float` | speed reference [m/s] |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float` – factor from 0 to 1

**How it works**

The speed gate also falls for **speeding**: 1 up to 1.2 × $U_{ref}$, then linearly to 0 at
1.7 × $U_{ref}$. It always uses the nominal $U_{ref}$, so the exceptions above make slowing free
without making cruising costly.

**Used by** [`r_pf`](#terms.r_pf)

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L116), lines 116–124</sub>

```python
def overspeed_gate(u: float, u_ref: float, cfg) -> float:
    """1 up to `u_ref * (1 + tol)`, then falling linearly to 0 over `u_ref * span`.

    Uses the nominal reference, so that a lowered one does not penalise cruising.
    """
    tol = float(getattr(cfg, "overspeed_tol", float("inf")))
    span = max(float(getattr(cfg, "overspeed_span", 1.0)), 1e-6)
    excess = (float(u) - float(u_ref) * (1.0 + tol)) / (float(u_ref) * span)
    return float(np.clip(1.0 - excess, 0.0, 1.0))
```

---

## 5. Task and safety terms

<a id="terms.r_pf"></a>

### `r_pf()`

Path-following term, from -1 (far from the path, off course or slow) to 0.

```python
r_pf(state, contexts, cfg, u_ref_eff=None) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `state` | `RewardState` |  | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  |  | the reward's coefficients (`RewardConfig`) |
| `u_ref_eff` | `float` | `None` | speed reference of this step [m/s] |

**Returns** `float`

**How it works**

**Path following**, in [−1, 0]:

$$\tilde e_y = \operatorname{clip}\!\left(\frac{e_y}{W_{local}/2}, -1, 1\right),\qquad \tilde\chi^* = \omega_{LA}\chi_{LA} + (1 - \omega_{LA})\chi$$

$$q_t = w_e\,e^{-\gamma_e\tilde e_y^2} + (1 - w_e)\,\frac{1 + \cos\tilde\chi^*}{2},\qquad g_u = \operatorname{clip}\!\left(\frac{u}{U_{ref,eff}}, 0, 1\right)\times\text{overspeed gate}$$

$$r_{pf} = -(1 - g_u\,q_t)$$

- $q_t$ is the path quality: 1 when on the path and pointing along it.
- $g_u$ is the speed gate. Stopping makes $g_u = 0$ and therefore the full penalty, so a stationary
  vessel cannot collect a perfect path score.
- The cross-track error is divided by the **local half-width**, so the term's gradient is the same
  in every channel width.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L128"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 128–157 (30 lines)</summary>

```python
def r_pf(state: RewardState, contexts, cfg, u_ref_eff: float = None) -> float:
    """Path following, [-1, 0].

        e  = e_y / (W_local / 2)
        chi* = omega_LA chi_LA + (1 - omega_LA) chi
        q  = w_e exp(-gamma_e e^2) + (1 - w_e) (1 + cos chi*) / 2
        g  = clip(u / U_ref, 0, 1)
        r_pf = -(1 - g q)

    Dividing by the local half-width keeps the range of the term equal in all channels.  A vessel
    at rest gets the full penalty, even on the path.
    """
    if u_ref_eff is None:
        u_ref_eff = effective_speed_reference(state, contexts, cfg)["u_ref_eff"]

    width = float(cfg.w_ref_open_water) if state.open_water else float(state.w_local)
    half = max(0.5 * width, 1e-6)
    e_tilde = float(np.clip(state.e_y / half, -1.0, 1.0))

    chi_star = cfg.omega_la * state.chi_la + (1.0 - cfg.omega_la) * state.chi
    q = (cfg.w_e * math.exp(-cfg.gamma_e * e_tilde * e_tilde)
         + (1.0 - cfg.w_e) * 0.5 * (1.0 + math.cos(chi_star)))

    # During an emergency stop the speed is not judged.
    if getattr(state, "estop_active", False):
        g_u = 1.0
    else:
        g_u = float(np.clip(max(state.u, 0.0) / max(u_ref_eff, 1e-6), 0.0, 1.0))
        g_u *= overspeed_gate(state.u, cfg.u_ref, cfg)
    return float(np.clip(-(1.0 - g_u * q), -1.0, 0.0))
```

</details>

<a id="terms.r_bnd"></a>

### `r_bnd()`

Distance to the channel boundary, [-1, 0]: `-max(0, 1 - d_b / d_safe)^2`.

```python
r_bnd(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Boundary**, in [−1, 0]: $r_{bnd} = -\bigl[\max(0,\ 1 - d_b/d_{safe})\bigr]^2$, with $d_b$ the true
hull-to-boundary distance and $d_{safe}$ = 0.35 m. It is zero in open water. It carries the
largest weight, so slowing always beats touching the boundary.

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L160), lines 160–170</sub>

```python
def r_bnd(state: RewardState, contexts, cfg) -> float:
    """Distance to the channel boundary, [-1, 0]: `-max(0, 1 - d_b / d_safe)^2`.

    `d_b` is measured from the hull on the map.  Zero in open water.
    """
    if state.open_water:
        return 0.0
    if not np.isfinite(state.d_bnd):
        return 0.0
    excess = max(0.0, 1.0 - float(state.d_bnd) / max(float(cfg.d_safe), 1e-9))
    return float(np.clip(-(excess ** 2), -1.0, 0.0))
```

**`r_dom` and `domain_intrusion`**

**Ship domain**, in [−1, 0]: $r_{dom} = -\bigl[\max(0,\ 1 - d_{TS}/d_{dom}(\beta))\bigr]^2$, the deepest
intrusion over the **true** targets. $d_{dom}(\beta)$ is the domain radius at the target's bearing.
It is computed from simulated truth, never from tracks: a target the sensor missed must not be free
to be close.

<a id="terms.r_dom"></a>

### `r_dom()`

Intrusion of a true target into the ship domain, [-1, 0].

```python
r_dom(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L173), lines 173–180</sub>

```python
def r_dom(state: RewardState, contexts, cfg) -> float:
    """Intrusion of a true target into the ship domain, [-1, 0].

        r_dom = -max(0, 1 - d_TS / d_dom(beta_TS))^2

    Measured between the centres, like DCPA and the required distance `d_req`.
    """
    return float(np.clip(-(float(state.dom_intrusion) ** 2), -1.0, 0.0))
```

<a id="terms.domain_intrusion"></a>

### `domain_intrusion()`

Deepest intrusion into the ship domain over the true targets, in [0, 1].

```python
domain_intrusion(p_os, heading_os_deg, true_targets, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p_os` |  | own position (x, y) [m] |
| `heading_os_deg` | `float` | own heading [deg], clockwise from +y |
| `true_targets` |  | the targets' true states |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float` – 0 clear, 1 at the centre of the domain

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L183), lines 183–194</sub>

```python
def domain_intrusion(p_os, heading_os_deg: float, true_targets, cfg) -> float:
    """Deepest intrusion into the ship domain over the true targets, in [0, 1]."""
    worst = 0.0
    for target in true_targets or ():
        dx = float(target.x) - float(p_os[0])
        dy = float(target.y) - float(p_os[1])
        d_ts = float(np.hypot(dx, dy))
        beta = cc.relative_bearing_deg(p_os, heading_os_deg, (target.x, target.y))
        d_dom = cc.domain_scale(beta, fore=cfg.dom_fore, aft=cfg.dom_aft,
                                lateral=cfg.dom_abeam)
        worst = max(worst, max(0.0, 1.0 - d_ts / max(d_dom, 1e-9)))
    return float(np.clip(worst, 0.0, 1.0))
```

<a id="terms.r_obs"></a>

### `r_obs()`

Distance to static obstacles, [-1, 0]; zero beyond `d_cut`.

```python
r_obs(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Static obstacles**, in [−1, 0], a shifted exponential that is exactly zero beyond 2 m:

$$\varepsilon = e^{-d_{cut}/d_{oa}},\qquad r_{obs} = -\operatorname{clip}\!\left(\frac{e^{-d/d_{oa}} - \varepsilon}{1 - \varepsilon},\ 0,\ 1\right)$$

with d the true hull-to-hull clearance to the nearest obstacle within ±135° of the bow. An unshifted
exponential would leave a constant background penalty with no gradient.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L197"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 197–211 (15 lines)</summary>

```python
def r_obs(state: RewardState, contexts, cfg) -> float:
    """Distance to static obstacles, [-1, 0]; zero beyond `d_cut`.

        eps = exp(-d_cut / d_oa)
        r_obs = -clip((exp(-d_clear / d_oa) - eps) / (1 - eps), 0, 1)

    `d_clear` is the smallest hull clearance within the arc that the pooled LiDAR covers, so an
    obstacle that cannot be observed is not charged.
    """
    d = float(state.d_clear)
    if not np.isfinite(d):
        return 0.0
    eps_cut = math.exp(-float(cfg.d_cut) / max(float(cfg.d_oa), 1e-9))
    raw = (math.exp(-max(d, 0.0) / max(float(cfg.d_oa), 1e-9)) - eps_cut) / (1.0 - eps_cut)
    return float(np.clip(-raw, -1.0, 0.0))
```

</details>

<a id="terms.r_prog"></a>

### `r_prog()`

Progress along the path, [-1, 1]: `clip(N_ref (s_t - s_{t-1}) / L_path, -1, 1)`.

```python
r_prog(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Progress**, in [−1, +1]: $r_{prog} = \operatorname{clip}(N_{ref}\,\Delta s / L_{path},\ -1,\ 1)$, with Δs
the advance in arc length. Summed over a whole path it gives exactly $N_{ref}$, whatever the speed, as
long as the clip does not bind. Slowing therefore costs no progress reward, and speeding (which the
clip limits) gains none.

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L214), lines 214–221</sub>

```python
def r_prog(state: RewardState, contexts, cfg) -> float:
    """Progress along the path, [-1, 1]: `clip(N_ref (s_t - s_{t-1}) / L_path, -1, 1)`.

    The sum over an episode is `N_ref` whatever the speed, so slowing down costs no progress
    reward.  Above `U_REF` the clip applies and speeding gains nothing.
    """
    l_path = max(float(state.l_path), 1e-6)
    return float(np.clip(cfg.n_ref_prog * float(state.ds) / l_path, -1.0, 1.0))
```

<a id="terms.r_exist"></a>

### `r_exist()`

Time cost, always -1; its weight is zero while holding astern in a narrow channel.

```python
r_exist(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Existence**: −1 per step. It makes finishing sooner better.

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L224), lines 224–226</sub>

```python
def r_exist(state: RewardState, contexts, cfg) -> float:
    """Time cost, always -1; its weight is zero while holding astern in a narrow channel."""
    return -1.0
```

**`r_smooth` and `smoothness_scale`**

**Smoothness**, in [−1, 0]:

$$r_{smooth} = -\sigma_t\,\operatorname{clip}\!\left(\left(\frac{\Delta a_\delta}{\kappa_\delta}\right)^2 + w_n\left(\frac{\Delta a_n}{\kappa_n}\right)^2,\ 0,\ 1\right)$$

$\kappa_\delta$ = 0.25 is the rudder's physical rate limit per step. $\sigma_t$ is 0.25 for the first
2 s after an encounter engages and 1 otherwise. Rule 8(b) asks for one large alteration rather than
many small ones: the decisive first alteration is affordable, and later dithering is not.

<a id="terms.r_smooth"></a>

### `r_smooth()`

Smoothness term, from -1 (large change of the action) to 0.

```python
r_smooth(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L229), lines 229–240</sub>

```python
def r_smooth(state: RewardState, contexts, cfg) -> float:
    """Change of the action, [-1, 0].

        r_smooth = -sigma clip((d_rudder / kappa_d)^2 + w_n (d_throttle / kappa_n)^2, 0, 1)

    `sigma` is reduced during the first steps of an encounter: Rule 8(b) asks for one large
    alteration, not a series of small ones.
    """
    quadratic = ((float(state.d_rudder) / max(float(cfg.kappa_delta), 1e-9)) ** 2
                 + float(cfg.w_n) * (float(state.d_throttle) / max(float(cfg.kappa_n), 1e-9)) ** 2)
    return float(np.clip(-smoothness_scale(state, contexts, cfg) * np.clip(quadratic, 0.0, 1.0),
                         -1.0, 0.0))
```

<a id="terms.smoothness_scale"></a>

### `smoothness_scale()`

`sigma_t`: `sigma_enc` inside the free window after engagement, else 1.

```python
smoothness_scale(state, contexts, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float` – factor on the cost of changing the action

**Used by** [`r_smooth`](#terms.r_smooth)

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L243), lines 243–251</sub>

```python
def smoothness_scale(state: RewardState, contexts, cfg) -> float:
    """`sigma_t`: `sigma_enc` inside the free window after engagement, else 1."""
    for ctx in _iter(contexts):
        if not ctx.engaged or ctx.t_engage < 0:
            continue
        since = int(state.step_index) - int(ctx.t_engage)
        if 0 <= since < int(cfg.n_free):
            return float(cfg.sigma_enc)
    return 1.0
```

---

## 6. COLREGs terms

Each sub-term is in [0, 1] (`v_hold` up to 3), is non-zero only while its encounter is **engaged**,
and is multiplied by the proximity gate ρ (closeness of the projected closest approach).

<a id="terms.v_port"></a>

### `v_port()`

Turning the wrong way while giving way, [0, 1].

```python
v_port(state, ctx, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Turning the wrong way while giving way.** With $s_c$ the compliant turn sense (+1 starboard,
−1 port) and $r_{err} = r - r_{path}$:

$$\text{rate form} = \frac{\max(0,\ -s_c\,r_{err}) - r_{dead}}{r_{ref}},\qquad \text{held form} = \frac{\max(0,\ -s_c\,\Delta\psi) - 5°}{20°}$$

$$v_{port} = \rho^*\,\operatorname{clip}(\max(\text{rate form},\ \text{held form}),\ 0,\ 1)$$

- The sign comes from $s_c$, so the same expression penalises a starboard turn during an overtake,
  where port is correct.
- Subtracting the path's yaw rate means following a bend is not a turn.
- It fires on yaw rate, not rudder movement.
- The held form charges a heading kept the wrong way since engagement (Δψ from the latched heading).
- $\rho^*$ is the peak ρ since engagement, so a wrong-way swerve that opens the DCPA cannot lower its
  own penalty.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L255"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 255–282 (28 lines)</summary>

```python
def v_port(state: RewardState, ctx, cfg) -> float:
    """Turning the wrong way while giving way, [0, 1].

        v_port = rho clip((max(0, -s_c (r - r_path)) - r_dead) / r_ref, 0, 1)

    `s_c` is the side the encounter asks for (`compliant_turn_sense`).  Subtracting the yaw rate of
    the path leaves a turn that follows a bend uncharged.  The heading held the wrong way since the
    start of the encounter is charged as well; the larger of the two counts.
    """
    if not (ctx.engaged and ctx.gives_way):
        return 0.0
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return 0.0
    wrong_way = max(0.0, -s_c * (float(state.r) - float(ctx.r_path)))
    severity = (wrong_way - float(cfg.r_dead)) / max(float(cfg.r_ref), 1e-9)
    # Heading held the wrong way since the encounter began; not charged once the target has passed.
    heading = (state.heading_deg if state.perceived_heading_deg is None
               else state.perceived_heading_deg)
    held = max(0.0, -s_c * wrap180(float(heading) - float(ctx.psi_engage)))
    held_severity = ((held - float(cfg.v_port_heading_dead_deg))
                     / max(float(cfg.dpsi_min_deg), 1e-9))
    if cfg_mod.V_PORT_HEADING_NEEDS_ADMISSIBLE and not ctx.turn_admissible:
        held_severity = 0.0
    # Weighted by the peak risk, because the wrong turn itself lowers the current one.
    weight = (max(float(ctx.rho), float(getattr(ctx, "rho_latched", ctx.rho)))
              if cfg_mod.V_PORT_LATCHED_RHO else float(ctx.rho))
    return weight * float(np.clip(max(severity, held_severity), 0.0, 1.0))
```

</details>

<a id="terms.v_bow"></a>

### `v_bow()`

Crossing ahead of the target, [0, 1]: `rho sigma_bow(beta_CPA) clip(1 - DCPA / d_req, 0, 1)`.

```python
v_bow(state, ctx, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Crossing ahead of the target** (crossing and overtaking):

$$v_{bow} = \rho\,\sigma_{bow}(\beta_{CPA})\,\operatorname{clip}(1 - DCPA/d_{req},\ 0,\ 1)$$

$\sigma_{bow}$ is the smooth bow-arc severity of `colregs/geometry.py`, evaluated at the projected
closest approach.

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L285), lines 285–293</sub>

```python
def v_bow(state: RewardState, ctx, cfg) -> float:
    """Crossing ahead of the target, [0, 1]: `rho sigma_bow(beta_CPA) clip(1 - DCPA / d_req, 0, 1)`.

    Evaluated at the predicted CPA.  In an overtaking it catches cutting in after the pass.
    """
    if not (ctx.engaged and ctx.cls in (ctxmod.enc.CROSSING, ctxmod.enc.OVERTAKING)):
        return 0.0
    closeness = float(np.clip(1.0 - float(ctx.dcpa) / max(cfg.d_req, 1e-9), 0.0, 1.0))
    return float(ctx.rho) * geo.sigma_bow(ctx.beta_cpa, cfg.beta_bow_deg) * closeness
```

<a id="terms.v_side"></a>

### `v_side()`

Passing on the wrong side, [0, 1].

```python
v_side(state, ctx, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Passing on the wrong side**, with opposite signs for the two classes:

- **head-on:** the target must pass to port, so a target to starboard at the closest approach
  ($y_{rel,CPA} > 0$) is the violation, scored as $\operatorname{clip}(+y/d_{req}, 0, 1)$;
- **overtaking:** the own ship passes to port of the target, so the target ends up to starboard and
  $y < 0$ is the violation, scored as $\operatorname{clip}(-y/d_{req}, 0, 1)$. It applies only when
  the port pass fits.

Crossing is covered by `v_bow` (pass astern).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L296"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 296–315 (20 lines)</summary>

```python
def v_side(state: RewardState, ctx, cfg) -> float:
    """Passing on the wrong side, [0, 1].

        head-on:     the target should pass to port       clip(+y_rel_CPA / d_req, 0, 1)
        overtaking:  the target should pass to starboard  clip(-y_rel_CPA / d_req, 0, 1)

    The signs are opposite.  Crossings are covered by `v_bow`.  In an overtaking the term applies
    only where there is room to pass.
    """
    if not ctx.engaged:
        return 0.0
    if ctx.cls == ctxmod.enc.HEAD_ON:
        signed = +float(ctx.y_rel_cpa)
    elif ctx.cls == ctxmod.enc.OVERTAKING:
        if not ctx.a_port:
            return 0.0
        signed = -float(ctx.y_rel_cpa)
    else:
        return 0.0
    return float(ctx.rho) * float(np.clip(signed / max(cfg.d_req, 1e-9), 0.0, 1.0))
```

</details>

<a id="terms.v_hold"></a>

### `v_hold()`

Not holding course and speed while being overtaken (Rule 17(a)(i)).

```python
v_hold(state, ctx, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

**How it works**

**Not holding course and speed while being overtaken** (Rule 17(a)(i)):

$$v_{hold} = \rho\left[\operatorname{clip}\!\left(\left(\frac{r - r_{path}}{r_{hold}}\right)^2 + \left(\frac{u - u_{engage}}{\Delta u_{hold}}\right)^2,\ 0,\ 1\right) + \operatorname{clip}\!\left(\frac{|\Delta u| - \Delta u_{hold}}{0.10},\ 0,\ 2\right)\right]$$

- The second part keeps growing beyond the speed tolerance (up to 3 × full severity), so fleeing an
  overtaker is not free.
- It is **suppressed in extremis** (Rule 17(b)): when the give-way vessel alone can no longer avoid
  collision, the reward must not tell the stand-on vessel to hold course into it.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L318"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 318–338 (21 lines)</summary>

```python
def v_hold(state: RewardState, ctx, cfg) -> float:
    """Not holding course and speed while being overtaken (Rule 17(a)(i)).

        v_hold = rho clip(((r - r_path) / r_hold)^2 + ((u - u_start) / du_hold)^2, 0, 1)

    With `V_HOLD_GROWS` the speed part keeps growing up to `V_HOLD_CAP`.  The term is off when a
    collision is imminent, because Rule 17(b) then requires action.
    """
    if not (ctx.engaged and ctx.cls == ctxmod.enc.BEING_OVERTAKEN):
        return 0.0
    if ctx.in_extremis:
        return 0.0
    yaw = (float(state.r) - float(ctx.r_path)) / max(float(cfg.r_hold), 1e-9)
    perceived_u = state.u if state.perceived_u is None else state.perceived_u
    du = float(perceived_u) - float(ctx.u_engage)
    surge = du / max(float(cfg.du_hold), 1e-9)
    value = float(np.clip(yaw * yaw + surge * surge, 0.0, 1.0))
    if cfg_mod.V_HOLD_GROWS:
        excess = (abs(du) - float(cfg.du_hold)) / max(float(cfg.v_hold_excess_span), 1e-9)
        value += float(np.clip(excess, 0.0, float(cfg.v_hold_cap) - 1.0))
    return float(ctx.rho) * value
```

</details>

**`v_r8` and `r8_parts`**

**Rule 8: action too late or too small**, based on the **deficit**:

$$A_{req} = \operatorname{clip}(\Delta y_{req}/d_{req},\ 0,\ 1),\qquad A_t = \frac{\Delta u_{red}}{\Delta u_{min}} + \left[\frac{\Delta\psi_c}{\Delta\psi_{min}}\ \text{if the turn is admissible}\right]$$

$$\text{urgency} = \operatorname{clip}(1 - TCPA/T_{act},\ 0,\ 1),\qquad v_{r8} = \text{urgency}\times\operatorname{clip}(A_{req} - A_t,\ 0,\ 1)$$

- $A_{req}$ is how much separation is still owed. A target already on a clear passing line
  ($DCPA \ge d_{req}$) owes nothing, so holding course is correct and costs nothing (Rule 9(a)
  compliance satisfies Rule 14).
- $A_t$ is the action taken: heading change in the compliant sense ($\Delta\psi_c$, relative to
  20°) and speed reduction ($\Delta u_{red}$, relative to 30 % of cruise). Turns count only in the
  compliant direction, and only when they fit, unless slowing cannot clear, in which case the turn
  is the only help.
- Heading and speed are compared on the perceived values, the same frame as the latch.

<a id="terms.v_r8"></a>

### `v_r8()`

Late or insufficient action (Rule 8), [0, 1].

```python
v_r8(state, ctx, cfg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/src/reward/terms.py`](../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L341), lines 341–352</sub>

```python
def v_r8(state: RewardState, ctx, cfg) -> float:
    """Late or insufficient action (Rule 8), [0, 1].

        A_req   = clip(Dy_req / d_req, 0, 1)                 action still needed
        A_t     = dpsi_correct / dpsi_min + du / du_min      action taken
        urgency = clip(1 - TCPA / T_act, 0, 1)
        v_r8    = urgency clip(A_req - A_t, 0, 1)

    A target that already passes at the required distance asks for no action.  Only a turn to the
    correct side counts, and only where there is room for it; otherwise slowing down does.
    """
    return r8_parts(state, ctx, cfg)["value"]
```

<a id="terms.r8_parts"></a>

### `r8_parts()`

`v_r8` with its intermediate values, for the panel.

```python
r8_parts(state, ctx, cfg) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `dict` – `value` and the quantities it is made of

**Used by** [`v_r8`](#terms.v_r8), [`explain_colregs`](#terms.explain_colregs)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L355"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 355–383 (29 lines)</summary>

```python
def r8_parts(state: RewardState, ctx, cfg) -> dict:
    """`v_r8` with its intermediate values, for the panel."""
    parts = {"a_req": float(ctx.a_req), "dpsi_c": 0.0, "du_red": 0.0,
             "a_t": 0.0, "urgency": 0.0, "value": 0.0}
    if not (ctx.engaged and ctx.gives_way):
        return parts
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return parts

    # The values at the start of the encounter were perceived, so the change is measured on perceived
    # values too.
    perceived_heading = (state.heading_deg if state.perceived_heading_deg is None
                         else state.perceived_heading_deg)
    perceived_u = state.u if state.perceived_u is None else state.perceived_u
    dpsi = wrap180(float(perceived_heading) - float(ctx.psi_engage))
    parts["dpsi_c"] = max(0.0, s_c * dpsi)
    parts["du_red"] = max(0.0, float(ctx.u_engage) - float(perceived_u))

    a_t = parts["du_red"] / max(float(cfg.du_min), 1e-9)
    # Where slowing down cannot clear the target, the turn counts even without enough room.
    if ctx.turn_admissible or not _slowing_clears(ctx):
        a_t += parts["dpsi_c"] / max(float(cfg.dpsi_min_deg), 1e-9)
    parts["a_t"] = a_t

    parts["urgency"] = float(np.clip(
        1.0 - float(ctx.tcpa) / max(float(cfg.t_act), 1e-9), 0.0, 1.0))
    parts["value"] = parts["urgency"] * float(np.clip(parts["a_req"] - a_t, 0.0, 1.0))
    return parts
```

</details>

<a id="terms.explain_colregs"></a>

### `explain_colregs()`

In words, why each COLREGs term has its value (for the panel).

```python
explain_colregs(state, ctx, cfg) -> Dict[str, str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `ctx` |  | the encounter with one target (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `Dict[str, str]` – one sentence per term

**How it works**

A human-readable reason for each sub-term's value at this step (for the render panel), written from
the context alone, so the reason and the value cannot disagree.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L386"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 386–447 (62 lines)</summary>

```python
def explain_colregs(state: RewardState, ctx, cfg) -> Dict[str, str]:
    """In words, why each COLREGs term has its value (for the panel)."""
    cls = ctx.cls
    if not ctx.engaged:
        common = f"not engaged ({ctx.state})"
        return {name: common for name in COLREGS_TERMS}

    sense = {1: "STBD", -1: "PORT", 0: "none"}[int(ctx.compliant_turn_sense)]
    out = {}

    if cls not in GIVE_WAY:
        out["port"] = f"n/a for {cls}"
    elif ctx.compliant_turn_sense == 0:
        out["port"] = "no compliant sense"
    else:
        excess = -ctx.compliant_turn_sense * (float(state.r) - float(ctx.r_path))
        if excess <= cfg.r_dead:
            out["port"] = f"turning {sense} or holding, compliant"
        else:
            out["port"] = f"turning against {sense} at {excess:+.3f} rad/s"

    if cls not in (ctxmod.enc.CROSSING, ctxmod.enc.OVERTAKING):
        out["bow"] = f"n/a for {cls}"
    elif ctx.dcpa >= cfg.d_req:
        out["bow"] = f"DCPA {ctx.dcpa / max(cfg.d_req, 1e-9):.2f} dreq, clear"
    else:
        out["bow"] = (f"beta_CPA {ctx.beta_cpa:.0f}, "
                      f"DCPA {ctx.dcpa / max(cfg.d_req, 1e-9):.2f} dreq")

    if cls == ctxmod.enc.HEAD_ON:
        side = "STBD" if ctx.y_rel_cpa > 0 else "PORT"
        out["side"] = f"TS to {side} at CPA, needs PORT"
    elif cls == ctxmod.enc.OVERTAKING:
        if not ctx.a_port:
            out["side"] = "port pass inadmissible, hold astern (R-5)"
        else:
            side = "STBD" if ctx.y_rel_cpa > 0 else "PORT"
            out["side"] = f"TS to {side} at CPA, needs STBD"
    else:
        out["side"] = f"n/a for {cls}"

    if cls != ctxmod.enc.BEING_OVERTAKEN:
        out["hold"] = f"wrong class ({cls})"
    elif ctx.in_extremis:
        out["hold"] = "in extremis, 17(b) release"
    else:
        out["hold"] = f"holding from psi {ctx.psi_engage:.0f} u {ctx.u_engage:.2f}"

    if cls not in GIVE_WAY:
        out["r8"] = f"n/a for {cls}"
    else:
        parts = r8_parts(state, ctx, cfg)
        if parts["a_req"] <= 1e-6:
            out["r8"] = "A_req 0: 9(a) compliance satisfies 14"
        elif not ctx.turn_admissible:
            out["r8"] = f"8(e) only: no {sense} room, A_t {parts['a_t']:.2f}"
        elif parts["a_t"] >= parts["a_req"]:
            out["r8"] = f"A_t {parts['a_t']:.2f} >= A_req {parts['a_req']:.2f}, discharged"
        else:
            out["r8"] = (f"A_t {parts['a_t']:.2f} < A_req {parts['a_req']:.2f}, "
                         f"urgency {parts['urgency']:.2f}")
    return out
```

</details>

<a id="terms.colregs_group"></a>

### `colregs_group()`

The COLREGs terms combined into one value.

```python
colregs_group(state, contexts, cfg) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `state` | `RewardState` | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  | the encounter contexts by track id (`EncounterContext`) |
| `cfg` |  | the reward's coefficients (`RewardConfig`) |

**Returns** `dict` – `v_col`, its value before clipping, the terms, and the target they belong to

**How it works**

**The COLREGs group:**

$$v_{col} = \operatorname{clip}(0.55\,v_{port} + 0.55\,v_{bow} + 0.40\,v_{side} + 0.45\,v_{hold} + 0.50\,v_{r8},\ 0,\ 1),\qquad r_{col} = -v_{col}$$

It is clipped to 1 **before** the group weight, so no combination of violations can exceed $w_{col}$ in
one step and the group can never outrank the safety terms. With several targets, the worst target
counts, not the sum. A mask can switch individual sub-terms off.

**Used by** `r_col`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L461"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 461–486 (26 lines)</summary>

```python
def colregs_group(state: RewardState, contexts, cfg) -> dict:
    """The COLREGs terms combined.

        v_col = clip(0.55 v_port + 0.55 v_bow + 0.40 v_side + 0.45 v_hold + 0.50 v_r8, 0, 1)
        r_col = -v_col

    The clip keeps the group below the safety terms.  With several targets the worst one counts.
    """
    sub_w = {"port": cfg.w_port, "bow": cfg.w_bow, "side": cfg.w_side,
             "hold": cfg.w_hold, "r8": cfg.w_r8}
    best = {"v_col": 0.0, "parts": {k: 0.0 for k in COLREGS_TERMS},
            "pre_clip": 0.0, "track_id": None}

    if not cfg.colregs_terms_enabled:
        return best

    for ctx in _iter(contexts):
        parts = {}
        for name, fn in COLREGS_TERMS.items():
            parts[name] = fn(state, ctx, cfg) if name in cfg.colregs_term_mask else 0.0
        pre_clip = sum(sub_w[name] * value for name, value in parts.items())
        v_col = float(np.clip(pre_clip, 0.0, 1.0))
        if v_col >= best["v_col"]:
            best = {"v_col": v_col, "parts": parts, "pre_clip": float(pre_clip),
                    "track_id": ctx.track_id}
    return best
```

</details>

The dense-term table, each term's declared range (checked by a test), and small helpers.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/terms.py#L489"><code>static_dynamic_obstacles/src/reward/terms.py</code></a>, lines 489–524 (36 lines)</summary>

```python
def r_col(state: RewardState, contexts, cfg) -> float:
    """The COLREGs group as a penalty in `[-1, 0]`."""
    return -colregs_group(state, contexts, cfg)["v_col"]


# --- Helpers ---------------------------------------------------------------------------------
DENSE_TERMS = {
    "pf": r_pf,
    "prog": r_prog,
    "exist": r_exist,
    "smooth": r_smooth,
    "obs": r_obs,
    "bnd": r_bnd,
    "dom": r_dom,
    "col": r_col,
}

# Range of each term
TERM_RANGE = {name: (-1.0, 0.0) for name in DENSE_TERMS}
TERM_RANGE["prog"] = (-1.0, 1.0)


def _iter(contexts):
    """Iterate contexts whether they arrive as a dict, a sequence or one object."""
    if contexts is None:
        return ()
    if isinstance(contexts, dict):
        return tuple(contexts.values())
    if hasattr(contexts, "track_id"):
        return (contexts,)
    return tuple(contexts)


def _bearing_from_ctx(ctx) -> float:
    """Perceived bearing, used for the radius of the ship domain."""
    return float(ctx.alpha)
```

</details>

---

## 7. The weighted sum (`reward.py`)

<a id="reward.RewardBreakdown"></a>

### `class RewardBreakdown`

One step's reward, decomposed.

```python
class RewardBreakdown(
    total=0.0, dense=0.0, terminal=0.0, intervention=0.0, term=field(default_factory=dict),
    weighted=field(default_factory=dict), colregs=field(default_factory=dict),
    colregs_pre_clip=0.0, colregs_track=None, u_ref_eff=0.0, u_ref_rule='', u_ref_reason='',
    w_exist_scale=1.0, sigma_smooth=1.0, dominant='')
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `total` | `float` | `0.0` | reward of the step |
| `dense` | `float` | `0.0` | weighted sum of the terms that act in every step |
| `terminal` | `float` | `0.0` | reward for the end of the episode |
| `intervention` | `float` | `0.0` | cost of an emergency stop, once |
| `term` | `Dict[str, float]` | `field(default_factory=dict)` | pre-weight |
| `weighted` | `Dict[str, float]` | `field(default_factory=dict)` | post-weight |
| `colregs` | `Dict[str, float]` | `field(default_factory=dict)` | sub-terms, pre-weight |
| `colregs_pre_clip` | `float` | `0.0` | sum of the COLREGs terms before it is limited to 1 |
| `colregs_track` | `Optional[int]` | `None` | track that the COLREGs terms belong to |
| `u_ref_eff` | `float` | `0.0` | speed reference of this step [m/s] |
| `u_ref_rule` | `str` | `''` | rule that changed the speed reference, or empty |
| `u_ref_reason` | `str` | `''` | why, in words |
| `w_exist_scale` | `float` | `1.0` | factor on the time cost |
| `sigma_smooth` | `float` | `1.0` | factor on the cost of changing the action |
| `dominant` | `str` | `''` | name of the term with the largest weighted value |

**How it works**

One step's reward, decomposed:

- the total, dense, terminal and intervention parts;
- every term before and after weighting;
- the COLREGs sub-terms and their pre-clip sum;
- the speed reference with its rule and reason;
- the smoothness scale;
- the dominant term.

`as_info` flattens it into the logging keys.

**Used by** [`RewardFunction.__call__`](#reward.RewardFunction.__call__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/reward.py#L14"><code>static_dynamic_obstacles/src/reward/reward.py</code></a>, lines 14–52 (39 lines)</summary>

```python
@dataclass
class RewardBreakdown:
    """One step's reward, decomposed.  Every panel field is a read of this."""

    total: float = 0.0
    dense: float = 0.0
    terminal: float = 0.0
    intervention: float = 0.0            # cost of an emergency stop, once

    term: Dict[str, float] = field(default_factory=dict)        # pre-weight
    weighted: Dict[str, float] = field(default_factory=dict)    # post-weight
    colregs: Dict[str, float] = field(default_factory=dict)     # sub-terms, pre-weight
    colregs_pre_clip: float = 0.0
    colregs_track: Optional[int] = None

    u_ref_eff: float = 0.0
    u_ref_rule: str = ""
    u_ref_reason: str = ""
    w_exist_scale: float = 1.0
    sigma_smooth: float = 1.0

    dominant: str = ""

    def as_info(self, prefix: str = "reward") -> Dict[str, float]:
        """The parts as `{key: value}` for the info dict."""
        out: Dict[str, float] = {}
        for name, value in self.term.items():
            out[f"{prefix}/term/{name}"] = float(value)
        for name, value in self.weighted.items():
            out[f"{prefix}/weighted/{name}"] = float(value)
        for name, value in self.colregs.items():
            out[f"colregs/v_{name}"] = float(value)
        out[f"{prefix}/total"] = float(self.total)
        out[f"{prefix}/dense"] = float(self.dense)
        out[f"{prefix}/terminal"] = float(self.terminal)
        out[f"{prefix}/intervention"] = float(self.intervention)
        out["colregs/pre_clip"] = float(self.colregs_pre_clip)
        out["colregs/u_ref_eff"] = float(self.u_ref_eff)
        return out
```

</details>

<a id="reward.RewardFunction.__call__"></a>

### `RewardFunction.__call__()`

Compute the reward of one step.

```python
RewardFunction.__call__(
    state, contexts, collision=None, reached_goal=False, truncated=False,
    estop_triggered=False, record=True) -> RewardBreakdown
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `state` | `T.RewardState` |  | the own ship and the scene in this step (`RewardState`) |
| `contexts` |  |  | the encounter contexts by track id (`EncounterContext`) |
| `collision` | `Optional[str]` | `None` | what the hull hit (`boundary`, `obstacle` or `target`), or None |
| `reached_goal` | `bool` | `False` | the goal was reached in this step |
| `truncated` | `bool` | `False` | the time limit was reached |
| `estop_triggered` | `bool` | `False` | an emergency stop began in this step |
| `record` | `bool` | `True` | add the step to the episode totals |

**Returns** `RewardBreakdown` – the reward with all its parts

**How it works**

1. The speed reference and the COLREGs group are computed.
2. Each dense term is computed. R-5 suspends the existence cost through its **weight**, so the term
   keeps its declared range.
3. Terms outside the active mask are zeroed (ablation).
4. Dense sum + terminal + intervention: −20 on the step a stop begins, unless that step is also a
   collision, which already carries the larger penalty.
5. The breakdown is recorded in the audit.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/reward.py#L67"><code>static_dynamic_obstacles/src/reward/reward.py</code></a>, lines 67–127 (61 lines)</summary>

```python
def __call__(self, state: T.RewardState, contexts, *,
             collision: Optional[str] = None, reached_goal: bool = False,
             truncated: bool = False, estop_triggered: bool = False,
             record: bool = True) -> RewardBreakdown:
    cfg = self.cfg
    speed = T.effective_speed_reference(state, contexts, cfg)
    group = T.colregs_group(state, contexts, cfg)

    raw = {
        "pf": T.r_pf(state, contexts, cfg, u_ref_eff=speed["u_ref_eff"]),
        "prog": T.r_prog(state, contexts, cfg),
        "exist": T.r_exist(state, contexts, cfg),
        "smooth": T.r_smooth(state, contexts, cfg),
        "obs": T.r_obs(state, contexts, cfg),
        "bnd": T.r_bnd(state, contexts, cfg),
        "dom": T.r_dom(state, contexts, cfg),
        "col": -group["v_col"],
    }
    # The time cost is suspended through its weight while holding astern in a narrow channel.
    weights = {
        "pf": cfg.w_pf, "prog": cfg.w_prog,
        "exist": cfg.w_exist * speed["w_exist_scale"],
        "smooth": cfg.w_smooth, "obs": cfg.w_obs, "bnd": cfg.w_bnd,
        "dom": cfg.w_dom, "col": cfg.w_col,
    }

    weighted = {}
    for name, value in raw.items():
        active = name in cfg.dense_term_mask
        weighted[name] = weights[name] * value if active else 0.0
        if not active:
            raw[name] = 0.0

    dense = float(sum(weighted.values()))
    terminal = self._terminal(collision, reached_goal, truncated)
    # Charged once, on the step a stop begins; a collision in the same step
    # already carries the larger payoff.
    intervention = (float(cfg.r_estop) if estop_triggered and collision is None
                    else 0.0)

    out = RewardBreakdown(
        total=dense + terminal + intervention,
        dense=dense,
        terminal=terminal,
        intervention=intervention,
        term=raw,
        weighted=weighted,
        colregs=dict(group["parts"]),
        colregs_pre_clip=float(group["pre_clip"]),
        colregs_track=group["track_id"],
        u_ref_eff=float(speed["u_ref_eff"]),
        u_ref_rule=str(speed["rule"]),
        u_ref_reason=str(speed["reason"]),
        w_exist_scale=float(speed["w_exist_scale"]),
        sigma_smooth=T.smoothness_scale(state, contexts, cfg),
        dominant=max(weighted, key=lambda k: abs(weighted[k])) if weighted else "",
    )
    if record:
        self.audit.record(out)
    self.last = out
    return out
```

</details>

<a id="reward.RewardFunction._terminal"></a>

### `RewardFunction._terminal()`

Reward at the end of an episode, equal for all kinds of collision.

```python
RewardFunction._terminal(collision, reached_goal, truncated) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `collision` | what the hull hit (`boundary`, `obstacle` or `target`), or None |
| `reached_goal` | the goal was reached in this step |
| `truncated` | the time limit was reached |

**Returns** `float`

**How it works**

The collision payoff is the same for all collision types (obstacle, boundary, target), so the reward
makes no claim about their relative severity. The time-out payoff is 0. It is sound only because the
environment **truncates** at the step limit, so the learner estimates the value of the final state
instead of treating it as a terminal outcome.

**Used by** [`RewardFunction.__call__`](#reward.RewardFunction.__call__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/reward.py#L129"><code>static_dynamic_obstacles/src/reward/reward.py</code></a>, lines 129–142 (14 lines)</summary>

```python
def _terminal(self, collision, reached_goal, truncated) -> float:
    """Reward at the end of an episode, equal for all kinds of collision.

    A timeout gives 0, because the environment truncates and the value of the last state is
    bootstrapped.
    """
    if collision is not None:
        return float(self.cfg.r_collision)
    total = 0.0
    if reached_goal:
        total += float(self.cfg.r_goal)
    if truncated:
        total += float(self.cfg.r_timeout)
    return float(total)
```

</details>

---

## 8. The audit (`audit.py`)

The detectors' thresholds:

- **flat:** a term whose realised range over an episode spans under 5 % of its declared span, after
  at least 3 s. It is a constant offset in disguise: it carries no gradient. That was Paper 2's
  costliest failure.
- **hierarchy floor:** terms averaging under 0.01 per step count as inactive.

<sub>Source: [`static_dynamic_obstacles/src/reward/audit.py`](../asv-lidar/static_dynamic_obstacles/src/reward/audit.py#L16), lines 16–25</sub>

```python
# A term is flat when its range in the episode is below this share of its declared range.
FLAT_FRACTION = 0.05

# Minimum steps before `flat` means anything.  A term cannot have shown its
# range in the first few steps of an episode, and flagging it there would put a
# permanent red marker on the panel for the first second of every run.
FLAT_MIN_STEPS = cfg_mod.steps_for(3.0)

# Terms with a smaller mean contribution per step are inactive and left out of the order check.
HIERARCHY_FLOOR = 0.01
```

<a id="audit.TermStats"></a>

### `class TermStats`

Running statistics for one term across an episode.

```python
class TermStats(
    name, total_weighted=0.0, total_raw=0.0, lo=float('inf'), hi=float('-inf'), steps=0,
    history=field(default_factory=list))
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | `str` |  | name of the term |
| `total_weighted` | `float` | `0.0` | sum of the weighted values |
| `total_raw` | `float` | `0.0` | sum of the values before weighting |
| `lo` | `float` | `float('inf')` | smallest and largest value before weighting |
| `hi` | `float` | `float('-inf')` | smallest and largest value before weighting |
| `steps` | `int` | `0` | number of steps counted |
| `history` | `List[float]` | `field(default_factory=list)` | the latest values |

**How it works**

Running statistics per term: weighted and raw sums, minimum and maximum, step count and a short
history. An identically zero term is inactive, not flat. The existence cost is flat by construction.

**Used by** `TermAudit.record`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/audit.py#L28"><code>static_dynamic_obstacles/src/reward/audit.py</code></a>, lines 28–73 (46 lines)</summary>

```python
@dataclass
class TermStats:
    """Running statistics for one term across an episode."""

    name: str
    total_weighted: float = 0.0
    total_raw: float = 0.0
    lo: float = float("inf")
    hi: float = float("-inf")
    steps: int = 0
    history: List[float] = field(default_factory=list)

    def update(self, raw: float, weighted: float, keep: int) -> None:
        self.total_raw += float(raw)
        self.total_weighted += float(weighted)
        self.lo = min(self.lo, float(raw))
        self.hi = max(self.hi, float(raw))
        self.steps += 1
        self.history.append(float(raw))
        if len(self.history) > keep:
            del self.history[:-keep]

    @property
    def span(self) -> float:
        return 0.0 if self.steps == 0 else self.hi - self.lo

    @property
    def flat(self) -> bool:
        """Range below `FLAT_FRACTION` of the declared one.

        A term that is always zero is inactive, not flat.  `r_exist` is constant by design and is
        always flat.
        """
        if self.steps < FLAT_MIN_STEPS:
            return False
        if self.lo == 0.0 and self.hi == 0.0:
            return False
        lo, hi = TERM_RANGE.get(self.name, (-1.0, 0.0))
        declared = hi - lo
        return declared > 0.0 and self.span < FLAT_FRACTION * declared

    @property
    def mean_abs_weighted(self) -> float:
        if self.steps == 0:
            return 0.0
        return abs(self.total_weighted) / self.steps
```

</details>

<a id="audit.TermAudit"></a>

### `class TermAudit`

Totals of every term over an episode, and the check on their order.

```python
class TermAudit(cfg, keep=100)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `cfg` |  |  | the reward's coefficients (`RewardConfig`) |
| `keep` | `int` | `100` | number of latest values kept per term |

**Methods**

| Name | Purpose |
| --- | --- |
| `episode_dominant` | The term with the largest absolute episode integral. |
| `hierarchy_violations` | Where the realised contributions per step invert the order of the weights. |
| `rows` | One row per term: the four columns of the panel and of the audit table. |
| `summary` | The episode record `metrics.py` writes. |

**How it works**

Accumulates every term over an episode, and reports:

- the dominant term;
- where the **realised** mean magnitudes invert the intended order. This may legitimately fire: a
  boundary excursion lasts seconds, a COLREGs encounter much longer. It catches a term running ten
  times off its share;
- one row per term (sum, range, flat), and an episode summary.

**Used by** `reward.RewardFunction.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/audit.py#L76"><code>static_dynamic_obstacles/src/reward/audit.py</code></a>, lines 76–159 (84 lines)</summary>

```python
class TermAudit:
    """Totals of every term over an episode, and the check on their order.

    `keep` limits the history of each term.
    """

    def __init__(self, cfg, *, keep: int = 100) -> None:
        self.cfg = cfg
        self.keep = int(keep)
        self.reset()

    def reset(self) -> None:
        self.stats: Dict[str, TermStats] = {}
        self.steps = 0
        self.episode_total = 0.0
        self.terminal_total = 0.0
        self.colregs_steps = 0
        self.engaged_steps = 0

    def record(self, breakdown) -> None:
        self.steps += 1
        self.episode_total += float(breakdown.total)
        self.terminal_total += float(breakdown.terminal)
        if breakdown.term.get("col", 0.0) < 0.0:
            self.colregs_steps += 1
        for name, raw in breakdown.term.items():
            stat = self.stats.setdefault(name, TermStats(name))
            stat.update(raw, breakdown.weighted.get(name, 0.0), self.keep)

    def episode_dominant(self) -> str:
        """The term with the largest absolute episode integral."""
        if not self.stats:
            return ""
        return max(self.stats, key=lambda n: abs(self.stats[n].total_weighted))

    def hierarchy_violations(self) -> List[str]:
        """Where the realised contributions per step invert the order of the weights.

        This can happen in a sound reward, because terms act for different times; a large factor
        points to a wrong coefficient.
        """
        order = ["bnd", "dom", "obs", "col", "pf", "prog", "smooth", "exist"]
        present = [n for n in order
                   if n in self.stats and self.stats[n].steps
                   and self.stats[n].mean_abs_weighted > HIERARCHY_FLOOR]
        problems = []
        for hi, lo in zip(present, present[1:]):
            a = self.stats[hi].mean_abs_weighted
            b = self.stats[lo].mean_abs_weighted
            if b > a:
                problems.append(f"{lo} ({b:.3f}) outweighs {hi} ({a:.3f})")
        return problems

    def rows(self) -> List[dict]:
        """One row per term: the four columns of the panel and of the audit table."""
        out = []
        for name in ("pf", "prog", "exist", "smooth", "obs", "bnd", "dom", "col"):
            stat = self.stats.get(name)
            if stat is None:
                out.append({"name": name, "sum": 0.0, "lo": 0.0, "hi": 0.0,
                            "flat": False, "steps": 0})
                continue
            out.append({
                "name": name,
                "sum": stat.total_weighted,
                "lo": 0.0 if stat.steps == 0 else stat.lo,
                "hi": 0.0 if stat.steps == 0 else stat.hi,
                "flat": stat.flat,
                "steps": stat.steps,
            })
        return out

    def summary(self) -> dict:
        """The episode record `metrics.py` writes."""
        return {
            "steps": self.steps,
            "episode_return": self.episode_total,
            "terminal": self.terminal_total,
            "dominant": self.episode_dominant(),
            "colregs_active_steps": self.colregs_steps,
            "hierarchy_violations": self.hierarchy_violations(),
            **{f"sum_{row['name']}": row["sum"] for row in self.rows()},
            **{f"flat_{row['name']}": row["flat"] for row in self.rows()},
        }
```

</details>

**The scale audit.** Each term's episode integral at a nominal success was predicted in advance:
progress +53.8, path −27, obstacles −26, existence −15, smoothness −1.5, and zero for the rest.
`check_against_prediction` flags a realised integral with the wrong sign, or outside a factor of 3
of its prediction.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reward/audit.py#L162"><code>static_dynamic_obstacles/src/reward/audit.py</code></a>, lines 162–200 (39 lines)</summary>

```python
# --- Table R7 --------------------------------------------------------------------------------
# Predicted totals of a successful episode without an encounter
PREDICTED_NOMINAL = {
    # Derived, not written down: `W_PROG * N_REF_PROG`, and `N_REF_PROG` moves
    # with `U_REF`.  It read +52.6 while `U_REF` was the 1.14 m/s log median and
    # reads +53.8 now that `U_REF` comes from the identified plant (1.116 m/s).
    "prog": round(cfg_mod.W_PROG * cfg_mod.N_REF_PROG, 1),
    "pf": -27.0,
    "obs": -26.0,
    "exist": -15.0,
    "smooth": -1.5,
    "bnd": 0.0,
    "dom": 0.0,
    "col": 0.0,
}

# Accepted factor between the realised and the predicted total
AUDIT_TOLERANCE = 3.0


def check_against_prediction(sums: Dict[str, float],
                             predicted: Dict[str, float] = None,
                             tolerance: float = AUDIT_TOLERANCE) -> List[str]:
    """Compare realised totals with the prediction; terms predicted to be zero are skipped."""
    predicted = PREDICTED_NOMINAL if predicted is None else predicted
    problems = []
    for name, required in predicted.items():
        if abs(required) < 1e-9:
            continue
        found = float(sums.get(name, 0.0))
        if found == 0.0 or (found > 0.0) != (required > 0.0):
            problems.append(f"{name}: {found:+.1f} against a predicted {required:+.1f} "
                            f"(sign or zero)")
            continue
        ratio = abs(found / required)
        if ratio > tolerance or ratio < 1.0 / tolerance:
            problems.append(f"{name}: {found:+.1f} is {ratio:.1f}x the predicted "
                            f"{required:+.1f}")
    return problems
```

</details>

<a id="audit.compliance_cost_ratio"></a>

### `compliance_cost_ratio()`

Cost of violating the rules over the cost of following them, for one encounter.

```python
compliance_cost_ratio(violation_return, compliance_cost) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `violation_return` | `float` | reward lost by breaking the rules in one encounter |
| `compliance_cost` | `float` | reward lost by following them |

**Returns** `float` – ratio; infinite when following the rules costs nothing

**How it works**

The cost of violating over one encounter divided by the cost of complying, predicted about 3.1. Below
about 1.5, the COLREGs weight is too low for compliance to be learned: violating would simply be
cheaper.

<sub>Source: [`static_dynamic_obstacles/src/reward/audit.py`](../asv-lidar/static_dynamic_obstacles/src/reward/audit.py#L203), lines 203–210</sub>

```python
def compliance_cost_ratio(violation_return: float, compliance_cost: float) -> float:
    """Cost of violating the rules over the cost of following them, for one encounter.

    Below about 1.5 the COLREGs weight is too low for compliance to be learned.
    """
    if abs(compliance_cost) < 1e-9:
        return float("inf")
    return abs(violation_return) / abs(compliance_cost)
```

---

## 9. Glossary

| Term | Meaning |
| --- | --- |
| Dense term | a reward paid every step, as opposed to a terminal payoff |
| Weight | the multiplier of a term; with terms in [−1, 0], its largest per-step contribution |
| Speed gate | the factor that makes the path reward depend on moving at the reference speed |
| Proximity gate ρ | how close the projected closest approach is; scales every COLREGs penalty |
| Engaged | the encounter is active; COLREGs terms apply only then |
| Compliant turn sense | the direction COLREGs requires (+1 starboard, −1 port, 0 hold) |
| Admissible | the compliant turn fits the channel up to the closest approach |
| Deficit $\Delta y_{req}$ | how much more separation the pass still needs |
| In extremis | the give-way vessel alone can no longer avoid collision (Rule 17(b)) |
| Truncation | ending an episode at the time limit without treating it as a failure |
| Ablation | switching a term off to measure its effect |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/reward/config.py`**

| Name | Purpose |
| --- | --- |
| [`RewardConfig.validate()`](#config.RewardConfig.validate) | Raise if the coefficients break the design of the reward. |

**`static_dynamic_obstacles/src/reward/terms.py`**

| Name | Purpose |
| --- | --- |
| [`class RewardState`](#terms.RewardState) | The own ship and the scene in one step, except what belongs to a single target. |
| [`_slowing_clears()`](#terms._slowing_clears) | Would slowing down let the target pass clear? (`R2_SLOWDOWN_TEST` chooses the test.) |
| [`effective_speed_reference()`](#terms.effective_speed_reference) | Speed reference of the path term and scale of the time cost, with the reason for each. |
| [`overspeed_gate()`](#terms.overspeed_gate) | 1 up to `u_ref * (1 + tol)`, then falling linearly to 0 over `u_ref * span`. |
| [`r_pf()`](#terms.r_pf) | Path-following term, from -1 (far from the path, off course or slow) to 0. |
| [`r_bnd()`](#terms.r_bnd) | Distance to the channel boundary, [-1, 0]: `-max(0, 1 - d_b / d_safe)^2`. |
| [`r_dom()`](#terms.r_dom) | Intrusion of a true target into the ship domain, [-1, 0]. |
| [`domain_intrusion()`](#terms.domain_intrusion) | Deepest intrusion into the ship domain over the true targets, in [0, 1]. |
| [`r_obs()`](#terms.r_obs) | Distance to static obstacles, [-1, 0]; zero beyond `d_cut`. |
| [`r_prog()`](#terms.r_prog) | Progress along the path, [-1, 1]: `clip(N_ref (s_t - s_{t-1}) / L_path, -1, 1)`. |
| [`r_exist()`](#terms.r_exist) | Time cost, always -1; its weight is zero while holding astern in a narrow channel. |
| [`r_smooth()`](#terms.r_smooth) | Smoothness term, from -1 (large change of the action) to 0. |
| [`smoothness_scale()`](#terms.smoothness_scale) | `sigma_t`: `sigma_enc` inside the free window after engagement, else 1. |
| [`v_port()`](#terms.v_port) | Turning the wrong way while giving way, [0, 1]. |
| [`v_bow()`](#terms.v_bow) | Crossing ahead of the target, [0, 1]: `rho sigma_bow(beta_CPA) clip(1 - DCPA / d_req, 0, 1)`. |
| [`v_side()`](#terms.v_side) | Passing on the wrong side, [0, 1]. |
| [`v_hold()`](#terms.v_hold) | Not holding course and speed while being overtaken (Rule 17(a)(i)). |
| [`v_r8()`](#terms.v_r8) | Late or insufficient action (Rule 8), [0, 1]. |
| [`r8_parts()`](#terms.r8_parts) | `v_r8` with its intermediate values, for the panel. |
| [`explain_colregs()`](#terms.explain_colregs) | In words, why each COLREGs term has its value (for the panel). |
| [`colregs_group()`](#terms.colregs_group) | The COLREGs terms combined into one value. |

**`static_dynamic_obstacles/src/reward/reward.py`**

| Name | Purpose |
| --- | --- |
| [`class RewardBreakdown`](#reward.RewardBreakdown) | One step's reward, decomposed. |
| [`RewardFunction.__call__()`](#reward.RewardFunction.__call__) | Compute the reward of one step. |
| [`RewardFunction._terminal()`](#reward.RewardFunction._terminal) | Reward at the end of an episode, equal for all kinds of collision. |

**`static_dynamic_obstacles/src/reward/audit.py`**

| Name | Purpose |
| --- | --- |
| [`class TermStats`](#audit.TermStats) | Running statistics for one term across an episode. |
| [`class TermAudit`](#audit.TermAudit) | Totals of every term over an episode, and the check on their order. |
| [`compliance_cost_ratio()`](#audit.compliance_cost_ratio) | Cost of violating the rules over the cost of following them, for one encounter. |
