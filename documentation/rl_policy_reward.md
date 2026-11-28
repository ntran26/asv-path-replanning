<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_reward.md; edit the template, not this file. -->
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

## Contents

1. The reward at a glance
2. Configuration and its checks (`config.py`)
3. The state the terms read (`RewardState`)
4. The speed reference and its two exceptions
5. Task and safety terms
6. COLREGs terms
7. The weighted sum (`reward.py`)
8. The audit (`audit.py`)
9. Glossary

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

<sub>`static_dynamic_obstacles/src/reward/config.py`, lines 20-120</sub>

```python
@dataclass(frozen=True)
class RewardConfig:
    """Weights, geometry and thresholds for one reward instance.

    Frozen, so an ablation is `replace(cfg, colregs_terms_enabled=False)` rather
    than a mutation that leaks between runs.
    """

    # --- weights (02a section 7) --------------------------------------------------
    w_pf: float = cfg.W_PF
    w_prog: float = cfg.W_PROG
    w_exist: float = cfg.W_EXIST
    w_smooth: float = cfg.W_SMOOTH
    w_obs: float = cfg.W_OBS
    w_bnd: float = cfg.W_BND
    w_dom: float = cfg.W_DOM
    w_col: float = cfg.W_COL

    # --- terminal ----------------------------------------------------------
    r_goal: float = cfg.R_GOAL
    r_collision: float = cfg.R_COLLISION
    r_timeout: float = cfg.R_TIMEOUT
    r_estop: float = cfg.R_ESTOP
    timeout_bootstrap: bool = True

    # --- path following ----------------------------------------------------
    gamma_e: float = cfg.PF_GAMMA_E
    w_e: float = cfg.PF_W_E
    omega_la: float = cfg.PF_OMEGA_LA
    u_ref: float = cfg.U_REF
    u_ref_slow_factor: float = cfg.U_REF_SLOW_FACTOR
    overspeed_tol: float = cfg.PF_OVERSPEED_TOL
    overspeed_span: float = cfg.PF_OVERSPEED_SPAN

    # --- safety geometry ---------------------------------------------------
    d_safe: float = cfg.D_SAFE
    c_wall: float = cfg.HEAD_ON_WALL_CLEARANCE
    d_oa: float = cfg.D_OA
    d_cut: float = cfg.D_CUT
    obs_swath_deg: float = cfg.OBS_SWATH_HALF_DEG
    breadth: float = cfg.BREADTH

    # --- ship domain (provisional; final from 05) --------------------------
    dom_fore: float = cfg.DOMAIN_FORE
    dom_aft: float = cfg.DOMAIN_AFT
    dom_abeam: float = cfg.DOMAIN_LATERAL

    # --- progress ----------------------------------------------------------
    n_ref_prog: float = cfg.N_REF_PROG

    # --- smoothness --------------------------------------------------------
    kappa_delta: float = cfg.KAPPA_DELTA
    kappa_n: float = cfg.KAPPA_N
    w_n: float = cfg.SMOOTH_W_N
    sigma_enc: float = cfg.SIGMA_ENC
    n_free: int = cfg.N_FREE_STEPS

    # --- encounter state machine -------------------------------------------
    t_engage: float = cfg.T_ENGAGE
    kappa_eng: float = cfg.KAPPA_ENG
    kappa_rel: float = cfg.KAPPA_REL
    n_clear: int = cfg.N_CLEAR_STEPS
    n_switch: int = cfg.N_SWITCH_STEPS

    # --- COLREGs sub-weights -----------------------------------------------
    w_port: float = cfg.V_PORT_W
    w_bow: float = cfg.V_BOW_W
    w_side: float = cfg.V_SIDE_W
    w_hold: float = cfg.V_HOLD_W
    w_r8: float = cfg.V_R8_W

    # --- COLREGs thresholds ------------------------------------------------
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

    # --- propulsion (03 section 6 -- reverse unverified) --------------------------
    reverse_available: bool = cfg.REVERSE_AVAILABLE
    u_min_reachable: float = cfg.U_MIN_REACHABLE

    # --- open-water fallback (`R-10`) --------------------------------------
    open_water_mode: bool = False
    w_ref_open_water: float = cfg.W_REF_OPEN_WATER

    # --- ablation switches (00 section 4.3) ---------------------------------------
    colregs_terms_enabled: bool = True
    encounter_feature_enabled: bool = True
    colregs_term_mask: Tuple[str, ...] = ("port", "bow", "side", "hold", "r8")
    dense_term_mask: Tuple[str, ...] = ("pf", "prog", "exist", "smooth",
                                        "obs", "bnd", "dom", "col")

    log_per_term: bool = True
```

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

<sub>`static_dynamic_obstacles/src/reward/config.py`, lines 141-215</sub>

```python
def validate(self) -> None:
    """02a section 9's assertions, plus 02b section 3.1's floor.  Raises, deliberately."""
    # 02b section 3.1.  The domain must not sit inside the sensor's blind zone:
    # `r_dom` is evaluated on ground truth per `R-1`, so a domain the
    # sensor cannot resolve would penalise the agent for intrusions it is
    # physically incapable of perceiving, and the term stops being a
    # shaping signal.
    if self.dom_abeam < cfg.DOMAIN_ABEAM_FLOOR:
        raise ValueError(
            f"d_abeam {self.dom_abeam:.3f} m is below the sensor-resolution "
            f"floor {cfg.DOMAIN_ABEAM_FLOOR:.3f} m "
            f"(= LIDAR_MIN_RANGE + B/2); r_dom would be unlearnable (02b section 3.1)")

    # 02a section 2.  Otherwise the geometry that *defines* a compliant
    # narrow-channel manoeuvre would itself trigger the boundary penalty --
    # the reward would punish the behaviour the paper exists to elicit.
    ceiling = self.c_wall - 0.5 * self.breadth
    if not self.d_safe < ceiling:
        raise ValueError(
            f"d_safe {self.d_safe:.3f} m must be below c_wall - B/2 = "
            f"{ceiling:.3f} m (02a section 2 invariant)")

    # The 02a section 7 hierarchy, as an assertion rather than as a table anyone
    # has to keep in their head.
    order = [("w_bnd", self.w_bnd), ("w_dom", self.w_dom),
             ("w_obs", self.w_obs), ("w_col", self.w_col),
             ("w_pf", self.w_pf), ("w_prog", self.w_prog),
             ("w_smooth", self.w_smooth), ("w_exist", self.w_exist)]
    for (n_hi, hi), (n_lo, lo) in zip(order, order[1:]):
        if not hi > lo:
            raise ValueError(f"coefficient ordering violated: {n_hi}={hi} "
                             f"must exceed {n_lo}={lo} (02a section 7)")

    # 02 section 5: a COLREGs-compliant collision must be worse than a maximally
    # non-compliant episode that avoids one.
    if not abs(self.r_collision) > self.w_col * self.max_encounter_steps:
        raise ValueError(
            f"|r_collision| {abs(self.r_collision)} must exceed "
            f"w_col * max_encounter_steps = "
            f"{self.w_col * self.max_encounter_steps} (02 section 5, `R-7`)")

    # A stop must cost something and must always beat a collision (A8).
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

    # Engagement must fire before the obligation does -- watch, then act.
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

---

## 3. The state the terms read (`RewardState`)

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 38-86</sub>

```python
@dataclass
class RewardState:
    """The own ship and the scene, as one step's worth of facts.

    Everything a term needs that is *not* about a specific target.  Assembled by
    the environment, which is the only object holding both the simulated truth
    and the map.
    """

    # --- own-ship motion (ground truth; the physical terms read it) --------
    u: float = 0.0                     # surge, m/s
    v: float = 0.0                     # sway, m/s
    r: float = 0.0                     # yaw rate, **rad/s**
    heading_deg: float = 0.0

    # --- perceived motion, for terms compared with a perceived latch (A25) ----
    # None keeps the physical value, for isolated reward callers and old tests.
    perceived_heading_deg: Optional[float] = None
    perceived_u: Optional[float] = None

    # --- path errors -------------------------------------------------------
    e_y: float = 0.0                   # cross-track error, m, +ve to starboard
    chi: float = 0.0                   # course error, rad
    chi_la: float = 0.0                # lookahead course error, rad
    w_local: float = cfg_mod.MAP_WIDTH  # local channel width, m
    r_path: float = 0.0                # yaw rate required to track the path, rad/s

    # --- progress ----------------------------------------------------------
    ds: float = 0.0                    # along-path advance this step, m
    l_path: float = 1.0                # total path length, m

    # --- clearances (ground truth, from the map and the true geometry) -----
    d_bnd: float = float("inf")        # hull to channel boundary, m
    d_clear: float = float("inf")      # hull to nearest static obstacle in swath, m
    # Deepest ship-domain intrusion over the **true** targets, as a fraction of
    # the domain radius at each one's bearing.  0 when clear, 1 at the centre.
    # Carried on the state rather than read off the contexts, because contexts
    # are perceived and this term is not (F29).
    dom_intrusion: float = 0.0

    # --- action ------------------------------------------------------------
    d_rudder: float = 0.0              # change in normalised rudder command
    d_throttle: float = 0.0            # change in normalised throttle command

    # --- bookkeeping -------------------------------------------------------
    step_index: int = 0
    open_water: bool = False
    # The emergency-stop latch holds this step (revision 8, A8).
    estop_active: bool = False
```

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

---

## 4. The speed reference and its two exceptions

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 92-95</sub>

```python
def _slowing_clears(ctx) -> bool:
    """R-2's and the Rule 8 credit's "does slowing clear" test (F70 switch)."""
    name = "stop_clears" if cfg_mod.R2_SLOWDOWN_TEST == "stop" else "slowdown_clears"
    return bool(getattr(ctx, name, True))
```

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 98-155</sub>

```python
def effective_speed_reference(state: RewardState, contexts, cfg) -> dict:
    """`U_ref_eff` and the existence-cost scale, with the reason for each.

    Two carve-outs, and both exist because the default terms make the compliant
    action unaffordable rather than merely costly:

    * **`R-2`** -- a give-way obligation whose compliant alteration is
      inadmissible discharges under Rule 8(e) by slackening speed.  The path
      term's speed gate would charge full penalty for exactly that action, so
      8(e) would be structurally unlearnable.  `U_ref_eff` drops to
      `0.4 * U_ref` and the legal slowdown costs nothing.
    * **`R-5`** -- narrow-channel overtaking where the port pass does not fit.
      `02 section 3.2` fixes the fallback as "hold astern at reduced speed", which
      under the default terms earns no progress, full path penalty and an
      accruing existence cost, then times out.  Matching the target's speed
      satisfies the gate and the existence cost is suspended, because holding
      station is not wandering.

    Without `R-5` the narrow overtaking case is not a test of COLREGs reasoning
    but a test of whether the agent tolerates an unwinnable reward -- and it
    would resolve it by overtaking anyway.  This is the one place the existence
    cost is suspended, and the suspension is gated on a *geometric* predicate
    rather than on CRI, which keeps it consistent with `R-6` and avoids the
    degenerate-policy risk 02 section 4.4 warns about.
    """
    result = {"u_ref_eff": float(cfg.u_ref), "w_exist_scale": 1.0,
              "reason": "nominal", "rule": ""}

    # The stop latch outranks both carve-outs: while it holds, the vessel is
    # stopping because the safety layer or an operator said so, and `r_pf` must
    # not charge the policy's speed gate for it.  `r_pf` reads the flag itself;
    # this only reports why.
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
        # A18: the slowdown is the paid 8(e) answer only if slowing can clear.
        # Against a reciprocal head-on it cannot, and paying for it taught the
        # agent to stop in the target's path; there the lateral room is the answer.
        if (ctx.engaged and ctx.gives_way and not ctx.turn_admissible
                and _slowing_clears(ctx)):
            result = {"u_ref_eff": float(cfg.u_ref) * float(cfg.u_ref_slow_factor),
                      "w_exist_scale": 1.0,
                      "reason": "8(e) slowdown, alteration inadmissible",
                      "rule": "R-2"}
            break
    return result
```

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

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 158-167</sub>

```python
def overspeed_gate(u: float, u_ref: float, cfg) -> float:
    """`[0, 1]`: 1 up to `u_ref * (1 + tol)`, then linear to 0 over `u_ref * span`.

    F50.  Called with the **nominal** `u_ref`: the carve-outs lower `U_ref_eff`
    so that slowing is free, and gating against it would make cruising costly.
    """
    tol = float(getattr(cfg, "overspeed_tol", float("inf")))
    span = max(float(getattr(cfg, "overspeed_span", 1.0)), 1e-6)
    excess = (float(u) - float(u_ref) * (1.0 + tol)) / (float(u_ref) * span)
    return float(np.clip(1.0 - excess, 0.0, 1.0))
```

The speed gate also falls for **speeding**: 1 up to 1.2 × $U_{ref}$, then linearly to 0 at
1.7 × $U_{ref}$. It always uses the nominal $U_{ref}$, so the exceptions above make slowing free
without making cruising costly.

---

## 5. Task and safety terms

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 173-214</sub>

```python
def r_pf(state: RewardState, contexts, cfg, u_ref_eff: float = None) -> float:
    """Unified path following, `[-1, 0]` (02a section 5.1).

    ```
    e~_y = e_y / (W_local/2)
    chi~* = omega_LA*chi~_LA + (1 - omega_LA)*chi~
    q_t  = w_e*exp(-gamma_e * e~_y^2) + (1 - w_e)*(1 + cos chi~*)/2
    g_u  = clip(max(u,0)/U_ref_eff, 0, 1)
    r_pf = -(1 - g_u * q_t)
    ```

    **Width normalisation is load-bearing**, and it is the term's whole reason
    for existing in this form.  Paper 2 used `exp(-0.05*|e_y|)`, inherited from
    a 60 x 150 m map; over a 10 m channel that varies by under 10% of its own
    value -- a constant offset wearing a shaping term's costume.  Normalising by
    the local half-width fixes that *and* holds the term's range constant across
    the Study 1 sweep, so the path-following gradient does not change with
    corridor width and confound the study.

    **Penalty form, so the speed gate pushes the right way**: stopping gives
    `g_u = 0` and therefore maximum penalty, rather than a stationary vessel
    collecting a perfect path score for sitting exactly on the line.
    """
    if u_ref_eff is None:
        u_ref_eff = effective_speed_reference(state, contexts, cfg)["u_ref_eff"]

    width = float(cfg.w_ref_open_water) if state.open_water else float(state.w_local)
    half = max(0.5 * width, 1e-6)
    e_tilde = float(np.clip(state.e_y / half, -1.0, 1.0))

    chi_star = cfg.omega_la * state.chi_la + (1.0 - cfg.omega_la) * state.chi
    q = (cfg.w_e * math.exp(-cfg.gamma_e * e_tilde * e_tilde)
         + (1.0 - cfg.w_e) * 0.5 * (1.0 + math.cos(chi_star)))

    # Suspended while the emergency-stop latch holds (A8): the vessel is at
    # rest because it was stopped, and the path term then judges geometry only.
    if getattr(state, "estop_active", False):
        g_u = 1.0
    else:
        g_u = float(np.clip(max(state.u, 0.0) / max(u_ref_eff, 1e-6), 0.0, 1.0))
        g_u *= overspeed_gate(state.u, cfg.u_ref, cfg)
    return float(np.clip(-(1.0 - g_u * q), -1.0, 0.0))
```

**Path following**, in [−1, 0]:

$$\tilde e_y = \operatorname{clip}\!\left(\frac{e_y}{W_{local}/2}, -1, 1\right),\qquad \tilde\chi^* = \omega_{LA}\chi_{LA} + (1 - \omega_{LA})\chi$$

$$q_t = w_e\,e^{-\gamma_e\tilde e_y^2} + (1 - w_e)\,\frac{1 + \cos\tilde\chi^*}{2},\qquad g_u = \operatorname{clip}\!\left(\frac{u}{U_{ref,eff}}, 0, 1\right)\times\text{overspeed gate}$$

$$r_{pf} = -(1 - g_u\,q_t)$$

- $q_t$ is the path quality: 1 when on the path and pointing along it.
- $g_u$ is the speed gate. Stopping makes $g_u = 0$ and therefore the full penalty, so a stationary
  vessel cannot collect a perfect path score.
- The cross-track error is divided by the **local half-width**, so the term's gradient is the same
  in every channel width.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 217-234</sub>

```python
def r_bnd(state: RewardState, contexts, cfg) -> float:
    """Channel boundary, `[-1, 0]` (02a section 5.2).

    `r_bnd = -[max(0, 1 - d_b/d_safe)]^2`, with `d_b` the hull-to-boundary
    distance from the map -- ground truth, per `R-1`, because running aground is
    a physical fact and not a matter of what the sensor saw.

    The boundary stays a **hard constraint** per `02 section 4.4`: `w_bnd` is the
    largest dense weight, above the COLREGs group, so slackening speed always
    dominates violating the boundary.  `R-10` zeroes the term in open water,
    where there is no boundary to violate.
    """
    if state.open_water:
        return 0.0
    if not np.isfinite(state.d_bnd):
        return 0.0
    excess = max(0.0, 1.0 - float(state.d_bnd) / max(float(cfg.d_safe), 1e-9))
    return float(np.clip(-(excess ** 2), -1.0, 0.0))
```

**Boundary**, in [−1, 0]: $r_{bnd} = -\bigl[\max(0,\ 1 - d_b/d_{safe})\bigr]^2$, with $d_b$ the true
hull-to-boundary distance and $d_{safe}$ = 0.35 m. It is zero in open water. It carries the
largest weight, so slowing always beats touching the boundary.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 237-262</sub>

```python
def r_dom(state: RewardState, contexts, cfg) -> float:
    """Target ship-domain intrusion, `[-1, 0]` (02a section 5.3).

    `r_dom = -[max(0, 1 - d_TS/d_dom(beta_TS))]^2`, evaluated on **ground
    truth** and with the asymmetric domain taken at the target's actual bearing.

    **Addition beyond the doc's eleven terms, and not optional.**  `00 section 4.2`
    reports ship-domain intrusion rate and depth, but nothing in the six carried
    terms or the five COLREGs terms supplies a dense signal for target
    proximity: the only feedback would be the terminal collision penalty.  A
    reported metric with no corresponding reward signal is precisely the pattern
    that produced Paper 2's concessions.

    Reads `state.dom_intrusion`, which the environment computes over its **true**
    targets.  See `domain_intrusion` below for why that is not a detail.

    **Measured centre-to-centre, not hull-to-hull as section 5.3's wording says.**  The
    same document defines `d_req = 2*d_abeam` as the centre separation of two
    vessels passing abeam, and `kappa_eng * d_req` gates engagement against
    `cpa()`, which is centre-to-centre throughout.  Reading `d_dom` as a
    standoff from the hull in this one term would put the domain on a different
    datum from `d_req`, `rho_t` and the observation's `distance_to_domain`, and
    the four would disagree about what a compliant pass is.  One datum, and it
    is the one the rest of the specification already uses.
    """
    return float(np.clip(-(float(state.dom_intrusion) ** 2), -1.0, 0.0))
```

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 265-283</sub>

```python
def domain_intrusion(p_os, heading_os_deg: float, true_targets, cfg) -> float:
    """Deepest ship-domain intrusion over the true targets, in `[0, 1]`.

    **Computed from the simulated truth, never from the tracks** (`R-1`, and
    F29).  Routing it through the tracked contexts made an unperceived target
    inside the domain free, which is the opposite of what `R-1` says and would
    have made the single most safety-relevant dense term degrade *with*
    perception under Study 2.
    """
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

**Ship domain**, in [−1, 0]: $r_{dom} = -\bigl[\max(0,\ 1 - d_{TS}/d_{dom}(\beta))\bigr]^2$, the deepest
intrusion over the **true** targets. $d_{dom}(\beta)$ is the domain radius at the target's bearing.
It is computed from simulated truth, never from tracks: a target the sensor missed must not be free
to be close.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 286-313</sub>

```python
def r_obs(state: RewardState, contexts, cfg) -> float:
    """Static obstacle proximity, `[-1, 0]` (02a section 5.4).

    A **shifted** exponential: exponential in shape as the source spec asks, but
    exactly zero beyond a cut-off rather than carrying a constant background.

    ```
    eps_cut = exp(-d_cut/d_oa)
    r_obs   = -clip( (exp(-d_clear/d_oa) - eps_cut) / (1 - eps_cut), 0, 1 )
    ```

    The unshifted form was rejected on arithmetic: at `d_oa = 0.8 m` it reads
    -0.08 at 2 m, integrating to about -53 over 300 steps at `w_obs = 2.2` --
    larger than the path term, constant, and carrying no gradient.  That is
    Paper 2's failure mode running in the opposite direction, and the `range(ep)`
    column of the audit exists to catch exactly it.

    `d_clear` is the minimum hull-to-hull clearance over static obstacles
    **within +/-135 deg**, matching the `c_t` swath, so the agent is never
    charged for proximity it cannot observe and an obstacle passed astern
    generates no signal against an action space with no reverse.
    """
    d = float(state.d_clear)
    if not np.isfinite(d):
        return 0.0
    eps_cut = math.exp(-float(cfg.d_cut) / max(float(cfg.d_oa), 1e-9))
    raw = (math.exp(-max(d, 0.0) / max(float(cfg.d_oa), 1e-9)) - eps_cut) / (1.0 - eps_cut)
    return float(np.clip(-raw, -1.0, 0.0))
```

**Static obstacles**, in [−1, 0], a shifted exponential that is exactly zero beyond 2 m:

$$\varepsilon = e^{-d_{cut}/d_{oa}},\qquad r_{obs} = -\operatorname{clip}\!\left(\frac{e^{-d/d_{oa}} - \varepsilon}{1 - \varepsilon},\ 0,\ 1\right)$$

with d the true hull-to-hull clearance to the nearest obstacle within ±135° of the bow. An unshifted
exponential would leave a constant background penalty with no gradient.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 316-344</sub>

```python
def r_prog(state: RewardState, contexts, cfg) -> float:
    """Progress along the path, `[-1, +1]` (02a section 5.5, 02b C3).

    ```
    r_prog = clip( N_ref * (s_t - s_{t-1}) / L_path, -1, +1 )
    ```

    `s` is **along-path arclength**, not distance-to-goal, which would penalise
    the outside of a bend -- the agent would be charged for taking the geometry
    the channel actually has.

    **`R-9`: this is why no progress carve-out is needed.**  `Sum r_prog`
    telescopes to `N_ref`, a constant fixed by nothing but the path, so slowing
    down costs **zero** progress reward provided the agent still finishes.  The
    only cost of a legal 8(e) slowdown is the extra steps' path penalty and
    existence cost -- about 4 points for a 3-second reduction, against roughly
    90 for the violation avoided.  That is strictly better than the gated
    carve-out `02 section 4.4` asks for, because it removes the tension without
    introducing the creep exploit the same section warns about, and it needs no
    CRI threshold, so it stays consistent with `R-6` too.

    The clip makes the telescoping exact only for `u <= U_ref`, which is the
    normal regime, and has the useful side effect that speeding gains nothing.
    See `constants.py` section 13.4 (F22) for why `N_ref` must be *derived* from
    `U_REF` rather than written down: at a fixed 250 the clip would bind below
    cruise, and slowing down would start to *increase* the integral.
    """
    l_path = max(float(state.l_path), 1e-6)
    return float(np.clip(cfg.n_ref_prog * float(state.ds) / l_path, -1.0, 1.0))
```

**Progress**, in [−1, +1]: $r_{prog} = \operatorname{clip}(N_{ref}\,\Delta s / L_{path},\ -1,\ 1)$, with Δs
the advance in arc length. Summed over a whole path it gives exactly $N_{ref}$, whatever the speed, as
long as the clip does not bind. Slowing therefore costs no progress reward, and speeding (which the
clip limits) gains none.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 347-354</sub>

```python
def r_exist(state: RewardState, contexts, cfg) -> float:
    """Existence cost, constant `-1` (02a section 5.7).

    Scaled to zero by `R-5` while holding astern in a narrow overtaking, which
    is handled by the weight rather than here so that the term keeps its
    declared range and the ablation mask stays a mask.
    """
    return -1.0
```

**Existence**: −1 per step. It makes finishing sooner better.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 357-379</sub>

```python
def r_smooth(state: RewardState, contexts, cfg) -> float:
    """Action smoothness, `[-1, 0]` (02a section 5.6).

    ```
    r_smooth = -sigma_t * clip( (Da_d/kappa_d)^2 + w_n*(Da_n/kappa_n)^2, 0, 1 )
    ```

    `kappa_delta` is the actuator's per-step rate limit in normalised units, so
    the term saturates at exactly the physical limit and self-calibrates when 05
    delivers the actuator model.  If `Dact` never approaches the limit in a
    render frame, the term is inert and the panel says so.

    **`sigma_t` resolves the Rule 8 tension** (`02 section 4.3`).  Rule 8(b) wants one
    large alteration and forbids a succession of small ones; a plain smoothness
    penalty suppresses both.  The first `N_free` steps after engagement are
    charged at `sigma_enc`, so the committed alteration is affordable, and
    everything after is charged at full rate, so dithering is not.  Directly
    testable -- first-action magnitude is already a reported metric.
    """
    quad = ((float(state.d_rudder) / max(float(cfg.kappa_delta), 1e-9)) ** 2
            + float(cfg.w_n) * (float(state.d_throttle) / max(float(cfg.kappa_n), 1e-9)) ** 2)
    return float(np.clip(-smoothness_scale(state, contexts, cfg) * np.clip(quad, 0.0, 1.0),
                         -1.0, 0.0))
```

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 382-390</sub>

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

**Smoothness**, in [−1, 0]:

$$r_{smooth} = -\sigma_t\,\operatorname{clip}\!\left(\left(\frac{\Delta a_\delta}{\kappa_\delta}\right)^2 + w_n\left(\frac{\Delta a_n}{\kappa_n}\right)^2,\ 0,\ 1\right)$$

$\kappa_\delta$ = 0.25 is the rudder's physical rate limit per step. $\sigma_t$ is 0.25 for the first
2 s after an encounter engages and 1 otherwise. Rule 8(b) asks for one large alteration rather than
many small ones: the decisive first alteration is affordable, and later dithering is not.

---

## 6. COLREGs terms

Each sub-term is in [0, 1] (`v_hold` up to 3), is non-zero only while its encounter is **engaged**,
and is multiplied by the proximity gate ρ (closeness of the projected closest approach).

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 396-456</sub>

```python
def v_port(state: RewardState, ctx, cfg) -> float:
    """Turning the wrong way while give-way, `[0, 1]` (02a section 6.2).

    ```
    r_err  = r - r_path
    v_port = rho_t * clip( (max(0, -s_c*r_err) - r_dead) / r_ref, 0, 1 )
    ```

    `s_c` is the compliant turn sense: `+1` for head-on and a crossing from
    starboard, `-1` for overtaking and a crossing from port (A17).  Two things this shape fixes, both of them traps the documents
    name explicitly:

    1. **`02 section 4.2`'s implementation trap.**  Overtaking *requires* a port turn.
       With `s_c = -1` the same expression penalises a *starboard* turn during
       an overtake, so there is no global "port is bad" constant to miscode.
    2. **The bend problem, and the withdrawal of `R-3`.**  Following a channel
       that bends to port requires a port turn that is path-following, not
       evasion.  Subtracting `r_path` measures only the *excess* yaw rate, so a
       compliant bend costs nothing -- which removes the unwinnable state `R-3`
       was patching.  `R-3` is now actively wrong: `02 section 4.4` resolves the
       boundary conflict to *slacken speed*, so suppressing the penalty near the
       wall would license a port turn instead.

    **A27 (F81): and the wrong-way heading held since engagement**, at full
    severity `dpsi_min` past a 5 deg deadband; the larger of the two forms is
    charged.

    `r_dead` is subtracted rather than used as a gate, so the term is continuous
    where it starts.  It fires on **yaw rate crossing `r_dead`, not on rudder
    reversal** -- locked principle 5, and the exact bug that principle exists to
    prevent, since a rudder movement that never develops into a turn is not an
    alteration of course.
    """
    if not (ctx.engaged and ctx.gives_way):
        return 0.0
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return 0.0
    wrong_way = max(0.0, -s_c * (float(state.r) - float(ctx.r_path)))
    severity = (wrong_way - float(cfg.r_dead)) / max(float(cfg.r_ref), 1e-9)
    # A27 option 1 (F81): the yaw-rate form charges only the seconds of turning,
    # so a wrong-way heading, once held, cost exactly what doing nothing cost
    # (F78) -- and in port crossings that is what run 6 and run 7 learned.  The
    # heading form charges the displacement held the wrong way since engagement,
    # the mirror of the compliant displacement `v_r8` credits.  Read on the same
    # perceived heading the latch recorded; ENGAGED only, so returning to the
    # path after the target has passed (CLEARING) is never charged.
    heading = (state.heading_deg if state.perceived_heading_deg is None
               else state.perceived_heading_deg)
    held = max(0.0, -s_c * _wrap180(float(heading) - float(ctx.psi_engage)))
    held_severity = ((held - float(cfg.v_port_heading_dead_deg))
                     / max(float(cfg.dpsi_min_deg), 1e-9))
    # F91: where the compliant alteration does not fit, the priced answer is the
    # 8(e) slowdown (R-2), and the only lateral room is on the other side.
    if cfg_mod.V_PORT_HEADING_NEEDS_ADMISSIBLE and not ctx.turn_admissible:
        held_severity = 0.0
    # F88: weighted by the peak risk since engagement -- the wrong-way swerve
    # opens DCPA, and the current `rho` would discount the swerve's own penalty.
    weight = (max(float(ctx.rho), float(getattr(ctx, "rho_latched", ctx.rho)))
              if cfg_mod.V_PORT_LATCHED_RHO else float(ctx.rho))
    return weight * float(np.clip(max(severity, held_severity), 0.0, 1.0))
```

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

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 459-475</sub>

```python
def v_bow(state: RewardState, ctx, cfg) -> float:
    """Crossing ahead of the target, `[0, 1]` (02a section 6.3).

    ```
    v_bow = rho_t * sigma_bow(beta_CPA) * clip(1 - DCPA/d_req, 0, 1)
    ```

    Evaluated at the constant-velocity projected CPA, consistently with
    DCPA/TCPA, and smooth in `beta_CPA` so there is no discontinuity at the
    beam.  For overtaking it catches cutting back across the bow after the pass
    -- the characteristic overtaking violation, and more likely here given the
    locked port-side pass followed by a required return to the starboard side.
    """
    if not (ctx.engaged and ctx.cls in (ctxmod.enc.CROSSING, ctxmod.enc.OVERTAKING)):
        return 0.0
    closeness = float(np.clip(1.0 - float(ctx.dcpa) / max(cfg.d_req, 1e-9), 0.0, 1.0))
    return float(ctx.rho) * geo.sigma_bow(ctx.beta_cpa, cfg.beta_bow_deg) * closeness
```

**Crossing ahead of the target** (crossing and overtaking):

$$v_{bow} = \rho\,\sigma_{bow}(\beta_{CPA})\,\operatorname{clip}(1 - DCPA/d_{req},\ 0,\ 1)$$

$\sigma_{bow}$ is the smooth bow-arc severity of `colregs/geometry.py`, evaluated at the projected
closest approach.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 478-514</sub>

```python
def v_side(state: RewardState, ctx, cfg) -> float:
    """Wrong-side passing, `[0, 1]` (02a section 6.4).

    **The sign is class-dependent, and the two cases are opposite.**  This is
    the `02 section 4.2` trap in its sharpest form:

    ```
    head-on:     required TS to port      ->  clip( +y_rel_CPA / d_req, 0, 1 )
    overtaking:  required TS to starboard ->  clip( -y_rel_CPA / d_req, 0, 1 )
    ```

    Head-on: port-to-port means the target ends on the own ship's port side, so
    `y_rel_CPA < 0` is correct and a positive value is the violation.
    Overtaking: passing to port **of the target** puts the own ship on the
    target's port side, which puts the target on the own ship's **starboard**,
    so `y_rel_CPA > 0` is correct and a negative value is the violation.
    Opposite signs, same geometry family -- which is why one test asserts both.

    Not applied to crossing: there the requirement is "pass astern", which
    `v_bow` already covers, and a side term would double-count it.

    Overtaking additionally requires `A_port`.  Where the port pass does not
    fit, the correct behaviour is to hold astern (`R-5`), and penalising the
    side of a pass that is not being attempted would charge the agent for
    complying.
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

**Passing on the wrong side**, with opposite signs for the two classes:

- **head-on:** the target must pass to port, so a target to starboard at the closest approach
  ($y_{rel,CPA} > 0$) is the violation, scored as $\operatorname{clip}(+y/d_{req}, 0, 1)$;
- **overtaking:** the own ship passes to port of the target, so the target ends up to starboard and
  $y < 0$ is the violation, scored as $\operatorname{clip}(-y/d_{req}, 0, 1)$. It applies only when
  the port pass fits.

Crossing is covered by `v_bow` (pass astern).

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 517-558</sub>

```python
def v_hold(state: RewardState, ctx, cfg) -> float:
    """Failing to hold course and speed while being overtaken, `[0, 1]` (17(a)(i)),
    or `[0, V_HOLD_CAP]` with A29's growing speed part (F85).

    ```
    v_hold = rho_t * clip( ((r - r_path)/r_hold)^2 + ((u - u_engage)/Du_hold)^2, 0, 1 )
    ```

    A penalty on deviation rather than a reward for holding, so the whole group
    stays a penalty group and the section 7 hierarchy is uniform.  A positive hold
    reward would also duplicate `r_pf`, which already rewards a steady course,
    and would risk paying the agent to hold course into a collision.

    **Path-relative yaw here too.**  `02 section 3.2` adds "keep starboard" to the
    being-overtaken row; an absolute-yaw formulation would penalise the
    corrective alteration needed to regain the starboard side, and `r - r_path`
    does not.

    **`R-4` -- the `in_extremis` suppression touches locked decision S5.**  Rule
    17(b) requires the stand-on vessel to act when collision cannot be avoided by
    the give-way vessel alone.  That is a different provision from 17(a)(ii),
    which S5 puts out of scope.  Suppression does not *reward* the release; it
    stops punishing it, and leaves the collision and domain penalties to
    dominate.  Without it the reward would contain a literal instruction to hold
    course into a collision.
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
    # A29 (F85): past `du_hold` the speed part keeps rising, to `v_hold_cap`.
    # Saturating at 0.10 m/s made every further metre per second of fleeing an
    # overtaker free (F83).  Read at call time, so run 9 is scored as trained.
    if cfg_mod.V_HOLD_GROWS:
        excess = (abs(du) - float(cfg.du_hold)) / max(float(cfg.v_hold_excess_span), 1e-9)
        value += float(np.clip(excess, 0.0, float(cfg.v_hold_cap) - 1.0))
    return float(ctx.rho) * value
```

**Not holding course and speed while being overtaken** (Rule 17(a)(i)):

$$v_{hold} = \rho\left[\operatorname{clip}\!\left(\left(\frac{r - r_{path}}{r_{hold}}\right)^2 + \left(\frac{u - u_{engage}}{\Delta u_{hold}}\right)^2,\ 0,\ 1\right) + \operatorname{clip}\!\left(\frac{|\Delta u| - \Delta u_{hold}}{0.10},\ 0,\ 2\right)\right]$$

- The second part keeps growing beyond the speed tolerance (up to 3 × full severity), so fleeing an
  overtaker is not free.
- It is **suppressed in extremis** (Rule 17(b)): when the give-way vessel alone can no longer avoid
  collision, the reward must not tell the stand-on vessel to hold course into it.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 561-594</sub>

```python
def v_r8(state: RewardState, ctx, cfg) -> float:
    """Rule 8: late or insufficient action, deficit-based, `[0, 1]` (02a section 6.6).

    ```
    A_req   = clip(Dy_req / d_req, 0, 1)                  # 0 when nothing is owed
    Dpsi_c  = max(0, s_c * (psi_t - psi_engage))          # compliant-sense heading change
    Du_red  = max(0, u_engage - u_t)
    A_t     = (Dpsi_c/Dpsi_min if turn_admissible else 0) + Du_red/Du_min
    urgency = clip(1 - TCPA/T_act, 0, 1)
    v_r8    = urgency * clip(A_req - A_t, 0, 1)
    ```

    **Reformulated in Revision 2, and it is the single most consequential change
    in that revision.**  `02 section 3.2` now states that Rule 9(a) compliance can
    satisfy Rule 14 without any alteration at all.  A term penalising inaction
    whenever engaged would punish the agent for correctly holding course.

    It reads directly off the geometry:

    * Target properly placed, `DCPA >= d_req` -> `Dy_req = 0` -> `A_req = 0` ->
      **`v_r8 = 0`**.  Channel-keeping satisfies Rule 14, exactly as the
      precedence table requires.
    * Target displaced -> `A_req` scales with the deficit, so the obligation is
      proportionate rather than a fixed 20 degrees.
    * Alteration inadmissible -> `A_t` counts the speed reduction only, so Rule
      8(e) discharges the obligation.  That is `02 section 4.4`'s decision expressed as
      reward structure rather than as a special case.
    * Counts **only compliant directions**, so a large wrong-way alteration
      discharges nothing.

    Time-to-first-action and first-action-magnitude fall out of `A_t` and are
    logged from it rather than recomputed.
    """
    return r8_parts(state, ctx, cfg)["value"]
```

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 597-634</sub>

```python
def r8_parts(state: RewardState, ctx, cfg) -> dict:
    """`v_r8` and every intermediate, so the panel and the term cannot disagree.

    `A_req` is the health check on the deficit reformulation: **if `A_req` reads
    1.00 in every head-on episode, the spawn-DCPA gap (02a section 11.1) is back** and
    the agent is being trained on "always alter" rather than "when to alter".
    That is invisible in the term's value alone, which is why the parts are
    exported rather than recomputed for display.
    """
    parts = {"a_req": float(ctx.a_req), "dpsi_c": 0.0, "du_red": 0.0,
             "a_t": 0.0, "urgency": 0.0, "value": 0.0}
    if not (ctx.engaged and ctx.gives_way):
        return parts
    s_c = int(ctx.compliant_turn_sense)
    if s_c == 0:
        return parts

    # A25: `psi_engage` and `u_engage` were latched from the perceived state, so
    # the change since engagement is measured in the same frame the policy sees.
    perceived_heading = (state.heading_deg if state.perceived_heading_deg is None
                         else state.perceived_heading_deg)
    perceived_u = state.u if state.perceived_u is None else state.perceived_u
    dpsi = _wrap180(float(perceived_heading) - float(ctx.psi_engage))
    parts["dpsi_c"] = max(0.0, s_c * dpsi)
    parts["du_red"] = max(0.0, float(ctx.u_engage) - float(perceived_u))

    a_t = parts["du_red"] / max(float(cfg.du_min), 1e-9)
    # A18: when a slowdown cannot clear, the alteration is credited even though
    # it does not reach the domain separation -- it is the only means that helps.
    # F68: the agent's own slowdown (a coast), not the supervisor's stop.
    if ctx.turn_admissible or not _slowing_clears(ctx):
        a_t += parts["dpsi_c"] / max(float(cfg.dpsi_min_deg), 1e-9)
    parts["a_t"] = a_t

    parts["urgency"] = float(np.clip(
        1.0 - float(ctx.tcpa) / max(float(cfg.t_act), 1e-9), 0.0, 1.0))
    parts["value"] = parts["urgency"] * float(np.clip(parts["a_req"] - a_t, 0.0, 1.0))
    return parts
```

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

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 637-707</sub>

```python
def explain_colregs(state: RewardState, ctx, cfg) -> Dict[str, str]:
    """Why each sub-term holds the value it holds (RENDER_PANEL_SPEC section 1).

    When `v_side` reads 0.000 the number alone cannot show whether that is
    correct -- wrong class for this term -- or a bug: gate stuck, `rho_t`
    collapsed, class never latched.  This is the difference between a panel to
    glance at and a panel to debug with, and it costs one string per term.

    Every string is a statement about the context.  Nothing here re-evaluates a
    term, so the reason and the value cannot drift apart.
    """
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

A human-readable reason for each sub-term's value at this step (for the render panel), written from
the context alone, so the reason and the value cannot disagree.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 721-758</sub>

```python
def colregs_group(state: RewardState, contexts, cfg) -> dict:
    """The weighted, clipped COLREGs group and its parts (02a section 6.7).

    ```
    v_col = clip(0.55*v_port + 0.55*v_bow + 0.40*v_side + 0.45*v_hold + 0.50*v_r8, 0, 1)
    r_col = -v_col
    ```

    **Clipped to unit range before the group weight.**  No combination of
    violations can exceed `w_COL` in one step, so the group cannot silently
    outrank the safety terms the way Paper 2's path term outranked its avoidance
    term.  Pre-clip maxima are 1.45 head-on, 1.60 crossing, 1.50 overtaking and
    0.45 being overtaken: two concurrent severe violations saturate, one does not.

    With one target the outer aggregation is a no-op.  At `N_MAX_TARGETS > 1`
    the *worst* target governs rather than the sum, so meeting two vessels
    cannot exceed the penalty for meeting one badly -- the group weight has to
    stay the maximum per-step contribution or the section 7 hierarchy stops being a
    property of the table.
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

**The COLREGs group:**

$$v_{col} = \operatorname{clip}(0.55\,v_{port} + 0.55\,v_{bow} + 0.40\,v_{side} + 0.45\,v_{hold} + 0.50\,v_{r8},\ 0,\ 1),\qquad r_{col} = -v_{col}$$

It is clipped to 1 **before** the group weight, so no combination of violations can exceed $w_{col}$ in
one step and the group can never outrank the safety terms. With several targets, the worst target
counts, not the sum. A mask can switch individual sub-terms off.

<sub>`static_dynamic_obstacles/src/reward/terms.py`, lines 761-808</sub>

```python
def r_col(state: RewardState, contexts, cfg) -> float:
    """The COLREGs group as a penalty in `[-1, 0]`."""
    return -colregs_group(state, contexts, cfg)["v_col"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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

# Declared range per term, asserted by 02a section 10.4 test 1.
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
    """Relative bearing to use for the domain radius.

    `alpha` is the perceived bearing; the domain is evaluated on ground truth.
    At the ranges where `r_dom` is non-zero the two differ by far less than the
    domain's own asymmetry, so the perceived bearing is used rather than
    carrying a second bearing through the context for a sub-degree correction.
    """
    return float(ctx.alpha)


def _wrap180(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0
```

The dense-term table, each term's declared range (checked by a test), and small helpers.

---

## 7. The weighted sum (`reward.py`)

<sub>`static_dynamic_obstacles/src/reward/reward.py`, lines 27-65</sub>

```python
@dataclass
class RewardBreakdown:
    """One step's reward, decomposed.  Every panel field is a read of this."""

    total: float = 0.0
    dense: float = 0.0
    terminal: float = 0.0
    intervention: float = 0.0          # one-shot emergency-stop cost (A8)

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
        """Flatten to the `02a section 10.3` logging keys."""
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

One step's reward, decomposed:

- the total, dense, terminal and intervention parts;
- every term before and after weighting;
- the COLREGs sub-terms and their pre-clip sum;
- the speed reference with its rule and reason;
- the smoothness scale;
- the dominant term.

`as_info` flattens it into the logging keys.

<sub>`static_dynamic_obstacles/src/reward/reward.py`, lines 86-148</sub>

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
    # `R-5` suspends the existence cost while holding astern, through the
    # weight rather than the term, so `r_exist` keeps its declared range and
    # the ablation mask stays a mask.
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

1. The speed reference and the COLREGs group are computed.
2. Each dense term is computed. R-5 suspends the existence cost through its **weight**, so the term
   keeps its declared range.
3. Terms outside the active mask are zeroed (ablation).
4. Dense sum + terminal + intervention: −20 on the step a stop begins, unless that step is also a
   collision, which already carries the larger penalty.
5. The breakdown is recorded in the audit.

<sub>`static_dynamic_obstacles/src/reward/reward.py`, lines 151-170</sub>

```python
def _terminal(self, collision, reached_goal, truncated) -> float:
    """The one-shot payoffs (02a section 5.7, 02b section 2).

    Uniform across the three collision types: they are reported separately
    as metrics but not weighted separately, so the reward makes no claim
    about their relative severity that the paper would have to defend.

    `r_timeout = 0` is only sound if the environment truncates rather than
    terminating at the step limit, so SB3 bootstraps the value of the final
    state.  That is asserted in the environment's own tests, not here --
    a reward function cannot check how it is being called.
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

The collision payoff is the same for all collision types (obstacle, boundary, target), so the reward
makes no claim about their relative severity. The time-out payoff is 0. It is sound only because the
environment **truncates** at the step limit, so the learner estimates the value of the final state
instead of treating it as a terminal outcome.

---

## 8. The audit (`audit.py`)

<sub>`static_dynamic_obstacles/src/reward/audit.py`, lines 24-39</sub>

```python
# A term is "flat" when its realised episode range spans less than this fraction
# of its declared span.  5% is 02a section 8's figure, and it is deliberately generous:
# a term at 6% is not healthy either, but at 5% it is certainly broken.
FLAT_FRACTION = 0.05

# Minimum steps before `flat` means anything.  A term cannot have shown its
# range in the first few steps of an episode, and flagging it there would put a
# permanent red marker on the panel for the first second of every run.
FLAT_MIN_STEPS = cfg_mod.steps_for(3.0)

# A term contributing less than this per step on average is inactive, not
# out of order.  Without the floor the check fires on every clean run --
# `r_exist` is a constant 0.05 and `r_smooth` is near zero whenever the helm is
# steady, so "exist outweighs smooth" would be permanently on screen.  A warning
# that is always showing is a warning nobody reads.
HIERARCHY_FLOOR = 0.01
```

The detectors' thresholds:

- **flat:** a term whose realised range over an episode spans under 5 % of its declared span, after
  at least 3 s. It is a constant offset in disguise: it carries no gradient. That was Paper 2's
  costliest failure.
- **hierarchy floor:** terms averaging under 0.01 per step count as inactive.

<sub>`static_dynamic_obstacles/src/reward/audit.py`, lines 42-95</sub>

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
        """Realised range under 5% of the declared span (02a section 8.1).

        **A term that is identically zero is inactive, not flat.**  `r_bnd` on
        an episode that never approached a wall should read `0.000` with no
        flag; flagging it would put a permanent warning on three terms in every
        clean run and train the reader to ignore the column that matters.  What
        `flat` is for is a term sitting at a *non-zero* constant -- the offset
        wearing a shaping term's costume.

        `r_exist` is the deliberate exception and reads `[flat]` always, which
        is correct: it is a constant by construction, and the panel mockup in
        `RENDER_PANEL_SPEC` shows it flagged.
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

Running statistics per term: weighted and raw sums, minimum and maximum, step count and a short
history. An identically zero term is inactive, not flat. The existence cost is flat by construction.

<sub>`static_dynamic_obstacles/src/reward/audit.py`, lines 98-191</sub>

```python
class TermAudit:
    """Episode accumulators for every term, plus the live hierarchy check.

    `keep` bounds the per-term history so a long run cannot grow without limit;
    100 steps is what the panel's sparklines need and nothing reads further back.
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

    # ------------------------------------------------------------------
    def record(self, breakdown) -> None:
        self.steps += 1
        self.episode_total += float(breakdown.total)
        self.terminal_total += float(breakdown.terminal)
        if breakdown.term.get("col", 0.0) < 0.0:
            self.colregs_steps += 1
        for name, raw in breakdown.term.items():
            stat = self.stats.setdefault(name, TermStats(name))
            stat.update(raw, breakdown.weighted.get(name, 0.0), self.keep)

    # ------------------------------------------------------------------
    def episode_dominant(self) -> str:
        """The term with the largest absolute episode integral."""
        if not self.stats:
            return ""
        return max(self.stats, key=lambda n: abs(self.stats[n].total_weighted))

    def hierarchy_violations(self) -> List[str]:
        """Where the *realised* per-step magnitudes invert the section 7 ordering.

        **This is allowed to fire, and that is the point.**  `02 section 5` and `02 section 6`
        ask for different things and can conflict, because terms have very
        different natural durations -- a boundary excursion lasts seconds, a
        COLREGs violation lasts a whole encounter.  A rarely-active term
        *should* integrate small.  What this catches is a term running 10x off
        its intended share, which is a coefficient error rather than a duty
        cycle.  Cheap insurance that the hierarchy survives contact; not a test
        to make green.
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

    # ------------------------------------------------------------------
    def rows(self) -> List[dict]:
        """One row per term: the four columns the panel and Table R7 both use."""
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
        """The episode record `metrics.py` writes and Table R7 aggregates."""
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

Accumulates every term over an episode, and reports:

- the dominant term;
- where the **realised** mean magnitudes invert the intended order. This may legitimately fire: a
  boundary excursion lasts seconds, a COLREGs encounter much longer. It catches a term running ten
  times off its share;
- one row per term (sum, range, flat), and an episode summary.

<sub>`static_dynamic_obstacles/src/reward/audit.py`, lines 197-245</sub>

```python
# 02a section 8.1's pre-committed episode-integrated contributions, at the nominal
# success design point.  `prog` is +52.6 rather than the tabulated +75: see
# `constants.py` section 13.4 (F22), where `N_ref` had to be derived from the measured
# cruise speed rather than fixed at 250.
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

# Outside a factor of 3 means the coefficient is wrong regardless of what the
# ratios say on paper (02a section 8.2 step 3).
AUDIT_TOLERANCE = 3.0


def check_against_prediction(sums: Dict[str, float],
                             predicted: Dict[str, float] = None,
                             tolerance: float = AUDIT_TOLERANCE) -> List[str]:
    """Compare realised episode integrals against `02a section 8.1`.

    Terms predicted to be exactly zero are skipped rather than compared: a
    factor-of-3 band around zero is empty, and `bnd`, `dom` and `col` are all
    predicted zero on a nominal success by construction -- a compliant episode
    that never approaches anything.  Their being non-zero is informative, but it
    is the *orderings* below, not this band, that judge them.
    """
    predicted = PREDICTED_NOMINAL if predicted is None else predicted
    problems = []
    for name, want in predicted.items():
        if abs(want) < 1e-9:
            continue
        got = float(sums.get(name, 0.0))
        if got == 0.0 or (got > 0.0) != (want > 0.0):
            problems.append(f"{name}: {got:+.1f} against a predicted {want:+.1f} "
                            f"(sign or zero)")
            continue
        ratio = abs(got / want)
        if ratio > tolerance or ratio < 1.0 / tolerance:
            problems.append(f"{name}: {got:+.1f} is {ratio:.1f}x the predicted "
                            f"{want:+.1f}")
    return problems
```

**The scale audit.** Each term's episode integral at a nominal success was predicted in advance:
progress +53.8, path −27, obstacles −26, existence −15, smoothness −1.5, and zero for the rest.
`check_against_prediction` flags a realised integral with the wrong sign, or outside a factor of 3
of its prediction.

<sub>`static_dynamic_obstacles/src/reward/audit.py`, lines 248-259</sub>

```python
def compliance_cost_ratio(violation_return: float, compliance_cost: float) -> float:
    """`02a section 8.1`'s single most important number.

    Cost of complying against cost of violating, over one encounter.  Predicted
    about 3.1.  **Below roughly 1.5 and `w_COL` is too low for compliance to be
    learned**, whatever the coefficient table says on paper -- the agent will
    take the violation because it is cheaper, and the ablation could not tell
    that apart from a classifier that never fired.
    """
    if abs(compliance_cost) < 1e-9:
        return float("inf")
    return abs(violation_return) / abs(compliance_cost)
```

The cost of violating over one encounter divided by the cost of complying, predicted about 3.1. Below
about 1.5, the COLREGs weight is too low for compliance to be learned: violating would simply be
cheaper.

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
