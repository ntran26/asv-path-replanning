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

@code static_dynamic_obstacles/src/reward/config.py::RewardConfig | @dataclass | log_per_term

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

@code static_dynamic_obstacles/src/reward/config.py::RewardConfig.validate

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

@code static_dynamic_obstacles/src/reward/terms.py::RewardState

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

@code static_dynamic_obstacles/src/reward/terms.py::_slowing_clears

@code static_dynamic_obstacles/src/reward/terms.py::effective_speed_reference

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

@code static_dynamic_obstacles/src/reward/terms.py::overspeed_gate

The speed gate also falls for **speeding**: 1 up to 1.2 × $U_{ref}$, then linearly to 0 at
1.7 × $U_{ref}$. It always uses the nominal $U_{ref}$, so the exceptions above make slowing free
without making cruising costly.

---

## 5. Task and safety terms

@code static_dynamic_obstacles/src/reward/terms.py::r_pf

**Path following**, in [−1, 0]:

$$\tilde e_y = \operatorname{clip}\!\left(\frac{e_y}{W_{local}/2}, -1, 1\right),\qquad \tilde\chi^* = \omega_{LA}\chi_{LA} + (1 - \omega_{LA})\chi$$

$$q_t = w_e\,e^{-\gamma_e\tilde e_y^2} + (1 - w_e)\,\frac{1 + \cos\tilde\chi^*}{2},\qquad g_u = \operatorname{clip}\!\left(\frac{u}{U_{ref,eff}}, 0, 1\right)\times\text{overspeed gate}$$

$$r_{pf} = -(1 - g_u\,q_t)$$

- $q_t$ is the path quality: 1 when on the path and pointing along it.
- $g_u$ is the speed gate. Stopping makes $g_u = 0$ and therefore the full penalty, so a stationary
  vessel cannot collect a perfect path score.
- The cross-track error is divided by the **local half-width**, so the term's gradient is the same
  in every channel width.

@code static_dynamic_obstacles/src/reward/terms.py::r_bnd

**Boundary**, in [−1, 0]: $r_{bnd} = -\bigl[\max(0,\ 1 - d_b/d_{safe})\bigr]^2$, with $d_b$ the true
hull-to-boundary distance and $d_{safe}$ = 0.35 m. It is zero in open water. It carries the
largest weight, so slowing always beats touching the boundary.

@code static_dynamic_obstacles/src/reward/terms.py::r_dom

@code static_dynamic_obstacles/src/reward/terms.py::domain_intrusion

**Ship domain**, in [−1, 0]: $r_{dom} = -\bigl[\max(0,\ 1 - d_{TS}/d_{dom}(\beta))\bigr]^2$, the deepest
intrusion over the **true** targets. $d_{dom}(\beta)$ is the domain radius at the target's bearing.
It is computed from simulated truth, never from tracks: a target the sensor missed must not be free
to be close.

@code static_dynamic_obstacles/src/reward/terms.py::r_obs

**Static obstacles**, in [−1, 0], a shifted exponential that is exactly zero beyond 2 m:

$$\varepsilon = e^{-d_{cut}/d_{oa}},\qquad r_{obs} = -\operatorname{clip}\!\left(\frac{e^{-d/d_{oa}} - \varepsilon}{1 - \varepsilon},\ 0,\ 1\right)$$

with d the true hull-to-hull clearance to the nearest obstacle within ±135° of the bow. An unshifted
exponential would leave a constant background penalty with no gradient.

@code static_dynamic_obstacles/src/reward/terms.py::r_prog

**Progress**, in [−1, +1]: $r_{prog} = \operatorname{clip}(N_{ref}\,\Delta s / L_{path},\ -1,\ 1)$, with Δs
the advance in arc length. Summed over a whole path it gives exactly $N_{ref}$, whatever the speed, as
long as the clip does not bind. Slowing therefore costs no progress reward, and speeding (which the
clip limits) gains none.

@code static_dynamic_obstacles/src/reward/terms.py::r_exist

**Existence**: −1 per step. It makes finishing sooner better.

@code static_dynamic_obstacles/src/reward/terms.py::r_smooth

@code static_dynamic_obstacles/src/reward/terms.py::smoothness_scale

**Smoothness**, in [−1, 0]:

$$r_{smooth} = -\sigma_t\,\operatorname{clip}\!\left(\left(\frac{\Delta a_\delta}{\kappa_\delta}\right)^2 + w_n\left(\frac{\Delta a_n}{\kappa_n}\right)^2,\ 0,\ 1\right)$$

$\kappa_\delta$ = 0.25 is the rudder's physical rate limit per step. $\sigma_t$ is 0.25 for the first
2 s after an encounter engages and 1 otherwise. Rule 8(b) asks for one large alteration rather than
many small ones: the decisive first alteration is affordable, and later dithering is not.

---

## 6. COLREGs terms

Each sub-term is in [0, 1] (`v_hold` up to 3), is non-zero only while its encounter is **engaged**,
and is multiplied by the proximity gate ρ (closeness of the projected closest approach).

@code static_dynamic_obstacles/src/reward/terms.py::v_port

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

@code static_dynamic_obstacles/src/reward/terms.py::v_bow

**Crossing ahead of the target** (crossing and overtaking):

$$v_{bow} = \rho\,\sigma_{bow}(\beta_{CPA})\,\operatorname{clip}(1 - DCPA/d_{req},\ 0,\ 1)$$

$\sigma_{bow}$ is the smooth bow-arc severity of `colregs/geometry.py`, evaluated at the projected
closest approach.

@code static_dynamic_obstacles/src/reward/terms.py::v_side

**Passing on the wrong side**, with opposite signs for the two classes:

- **head-on:** the target must pass to port, so a target to starboard at the closest approach
  ($y_{rel,CPA} > 0$) is the violation, scored as $\operatorname{clip}(+y/d_{req}, 0, 1)$;
- **overtaking:** the own ship passes to port of the target, so the target ends up to starboard and
  $y < 0$ is the violation, scored as $\operatorname{clip}(-y/d_{req}, 0, 1)$. It applies only when
  the port pass fits.

Crossing is covered by `v_bow` (pass astern).

@code static_dynamic_obstacles/src/reward/terms.py::v_hold

**Not holding course and speed while being overtaken** (Rule 17(a)(i)):

$$v_{hold} = \rho\left[\operatorname{clip}\!\left(\left(\frac{r - r_{path}}{r_{hold}}\right)^2 + \left(\frac{u - u_{engage}}{\Delta u_{hold}}\right)^2,\ 0,\ 1\right) + \operatorname{clip}\!\left(\frac{|\Delta u| - \Delta u_{hold}}{0.10},\ 0,\ 2\right)\right]$$

- The second part keeps growing beyond the speed tolerance (up to 3 × full severity), so fleeing an
  overtaker is not free.
- It is **suppressed in extremis** (Rule 17(b)): when the give-way vessel alone can no longer avoid
  collision, the reward must not tell the stand-on vessel to hold course into it.

@code static_dynamic_obstacles/src/reward/terms.py::v_r8

@code static_dynamic_obstacles/src/reward/terms.py::r8_parts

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

@code static_dynamic_obstacles/src/reward/terms.py::explain_colregs

A human-readable reason for each sub-term's value at this step (for the render panel), written from
the context alone, so the reason and the value cannot disagree.

@code static_dynamic_obstacles/src/reward/terms.py::colregs_group

**The COLREGs group:**

$$v_{col} = \operatorname{clip}(0.55\,v_{port} + 0.55\,v_{bow} + 0.40\,v_{side} + 0.45\,v_{hold} + 0.50\,v_{r8},\ 0,\ 1),\qquad r_{col} = -v_{col}$$

It is clipped to 1 **before** the group weight, so no combination of violations can exceed $w_{col}$ in
one step and the group can never outrank the safety terms. With several targets, the worst target
counts, not the sum. A mask can switch individual sub-terms off.

@code static_dynamic_obstacles/src/reward/terms.py | def r_col

The dense-term table, each term's declared range (checked by a test), and small helpers.

---

## 7. The weighted sum (`reward.py`)

@code static_dynamic_obstacles/src/reward/reward.py::RewardBreakdown

One step's reward, decomposed:

- the total, dense, terminal and intervention parts;
- every term before and after weighting;
- the COLREGs sub-terms and their pre-clip sum;
- the speed reference with its rule and reason;
- the smoothness scale;
- the dominant term.

`as_info` flattens it into the logging keys.

@code static_dynamic_obstacles/src/reward/reward.py::RewardFunction.__call__

1. The speed reference and the COLREGs group are computed.
2. Each dense term is computed. R-5 suspends the existence cost through its **weight**, so the term
   keeps its declared range.
3. Terms outside the active mask are zeroed (ablation).
4. Dense sum + terminal + intervention: −20 on the step a stop begins, unless that step is also a
   collision, which already carries the larger penalty.
5. The breakdown is recorded in the audit.

@code static_dynamic_obstacles/src/reward/reward.py::RewardFunction._terminal

The collision payoff is the same for all collision types (obstacle, boundary, target), so the reward
makes no claim about their relative severity. The time-out payoff is 0. It is sound only because the
environment **truncates** at the step limit, so the learner estimates the value of the final state
instead of treating it as a terminal outcome.

---

## 8. The audit (`audit.py`)

@code static_dynamic_obstacles/src/reward/audit.py | # A term | HIERARCHY_FLOOR

The detectors' thresholds:

- **flat:** a term whose realised range over an episode spans under 5 % of its declared span, after
  at least 3 s. It is a constant offset in disguise: it carries no gradient. That was Paper 2's
  costliest failure.
- **hierarchy floor:** terms averaging under 0.01 per step count as inactive.

@code static_dynamic_obstacles/src/reward/audit.py::TermStats

Running statistics per term: weighted and raw sums, minimum and maximum, step count and a short
history. An identically zero term is inactive, not flat. The existence cost is flat by construction.

@code static_dynamic_obstacles/src/reward/audit.py::TermAudit

Accumulates every term over an episode, and reports:

- the dominant term;
- where the **realised** mean magnitudes invert the intended order. This may legitimately fire: a
  boundary excursion lasts seconds, a COLREGs encounter much longer. It catches a term running ten
  times off its share;
- one row per term (sum, range, flat), and an episode summary.

@code static_dynamic_obstacles/src/reward/audit.py | # --- Table | return problems

**The scale audit.** Each term's episode integral at a nominal success was predicted in advance:
progress +53.8, path −27, obstacles −26, existence −15, smoothness −1.5, and zero for the rest.
`check_against_prediction` flags a realised integral with the wrong sign, or outside a factor of 3
of its prediction.

@code static_dynamic_obstacles/src/reward/audit.py::compliance_cost_ratio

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
