# The vessel model: identification, validation and use

Code explanation for the Bluefin's manoeuvring model: how it was identified from the July 2026
field logs, how it was validated and accepted, how the simulator uses it, and the later analyses
that tested it (refit v4, the February 2026 radio-control logs). Paths are relative to
`asv-lidar/`; the scripts are in `static_dynamic_obstacles/bluefin/`.

| File | Role |
| --- | --- |
| `bluefin/build_dataset.py` | reads the July logs into runs: pose, transmitted command, propeller setting |
| `bluefin/dynamics.py` | the equations of motion, the actuator and the RK4 step; vectorised over many vessels |
| `bluefin/simulate.py` | replays runs through the model in batches; the fitting objective and the manoeuvring priors |
| `bluefin/fit_model.py` | the optimiser (differential evolution and a polish) and the first fit |
| `bluefin/fit_final.py` | the final fit: pooled objective, three starts, run-level bootstrap |
| `bluefin/baseline_v2.py` | replays the same runs through the previous model (v2) |
| `bluefin/validate.py` | six validation tests on the held-out day |
| `bluefin/make_model.py` | writes `ship_model_v3.py` from the fit |
| `bluefin/ship_model_v3.py` | the identified model: parameters, bootstrap, `sample_params`, `ShipModel` |
| `bluefin/vessel_sim.py` | a wrapper at the 2 Hz control rate, used by the acceptance tests |
| `bluefin/acceptance.py` | seven checks before any training run |
| `bluefin/figures.py` | the report's figures |
| `bluefin/refit_v4/refit_v4.py` | a refit with the retrieval windows trimmed (not adopted) |
| `bluefin/feb2026/*.py` | the February 2026 radio-control logs against the model, and an analysis refit |
| `bluefin/explain/explain_numbers.py` | derived numbers for `MODEL_EXPLAINED.md` |
| `src/ship.py` | the training plant: imports the model, adds sub-steps and reverse braking (`rl_policy_vessel_sensors.md`, section 4) |

The written records beside the code: `bluefin/REPORT.md` (the identification),
`bluefin/REVIEW.md` (its independent review and refit v4), `bluefin/MODEL_EXPLAINED.md` (the
model for a ship-manoeuvring reader), `bluefin/feb2026/REPORT_FEB2026.md` and
`bluefin/CALIBRATION_FIT_INPUTS.md` (what the calibration-session fit will read).

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Obtain the vessel's equations of motion from field logs, and check them. |
| **Input** | the logs of 2 and 3 July 2026: poses and commands |
| **Output** | `bluefin/ship_model_v3.py`: the parameters and their uncertainty |
| **Used by** | `src/ship.py`, the simulator's vessel |
| **Read first** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md), sections 1 and 2 |
| **Related** | [field_trials_manoeuvre.md](field_trials_manoeuvre.md): the calibration sessions |

## Contents

1. The pipeline at a glance
2. The data (`build_dataset.py`)
3. The equations of motion (`dynamics.py`)
4. Replay and the objective (`simulate.py`)
5. The optimiser and the first fit (`fit_model.py`)
6. The final fit (`fit_final.py`)
7. The previous model as a baseline (`baseline_v2.py`)
8. Validation (`validate.py`)
9. The model file (`make_model.py`, `ship_model_v3.py`)
10. The control-rate wrapper and the acceptance tests (`vessel_sim.py`, `acceptance.py`)
11. Where the model is used
12. Refit v4 (`refit_v4/refit_v4.py`)
13. The February 2026 logs (`feb2026/`)
14. Derived numbers and figures (`explain/explain_numbers.py`, `figures.py`)
15. Known limits
16. Glossary

---

## 1. The pipeline at a glance

```text
 July logs: 2026-07-02 (14 moving runs, fit)   2026-07-03 (6 moving runs, holdout)
        │  build_dataset.load_all: pose 2 Hz, transmitted $CMD rudder, rpm
        ▼
 simulate.make_batch ──▶ simulate_pop (RK4 at 0.05 s, many parameter sets at once)
        │                    │
        │                    ▼
        │          objective_multi: windowed (3 s, 10 s) + free-run heading and position error,
        │                           turn-rate p90 and drift-angle spread, manoeuvring priors
        ▼
 fit_final: start 0, 1, 2 (differential evolution + polish) → out/best.json
            boot 0 28 (28 run-level resamples, polished from the optimum) → out/boot.json
            main → params_final.json (parameters, 90 % intervals, bootstrap vectors)
        ▼
 validate.py (v3 against v2 and naive predictors, holdout) → validation.json
 figures.py → fig1..fig5
 make_model.py → ship_model_v3.py (values baked in)
 acceptance.py (A1–A7) → pass before any training run
        ▼
 src/ship.py imports dynamics + ship_model_v3 → env.py: a new vessel per episode (sample_params)
```

The numbering of the model: **v2** is the Paper 2 hull (`ship_model.py`, MMG coefficients from
an earlier model of the same hull, `Blue02.m`), **v3** is the identified model the simulator uses,
**v4** and **v4b** are the refits of `refit_v4/`, not adopted, and **v3f** is the February
analysis candidate, never a training plant.

Reproduction order, from `REPORT.md` section 10: `fit_final start {0,1,2} 110`, then
`fit_final boot 0 28`, then `fit_final`, `validate`, `figures`, `make_model`, `acceptance`. The
early scripts read the logs from `data/<session>/` below the working folder; since the field
folders were split, the July logs are in `field_deployment/STATIC/2026-07-02` and
`2026-07-03`, which `refit_v4.py` and the February scripts name directly.

---

## 2. The data (`build_dataset.py`)

The module docstring records what inspecting the July logs established:

- telemetry and control both ran at 2 Hz (0.5 s);
- the pose is quantised to 0.1 m and 0.1°;
- the command actually transmitted is in each `#ACTION` record as the literal `$CMD` text, and it
  equals the rate-limited rudder in every sample; the raw policy rudder only in some runs,
  because the July bridge's rate limiter was switched off in some versions;
- the pose fields inside `#ACTION` are a latched copy that repeats, so the pose is taken from the
  raw pose lines with their own stamps;
- one log file can hold several bridge launches, each restarting the pose at the origin, so
  files are split at clock gaps.

@code static_dynamic_obstacles/bluefin/build_dataset.py | _SPLIT = | MIN_SAMPLES

The patterns for a `key=value` record and for the transmitted command, the pose line (in the July
layout the decoder reads, y and yaw negated), the pose quantisation, the nominal interval, the
gap that marks a new launch (5 s) and the shortest usable segment (20 samples).

@code static_dynamic_obstacles/bluefin/build_dataset.py::Run

One continuous run: the pose stream (time from the run's start, x, y, unwrapped yaw) and the
command stream (its own times, the transmitted rudder percent, the propeller setting), each on
its own clock. `rudder_at` and `rpm_at` give the command in force at any time (zero-order hold:
a command holds until the next one). `path_length` sums the pose steps.

@code static_dynamic_obstacles/bluefin/build_dataset.py::_ts_to_seconds

@code static_dynamic_obstacles/bluefin/build_dataset.py::_parse_kv

A `[HH:MM:SS.ffffff]` stamp in seconds of the day, and a `#CONFIG` or `#ACTION` body as a
dictionary. The split is at a comma followed by `name=`, so a value with commas inside it (the
`$CMD` text) stays whole.

@code static_dynamic_obstacles/bluefin/build_dataset.py::load_segments

1. Every line is read: `#CONFIG` keeps the bridge's settings; `#ACTION` gives a command sample
   (the `$CMD` rudder if present, else `limited_rudder`, else `rudder`, with its rpm); a pose
   line gives a pose sample with y and yaw negated.
2. The pose stream is cut wherever the clock jumps by more than 5 s or goes backwards.
3. Each segment with at least 20 poses, and at least 20 commands within it (±1 s), becomes a
   `Run` named `<session>/<file>`, with `#k` when a file holds several. Times count from the
   segment's first pose.

@code static_dynamic_obstacles/bluefin/build_dataset.py::load_all

@code static_dynamic_obstacles/bluefin/build_dataset.py::classify

Every log of the two sessions, and the label of each run. A run is **moving** when it leaves a
1 m square and travels more than 2 m. The calibration file holds a long period held at the bench
with the rudder pinned: no dynamics, so it is labelled static and left out of the fit. The
identification uses 14 moving runs of 2026-07-02 and holds out 6 of 2026-07-03: a different day,
so a different set-up, battery and water, the strongest split the data allows.

---

## 3. The equations of motion (`dynamics.py`)

### 3.1 What changed from v2, and why

The module docstring lists eight structural changes from the Paper 2 model, each found while
identifying this one:

1. **The MMG hull block is removed.** At model scale the nondimensional derivatives of
   `Blue02.m` produce about 0.09 N and 0.07 N m, three orders of magnitude below the tunable
   linear terms beside them, so v2's behaviour came entirely from those tunable terms. v3 replaces
   the block with damping terms in physical units that can be identified.
2. **The actuator is explicit:** transport delay, first-order lag and rate limit are separate
   parameters. v2's `delta_dot = clip(delta_cmd - delta, ±rate)` was a lag with an implicit 1 s
   time constant, not a rate limit.
3. **The drift-induced yaw moment** `N_uv` is kept: it decides whether a turn tightens or widens.
4. **Damping is speed-dependent**, as in the MMG form (proportional to u r, not r). With
   speed-independent damping every fit drove `N_r` to zero and put all yaw damping in the drift
   term.
5. **Speed loss in a turn comes from cross-flow drag** (`X_vv`, `X_rr`). With rudder drag alone,
   the fit made rudder drag as large as the thrust.
6. **The Coriolis terms are complete:** the yaw **Munk moment** (m11 − m22) u v is added.
   Without it the model gains energy in a sustained turn and runs away at full rudder.
7. **The rudder is advanced outside the RK4 stages**, exactly; as an ordinary state with a fast
   servo it was stiff and settled at 32.6° for a 40° command.
8. **The rudder's dynamic pressure uses the axial inflow only.** v2's total inflow made the
   rudder force grow with the square of the yaw rate and diverge in a turn (about 200 N on a
   64 kg vessel).

**Sign convention.** The policy's rudder action a0 is +100·a0 % in the simulator; the bridge
transmits −100·a0 % (`rudder_sign = -1`). So the simulator rudder of a logged command is
`rud_sim = -cmd`. `cmd_percent_to_angle` takes the transmitted command and carries no minus sign;
`ShipModel.update` negates the simulator percent first. With this convention a positive
transmitted command gives a negative yaw rate in both model and measurement (correlation +0.67);
the opposite convention makes the model turn the wrong way, worse than a model that never turns.

The state of each vessel is the 7-vector $s = [u, v, r, \psi, \delta, x, y]$: surge and sway
(m/s), yaw rate (rad/s), heading (rad, clockwise from +y), the actual rudder angle (rad) and the
position (m). Every function works on arrays of shape (7, N), N vessels at once.

### 3.2 Constants and parameters

@code static_dynamic_obstacles/bluefin/dynamics.py | # ------ | MAX_YAW_RATE_RAD

- **Geometry** used by the simulator for collisions and the sensor: hull 1.725 × 0.50 m, collision
  margin 0.15 m, LiDAR half a length ahead of the origin.
- **Kept from `Blue02.m`:** mass 64.55 kg, added masses (surge 3.66 kg, sway 62.7 kg), yaw inertia
  with added inertia 10.23 kg m², draft. The effective masses are
  $m_{11} = 68.2$ kg, $m_{22} = 127.3$ kg, $m_{33} = 10.23$ kg m².
- **Rudder:** area 0.0091 m², lift slope 2.69, wake fraction 0.22, its position for the inflow.
- **Rudder to hull, held fixed:** the hull's amplification of the rudder's sway force $a_H$ and
  the lever arm $x_{arm} = |x_R + a_H x_H| = 1.207$ m. Letting these float as well made the fit
  degenerate (it produced yaw through sway instead of through the rudder's moment), so rudder
  effectiveness is carried by the single gain `k_R`.
- Full rudder is 40°; numerical guards bound the flow speed and the states.

@code static_dynamic_obstacles/bluefin/dynamics.py | # Parameters | < def as_vector

| Group | Parameters | Meaning |
| --- | --- | --- |
| Thrust | `T12`, `t_boost`, `u_boost` | thrust at 12 rpm units; a low-speed boost (fixed at 0 in the fit) |
| Surge damping | `X_uu`, `X_vv`, `X_rr`, `X_delta` | quadratic drag; cross-flow drag from sway and from yaw; rudder drag |
| Sway damping | `Y_v`, `Y_vv` | speed-dependent and quadratic |
| Rudder | `k_R`, `k_race` | rudder effectiveness; propeller-race inflow at 12 rpm units |
| Yaw damping | `N_r`, `N_rr`, `N_uv` | speed-dependent, quadratic, and the drift-induced moment |
| Actuator | `rud_rate`, `rud_tau`, `rud_delay` | servo rate limit, first-order lag, transport delay |

`DEFAULT_PARAMS` is only a starting point for the optimiser.

@code static_dynamic_obstacles/bluefin/dynamics.py::as_vector

@code static_dynamic_obstacles/bluefin/dynamics.py::as_dict

Between a parameter dictionary and a vector in `PARAM_NAMES` order, the form the optimiser works
on.

### 3.3 Forces

@code static_dynamic_obstacles/bluefin/dynamics.py::rudder_normal_force

$$u_R = \max\bigl(0.05,\ (1 - w_R)\,u + k_{race}\sqrt{n/12}\bigr),\qquad
\alpha_R = \delta - \operatorname{atan2}(v + l_R r,\ u_R),\qquad
F_N = \tfrac12\rho A_R f_\alpha u_R^2 \sin\alpha_R$$

- The inflow at the rudder is the hull's slowed flow plus the **propeller race**, which keeps the
  rudder effective at low speed (every July run starts from rest with the rudder hard over). The
  race scales with the square root of the command (momentum theory), and `n` is the command on
  its 0–24 scale, not shaft rpm.
- The angle of attack is the rudder angle minus the local flow angle; the pressure uses the axial
  inflow only (change 8).

@code static_dynamic_obstacles/bluefin/dynamics.py::thrust

$$T = T_{12}\,(n/12)^2\,\bigl(1 + t_{boost}\,e^{-u/u_{boost}}\bigr)$$

Anchored at 12 rpm units because 18 of the 20 usable runs held that setting; the square law is
assumed, not identified, and negative commands give no thrust.

### 3.4 Equations of motion

@code static_dynamic_obstacles/bluefin/dynamics.py::derivatives

With $u^+ = \max(u, 0)$:

$$m_{11}\dot u = T - X_{uu}u^+|u^+| - X_{vv}v^2 - X_{rr}(Lr)^2 - X_\delta|F_N||\sin\delta| + m_{22}vr$$

$$m_{22}\dot v = -Y_v u^+ v - Y_{vv}v|v| - (1 + a_H)\,k_R F_N\cos\delta - m_{11}u^+ r$$

$$m_{33}\dot r = -N_r u^+ r - N_{rr} r|r| - N_{uv}u^+ v + (m_{11} - m_{22})u^+ v - x_{arm}k_R F_N\cos\delta$$

$$\dot x = u^+\sin\psi + v\cos\psi,\qquad \dot y = u^+\cos\psi - v\sin\psi,\qquad \dot\psi = r$$

- The cross-flow drag takes even powers ($v^2$, $(Lr)^2$) so it always resists forward motion; an
  odd form ($v|v|$) became a 100 N thrust when drifting to port.
- $m_{22}vr$ and $-m_{11}ur$ are the Coriolis terms; $(m_{11} - m_{22})uv \approx -59.1\,uv$ is
  the Munk moment, destabilising, which the identified yaw damping must exceed.
- The rudder's derivative is zero: it is advanced separately.

@code static_dynamic_obstacles/bluefin/dynamics.py::advance_rudder

$$\delta \leftarrow \operatorname{clip}\Bigl(\delta + \operatorname{clip}\bigl((\delta_c - \delta)(1 - e^{-\Delta t/\tau}),\ \pm\dot\delta_{max}\Delta t\bigr),\ \pm 40^\circ\Bigr)$$

The exact solution of a first-order lag over one step, limited by the rate limit.

@code static_dynamic_obstacles/bluefin/dynamics.py::rk4_step

1. The rudder is advanced first; the body sees its mid-step value.
2. The other states advance by classical Runge–Kutta:
   $s + \tfrac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$.
3. Surge is clipped to [0, 5] m/s (the model has no astern motion), sway to ±3 m/s and yaw rate
   to ±160°/s.

@code static_dynamic_obstacles/bluefin/dynamics.py::cmd_percent_to_angle

A transmitted command, ±100 %, to a commanded angle, ±40°.

---

## 4. Replay and the objective (`simulate.py`)

### 4.1 Two ways to compare with a run

- **Free run:** from rest at the run's start, open loop on the logged commands for the whole run
  (20–25 s). The honest sim-to-field number, reported as the headline.
- **Windowed:** the state is reset to the measurement every H seconds (multiple shooting). One
  early heading error then cannot dominate the residual, which conditions the fit far better.

The residual is always heading and position. Velocities derived from the 0.1 m / 0.1° pose
(a local quadratic gives yaw rate to about 0.5°/s) are used only to start a window, never as a
target.

@code static_dynamic_obstacles/bluefin/simulate.py | DT_SIM = | FREE_SCALE

The simulation step (0.05 s) and the scales that make heading and position errors comparable:
10° counts as much as 1 m, and free-run errors, about four times the windowed ones, are divided
by 4.

### 4.2 Batches

@code static_dynamic_obstacles/bluefin/simulate.py::Batch

Runs laid on one fine time grid, ready to be simulated many times: the rudder and rpm commands
per grid step, the grid index of each pose sample, the initial heading, the measurements at
their own times and interpolated onto the grid, and the measured yaw rate and along-track speed
(for window resets).

@code static_dynamic_obstacles/bluefin/simulate.py::_smooth_derivative

The derivative from a quadratic fitted over ±2 samples around each point.

@code static_dynamic_obstacles/bluefin/simulate.py::make_batch

For each run: the commands held onto the grid (rpm 12 where missing), the pose samples' grid
indices, the measurements on the grid, the measured yaw rate and the speed along the track
(clipped to 0–3 m/s).

@code static_dynamic_obstacles/bluefin/simulate.py::_tile_params

Repeats each candidate's parameters once per run, so P candidates × R runs become P·R vessels.

@code static_dynamic_obstacles/bluefin/simulate.py::simulate_pop

The core: P candidates over R runs in one vectorised integration.

1. **Transport delay** as a shift of the command series by `rud_delay / dt` steps, per candidate.
2. Commands to angles; every vessel starts at rest at the origin with the run's first heading.
3. Each step: one RK4 step for all P·R vessels. At a window boundary, heading and position are
   reset to the measurement, and with `reset_state` the yaw rate and surge too. Sway is never
   observable and is carried on from the simulation.
4. Returns heading, x and y histories of shape (P, R, F).

A whole optimiser population costs about the same as one candidate.

@code static_dynamic_obstacles/bluefin/simulate.py::simulate

@code static_dynamic_obstacles/bluefin/simulate.py::residuals

@code static_dynamic_obstacles/bluefin/simulate.py::rms

One candidate, sampled at the pose times; the heading and position errors against the
measurement (optionally dropping the sample at each reset); the pooled root mean square.

### 4.3 The objective

@code static_dynamic_obstacles/bluefin/simulate.py::objective_pop

$$J_H = \frac{1}{\sum w_i}\sum_i w_i\left(\frac{\mathrm{RMS}(\Delta\psi_i)}{10^\circ \cdot s} + \frac{\mathrm{RMS}(\Delta p_i)}{1\ \mathrm{m}\cdot s}\right),\qquad s = 1 \text{ (window)},\ 4 \text{ (free run)}$$

per candidate; a non-finite value (a diverged candidate) scores $10^6$.

@code static_dynamic_obstacles/bluefin/simulate.py | HORIZONS | HORIZONS

@code static_dynamic_obstacles/bluefin/simulate.py::turn_rate_stats

@code static_dynamic_obstacles/bluefin/simulate.py::measured_turn_rate_p90

The 90th percentile of |yaw rate|, simulated (per candidate) and measured, from heading steps at
the log's own times.

@code static_dynamic_obstacles/bluefin/simulate.py::drift_iqr

@code static_dynamic_obstacles/bluefin/simulate.py::measured_drift_iqr

The interquartile range of the **drift angle** (course over ground minus heading) where the speed
exceeds 0.5 m/s. The interquartile range rather than the standard deviation: near-stationary
samples wrap around and inflate the standard deviation (36° on the training day against 6° on
the holdout).

### 4.4 Manoeuvring priors

@code static_dynamic_obstacles/bluefin/simulate.py | # --- manoeuvring | PRIOR_SPEED_RATIO

The July runs hold **no sustained turn**: the policy oscillated the rudder throughout. An
unconstrained fit extrapolated badly into steady turns (turn rate falling as the rudder grew, the
vessel stalling at full helm), and training episodes do hold the rudder. These bands are
**priors** from standard expectations for a hull with a 2.7 % rudder area ratio, not
measurements: at full rudder a steady yaw rate of 10–20°/s, a turning radius of 1.5–4 hull
lengths, and a speed 0.55–0.85 of the straight-line speed.

@code static_dynamic_obstacles/bluefin/simulate.py::steady_turn

Each candidate held at 0, 25, 50, 75 and 100 % rudder for 30 s at rpm 12: the settled surge and
yaw rate.

@code static_dynamic_obstacles/bluefin/simulate.py::prior_penalty

Zero inside every band; otherwise a penalty for each of:

0. a helm that turns the other way from full helm;
1. turn rate not growing with helm;
2. full-helm yaw rate outside 10–20°/s;
3. turning radius outside 1.5–4 L;
4. speed ratio in the turn outside 0.55–0.85.

@code static_dynamic_obstacles/bluefin/simulate.py::objective_multi

The objective of the final fit, the mean of:

- $J_H$ at 3 s and 10 s, and the free run: pooling horizons stops one parameter set trading long
  horizons for short ones (a 3 s fit reached 14° windowed but 55° free run);
- the turn-rate term $|p_{90,sim} - p_{90,meas}| / p_{90,meas}$: a pure error fit to a partly
  unpredictable response **under-turns** (3.5°/s mean |r| against 8.7 measured), and a simulator
  that under-turns trains a policy that over-commands the rudder, the Paper 2 field symptom;
- the drift term $|IQR_{sim} - IQR_{meas}| / IQR_{meas}$: sway is visible only through drift, and
  the first fit over-drifted (14° against 8.5°);
- the priors with weight 10, which makes them a constraint: at a weight comparable to the data
  terms, the optimiser paid the penalty and kept an unusable steady turn.

@code static_dynamic_obstacles/bluefin/simulate.py::objective

@code static_dynamic_obstacles/bluefin/simulate.py::report

One candidate's windowed (5 s) objective, and a report of windowed and free-run heading and
position errors per run and pooled.

---

## 5. The optimiser and the first fit (`fit_model.py`)

@code static_dynamic_obstacles/bluefin/fit_model.py | # (low, high | HI = np.

The search box of each parameter. `t_boost` and `u_boost` are fixed (the fit drove the boost to
zero, which left its speed undefined); `X_vv` is capped, being the surge part of cross-flow drag.

@code static_dynamic_obstacles/bluefin/fit_model.py::differential_evolution

**Differential evolution** (DE/rand/1/bin), the whole population evaluated in one call:

1. A random population inside the box (with `x0` as its first member, if given).
2. Each generation, every member gets a trial vector: a mutant $a + F(b - c)$ from three random
   members ($F$ = 0.7), crossed with the member gene by gene with probability 0.9 (one gene
   always from the mutant), clipped to the box.
3. A trial that scores better replaces its member.

@code static_dynamic_obstacles/bluefin/fit_model.py::polish

A local refinement: Gaussian candidates around the best, with a spread of 10 % of each box width,
halved each round; the incumbent is always kept as a candidate.

@code static_dynamic_obstacles/bluefin/fit_model.py::fit

@code static_dynamic_obstacles/bluefin/fit_model.py::main

The first fit (written to `out/params_v3.json`): a 3 s windowed objective, evolution then
polish, a report on both days. Superseded by `fit_final.py`, whose starts and bootstrap reuse
these two optimisers.

---

## 6. The final fit (`fit_final.py`)

The docstring lists what changed from the staged fits before it, all from diagnostics, never from
the holdout: the pooled objective, `N_r` bounded away from zero, three starts, and the run-level
bootstrap. It also says `N_rr` is fixed at zero; its bounds allow [0, 60], a discrepancy
`REVIEW.md` section 8.2 found (v3 landed at 0.017 by itself).

@code static_dynamic_obstacles/bluefin/fit_final.py | BOUNDS: Dict | rud_tau=

The bounds, and a physics-anchored starting point.

@code static_dynamic_obstacles/bluefin/fit_final.py::fit_once

@code static_dynamic_obstacles/bluefin/fit_final.py::multistart

One fit (evolution and polish on `objective_multi`), and the best of three starts: random, the
physics anchor and the previous solution. Different starts reaching the same optimum show it is
not an artefact of initialisation.

@code static_dynamic_obstacles/bluefin/fit_final.py::bootstrap

@code static_dynamic_obstacles/bluefin/fit_final.py::load_best

@code static_dynamic_obstacles/bluefin/fit_final.py::save_best

A run-level bootstrap with a global search per resample (the earlier form), and the incumbent's
file `out/best.json`, kept across chunked runs.

@code static_dynamic_obstacles/bluefin/fit_final.py::cmd_start

`fit_final start k iters`: start 0 from the physics anchor, start 1 from the incumbent, start 2
random, on the training day only. The result replaces `out/best.json` only if it is better.
Chunked, so each call fits a wall-clock budget.

@code static_dynamic_obstacles/bluefin/fit_final.py::cmd_boot

`fit_final boot n0 n1`: bootstrap resamples n0 to n1 − 1. Each resample draws the 14 training
runs with replacement (a fixed seed, so resample b is always the same), and is **polished from
the full-data optimum** (8 rounds) rather than searched globally, the usual treatment when a
global search per resample is not affordable. 28 resamples give the 28 parameter vectors.

@code static_dynamic_obstacles/bluefin/fit_final.py::main

Prints the parameters (flagging any within 1 % of a bound) and the training and holdout errors,
then the bootstrap's 5th and 95th percentiles, and writes `params_final.json`: parameters, the
90 % intervals, every bootstrap vector, the run names and the bounds. The intervals are a
deliverable: they set the training randomisation. They are a lower bound on the uncertainty,
being one day's runs re-optimised locally.

---

## 7. The previous model as a baseline (`baseline_v2.py`)

Every v3 claim is measured against v2, replayed exactly as the simulator used it: its own
`update(rpm, rud, dt)` with the simulator percent, the command held between samples, no
transport delay, from rest at the measured heading.

@code static_dynamic_obstacles/bluefin/baseline_v2.py::simulate_v2

The logged command is the negative of the simulator percent, so the replay passes `-cmd`; with
`+cmd` the model turns the wrong way and scores worse than one that never turns. Window resets
put heading and position back to the measurement, as for v3.

@code static_dynamic_obstacles/bluefin/baseline_v2.py::report_v2

The same report as `simulate.report`, so both models are compared on identical footing.

---

## 8. Validation (`validate.py`)

Six tests fixed before the holdout was looked at. Each reports v2, v3 and at least one naive
predictor, because "better than the old model" is weak if the old model is worse than assuming
the vessel does not turn.

@code static_dynamic_obstacles/bluefin/validate.py::naive_heading

@code static_dynamic_obstacles/bluefin/validate.py::naive_rms

Two naive predictors with the same window resets: **freeze** (heading held at its value at the
window's start) and **constant rate** (heading extrapolated at the yaw rate measured there).

@code static_dynamic_obstacles/bluefin/validate.py::model_errors

@code static_dynamic_obstacles/bluefin/validate.py::v1_horizon_table

**V1:** heading and position error against the prediction horizon (1, 2, 3, 5, 10 s and free
run), for v2, v3 and both naive predictors.

@code static_dynamic_obstacles/bluefin/validate.py::v3_paired

**V3:** per-run heading error at 3 s, v2 against v3, and a one-sided Wilcoxon signed-rank test (a
paired test on ranks, which assumes no distribution).

@code static_dynamic_obstacles/bluefin/validate.py::v4_turn_rates

@code static_dynamic_obstacles/bluefin/validate.py::v5_path

@code static_dynamic_obstacles/bluefin/validate.py::v6_drift

**V4:** the distribution of yaw rate in free run against the measured one, by the two-sample
Kolmogorov–Smirnov distance (the largest gap between the two cumulative distributions).
**V5:** free-run path length against the measured. **V6:** the drift-angle distribution above
0.5 m/s. (V2 is the trajectory figure, in `figures.py`.)

@code static_dynamic_obstacles/bluefin/validate.py::main

Runs every test on both days and writes `validation.json`. The recorded holdout results
(`REPORT.md` section 6), heading error:

| Horizon | Freeze | Constant rate | v2 | v3 |
| --- | --- | --- | --- | --- |
| 1 s | 4.10° | 1.22° | 2.43° | 1.31° |
| 3 s | 12.87° | 10.04° | 9.40° | 7.90° |
| 10 s | 20.13° | 31.43° | 19.80° | 13.82° |
| free run | 22.94° | 30.32° | 33.17° | 23.53° |

v3 is better than v2 at every horizon in heading and position (3 s position 0.26 m against
0.50 m), better per run in 6 of 6 (p = 0.016), with turn-rate KS 0.171 against 0.243 and
free-run path-length error −0.79 m against −3.89 m. The review (`REVIEW.md` section 3) qualified
the report: at 2 s too a naive predictor beats v3, and v3's free-run heading (23.5°) is worse
than assuming the vessel never turns (22.9°).

---

## 9. The model file (`make_model.py`, `ship_model_v3.py`)

@code static_dynamic_obstacles/bluefin/make_model.py::fmt

@code static_dynamic_obstacles/bluefin/make_model.py::main

`ship_model_v3.py` is **generated**, not edited: `make_model.py` fills a template with the values
of `params_final.json` and the headline numbers of `validation.json`, so the model file has no
run-time dependency on the fit and its numbers cannot drift from the fit that produced them.

@code static_dynamic_obstacles/bluefin/ship_model_v3.py | # ------ | }

The identified parameters. `CI_LOW` and `CI_HIGH` below them hold the 90 % bootstrap intervals,
and `BOOTSTRAP` the 28 whole parameter vectors (one line each), in `PARAM_ORDER`. Some values sit
at a bound: `rud_rate` (about 3,000°/s, so the rate limit is inactive and the servo is the lag
and the delay), and `N_r` and `X_rr` near zero; `REPORT.md` section 8 advises against quoting
individual values, because correlated parameters trade off within the bootstrap.

@code static_dynamic_obstacles/bluefin/ship_model_v3.py::sample_params

A **new vessel for one training episode**:

$$\theta = \bar\theta + s\bigl(w\,\theta_i + (1 - w)\,\theta_k - \bar\theta\bigr) + \epsilon,\qquad w \sim \mathcal U(0, 1),\ \ \epsilon_j \sim \mathcal N\bigl(0, (0.05\,s\,\sigma_j)^2\bigr)$$

with $\theta_i, \theta_k$ two random bootstrap vectors, $\bar\theta$ and $\sigma_j$ the bootstrap
mean and standard deviation, $s$ the spread scale (1.0 in training), and each parameter kept on
the sign of its mean. Whole vectors are blended because `k_R`, `N_r` and `N_uv` all scale the yaw
response: independent draws would land off the solution and give vessels that are unstable or
turn the wrong way. Draws are not checked here; acceptance test A5 checks a sample.

@code static_dynamic_obstacles/bluefin/ship_model_v3.py::ShipModel

- `ShipModel(params)`: the identified parameters or a draw; the same interface as v2,
  `update(rpm, rud, dt)` returning the position change, heading and yaw rate.
- `_delayed_command`: the transport delay as a first-in-first-out queue of
  `round(rud_delay / dt)` commands, rebuilt when `dt` changes.
- `update`: the simulator percent is negated to the transmitted convention, turned into an angle,
  delayed, then one RK4 step.

`src/ship.py` wraps this class for training (sub-steps of at most 0.05 s, reverse braking,
cached parameters); its forward-thrust trajectories are bit-identical to this class
(`tests/test_vessel_model.py`).

---

## 10. The control-rate wrapper and the acceptance tests (`vessel_sim.py`, `acceptance.py`)

### 10.1 `VesselSim`

The report's wrapper at the deployment's 2 Hz control rate, reproducing the actuator and timing
the July bridge imposed: a 0.5 s control interval, the bridge's 50 %/s command rate limit, the
identified delay, and an observation one control step stale. The training environment does
**not** use it: `src/ship.py` steps the model inside `env.py`, with the rate limiter off, because
8 of the 19 July runs never had it and v3 predicts them as well (`REVIEW.md` section 8.4). The
acceptance tests use it.

@code static_dynamic_obstacles/bluefin/vessel_sim.py::VesselState

@code static_dynamic_obstacles/bluefin/vessel_sim.py::VesselSim

- `randomised`: a simulator with drawn parameters.
- `reset`: pose, speed and the last command; the observation buffer filled with the start state.
- `step(action)`: action in [−1, 1] to percent, rate-limited (at most 25 % per 0.5 s), then
  `control_dt / sub_dt` model updates.
- `observe` returns the state one step old; `truth` the current one.

@code static_dynamic_obstacles/bluefin/vessel_sim.py::turning_circle

20 s straight to reach cruise, then the helm held for 60 s: the settled speed, yaw rate, radius
(u/r, also in hull lengths) and the speed ratio to the straight run.

### 10.2 The seven checks

Each check corresponds to a failure that occurred while identifying the model and was silent: the
simulator kept producing numbers and a policy would quietly learn the artefact.

@code static_dynamic_obstacles/bluefin/acceptance.py::check

@code static_dynamic_obstacles/bluefin/acceptance.py::a1_bounded

**A1:** for helm −1 to 1 and rpm 6 to 24, 120 s held: every state finite, surge ≤ 4 m/s, sway
≤ 2.5 m/s, yaw rate ≤ 120°/s.

@code static_dynamic_obstacles/bluefin/acceptance.py::a2_steady_turn

**A2:** turn rate grows with helm (25–100 %), keeps one sign, a full-helm radius of 1–6 L and a
speed ratio of 0.4–0.95.

@code static_dynamic_obstacles/bluefin/acceptance.py::a3_timestep

**A3:** the trajectory under a sinusoidal helm agrees within 0.25 (m and °) at sub-steps of 0.01,
0.02 and 0.05 s. A 0.1 s step drifts about 0.5 m, which is why the simulator sub-steps.

@code static_dynamic_obstacles/bluefin/acceptance.py::a4_determinism

**A4:** two identical runs give identical results.

@code static_dynamic_obstacles/bluefin/acceptance.py::a5_randomisation

**A5:** 12 draws of `sample_params` (seed 0) each pass A1 to A3. Rerun whenever the scale
changes.

@code static_dynamic_obstacles/bluefin/acceptance.py::a6_field_regression

**A6:** `validation.json` still shows v3 better than v2 on the holdout (free-run and 10 s heading,
free-run position, turn-rate KS, path length), guarding against edits that undo the
identification.

@code static_dynamic_obstacles/bluefin/acceptance.py::a7_actuator_parity

**A7:** the wrapper's rate limit acts and can be switched off, the transport delay is non-zero,
and the observation is stale.

@code static_dynamic_obstacles/bluefin/acceptance.py::main

Runs all seven; the exit code is non-zero if any fails, so it can gate a training job.

---

## 11. Where the model is used

| Where | How |
| --- | --- |
| `src/ship.py` | imports `dynamics` and `ship_model_v3` from `bluefin/` (appended to the path, with a check that no other `dynamics` module shadows it); adds sub-steps of at most 0.05 s and reverse braking by operator splitting (`rl_policy_vessel_sensors.md`, section 4) |
| `src/env.py` | a new parameter set per episode from `sample_params` at `VESSEL_RANDOMISATION_SCALE` (1.0); the nominal hull for evaluation on the identified plant |
| `src/stopping.py`, safety layer | the identified model predicts braking paths and candidate commands (`safety_layer.md`) |
| `field_deployment/DYNAMIC/p3_bridge.py` | the stopping table `p3_stopping_profiles.pkl` is fingerprinted by hashing every `.py` and `.json` at the top level of `bluefin/`; editing any of them invalidates it, which is why `explain/` is a subfolder |
| `field_deployment/DYNAMIC/trial_analysis/` | `open_loop.py` and `twin.py` (claim C-18) run logged commands and twins through the training model and a calibrated fit; `coverage.py` (C-19) draws 2,000 vessels exactly as training does (`field_trial_analysis.md`) |

---

## 12. Refit v4 (`refit_v4/refit_v4.py`)

`REVIEW.md` found three training segments ending in seconds of motion against the heading: the
vessel being hauled back (on `trial_2` the bridge's display shows −0.60 m/s surge while forward
thrust is commanded), and `N_uv` within 2 % of its lower bound. The refit trims those windows by
a rule fixed in advance, widens the `N_uv` bound, and otherwise repeats `fit_final.py`.

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py | DATA_DIR | N_BOOT =

The data folder, the output folder per variant, the trim rule's constants (a step of at least
0.15 m, three in a row), the **adoption tolerance** (5 %), the widened `N_uv` bound, and variant
"b", added **after** variant "a" failed, with `N_rr` fixed at zero as `fit_final.py` documents.

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::against_heading_start

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::trim

A pose step is **against the heading** when it covers at least 0.15 m with a course more than 90°
from the mid-step heading. Three in a row mark motion the vessel cannot produce (the bridge clips
propulsion at zero, so it cannot reverse under its own power), and the run is cut there. The rule
fired on exactly the three suspect segments, all at 18.5 s, and on nothing in the holdout.

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::datasets

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::fit_once

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::cmd_dry

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::cmd_fit

`dry` reports the trims and times one evaluation; `fit` runs three starts (physics anchor, v3,
random; 110 generations of 48) and 28 bootstrap resamples polished from the best, and writes
`params_v4.json`.

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::naive_rms

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::metrics

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::sample_from

@code static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py::cmd_report

The adoption decision, fixed before the fit: v4 replaces v3 only if, on the untrimmed holdout,
none of free-run heading, 10 s heading, free-run position, turn-rate KS and mean absolute
path-length error is more than 5 % worse than v3's, **and** A1 to A3 pass on v4 and on 12 draws of
its bootstrap (A5). `sample_from` is `sample_params` over any bootstrap.

**Outcome** (`REVIEW.md` sections 8.2 and 8.3): v4 improved every windowed horizon from 2 s and
position, but only 11 of 12 draws were usable, with six parameters within 3 % of a bound. v4b
(post hoc) was the first model to beat the freeze baseline in free run (21.1°), but its
path-length error was 37 % worse than v3's, beyond tolerance, and again 11 of 12 draws passed.
**Neither was adopted; the simulator keeps v3.** What the refit showed: removing 41 samples moved
the yaw and actuator parameters by more than their own bootstrap intervals, so the identification
is not robust to data selection, and the calibration sessions' servo steps and turning circles
are what separate the traded terms.

---

## 13. The February 2026 logs (`feb2026/`)

The February runs were driven by radio control in the basin: settled full-rudder turns, crash
stops under reverse throttle and coast-downs, the regimes the July data lacks. They test v3 where
its behaviour came from priors.

### 13.1 Reading the logs (`feb_logs.py`)

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py | HERE = os | _RE_LIDAR

The data folder (`field_deployment/STATIC/data/test_1.log` … `test_4.log`), the receiver's
neutral and end values, and the line patterns. The receiver channels, established from the logs:
**S1 is the throttle** (neutral 1511 µs, reverse below) and **S2 the rudder** (neutral 1467,
ends 1000 and 1967), the reverse of what the `log_parser.py` docstring said.

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::load

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::kinematics

Pose at 10 Hz and receiver samples at about 1 Hz; then a uniform 0.1 s grid with Savitzky–Golay
derivatives (a quadratic fitted over 11 samples): velocities, yaw rate, body-frame surge and sway,
course and drift, with the receiver channels held onto the grid.

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::zoh

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::rudder_cmd_from_s2

S2 to the transmitted `$CMD` percent, **assuming** the receiver's end points equal ±100 % of
`$CMD`. The logs cannot establish this; the vessel program's mapping from `$CMD` to pulse width
decides it.

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::ThrottleMap

S1 to an equivalent rpm unit through the measured straight-line speed and the identified surge
balance (0.0930 m/s per rpm unit); well below neutral, −24 (full reverse).

@code static_dynamic_obstacles/bluefin/feb2026/feb_logs.py::as_run

A segment as a July-style `Run` at 2 Hz, so the July replay machinery applies.

### 13.2 The analysis (`feb_analysis.py`)

Eight sections, written to `feb_analysis.txt`: inventory; which channel is which; throttle to
speed; settled full-rudder turns, measured and on v3 at the same speed; crash stops; yaw decay
after centring the rudder; coast-downs; and a windowed replay of the forward segments (the July V1
test on February data). The measurement functions:

@code static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py::kasa

An algebraic least-squares circle fit through the track: the turning radius.

@code static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py::measure_turns

Segments with S2 held at an end point, the first 2 s dropped, at speed: mean speed, yaw rate,
radius (u/r and the circle fit for at least half a turn) and drift.

@code static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py::measure_stops

A receiver sample below 1300 µs after one at neutral or above, at more than 0.6 m/s. The reverse
force is taken only where reverse is certain:

$$F = m_{11}\,\frac{u_a - u_b}{t_b - t_a} - \overline{X_{uu}u^2}$$

then the time to stop, the head reach (distance along the initial heading) and the heading
change.

@code static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py::model_stop

The same stop on the model: settled at the measured speed (in a full-helm turn if the stop began
in one), then the rudder centred and a reverse force F.

@code static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py::replay_pop

As `simulate_pop`, but each run starts from its measured state (the February segments start
under way; the July runs start from rest).

**Findings** (`REPORT_FEB2026.md` section 1): v3 turns too slowly at full helm, by 2.2 (port)
and 1.4 (starboard) in yaw rate at the same speed (radius 5.3 m against 2.4 and 3.9 m), if a full
receiver deflection equals ±100 % `$CMD`. The real vessel almost stops turning when it stops (0.6–2.9°/s left), where v3 keeps
about 10°/s at zero surge (no yaw damping without speed). Reverse thrust exists: 15–19 N at full
reverse, 0.26 of v3's forward T(24), the weak end of the safety layer's braking bracket. The pose
behaves as a point near the bow.

### 13.3 The analysis refit v3f (`refit_feb.py`) and the July full commands

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py | OUT = os | I_NRR, I_YVV

An **analysis model**, not a training plant: only the turn-regime parameters are free
(`X_vv`, `X_rr`, `X_delta`, `Y_v`, `Y_vv`, `k_R`, `k_race`, `N_r`, `N_uv`); thrust, surge drag
and the actuator stay at v3. `N_rr` is **tied** to `Y_vv` by strip theory,
$N_{rr} = Y_{vv}L^3/32$, the yaw moment of the same cross-flow drag, which gives a yaw damping
that does not vanish with speed. `W_FEB` makes the two data sets weigh the same at the v3
solution.

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::tie

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::datasets

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::feb_objective

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::structural

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::make_objective

@code static_dynamic_obstacles/bluefin/feb2026/refit_feb.py::cmd_fit

The objective: v3's pooled July objective without its steady-turn bands (the February turns
replace them), plus the February 3 s and 10 s windowed errors, plus the two structural priors
(one turn sign, turn rate growing with helm) as a constraint. Two starts (v3 and random), each
evolution then polish.

**Outcome:** v3f predicts the July holdout better than v3 from 2 s to 10 s (6.48° against 7.90°
at 3 s) but worse at 1 s and in free run, and worse than v4b from 2 s. It is a sensitivity
bracket for the sim-to-field comparison, loaded only through `ship.ShipModel(params=...)`.

@code static_dynamic_obstacles/bluefin/feb2026/july_full_command.py::main

The comparison point for the February turns: the yaw rate July reached while the transmitted
rudder was held near ±100 %. If a full receiver deflection and a ±100 % `$CMD` moved the rudder
equally, these should be of the February size, allowing for the July holds being short.

---

## 14. Derived numbers and figures (`explain/explain_numbers.py`, `figures.py`)

@code static_dynamic_obstacles/bluefin/explain/explain_numbers.py::forces

Every force and moment component at a state, exactly as `derivatives` computes them, so the
steady-turn force balance can be printed term by term.

`explain_numbers.py` (output in `explain_numbers.txt`) derives the numbers `MODEL_EXPLAINED.md`
quotes from the frozen model: the mass matrix and Coriolis coefficients, the rudder geometry and
lever arm, the equivalent nondimensional (MMG) derivatives, steady speeds, the force balance in a
full-helm turn with its drift angle at midship and at the bow, a first-order Nomoto fit of the yaw
response at cruise, the yaw decay with the rudder centred, and the bootstrap spread of the
randomisation. It sits in a subfolder so that it does not change the bridge's stopping-table
fingerprint.

`figures.py` draws the report's five figures: free-run trajectories, heading against time, error
against horizon, the turn-rate distributions and the bootstrap spread (`fig1` … `fig5`).

---

## 15. Known limits

From `MODEL_EXPLAINED.md` section 10, `REPORT.md` section 11 and `REPORT_FEB2026.md`:

| Limit | Consequence | What settles it |
| --- | --- | --- |
| Sustained turns from priors | the full-helm turn (about 5.3 m, 10°/s at rpm 12) is assumed; February measured 2.4 and 3.9 m | turning circles (S1-D) |
| Square-law thrust | speeds at rpm other than 12 are extrapolated; February's full throttle reached 1.56 m/s against v3's 2.23 | an rpm sweep (S1-C) |
| Reverse braking assumed in `src/ship.py` | the emergency stop's distance | crash stops (S1-C2) |
| No yaw damping at zero surge | the model keeps spinning after a stop from a turn | crash stops from turns |
| Lumped actuator | delay, lag and rate limit trade off; `rud_delay` 0.73 s is an effective delay | servo steps with an independent rudder angle (S1-B) |
| Pose reference point | if the pose belongs to the LiDAR, 0.86 m forward, the identified sway is that of a point near the bow | the pose reference point |
| One day's bootstrap | the randomisation is narrower than the true uncertainty | a second day's data |
| Not robust to data selection | refit v4 moved yaw and actuator parameters beyond their intervals | calibration data that separates them |

`CALIBRATION_FIT_INPUTS.md` records what the calibration-session fit must read: the November log
formats (pose layout, the vessel's IMU and servo lines) differ from July's `#ACTION` records.

---

## 16. Glossary

| Term | Meaning |
| --- | --- |
| 3-DOF | three degrees of freedom: surge, sway, yaw; heave, roll and pitch are ignored |
| surge, sway, yaw rate | forward speed, sideways speed (positive to starboard), rate of turn |
| MMG | the Japanese "Manoeuvring Modelling Group" model structure: hull, propeller and rudder forces added separately |
| added mass | the water a hull must accelerate with it, which adds to its effective mass |
| Coriolis terms, Munk moment | forces that appear because the equations are written in the turning body frame; the Munk moment turns a hull moving at a drift angle further across the flow |
| drift angle | course over ground minus heading |
| transport delay | a pure time shift between command and response |
| first-order lag | a response that closes a fixed fraction of the gap to the command per unit time (time constant τ) |
| RK4 | classical fourth-order Runge–Kutta integration |
| free run, windowed replay | open-loop simulation of a whole run; simulation reset to the measurement every H seconds |
| holdout | data kept out of the fit and used only to check it (here the whole 2026-07-03 session) |
| differential evolution | a population-based global optimiser that builds trial vectors from differences of members |
| run-level bootstrap | refitting on runs resampled with replacement; the spread of the refits estimates the parameter uncertainty |
| priors | expected behaviour imposed where the data says nothing (here, steady turns) |
| KS distance | Kolmogorov–Smirnov: the largest gap between two cumulative distributions |
| Wilcoxon signed-rank test | a paired test on the ranks of the differences |
| domain randomisation | training on vessels drawn from the identified uncertainty, so the policy does not over-fit one estimate |
| v2, v3, v4, v4b, v3f | the Paper 2 model; the identified training plant; the two refits not adopted; the February analysis candidate |
