# RL policy: constants, the frozen baseline and the propulsion stage

Code reference for the files that fix every number of the Paper 3 formulation:

- `static_dynamic_obstacles/src/constants.py`: every constant, in one file;
- `static_dynamic_obstacles/src/baseline_config.py`: freezes the formulation and checks code and
  runs against it;
- `static_dynamic_obstacles/src/curriculum.py`: sets the propulsion stage.

The other `rl_policy_*.md` documents describe the modules that consume these values.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Hold every value of the formulation in one place, and stop a run whose code differs from it. |
| **Input** | `configs/baseline_v3.json`, the frozen configuration |
| **Output** | constants that every other module imports |
| **Run** | `python src/baseline_config.py --check` (from `static_dynamic_obstacles/`) |
| **Read first** | nothing; this is the first document |
| **Read next** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) |

## Contents

1. Purpose and conventions
2. `constants.py`, section by section
   - 2.1 Vessel reference lengths
   - 2.2 Simulation rate and workspace
   - 2.3 Actuation, the emergency stop and plant randomisation
   - 2.4 The reference speed `U_REF`
   - 2.5 Raw LiDAR
   - 2.6 Sector pooling
   - 2.7 Boundary branch
   - 2.8 Target tracking
   - 2.9 Ship domain
   - 2.10 Collision risk index
   - 2.11 Encounter classifier
   - 2.12 Target slot and observation scales
   - 2.13 Policy architecture
   - 2.14 Reward
   - 2.15 Static obstacles
   - 2.16 Dynamic target
   - 2.17 Corridor
   - 2.18 Scenario generator and curriculum
   - 2.19 Evaluation suite
3. `curriculum.py`: the propulsion stage
4. `baseline_config.py`: the frozen formulation
5. Glossary

---

## 1. Purpose and conventions

`constants.py` is the **single source of truth** for the formulation. No other module may contain a
"magic number": a value used anywhere in perception, reward, scenario generation or evaluation is
named here and imported. A value that is not yet final carries a `TODO(...)` marker naming the
planning document that owns it (`TODO(05)` for the vessel-model and sim-to-real work, and so on).

Two conventions run through the file:

- **Durations, not step counts.** The simulator decides at 2 Hz (0.5 s per step), but several
  specifications were written at 10 Hz. Every step count is therefore derived from a duration with
  `steps_for(seconds)`, and every per-step reward weight is scaled by `REWARD_DT_SCALE`. Each term
  keeps its per-second rate whatever the step length.
- **Derived, not written down.** Wherever a value follows from others (a speed scale from the
  cruise speed, a threshold from the ship domain), it is computed in the file. Changing the
  underlying value then updates everything that depends on it.

Units: metres, seconds, degrees, m/s, unless stated otherwise. Positive rudder turns to starboard.
Headings are degrees clockwise from +y.

The literature behind several values:

- Waltz & Okhrin (2023), *Neural Networks* 165:634–653: the collision risk index and the
  encounter-class thresholds;
- Chun et al.: the ship-domain proportions, compressed here for confined water;
- the planning documents of this project (01 perception, 02 reward and COLREGs, 03/04 scenarios,
  05 vessel model and sim-to-real), cited in the comments as "01 section 4" and so on.

---

## 2. `constants.py`, section by section

### 2.1 Vessel reference lengths

@code static_dynamic_obstacles/src/constants.py | from __future__ | BREADTH =

| Name | Value | Meaning |
| --- | --- | --- |
| `LOA` | 1.725 m | length overall, from `ship.py`; used for the collision hull and the LiDAR mount |
| `LBP` | 1.57 m | length between perpendiculars; the unit for ship-domain and risk scaling, as in the literature |
| `BREADTH` | 0.50 m | hull breadth; the unit in which channel widths are expressed (10 m = 20 B) |

The hull dynamics and the collision hull live in `ship.py` (`rl_policy_vessel_sensors.md`).

### 2.2 Simulation rate and workspace

@code static_dynamic_obstacles/src/constants.py | # --- 2. | PHYSICS_DT

| Name | Value | Meaning |
| --- | --- | --- |
| `OBSERVATION_SCHEMA_VERSION` | `a25-v3-context` | the observation layout a checkpoint was trained against; a checkpoint with another schema cannot be loaded |
| `UPDATE_RATE` | 0.5 s | the decision period (2 Hz), equal to the vessel's measured LiDAR rate (median 0.500 s over 1,085 July frames) |
| `DESIGN_DT` | 0.1 s | the step length the specifications were written for |
| `PHYSICS_DT` | 0.1 s | collision is tested every 0.1 s inside a decision step; otherwise hulls could pass through each other between decisions (up to 1.3 m of closing per step) |

- `steps_for(seconds)` converts a duration into a whole number of decision steps, at least one.
- `discount(γ)` converts a discount factor chosen at 10 Hz to the same time horizon at 2 Hz:
  $\gamma_{2\,Hz} = \gamma_{10\,Hz}^{\,0.5/0.1}$. A γ of 0.99 per 0.1 s is a horizon of about 10 s.
  Kept at 0.99 per 0.5 s step, the horizon would grow to 50 s.

@code static_dynamic_obstacles/src/constants.py | # Long enough | MAP_HEIGHT

| Name | Value | Meaning |
| --- | --- | --- |
| `MAX_EPISODE_STEPS` | 180 | the episode cap, 90 s. It is long enough that a lawful Rule 8(e) slowdown (0.2 m/s for 20 s or more) never turns into a time-out |
| `RENDER_FPS`, `RENDER_SCALE` | 2, 25 px/m | display only |
| `MAP_WIDTH`, `MAP_HEIGHT` | 10 m, 25 m | the workspace, equal to the basin, so every simulated geometry can be reproduced on the water |

@code static_dynamic_obstacles/src/constants.py | CORRIDOR_WIDTHS_M | OVERTAKING_PRUDENCE

| Name | Value | Meaning |
| --- | --- | --- |
| `CORRIDOR_WIDTHS_M` | 10 … 3.5 m | the channel widths of the width study (Study 1), from 20 to 7 breadths |
| `HEAD_ON_WALL_CLEARANCE` | 0.65 m | clearance kept to each wall (`c_wall`); provisional, to be measured |
| `OVERTAKING_PRUDENCE` | 1.15 | a pass that only just fits is not attempted: the geometric width is enlarged by 15 % |

`predicted_thresholds()` computes, for each encounter class, the channel width below which the
COLREGs-compliant manoeuvre no longer fits. It is derived from the required separation
$d_{req} = 2\,d_{abeam}$ (two vessels abeam), the wall clearance and the breadth:

| Class | Width needed |
| --- | --- |
| crossing | $2(d_{req} + c_{wall} + B/2)$ |
| head-on, target on the centreline | $2 d_{req} + 2 c_{wall}$ (the own ship makes the whole separation) |
| head-on, compliant target | $d_{req} + 2 c_{wall}$ |
| overtaking | prudence × $(d_{req} + 2 c_{wall} + B)$ |

It is a function rather than a list because every input will move when the turning circle is
measured. `widths_in_breadths()` expresses the widths in hull breadths.

@code static_dynamic_obstacles/src/constants.py | # Reference | GOAL_CTE_RADIUS

| Name | Value | Meaning |
| --- | --- | --- |
| `PATH_MODE`, `CURVE_PROB` | straight, 0 | reference paths are straight |
| `LOOKAHEAD_FRACTION` | 0.25 | where along the path the look-ahead point sits |
| `CURVATURE_EPS` | 10⁻⁴ 1/m | curvature below this reads as straight; float32 path points leave about 2·10⁻⁵ of noise |
| `VERTICAL_PATH_PROB`, `START_Y`, `GOAL_Y_MARGIN`, `START_X_MARGIN_*` | | where legs start and end in the basin |
| `GOAL_RADIUS` | 0.5 m | reaching within this of the goal point counts |
| `GOAL_ALONG_DIST`, `GOAL_CTE_RADIUS` | 1.25 m, 1.60 m | or: within 1.25 m of the path's end along it and within 1.60 m across it |

### 2.3 Actuation, the emergency stop and plant randomisation

@code static_dynamic_obstacles/src/constants.py | # --- 3. | RUDDER_COMMAND_LIMIT

The action is `[rudder, throttle]`, both in [−1, 1].

| Name | Value | Meaning |
| --- | --- | --- |
| `CRUISE_RPM` | 6 rpm units | the cruise setting; 0.558 m/s on the identified hull |
| `FIXED_RPM` | False | the throttle action is live |
| `RPM_STAGES` | stages 1–4 | (delta, floor, ceiling) of the propulsion range per curriculum stage, scaled to cruise 6. **Stage 4 is 0 to 12**: from stopped to twice cruise. The deployed policy runs at stage 4 |
| `RPM_DELTA`, `RPM_FLOOR`, `RPM_CEIL` | stage 1 values | rebound at run time by `curriculum.apply_stage` |
| `REVERSE_AVAILABLE` | False | the action space is forward-only; astern exists only through the emergency stop |
| `RUDDER_COMMAND_LIMIT` | False | no rudder rate limiter. The identified model predicts unlimited commands at least as well, and the bridge must agree |

Propulsion command = cruise + delta × throttle, clipped to [floor, ceiling].

@code static_dynamic_obstacles/src/constants.py | # --- Emergency | ESTOP_MAX_BRAKE_S

| Name | Value | Meaning |
| --- | --- | --- |
| `EMERGENCY_STOP_ENABLED` | True | the stop latch (`emergency_stop.py`) exists in the environment |
| `ESTOP_TRIGGER` | `supervisor` | the latch fires automatically when a give-way encounter is in extremis and the compliant turn is inadmissible. It was briefly `manual` while the tracker produced phantom vessels |
| `ESTOP_STOP_SPEED` | 0.05 m/s | speed counted as stopped |
| `ESTOP_MIN_HOLD_S`, `ESTOP_MAX_HOLD_S` | 2 s, 10 s | the shortest hold before release, and the unconditional release |
| `ESTOP_MAX_BRAKE_S` | 8 s | full astern for at most this long |

@code static_dynamic_obstacles/src/constants.py | # --- Plant | POSE_STALE_PROB

| Name | Value | Meaning |
| --- | --- | --- |
| `VESSEL_RANDOMISATION_SCALE` | 1.0 | each training episode's hull is a blend of two of the 28 bootstrap parameter vectors of the identification, at this spread; `None` gives the nominal hull |
| `DEPLOYED_DECISION_DT` | 0.5 s | the bridge's measured decision interval; asserted equal to `UPDATE_RATE` |
| `MEASURED_POSE_STALE_PROB` | 0.408 | the July bridge's share of frames computed with the previous pose (443 of 1,085) |
| `POSE_STALE_PROB` | 0 | the default, now that the bridge waits for each frame's pose (`PoseSync`) |

### 2.4 The reference speed `U_REF`

@code static_dynamic_obstacles/src/constants.py | # --- U_REF | }

| Name | Value | Meaning |
| --- | --- | --- |
| `U_REF_LOG_MEDIAN` | 1.14 m/s | median speed over ground at 12 rpm units in 18 field logs, a check on the hull fit |
| `U_REF` | 0.558 m/s | **the** reference speed: the identified hull's steady speed at `CRUISE_RPM`. Every speed scale, time window and spawn geometry is derived from it |
| `U_CRUISE`, `U_NOM` | = `U_REF` | other names kept for readability |
| `GRAVITY` | 9.81 m/s² | |

- `froude(speed, length)` gives the Froude number $Fr = U / \sqrt{g L_{pp}}$, the scale-free speed
  (0.14 at cruise).
- `full_scale(λ)` gives the full-scale equivalents at geometric scale λ. Speeds and times scale
  with √λ, lengths with λ. At λ = 50 the Bluefin is a 78.5 m vessel in a 175–500 m fairway.

### 2.5 Raw LiDAR

@code static_dynamic_obstacles/src/constants.py | # --- 4. | LIDAR_AFT_MASK_HALF_DEG

| Name | Value | Meaning |
| --- | --- | --- |
| `LIDAR_BEAMS`, `LIDAR_SWATH` | 720, 360° | the sensor's beams over a full turn |
| `LIDAR_BEAM_RES_DEG` | 0.5° | angle between beams |
| `LIDAR_RANGE` | 16 m | maximum range; "no return" reads as this |
| `LIDAR_MIN_RANGE` | 1.0 m | the sensor returns nothing closer: a dead zone modelled in simulation |
| `LIDAR_DROPOUT_P`, `LIDAR_NO_RETURN_GRAZING_DEG` | 0 | per-beam dropout and grazing-angle loss; not yet measured |
| `LIDAR_AFT_MASK_HALF_DEG` | 0 | a blind arc astern, if the mount has one; not yet measured |

### 2.6 Sector pooling

@code static_dynamic_obstacles/src/constants.py | # --- 5. | assert np

The 720 beams are pooled into **27 sectors** covering ±135° about the bow (the aft 90° is left to
the tracker). The sectors are narrow ahead and wide on the quarters:

| Band | Sector width | Sectors |
| --- | --- | --- |
| −135° to −90° (port outer) | 22.5° | 2 |
| −90° to −45° (port mid) | 11.25° | 4 |
| −45° to +45° (bow) | 6° | 15 |
| +45° to +90° (starboard mid) | 11.25° | 4 |
| +90° to +135° (starboard outer) | 22.5° | 2 |

`sector_edges()` builds the 28 edges from this table, so the allocation has one definition. The
`assert` lines check at import time that there are exactly 27 sectors spanning ±135° in increasing
order. `FEASIBILITY_SAFE_WIDTH_MARGIN` (0.15 m, the hull margin) widens the vessel for the
pooling's feasibility test.

### 2.7 Boundary branch

@code static_dynamic_obstacles/src/constants.py | # --- 6. | BOUNDARY_POSE_NOISE_WALK

The channel boundary is often invisible to a LiDAR (a depth contour, a buoyed line). The policy
therefore receives 7 **virtual rays** cast against the known boundary polygon from the estimated
pose.

| Name | Value | Meaning |
| --- | --- | --- |
| `BOUNDARY_BEARINGS_DEG` | −90° … +90° every 30° | the seven ray bearings relative to the bow |
| `BOUNDARY_MAX_RANGE` | 16 m | same normaliser as the LiDAR sectors |
| `BOUNDARY_GATE_MARGIN` | 0.30 m | LiDAR returns beyond the boundary plus this margin are removed before tracking (walls, people on deck) |
| `BOUNDARY_POSE_NOISE_XY`, `_HEADING_DEG` | 0.03 m, 0.2° | pose noise added to the virtual rays in training, from the vessel's 0.1 m / 0.1° quantisation |
| `BOUNDARY_POSE_NOISE_WALK` | 0 | no drift: scan-to-map localisation does not drift |

### 2.8 Target tracking

@code static_dynamic_obstacles/src/constants.py | # --- 7. | DYNAMIC_SPEED_OFF

| Name | Value | Meaning |
| --- | --- | --- |
| `CLUSTER_EPS` | 0.35 m | returns closer than this join one cluster |
| `CLUSTER_MIN_POINTS` | 4 | smaller clusters are ignored (a rope gives 1–2 returns) |
| `TRACK_GATE_DIST` | 0.70 m | a cluster within this of a track's prediction updates it: 2.5 × the distance covered at cruise in one step |
| `TRACK_MAX_MISSES` | 3 | updates missed (1.5 s) before a track is dropped |
| `TRACK_MIN_HITS` | 2 | updates before a track is confirmed: the fewest that give a velocity |
| `KF_PROCESS_NOISE_ACCEL`, `KF_MEAS_NOISE_POS`, `KF_INIT_VEL_VAR` | 0.10 m/s², 0.05 m, 0.5 (m/s)² | the constant-velocity Kalman filter's noise settings |
| `TRACK_MEASUREMENT` | `centroid` | the filter is fed the mean of the cluster's returns; a hull fit was tried and rejected (worse course at 6–9 m) |
| `TRACK_FIT_*` | | settings of the hull fit, kept for diagnostics |
| `STOP_TEST_USES_HULL_FIT`, `STOP_TEST_FIT_RANGE_M` | False, 4 m | the stop test uses the centroid |
| `DYNAMIC_SPEED_ON`, `_OFF` | 0.15, 0.08 m/s | the old speed-based static/dynamic split, with hysteresis |

@code static_dynamic_obstacles/src/constants.py | # --- classify | DYNAMIC_HOLD_STEPS

**The free-space motion classifier.** A track counts as moving only when it violates free space:

- **appear:** a return now where, 2 s ago, a ray passed through with room to spare;
- **vacate:** a return 2 s ago where a ray now passes through.

A static surface can do neither from any viewpoint, so centroid sliding (the visible face changing
as the own ship passes) no longer creates phantom vessels.

| Name | Value | Meaning |
| --- | --- | --- |
| `MOTION_CLASSIFIER` | `free_space` | the classifier in use |
| `MOTION_WINDOW_S`, `_STEPS` | 2 s, 4 | the look-back window |
| `MOTION_PASS_TOL_M` | 0.25 m | how clearly a ray must pass a point; at least $5\sqrt{2}\,\sigma_p$ |
| `MOTION_EXPLAIN_M` | 0.30 m | a return this close to the point "explains" it |
| `MOTION_MIN_POINTS`, `MOTION_MIN_FRAC` | 3, 10 % | violations needed in one update |
| `DYNAMIC_PROMOTE_STEPS`, `_DEMOTE_STEPS` | 2, 4 | 0.8 s of evidence to promote, 2 s without to demote |

@code static_dynamic_obstacles/src/constants.py | # --- Study | EGO_YAW_RATE_NOISE_DPS

| Name | Value | Meaning |
| --- | --- | --- |
| `DETECTION_DROPOUT_P`, `TRACK_VELOCITY_NOISE` | 0 | degradation axes for the robustness study (Study 2) |
| `EGO_SPEED_NOISE` | 0.05 m/s | noise on the measured surge and sway in training |
| `EGO_YAW_RATE_NOISE_DPS` | 1.0°/s | noise on the measured yaw rate |

### 2.9 Ship domain

@code static_dynamic_obstacles/src/constants.py | # --- 8. | PREDICTED_THRESHOLDS_M

The **ship domain** is the area around the own ship that another vessel should not enter.

| Name | Value | Meaning |
| --- | --- | --- |
| `DOMAIN_ABEAM_FLOOR` | 1.25 m | the smallest abeam extent: the sensor's 1 m dead zone plus half a breadth. A smaller domain would lie inside the blind zone, and the reward could not be learned from what the sensor sees |
| `DOMAIN_FORE`, `DOMAIN_AFT` | 3.14 m, 1.57 m | 2 Lpp ahead, 1 Lpp astern (provisional) |
| `DOMAIN_LATERAL` | 1.25 m | max(0.75 Lpp, floor); the floor binds |
| `DOMAIN_RADIUS_DCPA` | 1.25 m | the observation's unit for distance at closest approach |
| `PREDICTED_THRESHOLDS_M` | | `predicted_thresholds()` at this domain |

`check_domain(d)` returns the problems with a proposed abeam extent instead of raising, so candidate
domains can be screened in a loop.

### 2.10 Collision risk index

@code static_dynamic_obstacles/src/constants.py | # --- 9. | CRI_BOW_CROSSING_HALF_DEG

The collision risk (CR) feature follows Waltz & Okhrin. It is 1 inside the ship domain, otherwise
$\max(CR_{CPA}, CR_{ED})$. Their scales, re-derived in ship lengths, would exceed the 16 m sensor
horizon, so they are anchored to the horizon instead. The observation uses these values; the reward
does not.

| Name | Value | Meaning |
| --- | --- | --- |
| `CRI_DCPA_SCALE` | 4 m | decay of risk with distance at closest approach |
| `CRI_TCPA_SCALE_BEFORE`, `_AFTER` | 20 s, 6 s | decay with time to closest approach, before and after it: risk falls quickly once the approach is past |
| `CRI_ED_SCALE` | 5 m | plain distance risk, for near-parallel tracks where CPA-based risk fails |
| `CRI_BOW_CROSSING_GAIN`, `_HALF_DEG` | 1.3, 45° | extra risk when the own ship would cross the target's bow |

### 2.11 Encounter classifier

@code static_dynamic_obstacles/src/constants.py | # Thresholds of Waltz | assert N_ENCOUNTER_CLASSES

The classifier uses two angles: α, the bearing of the target from the own ship, and CT, the angle
between the two headings.

| Name | Value | Meaning |
| --- | --- | --- |
| `HEAD_ON_BEARING_HALF_DEG`, `HEAD_ON_CT_HALF_DEG` | 10° | head-on band (widened from the source's 5°, so heading noise does not flip the class) |
| `CROSSING_STBD_MAX_DEG`, `CROSSING_PORT_MIN_DEG` | 112.5°, 247.5° | sector edges (22.5° abaft the beam, as in the COLREGs) |
| `OVERTAKING_CT_HALF_DEG` | 67.5° | heading band for overtaking |
| `BEING_OVERTAKEN_BEARING_MIN/MAX_DEG` | 112.5°, 247.5° | the stern arc |
| `BEING_OVERTAKEN_SPEED_MARGIN` | 0.15 U_REF | the target must be this much faster |
| `ENCOUNTER_HOLD_STEPS` | 2 | a new class must persist 0.8 s |
| `ENCOUNTER_BEARING_HYSTERESIS_DEG` | 3° | band around every threshold |
| `ENCOUNTER_CLASSES` | none, head_on, crossing, overtaking, being_overtaken | the frozen order of the one-hot encoding; every checkpoint depends on it |

Port and starboard crossings are one class: under Rule 9(b) the own ship gives way either way. The
side is still computed for the reward.

### 2.12 Target slot and observation scales

@code static_dynamic_obstacles/src/constants.py | # --- 11 | DCPA_CLIP_DOMAINS

| Name | Value | Meaning |
| --- | --- | --- |
| `N_MAX_TARGETS` | 1 | one target slot; kept as a parameter for a multi-vessel extension |
| `TARGET_FEATURES` | 16 | 15 features and a presence bit |
| `D_SCALE` | 16 m | distances are divided by the sensor horizon |
| `TCPA_CLIP` | 40 s | time to closest approach is clipped here; beyond 30 s nothing is actionable |
| `SPEED_SCALE` | 2 U_REF | speeds are divided by twice cruise |
| `DCPA_CLIP_DOMAINS` | 12.8 | distance at closest approach, in domain radii, clipped at the sensor horizon |

### 2.13 Policy architecture

@code static_dynamic_obstacles/src/constants.py | # --- 12 | USE_RECURRENCE

The observation branches are concatenated into the policy network. The encoder sizes are kept for a
multi-target extension. `USE_RECURRENCE = False`: the main policy is feedforward, so that the
perception contribution is not confounded with memory. Recurrence appears only in the RecurrentPPO
comparator.

### 2.14 Reward

The reward has eight dense terms and three terminal payoffs. Every dense term is normalised to
[−1, 0] (progress to [−1, +1]) before weighting, so **each weight is that term's largest possible
contribution per step**, and the priority order holds by construction.

@code static_dynamic_obstacles/src/constants.py | # --- 13 | R_ESTOP =

| Name | Value | Meaning |
| --- | --- | --- |
| `R_COLLISION` | −300 | collision; large enough that a COLREGs-compliant collision is worse than a non-compliant near-miss |
| `R_GOAL` | +100 | goal reached |
| `R_TIMEOUT` | 0 | **must be zero**: at the step limit the episode is *truncated* and its value bootstrapped, so running out of time is not catastrophic and loitering earns nothing |
| `R_ESTOP` | −20 | once per emergency stop: far better than a collision, never free |

@code static_dynamic_obstacles/src/constants.py | # --- 13.1 | MAX_ENCOUNTER_STEPS

The priority order of the weights:

$$\text{collision} \gg w_{bnd} > w_{dom} > w_{obs} > w_{col} > w_{pf} > w_{prog} > w_{smooth} > w_{exist}$$

| Weight | Per 0.1 s | Per 0.5 s step | Term |
| --- | --- | --- | --- |
| `W_BND` | 3.00 | 15.0 | channel boundary |
| `W_DOM` | 2.50 | 12.5 | target inside the ship domain |
| `W_OBS` | 2.20 | 11.0 | static obstacle proximity |
| `W_COL` | 1.80 | 9.0 | COLREGs violations (group, clipped) |
| `W_PF` | 0.60 | 3.0 | path following |
| `W_PROG` | 0.30 | 1.5 | progress |
| `W_SMOOTH` | 0.10 | 0.5 | action smoothness |
| `W_EXIST` | 0.05 | 0.25 | existence cost per step |

`REWARD_DT_SCALE = 5` converts the 10 Hz weights to the 2 Hz step. `MAX_ENCOUNTER_STEPS` (20 steps,
10 s) is the encounter length that the ordering check
$|R_{collision}| > w_{col} \times 20$ guards.

@code static_dynamic_obstacles/src/constants.py | # --- 13.2 | PF_OVERSPEED_SPAN

| Name | Value | Meaning |
| --- | --- | --- |
| `PF_GAMMA_E` | 4.0 | cross-track decay, on the error divided by the **local half-width**, so the gradient is the same in every channel width |
| `PF_W_E`, `PF_OMEGA_LA` | 0.70, 0.25 | weighting of cross-track against course error, and the look-ahead share |
| `U_REF_SLOW_FACTOR` | 0.40 | when a give-way vessel cannot turn lawfully, the speed reference drops to 40 %, so slowing under Rule 8(e) is not penalised |
| `PF_OVERSPEED_TOL`, `_SPAN` | 0.20, 0.50 | the speed gate falls from 1.2 to 1.7 × U_REF; at 1.9 × cruise the path term is fully negative, so speeding is not free |

@code static_dynamic_obstacles/src/constants.py | # --- 13.3 | OBS_SWATH_HALF_DEG

| Name | Value | Meaning |
| --- | --- | --- |
| `D_SAFE` | 0.35 m | where the boundary penalty begins; it must stay below `c_wall − B/2` (0.40 m) |
| `D_OA` | 0.60 m | decay length of the static-obstacle penalty |
| `SPAWN_INSET_M` | about 1.41 m | the own ship spawns this far along the corridor, so its stern starts outside the boundary band |
| `GOAL_END_INSET_M` | 0.37 m (the code comment says about 0.45) | how far short of the corridor's end the path stops, so the bow cannot hit the end wall within the last step |
| `ESTOP_CLEAR_DCPA_M` | about 1.76 m | stopping must clear the target by this much (half length + half beam + two hull margins + D_SAFE) |
| `STOP_TEST_DT_S` | 0.05 s | time step of the braking-path test |
| `POLICY_SLOWDOWN_RPM`, `SLOWDOWN_TEST_MAX_S` | 0, 20 s | the policy's own slowdown (coasting) and its test length |
| `R2_SLOWDOWN_TEST` | `stop` | which "does slowing clear" test the reward reads: the braking path under full astern |
| `LOW_SPEED_START_ZERO_SHARE` | 0.5 | of the slow starts, half are from rest |
| `D_CUT` | 2 m | beyond this the obstacle penalty is exactly zero |
| `OBS_SWATH_HALF_DEG` | 135° | obstacles are scored over the same arc as the LiDAR sectors |

@code static_dynamic_obstacles/src/constants.py | # --- 13.4 | N_REF_PROG

**Progress.** $r_{prog} = \operatorname{clip}(N_{ref}\,(s_t - s_{t-1}) / L_{path}, -1, +1)$, where s is
the arc length along the path. Without clipping it sums to exactly $N_{ref}$ over a whole path
whatever the speed, so slowing costs no progress reward and speeding gains none.
$N_{ref} = L_{ref} / (U_{ref}\,\Delta t)$ = 71.7 is derived so that the clip binds only above cruise.

@code static_dynamic_obstacles/src/constants.py | # --- 13.5 | N_SWITCH_STEPS

| Name | Value | Meaning |
| --- | --- | --- |
| `KAPPA_DELTA` | 0.25 | rudder change per step that saturates the smoothness term: the servo's 20°/s over 0.5 s, as a fraction of the 40° maximum |
| `KAPPA_N`, `SMOOTH_W_N` | 0.30, 0.50 | throttle rate scale and share |
| `SIGMA_ENC`, `N_FREE_STEPS` | 0.25, 4 | for 2 s after engagement the smoothness cost is a quarter, so one decisive alteration (Rule 8(b)) is affordable while dithering is not |
| `T_ENGAGE` | 25 s | an encounter engages when the time to closest approach is within this |
| `KAPPA_ENG`, `KAPPA_REL` | 1.5, 2.5 | engage at 1.5 × d_req, clear at 2.5 × d_req of distance at closest approach |
| `N_CLEAR_STEPS` | 6 | 3 s in "clearing" before returning to idle |

@code static_dynamic_obstacles/src/constants.py | # --- 13.7 | U_MIN_REACHABLE

The COLREGs penalty sub-weights:

| Name | Value | Violation |
| --- | --- | --- |
| `V_PORT_W` | 0.55 | turning the wrong way (to port) while giving way |
| `V_BOW_W` | 0.55 | crossing ahead of the target |
| `V_SIDE_W` | 0.40 | passing on the wrong side |
| `V_HOLD_W` | 0.45 | failing to hold course and speed while standing on |
| `V_R8_W` | 0.50 | late or too small an alteration (Rule 8) |

Thresholds and switches:

- `R_REF`, `R_DEAD` (0.20, 0.02 rad/s): yaw rate at full severity, and the rate below which a turn
  is not a turn.
- `V_PORT_HEADING_DEAD_DEG` (5°): a heading held the wrong way since engagement is also charged,
  beyond this dead band.
- `V_PORT_LATCHED_RHO` (True): a wrong-way manoeuvre is weighted by the peak risk since engagement.
  Otherwise the swerve itself would lower the risk and discount its own penalty.
- `V_PORT_HEADING_NEEDS_ADMISSIBLE` (False): a switch tried and kept off in the baseline.
- `BETA_BOW_DEG` (67.5°): the bow arc for the crossing-ahead severity.
- `R_HOLD`, `DU_HOLD` (0.05 rad/s, 0.10 m/s): the stand-on tolerances.
- `V_HOLD_GROWS`, `V_HOLD_EXCESS_SPAN`, `V_HOLD_CAP` (True, 0.10 m/s, 3): the speed part of the
  stand-on penalty keeps growing beyond the tolerance, up to 3 × full severity.
- `T_EXTREMIS` (5 s): inside this, standing on is released (Rule 17(b)).
- `DPSI_MIN_DEG`, `DU_MIN` (20°, 0.3 U_REF): the alteration that counts as "one" under Rule 8.
- `T_ACT` (15 s): the time within which it must be made.
- `U_MIN_REACHABLE` (0.20 m/s): the lowest steady speed without reverse.

@code static_dynamic_obstacles/src/constants.py | # --- 13.8 | W_REF_OPEN_WATER

`W_REF_OPEN_WATER` (10 m) is the width used where no channel exists, equal to the widest trained
channel, so open-water scores are comparable with the widest channel.

### 2.15 Static obstacles

@code static_dynamic_obstacles/src/constants.py | # --- 14 | OFFPATH_LATERAL_MAX

Paper 2's obstacle sampler:

- up to 3 panels of 1 m, with 0–3 panels drawn at the given probabilities;
- five layout modes: normal, beside the target, the field repair layout, a gate, and off the path;
- for each mode, the range of positions along the path and the lateral offsets.

### 2.16 Dynamic target

@code static_dynamic_obstacles/src/constants.py | # --- 15 | TARGET_COMPLIANT_SPAWN_PROB

| Name | Value | Meaning |
| --- | --- | --- |
| `TARGET_SPAWN_BEYOND_RANGE`, `TARGET_SPAWN_MARGIN` | True, 1 m | targets appear from beyond the sensor's range where the geometry allows |
| `TARGET_SPEED_RANGE` | 0.35–1.35 U_REF | brackets cruise, so a target can also overtake |
| `TARGET_MATCH_RADIUS` | 1.725 m | for perception metrics only: a track within one hull length of the true target counts as it |
| `NO_TARGET_EPISODE_PROB` | 0.25 | share of training episodes without a target |
| `TARGET_COMPLIANT_SPAWN_PROB` | 0.5 | share of spawns already on a compliant side, so the policy learns *when* to alter, not "always" |

The target moves at constant velocity in training. Reactive and non-compliant targets appear only in
evaluation, because a reactive opponent makes training non-stationary.

### 2.17 Corridor

@code static_dynamic_obstacles/src/constants.py | # --- 16 | CORRIDOR_BASIN_MARGIN

Three polygons are kept distinct:

- the **corridor**, a map polygon and hard constraint, invisible to the LiDAR;
- the **basin envelope**, the physical water;
- the **facility walls**, 1.5 m beyond the basin, which the LiDAR sees and the gate removes.

Facility walls are simulated (`SIMULATE_FACILITY_WALLS`), so the gate does the same work in
simulation as on the water.

| Name | Value | Meaning |
| --- | --- | --- |
| `CORRIDOR_LENGTH_M`, `SPAWN_SPAN_M`, `REF_PATH_LENGTH_M` | 25, 21, 20 m | corridor and path lengths |
| `CORRIDOR_WIDTH_RANGE`, `_VARIATION`, `_CONTROL_POINTS` | 3.5–10 m, 1.0–1.8, 2–4 | sampled width and its piecewise-linear variation along the corridor |
| `CORRIDOR_BENDS`, `STRAIGHT_REFERENCE_PATH` | False, True | straight paths only (decision F59); the bend code is kept for tests |
| `PATH_OFFSET_FRAC_RANGE`, `PATH_OFFSET_MEAN_FRAC` | ±0.30, +0.12 | the path's lateral offset as a fraction of the half-width; positive (starboard), as Rule 9(a) asks |
| `BOUNDARY_DECORRELATION_MAX` | 0.90 | a test requires the boundary rays not to be a simple function of the cross-track error |
| `CORRIDOR_BASIN_MARGIN` | 0.25 m | slack when fitting a corridor into the basin |

### 2.18 Scenario generator and curriculum

@code static_dynamic_obstacles/src/constants.py | ENCOUNTER_SAMPLE_CLASSES | _TCPA_REF_SPEED

Each encounter class is drawn from class-specific ranges:

| Class | Crossing angle CT | Speed ratio k = U_target / U_own |
| --- | --- | --- |
| head-on | 170°–190° | 0.70–1.30 |
| crossing | 67.5°–175° or 185°–292.5° | 0.60–1.40 |
| overtaking | −67.5° to 67.5° | 0.40–0.55 (floor set by the motion classifier's latency, ceiling by the basin length) |
| being overtaken | −67.5° to 67.5° | 1.50–2.20 |
| null (similar course and speed) | −20° to 20° | 0.85–1.15 |

@code static_dynamic_obstacles/src/constants.py | def class_tcpa_range | GENERATOR_MAX_ATTEMPTS

- `class_tcpa_range(name)`: the spawn time-to-closest-approach interval. The table was written at
  0.55 m/s and is rescaled by 0.55 / U_nom, because the same geometry takes proportionally less time
  at a higher speed.
- `class_spawn_range(name, k)`: the spawn distance. Only head-on targets can start outside the
  sensor's range. For the other classes, the closing speed is a difference of speeds and the basin
  is too short.
- `LIDAR_RANGE_EFFECTIVE` (12 m): the range the spawn rule assumes (the sensor's practical range on
  dark walls).
- `CLASS_DCPA_MAX`, `NULL_MIN_DCPA`: the largest distance at closest approach per class; the null
  class needs more than 4 m.
- Being-overtaken draws are floored at a contact-free hull clearance plus `D_SAFE`
  (`BEING_OVERTAKEN_*`), with no draws below the floor since baseline-v2.
- Confined classes keep near-parallel courses (±10°, `CONFINED_CT_*`).
- Crossings are accepted only if a lawful escape works after a 1.5 s detection delay
  (`CROSSING_ESCAPE_*`), except a labelled 20 % last-moment share.
- `CLASS_SAMPLE_WEIGHTS`: how often each class is drawn.
- `GENERATOR_MAX_ATTEMPTS`: 200 tries per draw.

@code static_dynamic_obstacles/src/constants.py | # --- 17.2 | CROSSING_PORT_SHARE_TRAINING

`OBSTACLE_CPA_GUARD_FRAC` keeps the water around the closest approach clear of panels.
`OCCLUSION_DURATIONS_S` are the occlusion lengths of the robustness study.

**Curriculum stages** (`CURRICULUM_STAGES`):

| Stage | Widths | Classes | Clutter | Basin share |
| --- | --- | --- | --- | --- |
| 1 | 8–10 m, constant | no target | 0–1 panels | 100 % |
| 2 | 5–10 m, varying | no target | 0–3 | 100 % |
| 3 | 7–10 m | head-on, crossing, null, no target | 0–1 | 85 % |
| 4 | 4.5–10 m | all | 0–2 | 75 % |
| 5 | 3.5–10 m | all | 0–3 | 75 % |

Stage 3 introduces encounters only where the compliant manoeuvre always fits.
`CROSSING_PORT_SHARE_TRAINING` (0.60) draws crossings from port more often in training only.

@code static_dynamic_obstacles/src/constants.py | # A narrower | "being_overtaken

- `DEFAULT_GEOMETRY_MODE = "basin"`: Paper 2's open basin is the default. Channels are used only for
  the classes whose rule depends on width (`CHANNEL_CLASSES`).
- The basin's navigable polygon is inset by 0.40 m. Legs run from y = 2 to y = 22 m, with x drawn
  in 2.5–7.5 m at both ends.
- In basin mode, being-overtaken episodes start the own ship further along the leg, so the target
  has water astern.
- Null and being-overtaken channels are at least 4.26 m wide.

@code static_dynamic_obstacles/src/constants.py | # --- 17.5 | NO_TARGET_TRAINING_FRACTION

- **Static feasibility (Paper 2's A\* filter).** Every layout must leave a route: an A\* search on a
  0.25 m grid with the walls and panels inflated by the hull half-breadth plus margins, and the
  route no longer than 2.25 × the leg. A failing layout is redrawn up to 20 times, then thinned.
- `CURRICULUM_STAGE_FRACTIONS`: stages switch at fixed fractions of the training budget (0, 8, 18,
  32, 50 %), so different learners see the same curriculum at any budget.

### 2.19 Evaluation suite

@code static_dynamic_obstacles/src/constants.py | # --- 18 | SUITE_VERSION

| Name | Meaning |
| --- | --- |
| `W_WALL`, `RHO_POSE_DRIFT` | wall clearance and an implied pose drift, for the width thresholds |
| `STUDY1_WIDTHS_M`, `STUDY1_BASE_CONSTELLATIONS` | the width study's levels and scenarios per level |
| `TIER_B_*`, `TIER_A_ROLLOUTS`, `AROUND_THE_CLOCK_*` | sizes of the evaluation tiers |
| `STUDY2_MULTIPLIERS`, `STUDY2_AXES` | the robustness study's degradation levels and axes |
| `SEED_NAMESPACES` | disjoint seed ranges for training, validation (code name `development`), frozen evaluation and the studies; the validation set must never share scenarios with the reported test |
| `SUITE_VERSION` | changes whenever the generator changes |

---

## 3. `curriculum.py`: the propulsion stage

The environment reads the propulsion constants (`FIXED_RPM`, `RPM_DELTA`, `RPM_FLOOR`, `RPM_CEIL`)
from the `constants` module **each time it steps**. A stage can therefore be changed by rebinding
those module attributes, without touching the environment. The Paper 3 bridge calls
`apply_stage(tf.PROPULSION_STAGE)` at import to put every evaluation at the deployed policy's
stage 4.

@code static_dynamic_obstacles/src/curriculum.py | PROPULSION_STAGE = | STAGE_0

@code static_dynamic_obstacles/src/curriculum.py::stage_params

@code static_dynamic_obstacles/src/curriculum.py::apply_stage

- Stages 1 to 4 are the rows of `constants.RPM_STAGES`. Stage 4, the one trained and deployed, lets the
  policy command anything from stopped to twice the cruise speed.
- Stage 0 holds the cruise speed and ignores the throttle. Its delta is defined only so that divisions by
  it stay valid.
- `apply_stage` rebinds the five constants in this process and returns the values, for logging.

An earlier schedule that widened the propulsion range during training is not used by any Paper 3 run. It
is kept in `archive/src/rpm_curriculum.py`.

---

## 4. `baseline_config.py`: the frozen formulation

### 4.1 Purpose

Every learner in the comparison (PPO, RecurrentPPO, SAC, TQC) must train on the **same formulation**
and differ only in the algorithm. `configs/baseline_v2.json` records that formulation, and this
module can:

- check that the code still matches it (`--check`);
- check that a finished run trained on it (`--verify-run`);
- freeze a new version (`--write`, `--write-v3`).

```bash
python src/baseline_config.py --check
python src/baseline_config.py --verify-run runs/sac_formulation_seed0_bl3
```

### 4.2 Code

@code static_dynamic_obstacles/src/baseline_config.py | ROOT = Path | CHECKPOINT

- The config file and its identifier.
- `RUN_ARGS`: the frozen training arguments:
  - 2 M steps on 10 environments;
  - evaluation every 200 k steps with 20 episodes per class;
  - the safety layer off in training;
  - 15 % slow starts;
  - checkpoints every 250 k steps.
- The learners and seeds of the campaign.
- `CHECKPOINT`: each seed is represented by its best development-set checkpoint.

@code static_dynamic_obstacles/src/baseline_config.py::_plain

Converts a value to its JSON form, so a tuple, a list and a NumPy number compare equal.

@code static_dynamic_obstacles/src/baseline_config.py::_constants

Every upper-case name in `constants.py`, read from a **fresh copy** of the file rather than the
loaded module. `apply_stage` rewrites the rpm constants in memory, and reading the loaded module
would report a difference that the source does not have. Functions and modules are skipped. A
changed number anywhere is a mismatch; a changed comment is not.

@code static_dynamic_obstacles/src/baseline_config.py::formulation

@code static_dynamic_obstacles/src/baseline_config.py::learners

The formulation block (switches, observation schema, curriculum, propulsion stage, constants) and
each learner's hyperparameters. The networks have two hidden layers of 256 units. Off-policy
learners take one gradient step per collected transition.

@code static_dynamic_obstacles/src/baseline_config.py | OVERLAYS | return body

- `OVERLAYS` names the formulation overlays: baseline-v3 and v4 modify the curriculum without
  changing a constant.
- `snapshot` builds everything the code decides, applying the overlay first when the saved config
  names one.

@code static_dynamic_obstacles/src/baseline_config.py | def _git | return diff

- `_git` and `_code_dirty` record the repository version and whether source files had uncommitted
  changes.
- `digest` is a 16-character SHA-256 of a block, used as the formulation's fingerprint.
- `diff` walks two nested dictionaries and lists each differing key with both values.
- `check` compares the saved config with a fresh snapshot.

@code static_dynamic_obstacles/src/baseline_config.py::verify_run

Checks a finished run's `config.json` against the baseline:

- the switches (one the run predates must be off);
- the observation schema;
- the hyperparameters;
- the run arguments (the evaluation setting may be overridden for reporting);
- the curriculum.

@code static_dynamic_obstacles/src/baseline_config.py::write

The `write_v3` and `write_v4` functions do the same for the overlay versions, with their own
provenance text. Each file records:

- when it was frozen, and the git version (with the dirty flag);
- what it is a formulation of and why;
- its known limits;
- the fingerprint, and the full snapshot.

@code static_dynamic_obstacles/src/baseline_config.py::main

---

## 5. Glossary

| Term | Meaning |
| --- | --- |
| Rpm unit | the simulator's propulsion unit, 0–24; cruise is 6 (0.558 m/s) |
| Propulsion stage | the allowed throttle range; stage 4 (0–12 rpm units) is the deployed policy's |
| d_req | the required separation between two vessels abeam, twice the domain's abeam extent |
| DCPA, TCPA | distance and time at the closest point of approach, assuming both keep course and speed |
| Engagement | the point at which an encounter becomes active for the reward and observation |
| Give way, stand on | the vessel that must keep out of the way, and the one that must keep its course and speed |
| Rule 8(e) | "slacken speed or take all way off": the lawful response when no lawful turn is possible |
| Truncated episode | ended by the time limit: its value is estimated (bootstrapped), not treated as a terminal outcome |
| Overlay | a formulation module that changes what training sees (curriculum, scenarios) without changing a constant |
