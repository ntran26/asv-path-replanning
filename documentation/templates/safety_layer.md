# Safety layer (E1)

Code reference for the safety layer evaluated with the deployed policy, configuration **E1**:
`safety_v21.SafetyFilterV21EC` with a 2.5 s window, the boundary-and-targets stop trigger and no braking
fallback. Paths are under `asv-lidar/static_dynamic_obstacles/src/`.

The layer grew in versions, each a subclass of the previous one (`safety_v2.py` to `safety_v21.py`), so
E1 runs code from many files. This document explains in full the parts every E1 decision executes (the
prediction, the check, the decision rule and the stop detector) and summarises the rest: the
experimental branches and perception adapters added between versions 7 and 16, whose files carry their
own method notes and references.

How the field bridge runs the layer, in shadow mode on the water, is in `field_trials_bridge.md`
(section 4.8); the environment's own emergency-stop latch (`emergency_stop.py`) is described there too.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Check every command of the policy, and replace it when it leads to a collision. |
| **Input** | the policy's action, and the environment's perception (never its true state) |
| **Output** | the command to execute, and the reason |
| **Used by** | the simulator (active) and the field bridge (shadow: it only records) |
| **Read first** | [rl_policy_env.md](rl_policy_env.md) |
| **Related** | [field_trials_bridge.md](field_trials_bridge.md), section 4.8 |

## Contents

1. Purpose and the E1 configuration
2. One decision at a glance
3. Shared pieces (`classical/common.py`)
4. The predictive check (`safety_v2.py`)
5. The committed plan and recovery mode (`safety_v3.py`)
6. The ego observer and the scan memory (`safety_v4.py`)
7. The decision rule E1 runs (`safety_v6.py`)
8. Versions 7 to 16
9. The emergency-stop detector (`safety_estop.py`, `safety_v20_contingency.py`)
10. V21 and E1 (`safety_v21.py`)
11. Files not used by E1
12. Glossary

---

## 1. Purpose and the E1 configuration

The policy was trained without a safety layer. The layer sits between the policy and the vessel and, at
every 0.5 s decision, asks a physical question:

> If the vessel takes this command now, is there still a manoeuvre afterwards that keeps the hull clear
> for the rest of the look-ahead?

When the policy's command passes, it is executed unchanged. When it does not, the layer replaces it
with the nearest command that passes. When nothing passes and a contact is predicted to be certain
within the window, E1 commits to a **permanent stop**: full astern with the rudder centred for the rest
of the run.

The layer's objective is fewer collisions of the own vessel; a higher success rate is not required.

**Inputs.** Only what the vessel can know: the estimated pose, the measured surge, sway and yaw rate,
the gated LiDAR scan, the tracks and their encounter contexts, the map polygon and the layer's own model
of the rudder (the commands it issued). Simulator truth, scenario identity and outcomes are never read.

**E1** (`field_deployment/DYNAMIC/p3_bridge.py`):

```python
E1_CLASS = safety_v21.SafetyFilterV21EC
E1_OPTIONS = {"estop_window_s": 2.5, "use_static_points": False, "braking_fallback": False}
```

- `estop_window_s = 2.5`: the stop fires when every candidate is predicted to collide within 2.5 s;
- `use_static_points = False`: the stop detector checks the map boundary and the targets
  (boundary-and-targets trigger), not the remembered LiDAR points; the decision rule itself still
  checks the points;
- `braking_fallback = False`: V21's extra search is off, so E1's decisions are V16's, plus the stop
  detector on the scored collision hull.

---

## 2. One decision at a glance

```text
filter(env, action)                                  (V4: keeps the pre-command rudder history)
 └─ V21EC._filter
     ├─ stop already committed?  → full astern, rudder centred                      ("emergency stop")
     ├─ V16 … V6 decision (section 7)
     │   ├─ snapshot: pose, observer-corrected ego, static points, tracks, map polygon
     │   ├─ nothing within reach?  → the policy's command                           ("idle")
     │   ├─ candidates: policy, 15-command grid, path-rejoin, (brakes when a target < 7 m)
     │   │   × recoveries: turn, straighten, slow, (brake)
     │   ├─ roll out 8 s with the identified hull and rudder; check hull clearances
     │   └─ branches: nominal / handback / turn / continue / brake / searched … (checked)
     │                last certificate / no escape                               (unchecked)
     └─ unchecked branch → stop detector (section 9)
         ├─ every first command × every continuation, rolled out for the window,
         │   under two reverse-thrust models
         └─ T* ≤ 2.5 s  → commit the permanent stop
```

---

## 3. Shared pieces (`classical/common.py`)

The prediction and geometry are shared with the classical comparators.

@code static_dynamic_obstacles/src/classical/common.py | @dataclass | return float(np.clip

A `TrackView` is one tracked target as the layer sees it: position, velocity, heading (the fitted hull
heading when available, else the velocity direction) and its encounter context. A `Snapshot` is the
state for one decision: pose, ego motion, the path frame (tangent, starboard normal, lateral offset,
distance remaining), the static points, the tracks and the map polygon as edges.

@code static_dynamic_obstacles/src/classical/common.py::Perception

Builds the snapshot. The gated scan's returns are converted to world points from the LiDAR's mounting
position; returns near a track are the target's own and are dropped. Points are remembered over many
frames (the layer uses 90 s), because inside the 1 m dead zone at the bow the LiDAR loses an obstacle it
is about to hit. Remembered points near where a target has since moved are dropped, and the memory is
thinned to a 0.25 m grid.

@code static_dynamic_obstacles/src/classical/common.py::Actuators

The layer's model of its own rudder: each issued command enters a delay line (the identified dead time),
then a rate-limited servo. A prediction therefore starts from the rudder angle and the in-flight commands
the vessel will actually execute.

@code static_dynamic_obstacles/src/classical/common.py::point_clearance

The distance from the inflated own hull (a rectangle with half-sizes $L_h, W_h$) to the nearest point.
With $(x_{lon}, y_{lat})$ the point in hull axes,

$$d_{lon} = \lvert x_{lon}\rvert - L_h,\quad d_{lat} = \lvert y_{lat}\rvert - W_h,\quad
d = \sqrt{\max(d_{lon},0)^2 + \max(d_{lat},0)^2} + \min(\max(d_{lon}, d_{lat}), 0),$$

the signed distance to a rectangle: positive outside, negative inside.

@code static_dynamic_obstacles/src/classical/common.py::boundary_clearance

Per map edge: the hull centre's distance to the edge, less the hull's support along the edge normal
(how far the rectangle reaches toward the edge at its heading).

@code static_dynamic_obstacles/src/classical/common.py::target_gap

The separating-axis gap between the own hull and the target's hull, the target moving at constant
velocity (`reference_controller.hull_separation`, described in `rl_policy_evaluation.md`, section 9).

---

## 4. The predictive check (`safety_v2.py`)

V2 introduced the question of section 1. Its prediction and check are used unchanged by every later
version; its selection rule was replaced in V3 and V6.

### 4.1 Settings

@code static_dynamic_obstacles/src/safety_v2.py | COMMIT_S | BRAKE_DELAY_S

| Setting | Value | Meaning |
| --- | --- | --- |
| `COMMIT_S`, `HORIZON_S` | 1 s, 8 s | a candidate is held for 1 s, then a recovery manoeuvre runs to 8 s |
| `ENGAGE_RANGE_M` | 7 m | the layer acts only with something this close; braking is allowed only with a target this close |
| `GAP_STATIC_M`, `GAP_BOUNDARY_M`, `GAP_TARGET_M` | 0.05, 0.02, 0.10 m | clearance required beyond the inflated hull |
| `TRIGGER_MARGIN_M` | 0.15 m | the policy's command passes only with this much clearance |
| `ROOM_SLACK_M` | 0.20 m | an alternative may have this much less than the best one available |
| `TERMINAL_M`, `TERMINAL_S` | 2 m, 3 s | a hull still moving at the horizon needs this run clear ahead |
| `RUDDERS`, `THROTTLES` | 5 × 3 | the command grid (rudder −1 … 1; propulsion floor, cruise, ceiling) |
| `RECOVERY`, `RECOVERY_TURN_S` | 6, 2 s | the recovery manoeuvres: hard turn either way at cruise, slow ahead, brake with three rudders; the rudder centred after 2 s |
| `W_THROTTLE` | 2 | in the distance between commands, a throttle change costs twice a rudder change |
| `EGO_SMOOTHING` | 0.3 | weight of a new ego measurement |
| `BRAKE_EFFICIENCY`, `BRAKE_DELAY_S` | 0.25, 0.75 s | the pessimistic reverse-thrust model |

**Reverse thrust is not identified**: no field log commands astern. The simulator assumes half the
forward thrust law with no delay. The layer's own prediction assumes a quarter and nothing for the first
0.75 s, so it chooses a brake only if the brake would still work were reverse thrust weaker and slower.

### 4.2 Prediction

@code static_dynamic_obstacles/src/safety_v2.py::_rpm

Throttle to propeller command; the brake marker (NaN) is full astern.

@code static_dynamic_obstacles/src/safety_v2.py::rollout

Rolls out every candidate column at once, at the prediction step of 0.125 s with the identified 3-DOF
model (`dyn.rk4_step`), from the snapshot's state and the rudder model's state:

1. the candidate command for the commit time, then the recovery for 2 s, then the recovery's propulsion
   with the rudder centred (holding hard rudder to the horizon would turn the hull in a circle);
2. each rudder command passes through the delay line;
3. a braking column coasts on the dynamics with zero forward thrust and, after the brake delay, loses
   surge at the braking deceleration $a_b = T_b / m_{11}$ ($T_b$ the reverse thrust, $m_{11}$ the surge
   mass including added mass), never below zero.

### 4.3 Is anything within reach?

@code static_dynamic_obstacles/src/safety_v2.py::SafetyFilterV2._threat_in_reach

The layer acts only with a target within 7 m, a static point within 7 m that is not more than 1 m behind,
or the boundary within 1.5 m. Otherwise the policy has the helm.

### 4.4 The check

@code static_dynamic_obstacles/src/safety_v2.py::SafetyFilterV2._evaluate

For each predicted sample, the clearance is the smallest of: the point clearance less 0.05 m, the
boundary clearance less 0.02 m, and each target gap less 0.10 m. A column **passes** when the clearance
stays non-negative throughout; the result is the first violation time ($\infty$ when it passes) and the
minimum clearance.

**The terminal run-out.** A fixed horizon would reward slowing down: less distance run, so the obstacle
falls past the end of the prediction. A hull still moving at the horizon must therefore have
$\min(2\ \text{m},\ 3\ \text{s} \times \text{speed})$ clear ahead of it among the static points.

### 4.5 V2's selection rule

@code static_dynamic_obstacles/src/safety_v2.py::SafetyFilterV2.filter

Kept for reference; V6 (section 7) replaced it. The candidates are the policy's command, the grid and
three brakes; each is paired with every recovery. Braking is allowed only with a target within 7 m: a
target moves on, a wall stays, and a hull stopped beside a wall has no way out. The rule prefers, in
order: the policy's command when a turning recovery keeps it clear with 0.15 m; the nearest roomy
non-braking command; the brake. With nothing safe, an alternative is taken only if it delays the first
contact by at least 1 s (the hold-back), else the policy's command stands.

---

## 5. The committed plan and recovery mode (`safety_v3.py`)

V2 discarded its certified escape when a step later nothing passed, and handed the helm back the moment
the policy's command passed again, often slow, off the path and beside a wall, a state the policy rarely
saw in training. V3 adds:

- **the committed plan** (model-predictive shielding): the chosen command's whole certified plan (the
  command, then its recovery) is stored and re-checked every step as one more candidate (the
  **continuation**). When nothing new passes, the stored plan may be followed for up to 2 s
  (`LAST_CERT_MAX_STEPS`), the "last certificate";
- **recovery mode**: after an override the layer stays in charge until the policy's own command passes
  with 0.30 m, the hull has steerage (0.30 m/s), its heading is within 30° of the path, and the recovery
  has lasted at least 2 s.

@code static_dynamic_obstacles/src/safety_v3.py | HANDBACK_MARGIN_M | # the first

@code static_dynamic_obstacles/src/safety_v3.py::SafetyFilterV3._rejoin

The path-rejoin command: a line-of-sight course to the path at cruise, one more candidate.

@code static_dynamic_obstacles/src/safety_v3.py::SafetyFilterV3._handback_state

@code static_dynamic_obstacles/src/safety_v3.py::plan_for

@code static_dynamic_obstacles/src/safety_v3.py::continuation

A plan is a (decisions × 2) array of (rudder, throttle) per 0.5 s, NaN throttle for full astern. The
continuation is the stored plan advanced by one decision.

---

## 6. The ego observer and the scan memory (`safety_v4.py`)

@code static_dynamic_obstacles/src/safety_v4.py | COUNTERSTEER_RECOVERY | for recovery

- **Model ego observer** (`safety_observer.EgoObserver`): the previous ego estimate is advanced with the
  identified model and the issued command, and a fresh measurement corrects it with the weight 0.3. A
  plain moving average lags after a turn or a brake; the model prior does not.
- **Free-space memory** (`safety_perception.SafetyPerception`): a remembered point is removed only when
  the current scan returned from beyond it, within the tracker's pose tolerance and with no supporting
  return nearby. Rays without a return, occlusions and the dead zone never clear memory.
- `sequence_bank` builds every candidate × recovery plan in candidate-major order.

@code static_dynamic_obstacles/src/safety_v4.py::SafetyFilterV4.filter

The entry point of every later version. It saves the rudder model **before** this decision's command is
issued, so the observer and the stop detector start from the history the vessel actually has.

@code static_dynamic_obstacles/src/safety_v4.py::SafetyFilterV4.observe_issued_command

Called after the command is finally resolved (limits, the stop, astern): the observer's prior advances
with the command actually issued, never with plant state.

---

## 7. The decision rule E1 runs (`safety_v6.py`)

V6's `_filter` is the decision core of V7 to V21; later versions add branches around it (section 8).

@code static_dynamic_obstacles/src/safety_v6.py | CALIBRATED_BRAKING | CALIBRATION_RPM

Switches in effect: provisional tracks with motion evidence, the fitted track centre, the hull-return
mask and the trajectory search are on; calibrated braking, fitted-hull perception and track history are
off, so the braking model is V2's pessimistic one.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | def _filter | return action

The snapshot, the observer-corrected ego motion (a stale pose gives no fresh measurement), and the idle
case: nothing within reach, so the recovery ends and the policy's command goes through unchanged.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | traffic = | first, clear = self

**Candidates and rollout.** The candidates are the policy's command (row 0), the 15-command grid and the
rejoin command, plus three brakes when a target is within 7 m. Each is paired with every recovery (the
braking ones only with traffic). The stored plan's continuation is appended. All are rolled out and
checked in one call.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | cont_first | }

Per candidate: whether some recovery passes (`safe`), the best clearance among passing recoveries
(`margin`) and which recovery gives it.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | # CEM augments | < def checked_policy

**Trajectory search** (`safety_trajectory_search.py`, a cross-entropy search). When the policy's margin
is below 0.15 m, the search first looks for a plan that keeps the policy's command and passes with the
trigger margin ("searched policy"); failing that, and if no primitive has the margin, for any passing
escape seeded from the best primitives ("searched escape"). The search only adds candidates; every
returned plan passed the same check.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | def checked_policy | + v2.W_THROTTLE

**Passing the policy.** In recovery mode the helm returns when the handback conditions hold
("handback"). Otherwise the policy's command passes when it is safe with 0.15 m ("nominal"). The
distance used next is $\Delta = (\delta - \delta_{ref})^2 + 2\,(\tau - \tau_{ref})^2$ with a brake
counted as throttle −1.5; the reference is the policy's command.

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | indices = | chosen_clearance = float(clear

**The branches**, in order:

| Branch | When | Action |
| --- | --- | --- |
| `turn` | some non-braking candidate passes | the nearest one with at least $\min(0.15,\ \text{best} - 0.20)$ m |
| `continue` | the stored plan still passes with that floor and is nearer (a bonus of 0.25) | its next command |
| `brake` | only braking candidates pass, with traffic | the nearest passing brake |
| `last certificate` | nothing passes; a stored plan exists and has been followed unchecked for under 2 s | its next command (unchecked) |
| `no escape` | nothing passes and no hold-back gain (V8 disables hold-back) | the policy's command (unchecked) |

If the nearest passing candidate is the policy's own command in nominal mode, it passes as "nominal".

@code static_dynamic_obstacles/src/safety_v6.py::SafetyFilterV6._filter | if why ! | return out

**Committing.** The layer enters recovery mode with the chosen plan stored; a brake is requested from the
environment (`env._v2_brake`) for this step only; the rudder model advances with the issued rudder; the
decision and its diagnostics go to `self.last`.

---

## 8. Versions 7 to 16

Each version adds an option to V6's decision or to its perception; all options listed are on in E1
unless marked off.

| Version | Addition | In E1 |
| --- | --- | --- |
| V7 | **policy-prefix repair**: before an override, the proposed plan's first command is replaced by the policy's and the plan rechecked; if it passes with the trigger margin, the policy keeps control ("policy prefix repaired"). A risk monitor records evidence only | on |
| V8 | **hold-back disabled**: replacing the policy's command with one that only delays the first contact rescued 3 episodes and broke 8 at first fire | on |
| V9 | the policy keeps control when its command with the proposal's backup passes and has at least the proposal's clearance ("policy margin dominates"); target turn-rate hypotheses | on; turn rate 0 (off) |
| V10 | the policy keeps control when only its plan passes ("feasible policy backup") or it has the larger clearance | on |
| V11 | **track admission and persistence** (`safety_track_persistence.py`): a target is admitted from coherent translation of both hull ends over three nearly full-length clusters, and kept for up to 8 s through partial visibility or a lost tracker ID | on |
| V13 | **partial-hull continuity** (`safety_consistent_tracks.py`): a partly seen hull constrains the predicted centre to an interval; one representation per raw track ID | on |
| V14 | the persistent estimate is preferred whenever that track ID has a valid anchor | on |
| V15 | **conditional policy-prefix search** (`safety_policy_prefix.py`): only the first 0.5 s decision is fixed to the policy's command and the backup is searched, when the parent proposal fails or passes below the trigger margin ("policy prefix searched") | on |
| V16 | **motion-axis hull geometry** (`safety_motion_axis.py`): for a moving partial hull, the centre is placed along the measured course after coherent translation and beam-extent checks | on |

The perception adapters wrap one another, so the snapshot every decision reads is built in this order:

```text
classical Perception → SafetyPerception (free-space memory, V4) → provisional tracks (V6)
  → TrackPersistencePerception (V11) → ConsistentTrackPerception (V13)
  → PreferredPersistentPerception (V14) → MotionAxisPerception (V16)
```

None of them changes the shared tracker, the policy's observation or the encounter classification; they
change only what the safety prediction sees.

@code static_dynamic_obstacles/src/safety_v8.py::SafetyFilterV8

@code static_dynamic_obstacles/src/safety_v16.py::SafetyFilterV16

V16 wraps the perception in the motion-axis adapter and records its statistics with each decision.

---

## 9. The emergency-stop detector (`safety_estop.py`, `safety_v20_contingency.py`)

The detector acts only at a decision where V16 has **no checked plan** (`last certificate` or
`no escape`). There it asks whether every way out is predicted to end in contact.

### 9.1 Settings

@code static_dynamic_obstacles/src/safety_estop.py | # Contact | USE_STATIC_POINTS

The window is 1.5 s by default and 2.5 s for the boundary-and-targets trigger (E1). The true hull is
used here (no inflation, no margins): "certain contact" means physical contact.

### 9.2 What is rolled out

@code static_dynamic_obstacles/src/safety_v20_contingency.py::tails

@code static_dynamic_obstacles/src/safety_v20_contingency.py::extended_tails

The continuation tails after the first command: stop at once with three rudders; turn (four rudders, at
cruise or ceiling, for 0.5 to 3 s) then stop; turn, continue at cruise for 0 to 6 s, then stop (with
traffic, stopping where a target will pass is not safe, so continuing first lets it pass).

@code static_dynamic_obstacles/src/safety_estop.py::continuation_bank

@code static_dynamic_obstacles/src/safety_estop.py::sequences

The bank, cut to the window: hold the first command throughout, the stop tails and the turn-cruise-stop
tails. Every first command is combined with every tail.

@code static_dynamic_obstacles/src/safety_v20_contingency.py | WEAK = ( | STRONG =

The two reverse-thrust models: **weak** (V2's: a quarter of the forward law after 0.75 s) and **strong**
(the simulator's: half, without delay).

@code static_dynamic_obstacles/src/safety_v20_contingency.py::rollout_states

The same prediction as V2's rollout (identified model, rudder model, 0.125 s step, the braking law),
returning the full state with the current state as sample 0.

### 9.3 Contact

@code static_dynamic_obstacles/src/safety_estop.py::true_point_clearance

@code static_dynamic_obstacles/src/safety_estop.py::corners_outside

@code static_dynamic_obstacles/src/safety_v20_contingency.py::corners

@code static_dynamic_obstacles/src/safety_v20_contingency.py::inside_polygon

Contact with a static point (signed rectangle distance below zero), with the boundary (a hull corner
outside the map polygon), or with a target (separating-axis gap below zero at constant velocity).

@code static_dynamic_obstacles/src/safety_estop.py::first_contact_times

The first predicted contact time of each sequence, or $\infty$.

### 9.4 The escape time and the stop

@code static_dynamic_obstacles/src/safety_estop.py::escape_time

For each sequence the contact time is the **later** of the two reverse models' (a sequence without astern
does not depend on the model). The **escape time** is the longest over all sequences:

$$T^* = \max_{\text{sequences } s}\ \max_{m \in \{\text{weak},\text{strong}\}} t_{contact}(s, m).$$

$T^* = \infty$ when some sequence avoids contact for the whole window.

@code static_dynamic_obstacles/src/safety_estop.py::EmergencyStopMixin

- Once committed, every later decision is the stop: rudder centred, throttle −1 with the brake flag,
  plan cleared.
- Otherwise the wrapped filter decides first. An idle decision or a checked branch passes through.
- At an unchecked branch the first commands are the policy's, the one the filter issued, the 15-command
  grid and the three brakes. When $T^* \le$ window, every way out is predicted to collide within the
  window, and the stop is committed for the rest of the run.

The bank and model are finite, so "certain" means certain within them, not a proof.

---

## 10. V21 and E1 (`safety_v21.py`)

### 10.1 The V21 options

@code static_dynamic_obstacles/src/safety_v21.py | BRAKING_FALLBACK | GRADED_LEVELS

@code static_dynamic_obstacles/src/safety_v21.py::SafetyFilterV21.__init__

V21 adds a braking fallback, graded buffers and two perception corrections. **All four are off in E1**
(`braking_fallback=False` is passed; the others default to off), which reproduces V16's decisions.

@code static_dynamic_obstacles/src/safety_v21.py::SafetyFilterV21._filter

With the fallback and graded buffers off, the fallback is never called, and the result is V16's.

@code static_dynamic_obstacles/src/safety_v21.py::SafetyFilterV21._fallback

For reference: at a `no escape` decision, the same candidate bank with braking included is checked from
the snapshot V16 used, and a passing plan is committed with V6's selection rule.

@code static_dynamic_obstacles/src/safety_v21.py::_CheckedLabel

@code static_dynamic_obstacles/src/safety_v21.py::SafetyFilterV21E

A fallback plan passed the checker, so the stop detector sees it as the checked `brake` branch; the
original label is restored afterwards for the logs.

### 10.2 The detector on the scored collision hull

The protocol detector of section 9 counts contact with the uninflated hull. The environment scores a
collision when the hull **inflated by 0.15 m** (`HULL_MARGIN`) meets an obstacle, the boundary or a
target's hull. E1's detector uses the inflated hull, so its "certain contact" is the contact the episode
would score.

@code static_dynamic_obstacles/src/safety_v21.py::_rect_point_clearance

@code static_dynamic_obstacles/src/safety_v21.py::collision_contact_times

@code static_dynamic_obstacles/src/safety_v21.py::collision_escape_time

As `first_contact_times` and `escape_time`, with the inflated half-sizes and the margin in the
separating-axis gap.

@code static_dynamic_obstacles/src/safety_v21.py::SafetyFilterV21EC

**The E1 decision.**

1. Count the decision; if the stop is committed, issue it.
2. Run the V21 decision (V16's in E1), with the checked label.
3. Idle or checked: issue it.
4. No snapshot, or the command rate limiter on: issue it, noting that the detector was skipped.
5. Otherwise compute $T^*$ over the policy's command, the issued command, the grid and the brakes, with
   static points excluded (E1), and commit the stop when $T^* \le 2.5$ s.

In shadow mode on the water the bridge clears the brake request and advances the rudder model with the
policy's command, so the layer decides and is logged without acting; its plan memory and stop commitment
remain its own.

---

## 11. Files not used by E1

| File | Content |
| --- | --- |
| `safety_v5.py` | ablations of V4 (one-decision commitment, soft recovery, feedback backups); not in the chain |
| `safety_v12.py` | track fallback on V11; V13 builds on V11 directly |
| `safety_v17.py`, `safety_v18.py`, `safety_v19.py` | V16 variants (fresh yaw observer, heading memory, source points) |
| `safety_v20.py`, `safety_v20_tubes.py` | the stop-terminal contingency certificate filter (V20); E1 uses only its rollout helpers |
| `safety_v21_boundary.py`, `safety_v21_trail.py` | V21's scored boundary and track-trail perception corrections (off in E1) |
| `safety_course_backup.py`, `safety_feedback.py`, `safety_recovery.py`, `safety_prediction.py`, `safety_hull_perception.py`, `safety_track_history.py`, `safety_track_fallback.py`, `safety_heading_memory.py`, `safety_source_points.py`, `safety_yaw_observer.py`, `safety_target_prediction.py` | options and ablations off in E1 (target prediction is imported, with turn rate 0) |

---

## 12. Glossary

| Term | Meaning |
| --- | --- |
| **candidate** | a first command the layer considers: the policy's, a grid command, the rejoin command or a brake |
| **checked branch** | a decision whose issued plan passed the check at that decision |
| **continuation** | the stored plan advanced by one decision, rechecked as a candidate |
| **E1** | the evaluated configuration: V21EC, 2.5 s window, boundary-and-targets trigger, no braking fallback |
| **escape time** $T^*$ | the latest predicted first contact over every candidate sequence and both reverse models |
| **inflated hull** | the hull enlarged by 0.15 m on each side, the geometry a collision is scored with |
| **margin** | the smallest predicted clearance of a passing plan |
| **plan** | a sequence of (rudder, throttle) commands per 0.5 s decision; NaN throttle is full astern |
| **recovery** | the manoeuvre after a candidate's commit time: turn, straighten, slow or brake |
| **recovery mode** | the state after an override, until the handback conditions hold |
| **rejoin command** | a line-of-sight course back to the path at cruise |
| **separating-axis gap** | the largest gap between the projections of two rectangles on their axes; positive means apart |
| **shadow mode** | the layer decides and is logged at every decision, but nothing it decides reaches the vessel |
| **snapshot** | the layer's view of one decision, from onboard estimates only |
| **trigger margin** | the clearance (0.15 m) the policy's command needs to pass untouched |
| **unchecked branch** | `last certificate` or `no escape`: the issued command did not pass the check |
