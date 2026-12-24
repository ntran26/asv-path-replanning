# RL policy: the environment (`env.py`)

Code reference for the Gymnasium environment `ASVLidarEnv`, in which the Paper 3 policy was trained and
evaluated. The class is written in three files of `asv-lidar/static_dynamic_obstacles/src/`:

| File | Content |
| --- | --- |
| `env.py` | reset, the step, perception, the observation, the reward's inputs, collisions and the goal |
| `env_scenarios.py` | `ScenarioMixin`: how an episode's scene is built (channel, path, panels, target, start state) |
| `env_info.py` | `InfoMixin`: what the environment reports (`info`, the panel, the statistics) |

A **mixin** is a class that only holds methods for another class to inherit. The three files therefore
make one class, and a method of any of them is called as `env.method()`. Two small modules serve them:
`polygon_geometry.py` (overlap and distance of polygons) and `safety_filters.py` (creates a safety layer
from its version number).

The environment ties together the modules of the other `rl_policy_*.md` documents:

- the vessel and sensors (`rl_policy_vessel_sensors.md`);
- the world and scenarios (`rl_policy_world.md`);
- perception and the observation (`rl_policy_perception.md`);
- the reward (`rl_policy_reward.md`).

The field bridge (`field_trials_bridge.md`) runs this same class with its sensor models replaced by
measured data.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Run one episode: reset the scene, then advance it 0.5 s per decision. |
| **Input** | an action in [-1, 1]: (rudder, throttle) |
| **Output** | the observation, the reward, the two end flags and `info` |
| **Run** | `python src/play.py` drives it by hand (from `static_dynamic_obstacles/`) |
| **Read first** | [rl_policy_perception.md](rl_policy_perception.md) and [rl_policy_reward.md](rl_policy_reward.md) |
| **Read next** | [rl_policy_training.md](rl_policy_training.md) |

## Contents

1. What one step does
2. Construction
3. Corridor helpers
4. Reset
5. Episode sources (`env_scenarios.py`): generated scenarios, layouts, hand-back starts
6. Perception and the observation
7. Collision geometry and the goal
8. The step
9. The emergency stop
10. The reward's inputs
11. Observation health, `info` and the panel (`env_info.py`)
12. Geometry helpers
13. Glossary

---

## 1. What one step does

```text
 action (rudder a0, throttle a1) in [-1, 1]
    │  [safety layer, when enabled]
    ▼
 command: rudder = 100·a0 %, rpm = cruise + delta·a1 (clipped), or a stop override
    ▼
 physics in 5 sub-steps of 0.1 s: vessel model, target motion, collision test
    ▼
 perception: ray-cast → gate → pool → cluster → track → contexts
    ▼
 observation (70 values)  →  reward (from the same contexts)  →  info
    ▼
 (obs, reward, terminated, truncated, info)
```

- A **Gymnasium** environment exposes `reset()` (start an episode, return the first observation)
  and `step(action)`. The step returns the next observation, the reward, `terminated` (the episode
  ended by an outcome: collision or goal) and `truncated` (ended by the time limit).
- One step is one 0.5 s decision. An episode lasts at most 180 steps (90 s).
- What the policy **sees** (a gated, pooled, noisy view) and what **counts** (exact hull geometry
  for collisions and the goal) are deliberately separate.

---

## 2. Construction

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.__init__ | def __init__ | super().__init__()

The constructor's options, by group:

- **scene:** the map and channel (a width, or a supplied channel), open water, facility walls, obstacles,
  the path and the number of targets;
- **scenario generator:** the curriculum stage, the seed namespace and the share of slow starts;
- **sensing:** pose noise, stale poses, ego noise, LiDAR dropout, an aft mask, detection dropout, track
  velocity noise and the motion classifier. Several of them are used by the robustness study only;
- **vessel, reward and safety layer:** vessel randomisation, the rudder limiter, the reward
  configuration and the emergency stop.

Every default comes from `constants.py`.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.__init__ | self.render_mode = | self._init_scenario_options()

Separate random streams serve the stale poses and the slow starts, so switching either on does not change
any other draw of a seeded episode. The scene attributes and the scenario options follow.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.__init__ | # Vessel | self._clear_state()

Builds the parts:

- the **vessel model**, re-drawn per episode when randomisation is on;
- the **LiDAR**, the **tracker** and the **pose noise**;
- the **reward function** and the **stop latch**;
- the **observation builder**, which owns the encounter contexts;
- the **observation and action spaces**: actions are a 2-vector in [−1, 1].

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._init_channel

The initial geometry: a supplied channel, the basin (default), or a straight channel of the given width.
Without a supplied channel, a new one is drawn in every episode.

---

## 3. Corridor helpers

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.corridor_breadths

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.corridor_bounds_x

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.local_channel_width

- `corridor_breadths` gives the width in hull breadths.
- `corridor_bounds_x` gives the channel's lateral extent.
- `local_channel_width` gives twice the clearance on the side the vessel deviates to, at its
  station. That is the width the path reward normalises by. In a channel it is simply the local
  width.

---

## 4. Reset

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._clear_state

Puts every per-episode variable back to its starting value: pose, motion, commands, the stop latch,
the scene, the path variables, the held estimates, the reward audit, the counters and the perception
statistics.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.reset | def reset | self._pose_noise.reset()

1. With a seed, all random streams are seeded (`_seed_streams`, below), so the episode is reproducible.
2. The state is cleared.
3. With randomisation on, a **new vessel** is drawn from its own seeded stream.
4. The model, LiDAR, tracker, safety layer, observer and pose noise are reset.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._seed_streams

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.reset | options = options or | self._start_redraw_depth -= 1

5. **The episode source** (section 5): a hand-back start, an explicit scenario dictionary, a
   generated scenario (supplied, or drawn when a stage is set), or the simple layout sampler.
6. The own ship is placed at the start, and a generated scenario sets its heading and speed
   (`_set_generated_start_state`, below).
7. Explicit obstacles or initial conditions are applied.
8. A stage may require a clear start (no panel within 0.30 m); a failing draw is redone, up to 20 times.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._set_generated_start_state

A generated scenario starts **at cruise** on the path heading, because the target was placed for an own
ship already moving. A share of episodes (`low_speed_start_frac`) starts slower: half from rest, half
below half cruise. This keeps a policy resuming after a stop in familiar territory.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._start_is_clear

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.reset | self.episode_seed = seed | return obs, {}

9. The first **perception** and path errors are computed. The progress counter is primed, so the
   first step does not score the distance from the path's origin.
10. The first **observation** is built and returned with an empty `info`.
11. A hand-back start replays its recorded prefix (section 5.3).

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._apply_initial_conditions

Explicit, reproducible starts for recovery training and replays: an initial heading, a heading
error, a lateral offset (or a fraction of the half-width), and an initial speed. A requested start
that would already be in collision is refused rather than silently changed.

---

## 5. Episode sources (`env_scenarios.py`)

### 5.1 The simple layout

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._sample_layout

A new channel or basin leg, the path, a random number of panels, and a target from `_sample_target`.
It is used only without a scenario stage.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._sample_target

At most one head-on target beyond the sensor's range. Half are placed on their own correct side of the
fairway, the rest near the centreline, so both "hold course" and "alter" cases occur. Every Paper 3 run
uses the scenario generator instead.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._set_channel_path

The path from the channel's Rule 9(a) station, with the start and goal at its ends. In a channel, it
starts the inset distance along, so the stern does not start outside or in the boundary band.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._build_path

A straight or curved path between a given start and goal.

### 5.2 Generated scenarios and stages

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.set_scenario_stage

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.define_stage

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.set_constants

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._stage_settings

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._stage_param

- `set_scenario_stage` switches the curriculum stage (from the next reset). A stage may also set a
  share of field-layout scenarios.
- `define_stage` adds a stage in this process and switches to it.
- `set_constants` changes run-time switches in this worker process.
- `_stage_param` reads one option of the current stage, or its default.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.set_field_mix

A field-layout scenario takes about 2 s to draw, so a background thread keeps some ready when `prefetch`
is set.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._draw_scenario

1. A stage may **replay a layout this worker collided in** (failure replay), or draw a
   **field-layout** scenario for a set share of episodes.
2. Otherwise the generator for the current stage draws one. The encounter class is chosen once by
   the stage's weights, then up to 20 seeds are tried. Redrawing the class for each seed would
   under-represent the classes that often fail to construct.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._load_generated

3. The scenario's channel, boundary, confinement geometry and path are installed. The own ship
   starts at `own_start_s` along the leg.
4. The target is created with its behaviour and options (speed profile, stop box).
5. The panels: a fixed layout (Paper 2's deployment set), or drawn panels kept clear of the
   encounter.
6. Some stages require the encounter to be **space-time solvable**; an unsolvable draw is replaced,
   up to 30 times.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._obstacles_clear_of_encounter

Panels must not decide the encounter for the policy. Two kinds are dropped (not moved):

- panels within ±40 % of the TCPA × cruise of the own ship's travel around the closest approach (a
  stage may relax this);
- panels within 2 m of the target's spawn.

Deliberately placed **flagged** panels are then added.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._flagged_panels

Two kinds of panel placed on purpose:

- **conflict:** beside the path just before the closest approach, on the side the compliant turn
  would use, so the textbook turn runs out of water;
- **occlusion:** on the initial line of sight to the target, so it is hidden at first.

Each is moved outward in 0.25 m steps until the layout still has a route (A\*).

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._feasible_layout

Draws panels and redraws up to 20 times until the A\* route check passes, then thins the layout,
nearest-the-path panel first.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.sample_obstacles

Calls Paper 2's sampler.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._load_scenario

Builds an episode from an explicit dictionary (start, goal, width, path, obstacles, targets), for tests
and named cases.

### 5.3 Hand-back starts

A recovery-training option, off in the baseline. A share of episodes begins where a safety layer handed
the helm back to the policy: slow, off heading, near a wall.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.set_start_pool

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._draw_handback

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._replay_handback

The recorded steps before the hand-back are replayed, placing the own ship on its recorded state each
step, so the targets, tracker and contexts are where they were.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._jittered

The last state is varied by ±10° and ±20 % of speed, kept only if still clear.

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin.own_state

@code static_dynamic_obstacles/src/env_scenarios.py::ScenarioMixin._set_own_state

---

## 6. Perception and the observation

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.estimated_pose

The pose the controller last received. Reading it never draws new noise.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._perceive

The perception step, the part the field bridge replaces with measured data:

1. **Ray-cast** the scene (panels, target hulls and the facility walls) with the LiDAR. The corridor
   boundary is **not** in the scene: it is a map polygon, invisible to the sensor.
2. **Stale pose.** With probability `pose_stale_prob` (0 in Paper 3), the frame keeps the previous
   pose, as the July bridge sometimes did. Otherwise a new noisy pose and ego estimate are taken.
   The first frame is never stale.
3. Returns are lifted from the **sensor's** position (0.86 m ahead) at the estimated pose.
4. **Gate** the returns outside the boundary polygon. The facility walls make this a real filter in
   simulation too.
5. **Pool the gated scan** into the 27 sectors. Pooling the raw scan would let 624 of the 720 wall
   returns into the obstacle branch.
6. The 7 **boundary rays** from the estimated pose.
7. **Track:** on a stale frame the tracker is not fed and its prediction time accumulates.
   Otherwise the gated scan is clustered, and the tracker updated with the clusters and the raw
   scan (for the motion test).
8. The **dynamic tracks** become the targets for the encounter logic. With an optional switch, the
   static returns (`_static_returns`) are kept for the room check.
9. Perception metrics are updated.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._static_returns

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._update_perception_metrics

While the true target is within the sensor's range: steps visible, steps tracked (a dynamic track
within one hull length of it, so a phantom does not count), and the range at first acquisition.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._observe

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._get_obs

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._build_observation

`_get_obs` builds the observation once per frame, keeps it for the step and returns copies.

1. The measured ego motion and estimated pose give the own velocity in the world frame,
   $v = (u\sin\psi + v\cos\psi,\ u\cos\psi - v\sin\psi)$.
2. The **course** over ground is the direction of that velocity, but below the noise floor (0.1 m/s)
   the heading is used, because the course of a vessel at rest is meaningless.
3. The **path errors** are computed from the estimated pose and course.
4. The observation builder assembles the 70 values, building the encounter contexts on the way. The
   environment passes the map (path, boundary, arc length) for the admissibility check, and the
   previous **executed** action.
5. Diagnostic ground truth (true range, true class) is attached to the contexts from the true
   state. It never reaches the policy's inputs.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.encounter_contexts

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._measured_ego

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._sample_ego

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._own_velocity

@code static_dynamic_obstacles/src/env.py::_world_velocity

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._update_path_errors

- `encounter_contexts` returns the contexts of the last observation.
- `_measured_ego` returns the last ego estimate (the stop latch reads it too).
- `_sample_ego` returns the true surge, sway and yaw rate plus normal noise (0.05 m/s and 1°/s),
  drawn once per fresh frame.
- `_own_velocity` converts body velocity to the world frame.
- `_update_path_errors` projects the **true** pose onto the path, for the reward's errors and
  progress.

---

## 7. Collision geometry and the goal

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.hull_polygon

The collision hull: a rectangle of the length and beam, each plus twice the 0.15 m margin, centred
on the position and rotated by the heading.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.collision_kind

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._border_clearance

- `_border_clearance` is the smallest distance from the hull's corners to an **axis-aligned**
  envelope: the channel's lateral extent in x, and the map's 0–25 m in y. It is negative once
  outside.
- `collision_kind` tests in this order: a boundary collision is a negative clearance; an obstacle or
  target collision is an overlap of the hull with a panel or with the target's hull. The three kinds are
  reported separately in all evaluations.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._reached_goal

The goal is reached within 0.5 m of the goal point, or with less than 1.25 m of path left and
within 1.60 m of the path. A vessel past the end of the path and outside the lateral radius does not
count, because the signed cross-track error is also zero on the path's extension beyond its end.

---

## 8. The step

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step

One decision, in the order of the calls:

1. The clock advances 0.5 s, and the **safety layer** may replace the action (`_filter_action`).
2. The action becomes rudder and propulsion commands (`_set_commands`), and the vessel and target move
   for 0.5 s (`_simulate_interval`). The speed and course over ground come from this movement.
3. **Perceive**, update the path errors, the track and the distance to the goal.
4. **Outcomes:**
   - terminated by a collision or the goal;
   - truncated at 180 steps when not terminated. Truncation lets the learner bootstrap the final
     state's value.
5. **Observation first, then the reward**: the reward reads the encounter contexts the observation
   just built, so both use one derivation of the encounter.
6. `info`, the previous action and the previous arc length are updated, and the window drawn.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._filter_action

@code static_dynamic_obstacles/src/safety_filters.py::create_safety_filter

When the stop is enabled and `SAFETY_VERSION` is 2 or more, a predictive filter of that version, or one
installed from outside, may replace the action before anything is commanded. The Paper 3 policy is
reported with the layer off; the layer is described in `safety_layer.md`.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._set_commands

- The rudder is 100 × a0 percent. An optional rate limiter (off) would allow at most 50 %/s of change.
- The propulsion is cruise + delta × a1, clipped to the stage's floor and ceiling (or fixed at cruise),
  unless a stop overrides it.
- The **executed action** is the command actually issued, mapped back to [−1, 1]. The next
  observation includes it, so the policy sees what really happened under a stop.
- A safety layer that models its actuators is told the issued command.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._propulsion_override

The **stop latch** (section 9) comes first, then a safety layer's brake: full astern while the measured
surge is above the stop speed, then zero.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._simulate_interval

**Physics in 5 sub-steps of 0.1 s.** A target closing at up to 1.3 m per step could pass through the hull
between decisions. Each sub-step:

- advances the vessel model;
- moves the target with its behaviour model (it sees the own ship's state) and clamps it to its
  fairway;
- tests for a collision, which ends the loop.

While braking, the astern impulse is accumulated: the astern speed the real vessel would overshoot to.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._keep_for_replay

A collision on a fixed layout may be stored for failure replay.

---

## 9. The emergency stop

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.request_emergency_stop

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._emergency_stop_override

Runs the stop latch (`field_trials_bridge.md`, section 6) once per step:

- It reads the contexts of the **previous** observation, what the controller perceived when it
  chose this step's action, and the **measured** surge, noise included, because a latch on the
  water only has the estimate.
- A pending manual request starts a stop. With the `supervisor` trigger (and no newer safety layer),
  `stop_required` may start one automatically.
- `update` advances the latch, with release allowed once `danger_passed`, and returns the override
  S2, or `None`.

---

## 10. The reward's inputs

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._reward_state

Assembles the reward state from the **true** state:

- surge, sway, and yaw rate converted to rad/s once, so the COLREGs thresholds are never compared in
  mixed units;
- the heading, and the perceived heading and surge;
- the path errors, local width, path yaw rate and progress;
- the true clearances (held for the step, so the panel shows the same numbers);
- the true domain intrusion;
- the action changes, the step and the stop flag.

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._reward

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._hull_boundary_distance

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv._nearest_obstacle_clearance

- `_hull_boundary_distance` is the hull's distance to the boundary **polygon**, 0 once a corner is
  outside. This is the reward's boundary distance, measured against the polygon. The collision test
  of section 7 uses the axis-aligned envelope.
- `_nearest_obstacle_clearance` is the hull-to-panel gap to the nearest panel within ±135° of the bow,
  so the policy is never charged for proximity it cannot see.

---

## 11. Observation health, `info` and the panel (`env_info.py`)

@code static_dynamic_obstacles/src/env_info.py::normalised_indices

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._record_obs_health

The **clip-rate detector**. For each branch it counts how often a value sits at its normaliser's
limit, which means the feature carries no information there:

- only real normalisers count (not sine/cosine pairs, the class one-hot or the presence bit), as
  `normalised_indices` selects them;
- the lower limit counts only for signed branches, since a sector at 0 (nothing in range) is normal;
- the extremes of each branch are kept.

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._build_info

One step's `info` dictionary:

- the path errors, speeds and yaw rate (in both units);
- the command (rpm, S2, rudder) and the stop latch's state;
- the stale-pose flags and the actions;
- the clearances, the widths, the step and time;
- the perception metrics (tracks, acquisition range, coasting, dropped detections, visibility and
  tracking, misclassification);
- the encounter class and crossing sides;
- the **collision kind** (boundary, obstacle and target reported separately), goal and time-out;
- the scenario details, and every reward key;
- the render panel's data, built once here so the display never computes its own numbers.

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._governing_context

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._panel_view

The structured data the render panel draws:

- the run (seed, scenario, step, widths);
- the own ship (pose, motion, speed reference and gate, path yaw rate, commands, stop latch,
  smoothness inputs);
- the reward (rows per term, totals, dominant term, hierarchy warnings);
- the observation health, and the clearances (with the domain margin from **truth**, so an intrusion
  the tracker missed is still visible);
- the COLREGs and perception blocks of the governing target.

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._reward_rows

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._obs_health_rows

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._colregs_block

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._perception_block

The panel's detail rows:

- **reward rows:** instantaneous, weighted, episode sum and episode range per term. The range column
  is the detector for a term stuck at a constant offset;
- **observation health rows:** clip rate and extremes per branch;
- **the COLREGs block:** class, state, sense, gates, sub-terms with their explanations, and the
  Rule 8 parts;
- **the perception block:** the track against the truth.

@code static_dynamic_obstacles/src/env_info.py::InfoMixin._true_domain_margin

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.render

@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.close

`render` draws the window (pygame, loaded only in `human` mode), and `close` closes it.

---

## 12. Geometry helpers

@code static_dynamic_obstacles/src/polygon_geometry.py::polygons_overlap

The separating-axis test for two convex polygons (`rl_policy_world.md`, section 6.5).

@code static_dynamic_obstacles/src/polygon_geometry.py::polygon_gap

The exact closest distance between two convex polygons, and where it occurs on the second. For
disjoint convex shapes, the closest pair is a vertex of one and a point on an edge of the other, so
every vertex is projected onto every edge, both ways. It is vectorised with `einsum`.

@code static_dynamic_obstacles/src/polygon_geometry.py::wrap180

An angle in [−180°, 180°).

Run as a program, `env.py` starts the manual-control harness (`play.py`).

---

## 13. Glossary

| Term | Meaning |
| --- | --- |
| Gymnasium | the standard Python interface for reinforcement-learning environments |
| Terminated / truncated | ended by an outcome / ended by the time limit |
| Executed action | the command actually issued (after a stop or a safety layer), mapped back to [−1, 1] |
| Sub-step | one of the 0.1 s physics steps inside a 0.5 s decision |
| Stale pose | a frame that reuses the previous pose (the July bridge's behaviour; off in Paper 3) |
| Curriculum stage | the scenario distribution used at a given point of training |
| Hand-back start | an episode begun from where a safety layer returned control |
| Clip rate | how often an observation value sits at its normaliser's limit |
| Governing target | the target the COLREGs group scored against, or the nearest |
