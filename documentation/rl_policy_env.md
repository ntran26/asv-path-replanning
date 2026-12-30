<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_env.md and the source code; edit the template or templates/descriptions, not this file. -->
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

- [1. What one step does](#1-what-one-step-does)
- [2. Construction](#2-construction)
- [3. Corridor helpers](#3-corridor-helpers)
- [4. Reset](#4-reset)
- [5. Episode sources (`env_scenarios.py`)](#5-episode-sources-env_scenariospy)
- [6. Perception and the observation](#6-perception-and-the-observation)
- [7. Collision geometry and the goal](#7-collision-geometry-and-the-goal)
- [8. The step](#8-the-step)
- [9. The emergency stop](#9-the-emergency-stop)
- [10. The reward's inputs](#10-the-rewards-inputs)
- [11. Observation health, `info` and the panel (`env_info.py`)](#11-observation-health-info-and-the-panel-env_infopy)
- [12. Geometry helpers](#12-geometry-helpers)
- [13. Glossary](#13-glossary)
- [Index](#index)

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

The constructor's options, by group:

- **scene:** the map and channel (a width, or a supplied channel), open water, facility walls, obstacles,
  the path and the number of targets;
- **scenario generator:** the curriculum stage, the seed namespace and the share of slow starts;
- **sensing:** pose noise, stale poses, ego noise, LiDAR dropout, an aft mask, detection dropout, track
  velocity noise and the motion classifier. Several of them are used by the robustness study only;
- **vessel, reward and safety layer:** vessel randomisation, the rudder limiter, the reward
  configuration and the emergency stop.

Every default comes from `constants.py`.

<details>
<summary>Source: <code>ASVLidarEnv.__init__</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L63"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 63–97 (35 lines)</summary>

```python
def __init__(self, render_mode: Optional[str] = None, *,
             # scene
             map_width: float = cfg.MAP_WIDTH,
             map_height: float = cfg.MAP_HEIGHT,
             corridor_width: Optional[float] = None,
             channel: Optional[object] = None,
             geometry_mode: Optional[str] = None,            # "basin" or "channel"
             open_water: bool = False,
             facility_walls: bool = cfg.SIMULATE_FACILITY_WALLS,
             max_obs: int = cfg.MAX_OBS,
             path_mode: str = cfg.PATH_MODE,
             curve_prob: float = cfg.CURVE_PROB,
             lookahead_fraction: float = cfg.LOOKAHEAD_FRACTION,
             n_max_targets: int = cfg.N_MAX_TARGETS,
             no_target_prob: float = cfg.NO_TARGET_EPISODE_PROB,
             # scenario generator (None: a simple scene, see env_scenarios.py)
             scenario_stage: Optional[int] = None,
             scenario_namespace: str = "training",
             low_speed_start_frac: float = 0.0,
             # sensing
             pose_noise: bool = True,
             pose_stale_prob: float = cfg.POSE_STALE_PROB,
             ego_speed_noise: float = cfg.EGO_SPEED_NOISE,
             ego_yaw_rate_noise_dps: float = cfg.EGO_YAW_RATE_NOISE_DPS,
             lidar_dropout_p: float = cfg.LIDAR_DROPOUT_P,
             aft_mask_half_deg: float = cfg.LIDAR_AFT_MASK_HALF_DEG,
             detection_dropout_p: float = cfg.DETECTION_DROPOUT_P,
             track_velocity_noise: float = cfg.TRACK_VELOCITY_NOISE,
             motion_classifier: str = cfg.MOTION_CLASSIFIER,
             # vessel, reward and safety layer
             vessel_randomisation: Optional[float] = cfg.VESSEL_RANDOMISATION_SCALE,
             command_rate_limit: bool = cfg.RUDDER_COMMAND_LIMIT,
             reward_config: Optional[RewardConfig] = None,
             emergency_stop: bool = cfg.EMERGENCY_STOP_ENABLED) -> None:
    super().__init__()
```

</details>

Separate random streams serve the stale poses and the slow starts, so switching either on does not change
any other draw of a seeded episode. The scene attributes and the scenario options follow.

<details>
<summary>Source: <code>ASVLidarEnv.__init__</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L98"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 98–126 (29 lines)</summary>

```python
self.render_mode = render_mode
self.renderer = None

# Separate random streams, so switching one option on leaves the other draws as they were.
self._rng = np.random.default_rng()
self._stale_rng = np.random.default_rng()
self._start_rng = np.random.default_rng()

# Scene
self.map_width, self.map_height = float(map_width), float(map_height)
self.wall_polygon = corridor.facility_walls((self.map_width, self.map_height))
self.facility_walls = bool(facility_walls)
self.open_water = bool(open_water)
self.max_obs = int(max_obs)
self.path_mode = self.path_mode_used = str(path_mode)
self.curve_prob = float(curve_prob)
self.lookahead_fraction = float(lookahead_fraction)
self.n_max_targets = int(n_max_targets)
self.no_target_prob = float(no_target_prob)
self._init_channel(channel, corridor_width, geometry_mode)
self.scenario_stage = None if scenario_stage is None else int(scenario_stage)
self.scenario_namespace = str(scenario_namespace)
self.scenario_mode_used = "normal"
self._generator: Optional[scenarios.ScenarioGenerator] = None
self.low_speed_start_frac = float(low_speed_start_frac)
self.start_speed = float(cfg.U_NOM)
self.forced_num_obs: Optional[int] = None                 # set by tests to fix the scene
self.forced_targets: Optional[List[targets.Target]] = None
self._init_scenario_options()
```

</details>

Builds the parts:

- the **vessel model**, re-drawn per episode when randomisation is on;
- the **LiDAR**, the **tracker** and the **pose noise**;
- the **reward function** and the **stop latch**;
- the **observation builder**, which owns the encounter contexts;
- the **observation and action spaces**: actions are a 2-vector in [−1, 1].

<details>
<summary>Source: <code>ASVLidarEnv.__init__</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L128"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 128–155 (28 lines)</summary>

```python
# Vessel
self.model = ship.ShipModel()
self.vessel_randomisation = None if vessel_randomisation is None else float(vessel_randomisation)
self.command_rate_limit = bool(command_rate_limit)

# Sensing
self.lidar = Lidar(aft_mask_half_deg=aft_mask_half_deg, dropout_p=lidar_dropout_p, rng=self._rng)
self.tracker = tracking.Tracker(dropout_p=detection_dropout_p, velocity_noise=track_velocity_noise,
                                classifier=motion_classifier, rng=self._rng)
self._pose_noise = boundary_raycast.PoseNoise(self._rng) if pose_noise else None
self.pose_stale_prob = float(pose_stale_prob)
self.ego_speed_noise = float(ego_speed_noise)
self.ego_yaw_rate_noise_dps = float(ego_yaw_rate_noise_dps)
self.static_points = None                                 # used with ADMISSIBILITY_STATIC only

# Reward and safety layer
self.reward_fn = RewardFunction(reward_config or RewardConfig())
self.estop_enabled = bool(emergency_stop)
self.estop = estop.EmergencyStop(
    stop_speed=cfg.ESTOP_STOP_SPEED, min_hold_s=cfg.ESTOP_MIN_HOLD_S,
    max_hold_s=cfg.ESTOP_MAX_HOLD_S, max_brake_s=cfg.ESTOP_MAX_BRAKE_S)
self._clear_safety_filter()

# Policy interface: rudder and propulsion, each in [-1, 1]
self.observer = ObservationBuilder(self.n_max_targets)
self.observation_space = observation_space(self.n_max_targets)
self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
self._clear_state()
```

</details>

<a id="env.ASVLidarEnv._init_channel"></a>

### `ASVLidarEnv._init_channel()`

A supplied channel is kept for every episode.

```python
ASVLidarEnv._init_channel(channel, corridor_width, geometry_mode) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `channel` |  | a geometry to keep for every episode, or None |
| `corridor_width` | `Optional[float]` | width of the channels to draw [m], or None |
| `geometry_mode` | `Optional[str]` | `basin` or `channel`; None works it out from the other two |

**How it works**

The initial geometry: a supplied channel, the basin (default), or a straight channel of the given width.
Without a supplied channel, a new one is drawn in every episode.

**Used by** `ASVLidarEnv.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L157"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 157–172 (16 lines)</summary>

```python
def _init_channel(self, channel, corridor_width: Optional[float], geometry_mode: Optional[str]) -> None:
    """A supplied channel is kept for every episode.  Otherwise a width asks for channels
    of that width, and without either the default geometry is used."""
    self.resample_channel = channel is None
    if geometry_mode is None:
        geometry_mode = ("channel" if channel is not None or corridor_width is not None
                         else cfg.DEFAULT_GEOMETRY_MODE)
    self.geometry_mode = str(geometry_mode)
    if channel is not None:
        self.corridor_width = float(channel.nominal_width)
    else:
        self.corridor_width = float(corridor_width if corridor_width is not None else self.map_width)
        channel = (corridor.sample_basin(np.random.default_rng(0)) if self.geometry_mode == "basin"
                   else corridor.rectangle(self.corridor_width))
    self.channel = channel
    self.boundary_polygon = channel.polygon()
```

</details>

---

## 3. Corridor helpers

**`corridor_breadths`, `corridor_bounds_x` and `local_channel_width`**

- `corridor_breadths` gives the width in hull breadths.
- `corridor_bounds_x` gives the channel's lateral extent.
- `local_channel_width` gives twice the clearance on the side the vessel deviates to, at its
  station. That is the width the path reward normalises by. In a channel it is simply the local
  width.

<a id="env.ASVLidarEnv.corridor_breadths"></a>

### `ASVLidarEnv.corridor_breadths`

Channel width in ship breadths.

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L673), lines 673–676</sub>

```python
@property
def corridor_breadths(self) -> float:
    """Channel width in ship breadths."""
    return self.corridor_width / cfg.BREADTH
```

<a id="env.ASVLidarEnv.corridor_bounds_x"></a>

### `ASVLidarEnv.corridor_bounds_x()`

Smallest and largest x of the channel edges.

```python
ASVLidarEnv.corridor_bounds_x() -> Tuple[float, float]
```

**Returns** `Tuple[float, float]`

**Used by** [`ASVLidarEnv._border_clearance`](#env.ASVLidarEnv._border_clearance), [`env_scenarios.ScenarioMixin._sample_target`](#env_scenarios.ScenarioMixin._sample_target), `metrics.EpisodeRecorder.observe`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L678), lines 678–682</sub>

```python
def corridor_bounds_x(self) -> Tuple[float, float]:
    """Smallest and largest x of the channel edges."""
    left, right = self.channel.edges()
    xs = np.concatenate([left[:, 0], right[:, 0]])
    return float(xs.min()), float(xs.max())
```

<a id="env.ASVLidarEnv.local_channel_width"></a>

### `ASVLidarEnv.local_channel_width()`

Twice the distance from the path to the edge on the side of the deviation.

```python
ASVLidarEnv.local_channel_width() -> float
```

**Returns** `float`

**Used by** [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state), [`env_info.InfoMixin._build_info`](#env_info.InfoMixin._build_info), [`env_info.InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L684), lines 684–687</sub>

```python
def local_channel_width(self) -> float:
    """Twice the distance from the path to the edge on the side of the deviation.  In a
    channel this is its width at the vessel's position."""
    return 2.0 * self.channel.half_width_on_side(self.s_along + self.path_start_s, self.cross_track_error)
```

---

## 4. Reset

<a id="env.ASVLidarEnv._clear_state"></a>

### `ASVLidarEnv._clear_state()`

Set every per-episode variable to its starting value.

```python
ASVLidarEnv._clear_state() -> None
```

**How it works**

Puts every per-episode variable back to its starting value: pose, motion, commands, the stop latch,
the scene, the path variables, the held estimates, the reward audit, the counters and the perception
statistics.

**Used by** `ASVLidarEnv.__init__`, `ASVLidarEnv.reset`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L254"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 254–311 (58 lines)</summary>

```python
def _clear_state(self) -> None:
    self.step_count = 0
    self.elapsed_time = 0.0
    self.episode_seed: Optional[int] = None

    # Own ship: position m, heading deg, yaw rate deg/s, surge and sway m/s
    self.asv_x = self.asv_y = 0.0
    self.asv_h = self.asv_w = 0.0
    self.u_body = self.v_body = 0.0
    self.speed_mps = 0.0
    self.asv_path: List[Tuple[float, float]] = []

    # Commands: rudder in % of full, propeller rpm, propulsion servo in %
    self.rudder = self.rpm = self.propulsion_s2 = 0.0
    self.prev_action = np.zeros(2, dtype=np.float32)          # the policy's last action
    self._executed_action = np.zeros(2, dtype=np.float32)     # after the safety layer and limits
    self.estop.reset()
    self._estop_request: Optional[str] = None
    self._estop_started = False
    self._estop_reverse_dv = 0.0

    # Scene
    self.scenario = None
    self.obstacles: List[List[Tuple[float, float]]] = []
    self.targets: List[targets.Target] = []
    self.target_spawn_regime = "none"
    self._confine_geom = self._confine_poly = None            # where the target may go
    self.start_x = self.start_y = 0.0
    self.goal_x = self.goal_y = self.distance_to_goal = 0.0

    # Path following
    self.path: Optional[ReferencePath] = None
    self.path_start_s = self.s_along = self.prev_s_along = 0.0
    self.cross_track_error = self.course_error = self.lookahead_course_error = 0.0
    self.r_path = 0.0
    self.closest_idx = self.lookahead_idx = 0
    self.tgt_x = self.tgt_y = self.lookahead_x = self.lookahead_y = 0.0

    # Perception.  The held estimates are the last ones received.
    self.gated_ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE)
    self.sector_closeness = np.zeros(cfg.LIDAR_SECTORS, dtype=np.float32)
    self.boundary_closeness = np.zeros(cfg.BOUNDARY_RAYS, dtype=np.float32)
    self.tracks: List[tracking.Track] = []
    self._pose_hold: Optional[Tuple[float, float, float]] = None
    self._ego_hold: Optional[Tuple[float, float, float]] = None
    self._has_frame = False
    self.pose_stale = False
    self.stale_frames = 0
    self._tracker_dt = 0.0                                    # time since the last tracker update
    self._obs_cache: Optional[Dict[str, np.ndarray]] = None
    self._obs_fresh = self._obs_hold = None

    # Reward and reporting
    self.reward_fn.reset()
    self.last_reward = self.last_reward_state = self.last_panel = None
    self._clearances = (float("inf"), float("inf"))           # hull to boundary, hull to obstacle
    self.true_border_clearance = min(self.corridor_width, self.map_height)
    self._clear_statistics()
```

</details>

1. With a seed, all random streams are seeded (`_seed_streams`, below), so the episode is reproducible.
2. The state is cleared.
3. With randomisation on, a **new vessel** is drawn from its own seeded stream.
4. The model, LiDAR, tracker, safety layer, observer and pose noise are reset.

<details>
<summary>Source: <code>ASVLidarEnv.reset</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L177"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 177–193 (17 lines)</summary>

```python
def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
    """Start an episode.  `options` may hold `scenario` or `generated` (see
    env_scenarios.py), `obstacles`, and the start offsets of `_apply_initial_conditions`."""
    super().reset(seed=seed)
    if seed is not None:
        self._seed_streams(int(seed), seed)
    self._clear_state()
    if self.vessel_randomisation is not None:
        hull_rng = self._rng if seed is None else np.random.default_rng(int(seed) + 104_729)
        self.model.set_params(ship.sample_params(hull_rng, scale=self.vessel_randomisation))
    self.model.reset()
    self.lidar.reset()
    self.tracker.reset()
    self._clear_safety_filter()
    self.observer.reset()
    if self._pose_noise is not None:
        self._pose_noise.reset()
```

</details>

5. **The episode source** (section 5): a hand-back start, an explicit scenario dictionary, a
   generated scenario (supplied, or drawn when a stage is set), or the simple layout sampler.
6. The own ship is placed at the start, and a generated scenario sets its heading and speed
   (`_set_generated_start_state`, below).
7. Explicit obstacles or initial conditions are applied.
8. A stage may require a clear start (no panel within 0.30 m); a failing draw is redone, up to 20 times.

<a id="env.ASVLidarEnv._seed_streams"></a>

### `ASVLidarEnv._seed_streams()`

Seed the random streams of the episode.

```python
ASVLidarEnv._seed_streams(seed, original_seed) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `seed` | `int` | seed of the staleness and start streams |
| `original_seed` |  | seed as given to `reset()`, possibly None |

**Used by** `ASVLidarEnv.reset`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L240), lines 240–247</sub>

```python
def _seed_streams(self, seed: int, original_seed) -> None:
    np.random.seed(original_seed)
    self._rng = np.random.default_rng(original_seed)
    self.lidar.rng = self.tracker.rng = self._rng
    if self._pose_noise is not None:
        self._pose_noise.rng = self._rng
    self._stale_rng = np.random.default_rng(seed + 7_919)
    self._start_rng = np.random.default_rng(seed + 15_485_863)
```

<details>
<summary>Source: <code>ASVLidarEnv.reset</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L195"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 195–221 (27 lines)</summary>

```python
options = options or {}
handback = self._draw_handback(options)
if handback is not None:
    options = dict(options, generated=handback["built"])
if options.get("scenario") is not None:
    self._load_scenario(options["scenario"])
elif options.get("generated") is not None or self.scenario_stage is not None:
    self._load_generated(options.get("generated"))
else:
    self._sample_layout()

self.asv_x, self.asv_y = self.start_x, self.start_y
if self.scenario is not None:
    self._set_generated_start_state()
if "obstacles" in options:
    self.obstacles = [[tuple(map(float, p)) for p in polygon] for polygon in options["obstacles"]]
self._apply_initial_conditions(options)

drawn = handback is None and options.get("generated") is None and options.get("scenario") is None
if drawn and self._stage_param("start_clear", False) and not self._start_is_clear():
    self.start_redraws += 1
    if self._start_redraw_depth < 20:
        self._start_redraw_depth += 1
        try:
            return self.reset(options=options)
        finally:
            self._start_redraw_depth -= 1
```

</details>

<a id="env_scenarios.ScenarioMixin._set_generated_start_state"></a>

### `ScenarioMixin._set_generated_start_state()`

Generated encounters assume the own ship already at cruise speed on the path heading.

```python
ScenarioMixin._set_generated_start_state() -> None
```

**How it works**

A generated scenario starts **at cruise** on the path heading, because the target was placed for an own
ship already moving. A share of episodes (`low_speed_start_frac`) starts slower: half from rest, half
below half cruise. This keeps a policy resuming after a stop in familiar territory.

**Used by** `env.ASVLidarEnv.reset`

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L386), lines 386–396</sub>

```python
def _set_generated_start_state(self) -> None:
    """Generated encounters assume the own ship already at cruise speed on the path
    heading.  A share `low_speed_start_frac` starts slow or at rest instead."""
    self.asv_h = float(self.scenario.own_heading) % 360.0
    speed = float(cfg.U_NOM)
    if self.low_speed_start_frac > 0.0 and self._start_rng.uniform() < self.low_speed_start_frac:
        speed = (0.0 if self._start_rng.uniform() < cfg.LOW_SPEED_START_ZERO_SHARE
                 else float(self._start_rng.uniform(0.0, 0.5 * cfg.U_NOM)))
    self.start_speed = self.u_body = speed
    self.model._s[3, 0] = math.radians(self.asv_h)
    self.model._s[0, 0] = speed
```

9. The first **perception** and path errors are computed. The progress counter is primed, so the
   first step does not score the distance from the path's origin.
10. The first **observation** is built and returned with an empty `info`.
11. A hand-back start replays its recorded prefix (section 5.3).

<a id="env_scenarios.ScenarioMixin._start_is_clear"></a>

### `ScenarioMixin._start_is_clear()`

No contact at the start, and `START_CLEARANCE_M` to every panel.

```python
ScenarioMixin._start_is_clear() -> bool
```

**Returns** `bool`

**Used by** `env.ASVLidarEnv.reset`

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L427), lines 427–434</sub>

```python
def _start_is_clear(self) -> bool:
    """No contact at the start, and `START_CLEARANCE_M` to every panel."""
    hull = self.hull_polygon()
    if self.collision_kind(hull) is not None:
        return False
    from paper2_set import polygon_distance
    return all(polygon_distance(np.asarray(hull, dtype=float), np.asarray(polygon, dtype=float))
               >= START_CLEARANCE_M for polygon in self.obstacles)
```

<details>
<summary>Source: <code>ASVLidarEnv.reset</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L223"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 223–238 (16 lines)</summary>

```python
self.episode_seed = seed
self.asv_path = [(self.asv_x, self.asv_y)]
self._update_distance_to_goal()
self._perceive()
self.true_border_clearance = self._border_clearance(self.hull_polygon())
self._update_path_errors(course_deg=self.asv_h)
self.prev_s_along = self.s_along          # progress is measured from here
self.render()
obs = self._observe()

if handback is not None:
    replayed = self._replay_handback(handback)
    if replayed is not None:
        return replayed, {"handback_start": True}
    return self.reset(options={"_no_handback": True})
return obs, {}
```

</details>

<a id="env_scenarios.ScenarioMixin._apply_initial_conditions"></a>

### `ScenarioMixin._apply_initial_conditions()`

Start offsets asked for in `options`: `initial_heading_deg`, `initial_heading_error_deg` (or `recovery_heading_deg`), `initial_lateral_offset_m` (or `recovery_fraction` of the half-width) and `initial_speed`.

```python
ScenarioMixin._apply_initial_conditions(options) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `options` | `dict` | options given to `reset()` |

**Raises** `ValueError`

**How it works**

Explicit, reproducible starts for recovery training and replays: an initial heading, a heading
error, a lateral offset (or a fraction of the half-width), and an initial speed. A requested start
that would already be in collision is refused rather than silently changed.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L398"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 398–425 (28 lines)</summary>

```python
def _apply_initial_conditions(self, options: dict) -> None:
    """Start offsets asked for in `options`: `initial_heading_deg`,
    `initial_heading_error_deg` (or `recovery_heading_deg`), `initial_lateral_offset_m`
    (or `recovery_fraction` of the half-width) and `initial_speed`.  An impossible start
    raises an error."""
    if "initial_heading_deg" in options:
        self.asv_h = float(options["initial_heading_deg"]) % 360.0
    heading_error = float(options.get("recovery_heading_deg",
                                      options.get("initial_heading_error_deg", 0.0)))
    half_width = 0.5 * self.channel.width_at_s(self.path_start_s)
    lateral = float(options.get("initial_lateral_offset_m",
                                float(options.get("recovery_fraction", 0.0)) * half_width))
    tangent = self.path.tangent(0)
    self.asv_x += lateral * float(tangent[1])
    self.asv_y -= lateral * float(tangent[0])
    self.asv_h = (self.asv_h + heading_error) % 360.0
    self.model._s[3, 0] = math.radians(self.asv_h)
    if "initial_speed" in options:
        speed = float(options["initial_speed"])
        if not np.isfinite(speed) or speed < 0.0:
            raise ValueError("initial_speed must be finite and nonnegative")
        self.start_speed = self.u_body = speed
        self.model._s[0, 0] = speed
    if not np.isfinite([self.asv_x, self.asv_y, self.asv_h]).all():
        raise ValueError("initial pose must be finite")
    if ((lateral or heading_error or "initial_heading_deg" in options)
            and self.collision_kind(self.hull_polygon()) is not None):
        raise ValueError("requested recovery start intersects a boundary or obstacle")
```

</details>

---

## 5. Episode sources (`env_scenarios.py`)

### 5.1 The simple layout

<a id="env_scenarios.ScenarioMixin._sample_layout"></a>

#### `ScenarioMixin._sample_layout()`

A simple scene: random channel or basin, panels, and at most one head-on target.

```python
ScenarioMixin._sample_layout() -> None
```

**How it works**

A new channel or basin leg, the path, a random number of panels, and a target from `_sample_target`.
It is used only without a scenario stage.

**Used by** `env.ASVLidarEnv.reset`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L316"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 316–335 (20 lines)</summary>

```python
def _sample_layout(self) -> None:
    """A simple scene: random channel or basin, panels, and at most one head-on target."""
    if self.resample_channel:
        width = (self.corridor_width, self.corridor_width)
        self.channel = (corridor.sample_basin(self._rng) if self.geometry_mode == "basin"
                        else corridor.sample(self._rng, width_range=width))
        self.boundary_polygon = self.channel.polygon()
    # A channel path starts inside the mouth, so the stern is not outside at step 1.
    # A basin leg already starts clear of the wall.
    in_basin = getattr(self.channel, "mode", "channel") == "basin"
    self._set_channel_path(0.0 if in_basin else cfg.SPAWN_INSET_M)

    if self.forced_num_obs is not None:
        num_obs = int(self.forced_num_obs)
    else:
        probs = np.asarray(cfg.TRAIN_OBS_PROBS, dtype=np.float64)
        num_obs = int(np.random.choice(cfg.TRAIN_OBS_COUNTS, p=probs / probs.sum()))
    self.obstacles = self.sample_obstacles(num_obs)
    self.targets = (list(self.forced_targets) if self.forced_targets is not None
                    else self._sample_target())
```

</details>

<a id="env_scenarios.ScenarioMixin._sample_target"></a>

#### `ScenarioMixin._sample_target()`

At most one head-on target, starting beyond the LiDAR range.

```python
ScenarioMixin._sample_target() -> List[targets.Target]
```

**Returns** `List[targets.Target]`

**How it works**

At most one head-on target beyond the sensor's range. Half are placed on their own correct side of the
fairway, the rest near the centreline, so both "hold course" and "alter" cases occur. Every Paper 3 run
uses the scenario generator instead.

**Used by** [`ScenarioMixin._sample_layout`](#env_scenarios.ScenarioMixin._sample_layout)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L337"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 337–359 (23 lines)</summary>

```python
def _sample_target(self) -> List[targets.Target]:
    """At most one head-on target, starting beyond the LiDAR range.

    Half of the draws put it on its own side of the fairway, where holding course is
    right; the others put it near the centreline, where the own ship must alter.
    """
    if self.n_max_targets < 1 or float(np.random.rand()) < self.no_target_prob:
        return []
    distance = cfg.LIDAR_RANGE + cfg.TARGET_SPAWN_MARGIN
    point, tangent, port_normal = self.path.frame_at_frac(min(1.0, distance / max(self.path.length, 1e-6)))
    heading = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
    speed = float(np.random.uniform(*cfg.TARGET_SPEED_RANGE))
    if float(np.random.rand()) < cfg.TARGET_COMPLIANT_SPAWN_PROB:
        offset = float(np.random.uniform(cfg.DOMAIN_LATERAL * 2.0, cfg.DOMAIN_LATERAL * 3.0))
        self.target_spawn_regime = "COMPLIANT"
    else:
        offset = float(np.random.uniform(-cfg.DOMAIN_LATERAL, cfg.DOMAIN_LATERAL))
        self.target_spawn_regime = "DISPLACED"
    left, right = self.corridor_bounds_x()
    margin = 0.5 * cfg.BREADTH
    x = float(np.clip(float(point[0]) - offset * float(port_normal[0]), left + margin, right - margin))
    y = float(point[1]) - offset * float(port_normal[1])
    return [targets.Target(x, y, (heading + 180.0) % 360.0, speed)]
```

</details>

<a id="env_scenarios.ScenarioMixin._set_channel_path"></a>

#### `ScenarioMixin._set_channel_path()`

Path, start and goal from the channel, beginning `start_s` metres along it.

```python
ScenarioMixin._set_channel_path(start_s) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `start_s` | `float` | distance along the channel at which the path begins [m] |

**How it works**

The path from the channel's Rule 9(a) station, with the start and goal at its ends. In a channel, it
starts the inset distance along, so the stern does not start outside or in the boundary band.

**Used by** [`ScenarioMixin._load_generated`](#env_scenarios.ScenarioMixin._load_generated), [`ScenarioMixin._sample_layout`](#env_scenarios.ScenarioMixin._sample_layout)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L364), lines 364–371</sub>

```python
def _set_channel_path(self, start_s: float) -> None:
    """Path, start and goal from the channel, beginning `start_s` metres along it."""
    self.path_start_s = float(start_s)
    points = self.channel.reference_path_points(start_s=start_s)
    self.path = ReferencePath(points, self.lookahead_fraction)
    self.start_x, self.start_y = float(points[0][0]), float(points[0][1])
    self.goal_x, self.goal_y = float(points[-1][0]), float(points[-1][1])
    self.path_mode_used = "corridor"
```

<a id="env_scenarios.ScenarioMixin._build_path"></a>

#### `ScenarioMixin._build_path()`

Straight or curved path between the start and the goal.

```python
ScenarioMixin._build_path() -> None
```

**How it works**

A straight or curved path between a given start and goal.

**Used by** [`ScenarioMixin._load_scenario`](#env_scenarios.ScenarioMixin._load_scenario)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L373), lines 373–381</sub>

```python
def _build_path(self) -> None:
    """Straight or curved path between the start and the goal."""
    self.path_mode_used = self.path_mode
    if self.path_mode == "mixed":
        self.path_mode_used = "curve" if np.random.rand() < self.curve_prob else "straight"
    ends = (self.start_x, self.start_y, self.goal_x, self.goal_y)
    points = (curved_points(*ends, self.map_width, self.map_height)
              if self.path_mode_used == "curve" else straight_points(*ends))
    self.path = ReferencePath(points, self.lookahead_fraction)
```

### 5.2 Generated scenarios and stages

**`set_scenario_stage`, `define_stage`, `set_constants`, `_stage_settings` and `_stage_param`**

- `set_scenario_stage` switches the curriculum stage (from the next reset). A stage may also set a
  share of field-layout scenarios.
- `define_stage` adds a stage in this process and switches to it.
- `set_constants` changes run-time switches in this worker process.
- `_stage_param` reads one option of the current stage, or its default.

<a id="env_scenarios.ScenarioMixin.set_scenario_stage"></a>

#### `ScenarioMixin.set_scenario_stage()`

Switch the curriculum stage from the next reset on.

```python
ScenarioMixin.set_scenario_stage(stage) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `stage` | `Optional[int]` | number of the curriculum stage; None turns the generator off |

**Used by** [`ScenarioMixin.define_stage`](#env_scenarios.ScenarioMixin.define_stage), [`test_asv.main`](rl_policy_evaluation.md#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L60"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 60–72 (13 lines)</summary>

```python
def set_scenario_stage(self, stage: Optional[int]) -> None:
    """Switch the curriculum stage from the next reset on.  A stage with a
    `field_share` also sets the share of field layouts."""
    self.scenario_stage = None if stage is None else int(stage)
    self._generator = None
    settings = self._stage_settings()
    if "field_share" in settings:
        self.set_field_mix(settings["field_share"], settings.get("field_weights"),
                           prefetch=int(getattr(cfg, "FIELD_PREFETCH", 6)),
                           varying_share=settings.get("field_varying_share"),
                           solvable_only=bool(settings.get("st_feasibility")),
                           near_share=float(settings.get("field_near_share", 0.0)),
                           straight_share=settings.get("field_straight_share"))
```

</details>

<a id="env_scenarios.ScenarioMixin.define_stage"></a>

#### `ScenarioMixin.define_stage()`

Add a curriculum stage in this process and switch to it.

```python
ScenarioMixin.define_stage(stage, definition) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `stage` | `int` | number of the new stage |
| `definition` | `dict` | its settings, as in `constants.CURRICULUM_STAGES` |

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L74), lines 74–77</sub>

```python
def define_stage(self, stage: int, definition: dict) -> None:
    """Add a curriculum stage in this process and switch to it."""
    cfg.CURRICULUM_STAGES[int(stage)] = dict(definition)
    self.set_scenario_stage(int(stage))
```

<a id="env_scenarios.ScenarioMixin.set_constants"></a>

#### `ScenarioMixin.set_constants()`

Set run-time switches of `constants` in this process.

```python
ScenarioMixin.set_constants(overrides) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `overrides` | `dict` | new values by name |

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L79), lines 79–82</sub>

```python
def set_constants(self, overrides: dict) -> None:
    """Set run-time switches of `constants` in this process."""
    for name, value in (overrides or {}).items():
        setattr(cfg, name, value)
```

<a id="env_scenarios.ScenarioMixin._stage_settings"></a>

#### `ScenarioMixin._stage_settings()`

The settings of the present curriculum stage; empty without one.

```python
ScenarioMixin._stage_settings() -> dict
```

**Returns** `dict`

**Used by** [`ScenarioMixin.set_scenario_stage`](#env_scenarios.ScenarioMixin.set_scenario_stage), [`ScenarioMixin._stage_param`](#env_scenarios.ScenarioMixin._stage_param)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L84), lines 84–87</sub>

```python
def _stage_settings(self) -> dict:
    if self.scenario_stage is None:
        return {}
    return cfg.CURRICULUM_STAGES.get(int(self.scenario_stage)) or {}
```

<a id="env_scenarios.ScenarioMixin._stage_param"></a>

#### `ScenarioMixin._stage_param()`

One setting of the present curriculum stage.

```python
ScenarioMixin._stage_param(key, default)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `key` | name of the setting |
| `default` | value when the stage does not set it |

**Returns** the value

**Used by** `env.ASVLidarEnv.reset`, [`env.ASVLidarEnv._keep_for_replay`](#env.ASVLidarEnv._keep_for_replay), [`ScenarioMixin._load_generated`](#env_scenarios.ScenarioMixin._load_generated), [`ScenarioMixin._draw_scenario`](#env_scenarios.ScenarioMixin._draw_scenario), [`ScenarioMixin._obstacles_clear_of_encounter`](#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L89), lines 89–90</sub>

```python
def _stage_param(self, key, default):
    return self._stage_settings().get(key, default)
```

<a id="env_scenarios.ScenarioMixin.set_field_mix"></a>

#### `ScenarioMixin.set_field_mix()`

Draw `share` of the generated episodes from the field-layout family.

```python
ScenarioMixin.set_field_mix(
    share, weights=None, prefetch=0, varying_share=None, solvable_only=False, near_share=0.0,
    straight_share=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `share` | `float` |  | share of the episodes, 0 to 1 |
| `weights` |  | `None` | weight of each encounter type; None takes the defaults |
| `prefetch` | `int` | `0` | number of scenarios kept ready by a background thread; 0 draws them when needed |
| `varying_share` |  | `None` | share of targets that change speed; None takes the default |
| `solvable_only` | `bool` | `False` | keep only scenarios for which a trajectory to the goal exists |
| `near_share` | `float` | `0.0` | share drawn close to the deployment layouts |
| `straight_share` |  | `None` | share with a straight path; None takes the default |

**How it works**

A field-layout scenario takes about 2 s to draw, so a background thread keeps some ready when `prefetch`
is set.

**Used by** [`ScenarioMixin.set_scenario_stage`](#env_scenarios.ScenarioMixin.set_scenario_stage)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L92"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 92–112 (21 lines)</summary>

```python
def set_field_mix(self, share: float, weights=None, prefetch: int = 0,
                  varying_share=None, solvable_only: bool = False, near_share: float = 0.0,
                  straight_share=None) -> None:
    """Draw `share` of the generated episodes from the field-layout family.

    A field scenario takes about 2 s to draw.  With `prefetch > 0` a background thread
    keeps that many ready, from its own seeded random stream.
    """
    self.field_mix = float(share)
    self._field_options = {"weights": dict(weights) if weights else None,
                           "varying_share": varying_share, "solvable_only": bool(solvable_only),
                           "near_share": float(near_share), "straight_share": straight_share}
    if prefetch and self._field_queue is None:
        import field_training
        self._field_queue = queue.Queue(maxsize=int(prefetch))
        field_rng = np.random.default_rng(int(self._rng.integers(2**31)))

        def fill_queue():
            while True:
                self._field_queue.put(field_training.sample(field_rng, **self._field_options))
        threading.Thread(target=fill_queue, daemon=True).start()
```

</details>

<a id="env_scenarios.ScenarioMixin._draw_scenario"></a>

#### `ScenarioMixin._draw_scenario()`

A collided layout to replay, a field layout, or a scenario of the current stage.

**Returns** the scenario

**Raises** `RuntimeError`

**How it works**

1. A stage may **replay a layout this worker collided in** (failure replay), or draw a
   **field-layout** scenario for a set share of episodes.
2. Otherwise the generator for the current stage draws one. The encounter class is chosen once by
   the stage's weights, then up to 20 seeds are tried. Redrawing the class for each seed would
   under-represent the classes that often fail to construct.

**Used by** [`ScenarioMixin._load_generated`](#env_scenarios.ScenarioMixin._load_generated)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L164"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 164–196 (33 lines)</summary>

```python
def _draw_scenario(self):
    """A collided layout to replay, a field layout, or a scenario of the current stage."""
    replay_share = float(self._stage_param("failure_replay", 0.0))
    if replay_share > 0.0 and self._failure_pool and self._rng.uniform() < replay_share:
        self.failure_replays += 1
        return self._failure_pool.pop(int(self._rng.integers(len(self._failure_pool))))

    if self.field_mix > 0.0 and self._rng.uniform() < self.field_mix:
        if self._field_queue is not None:
            field_layout = self._field_queue.get()
        else:
            import field_training
            field_layout = field_training.sample(self._rng, **self._field_options)
        if field_layout is not None:
            return field_layout

    stage = self.scenario_stage if self.scenario_stage is not None else 5
    if self._generator is None or self._generator.stage != stage:
        self._generator = scenarios.ScenarioGenerator(stage=stage, seed_namespace=self.scenario_namespace)
    # The encounter type is drawn once and kept over the retries; redrawing it would
    # lower the share of the types that are hard to generate.
    settings = cfg.CURRICULUM_STAGES[stage]
    encounter_types = settings["classes"]
    table = settings.get("weights") or cfg.CLASS_SAMPLE_WEIGHTS
    weights = np.array([table[c] for c in encounter_types], dtype=float)
    encounter = str(self._rng.choice(encounter_types, p=weights / weights.sum()))
    for _ in range(MAX_GENERATOR_DRAWS):
        index = int(self._rng.integers(0, 10 ** 9))
        generated = self._generator.sample(scenarios.seed_for(self.scenario_namespace, index),
                                           encounter_class=encounter)
        if generated is not None:
            return generated
    raise RuntimeError(f"the scenario generator failed {MAX_GENERATOR_DRAWS} times running")
```

</details>

<a id="env_scenarios.ScenarioMixin._load_generated"></a>

#### `ScenarioMixin._load_generated()`

Install the supplied scenario, or draw one from the current curriculum stage.

```python
ScenarioMixin._load_generated(generated=None, redraws=0) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `generated` |  | `None` | the generated episode (`Scenario`), or None |
| `redraws` | `int` | `0` | number of draws made so far for this episode |

**How it works**

3. The scenario's channel, boundary, confinement geometry and path are installed. The own ship
   starts at `own_start_s` along the leg.
4. The target is created with its behaviour and options (speed profile, stop box).
5. The panels: a fixed layout (Paper 2's deployment set), or drawn panels kept clear of the
   encounter.
6. Some stages require the encounter to be **space-time solvable**; an unsolvable draw is replaced,
   up to 30 times.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L117"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 117–157 (41 lines)</summary>

```python
def _load_generated(self, generated=None, redraws: int = 0) -> None:
    """Install the supplied scenario, or draw one from the current curriculum stage."""
    drawn = generated is None
    if drawn:
        generated = self._draw_scenario()

    encounter = generated.encounter_class
    flags = generated.flags or {}
    self.scenario = generated
    self.channel = generated.channel
    self.boundary_polygon = self.channel.polygon()
    self.corridor_width = float(self.channel.nominal_width)
    # Where the target may go: the channel, or in the basin a band around the path.
    self._confine_geom = scenarios.confinement_geometry(encounter, self.channel)
    self._confine_poly = self._confine_geom.polygon()
    self._set_channel_path(scenarios.own_start_s(encounter, self.channel))
    self.scenario_mode_used = f"generated:{encounter}"
    self.target_spawn_regime = encounter

    self.targets = []
    if encounter != "no_target":
        speed_profile, stop_box = flags.get("speed_profile"), flags.get("target_stop_box")
        self.targets = [targets.Target(
            float(generated.target_spawn[0]), float(generated.target_spawn[1]),
            float(generated.target_heading), float(generated.target_speed),
            behaviour=generated.target_behaviour, encounter_class=encounter,
            confined=bool(generated.target_confined),
            speed_profile=tuple(speed_profile) if speed_profile else None,
            stop_box=tuple(stop_box) if stop_box else None)]

    count = int(self.forced_num_obs if self.forced_num_obs is not None else generated.n_obstacles)
    fixed_layout = flags.get("fixed_obstacles")
    self.obstacles = (_as_polygons(fixed_layout) if fixed_layout
                      else self._obstacles_clear_of_encounter(count, generated))

    if (drawn and not fixed_layout and encounter != "no_target"
            and self._stage_param("st_feasibility", False)
            and redraws < int(getattr(cfg, "ST_MAX_REDRAWS", 30))
            and not self._solvable_in_space_and_time(generated)):
        self.st_redraws += 1
        self._load_generated(None, redraws + 1)
```

</details>

<a id="env_scenarios.ScenarioMixin._obstacles_clear_of_encounter"></a>

#### `ScenarioMixin._obstacles_clear_of_encounter()`

A feasible layout without the panels near the closest point of approach or within 2 m of the target's start.

```python
ScenarioMixin._obstacles_clear_of_encounter(count, generated) -> List[Polygon]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `count` | `int` | number of panels |
| `generated` |  | the generated episode (`Scenario`), or None |

**Returns** `List[Polygon]` – the panels

**How it works**

Panels must not decide the encounter for the policy. Two kinds are dropped (not moved):

- panels within ±40 % of the TCPA × cruise of the own ship's travel around the closest approach (a
  stage may relax this);
- panels within 2 m of the target's spawn.

Deliberately placed **flagged** panels are then added.

**Used by** [`ScenarioMixin._load_generated`](#env_scenarios.ScenarioMixin._load_generated)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L224"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 224–244 (21 lines)</summary>

```python
def _obstacles_clear_of_encounter(self, count: int, generated) -> List[Polygon]:
    """A feasible layout without the panels near the closest point of approach or within
    2 m of the target's start.  Those are dropped, not moved, so fewer than `count` may
    remain.  Panels placed on purpose are added afterwards."""
    layout = self._feasible_layout(count)
    flagged = self._flagged_panels(generated, layout)
    if not layout or generated.encounter_class == "no_target":
        return layout + flagged
    time_to_cpa = max(float(generated.tcpa_s), 0.0)
    guard = float(self._stage_param("cpa_guard", cfg.OBSTACLE_CPA_GUARD_FRAC)) * time_to_cpa * cfg.U_NOM
    s_cpa = time_to_cpa * cfg.U_NOM
    target_x, target_y = float(generated.target_spawn[0]), float(generated.target_spawn[1])
    kept = []
    for polygon in layout:
        x = float(np.mean([p[0] for p in polygon]))
        y = float(np.mean([p[1] for p in polygon]))
        s_panel = float(self.path.project(x, y, 0.0).s_along)
        near_cpa = guard > 0.0 and abs(s_panel - s_cpa) <= guard
        if not near_cpa and float(np.hypot(x - target_x, y - target_y)) >= 2.0:
            kept.append(polygon)
    return kept + flagged
```

</details>

<a id="env_scenarios.ScenarioMixin._flagged_panels"></a>

#### `ScenarioMixin._flagged_panels()`

Panels placed on purpose, for scenarios flagged `conflict` or `occlusion`.

```python
ScenarioMixin._flagged_panels(generated, layout) -> List[Polygon]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `generated` | the generated episode (`Scenario`), or None |
| `layout` | the panels placed so far |

**Returns** `List[Polygon]` – the added panels

**How it works**

Two kinds of panel placed on purpose:

- **conflict:** beside the path just before the closest approach, on the side the compliant turn
  would use, so the textbook turn runs out of water;
- **occlusion:** on the initial line of sight to the target, so it is hidden at first.

Each is moved outward in 0.25 m steps until the layout still has a route (A\*).

**Used by** [`ScenarioMixin._obstacles_clear_of_encounter`](#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L246"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 246–294 (49 lines)</summary>

```python
def _flagged_panels(self, generated, layout) -> List[Polygon]:
    """Panels placed on purpose, for scenarios flagged `conflict` or `occlusion`.

    * conflict: beside the path just before the closest point of approach, on the side
      of the compliant turn, so that turn has no room.
    * occlusion: on the first line of sight to the target, so the target is hidden until
      the geometry opens.

    Each is moved outward in 0.25 m steps until the layout stays feasible.
    """
    flags = dict(getattr(generated, "flags", {}) or {})
    if generated.encounter_class == "no_target" or not (flags.get("conflict") or flags.get("occlusion")):
        return []
    from colregs.context import compliant_turn_sense
    start, goal = (self.start_x, self.start_y), (self.goal_x, self.goal_y)
    points = np.asarray(self.path.points, dtype=float)
    origin = points[0]
    along = (points[-1] - origin) / max(float(np.linalg.norm(points[-1] - origin)), 1e-9)
    starboard = np.array([along[1], -along[0]])
    half = 0.5 * cfg.OBSTACLE_SIZE
    corners = ((-half, -half), (half, -half), (half, half), (-half, half))
    placed: List[Polygon] = []

    def place(centre, direction) -> None:
        for step in range(8):
            position = centre + direction * 0.25 * step
            panel = [(float(position[0] + dx), float(position[1] + dy)) for dx, dy in corners]
            inside = boundary_raycast.points_in_polygon(
                np.array([p[0] for p in panel]), np.array([p[1] for p in panel]), self.boundary_polygon)
            if np.all(inside) and feasibility.layout_feasible(start, goal, self.boundary_polygon,
                                                              layout + placed + [panel]):
                placed.append(panel)
                return

    if flags.get("conflict"):
        s_cpa = max(float(generated.tcpa_s), 0.0) * cfg.U_NOM
        side = "port" if float(getattr(generated, "ct_deg", 0.0)) < 180.0 else "starboard"
        outward = starboard * float(compliant_turn_sense(generated.encounter_class, side) or 1)
        place(origin + along * max(s_cpa - 1.0, 2.0) + outward * 1.5, outward)
    if flags.get("occlusion"):
        centre = origin + 0.4 * (np.array(generated.target_spawn, dtype=float) - origin)
        outward = centre - (origin + along * float(np.dot(centre - origin, along)))
        distance = float(np.linalg.norm(outward))
        outward = outward / distance if distance > 1e-6 else starboard
        if distance < 1.2:
            centre = centre + outward * (1.2 - distance)
        place(centre, outward)
    self.flagged_panels = len(placed)
    return placed
```

</details>

<a id="env_scenarios.ScenarioMixin._feasible_layout"></a>

#### `ScenarioMixin._feasible_layout()`

A layout that leaves a route from start to goal: redrawn up to `FEASIBILITY_REDRAWS` times, then thinned from the path outwards.

```python
ScenarioMixin._feasible_layout(count) -> List[Polygon]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `count` | `int` | number of panels |

**Returns** `List[Polygon]` – the panels

**How it works**

Draws panels and redraws up to 20 times until the A\* route check passes, then thins the layout,
nearest-the-path panel first.

**Used by** [`ScenarioMixin._obstacles_clear_of_encounter`](#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L208"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 208–222 (15 lines)</summary>

```python
def _feasible_layout(self, count: int) -> List[Polygon]:
    """A layout that leaves a route from start to goal: redrawn up to
    `FEASIBILITY_REDRAWS` times, then thinned from the path outwards."""
    start, goal = (self.start_x, self.start_y), (self.goal_x, self.goal_y)
    self.layout_redraws, self.layout_thinned = 0, 0
    layout = self.sample_obstacles(count)
    while layout and not feasibility.layout_feasible(start, goal, self.boundary_polygon, layout):
        if self.layout_redraws >= int(cfg.FEASIBILITY_REDRAWS):
            kept = feasibility.thin_to_feasible(start, goal, self.boundary_polygon, layout,
                                                self.path.points)
            self.layout_thinned = len(layout) - len(kept)
            return kept
        self.layout_redraws += 1
        layout = self.sample_obstacles(count)
    return layout
```

</details>

<a id="env_scenarios.ScenarioMixin.sample_obstacles"></a>

#### `ScenarioMixin.sample_obstacles()`

Draw a layout of panels around the path.

```python
ScenarioMixin.sample_obstacles(num_obs) -> List[Polygon]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `num_obs` | `int` | number of panels asked for |

**Returns** `List[Polygon]` – the panels

**How it works**

Calls Paper 2's sampler.

**Used by** [`ScenarioMixin._feasible_layout`](#env_scenarios.ScenarioMixin._feasible_layout), [`ScenarioMixin._sample_layout`](#env_scenarios.ScenarioMixin._sample_layout)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L201), lines 201–206</sub>

```python
def sample_obstacles(self, num_obs: int) -> List[Polygon]:
    sampler = ObstacleSampler(self.path, self.map_width, self.map_height,
                              (self.start_x, self.start_y), (self.goal_x, self.goal_y))
    layout = sampler.sample(num_obs)
    self.scenario_mode_used = sampler.mode_used
    return layout
```

<a id="env_scenarios.ScenarioMixin._load_scenario"></a>

#### `ScenarioMixin._load_scenario()`

A scene given in full: start, goal, obstacles and targets, with an optional path.

```python
ScenarioMixin._load_scenario(scenario) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `scenario` | `dict` | `start`, `goal`, and optionally `path`, `obstacles`, `targets` and `corridor_width` |

**How it works**

Builds an episode from an explicit dictionary (start, goal, width, path, obstacles, targets), for tests
and named cases.

**Used by** `env.ASVLidarEnv.reset`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L299"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 299–314 (16 lines)</summary>

```python
def _load_scenario(self, scenario: dict) -> None:
    """A scene given in full: start, goal, obstacles and targets, with an optional path."""
    self.start_x, self.start_y = (float(v) for v in scenario["start"])
    self.goal_x, self.goal_y = (float(v) for v in scenario["goal"])
    if "corridor_width" in scenario:
        self.corridor_width = float(scenario["corridor_width"])
        self.boundary_polygon = self.channel.polygon()

    saved_path = scenario.get("path")
    if saved_path is not None and len(saved_path) >= 2:
        self.path = ReferencePath(saved_path, self.lookahead_fraction)
    else:
        self._build_path()
    self.obstacles = [[(float(x), float(y)) for x, y in polygon]
                      for polygon in scenario.get("obstacles", [])]
    self.targets = [targets.Target(**spec) for spec in scenario.get("targets", [])]
```

</details>

### 5.3 Hand-back starts

A recovery-training option, off in the baseline. A share of episodes begins where a safety layer handed
the helm back to the policy: slow, off heading, near a wall.

**`set_start_pool`, `_draw_handback` and `_replay_handback`**

The recorded steps before the hand-back are replayed, placing the own ship on its recorded state each
step, so the targets, tracker and contexts are where they were.

<a id="env_scenarios.ScenarioMixin.set_start_pool"></a>

#### `ScenarioMixin.set_start_pool()`

From stage `min_stage`, start `share` of the episodes from the states recorded in `path` (`tools/diagnostics/harvest_handback_starts.py`).

```python
ScenarioMixin.set_start_pool(path, share, min_stage=6, jitter=True, seed=0) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `path` | `str` |  | file of the recorded states |
| `share` | `float` |  | share of the episodes, 0 to 1 |
| `min_stage` | `int` | `6` | first curriculum stage that uses them |
| `jitter` | `bool` | `True` | vary the heading and speed of each recorded state |
| `seed` | `int` | `0` | seed of the random numbers |

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L451), lines 451–460</sub>

```python
def set_start_pool(self, path: str, share: float, min_stage: int = 6,
                   jitter: bool = True, seed: int = 0) -> None:
    """From stage `min_stage`, start `share` of the episodes from the states recorded in
    `path` (`tools/diagnostics/harvest_handback_starts.py`)."""
    with open(path, "rb") as fh:
        self._start_pool = pickle.load(fh)["records"]
    self._start_share, self._start_min_stage = float(share), int(min_stage)
    self._start_jitter = bool(jitter)
    self._handback_rng = np.random.default_rng(int(seed))
    self.handback_starts = 0
```

<a id="env_scenarios.ScenarioMixin._draw_handback"></a>

#### `ScenarioMixin._draw_handback()`

Decide whether this episode starts from a recorded state, and draw it.

```python
ScenarioMixin._draw_handback(options)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `options` | `dict` | options given to `reset()` |

**Returns** the record, or None for a normal start

**Used by** `env.ASVLidarEnv.reset`

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L462), lines 462–468</sub>

```python
def _draw_handback(self, options: dict):
    if (not self._start_pool or options.get("_no_handback") or options.get("generated") is not None
            or options.get("scenario") is not None or self.scenario_stage is None
            or int(self.scenario_stage) < self._start_min_stage
            or self._handback_rng.uniform() >= self._start_share):
        return None
    return self._start_pool[int(self._handback_rng.integers(len(self._start_pool)))]
```

<a id="env_scenarios.ScenarioMixin._replay_handback"></a>

#### `ScenarioMixin._replay_handback()`

Replay the steps recorded before the hand-back, with the own ship on its recorded states, so the target and the tracker are where they were.

```python
ScenarioMixin._replay_handback(record)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `record` | recorded states, actions and brake flags |

**Returns** the last observation, or None when the replay ended the episode

**Used by** `env.ASVLidarEnv.reset`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L470"><code>static_dynamic_obstacles/src/env_scenarios.py</code></a>, lines 470–491 (22 lines)</summary>

```python
def _replay_handback(self, record):
    """Replay the steps recorded before the hand-back, with the own ship on its recorded
    states, so the target and the tracker are where they were.  Returns the last
    observation, or None when the replay ends the episode."""
    safety_enabled, obs = self.estop_enabled, None
    self.estop_enabled = False
    last = len(record["actions"]) - 1
    try:
        for i, action in enumerate(record["actions"]):
            state = list(record["states"][i])
            if i == last and self._start_jitter:
                state = self._jittered(state)
            self._set_own_state(state)
            self._v2_brake = bool(record["brakes"][i])
            obs, _, terminated, truncated, _ = self.step(np.asarray(action, dtype=np.float32))
            if terminated or truncated:
                return None
    finally:
        self.estop_enabled = safety_enabled
        self._v2_brake = False
    self.handback_starts += 1
    return obs
```

</details>

<a id="env_scenarios.ScenarioMixin._jittered"></a>

#### `ScenarioMixin._jittered()`

The state with its heading and speed varied, kept only if the hull stays clear.

```python
ScenarioMixin._jittered(state)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `state` | (x [m], y [m], heading [deg], yaw rate [deg/s], surge [m/s], sway [m/s], rudder angle [rad]) |

**Returns** the varied state, or the given one when the varied hull would touch something

**How it works**

The last state is varied by ±10° and ±20 % of speed, kept only if still clear.

**Used by** [`ScenarioMixin._replay_handback`](#env_scenarios.ScenarioMixin._replay_handback)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L493), lines 493–500</sub>

```python
def _jittered(self, state):
    """The state with its heading and speed varied, kept only if the hull stays clear."""
    varied = list(state)
    varied[2] = state[2] + float(self._handback_rng.uniform(-HANDBACK_JITTER_DEG, HANDBACK_JITTER_DEG))
    varied[4] = max(0.0, state[4] * float(self._handback_rng.uniform(1 - HANDBACK_JITTER_SPEED,
                                                                     1 + HANDBACK_JITTER_SPEED)))
    self._set_own_state(varied)
    return varied if self.collision_kind(self.hull_polygon()) is None else list(state)
```

<a id="env_scenarios.ScenarioMixin.own_state"></a>

#### `ScenarioMixin.own_state()`

(x, y, heading deg, yaw rate deg/s, surge, sway, rudder angle rad).

```python
ScenarioMixin.own_state() -> Tuple[float, ...]
```

**Returns** `Tuple[float, ...]`

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L436), lines 436–439</sub>

```python
def own_state(self) -> Tuple[float, ...]:
    """(x, y, heading deg, yaw rate deg/s, surge, sway, rudder angle rad)."""
    return (float(self.asv_x), float(self.asv_y), float(self.asv_h), float(self.asv_w),
            float(self.u_body), float(self.v_body), float(self.model._s[4, 0]))
```

<a id="env_scenarios.ScenarioMixin._set_own_state"></a>

#### `ScenarioMixin._set_own_state()`

Place the own ship on a state from `own_state`.

```python
ScenarioMixin._set_own_state(state) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `state` | (x [m], y [m], heading [deg], yaw rate [deg/s], surge [m/s], sway [m/s], rudder angle [rad]) |

**Used by** [`ScenarioMixin._replay_handback`](#env_scenarios.ScenarioMixin._replay_handback), [`ScenarioMixin._jittered`](#env_scenarios.ScenarioMixin._jittered)

<sub>Source: [`static_dynamic_obstacles/src/env_scenarios.py`](../asv-lidar/static_dynamic_obstacles/src/env_scenarios.py#L441), lines 441–446</sub>

```python
def _set_own_state(self, state) -> None:
    """Place the own ship on a state from `own_state`."""
    x, y, heading, yaw_rate, surge, sway, rudder_angle = map(float, state)
    self.asv_x, self.asv_y, self.asv_h, self.asv_w = x, y, heading % 360.0, yaw_rate
    self.u_body, self.v_body = surge, sway
    self.model._s[:5, 0] = surge, sway, math.radians(yaw_rate), math.radians(heading), rudder_angle
```

---

## 6. Perception and the observation

<a id="env.ASVLidarEnv.estimated_pose"></a>

### `ASVLidarEnv.estimated_pose()`

The last pose estimate received (x, y, heading).

```python
ASVLidarEnv.estimated_pose() -> Tuple[float, float, float]
```

**Returns** `Tuple[float, float, float]`

**Raises** `RuntimeError`

**How it works**

The pose the controller last received. Reading it never draws new noise.

**Used by** [`ASVLidarEnv._perceive`](#env.ASVLidarEnv._perceive), [`ASVLidarEnv._build_observation`](#env.ASVLidarEnv._build_observation), [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state), `reference_controller.ReferenceController.action`, `safety_hull_perception.HullSafetyPerception.snapshot` and 15 more

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L516), lines 516–520</sub>

```python
def estimated_pose(self) -> Tuple[float, float, float]:
    """The last pose estimate received (x, y, heading)."""
    if self._pose_hold is None:
        raise RuntimeError("reset the environment before reading its estimated pose")
    return self._pose_hold
```

<a id="env.ASVLidarEnv._perceive"></a>

### `ASVLidarEnv._perceive()`

Scan, estimate the pose, gate the scan with the map, pool it and update the tracks.

```python
ASVLidarEnv._perceive() -> None
```

**How it works**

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

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L462"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 462–503 (42 lines)</summary>

```python
def _perceive(self) -> None:
    """Scan, estimate the pose, gate the scan with the map, pool it and update the tracks."""
    self._obs_cache = None
    scene = list(self.obstacles) + [target.hull() for target in self.targets]
    if self.facility_walls:
        scene.append(self.wall_polygon)       # seen by the LiDAR, then removed by the gate
    self.lidar.scan((self.asv_x, self.asv_y), self.asv_h, obstacles=scene)
    self.raw_ranges = self.lidar.ranges.copy()

    # A stale frame has a new scan but no new pose, as on the vessel when a pose is late.
    # The last estimates are then kept and the tracker waits.
    self.pose_stale = bool(self._has_frame and self.pose_stale_prob > 0.0
                           and self._stale_rng.random() < self.pose_stale_prob)
    if self.pose_stale:
        self.stale_frames += 1
    else:
        true_pose = (self.asv_x, self.asv_y, self.asv_h)
        self._pose_hold = (self._pose_noise.perturb(*true_pose)
                           if self._pose_noise is not None else true_pose)
        self._ego_hold = self._sample_ego()
    self._has_frame = True
    x, y, heading = self.estimated_pose()
    sensor_x, sensor_y = tracking.sensor_origin(x, y, heading)       # the LiDAR is at the bow

    bearings = self.lidar.bearings
    gated = boundary_raycast.gate_beams(self.lidar.ranges, bearings, sensor_x, sensor_y, heading,
                                        self.boundary_polygon)
    self.gated_ranges = gated.copy()
    self.lidar.repool(gated)
    self.sector_closeness = self.lidar.sector_closeness
    self.boundary_closeness = boundary_raycast.boundary_scan(x, y, heading, self.boundary_polygon)

    self._tracker_dt += cfg.UPDATE_RATE
    if not self.pose_stale:
        detections = tracking.segment_scan(gated, bearings, sensor_x, sensor_y, heading)
        scan = tracking.ScanFrame.from_scan(self.raw_ranges, bearings, (sensor_x, sensor_y), heading)
        self.tracker.update(detections, self._tracker_dt, scan=scan)
        self._tracker_dt = 0.0
    self.tracks = self.tracker.dynamic_tracks()
    if getattr(cfg, "ADMISSIBILITY_STATIC", False) and not self.pose_stale:
        self.static_points = self._static_returns(gated, sensor_x, sensor_y, heading)
    self._update_perception_metrics()
```

</details>

**`_static_returns` and `_update_perception_metrics`**

While the true target is within the sensor's range: steps visible, steps tracked (a dynamic track
within one hull length of it, so a phantom does not count), and the range at first acquisition.

<a id="env.ASVLidarEnv._static_returns"></a>

### `ASVLidarEnv._static_returns()`

World positions of the gated returns, without those within 1.8 m of a track.

```python
ASVLidarEnv._static_returns(gated, sensor_x, sensor_y, heading) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `gated` |  | range of every beam after the boundary gate [m] |
| `sensor_x`, `sensor_y` | `float` | estimated position of the LiDAR [m] |
| `heading` | `float` | estimated heading [deg] |

**Returns** `np.ndarray` – positions (x, y) [m]

**Used by** [`ASVLidarEnv._perceive`](#env.ASVLidarEnv._perceive)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L505), lines 505–514</sub>

```python
def _static_returns(self, gated, sensor_x: float, sensor_y: float, heading: float) -> np.ndarray:
    """World positions of the gated returns, without those within 1.8 m of a track."""
    hit = gated < cfg.LIDAR_RANGE - 1e-5
    angles = np.radians(np.asarray(self.lidar.bearings)[hit] + heading)
    points = np.column_stack((sensor_x + gated[hit] * np.sin(angles),
                              sensor_y + gated[hit] * np.cos(angles)))
    for track in self.tracks:
        distances = np.hypot(points[:, 0] - track.position[0], points[:, 1] - track.position[1])
        points = points[distances > 1.8]
    return points
```

<a id="env_info.InfoMixin._update_perception_metrics"></a>

### `InfoMixin._update_perception_metrics()`

Track acquisition range, and how long the target is visible and tracked.

```python
InfoMixin._update_perception_metrics() -> None
```

**Used by** [`env.ASVLidarEnv._perceive`](#env.ASVLidarEnv._perceive)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L53"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 53–71 (19 lines)</summary>

```python
def _update_perception_metrics(self) -> None:
    """Track acquisition range, and how long the target is visible and tracked.

    A track counts only within `TARGET_MATCH_RADIUS` of the target, so a panel mistaken
    for a vessel is not counted as a detection.
    """
    if not self.targets:
        return
    target = self.targets[0]
    distance = float(np.hypot(target.x - self.asv_x, target.y - self.asv_y))
    if distance > cfg.LIDAR_RANGE:
        return
    self.steps_target_visible += 1
    centre = np.array([target.x, target.y])
    if any(float(np.linalg.norm(track.position - centre)) <= cfg.TARGET_MATCH_RADIUS
           for track in self.tracks):
        self.steps_target_tracked += 1
        if self.acquisition_range is None:
            self.acquisition_range = distance
```

</details>

**`_observe`, `_get_obs` and `_build_observation`**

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

<a id="env.ASVLidarEnv._observe"></a>

### `ASVLidarEnv._observe()`

Build the observation of this step and keep it.

```python
ASVLidarEnv._observe() -> Dict[str, np.ndarray]
```

**Returns** `Dict[str, np.ndarray]`

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L541), lines 541–545</sub>

```python
def _observe(self) -> Dict[str, np.ndarray]:
    obs = self._get_obs()
    self._obs_hold = self._obs_fresh
    self._record_obs_health(obs)
    return obs
```

<a id="env.ASVLidarEnv._get_obs"></a>

### `ASVLidarEnv._get_obs()`

The observation of the current frame, built from estimates only.

```python
ASVLidarEnv._get_obs() -> Dict[str, np.ndarray]
```

**Returns** `Dict[str, np.ndarray]`

**Used by** [`ASVLidarEnv._observe`](#env.ASVLidarEnv._observe), `play.reset_env`, [`p3_bridge.LiveEnv.observe`](field_trials_bridge.md#p3_bridge.LiveEnv.observe)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L547), lines 547–551</sub>

```python
def _get_obs(self) -> Dict[str, np.ndarray]:
    """The observation of the current frame, built from estimates only."""
    if self._obs_cache is None:
        self._obs_cache = self._build_observation()
    return {key: value.copy() for key, value in self._obs_cache.items()}
```

<a id="env.ASVLidarEnv._build_observation"></a>

### `ASVLidarEnv._build_observation()`

Collect the measured values and hand them to the `ObservationBuilder`.

```python
ASVLidarEnv._build_observation() -> Dict[str, np.ndarray]
```

**Returns** `Dict[str, np.ndarray]`

**Used by** [`ASVLidarEnv._get_obs`](#env.ASVLidarEnv._get_obs)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L553"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 553–591 (39 lines)</summary>

```python
def _build_observation(self) -> Dict[str, np.ndarray]:
    u, v, r = self._measured_ego()
    x, y, heading = self.estimated_pose()
    velocity = _world_velocity(u, v, heading)
    # Near standstill the course is mostly noise, so the heading is used.
    moving = math.hypot(u, v) > max(0.10, 2.0 * self.ego_speed_noise)
    course = math.degrees(math.atan2(velocity[0], velocity[1])) if moving else heading
    path_state = self.path.project(x, y, course)
    self._obs_fresh = (u, v, r, path_state.cross_track_error, path_state.course_error,
                       path_state.lookahead_course_error)
    self.perceived_path_state = path_state
    self.perceived_velocity = velocity
    self._observed_surge = float(u)           # read by the stop at the next step

    observation = self.observer.build(
        sector_closeness=self.sector_closeness,
        boundary_scan=self.boundary_closeness,
        u=u, v=v, yaw_rate_degps=r,
        cross_track_error=path_state.cross_track_error,
        course_error_deg=path_state.course_error,
        lookahead_course_error_deg=path_state.lookahead_course_error,
        cross_track_scale=self.channel.half_width_on_side(
            path_state.s_along + self.path_start_s, path_state.cross_track_error),
        previous_action=self._executed_action,
        tracks=self.tracks,
        p_os=(x, y), v_os=velocity, heading_os_deg=heading,
        path=self.path, s_along=path_state.s_along,
        r_path=self.path.yaw_rate_for_tracking(path_state.closest_idx, u),
        boundary_polygon=self.boundary_polygon,
        static_points=self.static_points,
        open_water=self.open_water,
        true_targets=(),
    )
    # True values for the display only; the observation is already built.
    self.observer.contexts.attach_truth(
        tracks=self.tracks, p_os=(self.asv_x, self.asv_y),
        v_os=self._own_velocity(), heading_os_deg=self.asv_h,
        true_targets=self.targets, path=self.path, s_along=self.s_along)
    return observation
```

</details>

**`encounter_contexts`, `_measured_ego`, `_sample_ego`, `_own_velocity`, `_world_velocity` and `_update_path_errors`**

- `encounter_contexts` returns the contexts of the last observation.
- `_measured_ego` returns the last ego estimate (the stop latch reads it too).
- `_sample_ego` returns the true surge, sway and yaw rate plus normal noise (0.05 m/s and 1°/s),
  drawn once per fresh frame.
- `_own_velocity` converts body velocity to the world frame.
- `_update_path_errors` projects the **true** pose onto the path, for the reward's errors and
  progress.

<a id="env.ASVLidarEnv.encounter_contexts"></a>

### `ASVLidarEnv.encounter_contexts`

The encounter with each tracked target, as of the last observation.

**Returns** 

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L593), lines 593–596</sub>

```python
@property
def encounter_contexts(self):
    """The encounter with each tracked target, as of the last observation."""
    return self.observer.encounter_contexts
```

<a id="env.ASVLidarEnv._measured_ego"></a>

### `ASVLidarEnv._measured_ego()`

The last motion estimate received (surge, sway, yaw rate deg/s).

```python
ASVLidarEnv._measured_ego() -> Tuple[float, float, float]
```

**Returns** `Tuple[float, float, float]`

**Raises** `RuntimeError`

**Used by** [`ASVLidarEnv._build_observation`](#env.ASVLidarEnv._build_observation), [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state), `reference_controller.ReferenceController.action`, `common.Perception.snapshot`, [`p3_bridge.perception_record`](field_trials_bridge.md#p3_bridge.perception_record) and 1 more

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L522), lines 522–526</sub>

```python
def _measured_ego(self) -> Tuple[float, float, float]:
    """The last motion estimate received (surge, sway, yaw rate deg/s)."""
    if self._ego_hold is None:
        raise RuntimeError("reset the environment before reading its ego estimate")
    return self._ego_hold
```

<a id="env.ASVLidarEnv._sample_ego"></a>

### `ASVLidarEnv._sample_ego()`

A new motion estimate: the true motion with noise.

```python
ASVLidarEnv._sample_ego() -> Tuple[float, float, float]
```

**Returns** `Tuple[float, float, float]`

**Used by** [`ASVLidarEnv._perceive`](#env.ASVLidarEnv._perceive)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L528), lines 528–536</sub>

```python
def _sample_ego(self) -> Tuple[float, float, float]:
    """A new motion estimate: the true motion with noise."""
    u, v, r = self.u_body, self.v_body, self.asv_w
    if self.ego_speed_noise > 0.0:
        u += float(self._rng.normal(0.0, self.ego_speed_noise))
        v += float(self._rng.normal(0.0, self.ego_speed_noise))
    if self.ego_yaw_rate_noise_dps > 0.0:
        r += float(self._rng.normal(0.0, self.ego_yaw_rate_noise_dps))
    return u, v, r
```

<a id="env.ASVLidarEnv._own_velocity"></a>

### `ASVLidarEnv._own_velocity()`

The own velocity in the world frame.

```python
ASVLidarEnv._own_velocity() -> np.ndarray
```

**Returns** `np.ndarray` – velocity (x, y) [m/s]

**Used by** [`ASVLidarEnv._simulate_interval`](#env.ASVLidarEnv._simulate_interval), [`ASVLidarEnv._build_observation`](#env.ASVLidarEnv._build_observation), [`env_info.InfoMixin._perception_block`](#env_info.InfoMixin._perception_block), `oracle_feasibility.targets_clear`, `oracle_feasibility.physics_step` and 1 more

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L689), lines 689–690</sub>

```python
def _own_velocity(self) -> np.ndarray:
    return _world_velocity(self.u_body, self.v_body, self.asv_h)
```

<a id="env._world_velocity"></a>

### `_world_velocity()`

Body-frame speed (sway positive to starboard) to world x, y.

```python
_world_velocity(surge, sway, heading_deg) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `surge`, `sway` | `float` | speed ahead and to starboard [m/s] |
| `heading_deg` | `float` | heading [deg], clockwise from +y |

**Returns** `np.ndarray` – velocity (x, y) [m/s]

**Used by** [`ASVLidarEnv._build_observation`](#env.ASVLidarEnv._build_observation), [`ASVLidarEnv._own_velocity`](#env.ASVLidarEnv._own_velocity)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L752), lines 752–756</sub>

```python
def _world_velocity(surge: float, sway: float, heading_deg: float) -> np.ndarray:
    """Body-frame speed (sway positive to starboard) to world x, y."""
    heading = math.radians(heading_deg)
    return np.array([surge * math.sin(heading) + sway * math.cos(heading),
                     surge * math.cos(heading) - sway * math.sin(heading)])
```

<a id="env.ASVLidarEnv._update_path_errors"></a>

### `ASVLidarEnv._update_path_errors()`

Path errors of the true position, for the reward and the logs.

```python
ASVLidarEnv._update_path_errors(course_deg) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `course_deg` | `float` | true course over ground [deg] |

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step), `oracle_feasibility.physics_step`, `play._advance_own_ship`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L643), lines 643–654</sub>

```python
def _update_path_errors(self, course_deg: float) -> None:
    """Path errors of the true position, for the reward and the logs."""
    state = self.path.project(self.asv_x, self.asv_y, course_deg)
    self.closest_idx = state.closest_idx
    self.cross_track_error = state.cross_track_error
    self.course_error = state.course_error
    self.tgt_x, self.tgt_y = state.target
    self.lookahead_idx = state.lookahead_idx
    self.lookahead_x, self.lookahead_y = state.lookahead
    self.lookahead_course_error = state.lookahead_course_error
    self.s_along = float(state.s_along)
    self.r_path = self.path.yaw_rate_for_tracking(self.closest_idx, self.u_body)
```

---

## 7. Collision geometry and the goal

<a id="env.ASVLidarEnv.hull_polygon"></a>

### `ASVLidarEnv.hull_polygon()`

The four corners of the own hull, with the safety margin.

```python
ASVLidarEnv.hull_polygon() -> List[Tuple[float, float]]
```

**Returns** `List[Tuple[float, float]]`

**How it works**

The collision hull: a rectangle of the length and beam, each plus twice the 0.15 m margin, centred
on the position and rotated by the heading.

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step), [`ASVLidarEnv._simulate_interval`](#env.ASVLidarEnv._simulate_interval), [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state), [`env_scenarios.ScenarioMixin._apply_initial_conditions`](#env_scenarios.ScenarioMixin._apply_initial_conditions) and 16 more

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L692), lines 692–700</sub>

```python
def hull_polygon(self) -> List[Tuple[float, float]]:
    """The four corners of the own hull, with the safety margin."""
    half_length = 0.5 * (ship.VESSEL_LENGTH + 2.0 * ship.HULL_MARGIN)
    half_width = 0.5 * (ship.VESSEL_WIDTH + 2.0 * ship.HULL_MARGIN)
    heading = math.radians(self.asv_h)
    sin_h, cos_h = math.sin(heading), math.cos(heading)
    return [(self.asv_x + ahead * sin_h - port * cos_h, self.asv_y + ahead * cos_h + port * sin_h)
            for ahead, port in ((half_length, half_width), (half_length, -half_width),
                                (-half_length, -half_width), (-half_length, half_width))]
```

**`collision_kind` and `_border_clearance`**

- `_border_clearance` is the smallest distance from the hull's corners to an **axis-aligned**
  envelope: the channel's lateral extent in x, and the map's 0–25 m in y. It is negative once
  outside.
- `collision_kind` tests in this order: a boundary collision is a negative clearance; an obstacle or
  target collision is an overlap of the hull with a panel or with the target's hull. The three kinds are
  reported separately in all evaluations.

<a id="env.ASVLidarEnv.collision_kind"></a>

### `ASVLidarEnv.collision_kind()`

"boundary", "obstacle", "target" or None.

```python
ASVLidarEnv.collision_kind(hull) -> Optional[str]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `hull` | corners of the own hull, (x, y) [m] |

**Returns** `Optional[str]`

**Used by** [`ASVLidarEnv._simulate_interval`](#env.ASVLidarEnv._simulate_interval), [`env_scenarios.ScenarioMixin._apply_initial_conditions`](#env_scenarios.ScenarioMixin._apply_initial_conditions), [`env_scenarios.ScenarioMixin._start_is_clear`](#env_scenarios.ScenarioMixin._start_is_clear), [`env_scenarios.ScenarioMixin._jittered`](#env_scenarios.ScenarioMixin._jittered), `metrics.EpisodeRecorder.finish` and 5 more

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L702), lines 702–710</sub>

```python
def collision_kind(self, hull) -> Optional[str]:
    """"boundary", "obstacle", "target" or None."""
    if self._border_clearance(hull) < 0.0:
        return "boundary"
    if any(polygons_overlap(hull, obstacle) for obstacle in self.obstacles):
        return "obstacle"
    if any(polygons_overlap(hull, target.hull()) for target in self.targets):
        return "target"
    return None
```

<a id="env.ASVLidarEnv._border_clearance"></a>

### `ASVLidarEnv._border_clearance()`

Distance to the nearest channel limit; negative outside.

```python
ASVLidarEnv._border_clearance(hull) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `hull` | corners of the own hull, (x, y) [m] |

**Returns** `float`

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step), [`ASVLidarEnv.collision_kind`](#env.ASVLidarEnv.collision_kind), `oracle_feasibility.clearance`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L712), lines 712–716</sub>

```python
def _border_clearance(self, hull) -> float:
    """Distance to the nearest channel limit; negative outside."""
    left, right = self.corridor_bounds_x()
    xs, ys = [p[0] for p in hull], [p[1] for p in hull]
    return float(min(min(xs) - left, right - max(xs), min(ys), self.map_height - max(ys)))
```

<a id="env.ASVLidarEnv._reached_goal"></a>

### `ASVLidarEnv._reached_goal()`

Within `GOAL_RADIUS` of the goal, or at the end of the path and close to it.

```python
ASVLidarEnv._reached_goal() -> bool
```

**Returns** `bool`

**How it works**

The goal is reached within 0.5 m of the goal point, or with less than 1.25 m of path left and
within 1.60 m of the path. A vessel past the end of the path and outside the lateral radius does not
count, because the signed cross-track error is also zero on the path's extension beyond its end.

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step), `oracle_feasibility.physics_step`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L659), lines 659–668</sub>

```python
def _reached_goal(self) -> bool:
    """Within `GOAL_RADIUS` of the goal, or at the end of the path and close to it."""
    if self.distance_to_goal <= cfg.GOAL_RADIUS:
        return True
    beyond = np.array([self.asv_x, self.asv_y]) - self.path.points[-1]
    overshot = (float(beyond @ self.path.tangent(len(self.path) - 1)) > 0.0
                and float(np.linalg.norm(beyond)) > cfg.GOAL_CTE_RADIUS)
    remaining = self.path.length - float(self.path.s[self.closest_idx])
    return (not overshot and remaining <= cfg.GOAL_ALONG_DIST
            and abs(self.cross_track_error) <= cfg.GOAL_CTE_RADIUS)
```

---

## 8. The step

<a id="env.ASVLidarEnv.step"></a>

### `ASVLidarEnv.step()`

Carry out one action and advance the simulation by one decision interval.

```python
ASVLidarEnv.step(action)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** `(observation, reward, terminated, truncated, info)`, as Gymnasium defines them

**How it works**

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L316"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 316–350 (35 lines)</summary>

```python
def step(self, action):
    self.elapsed_time += cfg.UPDATE_RATE
    action = self._filter_action(action)
    rudder_cmd = float(np.clip(action[0], -1.0, 1.0))
    throttle_cmd = float(np.clip(action[1], -1.0, 1.0))
    self._set_commands(rudder_cmd, throttle_cmd)

    x_before, y_before = self.asv_x, self.asv_y
    collision = self._simulate_interval()
    moved_x, moved_y = self.asv_x - x_before, self.asv_y - y_before
    self.speed_mps = float(math.hypot(moved_x, moved_y) / cfg.UPDATE_RATE)
    course_deg = (math.degrees(math.atan2(moved_x, moved_y))
                  if self.speed_mps > 1e-6 else self.asv_h)

    self._perceive()
    self._update_path_errors(course_deg)
    self.asv_path.append((self.asv_x, self.asv_y))
    self._update_distance_to_goal()
    self.true_border_clearance = self._border_clearance(self.hull_polygon())

    reached_goal = self._reached_goal()
    terminated = collision is not None or reached_goal
    self.step_count += 1
    truncated = self.step_count >= cfg.MAX_EPISODE_STEPS and not terminated
    if collision is not None:
        self._keep_for_replay()

    # The observation comes first: the reward reads the encounter contexts built with it.
    obs = self._observe()
    breakdown = self._reward(action, collision, reached_goal, truncated)
    info = self._build_info(breakdown, rudder_cmd, throttle_cmd, collision, reached_goal, truncated)
    self.prev_action = np.array([rudder_cmd, throttle_cmd], dtype=np.float32)
    self.prev_s_along = self.s_along
    self.render()
    return obs, float(breakdown.total), terminated, truncated, info
```

</details>

**`_filter_action` and `create_safety_filter`**

When the stop is enabled and `SAFETY_VERSION` is 2 or more, a predictive filter of that version, or one
installed from outside, may replace the action before anything is commanded. The Paper 3 policy is
reported with the layer off; the layer is described in `safety_layer.md`.

<a id="env.ASVLidarEnv._filter_action"></a>

### `ASVLidarEnv._filter_action()`

Pass the action through the safety layer, when the environment has one.

```python
ASVLidarEnv._filter_action(action)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** the action to carry out

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L352), lines 352–362</sub>

```python
def _filter_action(self, action):
    """The safety layer, version 2 and later: a filter on the policy's action."""
    self.safety_v2_changed = False
    version = getattr(cfg, "SAFETY_VERSION", 1)
    if not self.estop_enabled or version < 2:
        return action
    if self._safety_v2 is None:
        self._safety_v2 = create_safety_filter(version)
    action, self.safety_v2_changed = self._safety_v2.filter(self, action)
    self.safety_v2_steps += int(self.safety_v2_changed)
    return action
```

<a id="safety_filters.create_safety_filter"></a>

### `create_safety_filter()`

`safety_v<N>.SafetyFilterV<N>`; a number above the newest version gives version 3.

```python
create_safety_filter(version)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `version` | `int` | version number of the safety layer |

**Returns** the filter

**Used by** [`env.ASVLidarEnv._filter_action`](#env.ASVLidarEnv._filter_action)

<sub>Source: [`static_dynamic_obstacles/src/safety_filters.py`](../asv-lidar/static_dynamic_obstacles/src/safety_filters.py#L9), lines 9–12</sub>

```python
def create_safety_filter(version: int):
    """`safety_v<N>.SafetyFilterV<N>`; a number above the newest version gives version 3."""
    number = version if 2 <= version <= NEWEST_VERSION else 3
    return getattr(importlib.import_module(f"safety_v{number}"), f"SafetyFilterV{number}")()
```

<a id="env.ASVLidarEnv._set_commands"></a>

### `ASVLidarEnv._set_commands()`

Rudder and propulsion commands for this decision, from the action in [-1, 1].

```python
ASVLidarEnv._set_commands(rudder_cmd, throttle_cmd) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rudder_cmd`, `throttle_cmd` | `float` | the action's two values, each in [-1, 1] |

**How it works**

- The rudder is 100 × a0 percent. An optional rate limiter (off) would allow at most 50 %/s of change.
- The propulsion is cruise + delta × a1, clipped to the stage's floor and ceiling (or fixed at cruise),
  unless a stop overrides it.
- The **executed action** is the command actually issued, mapped back to [−1, 1]. The next
  observation includes it, so the policy sees what really happened under a stop.
- A safety layer that models its actuators is told the issued command.

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L364"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 364–386 (23 lines)</summary>

```python
def _set_commands(self, rudder_cmd: float, throttle_cmd: float) -> None:
    """Rudder and propulsion commands for this decision, from the action in [-1, 1]."""
    rudder = rudder_cmd * 100.0
    if self.command_rate_limit:
        max_change = ship.COMMAND_RATE_PCT_S * cfg.UPDATE_RATE
        rudder = self.rudder + float(np.clip(rudder - self.rudder, -max_change, max_change))
    self.rudder = rudder

    propulsion = self._propulsion_override()
    if propulsion is None:
        self.rpm = cfg.CRUISE_RPM if cfg.FIXED_RPM else float(np.clip(
            cfg.CRUISE_RPM + cfg.RPM_DELTA * throttle_cmd, cfg.RPM_FLOOR, cfg.RPM_CEIL))
        self.propulsion_s2 = estop.rpm_to_s2(self.rpm)
    else:
        self.propulsion_s2 = float(propulsion)
        self.rpm = estop.s2_to_rpm(propulsion)
    self._executed_action = np.array([
        np.clip(self.rudder / 100.0, -1.0, 1.0),
        np.clip((self.rpm - cfg.CRUISE_RPM) / max(cfg.RPM_DELTA, 1e-6), -1.0, 1.0),
    ], dtype=np.float32)

    if self.estop_enabled and hasattr(self._safety_v2, "observe_issued_command"):
        self._safety_v2.observe_issued_command(self.rudder / 100.0, self.rpm)
```

</details>

<a id="env.ASVLidarEnv._propulsion_override"></a>

### `ASVLidarEnv._propulsion_override()`

Propulsion set by the emergency stop or by the safety filter's brake, else None.

```python
ASVLidarEnv._propulsion_override() -> Optional[float]
```

**Returns** `Optional[float]`

**How it works**

The **stop latch** (section 9) comes first, then a safety layer's brake: full astern while the measured
surge is above the stop speed, then zero.

**Used by** [`ASVLidarEnv._set_commands`](#env.ASVLidarEnv._set_commands)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L388), lines 388–395</sub>

```python
def _propulsion_override(self) -> Optional[float]:
    """Propulsion set by the emergency stop or by the safety filter's brake, else None."""
    self._estop_started = False               # true only in the step that starts a stop
    override = self._emergency_stop_override()
    if override is None and self._v2_brake:
        override = estop.S2_FULL_ASTERN if self._observed_surge > cfg.ESTOP_STOP_SPEED else 0.0
        self.safety_v2_brake_steps += 1
    return override
```

<a id="env.ASVLidarEnv._simulate_interval"></a>

### `ASVLidarEnv._simulate_interval()`

Move the vessel and the target over one decision interval with the commands held.

```python
ASVLidarEnv._simulate_interval() -> Optional[str]
```

**Returns** `Optional[str]`

**How it works**

**Physics in 5 sub-steps of 0.1 s.** A target closing at up to 1.3 m per step could pass through the hull
between decisions. Each sub-step:

- advances the vessel model;
- moves the target with its behaviour model (it sees the own ship's state) and clamps it to its
  fairway;
- tests for a collision, which ends the loop.

While braking, the astern impulse is accumulated: the astern speed the real vessel would overshoot to.

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L397"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 397–422 (26 lines)</summary>

```python
def _simulate_interval(self) -> Optional[str]:
    """Move the vessel and the target over one decision interval with the commands held.
    Returns the kind of collision, tested at every physics substep."""
    substeps = max(1, int(round(cfg.UPDATE_RATE / cfg.PHYSICS_DT)))
    dt = cfg.UPDATE_RATE / substeps
    astern_impulse = 0.0
    collision = None
    for _ in range(substeps):
        dx, dy, self.asv_h, self.asv_w = self.model.update(self.rpm, self.rudder, dt)
        astern_impulse += self.model.last_astern_impulse
        self.asv_x += dx
        self.asv_y += dy
        self.u_body, self.v_body = self.model.u, self.model.v

        own = {"x": self.asv_x, "y": self.asv_y,
               "velocity": self._own_velocity(), "heading": self.asv_h}
        for target in self.targets:
            target.step(dt, own=own)
            targets.clamp_to_corridor(target, self._confine_geom or self.channel,
                                      self._confine_poly or self.boundary_polygon)
        collision = self.collision_kind(self.hull_polygon())
        if collision is not None:
            break
    if self.estop.state == estop.BRAKING:
        self._estop_reverse_dv += astern_impulse / ship.M11
    return collision
```

</details>

<a id="env.ASVLidarEnv._keep_for_replay"></a>

### `ASVLidarEnv._keep_for_replay()`

Keep a field layout that ended in a collision (`failure_replay` stages).

```python
ASVLidarEnv._keep_for_replay() -> None
```

**How it works**

A collision on a fixed layout may be stored for failure replay.

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L424), lines 424–428</sub>

```python
def _keep_for_replay(self) -> None:
    """Keep a field layout that ended in a collision (`failure_replay` stages)."""
    if (self.scenario is not None and (self.scenario.flags or {}).get("fixed_obstacles")
            and float(self._stage_param("failure_replay", 0.0)) > 0.0):
        self._failure_pool = self._failure_pool[1 - FAILURE_POOL_SIZE:] + [self.scenario]
```

---

## 9. The emergency stop

**`request_emergency_stop` and `_emergency_stop_override`**

Runs the stop latch (`field_trials_bridge.md`, section 6) once per step:

- It reads the contexts of the **previous** observation, what the controller perceived when it
  chose this step's action, and the **measured** surge, noise included, because a latch on the
  water only has the estimate.
- A pending manual request starts a stop. With the `supervisor` trigger (and no newer safety layer),
  `stop_required` may start one automatically.
- `update` advances the latch, with release allowed once `danger_passed`, and returns the override
  S2, or `None`.

<a id="env.ASVLidarEnv.request_emergency_stop"></a>

### `ASVLidarEnv.request_emergency_stop()`

Ask for a stop at the next step.

```python
ASVLidarEnv.request_emergency_stop(reason='manual') -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `reason` | `str` | `'manual'` | why the vessel must stop, for the log |

**Used by** `play.run`

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L433), lines 433–435</sub>

```python
def request_emergency_stop(self, reason: str = "manual") -> None:
    """Ask for a stop at the next step."""
    self._estop_request = str(reason)
```

<a id="env.ASVLidarEnv._emergency_stop_override"></a>

### `ASVLidarEnv._emergency_stop_override()`

Run the stop for this step; returns its propulsion command, or None when inactive.

```python
ASVLidarEnv._emergency_stop_override() -> Optional[float]
```

**Returns** `Optional[float]` – propulsion command [rpm units], or None

**Used by** [`ASVLidarEnv._propulsion_override`](#env.ASVLidarEnv._propulsion_override)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L437"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 437–457 (21 lines)</summary>

```python
def _emergency_stop_override(self) -> Optional[float]:
    """Run the stop for this step; returns its propulsion command, or None when inactive.

    It reads what the controller knew when it chose the action: the encounters and the
    measured surge of the previous observation.
    """
    reason, self._estop_request = self._estop_request, None
    if not self.estop_enabled:
        return None
    contexts = list(self.observer.encounter_contexts.values())
    speed = float(getattr(self, "_observed_surge", self.u_body))
    was_braking = self.estop.state == estop.BRAKING
    if reason is None and cfg.ESTOP_TRIGGER == "supervisor" and getattr(cfg, "SAFETY_VERSION", 1) < 2:
        reason = estop.stop_required(contexts)
    if reason is not None and self.estop.request(reason, t=self.elapsed_time, speed=speed):
        self._estop_reverse_dv = 0.0
        self._estop_started = True
    return self.estop.update(
        t=self.elapsed_time, dt=cfg.UPDATE_RATE, speed=speed,
        distance_step_m=self.speed_mps * cfg.UPDATE_RATE if was_braking else 0.0,
        release_ok=estop.danger_passed(contexts))
```

</details>

---

## 10. The reward's inputs

<a id="env.ASVLidarEnv._reward_state"></a>

### `ASVLidarEnv._reward_state()`

The reward's inputs: true values, except those named `perceived_`.

```python
ASVLidarEnv._reward_state(action) -> reward_terms.RewardState
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `action` | action in [-1, 1]: (rudder, throttle) |

**Returns** `reward_terms.RewardState`

**How it works**

Assembles the reward state from the **true** state:

- surge, sway, and yaw rate converted to rad/s once, so the COLREGs thresholds are never compared in
  mixed units;
- the heading, and the perceived heading and surge;
- the path errors, local width, path yaw rate and progress;
- the true clearances (held for the step, so the panel shows the same numbers);
- the true domain intrusion;
- the action changes, the step and the stop flag.

**Used by** [`ASVLidarEnv._reward`](#env.ASVLidarEnv._reward), [`env_info.InfoMixin._colregs_block`](#env_info.InfoMixin._colregs_block)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env.py#L610"><code>static_dynamic_obstacles/src/env.py</code></a>, lines 610–638 (29 lines)</summary>

```python
def _reward_state(self, action) -> reward_terms.RewardState:
    """The reward's inputs: true values, except those named `perceived_`.  Angles and
    rates are in radians here."""
    hull = self.hull_polygon()
    self._clearances = (self._hull_boundary_distance(hull), self._nearest_obstacle_clearance(hull))
    return reward_terms.RewardState(
        u=float(self.u_body),
        v=float(self.v_body),
        r=float(math.radians(self.asv_w)),
        heading_deg=float(self.asv_h),
        perceived_heading_deg=float(self.estimated_pose()[2]),
        perceived_u=float(self._measured_ego()[0]),
        e_y=float(self.cross_track_error),
        chi=float(math.radians(self.course_error)),
        chi_la=float(math.radians(self.lookahead_course_error)),
        w_local=float(self.local_channel_width()),
        r_path=float(self.r_path),
        ds=float(self.s_along - self.prev_s_along),
        l_path=float(self.path.length),
        d_bnd=self._clearances[0],
        d_clear=self._clearances[1],
        dom_intrusion=reward_terms.domain_intrusion(
            (self.asv_x, self.asv_y), self.asv_h, self.targets, self.reward_fn.cfg),
        d_rudder=float(np.clip(action[0], -1.0, 1.0)) - float(self.prev_action[0]),
        d_throttle=float(np.clip(action[1], -1.0, 1.0)) - float(self.prev_action[1]),
        step_index=int(self.step_count),
        open_water=self.open_water,
        estop_active=bool(self.estop.active),
    )
```

</details>

**`_reward`, `_hull_boundary_distance` and `_nearest_obstacle_clearance`**

- `_hull_boundary_distance` is the hull's distance to the boundary **polygon**, 0 once a corner is
  outside. This is the reward's boundary distance, measured against the polygon. The collision test
  of section 7 uses the axis-aligned envelope.
- `_nearest_obstacle_clearance` is the hull-to-panel gap to the nearest panel within ±135° of the bow,
  so the policy is never charged for proximity it cannot see.

<a id="env.ASVLidarEnv._reward"></a>

### `ASVLidarEnv._reward()`

The reward with every term kept (`reward/`).

```python
ASVLidarEnv._reward(action, collision, reached_goal, truncated)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `action` |  | action in [-1, 1]: (rudder, throttle) |
| `collision` | `Optional[str]` | what the hull hit (`boundary`, `obstacle` or `target`), or None |
| `reached_goal` | `bool` | the goal was reached in this step |
| `truncated` | `bool` | the time limit was reached |

**Returns** the reward with its parts (`RewardBreakdown`)

**Used by** [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L601), lines 601–608</sub>

```python
def _reward(self, action, collision: Optional[str], reached_goal: bool, truncated: bool):
    """The reward with every term kept (`reward/`)."""
    self.last_reward_state = self._reward_state(action)
    self.last_reward = self.reward_fn(
        self.last_reward_state, self.observer.encounter_contexts,
        collision=collision, reached_goal=reached_goal, truncated=truncated,
        estop_triggered=bool(self._estop_started))
    return self.last_reward
```

<a id="env.ASVLidarEnv._hull_boundary_distance"></a>

### `ASVLidarEnv._hull_boundary_distance()`

Distance from the hull to the boundary polygon; 0 when a corner is outside.

```python
ASVLidarEnv._hull_boundary_distance(hull) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `hull` | corners of the own hull, (x, y) [m] |

**Returns** `float`

**Used by** [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state), [`episode_record.EpisodeRecord._add_clearances`](rl_policy_evaluation.md#episode_record.EpisodeRecord._add_clearances)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L718), lines 718–723</sub>

```python
def _hull_boundary_distance(self, hull) -> float:
    """Distance from the hull to the boundary polygon; 0 when a corner is outside."""
    xs, ys = np.asarray([p[0] for p in hull]), np.asarray([p[1] for p in hull])
    if not np.all(boundary_raycast.points_in_polygon(xs, ys, self.boundary_polygon)):
        return 0.0
    return float(np.min(boundary_raycast.points_boundary_distance(xs, ys, self.boundary_polygon)))
```

<a id="env.ASVLidarEnv._nearest_obstacle_clearance"></a>

### `ASVLidarEnv._nearest_obstacle_clearance()`

Smallest distance to a static obstacle within the sector the policy observes.

```python
ASVLidarEnv._nearest_obstacle_clearance(hull) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `hull` | corners of the own hull, (x, y) [m] |

**Returns** `float`

**Used by** [`ASVLidarEnv._reward_state`](#env.ASVLidarEnv._reward_state)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L725), lines 725–733</sub>

```python
def _nearest_obstacle_clearance(self, hull) -> float:
    """Smallest distance to a static obstacle within the sector the policy observes."""
    nearest = float("inf")
    for obstacle in self.obstacles:
        distance, (x, y) = polygon_gap(hull, obstacle)
        bearing = wrap180(math.degrees(math.atan2(x - self.asv_x, y - self.asv_y)) - self.asv_h)
        if abs(bearing) <= cfg.OBS_SWATH_HALF_DEG:
            nearest = min(nearest, distance)
    return nearest
```

---

## 11. Observation health, `info` and the panel (`env_info.py`)

**`normalised_indices` and `_record_obs_health`**

The **clip-rate detector**. For each branch it counts how often a value sits at its normaliser's
limit, which means the feature carries no information there:

- only real normalisers count (not sine/cosine pairs, the class one-hot or the presence bit), as
  `normalised_indices` selects them;
- the lower limit counts only for signed branches, since a sector at 0 (nothing in range) is normal;
- the extremes of each branch are kept.

<a id="env_info.normalised_indices"></a>

### `normalised_indices()`

The values of an observation branch that are scaled quantities and so can clip.

```python
normalised_indices(branch, size) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `branch` | `str` | name of the observation branch |
| `size` | `int` | number of values in it |

**Returns** `np.ndarray` – their indices

**Used by** [`InfoMixin._record_obs_health`](#env_info.InfoMixin._record_obs_health)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L22"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 22–34 (13 lines)</summary>

```python
def normalised_indices(branch: str, size: int) -> np.ndarray:
    """The values of an observation branch that are scaled quantities and so can clip.

    Flags, one-hot classes and sine/cosine pairs reach their limits by definition and are
    left out.
    """
    if branch == "context":
        slots, width, indices = (size - 2) // CONTEXT_FEATURES, CONTEXT_FEATURES, NORMALISED_CONTEXT_INDICES
    elif branch == "target":
        slots, width, indices = size // cfg.TARGET_FEATURES, cfg.TARGET_FEATURES, NORMALISED_SLOT_INDICES
    else:
        return np.arange(size)
    return np.array([slot * width + i for slot in range(slots) for i in indices], dtype=np.int64)
```

</details>

<a id="env_info.InfoMixin._record_obs_health"></a>

### `InfoMixin._record_obs_health()`

Count, per branch and per value, the steps spent at the scaling limits.

```python
InfoMixin._record_obs_health(obs) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `obs` | one observation: the arrays of its branches by name |

**Used by** [`env.ASVLidarEnv._observe`](#env.ASVLidarEnv._observe), [`p3_bridge.LiveEnv.observe`](field_trials_bridge.md#p3_bridge.LiveEnv.observe)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L73"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 73–94 (22 lines)</summary>

```python
def _record_obs_health(self, obs) -> None:
    """Count, per branch and per value, the steps spent at the scaling limits.

    A value stuck at its limit carries no information.  The lower limit counts only for
    signed branches: a LiDAR sector at 0 means that nothing is in range.
    """
    self.obs_steps += 1
    for branch, box in self.observation_space.spaces.items():
        raw = np.asarray(obs[branch], dtype=np.float64)
        indices = normalised_indices(branch, raw.size)
        values = raw[indices]
        low, high = float(np.min(box.low)), float(np.max(box.high))
        clipped = values >= high - 1e-6
        if low < 0.0:
            clipped |= values <= low + 1e-6
        self.clip_steps[branch] += bool(np.any(clipped))
        counts = self.dim_clip_steps.setdefault(branch, np.zeros(raw.size, dtype=np.int64))
        counts[indices] += clipped.astype(np.int64)

        smallest, largest = float(np.min(values)), float(np.max(values))
        previous = self.branch_extremes.get(branch, (smallest, largest))
        self.branch_extremes[branch] = (min(previous[0], smallest), max(previous[1], largest))
```

</details>

<a id="env_info.InfoMixin._build_info"></a>

### `InfoMixin._build_info()`

One step's `info`: motion, command, scene, perception, outcome, reward and panel.

```python
InfoMixin._build_info(
    breakdown, rudder_cmd, throttle_cmd, collision, reached_goal, truncated) -> Dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `breakdown` | the reward of this step with its parts (`RewardBreakdown`) |
| `rudder_cmd`, `throttle_cmd` | the action's two values, each in [-1, 1] |
| `collision` | what the hull hit (`boundary`, `obstacle` or `target`), or None |
| `reached_goal` | the goal was reached in this step |
| `truncated` | the time limit was reached |

**Returns** `Dict`

**How it works**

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

**Used by** [`env.ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L102"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 102–188 (87 lines)</summary>

```python
def _build_info(self, breakdown, rudder_cmd, throttle_cmd, collision,
                reached_goal, truncated) -> Dict:
    """One step's `info`: motion, command, scene, perception, outcome, reward and panel."""
    contexts = self.observer.encounter_contexts
    classes = {track_id: context.cls for track_id, context in contexts.items()}
    governing = self._governing_context(contexts)
    if governing is not None and governing.misclassified:
        self.misclassified_steps += 1

    info = {
        "reward": float(breakdown.total),
        "cross_track_error": float(self.cross_track_error),
        "ye": float(abs(self.cross_track_error)),
        "course_error": float(self.course_error),
        "lookahead_course_error": float(self.lookahead_course_error),
        "speed_mps": float(self.speed_mps),
        "u_body_mps": float(self.u_body),
        "v_body_mps": float(self.v_body),
        "yaw_rate_dps": float(self.asv_w),
        "yaw_rate_radps": float(math.radians(self.asv_w)),
        "r_path_radps": float(self.r_path),
        "rpm": float(self.rpm),
        "propulsion_s2": float(self.propulsion_s2),
        "estop/state": self.estop.state,
        "estop/active": bool(self.estop.active),
        "estop/events": int(len(self.estop.events)),
        "estop/reason": self._estop_reason(),
        "estop/braking_force_n": float(self.model.last_braking_force),
        # Astern speed that full astern would have built up after the vessel stopped
        # (the model holds surge at zero).
        "estop/reverse_dv_est_mps": float(self._estop_reverse_dv),
        "pose_stale": bool(self.pose_stale),
        "stale_frames": int(self.stale_frames),
        "rudder_deg": float(self.rudder / 100.0 * MAX_RUD_ANGLE),      # commanded
        "action_rudder": float(rudder_cmd),                            # the policy's action
        "action_throttle": float(throttle_cmd),
        "d_action_rudder": float(rudder_cmd - self.prev_action[0]),
        "d_action_throttle": float(throttle_cmd - self.prev_action[1]),
        "distance_to_goal": float(self.distance_to_goal),
        "min_lidar": float(np.min(self.lidar.ranges)),
        "min_sector_range": float(np.min(self.lidar.sector_ranges)),
        "max_boundary_closeness": float(np.max(self.boundary_closeness)),
        "true_border_clearance": float(self.true_border_clearance),
        "corridor_width": float(self.corridor_width),
        "corridor_breadths": float(self.corridor_breadths),
        "W_local": float(self.local_channel_width()),
        "s_along": float(self.s_along),
        "path_length": float(self.path.length),
        "seed": self.episode_seed,
        "step": int(self.step_count),
        "max_steps": int(cfg.MAX_EPISODE_STEPS),
        "elapsed_time": float(self.elapsed_time),
        "open_water": bool(self.open_water),
        "spawn_regime": str(self.target_spawn_regime),
        "n_tracks": int(len(self.tracks)),
        "n_targets": int(len(self.targets)),
        "acquisition_range": (float(self.acquisition_range)
                              if self.acquisition_range is not None else float("nan")),
        "max_coast_steps": int(self.tracker.max_coast),
        "dropped_detections": int(self.tracker.dropped_detections),
        "steps_target_visible": int(self.steps_target_visible),
        "steps_target_tracked": int(self.steps_target_tracked),
        "misclassified_steps": int(self.misclassified_steps),
        "encounter_class": next(iter(classes.values()), "none"),
        "encounter_classes": classes,
        "crossing_sides": self.observer.crossing_sides,
        "collision_kind": collision,
        "collided": collision is not None,
        "collided_boundary": collision == "boundary",
        "collided_obstacle": collision == "obstacle",
        "collided_target": collision == "target",
        "reached_goal": bool(reached_goal),
        "timeout": bool(truncated),
        "path_mode": self.path_mode_used,
        "scenario_mode": self.scenario_mode_used,
        "scenario_class": (self.scenario.encounter_class if self.scenario is not None
                           else "placeholder"),
        "num_obs": int(len(self.obstacles)),
        "layout_redraws": int(self.layout_redraws),
        "layout_thinned": int(self.layout_thinned),
        "geometry_mode": str(getattr(self.channel, "mode", "channel")),
        "start_speed": float(self.start_speed),
    }
    info.update(breakdown.as_info())
    self.last_panel = self._panel_view(breakdown, governing)
    info["panel"] = self.last_panel
    return info
```

</details>

**`_governing_context` and `_panel_view`**

The structured data the render panel draws:

- the run (seed, scenario, step, widths);
- the own ship (pose, motion, speed reference and gate, path yaw rate, commands, stop latch,
  smoothness inputs);
- the reward (rows per term, totals, dominant term, hierarchy warnings);
- the observation health, and the clearances (with the domain margin from **truth**, so an intrusion
  the tracker missed is still visible);
- the COLREGs and perception blocks of the governing target.

<a id="env_info.InfoMixin._governing_context"></a>

### `InfoMixin._governing_context()`

The encounter the COLREGs reward was computed for, otherwise the closest one.

```python
InfoMixin._governing_context(contexts)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `contexts` | the encounter contexts by track id (`EncounterContext`) |

**Returns** the encounter, or None without targets

**Used by** [`InfoMixin._build_info`](#env_info.InfoMixin._build_info)

<sub>Source: [`static_dynamic_obstacles/src/env_info.py`](../asv-lidar/static_dynamic_obstacles/src/env_info.py#L190), lines 190–197</sub>

```python
def _governing_context(self, contexts):
    """The encounter the COLREGs reward was computed for, otherwise the closest one."""
    if not contexts:
        return None
    track_id = self.last_reward.colregs_track if self.last_reward else None
    if track_id in contexts:
        return contexts[track_id]
    return min(contexts.values(), key=lambda context: context.rng)
```

<a id="env_info.InfoMixin._panel_view"></a>

### `InfoMixin._panel_view()`

Everything the left panel of `render.py` shows, one entry per block.

```python
InfoMixin._panel_view(breakdown, context) -> Dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `breakdown` | the reward of this step with its parts (`RewardBreakdown`) |
| `context` | the encounter shown (`EncounterContext`), or None |

**Returns** `Dict`

**Used by** [`InfoMixin._build_info`](#env_info.InfoMixin._build_info)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L202"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 202–272 (71 lines)</summary>

```python
def _panel_view(self, breakdown, context) -> Dict:
    """Everything the left panel of `render.py` shows, one entry per block."""
    settings = self.reward_fn.cfg
    audit = self.reward_fn.audit
    u_ref_eff = float(breakdown.u_ref_eff)
    speed_gate = float(np.clip(max(self.u_body, 0.0) / max(u_ref_eff, 1e-9), 0.0, 1.0))

    panel = {
        "run": {
            "seed": self.episode_seed,
            "scenario": self.scenario_mode_used,
            "step": int(self.step_count),
            "max_steps": int(cfg.MAX_EPISODE_STEPS),
            "t": float(self.elapsed_time),
            "corridor_w": float(self.corridor_width),
            "corridor_b": float(self.corridor_breadths),
            "w_local": float(self.local_channel_width()),
            "targets": int(len(self.targets)),
            "spawn": str(self.target_spawn_regime),
            "open_water": bool(self.open_water),
        },
        "ego": {
            "x": float(self.asv_x), "y": float(self.asv_y),
            "hdg": float(self.asv_h),
            "u": float(self.u_body), "v": float(self.v_body),
            "r_dps": float(self.asv_w),
            "u_ref": float(settings.u_ref), "u_ref_eff": u_ref_eff,
            "u_ref_rule": breakdown.u_ref_rule,
            "u_ref_reason": breakdown.u_ref_reason,
            "g_u": speed_gate,
            "g_u_sat": bool(speed_gate >= 1.0 - 1e-9),
            "r_path": float(self.r_path),
            "r_err": float(math.radians(self.asv_w) - self.r_path),
            "rudder": float(self.prev_action[0]),
            "throttle": float(self.prev_action[1]),
            "rudder_deg": float(self.rudder),
            "rpm": float(self.rpm),
            "s2": float(self.propulsion_s2),
            "estop_state": self.estop.state,
            "estop_reason": self._estop_reason(),
            "d_rudder": float(getattr(self.last_reward_state, "d_rudder", 0.0)),
            "d_throttle": float(getattr(self.last_reward_state, "d_throttle", 0.0)),
            "kappa_delta": float(settings.kappa_delta),
            "sigma": float(breakdown.sigma_smooth),
        },
        "reward": {
            "rows": self._reward_rows(breakdown),
            "step_total": float(breakdown.total),
            "dense": float(breakdown.dense),
            "terminal": float(breakdown.terminal),
            "dominant": breakdown.dominant,
            "episode_total": float(audit.episode_total),
            "episode_dominant": audit.episode_dominant(),
            "hierarchy": audit.hierarchy_violations(),
        },
        "obs_health": self._obs_health_rows(),
        "clearance": {
            "boundary": self._clearances[0],
            "obstacle": self._clearances[1],
            "goal": float(self.distance_to_goal),
            "steps_left": int(cfg.MAX_EPISODE_STEPS - self.step_count),
            "domain_margin": self._true_domain_margin(),
        },
        "colregs": None,
        "perception": None,
    }
    if context is not None:
        panel["colregs"] = self._colregs_block(breakdown, context)
        panel["perception"] = self._perception_block(context)
        panel["clearance"]["target"] = float(context.d_ts_true)
    return panel
```

</details>

**`_reward_rows`, `_obs_health_rows`, `_colregs_block` and `_perception_block`**

The panel's detail rows:

- **reward rows:** instantaneous, weighted, episode sum and episode range per term. The range column
  is the detector for a term stuck at a constant offset;
- **observation health rows:** clip rate and extremes per branch;
- **the COLREGs block:** class, state, sense, gates, sub-terms with their explanations, and the
  Rule 8 parts;
- **the perception block:** the track against the truth.

<a id="env_info.InfoMixin._reward_rows"></a>

### `InfoMixin._reward_rows()`

Per reward term: this step's value, weighted value, episode sum and episode range.

```python
InfoMixin._reward_rows(breakdown) -> list
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `breakdown` | the reward of this step with its parts (`RewardBreakdown`) |

**Returns** `list`

**Used by** [`InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<sub>Source: [`static_dynamic_obstacles/src/env_info.py`](../asv-lidar/static_dynamic_obstacles/src/env_info.py#L274), lines 274–282</sub>

```python
def _reward_rows(self, breakdown) -> list:
    """Per reward term: this step's value, weighted value, episode sum and episode range."""
    return [{"name": row["name"],
             "inst": float(breakdown.term.get(row["name"], 0.0)),
             "xw": float(breakdown.weighted.get(row["name"], 0.0)),
             "sum": float(row["sum"]),
             "lo": float(row["lo"]),
             "hi": float(row["hi"]),
             "flat": bool(row["flat"])} for row in self.reward_fn.audit.rows()]
```

<a id="env_info.InfoMixin._obs_health_rows"></a>

### `InfoMixin._obs_health_rows()`

Per observation branch: range, share of steps at a limit, and the worst value.

```python
InfoMixin._obs_health_rows() -> list
```

**Returns** `list`

**Used by** [`InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L284"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 284–300 (17 lines)</summary>

```python
def _obs_health_rows(self) -> list:
    """Per observation branch: range, share of steps at a limit, and the worst value."""
    steps = max(self.obs_steps, 1)
    rows = []
    for branch, box in self.observation_space.spaces.items():
        low, high = self.branch_extremes.get(branch, (0.0, 0.0))
        counts = self.dim_clip_steps.get(branch)
        worst, worst_share = "", 0.0
        if counts is not None and counts.size:
            index = int(np.argmax(counts))
            worst_share = float(counts[index]) / steps
            names = branch_feature_names(branch, n_slots=self.n_max_targets)
            worst = names[index] if index < len(names) else f"dim{index}"
        rows.append({"name": branch, "dim": int(np.prod(box.shape)), "lo": float(low), "hi": float(high),
                     "clip": float(self.clip_steps[branch] / steps),
                     "worst": worst, "worst_clip": worst_share})
    return rows
```

</details>

<a id="env_info.InfoMixin._colregs_block"></a>

### `InfoMixin._colregs_block()`

The COLREGs block of the display panel.

```python
InfoMixin._colregs_block(breakdown, context) -> Dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `breakdown` | the reward of this step with its parts (`RewardBreakdown`) |
| `context` | the encounter shown (`EncounterContext`), or None |

**Returns** `Dict`

**Used by** [`InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L302"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 302–330 (29 lines)</summary>

```python
def _colregs_block(self, breakdown, context) -> Dict:
    settings = self.reward_fn.cfg
    state = self._reward_state(np.asarray(self.prev_action))
    early_action = reward_terms.r8_parts(state, context, settings)
    engaged = context.t_engage >= 0
    return {
        "cls": context.cls,
        "cls_true": context.cls_true,
        "state": context.state,
        "engaged_at": int(context.t_engage),
        "engaged_for": float((self.step_count - context.t_engage) * cfg.UPDATE_RATE) if engaged else 0.0,
        "sense": {1: "STBD", -1: "PORT", 0: "none"}[int(context.compliant_turn_sense)],
        "a_stbd": bool(context.a_stbd),
        "a_port": bool(context.a_port),
        "known": bool(context.admissibility_known),
        "dy_req": float(context.dy_req),
        "r_stbd": float(context.r_stbd),
        "r_port": float(context.r_port),
        "d_req": float(settings.d_req),
        "rho": float(context.rho),
        "a_req": float(early_action["a_req"]),
        "a_t": float(early_action["a_t"]),
        "urgency": float(early_action["urgency"]),
        "in_extremis": bool(context.in_extremis),
        "terms": dict(breakdown.colregs),
        "why": reward_terms.explain_colregs(state, context, settings),
        "group": float(-breakdown.term.get("col", 0.0)),
        "pre_clip": float(breakdown.colregs_pre_clip),
    }
```

</details>

<a id="env_info.InfoMixin._perception_block"></a>

### `InfoMixin._perception_block()`

The perceived target beside the true one, with its track.

```python
InfoMixin._perception_block(context) -> Dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `context` | the encounter shown (`EncounterContext`) |

**Returns** `Dict`

**Used by** [`InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/env_info.py#L332"><code>static_dynamic_obstacles/src/env_info.py</code></a>, lines 332–368 (37 lines)</summary>

```python
def _perception_block(self, context) -> Dict:
    """The perceived target beside the true one, with its track."""
    truth = {}
    if self.targets:
        target = self.targets[0]
        own, position = (self.asv_x, self.asv_y), (target.x, target.y)
        dcpa, tcpa = cpa_cri.cpa(own, self._own_velocity(), position, target.velocity)
        truth = {
            "range": float(np.hypot(target.x - self.asv_x, target.y - self.asv_y)),
            "bearing": float(cpa_cri.relative_bearing_deg(own, self.asv_h, position)),
            "speed": float(target.speed),
            "heading": float(target.heading_deg),
            "dcpa": float(dcpa),
            "tcpa": float(tcpa),
            "cls": context.cls_true,
        }
    track = next((t for t in self.tracks if t.id == context.track_id), None)
    return {
        "est": {
            "range": float(context.rng),
            "bearing": float(context.alpha if context.alpha <= 180.0 else context.alpha - 360.0),
            "speed": float(context.speed_ts),
            "heading": float(track.course_deg) if track is not None else float("nan"),
            "dcpa": float(context.dcpa),
            "tcpa": float(context.tcpa),
            "cls": context.cls,
        },
        "true": truth,
        "track": {
            "age": int(track.age) if track is not None else 0,
            "hits": int(track.hits) if track is not None else 0,
            "misses": int(track.misses) if track is not None else 0,
            "coast": float(self.tracker.max_coast * cfg.UPDATE_RATE),
        },
        "dropped": int(self.tracker.dropped_detections),
        "mismatched_steps": int(self.misclassified_steps),
    }
```

</details>

**`_true_domain_margin`, `render` and `close`**

`render` draws the window (pygame, loaded only in `human` mode), and `close` closes it.

<a id="env_info.InfoMixin._true_domain_margin"></a>

### `InfoMixin._true_domain_margin()`

Distance from the own ship to the nearest target's position less the domain radius in that direction; negative inside the domain, None without a target.

```python
InfoMixin._true_domain_margin() -> Optional[float]
```

**Returns** `Optional[float]` – distance [m], or None without a target

**Used by** [`InfoMixin._panel_view`](#env_info.InfoMixin._panel_view)

<sub>Source: [`static_dynamic_obstacles/src/env_info.py`](../asv-lidar/static_dynamic_obstacles/src/env_info.py#L370), lines 370–379</sub>

```python
def _true_domain_margin(self) -> Optional[float]:
    """Distance from the own ship to the nearest target's position less the domain radius
    in that direction; negative inside the domain, None without a target."""
    if not self.targets:
        return None
    own = (self.asv_x, self.asv_y)
    return float(min(
        float(np.hypot(target.x - self.asv_x, target.y - self.asv_y))
        - cpa_cri.domain_scale(cpa_cri.relative_bearing_deg(own, self.asv_h, (target.x, target.y)))
        for target in self.targets))
```

<a id="env.ASVLidarEnv.render"></a>

### `ASVLidarEnv.render()`

Draw the present state in the window.

**Used by** `ASVLidarEnv.reset`, [`ASVLidarEnv.step`](#env.ASVLidarEnv.step)

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L738), lines 738–744</sub>

```python
def render(self):
    if self.render_mode != "human":
        return
    if self.renderer is None:
        from render import Renderer
        self.renderer = Renderer(self.map_width, self.map_height)
    self.renderer.draw(self)
```

<a id="env.ASVLidarEnv.close"></a>

### `ASVLidarEnv.close()`

Close the window.

<sub>Source: [`static_dynamic_obstacles/src/env.py`](../asv-lidar/static_dynamic_obstacles/src/env.py#L746), lines 746–749</sub>

```python
def close(self):
    if self.renderer is not None:
        self.renderer.close()
        self.renderer = None
```

---

## 12. Geometry helpers

<a id="polygon_geometry.polygons_overlap"></a>

### `polygons_overlap()`

Do two convex polygons overlap? (separating-axis test)

```python
polygons_overlap(polygon_a, polygon_b) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `polygon_a`, `polygon_b` | `Sequence` | corners of the two convex polygons, (x, y) [m] |

**Returns** `bool`

**How it works**

The separating-axis test for two convex polygons (`rl_policy_world.md`, section 6.5).

**Used by** [`env.ASVLidarEnv.collision_kind`](#env.ASVLidarEnv.collision_kind), [`metrics.polygon_distance`](rl_policy_evaluation.md#metrics.polygon_distance), [`polygon_gap`](#polygon_geometry.polygon_gap), `scenario._contact_free_dcpa_cached`, [`scenario.crossing_escape_feasible`](rl_policy_world.md#scenario.crossing_escape_feasible)

<sub>Source: [`static_dynamic_obstacles/src/polygon_geometry.py`](../asv-lidar/static_dynamic_obstacles/src/polygon_geometry.py#L14), lines 14–25</sub>

```python
def polygons_overlap(polygon_a: Sequence, polygon_b: Sequence) -> bool:
    """Separating-axis test."""
    for polygon in (polygon_a, polygon_b):
        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]
            axis_x, axis_y = -(y2 - y1), x2 - x1
            a = [p[0] * axis_x + p[1] * axis_y for p in polygon_a]
            b = [p[0] * axis_x + p[1] * axis_y for p in polygon_b]
            if max(a) < min(b) or max(b) < min(a):
                return False
    return True
```

<a id="polygon_geometry.polygon_gap"></a>

### `polygon_gap()`

Closest distance between two polygons, and the closest point on `polygon_b`.

```python
polygon_gap(polygon_a, polygon_b) -> Tuple[float, Tuple[float, float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `polygon_a`, `polygon_b` | `Sequence` | corners of the two convex polygons, (x, y) [m] |

**Returns** `Tuple[float, Tuple[float, float]]` – `(distance [m], point (x, y) [m])`

**Example**

```python
>>> polygon_gap([(0, 0), (1, 0), (1, 1), (0, 1)], [(3, 0), (4, 0), (4, 1), (3, 1)])[0]
2.0
```

**How it works**

The exact closest distance between two convex polygons, and where it occurs on the second. For
disjoint convex shapes, the closest pair is a vertex of one and a point on an edge of the other, so
every vertex is projected onto every edge, both ways. It is vectorised with `einsum`.

**Used by** [`env.ASVLidarEnv._nearest_obstacle_clearance`](#env.ASVLidarEnv._nearest_obstacle_clearance), `oracle_feasibility.clearance`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/polygon_geometry.py#L28"><code>static_dynamic_obstacles/src/polygon_geometry.py</code></a>, lines 28–55 (28 lines)</summary>

```python
def polygon_gap(polygon_a: Sequence, polygon_b: Sequence) -> Tuple[float, Tuple[float, float]]:
    """Closest distance between two polygons, and the closest point on `polygon_b`.

    The minimum lies between a corner of one polygon and an edge of the other, so
    both directions are checked.  Overlapping polygons return 0 and the centre of
    `polygon_b`.
    """
    if polygons_overlap(polygon_a, polygon_b):
        centre = np.mean(np.asarray(polygon_b, dtype=np.float64), axis=0)
        return 0.0, (float(centre[0]), float(centre[1]))

    best_distance, closest_point = float("inf"), (0.0, 0.0)
    for corners, edges, edges_are_b in ((polygon_a, polygon_b, True), (polygon_b, polygon_a, False)):
        corners = np.asarray(corners, dtype=np.float64)
        starts = np.asarray(edges, dtype=np.float64)
        directions = np.roll(starts, -1, axis=0) - starts
        length_sq = np.einsum("ij,ij->i", directions, directions)
        offsets = corners[:, None, :] - starts[None, :, :]
        fraction = np.clip(np.einsum("nmj,mj->nm", offsets, directions)
                           / np.where(length_sq < 1e-18, 1.0, length_sq), 0.0, 1.0)
        feet = starts[None, :, :] + fraction[..., None] * directions[None, :, :]
        distances = np.linalg.norm(corners[:, None, :] - feet, axis=-1)
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        if float(distances[i, j]) < best_distance:
            best_distance = float(distances[i, j])
            point = feet[i, j] if edges_are_b else corners[i]
            closest_point = (float(point[0]), float(point[1]))
    return best_distance, closest_point
```

</details>

<a id="polygon_geometry.wrap180"></a>

### `wrap180()`

Angle in [-180, 180) degrees.

```python
wrap180(angle_deg) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `angle_deg` | `float` | angle [deg] |

**Returns** `float`

**Example**

```python
>>> wrap180(270.0)
-90.0
```

**How it works**

An angle in [−180°, 180°).

Run as a program, `env.py` starts the manual-control harness (`play.py`).

**Used by** [`env.ASVLidarEnv._nearest_obstacle_clearance`](#env.ASVLidarEnv._nearest_obstacle_clearance), `oracle_feasibility.hold`, `render.Renderer._block_perception`, [`terms.v_port`](rl_policy_reward.md#terms.v_port), [`terms.r8_parts`](rl_policy_reward.md#terms.r8_parts)

<sub>Source: [`static_dynamic_obstacles/src/polygon_geometry.py`](../asv-lidar/static_dynamic_obstacles/src/polygon_geometry.py#L9), lines 9–11</sub>

```python
def wrap180(angle_deg: float) -> float:
    """Angle in [-180, 180) degrees."""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0
```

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

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/env.py`**

| Name | Purpose |
| --- | --- |
| [`ASVLidarEnv._init_channel()`](#env.ASVLidarEnv._init_channel) | A supplied channel is kept for every episode. |
| [`ASVLidarEnv.corridor_breadths`](#env.ASVLidarEnv.corridor_breadths) | Channel width in ship breadths. |
| [`ASVLidarEnv.corridor_bounds_x()`](#env.ASVLidarEnv.corridor_bounds_x) | Smallest and largest x of the channel edges. |
| [`ASVLidarEnv.local_channel_width()`](#env.ASVLidarEnv.local_channel_width) | Twice the distance from the path to the edge on the side of the deviation. |
| [`ASVLidarEnv._clear_state()`](#env.ASVLidarEnv._clear_state) | Set every per-episode variable to its starting value. |
| [`ASVLidarEnv._seed_streams()`](#env.ASVLidarEnv._seed_streams) | Seed the random streams of the episode. |
| [`ASVLidarEnv.estimated_pose()`](#env.ASVLidarEnv.estimated_pose) | The last pose estimate received (x, y, heading). |
| [`ASVLidarEnv._perceive()`](#env.ASVLidarEnv._perceive) | Scan, estimate the pose, gate the scan with the map, pool it and update the tracks. |
| [`ASVLidarEnv._static_returns()`](#env.ASVLidarEnv._static_returns) | World positions of the gated returns, without those within 1.8 m of a track. |
| [`ASVLidarEnv._observe()`](#env.ASVLidarEnv._observe) | Build the observation of this step and keep it. |
| [`ASVLidarEnv._get_obs()`](#env.ASVLidarEnv._get_obs) | The observation of the current frame, built from estimates only. |
| [`ASVLidarEnv._build_observation()`](#env.ASVLidarEnv._build_observation) | Collect the measured values and hand them to the `ObservationBuilder`. |
| [`ASVLidarEnv.encounter_contexts`](#env.ASVLidarEnv.encounter_contexts) | The encounter with each tracked target, as of the last observation. |
| [`ASVLidarEnv._measured_ego()`](#env.ASVLidarEnv._measured_ego) | The last motion estimate received (surge, sway, yaw rate deg/s). |
| [`ASVLidarEnv._sample_ego()`](#env.ASVLidarEnv._sample_ego) | A new motion estimate: the true motion with noise. |
| [`ASVLidarEnv._own_velocity()`](#env.ASVLidarEnv._own_velocity) | The own velocity in the world frame. |
| [`_world_velocity()`](#env._world_velocity) | Body-frame speed (sway positive to starboard) to world x, y. |
| [`ASVLidarEnv._update_path_errors()`](#env.ASVLidarEnv._update_path_errors) | Path errors of the true position, for the reward and the logs. |
| [`ASVLidarEnv.hull_polygon()`](#env.ASVLidarEnv.hull_polygon) | The four corners of the own hull, with the safety margin. |
| [`ASVLidarEnv.collision_kind()`](#env.ASVLidarEnv.collision_kind) | "boundary", "obstacle", "target" or None. |
| [`ASVLidarEnv._border_clearance()`](#env.ASVLidarEnv._border_clearance) | Distance to the nearest channel limit; negative outside. |
| [`ASVLidarEnv._reached_goal()`](#env.ASVLidarEnv._reached_goal) | Within `GOAL_RADIUS` of the goal, or at the end of the path and close to it. |
| [`ASVLidarEnv.step()`](#env.ASVLidarEnv.step) | Carry out one action and advance the simulation by one decision interval. |
| [`ASVLidarEnv._filter_action()`](#env.ASVLidarEnv._filter_action) | Pass the action through the safety layer, when the environment has one. |
| [`ASVLidarEnv._set_commands()`](#env.ASVLidarEnv._set_commands) | Rudder and propulsion commands for this decision, from the action in [-1, 1]. |
| [`ASVLidarEnv._propulsion_override()`](#env.ASVLidarEnv._propulsion_override) | Propulsion set by the emergency stop or by the safety filter's brake, else None. |
| [`ASVLidarEnv._simulate_interval()`](#env.ASVLidarEnv._simulate_interval) | Move the vessel and the target over one decision interval with the commands held. |
| [`ASVLidarEnv._keep_for_replay()`](#env.ASVLidarEnv._keep_for_replay) | Keep a field layout that ended in a collision (`failure_replay` stages). |
| [`ASVLidarEnv.request_emergency_stop()`](#env.ASVLidarEnv.request_emergency_stop) | Ask for a stop at the next step. |
| [`ASVLidarEnv._emergency_stop_override()`](#env.ASVLidarEnv._emergency_stop_override) | Run the stop for this step; returns its propulsion command, or None when inactive. |
| [`ASVLidarEnv._reward_state()`](#env.ASVLidarEnv._reward_state) | The reward's inputs: true values, except those named `perceived_`. |
| [`ASVLidarEnv._reward()`](#env.ASVLidarEnv._reward) | The reward with every term kept (`reward/`). |
| [`ASVLidarEnv._hull_boundary_distance()`](#env.ASVLidarEnv._hull_boundary_distance) | Distance from the hull to the boundary polygon; 0 when a corner is outside. |
| [`ASVLidarEnv._nearest_obstacle_clearance()`](#env.ASVLidarEnv._nearest_obstacle_clearance) | Smallest distance to a static obstacle within the sector the policy observes. |
| [`ASVLidarEnv.render()`](#env.ASVLidarEnv.render) | Draw the present state in the window. |
| [`ASVLidarEnv.close()`](#env.ASVLidarEnv.close) | Close the window. |

**`static_dynamic_obstacles/src/env_scenarios.py`**

| Name | Purpose |
| --- | --- |
| [`ScenarioMixin._set_generated_start_state()`](#env_scenarios.ScenarioMixin._set_generated_start_state) | Generated encounters assume the own ship already at cruise speed on the path heading. |
| [`ScenarioMixin._start_is_clear()`](#env_scenarios.ScenarioMixin._start_is_clear) | No contact at the start, and `START_CLEARANCE_M` to every panel. |
| [`ScenarioMixin._apply_initial_conditions()`](#env_scenarios.ScenarioMixin._apply_initial_conditions) | Start offsets asked for in `options`: `initial_heading_deg`, `initial_heading_error_deg` (or `recovery_heading_deg`), `initial_lateral_offset_m` (or `recovery_fraction` of the half-width) and `initial_speed`. |
| [`ScenarioMixin._sample_layout()`](#env_scenarios.ScenarioMixin._sample_layout) | A simple scene: random channel or basin, panels, and at most one head-on target. |
| [`ScenarioMixin._sample_target()`](#env_scenarios.ScenarioMixin._sample_target) | At most one head-on target, starting beyond the LiDAR range. |
| [`ScenarioMixin._set_channel_path()`](#env_scenarios.ScenarioMixin._set_channel_path) | Path, start and goal from the channel, beginning `start_s` metres along it. |
| [`ScenarioMixin._build_path()`](#env_scenarios.ScenarioMixin._build_path) | Straight or curved path between the start and the goal. |
| [`ScenarioMixin.set_scenario_stage()`](#env_scenarios.ScenarioMixin.set_scenario_stage) | Switch the curriculum stage from the next reset on. |
| [`ScenarioMixin.define_stage()`](#env_scenarios.ScenarioMixin.define_stage) | Add a curriculum stage in this process and switch to it. |
| [`ScenarioMixin.set_constants()`](#env_scenarios.ScenarioMixin.set_constants) | Set run-time switches of `constants` in this process. |
| [`ScenarioMixin._stage_settings()`](#env_scenarios.ScenarioMixin._stage_settings) | The settings of the present curriculum stage; empty without one. |
| [`ScenarioMixin._stage_param()`](#env_scenarios.ScenarioMixin._stage_param) | One setting of the present curriculum stage. |
| [`ScenarioMixin.set_field_mix()`](#env_scenarios.ScenarioMixin.set_field_mix) | Draw `share` of the generated episodes from the field-layout family. |
| [`ScenarioMixin._draw_scenario()`](#env_scenarios.ScenarioMixin._draw_scenario) | A collided layout to replay, a field layout, or a scenario of the current stage. |
| [`ScenarioMixin._load_generated()`](#env_scenarios.ScenarioMixin._load_generated) | Install the supplied scenario, or draw one from the current curriculum stage. |
| [`ScenarioMixin._obstacles_clear_of_encounter()`](#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter) | A feasible layout without the panels near the closest point of approach or within 2 m of the target's start. |
| [`ScenarioMixin._flagged_panels()`](#env_scenarios.ScenarioMixin._flagged_panels) | Panels placed on purpose, for scenarios flagged `conflict` or `occlusion`. |
| [`ScenarioMixin._feasible_layout()`](#env_scenarios.ScenarioMixin._feasible_layout) | A layout that leaves a route from start to goal: redrawn up to `FEASIBILITY_REDRAWS` times, then thinned from the path outwards. |
| [`ScenarioMixin.sample_obstacles()`](#env_scenarios.ScenarioMixin.sample_obstacles) | Draw a layout of panels around the path. |
| [`ScenarioMixin._load_scenario()`](#env_scenarios.ScenarioMixin._load_scenario) | A scene given in full: start, goal, obstacles and targets, with an optional path. |
| [`ScenarioMixin.set_start_pool()`](#env_scenarios.ScenarioMixin.set_start_pool) | From stage `min_stage`, start `share` of the episodes from the states recorded in `path` (`tools/diagnostics/harvest_handback_starts.py`). |
| [`ScenarioMixin._draw_handback()`](#env_scenarios.ScenarioMixin._draw_handback) | Decide whether this episode starts from a recorded state, and draw it. |
| [`ScenarioMixin._replay_handback()`](#env_scenarios.ScenarioMixin._replay_handback) | Replay the steps recorded before the hand-back, with the own ship on its recorded states, so the target and the tracker are where they were. |
| [`ScenarioMixin._jittered()`](#env_scenarios.ScenarioMixin._jittered) | The state with its heading and speed varied, kept only if the hull stays clear. |
| [`ScenarioMixin.own_state()`](#env_scenarios.ScenarioMixin.own_state) | (x, y, heading deg, yaw rate deg/s, surge, sway, rudder angle rad). |
| [`ScenarioMixin._set_own_state()`](#env_scenarios.ScenarioMixin._set_own_state) | Place the own ship on a state from `own_state`. |

**`static_dynamic_obstacles/src/env_info.py`**

| Name | Purpose |
| --- | --- |
| [`InfoMixin._update_perception_metrics()`](#env_info.InfoMixin._update_perception_metrics) | Track acquisition range, and how long the target is visible and tracked. |
| [`normalised_indices()`](#env_info.normalised_indices) | The values of an observation branch that are scaled quantities and so can clip. |
| [`InfoMixin._record_obs_health()`](#env_info.InfoMixin._record_obs_health) | Count, per branch and per value, the steps spent at the scaling limits. |
| [`InfoMixin._build_info()`](#env_info.InfoMixin._build_info) | One step's `info`: motion, command, scene, perception, outcome, reward and panel. |
| [`InfoMixin._governing_context()`](#env_info.InfoMixin._governing_context) | The encounter the COLREGs reward was computed for, otherwise the closest one. |
| [`InfoMixin._panel_view()`](#env_info.InfoMixin._panel_view) | Everything the left panel of `render.py` shows, one entry per block. |
| [`InfoMixin._reward_rows()`](#env_info.InfoMixin._reward_rows) | Per reward term: this step's value, weighted value, episode sum and episode range. |
| [`InfoMixin._obs_health_rows()`](#env_info.InfoMixin._obs_health_rows) | Per observation branch: range, share of steps at a limit, and the worst value. |
| [`InfoMixin._colregs_block()`](#env_info.InfoMixin._colregs_block) | The COLREGs block of the display panel. |
| [`InfoMixin._perception_block()`](#env_info.InfoMixin._perception_block) | The perceived target beside the true one, with its track. |
| [`InfoMixin._true_domain_margin()`](#env_info.InfoMixin._true_domain_margin) | Distance from the own ship to the nearest target's position less the domain radius in that direction; negative inside the domain, None without a target. |

**`static_dynamic_obstacles/src/safety_filters.py`**

| Name | Purpose |
| --- | --- |
| [`create_safety_filter()`](#safety_filters.create_safety_filter) | `safety_v<N>.SafetyFilterV<N>`; a number above the newest version gives version 3. |

**`static_dynamic_obstacles/src/polygon_geometry.py`**

| Name | Purpose |
| --- | --- |
| [`polygons_overlap()`](#polygon_geometry.polygons_overlap) | Do two convex polygons overlap? (separating-axis test) |
| [`polygon_gap()`](#polygon_geometry.polygon_gap) | Closest distance between two polygons, and the closest point on `polygon_b`. |
| [`wrap180()`](#polygon_geometry.wrap180) | Angle in [-180, 180) degrees. |
