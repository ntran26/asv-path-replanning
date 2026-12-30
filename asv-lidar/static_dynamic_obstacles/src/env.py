"""Gymnasium environment: a survey vessel follows a path among static obstacles and one
target vessel.

Each decision (2 Hz):

    action -> safety layer -> rudder and propulsion commands -> vessel physics (substeps)
    LiDAR scan -> map gate -> 27 sectors, and clustering -> tracking -> encounter context
    -> observation (a dictionary of six branches, 70 values) -> reward

The policy sees only estimates (gated scan, noisy pose and speed, tracks).  Collisions, the
goal test and the path-following and safety rewards use the true state.

Where to change things:

    settings and constants        constants.py
    observation                   observation.py, called from `_get_obs`
    reward                        reward/, called from `_reward`
    scenes, obstacles, targets    env_scenarios.py
    logged values and the panel   env_info.py

`python src/env.py` starts manual control (`play.py`).
"""
from __future__ import annotations

import math
import sys
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

import boundary_raycast
import constants as cfg
import corridor
import emergency_stop as estop
import scenario as scenarios
import ship
import targets
import tracking
from asv_lidar import Lidar
from env_info import InfoMixin
from env_scenarios import FAILURE_POOL_SIZE, ScenarioMixin
from observation import ObservationBuilder, observation_space
from path import ReferencePath
from polygon_geometry import polygon_gap, polygons_overlap, wrap180
from reward import RewardConfig, RewardFunction
from reward import terms as reward_terms
from safety_filters import create_safety_filter

TargetShip = targets.Target          # the name used by the tests and the play program


class ASVLidarEnv(ScenarioMixin, InfoMixin, gym.Env):
    """See the module description.  Every argument has the paper's setting as its default."""

    metadata = {"render_modes": ["human"]}

    # Safety filter (version 2 and later) and its counters; cleared at every reset
    _safety_v2 = None                         # created at the first step that needs it
    _v2_brake = False                         # set by the filter: full astern for this step
    safety_v2_changed = False
    safety_v2_steps = safety_v2_brake_steps = 0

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

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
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

    def _seed_streams(self, seed: int, original_seed) -> None:
        np.random.seed(original_seed)
        self._rng = np.random.default_rng(original_seed)
        self.lidar.rng = self.tracker.rng = self._rng
        if self._pose_noise is not None:
            self._pose_noise.rng = self._rng
        self._stale_rng = np.random.default_rng(seed + 7_919)
        self._start_rng = np.random.default_rng(seed + 15_485_863)

    def _clear_safety_filter(self) -> None:
        self._safety_v2, self._v2_brake = None, False
        self.safety_v2_changed = False
        self.safety_v2_steps = self.safety_v2_brake_steps = 0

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

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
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

    def _propulsion_override(self) -> Optional[float]:
        """Propulsion set by the emergency stop or by the safety filter's brake, else None."""
        self._estop_started = False               # true only in the step that starts a stop
        override = self._emergency_stop_override()
        if override is None and self._v2_brake:
            override = estop.S2_FULL_ASTERN if self._observed_surge > cfg.ESTOP_STOP_SPEED else 0.0
            self.safety_v2_brake_steps += 1
        return override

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

    def _keep_for_replay(self) -> None:
        """Keep a field layout that ended in a collision (`failure_replay` stages)."""
        if (self.scenario is not None and (self.scenario.flags or {}).get("fixed_obstacles")
                and float(self._stage_param("failure_replay", 0.0)) > 0.0):
            self._failure_pool = self._failure_pool[1 - FAILURE_POOL_SIZE:] + [self.scenario]

    # ------------------------------------------------------------------
    # Emergency stop
    # ------------------------------------------------------------------
    def request_emergency_stop(self, reason: str = "manual") -> None:
        """Ask for a stop at the next step."""
        self._estop_request = str(reason)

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

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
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

    def estimated_pose(self) -> Tuple[float, float, float]:
        """The last pose estimate received (x, y, heading)."""
        if self._pose_hold is None:
            raise RuntimeError("reset the environment before reading its estimated pose")
        return self._pose_hold

    def _measured_ego(self) -> Tuple[float, float, float]:
        """The last motion estimate received (surge, sway, yaw rate deg/s)."""
        if self._ego_hold is None:
            raise RuntimeError("reset the environment before reading its ego estimate")
        return self._ego_hold

    def _sample_ego(self) -> Tuple[float, float, float]:
        """A new motion estimate: the true motion with noise."""
        u, v, r = self.u_body, self.v_body, self.asv_w
        if self.ego_speed_noise > 0.0:
            u += float(self._rng.normal(0.0, self.ego_speed_noise))
            v += float(self._rng.normal(0.0, self.ego_speed_noise))
        if self.ego_yaw_rate_noise_dps > 0.0:
            r += float(self._rng.normal(0.0, self.ego_yaw_rate_noise_dps))
        return u, v, r

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _observe(self) -> Dict[str, np.ndarray]:
        obs = self._get_obs()
        self._obs_hold = self._obs_fresh
        self._record_obs_health(obs)
        return obs

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """The observation of the current frame, built from estimates only."""
        if self._obs_cache is None:
            self._obs_cache = self._build_observation()
        return {key: value.copy() for key, value in self._obs_cache.items()}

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

    @property
    def encounter_contexts(self):
        """The encounter with each tracked target, as of the last observation."""
        return self.observer.encounter_contexts

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------
    def _reward(self, action, collision: Optional[str], reached_goal: bool, truncated: bool):
        """The reward with every term kept (`reward/`)."""
        self.last_reward_state = self._reward_state(action)
        self.last_reward = self.reward_fn(
            self.last_reward_state, self.observer.encounter_contexts,
            collision=collision, reached_goal=reached_goal, truncated=truncated,
            estop_triggered=bool(self._estop_started))
        return self.last_reward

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

    # ------------------------------------------------------------------
    # Path and goal
    # ------------------------------------------------------------------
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

    def _update_distance_to_goal(self) -> None:
        self.distance_to_goal = float(np.hypot(self.asv_x - self.goal_x, self.asv_y - self.goal_y))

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

    # ------------------------------------------------------------------
    # Channel geometry, collisions and clearances (true state)
    # ------------------------------------------------------------------
    @property
    def corridor_breadths(self) -> float:
        """Channel width in ship breadths."""
        return self.corridor_width / cfg.BREADTH

    def corridor_bounds_x(self) -> Tuple[float, float]:
        """Smallest and largest x of the channel edges."""
        left, right = self.channel.edges()
        xs = np.concatenate([left[:, 0], right[:, 0]])
        return float(xs.min()), float(xs.max())

    def local_channel_width(self) -> float:
        """Twice the distance from the path to the edge on the side of the deviation.  In a
        channel this is its width at the vessel's position."""
        return 2.0 * self.channel.half_width_on_side(self.s_along + self.path_start_s, self.cross_track_error)

    def _own_velocity(self) -> np.ndarray:
        return _world_velocity(self.u_body, self.v_body, self.asv_h)

    def hull_polygon(self) -> List[Tuple[float, float]]:
        """The four corners of the own hull, with the safety margin."""
        half_length = 0.5 * (ship.VESSEL_LENGTH + 2.0 * ship.HULL_MARGIN)
        half_width = 0.5 * (ship.VESSEL_WIDTH + 2.0 * ship.HULL_MARGIN)
        heading = math.radians(self.asv_h)
        sin_h, cos_h = math.sin(heading), math.cos(heading)
        return [(self.asv_x + ahead * sin_h - port * cos_h, self.asv_y + ahead * cos_h + port * sin_h)
                for ahead, port in ((half_length, half_width), (half_length, -half_width),
                                    (-half_length, -half_width), (-half_length, half_width))]

    def collision_kind(self, hull) -> Optional[str]:
        """"boundary", "obstacle", "target" or None."""
        if self._border_clearance(hull) < 0.0:
            return "boundary"
        if any(polygons_overlap(hull, obstacle) for obstacle in self.obstacles):
            return "obstacle"
        if any(polygons_overlap(hull, target.hull()) for target in self.targets):
            return "target"
        return None

    def _border_clearance(self, hull) -> float:
        """Distance to the nearest channel limit; negative outside."""
        left, right = self.corridor_bounds_x()
        xs, ys = [p[0] for p in hull], [p[1] for p in hull]
        return float(min(min(xs) - left, right - max(xs), min(ys), self.map_height - max(ys)))

    def _hull_boundary_distance(self, hull) -> float:
        """Distance from the hull to the boundary polygon; 0 when a corner is outside."""
        xs, ys = np.asarray([p[0] for p in hull]), np.asarray([p[1] for p in hull])
        if not np.all(boundary_raycast.points_in_polygon(xs, ys, self.boundary_polygon)):
            return 0.0
        return float(np.min(boundary_raycast.points_boundary_distance(xs, ys, self.boundary_polygon)))

    def _nearest_obstacle_clearance(self, hull) -> float:
        """Smallest distance to a static obstacle within the sector the policy observes."""
        nearest = float("inf")
        for obstacle in self.obstacles:
            distance, (x, y) = polygon_gap(hull, obstacle)
            bearing = wrap180(math.degrees(math.atan2(x - self.asv_x, y - self.asv_y)) - self.asv_h)
            if abs(bearing) <= cfg.OBS_SWATH_HALF_DEG:
                nearest = min(nearest, distance)
        return nearest

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode != "human":
            return
        if self.renderer is None:
            from render import Renderer          # here: training runs without pygame
            self.renderer = Renderer(self.map_width, self.map_height)
        self.renderer.draw(self)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _world_velocity(surge: float, sway: float, heading_deg: float) -> np.ndarray:
    """Body-frame speed (sway positive to starboard) to world x, y."""
    heading = math.radians(heading_deg)
    return np.array([surge * math.sin(heading) + sway * math.cos(heading),
                     surge * math.cos(heading) - sway * math.sin(heading)])


if __name__ == "__main__":
    from play import main                       # here: play imports this module

    raise SystemExit(main(sys.argv[1:]))
