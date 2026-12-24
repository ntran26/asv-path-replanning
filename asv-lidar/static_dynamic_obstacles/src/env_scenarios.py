"""How an episode's scene is built: channel, path, static obstacles, target and start state.

`ScenarioMixin` is the part of `ASVLidarEnv` that runs at reset.  An episode comes from one
of these sources, in this order:

1. `options["scenario"]`   a scene written out in full (start, goal, obstacles, targets)
2. `options["generated"]`  a scenario supplied by an evaluation set
3. the curriculum          `scenario_stage` is set: drawn by `scenario.ScenarioGenerator`, or,
                           for the share `field_mix`, by `field_training.sample`
4. none of these           a simple scene with at most one head-on target
"""
from __future__ import annotations

import math
import pickle
import queue
import threading
from typing import List, Optional, Tuple

import numpy as np

import boundary_raycast
import constants as cfg
import corridor
import feasibility
import scenario as scenarios
import targets
from obstacles import ObstacleSampler
from path import ReferencePath, curved_points, straight_points

Polygon = List[Tuple[float, float]]

START_CLEARANCE_M = 0.30            # hull to any panel at the start (stages with `start_clear`)
MAX_START_REDRAWS = 20
MAX_GENERATOR_DRAWS = 20
FAILURE_POOL_SIZE = 64              # collided layouts kept for replay (`failure_replay` stages)
HANDBACK_JITTER_DEG = 10.0          # start-state variation around a recorded hand-back
HANDBACK_JITTER_SPEED = 0.2


class ScenarioMixin:
    """Scene construction for `ASVLidarEnv`."""

    def _init_scenario_options(self) -> None:
        self.field_mix = 0.0                 # share of generated episodes with a field layout
        self._field_options = {"weights": None, "varying_share": None, "solvable_only": False,
                               "near_share": 0.0, "straight_share": None}
        self._field_queue: Optional[queue.Queue] = None
        self._failure_pool: list = []
        self._start_pool: Optional[list] = None
        self._start_redraw_depth = 0
        # Counters read by the diagnostics.
        self.failure_replays = self.handback_starts = 0
        self.st_redraws = self.start_redraws = 0
        self.layout_redraws = self.layout_thinned = self.flagged_panels = 0

    # ------------------------------------------------------------------
    # Curriculum settings
    # ------------------------------------------------------------------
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

    def define_stage(self, stage: int, definition: dict) -> None:
        """Add a curriculum stage in this process and switch to it."""
        cfg.CURRICULUM_STAGES[int(stage)] = dict(definition)
        self.set_scenario_stage(int(stage))

    def set_constants(self, overrides: dict) -> None:
        """Set run-time switches of `constants` in this process."""
        for name, value in (overrides or {}).items():
            setattr(cfg, name, value)

    def _stage_settings(self) -> dict:
        if self.scenario_stage is None:
            return {}
        return cfg.CURRICULUM_STAGES.get(int(self.scenario_stage)) or {}

    def _stage_param(self, key, default):
        return self._stage_settings().get(key, default)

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

    # ------------------------------------------------------------------
    # Generated scenarios
    # ------------------------------------------------------------------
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

    def _solvable_in_space_and_time(self, generated) -> bool:
        import feasibility_st
        return feasibility_st.solvable((self.start_x, self.start_y), (self.goal_x, self.goal_y),
                                       self.obstacles, generated)["solvable"]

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

    # ------------------------------------------------------------------
    # Static obstacles
    # ------------------------------------------------------------------
    def sample_obstacles(self, num_obs: int) -> List[Polygon]:
        sampler = ObstacleSampler(self.path, self.map_width, self.map_height,
                                  (self.start_x, self.start_y), (self.goal_x, self.goal_y))
        layout = sampler.sample(num_obs)
        self.scenario_mode_used = sampler.mode_used
        return layout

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

    # ------------------------------------------------------------------
    # Written-out and simple scenes
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Reference path
    # ------------------------------------------------------------------
    def _set_channel_path(self, start_s: float) -> None:
        """Path, start and goal from the channel, beginning `start_s` metres along it."""
        self.path_start_s = float(start_s)
        points = self.channel.reference_path_points(start_s=start_s)
        self.path = ReferencePath(points, self.lookahead_fraction)
        self.start_x, self.start_y = float(points[0][0]), float(points[0][1])
        self.goal_x, self.goal_y = float(points[-1][0]), float(points[-1][1])
        self.path_mode_used = "corridor"

    def _build_path(self) -> None:
        """Straight or curved path between the start and the goal."""
        self.path_mode_used = self.path_mode
        if self.path_mode == "mixed":
            self.path_mode_used = "curve" if np.random.rand() < self.curve_prob else "straight"
        ends = (self.start_x, self.start_y, self.goal_x, self.goal_y)
        points = (curved_points(*ends, self.map_width, self.map_height)
                  if self.path_mode_used == "curve" else straight_points(*ends))
        self.path = ReferencePath(points, self.lookahead_fraction)

    # ------------------------------------------------------------------
    # Start state
    # ------------------------------------------------------------------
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

    def _start_is_clear(self) -> bool:
        """No contact at the start, and `START_CLEARANCE_M` to every panel."""
        hull = self.hull_polygon()
        if self.collision_kind(hull) is not None:
            return False
        from paper2_set import polygon_distance
        return all(polygon_distance(np.asarray(hull, dtype=float), np.asarray(polygon, dtype=float))
                   >= START_CLEARANCE_M for polygon in self.obstacles)

    def own_state(self) -> Tuple[float, ...]:
        """(x, y, heading deg, yaw rate deg/s, surge, sway, rudder angle rad)."""
        return (float(self.asv_x), float(self.asv_y), float(self.asv_h), float(self.asv_w),
                float(self.u_body), float(self.v_body), float(self.model._s[4, 0]))

    def _set_own_state(self, state) -> None:
        """Place the own ship on a state from `own_state`."""
        x, y, heading, yaw_rate, surge, sway, rudder_angle = map(float, state)
        self.asv_x, self.asv_y, self.asv_h, self.asv_w = x, y, heading % 360.0, yaw_rate
        self.u_body, self.v_body = surge, sway
        self.model._s[:5, 0] = surge, sway, math.radians(yaw_rate), math.radians(heading), rudder_angle

    # ------------------------------------------------------------------
    # Hand-back starts: episodes that begin where the safety layer returned the helm
    # ------------------------------------------------------------------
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

    def _draw_handback(self, options: dict):
        if (not self._start_pool or options.get("_no_handback") or options.get("generated") is not None
                or options.get("scenario") is not None or self.scenario_stage is None
                or int(self.scenario_stage) < self._start_min_stage
                or self._handback_rng.uniform() >= self._start_share):
            return None
        return self._start_pool[int(self._handback_rng.integers(len(self._start_pool)))]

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

    def _jittered(self, state):
        """The state with its heading and speed varied, kept only if the hull stays clear."""
        varied = list(state)
        varied[2] = state[2] + float(self._handback_rng.uniform(-HANDBACK_JITTER_DEG, HANDBACK_JITTER_DEG))
        varied[4] = max(0.0, state[4] * float(self._handback_rng.uniform(1 - HANDBACK_JITTER_SPEED,
                                                                         1 + HANDBACK_JITTER_SPEED)))
        self._set_own_state(varied)
        return varied if self.collision_kind(self.hull_polygon()) is None else list(state)


def _as_polygons(polygons) -> List[Polygon]:
    return [[tuple(map(float, p)) for p in polygon] for polygon in polygons]
