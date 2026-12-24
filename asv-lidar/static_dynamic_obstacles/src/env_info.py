"""What the environment reports: the step's `info`, the display panel and the perception
and observation-range statistics.

`InfoMixin` is a part of `ASVLidarEnv`.  Nothing here affects the observation, the reward or
the motion.  The panel drawn by `render.py` is built here from the same values as `info`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

import constants as cfg
import cpa_cri
from observation import (CONTEXT_FEATURES, NORMALISED_CONTEXT_INDICES, NORMALISED_SLOT_INDICES,
                         branch_feature_names)
from reward import terms as reward_terms
from ship import MAX_RUD_ANGLE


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


class InfoMixin:
    """Reporting for `ASVLidarEnv`."""

    def _clear_statistics(self) -> None:
        self.clip_steps = {branch: 0 for branch in self.observation_space.spaces}
        self.dim_clip_steps: Dict[str, np.ndarray] = {}
        self.branch_extremes: Dict[str, tuple] = {}
        self.obs_steps = 0
        self.misclassified_steps = 0
        self.acquisition_range: Optional[float] = None
        self.steps_target_visible = 0
        self.steps_target_tracked = 0

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # The step's info
    # ------------------------------------------------------------------
    def _estop_reason(self) -> str:
        return self.estop.events[-1].reason if self.estop.active else ""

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

    def _governing_context(self, contexts):
        """The encounter the COLREGs reward was computed for, otherwise the closest one."""
        if not contexts:
            return None
        track_id = self.last_reward.colregs_track if self.last_reward else None
        if track_id in contexts:
            return contexts[track_id]
        return min(contexts.values(), key=lambda context: context.rng)

    # ------------------------------------------------------------------
    # The display panel
    # ------------------------------------------------------------------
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

    def _reward_rows(self, breakdown) -> list:
        """Per reward term: this step's value, weighted value, episode sum and episode range."""
        return [{"name": row["name"],
                 "inst": float(breakdown.term.get(row["name"], 0.0)),
                 "xw": float(breakdown.weighted.get(row["name"], 0.0)),
                 "sum": float(row["sum"]),
                 "lo": float(row["lo"]),
                 "hi": float(row["hi"]),
                 "flat": bool(row["flat"])} for row in self.reward_fn.audit.rows()]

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
