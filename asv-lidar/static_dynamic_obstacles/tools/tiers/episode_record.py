"""What is recorded of an evaluation episode: one row of `episodes.csv`, and the trajectories.

    record = EpisodeRecord(env)              # after env.reset(...)
    record.add(action, reward, info)         # after every env.step(...)
    row = record.row(built, policy)
    trajectories = record.trajectories()

Metrics follow the definitions in `src/metrics.py`.  Positions are the true ones.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List

import numpy as np

import constants as cfg
import metrics

COLREGS_PARTS = ("port", "bow", "side", "hold", "r8")
# The dense terms of the reward (`reward.terms.DENSE_TERMS`): seven task terms and the COLREGs group
REWARD_TERMS = ("pf", "prog", "exist", "smooth", "obs", "bnd", "dom", "col")


def _finite(value: float) -> float:
    return value if math.isfinite(value) else float("nan")


class EpisodeRecord:

    def __init__(self, env) -> None:
        self.env = env
        self.info: Dict = {}
        self.steps = 0
        self.total_reward = 0.0

        # Reward: weighted sum per term, and the steps on which a term was not zero
        self.reward_sum, self.reward_steps = Counter(), Counter()
        self.colregs_sum, self.colregs_steps = Counter(), Counter()
        self.violation_steps = 0

        # Motion and control
        self.speeds: List[float] = []
        self.cross_track: List[float] = []
        self.rudder: List[float] = []
        self.max_path_rate = 0.0

        # Clearance from hull to hull, and range from centre to centre [m]
        self.obstacle_clearance = self.boundary_clearance = self.target_clearance = float("inf")
        self.target_range = float("inf")
        self.domain_intrusion, self.domain_steps = 0.0, 0

        # Encounter and emergency stops
        self.first_engaged_class = None
        self.engaged_steps = self.port_sense_steps = 0
        self.stop_reasons: List[str] = []
        self._stop_events = 0

        # Trajectories: x, y, heading, speed of the own ship; x, y, heading of the first target
        self.own: List[tuple] = []
        self.target: List[tuple] = []
        self.engaged: List[bool] = []
        self._add_state(False)

    # --- every step ------------------------------------------------------------------------------
    def add(self, action, reward: float, info: Dict) -> None:
        self.info = info
        self.steps += 1
        self.total_reward += float(reward)
        self._add_reward(info)
        self.speeds.append(float(info["speed_mps"]))
        self.cross_track.append(float(self.env.cross_track_error))
        self.rudder.append(float(np.clip(action[0], -1.0, 1.0)))
        self.max_path_rate = max(self.max_path_rate, abs(float(info["r_path_radps"])))
        self._add_clearances()
        self._add_state(self._add_encounters())
        if int(info["estop/events"]) > self._stop_events:
            self._stop_events = int(info["estop/events"])
            self.stop_reasons.append(self.env.estop.events[-1].reason)

    def _add_reward(self, info: Dict) -> None:
        for name in REWARD_TERMS:
            value = float(info.get(f"reward/weighted/{name}", 0.0))
            self.reward_sum[name] += value
            self.reward_steps[name] += int(value != 0.0)
        for name in ("terminal", "intervention"):
            self.reward_sum[name] += float(info.get(f"reward/{name}", 0.0))
        parts = {name: float(info.get(f"colregs/v_{name}", 0.0)) for name in COLREGS_PARTS}
        for name, value in parts.items():
            self.colregs_sum[name] += value
            self.colregs_steps[name] += int(value > 0.0)
        self.violation_steps += int(any(value > 0.0 for value in parts.values()))

    def _add_clearances(self) -> None:
        env, hull = self.env, self.env.hull_polygon()
        if env.obstacles:
            self.obstacle_clearance = min(self.obstacle_clearance,
                                          metrics.min_obstacle_clearance(hull, env.obstacles))
        self.boundary_clearance = min(self.boundary_clearance, float(env._hull_boundary_distance(hull)))
        for target in env.targets:
            self.target_clearance = min(self.target_clearance, metrics.polygon_distance(hull, target.hull()))
            self.target_range = min(self.target_range,
                                    math.hypot(target.x - env.asv_x, target.y - env.asv_y))
        intrusion = float(getattr(env.last_reward_state, "dom_intrusion", 0.0) or 0.0)
        self.domain_intrusion = max(self.domain_intrusion, intrusion)
        self.domain_steps += int(intrusion > 0.0)

    def _add_encounters(self) -> bool:
        """Counts the steps with an active encounter; returns whether there is one now."""
        contexts = self.env.encounter_contexts.values()
        for context in contexts:
            if context.engaged and context.tcpa > 0.0:
                self.engaged_steps += 1
                self.first_engaged_class = self.first_engaged_class or str(context.cls)
                self.port_sense_steps += int(context.compliant_turn_sense < 0
                                             and str(context.cls) != "overtaking")
        return any(bool(context.engaged) for context in contexts)

    def _add_state(self, engaged: bool) -> None:
        env = self.env
        self.own.append((env.asv_x, env.asv_y, float(env.asv_h), float(env.speed_mps)))
        if env.targets:
            self.target.append((env.targets[0].x, env.targets[0].y, float(env.targets[0].heading)))
        self.engaged.append(engaged)

    # --- after the episode -----------------------------------------------------------------------
    def outcome(self) -> str:
        if self.info["collided"]:
            return f"collision:{self.info['collision_kind']}"
        return "goal" if self.info["reached_goal"] else "timeout"

    def row(self, built, policy: str) -> Dict:
        info, dt = self.info, float(cfg.UPDATE_RATE)
        hit_target = info["collision_kind"] == "target"
        ct = float(getattr(built, "ct_deg", 0.0))
        crossing = built.encounter_class == "crossing"
        path_length = metrics._polyline_length(self.env.asv_path)
        reference_length = float(self.env.path.length)
        rudder = np.asarray(self.rudder)
        return {
            # scenario
            "policy": policy, "class": built.encounter_class, "width": float(built.nominal_width),
            "dcpa_m": float(getattr(built, "dcpa_m", 0.0)), "ct_deg": ct,
            "crossing_side": ("port" if ct < 180.0 else "starboard") if crossing else "",
            "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
            "crossing_escapable": getattr(built, "crossing_escapable", None),
            # outcome and reward
            "outcome": self.outcome(), "collided": bool(info["collided"]), "collided_target": hit_target,
            "steps": self.steps, "return": self.total_reward, "colregs_integral": self.reward_sum["col"],
            **{f"frames_v_{name}": self.colregs_steps[name] for name in COLREGS_PARTS},
            **{f"integral_v_{name}": self.colregs_sum[name] for name in COLREGS_PARTS},
            # motion
            "mean_speed": float(np.mean(self.speeds)), "max_speed": float(np.max(self.speeds)),
            "min_target_range": self.target_range,
            "rms_cte": float(np.sqrt(np.mean(np.square(self.cross_track)))),
            # safety layer
            "estops": len(self.stop_reasons), "estop_reasons": " | ".join(self.stop_reasons),
            "safety_v2_steps": int(getattr(self.env, "safety_v2_steps", 0)),
            "safety_v2_brake_steps": int(getattr(self.env, "safety_v2_brake_steps", 0)),
            "estop_then_target_collision": bool(self.stop_reasons) and hit_target,
            # encounter
            "first_engaged_cls": self.first_engaged_class or "never",
            "engaged_frames": self.engaged_steps,
            "p_port_sense": self.port_sense_steps / max(self.engaged_steps, 1),
            "ever_port_sense_non_overtaking": self.port_sense_steps > 0,
            "r_path_max": self.max_path_rate,
            # metrics of the results table
            "completion_time_s": self.steps * dt,
            "min_speed": float(np.min(self.speeds)),
            "path_length_m": path_length,
            "path_efficiency": path_length / reference_length if reference_length > 1e-6 else float("nan"),
            "min_obstacle_clearance": _finite(self.obstacle_clearance),
            "min_boundary_clearance": _finite(self.boundary_clearance),
            "mean_abs_rudder_rate": (float(np.mean(np.abs(np.diff(rudder * metrics.MAX_RUD_ANGLE)))) / dt
                                     if len(rudder) > 1 else 0.0),
            "rudder_saturation_fraction": float(np.mean(np.abs(rudder) >= metrics.SATURATION_THRESHOLD)),
            "control_effort": float(np.sum(np.square(self.rudder)) * dt),
            # target ship; the intrusion is a fraction of the domain radius
            "min_target_clearance": _finite(self.target_clearance),
            "domain_intrusion_max": self.domain_intrusion,
            "domain_time_s": self.domain_steps * dt,
            "colregs_violation_time_s": self.violation_steps * dt,
            # reward terms
            **{f"reward_int_{name}": self.reward_sum[name]
               for name in (*REWARD_TERMS, "terminal", "intervention")},
            **{f"reward_active_{name}": self.reward_steps[name] for name in REWARD_TERMS},
        }

    def trajectories(self) -> Dict[str, np.ndarray]:
        """Tracks with the reference path, for the offline COLREGs checks."""
        def column(rows, i):
            return np.array([row[i] for row in rows], np.float32)

        tracks = {"own_x": column(self.own, 0), "own_y": column(self.own, 1), "own_h": column(self.own, 2),
                  "own_u": column(self.own, 3), "engaged": np.array(self.engaged, bool),
                  "path": np.asarray(self.env.path.points, np.float32)}
        if self.target and len(self.target) == len(self.own):
            tracks.update(tgt_x=column(self.target, 0), tgt_y=column(self.target, 1),
                          tgt_h=column(self.target, 2))
        return tracks
