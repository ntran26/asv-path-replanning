"""The observation: six branches, 70 values with one target.

    branch      contents                                      size
    lidar       pooled closeness of the obstacles               27
    boundary    closeness of the water's edge                    7
    ego         u, v, r                                          3
    path        cross-track, course and look-ahead errors        3
    target      15 features and a presence bit                  16
    context     12 encounter values and the previous action     14

The order of the values is fixed in `OBSERVATION_SPEC.md`; every trained policy depends on it.

A target keeps its slot until its track is lost.  The presence bit is needed because zero is a
valid bearing or relative speed, so an empty slot cannot be recognised from zeros alone.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from gymnasium.spaces import Box, Dict as DictSpace

import constants as cfg
import encounter as enc
from colregs.context import CLEARING, ENGAGED, IDLE, ContextManager, EncounterContext
from tracking import Track

# Per-slot feature layout.  Documented in OBSERVATION_SPEC.md; this tuple is the
# machine-readable copy and the two must agree.
SLOT_FEATURE_NAMES = (
    "distance_to_domain",        # 0
    "bearing_sin",               # 1
    "bearing_cos",               # 2
    "ct_sin",                    # 3
    "ct_cos",                    # 4
    "target_speed",              # 5
    "relative_speed",            # 6
    "dcpa",                      # 7
    "tcpa",                      # 8
    "cri",                       # 9
    "class_none",                # 10
    "class_head_on",             # 11
    "class_crossing",            # 12
    "class_overtaking",          # 13
    "class_being_overtaken",     # 14
    "presence",                  # 15
)
assert len(SLOT_FEATURE_NAMES) == cfg.TARGET_FEATURES
PRESENCE_INDEX = SLOT_FEATURE_NAMES.index("presence")
CLASS_SLICE = slice(10, 15)
OBSERVATION_SCHEMA_VERSION = 3
CONTEXT_FEATURE_NAMES = (
    "engaged", "clearing", "compliant_turn_sense", "heading_change",
    "speed_change", "turn_admissible", "slowdown_clears",
    "admissibility_known", "action_required", "proximity_gate",
    "in_extremis", "engagement_age",
)
CONTEXT_FEATURES = len(CONTEXT_FEATURE_NAMES)
PREVIOUS_ACTION_FEATURES = 2
NORMALISED_CONTEXT_INDICES = (3, 4, 11)

# Features that can saturate through their scaling, for the clipping statistics.  The sines,
# cosines, class code and presence bit reach +/-1 by definition and are left out.
NORMALISED_SLOT_FEATURES = (
    "distance_to_domain", "target_speed", "relative_speed",
    "dcpa", "tcpa", "cri",
)
NORMALISED_SLOT_INDICES = tuple(SLOT_FEATURE_NAMES.index(n)
                                for n in NORMALISED_SLOT_FEATURES)


def branch_feature_names(branch: str, n_slots: int = cfg.N_MAX_TARGETS) -> tuple:
    """Human names for one branch's dimensions, for the panel's drill-down."""
    if branch == "lidar":
        return tuple(f"sector{i}" for i in range(cfg.LIDAR_SECTORS))
    if branch == "boundary":
        return tuple(f"bnd{b:+.0f}" for b in cfg.BOUNDARY_BEARINGS_DEG)
    if branch == "ego":
        return ("u", "v", "r")
    if branch == "path":
        return ("e_y", "chi", "chi_LA")
    if branch == "target":
        return tuple(f"{name}" for _ in range(n_slots)
                     for name in SLOT_FEATURE_NAMES)
    if branch == "context":
        return (tuple(name for _ in range(n_slots) for name in CONTEXT_FEATURE_NAMES)
                + ("previous_rudder", "previous_throttle"))
    return ()

TARGET_DIM = cfg.N_MAX_TARGETS * cfg.TARGET_FEATURES
CONTEXT_DIM = cfg.N_MAX_TARGETS * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES
OBS_DIM = cfg.LIDAR_SECTORS + cfg.BOUNDARY_RAYS + 3 + 3 + TARGET_DIM + CONTEXT_DIM


def observation_space(n_slots: int = cfg.N_MAX_TARGETS) -> DictSpace:
    """Revision-3 space, with target and context widths derived from slots."""
    n_slots = int(n_slots)
    if n_slots < 1:
        raise ValueError("n_slots must be at least 1")
    return DictSpace({
        "lidar": Box(0.0, 1.0, shape=(cfg.LIDAR_SECTORS,), dtype=np.float32),
        "boundary": Box(0.0, 1.0, shape=(cfg.BOUNDARY_RAYS,), dtype=np.float32),
        "ego": Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        "path": Box(-1.0, 1.0, shape=(3,), dtype=np.float32),
        "target": Box(-1.0, 1.0, shape=(n_slots * cfg.TARGET_FEATURES,), dtype=np.float32),
        "context": Box(-1.0, 1.0,
                       shape=(n_slots * CONTEXT_FEATURES + PREVIOUS_ACTION_FEATURES,),
                       dtype=np.float32),
    })


# --- Per-slot features -----------------------------------------------------------------------
def slot_features(ctx: EncounterContext) -> np.ndarray:
    """The 16 values of one occupied slot, read from its `EncounterContext`.

    Angles enter as sine and cosine to avoid the jump at +/-180 deg.
    """
    a = math.radians(ctx.alpha)
    c = math.radians(ctx.ct)

    kinematics = np.array([
        np.clip(ctx.d_domain / cfg.D_SCALE, 0.0, 1.0),
        math.sin(a),
        math.cos(a),
        math.sin(c),
        math.cos(c),
        np.clip(ctx.speed_ts / cfg.SPEED_SCALE, 0.0, 1.0),
        np.clip(ctx.v_rel / cfg.SPEED_SCALE, 0.0, 1.0),
        np.clip(ctx.dcpa_domain / cfg.DOMAIN_RADIUS_DCPA, 0.0, cfg.DCPA_CLIP_DOMAINS)
        / cfg.DCPA_CLIP_DOMAINS,
        np.clip(ctx.tcpa, -cfg.TCPA_CLIP, cfg.TCPA_CLIP) / cfg.TCPA_CLIP,
        np.clip(ctx.cri, 0.0, 1.0),
    ], dtype=np.float32)

    presence = np.ones(1, dtype=np.float32)
    return np.concatenate([kinematics, enc.one_hot(ctx.cls), presence]).astype(np.float32)


def context_features(ctx: EncounterContext, heading_os_deg: float,
                     u: float, step_index: int) -> np.ndarray:
    """The encounter state that the reward uses, from perceived values and the map only."""
    latched = ctx.state != IDLE
    heading_change = ((heading_os_deg - ctx.psi_engage + 180.0) % 360.0 - 180.0
                      if latched else 0.0)
    age_seconds = (max(0, step_index - ctx.t_engage) * cfg.UPDATE_RATE if latched else 0.0)
    return np.array([
        float(ctx.state == ENGAGED), float(ctx.state == CLEARING),
        float(ctx.compliant_turn_sense), heading_change / 180.0,
        np.clip((u - ctx.u_engage) / cfg.SPEED_SCALE, -1.0, 1.0) if latched else 0.0,
        float(ctx.turn_admissible), float(ctx.slowdown_clears),
        float(ctx.admissibility_known), np.clip(ctx.a_req, 0.0, 1.0),
        np.clip(ctx.rho, 0.0, 1.0), float(ctx.in_extremis),
        np.clip(age_seconds / max(cfg.T_ENGAGE, 1e-9), 0.0, 1.0),
    ], dtype=np.float32)


# --- Slot management -------------------------------------------------------------------------
class SlotManager:
    """Assigns tracks to observation slots and keeps the assignment while the track lives.

    With several slots, a full board is contested by risk.
    """

    def __init__(self, n_slots: int = cfg.N_MAX_TARGETS) -> None:
        self.n_slots = int(n_slots)
        if self.n_slots < 1:
            raise ValueError("n_slots must be at least 1")
        self.reset()

    def reset(self) -> None:
        self._slot_of: Dict[int, int] = {}
        self._track_in: List[Optional[int]] = [None] * self.n_slots

    @property
    def assignments(self) -> Dict[int, int]:
        return dict(self._slot_of)

    def occupant(self, slot: int) -> Optional[int]:
        return self._track_in[slot]

    def update(self, tracks: Sequence[Track], risks: Sequence[float]) -> Dict[int, int]:
        """Assign slots for this step; returns {track_id: slot}.

        Held slots are kept, free slots go to the targets with the highest risk, and a new target
        replaces the weakest one only if its risk is higher.
        """
        live = {t.id for t in tracks}

        # Release slots whose track is gone.
        for tid in [tid for tid in self._slot_of if tid not in live]:
            self._track_in[self._slot_of.pop(tid)] = None

        risk_of = {t.id: float(r) for t, r in zip(tracks, risks)}
        unassigned = sorted((t for t in tracks if t.id not in self._slot_of),
                            key=lambda t: risk_of[t.id], reverse=True)

        for track in unassigned:
            if None in self._track_in:
                slot = self._track_in.index(None)
            else:
                # Contest the weakest occupant, and take the slot only if this
                # target is genuinely riskier.
                weakest = min(self._slot_of, key=lambda tid: risk_of.get(tid, 0.0))
                if risk_of[track.id] <= risk_of.get(weakest, 0.0):
                    continue
                slot = self._slot_of.pop(weakest)
                self._track_in[slot] = None

            self._slot_of[track.id] = slot
            self._track_in[slot] = track.id

        return dict(self._slot_of)


# --- Assembly --------------------------------------------------------------------------------
class ObservationBuilder:
    """Builds the observation from the encounter context of each target.

    The builder owns the `ContextManager`, and the reward reads the same contexts, so both always
    see the same encounter.  Without a map (some unit tests) both turns count as possible.
    """

    def __init__(self, n_slots: int = cfg.N_MAX_TARGETS) -> None:
        self.slots = SlotManager(n_slots)
        self.contexts = ContextManager()
        self.n_slots = int(n_slots)
        self._last: Dict[int, EncounterContext] = {}

    def reset(self) -> None:
        self.slots.reset()
        self.contexts.reset()
        self._last = {}

    @property
    def encounters(self):
        """The hysteretic classifier, for callers that held a reference to it."""
        return self.contexts.classifier

    @property
    def encounter_contexts(self) -> Dict[int, EncounterContext]:
        """`{track_id: EncounterContext}` of the last `build`; the reward's view of the targets."""
        return self._last

    @property
    def encounter_classes(self) -> Dict[int, str]:
        """`{track_id: class}` as of the last `build`."""
        return {track_id: ctx.cls for track_id, ctx in self._last.items()}

    @property
    def crossing_sides(self) -> Dict[int, str]:
        """`{track_id: "port" | "starboard" | "none"}` of the last `build`; not observed."""
        return {track_id: ctx.crossing_side for track_id, ctx in self._last.items()}

    def build(self, *, sector_closeness, boundary_scan, u: float, v: float,
              yaw_rate_degps: float, cross_track_error: float,
              course_error_deg: float, lookahead_course_error_deg: float,
              tracks: Sequence[Track] = (), p_os=(0.0, 0.0), v_os=(0.0, 0.0),
              heading_os_deg: float = 0.0,
              r_path: float = 0.0, path=None, boundary_polygon=None,
              s_along=None, true_targets: Sequence = (),
              open_water: bool = False, previous_action=(0.0, 0.0),
              cross_track_scale: Optional[float] = None, static_points=None,
              advance_clock: bool = True) -> Dict[str, np.ndarray]:
        """Assemble one observation, building this step's contexts as it goes."""
        contexts = self.contexts.update(
            tracks=tracks, p_os=p_os, v_os=v_os, heading_os_deg=heading_os_deg,
            u_os=float(u), r_path=float(r_path), path=path,
            boundary_polygon=boundary_polygon, s_along=s_along,
            cross_track=float(cross_track_error), true_targets=true_targets,
            open_water=open_water, advance_clock=advance_clock,
            static_points=static_points,
        )
        self._last = contexts

        assignment = self.slots.update(
            tracks, [contexts[t.id].cri for t in tracks])

        slot_block = np.zeros((self.n_slots, cfg.TARGET_FEATURES), dtype=np.float32)
        context_block = np.zeros((self.n_slots, CONTEXT_FEATURES), dtype=np.float32)
        for track_id, slot in assignment.items():
            slot_block[slot] = slot_features(contexts[track_id])
            context_block[slot] = context_features(
                contexts[track_id], heading_os_deg, u, self.contexts.step_index)

        span = (max(cfg.MAP_WIDTH, cfg.MAP_HEIGHT) if cross_track_scale is None
                else max(float(cross_track_scale), 1e-9))
        previous = np.asarray(previous_action, dtype=np.float32)
        if previous.shape != (PREVIOUS_ACTION_FEATURES,) or not np.all(np.isfinite(previous)):
            raise ValueError("previous_action must contain two finite executed action values")
        return {
            "lidar": np.asarray(sector_closeness, dtype=np.float32),
            "boundary": np.asarray(boundary_scan, dtype=np.float32),
            "ego": np.array([
                np.clip(u / cfg.SPEED_SCALE, -1.0, 1.0),
                np.clip(v / cfg.SPEED_SCALE, -1.0, 1.0),
                np.clip(yaw_rate_degps / 180.0, -1.0, 1.0),
            ], dtype=np.float32),
            "path": np.array([
                np.clip(cross_track_error / span, -1.0, 1.0),
                np.clip(course_error_deg / 180.0, -1.0, 1.0),
                np.clip(lookahead_course_error_deg / 180.0, -1.0, 1.0),
            ], dtype=np.float32),
            "target": slot_block.reshape(-1).astype(np.float32),
            "context": np.concatenate((context_block.reshape(-1),
                                       np.clip(previous, -1.0, 1.0))).astype(np.float32),
        }


def split_target(target) -> tuple:
    """Split the `target` branch into (slot features, presence bits)."""
    arr = np.asarray(target, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] % cfg.TARGET_FEATURES:
        raise ValueError("target width must be a multiple of TARGET_FEATURES")
    n_slots = arr.shape[-1] // cfg.TARGET_FEATURES
    slots = arr.reshape(*arr.shape[:-1], n_slots, cfg.TARGET_FEATURES)
    return slots, slots[..., PRESENCE_INDEX]
