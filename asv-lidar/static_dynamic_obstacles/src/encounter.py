"""COLREGs encounter classification, used by both the observation and the reward.

| Class           | Rule         | Own ship                                   |
|-----------------|--------------|--------------------------------------------|
| none            | -            | follows the path                           |
| head_on         | 14           | turns to starboard, if there is room       |
| crossing        | 15, 16, 9(b) | gives way, whichever side the target is on |
| overtaking      | 13, 16, 9(e) | keeps clear of the overtaken vessel        |
| being_overtaken | 13, 17(a)(i) | holds course and speed                     |

The thresholds follow Table 1 of Waltz and Okhrin (2023), after Xu et al. (2020), with three
changes: both crossing sides form one class (Rule 9(b)), the head-on band is wider, and "being
overtaken" is added.

`alpha` is the bearing from own ship to target relative to the own heading, in [0, 360): 0 ahead,
90 to starboard.  `ct` is the angle between the headings: 0 same course, 180 reciprocal.
"""

from __future__ import annotations

from typing import Dict, Optional

import constants as cfg
from cpa_cri import heading_intersection_deg, relative_bearing_deg

# Public class names, in the frozen one-hot order used by the observation.
CLASSES = cfg.ENCOUNTER_CLASSES
NONE, HEAD_ON, CROSSING, OVERTAKING, BEING_OVERTAKEN = CLASSES
CLASS_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Geometric sub-distinction, retained for 02 but NOT part of the one-hot.
SIDE_NONE = "none"
SIDE_STARBOARD = "starboard"
SIDE_PORT = "port"


# --- Angle helpers ---------------------------------------------------------------------------
def _wrap360(angle: float) -> float:
    return float(angle) % 360.0


def _in_arc(angle: float, lo: float, hi: float, widen: float = 0.0) -> bool:
    """Is `angle` inside the arc from lo clockwise to hi, grown by `widen` at both ends?"""
    lo = _wrap360(lo - widen)
    hi = _wrap360(hi + widen)
    a = _wrap360(angle)
    if lo <= hi:
        return lo <= a <= hi
    return a >= lo or a <= hi          # the arc crosses 0


# --- The pure classifier ---------------------------------------------------------------------
def classify(p_os, heading_os_deg: float, speed_os: float,
             p_ts, heading_ts_deg: float, speed_ts: float,
             *, widen: float = 0.0, sticky: Optional[str] = None) -> str:
    """Classify one encounter from its geometry; no state.

    `EncounterClassifier` passes the class it holds as `sticky`, whose angular bands are then
    widened by `widen` degrees.
    """
    alpha = relative_bearing_deg(p_os, heading_os_deg, p_ts)          # OS -> TS
    beta = relative_bearing_deg(p_ts, heading_ts_deg, p_os)           # TS -> OS
    ct = heading_intersection_deg(heading_os_deg, heading_ts_deg)

    def w(name: str) -> float:
        return float(widen) if sticky == name else 0.0

    stern_lo = cfg.BEING_OVERTAKEN_BEARING_MIN_DEG                    # 112.5
    stern_hi = cfg.BEING_OVERTAKEN_BEARING_MAX_DEG                    # 247.5
    ct_half = cfg.OVERTAKING_CT_HALF_DEG                              # 67.5
    margin = cfg.BEING_OVERTAKEN_SPEED_MARGIN
    bearing_half = cfg.HEAD_ON_BEARING_HALF_DEG
    ct_head_half = cfg.HEAD_ON_CT_HALF_DEG

    # --- Rule 13 first -----------------------------------------------------------------------
    # Overtaking (Rule 13) comes first: it overrides the crossing rules.
    near_parallel = _in_arc(ct, 360.0 - ct_half, ct_half,
                            w(OVERTAKING) or w(BEING_OVERTAKEN))

    if near_parallel:
        # OS overtaking TS: the OS lies in the TS's stern arc, and is faster.
        if _in_arc(beta, stern_lo, stern_hi, w(OVERTAKING)) and speed_os > speed_ts + margin:
            return OVERTAKING
        # OS being overtaken: the TS lies in the OS's stern arc, and is faster.
        # This is the class the source table has no room for.
        if _in_arc(alpha, stern_lo, stern_hi, w(BEING_OVERTAKEN)) and speed_ts > speed_os + margin:
            return BEING_OVERTAKEN

    # --- Rule 14, head-on --------------------------------------------------------------------
    if (_in_arc(alpha, 360.0 - bearing_half, bearing_half, w(HEAD_ON))
            and _in_arc(ct, 180.0 - ct_head_half, 180.0 + ct_head_half, w(HEAD_ON))):
        return HEAD_ON

    # --- Rule 15 crossing, collapsed under Rule 9(b) -----------------------------------------
    # Both approach sides return the same class.  The own ship gives way either
    # way, so the observation does not need to distinguish them; 02 gets the
    # side from `crossing_side` when the passing-side term needs it.
    if _crossing_starboard(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING
    if _crossing_port(alpha, ct, bearing_half, ct_head_half, w(CROSSING)):
        return CROSSING

    return NONE


def _crossing_starboard(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the starboard bow, crossing right to left."""
    return (_in_arc(alpha, bearing_half, cfg.CROSSING_STBD_MAX_DEG, widen)
            and _in_arc(ct, 180.0 + ct_head_half, 292.5, widen))


def _crossing_port(alpha, ct, bearing_half, ct_head_half, widen) -> bool:
    """Target on the port bow, crossing left to right."""
    return (_in_arc(alpha, cfg.CROSSING_PORT_MIN_DEG, 360.0 - bearing_half, widen)
            and _in_arc(ct, cfg.OVERTAKING_CT_HALF_DEG, 180.0 - ct_head_half, widen))


def crossing_side(p_os, heading_os_deg: float, p_ts, heading_ts_deg: float) -> str:
    """Side the target crosses from: "starboard", "port" or "none"."""
    alpha = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    ct = heading_intersection_deg(heading_os_deg, heading_ts_deg)
    bearing_half = cfg.HEAD_ON_BEARING_HALF_DEG
    ct_head_half = cfg.HEAD_ON_CT_HALF_DEG

    if _crossing_starboard(alpha, ct, bearing_half, ct_head_half, 0.0):
        return SIDE_STARBOARD
    if _crossing_port(alpha, ct, bearing_half, ct_head_half, 0.0):
        return SIDE_PORT
    return SIDE_NONE


def one_hot(name: str):
    """Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order."""
    import numpy as np
    vec = np.zeros(cfg.N_ENCOUNTER_CLASSES, dtype=np.float32)
    vec[CLASS_INDEX[name]] = 1.0
    return vec


# --- The hysteresis wrapper ------------------------------------------------------------------
class EncounterClassifier:
    """Holds the class of each track until another one has persisted.

    The bands of the held class are widened by `ENCOUNTER_BEARING_HYSTERESIS_DEG`, and a new class
    must last `ENCOUNTER_HOLD_STEPS` updates before it is adopted.
    """

    def __init__(self, *, hold_steps: int = cfg.ENCOUNTER_HOLD_STEPS,
                 widen_deg: float = cfg.ENCOUNTER_BEARING_HYSTERESIS_DEG) -> None:
        self.hold_steps = int(hold_steps)
        self.widen_deg = float(widen_deg)
        self._held: Dict[int, str] = {}
        self._pending: Dict[int, str] = {}
        self._pending_count: Dict[int, int] = {}
        self._first_seen: Dict[int, int] = {}
        self._steps = 0

    def reset(self) -> None:
        self._held.clear()
        self._pending.clear()
        self._pending_count.clear()
        self._first_seen.clear()
        self._steps = 0

    def forget(self, track_id: int) -> None:
        """Drop a lost track's history."""
        self._held.pop(track_id, None)
        self._pending.pop(track_id, None)
        self._pending_count.pop(track_id, None)
        self._first_seen.pop(track_id, None)

    def held(self, track_id: int) -> str:
        return self._held.get(track_id, NONE)

    def classification_latency(self, track_id: int) -> Optional[int]:
        """Steps between the first sight of a target and its first class other than `none`."""
        return self._first_seen.get(track_id)

    def update(self, track_id: int, p_os, heading_os_deg: float, speed_os: float,
               p_ts, heading_ts_deg: float, speed_ts: float) -> str:
        """Classify with hysteresis and return the class now in force."""
        self._steps += 1
        current = self._held.get(track_id)
        observed = classify(p_os, heading_os_deg, speed_os,
                            p_ts, heading_ts_deg, speed_ts,
                            widen=self.widen_deg if current else 0.0,
                            sticky=current)

        if current is None:
            self._held[track_id] = observed
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            if observed != NONE:
                self._first_seen.setdefault(track_id, 0)
            return observed

        if observed == current:
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            return current

        if self._pending.get(track_id) == observed:
            self._pending_count[track_id] += 1
        else:
            self._pending[track_id] = observed
            self._pending_count[track_id] = 1

        if self._pending_count[track_id] >= self.hold_steps:
            self._held[track_id] = observed
            self._pending.pop(track_id, None)
            self._pending_count.pop(track_id, None)
            if observed != NONE:
                self._first_seen.setdefault(track_id, self._steps)
            return observed

        return current
