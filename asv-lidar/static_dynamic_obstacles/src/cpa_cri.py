"""Closest point of approach, ship domain and collision risk index.

The structure follows Waltz and Okhrin (2023, Neural Networks 165:634-653, Section 3.3); the
constants are set for this vessel in `constants.py`.

The CPA assumes that both vessels hold course and speed.  On nearly parallel courses, common in
narrow water, it can lie far ahead or behind although a small turn would make the situation
urgent.  The distance term of the risk covers this case.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

import constants as cfg


# --- CPA geometry ----------------------------------------------------------------------------
def cpa(p_os, v_os, p_ts, v_ts) -> Tuple[float, float]:
    """Distance [m] and time [s] of the closest point of approach.

        p = p_TS - p_OS,  v = v_TS - v_OS
        TCPA = -(p . v) / |v|^2
        DCPA = |p + v * TCPA|

    A negative TCPA means that the CPA has passed.  Without relative motion TCPA is 0.
    """
    p = np.asarray(p_ts, dtype=np.float64) - np.asarray(p_os, dtype=np.float64)
    v = np.asarray(v_ts, dtype=np.float64) - np.asarray(v_os, dtype=np.float64)

    v_sq = float(v @ v)
    if v_sq < 1e-12:
        return float(np.linalg.norm(p)), 0.0

    tcpa = float(-(p @ v) / v_sq)
    dcpa = float(np.linalg.norm(p + v * tcpa))
    return dcpa, tcpa


def relative_bearing_deg(p_os, heading_os_deg: float, p_ts) -> float:
    """Bearing of the target relative to the own heading, in [0, 360); 90 is to starboard."""
    d = np.asarray(p_ts, dtype=np.float64) - np.asarray(p_os, dtype=np.float64)
    absolute = math.degrees(math.atan2(float(d[0]), float(d[1])))
    return (absolute - float(heading_os_deg)) % 360.0


def heading_intersection_deg(heading_os_deg: float, heading_ts_deg: float) -> float:
    """Angle between the headings, in [0, 360); 180 means reciprocal courses."""
    return (float(heading_ts_deg) - float(heading_os_deg)) % 360.0


# --- Ship domain -----------------------------------------------------------------------------
def domain_scale(bearing_deg: float, *, fore: float = cfg.DOMAIN_FORE,
                 aft: float = cfg.DOMAIN_AFT,
                 lateral: float = cfg.DOMAIN_LATERAL) -> float:
    """Radius of the ship domain at a relative bearing.

    Half an ellipse ahead and half an ellipse astern, with a common lateral axis (after Chun et
    al., with smaller radii so that it fits the basin).
    """
    a = math.radians(float(bearing_deg))
    # Body frame: +y is ahead, +x is starboard.
    ahead = math.cos(a)
    abeam = math.sin(a)
    longitudinal = fore if ahead >= 0.0 else aft
    denom = (ahead / longitudinal) ** 2 + (abeam / lateral) ** 2
    return float(1.0 / math.sqrt(denom)) if denom > 1e-12 else float(lateral)


def distance_to_domain(p_os, heading_os_deg: float, p_ts) -> float:
    """Distance from the edge of the ship domain to the target; 0 inside it."""
    d = float(np.linalg.norm(np.asarray(p_ts, dtype=np.float64)
                             - np.asarray(p_os, dtype=np.float64)))
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    return max(0.0, d - domain_scale(bearing))


def inside_domain(p_os, heading_os_deg: float, p_ts) -> bool:
    return distance_to_domain(p_os, heading_os_deg, p_ts) <= 0.0


# --- Collision Risk Index --------------------------------------------------------------------
def bow_crossing_factor(p_os, p_ts, heading_ts_deg: float, *,
                        gain: float = cfg.CRI_BOW_CROSSING_GAIN,
                        half_deg: float = cfg.CRI_BOW_CROSSING_HALF_DEG) -> float:
    """Higher risk when the own ship lies across the target's bow."""
    bearing_os_from_ts = relative_bearing_deg(p_ts, heading_ts_deg, p_os)
    off_bow = abs((bearing_os_from_ts + 180.0) % 360.0 - 180.0)
    if off_bow >= float(half_deg):
        return 1.0
    # Linear taper from `gain` dead ahead to 1.0 at the edge of the arc.
    return float(1.0 + (float(gain) - 1.0) * (1.0 - off_bow / float(half_deg)))


def cri(p_os, v_os, heading_os_deg: float, p_ts, v_ts, heading_ts_deg: float) -> float:
    """Collision risk index in [0, 1].

    1 inside the ship domain, otherwise the larger of the CPA term and the distance term.  The CPA
    term decays with DCPA and |TCPA|, faster once the CPA has passed.
    """
    if inside_domain(p_os, heading_os_deg, p_ts):
        return 1.0

    dcpa, tcpa = cpa(p_os, v_os, p_ts, v_ts)
    # DCPA is measured to the domain boundary, not to the hull.
    bearing = relative_bearing_deg(p_os, heading_os_deg, p_ts)
    dcpa_eff = max(0.0, dcpa - domain_scale(bearing))

    tcpa_scale = cfg.CRI_TCPA_SCALE_BEFORE if tcpa >= 0.0 else cfg.CRI_TCPA_SCALE_AFTER
    cr_cpa = math.exp(-dcpa_eff / cfg.CRI_DCPA_SCALE) * math.exp(-abs(tcpa) / tcpa_scale)
    cr_cpa *= bow_crossing_factor(p_os, p_ts, heading_ts_deg)

    distance = distance_to_domain(p_os, heading_os_deg, p_ts)
    cr_ed = math.exp(-distance / cfg.CRI_ED_SCALE)

    return float(min(1.0, max(cr_cpa, cr_ed)))
