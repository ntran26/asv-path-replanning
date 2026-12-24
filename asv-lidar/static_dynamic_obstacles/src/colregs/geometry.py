"""Geometry of an encounter: the CPA and the room to turn.

    Dy_req = max(0, d_req - DCPA)          lateral distance still needed
    r_side = d_bnd_side - B/2 - c_wall     usable room on that side
    A_side = r_side >= Dy_req              the turn to that side is possible

All functions are pure; the hysteresis on the room is in `context.py`.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

import boundary_raycast as br
import constants as cfg
import cpa_cri as cc

# Stations sampled along the projected passage when taking the minimum channel
# width between here and the CPA.  Nine is enough to catch a pinch in a channel
# whose width varies on the scale of a ship length; it costs nine raycasts.
_ROOM_SAMPLES = 9


def d_req(d_abeam: float = None) -> float:
    """Required distance between the centres of two vessels abeam [m]: `2 * d_abeam`."""
    d = cfg.DOMAIN_LATERAL if d_abeam is None else float(d_abeam)
    return 2.0 * d


def body_offset(p_from, heading_deg: float, p_to) -> Tuple[float, float]:
    """`p_to` in the body frame of a vessel at `p_from`, as (ahead, to starboard)."""
    a = math.radians(float(heading_deg))
    dx = float(p_to[0]) - float(p_from[0])
    dy = float(p_to[1]) - float(p_from[1])
    ahead = dx * math.sin(a) + dy * math.cos(a)
    starboard = dx * math.cos(a) - dy * math.sin(a)
    return ahead, starboard


def cpa_products(p_os, v_os, heading_os_deg: float,
                 p_ts, v_ts, heading_ts_deg: float) -> dict:
    """DCPA, TCPA and two quantities at the predicted CPA.

    `y_rel_cpa`: lateral position of the target in the own ship's frame, positive to starboard.
    `beta_cpa`: bearing of the own ship from the target; near zero means crossing its bow.
    """
    dcpa, tcpa = cc.cpa(p_os, v_os, p_ts, v_ts)

    p_os = np.asarray(p_os, dtype=np.float64)
    p_ts = np.asarray(p_ts, dtype=np.float64)
    os_at = p_os + np.asarray(v_os, dtype=np.float64) * tcpa
    ts_at = p_ts + np.asarray(v_ts, dtype=np.float64) * tcpa

    _, y_rel_cpa = body_offset(os_at, heading_os_deg, ts_at)
    beta_cpa = cc.relative_bearing_deg(ts_at, heading_ts_deg, os_at)

    return {
        "dcpa": float(dcpa),
        "tcpa": float(tcpa),
        "y_rel_cpa": float(y_rel_cpa),
        "beta_cpa": float(beta_cpa),
        "alpha": cc.relative_bearing_deg(p_os, heading_os_deg, p_ts),
        "ct": cc.heading_intersection_deg(heading_os_deg, heading_ts_deg),
        "range": float(np.linalg.norm(p_ts - p_os)),
    }


def sigma_bow(beta_cpa_deg: float, beta_bow_deg: float = cfg.BETA_BOW_DEG) -> float:
    """Severity of crossing ahead: 1 dead ahead of the target, falling to 0 at the bow arc.

        clip((cos beta_CPA - cos beta_bow) / (1 - cos beta_bow), 0, 1)
    """
    cos_bow = math.cos(math.radians(float(beta_bow_deg)))
    denom = 1.0 - cos_bow
    if denom < 1e-9:
        return 0.0
    value = (math.cos(math.radians(float(beta_cpa_deg))) - cos_bow) / denom
    return float(np.clip(value, 0.0, 1.0))


# --- Channel room, and the admissibility predicate -------------------------------------------
def channel_room(path, polygon, s_from: float, s_to: float, cross_track: float,
                 *, samples: int = _ROOM_SAMPLES) -> Tuple[float, float]:
    """Distance to the channel limits abeam, `(starboard, port)` [m], from the map.

    The minimum over the stretch from now to the CPA, so that a turn that fits only at its start
    does not count.  The present cross-track offset is kept along the stretch.
    """
    lo, hi = (float(s_from), float(s_to)) if s_to >= s_from else (float(s_to), float(s_from))
    lo = float(np.clip(lo, 0.0, path.length))
    hi = float(np.clip(hi, 0.0, path.length))

    d_stbd, d_port = float("inf"), float("inf")
    for s in np.linspace(lo, hi, max(2, int(samples))):
        frac = s / path.length if path.length > 1e-9 else 0.0
        point, tangent, left = path.frame_at_frac(frac)
        # `left_normal` is to port, so the starboard normal is its negation.
        px = float(point[0]) + float(cross_track) * -float(left[0])
        py = float(point[1]) + float(cross_track) * -float(left[1])
        course = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
        d_stbd = min(d_stbd, float(br.raycast_polygon((px, py), course + 90.0, polygon,
                                                      cfg.BOUNDARY_MAX_RANGE)))
        d_port = min(d_port, float(br.raycast_polygon((px, py), course - 90.0, polygon,
                                                      cfg.BOUNDARY_MAX_RANGE)))
    return d_stbd, d_port


def obstacle_room(path, points, s_from: float, s_to: float, cross_track: float,
                  *, pad: float = None) -> Tuple[float, float]:
    """Distance to static obstacles on each side, `(starboard, port)` [m]; inf where clear.

    `points` are static LiDAR returns in the world frame.  Each is placed on the path (arc length
    and lateral offset); those between `s_from` and `s_to`, extended by half a hull length, limit
    the room on their side, measured from the own ship's lateral position `cross_track`.
    """
    if points is None or len(points) == 0:
        return float("inf"), float("inf")
    pts = np.asarray(points, dtype=np.float64)
    ref = np.asarray(path.points, dtype=np.float64)
    idx = np.argmin(((pts[:, None, :] - ref[None, :, :]) ** 2).sum(axis=-1), axis=1)
    lo, hi = (float(s_from), float(s_to)) if s_to >= s_from else (float(s_to), float(s_from))
    pad = 0.5 * float(cfg.VESSEL_LENGTH) if pad is None else float(pad)
    s_q = np.asarray(path.s, dtype=np.float64)[idx]
    keep = (s_q >= lo - pad) & (s_q <= hi + pad)
    if not np.any(keep):
        return float("inf"), float("inf")
    pts, idx = pts[keep], idx[keep]
    next_idx = np.clip(idx + 1, 0, len(ref) - 1)
    prev_idx = np.clip(idx - 1, 0, len(ref) - 1)
    tan = ref[next_idx] - ref[prev_idx]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    off = pts - ref[idx]
    lateral = -(tan[:, 0] * off[:, 1] - tan[:, 1] * off[:, 0])     # positive to starboard
    d = lateral - float(cross_track)
    stbd = d[d > 0.0]
    port = -d[d < 0.0]
    return (float(stbd.min()) if stbd.size else float("inf"),
            float(port.min()) if port.size else float("inf"))


def usable_room(d_bnd: float, *, c_wall: float = None, breadth: float = None) -> float:
    """Room usable for an alteration: the beam-on distance less hull and margin."""
    c_wall = cfg.HEAD_ON_WALL_CLEARANCE if c_wall is None else float(c_wall)
    b = cfg.BREADTH if breadth is None else float(breadth)
    return float(d_bnd) - 0.5 * b - c_wall


def lateral_deficit(dcpa: float, d_required: float = None) -> float:
    """`max(0, d_req - DCPA)`: lateral distance still needed; 0 if the pass is already clear."""
    d_required = d_req() if d_required is None else float(d_required)
    return max(0.0, d_required - float(dcpa))
