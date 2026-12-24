"""Closest approach of a target to an own ship that slows down or stops now.

The vessel keeps moving while it brakes, so the distance is taken along its braking path and then
at the place where it lies stopped.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import numpy as np

import constants as cfg
import emergency_stop as estop
from ship import ShipModel


# "latch": full astern, as in an emergency stop.  "coast": the slowest the policy can command.
_MODES = ("latch", "coast")


@lru_cache(maxsize=1024)
def _profile(u0_cmps: int, mode: str = "latch") -> Tuple[np.ndarray, np.ndarray]:
    if mode not in _MODES:
        raise ValueError(f"unknown stopping mode {mode!r}")
    dt = float(cfg.STOP_TEST_DT_S)
    model = ShipModel()
    model._s[0, 0] = u0_cmps / 100.0
    if mode == "latch":
        rpm, cap = estop.s2_to_rpm(estop.S2_FULL_ASTERN), float(cfg.ESTOP_MAX_BRAKE_S)
    else:
        rpm, cap = float(cfg.POLICY_SLOWDOWN_RPM), float(cfg.SLOWDOWN_TEST_MAX_S)
    t, s = [0.0], [0.0]
    travelled = 0.0
    while model.u > float(cfg.ESTOP_STOP_SPEED) and t[-1] < cap:
        dx, dy, _, _ = model.update(rpm, 0.0, dt)
        travelled += math.hypot(dx, dy)
        t.append(t[-1] + dt)
        s.append(travelled)
    return np.asarray(t), np.asarray(s)


def braking_profile(u0: float, mode: str = "latch") -> Tuple[np.ndarray, np.ndarray]:
    """(time [s], distance along the heading [m]) from surge `u0` until the vessel has stopped.

    Nominal hull, cached per cm/s; a single point if it is already below the stop speed.
    """
    return _profile(int(round(max(float(u0), 0.0) * 100.0)), mode)


def _cpa_from(r0: np.ndarray, v: np.ndarray) -> float:
    speed_sq = float(v @ v)
    if speed_sq <= 1e-12:
        return float(np.linalg.norm(r0))
    t = max(0.0, -float(r0 @ v) / speed_sq)
    return float(np.linalg.norm(r0 + v * t))


def dcpa_over_stop(rng: float, alpha_deg: float, ct_deg: float, speed_ts: float, u_own: float,
                   mode: str = "latch") -> float:
    """Smallest centre distance to a target while the own ship stops and afterwards [m].

    Own-ship frame, heading +y.  The target starts at range `rng` and relative bearing `alpha_deg`,
    and runs at `speed_ts` on the relative course `ct_deg`.
    """
    rng = float(rng)
    if not np.isfinite(rng):
        return rng
    a, c = math.radians(float(alpha_deg)), math.radians(float(ct_deg))
    r0 = rng * np.array([math.sin(a), math.cos(a)])
    v = float(speed_ts) * np.array([math.sin(c), math.cos(c)])
    t, s = braking_profile(u_own, mode)
    if len(t) == 1:
        return _cpa_from(r0, v)
    rel = r0[None, :] + t[:, None] * v[None, :] - np.column_stack([np.zeros_like(s), s])
    during = float(np.min(np.linalg.norm(rel, axis=1)))
    after = _cpa_from(rel[-1], v)
    return min(during, after)
