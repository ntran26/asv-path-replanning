"""The nominal encounter: both tracks with the own ship keeping to its path at cruise."""
from __future__ import annotations

import copy
import math

import numpy as np

import constants as cfg
import targets as tgt


def nominal_encounter(env) -> dict:
    """Both tracks with the own ship on its path at `U_NOM`; call after `env.reset(...)`."""
    pts = np.asarray(env.path.points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_cum = np.r_[0.0, np.cumsum(seg)]
    length = float(s_cum[-1])
    horizon = min(length / cfg.U_NOM, cfg.MAX_EPISODE_STEPS * cfg.UPDATE_RATE)
    dt = cfg.PHYSICS_DT
    n = int(round(horizon / dt))
    target = copy.deepcopy(env.targets[0]) if env.targets else None
    own, track = [], []
    for k in range(n + 1):
        s = min(cfg.U_NOM * k * dt, length)
        x, y = np.interp(s, s_cum, pts[:, 0]), np.interp(s, s_cum, pts[:, 1])
        j = min(int(np.searchsorted(s_cum, s, side="right")) - 1, len(seg) - 1)
        tangent = (pts[j + 1] - pts[j]) / max(seg[j], 1e-9)
        heading = math.degrees(math.atan2(tangent[0], tangent[1])) % 360.0
        own.append((x, y, heading))
        if target is not None:
            track.append((target.x, target.y, target.heading))
            if k < n:
                state = {"x": x, "y": y, "velocity": cfg.U_NOM * tangent, "heading": heading}
                target.step(dt, own=state)
                tgt.clamp_to_corridor(target, env._confine_geom or env.channel,
                                      env._confine_poly or env.boundary_polygon)
    own, track = np.array(own), np.array(track)
    out = {"own": own, "target": track, "dt": dt, "cpa_k": None, "cpa_range": float("nan"),
           "turned_deg": 0.0}
    if len(track):
        rng = np.hypot(track[:, 0] - own[:, 0], track[:, 1] - own[:, 1])
        k = int(np.argmin(rng))
        out.update(cpa_k=k, cpa_range=float(rng[k]), cpa_t=k * dt,
                   turned_deg=float(np.max(np.abs((track[:, 2] - track[0, 2] + 180.0) % 360.0 - 180.0))))
    return out
