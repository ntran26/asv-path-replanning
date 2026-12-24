"""Boundary branch: distances to the edge of the navigable water, cast on the map.

The LiDAR stands above the pool's edge and sees what lies beyond it, but not the edge itself.  The
boundary therefore comes from the map, cast from the *estimated* pose (`PoseNoise` adds the
localisation error in training), and `gate_beams` removes the returns from beyond the edge.  The
same code runs in simulation and on the vessel.

Collisions with the boundary are tested on the true geometry, not on this scan.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

import constants as cfg
from lidar_pooling import closeness_from_ranges

Point = Tuple[float, float]
Polygon = Sequence[Point]


# --- Pose noise ------------------------------------------------------------------------------
class PoseNoise:
    """Localisation error of the boundary scan: jitter per step and an optional slow drift."""

    def __init__(self, rng: Optional[np.random.Generator] = None, *,
                 sigma_xy: float = cfg.BOUNDARY_POSE_NOISE_XY,
                 sigma_heading_deg: float = cfg.BOUNDARY_POSE_NOISE_HEADING_DEG,
                 walk: float = cfg.BOUNDARY_POSE_NOISE_WALK) -> None:
        self.rng = rng if rng is not None else np.random.default_rng()
        self.sigma_xy = float(sigma_xy)
        self.sigma_heading_deg = float(sigma_heading_deg)
        self.walk = float(walk)
        self.reset()

    @property
    def enabled(self) -> bool:
        return self.sigma_xy > 0.0 or self.sigma_heading_deg > 0.0 or self.walk > 0.0

    def reset(self) -> None:
        self._drift = np.zeros(2, dtype=np.float64)

    def perturb(self, x: float, y: float, heading_deg: float) -> Tuple[float, float, float]:
        """Return the pose the estimator would have reported."""
        if not self.enabled:
            return float(x), float(y), float(heading_deg)

        if self.walk > 0.0:
            self._drift += self.rng.normal(0.0, self.walk, size=2)
        jitter = self.rng.normal(0.0, self.sigma_xy, size=2) if self.sigma_xy > 0.0 else 0.0
        dh = self.rng.normal(0.0, self.sigma_heading_deg) if self.sigma_heading_deg > 0.0 else 0.0

        return (
            float(x + self._drift[0] + (jitter[0] if self.sigma_xy > 0.0 else 0.0)),
            float(y + self._drift[1] + (jitter[1] if self.sigma_xy > 0.0 else 0.0)),
            float(heading_deg + dh),
        )


# --- Geometry --------------------------------------------------------------------------------
def _segments(polygon: Polygon, closed: bool = True):
    n = len(polygon)
    last = n if closed else n - 1
    for i in range(last):
        yield polygon[i], polygon[(i + 1) % n]


def raycast_polygon(origin: Point, bearing_deg: float, polygon: Polygon,
                    max_range: float = cfg.BOUNDARY_MAX_RANGE) -> float:
    """Distance from `origin` along a compass bearing to the polygon, or `max_range`."""
    ox, oy = float(origin[0]), float(origin[1])
    a = np.radians(float(bearing_deg))
    dx, dy = np.sin(a), np.cos(a)

    best = float(max_range)
    for (x0, y0), (x1, y1) in _segments(polygon):
        ex, ey = x1 - x0, y1 - y0
        denom = dx * ey - dy * ex
        if abs(denom) < 1e-12:
            continue                                   # parallel
        wx, wy = x0 - ox, y0 - oy
        t = (wx * ey - wy * ex) / denom                 # along the ray
        s = (wx * dy - wy * dx) / denom                 # along the edge
        if 0.0 <= t < best and 0.0 <= s <= 1.0:
            best = float(t)
    return best


def boundary_scan(x: float, y: float, heading_deg: float, polygon: Polygon, *,
                  bearings_deg: Sequence[float] = cfg.BOUNDARY_BEARINGS_DEG,
                  max_range: float = cfg.BOUNDARY_MAX_RANGE,
                  pose_noise: Optional[PoseNoise] = None) -> np.ndarray:
    """The `boundary` branch: 7 rays, scaled to closeness like the LiDAR sectors."""
    if pose_noise is not None:
        x, y, heading_deg = pose_noise.perturb(x, y, heading_deg)

    ranges = np.array(
        [raycast_polygon((x, y), heading_deg + b, polygon, max_range) for b in bearings_deg],
        dtype=np.float32,
    )
    return closeness_from_ranges(ranges, max_range)


def boundary_ranges(x: float, y: float, heading_deg: float, polygon: Polygon, *,
                    bearings_deg: Sequence[float] = cfg.BOUNDARY_BEARINGS_DEG,
                    max_range: float = cfg.BOUNDARY_MAX_RANGE) -> np.ndarray:
    """Raw metric ranges, for tests, rendering and diagnostics."""
    return np.array(
        [raycast_polygon((x, y), heading_deg + b, polygon, max_range) for b in bearings_deg],
        dtype=np.float32,
    )


# --- Field-side gating -----------------------------------------------------------------------
def points_in_polygon(px, py, polygon: Polygon) -> np.ndarray:
    """Ray-crossing test for many points at once."""
    px = np.atleast_1d(np.asarray(px, dtype=np.float64))
    py = np.atleast_1d(np.asarray(py, dtype=np.float64))
    poly = np.asarray(polygon, dtype=np.float64)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)

    inside = np.zeros(px.shape, dtype=bool)
    for i in range(len(poly)):
        straddles = (y0[i] > py) != (y1[i] > py)
        dy = y1[i] - y0[i]
        x_cross = (x1[i] - x0[i]) * (py - y0[i]) / (dy if abs(dy) > 1e-300 else 1e-300) + x0[i]
        inside ^= straddles & (px < x_cross)
    return inside


def point_in_polygon(px: float, py: float, polygon: Polygon) -> bool:
    """Scalar convenience wrapper over `points_in_polygon`."""
    return bool(points_in_polygon(px, py, polygon)[0])


def gate_beams(ranges, bearings_deg, x: float, y: float, heading_deg: float,
               polygon: Polygon, *, margin: float = cfg.BOUNDARY_GATE_MARGIN,
               max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Remove returns that end more than `margin` outside the boundary polygon.

    A small margin removes obstacles near the edge, a large one lets clutter through; it is set
    from the localisation error.
    """
    r = np.asarray(ranges, dtype=np.float64).copy()
    b = np.asarray(bearings_deg, dtype=np.float64)
    a = np.radians(float(heading_deg) + b)
    ex = float(x) + r * np.sin(a)
    ey = float(y) + r * np.cos(a)

    # A beam at max range never hit anything, so it has nothing to gate.  Only
    # the beams that actually returned need testing, which is usually well
    # under half of them.
    hit = r < float(max_range) - 1e-6
    if not np.any(hit):
        return r

    keep = np.ones(r.shape, dtype=bool)
    px, py = ex[hit], ey[hit]
    inside = points_in_polygon(px, py, polygon)

    # Only points outside the polygon need a distance, the slow part of this function.
    if float(margin) > 0.0 and not np.all(inside):
        outside = ~inside
        near = points_boundary_distance(px[outside], py[outside], polygon) <= float(margin)
        inside[outside] = near
    keep[hit] = inside
    return np.where(keep, r, float(max_range))


def points_boundary_distance(px, py, polygon: Polygon) -> np.ndarray:
    """Shortest distance from each point to the polygon."""
    p = np.stack([np.atleast_1d(np.asarray(px, dtype=np.float64)),
                  np.atleast_1d(np.asarray(py, dtype=np.float64))], axis=-1)
    poly = np.asarray(polygon, dtype=np.float64)
    start = poly
    seg = np.roll(poly, -1, axis=0) - poly
    len_sq = np.einsum("ij,ij->i", seg, seg)

    offset = p[:, None, :] - start[None, :, :]                 # (N, M, 2)
    t = np.einsum("nmj,mj->nm", offset, seg) / np.where(len_sq < 1e-18, 1.0, len_sq)
    t = np.clip(t, 0.0, 1.0)
    closest = start[None, :, :] + t[..., None] * seg[None, :, :]
    return np.linalg.norm(p[:, None, :] - closest, axis=-1).min(axis=1)


def boundary_distance(px: float, py: float, polygon: Polygon) -> float:
    """Scalar convenience wrapper over `points_boundary_distance`."""
    return float(points_boundary_distance(px, py, polygon)[0])


def rectangle(width: float, height: float, x0: float = 0.0, y0: float = 0.0) -> Polygon:
    """The Paper 2 basin outline, as a boundary polygon."""
    return [(x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height)]
