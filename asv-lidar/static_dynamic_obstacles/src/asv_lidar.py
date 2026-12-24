"""Simulated RPLidar C1: 720 beams over 360 deg, cast against obstacles and target hulls.

Channel limits are invisible to it (see `boundary_raycast.py`).  Modelled properties of the real
sensor: nothing is returned from closer than 1 m, and optionally a masked arc astern and a random
loss of beams.  A missing return reads as the maximum range, as on the vessel.
"""

from __future__ import annotations

import numpy as np

import constants as cfg
import lidar_pooling as lp
from ship import HULL_MARGIN, LIDAR_OFFSET_M, VESSEL_WIDTH

# Safety-adjusted width used by Algorithm 1.  Matches the inflated collision
# hull, exactly as in Paper 2.
FEASIBILITY_SAFE_WIDTH = float(VESSEL_WIDTH + 2.0 * HULL_MARGIN)


class Lidar:
    """LiDAR with sector pooling.

    bearings          (720,) beam bearings in the body frame [deg]
    ranges            (720,) ranges [m]; `cfg.LIDAR_RANGE` = no return
    sector_ranges     (27,)  pooled ranges [m]
    sector_closeness  (27,)  pooled closeness in [0, 1], the `lidar` branch
    """

    def __init__(self, *, aft_mask_half_deg: float = cfg.LIDAR_AFT_MASK_HALF_DEG,
                 dropout_p: float = cfg.LIDAR_DROPOUT_P,
                 rng=None) -> None:
        self.bearings = lp.beam_bearings()
        self.sector_angles = lp.sector_centres()
        self.aft_mask_half_deg = float(aft_mask_half_deg)
        self.dropout_p = float(dropout_p)
        self.rng = rng if rng is not None else np.random.default_rng()
        # Beams inside the masked aft arc, precomputed: |bearing| >= 180 - half.
        self.aft_mask = (np.abs(self.bearings) >= 180.0 - self.aft_mask_half_deg
                         if self.aft_mask_half_deg > 0.0
                         else np.zeros_like(self.bearings, dtype=bool))
        self.pos = (0.0, 0.0)
        self.heading = 0.0
        self.reset()

    def reset(self) -> None:
        self.pos = (0.0, 0.0)
        self.heading = 0.0
        self.ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE, dtype=np.float64)
        self._pool()

    def _pool(self) -> None:
        self.sector_ranges, self.sector_closeness = lp.pool_to_sectors(
            self.ranges,
            self.bearings,
            safe_width_m=FEASIBILITY_SAFE_WIDTH,
        )

    def repool(self, ranges) -> None:
        """Take over the gated ranges and pool them again, so that walls do not reach the policy."""
        self.ranges = np.asarray(ranges, dtype=np.float64).copy()
        self._pool()

    def scan(self, pos, heading_deg: float, obstacles=None) -> np.ndarray:
        """Cast all beams from `pos` against `obstacles` (panels and target hulls), then pool."""
        self.heading = float(heading_deg)
        heading_rad = np.radians(self.heading)
        # The sensor is mounted forward of the vessel origin.
        origin_x = float(pos[0]) + LIDAR_OFFSET_M * np.sin(heading_rad)
        origin_y = float(pos[1]) + LIDAR_OFFSET_M * np.cos(heading_rad)
        self.pos = (origin_x, origin_y)

        beam_angles = np.radians(self.heading + self.bearings)
        beam_x = cfg.LIDAR_RANGE * np.sin(beam_angles)
        beam_y = cfg.LIDAR_RANGE * np.cos(beam_angles)
        ranges = np.full(cfg.LIDAR_BEAMS, cfg.LIDAR_RANGE, dtype=np.float64)

        for (ex0, ey0), (ex1, ey1) in _polygon_edges(obstacles):
            edge_x = ex1 - ex0
            edge_y = ey1 - ey0
            denom = beam_x * edge_y - beam_y * edge_x
            if not np.any(denom != 0.0):
                continue

            to_edge_x = ex0 - origin_x
            to_edge_y = ey0 - origin_y
            with np.errstate(divide="ignore", invalid="ignore"):
                # t runs along the beam, s along the edge; both in [0, 1] on a hit.
                t = (to_edge_x * edge_y - to_edge_y * edge_x) / denom
                s = (to_edge_x * beam_y - to_edge_y * beam_x) / denom

            hit = (denom != 0.0) & (t >= 0.0) & (t <= 1.0) & (s >= 0.0) & (s <= 1.0)
            if not np.any(hit):
                continue

            # Zero the misses so parallel beams cannot spread NaN into the maths.
            t = np.where(hit, t, 0.0)
            dist = np.hypot(t * beam_x, t * beam_y)
            ranges = np.where(hit, np.minimum(ranges, dist), ranges)

        self.ranges = self._degrade(apply_min_range(ranges))
        self._pool()
        return self.ranges

    def _degrade(self, ranges: np.ndarray) -> np.ndarray:
        """Apply the masked arc astern and the random loss of beams."""
        r = np.asarray(ranges, dtype=np.float64)
        if np.any(self.aft_mask):
            r = np.where(self.aft_mask, cfg.LIDAR_RANGE, r)
        if self.dropout_p > 0.0:
            dropped = self.rng.random(r.shape) < self.dropout_p
            r = np.where(dropped, cfg.LIDAR_RANGE, r)
        return r


def apply_min_range(ranges, min_range: float = cfg.LIDAR_MIN_RANGE,
                    max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Returns closer than `min_range` are lost, i.e. read as the maximum range."""
    r = np.asarray(ranges, dtype=np.float64)
    if min_range <= 0.0:
        return r
    return np.where(r < float(min_range), float(max_range), r)


def _polygon_edges(obstacles):
    """Yield every (start, end) segment of the given polygons."""
    for poly in obstacles or ():
        for i in range(len(poly)):
            yield poly[i], poly[(i + 1) % len(poly)]
