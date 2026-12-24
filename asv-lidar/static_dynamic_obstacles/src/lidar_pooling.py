"""Sector pooling: from 720 LiDAR ranges to 27 closeness values.

`feasibility_pool` is Algorithm 1 of Paper 2 (after Meyer et al.).  Unlike in Paper 2 the sectors
differ in width (`constants.POOL_BANDS`), so beams are assigned to them by bearing, and the angle
between beams is that of the real sensor (0.5 deg).  Pooled values therefore cannot be compared
between the two papers.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

import constants as cfg


def beam_bearings(n_beams: int = cfg.LIDAR_BEAMS) -> np.ndarray:
    """Bearing of every beam [deg], in [-180, 180): beam 0 ahead, then clockwise."""
    raw = np.arange(int(n_beams), dtype=np.float64) * (360.0 / float(n_beams))
    return (raw + 180.0) % 360.0 - 180.0


def sector_assignment(bearings: np.ndarray | None = None) -> np.ndarray:
    """Sector of every beam; -1 outside the pooled arc."""
    if bearings is None:
        bearings = beam_bearings()
    edges = cfg.sector_edges()
    # `right=False` puts a beam exactly on an edge into the sector above it, so
    # sectors are half-open [lo, hi) and no beam is double-counted.
    idx = np.searchsorted(edges, np.asarray(bearings, dtype=np.float64), side="right") - 1
    outside = (idx < 0) | (idx >= cfg.LIDAR_SECTORS)
    idx = idx.astype(np.int64)
    idx[outside] = -1
    return idx


def sector_centres() -> np.ndarray:
    """Centre bearing of each sector, degrees."""
    edges = cfg.sector_edges()
    return (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)


def sector_spans() -> np.ndarray:
    """Angular span Phi of each sector, degrees."""
    return np.diff(cfg.sector_edges()).astype(np.float32)


def closeness_from_ranges(sector_ranges, lidar_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """Scale ranges to closeness: 1 = touching, 0 = clear to the maximum range."""
    ranges = np.clip(np.asarray(sector_ranges, dtype=np.float32), 0.0, float(lidar_range))
    return np.clip(1.0 - ranges / float(lidar_range), 0.0, 1.0).astype(np.float32)


def feasibility_pool(sector_ranges, safe_width_m: float, neighbour_angle_rad: float) -> float:
    """Largest distance in a sector that the vessel can still reach (Algorithm 1).

    For each range `xi` in ascending order, find the widest opening between beams that reach beyond
    it; neighbouring beams are `neighbour_angle_rad * xi` apart.  The first `xi` without an opening
    wider than `safe_width_m` is the result.
    """
    x = np.asarray(sector_ranges, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return float(cfg.LIDAR_RANGE)
    if x.size == 1:
        return float(x[0])

    for idx in np.argsort(x):
        xi = float(x[idx])
        if xi <= 0.0:
            continue

        arc = max(neighbour_angle_rad * xi, 0.0)
        opening = 0.5 * arc
        opening_found = False

        for xj in x:
            if xj > xi:
                opening += arc
                if opening > safe_width_m:
                    opening_found = True
                    break
            else:
                # A blocking beam contributes half an arc, then closes the gap.
                opening += 0.5 * arc
                if opening > safe_width_m:
                    opening_found = True
                    break
                opening = 0.0

        if not opening_found:
            return xi

    # Every level was feasible, so the sector is clear out to its farthest beam.
    return float(np.max(x))


def pool_to_sectors(
    raw_ranges,
    bearings: np.ndarray | None = None,
    *,
    safe_width_m: float,
    lidar_range: float = cfg.LIDAR_RANGE,
    beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pool a full scan into (sector ranges, sector closeness); the aft 90 deg are left out."""
    raw = np.clip(np.asarray(raw_ranges, dtype=np.float64).reshape(-1), 0.0, float(lidar_range))
    if bearings is None:
        bearings = beam_bearings(raw.size)
    labels = sector_assignment(bearings)

    # theta is per-beam and constant; only the grouping above varies by sector.
    neighbour_angle = np.radians(float(beam_res_deg))

    pooled = np.full(cfg.LIDAR_SECTORS, float(lidar_range), dtype=np.float32)
    for s in range(cfg.LIDAR_SECTORS):
        beams = raw[labels == s]
        if beams.size:
            pooled[s] = feasibility_pool(beams, float(safe_width_m), neighbour_angle)

    pooled = np.clip(pooled, 0.0, float(lidar_range)).astype(np.float32)
    return pooled, closeness_from_ranges(pooled, lidar_range)
