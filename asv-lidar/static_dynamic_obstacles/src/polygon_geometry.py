"""Distances and overlap tests between convex polygons, given as lists of (x, y) corners."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def wrap180(angle_deg: float) -> float:
    """Angle in [-180, 180) degrees."""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def polygons_overlap(polygon_a: Sequence, polygon_b: Sequence) -> bool:
    """Separating-axis test."""
    for polygon in (polygon_a, polygon_b):
        for i in range(len(polygon)):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % len(polygon)]
            axis_x, axis_y = -(y2 - y1), x2 - x1
            a = [p[0] * axis_x + p[1] * axis_y for p in polygon_a]
            b = [p[0] * axis_x + p[1] * axis_y for p in polygon_b]
            if max(a) < min(b) or max(b) < min(a):
                return False
    return True


def polygon_gap(polygon_a: Sequence, polygon_b: Sequence) -> Tuple[float, Tuple[float, float]]:
    """Closest distance between two polygons, and the closest point on `polygon_b`.

    The minimum lies between a corner of one polygon and an edge of the other, so
    both directions are checked.  Overlapping polygons return 0 and the centre of
    `polygon_b`.
    """
    if polygons_overlap(polygon_a, polygon_b):
        centre = np.mean(np.asarray(polygon_b, dtype=np.float64), axis=0)
        return 0.0, (float(centre[0]), float(centre[1]))

    best_distance, closest_point = float("inf"), (0.0, 0.0)
    for corners, edges, edges_are_b in ((polygon_a, polygon_b, True), (polygon_b, polygon_a, False)):
        corners = np.asarray(corners, dtype=np.float64)
        starts = np.asarray(edges, dtype=np.float64)
        directions = np.roll(starts, -1, axis=0) - starts
        length_sq = np.einsum("ij,ij->i", directions, directions)
        offsets = corners[:, None, :] - starts[None, :, :]
        fraction = np.clip(np.einsum("nmj,mj->nm", offsets, directions)
                           / np.where(length_sq < 1e-18, 1.0, length_sq), 0.0, 1.0)
        feet = starts[None, :, :] + fraction[..., None] * directions[None, :, :]
        distances = np.linalg.norm(corners[:, None, :] - feet, axis=-1)
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        if float(distances[i, j]) < best_distance:
            best_distance = float(distances[i, j])
            point = feet[i, j] if edges_are_b else corners[i]
            closest_point = (float(point[0]), float(point[1]))
    return best_distance, closest_point
