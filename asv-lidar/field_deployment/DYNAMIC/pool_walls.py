"""
The vessel's heading against the pool, from one LiDAR scan (2026-12-27).

The pool is a rectangle, so its walls are the long straight lines of the scan, in two directions at
right angles.  The vessel's heading follows from their direction, up to a multiple of 90 deg: a scan
cannot tell one wall from the next.  The received heading settles it: the pose's frame has to be known
within 45 deg (`expected_deg`), the vessel may point any way.

Only lines of at least `MIN_LENGTH_M` count: a panel (1 m) or a hull (under 2 m) is too short.

`scan_walls` reads one scan.  `WallHeading` compares it with the received heading over the last scans:
the difference is the rotation from the pose's frame to the pool, whichever way the vessel turns
meanwhile.  `udp_live_p3.py` checks the received heading with it, or takes it (`--heading walls`).
`WallCorrection` follows that rotation during the run (`--correct-heading`), as the odometry's heading drifts.
"""

from __future__ import annotations

import collections
import math
from typing import Deque, Dict, Optional, Tuple

import numpy as np

MIN_RANGE_M, MAX_RANGE_M = 1.0, 15.5    # nearer: the vessel's own parts; further: no return
MIN_LENGTH_M, MIN_POINTS = 5.0, 25      # of a line that counts as a wall
NEAR_M = 0.15                           # from a line to a point that belongs to it
COARSE_DEG, CELL_M = 0.5, 0.1           # first search: steps of the angle, width of a cell


def wrap(angle: float, period: float = 360.0) -> float:
    """The angle nearest zero, deg."""
    return (angle + period / 2.0) % period - period / 2.0


def renamed(walls: Dict[str, float], quarter_turns: int) -> Dict[str, float]:
    """The same walls, named from a direction that many quarter turns anticlockwise."""
    sides = ("ahead", "right", "astern", "left")
    return {sides[(sides.index(name) + quarter_turns) % 4]: d for name, d in walls.items()}


def scan_walls(ranges, unbroken: bool = False) -> Tuple[Optional[float], Dict[str, float]]:
    """(heading against the walls, deg in [-45, 45); distance to each wall found, m), from ranges clockwise with
    beam 0 dead ahead.  The walls are named as seen from a vessel on that heading: ahead, right, astern,
    left; distances are from the LiDAR.  (None, {}) without walls.  `unbroken`: only lines with a return on
    half their length or more; a few objects in a row between two side walls are none (`target_hull.py`)."""
    r = np.asarray(ranges, dtype=float)
    a = np.arange(len(r)) * (2.0 * math.pi / len(r))
    keep = (r > MIN_RANGE_M) & (r < MAX_RANGE_M)
    right, ahead = r[keep] * np.sin(a[keep]), r[keep] * np.cos(a[keep])
    if len(right) < 2 * MIN_POINTS:
        return None, {}

    # Coarse: at the walls' own angle the points pile up in few cells across them.
    def turned(h):
        c, s = math.cos(math.radians(h)), math.sin(math.radians(h))
        return right * c + ahead * s, ahead * c - right * s

    def piled(h):
        total = 0.0
        for q in turned(h):
            n = np.bincount(((q + 20.0) / CELL_M).astype(int), minlength=401).astype(float)
            total += float((np.sort(n[:-1] + n[1:])[-6:] ** 2).sum())
        return total

    h = max(np.arange(-45.0, 45.0, COARSE_DEG), key=piled)
    # Fine: a line through the points of each wall.
    x, y = turned(h)
    slopes, weights, walls = [], [], {}
    for name, across, along, sign in (("right", x, y, 1), ("left", x, y, -1), ("ahead", y, x, 1), ("astern", y, x, -1)):
        side = across * sign
        beyond = side > 0.8
        if beyond.sum() < MIN_POINTS:
            continue
        n = np.bincount((side[beyond] / CELL_M).astype(int), minlength=201)
        on = np.abs(side - CELL_M * (np.argmax(n[:-1] + n[1:]) + 1)) < 0.25
        for _ in range(4):
            if on.sum() < MIN_POINTS or np.ptp(along[on]) < MIN_LENGTH_M:
                break
            fit = np.polyfit(along[on], across[on], 1)
            on = np.abs(across - np.polyval(fit, along)) < NEAR_M
        else:
            length, covered = np.ptp(along[on]), len(np.unique(np.round(along[on])))    # m of it with a return
            if (on.sum() >= MIN_POINTS and length >= MIN_LENGTH_M
                    and not (unbroken and covered < max(MIN_LENGTH_M, 0.5 * length))):
                angle = math.degrees(math.atan(fit[0]))
                slopes.append(angle if name in ("ahead", "astern") else -angle)
                weights.append(on.sum() * np.ptp(along[on]) ** 2)
                walls[name] = abs(float(fit[1])) * math.cos(math.atan(fit[0]))
    if not slopes:
        return None, {}
    fine = h + float(np.average(slopes, weights=weights))
    heading = wrap(fine, 90.0)
    return heading, renamed(walls, round((heading - fine) / 90.0))


class WallHeading:
    """The rotation from the pose's frame to the pool, from the scans of the last `SPAN_S`.

    Of the four rotations that fit the walls, the one nearest to `expected_deg` is taken: the pose's frame as
    far as it is known beforehand (0: its zero points up the pool).  `path_deg` is the path's heading in
    the pool; it names the angle and the walls, and plays no part in the rotation.
    """

    SPAN_S = 3.0
    MIN_SCANS = 4
    SCATTER_DEG = 2.0           # largest minus smallest rotation: more means a turn, or a wrong wall
    FRAME_DEG = 35.0            # from the expected rotation; at 45 deg two walls fit equally well

    def __init__(self, path_deg: float, beam0_deg: float = 0.0, expected_deg: float = 0.0) -> None:
        self.path_deg, self.beam0_deg, self.expected_deg = float(path_deg), float(beam0_deg), float(expected_deg)
        self.scans: Deque = collections.deque()     # (arrival, rotation or None, heading off the path, walls)

    def add(self, now: float, ranges, yaw_deg: float) -> None:
        against_walls, walls = scan_walls(ranges)
        rotation = off = None
        if against_walls is not None:
            rotation = wrap(self.expected_deg + wrap(against_walls - self.beam0_deg - yaw_deg - self.expected_deg, 90.0))
            off = wrap(yaw_deg + rotation - self.path_deg)
            # the walls as seen along the path, not from the vessel
            walls = renamed(walls, round((off + self.beam0_deg - against_walls) / 90.0))
        self.scans.append((now, rotation, off, walls))
        while now - self.scans[0][0] > self.SPAN_S:
            self.scans.popleft()

    def rotation(self) -> Optional[float]:
        """deg clockwise, telemetry -> pool: the median of the scans with walls; None without any."""
        found = [s[1] for s in self.scans if s[1] is not None]
        if not found:
            return None
        return wrap(found[-1] + float(np.median([wrap(r - found[-1], 90.0) for r in found])))

    def scatter(self) -> float:
        found = [s[1] for s in self.scans if s[1] is not None]
        turns = [wrap(r - found[-1], 90.0) for r in found]
        return max(turns) - min(turns) if turns else math.inf

    def difference(self) -> Optional[float]:
        """Between the walls and the received heading, deg, in [-45, 45); None while the walls cannot be read."""
        return None if self.problem(choose=False) else wrap(self.rotation() - self.expected_deg)

    def problem(self, choose: bool = True) -> str:
        """Why the walls cannot be used yet; empty when they can.  `choose`: also to tell one wall from the next."""
        found = sum(s[1] is not None for s in self.scans)
        if found < self.MIN_SCANS or self.scans[-1][1] is None:
            return f"pool walls found in {found} of the last {len(self.scans)} scans"
        far = max((s[1] for s in self.scans if s[1] is not None), key=lambda q: abs(wrap(q - self.expected_deg)))
        if choose and abs(wrap(far - self.expected_deg)) > self.FRAME_DEG:
            other = wrap(far - math.copysign(90.0, wrap(far - self.expected_deg)))
            return (f"pose frame turned by {far:+.0f} or {other:+.0f} deg against the pool, the walls cannot tell which: "
                    f"give the right one, --map-rotation {far:.0f} or {other:.0f}, or reset the pose with the bow up the pool")
        if self.scatter() > self.SCATTER_DEG:
            return f"heading from the walls scatters by {self.scatter():.1f} deg (limit {self.SCATTER_DEG:g}): is the vessel turning?"
        return ""


class WallCorrection:
    """The rotation from the pose's frame to the pool during the run: the median over the scans of the last decisions.

    It starts at the rotation of the start, with the readings taken before it.  Each new reading is taken as the one of the
    four that fit the walls which is nearest to the present rotation, so the drift may add up to any angle.  The
    rotation stays as it is while a scan shows no walls, or its readings scatter; `problem` then says so.

    The limits, from the logs (`p3_bench/heading_correction_20261230/RESULTS.md`): six decisions are the 3 s of the method
    tried on the bag.  With four of them needed, one wrong wall never decides.  Six readings lay within 3 deg of
    each other on the odometry's heading, mostly within 7 deg in the turns of July 2026.  8 deg lets those through, and the
    fastest change of the odometry (7 deg in 2 s), and keeps out a wall misread by more until all six readings agree on it.
    """

    SCANS, MIN_SCANS = 6, 4
    SCATTER_DEG = 8.0

    def __init__(self, rotation: float, beam0_deg: float = 0.0, readings=()) -> None:
        self.start = self.rotation = float(rotation)        # deg clockwise, telemetry -> pool; not wrapped
        self.beam0_deg = float(beam0_deg)
        self.readings: Deque[Optional[float]] = collections.deque(
            (None if r is None else self._nearest(r) for r in readings), maxlen=self.SCANS)
        self.problem = ""
        self.largest_step = 0.0
        self.counts: collections.Counter = collections.Counter()

    def _nearest(self, rotation: float) -> float:
        return self.rotation + wrap(rotation - self.rotation, 90.0)

    def add(self, ranges, yaw_deg: float, fresh: bool = True) -> None:
        """The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one."""
        against_walls = scan_walls(ranges)[0] if fresh else None
        self.readings.append(None if against_walls is None else self._nearest(against_walls - self.beam0_deg - yaw_deg))
        found = [r for r in self.readings if r is not None]
        kept = ("pose stale" if not fresh else "no walls" if against_walls is None else "few scans" if len(found) < self.MIN_SCANS else
                "scatter" if max(found) - min(found) > self.SCATTER_DEG else "")
        self.counts[kept or "followed"] += 1
        self.problem = {"": "", "pose stale": "no fresh heading", "no walls": "no pool walls in the scan",
                        "few scans": f"walls in {len(found)} of the last {len(self.readings)} scans"}.get(
                            kept, f"walls scatter by {max(found, default=0.0) - min(found, default=0.0):.0f} deg")
        if not kept:
            step = float(np.median(found)) - self.rotation
            self.rotation += step
            self.largest_step = max(self.largest_step, abs(step))
