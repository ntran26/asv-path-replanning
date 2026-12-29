"""
The target's hull and the static obstacles' squares, drawn into the measured scan around their pillars (B-4, 2026-12-28).

The hull lies below the LiDAR's plane; the scan shows only the square pillar in its middle.
`TargetHull.draw` finds the pillar in each scan, works out where the hull is, and gives the scan with the
nearest of measured range and hull on every beam.  `udp_live_p3.py --target-hull` puts it before the
simulator's sensor model and perception.  The measured ranges stay as they are, beside the drawn ones.

The policy decides on two scans a second; the LiDAR gives ten.  `TargetHull.look` takes the scans in between, if the
relay sends them (--all-scans): they find the pillars, and nothing is drawn into them or goes on to the policy.
What counts scans or moves in steps does so once per decision, so that ten scans a second only add sightings.  A scan
in between is left out while the walls show the received heading to be off by more than `MOVED_DEG`.

Which returns are the target.  The field case gives the target's start mark, heading and speed.  A
pillar-sized group of returns becomes the target once it moves along the case's line, from the mark or
further on: the target may first be seen far from its mark.  From then on it is followed near its predicted
position, also when it stops.  A pillar at rest on the mark gets no hull (state "waiting"): nothing in a scan
tells it from an obstacle.  Static obstacles are kept out in three ways: the layout's own panels, every
place that has given returns for `STILL_S`, and groups that do not move, or too slowly.  Nothing on a pool
wall or beyond it counts either, nor outside the box in which the case's target runs.  Something else that
does move along the line, at about the case's speed, would be taken for the target: the scan holds no more.

The static obstacles are pillars too, thinner than the 1 m squares of training.  Each layout mark gets a 1 m
square, along the map's axes, around the pillar found near it (`Square`).  The mark only selects the pillar: it must
stand there as long as the target would need to move on, and nothing is drawn before.  The square then stays
to the end of the run, and follows later findings in small steps.  A square whose pillar turns out to be the target is
withdrawn.

A static obstacle seems to move when the pose is wrong, most of all when the heading comes late in a turn.
The pool walls show that error in each scan (`pool_walls.py`): the returns are placed, and the hull is drawn,
with the heading corrected by it.  Without walls in the scan the heading is used as it came.

All positions are in the map frame, headings in compass degrees, times on the frame's clock.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

import p3_bridge as pb  # the simulator's modules

import asv_lidar as sim_lidar
import constants as cfg
import paper2_set
import tracking
from pool_walls import scan_walls, wrap
from targets import hull_polygon

LENGTH_M, BREADTH_M = 1.48, 0.65        # the target as measured on 2026-12-28, the pillar in its middle
OUTLINE = tuple((sx * LENGTH_M / 2, sy * BREADTH_M / 2) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)))
BEAM_RAD = math.radians(cfg.LIDAR_BEAM_RES_DEG)

MIN_BEAMS = 3               # of a pillar: a rope gives one or two
SPLIT_M = 0.45              # a larger step between neighbouring returns separates two groups: above the pillar's side, and
                            # large enough that the pieces of a wall with missing beams stay one group, too wide for a pillar

MARK_M = 0.8                # a pillar this near the start mark may be the target, waiting
STOP_BOX = tuple(paper2_set.stop_box())     # x from, to, y from, to: a case's target stops inside it, so it is not looked for outside
STRIP_M = 0.8               # half the width of the strip along the case's line where a moving one is looked for:
                            # 3 deg between the pool and the map are 0.7 m at 14 m
GATE_M, GATE_GROWTH_MPS, GATE_MAX_M = 0.5, 0.25, 1.0    # around a predicted position, wider the longer it is unseen
FOLLOW_S = 6.0              # a moving object unseen for longer is forgotten; one at rest is not
FIT_S = 3.0                 # the velocity is a line through the sightings of this time
MOVED_M, MOVED_DEG = 0.3, 2.0       # it has moved: by this much, and by more than this heading error shows at its range,
MOVED_S, STEP_S = 0.8, 0.55         # over this time or longer, and not all within one decision interval (a jump of the pose),
LEAST_SHARE = 0.5                   # at this share of the case's speed or more
WALL_M = 0.5                # a pillar's returns stay this far off a pool wall: half the hull, and room for the target to stop
SLOW_MPS, MOVING_MPS = 0.1, 0.2     # heading: the case's below, the course above, in between a mixture
NEAR_MARK_M = 0.8           # a static pillar is looked for this close to its mark: placing, and 3 deg of the pose frame at 15 m
AT_REST_M, REST_SHARE = 0.3, 0.3    # it stands there: for as long as the target needs for this way, 1 s or more, and slower
                                    # than this share of the target's speed
SMALLEST_GAIN, STEP_M = 0.4, 0.2    # a square moves by this share of the difference to a new finding, and by this much at most
LATE_DEG = 15.0             # a larger difference from the walls is not taken for a late heading
TURN_DPS = 20.0             # most the drawn hull turns (the vessels turn at about 13 deg/s)


class Still:
    """The places that hold something static: the layout's panels, and all that has given returns for `STILL_S`."""

    CELL_M, EDGE_M = 0.1, 1.0       # cells of the grid; the grid reaches this far beyond the map
    STILL_S, SCANS = 4.0, 4         # the slowest target (0.23 m/s) leaves a place within 3 s
    PANEL_M = 0.25                  # around the layout's panels, for their placing and the pose

    def __init__(self, panels: Sequence = ()) -> None:
        shape = tuple(int(round((side + 2 * self.EDGE_M) / self.CELL_M)) + 1 for side in (cfg.MAP_WIDTH, cfg.MAP_HEIGHT))
        self.first, self.count = np.full(shape, np.inf), np.zeros(shape, dtype=int)
        self.still, self.hit = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)     # hit: since the last decision
        x, y = (np.arange(n) * self.CELL_M - self.EDGE_M for n in shape)
        for poly in panels:
            (x0, y0), (x1, y1) = np.min(poly, axis=0) - self.PANEL_M, np.max(poly, axis=0) + self.PANEL_M
            self.still[np.ix_((x >= x0) & (x <= x1), (y >= y0) & (y <= y1))] = True

    def cells(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(cell of each point, clipped to the grid; whether the point is on it)."""
        cells = np.rint((points + self.EDGE_M) / self.CELL_M).astype(int)
        top = np.array(self.still.shape) - 1
        return np.clip(cells, 0, top), np.all((cells >= 0) & (cells <= top), axis=1)

    def holds(self, points: np.ndarray) -> np.ndarray:
        """True for a point at such a place, or beyond the map's edge."""
        cells, inside = self.cells(points)
        return ~inside | self.still[cells[:, 0], cells[:, 1]]

    def learn(self, points: np.ndarray, t: float, deciding: bool) -> None:
        """The scans up to a decision count as one."""
        cells, inside = self.cells(points)
        hit = self.hit
        for dx in (-1, 0, 1):                   # with their neighbours: the returns scatter by a cell
            for dy in (-1, 0, 1):
                near = np.clip(cells[inside] + (dx, dy), 0, np.array(hit.shape) - 1)
                hit[near[:, 0], near[:, 1]] = True
        if not deciding:
            return
        self.first[hit] = np.minimum(self.first[hit], t)
        self.count[hit] += 1
        self.still[hit] |= (self.count[hit] >= self.SCANS) & (t - self.first[hit] >= self.STILL_S)
        hit[:] = False


class Track:
    """The sightings of one pillar-sized object."""

    def __init__(self, t: float, centre: np.ndarray, velocity) -> None:
        self.path: Deque[Tuple[float, float, float]] = collections.deque([(t, *centre)])
        self.assumed = np.asarray(velocity, dtype=float)    # until the sightings give one

    @property
    def t(self) -> float:
        return self.path[-1][0]

    def add(self, t: float, centre: np.ndarray) -> None:
        self.path.append((t, *centre))
        while len(self.path) > 3 and t - self.path[0][0] > 2 * FIT_S:
            self.path.popleft()

    def motion(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """(time, position then, velocity) of the line through the last sightings."""
        path = np.array(self.path)
        path = path[max(0, min(len(path) - 3, int(np.searchsorted(path[:, 0], self.t - FIT_S)))):]
        if path[-1, 0] - path[0, 0] < 1.0:
            return self.t, path[-1, 1:], self.assumed
        middle = path.mean(axis=0)
        off = path - middle
        return middle[0], middle[1:], off[:, 0] @ off[:, 1:] / (off[:, 0] @ off[:, 0])

    def velocity(self) -> np.ndarray:
        return self.motion()[2]

    def at(self, t: float) -> np.ndarray:
        t0, position, velocity = self.motion()
        return position + (t - t0) * velocity

    def gate(self, t: float) -> float:
        return min(GATE_M + GATE_GROWTH_MPS * (t - self.t), GATE_MAX_M)

    def alive(self, t: float) -> bool:
        return t - self.t <= FOLLOW_S or float(np.hypot(*self.velocity())) < SLOW_MPS

    def moves_along(self, ahead: np.ndarray, speed: float, reach: float) -> bool:
        """It goes on in the direction `ahead`, about as fast as the case says, and in more than one step,
        which a jump of the pose would show too.  `reach`: its range, m."""
        path = np.array(self.path)
        gone = (path[:, 1:] - path[0, 1:]) @ np.column_stack((ahead, (ahead[1], -ahead[0])))
        along, across = gone[-1]
        enough = max(MOVED_M, math.radians(MOVED_DEG) * reach)
        after = np.searchsorted(path[:, 0], path[:-1, 0] + STEP_S, side="right") - 1
        steps = gone[np.maximum(after, np.arange(1, len(path))), 0] - gone[:-1, 0]
        return bool(path[-1, 0] - path[0, 0] >= MOVED_S and along >= enough and abs(across) <= 0.5 * along and along - steps.max() >= 0.3 * enough
                    and LEAST_SHARE * speed <= along / (path[-1, 0] - path[0, 0]) <= 2.0 * speed + 0.2
                    and self.velocity() @ ahead >= LEAST_SHARE * speed)


class Square:
    """One static obstacle: a pillar near its layout mark, from its first finding to the end of the run."""

    def __init__(self, mark: np.ndarray, target_speed: float) -> None:
        self.mark, self.speed = mark, target_speed
        self.reset()

    def reset(self) -> None:
        self.place: Optional[np.ndarray] = None     # of its middle; None: not found yet
        self.sightings: List[Tuple[float, np.ndarray]] = []         # until it is found
        self.recent: List[np.ndarray] = []                          # findings since the last decision
        self.n, self.t = 0, None                    # findings, and the last one's time

    def look(self, t: float, pillars: List[np.ndarray]) -> None:
        """The pillars of one scan, without the target."""
        around = self.place if self.place is not None else self.sightings[-1][1] if self.sightings else self.mark
        if self.place is None:
            pillars = [p for p in pillars if np.hypot(*(p - self.mark)) <= NEAR_MARK_M]
        else:
            reach = min(GATE_M + 0.1 * (t - self.t), GATE_MAX_M)
            pillars = [p for p in pillars if np.hypot(*(p - self.place)) <= reach]
        if not pillars:
            return
        seen = min(pillars, key=lambda p: np.hypot(*(p - around)))
        if self.place is not None:
            self.recent.append(seen)
        else:
            if self.sightings and np.hypot(*(seen - around)) > AT_REST_M:
                self.sightings = []                 # another one, or one that moves
            self.sightings.append((t, seen))
            t0, first = self.sightings[0]
            if t - t0 < max(1.0, AT_REST_M / self.speed) or np.hypot(*(seen - first)) > REST_SHARE * self.speed * (t - t0):
                return
            self.place, self.n = np.mean([p for _, p in self.sightings], axis=0), len(self.sightings)
        self.t = t

    def move(self) -> None:
        """Once per decision: towards the findings since the last one."""
        if self.recent:
            self.n += 1
            step = max(1.0 / self.n, SMALLEST_GAIN) * (np.mean(self.recent, axis=0) - self.place)
            self.place = self.place + step * min(1.0, STEP_M / max(float(np.hypot(*step)), 1e-9))
            self.recent = []

    def report(self, t: float) -> Dict:
        found = self.place is not None
        return {"mark": self.mark.tolist(), "state": "not found" if not found else "found" if self.t == t else "kept",
                "place": self.place.tolist() if found else None, "unseen_s": t - self.t if found else None}


def shapes(report: Optional[Dict]) -> List[Tuple[str, List[Tuple[float, float]]]]:
    """[("hull" or "square", its corners on the map)] as drawn into one scan; `report` as in the log (`target_hull`)."""
    report = report or {}
    drawn = [] if report.get("pose") is None else [("hull", hull_polygon(*report["pose"], OUTLINE))]
    h = 0.5 * report.get("square_m", 0.0)
    return drawn + [("square", [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)])
                    for x, y in (s["place"] for s in report.get("squares", ()) if s["place"] is not None)]


class TargetHull:
    """The hull of one field case's target, and the squares of its static obstacles.  `sheet`: the target's start mark
    (x, y), heading and speed, as `field_test_cases.TestCase.target` gives them; `panels`: the layout's panels, as
    polygons.  `pillar_m`, `static_pillar_m`: the pillars' sides; `square_m`: 0 for no squares."""

    def __init__(self, sheet: Dict, panels: Sequence = (), *, pillar_m: float = 0.4, hold_s: float = 2.0,
                 static_pillar_m: float = 0.4, square_m: float = 1.0) -> None:
        self.pillar_m, self.hold_s = float(pillar_m), float(hold_s)
        self.static_pillar_m, self.square_m = float(static_pillar_m), float(square_m)
        self.mark, self.sheet_heading = np.array(sheet["start"], dtype=float), float(sheet["heading_deg"])
        a = math.radians(self.sheet_heading)
        self.ahead = np.array([math.sin(a), math.cos(a)])
        self.speed = float(sheet["speed_mps"])
        self.still = Still(panels)
        self.squares = [Square(np.mean(poly, axis=0), self.speed) for poly in panels] if square_m > 0 else []
        self.target: Optional[Track] = None
        self.others: List[Track] = []               # on the case's line, not yet seen to move
        self.heading, self.t = self.sheet_heading, None
        self.turns: Deque[float] = collections.deque(maxlen=20)     # the walls' heading minus the received one, per decision
        self.times: Deque[float] = collections.deque(maxlen=30)     # of the last scans used
        self.caster = sim_lidar.Lidar()             # the simulator's own raycast
        self.report: Dict = {"state": "not found", "pose": None, "beams": 0}
        self.counts: collections.Counter = collections.Counter()

    def draw(self, sensor: "pb.SensorFrame") -> "pb.SensorFrame":
        """The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw."""
        t, seen = float(sensor.t), self.look(sensor, deciding=True)
        for square in self.squares:
            square.move()
        unseen_s = None if self.target is None else t - self.target.t
        waiting = any(np.hypot(*(k.at(t) - self.mark)) <= MARK_M for k in self.others)
        state = ("found" if seen else "kept" if unseen_s is not None and unseen_s <= self.hold_s else
                 "lost" if self.counts["found"] else "waiting" if waiting else "not found")
        self.counts[state] += 1
        self._turn(t)
        self.t = t
        self.report = {"state": state, "pose": None, "beams": 0, "unseen_s": unseen_s}
        if self.squares:
            self.report.update(square_m=self.square_m, squares=[s.report(t) for s in self.squares])
        if state in ("found", "kept"):
            x, y = self.target.path[-1][1:] if seen else self.target.at(t)
            self.report.update(pose=[float(x), float(y), self.heading], speed=float(np.hypot(*self.target.velocity())))
        drawn = sensor.ranges.copy()
        for kind in ("hull", "square"):
            scene = [corners for name, corners in shapes(self.report) if name == kind]
            if scene:
                ranges = self.caster.scan(sensor.pose[:2], sensor.pose[2] + self.late, obstacles=scene)
                self.report["beams" if kind == "hull" else "square_beams"] = int(np.sum(ranges < drawn))
                drawn = np.minimum(drawn, ranges)
        if not shapes(self.report):
            return sensor
        nearer = np.flatnonzero(drawn < sensor.ranges)
        self.report.update(beam_index=nearer.tolist(), beam_range=drawn[nearer].tolist())
        return dataclasses.replace(sensor, drawn=drawn)

    def look(self, sensor: "pb.SensorFrame", deciding: bool = False) -> bool:
        """One scan, in the order of time: where the pillars are.  True if the target is in it."""
        self.times.append(float(sensor.t))
        against_walls, walls = scan_walls(sensor.ranges, unbroken=True)
        off = self._heading_error(against_walls, sensor.pose[2], deciding)
        self.late = off if abs(off) <= LATE_DEG else 0.0
        if sensor.pose_stale:                       # an old position would put every return in the wrong place
            return False
        if not deciding and abs(off) > MOVED_DEG:   # a drifting heading moves a still pillar, and ten sightings a second follow it
            return False
        return self._look(self.times[-1], sensor, self._in_pool(sensor.ranges, against_walls, walls), deciding)

    def _in_pool(self, ranges, against_walls: Optional[float], walls: Dict[str, float]) -> np.ndarray:
        """True for a beam that ends clear of the walls in this scan, or gives nothing to tell by."""
        inside = np.ones(len(ranges), dtype=bool)
        if against_walls is not None:
            a = np.radians(self.caster.bearings + against_walls)
            right, ahead = ranges * np.sin(a), ranges * np.cos(a)
            for name, reach in (("right", right), ("left", -right), ("ahead", ahead), ("astern", -ahead)):
                inside &= reach < walls.get(name, math.inf) - WALL_M
        return inside

    def _heading_error(self, against_walls: Optional[float], heading: float, deciding: bool) -> float:
        """What the received heading lacks in this scan, deg: the walls' reading against its median over the last decisions."""
        if against_walls is None:
            return 0.0
        now = against_walls - heading
        if deciding:
            self.turns.append(now)
        off = [wrap(turn - now, 90.0) for turn in self.turns or [now]]
        return -float(np.median(off))

    def _on_its_way(self, place: np.ndarray) -> bool:
        """Inside the box in which the case's target runs and stops."""
        x0, x1, y0, y1 = STOP_BOX
        return bool(x0 <= place[0] <= x1 and y0 <= place[1] <= y1)

    def _look(self, t: float, sensor, in_pool: np.ndarray, deciding: bool) -> bool:
        """The pillars of one scan to the tracks, then the choice of the target.  True if it is in this scan."""
        x, y, heading = sensor.pose[0], sensor.pose[1], sensor.pose[2] + self.late
        origin = np.array(tracking.sensor_origin(x, y, heading))
        ranges = np.where(in_pool, sim_lidar.apply_min_range(sensor.ranges), cfg.LIDAR_RANGE)
        points = tracking.scan_to_points(ranges, self.caster.bearings, *origin, heading)
        pillars = self.pillars(points[~self.still.holds(points)], origin, self.pillar_m)

        tracks = self.others + ([self.target] if self.target is not None else [])
        pairs = [(float(np.hypot(*(p - k.at(t)))), i, j) for j, k in enumerate(tracks) for i, p in enumerate(pillars)]
        free, waiting = set(range(len(pillars))), set(range(len(tracks)))
        for distance, i, j in sorted(pairs):        # the nearest pair first; a still neighbour keeps its own returns
            if i in free and j in waiting and distance <= tracks[j].gate(t):
                tracks[j].add(t, pillars[i])
                free.remove(i)
                waiting.remove(j)
        for i in free:
            off = pillars[i] - self.mark
            along, across = float(off @ self.ahead), abs(float(off[0] * self.ahead[1] - off[1] * self.ahead[0]))
            if along > -MARK_M and across <= STRIP_M:
                self.others.append(Track(t, pillars[i], 0.5 * self.speed * self.ahead))     # still or moving: in between

        if self.target is not None and not self.target.alive(t):
            self.target = None
        for k in self.others:
            settled = self.target is not None and t - self.target.t <= self.hold_s
            if not settled and k.t == t and self._on_its_way(k.at(t)) and k.moves_along(self.ahead, self.speed, float(np.hypot(*(k.at(t) - origin)))):
                self.target, k.assumed = k, self.speed * self.ahead
                for square in self.squares:         # taken for a static obstacle while it waited
                    if square.place is not None and min(np.hypot(*(np.array(k.path)[:, 1:] - square.place).T)) < AT_REST_M:
                        square.reset()
                        self.counts["squares withdrawn"] += 1
        self.others = [k for k in self.others if k is not self.target and t - k.t <= FOLLOW_S]
        self._learn(t, points, deciding)
        if self.squares:
            static = [p for p in self.pillars(points, origin, self.static_pillar_m) if not self._is_target(t, p)]
            for square in self.squares:
                square.look(t, static)
        return self.target is not None and self.target.t == t

    def _is_target(self, t: float, pillar: np.ndarray) -> bool:
        """Nearer to the target than to any layout mark; the target waits at its start mark until it is found."""
        target = self.mark if self.target is None else self.target.at(t)
        return np.hypot(*(pillar - target)) < min(np.hypot(*(pillar - (s.mark if s.place is None else s.place))) for s in self.squares)

    def _learn(self, t: float, points: np.ndarray, deciding: bool) -> None:
        """Everything but the target, and its mark while it may be waiting there, is there to stay."""
        keep = np.ones(len(points), dtype=bool)
        if self.target is not None:
            keep &= np.hypot(*(points - self.target.at(t)).T) > self.pillar_m + 0.1
        if self.target is None:
            keep &= np.hypot(*(points - self.mark).T) > MARK_M + self.pillar_m
        self.still.learn(points[keep], t, deciding)

    def pillars(self, points: np.ndarray, origin: np.ndarray, side: float) -> List[np.ndarray]:
        """The middle of every group of returns that could be a pillar of this side; `points` in the scan's order.

        The returns come from the near faces.  Seen from any side, a square's middle lies on average
        side^2 / (2 width) behind them, its width across the beams being between the side and the diagonal.
        """
        if len(points) < MIN_BEAMS:
            return []
        diagonal = math.sqrt(2.0) * side
        away = points - origin
        reach = np.hypot(*away.T)
        apart = np.hypot(*(points - np.roll(points, 1, axis=0)).T) > SPLIT_M + BEAM_RAD * reach    # from the return before
        groups = np.split(np.arange(len(points)), np.flatnonzero(apart[1:]) + 1)
        if len(groups) > 1 and not apart[0]:        # an object dead ahead has the scan's first and last beams
            groups[0] = np.concatenate((groups.pop(), groups[0]))
        found = []
        for g in groups:
            if len(g) < MIN_BEAMS:
                continue
            ahead = away[g].mean(axis=0) / np.hypot(*away[g].mean(axis=0))
            across = np.array([ahead[1], -ahead[0]])
            depth, offset = away[g] @ ahead, away[g] @ across
            beam_m = BEAM_RAD * float(depth.mean())
            width = float(np.ptp(offset)) + beam_m
            if width > diagonal + 0.15 + beam_m or np.ptp(depth) > side + 0.15:
                continue
            behind = side ** 2 / (2.0 * min(max(width, side), diagonal))
            found.append(origin + (depth.mean() + behind) * ahead + 0.5 * (offset.min() + offset.max()) * across)
        return found

    def _turn(self, t: float) -> None:
        """The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump."""
        aim = self.sheet_heading
        if self.target is not None:
            vx, vy = self.target.velocity()
            share = min(max((math.hypot(vx, vy) - SLOW_MPS) / (MOVING_MPS - SLOW_MPS), 0.0), 1.0)
            aim += share * wrap(math.degrees(math.atan2(vx, vy)) - aim)
        most = 0.0 if self.t is None else TURN_DPS * max(0.0, t - self.t)
        self.heading = (self.heading + min(max(wrap(aim - self.heading), -most), most)) % 360.0

    def say(self) -> List[str]:
        """For the operator's panel."""
        r = self.report
        rate = (len(self.times) - 1) / max(self.times[-1] - self.times[0], 1e-9) if self.times else 0.0
        if r["pose"] is None:
            lines = [f"TARGET HULL: {r['state'].upper()}, no hull drawn"]
        else:
            x, y, heading = r["pose"]
            lines = [f"target hull: {r['state']}" + (f" for {r['unseen_s']:.1f} s unseen" if r["state"] == "kept" else "")
                     + f", x={x:.2f} y={y:.2f} hdg={heading:.0f} {r['speed']:.2f} m/s, {r['beams']} beams"]
        lines[0] += f" [{rate:.0f} scans/s]"
        if self.squares:
            lines.append("static squares: " + "; ".join(
                "mark ({:.1f}, {:.1f}) ".format(*s["mark"]) + ("NOT FOUND" if s["place"] is None else "{} at ({:.2f}, {:.2f})".format(s["state"], *s["place"]))
                for s in r.get("squares", ())))
        return lines
