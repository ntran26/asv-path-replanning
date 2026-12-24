"""Target tracking: from a LiDAR scan to tracks with an estimated velocity.

Steps of one update:

1. remove returns from beyond the water's edge   `boundary_raycast.gate_beams`
2. group the rest into clusters                  `segment_scan`
3. express them in the world frame               `scan_to_points`, with the *estimated* pose
4. assign clusters to tracks                     nearest neighbour
5. estimate each velocity                        constant-velocity Kalman filter
6. label each track static or dynamic            free-space test, `MotionEvidence`

Step 6 does not use a speed threshold.  The sensor sees only the near face of an object, so the
centroid of a static panel slides along it as the own ship passes, at speeds similar to those of
a slow vessel.  Instead, an object counts as moving when, over a time window, it

* appears: it has returns in space that a ray passed through at the start of the window, or
* vacates: a ray now passes through space where it had returns.

A static solid can do neither from any viewpoint; `MOTION_PASS_TOL_M` allows for pose error.
Doubtful cases stay static, because a panel taken for a vessel triggers COLREGs behaviour.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

import constants as cfg

_next_track_id = itertools.count(1)
_next_scan_serial = itertools.count(1)

# Largest number of beams checked on each side of a point in `ScanFrame.passes_through`.
_MAX_LATERAL_BEAMS = 30


# --- Step 2 ----------------------------------------------------------------------------------
def scan_to_points(ranges, bearings_deg, x: float, y: float,
                   heading_deg: float, *, max_range: float = cfg.LIDAR_RANGE) -> np.ndarray:
    """World coordinates of the returns in a scan; empty beams are dropped.

    `(x, y)` is the position of the sensor, from the estimated pose.
    """
    r = np.asarray(ranges, dtype=np.float64)
    b = np.asarray(bearings_deg, dtype=np.float64)
    valid = r < float(max_range) - 1e-6
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)

    r, b = r[valid], b[valid]
    a = np.radians(float(heading_deg) + b)
    return np.column_stack((float(x) + r * np.sin(a), float(y) + r * np.cos(a)))


def sensor_origin(x: float, y: float, heading_deg: float,
                  offset: float = None) -> Tuple[float, float]:
    """Position of the LiDAR for a given vessel position and heading."""
    if offset is None:
        from ship import LIDAR_OFFSET_M
        offset = LIDAR_OFFSET_M
    a = np.radians(float(heading_deg))
    return float(x) + float(offset) * float(np.sin(a)), float(y) + float(offset) * float(np.cos(a))


@dataclass
class Cluster:
    """One segment of the scan: its centroid and returns in the world frame.

    `origin` is the sensor position; the hull fit uses it to tell near faces from far ones.
    """

    centroid: np.ndarray
    points: np.ndarray
    origin: Optional[np.ndarray] = None

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.centroid, dtype=dtype)

    def __getitem__(self, index):
        return self.centroid[index]

    def __len__(self) -> int:
        return len(self.centroid)


def segment_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float, *,
                 eps: float = cfg.CLUSTER_EPS,
                 min_points: int = cfg.CLUSTER_MIN_POINTS,
                 beam_res_deg: float = cfg.LIDAR_BEAM_RES_DEG,
                 max_range: float = cfg.LIDAR_RANGE) -> List[Cluster]:
    """Split the scan into clusters of neighbouring returns.

    Two consecutive returns belong together when they are closer than `eps` plus the arc of one
    beam at that range, because the spacing between beams grows with distance.
    """
    r = np.asarray(ranges, dtype=np.float64)
    b = np.asarray(bearings_deg, dtype=np.float64)
    valid = np.flatnonzero(r < float(max_range) - 1e-6)
    if valid.size == 0:
        return []

    pts = scan_to_points(r, b, x, y, heading_deg, max_range=max_range)
    beam_arc = np.radians(float(beam_res_deg)) * r[valid]

    groups: List[List[int]] = [[0]]
    for k in range(1, valid.size):
        # A beam without a return in between marks the edge of an object.
        contiguous = (valid[k] - valid[k - 1]) == 1
        gap = float(np.linalg.norm(pts[k] - pts[k - 1]))
        threshold = float(eps) + float(beam_arc[k])
        if contiguous and gap <= threshold:
            groups[-1].append(k)
        else:
            groups.append([k])

    # Join a cluster that was split at the first and last beam.
    if len(groups) > 1 and (valid[0] % len(r)) == 0 and (valid[-1] == len(r) - 1):
        gap = float(np.linalg.norm(pts[0] - pts[-1]))
        if gap <= float(eps) + float(beam_arc[-1]):
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    origin = np.array([float(x), float(y)])
    return [Cluster(pts[g].mean(axis=0), pts[g], origin)
            for g in groups if len(g) >= int(min_points)]


# --- Hull-fitted measurement -----------------------------------------------------------------
def hull_fit_centre(points, origin, *, length: float = None, breadth: float = None,
                    prior_axis_deg: Optional[float] = None,
                    step_deg: float = None, return_heading: bool = False):
    """Centre of a hull of known size fitted to the returns from its visible faces.

    The centroid of the returns lies up to half a hull length towards the own ship and moves as
    the view changes.  The orientation is the one that brings the returns closest to the edges
    of a rectangle (L-shape fit, Zhang et al., 2017).  Each side is then completed to `length`
    or `breadth` away from the sensor, since the unseen faces are the far ones.

    `prior_axis_deg` (the track's course) says which axis is the length.  Without it the longer
    side is taken, and None is returned when the cluster is too short to tell.  With
    `return_heading`, returns `(centre, heading)`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return None
    length = float(cfg.LOA if length is None else length)
    breadth = float(cfg.BREADTH if breadth is None else breadth)
    step = float(cfg.TRACK_FIT_STEP_DEG if step_deg is None else step_deg)
    origin = np.asarray(origin, dtype=np.float64)

    best_score, best_theta = -np.inf, 0.0
    for theta in np.radians(np.arange(0.0, 90.0, step)):
        e1 = np.array([np.cos(theta), np.sin(theta)])
        e2 = np.array([-np.sin(theta), np.cos(theta)])
        c1, c2 = pts @ e1, pts @ e2
        d1 = np.minimum(c1 - c1.min(), c1.max() - c1)
        d2 = np.minimum(c2 - c2.min(), c2.max() - c2)
        score = float(np.sum(1.0 / np.maximum(np.minimum(d1, d2), 0.01)))
        if score > best_score:
            best_score, best_theta = score, theta
    e1 = np.array([np.cos(best_theta), np.sin(best_theta)])
    e2 = np.array([-np.sin(best_theta), np.cos(best_theta)])
    ext1 = float(np.ptp(pts @ e1))
    ext2 = float(np.ptp(pts @ e2))

    if prior_axis_deg is not None:
        a = np.radians(float(prior_axis_deg))
        heading = np.array([np.sin(a), np.cos(a)])      # compass -> world
        length_axis_first = abs(float(heading @ e1)) >= abs(float(heading @ e2))
    else:
        if max(ext1, ext2) < breadth + float(cfg.TRACK_FIT_AMBIGUOUS_M):
            return None
        length_axis_first = ext1 >= ext2
    axes = ((e1, length), (e2, breadth)) if length_axis_first else ((e1, breadth), (e2, length))

    centre = np.zeros(2)
    tol = float(cfg.TRACK_FIT_FULL_EXTENT_TOL_M)
    ranges = np.linalg.norm(pts - origin, axis=1)
    clip_at = float(cfg.LIDAR_MIN_RANGE) + float(cfg.TRACK_FIT_DEAD_ZONE_TOL_M)
    for axis, size in axes:
        proj = pts @ axis
        lo, hi = float(proj.min()), float(proj.max())
        mid = 0.5 * (lo + hi)
        s = float(origin @ axis)
        # An end on the edge of the sensor's dead zone is not the end of the hull.
        lo_clipped = bool(np.min(ranges[proj <= lo + 0.05]) <= clip_at)
        hi_clipped = bool(np.min(ranges[proj >= hi - 0.05]) <= clip_at)
        if hi - lo >= size - tol and not (lo_clipped or hi_clipped):
            c = mid
        elif lo_clipped and not hi_clipped:
            c = hi - 0.5 * size
        elif hi_clipped and not lo_clipped:
            c = lo + 0.5 * size
        elif hi - lo >= size - tol:
            c = mid
        elif s <= mid:
            c = lo + 0.5 * size          # sensor on the low side: the unseen faces are high
        else:
            c = hi - 0.5 * size
        centre += c * axis
    if not return_heading:
        return centre
    # Heading of the length axis, pointed along the track's course.
    heading_deg = None
    if prior_axis_deg is not None:
        length_axis = axes[0][0] if axes[0][1] == length else axes[1][0]
        heading_deg = float(np.degrees(np.arctan2(length_axis[0], length_axis[1]))) % 360.0
        if abs(((heading_deg - float(prior_axis_deg)) + 180.0) % 360.0 - 180.0) > 90.0:
            heading_deg = (heading_deg + 180.0) % 360.0
    return centre, heading_deg


def cluster_scan(ranges, bearings_deg, x: float, y: float, heading_deg: float,
                 **kwargs) -> List[np.ndarray]:
    """`segment_scan`, but only the centroids."""
    return [c.centroid for c in segment_scan(ranges, bearings_deg, x, y, heading_deg, **kwargs)]


# --- Step 6 ----------------------------------------------------------------------------------
@dataclass
class ScanFrame:
    """One scan with the end point of every ray, for the free-space test.

    Built from the raw scan, facility walls included: a ray that ends on a wall has passed
    through everything in front of it.  A beam without a return says nothing, because the
    sensor also returns nothing for a surface inside its dead zone.
    """

    origin: np.ndarray
    heading_deg: float
    ranges: np.ndarray
    points: np.ndarray
    serial: int = 0
    max_range: float = cfg.LIDAR_RANGE

    @classmethod
    def from_scan(cls, ranges, bearings_deg, origin_xy, heading_deg: float, *,
                  max_range: float = cfg.LIDAR_RANGE) -> "ScanFrame":
        b = np.asarray(bearings_deg, dtype=np.float64)
        n = b.size
        # The beam lookup assumes that beam 0 points ahead and that bearings increase clockwise.
        assert abs(b[0]) < 1e-9 and abs(((b[1] - b[0]) % 360.0) - 360.0 / n) < 1e-9
        r = np.asarray(ranges, dtype=np.float64).copy()
        origin = np.asarray(origin_xy, dtype=np.float64)
        return cls(origin=origin, heading_deg=float(heading_deg), ranges=r,
                   points=scan_to_points(r, b, origin[0], origin[1], heading_deg,
                                         max_range=max_range),
                   serial=next(_next_scan_serial), max_range=float(max_range))

    def passes_through(self, points: np.ndarray, tol: float) -> np.ndarray:
        """True where the rays of this scan went at least `tol` beyond each point.

        The beam towards the point must have returned from beyond it.  The beams within `tol` to
        either side must not end short of it, so that a small pose error cannot make a ray graze
        past a corner.  Points inside the dead zone give False.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if pts.size == 0:
            return np.zeros(0, dtype=bool)
        n = self.ranges.size
        rel = pts - self.origin[None, :]
        rho = np.hypot(rel[:, 0], rel[:, 1])
        bearing = np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) - self.heading_deg
        idx = np.rint((bearing % 360.0) / (360.0 / n)).astype(np.int64) % n
        ok = rho >= cfg.LIDAR_MIN_RANGE
        centre = self.ranges[idx]
        ok &= (centre < self.max_range - 1e-6) & (centre > rho + float(tol))
        spread = np.degrees(np.arctan2(float(tol), np.maximum(rho, 1e-6)))
        half = np.clip(np.ceil(spread / (360.0 / n)), 1, _MAX_LATERAL_BEAMS).astype(np.int64)
        for k in range(1, int(half.max()) + 1):
            within = half >= k
            ok &= ~within | ((self.ranges[(idx + k) % n] > rho + float(tol))
                             & (self.ranges[(idx - k) % n] > rho + float(tol)))
        return ok

    def explains(self, points: np.ndarray, radius: float) -> np.ndarray:
        """True where this scan had a return within `radius` of each point."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if pts.size == 0 or self.points.size == 0:
            return np.zeros(len(pts), dtype=bool)
        lo = pts.min(axis=0) - radius
        hi = pts.max(axis=0) + radius
        near = self.points[np.all((self.points >= lo) & (self.points <= hi), axis=1)]
        if near.size == 0:
            return np.zeros(len(pts), dtype=bool)
        d2 = np.min(np.sum((pts[:, None, :] - near[None, :, :]) ** 2, axis=-1), axis=1)
        return d2 <= float(radius) ** 2


@dataclass
class MotionEvidence:
    """Points of a track that appeared or vacated over the window."""

    appear: int
    vacate: int
    compared: int

    @property
    def violations(self) -> int:
        return self.appear + self.vacate

    @property
    def moving(self) -> bool:
        return (self.violations >= cfg.MOTION_MIN_POINTS
                and self.violations >= cfg.MOTION_MIN_FRAC * max(self.compared, 1))


def motion_evidence(current_points: np.ndarray, current_scan: ScanFrame,
                    reference_points: np.ndarray, reference_scan: ScanFrame, *,
                    tol: float = cfg.MOTION_PASS_TOL_M,
                    explain: float = cfg.MOTION_EXPLAIN_M) -> MotionEvidence:
    """Count the points that appeared and vacated between two observations of a track."""
    cur = np.atleast_2d(np.asarray(current_points, dtype=np.float64))
    ref = np.atleast_2d(np.asarray(reference_points, dtype=np.float64))
    appear = vacate = 0
    if cur.size:
        appear = int(np.sum(reference_scan.passes_through(cur, tol)
                            & ~reference_scan.explains(cur, explain)))
    if ref.size:
        vacate = int(np.sum(current_scan.passes_through(ref, tol)
                            & ~current_scan.explains(ref, explain)))
    return MotionEvidence(appear, vacate, len(cur) + len(ref))


# --- Step 5 ----------------------------------------------------------------------------------
class Track:
    """One tracked object: a constant-velocity Kalman filter over [x, y, vx, vy].

    `slot` is the place of the track in the observation, kept until the track is lost.
    `max_coast` is the longest run of missed updates it survived.
    """

    def __init__(self, position, *, dt: float = cfg.UPDATE_RATE,
                 process_accel: float = cfg.KF_PROCESS_NOISE_ACCEL,
                 meas_noise: float = cfg.KF_MEAS_NOISE_POS) -> None:
        self.id = next(_next_track_id)
        self.dt = float(dt)
        self.q = float(process_accel) ** 2
        self.r = float(meas_noise) ** 2

        self.state = np.array([position[0], position[1], 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([self.r, self.r, cfg.KF_INIT_VEL_VAR, cfg.KF_INIT_VEL_VAR])

        self.hits = 1
        self.misses = 0
        self.max_coast = 0
        self.age = 1
        self.slot: Optional[int] = None
        # Error added to the velocity estimate, held for one step.
        self._vel_noise = np.zeros(2, dtype=np.float64)
        # Offset from the cluster's centroid to the centre of the fitted hull.
        self.fit_offset = np.zeros(2, dtype=np.float64)
        self.fit_offset_known = False
        # Latest hull fit, whichever measurement feeds the filter; None without a reliable one.
        self.last_fit_centre: Optional[np.ndarray] = None
        self.last_fit_heading_deg: Optional[float] = None

        # `history`: (scan number, returns) of the last detections in the window, oldest first.
        self.is_dynamic = False
        self._pending: Optional[bool] = None
        self._pending_steps = 0
        self.history: Deque[Tuple[int, np.ndarray]] = deque(maxlen=cfg.MOTION_WINDOW_STEPS)
        self.evidence_run = 0
        self.quiet_run = 0
        self.last_evidence: Optional[MotionEvidence] = None

    # -- accessors ---------------------------------------------------------
    @property
    def position(self) -> np.ndarray:
        return self.state[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.state[2:] + self._vel_noise

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def course_deg(self) -> float:
        """Compass course of the estimated velocity; 0 deg = +y, clockwise."""
        vx, vy = self.velocity
        return float(np.degrees(np.arctan2(vx, vy))) % 360.0

    @property
    def confirmed(self) -> bool:
        return self.hits >= cfg.TRACK_MIN_HITS

    # -- filter ------------------------------------------------------------
    def _matrices(self, dt: float):
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        # Piecewise-constant white acceleration.
        q = self.q * np.array([
            [dt ** 4 / 4, 0.0, dt ** 3 / 2, 0.0],
            [0.0, dt ** 4 / 4, 0.0, dt ** 3 / 2],
            [dt ** 3 / 2, 0.0, dt ** 2, 0.0],
            [0.0, dt ** 3 / 2, 0.0, dt ** 2],
        ])
        return f, q

    def predict(self, dt: Optional[float] = None) -> None:
        dt = self.dt if dt is None else float(dt)
        f, q = self._matrices(dt)
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + q
        self.age += 1

    def update(self, measurement) -> None:
        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1.0
        r = self.r * np.eye(2)

        innovation = np.asarray(measurement, dtype=np.float64) - h @ self.state
        s = h @ self.cov @ h.T + r
        gain = self.cov @ h.T @ np.linalg.inv(s)
        self.state = self.state + gain @ innovation
        self.cov = (np.eye(4) - gain @ h) @ self.cov

        self.hits += 1
        self.misses = 0

    def mark_missed(self) -> None:
        self.misses += 1
        self.max_coast = max(self.max_coast, self.misses)

    def set_velocity_noise(self, noise) -> None:
        """Add an error to the velocity estimate for this step (degradation study)."""
        self._vel_noise = np.asarray(noise, dtype=np.float64)

    # -- step 6 ------------------------------------------------------------
    def update_motion_class(self) -> None:
        """The "speed" classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`.

        Also used for detections that carry no returns.
        """
        speed = self.speed
        candidate = speed > cfg.DYNAMIC_SPEED_ON if not self.is_dynamic \
            else speed > cfg.DYNAMIC_SPEED_OFF

        if candidate == self.is_dynamic:
            self._pending = None
            self._pending_steps = 0
            return

        if self._pending == candidate:
            self._pending_steps += 1
        else:
            self._pending = candidate
            self._pending_steps = 1

        if self._pending_steps >= cfg.DYNAMIC_HOLD_STEPS:
            self.is_dynamic = candidate
            self._pending = None
            self._pending_steps = 0

    def apply_evidence(self, evidence: Optional[MotionEvidence]) -> None:
        """Label the track from the free-space evidence.

        It becomes dynamic after `DYNAMIC_PROMOTE_STEPS` updates in a row with motion, and static
        after `DYNAMIC_DEMOTE_STEPS` without.  None (a track too young to compare) changes nothing.
        """
        self.last_evidence = evidence
        if evidence is None:
            return
        if evidence.moving:
            self.evidence_run += 1
            self.quiet_run = 0
        else:
            self.quiet_run += 1
            self.evidence_run = 0
        if not self.is_dynamic and self.evidence_run >= cfg.DYNAMIC_PROMOTE_STEPS:
            self.is_dynamic = True
        elif self.is_dynamic and self.quiet_run >= cfg.DYNAMIC_DEMOTE_STEPS:
            self.is_dynamic = False


# --- Steps 3-6 -------------------------------------------------------------------------------
class Tracker:
    """Nearest-neighbour tracker for several targets.

    `dropout_p` (probability that a detection is missed) and `velocity_noise` (standard deviation
    of the error added to each velocity) are the perception errors of the degradation study.
    """

    def __init__(self, *, dt: float = cfg.UPDATE_RATE,
                 gate_dist: float = cfg.TRACK_GATE_DIST,
                 max_misses: int = cfg.TRACK_MAX_MISSES,
                 dropout_p: float = cfg.DETECTION_DROPOUT_P,
                 velocity_noise: float = cfg.TRACK_VELOCITY_NOISE,
                 classifier: str = cfg.MOTION_CLASSIFIER,
                 measurement: Optional[str] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        if classifier not in ("free_space", "speed"):
            raise ValueError(f"unknown motion classifier {classifier!r}")
        self.measurement = cfg.TRACK_MEASUREMENT if measurement is None else measurement
        if self.measurement not in ("centroid", "hull_fit"):
            raise ValueError(f"unknown track measurement {self.measurement!r}")
        self.dt = float(dt)
        self.gate_dist = float(gate_dist)
        self.max_misses = int(max_misses)
        self.dropout_p = float(dropout_p)
        self.velocity_noise = float(velocity_noise)
        self.classifier = classifier
        self.rng = rng if rng is not None else np.random.default_rng()
        self.tracks: List[Track] = []
        self.dropped_detections = 0
        self._scans: Deque[ScanFrame] = deque(maxlen=cfg.MOTION_WINDOW_STEPS + 1)

    def reset(self) -> None:
        self.tracks = []
        self.dropped_detections = 0
        self._scans.clear()

    def update(self, detections: Sequence, dt: Optional[float] = None, *,
               scan: Optional[ScanFrame] = None) -> List[Track]:
        """Advance one step with the detections of a scan, given in the world frame.

        `detections` are `Cluster`s or bare centroids.  The free-space test needs the returns of
        the clusters and this `scan`; without them the speed classifier is used.
        """
        dt = self.dt if dt is None else float(dt)
        detections = self._apply_dropout(detections)

        for track in self.tracks:
            track.predict(dt)

        matches, unmatched = self._associate(detections)
        matched_ids = {id(t) for t, _ in matches}
        for track, det in matches:
            fit = self._fit(det, track, with_heading=True)
            track.last_fit_centre, track.last_fit_heading_deg = fit if fit is not None else (None, None)
            track.update(self._measure(det, track, fitted=None if fit is None else fit[0]))
        for track in self.tracks:
            if id(track) not in matched_ids:
                track.mark_missed()
                track.last_fit_centre = track.last_fit_heading_deg = None

        use_space = self.classifier == "free_space" and scan is not None
        for track, det in matches:
            points = _points(det)
            if use_space and points is not None:
                track.apply_evidence(self._evidence(track, points, scan))
                track.history.append((scan.serial, points))

        for det in unmatched:
            fresh = Track(_centroid(det), dt=dt)
            if self.measurement == "hull_fit":
                fitted = self._fit(det, None)
                if fitted is not None:
                    fresh.fit_offset = fitted - _centroid(det)
                    fresh.fit_offset_known = True
                    fresh.state[:2] = fitted
            points = _points(det)
            if use_space and points is not None:
                fresh.history.append((scan.serial, points))
            self.tracks.append(fresh)

        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        for track in self.tracks:
            track.set_velocity_noise(self._draw_velocity_noise())
            if not use_space:
                track.update_motion_class()

        if scan is not None:
            self._scans.append(scan)
        return self.confirmed_tracks()

    def _evidence(self, track: Track, points: np.ndarray,
                  scan: ScanFrame) -> Optional[MotionEvidence]:
        """Compare a detection with the track's oldest observation inside the window."""
        if not track.history:
            return None
        serial, reference_points = track.history[0]
        reference = next((s for s in self._scans if s.serial == serial), None)
        if reference is None:
            return None
        return motion_evidence(points, scan, reference_points, reference)

    def _fit(self, detection, track: Optional[Track], *, with_heading: bool = False):
        """A reliable hull fit for a detection, or None.

        Returns the centre, or `(centre, heading)` with `with_heading`.
        """
        if not isinstance(detection, Cluster) or detection.origin is None \
                or len(detection.points) < int(cfg.TRACK_FIT_MIN_POINTS):
            return None
        prior = None
        if track is not None and track.hits >= 2 and track.speed > float(cfg.TRACK_FIT_PRIOR_SPEED):
            prior = track.course_deg
        return hull_fit_centre(detection.points, detection.origin, prior_axis_deg=prior,
                               return_heading=with_heading)

    def _measure(self, detection, track: Track, *, fitted: Optional[np.ndarray] = None) -> np.ndarray:
        """Position given to the Kalman filter for a matched detection.

        "centroid": the centroid.  "hull_fit": the centroid plus the track's offset to the fitted
        centre.  The offset is updated gradually, since using each fit directly makes the
        position jump whenever a distant cluster falls back to its centroid.
        """
        centroid = _centroid(detection)
        if self.measurement != "hull_fit":
            return centroid
        if fitted is not None:
            fresh = fitted - centroid
            gain = float(cfg.TRACK_FIT_OFFSET_GAIN) if track.fit_offset_known else 1.0
            track.fit_offset = (1.0 - gain) * track.fit_offset + gain * fresh
            track.fit_offset_known = True
        return centroid + track.fit_offset

    def _apply_dropout(self, detections):
        """Randomly discard detections (degradation study)."""
        found_detections = list(detections)
        if self.dropout_p <= 0.0 or not found_detections:
            return found_detections
        keep = self.rng.random(len(found_detections)) >= self.dropout_p
        self.dropped_detections += int(len(found_detections) - int(keep.sum()))
        return [d for d, k in zip(found_detections, keep) if k]

    def _draw_velocity_noise(self) -> np.ndarray:
        if self.velocity_noise <= 0.0:
            return np.zeros(2, dtype=np.float64)
        return self.rng.normal(0.0, self.velocity_noise, size=2)

    @property
    def max_coast(self) -> int:
        """Longest run of missed updates that any live track has survived."""
        return max((t.max_coast for t in self.tracks), default=0)

    def _associate(self, detections):
        """Greedy nearest-neighbour assignment of detections to tracks."""
        found_detections = list(detections)
        if not self.tracks or not found_detections:
            return [], found_detections

        centres = np.array([_centroid(d) for d in found_detections])
        cost = np.array([[float(np.linalg.norm(t.position - (c + t.fit_offset))) for c in centres]
                         for t in self.tracks])
        matches = []
        used_t, used_d = set(), set()

        order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
        for ti, di in order:
            ti, di = int(ti), int(di)
            if ti in used_t or di in used_d:
                continue
            if cost[ti, di] > self.gate_dist:
                break
            matches.append((self.tracks[ti], found_detections[di]))
            used_t.add(ti)
            used_d.add(di)

        unmatched = [d for i, d in enumerate(found_detections) if i not in used_d]
        return matches, unmatched

    def confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.confirmed]

    def dynamic_tracks(self) -> List[Track]:
        """Tracks that feed the target branch."""
        return [t for t in self.confirmed_tracks() if t.is_dynamic]

    def static_tracks(self) -> List[Track]:
        """Confirmed tracks that are not moving."""
        return [t for t in self.confirmed_tracks() if not t.is_dynamic]


def _centroid(detection) -> np.ndarray:
    if isinstance(detection, Cluster):
        return np.asarray(detection.centroid, dtype=np.float64)
    return np.asarray(detection, dtype=np.float64)


def _points(detection) -> Optional[np.ndarray]:
    return detection.points if isinstance(detection, Cluster) else None
