"""The target ship: hull, behaviour models and confinement to the channel.

| ID    | Behaviour                                       | Used in                 |
|-------|-------------------------------------------------|-------------------------|
| T-CV  | constant course and speed                       | training and evaluation |
| T-RE  | gives way or stands on by the COLREGs-VO rule   | evaluation              |
| T-NC1 | stands on when it should give way               | evaluation              |
| T-NC2 | turns to port in a head-on                      | evaluation              |
| T-NC3 | keeps to the wrong side of the channel          | evaluation              |
| T-VS  | constant course, one change of speed            | evaluation              |

Policies are trained against T-CV only, so that they do not learn to rely on the other vessel.

Targets stay inside the channel except in crossings: Rule 9(d) concerns vessels that cross a
narrow channel, and these are not users of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

import constants as cfg

# Behaviour identifiers
T_CV = "T-CV"
T_RE = "T-RE"
T_NC1 = "T-NC1"
T_NC2 = "T-NC2"
T_NC3 = "T-NC3"
T_VS = "T-VS"

BEHAVIOURS = (T_CV, T_RE, T_NC1, T_NC2, T_NC3, T_VS)
TRAINING_BEHAVIOURS = (T_CV,)
NON_COMPLIANT = (T_NC1, T_NC2, T_NC3)

# Classes whose target stays inside the channel
CONFINED_CLASSES = ("head_on", "overtaking", "being_overtaken", "null")
UNCONFINED_CLASSES = ("crossing",)                 # Rule 9(d)

# Outline of the hull about midships: x forward, y to starboard [m].  Own ship and target are the
# same class of vessel.
HULL_OFFSETS = (
    (0.865, 0.000), (0.780, 0.130), (0.600, 0.215), (0.250, 0.250),
    (-0.550, 0.250), (-0.865, 0.230), (-0.865, -0.230), (-0.550, -0.250),
    (0.250, -0.250), (0.600, -0.215), (0.780, -0.130),
)


def hull_polygon(x: float, y: float, heading_deg: float,
                 offsets: Sequence = HULL_OFFSETS) -> List[Tuple[float, float]]:
    """`HULL_OFFSETS` placed at a pose; heading 0 is +y, clockwise positive."""
    a = math.radians(float(heading_deg))
    sin_a, cos_a = math.sin(a), math.cos(a)
    return [(float(x) + fwd * sin_a + lat * cos_a,
             float(y) + fwd * cos_a - lat * sin_a)
            for fwd, lat in offsets]


# --- The target ------------------------------------------------------------------------------
@dataclass
class Target:
    """One target ship with a behaviour model."""

    x: float
    y: float
    heading: float                       # deg, compass
    speed: float                         # m/s
    behaviour: str = T_CV
    encounter_class: str = "null"
    confined: bool = True
    corridor: object = None              # set for confined targets
    # T-VS only: (time of the change [s], final speed [m/s], acceleration [m/s^2])
    speed_profile: Optional[Tuple[float, float, float]] = None
    # Field scenarios only: (xmin, xmax, ymin, ymax); a target about to leave it stops for good.
    stop_box: Optional[Tuple[float, float, float, float]] = None
    _stopped: bool = field(default=False, repr=False)

    # Latched on first engagement, for the reactive and non-compliant models.
    _reacted: bool = field(default=False, repr=False)
    _t: float = field(default=0.0, repr=False)
    # Set by `clamp_to_corridor` when the edge stops a target that has manoeuvred; it then keeps
    # the heading of the edge.
    _edge_hold: bool = field(default=False, repr=False)
    _course0: Optional[float] = field(default=None, repr=False)
    _plan_course: Optional[float] = field(default=None, repr=False)
    _next_plan: float = field(default=0.0, repr=False)
    _side_latched: bool = field(default=False, repr=False)

    @property
    def heading_deg(self) -> float:
        return float(self.heading)

    @property
    def velocity(self) -> np.ndarray:
        a = math.radians(self.heading)
        return np.array([self.speed * math.sin(a), self.speed * math.cos(a)])

    def hull(self) -> List[Tuple[float, float]]:
        return hull_polygon(self.x, self.y, self.heading)

    def step(self, dt: float, *, own=None) -> None:
        """Advance one step.  `own`, the own-ship state, is needed by the reactive models only."""
        self._t += float(dt)
        if self._stopped:
            return
        if self.speed_profile is not None:
            self._vary_speed(dt)
        if self.behaviour != T_CV and own is not None:
            self._react(dt, own)

        v = self.velocity
        nx, ny = self.x + float(v[0]) * dt, self.y + float(v[1]) * dt
        if self.stop_box is not None:
            x0, x1, y0, y1 = self.stop_box
            xs, ys = zip(*hull_polygon(nx, ny, self.heading))
            if min(xs) < x0 or max(xs) > x1 or min(ys) < y0 or max(ys) > y1:
                self.speed, self._stopped = 0.0, True
                return
        self.x, self.y = nx, ny

    def _react(self, dt: float, own) -> None:
        """Behaviours other than constant velocity.

        T-NC3 is not here: it starts on the wrong side of the channel and holds its course.
        """
        if self.behaviour in (T_NC1, T_NC3, T_VS):
            return                        # holds course; T-VS varies speed only
        if self.behaviour == T_RE:
            self._react_vo(dt, own)
            return

        import cpa_cri as cc
        p_os = (float(own["x"]), float(own["y"]))
        p_ts = (self.x, self.y)
        dcpa, tcpa = cc.cpa(p_os, own["velocity"], p_ts, self.velocity)

        engaged = 0.0 < tcpa < cfg.T_ENGAGE and dcpa < cfg.KAPPA_ENG * 2.0 * cfg.DOMAIN_LATERAL
        if not engaged:
            return

        if self.behaviour == T_NC2:
            # Turns to port in a head-on, the classic violation of Rule 14.
            if self.encounter_class == "head_on" and not self._edge_hold:
                self._turn(-TURN_RATE_DPS * dt)
                self._reacted = True
            return

    def _vary_speed(self, dt: float) -> None:
        """T-VS: keep the speed until the time of the change, then approach the final speed."""
        t_change, v_final, accel = (float(v) for v in self.speed_profile)
        if self._t < t_change:
            return
        step = float(accel) * float(dt)
        gap = v_final - self.speed
        self.speed = v_final if abs(gap) <= step else self.speed + math.copysign(step, gap)

    def _react_vo(self, dt: float, own) -> None:
        """T-RE: the COLREGs-VO rule, applied from the target's side.

        At every decision the target classifies the encounter with the own ship as its traffic and
        takes the course that `colregs_vo.select_velocity` picks at its own speed.  It returns to
        its course once the pass is clear.  Unlike the comparator, the side to pass on is held
        until the vessels stop closing, and the clearance is `TARGET_RE_HARD_GAP_M`.  It ignores
        static panels, and stops manoeuvring at the channel's edge.
        """
        import constant_temp as ct
        from classical import colregs_vo as kvo
        if self._course0 is None:
            self._course0 = float(self.heading)
        if self._plan_course is None or self._t + 1e-9 >= self._next_plan:
            self._next_plan = self._t + cfg.UPDATE_RATE
            p = np.array([self.x, self.y])
            h = math.radians(self.heading)
            p_own = np.array([float(own["x"]), float(own["y"])])
            v_own = np.asarray(own["velocity"], dtype=float)
            h_own = math.radians(float(own["heading"]))
            cls = kvo.classify(p, h, self.speed, p_own, v_own, h_own)
            other = kvo.Target(p_own, v_own, h_own, cls)
            # Once the encounter is live, keep to the side until past and clear (Rule 8(d)).
            closing, live = kvo.encounter_state(other, p, self.velocity)
            self._side_latched = closing and (live or self._side_latched)
            prev = None if self._plan_course is None else math.radians(self._plan_course)
            choice = kvo.select_velocity(p, h, self.speed, math.radians(self._course0), self.speed,
                                         [other], prev_course=prev, speed_fractions=(1.0,),
                                         side_live=self._side_latched,
                                         hard_gap=ct.TARGET_RE_HARD_GAP_M)
            self._plan_course = math.degrees(choice.course) % 360.0
            if abs(_wrap(self._plan_course - self._course0)) > 1.0:
                self._reacted = True
        if self._edge_hold:
            return                        # the fairway edge ended the manoeuvre
        delta = _wrap(self._plan_course - self.heading)
        self._turn(max(-TURN_RATE_DPS * dt, min(TURN_RATE_DPS * dt, delta)))

    def _turn(self, delta_deg: float) -> None:
        self.heading = (self.heading + float(delta_deg)) % 360.0


def _wrap(deg: float) -> float:
    return (float(deg) + 180.0) % 360.0 - 180.0


# Turn rate of the reactive target
TURN_RATE_DPS = 8.0                      # [deg/s], provisional


# --- Confinement -----------------------------------------------------------------------------
def is_confined(encounter_class: str) -> bool:
    """Does this class keep the target inside the channel?"""
    return str(encounter_class) not in UNCONFINED_CLASSES


def confinement_violation(target: Target, corridor,
                          polygon=None) -> Optional[float]:
    """How far a confined target is outside its channel [m]; None if inside or unconfined."""
    if not target.confined or corridor is None:
        return None
    import boundary_raycast as br
    # Pass the polygon when available.  `Corridor.polygon()` rebuilds the
    # outline from 500 stations on every call, and testing the 11 hull vertices
    # one call at a time multiplied that: together they were 40 % of every
    # environment step, the single largest cost in the simulator.
    poly = corridor.polygon() if polygon is None else polygon
    hull = np.asarray(target.hull(), dtype=float)
    inside = np.asarray(br.points_in_polygon(hull[:, 0], hull[:, 1], poly), dtype=bool)
    if inside.all():
        return None
    outside = hull[~inside]
    dist = br.points_boundary_distance(outside[:, 0], outside[:, 1], poly)
    return float(np.max(dist))


def clamp_to_corridor(target: Target, corridor, polygon=None) -> None:
    """Keep a confined target inside the channel by turning it towards the channel's direction."""
    if not target.confined or corridor is None:
        return
    if confinement_violation(target, corridor, polygon) is None:
        return

    # Nearest centreline station, then adopt its tangent direction.
    violation = confinement_violation(target, corridor, polygon)
    if target._reacted:
        target._edge_hold = True         # the manoeuvre has used up the room
    deltas = corridor.centre - np.array([target.x, target.y])
    index = int(np.argmin(np.einsum("ij,ij->i", deltas, deltas)))
    tangent = corridor.tangent(index)
    along = math.degrees(math.atan2(float(tangent[0]), float(tangent[1])))
    # A target running *against* the channel keeps its own sense of direction.
    if abs(((target.heading - along + 180.0) % 360.0) - 180.0) > 90.0:
        along = (along + 180.0) % 360.0
    target.heading = along
    # Move inward only as far as needed, so that the target keeps its lateral position.
    toward_centre = deltas[index]        # from the target to the centre station
    normal = np.array([-float(tangent[1]), float(tangent[0])])
    lateral = float(np.dot(toward_centre, normal))
    shift = min(abs(lateral), float(violation or 0.0) + 0.1)
    target.x += float(normal[0]) * math.copysign(shift, lateral)
    target.y += float(normal[1]) * math.copysign(shift, lateral)
