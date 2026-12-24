"""Emergency stop (Rule 8(e)): reverse thrust as a latched manoeuvre, not as an action.

    IDLE --request--> BRAKING   S2 = -100 until speed <= stop_speed (or max_brake_s)
                      HOLDING   S2 = 0 for at least min_hold_s
                      IDLE      once the danger has passed, or after max_hold_s

The policy commands forward thrust only.  This module does not import the simulator, so that the
vessel's bridge runs the same code.  `stop_speed` is not zero, because the speed on the vessel is an
estimate with noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

IDLE = "idle"
BRAKING = "braking"
HOLDING = "holding"

S2_FULL_ASTERN = -100.0
S2_STOP = 0.0


@dataclass
class StopEvent:
    """One completed or in-progress stop, for metrics and the panel."""

    reason: str
    t_request: float
    speed_at_request: float
    t_stopped: Optional[float] = None       # speed first <= stop_speed
    t_released: Optional[float] = None
    distance_braking_m: float = 0.0         # travelled from request to stopped
    gave_up: bool = False                   # braking timed out

    @property
    def time_to_stop_s(self) -> Optional[float]:
        if self.t_stopped is None:
            return None
        return self.t_stopped - self.t_request


@dataclass
class EmergencyStop:
    """The stop latch.  Call `update` once per control step."""

    stop_speed: float = 0.05
    min_hold_s: float = 2.0
    max_hold_s: float = 10.0
    max_brake_s: float = 8.0

    state: str = IDLE
    events: List[StopEvent] = field(default_factory=list)
    _t_state: float = 0.0

    def reset(self) -> None:
        self.state = IDLE
        self.events = []
        self._t_state = 0.0

    @property
    def active(self) -> bool:
        return self.state != IDLE

    @property
    def current(self) -> Optional[StopEvent]:
        return self.events[-1] if self.events and self.state != IDLE else None

    def request(self, reason: str, t: float, speed: float) -> bool:
        """Ask for a stop; True if a new one started.  Ignored while already stopping."""
        if self.state != IDLE:
            return False
        self.state = BRAKING
        self._t_state = 0.0
        self.events.append(StopEvent(reason=str(reason), t_request=float(t),
                                     speed_at_request=float(speed)))
        return True

    def update(self, *, t: float, dt: float, speed: float,
               distance_step_m: float = 0.0,
               release_ok: bool = False) -> Optional[float]:
        """Advance one step; returns the propulsion command S2, or None while idle."""
        self._t_state += float(dt)
        event = self.current

        if self.state == BRAKING:
            event.distance_braking_m += float(distance_step_m)
            if speed <= self.stop_speed:
                event.t_stopped = float(t)
                self._enter(HOLDING)
            elif self._t_state >= self.max_brake_s:
                event.gave_up = True
                self._enter(HOLDING)

        elif self.state == HOLDING:
            held = self._t_state
            if (held >= self.min_hold_s and release_ok) or held >= self.max_hold_s:
                event.t_released = float(t)
                self._enter(IDLE)
                return None

        if self.state == BRAKING:
            return S2_FULL_ASTERN
        if self.state == HOLDING:
            return S2_STOP
        return None

    def _enter(self, state: str) -> None:
        self.state = state
        self._t_state = 0.0


def s2_to_rpm(s2: float, rpm_max: float = 24.0, s2_max: float = 100.0) -> float:
    """Propulsion command S2 [%] on the simulator's RPM scale: -100 is -24."""
    return float(s2) / float(s2_max) * float(rpm_max)


def rpm_to_s2(rpm: float, rpm_max: float = 24.0, s2_max: float = 100.0) -> float:
    return float(rpm) / float(rpm_max) * float(s2_max)


# --- When to stop, and when the danger has passed --------------------------------------------
# Duck-typed over anything carrying the `EncounterContext` fields, so this stays
# importable by the bridge without the simulator.

def stop_required(contexts) -> Optional[str]:
    """The reason to stop, or None.

    Stops only when a give-way encounter is about to end in a collision (`in_extremis`), there is
    no room for the required turn, and the target would pass clear of the stopped ship.  It does
    not stop in front of an overtaking vessel, and it uses perceived values only.
    """
    for ctx in contexts:
        if (getattr(ctx, "engaged", False) and getattr(ctx, "gives_way", False)
                and getattr(ctx, "in_extremis", False)
                and not getattr(ctx, "turn_admissible", True)
                and getattr(ctx, "stop_clears", True)):
            return (f"8(e) in extremis: {ctx.cls}, compliant alteration "
                    f"inadmissible (DCPA {ctx.dcpa:.2f} m, TCPA {ctx.tcpa:.1f} s)")
    return None


def danger_passed(contexts) -> bool:
    """True when no active encounter is still close and closing."""
    return not any(getattr(ctx, "engaged", False) and getattr(ctx, "in_extremis", False)
                   and getattr(ctx, "tcpa", -1.0) >= 0.0 for ctx in contexts)

