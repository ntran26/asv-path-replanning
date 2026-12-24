"""The own ship: manoeuvring model identified from field logs.

    model = ShipModel()
    dx, dy, heading_deg, yaw_rate_degps = model.update(rpm, rudder_percent, dt)

The model and its parameters are imported from `../bluefin/`.  This wrapper adds

1. sub-steps of at most `SUB_DT`, which the integration needs;
2. braking with reverse thrust, which the identified model does not have: a negative command sets
   the thrust to zero and removes surge momentum with `REVERSE_THRUST_EFFICIENCY * T(|rpm|)`;
3. cached parameter arrays, for speed.

Forward motion is identical to `bluefin/ship_model_v3.ShipModel`.  The vessel never moves astern:
surge speed stops at zero.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_BLUEFIN_DIR = Path(__file__).resolve().parent.parent / "bluefin"
if str(_BLUEFIN_DIR) not in sys.path:
    # Appended, not prepended: `src/` and the standard library keep precedence,
    # and the assertion below catches any other module named `dynamics` that
    # would otherwise win silently.
    sys.path.append(str(_BLUEFIN_DIR))

import dynamics as dyn  # noqa: E402
import ship_model_v3 as _v3  # noqa: E402

if Path(dyn.__file__).resolve().parent != _BLUEFIN_DIR:
    raise ImportError(
        f"`dynamics` resolved to {dyn.__file__}, not the identified model in "
        f"{_BLUEFIN_DIR}. Another module named `dynamics` is shadowing it.")

# --- Geometry, from the identified model -----------------------------------------------------
VESSEL_LENGTH = dyn.VESSEL_LENGTH
VESSEL_WIDTH = dyn.VESSEL_WIDTH
HULL_MARGIN = dyn.HULL_MARGIN
LIDAR_OFFSET_M = dyn.LIDAR_OFFSET_M
MASS = dyn.MASS
M11 = dyn.M11                           # surge mass including added mass

# --- Actuation -------------------------------------------------------------------------------
MAX_RUD_ANGLE = dyn.MAX_RUD_ANGLE_DEG   # 40 deg

# Rate limit of the bridge on the rudder command; 50 %/s of 40 deg is 20 deg/s.
COMMAND_RATE_PCT_S = 50.0
MAX_RUD_RATE_DPS = COMMAND_RATE_PCT_S / 100.0 * MAX_RUD_ANGLE     # 20 deg/s

# Reverse thrust as a share of the forward thrust at the same command.  Assumed: fixed-pitch
# propellers typically give 0.5-0.7 astern.
REVERSE_THRUST_EFFICIENCY = 0.5

SUB_DT = 0.05                            # largest integration step [s]

# --- Identified parameters, re-exported ------------------------------------------------------
IDENTIFIED: Dict[str, float] = dict(_v3.IDENTIFIED)
BOOTSTRAP = _v3.BOOTSTRAP
sample_params = _v3.sample_params


def forward_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   u: float = 0.0) -> float:
    """Identified forward thrust at a command, newtons (zero for rpm <= 0)."""
    p = IDENTIFIED if params is None else params
    pa = {k: np.array([float(v)]) for k, v in p.items()}
    return float(dyn.thrust(np.array([float(rpm)]), np.array([float(u)]), pa)[0])


def braking_thrust(rpm: float, params: Optional[Dict[str, float]] = None,
                   efficiency: float = REVERSE_THRUST_EFFICIENCY) -> float:
    """Reverse thrust at a negative command [N], from the forward law and the reverse efficiency."""
    if rpm >= 0.0:
        return 0.0
    return float(efficiency) * forward_thrust(abs(rpm), params, u=0.0)


def steady_speed(rpm: float, params: Optional[Dict[str, float]] = None) -> float:
    """Steady speed on a straight course at a command [m/s], from thrust = drag."""
    p = IDENTIFIED if params is None else params
    if rpm <= 0.0:
        return 0.0
    lo, hi = 0.0, float(dyn.MAX_SURGE_SPEED)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        net = forward_thrust(rpm, p, u=mid) - float(p["X_uu"]) * mid * mid
        lo, hi = (mid, hi) if net > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


class ShipModel:
    """The identified 3-DOF model with substepping and reverse braking."""

    def __init__(self, params: Optional[Dict[str, float]] = None, *,
                 sub_dt: float = SUB_DT,
                 reverse_efficiency: float = REVERSE_THRUST_EFFICIENCY) -> None:
        self.sub_dt = float(sub_dt)
        self.reverse_efficiency = float(reverse_efficiency)
        self.set_params(IDENTIFIED if params is None else params)
        self.reset()

    # -- parameters ---------------------------------------------------------
    def set_params(self, params: Dict[str, float]) -> None:
        """Take over a parameter set and clear the rudder delay line, whose length depends on it."""
        self.p = {k: float(v) for k, v in params.items()}
        self._pa = {k: np.array([v]) for k, v in self.p.items()}
        self._cmd_buf = deque()
        self._buf_dt = None

    # -- state --------------------------------------------------------------
    def reset(self) -> None:
        self._s = np.zeros((7, 1))
        self._cmd_buf = deque()
        self._buf_dt = None
        self.last_braking_force = 0.0
        self.last_astern_impulse = 0.0

    @property
    def u(self) -> float:
        """Surge velocity [m/s]."""
        return float(self._s[0, 0])

    @property
    def v(self) -> float:
        """Sway velocity [m/s]."""
        return float(self._s[1, 0])

    @property
    def yaw_rate(self) -> float:
        """Yaw rate [rad/s]."""
        return float(self._s[2, 0])

    @property
    def heading_deg(self) -> float:
        return math.degrees(float(self._s[3, 0])) % 360.0

    @property
    def rudder_deg(self) -> float:
        return math.degrees(float(self._s[4, 0]))

    def state_dict(self) -> Dict[str, float]:
        return {
            "u_body_mps": self.u,
            "v_body_mps": self.v,
            "yaw_rate_radps": self.yaw_rate,
            "yaw_rate_degps": math.degrees(self.yaw_rate),
            "heading_deg": self.heading_deg,
            "rudder_deg": self.rudder_deg,
            "x_m": float(self._s[5, 0]),
            "y_m": float(self._s[6, 0]),
            "speed_mps": math.hypot(self.u, self.v),
        }

    # -- actuator delay -----------------------------------------------------
    def _delayed_command(self, delta_cmd: float, dt: float) -> float:
        """Pure delay of the rudder command, as in `ship_model_v3.ShipModel`."""
        n = int(round(self.p["rud_delay"] / max(dt, 1e-6)))
        if self._buf_dt != dt:
            self._cmd_buf = deque([delta_cmd] * max(n, 0), maxlen=max(n, 1))
            self._buf_dt = dt
        if n <= 0:
            return delta_cmd
        out = self._cmd_buf[0] if len(self._cmd_buf) == self._cmd_buf.maxlen else delta_cmd
        self._cmd_buf.append(delta_cmd)
        return out

    # -- integration --------------------------------------------------------
    def update(self, rpm: float, rud: float, dt: float) -> Tuple[float, float, float, float]:
        """Advance `dt` seconds; return (dx, dy, heading_deg, yaw_rate_degps)."""
        if dt <= 0.0:
            raise ValueError("dt must be > 0")

        n = max(1, int(math.ceil(float(dt) / self.sub_dt - 1e-9)))
        h = float(dt) / n
        x_prev, y_prev = float(self._s[5, 0]), float(self._s[6, 0])

        # simulator percent -> transmitted convention -> angle (see dynamics.py)
        delta_cmd = float(dyn.cmd_percent_to_angle(np.array([-float(rud)]))[0])
        rpm_arr = np.array([float(rpm)])
        self.last_braking_force = braking_thrust(float(rpm), self.p,
                                                 self.reverse_efficiency)
        # Impulse of the reverse thrust after the vessel has stopped, which would drive it astern.
        self.last_astern_impulse = 0.0

        for _ in range(n):
            delayed = self._delayed_command(delta_cmd, h)
            self._s = dyn.rk4_step(self._s, rpm_arr, np.array([delayed]), self._pa, h)
            force = self.last_braking_force
            if force > 0.0:
                u = float(self._s[0, 0])
                decel = force / M11
                if u > 0.0:
                    self._s[0, 0] = max(0.0, u - decel * h)
                    if u < decel * h:
                        self.last_astern_impulse += force * (h - u / decel)
                else:
                    self.last_astern_impulse += force * h

        return (float(self._s[5, 0]) - x_prev,
                float(self._s[6, 0]) - y_prev,
                self.heading_deg,
                math.degrees(float(self._s[2, 0])))
