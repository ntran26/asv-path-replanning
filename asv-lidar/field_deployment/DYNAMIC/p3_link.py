"""
Two parts of the telemetry link the Paper 3 bridge keeps from the July 2026 bridge.

    PoseSync               pairs each LiDAR frame with its own pose line before the policy sees it
    apply_emergency_stop   runs the operator's stop latch for one frame

Both are copied unchanged from `../STATIC/udp_live_rl.py` (the July bridge, kept there as flown),
so `udp_live_p3.py` no longer imports the July bridge and its display, model and test-case
modules.  The stop latch itself is the simulator's `emergency_stop.py`, imported from
`static_dynamic_obstacles/src/`, the one implementation training and the vessel share.

Standard library, numpy and `emergency_stop` only.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from typing import Optional, Tuple

import numpy as np

# The stop latch is imported from the simulator's source, not copied: it has no
# simulator dependency, and one implementation is the only way the stop a policy
# was trained around is the stop the vessel performs.  Appended to the path, so
# every module of this directory keeps precedence.
_SIM_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", "static_dynamic_obstacles", "src"))
if _SIM_SRC not in sys.path:
    sys.path.append(_SIM_SRC)
import emergency_stop as estop_mod  # noqa: E402

S2_MAX_CMD = 100.0    # policy propulsion command S2 range: 0-100 (forward only)
S2_ESTOP_FLOOR = estop_mod.S2_FULL_ASTERN        # -100

# Pose/LiDAR pairing.  Telemetry sends one pose line and one LiDAR line per
# 0.5 s cycle, stamped a few milliseconds apart and arriving in either order;
# the previous cycle's pose is 0.5 s off.  0.1 s separates the two with margin.
POSE_MATCH_S = 0.10
# Wall time a frame may wait for its pose line before it is used with the
# latched pose and counted stale -- a lost pose line costs one stale frame, not
# a stalled controller.
POSE_WAIT_S = 0.30


class PoseSync:
    """Pair each LiDAR frame with its own pose line before the policy sees it.

    `BluefinStreamDecoder` emits a frame on the LiDAR line with whatever pose
    it last latched.  Telemetry sends the cycle's pose line a few milliseconds
    before or after the LiDAR line, so on the cycles where it came second -- 443
    of 1,085 in July (`bluefin/REVIEW.md` §3.4) -- the policy acted on the
    previous cycle's pose, 0.5 s old.

    This holds a frame until a pose line stamped within `match_s` of it has
    arrived, then gives the frame that pose and its velocity.  A frame still
    waiting after `wait_s` of wall time is released with the latched pose and
    counted stale; a newer LiDAR frame supersedes a held one.  With
    `enabled=False` frames pass straight through, as before, and are still
    counted, so the two modes can be compared from the logs.
    """

    def __init__(self, decoder, *, enabled: bool = True,
                 match_s: float = POSE_MATCH_S, wait_s: float = POSE_WAIT_S) -> None:
        self.decoder = decoder
        self.enabled = bool(enabled)
        self.match_s = float(match_s)
        self.wait_s = float(wait_s)
        self._pending = None
        self._pending_since = 0.0
        self.released = 0
        self.stale = 0
        self.superseded = 0
        self.last_fresh = True
        self.last_wait_s = 0.0
        self.last_pose_age_s = 0.0

    def _matches(self, frame) -> bool:
        t_pose = self.decoder._last_pose_t
        return t_pose is not None and abs(t_pose - frame.t_sec) <= self.match_s

    def _with_latest_pose(self, frame):
        x, y, yaw = self.decoder._last_pose
        vx, vy, spd, u, v, r = self.decoder._last_vel
        return dataclasses.replace(frame, x_m=x, y_m=y, yaw_deg=yaw, vx_mps=vx,
                                   vy_mps=vy, speed_mps=spd, u_body_mps=u,
                                   v_body_mps=v, yaw_rate=r)

    def _account(self, frame, since: float, now: float, fresh: bool):
        self.released += 1
        self.stale += int(not fresh)
        self.last_fresh = bool(fresh)
        self.last_wait_s = max(0.0, float(now) - float(since))
        t_pose = self.decoder._last_pose_t
        self.last_pose_age_s = float(frame.t_sec - t_pose) if t_pose is not None else float("nan")
        return frame

    def push(self, line: str, now: float):
        """Feed one telemetry line.  Returns a frame ready for the policy, or None."""
        pose_before = self.decoder._last_pose_t
        frame = self.decoder.feed(line)

        if not self.enabled:
            return None if frame is None else self._account(frame, now, now, self._matches(frame))

        if frame is not None:
            if self._pending is not None:
                self.superseded += 1
                self._pending = None
            if self._matches(frame):
                return self._account(frame, now, now, True)
            self._pending, self._pending_since = frame, float(now)
            return None

        if self._pending is None:
            return None
        if self.decoder._last_pose_t != pose_before and self._matches(self._pending):
            held, since, self._pending = self._pending, self._pending_since, None
            return self._account(self._with_latest_pose(held), since, now, True)
        if float(now) - self._pending_since >= self.wait_s:
            held, since, self._pending = self._pending, self._pending_since, None
            return self._account(held, since, now, False)
        return None


def apply_emergency_stop(latch, policy_s2: float, *, t: float, dt: float, u: float,
                         request: Optional[str] = None,
                         release: bool = False) -> Tuple[float, str]:
    """Run the stop latch for one frame.  Returns (S2 to transmit, latch state).

    `u` is **signed** surge from the decoder (`u_body_mps`), not speed over
    ground: astern motion must read as stopped-or-less, or a latch reading the
    unsigned speed would keep commanding full astern while the vessel gathers
    sternway.  With the latch idle the policy's command passes through,
    clipped to the forward range exactly as before.
    """
    if request is not None:
        latch.request(request, t=t, speed=u)
    override = latch.update(t=t, dt=dt, speed=u, release_ok=bool(release))
    if override is None:
        return float(np.clip(policy_s2, 0.0, S2_MAX_CMD)), latch.state
    return float(np.clip(override, S2_ESTOP_FLOOR, S2_MAX_CMD)), latch.state
