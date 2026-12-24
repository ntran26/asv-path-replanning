"""Propulsion stages: how far the policy's throttle may move the propeller speed.

`ASVLidarEnv.step` reads the propeller settings from `constants` at every step, so
`apply_stage` takes effect at once, in the process that calls it.  Stages 1 to 4 are
`constants.RPM_STAGES`; stage 0 holds the cruise speed and ignores the throttle.
"""
from __future__ import annotations

from typing import Dict, Tuple

import constants as cfg

PROPULSION_STAGE = 4                # Paper 3: from stopped to twice the cruise speed
STAGE_0 = tuple(rpm * cfg.CRUISE_RPM / 12.0 for rpm in (3.0, 9.0, 15.0))


def stage_params(stage: int) -> Tuple[float, float, float]:
    """(RPM_DELTA, RPM_FLOOR, RPM_CEIL) of a propulsion stage."""
    return STAGE_0 if stage == 0 else cfg.RPM_STAGES[int(stage)]


def apply_stage(stage: int) -> Dict[str, float]:
    """Set the propeller limits of this process."""
    stage = int(stage)
    cfg.RPM_STAGE, cfg.FIXED_RPM = stage, stage == 0
    cfg.RPM_DELTA, cfg.RPM_FLOOR, cfg.RPM_CEIL = stage_params(stage)
    return {"stage": stage, "fixed_rpm": cfg.FIXED_RPM,
            "delta": cfg.RPM_DELTA, "floor": cfg.RPM_FLOOR, "ceil": cfg.RPM_CEIL}
