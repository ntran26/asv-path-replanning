"""baseline-v3, the formulation of the paper: baseline-v2 with coupled layouts in training.

An overlay on `constants.py`: `apply(cfg)` installs it in a process that trains or evaluates it
(`--config configs/baseline_v3.json`).  Reward, observation, vessel model and learners are those of
baseline-v2; only the curriculum after stage 4 and the validation set differ.

| Stage | From    | Change                                                                       |
|-------|---------|------------------------------------------------------------------------------|
| 1-4   | 0       | none                                                                         |
| 5     | 1.00 M  | more episodes with three panels                                              |
| 6     | 1.50 M  | half the panel-free zone around the CPA; 25 % field layouts                  |
| 7     | 2.00 M  | no panel-free zone; 45 % field layouts, 30 % of targets change speed         |

Of the field layouts, `NEAR_SHARE` are near a test layout (`field_training.sample_near_layout`).
From stage 6, an episode with a target must also have a collision-free trajectory in space and time
(`feasibility_st.py`).

The validation set (`development` in the code) adds 150 field episodes to the 120 of baseline-v2,
from seeds that training never uses.  The checkpoint with the best goal rate - 2 x collision rate
over all 270 is kept.
"""
from __future__ import annotations

import copy
from typing import Dict, List

ID = "baseline-v3"
REVISION = "3.1"                        # 3.1: near-deployment layouts (training and dev)

TIMESTEPS = 2_500_000
STAGE_FRACTIONS = ((0.000, 1), (0.064, 2), (0.144, 3), (0.256, 4), (0.400, 5), (0.600, 6), (0.800, 7))

CLUTTER_WEIGHTS_5 = {0: 0.10, 1: 0.20, 2: 0.30, 3: 0.40}
CLUTTER_WEIGHTS_67 = {1: 0.20, 2: 0.30, 3: 0.50}
FIELD_WEIGHTS = {"NT": 0.20, "HO": 0.20, "CRP": 0.15, "CRS": 0.15, "OT": 0.15, "BO": 0.15}
NEAR_SHARE = 0.30                       # of field layouts: near a deployment layout

STAGE_OVERRIDES: Dict[int, dict] = {
    5: {"clutter": (0, 3), "clutter_weights": CLUTTER_WEIGHTS_5},
    6: {"clutter": (1, 3), "clutter_weights": CLUTTER_WEIGHTS_67, "cpa_guard": 0.20,
        "field_share": 0.25, "field_weights": FIELD_WEIGHTS, "field_varying_share": 0.0,
        "field_near_share": NEAR_SHARE, "st_feasibility": True},
    7: {"clutter": (1, 3), "clutter_weights": CLUTTER_WEIGHTS_67, "cpa_guard": 0.0,
        "field_share": 0.45, "field_weights": FIELD_WEIGHTS, "field_varying_share": 0.30,
        "field_near_share": NEAR_SHARE, "st_feasibility": True},
}
FIELD_PREFETCH = 6
ST_MAX_REDRAWS = 30

# Development set (v3 field part).
DEV_SEED_BASE = 360_000
DEV_NO_TARGET = 20
DEV_PER_ENCOUNTER_CV = 20
DEV_PER_ENCOUNTER_VS = 6
DEV_NEAR_PER_TEN = 3                    # of each dev block, items i with i % 10 < 3


def stages(cfg) -> Dict[int, dict]:
    """v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built
    on v2's stage 5)."""
    out = copy.deepcopy(cfg.CURRICULUM_STAGES)
    stage5_base = copy.deepcopy(out[5])
    for k, extra in STAGE_OVERRIDES.items():
        out[k] = {**(copy.deepcopy(out.get(k, stage5_base))), **copy.deepcopy(extra)}
    return out


def apply(cfg) -> None:
    """Install the overlay in this process's `constants` module (idempotent)."""
    if getattr(cfg, "FORMULATION_OVERLAY", None) == ID:
        return
    cfg.CURRICULUM_STAGES = stages(cfg)
    cfg.CURRICULUM_STAGE_FRACTIONS = STAGE_FRACTIONS
    cfg.FIELD_PREFETCH = FIELD_PREFETCH             # read by env.set_scenario_stage
    cfg.ST_MAX_REDRAWS = ST_MAX_REDRAWS             # read by env._load_generated
    cfg.FORMULATION_OVERLAY = ID


def snapshot() -> dict:
    """What the frozen config records for the overlay (digest-bearing)."""
    import field_training as ft
    return {"id": ID, "revision": REVISION, "timesteps": TIMESTEPS,
            "stage_fractions": [list(x) for x in STAGE_FRACTIONS],
            "stage_overrides": {str(k): {kk: (list(v) if isinstance(v, tuple) else v)
                                         for kk, v in d.items()} for k, d in STAGE_OVERRIDES.items()},
            "field_prefetch": FIELD_PREFETCH, "st_max_redraws": ST_MAX_REDRAWS,
            "dev": {"seed_base": DEV_SEED_BASE, "no_target": DEV_NO_TARGET,
                    "per_encounter_cv": DEV_PER_ENCOUNTER_CV, "per_encounter_vs": DEV_PER_ENCOUNTER_VS,
                    "near_per_ten": DEV_NEAR_PER_TEN},
            "near_layouts": {"panel_shift_m": list(ft.NEAR_PANEL_SHIFT_M), "end_shift_m": ft.NEAR_END_SHIFT_M,
                             "distance_m": list(ft.NEAR_DISTANCE_M)}}


def field_development_set() -> List:
    """The v3 field development set (150 episodes; see the module docstring)."""
    import numpy as np
    import field_training as ft
    import scenario as scn
    out = []
    plan = [("NT", DEV_NO_TARGET, False)]
    for code in ft.ENCOUNTER_CODES:
        plan += [(code, DEV_PER_ENCOUNTER_CV, False), (code, DEV_PER_ENCOUNTER_VS, True)]
    for b, (code, n, vary) in enumerate(plan):
        for i in range(n):
            base = DEV_SEED_BASE + b * 1_000 + i * 20
            built = ft.sample(np.random.default_rng(base), namespace="dev_v3", encounter=code, varying=vary,
                              generator=scn.ScenarioGenerator(stage=5, seed_namespace="development"),
                              seed_fn=lambda k, base=base: base + 200_000 + k, solvable_only=True,
                              near=(i % 10) < DEV_NEAR_PER_TEN)
            built.case_id = f"DV3-{code}-{'VS' if vary else 'CV'}-{i + 1:02d}"
            out.append(built)
    return out
