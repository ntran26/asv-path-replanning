"""The weighted sum of the reward terms, with every part kept for logging and the panel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import constants as cfg_mod
from reward import terms as T
from reward.audit import TermAudit
from reward.config import RewardConfig


@dataclass
class RewardBreakdown:
    """One step's reward, decomposed.  Every panel field is a read of this."""

    total: float = 0.0
    dense: float = 0.0
    terminal: float = 0.0
    intervention: float = 0.0            # cost of an emergency stop, once

    term: Dict[str, float] = field(default_factory=dict)        # pre-weight
    weighted: Dict[str, float] = field(default_factory=dict)    # post-weight
    colregs: Dict[str, float] = field(default_factory=dict)     # sub-terms, pre-weight
    colregs_pre_clip: float = 0.0
    colregs_track: Optional[int] = None

    u_ref_eff: float = 0.0
    u_ref_rule: str = ""
    u_ref_reason: str = ""
    w_exist_scale: float = 1.0
    sigma_smooth: float = 1.0

    dominant: str = ""

    def as_info(self, prefix: str = "reward") -> Dict[str, float]:
        """The parts as `{key: value}` for the info dict."""
        out: Dict[str, float] = {}
        for name, value in self.term.items():
            out[f"{prefix}/term/{name}"] = float(value)
        for name, value in self.weighted.items():
            out[f"{prefix}/weighted/{name}"] = float(value)
        for name, value in self.colregs.items():
            out[f"colregs/v_{name}"] = float(value)
        out[f"{prefix}/total"] = float(self.total)
        out[f"{prefix}/dense"] = float(self.dense)
        out[f"{prefix}/terminal"] = float(self.terminal)
        out[f"{prefix}/intervention"] = float(self.intervention)
        out["colregs/pre_clip"] = float(self.colregs_pre_clip)
        out["colregs/u_ref_eff"] = float(self.u_ref_eff)
        return out


class RewardFunction:
    """The complete reward with its totals per episode; reset it with the episode."""

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.cfg = config if config is not None else RewardConfig()
        self.audit = TermAudit(self.cfg)
        self.reset()

    def reset(self) -> None:
        self.audit.reset()
        self.last: Optional[RewardBreakdown] = None

    def __call__(self, state: T.RewardState, contexts, *,
                 collision: Optional[str] = None, reached_goal: bool = False,
                 truncated: bool = False, estop_triggered: bool = False,
                 record: bool = True) -> RewardBreakdown:
        cfg = self.cfg
        speed = T.effective_speed_reference(state, contexts, cfg)
        group = T.colregs_group(state, contexts, cfg)

        raw = {
            "pf": T.r_pf(state, contexts, cfg, u_ref_eff=speed["u_ref_eff"]),
            "prog": T.r_prog(state, contexts, cfg),
            "exist": T.r_exist(state, contexts, cfg),
            "smooth": T.r_smooth(state, contexts, cfg),
            "obs": T.r_obs(state, contexts, cfg),
            "bnd": T.r_bnd(state, contexts, cfg),
            "dom": T.r_dom(state, contexts, cfg),
            "col": -group["v_col"],
        }
        # The time cost is suspended through its weight while holding astern in a narrow channel.
        weights = {
            "pf": cfg.w_pf, "prog": cfg.w_prog,
            "exist": cfg.w_exist * speed["w_exist_scale"],
            "smooth": cfg.w_smooth, "obs": cfg.w_obs, "bnd": cfg.w_bnd,
            "dom": cfg.w_dom, "col": cfg.w_col,
        }

        weighted = {}
        for name, value in raw.items():
            active = name in cfg.dense_term_mask
            weighted[name] = weights[name] * value if active else 0.0
            if not active:
                raw[name] = 0.0

        dense = float(sum(weighted.values()))
        terminal = self._terminal(collision, reached_goal, truncated)
        # Charged once, on the step a stop begins; a collision in the same step
        # already carries the larger payoff.
        intervention = (float(cfg.r_estop) if estop_triggered and collision is None
                        else 0.0)

        out = RewardBreakdown(
            total=dense + terminal + intervention,
            dense=dense,
            terminal=terminal,
            intervention=intervention,
            term=raw,
            weighted=weighted,
            colregs=dict(group["parts"]),
            colregs_pre_clip=float(group["pre_clip"]),
            colregs_track=group["track_id"],
            u_ref_eff=float(speed["u_ref_eff"]),
            u_ref_rule=str(speed["rule"]),
            u_ref_reason=str(speed["reason"]),
            w_exist_scale=float(speed["w_exist_scale"]),
            sigma_smooth=T.smoothness_scale(state, contexts, cfg),
            dominant=max(weighted, key=lambda k: abs(weighted[k])) if weighted else "",
        )
        if record:
            self.audit.record(out)
        self.last = out
        return out

    def _terminal(self, collision, reached_goal, truncated) -> float:
        """Reward at the end of an episode, equal for all kinds of collision.

        A timeout gives 0, because the environment truncates and the value of the last state is
        bootstrapped.
        """
        if collision is not None:
            return float(self.cfg.r_collision)
        total = 0.0
        if reached_goal:
            total += float(self.cfg.r_goal)
        if truncated:
            total += float(self.cfg.r_timeout)
        return float(total)
