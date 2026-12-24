"""Running totals of each reward term, for the scale audit.

The realised range matters as much as the size: a term that hardly varies is a constant offset
and gives the learner no gradient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import constants as cfg_mod
from reward.terms import TERM_RANGE

# A term is flat when its range in the episode is below this share of its declared range.
FLAT_FRACTION = 0.05

# Minimum steps before `flat` means anything.  A term cannot have shown its
# range in the first few steps of an episode, and flagging it there would put a
# permanent red marker on the panel for the first second of every run.
FLAT_MIN_STEPS = cfg_mod.steps_for(3.0)

# Terms with a smaller mean contribution per step are inactive and left out of the order check.
HIERARCHY_FLOOR = 0.01


@dataclass
class TermStats:
    """Running statistics for one term across an episode."""

    name: str
    total_weighted: float = 0.0
    total_raw: float = 0.0
    lo: float = float("inf")
    hi: float = float("-inf")
    steps: int = 0
    history: List[float] = field(default_factory=list)

    def update(self, raw: float, weighted: float, keep: int) -> None:
        self.total_raw += float(raw)
        self.total_weighted += float(weighted)
        self.lo = min(self.lo, float(raw))
        self.hi = max(self.hi, float(raw))
        self.steps += 1
        self.history.append(float(raw))
        if len(self.history) > keep:
            del self.history[:-keep]

    @property
    def span(self) -> float:
        return 0.0 if self.steps == 0 else self.hi - self.lo

    @property
    def flat(self) -> bool:
        """Range below `FLAT_FRACTION` of the declared one.

        A term that is always zero is inactive, not flat.  `r_exist` is constant by design and is
        always flat.
        """
        if self.steps < FLAT_MIN_STEPS:
            return False
        if self.lo == 0.0 and self.hi == 0.0:
            return False
        lo, hi = TERM_RANGE.get(self.name, (-1.0, 0.0))
        declared = hi - lo
        return declared > 0.0 and self.span < FLAT_FRACTION * declared

    @property
    def mean_abs_weighted(self) -> float:
        if self.steps == 0:
            return 0.0
        return abs(self.total_weighted) / self.steps


class TermAudit:
    """Totals of every term over an episode, and the check on their order.

    `keep` limits the history of each term.
    """

    def __init__(self, cfg, *, keep: int = 100) -> None:
        self.cfg = cfg
        self.keep = int(keep)
        self.reset()

    def reset(self) -> None:
        self.stats: Dict[str, TermStats] = {}
        self.steps = 0
        self.episode_total = 0.0
        self.terminal_total = 0.0
        self.colregs_steps = 0
        self.engaged_steps = 0

    def record(self, breakdown) -> None:
        self.steps += 1
        self.episode_total += float(breakdown.total)
        self.terminal_total += float(breakdown.terminal)
        if breakdown.term.get("col", 0.0) < 0.0:
            self.colregs_steps += 1
        for name, raw in breakdown.term.items():
            stat = self.stats.setdefault(name, TermStats(name))
            stat.update(raw, breakdown.weighted.get(name, 0.0), self.keep)

    def episode_dominant(self) -> str:
        """The term with the largest absolute episode integral."""
        if not self.stats:
            return ""
        return max(self.stats, key=lambda n: abs(self.stats[n].total_weighted))

    def hierarchy_violations(self) -> List[str]:
        """Where the realised contributions per step invert the order of the weights.

        This can happen in a sound reward, because terms act for different times; a large factor
        points to a wrong coefficient.
        """
        order = ["bnd", "dom", "obs", "col", "pf", "prog", "smooth", "exist"]
        present = [n for n in order
                   if n in self.stats and self.stats[n].steps
                   and self.stats[n].mean_abs_weighted > HIERARCHY_FLOOR]
        problems = []
        for hi, lo in zip(present, present[1:]):
            a = self.stats[hi].mean_abs_weighted
            b = self.stats[lo].mean_abs_weighted
            if b > a:
                problems.append(f"{lo} ({b:.3f}) outweighs {hi} ({a:.3f})")
        return problems

    def rows(self) -> List[dict]:
        """One row per term: the four columns of the panel and of the audit table."""
        out = []
        for name in ("pf", "prog", "exist", "smooth", "obs", "bnd", "dom", "col"):
            stat = self.stats.get(name)
            if stat is None:
                out.append({"name": name, "sum": 0.0, "lo": 0.0, "hi": 0.0,
                            "flat": False, "steps": 0})
                continue
            out.append({
                "name": name,
                "sum": stat.total_weighted,
                "lo": 0.0 if stat.steps == 0 else stat.lo,
                "hi": 0.0 if stat.steps == 0 else stat.hi,
                "flat": stat.flat,
                "steps": stat.steps,
            })
        return out

    def summary(self) -> dict:
        """The episode record `metrics.py` writes."""
        return {
            "steps": self.steps,
            "episode_return": self.episode_total,
            "terminal": self.terminal_total,
            "dominant": self.episode_dominant(),
            "colregs_active_steps": self.colregs_steps,
            "hierarchy_violations": self.hierarchy_violations(),
            **{f"sum_{row['name']}": row["sum"] for row in self.rows()},
            **{f"flat_{row['name']}": row["flat"] for row in self.rows()},
        }


# --- Table R7 --------------------------------------------------------------------------------
# Predicted totals of a successful episode without an encounter
PREDICTED_NOMINAL = {
    # Derived, not written down: `W_PROG * N_REF_PROG`, and `N_REF_PROG` moves
    # with `U_REF`.  It read +52.6 while `U_REF` was the 1.14 m/s log median and
    # reads +53.8 now that `U_REF` comes from the identified plant (1.116 m/s).
    "prog": round(cfg_mod.W_PROG * cfg_mod.N_REF_PROG, 1),
    "pf": -27.0,
    "obs": -26.0,
    "exist": -15.0,
    "smooth": -1.5,
    "bnd": 0.0,
    "dom": 0.0,
    "col": 0.0,
}

# Accepted factor between the realised and the predicted total
AUDIT_TOLERANCE = 3.0


def check_against_prediction(sums: Dict[str, float],
                             predicted: Dict[str, float] = None,
                             tolerance: float = AUDIT_TOLERANCE) -> List[str]:
    """Compare realised totals with the prediction; terms predicted to be zero are skipped."""
    predicted = PREDICTED_NOMINAL if predicted is None else predicted
    problems = []
    for name, required in predicted.items():
        if abs(required) < 1e-9:
            continue
        found = float(sums.get(name, 0.0))
        if found == 0.0 or (found > 0.0) != (required > 0.0):
            problems.append(f"{name}: {found:+.1f} against a predicted {required:+.1f} "
                            f"(sign or zero)")
            continue
        ratio = abs(found / required)
        if ratio > tolerance or ratio < 1.0 / tolerance:
            problems.append(f"{name}: {found:+.1f} is {ratio:.1f}x the predicted "
                            f"{required:+.1f}")
    return problems


def compliance_cost_ratio(violation_return: float, compliance_cost: float) -> float:
    """Cost of violating the rules over the cost of following them, for one encounter.

    Below about 1.5 the COLREGs weight is too low for compliance to be learned.
    """
    if abs(compliance_cost) < 1e-9:
        return float("inf")
    return abs(violation_return) / abs(compliance_cost)
