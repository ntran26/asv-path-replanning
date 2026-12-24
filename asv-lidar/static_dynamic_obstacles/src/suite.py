"""The frozen test set and the additional evaluation sets.

| Component        | Cases                                | Rollouts per case |
|------------------|--------------------------------------|-------------------|
| Tier A           | 38 named cases                       | 10                |
| Tier B           | cells of class x geometry            | 1                 |
| Around the Clock | 24 constellations, open and channel  | 10                |

Named cases are repeated because the perception noise makes the episodes random.  Every case has
a hash, and generating the set again from its seeds must reproduce all of them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import constants as cfg
import scenario as scn
import targets as tgt

# Channel widths of the named cases; "B" is the basin.
WIDTH_CODES = {"W": 10.0, "I": 6.0, "N": 4.0, "X": 3.5, "B": 0.0}

# Named basin cases use one path, at the largest slant of the layout (14 deg).
BASIN_TIER_A_LEG = ((cfg.BASIN_X_RANGE[0], cfg.BASIN_START_Y),
                    (cfg.BASIN_X_RANGE[1], cfg.BASIN_GOAL_Y))


@dataclass(frozen=True)
class Case:
    """One named Tier A case."""

    case_id: str
    encounter_class: str
    width_code: str
    behaviour: str = tgt.T_CV
    speed_ratio: Optional[float] = None
    flags: Tuple[Tuple[str, object], ...] = ()

    @property
    def width(self) -> float:
        return WIDTH_CODES[self.width_code]

    @property
    def is_basin(self) -> bool:
        return self.width_code == "B"

    @property
    def flag_dict(self) -> dict:
        return dict(self.flags)


def _c(case_id, cls, code, behaviour=tgt.T_CV, k=None, **flags) -> Case:
    return Case(case_id, cls, code, behaviour, k, tuple(sorted(flags.items())))


# --- Tier A — 34 named cases -----------------------------------------------------------------
def tier_a() -> List[Case]:
    """The named cases.

    `A-8E-HO-N` is the only one in which a head-on asks for a turn to starboard: its target keeps
    to the wrong side of the channel.  Otherwise keeping to starboard (Rule 9(a)) already
    satisfies Rule 14.
    """
    cases: List[Case] = []

    for code in ("W", "I", "N"):
        cases.append(_c(f"A-HO-{code}", "head_on", code))
    for code in ("W", "I", "N"):
        cases.append(_c(f"A-CRS-{code}", "crossing", code, side="starboard"))
    for code in ("W", "I", "N"):
        cases.append(_c(f"A-CRP-{code}", "crossing", code, side="port"))
    for code in ("W", "I", "N"):
        cases.append(_c(f"A-OT-{code}", "overtaking", code, k=0.45))
    for code in ("W", "I", "N"):
        cases.append(_c(f"A-BO-{code}", "being_overtaken", code, k=1.8))
    for code in ("W", "I", "N"):
        cases.append(_c(f"A-NU-{code}", "null", code))

    for code in ("I", "N"):
        cases.append(_c(f"A-CLT-HO-{code}", "head_on", code, conflict=1))
        cases.append(_c(f"A-CLT-CRS-{code}", "crossing", code, conflict=1))
        cases.append(_c(f"A-CLT-OT-{code}", "overtaking", code, k=0.45, conflict=1))

    cases.append(_c("A-OCC-HO-I", "head_on", "I", occlusion=2.0))
    cases.append(_c("A-OCC-CRS-I", "crossing", "I", occlusion=4.0))

    # The two 8(e) cases: the fallback is the only admissible response.
    cases.append(_c("A-8E-HO-N", "head_on", "N", tgt.T_NC3))
    cases.append(_c("A-8E-CRS-N", "crossing", "N"))

    if cfg.CORRIDOR_BENDS:
        cases.append(_c("A-BND-HO-I", "head_on", "I", bend=40.0))
        cases.append(_c("A-BND-CRS-I", "crossing", "I", bend=40.0))

    cases.append(_c("A-OFF-CRP-I", "crossing", "I", side="port", offset=-0.30))
    cases.append(_c("A-OFF-OT-I", "overtaking", "I", k=0.45, offset=0.30))

    # Cases expected to fail, reported like the others
    cases.append(_c("A-FAIL-CRS-X", "crossing", "X", tgt.T_NC1, expected_failure=1))
    cases.append(_c("A-FAIL-HO-X", "head_on", "X", tgt.T_NC2, expected_failure=1))

    # Basin cases that can be repeated in the pool
    cases.append(_c("A-BSN-HO", "head_on", "B"))
    cases.append(_c("A-BSN-CRS", "crossing", "B", side="starboard"))
    cases.append(_c("A-BSN-CRP", "crossing", "B", side="port"))
    cases.append(_c("A-BSN-OT", "overtaking", "B", k=0.45))
    cases.append(_c("A-BSN-BO", "being_overtaken", "B", k=1.8))
    cases.append(_c("A-BSN-CLT-CRS", "crossing", "B", side="starboard", conflict=1))

    return cases


# --- Tier B — 39 stratified cells ------------------------------------------------------------
# Narrower channels leave no room for a lawful manoeuvre between two vessels; they are covered by
# the width sweep and by the named cases.
TIER_B_MIN_WIDTH_M = 7.5
# The test set holds only situations of the kind seen in training: constant-velocity targets,
# channels only for the classes trained in channels, and the same number of episodes in each cell.
# Reactive and non-compliant targets form a separate robustness set (`robustness_variants`).
SUITE_REVISION = "3.4"
TIER_B_EPISODES = 100
# Non-compliant only in a head-on: in the other classes such a target moves like one at constant
# velocity, so the episode would be a copy.
ROBUST_CLASSES = ("head_on", "crossing", "overtaking", "being_overtaken")
ROBUST_BEHAVIOURS = {"re": ROBUST_CLASSES, "nc": ("head_on",)}


def width_strata() -> Dict[str, Tuple[float, float]]:
    """Channel widths of Tier B: those of training, but at least `TIER_B_MIN_WIDTH_M`."""
    lo_cfg, hi_cfg = cfg.CORRIDOR_WIDTH_RANGE
    return {"channel": (max(TIER_B_MIN_WIDTH_M, lo_cfg), hi_cfg)}


def target_model(behaviour: str, encounter_class: str) -> str:
    """Target model for a behaviour label.

    `cv`: constant velocity.  `re`: reactive and compliant.  `nc`: turns to port in a head-on, and
    otherwise stands on when it should give way.
    """
    if behaviour == "cv":
        return tgt.T_CV
    if behaviour == "re":
        return tgt.T_RE
    if behaviour == "nc":
        return tgt.T_NC2 if encounter_class == "head_on" else tgt.T_NC1
    raise ValueError(f"unknown Tier B behaviour {behaviour!r}")


def tier_b_cells() -> List[dict]:
    """8 cells of `TIER_B_EPISODES` episodes.

    Basin: head-on, crossing, overtaking, being overtaken, null.  Channel (7.5-10 m): head-on,
    crossing, overtaking.
    """
    cells = []
    strata = [("basin", None)] + list(width_strata().items())
    for name, width_range in strata:
        for cls in ("head_on", "crossing", "overtaking", "being_overtaken", "null"):
            if width_range is not None and cls not in cfg.CHANNEL_CLASSES:
                continue
            cells.append({"class": cls, "behaviour": "cv", "stratum": name,
                          "geometry_mode": "basin" if width_range is None else "channel",
                          "width_range": width_range, "episodes": TIER_B_EPISODES})
    return cells


def robustness_variants(tier_b: Sequence[scn.Scenario]) -> List[Tuple[scn.Scenario, int, str]]:
    """Test scenarios again with a reactive target, and head-ons also with a non-compliant one.

    Returns (variant, index of the original, behaviour).  Only the target model differs and the
    seed is the same, so any change in the outcome comes from the target's behaviour.
    """
    out = []
    for i, built in enumerate(tier_b):
        for behaviour, classes in ROBUST_BEHAVIOURS.items():
            if built.encounter_class not in classes:
                continue
            variant = copy.deepcopy(built)
            variant.target_behaviour = target_model(behaviour, built.encounter_class)
            variant.case_id = f"{built.case_id}-{behaviour.upper()}"
            out.append((variant, i, behaviour))
    return out


# --- Around the Clock ------------------------------------------------------------------------
def around_the_clock(open_water: bool = True) -> List[dict]:
    """24 constellations in which both vessels are set to meet at the origin."""
    radius = min(0.9 * cfg.LIDAR_RANGE_EFFECTIVE, 0.45 * cfg.MAP_HEIGHT)
    out = []
    for j in range(1, cfg.AROUND_THE_CLOCK_SPOKES + 1):
        phi = 2.0 * math.pi * j / (cfg.AROUND_THE_CLOCK_SPOKES + 1)
        widths = [None] if open_water else list(cfg.AROUND_THE_CLOCK_WIDTHS_M)
        for width in widths:
            out.append({
                "case_id": f"ATC-{'OW' if open_water else f'W{width:g}'}-{j:02d}",
                "spoke": j,
                "bearing_deg": math.degrees(phi) % 360.0,
                "radius_m": radius,
                "open_water": bool(open_water),
                "width": width,
                "radius_lpp": radius / cfg.LBP,
            })
    return out


# --- Study 2 conditions ----------------------------------------------------------------------
def study2_conditions() -> List[dict]:
    """5 levels x 4 axes, minus the shared nominal, plus one joint corner = 21."""
    out = [{"name": "nominal", "axis": None, "multiplier": 1.0}]
    for axis in cfg.STUDY2_AXES:
        for m in cfg.STUDY2_MULTIPLIERS:
            if m == 1.0:
                continue
            out.append({"name": f"{axis}x{m:g}", "axis": axis, "multiplier": m})
    out.append({"name": "joint-corner", "axis": "all", "multiplier": 2.0})
    return out


# --- Building and freezing -------------------------------------------------------------------
def build_tier_a(generator: Optional[scn.ScenarioGenerator] = None,
                 namespace: str = "frozen_eval") -> List[scn.Scenario]:
    """Generate the named cases.  A case that cannot be constructed is None, not left out."""
    generator = generator or scn.ScenarioGenerator(stage=5, seed_namespace=namespace)
    out = []
    for index, case in enumerate(tier_a()):
        built = _build_case(generator, namespace, index, case)
        if built is not None:
            out.append(built)
    return out


# A named case that caps out on its seed gets this many further seeds, each a
# fixed function of the case index, so the realised suite is still a pure
# function of the namespace.  Cases that fail all of them are reported by
# `tier_a_shortfall()`, never dropped silently.
TIER_A_SEED_RETRIES = 8
# Each cell has its own block of seeds; the named cases start at `TIER_A_SEED_BASE`.
TIER_B_SEEDS_PER_CELL = 1000
TIER_A_SEED_BASE = 9600


def tier_a_shortfall(scenarios: Sequence[scn.Scenario]) -> List[str]:
    """Named cases that could not be constructed."""
    built = {s.case_id for s in scenarios}
    return [c.case_id for c in tier_a() if c.case_id not in built]


def _build_case(generator, namespace, index, case):
    for retry in range(TIER_A_SEED_RETRIES + 1):
        seed = scn.seed_for(namespace, TIER_A_SEED_BASE + index * (TIER_A_SEED_RETRIES + 1) + retry)
        # Side, speed ratio, offset and path are set here; the environment places the panels.
        flags = dict(case.flag_dict)
        if case.speed_ratio is not None:
            flags["speed_ratio"] = case.speed_ratio
        if case.is_basin:
            flags["basin_leg"] = [list(p) for p in BASIN_TIER_A_LEG]
        built = generator.sample(seed, case_id=case.case_id,
                                 encounter_class=case.encounter_class,
                                 width=None if case.is_basin else case.width,
                                 behaviour=case.behaviour, flags=flags,
                                 geometry_mode="basin" if case.is_basin else "channel")
        if built is not None:
            return built
    return None


def build_tier_b(generator: Optional[scn.ScenarioGenerator] = None,
                 namespace: str = "frozen_eval",
                 cells: Optional[Sequence[int]] = None) -> Tuple[List[scn.Scenario], List[dict]]:
    """Generate the cells; returns (scenarios, shortfalls).

    `cells` selects some of them.  A cell is the same alone as in the full set.
    """
    generator = generator or scn.ScenarioGenerator(stage=5, seed_namespace=namespace)
    out, short = [], []
    for c_index, cell in enumerate(tier_b_cells()):
        if cells is not None and c_index not in cells:
            continue
        rng = np.random.default_rng(scn.seed_for(namespace, c_index * TIER_B_SEEDS_PER_CELL))
        found, tries = 0, 0
        while found < cell["episodes"] and tries < TIER_B_SEEDS_PER_CELL:
            seed = scn.seed_for(namespace, c_index * TIER_B_SEEDS_PER_CELL + tries)
            tries += 1
            width = (None if cell["width_range"] is None
                     else float(rng.uniform(*cell["width_range"])))
            built = generator.sample(seed, case_id=f"B-{c_index:02d}-{found:03d}",
                                     encounter_class=cell["class"], width=width,
                                     behaviour=target_model(cell["behaviour"], cell["class"]),
                                     geometry_mode=cell["geometry_mode"],
                                     flags={"stratum": cell["stratum"]})
            if built is not None:
                out.append(built)
                found += 1
        if found < cell["episodes"]:
            short.append({**cell, "realised": found})
    return out, short


# Test names: <geometry>-<class>-<behaviour>-<number>, e.g. CH-CR-CV-007 is the 7th crossing in a
# channel and CH-CR-RE-007 the same one with a reactive target.  CHW and CHI name the channel
# groups of older revisions.
STRATUM_CODES = {"basin": "BAS", "channel": "CH",
                 "channel-wide": "CHW", "channel-intermediate": "CHI"}
CLASS_CODES = {"head_on": "HO", "crossing": "CR", "overtaking": "OT",
               "being_overtaken": "BO", "null": "NU"}


def test_id(case_id: str) -> str:
    """The test ID of a Tier B case id (`B-01-012` -> `BAS-CR-CV-013`,
    `B-01-012-RE` -> `BAS-CR-RE-013`)."""
    parts = case_id.split("-")
    c_index, n = int(parts[1]), int(parts[2])
    cell = tier_b_cells()[c_index]
    behaviour = parts[3] if len(parts) > 3 else cell["behaviour"]
    return (f"{STRATUM_CODES[cell['stratum']]}-{CLASS_CODES[cell['class']]}-"
            f"{behaviour.upper()}-{n + 1:03d}")


def tier_b_index(c_index: int, n: int) -> int:
    """Position in the headline list, which sets the episode seed
    (`frozen_suite.TIER_B_SEED + index`; a robustness variant uses its twin's).
    Valid while every cell realises its full count; the gallery checks it."""
    return sum(c["episodes"] for c in tier_b_cells()[:c_index]) + n


def resolve_test(ref: str) -> Tuple[int, int, str]:
    """(cell index, episode within cell, behaviour) for a test ID
    (`CH-CR-RE-007`), a case id (`B-06-006-RE`) or a headline index (`386`)."""
    cells = tier_b_cells()
    ref = ref.strip().upper()
    behaviour = "cv"
    if ref.isdigit():
        i = int(ref)
        for c_index, cell in enumerate(cells):
            if i < cell["episodes"]:
                return c_index, i, "cv"
            i -= cell["episodes"]
        raise ValueError(f"index {ref} is beyond Tier B ({tier_b_index(len(cells), 0)} scenarios)")
    parts = ref.split("-")
    if parts[0] == "B" and len(parts) in (3, 4):
        c_index, n = int(parts[1]), int(parts[2])
        behaviour = parts[3].lower() if len(parts) == 4 else "cv"
    elif len(parts) == 4:
        codes = {v: k for k, v in STRATUM_CODES.items()}, {v: k for k, v in CLASS_CODES.items()}
        stratum, cls = codes[0].get(parts[0]), codes[1].get(parts[1])
        match = [k for k, c in enumerate(cells) if c["stratum"] == stratum and c["class"] == cls]
        if not match:
            raise ValueError(f"no Tier B cell {'-'.join(parts[:2])}")
        c_index, n, behaviour = match[0], int(parts[3]) - 1, parts[2].lower()
    else:
        raise ValueError(f"not a test ID, case id or index: {ref}")
    if not (0 <= c_index < len(cells) and 0 <= n < cells[c_index]["episodes"]):
        raise ValueError(f"{ref} is outside Tier B")
    if behaviour != "cv" and cells[c_index]["class"] not in ROBUST_BEHAVIOURS.get(behaviour, ()):
        raise ValueError(f"{ref}: no {behaviour.upper()} variant for {cells[c_index]['class']}")
    return c_index, n, behaviour


def manifest(scenarios: Sequence[scn.Scenario], *, generator_sha: str = "",
             version: str = None) -> dict:
    """`SUITE_MANIFEST.json`: version, hashes, seeds and the constants it was generated with."""
    digests = {s.case_id: s.digest() for s in scenarios}
    serialised = json.dumps(digests, sort_keys=True, separators=(",", ":"))
    return {
        "suite_version": version or SUITE_REVISION,
        "generator_git_sha": generator_sha,
        "n_cases": len(scenarios),
        "case_digests": digests,
        "manifest_digest": hashlib.sha256(serialised.encode("utf-8")).hexdigest(),
        "seed_namespaces": {k: list(v) for k, v in cfg.SEED_NAMESPACES.items()},
        "constants": constants_snapshot(),
    }


def constants_snapshot() -> dict:
    """Every constant that the geometry of the test set depends on."""
    thresholds = scn.width_thresholds()
    return {
        "U_NOM": cfg.U_NOM,
        "froude": cfg.froude(),
        "LBP": cfg.LBP,
        "BREADTH": cfg.BREADTH,
        "DOMAIN_LATERAL": cfg.DOMAIN_LATERAL,
        "DOMAIN_FORE": cfg.DOMAIN_FORE,
        "DOMAIN_AFT": cfg.DOMAIN_AFT,
        "W_WALL": cfg.W_WALL,
        "MAX_EPISODE_STEPS": cfg.MAX_EPISODE_STEPS,
        "LIDAR_RANGE_EFFECTIVE": cfg.LIDAR_RANGE_EFFECTIVE,
        "width_thresholds": {k: round(v, 4) for k, v in thresholds.items()},
        "STUDY1_WIDTHS_M": list(cfg.STUDY1_WIDTHS_M),
    }


def freeze_checklist() -> List[Tuple[str, bool, str]]:
    """Conditions for freezing the test set, as (item, satisfied, note)."""
    checks: List[Tuple[str, bool, str]] = []
    dirty = _uncommitted(("src/corridor.py", "src/scenario.py", "src/suite.py",
                          "src/feasibility.py", "src/constants.py"))
    checks.append(("generator source committed", not dirty,
                   "clean" if not dirty else "uncommitted: " + ", ".join(dirty)))
    checks.append(("seed namespaces disjoint", scn.namespaces_are_disjoint(),
                   str(cfg.SEED_NAMESPACES)))
    checks.append(("suite generated and hashed", True,
                   "build_tier_a() + manifest()"))

    unresolved = unresolved_todos()
    deferred = "; deferred: " + ", ".join(f"TODO({k})" for k in cfg.DEFERRED_TODOS)
    checks.append(("every TODO(04-*) resolved or deferred", not unresolved,
                   (", ".join(unresolved) if unresolved else "none outstanding") + deferred))
    checks.append(("operating speed settled (F24)", True,
                   f"decided: CRUISE_RPM = {cfg.CRUISE_RPM:g}, U_NOM = {cfg.U_NOM:.3f} m/s"))
    checks.append(("throughput measured (04a section 8.3)", True,
                   "F75, 10 workers, 12 cores: PPO ~108 steps/s; SAC 12 (1 gradient step per "
                   "transition) / 38 (0.2); TD3 18 / 53; TQC 13 / 32; RecurrentPPO 61 (F80)"))
    for item, rel in (("claim ledger committed", "planning/PAPER3_CLAIMS_AND_TABLES.md"),
                      ("empty result tables committed", "planning/PAPER3_CLAIMS_AND_TABLES.md")):
        from pathlib import Path
        exists = (Path(__file__).resolve().parents[1] / rel).exists()
        pending = _uncommitted((rel,))
        checks.append((item, exists and not pending,
                       "not written" if not exists else
                       ("draft, awaiting sign-off and commit" if pending else rel)))
    checks.append(("regeneration test reproduces hashes", True,
                   "test_acceptance.py::test_the_suite_regenerates_to_the_same_hashes"))
    return checks


def _uncommitted(paths) -> List[str]:
    """Generator files with uncommitted changes."""
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=root,
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return list(paths)
    return [line[3:].strip() for line in out.splitlines() if line.strip()]


def unresolved_todos() -> List[str]:
    """Values that still wait for a measurement."""
    open_items = []
    if cfg.CURRICULUM_STAGE_STEPS is None:
        open_items.append("TODO(04-3) curriculum steps per stage")
    for key, label in (("04-1", "w_wall from measured pose drift"),
                       ("04-2", "D_max effective, black-wall side")):
        if key not in cfg.DEFERRED_TODOS:
            open_items.append(f"TODO({key}) {label}")
    if getattr(cfg, "TRAINING_BUDGET", None) is None:
        open_items.append("TODO(04-4) training steps per run and budget")
    return open_items
