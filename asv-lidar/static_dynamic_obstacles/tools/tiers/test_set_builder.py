"""Builds the test set in its four versions; `test_set.py` evaluates policies on it.

Version 1  The frozen test set (`suite.py`) and the Paper 2 layouts (`paper2_set.py`) in one.  Twins
           (one scenario with another target behaviour or speed profile) are kept once, with the
           variant rotating through the cell.  Then the scenario closest to another of its cell is
           removed until 1,000 remain.
Version 2  Episodes in which the own ship starts in contact with a panel are replaced.
Version 3  More variety: new arrangements of three panels (`FS-` cells), more straight paths, and more
           episodes with dense obstacles or without a target.
Version 4  Episodes that a controller with perfect foresight cannot solve, once the target is tracked
           and with `V4_MARGIN_M` clearance (`oracle_feasibility.py`), are replaced by new ones of the
           same kind.  This is the test set of the paper.

A built version is kept in `results/test_set[/vN]/set_v<version>.pkl` and reused as long as its digest
matches `definition.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import constants as cfg  # noqa: E402
import curriculum  # noqa: E402
import feasibility_st  # noqa: E402
import field_training  # noqa: E402
import oracle_feasibility  # noqa: E402
import paper2_set as p2  # noqa: E402
import scenario as scn  # noqa: E402
import suite  # noqa: E402
import targets as tgt  # noqa: E402
from env import ASVLidarEnv  # noqa: E402

OUT = ROOT / "results" / "test_set"

# Version 1
TARGET_EPISODES = 1000
MAX_CELL_CUT = 0.25                   # largest share of a cell that may be removed
TIER_B_SEED = 400_000                 # episode seeds, as in frozen_suite.py

# Version 2
START_GAP_M = 0.30                    # clearance of the own hull from every panel at the start
L1_BO_START_S = 8.0                   # being overtaken on L1: start past the panel at (5, 8)
CELL_FIXES = {("L1", "BO"): {"own_start_s": L1_BO_START_S}}

# Version 3
V3_FIELD_REPLACE = {"L1": 1 / 3, "L2": 2 / 3, "L3": 2 / 3}   # share of each layout given a new arrangement
V3_FS_STRAIGHT = 0.75                 # share of straight paths among them
V3_FROZEN_REPLACE = 17                # slanted basin episodes with three panels made straight
V3_NT_ADD = 27                        # no-target episodes, and ...
V3_OT_DENSE = 70                      # ... overtaking among panels, in place of overtaking without any
V3_FS_SEED_BASE = 450_000             # seed blocks that no other set uses
V3_FS_EPISODE_SEED = 496_000
V3_FROZEN_SEED_INDEX = 8_500          # Tier B uses 0-7,999
V3_FROZEN_EPISODE_SEED = 497_000

# Version 4
V4_ORACLE = ROOT / "results" / "feasibility" / "oracle_test.csv"   # verdicts on version 3
V4_MARGIN_M = 0.20
V4_FS_SEED_BASE = 600_000
V4_FS_EPISODE_SEED = 498_000
V4_FROZEN_SEED_INDEX = 10_500
V4_FROZEN_EPISODE_SEED = 499_000
V4_P2_SEED_BASE = 342_000             # + cell x 1,000
V4_P2_EPISODE_SEED = 499_500
V4_CANDIDATES = 2                     # candidates per open slot and round
V4_ROUNDS = 8


def build(version: str):
    """(episodes, report) of a version, "1.0" to "4.0"; version 1 takes about 25 minutes."""
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)
    return {"1": build_v1, "2": build_v2, "3": build_v3, "4": build_v4}[version[0]]()


# ---------------------------------------------------------------------------
# Cache, digest and checks shared by the versions
# ---------------------------------------------------------------------------
def out_dir(version: str) -> Path:
    return OUT if version.startswith("1") else OUT / f"v{version[0]}"


def _load(version: str):
    """The cached version, or None if there is none or it does not match its definition."""
    cache, definition = out_dir(version) / f"set_v{version}.pkl", out_dir(version) / "definition.json"
    if not (cache.exists() and definition.exists()):
        return None
    with open(cache, "rb") as fh:
        kept, report = pickle.load(fh)
    if report.get("manifest_digest") != json.loads(definition.read_text()).get("manifest_digest"):
        return None
    return kept, report


def _save(version: str, kept, report):
    out_dir(version).mkdir(parents=True, exist_ok=True)
    with open(out_dir(version) / f"set_v{version}.pkl", "wb") as fh:
        pickle.dump((kept, report), fh)
    return kept, report


def _environment():
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)
    return ASVLidarEnv(render_mode=None, emergency_stop=False)


def _manifest_digest(kept) -> str:
    digests = {it["test_id"]: it["built"].digest() for it in kept}
    return hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_straight(built) -> bool:
    return abs(float(built.slant_realised_deg)) <= 2.0


def _start_clear(env, built, seed, gap=START_GAP_M):
    """Does the own ship start without contact, and at least `gap` from every panel?"""
    env.reset(seed=seed, options={"generated": built})
    hull = np.asarray(env.hull_polygon(), dtype=float)
    if env.collision_kind(env.hull_polygon()) is not None:
        return False
    return all(p2.polygon_distance(hull, np.asarray(poly, dtype=float)) >= gap for poly in env.obstacles)


def panel_count(it) -> int:
    """Panels of an episode: as placed at reset if known (those near the encounter are left out)."""
    if "panels" in it:
        return int(it["panels"])
    fixed = (it["built"].flags or {}).get("fixed_obstacles")
    return len(fixed) if fixed else int(it["built"].n_obstacles)


def _hash_order(items):
    """A fixed, arbitrary order."""
    return sorted(items, key=lambda it: hashlib.sha256(it["test_id"].encode()).hexdigest())


# ---------------------------------------------------------------------------
# Version 1: collect and trim
# ---------------------------------------------------------------------------
def _features(b) -> np.ndarray:
    """A scenario as a vector of fixed length, for measuring how alike two of them are."""
    w, h = float(cfg.MAP_WIDTH), float(cfg.MAP_HEIGHT)
    oh = math.radians(float(b.own_heading))
    f = [b.own_spawn[0] / w, b.own_spawn[1] / h, math.sin(oh), math.cos(oh),
         b.path_midpoint[0] / w, b.path_midpoint[1] / h,
         float(b.slant_realised_deg) / 45.0, float(b.bend_deg) / 90.0,
         float(b.nominal_width) / 10.0]
    has_target = b.encounter_class not in ("null", "no_target") and float(b.target_speed) > 0.0
    if has_target:
        th = math.radians(float(b.target_heading))
        f += [b.target_spawn[0] / w, b.target_spawn[1] / h, math.sin(th), math.cos(th),
              float(b.target_speed), float(b.dcpa_m) / 3.0, float(b.tcpa_s) / 30.0,
              float(b.ct_deg) / 180.0]
    else:
        f += [0.0] * 8
    centres = sorted((float(np.mean([p[0] for p in poly])), float(np.mean([p[1] for p in poly])))
                     for poly in (b.obstacles or ()))
    centres = sorted(centres, key=lambda c: c[1])[:3]
    for k in range(3):
        f += ([centres[k][0] / w, centres[k][1] / h, 1.0] if k < len(centres) else [0.0, 0.0, 0.0])
    return np.asarray(f, dtype=float)


def _distinct_scenarios(env):
    """One entry per scenario, the variant (behaviour or speed profile) rotating in its cell."""
    items = []
    tier_b, short_b = suite.build_tier_b()
    cells = suite.tier_b_cells()
    variants = {}
    for v, twin, behaviour in suite.robustness_variants(tier_b):
        variants.setdefault(twin, {})[behaviour] = v
    for i, b in enumerate(tier_b):
        c_index, n = int(b.case_id.split("-")[1]), int(b.case_id.split("-")[2])
        cell = cells[c_index]
        options = [("cv", b)] + sorted(variants.get(i, {}).items())
        behaviour, scenarios = options[n % len(options)]
        items.append({"built": scenarios, "episode_seed": TIER_B_SEED + i, "source": "frozen",
                      "cell": f"{cell['stratum']}-{cell['class']}", "class": cell["class"],
                      "stratum": cell["stratum"], "variant": behaviour.upper(),
                      "test_id": suite.test_id(scenarios.case_id), "origin_id": suite.test_id(b.case_id)})
    records, short_p = p2.build(env)
    pair = Counter()
    for r in records:
        if r["encounter"] == "NT":
            if not r["test_id"].endswith("-01"):
                continue                                  # one geometry, other noise
            variant = ""
        else:
            k = int(r["test_id"].rsplit("-", 1)[1]) - 1    # number of the pair in its cell
            wanted = "FIX" if k % 2 == 0 else "VAR"
            if r["speed"] != wanted:
                continue
            variant = wanted
        items.append({"built": r["built"], "episode_seed": r["episode_seed"], "source": "paper2",
                      "cell": f"{r['layout']}-{r['encounter']}", "class": r["built"].encounter_class,
                      "stratum": "field", "variant": variant, "test_id": r["test_id"],
                      "origin_id": r["twin"] or r["test_id"]})
    return items, {"frozen_shortfall": short_b, "paper2_shortfall": short_p,
                   "source_episodes": {"frozen": 800 + 700 + 200, "paper2": len(records)}}


def _trim(items, target=TARGET_EPISODES, max_cut=MAX_CELL_CUT):
    """Remove the scenario closest to another of its cell, repeatedly, until `target` remain."""
    X = np.stack([_features(it["built"]) for it in items])
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    cells = np.array([it["cell"] for it in items])
    size = Counter(cells)
    cut = Counter()
    alive = np.ones(len(items), dtype=bool)
    D = np.full((len(items), len(items)), np.inf)
    for c in size:
        idx = np.flatnonzero(cells == c)
        sub = np.linalg.norm(X[idx, None, :] - X[None, idx, :], axis=-1)
        np.fill_diagonal(sub, np.inf)
        D[np.ix_(idx, idx)] = sub
    nn = D.min(axis=1)
    removed = []
    while alive.sum() > target:
        cand = np.where(alive & np.array([cut[c] < int(max_cut * size[c]) for c in cells]), nn, np.inf)
        j = int(np.argmin(cand))
        if not np.isfinite(cand[j]):
            break
        alive[j] = False
        cut[cells[j]] += 1
        removed.append((items[j]["test_id"], items[j]["cell"], float(nn[j])))
        D[j, :] = np.inf
        D[:, j] = np.inf
        nn = np.where(alive, D.min(axis=1), np.inf)
    for i, it in enumerate(items):
        it["nn_distance"] = float(D[i][alive].min()) if alive[i] and np.isfinite(D[i][alive]).any() else float("nan")
    return [it for i, it in enumerate(items) if alive[i]], removed, dict(cut)


def build_v1():
    cached = _load("1.0")
    if cached:
        return cached
    env = _environment()
    items, report = _distinct_scenarios(env)
    kept, removed, cut = _trim(items)
    report.update({"version": "1.0", "distinct_scenarios": len(items), "episodes": len(kept),
                   "removed_near_duplicates": len(removed), "removed_by_cell": cut,
                   "removed": removed, "manifest_digest": _manifest_digest(kept)})
    return _save("1.0", kept, report)


# ---------------------------------------------------------------------------
# Version 2: every episode starts clear of the panels
# ---------------------------------------------------------------------------
def _layout_scenario(generator, cell, seed, case_id, fix):
    """One constant-speed scenario on a Paper 2 layout, or None if it breaks the field limits."""
    side = {"side": cell["side"]} if cell["side"] else {}
    built = generator.sample(seed, case_id=case_id, encounter_class=cell["class"], behaviour=tgt.T_CV,
                             geometry_mode="basin",
                             flags=p2._flags(cell["layout"], target_stop_box=p2.stop_box(), **side, **fix))
    if built is None:
        return None
    lowest, highest = p2.ct.FIELD_TARGET_SPEED_RANGE
    return built if lowest <= float(built.target_speed) <= highest else None


def _layout_cell(layout, code):
    """(index, cell) of an encounter on a layout in the Paper 2 set."""
    return next((i, c) for i, c in enumerate(p2.cells()) if c["layout"] == layout and c["encounter"] == code)


def _paper2_cell(env, layout, code, fix):
    """A cell of the Paper 2 set generated again with `fix` in its flags, starting clear."""
    c_index, cell = _layout_cell(layout, code)
    generator = scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval")
    records, results, tries = [], 0, 0
    while results < p2.PER_CELL and tries < p2.SEEDS_PER_CELL:
        seed = p2.SEED_BASE + c_index * p2.SEEDS_PER_CELL + tries
        tries += 1
        test_id = f"P2v2-{layout}-{code}-FIX-{results + 1:02d}"
        built = _layout_scenario(generator, cell, seed, test_id, fix)
        if built is None:
            continue
        twin = p2.varying_twin(built, seed)
        if twin is None:
            continue
        episode_seed = p2.EPISODE_SEED_BASE + c_index * p2.PER_CELL + results
        if not all(_start_clear(env, b, episode_seed) for b in (built, twin)):
            continue
        if not all(p2.field_feasible(p2.nominal_check(env, b, episode_seed)) for b in (built, twin)):
            continue
        for speed, b in (("FIX", built), ("VAR", twin)):
            records.append({"built": b, "test_id": b.case_id, "speed": speed, "episode_seed": episode_seed,
                            "twin": built.case_id if speed == "VAR" else ""})
        results += 1
    items = []
    for r in records:
        k = int(r["test_id"].rsplit("-", 1)[1]) - 1
        if r["speed"] != ("FIX" if k % 2 == 0 else "VAR"):
            continue
        items.append({"built": r["built"], "episode_seed": r["episode_seed"], "source": "paper2",
                      "cell": f"{layout}-{code}", "class": r["built"].encounter_class, "stratum": "field",
                      "variant": r["speed"], "test_id": r["test_id"], "origin_id": r["twin"] or r["test_id"]})
    return items, {"cell": f"{layout}-{code}", "pairs": results, "seeds_tried": tries}


def build_v2():
    cached = _load("2.0")
    if cached:
        return cached
    env = _environment()
    v1, v1_report = build_v1()
    # Only a start in contact is replaced; the new episodes must start START_GAP_M clear.
    bad = [it for it in v1 if not _start_clear(env, it["built"], it["episode_seed"], gap=1e-6)]
    by_cell = Counter(it["cell"] for it in bad)
    bad_ids = {it["test_id"] for it in bad}
    kept = [it for it in v1 if it["test_id"] not in bad_ids]
    regenerated = []
    for cell, n in by_cell.items():
        layout, code = cell.split("-", 1)
        fix = CELL_FIXES.get((layout, code))
        if fix is None:
            raise SystemExit(f"{n} episode(s) of {cell} start in contact and no fix is defined")
        items, info = _paper2_cell(env, layout, code, fix)
        chosen, _, _ = _trim(items, target=n, max_cut=1.0)
        kept += chosen
        regenerated.append({**info, "replaced": n, "kept": len(chosen), "fix": fix})
    report = {"version": "2.0", "base": "1.0", "base_digest": v1_report["manifest_digest"],
              "episodes": len(kept), "distinct_scenarios": v1_report["distinct_scenarios"],
              "removed_near_duplicates": v1_report["removed_near_duplicates"],
              "start_in_contact": sorted(bad_ids), "replaced_by_cell": dict(by_cell),
              "regenerated": regenerated, "start_gap_m": START_GAP_M,
              "manifest_digest": _manifest_digest(kept)}
    return _save("2.0", kept, report)


# ---------------------------------------------------------------------------
# Version 3: more arrangements and straight paths
# ---------------------------------------------------------------------------
def _fs_episode(env, code, variant, straight, k, *, seed_base=V3_FS_SEED_BASE,
                episode_base=V3_FS_EPISODE_SEED, namespace="test_v3"):
    """One new episode with three panels arranged like a field layout; returns (scenario, seed, k)."""
    while True:
        base = seed_base + k * 20
        built = field_training.sample(
            np.random.default_rng(base), namespace=namespace, encounter=code, varying=(variant == "VAR"),
            generator=scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval"),
            seed_fn=lambda j, base=base: base + 200_000 + j, solvable_only=True, near=False, straight=straight)
        episode_seed = episode_base + k
        k += 1
        if _start_clear(env, built, episode_seed):
            return built, episode_seed, k


def _frozen_straight(env, cls, variant, k, *, index_base=V3_FROZEN_SEED_INDEX,
                     episode_base=V3_FROZEN_EPISODE_SEED):
    """One new basin episode with a straight path and three panels; returns (scenario, seed, k)."""
    gen = scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval")
    while True:
        seed = scn.seed_for("frozen_eval", index_base + k)
        episode_seed = episode_base + k
        k += 1
        x = float(np.random.default_rng(seed + 1).uniform(*cfg.BASIN_X_RANGE))
        built = gen.sample(seed, case_id=f"v3-{seed}", encounter_class=cls,
                           behaviour=suite.target_model(variant.lower(), cls), geometry_mode="basin",
                           flags={"stratum": "basin",
                                  "basin_leg": [[x, float(cfg.BASIN_START_Y)], [x, float(cfg.BASIN_GOAL_Y)]]})
        if built is None or int(built.n_obstacles) != 3:
            continue
        if not _start_clear(env, built, episode_seed):       # places the panels
            continue
        if len(env.obstacles) != 3:                          # one was too near the encounter
            continue
        if not feasibility_st.scenario_solvable(built, [list(map(tuple, p)) for p in env.obstacles])["solvable"]:
            continue
        return built, episode_seed, k


class _FieldEpisodes:
    """Draws the new `FS-` episodes of version 3 and numbers them."""

    def __init__(self, env):
        self.env = env
        self.k = self.drawn = 0
        self.per_encounter = Counter()

    def new(self, code, variant, replaces, note=""):
        straight = int((self.drawn + 1) * V3_FS_STRAIGHT) > int(self.drawn * V3_FS_STRAIGHT)
        built, seed, self.k = _fs_episode(self.env, code, variant, straight, self.k)
        self.drawn += 1
        self.per_encounter[code] += 1
        name = f"FS-{code}-{self.per_encounter[code]:03d}" if code == "NT" else \
            f"FS-{code}-{variant}-{self.per_encounter[code]:03d}"
        built.case_id = name
        path = "straight" if straight else "slanted"
        print(f"[v3] {name} ({path}) replaces {replaces}{note}", flush=True)
        return {"built": built, "episode_seed": seed, "source": "paper2", "cell": f"FS-{code}",
                "class": built.encounter_class, "stratum": "field", "variant": variant,
                "test_id": name, "origin_id": name, "leg": path, "panels": len(built.flags["fixed_obstacles"])}


def build_v3():
    cached = _load("3.0")
    if cached:
        return cached
    env = _environment()
    v2, v2_report = build_v2()
    for it in v2:                                         # count the panels actually placed
        env.reset(seed=it["episode_seed"], options={"generated": it["built"]})
        it["panels"] = len(env.obstacles)
    drop, new, field_episodes = set(), [], _FieldEpisodes(env)

    # 1. Paper 2 layouts: a share of each cell gets a new arrangement.
    field = [it for it in v2 if it["source"] == "paper2" and not it["cell"].endswith("-NT")]
    for cell in sorted({it["cell"] for it in field}):
        layout, code = cell.split("-", 1)
        members = _hash_order([it for it in field if it["cell"] == cell])
        for it in members[:int(round(V3_FIELD_REPLACE[layout] * len(members)))]:
            drop.add(it["test_id"])
            new.append(field_episodes.new(code, it["variant"], it["test_id"]))

    # 2. Basin: some slanted paths among three panels become straight, in proportion to the cells.
    slanted = [it for it in v2 if it["source"] == "frozen" and it["built"].geometry_mode == "basin"
               and panel_count(it) >= 3 and not is_straight(it["built"])]
    quota = {}
    for cell in sorted({it["cell"] for it in slanted}):
        quota[cell] = int(round(V3_FROZEN_REPLACE * sum(it["cell"] == cell for it in slanted) / len(slanted)))
    while sum(quota.values()) != V3_FROZEN_REPLACE:                 # rounding
        big = max(quota, key=lambda c: sum(it["cell"] == c for it in slanted))
        quota[big] += 1 if sum(quota.values()) < V3_FROZEN_REPLACE else -1
    k_fr, made = 0, {}
    for cell, q in quota.items():
        for it in _hash_order([it for it in slanted if it["cell"] == cell])[:q]:
            drop.add(it["test_id"])
            cls = it["class"]
            built, seed, k_fr = _frozen_straight(env, cls, it["variant"], k_fr)
            n = made[(cls, it["variant"])] = made.get((cls, it["variant"]), 0) + 1
            test_id = f"BAS-{suite.CLASS_CODES[cls]}-{it['variant']}-S{n:03d}"
            built.case_id = test_id
            new.append({"built": built, "episode_seed": seed, "source": "frozen", "cell": cell, "class": cls,
                        "stratum": "basin", "variant": it["variant"], "test_id": test_id, "origin_id": test_id,
                        "leg": "straight", "panels": 3})
            print(f"[v3] {test_id} (straight) replaces {it['test_id']}", flush=True)

    # 3. Balance: overtaking without any panel makes room for no-target and dense overtaking episodes.
    empty_ot = _hash_order([it for it in v2 if it["source"] == "frozen" and it["class"] == "overtaking"
                            and panel_count(it) == 0 and it["test_id"] not in drop])
    plan = [("NT", "")] * V3_NT_ADD + [("OT", "FIX" if i % 2 == 0 else "VAR") for i in range(V3_OT_DENSE)]
    for it, (code, variant) in zip(empty_ot, plan):
        drop.add(it["test_id"])
        new.append(field_episodes.new(code, variant, it["test_id"], " (balance)"))

    kept = [it for it in v2 if it["test_id"] not in drop] + new
    three = [it for it in kept if panel_count(it) >= 3]
    straight_share = float(np.mean([is_straight(it["built"]) for it in three]))
    report = {"version": "3.0", "base": "2.0", "base_digest": v2_report["manifest_digest"],
              "episodes": len(kept), "distinct_scenarios": v2_report.get("distinct_scenarios"),
              "removed_near_duplicates": v2_report.get("removed_near_duplicates"),
              "replaced": sorted(drop), "new": [it["test_id"] for it in new],
              "new_field_style": sum(it["cell"].startswith("FS-") for it in new),
              "new_frozen_straight": sum(not it["cell"].startswith("FS-") for it in new),
              "three_panel_episodes": len(three), "three_panel_straight_share": round(straight_share, 3),
              "settings": {"field_replace": V3_FIELD_REPLACE, "fs_straight": V3_FS_STRAIGHT,
                           "frozen_replace": V3_FROZEN_REPLACE, "nt_add": V3_NT_ADD, "ot_dense": V3_OT_DENSE},
              "manifest_digest": _manifest_digest(kept)}
    return _save("3.0", kept, report)


# ---------------------------------------------------------------------------
# Version 4: episodes that can be solved
# ---------------------------------------------------------------------------
def _frozen_episode(env, item, k):
    """One new episode of the item's cell and target behaviour; returns (scenario, seed, k)."""
    cls, geometry = item["class"], item["built"].geometry_mode
    cell = next(c for c in suite.tier_b_cells() if c["class"] == cls and c["geometry_mode"] == geometry)
    gen = scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval")
    while True:
        seed = scn.seed_for("frozen_eval", V4_FROZEN_SEED_INDEX + k)
        episode_seed = V4_FROZEN_EPISODE_SEED + k
        k += 1
        rng = np.random.default_rng(seed + 7)
        width = None if cell["width_range"] is None else float(rng.uniform(*cell["width_range"]))
        built = gen.sample(seed, case_id=f"v4-{seed}", encounter_class=cls, width=width,
                           behaviour=suite.target_model(item["variant"].lower(), cls),
                           geometry_mode=geometry, flags={"stratum": cell["stratum"]})
        if built is not None and _start_clear(env, built, episode_seed, gap=1e-6):
            return built, episode_seed, k


def _layout_episode(env, layout, code, variant, k):
    """One new episode on a Paper 2 layout; returns (scenario, seed, k)."""
    c_index, cell = _layout_cell(layout, code)
    fix = CELL_FIXES.get((layout, code), {})
    generator = scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval")
    while True:
        seed = V4_P2_SEED_BASE + c_index * 1_000 + k
        episode_seed = V4_P2_EPISODE_SEED + c_index * 100 + k
        k += 1
        built = _layout_scenario(generator, cell, seed, f"v4-{seed}", fix)
        if built is not None and variant == "VAR":
            built = p2.varying_twin(built, seed)
        if built is None or not _start_clear(env, built, episode_seed):
            continue
        if p2.field_feasible(p2.nominal_check(env, built, episode_seed)):
            return built, episode_seed, k


_WORKER_ENV = None


def _oracle_init():
    global _WORKER_ENV
    import torch
    torch.set_num_threads(1)
    _WORKER_ENV = _environment()


def _oracle_job(args):
    slot, built, seed = args
    return slot, oracle_feasibility.assess(_WORKER_ENV, built, seed)


def _verdict(row) -> str:
    """The oracle's verdict on an episode of version 3: "ok" or the reason to replace it."""
    if not (row.n_success > 0 or row.nominal_outcome == "goal"):
        return "unsolvable"
    if not bool(row.solved_after_track):
        return "decided before tracking"
    return "ok" if bool(row.margin_after_track) else "tight"


class _Replacements:
    """Draws candidates of the same kind as a replaced episode, each kind from its own seeds."""

    def __init__(self, env):
        self.env = env
        self.k = Counter()

    def draw(self, it):
        cell, variant = it["cell"], it["variant"]
        if it["source"] == "frozen" and it["test_id"].rsplit("-", 1)[-1].startswith("S"):
            kind, (built, seed, k) = "straight", _frozen_straight(
                self.env, it["class"], variant, self.k["straight"], index_base=V4_FROZEN_SEED_INDEX + 5_000,
                episode_base=V4_FROZEN_EPISODE_SEED + 300)
        elif it["source"] == "frozen":
            kind, (built, seed, k) = "frozen", _frozen_episode(self.env, it, self.k["frozen"])
        elif cell.startswith("FS-"):
            kind, (built, seed, k) = "field", _fs_episode(
                self.env, cell.split("-", 1)[1], variant, is_straight(it["built"]), self.k["field"],
                seed_base=V4_FS_SEED_BASE, episode_base=V4_FS_EPISODE_SEED, namespace="test_v4")
        else:
            layout, code = cell.split("-", 1)
            kind, (built, seed, k) = cell, _layout_episode(self.env, layout, code, variant, self.k[cell])
        self.k[kind] = k
        return built, seed


def _fill_slots(slots, draw, processes):
    """A solvable replacement for every slot; returns ({slot: (scenario, seed)}, log of candidates).

    Candidates are drawn here and graded in a pool of processes, round after round.
    """
    filled, log = {}, []
    with ProcessPoolExecutor(max_workers=processes, initializer=_oracle_init) as pool:
        for number in range(1, V4_ROUNDS + 1):
            open_slots = [i for i in range(len(slots)) if i not in filled]
            if not open_slots:
                break
            jobs = [(i, *draw(slots[i])) for i in open_slots for _ in range(V4_CANDIDATES)]
            print(f"[v4] round {number}: {len(open_slots)} open slots, {len(jobs)} candidates", flush=True)
            for (i, built, seed), (_, grade) in zip(jobs, pool.map(_oracle_job, jobs, chunksize=1)):
                passes = bool(grade["solved_after_track"]) and bool(grade["margin_after_track"])
                log.append({"slot": i, "replaces": slots[i]["test_id"], "round": number, "seed": seed,
                            "passes": passes,
                            **{key: grade[key] for key in ("solved_after_track", "margin_after_track",
                                                           "n_success", "t_track_s", "best_clearance_m")}})
                if passes and i not in filled:
                    filled[i] = (built, seed)
    if len(filled) < len(slots):
        raise SystemExit(f"[v4] {len(slots) - len(filled)} slots still open after {V4_ROUNDS} rounds")
    return filled, log


def _replacement_stem(it) -> str:
    """First part of the name of a replacement; `-R<number>` follows."""
    if it["source"] == "frozen":
        return it["test_id"].rsplit("-", 1)[0]
    if it["cell"].startswith("FS-"):
        return f"{it['cell']}-{it['variant']}"
    return f"P2v4-{it['cell']}-{it['variant']}"


def build_v4(processes: int = 6):
    assert abs(oracle_feasibility.MARGIN_M - V4_MARGIN_M) < 1e-9, "the oracle must use the same margin"
    cached = _load("4.0")
    if cached:
        return cached
    env = _environment()
    v3, v3_report = build_v3()
    grades = pd.read_csv(V4_ORACLE, keep_default_na=False, na_values=[""]).set_index("key")
    missing = [it["test_id"] for it in v3 if f"test:{it['test_id']}" not in grades.index]
    if missing:
        raise SystemExit(f"{len(missing)} v3 episodes have no oracle verdict, e.g. {missing[:3]}")
    verdicts = {it["test_id"]: _verdict(grades.loc[f"test:{it['test_id']}"]) for it in v3}
    slots = [it for it in v3 if verdicts[it["test_id"]] != "ok"]
    reasons = dict(Counter(verdicts[it["test_id"]] for it in slots))
    print(f"[v4] {len(slots)} of {len(v3)} v3 episodes fail the oracle test: {reasons}", flush=True)

    filled, log = _fill_slots(slots, _Replacements(env).draw, processes)
    out_dir("4.0").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out_dir("4.0") / "replacement_candidates.csv", index=False)
    new, numbers = [], Counter()
    for i, it in enumerate(slots):
        built, seed = filled[i]
        stem = _replacement_stem(it)
        numbers[stem] += 1
        name = f"{stem}-R{numbers[stem]:03d}"
        built.case_id = name
        env.reset(seed=seed, options={"generated": built})
        new.append({**{key: it[key] for key in ("source", "cell", "class", "stratum", "variant")},
                    "built": built, "episode_seed": seed, "test_id": name, "origin_id": name,
                    "replaces": it["test_id"], "replaced_tier": verdicts[it["test_id"]],
                    "leg": "straight" if is_straight(built) else "slanted", "panels": len(env.obstacles)})
        print(f"[v4] {name} replaces {it['test_id']} ({verdicts[it['test_id']]})", flush=True)

    replaced = {it["test_id"] for it in slots}
    kept = [it for it in v3 if it["test_id"] not in replaced] + new
    report = {"version": "4.0", "base": "3.0", "base_digest": v3_report["manifest_digest"],
              "episodes": len(kept), "distinct_scenarios": v3_report.get("distinct_scenarios"),
              "removed_near_duplicates": v3_report.get("removed_near_duplicates"),
              "oracle": str(V4_ORACLE.relative_to(ROOT)), "margin_m": V4_MARGIN_M,
              "excluded_by_tier": reasons, "replaced": sorted(replaced),
              "new": [it["test_id"] for it in new], "candidates_graded": len(log),
              "manifest_digest": _manifest_digest(kept)}
    return _save("4.0", kept, report)
