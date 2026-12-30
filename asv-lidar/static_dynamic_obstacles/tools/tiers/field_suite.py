"""Selects the 15 field test cases (`src/field_test_cases.py`): 3 modes x 5 encounters.

    python tools/tiers/field_suite.py --search [--processes 8]    # results/field_suite/candidates.csv
    python tools/tiers/field_suite.py --write                     # choose, and write CASES

Candidates are drawn under the field limits of `paper2_set.py`, with the own ship starting clear of
the panels.  The deployed policy then runs each of them

1. nominal: on the identified vessel model with `NOMINAL_SEEDS` noise seeds; all must reach the goal;
2. robust: `ROBUST_RUNS` times with a randomised vessel model and errors in the start pose and in the
   launch time of the target; the number of goals is the score.

Per case, the best robust score wins, then a run that meets the COLREGs conditions
(`colregs_compliance.py`), then the smallest DCPA.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "tiers"))
sys.path.insert(0, str(ROOT / "tools" / "diagnostics"))

import colregs_compliance as cc
import constant_temp as ct
import constants as cfg
import curriculum
import field_test_cases as ftc
import paper2_set as p2
import train_formulation as tf
from common import load_model, run_episode
from env import ASVLidarEnv
from nominal import nominal_encounter
from ship import VESSEL_LENGTH

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
PROCESSES = 8  # worker processes

OUT = ROOT / "results" / "field_suite"
MODEL = ROOT / "runs" / "sac_formulation_seed0_bl3" / "best_model.zip"
# Seed blocks that no other set uses
SEED_BASE = 860_000
SEEDS_PER_CELL = 1_000
EPISODE_SEED_BASE = 880_000
NOMINAL_SEEDS = 10
ROBUST_RUNS = 10
HEADING_JITTER_DEG = 5.0
LATERAL_JITTER_M = 0.20
LAUNCH_JITTER_S = 1.0
START_GAP_M = 0.30
WANTED = 6                               # candidates to keep per cell
MAX_TRIES = 300


def cells() -> List[Dict]:
    return [{"index": i, "mode": mode, "layout": layout, "code": code, "name": ftc.case_name(mode, code)}
            for i, (mode, layout, code) in enumerate(
                (m, lay, c) for m in ftc.MODES for lay in ftc.MODE_LAYOUTS[m] for c in ftc.ENCOUNTERS.values())]


class PerturbedEnv(ASVLidarEnv):
    """Starts with an error in heading and lateral position."""
    perturb: Dict = {}

    def _apply_initial_conditions(self, options: dict) -> None:
        super()._apply_initial_conditions({**options, **self.perturb})


def start_clear(env, built, seed: int) -> bool:
    env.reset(seed=seed, options={"generated": copy.deepcopy(built)})
    if env.collision_kind(env.hull_polygon()) is not None:
        return False
    hull = np.asarray(env.hull_polygon(), dtype=float)
    return all(p2.polygon_distance(hull, np.asarray(poly, dtype=float)) >= START_GAP_M for poly in env.obstacles)


def nominal_check(env, built, seed: int) -> Dict:
    """`paper2_set.nominal_check`, also for the open basin, where there is no panel to clear."""
    if (built.flags or {}).get("fixed_obstacles"):
        return p2.nominal_check(env, built, seed)
    env.reset(seed=seed, options={"generated": built})
    nominal = nominal_encounter(env)
    track = nominal["target"]
    if not len(track):
        return {"clearance": np.inf, "turned": 0.0, "t_stop": None, "cpa_t": None}
    moved = np.hypot(np.diff(track[:, 0]), np.diff(track[:, 1])) > 1e-9
    t_stop = None if moved.all() else float(np.argmin(moved) * nominal["dt"])
    return {"clearance": np.inf, "turned": nominal["turned_deg"], "t_stop": t_stop, "cpa_t": nominal.get("cpa_t")}


def launched(built, dt: float):
    """The target launched `dt` seconds early (or late, if negative), as (scenario, dt).

    Unchanged if it would then start outside the field limits."""
    b = copy.deepcopy(built)
    h, s = math.radians(float(b.target_heading)), float(b.target_speed) * dt
    x, y = float(b.target_spawn[0]) + s * math.sin(h), float(b.target_spawn[1]) + s * math.cos(h)
    m = ct.FIELD_WALL_MARGIN_M + 0.5 * VESSEL_LENGTH
    if not (m <= x <= cfg.MAP_WIDTH - m and m <= y <= cfg.MAP_HEIGHT - m):
        return built, 0.0
    b.target_spawn = (x, y)
    return b, dt


_W: Dict = {}


def _init() -> None:
    torch.set_num_threads(1)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    _W["model"] = load_model(MODEL)
    _W["check"] = ASVLidarEnv(render_mode=None, emergency_stop=False)
    _W["nominal"] = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                vessel_randomisation=None)
    _W["robust"] = PerturbedEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                vessel_randomisation=cfg.VESSEL_RANDOMISATION_SCALE)


def rule_check(row: Dict, built) -> Dict:
    traj = row.get("_traj")
    if traj is None or "tgt_x" not in traj:
        return {}
    side = (built.flags or {}).get("side", "")
    out = cc.episode({"class": built.encounter_class, "crossing_side": side or "", "outcome": row["outcome"],
                      "variant": "FIX", "test_id": built.case_id}, traj)
    return {k: out.get(k) for k in ("rule_compliant", "first_manoeuvre", "target_side_at_cpa", "crossed_ahead", "cpa_m")}


def search_cell(cell: Dict) -> List[Dict]:
    """Candidates of one cell.

    Optional keys of `cell`: `start` (first try), `max_tries`, `wanted`, and `require_rule`, which
    keeps only candidates that meet the COLREGs conditions.
    """
    model = _W["model"]
    lo, hi = ct.FIELD_TARGET_SPEED_RANGE
    rows, kept = [], 0
    require_rule = bool(cell.get("require_rule", False))
    wanted = int(cell.get("wanted", WANTED))
    for k in range(int(cell.get("start", 0)), int(cell.get("max_tries", MAX_TRIES))):
        gseed = SEED_BASE + cell["index"] * SEEDS_PER_CELL + k
        eseed = EPISODE_SEED_BASE + cell["index"] * SEEDS_PER_CELL + k
        built = ftc.build(cell["name"], cell["layout"], cell["code"], gseed)
        if built is None or not lo <= float(built.target_speed) <= hi:
            continue
        if not start_clear(_W["check"], built, eseed):
            continue
        if not p2.field_feasible(nominal_check(_W["check"], copy.deepcopy(built), eseed)):
            continue
        row = {**{k2: cell[k2] for k2 in ("mode", "layout", "code", "name")}, "generator_seed": gseed,
               "episode_seed": eseed, "digest": built.digest(), "target_x": float(built.target_spawn[0]),
               "target_y": float(built.target_spawn[1]), "target_heading": float(built.target_heading) % 360.0,
               "target_speed": float(built.target_speed), "own_x": float(built.own_spawn[0]),
               "own_y": float(built.own_spawn[1]), "own_heading": float(built.own_heading) % 360.0,
               "dcpa_m": float(built.dcpa_m), "tcpa_s": float(built.tcpa_s), "ct_deg": float(built.ct_deg)}
        goals, first = 0, None
        for j in range(NOMINAL_SEEDS):
            r = run_episode(_W["nominal"], copy.deepcopy(built), eseed + 10_000 * j, "model", model,
                            keep_traj=(j == 0))
            if j == 0:
                first = r
                if require_rule and r["outcome"] == "goal" and rule_check(r, built).get("rule_compliant") != 1.0:
                    row["nominal_failure"] = "rule_conditions"
                    break
            if r["outcome"] != "goal":
                row["nominal_failure"] = r["outcome"]
                break
            goals += 1
        row["nominal_goals"], row["nominal_runs"] = goals, j + 1
        row.update(nominal_time_s=first["completion_time_s"], nominal_min_target_range=first["min_target_range"],
                   **{f"rule_{k2}": v for k2, v in rule_check(first, built).items()})
        if goals == NOMINAL_SEEDS:
            rng = np.random.default_rng(eseed + 50_000)
            robust, failures = 0, []
            for j in range(ROBUST_RUNS):
                dh = float(rng.uniform(-HEADING_JITTER_DEG, HEADING_JITTER_DEG))
                dl = float(rng.uniform(-LATERAL_JITTER_M, LATERAL_JITTER_M))
                b, dt = launched(built, float(rng.uniform(-LAUNCH_JITTER_S, LAUNCH_JITTER_S)))
                _W["robust"].perturb = {"initial_heading_error_deg": dh, "initial_lateral_offset_m": dl}
                try:
                    r = run_episode(_W["robust"], b, eseed + 20_000 + j, "model", model)
                    outcome = r["outcome"]
                except ValueError:
                    outcome = "start_in_contact"
                robust += outcome == "goal"
                if outcome != "goal":
                    failures.append(outcome)
            row.update(robust_goals=robust, robust_runs=ROBUST_RUNS, robust_failures=";".join(failures))
            kept += (not require_rule) or robust >= ROBUST_RUNS - 1
        rows.append(row)
        if kept >= wanted:
            break
    return rows


def extend(processes: int) -> None:
    """Search further in the cells without a case that meets the COLREGs conditions and is robust."""
    df = pd.read_csv(OUT / "candidates.csv")
    k = df[df.nominal_goals == NOMINAL_SEEDS]
    good = set(k[(k.rule_rule_compliant == 1.0) & (k.robust_goals >= ROBUST_RUNS - 1)].name)
    jobs = []
    for c in cells():
        if c["name"] in good:
            continue
        cell_rows = df[(df.name == c["name"]) & (df.layout == c["layout"])]
        start = int((cell_rows.generator_seed - SEED_BASE - c["index"] * SEEDS_PER_CELL).max()) + 1 if len(cell_rows) else MAX_TRIES
        if start >= SEEDS_PER_CELL or (len(cell_rows) == 0 and c["layout"] != "OPEN"):
            continue                     # no candidate at all: not extended
        jobs.append({**c, "start": start, "max_tries": SEEDS_PER_CELL, "require_rule": True, "wanted": 2})
    print("extending:", [(j["name"], j["layout"], j["start"]) for j in jobs], flush=True)
    t0, rows = time.time(), []
    with Pool(min(processes, len(jobs)), initializer=_init) as pool:
        for results in pool.imap_unordered(search_cell, jobs):
            rows += results
            ok = [r for r in results if r.get("nominal_goals") == NOMINAL_SEEDS]
            c = results[0] if results else {}
            print(f"{c.get('name', '?')} {c.get('layout', '?')}: {len(results)} more candidates, {len(ok)} kept "
                  f"(robust {[r.get('robust_goals') for r in ok]}) ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "candidates_ext.csv", index=False)


def search(processes: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows: List[Dict] = []
    with Pool(processes, initializer=_init) as pool:
        for results in pool.imap_unordered(search_cell, cells()):
            rows += results
            kept = [r for r in results if r.get("nominal_goals") == NOMINAL_SEEDS]
            c = results[0] if results else {}
            print(f"{c.get('name', '?')} {c.get('layout', '?')}: {len(results)} candidates, {len(kept)} kept, "
                  f"best robust {max((r['robust_goals'] for r in kept), default='-')} ({time.time() - t0:.0f} s)",
                  flush=True)
    pd.DataFrame(rows).sort_values(["mode", "code", "layout", "generator_seed"]).to_csv(OUT / "candidates.csv", index=False)
    print(f"{len(rows)} candidates -> {OUT / 'candidates.csv'}")


def select(df: pd.DataFrame) -> pd.DataFrame:
    kept = df[df.nominal_goals == NOMINAL_SEEDS].copy()
    kept["rule_ok"] = kept["rule_rule_compliant"].fillna(0.0).astype(float)
    kept["abs_dcpa"] = kept["dcpa_m"].abs()
    kept = kept.sort_values(["name", "robust_goals", "rule_ok", "abs_dcpa"], ascending=[True, False, False, True])
    return kept.groupby("name", sort=False).head(1).set_index("name")


def write(df: pd.DataFrame) -> None:
    chosen = select(df)
    missing = [c["name"] for c in cells() if c["name"] not in chosen.index]
    if missing:
        raise SystemExit(f"no kept candidate for {sorted(set(missing))}")
    cases = {}
    for mode in ftc.MODES:
        for number, code in ftc.ENCOUNTERS.items():
            name = f"{mode}_{number}"
            r = chosen.loc[name]
            built = ftc.build(name, r.layout, code, int(r.generator_seed))
            if built.digest() != r.digest:
                raise SystemExit(f"{name}: rebuilt digest differs")
            cases[name] = {
                "mode": mode, "encounter": code, "layout": r.layout, "generator_seed": int(r.generator_seed),
                "episode_seed": int(r.episode_seed), "digest": r.digest,
                "own_at_t0": [round(float(built.own_spawn[0]), 2), round(float(built.own_spawn[1]), 2)],
                "own_heading_deg": round(float(built.own_heading) % 360.0, 1),
                "target_start": [round(float(built.target_spawn[0]), 2), round(float(built.target_spawn[1]), 2)],
                "target_heading_deg": round(float(built.target_heading) % 360.0, 1),
                "target_speed_mps": round(float(built.target_speed), 2),
                "tcpa_s": round(float(built.tcpa_s), 1), "dcpa_m": round(float(built.dcpa_m), 2),
                "nominal": f"{int(r.nominal_goals)}/{NOMINAL_SEEDS}",
                "robust": f"{int(r.robust_goals)}/{ROBUST_RUNS}",
                "rule_conditions_met": bool(r.rule_ok),
                "nominal_time_s": round(float(r.nominal_time_s), 1),
                "nominal_min_target_range_m": round(float(r.nominal_min_target_range), 2)}
    lines = ["CASES: Dict[str, Dict] = {"]
    for name, c in cases.items():
        body = ",\n        ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in c.items())
        lines.append(f"    {json.dumps(name)}: {{\n        {body}}},")
    lines.append("}")
    block = "\n".join(lines).replace("true", "True").replace("false", "False")
    path = ROOT / "src" / "field_test_cases.py"
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"# BEGIN CASES\n.*?# END CASES", "# BEGIN CASES\n" + block + "\n# END CASES", text, flags=re.S)
    path.write_text(new, encoding="utf-8", newline="\n")     # the file's own LF endings
    chosen.reset_index().to_csv(OUT / "selection.csv", index=False)
    print(f"{len(cases)} cases -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--extend", action="store_true", help="search further where no rule-consistent case was kept")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    args = ap.parse_args()
    if args.search:
        search(args.processes)
    if args.extend:
        extend(args.processes)
    if args.write:
        parts = [pd.read_csv(OUT / "candidates.csv")]
        if (OUT / "candidates_ext.csv").exists():
            parts.append(pd.read_csv(OUT / "candidates_ext.csv"))
        write(pd.concat(parts, ignore_index=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
