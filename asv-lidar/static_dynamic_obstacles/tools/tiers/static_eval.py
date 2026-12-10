"""Static evaluation set (thesis plan section 5, item 1, "Run 1"; 2026-12-10).

Evaluation only: no training, no change to the frozen formulation (baseline-v3,
formulation digest 03a9c0c22f53ee0b).  The test set (v4) holds only 30 no-target
episodes, all coupled with three panels, so it gives no clean static evidence by
obstacle count; this set does.

**The set.**  No target; 0, 1, 2 or 3 panels; in the basin and in channels.  Eight
cells (stratum x panel count), `PER_CELL` episodes each.  Channels follow the Paper 3
test set's rule (v1.1, 2026-12-10: channels below 5 m are not part of Paper 3): the
nominal width is drawn per episode from `suite.width_strata()["channel"]` (7.5-10 m)
with `test_set._frozen_episode`'s call, `default_rng(seed + 7).uniform(...)`, and
passed to the stage-5 generator, which keeps its varying-width profile.  v1.0 drew
the stage-5 width (3.5-10 m); its channel cells and results are in
`results/static_eval/superseded_narrow_channels/`, not to be reported.  The basin
cells are v1.0's, regenerated from the same seeds and checked identical.  Scenarios come from the
frozen generator (`scenario.ScenarioGenerator(stage=5)`, class `no_target`, the
geometry forced per stratum); the panel count is set on the scenario and the
environment places the panels at reset from the episode seed, as in training.

**Seeds.**  Blocks no training, validation or test draw uses: basin generator seeds
`GEN_SEED_BASE + cell x 10,000 + k`, episode seeds `EPISODE_SEED_BASE + cell x
10,000 + k`; channel (v1.1) generator seeds `CHANNEL_GEN_SEED_BASE + cell x 10,000 + k`,
episode seeds `CHANNEL_EPISODE_SEED_BASE + cell x 10,000 + k` (k counts every draw of
the cell, accepted or not; v1.0's channel seeds are not reused).  Blocks in use
elsewhere: training 0-99,999 (generator) and 100,000 x (seed + 1) (environment
resets, seeds 0-2); validation 200,000-209,999, 350,000+ and 360,000+; test
300,000-349,999 (frozen_eval, Paper 2 set 310,000-339,999, v4 342,000+),
400,000-409,999, 450,000+/650,000+ (v3), 470,000+, 496,000-499,999,
600,000+/800,000+ (v4); studies 400,000-409,999 and 500,000-509,999; field
suite 860,000+, 880,000+, 980,000+, 985,000+; evaluation episodes 700,000+ and
900,000+.  Nothing uses 2,000,000 or above.

**Acceptance**, in draw order, as the test set's regenerated episodes:
1. the generator returns a scenario;
2. all requested panels are placed at reset (none thinned for feasibility);
3. the own hull starts `START_GAP_M` (0.30 m) clear of every panel (test set v2/v3 rule);
4. the oracle (`src/oracle_feasibility.py`) solves it after tracking with
   `MARGIN_M` clearance (`solved_after_track` and `margin_after_track`), the v4 rule.
A rejected draw is replaced by the next draw of the cell; every rejection is
recorded in `replacements.csv`.

**Digest.**  sha256 over the sorted JSON of {test_id: [scenario digest, episode
seed, realised panel polygons rounded to 1e-6 m]} (the test-set recipe plus the
seed and panels, since the panels are placed at reset).

**Runs** (safety layer off; the test set's evaluation pool, one torch thread per
worker): the deployed policy (SAC seed 0, best validation checkpoint), LOS-PID + DWA
and the encounter-specific VO, both at comparators-v2 (digest 617782d1483005d7).

    python tools/tiers/static_eval.py --build
    python tools/tiers/static_eval.py --model runs/sac_formulation_seed0_bl3/kept_best_3M/best_model.zip --tag sacs0_bl3
    python tools/tiers/static_eval.py --policy los_dwa --tag los_dwa_v2
    python tools/tiers/static_eval.py --report            # summary.md and the figure

Outputs in `results/static_eval/`: `definition.csv`/`.json`, `replacements.csv`,
`set.pkl`, per run `<tag>/episodes.csv`, `<tag>/trajectories_off.npz`,
`<tag>/summary.txt`; then `summary.md`, `summary_table.csv`, `figure_data.csv`,
`static_eval_by_panels.png`/`.pdf`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "tiers"))

import constants as cfg  # noqa: E402
import curriculum  # noqa: E402
import train_formulation as tf  # noqa: E402
from common import run_pool  # noqa: E402

OUT = ROOT / "results" / "static_eval"
VERSION = "1.1"
PER_CELL = 100
STRATA = ("basin", "channel")
PANELS = (0, 1, 2, 3)
GEN_SEED_BASE = 2_000_000
EPISODE_SEED_BASE = 2_500_000
CHANNEL_GEN_SEED_BASE = 3_000_000      # v1.1 channel cells (test-set width rule)
CHANNEL_EPISODE_SEED_BASE = 3_500_000
V10_DEFINITION = OUT / "superseded_narrow_channels" / "definition_v1.0.csv"   # basin check
CELL_BLOCK = 10_000
START_GAP_M = 0.30
DRAW_BATCH = 12                  # extra draws per round beyond the open slots
MAX_ROUNDS = 10
FORMULATION_DIGEST = "03a9c0c22f53ee0b"
COMPARATORS = ROOT / "configs" / "comparators_v2.json"


def cells():
    return [(s, n) for s in STRATA for n in PANELS]


def cell_name(stratum, n):
    return f"{stratum}-{n}p"


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _env():
    from env import ASVLidarEnv
    return ASVLidarEnv(render_mode=None, emergency_stop=False)


def _start_clear(env, gap=START_GAP_M) -> float:
    """Smallest hull-to-panel distance at reset (inf with no panels); -1 in contact."""
    import paper2_set as p2
    hull = np.asarray(env.hull_polygon(), dtype=float)
    if env.collision_kind(env.hull_polygon()) is not None:
        return -1.0
    d = [p2.polygon_distance(hull, np.asarray(poly, dtype=float)) for poly in env.obstacles]
    return float(min(d)) if d else float("inf")


def _prefix(stratum):
    return "SE-BAS" if stratum == "basin" else "SE-CH75"


def _draw(env, gen, c_index, stratum, n, k):
    """Draw k of a cell: (item or None, rejection reason or "")."""
    import suite
    gb, eb = (GEN_SEED_BASE, EPISODE_SEED_BASE) if stratum == "basin" else (CHANNEL_GEN_SEED_BASE,
                                                                            CHANNEL_EPISODE_SEED_BASE)
    seed = gb + c_index * CELL_BLOCK + k
    episode_seed = eb + c_index * CELL_BLOCK + k
    # Channels: the test set's per-episode width draw (test_set._frozen_episode).
    width = (None if stratum == "basin"
             else float(np.random.default_rng(seed + 7).uniform(*suite.width_strata()["channel"])))
    built = gen.sample(seed, case_id=f"{_prefix(stratum)}-{n}P-k{k:04d}", encounter_class="no_target",
                       width=width, geometry_mode=stratum, flags={"stratum": stratum})
    base = {"cell": cell_name(stratum, n), "stratum": stratum, "panels_requested": n, "k": k,
            "generator_seed": seed, "episode_seed": episode_seed}
    if built is None:
        return None, {**base, "reason": "generator cap-out"}
    built.n_obstacles = int(n)
    env.reset(seed=episode_seed, options={"generated": built})
    placed = len(env.obstacles)
    if placed != n:
        return None, {**base, "reason": f"panels placed {placed} of {n}"}
    gap = _start_clear(env)
    if gap < START_GAP_M:
        return None, {**base, "reason": f"start {gap:.3f} m from a panel (< {START_GAP_M} m)"}
    item = {**base, "built": built, "panels": placed,
            "panel_polygons": [[(round(float(x), 6), round(float(y), 6)) for x, y in poly] for poly in env.obstacles],
            "start_gap_m": gap, "width": float(built.nominal_width),
            "slant_deg": float(getattr(built, "slant_realised_deg", 0.0) or 0.0),
            "bend_deg": float(built.bend_deg or 0.0), "path_length_m": float(env.path.length),
            "layout_redraws": int(getattr(env, "layout_redraws", 0)),
            "layout_thinned": int(getattr(env, "layout_thinned", 0))}
    return item, None


_ORACLE = {}


def _oracle_init():
    import torch
    torch.set_num_threads(1)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    _ORACLE["env"] = _env()


def _oracle_job(args):
    import oracle_feasibility as of
    key, built, seed = args
    return key, of.assess(_ORACLE["env"], built, seed)


def _manifest_digest(kept) -> str:
    blob = {it["test_id"]: [it["built"].digest(), int(it["episode_seed"]), it["panel_polygons"]] for it in kept}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(processes: int = 10, per_cell: int = PER_CELL):
    import oracle_feasibility as of
    import scenario as scn
    cache, meta = OUT / "set.pkl", OUT / "definition.json"
    if cache.exists() and meta.exists():
        with open(cache, "rb") as fh:
            kept, report = pickle.load(fh)
        if (report.get("manifest_digest") == json.loads(meta.read_text()).get("manifest_digest")
                and report.get("per_cell") == per_cell):
            return kept, report
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    env = _env()
    t0 = time.time()
    rejected, kept = [], []
    with ProcessPoolExecutor(max_workers=processes, initializer=_oracle_init) as pool:
        for c_index, (stratum, n) in enumerate(cells()):
            gen = scn.ScenarioGenerator(stage=5, seed_namespace="static_eval")
            accepted, k, rnd = [], 0, 0
            while len(accepted) < per_cell:
                rnd += 1
                if rnd > MAX_ROUNDS:
                    raise SystemExit(f"{cell_name(stratum, n)}: {len(accepted)} of {per_cell} after {MAX_ROUNDS} rounds")
                want = per_cell - len(accepted) + DRAW_BATCH
                batch = []
                while len(batch) < want:
                    item, rej = _draw(env, gen, c_index, stratum, n, k)
                    k += 1
                    if rej:
                        rejected.append(rej)
                    else:
                        batch.append(item)
                jobs = [(i, it["built"], it["episode_seed"]) for i, it in enumerate(batch)]
                for (i, rep) in pool.map(_oracle_job, jobs, chunksize=1):
                    it = batch[i]
                    it["oracle"] = {kk: rep[kk] for kk in ("nominal_outcome", "nominal_clearance_m", "solved_after_track",
                                                           "margin_after_track", "n_success", "best_clearance_m",
                                                           "best_plan", "oracle_s")}
                    if bool(rep["solved_after_track"]) and bool(rep["margin_after_track"]):
                        accepted.append(it)
                    else:
                        why = ("unsolvable" if not (rep["n_success"] > 0 or rep["nominal_outcome"] == "goal")
                               else "tight (no solution keeps the margin)")
                        rejected.append({**{kk: it[kk] for kk in ("cell", "stratum", "panels_requested", "k",
                                                                  "generator_seed", "episode_seed")},
                                         "reason": f"oracle: {why}", "nominal_outcome": rep["nominal_outcome"],
                                         "nominal_clearance_m": rep["nominal_clearance_m"],
                                         "best_clearance_m": rep["best_clearance_m"]})
                accepted.sort(key=lambda it: it["k"])
            # Accept in draw order: the first `per_cell` passing draws.  Later passing
            # draws of the last batch are surplus, not rejections.
            accepted = accepted[:per_cell]
            last_k = accepted[-1]["k"]
            rejected = [r for r in rejected if not (r["cell"] == cell_name(stratum, n) and r["k"] > last_k)]
            for j, it in enumerate(accepted):
                it["test_id"] = f"{_prefix(stratum)}-{n}P-{j + 1:03d}"
                it["built"].case_id = it["test_id"]
            kept += accepted
            print(f"[build] {cell_name(stratum, n)}: {per_cell} accepted from {last_k + 1} draws "
                  f"({sum(r['cell'] == cell_name(stratum, n) for r in rejected)} rejected), {time.time() - t0:.0f} s",
                  flush=True)
    by_reason = Counter((r["cell"], r["reason"].split(" (")[0] if r["reason"].startswith("oracle") else
                         ("start clearance" if r["reason"].startswith("start") else r["reason"])) for r in rejected)
    report = {
        "name": "static evaluation set", "version": VERSION, "built": time.strftime("%Y-%m-%d %H:%M"),
        "purpose": "thesis plan section 5 item 1 (Run 1): static-only evaluation by panel count, no target",
        "formulation": f"baseline-v3 (formulation digest {FORMULATION_DIGEST}), unchanged",
        "generator": "scenario.ScenarioGenerator(stage=5), encounter_class no_target, geometry forced per stratum",
        "stage5": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.CURRICULUM_STAGES[5].items()
                   if k in ("width", "vary", "bend", "slant_max")},
        "channel_width_rule": "nominal width uniform on suite.width_strata()['channel'] = "
                              f"{list(__import__('suite').width_strata()['channel'])} m, "
                              "default_rng(generator seed + 7).uniform (test_set._frozen_episode), varying-width profile kept",
        "supersedes": "1.0 (channels drawn at the stage-5 width 3.5-10 m; results/static_eval/superseded_narrow_channels/)",
        "cells": [cell_name(s, n) for s, n in cells()], "per_cell": per_cell, "episodes": len(kept),
        "seed_block": {"basin_generator": f"{GEN_SEED_BASE:,} + cell x {CELL_BLOCK:,} + k",
                       "basin_episode": f"{EPISODE_SEED_BASE:,} + cell x {CELL_BLOCK:,} + k",
                       "channel_generator": f"{CHANNEL_GEN_SEED_BASE:,} + cell x {CELL_BLOCK:,} + k",
                       "channel_episode": f"{CHANNEL_EPISODE_SEED_BASE:,} + cell x {CELL_BLOCK:,} + k",
                       "used": {"basin generator": [min(it["generator_seed"] for it in kept if it["stratum"] == "basin"),
                                                    max(it["generator_seed"] for it in kept if it["stratum"] == "basin")],
                                "basin episode": [min(it["episode_seed"] for it in kept if it["stratum"] == "basin"),
                                                  max(it["episode_seed"] for it in kept if it["stratum"] == "basin")],
                                "channel generator": [min(it["generator_seed"] for it in kept if it["stratum"] == "channel"),
                                                      max(it["generator_seed"] for it in kept if it["stratum"] == "channel")],
                                "channel episode": [min(it["episode_seed"] for it in kept if it["stratum"] == "channel"),
                                                    max(it["episode_seed"] for it in kept if it["stratum"] == "channel")]},
                       "cell_order": [cell_name(s, n) for s, n in cells()],
                       "unused_elsewhere": "no training, validation, test or study draw uses 2,000,000 or above"},
        "acceptance": {"panels_placed": "all requested", "start_gap_m": START_GAP_M,
                       "oracle": "solved_after_track and margin_after_track", "oracle_margin_m": of.MARGIN_M},
        "draws": int(sum(1 for _ in kept) + len(rejected)), "rejected": len(rejected),
        "rejected_by_cell_and_reason": {f"{c} | {r}": v for (c, r), v in sorted(by_reason.items())},
        "manifest_digest_recipe": "sha256 of sorted JSON {test_id: [scenario digest, episode seed, panel polygons]}",
        "build_s": round(time.time() - t0, 1),
    }
    report["manifest_digest"] = _manifest_digest(kept)
    report["basin_check"] = _check_basin(kept)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rejected).to_csv(OUT / "replacements.csv", index=False)
    with open(cache, "wb") as fh:
        pickle.dump((kept, report), fh)
    return kept, report


def _check_basin(kept) -> str:
    """The basin cells must be v1.0's: same ids, scenario digests, seeds and panels."""
    if not V10_DEFINITION.exists():
        return "v1.0 definition not found; not checked"
    old = pd.read_csv(V10_DEFINITION)
    old = old[old.stratum == "basin"].set_index("test_id")
    new = {it["test_id"]: it for it in kept if it["stratum"] == "basin"}
    bad = [t for t in old.index if t not in new or new[t]["built"].digest() != old.loc[t, "digest"]
           or int(new[t]["episode_seed"]) != int(old.loc[t, "episode_seed"])
           or json.dumps(new[t]["panel_polygons"]) != old.loc[t, "panel_polygons"]]
    if bad or len(new) != len(old):
        raise SystemExit(f"basin cells differ from v1.0: {len(bad)} episodes, e.g. {bad[:3]}")
    return f"identical to v1.0 ({len(old)} basin episodes: ids, scenario digests, episode seeds, panel polygons)"


def write_definition(kept, report):
    rows = [{"test_id": it["test_id"], "cell": it["cell"], "stratum": it["stratum"], "panels": it["panels"],
             "generator_seed": it["generator_seed"], "episode_seed": it["episode_seed"], "draw_k": it["k"],
             "width_m": round(it["width"], 4), "slant_deg": round(it["slant_deg"], 3), "bend_deg": round(it["bend_deg"], 3),
             "path_length_m": round(it["path_length_m"], 4), "start_gap_m": round(it["start_gap_m"], 4)
             if math.isfinite(it["start_gap_m"]) else "", "layout_redraws": it["layout_redraws"],
             **{f"oracle_{k}": v for k, v in it["oracle"].items() if k != "oracle_s"},
             "panel_polygons": json.dumps(it["panel_polygons"]), "digest": it["built"].digest()} for it in kept]
    pd.DataFrame(rows).to_csv(OUT / "definition.csv", index=False)
    (OUT / "definition.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
def evaluate(kept, report, *, tag, processes, model=None, policy="model", stratum=None):
    """Run the set, or only one stratum (`stratum`), keeping the run's existing rows
    and trajectories of the other stratum (v1.1: basin rows are v1.0's)."""
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    run = [it for it in kept if stratum is None or it["stratum"] == stratum]
    keep_ids = {it["test_id"] for it in kept} - {it["test_id"] for it in run}
    old_rows, old_traj = pd.DataFrame(), {}
    if keep_ids:
        old_rows = pd.read_csv(out / "episodes.csv")
        old_rows = old_rows[old_rows.test_id.isin(keep_ids)]
        if set(old_rows.test_id) != keep_ids:
            raise SystemExit(f"[{tag}] {len(keep_ids - set(old_rows.test_id))} kept episodes have no row")
        with np.load(out / "trajectories_off.npz") as z:
            old_traj = {k: z[k] for k in z.files if k.split("|")[0] in keep_ids}
        print(f"[{tag}] keeping {len(old_rows)} rows; evaluating {len(run)} episodes", flush=True)
    jobs = [(it["built"], it["episode_seed"], policy, None,
             {"test_id": it["test_id"], "cell": it["cell"], "stratum": it["stratum"], "panels": it["panels"],
              "_keep_traj": True}) for it in run]
    rows = run_pool(jobs, model_path=model, processes=processes,
                    overrides={"EMERGENCY_STOP_ENABLED": False, "SAFETY_VERSION": 1})
    trajs = {r["test_id"]: r.pop("_traj") for r in rows if "_traj" in r}
    np.savez_compressed(out / "trajectories_off.npz",
                        **old_traj, **{f"{tid}|{k}": v for tid, tr in trajs.items() for k, v in tr.items()})
    d = pd.DataFrame(rows)
    d["safety"] = "off"
    d = pd.concat([old_rows, d], ignore_index=True) if len(old_rows) else d
    order = {it["test_id"]: i for i, it in enumerate(kept)}
    d = d.sort_values("test_id", key=lambda s: s.map(order)).reset_index(drop=True)
    d.to_csv(out / "episodes.csv", index=False)
    g = d.groupby(["stratum", "panels"])
    s = pd.DataFrame({"n": g.size(), "success": g.apply(lambda x: (x.outcome == "goal").mean(), include_groups=False),
                      "coll_obstacle": g.apply(lambda x: (x.outcome == "collision:obstacle").mean(), include_groups=False),
                      "coll_boundary": g.apply(lambda x: (x.outcome == "collision:boundary").mean(), include_groups=False),
                      "timeout": g.apply(lambda x: (x.outcome == "timeout").mean(), include_groups=False)}).round(3)
    src = str(model.relative_to(ROOT)) if model else "classical: " + policy
    text = (f"Static evaluation set {VERSION} ({tag}) -- {src}\n{len(kept)} episodes, digest "
            f"{report['manifest_digest'][:16]}, safety off, {time.time() - t0:.0f} s\n\n{s.to_string()}\n")
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--policy", help="classical comparator: los_dwa or encounter_vo")
    ap.add_argument("--tag")
    ap.add_argument("--processes", type=int, default=10)
    ap.add_argument("--per-cell", type=int, default=PER_CELL)
    ap.add_argument("--stratum", choices=("basin", "channel"),
                    help="evaluate only this stratum, keeping the run's rows of the other")
    ap.add_argument("--report", action="store_true", help="write summary.md and the figure")
    args = ap.parse_args()
    if args.report:
        import static_eval_report
        return static_eval_report.main()
    kept, report = build(processes=args.processes, per_cell=args.per_cell)
    write_definition(kept, report)
    print(f"static evaluation set {VERSION}: {len(kept)} episodes, {report['rejected']} draws rejected, "
          f"digest {report['manifest_digest'][:16]}", flush=True)
    if args.policy:
        if args.policy in ("los_dwa", "encounter_vo"):
            import subprocess
            chk = subprocess.run([sys.executable, str(ROOT / "tools" / "diagnostics" / "comparators_config.py"),
                                  "--check", str(COMPARATORS)], capture_output=True, text=True)
            print(chk.stdout.strip(), flush=True)
            if chk.returncode:
                raise SystemExit("comparator settings differ from comparators-v2")
        evaluate(kept, report, tag=args.tag or args.policy, processes=args.processes, policy=args.policy,
                 stratum=args.stratum)
    elif args.model:
        model = args.model if args.model.is_absolute() else ROOT / args.model
        evaluate(kept, report, tag=args.tag or model.parent.name, processes=args.processes, model=model,
                 stratum=args.stratum)
    return 0


if __name__ == "__main__":
    sys.exit(main())
