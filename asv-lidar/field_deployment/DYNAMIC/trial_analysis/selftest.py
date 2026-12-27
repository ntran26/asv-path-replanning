"""Self-test of the trial analysis on the synthetic session (`synthetic.py`).

Checks, each against a simulated reference:

1. rule checks: `trial_metrics.encounter_behaviour` on the logged run and its ground truth
   against `colregs_compliance.episode` on the simulator's own trajectory;
2. twin reproduction: the twin of each run with the episode's own plant draw and seed, the
   own ship and target from the ground truth, must reproduce the episode (outcome, track);
3. metrics: the field metrics of each run against `run_episode`'s on that reproduction;
4. layer: a stop by the safety layer counts only while the run goes on, in shadow and in control;
5. twins of several sessions: table F3 finds each run's in its own session folder;
6. open loop: the logged commands through the episode's own plant must predict the track far
   better than through another parameter set.

    python selftest.py [--session DIR]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import trial_io as tio
import trial_metrics as tm
import make_tables
import twin as twinmod
import open_loop as ol
import synthetic

import colregs_compliance as cc  # noqa: E402
import ship as shipmod  # noqa: E402

RULE_FIELDS = ("rule_compliant", "first_manoeuvre", "target_side_at_cpa", "crossed_ahead")
METRICS = ("min_target_range", "min_obstacle_clearance", "min_boundary_clearance", "path_efficiency", "rms_cte",
           "mean_speed")


def sim_reference(session: Path, inp: tio.TrialInputs) -> dict:
    return json.loads((session / "ground_truth" / f"{inp.run.run_id}_sim.json").read_text())


def check_rules(session: Path, inputs) -> list:
    out = []
    for inp in inputs:
        field = tm.encounter_behaviour(inp)
        if field is None:
            continue
        ref = sim_reference(session, inp)
        own, tgt = inp.own_gt, inp.target
        cls, side = tio.ENCOUNTER_CLASS[inp.sheet["encounter"]]
        tr = {"own_x": own.x, "own_y": own.y, "own_h": own.heading_unwrapped % 360.0, "own_u": own.speed,
              "tgt_x": tgt.x, "tgt_y": tgt.y, "tgt_h": tgt.heading_unwrapped % 360.0,
              "engaged": np.array(ref["engaged"], dtype=bool), "path": inp.run.path}
        sim = cc.episode({"class": cls, "crossing_side": side, "outcome": ref["outcome"], "variant": "FIX",
                          "test_id": inp.run.run_id}, tr)
        diffs = {k: (field[k], sim[k]) for k in RULE_FIELDS if not (field[k] == sim[k] or
                 (isinstance(field[k], float) and np.isnan(field[k]) and np.isnan(sim[k])))}
        out.append({"run_id": inp.run.run_id, "agree": not diffs, "differences": diffs,
                    "cpa_field": round(field["cpa_m"], 4), "cpa_sim": round(sim["cpa_m"], 4)})
    return out


def check_twins(session: Path, inputs) -> list:
    twinmod._init(twinmod.pb.DEFAULT_MODEL)
    out = []
    for inp in inputs:
        ref = sim_reference(session, inp)
        spec = twinmod.twin_spec(inp)
        row = twinmod._twin_job((spec, "episode_plant", None, int(ref["seed"]), True))
        tr = row.pop("_traj")
        n = min(len(tr["own_x"]), len(inp.own_gt.x))
        dev = float(np.max(np.hypot(tr["own_x"][:n] - inp.own_gt.x[:n], tr["own_y"][:n] - inp.own_gt.y[:n])))
        field = tm.run_metrics(inp)
        metric_diff = {m: round(float(field[m]) - float(row[m]), 4) for m in METRICS
                       if np.isfinite(field[m]) and np.isfinite(row[m])}
        out.append({"run_id": inp.run.run_id, "sim_outcome": ref["outcome"], "twin_outcome": row["outcome"],
                    "outcome_equal": ref["outcome"] == row["outcome"], "max_track_deviation_m": round(dev, 6),
                    "field_minus_sim_metrics": metric_diff})
    return out


def check_open_loop(session: Path, inputs) -> list:
    out = []
    rng = np.random.default_rng(1)
    other = shipmod.sample_params(rng, scale=1.0)
    for inp in inputs:
        run = ol.bluefin_run(inp)
        if run is None:
            continue
        ref = sim_reference(session, inp)
        models = {"episode": {k: float(ref["plant"][k]) for k in shipmod.IDENTIFIED}, "identified": shipmod.IDENTIFIED,
                  "other": other}
        row = ol.per_run_table([run], models, horizon=3.0)[0]
        out.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    return out


def check_layer(inputs) -> dict:
    """One logged run, given a goal stop five decisions before its end and a layer stop before or after it."""
    base, out = inputs[0], {}
    n = base.run.n
    source = ["policy"] * (n - 5) + ["auto stop: goal"] * 5

    def case(mode, commit_k, source):
        shadow = [{"changed": k >= commit_k, "brake": k >= commit_k, "why": "stop",
                   "committed": commit_k if k >= commit_k else None} for k in range(n)]
        run = dataclasses.replace(base.run, source=source, shadow=shadow, auto_stop={"kind": "goal"}, auto_stop_k=n - 5,
                                  header={**base.run.header, "safety": {"mode": mode}})
        return dataclasses.replace(base, run=run, sheet={**base.sheet, "outcome": "goal"})

    for mode in ("shadow", "active"):
        after, before = (tm.run_metrics(case(mode, k, source)) for k in (n - 2, n - 9))
        out[f"{mode}: after the goal not counted"] = (not after["shadow_stop_committed"] and after["shadow_would_change"] == 0
                                                      and after["bridge_stop"] == "goal" and "safety layer" not in after["log_check"])
        out[f"{mode}: before the goal counted"] = before["shadow_stop_committed"] and before["shadow_would_change"] == 5
    braked = tm.run_metrics(case("active", n - 9, ["policy"] * (n - 9) + ["layer brake"] * 4 + ["operator"] * 5))
    out["active: a layer stop before the operator's is named and flagged"] = (
        braked["bridge_stop"] == "layer" and "the safety layer stopped the vessel" in braked["log_check"])
    paused = dataclasses.replace(base, run=dataclasses.replace(base.run, pauses=1, source=["policy"] * (n - 6) + ["paused"] * 6))
    row = tm.run_metrics(paused)
    out["a paused run is named and flagged"] = row["bridge_stop"] == "paused" and "paused by the operator" in row["log_check"]
    out["C-20 on shadow runs only"] = make_tables.c20([dict(tm.run_metrics(case(m, n - 9, source)), valid=True)
                                                       for m in ("shadow", "active", "off")])["runs"] == 1
    return {k: bool(v) for k, v in out.items()}


def check_twins_by_session(inputs) -> bool:
    """Two sessions, one run each: both runs find their twins."""
    rows = [tm.run_metrics(i) for i in inputs[:2]]
    dirs = {}
    for r in rows:
        r["valid"] = True
        dirs[r["run_id"]] = Path(tempfile.mkdtemp(prefix="trial_selftest_"))
        folder = dirs[r["run_id"]] / r["run_id"]
        folder.mkdir()
        (folder / "twins_training.csv").write_text("outcome,rms_cte\ngoal,0.5\n", encoding="utf-8")
    table, _ = make_tables.f3(rows, dirs, [])
    return bool(table["training_twin_runs"].eq(1).all())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, default=synthetic.DEFAULT_OUT)
    args = ap.parse_args()
    inputs = tio.load_session(args.session)
    report = {"rules": check_rules(args.session, inputs), "open_loop": check_open_loop(args.session, inputs),
              "layer": check_layer(inputs), "twins_found_by_session": check_twins_by_session(inputs),
              "twins": check_twins(args.session, inputs)}
    report["summary"] = {
        "rule_checks_agree": f"{sum(r['agree'] for r in report['rules'])} / {len(report['rules'])}",
        "layer_checks": f"{sum(report['layer'].values())} / {len(report['layer'])}",
        "twins_found_by_session": report["twins_found_by_session"],
        "twin_outcomes_equal": f"{sum(r['outcome_equal'] for r in report['twins'])} / {len(report['twins'])}",
        "twin_max_track_deviation_m": max(r["max_track_deviation_m"] for r in report["twins"]),
    }
    out = args.session.parent / "selftest_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
