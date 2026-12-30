"""Evaluates a policy or a classical controller on the test set (1,000 episodes).

    python tools/tiers/test_set.py --model runs/sac_formulation_seed0_bl3/best_model.zip --tag sacs0_bl3
    python tools/tiers/test_set.py --policy los_dwa,colregs_vo         # classical controllers
    python tools/tiers/test_set.py --build                             # write the definition only

`test_set_builder.py` builds the set and describes its versions; version 4 is that of the paper.

Output in `results/test_set/v4/`: `definition.csv` and `definition.json`, and for each evaluation
`<tag>/episodes.csv`, `<tag>/trajectories_<safety>.npz` and `<tag>/summary.txt`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "tiers"))

import command_line
from common import outcome_table, run_pool
from test_set_builder import build, is_straight, out_dir, panel_count

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
VERSION = "4"       # test set: "1", "2", "3", "4" (the paper's)
SAFETY = "off"      # safety layer: "off", "on", "both"
SAFETY_VERSION = 1  # safety layer used when it is on: 1 the emergency stop alone, 2 to 19 src/safety_v<N>.py
PROCESSES = 3       # worker processes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true", help="write the set definition only")
    ap.add_argument("--version", choices=("1", "2", "3", "4"), default=VERSION, help="of the test set")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--policy", help="classical comparator(s) instead of a model, comma-separated: "
                                     "los_dwa, colregs_vo, encounter_vo, reference")
    ap.add_argument("--tag")
    ap.add_argument("--safety", choices=("off", "on", "both"), default=SAFETY)
    ap.add_argument("--safety-version", type=int, default=SAFETY_VERSION)
    ap.add_argument("--processes", type=int, default=PROCESSES,
                    help="evaluation processes (default 3: a training run shares the CPU)")
    args = command_line.parse_args(ap)
    version = args.version + ".0"
    t0 = time.time()
    kept, report = build(version)
    write_definition(version, kept, report)
    composition = pd.DataFrame([{k: it[k] for k in ("source", "cell", "variant")} for it in kept])
    if report.get("regenerated"):
        print(f"v2: {len(report['start_in_contact'])} episodes started in contact and were replaced: "
              f"{report['regenerated']}", flush=True)
    print(f"test set {version}: {len(kept)} episodes from {report['distinct_scenarios']} distinct "
          f"scenarios ({report['removed_near_duplicates']} near-duplicates removed), digest "
          f"{report['manifest_digest'][:16]}, built in {time.time() - t0:.0f} s", flush=True)
    print(composition.groupby(["source", "cell"]).size().to_string(), flush=True)
    if args.build or not (args.model or args.policy):
        return 0
    if args.policy:
        policies = [p.strip() for p in args.policy.split(",")]
        for policy in policies:
            tag = args.tag if args.tag and len(policies) == 1 else policy
            evaluate(version, kept, report, policy=policy, tag=tag, args=args, t0=time.time())
        return 0
    model = args.model if args.model.is_absolute() else ROOT / args.model
    evaluate(version, kept, report, model=model, tag=args.tag or model.parent.name, args=args, t0=t0)
    return 0


def write_definition(version, kept, report):
    """`definition.csv` (one row per episode) and `definition.json` (the report of the build)."""
    out = out_dir(version)
    out.mkdir(parents=True, exist_ok=True)
    columns = ("test_id", "origin_id", "source", "cell", "class", "stratum", "variant", "episode_seed")
    rows = [{**{k: it[k] for k in columns}, "nn_distance": it.get("nn_distance"), "panels": panel_count(it),
             "leg": "straight" if is_straight(it["built"]) else "slanted",
             "digest": it["built"].digest()} for it in kept]
    pd.DataFrame(rows).to_csv(out / "definition.csv", index=False)
    (out / "definition.json").write_text(json.dumps(report, indent=1, default=str))


def evaluate(version, kept, report, *, tag, args, t0, model=None, policy="model"):
    out = out_dir(version) / tag
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for mode in (("off", "on") if args.safety == "both" else (args.safety,)):
        reuse = _reusable(version, tag, mode, kept)
        done = set(reuse.test_id) if reuse is not None else set()
        jobs = [(it["built"], it["episode_seed"], policy, None,
                 {**{k: it[k] for k in ("test_id", "origin_id", "source", "cell", "stratum", "variant")},
                  "_keep_traj": True})
                for it in kept if it["test_id"] not in done]
        if done:
            print(f"[{tag}] reusing {len(done)} rows of the previous version; evaluating {len(jobs)} episodes",
                  flush=True)
        rows = run_pool(jobs, model_path=model, processes=args.processes,
                        overrides={"EMERGENCY_STOP_ENABLED": mode == "on",
                                   "SAFETY_VERSION": int(args.safety_version)}) if jobs else []
        # The true trajectories go to a file of their own (used by colregs_compliance.py).
        trajs = {r["test_id"]: r.pop("_traj") for r in rows if "_traj" in r}
        if trajs:
            np.savez_compressed(out / f"trajectories_{mode}.npz",
                                **{f"{test_id}|{k}": v for test_id, traj in trajs.items() for k, v in traj.items()})
        f = pd.DataFrame(rows)
        f["safety"] = mode
        if reuse is not None and len(reuse):
            f = pd.concat([reuse.assign(safety=mode), f], ignore_index=True)
        frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "episodes.csv", index=False)
    pd.set_option("display.width", 200)
    text = [f"Test set {version} ({tag}) -- {model.relative_to(ROOT) if model else 'classical: ' + policy}",
            f"{len(kept)} episodes, digest {report['manifest_digest'][:16]}, {time.time() - t0:.0f} s", "",
            "-- overall", outcome_table(d, "safety", ["timeout"]).to_string(), ""]
    for mode in d.safety.unique():
        x = d[d.safety == mode]
        text += [f"-- by source (safety {mode})", outcome_table(x, "source", ["timeout"]).to_string(), "",
                 f"-- by cell (safety {mode})", outcome_table(x, ["source", "cell"], ["timeout"]).to_string(), "",
                 f"-- by variant (safety {mode})", outcome_table(x, ["source", "variant"], ["timeout"]).to_string(), ""]
    body = "\n".join(text) + "\n"
    (out / "summary.txt").write_text(body, encoding="utf-8")
    print(body, flush=True)


def _reusable(version, tag, mode, kept):
    """Results of the same controller on the previous version, for the episodes that did not change.

    Possible because an evaluation is deterministic.
    """
    if version.startswith("1"):
        return None
    previous = out_dir(f"{int(version[0]) - 1}.0")
    old_rows, old_definition = previous / tag / "episodes.csv", previous / "definition.csv"
    if not (old_rows.exists() and old_definition.exists()):
        return None
    rows = pd.read_csv(old_rows)
    if "safety" in rows:
        rows = rows[rows.safety == mode]
    same = pd.read_csv(old_definition).set_index("test_id").digest.to_dict()
    ids = {it["test_id"] for it in kept if same.get(it["test_id"]) == it["built"].digest()}
    return rows[rows.test_id.isin(ids)]


if __name__ == "__main__":
    sys.exit(main())
