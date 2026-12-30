"""The field test suite with a larger error in the start heading.

    python tools/tiers/field_suite_start_error.py --processes 6 [--draws 40]

The suite's robustness runs perturb the start heading by up to 5 deg. This repeats them, on the
chosen cases, for a limit of 10 deg:

1. `moving`: the suite's own robustness runs (both ships moving at t = 0, the same draws), with the
   heading error as drawn (5 deg, which must give the recorded counts) and doubled (10 deg);
2. `rest`: both ships from rest at the case's release offset, as on the water, with `--draws` runs
   per case for start headings 0 to 5 deg and 5 to 10 deg off the leg. Both bands use the same
   sides, lateral offsets, release times and randomised vessel models.

Output in `results/field_suite/start_error/`: `episodes.csv` and `summary.json`.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import field_suite as fs
import field_suite_repick as fr
from field_suite_repick import cfg, ftc, run_episode

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
DRAWS = 40     # runs per case and error
PROCESSES = 6  # worker processes

OUT = fr.OUT_ROOT / "start_error"
OFFSETS = json.loads((fr.OUT_ROOT / "both_from_rest" / "summary.json").read_text(encoding="utf-8"))
_W: Dict = {}


def _init() -> None:
    fr._init()
    _W["moving"] = fs.PerturbedEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                   vessel_randomisation=cfg.VESSEL_RANDOMISATION_SCALE)


def run(job: Dict) -> Dict:
    built, e = ftc.TestCase().scenario(job["case"])
    built = copy.deepcopy(built)
    start = {"initial_heading_error_deg": job["heading_deg"], "initial_lateral_offset_m": job["lateral_m"]}
    if job["protocol"] == "moving":
        env, seed = _W["moving"], e + 20_000 + job["draw"]
        built, _ = fs.launched(built, job["launch_s"])
        env.perturb = start
    else:
        env, seed = fr._W["robust"], e + 30_000 + job["draw"]
        fr.RestPerturbedEnv.offset = job["offset_s"] + job["launch_s"]
        fr.RestPerturbedEnv.perturb = start
    try:
        r = run_episode(env, built, seed, "model", fr._W["model"])
        return {**job, "outcome": r["outcome"], "min_target_range": r["min_target_range"]}
    except ValueError:
        return {**job, "outcome": "start_in_contact"}


def jobs(draws: int):
    case = ftc.TestCase()
    for name in case.names():
        e = case.scenario(name)[1]
        rng = np.random.default_rng(e + 50_000)             # the draws of field_suite.py
        for j in range(fs.ROBUST_RUNS):
            dh = float(rng.uniform(-fs.HEADING_JITTER_DEG, fs.HEADING_JITTER_DEG))
            dl = float(rng.uniform(-fs.LATERAL_JITTER_M, fs.LATERAL_JITTER_M))
            dt = float(rng.uniform(-fs.LAUNCH_JITTER_S, fs.LAUNCH_JITTER_S))
            for scale, label in ((1.0, "up to 5"), (2.0, "up to 10")):
                yield dict(case=name, protocol="moving", limit=label, draw=j, heading_deg=scale * dh, lateral_m=dl,
                           launch_s=dt, offset_s=0.0)
        rng = np.random.default_rng(e + 60_000)
        for j in range(draws):
            side, size = (1.0 if j % 2 else -1.0), float(rng.uniform(0.0, 5.0))
            dl = float(rng.uniform(-fs.LATERAL_JITTER_M, fs.LATERAL_JITTER_M))
            dt = float(rng.uniform(-fs.LAUNCH_JITTER_S, fs.LAUNCH_JITTER_S))
            for low, label in ((0.0, "0 to 5"), (5.0, "5 to 10")):
                yield dict(case=name, protocol="rest", limit=label, draw=j, heading_deg=side * (low + size), lateral_m=dl,
                           launch_s=dt, offset_s=float(OFFSETS["chosen"][name]["offset_s"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processes", type=int, default=PROCESSES)
    ap.add_argument("--draws", type=int, default=DRAWS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with get_context("spawn").Pool(args.processes, initializer=_init) as pool:
        df = pd.DataFrame(pool.imap(run, list(jobs(args.draws)), chunksize=4))
    df.to_csv(OUT / "episodes.csv", index=False)
    df["goal"], df["hit"] = df.outcome == "goal", df.outcome.str.contains("collision|contact")
    recorded = {n: ftc.CASES[n]["robust"] for n in ftc.TestCase().names()}
    counts = df.groupby(["protocol", "limit", "case"]).goal.sum().unstack(["protocol", "limit"])
    total = df.groupby(["protocol", "limit"]).agg(runs=("goal", "size"), goals=("goal", "sum"), contacts=("hit", "sum"))
    print(counts.assign(recorded=pd.Series(recorded)).to_string(), "\n", total.to_string(), f"\n{time.time() - t0:.0f} s")
    print(df[~df.goal].groupby(["protocol", "limit", "outcome"]).size().to_string())
    (OUT / "summary.json").write_text(json.dumps({
        "draws": args.draws, "recorded_robust": recorded,
        "total": {" ".join(k): v for k, v in total.to_dict("index").items()},
        "goals": {" ".join(k): counts[k].to_dict() for k in counts}}, indent=1, default=int), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
