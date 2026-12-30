"""Evaluates a trained policy on the frozen test set (`suite.py`).

    python tools/tiers/frozen_suite.py --model runs/ppo_formulation_seed0_bl2/best_model.zip \
        --tag ppos0_bl2 --safety both

`--tiers` selects the parts: b = 800 constant-velocity episodes, r = the same scenarios with reactive
or non-compliant targets (both by default), a = the named cases.  One test can be replayed with a
figure by `run_test.py`.

Output in `results/frozen_suite/<tag>/`: `episodes.csv`, `summary.txt` and `manifest.json`, the
digests of the scenarios used.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "tiers"))

import command_line
import suite
from common import outcome_table, run_pool

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
SAFETY = "both"     # safety layer: "off", "on", "both"
SAFETY_VERSION = 1  # safety layer used when it is on: 1 the emergency stop alone, 2 to 19 src/safety_v<N>.py
TIERS = "b,r"       # "b" main set, "r" robustness, "a" extended named cases; several: "b,r"
PROCESSES = None    # worker processes; None: cores - 2

OUT = ROOT / "results" / "frozen_suite"
TIER_A_SEED = 300_000
TIER_B_SEED = 400_000


def table(episodes, group) -> str:
    return outcome_table(episodes, group, ("rms_cte", "min_range", "colregs", "estops")).to_string()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--safety-version", type=int, choices=range(1, 20), metavar="N", default=SAFETY_VERSION,
                    help="safety layer used when it is on: 1 the emergency stop alone, 2 to 19 the filters `src/safety_v<N>.py`")
    ap.add_argument("--safety", "--supervisor", dest="supervisor", choices=("off", "on", "both"), default=SAFETY)
    ap.add_argument("--tiers", default=TIERS,
                    help="b the headline, r the robustness set (default b,r); a the extended "
                         "named cases, only on request")
    ap.add_argument("--processes", type=int, default=PROCESSES)
    args = command_line.parse_args(ap)

    out = OUT / args.tag
    out.mkdir(parents=True, exist_ok=True)
    model = args.model if args.model.is_absolute() else ROOT / args.model
    tiers = {t.strip() for t in args.tiers.split(",")}
    started = time.time()

    scenarios, jobs, shortfall_b = [], [], []
    if "a" in tiers:
        tier_a = suite.build_tier_a()
        missing = suite.tier_a_shortfall(tier_a)
        scenarios += tier_a
        jobs += [(b, TIER_A_SEED + i, "model", None,
                  {"set": "tier_a", "case_id": b.case_id, "scenario": i})
                 for i, b in enumerate(tier_a)]
    else:
        tier_a, missing = [], []
    tier_b = []
    if tiers & {"b", "r"}:
        tier_b, shortfall_b = suite.build_tier_b()
    if "b" in tiers:
        scenarios += tier_b
        cells = suite.tier_b_cells()
        by_cell = [cells[int(b.case_id.split("-")[1])] for b in tier_b]
        jobs += [(b, TIER_B_SEED + i, "model", None,
                  {"set": "tier_b", "case_id": b.case_id, "test_id": suite.test_id(b.case_id),
                   "scenario": i,
                   "stratum": cell["stratum"], "behaviour": cell["behaviour"]})
                 for i, (b, cell) in enumerate(zip(tier_b, by_cell))]
    if "r" in tiers:
        # Each variant runs on the seed of its original, so only the target's behaviour differs.
        cells = suite.tier_b_cells()
        variants = suite.robustness_variants(tier_b)
        scenarios += [v for v, _, _ in variants]
        for v, twin, behaviour in variants:
            cell = cells[int(v.case_id.split("-")[1])]
            jobs.append((v, TIER_B_SEED + twin, "model", None,
                         {"set": "tier_b_robust", "case_id": v.case_id,
                          "test_id": suite.test_id(v.case_id), "scenario": twin,
                          "twin_test_id": suite.test_id(tier_b[twin].case_id),
                          "stratum": cell["stratum"], "behaviour": behaviour}))

    with open(out / "manifest.json", "w") as fh:
        json.dump(suite.manifest(scenarios), fh, indent=1, default=str)
    digest = suite.manifest(scenarios)["manifest_digest"][:16]

    frames = []
    for mode in (("off", "on") if args.supervisor == "both" else (args.supervisor,)):
        rows = run_pool(jobs, model_path=model, processes=args.processes,
                        overrides={"EMERGENCY_STOP_ENABLED": mode == "on",
                                   "SAFETY_VERSION": int(args.safety_version)})
        frame = pd.DataFrame(rows)
        frame["supervisor"] = mode
        frames.append(frame)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "episodes.csv", index=False)

    pd.set_option("display.width", 220)
    text = [f"Frozen suite ({args.tag}) — model {model.relative_to(ROOT)}",
            f"{len(d)} episodes, suite manifest {digest}, {time.time() - started:.0f} s",
            ""]
    if "a" in tiers:
        text += [f"== Tier A: {len(tier_a)} of {len(suite.tier_a())} named cases realised"
                 + (f"; not realisable: {', '.join(missing)}" if missing else ""), ""]
        a = d[d.set == "tier_a"]
        text += ["-- by safety layer", table(a, "supervisor"), "",
                 "-- by class (safety layer off)",
                 table(a[a.supervisor == "off"], "class"), "",
                 "-- per case (safety layer off)",
                 a[a.supervisor == "off"].set_index("case_id")
                     [["class", "width", "outcome", "min_target_range", "rms_cte"]].round(2).to_string(), ""]
    if "b" in tiers:
        b = d[d.set == "tier_b"]
        if shortfall_b:
            text += [f"== Tier B: {len(shortfall_b)} cell(s) short of their episode count", ""]
        text += ["== Tier B (headline, R1)",
                 "-- by safety layer", table(b, "supervisor"), "",
                 "-- by class (safety layer off)",
                 table(b[b.supervisor == "off"], "class"), "",
                 "-- by stratum (safety layer off)",
                 table(b[b.supervisor == "off"], "stratum"), "",
                 "-- by target behaviour (safety layer off)",
                 table(b[b.supervisor == "off"], "behaviour"), "",
                 "-- crossings by side (safety layer off), the A32 split",
                 table(b[(b.supervisor == "off") & (b["class"] == "crossing")], "crossing_side"), ""]
    if "r" in tiers:
        r = d[d.set == "tier_b_robust"]
        base = d[d.set == "tier_b"][["supervisor", "test_id", "outcome"]].rename(
            columns={"test_id": "twin_test_id", "outcome": "twin_outcome"})
        paired = r.merge(base, on=["supervisor", "twin_test_id"], how="left")
        off = paired[paired.supervisor == "off"]
        text += ["== Robustness set (R3): the headline's scenarios with reactive (re) and, in head-ons,",
                 "   non-compliant (nc) targets, on the same seeds",
                 "-- by behaviour (safety layer off)", table(r[r.supervisor == "off"], "behaviour"), "",
                 "-- by class and behaviour (safety layer off)",
                 table(r[r.supervisor == "off"], ["class", "behaviour"]), ""]
        if len(off) and off.twin_outcome.notna().any():
            pair = off.assign(cv_goal=off.twin_outcome == "goal", goal=off.outcome == "goal")
            g = pair.groupby(["class", "behaviour"])
            text += ["-- paired with the constant-velocity twin (safety layer off)",
                     pd.DataFrame({"n": g.size(), "success_cv_twin": g.cv_goal.mean(),
                                       "success": g.goal.mean(),
                                       "lost": g.apply(lambda x: (x.cv_goal & ~x.goal).mean(), include_groups=False),
                                       "gained": g.apply(lambda x: (~x.cv_goal & x.goal).mean(), include_groups=False)}
                                      ).round(3).to_string(), ""]
    body = "\n".join(str(t) for t in text) + "\n"
    (out / "summary.txt").write_text(body, encoding="utf-8")
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
