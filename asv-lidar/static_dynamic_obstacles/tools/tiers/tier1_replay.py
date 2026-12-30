"""What does a trained policy or a classical controller do with today's code?  About 15 minutes.

    python tools/tiers/tier1_replay.py --model runs/ppo_formulation_seed0_v3/final_model.zip --tag run3
    python tools/tiers/tier1_replay.py --policy los_dwa --tag los_dwa_safety_off --safety off

Runs the validation set (20 episodes per class) and head-on encounters in channels of 5 to 10 m, and
reports outcomes per class, crossings by side, being overtaken, head-ons by width, and emergency
stops.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CONTROLLERS, RESULTS, ROOT, development_set, head_on_width_set, run_pool, width_bin
import command_line     # after common, which puts src/ on the path

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
POLICY = "model"      # "model", or a classical controller (names in CONTROLLERS)
# a model .zip
MODEL = ROOT / "runs" / "ppo_formulation_seed0_v3" / "final_model.zip"
TAG = "run3"          # name of the output
PER_CLASS = 20        # episodes per encounter class
SAFETY = None         # None: as in constants.py; "on", "off"
SAFETY_VERSION = 1    # safety layer used when it is on: 1 the emergency stop alone, 2 to 19 src/safety_v<N>.py
STOP_TEST_FIT = None  # None: as in constants.py; "on", "off"
PROCESSES = None      # None: cores - 2


def _own_eval(model_path: Path) -> pd.DataFrame:
    csv = model_path.parent / "eval_episodes.csv"
    if not csv.exists():
        return pd.DataFrame()
    e = pd.read_csv(csv, keep_default_na=False, na_values=[""])
    e = e[e.timesteps == e.timesteps.max()]
    e["collided"] = e.outcome.str.startswith("collision")
    return e.groupby("class").agg(own_goal=("outcome", lambda s: (s == "goal").mean()),
                                  own_collision=("collided", "mean")).round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--per-class", type=int, default=PER_CLASS)
    ap.add_argument("--tag", default=TAG)
    ap.add_argument("--processes", type=int, default=PROCESSES, help="worker processes (default: cores - 2)")
    ap.add_argument("--safety-version", type=int, choices=range(1, 20), metavar="N", default=SAFETY_VERSION,
                    help="runtime filter version when --safety on")
    ap.add_argument("--stop-test-fit", choices=("on", "off"), default=STOP_TEST_FIT,
                    help="override STOP_TEST_USES_HULL_FIT in the workers (F66 A/B)")
    ap.add_argument("--safety", "--supervisor", dest="supervisor", choices=("on", "off"), default=SAFETY,
                    help="F68: run the replay with the stop latch on or off")
    ap.add_argument("--policy", choices=("model", *CONTROLLERS), default=POLICY,
                    help="replay a saved model (default) or an onboard controller")
    args = command_line.parse_args(ap)
    model = args.model if args.model.is_absolute() else ROOT / args.model
    if args.policy != "model":
        model = None

    out = RESULTS / f"tier1_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    scenarios = development_set(args.per_class)
    width_set = head_on_width_set()
    jobs = [(b, 900_000 + i, args.policy, None, {"set": "development", "scenario": i}) for i, b in enumerate(scenarios)]
    jobs += [(b, 700_000 + i, args.policy, 0, {"set": "head_on_width", "scenario": i}) for i, b in enumerate(width_set)]
    overrides = {"SAFETY_VERSION": args.safety_version}
    if args.stop_test_fit is not None:
        overrides["STOP_TEST_USES_HULL_FIT"] = args.stop_test_fit == "on"
    if args.supervisor is not None:
        overrides["EMERGENCY_STOP_ENABLED"] = args.supervisor == "on"
    overrides = overrides or None
    d = pd.DataFrame(run_pool(jobs, model_path=model, processes=args.processes, overrides=overrides))
    d.to_csv(out / "episodes.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    validation = d[d.set == "development"]
    per_class = validation.groupby("class").agg(
        n=("steps", "size"), goal=("outcome", lambda s: (s == "goal").mean()),
        collision=("collided", "mean"), target=("collided_target", "mean"),
        speed=("mean_speed", "mean"), colregs=("colregs_integral", "mean"),
        estops=("estops", "mean"), intervention=("estops", lambda x: float((x > 0).mean())),
        port_sense=("ever_port_sense_non_overtaking", "mean"), rms_cte=("rms_cte", "mean")).round(2)
    if model is not None:
        per_class = per_class.join(_own_eval(model))

    crossings = validation[validation["class"] == "crossing"].copy()
    crossings["dcpa_bin"] = pd.cut(crossings.dcpa_m, [-0.01, 0.7, 1.4, 2.6])
    crossing = crossings.pivot_table(index="crossing_side", columns="dcpa_bin", values="collided",
                                     aggfunc=["mean", "size"], observed=True).round(2)
    if "crossing_escapable" in crossings and crossings.crossing_escapable.notna().any():
        crossing = crossing.to_string() + "\n\n-- by A22 label (escapable by a lawful response)\n" + \
            crossings.groupby(crossings.crossing_escapable.astype(str)).agg(
                n=("steps", "size"), collision=("collided", "mean"),
                target=("collided_target", "mean")).round(2).to_string()

    stand_on = validation[validation["class"] == "being_overtaken"].copy()
    stand_on["floor"] = np.where(stand_on.dcpa_below_floor.astype(str) == "True", "below floor", "at/above floor")
    overtaken = stand_on.groupby("floor").agg(n=("steps", "size"), collision=("collided", "mean"),
                                              target=("collided_target", "mean"), speed=("mean_speed", "mean"),
                                              v_hold=("frames_v_hold", "mean")).round(2)

    head_ons = d[d.set == "head_on_width"].copy()
    head_ons["width_bin"] = head_ons.width.map(width_bin)
    head_on = head_ons.groupby("width_bin").agg(
        n=("steps", "size"), target_collision=("collided_target", "mean"),
        estops=("estops", "mean"), stopped_then_hit=("estop_then_target_collision", "sum"),
        min_speed_mean=("mean_speed", "mean"), port_sense=("ever_port_sense_non_overtaking", "mean"))
    head_on = head_on.reindex(["5", "6", "7", "8", "10"]).round(2)

    stopped = d[d.estops > 0]
    reasons = (stopped.estop_reasons.str.split(" | ", regex=False).explode()
               .str.extract(r"^(8\(e\) in extremis: \w+)")[0].value_counts())

    subject = (f"controller {args.policy}" if model is None else
               f"model {model.relative_to(ROOT) if model.is_relative_to(ROOT) else model}")
    lines = [f"Tier 1 ({args.tag}) — {subject}",
             f"{len(d)} episodes, {time.time() - started:.0f} s", "",
             "== development set, per class" + ("" if model is None else
                 " (own_* = the model's last in-training evaluation, before today's code)"),
             per_class.to_string(), "",
             "== crossing collision by side x drawn DCPA", crossing if isinstance(crossing, str) else crossing.to_string(), "",
             "== being overtaken, A15 floor", overtaken.to_string(), "",
             "== head-on width set (obstacles off)", head_on.to_string(), "",
             f"== safety layer stops: {int(d.estops.sum())} in {len(stopped)} episodes; "
             f"followed by a target collision in {int(stopped.estop_then_target_collision.sum())}",
             reasons.to_string() if len(reasons) else "(none)"]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
