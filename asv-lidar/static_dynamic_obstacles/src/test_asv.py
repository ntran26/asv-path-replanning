"""Watch a trained policy (PPO, RecurrentPPO, SAC or TQC) and optionally save it as MP4.

    python src/test_asv.py                          # the case and the choices of CONFIG below
    python src/test_asv.py hard_3                   # another case
    python src/test_asv.py easy_1 medium_2 hard_5   # several, in order
    python src/test_asv.py hard_3 --safety on       # one choice changed for this run

The usual choices are set in CONFIG, after the imports.  An option in the command replaces CONFIG for
that run only.  Cases come first, options after them.

    python src/test_asv.py BAS-HO-CV-001 --seed 1                           # a test set v4 episode
    python src/test_asv.py --set test                                       # one of them at random
    python src/test_asv.py --set field --encounter head_on                  # every field head-on
    python src/test_asv.py --set validation --encounter crossing --episodes 3 --algo ppo --seed 2
    python src/test_asv.py --set training --episodes 2 --algo tqc           # stage-7 training scenarios
    python src/test_asv.py DV3-HO-CV-01 --model runs/sac_formulation_seed1_bl3/sac_2500000_steps.zip
    python src/test_asv.py hard_3 --save-mp4 --headless

The policy is the run's `best_model.zip` unless `--model` names a run directory or a `.zip`.
Actions are deterministic.

Scenario sets:

* **test**: test set v4, 1,000 episodes, with IDs such as BAS-HO-CV-001 and
  FS-CRP-FIX-002 (`results/test_set/v4/definition.csv`).
* **field**: the 15 field cases `easy_1` to `hard_5` (`field_test_cases.py`), on the
  identified vessel model.
* **validation**: the 270 episodes of the training evaluations: DEV-<HO|CR|OT|BO|NU|NT>-01..20
  (decoupled) and DV3-CRP-CV-01 etc. (coupled).  Built once (several minutes) and kept in
  `results/validation_set/`.
* **training**: new stage-7 training scenarios.

`--encounter` filters a set and `--episodes N` picks N episodes at random; their IDs are
printed, so an episode can be replayed by its ID.

Keys: SPACE pause, N next episode, 1-7 panel blocks, `,` / `.` panel history back / forward
(L live), ESC or Q quit.  `--save-mp4` writes `results/videos/<run>_<scenario>.mp4` or the
given path; `--headless` records without a window.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import command_line
import constants as cfg
import curriculum
import formulation_v3
import setups
import train_formulation as training
import trained_runs
from env import ASVLidarEnv
from episode_viewer import EpisodeViewer
from trained_runs import ROOT
from validation import EVAL_SEED

# CONFIG: the choices of a run.  An option in the command replaces them for that run only.

# What to run
SCENARIO = "easy_1"     # field cases:  "easy_1" to "easy_5", "medium_1" to "medium_5", "hard_1" to "hard_5"
                        # test set:     "BAS-HO-CV-001", ... (results/test_set/v4/definition.csv)
                        # validation:   "DEV-HO-01", "DV3-CRP-CV-01", ...
                        # several:      ["easy_1", "hard_3"]
SCENARIO_SET = None     # None: run SCENARIO; or a whole set instead: "test", "field", "validation", "training"
ENCOUNTER = None        # with a set, only: "head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target"
EPISODES = None         # with a set, how many at random: a number; None: 1 (the field set: all 15)

# Which policy
ALGO = "sac"            # "sac", "ppo", "recurrent_ppo", "tqc"
SEED = 0                # 0, 1, 2 (deployed policy: "sac", 0)
MODEL = None            # None: the run of ALGO and SEED; or a run folder or .zip, used instead of them

# How to run it
SAFETY = "off"          # safety layer: "off", "on"
PLANT = "set"           # vessel model: "set" (the scenario set's own), "identified", "randomised"

# Window and video
HEADLESS = False        # True: no window
SAVE_MP4 = False        # True: results/videos/<run>_<case>.mp4; or a path ending in ".mp4"
FPS = None              # pictures per second: None (2, real time) or a number, e.g. 8: four times faster

SETS = ("test", "field", "validation", "training")
CLASS_CODES = {"head_on": "HO", "crossing": "CR", "overtaking": "OT", "being_overtaken": "BO",
               "null": "NU", "no_target": "NT"}
TRAINING_STAGE = 7


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", metavar="CASE", help="episode IDs to run, in order; before any option")
    ap.add_argument("--scenario", nargs="+", metavar="CASE", default=SCENARIO, help="the same, as an option")
    ap.add_argument("--set", choices=SETS, default=SCENARIO_SET, help="scenario set (implied by the case names)")
    ap.add_argument("--encounter", choices=tuple(CLASS_CODES), default=ENCOUNTER, help="only episodes of this encounter type")
    ap.add_argument("--episodes", type=int, default=EPISODES, help="episodes picked at random (one; --set field: every case)")
    ap.add_argument("--algo", choices=trained_runs.LEARNERS[:4], default=ALGO, help="learner of the run to load (with --seed)")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed of the run")
    ap.add_argument("--model", default=MODEL, help="a run directory (its best_model.zip) or a model .zip instead")
    ap.add_argument("--plant", choices=("set", "identified", "randomised"), default=PLANT,
                    help="vessel model: the set's own (test: randomised per episode seed, field: identified), or this one")
    ap.add_argument("--safety", choices=("off", "on"), default=SAFETY, help="safety layer")
    ap.add_argument("--save-mp4", nargs="?", const=True, default=SAVE_MP4, metavar="PATH.mp4",
                    help="save each episode as MP4 (results/videos/<run>_<scenario>.mp4, or this path)")
    ap.add_argument("--no-save-mp4", dest="save_mp4", action="store_false", help="no video")
    ap.add_argument("--headless", action=argparse.BooleanOptionalAction, default=HEADLESS,
                    help="no window (with --save-mp4: record only)")
    ap.add_argument("--fps", type=float, default=FPS, help="playback and video rate (2: real time)")
    ap.add_argument("--tag", default="bl3", help=argparse.SUPPRESS)
    args = command_line.parse_args(ap, argv)
    if isinstance(args.save_mp4, str) and not args.save_mp4.endswith(".mp4"):
        ap.error(f"--save-mp4 {args.save_mp4}: the path must end in .mp4 (a case is named before the options)")

    named = args.cases or (args.scenario if args.scenario is not SCENARIO else None)
    if named:                                               # cases in the command: a set in CONFIG does not count
        args.scenario = named
        args.set = args.set if args.set != SCENARIO_SET else None
    elif args.set or args.encounter or args.episodes:       # a set, not the case of CONFIG
        args.scenario = None
    if isinstance(args.scenario, str):
        args.scenario = [args.scenario]
    if args.set is None:
        args.set = _set_of(args.scenario) if args.scenario else "test"
    if args.set == "training" and (args.scenario or args.encounter):
        raise SystemExit("the training set is generated at random: no --scenario or --encounter")
    print("scenario " + " ".join(args.scenario or [f"from the {args.set} set"])
          + f"; policy {args.model or f'{args.algo} seed {args.seed}'}; safety {args.safety}", flush=True)
    return args


def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    model_path = trained_runs.find_model(args.model, args.algo, args.seed, args.tag)
    config = trained_runs.run_config(model_path)
    algo = trained_runs.learner_of(model_path, config, args.algo)
    label = trained_runs.run_label(model_path)
    os.chdir(ROOT)

    baseline = trained_runs.frozen_baseline(config)
    if args.set in ("validation", "training"):
        # These run under the training formulation.  The test and field sets run without the
        # overlay, as tools/tiers/test_set.py and field_suite.py do.
        trained_runs.install_overlay(baseline, cfg, training)
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)

    episodes = choose_episodes(args, config, baseline, training)
    plant = vessel_model(args, episodes)
    model = training.ALGORITHMS[algo].load(str(model_path), device="cpu")
    print(f"{label}: {algo}, {_from_root(model_path)}; safety {args.safety}; plant "
          f"{'identified' if plant['vessel_randomisation'] is None else 'randomised'}", flush=True)

    show = not args.headless or bool(args.save_mp4)
    slow_starts = float(config.get("low_speed_start_frac") or 0.0) if args.set == "training" else 0.0
    env = ASVLidarEnv(render_mode="human" if show else None, emergency_stop=args.safety == "on",
                      low_speed_start_frac=slow_starts, **plant)
    if args.set == "training":
        env.set_scenario_stage(TRAINING_STAGE)
    viewer = EpisodeViewer(env, args.fps or 1.0 / cfg.UPDATE_RATE, args.headless) if show else None

    outcomes = []
    for episode in episodes:
        video = video_path(args.save_mp4, label, episode["id"], several=len(episodes) > 1)
        result = run_episode(env, training.EpisodeActor(model), episode, viewer, video,
                             caption=[f"{label}, safety {args.safety}",
                                      f"{episode['id']}  seed {episode['seed']}"])
        outcomes.append(result["outcome"])
        print(f"{episode['id']:<22} {episode['class'] or '-':<16} {result['outcome']:<20} "
              f"{result['steps']:>4} steps ({result['steps'] * cfg.UPDATE_RATE:.1f} s), "
              f"return {result['return']:8.1f}   {episode['about']}", flush=True)
        if video is not None and result["outcome"] != "skipped":
            print(f"{'':22} -> {_from_root(video)}", flush=True)
        if result["quit"]:
            break
    env.close()
    if len(outcomes) > 1:
        finished = [outcome for outcome in outcomes if outcome != "skipped"]
        print(f"{finished.count('goal')} of {len(finished)} episodes reached the goal")
    return 0


def run_episode(env, actor, episode: Dict, viewer, video: Optional[Path], caption: List[str]) -> Dict:
    options = {} if episode["built"] is None else {"generated": episode["built"]}
    obs, _ = env.reset(seed=episode["seed"], options=options)
    if episode["built"] is None and env.scenario is not None:
        episode["class"] = env.scenario.encounter_class or ""
    if viewer:
        viewer.start_episode(caption, video)

    total, steps, info, command = 0.0, 0, {}, "run"
    done = False
    while not done:
        command = viewer.handle_keys() if viewer else "run"
        if command != "run":
            break
        obs, reward, terminated, truncated, info = env.step(actor(obs))      # also draws the frame
        done = terminated or truncated
        total += float(reward)
        steps += 1
        if viewer:
            viewer.record_frame()

    outcome = _outcome(info) if info else "skipped"
    if viewer:
        viewer.end_episode(hold=command != "quit" and outcome != "skipped")
    return {"outcome": outcome, "steps": steps, "return": total, "quit": command == "quit"}


def _outcome(info: Dict) -> str:
    if info.get("collided"):
        return f"collision:{info.get('collision_kind', '?')}"
    return "goal" if info.get("reached_goal") else "timeout"


# ---------------------------------------------------------------------------
# Choosing the episodes
# ---------------------------------------------------------------------------
def choose_episodes(args, config: Dict, baseline: Dict, training) -> List[Dict]:
    """Episodes as {"id", "built" (the scenario), "seed", "class", "about"}."""
    if args.set == "training":
        seeds = np.random.default_rng().integers(1_000_000, 2_000_000, size=args.episodes or 1)
        return [{"id": f"TRAIN-S{TRAINING_STAGE}-{seed}", "built": None, "seed": int(seed), "class": "",
                 "about": f"training scenario, stage {TRAINING_STAGE}"} for seed in seeds]
    if args.set == "validation":
        episodes = validation_set(training, int(config.get("eval_per_class") or 20), baseline)
    else:
        episodes = setups.suite(args.set)

    if args.scenario:
        by_id = {episode["id"]: episode for episode in episodes}
        ids = [name.split(":", 1)[-1] for name in args.scenario]            # "TS4:" is accepted
        missing = [name for name in ids if name not in by_id]
        if missing:
            raise SystemExit(f"not in the {args.set} set: {', '.join(missing)} "
                             f"(e.g. {', '.join(list(by_id)[:3])}; field cases are easy_1 to hard_5)")
        return [by_id[name] for name in ids]
    episodes = [episode for episode in episodes if args.encounter in (None, episode["class"])]
    if not episodes:
        raise SystemExit(f"no {args.encounter} episodes in the {args.set} set")
    if args.set == "field" and args.episodes is None:
        return episodes
    count = min(args.episodes or 1, len(episodes))
    return [episodes[i] for i in np.random.default_rng().choice(len(episodes), size=count, replace=False)]


def _set_of(ids: List[str]) -> str:
    """The set that scenario IDs belong to."""
    sets = {"validation" if name.startswith(("DEV-", "DV3-")) else
            "field" if setups.FIELD_NAME.match(name) else "test" for name in ids}
    if len(sets) > 1:
        raise SystemExit("--scenario: IDs from one set at a time (test, field or validation)")
    return sets.pop()


def validation_set(training, per_class: int, baseline: Dict) -> List[Dict]:
    """The validation episodes with their training-evaluation seeds, from
    `results/validation_set/` once built."""
    cache = (ROOT / "results" / "validation_set"
             / f"{baseline['id']}_{baseline['formulation_digest']}_{per_class}per_class.pkl")
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    print("building the validation set (several minutes, once; cached in results/validation_set/) ...",
          flush=True)
    episodes, counts = [], dict.fromkeys(CLASS_CODES, 0)
    for built in training.development_set(per_class):
        encounter = built.encounter_class
        counts[encounter] += 1
        episodes.append({"id": f"DEV-{CLASS_CODES[encounter]}-{counts[encounter]:02d}", "built": built,
                         "class": encounter, "about": "validation set, decoupled part"})
    for built in formulation_v3.field_development_set():
        episodes.append({"id": built.case_id, "built": built, "class": built.encounter_class,
                         "about": "validation set, coupled part"})
    for i, episode in enumerate(episodes):
        episode["seed"] = EVAL_SEED + i
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(episodes, fh)
    return episodes


def vessel_model(args, episodes: List[Dict]) -> Dict:
    """`ASVLidarEnv` arguments for the vessel model asked for, or the set's own."""
    own = episodes[0].get("plant", "randomised")
    return setups.env_kwargs({"plant": own if args.plant == "set" else args.plant})


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def video_path(save_mp4, label: str, episode_id: str, several: bool) -> Optional[Path]:
    if not save_mp4:
        return None
    if save_mp4 is True:
        return ROOT / "results" / "videos" / f"{label}_{episode_id}.mp4"
    path = Path(save_mp4)
    return path.with_name(f"{path.stem}_{episode_id}{path.suffix or '.mp4'}") if several else path


def _from_root(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


if __name__ == "__main__":
    sys.exit(main())
