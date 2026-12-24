"""The options of a training run: command line, frozen configuration, and resuming.

`resolve(training, algorithms, off_policy)` returns the final options and where to resume
from.  They are settled in this order, each step overriding the one before:

1. the command line;
2. `--config`: the frozen baseline's run arguments (only learner, seed and tag stay free);
3. `--resume`: the run's own `config.json`;
4. `--extend-to`, `--train-to`, `--extra-evals` and `--eval-safety-override`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional

import baseline_config
import constants as cfg

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
# Read back from a resumed run's config.json; the command line cannot change them.
RESUMED_OPTIONS = ("algo", "seed", "timesteps", "num_envs", "train_supervisor", "eval_supervisor",
                   "low_speed_start_frac", "eval_freq", "eval_per_class", "curriculum_budget",
                   "extra_evals")


@dataclass
class Checkpoint:
    """Where a resumed run continues from."""
    steps: int
    model: Path
    vecnormalize: Path
    config: Dict                       # the run's config.json


@dataclass
class RunOptions:
    args: argparse.Namespace
    run_dir: Path
    baseline: Optional[Dict]           # the frozen configuration, or None
    checkpoint: Optional[Checkpoint]


def parse_args(description: str, algorithms) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    run = ap.add_argument_group("run")
    run.add_argument("--algo", choices=tuple(algorithms), default="ppo", help="learner")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--config", type=Path, default=None,
                     help="a frozen baseline (configs/baseline_v3.json): applies its run arguments and "
                          "refuses to start if the code no longer matches it")
    run.add_argument("--tag", default="", help="suffix of the run directory")
    run.add_argument("--runs-dir", type=Path, default=RUNS_DIR, help="output root (default runs/)")
    run.add_argument("--smoke", action="store_true", help="short launch check, into a _smoke directory")

    length = ap.add_argument_group("length and evaluation")
    length.add_argument("--timesteps", type=int, default=2_000_000)
    length.add_argument("--train-to", type=int, default=None,
                        help="with --config: train to this many steps; the curriculum stays on the "
                             "frozen budget, and its last stage holds past it")
    length.add_argument("--checkpoint-every", type=int, default=250_000,
                        help="environment steps between checkpoints")
    length.add_argument("--eval-freq", type=int, default=200_000)
    length.add_argument("--eval-per-class", type=int, default=6)
    length.add_argument("--extra-evals", type=str, default=None,
                        help="comma-separated steps to evaluate at besides every --eval-freq")

    learner = ap.add_argument_group("learner")
    learner.add_argument("--num-envs", type=int, default=10)
    learner.add_argument("--torch-threads", type=int, default=0,
                         help="PyTorch threads of the learner (workers get 1); 0: PyTorch's default")
    learner.add_argument("--gradient-steps", type=int, default=0,
                         help="SAC/TQC/TD3 gradient steps per vectorised step (0: num_envs)")
    learner.add_argument("--init-model", type=Path, default=None, help="PPO: start from this saved model")
    learner.add_argument("--init-vecnormalize", type=Path, default=None,
                         help="reward statistics to continue from (with --init-model)")

    scenario = ap.add_argument_group("training episodes")
    scenario.add_argument("--fixed-stage", type=int, default=0,
                          help="one curriculum stage throughout, instead of the schedule")
    scenario.add_argument("--low-speed-start-frac", type=float, default=0.0,
                          help="share of episodes starting slow or at rest")
    scenario.add_argument("--r2-slowdown-test", choices=("coast", "stop"), default=None,
                          help="the slowing test of the early-action term (default: constants.R2_SLOWDOWN_TEST)")
    scenario.add_argument("--start-pool", type=Path, default=None,
                          help="hand-back starts recorded by tools/diagnostics/harvest_handback_starts.py")
    scenario.add_argument("--start-share", type=float, default=0.25, help="share of episodes from the pool")
    scenario.add_argument("--start-min-stage", type=int, default=6, help="first stage that uses the pool")
    scenario.add_argument("--start-jitter", choices=("on", "off"), default="on")

    safety = ap.add_argument_group("safety layer")
    safety.add_argument("--train-safety", "--train-supervisor", dest="train_supervisor",
                        choices=("on", "off"), default="on", help="during training")
    safety.add_argument("--eval-safety", "--eval-supervisor", dest="eval_supervisor",
                        choices=("on", "off", "both"), default="on", help="during evaluations")
    safety.add_argument("--eval-safety-override", choices=("on", "off", "both"), default=None,
                        help="replaces the frozen configuration's evaluation setting (reporting only: the "
                             "best model is chosen on the safety-off pass)")

    resume = ap.add_argument_group("resuming")
    resume.add_argument("--resume", type=Path, default=None,
                        help="continue this run directory from its latest checkpoint")
    resume.add_argument("--extend-to", type=int, default=None,
                        help="with --resume: raise the step budget to this total; the curriculum stays on "
                             "the original budget")
    resume.add_argument("--replay-buffer", default="auto",
                        help="with --resume, SAC/TQC/TD3: 'auto' restores the buffer saved with the "
                             "checkpoint, 'none' starts empty, or the path of a buffer (.pkl)")
    args = ap.parse_args()
    args.curriculum_budget = None           # steps the stage fractions refer to; None: --timesteps
    return args


def resolve(training: ModuleType, args: argparse.Namespace) -> RunOptions:
    """Settle the options of a new or resumed run.  `training` is `train_formulation`, whose
    settings the frozen configuration is checked against."""
    baseline = _apply_frozen_config(args, training) if args.config else None
    if args.fixed_stage:
        training.STAGE_SCHEDULE = ((0.0, int(args.fixed_stage)),)
    if args.r2_slowdown_test:
        cfg.R2_SLOWDOWN_TEST = args.r2_slowdown_test      # the evaluation process; workers get it too

    checkpoint = None
    if args.resume:
        run_dir = args.resume if args.resume.is_absolute() else Path.cwd() / args.resume
        checkpoint = _load_checkpoint(args, run_dir, training)
        print(f"[RESUME] {run_dir.name} from {checkpoint.steps:,} of {args.timesteps:,} steps", flush=True)
    elif args.extend_to:
        raise SystemExit("--extend-to needs --resume")
    else:
        name = f"{args.algo}_formulation_seed{args.seed}"
        run_dir = args.runs_dir / (name + (f"_{args.tag}" if args.tag else "") + ("_smoke" if args.smoke else ""))

    if args.train_to:
        _apply_train_to(args)
    if args.replay_buffer != "auto" and not (args.resume and args.algo in training.OFF_POLICY):
        raise SystemExit("--replay-buffer applies to resuming an off-policy run (SAC, TQC, TD3)")
    args.extra_evals = _parse_steps(args.extra_evals)
    if args.eval_safety_override:
        args.eval_supervisor = args.eval_safety_override
        print(f"[EVAL] development evaluations with the safety layer: {args.eval_supervisor}", flush=True)
    return RunOptions(args, run_dir, baseline, checkpoint)


def _apply_frozen_config(args, training: ModuleType) -> Dict:
    """Install the frozen baseline's run arguments, after checking that the code still
    matches it (the check also installs its overlay and curriculum schedule)."""
    baseline = json.loads(args.config.read_text())
    if args.algo not in baseline["learners"]:
        raise SystemExit(f"{args.algo} is not a learner in {baseline['id']}")
    if args.fixed_stage or args.init_model or args.r2_slowdown_test:
        raise SystemExit("--config runs the frozen formulation; drop --fixed-stage, "
                         "--init-model and --r2-slowdown-test")
    problems = baseline_config.check(cfg, training, baseline)
    if problems:
        raise SystemExit(f"code does not match {baseline['id']}: " + "; ".join(problems))
    vars(args).update(baseline["run_args"], gradient_steps=0)
    if args.smoke:
        args.timesteps, args.eval_per_class = 4_096, 1
        args.eval_freq = args.checkpoint_every = 10**9
    print(f"[CONFIG] {baseline['id']} (formulation {baseline['formulation_digest']}): "
          f"{args.algo} seed {args.seed}", flush=True)
    return baseline


def _load_checkpoint(args, run_dir: Path, training: ModuleType) -> Checkpoint:
    """The run's latest checkpoint; its recorded options replace those in `args`."""
    previous = json.loads((run_dir / "config.json").read_text())
    vars(args).update({key: previous[key] for key in RESUMED_OPTIONS if key in previous})
    pool = previous.get("handback_starts")
    args.start_pool = Path(pool["pool"]) if pool else None
    if pool:
        args.start_share, args.start_min_stage = pool["share"], pool["min_stage"]
        args.start_jitter = "on" if pool["jitter"] else "off"
    _check_same_formulation(previous, training.formulation_switches())

    steps = checkpoint_steps(run_dir, args.algo)
    if not steps:
        raise SystemExit(f"no {args.algo}_*_steps.zip checkpoint in {run_dir}")
    if args.extend_to:
        _extend_budget(args, previous)
    return Checkpoint(steps[-1], run_dir / f"{args.algo}_{steps[-1]}_steps.zip",
                      run_dir / f"{args.algo}_vecnormalize_{steps[-1]}_steps.pkl", previous)


def checkpoint_steps(run_dir: Path, algo: str) -> List[int]:
    """The step counts of a run's checkpoints, `<algo>_<steps>_steps.zip`."""
    names = [path.name[len(algo) + 1:-len("_steps.zip")] for path in run_dir.glob(f"{algo}_*_steps.zip")]
    return sorted(int(name) for name in names if name.isdigit())


def _check_same_formulation(previous: Dict, switches: Dict) -> None:
    recorded = previous.get("switches", {})
    changed = [f"{name}: run {recorded[name]!r}, code {value!r}"
               for name, value in switches.items() if name in recorded and recorded[name] != value]
    if previous.get("observation_schema") not in (None, cfg.OBSERVATION_SCHEMA_VERSION):
        changed.append(f"observation_schema: run {previous['observation_schema']!r}")
    if changed:
        raise SystemExit("cannot resume -- the code no longer matches the run: " + "; ".join(changed))
    if not recorded:
        print(f"[RESUME] this run predates recorded switches; check them by hand: {switches}", flush=True)


def _extend_budget(args, previous: Dict) -> None:
    """Raise the step budget.  The curriculum stays on the first budget, so its last stage
    holds however far the run is extended."""
    if int(args.extend_to) <= int(args.timesteps):
        raise SystemExit(f"--extend-to {args.extend_to:,} must exceed the run's budget {args.timesteps:,}")
    print(f"[EXTEND] budget {args.timesteps:,} -> {int(args.extend_to):,} steps", flush=True)
    if not args.curriculum_budget:
        earlier = [int(entry["extended_from"]) for entry in previous.get("resumes", [])
                   if entry.get("extended_from")]
        args.curriculum_budget = min([*earlier, int(args.timesteps)])
    args.timesteps = int(args.extend_to)


def _apply_train_to(args) -> None:
    if args.smoke:
        print("[TRAIN-TO] ignored in a smoke run", flush=True)
    elif args.resume:
        print("[TRAIN-TO] ignored on a resume: the run's config.json decides its budget", flush=True)
    elif int(args.train_to) != int(args.timesteps):
        args.curriculum_budget, args.timesteps = int(args.timesteps), int(args.train_to)
        print(f"[TRAIN-TO] {args.timesteps:,} steps in one run; stages on the "
              f"{args.curriculum_budget:,}-step schedule, "
              + ("the final stage holding past it" if args.timesteps > args.curriculum_budget
                 else "stopping before the schedule ends"), flush=True)


def _parse_steps(steps) -> List[int]:
    """`--extra-evals`: "1500,2500000", or the list of a resumed run."""
    items = steps.split(",") if isinstance(steps, str) else (steps or [])
    return sorted({int(item) for item in items if str(item).strip()})
