"""Train one learner on the frozen formulation (baseline-v3): PPO, RecurrentPPO, SAC or TQC.

    python src/train_asv.py --algo sac --seed 1                            # new run to 3.0 M
    python src/train_asv.py --algo ppo --seed 2 --timesteps 1000000        # a shorter run
    python src/train_asv.py --algo sac --seed 1 --resume                   # continue, empty replay buffer
    python src/train_asv.py --algo sac --seed 1 --resume --replay-buffer   # continue on the saved buffer
    python src/train_asv.py --algo tqc --seed 0 --resume --timesteps 3500000   # continue past the budget

A front end to `src/train_formulation.py` with the settings of the paper's runs:

* **Formulation:** `configs/baseline_v3.json`; training refuses to start if the code no longer
  matches it.
* **Steps:** the curriculum stays on the frozen 2.5 M schedule.  Past it the last stage holds;
  a shorter run stops partway through the curriculum.
* **Evaluations:** the validation set every 200,000 steps, safety layer off; the best
  checkpoint (goal rate - 2 x collision rate) is `best_model.zip`.
* **CPU:** on this 12-CPU laptop SAC and TQC run pinned, the learner to the performance cores
  and the workers to the efficiency cores (measured faster, `results/bench_cpu_*.txt`).

`--resume` continues from the latest checkpoint (one every 250,000 steps).  SAC and TQC then
start with an empty replay buffer, refilled before updates resume, unless `--replay-buffer`
restores the saved one.

Output: `runs/<algo>_formulation_seed<N>_bl3/`, its console log `runs/<...>.log`, and a line at
start and end in `results/train_seed.log`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from training_options import checkpoint_steps
from training_process import ConsoleLog, pin_to_cpus, running_trainings

# CONFIG: the usual choices.  An option in the command replaces them for that run only.
SEED = 0              # 0, 1, 2
TIMESTEPS = None      # total steps; None: DEFAULT_TIMESTEPS, or the run's own budget when continuing
RESUME = False        # True: continue the run from its latest checkpoint
REPLAY_BUFFER = None  # with RESUME, SAC and TQC: None (empty), "saved", or a .pkl file
DRY_RUN = False       # True: only print what would run

ROOT = Path(__file__).resolve().parents[1]          # the project folder
CONFIG = Path("configs") / "baseline_v3.json"
TAG = "bl3"
BUDGET = 2_500_000                 # the frozen step budget: 100 % of the stage schedule
DEFAULT_TIMESTEPS = 3_000_000      # the paper's runs
LEARNERS = ("ppo", "recurrent_ppo", "sac", "tqc")
OFF_POLICY = ("sac", "tqc")
MILESTONES = ROOT / "results" / "train_seed.log"

# CPU pinning of SAC and TQC, for this laptop only (12 logical CPUs, Windows)
LEARNER_CPUS, WORKER_CPUS = [0, 1, 2, 3], list(range(4, 12))
PINNED_THREADS = 4


@dataclass
class Plan:
    """One request turned into a `train_formulation.py` command line."""
    run_dir: Path
    run_id: str
    argv: List[str]
    pinned: bool
    target: int                              # steps the run ends at
    resume_from: Optional[int] = None
    notes: List[str] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    examples = __doc__.split("\n\n", 1)[1].split("\n\nA front")[0]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=examples,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=LEARNERS, help="the learner")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed (default 0)")
    ap.add_argument("--timesteps", type=int, default=TIMESTEPS,
                    help=f"total steps; default {DEFAULT_TIMESTEPS:,} for a new run, the run's own budget "
                         "when continuing (a larger value extends it)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=RESUME, help="continue the run from its latest checkpoint")
    ap.add_argument("--replay-buffer", nargs="?", const="saved", default=REPLAY_BUFFER, metavar="PKL",
                    help="SAC/TQC with --resume: restore the replay buffer saved with the checkpoint "
                         "(or this file); without it the buffer starts empty")
    ap.add_argument("--tag", default=TAG, help=f"run-directory suffix (default {TAG}, the paper's runs)")
    ap.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=DRY_RUN, help="print what would run, then stop")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)   # 4,096-step launch check
    return ap.parse_args()


# ---------------------------------------------------------------------------
# What to run
# ---------------------------------------------------------------------------
def plan(args, runs_dir: Path = ROOT / "runs", pin: Optional[bool] = None) -> Plan:
    """The run a request asks for; stops on an inconsistent request."""
    off_policy = args.algo in OFF_POLICY
    if args.replay_buffer is not None and not off_policy:
        raise SystemExit(f"--replay-buffer: {args.algo} has no replay buffer (SAC and TQC only)")
    if args.replay_buffer is not None and not args.resume:
        raise SystemExit("--replay-buffer goes with --resume")

    if pin is None:
        pin = sys.platform == "win32" and os.cpu_count() == 12
    argv = ["--config", CONFIG.as_posix(), "--algo", args.algo, "--seed", str(args.seed),
            "--tag", args.tag, "--eval-safety-override", "off"]
    if off_policy and pin:
        argv += ["--torch-threads", str(PINNED_THREADS)]
    if args.smoke:
        argv.append("--smoke")
    name = f"{args.algo}_formulation_seed{args.seed}_{args.tag}" + ("_smoke" if args.smoke else "")
    run = Plan(run_dir=runs_dir / name, run_id=f"{args.algo}s{args.seed}_{args.tag}", argv=argv,
               pinned=off_policy and pin, target=0)
    if args.resume:
        _plan_resume(run, args)
    else:
        _plan_new(run, args)
    return run


def _plan_new(run: Plan, args) -> None:
    if (run.run_dir / "config.json").exists():
        raise SystemExit(f"{run.run_dir.name} already exists: continue it with --resume, or start a "
                         f"separate run with --tag")
    if args.smoke:
        run.target = 4_096
        return
    run.target = int(args.timesteps or DEFAULT_TIMESTEPS)
    if run.target <= 0:
        raise SystemExit("--timesteps must be positive")
    if run.target != BUDGET:
        run.argv += ["--train-to", str(run.target)]
    if run.target > BUDGET and args.algo in OFF_POLICY:
        run.argv += ["--extra-evals", str(BUDGET)]
    if run.target < BUDGET:
        run.notes.append(f"{run.target:,} steps stop partway through the curriculum "
                         f"(stages on the {BUDGET:,}-step schedule)")


def _plan_resume(run: Plan, args) -> None:
    run_dir, name = run.run_dir, run.run_dir.name
    if not (run_dir / "config.json").exists():
        raise SystemExit(f"nothing to continue: {run_dir} has no config.json")
    checkpoints = checkpoint_steps(run_dir, args.algo)
    if not checkpoints:
        raise SystemExit(f"nothing to continue: no {args.algo}_*_steps.zip checkpoint in {run_dir}")
    latest = run.resume_from = checkpoints[-1]
    budget = int(json.loads((run_dir / "config.json").read_text())["timesteps"])
    run.target = int(args.timesteps or budget)
    if run.target < budget:
        raise SystemExit(f"--timesteps {run.target:,} is below the run's budget {budget:,}; a run "
                         f"cannot be shortened (latest checkpoint {latest:,})")
    if run.target == budget and (run_dir / "final_model.zip").exists():
        raise SystemExit(f"{name} finished its {budget:,} steps; give --timesteps above "
                         f"{budget:,} to continue past it")
    if run.target <= latest:
        raise SystemExit(f"{name} has reached {latest:,} of {budget:,} steps; give "
                         f"--timesteps above {latest:,} to continue past it")

    run.argv += ["--resume", _from_root(run_dir).as_posix()]
    if run.target > budget:
        run.argv += ["--extend-to", str(run.target)]
    if args.algo not in OFF_POLICY:
        return
    if args.replay_buffer is None:
        run.argv += ["--replay-buffer", "none"]
        run.notes.append("replay buffer: empty, refilled before updates resume "
                         "(--replay-buffer restores the saved one)")
        return
    if args.replay_buffer == "saved":
        from training_support import find_replay_buffer     # here: it loads PyTorch, which a dry run does without
        buffer = find_replay_buffer(run_dir, args.algo, latest)
    else:
        buffer = Path(args.replay_buffer)
    if buffer is None or not buffer.exists():
        raise SystemExit(f"no saved replay buffer for {name} at {latest:,} steps "
                         f"(training_support.REPLAY_BUFFER_DIR); continue without --replay-buffer")
    run.argv += ["--replay-buffer", str(buffer)]
    run.notes.append(f"replay buffer: {buffer}")


def _from_root(path: Path) -> Path:
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    run = plan(args)
    others = running_trainings(TAG)
    if run.run_dir.name in others and not args.dry_run:
        raise SystemExit(f"{run.run_dir.name} is being trained by another process")

    span = f"{run.resume_from or 0:,} -> {run.target:,}"
    cpu = f"pinned, {PINNED_THREADS} threads" if run.pinned else "unpinned, default threads"
    notes = [f"{run.run_dir.name}: {span} steps; CPU {cpu}", *run.notes]
    if others:
        notes.append(f"also training: {', '.join(sorted(set(others)))} -- both runs will be slower")
    for note in notes:
        print(f"[train_asv] {note}", flush=True)
    print("[train_asv] python src/train_formulation.py " + " ".join(run.argv), flush=True)
    if args.dry_run:
        return 0

    import train_formulation                    # here: it loads PyTorch, which a dry run does without
    if run.pinned:
        pin_to_cpus(train_formulation, LEARNER_CPUS, WORKER_CPUS, PINNED_THREADS)
    resumed = run.resume_from is not None
    with ConsoleLog(ROOT / "runs" / f"{run.run_dir.name}.log", append=resumed):
        _note(f"== {run.run_id}: {'continuing' if resumed else 'training'} {span} steps via train_asv.py "
              f"(baseline-v3; CPU {cpu})")
        sys.argv = ["train_formulation.py", *run.argv]
        try:
            train_formulation.main()
        except KeyboardInterrupt:
            _note(f"   {run.run_id}: stopped (Ctrl+C); continue with --resume")
            return 130
        except SystemExit as stop:
            if stop.code not in (None, 0):
                _note(f"   {run.run_id}: stopped ({stop.code})")
            raise
    _keep_budget_model(run.run_dir, args.algo)
    _note(f"   {run.run_id}: trained to {run.target / 1e6:g} M -> {run.run_dir.relative_to(ROOT)}")
    _print_next_steps(run, args)
    return 0


def _note(text: str) -> None:
    """Print a line and add it to `results/train_seed.log`."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:
        with open(MILESTONES, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _keep_budget_model(run_dir: Path, algo: str) -> None:
    """Keep the model at the frozen budget as `final_model_2500000.zip`."""
    checkpoint = run_dir / f"{algo}_{BUDGET}_steps.zip"
    kept = run_dir / f"final_model_{BUDGET}.zip"
    if not checkpoint.exists() or kept.exists():
        return
    shutil.copy2(checkpoint, kept)
    statistics = run_dir / f"{algo}_vecnormalize_{BUDGET}_steps.pkl"
    if statistics.exists():
        shutil.copy2(statistics, run_dir / f"final_vecnormalize_{BUDGET}.pkl")


def _print_next_steps(run: Plan, args) -> None:
    folder = run.run_dir.relative_to(ROOT).as_posix()
    print("\nNext steps:")
    if args.tag == TAG and not args.smoke:
        print(f"  evaluations      bash results/train_seed.sh {args.algo} {args.seed} {CONFIG.as_posix()}")
    print(f"  test set v4      python tools/tiers/test_set.py --version 4 --model {folder}/best_model.zip "
          f"--tag {run.run_id} --safety off --processes 4")
    print(f"  final-model check python tools/tiers/test_set.py --version 4 --model {folder}/final_model.zip "
          f"--tag {run.run_id}_final --safety off --processes 4")
    print(f"  watch the policy python src/test_asv.py --model {folder}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
