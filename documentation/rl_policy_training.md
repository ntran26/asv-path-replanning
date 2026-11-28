<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_training.md; edit the template, not this file. -->
# RL policy: training

Code reference for how the deployed policy was trained, and for the training variants kept beside it.
All paths are under `asv-lidar/static_dynamic_obstacles/src/`.

| File | Role |
| --- | --- |
| `train_asv.py` | front end with the settings of the paper runs: one learner, one seed, to 3.0 M steps |
| `train_formulation.py` | the training program: learners, hyperparameters, curriculum, checkpoints, validation |
| `formulation_v3.py` | the baseline-v3 overlay: curriculum stages 5–7 and the coupled half of the validation set |
| `field_training.py` | the coupled scenario family: three-panel layouts with the encounter generated beside them |
| `finetune_field.py` | the validation callback for coupled scenarios, and the earlier fine-tunes from 2 M steps |

The environment the learners train in is described in `rl_policy_env.md`, the scenario generator in
`rl_policy_world.md` (section on `scenario.py`), the curriculum stages and the frozen-formulation
check in `rl_policy_constants.md` (sections 2 and 4), and the network's feature extractor in
`rl_policy_perception.md`.

## Contents

1. Purpose and conventions
2. The deployed run
3. `train_asv.py`: the front end
4. `train_formulation.py`: the training program
5. `formulation_v3.py`: the baseline-v3 overlay
6. `field_training.py`: the coupled scenario family
7. `finetune_field.py`: coupled validation and fine-tuning
8. What a run folder holds
9. Glossary

---

## 1. Purpose and conventions

A policy is a neural network that maps the 70-value observation to the two actions (rudder and
throttle commands). Training adjusts its weights by trial and error in the simulator: a set of
**workers**, each running one copy of the environment, collects episodes; a **learner** updates the
network from them. This document follows one training run from the command line to the saved model.

**Conventions.**

- **Steps** are environment steps (decisions at 2 Hz, one every 0.5 s) summed over all workers. With
  10 workers, one vectorised step adds 10 steps to the count.
- **The budget** is the planned number of steps of a run. The curriculum stages are placed at fixed
  fractions of the **curriculum budget**, which is the budget the run was frozen with (2.5 M for
  baseline-v3), even when the run is extended past it.
- **The discount** is $\gamma = 0.99^{0.5/0.1} = 0.99^5 \approx 0.951$ per decision: the value
  Paper 2 used at 10 Hz, converted so the time horizon stays the same,
  $\frac{0.5\ \text{s}}{1-\gamma} \approx 10$ s (`constants.discount`).
- **Data sets.** The **training set** is drawn on the fly from the training seeds; the **validation
  set** (270 episodes for baseline-v3) selects the checkpoint that is kept; the **test set** (test set
  v4, 1,000 episodes) reports the result and is never seen during training. The code calls the
  validation set the "development set" (`development_set`, seed namespace `development`, `dev/` keys);
  this document uses the code names only when it quotes code.
- **Coupled** scenarios have three panels in a structured arrangement and the encounter generated with
  the panels in place, so it can happen beside a panel. **Decoupled** scenarios keep the panels clear
  of the region around the predicted closest point of approach (the CPA guard). In the code, coupled
  scenarios are called "field" scenarios (`field_training.py`, `field/` keys); the name refers to the
  layout family, not to the real field.
- **Safety layer on/off.** The emergency-stop latch (the "supervisor" in older code) can run around
  the policy. The deployed run trained with it **off** and selected checkpoints on the pass with it
  off, so the selected policy is judged on its own behaviour.

**Overview.**

```text
python src/train_asv.py --algo sac --seed 0
  └─ plan(): arguments for train_formulation.py (frozen config, budget, CPU pinning)
       └─ train_formulation.main()
            ├─ configs/baseline_v3.json → install the formulation_v3 overlay → check the code matches
            ├─ 10 workers (SubprocVecEnv), each an ASVLidarEnv at the current curriculum stage
            ├─ RetryingVecMonitor  (episode log: monitor.csv)
            ├─ VecNormalize        (reward scaling only)
            ├─ SAC("MultiInputPolicy", features extractor + 256×256 actor and critics)
            └─ model.learn(callbacks)
                 ├─ ScenarioStageCallback     stage 1 → 7 at fixed fractions of 2.5 M
                 ├─ CheckpointCallback        every 250,000 steps (model + VecNormalize)
                 ├─ ReplayBufferCheckpoint    replay buffer at the same points, outside the repository
                 └─ FieldEvalCallback         270 validation episodes every 200,000 steps;
                                              best_model.zip on goal − 2 × collision
```

---

## 2. The deployed run

The deployed policy is **SAC, seed 0, baseline-v3**, in `runs/sac_formulation_seed0_bl3/`. Its
`config.json` records:

| Field | Value |
| --- | --- |
| formulation | baseline-v3 (`configs/baseline_v3.json`) |
| learner | SAC, 10 workers, one gradient step per collected transition (`gradient_steps = 10`) |
| budget | 2.5 M steps, then resumed at 2.5 M and extended to 3.0 M (`--resume --extend-to 3000000`), with the replay buffer saved at 2.5 M restored |
| curriculum | stages 1–7 at 0, 0.064, 0.144, 0.256, 0.400, 0.600, 0.800 of 2.5 M; stage 7 from 2.0 M to the end |
| safety layer | off in training (`train_supervisor: off`); validation run both off and on, selection on off |
| slow starts | 15 % of training episodes start slow or at rest (`low_speed_start_frac: 0.15`) |
| validation | 120 decoupled + 150 coupled episodes, every 200,000 steps |

Later seeds were started directly to 3.0 M (`train_asv.py`, `--train-to`), which gives the same
curriculum timing without the stop at 2.5 M.

The validation score with the safety layer off, $S = \text{goal rate} - 2 \times \text{collision rate}$
over the 270 episodes, rose steadily:

| Steps (M) | 0.2 | 0.6 | 1.0 | 1.4 | 1.8 | 2.0 | 2.4 | 2.5 | 2.6 | 2.8 | 3.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| goal rate | 0.26 | 0.44 | 0.49 | 0.59 | 0.67 | 0.71 | 0.72 | 0.77 | 0.75 | 0.79 | 0.80 |
| $S$ | −1.22 | −0.68 | −0.52 | −0.23 | 0.01 | 0.12 | 0.17 | 0.30 | 0.24 | 0.36 | **0.41** |

The best score is the periodic evaluation at 3.0 M, so `best_model.zip` and `final_model.zip` both hold
the 3.0 M step count. The summary holds a second row at 3.0 M ($S = 0.39$), from the evaluation at the
end of training (`_on_training_end`), which runs after the last update; a score equal to or below the
best does not replace the saved model.

---

## 3. `train_asv.py`: the front end

`train_asv.py` turns "train this learner with this seed" into the full `train_formulation.py` command
the paper runs used, and refuses requests that would produce a different experiment.

### 3.1 Settings

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 56-78</sub>

```python
ROOT = Path(__file__).resolve().parents[1]          # the project folder (this file is in src/)
CONFIG = Path("configs") / "baseline_v3.json"
TAG = "bl3"
BUDGET = 2_500_000                 # the frozen run budget; the stage schedule's 100 %
DEFAULT_TIMESTEPS = 3_000_000      # the paper runs (decision, 2026-10-10)
LEARNERS = ("ppo", "recurrent_ppo", "sac", "tqc")
OFF_POLICY = ("sac", "tqc")
MILESTONES = ROOT / "results" / "train_seed.log"
# This laptop (i5-1245U): CPUs 0-3 are the two hyper-threaded performance cores,
# 4-11 the efficiency cores.  The pinned setting only applies on a 12-CPU Windows machine.
LEARNER_CPUS, WORKER_CPUS = [0, 1, 2, 3], list(range(4, 12))
PINNED_THREADS = 4


@dataclass
class Plan:
    run_dir: Path
    run_id: str
    argv: List[str]
    pinned: bool
    target: int
    resume_from: Optional[int] = None
    notes: List[str] = field(default_factory=list)
```

- `ROOT` is the project folder; the script changes into it, so it can be started from anywhere.
- `CONFIG` is the frozen formulation file; `TAG` (`bl3`) is the run-folder suffix of the paper runs.
- `BUDGET` (2.5 M) is the frozen budget, the 100 % of the stage schedule. `DEFAULT_TIMESTEPS`
  (3.0 M) is the length of the paper runs.
- `LEARNERS` are the four baselines; `OFF_POLICY` are the two with a replay buffer.
- `MILESTONES` is a shared log of run starts and ends.
- `LEARNER_CPUS`, `WORKER_CPUS` and `PINNED_THREADS` describe the CPU pinning measured as faster on
  the 12-CPU training laptop (performance cores 0–3 for the learner, efficiency cores 4–11 for the
  workers). `Plan` is the result of `plan()`: the run folder, an identifier, the arguments for
  `train_formulation.py`, whether to pin, the target step count, where a resume starts and notes to
  print.

### 3.2 Finding checkpoints and buffers

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 81-84</sub>

```python
def _checkpoints(run_dir: Path, algo: str) -> List[int]:
    prefix = f"{algo}_"
    return sorted(int(p.name[len(prefix):-len("_steps.zip")]) for p in run_dir.glob(f"{prefix}*_steps.zip")
                  if p.name[len(prefix):-len("_steps.zip")].isdigit())
```

Checkpoints are named `<algo>_<steps>_steps.zip`; this returns their step counts in order. The last
one is where a resume starts.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 87-88</sub>

```python
def _pin_supported() -> bool:
    return sys.platform == "win32" and os.cpu_count() == 12
```

Pinning applies only on a Windows machine with 12 logical CPUs (the training laptop). Elsewhere nothing
is pinned.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 91-98</sub>

```python
def _saved_buffer(run_dir: Path, algo: str, steps: int) -> Optional[Path]:
    sys.path.insert(0, str(ROOT / "src"))
    from train_formulation import replay_buffer_path
    for path in (replay_buffer_path(run_dir, algo, steps),
                 run_dir / f"{algo}_replay_buffer_{steps}_steps.pkl"):
        if path.exists():
            return path
    return None
```

The replay buffer saved with a checkpoint: first in the buffer folder outside the repository
(`train_formulation.replay_buffer_path`), then, for older runs, inside the run folder.

### 3.3 `plan()`: what to run

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 101-117</sub>

```python
def plan(args, runs_dir: Path = ROOT / "runs", pin: Optional[bool] = None) -> Plan:
    """What to run, as train_formulation.py arguments; stops on an inconsistent request."""
    algo, tag = args.algo, args.tag
    run_dir = runs_dir / (f"{algo}_formulation_seed{args.seed}_{tag}" + ("_smoke" if args.smoke else ""))
    run_id = f"{algo}s{args.seed}_{tag}"
    pinned = (algo in OFF_POLICY) and (_pin_supported() if pin is None else pin)
    argv = ["--config", CONFIG.as_posix(), "--algo", algo, "--seed", str(args.seed), "--tag", tag,
            "--eval-safety-override", "off"]
    if pinned:
        argv += ["--torch-threads", str(PINNED_THREADS)]
    if args.smoke:
        argv.append("--smoke")
    notes: List[str] = []
    if args.replay_buffer is not None and algo not in OFF_POLICY:
        raise SystemExit(f"--replay-buffer: {algo} has no replay buffer (SAC and TQC only)")
    if args.replay_buffer is not None and not args.resume:
        raise SystemExit("--replay-buffer goes with --resume")
```

The run folder is `runs/<algo>_formulation_seed<N>_bl3`. Every command carries the frozen config, the
learner, the seed, the tag and `--eval-safety-override off` (validation with the safety layer off; see
section 4.12). Pinned learners get 4 PyTorch threads. A replay buffer can only be restored for SAC or
TQC, and only when resuming.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 119-134</sub>

```python
if not args.resume:
    if (run_dir / "config.json").exists():
        raise SystemExit(f"{run_dir.name} already exists: continue it with --resume, or start a "
                         f"separate run with --tag")
    target = 4_096 if args.smoke else int(args.timesteps or DEFAULT_TIMESTEPS)
    if target <= 0:
        raise SystemExit("--timesteps must be positive")
    if not args.smoke:
        if target != BUDGET:
            argv += ["--train-to", str(target)]
        if algo in OFF_POLICY and target > BUDGET:
            argv += ["--extra-evals", str(BUDGET)]
        if target < BUDGET:
            notes.append(f"{target:,} steps stop partway through the curriculum "
                         f"(stages on the {BUDGET:,}-step schedule)")
    return Plan(run_dir, run_id, argv, pinned, target, notes=notes)
```

**A new run.** An existing `config.json` stops the request: a run is never silently overwritten.
The target is 3.0 M unless given. A target other than the 2.5 M budget becomes `--train-to`, which keeps
the stage boundaries on the 2.5 M schedule (past it the final stage holds). SAC and TQC runs past
2.5 M also evaluate at exactly 2.5 M (`--extra-evals`), as seed 0 was, so all seeds can be compared at
that point. A target below 2.5 M is allowed but stops partway through the curriculum, and a note says so.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 135-168</sub>

```python

if not (run_dir / "config.json").exists():
    raise SystemExit(f"nothing to continue: {run_dir} has no config.json")
steps = _checkpoints(run_dir, algo)
if not steps:
    raise SystemExit(f"nothing to continue: no {algo}_*_steps.zip checkpoint in {run_dir}")
budget = int(json.loads((run_dir / "config.json").read_text())["timesteps"])
target = int(args.timesteps or budget)
if target < budget:
    raise SystemExit(f"--timesteps {target:,} is below the run's budget {budget:,}; a run "
                     f"cannot be shortened (latest checkpoint {steps[-1]:,})")
if target == budget and (run_dir / "final_model.zip").exists():
    raise SystemExit(f"{run_dir.name} finished its {budget:,} steps; give --timesteps above "
                     f"{budget:,} to continue past it")
if target <= steps[-1]:
    raise SystemExit(f"{run_dir.name} has reached {steps[-1]:,} of {budget:,} steps; give "
                     f"--timesteps above {steps[-1]:,} to continue past it")
argv += ["--resume", (run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir).as_posix()]
if target > budget:
    argv += ["--extend-to", str(target)]
if algo in OFF_POLICY:
    if args.replay_buffer is None:
        argv += ["--replay-buffer", "none"]
        notes.append("replay buffer: empty, refilled before updates resume "
                     "(--replay-buffer restores the saved one)")
    else:
        buffer = (Path(args.replay_buffer) if args.replay_buffer != "saved"
                  else _saved_buffer(run_dir, algo, steps[-1]))
        if buffer is None or not buffer.exists():
            raise SystemExit(f"no saved replay buffer for {run_dir.name} at {steps[-1]:,} steps "
                             f"(train_formulation.REPLAY_BUFFER_DIR); continue without --replay-buffer")
        argv += ["--replay-buffer", str(buffer)]
        notes.append(f"replay buffer: {buffer}")
return Plan(run_dir, run_id, argv, pinned, target, resume_from=steps[-1], notes=notes)
```

**A resume.** The folder must hold a `config.json` and at least one checkpoint. The target defaults to
the run's own budget. A target below the budget, at the budget when the run has already finished, or
not past the latest checkpoint is refused with the reason. A target above the budget adds
`--extend-to`. For SAC and TQC the replay buffer starts empty (refilled before updates resume) unless
`--replay-buffer` restores the saved one, or a given file.

### 3.4 Another training on the same run

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 171-182</sub>

```python
def _run_name(tokens: List[str]) -> Optional[str]:
    """The run directory a training process works on, from its command line."""
    def value(flag, default=None):
        return tokens[tokens.index(flag) + 1] if flag in tokens[:-1] else default
    script = next((t for t in tokens if t.endswith(("train_formulation.py", "train_asv.py"))), None)
    if script is None:
        return None
    if script.endswith("train_formulation.py") and "--resume" in tokens:
        return Path(value("--resume")).name
    tag = value("--tag", TAG if script.endswith("train_asv.py") else "")
    name = f"{value('--algo', 'ppo')}_formulation_seed{value('--seed', '0')}" + (f"_{tag}" if tag else "")
    return name + ("_smoke" if "--smoke" in tokens else "")
```

Reconstructs the run folder a running training process works on, from its command line (either
script, with or without `--resume`).

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 185-201</sub>

```python
def _other_trainers() -> List[str]:
    try:
        import psutil
    except ImportError:
        return []
    names = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            tokens = proc.info["cmdline"] or []
        except (psutil.Error, OSError):
            continue
        if proc.info["pid"] == os.getpid() or any("multiprocessing" in t for t in tokens):
            continue
        name = _run_name([str(t).replace("\\", "/") for t in tokens])
        if name:
            names.append(name)
    return names
```

Lists the run folders of the other training processes on the machine (via `psutil`; the worker
processes, whose command lines contain `multiprocessing`, are skipped). `main()` refuses to start a run
that another process is already training, and warns when any other training is running, since both
then run slower.

### 3.5 CPU pinning, the console copy and the milestone log

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 204-221</sub>

```python
def _install_pinning(tf) -> None:
    """Pin once the workers exist: workers to the efficiency cores, the learner (this
    process) to the performance cores at AboveNormal priority."""
    import psutil
    base = tf.SubprocVecEnv

    class PinnedSubprocVecEnv(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            for proc in self.processes:
                psutil.Process(proc.pid).cpu_affinity(WORKER_CPUS)
            me = psutil.Process()
            me.cpu_affinity(LEARNER_CPUS)
            me.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            print(f"[CPU] learner pinned to CPUs 0-3 (AboveNormal, {PINNED_THREADS} threads), "
                  f"{len(self.processes)} workers to CPUs 4-11", flush=True)

    tf.SubprocVecEnv = PinnedSubprocVecEnv
```

Replaces `train_formulation`'s `SubprocVecEnv` with a subclass that, once its worker processes exist,
pins them to the efficiency cores and pins the learner process to the performance cores at raised
priority. Doing it after the workers start means the workers do not inherit the learner's affinity.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 224-240</sub>

```python
class _Tee:
    """Console output copied to the run log."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)
```

Writes everything printed to both the console and the run's log file
(`runs/<run>.log`).

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 243-250</sub>

```python
def _note(text: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:
        with open(MILESTONES, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
```

A time-stamped line printed and appended to `results/train_seed.log`, the record of when each run
started, stopped and finished. A write failure is ignored: the log is a convenience.

### 3.6 `main()`

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 257-289</sub>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1].split("\n\nA front")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=LEARNERS, help="the learner")
    ap.add_argument("--seed", type=int, default=0, help="training seed (default 0)")
    ap.add_argument("--timesteps", type=int, default=None,
                    help=f"total steps; default {DEFAULT_TIMESTEPS:,} for a new run, the run's own budget "
                         "when continuing (a larger value extends it)")
    ap.add_argument("--resume", action="store_true", help="continue the run from its latest checkpoint")
    ap.add_argument("--replay-buffer", nargs="?", const="saved", default=None, metavar="PKL",
                    help="SAC/TQC with --resume: restore the replay buffer saved with the checkpoint "
                         "(or this file); without it the buffer starts empty")
    ap.add_argument("--tag", default=TAG, help=f"run-directory suffix (default {TAG}, the paper runs)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, then stop")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)   # 4,096-step launch check
    args = ap.parse_args()
    os.chdir(ROOT)

    p = plan(args)
    others = _other_trainers()
    if p.run_dir.name in others and not args.dry_run:
        raise SystemExit(f"{p.run_dir.name} is being trained by another process")
    span = (f"{p.resume_from:,} -> {p.target:,}" if p.resume_from is not None else f"0 -> {p.target:,}")
    cpu = (f"pinned, {PINNED_THREADS} threads" if p.pinned else "unpinned, default threads")
    print(f"[train_asv] {p.run_dir.name}: {span} steps; CPU {cpu}", flush=True)
    for note in p.notes:
        print(f"[train_asv] {note}", flush=True)
    if others:
        print(f"[train_asv] also training: {', '.join(sorted(set(others)))} -- both runs will be slower",
              flush=True)
    print("[train_asv] python src/train_formulation.py " + " ".join(p.argv), flush=True)
    if args.dry_run:
        return 0
```

Parses the arguments (the help text is the module docstring), computes the plan, checks for another
process on the same run, and prints what will run, including the full `train_formulation.py`
command. `--dry-run` stops here.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 290-312</sub>

```python

sys.path.insert(0, str(ROOT / "src"))
import train_formulation as tf
if p.pinned:
    _install_pinning(tf)
log = open(ROOT / "runs" / f"{p.run_dir.name}.log", "w" if p.resume_from is None else "a",
           buffering=1, encoding="utf-8", errors="replace")
sys.stdout, sys.stderr = _Tee(sys.__stdout__, log), _Tee(sys.__stderr__, log)
verb = "continuing" if p.resume_from is not None else "training"
_note(f"== {p.run_id}: {verb} {span} steps via train_asv.py (baseline-v3; CPU {cpu})")
sys.argv = ["train_formulation.py", *p.argv]
try:
    tf.main()
except KeyboardInterrupt:
    _note(f"   {p.run_id}: stopped (Ctrl+C); continue with --resume")
    return 130
except SystemExit as exc:
    if exc.code not in (None, 0):
        _note(f"   {p.run_id}: stopped ({exc.code})")
    raise
finally:
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
```

Imports `train_formulation`, installs the pinning, opens the run log (appending on a resume), notes the
start, and runs `train_formulation.main()` with the planned arguments in `sys.argv`. Ctrl+C is recorded
as a stop that can be continued with `--resume`; another non-zero exit is recorded and passed on.

<sub>`static_dynamic_obstacles/src/train_asv.py`, lines 313-331</sub>

```python

ckpt = p.run_dir / f"{args.algo}_{BUDGET}_steps.zip"
if ckpt.exists() and not (p.run_dir / f"final_model_{BUDGET}.zip").exists():
    # As the paper runs: the 2.5 M checkpoint kept as the first phase's final model.
    shutil.copy2(ckpt, p.run_dir / f"final_model_{BUDGET}.zip")
    vecnorm = p.run_dir / f"{args.algo}_vecnormalize_{BUDGET}_steps.pkl"
    if vecnorm.exists():
        shutil.copy2(vecnorm, p.run_dir / f"final_vecnormalize_{BUDGET}.pkl")
_note(f"   {p.run_id}: trained to {_millions(p.target)} -> {p.run_dir.relative_to(ROOT)}")
rel = p.run_dir.relative_to(ROOT).as_posix()
print("\nNext steps:")
if args.tag == TAG and not args.smoke:
    print(f"  evaluations      bash results/train_seed.sh {args.algo} {args.seed} {CONFIG.as_posix()}")
print(f"  test set v4      python tools/tiers/test_set.py --version 4 --model {rel}/best_model.zip "
      f"--tag {p.run_id} --safety off --processes 4")
print(f"  final-model check python tools/tiers/test_set.py --version 4 --model {rel}/final_model.zip "
      f"--tag {p.run_id}_final --safety off --processes 4")
print(f"  watch the policy python src/test_asv.py --model {rel}")
return 0
```

After training: the 2.5 M checkpoint (and its normalisation statistics) is copied to
`final_model_2500000.zip`, as the paper runs kept the end of their first phase. Then the finish is noted
and the next commands are printed: the evaluation script, the test set v4 on the best and on the final
model (safety layer off), and `test_asv.py` to watch the policy.

---

## 4. `train_formulation.py`: the training program

The program trains five learners, four of which form the baseline (TD3 was dropped). The module
docstring summarises the learners, the frozen formulation, the training distribution and the
evaluation.

### 4.1 Imports and the episode monitor

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 47-108</sub>

```python
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch.nn as nn
from sb3_contrib import TQC, RecurrentPPO
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import constants as cfg  # noqa: E402
import curriculum  # noqa: E402
import scenario as scn  # noqa: E402
from env import ASVLidarEnv  # noqa: E402
from observation import observation_space  # noqa: E402
from features_extractor import ASVFeaturesExtractor  # noqa: E402

RUNS = Path(__file__).resolve().parent.parent / "runs"


class RetryingVecMonitor(VecMonitor):
    """VecMonitor whose CSV write survives a transient file lock.

    The first formulation run died at 1.91 M steps on `PermissionError` in
    `monitor.csv`'s flush: the run directory is inside OneDrive, whose sync
    client opens files it is uploading.  A lost monitor row costs nothing; a
    lost run costs three hours.
    """

    def step_wait(self):
        writer, self.results_writer = self.results_writer, None
        try:
            obs, rewards, dones, infos = super().step_wait()
        finally:
            self.results_writer = writer
        if writer is not None:
            for i in np.flatnonzero(dones):
                episode = infos[i].get("episode")
                if episode is None:
                    continue
                row = {k: episode[k] for k in ("r", "l", "t")}
                row.update({k: infos[i][k] for k in self.info_keywords})
                for attempt in range(5):
                    try:
                        writer.write_row(row)
                        break
                    except PermissionError:
                        time.sleep(0.2 * (attempt + 1))
        return obs, rewards, dones, infos
```

The learners come from Stable-Baselines3 (PPO, SAC, TD3) and `sb3-contrib` (TQC, RecurrentPPO). `RUNS`
is the default output folder.

`RetryingVecMonitor` records each finished episode (return `r`, length `l`, time `t`, and whether it
reached the goal, collided, and its scenario class) to `monitor.csv`. It differs from Stable-Baselines3's
`VecMonitor` only in surviving a locked file: the run folder was inside OneDrive, whose sync client
briefly locks files it uploads, and one early run died on such a lock at 1.91 M steps. The parent class
runs with its writer removed, then each row is written with up to five retries.

### 4.2 Learners and hyperparameters

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 111-177</sub>

```python
PROPULSION_STAGE = 4

# Scenario curriculum on the fraction of the budget.  Stages 1-2 teach the
# channel with no target; 3 introduces head-on and null; 4-5 all classes;
# baseline-v3 adds stages 6-7 (coupled layouts, `formulation_v3.py`).
STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS    # replaced by the overlay's (baseline-v3)

PPO_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 512,               # per worker; x10 workers = 5,120 per update
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": cfg.discount(0.99),  # 10 s horizon at 2 Hz (A12)
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    # The first run's approx_kl climbed from 0.01 to 0.25 with half of every
    # batch clipped: ten epochs over one rollout overfit it.  Early-stopping the
    # epochs at a KL budget keeps the update inside the trust region.
    "target_kl": 0.03,
}

# The off-policy learners: SAC (the deployed policy's learner) and TQC, its
# distributional variant; TD3 is kept but not in the baseline.  Same discount as PPO,
# so the learners differ in the learning algorithm and nothing else.  One gradient step per transition collected
# (`gradient_steps = num_envs` per vectorised step) is SAC's usual
# update-to-data ratio; `--gradient-steps` lowers it if throughput demands.
SAC_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": PPO_HYPERPARAMS["gamma"],
    "learning_starts": 10_000,
    "train_freq": 1,
    "ent_coef": "auto",
}
# TQC (Kuznetsov et al., 2020): SAC's settings with distributional critics, the
# paper's defaults -- 2 critics x 25 quantiles, the top 2 per critic dropped.
TQC_HYPERPARAMS = {"top_quantiles_to_drop_per_net": 2}
TQC_POLICY = {"n_quantiles": 25, "n_critics": 2}
# TD3 (Fujimoto et al., 2018) on the same replay settings as SAC, with the
# paper's target smoothing and delayed actor, and Gaussian exploration noise of
# 0.1 on the normalised action.  Dropped from the baseline (2026-09-24).
TD3_HYPERPARAMS = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": PPO_HYPERPARAMS["gamma"],
    "learning_starts": 10_000,
    "train_freq": 1,
    "policy_delay": 2,
    "target_policy_noise": 0.2,
    "target_noise_clip": 0.5,
}
TD3_ACTION_NOISE_SIGMA = 0.1
# RecurrentPPO: PPO's settings with an LSTM after the features extractor, for
# actor and critic separately.  It answers the memory question (04a section 8.2, rank 2)
# the context branch now partly answers by construction (A25).
RECURRENT_PPO_POLICY = {"lstm_hidden_size": 256, "n_lstm_layers": 1,
                        "enable_critic_lstm": True, "shared_lstm": False}
ALGORITHMS = {"ppo": PPO, "recurrent_ppo": RecurrentPPO, "td3": TD3,
              "sac": SAC, "tqc": TQC}
OFF_POLICY = ("td3", "sac", "tqc")
```

`PROPULSION_STAGE = 4` fixes the propulsion range for the whole run (from stop to twice cruise speed),
because slowing down and stopping are part of the COLREGs behaviour (Rule 8(e)). `STAGE_SCHEDULE` is the
scenario curriculum as (fraction of budget, stage) pairs; the baseline-v3 overlay replaces it.

| Learner | Type | Settings |
| --- | --- | --- |
| PPO | on-policy | 512 steps per worker per update (5,120 in all), minibatch 512, 10 epochs, $\lambda_{GAE} = 0.95$, clip 0.2, no entropy bonus, KL early stop at 0.03 |
| RecurrentPPO | on-policy | PPO's settings plus a 256-unit LSTM after the feature extractor, separate for actor and critic |
| SAC | off-policy | buffer 1 M, minibatch 256, $\tau = 0.005$, 10,000 random steps before learning, automatic entropy coefficient |
| TQC | off-policy | SAC's settings with distributional critics: 2 critics × 25 quantiles, top 2 per critic dropped |
| TD3 | off-policy | SAC's replay settings, delayed actor (every 2), target smoothing noise 0.2 clipped at 0.5, exploration noise 0.1 (dropped from the baseline) |

All use learning rate $3\times10^{-4}$ and the same discount, so the learners differ in the learning
algorithm and nothing else. `target_kl` was added after the first PPO run's KL divergence climbed from
0.01 to 0.25 with half of every batch clipped: ten epochs over one rollout overfitted it, and stopping
the epochs at a KL budget keeps each update small.

For the off-policy learners, `gradient_steps` is set in `main()` to the number of workers: one gradient
step per transition collected, SAC's usual ratio of updates to data.

**SAC** (the deployed learner) keeps two critics $Q_1, Q_2$ and a stochastic actor $\pi$. Each update
draws a minibatch from the replay buffer and moves the critics toward

$$y = r + \gamma\,(1-d)\left[\min_{j=1,2} Q_j^{\text{targ}}(s', a') - \alpha \log \pi(a' \mid s')\right], \qquad a' \sim \pi(\cdot \mid s'),$$

where $d$ marks a terminal transition, $Q^{\text{targ}}$ are slowly following copies
($\theta^{\text{targ}} \leftarrow \tau\theta + (1-\tau)\theta^{\text{targ}}$ with $\tau = 0.005$),
and $\alpha$ weights the entropy bonus that keeps exploration going. The actor maximises
$\min_j Q_j(s, a) - \alpha\log\pi(a\mid s)$. With `ent_coef = "auto"`, $\alpha$ is itself tuned so the
policy's entropy stays near a target.

### 4.3 Replay buffers

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 179-198</sub>

```python
# Replay buffers stay out of the repository (decisions, 2026-09-22): at 1 M
# transitions each is ~0.58 GB, past GitHub's file limit.  They go next to the
# repository -- here `PhD/asv_replay_buffers` in OneDrive; on a cluster clone,
# beside the clone.  During a run only the latest is kept, so a resume continues
# on the same data; a finished run keeps its final one (`KEEP_FINAL_BUFFER`).  (Never
# under AppData: the Microsoft Store Python silently redirects writes there.)
REPO_ROOT = Path(__file__).resolve().parents[3]
REPLAY_BUFFER_DIR = Path(os.environ.get("ASV_REPLAY_BUFFER_DIR",
                                        str(REPO_ROOT.parent / "asv_replay_buffers")))
REPLAY_BUFFER_MIN_FREE_GB = 3.0
# What survives a finished off-policy run, at ~0.58 GB per file.
# `KEEP_FINAL_BUFFER`: the buffer at the last checkpoint, so **training can be
# continued past the budget** (as the deployed SAC run was, from 2.5 M to 3.0 M).
# Without it a continuation
# starts from an empty buffer, which is a different experiment.
# `KEEP_BEST_BUFFER`: the buffer of the best validation-set model, for
# fine-tuning from that state.  Off by default: it doubles the cost and the
# final buffer is what a continuation needs.
KEEP_FINAL_BUFFER = True
KEEP_BEST_BUFFER = False
```

An off-policy learner stores past transitions in a replay buffer, about 0.58 GB at 1 M transitions,
too large for the repository. Buffers go to a folder beside it (`asv_replay_buffers`, or the
`ASV_REPLAY_BUFFER_DIR` environment variable). A buffer exists so that a resumed run continues on the
same data; a resume without it is a different experiment. Saving is skipped when less than 3 GB is free.
After a run finishes, the buffer at the last checkpoint is kept (so the run can be extended later); the
buffer of the best model is not kept by default.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 306-315</sub>

```python
def _retry(action, attempts: int = 30, wait_s: float = 2.0) -> bool:
    """OneDrive can hold a file open while it syncs (as it did `monitor.csv`)."""
    for i in range(attempts):
        try:
            action()
            return True
        except PermissionError:
            time.sleep(wait_s)
    print("[BUFFER] a replay-buffer file stayed locked; left in place", flush=True)
    return False
```

Retries a file operation for up to a minute while OneDrive holds the file.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 318-319</sub>

```python
def replay_buffer_path(run_dir: Path, algo: str, steps: int, base: Optional[Path] = None) -> Path:
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_{int(steps)}_steps.pkl"
```

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 322-331</sub>

```python
def best_replay_buffer_path(run_dir: Path, algo: str, base: Optional[Path] = None) -> Path:
    """The buffer that goes with `best_model.zip` (decision, 2026-09-23).

    Off-policy runs keep **two** buffers and no more: the most recent checkpoint,
    so a resume continues on the same data, and the best development-set model,
    so it can be fine-tuned later from the state it was actually in.  The name
    has no step number, so the checkpoint pruning (which globs `*_steps.pkl`)
    leaves it alone.
    """
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_best.pkl"
```

Buffer names: one per checkpoint step count, and one for the best model without a step count, so the
pruning of old checkpoint buffers (which matches `*_steps.pkl`) leaves it alone.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 334-345</sub>

```python
def save_replay_buffer(model, target: Path) -> bool:
    """Write a buffer atomically, skipping it when the disk is nearly full."""
    import shutil
    target.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target.parent).free / 1e9
    if free_gb < REPLAY_BUFFER_MIN_FREE_GB:
        print(f"[BUFFER] {free_gb:.1f} GB free -- {target.name} NOT saved", flush=True)
        return False
    partial = target.with_name(target.stem + ".partial.pkl")
    model.save_replay_buffer(str(partial))
    _retry(lambda: os.replace(partial, target))
    return True
```

The buffer is written under a temporary name and then renamed, so a crash never leaves a half-written
file under the real name.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 348-371</sub>

```python
class ReplayBufferCheckpoint(BaseCallback):
    """Saves the off-policy replay buffer at the model checkpoints, outside the
    repository, keeping only the latest (see `REPLAY_BUFFER_DIR`)."""

    def __init__(self, run_dir: Path, algo: str, save_freq: int, base: Optional[Path] = None):
        super().__init__(0)
        self.run_dir, self.algo = Path(run_dir), algo
        self.save_freq, self.base = int(save_freq), base

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.save()
        return True

    def save(self) -> Optional[Path]:
        steps = int(self.model.num_timesteps)
        target = replay_buffer_path(self.run_dir, self.algo, steps, self.base)
        if not save_replay_buffer(self.model, target):
            print(f"   a resume from {steps:,} would refill the buffer", flush=True)
            return None
        for old in target.parent.glob(f"{self.algo}_replay_buffer_*_steps.pkl"):
            if old != target:
                _retry(lambda old=old: old.unlink(missing_ok=True))
        return target
```

A callback that saves the buffer at the same interval as the model checkpoints and deletes the
older checkpoint buffers of the run, keeping only the latest. `n_calls` counts vectorised steps, so the
interval is the checkpoint interval divided by the number of workers.

### 4.4 Deterministic actions for evaluation

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 201-224</sub>

```python
class EpisodeActor:
    """Deterministic actions for one episode, for any learner.

    RecurrentPPO's policy carries an LSTM state; calling `predict` without it
    would reset the memory every step and evaluate a different policy from the
    one trained.  `reset()` at each episode start.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.recurrent = isinstance(model, RecurrentPPO)
        self.reset()

    def reset(self) -> None:
        self.state = None
        self.start = np.ones((1,), dtype=bool)

    def __call__(self, obs):
        if not self.recurrent:
            return self.model.predict(obs, deterministic=True)[0]
        action, self.state = self.model.predict(obs, state=self.state,
                                                episode_start=self.start, deterministic=True)
        self.start = np.zeros((1,), dtype=bool)
        return action
```

Evaluation uses the policy's deterministic action (the mean of its action distribution, without
sampling). RecurrentPPO carries an LSTM memory: calling `predict` without passing the memory back would
reset it every step and evaluate a different policy from the one trained. `EpisodeActor` carries the
memory through an episode and marks the first step as an episode start. For the other learners it is a
plain deterministic `predict`.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 226-227</sub>

```python
EVAL_CLASSES = ("head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target")
COLREGS_PARTS = ("port", "bow", "side", "hold", "r8")
```

The six encounter classes of the decoupled validation set, and the five COLREGs violation parts counted
in evaluation (`port`: turning the wrong way while giving way; `bow`: crossing ahead of the target; `side`: passing on the wrong side; `hold`: not holding course and speed while being overtaken; `r8`: action too late or too small; see `rl_policy_reward.md`, section 6).

### 4.5 What a run records about itself

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 230-241</sub>

```python
def _platform() -> Dict:
    """Software and machine a run trained on (A26): the campaign may split between
    this machine and a cluster, and the versions are what must match."""
    import platform
    import sb3_contrib
    import stable_baselines3
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__, "numpy": np.__version__,
            "os": platform.platform(), "machine": platform.node(),
            "cpu_count": os.cpu_count(), "git": _git_state()}
```

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 244-256</sub>

```python
def _git_state() -> Dict:
    """The commit a run trained from, and whether `src/` had uncommitted changes
    (tracked bytecode excluded: every Python run rewrites it)."""
    import subprocess
    here = str(Path(__file__).resolve().parent)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                              text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here,
                                capture_output=True, text=True, check=True).stdout.splitlines()
        return {"head": head, "src_dirty": any("__pycache__" not in s for s in status)}
    except Exception:
        return {"head": "unknown", "src_dirty": None}
```

The software versions, the machine, the commit the code came from and whether `src/` had uncommitted
changes. A run can then be reproduced, and runs split across machines can be checked for matching
versions.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 259-270</sub>

```python
def _formulation_switches() -> Dict:
    """The settings a run's reward and scenario draw depend on (F86): recorded in
    `config.json` so a resume can refuse code that has changed underneath it."""
    return {"R2_SLOWDOWN_TEST": cfg.R2_SLOWDOWN_TEST,
            "CROSSING_PORT_SHARE_TRAINING": cfg.CROSSING_PORT_SHARE_TRAINING,
            "V_HOLD_GROWS": cfg.V_HOLD_GROWS,
            "V_PORT_HEADING_DEAD_DEG": cfg.V_PORT_HEADING_DEAD_DEG,
            "V_PORT_LATCHED_RHO": cfg.V_PORT_LATCHED_RHO,
            "V_PORT_HEADING_NEEDS_ADMISSIBLE": cfg.V_PORT_HEADING_NEEDS_ADMISSIBLE,
            "STAGE3_WEIGHTS": cfg.CURRICULUM_STAGES[3].get("weights"),
            "DEFAULT_GEOMETRY_MODE": cfg.DEFAULT_GEOMETRY_MODE,
            "OBSERVATION_SCHEMA_VERSION": cfg.OBSERVATION_SCHEMA_VERSION}
```

The settings the reward and the scenario draw depend on. They are written to `config.json`, and a
resume refuses to continue when the current code has different values, because the continued run would
then train on a different problem from the one it started on.

### 4.6 The scenario curriculum

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 273-278</sub>

```python
def stage_at(fraction: float) -> int:
    stage = STAGE_SCHEDULE[0][1]
    for start, value in STAGE_SCHEDULE:
        if fraction >= start:
            stage = value
    return stage
```

The stage at a given fraction of the budget: the last schedule entry whose start fraction has been
reached. With baseline-v3's schedule and a 2.5 M curriculum budget the stages start at

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| from (M steps) | 0 | 0.16 | 0.36 | 0.64 | 1.00 | 1.50 | 2.00 |

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 374-400</sub>

```python
class ScenarioStageCallback(BaseCallback):
    def __init__(self, total: int, log_path: str, resume: bool = False):
        super().__init__(0)
        self.total = int(total)
        self.log_path = log_path
        self.stage = None
        self.transitions: List[Dict] = []
        if resume and Path(log_path).exists():
            with open(log_path) as fh:
                self.transitions = json.load(fh)

    def _apply(self) -> None:
        wanted = stage_at(self.num_timesteps / max(self.total, 1))
        if wanted != self.stage:
            self.training_env.env_method("set_scenario_stage", wanted)
            self.stage = wanted
            self.transitions.append({"timesteps": int(self.num_timesteps), "stage": wanted})
            print(f"[CURRICULUM] t={self.num_timesteps:,} -> scenario stage {wanted}", flush=True)
            with open(self.log_path, "w") as fh:
                json.dump(self.transitions, fh, indent=1)

    def _on_training_start(self) -> None:
        self._apply()

    def _on_step(self) -> bool:
        self._apply()
        return True
```

At the start of training and after every step, the callback computes the stage for the current step
count and, when it changes, tells every worker (`set_scenario_stage`) and appends the switch to
`curriculum.json`. The division uses the curriculum budget, so an extended run stays in stage 7. On a
resume, the earlier switches are read back so the file keeps the whole history.

### 4.7 The workers

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 281-303</sub>

```python
def make_env(rank: int, seed: int, stage: int, randomisation, torch_threads: int = 0,
             supervisor: bool = True, low_speed_start_frac: float = 0.0,
             r2_slowdown_test: str = None, overlay=False):
    def _init():
        if overlay:                  # baseline-v3: every worker installs the overlay too
            import importlib
            importlib.import_module("formulation_v3" if overlay is True else str(overlay)).apply(cfg)
        if torch_threads:
            import torch
            torch.set_num_threads(torch_threads)
        if r2_slowdown_test:
            cfg.R2_SLOWDOWN_TEST = r2_slowdown_test
        curriculum.apply_stage(PROPULSION_STAGE)
        # F68: `supervisor=False` trains without the stop latch, so R_ESTOP and
        # the latch-held speed-gate suspension never act -- the stop becomes a
        # runtime layer evaluated around the policy, not part of what it learns.
        env = ASVLidarEnv(render_mode=None, scenario_stage=stage,
                          vessel_randomisation=randomisation,
                          emergency_stop=supervisor,
                          low_speed_start_frac=low_speed_start_frac)
        env.reset(seed=seed + rank)
        return env
    return _init
```

Returns a function that each worker process runs to build its environment. In order:

1. install the formulation overlay (baseline-v3 or v4) in the worker's own copy of `constants`, since
   each worker is a separate process;
2. limit PyTorch to one thread when the learner's threads are set, so the workers do not compete with
   the learner;
3. apply the propulsion stage;
4. build `ASVLidarEnv` at the current scenario stage, with hull randomisation, the safety layer on or
   off (the deployed run: off, so the stop and its penalty are not part of what the policy learns) and
   the share of slow starts;
5. reset it with seed `seed + rank`, so each worker draws a different episode sequence.

### 4.8 The decoupled validation set and one evaluation episode

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 403-416</sub>

```python
def development_set(per_class: int) -> List:
    """Fixed evaluation scenarios, generated once, stage 5, development namespace."""
    generator = scn.ScenarioGenerator(stage=5, seed_namespace="development")
    out = []
    for cls in EVAL_CLASSES:
        index, found = 0, 0
        while found < per_class and index < 50 * per_class:
            built = generator.sample(scn.seed_for("development", 10_000 * (EVAL_CLASSES.index(cls) + 1) + index),
                                     encounter_class=cls)
            index += 1
            if built is not None:
                out.append(built)
                found += 1
    return out
```

`per_class` scenarios of each of the six classes from the generator at stage 5, in the validation seed
namespace. Scenario $k$ of class $c$ uses seed index $10{,}000\,(c+1) + k$; draws the generator rejects
are skipped, so the set is the first `per_class` valid draws. The set is the same every time it is
built. With `per_class = 20` it has 120 episodes.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 419-459</sub>

```python
def run_eval_episode(model, env: ASVLidarEnv, built, seed: int) -> Dict:
    obs, _ = env.reset(seed=seed, options={"generated": built})
    total = 0.0
    steps = 0
    col_sum = 0.0
    violation_frames = defaultdict(int)
    dom_frames = 0
    cte = []
    min_range = float("inf")
    speeds = []
    actor = EpisodeActor(model)
    while True:
        action = actor(obs)
        obs, reward, term, trunc, info = env.step(action)
        speeds.append(float(info["speed_mps"]))
        steps += 1
        total += float(reward)
        col_sum += float(info["reward/weighted/col"])
        for part in COLREGS_PARTS:
            violation_frames[part] += int(info.get(f"colregs/v_{part}", 0.0) > 0.0)
        dom_frames += int(info["reward/term/dom"] < 0.0)
        cte.append(abs(float(info["cross_track_error"])))
        for target in env.targets:
            min_range = min(min_range, float(np.hypot(target.x - env.asv_x, target.y - env.asv_y)))
        if term or trunc:
            break
    # Collision first, as the reward charges it: a step that both reaches the
    # goal and collides is paid -300, and labelling it a goal hid F49.
    outcome = (f"collision:{info['collision_kind']}" if info["collided"] else
               "goal" if info["reached_goal"] else "timeout")
    return {"class": built.encounter_class, "width": float(built.nominal_width),
            # The drawn geometry, so a class result can be split without a join
            # (A15's floor label; the crossing side follows from `ct_deg`).
            "dcpa_m": float(getattr(built, "dcpa_m", 0.0)),
            "ct_deg": float(getattr(built, "ct_deg", 0.0)),
            "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
            "outcome": outcome, "steps": steps, "return": total, "colregs_integral": col_sum,
            **{f"frames_v_{p}": violation_frames[p] for p in COLREGS_PARTS},
            "domain_intrusion_frames": dom_frames, "estops": int(info["estop/events"]),
            "mean_abs_cte": float(np.mean(cte)), "min_target_range": min_range,
            "mean_speed": float(np.mean(speeds)), "max_speed": float(np.max(speeds))}
```

Runs one episode with the deterministic policy and returns one row: the outcome, the return, the
COLREGs penalty summed over the episode, the frames with each violation part, the frames with a target
inside the ship domain, the emergency stops, the mean cross-track error, the closest range to any
target, and the mean and largest speed. The scenario's drawn geometry (DCPA and crossing angle) is kept
in the row so results can be split by it. **A collision is counted before a goal**: a step that reaches
the goal and collides is paid as a collision by the reward, and the outcome follows the reward.

### 4.9 `FormulationEvalCallback`: periodic validation and checkpoint selection

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 471-488</sub>

```python
def __init__(self, run_dir: Path, eval_freq: int, per_class: int,
             supervisor_modes=("on",), resume_from: Optional[int] = None,
             algo: str = "ppo"):
    super().__init__(0)
    self.run_dir = Path(run_dir)
    self.algo = str(algo)
    self.eval_freq = int(eval_freq)
    self.scenarios = development_set(per_class)
    self.supervisor_modes = tuple(supervisor_modes)
    curriculum.apply_stage(PROPULSION_STAGE)
    self.env = ASVLidarEnv(render_mode=None)
    self.best = -np.inf
    self.next_eval = self.eval_freq
    self.history: List[Dict] = []
    self.extra_evals: List[int] = []      # one-off points besides every eval_freq (sorted)
    self.resume_from = resume_from
    if resume_from is not None:
        self._restore(int(resume_from))
```

Builds the validation set once, a separate evaluation environment at the nominal hull, and the
bookkeeping: the best score so far, the next evaluation step, the history and any extra one-off
evaluation points.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 490-513</sub>

```python
def _restore(self, steps: int) -> None:
    """Resume (F86): keep what was evaluated up to the checkpoint, drop what
    the resumed run will redo, and carry the best-model score forward."""
    summary = self.run_dir / "eval_summary.json"
    if summary.exists():
        with open(summary) as fh:
            self.history = [h for h in json.load(fh) if int(h["timesteps"]) <= steps]
        with open(summary, "w") as fh:
            json.dump(self.history, fh, indent=1)
    select_on = "off" if "off" in self.supervisor_modes else self.supervisor_modes[0]
    scores = [h["goal_rate"] - 2.0 * h["collision_rate"] for h in self.history
              if h.get("supervisor", select_on) == select_on]
    self.best = max(scores) if scores else -np.inf
    detail = self.run_dir / "eval_episodes.csv"
    if detail.exists():
        with open(detail, newline="") as fh:
            rows = list(csv.DictReader(fh))
        kept = [r for r in rows if int(float(r["timesteps"])) <= steps]
        if rows:
            with open(detail, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(kept)
    self.next_eval = (steps // self.eval_freq + 1) * self.eval_freq
```

On a resume, evaluations after the checkpoint are dropped from `eval_summary.json` and
`eval_episodes.csv` (the resumed run redoes them), the best score is recomputed from what remains, and
the next evaluation is set to the first multiple of the interval after the checkpoint.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 515-518</sub>

```python
def _evaluate(self) -> None:
    select_on = "off" if "off" in self.supervisor_modes else self.supervisor_modes[0]
    for mode in self.supervisor_modes:
        self._evaluate_mode(mode, select=(mode == select_on))
```

Evaluates in each requested safety-layer mode. Selection uses the "off" pass when it is evaluated.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 520-575</sub>

```python
def _evaluate_mode(self, mode: str, select: bool) -> None:
    started = time.time()
    self.env.estop_enabled = (mode == "on")
    rows = [dict(run_eval_episode(self.model, self.env, built, 900_000 + i), supervisor=mode)
            for i, built in enumerate(self.scenarios)]
    n = len(rows)
    summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": n,
               "goal_rate": sum(r["outcome"] == "goal" for r in rows) / n,
               "collision_rate": sum(r["outcome"].startswith("collision") for r in rows) / n,
               "timeout_rate": sum(r["outcome"] == "timeout" for r in rows) / n,
               "mean_return": float(np.mean([r["return"] for r in rows])),
               "mean_colregs_integral": float(np.mean([r["colregs_integral"] for r in rows])),
               "estops_per_episode": float(np.mean([r["estops"] for r in rows])),
               # F68: the share of episodes in which the runtime layer had to act.
               "intervention_rate": float(np.mean([r["estops"] > 0 for r in rows])),
               "eval_wall_s": round(time.time() - started, 1)}
    for kind in ("boundary", "obstacle", "target"):
        summary[f"collision_{kind}"] = sum(r["outcome"] == f"collision:{kind}" for r in rows) / n
    for cls in EVAL_CLASSES:
        sel = [r for r in rows if r["class"] == cls]
        if not sel:
            continue
        summary[f"{cls}/goal"] = sum(r["outcome"] == "goal" for r in sel) / len(sel)
        summary[f"{cls}/collision"] = sum(r["outcome"].startswith("collision") for r in sel) / len(sel)
        summary[f"{cls}/colregs"] = float(np.mean([r["colregs_integral"] for r in sel]))
        summary[f"{cls}/intervention"] = float(np.mean([r["estops"] > 0 for r in sel]))
    self.history.append(summary)

    with open(self.run_dir / "eval_summary.json", "w") as fh:
        json.dump(self.history, fh, indent=1)
    detail = self.run_dir / "eval_episodes.csv"
    new = not detail.exists()
    with open(detail, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["timesteps", *rows[0].keys()])
        if new:
            writer.writeheader()
        for r in rows:
            writer.writerow({"timesteps": int(self.num_timesteps), **r})

    for key, value in summary.items():
        if isinstance(value, (int, float)):
            self.logger.record(f"eval_supervisor_{mode}/{key}", value)
    score = summary["goal_rate"] - 2.0 * summary["collision_rate"]
    if select and score > self.best:
        self.best = score
        self.model.save(self.run_dir / "best_model.zip")
        self.training_env.save(str(self.run_dir / "best_vecnormalize.pkl"))
        # Off-policy only: the buffer that belongs to this best model, so it
        # can be resumed or fine-tuned from the state it was in.
        if getattr(self.model, "replay_buffer", None) is not None:
            save_replay_buffer(self.model, best_replay_buffer_path(self.run_dir, self.algo))
    print(f"[EVAL] t={self.num_timesteps:,} safety {mode} goal {summary['goal_rate']:.2f} "
          f"collision {summary['collision_rate']:.2f} timeout {summary['timeout_rate']:.2f} "
          f"return {summary['mean_return']:.1f} colregs {summary['mean_colregs_integral']:.1f} "
          f"intervention {summary['intervention_rate']:.2f} "
          f"({summary['eval_wall_s']} s)", flush=True)
```

Runs every validation episode with evaluation seed $900{,}000 + i$ (the same per episode at every
evaluation), then:

- summarises the rates (goal, collision, time-out, collision by kind), the mean return and COLREGs
  penalty, the emergency stops and the **intervention rate**, the share of episodes in which the safety
  layer acted, overall and per class;
- appends the summary to `eval_summary.json` and every episode row to `eval_episodes.csv`, and logs
  the numbers to TensorBoard;
- computes the **selection score**

  $$S = \text{goal rate} - 2 \times \text{collision rate},$$

  which weighs a collision twice a missed goal, and, when it beats the best, saves the model as
  `best_model.zip` with its normalisation statistics (and, for off-policy learners, its replay buffer).

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 577-586</sub>

```python
def _on_step(self) -> bool:
    if self.num_timesteps >= self.next_eval:
        self.next_eval += self.eval_freq
        while self.extra_evals and self.extra_evals[0] <= self.num_timesteps:
            self.extra_evals.pop(0)        # this evaluation covers it
        self._evaluate()
    elif self.extra_evals and self.num_timesteps >= self.extra_evals[0]:
        self.extra_evals.pop(0)
        self._evaluate()
    return True
```

Evaluates every `eval_freq` steps, and at the extra points (such as 2.5 M); an extra point that
coincides with a regular one is covered by it. A last evaluation runs when training ends.

### 4.10 Two helpers

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 592-610</sub>

```python
def _no_efficiency_mode() -> None:
    """Opt this process out of Windows EcoQoS.  A hidden background process on a
    hybrid CPU (here 2 P-cores + 8 E-cores) is moved to the E-cores, which cut
    TQC from 14 to 4-5 steps/s on 2026-09-26; opting out restored 14.  A no-op
    elsewhere, and a failure only costs speed."""
    if sys.platform != "win32":
        return
    import ctypes

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                    ("StateMask", ctypes.c_ulong)]
    state = _State(1, 1, 0)   # execution-speed throttling: explicitly off
    try:
        ctypes.windll.kernel32.SetProcessInformation(
            ctypes.windll.kernel32.GetCurrentProcess(), 4, ctypes.byref(state),
            ctypes.sizeof(state))   # 4 = ProcessPowerThrottling
    except (AttributeError, OSError):
        pass
```

On Windows, a background process on a hybrid CPU can be throttled to the efficiency cores ("EcoQoS");
this cut TQC from 14 to 4–5 steps per second once. The call opts the process out. Elsewhere it does
nothing, and a failure only costs speed.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 613-625</sub>

```python
def _eval_callback(args, run_dir, resume_steps, baseline):
    """The validation-set evaluation.  baseline-v3 adds its coupled part
    (`formulation_v3.field_development_set`) and reports it apart."""
    modes = ("off", "on") if args.eval_supervisor == "both" else (args.eval_supervisor,)
    import baseline_config
    if baseline and "overlay" in baseline.get("formulation", {}):
        import formulation_v3
        from finetune_field import FieldEvalCallback
        return FieldEvalCallback(run_dir, args.eval_freq, args.eval_freq, modes, args.algo,
                                 args.eval_per_class, extra=formulation_v3.field_development_set,
                                 resume_from=resume_steps)
    return FormulationEvalCallback(run_dir, args.eval_freq, args.eval_per_class,
                                   supervisor_modes=modes, resume_from=resume_steps, algo=args.algo)
```

Chooses the validation callback for the formulation:

- **baseline-v3** (a formulation with an overlay): `FieldEvalCallback` with the 120 decoupled episodes
  plus `formulation_v3.field_development_set()`, the 150 coupled episodes. Selection is on the score
  over all 270;
- otherwise: `FormulationEvalCallback` with the decoupled set only.

### 4.11 `main()`: arguments

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 628-697</sub>

```python
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timesteps", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=10)
    ap.add_argument("--eval-freq", type=int, default=200_000)
    ap.add_argument("--eval-per-class", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs-dir", type=Path, default=RUNS,
                    help="output root (default: the project's runs/; RetryingVecMonitor "
                         "handles OneDrive's file locks)")
    ap.add_argument("--tag", default="", help="suffix for the run directory")
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="PyTorch threads in the learner (workers get 1); 0 keeps the default, "
                         "which oversubscribes the CPU alongside the environment workers")
    ap.add_argument("--init-model", type=Path, default=None,
                    help="Tier 2: fine-tune from this saved model instead of a fresh policy")
    ap.add_argument("--init-vecnormalize", type=Path, default=None,
                    help="reward-normalisation statistics to continue from (with --init-model)")
    ap.add_argument("--train-safety", "--train-supervisor", dest="train_supervisor", choices=("on", "off"), default="on",
                    help="F68: run the stop latch in the training environments")
    ap.add_argument("--eval-safety", "--eval-supervisor", dest="eval_supervisor", choices=("on", "off", "both"), default="on",
                    help="F68: evaluate with the stop latch off, on, or both")
    ap.add_argument("--eval-safety-override", choices=("on", "off", "both"), default=None,
                    help="reporting only: replaces the frozen config's eval_supervisor (decision, "
                         "2026-10-07: development evaluations run safety off; selection always uses "
                         "the safety-off pass, so training is unchanged)")
    ap.add_argument("--low-speed-start-frac", type=float, default=0.0,
                    help="F68: share of training episodes starting slow or at rest")
    ap.add_argument("--r2-slowdown-test", choices=("coast", "stop"), default=None,
                    help="F70: R-2's slowing test (default: constants.R2_SLOWDOWN_TEST)")
    ap.add_argument("--checkpoint-every", type=int, default=250_000,
                    help="environment steps between checkpoints")
    ap.add_argument("--resume", type=Path, default=None,
                    help="F86: continue this run directory from its latest checkpoint "
                         "(learner, budget and switches are read from its config.json)")
    ap.add_argument("--extend-to", type=int, default=None,
                    help="with --resume: raise the run's step budget to this total (recorded in "
                         "config.json); the stage boundaries stay on the run's original budget, so "
                         "the curriculum keeps its final stage past it")
    ap.add_argument("--replay-buffer", default="auto",
                    help="off-policy --resume: 'auto' restores the buffer saved with the checkpoint "
                         "(refilling it when none is found), 'none' starts from an empty buffer and "
                         "refills it before updating, or the path of a saved buffer (.pkl)")
    ap.add_argument("--train-to", type=int, default=None,
                    help="with --config, a new run: train straight to this many steps.  The stage "
                         "boundaries stay fractions of the frozen budget: past it the final stage "
                         "holds -- the curriculum timing of a run extended with --extend-to, without "
                         "the stop (decision, 2026-10-10: seeds 1-2); short of it the run stops "
                         "partway through the curriculum")
    ap.add_argument("--extra-evals", type=str, default=None,
                    help="comma-separated evaluation timesteps besides every --eval-freq, e.g. "
                         "2500000 where an extended run's first phase ended")
    ap.add_argument("--algo", choices=tuple(ALGORITHMS), default="ppo",
                    help="learner: PPO, RecurrentPPO, SAC, TQC (the baseline), or TD3")
    ap.add_argument("--gradient-steps", type=int, default=0,
                    help="TD3/SAC/TQC gradient steps per vectorised step (0 = num_envs)")
    ap.add_argument("--fixed-stage", type=int, default=0,
                    help="train on one scenario stage throughout instead of the curriculum")
    ap.add_argument("--config", type=Path, default=None,
                    help="F93: a frozen baseline (configs/baseline_v1.json) -- applies its run "
                         "arguments and refuses to start if the code no longer matches it")
    ap.add_argument("--start-pool", type=Path, default=None,
                    help="hand-back starts (planning/archive/HANDBACK_STARTS_PLAN.md): a pool from "
                         "tools/diagnostics/harvest_handback_starts.py; a run-time variant, recorded")
    ap.add_argument("--start-share", type=float, default=0.25,
                    help="share of episodes that start from the pool (from --start-min-stage)")
    ap.add_argument("--start-min-stage", type=int, default=6)
    ap.add_argument("--start-jitter", choices=("on", "off"), default="on")
    args = ap.parse_args()
```

The main groups:

- **run size and output**: `--timesteps`, `--seed`, `--num-envs` (10), `--eval-freq` (200,000),
  `--eval-per-class`, `--checkpoint-every` (250,000), `--runs-dir`, `--tag`, `--smoke` (a 4,096-step
  launch check);
- **learner**: `--algo`, `--gradient-steps`, `--torch-threads`;
- **frozen formulation**: `--config` sets every run argument from the file, so only the learner, seed
  and tag come from the command line;
- **safety layer**: `--train-safety`, `--eval-safety` (off, on or both) and
  `--eval-safety-override`, which changes only what is reported (selection always uses the "off"
  pass);
- **continuing**: `--resume`, `--extend-to`, `--replay-buffer`, `--train-to`, `--extra-evals`;
- **variants** kept for studies: `--init-model` (PPO fine-tune), `--fixed-stage`, `--r2-slowdown-test`,
  `--low-speed-start-frac`, and the hand-back start pool (`--start-pool`, `--start-share`,
  `--start-min-stage`, `--start-jitter`).

### 4.12 `main()`: the frozen formulation

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 698-729</sub>

```python
_no_efficiency_mode()

baseline = None
if args.config:
    # F93: the campaign's learners differ in the learner and nothing else.  The
    # file sets every run argument; only --algo, --seed and --tag come from the CLI.
    import baseline_config
    with open(args.config) as fh:
        baseline = json.load(fh)
    if args.algo not in baseline["learners"]:
        raise SystemExit(f"{args.algo} is not a learner in {baseline['id']}")
    if args.fixed_stage or args.init_model or args.r2_slowdown_test:
        raise SystemExit("--config runs the frozen formulation; drop --fixed-stage, "
                         "--init-model and --r2-slowdown-test")
    overlay = baseline_config.overlay_module(baseline)
    if overlay:
        # baseline-v3: install the overlay (its stages, schedule) before the check.
        import importlib
        ov = importlib.import_module(overlay)
        ov.apply(cfg)
        sys.modules[__name__].STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS
    problems = baseline_config.check(cfg, sys.modules[__name__], baseline)
    if problems:
        raise SystemExit(f"code does not match {baseline['id']}: " + "; ".join(problems))
    for key, value in baseline["run_args"].items():
        setattr(args, key, value)
    args.gradient_steps = 0              # num_envs, as recorded in the file
    if args.smoke:                       # a launch check, not a result: "_smoke" run dir
        args.timesteps, args.eval_freq, args.checkpoint_every = 4_096, 10**9, 10**9
        args.eval_per_class = 1
    print(f"[CONFIG] {baseline['id']} (formulation {baseline['formulation_digest']}): "
          f"{args.algo} seed {args.seed}", flush=True)
```

With `--config`:

1. the learner must be one of the file's learners, and the options that would change the formulation
   are refused;
2. the overlay named in the file is installed in this process and the module's `STAGE_SCHEDULE` is
   replaced by the overlay's;
3. `baseline_config.check` compares the code with the frozen file (constants, reward, observation,
   stages, hyperparameters) and stops on any difference (`rl_policy_constants.md`, section 4);
4. the file's run arguments are applied (for baseline-v3: 10 workers, 2.5 M steps, validation every
   200,000 steps with 20 per class, safety layer off in training and both in validation, 15 % slow
   starts, checkpoints every 250,000 steps).

### 4.13 `main()`: resuming, extending and training straight through

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 731-738</sub>

```python
global STAGE_SCHEDULE
if args.fixed_stage:
    STAGE_SCHEDULE = ((0.0, int(args.fixed_stage)),)
if args.torch_threads:
    import torch
    torch.set_num_threads(int(args.torch_threads))
if args.r2_slowdown_test:
    cfg.R2_SLOWDOWN_TEST = args.r2_slowdown_test      # the evaluation process too
```

A fixed stage replaces the schedule; the learner's thread count and the Rule 2 test variant are set
here.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 740-797</sub>

```python
resume_steps, resume_ckpt, resume_vecnorm, previous = None, None, None, None
if args.resume:
    # F86: the run's own config decides what it is; the CLI cannot change it.
    run_dir = args.resume if args.resume.is_absolute() else Path.cwd() / args.resume
    with open(run_dir / "config.json") as fh:
        previous = json.load(fh)
    for key in ("algo", "seed", "timesteps", "num_envs", "train_supervisor",
                "eval_supervisor", "low_speed_start_frac", "eval_freq", "eval_per_class",
                "curriculum_budget", "extra_evals"):
        if key in previous:
            setattr(args, key, previous[key])
    hb = previous.get("handback_starts")
    args.start_pool = Path(hb["pool"]) if hb else None
    if hb:
        args.start_share, args.start_min_stage = hb["share"], hb["min_stage"]
        args.start_jitter = "on" if hb["jitter"] else "off"
    mismatched = [f"{k}: run {previous[k]!r}, code {v!r}"
                  for k, v in _formulation_switches().items()
                  if k in previous.get("switches", {}) and previous["switches"][k] != v]
    if previous.get("observation_schema") not in (None, cfg.OBSERVATION_SCHEMA_VERSION):
        mismatched.append(f"observation_schema: run {previous['observation_schema']!r}")
    if mismatched:
        raise SystemExit("cannot resume -- the code no longer matches the run: " + "; ".join(mismatched))
    if "switches" not in previous:
        print("[RESUME] this run predates recorded switches; check them by hand: "
              f"{_formulation_switches()}", flush=True)
    prefix = f"{args.algo}_"
    steps = sorted(int(p.name[len(prefix):-len("_steps.zip")])
                   for p in run_dir.glob(f"{prefix}*_steps.zip")
                   if p.name[len(prefix):-len("_steps.zip")].isdigit())
    if not steps:
        raise SystemExit(f"no {prefix}*_steps.zip checkpoint in {run_dir}")
    resume_steps = steps[-1]
    resume_ckpt = run_dir / f"{prefix}{resume_steps}_steps.zip"
    resume_vecnorm = run_dir / f"{prefix}vecnormalize_{resume_steps}_steps.pkl"
    if args.extend_to:
        if int(args.extend_to) <= int(args.timesteps):
            raise SystemExit(f"--extend-to {args.extend_to:,} must exceed the run's budget "
                             f"{args.timesteps:,}")
        print(f"[EXTEND] budget {args.timesteps:,} -> {int(args.extend_to):,} steps", flush=True)
        # The stage schedule is fractions of a budget.  It stays on the run's
        # original budget (before any earlier extension), so the final stage
        # holds however far the run is extended; on the new budget, a resume
        # point short of the last stage start would fall back a stage.
        if not getattr(args, "curriculum_budget", None):
            earlier = [int(r["extended_from"]) for r in previous.get("resumes", [])
                       if r.get("extended_from")]
            args.curriculum_budget = min(earlier + [int(args.timesteps)])
        args.timesteps = int(args.extend_to)
    print(f"[RESUME] {run_dir.name} from {resume_steps:,} of {args.timesteps:,} steps", flush=True)
elif args.extend_to:
    raise SystemExit("--extend-to needs --resume")
else:
    run_dir = args.runs_dir / (f"{args.algo}_formulation_seed{args.seed}"
                               + (f"_{args.tag}" if args.tag else "")
                               + ("_smoke" if args.smoke else ""))
if not hasattr(args, "curriculum_budget"):
    args.curriculum_budget = None
```

**Resume.** The run's own `config.json` decides the learner, seed, budget and evaluation settings; the
command line cannot change them. The recorded formulation switches and observation schema must match the
code. The latest checkpoint and its normalisation statistics are found. With `--extend-to` the budget is
raised and the **curriculum budget stays at the original budget** (the smallest earlier budget if the
run was extended before), so the stage boundaries do not move. Placed on the new budget, the same step
count would be a smaller fraction, and a resume point could fall back to an earlier stage.

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 798-837</sub>

```python
if args.train_to and args.smoke:
    print("[TRAIN-TO] ignored in a smoke run", flush=True)
elif args.train_to and not args.resume:
    # After the frozen config has set its budget: train to this many steps in one go,
    # with the stage boundaries kept on that budget (past it the final stage holds;
    # short of it the run stops partway through the curriculum).
    if int(args.train_to) != int(args.timesteps):
        args.curriculum_budget = int(args.timesteps)
        args.timesteps = int(args.train_to)
        print(f"[TRAIN-TO] {args.timesteps:,} steps in one run; stages on the "
              f"{args.curriculum_budget:,}-step schedule, "
              + ("the final stage holding past it" if args.timesteps > args.curriculum_budget
                 else "stopping before the schedule ends"), flush=True)
elif args.train_to:
    print("[TRAIN-TO] ignored on a resume: the run's config.json decides its budget", flush=True)
if args.replay_buffer != "auto" and not (args.resume and args.algo in OFF_POLICY):
    raise SystemExit("--replay-buffer applies to resuming an off-policy run (SAC, TQC, TD3)")
extra = args.extra_evals
args.extra_evals = sorted({int(x) for x in (extra.split(",") if isinstance(extra, str) else (extra or []))
                           if str(x).strip()})
if args.eval_safety_override:
    # Reporting only, after the frozen config and any resume have set it: the
    # best checkpoint is chosen on the safety-off pass whatever this says.
    args.eval_supervisor = args.eval_safety_override
    print(f"[EVAL] development evaluations with the safety layer: {args.eval_supervisor}", flush=True)
if args.algo in ("ppo", "recurrent_ppo"):
    hyperparameters = dict(PPO_HYPERPARAMS)
elif args.algo == "td3":
    hyperparameters = dict(TD3_HYPERPARAMS,
                           gradient_steps=int(args.gradient_steps or args.num_envs))
    if args.smoke:
        hyperparameters.update(learning_starts=256, buffer_size=20_000)
else:
    hyperparameters = dict(SAC_HYPERPARAMS,
                           gradient_steps=int(args.gradient_steps or args.num_envs))
    if args.smoke:
        hyperparameters.update(learning_starts=256, buffer_size=20_000)
    if args.algo == "tqc":
        hyperparameters.update(TQC_HYPERPARAMS)
run_dir.mkdir(parents=True, exist_ok=True)
```

**Train straight through.** `--train-to` on a new frozen run sets the budget to that many steps and
the curriculum budget to the frozen budget: the same curriculum timing as a run stopped and extended,
without the stop. The extra evaluation points are parsed; the reporting override replaces the
validation mode. The hyperparameters are chosen by learner (smaller buffers for a smoke run).

### 4.14 `main()`: the run record

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 839-890</sub>

```python
config = {
    "algorithm": ALGORITHMS[args.algo].__name__, "seed": args.seed, "timesteps": args.timesteps,
    "algo": args.algo, "num_envs": args.num_envs, "hyperparameters": hyperparameters,
    "torch_threads": args.torch_threads, "fixed_stage": args.fixed_stage,
    "train_supervisor": args.train_supervisor, "eval_supervisor": args.eval_supervisor,
    "eval_supervisor_override": args.eval_safety_override,
    "low_speed_start_frac": args.low_speed_start_frac,
    "eval_freq": args.eval_freq, "eval_per_class": args.eval_per_class,
    "curriculum_budget": args.curriculum_budget, "extra_evals": args.extra_evals,
    "r2_slowdown_test": cfg.R2_SLOWDOWN_TEST,
    # F86: the formulation switches, so a resume can refuse changed code.
    "switches": _formulation_switches(),
    "platform": _platform(),
    "baseline_config": (None if baseline is None else
                        {"id": baseline["id"], "path": str(args.config),
                         "formulation_digest": baseline["formulation_digest"]}),
    # A25: 70-value schema with the encounter-context branch.  A checkpoint
    # from an earlier schema cannot be resumed; the run records its own.
    "observation_schema": cfg.OBSERVATION_SCHEMA_VERSION,
    "observation_dim": int(sum(int(np.prod(space.shape))
                               for space in observation_space().spaces.values())),
    "init_model": str(args.init_model) if args.init_model else None,
    "handback_starts": (None if args.start_pool is None else
                        {"pool": str(args.start_pool), "share": args.start_share,
                         "min_stage": args.start_min_stage, "jitter": args.start_jitter == "on"}),
    "policy": {"features_extractor": "ASVFeaturesExtractor", "net_arch": {"pi": [256, 256], "vf": [256, 256]},
               "activation": "ReLU"},
    "reward_normalisation": "VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10)",
    "scenario_schedule": STAGE_SCHEDULE, "propulsion_stage": PROPULSION_STAGE,
    "rpm_stage_params": curriculum.stage_params(PROPULSION_STAGE),
    "constants": {"UPDATE_RATE": cfg.UPDATE_RATE, "CRUISE_RPM": cfg.CRUISE_RPM, "U_NOM": cfg.U_NOM,
                  "MAX_EPISODE_STEPS": cfg.MAX_EPISODE_STEPS,
                  "VESSEL_RANDOMISATION_SCALE": cfg.VESSEL_RANDOMISATION_SCALE,
                  "BOUNDARY_POSE_NOISE_XY": cfg.BOUNDARY_POSE_NOISE_XY,
                  "BOUNDARY_POSE_NOISE_HEADING_DEG": cfg.BOUNDARY_POSE_NOISE_HEADING_DEG,
                  "EGO_SPEED_NOISE": cfg.EGO_SPEED_NOISE, "ESTOP_TRIGGER": cfg.ESTOP_TRIGGER,
                  "R_ESTOP": cfg.R_ESTOP, "RUDDER_COMMAND_LIMIT": cfg.RUDDER_COMMAND_LIMIT,
                  "MOTION_CLASSIFIER": cfg.MOTION_CLASSIFIER,
                  "PF_OVERSPEED_TOL": cfg.PF_OVERSPEED_TOL,
                  "PF_OVERSPEED_SPAN": cfg.PF_OVERSPEED_SPAN},
}
if previous is not None:
    config = dict(previous)
    config.setdefault("resumes", []).append(
        {"from_steps": resume_steps, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
         "replay_buffer": "pending"})
    if args.extend_to:
        config["resumes"][-1]["extended_from"] = previous.get("timesteps")
        config["timesteps"] = args.timesteps
        config["curriculum_budget"] = args.curriculum_budget
with open(run_dir / "config.json", "w") as fh:
    json.dump(config, fh, indent=1, default=str)
```

`config.json` records everything needed to reproduce or check the run: learner, seed, budget,
hyperparameters, safety-layer settings, the formulation switches, platform and commit, the frozen
config's identity and digest, the observation schema and size, the network (feature extractor, two
hidden layers of 256 ReLU units for actor and critic), the reward normalisation, the schedule and
selected constants. On a resume the existing record is kept and a resume entry is appended (and the new
budget, if extended).

### 4.15 `main()`: workers and normalisation

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 892-918</sub>

```python
base_seed = 100_000 * (args.seed + 1)
vec = SubprocVecEnv([make_env(i, base_seed, stage_at(0.0), cfg.VESSEL_RANDOMISATION_SCALE,
                              1 if args.torch_threads else 0,
                              supervisor=args.train_supervisor == "on",
                              low_speed_start_frac=args.low_speed_start_frac,
                              r2_slowdown_test=args.r2_slowdown_test,
                              overlay=__import__("baseline_config").overlay_module(baseline) if baseline else False)
                     for i in range(args.num_envs)])
if args.start_pool is not None:
    for i in range(args.num_envs):
        vec.env_method("set_start_pool", str(args.start_pool), args.start_share, args.start_min_stage,
                       args.start_jitter == "on", seed=base_seed + 7_000 + i, indices=[i])
    print(f"[HANDBACK] {args.start_share:.0%} of episodes from stage {args.start_min_stage} start "
          f"from {args.start_pool}", flush=True)
# SB3 appends ".monitor.csv" unless the name already ends that way.
monitor = "monitor.csv" if resume_steps is None else f"resume_{resume_steps}.monitor.csv"
vec = RetryingVecMonitor(vec, filename=str(run_dir / monitor),
                 info_keywords=("reached_goal", "collided", "scenario_class"))
if resume_vecnorm is not None:
    vec = VecNormalize.load(str(resume_vecnorm), vec)
    vec.training, vec.norm_reward = True, True
elif args.init_vecnormalize:
    vec = VecNormalize.load(str(args.init_vecnormalize), vec)
    vec.training, vec.norm_reward = True, True
else:
    vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=10.0,
                       gamma=hyperparameters["gamma"])
```

The workers' seeds start at $100{,}000\,(\text{seed}+1)$, so seeds never share episodes. Each worker is a
separate process (`SubprocVecEnv`). The hand-back start pool, when used, is set per worker with its own seed.
The episode monitor writes `monitor.csv` (or `resume_<steps>.monitor.csv` on a resume).

`VecNormalize` scales **rewards only** (observations are already normalised by design). It divides
each reward by the running standard deviation of the discounted return and clips the result to ±10.
With returns of order $-300$ to $+100$, this keeps the critic's targets at a scale the network learns
well. The statistics are saved with each checkpoint and restored on a resume, so the scaling continues
where it stopped.

### 4.16 `main()`: the model

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 920-989</sub>

```python
if args.algo != "ppo" and args.init_model:
    raise SystemExit("--init-model is PPO-only (Tier 2)")
if resume_ckpt is not None:
    model = ALGORITHMS[args.algo].load(str(resume_ckpt), env=vec, device="cpu",
                                       tensorboard_log=str(args.runs_dir / "tensorboard"))
    if args.algo in OFF_POLICY:
        if args.replay_buffer == "none":
            found = []
        elif args.replay_buffer != "auto":
            found = [Path(args.replay_buffer)]
            if not found[0].exists():
                raise SystemExit(f"replay buffer not found: {found[0]}")
        else:
            found = [b for b in (replay_buffer_path(run_dir, args.algo, resume_steps),
                                 run_dir / f"{args.algo}_replay_buffer_{resume_steps}_steps.pkl")
                     if b.exists()]
        if found:
            model.load_replay_buffer(str(found[0]))
            status = f"restored ({found[0]})"
        else:
            # No buffer for this checkpoint (or none wanted): refill before updating
            # again, rather than training on a nearly empty buffer.
            model.learning_starts = model.num_timesteps + int(hyperparameters["learning_starts"])
            status = (("not loaded (--replay-buffer none)" if args.replay_buffer == "none" else "missing")
                      + f" -- refilled {int(hyperparameters['learning_starts']):,} steps before updating")
        print(f"[RESUME] replay buffer {status}", flush=True)
    else:
        status = "n/a"
    config["resumes"][-1]["replay_buffer"] = status
    with open(run_dir / "config.json", "w") as fh:
        json.dump(config, fh, indent=1, default=str)
elif args.algo in OFF_POLICY:
    extra = {}
    if args.algo == "td3":
        extra["action_noise"] = NormalActionNoise(
            mean=np.zeros(2), sigma=TD3_ACTION_NOISE_SIGMA * np.ones(2))
    policy_kwargs = dict(features_extractor_class=ASVFeaturesExtractor,
                         net_arch=dict(pi=[256, 256], qf=[256, 256]),
                         activation_fn=nn.ReLU)
    if args.algo == "tqc":
        policy_kwargs.update(TQC_POLICY)
    model = ALGORITHMS[args.algo](
        "MultiInputPolicy", vec, verbose=1, seed=args.seed, device="cpu",
        tensorboard_log=str(args.runs_dir / "tensorboard"),
        policy_kwargs=policy_kwargs, **hyperparameters, **extra)
elif args.algo == "recurrent_ppo":
    model = RecurrentPPO(
        "MultiInputLstmPolicy", vec, verbose=1, seed=args.seed, device="cpu",
        tensorboard_log=str(args.runs_dir / "tensorboard"),
        policy_kwargs=dict(features_extractor_class=ASVFeaturesExtractor,
                           net_arch=dict(pi=[256, 256], vf=[256, 256]),
                           activation_fn=nn.ReLU, **RECURRENT_PPO_POLICY),
        **hyperparameters)
elif args.init_model:
    # Tier 2: continue a trained policy on the current code.  The saved
    # hyperparameters are replaced by today's, so a fine-tune and a fresh
    # run differ only in their starting weights.
    model = PPO.load(str(args.init_model), env=vec, device="cpu", seed=args.seed,
                     tensorboard_log=str(args.runs_dir / "tensorboard"),
                     custom_objects={k: v for k, v in PPO_HYPERPARAMS.items()
                                     if k in ("learning_rate", "gamma", "gae_lambda",
                                              "ent_coef", "vf_coef", "max_grad_norm",
                                              "target_kl", "n_epochs", "batch_size")})
else:
    model = PPO("MultiInputPolicy", vec, verbose=1, seed=args.seed, device="cpu",
                tensorboard_log=str(args.runs_dir / "tensorboard"),
                policy_kwargs=dict(features_extractor_class=ASVFeaturesExtractor,
                                   net_arch=dict(pi=[256, 256], vf=[256, 256]),
                                   activation_fn=nn.ReLU),
                **PPO_HYPERPARAMS)
```

- **Resume**: the checkpoint is loaded. For an off-policy learner the replay buffer is restored
  (automatically from the saved one, from a given file, or not at all). Without a buffer, learning
  pauses for the usual 10,000 steps while the buffer refills, instead of training on a nearly empty
  buffer. The outcome is recorded in the resume entry.
- **New off-policy run** (SAC, TQC, TD3): `MultiInputPolicy` with the project's feature extractor
  (`ASVFeaturesExtractor`) and 256×256 ReLU layers for the actor and each critic.
- **RecurrentPPO**: the LSTM policy with the same extractor and layers.
- **PPO**: a fine-tune from a saved model (`--init-model`, with today's hyperparameters) or a fresh
  policy.

All run on the CPU: the networks are small and the time goes into the simulation.

### 4.17 `main()`: training and clean-up

<sub>`static_dynamic_obstacles/src/train_formulation.py`, lines 991-1037</sub>

```python
eval_cb = _eval_callback(args, run_dir, resume_steps, baseline)
eval_cb.extra_evals = [t for t in args.extra_evals if resume_steps is None or t > resume_steps]
callbacks = CallbackList([
    ScenarioStageCallback(args.curriculum_budget or args.timesteps, str(run_dir / "curriculum.json"),
                          resume=resume_steps is not None),
    CheckpointCallback(save_freq=max(args.checkpoint_every // args.num_envs, 1), save_path=str(run_dir),
                       name_prefix=args.algo, save_vecnormalize=True),
    # Off-policy: the replay buffer at the same checkpoints, outside the
    # repository, so a resume continues on the same data.
    *([ReplayBufferCheckpoint(run_dir, args.algo, max(args.checkpoint_every // args.num_envs, 1))]
      if args.algo in OFF_POLICY else []),
    eval_cb,
])

started = time.time()
# A resume continues the step count (the curriculum and checkpoints read it)
# and trains only the remainder of the original budget.
model.learn(total_timesteps=(args.timesteps if resume_steps is None
                             else args.timesteps - resume_steps),
            reset_num_timesteps=resume_steps is None, callback=callbacks,
            tb_log_name=run_dir.name, progress_bar=False)
model.save(run_dir / "final_model.zip")
vec.save(str(run_dir / "final_vecnormalize.pkl"))
vec.close()
if args.algo in OFF_POLICY:
    folder = REPLAY_BUFFER_DIR / run_dir.name
    keep = set()
    if KEEP_BEST_BUFFER:
        keep.add(best_replay_buffer_path(run_dir, args.algo))
    if KEEP_FINAL_BUFFER:
        steps = sorted(folder.glob(f"{args.algo}_replay_buffer_*_steps.pkl"),
                       key=lambda p: p.stat().st_mtime) if folder.exists() else []
        if steps:
            keep.add(steps[-1])
            print(f"[BUFFER] kept {steps[-1].name} so training can be continued", flush=True)
    for f in folder.glob("*.pkl") if folder.exists() else ():
        if f in keep:
            continue
        _retry(lambda f=f: f.unlink(missing_ok=True))
    try:                             # the empty folder: best effort (OneDrive may
        folder.rmdir()               # hold it while it syncs the deletion)
    except OSError:
        pass
config["wall_clock_s"] = time.time() - started
with open(run_dir / "config.json", "w") as fh:
    json.dump(config, fh, indent=1, default=str)
print(f"done in {config['wall_clock_s'] / 3600:.2f} h -> {run_dir}")
```

The callbacks are the curriculum, the model checkpoints (with the normalisation statistics), the
replay-buffer checkpoints and the validation. `learn` continues the step count on a resume
(`reset_num_timesteps=False`), so the curriculum and the checkpoint names follow the total count,
and trains only the remaining steps. At the end the final model and statistics are saved, the replay
buffers other than the kept final one are deleted, and the wall-clock time is recorded.

---

## 5. `formulation_v3.py`: the baseline-v3 overlay

The deployed formulation. An **overlay** changes the curriculum and the validation set of the frozen
baseline-v2 without editing `constants.py`, so baseline-v2's digest and runs stay valid. `apply(cfg)`
installs it in a process; the learner and every worker do so.

**Why the overlay exists.** Baseline-v2 policies failed when an encounter happened beside static
panels. In v2, every stage keeps ±0.4 $T_0$ of own-ship travel around the predicted closest point of
approach clear of panels (the CPA guard, $T_0$ the time for the own ship to travel its reference
distance), so training never showed an encounter beside a panel. A fine-tune of a 2 M-step v2 policy
improved this only slowly. Baseline-v3 adds the combination to the curriculum at the point where the
policy has learned both halves (passing panels, and handling encounters).

<sub>`static_dynamic_obstacles/src/formulation_v3.py`, lines 59-87</sub>

```python
ID = "baseline-v3"
REVISION = "3.1"                        # 3.1: near-deployment layouts (training and dev)

TIMESTEPS = 2_500_000
STAGE_FRACTIONS = ((0.000, 1), (0.064, 2), (0.144, 3), (0.256, 4), (0.400, 5), (0.600, 6), (0.800, 7))

CLUTTER_WEIGHTS_5 = {0: 0.10, 1: 0.20, 2: 0.30, 3: 0.40}
CLUTTER_WEIGHTS_67 = {1: 0.20, 2: 0.30, 3: 0.50}
FIELD_WEIGHTS = {"NT": 0.20, "HO": 0.20, "CRP": 0.15, "CRS": 0.15, "OT": 0.15, "BO": 0.15}
NEAR_SHARE = 0.30                       # of field layouts: near a deployment layout

STAGE_OVERRIDES: Dict[int, dict] = {
    5: {"clutter": (0, 3), "clutter_weights": CLUTTER_WEIGHTS_5},
    6: {"clutter": (1, 3), "clutter_weights": CLUTTER_WEIGHTS_67, "cpa_guard": 0.20,
        "field_share": 0.25, "field_weights": FIELD_WEIGHTS, "field_varying_share": 0.0,
        "field_near_share": NEAR_SHARE, "st_feasibility": True},
    7: {"clutter": (1, 3), "clutter_weights": CLUTTER_WEIGHTS_67, "cpa_guard": 0.0,
        "field_share": 0.45, "field_weights": FIELD_WEIGHTS, "field_varying_share": 0.30,
        "field_near_share": NEAR_SHARE, "st_feasibility": True},
}
FIELD_PREFETCH = 6
ST_MAX_REDRAWS = 30

# Development set (v3 field part).
DEV_SEED_BASE = 360_000
DEV_NO_TARGET = 20
DEV_PER_ENCOUNTER_CV = 20
DEV_PER_ENCOUNTER_VS = 6
DEV_NEAR_PER_TEN = 3                    # of each dev block, items i with i % 10 < 3
```

| Stage | From | Change from v2 |
| --- | --- | --- |
| 1–4 | 0 / 0.16 / 0.36 / 0.64 M | none |
| 5 | 1.00 M | more three-panel episodes (0/1/2/3 panels at 0.10/0.20/0.30/0.40) |
| 6 | 1.50 M | CPA guard halved (0.4 → 0.2 $T_0$); **25 %** coupled layouts, constant-velocity targets; elsewhere 1–3 panels weighted to 3 |
| 7 | 2.00 M | CPA guard **off**; **45 %** coupled layouts, **30 %** of their targets change speed once |

- `FIELD_WEIGHTS`: the encounter mix of coupled layouts (no target 20 %, head-on 20 %, crossing from
  port and from starboard, overtaking and being overtaken 15 % each).
- `NEAR_SHARE`: 30 % of coupled layouts are drawn near one of the three published field layouts
  (section 6.3), never equal to one.
- `st_feasibility`: from stage 6, every episode with a target must pass the space-time check
  (`feasibility_st.py`, `rl_policy_world.md`): some trajectory at the own ship's top speed, waiting
  allowed, reaches the goal before the time limit while staying clear of every panel and of the target
  at every instant. Failing draws are redrawn (up to `ST_MAX_REDRAWS`), so no training episode is
  impossible.
- `FIELD_PREFETCH`: coupled scenarios are slower to draw; each worker prepares 6 ahead.
- The budget is 2.5 M (v2: 2 M), so stages 1–5 keep v2's absolute step counts and stages 6 and 7 get
  0.5 M each.
- The validation constants define the coupled half of the validation set (below).

<sub>`static_dynamic_obstacles/src/formulation_v3.py`, lines 90-97</sub>

```python
def stages(cfg) -> Dict[int, dict]:
    """v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built
    on v2's stage 5)."""
    out = copy.deepcopy(cfg.CURRICULUM_STAGES)
    base5 = copy.deepcopy(out[5])
    for k, extra in STAGE_OVERRIDES.items():
        out[k] = {**(copy.deepcopy(out.get(k, base5))), **copy.deepcopy(extra)}
    return out
```

Copies v2's stages, then merges the overrides: stage 5 is edited, and stages 6 and 7 are built on v2's
stage 5 plus their overrides.

<sub>`static_dynamic_obstacles/src/formulation_v3.py`, lines 100-108</sub>

```python
def apply(cfg) -> None:
    """Install the overlay in this process's `constants` module (idempotent)."""
    if getattr(cfg, "FORMULATION_OVERLAY", None) == ID:
        return
    cfg.CURRICULUM_STAGES = stages(cfg)
    cfg.CURRICULUM_STAGE_FRACTIONS = STAGE_FRACTIONS
    cfg.FIELD_PREFETCH = FIELD_PREFETCH             # read by env.set_scenario_stage
    cfg.ST_MAX_REDRAWS = ST_MAX_REDRAWS             # read by env._load_generated
    cfg.FORMULATION_OVERLAY = ID
```

Installs the stages and the schedule in this process's `constants` module. It is idempotent: a second
call does nothing.

<sub>`static_dynamic_obstacles/src/formulation_v3.py`, lines 111-123</sub>

```python
def snapshot() -> dict:
    """What the frozen config records for the overlay (digest-bearing)."""
    import field_training as ft
    return {"id": ID, "revision": REVISION, "timesteps": TIMESTEPS,
            "stage_fractions": [list(x) for x in STAGE_FRACTIONS],
            "stage_overrides": {str(k): {kk: (list(v) if isinstance(v, tuple) else v)
                                         for kk, v in d.items()} for k, d in STAGE_OVERRIDES.items()},
            "field_prefetch": FIELD_PREFETCH, "st_max_redraws": ST_MAX_REDRAWS,
            "dev": {"seed_base": DEV_SEED_BASE, "no_target": DEV_NO_TARGET,
                    "per_encounter_cv": DEV_PER_ENCOUNTER_CV, "per_encounter_vs": DEV_PER_ENCOUNTER_VS,
                    "near_per_ten": DEV_NEAR_PER_TEN},
            "near_layouts": {"panel_shift_m": list(ft.NEAR_PANEL_SHIFT_M), "end_shift_m": ft.NEAR_END_SHIFT_M,
                             "distance_m": list(ft.NEAR_DISTANCE_M)}}
```

The overlay's parameters as recorded in the frozen config. They enter the formulation digest, so a
changed overlay is detected by `baseline_config.check`.

<sub>`static_dynamic_obstacles/src/formulation_v3.py`, lines 126-144</sub>

```python
def field_development_set() -> List:
    """The v3 field development set (150 episodes; see the module docstring)."""
    import numpy as np
    import field_training as ft
    import scenario as scn
    out = []
    plan = [("NT", DEV_NO_TARGET, False)]
    for code in ft.ENCOUNTER_CODES:
        plan += [(code, DEV_PER_ENCOUNTER_CV, False), (code, DEV_PER_ENCOUNTER_VS, True)]
    for b, (code, n, vary) in enumerate(plan):
        for i in range(n):
            base = DEV_SEED_BASE + b * 1_000 + i * 20
            built = ft.sample(np.random.default_rng(base), namespace="dev_v3", encounter=code, varying=vary,
                              generator=scn.ScenarioGenerator(stage=5, seed_namespace="development"),
                              seed_fn=lambda k, base=base: base + 200_000 + k, solvable_only=True,
                              near=(i % 10) < DEV_NEAR_PER_TEN)
            built.case_id = f"DV3-{code}-{'VS' if vary else 'CV'}-{i + 1:02d}"
            out.append(built)
    return out
```

The **coupled half of the validation set**, 150 episodes: 20 without a target, and for each of the five
encounters 20 with a constant-velocity target and 6 with a varying-speed one. Block $b$, item $i$ uses
seed $360{,}000 + 1{,}000\,b + 20\,i$, a range no other set uses; items with $i \bmod 10 < 3$ (45 in all)
are near-field-layout draws. Every episode passes the space-time check. Case identifiers have the form
`DV3-<encounter>-<CV|VS>-<nn>`.

---

## 6. `field_training.py`: the coupled scenario family

The module builds coupled scenarios: a straight leg across the basin, three 1 m panels in one of the
arrangements of the published field experiments, and an encounter generated with the panels in place.
They supply the experience the decoupled curriculum lacked: in the published field layouts, 90 % of
encounters happen within 3 m of a panel.

### 6.1 Parameters

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 52-79</sub>

```python
REVISION = "1.0"

# Layout family.
LEG_X_RANGE = (2.0, 8.0)                 # the deployment legs' span (x = 2 ... 8)
MAX_SLANT_DEG = 14.1                     # the deployment legs' slant
PANEL_FRACTION = (0.28, 0.85)            # along the leg (y about 7.6 ... 19)
PANEL_WALL_M = 0.9                       # panel centre to wall (0.4 m of water beside a 1 m panel)
PANEL_GAP_M = 0.4                        # between panels (edge to edge)
GATE_HALF_GAP = (1.3, 2.7)               # gate: each panel this far either side of the leg
SIDE_OFFSET = (1.2, 3.2)                 # a side panel's lateral offset
ONPATH_OFFSET = 0.5                      # an on-path panel's largest offset
MOTIFS = {"gate+onpath": 0.4, "slalom": 0.3, "side+onpath": 0.3}
EXCLUDE_M = 0.75                         # near-duplicate of a deployment layout
NEAR_PANEL_SHIFT_M = (0.4, 1.5)          # near draw: every panel moves this far
NEAR_END_SHIFT_M = 0.75                  # near draw: each leg end moves up to this (along x)
NEAR_DISTANCE_M = (1.0, 2.0)             # near draw: its distance from the deployment layout

# Encounters.
P_NO_TARGET = 0.20
ENCOUNTER_CODES = ("HO", "CRP", "CRS", "OT", "BO")
P_VARYING_SPEED = 0.25
OWN_START_PANEL_CLEAR_M = 1.3            # own-ship spawn to any panel centre
MAX_DRAWS = 40                           # target draws per layout before settling for no target

# Validation (fixed; seeds 350,000+, a gap no namespace uses).
VALIDATION_SEED_BASE = 350_000
VALIDATION_NO_TARGET = 30
VALIDATION_PER_ENCOUNTER = 25
```

| Parameter | Meaning |
| --- | --- |
| `LEG_X_RANGE`, `MAX_SLANT_DEG` | the leg runs from $y = 2$ to $y = 22$ m with both ends at $x \in [2, 8]$ m, slanted at most 14.1° |
| `PANEL_FRACTION` | panels sit between 28 % and 85 % of the way along the leg |
| `PANEL_WALL_M`, `PANEL_GAP_M` | each panel centre at least 0.9 m from a wall; panels at least 0.4 m apart edge to edge |
| `GATE_HALF_GAP`, `SIDE_OFFSET`, `ONPATH_OFFSET` | the lateral offsets of gate panels, side panels and the on-path panel |
| `MOTIFS` | the arrangements and their shares (section 6.2) |
| `EXCLUDE_M` | a draw within 0.75 m of a published layout is rejected, so the tested layouts stay unseen |
| `NEAR_*` | the near-layout draw (section 6.3) |
| `P_NO_TARGET`, `ENCOUNTER_CODES`, `P_VARYING_SPEED` | the encounter mix: 20 % no target, then head-on (HO), crossing from port (CRP) or starboard (CRS), overtaking (OT), being overtaken (BO); 25 % of targets change speed once |
| `OWN_START_PANEL_CLEAR_M` | the own ship starts at least 1.3 m from every panel centre |
| `MAX_DRAWS` | target draws tried per layout before a new layout is drawn |
| `VALIDATION_*` | the module's own fixed set (section 6.6) |

### 6.2 Layouts

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 142-170</sub>

```python
def sample_layout(rng, straight: bool = False) -> Optional[dict]:
    """One Paper 2-style layout, or None if this draw failed a check.  `straight`
    (test set v3, 2026-10-03) puts the goal straight ahead of the start -- a
    boustrophedon survey lane; the default draw and its random stream are unchanged."""
    xs = float(rng.uniform(*LEG_X_RANGE))
    max_dx = 20.0 * math.tan(math.radians(MAX_SLANT_DEG))
    xg = xs if straight else float(np.clip(xs + rng.uniform(-max_dx, max_dx), *LEG_X_RANGE))
    start, goal = (xs, float(cfg.BASIN_START_Y)), (xg, float(cfg.BASIN_GOAL_Y))
    t = _unit(start, goal)
    n = np.array([t[1], -t[0]])                          # starboard of the leg
    length = float(np.hypot(xg - xs, goal[1] - start[1]))
    point = lambda f, off: np.asarray(start) + f * length * t + off * n
    motif = rng.choice(list(MOTIFS), p=np.array(list(MOTIFS.values())) / sum(MOTIFS.values()))
    f = np.sort(rng.uniform(*PANEL_FRACTION, size=2))
    if motif == "gate+onpath":
        g = float(rng.uniform(*GATE_HALF_GAP))
        centres = [point(f[0], -g), point(f[0] + rng.uniform(-0.02, 0.02), g),
                   point(f[1], rng.uniform(-ONPATH_OFFSET, ONPATH_OFFSET))]
    elif motif == "slalom":
        fs = np.sort(rng.uniform(*PANEL_FRACTION, size=3))
        side = rng.choice([-1.0, 1.0])
        centres = [point(fs[k], side * (-1) ** k * rng.uniform(0.3, SIDE_OFFSET[1])) for k in range(3)]
    else:                                                # side panels flanking, one on the path
        fs = np.sort(rng.uniform(*PANEL_FRACTION, size=3))
        order = rng.permutation(3)
        centres = [point(fs[order[0]], rng.uniform(-ONPATH_OFFSET, ONPATH_OFFSET)),
                   point(fs[order[1]], -rng.uniform(*SIDE_OFFSET)),
                   point(fs[order[2]], rng.uniform(*SIDE_OFFSET))]
    return _checked(start, goal, [tuple(map(float, c)) for c in centres], motif)
```

1. Draw the start $x_s$ in the leg range and the goal $x_g$ within the slant limit (or equal to $x_s$ for
   a straight survey lane). The unit vector along the leg is $\hat t$ and the starboard normal is
   $\hat n = (t_y, -t_x)$; a point is placed at fraction $f$ along the leg and lateral offset $o$:
   $p = p_s + f\,L\,\hat t + o\,\hat n$.
2. Draw a motif:
   - **gate + on-path** (40 %): two panels either side of the leg at the same fraction, and one panel
     on or near the leg further along;
   - **slalom** (30 %): three panels alternating sides;
   - **side + on-path** (30 %): one panel on the leg and one either side, in random order.
3. Check the layout (`_checked`).

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 123-139</sub>

```python
def _checked(start, goal, centres, motif) -> Optional[dict]:
    """Walls, panel gaps, not a near-duplicate, an A* route: the layout, or None."""
    for c in centres:
        if not (PANEL_WALL_M <= c[0] <= cfg.MAP_WIDTH - PANEL_WALL_M
                and PANEL_WALL_M + 3.0 <= c[1] <= cfg.MAP_HEIGHT - PANEL_WALL_M - 2.0):
            return None
    for i in range(3):
        for j in range(i + 1, 3):
            if max(abs(centres[i][0] - centres[j][0]), abs(centres[i][1] - centres[j][1])) < p2.PANEL_SIZE_M + PANEL_GAP_M:
                return None
    if _near_deployment_layout(start, goal, centres):
        return None
    h = 0.5 * p2.PANEL_SIZE_M
    panels = [[(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)] for x, y in centres]
    if not feas.layout_feasible(start, goal, nav_polygon((cfg.MAP_WIDTH, cfg.MAP_HEIGHT)), panels):
        return None
    return {"start": start, "goal": goal, "centres": centres, "panels": panels, "motif": str(motif)}
```

Rejects a layout when a panel is too close to a wall (with extra room at the start and goal ends), two
panels overlap or are closer than the gap, it nearly duplicates a published layout, or no A* route
leads from start to goal around the panels (`feasibility.layout_feasible`). Otherwise returns the
layout with the panels as square polygons.

### 6.3 Near-layout draws

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 87-91</sub>

```python
def layout_distance(start, goal, centres, lay) -> float:
    """How far a layout is from deployment layout `lay`: the largest leg-end
    offset or panel mismatch (each deployment panel to the nearest panel)."""
    ends = max(np.hypot(*np.subtract(start, lay["start"])), np.hypot(*np.subtract(goal, lay["goal"])))
    return float(max(ends, max(min(np.hypot(*np.subtract(c, q)) for q in centres) for c in lay["panels"])))
```

The distance between a layout and a published layout: the larger of the leg-end offsets and of the
panel mismatches (each published panel to the nearest drawn panel).

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 94-101</sub>

```python
def _near_deployment_layout(start, goal, panels) -> bool:
    for lay in p2.LAYOUTS.values():
        if (np.hypot(*(np.subtract(start, lay["start"]))) > EXCLUDE_M
                or np.hypot(*(np.subtract(goal, lay["goal"]))) > EXCLUDE_M):
            continue
        if all(min(np.hypot(*(np.subtract(c, q))) for q in panels) <= EXCLUDE_M for c in lay["panels"]):
            return True
    return False
```

True when both leg ends and all three panels lie within `EXCLUDE_M` of one published layout: a
near-duplicate.

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 104-120</sub>

```python
def sample_near_layout(rng) -> Optional[dict]:
    """One layout close to a deployment layout (see the module docstring), or
    None if this draw failed a check."""
    key = str(rng.choice(sorted(p2.LAYOUTS)))
    lay = p2.LAYOUTS[key]
    max_dx = 20.0 * math.tan(math.radians(MAX_SLANT_DEG))
    xs = float(np.clip(lay["start"][0] + rng.uniform(-NEAR_END_SHIFT_M, NEAR_END_SHIFT_M), *LEG_X_RANGE))
    xg = float(np.clip(lay["goal"][0] + rng.uniform(-NEAR_END_SHIFT_M, NEAR_END_SHIFT_M), *LEG_X_RANGE))
    xg = float(np.clip(xg, xs - max_dx, xs + max_dx))
    start, goal = (xs, float(cfg.BASIN_START_Y)), (xg, float(cfg.BASIN_GOAL_Y))
    centres = []
    for c in lay["panels"]:
        r, a = rng.uniform(*NEAR_PANEL_SHIFT_M), rng.uniform(0.0, 2.0 * math.pi)
        centres.append((float(c[0] + r * math.cos(a)), float(c[1] + r * math.sin(a))))
    if not NEAR_DISTANCE_M[0] <= layout_distance(start, goal, centres, lay) <= NEAR_DISTANCE_M[1]:
        return None
    return _checked(start, goal, centres, f"near-{key}")
```

Random coupled layouts rarely fall close to a published layout (0.4 % within 1.5 m). A near draw takes a
published layout, moves each leg end up to 0.75 m along $x$ and each panel 0.4–1.5 m in a random
direction, and keeps the result only if its distance from the original is 1.0–2.0 m: similar to the
field layouts, never one of them.

### 6.4 Target checks

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 173-187</sub>

```python
def _straight_clearance(built, panels, horizon_s: float) -> float:
    """Panel clearance of a constant-heading target, stopped at the wall box (fast)."""
    box = p2.stop_box()
    x, y = map(float, built.target_spawn)
    a = math.radians(float(built.target_heading))
    step = 0.5 * float(built.target_speed)
    best = np.inf
    for _ in range(int(horizon_s / 0.5) + 1):
        hull = tgt.hull_polygon(x, y, built.target_heading)
        xs, ys = zip(*hull)
        if min(xs) < box[0] or max(xs) > box[1] or min(ys) < box[2] or max(ys) > box[3]:
            break
        best = min(best, min(p2.polygon_distance(hull, p) for p in panels))
        x, y = x + step * math.sin(a), y + step * math.cos(a)
    return best
```

The smallest distance between a constant-heading target hull and the panels along its track (in 0.5 s
steps), until the hull leaves the wall box where field targets stop.

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 190-193</sub>

```python
def _inside_box(built) -> bool:
    box = p2.stop_box()
    xs, ys = zip(*tgt.hull_polygon(*map(float, built.target_spawn), built.target_heading))
    return box[0] <= min(xs) and max(xs) <= box[1] and box[2] <= min(ys) and max(ys) <= box[3]
```

True when the target hull starts inside the wall box.

### 6.5 `sample()`: one coupled scenario

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 196-272</sub>

```python
def sample(rng, namespace: str = "training", generator: Optional[scn.ScenarioGenerator] = None,
           encounter: Optional[str] = None, varying: Optional[bool] = None,
           seed_fn=None, weights: Optional[Dict[str, float]] = None,
           varying_share: Optional[float] = None, solvable_only: bool = False,
           near_share: float = 0.0, near: Optional[bool] = None,
           straight: bool = False, straight_share: Optional[float] = None) -> scn.Scenario:
    """One field-layout scenario.  `encounter` / `varying` force the draw (the
    validation set); otherwise they are drawn -- from `weights` over "NT" and the
    encounter codes when given (finetune-field-v2's failure weighting), else no
    target at `P_NO_TARGET` and the encounters evenly.  `seed_fn(k)` gives the
    k-th generator seed (default: from `rng` inside `namespace`).  `varying_share`
    overrides `P_VARYING_SPEED`; `solvable_only` (baseline-v3) redraws any target
    scenario the space-time check (`feasibility_st.py`) finds unsolvable.
    `near_share` (baseline-v3) draws that share of layouts near a deployment
    layout; `near` forces it either way (the v3 development set).  With neither,
    the draw -- and its random stream -- is v1/v2's exactly."""
    generator = generator or scn.ScenarioGenerator(stage=5, seed_namespace=namespace)
    lo_ns, hi_ns = cfg.SEED_NAMESPACES[namespace] if namespace in cfg.SEED_NAMESPACES else (0, 99_999)
    seed_fn = seed_fn or (lambda k: int(rng.integers(lo_ns, hi_ns + 1)))
    k = 0
    while True:
        layout = None
        use_near = near if near is not None else (near_share > 0.0 and rng.uniform() < near_share)
        # baseline-v4 revision: `straight_share` gives that share of (non-near) layouts a
        # straight leg; without it the draw and its random stream are unchanged.
        use_straight = straight or (straight_share is not None and not use_near
                                    and rng.uniform() < float(straight_share))
        while layout is None:
            layout = sample_near_layout(rng) if use_near else sample_layout(rng, straight=use_straight)
        flags = {"basin_leg": [list(layout["start"]), list(layout["goal"])],
                 "fixed_obstacles": [[list(p) for p in poly] for poly in layout["panels"]],
                 "set": "field_training", "motif": layout["motif"]}
        if encounter is not None:
            code = encounter
        elif weights:
            keys = list(weights)
            w = np.array([float(weights[k]) for k in keys])
            code = str(keys[int(rng.choice(len(keys), p=w / w.sum()))])
        else:
            code = "NT" if rng.uniform() < P_NO_TARGET else str(rng.choice(ENCOUNTER_CODES))
        if code == "NT":
            built = generator.sample(seed_fn(k), encounter_class="no_target", geometry_mode="basin", flags=flags)
            k += 1
            if built is not None:
                return built
            continue
        cls, side = p2.ENCOUNTERS[code]
        extra = {"side": side} if side else {}
        for _ in range(MAX_DRAWS):
            seed = seed_fn(k)
            k += 1
            built = generator.sample(seed, encounter_class=cls, behaviour=tgt.T_CV, geometry_mode="basin",
                                     flags=dict(flags, target_stop_box=p2.stop_box(), **extra))
            if built is None:
                continue
            lo, hi = ct.FIELD_TARGET_SPEED_RANGE
            if not lo <= float(built.target_speed) <= hi or not _inside_box(built):
                continue
            if min(np.hypot(*(np.subtract(built.own_spawn, c))) for c in layout["centres"]) < OWN_START_PANEL_CLEAR_M:
                continue
            horizon = float(built.tcpa_s) + ct.FIELD_POST_CPA_S + 10.0
            if _straight_clearance(built, layout["panels"], horizon) < ct.TARGET_PANEL_CLEARANCE_M:
                continue
            share = P_VARYING_SPEED if varying_share is None else float(varying_share)
            vary = varying if varying is not None else rng.uniform() < share
            if vary:
                prof = p2.speed_profile(built, seed)          # final speed kept in the field range
                if prof is None:
                    continue
                built = copy.deepcopy(built)
                built.target_behaviour = tgt.T_VS
                built.flags = dict(built.flags, speed_profile=prof)
            if solvable_only:
                import feasibility_st
                if not feasibility_st.scenario_solvable(built, layout["panels"])["solvable"]:
                    continue
            return built
```

1. Draw a layout: near (forced, or with probability `near_share`) or ordinary (straight with
   probability `straight_share`, when given). Without these options the random stream is the one
   earlier revisions used, so their scenarios are reproduced exactly.
2. Choose the encounter: forced, drawn from `weights`, or no target at 20 % and the five encounters
   evenly otherwise.
3. **No target**: the generator builds the episode on the leg with the panels fixed.
4. **With a target**: up to `MAX_DRAWS` generator draws of that encounter on the fixed layout, with the
   panels in place and **no CPA guard**, so the encounter may happen beside a panel. A draw is kept when
   the target speed is in the field range (0.20–1.10 m/s), the target starts inside the wall box, the
   own ship starts clear of the panels, and the target's straight track clears every panel by the
   required margin up to 10 s after the post-CPA window. A varying-speed target gets a speed profile
   (one change, final speed kept in the field range). With `solvable_only`, the space-time check must
   find the scenario solvable.
5. If no draw succeeds, a new layout is drawn.

### 6.6 `validation_set()`

<sub>`static_dynamic_obstacles/src/field_training.py`, lines 276-292</sub>

```python
def validation_set() -> List[scn.Scenario]:
    """The fixed field validation set: `VALIDATION_NO_TARGET` no-target layouts and
    `VALIDATION_PER_ENCOUNTER` constant-velocity scenarios of each encounter, each
    on its own layout, from seeds `VALIDATION_SEED_BASE`+ (disjoint from training,
    development, the frozen suite and the Paper 2 set)."""
    out = []
    plan = [("NT", VALIDATION_NO_TARGET)] + [(c, VALIDATION_PER_ENCOUNTER) for c in ENCOUNTER_CODES]
    for b, (code, n) in enumerate(plan):
        for i in range(n):
            base = VALIDATION_SEED_BASE + b * 1_000 + i * 20
            rng = np.random.default_rng(base)
            built = sample(rng, namespace="validation", encounter=code, varying=False,
                           generator=scn.ScenarioGenerator(stage=5, seed_namespace="frozen_eval"),
                           seed_fn=lambda k, base=base: base + 200_000 + k)
            built.case_id = f"FV-{code}-{i + 1:02d}"
            out.append(built)
    return out
```

A fixed coupled set of 155 episodes (30 without a target and 25 constant-velocity episodes per
encounter) from seeds 350,000 and up, used by the baseline-v2 fine-tunes of section 7. Baseline-v3 runs
use `formulation_v3.field_development_set` instead.

---

## 7. `finetune_field.py`: coupled validation and fine-tuning

The script fine-tuned baseline-v2 runs from 2 M to 3 M steps with coupled layouts mixed in, before
baseline-v3 moved those layouts into the curriculum. The deployed policy did not come from it. Its
validation callback, however, is the one baseline-v3 training uses.

<sub>`static_dynamic_obstacles/src/finetune_field.py`, lines 53-116</sub>

```python
class FieldEvalCallback(tf.FormulationEvalCallback):
    """The development set plus the field validation set, scored together for
    selection and reported apart (`dev/*`, `field/*`)."""

    def __init__(self, run_dir, eval_freq, start_steps, supervisor_modes, algo, per_class,
                 extra=None, resume_from=None):
        super().__init__(run_dir, eval_freq, per_class, supervisor_modes=supervisor_modes, algo=algo,
                         resume_from=resume_from)
        self.n_dev = len(self.scenarios)
        print("[FIELD] building the field evaluation scenarios ...", flush=True)
        self.scenarios = list(self.scenarios) + list((extra or field_training.validation_set)())
        if resume_from is None:
            self.next_eval = int(start_steps)        # fine-tune: evaluate the start model first

    def _evaluate_mode(self, mode: str, select: bool) -> None:
        started = time.time()
        self.env.estop_enabled = (mode == "on")
        rows = []
        for i, built in enumerate(self.scenarios):
            r = tf.run_eval_episode(self.model, self.env, built, 900_000 + i)
            r.update(supervisor=mode, set="dev" if i < self.n_dev else "field",
                     case_id=getattr(built, "case_id", ""))
            rows.append(r)
        goal = lambda rs: sum(r["outcome"] == "goal" for r in rs) / max(len(rs), 1)
        coll = lambda rs: sum(r["outcome"].startswith("collision") for r in rs) / max(len(rs), 1)
        dev, fld = rows[:self.n_dev], rows[self.n_dev:]
        summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": len(rows),
                   "goal_rate": goal(rows), "collision_rate": coll(rows),
                   "timeout_rate": sum(r["outcome"] == "timeout" for r in rows) / len(rows),
                   "dev/goal": goal(dev), "dev/collision": coll(dev),
                   "field/goal": goal(fld), "field/collision": coll(fld),
                   "mean_return": float(np.mean([r["return"] for r in rows])),
                   "intervention_rate": float(np.mean([r["estops"] > 0 for r in rows])),
                   "eval_wall_s": round(time.time() - started, 1)}
        for code in ("NT",) + field_training.ENCOUNTER_CODES:
            sel = [r for r in fld if r["case_id"].split("-")[1:2] == [code]]
            if sel:
                summary[f"field/{code}/goal"] = goal(sel)
        self.history.append(summary)
        with open(self.run_dir / "eval_summary.json", "w") as fh:
            json.dump(self.history, fh, indent=1)
        detail = self.run_dir / "eval_episodes.csv"
        new = not detail.exists()
        with open(detail, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["timesteps", *rows[0].keys()])
            if new:
                writer.writeheader()
            for r in rows:
                writer.writerow({"timesteps": int(self.num_timesteps), **r})
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                self.logger.record(f"eval_supervisor_{mode}/{key}", value)
        score = summary["goal_rate"] - 2.0 * summary["collision_rate"]
        if select and score > self.best:
            self.best = score
            self.model.save(self.run_dir / "best_model.zip")
            self.training_env.save(str(self.run_dir / "best_vecnormalize.pkl"))
            if getattr(self.model, "replay_buffer", None) is not None:
                tf.save_replay_buffer(self.model, tf.best_replay_buffer_path(self.run_dir, self.algo))
        per_code = " ".join(f"{c} {summary[f'field/{c}/goal']:.2f}" for c in ("NT",) + field_training.ENCOUNTER_CODES
                            if f"field/{c}/goal" in summary)
        print(f"[EVAL] t={self.num_timesteps:,} safety {mode} goal {summary['goal_rate']:.2f} "
              f"collision {summary['collision_rate']:.2f} | dev goal {summary['dev/goal']:.2f} "
              f"| field goal {summary['field/goal']:.2f} ({per_code}) ({summary['eval_wall_s']} s)", flush=True)
```

A subclass of `FormulationEvalCallback` whose scenario list is the decoupled set followed by a coupled
set (`extra`, or `field_training.validation_set` by default); `n_dev` marks the boundary. Each row is
tagged with its set (`dev` for decoupled, `field` for coupled) and case identifier. The summary reports
the rates over all episodes and over each part, and the coupled goal rate per encounter. **The
selection score is computed over all episodes together**, so a checkpoint has to do well on both
families. For a fine-tune the start model is evaluated first and stays best unless beaten.

<sub>`static_dynamic_obstacles/src/finetune_field.py`, lines 119-148</sub>

```python
class EntropyBoost(tf.BaseCallback):
    """finetune-field-v2: after 2 M steps SAC's entropy coefficient has decayed
    (0.0025 at 2.3 M), so the policy barely explores the manoeuvres the field
    layouts need.  Raise the coefficient to `initial_ent_coef` and the entropy
    target to `target_entropy` for the first `steps`, then restore the target
    (auto-tuning then brings the coefficient back down)."""

    def __init__(self, initial_ent_coef: float, target_entropy: float, steps: int):
        super().__init__(0)
        self.initial, self.target, self.steps = float(initial_ent_coef), float(target_entropy), int(steps)
        self.until, self.saved = None, None

    def _on_training_start(self) -> None:
        import math
        import torch
        m = self.model
        if getattr(m, "log_ent_coef", None) is None:
            return                                   # fixed coefficient: nothing to boost
        with torch.no_grad():
            m.log_ent_coef.fill_(math.log(self.initial))
        self.saved, m.target_entropy = float(m.target_entropy), self.target
        self.until = self.num_timesteps + self.steps
        print(f"[ENTROPY] coefficient -> {self.initial}, target {self.saved} -> {self.target} "
              f"until t={self.until:,}", flush=True)

    def _on_step(self) -> bool:
        if self.until is not None and self.num_timesteps >= self.until:
            self.model.target_entropy, self.until = self.saved, None
            print(f"[ENTROPY] t={self.num_timesteps:,}: target restored to {self.saved}", flush=True)
        return True
```

For the second fine-tune: after 2 M steps SAC's entropy coefficient had decayed to about 0.0025, so the
policy barely explored the manoeuvres the coupled layouts need. The callback raises the coefficient and
the entropy target for a number of steps, then restores the target; automatic tuning brings the
coefficient back down.

<sub>`static_dynamic_obstacles/src/finetune_field.py`, lines 160-205</sub>

```python
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="source", type=Path, required=True, help="the baseline-v2 run folder")
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--smoke", action="store_true", help="4,096 steps into a _smoke folder, no evaluation")
    args = ap.parse_args()
    tf._no_efficiency_mode()

    spec = json.loads(args.spec.read_text())
    source = args.source if args.source.is_absolute() else ROOT / args.source
    previous = json.loads((source / "config.json").read_text())
    algo, seed = previous["algo"], int(previous["seed"])
    import baseline_config
    base = json.loads((ROOT / spec["base_config"]).read_text())
    problems = baseline_config.check(cfg, tf, base)      # installs baseline-v3's overlay if it has one
    if problems:
        raise SystemExit(f"code does not match {base['id']}: " + "; ".join(problems))
    overlay = "overlay" in base.get("formulation", {})
    # Run-time switches (fix 1): set after the frozen check, which reads constants.py as written.
    overrides = spec.get("constant_overrides") or {}
    for name, value in overrides.items():
        setattr(cfg, name, value)
    start_from = spec.get("start_from", "final")
    if start_from == "checkpoint":
        # SAC recovery plan: an explicit checkpoint, its VecNormalize and a kept replay buffer.
        resolve = lambda p: Path(p) if Path(p).is_absolute() else ROOT / p
        start_model, start_vecnorm = resolve(spec["start_model"]), resolve(spec["start_vecnormalize"])
        buffer = resolve(spec["start_buffer"]) if algo in tf.OFF_POLICY else None
        if buffer is not None and not buffer.exists():
            raise SystemExit(f"replay buffer not found: {buffer}")
    elif start_from == "best":
        start_model, start_vecnorm = source / "best_model.zip", source / "best_vecnormalize.pkl"
        buffer = tf.best_replay_buffer_path(source, algo) if algo in tf.OFF_POLICY else None
        if buffer is not None and not buffer.exists():
            buffer = None
    else:
        start_model, start_vecnorm = source / "final_model.zip", source / "final_vecnormalize.pkl"
        buffer = (_find_buffer(source, algo, int(previous["timesteps"]))
                  if algo in tf.OFF_POLICY else None)
    if not start_model.exists():
        raise SystemExit(f"{source.name} has no {start_model.name}")
    if algo in tf.OFF_POLICY and buffer is None:
        raise SystemExit(f"no replay buffer for {source.name}'s {start_model.name}")
    import zipfile
    with zipfile.ZipFile(start_model) as z:          # the checkpoint's own step count
        start_steps = int(json.loads(z.read("data"))["num_timesteps"])
```

Reads the fine-tune specification (`configs/finetune_field_v*.json`) and the source run, checks the code
against the source's frozen formulation, and finds the start model, its normalisation statistics and,
for SAC or TQC, its replay buffer (from the final model, the best model or a named checkpoint).

<sub>`static_dynamic_obstacles/src/finetune_field.py`, lines 207-269</sub>

```python
if args.smoke:
    extra = 4_096
elif spec.get("total_timesteps"):
    extra = int(spec["total_timesteps"]) - start_steps
else:
    extra = int(spec["extra_timesteps"])
base_run = previous.get("source_run", source.name)     # a fine-tune of a fine-tune keeps the base name
run_dir = source.parent / (f"{base_run}_{spec['tag']}" + ("_smoke" if args.smoke else ""))
run_dir.mkdir(parents=True, exist_ok=True)
num_envs = int(previous["num_envs"])
config = {"finetune": spec, "spec_path": str(args.spec), "source_run": base_run,
          "started_from": f"{source.name}/{start_model.name}",
          "algo": algo, "seed": seed, "start_steps": start_steps, "extra_timesteps": extra,
          "timesteps": start_steps + extra, "num_envs": num_envs,
          "hyperparameters": previous.get("hyperparameters"),
          "train_supervisor": previous.get("train_supervisor"),
          "eval_supervisor": previous.get("eval_supervisor"),
          "low_speed_start_frac": previous.get("low_speed_start_frac", 0.0),
          "baseline_config": {"id": base["id"], "formulation_digest": base["formulation_digest"]},
          "field_training_revision": field_training.REVISION,
          "replay_buffer": str(buffer) if buffer else None,
          "switches": tf._formulation_switches(), "platform": tf._platform(),
          "observation_schema": cfg.OBSERVATION_SCHEMA_VERSION,
          "constant_overrides": overrides}
(run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
share = spec.get("field_share", (spec.get("stage_definition") or {}).get("overrides", {}).get("field_share"))
print(f"[FINETUNE] {source.name} {start_steps:,} -> {start_steps + extra:,} steps, "
      f"field share {share}, into {run_dir.name}", flush=True)

base_seed = 100_000 * (seed + 1) + int(spec["reset_seed_offset"])
stage = int(spec["scenario_stage"])
definition = spec.get("stage_definition")
# A spec-defined stage is installed after the workers start (it does not exist
# in `constants` yet), so they start one stage earlier.
start_stage = int(definition["base_stage"]) if definition else stage
vec = SubprocVecEnv([tf.make_env(i, base_seed, start_stage, cfg.VESSEL_RANDOMISATION_SCALE,
                                 supervisor=previous.get("train_supervisor", "on") == "on",
                                 low_speed_start_frac=float(previous.get("low_speed_start_frac", 0.0)),
                                 overlay=overlay)
                     for i in range(num_envs)])
if overrides:
    vec.env_method("set_constants", overrides)
    print(f"[FINETUNE] run-time switches in every worker: {overrides}", flush=True)
if definition:
    full = {**cfg.CURRICULUM_STAGES[int(definition["base_stage"])], **definition["overrides"]}
    vec.env_method("define_stage", stage, full)
    config["stage_definition_resolved"] = {k: v for k, v in full.items()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
    print(f"[FINETUNE] stage {stage} installed in every worker: "
          f"base stage {definition['base_stage']} + {sorted(definition['overrides'])}", flush=True)
else:
    vec.env_method("set_field_mix", float(spec["field_share"]), spec.get("encounter_weights"),
                   int(spec.get("prefetch", 0)))
vec = tf.RetryingVecMonitor(vec, filename=str(run_dir / "monitor.csv"),
                            info_keywords=("reached_goal", "collided", "scenario_class"))
vec = VecNormalize.load(str(start_vecnorm), vec)
vec.training, vec.norm_reward = True, True

model = tf.ALGORITHMS[algo].load(str(start_model), env=vec, device="cpu",
                                 tensorboard_log=str(ROOT / "runs" / "tensorboard"))
if buffer is not None:
    model.load_replay_buffer(str(buffer))
    print(f"[FINETUNE] replay buffer restored ({buffer.name}, {model.replay_buffer.size():,} transitions)", flush=True)
```

Creates a new run folder beside the source (the source is never changed), records the specification,
starts the workers, installs the fine-tune's stage or coupled-layout mix in every worker, loads the
model, statistics and buffer, and restores the buffer.

<sub>`static_dynamic_obstacles/src/finetune_field.py`, lines 270-296</sub>

```python
every = max(int(spec["checkpoint_every"]) // num_envs, 1)
callbacks = [CheckpointCallback(save_freq=every, save_path=str(run_dir), name_prefix=algo,
                                save_vecnormalize=True)]
if algo in tf.OFF_POLICY:
    callbacks.append(tf.ReplayBufferCheckpoint(run_dir, algo, every))
boost = spec.get("entropy_boost")
if boost and algo in ("sac", "tqc"):
    callbacks.append(EntropyBoost(boost["initial_ent_coef"], boost["target_entropy"], boost["steps"]))
if not args.smoke:
    supervisor = spec.get("eval_supervisor", previous.get("eval_supervisor", "on"))
    modes = ("off", "on") if supervisor == "both" else (supervisor,)
    extra_set = None
    if overlay:
        import formulation_v3
        extra_set = formulation_v3.field_development_set
    cb = FieldEvalCallback(run_dir, int(spec["eval_freq"]), start_steps, modes, algo,
                           int(previous.get("eval_per_class", 20)), extra=extra_set)
    callbacks.append(cb)
started = time.time()
model.learn(total_timesteps=extra, reset_num_timesteps=False, callback=CallbackList(callbacks),
            tb_log_name=run_dir.name, progress_bar=False)
model.save(run_dir / "final_model.zip")
vec.save(str(run_dir / "final_vecnormalize.pkl"))
vec.close()
config["wall_clock_s"] = time.time() - started
(run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))
print(f"done in {config['wall_clock_s'] / 3600:.2f} h -> {run_dir}", flush=True)
```

Checkpoints, buffer checkpoints, the optional entropy boost and the coupled validation, then training
for the remaining steps.

---

## 8. What a run folder holds

`runs/<algo>_formulation_seed<N>_bl3/`:

| File | Content |
| --- | --- |
| `config.json` | the run record (section 4.14), with one entry per resume |
| `curriculum.json` | the step at which each stage started |
| `monitor.csv`, `resume_<steps>.monitor.csv` | one row per training episode: return, length, time, goal, collision, class |
| `<algo>_<steps>_steps.zip`, `<algo>_vecnormalize_<steps>_steps.pkl` | checkpoints every 250,000 steps |
| `best_model.zip`, `best_vecnormalize.pkl` | the model with the best validation score, and its reward statistics |
| `final_model.zip`, `final_vecnormalize.pkl` | the model at the end of training |
| `final_model_2500000.zip` | the 2.5 M checkpoint kept as the end of the first phase (runs started with `train_asv.py`) |
| `eval_summary.json` | one summary per evaluation and safety-layer mode |
| `eval_episodes.csv` | one row per validation episode per evaluation |

Replay buffers are in `asv_replay_buffers/<run>/` beside the repository; TensorBoard logs in
`runs/tensorboard/`.

---

## 9. Glossary

| Term | Meaning |
| --- | --- |
| **budget** | the planned number of steps of a run |
| **checkpoint** | a saved copy of the model (and its reward statistics) at a given step count |
| **coupled / decoupled** | scenarios whose encounter can happen beside a panel / whose panels are kept clear of the encounter |
| **curriculum budget** | the budget the stage fractions refer to; stays at 2.5 M when a run is extended |
| **curriculum stage** | a setting of the scenario generator; stages 1–7 add targets, panels and difficulty in turn |
| **deterministic action** | the mean action of the policy, without exploration noise |
| **entropy coefficient** | SAC's weight $\alpha$ on the policy's randomness, tuned automatically |
| **frozen formulation** | a config file that fixes reward, observation, stages and hyperparameters; training refuses code that differs |
| **off-policy / on-policy** | learns from stored past transitions (SAC, TQC, TD3) / only from the latest rollout (PPO, RecurrentPPO) |
| **overlay** | a module that changes the curriculum and validation set of a frozen formulation without editing `constants.py` |
| **replay buffer** | the store of past transitions an off-policy learner samples from |
| **selection score** | goal rate − 2 × collision rate on the validation set, with the safety layer off |
| **space-time check** | a test that some trajectory reaches the goal while clear of panels and the target at every instant |
| **validation set** | the fixed episodes that select the kept checkpoint (code: "development set") |
| **VecNormalize** | the wrapper that scales rewards by the running spread of the discounted return |
| **worker** | a process running one copy of the environment |
