<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_training.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: training

Code reference for how the deployed policy was trained, and for the training variants kept beside it.
All paths are under `asv-lidar/static_dynamic_obstacles/src/`.

| File | Role |
| --- | --- |
| `train_asv.py` | front end with the settings of the paper runs: one learner, one seed, to 3.0 M steps |
| `training_process.py` | the front end's helpers: CPU pinning, the console log, other trainings running |
| `train_formulation.py` | the training program: learners, hyperparameters, workers, callbacks, the run record |
| `training_options.py` | its command line, the frozen configuration, and resuming |
| `training_support.py` | worker environments, episode monitor, curriculum and replay-buffer callbacks |
| `validation.py` | the validation set, the evaluation callbacks and the choice of `best_model.zip` |
| `formulation_v3.py` | the baseline-v3 overlay: curriculum stages 5–7 and the coupled half of the validation set |
| `field_training.py` | the coupled scenario family: three-panel layouts with the encounter generated beside them |
| `finetune_field.py` | the earlier fine-tunes from 2 M steps |

The environment the learners train in is described in `rl_policy_env.md`, the scenario generator in
`rl_policy_world.md` (section on `scenario.py`), the curriculum stages and the frozen-formulation
check in `rl_policy_constants.md` (sections 2 and 4), and the network's feature extractor in
`rl_policy_perception.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Train a policy and keep the checkpoint that does best on the validation set. |
| **Input** | learner, seed and `configs/baseline_v3.json` |
| **Output** | a run folder `runs/<run>/` with `best_model.zip`, checkpoints and logs |
| **Run** | `python src/train_asv.py --algo sac --seed 0` (from `static_dynamic_obstacles/`) |
| **Read first** | [rl_policy_env.md](rl_policy_env.md) |
| **Read next** | [rl_policy_evaluation.md](rl_policy_evaluation.md) |

## Contents

- [1. Purpose and conventions](#1-purpose-and-conventions)
- [2. The deployed run](#2-the-deployed-run)
- [3. `train_asv.py`: the front end](#3-train_asvpy-the-front-end)
- [4. `train_formulation.py`: the training program](#4-train_formulationpy-the-training-program)
- [5. `formulation_v3.py`: the baseline-v3 overlay](#5-formulation_v3py-the-baseline-v3-overlay)
- [6. `field_training.py`: the coupled scenario family](#6-field_trainingpy-the-coupled-scenario-family)
- [7. `finetune_field.py`: fine-tuning](#7-finetune_fieldpy-fine-tuning)
- [8. What a run folder holds](#8-what-a-run-folder-holds)
- [9. Glossary](#9-glossary)
- [Index](#index)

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

- `ROOT` is the project folder; the script changes into it, so it can be started from anywhere.
- `CONFIG` is the frozen formulation file; `TAG` (`bl3`) is the run-folder suffix of the paper runs.
- `BUDGET` (2.5 M) is the frozen budget, the 100 % of the stage schedule. `DEFAULT_TIMESTEPS`
  (3.0 M) is the length of the paper runs.
- `LEARNERS` are the four baselines; `OFF_POLICY` are the two with a replay buffer.
- `MILESTONES` is a shared log of run starts and ends.
- `LEARNER_CPUS`, `WORKER_CPUS` and `PINNED_THREADS` describe the CPU pinning measured as faster on
  the 12-CPU training laptop (performance cores 0–3 for the learner, efficiency cores 4–11 for the
  workers).
- `Plan` is one request turned into a command: the run folder, an identifier, the arguments for
  `train_formulation.py`, whether to pin, the target step count, where a resume starts and notes to
  print.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L43"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 43–66 (24 lines)</summary>

```python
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
```

</details>

<a id="train_asv.parse_args"></a>

#### `parse_args()`

The command-line options, checked by `argparse`.

```python
parse_args() -> argparse.Namespace
```

**Returns** `argparse.Namespace`

**Used by** [`main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L69"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 69–85 (17 lines)</summary>

```python
def parse_args() -> argparse.Namespace:
    examples = __doc__.split("\n\n", 1)[1].split("\n\nA front")[0]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=examples,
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
    ap.add_argument("--tag", default=TAG, help=f"run-directory suffix (default {TAG}, the paper's runs)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, then stop")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)   # 4,096-step launch check
    return ap.parse_args()
```

</details>

### 3.2 `plan()`: what to run

<a id="train_asv.plan"></a>

#### `plan()`

The run a request asks for; stops on an inconsistent request.

```python
plan(args, runs_dir=ROOT / 'runs', pin=None) -> Plan
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `args` |  |  | parsed command-line options |
| `runs_dir` | `Path` | `ROOT / 'runs'` | folder that holds all runs |
| `pin` | `Optional[bool]` | `None` | pin SAC and TQC to fixed CPU cores; None pins on the 12-thread Windows training machine only |

**Returns** `Plan`

**Raises** `SystemExit`

**How it works**

The run folder is `runs/<algo>_formulation_seed<N>_bl3`. Every command carries the frozen config, the
learner, the seed, the tag and `--eval-safety-override off` (validation with the safety layer off; see
section 4.3). Pinning applies to SAC and TQC only, and only on a Windows machine with 12 logical CPUs
(the training laptop); pinned learners get 4 PyTorch threads. A replay buffer can only be restored for
SAC or TQC, and only when resuming.

**Used by** [`main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L91"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 91–114 (24 lines)</summary>

```python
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
```

</details>

<a id="train_asv._plan_new"></a>

#### `_plan_new()`

Complete the plan of a new run: its budget and the matching options.

```python
_plan_new(run, args) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Plan` | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `args` |  | parsed command-line options |

**Raises** `SystemExit`

**How it works**

**A new run.** An existing `config.json` stops the request: a run is never silently overwritten.
The target is 3.0 M unless given. A target other than the 2.5 M budget becomes `--train-to`, which keeps
the stage boundaries on the 2.5 M schedule (past it the final stage holds). SAC and TQC runs past
2.5 M also evaluate at exactly 2.5 M (`--extra-evals`), as seed 0 was, so all seeds can be compared at
that point. A target below 2.5 M is allowed but stops partway through the curriculum, and a note says so.

**Used by** [`plan`](#train_asv.plan)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L117"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 117–133 (17 lines)</summary>

```python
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
```

</details>

<a id="train_asv._plan_resume"></a>

#### `_plan_resume()`

Complete the plan of a continued run: checkpoint, budget and replay buffer.

```python
_plan_resume(run, args) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Plan` | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `args` |  | parsed command-line options |

**Raises** `SystemExit`

**How it works**

**A resume.** The folder must hold a `config.json` and at least one checkpoint; the last one is where the
run continues. The target defaults to the run's own budget. A target below the budget, at the budget when
the run has already finished, or not past the latest checkpoint is refused with the reason. A target
above the budget adds `--extend-to`. For SAC and TQC the replay buffer starts empty (refilled before
updates resume) unless `--replay-buffer` restores the saved one, or a given file.

**Used by** [`plan`](#train_asv.plan)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L136"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 136–175 (40 lines)</summary>

```python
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
        from training_support import find_replay_buffer
        buffer = find_replay_buffer(run_dir, args.algo, latest)
    else:
        buffer = Path(args.replay_buffer)
    if buffer is None or not buffer.exists():
        raise SystemExit(f"no saved replay buffer for {name} at {latest:,} steps "
                         f"(training_support.REPLAY_BUFFER_DIR); continue without --replay-buffer")
    run.argv += ["--replay-buffer", str(buffer)]
    run.notes.append(f"replay buffer: {buffer}")
```

</details>

### 3.3 Process helpers (`training_process.py`)

<a id="training_process.pin_to_cpus"></a>

#### `pin_to_cpus()`

When `training` (the `train_formulation` module) starts its workers, pin them to `worker_cpus`, and this process to `learner_cpus` at AboveNormal priority.

```python
pin_to_cpus(training, learner_cpus, worker_cpus, torch_threads) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `training` |  | the `train_formulation` module, whose settings are checked and set |
| `learner_cpus` | `List[int]` | cores for this process |
| `worker_cpus` | `List[int]` | cores for the environment processes |
| `torch_threads` | `int` | threads of PyTorch, for the printed line |

**How it works**

Replaces the training program's `SubprocVecEnv` with a subclass that, once its worker processes exist,
pins them to the efficiency cores and pins the learner process to the performance cores at raised
priority. Doing it after the workers start means the workers do not inherit the learner's affinity.

**Used by** [`train_asv.main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_process.py#L10"><code>static_dynamic_obstacles/src/training_process.py</code></a>, lines 10–27 (18 lines)</summary>

```python
def pin_to_cpus(training, learner_cpus: List[int], worker_cpus: List[int], torch_threads: int) -> None:
    """When `training` (the `train_formulation` module) starts its workers, pin them to
    `worker_cpus`, and this process to `learner_cpus` at AboveNormal priority."""
    import psutil

    class PinnedSubprocVecEnv(training.SubprocVecEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for worker in self.processes:
                psutil.Process(worker.pid).cpu_affinity(worker_cpus)
            learner = psutil.Process()
            learner.cpu_affinity(learner_cpus)
            learner.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            print(f"[CPU] learner pinned to CPUs {learner_cpus[0]}-{learner_cpus[-1]} (AboveNormal, "
                  f"{torch_threads} threads), {len(self.processes)} workers to CPUs "
                  f"{worker_cpus[0]}-{worker_cpus[-1]}", flush=True)

    training.SubprocVecEnv = PinnedSubprocVecEnv
```

</details>

**`ConsoleLog` and `_Tee`**

Inside the `with` block, everything printed goes to both the console and the run's log file
(`runs/<run>.log`).

<a id="training_process.ConsoleLog"></a>

#### `class ConsoleLog`

Copies the console output to a file while the `with` block runs.

```python
class ConsoleLog(path, append)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the log file |
| `append` | `bool` | continue the file instead of starting it again |

**Used by** [`train_asv.main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_process.py#L30"><code>static_dynamic_obstacles/src/training_process.py</code></a>, lines 30–43 (14 lines)</summary>

```python
class ConsoleLog:
    """Copies the console output to a file while the `with` block runs."""

    def __init__(self, path: Path, append: bool):
        self.path, self.mode = path, "a" if append else "w"

    def __enter__(self) -> "ConsoleLog":
        self.file = open(self.path, self.mode, buffering=1, encoding="utf-8", errors="replace")
        sys.stdout, sys.stderr = _Tee(sys.__stdout__, self.file), _Tee(sys.__stderr__, self.file)
        return self

    def __exit__(self, *exc) -> None:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        self.file.close()
```

</details>

<a id="training_process._Tee"></a>

#### `class _Tee`

A stream that writes to the console and to a file.

```python
class _Tee(stream, file)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `stream` | the console stream |
| `file` | the open log file |

**Used by** `ConsoleLog.__enter__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_process.py#L46"><code>static_dynamic_obstacles/src/training_process.py</code></a>, lines 46–60 (15 lines)</summary>

```python
class _Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)
```

</details>

**`running_trainings` and `run_name`**

Lists the run folders of the other training processes on the machine (via `psutil`; the worker
processes, whose command lines contain `multiprocessing`, are skipped). `run_name` reconstructs the folder
from a command line of either script, with or without `--resume`.

<a id="training_process.running_trainings"></a>

#### `running_trainings()`

Run directories that other processes are training now.

```python
running_trainings(default_tag) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `default_tag` | `str` | run-folder suffix when the command line names none |

**Returns** `List[str]`

**Used by** [`train_asv.main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_process.py#L63"><code>static_dynamic_obstacles/src/training_process.py</code></a>, lines 63–80 (18 lines)</summary>

```python
def running_trainings(default_tag: str) -> List[str]:
    """Run directories that other processes are training now."""
    try:
        import psutil
    except ImportError:
        return []
    runs = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            tokens = [str(token).replace("\\", "/") for token in process.info["cmdline"] or []]
        except (psutil.Error, OSError):
            continue
        if process.info["pid"] == os.getpid() or any("multiprocessing" in token for token in tokens):
            continue
        name = run_name(tokens, default_tag)
        if name:
            runs.append(name)
    return runs
```

</details>

<a id="training_process.run_name"></a>

#### `run_name()`

The run directory a training command line works on; None for another program.

```python
run_name(tokens, default_tag) -> Optional[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `tokens` | `List[str]` | words of the command line |
| `default_tag` | `str` | run-folder suffix when the command line names none |

**Returns** `Optional[str]`

**Used by** [`running_trainings`](#training_process.running_trainings)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_process.py#L83"><code>static_dynamic_obstacles/src/training_process.py</code></a>, lines 83–96 (14 lines)</summary>

```python
def run_name(tokens: List[str], default_tag: str) -> Optional[str]:
    """The run directory a training command line works on; None for another program."""
    def option(flag: str, default: str = "") -> str:
        return tokens[tokens.index(flag) + 1] if flag in tokens[:-1] else default

    script = next((t for t in tokens if t.endswith(("train_formulation.py", "train_asv.py"))), None)
    if script is None:
        return None
    direct = script.endswith("train_formulation.py")
    if direct and "--resume" in tokens:
        return Path(option("--resume")).name
    tag = option("--tag", "" if direct else default_tag)
    return (f"{option('--algo', 'ppo')}_formulation_seed{option('--seed', '0')}"
            + (f"_{tag}" if tag else "") + ("_smoke" if "--smoke" in tokens else ""))
```

</details>

### 3.4 `main()`

<a id="train_asv.main"></a>

#### `main()`

Start or continue one training run with the settings of the paper.

```python
main() -> int
```

**Returns** `int`

**Raises** `SystemExit`

**How it works**

1. Computes the plan and refuses to start a run that another process is already training. It warns when
   any other training is running, since both then run slower.
2. Prints what will run, including the full `train_formulation.py` command. `--dry-run` stops here.
3. Imports `train_formulation`, installs the pinning, opens the run log (appending on a resume), notes the
   start, and runs `train_formulation.main()` with the planned arguments in `sys.argv`. Ctrl+C is recorded
   as a stop that can be continued with `--resume`; another non-zero exit is recorded and passed on.
4. Keeps the model at the frozen budget, notes the finish and prints the next commands.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L185"><code>static_dynamic_obstacles/src/train_asv.py</code></a>, lines 185–224 (40 lines)</summary>

```python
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

    import train_formulation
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
```

</details>

<a id="train_asv._note"></a>

#### `_note()`

Print a line and add it to `results/train_seed.log`.

```python
_note(text) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | the line |

**How it works**

A time-stamped line printed and appended to `results/train_seed.log`, the record of when each run
started, stopped and finished. A write failure is ignored: the log is a convenience.

**Used by** [`main`](#train_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/train_asv.py`](../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L227), lines 227–235</sub>

```python
def _note(text: str) -> None:
    """Print a line and add it to `results/train_seed.log`."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:
        with open(MILESTONES, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
```

<a id="train_asv._keep_budget_model"></a>

#### `_keep_budget_model()`

Keep the model at the frozen budget as `final_model_2500000.zip`.

```python
_keep_budget_model(run_dir, algo) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `Path` | folder of the run |
| `algo` | `str` | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |

**How it works**

The 2.5 M checkpoint (and its normalisation statistics) is copied to `final_model_2500000.zip`, as the
paper runs kept the end of their first phase.

**Used by** [`main`](#train_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/train_asv.py`](../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L238), lines 238–247</sub>

```python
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
```

<a id="train_asv._print_next_steps"></a>

#### `_print_next_steps()`

Print the commands that evaluate the finished run.

```python
_print_next_steps(run, args) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Plan` | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `args` |  | parsed command-line options |

**How it works**

The next commands: the evaluation script, the test set v4 on the best and on the final model (safety
layer off), and `test_asv.py` to watch the policy.

**Used by** [`main`](#train_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/train_asv.py`](../asv-lidar/static_dynamic_obstacles/src/train_asv.py#L250), lines 250–259</sub>

```python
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
```

---

---

## 4. `train_formulation.py`: the training program

The program trains five learners, four of which form the baseline (TD3 was dropped). The module
docstring summarises the learners, the frozen formulation, the training distribution and the
evaluation.

### 4.1 `main()`: the order of a run

<a id="train_formulation.main"></a>

#### `main()`

Set up the workers, the learner and the callbacks, then train.

```python
main() -> None
```

**How it works**

1. The options are read and settled (`training_options`, sections 4.3 and 4.4).
2. The run record is written (section 4.5).
3. The workers are started (section 4.6) and the model is created, or loaded on a resume (section 4.7).
4. `learn` trains the remaining steps with the callbacks of sections 4.8 to 4.10. It continues the step
   count on a resume (`reset_num_timesteps=False`), so the curriculum and the checkpoint names follow the
   total count.
5. The final model and statistics are saved, the replay buffers other than the kept final one are
   deleted, and the wall-clock time is recorded.

**Used by** [`train_asv.main`](#train_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L115"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 115–145 (31 lines)</summary>

```python
def main() -> None:
    args = training_options.parse_args(__doc__, ALGORITHMS)
    disable_efficiency_mode()
    if args.torch_threads:
        torch.set_num_threads(int(args.torch_threads))
    run = training_options.resolve(sys.modules[__name__], args)
    run.run_dir.mkdir(parents=True, exist_ok=True)

    hyperparameters = learner_hyperparameters(args)
    config = run_record(run, hyperparameters)
    write_json(run.run_dir / "config.json", config)
    vec_env = make_training_env(run, hyperparameters["gamma"])
    if run.checkpoint is None:
        model = new_model(args, vec_env, hyperparameters)
    else:
        model, buffer_status = resumed_model(run, vec_env, hyperparameters)
        config["resumes"][-1]["replay_buffer"] = buffer_status
        write_json(run.run_dir / "config.json", config)

    started = time.time()
    steps_done = run.checkpoint.steps if run.checkpoint else 0
    model.learn(total_timesteps=args.timesteps - steps_done, reset_num_timesteps=run.checkpoint is None,
                callback=make_callbacks(run), tb_log_name=run.run_dir.name, progress_bar=False)
    model.save(run.run_dir / "final_model.zip")
    vec_env.save(str(run.run_dir / "final_vecnormalize.pkl"))
    vec_env.close()
    if args.algo in OFF_POLICY:
        clean_replay_buffers(run.run_dir, args.algo, KEEP_FINAL_BUFFER, KEEP_BEST_BUFFER)
    config["wall_clock_s"] = time.time() - started
    write_json(run.run_dir / "config.json", config)
    print(f"done in {config['wall_clock_s'] / 3600:.2f} h -> {run.run_dir}")
```

</details>

<a id="training_support.disable_efficiency_mode"></a>

#### `disable_efficiency_mode()`

Keep Windows from moving this process to the slow cores when it runs in the background (measured on TQC: 14 steps/s against 4-5).

```python
disable_efficiency_mode() -> None
```

**How it works**

On Windows, a background process on a hybrid CPU can be throttled to the efficiency cores ("EcoQoS");
this cut TQC from 14 to 4–5 steps per second once. The call opts the process out. Elsewhere it does
nothing, and a failure only costs speed.

**Used by** `finetune_field.main`, [`train_formulation.main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L279"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 279–295 (17 lines)</summary>

```python
def disable_efficiency_mode() -> None:
    """Keep Windows from moving this process to the slow cores when it runs in the background
    (measured on TQC: 14 steps/s against 4-5).  Does nothing on other systems."""
    if sys.platform != "win32":
        return

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                    ("StateMask", ctypes.c_ulong)]
    state = PowerThrottling(1, 1, 0)            # execution-speed throttling: off
    process_power_throttling = 4
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), process_power_throttling,
                                       ctypes.byref(state), ctypes.sizeof(state))
    except (AttributeError, OSError):
        pass
```

</details>

### 4.2 Learners and hyperparameters

The learners come from Stable-Baselines3 (PPO, SAC, TD3) and `sb3-contrib` (TQC, RecurrentPPO).
`PROPULSION_STAGE = 4` (`curriculum.py`) fixes the propulsion range for the whole run (from stop to twice cruise speed),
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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L58"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 58–112 (55 lines)</summary>

```python
# Learner settings
# ---------------------------------------------------------------------------
ALGORITHMS = {"ppo": PPO, "recurrent_ppo": RecurrentPPO, "td3": TD3, "sac": SAC, "tqc": TQC}
OFF_POLICY = ("td3", "sac", "tqc")
HIDDEN_LAYERS = [256, 256]                 # of the actor and of the critic

PPO_HYPERPARAMS = {                        # also RecurrentPPO's
    "learning_rate": 3e-4,
    "n_steps": 512,                        # per worker; 10 workers give 5,120 per update
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": cfg.discount(0.99),
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,                     # ends the epochs early when the policy moves too far
}
RECURRENT_PPO_POLICY = {"lstm_hidden_size": 256, "n_lstm_layers": 1,
                        "enable_critic_lstm": True, "shared_lstm": False}
SAC_HYPERPARAMS = {                        # also TQC's; one gradient step per transition
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": PPO_HYPERPARAMS["gamma"],
    "learning_starts": 10_000,
    "train_freq": 1,
    "ent_coef": "auto",
}
TQC_HYPERPARAMS = {"top_quantiles_to_drop_per_net": 2}      # Kuznetsov et al. (2020)
TQC_POLICY = {"n_quantiles": 25, "n_critics": 2}
TD3_HYPERPARAMS = {                        # Fujimoto et al. (2018); not in the paper's comparison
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
SMOKE_REPLAY = {"learning_starts": 256, "buffer_size": 20_000}      # --smoke, off-policy

# (fraction of the step budget, curriculum stage); baseline-v3 installs its own
STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS

# Replay buffers left after an off-policy run: the final one continues training past the
# budget; the best model's allows fine-tuning from it.
KEEP_FINAL_BUFFER = True
KEEP_BEST_BUFFER = False
```

</details>

<a id="train_formulation.learner_hyperparameters"></a>

#### `learner_hyperparameters()`

The settings of the chosen learner.

```python
learner_hyperparameters(args) -> Dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**Returns** `Dict`

**How it works**

For the off-policy learners, `gradient_steps` is the number of workers: one gradient step per transition
collected, SAC's usual ratio of updates to data.

**SAC** (the deployed learner) keeps two critics $Q_1, Q_2$ and a stochastic actor $\pi$. Each update
draws a minibatch from the replay buffer and moves the critics toward

$$y = r + \gamma\,(1-d)\left[\min_{j=1,2} Q_j^{\text{targ}}(s', a') - \alpha \log \pi(a' \mid s')\right], \qquad a' \sim \pi(\cdot \mid s'),$$

where $d$ marks a terminal transition, $Q^{\text{targ}}$ are slowly following copies
($\theta^{\text{targ}} \leftarrow \tau\theta + (1-\tau)\theta^{\text{targ}}$ with $\tau = 0.005$),
and $\alpha$ weights the entropy bonus that keeps exploration going. The actor maximises
$\min_j Q_j(s, a) - \alpha\log\pi(a\mid s)$. With `ent_coef = "auto"`, $\alpha$ is itself tuned so the
policy's entropy stays near a target.

**Used by** [`main`](#train_formulation.main)

<sub>Source: [`static_dynamic_obstacles/src/train_formulation.py`](../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L151), lines 151–160</sub>

```python
def learner_hyperparameters(args) -> Dict:
    if args.algo not in OFF_POLICY:
        return dict(PPO_HYPERPARAMS)
    settings = dict(TD3_HYPERPARAMS if args.algo == "td3" else SAC_HYPERPARAMS,
                    gradient_steps=int(args.gradient_steps or args.num_envs))
    if args.smoke:
        settings.update(SMOKE_REPLAY)
    if args.algo == "tqc":
        settings.update(TQC_HYPERPARAMS)
    return settings
```

### 4.3 The command line (`training_options.py`)

<a id="training_options.parse_args"></a>

#### `parse_args()`

The command-line options, checked by `argparse`.

```python
parse_args(description, algorithms) -> argparse.Namespace
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `description` | `str` | text at the top of the help |
| `algorithms` |  | names of the learners offered |

**Returns** `argparse.Namespace`

**How it works**

The main groups:

- **run**: `--algo`, `--seed`, `--config` (sets every run argument from the frozen file, so only the
  learner, seed and tag come from the command line), `--tag`, `--runs-dir`, `--smoke` (a 4,096-step launch
  check);
- **length and evaluation**: `--timesteps`, `--train-to`, `--checkpoint-every` (250,000), `--eval-freq`
  (200,000), `--eval-per-class`, `--extra-evals`;
- **learner**: `--num-envs` (10), `--torch-threads`, `--gradient-steps`, `--init-model` (PPO fine-tune);
- **training episodes**, variants kept for studies: `--fixed-stage`, `--low-speed-start-frac`,
  `--r2-slowdown-test`, and the hand-back start pool (`--start-pool`, `--start-share`,
  `--start-min-stage`, `--start-jitter`);
- **safety layer**: `--train-safety`, `--eval-safety` (off, on or both) and `--eval-safety-override`,
  which changes only what is reported (selection always uses the "off" pass);
- **resuming**: `--resume`, `--extend-to`, `--replay-buffer`.

**Used by** [`train_formulation.main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_options.py#L47"><code>static_dynamic_obstacles/src/training_options.py</code></a>, lines 47–114 (68 lines)</summary>

```python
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
```

</details>

The options are settled in a fixed order, each step overriding the one before: the command line, the
frozen configuration, the record of a resumed run, then the options that lengthen a run.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_options.py#L23"><code>static_dynamic_obstacles/src/training_options.py</code></a>, lines 23–44 (22 lines)</summary>

```python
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
```

</details>

<a id="training_options.resolve"></a>

#### `resolve()`

Settle the options of a new or resumed run.

```python
resolve(training, args) -> RunOptions
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `training` | `ModuleType` | the `train_formulation` module, whose settings are checked and set |
| `args` | `argparse.Namespace` | parsed command-line options |

**Returns** `RunOptions`

**Raises** `SystemExit`

**Used by** [`train_formulation.main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_options.py#L117"><code>static_dynamic_obstacles/src/training_options.py</code></a>, lines 117–145 (29 lines)</summary>

```python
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
```

</details>

### 4.4 The frozen formulation, resuming and extending

<a id="training_options._apply_frozen_config"></a>

#### `_apply_frozen_config()`

Install the frozen baseline's run arguments, after checking that the code still matches it (the check also installs its overlay and curriculum schedule).

```python
_apply_frozen_config(args, training) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `training` | `ModuleType` | the `train_formulation` module, whose settings are checked and set |

**Returns** `Dict`

**Raises** `SystemExit`

**How it works**

With `--config`:

1. the learner must be one of the file's learners, and the options that would change the formulation
   are refused;
2. `baseline_config.check` installs the overlay named in the file with its stage schedule, compares the
   code with the frozen file (constants, reward, observation, stages, hyperparameters) and stops on any
   difference (`rl_policy_constants.md`, section 4);
3. the file's run arguments are applied (for baseline-v3: 10 workers, 2.5 M steps, validation every
   200,000 steps with 20 per class, safety layer off in training and both in validation, 15 % slow
   starts, checkpoints every 250,000 steps).

**Used by** [`resolve`](#training_options.resolve)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_options.py#L148"><code>static_dynamic_obstacles/src/training_options.py</code></a>, lines 148–166 (19 lines)</summary>

```python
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
```

</details>

**`_load_checkpoint`, `checkpoint_steps` and `_check_same_formulation`**

**Resume.** The run's own `config.json` decides the learner, seed, budget and evaluation settings; the
command line cannot change them. The recorded formulation switches and observation schema must match the
code, because the continued run would otherwise train on a different problem from the one it started on.
The latest checkpoint and its normalisation statistics are found by name.

<a id="training_options._load_checkpoint"></a>

#### `_load_checkpoint()`

The run's latest checkpoint; its recorded options replace those in `args`.

```python
_load_checkpoint(args, run_dir, training) -> Checkpoint
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `run_dir` | `Path` | folder of the run |
| `training` | `ModuleType` | the `train_formulation` module, whose settings are checked and set |

**Returns** `Checkpoint`

**Raises** `SystemExit`

**Used by** [`resolve`](#training_options.resolve)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_options.py#L169"><code>static_dynamic_obstacles/src/training_options.py</code></a>, lines 169–186 (18 lines)</summary>

```python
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
```

</details>

<a id="training_options.checkpoint_steps"></a>

#### `checkpoint_steps()`

The step counts of a run's checkpoints, `<algo>_<steps>_steps.zip`.

```python
checkpoint_steps(run_dir, algo) -> List[int]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `Path` | folder of the run |
| `algo` | `str` | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |

**Returns** `List[int]`

**Used by** [`train_asv._plan_resume`](#train_asv._plan_resume), [`_load_checkpoint`](#training_options._load_checkpoint)

<sub>Source: [`static_dynamic_obstacles/src/training_options.py`](../asv-lidar/static_dynamic_obstacles/src/training_options.py#L189), lines 189–192</sub>

```python
def checkpoint_steps(run_dir: Path, algo: str) -> List[int]:
    """The step counts of a run's checkpoints, `<algo>_<steps>_steps.zip`."""
    names = [path.name[len(algo) + 1:-len("_steps.zip")] for path in run_dir.glob(f"{algo}_*_steps.zip")]
    return sorted(int(name) for name in names if name.isdigit())
```

<a id="training_options._check_same_formulation"></a>

#### `_check_same_formulation()`

Stop a resume if the reward or the scenarios changed since the run started.

```python
_check_same_formulation(previous, switches) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `previous` | `Dict` | the run's `config.json` |
| `switches` | `Dict` | the present settings, from `formulation_switches()` |

**Raises** `SystemExit`

**Used by** [`_load_checkpoint`](#training_options._load_checkpoint)

<sub>Source: [`static_dynamic_obstacles/src/training_options.py`](../asv-lidar/static_dynamic_obstacles/src/training_options.py#L195), lines 195–204</sub>

```python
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
```

<a id="training_options._extend_budget"></a>

#### `_extend_budget()`

Raise the step budget.

```python
_extend_budget(args, previous) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `previous` | `Dict` | the run's `config.json` |

**Raises** `SystemExit`

**How it works**

With `--extend-to` the budget is raised and the **curriculum budget stays at the original budget** (the
smallest earlier budget if the run was extended before), so the stage boundaries do not move. Placed on
the new budget, the same step count would be a smaller fraction, and a resume point could fall back to an
earlier stage.

**Used by** [`_load_checkpoint`](#training_options._load_checkpoint)

<sub>Source: [`static_dynamic_obstacles/src/training_options.py`](../asv-lidar/static_dynamic_obstacles/src/training_options.py#L207), lines 207–217</sub>

```python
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
```

<a id="training_options._apply_train_to"></a>

#### `_apply_train_to()`

Set the step budget of a new run from `--train-to`.

```python
_apply_train_to(args) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | parsed command-line options |

**How it works**

**Train straight through.** `--train-to` on a new frozen run sets the budget to that many steps and
the curriculum budget to the frozen budget: the same curriculum timing as a run stopped and extended,
without the stop.

**Used by** [`resolve`](#training_options.resolve)

<sub>Source: [`static_dynamic_obstacles/src/training_options.py`](../asv-lidar/static_dynamic_obstacles/src/training_options.py#L220), lines 220–230</sub>

```python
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
```

### 4.5 The run record

<a id="train_formulation.formulation_switches"></a>

#### `formulation_switches()`

The settings of the reward and scenario draw that a resumed run must share.

```python
formulation_switches() -> Dict
```

**Returns** `Dict`

**How it works**

The settings the reward and the scenario draw depend on, compared on a resume.

**Used by** [`baseline_config.formulation`](rl_policy_constants.md#baseline_config.formulation), `finetune_field.main`, [`run_record`](#train_formulation.run_record)

<sub>Source: [`static_dynamic_obstacles/src/train_formulation.py`](../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L274), lines 274–284</sub>

```python
def formulation_switches() -> Dict:
    """The settings of the reward and scenario draw that a resumed run must share."""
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

<a id="train_formulation.run_record"></a>

#### `run_record()`

`config.json`: everything needed to repeat the run.

```python
run_record(run, hyperparameters) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` |  | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `hyperparameters` | `Dict` | settings passed to the learner's constructor |

**Returns** `Dict`

**How it works**

`config.json` records everything needed to reproduce or check the run: learner, seed, budget,
hyperparameters, safety-layer settings, the formulation switches, platform and commit, the frozen
config's identity and digest, the observation schema and size, the network (feature extractor, two
hidden layers of 256 ReLU units for actor and critic), the reward normalisation, the schedule and
selected constants. On a resume the existing record is kept and a resume entry is appended (and the new
budget, if extended).

**Used by** [`main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L293"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 293–333 (41 lines)</summary>

```python
def run_record(run, hyperparameters: Dict) -> Dict:
    """`config.json`: everything needed to repeat the run.  A resume keeps the first record
    and adds an entry to `resumes`."""
    args, baseline = run.args, run.baseline
    if run.checkpoint is not None:
        config = dict(run.checkpoint.config)
        entry = {"from_steps": run.checkpoint.steps, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "replay_buffer": "pending"}
        config.setdefault("resumes", []).append(entry)
        if args.extend_to:
            entry["extended_from"] = config.get("timesteps")
            config.update(timesteps=args.timesteps, curriculum_budget=args.curriculum_budget)
        return config
    return {
        "algorithm": ALGORITHMS[args.algo].__name__, "seed": args.seed, "timesteps": args.timesteps,
        "algo": args.algo, "num_envs": args.num_envs, "hyperparameters": hyperparameters,
        "torch_threads": args.torch_threads, "fixed_stage": args.fixed_stage,
        "train_supervisor": args.train_supervisor, "eval_supervisor": args.eval_supervisor,
        "eval_supervisor_override": args.eval_safety_override,
        "low_speed_start_frac": args.low_speed_start_frac,
        "eval_freq": args.eval_freq, "eval_per_class": args.eval_per_class,
        "curriculum_budget": args.curriculum_budget, "extra_evals": args.extra_evals,
        "r2_slowdown_test": cfg.R2_SLOWDOWN_TEST,
        "switches": formulation_switches(),
        "platform": platform_record(),
        "baseline_config": (None if baseline is None else
                            {"id": baseline["id"], "path": str(args.config),
                             "formulation_digest": baseline["formulation_digest"]}),
        "observation_schema": cfg.OBSERVATION_SCHEMA_VERSION,
        "observation_dim": sum(int(np.prod(box.shape)) for box in observation_space().spaces.values()),
        "init_model": str(args.init_model) if args.init_model else None,
        "handback_starts": (None if args.start_pool is None else
                            {"pool": str(args.start_pool), "share": args.start_share,
                             "min_stage": args.start_min_stage, "jitter": args.start_jitter == "on"}),
        "policy": {"features_extractor": "ASVFeaturesExtractor",
                   "net_arch": {"pi": HIDDEN_LAYERS, "vf": HIDDEN_LAYERS}, "activation": "ReLU"},
        "reward_normalisation": "VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10)",
        "scenario_schedule": STAGE_SCHEDULE, "propulsion_stage": PROPULSION_STAGE,
        "rpm_stage_params": curriculum.stage_params(PROPULSION_STAGE),
        "constants": {name: getattr(cfg, name) for name in RECORDED_CONSTANTS},
    }
```

</details>

**`platform_record` and `_git_state`**

The software versions, the machine, the commit the code came from and whether `src/` had uncommitted
changes. A run can then be reproduced, and runs split across machines can be checked for matching
versions.

<a id="training_support.platform_record"></a>

#### `platform_record()`

Software versions, machine and source commit, for the run's `config.json`.

```python
platform_record() -> Dict
```

**Returns** `Dict`

**Used by** `finetune_field.main`, [`train_formulation.run_record`](#train_formulation.run_record)

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L254), lines 254–263</sub>

```python
def platform_record() -> Dict:
    """Software versions, machine and source commit, for the run's `config.json`."""
    import sb3_contrib
    import stable_baselines3
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__, "numpy": np.__version__,
            "os": platform.platform(), "machine": platform.node(),
            "cpu_count": os.cpu_count(), "git": _git_state()}
```

<a id="training_support._git_state"></a>

#### `_git_state()`

The commit, and whether `src/` had uncommitted changes.

```python
_git_state() -> Dict
```

**Returns** `Dict`

**Used by** [`platform_record`](#training_support.platform_record)

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L266), lines 266–276</sub>

```python
def _git_state() -> Dict:
    """The commit, and whether `src/` had uncommitted changes."""
    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout
    try:
        changes = git("status", "--porcelain", "--", ".").splitlines()
        return {"head": git("rev-parse", "HEAD").strip(),
                "src_dirty": any("__pycache__" not in line for line in changes)}
    except Exception:
        return {"head": "unknown", "src_dirty": None}
```

### 4.6 The workers and the reward normalisation

<a id="train_formulation.make_training_env"></a>

#### `make_training_env()`

The parallel environments, monitored and with the reward normalised.

```python
make_training_env(run, gamma) -> VecNormalize
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` |  | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `gamma` | `float` | discount factor, used to normalise the reward |

**Returns** `VecNormalize`

**How it works**

The workers' seeds start at $100{,}000\,(\text{seed}+1)$, so seeds never share episodes. Each worker is a
separate process (`SubprocVecEnv`). The hand-back start pool, when used, is set per worker with its own seed.
The episode monitor writes `monitor.csv` (or `resume_<steps>.monitor.csv` on a resume).

`VecNormalize` scales **rewards only** (observations are already normalised by design). It divides
each reward by the running standard deviation of the discounted return and clips the result to ±10.
With returns of order $-300$ to $+100$, this keeps the critic's targets at a scale the network learns
well. The statistics are saved with each checkpoint and restored on a resume, so the scaling continues
where it stopped.

**Used by** [`main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L216"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 216–243 (28 lines)</summary>

```python
def make_training_env(run, gamma: float) -> VecNormalize:
    """The parallel environments, monitored and with the reward normalised."""
    args, checkpoint = run.args, run.checkpoint
    base_seed = 100_000 * (args.seed + 1)
    overlay = baseline_config.overlay_module(run.baseline) if run.baseline else False
    vec_env = SubprocVecEnv([
        make_env(rank, base_seed, stage_at(STAGE_SCHEDULE, 0.0), cfg.VESSEL_RANDOMISATION_SCALE,
                 torch_threads=1 if args.torch_threads else 0,
                 supervisor=args.train_supervisor == "on",
                 low_speed_start_frac=args.low_speed_start_frac,
                 r2_slowdown_test=args.r2_slowdown_test, overlay=overlay)
        for rank in range(args.num_envs)])
    if args.start_pool is not None:
        for rank in range(args.num_envs):
            vec_env.env_method("set_start_pool", str(args.start_pool), args.start_share, args.start_min_stage,
                               args.start_jitter == "on", seed=base_seed + 7_000 + rank, indices=[rank])
        print(f"[HANDBACK] {args.start_share:.0%} of episodes from stage {args.start_min_stage} start "
              f"from {args.start_pool}", flush=True)
    monitor = "monitor.csv" if checkpoint is None else f"resume_{checkpoint.steps}.monitor.csv"
    vec_env = RetryingVecMonitor(vec_env, filename=str(run.run_dir / monitor),
                                 info_keywords=("reached_goal", "collided", "scenario_class"))

    statistics = checkpoint.vecnormalize if checkpoint else args.init_vecnormalize
    if statistics:
        vec_env = VecNormalize.load(str(statistics), vec_env)
        vec_env.training = vec_env.norm_reward = True
        return vec_env
    return VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=gamma)
```

</details>

<a id="training_support.make_env"></a>

#### `make_env()`

The function that builds one worker's environment, in the worker's own process.

```python
make_env(
    rank, seed, stage, randomisation, torch_threads=0, supervisor=True,
    low_speed_start_frac=0.0, r2_slowdown_test=None, overlay=False) -> Callable[[], ASVLidarEnv]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rank` | `int` |  | number of the worker, added to the seed |
| `seed` | `int` |  | seed of the random numbers |
| `stage` | `int` |  | curriculum stage at the start |
| `randomisation` |  |  | spread of the randomised vessel; None for the identified vessel |
| `torch_threads` | `int` | `0` | threads of PyTorch in the worker; 0 leaves the default |
| `supervisor` | `bool` | `True` | run the emergency stop during training |
| `low_speed_start_frac` | `float` | `0.0` | share of episodes that start at low speed |
| `r2_slowdown_test` | `Optional[str]` | `None` | variant of the slow-down test in the give-way term; None keeps the default |
| `overlay` |  | `False` | name of the formulation overlay to install; True takes `formulation_v3` |

**Returns** `Callable[[], ASVLidarEnv]`

**How it works**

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

**Used by** `finetune_field.main`, [`train_formulation.make_training_env`](#train_formulation.make_training_env)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L44"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 44–65 (22 lines)</summary>

```python
def make_env(rank: int, seed: int, stage: int, randomisation, torch_threads: int = 0,
             supervisor: bool = True, low_speed_start_frac: float = 0.0,
             r2_slowdown_test: Optional[str] = None, overlay=False) -> Callable[[], ASVLidarEnv]:
    """The function that builds one worker's environment, in the worker's own process.

    `supervisor` runs the emergency stop during training; `overlay` names the formulation
    overlay to install first (True: `formulation_v3`).
    """
    def build() -> ASVLidarEnv:
        if overlay:
            importlib.import_module("formulation_v3" if overlay is True else str(overlay)).apply(cfg)
        if torch_threads:
            import torch
            torch.set_num_threads(torch_threads)
        if r2_slowdown_test:
            cfg.R2_SLOWDOWN_TEST = r2_slowdown_test
        curriculum.apply_stage(curriculum.PROPULSION_STAGE)
        env = ASVLidarEnv(render_mode=None, scenario_stage=stage, vessel_randomisation=randomisation,
                          emergency_stop=supervisor, low_speed_start_frac=low_speed_start_frac)
        env.reset(seed=seed + rank)
        return env
    return build
```

</details>

<a id="training_support.RetryingVecMonitor"></a>

#### `class RetryingVecMonitor`

`VecMonitor` that keeps training when OneDrive briefly locks `monitor.csv`.

**How it works**

Records each finished episode (return `r`, length `l`, time `t`, and whether it reached the goal,
collided, and its scenario class) to `monitor.csv`. It differs from Stable-Baselines3's `VecMonitor` only
in surviving a locked file: the run folder was inside OneDrive, whose sync client briefly locks files it
uploads, and one early run died on such a lock at 1.91 M steps. The parent class runs with its writer
removed, then each row is written with up to five retries.

**Used by** `finetune_field.main`, [`train_formulation.make_training_env`](#train_formulation.make_training_env)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L92"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 92–114 (23 lines)</summary>

```python
class RetryingVecMonitor(VecMonitor):
    """`VecMonitor` that keeps training when OneDrive briefly locks `monitor.csv`."""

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
                row = {key: episode[key] for key in ("r", "l", "t")}
                row.update({key: infos[i][key] for key in self.info_keywords})
                for attempt in range(5):
                    try:
                        writer.write_row(row)
                        break
                    except PermissionError:
                        time.sleep(0.2 * (attempt + 1))
        return obs, rewards, dones, infos
```

</details>

### 4.7 The model

<a id="train_formulation.new_model"></a>

#### `new_model()`

Create an untrained model, or load `--init-model` (PPO only).

```python
new_model(args, vec_env, hyperparameters)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `vec_env` |  | the parallel training environments |
| `hyperparameters` | `Dict` | settings passed to the learner's constructor |

**Returns** the model

**Raises** `SystemExit`

**How it works**

- **SAC, TQC, TD3**: `MultiInputPolicy` with the project's feature extractor (`ASVFeaturesExtractor`) and
  256×256 ReLU layers for the actor and each critic.
- **RecurrentPPO**: the LSTM policy with the same extractor and layers.
- **PPO**: a fresh policy, or a fine-tune from a saved model (`--init-model`, with today's
  hyperparameters).

All run on the CPU: the networks are small and the time goes into the simulation.

**Used by** [`main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L163"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 163–183 (21 lines)</summary>

```python
def new_model(args, vec_env, hyperparameters: Dict):
    tensorboard = str(args.runs_dir / "tensorboard")
    if args.init_model:
        if args.algo != "ppo":
            raise SystemExit("--init-model is PPO-only")
        current = {name: value for name, value in PPO_HYPERPARAMS.items()
                   if name not in ("n_steps", "clip_range")}
        return PPO.load(str(args.init_model), env=vec_env, device="cpu", seed=args.seed,
                        tensorboard_log=tensorboard, custom_objects=current)

    critic = "qf" if args.algo in OFF_POLICY else "vf"
    policy_kwargs = {"features_extractor_class": ASVFeaturesExtractor, "activation_fn": nn.ReLU,
                     "net_arch": {"pi": HIDDEN_LAYERS, critic: HIDDEN_LAYERS},
                     **{"tqc": TQC_POLICY, "recurrent_ppo": RECURRENT_PPO_POLICY}.get(args.algo, {})}
    if args.algo == "td3":
        hyperparameters = dict(hyperparameters, action_noise=NormalActionNoise(
            mean=np.zeros(2), sigma=TD3_ACTION_NOISE_SIGMA * np.ones(2)))
    policy = "MultiInputLstmPolicy" if args.algo == "recurrent_ppo" else "MultiInputPolicy"
    return ALGORITHMS[args.algo](policy, vec_env, verbose=1, seed=args.seed, device="cpu",
                                 tensorboard_log=tensorboard, policy_kwargs=policy_kwargs,
                                 **hyperparameters)
```

</details>

<a id="train_formulation.resumed_model"></a>

#### `resumed_model()`

The checkpoint's model with its replay buffer, and what happened to the buffer.

```python
resumed_model(run, vec_env, hyperparameters)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` |  | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |
| `vec_env` |  | the parallel training environments |
| `hyperparameters` | `Dict` | settings passed to the learner's constructor |

**Returns** the model and a line about its replay buffer (`n/a` for PPO and RecurrentPPO)

**Raises** `SystemExit`

**How it works**

The checkpoint is loaded. For an off-policy learner the replay buffer is restored (automatically from the
saved one, from a given file, or not at all). Without a buffer, learning pauses for the usual 10,000 steps
while the buffer refills, instead of training on a nearly empty buffer. The outcome is recorded in the
resume entry.

**Used by** [`main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L186"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 186–210 (25 lines)</summary>

```python
def resumed_model(run, vec_env, hyperparameters: Dict):
    """The checkpoint's model with its replay buffer, and what happened to the buffer."""
    args, checkpoint = run.args, run.checkpoint
    model = ALGORITHMS[args.algo].load(str(checkpoint.model), env=vec_env, device="cpu",
                                       tensorboard_log=str(args.runs_dir / "tensorboard"))
    if args.algo not in OFF_POLICY:
        return model, "n/a"

    buffer = None
    if args.replay_buffer == "auto":
        buffer = find_replay_buffer(run.run_dir, args.algo, checkpoint.steps)
    elif args.replay_buffer != "none":
        buffer = Path(args.replay_buffer)
        if not buffer.exists():
            raise SystemExit(f"replay buffer not found: {buffer}")
    if buffer is not None:
        model.load_replay_buffer(str(buffer))
        status = f"restored ({buffer})"
    else:                                      # collect new transitions before updating again
        refill = int(hyperparameters["learning_starts"])
        model.learning_starts = model.num_timesteps + refill
        reason = "not loaded (--replay-buffer none)" if args.replay_buffer == "none" else "missing"
        status = f"{reason} -- refilled {refill:,} steps before updating"
    print(f"[RESUME] replay buffer {status}", flush=True)
    return model, status
```

</details>

### 4.8 The callbacks and the curriculum

<a id="train_formulation.make_callbacks"></a>

#### `make_callbacks()`

Curriculum, checkpoints, replay buffer and evaluation.

```python
make_callbacks(run) -> CallbackList
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `run` | the run as planned (`Plan`) or as settled (`RunOptions`): folder, options, checkpoint |

**Returns** `CallbackList`

**How it works**

The curriculum, the model checkpoints (with the normalisation statistics), the replay-buffer checkpoints
and the validation. The validation callback depends on the formulation:

- **baseline-v3** (a formulation with an overlay): `FieldEvalCallback` with the 120 decoupled episodes
  plus `formulation_v3.field_development_set()`, the 150 coupled episodes. Selection is on the score
  over all 270;
- otherwise: `FormulationEvalCallback` with the decoupled set only.

**Used by** [`main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/train_formulation.py#L246"><code>static_dynamic_obstacles/src/train_formulation.py</code></a>, lines 246–268 (23 lines)</summary>

```python
def make_callbacks(run) -> CallbackList:
    """Curriculum, checkpoints, replay buffer and evaluation."""
    args, resume_steps = run.args, run.checkpoint.steps if run.checkpoint else None
    save_freq = max(args.checkpoint_every // args.num_envs, 1)
    callbacks = [
        ScenarioStageCallback(STAGE_SCHEDULE, args.curriculum_budget or args.timesteps,
                              run.run_dir / "curriculum.json", resume=resume_steps is not None),
        CheckpointCallback(save_freq=save_freq, save_path=str(run.run_dir), name_prefix=args.algo,
                           save_vecnormalize=True)]
    if args.algo in OFF_POLICY:
        callbacks.append(ReplayBufferCheckpoint(run.run_dir, args.algo, save_freq))

    modes = ("off", "on") if args.eval_supervisor == "both" else (args.eval_supervisor,)
    if run.baseline and "overlay" in run.baseline["formulation"]:
        import formulation_v3
        evaluation = FieldEvalCallback(run.run_dir, args.eval_freq, args.eval_freq, modes, args.algo,
                                       args.eval_per_class, coupled_set=formulation_v3.field_development_set,
                                       resume_from=resume_steps)
    else:
        evaluation = FormulationEvalCallback(run.run_dir, args.eval_freq, args.eval_per_class,
                                             supervisor_modes=modes, resume_from=resume_steps, algo=args.algo)
    evaluation.extra_evals = [step for step in args.extra_evals if step > (resume_steps or -1)]
    return CallbackList([*callbacks, evaluation])
```

</details>

<a id="training_support.stage_at"></a>

#### `stage_at()`

The curriculum stage at a fraction of the step budget.

```python
stage_at(schedule, fraction) -> int
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `schedule` | `Sequence[Tuple[float, int]]` | curriculum: pairs (fraction of the budget, stage) |
| `fraction` | `float` | steps done divided by the step budget |

**Returns** `int`

**How it works**

The stage at a given fraction of the budget: the last schedule entry whose start fraction has been
reached. With baseline-v3's schedule and a 2.5 M curriculum budget the stages start at

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| from (M steps) | 0 | 0.16 | 0.36 | 0.64 | 1.00 | 1.50 | 2.00 |

**Used by** [`train_formulation.make_training_env`](#train_formulation.make_training_env), `ScenarioStageCallback._update_stage`

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L120), lines 120–126</sub>

```python
def stage_at(schedule: Sequence[Tuple[float, int]], fraction: float) -> int:
    """The curriculum stage at a fraction of the step budget."""
    stage = schedule[0][1]
    for start, value in schedule:
        if fraction >= start:
            stage = value
    return stage
```

<a id="training_support.ScenarioStageCallback"></a>

#### `class ScenarioStageCallback`

Moves every worker to the next curriculum stage when its share of `budget` is reached, and records the changes in `log_path`.

```python
class ScenarioStageCallback(schedule, budget, log_path, resume=False)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `schedule` |  |  | curriculum: pairs (fraction of the budget, stage) |
| `budget` | `int` |  | steps the schedule refers to |
| `log_path` | `Path` |  | JSON file with the stage changes |
| `resume` | `bool` | `False` | keep the changes already recorded |

**How it works**

At the start of training and after every step, the callback computes the stage for the current step
count and, when it changes, tells every worker (`set_scenario_stage`) and appends the switch to
`curriculum.json`. The division uses the curriculum budget, so an extended run stays in stage 7. On a
resume, the earlier switches are read back so the file keeps the whole history.

**Used by** [`train_formulation.make_callbacks`](#train_formulation.make_callbacks)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L129"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 129–156 (28 lines)</summary>

```python
class ScenarioStageCallback(BaseCallback):
    """Moves every worker to the next curriculum stage when its share of `budget` is reached,
    and records the changes in `log_path`."""

    def __init__(self, schedule, budget: int, log_path: Path, resume: bool = False):
        super().__init__(0)
        self.schedule, self.budget, self.log_path = schedule, int(budget), Path(log_path)
        self.stage = None
        self.transitions: List[Dict] = []
        if resume and self.log_path.exists():
            self.transitions = json.loads(self.log_path.read_text())

    def _on_training_start(self) -> None:
        self._update_stage()

    def _on_step(self) -> bool:
        self._update_stage()
        return True

    def _update_stage(self) -> None:
        stage = stage_at(self.schedule, self.num_timesteps / max(self.budget, 1))
        if stage == self.stage:
            return
        self.training_env.env_method("set_scenario_stage", stage)
        self.stage = stage
        self.transitions.append({"timesteps": int(self.num_timesteps), "stage": stage})
        print(f"[CURRICULUM] t={self.num_timesteps:,} -> scenario stage {stage}", flush=True)
        write_json(self.log_path, self.transitions)
```

</details>

### 4.9 Replay buffers

An off-policy learner stores past transitions in a replay buffer, about 0.58 GB at 1 M transitions,
too large for the repository. Buffers go to a folder beside it (`asv_replay_buffers`, or the
`ASV_REPLAY_BUFFER_DIR` environment variable). A buffer exists so that a resumed run continues on the
same data; a resume without it is a different experiment. Saving is skipped when less than 3 GB is free.

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L30), lines 30–33</sub>

```python
REPO_ROOT = Path(__file__).resolve().parents[3]
REPLAY_BUFFER_DIR = Path(os.environ.get("ASV_REPLAY_BUFFER_DIR",
                                        str(REPO_ROOT.parent / "asv_replay_buffers")))
REPLAY_BUFFER_MIN_FREE_GB = 3.0
```

**`replay_buffer_path`, `best_replay_buffer_path` and `find_replay_buffer`**

Buffer names: one per checkpoint step count, and one for the best model without a step count, so the
pruning of old checkpoint buffers (which matches `*_steps.pkl`) leaves it alone. Older runs kept their
buffer inside the run folder, which is searched second.

<a id="training_support.replay_buffer_path"></a>

#### `replay_buffer_path()`

File name of the buffer saved with a checkpoint.

```python
replay_buffer_path(run_dir, algo, steps, base=None) -> Path
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_dir` | `Path` |  | folder of the run |
| `algo` | `str` |  | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `steps` | `int` |  | training steps done at the checkpoint |
| `base` | `Optional[Path]` | `None` | folder of the replay buffers; None takes `REPLAY_BUFFER_DIR`, outside the repository |

**Returns** `Path`

**Used by** [`find_replay_buffer`](#training_support.find_replay_buffer), `ReplayBufferCheckpoint.save`

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L162), lines 162–163</sub>

```python
def replay_buffer_path(run_dir: Path, algo: str, steps: int, base: Optional[Path] = None) -> Path:
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_{int(steps)}_steps.pkl"
```

<a id="training_support.best_replay_buffer_path"></a>

#### `best_replay_buffer_path()`

The buffer saved with `best_model.zip`.

```python
best_replay_buffer_path(run_dir, algo, base=None) -> Path
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_dir` | `Path` |  | folder of the run |
| `algo` | `str` |  | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `base` | `Optional[Path]` | `None` | folder of the replay buffers; None takes `REPLAY_BUFFER_DIR`, outside the repository |

**Returns** `Path`

**Used by** `finetune_field.main`, [`clean_replay_buffers`](#training_support.clean_replay_buffers), [`validation.FormulationEvalCallback._save_best_model`](#validation.FormulationEvalCallback._save_best_model)

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L166), lines 166–168</sub>

```python
def best_replay_buffer_path(run_dir: Path, algo: str, base: Optional[Path] = None) -> Path:
    """The buffer saved with `best_model.zip`."""
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_best.pkl"
```

<a id="training_support.find_replay_buffer"></a>

#### `find_replay_buffer()`

The buffer saved at a checkpoint: outside the repository, or in the run folder.

```python
find_replay_buffer(run_dir, algo, steps) -> Optional[Path]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `Path` | folder of the run |
| `algo` | `str` | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `steps` | `int` | training steps done at the checkpoint |

**Returns** `Optional[Path]`

**Used by** [`train_asv._plan_resume`](#train_asv._plan_resume), [`train_formulation.resumed_model`](#train_formulation.resumed_model)

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L171), lines 171–174</sub>

```python
def find_replay_buffer(run_dir: Path, algo: str, steps: int) -> Optional[Path]:
    """The buffer saved at a checkpoint: outside the repository, or in the run folder."""
    path = replay_buffer_path(run_dir, algo, steps)
    return next((p for p in (path, Path(run_dir) / path.name) if p.exists()), None)
```

<a id="training_support.save_replay_buffer"></a>

#### `save_replay_buffer()`

Write the buffer under a temporary name, then rename it.

```python
save_replay_buffer(model, target) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model` |  | trained policy (Stable-Baselines3 model) |
| `target` | `Path` | file to write |

**Returns** `bool` – whether the buffer was saved

**How it works**

The buffer is written under a temporary name and then renamed, so a crash never leaves a half-written
file under the real name.

**Used by** `ReplayBufferCheckpoint.save`, [`validation.FormulationEvalCallback._save_best_model`](#validation.FormulationEvalCallback._save_best_model)

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L177), lines 177–188</sub>

```python
def save_replay_buffer(model, target: Path) -> bool:
    """Write the buffer under a temporary name, then rename it.  Skipped when the disk is
    nearly full."""
    target.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target.parent).free / 1e9
    if free_gb < REPLAY_BUFFER_MIN_FREE_GB:
        print(f"[BUFFER] {free_gb:.1f} GB free -- {target.name} NOT saved", flush=True)
        return False
    partial = target.with_name(target.stem + ".partial.pkl")
    model.save_replay_buffer(str(partial))
    _retry_locked(lambda: os.replace(partial, target))
    return True
```

<a id="training_support.ReplayBufferCheckpoint"></a>

#### `class ReplayBufferCheckpoint`

Saves the replay buffer with each model checkpoint, keeping only the latest.

```python
class ReplayBufferCheckpoint(run_dir, algo, save_freq, base=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_dir` | `Path` |  | folder of the run |
| `algo` | `str` |  | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `save_freq` | `int` |  | calls of the callback between two saves |
| `base` | `Optional[Path]` | `None` | folder of the replay buffers; None takes `REPLAY_BUFFER_DIR`, outside the repository |

**How it works**

A callback that saves the buffer at the same interval as the model checkpoints and deletes the
older checkpoint buffers of the run, keeping only the latest. `n_calls` counts vectorised steps, so the
interval is the checkpoint interval divided by the number of workers.

**Used by** `finetune_field.main`, [`train_formulation.make_callbacks`](#train_formulation.make_callbacks)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L191"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 191–213 (23 lines)</summary>

```python
class ReplayBufferCheckpoint(BaseCallback):
    """Saves the replay buffer with each model checkpoint, keeping only the latest."""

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
                _delete(old)
        return target
```

</details>

<a id="training_support.clean_replay_buffers"></a>

#### `clean_replay_buffers()`

After training: delete the run's buffers except those asked for.

```python
clean_replay_buffers(run_dir, algo, keep_final, keep_best) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `Path` | folder of the run |
| `algo` | `str` | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `keep_final` | `bool` | keep the newest checkpoint's buffer, so training can go on |
| `keep_best` | `bool` | keep the best model's buffer |

**How it works**

After a run finishes, the buffer at the last checkpoint is kept (so the run can be extended later); the
buffer of the best model is not kept by default (`KEEP_FINAL_BUFFER`, `KEEP_BEST_BUFFER`, section 4.2).

**Used by** [`train_formulation.main`](#train_formulation.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L216"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 216–232 (17 lines)</summary>

```python
def clean_replay_buffers(run_dir: Path, algo: str, keep_final: bool, keep_best: bool) -> None:
    """After training: delete the run's buffers except those asked for."""
    folder = REPLAY_BUFFER_DIR / run_dir.name
    if not folder.exists():
        return
    keep = {best_replay_buffer_path(run_dir, algo)} if keep_best else set()
    checkpoints = sorted(folder.glob(f"{algo}_replay_buffer_*_steps.pkl"), key=lambda p: p.stat().st_mtime)
    if keep_final and checkpoints:
        keep.add(checkpoints[-1])
        print(f"[BUFFER] kept {checkpoints[-1].name} so training can be continued", flush=True)
    for path in folder.glob("*.pkl"):
        if path not in keep:
            _delete(path)
    try:
        folder.rmdir()              # only when it is empty
    except OSError:
        pass
```

</details>

<a id="training_support._retry_locked"></a>

#### `_retry_locked()`

Repeat a file operation while OneDrive holds the file.

```python
_retry_locked(action, attempts=30, wait_s=2.0) -> bool
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `action` | `Callable[[], None]` |  | the file operation |
| `attempts` | `int` | `30` | number of tries |
| `wait_s` | `float` | `2.0` | pause between two tries [s] |

**Returns** `bool` – whether the operation succeeded

**How it works**

Retries a file operation for up to a minute while OneDrive holds the file.

**Used by** [`save_replay_buffer`](#training_support.save_replay_buffer), `_delete`

<sub>Source: [`static_dynamic_obstacles/src/training_support.py`](../asv-lidar/static_dynamic_obstacles/src/training_support.py#L239), lines 239–248</sub>

```python
def _retry_locked(action: Callable[[], None], attempts: int = 30, wait_s: float = 2.0) -> bool:
    """Repeat a file operation while OneDrive holds the file."""
    for _ in range(attempts):
        try:
            action()
            return True
        except PermissionError:
            time.sleep(wait_s)
    print("[BUFFER] a replay-buffer file stayed locked; left in place", flush=True)
    return False
```

### 4.10 Validation and checkpoint selection (`validation.py`)

The six encounter classes of the decoupled validation set, and the five COLREGs violation parts counted
in evaluation (`port`: turning the wrong way while giving way; `bow`: crossing ahead of the target;
`side`: passing on the wrong side; `hold`: not holding course and speed while being overtaken; `r8`:
action too late or too small; see `rl_policy_reward.md`, section 6).

<sub>Source: [`static_dynamic_obstacles/src/validation.py`](../asv-lidar/static_dynamic_obstacles/src/validation.py#L27), lines 27–29</sub>

```python
EVAL_CLASSES = ("head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target")
COLREGS_PARTS = ("port", "bow", "side", "hold", "r8")
EVAL_SEED = 900_000                    # scenario i runs with seed EVAL_SEED + i
```

<a id="validation.development_set"></a>

#### `development_set()`

The decoupled validation scenarios: `per_class` of each encounter type, stage 5.

```python
development_set(per_class) -> List
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `per_class` | `int` | scenarios of each encounter type |

**Returns** `List`

**How it works**

`per_class` scenarios of each of the six classes from the generator at stage 5, in the validation seed
namespace. Scenario $k$ of class $c$ uses seed index $10{,}000\,(c+1) + k$, with $c$ from 0; draws the
generator rejects are skipped, so the set is the first `per_class` valid draws. The set is the same every
time it is built. With `per_class = 20` it has 120 episodes.

**Used by** [`FormulationEvalCallback.__init__`](#validation.FormulationEvalCallback.__init__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L32"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 32–46 (15 lines)</summary>

```python
def development_set(per_class: int) -> List:
    """The decoupled validation scenarios: `per_class` of each encounter type, stage 5."""
    generator = scenarios.ScenarioGenerator(stage=5, seed_namespace="development")
    selected = []
    for number, encounter in enumerate(EVAL_CLASSES, start=1):
        found = 0
        for index in range(50 * per_class):
            if found == per_class:
                break
            built = generator.sample(scenarios.seed_for("development", 10_000 * number + index),
                                     encounter_class=encounter)
            if built is not None:
                selected.append(built)
                found += 1
    return selected
```

</details>

<a id="training_support.EpisodeActor"></a>

#### `class EpisodeActor`

Deterministic actions of a trained policy; call `reset()` at each episode start.

```python
class EpisodeActor(model)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `model` | trained policy (Stable-Baselines3 model) |

**How it works**

Evaluation uses the policy's deterministic action (the mean of its action distribution, without
sampling). RecurrentPPO carries an LSTM memory: calling `predict` without passing the memory back would
reset it every step and evaluate a different policy from the one trained. `EpisodeActor` carries the
memory through an episode and marks the first step as an episode start. For the other learners it is a
plain deterministic `predict`.

**Used by** [`validation.run_eval_episode`](#validation.run_eval_episode)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/training_support.py#L68"><code>static_dynamic_obstacles/src/training_support.py</code></a>, lines 68–89 (22 lines)</summary>

```python
class EpisodeActor:
    """Deterministic actions of a trained policy; call `reset()` at each episode start.

    RecurrentPPO's memory is carried from step to step.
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

</details>

<a id="validation.run_eval_episode"></a>

#### `run_eval_episode()`

One episode, as a row of `eval_episodes.csv`.

```python
run_eval_episode(model, env, built, seed) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model` |  | trained policy (Stable-Baselines3 model) |
| `env` | `ASVLidarEnv` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |

**Returns** `Dict`

**How it works**

Runs one episode with the deterministic policy and returns one row: the outcome, the return, the
COLREGs penalty summed over the episode, the frames with each violation part, the frames with a target
inside the ship domain, the emergency stops, the mean cross-track error, the closest range to any
target, and the mean and largest speed. The scenario's drawn geometry (DCPA and crossing angle) is kept
in the row so results can be split by it. **A collision is counted before a goal**: a step that reaches
the goal and collides is paid as a collision by the reward, and the outcome follows the reward.

**Used by** [`FormulationEvalCallback._evaluate`](#validation.FormulationEvalCallback._evaluate)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L49"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 49–84 (36 lines)</summary>

```python
def run_eval_episode(model, env: ASVLidarEnv, built, seed: int) -> Dict:
    """One episode, as a row of `eval_episodes.csv`."""
    obs, _ = env.reset(seed=seed, options={"generated": built})
    actor = EpisodeActor(model)
    episode_return = colregs_integral = 0.0
    violation_frames = defaultdict(int)
    domain_frames = 0
    speeds, track_errors = [], []
    min_range = float("inf")
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(actor(obs))
        done = terminated or truncated
        episode_return += float(reward)
        colregs_integral += float(info["reward/weighted/col"])
        speeds.append(float(info["speed_mps"]))
        track_errors.append(abs(float(info["cross_track_error"])))
        for part in COLREGS_PARTS:
            violation_frames[part] += int(info.get(f"colregs/v_{part}", 0.0) > 0.0)
        domain_frames += int(info["reward/term/dom"] < 0.0)
        for target in env.targets:
            min_range = min(min_range, float(np.hypot(target.x - env.asv_x, target.y - env.asv_y)))

    # A step can both reach the goal and collide; it counts as a collision.
    outcome = (f"collision:{info['collision_kind']}" if info["collided"] else
               "goal" if info["reached_goal"] else "timeout")
    return {"class": built.encounter_class, "width": float(built.nominal_width),
            "dcpa_m": float(getattr(built, "dcpa_m", 0.0)),
            "ct_deg": float(getattr(built, "ct_deg", 0.0)),
            "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
            "outcome": outcome, "steps": len(speeds), "return": episode_return,
            "colregs_integral": colregs_integral,
            **{f"frames_v_{part}": violation_frames[part] for part in COLREGS_PARTS},
            "domain_intrusion_frames": domain_frames, "estops": int(info["estop/events"]),
            "mean_abs_cte": float(np.mean(track_errors)), "min_target_range": min_range,
            "mean_speed": float(np.mean(speeds)), "max_speed": float(np.max(speeds))}
```

</details>

The rates of a list of rows, and the **selection score**

$$S = \text{goal rate} - 2 \times \text{collision rate},$$

which weighs a collision twice a missed goal.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L87"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 87–110 (24 lines)</summary>

```python
def goal_rate(rows: List[Dict]) -> float:
    return sum(row["outcome"] == "goal" for row in rows) / max(len(rows), 1)


def collision_rate(rows: List[Dict], kind: str = "") -> float:
    """Share of episodes ending in a collision, of one kind when `kind` is given."""
    return sum(row["outcome"].startswith(f"collision:{kind}") for row in rows) / max(len(rows), 1)


def timeout_rate(rows: List[Dict]) -> float:
    return sum(row["outcome"] == "timeout" for row in rows) / max(len(rows), 1)


def mean_of(rows: List[Dict], column: str) -> float:
    return float(np.mean([row[column] for row in rows]))


def intervention_rate(rows: List[Dict]) -> float:
    """Share of episodes in which the emergency stop acted."""
    return float(np.mean([row["estops"] > 0 for row in rows]))


def selection_score(summary: Dict) -> float:
    return summary["goal_rate"] - 2.0 * summary["collision_rate"]
```

</details>

<a id="validation.FormulationEvalCallback.__init__"></a>

#### `FormulationEvalCallback.__init__()`

Build the validation set and the evaluation environment.

```python
FormulationEvalCallback.__init__(
    run_dir, eval_freq, per_class, supervisor_modes=('on',), resume_from=None, algo='ppo')
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_dir` | `Path` |  | folder of the run |
| `eval_freq` | `int` |  | steps between two evaluations |
| `per_class` | `int` |  | scenarios of each encounter type |
| `supervisor_modes` |  | `('on',)` | safety layer during the evaluation: `off`, `on` or both |
| `resume_from` | `Optional[int]` | `None` | steps of the checkpoint a resumed run starts from; None for a new run |
| `algo` | `str` | `'ppo'` | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |

**How it works**

Builds the validation set once, a separate evaluation environment at the nominal hull, and the
bookkeeping: the best score so far, the next evaluation step, the history and any extra one-off
evaluation points.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L120"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 120–137 (18 lines)</summary>

```python
def __init__(self, run_dir: Path, eval_freq: int, per_class: int, supervisor_modes=("on",),
             resume_from: Optional[int] = None, algo: str = "ppo"):
    super().__init__(0)
    self.run_dir, self.algo = Path(run_dir), str(algo)
    self.summary_path = self.run_dir / "eval_summary.json"
    self.episodes_path = self.run_dir / "eval_episodes.csv"
    self.scenarios = development_set(per_class)
    self.supervisor_modes = tuple(supervisor_modes)
    self.selection_mode = "off" if "off" in self.supervisor_modes else self.supervisor_modes[0]
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)
    self.env = ASVLidarEnv(render_mode=None)
    self.best = -np.inf
    self.history: List[Dict] = []
    self.eval_freq = self.next_eval = int(eval_freq)
    self.extra_evals: List[int] = []            # further evaluation steps, sorted
    self.resume_from = resume_from
    if resume_from is not None:
        self._restore(int(resume_from))
```

</details>

<a id="validation.FormulationEvalCallback._restore"></a>

#### `FormulationEvalCallback._restore()`

Keep the evaluations up to the checkpoint; the resumed run repeats the later ones.

```python
FormulationEvalCallback._restore(steps) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `steps` | `int` | training steps done at the checkpoint |

**How it works**

On a resume, evaluations after the checkpoint are dropped from `eval_summary.json` and
`eval_episodes.csv` (the resumed run redoes them), the best score is recomputed from what remains, and
the next evaluation is set to the first multiple of the interval after the checkpoint.

**Used by** [`FormulationEvalCallback.__init__`](#validation.FormulationEvalCallback.__init__)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L139"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 139–156 (18 lines)</summary>

```python
def _restore(self, steps: int) -> None:
    """Keep the evaluations up to the checkpoint; the resumed run repeats the later ones."""
    if self.summary_path.exists():
        history = json.loads(self.summary_path.read_text())
        self.history = [entry for entry in history if int(entry["timesteps"]) <= steps]
        write_json(self.summary_path, self.history)
    self.best = max((selection_score(entry) for entry in self.history
                     if entry.get("supervisor", self.selection_mode) == self.selection_mode),
                    default=-np.inf)
    if self.episodes_path.exists():
        with open(self.episodes_path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            with open(self.episodes_path, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(row for row in rows if int(float(row["timesteps"])) <= steps)
    self.next_eval = (steps // self.eval_freq + 1) * self.eval_freq
```

</details>

**`_on_step` and `_on_training_end`**

Evaluates every `eval_freq` steps, and at the extra points (such as 2.5 M); an extra point that
coincides with a regular one is covered by it. A last evaluation runs when training ends.

<a id="validation.FormulationEvalCallback._on_step"></a>

#### `FormulationEvalCallback._on_step()`

Evaluate when the next evaluation is due.

```python
FormulationEvalCallback._on_step() -> bool
```

**Returns** `bool` – True, so that training goes on

<sub>Source: [`static_dynamic_obstacles/src/validation.py`](../asv-lidar/static_dynamic_obstacles/src/validation.py#L158), lines 158–167</sub>

```python
def _on_step(self) -> bool:
    due = self.num_timesteps >= self.next_eval
    if due:
        self.next_eval += self.eval_freq
    while self.extra_evals and self.extra_evals[0] <= self.num_timesteps:
        self.extra_evals.pop(0)
        due = True
    if due:
        self._evaluate()
    return True
```

<a id="validation.FormulationEvalCallback._on_training_end"></a>

#### `FormulationEvalCallback._on_training_end()`

Evaluate the final model.

```python
FormulationEvalCallback._on_training_end() -> None
```

<sub>Source: [`static_dynamic_obstacles/src/validation.py`](../asv-lidar/static_dynamic_obstacles/src/validation.py#L169), lines 169–170</sub>

```python
def _on_training_end(self) -> None:
    self._evaluate()
```

<a id="validation.FormulationEvalCallback._evaluate"></a>

#### `FormulationEvalCallback._evaluate()`

Run the validation set and keep the model if it is the best so far.

```python
FormulationEvalCallback._evaluate() -> None
```

**How it works**

For each requested safety-layer mode, runs every validation episode with evaluation seed $900{,}000 + i$
(the same per episode at every evaluation), then summarises, records and reports. Selection uses the
"off" pass when it is evaluated; a score that beats the best saves the model.

**Used by** [`FormulationEvalCallback._on_step`](#validation.FormulationEvalCallback._on_step), [`FormulationEvalCallback._on_training_end`](#validation.FormulationEvalCallback._on_training_end)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L172"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 172–184 (13 lines)</summary>

```python
def _evaluate(self) -> None:
    for mode in self.supervisor_modes:
        started = time.time()
        self.env.estop_enabled = (mode == "on")
        rows = [dict(run_eval_episode(self.model, self.env, built, EVAL_SEED + i),
                     **self._labels(i, built, mode))
                for i, built in enumerate(self.scenarios)]
        summary = self._summarise(rows, mode, started)
        self._record(rows, summary)
        if mode == self.selection_mode and selection_score(summary) > self.best:
            self.best = selection_score(summary)
            self._save_best_model()
        print(self._report(summary), flush=True)
```

</details>

<a id="validation.FormulationEvalCallback._summarise"></a>

#### `FormulationEvalCallback._summarise()`

Reduce the episodes to rates and means.

```python
FormulationEvalCallback._summarise(rows, mode, started) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rows` | `List[Dict]` | one dictionary per evaluated episode |
| `mode` | `str` | safety layer `on` or `off` |
| `started` | `float` | time the evaluation began [s], for its duration |

**Returns** `Dict`

**How it works**

The rates (goal, collision, time-out, collision by kind), the mean return and COLREGs penalty, the
emergency stops and the **intervention rate**, the share of episodes in which the safety layer acted,
overall and per class.

**Used by** [`FormulationEvalCallback._evaluate`](#validation.FormulationEvalCallback._evaluate)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L209"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 209–227 (19 lines)</summary>

```python
def _summarise(self, rows: List[Dict], mode: str, started: float) -> Dict:
    summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": len(rows),
               "goal_rate": goal_rate(rows), "collision_rate": collision_rate(rows),
               "timeout_rate": timeout_rate(rows),
               "mean_return": mean_of(rows, "return"),
               "mean_colregs_integral": mean_of(rows, "colregs_integral"),
               "estops_per_episode": mean_of(rows, "estops"),
               "intervention_rate": intervention_rate(rows),
               "eval_wall_s": round(time.time() - started, 1)}
    for kind in ("boundary", "obstacle", "target"):
        summary[f"collision_{kind}"] = collision_rate(rows, kind)
    for encounter in EVAL_CLASSES:
        group = [row for row in rows if row["class"] == encounter]
        if group:
            summary[f"{encounter}/goal"] = goal_rate(group)
            summary[f"{encounter}/collision"] = collision_rate(group)
            summary[f"{encounter}/colregs"] = mean_of(group, "colregs_integral")
            summary[f"{encounter}/intervention"] = intervention_rate(group)
    return summary
```

</details>

<a id="validation.FormulationEvalCallback._record"></a>

#### `FormulationEvalCallback._record()`

Write the summary and the episodes to the run folder.

```python
FormulationEvalCallback._record(rows, summary) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rows` | `List[Dict]` | one dictionary per evaluated episode |
| `summary` | `Dict` | the evaluation's rates and means by name |

**How it works**

Appends the summary to `eval_summary.json` and every episode row to `eval_episodes.csv`, and logs the
numbers to TensorBoard.

**Used by** [`FormulationEvalCallback._evaluate`](#validation.FormulationEvalCallback._evaluate)

<sub>Source: [`static_dynamic_obstacles/src/validation.py`](../asv-lidar/static_dynamic_obstacles/src/validation.py#L186), lines 186–197</sub>

```python
def _record(self, rows: List[Dict], summary: Dict) -> None:
    self.history.append(summary)
    write_json(self.summary_path, self.history)
    new_file = not self.episodes_path.exists()
    with open(self.episodes_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["timesteps", *rows[0]])
        if new_file:
            writer.writeheader()
        writer.writerows({"timesteps": int(self.num_timesteps), **row} for row in rows)
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            self.logger.record(f"eval_supervisor_{summary['supervisor']}/{key}", value)
```

<a id="validation.FormulationEvalCallback._save_best_model"></a>

#### `FormulationEvalCallback._save_best_model()`

Save the model with its normalisation and replay buffer.

```python
FormulationEvalCallback._save_best_model() -> None
```

**How it works**

Saves `best_model.zip` with its normalisation statistics and, for off-policy learners, its replay buffer.

**Used by** [`FormulationEvalCallback._evaluate`](#validation.FormulationEvalCallback._evaluate)

<sub>Source: [`static_dynamic_obstacles/src/validation.py`](../asv-lidar/static_dynamic_obstacles/src/validation.py#L199), lines 199–203</sub>

```python
def _save_best_model(self) -> None:
    self.model.save(self.run_dir / "best_model.zip")
    self.training_env.save(str(self.run_dir / "best_vecnormalize.pkl"))
    if getattr(self.model, "replay_buffer", None) is not None:
        save_replay_buffer(self.model, best_replay_buffer_path(self.run_dir, self.algo))
```

<a id="validation.FieldEvalCallback"></a>

#### `class FieldEvalCallback`

The decoupled and the coupled validation scenarios: selected on together, reported apart (`dev/*`, `field/*`).

```python
class FieldEvalCallback(
    run_dir, eval_freq, start_steps, supervisor_modes, algo, per_class, coupled_set=None,
    resume_from=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run_dir` | `Path` |  | folder of the run |
| `eval_freq` | `int` |  | steps between two evaluations |
| `start_steps` | `int` |  | steps at the start of a fine-tuning run, where its first evaluation is made |
| `supervisor_modes` |  |  | safety layer during the evaluation: `off`, `on` or both |
| `algo` | `str` |  | the learner: `ppo`, `recurrent_ppo`, `sac`, `tqc` or `td3` |
| `per_class` | `int` |  | scenarios of each encounter type |
| `coupled_set` |  | `None` | function that builds the coupled scenarios; None takes `field_training.validation_set` |
| `resume_from` | `Optional[int]` | `None` | steps of the checkpoint a resumed run starts from; None for a new run |

**How it works**

A subclass whose scenario list is the decoupled set followed by a coupled set (`coupled_set`, or
`field_training.validation_set` by default); `n_decoupled` marks the boundary. Each row is tagged with its
set (`dev` for decoupled, `field` for coupled) and case identifier. The summary reports the rates over all
episodes and over each part, and the coupled goal rate per encounter. **The selection score is computed
over all episodes together**, so a checkpoint has to do well on both families. For a fine-tune the start
model is evaluated first and stays best unless beaten.

**Used by** `finetune_field.main`, [`train_formulation.make_callbacks`](#train_formulation.make_callbacks)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/validation.py#L237"><code>static_dynamic_obstacles/src/validation.py</code></a>, lines 237–282 (46 lines)</summary>

```python
class FieldEvalCallback(FormulationEvalCallback):
    """The decoupled and the coupled validation scenarios: selected on together, reported
    apart (`dev/*`, `field/*`).

    `coupled_set` builds the coupled scenarios (default `field_training.validation_set`).
    """

    def __init__(self, run_dir: Path, eval_freq: int, start_steps: int, supervisor_modes, algo: str,
                 per_class: int, coupled_set=None, resume_from: Optional[int] = None):
        super().__init__(run_dir, eval_freq, per_class, supervisor_modes=supervisor_modes, algo=algo,
                         resume_from=resume_from)
        import field_training
        self.groups = ("NT", *field_training.ENCOUNTER_CODES)
        self.n_decoupled = len(self.scenarios)
        print("[FIELD] building the field evaluation scenarios ...", flush=True)
        self.scenarios = [*self.scenarios, *(coupled_set or field_training.validation_set)()]
        if resume_from is None:
            self.next_eval = int(start_steps)       # a fine-tune evaluates its start model first

    def _labels(self, index: int, built, mode: str) -> Dict:
        return {"supervisor": mode, "set": "dev" if index < self.n_decoupled else "field",
                "case_id": getattr(built, "case_id", "")}

    def _summarise(self, rows: List[Dict], mode: str, started: float) -> Dict:
        decoupled, coupled = rows[:self.n_decoupled], rows[self.n_decoupled:]
        summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": len(rows),
                   "goal_rate": goal_rate(rows), "collision_rate": collision_rate(rows),
                   "timeout_rate": timeout_rate(rows),
                   "dev/goal": goal_rate(decoupled), "dev/collision": collision_rate(decoupled),
                   "field/goal": goal_rate(coupled), "field/collision": collision_rate(coupled),
                   "mean_return": mean_of(rows, "return"),
                   "intervention_rate": intervention_rate(rows),
                   "eval_wall_s": round(time.time() - started, 1)}
        for code in self.groups:                    # case IDs are <set>-<code>-<...>
            group = [row for row in coupled if row["case_id"].split("-")[1:2] == [code]]
            if group:
                summary[f"field/{code}/goal"] = goal_rate(group)
        return summary

    def _report(self, summary: Dict) -> str:
        by_group = " ".join(f"{code} {summary[f'field/{code}/goal']:.2f}" for code in self.groups
                            if f"field/{code}/goal" in summary)
        return (f"[EVAL] t={self.num_timesteps:,} safety {summary['supervisor']} "
                f"goal {summary['goal_rate']:.2f} "
                f"collision {summary['collision_rate']:.2f} | dev goal {summary['dev/goal']:.2f} "
                f"| field goal {summary['field/goal']:.2f} ({by_group}) ({summary['eval_wall_s']} s)")
```

</details>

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/formulation_v3.py#L27"><code>static_dynamic_obstacles/src/formulation_v3.py</code></a>, lines 27–55 (29 lines)</summary>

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

</details>

<a id="formulation_v3.stages"></a>

### `stages()`

v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built on v2's stage 5).

```python
stages(cfg) -> Dict[int, dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `cfg` | the `constants` module |

**Returns** `Dict[int, dict]`

**How it works**

Copies v2's stages, then merges the overrides: stage 5 is edited, and stages 6 and 7 are built on v2's
stage 5 plus their overrides.

**Used by** [`apply`](#formulation_v3.apply)

<sub>Source: [`static_dynamic_obstacles/src/formulation_v3.py`](../asv-lidar/static_dynamic_obstacles/src/formulation_v3.py#L58), lines 58–65</sub>

```python
def stages(cfg) -> Dict[int, dict]:
    """v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built
    on v2's stage 5)."""
    out = copy.deepcopy(cfg.CURRICULUM_STAGES)
    stage5_base = copy.deepcopy(out[5])
    for k, extra in STAGE_OVERRIDES.items():
        out[k] = {**(copy.deepcopy(out.get(k, stage5_base))), **copy.deepcopy(extra)}
    return out
```

<a id="formulation_v3.apply"></a>

### `apply()`

Install the overlay in this process's `constants` module (idempotent).

```python
apply(cfg) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `cfg` | the `constants` module |

**How it works**

Installs the stages and the schedule in this process's `constants` module. It is idempotent: a second
call does nothing.

**Used by** `baseline_config.snapshot`

<sub>Source: [`static_dynamic_obstacles/src/formulation_v3.py`](../asv-lidar/static_dynamic_obstacles/src/formulation_v3.py#L68), lines 68–76</sub>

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

<a id="formulation_v3.snapshot"></a>

### `snapshot()`

What the frozen config records for the overlay (digest-bearing).

```python
snapshot() -> dict
```

**Returns** `dict`

**How it works**

The overlay's parameters as recorded in the frozen config. They enter the formulation digest, so a
changed overlay is detected by `baseline_config.check`.

**Used by** `baseline_config.snapshot`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/formulation_v3.py#L79"><code>static_dynamic_obstacles/src/formulation_v3.py</code></a>, lines 79–91 (13 lines)</summary>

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

</details>

<a id="formulation_v3.field_development_set"></a>

### `field_development_set()`

The v3 field development set (150 episodes; see the module docstring).

```python
field_development_set() -> List
```

**Returns** `List`

**How it works**

The **coupled half of the validation set**, 150 episodes: 20 without a target, and for each of the five
encounters 20 with a constant-velocity target and 6 with a varying-speed one. Block $b$, item $i$ uses
seed $360{,}000 + 1{,}000\,b + 20\,i$, a range no other set uses; items with $i \bmod 10 < 3$ (45 in all)
are near-field-layout draws. Every episode passes the space-time check. Case identifiers have the form
`DV3-<encounter>-<CV|VS>-<nn>`.

**Used by** [`test_asv.validation_set`](rl_policy_evaluation.md#test_asv.validation_set)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/formulation_v3.py#L94"><code>static_dynamic_obstacles/src/formulation_v3.py</code></a>, lines 94–112 (19 lines)</summary>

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

</details>

---

## 6. `field_training.py`: the coupled scenario family

The module builds coupled scenarios: a straight leg across the basin, three 1 m panels in one of the
arrangements of the published field experiments, and an encounter generated with the panels in place.
They supply the experience the decoupled curriculum lacked: in the published field layouts, 90 % of
encounters happen within 3 m of a panel.

### 6.1 Parameters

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

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L31"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 31–58 (28 lines)</summary>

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

</details>

### 6.2 Layouts

<a id="field_training.sample_layout"></a>

#### `sample_layout()`

One field layout, or None if this draw failed a check.

```python
sample_layout(rng, straight=False) -> Optional[dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `straight` | `bool` | `False` | put the goal straight ahead of the start |

**Returns** `Optional[dict]`

**How it works**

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

**Used by** [`sample`](#field_training.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L121"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 121–148 (28 lines)</summary>

```python
def sample_layout(rng, straight: bool = False) -> Optional[dict]:
    """One field layout, or None if this draw failed a check.  `straight` puts the goal straight ahead
    of the start."""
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

</details>

<a id="field_training._checked"></a>

#### `_checked()`

Walls, panel gaps, not a near-duplicate, an A* route: the layout, or None.

```python
_checked(start, goal, centres, motif) -> Optional[dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `start` | start of the path (x, y) [m] |
| `goal` | end of the path (x, y) [m] |
| `centres` | centres of the three panels, (x, y) [m] |
| `motif` | name of the panel arrangement, kept with the layout |

**Returns** `Optional[dict]`

**How it works**

Rejects a layout when a panel is too close to a wall (with extra room at the start and goal ends), two
panels overlap or are closer than the gap, it nearly duplicates a published layout, or no A* route
leads from start to goal around the panels (`feasibility.layout_feasible`). Otherwise returns the
layout with the panels as square polygons.

**Used by** [`sample_near_layout`](#field_training.sample_near_layout), [`sample_layout`](#field_training.sample_layout)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L102"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 102–118 (17 lines)</summary>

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

</details>

### 6.3 Near-layout draws

<a id="field_training.layout_distance"></a>

#### `layout_distance()`

How far a layout is from deployment layout `lay`: the largest leg-end offset or panel mismatch (each deployment panel to the nearest panel).

```python
layout_distance(start, goal, centres, lay) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `start` | start of the path (x, y) [m] |
| `goal` | end of the path (x, y) [m] |
| `centres` | centres of the three panels, (x, y) [m] |
| `lay` | a deployment layout: `start`, `goal` and `panels` |

**Returns** `float` – the distance [m]

**How it works**

The distance between a layout and a published layout: the larger of the leg-end offsets and of the
panel mismatches (each published panel to the nearest drawn panel).

**Used by** [`sample_near_layout`](#field_training.sample_near_layout)

<sub>Source: [`static_dynamic_obstacles/src/field_training.py`](../asv-lidar/static_dynamic_obstacles/src/field_training.py#L66), lines 66–70</sub>

```python
def layout_distance(start, goal, centres, lay) -> float:
    """How far a layout is from deployment layout `lay`: the largest leg-end
    offset or panel mismatch (each deployment panel to the nearest panel)."""
    ends = max(np.hypot(*np.subtract(start, lay["start"])), np.hypot(*np.subtract(goal, lay["goal"])))
    return float(max(ends, max(min(np.hypot(*np.subtract(c, q)) for q in centres) for c in lay["panels"])))
```

<a id="field_training._near_deployment_layout"></a>

#### `_near_deployment_layout()`

Is the layout almost the same as a published one?

```python
_near_deployment_layout(start, goal, panels) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `start` | start of the path (x, y) [m] |
| `goal` | end of the path (x, y) [m] |
| `panels` | centres of the three panels, (x, y) [m] |

**Returns** `bool`

**How it works**

True when both leg ends and all three panels lie within `EXCLUDE_M` of one published layout: a
near-duplicate.

**Used by** [`_checked`](#field_training._checked)

<sub>Source: [`static_dynamic_obstacles/src/field_training.py`](../asv-lidar/static_dynamic_obstacles/src/field_training.py#L73), lines 73–80</sub>

```python
def _near_deployment_layout(start, goal, panels) -> bool:
    for layout in p2.LAYOUTS.values():
        if (np.hypot(*(np.subtract(start, layout["start"]))) > EXCLUDE_M
                or np.hypot(*(np.subtract(goal, layout["goal"]))) > EXCLUDE_M):
            continue
        if all(min(np.hypot(*(np.subtract(c, q))) for q in panels) <= EXCLUDE_M for c in layout["panels"]):
            return True
    return False
```

<a id="field_training.sample_near_layout"></a>

#### `sample_near_layout()`

One layout close to a deployment layout (see the module docstring), or None if this draw failed a check.

```python
sample_near_layout(rng) -> Optional[dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `rng` | random number generator (`numpy.random.Generator`) |

**Returns** `Optional[dict]`

**How it works**

Random coupled layouts rarely fall close to a published layout (0.4 % within 1.5 m). A near draw takes a
published layout, moves each leg end up to 0.75 m along $x$ and each panel 0.4–1.5 m in a random
direction, and keeps the result only if its distance from the original is 1.0–2.0 m: similar to the
field layouts, never one of them.

**Used by** [`sample`](#field_training.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L83"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 83–99 (17 lines)</summary>

```python
def sample_near_layout(rng) -> Optional[dict]:
    """One layout close to a deployment layout (see the module docstring), or
    None if this draw failed a check."""
    key = str(rng.choice(sorted(p2.LAYOUTS)))
    layout = p2.LAYOUTS[key]
    max_dx = 20.0 * math.tan(math.radians(MAX_SLANT_DEG))
    xs = float(np.clip(layout["start"][0] + rng.uniform(-NEAR_END_SHIFT_M, NEAR_END_SHIFT_M), *LEG_X_RANGE))
    xg = float(np.clip(layout["goal"][0] + rng.uniform(-NEAR_END_SHIFT_M, NEAR_END_SHIFT_M), *LEG_X_RANGE))
    xg = float(np.clip(xg, xs - max_dx, xs + max_dx))
    start, goal = (xs, float(cfg.BASIN_START_Y)), (xg, float(cfg.BASIN_GOAL_Y))
    centres = []
    for c in layout["panels"]:
        r, a = rng.uniform(*NEAR_PANEL_SHIFT_M), rng.uniform(0.0, 2.0 * math.pi)
        centres.append((float(c[0] + r * math.cos(a)), float(c[1] + r * math.sin(a))))
    if not NEAR_DISTANCE_M[0] <= layout_distance(start, goal, centres, layout) <= NEAR_DISTANCE_M[1]:
        return None
    return _checked(start, goal, centres, f"near-{key}")
```

</details>

### 6.4 Target checks

<a id="field_training._straight_clearance"></a>

#### `_straight_clearance()`

Panel clearance of a target that keeps its heading and stops at the wall box.

```python
_straight_clearance(built, panels, horizon_s) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `panels` |  | static panels, each a list of corners (x, y) [m] |
| `horizon_s` | `float` | time simulated [s] |

**Returns** `float` – the smallest clearance [m]

**How it works**

The smallest distance between a constant-heading target hull and the panels along its track (in 0.5 s
steps), until the hull leaves the wall box where field targets stop.

**Used by** [`sample`](#field_training.sample)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L151"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 151–165 (15 lines)</summary>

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

</details>

<a id="field_training._inside_box"></a>

#### `_inside_box()`

Does the target start with its whole hull inside the wall box?

```python
_inside_box(built) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `built` | the generated episode (`Scenario`) |

**Returns** `bool`

**How it works**

True when the target hull starts inside the wall box.

**Used by** [`sample`](#field_training.sample)

<sub>Source: [`static_dynamic_obstacles/src/field_training.py`](../asv-lidar/static_dynamic_obstacles/src/field_training.py#L168), lines 168–171</sub>

```python
def _inside_box(built) -> bool:
    box = p2.stop_box()
    xs, ys = zip(*tgt.hull_polygon(*map(float, built.target_spawn), built.target_heading))
    return box[0] <= min(xs) and max(xs) <= box[1] and box[2] <= min(ys) and max(ys) <= box[3]
```

### 6.5 `sample()`: one coupled scenario

<a id="field_training.sample"></a>

#### `sample()`

One field scenario.

```python
sample(
    rng, namespace='training', generator=None, encounter=None, varying=None, seed_fn=None,
    weights=None, varying_share=None, solvable_only=False, near_share=0.0, near=None,
    straight=False, straight_share=None) -> scn.Scenario
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `namespace` | `str` | `'training'` | seed range: `training`, `validation` or `development`, ... |
| `generator` | `Optional[scn.ScenarioGenerator]` | `None` | the scenario generator; None makes one for stage 5 |
| `encounter` | `Optional[str]` | `None` | encounter code to draw, `NT` for no target; None draws it at random |
| `varying` | `Optional[bool]` | `None` | whether the target changes speed; None draws it at random |
| `seed_fn` |  | `None` | function giving the k-th generator seed; None draws seeds inside `namespace` |
| `weights` | `Optional[Dict[str, float]]` | `None` | weight of `NT` and of each encounter code |
| `varying_share` | `Optional[float]` | `None` | share of targets that change speed; None takes `P_VARYING_SPEED` |
| `solvable_only` | `bool` | `False` | repeat a draw for which no trajectory to the goal exists |
| `near_share` | `float` | `0.0` | share of layouts drawn close to the deployment layouts |
| `near` | `Optional[bool]` | `None` | force (True) or exclude (False) such a layout; None uses the share |
| `straight` | `bool` | `False` | put the goal straight ahead of the start |
| `straight_share` | `Optional[float]` | `None` | share of the other layouts with a straight path |

**Returns** `scn.Scenario`

**How it works**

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

**Used by** [`env_scenarios.ScenarioMixin.set_field_mix`](rl_policy_env.md#env_scenarios.ScenarioMixin.set_field_mix), [`env_scenarios.ScenarioMixin._draw_scenario`](rl_policy_env.md#env_scenarios.ScenarioMixin._draw_scenario), [`validation_set`](#field_training.validation_set), [`formulation_v3.field_development_set`](#formulation_v3.field_development_set), `test_set_builder._fs_episode`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L174"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 174–249 (76 lines)</summary>

```python
def sample(rng, namespace: str = "training", generator: Optional[scn.ScenarioGenerator] = None,
           encounter: Optional[str] = None, varying: Optional[bool] = None,
           seed_fn=None, weights: Optional[Dict[str, float]] = None,
           varying_share: Optional[float] = None, solvable_only: bool = False,
           near_share: float = 0.0, near: Optional[bool] = None,
           straight: bool = False, straight_share: Optional[float] = None) -> scn.Scenario:
    """One field scenario.

    encounter, varying   fix the draw (validation set); otherwise they are drawn
    weights              weights over "NT" (no target) and the encounter codes
    seed_fn(k)           k-th seed of the generator; by default drawn inside `namespace`
    varying_share        replaces `P_VARYING_SPEED`
    solvable_only        repeats a draw that has no collision-free trajectory (`feasibility_st.py`)
    near_share, near     share of near layouts, or force one
    """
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

</details>

### 6.6 `validation_set()`

<a id="field_training.validation_set"></a>

#### `validation_set()`

The fixed field validation set: `VALIDATION_NO_TARGET` no-target layouts and `VALIDATION_PER_ENCOUNTER` constant-velocity scenarios of each encounter, each on its own layout, from seeds `VALIDATION_SEED_BASE`+ (disjoint from training, development, the frozen suite and the Paper 2 set).

```python
validation_set() -> List[scn.Scenario]
```

**Returns** `List[scn.Scenario]`

**How it works**

A fixed coupled set of 155 episodes (30 without a target and 25 constant-velocity episodes per
encounter) from seeds 350,000 and up, used by the baseline-v2 fine-tunes of section 7. Baseline-v3 runs
use `formulation_v3.field_development_set` instead.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_training.py#L253"><code>static_dynamic_obstacles/src/field_training.py</code></a>, lines 253–269 (17 lines)</summary>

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

</details>

---

## 7. `finetune_field.py`: fine-tuning

The script fine-tuned baseline-v2 runs from 2 M to 3 M steps with coupled layouts mixed in, before
baseline-v3 moved those layouts into the curriculum. The deployed policy did not come from it. It uses the
validation callback of section 4.10.

<a id="finetune_field.EntropyBoost"></a>

### `class EntropyBoost`

Raise SAC's exploration at the start of a fine-tuning run.

```python
class EntropyBoost(initial_ent_coef, target_entropy, steps)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `initial_ent_coef` | `float` | entropy coefficient at the start |
| `target_entropy` | `float` | entropy target during the boost |
| `steps` | `int` | length of the boost in training steps |

**How it works**

For the second fine-tune: after 2 M steps SAC's entropy coefficient had decayed to about 0.0025, so the
policy barely explored the manoeuvres the coupled layouts need. The callback raises the coefficient and
the entropy target for a number of steps, then restores the target; automatic tuning brings the
coefficient back down.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/finetune_field.py#L44"><code>static_dynamic_obstacles/src/finetune_field.py</code></a>, lines 44–73 (30 lines)</summary>

```python
class EntropyBoost(BaseCallback):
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

</details>

Reads the fine-tune specification (`configs/finetune_field_v*.json`) and the source run, checks the code
against the source's frozen formulation, and finds the start model, its normalisation statistics and,
for SAC or TQC, its replay buffer (from the final model, the best model or a named checkpoint).

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/finetune_field.py#L85"><code>static_dynamic_obstacles/src/finetune_field.py</code></a>, lines 85–130 (46 lines)</summary>

```python
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="source", type=Path, required=True, help="the baseline-v2 run folder")
    ap.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    ap.add_argument("--smoke", action="store_true", help="4,096 steps into a _smoke folder, no evaluation")
    args = ap.parse_args()
    support.disable_efficiency_mode()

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
        buffer = support.best_replay_buffer_path(source, algo) if algo in tf.OFF_POLICY else None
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

</details>

Creates a new run folder beside the source (the source is never changed), records the specification,
starts the workers, installs the fine-tune's stage or coupled-layout mix in every worker, loads the
model, statistics and buffer, and restores the buffer.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/finetune_field.py#L132"><code>static_dynamic_obstacles/src/finetune_field.py</code></a>, lines 132–194 (63 lines)</summary>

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
          "switches": tf.formulation_switches(), "platform": support.platform_record(),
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
vec = SubprocVecEnv([support.make_env(i, base_seed, start_stage, cfg.VESSEL_RANDOMISATION_SCALE,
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
vec = support.RetryingVecMonitor(vec, filename=str(run_dir / "monitor.csv"),
                            info_keywords=("reached_goal", "collided", "scenario_class"))
vec = VecNormalize.load(str(start_vecnorm), vec)
vec.training, vec.norm_reward = True, True

model = tf.ALGORITHMS[algo].load(str(start_model), env=vec, device="cpu",
                                 tensorboard_log=str(ROOT / "runs" / "tensorboard"))
if buffer is not None:
    model.load_replay_buffer(str(buffer))
    print(f"[FINETUNE] replay buffer restored ({buffer.name}, {model.replay_buffer.size():,} transitions)", flush=True)
```

</details>

Checkpoints, buffer checkpoints, the optional entropy boost and the coupled validation, then training
for the remaining steps.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/finetune_field.py#L195"><code>static_dynamic_obstacles/src/finetune_field.py</code></a>, lines 195–221 (27 lines)</summary>

```python
every = max(int(spec["checkpoint_every"]) // num_envs, 1)
callbacks = [CheckpointCallback(save_freq=every, save_path=str(run_dir), name_prefix=algo,
                                save_vecnormalize=True)]
if algo in tf.OFF_POLICY:
    callbacks.append(support.ReplayBufferCheckpoint(run_dir, algo, every))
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
                           int(previous.get("eval_per_class", 20)), coupled_set=extra_set)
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

</details>

---

## 8. What a run folder holds

`runs/<algo>_formulation_seed<N>_bl3/`:

| File | Content |
| --- | --- |
| `config.json` | the run record (section 4.5), with one entry per resume |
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

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/src/train_asv.py`**

| Name | Purpose |
| --- | --- |
| [`parse_args()`](#train_asv.parse_args) | The command-line options, checked by `argparse`. |
| [`plan()`](#train_asv.plan) | The run a request asks for; stops on an inconsistent request. |
| [`_plan_new()`](#train_asv._plan_new) | Complete the plan of a new run: its budget and the matching options. |
| [`_plan_resume()`](#train_asv._plan_resume) | Complete the plan of a continued run: checkpoint, budget and replay buffer. |
| [`main()`](#train_asv.main) | Start or continue one training run with the settings of the paper. |
| [`_note()`](#train_asv._note) | Print a line and add it to `results/train_seed.log`. |
| [`_keep_budget_model()`](#train_asv._keep_budget_model) | Keep the model at the frozen budget as `final_model_2500000.zip`. |
| [`_print_next_steps()`](#train_asv._print_next_steps) | Print the commands that evaluate the finished run. |

**`static_dynamic_obstacles/src/training_process.py`**

| Name | Purpose |
| --- | --- |
| [`pin_to_cpus()`](#training_process.pin_to_cpus) | When `training` (the `train_formulation` module) starts its workers, pin them to `worker_cpus`, and this process to `learner_cpus` at AboveNormal priority. |
| [`class ConsoleLog`](#training_process.ConsoleLog) | Copies the console output to a file while the `with` block runs. |
| [`class _Tee`](#training_process._Tee) | A stream that writes to the console and to a file. |
| [`running_trainings()`](#training_process.running_trainings) | Run directories that other processes are training now. |
| [`run_name()`](#training_process.run_name) | The run directory a training command line works on; None for another program. |

**`static_dynamic_obstacles/src/train_formulation.py`**

| Name | Purpose |
| --- | --- |
| [`main()`](#train_formulation.main) | Set up the workers, the learner and the callbacks, then train. |
| [`learner_hyperparameters()`](#train_formulation.learner_hyperparameters) | The settings of the chosen learner. |
| [`formulation_switches()`](#train_formulation.formulation_switches) | The settings of the reward and scenario draw that a resumed run must share. |
| [`run_record()`](#train_formulation.run_record) | `config.json`: everything needed to repeat the run. |
| [`make_training_env()`](#train_formulation.make_training_env) | The parallel environments, monitored and with the reward normalised. |
| [`new_model()`](#train_formulation.new_model) | Create an untrained model, or load `--init-model` (PPO only). |
| [`resumed_model()`](#train_formulation.resumed_model) | The checkpoint's model with its replay buffer, and what happened to the buffer. |
| [`make_callbacks()`](#train_formulation.make_callbacks) | Curriculum, checkpoints, replay buffer and evaluation. |

**`static_dynamic_obstacles/src/training_support.py`**

| Name | Purpose |
| --- | --- |
| [`disable_efficiency_mode()`](#training_support.disable_efficiency_mode) | Keep Windows from moving this process to the slow cores when it runs in the background (measured on TQC: 14 steps/s against 4-5). |
| [`platform_record()`](#training_support.platform_record) | Software versions, machine and source commit, for the run's `config.json`. |
| [`_git_state()`](#training_support._git_state) | The commit, and whether `src/` had uncommitted changes. |
| [`make_env()`](#training_support.make_env) | The function that builds one worker's environment, in the worker's own process. |
| [`class RetryingVecMonitor`](#training_support.RetryingVecMonitor) | `VecMonitor` that keeps training when OneDrive briefly locks `monitor.csv`. |
| [`stage_at()`](#training_support.stage_at) | The curriculum stage at a fraction of the step budget. |
| [`class ScenarioStageCallback`](#training_support.ScenarioStageCallback) | Moves every worker to the next curriculum stage when its share of `budget` is reached, and records the changes in `log_path`. |
| [`replay_buffer_path()`](#training_support.replay_buffer_path) | File name of the buffer saved with a checkpoint. |
| [`best_replay_buffer_path()`](#training_support.best_replay_buffer_path) | The buffer saved with `best_model.zip`. |
| [`find_replay_buffer()`](#training_support.find_replay_buffer) | The buffer saved at a checkpoint: outside the repository, or in the run folder. |
| [`save_replay_buffer()`](#training_support.save_replay_buffer) | Write the buffer under a temporary name, then rename it. |
| [`class ReplayBufferCheckpoint`](#training_support.ReplayBufferCheckpoint) | Saves the replay buffer with each model checkpoint, keeping only the latest. |
| [`clean_replay_buffers()`](#training_support.clean_replay_buffers) | After training: delete the run's buffers except those asked for. |
| [`_retry_locked()`](#training_support._retry_locked) | Repeat a file operation while OneDrive holds the file. |
| [`class EpisodeActor`](#training_support.EpisodeActor) | Deterministic actions of a trained policy; call `reset()` at each episode start. |

**`static_dynamic_obstacles/src/training_options.py`**

| Name | Purpose |
| --- | --- |
| [`parse_args()`](#training_options.parse_args) | The command-line options, checked by `argparse`. |
| [`resolve()`](#training_options.resolve) | Settle the options of a new or resumed run. |
| [`_apply_frozen_config()`](#training_options._apply_frozen_config) | Install the frozen baseline's run arguments, after checking that the code still matches it (the check also installs its overlay and curriculum schedule). |
| [`_load_checkpoint()`](#training_options._load_checkpoint) | The run's latest checkpoint; its recorded options replace those in `args`. |
| [`checkpoint_steps()`](#training_options.checkpoint_steps) | The step counts of a run's checkpoints, `<algo>_<steps>_steps.zip`. |
| [`_check_same_formulation()`](#training_options._check_same_formulation) | Stop a resume if the reward or the scenarios changed since the run started. |
| [`_extend_budget()`](#training_options._extend_budget) | Raise the step budget. |
| [`_apply_train_to()`](#training_options._apply_train_to) | Set the step budget of a new run from `--train-to`. |

**`static_dynamic_obstacles/src/validation.py`**

| Name | Purpose |
| --- | --- |
| [`development_set()`](#validation.development_set) | The decoupled validation scenarios: `per_class` of each encounter type, stage 5. |
| [`run_eval_episode()`](#validation.run_eval_episode) | One episode, as a row of `eval_episodes.csv`. |
| [`FormulationEvalCallback.__init__()`](#validation.FormulationEvalCallback.__init__) | Build the validation set and the evaluation environment. |
| [`FormulationEvalCallback._restore()`](#validation.FormulationEvalCallback._restore) | Keep the evaluations up to the checkpoint; the resumed run repeats the later ones. |
| [`FormulationEvalCallback._on_step()`](#validation.FormulationEvalCallback._on_step) | Evaluate when the next evaluation is due. |
| [`FormulationEvalCallback._on_training_end()`](#validation.FormulationEvalCallback._on_training_end) | Evaluate the final model. |
| [`FormulationEvalCallback._evaluate()`](#validation.FormulationEvalCallback._evaluate) | Run the validation set and keep the model if it is the best so far. |
| [`FormulationEvalCallback._summarise()`](#validation.FormulationEvalCallback._summarise) | Reduce the episodes to rates and means. |
| [`FormulationEvalCallback._record()`](#validation.FormulationEvalCallback._record) | Write the summary and the episodes to the run folder. |
| [`FormulationEvalCallback._save_best_model()`](#validation.FormulationEvalCallback._save_best_model) | Save the model with its normalisation and replay buffer. |
| [`class FieldEvalCallback`](#validation.FieldEvalCallback) | The decoupled and the coupled validation scenarios: selected on together, reported apart (`dev/*`, `field/*`). |

**`static_dynamic_obstacles/src/formulation_v3.py`**

| Name | Purpose |
| --- | --- |
| [`stages()`](#formulation_v3.stages) | v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built on v2's stage 5). |
| [`apply()`](#formulation_v3.apply) | Install the overlay in this process's `constants` module (idempotent). |
| [`snapshot()`](#formulation_v3.snapshot) | What the frozen config records for the overlay (digest-bearing). |
| [`field_development_set()`](#formulation_v3.field_development_set) | The v3 field development set (150 episodes; see the module docstring). |

**`static_dynamic_obstacles/src/field_training.py`**

| Name | Purpose |
| --- | --- |
| [`sample_layout()`](#field_training.sample_layout) | One field layout, or None if this draw failed a check. |
| [`_checked()`](#field_training._checked) | Walls, panel gaps, not a near-duplicate, an A* route: the layout, or None. |
| [`layout_distance()`](#field_training.layout_distance) | How far a layout is from deployment layout `lay`: the largest leg-end offset or panel mismatch (each deployment panel to the nearest panel). |
| [`_near_deployment_layout()`](#field_training._near_deployment_layout) | Is the layout almost the same as a published one? |
| [`sample_near_layout()`](#field_training.sample_near_layout) | One layout close to a deployment layout (see the module docstring), or None if this draw failed a check. |
| [`_straight_clearance()`](#field_training._straight_clearance) | Panel clearance of a target that keeps its heading and stops at the wall box. |
| [`_inside_box()`](#field_training._inside_box) | Does the target start with its whole hull inside the wall box? |
| [`sample()`](#field_training.sample) | One field scenario. |
| [`validation_set()`](#field_training.validation_set) | The fixed field validation set: `VALIDATION_NO_TARGET` no-target layouts and `VALIDATION_PER_ENCOUNTER` constant-velocity scenarios of each encounter, each on its own layout, from seeds `VALIDATION_SEED_BASE`+ (disjoint from training, development, the frozen suite and the Paper 2 set). |

**`static_dynamic_obstacles/src/finetune_field.py`**

| Name | Purpose |
| --- | --- |
| [`class EntropyBoost`](#finetune_field.EntropyBoost) | Raise SAC's exploration at the start of a fine-tuning run. |
