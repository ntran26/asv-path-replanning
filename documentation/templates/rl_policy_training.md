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

1. Purpose and conventions
2. The deployed run
3. `train_asv.py`: the front end
4. `train_formulation.py`: the training program
5. `formulation_v3.py`: the baseline-v3 overlay
6. `field_training.py`: the coupled scenario family
7. `finetune_field.py`: fine-tuning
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

@code static_dynamic_obstacles/src/train_asv.py | ROOT = Path | notes: List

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

@code static_dynamic_obstacles/src/train_asv.py::parse_args

### 3.2 `plan()`: what to run

@code static_dynamic_obstacles/src/train_asv.py::plan

The run folder is `runs/<algo>_formulation_seed<N>_bl3`. Every command carries the frozen config, the
learner, the seed, the tag and `--eval-safety-override off` (validation with the safety layer off; see
section 4.3). Pinning applies to SAC and TQC only, and only on a Windows machine with 12 logical CPUs
(the training laptop); pinned learners get 4 PyTorch threads. A replay buffer can only be restored for
SAC or TQC, and only when resuming.

@code static_dynamic_obstacles/src/train_asv.py::_plan_new

**A new run.** An existing `config.json` stops the request: a run is never silently overwritten.
The target is 3.0 M unless given. A target other than the 2.5 M budget becomes `--train-to`, which keeps
the stage boundaries on the 2.5 M schedule (past it the final stage holds). SAC and TQC runs past
2.5 M also evaluate at exactly 2.5 M (`--extra-evals`), as seed 0 was, so all seeds can be compared at
that point. A target below 2.5 M is allowed but stops partway through the curriculum, and a note says so.

@code static_dynamic_obstacles/src/train_asv.py::_plan_resume

**A resume.** The folder must hold a `config.json` and at least one checkpoint; the last one is where the
run continues. The target defaults to the run's own budget. A target below the budget, at the budget when
the run has already finished, or not past the latest checkpoint is refused with the reason. A target
above the budget adds `--extend-to`. For SAC and TQC the replay buffer starts empty (refilled before
updates resume) unless `--replay-buffer` restores the saved one, or a given file.

### 3.3 Process helpers (`training_process.py`)

@code static_dynamic_obstacles/src/training_process.py::pin_to_cpus

Replaces the training program's `SubprocVecEnv` with a subclass that, once its worker processes exist,
pins them to the efficiency cores and pins the learner process to the performance cores at raised
priority. Doing it after the workers start means the workers do not inherit the learner's affinity.

@code static_dynamic_obstacles/src/training_process.py::ConsoleLog

@code static_dynamic_obstacles/src/training_process.py::_Tee

Inside the `with` block, everything printed goes to both the console and the run's log file
(`runs/<run>.log`).

@code static_dynamic_obstacles/src/training_process.py::running_trainings

@code static_dynamic_obstacles/src/training_process.py::run_name

Lists the run folders of the other training processes on the machine (via `psutil`; the worker
processes, whose command lines contain `multiprocessing`, are skipped). `run_name` reconstructs the folder
from a command line of either script, with or without `--resume`.

### 3.4 `main()`

@code static_dynamic_obstacles/src/train_asv.py::main

1. Computes the plan and refuses to start a run that another process is already training. It warns when
   any other training is running, since both then run slower.
2. Prints what will run, including the full `train_formulation.py` command. `--dry-run` stops here.
3. Imports `train_formulation`, installs the pinning, opens the run log (appending on a resume), notes the
   start, and runs `train_formulation.main()` with the planned arguments in `sys.argv`. Ctrl+C is recorded
   as a stop that can be continued with `--resume`; another non-zero exit is recorded and passed on.
4. Keeps the model at the frozen budget, notes the finish and prints the next commands.

@code static_dynamic_obstacles/src/train_asv.py::_note

A time-stamped line printed and appended to `results/train_seed.log`, the record of when each run
started, stopped and finished. A write failure is ignored: the log is a convenience.

@code static_dynamic_obstacles/src/train_asv.py::_keep_budget_model

The 2.5 M checkpoint (and its normalisation statistics) is copied to `final_model_2500000.zip`, as the
paper runs kept the end of their first phase.

@code static_dynamic_obstacles/src/train_asv.py::_print_next_steps

The next commands: the evaluation script, the test set v4 on the best and on the final model (safety
layer off), and `test_asv.py` to watch the policy.

---

---

## 4. `train_formulation.py`: the training program

The program trains five learners, four of which form the baseline (TD3 was dropped). The module
docstring summarises the learners, the frozen formulation, the training distribution and the
evaluation.

### 4.1 `main()`: the order of a run

@code static_dynamic_obstacles/src/train_formulation.py::main

1. The options are read and settled (`training_options`, sections 4.3 and 4.4).
2. The run record is written (section 4.5).
3. The workers are started (section 4.6) and the model is created, or loaded on a resume (section 4.7).
4. `learn` trains the remaining steps with the callbacks of sections 4.8 to 4.10. It continues the step
   count on a resume (`reset_num_timesteps=False`), so the curriculum and the checkpoint names follow the
   total count.
5. The final model and statistics are saved, the replay buffers other than the kept final one are
   deleted, and the wall-clock time is recorded.

@code static_dynamic_obstacles/src/training_support.py::disable_efficiency_mode

On Windows, a background process on a hybrid CPU can be throttled to the efficiency cores ("EcoQoS");
this cut TQC from 14 to 4–5 steps per second once. The call opts the process out. Elsewhere it does
nothing, and a failure only costs speed.

### 4.2 Learners and hyperparameters

@code static_dynamic_obstacles/src/train_formulation.py | # Learner settings | KEEP_BEST_BUFFER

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

@code static_dynamic_obstacles/src/train_formulation.py::learner_hyperparameters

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

### 4.3 The command line (`training_options.py`)

@code static_dynamic_obstacles/src/training_options.py::parse_args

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

@code static_dynamic_obstacles/src/training_options.py | RUNS_DIR = | checkpoint: Optional[Checkpoint]

@code static_dynamic_obstacles/src/training_options.py::resolve

The options are settled in a fixed order, each step overriding the one before: the command line, the
frozen configuration, the record of a resumed run, then the options that lengthen a run.

### 4.4 The frozen formulation, resuming and extending

@code static_dynamic_obstacles/src/training_options.py::_apply_frozen_config

With `--config`:

1. the learner must be one of the file's learners, and the options that would change the formulation
   are refused;
2. `baseline_config.check` installs the overlay named in the file with its stage schedule, compares the
   code with the frozen file (constants, reward, observation, stages, hyperparameters) and stops on any
   difference (`rl_policy_constants.md`, section 4);
3. the file's run arguments are applied (for baseline-v3: 10 workers, 2.5 M steps, validation every
   200,000 steps with 20 per class, safety layer off in training and both in validation, 15 % slow
   starts, checkpoints every 250,000 steps).

@code static_dynamic_obstacles/src/training_options.py::_load_checkpoint

@code static_dynamic_obstacles/src/training_options.py::checkpoint_steps

@code static_dynamic_obstacles/src/training_options.py::_check_same_formulation

**Resume.** The run's own `config.json` decides the learner, seed, budget and evaluation settings; the
command line cannot change them. The recorded formulation switches and observation schema must match the
code, because the continued run would otherwise train on a different problem from the one it started on.
The latest checkpoint and its normalisation statistics are found by name.

@code static_dynamic_obstacles/src/training_options.py::_extend_budget

With `--extend-to` the budget is raised and the **curriculum budget stays at the original budget** (the
smallest earlier budget if the run was extended before), so the stage boundaries do not move. Placed on
the new budget, the same step count would be a smaller fraction, and a resume point could fall back to an
earlier stage.

@code static_dynamic_obstacles/src/training_options.py::_apply_train_to

**Train straight through.** `--train-to` on a new frozen run sets the budget to that many steps and
the curriculum budget to the frozen budget: the same curriculum timing as a run stopped and extended,
without the stop.

### 4.5 The run record

@code static_dynamic_obstacles/src/train_formulation.py::formulation_switches

The settings the reward and the scenario draw depend on, compared on a resume.

@code static_dynamic_obstacles/src/train_formulation.py::run_record

`config.json` records everything needed to reproduce or check the run: learner, seed, budget,
hyperparameters, safety-layer settings, the formulation switches, platform and commit, the frozen
config's identity and digest, the observation schema and size, the network (feature extractor, two
hidden layers of 256 ReLU units for actor and critic), the reward normalisation, the schedule and
selected constants. On a resume the existing record is kept and a resume entry is appended (and the new
budget, if extended).

@code static_dynamic_obstacles/src/training_support.py::platform_record

@code static_dynamic_obstacles/src/training_support.py::_git_state

The software versions, the machine, the commit the code came from and whether `src/` had uncommitted
changes. A run can then be reproduced, and runs split across machines can be checked for matching
versions.

### 4.6 The workers and the reward normalisation

@code static_dynamic_obstacles/src/train_formulation.py::make_training_env

The workers' seeds start at $100{,}000\,(\text{seed}+1)$, so seeds never share episodes. Each worker is a
separate process (`SubprocVecEnv`). The hand-back start pool, when used, is set per worker with its own seed.
The episode monitor writes `monitor.csv` (or `resume_<steps>.monitor.csv` on a resume).

`VecNormalize` scales **rewards only** (observations are already normalised by design). It divides
each reward by the running standard deviation of the discounted return and clips the result to ±10.
With returns of order $-300$ to $+100$, this keeps the critic's targets at a scale the network learns
well. The statistics are saved with each checkpoint and restored on a resume, so the scaling continues
where it stopped.

@code static_dynamic_obstacles/src/training_support.py::make_env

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

@code static_dynamic_obstacles/src/training_support.py::RetryingVecMonitor

Records each finished episode (return `r`, length `l`, time `t`, and whether it reached the goal,
collided, and its scenario class) to `monitor.csv`. It differs from Stable-Baselines3's `VecMonitor` only
in surviving a locked file: the run folder was inside OneDrive, whose sync client briefly locks files it
uploads, and one early run died on such a lock at 1.91 M steps. The parent class runs with its writer
removed, then each row is written with up to five retries.

### 4.7 The model

@code static_dynamic_obstacles/src/train_formulation.py::new_model

- **SAC, TQC, TD3**: `MultiInputPolicy` with the project's feature extractor (`ASVFeaturesExtractor`) and
  256×256 ReLU layers for the actor and each critic.
- **RecurrentPPO**: the LSTM policy with the same extractor and layers.
- **PPO**: a fresh policy, or a fine-tune from a saved model (`--init-model`, with today's
  hyperparameters).

All run on the CPU: the networks are small and the time goes into the simulation.

@code static_dynamic_obstacles/src/train_formulation.py::resumed_model

The checkpoint is loaded. For an off-policy learner the replay buffer is restored (automatically from the
saved one, from a given file, or not at all). Without a buffer, learning pauses for the usual 10,000 steps
while the buffer refills, instead of training on a nearly empty buffer. The outcome is recorded in the
resume entry.

### 4.8 The callbacks and the curriculum

@code static_dynamic_obstacles/src/train_formulation.py::make_callbacks

The curriculum, the model checkpoints (with the normalisation statistics), the replay-buffer checkpoints
and the validation. The validation callback depends on the formulation:

- **baseline-v3** (a formulation with an overlay): `FieldEvalCallback` with the 120 decoupled episodes
  plus `formulation_v3.field_development_set()`, the 150 coupled episodes. Selection is on the score
  over all 270;
- otherwise: `FormulationEvalCallback` with the decoupled set only.

@code static_dynamic_obstacles/src/training_support.py::stage_at

The stage at a given fraction of the budget: the last schedule entry whose start fraction has been
reached. With baseline-v3's schedule and a 2.5 M curriculum budget the stages start at

| Stage | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| from (M steps) | 0 | 0.16 | 0.36 | 0.64 | 1.00 | 1.50 | 2.00 |

@code static_dynamic_obstacles/src/training_support.py::ScenarioStageCallback

At the start of training and after every step, the callback computes the stage for the current step
count and, when it changes, tells every worker (`set_scenario_stage`) and appends the switch to
`curriculum.json`. The division uses the curriculum budget, so an extended run stays in stage 7. On a
resume, the earlier switches are read back so the file keeps the whole history.

### 4.9 Replay buffers

@code static_dynamic_obstacles/src/training_support.py | REPO_ROOT = | REPLAY_BUFFER_MIN_FREE_GB

An off-policy learner stores past transitions in a replay buffer, about 0.58 GB at 1 M transitions,
too large for the repository. Buffers go to a folder beside it (`asv_replay_buffers`, or the
`ASV_REPLAY_BUFFER_DIR` environment variable). A buffer exists so that a resumed run continues on the
same data; a resume without it is a different experiment. Saving is skipped when less than 3 GB is free.

@code static_dynamic_obstacles/src/training_support.py::replay_buffer_path

@code static_dynamic_obstacles/src/training_support.py::best_replay_buffer_path

@code static_dynamic_obstacles/src/training_support.py::find_replay_buffer

Buffer names: one per checkpoint step count, and one for the best model without a step count, so the
pruning of old checkpoint buffers (which matches `*_steps.pkl`) leaves it alone. Older runs kept their
buffer inside the run folder, which is searched second.

@code static_dynamic_obstacles/src/training_support.py::save_replay_buffer

The buffer is written under a temporary name and then renamed, so a crash never leaves a half-written
file under the real name.

@code static_dynamic_obstacles/src/training_support.py::ReplayBufferCheckpoint

A callback that saves the buffer at the same interval as the model checkpoints and deletes the
older checkpoint buffers of the run, keeping only the latest. `n_calls` counts vectorised steps, so the
interval is the checkpoint interval divided by the number of workers.

@code static_dynamic_obstacles/src/training_support.py::clean_replay_buffers

After a run finishes, the buffer at the last checkpoint is kept (so the run can be extended later); the
buffer of the best model is not kept by default (`KEEP_FINAL_BUFFER`, `KEEP_BEST_BUFFER`, section 4.2).

@code static_dynamic_obstacles/src/training_support.py::_retry_locked

Retries a file operation for up to a minute while OneDrive holds the file.

### 4.10 Validation and checkpoint selection (`validation.py`)

@code static_dynamic_obstacles/src/validation.py | EVAL_CLASSES = | EVAL_SEED

The six encounter classes of the decoupled validation set, and the five COLREGs violation parts counted
in evaluation (`port`: turning the wrong way while giving way; `bow`: crossing ahead of the target;
`side`: passing on the wrong side; `hold`: not holding course and speed while being overtaken; `r8`:
action too late or too small; see `rl_policy_reward.md`, section 6).

@code static_dynamic_obstacles/src/validation.py::development_set

`per_class` scenarios of each of the six classes from the generator at stage 5, in the validation seed
namespace. Scenario $k$ of class $c$ uses seed index $10{,}000\,(c+1) + k$, with $c$ from 0; draws the
generator rejects are skipped, so the set is the first `per_class` valid draws. The set is the same every
time it is built. With `per_class = 20` it has 120 episodes.

@code static_dynamic_obstacles/src/training_support.py::EpisodeActor

Evaluation uses the policy's deterministic action (the mean of its action distribution, without
sampling). RecurrentPPO carries an LSTM memory: calling `predict` without passing the memory back would
reset it every step and evaluate a different policy from the one trained. `EpisodeActor` carries the
memory through an episode and marks the first step as an episode start. For the other learners it is a
plain deterministic `predict`.

@code static_dynamic_obstacles/src/validation.py::run_eval_episode

Runs one episode with the deterministic policy and returns one row: the outcome, the return, the
COLREGs penalty summed over the episode, the frames with each violation part, the frames with a target
inside the ship domain, the emergency stops, the mean cross-track error, the closest range to any
target, and the mean and largest speed. The scenario's drawn geometry (DCPA and crossing angle) is kept
in the row so results can be split by it. **A collision is counted before a goal**: a step that reaches
the goal and collides is paid as a collision by the reward, and the outcome follows the reward.

@code static_dynamic_obstacles/src/validation.py | def goal_rate | return summary["goal_rate"] - 2.0

The rates of a list of rows, and the **selection score**

$$S = \text{goal rate} - 2 \times \text{collision rate},$$

which weighs a collision twice a missed goal.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback.__init__

Builds the validation set once, a separate evaluation environment at the nominal hull, and the
bookkeeping: the best score so far, the next evaluation step, the history and any extra one-off
evaluation points.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._restore

On a resume, evaluations after the checkpoint are dropped from `eval_summary.json` and
`eval_episodes.csv` (the resumed run redoes them), the best score is recomputed from what remains, and
the next evaluation is set to the first multiple of the interval after the checkpoint.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._on_step

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._on_training_end

Evaluates every `eval_freq` steps, and at the extra points (such as 2.5 M); an extra point that
coincides with a regular one is covered by it. A last evaluation runs when training ends.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._evaluate

For each requested safety-layer mode, runs every validation episode with evaluation seed $900{,}000 + i$
(the same per episode at every evaluation), then summarises, records and reports. Selection uses the
"off" pass when it is evaluated; a score that beats the best saves the model.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._summarise

The rates (goal, collision, time-out, collision by kind), the mean return and COLREGs penalty, the
emergency stops and the **intervention rate**, the share of episodes in which the safety layer acted,
overall and per class.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._record

Appends the summary to `eval_summary.json` and every episode row to `eval_episodes.csv`, and logs the
numbers to TensorBoard.

@code static_dynamic_obstacles/src/validation.py::FormulationEvalCallback._save_best_model

Saves `best_model.zip` with its normalisation statistics and, for off-policy learners, its replay buffer.

@code static_dynamic_obstacles/src/validation.py::FieldEvalCallback

A subclass whose scenario list is the decoupled set followed by a coupled set (`coupled_set`, or
`field_training.validation_set` by default); `n_decoupled` marks the boundary. Each row is tagged with its
set (`dev` for decoupled, `field` for coupled) and case identifier. The summary reports the rates over all
episodes and over each part, and the coupled goal rate per encounter. **The selection score is computed
over all episodes together**, so a checkpoint has to do well on both families. For a fine-tune the start
model is evaluated first and stays best unless beaten.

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

@code static_dynamic_obstacles/src/formulation_v3.py | ID = "baseline | DEV_NEAR_PER_TEN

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

@code static_dynamic_obstacles/src/formulation_v3.py::stages

Copies v2's stages, then merges the overrides: stage 5 is edited, and stages 6 and 7 are built on v2's
stage 5 plus their overrides.

@code static_dynamic_obstacles/src/formulation_v3.py::apply

Installs the stages and the schedule in this process's `constants` module. It is idempotent: a second
call does nothing.

@code static_dynamic_obstacles/src/formulation_v3.py::snapshot

The overlay's parameters as recorded in the frozen config. They enter the formulation digest, so a
changed overlay is detected by `baseline_config.check`.

@code static_dynamic_obstacles/src/formulation_v3.py::field_development_set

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

@code static_dynamic_obstacles/src/field_training.py | REVISION | VALIDATION_PER_ENCOUNTER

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

@code static_dynamic_obstacles/src/field_training.py::sample_layout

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

@code static_dynamic_obstacles/src/field_training.py::_checked

Rejects a layout when a panel is too close to a wall (with extra room at the start and goal ends), two
panels overlap or are closer than the gap, it nearly duplicates a published layout, or no A* route
leads from start to goal around the panels (`feasibility.layout_feasible`). Otherwise returns the
layout with the panels as square polygons.

### 6.3 Near-layout draws

@code static_dynamic_obstacles/src/field_training.py::layout_distance

The distance between a layout and a published layout: the larger of the leg-end offsets and of the
panel mismatches (each published panel to the nearest drawn panel).

@code static_dynamic_obstacles/src/field_training.py::_near_deployment_layout

True when both leg ends and all three panels lie within `EXCLUDE_M` of one published layout: a
near-duplicate.

@code static_dynamic_obstacles/src/field_training.py::sample_near_layout

Random coupled layouts rarely fall close to a published layout (0.4 % within 1.5 m). A near draw takes a
published layout, moves each leg end up to 0.75 m along $x$ and each panel 0.4–1.5 m in a random
direction, and keeps the result only if its distance from the original is 1.0–2.0 m: similar to the
field layouts, never one of them.

### 6.4 Target checks

@code static_dynamic_obstacles/src/field_training.py::_straight_clearance

The smallest distance between a constant-heading target hull and the panels along its track (in 0.5 s
steps), until the hull leaves the wall box where field targets stop.

@code static_dynamic_obstacles/src/field_training.py::_inside_box

True when the target hull starts inside the wall box.

### 6.5 `sample()`: one coupled scenario

@code static_dynamic_obstacles/src/field_training.py::sample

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

@code static_dynamic_obstacles/src/field_training.py::validation_set

A fixed coupled set of 155 episodes (30 without a target and 25 constant-velocity episodes per
encounter) from seeds 350,000 and up, used by the baseline-v2 fine-tunes of section 7. Baseline-v3 runs
use `formulation_v3.field_development_set` instead.

---

## 7. `finetune_field.py`: fine-tuning

The script fine-tuned baseline-v2 runs from 2 M to 3 M steps with coupled layouts mixed in, before
baseline-v3 moved those layouts into the curriculum. The deployed policy did not come from it. It uses the
validation callback of section 4.10.

@code static_dynamic_obstacles/src/finetune_field.py::EntropyBoost

For the second fine-tune: after 2 M steps SAC's entropy coefficient had decayed to about 0.0025, so the
policy barely explored the manoeuvres the coupled layouts need. The callback raises the coefficient and
the entropy target for a number of steps, then restores the target; automatic tuning brings the
coefficient back down.

@code static_dynamic_obstacles/src/finetune_field.py::main | def main | start_steps

Reads the fine-tune specification (`configs/finetune_field_v*.json`) and the source run, checks the code
against the source's frozen formulation, and finds the start model, its normalisation statistics and,
for SAC or TQC, its replay buffer (from the final model, the best model or a named checkpoint).

@code static_dynamic_obstacles/src/finetune_field.py::main | if args. | print(f"[FINETUNE] replay

Creates a new run folder beside the source (the source is never changed), records the specification,
starts the workers, installs the fine-tune's stage or coupled-layout mix in every worker, loads the
model, statistics and buffer, and restores the buffer.

@code static_dynamic_obstacles/src/finetune_field.py::main | every = max | print(f"

Checkpoints, buffer checkpoints, the optional entropy boost and the coupled validation, then training
for the remaining steps.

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
