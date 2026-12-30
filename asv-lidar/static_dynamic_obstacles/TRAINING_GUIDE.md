# Training guide — training the baseline runs on demand

> **Naming (2026-10-01).** "Supervisor" is now called the **safety layer** ("safety" for short) everywhere in documents, logs and command-line options (`--safety`, `--train-safety`, `--eval-safety`; the old flags still work). Identifiers frozen in the baseline configs and run records keep their old names, because renaming them would break the baseline-v2/v3 digests and the ability to read past results: `train_supervisor`, `eval_supervisor`, `ESTOP_TRIGGER = "supervisor"`, and the `supervisor` column in episode CSVs and `eval_summary.json`.


How to train, check, pause, resume and evaluate the baseline runs (PPO,
RecurrentPPO, SAC, TQC × 3 seeds) on the frozen formulation **baseline-v3**
(`configs/baseline_v3.json`: baseline-v2 plus a curriculum overlay, F107; run
folders tagged `bl3`). **Each run is trained on demand, one learner and seed at
a time** (decision, 2026-09-27): the campaign script that chained all twelve is
gone. Runs on the earlier formulations (`_bl1`, `_bl2`) were removed on
2026-10-04 and are not part of the baseline.

Commands are run from this folder (`asv-lidar/static_dynamic_obstacles`). Bash
commands work in Git Bash; PowerShell commands in a PowerShell terminal.

Background: `PROJECT_STATE.md` F93 (the first freeze), F95 (the run safeguards),
F96 (baseline-v2), F102 (the frozen suite, suite 3.4), F107 (baseline-v3); `OPEN_PROBLEMS.md` A26
(the budget decisions).

---

## 1. What is where

| Thing | Location |
|---|---|
| Which script and helper module does what, and the naming rules | `CODE_GUIDE.md` |
| The frozen formulation, and the planned learners × seeds | `configs/baseline_v3.json` (`campaign` block: 4 learners × seeds 0–2; `configs/baseline_v1.json` and `_v2.json` are kept for the record) |
| Train and evaluate one run | `results/train_seed.sh` |
| Train one run from Python (new, continue, extend) | `src/train_asv.py` (section 3, *From Python*) |
| Watch a policy in a window, or save an episode as MP4 (test set, field suite, validation, training) | `src/test_asv.py` (section 3, *Watching a policy*); videos in `results/videos/` |
| Status of every planned run | `python tools/run_status.py` |
| One folder per run | `runs/<learner>_formulation_seed<N>_bl3/` |
| Training output of a run | `runs/<learner>_formulation_seed<N>_bl3.log` |
| Event log (started / resumed / finished / evaluated) | `results/train_seed.log` (`results/baseline_campaign.log` holds the seed-0 campaign's events) |
| Tier 1 of a finished run (validation set, a diagnostic) | `results/tiers/tier1_<learner>s<N>_bl3_supervisor_off/summary.txt` |
| **Test set v4 of a finished run (the headline)** | `results/test_set/v4/<learner>s<N>_bl3/summary.txt` — 1,000 episodes, 664 decoupled + 336 coupled, safety layer off, on the best validation-set checkpoint |
| Test set v4 of the run's final model (selection-sensitivity check, decision 2026-10-15) | `results/test_set/v4/<learner>s<N>_bl3_final/summary.txt` — same set, the 3.0 M final model; reported beside the headline |
| Frozen suite of a finished run | `results/frozen_suite/<learner>s<N>_bl3/summary.txt` — **Tier B**, suite 3.4: the 800-episode decoupled set and the 900-episode robustness set, safety layer off. Tier A is the **extended** set and runs only on request (`--tiers a,b`) |
| Reference-layout (Paper 2) set of a finished run | `results/paper2_set/<learner>s<N>_bl3/summary.txt` — 630 episodes on L1–L3, safety layer off |
| TensorBoard curves | `runs/tensorboard/` |
| Off-policy replay buffers (SAC/TQC only) | `PhD/asv_replay_buffers/<run>/` — **outside the repository**; the latest checkpoint's while training, and the final one kept when the run ends so it can be continued |

Inside a run folder:

| File | What it is |
|---|---|
| `best_model.zip` | **the model the paper uses** — best validation-set score (goal − 2 × collision, safety layer off) |
| `final_model.zip` | the model at 3.0 M steps; its presence means the run is **finished** |
| `final_model_2500000.zip` | the model at 2.5 M (seed 0: kept when the extension starts; seeds 1-2: copied from the 2.5 M checkpoint) |
| `<learner>_<steps>_steps.zip` | checkpoints every 250 k steps (what a resume starts from) |
| `*vecnormalize*.pkl` | reward normalisation statistics (a few KB) |
| `config.json` | everything the run used: settings, baseline id and digest, software versions, git commit, any resumes |
| `eval_summary.json`, `eval_episodes.csv` | validation-set evaluations every 200 k steps (keys `dev/` = decoupled part, `field/` = coupled part; the validation set was called the development set before 2026-10-08, and `src/dev_set_v4.py` keeps that name) |
| `monitor.csv`, `curriculum.json` | per-episode training log, curriculum stage changes |

Hours per 3.0 M baseline-v3 run on this machine under ideal conditions (mains power,
nothing else training, no OneDrive sync), including the validation evaluations during
training: PPO 11.2 and RecurrentPPO 12.5 (both unpinned), SAC 45.3 and TQC 55.7 (both
pinned, 4 threads), plus 0.9 h of evaluations afterwards (Tier 1, frozen suite, reference
layouts, test set v4 and the final-model check). Recorded runs took 5–15 % longer. The
budget by run and by learner, with what remains, is `results/baseline_v3/compute_budget.md`,
regenerated by `python tools/diagnostics/compute_budget.py`.

---

## 2. Before starting a run

1. **Stop the computer sleeping.** Settings → System → Power → *When plugged
   in, put my device to sleep after* → **Never**. A sleeping machine pauses
   training. Keep it **plugged in**: on battery it slows to about two thirds.
2. **Windows Update.** Set active hours or pause updates while a run trains. A
   restart stops training; see section 6 to continue.
3. **Disk space.** C: needs a few GB free. Each off-policy replay buffer is
   ~0.58 GB; a buffer is not saved below 3 GB free.
4. **Only one run at a time.** Check nothing is training (section 4, last item).
5. **Check the code matches baseline-v3** (the script also does this and
   refuses to start otherwise):

```bash
python src/baseline_config.py --check --config configs/baseline_v3.json
```

Expected: `code matches baseline-v3`.

---

## 3. Train one run

```bash
bash results/train_seed.sh sac 1 configs/baseline_v3.json
```

The learner is one of `ppo`, `recurrent_ppo`, `sac`, `tqc`; the seed is 0, 1 or 2
for the planned runs. The config defaults to `configs/baseline_v3.json` (it was
baseline-v2 until 2026-10-08), but naming it keeps the log unambiguous. The
script:

1. checks the code against the config;
2. trains the run -- or **resumes** it if the folder has a checkpoint, or skips
   training if it is already finished; a run that died before its first
   checkpoint is moved to `<run>_incomplete_<date>` and restarted;
3. runs **Tier 1** (validation set) and the **frozen suite** (decoupled set +
   robustness set) on the run's `best_model.zip`, and for baseline-v3 the
   reference-layout set, all with the safety layer off, skipping any already done.

**Training to 3.0 M.** baseline-v3's frozen budget is 2.5 M steps (`timesteps` in
the config), and the stage boundaries are fractions of it (0.16, 0.36, 0.64, 1.0, 1.5
and 2.0 M); every paper run trains to 3.0 M with stage 7 continuing past 2.5 M.
`train_seed.sh` trains to 2.5 M only, so a paper run goes through a wrapper that
trains, calls `train_seed.sh` for the evaluations and then runs test set v4:

- **Seed 0** (all four learners, done): **`bash results/run_bl3.sh <algo> 0`** trained
  to 2.5 M, stopped, and extended to 3.0 M with `--resume ... --extend-to 3000000`.
- **Seeds 1 and 2 (decision, 2026-10-10): `bash results/run_bl3_3m.sh <algo> <seed>`**
  trains straight to 3.0 M in one run with `--train-to 3000000`, which keeps the stage
  boundaries on the 2.5 M schedule and holds stage 7 to the end, so the curriculum
  timing matches seed 0 without the stop (a plain 3.0 M budget would stretch every
  stage by 20 % and shorten stage 7 from 1.0 M to 0.6 M steps). The evaluation points
  match seed 0 too: every 200,000 steps, plus 2.5 M for SAC and TQC (`--extra-evals
  2500000`; seed 0's PPO and RecurrentPPO kept no evaluation there). The pause itself
  changes nothing else: weights, optimizer state, entropy temperature, reward
  normalisation, the replay buffer and the best-score history all carry across a
  resume.

Both wrappers resume from the last checkpoint, apply the CPU setting below, and take
`--after-evaluations` to wait until no evaluation is running. `run_bl3_3m.sh` also runs
test set v4 on the final model (tag `<id>_final`, decision 2026-10-15), a
checkpoint-selection sensitivity check reported beside the best checkpoint; for runs
finished before then, it is one command:

```bash
python tools/tiers/test_set.py --version 4 --model runs/<run>/final_model.zip --tag <id>_final --safety off --processes 4
```

It is safe to start again at any time with the same learner and seed: it picks up
where it stopped. (`bash results/train_seed.sh tqc 0` would, for instance, run
the one thing left for TQC seed 0 -- its Tier 1.)

**Detached (recommended)** — keeps running if the terminal or the editor
closes. In PowerShell from this folder, replacing the learner and seed:

```powershell
Start-Process -FilePath "$env:LOCALAPPDATA\Programs\Git\bin\bash.exe" -ArgumentList '-lc', '"bash results/train_seed.sh sac 1"' -WorkingDirectory (Get-Location) -WindowStyle Hidden -RedirectStandardOutput results\train_seed.console.log -RedirectStandardError results\train_seed.console.err
```

There is no window: check it with section 4.

**CPU use by learner (decisions, 2026-10-07 and 2026-10-08: use the faster option).**
PPO and RecurrentPPO run unpinned on all 12 logical CPUs with PyTorch's default
threads: their update is one large batched computation while the workers are idle,
and pinned to the P-cores RecurrentPPO fell from 70-100 to 13-25 steps/s. For SAC and
TQC, `bash results/bench_cpu.sh <algo> <seed>` measures three 4,096-step smoke runs
(learner pinned to the P-cores 0x00F with workers on the E-cores 0xFF0, the same with
4 PyTorch threads, and unpinned), writes `results/bench_cpu_<algo>.txt` and starts the
run with the fastest (for seeds 1-2 it starts `results/run_bl3_3m.sh`). Later seeds of
the same learner reuse the winner (`PIN=0|1 THREADS=n bash results/run_bl3_3m.sh <algo>
<seed>`). Measured winners: TQC pinned with 4 threads (10.5 steps/s in the
benchmark, against 8.7 pinned and 6.7 unpinned; about 14-16 in training;
`run_bl3_3m.sh`'s TQC default) and SAC pinned with 4 threads too (14.7, against 10.3
pinned and 10.8 unpinned, 2026-10-12; about 17-22 in training). `run_bl3_3m.sh` pins
SAC by default but keeps PyTorch's default threads, so SAC seed 2 from the shell is
`THREADS=4 bash results/run_bl3_3m.sh sac 2`; `src/train_asv.py` applies both settings.

**Safety layer in evaluations (decision, 2026-10-07).** Runs evaluate with the
safety layer off only: `train_seed.sh` passes `--eval-safety-override off` to the
trainer (the frozen configs still record `eval_supervisor: both`; the override is
reporting only, since the best checkpoint is chosen on the safety-off pass anyway)
and runs Tier 1, the frozen suite and the Paper 2 set with the safety layer off.
Safety-on evaluations are run separately, on the test set, only when requested,
while the safety layer is still being developed.

**Several runs in a row**, if ever needed, are just one call after
another:

```bash
bash results/train_seed.sh ppo 1 && bash results/train_seed.sh recurrent_ppo 1
```

**From Python (2026-10-13; in `src/` since 2026-11-20): `src/train_asv.py`.** The same training as `run_bl3_3m.sh`
(baseline-v3, stages on the 2.5 M schedule, validation set every 200,000 steps with the
safety layer off, the 2.5 M evaluation for SAC and TQC, the measured CPU setting),
started from Python (from the project folder or anywhere else; paths are taken from the
project root):

```bash
python src/train_asv.py --algo sac --seed 2                              # new run to 3.0 M
python src/train_asv.py --algo ppo --seed 3 --timesteps 1000000          # shorter: stops partway through the curriculum
python src/train_asv.py --algo sac --seed 2 --resume                     # continue; empty replay buffer, refilled first
python src/train_asv.py --algo sac --seed 2 --resume --replay-buffer     # continue on the buffer saved with the checkpoint
python src/train_asv.py --algo tqc --seed 0 --resume --timesteps 3500000 # continue past the budget
python src/train_asv.py --algo tqc --seed 1 --dry-run                    # print what would run
```

It refuses to start a run whose folder exists (`--resume`, or `--tag` for a separate
run) or one another process is training, and warns when another run is training. A
continued run keeps its stage boundaries on the original budget (`--extend-to` records
it as `curriculum_budget`). Output goes to the console, `runs/<run>.log` and
`results/train_seed.log`; training stops with the terminal, so a long run is better
started in its own window and continued with `--resume` after any stop. The
evaluations and test set v4 are not part of it: the commands are printed at the end
(`bash results/train_seed.sh <algo> <seed>`, then `tools/tiers/test_set.py --version 4`).

**CONFIG section.** Scripts with options have a CONFIG section after the imports: one name per
choice, with the allowed values beside it. These are the defaults, so the command only needs what
differs from them, and an option in the command replaces CONFIG for that run only. On/off options
can be switched off with `--no-...` (`--no-render`). What a run must state each time stays
required in the command: the learner in `train_asv.py`, the model and tag of an evaluation.
`train_formulation.py` has no such section; its settings come from the frozen configuration.

**Watching a policy: `src/test_asv.py`.** Loads any of the four learners (a run's
`best_model.zip` by default) and runs episodes in the renderer window, with the
telemetry panel (SPACE pause, N next episode, 1-7 panel blocks, ESC quit):

```bash
python src/test_asv.py                                    # the case and the choices of CONFIG
python src/test_asv.py easy_1 medium_2 hard_5             # field test suite cases
python src/test_asv.py BAS-HO-CV-001 --seed 1             # a test set v4 episode, seed 1 of the learner
python src/test_asv.py --set test                         # a random test set v4 episode
python src/test_asv.py --set field                        # the whole field suite
python src/test_asv.py --algo ppo --seed 2 --set validation --encounter crossing --episodes 3
python src/test_asv.py --algo tqc --set training --episodes 2     # stage-7 training scenarios
python src/test_asv.py BAS-CR-CV-003 --save-mp4 --headless
```

The test set and the field test suite load through `src/setups.py`, one format for both
(a scenario, its episode seed and the plant it runs on), which the field bridge also reads
(`udp_live_p3.py --scenario <name>`). Field cases (`easy_1`-`hard_5`, `src/field_test_cases.py`)
run as they were verified: the identified plant (`--plant randomised` draws it instead).
Test set v4 episodes run exactly as `tools/tiers/test_set.py` runs them, and validation
episodes as the training evaluations do (checked 2026-10-13: outcomes and step counts
identical for PPO and RecurrentPPO). The validation set is built once (several minutes)
and cached in `results/validation_set/`. `--save-mp4` writes H.264 at real time (2 fps)
to `results/videos/<run>_<scenario>.mp4`; `--safety on` runs the safety layer.

---

## 4. Check progress

**Status of every planned run** (quickest):

```bash
python tools/run_status.py
```

Shows, for all 12 planned runs, done / started (with the last step count) / not
started, the best validation-set goal rate so far, whether the frozen suite has
run, and the last event-log lines.

**Live training output** of a run (Ctrl+C closes the view, not the training) —
replace the run name:

```powershell
Get-Content runs\sac_formulation_seed1_bl3.log -Wait -Tail 20
```

Useful lines: `total_timesteps` (progress), `[EVAL] t=... goal ... collision
...` (validation-set result every 200 k steps; an evaluation takes a few
minutes, during which the log is quiet), `[CURRICULUM]` (stage changes).

**Learning curves:**

```bash
tensorboard --logdir runs/tensorboard
```

then open <http://localhost:6006>.

**Is anything training?** A running training is 11 Python processes (the
learner and 10 environment workers). Or:

```powershell
powershell -ExecutionPolicy Bypass -File tools\pause_run.ps1 -Tag bl3 -Action status
```

`no running learner for tag bl3` means nothing is training (the script may still
be running an evaluation -- check `results/train_seed.log`).

---

## 5. Pause and resume

There are two ways, depending on how long.

### 5a. Short pause, in memory (minutes to hours)

Freezes the training processes where they are; resuming continues exactly
where it stopped, losing nothing:

```powershell
powershell -ExecutionPolicy Bypass -File tools\pause_run.ps1 -Tag bl3 -Action pause
```

```powershell
powershell -ExecutionPolicy Bypass -File tools\pause_run.ps1 -Tag bl3 -Action resume
```

The pause does **not** survive a reboot or sign-out, and a pause across sleep
was once found to leave the processes idle after resuming (F86). For anything
overnight, use 5b. (`tools\resume_training.ps1` resumes every suspended training
process at once.)

### 5b. Stop now, resume later (any length, survives reboots)

Stop the script and all its processes:

```powershell
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_seed\.sh' } | ForEach-Object { taskkill /PID $_.ProcessId /T /F }
```

Resume by starting the same command again (section 3). The run continues from its
last 250 k-step checkpoint, so up to 250 k steps are redone (about 1 h for
RecurrentPPO, up to ~6 h for SAC). Off-policy runs also reload their replay
buffer from `PhD/asv_replay_buffers/`; the run's `config.json` records each
resume and whether the buffer was restored.

To lose less, stop just after a checkpoint appears in the run folder
(`<learner>_<steps>_steps.zip`).

---

## 6. After a reboot, crash or power cut

Start the same command again (section 3). It resumes the run from its last checkpoint,
or restarts it if it had not reached one (the old folder is kept as
`<run>_incomplete_<date>` and can be deleted).

---

## 7. Pieces by hand

The script is these steps; each can be run alone with the same settings and
checks.

Train, or resume, a run:

```bash
python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 1 --tag bl3 --eval-safety-override off
python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 1 --tag bl3 --eval-safety-override off --resume runs/sac_formulation_seed1_bl3
python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 1 --tag bl3 --eval-safety-override off --train-to 3000000 --extra-evals 2500000
```

(`--resume runs/<run> --extend-to 3000000` is the seed-0 extension; `--train-to` is
the seeds 1-2 straight run.) With `--config`, only `--algo`, `--seed`, `--tag`,
`--resume`, `--extend-to`, `--train-to`, `--extra-evals`, the
reporting-only `--eval-safety-override` and speed settings (`--torch-threads`)
come from the command line; everything else comes from the file. `td3` still works but is not
part of the baseline.

Test set v4 of a finished run -- the headline:

```bash
python tools/tiers/test_set.py --version 4 --model runs/sac_formulation_seed1_bl3/best_model.zip --tag sacs1_bl3 --safety off --processes 4
```

The frozen suite of a finished run (add `--tiers a,b,r` only when the extended
named cases are wanted too):

```bash
python tools/tiers/frozen_suite.py --model runs/sac_formulation_seed1_bl3/best_model.zip --tag sacs1_bl3 --supervisor off
```

Tier 1, the validation-set diagnostic (safety layer `off`; `on` only when requested):

```bash
python tools/tiers/tier1_replay.py --model runs/sac_formulation_seed1_bl3/best_model.zip --tag sacs1_bl3_supervisor_off --supervisor off
```

The Paper 2 deployment-layout set -- a separate set, not part of the frozen
suite (F104): the three published field layouts with and without a target ship,
630 episodes per safety layer mode, into `results/paper2_set/<tag>/` (safety layer off):

```bash
python tools/tiers/paper2_suite.py --model runs/sac_formulation_seed1_bl3/best_model.zip --tag sacs1_bl3 --safety off
```

One frozen-suite or Paper 2 set test, with a trajectory figure (test IDs are in
`results/frozen_gallery/index.csv` and `results/paper2_gallery/index.csv`):

```bash
python tools/tiers/run_test.py --model runs/sac_formulation_seed1_bl3/best_model.zip CH-CR-CV-007 P2-L2-CRP-VAR-07
```

The coupled-layout fine-tune (F106): continue a finished run from 2 M to 3 M with
coupled layouts mixed in, then test it on the Paper 2 set and the frozen
suite. It writes a new `runs/<run>_ftfield1/` folder; the source run is untouched:

```bash
bash results/finetune_field.sh sac 0
```

baseline-v3 (F107) -- **the paper's formulation**: baseline-v2 plus coupled-layout
stages 6-7, 2.5 M steps extended to 3.0 M, run folders tagged `bl3`. Check, then
train:

```bash
python src/baseline_config.py --check --config configs/baseline_v3.json
python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 0 --tag bl3 --eval-safety-override off
```

A quick launch check that trains 4,096 steps into a `_smoke` folder (delete it
afterwards):

```bash
python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 0 --tag check --smoke
```

---

## 8. Do not change the formulation between runs

Every run checks the code against its config (`configs/baseline_v3.json` for the
paper's runs) and refuses to start if any constant, switch, curriculum or learner
setting differs (`BASELINE CHECK FAILED` in `results/train_seed.log`, or `code does
not match baseline-v3` in a run log). This keeps every learner and seed on the same
formulation, however far apart in time they are trained.

- Editing documents, diagnostics, the evaluation tools or the frozen suite is
  fine (the suite is evaluation, not formulation).
- Editing `src/constants.py`, the reward, the observation, the curriculum or a
  learner's hyperparameters makes a **new** formulation: it needs a new config
  version (`python src/baseline_config.py --write` after deliberate changes)
  and every learner retrained on it.
- To check a finished run against the baseline:

```bash
python src/baseline_config.py --verify-run runs/sac_formulation_seed1_bl3 --config configs/baseline_v3.json
```

---

## 9. Saving to git and GitHub

Nothing commits automatically; commit and push when convenient. Pushing while
a run trains is safe (training only writes its own run folder).

- Replay buffers can never be committed: they are outside the repository, and
  `.gitignore` blocks `*_replay_buffer_*.pkl`.
- Model checkpoints are small (PPO ~3 MB, RecurrentPPO ~13 MB, SAC/TQC ~6 MB)
  but add up: ~130 MB per RecurrentPPO run. If pushes get slow, commit only
  `best_model.zip` and `final_model.zip` per run and keep the step checkpoints
  local.

---

## 10. Training a run on a cluster

1. **Commit and push** the finished run folders, so the cluster can see which
   runs are done.
2. On the cluster: clone the repository, install `requirements.txt` (the
   software versions each run used are in its `config.json` → `platform`), and
   run `bash results/train_seed.sh <learner> <seed>` or the pieces in section 7.
3. Replay buffers go next to the clone by default (`asv_replay_buffers/`
   beside the repository); set `ASV_REPLAY_BUFFER_DIR` to put them elsewhere,
   e.g. on scratch storage. An off-policy run stopped here mid-way can only
   resume on the cluster with its buffer copied across from
   `PhD/asv_replay_buffers/<run>/`; without it, the resume refills 10 k steps
   before learning again (recorded in `config.json`).
4. Cluster job scripts (Slurm/PBS) are not written yet — ask for them once
   access is set up.

---

## 11. Troubleshooting

| Message or symptom | Meaning | What to do |
|---|---|---|
| `BASELINE CHECK FAILED` (`results/train_seed.log`) | the code differs from the config (baseline-v3) | run `python src/baseline_config.py --check --config configs/baseline_v3.json` to see what changed; undo it (section 8) |
| `<learner> SEED <N> FAILED (see ...log)` | a run crashed | read the end of that run's log; start the same command again — it resumes from the last checkpoint |
| `note: ... is outside the planned learners x seeds` | a learner or seed not in the config's plan | fine for an extra run; it is simply not one of the twelve |
| `[BUFFER] ... GB free -- replay buffer NOT saved` | C: is nearly full | free disk space; training continues, but a resume from that checkpoint refills the buffer |
| `[BUFFER] a replay-buffer file stayed locked` | OneDrive held a file | harmless; an older buffer may be left in `PhD/asv_replay_buffers/` — delete it once that run is finished |
| `<run>_incomplete_<date>` folder | a run died before its first checkpoint and was restarted | delete it |
| log quiet for a few minutes | a validation-set evaluation (every 200 k steps) | wait; `[EVAL]` lines follow |
| nothing in the log for much longer, no CPU use | the processes are stuck or paused | `pause_run.ps1 ... -Action status`; if paused, resume (section 5a); otherwise stop and restart (section 5b) |
| steps/s falls to a third (e.g. TQC 14 → 4) with the learner on CPUs 4–11 and CPUs 0–3 idle | Windows moved the hidden process to the efficiency cores (EcoQoS), not heat; `CurrentClockSpeed` 1600 MHz is only the base clock and always reads that | runs opt out at start (`_no_efficiency_mode`, 2026-09-26); anything else heavy running beside a training (evaluations, figure generation, OneDrive uploading many files) also slows it |
| steps/s falls to about two thirds | the laptop is on battery | plug it in |
