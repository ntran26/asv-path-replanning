# Documentation

Code explanations for the Paper 3 work: the reinforcement-learning policy (simulator, training,
evaluation), its safety layer, and the field-trial software. Each document walks through the source
file by file, with the code quoted next to a plain explanation, so a reader new to the project can follow
what every part does and why.

## Reading order

For the policy, read the documents in this order; each builds on the ones before it.

| Document | Content |
| --- | --- |
| [rl_policy_constants.md](rl_policy_constants.md) | every constant of the formulation, the curriculum's propulsion stage, and the frozen-baseline check |
| [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md) | the simulator's vessel (sub-steps, reverse braking), the stop test, the LiDAR and its pooling, the boundary rays |
| [vessel_model.md](vessel_model.md) | the vessel model in full: the July data, the equations, the fit and bootstrap, validation, acceptance tests, the refits and the February logs |
| [rl_policy_world.md](rl_policy_world.md) | path, corridor, targets, static obstacles, the scenario generator, feasibility checks and the nominal encounter |
| [rl_policy_perception.md](rl_policy_perception.md) | tracking, collision risk, encounter classification and context, the 70-value observation and the network's feature extractor |
| [rl_policy_reward.md](rl_policy_reward.md) | the reward terms, their weights and checks, and the reward audit |
| [rl_policy_env.md](rl_policy_env.md) | the environment: reset, episode sources, perception, the step and its physics, the emergency stop, `info` |
| [rl_policy_training.md](rl_policy_training.md) | how the deployed policy was trained: learners, hyperparameters, curriculum, checkpoints, the validation set |
| [rl_policy_evaluation.md](rl_policy_evaluation.md) | test set v4, the episode runner and its metrics, the published field layouts, the field test suite, the viewer |
| [safety_layer.md](safety_layer.md) | the safety layer E1: predictive check, decision rule and permanent-stop detector |

For the field trials:

| Document | Content |
| --- | --- |
| [field_trials_link.md](field_trials_link.md) | the telemetry link: log parsing, the fake vessel, the ROS 2 relay, the raw logger and the live and replay windows |
| [field_trials_bridge.md](field_trials_bridge.md) | the Paper 3 bridge: from received frames to the policy's command, with the safety layer in shadow mode |
| [field_trials_manoeuvre.md](field_trials_manoeuvre.md) | the manoeuvre sender: exact, timed commands for the calibration (system identification) sessions |
| [field_bench_tools.md](field_bench_tools.md) | bench tools that check the bridge and the link without the vessel: parity and shadow replays, timing, the relay check, own-motion estimates |
| [field_trial_analysis.md](field_trial_analysis.md) | the trial analysis: from session logs to the field-results tables and the field claims |

Earlier notes, written before these documents and kept as they were: [rl_env_docs.md](rl_env_docs.md)
(the Paper 2 environment) and [udp_telemetry.md](udp_telemetry.md) (the July log parser and viewer).

## Conventions

- Paths in captions are relative to `asv-lidar/`; line numbers are those of the source when the document
  was built.
- Coordinates are the basin's map frame in metres ($x$ across, $y$ along); headings are compass degrees
  (0 = $+y$, clockwise).
- The three data sets are the **training set** (drawn on the fly), the **validation set** (270 episodes
  that select the kept checkpoint; `development` in the code) and the **test set** (test set v4, 1,000
  episodes).
- **Coupled** scenarios place the encounter beside panels; **decoupled** ones keep panels clear of it.
  In the code, coupled scenarios are named "field" (`field_training.py`, `FS-`).

## Building

The documents are generated from templates, so the quoted code always matches the repository. Each
template in `templates/` is Markdown with marker lines such as

```text
@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step:1-63
```

which the build replaces with a caption (file and line numbers) and the code. A marker names a whole
function or class (`::Symbol`), lines of one relative to its definition (`::Symbol:a-b`), or absolute
lines of the file (`:a-b`).

```bash
python3 documentation/tools/build_code_docs.py
```

```bash
python3 documentation/tools/build_code_docs.py rl_policy_training
```

```bash
python3 documentation/tools/build_code_docs.py --check
```

The first builds every document, the second one document, the third only checks that every marker still
resolves. Edit the template, never the generated document. After a source change, rebuild and check
the absolute line ranges: a symbol is found again wherever it moves, but a plain line range is not.
