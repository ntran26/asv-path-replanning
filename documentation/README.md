# Documentation

Code documentation for the Paper 3 work: the reinforcement-learning policy (simulator, training,
evaluation), its safety layer, and the field-trial software.

## Start here

| Aim | Document |
| --- | --- |
| Install, and run something within minutes | [GETTING_STARTED.md](GETTING_STARTED.md) |
| Understand how the code works | the [reading order](#reading-order), one document after another |
| Look up one function or class | [INDEX.md](INDEX.md), then its entry |
| Find the script for a task, or a naming rule | `asv-lidar/static_dynamic_obstacles/CODE_GUIDE.md` |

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
| [rl_policy_training.md](rl_policy_training.md) | how the deployed policy was trained: the front end, options and resuming, learners, workers, curriculum, checkpoints, the validation set |
| [rl_policy_evaluation.md](rl_policy_evaluation.md) | test set v4, the episode runner and its metrics, the published field layouts, the field test suite, the viewer |
| [safety_layer.md](safety_layer.md) | the safety layer E1: predictive check, decision rule and permanent-stop detector |

For the field trials:

| Document | Content |
| --- | --- |
| [field_trials_link.md](field_trials_link.md) | the telemetry link: log parsing, the fake vessel, the ROS 2 relay, the raw logger and the live and replay windows |
| [field_trials_bridge.md](field_trials_bridge.md) | the Paper 3 bridge: from received frames to the policy's command, with the safety layer in shadow mode |
| [field_trials_manoeuvre.md](field_trials_manoeuvre.md) | the manoeuvre sender: exact, timed commands for the calibration (system identification) sessions, and the calibration report |
| [field_bench_tools.md](field_bench_tools.md) | bench tools that check the bridge and the link without the vessel: parity and shadow replays, timing, the relay check, own-motion estimates, the closed-loop and disturbance runs, the tests of the field scripts |
| [field_trial_analysis.md](field_trial_analysis.md) | the trial analysis: from session logs to the field-results tables and the field claims |

Earlier notes, written before these documents and kept as they were: [rl_env_docs.md](rl_env_docs.md)
(the Paper 2 environment) and [udp_telemetry.md](udp_telemetry.md) (the July log parser and viewer).

## How to read an entry

Each document opens with an **At a glance** table (purpose, input, output, how to run it) and explains its
part of the system step by step. Every class and function has an entry with the same parts, in this order:

| Part | Content |
| --- | --- |
| Summary | what it does, in one sentence |
| Signature | how it is called; arguments with a default value can be left out |
| Parameters or Fields | name, type, default value and meaning, with the unit in square brackets |
| Returns, Raises | what comes back, with its unit, and the errors it can report |
| Example | a call and its result, for functions that can be tried alone |
| How it works | the steps, the reason behind them, and the equation where there is one |
| Used by | the functions that call it, linked to their entries |
| Source | file and line numbers, and the code; long code is folded and opens with a click |

A part that does not apply is left out. An empty type means that the code does not state one. A name that
starts with an underscore is used only inside its own file.

## Conventions

- Paths are relative to `asv-lidar/`; line numbers are those of the source when the document was built.
- Coordinates are the basin's map frame in metres ($x$ across, $y$ along); headings are compass degrees
  (0 = $+y$, clockwise).
- The three data sets are the **training set** (drawn on the fly), the **validation set** (270 episodes
  that select the kept checkpoint; `development` in the code) and the **test set** (test set v4, 1,000
  episodes).
- **Coupled** scenarios place the encounter beside panels; **decoupled** ones keep panels clear of it.
  In the code, coupled scenarios are named "field" (`field_training.py`, `FS-`).

## Building

The documents are generated, so signatures, types, defaults, callers and code always match the repository.
Never edit a generated document; edit what it is built from:

| To change | Edit |
| --- | --- |
| An explanation, a table, the order | `templates/<document>.md` |
| The meaning of a parameter or a return value, an example | `templates/descriptions/<document>.txt` |
| A name with the same meaning everywhere | `templates/descriptions/common.txt` |
| A summary | the function's docstring in the source |

A template is Markdown with marker lines that name the code:

```text
@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step
@code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step | obs = self | return obs
@code static_dynamic_obstacles/src/constants.py | CLUSTER_EPS | DYNAMIC_SPEED_OFF
```

The first becomes the entry of a function, class or method, with the text after the marker as its "How it
works". The second shows a part of it, the third a part of a file. A part runs from the first line that
starts with the first text to the next line that starts with the second text; `< text` stops before that
line, and without a second text the part runs to the end.

A description file gives what the code does not say: `. ` a summary, `name : ` a parameter, `-> ` the return
value and `>>> ` an example:

```text
[cpa]
-> `(DCPA [m], TCPA [s])`; TCPA is negative once the CPA has passed
>>> cpa(p_os=(0, 0), v_os=(0, 1), p_ts=(3, 10), v_ts=(0, -1))
(3.0, 5.0)
```

After a change of the source, check, test the examples, then build:

```bash
python documentation/tools/build_code_docs.py --check
```

```bash
python documentation/tools/check_examples.py
```

```bash
python documentation/tools/build_code_docs.py
```

The function reference of the Code Atlas is written from the same data:

```bash
python documentation/tools/export_reference.py <folder of the Atlas page>
```

The check reports a renamed function, a parameter without a meaning, and a description of something that no
longer exists. A document's name after the command limits it to that document. The explanations themselves
are not checked, and need reading again when the code they describe changes.
