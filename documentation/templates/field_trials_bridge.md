# Field trials: the Paper 3 bridge

Code reference for the program that runs the deployed policy on the vessel:

- `p3_bridge.py`, the core: no sockets, no window;
- `udp_live_p3.py`, the live program built on it;
- `p3_link.py`, the two parts of the July 2026 bridge it keeps, copied unchanged from
  `../STATIC/udp_live_rl.py`;
- `target_hull.py`, the target's hull and the static obstacles' squares drawn into the scan around their pillars (`--target-hull`);
- `field_common.py`, how the field programs end and take their UDP port;
- the operator's stop latch (`static_dynamic_obstacles/src/emergency_stop.py`).

The bridge files are in `asv-lidar/field_deployment/DYNAMIC/`.

The telemetry it reads is described in `field_trials_link.md`. The policy's observation,
environment and training are described in the `rl_policy_*.md` documents, and the E1 safety
layer in `safety_layer.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Run the trained policy on the vessel. |
| **Input** | the telemetry lines, and a scenario: map, path and panels |
| **Output** | `$CMD` messages to the vessel; `decisions.jsonl`, `shadow.jsonl`, `telemetry.log` and `summary.json` |
| **Run** | `python udp_live_p3.py hard_3`, with the settings in CONFIG at the top of the script; add `--no-send` to send nothing |
| **Read first** | [field_trials_link.md](field_trials_link.md) and [rl_policy_env.md](rl_policy_env.md) |
| **Read next** | [field_bench_tools.md](field_bench_tools.md) |

## Contents

1. Purpose
2. How one decision is made
3. Conventions at the field boundary
4. `p3_bridge.py`
   - 4.1 Start-up: threads, paths and the simulator's modules
   - 4.2 Sensor frames and the live environment (`SensorFrame`, `LiveEnv`)
   - 4.3 Precomputed stopping profiles
   - 4.4 Scenario geometry
   - 4.5 From telemetry to a sensor frame
   - 4.6 The policy (`Policy`, `check_formulation`)
   - 4.7 Command resolution (`Command`, `resolve_command`)
   - 4.8 The safety layer in shadow or active mode (`SafetyLayer`)
   - 4.9 The bridge and the shadow runner
   - 4.10 Logging helpers
5. Kept from the July bridge (`p3_link.py`): `PoseSync` and `apply_emergency_stop`; shared exits (`field_common.py`)
6. The operator stop latch: `emergency_stop.py`
7. `udp_live_p3.py`
   - 7.1 Imports and module constants
   - 7.2 Geometry from the command line
   - 7.3 Where the shadow layer runs
   - 7.4 Ego motion over the decision interval: `EgoWindow`
   - 7.5 One frame, from line to logged decision: `FrameHandler`
   - 7.6 Video and the operator panel
   - 7.7 Automatic stops and the watchdog
   - 7.8 Start, pause and continue: `StartKey`
   - 7.9 The heading from the pool walls: `pool_walls.py`
   - 7.10 The target's hull and the static squares: `target_hull.py`
   - 7.11 Options, CONFIG, set-up and the main loop
8. Output files
9. Glossary

---

## 1. Purpose

The policy was trained in a simulator (`static_dynamic_obstacles/src/env.py`). At sea it must see
exactly what it saw in training: a 70-value observation built from the LiDAR, the vessel's pose
and motion, and the tracked target. Its two actions (rudder, throttle) must become the same
commands the simulator would have issued.

The bridge does this **without copying any perception code**. It uses the simulator's own
environment class, with only the sensor models replaced by the measured data (`LiveEnv`). The
observation is therefore computed by the identical code that built the training observations.
The bench tools check this decision by decision (`field_bench_tools.md`).

```bash
python udp_live_p3.py hard_3
python udp_live_p3.py --layout L1 --no-send
```

The settings of a run are in the CONFIG section of the script (section 7.1), and an option on the command line changes one of them for
one run. `POSE_SOURCE` or `--pose-source` picks the relay the bridge listens to: `map` (port 5051) or `odom` (port 5052) on this
computer. With both relays running, the next run changes source by changing this one word; the window's
title and `summary.json` (`pose_source`) say which was used. The source gives x and y; the heading comes from the
odometry in both. For another computer or port, give
`--server-ip` and `--server-port` instead.

## 2. How one decision is made

```text
 UDP line ─▶ FrameHandler.take ─▶ log to telemetry.log ─▶ not_decodable? ─yes─▶ kept, not decoded
                                          │no
                                          ▼
                          EgoWindow.feed (pose history)
                          PoseSync.push ─▶ BluefinStreamDecoder.feed ─▶ BluefinFrame on a LiDAR line,
                                          │                             held until its own pose arrives
                                          ▼ released frame
                          EgoWindow.apply (u, v, r over 0.5 s)
                                          ▼
 FrameHandler._handle:  decimate to one per 0.4 s
                        PoseTransform (the pose at the start key anchored at the path start)
                        frame_to_sensor ─▶ SensorFrame (simulator frame and units)
                        operator stop latch ─▶ override S2 or None
                        Bridge.decide:
                            LiveEnv.begin / observe ─▶ 70-value observation (simulator perception)
                            Policy.act ─────────────▶ action (a0 rudder, a1 throttle) in [-1, 1]
                            [SafetyLayer, active mode only]
                            resolve_command ────────▶ Command
                            FrameHandler._issue: zeros in a pause, or when the layer's braking has ended
                        automatic stop? ─▶ "$CMD,0.00,0.00", otherwise "$CMD,<rudder>,<S2>" sent
                        shadow layer (worker process) ◀── the same inputs, after the command has gone
                        decisions.jsonl, shadow.jsonl, telemetry.log
```

Decisions follow the LiDAR lines, one every 0.5 s (`UPDATE_RATE`), the simulator's step.

## 3. Conventions at the field boundary

| Quantity | Decoder (`BluefinFrame`) | Simulator (`SensorFrame`) | Conversion |
| --- | --- | --- | --- |
| Pose line `[ts]A,B,C` | read in the layout of `--pose-map`: `nov2026` (default; x = −B, y = A, heading = −C), or `july` (x = B, y = −A, heading = −C) for the July and February logs | — | `log_parser.POSE_MAPS`, in the decoder and in `EgoWindow` |
| LiDAR order | 720 beams, clockwise from `lidar_index0_deg` | 720 beams, bin 0 dead ahead, clockwise, 0.5° | circular shift by `lidar_index0_deg` / 0.5 |
| Position | pose frame (m) | map frame of the scenario (m) | `PoseTransform` (rotation, then offset) |
| Heading | degrees clockwise from +y | the same (compass degrees) | plus the rotation |
| Surge u | forward positive | forward positive | none |
| Sway v | **positive to port** | **positive to starboard** | sign flipped |
| Yaw rate r | deg/s, clockwise positive | the same | none |
| Rudder | — | +100 % turns to starboard | the vessel's sign is −1 |
| Propulsion | — | rpm units (cruise 6) | S2 = rpm / 24 × 100 |

---

## 4. `p3_bridge.py`

### 4.1 Start-up: threads, paths and the simulator's modules

@code field_deployment/DYNAMIC/p3_bridge.py | from __future__ | os.environ

The safety layer was evaluated with one numerical thread, so the thread-count variables of the
maths libraries are set to 1. They must be set before `numpy` is imported, because the libraries
read them when they load. `setdefault` keeps any value already set.

@code field_deployment/DYNAMIC/p3_bridge.py | import argparse | raise ImportError

- `HERE` is this file's folder; `SIM_ROOT` the simulator project (`../../static_dynamic_obstacles`);
  `SIM_SRC` its source folder.
- **Module shadowing.** The field folder also holds Paper 2's own `asv_lidar.py` and
  `lidar_pooling.py`. Python imports the first module of a name it finds on its search path
  (`sys.path`), so the simulator's source is put **first**. If one of those modules was already
  imported from the wrong folder, the import is refused rather than mixing two versions. For this
  reason every bridge script imports `p3_bridge` before anything else.

@code field_deployment/DYNAMIC/p3_bridge.py | import asv_lidar | S2_LIMITS

- The simulator modules used:
  - `asv_lidar` (the LiDAR model), `constants` (`cfg`), `corridor` (basin geometry), `curriculum`;
  - `emergency_stop` (the latch, section 6), `observation`;
  - the safety layer (`safety_estop`, `safety_v21`), `scenario`;
  - `train_formulation` (the training set-up and policy loading), and the environment class.
- `curriculum.apply_stage(tf.PROPULSION_STAGE)` sets the propulsion constants of the deployed
  policy's final training stage: throttle range 0 to 12 rpm units about the cruise value 6. Every
  evaluation of the policy applies the same stage.
- `DEFAULT_MODEL` is the deployed checkpoint (SAC, seed 0). `EXPECTED_MODEL_SHA256` is its
  fingerprint: any other file is refused (section 4.6).
- `E1_CLASS` and `E1_OPTIONS` select the safety layer configuration E1: the V21 filter with a
  2.5 s prediction window, triggered by the boundary and targets, without the braking fallback.
- `COMPACT_DROP` lists bulky diagnostic fields left out of the logs by default.
- `RUDDER_SIGN = -1`: the vessel's rudder command has the opposite sign to the simulator's.
  `S2_LIMITS` is the vessel's propulsion range, −100 (full astern) to +100.

### 4.2 Sensor frames and the live environment

@code field_deployment/DYNAMIC/p3_bridge.py::SensorFrame

One decision's input, already in the simulator's frame and units:

- `t`: the frame time;
- `ranges`: 720 ranges (m);
- `pose`: (x, y, heading);
- `ego`: (surge, sway to starboard, yaw rate);
- `pose_stale`: no new pose line arrived for this frame, so the previous pose was reused;
- `missed_cycles`: how many whole decision intervals were skipped since the previous frame.

@code field_deployment/DYNAMIC/p3_bridge.py::_Draw

The environment decides whether a pose is "stale" by drawing a random number and comparing it
with `pose_stale_prob`. `_Draw` is a stand-in random generator that always returns the same value
(0.0). Combined with `pose_stale_prob` set to 1 or 0 (below), the draw then says "stale" exactly
when the bridge knows the pose is stale.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv.__init__

`LiveEnv` **inherits** from the simulator's `ASVLidarEnv`: it is the same class with a few methods
replaced. The constructor turns off everything that simulates the sensors' imperfections or
randomises the vessel:

- the emergency-stop layer of training;
- vessel randomisation and slow starts;
- LiDAR beam dropout, detection dropout, track velocity noise and random pose staleness.

The real data already carry their own imperfections. It then:

- disables the pose noise;
- **replaces the LiDAR's `scan` method** with `_supplied_scan`;
- installs the fixed draw.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv._supplied_scan

In simulation, `lidar.scan` casts rays against the scene. Here it takes the measured ranges
instead:

1. It checks there are 720 finite values.
2. It passes them through the simulator's own sensor model: `apply_min_range`, the 1 m dead zone
   (closer returns read as nothing), and `_degrade`, the aft mask where the hull blocks the view
   (dropout being off).
3. It pools them into sectors (`_pool`), exactly as a simulated scan is processed.

The environment's perception code then reads `lidar.ranges` without knowing where the scan came
from.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv._sample_ego

In simulation, the measured ego motion is the true motion plus noise. Here the stored values
already *are* the measurement, so they are returned as they are.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv._load_generated

Loading a scenario normally creates simulated target vessels. On the water the target is real and
seen only through the LiDAR, so the list of simulated targets is emptied.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv._perceive

Runs before the environment's own perception step:

1. **Pose and ego.** When the frame's pose is fresh, it overwrites the environment's pose and ego
   attributes; on a stale frame the previous ones stay. The environment never treats its first
   frame as stale, so the first frame's pose is always used.
2. **Staleness.** `pose_stale_prob` becomes 1 for a stale frame and 0 otherwise. With the fixed
   draw of 0.0, the environment's own staleness rule (draw < probability) gives exactly the
   bridge's flag.
3. **Missed frames.** For each missed decision interval, the tracker's prediction time grows by
   one step (`UPDATE_RATE`, 0.5 s), so the tracks are extrapolated over the whole gap.
4. The environment's own `_perceive` then runs unchanged:
   - the gate against the map polygon;
   - the 27 pooled sectors;
   - the boundary rays;
   - clustering and the tracker;
   - encounter classification.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv.begin

The first decision: the scenario (map, path, panels) is loaded through the environment's normal
`reset`, given a copy of the scenario. The reset perceives the first frame and returns the first
observation. A seeded reset installs a new random stream, so the fixed draw is put back afterwards.

@code field_deployment/DYNAMIC/p3_bridge.py::LiveEnv.observe

Every later decision. It is the environment's `step`, without the physics:

1. It stores the frame and the action that was **executed** since the last decision; the
   observation includes that action.
2. It advances the clock and step count, counting any missed intervals.
3. It perceives, builds the observation (`_get_obs`), and records the observation's health
   statistics, as `step` does.

### 4.3 Precomputed stopping profiles

The encounter classification asks, at every decision, whether slowing down would clear the target
(`colregs.context.slowdown_clears`). That test integrates a stop of the identified vessel model
(`stopping._profile`) from the measured surge, rounded to 1 cm/s, and caches the result. A long
simulation fills the cache early. A bridge starts with it empty, and the measured surge jumps
between values, so every new value cost about 0.55 s once. In the July logs, 32 of 49 decisions
took longer than 0.5 s for this reason.

The fix is a table of the function's own results for every surge from 0 to 300 cm/s, computed in
advance and loaded at start-up.

@code field_deployment/DYNAMIC/p3_bridge.py | STOPPING_TABLE | return h

- `_stopping_sources` lists the files the profiles depend on: the stopping, ship, emergency-stop
  and constants modules, and the identified model's files in `bluefin/`.
- `stopping_fingerprint` is a SHA-256 hash over those files' names and contents and over the
  relevant constants. A table built from older sources has a different fingerprint and is refused.

@code field_deployment/DYNAMIC/p3_bridge.py::_TabledProfile

A callable object that replaces `stopping._profile`. It answers from the table, and passes any key
outside the table (a surge above 3 m/s, an unknown mode) to the real function. It counts hits and
misses.

@code field_deployment/DYNAMIC/p3_bridge.py::_native_profile

@code field_deployment/DYNAMIC/p3_bridge.py::build_stopping_table

Computes every entry with the real function, for both stopping modes (`latch`, the emergency stop;
`coast`, propulsion off), and saves it with its fingerprint (`python p3_bridge.py
--build-stopping-table`, a few minutes).

@code field_deployment/DYNAMIC/p3_bridge.py::use_stopping_table

Installs the table if it exists and its fingerprint matches. Before installing, it **spot-checks**
three entries spread over the table against the real function, and refuses the table if any
differs. The returned dictionary goes into the run's log, so each run records whether the table
was used.

@code field_deployment/DYNAMIC/p3_bridge.py | class _NativeStopping | return _NativeStopping()

A *context manager* (used as `with native_stopping(): ...`) that puts the real function back for
the duration of a block, for the bench's simulator reference runs, and restores whatever was
installed afterwards.

### 4.4 Scenario geometry

@code field_deployment/DYNAMIC/p3_bridge.py::field_scenario

Builds a basin scenario from a start and a goal, the way the simulator builds one:

- `corridor.build_basin` makes the channel (boundary and reference path);
- the own ship's heading points from start to goal, with $\psi = \operatorname{atan2}(\Delta x, \Delta y)$,
  which gives degrees clockwise from +y;
- there are no simulated targets (`no_target`).

Known panels are stored for the log and the window only: perception sees them through the real
scan.

@code field_deployment/DYNAMIC/p3_bridge.py::layout_scenario

Paper 2's basin layouts L1 to L3, the field trials' obstacle layouts.

@code field_deployment/DYNAMIC/p3_bridge.py::load_test_case

A scenario from the simulator's test set v4, by its ID, with its episode seed. The cached scenario
is checked against the set's definition file (a digest of the scenario, and the seed), so a stale
cache cannot be used by mistake.

@code field_deployment/DYNAMIC/p3_bridge.py::geometry_record

The geometry written to the run's header: the case, start and goal, the boundary polygon, the path
and the panels.

### 4.5 From telemetry to a sensor frame

@code field_deployment/DYNAMIC/p3_bridge.py::PoseTransform

Maps the vessel's localisation frame (SLAM's map) onto the scenario's map frame: a clockwise
rotation by θ about the origin, then a shift:

$$x_m = x\cos\theta + y\sin\theta + d_x,\qquad y_m = -x\sin\theta + y\cos\theta + d_y,\qquad \psi_m = \psi + \theta$$

`anchored` builds the transform that puts one telemetry position exactly at one map position. This
is the July rule: the first pose received is placed at the path start.

@code field_deployment/DYNAMIC/p3_bridge.py::PoseTransform.turned

@code field_deployment/DYNAMIC/p3_bridge.py::frame_to_sensor

Turns a decoded frame into a `SensorFrame`, applying the conventions of section 3:

1. The scan must have 720 beams. It is rotated so that bin 0 is dead ahead.
2. The pose goes through the transform.
3. The sway's sign is flipped (port positive → starboard positive).
4. `pose_point="sensor"`: if the telemetry pose belongs to the LiDAR, mounted `LIDAR_OFFSET_M`
   ahead of the reference point, the position is moved back along the heading. The sway also loses
   the lever-arm term: a point ahead of the turning centre moves sideways at r·L, so
   $v_{ref} = v_{sensor} - r L$ (r in rad/s). Whether the vessel's pose is the LiDAR's or the hull's
   was a calibration question (O-9); `origin` (default) assumes the hull reference.

@code field_deployment/DYNAMIC/p3_bridge.py::missed_cycles

The number of whole decision intervals skipped: the gap divided by 0.5 s, rounded, less one. A
normal 0.5 s gap gives 0, and a 1.0 s gap gives 1.

### 4.6 The policy

@code field_deployment/DYNAMIC/p3_bridge.py::sha256_file

Hashes a file in 1 MB blocks, so even a large file never has to fit in memory at once.

@code field_deployment/DYNAMIC/p3_bridge.py::Policy

Loads the checkpoint with every safeguard:

1. PyTorch uses one thread (stable timing).
2. The file's hash must equal the expected one: the checkpoint Paper 3 reports, nothing else.
3. The run's `config.json` beside it is read and compared with the code's constants
   (`check_formulation`).
4. The model is loaded with the training code's algorithm table (SAC) on the CPU.
5. Its observation space must have the same keys and shapes as the code's.
6. `EpisodeActor` wraps the model the way evaluation runs it: deterministic actions, and any
   per-episode state handled.

`act` returns the two actions as a float32 array.

@code field_deployment/DYNAMIC/p3_bridge.py::check_formulation

Compares the run record with the constants the bridge runs with:

- the rudder limiter must be off;
- the observation schema and its size (70) must match;
- the propulsion stage and its parameters (delta, floor, ceiling) must match;
- every recorded constant that the code also defines must be equal.

Any difference stops the program at start-up with the list of problems. A wrong constant never
reaches the water.

### 4.7 Command resolution

@code field_deployment/DYNAMIC/p3_bridge.py::Command

The issued command:

- the rudder in the simulator's convention (±100 %);
- the rpm (negative under a stop);
- the S2 value;
- the **executed action**: the action that the next observation reports as carried out;
- the source of the command: the policy, the layer, the layer's brake, or the operator.

`message()` writes `$CMD,<vessel rudder>,<S2>` with the vessel's rudder sign, and S2 clipped to
[−100, 100].

@code field_deployment/DYNAMIC/p3_bridge.py::resolve_command

This is exactly how the simulator's `step` turns an action into a command, without the physics:

1. Both actions are clipped to [−1, 1].
2. **Rudder** = 100 × a0. The rudder rate limiter must be off, as in training.
3. **Propulsion** = cruise + delta × a1, clipped to [floor, ceiling] (or fixed at cruise when the
   throttle is disabled).
4. **Overrides.** The operator's latch wins when it holds. Otherwise, in active mode, a layer brake
   commands full astern while the measured surge is above the stop speed, and zero below it. An
   override sets S2 directly, and the rpm is derived from it.
5. **Executed action** = the rudder and rpm actually commanded, mapped back to [−1, 1]. Under a
   stop, the observation therefore shows the policy what really happened, as in training.

### 4.8 The safety layer in shadow or active mode

@code field_deployment/DYNAMIC/p3_bridge.py::SafetyDecision

One decision of the layer:

- the command it issues (active) or would issue (shadow), and whether that differs from the
  policy's;
- whether it braked, why, and its mode;
- the decision index of a stop commitment;
- its run time, its diagnostics and its planned trajectory.

@code field_deployment/DYNAMIC/p3_bridge.py::SafetyLayer.__init__

Checks that E1's options are still those of the boundary-and-targets trigger, then creates the
filter.

@code field_deployment/DYNAMIC/p3_bridge.py::SafetyLayer.decide

1. It saves a copy of the layer's own actuator model before deciding (needed in `issued`).
2. It runs the filter on the environment's current perception and the policy's action, and times
   it.
3. The brake flag is read from the environment. In **shadow** mode it is cleared at once: nothing
   the layer decides is acted on.
4. It packs the result and keeps counts: decisions, changes, and the first decision at which it
   would have intervened.

@code field_deployment/DYNAMIC/p3_bridge.py::SafetyLayer.issued

Tells the layer what command actually went out, as the simulator's `step` does after every
decision.

In shadow mode the layer may have proposed a different rudder than the one sent (the policy's).
The layer models its own rudder actuator, so that model must follow the command really issued.
The actuator state is therefore restored to its copy from before the decision, and advanced with
the issued rudder instead.

The layer's plan memory and its stop commitment stay its own. Once it would have stopped, it keeps
believing it stopped, as it would on the water.

### 4.9 The bridge and the shadow runner

@code field_deployment/DYNAMIC/p3_bridge.py::Decision

@code field_deployment/DYNAMIC/p3_bridge.py::Bridge

`Bridge.decide` is the whole decision for one sensor frame:

1. **Observation.** On the first frame the environment is started (`begin`). On every later frame,
   the next observation is built with the previous decision's executed action (`observe`).
2. **Policy.** The action is computed from the observation.
3. **Active layer** (only if given): the layer may change the action or brake.
4. **Command**, resolved as in section 4.7, with the operator's override if the latch holds.
5. **The live program's last word** (`adjust`, only if given): the command may be replaced, by the pause
   or by the limit on the layer's braking (section 7.5). The simulator has no such step, so the parity
   checks run without it.
6. In active mode the layer is told about the issued command.
7. The executed action is kept for the next observation. The time of each part is recorded.

Shadow mode does **not** go through here. The shadow layer reads the same inputs after the command
has gone, so its run time (up to about 1 s on hard decisions) never delays a command.

@code field_deployment/DYNAMIC/p3_bridge.py::ShadowRunner

The shadow layer with its own `LiveEnv`, fed the bridge's frames and actions. Perception is
deterministic, so the same inputs give the same environment state. The runner's observation is
compared with the bridge's, and any difference is reported (`obs_matches_bridge`).

@code field_deployment/DYNAMIC/p3_bridge.py::shadow_inline

The layer's decision, then the issued command it is told about: the order of the simulator's `step`.

@code field_deployment/DYNAMIC/p3_bridge.py::shadow_worker

The function run in a separate process (section 7.3):

1. It installs the stopping table and builds the runner, then says `ready`.
2. It writes a header line, then one record per decision: the layer's decision, whether the
   observations matched, and the timings. `queue_wait` is how long the item waited in the queue;
   `behind_frame` is how far the layer is behind the bridge.
3. It sends a short summary of each decision back for the window. A `None` in the queue ends the
   worker, which then reports its totals.
4. Ctrl+C and a closed terminal reach this process too. It ignores them and lets the bridge end it
   once the queue is empty. If the bridge was killed, the worker notices within 5 s that its parent
   is gone and ends.

`time.time()` is used for the times that cross processes, because it is the same clock in every
process.

@code field_deployment/DYNAMIC/p3_bridge.py::shadow_item

What the worker needs from one decision: the sensor frame, the previous executed action, the
policy's action, the issued rudder and rpm, the observation to compare with, and the time it was
queued.

### 4.10 Logging helpers

@code field_deployment/DYNAMIC/p3_bridge.py::jsonable

Makes any value writable as JSON:

- dictionaries, lists and dataclasses are converted recursively;
- arrays become lists;
- infinite and not-a-number floats become strings (JSON has no such numbers);
- anything else becomes its text representation.

@code field_deployment/DYNAMIC/p3_bridge.py::without_keys

@code field_deployment/DYNAMIC/p3_bridge.py::obs_equal

@code field_deployment/DYNAMIC/p3_bridge.py::obs_record

@code field_deployment/DYNAMIC/p3_bridge.py::track_record

@code field_deployment/DYNAMIC/p3_bridge.py::perception_record

- `without_keys` drops the bulky diagnostic keys.
- `obs_equal` compares two observations key by key, exactly.
- `obs_record` writes an observation as lists of floats.
- `track_record` writes one tracked object: identifier, position, velocity, speed, course, whether
  it is confirmed and dynamic, and its hit, miss and age counts.
- `perception_record` writes all tracks and every encounter context. The context fields ending in
  `_true` (ground truth, which exists only in simulation) are left out.

@code field_deployment/DYNAMIC/p3_bridge.py::safety_record

@code field_deployment/DYNAMIC/p3_bridge.py::decision_record

One line of `decisions.jsonl`:

- the sensor input (ranges, pose, ego, staleness, missed cycles);
- the previous executed action;
- the full observation and the action;
- the command (simulator values, vessel rudder, S2, source, executed action, message text);
- the timings.

The perception and safety parts are filled in by the caller.

With `--target-hull` the line also has `target_hull`: the target's state and the hull's pose, every static square's state and place, and the
beams changed by the drawing. The ranges of the sensor input stay the measured ones. `logged_sensor` gives the drawn scan back, and
`target_hull.shapes` the drawn shapes.

@code field_deployment/DYNAMIC/p3_bridge.py::logged_sensor

@code field_deployment/DYNAMIC/p3_bridge.py::source_hashes

@code field_deployment/DYNAMIC/p3_bridge.py::git_head

@code field_deployment/DYNAMIC/p3_bridge.py::constants_record

@code field_deployment/DYNAMIC/p3_bridge.py::run_header

The first line of every run log. It records:

- the model (path and hashes) and the safety configuration;
- the constants that define the formulation;
- the geometry;
- the repository version (`git_head`) and the SHA-256 of every Python source file in the
  simulator and the field folder.

A run can therefore be traced to the exact code and model that produced it.

@code field_deployment/DYNAMIC/p3_bridge.py | if __name__ | print(use_stopping_table

Run as a program, the module only builds (and then checks) the stopping table.

---

## 5. Kept from the July bridge (`p3_link.py`)

`udp_live_p3.py` uses two pieces of the July 2026 bridge (`udp_live_rl.py`, kept as it was flown in
`../STATIC/`). They are copied unchanged into `p3_link.py`, so the Paper 3 folder holds no July
module and the bridge does not import the July bridge's display, model and test-case files.

@code field_deployment/DYNAMIC/p3_link.py | # The stop | S2_ESTOP_FLOOR

The stop latch is imported from the simulator's source (section 6), appended to the path so the
field folder's own modules keep precedence. The policy's S2 is 0 to 100 (forward only); only the
latch can command down to full astern (−100).

### 5.1 Pose pairing: `PoseSync`

@code field_deployment/DYNAMIC/p3_link.py | # Pose/LiDAR | POSE_WAIT_S

**Problem.** The decoder makes a frame when the LiDAR line arrives and gives it the pose it last
saw. The vessel sends each cycle's pose line a few milliseconds before or after the LiDAR line. On
the cycles where the pose came second (443 of 1,085 in July), the policy acted on the previous
cycle's pose, 0.5 s old.

**Rule.** A frame waits for a pose stamped within `POSE_MATCH_S` (0.1 s) of it. If none comes
within `POSE_WAIT_S` (0.3 s) of wall time, it goes ahead with the old pose and is counted stale. A
lost pose line therefore costs one stale frame, never a stalled controller.

@code field_deployment/DYNAMIC/p3_link.py::PoseSync

- `_matches`: the decoder's latest pose time is within 0.1 s of the frame's time.
- `_with_latest_pose`: a copy of the frame with the decoder's latest pose and velocity.
  `dataclasses.replace` copies a dataclass with some fields changed.
- `_account`: counts the release (and whether it was stale), and records how long the frame waited
  and how old its pose is.
- `push(line, now)` feeds one line to the decoder, then:
  - **sync off:** every frame is released at once, and its freshness is still recorded, so both
    modes can be compared from the logs;
  - **a new frame:** a frame still held is discarded (`superseded`). The new frame is released at
    once if its pose already matches, otherwise it is held;
  - **a new pose while a frame is held:** if the pose matches, the held frame is released with it
    (fresh);
  - **the wait expired:** the held frame is released with the old pose (stale).

### 5.2 The stop latch, per frame: `apply_emergency_stop`

@code field_deployment/DYNAMIC/p3_link.py::apply_emergency_stop

Runs the latch (section 6) once per frame:

1. A pending request (the E key) starts a stop.
2. `update` advances the latch and returns the S2 override, or `None` when idle.
3. When idle, the policy's S2 passes through, clipped to the forward range. Under a stop, the
   override is clipped to the allowed range.

The speed given is the **signed** surge, not the speed over ground. Moving astern must read as
"stopped or less", or a latch reading unsigned speed would keep commanding astern while the vessel
gathers sternway.

### 5.3 Shared exits: `field_common.py`

Not from July: written on 2026-12-23 and shared with the relay, the logger and the manoeuvre sender.

@code field_deployment/DYNAMIC/field_common.py::stop_on_signals

A closed terminal or `kill` ends the program as Ctrl+C does, through its own exit path.

@code field_deployment/DYNAMIC/field_common.py::uninterrupted

Used around the zero commands of an exit.

@code field_deployment/DYNAMIC/field_common.py::options_given

Tells an option that stands in the command from one that has its default: only the first replaces CONFIG.

@code field_deployment/DYNAMIC/field_common.py::relay_link

The link of the logger and the manoeuvre sender: the relay of `--pose-source` or of CONFIG on this computer. With `--server-ip` or
`--server-port` the parser's own defaults stay, which is the direct link to the vessel (5050, local port 5000).

@code field_deployment/DYNAMIC/field_common.py::bind_udp

The socket owns its port. A second program on the same port gets an error at its start, instead of
silently receiving nothing.

@code field_deployment/DYNAMIC/field_common.py::Server.__init__

The tool's side of the link. Both relays run for a whole session, and a relay goes on streaming for some
seconds to a tool that has left it.

@code field_deployment/DYNAMIC/field_common.py::Server.accepts

Only the server's own datagrams are read. On this computer the port has to match, because the relays
differ in nothing else. The vessel is recognised by its address alone: the port it answers from has not
been measured.

@code field_deployment/DYNAMIC/field_common.py::Server.greet

`START` is repeated until the first answer. A relay is then told `HERE` every `START_EVERY_S`; the
vessel's own program gets nothing more.

---

## 6. The operator stop latch: `emergency_stop.py`

In shadow mode this is the only stop the program itself can command: the operator presses E.
COLREGs Rule 8(e) allows a vessel to "take all way off by stopping or reversing her means of
propulsion".

The module is designed as a *latch*, a small state machine, rather than an action available to the
policy. The policy's action space is forward-only, and reversing is a rare, explicit event with a
single entry. The module imports nothing from the simulator, so the identical code runs in training
and in the bridge.

```text
 IDLE ──request──▶ BRAKING  (S2 = −100 until speed ≤ stop_speed, at most max_brake_s)
                       │
                       ▼
                   HOLDING  (S2 = 0; after min_hold_s with release, or after max_hold_s)
                       │
                       ▼
                   IDLE     (control returns to the policy)
```

@code static_dynamic_obstacles/src/emergency_stop.py | IDLE = " | S2_STOP =

The three state names and the two S2 values used: full astern, and zero.

@code static_dynamic_obstacles/src/emergency_stop.py::StopEvent

A record of one stop: why, when and at what speed it was requested, when the vessel stopped and
was released, the distance covered while braking, and whether braking gave up. `time_to_stop_s`
is derived.

@code static_dynamic_obstacles/src/emergency_stop.py::EmergencyStop

- **Parameters.**
  - `stop_speed` (0.05 m/s): what counts as stopped;
  - `min_hold_s` (2 s): the shortest hold before release is allowed;
  - `max_hold_s` (10 s): an unconditional release, so a target stopped dead ahead cannot pin the
    vessel for ever;
  - `max_brake_s` (8 s): braking gives up after this, in case reverse thrust is weaker than
    modelled or the speed reads wrong.
- **`request`** starts a stop only from IDLE. A request during a stop is absorbed: restarting it
  would reset the hold timer at every step and the `max_hold_s` exit would never be reached.
- **`update`**, once per control step:
  1. adds the time step to the time spent in the current state;
  2. in BRAKING, moves to HOLDING when the speed is at or below `stop_speed`, or when braking has
     lasted `max_brake_s` (marked "gave up");
  3. in HOLDING, returns to IDLE after `min_hold_s` if release is allowed, or after `max_hold_s`
     regardless;
  4. returns −100 while braking, 0 while holding, and `None` when idle.
- `stop_speed` is not zero, because a speed estimated from 0.1 m poses never reads exactly zero.

@code static_dynamic_obstacles/src/emergency_stop.py::s2_to_rpm

@code static_dynamic_obstacles/src/emergency_stop.py::rpm_to_s2

The linear map between S2 and the simulator's rpm units, S2 = rpm / 24 × 100, extended through
zero: full astern (−100) is −24 rpm units. How much reverse thrust that gives is a separate,
unmeasured property (`ship.REVERSE_THRUST_EFFICIENCY`).

@code static_dynamic_obstacles/src/emergency_stop.py::stop_required

The trigger used by training's safety layer, not by the operator. It fires only when an encounter
meets all of these:

- it is **engaged**;
- the own ship **gives way**;
- it is **in extremis** (closest approach inside the required distance, under 5 s away);
- the **compliant turn is not admissible**;
- **stopping actually clears** the target. A head-on target runs onto a stopped ship, so stopping
  there would not help.

It deliberately does not stop a vessel that could still turn, does not stop when being overtaken,
and reads perceived data only, never ground truth.

@code static_dynamic_obstacles/src/emergency_stop.py::danger_passed

True when no engaged encounter is still in extremis and closing. A negative TCPA means the closest
approach is already behind.

---

## 7. `udp_live_p3.py`

### 7.1 Imports and module constants

@code field_deployment/DYNAMIC/udp_live_p3.py | from __future__ | from p3_link

`p3_bridge` is imported **first**, so the simulator's modules take precedence (section 4.1). The
rest is the standard library, numpy, simulator modules, the decoder and `p3_link` (section 5).

@code field_deployment/DYNAMIC/udp_live_p3.py | # CONFIG: the choices | ESTOP_MAX_BRAKE_S

The settings of a run started by hand, each with its allowed values. The rudder sign, the port and the pose layout are not to be
changed on the water without a check. Section 7.11 shows how they are read.

@code field_deployment/DYNAMIC/udp_live_p3.py | # The July | _INTEGER

- `JULY_DIR` is the July folder (`../STATIC/`), read only by `--test-case` for the July test
  cases.
- `LINE_KINDS` names the decoder's line patterns, for counting.
- `OTHER_LINES_MAX` caps how many unrecognised lines are kept per decision record. All of them are
  in `telemetry.log` anyway.

@code field_deployment/DYNAMIC/udp_live_p3.py::not_decodable

Protects the decoder. It reads every bracketed line as a LiDAR scan, so an IMU record in brackets
would raise inside it, or pass as a scan of the wrong size. This function returns a reason to
refuse such a line:

- an empty list;
- values that are not integers;
- a count other than 720.

Every real LiDAR line logged so far (53,058 lines) has exactly 720 integers, so no real scan is
refused.

### 7.2 Geometry from the command line

@code field_deployment/DYNAMIC/udp_live_p3.py::scenario_from_args

Exactly one geometry source:

- `--scenario`: a named set-up (`setups.py`). A field test case prints its sheet: the encounter
  type, the layout, where the own ship passes at cruise, and the target's start, heading and speed.
- `--case`: a test set v4 scenario and its seed.
- `--layout`: L1 to L3.
- `--test-case`: the July cases (`../STATIC/test_run.py`), for replaying July logs.
- `--start` and `--goal`: a basin leg.

@code field_deployment/DYNAMIC/udp_live_p3.py::test_case_scenario

@code field_deployment/DYNAMIC/udp_live_p3.py::goal_reached

@code field_deployment/DYNAMIC/udp_live_p3.py::path_heading

@code field_deployment/DYNAMIC/udp_live_p3.py::path_start

@code field_deployment/DYNAMIC/udp_live_p3.py::make_latch

- `goal_reached` is the simulator's goal test (`ASVLidarEnv._reached_goal`) on the current
  estimated pose: within 0.5 m of the goal, or within 1.25 m of the path's end and 1.6 m of the
  path, and not past the end. The bridge never steps its environment, so the environment's own
  goal distance and path errors are not kept up; the test projects the pose onto the path
  without changing anything. `--stop-at-goal` uses it.
- `path_heading` is the path's direction at the own ship's start, in the bridge's convention
  (degrees clockwise from +y), for the check of the start heading.
- `path_start` is where the environment starts the own ship on the path, which is where the first
  pose is anchored.
- `make_latch` builds the operator's stop latch from the options. An auto-release of 0 means
  never.

### 7.3 Where the shadow layer runs

Two interchangeable *sinks* receive each decision for the shadow layer. Both have the same methods
(`__call__`, `poll`, `close`). The bench replay adds a third of its own (`p3_shadow_replay.py`):

@code field_deployment/DYNAMIC/udp_live_p3.py::InlineShadow

In this process, on the bridge's own environment, after the command has gone (`--shadow-inline`).
Simple, but its run time delays the next frame.

@code field_deployment/DYNAMIC/udp_live_p3.py::WorkerShadow

**The default.** The layer runs in a separate process (`spawn`: a fresh Python interpreter), fed
through a queue:

- the constructor starts the process and waits for `ready` (up to 180 s, while it loads);
- each decision is just put on the queue, which takes microseconds;
- `poll` collects the worker's summaries for the window without waiting;
- `close` sends the end marker, says how many decisions are left (after a run of the usual length the wait is 14 to 28 s), waits for the worker to process every queued decision (up to
  15 min), and returns its totals.

The command path never waits for the layer.

### 7.4 Ego motion over the decision interval: `EgoWindow`

@code field_deployment/DYNAMIC/udp_live_p3.py::EgoWindow

**Problem.** The decoder differences each pose against the previous one. At the July stream rate
(2 Hz) that spans the 0.5 s decision interval. A 10 Hz stream spans only 0.1 s, and with positions
rounded to 0.1 m the position is unchanged on a quarter to over half of consecutive samples. The
speed then jumps between zero and about 1.4 times the true speed.

**Method.** Keep the last few seconds of pose lines and difference the newest against the line
whose age is nearest `window_s` (0.5 s by default), with the decoder's own formulas (section 4.8 of
`field_trials_link.md`). At 2 Hz that is the previous line, so the result equals the decoder's.

- `feed` takes every line in arrival order. Pose lines are read in the bridge's layout
  (`pose_map`, through `log_parser.POSE_MAPS`, the decoder's own definitions): `nov2026` by
  default, `july` for the July and February logs. LiDAR lines only set the time origin, as in
  the decoder.
- `_update` walks back through the stored poses, newest first, and keeps the one whose age is
  nearest the window. It stops once older lines can only be further away. Without any earlier
  pose, the last velocity is kept, as the decoder does.
- `apply` replaces a frame's velocities with the window's, but only if the frame's pose is the
  newest pose line. Otherwise the frame is left unchanged and the mismatch is counted. It runs when
  the frame is released, before newer pose lines are read (section 7.5).
- `_jump` looks for a jump of the position estimate: a step between two pose lines that the vessel
  cannot have made. The SLAM correction makes such steps. A jump enters the speed for one window, so
  the median jump of 0.13 m (recording of 2026-11-26) reads as 0.26 m/s. By default jumps are only
  counted; `--ego-jump-m` takes larger steps out of the speed by moving the older poses with them.

The yaw rate comes from the pose heading. The separate HDG readings are not used, because their
offset from the pose heading drifts within a run.

### 7.5 One frame, from line to logged decision: `FrameHandler`

@code field_deployment/DYNAMIC/udp_live_p3.py::MapPosition

Used with `--pose-source map` and `--origin start` only. The relay sends both poses; the join is made here, because
only the bridge knows the moment of SPACE. Working in steps, not in positions, keeps the noise of the two headings
before the start from showing as a false speed.

@code field_deployment/DYNAMIC/udp_live_p3.py::MapPosition.line

@code field_deployment/DYNAMIC/udp_live_p3.py::MapPosition.fix

@code field_deployment/DYNAMIC/udp_live_p3.py::MapPosition.unsteady

The map is compared with the odometry, not with itself, so a vessel that drifts while it waits counts as steady.
`STEADY_S` is longer than the 8 s SLAM needed after a reset; `STEADY_DEG` and `STEADY_M` are assumed values.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.__init__

Shared by the live loop and the bench replay. It holds the bridge, the transform (`None` until the
first pose under `--origin start`, or the start key), the wall headings (`walls`, section 7.9), the state of the automatic
stops, the pause, the latch, the shadow sink, the ego window, the counters and
the two log files. Its first line in `telemetry.log` is the run's configuration (`#P3CONFIG`).

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.note_line

Every received line is written to `telemetry.log` **first**, as received. A line that must not be
decoded is kept with its reason and announced once per reason; the function returns why. Every
other line is counted by kind. Unrecognised lines (IMU, anything new)
are kept for the decision record.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.take

1. Logs the line, then feeds it to the pose sync. A refused line is replaced by an empty one, so
   that a frame waiting for its pose still times out on schedule.
2. When a frame is released, its velocities are set from the ego window here, not in `handle`.
   Several datagrams may be waiting, and newer pose lines read before the frame is handled would
   shift the window.
3. A decoder exception is caught, counted and kept, never raised: an unexpected line type cannot
   stop a session.
4. A scan between two decisions (`SCAN`, from a relay with `--all-scans`) is logged and counted first of all, and leaves here. It never
   reaches the pose sync or the ego window: ten plain LiDAR lines a second would make the decisions uneven, and
   a frame that waits for its pose would be replaced by the next one, so that a lost pose no longer shows. With `--target-hull` it is kept
   for `look_between`.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._keep_between

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.look_between

- They are looked at in the order of time, before the decision scan that follows them is drawn, also after a backlog.
- The live loop calls it as soon as nothing else waits, so that the next command need not wait for them. When they are looked at does not
  change what is found.
- An error in one of them is noted and costs that scan only. It sends no command.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.handle

Any error while handling a frame is logged, and **zero propulsion is sent**
(`$CMD,0.00,0.00`); the program carries on with the next frame.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._handle | def _handle | override

1. **Decimation.** A frame less than 0.4 s after the last decision is skipped (counted). A faster
   telemetry stream is thus reduced to the decision rate.
2. **Anchor.** Without a start key, the first frame anchors the transform (`anchor`, below); with one,
   that was done at the press.
3. **Sensor frame** in the simulator's conventions, with the staleness flag and the missed
   intervals. With `--correct-heading` the heading correction is brought up to date first (`_follow_walls`).
4. **Operator latch.** It is run with the time step since the last decision and the measured surge.
   A pending E request starts a stop. A pending release is consumed once the latch leaves HOLDING.
   State changes are printed. While the latch is active, its S2 becomes the override.

With `--target-hull`, the scans between are looked at before step 3, with the correction of the decision before them. After it the target's hull and the static squares are drawn into the
sensor frame (section 7.10).

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._handle | decision | t_shadow

5. **Decision.** `Bridge.decide`, with `_issue` (below) as its last step.
6. **Automatic stops** (section 7.7). With `--stop-at-goal`, the goal test and the end-of-path test
   run on this frame's pose. A number of decisions in a row without a fresh pose
   (`--max-stale-frames`) also stops the run.
7. **Command.** While the run is stopped, `$CMD,0.00,0.00` replaces the policy's command, which is
   still logged. The operator's latch comes before an automatic stop, because its astern command
   would be lost otherwise, and so does the braking of a safety layer in control (`_layer_may_brake`). The message is sent at once and the send time taken.
8. On the first decision, the run header is written.
9. The decision is handed to the shadow sink, after the command has gone.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._handle | record = | return decision

10. **A stop by a safety layer in control** is announced once, with a bell. From then on the panel shows it.
11. **The decision record**, on the frame's clock:
   - the bridge's record plus the perception (tracks, contexts) and the active layer's decision;
   - the raw telemetry values, including the decoder's sway with its port-positive sign;
   - how fresh the pose was, how long the frame waited, and the span of the ego estimate;
   - the unrecognised lines since the last decision;
   - the latch state, whether the command was sent, the message actually sent (`sent_message`), the
     kind of automatic stop (`auto_stop`, and `goal_stop` for the goal), and the timings.
     `lidar_line_to_sent` is the time from the LiDAR line's arrival to the command, including the wait for the pose.
     `stamp_to_sent` starts at the scan's arrival at the relay instead, so that it includes the time a
     frame waited behind a slow decision; it is logged only when the relay stamps with this computer's
     clock.
12. A one-line `#P3` summary goes into `telemetry.log` (decision index, stamp, actions, command,
    source, latch state; the message actually sent, with the kind of an automatic stop as its source), so
    the raw log alone shows what was sent.
13. The estimated position is added to the window's track.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.anchor

Builds the transform that puts this pose at the path start. The path is never turned to the vessel. With
`--heading walls`, the rotation is the
one measured on the pool walls (section 7.9), so the vessel starts at its true heading; without a wall in the
scans it raises an error and nothing is anchored. With `--heading received` (the default) the rotation is
`--map-rotation`, 0 by default, and the heading passes unchanged. The rotation is printed and kept in the
summary as `anchor_rotation_deg`. With `--correct-heading` the start is that of `--heading walls`, whichever is given, and the
correction starts from its rotation.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._follow_walls

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._sensor

The correction reaches the policy, the hull, the squares and the scans between through this one place.

| Source of x and y | Steps of x and y | Heading | Surge and sway | Yaw rate |
| --- | --- | --- | --- | --- |
| odometry | turned by the correction, about the vessel's present place | turned | unchanged: steps and heading turn together | unchanged |
| `/map_odom` | the rotation of the start: they do not follow the odometry's heading | turned | resolved anew along the corrected heading | unchanged |

The yaw rate never contains the correction: it is formed from the received headings.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.correction_deg

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._issue

Called by `Bridge.decide` between the resolved command and everything that is told about it, so the
layer and the next observation see what really went out:

- the window's keys are read once more, so a key pressed during a slow decision acts on this command;
- the operator's stop passes unchanged;
- the braking of a safety layer in control ends in zero commands, once the measured surge is at the
  latch's stop speed or after the latch's longest braking time (8 s). It stays ended until the layer
  stops asking for it;
- in a pause, and once Esc was pressed, zeros go.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler._layer_may_brake

After the goal or the end of the path the layer may still brake, on a pose that is still measured.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.note_event

@code field_deployment/DYNAMIC/udp_live_p3.py::zero_command

The zero command with its executed action, (0, −1): what the next observation carries.

### 7.6 Video and the operator panel

@code field_deployment/DYNAMIC/udp_live_p3.py::VideoRecorder

Records the panel to MP4 without slowing the commands. It is on by default whenever the window
is open (`display.mp4` in the run folder); `--no-record-video` turns it off.

- at most one frame per 1/fps is copied from the window, as raw RGB bytes
  (`pygame.image.tobytes`: about 5 ms for 1280 × 720, against about 25 ms for
  `surfarray.array3d`, with the same pixels);
- the colour conversion (the bytes read as a height × width × 3 array, pygame's RGB to OpenCV's
  BGR) and the encoding run in a writer thread;
- the queue holds at most two seconds of frames. When it is full, the newest frame is dropped and
  counted, instead of memory growing without bound.

@code field_deployment/DYNAMIC/udp_live_p3.py::Display

The operator's window (1280 × 720):

- keys: SPACE starts, pauses and continues (section 7.8), Esc quits, E requests the stop, R releases it;
- left side: the status lines;
- right side, the map, with the scenario's fixed size scaled to fit:
  - the boundary, the panels, the reference path and the track;
  - the LiDAR returns, drawn from the sensor's mounting position (`tracking.sensor_origin`);
  - each track as a circle, orange if dynamic, with a 2 s velocity vector;
  - the own ship with its heading;
- a banner in large type with a frame around the window for a stop or lost telemetry (section 7.7);
- a warning when another window has the keyboard, because the keys then do not reach this one.

@code field_deployment/DYNAMIC/udp_live_p3.py::status_lines

The panel's text:

- the run, its geometry, the safety mode and whether commands are sent;
- the line, decision, backlog, stale and error counts;
- the latest pose, ego motion, action and command (with the vessel's rudder value and its source),
  marked NOT SENT when something else went out, and the message last sent;
- the tracks and the encounter contexts;
- with `--correct-heading`, the present correction, and why it is kept when the walls cannot be followed;
- the timings and the operator stop's state;
- the layer's latest decision: its reason, whether it would change the command, its stop
  commitment, and how many decisions the shadow worker is behind.

### 7.7 Automatic stops and the watchdog

Two faults and two ends of a run make the bridge send `$CMD,0.00,0.00` for the rest of the run:

| Kind | Condition | Option |
| --- | --- | --- |
| telemetry lost | no decision for 1.5 s, after the first one | `--watchdog-s` |
| pose lost | 3 decisions in a row without a fresh pose | `--max-stale-frames` |
| goal | the goal reached | `--stop-at-goal` |
| path end | the vessel past the end of the path without reaching the goal | `--stop-at-goal` |

None commands astern. After the goal and the end of the path a safety layer in control may still brake. The vessel coasts, and the radio-control override stops it.

@code field_deployment/DYNAMIC/udp_live_p3.py::FrameHandler.stop

Only the first stop counts. It is printed with a bell, written to `decisions.jsonl` as a line of type
`stop`, and kept for the summary.

@code field_deployment/DYNAMIC/udp_live_p3.py::past_path_end

@code field_deployment/DYNAMIC/udp_live_p3.py::panel_banner

The banner of an automatic stop comes first, because the operator then has to act on the vessel; then the
operator's own stop, then a stop by the safety layer, then the pause.

@code field_deployment/DYNAMIC/udp_live_p3.py::seconds_since

The stamp carries no date, so the difference is taken to the nearest half day.

@code field_deployment/DYNAMIC/udp_live_p3.py::Watchdog

The frame handler only runs when a frame arrives, so it cannot notice that no frame arrives. The
watchdog is called once per pass of the main loop instead:

- `check` stops the run when no decision was made for the limit. It covers a lost LiDAR, a lost link,
  repeated errors and a clock stepped back.
- While a run is stopped, the zero command is repeated every 0.75 s, so one lost datagram does not
  matter. The period is longer than a decision interval, so a repeat never falls between the commands
  of two frames.
- Lost telemetry also overrides the operator's latch, which needs the measured surge to end its
  braking. When telemetry returns, the run stays stopped but the E key works again (`decided`).

### 7.8 Start, pause and continue: `StartKey`

@code field_deployment/DYNAMIC/udp_live_p3.py::StartKey

One key, SPACE, with three meanings:

| State | SPACE |
| --- | --- |
| waiting | starts the policy when every check passes, otherwise refused with the missing check named |
| running | pauses: a zero command at once, decisions go on with the zero command as the executed one |
| paused | continues, if the link, the LiDAR and the pose are fresh |

It is ignored after an automatic stop or a stop by the layer, and while the operator's stop holds.

- `look` sees every released frame. It keeps the last 3 s for the checks, and says whether the bridge
  decides on the frame: not while waiting, and after the start only on scans newer than the pose the
  frame was anchored at.
- `streams` and `mark` are the checks. With the frame anchored at the start, the placement on the mark
  is judged by eye, helped by the distances to the walls. The heading, measured on the walls
  or as received, has to lie within 10° of the path (`HEADING_DEG`). It is read before the first SPACE only; no heading stops a run. `points` says the angle in words.
- `preview` places the last scan as a start would, so that the panel shows the vessel and the pool before the start.
- `tick` sends the zero commands while waiting.
- `press` drops a press less than 0.5 s after the last one. A held key keeps renewing that time, so it
  counts once.
- `start` anchors the frame at the latest pose, logs the press and arms the watchdog.
- `lines` and `banner` are its part of the panel.

A pause is not a brake: the vessel coasts, and a safety layer in control cannot brake meanwhile.

@code field_deployment/DYNAMIC/udp_live_p3.py::warm_up

The first decision loads the map and the policy's kernels, which takes longer than the later ones. It
is made on a second bridge, so the run's own bridge begins fresh. Its environment stays, as the map that the
panel draws before the start (`map_env`).

### 7.9 The heading from the pool walls: `pool_walls.py`

The vessel drifts between being let go and the start, so its heading in the pool is measured from the LiDAR
scan. With `--heading received`, the default, this is a check: `walls_say` gives the difference in words, a warning above
`WALLS_DEG` (3°), and it never refuses the start. With `--heading walls`, the fallback, the frame is turned by it.

@code field_deployment/DYNAMIC/pool_walls.py::wrap

@code field_deployment/DYNAMIC/pool_walls.py::renamed

@code field_deployment/DYNAMIC/pool_walls.py::scan_walls

1. **Coarse.** The points are turned by angles 0.5° apart. At the walls' own angle they pile up in few
   cells of 0.1 m across the walls; the angle with the highest pile is kept.
2. **Fine.** For each of the four sides, a line is fitted to the points of the fullest cell. It counts as a wall
   from 5 m of length, which a panel or a hull does not reach.
3. The heading is the mean of the walls' angles, weighted by points and length squared.

@code field_deployment/DYNAMIC/pool_walls.py::WallHeading

@code field_deployment/DYNAMIC/pool_walls.py::WallHeading.add

@code field_deployment/DYNAMIC/pool_walls.py::WallHeading.scatter

- `rotation` is the wall heading minus the received heading of the same scan. It does not depend on how
  the vessel turns meanwhile, so a drifting vessel gives a steady value.
- The walls give the heading up to a multiple of 90°. Of the four rotations that fit, the one nearest
  to `--map-rotation` (0 by default) is taken. The vessel may point any way; the pose frame has to be known
  within 45°.
- `difference` is the check of the received heading. It is known up to 90°, so a frame a quarter turn off reads as
  agreement.
- With `--heading walls`, `problem` refuses the start with fewer than 4 scans with walls in the last 3 s, no wall in the last scan, a rotation
  more than 35° from the expected one (at 45° two walls fit equally well), or one that scatters by more than 2°. A frame
  turned by more than 55° looks like one turned the other way and is not noticed: the operator sees it on the panel.
- An angle between the LiDAR's zero and the bow would go straight into the heading.

@code field_deployment/DYNAMIC/pool_walls.py::WallCorrection

@code field_deployment/DYNAMIC/pool_walls.py::WallCorrection.add

- Only with `--correct-heading`, off by default. One scan is used per decision, as measured, before a hull or a square is drawn.
- `problem` and `counts` name why the rotation was kept: no fresh heading, no walls, fewer than 4 of 6 scans with walls, or scatter.
- The median is 1.25 s old on average: a drift of 20° in 60 s leaves an error of 0.4°.
- A step of the heading by less than the scatter limit is followed after four decisions; a larger one after six.

### 7.10 The target's hull and the static squares: `target_hull.py`

The target's hull lies below the LiDAR's plane. The scan meets only the square pillar in its middle, much
smaller than the hulls the policy was trained with. With `--target-hull` (off by default) the pillar is looked for in each scan, and a
hull of 1.48 m x 0.65 m is drawn around it before the sensor model and perception. The static obstacles are pillars too, thinner
than the 1 m squares of training, so a 1 m square is drawn around each. The measured scan is kept and logged beside it.

@code field_deployment/DYNAMIC/target_hull.py::TargetHull

@code field_deployment/DYNAMIC/target_hull.py::TargetHull.look

Every scan is looked at, and only a decision's scan is drawn into. The scans between two decisions add sightings; their returns
are not merged into the policy's scan. What counts scans or goes in steps does so once per decision, whatever the number of scans:

| | Per decision |
| --- | --- |
| `turns`, the median of the walls' heading | the decision's scan only |
| `Still.learn` | all scans up to a decision count as one |
| `Square.move` | one step, to the mean of the findings since the last |
| `Track.moves_along` | the largest step left out is the largest within `STEP_S`, one decision interval |

A scan between two decisions is left out while the received heading differs from the walls' by more than `MOVED_DEG`. When the frame's
heading drifts, a pillar at rest seems to move; two sightings a second lose it, ten would follow it.

@code field_deployment/DYNAMIC/target_hull.py::TargetHull.draw

1. The pool walls are read from the scan. They show by how much the received heading is late or early in this scan
   (`_heading_error`), and which returns lie on a wall (`_in_pool`).
2. The rest of the scan is searched for pillars, and the target chosen among them (`_look`). A frame without a fresh pose is
   not searched.
3. The state follows: `found` in this scan; `kept`, unseen for up to `--hull-hold-s`, with the hull carried on along its track;
   `lost` after that; before the first sighting `waiting`, a pillar at rest near the start mark, or `not found`.
4. The simulator's own raycast gives the range of the hull (while found or kept) and of the squares on every beam, and the
   nearest of these and the measurement is taken.

@code field_deployment/DYNAMIC/target_hull.py::TargetHull.pillars

A group is too wide or too deep for a pillar when it exceeds the diagonal, or the side, by 0.15 m. The returns lie on the near faces, so
the middle is set behind them, by an amount that follows from the known side.

@code field_deployment/DYNAMIC/target_hull.py::TargetHull._look

- Every pillar near the field case's line is followed. The nearest pairs of track and pillar are joined first, so an obstacle beside the
  target keeps its own returns.
- A followed pillar becomes the target when it moves along the case's line, at half the case's speed or more, inside the box
  where the case's target runs. **At rest it gets no hull, not even on the start mark:** one scan
  cannot tell it from an obstacle.
- Something else that moves along the line at about that speed is taken for the target.

@code field_deployment/DYNAMIC/target_hull.py::Track

@code field_deployment/DYNAMIC/target_hull.py::Track.moves_along

@code field_deployment/DYNAMIC/target_hull.py::Still

Every place that has given returns for 4 s holds something static, and its returns are left out of the search. The slowest target leaves a
place within 3 s.

@code field_deployment/DYNAMIC/target_hull.py::Square

@code field_deployment/DYNAMIC/target_hull.py::Square.look

1. Before it is found, only pillars within 0.8 m of the layout mark count, and not those nearer to the target than to the mark
   (`_is_target`). The pillar must stand still for as long as the target would need for 0.3 m, and 1 s at least. The square then appears at the
   pillar, not at the mark.
2. After that it stays to the end of the run. The new findings move it once per decision (`Square.move`), by a share of the difference, 0.2 m at most.

If the target is later found on the track that a square was given to, the square is withdrawn.

@code field_deployment/DYNAMIC/target_hull.py::shapes

@code field_deployment/DYNAMIC/target_hull.py::TargetHull._turn

@code field_deployment/DYNAMIC/target_hull.py::TargetHull.say

### 7.11 Options, CONFIG, set-up and the main loop

@code field_deployment/DYNAMIC/udp_live_p3.py::build_parser

The network options keep the July bridge's names and defaults. Abbreviations are off, so a July
option that this bridge lacks fails instead of silently matching another. `--heading received`
(the default) takes the pose topic's heading as it is, so the odometry reset sets the path's direction;
`--heading walls` (2026-12-27) measures it on the pool walls (section 7.9), and `--correct-heading` (2026-12-30) goes on
following them during the run. `--stop-at-goal` sends zero commands once the goal is reached; without
astern the vessel then coasts. The stop limits of section 7.7 and
`--ego-jump-m` were added on 2026-12-23. `--start-now` (bench only) starts the policy at the first LiDAR
scan without the start key.

`build_parser` knows nothing of CONFIG, so the bench tools and the tests, which call it, have the defaults written here.

@code field_deployment/DYNAMIC/udp_live_p3.py::config_table

@code field_deployment/DYNAMIC/udp_live_p3.py::read_config

Every wrong value is listed at once, with its name in CONFIG and the allowed values, before anything is opened.

@code field_deployment/DYNAMIC/udp_live_p3.py::apply_config

Called only when the script runs as a program and without `--start-now`. The hull needs a field case, so another geometry on the
command line switches it off unless `--target-hull` is given too. An own server brings back the July link with its port 5000.

@code field_deployment/DYNAMIC/udp_live_p3.py::geometry_name

@code field_deployment/DYNAMIC/udp_live_p3.py::next_run_id

@code field_deployment/DYNAMIC/udp_live_p3.py::settings_table

@code field_deployment/DYNAMIC/udp_live_p3.py::say_settings

@code field_deployment/DYNAMIC/udp_live_p3.py::settings_lines

@code field_deployment/DYNAMIC/udp_live_p3.py::target_hull_problem

@code field_deployment/DYNAMIC/udp_live_p3.py::setup

Everything except the socket and the window, shared with the bench replay:

1. The rudder sign is applied, and the stopping table installed (or a warning printed).
2. The run folder is created. A run ID used before is refused, so no run overwrites another.
3. The scenario, the policy (with its checks) and the bridge are built, with an active layer only
   for `--safety active`.
4. The shadow sink is chosen. A caller can give its own (`make_shadow`), as the bench replay does.
5. The transform is set up for `--origin map`.
6. The configuration record (options, geometry, seed, start point, clocks, code version and
   hashes) is written.
7. The frame handler is built.

@code field_deployment/DYNAMIC/udp_live_p3.py::finish

Closes the shadow sink (waiting for its backlog) and writes `summary.json`:

- the settings in use (`settings`) and the names of those from the command line (`from_command_line`);
- the counts of lines, decisions, skips, errors and lines not decoded;
- the pose sync's released, stale and superseded counts;
- the shadow and active layer totals;
- the press of the start key (`start_press`) and the pauses (`paused`, `pauses`);
- every operator stop;
- the position jumps (`pose_jumps`, `pose_jump_max_m`);
- the automatic stop (`auto_stop`: kind, reason and decision);
- the pose source, the relay's description (`relay`) and the datagrams of other senders
  (`datagrams_ignored`);
- `anchor_rotation_deg` and `goal_stop_at_decision` (`None` when unused).

@code field_deployment/DYNAMIC/udp_live_p3.py::send_zero_on_exit

The zero command on exit: `$CMD,0.00,0.00` (rudder centred, zero propulsion) three times, 50 ms
apart, unless the run is in no-send mode. A send that fails is reported and the others still go.
Ctrl+C and a closed terminal are ignored meanwhile (`field_common.uninterrupted`). It returns the count sent, which the summary
records as `exit_zero_sent`. Without it the vessel would be left on the last command the policy
issued. A process killed outright (`kill -9`, power loss) sends nothing, so the radio-control
override and the operator remain the stop of last resort.

@code field_deployment/DYNAMIC/udp_live_p3.py::note_relay

Called when the relay's `#RELAY` line arrives. A relay with another pose source than `--pose-source` ends
the run before a frame is decided. The map relay read without `--pose-source` gives a warning, in the terminal and on the panel for the
whole run: the heading then comes from `/map_odom`. Nothing is refused, so the July use of `--server-port` stays as it was.

@code field_deployment/DYNAMIC/udp_live_p3.py::main | def main | print(f"[UDP

1. The case as a word is `--scenario`; a misspelt one is refused with the names. CONFIG then fills in what the command line leaves
   open (`by_hand`), the run gets its name, and all settings are printed. Option checks: the panel video is on whenever the window is open (`--no-record-video` turns
   it off); `--record-video` with `--headless` is an error, and so are `--headless` without `--start-now`, `--heading walls` or `--correct-heading` with
   `--origin map`, `--pose-source` together with `--server-ip` or `--server-port`, and
   `--pose-source odom` with `--origin map`.
2. The port is tried before the set-up, which takes several seconds, so a port held by another
   program is known at once. Then the set-up, the warm-up, the socket, and the first `START`.

@code field_deployment/DYNAMIC/udp_live_p3.py::main | def send | last_line

3. `send` sends a message, or does nothing in no-send mode. A failed send is counted and does not end
   the bridge.
4. The decoder (the layout of `--pose-map`, 720 beams) and the pose sync are created, then the
   window and its recorder (on by default). If the video cannot be opened, the run goes on without it.

@code field_deployment/DYNAMIC/udp_live_p3.py::main | last_line: | handler.shadow

5. **The loop.** `keys` reads the window's keys. It is called once per pass, and again by the frame handler
   before a command goes out.
   1. The keys, then the zero commands while waiting for the start.
   2. `START` is repeated until something arrives, with a hint at what may be missing.
   3. **Drain the socket:** every datagram waiting is read (the first wait is 20 ms, then none). Those of
      another sender are dropped, the others passed through `take`. Frames released by the pose sync are collected.
   4. **Act on every released frame, in order**, once the policy has started. After the first decision (which loads the map) a
      backlog can build up. It is caught up, never dropped, because the tracker and the
      observation assume one scan per decision interval. The backlog size is counted.
   5. The watchdog is checked, then the shadow summaries are collected.

@code field_deployment/DYNAMIC/udp_live_p3.py::main | banner =

   6. The window is redrawn, with the checks before the start and the banner of section 7.7 or 7.8.
   7. Bench limits (`--max-frames`, `--idle-exit-s`) can end the loop.
6. **Ending** (Ctrl+C, Esc, a closed terminal, a limit or an error): the zero command goes out three times (not in
   no-send mode), then the socket is closed, the video finished, the summary written and the
   window closed. The folder of a run that never started is renamed, so its identifier stays free.

---

## 8. Output files

All under `p3_runs/<run-id>/`:

| File | Content |
| --- | --- |
| `decisions.jsonl` | a header line (model, safety configuration, constants, geometry, code hashes), then one line per decision: sensor input, observation, action, command, perception, timings, latch state; a line of type `stop`, `pause` or `continue` where one happened |
| `shadow.jsonl` | a header, then one line per shadow decision of the safety layer |
| `telemetry.log` | `#P3CONFIG`, then every received line as received, with a `#P3` summary line after each decision, and `#P3START`, `#P3PAUSE` and `#P3CONTINUE` lines |
| `summary.json` | totals for the run |
| `display.mp4` | the operator panel as shown, whenever the window is open (`--no-record-video` turns it off) |

`.jsonl` ("JSON lines") files hold one JSON object per line, so they can be read line by line and
survive an interrupted run.

## 9. Glossary

| Term | Meaning |
| --- | --- |
| Decision interval | 0.5 s (`UPDATE_RATE`), the simulator's step and the policy's control period |
| Executed action | the action that was actually carried out (after overrides), mapped back to [−1, 1]; part of the next observation |
| Shadow mode | the safety layer decides and is logged but never acts (decision D-4) |
| Active mode | the safety layer sits between the policy and the command |
| E1 | the safety layer configuration evaluated for Paper 3 (`safety_v21.SafetyFilterV21EC`, 2.5 s window) |
| Pose sync | pairing each LiDAR frame with the pose line of the same cycle |
| Stale pose | a frame whose own pose line never arrived; the previous pose is used |
| Stopping profile | the time and distance of a simulated stop from a given surge |
| Latch | a state machine that, once triggered, stays in its state until its own exit conditions hold |
