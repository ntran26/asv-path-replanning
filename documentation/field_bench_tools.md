<!-- Built by documentation/tools/build_code_docs.py from templates/field_bench_tools.md and the source code; edit the template or templates/descriptions, not this file. -->
# Field trials: bench and check tools

Code reference for the tools that check the Paper 3 bridge and the telemetry link without the
vessel. All are in `asv-lidar/field_deployment/DYNAMIC/` and write their results under
`p3_bench/`.

| Tool | Question it answers |
| --- | --- |
| `p3_parity_replay.py` | Does the bridge decide exactly as the simulator does, decision by decision? |
| `p3_shadow_replay.py` | Does the bridge run cleanly on real field logs, in process and over UDP, and can its logs be replayed offline? |
| `p3_timing.py` | How long does each part of a decision take on this computer? |
| `ros2_relay_check.py` | Does the ROS 2 relay reproduce the vessel's own log? |
| `ego_estimate_check.py` | How good are the possible estimates of surge, sway and yaw rate? |
| `p3_closed_loop.py` | Does the bridge steer a vessel that answers its commands to the goal? |
| `position_check.py` | How far off are the two pose topics at the end of a run? |
| `p3_disturbance_study.py` | How do pose jumps and false moving objects change those runs? |
| `p3_stop_tests.py`, `field_script_tests.py`, `calibration_tests.py` | Do the automatic stops, the link programs and the calibration report work? |

The bridge itself is described in `field_trials_bridge.md`, and the relay in
`field_trials_link.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Test the bridge and the link on a laptop, without the vessel. |
| **Input** | test-set episodes, saved logs or a simulated vessel |
| **Output** | tables and `summary.json` files under `p3_bench/` |
| **Run** | `python p3_parity_replay.py`, then `python p3_closed_loop.py` |
| **Read first** | [field_trials_bridge.md](field_trials_bridge.md) |
| **Read next** | [field_trial_analysis.md](field_trial_analysis.md) |

## Contents

- [1. `p3_parity_replay.py`: the bridge against the simulator](#1-p3_parity_replaypy-the-bridge-against-the-simulator)
- [2. `p3_shadow_replay.py`: the bridge on the July logs](#2-p3_shadow_replaypy-the-bridge-on-the-july-logs)
- [3. `p3_timing.py`: run time per decision](#3-p3_timingpy-run-time-per-decision)
- [4. `ros2_relay_check.py`: relay log against the vessel's log](#4-ros2_relay_checkpy-relay-log-against-the-vessels-log)
- [5. `ego_estimate_check.py`: own-motion estimates](#5-ego_estimate_checkpy-own-motion-estimates)
- [6. `p3_closed_loop.py`: the bridge steering a simulated vessel](#6-p3_closed_looppy-the-bridge-steering-a-simulated-vessel)
- [7. `p3_disturbance_study.py`: the same runs, disturbed](#7-p3_disturbance_studypy-the-same-runs-disturbed)
- [8. `position_check.py`: the two pose topics against the walls](#8-position_checkpy-the-two-pose-topics-against-the-walls)
- [9. The test scripts](#9-the-test-scripts)
- [10. Reading the results](#10-reading-the-results)
- [Index](#index)

---

## 1. `p3_parity_replay.py`: the bridge against the simulator

### 1.1 Purpose and method

The bridge replaces the simulator's sensors with measured data. If the replacement is right, then
feeding the bridge **the simulator's own sensor stream** must reproduce the simulator's decisions
exactly. For each selected episode of test set v4:

1. **Simulator pass.** The episode is run in `ASVLidarEnv`. At every decision the sensor stream is
   recorded as the environment perceived it: the scan after the sensor model, the estimated pose,
   the measured ego motion and the staleness flag. So are the observation, the action, the command
   and the safety layer's decision.
2. **Bridge pass.** A `Bridge` is fed only that sensor stream.
3. **Comparison**, required at every decision:
   - the observation, all 70 values, **exactly equal**;
   - the action, the issued command and the executed action, equal;
   - the safety layer's decision: branch, command, brake, stop commitment, plan and every
     diagnostic, run times excepted.

Two safety configurations are run per episode:

- **`shadow`:** the simulator with the layer off (the reported behaviour), and E1 in shadow beside
  it. On the bridge side the shadow layer runs inline, and again through the worker's code path
  (`ShadowRunner`).
- **`active`:** E1 in the loop under the stop protocol. Here the simulator side is also checked
  against the **recorded traces** of the reported E1 runs, so the reference is the configuration
  the paper reports.

A separate **telemetry check** (reported, not required) encodes the stream as vessel telemetry
lines and decodes it again, to test the beam order, the axes and the sign of each ego component,
and to measure how much the field's 0.1 m resolution moves the observation.

```bash
python p3_parity_replay.py
python p3_parity_replay.py --cases TS4:BAS-CR-CV-013,TS4:FS-NT-023 --modes shadow
```

Result on this laptop: 32 of 32 runs pass, 1,497 decisions, traces 16 of 16.

### 1.2 Imports and cases

- `p3_bridge` comes first (simulator modules ahead of the field folder's).
- `estop_protocol` is the simulator-side stop protocol of the reported E1 runs, loaded from the
  safety diagnostics folder.
- `DEFAULT_CASES` are 16 episodes chosen for coverage: stops, target contacts, interventions, every
  encounter class, the basin layouts L1 to L3, a channel, a null encounter and a leg without a
  target.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L42"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 42–81 (40 lines)</summary>

```python
from __future__ import annotations

import p3_bridge as pb  # first: puts the simulator's modules ahead of this directory's

import argparse
import contextlib
import copy
import io
import csv
import glob
import gzip
import itertools
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

import constants as cfg
import tracking
from env import ASVLidarEnv
from log_parser import BluefinStreamDecoder
from ship import LIDAR_OFFSET_M

sys.path.insert(1, os.path.join(pb.SIM_ROOT, "tools", "diagnostics", "safety"))
import estop_protocol  # noqa: E402

E1_RUNS = os.path.join(pb.SIM_ROOT, "results", "safety_dev", "testset_v4_main", "runs")
OUT_ROOT = os.path.join(pb.HERE, "p3_bench", "parity")

# Stops, target contacts, interventions, every encounter class, the basin layouts L1-L3,
# a channel, a null encounter and a no-target leg (outcomes from the recorded E1 runs).
DEFAULT_CASES = (
    "TS4:BAS-CR-CV-013", "TS4:BAS-CR-CV-037", "TS4:CH-HO-CV-088", "TS4:P2-L1-CRP-FIX-05",
    "TS4:BAS-HO-NC-071", "TS4:BAS-BO-CV-061", "TS4:BAS-HO-RE-081", "TS4:BAS-CR-CV-051",
    "TS4:P2-L1-CRS-VAR-08", "TS4:P2-L2-CRP-VAR-14", "TS4:P2-L3-HO-FIX-05", "TS4:BAS-OT-RE-022",
    "TS4:FS-NT-023", "TS4:BAS-NU-CV-004", "TS4:BAS-BO-RE-006", "TS4:CH-HO-NC-005",
)
```

</details>

<a id="p3_parity_replay.restart_track_ids"></a>

#### `restart_track_ids()`

Start the track numbers at 1 again, so that two runs can be compared.

```python
restart_track_ids() -> None
```

**How it works**

Track identifiers come from one counter shared by the whole program. It is restarted before every
pass, so the simulator pass and the bridge pass number their tracks the same way, as two separate
programs would.

**Used by** [`simulate`](#p3_parity_replay.simulate), [`replay`](#p3_parity_replay.replay), [`replay_worker_path`](#p3_parity_replay.replay_worker_path), [`telemetry_check`](#p3_parity_replay.telemetry_check), [`p3_timing.timed_pass`](#p3_timing.timed_pass) and 2 more

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L84), lines 84–85</sub>

```python
def restart_track_ids() -> None:
    tracking._next_track_id = itertools.count(1)
```

<a id="p3_parity_replay.comparable"></a>

#### `comparable()`

A decision's diagnostics as JSON, run times and the bulky keys left out.

```python
comparable(details) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `details` | `Dict` | the diagnostics |

**Returns** `Dict`

**How it works**

Prepares a decision's diagnostics for comparison: converted to JSON form, with run times (any key
ending in `seconds`) and the bulky keys removed.

**Used by** [`compare_decision`](#p3_parity_replay.compare_decision), [`compare_trace`](#p3_parity_replay.compare_trace)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L88), lines 88–96</sub>

```python
def comparable(details: Dict) -> Dict:
    """A decision's diagnostics as JSON, run times and the bulky keys left out."""
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if not str(k).endswith("seconds")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return strip(pb.jsonable(pb.without_keys(details, pb.COMPACT_DROP)))
```

Walks two nested structures in parallel and returns a description of the first difference found,
with its path (for example `.details.plan[3]`), or `None` if they are equal. With a tolerance,
floats may differ by at most `tol` relative to their size. The tolerance is used only against the
recorded traces: those were recorded on Windows, where the maths library rounds the last digits
(15th to 17th significant digit) of a few clearances differently. Everything that reaches a
command is always compared exactly.

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L99), lines 99–104</sub>

```python
# Tolerance for float diagnostics when a run is compared with the recorded E1 traces only. The
# traces were recorded on Windows; on Linux the maths library rounds the last digits of a few
# filter clearances differently (B-8, 2026-11-25: 15th-17th significant digit). Everything that
# reaches a command (observation, action, command, changed and brake) is still compared exactly,
# and the bridge-against-simulator comparison on one machine stays exact (tol = 0).
TRACE_FLOAT_TOL = 1e-9
```

<a id="p3_parity_replay.first_difference"></a>

#### `first_difference()`

Where two nested values first differ.

```python
first_difference(a, b, path='', tol=0.0)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `a`, `b` |  | the two values |
| `path` | `''` | position in the structure, for the message |
| `tol` | `0.0` | largest difference accepted |

**Returns** the message, or None when they agree

**Example**

```python
>>> first_difference({"x": [1, 2]}, {"x": [1, 3]})
'.x[1]: 2 vs 3'
```

**Used by** [`compare_decision`](#p3_parity_replay.compare_decision), [`compare_trace`](#p3_parity_replay.compare_trace)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L107"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 107–128 (22 lines)</summary>

```python
def first_difference(a, b, path="", tol=0.0):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: present on one side only"
            d = first_difference(a[k], b[k], f"{path}.{k}", tol)
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: lengths {len(a)} and {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]", tol)
            if d:
                return d
        return None
    if a == b:
        return None
    if tol and isinstance(a, float) and isinstance(b, float) and abs(a - b) <= tol * max(1.0, abs(a), abs(b)):
        return None
    return f"{path}: {a!r} vs {b!r}"
```

</details>

### 1.3 The simulator reference pass

<a id="p3_parity_replay.sensor_from_env"></a>

#### `sensor_from_env()`

The sensor stream as the environment perceived it: what the bridge receives.

```python
sensor_from_env(env) -> pb.SensorFrame
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` | `ASVLidarEnv` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**Returns** `pb.SensorFrame`

**How it works**

The sensor frame as the environment perceived it, which is exactly what the bridge would receive
on the water.

**Used by** [`simulate`](#p3_parity_replay.simulate), [`synthetic.simulate`](field_trial_analysis.md#synthetic.simulate)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L134), lines 134–138</sub>

```python
def sensor_from_env(env: ASVLidarEnv) -> pb.SensorFrame:
    """The sensor stream as the environment perceived it: what the bridge receives."""
    return pb.SensorFrame(t=float(env.elapsed_time), ranges=np.asarray(env.raw_ranges, dtype=np.float64).copy(),
                          pose=tuple(env.estimated_pose()), ego=tuple(env._measured_ego()),
                          pose_stale=bool(env.pose_stale), missed_cycles=0)
```

<a id="p3_parity_replay.simulate"></a>

#### `simulate()`

Run one episode in the simulator and keep what the bridge would receive.

```python
simulate(built, seed, mode, policy, pose_stale_prob=0.0) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `built` |  |  | the generated episode (`Scenario`) |
| `seed` | `int` |  | seed of the random numbers |
| `mode` | `str` |  | safety mode: `off`, `shadow` or `active` |
| `policy` | `pb.Policy` |  | the deployed policy (`Policy`) |
| `pose_stale_prob` | `float` | `0.0` | probability that a pose is missing; 0 in every reported run |

**Returns** `Dict`

**How it works**

1. The track counter is restarted, and the safety version chosen (21 for active, 1 for off).
2. The environment is created and reset on the scenario. In active mode the E1 filter is installed
   in it, with the stop protocol.
3. At every step:
   - the sensor frame, the previous executed action, the observation and the **true** state are
     recorded;
   - the policy acts;
   - in shadow mode, the shadow layer decides before the step and is told the issued command after
     it;
   - in active mode, the protocol processes the step result, and the layer's decision is read back
     from the environment;
   - the command (rudder, rpm) and the executed action are recorded.
4. The episode ends at termination or truncation. The outcome is recorded: the protocol's outcome,
   a collision (and with what), the goal, or a time-out.

`pose_stale_prob` above 0 turns on the environment's own staleness model, to exercise the bridge's
stale-pose path. It is 0 in every reported run.

**Used by** [`main`](#p3_parity_replay.main), [`p3_timing.main`](#p3_timing.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L141"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 141–187 (47 lines)</summary>

```python
def simulate(built, seed: int, mode: str, policy: pb.Policy, pose_stale_prob: float = 0.0) -> Dict:
    """`pose_stale_prob` > 0 turns on the environment's own staleness model (off in every
    reported run), to exercise the bridge's stale-pose path."""
    restart_track_ids()
    cfg.SAFETY_VERSION = 21 if mode == "active" else 1
    env = ASVLidarEnv(render_mode=None, emergency_stop=mode == "active", low_speed_start_frac=0.0,
                      pose_stale_prob=pose_stale_prob)
    obs, _ = env.reset(seed=seed, options={"generated": copy.deepcopy(built)})
    if mode == "active":
        env._safety_v2 = pb.E1_CLASS(**pb.E1_OPTIONS)
        estop_protocol.install(env)
    shadow = pb.SafetyLayer("shadow") if mode == "shadow" else None
    actor = pb.tf.EpisodeActor(policy.model)
    rows, outcome = [], "timeout"
    while True:
        row = {"sensor": sensor_from_env(env), "executed_prev": env._executed_action.copy(),
               "obs": {k: v.copy() for k, v in obs.items()},
               "truth": (env.asv_x, env.asv_y, env.asv_h, env.u_body, env.v_body, env.asv_w)}
        action = np.asarray(actor(obs), dtype=np.float32).reshape(2)
        row["action"] = action.copy()
        decision = shadow.decide(env, action) if shadow is not None else None
        result = env.step(action)
        if shadow is not None:
            shadow.issued(env, env.rudder, env.rpm)
        else:
            result = estop_protocol.after_step(env, result, len(rows) + 1)
            filt = env._safety_v2
            decision = pb.SafetyDecision(
                out=np.full(2, np.nan, dtype=np.float32), changed=bool(env.safety_v2_changed),
                brake=bool(env._v2_brake), why=str(filt.last.get("why", "idle")),
                mode=str(filt.last.get("mode", "idle")), committed=filt.estop_committed_decision,
                seconds=0.0, details=copy.deepcopy(filt.last),
                plan=None if filt.plan is None else np.array(filt.plan))
        row.update(decision=decision, rudder_pct=float(env.rudder), rpm=float(env.rpm),
                   executed=env._executed_action.copy())
        rows.append(row)
        obs, _, term, trunc, info = result
        if term or trunc:
            if mode == "active" and env.estop_protocol["outcome"]:
                outcome = env.estop_protocol["outcome"]
            elif info.get("collided"):
                outcome = f"collision:{info['collision_kind']}"
            elif info.get("reached_goal"):
                outcome = "goal"
            break
    env.close()
    return {"rows": rows, "outcome": outcome}
```

</details>

### 1.4 The bridge pass

<a id="p3_parity_replay.replay"></a>

#### `replay()`

The bridge on the simulator's sensor stream.

```python
replay(built, seed, mode, policy, rows) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `mode` | `str` | safety mode: `off`, `shadow` or `active` |
| `policy` | `pb.Policy` | the deployed policy (`Policy`) |
| `rows` | `List[Dict]` | one entry per decision: sensor input, observation, action and command |

**Returns** `Dict`

**How it works**

The bridge receives each recorded sensor frame and nothing else of the simulator run. In shadow
mode an inline shadow layer decides after each command.

**Used by** [`main`](#p3_parity_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L193"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 193–207 (15 lines)</summary>

```python
def replay(built, seed: int, mode: str, policy: pb.Policy, rows: List[Dict]) -> Dict:
    """The bridge on the simulator's sensor stream.  It reads nothing else of the run."""
    restart_track_ids()
    layer = pb.SafetyLayer("active") if mode == "active" else None
    bridge = pb.Bridge(built, policy, seed=seed, layer=layer)
    inline = pb.SafetyLayer("shadow") if mode == "shadow" else None
    out = []
    for row in rows:
        decision = bridge.decide(row["sensor"])
        shadow = None
        if inline is not None:
            c = decision.command
            shadow = pb.shadow_inline(inline, bridge.env, decision.action, c.rudder_pct, c.rpm)
        out.append({"decision": decision, "shadow": shadow})
    return {"rows": out}
```

</details>

<a id="p3_parity_replay.replay_worker_path"></a>

#### `replay_worker_path()`

The shadow worker's code path, fed the bridge's own decision inputs.

```python
replay_worker_path(built, seed, bridged) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `bridged` | `List[Dict]` | the bridge's decisions, from `replay()` |

**Returns** `List[Dict]`

**How it works**

The shadow worker's code path, fed the bridge's own decision inputs.

**Used by** [`main`](#p3_parity_replay.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L210), lines 210–220</sub>

```python
def replay_worker_path(built, seed: int, bridged: List[Dict]) -> List[Dict]:
    """The shadow worker's code path, fed the bridge's own decision inputs."""
    restart_track_ids()
    runner = pb.ShadowRunner(built, seed=seed)
    out = []
    for item in bridged:
        d = item["decision"]
        decision, same, _ = runner.process(d.sensor, d.executed_prev, d.action, d.command.rudder_pct,
                                           d.command.rpm, obs=d.obs)
        out.append({"decision": decision, "obs_matches_bridge": same})
    return out
```

### 1.5 Comparisons

<a id="p3_parity_replay.compare_decision"></a>

#### `compare_decision()`

Compare two decisions of the safety layer.

```python
compare_decision(ref, got, compare_out) -> Optional[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ref` | `pb.SafetyDecision` | the expected decision |
| `got` | `pb.SafetyDecision` | the decision to test |
| `compare_out` | `bool` | compare the issued command too |

**Returns** `Optional[str]`

**How it works**

Two layer decisions are equal when these all match: the reason, the mode, whether the action was
changed, the brake, and the stop commitment; the command (in shadow mode); the plan (with
not-a-number values counted equal); and all diagnostics.

**Used by** [`compare`](#p3_parity_replay.compare)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L223), lines 223–232</sub>

```python
def compare_decision(ref: pb.SafetyDecision, got: pb.SafetyDecision, *, compare_out: bool) -> Optional[str]:
    for name in ("why", "mode", "changed", "brake", "committed"):
        if getattr(ref, name) != getattr(got, name):
            return f"{name}: {getattr(ref, name)!r} vs {getattr(got, name)!r}"
    if compare_out and not np.array_equal(ref.out, got.out):
        return f"out: {ref.out.tolist()} vs {got.out.tolist()}"
    if (ref.plan is None) != (got.plan is None) or (ref.plan is not None and not np.array_equal(
            ref.plan, got.plan, equal_nan=True)):
        return "plan differs"
    return first_difference(comparable(ref.details), comparable(got.details), "details")
```

<a id="p3_parity_replay.compare"></a>

#### `compare()`

Compare the simulator and the bridge, decision by decision.

```python
compare(case, mode, sim, bridged, worker) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `case` | `str` | name of the case |
| `mode` | `str` | safety mode: `off`, `shadow` or `active` |
| `sim` | `Dict` | result of `simulate()` |
| `bridged` | `Dict` | result of `replay()` |
| `worker` | `Optional[List[Dict]]` | decisions of the shadow worker's code, or None |

**Returns** `Dict`

**How it works**

For each decision: observation, action, command (rudder, rpm, executed action), layer, and, in
shadow mode, the worker's decision and observation. Each check counts mismatches and keeps the
first one with its decision index. The run passes only with no mismatch of any kind and equal
lengths.

**Used by** [`main`](#p3_parity_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L235"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 235–264 (30 lines)</summary>

```python
def compare(case: str, mode: str, sim: Dict, bridged: Dict, worker: Optional[List[Dict]]) -> Dict:
    first = {}
    counts = {"decisions": len(sim["rows"]), "obs": 0, "action": 0, "command": 0, "layer": 0,
              "layer_worker": 0, "worker_obs": 0, "layer_changed": 0, "layer_stop_at": None}
    for k, (ref, got) in enumerate(zip(sim["rows"], bridged["rows"])):
        d = got["decision"]
        checks = {
            "obs": None if pb.obs_equal(ref["obs"], d.obs) else "observation differs",
            "action": None if np.array_equal(ref["action"], d.action) else f"{ref['action']} vs {d.action}",
            "command": None if (ref["rudder_pct"] == d.command.rudder_pct and ref["rpm"] == d.command.rpm
                                and np.array_equal(ref["executed"], d.command.executed))
            else f"rudder {ref['rudder_pct']} vs {d.command.rudder_pct}, rpm {ref['rpm']} vs {d.command.rpm}",
        }
        theirs = got["shadow"] if mode == "shadow" else d.safety
        checks["layer"] = compare_decision(ref["decision"], theirs, compare_out=mode == "shadow")
        if worker is not None:
            checks["layer_worker"] = compare_decision(ref["decision"], worker[k]["decision"], compare_out=True)
            checks["worker_obs"] = None if worker[k]["obs_matches_bridge"] else "worker observation differs"
        for name, problem in checks.items():
            if problem:
                counts[name] += 1
                first.setdefault(name, f"decision {k}: {problem}")
        counts["layer_changed"] += int(ref["decision"].changed)
        if ref["decision"].committed is not None and counts["layer_stop_at"] is None:
            counts["layer_stop_at"] = k
    if len(sim["rows"]) != len(bridged["rows"]):
        first["length"] = f"{len(sim['rows'])} vs {len(bridged['rows'])}"
    passed = not first
    return {"case": case, "mode": mode, "outcome": sim["outcome"], "passed": passed, **counts,
            "first_mismatch": first}
```

</details>

### 1.6 The recorded traces

<a id="p3_parity_replay.recorded_trace"></a>

#### `recorded_trace()`

The recorded simulation of a case, or None.

```python
recorded_trace(case) -> Optional[List[Dict]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `case` | `str` | name of the case |

**Returns** `Optional[List[Dict]]`

**How it works**

Finds the recorded E1 run of the case: each attempt's identity file names its case and mode, and
the matching compressed trace is read.

**Used by** [`main`](#p3_parity_replay.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L270), lines 270–278</sub>

```python
def recorded_trace(case: str) -> Optional[List[Dict]]:
    for attempt in glob.glob(os.path.join(E1_RUNS, "ts4_final_e1_c*", "attempts", "[0-9][0-9][0-9].json")):
        identity = json.load(open(attempt))
        if identity.get("case") == case and identity.get("mode") == "v21_e1_estop_bt":
            path = os.path.join(os.path.dirname(os.path.dirname(attempt)), "traces",
                                f"{identity['attempt']:03d}_v21_e1_estop_bt.jsonl.gz")
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh]
    return None
```

<a id="p3_parity_replay.compare_trace"></a>

#### `compare_trace()`

Compare a simulation with its recorded trace.

```python
compare_trace(sim, trace) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `sim` | `Dict` | result of `simulate()` |
| `trace` | `List[Dict]` | the recorded decisions |

**Returns** `Dict`

**How it works**

Compares the simulator pass with the trace, decision by decision: the observation, the policy
action, the rudder and rpm commands, changed and brake, and the filter diagnostics (within the
float tolerance).

**Used by** [`main`](#p3_parity_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L281"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 281–302 (22 lines)</summary>

```python
def compare_trace(sim: Dict, trace: List[Dict]) -> Dict:
    first, bad = None, 0
    for k, (row, rec) in enumerate(zip(sim["rows"], trace)):
        problems = []
        if pb.obs_record(row["obs"]) != rec["observation"]:
            problems.append("observation")
        if row["action"].tolist() != rec["policy_action"]:
            problems.append("action")
        if row["rudder_pct"] / 100.0 != rec["rudder_command"] or row["rpm"] != rec["signed_rpm_command"]:
            problems.append("command")
        if row["decision"].changed != rec["changed"] or row["decision"].brake != rec["brake"]:
            problems.append("changed/brake")
        d = first_difference(comparable(row["decision"].details), comparable(rec["filter"]), "filter",
                             TRACE_FLOAT_TOL)
        if d:
            problems.append(d)
        if problems:
            bad += 1
            first = first or f"decision {k}: {', '.join(problems)}"
    length = len(sim["rows"]) == len(trace)
    return {"trace_decisions": len(trace), "trace_mismatches": bad, "trace_first": first,
            "trace_length_equal": length, "trace_passed": bad == 0 and length}
```

</details>

### 1.7 The telemetry check

<a id="p3_parity_replay.telemetry_lines"></a>

#### `telemetry_lines()`

One cycle as the vessel sends it: the pose line, then the LiDAR line.

```python
telemetry_lines(t, pose, ranges, decimals) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `float` | time stamp [s] |
| `pose` |  | x [m], y [m] and heading [deg] |
| `ranges` |  | range of every beam [m] |
| `decimals` | `int` | number of decimals in the pose |

**Returns** `List[str]`

**How it works**

The inverse of the decoder: one cycle written as the vessel sends it.

- The pose line holds (−y, x, −heading). The decoder's July layout gives back x = B, y = −A,
  heading = −C.
- The scan is in decimetres, counter-clockwise, with 0 for no return.
- The LiDAR line is stamped 3 ms after the pose line.

**Used by** `p3_closed_loop.Vessel.lines`, [`decode`](#p3_parity_replay.decode)

<sub>Source: [`field_deployment/DYNAMIC/p3_parity_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L314), lines 314–324</sub>

```python
def telemetry_lines(t: float, pose, ranges, *, decimals: int) -> List[str]:
    """One cycle as the vessel sends it: the pose line, then the LiDAR line.

    The inverse of `log_parser`: the pose line holds (-y, x, -heading); the scan is in
    decimetres, counter-clockwise, 0 for no return.
    """
    x, y, heading = pose
    p = f"[{_ts(t)}]{-y:+.{decimals}f},{x:+.{decimals}f},{-heading:+.{decimals}f}"
    r = np.asarray(ranges, dtype=np.float64)
    dm = np.where(r >= cfg.LIDAR_RANGE - 1e-9, 0, np.round(r * 10.0)).astype(int)[::-1]
    return [p, f"[{_ts(t + 0.003)}][{', '.join(str(v) for v in dm)}]"]
```

<a id="p3_parity_replay.decode"></a>

#### `decode()`

Send the sensor data through the text format and read it back.

```python
decode(rows, decimals, truth_pose, pose_point='origin') -> List[pb.SensorFrame]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rows` | `List[Dict]` |  | one entry per decision: sensor input, observation, action and command |
| `decimals` | `int` |  | number of decimals in the pose |
| `truth_pose` | `bool` |  | send the true pose instead of the estimated one |
| `pose_point` | `str` | `'origin'` | the point the pose belongs to: `origin` or `sensor` |

**Returns** `List[pb.SensorFrame]`

**How it works**

Encodes every recorded frame and decodes it with `log_parser` and `frame_to_sensor`, at a chosen
number of decimals. `truth_pose` sends the true pose instead of the estimate. `pose_point="sensor"`
sends the LiDAR's position (0.86 m forward) and decodes it as such. The decoder's top-speed
messages are silenced.

**Used by** [`telemetry_check`](#p3_parity_replay.telemetry_check)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L327"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 327–341 (15 lines)</summary>

```python
def decode(rows: List[Dict], *, decimals: int, truth_pose: bool, pose_point: str = "origin") -> List[pb.SensorFrame]:
    """`pose_point="sensor"` sends the LiDAR's pose (the true one) and decodes it as such."""
    decoder = BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS)
    frames = []
    for k, row in enumerate(rows):
        pose = row["truth"][:3] if truth_pose else row["sensor"].pose
        if pose_point == "sensor":
            x, y, h = pose
            pose = (x + LIDAR_OFFSET_M * np.sin(np.radians(h)), y + LIDAR_OFFSET_M * np.cos(np.radians(h)), h)
        frame = None
        with contextlib.redirect_stdout(io.StringIO()):     # the decoder prints each new top speed
            for line in telemetry_lines(36000.0 + 0.5 * k, pose, row["sensor"].ranges, decimals=decimals):
                frame = decoder.feed(line) or frame
        frames.append(pb.frame_to_sensor(frame, pb.PoseTransform(), lidar_index0_deg=0.0, pose_point=pose_point))
    return frames
```

</details>

<a id="p3_parity_replay.telemetry_check"></a>

#### `telemetry_check()`

Measure the error the text format adds.

```python
telemetry_check(case, built, seed, rows) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `case` | `str` | name of the case |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `rows` | `List[Dict]` | one entry per decision: sensor input, observation, action and command |

**Returns** `Dict`

**How it works**

Three measurements:

1. **Full precision** (6 decimals, true pose). It checks the largest range, position and heading
   errors. For the ego motion, each decoded component is fitted against the simulator's true one.
   A slope near +1 confirms the sign and axis of u, v and r.
2. **Sensor pose point.** The position and sway recovered from a LiDAR-point pose.
3. **Field resolution** (1 decimal, the estimated pose). The decoded frames drive a `LiveEnv` on
   the simulator's executed actions, and the largest and mean observation differences are reported
   per observation key. This measures how far 0.1 m rounding moves the observation.

**Used by** [`main`](#p3_parity_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L344"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 344–382 (39 lines)</summary>

```python
def telemetry_check(case: str, built, seed: int, rows: List[Dict]) -> Dict:
    exact = decode(rows, decimals=6, truth_pose=True)
    range_err = max(float(np.max(np.abs(f.ranges - r["sensor"].ranges))) for f, r in zip(exact, rows))
    pose_err = max(float(np.max(np.abs(np.subtract(f.pose[:2], r["truth"][:2])))) for f, r in zip(exact, rows))
    head_err = max(abs((f.pose[2] - r["truth"][2] + 180.0) % 360.0 - 180.0) for f, r in zip(exact, rows))
    # Pose differences over a step against the simulator's motion at its end: slope ~ +1 per
    # component when the signs agree (decoded from the second frame on).
    fits = {}
    for i, name in enumerate(("u", "v", "r")):
        got = np.array([f.ego[i] for f in exact[2:]])
        true = np.array([r["truth"][3 + i] for r in rows[2:]])
        spread = float(np.std(true))
        slope = float(np.polyfit(true, got, 1)[0]) if spread > 1e-6 and len(true) > 3 else float("nan")
        fits[name] = {"slope": slope, "mean_abs_error": float(np.mean(np.abs(got - true))) if len(true) else None,
                      "true_spread": spread}
    # A pose that belongs to the LiDAR, decoded as such.
    sensor = decode(rows, decimals=6, truth_pose=True, pose_point="sensor")
    sensor_pose_err = max(float(np.max(np.abs(np.subtract(f.pose[:2], r["truth"][:2])))) for f, r in zip(sensor, rows))
    got = np.array([f.ego[1] for f in sensor[2:]])
    true = np.array([r["truth"][4] for r in rows[2:]])
    sensor_v = {"slope": float(np.polyfit(true, got, 1)[0]) if len(true) > 3 and np.std(true) > 1e-6 else float("nan"),
                "mean_abs_error": float(np.mean(np.abs(got - true))) if len(true) else None}
    # The field's resolution, open loop on the simulator's executed actions; from the third
    # frame, once the decoder has a pose difference.
    field = decode(rows, decimals=1, truth_pose=False)
    restart_track_ids()
    env = pb.LiveEnv()
    diffs: Dict[str, List[float]] = {}
    for k, (frame, row) in enumerate(zip(field, rows)):
        obs = env.begin(built, frame, seed=seed) if k == 0 else env.observe(frame, row["executed_prev"])
        if k >= 2:
            for key in obs:
                diffs.setdefault(key, []).append(float(np.max(np.abs(obs[key] - row["obs"][key]))))
    env.close()
    return {"case": case, "range_max_error_m": range_err, "pose_max_error_m": pose_err,
            "heading_max_error_deg": head_err, "ego_fit": fits,
            "sensor_point": {"pose_max_error_m": sensor_pose_err, "v_fit": sensor_v},
            "field_resolution_obs_max_abs_diff": {k: max(v) for k, v in diffs.items()},
            "field_resolution_obs_mean_abs_diff": {k: float(np.mean(v)) for k, v in diffs.items()}}
```

</details>

### 1.8 Main

<a id="p3_parity_replay.main"></a>

#### `main()`

Compare the simulator and the bridge on the chosen episodes, and write the result.

```python
main() -> int
```

**Returns** `int`

**How it works**

For each case and mode:

1. the simulator pass, with the real stopping function (`native_stopping`);
2. the bridge pass, with the precomputed table, so the table is checked too;
3. the worker pass (shadow mode only);
4. the comparison;
5. in active mode, the trace check;
6. the timings.

The results go to `p3_bench/parity/<tag>/`: `summary.json`, `cases.csv` (one row per run) and
`timing.csv` (percentiles of observation, policy and layer times). The exit status is 0 only if
every run passed.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_parity_replay.py#L395"><code>field_deployment/DYNAMIC/p3_parity_replay.py</code></a>, lines 395–470 (76 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--modes", default="shadow,active")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--model-path", default=pb.DEFAULT_MODEL)
    ap.add_argument("--no-telemetry-check", action="store_true")
    ap.add_argument("--pose-stale-prob", type=float, default=0.0,
                    help="the environment's staleness model in the simulator passes (0 in the reported runs)")
    ap.add_argument("--native-stopping", action="store_true",
                    help="bridge passes on stopping._profile itself, not the precomputed table")
    args = ap.parse_args()

    out_dir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(out_dir, exist_ok=False)
    policy = pb.Policy(args.model_path)
    table = pb.use_stopping_table() if not args.native_stopping else {"installed": False, "reason": "--native-stopping"}
    print(f"stopping table: {table}")
    results, telemetry, timing = [], [], {"observation": [], "policy": [], "layer": [], "layer_active": []}
    started = time.perf_counter()
    for case in [c.strip() for c in args.cases.split(",") if c.strip()]:
        built, seed = pb.load_test_case(case)
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            t0 = time.perf_counter()
            with pb.native_stopping():
                sim = simulate(built, seed, mode, policy, pose_stale_prob=args.pose_stale_prob)
            bridged = replay(built, seed, mode, policy, sim["rows"])
            worker = replay_worker_path(built, seed, bridged["rows"]) if mode == "shadow" else None
            row = compare(case, mode, sim, bridged, worker)
            row["stale_frames"] = sum(r["sensor"].pose_stale for r in sim["rows"])
            if mode == "active" and not args.pose_stale_prob:
                trace = recorded_trace(case)
                row.update(compare_trace(sim, trace) if trace is not None else {"trace_passed": None})
            for item in bridged["rows"]:
                d = item["decision"]
                timing["observation"].append(d.seconds["observation"])
                timing["policy"].append(d.seconds["policy"])
                if mode == "active":
                    timing["layer_active"].append(d.seconds["layer_active"])
                if item["shadow"] is not None:
                    timing["layer"].append(item["shadow"].seconds)
            row["elapsed_s"] = time.perf_counter() - t0
            results.append(row)
            print(f"{case} {mode}: {'PASS' if row['passed'] else 'FAIL'} decisions={row['decisions']} "
                  f"outcome={row['outcome']} layer_changed={row['layer_changed']} stop_at={row['layer_stop_at']} "
                  f"trace={row.get('trace_passed', '-')} ({row['elapsed_s']:.0f} s)"
                  + ("" if row["passed"] else f" {row['first_mismatch']}"), flush=True)
            if mode == "shadow" and not args.no_telemetry_check:
                telemetry.append(telemetry_check(case, built, seed, sim["rows"]))
    timing_rows = [percentile_row(k, v) for k, v in timing.items()]
    summary = {"tag": args.tag, "model_sha256": policy.sha256, "stopping_table": table, "cases": len({r["case"] for r in results}),
               "runs": len(results), "passed": sum(bool(r["passed"]) for r in results),
               "trace_checked": sum(r.get("trace_passed") is not None for r in results),
               "trace_passed": sum(bool(r.get("trace_passed")) for r in results),
               "decisions": sum(r["decisions"] for r in results), "elapsed_s": time.perf_counter() - started,
               "results": results, "telemetry": telemetry, "timing": timing_rows,
               "git_head": pb.git_head(), "machine": {"platform": sys.platform, "cpu": os.cpu_count(),
                                                      "processor": __import__("platform").processor()}}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(pb.jsonable(summary), fh, indent=1, allow_nan=False)
    with open(os.path.join(out_dir, "cases.csv"), "w", newline="", encoding="utf-8") as fh:
        keys = ["case", "mode", "outcome", "passed", "decisions", "obs", "action", "command", "layer",
                "layer_worker", "worker_obs", "layer_changed", "layer_stop_at", "trace_passed", "trace_mismatches",
                "elapsed_s", "first_mismatch"]
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(dict(r, first_mismatch=json.dumps(r["first_mismatch"])))
    with open(os.path.join(out_dir, "timing.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["component", "n", "p50_ms", "p95_ms", "p99_ms", "max_ms", "mean_ms"])
        writer.writeheader()
        writer.writerows(timing_rows)
    print(json.dumps({k: summary[k] for k in ("runs", "passed", "trace_checked", "trace_passed", "decisions")}))
    for t in timing_rows:
        print(t)
    return 0 if summary["passed"] == summary["runs"] else 1
```

</details>

---

## 2. `p3_shadow_replay.py`: the bridge on the July logs

### 2.1 Purpose

A bench rehearsal of the shadow session on real field data, the July 2026 logs:

- **Part A, in process, every log.** The lines go through the bridge's own per-frame path
  (`FrameHandler`), with the log's stamps used as arrival times. Checks: every frame decided,
  every observation finite and inside its space, one shadow decision per decision, the shadow
  layer's perception equal to the bridge's, no errors.
- **Part B, over UDP, selected logs.** `fake_vessel_replay.py` streams the log in real time, and
  `udp_live_p3.py` runs headless with the shadow layer in its worker process, as on the water.
  Checks:
  - the same decisions as part A;
  - the decision log alone reproduces every shadow decision offline;
  - the timings of the real path, including the UDP link and the pose wait.

The July runs had no target vessel, so any dynamic track is a *phantom* (a static object briefly
taken as moving). These are counted. `--heading walls` runs both parts with the heading measured on the
pool walls.

A bridge run's own `telemetry.log` can be replayed as well: its first line holds the run's options and `#P3START` the moment of SPACE, so
part A gives the run's decisions again. With `--correct-heading` the same run shows what that option would have done;
`position_check.py` on both run folders compares them.

```bash
python p3_shadow_replay.py
python p3_shadow_replay.py --udp-logs 2026-07-03/1.log --skip-inproc
python p3_shadow_replay.py --logs "data/test_*.log" --udp-logs data/test_3.log --test-case 0
python p3_shadow_replay.py --logs "p3_runs/S1-PF-*/telemetry.log" --udp-logs "" --correct-heading --tag S1-PF-corrected
```

### 2.2 Helpers

- `udp_live_p3` is imported first, which imports `p3_bridge` first in turn.
- `line_time` reads a stamp as `fake_vessel_replay` does; unstamped lines are not sent.
- `log_test_case` takes the July case number from the log's `#CONFIG` line (written by the July
  bridge), or from `--test-case` for logs without one.
- `run_id_for` names a run after its log, for example `july-2026-07-03-1`.
- `args_for` builds the live bridge's options for a replay: the case, the run, the logs' pose
  layout (`--pose-map`, `july` by default here, for the July and February logs; `nov2026` for the
  vessel's logs since November 2026), shadow mode, no-send, headless. For a bridge run's own log they are the recorded ones.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L37"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 37–112 (76 lines)</summary>

```python
from __future__ import annotations

import udp_live_p3 as bridge_cli  # first: the simulator's modules

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional

import numpy as np

import p3_bridge as pb
import constants as cfg
import observation as obsmod
from log_parser import BluefinStreamDecoder

OUT_ROOT = os.path.join(pb.HERE, "p3_bench", "shadow_replay")
TS_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]")
DEFAULT_UDP_LOGS = ("2026-07-03/1.log", "2026-07-03/2.log", "2026-07-03/3.log")
FALLBACK_TEST_CASE: Optional[int] = None    # --test-case, for logs without a #CONFIG line
POSE_MAP = "july"                            # --pose-map: the layout of the replayed logs
HEADING = "received"                         # --heading: received, as the July bridge did, or walls
MORE: List[str] = []                         # --correct-heading


def line_time(line: str) -> Optional[float]:
    """As `fake_vessel_replay.ts_to_seconds`: lines without a time stamp are not sent."""
    m = TS_RE.match(line)
    if not m:
        return None
    hh, mm, ss, us = (int(v) for v in m.groups())
    return hh * 3600 + mm * 60 + ss + us / 1e6


def log_test_case(path: str) -> int:
    with open(path, errors="ignore") as fh:
        first = fh.readline()
    m = re.search(r"test_case=(\d+)", first)
    if m:
        return int(m.group(1))
    if FALLBACK_TEST_CASE is not None:
        return FALLBACK_TEST_CASE
    raise ValueError(f"{path}: no test_case in its #CONFIG line (give --test-case)")


def recorded_args(path: str) -> Optional[Dict]:
    """The options of the bridge run that wrote this telemetry.log, or None for any other log."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        first = fh.readline()
    return json.loads(first.split(",", 1)[1])["args"] if first.startswith("#P3CONFIG,") else None


def run_id_for(path: str) -> str:
    if recorded_args(path) is not None:
        return os.path.basename(os.path.dirname(os.path.abspath(path)))
    rel = os.path.relpath(path, pb.HERE).replace(os.sep, "/")
    prefix = "july-" if rel.startswith("2026-07") else "log-"
    return prefix + rel.replace("/", "-").replace(".log", "")


def args_for(path: str, out_dir: str, extra: List[str] = ()) -> argparse.Namespace:
    recorded = recorded_args(path)
    if recorded is not None:
        args = bridge_cli.build_parser().parse_args(["--run-id", run_id_for(path), "--out-dir", out_dir, "--no-send", "--headless", *MORE, *extra])
        own = {k: v for k, v in recorded.items() if k in args and k not in ("run_id", "out_dir", "no_send", "headless", "model_path", "safety")}
        own["correct_heading"] = args.correct_heading or own.get("correct_heading", False)
        return argparse.Namespace(**{**vars(args), **own})
    return bridge_cli.build_parser().parse_args(
        ["--test-case", str(log_test_case(path)), "--run-id", run_id_for(path), "--out-dir", out_dir,
         "--pose-map", POSE_MAP, "--safety", "shadow", "--no-send", "--headless", "--heading", HEADING, *MORE, *extra])
```

</details>

<a id="p3_shadow_replay.recorded_args"></a>

#### `recorded_args()`

The options of the bridge run that wrote this telemetry.log.

```python
recorded_args(path) -> Optional[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | a log |

**Returns** `Optional[Dict]` – the options by name, or None for any other log

**Used by** `run_id_for`, `args_for`, [`replay_inproc`](#p3_shadow_replay.replay_inproc)

<sub>Source: [`field_deployment/DYNAMIC/p3_shadow_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L88), lines 88–92</sub>

```python
def recorded_args(path: str) -> Optional[Dict]:
    """The options of the bridge run that wrote this telemetry.log, or None for any other log."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        first = fh.readline()
    return json.loads(first.split(",", 1)[1])["args"] if first.startswith("#P3CONFIG,") else None
```

### 2.3 Part A

**`RunnerShadow` and `replay_inproc`**

The live bridge's set-up, with the shadow sink replaced by `RunnerShadow`: the worker's code path in
this process, so the replay can check that the worker's environment reproduces the bridge's
observation. Each stamped
line is fed through `handler.take` with its log time as "now", so the pose sync waits on the log's
clock. Each released frame is handled with a `send` that sends nothing.

<a id="p3_shadow_replay.RunnerShadow"></a>

#### `class RunnerShadow`

The worker's code path (`ShadowRunner`, its own environment) in this process.

```python
class RunnerShadow(built, seed, path, run_id, compact)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` |  | seed of the random numbers |
| `path` | `str` | the log file |
| `run_id` | `str` | name of the run |
| `compact` | `bool` | leave out the layer's bulky diagnostics |

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L115"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 115–139 (25 lines)</summary>

```python
class RunnerShadow(bridge_cli.InlineShadow):
    """The worker's code path (`ShadowRunner`, its own environment) in this process."""

    def __init__(self, built, seed, path: str, run_id: str, compact: bool) -> None:
        self.runner = pb.ShadowRunner(built, seed=seed)
        self.layer = self.runner.layer
        self.run_id, self.compact = run_id, compact
        self.out = open(path, "a", encoding="utf-8", buffering=1)
        self.last = {}
        self.mismatches = 0

    def __call__(self, decision: pb.Decision) -> None:
        c = decision.command
        sd, same, perceive = self.runner.process(decision.sensor, decision.executed_prev, decision.action,
                                                 c.rudder_pct, c.rpm, obs=decision.obs)
        self.mismatches += int(not same)
        record = {"type": "shadow", "run_id": self.run_id, "k": decision.k, "t_frame": decision.sensor.t,
                  "obs_matches_bridge": bool(same), "seconds": {"perception": perceive, "layer": sd.seconds},
                  "safety": pb.safety_record(sd, compact=self.compact)}
        self.out.write(json.dumps(pb.jsonable(record), allow_nan=False) + "\n")
        self.last = {"k": decision.k, "why": sd.why, "changed": sd.changed, "committed": sd.committed,
                     "t_star": sd.details.get("estop_t_star"), "seconds": sd.seconds}

    def close(self) -> Dict:
        return dict(super().close(), obs_mismatches=self.mismatches)
```

</details>

<a id="p3_shadow_replay.replay_inproc"></a>

#### `replay_inproc()`

Part A: play a July log through the bridge in this process.

```python
replay_inproc(path, out_dir) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the log file |
| `out_dir` | `str` | folder for the results |

**Returns** `Dict`

**Used by** [`main`](#p3_shadow_replay.main), `p3_stop_tests.correction_tests`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L145"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 145–176 (32 lines)</summary>

```python
def replay_inproc(path: str, out_dir: str) -> Dict:
    args = args_for(path, out_dir)
    handler, run_dir, geometry = bridge_cli.setup(args, make_shadow=RunnerShadow)
    decoder = BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map=args.pose_map)
    sync = bridge_cli.PoseSync(decoder, enabled=True, wait_s=args.pose_wait_s)
    stats = {"lines": 0, "backlog_frames": 0, "backlog_max": 0}
    t0, now = None, 0.0
    # A bridge run: nothing is decided before its SPACE, and the start is the bridge's own.
    key = (None if recorded_args(path) is None or args.start_now else
           bridge_cli.StartKey(handler, None, sync, bridge_cli.Watchdog(handler, 0.0), lambda message: False))
    with open(path, errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if key is not None and line.startswith("#P3START,") and key.waiting:
                key.start(now)
            elif line.startswith(("#P3PAUSE,", "#P3CONTINUE,")):        # zeros were executed meanwhile
                handler.paused = line.startswith("#P3PAUSE,")
                if handler.paused:
                    handler.bridge.executed = bridge_cli.zero_command("paused").executed.copy()
            t = line_time(line)
            if t is None or not line.strip():
                continue
            t0 = t if t0 is None else t0
            now = t - t0
            stats["lines"] += 1
            frame = handler.take(line, now, sync)
            if frame is not None and (key is None or key.look(frame, sync.last_fresh, now)):
                handler.handle(frame, fresh=sync.last_fresh, pose_age_s=sync.last_pose_age_s,
                               pose_wait_s=sync.last_wait_s, t_release=time.perf_counter(),
                               send=lambda message: False)
    summary = bridge_cli.finish(handler, run_dir, args=args, geometry=geometry, stats=stats, pose_sync=sync)
    return check_run(run_dir, summary)
```

</details>

**`read_jsonl` and `check_run`**

Reads a run's two logs and checks it:

- **Errors:** the summary's error count must be zero.
- **Observation space:** every branch of every observation must be finite and inside the space the
  policy was trained on.
- **One shadow decision per decision**, with the same indices.
- **The shadow layer's own perception** equal to the bridge's.

It also reports:

- the counts of each layer reason;
- how many decisions had a dynamic track, an encounter context, an engaged context or a non-zero
  target branch. All of these are phantoms on target-free runs;
- whether, and from when, the layer would have changed the command or stopped;
- the stale poses and the backlog.

<a id="p3_shadow_replay.read_jsonl"></a>

#### `read_jsonl()`

Read a file with one JSON object per line.

```python
read_jsonl(path) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the log file |

**Returns** `List[Dict]`

**Used by** [`check_run`](#p3_shadow_replay.check_run), [`same_decisions`](#p3_shadow_replay.same_decisions), [`offline_from_log`](#p3_shadow_replay.offline_from_log), [`timing`](#p3_shadow_replay.timing)

<sub>Source: [`field_deployment/DYNAMIC/p3_shadow_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L179), lines 179–181</sub>

```python
def read_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
```

<a id="p3_shadow_replay.check_run"></a>

#### `check_run()`

Check the logs of one run.

```python
check_run(run_dir, summary) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `str` | folder of the run |
| `summary` | `Dict` | contents of the run's `summary.json` |

**Returns** `Dict`

**Used by** [`replay_inproc`](#p3_shadow_replay.replay_inproc), [`replay_udp`](#p3_shadow_replay.replay_udp)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L184"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 184–220 (37 lines)</summary>

```python
def check_run(run_dir: str, summary: Dict) -> Dict:
    decisions = [r for r in read_jsonl(os.path.join(run_dir, "decisions.jsonl")) if r["type"] == "decision"]
    shadows = [r for r in read_jsonl(os.path.join(run_dir, "shadow.jsonl")) if r["type"] == "shadow"]
    space = obsmod.observation_space(cfg.N_MAX_TARGETS)
    outside = 0
    for r in decisions:
        for key, values in r["observation"].items():
            v = np.asarray(values, dtype=np.float32)
            if not (np.all(np.isfinite(v)) and space[key].contains(v)):
                outside += 1
    by_k = {r["k"]: r for r in shadows}
    problems = []
    if summary.get("errors"):
        problems.append(f"{summary['errors']} frame errors")
    if outside:
        problems.append(f"{outside} observation branches outside the space")
    if sorted(by_k) != [r["k"] for r in decisions]:
        problems.append(f"{len(shadows)} shadow decisions for {len(decisions)} decisions")
    if any(not r.get("obs_matches_bridge", True) for r in shadows):
        problems.append("shadow perception differs from the bridge's")
    whys: Dict[str, int] = {}
    for r in shadows:
        whys[r["safety"]["why"]] = whys.get(r["safety"]["why"], 0) + 1
    # The July runs had no target: every dynamic track and encounter context is a phantom.
    dynamic = sum(any(t["dynamic"] for t in r["perception"]["tracks"]) for r in decisions)
    with_context = sum(bool(r["perception"]["contexts"]) for r in decisions)
    engaged = sum(any(c.get("state") != "idle" for c in r["perception"]["contexts"].values()) for r in decisions)
    target_branch = sum(any(v != 0.0 for v in r["observation"]["target"]) for r in decisions)
    return {"run_dir": run_dir, "decisions": len(decisions), "shadow_decisions": len(shadows),
            "heading_correction": summary.get("heading_correction"),
            "phantom": {"decisions_with_dynamic_track": dynamic, "decisions_with_context": with_context,
                        "decisions_engaged": engaged, "decisions_target_branch_nonzero": target_branch},
            "would_change": sum(bool(r["safety"]["changed"]) for r in shadows),
            "first_would_change": next((r["k"] for r in shadows if r["safety"]["changed"]), None),
            "would_stop_at": next((r["k"] for r in shadows if r["safety"]["committed"] is not None), None),
            "why_counts": whys, "pose_stale": summary["pose_sync"]["stale"],
            "backlog_frames": summary.get("backlog_frames"), "passed": not problems, "problems": problems}
```

</details>

### 2.4 Part B

<a id="p3_shadow_replay.replay_udp"></a>

#### `replay_udp()`

Part B: play a July log through the live program over UDP.

```python
replay_udp(path, out_dir, port, local_port, idle_exit_s) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the log file |
| `out_dir` | `str` | folder for the results |
| `port` | `int` | port of the stand-in vessel |
| `local_port` | `int` | port of the bridge |
| `idle_exit_s` | `float` | the bridge ends after this time without data [s] |

**Returns** `Dict`

**How it works**

1. The stand-in vessel is started on the bench port with the log, and the bridge runs as a separate
   program (headless, no-send, shadow, stopping after 5 s without data).
2. Both programs' console output goes to one file.
3. The run is checked as in part A, and a non-zero exit code of the bridge is a failure.

**Used by** [`main`](#p3_shadow_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L226"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 226–253 (28 lines)</summary>

```python
def replay_udp(path: str, out_dir: str, *, port: int, local_port: int, idle_exit_s: float) -> Dict:
    log = os.path.join(out_dir, run_id_for(path) + ".console.txt")
    os.makedirs(out_dir, exist_ok=True)
    with open(log, "w", encoding="utf-8") as console:
        vessel = subprocess.Popen([sys.executable, "fake_vessel_replay.py", "--log", path, "--port", str(port)],
                                  cwd=pb.HERE, stdout=console, stderr=subprocess.STDOUT)
        time.sleep(2.0)
        started = time.monotonic()
        bridge = subprocess.run([sys.executable, "udp_live_p3.py", "--test-case", str(log_test_case(path)),
                                 "--run-id", run_id_for(path), "--out-dir", out_dir, "--server-port", str(port),
                                 "--pose-map", POSE_MAP,
                                 "--local-port", str(local_port),
                                 "--safety", "shadow", "--no-send", "--headless", "--start-now", "--idle-exit-s", str(idle_exit_s),
                                 "--heading", HEADING, *MORE],
                                cwd=pb.HERE, stdout=console, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - started
        try:
            vessel.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            vessel.kill()
    run_dir = os.path.join(out_dir, run_id_for(path))
    summary = json.load(open(os.path.join(run_dir, "summary.json")))
    result = check_run(run_dir, summary)
    result.update(bridge_exit=bridge.returncode, elapsed_s=elapsed, console=log)
    if bridge.returncode != 0:
        result["passed"] = False
        result["problems"].append(f"bridge exit code {bridge.returncode}")
    return result
```

</details>

<a id="p3_shadow_replay.same_decisions"></a>

#### `same_decisions()`

Part A's and part B's decisions and shadow decisions, decision by decision.

```python
same_decisions(run_a, run_b) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_a`, `run_b` | `str` | folders of the two runs |

**Returns** `Dict`

**How it works**

Part A's and part B's runs are compared decision by decision: observation, action, command text
and sensor input, and the shadow decisions without their run times.

**Used by** [`main`](#p3_shadow_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L256"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 256–274 (19 lines)</summary>

```python
def same_decisions(run_a: str, run_b: str) -> Dict:
    """Part A's and part B's decisions and shadow decisions, decision by decision."""
    def load(run_dir):
        d = [r for r in read_jsonl(os.path.join(run_dir, "decisions.jsonl")) if r["type"] == "decision"]
        s = [r for r in read_jsonl(os.path.join(run_dir, "shadow.jsonl")) if r["type"] == "shadow"]
        return d, s
    da, sa = load(run_a)
    db, sb = load(run_b)
    first = None
    for x, y in zip(da, db):
        if (x["observation"] != y["observation"] or x["action"] != y["action"]
                or x["command"]["message"] != y["command"]["message"] or x["sensor"] != y["sensor"]):
            first = first or f"decision {x['k']}"
    for x, y in zip(sa, sb):
        if strip_seconds(x["safety"]) != strip_seconds(y["safety"]):
            first = first or f"shadow decision {x['k']}"
    equal = first is None and len(da) == len(db) and len(sa) == len(sb)
    return {"equal": equal, "first_difference": first, "decisions": [len(da), len(db)],
            "shadow_decisions": [len(sa), len(sb)]}
```

</details>

**`strip_seconds` and `offline_from_log`**

**Replayability.** A fresh shadow runner is fed only what `decisions.jsonl` records: sensor
frames, executed actions, actions and commands. It must reproduce `shadow.jsonl` exactly, run
times aside. This proves that the decision log holds everything needed to re-run the safety layer
after a field session.

<a id="p3_shadow_replay.strip_seconds"></a>

#### `strip_seconds()`

A copy without the run times, which differ every time.

```python
strip_seconds(value)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `value` | any value |

**Returns** the copy

**Example**

```python
>>> strip_seconds({"why": "ok", "seconds": 0.1})
{'why': 'ok'}
```

**Used by** [`same_decisions`](#p3_shadow_replay.same_decisions), [`offline_from_log`](#p3_shadow_replay.offline_from_log)

<sub>Source: [`field_deployment/DYNAMIC/p3_shadow_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L277), lines 277–282</sub>

```python
def strip_seconds(value):
    if isinstance(value, dict):
        return {k: strip_seconds(v) for k, v in value.items() if not str(k).endswith("seconds")}
    if isinstance(value, list):
        return [strip_seconds(v) for v in value]
    return value
```

<a id="p3_shadow_replay.offline_from_log"></a>

#### `offline_from_log()`

A fresh shadow layer fed only `decisions.jsonl` must reproduce `shadow.jsonl`.

```python
offline_from_log(run_dir, built) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dir` | `str` | folder of the run |
| `built` |  | the generated episode (`Scenario`) |

**Returns** `Dict`

**Used by** [`main`](#p3_shadow_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L285"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 285–305 (21 lines)</summary>

```python
def offline_from_log(run_dir: str, built) -> Dict:
    """A fresh shadow layer fed only `decisions.jsonl` must reproduce `shadow.jsonl`."""
    decisions = [r for r in read_jsonl(os.path.join(run_dir, "decisions.jsonl")) if r["type"] == "decision"]
    shadows = {r["k"]: r for r in read_jsonl(os.path.join(run_dir, "shadow.jsonl")) if r["type"] == "shadow"}
    runner = pb.ShadowRunner(built)
    first, compared = None, 0
    for r in decisions:
        sensor = pb.logged_sensor(r)
        obs = {k: np.asarray(v, dtype=np.float32) for k, v in r["observation"].items()}
        decision, same, _ = runner.process(sensor, np.asarray(r["executed_prev"], dtype=np.float32),
                                           np.asarray(r["action"], dtype=np.float32),
                                           r["command"]["rudder_pct"], r["command"]["rpm"], obs=obs)
        mine = strip_seconds(pb.jsonable(pb.safety_record(decision)))
        theirs = strip_seconds(shadows[r["k"]]["safety"]) if r["k"] in shadows else None
        compared += 1
        if not same:
            first = first or f"decision {r['k']}: observation"
        elif mine != theirs:
            first = first or f"decision {r['k']}: shadow decision"
    return {"reproduced": first is None and compared == len(shadows), "compared": compared,
            "first_difference": first}
```

</details>

### 2.5 Timing and main

**`percentiles` and `timing`**

Percentiles (50, 95, 99, maximum, in ms) of each timed component over part B's decisions. Decision
0 is left out, because it also loads the map.

| Component | Meaning |
| --- | --- |
| `observation`, `policy`, `command` | the three parts of the command path |
| `release_to_sent` | from the frame's release by the pose sync to the command sent |
| `lidar_line_to_sent` | from the LiDAR line's arrival to the command sent, the pose wait included |
| `pose_wait` | how long frames waited for their pose line |
| `shadow_handoff` | putting the decision on the worker's queue |
| `shadow_layer`, `shadow_behind_frame` | the layer's run time, and how far behind the bridge it ran |

<a id="p3_shadow_replay.percentiles"></a>

#### `percentiles()`

Median, high percentiles and maximum of run times [ms].

```python
percentiles(name, values) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | name of the measured quantity |
| `values` |  | the values [s] |

**Returns** `Dict`

**Used by** [`timing`](#p3_shadow_replay.timing)

<sub>Source: [`field_deployment/DYNAMIC/p3_shadow_replay.py`](../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L308), lines 308–314</sub>

```python
def percentiles(name: str, values) -> Dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return {"component": name, "n": 0}
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"component": name, "n": int(len(v)), "p50_ms": 1e3 * p50, "p95_ms": 1e3 * p95, "p99_ms": 1e3 * p99,
            "max_ms": 1e3 * float(v.max())}
```

<a id="p3_shadow_replay.timing"></a>

#### `timing()`

Run time of every part of a decision.

```python
timing(run_dirs) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_dirs` | `List[str]` | folders of the runs |

**Returns** `List[Dict]`

**Used by** [`main`](#p3_shadow_replay.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L317"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 317–332 (16 lines)</summary>

```python
def timing(run_dirs: List[str]) -> List[Dict]:
    rows: Dict[str, List[float]] = {}
    for run_dir in run_dirs:
        for r in read_jsonl(os.path.join(run_dir, "decisions.jsonl")):
            if r["type"] != "decision" or r["k"] == 0:        # decision 0 also loads the map
                continue
            s = r["seconds"]
            for key in ("observation", "policy", "command", "release_to_sent", "lidar_line_to_sent",
                        "shadow_handoff"):
                rows.setdefault(key, []).append(s.get(key))
            rows.setdefault("pose_wait", []).append(r["telemetry"]["pose_wait_s"])
        for r in read_jsonl(os.path.join(run_dir, "shadow.jsonl")):
            if r["type"] == "shadow" and r["k"] > 0:
                rows.setdefault("shadow_layer", []).append(r["seconds"]["layer"])
                rows.setdefault("shadow_behind_frame", []).append(r["seconds"].get("behind_frame"))
    return [percentiles(k, v) for k, v in rows.items()]
```

</details>

<a id="p3_shadow_replay.main"></a>

#### `main()`

Play the July logs through the bridge (parts A and B), and write the checks.

```python
main() -> int
```

**Returns** `int`

**How it works**

Runs part A on every log matched by `--logs`, then part B on each `--udp-logs` file, with its
comparisons with part A and the offline replay. It writes `summary.json` and `timing.csv` and
prints PASSED or FAILED. The bench ports 15050 and 15000 are used by default.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_shadow_replay.py#L335"><code>field_deployment/DYNAMIC/p3_shadow_replay.py</code></a>, lines 335–400 (66 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--logs", default="2026-07-0*/*.log", help="glob, relative to field_deployment/DYNAMIC/")
    ap.add_argument("--udp-logs", default=",".join(DEFAULT_UDP_LOGS))
    ap.add_argument("--skip-inproc", action="store_true")
    # UDP 5000, 5001 and 5050 are held by system services on the bench computer.
    ap.add_argument("--port", type=int, default=15050, help="the fake vessel's port")
    ap.add_argument("--local-port", type=int, default=15000, help="the bridge's port")
    ap.add_argument("--idle-exit-s", type=float, default=5.0)
    ap.add_argument("--test-case", type=int, default=None,
                    help="geometry for logs without a #CONFIG line (the July bridge's test_run case)")
    ap.add_argument("--pose-map", choices=("july", "nov2026"), default="july",
                    help="pose layout of the logs: july for the July and February 2026 logs (the default "
                         "here), nov2026 for the vessel's logs since November 2026")
    ap.add_argument("--heading", choices=("received", "walls"), default="received",
                    help="received: as the July bridge; walls: each log's frame turned by its first scan's heading "
                         "against the pool walls")
    ap.add_argument("--correct-heading", action="store_true", help="the bridge's option: the heading follows the pool walls during the run")
    args = ap.parse_args()
    global FALLBACK_TEST_CASE, POSE_MAP, HEADING, MORE
    MORE = ["--correct-heading"] * args.correct_heading
    HEADING = args.heading
    FALLBACK_TEST_CASE = args.test_case
    POSE_MAP = args.pose_map
    out = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(out, exist_ok=False)
    summary = {"tag": args.tag, "inproc": [], "udp": [], "git_head": pb.git_head()}
    logs = sorted(glob.glob(os.path.join(pb.HERE, args.logs)))
    if not args.skip_inproc:
        for path in logs:
            row = dict(replay_inproc(path, os.path.join(out, "inproc")), log=os.path.relpath(path, pb.HERE))
            summary["inproc"].append(row)
            print(f"A {row['log']}: {'PASS' if row['passed'] else 'FAIL'} decisions={row['decisions']} "
                  f"would_change={row['would_change']} stop_at={row['would_stop_at']} {row['why_counts']} "
                  f"phantom={row['phantom']}" + (f" heading_correction={row['heading_correction']}" if row["heading_correction"] else "")
                  + ("" if row["passed"] else f" {row['problems']}"), flush=True)
    udp_dirs = []
    for rel in [p for p in args.udp_logs.split(",") if p.strip()]:
        path = os.path.join(pb.HERE, rel.strip())
        row = dict(replay_udp(path, os.path.join(out, "udp"), port=args.port, local_port=args.local_port,
                              idle_exit_s=args.idle_exit_s),
                   log=rel.strip())
        udp_dirs.append(row["run_dir"])
        inproc_dir = os.path.join(out, "inproc", run_id_for(path))
        if os.path.isdir(inproc_dir):
            row["same_as_inproc"] = same_decisions(inproc_dir, row["run_dir"])
            row["passed"] = row["passed"] and row["same_as_inproc"]["equal"]
        row["offline"] = offline_from_log(row["run_dir"], bridge_cli.test_case_scenario(log_test_case(path)))
        row["passed"] = row["passed"] and row["offline"]["reproduced"]
        summary["udp"].append(row)
        print(f"B {row['log']}: {'PASS' if row['passed'] else 'FAIL'} decisions={row['decisions']} "
              f"same_as_A={row.get('same_as_inproc', {}).get('equal')} offline={row['offline']['reproduced']} "
              f"({row['elapsed_s']:.0f} s)" + ("" if row["passed"] else f" {row['problems']}"), flush=True)
    summary["timing_udp"] = timing(udp_dirs)
    summary["passed"] = all(r["passed"] for r in summary["inproc"] + summary["udp"])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(pb.jsonable(summary), fh, indent=1)
    with open(os.path.join(out, "timing.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["component", "n", "p50_ms", "p95_ms", "p99_ms", "max_ms"])
        writer.writeheader()
        writer.writerows(summary["timing_udp"])
    for t in summary["timing_udp"]:
        print(t)
    print("PASSED" if summary["passed"] else "FAILED")
    return 0 if summary["passed"] else 1
```

</details>

---

## 3. `p3_timing.py`: run time per decision

### 3.1 Purpose

Measures each part of a decision on encounter-rich episodes, with nothing else running. The
requirement (T-14) is a 99th percentile below the 0.5 s decision interval, communication
included.

| Component | Meaning |
| --- | --- |
| `observation` | the simulator's perception on the frame |
| `policy` | the policy network |
| `command` | command resolution |
| `command_path` | the three together: what delays a command in shadow mode |
| `layer` | one E1 decision |
| `layer_in_loop` | command path plus layer: what an active layer would add before the command |
| `worker_lag` | from a frame to its shadow decision, for a worker receiving one decision every 0.5 s |

### 3.2 Code

<a id="p3_timing.select_cases"></a>

#### `select_cases()`

Choose episodes evenly over the test set.

```python
select_cases(per_cell) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `per_cell` | `int` | episodes from every cell of the test set |

**Returns** `List[str]`

**How it works**

A stratified pick: for each cell of test set v4 (a combination of encounter type, layout and
speed), `per_cell` episodes evenly spaced in the sorted list.

**Used by** [`main`](#p3_timing.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_timing.py`](../asv-lidar/field_deployment/DYNAMIC/p3_timing.py#L50), lines 50–61</sub>

```python
def select_cases(per_cell: int) -> List[str]:
    with open(os.path.join(pb.TEST_SET_DIR, "definition.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_cell: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        by_cell[row["cell"]].append(row["test_id"])
    out = []
    for cell in sorted(by_cell):
        ids = sorted(by_cell[cell])
        picks = np.linspace(0, len(ids) - 1, min(per_cell, len(ids))).round().astype(int)
        out += [ids[i] for i in sorted(set(picks))]
    return out
```

<a id="p3_timing.timed_pass"></a>

#### `timed_pass()`

Run the bridge on recorded sensor data and time every part.

```python
timed_pass(built, seed, policy, rows) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `policy` | `pb.Policy` | the deployed policy (`Policy`) |
| `rows` | `List[Dict]` | one entry per decision: sensor input, observation, action and command |

**Returns** `List[Dict]`

**How it works**

The bridge on a simulated episode's sensor stream, with the shadow layer inline, recording each
part's time, the layer's reason, and the numbers of tracks and encounter contexts.

**Used by** [`main`](#p3_timing.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_timing.py#L64"><code>field_deployment/DYNAMIC/p3_timing.py</code></a>, lines 64–78 (15 lines)</summary>

```python
def timed_pass(built, seed: int, policy: pb.Policy, rows: List[Dict]) -> List[Dict]:
    parity.restart_track_ids()
    bridge = pb.Bridge(built, policy, seed=seed)
    layer = pb.SafetyLayer("shadow")
    out = []
    for row in rows:
        d = bridge.decide(row["sensor"])
        c = d.command
        sd = pb.shadow_inline(layer, bridge.env, d.action, c.rudder_pct, c.rpm)
        s = d.seconds
        command_path = s["observation"] + s["policy"] + s["command"]
        out.append({"k": d.k, "observation": s["observation"], "policy": s["policy"], "command": s["command"],
                    "command_path": command_path, "layer": sd.seconds, "layer_in_loop": command_path + sd.seconds,
                    "why": sd.why, "tracks": len(bridge.env.tracks), "contexts": len(bridge.env.encounter_contexts)})
    return out
```

</details>

<a id="p3_timing.worker_lag"></a>

#### `worker_lag()`

Frame-to-decision time of a worker serving one decision per `interval` (Lindley).

```python
worker_lag(episode, interval=0.5) -> List[float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `episode` | `List[Dict]` |  | the run times of every decision, from `timed_pass()` |
| `interval` | `float` | `0.5` | time between two decisions [s] |

**Returns** `List[float]` – time from frame to decision [s]

**How it works**

How far behind a worker would run, by **Lindley's recursion** for a single-server queue. Each
decision brings work s_k (the worker's own perception plus the layer), and a new decision arrives
every T = 0.5 s. The waiting work before decision k is

$$W_{k+1} = \max(0,\; W_k + s_k - T),$$

and decision k's lag from its frame is $W_k + s_k$. A long decision delays the next ones until the
queue drains.

**Used by** [`main`](#p3_timing.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_timing.py`](../asv-lidar/field_deployment/DYNAMIC/p3_timing.py#L81), lines 81–88</sub>

```python
def worker_lag(episode: List[Dict], interval: float = 0.5) -> List[float]:
    """Frame-to-decision time of a worker serving one decision per `interval` (Lindley)."""
    lags, backlog = [], 0.0
    for row in episode:
        service = row["observation"] + row["layer"]        # the worker perceives the frame again
        lags.append(backlog + service)
        backlog = max(0.0, backlog + service - interval)
    return lags
```

**`percentile_row` and `main`**

For each episode, the simulator pass is followed by the timed pass. The first decision of each
episode (which loads the map) is kept apart. It reports:

- the percentiles of every component;
- the worker lag;
- the first-decision times;
- the layer's time on decisions with an encounter context.

The machine and thread settings are recorded with the results.

<a id="p3_timing.percentile_row"></a>

#### `percentile_row()`

Median, high percentiles and maximum of run times [ms].

```python
percentile_row(name, values) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | name of the measured quantity |
| `values` |  | the values [s] |

**Returns** `Dict`

**Used by** [`main`](#p3_timing.main)

<sub>Source: [`field_deployment/DYNAMIC/p3_timing.py`](../asv-lidar/field_deployment/DYNAMIC/p3_timing.py#L91), lines 91–96</sub>

```python
def percentile_row(name: str, values) -> Dict:
    v = np.asarray(list(values), dtype=float)
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"component": name, "n": int(len(v)), "p50_ms": 1e3 * p50, "p95_ms": 1e3 * p95, "p99_ms": 1e3 * p99,
            "max_ms": 1e3 * float(v.max()), "mean_ms": 1e3 * float(v.mean()),
            "share_over_500ms": float(np.mean(v > 0.5))}
```

<a id="p3_timing.main"></a>

#### `main()`

Time the bridge on episodes from the test set, and write the percentiles.

```python
main() -> int
```

**Returns** `int`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_timing.py#L99"><code>field_deployment/DYNAMIC/p3_timing.py</code></a>, lines 99–150 (52 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--cases", default="", help="comma-separated test set v4 IDs instead of the stratified pick")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--model-path", default=pb.DEFAULT_MODEL)
    args = ap.parse_args()
    out_dir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(out_dir, exist_ok=False)
    policy = pb.Policy(args.model_path)
    table = pb.use_stopping_table()
    cases = [c.strip() for c in args.cases.split(",") if c.strip()] or select_cases(args.per_cell)
    print(f"{len(cases)} episodes; stopping table: {table}", flush=True)
    decisions, first, lags = [], [], []
    for i, case in enumerate(cases):
        built, seed = pb.load_test_case(case)
        with pb.native_stopping():
            sim = parity.simulate(built, seed, "shadow", policy)
        rows = timed_pass(built, seed, policy, sim["rows"])
        for r in rows:
            r["case"] = case
        first.append(rows[0])
        decisions += rows[1:]
        lags += worker_lag(rows[1:])
        print(f"{i + 1}/{len(cases)} {case}: {len(rows)} decisions, layer max "
              f"{1e3 * max(r['layer'] for r in rows):.0f} ms", flush=True)
    names = ("observation", "policy", "command", "command_path", "layer", "layer_in_loop")
    timing = [percentile_row(n, [r[n] for r in decisions]) for n in names]
    timing.append(percentile_row("worker_lag", lags))
    timing += [dict(percentile_row(n, [r[n] for r in first]), component=f"first_decision_{n}")
               for n in ("observation", "layer")]
    engaged = [r for r in decisions if r["contexts"] > 0]
    if engaged:
        timing.append(dict(percentile_row("layer", [r["layer"] for r in engaged]), component="layer_with_context"))
    summary = {"tag": args.tag, "episodes": len(cases), "decisions": len(decisions), "stopping_table": table,
               "machine": {"platform": platform.platform(), "processor": platform.processor(),
                           "logical_cpus": os.cpu_count(), "python": sys.version.split()[0],
                           "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}},
               "timing": timing, "cases": cases, "git_head": pb.git_head()}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(pb.jsonable(summary), fh, indent=1)
    with open(os.path.join(out_dir, "timing.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(timing[0]))
        writer.writeheader()
        writer.writerows(timing)
    with open(os.path.join(out_dir, "decisions.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["case", "k", *names, "why", "tracks", "contexts"])
        writer.writeheader()
        writer.writerows(decisions)
    for t in timing:
        print({k: (round(v, 3 if k.startswith("share") else 1) if isinstance(v, float) else v) for k, v in t.items()})
    return 0
```

</details>

---

## 4. `ros2_relay_check.py`: relay log against the vessel's log

### 4.1 Purpose

Shows that the relay reproduces the vessel's own text lines. For each pose and LiDAR line of the
vessel's log inside the relay log's time span, it checks whether the relay log holds **the
identical text** within a time window: 0.15 s for poses, 0.3 s for LiDAR. The IMU is compared by
correlation, because the relay's IMU is a different sensor from the vessel's.

```bash
python ros2_relay_check.py relay_from_bag.log 2026-11-26/RAW_LOG.log --out p3_bench/relay_check/summary.json
```

### 4.2 Code

`read` sorts a log's stamped lines by kind: a bracketed body is LiDAR, three signed numbers are a
pose, and labelled lines are IMU or servo values. Midnight is handled as in the other tools, and
each list is sorted by time.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay_check.py#L23"><code>field_deployment/DYNAMIC/ros2_relay_check.py</code></a>, lines 23–54 (32 lines)</summary>

```python
RE = re.compile(r"^\[(\d\d):(\d\d):(\d\d\.\d{6})\](.*)$")
RE_POSE = re.compile(r"^[-+]\d+\.\d+,[-+]\d+\.\d+,[-+]\d+\.\d+$")
RE_IMU = re.compile(r"^(\d+),(GYRO|ACCEL|QUAT|SRVO),(.*)$")


def read(path):
    out = {"pose": [], "LiDAR": [], "GYRO": [], "ACCEL": [], "QUAT": [], "SRVO": []}
    last = None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = RE.match(line.rstrip("\r\n"))
            if not m:
                continue
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            if last is not None and t < last - 43200:
                t += 86400
            last = t
            body = m.group(4).strip()
            if body.startswith("["):
                out["LiDAR"].append((t, body))
            elif RE_POSE.match(body):
                out["pose"].append((t, body))
            else:
                mi = RE_IMU.match(body)
                if mi:
                    try:
                        out[mi.group(2)].append((t, [float(v) for v in mi.group(3).split(",")]))
                    except ValueError:
                        pass
    for k in out:
        out[k].sort(key=lambda r: r[0])
    return out
```

</details>

<a id="ros2_relay_check.match_text"></a>

#### `match_text()`

Vessel lines in the relay's span with an identical relay line within the window.

```python
match_text(relay, vessel, window)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `relay` | samples of the relay's log, each with its time |
| `vessel` | samples of the vessel's log, each with its time |
| `window` | largest time difference accepted [s] |

**Returns** the number of lines compared and matched, with examples

**How it works**

1. The relay lines are indexed by their text. Each text maps to the sorted list of its times.
2. For each vessel line inside the relay's span, the relay times of the same text are searched by
   **bisection** (`bisect_left` finds where t − window would go in the sorted list), and the
   nearest within the window is taken.
3. It reports the share of vessel lines matched, the stamp offsets of the matches (median, 5th and
   95th percentiles), and the times of the first misses.

**Used by** [`main`](#ros2_relay_check.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay_check.py#L57"><code>field_deployment/DYNAMIC/ros2_relay_check.py</code></a>, lines 57–89 (33 lines)</summary>

```python
def match_text(relay, vessel, window):
    """Vessel lines in the relay's span with an identical relay line within the window."""
    if not relay:
        return {"vessel_lines_in_span": 0}
    by_text = {}
    for t, body in relay:
        by_text.setdefault(body, []).append(t)
    t0, t1 = relay[0][0], relay[-1][0]
    n = ok = 0
    offsets, misses = [], []
    for t, body in vessel:
        if t < t0 or t > t1:
            continue
        n += 1
        ts = by_text.get(body)
        hit = None
        if ts:
            i = bisect.bisect_left(ts, t - window)
            cands = [u for u in ts[i:i + 8] if abs(u - t) <= window]
            if cands:
                hit = min(cands, key=lambda u: abs(u - t))
        if hit is None:
            misses.append(t)
        else:
            ok += 1
            offsets.append(t - hit)
    res = {"vessel_lines_in_span": n, "identical": ok, "share": ok / n if n else None}
    if offsets:
        o = np.array(offsets)
        res["vessel_minus_relay_stamp_s"] = {"median": float(np.median(o)), "p5": float(np.percentile(o, 5)),
                                             "p95": float(np.percentile(o, 95))}
    res["first_misses_s_of_day"] = [round(t, 3) for t in misses[:10]]
    return res
```

</details>

<a id="ros2_relay_check.compare_imu"></a>

#### `compare_imu()`

Compare the two IMU records, axis by axis.

```python
compare_imu(relay, vessel)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `relay` | samples of the relay's log, each with its time |
| `vessel` | samples of the vessel's log, each with its time |

**Returns** correlation, slope and RMS difference per axis

**How it works**

For each vessel IMU sample in the span, the relay sample at or after it (`searchsorted`) is
paired with it. Per axis:

- the correlation coefficient;
- the slope of a straight-line fit of vessel on relay (1 means the same scale);
- the root-mean-square difference.

**Used by** [`main`](#ros2_relay_check.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay_check.py#L92"><code>field_deployment/DYNAMIC/ros2_relay_check.py</code></a>, lines 92–109 (18 lines)</summary>

```python
def compare_imu(relay, vessel):
    if not relay or not vessel:
        return {"relay_samples": len(relay), "vessel_samples": len(vessel)}
    tr = np.array([r[0] for r in relay])
    vr = np.array([r[1] for r in relay])
    sel = [(t, v) for t, v in vessel if tr[0] <= t <= tr[-1]]
    if len(sel) < 10:
        return {"relay_samples": len(relay), "vessel_samples_in_span": len(sel)}
    tv = np.array([s[0] for s in sel])
    vv = np.array([s[1] for s in sel])
    j = np.clip(np.searchsorted(tr, tv), 0, len(tr) - 1)
    out = {"relay_samples": len(relay), "vessel_samples_in_span": len(sel)}
    for k, ax in enumerate("xyz"):
        a, b = vv[:, k], vr[j, k]
        c = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
        out[ax] = {"corr": c, "slope_vessel_on_relay": float(np.polyfit(b, a, 1)[0]) if b.std() > 0 else None,
                   "rms_diff": float(np.sqrt(np.mean((a - b) ** 2)))}
    return out
```

</details>

<a id="ros2_relay_check.main"></a>

#### `main()`

Compare the relay's log with the vessel's own log, and write the result.

**How it works**

Prints the identical-line shares and the IMU correlations, and counts the vessel's servo lines,
which have no ROS source. On the recording of 2026-11-26: poses 99.99 % identical, LiDAR 99.92 %,
yaw-rate correlation 0.985 with slope 1.02.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ros2_relay_check.py#L112"><code>field_deployment/DYNAMIC/ros2_relay_check.py</code></a>, lines 112–146 (35 lines)</summary>

```python
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("relay_log")
    ap.add_argument("vessel_log")
    ap.add_argument("--pose-window-s", type=float, default=0.15)
    ap.add_argument("--lidar-window-s", type=float, default=0.3)
    ap.add_argument("--out", default=None, help="write the summary to this JSON file")
    args = ap.parse_args()
    R, V = read(args.relay_log), read(args.vessel_log)
    summary = {
        "relay_log": args.relay_log, "vessel_log": args.vessel_log,
        "relay_lines": {k: len(v) for k, v in R.items()}, "vessel_lines": {k: len(v) for k, v in V.items()},
        "pose": match_text(R["pose"], V["pose"], args.pose_window_s),
        "lidar": match_text(R["LiDAR"], V["LiDAR"], args.lidar_window_s),
        "gyro_deg_s": compare_imu(R["GYRO"], V["GYRO"]),
        "accel_m_s2": compare_imu(R["ACCEL"], V["ACCEL"]),
        "note": "IMU: relay = ROS /imu/data_raw, vessel = its on-board IMU (no ROS topic); SRVO has no ROS source",
    }
    for k in ("pose", "lidar"):
        s = summary[k]
        if s.get("vessel_lines_in_span"):
            print("%-5s %6d of %6d vessel lines identical (%.2f %%), stamp offset median %+.3f s"
                  % (k, s["identical"], s["vessel_lines_in_span"], 100 * s["share"],
                     s.get("vessel_minus_relay_stamp_s", {}).get("median", float("nan"))))
    for k in ("gyro_deg_s", "accel_m_s2"):
        s = summary[k]
        if "z" in s:
            print("%-10s corr x %+.3f  y %+.3f  z %+.3f; z slope %.3f, rms diff %.3f" % (
                k, s["x"]["corr"] or 0, s["y"]["corr"] or 0, s["z"]["corr"] or 0,
                s["z"]["slope_vessel_on_relay"] or 0, s["z"]["rms_diff"]))
    print("vessel SRVO lines (no ROS source): %d" % len(V["SRVO"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(summary, open(args.out, "w"), indent=1)
        print("written", args.out)
```

</details>

---

## 5. `ego_estimate_check.py`: own-motion estimates

### 5.1 Purpose

The policy's ego input is surge u, sway v and yaw rate r at each decision. In training it received
the true values plus small noise (0.05 m/s, 1.0°/s), never a delay or an offset. This tool
compares possible **causal** estimates with a **reference** taken from the same log.

- **Causal** estimates use only data up to the decision, as a bridge must.
- The **reference** is non-causal. Full-precision poses are differenced over ±0.25 s around the
  instant, which gives no lag, smoothed over 0.5 s.

| Estimate | Description |
| --- | --- |
| pose 0.1 m, 0.5 s | today's bridge: poses rounded to 0.1 m, newest against the one nearest 0.5 s older |
| pose full, 0.5 s | the same from full-precision poses (the relay's `--pose-decimals 3`) |
| pose full, 0.25 s | full precision, a 0.25 s window |
| gyro | r only: the gyro's yaw axis minus its at-rest bias, over the last sample, 0.1 s or 0.25 s |

```bash
python ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log full.log --pose-decimals 4 --imu-hz 0 --stamp header
python ego_estimate_check.py full.log --out p3_bench/ego_estimate_check
```

The log is in the relay's vessel layout: A, B = map x, y and C = yaw, counter-clockwise.

### 5.2 Code

`read` collects the pose lines (time, x, y, yaw) and the gyro's z values (yaw rate) as arrays sorted
by time.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L35"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 35–59 (25 lines)</summary>

```python
SIM_NOISE = {"u": 0.05, "v": 0.05, "r": 1.0}          # m/s, m/s, deg/s (constants, F46)
RE_LINE = re.compile(r"^\[(\d\d):(\d\d):(\d\d\.\d+)\](.*)$")
RE_POSE = re.compile(r"^([-+]\d+\.\d+),([-+]\d+\.\d+),([-+]\d+\.\d+)$")
RE_GYRO = re.compile(r"^\d+,GYRO,([-+0-9.]+),([-+0-9.]+),([-+0-9.]+)$")


def read(path):
    poses, gyro = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = RE_LINE.match(line.strip())
            if not m:
                continue
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            body = m.group(4)
            mp = RE_POSE.match(body)
            if mp:
                poses.append((t, float(mp.group(1)), float(mp.group(2)), float(mp.group(3))))
                continue
            mg = RE_GYRO.match(body)
            if mg:
                gyro.append((t, float(mg.group(3))))
    P = np.array(sorted(poses))
    G = np.array(sorted(gyro)) if gyro else np.zeros((0, 2))
    return P, G
```

</details>

**`unwrap_deg` and `body`**

- `unwrap_deg` removes 360° jumps from a heading series (numpy's `unwrap` works in radians).
- `body` projects a map-frame velocity onto the vessel's axes for a counter-clockwise yaw ψ:
  $u = v_x\cos\psi + v_y\sin\psi$ (forward) and $v = -v_x\sin\psi + v_y\cos\psi$ (to port).

<a id="ego_estimate_check.unwrap_deg"></a>

#### `unwrap_deg()`

Remove the jumps of 360° from a series of angles.

```python
unwrap_deg(a)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `a` | the angles [deg] |

**Returns** the angles without jumps [deg]

**Example**

```python
>>> unwrap_deg([350.0, 10.0]).round(6).tolist()
[350.0, 370.0]
```

**Used by** [`reference`](#ego_estimate_check.reference), [`pose_window`](#ego_estimate_check.pose_window)

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L62), lines 62–63</sub>

```python
def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(a)))
```

<a id="ego_estimate_check.body"></a>

#### `body()`

Velocity on the map to surge and sway.

```python
body(vx, vy, yaw_deg)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `vx`, `vy` | velocity on the map [m/s] |
| `yaw_deg` | heading [deg], counter-clockwise |

**Returns** the velocity ahead and to port [m/s]

**Used by** [`reference`](#ego_estimate_check.reference), [`pose_window`](#ego_estimate_check.pose_window)

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L66), lines 66–68</sub>

```python
def body(vx, vy, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return vx * c + vy * s, -vx * s + vy * c                 # u forward, v to port
```

<a id="ego_estimate_check.reference"></a>

#### `reference()`

Centred differences of full-precision poses over +-half s (linear interpolation).

```python
reference(P, T, half=0.25)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `P` |  | the poses: time [s], x [m], y [m], heading [deg] |
| `T` |  | the times wanted [s] |
| `half` | `0.25` | time on each side [s] |

**Returns** surge, sway [m/s] and yaw rate [deg/s]

**How it works**

The reference at the evaluation instants T. Position and heading are linearly interpolated at
T − 0.25 s and T + 0.25 s and differenced: a *centred difference*, which has no time lag.

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L71), lines 71–79</sub>

```python
def reference(P, T, half=0.25):
    """Centred differences of full-precision poses over +-half s (linear interpolation)."""
    t, x, y, h = P[:, 0], P[:, 1], P[:, 2], unwrap_deg(P[:, 3])
    xa, xb = np.interp(T - half, t, x), np.interp(T + half, t, x)
    ya, yb = np.interp(T - half, t, y), np.interp(T + half, t, y)
    ha, hb = np.interp(T - half, t, h), np.interp(T + half, t, h)
    vx, vy, r = (xb - xa) / (2 * half), (yb - ya) / (2 * half), (hb - ha) / (2 * half)
    u, v = body(vx, vy, np.interp(T, t, h))
    return u, v, r
```

<a id="ego_estimate_check.pose_window"></a>

#### `pose_window()`

Newest pose at or before T against the one whose age is nearest `window` (EgoWindow).

```python
pose_window(P, T, window, decimals=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `P` |  | the poses: time [s], x [m], y [m], heading [deg] |
| `T` |  | the times wanted [s] |
| `window` |  | time over which the pose is differenced [s] |
| `decimals` | `None` | round the pose to this many decimals first; None keeps it |

**Returns** surge, sway [m/s] and yaw rate [deg/s]

**How it works**

The bridge's estimate, vectorised over all instants:

1. `searchsorted` finds, for each T, the newest pose at or before it (i), and the pose whose time
   is nearest t_i − window (j, choosing between its two neighbours).
2. The velocity is the difference quotient between them. With `decimals`, the poses are first
   rounded as the vessel prints them.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L82"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 82–97 (16 lines)</summary>

```python
def pose_window(P, T, window, decimals=None):
    """Newest pose at or before T against the one whose age is nearest `window` (EgoWindow)."""
    t, x, y, h = P[:, 0], P[:, 1].copy(), P[:, 2].copy(), P[:, 3].copy()
    if decimals is not None:
        x, y, h = (np.array([float("%.*f" % (decimals, a)) for a in arr]) for arr in (x, y, h))
    hu = unwrap_deg(h)
    i = np.searchsorted(t, T, side="right") - 1
    j = np.clip(np.searchsorted(t, t[i] - window), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - (t[i] - window)) < np.abs(t[j] - (t[i] - window)), j - 1, j)
    dt = t[i] - t[j]
    ok = dt > 1e-6
    vx = np.where(ok, (x[i] - x[j]) / np.where(ok, dt, 1), np.nan)
    vy = np.where(ok, (y[i] - y[j]) / np.where(ok, dt, 1), np.nan)
    r = np.where(ok, (hu[i] - hu[j]) / np.where(ok, dt, 1), np.nan)
    u, v = body(vx, vy, h[i])
    return u, v, r
```

</details>

<a id="ego_estimate_check.gyro_mean"></a>

#### `gyro_mean()`

Mean of the GYRO z samples in (T - span, T], minus the bias; span 0: the last sample.

```python
gyro_mean(G, T, span, bias)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `G` | the gyro samples: time [s] and yaw rate [deg/s] |
| `T` | the times wanted [s] |
| `span` | length of the mean [s]; 0 takes the last sample |
| `bias` | gyro reading at rest [deg/s] |

**Returns** the yaw rate [deg/s]

**How it works**

The mean of the gyro samples in the last `span` seconds, minus the bias. It uses a cumulative sum,
so the sum over any range is the difference of two entries, computed for all instants at once.

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L100), lines 100–109</sub>

```python
def gyro_mean(G, T, span, bias):
    """Mean of the GYRO z samples in (T - span, T], minus the bias; span 0: the last sample."""
    t, z = G[:, 0], G[:, 1] - bias
    i = np.searchsorted(t, T, side="right") - 1
    if span <= 0:
        return z[i]
    c = np.concatenate([[0.0], np.cumsum(z)])
    j = np.searchsorted(t, T - span, side="right")
    n = (i + 1) - j
    return np.where(n > 0, (c[i + 1] - c[j]) / np.maximum(n, 1), z[i])
```

**`stats` and `best_delay`**

`best_delay` shifts the reference by −1 s to +1 s in 0.1 s steps and keeps the shift with the
smallest median absolute error. A positive delay means the estimate lags. The median is used
because SLAM jumps produce a few very large errors.

<a id="ego_estimate_check.stats"></a>

#### `stats()`

Mean, spread and percentiles of an error.

```python
stats(err)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `err` | the errors |

**Returns** the numbers by name, or None without data

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L112), lines 112–119</sub>

```python
def stats(err):
    e = err[np.isfinite(err)]
    if len(e) == 0:
        return None
    return {"n": int(len(e)), "mean": float(e.mean()), "sd": float(e.std()),
            "rms": float(np.sqrt(np.mean(e ** 2))), "median": float(np.median(e)),
            "median_abs": float(np.median(np.abs(e))), "p95_abs": float(np.percentile(np.abs(e), 95)),
            "p99_abs": float(np.percentile(np.abs(e), 99))}
```

<a id="ego_estimate_check.best_delay"></a>

#### `best_delay()`

Delay d (s) minimising rms(est(T) - ref(T - d)): > 0 means the estimate is late.

```python
best_delay(est, ref, T, step=0.1, max_s=1.0)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `est` |  | the estimate |
| `ref` |  | the reference |
| `T` |  | the times wanted [s] |
| `step` | `0.1` | step of the search [s] |
| `max_s` | `1.0` | largest delay tried [s] |

**Returns** the delay [s] and the median error there

**Used by** `main`

<sub>Source: [`field_deployment/DYNAMIC/ego_estimate_check.py`](../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L122), lines 122–132</sub>

```python
def best_delay(est, ref, T, step=0.1, max_s=1.0):
    """Delay d (s) minimising rms(est(T) - ref(T - d)): > 0 means the estimate is late."""
    best = None
    for k in range(-int(max_s / step), int(max_s / step) + 1):
        d = k * step
        ok = np.isfinite(est) & (T - d >= T[0]) & (T - d <= T[-1])
        rr = np.interp(T[ok] - d, T, ref)
        e = np.median(np.abs(est[ok] - rr))          # robust to the SLAM jumps
        if best is None or e < best[1]:
            best = (d, e)
    return {"delay_s": round(best[0], 2), "median_abs_at_delay": float(best[1])}
```

1. The evaluation instants are every 0.1 s, at least 1 s inside the log.
2. The reference is computed, and the instants classified as **at rest** (speed under 0.02 m/s,
   turn rate under 1°/s) or **moving** (speed over 0.1 m/s or turn rate over 3°/s).
3. The pose estimates are computed.
4. For the gyro: the bias (the median of the 0.1 s mean at rest), the noise at rest, the sample
   rate, and the scale against the reference while moving.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L135"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 135–170 (36 lines)</summary>

```python
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="raw log with full-precision poses and GYRO lines (ros2_relay.py --bag)")
    ap.add_argument("--step-s", type=float, default=0.1, help="evaluation instants every this many s")
    ap.add_argument("--out", default=None, help="folder for summary.json and ego_estimates.png")
    args = ap.parse_args()

    P, G = read(args.log)
    if len(P) < 100:
        sys.exit("too few pose lines in %s" % args.log)
    t0, t1 = P[0, 0] + 1.0, P[-1, 0] - 1.0
    if len(G):
        t0, t1 = max(t0, G[0, 0] + 1.0), min(t1, G[-1, 0] - 1.0)
    T = np.arange(t0, t1, args.step_s)
    u_ref, v_ref, r_ref = reference(P, T)
    speed_ref = np.hypot(u_ref, v_ref)
    rest = (speed_ref < 0.02) & (np.abs(r_ref) < 1.0)
    moving = (speed_ref > 0.1) | (np.abs(r_ref) > 3.0)

    est = {
        "pose 0.1 m, 0.5 s (today)": pose_window(P, T, 0.5, decimals=1),
        "pose full, 0.5 s": pose_window(P, T, 0.5),
        "pose full, 0.25 s": pose_window(P, T, 0.25),
    }
    gyro_info = None
    if len(G):
        g_rest = gyro_mean(G, T, 0.1, 0.0)[rest]
        bias = float(np.median(g_rest)) if rest.sum() > 50 else 0.0
        gyro_info = {"bias_deg_s": bias, "rest_instants": int(rest.sum()),
                     "noise_sd_one_sample_at_rest": float(np.std(gyro_mean(G, T, 0.0, bias)[rest])),
                     "rate_hz": float(len(G) / (G[-1, 0] - G[0, 0]))}
        for label, span in (("gyro, last sample", 0.0), ("gyro, mean 0.1 s", 0.1), ("gyro, mean 0.25 s", 0.25)):
            est[label] = (None, None, gyro_mean(G, T, span, bias))
        est["gyro, mean 0.1 s, no bias removed"] = (None, None, gyro_mean(G, T, 0.1, 0.0))
        ok = moving & np.isfinite(est["gyro, mean 0.1 s"][2])
        gyro_info["scale_vs_reference"] = float(np.polyfit(est["gyro, mean 0.1 s"][2][ok], r_ref[ok], 1)[0])
```

</details>

**SLAM jumps.** Consecutive poses implying more than 3 m/s or 90°/s cannot be real motion: they
are SLAM corrections. Instants from 0.3 s before to 0.8 s after a jump are marked as near it (the
reference spans ±0.25 s, an estimate 0.5 s). The jump count, rate and sizes are reported. The
statistics are given both for all moving instants and for those away from jumps.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L172"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 172–188 (17 lines)</summary>

```python
refs = {"u": u_ref, "v": v_ref, "r": r_ref}
# SLAM jumps: consecutive poses implying more than 3 m/s or 90 deg/s
dt = np.diff(P[:, 0])
okd = dt > 1e-4
step = np.hypot(np.diff(P[:, 1]), np.diff(P[:, 2]))[okd]
dh = np.abs((np.diff(P[:, 3]) + 180) % 360 - 180)[okd]
jump = (step / dt[okd] > 3.0) | (dh / dt[okd] > 90.0)
t_jump = P[1:, 0][okd][jump]
near = np.zeros(len(T), bool)                  # reference +-0.25 s, an estimate's window 0.5 s
for tj in t_jump:
    near |= (T > tj - 0.3) & (T < tj + 0.8)
clean = moving & ~near
jumps = {"count": int(jump.sum()), "per_minute": float(jump.sum() / ((P[-1, 0] - P[0, 0]) / 60)),
         "moving_instants_near_a_jump": int((moving & near).sum()),
         "step_m_median": float(np.median(step[jump])) if jump.any() else 0.0,
         "step_m_max": float(step[jump].max()) if jump.any() else 0.0,
         "heading_deg_median": float(np.median(dh[jump])) if jump.any() else 0.0}
```

</details>

For each estimate and component, the statistics of the error are computed:

- moving, moving away from jumps, and at rest;
- the share of errors larger than the simulator's noise;
- the best delay (for u and r).

They are printed and written to `summary.json`, together with the figure.

<details>
<summary>Source: <code>main</code> in <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L189"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 189–236 (48 lines)</summary>

```python
out = {"log": os.path.basename(args.log), "instants": int(len(T)), "span_s": float(T[-1] - T[0]),
       "moving_instants": int(moving.sum()), "rest_instants": int(rest.sum()),
       "sim_noise": SIM_NOISE, "gyro": gyro_info, "slam_jumps": jumps, "estimates": {}}
print("%d instants over %.0f s (moving %d, at rest %d); simulator noise: u, v %.2f m/s, r %.1f deg/s"
      % (len(T), T[-1] - T[0], moving.sum(), rest.sum(), SIM_NOISE["u"], SIM_NOISE["r"]))
if gyro_info:
    print("gyro: %.0f Hz, bias %+.3f deg/s, one-sample sd at rest %.3f deg/s, scale against reference %.3f"
          % (gyro_info["rate_hz"], gyro_info["bias_deg_s"], gyro_info["noise_sd_one_sample_at_rest"],
             gyro_info["scale_vs_reference"]))
print("SLAM pose jumps (> 3 m/s or 90 deg/s between consecutive poses): %d (%.1f per minute), median step "
      "%.2f m, max %.2f m, median heading step %.1f deg" % (jumps["count"], jumps["per_minute"],
                                                         jumps["step_m_median"], jumps["step_m_max"],
                                                         jumps["heading_deg_median"]))
print("\n%-34s %-2s %7s %7s %7s %7s %7s | %7s %7s %7s | %6s" % ("estimate", "", "moving", "", "", "", "",
                                                              "rest", "", "", "delay"))
print("%-34s %-2s %7s %7s %7s %7s %7s | %7s %7s %7s | %6s" % ("", "", "median", "med|e|", "p95|e|", "p99|e|",
                                                              ">noise", "median", "sd", "p95|e|", "s"))
for name, (u, v, r) in est.items():
    out["estimates"][name] = {}
    for q, e in (("u", u), ("v", v), ("r", r)):
        if e is None:
            continue
        err = e - refs[q]
        sm, sr = stats(err[moving]), stats(err[rest])
        dl = best_delay(e, refs[q], T) if q in ("u", "r") else None
        over = float(np.mean(np.abs(err[moving & np.isfinite(err)]) > SIM_NOISE[q]))
        sm["share_over_sim_noise"] = over
        sc = stats(err[clean])
        sc["share_over_sim_noise"] = float(np.mean(np.abs(err[clean & np.isfinite(err)]) > SIM_NOISE[q]))
        out["estimates"][name][q] = {"moving": sm, "moving_away_from_jumps": sc, "rest": sr, "delay": dl}
        print("%-34s %-2s %7.3f %7.3f %7.3f %7.3f %6.0f%% | %7.3f %7.3f %7.3f | %6s" % (
            name, q, sm["median"], sm["median_abs"], sm["p95_abs"], sm["p99_abs"], 100 * over,
            sr["median"], sr["sd"], sr["p95_abs"], "%+.1f" % dl["delay_s"] if dl else ""))
print("\nMoving, away from SLAM jumps (%d of %d moving instants):" % (clean.sum(), moving.sum()))
print("%-34s %-2s %7s %7s %7s %7s" % ("estimate", "", "median", "med|e|", "p95|e|", ">noise"))
for name, d in out["estimates"].items():
    for q, s in d.items():
        c = s["moving_away_from_jumps"]
        print("%-34s %-2s %7.3f %7.3f %7.3f %6.0f%%" % (name, q, c["median"], c["median_abs"], c["p95_abs"],
                                                       100 * c["share_over_sim_noise"]))
if args.out:
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    try:
        figure(T, refs, est, moving, os.path.join(args.out, "ego_estimates.png"))
    except ImportError:
        pass
    print("\nwritten", args.out)
```

</details>

<a id="ego_estimate_check.figure"></a>

#### `figure()`

Plot the estimates against the reference.

```python
figure(T, refs, est, moving, path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `T` | the times wanted [s] |
| `refs` | the reference by quantity |
| `est` | the estimates by method |
| `moving` | the times at which the vessel moves |
| `path` | the image file to write |

**How it works**

Plots the reference, today's estimate and the better estimate for r and u over the 40 s window with
the most turning. That window is found by a moving sum (`np.convolve` with a box of ones) of |r|.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/ego_estimate_check.py#L239"><code>field_deployment/DYNAMIC/ego_estimate_check.py</code></a>, lines 239–270 (32 lines)</summary>

```python
def figure(T, refs, est, moving, path):
    import matplotlib                       # inside: optional, only the figure needs it
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#2b2b29", "#6b6a63", "#e4e3dd"
    c_ref, c_now, c_new = "#6b6a63", "#2a78d6", "#eb6834"
    # a 40 s window with the most turning
    w = int(round(40 / (T[1] - T[0])))
    score = np.convolve(np.abs(refs["r"]), np.ones(w), "valid")
    k = int(np.argmax(score))
    sl = slice(k, k + w)
    tt = T[sl] - T[sl][0]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)
    panels = (("r", "yaw rate r (deg/s)", "pose 0.1 m, 0.5 s (today)", "gyro, mean 0.1 s"),
              ("u", "surge u (m/s)", "pose 0.1 m, 0.5 s (today)", "pose full, 0.5 s"))
    for ax, (q, ylab, now, new) in zip(axes, panels):
        ax.plot(tt, refs[q][sl], color=c_ref, lw=2.4, label="reference (full-precision poses, centred)")
        ax.plot(tt, est[now][{"u": 0, "v": 1, "r": 2}[q]][sl], color=c_now, lw=1.6, label=now)
        ax.plot(tt, est[new][{"u": 0, "v": 1, "r": 2}[q]][sl], color=c_new, lw=1.6, label=new)
        ax.set_ylabel(ylab, color=ink)
        ax.grid(True, color=grid, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=8.5, labelcolor=ink)
    axes[-1].set_xlabel("time in the 40 s window with the most turning (s)", color=ink)
    fig.suptitle("Own-motion estimates against the reference, recording of 2026-11-26", color=ink, x=0.01,
                 ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
```

</details>

### 5.3 Findings on the recording of 2026-11-26

- **u, v:** the 0.1 m rounding is the main noise away from jumps. With full precision, the median
  |error| falls from 0.060 to 0.011 m/s, and the share above the simulator's noise from 57 % to
  6 %.
- **r:** the gyro (mean of the last 0.1 s) has no delay, whereas the pose estimate lags by 0.2 s.
  The gyro's 95th-percentile error is 1.07°/s against 1.9°/s, its scale against SLAM is 1.007, and
  it is unaffected by jumps.
- **SLAM jumps:** about 23 per minute, median 0.13 m, at most 2.5 m. Every pose-based estimate
  spikes for 0.5 s after one. This is the largest error source.

---

## 6. `p3_closed_loop.py`: the bridge steering a simulated vessel

The replays above feed the bridge a fixed stream, so they cannot show how the vessel answers its
commands. Here the simulator plays the vessel and the target, and the real bridge drives it: its own
`setup`, `take` and `handle` read telemetry lines in the vessel's format, and its `$CMD` text drives the
identified model.

```bash
python p3_closed_loop.py                                   # the 20 m pool leg and the 15 field cases
python p3_closed_loop.py --cases leg,easy_1 --heading-error 3
python p3_closed_loop.py --cases easy_1 --live             # the whole program over UDP, in real time
```

<a id="p3_closed_loop.Vessel"></a>

### `class Vessel`

The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step.

```python
class Vessel(
    built, seed, repeat, offset, heading_error, frame_turn=0.0, pillar=0.0, losses='none',
    beside=0.0, static=0.0, scans=2, in_runs=False, drift=0.0, source=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` |  | seed of the episode |
| `repeat` |  | number of the repeat, added to the seed |
| `offset` |  | time the target starts after the own ship [s]; negative starts it before |
| `heading_error` |  | error of the start heading [deg] |
| `frame_turn` | `0.0` | the pose frame turned against the pool, clockwise [deg] |
| `pillar` | `0.0` | side of the target's pillar, the only part of it that the LiDAR sees [m]; 0 shows the whole hull |
| `losses` | `'none'` | `none`, or `july` or `november` to lose the pillars as often as in the recordings of July or November 2026 |
| `beside` | `0.0` | distance of an extra static pillar from the target's line [m]; 0 for none |
| `static` | `0.0` | side of the static obstacles' pillars [m]; 0 leaves the 1 m squares |
| `scans` | `2` | scans a second, 2 or 10 |
| `in_runs` | `False` | a lost pillar mostly stays lost for seconds |
| `drift` | `0.0` | drift of the odometry's heading in 60 s [deg] |
| `source` | `None` | the bridge's `--pose-source`: `odom`, `map`, or None for the vessel's own stream |

**Methods**

| Name | Purpose |
| --- | --- |
| `lines` | The pose line, and the LiDAR line when a scan is due; with 10 scans a second the ones between, named. |
| `draw_luck` | Every 0.1 s, for each pillar: below its share it is in the scan. |
| `seen_of` | What the LiDAR's plane meets of the target. |
| `lost` | Pillar number i, there, is missing from this scan; -1: the target's. |
| `truly` | Where a place drawn from the pose `own` lies as seen from the vessel, whose true pose is another. |
| `square_errors` | [(state, mark's number, error m, range m, nearer to the target than to its pillar)] of the drawn squares. |
| `clearances` | From the own hull to the nearest obstacle, and to the nearest 1 m square in an obstacle's place, m. |
| `truth` | The true poses and shapes, for a picture of the run. |
| `hull_error` | (centre error m, heading error deg, nearer to a static obstacle) of a drawn hull, as seen from the vessel: `own` is the pose it was drawn from, and the errors of that pose are not the hull's. |
| `step` | Both ships over one step from time t; returns what the own ship's hull touches, if anything. |

**How it works**

- Both ships start from rest. `own_release` and `target_release` hold one of them back, by the offsets
  that restore the planned encounter from a standing start.
- `obey` reads a `$CMD` message and undoes the vessel's rudder sign.
- `lines` writes the pose from the start mark (x along the pool, y left; turned by `--frame-turn`) at 10 Hz, and a scan at 2 Hz. With `--scans 10`
  it writes the scans between as well, each cast from where the ships are then.
- With `--pillar` the target is the field platform, 1.48 m x 0.65 m, and the LiDAR sees only its pillar; `--target-hull` lets the bridge
  draw the hull. `hull_error` compares the drawn hull with the true one, as seen from the vessel.
- With `--static-pillar` the layout's obstacles are pillars as well, for the LiDAR and for contacts. `square_errors` compares the drawn squares with
  them, and `clearances` measures the own hull's distance to the pillars and to 1 m squares in their place.
- `--losses` takes a pillar out of a scan as often, by range, as in the July or the November recordings, each scan drawn on its own.
  With `--losses-in-runs` the draws hang together over seconds, as those of D0-6 did: at 6-8 m a pillar was in 0.38 of the scans and in at least
  one of five for 0.70 of the decisions, where independent draws give 0.91.
- `--drift DEG` lets the odometry's heading drift by that much in 60 s, to starboard in the even repeats and to port in the odd ones.
  Its x and y are summed up from steps along that heading, as on 2026-11-26. With `--pose-source map` x and y come from a map without errors
  and the heading from that odometry. `--correct-heading` is the bridge's option.
- `--keep DIR` keeps each run's log and adds `truth.jsonl`, the true poses and shapes per decision.
- `step` moves both ships by 0.1 s and returns what the own ship's hull touches. Collisions therefore
  use the true positions.

**Used by** [`run`](#p3_closed_loop.run), [`run_live`](#p3_closed_loop.run_live)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_closed_loop.py#L96"><code>field_deployment/DYNAMIC/p3_closed_loop.py</code></a>, lines 96–249 (154 lines)</summary>

```python
class Vessel:
    """The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step."""

    def __init__(self, built, seed, repeat, offset, heading_error, frame_turn=0.0, pillar=0.0, losses="none", beside=0.0,
                 static=0.0, scans=2, in_runs=False, drift=0.0, source=None):
        self.pillar, self.losses, self.missing = pillar, losses, np.random.default_rng(5000 + repeat)
        self.scans, self.in_runs, self.more = scans, in_runs, np.random.default_rng(6000 + repeat)      # more: draws that --scans 2 lacks
        self.slow = self.luck = None
        self.square = lambda x, y, h, side=pillar: targets.hull_polygon(x, y, h, [
            (0.5 * side * a, 0.5 * side * b) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
        if pillar:
            targets.hull_polygon.__defaults__ = (OUTLINE,)      # the hull that collides, in this process
        env = self.env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                                     vessel_randomisation=None)
        env.reset(seed=int(seed or 0) + 10000 * repeat, options={"generated": copy.deepcopy(built), "initial_speed": 0.0})
        self.x0, self.y0 = env.asv_x, env.asv_y
        if heading_error:
            env.asv_h += heading_error
            env.model._s[3, 0] += math.radians(heading_error)
        self.a0 = math.radians(frame_turn)
        self.drift, self.source = drift * (-1) ** repeat / 60.0, source         # deg/s
        self.odom, self.was = [0.0, 0.0], (self.x0, self.y0)        # ahead and left as a drifting odometry has them
        self.target = env.targets[0] if env.targets else None
        self.v_target, self.box = 0.0, None
        if self.target:
            t = self.target
            self.v_target, self.box, self.mark = float(t.speed), t.stop_box, (t.x, t.y)
            t.speed, t.stop_box = 0.0, None
            if beside:                          # half-way to the closest approach, on the side away from the own ship's path
                a, along = math.radians(t.heading), 0.5 * self.v_target * 12.0
                spots = [(t.x + along * math.sin(a) + side * beside * math.cos(a),
                          t.y + along * math.cos(a) - side * beside * math.sin(a)) for side in (1, -1)]
                spot = max(spots, key=lambda p: abs(env.path.project(*p, 0.0).cross_track_error))
                env.obstacles = list(env.obstacles) + [self.square(*spot, t.heading + 20.0, 0.4)]
        if static:
            env.obstacles = [self.square(*np.mean(poly, axis=0), 0.0, static) for poly in env.obstacles]
        self.static = static
        self.own_release, self.target_release = max(0.0, -offset), max(0.0, offset)
        self.command = [0.0, 0.0]               # simulator rudder %, rpm

    def obey(self, message, rudder_sign, s2_to_rpm):
        _, rudder, s2 = message.split(",")
        self.command = [float(rudder) / rudder_sign, s2_to_rpm(float(s2))]

    def lines(self, t, scan):
        """The pose line, and the LiDAR line when a scan is due; with 10 scans a second the ones between, named."""
        env, a0 = self.env, self.a0
        dx, dy = env.asv_x - self.x0, env.asv_y - self.y0
        ahead, left = dx * math.sin(a0) + dy * math.cos(a0), -dx * math.cos(a0) + dy * math.sin(a0)
        yaw = -((math.degrees(a0) * -1 + env.asv_h + 180.0) % 360.0 - 180.0)
        out = ["[%s]%+08.3f,%+08.3f,%+08.3f" % (_ts(STAMP0 + t), ahead, left, yaw)]
        if self.drift or self.source:
            off = self.drift * (t - self.own_release)
            a, dx, dy = a0 - math.radians(off), env.asv_x - self.was[0], env.asv_y - self.was[1]
            self.odom = [self.odom[0] + dx * math.sin(a) + dy * math.cos(a), self.odom[1] - dx * math.cos(a) + dy * math.sin(a)]
            self.was = (env.asv_x, env.asv_y)
            text = "%+08.3f,%+08.3f,%+08.3f" % (*self.odom, (yaw - off + 180.0) % 360.0 - 180.0)
            out = ["[%s]%s" % (_ts(STAMP0 + t), text)] if self.source != "map" else ["[%s]ODOM,%s" % (_ts(STAMP0 + t), text)] + out
        self.draw_luck(scan)
        if scan or self.scans > 2:
            scene = [q for i, q in enumerate(env.obstacles) if not (self.static and self.lost(i, *np.mean(q, axis=0)))]
            scene += [self.seen_of(q) for q in env.targets]
            scene += [env.wall_polygon] if env.facility_walls else []
            env.lidar.scan((env.asv_x, env.asv_y), env.asv_h, obstacles=scene)
            line = telemetry_lines(STAMP0 + t, (0, 0, 0), env.lidar.ranges, decimals=3)[1]
            out.append(line if scan else line.replace("]", "]SCAN", 1))
        return out

    def draw_luck(self, scan):
        """Every 0.1 s, for each pillar: below its share it is in the scan."""
        n = (len(self.env.obstacles) if self.static else 0) + bool(self.pillar)
        if self.losses == "none" or not n:
            return
        self.luck = (self.missing if scan else self.more).random(n)
        if self.in_runs:
            anew = self.more.random((3, n))
            self.slow = anew[0] if self.slow is None else np.where(anew[1] < RENEWED, anew[0], self.slow)
            self.luck = np.where(anew[2] < SLOW_SHARE, self.slow, self.luck)

    def seen_of(self, target):
        """What the LiDAR's plane meets of the target."""
        if not self.pillar:
            return target.hull()
        if self.lost(-1, target.x, target.y):
            return [(-500.0, -500.0), (-500.0, -499.0), (-499.0, -499.0)]
        return self.square(target.x, target.y, target.heading)

    def lost(self, i, x, y):
        """Pillar number i, there, is missing from this scan; -1: the target's."""
        if self.losses == "none":
            return False
        far, table = math.hypot(x - self.env.asv_x, y - self.env.asv_y), JULY_FOUND if self.losses == "july" else NOVEMBER_FOUND
        return self.luck[i] >= next(share for below, share in table if far < below)

    def truly(self, x, y, own):
        """Where a place drawn from the pose `own` lies as seen from the vessel, whose true pose is another."""
        env = self.env
        a, dx, dy = math.radians(env.asv_h - own[2]), x - own[0], y - own[1]
        return env.asv_x + dx * math.cos(a) + dy * math.sin(a), env.asv_y - dx * math.sin(a) + dy * math.cos(a)

    def square_errors(self, report, own):
        """[(state, mark's number, error m, range m, nearer to the target than to its pillar)] of the drawn squares."""
        env, out = self.env, []
        for i, s in enumerate(report.get("squares", ())):
            if s["place"] is not None:
                x, y = self.truly(*s["place"], own)
                px, py = np.mean(env.obstacles[i], axis=0)
                off = math.hypot(x - px, y - py)
                out.append((s["state"], i, off, math.hypot(px - env.asv_x, py - env.asv_y), math.hypot(x - self.target.x, y - self.target.y) < off))
        return out

    def clearances(self):
        """From the own hull to the nearest obstacle, and to the nearest 1 m square in an obstacle's place, m."""
        hull = self.env.hull_polygon()
        return [min((polygon_distance(hull, q if side is None else self.square(*np.mean(q, axis=0), 0.0, side)) for q in self.env.obstacles),
                    default=99.0) for side in (None, 1.0)]

    def truth(self, t):
        """The true poses and shapes, for a picture of the run."""
        env, q = self.env, self.target
        return {"t": t, "own": [env.asv_x, env.asv_y, env.asv_h], "own_hull": env.hull_polygon(),
                "target": [q.x, q.y, q.heading], "target_hull": q.hull(), "target_pillar": self.square(q.x, q.y, q.heading) if self.pillar else None,
                "obstacles": list(env.obstacles)}

    def hull_error(self, report, own):
        """(centre error m, heading error deg, nearer to a static obstacle) of a drawn hull, as seen from the vessel:
        `own` is the pose it was drawn from, and the errors of that pose are not the hull's."""
        x, y = self.truly(*report["pose"][:2], own)
        heading = report["pose"][2] + self.env.asv_h - own[2]
        off = math.hypot(x - self.target.x, y - self.target.y)
        others = [math.hypot(*(np.mean(poly, axis=0) - (x, y))) for poly in self.env.obstacles]
        return off, abs((heading - self.target.heading + 180.0) % 360.0 - 180.0), min(others, default=99.0) < off

    def step(self, t, dt):
        """Both ships over one step from time t; returns what the own ship's hull touches, if anything."""
        env, target = self.env, self.target
        dx, dy, env.asv_h, env.asv_w = env.model.update(self.command[1], self.command[0], dt)
        env.asv_x, env.asv_y = env.asv_x + dx, env.asv_y + dy
        env.u_body, env.v_body = env.model.u, env.model.v
        if target:
            if self.box is not None and math.hypot(target.x - self.mark[0], target.y - self.mark[1]) >= 1.0:
                target.stop_box, self.box = self.box, None
            if t >= self.target_release - 1e-9:
                target.speed = self.v_target * math.tanh((t - self.target_release + dt / 2) * self.v_target / K_TAU)
            target.step(dt, own={"x": env.asv_x, "y": env.asv_y, "velocity": env._own_velocity(), "heading": env.asv_h})
        return env.collision_kind(env.hull_polygon())

    def cross_track(self):
        env = self.env
        return abs(env.path.project(env.asv_x, env.asv_y, env.asv_h).cross_track_error)

    def goal_distance(self):
        end = self.env.path.points[-1]
        return math.hypot(self.env.asv_x - end[0], self.env.asv_y - end[1])
```

</details>

<a id="p3_closed_loop.run"></a>

### `run()`

Steer a simulated vessel through one case, in simulated time.

```python
run(job)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `job` | case, start offset [s], heading error [deg], repeat, kind of own-motion estimate, the bridge's `--heading` and the turn of the pose frame [deg] |

**Returns** the result of the run

**How it works**

One case in simulated time: decisions take effect at once and no socket is opened.

1. The live program's options and `setup` build the bridge, as on the water, with
   `--stop-at-goal` and `--heading received`, for the simulated vessel's ideal pose, or `--heading walls` when asked;
   `--frame-turn` turns the pose frame against the pool.
2. `sensor_frame` wraps the bridge's `frame_to_sensor`. It adds the pose noise of training (0.03 m, 0.2°)
   and, with `--ego`, replaces the own-motion input to compare estimates.
3. The run ends at the bridge's own stop, a contact or 150 s. After a stop the vessel coasts on, and what
   it then touches is recorded (`after_stop`): the time left to take over by radio.

**Used by** [`p3_disturbance_study.run`](#p3_disturbance_study.run), `p3_stop_tests.walls_tests`, `p3_stop_tests.hull_tests`, `p3_stop_tests.between_tests`, `p3_stop_tests.correction_tests`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_closed_loop.py#L256"><code>field_deployment/DYNAMIC/p3_closed_loop.py</code></a>, lines 256–374 (119 lines)</summary>

```python
def run(job):
    name, offset, heading_error, repeat, ego, heading, frame_turn = job[:7]
    target_seen, extra = dict((job[7:] or ({},))[0]), (job[7:] or (0, []))[1]     # how the pillars are seen, more options of the bridge
    keep = target_seen.pop("keep", None)
    gc.collect()                    # the run before: its policy holds 0.5 GB until the cycles are collected
    torch.set_num_threads(1)
    targets.hull_polygon.__defaults__ = (targets.HULL_OFFSETS,)     # the case before in this process may have changed it
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        args = live.build_parser().parse_args(geometry(name) + [
            "--heading", heading, "--stop-at-goal", "--safety", "off", "--headless", "--run-id", f"{name}-{repeat}" if keep else "r",
            "--out-dir", keep or tempfile.mkdtemp(prefix="p3_closed_loop_")] + extra)
        built, seed, _ = live.scenario_from_args(args)
        bridge, folder, _ = live.setup(args)
        ship = Vessel(built, seed, repeat, offset, heading_error, frame_turn, **target_seen)
    env, target, own_release = ship.env, ship.target, ship.own_release
    sync = PoseSync(BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map="nov2026"))
    rng, gyro, convert = np.random.default_rng(1000 + repeat), [0.0], pb.frame_to_sensor
    rng_between = np.random.default_rng(2000 + repeat)

    def sensor_frame(*a, **k):
        s = convert(*a, **k)
        x, y, h = s.pose
        if "missed_cycles" not in k:            # a scan between two decisions
            s.pose = tuple(np.array(s.pose) + rng_between.normal(0, (0.03, 0.03, 0.2)))
            return s
        s.pose = (x + rng.normal(0, 0.03), y + rng.normal(0, 0.03), h + rng.normal(0, 0.2))
        u, v, r = s.ego
        if ego == "gyro+mid":
            a_mid = math.radians(r) * cfg.UPDATE_RATE / 2
            u, v = u * math.cos(a_mid) - v * math.sin(a_mid), v * math.cos(a_mid) + u * math.sin(a_mid)
        if ego.startswith("gyro"):
            r = gyro[0]
        elif ego == "true":
            u, v, r = (env.u_body + rng.normal(0, 0.05), env.v_body + rng.normal(0, 0.05), env.asv_w + rng.normal(0, 1.0))
        s.ego = (u, v, r)
        return s

    pb.frame_to_sensor = sensor_frame

    def send(message):
        ship.obey(message, pb.RUDDER_SIGN, live.estop_mod.s2_to_rpm)
        return True

    dt = cfg.PHYSICS_DT
    row = {"case": name, "ego": ego, "repeat": repeat, "offset_s": offset, "heading_error_deg": heading_error,
           "heading": heading, "frame_turn_deg": frame_turn, "outcome": "timeout",
           "max_cross_track_m": 0.0, "max_pose_error_m": 0.0, "min_centre_range_m": None}
    stop_at, drawn, squares, truth, clear, turned, wrong = None, [], [], [], [99.0, 99.0], [], collections.Counter()
    for k in range(int(150 / dt)):
        t = k * dt
        if t >= own_release - 1e-9:
            lines = ship.lines(t, round((t - own_release) / dt) % round(cfg.UPDATE_RATE / dt) == 0)
            for line in lines:
                with contextlib.redirect_stdout(out):
                    frame = bridge.take(line, t, sync)
                    if frame is not None:
                        bridge.handle(frame, fresh=sync.last_fresh, pose_age_s=0.0, pose_wait_s=0.0, t_release=t,
                                      send=send)
                        ex, ey, eh = bridge.bridge.env.estimated_pose()
                        turned.append(abs((eh - env.asv_h + 180.0) % 360.0 - 180.0))
                        if bridge.correction is not None:
                            read, yaw = bridge.correction.readings[-1], frame.yaw_deg
                            wrong["no walls" if read is None else "wrong" if abs((read + yaw - env.asv_h + 45.0) % 90.0 - 45.0) > 5.0 else "right"] += 1
                        row["max_pose_error_m"] = max(row["max_pose_error_m"], math.hypot(ex - env.asv_x, ey - env.asv_y))
                        if keep and target:
                            truth.append(dict(ship.truth(t), t_frame=frame.t_sec))
                        own = (ex, ey, eh + (bridge.target_hull.late if bridge.target_hull is not None else 0.0))
                        if bridge.target_hull is not None and stop_at is None:
                            squares += [(round(t - own_release, 1), *s) for s in ship.square_errors(bridge.target_hull.report, own)]
                        if bridge.target_hull is not None and bridge.target_hull.report["pose"] is not None:
                            far = math.hypot(target.x - env.asv_x, target.y - env.asv_y)
                            row.setdefault("hull_first", [round(t - ship.target_release, 1), round(far, 1)])
                            drawn.append((bridge.target_hull.report["state"], *ship.hull_error(bridge.target_hull.report, own)))
            if bridge.stopped is not None and stop_at is None:
                stop_at = t
                row.update(outcome=bridge.stopped["kind"], stop_s=round(t - own_release, 1),
                           speed_at_stop=round(env.u_body, 2),
                           goal_distance_at_stop_m=round(ship.goal_distance(), 2))
        gyro[0] = env.asv_w - GYRO_BIAS + rng.normal(0, GYRO_SD)
        hit = ship.step(t, dt)
        if target and stop_at is None:
            r = math.hypot(target.x - env.asv_x, target.y - env.asv_y)
            row["min_centre_range_m"] = min(r, row["min_centre_range_m"] or r)
            if ship.static:
                clear = [min(pair) for pair in zip(clear, ship.clearances())]
        if hit is not None:
            if stop_at is None:
                row["outcome"] = f"collision:{hit}"
            else:                               # coasting on after the bridge's stop: time left to take over
                row["after_stop"] = f"{hit} after {t - stop_at:.1f} s at {env.u_body:.2f} m/s"
            break
        if stop_at is None:
            row["max_cross_track_m"] = max(row["max_cross_track_m"], ship.cross_track())
        elif env.u_body < 0.05 or t - stop_at > 40.0:
            row["after_stop"] = f"clear, {env.u_body:.2f} m/s"
            break
    row["decisions"], row["bridge_errors"] = bridge.frames, bridge.errors
    if ship.drift or bridge.correction is not None:
        row.update(heading_error_med_deg=float(np.median(turned)), heading_error_max_deg=float(max(turned)))
    if bridge.correction is not None:
        row.update(walls=dict(wrong), correction=dict(bridge.correction.counts), largest_step_deg=bridge.correction.largest_step)
    row.update({k: v for k, v in target_seen.items() if v and v != "none"})
    if bridge.target_hull is not None:
        row.update(hull=dict(bridge.target_hull.counts), hull_on_other=sum(d[3] for d in drawn),
                   hull_centre_errors_m={s: [round(d[1], 3) for d in drawn if d[0] == s] for s in ("found", "kept")},
                   hull_heading_errors_deg={s: [round(d[2], 1) for d in drawn if d[0] == s] for s in ("found", "kept")})
    if ship.static:
        row.update(obstacle_clearance_m=clear[0], square_clearance_m=clear[1])
    if squares:
        row.update(square_errors_m={s: [round(q[3], 3) for q in squares if q[1] == s] for s in ("found", "kept")},
                   squares_found={str(q[2]): [q[0], round(q[4], 1)] for q in reversed(squares)},
                   square_on_target=sum(q[5] for q in squares))
    bridge.close()
    if keep:
        with open(os.path.join(folder, "truth.jsonl"), "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(pb.jsonable(s)) + "\n" for s in truth)
    pb.frame_to_sensor = convert
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
```

</details>

<a id="p3_closed_loop.run_live"></a>

### `run_live()`

`udp_live_p3.py` as its own program, steering the simulated vessel in real time.

```python
run_live(job)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `job` | case, start offset [s], heading error [deg], and the two settings of the link failure |

**Returns** the result of the run

**How it works**

The same, with `udp_live_p3.py` started as its own program and the vessel simulated in real time on a
free loopback port. `--link-down FROM TO` cuts the link both ways for a time, and `--silence` says what
the vessel then does with its last command.

Result: with 10 noise draws per case, 141 of 150 runs of the 15 field cases reach the goal.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_closed_loop.py#L377"><code>field_deployment/DYNAMIC/p3_closed_loop.py</code></a>, lines 377–461 (85 lines)</summary>

```python
def run_live(job):
    """`udp_live_p3.py` as its own program, steering the simulated vessel in real time."""
    name, offset, heading_error, link_down, silence, heading, frame_turn = job
    folder = tempfile.mkdtemp(prefix="p3_closed_loop_live_")
    with contextlib.redirect_stdout(io.StringIO()):
        built, seed, _ = live.scenario_from_args(live.build_parser().parse_args(geometry(name)))
        ship = Vessel(built, seed, 0, offset, heading_error, frame_turn)
    env = ship.env
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(240.0)                      # the bridge loads its model first: a minute on a busy laptop
    log = open(os.path.join(folder, "bridge.txt"), "w")
    bridge = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "udp_live_p3.py")] + geometry(name) + [
        "--heading", heading, "--stop-at-goal", "--headless", "--start-now", "--bind-ip", "127.0.0.1", "--local-port", "0",
        "--server-port", str(sock.getsockname()[1]), "--idle-exit-s", "5", "--run-id", "r", "--out-dir", folder],
        cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    row = {"case": name, "live": True, "link_down": link_down, "silence": silence if link_down else None,
           "outcome": "timeout", "max_cross_track_m": 0.0, "min_centre_range_m": None}
    dt, zero, history = cfg.PHYSICS_DT, live.EXIT_ZERO, []
    try:
        _, client = sock.recvfrom(4096)
        sock.settimeout(0.0)
        t0, first, last, stop_at, late = time.perf_counter(), None, None, None, 0.0
        for k in range(int(150 / dt)):
            t = k * dt
            wait = t0 + t - time.perf_counter()
            late = max(late, -wait)
            time.sleep(max(0.0, wait))
            since = None if first is None else t - first
            down = bool(link_down) and since is not None and link_down[0] <= since < link_down[1]
            while True:
                try:
                    message = sock.recvfrom(4096)[0].decode()
                except (BlockingIOError, ConnectionResetError):
                    break
                if message.startswith("$CMD") and not down:
                    first, last = (t if first is None else first), t
                    ship.obey(message, pb.RUDDER_SIGN, live.estop_mod.s2_to_rpm)
                    history.append((t, message.strip()))
            if silence == "neutral" and last is not None and t - last > 1.0:
                ship.command = [0.0, 0.0]
            if t >= ship.own_release - 1e-9 and not down:
                for line in ship.lines(t, round((t - ship.own_release) / dt) % round(cfg.UPDATE_RATE / dt) == 0):
                    sock.sendto((line + "\n").encode(), client)
            # the bridge has stopped once zero commands repeat (the policy never sends exact zeros)
            if stop_at is None and len(history) >= 2 and history[-1][1] == history[-2][1] == zero:
                stop_at = history[-2][0]
                row.update(stopped_s=round(stop_at - first, 1), speed_at_stop=round(env.u_body, 2),
                           goal_distance_at_stop_m=round(ship.goal_distance(), 2))
            hit = ship.step(t, dt)
            if ship.target and stop_at is None:
                r = math.hypot(ship.target.x - env.asv_x, ship.target.y - env.asv_y)
                row["min_centre_range_m"] = min(r, row["min_centre_range_m"] or r)
            if hit is not None:
                where = "" if stop_at is None else f" {t - stop_at:.1f} s after the stop"
                row["touched"] = f"{hit}{where}, at {env.u_body:.2f} m/s"
                break
            if stop_at is None:
                row["max_cross_track_m"] = max(row["max_cross_track_m"], ship.cross_track())
            elif env.u_body < 0.05 or t - stop_at > 20.0:
                break
        row["vessel_late_max_s"] = round(late, 3)
    finally:
        try:
            bridge.wait(timeout=60)             # it ends itself 5 s after the last line
        except subprocess.TimeoutExpired:
            bridge.kill()
            row["bridge"] = "did not end by itself"
        log.close()
        sock.close()
    try:
        with open(os.path.join(folder, "r", "summary.json"), encoding="utf-8") as fh:
            summary = json.load(fh)
        with open(os.path.join(folder, "r", "decisions.jsonl"), encoding="utf-8") as fh:
            took = sorted(q["seconds"]["release_to_sent"] for q in map(json.loads, fh) if "seconds" in q)
    except OSError as exc:
        row.update(outcome="no summary", bridge=str(exc), folder=folder)
        return row
    stop = summary["auto_stop"]
    row["outcome"] = stop["kind"] if stop else f"collision:{row['touched'].split(',')[0]}" if "touched" in row else "timeout"
    row.update(decisions=summary["decisions"], bridge_errors=summary["errors"], stale=summary["pose_sync"]["stale"],
               backlog_frames=summary["backlog_frames"], exit_zero_sent=summary["exit_zero_sent"],
               shadow_decisions=(summary["shadow"] or {}).get("decisions"),
               decision_ms_median=round(1e3 * took[len(took) // 2]), decision_ms_max=round(1e3 * took[-1]))
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
```

</details>

---

## 7. `p3_disturbance_study.py`: the same runs, disturbed

The class `Disturbed` changes only what the bridge receives. The vessel, the target, the walls and every
contact stay the simulator's.

- **`jumps`:** the pose error is drawn anew at random times, 23 per minute with a median step of 0.13 m,
  as the SLAM pose jumped on 2026-11-26. `jumps_x3` makes them three times as large.
- **`shift`:** one sideways jump of 0.9 m that stays.
- **`ghost`:** a small moving return just inside the map's side edge, 5 s on and 5 s off, as the false
  tracks of the July logs.
- **`_filt`:** the same disturbance with the bridge's `--ego-jump-m 0.15`.

`watched` counts how often a moving track lies away from the true target. The random numbers depend on
the case and the repeat only, so every condition meets the same draws.

| Condition | Runs reaching the goal, of 150 |
| --- | --- |
| none | 141 |
| jumps as measured | 137 |
| jumps three times as large | 113 |
| lasting shift of 0.9 m | 114 |
| false moving object | 120 |

<sub>Source: [`field_deployment/DYNAMIC/p3_disturbance_study.py`](../asv-lidar/field_deployment/DYNAMIC/p3_disturbance_study.py#L43), lines 43–48</sub>

```python
JUMPS_PER_MIN, STEP_M, STEP_DEG = 23.2, 0.129, 0.766
SD_M = STEP_M / (1.1774 * math.sqrt(2))         # per axis: the difference of two draws has this median
SD_DEG = STEP_DEG / (0.6745 * math.sqrt(2))
FALSE_M = 1.5
FILTER = ["--ego-jump-m", "0.15"]
CONDITIONS = ("none", "jumps", "jumps_filt", "jumps_x3", "shift", "shift_filt", "ghost")
```

<a id="p3_disturbance_study.run"></a>

### `run()`

The same run with one disturbance added.

```python
run(job)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `job` | case, start offset [s], repeat and disturbance |

**Returns** the result of the run

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_disturbance_study.py#L51"><code>field_deployment/DYNAMIC/p3_disturbance_study.py</code></a>, lines 51–140 (90 lines)</summary>

```python
def run(job):
    name, offset, repeat, condition = job
    kind = condition.replace("_filt", "")
    # the same draws in every process, and for every condition of one case and repeat
    rng = np.random.default_rng([repeat, sum(map(ord, name)), 77])
    seen = collections.Counter()
    ships, plain_vessel, plain_geometry, plain_setup = [], cl.Vessel, cl.geometry, live.setup

    class Disturbed(plain_vessel):
        error, next_jump, ghost, started = (0.0, 0.0, 0.0), None, None, None

        def __init__(self, *a):
            super().__init__(*a)
            ships.append(self)

        def lines(self, t, scan):
            if self.started is None:
                self.started = t
                self.next_jump = t + rng.exponential(60.0 / JUMPS_PER_MIN)
            since = t - self.started
            if kind.startswith("jumps") and t >= self.next_jump:
                k = 3.0 if kind == "jumps_x3" else 1.0
                self.error = (rng.normal(0, k * SD_M), rng.normal(0, k * SD_M), rng.normal(0, k * SD_DEG))
                self.next_jump = t + rng.exponential(60.0 / JUMPS_PER_MIN)
            if kind == "shift" and since >= 8.0 and self.error == (0.0, 0.0, 0.0):
                self.error = (0.0, 0.9 * (1 if rng.random() < 0.5 else -1), 0.0)
            env, scene = self.env, self.env.obstacles
            if kind == "ghost":
                polygon = self.ghost_polygon(since)
                if polygon is not None:
                    env.obstacles = list(scene) + [polygon]
            try:
                out = super().lines(t, scan)
            finally:
                env.obstacles = scene
            if any(self.error):
                stamp, values = out[0].split("]")
                a, b, c = (float(q) + e for q, e in zip(values.split(","), self.error))
                out[0] = "%s]%+08.3f,%+08.3f,%+08.3f" % (stamp, a, b, (c + 180.0) % 360.0 - 180.0)
            return out

        def ghost_polygon(self, since):
            phase, env = since % 10.0, self.env
            if phase >= 5.0:
                self.ghost = None
                return None
            if self.ghost is None:              # just inside the map's side edge, ahead of the vessel
                side = rng.random() < 0.5
                ahead = 1.0 if math.cos(math.radians(env.asv_h)) >= 0 else -1.0
                self.ghost = (0.8 if side else env.map_width - 0.8, env.asv_y + ahead * rng.uniform(2.0, 7.0),
                              rng.uniform(0.23, 0.65) * (1 if rng.random() < 0.5 else -1))
            x, y, v = self.ghost
            y += v * phase
            return [(x - 0.2, y - 0.2), (x + 0.2, y - 0.2), (x + 0.2, y + 0.2), (x - 0.2, y + 0.2)]

    def setup(args):
        got = plain_setup(args)
        handler, handle = got[0], got[0].handle

        def watched(*a, **k):
            decision = handle(*a, **k)
            if decision is None or handler.stopped is not None:
                return decision
            env, ship = handler.bridge.env, ships[0]
            ex, ey, _ = env.estimated_pose()
            shift = (ex - ship.env.asv_x, ey - ship.env.asv_y)      # the map moves with the pose error
            false, true = 0, 0
            for track in env.tracks:
                x, y = track.position[0] - shift[0], track.position[1] - shift[1]
                if ship.target and math.hypot(x - ship.target.x, y - ship.target.y) <= FALSE_M:
                    true += 1
                else:
                    false += 1
            seen.update(decisions=1, false=bool(false), true=bool(true))
            return decision

        handler.handle = watched
        return got

    cl.Vessel, live.setup = Disturbed, setup
    if condition.endswith("_filt"):
        cl.geometry = lambda n: plain_geometry(n) + FILTER
    try:
        row = cl.run((name, offset, 0.0, repeat, "bridge", "received", 0.0))
    finally:
        cl.Vessel, cl.geometry, live.setup = plain_vessel, plain_geometry, plain_setup
    n = max(1, seen["decisions"])
    row.update(condition=condition, false_track_share=round(seen["false"] / n, 3),
               true_track_share=round(seen["true"] / n, 3))
    return row
```

</details>

---

## 8. `position_check.py`: the two pose topics against the walls

**`read`, `by_walls` and `check`**

The run is placed as the bridge does it: both topics start at the path's start, and the map's frame is turned by the
difference of the headings at SPACE. The line `bridge` is the pose the policy was given, with the error of its heading against the
walls: a replay with `--correct-heading` beside the run itself shows the effect of that option. The error is the median over the last 3 s of the log, scan by scan, so slow
motion at the end does not enter.

<sub>Source: [`field_deployment/DYNAMIC/position_check.py`](../asv-lidar/field_deployment/DYNAMIC/position_check.py#L31), lines 31–34</sub>

```python
POOL_M = (14.3, 26.7)       # between the side walls and between the end walls, from the July scans; tape it
LIDAR_AHEAD_M = 0.63        # of base_link, on the vessel (/tf_static, 2026-12-03)
HALF_STEP_M = 0.05          # LiDAR ranges are cut to 0.1 m
SPAN_S = 3.0
```

<a id="position_check.read"></a>

### `read()`

(config, time of SPACE, {topic: rows of t, x, y, heading}, [(t, ranges)]) of a run's telemetry.log.

```python
read(path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `path` | the run's `telemetry.log` |

**Returns** the run's options, the time of SPACE, the poses of each topic, the scans

**Raises** `SystemExit`

**Used by** [`check`](#position_check.check)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/position_check.py#L37"><code>field_deployment/DYNAMIC/position_check.py</code></a>, lines 37–64 (28 lines)</summary>

```python
def read(path):
    """(config, time of SPACE, {topic: rows of t, x, y, heading}, [(t, ranges)]) of a run's telemetry.log."""
    decoder = BluefinStreamDecoder(pose_map="nov2026")
    config, t, t_start, poses, scans, own = {}, None, None, {"odom": [], "map": []}, [], "odom"
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("#P3CONFIG,"):
                config = json.loads(line.split(",", 1)[1])
                own = config["args"]["pose_source"]
                if own not in poses or config["args"]["origin"] != "start":
                    raise SystemExit(f"[CHECK] {path}: not a run with --pose-source and --origin start")
            elif line.startswith("#P3START,"):
                t_start = t
            second, pose = SECOND_POSE_LINE.match(line), BluefinStreamDecoder._re_pose.match(line)
            if second or pose:
                t = log_parser._ts_to_seconds((second or pose).group("ts"))
                a, b, c = (float(v) for v in (second.group("a", "b", "c") if second else pose.group("y", "x", "yaw")))
                topic = second.group("name").lower() if second else own
                poses[topic].append((t, *log_parser.POSE_MAPS["nov2026"](a, b, c)))
            if line.startswith("[") and not second:
                frame = decoder.feed(line)
                if frame is not None:
                    t = log_parser._ts_to_seconds(frame.ts_str.strip("[]"))
                    scans.append((t, frame.lidar_m))
    if t_start is None:
        raise SystemExit(f"[CHECK] {path}: no start with SPACE in it")
    return config, t_start, {k: np.array(v) for k, v in poses.items() if v}, scans
```

</details>

<a id="position_check.by_walls"></a>

### `by_walls()`

(base_link in the pool, m from its left and near walls; heading in the pool), or None where a direction has no wall.

```python
by_walls(ranges, yaw_deg, rotation, beam0_deg, pool)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `ranges` | one scan, clockwise [m] |
| `yaw_deg` | heading in the pose frame [deg] |
| `rotation` | clockwise rotation from the pose frame to the pool [deg] |
| `beam0_deg` | direction of the first beam [deg] |
| `pool` | width and length of the pool [m] |

**Returns** the position in the pool (x, y) [m] and the heading there [deg], or None without a wall in either direction

**Used by** [`check`](#position_check.check)

<sub>Source: [`field_deployment/DYNAMIC/position_check.py`](../asv-lidar/field_deployment/DYNAMIC/position_check.py#L67), lines 67–78</sub>

```python
def by_walls(ranges, yaw_deg, rotation, beam0_deg, pool):
    """(base_link in the pool, m from its left and near walls; heading in the pool), or None where a direction has no wall."""
    walls = pool_walls.WallHeading(0.0, beam0_deg, rotation)
    walls.add(0.0, ranges, yaw_deg)
    _, _, off, d = walls.scans[0]
    place = []
    for low, high, size in (("left", "right", pool[0]), ("astern", "ahead", pool[1])):
        seen = ([d[low] + HALF_STEP_M] if low in d else []) + ([size - d[high] - HALF_STEP_M] if high in d else [])
        if not seen:
            return None
        place.append(sum(seen) / len(seen))
    return np.array(place) - LIDAR_AHEAD_M * np.array([math.sin(math.radians(off)), math.cos(math.radians(off))]), off
```

<a id="position_check.check"></a>

### `check()`

{topic, "walls" or "bridge": end, to_goal_m, error_m, heading_error_deg, jump_m, jumps} of one run.

```python
check(run_dir, pool=POOL_M)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `run_dir` |  | folder of the run |
| `pool` | `POOL_M` | width and length of the pool [m] |

**Returns** for each topic, the walls and the bridge: end position, distance to the goal, error, largest jump, heading error

**Raises** `SystemExit`

**Used by** `p3_stop_tests.map_position_tests`, `main`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/position_check.py#L81"><code>field_deployment/DYNAMIC/position_check.py</code></a>, lines 81–131 (51 lines)</summary>

```python
def check(run_dir, pool=POOL_M):
    """{topic, "walls" or "bridge": end, to_goal_m, error_m, heading_error_deg, jump_m, jumps} of one run."""
    config, t_start, poses, scans = read(os.path.join(run_dir, "telemetry.log"))
    args, start = config["args"], np.array(config["start_xy"], dtype=float)
    goal = np.array([float(v) for v in args["goal"].split(",")]) if args.get("goal") else None
    if "odom" not in poses:
        raise SystemExit(f"[CHECK] {run_dir}: no /odometry/filtered in telemetry.log, so no heading")
    at = lambda topic, t: poses[topic][np.argmin(np.abs(poses[topic][:, 0] - t))]
    rotation = float(args["map_rotation"])
    if args["heading"] == "walls" or args.get("correct_heading"):
        with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
            rotation = float(json.load(fh)["anchor_rotation_deg"])
    place = {}
    for topic in poses:
        _, x, y, h = at(topic, t_start)
        place[topic] = pb.PoseTransform.anchored((x, y), start, rotation + at("odom", t_start)[3] - h)
    spots = {"start": [], "end": []}
    for t, ranges in scans:
        when = "start" if t_start - SPAN_S <= t <= t_start else "end" if t >= scans[-1][0] - SPAN_S and t > t_start else None
        spot = by_walls(ranges, at("odom", t)[3], rotation, args["lidar_index0_deg"], pool) if when else None
        if spot is not None:
            spots[when].append((t, *spot))
    out = {}
    if spots["start"] and spots["end"]:
        zero = np.median([s for _, s, _ in spots["start"]], axis=0) - start
        true = [(t, s - zero) for t, s, _ in spots["end"]]
        out["walls"] = {"end": np.median([s for _, s in true], axis=0)}
    for topic, rows in poses.items():
        def spot(t):
            return np.array(place[topic].apply(*at(topic, t)[1:])[:2])
        steps = EgoWindow(0.5)
        for t, x, y, h in rows[rows[:, 0] >= t_start]:
            steps._jump(t, x, y, h)
            steps._update(t, x, y, h)
            steps._poses.append((t, x, y, h))
        out[topic] = {"end": spot(scans[-1][0]), "jump_m": steps.jump_max_m, "jumps": steps.jumps}
        if "walls" in out:
            out[topic]["end"] = np.median([spot(t) for t, _ in true], axis=0)
            out[topic]["error_m"] = float(np.hypot(*np.median([spot(t) - s for t, s in true], axis=0)))
    if "walls" in out:
        with open(os.path.join(run_dir, "decisions.jsonl"), encoding="utf-8") as fh:
            used = [r["sensor"]["pose"] + [r["telemetry"]["ts"]] for r in map(json.loads, fh) if r["type"] == "decision"]
        used = {log_parser._ts_to_seconds(ts.strip("[]")): (np.array([x, y]), h) for x, y, h, ts in used}
        pairs = [(used[t], s, h) for (t, s), (_, _, h) in zip(true, spots["end"]) if t in used]
        if pairs:
            out["bridge"] = {"end": np.median([p for (p, _), _, _ in pairs], axis=0),
                             "error_m": float(np.hypot(*np.median([p - s for (p, _), s, _ in pairs], axis=0))),
                             "heading_error_deg": float(np.median([pool_walls.wrap(own - h) for (_, own), _, h in pairs]))}
    for row in out.values():
        row["to_goal_m"] = None if goal is None else float(np.hypot(*(row["end"] - goal)))
    return out
```

</details>

## 9. The test scripts

Tests are kept apart from the programs that run on the water. All use free loopback ports, never the
field ports.

| Script | Content |
| --- | --- |
| `p3_stop_tests.py` | the bridge's automatic stops, frame by frame and with the whole program against a stand-in vessel; the speed estimate with queued pose lines; the reading of CONFIG |
| `field_script_tests.py` | the relay, the manoeuvre sender and the raw logger (link document, sections 6.9 and 7.7; manoeuvre document, section 8) |
| `calibration_tests.py` | the calibration report on a simulated vessel whose parameters are known (manoeuvre document, section 10) |

```bash
python p3_stop_tests.py
python field_script_tests.py
python calibration_tests.py
```

<a id="p3_stop_tests.frame_tests"></a>

### `frame_tests()`

Test the bridge's decision step on made-up telemetry.

**How it works**

The bridge and the deployed policy on synthetic telemetry. Each check names the item of
`FIELD_CODE_REVIEW_2026-12-23.md` it covers: a lost pose stops the run and a returned one does not restart
it; single stale frames do not stop it; the goal and the end of the path stop it; E still commands astern
after an automatic stop; the watchdog acts after 1.5 s and repeats its zeros.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_stop_tests.py#L432"><code>field_deployment/DYNAMIC/p3_stop_tests.py</code></a>, lines 432–514 (83 lines)</summary>

```python
def frame_tests():
    print("Frame by frame")
    c = Case("pose-lost")
    for k in range(10):
        c.frame(0.5 * k, 0.0, STEP * k)
    got = [c.frame(0.5 * k, 0.0, 0.0, fresh=False)[0] for k in range(10, 16)]
    check("A2 pose lost: two more commands, then zeros", ZERO not in got[:2] and set(got[2:]) == {ZERO}, got)
    check("A2 a returned pose does not restart the run", c.frame(8.0, 0.0, 16 * STEP) == [ZERO])

    c = Case("single-stale")
    for k in range(20):
        c.frame(0.5 * k, 0.0, STEP * k, fresh=k % 3 != 2)
    check("A2 single stale frames do not stop the run", c.h.stopped is None and ZERO not in c.sent, c.h.stopped)

    c = Case("goal")
    k = 0
    while c.h.stopped is None and k < 80:
        c.frame(0.5 * k, 0.0, STEP * k)
        k += 1
    y_goal = 2.0 + STEP * (k - 1)
    check("goal stop where it was before the change (y = 20.7-21.1)", c.h.goal_k == k - 1 and 20.7 < y_goal < 21.1, y_goal)
    text = "\n".join(live.status_lines(c.h, run_id="r", geometry="leg", safety="off", send=True,
                                       stats={"lines": 0, "backlog_frames": 0}, pose_sync=c.sync))
    check("A5 panel: goal banner, and the zero command as the one sent",
          "GOAL REACHED" in live.panel_banner(c.h, 0.0)[0] and "last sent " + ZERO in text and "NOT SENT" in text, text)
    c.h.request = "manual (E key)"
    r = c.frame(0.5 * k, 0.0, STEP * k)
    check("B1 E after the goal commands full astern", r and r[0].endswith(",-100.00"), r)
    r = c.frame(0.5 * (k + 1), 0.0, STEP * k)       # no way on: the latch holds
    r = c.frame(0.5 * (k + 2), 0.0, STEP * k)
    check("B1 stopped: zero propulsion", r and r[0].endswith(",0.00"), r)
    c.h.release = True
    for j in range(3, 12):
        r = c.frame(0.5 * (k + j), 0.0, STEP * k)
    check("B1 R after the goal returns to zeros, not to the policy", c.h.latch.state == "idle" and r == [ZERO], r)

    c = Case("wide")
    ys = []
    for k in range(65):
        if c.frame(0.5 * k, -1.9 * min(1.0, k / 20.0), STEP * k) == [ZERO]:
            ys.append(2.0 + STEP * k)
    check("A6 past the end 1.9 m wide: stopped at y = 22.0-22.4", ys and 22.0 < ys[0] < 22.4
          and c.h.stopped["kind"] == "path end" and c.h.goal_k is None, (ys[:1], c.h.stopped))

    c = Case("clock")
    for k in range(6):
        c.frame(0.5 * k, 0.0, STEP * k)
    n = len(c.sent)
    c.frame(3.0 - 30.0, 0.0, STEP * 6)              # the clock steps back 30 s: the frame is skipped
    with contextlib.redirect_stdout(io.StringIO()):
        c.dog.check(2.5 + 1.4, c.send)
        early = len(c.sent) - n
        for t in (4.1, 4.5, 4.9, 5.7):
            c.dog.check(t, c.send)
    check("A1 no decision for 1.5 s: zeros, repeated every 0.75 s", early == 0 and c.sent[n:] == [ZERO] * 3, c.sent[n:])

    c = Case("layer-stop", "--safety", "active")
    layer, decide = c.h.bridge.layer, c.h.bridge.layer.decide

    def commit(env, action):                        # the layer stops the vessel for good at decision 5
        if c.h.bridge.k >= 5 and layer.filter.estop_committed_decision is None:
            layer.filter.estop_committed_decision = 5
        return decide(env, action)

    layer.decide = commit
    said = []
    for k in range(9):
        c.frame(0.5 * k, 0.0, STEP * k)
        said.append((live.panel_banner(c.h, 0.0) or [""])[0])
    check("FR-08 a stop by the layer has its banner, from its own decision on",
          not any(said[:5]) and all("SAFETY LAYER STOP" in s for s in said[5:]) and c.sent[6].endswith(",-100.00"), (said, c.sent))
    try:
        Case("layer-stop")
        again = "accepted"
    except SystemExit as exc:
        again = str(exc)
    check("FR-23 a run identifier used before is refused in words", "give another --run-id" in again, again)

    c = Case("off", "--watchdog-s", "0", "--max-stale-frames", "0")
    for k in range(12):
        c.frame(0.5 * k, 0.0, STEP * k, fresh=k < 4)
    c.dog.check(1e6, c.send)
    check("both checks can be turned off", c.h.stopped is None and ZERO not in c.sent, c.h.stopped)
```

</details>

<a id="p3_stop_tests.config_tests"></a>

### `config_tests()`

A run started by hand: CONFIG, the command line over it, wrong values, and the run's name.

**How it works**

A start by hand is stopped once its options are settled, so nothing is opened. The tests write their own values into CONFIG (`PLAN`) and
do not depend on those in the file.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_stop_tests.py#L978"><code>field_deployment/DYNAMIC/p3_stop_tests.py</code></a>, lines 978–1087 (110 lines)</summary>

```python
def config_tests():
    print("CONFIG: a run started by hand needs the case only")

    class Known(Exception):
        """The options are settled; nothing is opened yet."""

    def port(*_):
        raise Known

    def started(*argv, by_hand=True, **config):
        """(options, terminal) of a start with these words and values in CONFIG; options None: refused."""
        old, real, say, line, seen = {k: getattr(live, k) for k in config}, live.bind_udp, live.say_settings, sys.argv, []
        vars(live).update(config)
        live.bind_udp, live.say_settings = port, lambda args, given: (seen.append(args), say(args, given))
        sys.argv, out = ["udp_live_p3.py", *argv], io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                live.main(by_hand)
        except Known:
            return seen[0], out.getvalue()
        except SystemExit as exc:
            return None, f"{out.getvalue()}{exc}"
        finally:
            vars(live).update(old, bind_udp=real, say_settings=say)
            sys.argv = line

    plan = dict(PLAN, OUT_DIR=tempfile.mkdtemp(prefix="p3_config_"))
    other = dict(plan, CASE="hard_4", POSE_SOURCE="map", HEADING="walls", CORRECT_HEADING=True, SAFETY="active", SEND=False, TARGET_HULL=False,
                 PILLAR_SIDE=0.3, STATIC_PILLAR_SIDE=0.5, SQUARE_SIDE=0, STOP_AT_GOAL=False, RECORD_VIDEO=False, RUDDER_SIGN=1, LOCAL_PORT=5004,
                 POSE_MAP="july", WATCHDOG_S=3, MAX_STALE_FRAMES=5, HULL_HOLD_S=1, ESTOP_MAX_BRAKE_S=4)
    table = live.config_table()
    check("the tests know every name of CONFIG", set(plan) == set(table), set(plan) ^ set(table))

    def runs(want, *argv, config=plan, **changed):
        args, said = started(*argv, **dict(config, **changed))
        got = {k: getattr(args, k) for k in want} if args else said
        return got == want, got

    first = dict(scenario="easy_1", pose_source="odom", server_ip="127.0.0.1", server_port=5052, heading="received", correct_heading=False,
                 safety="shadow", no_send=False, target_hull=True, pillar_side=0.4, static_pillar_side=0.4, square_side=1.0, stop_at_goal=True,
                 record_video=True, rudder_sign=-1, local_port=5003, pose_map="nov2026", run_id="easy_1-r1", start_now=False)
    check("no word: the case and every setting of CONFIG", *runs(first))
    check("one word: another case", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1"), "hard_3"))
    check("  the same by --scenario", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1"), "--scenario", "hard_3"))
    check("  and one setting changed", *runs(dict(first, scenario="hard_3", run_id="hard_3-r1", correct_heading=True), "hard_3", "--correct-heading"))
    changed = {option: (not other[k]) if k == "SEND" else other[k] for k, (option, _) in table.items() if k not in ("OUT_DIR", "RUN_PREFIX")}
    check("every other value of CONFIG arrives", *runs(dict(changed, scenario="hard_4", server_port=5051), config=other))
    words = ["easy_1", "--pose-source", "odom", "--heading", "received", "--no-correct-heading", "--safety", "shadow", "--send", "--target-hull",
             "--pillar-side", "0.4", "--static-pillar-side", "0.4", "--square-side", "1", "--stop-at-goal", "--record-video", "--rudder-sign", "-1",
             "--local-port", "5003", "--pose-map", "nov2026", "--watchdog-s", "1.5", "--max-stale-frames", "3", "--hull-hold-s", "2",
             "--estop-max-brake-s", "8"]
    check("the command line wins over every one of them", *runs(dict(first, watchdog_s=1.5, max_stale_frames=3, hull_hold_s=2.0, estop_max_brake_s=8.0),
                                                                *words, config=other))
    check("the off switches", *runs(dict(first, target_hull=False, stop_at_goal=False, record_video=False, no_send=True), "--no-target-hull",
                                    "--no-stop-at-goal", "--no-record-video", "--no-send"))
    check("  --shadow is --no-send still", *runs(dict(first, no_send=True), "--shadow"))
    check("  and --no-correct-heading", *runs(dict(first, correct_heading=False), "--no-correct-heading", CORRECT_HEADING=True))

    for what, argv, want in (("--start and --goal", ["--start", "5,2", "--goal", "5,22"], dict(start="5,2", run_id="open-r1")),
                             ("--layout", ["--layout", "L1"], dict(layout="L1", run_id="L1-r1")),
                             ("--case", ["--case", "P2-L1-HO-FIX-03"], dict(case="P2-L1-HO-FIX-03", run_id="P2-L1-HO-FIX-03-r1")),
                             ("--test-case", ["--test-case", "1"], dict(test_case=1, run_id="july-1-r1"))):
        check(f"{what} in place of the case, without the hull", *runs(dict(first, scenario=None, target_hull=False, **want), *argv))
    check("a test set case by name: without the hull", *runs(dict(first, scenario="P2-L1-HO-FIX-03", target_hull=False, run_id="P2-L1-HO-FIX-03-r1"),
                                                            "P2-L1-HO-FIX-03"))
    args, said = started("--layout", "L1", "--target-hull", **plan)
    check("  the hull asked for without a field case: refused as before", args is None and "needs a field case" in said, said)
    check("an own server in place of the pose source, and the port of before", *runs(
        dict(first, pose_source=None, server_ip="192.168.8.198", server_port=5050, local_port=5000), "--server-ip", "192.168.8.198"))
    check("  the same by --server-port", *runs(dict(first, pose_source=None, server_port=5051, local_port=5002), "--server-port", "5051", "--local-port", "5002"))
    check("--origin map: the map source and the received heading", *runs(dict(first, pose_source="map", server_port=5051, origin="map"), "--origin", "map",
                                                                       HEADING="walls", CORRECT_HEADING=True))

    bench = dict(pose_source=None, local_port=5000, server_port=5050, target_hull=False, stop_at_goal=False, run_id=None, scenario="hard_3", rudder_sign=-1)
    check("--start-now: without CONFIG", *runs(bench, "hard_3", "--start-now", config=other))
    before = vars(live.build_parser().parse_args([]))
    args, _ = started("hard_3", by_hand=False, **other)
    vars(live).update(other), (after := vars(live.build_parser().parse_args([]))), vars(live).update(CONFIG_AS_WRITTEN)
    check("the tests and replays do not see it: main() and build_parser()", before == after and {k: getattr(args, k) for k in bench} == bench, (before, after, args))

    names = list(live.config_table()["CASE"][1])
    check("the 15 field cases", names == [f"{level}_{n}" for level in ("easy", "medium", "hard") for n in range(1, 6)], names)
    for name, value, says in (("CASE", "easy1", "'hard_5'"), ("CASE", "easy_6", "'easy_5'"), ("POSE_SOURCE", "odometry", "'map', 'odom'"),
                              ("HEADING", "wall", "'received', 'walls'"), ("CORRECT_HEADING", "yes", "True, False"), ("SAFETY", "on", "'shadow', 'active', 'off'"),
                              ("SEND", 0, "True, False"), ("PILLAR_SIDE", 0, "above 0"), ("SQUARE_SIDE", -1, "0 or more"), ("WATCHDOG_S", "1.5", "0 or more"),
                              ("OUT_DIR", "", "folder"), ("RUN_PREFIX", "T1/", "without /"), ("RUDDER_SIGN", 0, "-1, 1"), ("LOCAL_PORT", 5003.0, "whole number"),
                              ("POSE_MAP", "nov", "'july', 'nov2026'"), ("MAX_STALE_FRAMES", 2.5, "whole number"), ("ESTOP_MAX_BRAKE_S", float("nan"), "above 0")):
        args, said = started(**dict(plan, **{name: value}))
        check(f"wrong in CONFIG: {name} = {value!r}", args is None and "CONFIG" in said and f"{name} = {value!r}" in said and says in said, said)
    for argv in (["easy1"], ["hard_6"], ["--scenario", "hard_6"], ["hard_3", "--scenario", "easy_1"], ["hard_3", "--layout", "L1"]):
        args, said = started(*argv, **plan)
        check(f"wrong on the command line: {' '.join(argv)}", args is None and ("hard_5" in said or "give one" in said), said)

    for name in ("easy_1-r1", "easy_1-r3", "easy_1-r7-not-started-101500", "T1-easy_1-r4", "easy_11-r9", "easy_1-r2-L"):
        os.makedirs(os.path.join(plan["OUT_DIR"], name))
    check("the run's number follows the highest in the folder", *runs(dict(run_id="easy_1-r4")))
    check("  with a prefix", *runs(dict(run_id="T1-easy_1-r5"), RUN_PREFIX="T1-"))
    check("  with the safety layer in control: -L", *runs(dict(run_id="easy_1-r4-L"), "--safety", "active"))
    check("  and --run-id as given", *runs(dict(run_id="my-run"), "--run-id", "my-run", RUN_PREFIX="T1-"))

    _, said = started("hard_3", "--safety", "active", "--ego-jump-m", "0.5", **plan)
    marked = [line.split("]", 1)[1][3:20].strip() for line in said.splitlines() if line.startswith("[P3] * ") and "also" not in line]
    check("all settings in the terminal, those of the command line marked", marked == ["case", "safety layer"] and "--ego-jump-m 0.5" in said
          and all(q in said for q in ("odom, relay 127.0.0.1:5052", "wall correction  off", "commands         sent", "hard_3-r1-L")), said)
    c = waiting_case("config-panel")
    args, _ = started("hard_3", "--no-send", "--correct-heading", **plan)
    c.h.settings, c.h.last = live.settings_lines(args), None
    panel = live.status_lines(c.h, run_id="r", geometry="g", safety="shadow", send=False, stats={"lines": 0, "backlog_frames": 0}, pose_sync=c.sync)
    check("  and on the panel until the start", panel[:2] == ["CASE hard_3 | x, y ODOM | heading WALLS, wall correction ON",
                                                                "safety SHADOW | hull ON | commands NOT SENT"], panel)
```

</details>

<a id="p3_stop_tests.queue_tests"></a>

### `queue_tests()`

Test the message about the decisions the shadow layer has left at the end of a run.

**How it works**

A stand-in for the shadow worker holds back some of its answers, so the end of the run has decisions left, once three and once none.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_stop_tests.py#L949"><code>field_deployment/DYNAMIC/p3_stop_tests.py</code></a>, lines 949–975 (27 lines)</summary>

```python
def queue_tests():
    """After Esc: the shadow layer finishes what it has not looked at, and the terminal says how much that is."""
    print("The shadow layer's queue at the end of a run")
    for left in (3, 0):
        sink = live.WorkerShadow.__new__(live.WorkerShadow)
        sink.inbox, sink.outbox, sink.last, sink.done, sink.mismatches, sink.waiting = queue.Queue(), queue.Queue(), {}, None, 0, 0
        late = [{"type": "shadow"}] * left + [{"type": "done", "decisions": 5}]

        def alive():
            while late:
                sink.outbox.put(late.pop(0))
            return True

        sink.process = SimpleNamespace(is_alive=alive, join=lambda timeout: None)
        item, pb.shadow_item, said = pb.shadow_item, lambda decision: decision, io.StringIO()
        try:
            for k in range(5):
                sink(k)
        finally:
            pb.shadow_item = item
        for _ in range(5 - left):
            sink.outbox.put({"type": "shadow"})
        with contextlib.redirect_stdout(said):
            totals = sink.close()
        check(f"{left} of 5 decisions left: " + ("said once, then waited for" if left else "nothing is said"),
              said.getvalue().count("still has 3 decisions") == int(left > 0) and bool(said.getvalue()) == bool(left) and sink.waiting == 0
              and totals["decisions"] == 5, (said.getvalue(), sink.waiting, totals))
```

</details>

<a id="p3_stop_tests.live_tests"></a>

### `live_tests()`

Test the live program with a stand-in vessel.

**How it works**

The live program itself (`udp_live_p3.main`), sending to a stand-in vessel: a LiDAR lost for some seconds,
a network drop, an end by signal, and a port already in use.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/p3_stop_tests.py#L1319"><code>field_deployment/DYNAMIC/p3_stop_tests.py</code></a>, lines 1319–1423 (105 lines)</summary>

```python
def live_tests():
    print("The live program against a stand-in vessel")
    # LiDAR lost from 2 to 6 s while pose and IMU lines go on, then back
    got, summary, failed = live_run("lidar-lost", lambda t: {"lidar"} if 2.0 < t < 6.0 else set(), 9)
    zeros = [t for t, m in got if m == ZERO]
    later = [m for t, m in got if t > 4.2]
    check("A1 LiDAR lost at 2 s: first zero command by 3.8 s", not failed and zeros and 2.0 < zeros[0] < 3.8, (failed, got))
    check("A1 zeros go on during the gap, and after the LiDAR returns", len(later) > 5 and set(later) == {ZERO}, later)
    check("A1 recorded in summary.json", (summary.get("auto_stop") or {}).get("kind") == "telemetry lost", summary)
    # The network to the vessel is down from 1.5 to 3 s
    got, summary, failed = live_run("network-drop", lambda t: set(), 10, down=lambda t: 1.5 < t < 3.0)
    check("A4 a network drop does not end the bridge; commands resume", not failed and summary.get("send_errors", 0) >= 2
          and any(t > 3.0 and m != ZERO for t, m in got) and summary.get("exit_zero_sent") == 3, (failed, summary.get("send_errors")))
    got, summary, failed = live_run("closed", lambda t: set(), 60, kill_at=2.0)
    check("B6 ended by a signal: three zero commands, and the summary is written", not failed and len(got) < 20
          and [m for _, m in got[-3:]] == [ZERO] * 3 and summary.get("exit_zero_sent") == 3, (failed, got[-4:]))
    for source in ("map", "odom"):
        got, summary, failed = live_run("source-" + source, lambda t: set(), 3, source=source)
        check(f"--pose-source {source} reads that relay, and the summary names it", not failed and len(got) >= 3
              and summary.get("pose_source") == source, (failed, len(got), summary.get("pose_source")))
    header = {"pose_source": "map", "pose_topic": "/map_odom", "stamp": "receive"}
    got, summary, failed = live_run("two-relays", lambda t: set(), 8, source="map", relay=header, other=True)
    check("FR-01 a second relay on the same port changes nothing", not failed and summary.get("datagrams_ignored", 0) > 10
          and summary.get("pose_jumps") == 0 and summary["line_kinds"]["lidar"] <= 10, (failed, summary))
    with open(os.path.join(OUT, "two-relays", "decisions.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    check("FR-20 the relay's description is in the header and the summary", summary.get("relay") == header == rows[0].get("relay"),
          (summary.get("relay"), rows[0].get("relay")))
    check("FR-10 the time since the scan's stamp is logged", all("stamp_to_sent" in r["seconds"] for r in rows if r["type"] == "decision"))
    got, summary, failed = live_run("own-relay-silent", lambda t: {"pose", "lidar", "imu"} if t > 2.0 else set(), 9,
                                    relay=header, other=True, extra=("--idle-exit-s", "5"))
    zeros = [t for t, m in got if m == ZERO]
    check("FR-01 own relay silent while the other streams: first zero command by 3.8 s",
          not failed and zeros and 2.0 < zeros[0] < 3.8, (failed, got))
    got, summary, failed = live_run("wrong-relay", lambda t: set(), 8, source="odom", relay=header)
    check("FR-20 a relay with the other pose source ends the run", "not the odom pose source" in failed
          and all(m == ZERO for _, m in got), (failed, got))
    got, summary, failed = live_run("key-live", lambda t: set(), 0, keys=(
        (0.5, "K_SPACE"), (4.5, "K_SPACE"), (6.5, "K_SPACE"), (8.5, "K_SPACE"), (10.6, "K_ESCAPE")))
    phases = [[m for t, m in got if a < t < b] for a, b in ((0, 4.45), (5.1, 6.45), (6.7, 8.45), (9.1, 10.55))]        # a key acts within 0.15 s
    check("SPACE in the window: zeros, policy, zeros, policy, and Esc ends it", not failed and all(len(p) >= 2 for p in phases)
          and set(phases[0]) == set(phases[2]) == {ZERO} and ZERO not in phases[1] + phases[3]
          and [m for _, m in got[-3:]] == [ZERO] * 3, (failed, got))
    check("the start, the pause and its length are in the summary", summary.get("paused") is True and summary.get("start_press")
          and abs(summary["pauses"][0]["seconds"] - 2.0) < 0.3, {k: summary.get(k) for k in ("paused", "pauses", "start_press")})
    pause = [t for t, m in got if m == ZERO and 6.4 < t][:1]
    check("the zero command follows the pause key within 0.2 s", pause and pause[0] < 6.7, pause)
    got, summary, failed = live_run("key-esc", lambda t: set(), 0, keys=((1.0, "K_ESCAPE"),))
    check("Esc before the start: zeros only, and the run identifier stays free", not failed and {m for _, m in got} == {ZERO}
          and not os.path.exists(os.path.join(OUT, "key-esc")) and any(d.startswith("key-esc-not-started") for d in os.listdir(OUT)),
          (failed, got, os.listdir(OUT)))
    if not STREAMING[0]:
        got, summary, failed = live_run("by-hand", lambda t: set(), 0, source="odom", relay=dict(header, pose_source="odom"), keys=((4.5, "K_SPACE"), (8.0, "K_ESCAPE")), by_hand=True)
        said = summary.get("settings") or {}
        check("started by hand: zeros, SPACE, the policy, and the settings in the summary", not failed and {m for _, m in got[:2]} == {ZERO}
              and any(m != ZERO for _, m in got) and said.get("stop_at_goal") is True and said.get("target_hull") is False
              and {"start", "goal", "safety", "pose_source"} <= set(summary["from_command_line"]) and "stop_at_goal" not in summary["from_command_line"],
              (failed, got, summary))
    got, summary, failed = live_run("layer-active", lambda t: set(), 4, extra=("--safety", "active"))
    layer = summary.get("active_layer") or {}
    check("--safety active: the layer decides on every command", not failed and len(got) >= 4
          and layer.get("decisions") == summary.get("decisions") and summary.get("shadow") is None, (failed, len(got), layer))
    for what, options in (("--server-port", ["--pose-source", "map", "--server-port", "5050"]),
                          ("--server-ip", ["--pose-source", "map", "--server-ip", "192.168.8.198"]),
                          ("--headless without --start-now", None),
                          ("--origin map with the heading from the walls", ["--heading", "walls", "--origin", "map"]),
                          ("odom with --origin map", ["--pose-source", "odom", "--origin", "map", "--heading", "received"])):
        rest = [q for q in LEG if options or q != "--start-now"]
        argv, sys.argv = sys.argv, ["udp_live_p3.py", *rest, *(options or [])]
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                live.main()
            code = None
        except SystemExit as exc:
            code = exc.code
        sys.argv = argv
        check(f"refused: {what}" + (" with --pose-source" if what.startswith("--server") else ""), code == 2, code)

    class Again:                            # every zero is followed by another Ctrl+C and `kill`
        sent = 0

        def sendto(self, data, server):
            self.sent += 1
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)

    again = Again()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            n = live.send_zero_on_exit(again, ("127.0.0.1", 9), enabled=True)
    except KeyboardInterrupt:
        n = "interrupted"
    check("B6 further signals during the zero commands: all three go out", n == 3 and again.sent == 3, (n, again.sent))
    holder = live.bind_udp("127.0.0.1", 0)
    t0, argv, sys.argv = time.monotonic(), sys.argv, ["udp_live_p3.py", "--bind-ip", "127.0.0.1", "--no-send",
                                                      "--local-port", str(holder.getsockname()[1])] + LEG
    try:
        live.main()
        refused = "no error"
    except SystemExit as exc:
        refused = str(exc)
    sys.argv = argv
    holder.close()
    check("B5 a port in use is refused before the start-up", "another program" in refused and time.monotonic() - t0 < 2.0,
          refused)
```

</details>

---

## 10. Reading the results

| Folder | Written by | Key files |
| --- | --- | --- |
| `p3_bench/parity/<tag>/` | `p3_parity_replay.py` | `summary.json` (runs, passed, traces), `cases.csv`, `timing.csv` |
| `p3_bench/shadow_replay/<tag>/` | `p3_shadow_replay.py` | `summary.json` (parts A and B, `passed`), `timing.csv`, `inproc/` and `udp/` run folders |
| `p3_bench/timing/<tag>/` | `p3_timing.py` | `summary.json`, `timing.csv`, `decisions.csv` |
| `p3_bench/relay_check/` | `ros2_relay_check.py` | `summary.json`, `live_logger_summary.json` |
| `p3_bench/ego_estimate_check/` | `ego_estimate_check.py` | `summary.json`, `ego_estimates.png` |
| `p3_bench/closed_loop/` | `p3_closed_loop.py` | `<tag>.json`, one row per run |
| `p3_bench/disturbance/` | `p3_disturbance_study.py` | `<tag>.json`, one row per run |

Percentiles: p50 is the median, and p99 is the value 99 % of the decisions stay below. The p99 is
the figure checked against the 0.5 s decision interval.

---

## Index

Every class and function explained above, by file.

**`field_deployment/DYNAMIC/p3_parity_replay.py`**

| Name | Purpose |
| --- | --- |
| [`restart_track_ids()`](#p3_parity_replay.restart_track_ids) | Start the track numbers at 1 again, so that two runs can be compared. |
| [`comparable()`](#p3_parity_replay.comparable) | A decision's diagnostics as JSON, run times and the bulky keys left out. |
| [`first_difference()`](#p3_parity_replay.first_difference) | Where two nested values first differ. |
| [`sensor_from_env()`](#p3_parity_replay.sensor_from_env) | The sensor stream as the environment perceived it: what the bridge receives. |
| [`simulate()`](#p3_parity_replay.simulate) | Run one episode in the simulator and keep what the bridge would receive. |
| [`replay()`](#p3_parity_replay.replay) | The bridge on the simulator's sensor stream. |
| [`replay_worker_path()`](#p3_parity_replay.replay_worker_path) | The shadow worker's code path, fed the bridge's own decision inputs. |
| [`compare_decision()`](#p3_parity_replay.compare_decision) | Compare two decisions of the safety layer. |
| [`compare()`](#p3_parity_replay.compare) | Compare the simulator and the bridge, decision by decision. |
| [`recorded_trace()`](#p3_parity_replay.recorded_trace) | The recorded simulation of a case, or None. |
| [`compare_trace()`](#p3_parity_replay.compare_trace) | Compare a simulation with its recorded trace. |
| [`telemetry_lines()`](#p3_parity_replay.telemetry_lines) | One cycle as the vessel sends it: the pose line, then the LiDAR line. |
| [`decode()`](#p3_parity_replay.decode) | Send the sensor data through the text format and read it back. |
| [`telemetry_check()`](#p3_parity_replay.telemetry_check) | Measure the error the text format adds. |
| [`main()`](#p3_parity_replay.main) | Compare the simulator and the bridge on the chosen episodes, and write the result. |

**`field_deployment/DYNAMIC/p3_shadow_replay.py`**

| Name | Purpose |
| --- | --- |
| [`recorded_args()`](#p3_shadow_replay.recorded_args) | The options of the bridge run that wrote this telemetry.log. |
| [`class RunnerShadow`](#p3_shadow_replay.RunnerShadow) | The worker's code path (`ShadowRunner`, its own environment) in this process. |
| [`replay_inproc()`](#p3_shadow_replay.replay_inproc) | Part A: play a July log through the bridge in this process. |
| [`read_jsonl()`](#p3_shadow_replay.read_jsonl) | Read a file with one JSON object per line. |
| [`check_run()`](#p3_shadow_replay.check_run) | Check the logs of one run. |
| [`replay_udp()`](#p3_shadow_replay.replay_udp) | Part B: play a July log through the live program over UDP. |
| [`same_decisions()`](#p3_shadow_replay.same_decisions) | Part A's and part B's decisions and shadow decisions, decision by decision. |
| [`strip_seconds()`](#p3_shadow_replay.strip_seconds) | A copy without the run times, which differ every time. |
| [`offline_from_log()`](#p3_shadow_replay.offline_from_log) | A fresh shadow layer fed only `decisions.jsonl` must reproduce `shadow.jsonl`. |
| [`percentiles()`](#p3_shadow_replay.percentiles) | Median, high percentiles and maximum of run times [ms]. |
| [`timing()`](#p3_shadow_replay.timing) | Run time of every part of a decision. |
| [`main()`](#p3_shadow_replay.main) | Play the July logs through the bridge (parts A and B), and write the checks. |

**`field_deployment/DYNAMIC/p3_timing.py`**

| Name | Purpose |
| --- | --- |
| [`select_cases()`](#p3_timing.select_cases) | Choose episodes evenly over the test set. |
| [`timed_pass()`](#p3_timing.timed_pass) | Run the bridge on recorded sensor data and time every part. |
| [`worker_lag()`](#p3_timing.worker_lag) | Frame-to-decision time of a worker serving one decision per `interval` (Lindley). |
| [`percentile_row()`](#p3_timing.percentile_row) | Median, high percentiles and maximum of run times [ms]. |
| [`main()`](#p3_timing.main) | Time the bridge on episodes from the test set, and write the percentiles. |

**`field_deployment/DYNAMIC/ros2_relay_check.py`**

| Name | Purpose |
| --- | --- |
| [`match_text()`](#ros2_relay_check.match_text) | Vessel lines in the relay's span with an identical relay line within the window. |
| [`compare_imu()`](#ros2_relay_check.compare_imu) | Compare the two IMU records, axis by axis. |
| [`main()`](#ros2_relay_check.main) | Compare the relay's log with the vessel's own log, and write the result. |

**`field_deployment/DYNAMIC/ego_estimate_check.py`**

| Name | Purpose |
| --- | --- |
| [`unwrap_deg()`](#ego_estimate_check.unwrap_deg) | Remove the jumps of 360° from a series of angles. |
| [`body()`](#ego_estimate_check.body) | Velocity on the map to surge and sway. |
| [`reference()`](#ego_estimate_check.reference) | Centred differences of full-precision poses over +-half s (linear interpolation). |
| [`pose_window()`](#ego_estimate_check.pose_window) | Newest pose at or before T against the one whose age is nearest `window` (EgoWindow). |
| [`gyro_mean()`](#ego_estimate_check.gyro_mean) | Mean of the GYRO z samples in (T - span, T], minus the bias; span 0: the last sample. |
| [`stats()`](#ego_estimate_check.stats) | Mean, spread and percentiles of an error. |
| [`best_delay()`](#ego_estimate_check.best_delay) | Delay d (s) minimising rms(est(T) - ref(T - d)): > 0 means the estimate is late. |
| [`figure()`](#ego_estimate_check.figure) | Plot the estimates against the reference. |

**`field_deployment/DYNAMIC/p3_closed_loop.py`**

| Name | Purpose |
| --- | --- |
| [`class Vessel`](#p3_closed_loop.Vessel) | The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step. |
| [`run()`](#p3_closed_loop.run) | Steer a simulated vessel through one case, in simulated time. |
| [`run_live()`](#p3_closed_loop.run_live) | `udp_live_p3.py` as its own program, steering the simulated vessel in real time. |

**`field_deployment/DYNAMIC/p3_disturbance_study.py`**

| Name | Purpose |
| --- | --- |
| [`run()`](#p3_disturbance_study.run) | The same run with one disturbance added. |

**`field_deployment/DYNAMIC/position_check.py`**

| Name | Purpose |
| --- | --- |
| [`read()`](#position_check.read) | (config, time of SPACE, {topic: rows of t, x, y, heading}, [(t, ranges)]) of a run's telemetry.log. |
| [`by_walls()`](#position_check.by_walls) | (base_link in the pool, m from its left and near walls; heading in the pool), or None where a direction has no wall. |
| [`check()`](#position_check.check) | {topic, "walls" or "bridge": end, to_goal_m, error_m, heading_error_deg, jump_m, jumps} of one run. |

**`field_deployment/DYNAMIC/p3_stop_tests.py`**

| Name | Purpose |
| --- | --- |
| [`frame_tests()`](#p3_stop_tests.frame_tests) | Test the bridge's decision step on made-up telemetry. |
| [`config_tests()`](#p3_stop_tests.config_tests) | A run started by hand: CONFIG, the command line over it, wrong values, and the run's name. |
| [`queue_tests()`](#p3_stop_tests.queue_tests) | Test the message about the decisions the shadow layer has left at the end of a run. |
| [`live_tests()`](#p3_stop_tests.live_tests) | Test the live program with a stand-in vessel. |
