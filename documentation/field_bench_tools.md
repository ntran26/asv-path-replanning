<!-- Built by documentation/tools/build_code_docs.py from templates/field_bench_tools.md; edit the template, not this file. -->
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

The bridge itself is described in `field_trials_bridge.md`, and the relay in
`field_trials_link.md`.

## Contents

1. `p3_parity_replay.py`: the bridge against the simulator
2. `p3_shadow_replay.py`: the bridge on the July logs
3. `p3_timing.py`: run time per decision
4. `ros2_relay_check.py`: relay log against the vessel's log
5. `ego_estimate_check.py`: own-motion estimates
6. Reading the results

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

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 42-80</sub>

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

- `p3_bridge` comes first (simulator modules ahead of the field folder's).
- `estop_protocol` is the simulator-side stop protocol of the reported E1 runs, loaded from the
  safety diagnostics folder.
- `DEFAULT_CASES` are 16 episodes chosen for coverage: stops, target contacts, interventions, every
  encounter class, the basin layouts L1 to L3, a channel, a null encounter and a leg without a
  target.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 83-84</sub>

```python
def restart_track_ids() -> None:
    tracking._next_track_id = itertools.count(1)
```

Track identifiers come from one counter shared by the whole program. It is restarted before every
pass, so the simulator pass and the bridge pass number their tracks the same way, as two separate
programs would.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 87-95</sub>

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

Prepares a decision's diagnostics for comparison: converted to JSON form, with run times (any key
ending in `seconds`) and the bulky keys removed.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 98-103</sub>

```python
# Tolerance for float diagnostics when a run is compared with the recorded E1 traces only. The
# traces were recorded on Windows; on Linux the maths library rounds the last digits of a few
# filter clearances differently (B-8, 2026-11-25: 15th-17th significant digit). Everything that
# reaches a command (observation, action, command, changed and brake) is still compared exactly,
# and the bridge-against-simulator comparison on one machine stays exact (tol = 0).
TRACE_FLOAT_TOL = 1e-9
```

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 106-127</sub>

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

Walks two nested structures in parallel and returns a description of the first difference found,
with its path (for example `.details.plan[3]`), or `None` if they are equal. With a tolerance,
floats may differ by at most `tol` relative to their size. The tolerance is used only against the
recorded traces: those were recorded on Windows, where the maths library rounds the last digits
(15th to 17th significant digit) of a few clearances differently. Everything that reaches a
command is always compared exactly.

### 1.3 The simulator reference pass

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 133-137</sub>

```python
def sensor_from_env(env: ASVLidarEnv) -> pb.SensorFrame:
    """The sensor stream as the environment perceived it: what the bridge receives."""
    return pb.SensorFrame(t=float(env.elapsed_time), ranges=np.asarray(env.raw_ranges, dtype=np.float64).copy(),
                          pose=tuple(env.estimated_pose()), ego=tuple(env._measured_ego()),
                          pose_stale=bool(env.pose_stale), missed_cycles=0)
```

The sensor frame as the environment perceived it, which is exactly what the bridge would receive
on the water.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 140-186</sub>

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

### 1.4 The bridge pass

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 192-206</sub>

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

The bridge receives each recorded sensor frame and nothing else of the simulator run. In shadow
mode an inline shadow layer decides after each command.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 209-219</sub>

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

The shadow worker's code path, fed the bridge's own decision inputs.

### 1.5 Comparisons

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 222-231</sub>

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

Two layer decisions are equal when these all match: the reason, the mode, whether the action was
changed, the brake, and the stop commitment; the command (in shadow mode); the plan (with
not-a-number values counted equal); and all diagnostics.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 234-263</sub>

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

For each decision: observation, action, command (rudder, rpm, executed action), layer, and, in
shadow mode, the worker's decision and observation. Each check counts mismatches and keeps the
first one with its decision index. The run passes only with no mismatch of any kind and equal
lengths.

### 1.6 The recorded traces

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 269-277</sub>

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

Finds the recorded E1 run of the case: each attempt's identity file names its case and mode, and
the matching compressed trace is read.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 280-301</sub>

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

Compares the simulator pass with the trace, decision by decision: the observation, the policy
action, the rudder and rpm commands, changed and brake, and the filter diagnostics (within the
float tolerance).

### 1.7 The telemetry check

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 313-323</sub>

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

The inverse of the decoder: one cycle written as the vessel sends it.

- The pose line holds (−y, x, −heading). The decoder's July layout gives back x = B, y = −A,
  heading = −C.
- The scan is in decimetres, counter-clockwise, with 0 for no return.
- The LiDAR line is stamped 3 ms after the pose line.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 326-341</sub>

```python
def decode(rows: List[Dict], *, decimals: int, truth_pose: bool, pose_point: str = "origin") -> List[pb.SensorFrame]:
    """`pose_point="sensor"` sends the LiDAR's pose (the true one) and decodes it as such."""
    from ship import LIDAR_OFFSET_M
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

Encodes every recorded frame and decodes it with `log_parser` and `frame_to_sensor`, at a chosen
number of decimals. `truth_pose` sends the true pose instead of the estimate. `pose_point="sensor"`
sends the LiDAR's position (0.86 m forward) and decodes it as such. The decoder's top-speed
messages are silenced.

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 344-382</sub>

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

Three measurements:

1. **Full precision** (6 decimals, true pose). It checks the largest range, position and heading
   errors. For the ego motion, each decoded component is fitted against the simulator's true one.
   A slope near +1 confirms the sign and axis of u, v and r.
2. **Sensor pose point.** The position and sway recovered from a LiDAR-point pose.
3. **Field resolution** (1 decimal, the estimated pose). The decoded frames drive a `LiveEnv` on
   the simulator's executed actions, and the largest and mean observation differences are reported
   per observation key. This measures how far 0.1 m rounding moves the observation.

### 1.8 Main

<sub>`field_deployment/DYNAMIC/p3_parity_replay.py`, lines 395-470</sub>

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
taken as moving). These are counted.

```bash
python p3_shadow_replay.py
python p3_shadow_replay.py --udp-logs 2026-07-03/1.log --skip-inproc
python p3_shadow_replay.py --logs "data/test_*.log" --udp-logs data/test_3.log --test-case 0
```

### 2.2 Helpers

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 32-90</sub>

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


def run_id_for(path: str) -> str:
    rel = os.path.relpath(path, pb.HERE).replace(os.sep, "/")
    prefix = "july-" if rel.startswith("2026-07") else "log-"
    return prefix + rel.replace("/", "-").replace(".log", "")


def args_for(path: str, out_dir: str, extra: List[str] = ()) -> argparse.Namespace:
    return bridge_cli.build_parser().parse_args(
        ["--test-case", str(log_test_case(path)), "--run-id", run_id_for(path), "--out-dir", out_dir,
         "--pose-map", POSE_MAP, "--safety", "shadow", "--no-send", "--headless", *extra])
```

- `udp_live_p3` is imported first, which imports `p3_bridge` first in turn.
- `line_time` reads a stamp as `fake_vessel_replay` does; unstamped lines are not sent.
- `log_test_case` takes the July case number from the log's `#CONFIG` line (written by the July
  bridge), or from `--test-case` for logs without one.
- `run_id_for` names a run after its log, for example `july-2026-07-03-1`.
- `args_for` builds the live bridge's options for a replay: the case, the run, the logs' pose
  layout (`--pose-map`, `july` by default here, for the July and February logs; `nov2026` for the
  vessel's logs since November 2026), shadow mode, no-send, headless.

### 2.3 Part A

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 96-118</sub>

```python
def replay_inproc(path: str, out_dir: str) -> Dict:
    args = args_for(path, out_dir)
    handler, run_dir, geometry = bridge_cli.setup(args, shadow_kind="runner")
    decoder = BluefinStreamDecoder(lidar_out_beams=cfg.LIDAR_BEAMS, pose_map=args.pose_map)
    sync = bridge_cli.PoseSync(decoder, enabled=True, wait_s=args.pose_wait_s)
    stats = {"lines": 0, "backlog_frames": 0, "backlog_max": 0}
    t0 = None
    with open(path, errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            t = line_time(line)
            if t is None or not line.strip():
                continue
            t0 = t if t0 is None else t0
            now = t - t0
            stats["lines"] += 1
            frame = handler.take(line, now, sync)
            if frame is not None:
                handler.handle(frame, fresh=sync.last_fresh, pose_age_s=sync.last_pose_age_s,
                               pose_wait_s=sync.last_wait_s, t_release=time.perf_counter(),
                               send=lambda message: False)
    summary = bridge_cli.finish(handler, run_dir, args=args, geometry=geometry, stats=stats, pose_sync=sync)
    return check_run(run_dir, summary)
```

The live bridge's set-up, with the shadow sink in the worker's code path (`runner`). Each stamped
line is fed through `handler.take` with its log time as "now", so the pose sync waits on the log's
clock. Each released frame is handled with a `send` that sends nothing.

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 121-123</sub>

```python
def read_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
```

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 126-161</sub>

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
            "phantom": {"decisions_with_dynamic_track": dynamic, "decisions_with_context": with_context,
                        "decisions_engaged": engaged, "decisions_target_branch_nonzero": target_branch},
            "would_change": sum(bool(r["safety"]["changed"]) for r in shadows),
            "first_would_change": next((r["k"] for r in shadows if r["safety"]["changed"]), None),
            "would_stop_at": next((r["k"] for r in shadows if r["safety"]["committed"] is not None), None),
            "why_counts": whys, "pose_stale": summary["pose_sync"]["stale"],
            "backlog_frames": summary.get("backlog_frames"), "passed": not problems, "problems": problems}
```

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

### 2.4 Part B

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 167-193</sub>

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
                                 "--safety", "shadow", "--no-send", "--headless", "--idle-exit-s", str(idle_exit_s)],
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

1. The stand-in vessel is started on the bench port with the log, and the bridge runs as a separate
   program (headless, no-send, shadow, stopping after 5 s without data).
2. Both programs' console output goes to one file.
3. The run is checked as in part A, and a non-zero exit code of the bridge is a failure.

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 196-214</sub>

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

Part A's and part B's runs are compared decision by decision: observation, action, command text
and sensor input, and the shadow decisions without their run times.

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 217-222</sub>

```python
def strip_seconds(value):
    if isinstance(value, dict):
        return {k: strip_seconds(v) for k, v in value.items() if not str(k).endswith("seconds")}
    if isinstance(value, list):
        return [strip_seconds(v) for v in value]
    return value
```

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 225-248</sub>

```python
def offline_from_log(run_dir: str, built) -> Dict:
    """A fresh shadow layer fed only `decisions.jsonl` must reproduce `shadow.jsonl`."""
    decisions = [r for r in read_jsonl(os.path.join(run_dir, "decisions.jsonl")) if r["type"] == "decision"]
    shadows = {r["k"]: r for r in read_jsonl(os.path.join(run_dir, "shadow.jsonl")) if r["type"] == "shadow"}
    runner = pb.ShadowRunner(built)
    first, compared = None, 0
    for r in decisions:
        s = r["sensor"]
        sensor = pb.SensorFrame(t=r["t_frame"], ranges=np.asarray(s["ranges"], dtype=np.float64),
                                pose=tuple(s["pose"]), ego=tuple(s["ego"]), pose_stale=bool(s["pose_stale"]),
                                missed_cycles=int(s["missed_cycles"]))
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

**Replayability.** A fresh shadow runner is fed only what `decisions.jsonl` records: sensor
frames, executed actions, actions and commands. It must reproduce `shadow.jsonl` exactly, run
times aside. This proves that the decision log holds everything needed to re-run the safety layer
after a field session.

### 2.5 Timing and main

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 251-257</sub>

```python
def percentiles(name: str, values) -> Dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return {"component": name, "n": 0}
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"component": name, "n": int(len(v)), "p50_ms": 1e3 * p50, "p95_ms": 1e3 * p95, "p99_ms": 1e3 * p99,
            "max_ms": 1e3 * float(v.max())}
```

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 260-275</sub>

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

<sub>`field_deployment/DYNAMIC/p3_shadow_replay.py`, lines 278-337</sub>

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
    args = ap.parse_args()
    global FALLBACK_TEST_CASE, POSE_MAP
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
                  f"phantom={row['phantom']}"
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

Runs part A on every log matched by `--logs`, then part B on each `--udp-logs` file, with its
comparisons with part A and the offline replay. It writes `summary.json` and `timing.csv` and
prints PASSED or FAILED. The bench ports 15050 and 15000 are used by default.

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

<sub>`field_deployment/DYNAMIC/p3_timing.py`, lines 50-61</sub>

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

A stratified pick: for each cell of test set v4 (a combination of encounter type, layout and
speed), `per_cell` episodes evenly spaced in the sorted list.

<sub>`field_deployment/DYNAMIC/p3_timing.py`, lines 64-78</sub>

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

The bridge on a simulated episode's sensor stream, with the shadow layer inline, recording each
part's time, the layer's reason, and the numbers of tracks and encounter contexts.

<sub>`field_deployment/DYNAMIC/p3_timing.py`, lines 81-88</sub>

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

How far behind a worker would run, by **Lindley's recursion** for a single-server queue. Each
decision brings work s_k (the worker's own perception plus the layer), and a new decision arrives
every T = 0.5 s. The waiting work before decision k is

$$W_{k+1} = \max(0,\; W_k + s_k - T),$$

and decision k's lag from its frame is $W_k + s_k$. A long decision delays the next ones until the
queue drains.

<sub>`field_deployment/DYNAMIC/p3_timing.py`, lines 91-96</sub>

```python
def percentile_row(name: str, values) -> Dict:
    v = np.asarray(list(values), dtype=float)
    p50, p95, p99 = np.percentile(v, [50, 95, 99])
    return {"component": name, "n": int(len(v)), "p50_ms": 1e3 * p50, "p95_ms": 1e3 * p95, "p99_ms": 1e3 * p99,
            "max_ms": 1e3 * float(v.max()), "mean_ms": 1e3 * float(v.mean()),
            "share_over_500ms": float(np.mean(v > 0.5))}
```

<sub>`field_deployment/DYNAMIC/p3_timing.py`, lines 99-150</sub>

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
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in t.items()})
    return 0
```

For each episode, the simulator pass is followed by the timed pass. The first decision of each
episode (which loads the map) is kept apart. It reports:

- the percentiles of every component;
- the worker lag;
- the first-decision times;
- the layer's time on decisions with an encounter context.

The machine and thread settings are recorded with the results.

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

<sub>`field_deployment/DYNAMIC/ros2_relay_check.py`, lines 22-53</sub>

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

`read` sorts a log's stamped lines by kind: a bracketed body is LiDAR, three signed numbers are a
pose, and labelled lines are IMU or servo values. Midnight is handled as in the other tools, and
each list is sorted by time.

<sub>`field_deployment/DYNAMIC/ros2_relay_check.py`, lines 56-88</sub>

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

1. The relay lines are indexed by their text. Each text maps to the sorted list of its times.
2. For each vessel line inside the relay's span, the relay times of the same text are searched by
   **bisection** (`bisect_left` finds where t − window would go in the sorted list), and the
   nearest within the window is taken.
3. It reports the share of vessel lines matched, the stamp offsets of the matches (median, 5th and
   95th percentiles), and the times of the first misses.

<sub>`field_deployment/DYNAMIC/ros2_relay_check.py`, lines 91-108</sub>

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

For each vessel IMU sample in the span, the relay sample at or after it (`searchsorted`) is
paired with it. Per axis:

- the correlation coefficient;
- the slope of a straight-line fit of vessel on relay (1 means the same scale);
- the root-mean-square difference.

<sub>`field_deployment/DYNAMIC/ros2_relay_check.py`, lines 111-146</sub>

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
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(summary, open(args.out, "w"), indent=1)
        print("written", args.out)
```

Prints the identical-line shares and the IMU correlations, and counts the vessel's servo lines,
which have no ROS source. On the recording of 2026-11-26: poses 99.99 % identical, LiDAR 99.92 %,
yaw-rate correlation 0.985 with slope 1.02.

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
python3 ros2_relay.py --bag ~/rosbag2_2026_11_26-11_08_31 --log full.log --pose-decimals 4 --imu-hz 0 --stamp header
python ego_estimate_check.py full.log --out p3_bench/ego_estimate_check
```

The log is in the relay's vessel layout: A, B = map x, y and C = yaw, counter-clockwise.

### 5.2 Code

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 35-59</sub>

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

`read` collects the pose lines (time, x, y, yaw) and the gyro's z values (yaw rate) as arrays sorted
by time.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 62-63</sub>

```python
def unwrap_deg(a):
    return np.degrees(np.unwrap(np.radians(a)))
```

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 66-68</sub>

```python
def body(vx, vy, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return vx * c + vy * s, -vx * s + vy * c                 # u forward, v to port
```

- `unwrap_deg` removes 360° jumps from a heading series (numpy's `unwrap` works in radians).
- `body` projects a map-frame velocity onto the vessel's axes for a counter-clockwise yaw ψ:
  $u = v_x\cos\psi + v_y\sin\psi$ (forward) and $v = -v_x\sin\psi + v_y\cos\psi$ (to port).

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 71-79</sub>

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

The reference at the evaluation instants T. Position and heading are linearly interpolated at
T − 0.25 s and T + 0.25 s and differenced: a *centred difference*, which has no time lag.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 82-97</sub>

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

The bridge's estimate, vectorised over all instants:

1. `searchsorted` finds, for each T, the newest pose at or before it (i), and the pose whose time
   is nearest t_i − window (j, choosing between its two neighbours).
2. The velocity is the difference quotient between them. With `decimals`, the poses are first
   rounded as the vessel prints them.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 100-109</sub>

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

The mean of the gyro samples in the last `span` seconds, minus the bias. It uses a cumulative sum,
so the sum over any range is the difference of two entries, computed for all instants at once.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 112-119</sub>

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

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 122-132</sub>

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

`best_delay` shifts the reference by −1 s to +1 s in 0.1 s steps and keeps the shift with the
smallest median absolute error. A positive delay means the estimate lags. The median is used
because SLAM jumps produce a few very large errors.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 135-170</sub>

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

1. The evaluation instants are every 0.1 s, at least 1 s inside the log.
2. The reference is computed, and the instants classified as **at rest** (speed under 0.02 m/s,
   turn rate under 1°/s) or **moving** (speed over 0.1 m/s or turn rate over 3°/s).
3. The pose estimates are computed.
4. For the gyro: the bias (the median of the 0.1 s mean at rest), the noise at rest, the sample
   rate, and the scale against the reference while moving.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 172-188</sub>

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

**SLAM jumps.** Consecutive poses implying more than 3 m/s or 90°/s cannot be real motion: they
are SLAM corrections. Instants from 0.3 s before to 0.8 s after a jump are marked as near it (the
reference spans ±0.25 s, an estimate 0.5 s). The jump count, rate and sizes are reported. The
statistics are given both for all moving instants and for those away from jumps.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 189-236</sub>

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

For each estimate and component, the statistics of the error are computed:

- moving, moving away from jumps, and at rest;
- the share of errors larger than the simulator's noise;
- the best delay (for u and r).

They are printed and written to `summary.json`, together with the figure.

<sub>`field_deployment/DYNAMIC/ego_estimate_check.py`, lines 239-270</sub>

```python
def figure(T, refs, est, moving, path):
    import matplotlib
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

Plots the reference, today's estimate and the better estimate for r and u over the 40 s window with
the most turning. That window is found by a moving sum (`np.convolve` with a box of ones) of |r|.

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

## 6. Reading the results

| Folder | Written by | Key files |
| --- | --- | --- |
| `p3_bench/parity/<tag>/` | `p3_parity_replay.py` | `summary.json` (runs, passed, traces), `cases.csv`, `timing.csv` |
| `p3_bench/shadow_replay/<tag>/` | `p3_shadow_replay.py` | `summary.json` (parts A and B, `passed`), `timing.csv`, `inproc/` and `udp/` run folders |
| `p3_bench/timing/<tag>/` | `p3_timing.py` | `summary.json`, `timing.csv`, `decisions.csv` |
| `p3_bench/relay_check/` | `ros2_relay_check.py` | `summary.json`, `live_logger_summary.json` |
| `p3_bench/ego_estimate_check/` | `ego_estimate_check.py` | `summary.json`, `ego_estimates.png` |

Percentiles: p50 is the median, and p99 is the value 99 % of the decisions stay below. The p99 is
the figure checked against the 0.5 s decision interval.
