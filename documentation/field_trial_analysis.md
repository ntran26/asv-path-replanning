<!-- Built by documentation/tools/build_code_docs.py from templates/field_trial_analysis.md and the source code; edit the template or templates/descriptions, not this file. -->
# Field trials: the trial analysis

Code reference for `asv-lidar/field_deployment/DYNAMIC/trial_analysis/`. These scripts turn the
field-trial sessions' logs into the tables F1 to F6 of Paper 3's field-results section, and into
the verdicts of the field claims C-15 to C-20. They read files only; the bridge
(`udp_live_p3.py`, `field_trials_bridge.md`) writes the logs during the trials, and the analysis
runs afterwards.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Turn the logs of the field trials into results. |
| **Input** | a session folder: run sheet, bridge logs and measured tracks |
| **Output** | tables F1 to F6 (F6: runs with the safety layer in control) and a verdict for every field claim |
| **Run** | `python twin.py <session>`, then `python make_tables.py <session>` (from `trial_analysis/`) |
| **Read first** | [field_trials_bridge.md](field_trials_bridge.md), section 8 |
| **Related** | [rl_policy_evaluation.md](rl_policy_evaluation.md): the same measures in simulation |

## Contents

- [1. Purpose and the claims](#1-purpose-and-the-claims)
- [2. Inputs and the order of use](#2-inputs-and-the-order-of-use)
- [3. `trial_io.py`: loading a session](#3-trial_iopy-loading-a-session)
- [4. `trial_metrics.py`: per-run metrics](#4-trial_metricspy-per-run-metrics)
- [5. `twin.py`: the closed-loop twin of each run](#5-twinpy-the-closed-loop-twin-of-each-run)
- [6. `open_loop.py`: logged commands through the vessel models](#6-open_looppy-logged-commands-through-the-vessel-models)
- [7. `coverage.py`: the identified vessel against the training randomisation](#7-coveragepy-the-identified-vessel-against-the-training-randomisation)
- [8. `make_tables.py`: tables and verdicts](#8-make_tablespy-tables-and-verdicts)
- [9. `synthetic.py` and `selftest.py`: testing the analysis](#9-syntheticpy-and-selftestpy-testing-the-analysis)
- [10. Glossary](#10-glossary)
- [Index](#index)

---

## 1. Purpose and the claims

The field trials test whether the simulated behaviour carries over to the water. Each claim has a
registered test, fixed before the trials:

| Claim | Question | Computed by |
| --- | --- | --- |
| C-15 (water part) | Was every observation valid, and did every command go out in time? | `make_tables.c15_water` |
| C-16 | In each core encounter type, did the runs satisfy the COLREGs conditions the reward encodes? | `trial_metrics.c16_verdict` |
| C-17 | Is the field success rate consistent with the simulated rate of the same cells? | `make_tables.c17` |
| C-18 | Does the calibrated vessel model predict the field better than the training model? | `open_loop.py` (open loop), `twin.py` (closed loop) |
| C-19 | Does the real vessel lie inside the range of vessels the policy trained on? | `coverage.py` |
| C-20 | How often would the shadow safety layer have intervened? | `make_tables.c20` (descriptive) |

The field runs come in three **families**:

- **A:** no target: path following and static obstacles;
- **B:** encounters in the open basin;
- **C:** the test-set layouts L1 to L3 with a target, comparable cell by cell with simulation.

## 2. Inputs and the order of use

```text
<session>/run_sheet.csv
<session>/runs/<run_id>/decisions.jsonl, shadow.jsonl    (the bridge's logs, unchanged)
<session>/ground_truth/<run_id>_target.csv               (the target's measured track)
<session>/ground_truth/<run_id>_own.csv                  (optional: the own ship's measured track)
```

- **Run sheet:** one row per run, invalid runs kept and flagged. Columns: run ID, session,
  scenario, family, encounter, layout, repeat, valid (1/0), the operator's outcome, notes.
- **Ground-truth track:** a time column (`t_run`, seconds from the run's first decision, or
  `t_unix`), then `x` and `y` in the registered map frame. Optional columns are `heading_deg` and
  `speed`.

```bash
python twin.py <session> --calibrated <fit>.json
python make_tables.py <session> [<session2>] --calibrated <fit>.json
python open_loop.py --bluefin-data <calibration logs> --sessions <session-2 folder> --calibrated <fit>.json
python coverage.py --identified <fit>.json --intervals <sets>.json
```

The analysis compares like with like: every field metric is computed as the simulator computes
it, using the simulator's own functions wherever they exist.

---

## 3. `trial_io.py`: loading a session

### 3.1 Paths and constants

- The simulator's sources go first on the import path.
- Next comes the identified vessel model (`bluefin/`), placed **ahead of the installed packages**.
  Its module `validate` has the same name as a module of `configobj`, which Ubuntu's Python 3.12
  installs system-wide.
- The diagnostics and the field folder (for `p3_bridge`) follow, and last the July folder
  (`../STATIC/`), whose Paper 2 hull `ship_model` the vessel model's `validate` imports through
  `baseline_v2` for its comparison with v2.
- `DT` is the decision interval, 0.5 s.
- The allowed values of each run-sheet column are listed. The mappings translate between the run
  sheet's names and the simulator's: encounter to class and crossing side, encounter to the test
  set's cell code, and the operator's outcome to the simulator's outcome string.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L44"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 44–81 (38 lines)</summary>

```python
HERE = Path(__file__).resolve().parent
FIELD_DIR = HERE.parent
SIM_ROOT = FIELD_DIR.parent.parent / "static_dynamic_obstacles"
SIM_SRC = SIM_ROOT / "src"

# The simulator's sources first; the identified model next, ahead of the installed packages (its
# `validate` shares a name with configobj's module, which Ubuntu's Python 3.12 installs
# system-wide); the diagnostics and the bridge after them; last the July folder, whose Paper 2 hull
# (`ship_model`) the identified model's `validate` -> `baseline_v2` imports for its v2 comparison.
JULY_DIR = FIELD_DIR.parent / "STATIC"
if str(SIM_SRC) not in sys.path:
    sys.path.insert(0, str(SIM_SRC))
if str(SIM_ROOT / "bluefin") not in sys.path:
    sys.path.insert(sys.path.index(str(SIM_SRC)) + 1, str(SIM_ROOT / "bluefin"))
for _extra in (SIM_ROOT / "tools" / "diagnostics", FIELD_DIR, JULY_DIR):
    if str(_extra) not in sys.path:
        sys.path.append(str(_extra))

import constants as cfg  # noqa: E402

DT = float(cfg.UPDATE_RATE)

FAMILIES = ("A", "B", "C")
ENCOUNTERS = ("none", "head_on", "crossing_starboard", "crossing_port", "overtaking", "being_overtaken")
CORE_ENCOUNTERS = ("head_on", "crossing_starboard", "crossing_port", "overtaking")   # C-16
OUTCOMES = ("goal", "contact_panel", "contact_boundary", "contact_target", "operator_stop", "auto_stop",
            "layer_stop", "timeout")
LAYOUTS = ("L1", "L2", "L3", "open")
# encounter -> (simulator class, crossing side), as `tools/diagnostics/colregs_compliance.py` reads them
ENCOUNTER_CLASS = {"none": ("no_target", ""), "head_on": ("head_on", ""),
                   "crossing_starboard": ("crossing", "starboard"), "crossing_port": ("crossing", "port"),
                   "overtaking": ("overtaking", ""), "being_overtaken": ("being_overtaken", "")}
# encounter -> test set v4 cell code (`L1-HO`, ...)
CELL_CODE = {"head_on": "HO", "crossing_starboard": "CRS", "crossing_port": "CRP",
             "overtaking": "OT", "being_overtaken": "BO", "none": "NT"}
# the operator's outcome -> the simulator's outcome string
SIM_OUTCOME = {"goal": "goal", "contact_panel": "collision:obstacle", "contact_boundary": "collision:boundary",
               "contact_target": "collision:target", "operator_stop": "operator_stop",
```

</details>

<a id="trial_io.load_module"></a>

#### `load_module()`

Import a file under a unique name (the tiers' `common.py` would clash otherwise).

```python
load_module(name, path)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | the name to import it under |
| `path` | `Path` | the Python file |

**Returns** the module

**How it works**

Imports a file under a unique module name, for files whose names would clash with another module
(the tiers' `common.py`).

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L85), lines 85–93</sub>

```python
def load_module(name: str, path: Path):
    """Import a file under a unique name (the tiers' `common.py` would clash otherwise)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
```

<a id="trial_io.wrap180"></a>

#### `wrap180()`

Bring an angle difference to the range -180 to 180.

```python
wrap180(a)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `a` | angle [deg] |

**Returns** the angle [deg]

**Example**

```python
>>> float(wrap180(350.0))
-10.0
```

**Used by** [`trial_metrics.encounter_behaviour`](#trial_metrics.encounter_behaviour), [`trial_metrics.perception`](#trial_metrics.perception)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L96), lines 96–97</sub>

```python
def wrap180(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0
```

### 3.2 A run's logs: `FieldRun` and `load_run`

<a id="trial_io.FieldRun"></a>

#### `class FieldRun`

Everything the bridge logged in one run, as arrays with one entry per decision.

```python
class FieldRun(
    run_id, folder, header, path, boundary, panels, start, goal, t, t_unix, pose, ego, action,
    rudder_pct, vessel_rudder, rpm, s2, source, operator_stop, sent, tx_vessel_rudder, tx_rpm,
    auto_stop, auto_stop_k, pauses, start_press_s, tracks, contexts, shadow, observation,
    command_latency)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `run_id` | `str` | name of the run |
| `folder` | `Path` | folder of the logs |
| `header` | `Dict` | first line of the run's log |
| `path` | `np.ndarray` | (M, 2) the reference path |
| `boundary` | `np.ndarray` | (B, 2) the map boundary polygon |
| `panels` | `List[np.ndarray]` | panel polygons |
| `start` | `np.ndarray` | start of the path (x, y) [m] |
| `goal` | `np.ndarray` | end of the path (x, y) [m] |
| `t` | `np.ndarray` | s from the first decision (telemetry frame time) |
| `t_unix` | `np.ndarray` | UTC s of each decision's release; NaN without the clock record |
| `pose` | `np.ndarray` | (n, 3) x, y, heading deg: the estimate perception read |
| `ego` | `np.ndarray` | (n, 3) measured surge, sway (+ starboard), yaw rate deg/s |
| `action` | `np.ndarray` | (n, 2) the policy's action |
| `rudder_pct` | `np.ndarray` | issued rudder, simulator convention, percent |
| `vessel_rudder` | `np.ndarray` | issued rudder, the vessel's convention (`$CMD` field) |
| `rpm` | `np.ndarray` | issued propulsion, rpm-units |
| `s2` | `np.ndarray` | issued propulsion command S2 [%] |
| `source` | `List[str]` | "policy", "layer" or "layer brake" (layer in control), the operator's stop, or "auto stop: <kind>" |
| `operator_stop` | `List[str]` | state of the operator's stop at every decision |
| `sent` | `np.ndarray` | bool: the command left the bridge (False in --no-send runs and on a send error) |
| `tx_vessel_rudder` | `np.ndarray` | the command the vessel last received, `$CMD` fields: rudder (vessel convention) |
| `tx_rpm` | `np.ndarray` | and propulsion in rpm-units (S2 / 100 x 24); NaN before the first one |
| `auto_stop` | `Optional[Dict]` | the bridge's automatic stop: kind, reason, after_decision (None: no stop) |
| `auto_stop_k` | `Optional[int]` | index of the first decision after which the policy's command no longer went out |
| `pauses` | `int` | presses of the pause key (SPACE); such a run is not the policy's own |
| `start_press_s` | `float` | s from the first decision to the SPACE that started the policy (negative); NaN: no key |
| `tracks` | `List[List[Dict]]` | the tracker's tracks at every decision |
| `contexts` | `List[Dict[str, Dict]]` | the encounter contexts at every decision |
| `shadow` | `List[Optional[Dict]]` | the layer's record per decision, None where absent |
| `observation` | `List[Dict]` | the 70-value observation by branch |
| `command_latency` | `np.ndarray` | s from the LiDAR line to the sent command (NaN if not logged): from its arrival |

**Methods**

| Name | Purpose |
| --- | --- |
| `no_send` | Nothing reached the vessel: a --no-send run (or every send failed). |
| `bridge_stop_k` | The first decision under a pause, an operator stop or the bridge's automatic stop (n: none). |
| `layer_stop_k` | The decision at which the safety layer stopped the vessel for good, or in shadow would have, while the run was still going on; later ones (coasting after the goal) do not count. |
| `stop_kind` | How the policy's control ended: "layer" (a safety layer in control), "operator", "paused", an automatic stop's kind ("goal", "path end", "pose lost", "telemetry lost"), or "" (the log ends under the policy). |
| `policy_span` | Decisions before the first command not from the policy (an operator stop, the stop of a safety layer in control, or the bridge's automatic stop, which sends zeros in place of the policy's command). |

**How it works**

One bridge run, with one array entry per decision:

- the geometry: path, boundary, panels, start, goal;
- the times;
- the pose and ego motion that perception read;
- the policy's action, and the issued rudder (simulator and vessel conventions), rpm and S2;
- who issued each command (the policy, the layer, the operator's stop or an automatic stop), and the
  operator-stop state;
- the command the vessel last received (`tx_vessel_rudder`, `tx_rpm`) and whether each one was sent. This
  differs from the issued command after a failed send and after an automatic stop;
- the bridge's automatic stop, if there was one: its kind, reason and decision;
- the tracks and encounter contexts, and the shadow layer's records;
- the observations, and the command latency.

`pauses` counts the presses of the pause key, and `start_press_s` is the time from the first decision back to
the press that started the policy. A paused run is kept and reported, but `load_session` marks it not valid.

`policy_span` is the number of decisions before the first command not from the policy or the layer: a
pause, the operator's stop or the bridge's automatic stop. Everything after it is no longer the policy's behaviour.
`stop_kind` names what ended it (`goal`, `path end`, `pose lost`, `telemetry lost`, `operator`, `paused`, `layer` for a
stop by the safety layer in control, or empty when the log ends under the policy). `bridge_stop_k` is the
first decision stopped by the operator or the bridge: the layer's own figures end there. `no_send` marks a run in which nothing reached the vessel.

**Used by** [`load_run`](#trial_io.load_run)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L108"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 108–191 (84 lines)</summary>

```python
@dataclass
class FieldRun:
    """One bridge run, at its decisions."""

    run_id: str
    folder: Path
    header: Dict
    path: np.ndarray            # (M, 2) the reference path
    boundary: np.ndarray        # (B, 2) the map boundary polygon
    panels: List[np.ndarray]    # panel polygons
    start: np.ndarray
    goal: np.ndarray
    t: np.ndarray               # s from the first decision (telemetry frame time)
    t_unix: np.ndarray          # UTC s of each decision's release; NaN without the clock record
    pose: np.ndarray            # (n, 3) x, y, heading deg: the estimate perception read
    ego: np.ndarray             # (n, 3) measured surge, sway (+ starboard), yaw rate deg/s
    action: np.ndarray          # (n, 2) the policy's action
    rudder_pct: np.ndarray      # issued rudder, simulator convention, percent
    vessel_rudder: np.ndarray   # issued rudder, the vessel's convention (`$CMD` field)
    rpm: np.ndarray             # issued propulsion, rpm-units
    s2: np.ndarray
    source: List[str]           # "policy", "layer" or "layer brake" (layer in control), the operator's stop, or "auto stop: <kind>"
    operator_stop: List[str]
    sent: np.ndarray            # bool: the command left the bridge (False in --no-send runs and on a send error)
    tx_vessel_rudder: np.ndarray  # the command the vessel last received, `$CMD` fields: rudder (vessel convention)
    tx_rpm: np.ndarray            # and propulsion in rpm-units (S2 / 100 x 24); NaN before the first one
    auto_stop: Optional[Dict]     # the bridge's automatic stop: kind, reason, after_decision (None: no stop)
    auto_stop_k: Optional[int]    # index of the first decision after which the policy's command no longer went out
    pauses: int                   # presses of the pause key (SPACE); such a run is not the policy's own
    start_press_s: float          # s from the first decision to the SPACE that started the policy (negative); NaN: no key
    tracks: List[List[Dict]]
    contexts: List[Dict[str, Dict]]
    shadow: List[Optional[Dict]]  # the layer's record per decision, None where absent
    observation: List[Dict]       # the 70-value observation by branch
    command_latency: np.ndarray   # s from the LiDAR line to the sent command (NaN if not logged): from its arrival
                                  # at the relay, else from its reading by the bridge

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def safety_mode(self) -> str:
        return str((self.header.get("safety") or {}).get("mode", ""))

    @property
    def no_send(self) -> bool:
        """Nothing reached the vessel: a --no-send run (or every send failed)."""
        return bool((self.header.get("args") or {}).get("no_send")) or not bool(np.any(self.sent))

    @property
    def pose_source(self) -> str:
        return str((self.header.get("args") or {}).get("pose_source") or "")

    def bridge_stop_k(self) -> int:
        """The first decision under a pause, an operator stop or the bridge's automatic stop (n: none)."""
        by_hand = next((k for k, src in enumerate(self.source) if src in ("operator", "paused")), self.n)
        return by_hand if self.auto_stop_k is None else min(by_hand, self.auto_stop_k)

    def layer_stop_k(self) -> Optional[int]:
        """The decision at which the safety layer stopped the vessel for good, or in shadow would have,
        while the run was still going on; later ones (coasting after the goal) do not count."""
        end = self.bridge_stop_k()
        return next((k for k, r in enumerate(self.shadow[:end + 1]) if r and r.get("committed") is not None), None)

    @property
    def stop_kind(self) -> str:
        """How the policy's control ended: "layer" (a safety layer in control), "operator", "paused", an automatic
        stop's kind ("goal", "path end", "pose lost", "telemetry lost"), or "" (the log ends under the policy)."""
        if self.safety_mode == "active" and self.layer_stop_k() is not None:
            return "layer"
        k = self.bridge_stop_k()
        if k < self.n and self.source[k] in ("operator", "paused"):
            return self.source[k]
        return str(self.auto_stop["kind"]) if self.auto_stop else ""

    def policy_span(self) -> int:
        """Decisions before the first command not from the policy (an operator stop, the stop of a
        safety layer in control, or the bridge's automatic stop, which sends zeros in place of the
        policy's command)."""
        for k, src in enumerate(self.source):
            if src not in ("policy", "layer"):
                return k
        return self.n
```

</details>

<a id="trial_io.load_run"></a>

#### `load_run()`

Read the logs of one run.

```python
load_run(folder) -> FieldRun
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `folder` | `Path` | folder of the logs |

**Returns** `FieldRun`

**Raises** `ValueError`

**How it works**

1. It reads `decisions.jsonl`, takes the header, and sorts the decisions by index. The shadow
   layer's records are indexed by decision.
2. **Times.** `t` counts from the first decision. `t_unix` converts each decision's release time
   to UTC: the header's wall-clock start, plus the decision's release time, minus the clock value
   at the start. The bridge records that start value as `perf_counter_at_start` (its release times
   are `time.perf_counter()` readings); the synthetic session records it as `monotonic_at_start`,
   and either is read.
3. The pose and ego motion are taken from the perception record (what perception actually used),
   or from the sensor frame if absent.
4. **Automatic stops.** The stop is read from its own record, or from `summary.json`. They begin at the first decision whose
   record names one (`auto_stop`): a layer in control may still brake after the goal. In the decisions
   that follow, `sent_message` holds the zero command sent in place of the policy's, and the source
   becomes `auto stop: <kind>`. `parse_cmd` reads rudder and propulsion from the text sent.
5. Every column is filled as an array.

**Used by** [`load_session`](#trial_io.load_session)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L208"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 208–297 (90 lines)</summary>

```python
def load_run(folder: Path) -> FieldRun:
    folder = Path(folder)
    rows = read_jsonl(folder / "decisions.jsonl")
    header = next(r for r in rows if r.get("type") == "header")
    dec = sorted((r for r in rows if r.get("type") == "decision"), key=lambda r: r["k"])
    if not dec:
        raise ValueError(f"{folder}: no decisions")
    shadow_by_k: Dict[int, Dict] = {}
    if (folder / "shadow.jsonl").exists():
        for r in read_jsonl(folder / "shadow.jsonl"):
            if r.get("type") == "shadow":
                shadow_by_k[int(r["k"])] = r.get("safety")
    geo = header["geometry"]
    t_frame = np.array([float(r["t_frame"]) for r in dec])
    # The bridge (udp_live_p3) stamps each release with time.perf_counter() and records the
    # counter at start as "perf_counter_at_start"; the synthetic logs use "monotonic_at_start".
    wall0 = header.get("wall_utc_at_start")
    mono0 = header.get("perf_counter_at_start", header.get("monotonic_at_start"))
    t_unix = np.array([(float(wall0) + float(r["clock"]["t_wall_released"]) - float(mono0))
                       if (wall0 is not None and mono0 is not None and r.get("clock")) else np.nan
                       for r in dec])

    def pose_of(r):
        p = (r.get("perception") or {}).get("estimated_pose")
        return p if p is not None else r["sensor"]["pose"]

    def ego_of(r):
        e = (r.get("perception") or {}).get("measured_ego")
        return e if e is not None else r["sensor"]["ego"]

    # The bridge's automatic stops (2026-12-23): a {"type": "stop"} record, and in each decision
    # from the stop on `auto_stop` (its kind) and `sent_message` (the zero command sent in place of
    # the policy's, whose own command is still logged under "command").  Older logs carry neither.
    auto_stop = next((r for r in rows if r.get("type") == "stop"), None)
    if auto_stop is None and (folder / "summary.json").exists():
        try:
            auto_stop = json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("auto_stop")
        except (ValueError, OSError):
            auto_stop = None
    if auto_stop is not None:
        auto_stop = {k: auto_stop.get(k) for k in ("kind", "reason", "after_decision")}

    def message_of(r):
        return r.get("sent_message") or r["command"].get("message")

    def source_of(r):
        src = str(r["command"].get("source", "policy"))
        if r.get("auto_stop") and src != "operator" and message_of(r) != r["command"].get("message"):
            return f"auto stop: {r['auto_stop']}"
        return src

    def latency_of(seconds):
        return float(seconds.get("stamp_to_sent", seconds.get("lidar_line_to_sent", np.nan)) or np.nan)

    sent = np.array([bool(r.get("sent", True)) for r in dec])
    tx_rudder, tx_rpm = np.full(len(dec), np.nan), np.full(len(dec), np.nan)
    held = (np.nan, np.nan)
    for k, r in enumerate(dec):
        if sent[k]:
            held = parse_cmd(message_of(r))
        tx_rudder[k], tx_rpm[k] = held
    sources = [source_of(r) for r in dec]
    # A safety layer in control may still brake after the goal stop, so not from the message alone.
    auto_k = next((k for k, r in enumerate(dec) if r.get("auto_stop") and sources[k] != "operator"), None)
    pauses = sum(r.get("type") == "pause" for r in rows)
    press, first = header.get("start_press"), (dec[0].get("clock") or {}).get("t_wall_released")

    return FieldRun(
        run_id=str(header.get("run_id", folder.name)), folder=folder, header=header,
        path=np.asarray(geo["path"], dtype=float), boundary=np.asarray(geo["boundary_polygon"], dtype=float),
        panels=[np.asarray(p, dtype=float) for p in (geo.get("panels") or [])],
        start=np.asarray(geo["start"], dtype=float), goal=np.asarray(geo["goal"], dtype=float),
        t=t_frame - t_frame[0], t_unix=t_unix,
        pose=np.array([pose_of(r) for r in dec], dtype=float),
        ego=np.array([ego_of(r) for r in dec], dtype=float),
        action=np.array([r["action"] for r in dec], dtype=float),
        rudder_pct=np.array([r["command"]["rudder_pct"] for r in dec], dtype=float),
        vessel_rudder=np.array([r["command"]["vessel_rudder"] for r in dec], dtype=float),
        rpm=np.array([r["command"]["rpm"] for r in dec], dtype=float),
        s2=np.array([r["command"]["s2"] for r in dec], dtype=float),
        source=sources,
        operator_stop=[str((r.get("operator_stop") or {}).get("state", "")) for r in dec],
        sent=sent, tx_vessel_rudder=tx_rudder, tx_rpm=tx_rpm, auto_stop=auto_stop, auto_stop_k=auto_k, pauses=pauses,
        start_press_s=float(press["t_perf"]) - float(first) if press and first is not None else np.nan,
        tracks=[list((r.get("perception") or {}).get("tracks") or []) for r in dec],
        contexts=[dict((r.get("perception") or {}).get("contexts") or {}) for r in dec],
        shadow=[r.get("safety") if r.get("safety") is not None else shadow_by_k.get(int(r["k"])) for r in dec],
        observation=[r.get("observation") or {} for r in dec],
        command_latency=np.array([latency_of(r.get("seconds") or {}) for r in dec]),
    )
```

</details>

### 3.3 The run sheet

<a id="trial_io.load_run_sheet"></a>

#### `load_run_sheet()`

Read the run sheet, one dictionary per run.

```python
load_run_sheet(path) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the run sheet (`.csv`) |

**Returns** `List[Dict]`

**Raises** `ValueError`

**How it works**

Reads the sheet and normalises the spelling (family in capitals, encounter and outcome in lower
case). `valid` is read as a yes/no value. Any value outside the allowed lists stops the analysis
with the run and the field named: a typo cannot silently drop a run from a claim.

**Used by** [`load_session`](#trial_io.load_session)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L303"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 303–316 (14 lines)</summary>

```python
def load_run_sheet(path: Path) -> List[Dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [dict(r) for r in csv.DictReader(fh)]
    for r in rows:
        r["family"] = r["family"].strip().upper()
        r["encounter"] = r["encounter"].strip().lower()
        r["layout"] = r["layout"].strip()
        r["outcome"] = r["outcome"].strip().lower()
        r["valid"] = str(r.get("valid", "1")).strip() not in ("0", "false", "False", "no", "")
        allowed = {"family": FAMILIES, "encounter": ENCOUNTERS, "outcome": OUTCOMES, "layout": LAYOUTS}
        problems = [f"{key} {r[key]!r}" for key, values in allowed.items() if r[key] not in values]
        if problems:
            raise ValueError(f"run sheet {path}, run {r.get('run_id')}: unknown " + ", ".join(problems))
    return rows
```

</details>

<a id="trial_io.sim_cell"></a>

#### `sim_cell()`

The test set v4 cell of a family C run (`L1-HO`, ...); None for the other families.

```python
sim_cell(sheet_row) -> Optional[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `sheet_row` | `Dict` | the run's row in the run sheet |

**Returns** `Optional[str]`

**How it works**

The test set cell of a family C run (for example `L1-HO`), used to look up the simulated rate of
the same cell.

**Used by** [`make_tables.main`](#make_tables.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L319), lines 319–323</sub>

```python
def sim_cell(sheet_row: Dict) -> Optional[str]:
    """The test set v4 cell of a family C run (`L1-HO`, ...); None for the other families."""
    if sheet_row["family"] != "C" or sheet_row["layout"] not in ("L1", "L2", "L3"):
        return None
    return f"{sheet_row['layout']}-{CELL_CODE[sheet_row['encounter']]}"
```

### 3.4 Tracks

<a id="trial_io.Track"></a>

#### `class Track`

A track on the run's time base (s from the first decision), interpolated linearly.

```python
class Track(t, x, y, heading_unwrapped, speed)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `t` | `np.ndarray` | time from the first decision [s] |
| `x`, `y` | `np.ndarray` | position [m] |
| `heading_unwrapped` | `np.ndarray` | deg, compass, unwrapped for interpolation |
| `speed` | `np.ndarray` | m/s, from the positions |

**How it works**

A measured track on the run's time base. `at(times)` interpolates position, heading and speed
linearly. The heading is stored unwrapped, so that interpolating between 359° and 1° gives 0°, not
180°. `covers` tells whether a time lies inside the track.

**Used by** [`make_track`](#trial_io.make_track)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L329"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 329–349 (21 lines)</summary>

```python
@dataclass
class Track:
    """A track on the run's time base (s from the first decision), interpolated linearly."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading_unwrapped: np.ndarray   # deg, compass, unwrapped for interpolation
    speed: np.ndarray               # m/s, from the positions

    def at(self, times) -> tuple:
        times = np.atleast_1d(np.asarray(times, dtype=float))
        x = np.interp(times, self.t, self.x)
        y = np.interp(times, self.t, self.y)
        h = np.interp(times, self.t, self.heading_unwrapped) % 360.0
        s = np.interp(times, self.t, self.speed)
        return x, y, h, s

    def covers(self, times) -> np.ndarray:
        times = np.asarray(times, dtype=float)
        return (times >= self.t[0] - 1e-9) & (times <= self.t[-1] + 1e-9)
```

</details>

<a id="trial_io.ground_speed"></a>

#### `ground_speed()`

Speed over the track by centred differences spanning about 2 x `half_span_s`.

```python
ground_speed(t, x, y, half_span_s=0.5) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `t` | `np.ndarray` |  | time from the first decision [s] |
| `x`, `y` | `np.ndarray` |  | position [m] |
| `half_span_s` | `float` | `0.5` | time on each side of a sample [s] |

**Returns** `np.ndarray`

**How it works**

Speed by **centred differences**: for each sample, the distance between the samples about 0.5 s
before and after it, divided by their time difference (a 1 s span). At the ends of the track the
nearest pair is used.

**Used by** [`make_track`](#trial_io.make_track)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L352"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 352–366 (15 lines)</summary>

```python
def ground_speed(t: np.ndarray, x: np.ndarray, y: np.ndarray, half_span_s: float = 0.5) -> np.ndarray:
    """Speed over the track by centred differences spanning about 2 x `half_span_s`."""
    n = len(t)
    if n < 2:
        return np.zeros(n)
    out = np.empty(n)
    for k in range(n):
        lo = int(np.searchsorted(t, t[k] - half_span_s, side="left"))
        hi = int(np.searchsorted(t, t[k] + half_span_s, side="right")) - 1
        lo, hi = max(0, min(lo, k)), min(n - 1, max(hi, k))
        if hi == lo:
            lo, hi = (k - 1, k) if k > 0 else (k, k + 1)
        dt = t[hi] - t[lo]
        out[k] = math.hypot(x[hi] - x[lo], y[hi] - y[lo]) / dt if dt > 0 else 0.0
    return out
```

</details>

<a id="trial_io.make_track"></a>

#### `make_track()`

A track from samples in any order.

```python
make_track(t, x, y, heading_deg=None, speed=None) -> Track
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `t` |  | time from the first decision [s] |
| `x`, `y` |  | position [m] |
| `heading_deg` | `None` | heading [deg], clockwise from +y; None takes the course |
| `speed` | `None` | speed [m/s]; None computes it from the track |

**Returns** `Track`

**How it works**

Sorts the samples by time and computes the speed if none is given. Without a heading column, the
heading is the direction of motion, `atan2(Δx, Δy)` between neighbouring samples. Below 0.05 m/s
the direction is meaningless, so the last known heading is held there.

**Used by** [`load_track`](#trial_io.load_track), [`own_track`](#trial_io.own_track)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L369"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 369–390 (22 lines)</summary>

```python
def make_track(t, x, y, heading_deg=None, speed=None) -> Track:
    t, x, y = (np.asarray(v, dtype=float) for v in (t, x, y))
    order = np.argsort(t, kind="stable")
    t, x, y = t[order], x[order], y[order]
    speed = ground_speed(t, x, y) if speed is None else np.asarray(speed, dtype=float)[order]
    if heading_deg is None:
        h = np.full(len(t), np.nan)
        for k in range(len(t)):
            lo, hi = max(0, k - 1), min(len(t) - 1, k + 1)
            if speed[k] >= 0.05 and hi > lo:
                h[k] = math.degrees(math.atan2(x[hi] - x[lo], y[hi] - y[lo])) % 360.0
        valid = np.flatnonzero(np.isfinite(h))
        if len(valid) == 0:
            h[:] = 0.0
        else:
            for k in range(len(t)):                   # hold the last known heading (first one before it)
                if not np.isfinite(h[k]):
                    prev = valid[valid < k]
                    h[k] = h[prev[-1]] if len(prev) else h[valid[0]]
    else:
        h = np.asarray(heading_deg, dtype=float)[order]
    return Track(t=t, x=x, y=y, heading_unwrapped=np.degrees(np.unwrap(np.radians(h))), speed=speed)
```

</details>

**`load_track`, `own_track`, `uniform_grid` and `nearest_decision`**

- `load_track` reads a ground-truth file. With `t_unix`, the times are shifted by the run's first
  decision's UTC time.
- `own_track` is the own ship's ground truth if given, otherwise the pose the bridge logged.
- `uniform_grid` builds an evenly spaced 0.5 s time grid over the run.
- `nearest_decision` gives the last decision at or before each time: the state the vessel was
  acting on.

<a id="trial_io.load_track"></a>

#### `load_track()`

Read a measured track (ground truth).

```python
load_track(path, run) -> Track
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the track file (`.csv`) with a `t_run` or `t_unix` column |
| `run` | `FieldRun` | one logged run (`FieldRun`) |

**Returns** `Track`

**Raises** `ValueError`

**Used by** [`load_session`](#trial_io.load_session)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L393"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 393–411 (19 lines)</summary>

```python
def load_track(path: Path, run: FieldRun) -> Track:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: empty track")
    cols = rows[0].keys()
    if "t_run" in cols:
        t = np.array([float(r["t_run"]) for r in rows])
    elif "t_unix" in cols:
        if not np.isfinite(run.t_unix[0]):
            raise ValueError(f"{path}: t_unix given but run {run.run_id} has no clock record")
        t = np.array([float(r["t_unix"]) for r in rows]) - float(run.t_unix[0])
    else:
        raise ValueError(f"{path}: needs a t_run or t_unix column")
    x = [float(r["x"]) for r in rows]
    y = [float(r["y"]) for r in rows]
    h = [float(r["heading_deg"]) for r in rows] if "heading_deg" in cols else None
    speed = [float(r["speed"]) for r in rows] if "speed" in cols else None
    return make_track(t, x, y, h, speed)
```

</details>

<a id="trial_io.own_track"></a>

#### `own_track()`

The own ship's track: its ground truth if given, else the registered pose of the log.

```python
own_track(run, gt=None) -> Track
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run` | `FieldRun` |  | one logged run (`FieldRun`) |
| `gt` | `Optional[Track]` | `None` | the measured own track, or None |

**Returns** `Track`

**Used by** [`trial_metrics.run_metrics`](#trial_metrics.run_metrics), [`trial_metrics.encounter_behaviour`](#trial_metrics.encounter_behaviour), [`trial_metrics.perception`](#trial_metrics.perception), [`twin.twin_spec`](#twin.twin_spec)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L414), lines 414–418</sub>

```python
def own_track(run: FieldRun, gt: Optional[Track] = None) -> Track:
    """The own ship's track: its ground truth if given, else the registered pose of the log."""
    if gt is not None:
        return gt
    return make_track(run.t, run.pose[:, 0], run.pose[:, 1], run.pose[:, 2])
```

<a id="trial_io.uniform_grid"></a>

#### `uniform_grid()`

The decision interval as a uniform grid from the first decision (0.5 s).

```python
uniform_grid(run, end=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `run` | `FieldRun` |  | one logged run (`FieldRun`) |
| `end` | `Optional[float]` | `None` | last time [s]; None takes the end of the run |

**Returns** `np.ndarray`

**Used by** [`trial_metrics.encounter_behaviour`](#trial_metrics.encounter_behaviour)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L421), lines 421–424</sub>

```python
def uniform_grid(run: FieldRun, end: Optional[float] = None) -> np.ndarray:
    """The decision interval as a uniform grid from the first decision (0.5 s)."""
    end = float(run.t[-1] if end is None else end)
    return np.arange(0.0, end + 1e-9, DT)
```

<a id="trial_io.nearest_decision"></a>

#### `nearest_decision()`

Index of the last decision at or before each time (the state the vessel acted on).

```python
nearest_decision(run, times) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `FieldRun` | one logged run (`FieldRun`) |
| `times` | `Sequence[float]` | the times [s] |

**Returns** `np.ndarray`

**Used by** [`trial_metrics.encounter_behaviour`](#trial_metrics.encounter_behaviour)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L427), lines 427–430</sub>

```python
def nearest_decision(run: FieldRun, times: Sequence[float]) -> np.ndarray:
    """Index of the last decision at or before each time (the state the vessel acted on)."""
    idx = np.searchsorted(run.t, np.asarray(times, dtype=float) + 1e-9, side="right") - 1
    return np.clip(idx, 0, run.n - 1)
```

**`TrialInputs` and `load_session`**

Every run of the sheet with its logs and ground truth. A missing log is an error. A missing target
track is an error only when required.

<a id="trial_io.TrialInputs"></a>

#### `class TrialInputs`

Everything known about one run.

```python
class TrialInputs(sheet, run, target, own_gt)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `sheet` | `Dict` | the run's row in the run sheet |
| `run` | `FieldRun` | one logged run (`FieldRun`) |
| `target` | `Optional[Track]` | the target's measured track (`Track`), or None |
| `own_gt` | `Optional[Track]` | the own ship's measured track (`Track`), or None |

**Used by** [`load_session`](#trial_io.load_session)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_io.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L433), lines 433–438</sub>

```python
@dataclass
class TrialInputs:
    sheet: Dict
    run: FieldRun
    target: Optional[Track]
    own_gt: Optional[Track]
```

<a id="trial_io.load_session"></a>

#### `load_session()`

Every run of a session's run sheet with its logs and ground truth.

```python
load_session(session_dir, require_truth=False) -> List[TrialInputs]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `session_dir` | `Path` |  | folder with the run sheet, the logs and the measured tracks |
| `require_truth` | `bool` | `False` | stop when a run with a target has no target track |

**Returns** `List[TrialInputs]`

**Raises** `FileNotFoundError`

**Used by** [`make_tables.main`](#make_tables.main), [`open_loop.main`](#open_loop.main), [`selftest.main`](#selftest.main), [`twin.main`](#twin.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_io.py#L441"><code>field_deployment/DYNAMIC/trial_analysis/trial_io.py</code></a>, lines 441–460 (20 lines)</summary>

```python
def load_session(session_dir: Path, *, require_truth: bool = False) -> List[TrialInputs]:
    """Every run of a session's run sheet with its logs and ground truth."""
    session_dir = Path(session_dir)
    out = []
    for row in load_run_sheet(session_dir / "run_sheet.csv"):
        folder = session_dir / "runs" / row["run_id"]
        if not (folder / "decisions.jsonl").exists():
            raise FileNotFoundError(f"run {row['run_id']}: no decisions.jsonl under {folder}")
        run = load_run(folder)
        row["valid"] = row["valid"] and not run.pauses      # a paused run is kept, but is not the policy's own
        gt_dir = session_dir / "ground_truth"
        target = own = None
        if (gt_dir / f"{row['run_id']}_target.csv").exists():
            target = load_track(gt_dir / f"{row['run_id']}_target.csv", run)
        elif require_truth and row["encounter"] != "none":
            raise FileNotFoundError(f"run {row['run_id']}: no target ground truth")
        if (gt_dir / f"{row['run_id']}_own.csv").exists():
            own = load_track(gt_dir / f"{row['run_id']}_own.csv", run)
        out.append(TrialInputs(sheet=row, run=run, target=target, own_gt=own))
    return out
```

</details>

---

## 4. `trial_metrics.py`: per-run metrics

### 4.1 Imports and the field-only choices

- The simulator's geometry, compliance, encounter, metrics, targets and hull modules are imported.
- `ASSOC_GATE_M` is the simulator's track-to-target pairing radius (one hull length, 1.73 m).
- A rudder reversal needs both commands to be at least 5 % of full scale.
- Track headings are compared only above 0.10 m/s.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L44"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 44–56 (13 lines)</summary>

```python
import trial_io as tio
from trial_io import DT, TrialInputs, cfg

import boundary_raycast as br  # noqa: E402
import colregs_compliance as cc  # noqa: E402
import encounter as enc  # noqa: E402
import metrics as pm  # noqa: E402
import targets as tgt  # noqa: E402
from ship import HULL_MARGIN, VESSEL_LENGTH, VESSEL_WIDTH  # noqa: E402

ASSOC_GATE_M = float(cfg.TARGET_MATCH_RADIUS)   # the simulator's track-to-target pairing radius
REVERSAL_MIN_PCT = 5.0
TRACK_HEADING_MIN_SPEED = 0.10
```

</details>

### 4.2 Geometry

<a id="trial_metrics.own_hull"></a>

#### `own_hull()`

`ASVLidarEnv.hull_polygon`: the rectangle the simulator's metrics and contacts use.

```python
own_hull(x, y, heading_deg)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `x`, `y` | `float` | position [m] |
| `heading_deg` | `float` | heading [deg], clockwise from +y; None takes the course |

**Returns** the four corners (x, y) [m]

**How it works**

The rectangle the simulator's metrics use: length and beam each plus twice the hull margin,
centred on the position and rotated by the heading. A corner at (forward f, lateral l) lies at
$(x + f\sin\psi - l\cos\psi,\; y + f\cos\psi + l\sin\psi)$.

**Used by** [`run_metrics`](#trial_metrics.run_metrics), [`target_metrics`](#trial_metrics.target_metrics)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L62), lines 62–69</sub>

```python
def own_hull(x: float, y: float, heading_deg: float):
    """`ASVLidarEnv.hull_polygon`: the rectangle the simulator's metrics and contacts use."""
    half_l = 0.5 * (VESSEL_LENGTH + 2.0 * HULL_MARGIN)
    half_w = 0.5 * (VESSEL_WIDTH + 2.0 * HULL_MARGIN)
    h = math.radians(heading_deg)
    sin_h, cos_h = math.sin(h), math.cos(h)
    return [(x + fwd * sin_h - lat * cos_h, y + fwd * cos_h + lat * sin_h)
            for fwd, lat in ((half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w))]
```

<a id="trial_metrics.boundary_clearance"></a>

#### `boundary_clearance()`

`ASVLidarEnv._hull_boundary_distance`: hull to the boundary polygon, 0 once a corner is out.

```python
boundary_clearance(hull, boundary) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `hull` |  | corners of the own hull, (x, y) [m] |
| `boundary` | `np.ndarray` | corners of the map boundary, (B, 2) [m] |

**Returns** `float`

**How it works**

The distance from the hull to the boundary polygon, as the simulator computes it. It is 0 as soon
as any corner lies outside.

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L72), lines 72–79</sub>

```python
def boundary_clearance(hull, boundary: np.ndarray) -> float:
    """`ASVLidarEnv._hull_boundary_distance`: hull to the boundary polygon, 0 once a corner is out."""
    xs = np.asarray([p[0] for p in hull])
    ys = np.asarray([p[1] for p in hull])
    poly = [tuple(map(float, p)) for p in boundary]
    if not bool(np.all(br.points_in_polygon(xs, ys, poly))):
        return 0.0
    return float(np.min(br.points_boundary_distance(xs, ys, poly)))
```

<a id="trial_metrics.project"></a>

#### `project()`

Arc length of the nearest path point for each position, and the path length.

```python
project(path, x, y)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `np.ndarray` | the points of the path, (M, 2) [m] |
| `x`, `y` | `np.ndarray` | position [m] |

**Returns** the distance along the path at every position [m], and the length of the path [m]

**How it works**

For each position, the arc length along the path of the nearest path point. The work is vectorised
over all positions and all path segments at once:

- the parameter t ∈ [0, 1] on each segment is the clipped projection
  $t = \frac{(p - a)\cdot(b - a)}{|b - a|^2}$;
- the nearest segment wins;
- s = the length up to that segment plus t × its length.

**Used by** [`reached_goal`](#trial_metrics.reached_goal)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L82), lines 82–92</sub>

```python
def project(path: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Arc length of the nearest path point for each position, and the path length."""
    a, ab = path[:-1], path[1:] - path[:-1]
    seg = np.linalg.norm(ab, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    p = np.stack([x, y], axis=1)[:, None, :]
    t = np.clip(((p - a) * ab).sum(axis=2) / np.maximum(seg ** 2, 1e-12), 0.0, 1.0)
    rel = p - (a + t[..., None] * ab)
    k = np.argmin((rel * rel).sum(axis=2), axis=1)
    s = cum[k] + t[np.arange(len(k)), k] * seg[k]
    return s, float(cum[-1])
```

**`path_course` and `reached_goal`**

The simulator's goal test at each position. The goal is reached either within `GOAL_RADIUS` of the
goal point, or with both the remaining path length within `GOAL_ALONG_DIST` and the cross-track
error within `GOAL_CTE_RADIUS`. A position past the end of the path (positive along the last
segment's tangent) and outside the lateral radius does not count.

<a id="trial_metrics.path_course"></a>

#### `path_course()`

Compass course of the path segment nearest a position (A19's classification heading).

```python
path_course(path, x, y) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `np.ndarray` | the points of the path, (M, 2) [m] |
| `x`, `y` | `float` | the position [m] |

**Returns** `float`

**Used by** [`perception`](#trial_metrics.perception)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L95), lines 95–100</sub>

```python
def path_course(path: np.ndarray, x: float, y: float) -> float:
    """Compass course of the path segment nearest a position (A19's classification heading)."""
    a, ab = path[:-1], path[1:] - path[:-1]
    t = np.clip(((np.array([x, y]) - a) * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    k = int(np.argmin(np.linalg.norm(np.array([x, y]) - (a + t[:, None] * ab), axis=1)))
    return float(np.degrees(np.arctan2(ab[k, 0], ab[k, 1])) % 360.0)
```

<a id="trial_metrics.reached_goal"></a>

#### `reached_goal()`

`ASVLidarEnv._reached_goal` at each position.

```python
reached_goal(path, goal, x, y) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `np.ndarray` | the points of the path, (M, 2) [m] |
| `goal` | `np.ndarray` | end of the path (x, y) [m] |
| `x`, `y` | `np.ndarray` | the positions [m] |

**Returns** `np.ndarray`

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L103"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 103–118 (16 lines)</summary>

```python
def reached_goal(path: np.ndarray, goal: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`ASVLidarEnv._reached_goal` at each position."""
    cte, _ = cc.path_frame(path, x, y)
    s, length = project(path, x, y)
    tangent = path[-1] - path[-2]
    tangent = tangent / max(np.linalg.norm(tangent), 1e-12)
    out = np.zeros(len(x), dtype=bool)
    for k in range(len(x)):
        if math.hypot(x[k] - goal[0], y[k] - goal[1]) <= cfg.GOAL_RADIUS:
            out[k] = True
            continue
        delta = np.array([x[k], y[k]]) - path[-1]
        if float(delta @ tangent) > 0.0 and float(np.linalg.norm(delta)) > cfg.GOAL_CTE_RADIUS:
            continue
        out[k] = (length - s[k]) <= cfg.GOAL_ALONG_DIST and abs(cte[k]) <= cfg.GOAL_CTE_RADIUS
    return out
```

</details>

### 4.3 One run's metrics

<a id="trial_metrics.scored_window"></a>

#### `scored_window()`

States the simulator scores (after the start, to the goal capture or the last decision under the policy) and the decisions whose actions led there.

```python
scored_window(run, goal_flags) -> tuple
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` |  | one logged run (`FieldRun`) |
| `goal_flags` | `np.ndarray` | at every decision, whether the goal is reached |

**Returns** `tuple`

**How it works**

The states the simulator scores run from the first state after the start to the goal capture or,
without a goal, to the last decision under the policy. The decisions whose actions led to those
states are returned as well. The goal test includes the state at the first decision not from the policy:
the bridge's goal stop is taken on that very state, which the policy still reached.

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L124), lines 124–135</sub>

```python
def scored_window(run, goal_flags: np.ndarray) -> tuple:
    """States the simulator scores (after the start, to the goal capture or the last decision
    under the policy) and the decisions whose actions led there."""
    span = run.policy_span()
    # The state at the first decision not from the policy was still reached under it: the
    # bridge's goal stop is taken on that very state (its zero command is that decision's).
    reach = min(span + 1, run.n)
    k_goal = int(np.argmax(goal_flags[:reach])) if goal_flags[:reach].any() else None
    end = k_goal if k_goal is not None else span - 1
    states = np.arange(1, end + 1) if end >= 1 else np.array([0])
    actions = np.arange(0, end if k_goal is not None else span)
    return states, actions, k_goal
```

<a id="trial_metrics.run_metrics"></a>

#### `run_metrics()`

The measures of one run, as for a simulated episode.

```python
run_metrics(inp) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |

**Returns** `Dict`

**How it works**

For each run:

- the own track at the decision times, the goal test, and the scored window;
- **clearances:** the hull to the panels and to the boundary at each scored state;
- **path following:** the RMS cross-track error, and the path efficiency (distance sailed over the
  path length);
- **speed:** mean and minimum;
- **rudder:**
  - the mean rudder rate, as the change of the rudder angle per decision;
  - saturation, the share of commands at or above the saturation threshold;
  - control effort, the sum of a0² × Δt;
  - reversals, sign changes between consecutive commands of at least 5 %;
- **geometric contacts**, reported beside the operator's outcome;
- **the stop:** its kind, reason and decision, and how many commands were sent;
- **`log_check`:** where the run sheet and the log disagree;
- the target and shadow metrics below.

**Used by** [`make_tables.main`](#make_tables.main), [`selftest.check_twins`](#selftest.check_twins), [`selftest.check_layer`](#selftest.check_layer), [`selftest.check_twins_by_session`](#selftest.check_twins_by_session)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L138"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 138–196 (59 lines)</summary>

```python
def run_metrics(inp: TrialInputs) -> Dict:
    run, sheet = inp.run, inp.sheet
    own = tio.own_track(run, inp.own_gt)
    times = run.t
    ox, oy, oh, ou = own.at(times)
    goal_flags = reached_goal(run.path, run.goal, ox, oy)
    states, acts, k_goal = scored_window(run, goal_flags)
    hulls = {k: own_hull(ox[k], oy[k], oh[k]) for k in states}
    panels = [[tuple(map(float, p)) for p in poly] for poly in run.panels]
    obs_clear = [pm.min_obstacle_clearance(hulls[k], panels) for k in states] if panels else []
    bnd_clear = [boundary_clearance(hulls[k], run.boundary) for k in states]
    cte, _ = cc.path_frame(run.path, ox[states], oy[states])
    span = run.policy_span()
    a0 = np.clip(run.action[acts, 0], -1.0, 1.0)
    rud = run.rudder_pct[acts]
    big = np.abs(rud) >= REVERSAL_MIN_PCT
    reversals = int(np.sum(big[1:] & big[:-1] & (np.sign(rud[1:]) != np.sign(rud[:-1]))))
    last = int(states[-1])
    length = pm._polyline_length(np.stack([ox[:last + 1], oy[:last + 1]], axis=1))
    path_len = pm._polyline_length(run.path)
    row = {
        "run_id": run.run_id, "scenario_id": sheet.get("scenario_id", ""), "family": sheet["family"],
        "encounter": sheet["encounter"], "layout": sheet["layout"], "repeat": sheet.get("repeat", ""),
        "valid": bool(sheet["valid"]), "outcome": sheet["outcome"], "decisions": run.n,
        "pauses": run.pauses, "start_press_s": run.start_press_s, "policy_decisions": span, "operator_stop": run.stop_kind == "operator",
        "bridge_stop": run.stop_kind,
        "safety": run.safety_mode, "pose_source": run.pose_source,
        "auto_stop_reason": str((run.auto_stop or {}).get("reason") or ""),
        "auto_stop_decision": run.auto_stop_k if run.auto_stop_k is not None else -1,
        "commands_sent": int(np.sum(run.sent)), "no_send": run.no_send,
        "scored_states": len(states),
        "command_p99_s": (float(np.nanpercentile(run.command_latency, 99))
                          if np.any(np.isfinite(run.command_latency)) else float("nan")),
        "duration_s": float(times[-1]),
        "goal_geometric": k_goal is not None,
        "completion_time_s": float(times[k_goal]) if k_goal is not None else float("nan"),
        "min_obstacle_clearance": float(np.min(obs_clear)) if obs_clear else float("nan"),
        "min_boundary_clearance": float(np.min(bnd_clear)),
        "rms_cte": float(np.sqrt(np.mean(np.square(cte)))),
        "path_length_m": length,
        "path_efficiency": length / path_len if path_len > 1e-6 else float("nan"),
        "mean_speed": float(np.mean(ou[states])),
        "min_speed": float(np.min(ou[states])),
        "mean_abs_rudder_rate": (float(np.mean(np.abs(np.diff(a0 * pm.MAX_RUD_ANGLE)))) / DT
                                 if len(a0) > 1 else 0.0),
        "rudder_saturation_fraction": float(np.mean(np.abs(a0) >= pm.SATURATION_THRESHOLD)) if len(a0) else float("nan"),
        "control_effort": float(np.sum(np.square(a0)) * DT),
        "rudder_reversals": reversals,
        "own_track_source": "ground truth" if inp.own_gt is not None else "registered pose",
    }
    row["contact_panel_geometric"] = bool(obs_clear) and row["min_obstacle_clearance"] <= 0.0
    row["contact_boundary_geometric"] = row["min_boundary_clearance"] <= 0.0
    row.update(target_metrics(inp, ox, oy, oh, states))
    contacts = [kind for kind in ("panel", "boundary", "target") if row[f"contact_{kind}_geometric"]]
    layer_stop = run.stop_kind == "layer"
    row["log_check"] = log_check(sheet["outcome"], run.stop_kind, k_goal is not None, run.no_send, contacts,
                                 layer_stop, paused=bool(run.pauses))
    row.update(shadow_metrics(inp))
    return row
```

</details>

<a id="trial_metrics.log_check"></a>

#### `log_check()`

Where the run sheet's outcome and the bridge log disagree ("" when they do not).

```python
log_check(
    outcome, stop_kind, goal_geometric, no_send, contacts=(), layer_stop=False, paused=False) -> str
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `outcome` | `str` |  | outcome in the run sheet |
| `stop_kind` | `str` |  | how the bridge ended the run |
| `goal_geometric` | `bool` |  | the logged pose passed the goal test |
| `no_send` | `bool` |  | no command reached the vessel |
| `contacts` | `List[str]` | `()` | what the hull touched: `panel`, `boundary` or `target` |
| `layer_stop` | `bool` | `False` | the safety layer, in control, stopped the vessel for good |
| `paused` | `bool` | `False` | the operator paused the run with SPACE |

**Returns** `str`

**How it works**

The run sheet's outcome stays the reported one. `log_check` lists contradictions for the operator to
resolve, for example a goal in the sheet for a run the bridge ended on a lost pose, or `auto_stop` in the sheet
for a run without an automatic stop in its log, or any outcome but `layer_stop` for a run that a safety layer
in control has stopped.

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L202"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 202–232 (31 lines)</summary>

```python
def log_check(outcome: str, stop_kind: str, goal_geometric: bool, no_send: bool,
              contacts: List[str] = (), layer_stop: bool = False, paused: bool = False) -> str:
    """Where the run sheet's outcome and the bridge log disagree ("" when they do not).  The
    sheet's outcome stays the reported one; this flags the run for the operator's notes.
    `contacts`: the geometric contacts of the scored states ("panel", "boundary", "target");
    `layer_stop`: the safety layer, in control, committed to a stop; `paused`: the operator paused the run."""
    notes = []
    if paused:
        notes.append("paused by the operator: kept, counted as not valid")
    if no_send:
        notes.append("no command reached the vessel (--no-send)")
    if stop_kind == "goal" and outcome != "goal":
        notes.append(f"the bridge stopped at the goal, the sheet says {outcome}")
    if outcome == "goal" and stop_kind in BRIDGE_FAULT_STOPS:
        notes.append(f"the sheet says goal, the bridge stopped on '{stop_kind}'")
    if outcome == "goal" and not goal_geometric:
        notes.append("the sheet says goal, the logged pose never passes the goal test")
    if outcome == "auto_stop" and stop_kind not in BRIDGE_FAULT_STOPS:
        notes.append("the sheet says auto_stop, the log has no automatic stop other than at the goal")
    if layer_stop and outcome != "layer_stop":
        notes.append(f"the safety layer stopped the vessel, the sheet says {outcome}")
    if outcome == "layer_stop" and not layer_stop:
        notes.append("the sheet says layer_stop, the log has no stop by a safety layer in control")
    if outcome == "timeout" and stop_kind in BRIDGE_FAULT_STOPS:
        notes.append(f"the bridge stopped on '{stop_kind}', the sheet says timeout")
    if outcome in ("timeout", "operator_stop", "auto_stop", "layer_stop") and goal_geometric:
        notes.append(f"the logged pose passes the goal test, the sheet says {outcome}")
    for kind in contacts:
        if outcome != f"contact_{kind}":
            notes.append(f"geometric {kind} contact on the scored states, the sheet says {outcome}")
    return "; ".join(notes)
```

</details>

<a id="trial_metrics.target_metrics"></a>

#### `target_metrics()`

Closest distance to the target, contact with it, and how much of the run its track covers.

```python
target_metrics(inp, ox, oy, oh, states) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |
| `ox`, `oy`, `oh` |  | own position [m] and heading [deg] at the decisions |
| `states` |  | the decisions to score |

**Returns** `Dict`

**How it works**

With a target track:

- the closest range and its time;
- the smallest hull-to-hull clearance, using the target's traced outline;
- whether there was a contact;
- how much of the run the target track covers.

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L235"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 235–250 (16 lines)</summary>

```python
def target_metrics(inp: TrialInputs, ox, oy, oh, states) -> Dict:
    nan = float("nan")
    out = {"min_target_range": nan, "t_closest_s": nan, "min_target_clearance": nan,
           "contact_target_geometric": False, "target_truth_coverage": nan}
    if inp.target is None:
        return out
    run = inp.run
    tx, ty, th, _ = inp.target.at(run.t)
    rng = np.hypot(tx - ox, ty - oy)
    k = int(states[int(np.argmin(rng[states]))])
    clear = [pm.polygon_distance(own_hull(ox[i], oy[i], oh[i]), tgt.hull_polygon(tx[i], ty[i], th[i]))
             for i in states]
    out.update(min_target_range=float(rng[k]), t_closest_s=float(run.t[k]),
               min_target_clearance=float(np.min(clear)), contact_target_geometric=bool(np.min(clear) <= 0.0),
               target_truth_coverage=float(np.mean(inp.target.covers(run.t))))
    return out
```

</details>

<a id="trial_metrics.shadow_metrics"></a>

#### `shadow_metrics()`

The layer's interventions, would-be ones in shadow (C-20), reported apart from the policy.

```python
shadow_metrics(inp) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |

**Returns** `Dict`

**How it works**

From the layer's records, up to and including the first decision stopped by the operator or the bridge.
What the layer makes of the coast after the goal is not counted.

- how often it would have changed the command, and its reasons;
- its brake requests;
- whether, and when, it would have committed to a stop.

**Used by** [`run_metrics`](#trial_metrics.run_metrics)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L253"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 253–267 (15 lines)</summary>

```python
def shadow_metrics(inp: TrialInputs) -> Dict:
    """The layer's interventions, would-be ones in shadow (C-20), reported apart from the policy.
    Up to the operator's or the bridge's stop: what the layer makes of the vessel's coast after the
    goal, or of its handling by radio control, says nothing about the policy."""
    run = inp.run
    recs = [(k, r) for k, r in enumerate(run.shadow[:run.bridge_stop_k() + 1]) if r]
    whys = Counter(str(r.get("why", "")) for _, r in recs if r.get("changed"))
    committed = run.layer_stop_k()
    changed = sum(bool(r.get("changed")) for _, r in recs)
    return {"shadow_decisions": len(recs), "shadow_would_change": changed,
            "shadow_would_change_rate": changed / len(recs) if recs else float("nan"),
            "shadow_brake_requests": sum(bool(r.get("brake")) for _, r in recs),
            "shadow_stop_committed": committed is not None,
            "shadow_stop_time_s": float(run.t[committed]) if committed is not None else float("nan"),
            "shadow_change_reasons": "; ".join(f"{w} {n}" for w, n in whys.most_common())}
```

</details>

### 4.4 Encounter behaviour and C-16

<a id="trial_metrics.encounter_behaviour"></a>

#### `encounter_behaviour()`

How the vessel behaved towards the target, by the rules of the simulator's checks.

```python
encounter_behaviour(inp) -> Optional[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |

**Returns** `Optional[Dict]`

**How it works**

1. The own track and the target track are put on a uniform 0.5 s grid up to the end of the policy's
   span, with each grid point's engagement taken from the nearest decision.
2. **The rule conditions** come from the simulator's own `colregs_compliance.episode`, fed these
   tracks, so the field is judged by the identical code.
3. Extras for table F2:
   - the time from engagement to the first alteration (the first lateral departure of at least
     `LATERAL_M` beyond the position at engagement);
   - the largest course alteration, as the course over ground across `COG_STEPS` against the path
     bearing;
   - the speed at engagement, and the speed reduction to the closest approach.
4. **Closest approach reached without a stop:** the minimum true range over the whole log lies
   before its end and inside the policy's span, so neither the operator nor the bridge had stopped the
   run. Only such runs count for C-16.

**Used by** [`make_tables.main`](#make_tables.main), [`selftest.check_rules`](#selftest.check_rules)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L273"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 273–321 (49 lines)</summary>

```python
def encounter_behaviour(inp: TrialInputs) -> Optional[Dict]:
    run, sheet = inp.run, inp.sheet
    cls, side = tio.ENCOUNTER_CLASS[sheet["encounter"]]
    if cls == "no_target" or inp.target is None:
        return None
    span = run.policy_span()
    grid = tio.uniform_grid(run, end=run.t[span - 1])
    own = tio.own_track(run, inp.own_gt)
    ox, oy, oh, ou = own.at(grid)
    tx, ty, th, _ = inp.target.at(grid)
    dec = tio.nearest_decision(run, grid)
    engaged = np.array([any(bool(c.get("engaged")) for c in run.contexts[i].values()) for i in dec])
    tr = {"own_x": ox, "own_y": oy, "own_h": oh, "own_u": ou, "tgt_x": tx, "tgt_y": ty, "tgt_h": th,
          "engaged": engaged, "path": run.path}
    row = {"class": cls, "crossing_side": side, "outcome": tio.SIM_OUTCOME[sheet["outcome"]],
           "variant": "FIX", "test_id": run.run_id}
    out = dict(cc.episode(row, tr))
    out["run_id"] = out.pop("test_id")

    # Extras for F2: when and how far the first alteration went, and the speed reduction.
    rng = np.hypot(tx - ox, ty - oy)
    k_cpa = int(np.argmin(rng))
    k0 = min(int(np.argmax(engaged)) if engaged.any() else 0, k_cpa)
    y_own, bear = cc.path_frame(run.path, ox, oy)
    hi, lo = max(y_own[k0], 0.0), min(y_own[k0], 0.0)
    depart = np.maximum(np.maximum(y_own - hi, lo - y_own), 0.0)
    first = next((k for k in range(k0, k_cpa + 1) if depart[k] >= cc.LATERAL_M), None)
    cog_dev = []
    for k in range(max(k0, cc.COG_STEPS), k_cpa + 1):
        dx, dy = ox[k] - ox[k - cc.COG_STEPS], oy[k] - oy[k - cc.COG_STEPS]
        if math.hypot(dx, dy) > 0.05:
            cog_dev.append(abs(float(tio.wrap180(math.degrees(math.atan2(dx, dy)) - bear[k]))))
    # Reached without a stop (the operator's or the bridge's automatic one): the minimum over the
    # whole logged run (target truth after a stop included) lies inside the policy's span and
    # before the end of the log.
    full = tio.own_track(run, inp.own_gt)
    gx, gy, _, _ = full.at(run.t)
    fx, fy, _, _ = inp.target.at(run.t)
    k_min_full = int(np.argmin(np.hypot(fx - gx, fy - gy)))
    reached = (k_min_full < run.n - 1) and (k_min_full < span)
    out.update(engaged_ever=bool(engaged.any()), engagement_time_s=float(k0 * DT) if engaged.any() else float("nan"),
               first_alteration_after_engagement_s=float((first - k0) * DT) if first is not None else float("nan"),
               max_course_alteration_deg=float(max(cog_dev)) if cog_dev else float("nan"),
               speed_at_engagement=float(ou[k0]),
               speed_reduction_mps=float(ou[k0] - np.min(ou[k0:k_cpa + 1])),
               reached_cpa_without_stop=bool(reached), bridge_stop=run.stop_kind,
               encounter=sheet["encounter"], family=sheet["family"],
               layout=sheet["layout"], valid=bool(sheet["valid"]), outcome=sheet["outcome"])
    return out
```

</details>

<a id="trial_metrics.c16_verdict"></a>

#### `c16_verdict()`

C-16: in each core encounter type of family B, at least 2 of the runs that reach the closest approach without a stop pass the rule conditions (registered with 3 runs per type).

```python
c16_verdict(behaviour_rows) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `behaviour_rows` | `List[Dict]` | results of `encounter_behaviour()` |

**Returns** `Dict`

**How it works**

For each of the four core encounter types, among the valid family B runs that reached the closest
approach without a stop: the type is met when at least 2 pass the rule conditions. The claim is met
when all four types are.

**Used by** [`make_tables.main`](#make_tables.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L324), lines 324–335</sub>

```python
def c16_verdict(behaviour_rows: List[Dict]) -> Dict:
    """C-16: in each core encounter type of family B, at least 2 of the runs that reach the
    closest approach without a stop pass the rule conditions (registered with 3 runs
    per type)."""
    per = {}
    for enc_type in tio.CORE_ENCOUNTERS:
        rows = [r for r in behaviour_rows if r["family"] == "B" and r["encounter"] == enc_type and r["valid"]]
        eligible = [r for r in rows if r["reached_cpa_without_stop"]]
        passes = sum(1 for r in eligible if r.get("rule_compliant") == 1.0)
        per[enc_type] = {"runs": len(rows), "eligible": len(eligible), "pass": passes, "met": passes >= 2}
    return {"per_type": per, "met": all(v["met"] for v in per.values()),
            "rule": "at least 2 eligible runs pass in each of the four core types"}
```

### 4.5 Perception on the water (F5)

<a id="trial_metrics.perception"></a>

#### `perception()`

How well the target was detected and tracked.

```python
perception(inp) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |

**Returns** `Dict`

**How it works**

At each decision:

1. **In scan:** the target's true position is covered by its track, inside the boundary and within
   the LiDAR range. The first such decision is when it entered the scan.
2. **Association:** among the dynamic tracks, the nearest to the true target position, if within
   the pairing radius, is the target track. Every other dynamic track is a **phantom**. Phantoms
   are counted over family A runs, and over the decisions before the target enters the scan.
3. For the target track:
   - its position error;
   - its heading error, when both it and the target move at 0.1 m/s or more;
   - **classification agreement:** the class of its engaged encounter context against the class the
     simulator's classifier gives on the true geometry (own course taken as the path's, decision
     A19). Engaged decisions whose true geometry has no class are counted apart.

The results are the confirmation delay, the share of in-scan decisions tracked, the position and
heading errors, the agreement, and the phantom share.

**Used by** [`make_tables.main`](#make_tables.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/trial_metrics.py#L341"><code>field_deployment/DYNAMIC/trial_analysis/trial_metrics.py</code></a>, lines 341–400 (60 lines)</summary>

```python
def perception(inp: TrialInputs) -> Dict:
    run, sheet = inp.run, inp.sheet
    own = tio.own_track(run, inp.own_gt)
    ox, oy, oh, ou = own.at(run.t)
    poly = [tuple(map(float, p)) for p in run.boundary]
    has_target = inp.target is not None and sheet["encounter"] != "none"
    if has_target:
        tx, ty, th, ts = inp.target.at(run.t)
        covered = inp.target.covers(run.t)
        inside = br.points_in_polygon(np.asarray(tx), np.asarray(ty), poly)
        in_scan = covered & inside & (np.hypot(tx - ox, ty - oy) <= float(cfg.LIDAR_RANGE))
        k_enter = int(np.argmax(in_scan)) if in_scan.any() else None
    else:
        in_scan, k_enter = np.zeros(run.n, dtype=bool), None
    phantom, eligible, assoc_k, pos_err, head_err, agree, truth_none = [], [], [], [], [], [], 0
    for k in range(run.n):
        moving = [t for t in run.tracks[k] if t.get("dynamic")]
        target_track = None
        if has_target and in_scan[k] and moving:
            d = [math.hypot(t["position"][0] - tx[k], t["position"][1] - ty[k]) for t in moving]
            j = int(np.argmin(d))
            if d[j] <= ASSOC_GATE_M:
                target_track = moving[j]
        others = [t for t in moving if t is not target_track]
        is_eligible = sheet["family"] == "A" or not has_target or (k_enter is None or k < k_enter)
        if is_eligible:
            eligible.append(k)
            phantom.append(bool(others))
        if target_track is None:
            continue
        if target_track.get("confirmed"):
            assoc_k.append(k)
        pos_err.append(math.hypot(target_track["position"][0] - tx[k], target_track["position"][1] - ty[k]))
        if ts[k] >= TRACK_HEADING_MIN_SPEED and float(target_track.get("speed") or 0.0) >= TRACK_HEADING_MIN_SPEED:
            head_err.append(abs(float(tio.wrap180(float(target_track["course_deg"]) - th[k]))))
        ctx = run.contexts[k].get(str(target_track["id"]))
        if ctx and ctx.get("engaged"):
            truth = enc.classify((ox[k], oy[k]), path_course(run.path, ox[k], oy[k]), ou[k],
                                 (tx[k], ty[k]), th[k], ts[k])
            if truth == enc.NONE:
                truth_none += 1
            else:
                agree.append(str(ctx.get("cls")) == str(truth))
    nan = float("nan")
    delay = (float(run.t[assoc_k[0]] - run.t[k_enter]) if (k_enter is not None and assoc_k) else nan)
    return {"run_id": run.run_id, "family": sheet["family"], "encounter": sheet["encounter"],
            "layout": sheet["layout"], "valid": bool(sheet["valid"]), "safety": run.safety_mode,
            "pose_source": run.pose_source,
            "target_entered_scan_s": float(run.t[k_enter]) if k_enter is not None else nan,
            "track_confirmation_delay_s": delay,
            "target_tracked_share": (len(assoc_k) / int(in_scan.sum())) if in_scan.any() else nan,
            "track_position_error_median_m": float(np.median(pos_err)) if pos_err else nan,
            "track_position_error_p90_m": float(np.percentile(pos_err, 90)) if pos_err else nan,
            "track_heading_error_median_deg": float(np.median(head_err)) if head_err else nan,
            "classification_agreement": float(np.mean(agree)) if agree else nan,
            "classification_decisions": len(agree),
            "engaged_truth_none_decisions": truth_none,
            "phantom_eligible_decisions": len(eligible),
            "phantom_share": float(np.mean(phantom)) if phantom else nan,
            "decisions_with_moving_track": float(np.mean([any(t.get("dynamic") for t in tr) for tr in run.tracks]))}
```

</details>

---

## 5. `twin.py`: the closed-loop twin of each run

### 5.1 Purpose

Each field run is re-simulated in the simulator that evaluated the policy, as a "twin":

- the same scenario (rebuilt from the bridge's header and checked against the logged path);
- the own ship started at the logged pose and speed;
- the target moved along its **measured** track;
- the same frozen policy with the layer off;
- the simulator's sensor models with 10 noise seeds;
- the plant: the training model, and the session-1 calibrated fit, both without randomisation and
  sharing their seeds, so the two twins differ only in their parameters.

Comparing the field run with its twins shows how much of any difference is due to the vessel model
(claim C-18, closed loop).

### 5.2 Code

The seeds start at 910,000, a block no other evaluation uses. The compared metrics are listed.

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L44), lines 44–50</sub>

```python
tiers = tio.load_module("tiers_common", tio.SIM_ROOT / "tools" / "tiers" / "common.py")

TWIN_SEED_BASE = 910_000      # no other set draws from this block
DEFAULT_SEEDS = 10
COMPARED_METRICS = ("min_target_range", "min_target_clearance", "min_obstacle_clearance", "min_boundary_clearance",
                    "rms_cte", "path_efficiency", "mean_speed", "min_speed", "completion_time_s",
                    "mean_abs_rudder_rate")
```

**`ScriptedTarget` and `scripted_target`**

A target whose `step` ignores any behaviour model and places itself on the measured track at the
current time.

<a id="twin.ScriptedTarget"></a>

#### `class ScriptedTarget`

A target that follows a measured track instead of a behaviour model.

**Used by** [`scripted_target`](#twin.scripted_target)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L56), lines 56–65</sub>

```python
class ScriptedTarget(tgtmod.Target):
    """A target that follows a measured track instead of a behaviour model."""

    def step(self, dt: float, *, own=None) -> None:
        self._t += float(dt)
        self.place(self._t)

    def place(self, t: float) -> None:
        x, y, h, s = self._script.at(np.array([t]))
        self.x, self.y, self.heading, self.speed = float(x[0]), float(y[0]), float(h[0]) % 360.0, float(s[0])
```

<a id="twin.scripted_target"></a>

#### `scripted_target()`

Make a simulated target that repeats a measured track.

```python
scripted_target(track, encounter_class) -> ScriptedTarget
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `track` | `tio.Track` | the measured track (`Track`) |
| `encounter_class` | `str` | encounter type of the run |

**Returns** `ScriptedTarget`

**Used by** `TwinEnv._load_generated`

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L68), lines 68–73</sub>

```python
def scripted_target(track: tio.Track, encounter_class: str) -> ScriptedTarget:
    target = ScriptedTarget(0.0, 0.0, 0.0, 0.0, behaviour=tgtmod.T_CV, encounter_class=encounter_class,
                            confined=False)
    target._script = track
    target.place(0.0)
    return target
```

<a id="twin.TwinEnv"></a>

#### `class TwinEnv`

`ASVLidarEnv` with a scripted target, a supplied start and fixed plant parameters.

```python
class TwinEnv(params=None, randomised=False, **kwargs)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, float]]` | `None` | model parameters by name; None takes the identified ones |
| `randomised` | `bool` | `False` | draw a random vessel for each seed |
| `**kwargs` |  |  | further options of the environment |

**How it works**

A subclass of the environment, so nothing in the simulator's own code changes:

- fixed plant parameters (or the training randomisation, for the self-test);
- the scripted target installed after the scenario loads;
- the own ship placed at the twin's start pose and surge, both in the environment's variables and
  in the vessel model's state vector.

**Used by** `_env`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L76"><code>field_deployment/DYNAMIC/trial_analysis/twin.py</code></a>, lines 76–101 (26 lines)</summary>

```python
class TwinEnv(ASVLidarEnv):
    """`ASVLidarEnv` with a scripted target, a supplied start and fixed plant parameters."""

    def __init__(self, *, params: Optional[Dict[str, float]] = None, randomised: bool = False, **kwargs) -> None:
        super().__init__(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0,
                         vessel_randomisation=(pb.cfg.VESSEL_RANDOMISATION_SCALE if randomised else None), **kwargs)
        self.twin_params = dict(params) if params is not None else None
        self.twin_target: Optional[tio.Track] = None
        self.twin_class = "null"
        self.twin_start: Optional[Tuple[float, float, float, float]] = None
        if self.twin_params is not None:
            self.model.set_params(self.twin_params)

    def _load_generated(self, built=None, _depth: int = 0) -> None:
        super()._load_generated(built, _depth)
        self.targets = [] if self.twin_target is None else [scripted_target(self.twin_target, self.twin_class)]

    def _apply_initial_conditions(self, options: dict) -> None:
        super()._apply_initial_conditions(options)
        if self.twin_start is None:
            return
        x, y, h, u = self.twin_start
        self.asv_x, self.asv_y, self.asv_h = float(x), float(y), float(h) % 360.0
        self.model._s[3, 0] = math.radians(self.asv_h)
        self.start_speed = self.u_body = max(0.0, float(u))
        self.model._s[0, 0] = self.u_body
```

</details>

<a id="twin.bridge_scenario"></a>

#### `bridge_scenario()`

The scenario the bridge used, from its log.

```python
bridge_scenario(header)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `header` | `Dict` | first line of the run's log |

**Returns** the scenario

**How it works**

Rebuilds the scenario the bridge ran from the options in its header: a named set-up, a test case, a
layout, a July case, or the logged start and goal.

**Used by** `_twin_job`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L107"><code>field_deployment/DYNAMIC/trial_analysis/twin.py</code></a>, lines 107–129 (23 lines)</summary>

```python
def bridge_scenario(header: Dict):
    args = header.get("args") or {}
    geo = header["geometry"]
    if args.get("scenario"):
        import setups
        built = setups.load(args["scenario"])["built"]
    elif args.get("case"):
        built, _ = pb.load_test_case(args["case"])
    elif args.get("layout"):
        built = pb.layout_scenario(args["layout"])
    elif args.get("test_case") is not None:
        sys.path.insert(0, os.path.join(pb.HERE, "..", "STATIC"))   # the July bridge's test cases
        try:
            from test_run import TestCase  # pyright: ignore[reportMissingImports] (../STATIC/, on the path above)
        finally:
            sys.path.pop(0)
        case = TestCase()
        sx, sy, gx, gy = case.position(test_case=int(args["test_case"]))
        built = pb.field_scenario((sx, sy), (gx, gy), panels=case.obstacles(test_case=int(args["test_case"])),
                                  case_id=f"test_run-{args['test_case']}")
    else:
        built = pb.field_scenario(geo["start"], geo["goal"], panels=geo.get("panels") or [], case_id="leg")
    return built
```

</details>

<a id="twin.twin_spec"></a>

#### `twin_spec()`

What is needed to simulate a run again.

```python
twin_spec(inp) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inp` | `tio.TrialInputs` | one run with its run-sheet row and measured tracks (`TrialInputs`) |

**Returns** `Dict`

**How it works**

The twin's inputs: the start pose and speed, the encounter class, the target track, and the logged
path and boundary for the check. The start speed is the ground speed of the own track, not the bridge's
logged estimate, which is zero at the first decision because no pose window exists yet.

**Used by** [`selftest.check_twins`](#selftest.check_twins), [`main`](#twin.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L132), lines 132–141</sub>

```python
def twin_spec(inp: tio.TrialInputs) -> Dict:
    run = inp.run
    own = tio.own_track(run, inp.own_gt)
    # The start speed is the own track's ground speed (trial_io.ground_speed), not the bridge's
    # logged estimate: that is zero at the first decision (no window yet), and before 2026-12-23
    # it was at times a 20 ms pose difference (FIELD_CODE_REVIEW_2026-12-23.md, A7).
    x, y, h, u = (float(v[0]) for v in own.at([0.0]))
    cls = tio.ENCOUNTER_CLASS[inp.sheet["encounter"]][0]
    return {"run_id": run.run_id, "header": run.header, "start": (x, y, h, u), "class": cls,
            "target": None if inp.target is None else inp.target, "path": run.path, "boundary": run.boundary}
```

Worker-process functions:

- `_init` loads the policy once per process, with one thread, and applies any constant overrides
  recorded with the model.
- `_env` keeps one environment per plant.
- `_twin_job` runs one episode through `tiers.common.run_episode`, the same function as the test-set
  runs, so every metric and trajectory is computed identically. It checks that the rebuilt path
  equals the logged one within 0.1 mm.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L147"><code>field_deployment/DYNAMIC/trial_analysis/twin.py</code></a>, lines 147–178 (32 lines)</summary>

```python
_W: Dict = {}


def _init(model_path: str) -> None:
    import torch
    torch.set_num_threads(1)
    _W["model"] = tiers.load_model(model_path)
    run_cfg = Path(model_path).parent / "config.json"
    if run_cfg.exists():
        for name, value in (json.loads(run_cfg.read_text()).get("constant_overrides") or {}).items():
            setattr(pb.cfg, name, value)
    _W["envs"] = {}


def _env(name: str, params: Optional[Dict], randomised: bool) -> TwinEnv:
    key = (name, randomised)
    if key not in _W["envs"]:
        _W["envs"][key] = TwinEnv(params=params, randomised=randomised)
    return _W["envs"][key]


def _twin_job(job) -> Dict:
    spec, name, params, seed, randomised = job
    env = _env(name, params, randomised)
    env.twin_target, env.twin_class, env.twin_start = spec["target"], spec["class"], spec["start"]
    built = bridge_scenario(spec["header"])
    row = tiers.run_episode(env, built, seed, "model", _W["model"], keep_traj=True)
    path = np.asarray(env.path.points, dtype=float)
    if path.shape != spec["path"].shape or np.max(np.abs(path - spec["path"])) > 1e-4:
        raise ValueError(f"{spec['run_id']}: the rebuilt scenario's path differs from the logged one")
    row.update(run_id=spec["run_id"], twin_model=name, seed=seed)
    return row
```

</details>

**`load_params`, `run_twins` and `save`**

One job per run, plant and seed, run in a process pool. The results are saved per run and plant as a
CSV of metrics and a compressed file of trajectories.

<a id="twin.load_params"></a>

#### `load_params()`

Read model parameters from a file.

```python
load_params(path) -> Optional[Dict[str, float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Optional[str]` | the file (`.json`), or None |

**Returns** `Optional[Dict[str, float]]`

**Raises** `ValueError`

**Used by** [`main`](#twin.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L181), lines 181–189</sub>

```python
def load_params(path: Optional[str]) -> Optional[Dict[str, float]]:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    params = data.get("params", data)
    missing = [k for k in shipmod.IDENTIFIED if k not in params]
    if missing:
        raise ValueError(f"{path}: parameters missing: {missing}")
    return {k: float(params[k]) for k in shipmod.IDENTIFIED}
```

<a id="twin.run_twins"></a>

#### `run_twins()`

Simulate every run again, with every model and seed.

```python
run_twins(specs, models, seeds, model_path, processes=1, randomised=False) -> List[Dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `specs` | `List[Dict]` |  | results of `twin_spec()` |
| `models` | `Dict[str, Optional[Dict]]` |  | model parameters by model name |
| `seeds` | `List[int]` |  | seeds of the simulated runs |
| `model_path` | `str` |  | file of the trained policy (`.zip`) |
| `processes` | `int` | `1` | number of parallel processes |
| `randomised` | `bool` | `False` | draw a random vessel for each seed |

**Returns** `List[Dict]`

**Used by** [`main`](#twin.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L192), lines 192–200</sub>

```python
def run_twins(specs: List[Dict], *, models: Dict[str, Optional[Dict]], seeds: List[int], model_path: str,
              processes: int = 1, randomised: bool = False) -> List[Dict]:
    jobs = [(spec, name, params, seed, randomised) for spec in specs for name, params in models.items()
            for seed in seeds]
    if processes <= 1:
        _init(model_path)
        return [_twin_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=processes, initializer=_init, initargs=(model_path,)) as pool:
        return list(pool.map(_twin_job, jobs, chunksize=1))
```

<a id="twin.save"></a>

#### `save()`

Write the results, one folder per run.

```python
save(rows, out_dir) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rows` | `List[Dict]` | one dictionary per run |
| `out_dir` | `Path` | folder of the results |

**Used by** [`main`](#twin.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/twin.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L203), lines 203–214</sub>

```python
def save(rows: List[Dict], out_dir: Path) -> None:
    import pandas as pd
    by: Dict[Tuple[str, str], List[Dict]] = {}
    for r in rows:
        by.setdefault((r["run_id"], r["twin_model"]), []).append(r)
    for (run_id, name), group in by.items():
        folder = out_dir / run_id
        folder.mkdir(parents=True, exist_ok=True)
        trajs = {r["seed"]: r.pop("_traj") for r in group if "_traj" in r}
        pd.DataFrame(group).to_csv(folder / f"twins_{name}.csv", index=False)
        np.savez_compressed(folder / f"traj_{name}.npz",
                            **{f"{seed}|{k}": v for seed, tr in trajs.items() for k, v in tr.items()})
```

<a id="twin.compare"></a>

#### `compare()`

Field against one model's twins: outcome agreement and each metric's percentile.

```python
compare(field, twins) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `field` | `Dict` | the measures of the field run |
| `twins` | `List[Dict]` | the measures of its simulated runs |

**Returns** `Dict`

**How it works**

The field run against its twins:

- the twins' goal share, with "twin success" meaning at least half reach the goal;
- whether that agrees with the field outcome;
- for each metric, the field value's **percentile** among the twins (ties counted half) and its
  difference from their median.

**Used by** `make_tables.f3`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L217"><code>field_deployment/DYNAMIC/trial_analysis/twin.py</code></a>, lines 217–234 (18 lines)</summary>

```python
def compare(field: Dict, twins: List[Dict]) -> Dict:
    """Field against one model's twins: outcome agreement and each metric's percentile."""
    goals = [t["outcome"] == "goal" for t in twins]
    twin_goal_share = float(np.mean(goals)) if goals else float("nan")
    out = {"twin_runs": len(twins), "twin_goal_share": twin_goal_share,
           "twin_success": bool(twin_goal_share >= 0.5) if goals else None,
           "field_success": field["outcome"] == "goal"}
    out["outcome_agrees"] = (out["twin_success"] == out["field_success"]) if goals else None
    for m in COMPARED_METRICS:
        f = field.get(m, float("nan"))
        v = np.array([t.get(m, np.nan) for t in twins], dtype=float)
        v = v[np.isfinite(v)]
        if not np.isfinite(f) or len(v) == 0:
            out[f"{m}_pct"] = out[f"{m}_minus_median"] = float("nan")
            continue
        out[f"{m}_pct"] = float(100.0 * (np.mean(v < f) + 0.5 * np.mean(v == f)))
        out[f"{m}_minus_median"] = float(f - np.median(v))
    return out
```

</details>

<a id="twin.main"></a>

#### `main()`

Simulate every run of a session again, and write the comparison.

```python
main() -> int
```

**Returns** `int`

**Raises** `SystemExit`

**How it works**

Runs the twins of every valid run of one session (or the listed ones), except those with the safety layer
in control. It refuses any policy file other than the
deployed one.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/twin.py#L237"><code>field_deployment/DYNAMIC/trial_analysis/twin.py</code></a>, lines 237–263 (27 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--calibrated", help="parameter JSON of the session-1 fit (keys of ship.IDENTIFIED)")
    ap.add_argument("--processes", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--runs", help="comma-separated run ids (default: every valid run not under a safety layer in control)")
    ap.add_argument("--model", default=pb.DEFAULT_MODEL)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    # A run with the safety layer in control is in no table with twins (make_tables.py, F6).
    inputs = [i for i in tio.load_session(args.session_dir) if i.sheet["valid"] and i.run.safety_mode != "active"]
    if args.runs:
        wanted = set(args.runs.split(","))
        inputs = [i for i in inputs if i.run.run_id in wanted]
    if pb.sha256_file(args.model) != pb.EXPECTED_MODEL_SHA256:
        raise SystemExit("the policy file is not the deployed policy")
    models = {"training": None}
    if args.calibrated:
        models["calibrated"] = load_params(args.calibrated)
    seeds = [TWIN_SEED_BASE + i for i in range(args.seeds)]
    rows = run_twins([twin_spec(i) for i in inputs], models=models, seeds=seeds, model_path=args.model,
                     processes=args.processes)
    out = args.out or (args.session_dir / "analysis" / "twins")
    save(rows, out)
    print(f"{len(rows)} twin episodes for {len(inputs)} runs -> {out}")
    return 0
```

</details>

---

## 6. `open_loop.py`: logged commands through the vessel models

### 6.1 Purpose

The **open-loop** test of C-18: the logged command sequence (rudder and rpm, each held until the
next) drives each vessel model with no feedback. The predicted heading and position are compared
with the measured ones. The state is reset to the measurement every H seconds (H = 1, 2, 3, 5,
10 s), and once at the start for the free run, so the error is reported against the prediction
horizon. The calibrated model must beat the training model at every horizon.

### 6.2 Code

<a id="open_loop.bluefin_run"></a>

#### `bluefin_run()`

One run in the format of the identified model.

```python
bluefin_run(inp, session='trial') -> Optional[bd.Run]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `inp` | `tio.TrialInputs` |  | one run with its run-sheet row and measured tracks (`TrialInputs`) |
| `session` | `str` | `'trial'` | name of the session |

**Returns** `Optional[bd.Run]`

**How it works**

Converts a trial run into the identified model's `Run` format, from the first command sent up to the
first one not from the policy (an operator stop uses astern, which the identified dynamics do not
model). A run without any command sent is skipped.

- the times, positions (relative to the start) and unwrapped heading from the ground truth, or from
  the logged pose;
- the rudder and rpm commands the vessel received, held over a failed send.

**Used by** [`make_tables.main`](#make_tables.main), [`main`](#open_loop.main), [`selftest.check_open_loop`](#selftest.check_open_loop)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L50"><code>field_deployment/DYNAMIC/trial_analysis/open_loop.py</code></a>, lines 50–72 (23 lines)</summary>

```python
def bluefin_run(inp: tio.TrialInputs, session: str = "trial") -> Optional[bd.Run]:
    run = inp.run
    if run.no_send:
        return None                              # no command reached the vessel
    span = run.policy_span()
    first = int(np.argmax(np.isfinite(run.tx_rpm)))
    if span - first < 4:
        return None
    t0, t_end = float(run.t[first]), float(run.t[span - 1])
    if inp.own_gt is not None:
        g = inp.own_gt
        keep = (g.t >= t0) & (g.t <= t_end)
        t, x, y, yaw = g.t[keep], g.x[keep], g.y[keep], g.heading_unwrapped[keep]
    else:
        t, x, y = run.t[first:span], run.pose[first:span, 0], run.pose[first:span, 1]
        yaw = np.degrees(np.unwrap(np.radians(run.pose[first:span, 2])))
    # The commands the vessel received (`sent_message`, held over a failed send), which equal the
    # policy's within the span; times on the same base as the track.
    return bd.Run(name=run.run_id, session=session, t=np.asarray(t, float) - t0,
                  x=np.asarray(x, float) - float(x[0]), y=np.asarray(y, float) - float(y[0]),
                  yaw=np.asarray(yaw, float), tc=run.t[first:span] - t0,
                  rudder_cmd=run.tx_vessel_rudder[first:span].copy(), rpm_cmd=run.tx_rpm[first:span].copy(),
                  meta={"source": "bridge log"})
```

</details>

<a id="open_loop.simulate_from_state"></a>

#### `simulate_from_state()`

`simulate.simulate_pop` for one parameter set, the first window from the measured state.

```python
simulate_from_state(batch, params, reset_every) -> Dict[str, List[np.ndarray]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` |  | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` | model parameters by name; None takes the identified ones |
| `reset_every` | `Optional[float]` | return to the measured state after this time [s]; None never returns (free run) |

**Returns** `Dict[str, List[np.ndarray]]`

**How it works**

The identified model's simulation for one parameter set. Its one change is that the first window
starts from the measured surge and yaw rate, not from rest, because a trial run starts moving.

- The rudder command is delayed by the model's transport delay (a whole number of steps) and
  converted from percent to an angle.
- The 7-element state holds surge, sway, yaw rate, heading, rudder angle, x and y. It is set from
  the measurement.
- Each step uses the 4th-order Runge-Kutta integrator (`rk4_step`). Every `stride` steps, heading,
  position, yaw rate and surge are reset to the measured values.
- The predicted heading and position are returned at the measurement times.

**Used by** [`horizon_table`](#open_loop.horizon_table), [`per_run_table`](#open_loop.per_run_table)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L75"><code>field_deployment/DYNAMIC/trial_analysis/open_loop.py</code></a>, lines 75–98 (24 lines)</summary>

```python
def simulate_from_state(batch, params: Dict[str, float], reset_every: Optional[float]) -> Dict[str, List[np.ndarray]]:
    """`simulate.simulate_pop` for one parameter set, the first window from the measured state."""
    theta = dyn.as_vector(params)[None, :]
    R, F, dt = batch.R, batch.F, batch.dt
    p = _tile_params(theta, R)
    shift = int(np.clip(np.round(max(float(params["rud_delay"]), 0.0) / dt), 0, F - 1))
    cols = np.clip(np.arange(F) - shift, 0, F - 1)
    delta_cmd = dyn.cmd_percent_to_angle(batch.cmd[:, cols])
    rpm = batch.rpm
    s = np.zeros((7, R))
    s[0], s[2], s[3] = batch.mu_f[:, 0], batch.mr_f[:, 0], batch.psi0
    s[5], s[6] = batch.mx_f[:, 0], batch.my_f[:, 0]
    stride = int(round(reset_every / dt)) if reset_every else 0
    psi_h, x_h, y_h = np.empty((R, F)), np.empty((R, F)), np.empty((R, F))
    psi_h[:, 0], x_h[:, 0], y_h[:, 0] = s[3], s[5], s[6]
    for k in range(1, F):
        s = dyn.rk4_step(s, rpm[:, k - 1], delta_cmd[:, k - 1], p, dt)
        if stride and k % stride == 0:
            s[3], s[5], s[6] = batch.mpsi_f[:, k], batch.mx_f[:, k], batch.my_f[:, k]
            s[2], s[0] = batch.mr_f[:, k], batch.mu_f[:, k]
        psi_h[:, k], x_h[:, k], y_h[:, k] = s[3], s[5], s[6]
    return {"psi": [psi_h[i, batch.idx[i]] for i in range(R)],
            "x": [x_h[i, batch.idx[i]] for i in range(R)],
            "y": [y_h[i, batch.idx[i]] for i in range(R)]}
```

</details>

<a id="open_loop.horizon_table"></a>

#### `horizon_table()`

Prediction error of every model against the length of the prediction.

```python
horizon_table(runs, models) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `runs` | `List[bd.Run]` | the runs in the format of the identified model (`Run`) |
| `models` | `Dict[str, Dict[str, float]]` | model parameters by model name |

**Returns** `List[Dict]`

**How it works**

For each horizon and model, the RMS heading and position errors (skipping the sample right after
each reset). Two naive predictors are included for reference: heading frozen, and constant turn
rate.

**Used by** [`main`](#open_loop.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L101"><code>field_deployment/DYNAMIC/trial_analysis/open_loop.py</code></a>, lines 101–114 (14 lines)</summary>

```python
def horizon_table(runs: List[bd.Run], models: Dict[str, Dict[str, float]]) -> List[Dict]:
    batch = make_batch(runs)
    rows = []
    for H in HORIZONS:
        row = {"horizon": "free" if H is None else f"{H:.0f} s"}
        for name, params in models.items():
            e_psi, e_pos = residuals(batch, simulate_from_state(batch, params, H), skip_after_reset=1)
            row[f"{name}_heading_rms_deg"] = rms(e_psi)
            row[f"{name}_position_rms_m"] = rms(e_pos)
        horizon = 1e6 if H is None else H
        row["freeze_heading_rms_deg"] = naive_rms(runs, horizon, "freeze")
        row["const_r_heading_rms_deg"] = naive_rms(runs, horizon, "constr")
        rows.append(row)
    return rows
```

</details>

**`per_run_table` and `c18_open_loop_verdict`**

Met when the calibrated model has lower heading **and** position errors than the training model at
every horizon, the free run included. The horizons where it does not are listed.

<a id="open_loop.per_run_table"></a>

#### `per_run_table()`

Per-run errors at one horizon (F3's open-loop column).

```python
per_run_table(runs, models, horizon=3.0) -> List[Dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `runs` | `List[bd.Run]` |  | the runs in the format of the identified model (`Run`) |
| `models` | `Dict[str, Dict[str, float]]` |  | model parameters by model name |
| `horizon` | `Optional[float]` | `3.0` | prediction window [s]; None is a free run |

**Returns** `List[Dict]`

**Used by** [`make_tables.main`](#make_tables.main), [`main`](#open_loop.main), [`selftest.check_open_loop`](#selftest.check_open_loop)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/open_loop.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L117), lines 117–128</sub>

```python
def per_run_table(runs: List[bd.Run], models: Dict[str, Dict[str, float]], horizon: Optional[float] = 3.0) -> List[Dict]:
    """Per-run errors at one horizon (F3's open-loop column)."""
    out = []
    for run in runs:
        batch = make_batch([run])
        row = {"run_id": run.name, "horizon": "free" if horizon is None else f"{horizon:.0f} s"}
        for name, params in models.items():
            e_psi, e_pos = residuals(batch, simulate_from_state(batch, params, horizon), skip_after_reset=1)
            row[f"{name}_heading_rms_deg"] = rms(e_psi)
            row[f"{name}_position_rms_m"] = rms(e_pos)
        out.append(row)
    return out
```

<a id="open_loop.c18_open_loop_verdict"></a>

#### `c18_open_loop_verdict()`

C-18: is the calibrated model better than the training model at every window?

```python
c18_open_loop_verdict(table) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `table` | `List[Dict]` | result of `horizon_table()` |

**Returns** `Dict`

**Used by** [`main`](#open_loop.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/open_loop.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L131), lines 131–138</sub>

```python
def c18_open_loop_verdict(table: List[Dict]) -> Dict:
    if not table or "calibrated_heading_rms_deg" not in table[0]:
        return {"met": None, "reason": "no calibrated model"}
    worse = [r["horizon"] for r in table
             if not (r["calibrated_heading_rms_deg"] < r["training_heading_rms_deg"]
                     and r["calibrated_position_rms_m"] < r["training_position_rms_m"])]
    return {"met": not worse, "horizons_not_better": worse,
            "rule": "calibrated below training in heading and position at every horizon, free run included"}
```

**`load_models` and `main`**

The source is either a trial session or calibration logs in the July format (`--bluefin-data`,
read by the identified model's loader, moving runs only). The registered C-18 test uses the
session-2 holdout.

<a id="open_loop.load_models"></a>

#### `load_models()`

The training model and, if given, the calibrated one.

```python
load_models(calibrated) -> Dict[str, Dict[str, float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `calibrated` | `Optional[str]` | parameter file of the calibrated model, or None |

**Returns** `Dict[str, Dict[str, float]]`

**Used by** [`make_tables.main`](#make_tables.main), [`main`](#open_loop.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/open_loop.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L141), lines 141–147</sub>

```python
def load_models(calibrated: Optional[str]) -> Dict[str, Dict[str, float]]:
    models = {"training": dict(shipmod.IDENTIFIED)}
    if calibrated:
        data = json.loads(Path(calibrated).read_text())
        params = data.get("params", data)
        models["calibrated"] = {k: float(params[k]) for k in shipmod.IDENTIFIED}
    return models
```

<a id="open_loop.main"></a>

#### `main()`

Play the logged commands through the vessel models, and write the prediction errors.

```python
main() -> int
```

**Returns** `int`

**Raises** `SystemExit`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/open_loop.py#L150"><code>field_deployment/DYNAMIC/trial_analysis/open_loop.py</code></a>, lines 150–179 (30 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, help="trial session folder")
    ap.add_argument("--bluefin-data", type=Path, help="folder of July-format logs, one subfolder per session")
    ap.add_argument("--sessions", default="", help="comma-separated subfolders of --bluefin-data")
    ap.add_argument("--calibrated", help="parameter JSON of the session-1 fit")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.session:
        runs = [r for r in (bluefin_run(i) for i in tio.load_session(args.session) if i.sheet["valid"]) if r]
        out = args.out or args.session / "analysis" / "open_loop"
    elif args.bluefin_data:
        runs = [r for r in bd.load_all(str(args.bluefin_data), tuple(s for s in args.sessions.split(",") if s))
                if bd.classify(r) == "moving"]
        out = args.out or Path("open_loop_" + "_".join(s for s in args.sessions.split(",") if s))
    else:
        raise SystemExit("give --session or --bluefin-data")
    if not runs:
        raise SystemExit("no runs to replay")
    models = load_models(args.calibrated)
    table = horizon_table(runs, models)
    verdict = c18_open_loop_verdict(table)
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / "horizon_table.csv", index=False)
    pd.DataFrame(per_run_table(runs, models)).to_csv(out / "per_run_3s.csv", index=False)
    (out / "c18_open_loop.json").write_text(json.dumps({"runs": len(runs), **verdict}, indent=2))
    print(pd.DataFrame(table).to_string(index=False))
    print(json.dumps(verdict))
    return 0
```

</details>

---

## 7. `coverage.py`: the identified vessel against the training randomisation

### 7.1 Purpose

The policy was trained on randomised vessels. Their parameters were drawn around the July
identification, so the trained behaviour holds for vessels in that range. This script checks
whether the newly identified vessel falls inside the range (claim C-19, table F4). It compares
**manoeuvring quantities** rather than raw parameters, because different parameter combinations
can produce the same behaviour.

### 7.2 Code

The steady-turn points: the S1-D turning circles at rpm 12 (helm ±25 to ±100 %), and the cruise
setting rpm 6 (helm ±50 and ±100 %). Then the thrust-curve rpms, and the four registered groups.

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/coverage.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L40), lines 40–44</sub>

```python
# (rpm, helms) of the S1-D turning circles; rpm 6 is the deployed cruise setting
TURN_POINTS = ((12.0, (-100.0, -75.0, -50.0, -25.0, 25.0, 50.0, 75.0, 100.0)),
               (6.0, (-100.0, -50.0, 50.0, 100.0)))
THRUST_RPMS = (6.0, 9.0, 12.0, 18.0, 24.0)
GROUPS = ("turn rate", "turning radius", "thrust curve", "actuator lag")
```

<a id="coverage.quantities"></a>

#### `quantities()`

Manoeuvring quantities for each parameter vector (rows of `theta`).

```python
quantities(theta) -> Dict[str, np.ndarray]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `theta` | `np.ndarray` | parameter vectors, one per row |

**Returns** `Dict[str, np.ndarray]`

**How it works**

For each parameter vector:

- **turn rate and turning radius** in a steady turn, at each turn point. The radius is
  R = u / r, with r in rad/s;
- **thrust curve:** the steady straight speed at each rpm;
- **actuator lag:** the transport delay, the first-order lag, and their sum (the time to 63 % of a
  step without the rate limit);
- the servo rate limit (reported, not registered).

**Used by** [`coverage`](#coverage.coverage)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L47"><code>field_deployment/DYNAMIC/trial_analysis/coverage.py</code></a>, lines 47–66 (20 lines)</summary>

```python
def quantities(theta: np.ndarray) -> Dict[str, np.ndarray]:
    """Manoeuvring quantities for each parameter vector (rows of `theta`)."""
    theta = np.atleast_2d(theta)
    out: Dict[str, np.ndarray] = {}
    for rpm, helms in TURN_POINTS:
        u, r = steady_turn(theta, rudders=helms, rpm=rpm)
        for j, helm in enumerate(helms):
            rate = np.abs(r[:, j])
            out[f"turn rate | helm {helm:+.0f} %, rpm {rpm:.0f} (deg/s)"] = rate
            out[f"turning radius | helm {helm:+.0f} %, rpm {rpm:.0f} (m)"] = u[:, j] / np.maximum(np.radians(rate), 1e-9)
    for rpm in THRUST_RPMS:
        u0, _ = steady_turn(theta, rudders=(0.0,), rpm=rpm)
        out[f"thrust curve | steady speed at rpm {rpm:.0f} (m/s)"] = u0[:, 0]
    names = list(dyn.PARAM_NAMES)
    delay, tau = theta[:, names.index("rud_delay")], theta[:, names.index("rud_tau")]
    out["actuator lag | transport delay (s)"] = delay
    out["actuator lag | first-order lag (s)"] = tau
    out["actuator lag | delay + lag, 63 % step time (s)"] = delay + tau
    out["servo | rate limit (deg/s)"] = theta[:, names.index("rud_rate")]
    return out
```

</details>

<a id="coverage.training_draws"></a>

#### `training_draws()`

Random vessels, drawn as in training.

```python
training_draws(n, seed=0) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n` | `int` |  | number of vessels |
| `seed` | `int` | `0` | seed of the random numbers |

**Returns** `np.ndarray`

**How it works**

2,000 vessels drawn exactly as in training (`ship.sample_params` at the training randomisation
scale), with a fixed seed.

**Used by** [`coverage`](#coverage.coverage)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/coverage.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L69), lines 69–72</sub>

```python
def training_draws(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = float(tio.cfg.VESSEL_RANDOMISATION_SCALE)
    return np.array([dyn.as_vector(shipmod.sample_params(rng, scale=scale)) for _ in range(n)])
```

**`read_params` and `coverage`**

For each quantity:

- the identified value;
- the training distribution's central 95 % interval (2.5th to 97.5th percentiles) and median;
- the identified value's percentile within it, and whether it lies inside;
- with bootstrap or day-to-day parameter sets, their spread.

<a id="coverage.read_params"></a>

#### `read_params()`

One parameter set (`{"params": {...}}` or a plain dict) or a list of them.

```python
read_params(path) -> List[Dict[str, float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the file (`.json`) |

**Returns** `List[Dict[str, float]]`

**Used by** [`main`](#coverage.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/coverage.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L75), lines 75–79</sub>

```python
def read_params(path: Path) -> List[Dict[str, float]]:
    """One parameter set (`{"params": {...}}` or a plain dict) or a list of them."""
    data = json.loads(Path(path).read_text())
    items = data if isinstance(data, list) else [data]
    return [{k: float(v) for k, v in item.get("params", item).items()} for item in items]
```

<a id="coverage.coverage"></a>

#### `coverage()`

Compare the identified vessel with the vessels seen in training.

```python
coverage(identified, intervals=None, draws=2000, envelope=95.0, seed=0) -> List[Dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `identified` | `Dict[str, float]` |  | parameters of the identified vessel |
| `intervals` | `Optional[List[Dict[str, float]]]` | `None` | further parameter sets that show its uncertainty, or None |
| `draws` | `int` | `2000` | number of training vessels |
| `envelope` | `float` | `95.0` | share of the training vessels the range must hold [%] |
| `seed` | `int` | `0` | seed of the random numbers |

**Returns** `List[Dict]`

**Used by** [`main`](#coverage.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L82"><code>field_deployment/DYNAMIC/trial_analysis/coverage.py</code></a>, lines 82–100 (19 lines)</summary>

```python
def coverage(identified: Dict[str, float], intervals: Optional[List[Dict[str, float]]] = None,
             *, draws: int = 2000, envelope: float = 95.0, seed: int = 0) -> List[Dict]:
    lo_q, hi_q = 50.0 - envelope / 2.0, 50.0 + envelope / 2.0
    train = quantities(training_draws(draws, seed))
    point = quantities(dyn.as_vector(identified)[None, :])
    spread = quantities(np.array([dyn.as_vector(p) for p in intervals])) if intervals else None
    rows = []
    for name, values in train.items():
        value = float(point[name][0])
        lo, hi = np.percentile(values, [lo_q, hi_q])
        group = name.split(" | ")[0]
        rows.append({"group": group, "quantity": name, "identified": value,
                     "interval_low": float(np.min(spread[name])) if spread else float("nan"),
                     "interval_high": float(np.max(spread[name])) if spread else float("nan"),
                     "training_low": float(lo), "training_median": float(np.median(values)),
                     "training_high": float(hi),
                     "training_percentile": float(100.0 * np.mean(values < value)),
                     "inside": bool(lo <= value <= hi), "registered": group in GROUPS})
    return rows
```

</details>

<a id="coverage.c19_verdict"></a>

#### `c19_verdict()`

C-19: is every quantity inside the range seen in training?

```python
c19_verdict(rows) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rows` | `List[Dict]` | result of `coverage()` |

**Returns** `Dict`

**How it works**

Met when every quantity of the four registered groups is inside.

**Used by** [`main`](#coverage.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/coverage.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L103), lines 103–106</sub>

```python
def c19_verdict(rows: List[Dict]) -> Dict:
    per = {g: all(r["inside"] for r in rows if r["group"] == g) for g in GROUPS}
    return {"per_group": per, "met": all(per.values()),
            "rule": "every quantity of turn rate, turning radius, thrust curve and actuator lag inside the envelope"}
```

<a id="coverage.main"></a>

#### `main()`

Check whether the identified vessel lies inside the range of vessels seen in training.

```python
main() -> int
```

**Returns** `int`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/coverage.py#L109"><code>field_deployment/DYNAMIC/trial_analysis/coverage.py</code></a>, lines 109–127 (19 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--identified", type=Path, required=True, help="the session-1 parameter set")
    ap.add_argument("--intervals", type=Path, help="bootstrap or day-to-day parameter sets (a JSON list)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--envelope", type=float, default=95.0)
    ap.add_argument("--out", type=Path, default=Path("coverage"))
    args = ap.parse_args()
    identified = read_params(args.identified)[0]
    intervals = read_params(args.intervals) if args.intervals else None
    rows = coverage(identified, intervals, draws=args.draws, envelope=args.envelope)
    verdict = c19_verdict(rows)
    import pandas as pd
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "f4_coverage.csv", index=False)
    (args.out / "c19.json").write_text(json.dumps({"envelope_pct": args.envelope, "draws": args.draws, **verdict}, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(verdict))
    return 0
```

</details>

---

## 8. `make_tables.py`: tables and verdicts

- `TEST_SET_RESULTS` holds the deployed policy's simulated episodes on test set v4: the reference
  for C-17 and F1.
- 0.5 s is the command-path limit (T-14).
- 0.05 is the lower quantile of the one-sided 95 % bound.

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/make_tables.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L30), lines 30–32</sub>

```python
TEST_SET_RESULTS = tio.SIM_ROOT / "results" / "test_set" / "v4" / "sacs0_bl3_metrics" / "episodes.csv"
COMMAND_PATH_LIMIT_S = 0.5          # T-14
C17_LOWER_QUANTILE = 0.05           # one-sided 95 % lower bound
```

<a id="make_tables.c15_water"></a>

### `c15_water()`

C-15, water part: every decision's observation inside its space; command path p99 < 0.5 s.

```python
c15_water(inputs) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `inputs` | `List[tio.TrialInputs]` | the runs of a session (`TrialInputs`) |

**Returns** `Dict`

**How it works**

Every logged observation is checked against the environment's observation space: shape, finite
values and limits, with a 10⁻⁶ allowance for float rounding. The 99th percentile of the LiDAR-line
to command times must be below 0.5 s.

**Used by** [`main`](#make_tables.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L38"><code>field_deployment/DYNAMIC/trial_analysis/make_tables.py</code></a>, lines 38–55 (18 lines)</summary>

```python
def c15_water(inputs: List[tio.TrialInputs]) -> Dict:
    """C-15, water part: every decision's observation inside its space; command path p99 < 0.5 s."""
    from env import ASVLidarEnv
    space = ASVLidarEnv(render_mode=None).observation_space
    outside, decisions = [], 0
    for inp in inputs:
        for k, obs in enumerate(inp.run.observation):
            decisions += 1
            for key, box in space.spaces.items():
                v = np.asarray(obs.get(key, []), dtype=float)
                if v.shape != box.shape or not np.all(np.isfinite(v)) or np.any(v < box.low - 1e-6) \
                        or np.any(v > box.high + 1e-6):
                    outside.append(f"{inp.run.run_id}:{k}:{key}")
    lat = np.concatenate([i.run.command_latency for i in inputs]) if inputs else np.array([])
    lat = lat[np.isfinite(lat)]
    p99 = float(np.percentile(lat, 99)) if len(lat) else float("nan")
    return {"decisions": decisions, "observations_outside_space": len(outside), "first_outside": outside[:10],
            "command_path_p99_s": p99, "met": (not outside) and math.isfinite(p99) and p99 < COMMAND_PATH_LIMIT_S}
```

</details>

<a id="make_tables.c17"></a>

### `c17()`

C-17: pooled family C field successes not below the one-sided 95 % binomial lower bound of the pooled simulated rate of the same cells, for the same number of runs.

```python
c17(rows, results_csv, variants=('FIX', 'VAR')) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rows` | `List[Dict]` |  | one dictionary per run |
| `results_csv` | `Path` |  | results of the simulated test set (`episodes.csv`) |
| `variants` |  | `('FIX', 'VAR')` | test-set variants to compare with: `FIX` constant, `VAR` varying target speed |

**Returns** `Dict`

**How it works**

**Binomial test of the success rate.**

1. The valid family C field runs give n runs with k goals.
2. The simulated episodes of the same cells (layer off, the chosen target variants) give the pooled
   simulated rate p.
3. If the field behaved like the simulation, k would follow a binomial distribution B(n, p). Its
   5th percentile, `binom.ppf(0.05, n, p)`, is the lowest count that is not significantly worse at
   the one-sided 95 % level.

The claim is met when k is at least that bound. A rate weighted by the runs per cell is reported
beside it.

**Used by** [`main`](#make_tables.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L58"><code>field_deployment/DYNAMIC/trial_analysis/make_tables.py</code></a>, lines 58–84 (27 lines)</summary>

```python
def c17(rows: List[Dict], results_csv: Path, variants=("FIX", "VAR")) -> Dict:
    """C-17: pooled family C field successes not below the one-sided 95 % binomial lower bound of
    the pooled simulated rate of the same cells, for the same number of runs."""
    runs = [r for r in rows if r["family"] == "C" and r["valid"]]
    if not runs:
        return {"met": None, "reason": "no valid family C runs"}
    e = pd.read_csv(results_csv)
    e = e[(e.safety == "off") & e.variant.isin(variants)] if "safety" in e else e[e.variant.isin(variants)]
    per_cell = []
    for cell in sorted({r["sim_cell"] for r in runs}):
        f = [r for r in runs if r["sim_cell"] == cell]
        s = e[e.cell == cell]
        per_cell.append({"cell": cell, "field_goals": sum(r["outcome"] == "goal" for r in f), "field_runs": len(f),
                         "sim_goals": int((s.outcome == "goal").sum()), "sim_episodes": int(len(s))})
    sim_goals = sum(c["sim_goals"] for c in per_cell)
    sim_eps = sum(c["sim_episodes"] for c in per_cell)
    if sim_eps == 0:
        return {"met": None, "reason": "no simulated episodes in these cells", "per_cell": per_cell}
    p = sim_goals / sim_eps
    n = len(runs)
    k = sum(r["outcome"] == "goal" for r in runs)
    bound = int(stats.binom.ppf(C17_LOWER_QUANTILE, n, p))
    weighted = (sum(c["field_runs"] * c["sim_goals"] / max(c["sim_episodes"], 1) for c in per_cell) / n)
    return {"field_goals": k, "field_runs": n, "pooled_sim_rate": p, "lower_bound": bound,
            "met": k >= bound, "variants": list(variants), "results": str(results_csv),
            "run_weighted_sim_rate": weighted, "per_cell": per_cell,
            "rule": "field goals >= binom.ppf(0.05, runs, pooled simulated rate)"}
```

</details>

<a id="make_tables.c20"></a>

### `c20()`

C-20: how often the safety layer would have changed a command.

```python
c20(rows) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rows` | `List[Dict]` | one dictionary per run |

**Returns** `Dict`

**How it works**

Descriptive: the median would-change rate over the valid runs with the layer in shadow, and the number of runs where the layer
would have committed to a stop.

**Used by** [`main`](#make_tables.main), [`selftest.check_layer`](#selftest.check_layer)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/make_tables.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L87), lines 87–92</sub>

```python
def c20(rows: List[Dict]) -> Dict:
    valid = [r for r in rows if r["valid"] and r["safety"] == "shadow"]
    return {"runs": len(valid),
            "would_change_rate_median": float(np.nanmedian([r["shadow_would_change_rate"] for r in valid])) if valid else float("nan"),
            "runs_with_stop_commitment": sum(bool(r["shadow_stop_committed"]) for r in valid),
            "descriptive": True}
```

<a id="make_tables.f1"></a>

### `f1()`

Table F1: field and simulated results per scenario.

```python
f1(rows, results_csv, variants=('FIX', 'VAR')) -> pd.DataFrame
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rows` | `List[Dict]` |  | one dictionary per run |
| `results_csv` | `Path` |  | results of the simulated test set (`episodes.csv`) |
| `variants` |  | `('FIX', 'VAR')` | test-set variants to compare with: `FIX` constant, `VAR` varying target speed |

**Returns** `pd.DataFrame`

**How it works**

**Table F1**, one row per scenario:

- the valid and total runs;
- the outcome counts (goals, contacts, operator stops, automatic stops of the bridge); runs with the
  safety layer in control are not counted here but listed in table F6;
- the bridge's automatic stops, at the goal and on a fault;
- the would-be layer stops;
- the minimum target range (median and range);
- the simulated twin cell's goals over episodes, layer off, for the target variants in `--variants` (the
  same as for C-17).

**Used by** [`main`](#make_tables.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L98"><code>field_deployment/DYNAMIC/trial_analysis/make_tables.py</code></a>, lines 98–123 (26 lines)</summary>

```python
def f1(rows: List[Dict], results_csv: Path, variants=("FIX", "VAR")) -> pd.DataFrame:
    e = pd.read_csv(results_csv)
    e = e[(e.safety == "off") & e.variant.isin(variants)] if "safety" in e else e[e.variant.isin(variants)]
    out = []
    for sid in sorted({r["scenario_id"] for r in rows}):
        g = [r for r in rows if r["scenario_id"] == sid]
        v = [r for r in g if r["valid"]]
        ranges = [r["min_target_range"] for r in v if np.isfinite(r["min_target_range"])]
        cell = g[0]["sim_cell"]
        s = e[e.cell == cell] if cell else e.iloc[0:0]
        out.append({"scenario": sid, "family": g[0]["family"], "encounter": g[0]["encounter"],
                    "layout": g[0]["layout"], "valid / runs": f"{len(v)} / {len(g)}",
                    "paused (not valid)": sum(r["pauses"] > 0 for r in g),
                    "goals": sum(r["outcome"] == "goal" for r in v),
                    "contact panel": sum(r["outcome"] == "contact_panel" for r in v),
                    "contact boundary": sum(r["outcome"] == "contact_boundary" for r in v),
                    "contact target": sum(r["outcome"] == "contact_target" for r in v),
                    "operator stops": sum(r["outcome"] == "operator_stop" for r in v),
                    "automatic stops": sum(r["outcome"] == "auto_stop" for r in v),
                    "bridge goal stops": sum(r["bridge_stop"] == "goal" for r in v),
                    "bridge fault stops": sum(r["bridge_stop"] in tm.BRIDGE_FAULT_STOPS for r in v),
                    "would-be layer stops": sum(bool(r["shadow_stop_committed"]) for r in v),
                    "min target range m (median, range)": (f"{np.median(ranges):.2f} ({min(ranges):.2f}-{max(ranges):.2f})"
                                                          if ranges else ""),
                    "simulated twin cell": (f"{cell}: {int((s.outcome == 'goal').sum())} / {len(s)}" if cell else "")})
    return pd.DataFrame(out)
```

</details>

- **F2** lists the encounter behaviour columns of the family B runs.
- **F3** puts each valid run beside its twins (via `twin.compare`), read from the run's own session folder,
  names the valid runs without twins, and its open-loop errors, and
  tabulates field against twin success per model.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L126"><code>field_deployment/DYNAMIC/trial_analysis/make_tables.py</code></a>, lines 126–163 (38 lines)</summary>

```python
F2_COLUMNS = ("run_id", "encounter", "valid", "outcome", "bridge_stop", "reached_cpa_without_stop", "first_manoeuvre",
              "max_lateral_m", "max_course_alteration_deg", "first_alteration_after_engagement_s",
              "target_side_at_cpa", "crossed_ahead", "cpa_m", "speed_reduction_mps", "rule", "rule_compliant")


F6_COLUMNS = {"run_id": "run_id", "scenario_id": "scenario", "layout": "layout", "valid": "valid", "outcome": "outcome",
              "pose_source": "pose source", "decisions": "decisions", "shadow_would_change": "decisions changed", "shadow_stop_committed": "layer stop",
              "shadow_stop_time_s": "stop time s", "min_target_range": "min target range m",
              "min_obstacle_clearance": "min panel clearance m", "min_boundary_clearance": "min boundary clearance m",
              "command_p99_s": "command time p99 s", "log_check": "log_check"}


def f3(rows: List[Dict], twins_dirs: Dict[str, Path], open_loop_rows: List[Dict]) -> (pd.DataFrame, pd.DataFrame):
    import twin as twinmod   # the comparison helpers; importing it loads the simulator
    by_run = {r["run_id"]: r for r in open_loop_rows}
    out, agreement, without = [], [], []
    for r in rows:
        if not r["valid"]:
            continue
        row = {"run_id": r["run_id"], "family": r["family"], "encounter": r["encounter"], "outcome": r["outcome"]}
        for name in ("training", "calibrated"):
            path = twins_dirs[r["run_id"]] / r["run_id"] / f"twins_{name}.csv"
            if not path.exists():
                continue
            cmp_ = twinmod.compare(r, pd.read_csv(path).to_dict("records"))
            row.update({f"{name}_{k}": v for k, v in cmp_.items()})
            agreement.append({"model": name, "field_success": cmp_["field_success"], "twin_success": cmp_["twin_success"]})
        if not any(k.endswith("_twin_runs") for k in row):
            without.append(r["run_id"])
        row.update({k: v for k, v in by_run.get(r["run_id"], {}).items() if k not in ("run_id",)})
        out.append(row)
    if without:
        print(f"WARNING: no simulated twins (twin.py) for {len(without)} valid run(s): {', '.join(without)}")
    table = pd.DataFrame(agreement)
    if len(table):
        table = (table.groupby(["model", "field_success", "twin_success"]).size()
                 .rename("runs").reset_index())
    return pd.DataFrame(out), table
```

</details>

<a id="make_tables.markdown"></a>

### `markdown()`

A table as Markdown text.

```python
markdown(df, title) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `df` | `pd.DataFrame` | the table |
| `title` | `str` | its heading |

**Returns** `str`

**How it works**

Writes a table as Markdown, with floats to three significant figures and empty cells for NaN.

**Used by** [`main`](#make_tables.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/make_tables.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L170), lines 170–181</sub>

```python
def markdown(df: pd.DataFrame, title: str) -> str:
    if df is None or not len(df):
        return f"### {title}\n\n(no rows)\n"
    cols = list(df.columns)

    def cell(v):
        if isinstance(v, float):
            return "" if not math.isfinite(v) else f"{v:.3g}"
        return str(v)
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in rec) + " |" for rec in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"
```

<a id="make_tables.main"></a>

### `main()`

Write the tables F1 to F5 and the verdicts of the field claims.

```python
main() -> int
```

**Returns** `int`

**Raises** `SystemExit`

**How it works**

1. It loads every session (a run identifier that occurs twice is refused) and computes the per-run metrics, the encounter behaviour and the
   perception.
2. It computes the open-loop rows and the twin comparison.
3. It computes the verdicts (C-16, C-17, C-20, C-15 unless skipped, and C-18 closed loop when twins
   exist).
4. It writes every table as CSV, plus `verdicts.json` and `tables.md`.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/make_tables.py#L184"><code>field_deployment/DYNAMIC/trial_analysis/make_tables.py</code></a>, lines 184–242 (59 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--calibrated", help="parameter JSON of the session-1 fit (open-loop columns)")
    ap.add_argument("--twins", type=Path, help="twin output folder of all sessions (default: each <session>/analysis/twins)")
    ap.add_argument("--results", type=Path, default=TEST_SET_RESULTS, help="test set v4 episodes.csv of the deployed policy")
    ap.add_argument("--variants", default="FIX,VAR", help="test set target variants pooled for C-17 and F1")
    ap.add_argument("--skip-c15", action="store_true", help="skip the observation-space check (loads the simulator)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sessions = [(s, tio.load_session(s)) for s in args.sessions]
    inputs = [i for _, loaded in sessions for i in loaded]
    twins_dirs = {i.run.run_id: args.twins or s / "analysis" / "twins" for s, loaded in sessions for i in loaded}
    if len(twins_dirs) < len(inputs):
        raise SystemExit("a run identifier occurs twice in these sessions")
    out = args.out or (args.sessions[0] / "analysis")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for inp in inputs:
        r = tm.run_metrics(inp)
        r["sim_cell"] = tio.sim_cell(inp.sheet)
        rows.append(r)
    # Runs with the safety layer in control are not the policy's own: table F6, and in no claim.
    layer_rows = [r for r in rows if r["safety"] == "active"]
    all_rows, rows = rows, [r for r in rows if r["safety"] != "active"]
    policy_inputs = [i for i in inputs if i.run.safety_mode != "active"]
    behaviour = [b for b in (tm.encounter_behaviour(i) for i in policy_inputs) if b]
    perc = [tm.perception(i) for i in inputs]

    import open_loop as ol
    models = ol.load_models(args.calibrated)
    runs = [r for r in (ol.bluefin_run(i) for i in policy_inputs if i.sheet["valid"]) if r]
    ol_rows = ol.per_run_table(runs, models) if runs else []

    t3, agreement = f3(rows, twins_dirs, ol_rows)
    variants = tuple(v for v in args.variants.split(",") if v)
    verdicts = {"C-16": tm.c16_verdict(behaviour), "C-17": c17(rows, args.results, variants), "C-20": c20(rows)}
    if not args.skip_c15:
        verdicts["C-15 water"] = c15_water(policy_inputs)
    if len(agreement):
        verdicts["C-18 closed loop"] = {"outcome_agreement": agreement.to_dict("records"), "descriptive": True}

    tables = {"f1_runs_by_scenario": f1(rows, args.results, variants),
              "f2_family_b": pd.DataFrame([{k: b.get(k) for k in F2_COLUMNS} for b in behaviour if b["family"] == "B"]),
              "f3_sim_to_field": t3, "f3_outcome_agreement": agreement, "f5_perception": f5(perc),
              "f6_layer_in_control": pd.DataFrame([{new: r[old] for old, new in F6_COLUMNS.items()} for r in layer_rows]),
              "per_run_metrics": pd.DataFrame(all_rows)}
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=2, default=str))
    md = ["# Section 5 tables (generated)", ""]
    md += [markdown(tables[k], k) for k in ("f1_runs_by_scenario", "f2_family_b", "f3_outcome_agreement", "f5_perception",
                                                "f6_layer_in_control")]
    md += ["### Verdicts", "", "```json", json.dumps(verdicts, indent=2, default=str), "```", ""]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"{len(inputs)} runs -> {out}")
    print(json.dumps({k: v.get("met") for k, v in verdicts.items()}, default=str))
    return 0
```

</details>

---

## 9. `synthetic.py` and `selftest.py`: testing the analysis

The analysis must be correct before the trials, when no field data exist. The test builds a
**synthetic session from the simulator**, where every quantity has an exact reference, and checks
the analysis against it.

### 9.1 `synthetic.py`

<a id="synthetic.default_cases"></a>

#### `default_cases()`

The test episodes used when none are named.

```python
default_cases() -> List[str]
```

**Returns** `List[str]`

**How it works**

Twelve test set v4 episodes: the L1 to L3 cells with each encounter type, the open-basin encounter
types (both crossing sides), and a layout without a target.

**Used by** [`main`](#synthetic.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L39"><code>field_deployment/DYNAMIC/trial_analysis/synthetic.py</code></a>, lines 39–51 (13 lines)</summary>

```python
def default_cases() -> List[str]:
    d = pd.read_csv(DEFINITION)
    picks = []
    for cell in ("L1-HO", "L1-CRS", "L1-CRP", "L1-OT", "L2-HO", "L3-HO", "L1-NT"):
        rows = d[d.cell == cell]
        fix = rows[rows.variant == "FIX"]
        picks.append((fix if len(fix) else rows).iloc[0].test_id)
    for cell in ("basin-head_on", "basin-crossing", "basin-overtaking", "basin-being_overtaken"):
        rows = d[(d.cell == cell) & (d.variant == "CV")]
        picks.append(rows.iloc[0].test_id)
        if cell == "basin-crossing":
            picks.append(rows.iloc[1].test_id)
    return picks
```

</details>

<a id="synthetic.sheet_fields"></a>

#### `sheet_fields()`

The run-sheet entries of a test episode.

```python
sheet_fields(test_id, built) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `test_id` | `str` | ID in test set v4 |
| `built` |  | the generated episode (`Scenario`) |

**Returns** `Dict`

**How it works**

Derives the run-sheet fields from the test case:

- **encounter:** the class, with the crossing side taken from the crossing angle;
- **layout and family:** A without a target, C on a layout, B in the open basin;
- **scenario ID.**

**Used by** [`main`](#synthetic.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L54"><code>field_deployment/DYNAMIC/trial_analysis/synthetic.py</code></a>, lines 54–70 (17 lines)</summary>

```python
def sheet_fields(test_id: str, built) -> Dict:
    row = pd.read_csv(DEFINITION).set_index("test_id").loc[test_id]
    cell = str(row.cell)
    cls = str(built.encounter_class)
    if cls == "crossing":
        encounter = "crossing_port" if float(built.ct_deg) < 180.0 else "crossing_starboard"
    elif cls in ("no_target", "null"):
        encounter = "none"
    else:
        encounter = cls
    if cell.startswith("L"):
        layout = cell.split("-")[0]
        family = "A" if encounter == "none" else "C"
    else:
        layout, family = "open", ("A" if encounter == "none" else "B")
    scenario = f"{family}-{layout}" if family == "A" else (f"C-{cell}" if family == "C" else f"B-{encounter}")
    return {"family": family, "encounter": encounter, "layout": layout, "scenario_id": scenario}
```

</details>

<a id="synthetic.simulate"></a>

#### `simulate()`

The episode, as `p3_parity_replay.simulate` runs it in shadow mode, with the true tracks.

```python
simulate(built, seed, policy) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `policy` |  | the deployed policy |

**Returns** `Dict`

**How it works**

Runs the episode (layer off) and records each decision's sensor frame and the **true** own and
target states, which become the ground truth. It also records the episode's plant parameters.

**Used by** [`main`](#synthetic.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L73"><code>field_deployment/DYNAMIC/trial_analysis/synthetic.py</code></a>, lines 73–100 (28 lines)</summary>

```python
def simulate(built, seed: int, policy) -> Dict:
    """The episode, as `p3_parity_replay.simulate` runs it in shadow mode, with the true tracks."""
    pr.restart_track_ids()
    pb.cfg.SAFETY_VERSION = 1
    env = ASVLidarEnv(render_mode=None, emergency_stop=False, low_speed_start_frac=0.0)
    obs, _ = env.reset(seed=seed, options={"generated": copy.deepcopy(built)})
    actor = pb.tf.EpisodeActor(policy.model)

    def truth(k: int) -> Dict:
        t = env.targets[0] if env.targets else None
        return {"own": (env.asv_x, env.asv_y, env.asv_h, env.u_body if k == 0 else env.speed_mps),
                "target": None if t is None else (t.x, t.y, t.heading, t.speed),
                "engaged": any(bool(c.engaged) for c in env.encounter_contexts.values())}

    rows, states, outcome = [], [truth(0)], "timeout"
    while True:
        rows.append({"sensor": pr.sensor_from_env(env)})
        obs, _, term, trunc, info = env.step(np.asarray(actor(obs), dtype=np.float32).reshape(2))
        states.append(truth(len(rows)))
        if term or trunc:
            if info.get("collided"):
                outcome = f"collision:{info['collision_kind']}"
            elif info.get("reached_goal"):
                outcome = "goal"
            break
    plant = dict(env.model.p)
    env.close()
    return {"rows": rows, "states": states, "outcome": outcome, "plant": plant}
```

</details>

<a id="synthetic.bridge_logs"></a>

#### `bridge_logs()`

The logs the bridge would write for a simulated episode.

```python
bridge_logs(built, seed, policy, sim, run_id, test_id, provenance)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |
| `policy` |  | the deployed policy |
| `sim` | `Dict` | result of `simulate()` |
| `run_id` | `str` | name of the run |
| `test_id` | `str` | ID in test set v4 |
| `provenance` | `Dict` | versions and file hashes for the header |

**Returns** the header, the decisions and the shadow layer's records

**How it works**

Replays the sensor stream through the bridge core with the shadow layer inline, and writes the
records in the live bridge's format. It adds a synthetic clock (`monotonic_at_start` = 1000) and
the header with a `synthetic` flag.

**Used by** [`main`](#synthetic.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L103"><code>field_deployment/DYNAMIC/trial_analysis/synthetic.py</code></a>, lines 103–124 (22 lines)</summary>

```python
def bridge_logs(built, seed: int, policy, sim: Dict, run_id: str, test_id: str, provenance: Dict):
    pr.restart_track_ids()
    bridge = pb.Bridge(built, policy, seed=seed)
    inline = pb.SafetyLayer("shadow")
    wall0, mono0 = time.time(), 1000.0
    records, shadows = [], []
    for row in sim["rows"]:
        d = bridge.decide(row["sensor"])
        rec = pb.decision_record(d, run_id=run_id)
        rec["perception"] = pb.perception_record(bridge.env)
        sh = pb.shadow_inline(inline, bridge.env, d.action, d.command.rudder_pct, d.command.rpm)
        rec.update(telemetry=None, other_lines=[], operator_stop={"state": "idle", "reason": ""}, sent=True,
                   clock={"t_wall_released": mono0 + d.sensor.t, "t_wall_sent": mono0 + d.sensor.t + 0.03})
        rec["seconds"]["lidar_line_to_sent"] = rec["seconds"]["observation"] + rec["seconds"]["policy"]
        records.append(rec)
        shadows.append({"type": "shadow", "run_id": run_id, "k": d.k, "t_frame": d.sensor.t,
                        "safety": pb.safety_record(sh)})
    header = pb.run_header(run_id=run_id, policy=policy, env=bridge.env, safety="shadow",
                           extra={**provenance, "args": {"case": test_id}, "geometry_source": f"test set v4 {test_id}",
                                  "synthetic": True, "seed": seed, "wall_utc_at_start": wall0,
                                  "monotonic_at_start": mono0})
    return header, records, shadows
```

</details>

**`write_jsonl`, `write_track` and `main`**

Writes the session folder: runs, ground truth (own, target, and the simulator's reference with
outcome, plant and engagement), and the run sheet.

<a id="synthetic.write_jsonl"></a>

#### `write_jsonl()`

Write one JSON object per line.

```python
write_jsonl(path, items) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the file |
| `items` |  | the objects |

**Used by** [`main`](#synthetic.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/synthetic.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L127), lines 127–130</sub>

```python
def write_jsonl(path: Path, items) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(pb.jsonable(item)) + "\n")
```

<a id="synthetic.write_track"></a>

#### `write_track()`

Write a track as a `.csv` file.

```python
write_track(path, states, key) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `Path` | the file |
| `states` | `List[Dict]` | the simulated states, one per decision |
| `key` | `str` | whose track: `own` or `target` |

**Used by** [`main`](#synthetic.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/synthetic.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L133), lines 133–139</sub>

```python
def write_track(path: Path, states: List[Dict], key: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t_run", "x", "y", "heading_deg", "speed"])
        for k, s in enumerate(states):
            if s[key] is not None:
                w.writerow([k * tio.DT, *s[key]])
```

<a id="synthetic.main"></a>

#### `main()`

Write a made-up session from simulated episodes, to test the analysis on.

```python
main() -> int
```

**Returns** `int`

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/synthetic.py#L142"><code>field_deployment/DYNAMIC/trial_analysis/synthetic.py</code></a>, lines 142–181 (40 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", help="comma-separated test set v4 ids (default: a spread of cells)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    cases = args.cases.split(",") if args.cases else default_cases()
    policy = pb.Policy()
    provenance = {"git_head": pb.git_head(), "source_sha256": pb.source_hashes()}
    out = args.out
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "ground_truth").mkdir(parents=True, exist_ok=True)
    sheet = []
    for test_id in cases:
        built, seed = pb.load_test_case(test_id)
        run_id = f"syn-{test_id}"
        t0 = time.time()
        sim = simulate(built, seed, policy)
        header, records, shadows = bridge_logs(built, seed, policy, sim, run_id, test_id, provenance)
        folder = out / "runs" / run_id
        folder.mkdir(parents=True, exist_ok=True)
        write_jsonl(folder / "decisions.jsonl", [header] + records)
        write_jsonl(folder / "shadow.jsonl", shadows)
        write_track(out / "ground_truth" / f"{run_id}_own.csv", sim["states"], "own")
        if sim["states"][0]["target"] is not None:
            write_track(out / "ground_truth" / f"{run_id}_target.csv", sim["states"], "target")
        (out / "ground_truth" / f"{run_id}_sim.json").write_text(json.dumps(
            {"test_id": test_id, "seed": seed, "outcome": sim["outcome"], "plant": sim["plant"],
             "engaged": [s["engaged"] for s in sim["states"]]}))
        outcome = {"goal": "goal", "collision:obstacle": "contact_panel", "collision:boundary": "contact_boundary",
                   "collision:target": "contact_target", "timeout": "timeout"}[sim["outcome"]]
        sheet.append({"run_id": run_id, "session": "synthetic", **sheet_fields(test_id, built), "repeat": 1,
                      "valid": 1, "outcome": outcome, "notes": f"simulated {test_id}, seed {seed}"})
        print(f"{run_id}: {sim['outcome']}, {len(records)} decisions, {time.time() - t0:.0f} s", flush=True)
    cols = ["run_id", "session", "scenario_id", "family", "encounter", "layout", "repeat", "valid", "outcome", "notes"]
    with open(out / "run_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sheet)
    print(f"{len(sheet)} synthetic runs -> {out}")
    return 0
```

</details>

### 9.2 `selftest.py`

<a id="selftest.check_rules"></a>

#### `check_rules()`

The rule checks must give the same result on the logs as in the simulator.

```python
check_rules(session, inputs) -> list
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `session` | `Path` | folder of the session |
| `inputs` |  | the runs of a session (`TrialInputs`) |

**Returns** `list` – one entry per check

**How it works**

The rule checks on the logged run and its ground truth must agree with `colregs_compliance.episode`
on the simulator's own trajectory (compliance, first manoeuvre, target side at the closest
approach, crossing ahead).

**Used by** [`main`](#selftest.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L48"><code>field_deployment/DYNAMIC/trial_analysis/selftest.py</code></a>, lines 48–66 (19 lines)</summary>

```python
def check_rules(session: Path, inputs) -> list:
    out = []
    for inp in inputs:
        field = tm.encounter_behaviour(inp)
        if field is None:
            continue
        ref = sim_reference(session, inp)
        own, tgt = inp.own_gt, inp.target
        cls, side = tio.ENCOUNTER_CLASS[inp.sheet["encounter"]]
        tr = {"own_x": own.x, "own_y": own.y, "own_h": own.heading_unwrapped % 360.0, "own_u": own.speed,
              "tgt_x": tgt.x, "tgt_y": tgt.y, "tgt_h": tgt.heading_unwrapped % 360.0,
              "engaged": np.array(ref["engaged"], dtype=bool), "path": inp.run.path}
        sim = cc.episode({"class": cls, "crossing_side": side, "outcome": ref["outcome"], "variant": "FIX",
                          "test_id": inp.run.run_id}, tr)
        diffs = {k: (field[k], sim[k]) for k in RULE_FIELDS if not (field[k] == sim[k] or
                 (isinstance(field[k], float) and np.isnan(field[k]) and np.isnan(sim[k])))}
        out.append({"run_id": inp.run.run_id, "agree": not diffs, "differences": diffs,
                    "cpa_field": round(field["cpa_m"], 4), "cpa_sim": round(sim["cpa_m"], 4)})
    return out
```

</details>

<a id="selftest.check_twins"></a>

#### `check_twins()`

A run simulated again must repeat itself.

```python
check_twins(session, inputs) -> list
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `session` | `Path` | folder of the session |
| `inputs` |  | the runs of a session (`TrialInputs`) |

**Returns** `list` – one entry per check

**How it works**

The twin of each run, with the **episode's own plant draw and seed**, must reproduce the episode:
the same outcome and the same track (the largest deviation is reported). The field metrics of the
run are compared with the twin's.

**Used by** [`main`](#selftest.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L69"><code>field_deployment/DYNAMIC/trial_analysis/selftest.py</code></a>, lines 69–85 (17 lines)</summary>

```python
def check_twins(session: Path, inputs) -> list:
    twinmod._init(twinmod.pb.DEFAULT_MODEL)
    out = []
    for inp in inputs:
        ref = sim_reference(session, inp)
        spec = twinmod.twin_spec(inp)
        row = twinmod._twin_job((spec, "episode_plant", None, int(ref["seed"]), True))
        tr = row.pop("_traj")
        n = min(len(tr["own_x"]), len(inp.own_gt.x))
        dev = float(np.max(np.hypot(tr["own_x"][:n] - inp.own_gt.x[:n], tr["own_y"][:n] - inp.own_gt.y[:n])))
        field = tm.run_metrics(inp)
        metric_diff = {m: round(float(field[m]) - float(row[m]), 4) for m in METRICS
                       if np.isfinite(field[m]) and np.isfinite(row[m])}
        out.append({"run_id": inp.run.run_id, "sim_outcome": ref["outcome"], "twin_outcome": row["outcome"],
                    "outcome_equal": ref["outcome"] == row["outcome"], "max_track_deviation_m": round(dev, 6),
                    "field_minus_sim_metrics": metric_diff})
    return out
```

</details>

<a id="selftest.check_open_loop"></a>

#### `check_open_loop()`

The logged commands must reproduce the track with the right vessel.

```python
check_open_loop(session, inputs) -> list
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `session` | `Path` | folder of the session |
| `inputs` |  | the runs of a session (`TrialInputs`) |

**Returns** `list` – one entry per check

**How it works**

The logged commands through the episode's own plant must predict the track far better than through
the identified parameters or another random draw.

**Used by** [`main`](#selftest.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L88"><code>field_deployment/DYNAMIC/trial_analysis/selftest.py</code></a>, lines 88–101 (14 lines)</summary>

```python
def check_open_loop(session: Path, inputs) -> list:
    out = []
    rng = np.random.default_rng(1)
    other = shipmod.sample_params(rng, scale=1.0)
    for inp in inputs:
        run = ol.bluefin_run(inp)
        if run is None:
            continue
        ref = sim_reference(session, inp)
        models = {"episode": {k: float(ref["plant"][k]) for k in shipmod.IDENTIFIED}, "identified": shipmod.IDENTIFIED,
                  "other": other}
        row = ol.per_run_table([run], models, horizon=3.0)[0]
        out.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    return out
```

</details>

<a id="selftest.check_layer"></a>

#### `check_layer()`

A layer stop counts only while the run goes on.

```python
check_layer(inputs) -> dict
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `inputs` | the runs of a session (`TrialInputs`) |

**Returns** `dict` – one entry per check

**How it works**

One logged run is given a goal stop five decisions before its end, and a layer stop before or after it. Only
the one before counts, in shadow and in control.

**Used by** [`main`](#selftest.main)

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L104"><code>field_deployment/DYNAMIC/trial_analysis/selftest.py</code></a>, lines 104–130 (27 lines)</summary>

```python
def check_layer(inputs) -> dict:
    """One logged run, given a goal stop five decisions before its end and a layer stop before or after it."""
    base, out = inputs[0], {}
    n = base.run.n
    source = ["policy"] * (n - 5) + ["auto stop: goal"] * 5

    def case(mode, commit_k, source):
        shadow = [{"changed": k >= commit_k, "brake": k >= commit_k, "why": "stop",
                   "committed": commit_k if k >= commit_k else None} for k in range(n)]
        run = dataclasses.replace(base.run, source=source, shadow=shadow, auto_stop={"kind": "goal"}, auto_stop_k=n - 5,
                                  header={**base.run.header, "safety": {"mode": mode}})
        return dataclasses.replace(base, run=run, sheet={**base.sheet, "outcome": "goal"})

    for mode in ("shadow", "active"):
        after, before = (tm.run_metrics(case(mode, k, source)) for k in (n - 2, n - 9))
        out[f"{mode}: after the goal not counted"] = (not after["shadow_stop_committed"] and after["shadow_would_change"] == 0
                                                      and after["bridge_stop"] == "goal" and "safety layer" not in after["log_check"])
        out[f"{mode}: before the goal counted"] = before["shadow_stop_committed"] and before["shadow_would_change"] == 5
    braked = tm.run_metrics(case("active", n - 9, ["policy"] * (n - 9) + ["layer brake"] * 4 + ["operator"] * 5))
    out["active: a layer stop before the operator's is named and flagged"] = (
        braked["bridge_stop"] == "layer" and "the safety layer stopped the vessel" in braked["log_check"])
    paused = dataclasses.replace(base, run=dataclasses.replace(base.run, pauses=1, source=["policy"] * (n - 6) + ["paused"] * 6))
    row = tm.run_metrics(paused)
    out["a paused run is named and flagged"] = row["bridge_stop"] == "paused" and "paused by the operator" in row["log_check"]
    out["C-20 on shadow runs only"] = make_tables.c20([dict(tm.run_metrics(case(m, n - 9, source)), valid=True)
                                                       for m in ("shadow", "active", "off")])["runs"] == 1
    return {k: bool(v) for k, v in out.items()}
```

</details>

<a id="selftest.check_twins_by_session"></a>

#### `check_twins_by_session()`

The twins of a run are looked up in its own session folder.

```python
check_twins_by_session(inputs) -> bool
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `inputs` | the runs of a session (`TrialInputs`) |

**Returns** `bool`

**How it works**

Two runs with twins in two different session folders must both find them.

**Used by** [`main`](#selftest.main)

<sub>Source: [`field_deployment/DYNAMIC/trial_analysis/selftest.py`](../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L133), lines 133–144</sub>

```python
def check_twins_by_session(inputs) -> bool:
    """Two sessions, one run each: both runs find their twins."""
    rows = [tm.run_metrics(i) for i in inputs[:2]]
    dirs = {}
    for r in rows:
        r["valid"] = True
        dirs[r["run_id"]] = Path(tempfile.mkdtemp(prefix="trial_selftest_"))
        folder = dirs[r["run_id"]] / r["run_id"]
        folder.mkdir()
        (folder / "twins_training.csv").write_text("outcome,rms_cte\ngoal,0.5\n", encoding="utf-8")
    table, _ = make_tables.f3(rows, dirs, [])
    return bool(table["training_twin_runs"].eq(1).all())
```

<a id="selftest.main"></a>

#### `main()`

Test the whole analysis on a made-up session.

```python
main() -> int
```

**Returns** `int`

**How it works**

The report goes to `selftest_report.json` beside the session. Result on 2026-11-28: rule checks
agree in every run, twin outcomes equal 12 of 12, largest twin track deviation 0.18 m.

<details>
<summary>Source: <a href="../asv-lidar/field_deployment/DYNAMIC/trial_analysis/selftest.py#L147"><code>field_deployment/DYNAMIC/trial_analysis/selftest.py</code></a>, lines 147–165 (19 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, default=synthetic.DEFAULT_OUT)
    args = ap.parse_args()
    inputs = tio.load_session(args.session)
    report = {"rules": check_rules(args.session, inputs), "open_loop": check_open_loop(args.session, inputs),
              "layer": check_layer(inputs), "twins_found_by_session": check_twins_by_session(inputs),
              "twins": check_twins(args.session, inputs)}
    report["summary"] = {
        "rule_checks_agree": f"{sum(r['agree'] for r in report['rules'])} / {len(report['rules'])}",
        "layer_checks": f"{sum(report['layer'].values())} / {len(report['layer'])}",
        "twins_found_by_session": report["twins_found_by_session"],
        "twin_outcomes_equal": f"{sum(r['outcome_equal'] for r in report['twins'])} / {len(report['twins'])}",
        "twin_max_track_deviation_m": max(r["max_track_deviation_m"] for r in report["twins"]),
    }
    out = args.session.parent / "selftest_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0
```

</details>

---

## 10. Glossary

| Term | Meaning |
| --- | --- |
| Family A, B, C | trial run types: no target; open-basin encounters; test-set layouts with a target |
| Cell | a test-set group of scenarios with the same layout and encounter type (for example `L1-HO`) |
| Ground truth | an independent measurement of a vessel's track, not the bridge's own estimate |
| Twin | a simulation of a field run with the same scenario, start and measured target track |
| Open loop | the logged commands replayed through a model without feedback |
| Phantom | a dynamic track that is not the target (a static object taken as moving) |
| CPA | closest point of approach between the two vessels |
| Binomial lower bound | the smallest success count consistent with the simulated rate at the 95 % level |
| Percentile among twins | the share of twins with a smaller metric value than the field run |

---

## Index

Every class and function explained above, by file.

**`field_deployment/DYNAMIC/trial_analysis/trial_io.py`**

| Name | Purpose |
| --- | --- |
| [`load_module()`](#trial_io.load_module) | Import a file under a unique name (the tiers' `common.py` would clash otherwise). |
| [`wrap180()`](#trial_io.wrap180) | Bring an angle difference to the range -180 to 180. |
| [`class FieldRun`](#trial_io.FieldRun) | Everything the bridge logged in one run, as arrays with one entry per decision. |
| [`load_run()`](#trial_io.load_run) | Read the logs of one run. |
| [`load_run_sheet()`](#trial_io.load_run_sheet) | Read the run sheet, one dictionary per run. |
| [`sim_cell()`](#trial_io.sim_cell) | The test set v4 cell of a family C run (`L1-HO`, ...); None for the other families. |
| [`class Track`](#trial_io.Track) | A track on the run's time base (s from the first decision), interpolated linearly. |
| [`ground_speed()`](#trial_io.ground_speed) | Speed over the track by centred differences spanning about 2 x `half_span_s`. |
| [`make_track()`](#trial_io.make_track) | A track from samples in any order. |
| [`load_track()`](#trial_io.load_track) | Read a measured track (ground truth). |
| [`own_track()`](#trial_io.own_track) | The own ship's track: its ground truth if given, else the registered pose of the log. |
| [`uniform_grid()`](#trial_io.uniform_grid) | The decision interval as a uniform grid from the first decision (0.5 s). |
| [`nearest_decision()`](#trial_io.nearest_decision) | Index of the last decision at or before each time (the state the vessel acted on). |
| [`class TrialInputs`](#trial_io.TrialInputs) | Everything known about one run. |
| [`load_session()`](#trial_io.load_session) | Every run of a session's run sheet with its logs and ground truth. |

**`field_deployment/DYNAMIC/trial_analysis/trial_metrics.py`**

| Name | Purpose |
| --- | --- |
| [`own_hull()`](#trial_metrics.own_hull) | `ASVLidarEnv.hull_polygon`: the rectangle the simulator's metrics and contacts use. |
| [`boundary_clearance()`](#trial_metrics.boundary_clearance) | `ASVLidarEnv._hull_boundary_distance`: hull to the boundary polygon, 0 once a corner is out. |
| [`project()`](#trial_metrics.project) | Arc length of the nearest path point for each position, and the path length. |
| [`path_course()`](#trial_metrics.path_course) | Compass course of the path segment nearest a position (A19's classification heading). |
| [`reached_goal()`](#trial_metrics.reached_goal) | `ASVLidarEnv._reached_goal` at each position. |
| [`scored_window()`](#trial_metrics.scored_window) | States the simulator scores (after the start, to the goal capture or the last decision under the policy) and the decisions whose actions led there. |
| [`run_metrics()`](#trial_metrics.run_metrics) | The measures of one run, as for a simulated episode. |
| [`log_check()`](#trial_metrics.log_check) | Where the run sheet's outcome and the bridge log disagree ("" when they do not). |
| [`target_metrics()`](#trial_metrics.target_metrics) | Closest distance to the target, contact with it, and how much of the run its track covers. |
| [`shadow_metrics()`](#trial_metrics.shadow_metrics) | The layer's interventions, would-be ones in shadow (C-20), reported apart from the policy. |
| [`encounter_behaviour()`](#trial_metrics.encounter_behaviour) | How the vessel behaved towards the target, by the rules of the simulator's checks. |
| [`c16_verdict()`](#trial_metrics.c16_verdict) | C-16: in each core encounter type of family B, at least 2 of the runs that reach the closest approach without a stop pass the rule conditions (registered with 3 runs per type). |
| [`perception()`](#trial_metrics.perception) | How well the target was detected and tracked. |

**`field_deployment/DYNAMIC/trial_analysis/twin.py`**

| Name | Purpose |
| --- | --- |
| [`class ScriptedTarget`](#twin.ScriptedTarget) | A target that follows a measured track instead of a behaviour model. |
| [`scripted_target()`](#twin.scripted_target) | Make a simulated target that repeats a measured track. |
| [`class TwinEnv`](#twin.TwinEnv) | `ASVLidarEnv` with a scripted target, a supplied start and fixed plant parameters. |
| [`bridge_scenario()`](#twin.bridge_scenario) | The scenario the bridge used, from its log. |
| [`twin_spec()`](#twin.twin_spec) | What is needed to simulate a run again. |
| [`load_params()`](#twin.load_params) | Read model parameters from a file. |
| [`run_twins()`](#twin.run_twins) | Simulate every run again, with every model and seed. |
| [`save()`](#twin.save) | Write the results, one folder per run. |
| [`compare()`](#twin.compare) | Field against one model's twins: outcome agreement and each metric's percentile. |
| [`main()`](#twin.main) | Simulate every run of a session again, and write the comparison. |

**`field_deployment/DYNAMIC/trial_analysis/open_loop.py`**

| Name | Purpose |
| --- | --- |
| [`bluefin_run()`](#open_loop.bluefin_run) | One run in the format of the identified model. |
| [`simulate_from_state()`](#open_loop.simulate_from_state) | `simulate.simulate_pop` for one parameter set, the first window from the measured state. |
| [`horizon_table()`](#open_loop.horizon_table) | Prediction error of every model against the length of the prediction. |
| [`per_run_table()`](#open_loop.per_run_table) | Per-run errors at one horizon (F3's open-loop column). |
| [`c18_open_loop_verdict()`](#open_loop.c18_open_loop_verdict) | C-18: is the calibrated model better than the training model at every window? |
| [`load_models()`](#open_loop.load_models) | The training model and, if given, the calibrated one. |
| [`main()`](#open_loop.main) | Play the logged commands through the vessel models, and write the prediction errors. |

**`field_deployment/DYNAMIC/trial_analysis/coverage.py`**

| Name | Purpose |
| --- | --- |
| [`quantities()`](#coverage.quantities) | Manoeuvring quantities for each parameter vector (rows of `theta`). |
| [`training_draws()`](#coverage.training_draws) | Random vessels, drawn as in training. |
| [`read_params()`](#coverage.read_params) | One parameter set (`{"params": {...}}` or a plain dict) or a list of them. |
| [`coverage()`](#coverage.coverage) | Compare the identified vessel with the vessels seen in training. |
| [`c19_verdict()`](#coverage.c19_verdict) | C-19: is every quantity inside the range seen in training? |
| [`main()`](#coverage.main) | Check whether the identified vessel lies inside the range of vessels seen in training. |

**`field_deployment/DYNAMIC/trial_analysis/make_tables.py`**

| Name | Purpose |
| --- | --- |
| [`c15_water()`](#make_tables.c15_water) | C-15, water part: every decision's observation inside its space; command path p99 < 0.5 s. |
| [`c17()`](#make_tables.c17) | C-17: pooled family C field successes not below the one-sided 95 % binomial lower bound of the pooled simulated rate of the same cells, for the same number of runs. |
| [`c20()`](#make_tables.c20) | C-20: how often the safety layer would have changed a command. |
| [`f1()`](#make_tables.f1) | Table F1: field and simulated results per scenario. |
| [`markdown()`](#make_tables.markdown) | A table as Markdown text. |
| [`main()`](#make_tables.main) | Write the tables F1 to F5 and the verdicts of the field claims. |

**`field_deployment/DYNAMIC/trial_analysis/synthetic.py`**

| Name | Purpose |
| --- | --- |
| [`default_cases()`](#synthetic.default_cases) | The test episodes used when none are named. |
| [`sheet_fields()`](#synthetic.sheet_fields) | The run-sheet entries of a test episode. |
| [`simulate()`](#synthetic.simulate) | The episode, as `p3_parity_replay.simulate` runs it in shadow mode, with the true tracks. |
| [`bridge_logs()`](#synthetic.bridge_logs) | The logs the bridge would write for a simulated episode. |
| [`write_jsonl()`](#synthetic.write_jsonl) | Write one JSON object per line. |
| [`write_track()`](#synthetic.write_track) | Write a track as a `.csv` file. |
| [`main()`](#synthetic.main) | Write a made-up session from simulated episodes, to test the analysis on. |

**`field_deployment/DYNAMIC/trial_analysis/selftest.py`**

| Name | Purpose |
| --- | --- |
| [`check_rules()`](#selftest.check_rules) | The rule checks must give the same result on the logs as in the simulator. |
| [`check_twins()`](#selftest.check_twins) | A run simulated again must repeat itself. |
| [`check_open_loop()`](#selftest.check_open_loop) | The logged commands must reproduce the track with the right vessel. |
| [`check_layer()`](#selftest.check_layer) | A layer stop counts only while the run goes on. |
| [`check_twins_by_session()`](#selftest.check_twins_by_session) | The twins of a run are looked up in its own session folder. |
| [`main()`](#selftest.main) | Test the whole analysis on a made-up session. |
