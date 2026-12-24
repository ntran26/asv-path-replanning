<!-- Built by documentation/tools/build_code_docs.py from templates/vessel_model.md and the source code; edit the template or templates/descriptions, not this file. -->
# The vessel model: identification, validation and use

Code explanation for the Bluefin's manoeuvring model: how it was identified from the July 2026
field logs, how it was validated and accepted, how the simulator uses it, and the later analyses
that tested it (refit v4, the February 2026 radio-control logs). Paths are relative to
`asv-lidar/`; the scripts are in `static_dynamic_obstacles/bluefin/`.

| File | Role |
| --- | --- |
| `bluefin/build_dataset.py` | reads the July logs into runs: pose, transmitted command, propeller setting |
| `bluefin/dynamics.py` | the equations of motion, the actuator and the RK4 step; vectorised over many vessels |
| `bluefin/simulate.py` | replays runs through the model in batches; the fitting objective and the manoeuvring priors |
| `bluefin/fit_model.py` | the optimiser (differential evolution and a polish) and the first fit |
| `bluefin/fit_final.py` | the final fit: pooled objective, three starts, run-level bootstrap |
| `bluefin/baseline_v2.py` | replays the same runs through the previous model (v2) |
| `bluefin/validate.py` | six validation tests on the held-out day |
| `bluefin/make_model.py` | writes `ship_model_v3.py` from the fit |
| `bluefin/ship_model_v3.py` | the identified model: parameters, bootstrap, `sample_params`, `ShipModel` |
| `bluefin/vessel_sim.py` | a wrapper at the 2 Hz control rate, used by the acceptance tests |
| `bluefin/acceptance.py` | seven checks before any training run |
| `bluefin/figures.py` | the report's figures |
| `bluefin/refit_v4/refit_v4.py` | a refit with the retrieval windows trimmed (not adopted) |
| `bluefin/feb2026/*.py` | the February 2026 radio-control logs against the model, and an analysis refit |
| `bluefin/explain/explain_numbers.py` | derived numbers for `MODEL_EXPLAINED.md` |
| `src/ship.py` | the training plant: imports the model, adds sub-steps and reverse braking (`rl_policy_vessel_sensors.md`, section 4) |

The written records beside the code: `bluefin/REPORT.md` (the identification),
`bluefin/REVIEW.md` (its independent review and refit v4), `bluefin/MODEL_EXPLAINED.md` (the
model for a ship-manoeuvring reader), `bluefin/feb2026/REPORT_FEB2026.md` and
`bluefin/CALIBRATION_FIT_INPUTS.md` (what the calibration-session fit will read).

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Obtain the vessel's equations of motion from field logs, and check them. |
| **Input** | the logs of 2 and 3 July 2026: poses and commands |
| **Output** | `bluefin/ship_model_v3.py`: the parameters and their uncertainty |
| **Used by** | `src/ship.py`, the simulator's vessel |
| **Read first** | [rl_policy_vessel_sensors.md](rl_policy_vessel_sensors.md), sections 1 and 2 |
| **Related** | [field_trials_manoeuvre.md](field_trials_manoeuvre.md): the calibration sessions |

## Contents

- [1. The pipeline at a glance](#1-the-pipeline-at-a-glance)
- [2. The data (`build_dataset.py`)](#2-the-data-build_datasetpy)
- [3. The equations of motion (`dynamics.py`)](#3-the-equations-of-motion-dynamicspy)
- [4. Replay and the objective (`simulate.py`)](#4-replay-and-the-objective-simulatepy)
- [5. The optimiser and the first fit (`fit_model.py`)](#5-the-optimiser-and-the-first-fit-fit_modelpy)
- [6. The final fit (`fit_final.py`)](#6-the-final-fit-fit_finalpy)
- [7. The previous model as a baseline (`baseline_v2.py`)](#7-the-previous-model-as-a-baseline-baseline_v2py)
- [8. Validation (`validate.py`)](#8-validation-validatepy)
- [9. The model file (`make_model.py`, `ship_model_v3.py`)](#9-the-model-file-make_modelpy-ship_model_v3py)
- [10. The control-rate wrapper and the acceptance tests (`vessel_sim.py`, `acceptance.py`)](#10-the-control-rate-wrapper-and-the-acceptance-tests-vessel_simpy-acceptancepy)
- [11. Where the model is used](#11-where-the-model-is-used)
- [12. Refit v4 (`refit_v4/refit_v4.py`)](#12-refit-v4-refit_v4refit_v4py)
- [13. The February 2026 logs (`feb2026/`)](#13-the-february-2026-logs-feb2026)
- [14. Derived numbers and figures (`explain/explain_numbers.py`, `figures.py`)](#14-derived-numbers-and-figures-explainexplain_numberspy-figurespy)
- [15. Known limits](#15-known-limits)
- [16. Glossary](#16-glossary)
- [Index](#index)

---

## 1. The pipeline at a glance

```text
 July logs: 2026-07-02 (14 moving runs, fit)   2026-07-03 (6 moving runs, holdout)
        │  build_dataset.load_all: pose 2 Hz, transmitted $CMD rudder, rpm
        ▼
 simulate.make_batch ──▶ simulate_pop (RK4 at 0.05 s, many parameter sets at once)
        │                    │
        │                    ▼
        │          objective_multi: windowed (3 s, 10 s) + free-run heading and position error,
        │                           turn-rate p90 and drift-angle spread, manoeuvring priors
        ▼
 fit_final: start 0, 1, 2 (differential evolution + polish) → out/best.json
            boot 0 28 (28 run-level resamples, polished from the optimum) → out/boot.json
            main → params_final.json (parameters, 90 % intervals, bootstrap vectors)
        ▼
 validate.py (v3 against v2 and naive predictors, holdout) → validation.json
 figures.py → fig1..fig5
 make_model.py → ship_model_v3.py (values baked in)
 acceptance.py (A1–A7) → pass before any training run
        ▼
 src/ship.py imports dynamics + ship_model_v3 → env.py: a new vessel per episode (sample_params)
```

The numbering of the model: **v2** is the Paper 2 hull (`ship_model.py`, MMG coefficients from
an earlier model of the same hull, `Blue02.m`), **v3** is the identified model the simulator uses,
**v4** and **v4b** are the refits of `refit_v4/`, not adopted, and **v3f** is the February
analysis candidate, never a training plant.

Reproduction order, from `REPORT.md` section 10: `fit_final start {0,1,2} 110`, then
`fit_final boot 0 28`, then `fit_final`, `validate`, `figures`, `make_model`, `acceptance`. The
early scripts read the logs from `data/<session>/` below the working folder; since the field
folders were split, the July logs are in `field_deployment/STATIC/2026-07-02` and
`2026-07-03`, which `refit_v4.py` and the February scripts name directly.

---

## 2. The data (`build_dataset.py`)

The module docstring records what inspecting the July logs established:

- telemetry and control both ran at 2 Hz (0.5 s);
- the pose is quantised to 0.1 m and 0.1°;
- the command actually transmitted is in each `#ACTION` record as the literal `$CMD` text, and it
  equals the rate-limited rudder in every sample; the raw policy rudder only in some runs,
  because the July bridge's rate limiter was switched off in some versions;
- the pose fields inside `#ACTION` are a latched copy that repeats, so the pose is taken from the
  raw pose lines with their own stamps;
- one log file can hold several bridge launches, each restarting the pose at the origin, so
  files are split at clock gaps.

The patterns for a `key=value` record and for the transmitted command, the pose line (in the July
layout the decoder reads, y and yaw negated), the pose quantisation, the nominal interval, the
gap that marks a new launch (5 s) and the shortest usable segment (20 samples).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L42"><code>static_dynamic_obstacles/bluefin/build_dataset.py</code></a>, lines 42–55 (14 lines)</summary>

```python
_SPLIT = re.compile(r",(?=[A-Za-z_][A-Za-z_0-9]*=)")

_RE_CMD = re.compile(r"'\$CMD,(?P<rud>[-+0-9.]+),(?P<thr>[-+0-9.]+)'")

_RE_POSE = re.compile(
    r"^\[(?P<ts>\d{2}:\d{2}:\d{2}\.\d{6})\]"
    r"(?P<y>[-+]\d+\.\d+),(?P<x>[-+]\d+\.\d+),(?P<yaw>[-+]\d+\.\d+)\s*$"
)

POSE_QUANT_M = 0.1
POSE_QUANT_DEG = 0.1
NOMINAL_DT = 0.5
SPLIT_GAP_S = 5.0          # clock gap that indicates a new bridge launch
MIN_SAMPLES = 20
```

</details>

<a id="build_dataset.Run"></a>

### `class Run`

One continuous field run.

```python
class Run(
    name, session, t, x, y, yaw, tc, rudder_cmd, rpm_cmd, meta=field(default_factory=dict))
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | `str` |  | name of the log and segment |
| `session` | `str` |  | date of the session |
| `t` | `np.ndarray` |  | s from run start |
| `x`, `y` | `np.ndarray` |  | m |
| `yaw` | `np.ndarray` |  | deg, unwrapped |
| `tc` | `np.ndarray` |  | s from run start |
| `rudder_cmd` | `np.ndarray` |  | percent, transmitted ($CMD field 1) |
| `rpm_cmd` | `np.ndarray` |  | commanded propeller rpm |
| `meta` | `Dict` | `field(default_factory=dict)` | settings and times found in the log |

**How it works**

One continuous run: the pose stream (time from the run's start, x, y, unwrapped yaw) and the
command stream (its own times, the transmitted rudder percent, the propeller setting), each on
its own clock. `rudder_at` and `rpm_at` give the command in force at any time (zero-order hold:
a command holds until the next one). `path_length` sums the pose steps.

**Used by** [`load_segments`](#build_dataset.load_segments), [`open_loop.bluefin_run`](field_trial_analysis.md#open_loop.bluefin_run)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L58"><code>static_dynamic_obstacles/bluefin/build_dataset.py</code></a>, lines 58–94 (37 lines)</summary>

```python
@dataclass
class Run:
    """One continuous field run."""
    name: str
    session: str
    # pose stream (2 Hz, own timestamps)
    t: np.ndarray            # s from run start
    x: np.ndarray            # m
    y: np.ndarray            # m
    yaw: np.ndarray          # deg, unwrapped
    # command stream (2 Hz, own timestamps)
    tc: np.ndarray           # s from run start
    rudder_cmd: np.ndarray   # percent, transmitted ($CMD field 1)
    rpm_cmd: np.ndarray      # commanded propeller rpm
    meta: Dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def rudder_at(self, t) -> np.ndarray:
        """Zero-order hold of the commanded rudder at arbitrary times."""
        idx = np.searchsorted(self.tc, t, side="right") - 1
        idx = np.clip(idx, 0, len(self.tc) - 1)
        return self.rudder_cmd[idx]

    def rpm_at(self, t) -> np.ndarray:
        idx = np.searchsorted(self.tc, t, side="right") - 1
        idx = np.clip(idx, 0, len(self.tc) - 1)
        return self.rpm_cmd[idx]

    def path_length(self) -> float:
        return float(np.sum(np.hypot(np.diff(self.x), np.diff(self.y))))
```

</details>

**`_ts_to_seconds` and `_parse_kv`**

A `[HH:MM:SS.ffffff]` stamp in seconds of the day, and a `#CONFIG` or `#ACTION` body as a
dictionary. The split is at a comma followed by `name=`, so a value with commas inside it (the
`$CMD` text) stays whole.

<a id="build_dataset._ts_to_seconds"></a>

### `_ts_to_seconds()`

Time stamp to seconds of the day.

```python
_ts_to_seconds(ts) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ts` | `str` | time stamp, `HH:MM:SS.ffffff` |

**Returns** `float`

**Used by** [`load_segments`](#build_dataset.load_segments)

<sub>Source: [`static_dynamic_obstacles/bluefin/build_dataset.py`](../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L97), lines 97–100</sub>

```python
def _ts_to_seconds(ts: str) -> float:
    hh, mm, rest = ts.split(":")
    ss, us = rest.split(".")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(us) / 1e6
```

<a id="build_dataset._parse_kv"></a>

### `_parse_kv()`

A `#CONFIG` or `#ACTION` line as a dictionary.

```python
_parse_kv(body) -> Dict[str, str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `body` | `str` | the line after its tag |

**Returns** `Dict[str, str]`

**Used by** [`load_segments`](#build_dataset.load_segments)

<sub>Source: [`static_dynamic_obstacles/bluefin/build_dataset.py`](../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L103), lines 103–109</sub>

```python
def _parse_kv(body: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for tok in _SPLIT.split(body.strip()):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out
```

<a id="build_dataset.load_segments"></a>

### `load_segments()`

Cut one log into continuous runs.

```python
load_segments(path) -> List[Run]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `path` | `str` | the log file |

**Returns** `List[Run]`

**How it works**

1. Every line is read: `#CONFIG` keeps the bridge's settings; `#ACTION` gives a command sample
   (the `$CMD` rudder if present, else `limited_rudder`, else `rudder`, with its rpm); a pose
   line gives a pose sample with y and yaw negated.
2. The pose stream is cut wherever the clock jumps by more than 5 s or goes backwards.
3. Each segment with at least 20 poses, and at least 20 commands within it (±1 s), becomes a
   `Run` named `<session>/<file>`, with `#k` when a file holds several. Times count from the
   segment's first pose.

**Used by** [`load_all`](#build_dataset.load_all)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L112"><code>static_dynamic_obstacles/bluefin/build_dataset.py</code></a>, lines 112–182 (71 lines)</summary>

```python
def load_segments(path: str) -> List[Run]:
    pose: List[tuple] = []      # (t_abs, x, y, yaw)
    cmd: List[tuple] = []       # (t_abs, rudder, rpm)
    config: Dict[str, str] = {}

    for line in open(path, errors="ignore"):
        line = line.rstrip("\n")
        if line.startswith("#CONFIG"):
            config = _parse_kv(line[len("#CONFIG,"):])
            continue
        if line.startswith("#ACTION"):
            d = _parse_kv(line[len("#ACTION,"):])
            if "ts" not in d:
                continue
            rud = None
            m = _RE_CMD.match(d.get("cmd", ""))
            if m:
                rud = float(m.group("rud"))
            elif "limited_rudder" in d:
                rud = float(d["limited_rudder"])
            elif "rudder" in d:
                rud = float(d["rudder"])
            if rud is None:
                continue
            try:
                cmd.append((_ts_to_seconds(d["ts"]), rud, float(d.get("rpm", "nan"))))
            except ValueError:
                continue
            continue
        m = _RE_POSE.match(line.strip())
        if m:
            pose.append((_ts_to_seconds(m.group("ts")),
                         float(m.group("x")),
                         -float(m.group("y")),
                         -float(m.group("yaw"))))

    if len(pose) < MIN_SAMPLES or not cmd:
        return []

    pose_a = np.array(pose)
    cmd_a = np.array(cmd)

    tp = pose_a[:, 0]
    cuts = [0] + [i for i in range(1, len(tp))
                  if (tp[i] - tp[i - 1]) > SPLIT_GAP_S or (tp[i] - tp[i - 1]) <= 0] + [len(tp)]

    runs: List[Run] = []
    multi = (len(cuts) - 1) > 1
    for k in range(len(cuts) - 1):
        seg = pose_a[cuts[k]:cuts[k + 1]]
        if len(seg) < MIN_SAMPLES:
            continue
        t0, t1 = seg[0, 0], seg[-1, 0]
        cm = cmd_a[(cmd_a[:, 0] >= t0 - 1.0) & (cmd_a[:, 0] <= t1 + 1.0)]
        if len(cm) < MIN_SAMPLES:
            continue

        session = os.path.basename(os.path.dirname(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        name = f"{session}/{stem}" + (f"#{k+1}" if multi else "")

        yaw = np.rad2deg(np.unwrap(np.deg2rad(seg[:, 3])))
        runs.append(Run(
            name=name, session=session,
            t=seg[:, 0] - t0, x=seg[:, 1], y=seg[:, 2], yaw=yaw,
            tc=cm[:, 0] - t0, rudder_cmd=cm[:, 1], rpm_cmd=cm[:, 2],
            meta={"path": path, "config": config,
                  "t_abs_start": float(t0),
                  "dt_med": float(np.median(np.diff(seg[:, 0])))},
        ))
    return runs
```

</details>

**`load_all` and `classify`**

Every log of the two sessions, and the label of each run. A run is **moving** when it leaves a
1 m square and travels more than 2 m. The calibration file holds a long period held at the bench
with the rudder pinned: no dynamics, so it is labelled static and left out of the fit. The
identification uses 14 moving runs of 2026-07-02 and holds out 6 of 2026-07-03: a different day,
so a different set-up, battery and water, the strongest split the data allows.

<a id="build_dataset.load_all"></a>

### `load_all()`

Every run of the chosen sessions.

```python
load_all(data_dir='data', sessions=('2026-07-02', '2026-07-03')) -> List[Run]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `data_dir` | `str` | `'data'` | folder with one subfolder per session |
| `sessions` |  | `('2026-07-02', '2026-07-03')` | names of the sessions |

**Returns** `List[Run]`

**Used by** `figures.main`, [`fit_final.cmd_start`](#fit_final.cmd_start), [`fit_final.cmd_boot`](#fit_final.cmd_boot), [`fit_final.main`](#fit_final.main), [`fit_model.main`](#fit_model.main) and 2 more

<sub>Source: [`static_dynamic_obstacles/bluefin/build_dataset.py`](../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L185), lines 185–190</sub>

```python
def load_all(data_dir: str = "data", sessions=("2026-07-02", "2026-07-03")) -> List[Run]:
    runs: List[Run] = []
    for s in sessions:
        for p in sorted(glob.glob(os.path.join(data_dir, s, "*.log"))):
            runs.extend(load_segments(p))
    return runs
```

<a id="build_dataset.classify"></a>

### `classify()`

Label a run 'moving' or 'static'.

```python
classify(run) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Run` | one field run (`Run`) |

**Returns** `str`

**Used by** `figures.main`, [`fit_final.cmd_start`](#fit_final.cmd_start), [`fit_final.cmd_boot`](#fit_final.cmd_boot), [`fit_final.main`](#fit_final.main), [`fit_model.main`](#fit_model.main) and 2 more

<sub>Source: [`static_dynamic_obstacles/bluefin/build_dataset.py`](../asv-lidar/static_dynamic_obstacles/bluefin/build_dataset.py#L193), lines 193–201</sub>

```python
def classify(run: Run) -> str:
    """Label a run 'moving' or 'static'.

    A static run never leaves a 1 m disc: the calibration file contains a long
    held/bench period at 12 rpm with the rudder pinned, which carries no
    dynamics but is useful for drift characterisation.
    """
    span = max(run.x.max() - run.x.min(), run.y.max() - run.y.min())
    return "moving" if (span > 1.0 and run.path_length() > 2.0) else "static"
```

---

## 3. The equations of motion (`dynamics.py`)

### 3.1 What changed from v2, and why

The module docstring lists eight structural changes from the Paper 2 model, each found while
identifying this one:

1. **The MMG hull block is removed.** At model scale the nondimensional derivatives of
   `Blue02.m` produce about 0.09 N and 0.07 N m, three orders of magnitude below the tunable
   linear terms beside them, so v2's behaviour came entirely from those tunable terms. v3 replaces
   the block with damping terms in physical units that can be identified.
2. **The actuator is explicit:** transport delay, first-order lag and rate limit are separate
   parameters. v2's `delta_dot = clip(delta_cmd - delta, ±rate)` was a lag with an implicit 1 s
   time constant, not a rate limit.
3. **The drift-induced yaw moment** `N_uv` is kept: it decides whether a turn tightens or widens.
4. **Damping is speed-dependent**, as in the MMG form (proportional to u r, not r). With
   speed-independent damping every fit drove `N_r` to zero and put all yaw damping in the drift
   term.
5. **Speed loss in a turn comes from cross-flow drag** (`X_vv`, `X_rr`). With rudder drag alone,
   the fit made rudder drag as large as the thrust.
6. **The Coriolis terms are complete:** the yaw **Munk moment** (m11 − m22) u v is added.
   Without it the model gains energy in a sustained turn and runs away at full rudder.
7. **The rudder is advanced outside the RK4 stages**, exactly; as an ordinary state with a fast
   servo it was stiff and settled at 32.6° for a 40° command.
8. **The rudder's dynamic pressure uses the axial inflow only.** v2's total inflow made the
   rudder force grow with the square of the yaw rate and diverge in a turn (about 200 N on a
   64 kg vessel).

**Sign convention.** The policy's rudder action a0 is +100·a0 % in the simulator; the bridge
transmits −100·a0 % (`rudder_sign = -1`). So the simulator rudder of a logged command is
`rud_sim = -cmd`. `cmd_percent_to_angle` takes the transmitted command and carries no minus sign;
`ShipModel.update` negates the simulator percent first. With this convention a positive
transmitted command gives a negative yaw rate in both model and measurement (correlation +0.67);
the opposite convention makes the model turn the wrong way, worse than a model that never turns.

The state of each vessel is the 7-vector $s = [u, v, r, \psi, \delta, x, y]$: surge and sway
(m/s), yaw rate (rad/s), heading (rad, clockwise from +y), the actual rudder angle (rad) and the
position (m). Every function works on arrays of shape (7, N), N vessels at once.

### 3.2 Constants and parameters

- **Geometry** used by the simulator for collisions and the sensor: hull 1.725 × 0.50 m, collision
  margin 0.15 m, LiDAR half a length ahead of the origin.
- **Kept from `Blue02.m`:** mass 64.55 kg, added masses (surge 3.66 kg, sway 62.7 kg), yaw inertia
  with added inertia 10.23 kg m², draft. The effective masses are
  $m_{11} = 68.2$ kg, $m_{22} = 127.3$ kg, $m_{33} = 10.23$ kg m².
- **Rudder:** area 0.0091 m², lift slope 2.69, wake fraction 0.22, its position for the inflow.
- **Rudder to hull, held fixed:** the hull's amplification of the rudder's sway force $a_H$ and
  the lever arm $x_{arm} = |x_R + a_H x_H| = 1.207$ m. Letting these float as well made the fit
  degenerate (it produced yaw through sway instead of through the rudder's moment), so rudder
  effectiveness is carried by the single gain `k_R`.
- Full rudder is 40°; numerical guards bound the flow speed and the states.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L107"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 107–154 (48 lines)</summary>

```python
# ---------------------------------------------------------------------------
# Geometry (unchanged — used by the simulator for collision/LiDAR geometry)
# ---------------------------------------------------------------------------
VESSEL_LENGTH = 1.725
VESSEL_WIDTH = 0.50
HULL_MARGIN = 0.15
HULL_FORWARD_SHIFT = 0.0
LIDAR_OFFSET_M = VESSEL_LENGTH / 2.0

# ---------------------------------------------------------------------------
# Physical constants kept from Blue02.m
# ---------------------------------------------------------------------------
RHO = 1000.0
MASS = 64.55
M_X = 3.662             # surge added mass
M_Y = 62.7366           # sway added mass
IZ_JZ = 10.2347         # yaw inertia + added inertia
L = VESSEL_LENGTH
DRAFT = 0.193

M11 = MASS + M_X
M22 = MASS + M_Y
M33 = IZ_JZ

# Rudder geometry from Blue02.m
A_R = 0.0091            # rudder area (m^2)
F_ALPHA = 2.69279       # lift slope
W_R = 0.22              # wake fraction at the rudder
K_X = 0.6177            # propeller race factor
L_R = -0.77735          # rudder longitudinal position for inflow (m)

# Rudder-to-hull geometry, held FIXED at physical values so that rudder
# effectiveness is carried by a single identifiable gain (k_R). Letting the
# sway gain, the yaw arm and the lift scale all float made the fit degenerate:
# the optimiser drove the direct yaw moment to zero and produced yaw
# indirectly through sway, which is not the physics.
A_H = 0.443853          # hull sway-force amplification
X_H = -0.776            # hull force application point (m)
X_RUD = -0.8625         # rudder position, stern (m) = -L/2
RUD_ARM = abs(X_RUD + A_H * X_H)   # = 1.207 m

MAX_RUD_ANGLE_DEG = 40.0

# Numerical guards
MIN_FLOW_SPEED = 0.05
MAX_SURGE_SPEED = 5.0
MAX_SWAY_SPEED = 3.0
MAX_YAW_RATE_RAD = np.deg2rad(160.0)
```

</details>

| Group | Parameters | Meaning |
| --- | --- | --- |
| Thrust | `T12`, `t_boost`, `u_boost` | thrust at 12 rpm units; a low-speed boost (fixed at 0 in the fit) |
| Surge damping | `X_uu`, `X_vv`, `X_rr`, `X_delta` | quadratic drag; cross-flow drag from sway and from yaw; rudder drag |
| Sway damping | `Y_v`, `Y_vv` | speed-dependent and quadratic |
| Rudder | `k_R`, `k_race` | rudder effectiveness; propeller-race inflow at 12 rpm units |
| Yaw damping | `N_r`, `N_rr`, `N_uv` | speed-dependent, quadratic, and the drift-induced moment |
| Actuator | `rud_rate`, `rud_tau`, `rud_delay` | servo rate limit, first-order lag, transport delay |

`DEFAULT_PARAMS` is only a starting point for the optimiser.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L158"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 158–202 (45 lines)</summary>

```python
# Parameters
# ---------------------------------------------------------------------------
# Identified on 2026-07-02 (see fit_model.py); values below are the defaults
# written back by the fitter.
PARAM_NAMES = (
    "T12",          # thrust at 12 rpm, high-speed limit             [N]
    "t_boost",      # low-speed thrust boost amplitude              [-]
    "u_boost",      # low-speed thrust boost e-folding speed        [m/s]
    "X_uu",         # quadratic surge damping                       [N/(m/s)^2]
    "X_vv",         # cross-flow surge drag from sway               [N/(m/s)^2]
    "X_rr",         # cross-flow surge drag from yaw                [N/(m/s)^2]
    "X_delta",      # rudder-induced surge drag                     [-]
    "Y_v",          # sway damping, speed-dependent                 [N/(m^2/s^2)]
    "Y_vv",         # quadratic sway damping                        [N/(m/s)^2]
    "k_R",          # rudder effectiveness scale                     [-]
    "k_race",       # propeller race inflow at 12 rpm-units           [m/s]
    "N_r",          # yaw damping, speed-dependent                  [N.m/(m/s)/(rad/s)]
    "N_rr",         # quadratic yaw damping                         [N.m/(rad/s)^2]
    "N_uv",         # drift-induced yaw moment                      [N.m/(m^2/s^2)]
    "rud_rate",     # servo rate limit                              [deg/s]
    "rud_tau",      # servo first-order lag                         [s]
    "rud_delay",    # transport delay, command -> deflection        [s]
)

# v2 behaviour reproduced in the v3 structure is not meaningful (v2's hull block
# is inert), so the "prior" below is only a starting point for the optimiser.
DEFAULT_PARAMS: Dict[str, float] = {
    "T12": 11.0,
    "t_boost": 1.0,
    "u_boost": 0.5,
    "X_uu": 5.0,
    "X_vv": 30.0,
    "X_rr": 10.0,
    "X_delta": 0.2,
    "Y_v": 55.0,
    "Y_vv": 40.0,
    "k_R": 1.0,
    "k_race": 1.0,
    "N_r": 15.0,
    "N_rr": 10.0,
    "N_uv": 5.0,
    "rud_rate": 45.0,
    "rud_tau": 0.20,
    "rud_delay": 0.30,
}
```

</details>

**`as_vector` and `as_dict`**

Between a parameter dictionary and a vector in `PARAM_NAMES` order, the form the optimiser works
on.

<a id="dynamics.as_vector"></a>

#### `as_vector()`

Parameters as a vector, in the order of `PARAM_NAMES`.

```python
as_vector(p) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `np.ndarray`

**Used by** [`fit_final.multistart`](#fit_final.multistart), [`fit_final.cmd_start`](#fit_final.cmd_start), [`simulate.simulate`](#simulate.simulate), [`simulate.objective`](#simulate.objective), `calibration_report.Windows.errors` and 5 more

<sub>Source: [`static_dynamic_obstacles/bluefin/dynamics.py`](../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L205), lines 205–206</sub>

```python
def as_vector(p: Dict[str, float]) -> np.ndarray:
    return np.array([p[k] for k in PARAM_NAMES], dtype=float)
```

<a id="dynamics.as_dict"></a>

#### `as_dict()`

A parameter vector as a dictionary by name.

```python
as_dict(v) -> Dict[str, float]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `v` | `np.ndarray` | the parameter vector |

**Returns** `Dict[str, float]`

**Used by** [`fit_final.main`](#fit_final.main), [`fit_model.main`](#fit_model.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/dynamics.py`](../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L209), lines 209–210</sub>

```python
def as_dict(v: np.ndarray) -> Dict[str, float]:
    return {k: float(x) for k, x in zip(PARAM_NAMES, v)}
```

### 3.3 Forces

<a id="dynamics.rudder_normal_force"></a>

#### `rudder_normal_force()`

Rudder normal force (N), positive for positive angle of attack.

```python
rudder_normal_force(u, v, r, delta, rpm, p) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `u` | `np.ndarray` | surge speed [m/s] |
| `v` | `np.ndarray` | sway speed [m/s] |
| `r` | `np.ndarray` | yaw rate [rad/s] |
| `delta` | `np.ndarray` | rudder angle [rad] |
| `rpm` | `np.ndarray` | propeller command [rpm-units] |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `np.ndarray`

**How it works**

$$u_R = \max\bigl(0.05,\ (1 - w_R)\,u + k_{race}\sqrt{n/12}\bigr),\qquad
\alpha_R = \delta - \operatorname{atan2}(v + l_R r,\ u_R),\qquad
F_N = \tfrac12\rho A_R f_\alpha u_R^2 \sin\alpha_R$$

- The inflow at the rudder is the hull's slowed flow plus the **propeller race**, which keeps the
  rudder effective at low speed (every July run starts from rest with the rudder hard over). The
  race scales with the square root of the command (momentum theory), and `n` is the command on
  its 0–24 scale, not shaft rpm.
- The angle of attack is the rudder angle minus the local flow angle; the pressure uses the axial
  inflow only (change 8).

**Used by** [`derivatives`](#dynamics.derivatives)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L216"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 216–238 (23 lines)</summary>

```python
def rudder_normal_force(u: np.ndarray, v: np.ndarray, r: np.ndarray,
                        delta: np.ndarray, rpm: np.ndarray,
                        p: Dict[str, float]) -> np.ndarray:
    """Rudder normal force (N), positive for positive angle of attack.

    Inflow keeps v2's propeller-race term so the rudder retains authority near
    zero speed — the field runs all start from rest with the rudder hard over,
    so this part of the model is exercised by the data.
    """
    u_eff = np.maximum(u, 0.0)
    # Propeller race. The `rpm` field is a command unit on a 0-24 scale, not
    # shaft RPM: treating it as rev/s makes the race contribute 0.07 m/s, i.e.
    # nothing, and the rudder then loses all authority as the vessel slows in a
    # turn. `k_race` is the race inflow at the nominal 12 rpm-units, scaled as
    # sqrt of the command ratio (momentum theory: race speed ~ sqrt(thrust)).
    race = p["k_race"] * np.sqrt(np.maximum(rpm, 0.0) / 12.0)
    u_r = np.maximum(MIN_FLOW_SPEED, (1.0 - W_R) * u_eff + race)
    v_r = v + L_R * r
    # Angle of attack uses the flow direction; dynamic pressure uses the axial
    # inflow only. Scaling pressure by (u_r^2 + v_r^2) makes rudder force grow
    # with yaw rate squared and diverges in a sustained turn.
    alpha = delta - np.arctan2(v_r, u_r)
    return 0.5 * RHO * A_R * F_ALPHA * (u_r * u_r) * np.sin(alpha)
```

</details>

<a id="dynamics.thrust"></a>

#### `thrust()`

Propeller thrust (N).

```python
thrust(rpm, u, p) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `rpm` | `np.ndarray` | propeller command [rpm-units] |
| `u` | `np.ndarray` | surge speed [m/s] |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `np.ndarray`

**Example**

```python
>>> round(float(thrust(np.array([12.0]), np.array([1.0]), {"T12": 5.0, "t_boost": 0.0, "u_boost": 0.5})[0]), 3)
5.0
```

**How it works**

$$T = T_{12}\,(n/12)^2\,\bigl(1 + t_{boost}\,e^{-u/u_{boost}}\bigr)$$

Anchored at 12 rpm units because 18 of the 20 usable runs held that setting; the square law is
assumed, not identified, and negative commands give no thrust.

**Used by** [`ship.forward_thrust`](rl_policy_vessel_sensors.md#ship.forward_thrust), [`derivatives`](#dynamics.derivatives)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L241"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 241–255 (15 lines)</summary>

```python
def thrust(rpm: np.ndarray, u: np.ndarray, p: Dict[str, float]) -> np.ndarray:
    """Propeller thrust (N).

    T = T12 * (rpm/12)^2 * (1 + t_boost * exp(-u / u_boost))

    The low-speed boost shape is retained from v2. `T12` is anchored at 12 rpm
    because 18 of the 20 usable runs held exactly that setting; the square-law
    RPM exponent is carried over unverified and is NOT identifiable from this
    dataset (see the basin test list, test B1).
    """
    u_eff = np.maximum(u, 0.0)
    boost = 1.0 + p["t_boost"] * np.exp(
        -u_eff / np.maximum(np.asarray(p["u_boost"], dtype=float), 1e-6))
    ratio = np.maximum(rpm, 0.0) / 12.0
    return p["T12"] * ratio * ratio * boost
```

</details>

### 3.4 Equations of motion

<a id="dynamics.derivatives"></a>

#### `derivatives()`

Rate of change of the vessel's state: the equations of motion.

```python
derivatives(s, rpm, delta_cmd, p) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `s` | `np.ndarray` | state u, v, r, psi, rudder angle, x, y, one column per vessel |
| `rpm` | `np.ndarray` | propeller command [rpm-units] |
| `delta_cmd` | `np.ndarray` | commanded rudder angle [rad] |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `np.ndarray`

**How it works**

With $u^+ = \max(u, 0)$:

$$m_{11}\dot u = T - X_{uu}u^+|u^+| - X_{vv}v^2 - X_{rr}(Lr)^2 - X_\delta|F_N||\sin\delta| + m_{22}vr$$

$$m_{22}\dot v = -Y_v u^+ v - Y_{vv}v|v| - (1 + a_H)\,k_R F_N\cos\delta - m_{11}u^+ r$$

$$m_{33}\dot r = -N_r u^+ r - N_{rr} r|r| - N_{uv}u^+ v + (m_{11} - m_{22})u^+ v - x_{arm}k_R F_N\cos\delta$$

$$\dot x = u^+\sin\psi + v\cos\psi,\qquad \dot y = u^+\cos\psi - v\sin\psi,\qquad \dot\psi = r$$

- The cross-flow drag takes even powers ($v^2$, $(Lr)^2$) so it always resists forward motion; an
  odd form ($v|v|$) became a 100 N thrust when drifting to port.
- $m_{22}vr$ and $-m_{11}ur$ are the Coriolis terms; $(m_{11} - m_{22})uv \approx -59.1\,uv$ is
  the Munk moment, destabilising, which the identified yaw damping must exceed.
- The rudder's derivative is zero: it is advanced separately.

**Used by** [`rk4_step`](#dynamics.rk4_step)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L258"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 258–300 (43 lines)</summary>

```python
def derivatives(s: np.ndarray, rpm: np.ndarray, delta_cmd: np.ndarray,
                p: Dict[str, float]) -> np.ndarray:
    """State derivative. `s` has shape (7, N); returns the same shape."""
    u, v, r, psi, delta, x, y = s

    u_eff = np.maximum(u, 0.0)

    # --- forces ------------------------------------------------------------
    f_n = rudder_normal_force(u, v, r, delta, rpm, p)
    cos_d = np.cos(delta)

    x_prop = thrust(rpm, u, p)
    lr = L * r
    # Cross-flow drag must resist forward motion whatever the sign of sway or
    # yaw rate, so it takes even powers (the MMG form). Writing it as
    # -X_vv*v*|v| makes it odd in v, which turns it into a 100 N *thrust*
    # whenever the vessel drifts to port and diverges in a sustained turn.
    x_damp = (-p["X_uu"] * u_eff * np.abs(u_eff)
              - p["X_vv"] * v * v
              - p["X_rr"] * lr * lr)
    x_rud = -p["X_delta"] * np.abs(f_n) * np.abs(np.sin(delta))
    x_total = x_prop + x_damp + x_rud + M22 * v * r

    y_damp = -p["Y_v"] * u_eff * v - p["Y_vv"] * v * np.abs(v)
    y_rud = -(1.0 + A_H) * p["k_R"] * f_n * cos_d
    y_total = y_damp + y_rud - M11 * u_eff * r

    n_damp = -p["N_r"] * u_eff * r - p["N_rr"] * r * np.abs(r)
    n_drift = -p["N_uv"] * u_eff * v
    n_munk = (M11 - M22) * u_eff * v          # completes the Coriolis triple
    n_rud = -RUD_ARM * p["k_R"] * f_n * cos_d
    n_total = n_damp + n_drift + n_munk + n_rud

    du = x_total / M11
    dv = y_total / M22
    dr = n_total / M33

    dx = u_eff * np.sin(psi) + v * np.cos(psi)
    dy = u_eff * np.cos(psi) - v * np.sin(psi)

    # The rudder is advanced outside the RK4 stages (see rk4_step), so its
    # derivative is zero here and `delta` is held frozen across the stages.
    return np.stack([du, dv, dr, r, np.zeros_like(u), dx, dy])
```

</details>

<a id="dynamics.advance_rudder"></a>

#### `advance_rudder()`

Exact first-order approach to the command, clamped by the rate limit.

```python
advance_rudder(delta, delta_cmd, p, dt) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `delta` | `np.ndarray` | rudder angle [rad] |
| `delta_cmd` | `np.ndarray` | commanded rudder angle [rad] |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `dt` | `float` | time step [s] |

**Returns** `np.ndarray`

**How it works**

$$\delta \leftarrow \operatorname{clip}\Bigl(\delta + \operatorname{clip}\bigl((\delta_c - \delta)(1 - e^{-\Delta t/\tau}),\ \pm\dot\delta_{max}\Delta t\bigr),\ \pm 40^\circ\Bigr)$$

The exact solution of a first-order lag over one step, limited by the rate limit.

**Used by** [`rk4_step`](#dynamics.rk4_step), [`calibration_report.simulate`](field_trials_manoeuvre.md#calibration_report.simulate)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L303"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 303–316 (14 lines)</summary>

```python
def advance_rudder(delta: np.ndarray, delta_cmd: np.ndarray,
                   p: Dict[str, float], dt: float) -> np.ndarray:
    """Exact first-order approach to the command, clamped by the rate limit.

    Solved analytically rather than as an RK4 state: with a servo time constant
    at or below the integration step the ODE form is stiff and settles short of
    the commanded angle.
    """
    max_rud = np.deg2rad(MAX_RUD_ANGLE_DEG)
    tau = np.maximum(np.asarray(p["rud_tau"], dtype=float), 1e-4)
    rate = np.deg2rad(np.asarray(p["rud_rate"], dtype=float))
    step = (np.clip(delta_cmd, -max_rud, max_rud) - delta) * (1.0 - np.exp(-dt / tau))
    step = np.clip(step, -rate * dt, rate * dt)
    return np.clip(delta + step, -max_rud, max_rud)
```

</details>

<a id="dynamics.rk4_step"></a>

#### `rk4_step()`

Advance the vessel by one time step.

```python
rk4_step(s, rpm, delta_cmd, p, dt) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `s` | `np.ndarray` | state u, v, r, psi, rudder angle, x, y, one column per vessel |
| `rpm` | `np.ndarray` | propeller command [rpm-units] |
| `delta_cmd` | `np.ndarray` | commanded rudder angle [rad] |
| `p` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `dt` | `float` | time step [s] |

**Returns** `np.ndarray`

**How it works**

1. The rudder is advanced first; the body sees its mid-step value.
2. The other states advance by classical Runge–Kutta:
   $s + \tfrac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$.
3. Surge is clipped to [0, 5] m/s (the model has no astern motion), sway to ±3 m/s and yaw rate
   to ±160°/s.

**Used by** [`ship.ShipModel.update`](rl_policy_vessel_sensors.md#ship.ShipModel.update), `ship_model_v3.ShipModel.update`, [`simulate.simulate_pop`](#simulate.simulate_pop), [`simulate.steady_turn`](#simulate.steady_turn), [`calibration_report.simulate`](field_trials_manoeuvre.md#calibration_report.simulate) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L319"><code>static_dynamic_obstacles/bluefin/dynamics.py</code></a>, lines 319–337 (19 lines)</summary>

```python
def rk4_step(s: np.ndarray, rpm: np.ndarray, delta_cmd: np.ndarray,
             p: Dict[str, float], dt: float) -> np.ndarray:
    delta_new = advance_rudder(s[4], delta_cmd, p, dt)

    # body dynamics see the rudder at its mid-step value
    s_mid = s.copy()
    s_mid[4] = 0.5 * (s[4] + delta_new)

    k1 = derivatives(s_mid, rpm, delta_cmd, p)
    k2 = derivatives(s_mid + 0.5 * dt * k1, rpm, delta_cmd, p)
    k3 = derivatives(s_mid + 0.5 * dt * k2, rpm, delta_cmd, p)
    k4 = derivatives(s_mid + dt * k3, rpm, delta_cmd, p)
    s1 = s_mid + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    s1[0] = np.clip(s1[0], 0.0, MAX_SURGE_SPEED)
    s1[1] = np.clip(s1[1], -MAX_SWAY_SPEED, MAX_SWAY_SPEED)
    s1[2] = np.clip(s1[2], -MAX_YAW_RATE_RAD, MAX_YAW_RATE_RAD)
    s1[4] = delta_new
    return s1
```

</details>

<a id="dynamics.cmd_percent_to_angle"></a>

#### `cmd_percent_to_angle()`

Map a *transmitted* `$CMD` rudder percent to commanded rudder angle (rad).

```python
cmd_percent_to_angle(cmd_percent) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `cmd_percent` | `np.ndarray` | transmitted rudder command [%] |

**Returns** `np.ndarray`

**How it works**

A transmitted command, ±100 %, to a commanded angle, ±40°.

**Used by** [`ship.ShipModel.update`](rl_policy_vessel_sensors.md#ship.ShipModel.update), `ship_model_v3.ShipModel.update`, [`simulate.simulate_pop`](#simulate.simulate_pop), [`calibration_report.simulate`](field_trials_manoeuvre.md#calibration_report.simulate), [`open_loop.simulate_from_state`](field_trial_analysis.md#open_loop.simulate_from_state)

<sub>Source: [`static_dynamic_obstacles/bluefin/dynamics.py`](../asv-lidar/static_dynamic_obstacles/bluefin/dynamics.py#L340), lines 340–348</sub>

```python
def cmd_percent_to_angle(cmd_percent: np.ndarray) -> np.ndarray:
    """Map a *transmitted* `$CMD` rudder percent to commanded rudder angle (rad).

    See the sign discussion in the module docstring: the transmitted command is
    the negative of the simulator's rudder percent, and `ship_model.py` negates
    its input, so the two negations cancel and this mapping is positive.
    """
    c = np.clip(cmd_percent, -100.0, 100.0)
    return c / 100.0 * np.deg2rad(MAX_RUD_ANGLE_DEG)
```

---

## 4. Replay and the objective (`simulate.py`)

### 4.1 Two ways to compare with a run

- **Free run:** from rest at the run's start, open loop on the logged commands for the whole run
  (20–25 s). The honest sim-to-field number, reported as the headline.
- **Windowed:** the state is reset to the measurement every H seconds (multiple shooting). One
  early heading error then cannot dominate the residual, which conditions the fit far better.

The residual is always heading and position. Velocities derived from the 0.1 m / 0.1° pose
(a local quadratic gives yaw rate to about 0.5°/s) are used only to start a window, never as a
target.

The simulation step (0.05 s) and the scales that make heading and position errors comparable:
10° counts as much as 1 m, and free-run errors, about four times the windowed ones, are divided
by 4.

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L38), lines 38–41</sub>

```python
DT_SIM = 0.05
PSI_SCALE = 10.0   # deg
POS_SCALE = 1.0    # m
FREE_SCALE = 4.0   # free-run residuals are ~4x windowed ones
```

### 4.2 Batches

<a id="simulate.Batch"></a>

#### `class Batch`

Pre-gridded runs, ready for repeated simulation.

```python
class Batch(
    runs, dt, cmd, rpm, idx, psi0, meas_psi, meas_x, meas_y, mpsi_f=field(default=None),
    mx_f=field(default=None), my_f=field(default=None), mr_f=field(default=None),
    mu_f=field(default=None))
```

**Fields**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `runs` | `List[Run]` |  | field runs (`Run`) |
| `dt` | `float` |  | step of the common time grid [s] |
| `cmd` | `np.ndarray` |  | (R, F) rudder command percent on the fine grid |
| `rpm` | `np.ndarray` |  | propeller command [rpm-units], (R, F) |
| `idx` | `List[np.ndarray]` |  | per run: fine-grid index of each pose sample |
| `psi0` | `np.ndarray` |  | (R,) initial heading (rad) |
| `meas_psi` | `List[np.ndarray]` |  | measured heading at the pose times [rad], one array per run |
| `meas_x`, `meas_y` | `List[np.ndarray]` |  | measured position at the pose times [m], one array per run |
| `mpsi_f` | `np.ndarray` | `field(default=None)` | measured heading on the time grid [rad], (R, F) |
| `mx_f`, `my_f` | `np.ndarray` | `field(default=None)` | measured position on the time grid [m], (R, F) |
| `mr_f` | `np.ndarray` | `field(default=None)` | measured yaw rate (rad/s) |
| `mu_f` | `np.ndarray` | `field(default=None)` | measured speed along track (m/s) |

**How it works**

Runs laid on one fine time grid, ready to be simulated many times: the rudder and rpm commands
per grid step, the grid index of each pose sample, the initial heading, the measurements at
their own times and interpolated onto the grid, and the measured yaw rate and along-track speed
(for window resets).

**Used by** [`make_batch`](#simulate.make_batch)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L44"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 44–68 (25 lines)</summary>

```python
@dataclass
class Batch:
    """Pre-gridded runs, ready for repeated simulation."""
    runs: List[Run]
    dt: float
    cmd: np.ndarray          # (R, F) rudder command percent on the fine grid
    rpm: np.ndarray          # (R, F)
    idx: List[np.ndarray]    # per run: fine-grid index of each pose sample
    psi0: np.ndarray         # (R,) initial heading (rad)
    meas_psi: List[np.ndarray]
    meas_x: List[np.ndarray]
    meas_y: List[np.ndarray]
    mpsi_f: np.ndarray = field(default=None)   # (R, F) measured, fine grid
    mx_f: np.ndarray = field(default=None)
    my_f: np.ndarray = field(default=None)
    mr_f: np.ndarray = field(default=None)     # measured yaw rate (rad/s)
    mu_f: np.ndarray = field(default=None)     # measured speed along track (m/s)

    @property
    def R(self) -> int:
        return len(self.runs)

    @property
    def F(self) -> int:
        return self.cmd.shape[1]
```

</details>

<a id="simulate._smooth_derivative"></a>

#### `_smooth_derivative()`

Derivative of z(t) from a local quadratic fit over +/- `half` samples.

```python
_smooth_derivative(t, z, half=2) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `t` | `np.ndarray` |  | time [s] |
| `z` | `np.ndarray` |  | the signal |
| `half` | `int` | `2` | samples used on each side |

**Returns** `np.ndarray`

**How it works**

The derivative from a quadratic fitted over ±2 samples around each point.

**Used by** [`make_batch`](#simulate.make_batch), [`validate.naive_heading`](#validate.naive_heading)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L71"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 71–83 (13 lines)</summary>

```python
def _smooth_derivative(t: np.ndarray, z: np.ndarray, half: int = 2) -> np.ndarray:
    """Derivative of z(t) from a local quadratic fit over +/- `half` samples."""
    out = np.zeros_like(z, dtype=float)
    n = len(z)
    for k in range(n):
        a = max(0, k - half)
        b = min(n, k + half + 1)
        if b - a < 3:
            out[k] = np.gradient(z[a:b], t[a:b])[min(k - a, b - a - 1)]
            continue
        c = np.polyfit(t[a:b] - t[k], z[a:b], 2)
        out[k] = c[1]
    return out
```

</details>

<a id="simulate.make_batch"></a>

#### `make_batch()`

Put the runs on one common time grid.

```python
make_batch(runs, dt=DT_SIM) -> Batch
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `runs` | `Sequence[Run]` |  | field runs (`Run`) |
| `dt` | `float` | `DT_SIM` | time step [s] |

**Returns** `Batch`

**How it works**

For each run: the commands held onto the grid (rpm 12 where missing), the pose samples' grid
indices, the measurements on the grid, the measured yaw rate and the speed along the track
(clipped to 0–3 m/s).

**Used by** `figures.main`, [`fit_final.bootstrap`](#fit_final.bootstrap), [`fit_final.cmd_start`](#fit_final.cmd_start), [`fit_final.cmd_boot`](#fit_final.cmd_boot), [`fit_final.main`](#fit_final.main) and 4 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L86"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 86–121 (36 lines)</summary>

```python
def make_batch(runs: Sequence[Run], dt: float = DT_SIM) -> Batch:
    R = len(runs)
    F = int(max(np.ceil(r.duration / dt) for r in runs)) + 2
    cmd = np.zeros((R, F))
    rpm = np.full((R, F), 12.0)
    idx, mpsi, mx, my = [], [], [], []
    psi0 = np.zeros(R)
    mpsi_f = np.zeros((R, F))
    mx_f = np.zeros((R, F))
    my_f = np.zeros((R, F))
    mr_f = np.zeros((R, F))
    mu_f = np.zeros((R, F))
    tg = np.arange(F) * dt

    for i, run in enumerate(runs):
        cmd[i] = run.rudder_at(tg)
        rp = run.rpm_at(tg)
        rpm[i] = np.where(np.isfinite(rp), rp, 12.0)
        idx.append(np.clip(np.round(run.t / dt).astype(int), 0, F - 1))
        psi = np.deg2rad(run.yaw)
        mpsi.append(psi)
        mx.append(run.x.copy())
        my.append(run.y.copy())
        psi0[i] = psi[0]
        mpsi_f[i] = np.interp(tg, run.t, psi)
        mx_f[i] = np.interp(tg, run.t, run.x)
        my_f[i] = np.interp(tg, run.t, run.y)
        r_meas = _smooth_derivative(run.t, psi)
        s_meas = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(run.x), np.diff(run.y)))])
        u_meas = np.clip(_smooth_derivative(run.t, s_meas), 0.0, 3.0)
        mr_f[i] = np.interp(tg, run.t, r_meas)
        mu_f[i] = np.interp(tg, run.t, u_meas)

    return Batch(runs=list(runs), dt=dt, cmd=cmd, rpm=rpm, idx=idx, psi0=psi0,
                 meas_psi=mpsi, meas_x=mx, meas_y=my,
                 mpsi_f=mpsi_f, mx_f=mx_f, my_f=my_f, mr_f=mr_f, mu_f=mu_f)
```

</details>

<a id="simulate._tile_params"></a>

#### `_tile_params()`

theta: (P, n_params) -> dict of (P*R,) arrays, run index fastest.

```python
_tile_params(theta, R) -> Dict[str, np.ndarray]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `theta` | `np.ndarray` | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `R` | `int` | number of runs |

**Returns** `Dict[str, np.ndarray]`

**How it works**

Repeats each candidate's parameters once per run, so P candidates × R runs become P·R vessels.

**Used by** [`simulate_pop`](#simulate.simulate_pop), [`open_loop.simulate_from_state`](field_trial_analysis.md#open_loop.simulate_from_state)

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L124), lines 124–129</sub>

```python
def _tile_params(theta: np.ndarray, R: int) -> Dict[str, np.ndarray]:
    """theta: (P, n_params) -> dict of (P*R,) arrays, run index fastest."""
    out = {}
    for j, name in enumerate(dyn.PARAM_NAMES):
        out[name] = np.repeat(theta[:, j], R)
    return out
```

<a id="simulate.simulate_pop"></a>

#### `simulate_pop()`

Simulate P candidate parameter vectors over all runs.

```python
simulate_pop(batch, theta, reset_every=None, reset_state=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `theta` | `np.ndarray` |  | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `reset_every` | `Optional[float]` | `None` | return to the measured state after this time [s]; None never returns (free run) |
| `reset_state` | `bool` | `True` | return yaw rate and surge speed too, not only position and heading |

**Returns** headings [rad] and x and y [m], each (candidates, runs, times)

**How it works**

The core: P candidates over R runs in one vectorised integration.

1. **Transport delay** as a shift of the command series by `rud_delay / dt` steps, per candidate.
2. Commands to angles; every vessel starts at rest at the origin with the run's first heading.
3. Each step: one RK4 step for all P·R vessels. At a window boundary, heading and position are
   reset to the measurement, and with `reset_state` the yaw rate and surge too. Sway is never
   observable and is carried on from the simulation.
4. Returns heading, x and y histories of shape (P, R, F).

A whole optimiser population costs about the same as one candidate.

**Used by** [`simulate`](#simulate.simulate), [`objective_pop`](#simulate.objective_pop), [`objective_multi`](#simulate.objective_multi)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L132"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 132–187 (56 lines)</summary>

```python
def simulate_pop(batch: Batch, theta: np.ndarray,
                 reset_every: Optional[float] = None,
                 reset_state: bool = True):
    """Simulate P candidate parameter vectors over all runs.

    `reset_state` additionally re-initialises yaw rate and surge speed from the
    measurement at each window boundary; sway is never observable and is always
    carried forward from the simulation.

    Returns psi, x, y histories of shape (P, R, F).
    """
    theta = np.atleast_2d(theta)
    P, R, F, dt = theta.shape[0], batch.R, batch.F, batch.dt
    p = _tile_params(theta, R)

    # transport delay: per-candidate index shift of the command series
    shift = np.clip(np.round(np.maximum(theta[:, dyn.PARAM_NAMES.index("rud_delay")], 0.0) / dt),
                    0, F - 1).astype(int)
    cols = np.arange(F)[None, :] - shift[:, None]          # (P, F)
    cols = np.clip(cols, 0, F - 1)
    cmd = batch.cmd[None, :, :]                            # (1, R, F)
    cmd = np.take_along_axis(np.repeat(cmd, P, axis=0),
                             np.repeat(cols[:, None, :], R, axis=1), axis=2)
    delta_cmd = dyn.cmd_percent_to_angle(cmd).reshape(P * R, F)
    rpm = np.tile(batch.rpm, (P, 1))

    s = np.zeros((7, P * R))
    s[3] = np.tile(batch.psi0, P)

    if reset_every:
        stride = int(round(reset_every / dt))
        mpsi = np.tile(batch.mpsi_f, (P, 1))
        mx = np.tile(batch.mx_f, (P, 1))
        my = np.tile(batch.my_f, (P, 1))
        mr = np.tile(batch.mr_f, (P, 1))
        mu = np.tile(batch.mu_f, (P, 1))
    else:
        stride = 0

    psi_h = np.empty((P * R, F))
    x_h = np.empty((P * R, F))
    y_h = np.empty((P * R, F))
    psi_h[:, 0], x_h[:, 0], y_h[:, 0] = s[3], s[5], s[6]

    for k in range(1, F):
        s = dyn.rk4_step(s, rpm[:, k - 1], delta_cmd[:, k - 1], p, dt)
        if stride and (k % stride == 0):
            s[3] = mpsi[:, k]
            s[5] = mx[:, k]
            s[6] = my[:, k]
            if reset_state:
                s[2] = mr[:, k]
                s[0] = mu[:, k]
        psi_h[:, k], x_h[:, k], y_h[:, k] = s[3], s[5], s[6]

    return (psi_h.reshape(P, R, F), x_h.reshape(P, R, F), y_h.reshape(P, R, F))
```

</details>

**`simulate`, `residuals` and `rms`**

One candidate, sampled at the pose times; the heading and position errors against the
measurement (optionally dropping the sample at each reset); the pooled root mean square.

<a id="simulate.simulate"></a>

#### `simulate()`

Single-candidate convenience wrapper, sampled at pose times.

```python
simulate(batch, params, reset_every=None, reset_state=True) -> Dict[str, List[np.ndarray]]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` |  | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `reset_every` | `Optional[float]` | `None` | return to the measured state after this time [s]; None never returns (free run) |
| `reset_state` | `bool` | `True` | return yaw rate and surge speed too, not only position and heading |

**Returns** `Dict[str, List[np.ndarray]]`

**Used by** `figures.main`, [`report`](#simulate.report), [`validate.model_errors`](#validate.model_errors), [`validate.v4_turn_rates`](#validate.v4_turn_rates), [`validate.v5_path`](#validate.v5_path) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L190"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 190–202 (13 lines)</summary>

```python
def simulate(batch: Batch, params: Dict[str, float],
             reset_every: Optional[float] = None,
             reset_state: bool = True) -> Dict[str, List[np.ndarray]]:
    """Single-candidate convenience wrapper, sampled at pose times."""
    theta = dyn.as_vector(params)[None, :]
    psi, x, y = simulate_pop(batch, theta, reset_every, reset_state)
    out_psi, out_x, out_y = [], [], []
    for i in range(batch.R):
        ii = batch.idx[i]
        out_psi.append(psi[0, i, ii])
        out_x.append(x[0, i, ii])
        out_y.append(y[0, i, ii])
    return {"psi": out_psi, "x": out_x, "y": out_y}
```

</details>

<a id="simulate.residuals"></a>

#### `residuals()`

Heading and position errors against the measurement.

```python
residuals(batch, pred, skip_after_reset=0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `pred` | `Dict[str, List[np.ndarray]]` |  | the prediction, from `simulate()` |
| `skip_after_reset` | `int` | `0` | number of samples left out at the start of every run |

**Returns** heading errors [deg] and position errors [m], one array per run

**Used by** [`baseline_v2.report_v2`](#baseline_v2.report_v2), [`report`](#simulate.report), [`validate.model_errors`](#validate.model_errors), [`open_loop.horizon_table`](field_trial_analysis.md#open_loop.horizon_table), [`open_loop.per_run_table`](field_trial_analysis.md#open_loop.per_run_table)

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L205), lines 205–216</sub>

```python
def residuals(batch: Batch, pred: Dict[str, List[np.ndarray]],
              skip_after_reset: int = 0):
    e_psi, e_pos = [], []
    for i in range(batch.R):
        dp = np.rad2deg(pred["psi"][i] - batch.meas_psi[i])
        dx = pred["x"][i] - batch.meas_x[i]
        dy = pred["y"][i] - batch.meas_y[i]
        if skip_after_reset:
            dp, dx, dy = dp[skip_after_reset:], dx[skip_after_reset:], dy[skip_after_reset:]
        e_psi.append(dp)
        e_pos.append(np.hypot(dx, dy))
    return e_psi, e_pos
```

<a id="simulate.rms"></a>

#### `rms()`

Root mean square over several arrays.

```python
rms(seq) -> float
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `seq` | the arrays |

**Returns** `float`

**Example**

```python
>>> rms([np.array([3.0, 4.0]), np.array([0.0])])
2.886751345948129
```

**Used by** [`baseline_v2.report_v2`](#baseline_v2.report_v2), [`report`](#simulate.report), [`validate.naive_rms`](#validate.naive_rms), [`validate.v1_horizon_table`](#validate.v1_horizon_table), [`open_loop.horizon_table`](field_trial_analysis.md#open_loop.horizon_table) and 1 more

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L219), lines 219–221</sub>

```python
def rms(seq) -> float:
    a = np.concatenate(seq)
    return float(np.sqrt(np.mean(a ** 2)))
```

### 4.3 The objective

<a id="simulate.objective_pop"></a>

#### `objective_pop()`

Prediction error for each candidate; `window=None` means free run.

```python
objective_pop(batch, theta, window=3.0, w_pos=1.0, run_weights=None) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `theta` | `np.ndarray` |  | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `window` | `Optional[float]` | `3.0` | prediction window [s]; None is a free run |
| `w_pos` | `float` | `1.0` | weight of the position error against the heading error |
| `run_weights` | `Optional[np.ndarray]` | `None` | weight of every run; None weighs them equally |

**Returns** `np.ndarray`

**How it works**

$$J_H = \frac{1}{\sum w_i}\sum_i w_i\left(\frac{\mathrm{RMS}(\Delta\psi_i)}{10^\circ \cdot s} + \frac{\mathrm{RMS}(\Delta p_i)}{1\ \mathrm{m}\cdot s}\right),\qquad s = 1 \text{ (window)},\ 4 \text{ (free run)}$$

per candidate; a non-finite value (a diverged candidate) scores $10^6$.

**Used by** [`fit_model.fit`](#fit_model.fit), [`objective_multi`](#simulate.objective_multi), [`objective`](#simulate.objective)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L224"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 224–247 (24 lines)</summary>

```python
def objective_pop(batch: Batch, theta: np.ndarray, window: Optional[float] = 3.0,
                  w_pos: float = 1.0, run_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Prediction error for each candidate; `window=None` means free run.

    Free-run errors are an order of magnitude larger than windowed ones, so the
    free-run term is divided by FREE_SCALE to keep the pooled objective from
    being dominated by it.
    """
    theta = np.atleast_2d(theta)
    psi, x, y = simulate_pop(batch, theta, reset_every=window)
    scale = 1.0 if window is not None else FREE_SCALE
    P, R = theta.shape[0], batch.R
    w = np.ones(R) if run_weights is None else run_weights
    j = np.zeros(P)
    for i in range(R):
        ii = batch.idx[i][1:]                      # drop t=0 sample
        dp = np.rad2deg(psi[:, i, ii] - batch.meas_psi[i][1:][None, :])
        dx = x[:, i, ii] - batch.meas_x[i][1:][None, :]
        dy = y[:, i, ii] - batch.meas_y[i][1:][None, :]
        j += w[i] * (np.sqrt(np.mean(dp ** 2, axis=1)) / (PSI_SCALE * scale)
                     + w_pos * np.sqrt(np.mean(dx ** 2 + dy ** 2, axis=1)) / (POS_SCALE * scale))
    bad = ~np.isfinite(j)
    j[bad] = 1e6
    return j / max(np.sum(w), 1e-9)
```

</details>

**`turn_rate_stats` and `measured_turn_rate_p90`**

The 90th percentile of |yaw rate|, simulated (per candidate) and measured, from heading steps at
the log's own times.

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L250), lines 250–250</sub>

```python
HORIZONS = (3.0, 10.0)
```

<a id="simulate.turn_rate_stats"></a>

#### `turn_rate_stats()`

Pooled p90 of |yaw rate| (deg/s) per candidate, sampled as the log is.

```python
turn_rate_stats(batch, psi_hist) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `psi_hist` | `np.ndarray` | simulated headings, (candidates, runs, times) [rad] |

**Returns** `np.ndarray`

**Used by** [`objective_multi`](#simulate.objective_multi)

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L253), lines 253–263</sub>

```python
def turn_rate_stats(batch: Batch, psi_hist: np.ndarray) -> np.ndarray:
    """Pooled p90 of |yaw rate| (deg/s) per candidate, sampled as the log is."""
    P = psi_hist.shape[0]
    allr = []
    for i in range(batch.R):
        ii = batch.idx[i]
        dpsi = np.rad2deg(np.diff(psi_hist[:, i, ii], axis=1))
        dt = np.diff(batch.runs[i].t)[None, :]
        allr.append(np.abs(dpsi / dt))
    allr = np.concatenate(allr, axis=1)
    return np.percentile(allr, 90, axis=1)
```

<a id="simulate.measured_turn_rate_p90"></a>

#### `measured_turn_rate_p90()`

The same percentile of the measured yaw rate [deg/s].

```python
measured_turn_rate_p90(batch) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |

**Returns** `float`

**Used by** [`objective_multi`](#simulate.objective_multi)

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L266), lines 266–268</sub>

```python
def measured_turn_rate_p90(batch: Batch) -> float:
    allr = [np.abs(np.diff(r.yaw) / np.diff(r.t)) for r in batch.runs]
    return float(np.percentile(np.concatenate(allr), 90))
```

**`drift_iqr` and `measured_drift_iqr`**

The interquartile range of the **drift angle** (course over ground minus heading) where the speed
exceeds 0.5 m/s. The interquartile range rather than the standard deviation: near-stationary
samples wrap around and inflate the standard deviation (36° on the training day against 6° on
the holdout).

<a id="simulate.drift_iqr"></a>

#### `drift_iqr()`

Pooled interquartile range of the drift angle (course minus heading).

```python
drift_iqr(batch, psi_hist, x_hist, y_hist) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `psi_hist` |  | simulated headings, (candidates, runs, times) [rad] |
| `x_hist`, `y_hist` |  | simulated positions, (candidates, runs, times) [m] |

**Returns** `np.ndarray`

**Used by** [`objective_multi`](#simulate.objective_multi)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L271"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 271–293 (23 lines)</summary>

```python
def drift_iqr(batch: Batch, psi_hist, x_hist, y_hist) -> np.ndarray:
    """Pooled interquartile range of the drift angle (course minus heading).

    Robust to the near-stationary samples that make the plain standard
    deviation useless (measured sd is 36 deg on the training session and 6 deg
    on the holdout, purely because of low-speed wrap-around).
    """
    P = psi_hist.shape[0]
    vals = []
    for i in range(batch.R):
        ii = batch.idx[i]
        x = x_hist[:, i, ii]
        y = y_hist[:, i, ii]
        psi = np.rad2deg(psi_hist[:, i, ii])
        dx, dy = np.diff(x, axis=1), np.diff(y, axis=1)
        spd = np.hypot(dx, dy) / np.diff(batch.runs[i].t)[None, :]
        course = np.degrees(np.arctan2(dx, dy))
        mid = 0.5 * (psi[:, 1:] + psi[:, :-1])
        d = (course - mid + 180.0) % 360.0 - 180.0
        vals.append(np.where(spd > 0.5, d, np.nan))
    vals = np.concatenate(vals, axis=1)
    q = np.nanpercentile(vals, [25, 75], axis=1)
    return q[1] - q[0]
```

</details>

<a id="simulate.measured_drift_iqr"></a>

#### `measured_drift_iqr()`

The same range of the measured drift angle [deg].

```python
measured_drift_iqr(batch) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |

**Returns** `float`

**Used by** [`objective_multi`](#simulate.objective_multi)

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L296), lines 296–306</sub>

```python
def measured_drift_iqr(batch: Batch) -> float:
    vals = []
    for r in batch.runs:
        dx, dy = np.diff(r.x), np.diff(r.y)
        spd = np.hypot(dx, dy) / np.diff(r.t)
        course = np.degrees(np.arctan2(dx, dy))
        mid = 0.5 * (r.yaw[1:] + r.yaw[:-1])
        d = (course - mid + 180.0) % 360.0 - 180.0
        vals.append(d[spd > 0.5])
    v = np.concatenate(vals)
    return float(np.percentile(v, 75) - np.percentile(v, 25))
```

### 4.4 Manoeuvring priors

The July runs hold **no sustained turn**: the policy oscillated the rudder throughout. An
unconstrained fit extrapolated badly into steady turns (turn rate falling as the rudder grew, the
vessel stalling at full helm), and training episodes do hold the rudder. These bands are
**priors** from standard expectations for a hull with a 2.7 % rudder area ratio, not
measurements: at full rudder a steady yaw rate of 10–20°/s, a turning radius of 1.5–4 hull
lengths, and a speed 0.55–0.85 of the straight-line speed.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L309"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 309–323 (15 lines)</summary>

```python
# --- manoeuvring priors -----------------------------------------------------
# The field runs contain no sustained turn: the policy oscillates the rudder
# throughout, so the steady-turn regime is completely unconstrained by the data
# and an unregularised fit extrapolates into it badly (turning radius
# non-monotonic in rudder, vessel stalling to 0.54 m/s at full helm). Training
# episodes DO hold rudder, so a policy would learn to avoid sustained turns as a
# pure simulator artefact.
#
# These bands encode standard manoeuvring expectations for a hull with a 2.7%
# rudder area ratio. They are PRIORS, not measurements, and basin session 1
# (turning circles) replaces them with data.
TURN_RUDDERS = (0.0, 25.0, 50.0, 75.0, 100.0)
PRIOR_R_BAND = (10.0, 20.0)        # steady |yaw rate| at full rudder, deg/s
PRIOR_RADIUS_BAND_L = (1.5, 4.0)   # steady turning radius, in vessel lengths
PRIOR_SPEED_RATIO = (0.55, 0.85)   # speed at full helm / straight-line speed
```

</details>

<a id="simulate.steady_turn"></a>

#### `steady_turn()`

Steady-state surge speed and yaw rate for each candidate at each helm.

```python
steady_turn(theta, rudders=TURN_RUDDERS, rpm=12.0, T=30.0, dt=0.1)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `theta` | `np.ndarray` |  | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `rudders` |  | `TURN_RUDDERS` | rudder commands to hold [%] |
| `rpm` | `float` | `12.0` | propeller command [rpm-units] |
| `T` | `float` | `30.0` | time simulated [s] |
| `dt` | `float` | `0.1` | time step [s] |

**Returns** surge speed [m/s] and yaw rate [deg/s], each (candidates, rudders)

**How it works**

Each candidate held at 0, 25, 50, 75 and 100 % rudder for 30 s at rpm 12: the settled surge and
yaw rate.

**Used by** [`prior_penalty`](#simulate.prior_penalty), [`coverage.quantities`](field_trial_analysis.md#coverage.quantities)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L326"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 326–340 (15 lines)</summary>

```python
def steady_turn(theta: np.ndarray, rudders=TURN_RUDDERS, rpm: float = 12.0,
                T: float = 30.0, dt: float = 0.1):
    """Steady-state surge speed and yaw rate for each candidate at each helm.

    Returns (u, r_degps), both shape (P, len(rudders)).
    """
    theta = np.atleast_2d(theta)
    P, K = theta.shape[0], len(rudders)
    p = {k: np.repeat(theta[:, j], K) for j, k in enumerate(dyn.PARAM_NAMES)}
    delta = np.tile(np.deg2rad(np.array(rudders) / 100.0 * dyn.MAX_RUD_ANGLE_DEG), P)
    s = np.zeros((7, P * K))
    rpm_v = np.full(P * K, rpm)
    for _ in range(int(T / dt)):
        s = dyn.rk4_step(s, rpm_v, delta, p, dt)
    return s[0].reshape(P, K), np.rad2deg(s[2]).reshape(P, K)
```

</details>

<a id="simulate.prior_penalty"></a>

#### `prior_penalty()`

Penalty for unphysical steady-turn behaviour.

```python
prior_penalty(theta) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `theta` | `np.ndarray` | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |

**Returns** `np.ndarray`

**How it works**

Zero inside every band; otherwise a penalty for each of:

0. a helm that turns the other way from full helm;
1. turn rate not growing with helm;
2. full-helm yaw rate outside 10–20°/s;
3. turning radius outside 1.5–4 L;
4. speed ratio in the turn outside 0.55–0.85.

**Used by** [`objective_multi`](#simulate.objective_multi)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L343"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 343–373 (31 lines)</summary>

```python
def prior_penalty(theta: np.ndarray) -> np.ndarray:
    """Penalty for unphysical steady-turn behaviour. Zero inside every band."""
    u, r = steady_turn(theta)
    ar = np.abs(r)
    pen = np.zeros(theta.shape[0])

    # 0. every non-zero helm must turn the same way (an equilibrium that
    #    reverses sign with helm is a course-instability artefact, not physics)
    sgn = np.sign(r[:, 1:])
    ref = np.sign(r[:, -1:])
    pen += np.sum(np.maximum(0.0, -sgn * ref) * np.abs(r[:, 1:]), axis=1) / 5.0

    # 1. turning authority must grow with helm
    pen += np.sum(np.maximum(0.0, ar[:, :-1] - ar[:, 1:]), axis=1) / 10.0

    # 2. steady yaw rate at full helm inside the expected band
    lo, hi = PRIOR_R_BAND
    pen += (np.maximum(0.0, lo - ar[:, -1]) + np.maximum(0.0, ar[:, -1] - hi)) / 10.0

    # 3. turning radius inside the expected band
    radius = u[:, -1] / np.maximum(np.deg2rad(ar[:, -1]), 1e-3) / dyn.VESSEL_LENGTH
    rlo, rhi = PRIOR_RADIUS_BAND_L
    pen += (np.maximum(0.0, rlo - radius) + np.maximum(0.0, radius - rhi)) / 4.0

    # 4. speed loss in the turn of a plausible size
    ratio = u[:, -1] / np.maximum(u[:, 0], 1e-3)
    slo, shi = PRIOR_SPEED_RATIO
    pen += (np.maximum(0.0, slo - ratio) + np.maximum(0.0, ratio - shi)) * 2.0

    pen[~np.isfinite(pen)] = 1e3
    return pen
```

</details>

<a id="simulate.objective_multi"></a>

#### `objective_multi()`

Prediction error pooled over horizons, plus a turn-rate distribution term.

```python
objective_multi(
    batch, theta, w_pos=1.0, horizons=HORIZONS, w_free=1.0, w_dist=1.0, w_drift=1.0,
    w_prior=10.0) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `theta` | `np.ndarray` |  | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `w_pos` | `float` | `1.0` | weight of the position error against the heading error |
| `horizons` |  | `HORIZONS` | prediction windows [s] |
| `w_free` | `float` | `1.0` | weight of the free run |
| `w_dist` | `float` | `1.0` | weight of the yaw-rate percentile |
| `w_drift` | `float` | `1.0` | weight of the drift range |
| `w_prior` | `float` | `10.0` | weight of the steady-turn penalty |

**Returns** `np.ndarray`

**How it works**

The objective of the final fit, the mean of:

- $J_H$ at 3 s and 10 s, and the free run: pooling horizons stops one parameter set trading long
  horizons for short ones (a 3 s fit reached 14° windowed but 55° free run);
- the turn-rate term $|p_{90,sim} - p_{90,meas}| / p_{90,meas}$: a pure error fit to a partly
  unpredictable response **under-turns** (3.5°/s mean |r| against 8.7 measured), and a simulator
  that under-turns trains a policy that over-commands the rudder, the Paper 2 field symptom;
- the drift term $|IQR_{sim} - IQR_{meas}| / IQR_{meas}$: sway is visible only through drift, and
  the first fit over-drifted (14° against 8.5°);
- the priors with weight 10, which makes them a constraint: at a weight comparable to the data
  terms, the optimiser paid the penalty and kept an unusable steady turn.

**Used by** [`fit_final.fit_once`](#fit_final.fit_once), [`fit_final.cmd_boot`](#fit_final.cmd_boot)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L376"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 376–444 (69 lines)</summary>

```python
def objective_multi(batch: Batch, theta: np.ndarray, w_pos: float = 1.0,
                    horizons=HORIZONS, w_free: float = 1.0,
                    w_dist: float = 1.0, w_drift: float = 1.0,
                    w_prior: float = 10.0) -> np.ndarray:
    """Prediction error pooled over horizons, plus a turn-rate distribution term.

    Two problems are being solved at once.

    *Horizon pooling.* Fitting on a single short window buys window accuracy at
    the cost of long-horizon drift: a 3 s fit reached 14 deg windowed but 55 deg
    free-run. Pooling 3 s, 10 s and the full open-loop replay forces one
    parameter set to work at every horizon the simulator actually uses.

    *Distribution matching.* A pure mean-squared-error fit against a response
    that is only partly predictable shrinks the modelled response: the
    MSE-optimal model under-turns. Measured on the training runs, an
    MSE-only fit produced a mean |yaw rate| of 3.5 deg/s against 8.7 deg/s
    measured. That is exactly the wrong bias here — a simulator that under-turns
    trains a policy that over-commands rudder, which is the Paper 2 field
    symptom (wider turns, larger oscillation, doubled cross-track error). The
    penalty on the p90 of |yaw rate| keeps the modelled turning authority
    honest at a modest cost in MSE.
    """
    theta = np.atleast_2d(theta)
    j = np.zeros(theta.shape[0])
    for H in horizons:
        j += objective_pop(batch, theta, window=H, w_pos=w_pos)
    n = len(horizons)

    if w_free > 0.0 or w_dist > 0.0:
        psi, x, y = simulate_pop(batch, theta, reset_every=None)
        if w_free > 0.0:
            jf = np.zeros(theta.shape[0])
            for i in range(batch.R):
                ii = batch.idx[i][1:]
                dp = np.rad2deg(psi[:, i, ii] - batch.meas_psi[i][1:][None, :])
                dx = x[:, i, ii] - batch.meas_x[i][1:][None, :]
                dy = y[:, i, ii] - batch.meas_y[i][1:][None, :]
                jf += (np.sqrt(np.mean(dp ** 2, axis=1)) / (PSI_SCALE * FREE_SCALE)
                       + w_pos * np.sqrt(np.mean(dx ** 2 + dy ** 2, axis=1))
                       / (POS_SCALE * FREE_SCALE))
            j += w_free * jf / max(batch.R, 1)
            n += 1
        if w_dist > 0.0:
            p90_sim = turn_rate_stats(batch, psi)
            p90_meas = measured_turn_rate_p90(batch)
            j += w_dist * np.abs(p90_sim - p90_meas) / p90_meas
            n += 1
        if w_drift > 0.0:
            # Sway is only observable through the drift angle, and an MSE fit
            # leaves it unconstrained: the first v3 fit over-drifted (IQR 14 deg
            # against 8.5 measured) and was the one validation test where v3
            # scored worse than v2. Matching the drift spread pins it down.
            iqr_sim = drift_iqr(batch, psi, x, y)
            iqr_meas = measured_drift_iqr(batch)
            iqr_sim = np.where(np.isfinite(iqr_sim), iqr_sim, 1e3)
            j += w_drift * np.abs(iqr_sim - iqr_meas) / iqr_meas
            n += 1

    if w_prior > 0.0:
        # Treated as a constraint rather than a soft term: with a weight
        # comparable to the data terms the optimiser simply pays the penalty and
        # keeps an unusable steady turn. The result is the best fit to the field
        # data *subject to* plausible manoeuvring behaviour.
        j += w_prior * prior_penalty(theta)
        n += 1

    j[~np.isfinite(j)] = 1e6
    return j / n
```

</details>

**`objective` and `report`**

One candidate's windowed (5 s) objective, and a report of windowed and free-run heading and
position errors per run and pooled.

<a id="simulate.objective"></a>

#### `objective()`

The windowed prediction error of one parameter set.

```python
objective(batch, params, window=5.0, w_pos=1.0) -> float
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` |  | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `window` | `float` | `5.0` | prediction window [s]; None is a free run |
| `w_pos` | `float` | `1.0` | weight of the position error against the heading error |

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/bluefin/simulate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L447), lines 447–449</sub>

```python
def objective(batch: Batch, params: Dict[str, float], window: float = 5.0,
              w_pos: float = 1.0) -> float:
    return float(objective_pop(batch, dyn.as_vector(params)[None, :], window, w_pos)[0])
```

<a id="simulate.report"></a>

#### `report()`

Heading and position errors of one parameter set, per run and pooled.

```python
report(batch, params, window=5.0) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` |  | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `window` | `float` | `5.0` | prediction window [s]; None is a free run |

**Returns** `Dict`

**Used by** [`fit_final.main`](#fit_final.main), [`fit_model.main`](#fit_model.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/simulate.py#L452"><code>static_dynamic_obstacles/bluefin/simulate.py</code></a>, lines 452–475 (24 lines)</summary>

```python
def report(batch: Batch, params: Dict[str, float], window: float = 5.0) -> Dict:
    pw = simulate(batch, params, reset_every=window)
    ew_psi, ew_pos = residuals(batch, pw, skip_after_reset=1)
    pf = simulate(batch, params, reset_every=None)
    ef_psi, ef_pos = residuals(batch, pf)

    per_run = []
    for i, run in enumerate(batch.runs):
        per_run.append({
            "run": run.name,
            "win_psi_rms": float(np.sqrt(np.mean(ew_psi[i] ** 2))),
            "win_pos_rms": float(np.sqrt(np.mean(ew_pos[i] ** 2))),
            "free_psi_rms": float(np.sqrt(np.mean(ef_psi[i] ** 2))),
            "free_pos_rms": float(np.sqrt(np.mean(ef_pos[i] ** 2))),
            "free_pos_final": float(ef_pos[i][-1]),
        })
    return {
        "per_run": per_run,
        "win_psi_rms": rms(ew_psi),
        "win_pos_rms": rms(ew_pos),
        "free_psi_rms": rms(ef_psi),
        "free_pos_rms": rms(ef_pos),
        "free_pos_final_med": float(np.median([q["free_pos_final"] for q in per_run])),
    }
```

</details>

---

## 5. The optimiser and the first fit (`fit_model.py`)

The search box of each parameter. `t_boost` and `u_boost` are fixed (the fit drove the boost to
zero, which left its speed undefined); `X_vv` is capped, being the surge part of cross-flow drag.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_model.py#L33"><code>static_dynamic_obstacles/bluefin/fit_model.py</code></a>, lines 33–57 (25 lines)</summary>

```python
# (low, high) per parameter, in PARAM_NAMES order
BOUNDS: Dict[str, Tuple[float, float]] = {
    "T12":       (2.0, 45.0),
    "t_boost":   (0.0, 0.0),   # fixed: fit drives it to zero, so u_boost is undefined
    "u_boost":   (0.5, 0.5),   # fixed (inactive while t_boost = 0)
    "X_uu":      (0.0, 40.0),
    "X_vv":      (0.0, 60.0),   # capped: surge cross-flow drag, not the sway coefficient
    "X_rr":      (0.0, 200.0),
    "X_delta":   (0.0, 6.0),
    "Y_v":       (0.0, 300.0),
    "Y_vv":      (0.0, 300.0),
    "k_R":       (0.05, 15.0),
    "k_race":    (0.0, 4.0),
    "N_r":       (0.0, 120.0),
    "N_rr":      (0.0, 60.0),
    "N_uv":      (-90.0, 250.0),
    "rud_rate":  (10.0, 3000.0),
    "rud_tau":   (0.01, 1.2),
    "rud_delay": (0.0, 1.6),
}

WINDOW = 3.0

LO = np.array([BOUNDS[k][0] for k in dyn.PARAM_NAMES])
HI = np.array([BOUNDS[k][1] for k in dyn.PARAM_NAMES])
```

</details>

<a id="fit_model.differential_evolution"></a>

### `differential_evolution()`

Vectorised DE/rand/1/bin.

```python
differential_evolution(
    fun, lo, hi, popsize=64, iters=300, F=0.7, CR=0.9, seed=0, x0=None, verbose=True)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `fun` |  | function to minimise: takes (candidates, parameters), returns one value per candidate |
| `lo`, `hi` |  | lower and upper bound of every parameter |
| `popsize` | `64` | number of candidates tried at once |
| `iters` | `300` | number of generations |
| `F` | `0.7` | step length of a mutation |
| `CR` | `0.9` | probability that a parameter is taken from the mutant |
| `seed` | `0` | seed of the random numbers |
| `x0` | `None` | starting point; None starts at random |
| `verbose` | `True` | print the progress |

**Returns** the best vector and its objective value

**How it works**

**Differential evolution** (DE/rand/1/bin), the whole population evaluated in one call:

1. A random population inside the box (with `x0` as its first member, if given).
2. Each generation, every member gets a trial vector: a mutant $a + F(b - c)$ from three random
   members ($F$ = 0.7), crossed with the member gene by gene with probability 0.9 (one gene
   always from the mutant), clipped to the box.
3. A trial that scores better replaces its member.

**Used by** [`fit_final.fit_once`](#fit_final.fit_once), [`fit`](#fit_model.fit)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_model.py#L60"><code>static_dynamic_obstacles/bluefin/fit_model.py</code></a>, lines 60–86 (27 lines)</summary>

```python
def differential_evolution(fun, lo, hi, popsize=64, iters=300, F=0.7, CR=0.9,
                           seed=0, x0=None, verbose=True):
    """Vectorised DE/rand/1/bin. `fun` takes (P, n) and returns (P,)."""
    rng = np.random.default_rng(seed)
    n = len(lo)
    pop = rng.uniform(lo, hi, size=(popsize, n))
    if x0 is not None:
        pop[0] = np.clip(x0, lo, hi)
    fit = fun(pop)
    best = int(np.argmin(fit))

    for it in range(iters):
        idx = rng.integers(0, popsize, size=(popsize, 3))
        a, b, c = pop[idx[:, 0]], pop[idx[:, 1]], pop[idx[:, 2]]
        mutant = np.clip(a + F * (b - c), lo, hi)
        cross = rng.random((popsize, n)) < CR
        jrand = rng.integers(0, n, size=popsize)
        cross[np.arange(popsize), jrand] = True
        trial = np.where(cross, mutant, pop)
        ftrial = fun(trial)
        improved = ftrial < fit
        pop[improved] = trial[improved]
        fit[improved] = ftrial[improved]
        best = int(np.argmin(fit))
        if verbose and (it % 25 == 0 or it == iters - 1):
            print(f"    gen {it:4d}  best J = {fit[best]:.5f}  spread = {fit.std():.4f}")
    return pop[best].copy(), float(fit[best])
```

</details>

<a id="fit_model.polish"></a>

### `polish()`

Shrinking-bounds random search around the incumbent.

```python
polish(fun, x, lo, hi, rounds=6, popsize=64, seed=1, verbose=True)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `fun` |  | function to minimise: takes (candidates, parameters), returns one value per candidate |
| `x` |  | where the search starts |
| `lo`, `hi` |  | lower and upper bound of every parameter |
| `rounds` | `6` | number of rounds; the search range halves after each |
| `popsize` | `64` | number of candidates tried at once |
| `seed` | `1` | seed of the random numbers |
| `verbose` | `True` | print the progress |

**Returns** the best vector and its objective value

**How it works**

A local refinement: Gaussian candidates around the best, with a spread of 10 % of each box width,
halved each round; the incumbent is always kept as a candidate.

**Used by** [`fit_final.fit_once`](#fit_final.fit_once), [`fit_final.cmd_boot`](#fit_final.cmd_boot), [`fit`](#fit_model.fit)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_model.py#L89"><code>static_dynamic_obstacles/bluefin/fit_model.py</code></a>, lines 89–104 (16 lines)</summary>

```python
def polish(fun, x, lo, hi, rounds=6, popsize=64, seed=1, verbose=True):
    """Shrinking-bounds random search around the incumbent."""
    rng = np.random.default_rng(seed)
    best, fbest = x.copy(), float(fun(x[None, :])[0])
    span = (hi - lo) * 0.10
    for rd in range(rounds):
        cand = np.clip(best[None, :] + rng.normal(0, span, size=(popsize, len(x))), lo, hi)
        cand[0] = best
        f = fun(cand)
        i = int(np.argmin(f))
        if f[i] < fbest:
            best, fbest = cand[i].copy(), float(f[i])
        span *= 0.5
        if verbose:
            print(f"    polish {rd}: J = {fbest:.5f}")
    return best, fbest
```

</details>

**`fit` and `main`**

The first fit (written to `out/params_v3.json`): a 3 s windowed objective, evolution then
polish, a report on both days. Superseded by `fit_final.py`, whose starts and bootstrap reuse
these two optimisers.

<a id="fit_model.fit"></a>

### `fit()`

Fit the model to the runs with the windowed objective.

```python
fit(batch, seed=0, iters=300, popsize=64, x0=None, verbose=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `seed` |  | `0` | seed of the random numbers |
| `iters` |  | `300` | number of generations |
| `popsize` |  | `64` | number of candidates tried at once |
| `x0` |  | `None` | starting point; None starts at random |
| `verbose` |  | `True` | print the progress |

**Returns** the best vector and its objective value

**Used by** [`main`](#fit_model.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/fit_model.py`](../asv-lidar/static_dynamic_obstacles/bluefin/fit_model.py#L107), lines 107–112</sub>

```python
def fit(batch: Batch, seed=0, iters=300, popsize=64, x0=None, verbose=True):
    fun = lambda T: objective_pop(batch, T, window=WINDOW, w_pos=1.0)
    x, f = differential_evolution(fun, LO, HI, popsize=popsize, iters=iters,
                                  seed=seed, x0=x0, verbose=verbose)
    x, f = polish(fun, x, LO, HI, verbose=verbose)
    return x, f
```

<a id="fit_model.main"></a>

### `main()`

Fit the model once to the first day of logs.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_model.py#L115"><code>static_dynamic_obstacles/bluefin/fit_model.py</code></a>, lines 115–144 (30 lines)</summary>

```python
def main():
    runs = [r for r in load_all() if classify(r) == "moving"]
    train = [r for r in runs if r.session == "2026-07-02"]
    test = [r for r in runs if r.session == "2026-07-03"]
    print(f"train: {len(train)} runs (2026-07-02)   holdout: {len(test)} runs (2026-07-03)")

    b_tr, b_te = make_batch(train), make_batch(test)

    t0 = time.time()
    x, f = fit(b_tr, seed=0, iters=int(os.environ.get("DE_ITERS", 300)))
    print(f"\nfit done in {time.time()-t0:.0f} s, J_train = {f:.5f}")

    params = dyn.as_dict(x)
    for k in dyn.PARAM_NAMES:
        print(f"  {k:10s} {params[k]:10.4f}   [{BOUNDS[k][0]}, {BOUNDS[k][1]}]")

    rep_tr = report(b_tr, params)
    rep_te = report(b_te, params)
    print(f"\ntrain : win psi {rep_tr['win_psi_rms']:6.2f} deg  win pos {rep_tr['win_pos_rms']:5.3f} m  "
          f"free psi {rep_tr['free_psi_rms']:6.2f} deg  free pos {rep_tr['free_pos_rms']:5.2f} m")
    print(f"holdout: win psi {rep_te['win_psi_rms']:6.2f} deg  win pos {rep_te['win_pos_rms']:5.3f} m  "
          f"free psi {rep_te['free_psi_rms']:6.2f} deg  free pos {rep_te['free_pos_rms']:5.2f} m")

    os.makedirs("out", exist_ok=True)
    with open("out/params_v3.json", "w") as fh:
        json.dump({"params": params, "J_train": f,
                   "train_runs": [r.name for r in train],
                   "holdout_runs": [r.name for r in test],
                   "bounds": {k: list(v) for k, v in BOUNDS.items()}}, fh, indent=2)
    print("\nwrote out/params_v3.json")
```

</details>

---

## 6. The final fit (`fit_final.py`)

The docstring lists what changed from the staged fits before it, all from diagnostics, never from
the holdout: the pooled objective, `N_r` bounded away from zero, three starts, and the run-level
bootstrap. It also says `N_rr` is fixed at zero; its bounds allow [0, 60], a discrepancy
`REVIEW.md` section 8.2 found (v3 landed at 0.017 by itself).

The bounds, and a physics-anchored starting point.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L37"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 37–63 (27 lines)</summary>

```python
BOUNDS: Dict[str, tuple] = {
    "T12":       (2.0, 45.0),
    "t_boost":   (0.0, 0.0),   # fixed: fit drives it to zero, so u_boost is undefined
    "u_boost":   (0.5, 0.5),   # fixed (inactive while t_boost = 0)
    "X_uu":      (0.0, 40.0),
    "X_vv":      (0.0, 60.0),   # capped: surge cross-flow drag, not the sway coefficient
    "X_rr":      (0.0, 200.0),
    "X_delta":   (0.0, 6.0),
    "Y_v":       (0.0, 300.0),
    "Y_vv":      (0.0, 300.0),
    "k_R":       (0.05, 15.0),
    "k_race":    (0.0, 4.0),
    "N_r":       (0.0, 120.0),
    "N_rr":      (0.0, 60.0),     # weakly identifiable, but needed for boundedness
    "N_uv":      (-90.0, 250.0),
    "rud_rate":  (10.0, 3000.0),
    "rud_tau":   (0.01, 1.2),
    "rud_delay": (0.0, 1.6),
}
LO = np.array([BOUNDS[k][0] for k in dyn.PARAM_NAMES])
HI = np.array([BOUNDS[k][1] for k in dyn.PARAM_NAMES])

PHYSICS_ANCHOR = dict(dyn.DEFAULT_PARAMS)
PHYSICS_ANCHOR.update(T12=11.0, t_boost=1.0, u_boost=0.5, X_uu=5.0, X_vv=30.0,
                      X_rr=10.0, X_delta=0.2, Y_v=50.0, Y_vv=40.0, k_R=0.9, k_race=1.2,
                      N_r=12.0, N_rr=0.0, N_uv=5.0, rud_rate=300.0,
                      rud_tau=0.3, rud_delay=0.4)
```

</details>

**`fit_once` and `multistart`**

One fit (evolution and polish on `objective_multi`), and the best of three starts: random, the
physics anchor and the previous solution. Different starts reaching the same optimum show it is
not an artefact of initialisation.

<a id="fit_final.fit_once"></a>

### `fit_once()`

One fit: differential evolution, then `polish()`.

```python
fit_once(batch, seed=0, iters=200, popsize=64, x0=None, verbose=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `seed` | `int` | `0` | seed of the random numbers |
| `iters` | `int` | `200` | number of generations |
| `popsize` | `int` | `64` | number of candidates tried at once |
| `x0` |  | `None` | starting point; None starts at random |
| `verbose` | `bool` | `True` | print the progress |

**Returns** the best vector and its objective value

**Used by** [`multistart`](#fit_final.multistart), [`bootstrap`](#fit_final.bootstrap), [`cmd_start`](#fit_final.cmd_start)

<sub>Source: [`static_dynamic_obstacles/bluefin/fit_final.py`](../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L66), lines 66–72</sub>

```python
def fit_once(batch: Batch, seed: int = 0, iters: int = 200, popsize: int = 64,
             x0=None, verbose: bool = True):
    fun = lambda T: objective_multi(batch, T, w_pos=1.0)
    x, f = differential_evolution(fun, LO, HI, popsize=popsize, iters=iters,
                                  seed=seed, x0=x0, verbose=verbose)
    x, f = polish(fun, x, LO, HI, popsize=popsize, verbose=False)
    return x, f
```

<a id="fit_final.multistart"></a>

### `multistart()`

The best of several fits from different starting points.

```python
multistart(batch, iters=200, verbose=True)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `iters` | `int` | `200` | number of generations |
| `verbose` | `bool` | `True` | print the progress |

**Returns** the best vector and its objective value

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L75"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 75–90 (16 lines)</summary>

```python
def multistart(batch: Batch, iters: int = 200, verbose: bool = True):
    starts = [None, dyn.as_vector(PHYSICS_ANCHOR)]
    prev = "out/params_v3.json"
    if os.path.exists(prev):
        starts.append(np.clip(dyn.as_vector(json.load(open(prev))["params"]), LO, HI))

    best_x, best_f = None, np.inf
    for i, x0 in enumerate(starts):
        if verbose:
            print(f"  start {i} ({'random' if x0 is None else 'seeded'})")
        x, f = fit_once(batch, seed=10 * i, iters=iters, x0=x0, verbose=verbose)
        if verbose:
            print(f"    J = {f:.5f}")
        if f < best_f:
            best_x, best_f = x, f
    return best_x, best_f
```

</details>

**`bootstrap`, `load_best` and `save_best`**

A run-level bootstrap with a global search per resample (the earlier form), and the incumbent's
file `out/best.json`, kept across chunked runs.

<a id="fit_final.bootstrap"></a>

### `bootstrap()`

Refit on resampled runs.

```python
bootstrap(batch_runs, n_boot=24, iters=90, x0=None, seed=0) -> np.ndarray
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch_runs` | `List` |  | the runs to draw from |
| `n_boot` | `int` | `24` | number of resamples |
| `iters` | `int` | `90` | number of generations |
| `x0` |  | `None` | starting point; None starts at random |
| `seed` | `int` | `0` | seed of the random numbers |

**Returns** `np.ndarray`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L93"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 93–105 (13 lines)</summary>

```python
def bootstrap(batch_runs: List, n_boot: int = 24, iters: int = 90, x0=None,
              seed: int = 0) -> np.ndarray:
    """Refit on resampled runs. Returns (n_boot, n_params)."""
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot):
        pick = rng.integers(0, len(batch_runs), size=len(batch_runs))
        bb = make_batch([batch_runs[i] for i in pick])
        x, f = fit_once(bb, seed=1000 + b, iters=iters, popsize=48, x0=x0,
                        verbose=False)
        out.append(x)
        print(f"    bootstrap {b+1}/{n_boot}: J = {f:.4f}")
    return np.array(out)
```

</details>

<a id="fit_final.load_best"></a>

### `load_best()`

Best solution found so far across chunked runs.

**Returns** the vector and its objective value, or (None, inf)

**Used by** [`cmd_start`](#fit_final.cmd_start), [`cmd_boot`](#fit_final.cmd_boot), [`main`](#fit_final.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/fit_final.py`](../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L108), lines 108–113</sub>

```python
def load_best():
    """Best solution found so far across chunked runs."""
    if os.path.exists("out/best.json"):
        d = json.load(open("out/best.json"))
        return np.array(d["x"]), float(d["J"])
    return None, np.inf
```

<a id="fit_final.save_best"></a>

### `save_best()`

Keep a vector as the best so far.

```python
save_best(x, f)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `x` | parameter vector |
| `f` | its objective value |

**Used by** [`cmd_start`](#fit_final.cmd_start)

<sub>Source: [`static_dynamic_obstacles/bluefin/fit_final.py`](../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L116), lines 116–117</sub>

```python
def save_best(x, f):
    json.dump({"x": list(map(float, x)), "J": float(f)}, open("out/best.json", "w"))
```

<a id="fit_final.cmd_start"></a>

### `cmd_start()`

One optimiser start.

```python
cmd_start(k, iters, popsize=48)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `k` | `int` |  | the start: 0 physics anchor, 1 best so far, 2 random |
| `iters` | `int` |  | number of generations |
| `popsize` | `int` | `48` | number of candidates tried at once |

**Raises** `SystemExit`

**How it works**

`fit_final start k iters`: start 0 from the physics anchor, start 1 from the incumbent, start 2
random, on the training day only. The result replaces `out/best.json` only if it is better.
Chunked, so each call fits a wall-clock budget.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L120"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 120–143 (24 lines)</summary>

```python
def cmd_start(k: int, iters: int, popsize: int = 48):
    """One optimiser start. Chunked so each call fits the wall-clock budget."""
    runs = [r for r in load_all() if classify(r) == "moving"]
    train = [r for r in runs if r.session == "2026-07-02"]
    b_tr = make_batch(train)
    prev_x, prev_f = load_best()

    if k == 0:
        x0 = dyn.as_vector(PHYSICS_ANCHOR)
        label = "physics anchor"
    elif k == 1:
        if prev_x is None:
            raise SystemExit("start 1 warm-starts from out/best.json, which is absent")
        x0 = np.clip(prev_x, LO, HI)
        label = "incumbent"
    else:
        x0 = None
        label = "random"
    print(f"start {k} ({label}), {iters} generations, popsize {popsize}")
    x, f = fit_once(b_tr, seed=10 * k, iters=iters, popsize=popsize, x0=x0)
    print(f"  J = {f:.5f}   (incumbent {prev_f:.5f})")
    if f < prev_f:
        save_best(x, f)
        print("  -> new best")
```

</details>

<a id="fit_final.cmd_boot"></a>

### `cmd_boot()`

Bootstrap resamples [n0, n1).

```python
cmd_boot(n0, n1, rounds=8, popsize=64)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n0` | `int` |  | first resample |
| `n1` | `int` |  | resample to stop before |
| `rounds` | `int` | `8` | rounds of `polish()` |
| `popsize` | `int` | `64` | number of candidates tried at once |

**How it works**

`fit_final boot n0 n1`: bootstrap resamples n0 to n1 − 1. Each resample draws the 14 training
runs with replacement (a fixed seed, so resample b is always the same), and is **polished from
the full-data optimum** (8 rounds) rather than searched globally, the usual treatment when a
global search per resample is not affordable. 28 resamples give the 28 parameter vectors.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L146"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 146–166 (21 lines)</summary>

```python
def cmd_boot(n0: int, n1: int, rounds: int = 8, popsize: int = 64):
    """Bootstrap resamples [n0, n1). Warm-started at the full-data optimum and
    locally re-optimised, which is the standard treatment when a global search
    per resample is not affordable."""
    runs = [r for r in load_all() if classify(r) == "moving"]
    train = [r for r in runs if r.session == "2026-07-02"]
    x_best, _ = load_best()
    rng = np.random.default_rng(12345)
    picks = [rng.integers(0, len(train), size=len(train)) for _ in range(200)]

    store = {}
    if os.path.exists("out/boot.json"):
        store = json.load(open("out/boot.json"))
    for b in range(n0, n1):
        bb = make_batch([train[i] for i in picks[b]])
        fun = lambda T: objective_multi(bb, T, w_pos=1.0)
        x, f = polish(fun, x_best.copy(), LO, HI, rounds=rounds,
                      popsize=popsize, seed=1000 + b, verbose=False)
        store[str(b)] = list(map(float, x))
        json.dump(store, open("out/boot.json", "w"))
        print(f"  resample {b}: J = {f:.4f}")
```

</details>

<a id="fit_final.main"></a>

### `main()`

Collect the fits and the bootstrap into the final parameters.

**Raises** `SystemExit`

**How it works**

Prints the parameters (flagging any within 1 % of a bound) and the training and holdout errors,
then the bootstrap's 5th and 95th percentiles, and writes `params_final.json`: parameters, the
90 % intervals, every bootstrap vector, the run names and the bounds. The intervals are a
deliverable: they set the training randomisation. They are a lower bound on the uncertainty,
being one day's runs re-optimised locally.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/fit_final.py#L169"><code>static_dynamic_obstacles/bluefin/fit_final.py</code></a>, lines 169–213 (45 lines)</summary>

```python
def main():
    runs = [r for r in load_all() if classify(r) == "moving"]
    train = [r for r in runs if r.session == "2026-07-02"]
    test = [r for r in runs if r.session == "2026-07-03"]
    b_tr, b_te = make_batch(train), make_batch(test)
    print(f"train {len(train)} runs (2026-07-02) | holdout {len(test)} runs (2026-07-03)\n")

    x, f = load_best()
    if x is None:
        raise SystemExit("no out/best.json — run the start chunks first")
    params = dyn.as_dict(x)
    print(f"\n{'parameter':11s} {'value':>10}   bounds")
    for k in dyn.PARAM_NAMES:
        lo, hi = BOUNDS[k]
        span = hi - lo
        flag = ""
        if span > 0 and (abs(params[k] - lo) < 0.01 * span or abs(params[k] - hi) < 0.01 * span):
            flag = "  <-- at bound"
        print(f"  {k:10s} {params[k]:10.4f}   [{lo}, {hi}]{flag}")

    rep_tr, rep_te = report(b_tr, params), report(b_te, params)
    for nm, rp in (("train", rep_tr), ("holdout", rep_te)):
        print(f"{nm:8s}: win psi {rp['win_psi_rms']:6.2f} deg  win pos {rp['win_pos_rms']:5.3f} m  "
              f"free psi {rp['free_psi_rms']:6.2f} deg  free pos {rp['free_pos_rms']:5.2f} m")

    store = json.load(open("out/boot.json"))
    B = np.array([store[k] for k in sorted(store, key=int)])
    print(f"\nbootstrap: {len(B)} resamples of the training runs")
    lo_ci = np.percentile(B, 5, axis=0)
    hi_ci = np.percentile(B, 95, axis=0)
    print(f"\n{'parameter':11s} {'fit':>9} {'5%':>9} {'95%':>9}  {'rel. width':>10}")
    for j, k in enumerate(dyn.PARAM_NAMES):
        w = (hi_ci[j] - lo_ci[j]) / max(abs(params[k]), 1e-6)
        print(f"  {k:10s} {params[k]:9.3f} {lo_ci[j]:9.3f} {hi_ci[j]:9.3f}  {w:10.2f}")

    os.makedirs("out", exist_ok=True)
    json.dump({"params": params, "J_train": f,
               "ci_low": {k: float(v) for k, v in zip(dyn.PARAM_NAMES, lo_ci)},
               "ci_high": {k: float(v) for k, v in zip(dyn.PARAM_NAMES, hi_ci)},
               "bootstrap": B.tolist(),
               "train_runs": [r.name for r in train],
               "holdout_runs": [r.name for r in test],
               "bounds": {k: list(v) for k, v in BOUNDS.items()}},
              open("out/params_final.json", "w"), indent=2)
    print("\nwrote out/params_final.json")
```

</details>

---

## 7. The previous model as a baseline (`baseline_v2.py`)

Every v3 claim is measured against v2, replayed exactly as the simulator used it: its own
`update(rpm, rud, dt)` with the simulator percent, the command held between samples, no
transport delay, from rest at the measured heading.

<a id="baseline_v2.simulate_v2"></a>

### `simulate_v2()`

Replay the runs through the previous model.

```python
simulate_v2(batch, reset_every=None) -> Dict[str, List[np.ndarray]]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `reset_every` | `Optional[float]` | `None` | return to the measured state after this time [s]; None never returns (free run) |

**Returns** `Dict[str, List[np.ndarray]]`

**How it works**

The logged command is the negative of the simulator percent, so the replay passes `-cmd`; with
`+cmd` the model turns the wrong way and scores worse than one that never turns. Window resets
put heading and position back to the measurement, as for v3.

**Used by** [`report_v2`](#baseline_v2.report_v2), `figures.main`, [`validate.model_errors`](#validate.model_errors), [`validate.v4_turn_rates`](#validate.v4_turn_rates), [`validate.v5_path`](#validate.v5_path) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/baseline_v2.py#L29"><code>static_dynamic_obstacles/bluefin/baseline_v2.py</code></a>, lines 29–66 (38 lines)</summary>

```python
def simulate_v2(batch: Batch, reset_every: Optional[float] = None) -> Dict[str, List[np.ndarray]]:
    dt = batch.dt
    F = batch.F
    reset_stride = int(round(reset_every / dt)) if reset_every else 0

    out_psi, out_x, out_y = [], [], []
    for i, run in enumerate(batch.runs):
        m = v2.ShipModel()
        m.reset()
        m._h = float(batch.psi0[i])

        if reset_stride:
            tg = np.arange(F) * dt
            mpsi = np.interp(tg, run.t, batch.meas_psi[i])
            mx = np.interp(tg, run.t, batch.meas_x[i])
            my = np.interp(tg, run.t, batch.meas_y[i])

        psi_h = np.zeros(F)
        x_h = np.zeros(F)
        y_h = np.zeros(F)
        psi_h[0], x_h[0], y_h[0] = m._h, m._x, m._y

        for k in range(1, F):
            rpm = batch.rpm[i, k - 1]
            rud = -batch.cmd[i, k - 1]   # transmitted -> simulator convention
            m.update(float(rpm), float(rud), dt)
            if reset_stride and (k % reset_stride == 0):
                m._h = float(mpsi[k])
                m._x = float(mx[k])
                m._y = float(my[k])
            psi_h[k], x_h[k], y_h[k] = m._h, m._x, m._y

        ii = batch.idx[i]
        out_psi.append(psi_h[ii])
        out_x.append(x_h[ii])
        out_y.append(y_h[ii])

    return {"psi": out_psi, "x": out_x, "y": out_y}
```

</details>

<a id="baseline_v2.report_v2"></a>

### `report_v2()`

The errors of the previous model, as in `report()`.

```python
report_v2(batch, window=5.0) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `window` | `float` | `5.0` | prediction window [s]; None is a free run |

**Returns** `Dict`

**How it works**

The same report as `simulate.report`, so both models are compared on identical footing.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/baseline_v2.py#L69"><code>static_dynamic_obstacles/bluefin/baseline_v2.py</code></a>, lines 69–92 (24 lines)</summary>

```python
def report_v2(batch: Batch, window: float = 5.0) -> Dict:
    pw = simulate_v2(batch, reset_every=window)
    ew_psi, ew_pos = residuals(batch, pw, skip_after_reset=1)
    pf = simulate_v2(batch, reset_every=None)
    ef_psi, ef_pos = residuals(batch, pf)

    per_run = []
    for i, run in enumerate(batch.runs):
        per_run.append({
            "run": run.name,
            "win_psi_rms": float(np.sqrt(np.mean(ew_psi[i] ** 2))),
            "win_pos_rms": float(np.sqrt(np.mean(ew_pos[i] ** 2))),
            "free_psi_rms": float(np.sqrt(np.mean(ef_psi[i] ** 2))),
            "free_pos_rms": float(np.sqrt(np.mean(ef_pos[i] ** 2))),
            "free_pos_final": float(ef_pos[i][-1]),
        })
    return {
        "per_run": per_run,
        "win_psi_rms": rms(ew_psi),
        "win_pos_rms": rms(ew_pos),
        "free_psi_rms": rms(ef_psi),
        "free_pos_rms": rms(ef_pos),
        "free_pos_final_med": float(np.median([p["free_pos_final"] for p in per_run])),
    }
```

</details>

---

## 8. Validation (`validate.py`)

Six tests fixed before the holdout was looked at. Each reports v2, v3 and at least one naive
predictor, because "better than the old model" is weak if the old model is worse than assuming
the vessel does not turn.

**`naive_heading` and `naive_rms`**

Two naive predictors with the same window resets: **freeze** (heading held at its value at the
window's start) and **constant rate** (heading extrapolated at the yaw rate measured there).

<a id="validate.naive_heading"></a>

### `naive_heading()`

Predicted heading (deg) under a naive rule with the same window resets.

```python
naive_heading(run, H, mode) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Run` | one field run (`Run`) |
| `H` | `float` | length of the window [s] |
| `mode` | `str` | `freeze` keeps the heading of the window's start, `constr` its yaw rate too |

**Returns** `np.ndarray`

**Used by** [`naive_rms`](#validate.naive_rms)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L44"><code>static_dynamic_obstacles/bluefin/validate.py</code></a>, lines 44–57 (14 lines)</summary>

```python
def naive_heading(run: Run, H: float, mode: str) -> np.ndarray:
    """Predicted heading (deg) under a naive rule with the same window resets."""
    psi = run.yaw
    t = run.t
    out = np.empty_like(psi)
    r_meas = _smooth_derivative(t, psi)
    for k in range(len(t)):
        w0 = np.floor(t[k] / H) * H
        j = int(np.clip(np.searchsorted(t, w0, side="left"), 0, len(t) - 1))
        if mode == "freeze":
            out[k] = psi[j]
        else:
            out[k] = psi[j] + r_meas[j] * (t[k] - t[j])
    return out
```

</details>

<a id="validate.naive_rms"></a>

### `naive_rms()`

RMS heading error of a naive rule [deg].

```python
naive_rms(runs, H, mode) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `runs` | `List[Run]` | field runs (`Run`) |
| `H` | `float` | length of the window [s] |
| `mode` | `str` | `freeze` keeps the heading of the window's start, `constr` its yaw rate too |

**Returns** `float`

**Used by** [`v1_horizon_table`](#validate.v1_horizon_table), [`open_loop.horizon_table`](field_trial_analysis.md#open_loop.horizon_table)

<sub>Source: [`static_dynamic_obstacles/bluefin/validate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L60), lines 60–65</sub>

```python
def naive_rms(runs: List[Run], H: float, mode: str) -> float:
    errs = []
    for run in runs:
        e = naive_heading(run, H, mode) - run.yaw
        errs.append(e[1:])
    return rms(errs)
```

**`model_errors` and `v1_horizon_table`**

**V1:** heading and position error against the prediction horizon (1, 2, 3, 5, 10 s and free
run), for v2, v3 and both naive predictors.

<a id="validate.model_errors"></a>

### `model_errors()`

Errors of the previous model and of this one, at one window.

```python
model_errors(batch, params, H)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `H` |  | prediction window [s] |

**Returns** for each of the two models: heading errors [deg] and position errors [m]

**Used by** [`v1_horizon_table`](#validate.v1_horizon_table), [`v3_paired`](#validate.v3_paired)

<sub>Source: [`static_dynamic_obstacles/bluefin/validate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L71), lines 71–77</sub>

```python
def model_errors(batch: Batch, params: Dict[str, float], H):
    reset = None if H is None else H
    p3 = simulate(batch, params, reset_every=reset)
    e3_psi, e3_pos = residuals(batch, p3, skip_after_reset=1)
    p2 = simulate_v2(batch, reset_every=reset)
    e2_psi, e2_pos = residuals(batch, p2, skip_after_reset=1)
    return (e2_psi, e2_pos), (e3_psi, e3_pos)
```

<a id="validate.v1_horizon_table"></a>

### `v1_horizon_table()`

V1: errors against the length of the prediction.

```python
v1_horizon_table(batch, runs, params) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `runs` | `List[Run]` | field runs (`Run`) |
| `params` |  | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `List[Dict]`

**Used by** [`main`](#validate.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L80"><code>static_dynamic_obstacles/bluefin/validate.py</code></a>, lines 80–96 (17 lines)</summary>

```python
def v1_horizon_table(batch: Batch, runs: List[Run], params) -> List[Dict]:
    rows = []
    for H in HORIZONS + [None]:
        (e2p, e2x), (e3p, e3x) = model_errors(batch, params, H)
        row = {
            "horizon": "free" if H is None else f"{H:.0f} s",
            "v2_psi": rms(e2p), "v3_psi": rms(e3p),
            "v2_pos": rms(e2x), "v3_pos": rms(e3x),
        }
        if H is not None:
            row["freeze_psi"] = naive_rms(runs, H, "freeze")
            row["constr_psi"] = naive_rms(runs, H, "constr")
        else:
            row["freeze_psi"] = naive_rms(runs, 1e6, "freeze")
            row["constr_psi"] = naive_rms(runs, 1e6, "constr")
        rows.append(row)
    return rows
```

</details>

<a id="validate.v3_paired"></a>

### `v3_paired()`

Per-run paired comparison and a signed-rank test.

```python
v3_paired(batch, params, H=3.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `batch` | `Batch` |  | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` |  | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `H` | `float` | `3.0` | prediction window [s] |

**Returns** RMS heading error per run of the previous model and of this one [deg], and the p-value

**How it works**

**V3:** per-run heading error at 3 s, v2 against v3, and a one-sided Wilcoxon signed-rank test (a
paired test on ranks, which assumes no distribution).

**Used by** [`main`](#validate.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/validate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L99), lines 99–108</sub>

```python
def v3_paired(batch: Batch, params: Dict[str, float], H: float = 3.0):
    """Per-run paired comparison and a signed-rank test."""
    (e2p, _), (e3p, _) = model_errors(batch, params, H)
    a = np.array([np.sqrt(np.mean(e ** 2)) for e in e2p])
    b = np.array([np.sqrt(np.mean(e ** 2)) for e in e3p])
    try:
        stat, p = stats.wilcoxon(a, b, alternative="greater")
    except ValueError:
        stat, p = np.nan, np.nan
    return a, b, float(p)
```

**`v4_turn_rates`, `v5_path` and `v6_drift`**

**V4:** the distribution of yaw rate in free run against the measured one, by the two-sample
Kolmogorov–Smirnov distance (the largest gap between the two cumulative distributions).
**V5:** free-run path length against the measured. **V6:** the drift-angle distribution above
0.5 m/s. (V2 is the trajectory figure, in `figures.py`.)

<a id="validate.v4_turn_rates"></a>

### `v4_turn_rates()`

V4: distribution of the yaw rate, measured and simulated.

```python
v4_turn_rates(batch, params)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** the yaw rates [deg/s] and the Kolmogorov-Smirnov distance of each model

**Used by** `figures.main`, [`main`](#validate.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L111"><code>static_dynamic_obstacles/bluefin/validate.py</code></a>, lines 111–125 (15 lines)</summary>

```python
def v4_turn_rates(batch: Batch, params: Dict[str, float]):
    p3 = simulate(batch, params, reset_every=None)
    p2 = simulate_v2(batch, reset_every=None)
    meas, m2, m3 = [], [], []
    for i, run in enumerate(batch.runs):
        dt = np.diff(run.t)
        meas.append(np.diff(run.yaw) / dt)
        m2.append(np.diff(np.rad2deg(p2["psi"][i])) / dt)
        m3.append(np.diff(np.rad2deg(p3["psi"][i])) / dt)
    meas, m2, m3 = np.concatenate(meas), np.concatenate(m2), np.concatenate(m3)
    return {
        "meas": meas, "v2": m2, "v3": m3,
        "ks_v2": float(stats.ks_2samp(meas, m2).statistic),
        "ks_v3": float(stats.ks_2samp(meas, m3).statistic),
    }
```

</details>

<a id="validate.v5_path"></a>

### `v5_path()`

V5: length of the path travelled, measured and simulated.

```python
v5_path(batch, params)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** one row per run with the lengths [m]

**Used by** [`main`](#validate.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/validate.py`](../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L128), lines 128–137</sub>

```python
def v5_path(batch: Batch, params: Dict[str, float]):
    p3 = simulate(batch, params, reset_every=None)
    p2 = simulate_v2(batch, reset_every=None)
    rows = []
    for i, run in enumerate(batch.runs):
        meas = float(run.path_length())
        d2 = float(np.sum(np.hypot(np.diff(p2["x"][i]), np.diff(p2["y"][i]))))
        d3 = float(np.sum(np.hypot(np.diff(p3["x"][i]), np.diff(p3["y"][i]))))
        rows.append({"run": run.name, "meas": meas, "v2": d2, "v3": d3})
    return rows
```

<a id="validate.v6_drift"></a>

### `v6_drift()`

Drift angle = course over ground minus heading, where speed is adequate.

```python
v6_drift(batch, params)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `batch` | `Batch` | the runs on a common time grid (`Batch`) |
| `params` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** the drift angles [deg]: measured, previous model, this model

**Used by** [`main`](#validate.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L140"><code>static_dynamic_obstacles/bluefin/validate.py</code></a>, lines 140–157 (18 lines)</summary>

```python
def v6_drift(batch: Batch, params: Dict[str, float]):
    """Drift angle = course over ground minus heading, where speed is adequate."""
    def drift(x, y, psi_deg, t):
        dx, dy = np.diff(x), np.diff(y)
        spd = np.hypot(dx, dy) / np.diff(t)
        course = np.degrees(np.arctan2(dx, dy))
        mid = 0.5 * (psi_deg[1:] + psi_deg[:-1])
        d = (course - mid + 180) % 360 - 180
        return d[spd > 0.5]

    p3 = simulate(batch, params, reset_every=None)
    p2 = simulate_v2(batch, reset_every=None)
    dm, d2, d3 = [], [], []
    for i, run in enumerate(batch.runs):
        dm.append(drift(run.x, run.y, run.yaw, run.t))
        d2.append(drift(p2["x"][i], p2["y"][i], np.rad2deg(p2["psi"][i]), run.t))
        d3.append(drift(p3["x"][i], p3["y"][i], np.rad2deg(p3["psi"][i]), run.t))
    return (np.concatenate(dm), np.concatenate(d2), np.concatenate(d3))
```

</details>

<a id="validate.main"></a>

### `main()`

Run the validation tests, with the second day of logs held out.

**How it works**

Runs every test on both days and writes `validation.json`. The recorded holdout results
(`REPORT.md` section 6), heading error:

| Horizon | Freeze | Constant rate | v2 | v3 |
| --- | --- | --- | --- | --- |
| 1 s | 4.10° | 1.22° | 2.43° | 1.31° |
| 3 s | 12.87° | 10.04° | 9.40° | 7.90° |
| 10 s | 20.13° | 31.43° | 19.80° | 13.82° |
| free run | 22.94° | 30.32° | 33.17° | 23.53° |

v3 is better than v2 at every horizon in heading and position (3 s position 0.26 m against
0.50 m), better per run in 6 of 6 (p = 0.016), with turn-rate KS 0.171 against 0.243 and
free-run path-length error −0.79 m against −3.89 m. The review (`REVIEW.md` section 3) qualified
the report: at 2 s too a naive predictor beats v3, and v3's free-run heading (23.5°) is worse
than assuming the vessel never turns (22.9°).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/validate.py#L161"><code>static_dynamic_obstacles/bluefin/validate.py</code></a>, lines 161–220 (60 lines)</summary>

```python
def main():
    params = json.load(open("out/params_final.json"))["params"]
    runs = [r for r in load_all() if classify(r) == "moving"]
    train = [r for r in runs if r.session == "2026-07-02"]
    test = [r for r in runs if r.session == "2026-07-03"]
    b_tr, b_te = make_batch(train), make_batch(test)

    results = {}
    for tag, bb, rr in (("train", b_tr, train), ("holdout", b_te, test)):
        print(f"\n=== V1 heading error vs horizon — {tag} ({len(rr)} runs) ===")
        print(f"{'horizon':>8} {'freeze':>8} {'const-r':>8} {'v2':>8} {'v3':>8} "
              f"{'v2 pos':>8} {'v3 pos':>8}")
        rows = v1_horizon_table(bb, rr, params)
        for row in rows:
            print(f"{row['horizon']:>8} {row['freeze_psi']:8.2f} {row['constr_psi']:8.2f} "
                  f"{row['v2_psi']:8.2f} {row['v3_psi']:8.2f} "
                  f"{row['v2_pos']:8.3f} {row['v3_pos']:8.3f}")
        results[f"v1_{tag}"] = rows

        a, b, p = v3_paired(bb, params, H=3.0)
        print(f"\n=== V3 paired per-run heading RMSE at 3 s — {tag} ===")
        print(f"{'run':26s} {'v2':>8} {'v3':>8} {'better?':>8}")
        for run, x, y in zip(rr, a, b):
            print(f"{run.name:26s} {x:8.2f} {y:8.2f} {'v3' if y < x else 'v2':>8}")
        print(f"  v3 better in {int(np.sum(b < a))}/{len(a)} runs, "
              f"Wilcoxon one-sided p = {p:.4f}")
        results[f"v3_{tag}"] = {"v2": a.tolist(), "v3": b.tolist(), "p": p,
                                "runs": [r.name for r in rr]}

        tr = v4_turn_rates(bb, params)
        print(f"\n=== V4 turn-rate distribution — {tag} ===")
        for nm in ("meas", "v2", "v3"):
            z = tr[nm]
            print(f"  {nm:5s}: mean|r| {np.abs(z).mean():6.2f}  p90|r| "
                  f"{np.percentile(np.abs(z),90):6.2f}  sd {z.std():6.2f} deg/s")
        print(f"  KS distance to measurement: v2 {tr['ks_v2']:.3f}   v3 {tr['ks_v3']:.3f}")
        results[f"v4_{tag}"] = {"ks_v2": tr["ks_v2"], "ks_v3": tr["ks_v3"]}

        pr = v5_path(bb, params)
        m = np.array([q["meas"] for q in pr])
        e2 = np.array([q["v2"] for q in pr]) - m
        e3 = np.array([q["v3"] for q in pr]) - m
        print(f"\n=== V5 free-run path length — {tag} ===")
        print(f"  measured mean {m.mean():5.1f} m | v2 error mean {e2.mean():+5.2f} m "
              f"(abs {np.abs(e2).mean():.2f}) | v3 error mean {e3.mean():+5.2f} m "
              f"(abs {np.abs(e3).mean():.2f})")
        results[f"v5_{tag}"] = {"meas": m.tolist(), "v2_err": e2.tolist(),
                                "v3_err": e3.tolist()}

        dm, d2, d3 = v6_drift(bb, params)
        print(f"\n=== V6 drift angle (course - heading) — {tag} ===")
        print(f"  measured sd {dm.std():5.2f} deg | v2 sd {d2.std():5.2f} | v3 sd {d3.std():5.2f}")
        print(f"  KS to measurement: v2 {stats.ks_2samp(dm,d2).statistic:.3f}  "
              f"v3 {stats.ks_2samp(dm,d3).statistic:.3f}")
        results[f"v6_{tag}"] = {"meas_sd": float(dm.std()), "v2_sd": float(d2.std()),
                                "v3_sd": float(d3.std())}

    os.makedirs("out", exist_ok=True)
    json.dump(results, open("out/validation.json", "w"), indent=2)
    print("\nwrote out/validation.json")
```

</details>

---

## 9. The model file (`make_model.py`, `ship_model_v3.py`)

**`fmt` and `main`**

`ship_model_v3.py` is **generated**, not edited: `make_model.py` fills a template with the values
of `params_final.json` and the headline numbers of `validation.json`, so the model file has no
run-time dependency on the fit and its numbers cannot drift from the fit that produced them.

<a id="make_model.fmt"></a>

### `fmt()`

Write a dictionary as Python source.

```python
fmt(d)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `d` | the dictionary |

**Returns** the text

**Used by** [`main`](#make_model.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/make_model.py`](../asv-lidar/static_dynamic_obstacles/bluefin/make_model.py#L219), lines 219–220</sub>

```python
def fmt(d):
    return "{\n" + "".join(f'    "{k}": {v:.6g},\n' for k, v in d.items()) + "}"
```

<a id="make_model.main"></a>

### `main()`

Write `ship_model_v3.py` from the final parameters.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/make_model.py#L223"><code>static_dynamic_obstacles/bluefin/make_model.py</code></a>, lines 223–250 (28 lines)</summary>

```python
def main():
    j = json.load(open("out/params_final.json"))
    v = json.load(open("out/validation.json")) if os.path.exists("out/validation.json") else None

    stats = dict(v2_free_psi=0, v3_free_psi=0, v2_win_pos=0, v3_win_pos=0,
                 v2_path=0, v3_path=0, v2_ks=0, v3_ks=0)
    if v:
        free = [r for r in v["v1_holdout"] if r["horizon"] == "free"][0]
        w3 = [r for r in v["v1_holdout"] if r["horizon"] == "3 s"][0]
        import numpy as np
        stats.update(v2_free_psi=free["v2_psi"], v3_free_psi=free["v3_psi"],
                     v2_win_pos=w3["v2_pos"], v3_win_pos=w3["v3_pos"],
                     v2_path=float(np.mean(v["v5_holdout"]["v2_err"])),
                     v3_path=float(np.mean(v["v5_holdout"]["v3_err"])),
                     v2_ks=v["v4_holdout"]["ks_v2"], v3_ks=v["v4_holdout"]["ks_v3"])

    import numpy as _np
    B = _np.array(j["bootstrap"])
    src = TEMPLATE.format(
        params_block=fmt(j["params"]),
        ci_low_block=fmt(j["ci_low"]),
        ci_high_block=fmt(j["ci_high"]),
        bootstrap_block=repr(B.round(6).tolist()),
        param_order=repr(list(dyn.PARAM_NAMES)),
        n_train=len(j["train_runs"]), n_test=len(j["holdout_runs"]),
        rud_delay=j["params"]["rud_delay"], **stats)
    open("out/ship_model_v3.py", "w").write(src)
    print("wrote out/ship_model_v3.py")
```

</details>

The identified parameters. `CI_LOW` and `CI_HIGH` below them hold the 90 % bootstrap intervals,
and `BOOTSTRAP` the 28 whole parameter vectors (one line each), in `PARAM_ORDER`. Some values sit
at a bound: `rud_rate` (about 3,000°/s, so the rate limit is inactive and the servo is the lag
and the delay), and `N_r` and `X_rr` near zero; `REPORT.md` section 8 advises against quoting
individual values, because correlated parameters trade off within the bootstrap.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/ship_model_v3.py#L67"><code>static_dynamic_obstacles/bluefin/ship_model_v3.py</code></a>, lines 67–88 (22 lines)</summary>

```python
# ---------------------------------------------------------------------------
# Identified parameters (2026-07-02 session; 90% bootstrap interval alongside)
# ---------------------------------------------------------------------------
IDENTIFIED: Dict[str, float] = {
    "T12": 16.0623,
    "t_boost": 0,
    "u_boost": 0.5,
    "X_uu": 12.8879,
    "X_vv": 50.6376,
    "X_rr": 0.0579934,
    "X_delta": 0.116498,
    "Y_v": 0.923845,
    "Y_vv": 220.976,
    "k_R": 2.17636,
    "k_race": 0.0135134,
    "N_r": 1.03802,
    "N_rr": 0.0173081,
    "N_uv": -83.9691,
    "rud_rate": 2984.75,
    "rud_tau": 0.895208,
    "rud_delay": 0.730117,
}
```

</details>

<a id="ship_model_v3.sample_params"></a>

### `sample_params()`

Draw a parameter set for domain randomisation.

```python
sample_params(rng=None, scale=1.0, jitter=0.05) -> Dict[str, float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `rng` |  | `None` | random number generator (`numpy.random.Generator`) |
| `scale` | `float` | `1.0` | spread of the draws about the mean |
| `jitter` | `float` | `0.05` | extra random spread, as a share of each parameter's standard deviation |

**Returns** `Dict[str, float]`

**How it works**

A **new vessel for one training episode**:

$$\theta = \bar\theta + s\bigl(w\,\theta_i + (1 - w)\,\theta_k - \bar\theta\bigr) + \epsilon,\qquad w \sim \mathcal U(0, 1),\ \ \epsilon_j \sim \mathcal N\bigl(0, (0.05\,s\,\sigma_j)^2\bigr)$$

with $\theta_i, \theta_k$ two random bootstrap vectors, $\bar\theta$ and $\sigma_j$ the bootstrap
mean and standard deviation, $s$ the spread scale (1.0 in training), and each parameter kept on
the sign of its mean. Whole vectors are blended because `k_R`, `N_r` and `N_uv` all scale the yaw
response: independent draws would land off the solution and give vessels that are unstable or
turn the wrong way. Draws are not checked here; acceptance test A5 checks a sample.

**Used by** [`acceptance.a5_randomisation`](#acceptance.a5_randomisation), `vessel_sim.VesselSim.randomised`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/ship_model_v3.py#L137"><code>static_dynamic_obstacles/bluefin/ship_model_v3.py</code></a>, lines 137–171 (35 lines)</summary>

```python
def sample_params(rng=None, scale: float = 1.0, jitter: float = 0.05) -> Dict[str, float]:
    """Draw a parameter set for domain randomisation.

    Draws a convex blend of two bootstrap solutions, plus a small jitter.

    Sampling each parameter independently from its own interval would be wrong
    here. Several parameters are strongly correlated — `k_R`, `N_r` and `N_uv`
    all scale the yaw subsystem, and some have bootstrap intervals wider than
    their own value — so independent draws land off the solution manifold and
    produce simulators that are unstable or turn the wrong way. Blending whole
    bootstrap vectors keeps the correlation structure, and every draw starts
    from a parameter set that actually satisfied the manoeuvring constraints.

    `scale` widens the spread about the bootstrap mean for the case where
    run-to-run variation within one session understates true uncertainty — which
    it does: the bootstrap resamples runs from a single day and re-optimises
    locally from the full-data optimum, so these intervals are a lower bound.
    `scale` > 1 is the honest setting until basin data gives a second estimate.

    Draws are not validated here; `acceptance.py` test A5 checks that a sample
    of them is usable, and that check should be re-run whenever `scale` changes.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = BOOTSTRAP.shape[0]
    i, k = rng.integers(0, n), rng.integers(0, n)
    w = rng.random()
    vec = w * BOOTSTRAP[i] + (1.0 - w) * BOOTSTRAP[k]

    mean = BOOTSTRAP.mean(axis=0)
    vec = mean + (vec - mean) * scale
    if jitter > 0:
        sd = BOOTSTRAP.std(axis=0)
        vec = vec + rng.normal(0.0, jitter * scale, size=vec.shape) * sd
    vec = np.maximum(vec, 0.0) * (mean >= 0) + np.minimum(vec, 0.0) * (mean < 0)
    return {k2: float(v) for k2, v in zip(PARAM_ORDER, vec)}
```

</details>

<a id="ship_model_v3.ShipModel"></a>

### `class ShipModel`

3-DOF manoeuvring model with an explicit actuator path.

```python
class ShipModel(params=None, dt_hint=0.05)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `params` | `Dict[str, float]` | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `dt_hint` | `float` | `0.05` | usual time step [s]; stored, but not used |

**How it works**

- `ShipModel(params)`: the identified parameters or a draw; the same interface as v2,
  `update(rpm, rud, dt)` returning the position change, heading and yaw rate.
- `_delayed_command`: the transport delay as a first-in-first-out queue of
  `round(rud_delay / dt)` commands, rebuilt when `dt` changes.
- `update`: the simulator percent is negated to the transmitted convention, turned into an angle,
  delayed, then one RK4 step.

`src/ship.py` wraps this class for training (sub-steps of at most 0.05 s, reverse braking,
cached parameters); its forward-thrust trajectories are bit-identical to this class
(`tests/test_vessel_model.py`).

**Used by** `vessel_sim.VesselSim.__init__`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/ship_model_v3.py#L174"><code>static_dynamic_obstacles/bluefin/ship_model_v3.py</code></a>, lines 174–236 (63 lines)</summary>

```python
class ShipModel:
    """3-DOF manoeuvring model with an explicit actuator path."""

    def __init__(self, params: Dict[str, float] = None, dt_hint: float = 0.05) -> None:
        self.p = dict(IDENTIFIED if params is None else params)
        self._dt_hint = float(dt_hint)
        self.reset()

    # -- state ------------------------------------------------------------
    def reset(self) -> None:
        self._s = np.zeros((7, 1))
        self._cmd_buf = deque()
        self._buf_dt = None

    def state_dict(self) -> Dict[str, float]:
        u, v, r, psi, delta, x, y = self._s[:, 0]
        return {
            "u_body_mps": float(u),
            "v_body_mps": float(v),
            "yaw_rate_radps": float(r),
            "yaw_rate_degps": float(math.degrees(r)),
            "heading_rad": float(psi),
            "heading_deg": float(math.degrees(psi) % 360.0),
            "rudder_deg": float(math.degrees(delta)),
            "x_m": float(x),
            "y_m": float(y),
            "speed_mps": float(math.hypot(u, v)),
        }

    # -- actuator delay ---------------------------------------------------
    def _delayed_command(self, delta_cmd: float, dt: float) -> float:
        """Pure transport delay, implemented as a FIFO sized by dt."""
        n = int(round(self.p["rud_delay"] / max(dt, 1e-6)))
        if self._buf_dt != dt:
            self._cmd_buf = deque([delta_cmd] * max(n, 0), maxlen=max(n, 1))
            self._buf_dt = dt
        if n <= 0:
            return delta_cmd
        out = self._cmd_buf[0] if len(self._cmd_buf) == self._cmd_buf.maxlen else delta_cmd
        self._cmd_buf.append(delta_cmd)
        return out

    # -- integration ------------------------------------------------------
    def update(self, rpm: float, rud: float, dt: float,
               *, thruster_rpm: float = 0.0) -> Tuple[float, float, float, float]:
        if dt <= 0.0:
            raise ValueError("dt must be > 0")

        x_prev, y_prev = float(self._s[5, 0]), float(self._s[6, 0])

        # simulator percent -> transmitted convention -> angle
        delta_cmd = float(dyn.cmd_percent_to_angle(np.array([-float(rud)]))[0])
        delta_cmd = self._delayed_command(delta_cmd, dt)

        pa = {k: np.array([val]) for k, val in self.p.items()}
        self._s = dyn.rk4_step(self._s, np.array([float(rpm)]),
                               np.array([delta_cmd]), pa, dt)

        dx = float(self._s[5, 0]) - x_prev
        dy = float(self._s[6, 0]) - y_prev
        heading_deg = math.degrees(float(self._s[3, 0])) % 360.0
        yaw_rate_degps = math.degrees(float(self._s[2, 0]))
        return dx, dy, heading_deg, yaw_rate_degps
```

</details>

---

## 10. The control-rate wrapper and the acceptance tests (`vessel_sim.py`, `acceptance.py`)

### 10.1 `VesselSim`

The report's wrapper at the deployment's 2 Hz control rate, reproducing the actuator and timing
the July bridge imposed: a 0.5 s control interval, the bridge's 50 %/s command rate limit, the
identified delay, and an observation one control step stale. The training environment does
**not** use it: `src/ship.py` steps the model inside `env.py`, with the rate limiter off, because
8 of the 19 July runs never had it and v3 predicts them as well (`REVIEW.md` section 8.4). The
acceptance tests use it.

**`VesselState` and `VesselSim`**

- `randomised`: a simulator with drawn parameters.
- `reset`: pose, speed and the last command; the observation buffer filled with the start state.
- `step(action)`: action in [−1, 1] to percent, rate-limited (at most 25 % per 0.5 s), then
  `control_dt / sub_dt` model updates.
- `observe` returns the state one step old; `truth` the current one.

<a id="vessel_sim.VesselState"></a>

#### `class VesselState`

The vessel's state after a control step.

```python
class VesselState(x, y, heading_deg, u, v, yaw_rate_degps, speed, rudder_deg, t)
```

**Fields**

| Name | Type | Meaning |
| --- | --- | --- |
| `x`, `y` | `float` | position [m] |
| `heading_deg` | `float` | heading [deg], clockwise from +y |
| `u` | `float` | surge speed [m/s] |
| `v` | `float` | sway speed [m/s] |
| `yaw_rate_degps` | `float` | yaw rate [deg/s] |
| `speed` | `float` | speed over ground [m/s] |
| `rudder_deg` | `float` | rudder angle [deg] |
| `t` | `float` | time [s] |

**Used by** `VesselSim._state`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/vessel_sim.py#L42"><code>static_dynamic_obstacles/bluefin/vessel_sim.py</code></a>, lines 42–57 (16 lines)</summary>

```python
@dataclass
class VesselState:
    x: float
    y: float
    heading_deg: float
    u: float
    v: float
    yaw_rate_degps: float
    speed: float
    rudder_deg: float
    t: float

    def as_dict(self) -> Dict[str, float]:
        return dict(x=self.x, y=self.y, heading_deg=self.heading_deg,
                    u=self.u, v=self.v, yaw_rate_degps=self.yaw_rate_degps,
                    speed=self.speed, rudder_deg=self.rudder_deg, t=self.t)
```

</details>

<a id="vessel_sim.VesselSim"></a>

#### `class VesselSim`

Vessel plant at the deployment control rate.

```python
class VesselSim(
    params=None, control_dt=0.5, sub_dt=0.05, command_rate_pct_s=50.0, obs_delay_steps=1,
    rpm=NOMINAL_RPM)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `params` | `Optional[Dict[str, float]]` | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `control_dt` | `float` | `0.5` | time between two commands [s] |
| `sub_dt` | `float` | `0.05` | integration step [s] |
| `command_rate_pct_s` | `Optional[float]` | `50.0` | fastest change of the rudder command [%/s]; None sets no limit |
| `obs_delay_steps` | `int` | `1` | age of the state shown, in control steps |
| `rpm` | `float` | `NOMINAL_RPM` | propeller command [rpm-units] |

**Methods**

| Name | Purpose |
| --- | --- |
| `randomised` | A simulator with parameters drawn for domain randomisation. |
| `step` | Advance one control interval. |
| `observe` | Pose as the controller sees it, one control step stale by default. |
| `truth` | Ground-truth pose, for reward shaping and logging — not for the policy. |

**Used by** [`acceptance.a1_bounded`](#acceptance.a1_bounded), [`acceptance.a2_steady_turn`](#acceptance.a2_steady_turn), [`acceptance.a3_timestep`](#acceptance.a3_timestep), [`acceptance.a4_determinism`](#acceptance.a4_determinism), [`acceptance.a7_actuator_parity`](#acceptance.a7_actuator_parity)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/vessel_sim.py#L60"><code>static_dynamic_obstacles/bluefin/vessel_sim.py</code></a>, lines 60–150 (91 lines)</summary>

```python
class VesselSim:
    """Vessel plant at the deployment control rate.

    Usage in an env step:

        sim = VesselSim()
        sim.reset(x=0.0, y=0.0, heading_deg=0.0)
        obs_state = sim.step(action)      # action in [-1, 1]
    """

    def __init__(self,
                 params: Optional[Dict[str, float]] = None,
                 control_dt: float = 0.5,
                 sub_dt: float = 0.05,
                 command_rate_pct_s: Optional[float] = 50.0,
                 obs_delay_steps: int = 1,
                 rpm: float = NOMINAL_RPM) -> None:
        self.params = dict(IDENTIFIED if params is None else params)
        self.control_dt = float(control_dt)
        self.sub_dt = float(sub_dt)
        self.command_rate_pct_s = command_rate_pct_s
        self.obs_delay_steps = int(obs_delay_steps)
        self.rpm = float(rpm)
        self._model = ShipModel(self.params)
        self.reset()

    # -- construction helpers ---------------------------------------------
    @classmethod
    def randomised(cls, rng=None, scale: float = 1.0, **kwargs) -> "VesselSim":
        """A simulator with parameters drawn for domain randomisation."""
        return cls(params=sample_params(rng, scale=scale), **kwargs)

    # -- lifecycle ---------------------------------------------------------
    def reset(self, x: float = 0.0, y: float = 0.0, heading_deg: float = 0.0,
              u: float = 0.0, rudder_pct: float = 0.0) -> VesselState:
        self._model.reset()
        self._model._s[0, 0] = float(u)
        self._model._s[3, 0] = np.deg2rad(float(heading_deg))
        self._model._s[5, 0] = float(x)
        self._model._s[6, 0] = float(y)
        self._last_cmd_pct = float(rudder_pct)
        self._t = 0.0
        st = self._state()
        self._obs_buf = deque([st] * (self.obs_delay_steps + 1),
                              maxlen=self.obs_delay_steps + 1)
        return self.observe()

    # -- stepping ----------------------------------------------------------
    def step(self, action: float, rpm: Optional[float] = None) -> VesselState:
        """Advance one control interval.

        `action` is the policy output in [-1, 1], mapped to rudder percent in
        the simulator convention (the same convention `ship_model.py` took).
        """
        cmd_pct = float(np.clip(action, -1.0, 1.0)) * MAX_RUDDER_PCT
        cmd_pct = self._apply_command_rate_limit(cmd_pct)
        self._last_cmd_pct = cmd_pct

        rpm = self.rpm if rpm is None else float(rpm)
        n_sub = max(1, int(round(self.control_dt / self.sub_dt)))
        dt = self.control_dt / n_sub
        for _ in range(n_sub):
            self._model.update(rpm, cmd_pct, dt)
        self._t += self.control_dt

        self._obs_buf.append(self._state())
        return self.observe()

    def _apply_command_rate_limit(self, cmd_pct: float) -> float:
        if self.command_rate_pct_s is None:
            return cmd_pct
        max_step = self.command_rate_pct_s * self.control_dt
        delta = np.clip(cmd_pct - self._last_cmd_pct, -max_step, max_step)
        return float(self._last_cmd_pct + delta)

    # -- state access ------------------------------------------------------
    def _state(self) -> VesselState:
        d = self._model.state_dict()
        return VesselState(x=d["x_m"], y=d["y_m"], heading_deg=d["heading_deg"],
                           u=d["u_body_mps"], v=d["v_body_mps"],
                           yaw_rate_degps=d["yaw_rate_degps"],
                           speed=d["speed_mps"], rudder_deg=d["rudder_deg"],
                           t=self._t)

    def observe(self) -> VesselState:
        """Pose as the controller sees it, one control step stale by default."""
        return self._obs_buf[0]

    def truth(self) -> VesselState:
        """Ground-truth pose, for reward shaping and logging — not for the policy."""
        return self._state()
```

</details>

<a id="vessel_sim.turning_circle"></a>

#### `turning_circle()`

Hold helm and report the settled turn.

```python
turning_circle(sim, helm=1.0, duration=60.0)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `sim` | `VesselSim` |  | the vessel |
| `helm` | `float` | `1.0` | rudder command in [-1, 1] |
| `duration` | `float` | `60.0` | time the rudder is held [s] |

**Returns** speed before and in the turn, yaw rate, radius and speed ratio

**How it works**

20 s straight to reach cruise, then the helm held for 60 s: the settled speed, yaw rate, radius
(u/r, also in hull lengths) and the speed ratio to the straight run.

**Used by** [`acceptance.a2_steady_turn`](#acceptance.a2_steady_turn)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/vessel_sim.py#L153"><code>static_dynamic_obstacles/bluefin/vessel_sim.py</code></a>, lines 153–167 (15 lines)</summary>

```python
def turning_circle(sim: VesselSim, helm: float = 1.0, duration: float = 60.0):
    """Hold helm and report the settled turn. Used by the acceptance tests."""
    sim.reset()
    # let the vessel reach cruise before applying helm
    for _ in range(int(20.0 / sim.control_dt)):
        sim.step(0.0)
    u0 = sim.truth().u
    for _ in range(int(duration / sim.control_dt)):
        sim.step(helm)
    st = sim.truth()
    r = abs(st.yaw_rate_degps)
    radius = st.u / np.deg2rad(r) if r > 1e-3 else float("inf")
    return dict(u0=u0, u=st.u, yaw_rate_degps=st.yaw_rate_degps,
                radius_m=radius, radius_L=radius / dyn.VESSEL_LENGTH,
                speed_ratio=st.u / max(u0, 1e-6))
```

</details>

### 10.2 The seven checks

Each check corresponds to a failure that occurred while identifying the model and was silent: the
simulator kept producing numbers and a policy would quietly learn the artefact.

**`check` and `a1_bounded`**

**A1:** for helm −1 to 1 and rpm 6 to 24, 120 s held: every state finite, surge ≤ 4 m/s, sway
≤ 2.5 m/s, yaw rate ≤ 120°/s.

<a id="acceptance.check"></a>

#### `check()`

Print and record the result of one test.

```python
check(name, ok, detail='') -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | `str` |  | name of the test |
| `ok` | `bool` |  | whether it passed |
| `detail` | `str` | `''` | the measured values |

**Used by** [`a1_bounded`](#acceptance.a1_bounded), [`a2_steady_turn`](#acceptance.a2_steady_turn), [`a3_timestep`](#acceptance.a3_timestep), [`a4_determinism`](#acceptance.a4_determinism), [`a5_randomisation`](#acceptance.a5_randomisation) and 2 more

<sub>Source: [`static_dynamic_obstacles/bluefin/acceptance.py`](../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L35), lines 35–37</sub>

```python
def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
```

<a id="acceptance.a1_bounded"></a>

#### `a1_bounded()`

States stay finite and inside physical limits over the action envelope.

```python
a1_bounded(params=None, quiet=False) -> bool
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `params` | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `quiet` | `False` | do not print the result |

**Returns** `bool`

**Used by** [`a5_randomisation`](#acceptance.a5_randomisation), [`main`](#acceptance.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L41"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 41–59 (19 lines)</summary>

```python
def a1_bounded(params=None, quiet=False) -> bool:
    """States stay finite and inside physical limits over the action envelope."""
    ok = True
    worst = ""
    for helm in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for rpm in (6.0, 12.0, 18.0, 24.0):
            sim = VesselSim(params=params, rpm=rpm)
            sim.reset()
            for _ in range(240):          # 120 s
                sim.step(helm)
            st = sim.truth()
            bad = (not np.isfinite([st.u, st.v, st.yaw_rate_degps, st.x, st.y]).all()
                   or st.u > 4.0 or abs(st.v) > 2.5 or abs(st.yaw_rate_degps) > 120.0)
            if bad:
                ok = False
                worst = f"helm={helm} rpm={rpm}: u={st.u:.2f} v={st.v:.2f} r={st.yaw_rate_degps:.1f}"
    if not quiet:
        check("A1 bounded over action envelope", ok, worst)
    return ok
```

</details>

<a id="acceptance.a2_steady_turn"></a>

#### `a2_steady_turn()`

Turn rate grows with helm, keeps one sign, and the circle is plausible.

```python
a2_steady_turn(params=None, quiet=False) -> bool
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `params` | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `quiet` | `False` | do not print the result |

**Returns** `bool`

**How it works**

**A2:** turn rate grows with helm (25–100 %), keeps one sign, a full-helm radius of 1–6 L and a
speed ratio of 0.4–0.95.

**Used by** [`a5_randomisation`](#acceptance.a5_randomisation), [`main`](#acceptance.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L62"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 62–81 (20 lines)</summary>

```python
def a2_steady_turn(params=None, quiet=False) -> bool:
    """Turn rate grows with helm, keeps one sign, and the circle is plausible."""
    rows = []
    for helm in (0.25, 0.5, 0.75, 1.0):
        sim = VesselSim(params=params)
        rows.append(turning_circle(sim, helm=helm, duration=60.0))
    r = np.array([abs(x["yaw_rate_degps"]) for x in rows])
    sgn = np.sign([x["yaw_rate_degps"] for x in rows])

    mono = bool(np.all(np.diff(r) > -0.5))
    same_sign = bool(np.all(sgn == sgn[-1]))
    full = rows[-1]
    radius_ok = 1.0 <= full["radius_L"] <= 6.0
    speed_ok = 0.4 <= full["speed_ratio"] <= 0.95
    ok = mono and same_sign and radius_ok and speed_ok
    detail = (f"|r| {np.round(r,1).tolist()} deg/s, full helm radius "
              f"{full['radius_L']:.2f} L, speed ratio {full['speed_ratio']:.2f}")
    if not quiet:
        check("A2 steady turn physical", ok, detail)
    return ok
```

</details>

<a id="acceptance.a3_timestep"></a>

#### `a3_timestep()`

Trajectory must not depend materially on the integration substep.

```python
a3_timestep(params=None, quiet=False) -> bool
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `params` | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |
| `quiet` | `False` | do not print the result |

**Returns** `bool`

**How it works**

**A3:** the trajectory under a sinusoidal helm agrees within 0.25 (m and °) at sub-steps of 0.01,
0.02 and 0.05 s. A 0.1 s step drifts about 0.5 m, which is why the simulator sub-steps.

**Used by** [`a5_randomisation`](#acceptance.a5_randomisation), [`main`](#acceptance.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L84"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 84–104 (21 lines)</summary>

```python
def a3_timestep(params=None, quiet=False) -> bool:
    """Trajectory must not depend materially on the integration substep."""
    ref = None
    ok = True
    spread = 0.0
    for sub in (0.01, 0.02, 0.05):   # the supported range; 0.1 drifts ~0.5 m
        sim = VesselSim(params=params, sub_dt=sub)
        sim.reset()
        for k in range(60):
            sim.step(np.sin(k * 0.4))
        st = sim.truth()
        vec = np.array([st.x, st.y, st.heading_deg])
        if ref is None:
            ref = vec
        else:
            d = float(np.max(np.abs(vec - ref)))
            spread = max(spread, d)
    ok = spread < 0.25
    if not quiet:
        check("A3 timestep consistency", ok, f"max deviation {spread:.3f} (x/y in m, heading in deg)")
    return ok
```

</details>

<a id="acceptance.a4_determinism"></a>

#### `a4_determinism()`

Two identical runs must give identical results.

```python
a4_determinism() -> bool
```

**Returns** `bool`

**How it works**

**A4:** two identical runs give identical results.

**Used by** [`main`](#acceptance.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/acceptance.py`](../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L107), lines 107–118</sub>

```python
def a4_determinism() -> bool:
    outs = []
    for _ in range(2):
        sim = VesselSim()
        sim.reset()
        for k in range(60):
            sim.step(np.sin(k * 0.3))
        st = sim.truth()
        outs.append((st.x, st.y, st.heading_deg))
    ok = outs[0] == outs[1]
    check("A4 determinism", ok, "" if ok else f"{outs[0]} vs {outs[1]}")
    return ok
```

<a id="acceptance.a5_randomisation"></a>

#### `a5_randomisation()`

Every domain-randomisation draw must itself be a usable simulator.

```python
a5_randomisation(n=12, scale=1.0) -> bool
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `n` | `int` | `12` | number of draws |
| `scale` | `float` | `1.0` | spread of the draws about the mean |

**Returns** `bool`

**How it works**

**A5:** 12 draws of `sample_params` (seed 0) each pass A1 to A3. Rerun whenever the scale
changes.

**Used by** [`main`](#acceptance.main)

<sub>Source: [`static_dynamic_obstacles/bluefin/acceptance.py`](../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L121), lines 121–132</sub>

```python
def a5_randomisation(n: int = 12, scale: float = 1.0) -> bool:
    """Every domain-randomisation draw must itself be a usable simulator."""
    rng = np.random.default_rng(0)
    bad = 0
    for _ in range(n):
        p = sample_params(rng, scale=scale)
        if not (a1_bounded(p, quiet=True) and a2_steady_turn(p, quiet=True)
                and a3_timestep(p, quiet=True)):
            bad += 1
    ok = bad == 0
    check("A5 domain-randomisation safety", ok, f"{n - bad}/{n} draws usable")
    return ok
```

<a id="acceptance.a6_field_regression"></a>

#### `a6_field_regression()`

Guard against edits that quietly undo the identification.

```python
a6_field_regression() -> bool
```

**Returns** `bool`

**How it works**

**A6:** `validation.json` still shows v3 better than v2 on the holdout (free-run and 10 s heading,
free-run position, turn-rate KS, path length), guarding against edits that undo the
identification.

**Used by** [`main`](#acceptance.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L135"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 135–157 (23 lines)</summary>

```python
def a6_field_regression() -> bool:
    """Guard against edits that quietly undo the identification."""
    import os
    path = next((q for q in ("validation.json", "out/validation.json")
                 if os.path.exists(q)), None)
    if path is None:
        check("A6 field regression guard", False, "validation.json missing — run validate.py")
        return False
    val = json.load(open(path))
    rows = {r["horizon"]: r for r in val["v1_holdout"]}
    checks = [
        ("free-run heading", rows["free"]["v3_psi"] < rows["free"]["v2_psi"]),
        ("10 s heading", rows["10 s"]["v3_psi"] < rows["10 s"]["v2_psi"]),
        ("free-run position", rows["free"]["v3_pos"] < rows["free"]["v2_pos"]),
        ("turn-rate KS", val["v4_holdout"]["ks_v3"] < val["v4_holdout"]["ks_v2"]),
        ("path length", abs(np.mean(val["v5_holdout"]["v3_err"]))
         < abs(np.mean(val["v5_holdout"]["v2_err"]))),
    ]
    ok = all(c[1] for c in checks)
    failed = [c[0] for c in checks if not c[1]]
    check("A6 field regression guard", ok,
          "all holdout metrics still beat v2" if ok else f"regressed: {failed}")
    return ok
```

</details>

<a id="acceptance.a7_actuator_parity"></a>

#### `a7_actuator_parity()`

The bridge's command rate limit must be reproduced in training.

```python
a7_actuator_parity() -> bool
```

**Returns** `bool`

**How it works**

**A7:** the wrapper's rate limit acts and can be switched off, the transport delay is non-zero,
and the observation is stale.

**Used by** [`main`](#acceptance.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L160"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 160–185 (26 lines)</summary>

```python
def a7_actuator_parity() -> bool:
    """The bridge's command rate limit must be reproduced in training."""
    sim = VesselSim(command_rate_pct_s=50.0)
    sim.reset()
    sim.step(1.0)
    first = sim._last_cmd_pct
    limited = abs(first - 0.0) <= 50.0 * sim.control_dt + 1e-6

    free = VesselSim(command_rate_pct_s=None)
    free.reset()
    free.step(1.0)
    unlimited = abs(free._last_cmd_pct) > 99.0

    # transport delay present in the model
    delay_ok = IDENTIFIED["rud_delay"] > 0.0
    # observation staleness present
    s = VesselSim(obs_delay_steps=1)
    s.reset()
    s.step(1.0)
    stale_ok = s.observe().t < s.truth().t

    ok = limited and unlimited and delay_ok and stale_ok
    check("A7 actuator parity", ok,
          f"rate limit {limited}, ablation {unlimited}, "
          f"delay {IDENTIFIED['rud_delay']:.2f}s, obs staleness {stale_ok}")
    return ok
```

</details>

<a id="acceptance.main"></a>

#### `main()`

Run the seven acceptance tests.

```python
main() -> int
```

**Returns** `int`

**How it works**

Runs all seven; the exit code is non-zero if any fails, so it can gate a training job.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/acceptance.py#L188"><code>static_dynamic_obstacles/bluefin/acceptance.py</code></a>, lines 188–200 (13 lines)</summary>

```python
def main() -> int:
    print("Simulator acceptance tests\n")
    a1_bounded()
    a2_steady_turn()
    a3_timestep()
    a4_determinism()
    a5_randomisation()
    a6_field_regression()
    a7_actuator_parity()

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    return 1 if n_fail else 0
```

</details>

---

## 11. Where the model is used

| Where | How |
| --- | --- |
| `src/ship.py` | imports `dynamics` and `ship_model_v3` from `bluefin/` (appended to the path, with a check that no other `dynamics` module shadows it); adds sub-steps of at most 0.05 s and reverse braking by operator splitting (`rl_policy_vessel_sensors.md`, section 4) |
| `src/env.py` | a new parameter set per episode from `sample_params` at `VESSEL_RANDOMISATION_SCALE` (1.0); the nominal hull for evaluation on the identified plant |
| `src/stopping.py`, safety layer | the identified model predicts braking paths and candidate commands (`safety_layer.md`) |
| `field_deployment/DYNAMIC/p3_bridge.py` | the stopping table `p3_stopping_profiles.pkl` is fingerprinted by hashing every `.py` and `.json` at the top level of `bluefin/`; editing any of them invalidates it, which is why `explain/` is a subfolder |
| `field_deployment/DYNAMIC/trial_analysis/` | `open_loop.py` and `twin.py` (claim C-18) run logged commands and twins through the training model and a calibrated fit; `coverage.py` (C-19) draws 2,000 vessels exactly as training does (`field_trial_analysis.md`) |

---

## 12. Refit v4 (`refit_v4/refit_v4.py`)

`REVIEW.md` found three training segments ending in seconds of motion against the heading: the
vessel being hauled back (on `trial_2` the bridge's display shows −0.60 m/s surge while forward
thrust is commanded), and `N_uv` within 2 % of its lower bound. The refit trims those windows by
a rule fixed in advance, widens the `N_uv` bound, and otherwise repeats `fit_final.py`.

The data folder, the output folder per variant, the trim rule's constants (a step of at least
0.15 m, three in a row), the **adoption tolerance** (5 %), the widened `N_uv` bound, and variant
"b", added **after** variant "a" failed, with `N_rr` fixed at zero as `fit_final.py` documents.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L68"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 68–92 (25 lines)</summary>

```python
DATA_DIR = BLUEFIN.parent.parent / "field_deployment" / "STATIC"
OUT = HERE / ("out" if os.environ.get("REFIT_VARIANT", "a") == "a" else "out_b")

AGAINST_MIN_STEP_M = 0.15
AGAINST_MIN_RUN = 3
ADOPT_TOLERANCE = 0.05

BOUNDS = dict(V3_BOUNDS)
BOUNDS["N_uv"] = (-250.0, 250.0)

# Variant "b" -- **post hoc**, added after variant "a" failed A5 (11/12 draws)
# with `N_rr` at its upper bound.  `fit_final.py`'s docstring says `N_rr` is
# "fixed at zero" (unidentifiable against `N_r`), but its BOUNDS allowed
# [0, 60]; v3 landed at 0.017 by itself.  "b" fixes it at zero as documented.
# Same trims, same adoption criteria -- but a variant run because another
# failed is weaker evidence, and it is reported as such.
VARIANT = os.environ.get("REFIT_VARIANT", "a")
if VARIANT == "b":
    BOUNDS["N_rr"] = (0.0, 0.0)
LO = np.array([BOUNDS[k][0] for k in dyn.PARAM_NAMES])
HI = np.array([BOUNDS[k][1] for k in dyn.PARAM_NAMES])

START_ITERS = 110
START_POPSIZE = 48
N_BOOT = 28
```

</details>

**`against_heading_start` and `trim`**

A pose step is **against the heading** when it covers at least 0.15 m with a course more than 90°
from the mid-step heading. Three in a row mark motion the vessel cannot produce (the bridge clips
propulsion at zero, so it cannot reverse under its own power), and the run is cut there. The rule
fired on exactly the three suspect segments, all at 18.5 s, and on nothing in the holdout.

<a id="refit_v4.against_heading_start"></a>

### `against_heading_start()`

Pose index where sustained motion against the heading begins, or -1.

```python
against_heading_start(run) -> int
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Run` | one field run (`Run`) |

**Returns** `int`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L98"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 98–111 (14 lines)</summary>

```python
def against_heading_start(run: Run) -> int:
    """Pose index where sustained motion against the heading begins, or -1."""
    dx, dy = np.diff(run.x), np.diff(run.y)
    step = np.hypot(dx, dy)
    course = np.degrees(np.arctan2(dx, dy))
    mid = 0.5 * (run.yaw[1:] + run.yaw[:-1])
    diff = np.abs((course - mid + 180.0) % 360.0 - 180.0)
    against = (step >= AGAINST_MIN_STEP_M) & (diff > 90.0)
    count = 0
    for k, flag in enumerate(against):
        count = count + 1 if flag else 0
        if count >= AGAINST_MIN_RUN:
            return k - AGAINST_MIN_RUN + 1
    return -1
```

</details>

<a id="refit_v4.trim"></a>

### `trim()`

Cut a run where the vessel starts to move against its heading.

```python
trim(run) -> Tuple[Run, Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `run` | `Run` | one field run (`Run`) |

**Returns** `Tuple[Run, Dict]` – the run, and what was cut (empty when nothing was)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L114"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 114–126 (13 lines)</summary>

```python
def trim(run: Run) -> Tuple[Run, Dict]:
    k = against_heading_start(run)
    if k < 0:
        return run, {}
    t_end = float(run.t[k])
    keep_c = run.tc <= t_end + 1e-9
    trimmed = Run(name=run.name, session=run.session,
                  t=run.t[:k + 1], x=run.x[:k + 1], y=run.y[:k + 1], yaw=run.yaw[:k + 1],
                  tc=run.tc[keep_c], rudder_cmd=run.rudder_cmd[keep_c],
                  rpm_cmd=run.rpm_cmd[keep_c], meta=dict(run.meta))
    return trimmed, {"run": run.name, "t_cut_s": round(t_end, 2),
                     "duration_s": round(run.duration, 2),
                     "samples_removed": int(run.n - trimmed.n)}
```

</details>

**`datasets`, `fit_once`, `cmd_dry` and `cmd_fit`**

`dry` reports the trims and times one evaluation; `fit` runs three starts (physics anchor, v3,
random; 110 generations of 48) and 28 bootstrap resamples polished from the best, and writes
`params_v4.json`.

<a id="refit_v4.datasets"></a>

### `datasets()`

The July runs, split into training and test, before and after `trim()`.

**Returns** training runs untrimmed and trimmed, test runs untrimmed and trimmed, and the cuts

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L129"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 129–145 (17 lines)</summary>

```python
def datasets():
    runs = [r for r in load_all(str(DATA_DIR)) if classify(r) == "moving"]
    train_raw = [r for r in runs if r.session == "2026-07-02"]
    test_raw = [r for r in runs if r.session == "2026-07-03"]
    trims = []
    train, test_trim = [], []
    for r in train_raw:
        t, info = trim(r)
        train.append(t)
        if info:
            trims.append({**info, "split": "train"})
    for r in test_raw:
        t, info = trim(r)
        test_trim.append(t)
        if info:
            trims.append({**info, "split": "holdout"})
    return train_raw, train, test_raw, test_trim, trims
```

</details>

<a id="refit_v4.fit_once"></a>

### `fit_once()`

One fit: differential evolution, then `polish()`.

```python
fit_once(batch, seed, iters, popsize, x0)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `batch` | the runs on a common time grid (`Batch`) |
| `seed` | seed of the random numbers |
| `iters` | number of generations |
| `popsize` | number of candidates tried at once |
| `x0` | starting point; None starts at random |

**Returns** the best vector and its objective value

<sub>Source: [`static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py`](../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L151), lines 151–155</sub>

```python
def fit_once(batch, seed, iters, popsize, x0):
    fun = lambda T: objective_multi(batch, T, w_pos=1.0)
    x, f = differential_evolution(fun, LO, HI, popsize=popsize, iters=iters,
                                  seed=seed, x0=x0, verbose=True)
    return polish(fun, x, LO, HI, popsize=popsize, verbose=False)
```

<a id="refit_v4.cmd_dry"></a>

### `cmd_dry()`

Report the cuts and time one evaluation of the objective.

<sub>Source: [`static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py`](../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L158), lines 158–169</sub>

```python
def cmd_dry():
    train_raw, train, test_raw, _, trims = datasets()
    print(f"train {len(train)} runs, holdout {len(test_raw)} runs")
    for t in trims:
        print("  trimmed", t)
    b = make_batch(train)
    theta = np.vstack([np.clip(dyn.as_vector(v3.IDENTIFIED), LO, HI)] * START_POPSIZE)
    t0 = time.time()
    j = objective_multi(b, theta, w_pos=1.0)
    print(f"one population evaluation: {time.time() - t0:.2f} s, J(v3) = {j[0]:.5f}")
    j_raw = objective_multi(make_batch(train_raw), theta[:1], w_pos=1.0)[0]
    print(f"J(v3) on the untrimmed training set = {j_raw:.5f}")
```

<a id="refit_v4.cmd_fit"></a>

### `cmd_fit()`

Fit from three starts and save the best.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L172"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 172–214 (43 lines)</summary>

```python
def cmd_fit():
    OUT.mkdir(exist_ok=True)
    _, train, _, _, trims = datasets()
    json.dump(trims, open(OUT / "trims.json", "w"), indent=2)
    b_tr = make_batch(train)

    starts = [("physics anchor", dyn.as_vector(PHYSICS_ANCHOR)),
              ("v3 incumbent", np.clip(dyn.as_vector(v3.IDENTIFIED), LO, HI)),
              ("random", None)]
    results = []
    for k, (label, x0) in enumerate(starts):
        t0 = time.time()
        print(f"start {k} ({label})")
        x, f = fit_once(b_tr, seed=10 * k, iters=START_ITERS, popsize=START_POPSIZE, x0=x0)
        print(f"  J = {f:.5f}  ({time.time() - t0:.0f} s)")
        results.append({"label": label, "J": float(f), "x": list(map(float, x))})
        json.dump(results, open(OUT / "starts.json", "w"), indent=2)
    best = min(results, key=lambda r: r["J"])
    x_best = np.array(best["x"])

    rng = np.random.default_rng(12345)
    picks = [rng.integers(0, len(train), size=len(train)) for _ in range(N_BOOT)]
    boot = []
    for b, pick in enumerate(picks):
        bb = make_batch([train[i] for i in pick])
        fun = lambda T: objective_multi(bb, T, w_pos=1.0)
        x, f = polish(fun, x_best.copy(), LO, HI, rounds=8, popsize=64,
                      seed=1000 + b, verbose=False)
        boot.append(list(map(float, x)))
        print(f"  resample {b}: J = {f:.4f}")
        json.dump(boot, open(OUT / "boot.json", "w"))

    B = np.array(boot)
    params = dyn.as_dict(x_best)
    json.dump({"params": params, "J_train": best["J"], "start": best["label"],
               "ci_low": dict(zip(dyn.PARAM_NAMES, np.percentile(B, 5, axis=0).tolist())),
               "ci_high": dict(zip(dyn.PARAM_NAMES, np.percentile(B, 95, axis=0).tolist())),
               "bootstrap": B.tolist(),
               "train_runs": [r.name for r in train],
               "trims": trims,
               "bounds": {k: list(v) for k, v in BOUNDS.items()}},
              open(OUT / "params_v4.json", "w"), indent=2)
    print("wrote out/params_v4.json")
```

</details>

**`naive_rms`, `metrics`, `sample_from` and `cmd_report`**

The adoption decision, fixed before the fit: v4 replaces v3 only if, on the untrimmed holdout,
none of free-run heading, 10 s heading, free-run position, turn-rate KS and mean absolute
path-length error is more than 5 % worse than v3's, **and** A1 to A3 pass on v4 and on 12 draws of
its bootstrap (A5). `sample_from` is `sample_params` over any bootstrap.

**Outcome** (`REVIEW.md` sections 8.2 and 8.3): v4 improved every windowed horizon from 2 s and
position, but only 11 of 12 draws were usable, with six parameters within 3 % of a bound. v4b
(post hoc) was the first model to beat the freeze baseline in free run (21.1°), but its
path-length error was 37 % worse than v3's, beyond tolerance, and again 11 of 12 draws passed.
**Neither was adopted; the simulator keeps v3.** What the refit showed: removing 41 samples moved
the yaw and actuator parameters by more than their own bootstrap intervals, so the identification
is not robust to data selection, and the calibration sessions' servo steps and turning circles
are what separate the traded terms.

<a id="refit_v4.naive_rms"></a>

### `naive_rms()`

RMS heading error of a naive rule [deg].

```python
naive_rms(runs, H, mode) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `runs` | `List[Run]` | field runs (`Run`) |
| `H` | `float` | length of the window [s] |
| `mode` | `str` | `freeze` keeps the heading of the window's start, `constr` its yaw rate too |

**Returns** `float`

<sub>Source: [`static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py`](../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L220), lines 220–230</sub>

```python
def naive_rms(runs: List[Run], H: float, mode: str) -> float:
    errs = []
    for run in runs:
        psi, t = run.yaw, run.t
        r_meas = _smooth_derivative(t, psi)
        out = np.empty_like(psi)
        for k in range(len(t)):
            j = int(np.clip(np.searchsorted(t, np.floor(t[k] / H) * H, side="left"), 0, len(t) - 1))
            out[k] = psi[j] if mode == "freeze" else psi[j] + r_meas[j] * (t[k] - t[j])
        errs.append((out - psi)[1:])
    return rms(errs)
```

<a id="refit_v4.metrics"></a>

### `metrics()`

All error measures of one parameter set over the runs.

```python
metrics(runs, params) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `runs` | `List[Run]` | field runs (`Run`) |
| `params` | `Dict[str, float]` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** `Dict`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L233"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 233–263 (31 lines)</summary>

```python
def metrics(runs: List[Run], params: Dict[str, float]) -> Dict:
    batch = make_batch(runs)
    row = {}
    for H in (1.0, 2.0, 3.0, 5.0, 10.0, None):
        pred = simulate(batch, params, reset_every=H)
        e_psi, e_pos = residuals(batch, pred, skip_after_reset=1)
        tag = "free" if H is None else f"{H:.0f}s"
        row[f"psi_{tag}"] = rms(e_psi)
        row[f"pos_{tag}"] = rms(e_pos)

    free = simulate(batch, params, reset_every=None)
    meas_r, sim_r, path_err, drift_m, drift_s = [], [], [], [], []
    for i, run in enumerate(runs):
        dt = np.diff(run.t)
        meas_r.append(np.diff(run.yaw) / dt)
        sim_r.append(np.diff(np.rad2deg(free["psi"][i])) / dt)
        sim_len = float(np.sum(np.hypot(np.diff(free["x"][i]), np.diff(free["y"][i]))))
        path_err.append(sim_len - run.path_length())
        for xs, ys, psi, store in ((run.x, run.y, run.yaw, drift_m),
                                   (free["x"][i], free["y"][i], np.rad2deg(free["psi"][i]), drift_s)):
            ddx, ddy = np.diff(xs), np.diff(ys)
            spd = np.hypot(ddx, ddy) / dt
            d = (np.degrees(np.arctan2(ddx, ddy)) - 0.5 * (psi[1:] + psi[:-1]) + 180.0) % 360.0 - 180.0
            store.append(d[spd > 0.5])
    meas_r, sim_r = np.concatenate(meas_r), np.concatenate(sim_r)
    row["ks_turn_rate"] = float(stats.ks_2samp(meas_r, sim_r).statistic)
    row["path_err_mean"] = float(np.mean(path_err))
    row["path_err_abs"] = float(np.mean(np.abs(path_err)))
    row["drift_sd_meas"] = float(np.concatenate(drift_m).std())
    row["drift_sd_sim"] = float(np.concatenate(drift_s).std())
    return row
```

</details>

<a id="refit_v4.sample_from"></a>

### `sample_from()`

`ship_model_v3.sample_params`, over an arbitrary bootstrap.

```python
sample_from(bootstrap, rng, scale=1.0, jitter=0.05) -> Dict[str, float]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bootstrap` | `np.ndarray` |  | the bootstrap solutions, one per row |
| `rng` |  |  | random number generator (`numpy.random.Generator`) |
| `scale` |  | `1.0` | spread of the draws about the mean |
| `jitter` |  | `0.05` | extra random spread, as a share of each parameter's standard deviation |

**Returns** `Dict[str, float]`

<sub>Source: [`static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py`](../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L266), lines 266–277</sub>

```python
def sample_from(bootstrap: np.ndarray, rng, scale=1.0, jitter=0.05) -> Dict[str, float]:
    """`ship_model_v3.sample_params`, over an arbitrary bootstrap."""
    n = bootstrap.shape[0]
    i, k = rng.integers(0, n), rng.integers(0, n)
    w = rng.random()
    vec = w * bootstrap[i] + (1.0 - w) * bootstrap[k]
    mean = bootstrap.mean(axis=0)
    vec = mean + (vec - mean) * scale
    if jitter > 0:
        vec = vec + rng.normal(0.0, jitter * scale, size=vec.shape) * bootstrap.std(axis=0)
    vec = np.maximum(vec, 0.0) * (mean >= 0) + np.minimum(vec, 0.0) * (mean < 0)
    return dict(zip(dyn.PARAM_NAMES, map(float, vec)))
```

<a id="refit_v4.cmd_report"></a>

### `cmd_report()`

Compare the refit with the present model on the test runs.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py#L280"><code>static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py</code></a>, lines 280–350 (71 lines)</summary>

```python
def cmd_report():
    import acceptance as acc
    from vessel_sim import VesselSim, turning_circle

    fit = json.load(open(OUT / "params_v4.json"))
    p4, p3 = fit["params"], dict(v3.IDENTIFIED)
    train_raw, train, test_raw, test_trim, trims = datasets()

    table = {}
    for split, runs in (("train_trimmed", train), ("train_untrimmed", train_raw),
                        ("holdout", test_raw), ("holdout_trimmed", test_trim)):
        table[split] = {"v3": metrics(runs, p3), "v4": metrics(runs, p4)}
        table[split]["naive"] = {f"freeze_{H:.0f}s": naive_rms(runs, H, "freeze")
                                 for H in (1.0, 2.0, 3.0, 5.0, 10.0)}
        table[split]["naive"]["freeze_free"] = naive_rms(runs, 1e6, "freeze")

    hold = table["holdout"]
    criteria = {k: (hold["v4"][k], hold["v3"][k],
                    hold["v4"][k] <= hold["v3"][k] * (1.0 + ADOPT_TOLERANCE))
                for k in ("psi_free", "psi_10s", "pos_free", "ks_turn_rate", "path_err_abs")}

    # A1-A5 on the v4 hull and bootstrap.
    acc.RESULTS.clear()
    a1 = acc.a1_bounded(p4, quiet=True)
    a2 = acc.a2_steady_turn(p4, quiet=True)
    a3 = acc.a3_timestep(p4, quiet=True)
    rng = np.random.default_rng(0)
    B = np.array(fit["bootstrap"])
    draws_ok = 0
    for _ in range(12):
        p = sample_from(B, rng)
        draws_ok += int(acc.a1_bounded(p, quiet=True) and acc.a2_steady_turn(p, quiet=True)
                        and acc.a3_timestep(p, quiet=True))
    turns = [turning_circle(VesselSim(params=p4), helm=h, duration=60.0)
             for h in (0.25, 0.5, 0.75, 1.0)]
    acceptance = {"A1": a1, "A2": a2, "A3": a3, "A5_draws_usable": f"{draws_ok}/12",
                  "A5": draws_ok == 12,
                  "steady_turn_degps": [round(abs(t["yaw_rate_degps"]), 2) for t in turns],
                  "radius_L": round(turns[-1]["radius_L"], 2),
                  "speed_ratio": round(turns[-1]["speed_ratio"], 3)}

    at_bound = []
    for k in dyn.PARAM_NAMES:
        lo, hi = BOUNDS[k]
        span = hi - lo
        if span > 0 and min(abs(p4[k] - lo), abs(p4[k] - hi)) < 0.03 * span:
            at_bound.append(k)

    adopt = all(c[2] for c in criteria.values()) and a1 and a2 and a3 and draws_ok == 12
    report = {"trims": trims, "table": table,
              "criteria": {k: {"v4": v[0], "v3": v[1], "ok": v[2]} for k, v in criteria.items()},
              "acceptance": acceptance, "params_v3": p3, "params_v4": p4,
              "ci_low": fit["ci_low"], "ci_high": fit["ci_high"],
              "at_bound_v4": at_bound, "adopt": bool(adopt),
              "tolerance": ADOPT_TOLERANCE}
    json.dump(report, open(OUT / "validation_v4.json", "w"), indent=2)

    print(json.dumps({"trims": trims, "criteria": report["criteria"],
                      "acceptance": acceptance, "at_bound_v4": at_bound,
                      "adopt": adopt}, indent=2))
    for split in ("holdout", "train_trimmed"):
        print(f"\n{split}")
        for key in ("psi_1s", "psi_2s", "psi_3s", "psi_5s", "psi_10s", "psi_free",
                    "pos_3s", "pos_10s", "pos_free", "ks_turn_rate", "path_err_mean",
                    "path_err_abs", "drift_sd_meas", "drift_sd_sim"):
            print(f"  {key:14s} v3 {table[split]['v3'][key]:8.3f}   v4 {table[split]['v4'][key]:8.3f}")
        print("  naive", {k: round(v, 2) for k, v in table[split]["naive"].items()})
    print("\nparameters")
    for k in dyn.PARAM_NAMES:
        print(f"  {k:10s} v3 {p3[k]:10.4f}   v4 {p4[k]:10.4f}   "
              f"[{fit['ci_low'][k]:.3f}, {fit['ci_high'][k]:.3f}]   bounds {BOUNDS[k]}")
```

</details>

---

## 13. The February 2026 logs (`feb2026/`)

The February runs were driven by radio control in the basin: settled full-rudder turns, crash
stops under reverse throttle and coast-downs, the regimes the July data lacks. They test v3 where
its behaviour came from priors.

### 13.1 Reading the logs (`feb_logs.py`)

The data folder (`field_deployment/STATIC/data/test_1.log` … `test_4.log`), the receiver's
neutral and end values, and the line patterns. The receiver channels, established from the logs:
**S1 is the throttle** (neutral 1511 µs, reverse below) and **S2 the rudder** (neutral 1467,
ends 1000 and 1967), the reverse of what the `log_parser.py` docstring said.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L36"><code>static_dynamic_obstacles/bluefin/feb2026/feb_logs.py</code></a>, lines 36–51 (16 lines)</summary>

```python
HERE = os.path.dirname(os.path.abspath(__file__))
BLUEFIN = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(BLUEFIN, "..", ".."))
DATA_DIR = os.path.join(REPO, "field_deployment", "STATIC", "data")
if BLUEFIN not in sys.path:
    sys.path.insert(0, BLUEFIN)

S1_NEUTRAL = 1511.0
S2_NEUTRAL = 1467.0
S2_END_NEG_YAW = 1000.0     # gives r < 0 in the pipeline frame ("port" below)
S2_END_POS_YAW = 1967.0     # gives r > 0 ("starboard")

_RE_POSE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]([-+]\d+\.\d+),([-+]\d+\.\d+),([-+]\d+\.\d+)\s*$")
_RE_RC = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]\[(\d+)\]\s*S1:(\d+)\s*S2:(\d+)\s*(RC|WD)\s*$")
_RE_HDG = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]\[(\d+)\]\s*HDG:([-+]?\d+(?:\.\d+)?)\s*$")
_RE_LIDAR = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]\[\s*\d")
```

</details>

**`load` and `kinematics`**

Pose at 10 Hz and receiver samples at about 1 Hz; then a uniform 0.1 s grid with Savitzky–Golay
derivatives (a quadratic fitted over 11 samples): velocities, yaw rate, body-frame surge and sway,
course and drift, with the receiver channels held onto the grid.

<a id="feb_logs.load"></a>

#### `load()`

Parse `test_<k>.log`.

```python
load(k, data_dir=DATA_DIR) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `k` | `int` |  | number of the log |
| `data_dir` | `str` | `DATA_DIR` | folder of the logs |

**Returns** `Dict`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L58"><code>static_dynamic_obstacles/bluefin/feb2026/feb_logs.py</code></a>, lines 58–96 (39 lines)</summary>

```python
def load(k: int, data_dir: str = DATA_DIR) -> Dict:
    """Parse `test_<k>.log`. Times are seconds from the first pose line."""
    path = os.path.join(data_dir, f"test_{k}.log")
    pose, rc, wd, hdg = [], [], [], []
    n_lidar, other = 0, []
    with open(path, errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = _RE_POSE.match(line)
            if m:
                pose.append((_sec(m), float(m.group(6)), -float(m.group(5)), -float(m.group(7))))
                continue
            m = _RE_RC.match(line)
            if m:
                (rc if m.group(8) == "RC" else wd).append((_sec(m), int(m.group(6)), int(m.group(7))))
                continue
            m = _RE_HDG.match(line)
            if m:
                hdg.append((_sec(m), float(m.group(6))))
                continue
            if _RE_LIDAR.match(line):
                n_lidar += 1
                continue
            other.append(line[:80])
    pose = np.array(pose)
    t0 = pose[0, 0]
    rc = np.array(rc) if rc else np.zeros((0, 3))
    wd = np.array(wd) if wd else np.zeros((0, 3))
    hdg = np.array(hdg) if hdg else np.zeros((0, 2))
    return {
        "name": f"test_{k}", "path": path,
        "t": pose[:, 0] - t0, "x": pose[:, 1], "y": pose[:, 2],
        "yaw": np.rad2deg(np.unwrap(np.deg2rad(pose[:, 3]))),
        "trc": rc[:, 0] - t0, "s1": rc[:, 1].astype(float), "s2": rc[:, 2].astype(float),
        "n_wd": len(wd), "n_lidar": n_lidar, "n_other": len(other),
        "thdg": hdg[:, 0] - t0 if len(hdg) else hdg[:, 0], "hdg": hdg[:, 1] if len(hdg) else hdg[:, 0],
    }
```

</details>

<a id="feb_logs.kinematics"></a>

#### `kinematics()`

Uniform grid and Savitzky-Golay derivatives (quadratic, `win` samples).

```python
kinematics(d, dt=0.1, win=11) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `d` | `Dict` |  | one log, from `load()` |
| `dt` | `float` | `0.1` | time step [s] |
| `win` | `int` | `11` | samples in the smoothing window |

**Returns** `Dict`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L99"><code>static_dynamic_obstacles/bluefin/feb2026/feb_logs.py</code></a>, lines 99–120 (22 lines)</summary>

```python
def kinematics(d: Dict, dt: float = 0.1, win: int = 11) -> Dict:
    """Uniform grid and Savitzky-Golay derivatives (quadratic, `win` samples).

    Body-frame velocities follow `dynamics.py`: u forward, v to starboard,
    dx = u sin(psi) + v cos(psi), dy = u cos(psi) - v sin(psi).
    """
    tg = np.arange(0.0, d["t"][-1], dt)
    x = np.interp(tg, d["t"], d["x"])
    y = np.interp(tg, d["t"], d["y"])
    yaw = np.interp(tg, d["t"], d["yaw"])
    vx = savgol_filter(x, win, 2, deriv=1, delta=dt)
    vy = savgol_filter(y, win, 2, deriv=1, delta=dt)
    r = savgol_filter(yaw, win, 2, deriv=1, delta=dt)
    psi = np.deg2rad(savgol_filter(yaw, win, 2))
    u = vx * np.sin(psi) + vy * np.cos(psi)
    v = vx * np.cos(psi) - vy * np.sin(psi)
    course = np.rad2deg(np.arctan2(vx, vy))
    drift = (course - np.rad2deg(psi) + 180.0) % 360.0 - 180.0
    out = dict(t=tg, x=x, y=y, yaw=yaw, u=u, v=v, r=r, U=np.hypot(vx, vy), drift=drift)
    out["s1"] = zoh(d["trc"], d["s1"], tg)
    out["s2"] = zoh(d["trc"], d["s2"], tg)
    return out
```

</details>

**`zoh` and `rudder_cmd_from_s2`**

S2 to the transmitted `$CMD` percent, **assuming** the receiver's end points equal ±100 % of
`$CMD`. The logs cannot establish this; the vessel program's mapping from `$CMD` to pulse width
decides it.

<a id="feb_logs.zoh"></a>

#### `zoh()`

Zero-order hold of a sampled channel; NaN before its first sample.

```python
zoh(t_src, val, t) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `t_src` | `np.ndarray` | times of the samples [s] |
| `val` | `np.ndarray` | the samples |
| `t` | `np.ndarray` | times wanted [s] |

**Returns** `np.ndarray`

**Example**

```python
>>> zoh(np.array([0.0, 1.0]), np.array([5, 7]), np.array([-0.5, 0.2, 1.5]))
array([nan,  5.,  7.])
```

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/feb_logs.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L123), lines 123–130</sub>

```python
def zoh(t_src: np.ndarray, val: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Zero-order hold of a sampled channel; NaN before its first sample."""
    if len(t_src) == 0:
        return np.full_like(t, np.nan, dtype=float)
    idx = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, len(t_src) - 1)
    out = val[idx].astype(float)
    out[t < t_src[0]] = np.nan
    return out
```

<a id="feb_logs.rudder_cmd_from_s2"></a>

#### `rudder_cmd_from_s2()`

S2 to the transmitted `$CMD` rudder percent, assuming receiver end points = +/-100 %.

```python
rudder_cmd_from_s2(s2) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `s2` | receiver channel S2 |

**Returns** `np.ndarray`

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/feb_logs.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L133), lines 133–138</sub>

```python
def rudder_cmd_from_s2(s2) -> np.ndarray:
    """S2 to the transmitted `$CMD` rudder percent, assuming receiver end points = +/-100 %."""
    s2 = np.asarray(s2, dtype=float)
    neg = (S2_NEUTRAL - s2) / (S2_NEUTRAL - S2_END_NEG_YAW) * 100.0     # S2 < neutral -> +cmd
    pos = -(s2 - S2_NEUTRAL) / (S2_END_POS_YAW - S2_NEUTRAL) * 100.0    # S2 > neutral -> -cmd
    return np.clip(np.where(s2 <= S2_NEUTRAL, neg, pos), -100.0, 100.0)
```

<a id="feb_logs.ThrottleMap"></a>

#### `class ThrottleMap`

S1 to an equivalent rpm-unit, through the measured straight-line speed.

```python
class ThrottleMap(points, speed_per_rpm)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` |  | pairs (S1, speed [m/s]) |
| `speed_per_rpm` | `float` | steady speed per rpm-unit [m/s] |

**How it works**

S1 to an equivalent rpm unit through the measured straight-line speed and the identified surge
balance (0.0930 m/s per rpm unit); well below neutral, −24 (full reverse).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L141"><code>static_dynamic_obstacles/bluefin/feb2026/feb_logs.py</code></a>, lines 141–161 (21 lines)</summary>

```python
class ThrottleMap:
    """S1 to an equivalent rpm-unit, through the measured straight-line speed.

    `points` are (S1, settled straight speed) pairs from `feb_analysis.py` section 4; the speed is
    interpolated linearly and converted to rpm-units with the identified surge balance
    (steady speed = 0.0930 m/s per rpm-unit). Below neutral the result is negative: reverse.
    """

    def __init__(self, points, speed_per_rpm: float):
        pts = sorted(points)
        self.s1 = np.array([p[0] for p in pts], dtype=float)
        self.u = np.array([p[1] for p in pts], dtype=float)
        self.k = float(speed_per_rpm)

    def speed(self, s1) -> np.ndarray:
        return np.interp(np.asarray(s1, dtype=float), self.s1, self.u)

    def rpm(self, s1) -> np.ndarray:
        s1 = np.asarray(s1, dtype=float)
        fwd = self.speed(np.maximum(s1, S1_NEUTRAL)) / self.k
        return np.where(s1 < S1_NEUTRAL - 50.0, -24.0, fwd)
```

</details>

<a id="feb_logs.as_run"></a>

#### `as_run()`

A `build_dataset.Run` over [t_start, t_end], pose decimated to `rate` Hz (July rate).

```python
as_run(d, t_start, t_end, throttle, rate=2.0, name=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `d` | `Dict` |  | one log, from `load()` |
| `t_start` | `float` |  | start of the segment [s] |
| `t_end` | `float` |  | end of the segment [s] |
| `throttle` | `ThrottleMap` |  | the map from S1 to rpm-units |
| `rate` | `float` | `2.0` | pose samples per second |
| `name` | `Optional[str]` | `None` | name of the run; None makes one from the log and times |

**Returns** the segment (`Run`)

**How it works**

A segment as a July-style `Run` at 2 Hz, so the July replay machinery applies.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_logs.py#L164"><code>static_dynamic_obstacles/bluefin/feb2026/feb_logs.py</code></a>, lines 164–181 (18 lines)</summary>

```python
def as_run(d: Dict, t_start: float, t_end: float, throttle: ThrottleMap, rate: float = 2.0,
           name: Optional[str] = None):
    """A `build_dataset.Run` over [t_start, t_end], pose decimated to `rate` Hz (July rate).

    Commands: S2 through `rudder_cmd_from_s2`, S1 through `throttle`, both as the 1 Hz samples
    (the transmitter's position between samples is unknown).
    """
    from build_dataset import Run
    m = (d["t"] >= t_start) & (d["t"] <= t_end)
    t = d["t"][m]
    keep = np.r_[0, np.where(np.diff(np.floor((t - t[0]) * rate + 1e-6)) > 0)[0] + 1]
    t, x, y, yaw = t[keep], d["x"][m][keep], d["y"][m][keep], d["yaw"][m][keep]
    mc = (d["trc"] >= t_start - 1.5) & (d["trc"] <= t_end)
    tc = d["trc"][mc]
    return Run(name=name or f"{d['name']}[{t_start:.1f}-{t_end:.1f}]", session="2026-02",
               t=t - t[0], x=x, y=y, yaw=yaw, tc=tc - t[0],
               rudder_cmd=rudder_cmd_from_s2(d["s2"][mc]), rpm_cmd=throttle.rpm(d["s1"][mc]),
               meta={"path": d["path"], "t_abs_start": float(t_start)})
```

</details>

### 13.2 The analysis (`feb_analysis.py`)

Eight sections, written to `feb_analysis.txt`: inventory; which channel is which; throttle to
speed; settled full-rudder turns, measured and on v3 at the same speed; crash stops; yaw decay
after centring the rudder; coast-downs; and a windowed replay of the forward segments (the July V1
test on February data). The measurement functions:

<a id="feb_analysis.kasa"></a>

#### `kasa()`

Algebraic circle fit: radius and rms residual.

```python
kasa(x, y)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `x`, `y` | positions on the circle [m] |

**Returns** the radius and the RMS distance from the circle [m]

**How it works**

An algebraic least-squares circle fit through the track: the turning radius.

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py#L48), lines 48–53</sub>

```python
def kasa(x, y):
    """Algebraic circle fit: radius and rms residual."""
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    R = math.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)
    return R, float(np.sqrt(np.mean((np.hypot(x - c[0], y - c[1]) - R) ** 2)))
```

<a id="feb_analysis.measure_turns"></a>

#### `measure_turns()`

Segments with S2 held at an end point; first 2 s dropped.

```python
measure_turns(logs, kin, bias) -> List[Dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `logs` | the February logs by number, from `load()` |
| `kin` | their motion by number, from `kinematics()` |
| `bias` | drift angle measured on straight runs [deg], subtracted |

**Returns** `List[Dict]`

**How it works**

Segments with S2 held at an end point, the first 2 s dropped, at speed: mean speed, yaw rate,
radius (u/r and the circle fit for at least half a turn) and drift.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py#L151"><code>static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py</code></a>, lines 151–181 (31 lines)</summary>

```python
def measure_turns(logs, kin, bias) -> List[Dict]:
    """Segments with S2 held at an end point; first 2 s dropped."""
    turns = []
    for k in LOGS:
        d, g = logs[k], kin[k]
        s2 = d["s2"]
        i = 0
        while i < len(s2):
            side = -1 if s2[i] <= 1010 else (1 if s2[i] >= 1950 else 0)
            if side == 0:
                i += 1
                continue
            j = i
            while j + 1 < len(s2) and ((s2[j + 1] <= 1010) if side < 0 else (s2[j + 1] >= 1950)):
                j += 1
            a, b = d["trc"][i] + 2.0, d["trc"][j] + 0.5
            m = (g["t"] >= a) & (g["t"] <= b)
            rc = (d["trc"] >= d["trc"][i]) & (d["trc"] <= d["trc"][j])
            if m.sum() >= 40 and d["s1"][rc].mean() > 1540 and g["U"][m].mean() > 0.5:
                U, r = float(g["U"][m].mean()), float(g["r"][m].mean())
                dpsi = float(g["yaw"][m][-1] - g["yaw"][m][0])
                Rf = kasa(g["x"][m], g["y"][m]) if abs(dpsi) >= 180 else (float("nan"), float("nan"))
                m3 = (g["t"] >= d["trc"][i]) & (g["t"] <= d["trc"][i] + 3.0)
                turns.append(dict(k=k, side=side, a=a, b=b, s1=float(d["s1"][rc].mean()),
                                  r_peak=float(g["r"][m3][np.argmax(np.abs(g["r"][m3]))]),
                                  U_step=float(g["U"][m3][0]),
                                  s1_sd=float(d["s1"][rc].std()), U=U, r=r,
                                  R=U / math.radians(abs(r)), Rf=Rf[0], dpsi=dpsi,
                                  drift=float(np.mean(g["drift"][m])) - bias))
            i = j + 1
    return turns
```

</details>

<a id="feb_analysis.measure_stops"></a>

#### `measure_stops()`

Receiver sample S1 < 1300 after one >= 1490, at U > 0.6 m/s.

```python
measure_stops(logs, kin) -> List[Dict]
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `logs` | the February logs by number, from `load()` |
| `kin` | their motion by number, from `kinematics()` |

**Returns** `List[Dict]`

**How it works**

A receiver sample below 1300 µs after one at neutral or above, at more than 0.6 m/s. The reverse
force is taken only where reverse is certain:

$$F = m_{11}\,\frac{u_a - u_b}{t_b - t_a} - \overline{X_{uu}u^2}$$

then the time to stop, the head reach (distance along the initial heading) and the heading
change.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py#L184"><code>static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py</code></a>, lines 184–225 (42 lines)</summary>

```python
def measure_stops(logs, kin) -> List[Dict]:
    """Receiver sample S1 < 1300 after one >= 1490, at U > 0.6 m/s.

    The reverse command arrived somewhere between the two receiver samples. The reverse force is
    taken only where reverse is certain: from the first reverse sample to whichever comes first of
    u = 0.15 m/s and 1 s after the last consecutive reverse sample. Time to stop, head reach and
    heading change are counted from the mid-point of the uncertain second (half a second before
    the first reverse sample) to u = 0.15 m/s (heading change to 3 s after that).
    """
    stops = []
    for k in LOGS:
        d, g = logs[k], kin[k]
        for i in range(1, len(d["trc"])):
            if not (d["s1"][i] < 1300 and d["s1"][i - 1] >= 1490):
                continue
            ti = d["trc"][i]
            if np.interp(ti - 1.0, g["t"], g["U"]) < 0.6:
                continue
            j = i
            while j + 1 < len(d["trc"]) and d["s1"][j + 1] < 1450:
                j += 1
            t_last = d["trc"][j] + 1.0
            ia = np.searchsorted(g["t"], ti)
            ib = ia
            while ib < len(g["t"]) - 1 and g["u"][ib] > 0.15 and g["t"][ib] < t_last:
                ib += 1
            seg = slice(ia, ib + 1)
            dt_ = g["t"][ib] - g["t"][ia]
            F = dyn.M11 * (g["u"][ia] - g["u"][ib]) / max(dt_, 0.1) - float(np.mean(P["X_uu"] * g["u"][seg] ** 2))
            i0 = np.searchsorted(g["t"], ti - 0.5)
            i1 = ia
            while i1 < len(g["t"]) - 1 and g["u"][i1] > 0.15:
                i1 += 1
            h0 = math.radians(g["yaw"][i0])
            reach = (g["x"][i1] - g["x"][i0]) * math.sin(h0) + (g["y"][i1] - g["y"][i0]) * math.cos(h0)
            i2 = min(len(g["t"]) - 1, i0 + 50)
            stops.append(dict(k=k, t_sample=ti, s1=d["s1"][i], s1_min=float(d["s1"][i:j + 1].min()),
                              n_rev=j - i + 1, u0=float(g["u"][i0]), r0=float(g["r"][i0]),
                              helm_prev=float(-fl.rudder_cmd_from_s2(d["s2"][i - 1])),
                              F=F, F_window=dt_, t_stop=float(g["t"][i1] - g["t"][i0]), reach=float(reach),
                              dpsi=float(g["yaw"][i2] - g["yaw"][i0]), r_stop=float(g["r"][i1])))
    return stops
```

</details>

<a id="feb_analysis.model_stop"></a>

#### `model_stop()`

The same manoeuvre on the model: settled at the measured speed (in a full-helm turn if the measured stop began in one), then rudder centred and a reverse force F (after `onset` s).

```python
model_stop(stop, F, onset=0.0, params=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `stop` | `Dict` |  | the measured stop, one entry of `measure_stops()` |
| `F` | `float` |  | reverse force [N] |
| `onset` | `float` | `0.0` | delay before the force acts [s] |
| `params` |  | `None` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** time to stop [s], distance [m] and heading changes [deg]

**How it works**

The same stop on the model: settled at the measured speed (in a full-helm turn if the stop began
in one), then the rudder centred and a reverse force F.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py#L228"><code>static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py</code></a>, lines 228–250 (23 lines)</summary>

```python
def model_stop(stop: Dict, F: float, onset: float = 0.0, params=None):
    """The same manoeuvre on the model: settled at the measured speed (in a full-helm turn if the
    measured stop began in one), then rudder centred and a reverse force F (after `onset` s)."""
    if abs(stop["r0"]) > 8.0:
        helm = 100.0 if stop["r0"] > 0 else -100.0
        rpm, m, _ = matched_turn(stop["u0"], helm, params, eff=F / T24)
    else:
        rpm = stop["u0"] / U_PER_RPM
        m, _ = settled_turn(rpm, 0.0, params, eff=F / T24, seconds=60.0)
    rec = {"psi": 0.0, "prev": m.heading_deg}

    def stop(mm, t, tz):
        rec["psi"] += wrap180(mm.heading_deg - rec["prev"])
        rec["prev"] = mm.heading_deg
        if "dpsi5" not in rec and t >= 5.0 - 1e-9:
            rec["dpsi5"] = abs(rec["psi"])
        if tz is not None and "r_zero" not in rec:
            rec["r_zero"] = abs(math.degrees(mm.yaw_rate))
        return t >= 5.0 and tz is not None and abs(mm.yaw_rate) < math.radians(0.5) and abs(mm.v) < 0.02

    t, psi, reach, tz = run_until(m, -24.0, 0.0, 60.0, stop, onset=onset, rpm_before=0.0)
    return {"t_stop": tz, "reach": reach, "dpsi5": rec.get("dpsi5", abs(psi)), "dpsi60": abs(psi),
            "r_zero": rec.get("r_zero", float("nan"))}
```

</details>

<a id="feb_analysis.replay_pop"></a>

#### `replay_pop()`

`simulate.simulate_pop`, except that every run starts from its measured state (position, heading, surge and yaw rate at t = 0; sway zero).

```python
replay_pop(batch, theta, reset_every=None)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `batch` |  | the runs on a common time grid (`Batch`) |
| `theta` |  | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `reset_every` | `None` | return to the measured state after this time [s]; None never returns (free run) |

**Returns** headings [rad] and x and y [m], each (candidates, runs, times)

**How it works**

As `simulate_pop`, but each run starts from its measured state (the February segments start
under way; the July runs start from rest).

**Findings** (`REPORT_FEB2026.md` section 1): v3 turns too slowly at full helm, by 2.2 (port)
and 1.4 (starboard) in yaw rate at the same speed (radius 5.3 m against 2.4 and 3.9 m), if a full
receiver deflection equals ±100 % `$CMD`. The real vessel almost stops turning when it stops (0.6–2.9°/s left), where v3 keeps
about 10°/s at zero surge (no yaw damping without speed). Reverse thrust exists: 15–19 N at full
reverse, 0.26 of v3's forward T(24), the weak end of the safety layer's braking bracket. The pose
behaves as a point near the bow.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py#L307"><code>static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py</code></a>, lines 307–335 (29 lines)</summary>

```python
def replay_pop(batch, theta, reset_every=None):
    """`simulate.simulate_pop`, except that every run starts from its measured state (position,
    heading, surge and yaw rate at t = 0; sway zero). The July runs start from rest at the origin,
    which `simulate_pop` assumes; the February segments start under way."""
    from simulate import _tile_params
    theta = np.atleast_2d(theta)
    Pn, R, F, dt = theta.shape[0], batch.R, batch.F, batch.dt
    p = _tile_params(theta, R)
    shift = np.clip(np.round(np.maximum(theta[:, dyn.PARAM_NAMES.index("rud_delay")], 0.0) / dt),
                    0, F - 1).astype(int)
    cols = np.clip(np.arange(F)[None, :] - shift[:, None], 0, F - 1)
    cmd = np.take_along_axis(np.repeat(batch.cmd[None], Pn, axis=0),
                             np.repeat(cols[:, None, :], R, axis=1), axis=2)
    delta_cmd = dyn.cmd_percent_to_angle(cmd).reshape(Pn * R, F)
    rpm = np.tile(batch.rpm, (Pn, 1))
    mpsi, mx, my = np.tile(batch.mpsi_f, (Pn, 1)), np.tile(batch.mx_f, (Pn, 1)), np.tile(batch.my_f, (Pn, 1))
    mr, mu = np.tile(batch.mr_f, (Pn, 1)), np.tile(batch.mu_f, (Pn, 1))
    s = np.zeros((7, Pn * R))
    s[0], s[2], s[3], s[5], s[6] = mu[:, 0], mr[:, 0], mpsi[:, 0], mx[:, 0], my[:, 0]
    s[4] = delta_cmd[:, 0]
    stride = int(round(reset_every / dt)) if reset_every else 0
    psi_h, x_h, y_h = np.empty((Pn * R, F)), np.empty((Pn * R, F)), np.empty((Pn * R, F))
    psi_h[:, 0], x_h[:, 0], y_h[:, 0] = s[3], s[5], s[6]
    for k in range(1, F):
        s = dyn.rk4_step(s, rpm[:, k - 1], delta_cmd[:, k - 1], p, dt)
        if stride and k % stride == 0:
            s[0], s[2], s[3], s[5], s[6] = mu[:, k], mr[:, k], mpsi[:, k], mx[:, k], my[:, k]
        psi_h[:, k], x_h[:, k], y_h[:, k] = s[3], s[5], s[6]
    return psi_h.reshape(Pn, R, F), x_h.reshape(Pn, R, F), y_h.reshape(Pn, R, F)
```

</details>

### 13.3 The analysis refit v3f (`refit_feb.py`) and the July full commands

An **analysis model**, not a training plant: only the turn-regime parameters are free
(`X_vv`, `X_rr`, `X_delta`, `Y_v`, `Y_vv`, `k_R`, `k_race`, `N_r`, `N_uv`); thrust, surge drag
and the actuator stay at v3. `N_rr` is **tied** to `Y_vv` by strip theory,
$N_{rr} = Y_{vv}L^3/32$, the yaw moment of the same cross-flow drag, which gives a yaw damping
that does not vanish with speed. `W_FEB` makes the two data sets weigh the same at the v3
solution.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L55"><code>static_dynamic_obstacles/bluefin/feb2026/refit_feb.py</code></a>, lines 55–72 (18 lines)</summary>

```python
OUT = os.path.join(HERE, "out")
FREE = ("X_vv", "X_rr", "X_delta", "Y_v", "Y_vv", "k_R", "k_race", "N_r", "N_uv")
V3 = dict(fa.P)
NRR_TIE = dyn.L ** 3 / 32.0
# The two data sets weigh the same at the v3 solution: July objective 1.09, February mean of the
# 3 s and 10 s terms 2.85 (computed before the fit), hence 1.09 / 2.85.
W_FEB = 0.38
W_STRUCT = 10.0

BOUNDS = {}
for k in dyn.PARAM_NAMES:
    if k in FREE:
        BOUNDS[k] = (-250.0, 250.0) if k == "N_uv" else V3_BOUNDS[k]
    else:
        BOUNDS[k] = (V3[k], V3[k])
LO = np.array([BOUNDS[k][0] for k in dyn.PARAM_NAMES])
HI = np.array([BOUNDS[k][1] for k in dyn.PARAM_NAMES])
I_NRR, I_YVV = dyn.PARAM_NAMES.index("N_rr"), dyn.PARAM_NAMES.index("Y_vv")
```

</details>

**`tie`, `datasets`, `feb_objective`, `structural`, `make_objective` and `cmd_fit`**

The objective: v3's pooled July objective without its steady-turn bands (the February turns
replace them), plus the February 3 s and 10 s windowed errors, plus the two structural priors
(one turn sign, turn rate growing with helm) as a constraint. Two starts (v3 and random), each
evolution then polish.

**Outcome:** v3f predicts the July holdout better than v3 from 2 s to 10 s (6.48° against 7.90°
at 3 s) but worse at 1 s and in free run, and worse than v4b from 2 s. It is a sensitivity
bracket for the sim-to-field comparison, loaded only through `ship.ShipModel(params=...)`.

<a id="refit_feb.tie"></a>

#### `tie()`

Set the yaw damping `N_rr` as a fixed multiple of the sway damping `Y_vv`.

```python
tie(theta)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `theta` | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |

**Returns** the parameter vectors with the tie applied

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/refit_feb.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L75), lines 75–78</sub>

```python
def tie(theta):
    theta = np.array(theta, dtype=float, ndmin=2)
    theta[:, I_NRR] = theta[:, I_YVV] * NRR_TIE
    return theta
```

<a id="refit_feb.datasets"></a>

#### `datasets()`

The July runs and the February segments.

**Returns** July training runs, July test runs, February segments, and the cuts

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/refit_feb.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L81), lines 81–87</sub>

```python
def datasets():
    from refit_v4 import datasets as july
    train_raw, train, test_raw, _, trims = july()
    logs, kin = fa.load_all()
    _, _, _, throttle, _ = fa.throttle_points(logs, kin)
    feb = [fl.as_run(logs[k], a, b, throttle) for k, a, b in fa.REPLAY_SEGMENTS]
    return train, test_raw, feb, trims
```

<a id="refit_feb.feb_objective"></a>

#### `feb_objective()`

Prediction error on the February segments.

```python
feb_objective(batch, theta, H)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `batch` | the runs on a common time grid (`Batch`) |
| `theta` | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |
| `H` | prediction window [s] |

**Returns** one value per candidate

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L90"><code>static_dynamic_obstacles/bluefin/feb2026/refit_feb.py</code></a>, lines 90–103 (14 lines)</summary>

```python
def feb_objective(batch, theta, H):
    psi, x, y = fa.replay_pop(batch, theta, H)
    stride = int(round(H / batch.dt))
    j = np.zeros(theta.shape[0])
    for i in range(batch.R):
        ii = batch.idx[i]
        ii = ii[(ii % stride) != 0]
        k = np.searchsorted(batch.idx[i], ii)
        dp = np.rad2deg(psi[:, i, ii] - batch.meas_psi[i][k][None, :])
        dx = x[:, i, ii] - batch.meas_x[i][k][None, :]
        dy = y[:, i, ii] - batch.meas_y[i][k][None, :]
        j += np.sqrt(np.mean(dp ** 2, axis=1)) / 10.0 + np.sqrt(np.mean(dx ** 2 + dy ** 2, axis=1))
    j[~np.isfinite(j)] = 1e6
    return j / batch.R
```

</details>

<a id="refit_feb.structural"></a>

#### `structural()`

Penalty for a turn that reverses or weakens as the rudder increases.

```python
structural(theta)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `theta` | parameter vectors in the order of `PARAM_NAMES`, one candidate per row |

**Returns** one value per candidate, 0 when the behaviour is sound

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/refit_feb.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L106), lines 106–112</sub>

```python
def structural(theta):
    u, r = steady_turn(theta)
    ar = np.abs(r)
    pen = np.sum(np.maximum(0.0, -np.sign(r[:, 1:]) * np.sign(r[:, -1:])) * ar[:, 1:], axis=1) / 5.0
    pen += np.sum(np.maximum(0.0, ar[:, :-1] - ar[:, 1:]), axis=1) / 10.0
    pen[~np.isfinite(pen)] = 1e3
    return pen
```

<a id="refit_feb.make_objective"></a>

#### `make_objective()`

The objective of the joint fit, as one function.

```python
make_objective(b_tr, b_feb)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `b_tr` | the July training runs (`Batch`) |
| `b_feb` | the February segments (`Batch`) |

**Returns** the function to minimise

<sub>Source: [`static_dynamic_obstacles/bluefin/feb2026/refit_feb.py`](../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L115), lines 115–123</sub>

```python
def make_objective(b_tr, b_feb):
    def fun(theta):
        theta = tie(theta)
        j = objective_multi(b_tr, theta, w_pos=1.0, w_prior=0.0)
        j = j + W_FEB * 0.5 * (feb_objective(b_feb, theta, 3.0) + feb_objective(b_feb, theta, 10.0))
        j = j + W_STRUCT * structural(theta)
        j[~np.isfinite(j)] = 1e6
        return j
    return fun
```

<a id="refit_feb.cmd_fit"></a>

#### `cmd_fit()`

Fit to the July and February data together.

```python
cmd_fit(iters=60, popsize=32)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `iters` | `60` | number of generations |
| `popsize` | `32` | number of candidates tried at once |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/refit_feb.py#L126"><code>static_dynamic_obstacles/bluefin/feb2026/refit_feb.py</code></a>, lines 126–149 (24 lines)</summary>

```python
def cmd_fit(iters=60, popsize=32):
    os.makedirs(OUT, exist_ok=True)
    train, test, feb, trims = datasets()
    b_tr, b_feb = make_batch(train), make_batch(feb)
    fun = make_objective(b_tr, b_feb)
    x_v3 = dyn.as_vector(V3)
    t0 = time.time()
    j_v3 = float(fun(x_v3[None, :])[0])
    print(f"J(v3, N_rr tied) = {j_v3:.5f}   one evaluation {time.time() - t0:.1f} s")
    best_x, best_f = None, np.inf
    for k, x0 in enumerate((x_v3, None)):
        x, f = differential_evolution(fun, LO, HI, popsize=popsize, iters=iters, seed=100 + k, x0=x0, verbose=True)
        x, f = polish(fun, x, LO, HI, rounds=5, popsize=popsize, seed=200 + k, verbose=True)
        print(f"start {k} ({'v3' if x0 is not None else 'random'}): J = {f:.5f}")
        if f < best_f:
            best_x, best_f = x, f
    best_x = tie(best_x)[0]
    json.dump({"params": dyn.as_dict(best_x), "J": best_f, "J_v3": j_v3,
               "free": list(FREE), "N_rr_tie": f"Y_vv * L^3/32 = Y_vv * {NRR_TIE:.4f}",
               "bounds": {k: list(v) for k, v in BOUNDS.items()}, "trims": trims,
               "feb_segments": [list(s) for s in fa.REPLAY_SEGMENTS],
               "elapsed_s": time.time() - t0},
              open(os.path.join(OUT, "candidate.json"), "w"), indent=2)
    print(f"wrote {os.path.join(OUT, 'candidate.json')}  ({time.time() - t0:.0f} s)")
```

</details>

<a id="july_full_command.main"></a>

#### `main()`

Measure the yaw rate the vessel reached under full rudder commands in the July logs.

**How it works**

The comparison point for the February turns: the yaw rate July reached while the transmitted
rudder was held near ±100 %. If a full receiver deflection and a ±100 % `$CMD` moved the rudder
equally, these should be of the February size, allowing for the July holds being short.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/feb2026/july_full_command.py#L28"><code>static_dynamic_obstacles/bluefin/feb2026/july_full_command.py</code></a>, lines 28–66 (39 lines)</summary>

```python
def main():
    runs = [r for r in load_all(DATA_DIR) if classify(r) == "moving"]
    print(f"{len(runs)} moving July runs (2026-07-02 and 2026-07-03)")
    allr, allc, allu, holds = [], [], [], []
    for run in runs:
        r = np.rad2deg(_smooth_derivative(run.t, np.deg2rad(run.yaw)))
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(run.x), np.diff(run.y)))])
        u = _smooth_derivative(run.t, s)
        allr.append(r); allc.append(run.rudder_at(run.t)); allu.append(u)
        big = np.abs(run.rudder_cmd) >= 95
        i = 0
        while i < len(big):
            if not big[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(big) and big[j + 1] and np.sign(run.rudder_cmd[j + 1]) == np.sign(run.rudder_cmd[i]):
                j += 1
            dur = run.tc[j] - run.tc[i] + 0.5
            if dur >= 1.5:
                # response window: from the hold's start plus the effective delay to 1.5 s after it ends
                m = (run.t >= run.tc[i] + 0.73) & (run.t <= run.tc[j] + 1.5)
                if m.any():
                    expect = -np.sign(run.rudder_cmd[i])          # +$CMD gives r < 0
                    k = np.argmax(expect * r[m])
                    holds.append((run.name, run.tc[i], dur, int(np.sign(run.rudder_cmd[i])), r[m][k], float(u[m].mean())))
            i = j + 1
    allr, allc, allu = np.concatenate(allr), np.concatenate(allc), np.concatenate(allu)
    print("pooled |r| (deg/s) p50 / p90 / p99: %.1f / %.1f / %.1f" % tuple(np.percentile(np.abs(allr), [50, 90, 99])))
    print(f"share of pose samples with |$CMD| >= 95 %: {np.mean(np.abs(allc) >= 95):.2f}")
    print(f"\nholds of |$CMD| >= 95 % for >= 1.5 s: {len(holds)}; largest yaw rate in the commanded direction "
          f"from 0.73 s after the hold began to 1.5 s after it ended")
    print("run                        t (s)  hold (s)  sign  peak r (deg/s)  mean U (m/s)")
    for h in sorted(holds, key=lambda z: -z[5]):
        print("  %-26s %5.1f  %6.1f   %+d    %+8.1f       %.2f" % h)
    fast = [h for h in holds if h[5] >= 0.9]
    if fast:
        pk = np.array([abs(h[4]) for h in fast])
        print(f"\nholds at mean U >= 0.9 m/s: {len(fast)}; peak |r| {pk.min():.1f} .. {pk.max():.1f} deg/s (median {np.median(pk):.1f})")
```

</details>

---

## 14. Derived numbers and figures (`explain/explain_numbers.py`, `figures.py`)

<a id="explain_numbers.forces"></a>

### `forces()`

Force and moment components at state s (7, 1), as in dynamics.derivatives.

```python
forces(s, rpm, p=PA)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `s` |  | state u, v, r, psi, rudder angle, x, y, one column per vessel |
| `rpm` |  | propeller command [rpm-units] |
| `p` | `PA` | model parameters by name (`PARAM_NAMES`); None takes the identified ones |

**Returns** every force [N] and moment [N m] by name

**How it works**

Every force and moment component at a state, exactly as `derivatives` computes them, so the
steady-turn force balance can be printed term by term.

`explain_numbers.py` (output in `explain_numbers.txt`) derives the numbers `MODEL_EXPLAINED.md`
quotes from the frozen model: the mass matrix and Coriolis coefficients, the rudder geometry and
lever arm, the equivalent nondimensional (MMG) derivatives, steady speeds, the force balance in a
full-helm turn with its drift angle at midship and at the bow, a first-order Nomoto fit of the yaw
response at cruise, the yaw decay with the rudder centred, and the bootstrap spread of the
randomisation. It sits in a subfolder so that it does not change the bridge's stopping-table
fingerprint.

`figures.py` draws the report's five figures: free-run trajectories, heading against time, error
against horizon, the turn-rate distributions and the bootstrap spread (`fig1` … `fig5`).

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/bluefin/explain/explain_numbers.py#L42"><code>static_dynamic_obstacles/bluefin/explain/explain_numbers.py</code></a>, lines 42–67 (26 lines)</summary>

```python
def forces(s, rpm, p=PA):
    """Force and moment components at state s (7, 1), as in dynamics.derivatives."""
    u, v, r, psi, delta, x, y = s[:, 0]
    ue = max(u, 0.0)
    f_n = float(dyn.rudder_normal_force(np.array([u]), np.array([v]), np.array([r]),
                                        np.array([delta]), np.array([rpm]), p)[0])
    cd = math.cos(delta)
    out = {
        "f_n": f_n,
        "X_prop": float(dyn.thrust(np.array([rpm]), np.array([u]), p)[0]),
        "X_uu": -P["X_uu"] * ue * abs(ue),
        "X_vv": -P["X_vv"] * v * v,
        "X_rr": -P["X_rr"] * (L * r) ** 2,
        "X_rud": -P["X_delta"] * abs(f_n) * abs(math.sin(delta)),
        "X_cor": dyn.M22 * v * r,
        "Y_v": -P["Y_v"] * ue * v,
        "Y_vv": -P["Y_vv"] * v * abs(v),
        "Y_rud": -(1.0 + dyn.A_H) * P["k_R"] * f_n * cd,
        "Y_cor": -dyn.M11 * ue * r,
        "N_r": -P["N_r"] * ue * r,
        "N_rr": -P["N_rr"] * r * abs(r),
        "N_uv": -P["N_uv"] * ue * v,
        "N_munk": (dyn.M11 - dyn.M22) * ue * v,
        "N_rud": -dyn.RUD_ARM * P["k_R"] * f_n * cd,
    }
    return out
```

</details>

---

## 15. Known limits

From `MODEL_EXPLAINED.md` section 10, `REPORT.md` section 11 and `REPORT_FEB2026.md`:

| Limit | Consequence | What settles it |
| --- | --- | --- |
| Sustained turns from priors | the full-helm turn (about 5.3 m, 10°/s at rpm 12) is assumed; February measured 2.4 and 3.9 m | turning circles (S1-D) |
| Square-law thrust | speeds at rpm other than 12 are extrapolated; February's full throttle reached 1.56 m/s against v3's 2.23 | an rpm sweep (S1-C) |
| Reverse braking assumed in `src/ship.py` | the emergency stop's distance | crash stops (S1-C2) |
| No yaw damping at zero surge | the model keeps spinning after a stop from a turn | crash stops from turns |
| Lumped actuator | delay, lag and rate limit trade off; `rud_delay` 0.73 s is an effective delay | servo steps with an independent rudder angle (S1-B) |
| Pose reference point | if the pose belongs to the LiDAR, 0.86 m forward, the identified sway is that of a point near the bow | the pose reference point |
| One day's bootstrap | the randomisation is narrower than the true uncertainty | a second day's data |
| Not robust to data selection | refit v4 moved yaw and actuator parameters beyond their intervals | calibration data that separates them |

`CALIBRATION_FIT_INPUTS.md` records what the calibration-session fit must read: the November log
formats (pose layout, the vessel's IMU and servo lines) differ from July's `#ACTION` records.

---

## 16. Glossary

| Term | Meaning |
| --- | --- |
| 3-DOF | three degrees of freedom: surge, sway, yaw; heave, roll and pitch are ignored |
| surge, sway, yaw rate | forward speed, sideways speed (positive to starboard), rate of turn |
| MMG | the Japanese "Manoeuvring Modelling Group" model structure: hull, propeller and rudder forces added separately |
| added mass | the water a hull must accelerate with it, which adds to its effective mass |
| Coriolis terms, Munk moment | forces that appear because the equations are written in the turning body frame; the Munk moment turns a hull moving at a drift angle further across the flow |
| drift angle | course over ground minus heading |
| transport delay | a pure time shift between command and response |
| first-order lag | a response that closes a fixed fraction of the gap to the command per unit time (time constant τ) |
| RK4 | classical fourth-order Runge–Kutta integration |
| free run, windowed replay | open-loop simulation of a whole run; simulation reset to the measurement every H seconds |
| holdout | data kept out of the fit and used only to check it (here the whole 2026-07-03 session) |
| differential evolution | a population-based global optimiser that builds trial vectors from differences of members |
| run-level bootstrap | refitting on runs resampled with replacement; the spread of the refits estimates the parameter uncertainty |
| priors | expected behaviour imposed where the data says nothing (here, steady turns) |
| KS distance | Kolmogorov–Smirnov: the largest gap between two cumulative distributions |
| Wilcoxon signed-rank test | a paired test on the ranks of the differences |
| domain randomisation | training on vessels drawn from the identified uncertainty, so the policy does not over-fit one estimate |
| v2, v3, v4, v4b, v3f | the Paper 2 model; the identified training plant; the two refits not adopted; the February analysis candidate |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/bluefin/build_dataset.py`**

| Name | Purpose |
| --- | --- |
| [`class Run`](#build_dataset.Run) | One continuous field run. |
| [`_ts_to_seconds()`](#build_dataset._ts_to_seconds) | Time stamp to seconds of the day. |
| [`_parse_kv()`](#build_dataset._parse_kv) | A `#CONFIG` or `#ACTION` line as a dictionary. |
| [`load_segments()`](#build_dataset.load_segments) | Cut one log into continuous runs. |
| [`load_all()`](#build_dataset.load_all) | Every run of the chosen sessions. |
| [`classify()`](#build_dataset.classify) | Label a run 'moving' or 'static'. |

**`static_dynamic_obstacles/bluefin/dynamics.py`**

| Name | Purpose |
| --- | --- |
| [`as_vector()`](#dynamics.as_vector) | Parameters as a vector, in the order of `PARAM_NAMES`. |
| [`as_dict()`](#dynamics.as_dict) | A parameter vector as a dictionary by name. |
| [`rudder_normal_force()`](#dynamics.rudder_normal_force) | Rudder normal force (N), positive for positive angle of attack. |
| [`thrust()`](#dynamics.thrust) | Propeller thrust (N). |
| [`derivatives()`](#dynamics.derivatives) | Rate of change of the vessel's state: the equations of motion. |
| [`advance_rudder()`](#dynamics.advance_rudder) | Exact first-order approach to the command, clamped by the rate limit. |
| [`rk4_step()`](#dynamics.rk4_step) | Advance the vessel by one time step. |
| [`cmd_percent_to_angle()`](#dynamics.cmd_percent_to_angle) | Map a *transmitted* `$CMD` rudder percent to commanded rudder angle (rad). |

**`static_dynamic_obstacles/bluefin/simulate.py`**

| Name | Purpose |
| --- | --- |
| [`class Batch`](#simulate.Batch) | Pre-gridded runs, ready for repeated simulation. |
| [`_smooth_derivative()`](#simulate._smooth_derivative) | Derivative of z(t) from a local quadratic fit over +/- `half` samples. |
| [`make_batch()`](#simulate.make_batch) | Put the runs on one common time grid. |
| [`_tile_params()`](#simulate._tile_params) | theta: (P, n_params) -> dict of (P*R,) arrays, run index fastest. |
| [`simulate_pop()`](#simulate.simulate_pop) | Simulate P candidate parameter vectors over all runs. |
| [`simulate()`](#simulate.simulate) | Single-candidate convenience wrapper, sampled at pose times. |
| [`residuals()`](#simulate.residuals) | Heading and position errors against the measurement. |
| [`rms()`](#simulate.rms) | Root mean square over several arrays. |
| [`objective_pop()`](#simulate.objective_pop) | Prediction error for each candidate; `window=None` means free run. |
| [`turn_rate_stats()`](#simulate.turn_rate_stats) | Pooled p90 of |yaw rate| (deg/s) per candidate, sampled as the log is. |
| [`measured_turn_rate_p90()`](#simulate.measured_turn_rate_p90) | The same percentile of the measured yaw rate [deg/s]. |
| [`drift_iqr()`](#simulate.drift_iqr) | Pooled interquartile range of the drift angle (course minus heading). |
| [`measured_drift_iqr()`](#simulate.measured_drift_iqr) | The same range of the measured drift angle [deg]. |
| [`steady_turn()`](#simulate.steady_turn) | Steady-state surge speed and yaw rate for each candidate at each helm. |
| [`prior_penalty()`](#simulate.prior_penalty) | Penalty for unphysical steady-turn behaviour. |
| [`objective_multi()`](#simulate.objective_multi) | Prediction error pooled over horizons, plus a turn-rate distribution term. |
| [`objective()`](#simulate.objective) | The windowed prediction error of one parameter set. |
| [`report()`](#simulate.report) | Heading and position errors of one parameter set, per run and pooled. |

**`static_dynamic_obstacles/bluefin/fit_model.py`**

| Name | Purpose |
| --- | --- |
| [`differential_evolution()`](#fit_model.differential_evolution) | Vectorised DE/rand/1/bin. |
| [`polish()`](#fit_model.polish) | Shrinking-bounds random search around the incumbent. |
| [`fit()`](#fit_model.fit) | Fit the model to the runs with the windowed objective. |
| [`main()`](#fit_model.main) | Fit the model once to the first day of logs. |

**`static_dynamic_obstacles/bluefin/fit_final.py`**

| Name | Purpose |
| --- | --- |
| [`fit_once()`](#fit_final.fit_once) | One fit: differential evolution, then `polish()`. |
| [`multistart()`](#fit_final.multistart) | The best of several fits from different starting points. |
| [`bootstrap()`](#fit_final.bootstrap) | Refit on resampled runs. |
| [`load_best()`](#fit_final.load_best) | Best solution found so far across chunked runs. |
| [`save_best()`](#fit_final.save_best) | Keep a vector as the best so far. |
| [`cmd_start()`](#fit_final.cmd_start) | One optimiser start. |
| [`cmd_boot()`](#fit_final.cmd_boot) | Bootstrap resamples [n0, n1). |
| [`main()`](#fit_final.main) | Collect the fits and the bootstrap into the final parameters. |

**`static_dynamic_obstacles/bluefin/baseline_v2.py`**

| Name | Purpose |
| --- | --- |
| [`simulate_v2()`](#baseline_v2.simulate_v2) | Replay the runs through the previous model. |
| [`report_v2()`](#baseline_v2.report_v2) | The errors of the previous model, as in `report()`. |

**`static_dynamic_obstacles/bluefin/validate.py`**

| Name | Purpose |
| --- | --- |
| [`naive_heading()`](#validate.naive_heading) | Predicted heading (deg) under a naive rule with the same window resets. |
| [`naive_rms()`](#validate.naive_rms) | RMS heading error of a naive rule [deg]. |
| [`model_errors()`](#validate.model_errors) | Errors of the previous model and of this one, at one window. |
| [`v1_horizon_table()`](#validate.v1_horizon_table) | V1: errors against the length of the prediction. |
| [`v3_paired()`](#validate.v3_paired) | Per-run paired comparison and a signed-rank test. |
| [`v4_turn_rates()`](#validate.v4_turn_rates) | V4: distribution of the yaw rate, measured and simulated. |
| [`v5_path()`](#validate.v5_path) | V5: length of the path travelled, measured and simulated. |
| [`v6_drift()`](#validate.v6_drift) | Drift angle = course over ground minus heading, where speed is adequate. |
| [`main()`](#validate.main) | Run the validation tests, with the second day of logs held out. |

**`static_dynamic_obstacles/bluefin/make_model.py`**

| Name | Purpose |
| --- | --- |
| [`fmt()`](#make_model.fmt) | Write a dictionary as Python source. |
| [`main()`](#make_model.main) | Write `ship_model_v3.py` from the final parameters. |

**`static_dynamic_obstacles/bluefin/ship_model_v3.py`**

| Name | Purpose |
| --- | --- |
| [`sample_params()`](#ship_model_v3.sample_params) | Draw a parameter set for domain randomisation. |
| [`class ShipModel`](#ship_model_v3.ShipModel) | 3-DOF manoeuvring model with an explicit actuator path. |

**`static_dynamic_obstacles/bluefin/vessel_sim.py`**

| Name | Purpose |
| --- | --- |
| [`class VesselState`](#vessel_sim.VesselState) | The vessel's state after a control step. |
| [`class VesselSim`](#vessel_sim.VesselSim) | Vessel plant at the deployment control rate. |
| [`turning_circle()`](#vessel_sim.turning_circle) | Hold helm and report the settled turn. |

**`static_dynamic_obstacles/bluefin/acceptance.py`**

| Name | Purpose |
| --- | --- |
| [`check()`](#acceptance.check) | Print and record the result of one test. |
| [`a1_bounded()`](#acceptance.a1_bounded) | States stay finite and inside physical limits over the action envelope. |
| [`a2_steady_turn()`](#acceptance.a2_steady_turn) | Turn rate grows with helm, keeps one sign, and the circle is plausible. |
| [`a3_timestep()`](#acceptance.a3_timestep) | Trajectory must not depend materially on the integration substep. |
| [`a4_determinism()`](#acceptance.a4_determinism) | Two identical runs must give identical results. |
| [`a5_randomisation()`](#acceptance.a5_randomisation) | Every domain-randomisation draw must itself be a usable simulator. |
| [`a6_field_regression()`](#acceptance.a6_field_regression) | Guard against edits that quietly undo the identification. |
| [`a7_actuator_parity()`](#acceptance.a7_actuator_parity) | The bridge's command rate limit must be reproduced in training. |
| [`main()`](#acceptance.main) | Run the seven acceptance tests. |

**`static_dynamic_obstacles/bluefin/refit_v4/refit_v4.py`**

| Name | Purpose |
| --- | --- |
| [`against_heading_start()`](#refit_v4.against_heading_start) | Pose index where sustained motion against the heading begins, or -1. |
| [`trim()`](#refit_v4.trim) | Cut a run where the vessel starts to move against its heading. |
| [`datasets()`](#refit_v4.datasets) | The July runs, split into training and test, before and after `trim()`. |
| [`fit_once()`](#refit_v4.fit_once) | One fit: differential evolution, then `polish()`. |
| [`cmd_dry()`](#refit_v4.cmd_dry) | Report the cuts and time one evaluation of the objective. |
| [`cmd_fit()`](#refit_v4.cmd_fit) | Fit from three starts and save the best. |
| [`naive_rms()`](#refit_v4.naive_rms) | RMS heading error of a naive rule [deg]. |
| [`metrics()`](#refit_v4.metrics) | All error measures of one parameter set over the runs. |
| [`sample_from()`](#refit_v4.sample_from) | `ship_model_v3.sample_params`, over an arbitrary bootstrap. |
| [`cmd_report()`](#refit_v4.cmd_report) | Compare the refit with the present model on the test runs. |

**`static_dynamic_obstacles/bluefin/feb2026/feb_logs.py`**

| Name | Purpose |
| --- | --- |
| [`load()`](#feb_logs.load) | Parse `test_<k>.log`. |
| [`kinematics()`](#feb_logs.kinematics) | Uniform grid and Savitzky-Golay derivatives (quadratic, `win` samples). |
| [`zoh()`](#feb_logs.zoh) | Zero-order hold of a sampled channel; NaN before its first sample. |
| [`rudder_cmd_from_s2()`](#feb_logs.rudder_cmd_from_s2) | S2 to the transmitted `$CMD` rudder percent, assuming receiver end points = +/-100 %. |
| [`class ThrottleMap`](#feb_logs.ThrottleMap) | S1 to an equivalent rpm-unit, through the measured straight-line speed. |
| [`as_run()`](#feb_logs.as_run) | A `build_dataset.Run` over [t_start, t_end], pose decimated to `rate` Hz (July rate). |

**`static_dynamic_obstacles/bluefin/feb2026/feb_analysis.py`**

| Name | Purpose |
| --- | --- |
| [`kasa()`](#feb_analysis.kasa) | Algebraic circle fit: radius and rms residual. |
| [`measure_turns()`](#feb_analysis.measure_turns) | Segments with S2 held at an end point; first 2 s dropped. |
| [`measure_stops()`](#feb_analysis.measure_stops) | Receiver sample S1 < 1300 after one >= 1490, at U > 0.6 m/s. |
| [`model_stop()`](#feb_analysis.model_stop) | The same manoeuvre on the model: settled at the measured speed (in a full-helm turn if the measured stop began in one), then rudder centred and a reverse force F (after `onset` s). |
| [`replay_pop()`](#feb_analysis.replay_pop) | `simulate.simulate_pop`, except that every run starts from its measured state (position, heading, surge and yaw rate at t = 0; sway zero). |

**`static_dynamic_obstacles/bluefin/feb2026/refit_feb.py`**

| Name | Purpose |
| --- | --- |
| [`tie()`](#refit_feb.tie) | Set the yaw damping `N_rr` as a fixed multiple of the sway damping `Y_vv`. |
| [`datasets()`](#refit_feb.datasets) | The July runs and the February segments. |
| [`feb_objective()`](#refit_feb.feb_objective) | Prediction error on the February segments. |
| [`structural()`](#refit_feb.structural) | Penalty for a turn that reverses or weakens as the rudder increases. |
| [`make_objective()`](#refit_feb.make_objective) | The objective of the joint fit, as one function. |
| [`cmd_fit()`](#refit_feb.cmd_fit) | Fit to the July and February data together. |

**`static_dynamic_obstacles/bluefin/feb2026/july_full_command.py`**

| Name | Purpose |
| --- | --- |
| [`main()`](#july_full_command.main) | Measure the yaw rate the vessel reached under full rudder commands in the July logs. |

**`static_dynamic_obstacles/bluefin/explain/explain_numbers.py`**

| Name | Purpose |
| --- | --- |
| [`forces()`](#explain_numbers.forces) | Force and moment components at state s (7, 1), as in dynamics.derivatives. |
