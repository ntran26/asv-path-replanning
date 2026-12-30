<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_evaluation.md and the source code; edit the template or templates/descriptions, not this file. -->
# RL policy: evaluation

Code reference for how a trained policy is tested in simulation: the test set, the episode runner and
its metrics, the published field layouts, the field test suite run on the water, and the tools for
watching a policy. Paths are under `asv-lidar/static_dynamic_obstacles/`.

| File | Role |
| --- | --- |
| `tools/tiers/test_set.py` | the evaluation of a policy on test set v4 |
| `tools/tiers/test_set_builder.py` | how the 1,000 episodes of the test set were built |
| `tools/tiers/common.py` | the policies that can be run, one evaluation episode, and the process pool |
| `tools/tiers/episode_record.py` | the metrics recorded in an episode |
| `src/metrics.py` | exact clearance geometry, and the summary statistics of the Paper 2 comparison |
| `src/paper2_set.py` | the three published field layouts L1–L3 and the field rules for a sailable target |
| `src/field_test_cases.py` | the field test suite: 15 named cases, easy_1 … hard_5 |
| `tools/tiers/field_suite.py` | the search that produced the field test suite's cases |
| `src/setups.py` | loads a test-set episode or a field case by name, in one format |
| `src/test_asv.py` | watches a policy on any set, optionally recorded as MP4 |
| `src/trained_runs.py` | finds a trained policy, its learner and its formulation |
| `src/episode_viewer.py` | the window, its keys and the video of `test_asv.py` |
| `src/reference_controller.py` | a predictive line-of-sight comparator using onboard measurements only |
| `src/play.py`, `src/render.py` | manual driving, and the window with its telemetry panel |

Training and the validation set are in `rl_policy_training.md`; the environment, its `info` keys and
the panel's source (`_panel_view`) in `rl_policy_env.md`.

**At a glance**

| Item | Description |
| --- | --- |
| **Purpose** | Measure a trained policy on scenarios it has not seen, and watch it. |
| **Input** | a model file and a test set |
| **Output** | one row per episode (`episodes.csv`) and summary tables |
| **Run** | `python src/test_asv.py easy_1` shows one episode; `python tools/tiers/test_set.py` runs the test set (from `static_dynamic_obstacles/`) |
| **Read first** | [rl_policy_env.md](rl_policy_env.md) |
| **Read next** | [safety_layer.md](safety_layer.md) |

## Contents

- [1. Purpose and conventions](#1-purpose-and-conventions)
- [2. Test set v4 (`test_set_builder.py`, `test_set.py`)](#2-test-set-v4-test_set_builderpy-test_setpy)
- [3. One evaluation episode (`common.py`, `episode_record.py`)](#3-one-evaluation-episode-commonpy-episode_recordpy)
- [4. Clearance geometry and summary statistics (`metrics.py`)](#4-clearance-geometry-and-summary-statistics-metricspy)
- [5. The published field layouts (`paper2_set.py`)](#5-the-published-field-layouts-paper2_setpy)
- [6. The field test suite (`field_test_cases.py`, `field_suite.py`)](#6-the-field-test-suite-field_test_casespy-field_suitepy)
- [7. Set-ups by name (`setups.py`)](#7-set-ups-by-name-setupspy)
- [8. Watching a policy (`test_asv.py`)](#8-watching-a-policy-test_asvpy)
- [9. The reference controller (`reference_controller.py`)](#9-the-reference-controller-reference_controllerpy)
- [10. Manual driving and the window (`play.py`, `render.py`)](#10-manual-driving-and-the-window-playpy-renderpy)
- [11. Glossary](#11-glossary)
- [Index](#index)

---

## 1. Purpose and conventions

A policy is judged on scenarios it never saw in training or checkpoint selection. Every evaluation
here follows the same rules:

- **Deterministic actions**: the mean of the policy's action distribution (`EpisodeActor`, see
  `rl_policy_training.md`, section 4.10).
- **Fixed scenarios and seeds**: each episode is a stored scenario plus an episode seed, which fixes
  sensor noise and, where the plant is randomised, the hull parameters. The same policy on the same
  episode gives the same result, so a result can be reproduced and compared row by row.
- **Safety layer off** unless asked for: the result then belongs to the policy alone.
- **No reward normalisation**: `VecNormalize` only scaled training rewards, so evaluation loads the
  model without it.
- **Plants**: the **randomised** plant draws the hull parameters from the training randomisation per
  episode seed (test set v4); the **identified** plant is the vessel model identified from the July
  field runs, without randomisation (field test suite).
- **Outcome**: a collision counts before a goal, as in the reward; otherwise goal or time-out.

**Coupled / decoupled.** Coupled scenarios generate the encounter with three panels in place, so it can
happen beside a panel; decoupled scenarios keep panels clear of the encounter. In the code, coupled
scenarios are named "field" or "FS-" (field set); the name refers to the layout family.

---

## 2. Test set v4 (`test_set_builder.py`, `test_set.py`)

### 2.1 Composition

The test set merges two sources, neither used for training or tuning:

- the **frozen suite**: 800 constant-velocity scenarios in eight cells (basin: head-on, crossing,
  overtaking, being overtaken, null; channel: head-on, crossing, overtaking), plus the same scenarios
  rerun with a reactive target and, for head-ons, a non-compliant one;
- the **Paper 2 set**: the three published field layouts (L1–L3) × five encounters × 20 draws, each
  with a fixed-speed (`FIX`) and a varying-speed (`VAR`) twin, plus 10 no-target runs per layout.

It was refined in four versions; each keeps the previous one except for the listed change:

| Version | Change |
| --- | --- |
| 1 | twins collapsed (each underlying scenario once, its variant rotating across the cell); near-duplicates removed until 1,000 remain, no cell losing more than 25 % |
| 2 | episodes whose own hull started in contact with a panel replaced (on L1 the being-overtaken start fell on a panel) |
| 3 | straight survey lanes and more panel arrangements: part of each layout cell replaced by new coupled arrangements (`FS-` cells), slanted basin episodes by straight ones, and no-target and dense overtaking episodes added for balance |
| 4 | the 67 episodes that no manoeuvre could solve after the target is first tracked, with 0.2 m clearance, replaced by fresh episodes of the same cell that pass the same test |

**Near-duplicate removal (version 1).** Each scenario becomes a feature vector (own start pose, path
midpoint, slant and bend, channel width; target spawn, heading, speed, DCPA, TCPA, crossing angle;
panel centres), standardised over the pool. Repeatedly, the scenario whose nearest neighbour in its own
cell is closest is removed.

**The oracle test (version 4).** `oracle_feasibility.py` rolls out a library of manoeuvres with
perfect foresight, the true vessel model and the policy's action space. An episode stays only if some
manoeuvre that starts at or after the moment the onboard perception first tracks the target reaches
the goal while keeping 0.2 m clearance. Episodes failing it fell in three groups: tight (solvable only
below the margin, 35), decided before the target can be seen (25) and unsolvable (7).

The constants: the target size and largest cut per cell, the frozen suite's seed base, the start gap of
regenerated episodes, the L1 being-overtaken start fix, the version 3 replacement shares, and for each
version its own seed blocks, unused by any other set, so no test episode can coincide with a training,
validation or other test episode.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L46"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 46–79 (34 lines)</summary>

```python
OUT = ROOT / "results" / "test_set"

# Version 1
TARGET_EPISODES = 1000
MAX_CELL_CUT = 0.25                   # largest share of a cell that may be removed
TIER_B_SEED = 400_000                 # episode seeds, as in frozen_suite.py

# Version 2
START_GAP_M = 0.30                    # clearance of the own hull from every panel at the start
L1_BO_START_S = 8.0                   # being overtaken on L1: start past the panel at (5, 8)
CELL_FIXES = {("L1", "BO"): {"own_start_s": L1_BO_START_S}}

# Version 3
V3_FIELD_REPLACE = {"L1": 1 / 3, "L2": 2 / 3, "L3": 2 / 3}   # share of each layout given a new arrangement
V3_FS_STRAIGHT = 0.75                 # share of straight paths among them
V3_FROZEN_REPLACE = 17                # slanted basin episodes with three panels made straight
V3_NT_ADD = 27                        # no-target episodes, and ...
V3_OT_DENSE = 70                      # ... overtaking among panels, in place of overtaking without any
V3_FS_SEED_BASE = 450_000             # seed blocks that no other set uses
V3_FS_EPISODE_SEED = 496_000
V3_FROZEN_SEED_INDEX = 8_500          # Tier B uses 0-7,999
V3_FROZEN_EPISODE_SEED = 497_000

# Version 4
V4_ORACLE = ROOT / "results" / "feasibility" / "oracle_test.csv"   # verdicts on version 3
V4_MARGIN_M = 0.20
V4_FS_SEED_BASE = 600_000
V4_FS_EPISODE_SEED = 498_000
V4_FROZEN_SEED_INDEX = 10_500
V4_FROZEN_EPISODE_SEED = 499_000
V4_P2_SEED_BASE = 342_000             # + cell x 1,000
V4_P2_EPISODE_SEED = 499_500
V4_CANDIDATES = 2                     # candidates per open slot and round
V4_ROUNDS = 8
```

</details>

### 2.2 Shared parts of the builder

<a id="test_set_builder.build"></a>

#### `build()`

(episodes, report) of a version, "1.0" to "4.0"; version 1 takes about 25 minutes.

```python
build(version)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `version` | `str` | version of the test set, `1.0` to `4.0` |

**Returns** the episodes and the build report

**How it works**

Dispatches to the build of the selected version.

**Used by** [`test_set.main`](#test_set.main), `p3_target_hull_study.episodes`

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L82), lines 82–85</sub>

```python
def build(version: str):
    """(episodes, report) of a version, "1.0" to "4.0"; version 1 takes about 25 minutes."""
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)
    return {"1": build_v1, "2": build_v2, "3": build_v3, "4": build_v4}[version[0]]()
```

**`_load`, `_save` and `_manifest_digest`**

A built version is cached and reused as long as its digest matches the recorded definition. The
**manifest digest** is the SHA-256 of every episode's scenario digest: any change to any episode changes
it.

<a id="test_set_builder._load"></a>

#### `_load()`

The cached version, or None if there is none or it does not match its definition.

```python
_load(version)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `version` | `str` | version of the test set, `1.0` to `4.0` |

**Returns** the episodes and the report, or None

**Used by** `build_v1`, `build_v2`, `build_v3`, [`build_v4`](#test_set_builder.build_v4)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L95), lines 95–104</sub>

```python
def _load(version: str):
    """The cached version, or None if there is none or it does not match its definition."""
    cache, definition = out_dir(version) / f"set_v{version}.pkl", out_dir(version) / "definition.json"
    if not (cache.exists() and definition.exists()):
        return None
    with open(cache, "rb") as fh:
        kept, report = pickle.load(fh)
    if report.get("manifest_digest") != json.loads(definition.read_text()).get("manifest_digest"):
        return None
    return kept, report
```

<a id="test_set_builder._save"></a>

#### `_save()`

Store a built set beside its definition.

```python
_save(version, kept, report)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `version` | `str` | version of the test set, `1.0` to `4.0` |
| `kept` |  | the episodes of the set, one dictionary each (`test_id`, `built`, `episode_seed`, ...) |
| `report` |  | how the set was built, saved in `definition.json` |

**Returns** the same episodes and report

**Used by** `build_v1`, `build_v2`, `build_v3`, [`build_v4`](#test_set_builder.build_v4)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L107), lines 107–111</sub>

```python
def _save(version: str, kept, report):
    out_dir(version).mkdir(parents=True, exist_ok=True)
    with open(out_dir(version) / f"set_v{version}.pkl", "wb") as fh:
        pickle.dump((kept, report), fh)
    return kept, report
```

<a id="test_set_builder._manifest_digest"></a>

#### `_manifest_digest()`

One hash over the scenarios of the whole set.

```python
_manifest_digest(kept) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `kept` | the episodes of the set, one dictionary each (`test_id`, `built`, `episode_seed`, ...) |

**Returns** `str`

**Used by** `build_v1`, `build_v2`, `build_v3`, [`build_v4`](#test_set_builder.build_v4)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L119), lines 119–121</sub>

```python
def _manifest_digest(kept) -> str:
    digests = {it["test_id"]: it["built"].digest() for it in kept}
    return hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
```

**`_start_clear`, `_features` and `_trim`**

The start check of version 2, and the feature vector and near-duplicate removal of version 1
(section 2.1).

<a id="test_set_builder._start_clear"></a>

#### `_start_clear()`

Does the own ship start without contact, and at least `gap` from every panel?

```python
_start_clear(env, built, seed, gap=START_GAP_M)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `built` |  | the generated episode (`Scenario`) |
| `seed` |  | seed of the random numbers |
| `gap` | `START_GAP_M` | smallest distance to a panel accepted [m] |

**Returns** whether the start is clear

**Used by** `_paper2_cell`, `build_v2`, `_fs_episode`, `_frozen_straight`, `_frozen_episode` and 1 more

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L128), lines 128–134</sub>

```python
def _start_clear(env, built, seed, gap=START_GAP_M):
    """Does the own ship start without contact, and at least `gap` from every panel?"""
    env.reset(seed=seed, options={"generated": built})
    hull = np.asarray(env.hull_polygon(), dtype=float)
    if env.collision_kind(env.hull_polygon()) is not None:
        return False
    return all(p2.polygon_distance(hull, np.asarray(poly, dtype=float)) >= gap for poly in env.obstacles)
```

<a id="test_set_builder._features"></a>

#### `_features()`

A scenario as a vector of fixed length, for measuring how alike two of them are.

```python
_features(b) -> np.ndarray
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `b` | the scenario |

**Returns** `np.ndarray`

**Used by** [`_trim`](#test_set_builder._trim)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L153"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 153–174 (22 lines)</summary>

```python
def _features(b) -> np.ndarray:
    """A scenario as a vector of fixed length, for measuring how alike two of them are."""
    w, h = float(cfg.MAP_WIDTH), float(cfg.MAP_HEIGHT)
    oh = math.radians(float(b.own_heading))
    f = [b.own_spawn[0] / w, b.own_spawn[1] / h, math.sin(oh), math.cos(oh),
         b.path_midpoint[0] / w, b.path_midpoint[1] / h,
         float(b.slant_realised_deg) / 45.0, float(b.bend_deg) / 90.0,
         float(b.nominal_width) / 10.0]
    has_target = b.encounter_class not in ("null", "no_target") and float(b.target_speed) > 0.0
    if has_target:
        th = math.radians(float(b.target_heading))
        f += [b.target_spawn[0] / w, b.target_spawn[1] / h, math.sin(th), math.cos(th),
              float(b.target_speed), float(b.dcpa_m) / 3.0, float(b.tcpa_s) / 30.0,
              float(b.ct_deg) / 180.0]
    else:
        f += [0.0] * 8
    centres = sorted((float(np.mean([p[0] for p in poly])), float(np.mean([p[1] for p in poly])))
                     for poly in (b.obstacles or ()))
    centres = sorted(centres, key=lambda c: c[1])[:3]
    for k in range(3):
        f += ([centres[k][0] / w, centres[k][1] / h, 1.0] if k < len(centres) else [0.0, 0.0, 0.0])
    return np.asarray(f, dtype=float)
```

</details>

<a id="test_set_builder._trim"></a>

#### `_trim()`

Remove the scenario closest to another of its cell, repeatedly, until `target` remain.

```python
_trim(items, target=TARGET_EPISODES, max_cut=MAX_CELL_CUT)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `items` |  | the episodes |
| `target` | `TARGET_EPISODES` | number of episodes to keep |
| `max_cut` | `MAX_CELL_CUT` | largest share of a cell that may be removed |

**Returns** the kept episodes, the removed ones, and the number removed per cell

**Used by** `build_v1`, `build_v2`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L215"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 215–245 (31 lines)</summary>

```python
def _trim(items, target=TARGET_EPISODES, max_cut=MAX_CELL_CUT):
    """Remove the scenario closest to another of its cell, repeatedly, until `target` remain."""
    X = np.stack([_features(it["built"]) for it in items])
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)
    cells = np.array([it["cell"] for it in items])
    size = Counter(cells)
    cut = Counter()
    alive = np.ones(len(items), dtype=bool)
    D = np.full((len(items), len(items)), np.inf)
    for c in size:
        idx = np.flatnonzero(cells == c)
        sub = np.linalg.norm(X[idx, None, :] - X[None, idx, :], axis=-1)
        np.fill_diagonal(sub, np.inf)
        D[np.ix_(idx, idx)] = sub
    nn = D.min(axis=1)
    removed = []
    while alive.sum() > target:
        cand = np.where(alive & np.array([cut[c] < int(max_cut * size[c]) for c in cells]), nn, np.inf)
        j = int(np.argmin(cand))
        if not np.isfinite(cand[j]):
            break
        alive[j] = False
        cut[cells[j]] += 1
        removed.append((items[j]["test_id"], items[j]["cell"], float(nn[j])))
        D[j, :] = np.inf
        D[:, j] = np.inf
        nn = np.where(alive, D.min(axis=1), np.inf)
    for i, it in enumerate(items):
        it["nn_distance"] = float(D[i][alive].min()) if alive[i] and np.isfinite(D[i][alive]).any() else float("nan")
    return [it for i, it in enumerate(items) if alive[i]], removed, dict(cut)
```

</details>

### 2.3 Building version 4

**`_oracle_init` and `_oracle_job`**

Each process of the oracle pool holds one environment (safety layer off).

<a id="test_set_builder._oracle_init"></a>

#### `_oracle_init()`

Prepare one process of the oracle pool.

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L520), lines 520–523</sub>

```python
def _oracle_init():
    global _WORKER_ENV
    torch.set_num_threads(1)
    _WORKER_ENV = _environment()
```

<a id="test_set_builder._oracle_job"></a>

#### `_oracle_job()`

Judge one candidate with the oracle.

```python
_oracle_job(args)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `args` | the slot number, the scenario and its seed |

**Returns** the slot number and the oracle's grades

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L526), lines 526–528</sub>

```python
def _oracle_job(args):
    slot, built, seed = args
    return slot, oracle_feasibility.assess(_WORKER_ENV, built, seed)
```

<a id="test_set_builder._verdict"></a>

#### `_verdict()`

The oracle's verdict on an episode of version 3: "ok" or the reason to replace it.

```python
_verdict(row) -> str
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `row` | the oracle's result for the episode |

**Returns** `str`

**How it works**

The oracle's verdict on a version 3 episode: `unsolvable`, `decided before tracking`, `tight` or `ok`.

**Used by** [`build_v4`](#test_set_builder.build_v4)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set_builder.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L531), lines 531–537</sub>

```python
def _verdict(row) -> str:
    """The oracle's verdict on an episode of version 3: "ok" or the reason to replace it."""
    if not (row.n_success > 0 or row.nominal_outcome == "goal"):
        return "unsolvable"
    if not bool(row.solved_after_track):
        return "decided before tracking"
    return "ok" if bool(row.margin_after_track) else "tight"
```

<a id="test_set_builder.build_v4"></a>

#### `build_v4()`

Build version 4: replace every episode the oracle rejects.

```python
build_v4(processes=6)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `processes` | `int` | `6` | number of parallel processes |

**Returns** the episodes and the build report

**Raises** `SystemExit`

**How it works**

1. Version 3 is built and the oracle's verdict on each of its episodes is read. Every episode not `ok`
   opens a replacement slot.
2. The slots are filled (`_fill_slots`).
3. Each replacement gets an identifier ending in `-R<nnn>` and records which episode it replaces and why.
4. The new set is version 3 minus the dropped episodes plus the replacements. The set and its report are
   cached.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L601"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 601–643 (43 lines)</summary>

```python
def build_v4(processes: int = 6):
    assert abs(oracle_feasibility.MARGIN_M - V4_MARGIN_M) < 1e-9, "the oracle must use the same margin"
    cached = _load("4.0")
    if cached:
        return cached
    env = _environment()
    v3, v3_report = build_v3()
    grades = pd.read_csv(V4_ORACLE, keep_default_na=False, na_values=[""]).set_index("key")
    missing = [it["test_id"] for it in v3 if f"test:{it['test_id']}" not in grades.index]
    if missing:
        raise SystemExit(f"{len(missing)} v3 episodes have no oracle verdict, e.g. {missing[:3]}")
    verdicts = {it["test_id"]: _verdict(grades.loc[f"test:{it['test_id']}"]) for it in v3}
    slots = [it for it in v3 if verdicts[it["test_id"]] != "ok"]
    reasons = dict(Counter(verdicts[it["test_id"]] for it in slots))
    print(f"[v4] {len(slots)} of {len(v3)} v3 episodes fail the oracle test: {reasons}", flush=True)

    filled, log = _fill_slots(slots, _Replacements(env).draw, processes)
    out_dir("4.0").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out_dir("4.0") / "replacement_candidates.csv", index=False)
    new, numbers = [], Counter()
    for i, it in enumerate(slots):
        built, seed = filled[i]
        stem = _replacement_stem(it)
        numbers[stem] += 1
        name = f"{stem}-R{numbers[stem]:03d}"
        built.case_id = name
        env.reset(seed=seed, options={"generated": built})
        new.append({**{key: it[key] for key in ("source", "cell", "class", "stratum", "variant")},
                    "built": built, "episode_seed": seed, "test_id": name, "origin_id": name,
                    "replaces": it["test_id"], "replaced_tier": verdicts[it["test_id"]],
                    "leg": "straight" if is_straight(built) else "slanted", "panels": len(env.obstacles)})
        print(f"[v4] {name} replaces {it['test_id']} ({verdicts[it['test_id']]})", flush=True)

    replaced = {it["test_id"] for it in slots}
    kept = [it for it in v3 if it["test_id"] not in replaced] + new
    report = {"version": "4.0", "base": "3.0", "base_digest": v3_report["manifest_digest"],
              "episodes": len(kept), "distinct_scenarios": v3_report.get("distinct_scenarios"),
              "removed_near_duplicates": v3_report.get("removed_near_duplicates"),
              "oracle": str(V4_ORACLE.relative_to(ROOT)), "margin_m": V4_MARGIN_M,
              "excluded_by_tier": reasons, "replaced": sorted(replaced),
              "new": [it["test_id"] for it in new], "candidates_graded": len(log),
              "manifest_digest": _manifest_digest(kept)}
    return _save("4.0", kept, report)
```

</details>

<a id="test_set_builder._Replacements"></a>

#### `class _Replacements`

Draws candidates of the same kind as a replaced episode, each kind from its own seeds.

```python
class _Replacements(env)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**How it works**

`draw` makes one replacement candidate of the same kind: a frozen-suite episode (straight or slanted)
of the same class and target behaviour, a coupled `FS-` episode of the same encounter, speed variant
and leg type, or a layout episode of the same cell, each from version 4's own seed blocks.

**Used by** [`build_v4`](#test_set_builder.build_v4)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L540"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 540–563 (24 lines)</summary>

```python
class _Replacements:
    """Draws candidates of the same kind as a replaced episode, each kind from its own seeds."""

    def __init__(self, env):
        self.env = env
        self.k = Counter()

    def draw(self, it):
        cell, variant = it["cell"], it["variant"]
        if it["source"] == "frozen" and it["test_id"].rsplit("-", 1)[-1].startswith("S"):
            kind, (built, seed, k) = "straight", _frozen_straight(
                self.env, it["class"], variant, self.k["straight"], index_base=V4_FROZEN_SEED_INDEX + 5_000,
                episode_base=V4_FROZEN_EPISODE_SEED + 300)
        elif it["source"] == "frozen":
            kind, (built, seed, k) = "frozen", _frozen_episode(self.env, it, self.k["frozen"])
        elif cell.startswith("FS-"):
            kind, (built, seed, k) = "field", _fs_episode(
                self.env, cell.split("-", 1)[1], variant, is_straight(it["built"]), self.k["field"],
                seed_base=V4_FS_SEED_BASE, episode_base=V4_FS_EPISODE_SEED, namespace="test_v4")
        else:
            layout, code = cell.split("-", 1)
            kind, (built, seed, k) = cell, _layout_episode(self.env, layout, code, variant, self.k[cell])
        self.k[kind] = k
        return built, seed
```

</details>

<a id="test_set_builder._fill_slots"></a>

#### `_fill_slots()`

A solvable replacement for every slot; returns ({slot: (scenario, seed)}, log of candidates).

```python
_fill_slots(slots, draw, processes)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `slots` | the episodes to replace |
| `draw` | function that draws a candidate for an episode |
| `processes` | number of parallel processes |

**Returns** the replacements by slot, and the log of all candidates

**Raises** `SystemExit`

**How it works**

Up to 8 rounds: two candidates per open slot are drawn and graded by the oracle in parallel; the first
candidate that is solved after tracking, with the margin kept, fills the slot. The build stops with an
error if any slot is still open.

**Used by** [`build_v4`](#test_set_builder.build_v4)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set_builder.py#L566"><code>static_dynamic_obstacles/tools/tiers/test_set_builder.py</code></a>, lines 566–589 (24 lines)</summary>

```python
def _fill_slots(slots, draw, processes):
    """A solvable replacement for every slot; returns ({slot: (scenario, seed)}, log of candidates).

    Candidates are drawn here and graded in a pool of processes, round after round.
    """
    filled, log = {}, []
    with ProcessPoolExecutor(max_workers=processes, initializer=_oracle_init) as pool:
        for number in range(1, V4_ROUNDS + 1):
            open_slots = [i for i in range(len(slots)) if i not in filled]
            if not open_slots:
                break
            jobs = [(i, *draw(slots[i])) for i in open_slots for _ in range(V4_CANDIDATES)]
            print(f"[v4] round {number}: {len(open_slots)} open slots, {len(jobs)} candidates", flush=True)
            for (i, built, seed), (_, grade) in zip(jobs, pool.map(_oracle_job, jobs, chunksize=1)):
                passes = bool(grade["solved_after_track"]) and bool(grade["margin_after_track"])
                log.append({"slot": i, "replaces": slots[i]["test_id"], "round": number, "seed": seed,
                            "passes": passes,
                            **{key: grade[key] for key in ("solved_after_track", "margin_after_track",
                                                           "n_success", "t_track_s", "best_clearance_m")}})
                if passes and i not in filled:
                    filled[i] = (built, seed)
    if len(filled) < len(slots):
        raise SystemExit(f"[v4] {len(slots) - len(filled)} slots still open after {V4_ROUNDS} rounds")
    return filled, log
```

</details>

### 2.4 Records and evaluation (`test_set.py`)

<a id="test_set.write_definition"></a>

#### `write_definition()`

`definition.csv` (one row per episode) and `definition.json` (the report of the build).

```python
write_definition(version, kept, report)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `version` | version of the test set, `1.0` to `4.0` |
| `kept` | the episodes of the set, one dictionary each (`test_id`, `built`, `episode_seed`, ...) |
| `report` | how the set was built, saved in `definition.json` |

**How it works**

`definition.csv` lists every episode (identifier, source, cell, class, variant, episode seed, panel
count, leg type, scenario digest); `definition.json` holds the build report and the manifest digest.

**Used by** [`main`](#test_set.main)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/test_set.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set.py#L76), lines 76–85</sub>

```python
def write_definition(version, kept, report):
    """`definition.csv` (one row per episode) and `definition.json` (the report of the build)."""
    out = out_dir(version)
    out.mkdir(parents=True, exist_ok=True)
    columns = ("test_id", "origin_id", "source", "cell", "class", "stratum", "variant", "episode_seed")
    rows = [{**{k: it[k] for k in columns}, "nn_distance": it.get("nn_distance"), "panels": panel_count(it),
             "leg": "straight" if is_straight(it["built"]) else "slanted",
             "digest": it["built"].digest()} for it in kept]
    pd.DataFrame(rows).to_csv(out / "definition.csv", index=False)
    (out / "definition.json").write_text(json.dumps(report, indent=1, default=str))
```

Per group: the episode count, success rate, target-collision rate, other-collision rate (boundary or
panel), and the further columns asked for; the test set adds the time-out rate.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L218"><code>static_dynamic_obstacles/tools/tiers/common.py</code></a>, lines 218–235 (18 lines)</summary>

```python
OUTCOME_COLUMNS = {
    "timeout": lambda g: g.outcome.agg(lambda s: (s == "timeout").mean()),
    "rms_cte": lambda g: g.rms_cte.mean(),
    "min_range": lambda g: g.min_target_range.median(),
    "colregs": lambda g: g.colregs_integral.mean(),
    "estops": lambda g: g.estops.mean(),
}


def outcome_table(episodes: pd.DataFrame, group, columns) -> pd.DataFrame:
    """Success and collision rates per group, followed by the named `OUTCOME_COLUMNS`."""
    g = episodes.groupby(group)
    table = {"n": g.size(),
             "success": g.outcome.agg(lambda s: (s == "goal").mean()),
             "coll_target": g.collided_target.mean(),
             "coll_other": g.apply(lambda x: (x.collided & ~x.collided_target).mean(), include_groups=False)}
    table.update({name: OUTCOME_COLUMNS[name](g) for name in columns})
    return pd.DataFrame(table).round(3)
```

</details>

<a id="test_set.main"></a>

#### `main()`

Evaluate a policy on the test set, or build the set.

```python
main() -> int
```

**Returns** `int`

**How it works**

The default is version 4, the current set (`--version` selects an earlier one). With `--model` it evaluates a policy,
with `--policy` one or more classical comparators, with neither it only writes the definition.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set.py#L38"><code>static_dynamic_obstacles/tools/tiers/test_set.py</code></a>, lines 38–73 (36 lines)</summary>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true", help="write the set definition only")
    ap.add_argument("--version", choices=("1", "2", "3", "4"), default=VERSION, help="of the test set")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--policy", help="classical comparator(s) instead of a model, comma-separated: "
                                     "los_dwa, colregs_vo, encounter_vo, reference")
    ap.add_argument("--tag")
    ap.add_argument("--safety", choices=("off", "on", "both"), default=SAFETY)
    ap.add_argument("--safety-version", type=int, default=SAFETY_VERSION)
    ap.add_argument("--processes", type=int, default=PROCESSES,
                    help="evaluation processes (default 3: a training run shares the CPU)")
    args = command_line.parse_args(ap)
    version = args.version + ".0"
    t0 = time.time()
    kept, report = build(version)
    write_definition(version, kept, report)
    composition = pd.DataFrame([{k: it[k] for k in ("source", "cell", "variant")} for it in kept])
    if report.get("regenerated"):
        print(f"v2: {len(report['start_in_contact'])} episodes started in contact and were replaced: "
              f"{report['regenerated']}", flush=True)
    print(f"test set {version}: {len(kept)} episodes from {report['distinct_scenarios']} distinct "
          f"scenarios ({report['removed_near_duplicates']} near-duplicates removed), digest "
          f"{report['manifest_digest'][:16]}, built in {time.time() - t0:.0f} s", flush=True)
    print(composition.groupby(["source", "cell"]).size().to_string(), flush=True)
    if args.build or not (args.model or args.policy):
        return 0
    if args.policy:
        policies = [p.strip() for p in args.policy.split(",")]
        for policy in policies:
            tag = args.tag if args.tag and len(policies) == 1 else policy
            evaluate(version, kept, report, policy=policy, tag=tag, args=args, t0=time.time())
        return 0
    model = args.model if args.model.is_absolute() else ROOT / args.model
    evaluate(version, kept, report, model=model, tag=args.tag or model.parent.name, args=args, t0=t0)
    return 0
```

</details>

<a id="test_set._reusable"></a>

#### `_reusable()`

Results of the same controller on the previous version, for the episodes that did not change.

```python
_reusable(version, tag, mode, kept)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `version` | version of the test set, `1.0` to `4.0` |
| `tag` | folder name of the results |
| `mode` | safety layer `on` or `off` |
| `kept` | the episodes of the set, one dictionary each (`test_id`, `built`, `episode_seed`, ...) |

**Returns** the rows that can be used again, or None

**How it works**

Evaluation is deterministic, so rows of the previous version are reused for episodes whose identifier
and scenario digest are unchanged; only new episodes are run.

**Used by** [`evaluate`](#test_set.evaluate)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set.py#L131"><code>static_dynamic_obstacles/tools/tiers/test_set.py</code></a>, lines 131–147 (17 lines)</summary>

```python
def _reusable(version, tag, mode, kept):
    """Results of the same controller on the previous version, for the episodes that did not change.

    Possible because an evaluation is deterministic.
    """
    if version.startswith("1"):
        return None
    previous = out_dir(f"{int(version[0]) - 1}.0")
    old_rows, old_definition = previous / tag / "episodes.csv", previous / "definition.csv"
    if not (old_rows.exists() and old_definition.exists()):
        return None
    rows = pd.read_csv(old_rows)
    if "safety" in rows:
        rows = rows[rows.safety == mode]
    same = pd.read_csv(old_definition).set_index("test_id").digest.to_dict()
    ids = {it["test_id"] for it in kept if same.get(it["test_id"]) == it["built"].digest()}
    return rows[rows.test_id.isin(ids)]
```

</details>

<a id="test_set.evaluate"></a>

#### `evaluate()`

Run the whole set and write its result files.

```python
evaluate(version, kept, report, tag, args, t0, model=None, policy='model')
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `version` |  | version of the test set, `1.0` to `4.0` |
| `kept` |  | the episodes of the set, one dictionary each (`test_id`, `built`, `episode_seed`, ...) |
| `report` |  | how the set was built, saved in `definition.json` |
| `tag` |  | folder name of the results |
| `args` |  | parsed command-line options |
| `t0` |  | time the program started [s] |
| `model` | `None` | trained policy (Stable-Baselines3 model) |
| `policy` | `'model'` | what steers: `model`, or the name of a classical controller or script |

**How it works**

For each safety-layer mode: run every episode in the pool (section 3) with the safety layer switched in
every worker, keep each episode's true trajectories in `trajectories_<mode>.npz` (for the offline
COLREGs checks), and write `episodes.csv` and `summary.txt` (overall, by source, by cell and by
variant) to `results/test_set/v4/<tag>/`.

**Used by** [`main`](#test_set.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/test_set.py#L88"><code>static_dynamic_obstacles/tools/tiers/test_set.py</code></a>, lines 88–128 (41 lines)</summary>

```python
def evaluate(version, kept, report, *, tag, args, t0, model=None, policy="model"):
    out = out_dir(version) / tag
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for mode in (("off", "on") if args.safety == "both" else (args.safety,)):
        reuse = _reusable(version, tag, mode, kept)
        done = set(reuse.test_id) if reuse is not None else set()
        jobs = [(it["built"], it["episode_seed"], policy, None,
                 {**{k: it[k] for k in ("test_id", "origin_id", "source", "cell", "stratum", "variant")},
                  "_keep_traj": True})
                for it in kept if it["test_id"] not in done]
        if done:
            print(f"[{tag}] reusing {len(done)} rows of the previous version; evaluating {len(jobs)} episodes",
                  flush=True)
        rows = run_pool(jobs, model_path=model, processes=args.processes,
                        overrides={"EMERGENCY_STOP_ENABLED": mode == "on",
                                   "SAFETY_VERSION": int(args.safety_version)}) if jobs else []
        # The true trajectories go to a file of their own (used by colregs_compliance.py).
        trajs = {r["test_id"]: r.pop("_traj") for r in rows if "_traj" in r}
        if trajs:
            np.savez_compressed(out / f"trajectories_{mode}.npz",
                                **{f"{test_id}|{k}": v for test_id, traj in trajs.items() for k, v in traj.items()})
        f = pd.DataFrame(rows)
        f["safety"] = mode
        if reuse is not None and len(reuse):
            f = pd.concat([reuse.assign(safety=mode), f], ignore_index=True)
        frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "episodes.csv", index=False)
    pd.set_option("display.width", 200)
    text = [f"Test set {version} ({tag}) -- {model.relative_to(ROOT) if model else 'classical: ' + policy}",
            f"{len(kept)} episodes, digest {report['manifest_digest'][:16]}, {time.time() - t0:.0f} s", "",
            "-- overall", outcome_table(d, "safety", ["timeout"]).to_string(), ""]
    for mode in d.safety.unique():
        x = d[d.safety == mode]
        text += [f"-- by source (safety {mode})", outcome_table(x, "source", ["timeout"]).to_string(), "",
                 f"-- by cell (safety {mode})", outcome_table(x, ["source", "cell"], ["timeout"]).to_string(), "",
                 f"-- by variant (safety {mode})", outcome_table(x, ["source", "variant"], ["timeout"]).to_string(), ""]
    body = "\n".join(text) + "\n"
    (out / "summary.txt").write_text(body, encoding="utf-8")
    print(body, flush=True)
```

</details>

---

## 3. One evaluation episode (`common.py`, `episode_record.py`)

### 3.1 The policies

**`make_controller` and `make_policy`**

The comparators a test can run instead of a model: line-of-sight with a dynamic window (`los_dwa`), two
velocity-obstacle controllers (`colregs_vo`, `encounter_vo`) and the reference controller (section 9).
Three **scripted** policies serve checks of the reward: a path follower, and the same follower turning the
compliant way or the wrong way when it gives way. `make_policy` turns any of them, or a trained model,
into one function from the observation to the action.

<sub>Source: [`static_dynamic_obstacles/tools/tiers/common.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L104), lines 104–110</sub>

```python
CONTROLLERS = {"los_dwa": ("classical.los_dwa", "LosDwaController"),
               "colregs_vo": ("classical.colregs_vo", "ColregsVOController"),
               "encounter_vo": ("classical.encounter_vo", "EncounterVOController"),
               "reference": ("reference_controller", "ReferenceController")}
SCRIPTED = {"follower": follower_action,
            "compliant": lambda env: colregs_action(env, +1),
            "wrong_way": lambda env: colregs_action(env, -1)}
```

<a id="common.make_controller"></a>

#### `make_controller()`

A new classical controller, or None if `policy` does not name one.

```python
make_controller(policy)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `policy` | `str` | what steers: `model`, or the name of a classical controller or script |

**Returns** the controller, or None

**Used by** [`make_policy`](#common.make_policy)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/common.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L113), lines 113–118</sub>

```python
def make_controller(policy: str):
    """A new classical controller, or None if `policy` does not name one."""
    if policy not in CONTROLLERS:
        return None
    module, name = CONTROLLERS[policy]
    return getattr(importlib.import_module(module), name)()
```

<a id="common.make_policy"></a>

#### `make_policy()`

A function from the observation to the action: a trained model, a controller or a script.

```python
make_policy(policy, env, model=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `policy` | `str` |  | what steers: `model`, or the name of a classical controller or script |
| `env` |  |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `model` |  | `None` | trained policy (Stable-Baselines3 model) |

**Returns** the function

**Raises** `ValueError`

**Used by** [`run_episode`](#common.run_episode)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/common.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L121), lines 121–130</sub>

```python
def make_policy(policy: str, env, model=None):
    """A function from the observation to the action: a trained model, a controller or a script."""
    if policy == "model":
        return tf.EpisodeActor(model)
    if policy in SCRIPTED:
        return lambda obs: SCRIPTED[policy](env)
    controller = make_controller(policy)
    if controller is None:
        raise ValueError(policy)
    return lambda obs: controller.action(env, obs)
```

### 3.2 `run_episode` and its record

<a id="common.run_episode"></a>

#### `run_episode()`

Run one scenario and return its row of `episodes.csv` (with "_traj" if `keep_traj`).

```python
run_episode(env, built, seed, policy, model=None, obstacles=None, keep_traj=False) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `env` |  |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `built` |  |  | the generated episode (`Scenario`) |
| `seed` | `int` |  | seed of the random numbers |
| `policy` | `str` |  | what steers: `model`, or the name of a classical controller or script |
| `model` |  | `None` | trained policy (Stable-Baselines3 model) |
| `obstacles` | `Optional[int]` | `None` | number of panels to use; None keeps the scenario's |
| `keep_traj` | `bool` | `False` | also return the tracks |

**Returns** `Dict`

**How it works**

Resets the environment on the stored scenario and seed, runs the policy to the end of the episode and
returns the record's row. `keep_traj` adds the true own and target tracks, for the per-rule COLREGs checks
computed offline.

**Used by** `_job`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L143"><code>static_dynamic_obstacles/tools/tiers/common.py</code></a>, lines 143–160 (18 lines)</summary>

```python
def run_episode(env, built, seed: int, policy: str, model=None, obstacles: Optional[int] = None,
                keep_traj: bool = False) -> Dict:
    """Run one scenario and return its row of `episodes.csv` (with "_traj" if `keep_traj`)."""
    if obstacles is not None:
        env.forced_num_obs = int(obstacles)
    obs, _ = env.reset(seed=seed, options={"generated": built})
    act = make_policy(policy, env, model)
    record = EpisodeRecord(env)
    done = False
    while not done:
        action = act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        record.add(action, reward, info)
        done = terminated or truncated
    row = record.row(built, policy)
    if keep_traj:
        row["_traj"] = record.trajectories()
    return row
```

</details>

**`__init__`, `add`, `_add_reward`, `_add_clearances` and `_add_encounters`**

Each step accumulates:

- the return, and every reward term's weighted integral and active steps (the reward scale audit);
- the frames and integral of each COLREGs violation part;
- the rudder command, and the exact hull clearances to panels, walls and targets (section 4);
- the ship-domain intrusion (deepest and time inside), from the reward's state;
- the engaged encounters and how often the compliant turn was to port outside an overtake;
- emergency stops and their reasons, and the closest range to any target.

<a id="episode_record.EpisodeRecord.__init__"></a>

#### `EpisodeRecord.__init__()`

Start an empty record.

```python
EpisodeRecord.__init__(env) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L32"><code>static_dynamic_obstacles/tools/tiers/episode_record.py</code></a>, lines 32–64 (33 lines)</summary>

```python
def __init__(self, env) -> None:
    self.env = env
    self.info: Dict = {}
    self.steps = 0
    self.total_reward = 0.0

    # Reward: weighted sum per term, and the steps on which a term was not zero
    self.reward_sum, self.reward_steps = Counter(), Counter()
    self.colregs_sum, self.colregs_steps = Counter(), Counter()
    self.violation_steps = 0

    # Motion and control
    self.speeds: List[float] = []
    self.cross_track: List[float] = []
    self.rudder: List[float] = []
    self.max_path_rate = 0.0

    # Clearance from hull to hull, and range from centre to centre [m]
    self.obstacle_clearance = self.boundary_clearance = self.target_clearance = float("inf")
    self.target_range = float("inf")
    self.domain_intrusion, self.domain_steps = 0.0, 0

    # Encounter and emergency stops
    self.first_engaged_class = None
    self.engaged_steps = self.port_sense_steps = 0
    self.stop_reasons: List[str] = []
    self._stop_events = 0

    # Trajectories: x, y, heading, speed of the own ship; x, y, heading of the first target
    self.own: List[tuple] = []
    self.target: List[tuple] = []
    self.engaged: List[bool] = []
    self._add_state(False)
```

</details>

<a id="episode_record.EpisodeRecord.add"></a>

#### `EpisodeRecord.add()`

Add one step; call it after every `env.step()`.

```python
EpisodeRecord.add(action, reward, info) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `action` |  | action in [-1, 1]: (rudder, throttle) |
| `reward` | `float` | reward of the step |
| `info` | `Dict` | the dictionary returned by `env.step()` |

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L67"><code>static_dynamic_obstacles/tools/tiers/episode_record.py</code></a>, lines 67–80 (14 lines)</summary>

```python
def add(self, action, reward: float, info: Dict) -> None:
    self.info = info
    self.steps += 1
    self.total_reward += float(reward)
    self._add_reward(info)
    self.speeds.append(float(info["speed_mps"]))
    self.cross_track.append(float(self.env.cross_track_error))
    self.rudder.append(float(np.clip(action[0], -1.0, 1.0)))
    self.max_path_rate = max(self.max_path_rate, abs(float(info["r_path_radps"])))
    self._add_clearances()
    self._add_state(self._add_encounters())
    if int(info["estop/events"]) > self._stop_events:
        self._stop_events = int(info["estop/events"])
        self.stop_reasons.append(self.env.estop.events[-1].reason)
```

</details>

<a id="episode_record.EpisodeRecord._add_reward"></a>

#### `EpisodeRecord._add_reward()`

Add the step's reward terms.

```python
EpisodeRecord._add_reward(info) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `info` | `Dict` | the dictionary returned by `env.step()` |

**Used by** [`EpisodeRecord.add`](#episode_record.EpisodeRecord.add)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/episode_record.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L82), lines 82–93</sub>

```python
def _add_reward(self, info: Dict) -> None:
    for name in REWARD_TERMS:
        value = float(info.get(f"reward/weighted/{name}", 0.0))
        self.reward_sum[name] += value
        self.reward_steps[name] += int(value != 0.0)
    for name in ("terminal", "intervention"):
        self.reward_sum[name] += float(info.get(f"reward/{name}", 0.0))
    parts = {name: float(info.get(f"colregs/v_{name}", 0.0)) for name in COLREGS_PARTS}
    for name, value in parts.items():
        self.colregs_sum[name] += value
        self.colregs_steps[name] += int(value > 0.0)
    self.violation_steps += int(any(value > 0.0 for value in parts.values()))
```

<a id="episode_record.EpisodeRecord._add_clearances"></a>

#### `EpisodeRecord._add_clearances()`

Update the smallest distances to panels, walls and targets.

```python
EpisodeRecord._add_clearances() -> None
```

**Used by** [`EpisodeRecord.add`](#episode_record.EpisodeRecord.add)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L95"><code>static_dynamic_obstacles/tools/tiers/episode_record.py</code></a>, lines 95–107 (13 lines)</summary>

```python
def _add_clearances(self) -> None:
    env, hull = self.env, self.env.hull_polygon()
    if env.obstacles:
        self.obstacle_clearance = min(self.obstacle_clearance,
                                      metrics.min_obstacle_clearance(hull, env.obstacles))
    self.boundary_clearance = min(self.boundary_clearance, float(env._hull_boundary_distance(hull)))
    for target in env.targets:
        self.target_clearance = min(self.target_clearance, metrics.polygon_distance(hull, target.hull()))
        self.target_range = min(self.target_range,
                                math.hypot(target.x - env.asv_x, target.y - env.asv_y))
    intrusion = float(getattr(env.last_reward_state, "dom_intrusion", 0.0) or 0.0)
    self.domain_intrusion = max(self.domain_intrusion, intrusion)
    self.domain_steps += int(intrusion > 0.0)
```

</details>

<a id="episode_record.EpisodeRecord._add_encounters"></a>

#### `EpisodeRecord._add_encounters()`

Counts the steps with an active encounter; returns whether there is one now.

```python
EpisodeRecord._add_encounters() -> bool
```

**Returns** `bool`

**Used by** [`EpisodeRecord.add`](#episode_record.EpisodeRecord.add)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/episode_record.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L109), lines 109–118</sub>

```python
def _add_encounters(self) -> bool:
    """Counts the steps with an active encounter; returns whether there is one now."""
    contexts = self.env.encounter_contexts.values()
    for context in contexts:
        if context.engaged and context.tcpa > 0.0:
            self.engaged_steps += 1
            self.first_engaged_class = self.first_engaged_class or str(context.cls)
            self.port_sense_steps += int(context.compliant_turn_sense < 0
                                         and str(context.cls) != "overtaking")
    return any(bool(context.engaged) for context in contexts)
```

**`trajectories` and `row`**

The result row. Beside the outcome and classification it holds the metrics of the results table:

| Metric | Definition |
| --- | --- |
| `completion_time_s` | steps × 0.5 s |
| `path_length_m`, `path_efficiency` | length of the sailed track, and its ratio to the reference path length |
| `rms_cte` | $\sqrt{\frac{1}{N}\sum e_k^2}$ of the cross-track error $e_k$ |
| `min_obstacle_clearance`, `min_boundary_clearance`, `min_target_clearance` | smallest hull-to-surface distances over the episode |
| `mean_abs_rudder_rate` | $\frac{1}{N-1}\sum \lvert\delta_{k+1}-\delta_k\rvert / 0.5$ s, with $\delta$ the commanded angle in degrees |
| `rudder_saturation_fraction` | share of steps with $\lvert a_0\rvert \ge 0.99$ |
| `control_effort` | $\sum a_{0,k}^2 \times 0.5$ s, the squared normalised rudder command integrated over time |
| `domain_intrusion_max`, `domain_time_s` | deepest intrusion into the target's ship domain (fraction of its radius), and time inside it |
| `colregs_violation_time_s` | time with any COLREGs penalty term active |

<a id="episode_record.EpisodeRecord.trajectories"></a>

#### `EpisodeRecord.trajectories()`

Tracks with the reference path, for the offline COLREGs checks.

```python
EpisodeRecord.trajectories() -> Dict[str, np.ndarray]
```

**Returns** `Dict[str, np.ndarray]`

**Used by** [`common.run_episode`](#common.run_episode)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/episode_record.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L190), lines 190–201</sub>

```python
def trajectories(self) -> Dict[str, np.ndarray]:
    """Tracks with the reference path, for the offline COLREGs checks."""
    def column(rows, i):
        return np.array([row[i] for row in rows], np.float32)

    tracks = {"own_x": column(self.own, 0), "own_y": column(self.own, 1), "own_h": column(self.own, 2),
              "own_u": column(self.own, 3), "engaged": np.array(self.engaged, bool),
              "path": np.asarray(self.env.path.points, np.float32)}
    if self.target and len(self.target) == len(self.own):
        tracks.update(tgt_x=column(self.target, 0), tgt_y=column(self.target, 1),
                      tgt_h=column(self.target, 2))
    return tracks
```

<a id="episode_record.EpisodeRecord.row"></a>

#### `EpisodeRecord.row()`

The episode's result as one row of `episodes.csv`.

```python
EpisodeRecord.row(built, policy) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` |  | the generated episode (`Scenario`) |
| `policy` | `str` | what steers: `model`, or the name of a classical controller or script |

**Returns** `Dict`

**Used by** [`common.run_episode`](#common.run_episode)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/episode_record.py#L133"><code>static_dynamic_obstacles/tools/tiers/episode_record.py</code></a>, lines 133–188 (56 lines)</summary>

```python
def row(self, built, policy: str) -> Dict:
    info, dt = self.info, float(cfg.UPDATE_RATE)
    hit_target = info["collision_kind"] == "target"
    ct = float(getattr(built, "ct_deg", 0.0))
    crossing = built.encounter_class == "crossing"
    path_length = metrics._polyline_length(self.env.asv_path)
    reference_length = float(self.env.path.length)
    rudder = np.asarray(self.rudder)
    return {
        # scenario
        "policy": policy, "class": built.encounter_class, "width": float(built.nominal_width),
        "dcpa_m": float(getattr(built, "dcpa_m", 0.0)), "ct_deg": ct,
        "crossing_side": ("port" if ct < 180.0 else "starboard") if crossing else "",
        "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
        "crossing_escapable": getattr(built, "crossing_escapable", None),
        # outcome and reward
        "outcome": self.outcome(), "collided": bool(info["collided"]), "collided_target": hit_target,
        "steps": self.steps, "return": self.total_reward, "colregs_integral": self.reward_sum["col"],
        **{f"frames_v_{name}": self.colregs_steps[name] for name in COLREGS_PARTS},
        **{f"integral_v_{name}": self.colregs_sum[name] for name in COLREGS_PARTS},
        # motion
        "mean_speed": float(np.mean(self.speeds)), "max_speed": float(np.max(self.speeds)),
        "min_target_range": self.target_range,
        "rms_cte": float(np.sqrt(np.mean(np.square(self.cross_track)))),
        # safety layer
        "estops": len(self.stop_reasons), "estop_reasons": " | ".join(self.stop_reasons),
        "safety_v2_steps": int(getattr(self.env, "safety_v2_steps", 0)),
        "safety_v2_brake_steps": int(getattr(self.env, "safety_v2_brake_steps", 0)),
        "estop_then_target_collision": bool(self.stop_reasons) and hit_target,
        # encounter
        "first_engaged_cls": self.first_engaged_class or "never",
        "engaged_frames": self.engaged_steps,
        "p_port_sense": self.port_sense_steps / max(self.engaged_steps, 1),
        "ever_port_sense_non_overtaking": self.port_sense_steps > 0,
        "r_path_max": self.max_path_rate,
        # metrics of the results table
        "completion_time_s": self.steps * dt,
        "min_speed": float(np.min(self.speeds)),
        "path_length_m": path_length,
        "path_efficiency": path_length / reference_length if reference_length > 1e-6 else float("nan"),
        "min_obstacle_clearance": _finite(self.obstacle_clearance),
        "min_boundary_clearance": _finite(self.boundary_clearance),
        "mean_abs_rudder_rate": (float(np.mean(np.abs(np.diff(rudder * metrics.MAX_RUD_ANGLE)))) / dt
                                 if len(rudder) > 1 else 0.0),
        "rudder_saturation_fraction": float(np.mean(np.abs(rudder) >= metrics.SATURATION_THRESHOLD)),
        "control_effort": float(np.sum(np.square(self.rudder)) * dt),
        # target ship; the intrusion is a fraction of the domain radius
        "min_target_clearance": _finite(self.target_clearance),
        "domain_intrusion_max": self.domain_intrusion,
        "domain_time_s": self.domain_steps * dt,
        "colregs_violation_time_s": self.violation_steps * dt,
        # reward terms
        **{f"reward_int_{name}": self.reward_sum[name]
           for name in (*REWARD_TERMS, "terminal", "intervention")},
        **{f"reward_active_{name}": self.reward_steps[name] for name in REWARD_TERMS},
    }
```

</details>

### 3.3 The pool

<a id="common._init_worker"></a>

#### `_init_worker()`

Prepare one process of the pool: environment and model.

```python
_init_worker(model_path, overrides=None) -> None
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_path` | `Optional[str]` |  | file of the trained policy (`.zip`) |
| `overrides` | `Optional[Dict]` | `None` | values to set in `constants` in every process, by name |

**How it works**

Each worker process holds one environment and the model, limited to one PyTorch thread. `overrides`
set `constants` values in every worker, for A/B switches such as the safety layer. A run trained with
run-time switches is evaluated with them.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L169"><code>static_dynamic_obstacles/tools/tiers/common.py</code></a>, lines 169–186 (18 lines)</summary>

```python
def _init_worker(model_path: Optional[str], overrides: Optional[Dict] = None) -> None:
    torch.set_num_threads(1)
    overrides = overrides or {}
    for name, value in overrides.items():
        setattr(cfg, name, value)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    env = ASVLidarEnv(render_mode=None)
    # These two are defaults of the constructor, bound when the module was imported.
    if "EMERGENCY_STOP_ENABLED" in overrides:
        env.estop_enabled = bool(overrides["EMERGENCY_STOP_ENABLED"])
    if "LOW_SPEED_START_FRAC" in overrides:
        env.low_speed_start_frac = float(overrides["LOW_SPEED_START_FRAC"])
    _WORKER.update(env=env, model=load_model(model_path) if model_path else None)
    config = Path(model_path).parent / "config.json" if model_path else None
    if config is not None and config.exists():
        # Switches that the run was trained with
        for name, value in (json.loads(config.read_text()).get("constant_overrides") or {}).items():
            setattr(cfg, name, value)
```

</details>

<a id="common.load_model"></a>

#### `load_model()`

A saved policy, loaded with the learner that its run recorded.

```python
load_model(model_path)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `model_path` | file of the trained policy (`.zip`) |

**Returns** the model

**How it works**

Loads a model with the learner its run recorded.

**Used by** [`_init_worker`](#common._init_worker)

<sub>Source: [`static_dynamic_obstacles/tools/tiers/common.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L133), lines 133–137</sub>

```python
def load_model(model_path):
    """A saved policy, loaded with the learner that its run recorded."""
    config = Path(model_path).parent / "config.json"
    algo = json.loads(config.read_text()).get("algo", "ppo") if config.exists() else "ppo"
    return tf.ALGORITHMS[algo].load(str(model_path), device="cpu")
```

<a id="common.run_pool"></a>

#### `run_pool()`

Run jobs (scenario, seed, policy, obstacles, extra columns) and return their rows.

```python
run_pool(jobs, model_path=None, processes=None, overrides=None) -> List[Dict]
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `jobs` | `List` |  | one tuple per episode: scenario, seed, policy, number of panels, extra columns |
| `model_path` | `Optional[str]` | `None` | file of the trained policy (`.zip`) |
| `processes` | `int` | `None` | number of parallel processes |
| `overrides` | `Optional[Dict]` | `None` | values to set in `constants` in every process, by name |

**Returns** `List[Dict]`

**How it works**

Runs the episode jobs in a process pool, one episode per task, results in job order.

<sub>Source: [`static_dynamic_obstacles/tools/tiers/common.py`](../asv-lidar/static_dynamic_obstacles/tools/tiers/common.py#L198), lines 198–208</sub>

```python
def run_pool(jobs: List, model_path: Optional[str] = None, processes: int = None,
             overrides: Optional[Dict] = None) -> List[Dict]:
    """Run jobs (scenario, seed, policy, obstacles, extra columns) and return their rows.

    `overrides` sets names of `constants` in every worker.
    """
    processes = processes or max(1, min(10, (os.cpu_count() or 2) - 2))
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    with ProcessPoolExecutor(max_workers=processes, initializer=_init_worker,
                             initargs=(str(model_path) if model_path else None, overrides)) as pool:
        return list(pool.map(_job, jobs, chunksize=1))
```

---

## 4. Clearance geometry and summary statistics (`metrics.py`)

The environment does not report true clearances: the nearest value it exports is a LiDAR beam range,
measured from a sensor 0.86 m ahead of the vessel origin, which on a spot check read 0.52 m where the
hull was 0.09 m from the panel. The clearances are therefore computed exactly from the polygons.

<a id="metrics._point_segment_distances"></a>

### `_point_segment_distances()`

Distances from each point to each segment. points (n,2), segs (m,2).

```python
_point_segment_distances(points, seg_a, seg_b) -> np.ndarray
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `points` | `np.ndarray` | the points, (n, 2) [m] |
| `seg_a` | `np.ndarray` | start of every segment, (m, 2) [m] |
| `seg_b` | `np.ndarray` | end of every segment, (m, 2) [m] |

**Returns** `np.ndarray` – the distances, (n, m) [m]

**How it works**

The distance from every point to every segment, vectorised. With $a, b$ a segment's ends and $p$ a
point, the closest point is $a + t(b-a)$ with
$t = \operatorname{clip}\!\left(\frac{(p-a)\cdot(b-a)}{\lVert b-a\rVert^2}, 0, 1\right)$.

**Used by** [`polygon_distance`](#metrics.polygon_distance)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/metrics.py#L23"><code>static_dynamic_obstacles/src/metrics.py</code></a>, lines 23–36 (14 lines)</summary>

```python
def _point_segment_distances(points: np.ndarray, seg_a: np.ndarray,
                             seg_b: np.ndarray) -> np.ndarray:
    """Distances from each point to each segment.  points (n,2), segs (m,2)."""
    p = points[:, None, :]                      # (n, 1, 2)
    a = seg_a[None, :, :]                       # (1, m, 2)
    b = seg_b[None, :, :]
    ab = b - a
    denom = np.einsum("ijk,ijk->ij", ab, ab)
    t = np.where(denom > 1e-12,
                 np.einsum("ijk,ijk->ij", p - a, ab) / np.maximum(denom, 1e-12),
                 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, :, None] * ab
    return np.linalg.norm(p - closest, axis=2)
```

</details>

<a id="metrics.polygon_distance"></a>

### `polygon_distance()`

Exact minimum distance between two convex polygons; 0.0 if they overlap.

```python
polygon_distance(poly_a, poly_b) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `poly_a` | `Sequence` | corners of the first polygon (x, y) [m] |
| `poly_b` | `Sequence` | corners of the second polygon (x, y) [m] |

**Returns** `float`

**Example**

```python
>>> polygon_distance([(0, 0), (1, 0), (1, 1), (0, 1)], [(3, 0), (4, 0), (4, 1), (3, 1)])
2.0
```

**How it works**

For two convex polygons that do not overlap, the minimum distance is attained between a vertex of one
and an edge of the other, so the smallest vertex-to-edge distance in both directions is exact. Overlap
gives 0.

**Used by** [`min_obstacle_clearance`](#metrics.min_obstacle_clearance), [`episode_record.EpisodeRecord._add_clearances`](#episode_record.EpisodeRecord._add_clearances), [`trial_metrics.target_metrics`](field_trial_analysis.md#trial_metrics.target_metrics)

<sub>Source: [`static_dynamic_obstacles/src/metrics.py`](../asv-lidar/static_dynamic_obstacles/src/metrics.py#L39), lines 39–47</sub>

```python
def polygon_distance(poly_a: Sequence, poly_b: Sequence) -> float:
    """Exact minimum distance between two convex polygons; 0.0 if they overlap."""
    if polygons_overlap(list(poly_a), list(poly_b)):
        return 0.0
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    d1 = _point_segment_distances(a, b, np.roll(b, -1, axis=0))
    d2 = _point_segment_distances(b, a, np.roll(a, -1, axis=0))
    return float(min(d1.min(), d2.min()))
```

**`min_obstacle_clearance` and `lateral_border_clearance`**

The hull's distance to the nearer side wall. The all-wall clearance is dominated by the start pose
(the start line is 2 m from the end wall), so the lateral component is the one that measures corridor
keeping.

<a id="metrics.min_obstacle_clearance"></a>

### `min_obstacle_clearance()`

Smallest hull-to-obstacle surface distance, or NaN when there are none.

```python
min_obstacle_clearance(hull, obstacles) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `hull` | `Sequence` | corners of the own hull, (x, y) [m] |
| `obstacles` | `Sequence` | static obstacles, each a list of corners (x, y) [m] |

**Returns** `float`

**Used by** `EpisodeRecorder.observe`, [`episode_record.EpisodeRecord._add_clearances`](#episode_record.EpisodeRecord._add_clearances), [`trial_metrics.run_metrics`](field_trial_analysis.md#trial_metrics.run_metrics)

<sub>Source: [`static_dynamic_obstacles/src/metrics.py`](../asv-lidar/static_dynamic_obstacles/src/metrics.py#L50), lines 50–54</sub>

```python
def min_obstacle_clearance(hull: Sequence, obstacles: Sequence) -> float:
    """Smallest hull-to-obstacle surface distance, or NaN when there are none."""
    if not obstacles:
        return float("nan")
    return min(polygon_distance(hull, obs) for obs in obstacles)
```

<a id="metrics.lateral_border_clearance"></a>

### `lateral_border_clearance()`

Distance from the hull to the nearer side wall [m].

```python
lateral_border_clearance(hull, bounds) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `hull` | `Sequence` | corners of the own hull, (x, y) [m] |
| `bounds` |  | x of the left and of the right wall [m] |

**Returns** `float`

**Example**

```python
>>> lateral_border_clearance([(4.0, 0), (5.0, 0), (5.0, 1), (4.0, 1)], (0.0, 10.0))
4.0
```

**Used by** `EpisodeRecorder.observe`

<sub>Source: [`static_dynamic_obstacles/src/metrics.py`](../asv-lidar/static_dynamic_obstacles/src/metrics.py#L57), lines 57–64</sub>

```python
def lateral_border_clearance(hull: Sequence, bounds) -> float:
    """Distance from the hull to the nearer side wall [m].

    The end walls are left out, because the start position alone would fix their distance.
    """
    xs = [p[0] for p in hull]
    lo, hi = (0.0, float(bounds)) if np.isscalar(bounds) else bounds
    return float(min(min(xs) - lo, hi - max(xs)))
```

<a id="metrics.iqm"></a>

### `iqm()`

Interquartile mean: mean of the middle 50 % of the data.

```python
iqm(values) -> float
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `values` | `np.ndarray` | the data; missing values are dropped |

**Returns** `float`

**How it works**

The interquartile mean: the mean of the values between the 25th and 75th percentiles, robust to a few
extreme episodes.

**Used by** `summarise`, `static_eval_report.boot_iqm`, `static_eval_report.row`, `static_eval_report.figure`, `static_eval_report.path_offset`

<sub>Source: [`static_dynamic_obstacles/src/metrics.py`](../asv-lidar/static_dynamic_obstacles/src/metrics.py#L215), lines 215–225</sub>

```python
def iqm(values: np.ndarray) -> float:
    """Interquartile mean: mean of the middle 50 % of the data."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    if v.size < 4:
        return float(np.mean(v))
    lo, hi = np.percentile(v, [25.0, 75.0])
    middle = v[(v >= lo) & (v <= hi)]
    return float(np.mean(middle)) if middle.size else float(np.mean(v))
```

<a id="metrics.stratified_bootstrap_ci"></a>

### `stratified_bootstrap_ci()`

Percentile bootstrap interval, resampled within the groups of equal obstacle count.

```python
stratified_bootstrap_ci(values, strata, statistic=np.mean, n_boot=10000, alpha=0.05, rng=None)
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `values` | `np.ndarray` |  | one value per episode |
| `strata` | `np.ndarray` |  | group of every episode |
| `statistic` |  | `np.mean` | what to estimate, the mean by default |
| `n_boot` | `int` | `10000` | number of resamples |
| `alpha` | `float` | `0.05` | 1 minus the confidence level |
| `rng` | `Optional[np.random.Generator]` | `None` | random number generator (`numpy.random.Generator`) |

**Returns** the lower and the upper limit

**How it works**

A percentile bootstrap confidence interval: the statistic is recomputed on 10,000 resamples, each drawn
with replacement **within each stratum** (obstacle count), and the 2.5th and 97.5th percentiles are
returned. Resampling within strata keeps the set's design, since difficulty varies with obstacle count.

`EpisodeRecorder` and `summarise` are the per-episode recorder and per-method summary of the Paper 2
comparison; the Paper 3 runner (section 3) uses the same definitions through the functions above.

**Used by** `summarise`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/metrics.py#L228"><code>static_dynamic_obstacles/src/metrics.py</code></a>, lines 228–249 (22 lines)</summary>

```python
def stratified_bootstrap_ci(values: np.ndarray, strata: np.ndarray,
                            statistic=np.mean, n_boot: int = 10_000,
                            alpha: float = 0.05,
                            rng: Optional[np.random.Generator] = None):
    """Percentile bootstrap interval, resampled within the groups of equal obstacle count."""
    rng = np.random.default_rng(12345) if rng is None else rng
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(strata)
    keep = np.isfinite(v)
    v, s = v[keep], s[keep]
    if v.size == 0:
        return float("nan"), float("nan")

    groups = [np.flatnonzero(s == g) for g in np.unique(s)]
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picks = np.concatenate([
            g[rng.integers(0, g.size, g.size)] for g in groups if g.size
        ])
        stats[b] = statistic(v[picks])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
```

</details>

---

## 5. The published field layouts (`paper2_set.py`)

The three layouts of the published field trials, measured from the published figure (calibrated on the
10 × 25 m workspace, ±0.02 m) and rounded to 0.1 m. Each has a leg from $y = 2$ to $y = 22$ m and three
1 m square panels. L1 is straight; L2 and L3 are slanted by 14°.

| Layout | Leg | Panel centres (m) |
| --- | --- | --- |
| L1 | (5, 2) → (5, 22) | (5.0, 8.0), (7.2, 15.7), (2.0, 16.5) |
| L2 | (3, 2) → (8, 22) | (2.0, 8.5), (7.2, 9.3), (6.0, 17.0) |
| L3 | (7, 2) → (2, 22) | (1.5, 8.5), (6.5, 8.5), (5.0, 17.0) |

`ENCOUNTERS` maps the five codes (HO, CRP, CRS, OT, BO) to the generator's class and crossing side.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L35"><code>static_dynamic_obstacles/src/paper2_set.py</code></a>, lines 35–63 (29 lines)</summary>

```python
LAYOUTS: Dict[str, dict] = {
    "L1": {"name": "Scenario 1 (straight)", "start": (5.0, 2.0), "goal": (5.0, 22.0),
           "panels": [(5.0, 8.0), (7.2, 15.7), (2.0, 16.5)]},
    "L2": {"name": "Scenario 2 (slanted, left to right)", "start": (3.0, 2.0), "goal": (8.0, 22.0),
           "panels": [(2.0, 8.5), (7.2, 9.3), (6.0, 17.0)]},
    "L3": {"name": "Scenario 3 (slanted, right to left)", "start": (7.0, 2.0), "goal": (2.0, 22.0),
           "panels": [(1.5, 8.5), (6.5, 8.5), (5.0, 17.0)]},
}
PANEL_SIZE_M = 1.0

# Encounter code -> (generator class, crossing side).
ENCOUNTERS: Dict[str, Tuple[str, Optional[str]]] = {
    "HO": ("head_on", None),
    "CRP": ("crossing", "port"),
    "CRS": ("crossing", "starboard"),
    "OT": ("overtaking", None),
    "BO": ("being_overtaken", None),
}
SPEEDS = ("FIX", "VAR")
PER_CELL = 20
NO_TARGET_EPISODES = 10

# Seeds.  Generator seeds from 310,000: a gap no namespace uses (training
# 0-99,999, development 200 k, frozen 300,000-309,999, studies 400 k and 500 k),
# 2,000 per cell (the field rules reject most draws).  Episode (environment)
# seeds from 470,000 + index; a VAR twin runs on its FIX twin's.
SEED_BASE = 310_000
SEEDS_PER_CELL = 2000
EPISODE_SEED_BASE = 470_000
```

</details>

**`panel_polygons` and `stop_box`**

**The field rules.** A target scenario must be one a second model vessel can actually sail in the
basin:

- the target hull starts at least the wall margin inside the walls;
- it holds **one heading** for the whole run;
- it stops short of the wall (the stop box), and the encounter is over a set time before it does;
- its speed, and a varying-speed twin's final speed, lie in 0.20–1.10 m/s.

<a id="paper2_set.panel_polygons"></a>

### `panel_polygons()`

The three panels of a published layout as squares.

```python
panel_polygons(layout) -> List[List[Tuple[float, float]]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `layout` | `str` | name of a panel layout |

**Returns** `List[List[Tuple[float, float]]]`

**Used by** `field_test_cases.panels`, `_flags`, [`p3_bridge.layout_scenario`](field_trials_bridge.md#p3_bridge.layout_scenario)

<sub>Source: [`static_dynamic_obstacles/src/paper2_set.py`](../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L66), lines 66–69</sub>

```python
def panel_polygons(layout: str) -> List[List[Tuple[float, float]]]:
    h = 0.5 * PANEL_SIZE_M
    return [[(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
            for x, y in LAYOUTS[layout]["panels"]]
```

<a id="paper2_set.stop_box"></a>

### `stop_box()`

The box the target's hull must stay inside: the basin less the wall margin.

```python
stop_box() -> List[float]
```

**Returns** `List[float]`

**Used by** [`field_test_cases.flags_for`](#field_test_cases.flags_for), [`field_training._straight_clearance`](rl_policy_training.md#field_training._straight_clearance), [`field_training._inside_box`](rl_policy_training.md#field_training._inside_box), [`field_training.sample`](rl_policy_training.md#field_training.sample), `build` and 1 more

<sub>Source: [`static_dynamic_obstacles/src/paper2_set.py`](../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L109), lines 109–112</sub>

```python
def stop_box() -> List[float]:
    """The box the target's hull must stay inside: the basin less the wall margin."""
    m = ct.FIELD_WALL_MARGIN_M
    return [m, cfg.MAP_WIDTH - m, m, cfg.MAP_HEIGHT - m]
```

<a id="paper2_set.nominal_check"></a>

### `nominal_check()`

The target's nominal run (own ship holding the leg at cruise): closest approach of its hull to a panel, how far its heading turns, when it stops at the wall (None if it never does), and the nominal CPA time.

```python
nominal_check(env, built, episode_seed) -> dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `built` |  | the generated episode (`Scenario`) |
| `episode_seed` | `int` | seed given to `env.reset()` |

**Returns** `dict`

**How it works**

Runs the scenario once with the own ship holding its leg at cruise (`nominal_encounter`) and returns the
target hull's closest approach to a panel, how far its heading turned, when it stopped at the wall, and
the time of the closest point of approach.

**Used by** `build`, `field_suite.nominal_check`, `test_set_builder._paper2_cell`, `test_set_builder._layout_episode`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L115"><code>static_dynamic_obstacles/src/paper2_set.py</code></a>, lines 115–131 (17 lines)</summary>

```python
def nominal_check(env, built, episode_seed: int) -> dict:
    """The target's nominal run (own ship holding the leg at cruise): closest
    approach of its hull to a panel, how far its heading turns, when it stops at
    the wall (None if it never does), and the nominal CPA time."""
    env.reset(seed=episode_seed, options={"generated": built})
    nominal = nominal_encounter(env)
    track = nominal["target"]
    if not len(track):
        return {"clearance": np.inf, "turned": 0.0, "t_stop": None, "cpa_t": None}
    every = max(1, int(round(0.5 / nominal["dt"])))
    panels = [np.asarray(p) for p in env.obstacles]
    clearance = min(polygon_distance(tgt.hull_polygon(*track[k]), p)
                    for k in range(0, len(track), every) for p in panels)
    moved = np.hypot(np.diff(track[:, 0]), np.diff(track[:, 1])) > 1e-9
    t_stop = None if moved.all() else float(np.argmin(moved) * nominal["dt"])
    return {"clearance": clearance, "turned": nominal["turned_deg"], "t_stop": t_stop,
            "cpa_t": nominal.get("cpa_t")}
```

</details>

<a id="paper2_set.field_feasible"></a>

### `field_feasible()`

The field rules on one nominal run (see the module docstring).

```python
field_feasible(check) -> bool
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `check` | `dict` | the result of `nominal_check()` |

**Returns** `bool`

**How it works**

Applies the field rules to that run: panel clearance, heading change, and the stop after the encounter.

**Used by** `build`, `field_suite.search_cell`, `field_suite_repick.evaluate`, `test_set_builder._paper2_cell`, `test_set_builder._layout_episode`

<sub>Source: [`static_dynamic_obstacles/src/paper2_set.py`](../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L134), lines 134–140</sub>

```python
def field_feasible(check: dict) -> bool:
    """The field rules on one nominal run (see the module docstring)."""
    if check["clearance"] < ct.TARGET_PANEL_CLEARANCE_M or check["turned"] > ct.FIELD_MAX_TURN_DEG:
        return False
    if check["t_stop"] is not None and check["t_stop"] < check["cpa_t"] + ct.FIELD_POST_CPA_S:
        return False
    return True
```

<a id="paper2_set.speed_profile"></a>

### `speed_profile()`

The `T-VS` twin's single speed change: at a random fraction of the drawn TCPA, to a slower or a faster speed (even odds), ramped at the model vessel's acceleration, the final speed kept inside `FIELD_TARGET_SPEED_RANGE` (the other direction if one does not fit; None if neither does).

```python
speed_profile(built, seed) -> Optional[List[float]]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` | `scn.Scenario` | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |

**Returns** `Optional[List[float]]`

**How it works**

The varying-speed twin's single speed change: at a random fraction of the drawn TCPA, to a slower or
faster speed (even odds, the other direction if one does not fit the field range), ramped at the model
vessel's acceleration. It depends only on the scenario's seed, so the twin is reproducible.

**Used by** [`field_training.sample`](rl_policy_training.md#field_training.sample), [`varying_twin`](#paper2_set.varying_twin)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L151"><code>static_dynamic_obstacles/src/paper2_set.py</code></a>, lines 151–169 (19 lines)</summary>

```python
def speed_profile(built: scn.Scenario, seed: int) -> Optional[List[float]]:
    """The `T-VS` twin's single speed change: at a random fraction of the drawn
    TCPA, to a slower or a faster speed (even odds), ramped at the model
    vessel's acceleration, the final speed kept inside
    `FIELD_TARGET_SPEED_RANGE` (the other direction if one does not fit; None if
    neither does).  A pure function of the scenario's seed."""
    rng = np.random.default_rng(int(seed) + 17)
    t_change = float(rng.uniform(*ct.TARGET_VS_CHANGE_FRAC)) * max(float(built.tcpa_s), 1.0)
    v0 = float(built.target_speed)
    lo, hi = (v / v0 for v in ct.FIELD_TARGET_SPEED_RANGE)
    bands = [ct.TARGET_VS_SLOW_FACTOR, ct.TARGET_VS_FAST_FACTOR]
    if rng.uniform() >= 0.5:
        bands.reverse()
    u = float(rng.uniform())
    for a, b in bands:
        a, b = max(a, lo), min(b, hi)
        if a <= b:
            return [t_change, (a + u * (b - a)) * v0, float(ct.TARGET_VS_ACCEL_MPS2)]
    return None
```

</details>

<a id="paper2_set.varying_twin"></a>

### `varying_twin()`

The same scenario with a target that changes speed once.

```python
varying_twin(built, seed) -> Optional[scn.Scenario]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `built` | `scn.Scenario` | the generated episode (`Scenario`) |
| `seed` | `int` | seed of the random numbers |

**Returns** `Optional[scn.Scenario]`

**How it works**

The same scenario with the speed profile: only the target's speed differs, so the pair isolates its
effect.

**Used by** `build`, `test_set_builder._paper2_cell`, `test_set_builder._layout_episode`

<sub>Source: [`static_dynamic_obstacles/src/paper2_set.py`](../asv-lidar/static_dynamic_obstacles/src/paper2_set.py#L172), lines 172–180</sub>

```python
def varying_twin(built: scn.Scenario, seed: int) -> Optional[scn.Scenario]:
    profile = speed_profile(built, seed)
    if profile is None:
        return None
    twin = copy.deepcopy(built)
    twin.target_behaviour = tgt.T_VS
    twin.flags = dict(twin.flags, speed_profile=profile)
    twin.case_id = built.case_id.replace("-FIX-", "-VAR-")
    return twin
```

---

## 6. The field test suite (`field_test_cases.py`, `field_suite.py`)

The suite is what is run on the water: 15 named cases, three modes × the five encounters.

| Mode | Static scene |
| --- | --- |
| `easy` | open basin, straight leg (5, 2) → (5, 22), no panels |
| `medium` | layout L1 |
| `hard` | layout L2 or L3 (stated per case) |

| Number | Encounter | Own ship's obligation |
| --- | --- | --- |
| 1 | head-on | Rule 14: both alter to starboard |
| 2 | crossing, target to starboard | Rules 15 and 16: give way |
| 3 | crossing, target to port | Rule 17: stand on |
| 4 | overtaking | Rule 13: the own ship overtakes a slower target |
| 5 | being overtaken | Rule 13: a faster target overtakes; the own ship stands on |

So `easy_1` is the open-basin head-on, and `hard_3` the crossing from port on L2 or L3.

### 6.1 Building a case

The modes, encounter numbering, layouts per mode, the open leg, the L1 being-overtaken start fix (the
default start would place the own ship on the (5, 8) panel), and the generator stage and seed namespace.

<sub>Source: [`static_dynamic_obstacles/src/field_test_cases.py`](../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L57), lines 57–68</sub>

```python
MODES = ("easy", "medium", "hard")
ENCOUNTERS = {1: "HO", 2: "CRS", 3: "CRP", 4: "OT", 5: "BO"}            # number -> paper2_set code
ENCOUNTER_NAMES = {"HO": "head-on", "CRS": "crossing, target to starboard (give way)",
                   "CRP": "crossing, target to port (stand on)", "OT": "overtaking",
                   "BO": "being overtaken (stand on)"}
MODE_LAYOUTS = {"easy": ("OPEN",), "medium": ("L1",), "hard": ("L2", "L3")}
OPEN_LEG = ((5.0, 2.0), (5.0, 22.0))
# Test set v2's fix (tools/tiers/test_set.py CELL_FIXES): on L1 a being-overtaken own ship
# would otherwise start on the (5, 8) panel.
CELL_FIXES = {("L1", "BO"): {"own_start_s": 8.0}}
GENERATOR_STAGE = 5
GENERATOR_NAMESPACE = "frozen_eval"
```

<a id="field_test_cases.flags_for"></a>

#### `flags_for()`

The generator flags of a case: the leg, the panels, the field stop box, the crossing side.

```python
flags_for(layout, code) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `layout` | `str` | name of a panel layout |
| `code` | `str` | encounter code, a key of `ENCOUNTERS` |

**Returns** `Dict`

**How it works**

The generator flags of a case: the leg, the panels as fixed obstacles, the target stop box, the
start fix where it applies, and the crossing side.

**Used by** [`build`](#field_test_cases.build)

<sub>Source: [`static_dynamic_obstacles/src/field_test_cases.py`](../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L87), lines 87–97</sub>

```python
def flags_for(layout: str, code: str) -> Dict:
    """The generator flags of a case: the leg, the panels, the field stop box, the crossing side."""
    side = p2.ENCOUNTERS[code][1]
    start, goal = leg(layout)
    flags = {"basin_leg": [list(start), list(goal)], "set": "field_suite", "layout": layout,
             "target_stop_box": p2.stop_box(), **CELL_FIXES.get((layout, code), {})}
    if layout != "OPEN":
        flags["fixed_obstacles"] = [[list(p) for p in poly] for poly in panels(layout)]
    if side:
        flags["side"] = side
    return flags
```

<a id="field_test_cases.build"></a>

#### `build()`

The scenario generator's draw for a case (None if the draw caps out).

```python
build(name, layout, code, generator_seed) -> Optional[scn.Scenario]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | name of the case |
| `layout` | `str` | name of a panel layout |
| `code` | `str` | encounter code, a key of `ENCOUNTERS` |
| `generator_seed` | `int` | seed of the scenario generator |

**Returns** `Optional[scn.Scenario]`

**How it works**

The generator's draw for a case, a constant-velocity target on the fixed layout. The same call builds
the candidates during the search and the cases here, so a case is rebuilt exactly.

**Used by** `TestCase.scenario`, `field_suite.search_cell`, `field_suite.write`, `field_suite_repick.evaluate`, `field_suite_repick.write`

<sub>Source: [`static_dynamic_obstacles/src/field_test_cases.py`](../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L100), lines 100–111</sub>

```python
def build(name: str, layout: str, code: str, generator_seed: int) -> Optional[scn.Scenario]:
    """The scenario generator's draw for a case (None if the draw caps out).

    The same call builds the candidates (`tools/tiers/field_suite.py`) and the cases here, so a
    case is rebuilt exactly; `TestCase.scenario` checks the result against the recorded digest.
    """
    generator = scn.ScenarioGenerator(stage=GENERATOR_STAGE, seed_namespace=GENERATOR_NAMESPACE)
    built = generator.sample(int(generator_seed), case_id=name, encounter_class=p2.ENCOUNTERS[code][0],
                             behaviour=tgt.T_CV, geometry_mode="basin", flags=flags_for(layout, code))
    if built is not None and layout == "OPEN":
        built.n_obstacles, built.obstacles = 0, ()       # the open basin: no drawn clutter either
    return built
```

### 6.2 The case records

Each record holds:

- **the draw**: layout, encounter, generator seed, episode seed and the scenario digest;
- **the field set-up**: the own ship's position and heading at $t = 0$ (at cruise), the target's start,
  heading and speed, and the predicted TCPA and DCPA, with times counted from the moment the own ship
  passes `own_at_t0`;
- **the simulated verification** of the deployed policy: `nominal` (identified plant, over 10
  sensor-noise seeds), `robust` (randomised plant, start and target launch perturbed), whether the
  nominal run meets the rule conditions of the COLREGs check, its duration and closest target range.

The records are written by `field_suite.py --write` between the `BEGIN CASES` and `END CASES` markers.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L114"><code>static_dynamic_obstacles/src/field_test_cases.py</code></a>, lines 114–140 (27 lines)</summary>

```python
# --- The cases (written by tools/tiers/field_suite.py --write; do not edit by hand) ----------
# The cases, written by tools/tiers/field_suite.py --write; do not edit by hand.
#
# Each holds the draw (layout, encounter, seeds, digest), the set-up in the field, and the simulated
# results of the deployed policy: `nominal` on the identified vessel model, `robust` with a
# randomised model and perturbed starts.
# BEGIN CASES
CASES: Dict[str, Dict] = {
    "easy_1": {
        "mode": "easy",
        "encounter": "HO",
        "layout": "OPEN",
        "generator_seed": 860000,
        "episode_seed": 880000,
        "digest": "db6073c07b0e833001dd29c661bed8bb67621bde96db114b7a81baae8f255619",
        "own_at_t0": [5.0, 2.0],
        "own_heading_deg": 0.0,
        "target_start": [4.69, 16.01],
        "target_heading_deg": 181.1,
        "target_speed_mps": 0.57,
        "tcpa_s": 12.4,
        "dcpa_m": 0.45,
        "nominal": "10/10",
        "robust": "10/10",
        "rule_conditions_met": True,
        "nominal_time_s": 24.5,
        "nominal_min_target_range_m": 1.17},
```

</details>

### 6.3 The selection (`field_suite.py`)

Each cell draws candidates under the field rules and the test set's start check (own hull 0.30 m clear
of every panel), from its own seed block. A candidate is kept when the deployed policy reaches the goal
on the identified plant on every nominal seed. The **robust** score repeats the case with the plant
drawn from the training randomisation, the start heading and lateral position perturbed and the target
launched early or late, the set-up errors of the field. Per case the selection takes the most robust
kept candidate, then one whose nominal run meets the rule conditions, then the smallest drawn DCPA, the
encounter that most needs a manoeuvre.

### 6.4 Access

<a id="field_test_cases.TestCase"></a>

#### `class TestCase`

The field test cases, loadable by name (the interface of the July bridge's `test_run.TestCase`).

**Methods**

| Name | Purpose |
| --- | --- |
| `position` | Start and goal of the leg: sx, sy, gx, gy. |
| `obstacles` | The panel polygons (1 m squares; none in the easy mode). |
| `scenario` | The simulator scenario and its episode seed, rebuilt and checked against the record. |
| `field_sheet` | What the field crew sets up for the case. |

**How it works**

The interface the field bridge reads (the same as the July bridge's `TestCase`): the case names by mode,
the leg, the panels, the target, the scenario with its episode seed (rebuilt and checked against the
recorded digest, so a changed generator or constant is detected), and the **field sheet**: what the
crew sets up for the run (leg, panel centres, own ship and target starts, target heading and speed, the
wall margin at which the target stops, and the closest-approach time).

**Used by** [`simulate`](#field_test_cases.simulate), `main`, `setups._field_setup`, [`setups.suite`](#setups.suite), `p3_target_hull_study.logs` and 4 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L411"><code>static_dynamic_obstacles/src/field_test_cases.py</code></a>, lines 411–456 (46 lines)</summary>

```python
class TestCase:
    """The field test cases, loadable by name (the interface of the July bridge's `test_run.TestCase`)."""

    def names(self, mode: Optional[str] = None) -> List[str]:
        return [n for n in CASES if mode is None or n.startswith(mode + "_")]

    def info(self, name: str) -> Dict:
        if name not in CASES:
            raise KeyError(f"{name}: not a field test case ({', '.join(CASES) or 'none written yet'})")
        return CASES[name]

    def position(self, name: str) -> Tuple[float, float, float, float]:
        """Start and goal of the leg: sx, sy, gx, gy."""
        (sx, sy), (gx, gy) = leg(self.info(name)["layout"])
        return sx, sy, gx, gy

    def obstacles(self, name: str) -> List[List[Tuple[float, float]]]:
        """The panel polygons (1 m squares; none in the easy mode)."""
        return panels(self.info(name)["layout"])

    def target(self, name: str) -> Dict:
        c = self.info(name)
        return {"start": tuple(c["target_start"]), "heading_deg": c["target_heading_deg"],
                "speed_mps": c["target_speed_mps"]}

    def scenario(self, name: str) -> Tuple[scn.Scenario, int]:
        """The simulator scenario and its episode seed, rebuilt and checked against the record."""
        c = self.info(name)
        built = build(name, c["layout"], c["encounter"], c["generator_seed"])
        if built is None or built.digest() != c["digest"]:
            raise ValueError(f"{name}: the rebuilt scenario differs from the recorded one "
                             "(the generator or a constant changed since the suite was built)")
        return built, int(c["episode_seed"])

    def field_sheet(self, name: str) -> Dict:
        """What the field crew sets up for the case."""
        c = self.info(name)
        sx, sy, gx, gy = self.position(name)
        return {"case": name, "mode": c["mode"], "encounter": ENCOUNTER_NAMES[c["encounter"]],
                "layout": c["layout"], "leg_start": (sx, sy), "leg_goal": (gx, gy),
                "panel_centres": [tuple(map(float, xy)) for xy in
                                  ([] if c["layout"] == "OPEN" else p2.LAYOUTS[c["layout"]]["panels"])],
                "own_at_t0": tuple(c["own_at_t0"]), "own_heading_deg": c["own_heading_deg"],
                "target_start": tuple(c["target_start"]), "target_heading_deg": c["target_heading_deg"],
                "target_speed_mps": c["target_speed_mps"], "target_stops_short_of_wall_m": ct.FIELD_WALL_MARGIN_M,
                "closest_approach_s": c["tcpa_s"], "note": c.get("note", "")}
```

</details>

<a id="field_test_cases.simulate"></a>

#### `simulate()`

One episode of a case with the deployed policy (deterministic actions), as the suite was verified: the identified plant unless `randomised`, the emergency stop of the environment off, the start at cruise.

```python
simulate(
    name, seed=None, randomised=False, render=False, model_path=DEFAULT_MODEL, model=None) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | `str` |  | name of the case |
| `seed` | `Optional[int]` | `None` | episode seed; None takes the case's own |
| `randomised` | `bool` | `False` | use a randomised vessel instead of the identified one |
| `render` | `bool` | `False` | open the window |
| `model_path` | `Path` | `DEFAULT_MODEL` | file of the trained policy (`.zip`) |
| `model` |  | `None` | trained policy (Stable-Baselines3 model) |

**Returns** `Dict`

**How it works**

One episode of a case with the deployed policy, as the suite was verified: identified plant (unless
`randomised`), the environment's emergency stop off, the start at cruise. `main()` lists the cases,
prints a field sheet, or simulates cases over several seeds (exit status 1 if any fails); without a case
name it simulates the case of its CONFIG section.

**Used by** `main`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/field_test_cases.py#L471"><code>static_dynamic_obstacles/src/field_test_cases.py</code></a>, lines 471–509 (39 lines)</summary>

```python
def simulate(name: str, *, seed: Optional[int] = None, randomised: bool = False, render: bool = False,
             model_path: Path = DEFAULT_MODEL, model=None) -> Dict:
    """One episode of a case with the deployed policy (deterministic actions), as the suite was
    verified: the identified plant unless `randomised`, the emergency stop of the environment
    off, the start at cruise.  Returns the outcome and a few metrics."""
    import train_formulation as tf              # here: they load PyTorch; the field scripts read the cases without it
    from env import ASVLidarEnv
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    if model is None:
        config = Path(model_path).parent / "config.json"
        algo = json.loads(config.read_text()).get("algo", "sac") if config.exists() else "sac"
        model = tf.ALGORITHMS[algo].load(str(model_path), device="cpu")
    built, episode_seed = TestCase().scenario(name)
    env = ASVLidarEnv(render_mode="human" if render else None, emergency_stop=False, low_speed_start_frac=0.0,
                      vessel_randomisation=cfg.VESSEL_RANDOMISATION_SCALE if randomised else None)
    actor = tf.EpisodeActor(model) if hasattr(tf, "EpisodeActor") else None
    obs, _ = env.reset(seed=episode_seed if seed is None else int(seed), options={"generated": copy.deepcopy(built)})
    outcome, steps, min_range = "timeout", 0, math.inf
    while True:
        if actor is not None:
            action = actor(obs)
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(np.asarray(action, dtype=np.float32).reshape(2))
        steps += 1
        if env.targets:
            t = env.targets[0]
            min_range = min(min_range, math.hypot(t.x - env.asv_x, t.y - env.asv_y))
        if render:
            env.render()
        if term or trunc:
            if info.get("collided"):
                outcome = f"collision:{info.get('collision_kind')}"
            elif info.get("reached_goal"):
                outcome = "goal"
            break
    env.close()
    return {"case": name, "seed": episode_seed if seed is None else int(seed), "outcome": outcome,
            "time_s": round(steps * cfg.UPDATE_RATE, 1), "min_target_range_m": round(min_range, 2)}
```

</details>

---

## 7. Set-ups by name (`setups.py`)

A **set-up** is everything `ASVLidarEnv.reset` needs to replay an episode: the scenario, the episode
seed, the class, a description, the set and the plant. Test-set episodes and field cases load through
the same format, so the simulator viewer (`test_asv.py`) and the field bridge
(`field_deployment/DYNAMIC/udp_live_p3.py --scenario`) read them the same way.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/setups.py#L1"><code>static_dynamic_obstacles/src/setups.py</code></a>, lines 1–35 (35 lines)</summary>

```python
"""Scenarios by name: one format for the test set and the field test cases.

A set-up holds what `ASVLidarEnv.reset` needs to replay an episode:

    {"id": "medium_2", "built": <scenario.Scenario>, "seed": 886037, "class": "crossing",
     "about": "field suite, medium, L1, crossing, target to starboard (give way)",
     "set": "field", "plant": "identified"}

    s = setups.load("easy_1")            # or setups.load("BAS-HO-CV-001")
    every = setups.suite("field")        # or setups.suite("test")
    env = ASVLidarEnv(render_mode=None, emergency_stop=False, **setups.env_kwargs(s))
    obs, _ = env.reset(seed=s["seed"], options={"generated": s["built"]})

`plant` is the vessel model: "randomised" for the test set, "identified" for the field cases.

Names: easy_1 to hard_5 (`field_test_cases.py`), and those of test set v4 such as BAS-HO-CV-001,
P2-L1-HO-FIX-03 or FS-CRP-FIX-002 (`results/test_set/v4/definition.csv`; a "TS4:" prefix is
accepted).  The validation set is handled in `test_asv.py`.
"""
from __future__ import annotations

import csv
import json
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional

import constants as cfg
import field_test_cases as ftc

ROOT = Path(__file__).resolve().parents[1]
TEST_SET_DIR = ROOT / "results" / "test_set" / "v4"
SETS = ("test", "field")
FIELD_NAME = re.compile(r"^(easy|medium|hard)_\d+$")
```

</details>

**`which` and `_test_set`**

Loads the built test set v4 and refuses it if its digest differs from the recorded definition.

<a id="setups.which"></a>

### `which()`

The set a name belongs to ("field" or "test"), or None if it names neither.

```python
which(ref) -> Optional[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ref` | `str` | name of a set-up: a field case such as `easy_1`, or a test-set ID |

**Returns** `Optional[str]`

**Used by** `udp_live_p3.main`

<sub>Source: [`static_dynamic_obstacles/src/setups.py`](../asv-lidar/static_dynamic_obstacles/src/setups.py#L41), lines 41–46</sub>

```python
def which(ref: str) -> Optional[str]:
    """The set a name belongs to ("field" or "test"), or None if it names neither."""
    ref = ref.strip()
    if FIELD_NAME.match(ref):
        return "field"
    return "test" if ref.split(":", 1)[-1] in _test_set() else None
```

<a id="setups._test_set"></a>

### `_test_set()`

Test set v4 as built (`tools/tiers/test_set.py build_v4`), checked against its manifest.

```python
_test_set() -> Dict[str, Dict]
```

**Returns** `Dict[str, Dict]`

**Raises** `ValueError`

**Used by** [`which`](#setups.which), [`load`](#setups.load), [`suite`](#setups.suite)

<sub>Source: [`static_dynamic_obstacles/src/setups.py`](../asv-lidar/static_dynamic_obstacles/src/setups.py#L49), lines 49–59</sub>

```python
def _test_set() -> Dict[str, Dict]:
    """Test set v4 as built (`tools/tiers/test_set.py build_v4`), checked against its manifest."""
    global _TEST
    if _TEST is None:
        with open(TEST_SET_DIR / "set_v4.0.pkl", "rb") as fh:
            kept, report = pickle.load(fh)
        meta = json.loads((TEST_SET_DIR / "definition.json").read_text())
        if report.get("manifest_digest") != meta.get("manifest_digest"):
            raise ValueError("results/test_set/v4/set_v4.0.pkl does not match definition.json")
        _TEST = {it["test_id"]: it for it in kept}
    return _TEST
```

<a id="setups.load"></a>

### `load()`

One set-up by name, checked against its record (digest).

```python
load(ref) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `ref` | `str` | name of a set-up: a field case such as `easy_1`, or a test-set ID |

**Returns** `Dict`

**Raises** `KeyError`, `ValueError`

**How it works**

One set-up by name: a field case (`easy_1` … `hard_5`) or a test-set identifier (an optional `TS4:`
prefix is accepted). A test episode whose cached scenario differs from the definition's digest is
refused.

**Used by** [`udp_live_p3.scenario_from_args`](field_trials_bridge.md#udp_live_p3.scenario_from_args), [`twin.bridge_scenario`](field_trial_analysis.md#twin.bridge_scenario)

<sub>Source: [`static_dynamic_obstacles/src/setups.py`](../asv-lidar/static_dynamic_obstacles/src/setups.py#L84), lines 84–95</sub>

```python
def load(ref: str) -> Dict:
    """One set-up by name, checked against its record (digest)."""
    ref = ref.strip()
    if FIELD_NAME.match(ref):
        return _field_setup(ref)
    test_id = ref.split(":", 1)[-1]
    item = _test_set().get(test_id)
    if item is None:
        raise KeyError(f"{ref}: not a field case (easy_1 ... hard_5) or a test set v4 ID")
    if item["built"].digest() != _test_digests().get(test_id):
        raise ValueError(f"{test_id}: the cached scenario does not match the set definition")
    return _test_setup(item)
```

**`suite` and `env_kwargs`**

The environment arguments for a plant: identified (no randomisation) or randomised (the training
scale).

<a id="setups.suite"></a>

### `suite()`

Every set-up of a set, in its own order.

```python
suite(name) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `name` | `str` | name of the case or of the set |

**Returns** `List[Dict]`

**Raises** `KeyError`

**Used by** [`test_asv.choose_episodes`](#test_asv.choose_episodes)

<sub>Source: [`static_dynamic_obstacles/src/setups.py`](../asv-lidar/static_dynamic_obstacles/src/setups.py#L98), lines 98–104</sub>

```python
def suite(name: str) -> List[Dict]:
    """Every set-up of a set, in its own order."""
    if name == "field":
        return [_field_setup(n) for n in ftc.TestCase().names()]
    if name == "test":
        return [_test_setup(it) for it in _test_set().values()]
    raise KeyError(f"{name}: one of {', '.join(SETS)}")
```

<a id="setups.env_kwargs"></a>

### `env_kwargs()`

`ASVLidarEnv` arguments for the set-up's plant ("identified" or "randomised"; `plant` overrides it).

```python
env_kwargs(setup, plant=None) -> Dict
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `setup` | `Dict` |  | a set-up from `load()` |
| `plant` | `Optional[str]` | `None` | `identified` or `randomised`; None keeps the set-up's own |

**Returns** `Dict`

**Raises** `ValueError`

**Used by** [`test_asv.vessel_model`](#test_asv.vessel_model)

<sub>Source: [`static_dynamic_obstacles/src/setups.py`](../asv-lidar/static_dynamic_obstacles/src/setups.py#L107), lines 107–115</sub>

```python
def env_kwargs(setup: Dict, plant: Optional[str] = None) -> Dict:
    """`ASVLidarEnv` arguments for the set-up's plant ("identified" or "randomised"; `plant`
    overrides it)."""
    plant = plant or setup["plant"]
    if plant == "identified":
        return {"vessel_randomisation": None}
    if plant == "randomised":
        return {"vessel_randomisation": cfg.VESSEL_RANDOMISATION_SCALE}
    raise ValueError(f"plant {plant!r}: identified or randomised")
```

---

## 8. Watching a policy (`test_asv.py`)

`test_asv.py` loads a policy and runs it on a chosen set in the window, optionally recording MP4. It
changes nothing on disk except the videos and the validation-set cache.

```bash
python src/test_asv.py                                  # the case and the choices of CONFIG
python src/test_asv.py easy_1 medium_2 hard_5
python src/test_asv.py --set test --encounter crossing --episodes 3
python src/test_asv.py BAS-CR-CV-003 --save-mp4 --headless
```

The usual choices are set once in the **CONFIG** section at the top of the script, with the allowed values
beside each name. They are the defaults of the options, so an option in the command replaces them for that
run only. The other scripts with options have the same section.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L63"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 63–86 (24 lines)</summary>

```python
# CONFIG: the choices of a run.  An option in the command replaces them for that run only.

# What to run
SCENARIO = "easy_1"     # field cases:  "easy_1" to "easy_5", "medium_1" to "medium_5", "hard_1" to "hard_5"
                        # test set:     "BAS-HO-CV-001", ... (results/test_set/v4/definition.csv)
                        # validation:   "DEV-HO-01", "DV3-CRP-CV-01", ...
                        # several:      ["easy_1", "hard_3"]
SCENARIO_SET = None     # None: run SCENARIO; or a whole set instead: "test", "field", "validation", "training"
ENCOUNTER = None        # with a set, only: "head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target"
EPISODES = None         # with a set, how many at random: a number; None: 1 (the field set: all 15)

# Which policy
ALGO = "sac"            # "sac", "ppo", "recurrent_ppo", "tqc"
SEED = 0                # 0, 1, 2 (deployed policy: "sac", 0)
MODEL = None            # None: the run of ALGO and SEED; or a run folder or .zip, used instead of them

# How to run it
SAFETY = "off"          # safety layer: "off", "on"
PLANT = "set"           # vessel model: "set" (the scenario set's own), "identified", "randomised"

# Window and video
HEADLESS = False        # True: no window
SAVE_MP4 = False        # True: results/videos/<run>_<case>.mp4; or a path ending in ".mp4"
FPS = None              # pictures per second: None (2, real time) or a number, e.g. 8: four times faster
```

</details>

**`parse_args` and `parse_args`**

The sets: `test` (test set v4), `field` (the 15 cases, every case in order unless
`--episodes` is given), `validation` (the 270 episodes as training evaluates them) and `training`
(fresh stage-7 scenarios). `--plant` overrides the set's plant; `--safety on` adds the safety layer.

<a id="command_line.parse_args"></a>

### `parse_args()`

`parser.parse_args(argv)` that also refuses a default outside its option's choices, which argparse lets through: a misspelt name in CONFIG stops the script with a message.

```python
parse_args(parser, argv=None) -> argparse.Namespace
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `parser` | `argparse.ArgumentParser` |  | the parser, with its options added |
| `argv` | `Optional[List[str]]` | `None` | the words of the command; None reads the command line |

**Returns** `argparse.Namespace` – the options, each default checked against its choices

**Used by** `play.parse_args`, [`test_asv.parse_args`](#test_asv.parse_args), `frozen_suite.main`, `paper2_suite.main`, `run_test.main` and 4 more

<sub>Source: [`static_dynamic_obstacles/src/command_line.py`](../asv-lidar/static_dynamic_obstacles/src/command_line.py#L8), lines 8–17</sub>

```python
def parse_args(parser: argparse.ArgumentParser, argv: Optional[List[str]] = None) -> argparse.Namespace:
    """`parser.parse_args(argv)` that also refuses a default outside its option's choices, which
    argparse lets through: a misspelt name in CONFIG stops the script with a message."""
    args = parser.parse_args(argv)
    for option in parser._actions:
        value = getattr(args, option.dest, None)
        if option.choices and value is not None and value not in option.choices:
            parser.error(f"CONFIG: {value!r} is not a choice of {option.option_strings[0]}: "
                         f"{', '.join(map(str, option.choices))}")
    return args
```

<sub>Source: [`static_dynamic_obstacles/src/test_asv.py`](../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L88), lines 88–91</sub>

```python
SETS = ("test", "field", "validation", "training")
CLASS_CODES = {"head_on": "HO", "crossing": "CR", "overtaking": "OT", "being_overtaken": "BO",
               "null": "NU", "no_target": "NT"}
TRAINING_STAGE = 7
```

<a id="test_asv.parse_args"></a>

### `parse_args()`

The command-line options, with the names of CONFIG as their defaults.

```python
parse_args(argv=None) -> argparse.Namespace
```

**Parameters**

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `argv` | `Optional[List[str]]` | `None` | the words of the command; None reads the command line |

**Returns** `argparse.Namespace`

**Raises** `SystemExit`

**Used by** [`main`](#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L94"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 94–133 (40 lines)</summary>

```python
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", metavar="CASE", help="episode IDs to run, in order; before any option")
    ap.add_argument("--scenario", nargs="+", metavar="CASE", default=SCENARIO, help="the same, as an option")
    ap.add_argument("--set", choices=SETS, default=SCENARIO_SET, help="scenario set (implied by the case names)")
    ap.add_argument("--encounter", choices=tuple(CLASS_CODES), default=ENCOUNTER, help="only episodes of this encounter type")
    ap.add_argument("--episodes", type=int, default=EPISODES, help="episodes picked at random (one; --set field: every case)")
    ap.add_argument("--algo", choices=trained_runs.LEARNERS[:4], default=ALGO, help="learner of the run to load (with --seed)")
    ap.add_argument("--seed", type=int, default=SEED, help="training seed of the run")
    ap.add_argument("--model", default=MODEL, help="a run directory (its best_model.zip) or a model .zip instead")
    ap.add_argument("--plant", choices=("set", "identified", "randomised"), default=PLANT,
                    help="vessel model: the set's own (test: randomised per episode seed, field: identified), or this one")
    ap.add_argument("--safety", choices=("off", "on"), default=SAFETY, help="safety layer")
    ap.add_argument("--save-mp4", nargs="?", const=True, default=SAVE_MP4, metavar="PATH.mp4",
                    help="save each episode as MP4 (results/videos/<run>_<scenario>.mp4, or this path)")
    ap.add_argument("--no-save-mp4", dest="save_mp4", action="store_false", help="no video")
    ap.add_argument("--headless", action=argparse.BooleanOptionalAction, default=HEADLESS,
                    help="no window (with --save-mp4: record only)")
    ap.add_argument("--fps", type=float, default=FPS, help="playback and video rate (2: real time)")
    ap.add_argument("--tag", default="bl3", help=argparse.SUPPRESS)
    args = command_line.parse_args(ap, argv)
    if isinstance(args.save_mp4, str) and not args.save_mp4.endswith(".mp4"):
        ap.error(f"--save-mp4 {args.save_mp4}: the path must end in .mp4 (a case is named before the options)")

    named = args.cases or (args.scenario if args.scenario is not SCENARIO else None)
    if named:                                               # cases in the command: a set in CONFIG does not count
        args.scenario = named
        args.set = args.set if args.set != SCENARIO_SET else None
    elif args.set or args.encounter or args.episodes:       # a set, not the case of CONFIG
        args.scenario = None
    if isinstance(args.scenario, str):
        args.scenario = [args.scenario]
    if args.set is None:
        args.set = _set_of(args.scenario) if args.scenario else "test"
    if args.set == "training" and (args.scenario or args.encounter):
        raise SystemExit("the training set is generated at random: no --scenario or --encounter")
    print("scenario " + " ".join(args.scenario or [f"from the {args.set} set"])
          + f"; policy {args.model or f'{args.algo} seed {args.seed}'}; safety {args.safety}", flush=True)
    return args
```

</details>

### 8.1 Finding the policy (`trained_runs.py`)

<a id="trained_runs.find_model"></a>

#### `find_model()`

A `.zip` or a run directory (its `best_model.zip`), named by `model` or by the learner and seed.

```python
find_model(model, algo, seed, tag) -> Path
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model` | `Optional[str]` | a `.zip` file or a run folder; None names the run by learner, seed and tag |
| `algo` | `Optional[str]` | the learner, when `model` does not name a file |
| `seed` | `int` | seed of the random numbers |
| `tag` | `str` | run-folder suffix |

**Returns** `Path`

**Raises** `SystemExit`

**How it works**

The run's `best_model.zip` from `--algo` and `--seed`, or a named run folder or `.zip`.

**Used by** [`test_asv.main`](#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L15"><code>static_dynamic_obstacles/src/trained_runs.py</code></a>, lines 15–31 (17 lines)</summary>

```python
def find_model(model: Optional[str], algo: Optional[str], seed: int, tag: str) -> Path:
    """A `.zip` or a run directory (its `best_model.zip`), named by `model` or by the learner
    and seed.  A relative `model` is looked up from the current folder, the project, and runs/."""
    if model:
        path = Path(model)
        if not path.is_absolute():
            candidates = (path, ROOT / path, ROOT / "runs" / path)
            path = next((p for p in candidates if p.exists()), candidates[-1])
    elif algo:
        path = ROOT / "runs" / f"{algo}_formulation_seed{seed}_{tag}"
    else:
        raise SystemExit("name the policy: --algo (with --seed) or --model")
    if path.is_dir():
        path = path / "best_model.zip"
    if not path.exists():
        raise SystemExit(f"model not found: {path}")
    return path.resolve()
```

</details>

**`run_config`, `learner_of`, `run_label`, `frozen_baseline` and `install_overlay`**

The validation and training sets are built with the formulation overlay the run trained with; the test
set and the field suite run without it, as their own scripts run them.

<a id="trained_runs.run_config"></a>

#### `run_config()`

The run's `config.json`; empty when there is none.

```python
run_config(model_path) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model_path` | `Path` | file of the trained policy (`.zip`) |

**Returns** `Dict`

**Used by** [`test_asv.main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/trained_runs.py`](../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L34), lines 34–37</sub>

```python
def run_config(model_path: Path) -> Dict:
    """The run's `config.json`; empty when there is none."""
    path = model_path.parent / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}
```

<a id="trained_runs.learner_of"></a>

#### `learner_of()`

From the run's record, else the start of the file name, else `algo`.

```python
learner_of(model_path, config, algo) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model_path` | `Path` | file of the trained policy (`.zip`) |
| `config` | `Dict` | the run's `config.json` |
| `algo` | `Optional[str]` | the learner, when `model` does not name a file |

**Returns** `str`

**Raises** `SystemExit`

**Used by** [`test_asv.main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/trained_runs.py`](../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L40), lines 40–49</sub>

```python
def learner_of(model_path: Path, config: Dict, algo: Optional[str]) -> str:
    """From the run's record, else the start of the file name, else `algo`."""
    if config.get("algo"):
        return config["algo"]
    for name in sorted(LEARNERS, key=len, reverse=True):          # recurrent_ppo before ppo
        if model_path.stem.startswith(name):
            return name
    if algo:
        return algo
    raise SystemExit(f"cannot tell the learner of {model_path.name}: give --algo")
```

<a id="trained_runs.run_label"></a>

#### `run_label()`

`sacs1_bl3` for runs/sac_formulation_seed1_bl3/best_model.zip; another checkpoint adds its own name.

```python
run_label(model_path) -> str
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `model_path` | `Path` | file of the trained policy (`.zip`) |

**Returns** `str`

**Used by** [`test_asv.main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/trained_runs.py`](../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L52), lines 52–56</sub>

```python
def run_label(model_path: Path) -> str:
    """`sacs1_bl3` for runs/sac_formulation_seed1_bl3/best_model.zip; another checkpoint adds
    its own name."""
    label = model_path.parent.name.replace("_formulation_seed", "s", 1)
    return label if model_path.stem == "best_model" else f"{label}_{model_path.stem}"
```

<a id="trained_runs.frozen_baseline"></a>

#### `frozen_baseline()`

The frozen configuration the run trained on (baseline-v3 when it does not say).

```python
frozen_baseline(config) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `config` | `Dict` | the run's `config.json` |

**Returns** `Dict`

**Used by** [`test_asv.main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/trained_runs.py`](../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L59), lines 59–63</sub>

```python
def frozen_baseline(config: Dict) -> Dict:
    """The frozen configuration the run trained on (baseline-v3 when it does not say)."""
    path = (config.get("baseline_config") or {}).get("path") or "configs/baseline_v3.json"
    path = ROOT / path.replace("\\", "/")                    # written on Windows, read on Linux too
    return json.loads(path.read_text())                      # an absolute path stays as it is
```

<a id="trained_runs.install_overlay"></a>

#### `install_overlay()`

Install the baseline's formulation overlay, if it has one, with its stage schedule.

```python
install_overlay(baseline, constants, training) -> None
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `baseline` | `Dict` | the frozen configuration (`configs/baseline_v3.json`) |
| `constants` |  | the `constants` module |
| `training` |  | the `train_formulation` module |

**Used by** [`test_asv.main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/trained_runs.py`](../asv-lidar/static_dynamic_obstacles/src/trained_runs.py#L66), lines 66–71</sub>

```python
def install_overlay(baseline: Dict, constants, training) -> None:
    """Install the baseline's formulation overlay, if it has one, with its stage schedule."""
    module = baseline_config.overlay_module(baseline)
    if module:
        importlib.import_module(module).apply(constants)
        training.STAGE_SCHEDULE = constants.CURRICULUM_STAGE_FRACTIONS
```

### 8.2 Choosing the episodes

<a id="test_asv.choose_episodes"></a>

#### `choose_episodes()`

Episodes as {"id", "built" (the scenario), "seed", "class", "about"}.

```python
choose_episodes(args, config, baseline, training) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `config` | `Dict` | the run's `config.json` |
| `baseline` | `Dict` | the frozen configuration (`configs/baseline_v3.json`) |
| `training` |  | the `train_formulation` module |

**Returns** `List[Dict]`

**Raises** `SystemExit`

**How it works**

The named episodes in order, or a random choice from the filtered set (printed, so an episode can be
replayed by name).

**Used by** [`main`](#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L224"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 224–249 (26 lines)</summary>

```python
def choose_episodes(args, config: Dict, baseline: Dict, training) -> List[Dict]:
    """Episodes as {"id", "built" (the scenario), "seed", "class", "about"}."""
    if args.set == "training":
        seeds = np.random.default_rng().integers(1_000_000, 2_000_000, size=args.episodes or 1)
        return [{"id": f"TRAIN-S{TRAINING_STAGE}-{seed}", "built": None, "seed": int(seed), "class": "",
                 "about": f"training scenario, stage {TRAINING_STAGE}"} for seed in seeds]
    if args.set == "validation":
        episodes = validation_set(training, int(config.get("eval_per_class") or 20), baseline)
    else:
        episodes = setups.suite(args.set)

    if args.scenario:
        by_id = {episode["id"]: episode for episode in episodes}
        ids = [name.split(":", 1)[-1] for name in args.scenario]            # "TS4:" is accepted
        missing = [name for name in ids if name not in by_id]
        if missing:
            raise SystemExit(f"not in the {args.set} set: {', '.join(missing)} "
                             f"(e.g. {', '.join(list(by_id)[:3])}; field cases are easy_1 to hard_5)")
        return [by_id[name] for name in ids]
    episodes = [episode for episode in episodes if args.encounter in (None, episode["class"])]
    if not episodes:
        raise SystemExit(f"no {args.encounter} episodes in the {args.set} set")
    if args.set == "field" and args.episodes is None:
        return episodes
    count = min(args.episodes or 1, len(episodes))
    return [episodes[i] for i in np.random.default_rng().choice(len(episodes), size=count, replace=False)]
```

</details>

<a id="test_asv.validation_set"></a>

#### `validation_set()`

The validation episodes with their training-evaluation seeds, from `results/validation_set/` once built.

```python
validation_set(training, per_class, baseline) -> List[Dict]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `training` |  | the `train_formulation` module |
| `per_class` | `int` | scenarios of each encounter type |
| `baseline` | `Dict` | the frozen configuration (`configs/baseline_v3.json`) |

**Returns** `List[Dict]`

**How it works**

The validation set as `FieldEvalCallback` builds and seeds it (episode $i$ with seed $900{,}000 + i$),
named `DEV-<class>-<nn>` for the decoupled part and by case identifier for the coupled part. Building it
takes several minutes, so it is cached per formulation digest.

**Used by** [`choose_episodes`](#test_asv.choose_episodes)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L261"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 261–285 (25 lines)</summary>

```python
def validation_set(training, per_class: int, baseline: Dict) -> List[Dict]:
    """The validation episodes with their training-evaluation seeds, from
    `results/validation_set/` once built."""
    cache = (ROOT / "results" / "validation_set"
             / f"{baseline['id']}_{baseline['formulation_digest']}_{per_class}per_class.pkl")
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    print("building the validation set (several minutes, once; cached in results/validation_set/) ...",
          flush=True)
    episodes, counts = [], dict.fromkeys(CLASS_CODES, 0)
    for built in training.development_set(per_class):
        encounter = built.encounter_class
        counts[encounter] += 1
        episodes.append({"id": f"DEV-{CLASS_CODES[encounter]}-{counts[encounter]:02d}", "built": built,
                         "class": encounter, "about": "validation set, decoupled part"})
    for built in formulation_v3.field_development_set():
        episodes.append({"id": built.case_id, "built": built, "class": built.encounter_class,
                         "about": "validation set, coupled part"})
    for i, episode in enumerate(episodes):
        episode["seed"] = EVAL_SEED + i
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(episodes, fh)
    return episodes
```

</details>

<a id="test_asv.vessel_model"></a>

#### `vessel_model()`

`ASVLidarEnv` arguments for the vessel model asked for, or the set's own.

```python
vessel_model(args, episodes) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `args` |  | parsed command-line options |
| `episodes` | `List[Dict]` | entries of `choose_episodes()` |

**Returns** `Dict`

**Used by** [`main`](#test_asv.main)

<sub>Source: [`static_dynamic_obstacles/src/test_asv.py`](../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L288), lines 288–291</sub>

```python
def vessel_model(args, episodes: List[Dict]) -> Dict:
    """`ASVLidarEnv` arguments for the vessel model asked for, or the set's own."""
    own = episodes[0].get("plant", "randomised")
    return setups.env_kwargs({"plant": own if args.plant == "set" else args.plant})
```

### 8.3 Running and showing them

<a id="test_asv.main"></a>

#### `main()`

Show the chosen episodes, or record them as a video.

```python
main() -> int
```

**Returns** `int`

**How it works**

Resolves the model and its learner, installs the overlay where needed, chooses the episodes and the
plant, and builds the environment (window only when shown or recorded). One line per episode reports the
outcome, steps, duration and return.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L136"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 136–185 (50 lines)</summary>

```python
def main() -> int:
    args = parse_args()
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    model_path = trained_runs.find_model(args.model, args.algo, args.seed, args.tag)
    config = trained_runs.run_config(model_path)
    algo = trained_runs.learner_of(model_path, config, args.algo)
    label = trained_runs.run_label(model_path)
    os.chdir(ROOT)

    baseline = trained_runs.frozen_baseline(config)
    if args.set in ("validation", "training"):
        # These run under the training formulation.  The test and field sets run without the
        # overlay, as tools/tiers/test_set.py and field_suite.py do.
        trained_runs.install_overlay(baseline, cfg, training)
    curriculum.apply_stage(curriculum.PROPULSION_STAGE)

    episodes = choose_episodes(args, config, baseline, training)
    plant = vessel_model(args, episodes)
    model = training.ALGORITHMS[algo].load(str(model_path), device="cpu")
    print(f"{label}: {algo}, {_from_root(model_path)}; safety {args.safety}; plant "
          f"{'identified' if plant['vessel_randomisation'] is None else 'randomised'}", flush=True)

    show = not args.headless or bool(args.save_mp4)
    slow_starts = float(config.get("low_speed_start_frac") or 0.0) if args.set == "training" else 0.0
    env = ASVLidarEnv(render_mode="human" if show else None, emergency_stop=args.safety == "on",
                      low_speed_start_frac=slow_starts, **plant)
    if args.set == "training":
        env.set_scenario_stage(TRAINING_STAGE)
    viewer = EpisodeViewer(env, args.fps or 1.0 / cfg.UPDATE_RATE, args.headless) if show else None

    outcomes = []
    for episode in episodes:
        video = video_path(args.save_mp4, label, episode["id"], several=len(episodes) > 1)
        result = run_episode(env, training.EpisodeActor(model), episode, viewer, video,
                             caption=[f"{label}, safety {args.safety}",
                                      f"{episode['id']}  seed {episode['seed']}"])
        outcomes.append(result["outcome"])
        print(f"{episode['id']:<22} {episode['class'] or '-':<16} {result['outcome']:<20} "
              f"{result['steps']:>4} steps ({result['steps'] * cfg.UPDATE_RATE:.1f} s), "
              f"return {result['return']:8.1f}   {episode['about']}", flush=True)
        if video is not None and result["outcome"] != "skipped":
            print(f"{'':22} -> {_from_root(video)}", flush=True)
        if result["quit"]:
            break
    env.close()
    if len(outcomes) > 1:
        finished = [outcome for outcome in outcomes if outcome != "skipped"]
        print(f"{finished.count('goal')} of {len(finished)} episodes reached the goal")
    return 0
```

</details>

<a id="test_asv.run_episode"></a>

#### `run_episode()`

Play one episode in the window or to a video.

```python
run_episode(env, actor, episode, viewer, video, caption) -> Dict
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `actor` |  | function from the observation to the action |
| `episode` | `Dict` | one entry of `choose_episodes()` |
| `viewer` |  | the window (`EpisodeViewer`), or None |
| `video` | `Optional[Path]` | MP4 file to write, or None |
| `caption` | `List[str]` | lines of text shown on the frame |

**Returns** `Dict`

**How it works**

Resets on the set-up, then steps with deterministic actions while the viewer handles the keys and appends
each frame to the video.

**Used by** [`main`](#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/test_asv.py#L188"><code>static_dynamic_obstacles/src/test_asv.py</code></a>, lines 188–212 (25 lines)</summary>

```python
def run_episode(env, actor, episode: Dict, viewer, video: Optional[Path], caption: List[str]) -> Dict:
    options = {} if episode["built"] is None else {"generated": episode["built"]}
    obs, _ = env.reset(seed=episode["seed"], options=options)
    if episode["built"] is None and env.scenario is not None:
        episode["class"] = env.scenario.encounter_class or ""
    if viewer:
        viewer.start_episode(caption, video)

    total, steps, info, command = 0.0, 0, {}, "run"
    done = False
    while not done:
        command = viewer.handle_keys() if viewer else "run"
        if command != "run":
            break
        obs, reward, terminated, truncated, info = env.step(actor(obs))      # also draws the frame
        done = terminated or truncated
        total += float(reward)
        steps += 1
        if viewer:
            viewer.record_frame()

    outcome = _outcome(info) if info else "skipped"
    if viewer:
        viewer.end_episode(hold=command != "quit" and outcome != "skipped")
    return {"outcome": outcome, "steps": steps, "return": total, "quit": command == "quit"}
```

</details>

**`EpisodeViewer` and `_FrameClock`**

Keys: SPACE pause, N next, 1–7 panel blocks, `,` `.` `L` panel history, ESC or Q quit. The last frame is
held for 1.5 s. The renderer's own clock is replaced, so the window runs at the asked rate and a recording
without a window does not wait.

<a id="episode_viewer.EpisodeViewer"></a>

#### `class EpisodeViewer`

Shows an environment's frames in the window, records them, or both.

```python
class EpisodeViewer(env, fps, headless)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` |  | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `fps` | `float` | frames per second |
| `headless` | `bool` | record without opening a window |

**Methods**

| Name | Purpose |
| --- | --- |
| `start_episode` | Call after `env.reset`: put the caption on the frame and open the video. |
| `handle_keys` | Act on the keys pressed; waits here while paused. |
| `end_episode` | Hold the last frame, then close the video. |

**Used by** [`test_asv.main`](#test_asv.main)

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/episode_viewer.py#L15"><code>static_dynamic_obstacles/src/episode_viewer.py</code></a>, lines 15–85 (71 lines)</summary>

```python
class EpisodeViewer:
    """Shows an environment's frames in the window, records them, or both.

    Keys: SPACE pause, N next episode, 1-7 panel blocks, `,` / `.` panel history back and
    forward (L live), ESC or Q quit.
    """

    def __init__(self, env, fps: float, headless: bool):
        self.env, self.fps, self.headless = env, fps, headless
        self.video = None
        self.paused = False

    def start_episode(self, caption: List[str], video_path: Optional[Path] = None) -> None:
        """Call after `env.reset`: put the caption on the frame and open the video."""
        self.paused = False
        if video_path is not None:
            import imageio.v2 as imageio         # here: needed only to save a video
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self.video = imageio.get_writer(video_path, fps=self.fps, codec="libx264", pixelformat="yuv420p",
                                            macro_block_size=8, ffmpeg_params=["-crf", "18"])
        self.env.renderer.clock = _FrameClock(None if self.headless else self.fps)
        self.env.renderer.overlay = caption
        self.env.render()
        self.record_frame()

    def record_frame(self) -> None:
        if self.video is not None:
            pixels = pygame.surfarray.array3d(self.env.renderer.surface)
            self.video.append_data(np.transpose(pixels, (1, 0, 2)))

    def handle_keys(self) -> str:
        """Act on the keys pressed; waits here while paused.  Returns RUN, NEXT_EPISODE or QUIT."""
        while not self.headless:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return QUIT
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        return QUIT
                    if event.key == pygame.K_n:
                        return NEXT_EPISODE
                    self._panel_key(event.key)
            if not self.paused:
                break
            pygame.time.wait(50)
        return RUN

    def _panel_key(self, key: int) -> None:
        renderer = self.env.renderer
        if key == pygame.K_SPACE:
            self.paused = not self.paused
            return
        if pygame.K_1 <= key <= pygame.K_7:
            renderer.toggle_index(key - pygame.K_0)
        elif key == pygame.K_l:
            renderer.scrub = 0
        elif key in (pygame.K_COMMA, pygame.K_PERIOD):
            renderer.scrub_by(1 if key == pygame.K_COMMA else -1)
        else:
            return
        self.env.render()

    def end_episode(self, hold: bool) -> None:
        """Hold the last frame, then close the video.  `hold` keeps the window up as well."""
        if self.video is not None:
            for _ in range(int(round(HOLD_S * self.fps))):
                self.record_frame()
            self.video.close()
            self.video = None
        if hold and not self.headless:
            time.sleep(HOLD_S)
```

</details>

<a id="episode_viewer._FrameClock"></a>

#### `class _FrameClock`

Replaces the renderer's clock: runs the window at `fps`, or does not wait (None).

```python
class _FrameClock(fps)
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `fps` | `Optional[float]` | frames per second |

**Used by** `EpisodeViewer.start_episode`

<sub>Source: [`static_dynamic_obstacles/src/episode_viewer.py`](../asv-lidar/static_dynamic_obstacles/src/episode_viewer.py#L88), lines 88–95</sub>

```python
class _FrameClock:
    """Replaces the renderer's clock: runs the window at `fps`, or does not wait (None)."""

    def __init__(self, fps: Optional[float]):
        self.fps, self.clock = fps, pygame.time.Clock()

    def tick(self, *_) -> int:
        return self.clock.tick(self.fps) if self.fps else 0
```

---

## 9. The reference controller (`reference_controller.py`)

A comparator independent of any trained policy, and a check that the scenarios can be solved from
onboard information. It uses only what the vessel can know: the path and map, the estimated pose and
velocities, the gated LiDAR scan and the tracks. Simulator truth never enters its choice. It is a
diagnostic comparator, not a certified COLREGs controller.

<a id="reference_controller.hull_separation"></a>

### `hull_separation()`

Gap between two inflated hulls [m], a lower bound of the true distance; negative if they overlap.

```python
hull_separation(
    own_positions, own_headings, target_positions, target_heading, margin=HULL_MARGIN)
```

**Parameters**

| Name | Default | Meaning |
| --- | --- | --- |
| `own_positions` |  | own position (x, y) [m]; several may be given at once |
| `own_headings` |  | own heading [rad] |
| `target_positions` |  | target position (x, y) [m] |
| `target_heading` |  | target heading [rad] |
| `margin` | `HULL_MARGIN` | amount by which both hulls are enlarged [m] |

**Returns** the gap [m]

**How it works**

A conservative gap between two inflated vessel rectangles by the separating-axis test: for each of the
four rectangle axes, the projected centre distance minus both half-extents. A positive maximum
separates the hulls, and is a lower bound on the true distance.

**Used by** `ReferenceController.action`, [`safety_estop.first_contact_times`](safety_layer.md#safety_estop.first_contact_times), [`safety_v21.collision_contact_times`](safety_layer.md#safety_v21.collision_contact_times), `colregs_vo.select_velocity`, [`common.target_gap`](safety_layer.md#common.target_gap) and 1 more

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L16"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 16–31 (16 lines)</summary>

```python
def hull_separation(own_positions, own_headings, target_positions, target_heading,
                    margin=HULL_MARGIN):
    """Gap between two inflated hulls [m], a lower bound of the true distance; negative if they
    overlap.  Headings in radians; positions and headings may be broadcast."""
    forward = np.stack([np.sin(own_headings), np.cos(own_headings)], axis=-1)
    starboard = np.stack([np.cos(own_headings), -np.sin(own_headings)], axis=-1)
    tf = np.array([math.sin(target_heading), math.cos(target_heading)])
    tr = np.array([math.cos(target_heading), -math.sin(target_heading)])
    rel = np.asarray(target_positions) - np.asarray(own_positions)
    half_l, half_w = 0.5 * VESSEL_LENGTH + margin, 0.5 * VESSEL_WIDTH + margin
    return np.maximum.reduce([
        np.abs(np.sum(rel * forward, axis=-1)) - half_l - half_l * np.abs(forward @ tf) - half_w * np.abs(forward @ tr),
        np.abs(np.sum(rel * starboard, axis=-1)) - half_w - half_l * np.abs(starboard @ tf) - half_w * np.abs(starboard @ tr),
        np.abs(rel @ tf) - half_l - half_l * np.abs(forward @ tf) - half_w * np.abs(starboard @ tf),
        np.abs(rel @ tr) - half_w - half_l * np.abs(forward @ tr) - half_w * np.abs(starboard @ tr),
    ])
```

</details>

The current state from estimates: pose, velocities, the path's tangent and starboard normal, the lateral
offset from the path and the distance remaining. With nothing in sensor range and no tracks it simply
follows the path at cruise.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L47"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 47–62 (16 lines)</summary>

```python
def action(self, env, observation):
    """Return [rudder, throttle] from onboard-available measurements."""
    x, y, heading = env.estimated_pose()
    u, v, yaw = env._measured_ego()
    path_state = env.path.project(x, y, heading)
    tangent = env.path.tangent(path_state.closest_idx).astype(float)
    right = np.array([tangent[1], -tangent[0]])
    base_heading = math.atan2(tangent[0], tangent[1])
    centre = np.asarray(path_state.target)
    lateral_now = float((np.array([x, y]) - centre) @ right)
    remaining_now = float((env.path.points[-1] - [x, y]) @ tangent)
    ranges = np.asarray(getattr(env, "gated_ranges", env.lidar.ranges))
    if not env.tracks and not self.scan_memory and not np.any(ranges < cfg.LIDAR_RANGE - 1e-5):
        self.offset = 0.0
        self.last_diagnostics = {"offset_m": 0.0, "return_after_s": 0.0, "speed_fraction": 1.0, "predicted_cost": 0.0, "tracks": 0}
        return self._command(env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, 1.0)
```

</details>

**Candidates.** A grid of lateral offsets (−3.5 to 3.5 m in 0.5 m steps) × speed fractions (stop to
cruise, up to 1.5 × cruise when overtaking) × return times (6 s, 10 s, never). Each is rolled out over
16 s with the identified manoeuvring model (`dyn.rk4_step`), starting from the measured state, with the
rudder servo state, its dead time and the command rate limit, and with a line-of-sight steering law to
the offset path.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L63"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 63–113 (51 lines)</summary>

```python
overtaking = any(str(getattr(ctx, "cls", "")) == "overtaking" for ctx in env.encounter_contexts.values())
speeds = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5] if overtaking else [0.0, 0.5, 0.75, 1.0]
offsets, fractions, return_times = np.meshgrid(np.arange(-3.5, 3.51, 0.5), speeds, [6.0, 10.0, np.inf])
offsets, fractions, return_times = offsets.ravel(), fractions.ravel(), return_times.ravel()
n = len(offsets)
dt = 0.5
steps = int(self.horizon_s / dt)
trajectory = np.empty((steps, n, 2))
angles = np.empty((steps, n))
state = np.zeros((7, n))
state[0:4] = np.array([max(0.0, u), v, math.radians(yaw), math.radians(heading)])[:, None]
state[4] = self.servo_angle
state[5:7] = np.array([x, y])[:, None]
params = {key: np.full(n, value) for key, value in IDENTIFIED.items()}
delay_steps = max(0, int(round(IDENTIFIED["rud_delay"] / 0.05)))
delayed_commands = None if self.actuator_buffer is None else [np.full(n, value) for value in self.actuator_buffer]
predicted_rudder = np.full(n, self.executed_rudder)
command_limited = bool(getattr(env, "command_rate_limit", False))
finished = np.zeros(n, dtype=bool)
active = np.ones((steps, n), dtype=bool)
for i in range(steps):
    active[i] = ~finished
    planned_offsets = np.where(i * dt >= return_times, 0.0, offsets)
    lateral = (state[5:7].T - centre) @ right
    remaining = remaining_now - (state[5:7].T - [x, y]) @ tangent
    recovering = (remaining < 5.0) & (np.abs(lateral) > 0.65) & (np.abs(planned_offsets) < 0.75)
    lookahead = np.where(recovering, 1.0, 2.5)
    sideslip = np.clip(np.arctan2(state[1], np.maximum(0.15, state[0])), -math.radians(20), math.radians(20))
    desired = base_heading + np.arctan2(planned_offsets - lateral, lookahead) - sideslip
    error = (desired - state[3] + np.pi) % (2 * np.pi) - np.pi
    rudder = np.clip(np.degrees(error) / 35.0 - np.degrees(state[2]) / 18.0, -1, 1)
    predicted_rudder = predicted_rudder + np.clip(rudder - predicted_rudder, -0.25, 0.25) if command_limited else rudder
    rpm = cfg.CRUISE_RPM * np.where(recovering, np.minimum(0.25, fractions), fractions)
    rpm = np.full(n, cfg.CRUISE_RPM) if cfg.FIXED_RPM else np.clip(rpm, cfg.RPM_FLOOR, cfg.RPM_CEIL)
    delta = -math.radians(40) * predicted_rudder
    if delayed_commands is None:
        delayed_commands = [delta.copy() for _ in range(delay_steps)]
    for substep in range(10):
        delayed_commands.append(delta)
        delayed = delayed_commands.pop(0)
        next_state = dyn.rk4_step(state, rpm, delayed, params, 0.05)
        state[:, ~finished] = next_state[:, ~finished]
    lateral = (state[5:7].T - centre) @ right
    remaining = remaining_now - (state[5:7].T - [x, y]) @ tangent
    goal_cte = np.hypot(lateral, np.maximum(0.0, -remaining))
    finished |= (remaining <= cfg.GOAL_ALONG_DIST - 0.15) & (goal_cte <= cfg.GOAL_CTE_RADIUS - 0.05)
    trajectory[i] = state[5:7].T
    angles[i] = state[3]

progress = (trajectory[-1] - [x, y]) @ tangent
terminal_lateral = (trajectory[-1] - centre) @ right
```

</details>

**Cost and feasibility.** The base cost prefers small and steady offsets, progress and a return to the
path:

$$J = 0.6\,o^2 + 0.25\,(o - o_{prev})^2 - 1.6\,\text{progress} + 1.4\,y_{end}^2.$$

A heavy penalty stops a candidate from crossing the goal gate off the path. The predicted hull must
keep 0.10 m from every wall, using the oriented hull's support distance to each wall's half-plane.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L114"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 114–141 (28 lines)</summary>

```python
cost = 0.60 * offsets ** 2 + 0.25 * (offsets - self.offset) ** 2 - 1.6 * progress + 1.4 * terminal_lateral ** 2
feasible = np.ones(n, dtype=bool)
rule_allowed = np.ones(n, dtype=bool)
in_extremis = any(bool(getattr(ctx, "in_extremis", False)) for ctx in env.encounter_contexts.values())
remaining_by_step = remaining_now - (trajectory - [x, y]) @ tangent
lateral_by_step = (trajectory - centre) @ right
projected_cte = np.hypot(lateral_by_step, np.maximum(0.0, -remaining_by_step))
premature_goal = np.where(remaining_by_step <= cfg.GOAL_ALONG_DIST,
                          np.maximum(0.0, projected_cte - (cfg.GOAL_CTE_RADIUS - 0.05)), 0.0)
# Return to the path before the goal line, where the episode ends.
cost += 5000 * np.max(premature_goal ** 2, axis=0)
# Distance of the inflated hull to each edge of the convex corridor
polygon = np.asarray(env.boundary_polygon, dtype=float)
a, b = polygon, np.roll(polygon, -1, axis=0)
edges = b - a
midpoint = polygon.mean(axis=0)
inward = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
inward /= np.maximum(np.linalg.norm(inward, axis=1)[:, None], 1e-9)
inward *= np.where(np.sum((midpoint - a) * inward, axis=1) >= 0, 1, -1)[:, None]
boundary_gap = np.sum((trajectory[:, :, None, :] - a) * inward, axis=-1)
forward = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
starboard = np.stack([np.cos(angles), -np.sin(angles)], axis=-1)
support = ((0.5 * VESSEL_LENGTH + HULL_MARGIN) * np.abs(forward @ inward.T)
           + (0.5 * VESSEL_WIDTH + HULL_MARGIN) * np.abs(starboard @ inward.T))
boundary_gap -= support
gap = np.min(boundary_gap, axis=(0, 2))
cost += 4000 * np.maximum(0.0, 0.10 - gap) ** 2
feasible &= gap >= 0.10
```

</details>

**Static returns.** Scan points (with returns near tracks removed) are kept for 20 frames, thinned to a
0.25 m grid, and scored by an elliptic clearance around the predicted hull,
$\ell = \sqrt{(x_{long}/1.40)^2 + (y_{lat}/1.10)^2}$; a candidate needs $\ell \ge 1$.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L143"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 143–169 (27 lines)</summary>

```python
mask = ranges < cfg.LIDAR_RANGE - 1e-5
bearings = np.radians(env.lidar.bearings[mask] + heading)
origin = np.array([x, y]) + LIDAR_OFFSET_M * np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
points = origin + ranges[mask, None] * np.stack([np.sin(bearings), np.cos(bearings)], axis=1)
# Dynamic returns are predicted at their estimated velocity below.
tracks = list(env.tracks)
for track in tracks:
    if len(points):
        points = points[np.linalg.norm(points - track.position, axis=1) > 1.8]
self.frames += 1
if len(points):
    self.scan_memory.append((self.frames, points))
self.scan_memory = [(stamp, cloud) for stamp, cloud in self.scan_memory if self.frames - stamp < 20]
points = np.concatenate([cloud for _, cloud in self.scan_memory], axis=0) if self.scan_memory else np.empty((0, 2))
for track in tracks:
    if len(points):
        points = points[np.linalg.norm(points - track.position, axis=1) > 2.0]
if len(points):
    _, indices = np.unique(np.round(points / 0.25).astype(int), axis=0, return_index=True)
    points = points[indices]
    rel = points[None, None, :, :] - trajectory[:, :, None, :]
    longitudinal = rel[..., 0] * np.sin(angles)[:, :, None] + rel[..., 1] * np.cos(angles)[:, :, None]
    lateral = rel[..., 0] * np.cos(angles)[:, :, None] - rel[..., 1] * np.sin(angles)[:, :, None]
    ellipse_distance = np.sqrt((longitudinal / 1.40) ** 2 + (lateral / 1.10) ** 2)
    clearance = np.min(np.where(active[:, :, None], ellipse_distance, np.inf), axis=(0, 2))
    cost += 2000 * np.maximum(0, 1.0 - clearance) ** 2 + 8 * np.maximum(0, 1.4 - clearance) ** 2
    feasible &= clearance >= 1.0
```

</details>

**Targets.** Each track is predicted at constant velocity. A candidate must keep a separating-axis
hull gap of 0.4 m; a centre distance below 2.6 m adds cost. When the own ship gives way, the compliant
side is latched per target and only offsets on that side are allowed while the encounter is engaged.
When being overtaken, offsets are expensive (stand on). When overtaking, the cost commits to a complete
pass instead of returning to the path too early.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L171"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 171–213 (43 lines)</summary>

```python
target_gaps = np.full(n, np.inf)
for track in tracks:
    fitted_centre = getattr(track, "last_fit_centre", None)
    target_centre = track.position if fitted_centre is None else np.asarray(fitted_centre)
    future = target_centre + np.arange(1, steps + 1)[:, None] * dt * track.velocity
    rel = future[:, None, :] - trajectory
    clearance = np.min(np.where(active, np.linalg.norm(rel, axis=2), np.inf), axis=0)
    ctx = env.encounter_contexts.get(track.id)
    stand_on = ctx is not None and str(getattr(ctx, "cls", "")) == "being_overtaken"
    fitted_heading = getattr(track, "last_fit_heading_deg", None)
    target_heading = math.atan2(float(track.velocity[0]), float(track.velocity[1])) if fitted_heading is None else math.radians(fitted_heading)
    # Gap between the hulls, with 0.4 m left for tracking and model errors
    separation = hull_separation(trajectory, angles, future[:, None, :], target_heading)
    hull_gap = np.min(np.where(active, separation, np.inf), axis=0)
    target_gaps = np.minimum(target_gaps, hull_gap)
    feasible &= hull_gap >= 0.4
    cost += 8000 * np.maximum(0, 0.4 - hull_gap) ** 2 + 15 * np.maximum(0, 2.6 - clearance) ** 2
    if stand_on:
        cost += 25 * offsets ** 2
    if ctx is not None and ctx.gives_way and ctx.tcpa > 0 and ctx.dcpa < 3.0:
        sense = int(ctx.compliant_turn_sense)
        cls = str(getattr(ctx, "cls", ""))
        if sense == 0:
            sense = {"head_on": 1, "overtaking": -1}.get(cls, 0)
            if cls == "crossing":
                sense = -1 if float(track.velocity @ right) > 0 else 1
        if sense:
            self.obligations.setdefault(track.id, (cls, sense))
    obligation = self.obligations.get(track.id)
    if ctx is not None and obligation is not None:
        active_obligation = str(getattr(ctx, "state", "")) in ("engaged", "clearing")
        active_obligation |= bool(ctx.gives_way and ctx.tcpa > 0 and ctx.dcpa < 3.0)
        if active_obligation:
            rule_allowed &= int(obligation[1]) * offsets >= 0.0
        elif str(getattr(ctx, "state", "")) == "idle" and ctx.tcpa <= 0:
            self.obligations.pop(track.id, None)
            obligation = None
    if obligation is not None and obligation[0] == "overtaking":
        if float((track.position - [x, y]) @ tangent) > -1.0:
            # Complete the pass instead of following the target forever.
            cost -= 1.4 * terminal_lateral ** 2
            cost += 30 * np.maximum(0, offsets) ** 2
            cost -= 18 * fractions
```

</details>

**Selection.** While standing on, holding the path at cruise wins if it is feasible. With no feasible
rule-compliant candidate, the rule is relaxed in extremis; otherwise the least-cost permitted candidate
is taken and marked as a fallback in the diagnostics, never presented as safe.

<details>
<summary>Source: <code>ReferenceController.action</code> in <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L215"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 215–238 (24 lines)</summary>

```python
eligible = feasible & rule_allowed
stand_on_active = any(str(getattr(ctx, "cls", "")) == "being_overtaken"
    and str(getattr(ctx, "state", "")) in ("engaged", "clearing")
    for ctx in env.encounter_contexts.values())
# When standing on, keep course and speed as long as that is feasible.
stand_on_hold = eligible & (offsets == 0.0) & (fractions == 1.0)
stand_on_override = stand_on_active and not bool(np.any(stand_on_hold))
if stand_on_active and np.any(stand_on_hold):
    eligible = stand_on_hold
rule_relaxed = False
if not np.any(eligible):
    if in_extremis and np.any(feasible):
        eligible = feasible
        rule_relaxed = True
    else:
        # Nothing is feasible: take the cheapest permitted candidate and report a fallback.
        eligible = rule_allowed
best = int(np.argmin(np.where(eligible, cost, np.inf)))
self.offset = float(offsets[best])
self.last_diagnostics = {"offset_m": self.offset, "return_after_s": float(return_times[best]), "speed_fraction": float(fractions[best]), "predicted_cost": float(cost[best]), "tracks": len(tracks),
    "feasible_candidates": int(np.sum(feasible & rule_allowed)), "fallback": not bool(feasible[best]), "rule_relaxed": rule_relaxed,
    "stand_on_active": stand_on_active, "stand_on_override": stand_on_override,
    "predicted_target_hull_gap": float(target_gaps[best]) if tracks else None}
return self._command(env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, float(fractions[best]))
```

</details>

<a id="reference_controller.ReferenceController._command"></a>

### `ReferenceController._command()`

Turn the chosen offset and speed into an action.

```python
ReferenceController._command(
    env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, speed_fraction)
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `heading` | own heading [deg] |
| `u` | surge speed [m/s] |
| `v` | sway speed [m/s] |
| `yaw` | yaw rate [deg/s] |
| `base_heading` | direction of the path [rad] |
| `lateral_now` | distance from the path, positive to starboard [m] |
| `remaining_now` | distance to the goal along the path [m] |
| `speed_fraction` | speed as a share of cruise |

**Returns** the action (rudder, throttle)

**How it works**

The command for the chosen offset and speed: a line-of-sight heading to the offset path, corrected for
measured sideslip, a proportional-derivative rudder on the heading error and yaw rate, and the
throttle for the speed fraction. The controller also advances its own copy of the rudder servo, so the
next rollout starts from the rudder's actual state.

**Used by** `ReferenceController.action`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/reference_controller.py#L240"><code>static_dynamic_obstacles/src/reference_controller.py</code></a>, lines 240–262 (23 lines)</summary>

```python
def _command(self, env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, speed_fraction):
    # LOS gives a ground course; correct for the sideslip to get the heading.
    sideslip = float(np.clip(math.degrees(math.atan2(v, max(0.15, u))), -20, 20))
    recovering_near_goal = remaining_now < 5.0 and abs(lateral_now) > 0.65
    lookahead = 1.0 if recovering_near_goal and abs(self.offset) < 0.75 else 2.5
    desired_heading = math.degrees(base_heading + math.atan2(self.offset - lateral_now, lookahead)) - sideslip
    error = wrap180(desired_heading - heading)
    rudder = float(np.clip(error / 35.0 - yaw / 18.0, -1.0, 1.0))
    rpm = cfg.CRUISE_RPM * speed_fraction
    if recovering_near_goal and abs(self.offset) < 0.75:
        rpm = min(rpm, 0.25 * cfg.CRUISE_RPM)
    throttle = float(np.clip((rpm - cfg.CRUISE_RPM) / cfg.RPM_DELTA, -1, 1))
    self.last_action = np.array([rudder, throttle], dtype=np.float32)
    command_limited = bool(getattr(env, "command_rate_limit", False))
    self.executed_rudder = self.executed_rudder + float(np.clip(rudder - self.executed_rudder, -0.25, 0.25)) if command_limited else rudder
    delta = -math.radians(40) * self.executed_rudder
    if self.actuator_buffer is None:
        self.actuator_buffer = [delta] * max(0, int(round(IDENTIFIED["rud_delay"] / 0.05)))
    for _ in range(10):
        self.actuator_buffer.append(delta)
        delayed = self.actuator_buffer.pop(0)
        self.servo_angle = float(dyn.advance_rudder(np.array([self.servo_angle]), np.array([delayed]), IDENTIFIED, 0.05)[0])
    return self.last_action.copy()
```

</details>

---

## 10. Manual driving and the window (`play.py`, `render.py`)

`play.py` drives the environment by hand (arrow keys: the helm holds where it is set, so a steady rate
of turn can be held) or with random actions. Both modes check the observation contract on every step,
so a shape, type or range error appears at once instead of deep into a training run.

<a id="play.check_observation"></a>

### `check_observation()`

Validate one observation against the frozen contract.

```python
check_observation(env, obs, step) -> List[str]
```

**Parameters**

| Name | Type | Meaning |
| --- | --- | --- |
| `env` | `ASVLidarEnv` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |
| `obs` |  | one observation: the arrays of its branches by name |
| `step` | `int` | number of the step, for the message |

**Returns** `List[str]` – one message per problem; empty when the observation is valid

**How it works**

Every observation key must have the declared shape and type, be finite and lie within its declared
bounds; each violation is returned as a message.

`render.py` draws the basin on the right and a telemetry panel on the left. **The panel shows only
values the environment put in `info`** (assembled once in `env._panel_view`), never a separate
computation, so the panel and the logs cannot disagree. Each COLREGs sub-term is shown with the reason
it holds its value, so a zero can be told apart from a stuck gate.

**Used by** `run`

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/play.py#L166"><code>static_dynamic_obstacles/src/play.py</code></a>, lines 166–188 (23 lines)</summary>

```python
def check_observation(env: ASVLidarEnv, obs, step: int) -> List[str]:
    """Validate one observation against the frozen contract.

    Cheap enough to run every step, and this is exactly the place a shape or
    range regression should surface.
    """
    problems = []
    space = env.observation_space
    for key, box in space.spaces.items():
        if key not in obs:
            problems.append(f"step {step}: branch {key!r} missing")
            continue
        v = obs[key]
        if v.shape != box.shape:
            problems.append(f"step {step}: {key} shape {v.shape}, expected {box.shape}")
        if v.dtype != box.dtype:
            problems.append(f"step {step}: {key} dtype {v.dtype}, expected {box.dtype}")
        if not np.all(np.isfinite(v)):
            problems.append(f"step {step}: {key} has non-finite values")
        elif np.any(v < box.low) or np.any(v > box.high):
            problems.append(f"step {step}: {key} out of range "
                            f"[{v.min():.3f}, {v.max():.3f}] vs [{box.low.min()}, {box.high.max()}]")
    return problems
```

</details>

Seven blocks, toggled by the number keys (run, ego, perception, COLREGs, reward, observation health,
clearance); COLREGs and reward are open by default. Colour has four meanings only: red for a class
mismatch or a clip rate above 10 %, amber for an engaged encounter or a COLREGs sub-term above 0.5. The
last 200 steps are kept for scrubbing back and forward.

<sub>Source: [`static_dynamic_obstacles/src/render.py`](../asv-lidar/static_dynamic_obstacles/src/render.py#L54), lines 54–59</sub>

```python
CLIP_WARN = 0.10            # a branch above this is losing gradient
TERM_WARN = 0.50            # a COLREGs sub-term above this is doing real work

BLOCKS = ("run", "ego", "perception", "colregs", "reward", "obs_health", "clearance")
DEFAULT_BLOCKS = frozenset({"colregs", "reward"})
HISTORY = 200               # steps held for the scrub keys
```

<a id="render.Renderer.draw"></a>

### `Renderer.draw()`

Draw one frame of the scene and its panel.

```python
Renderer.draw(env) -> None
```

**Parameters**

| Name | Meaning |
| --- | --- |
| `env` | the environment (`ASVLidarEnv`, or `LiveEnv` on the vessel) |

**How it works**

Draws a frame: the walls, panels, targets with their heading markers, LiDAR beams and boundary rays,
the path, the path-target, look-ahead and goal markers, the own ship with its collision hull, and the
telemetry panel; then waits for the frame rate and, when recording, writes the frame.

<details>
<summary>Source: <a href="../asv-lidar/static_dynamic_obstacles/src/render.py#L134"><code>static_dynamic_obstacles/src/render.py</code></a>, lines 134–190 (57 lines)</summary>

```python
def draw(self, env) -> None:
    if self.display is None:
        self.display = pygame.display.set_mode(self.window_size)

    # Without this the OS never gets its events back and the window is
    # reported as unresponsive.  Callers that read the keyboard pump the
    # queue themselves; this covers everyone who does not.
    pygame.event.pump()

    panel = getattr(env, "last_panel", None)
    if panel is not None and (not self.history or self.history[-1] is not panel):
        self.history.append(panel)

    self.surface.fill(BLACK)
    pygame.draw.rect(self.surface, RED,
                     pygame.Rect(self.panel_width, 0,
                                 self.field_size[0] - 1, self.field_size[1] - 1),
                     width=2)

    for obs in env.obstacles:
        pygame.draw.polygon(self.surface, RED, [self.to_screen(p) for p in obs])

    # Target ships, and the tracker's estimate of each one.
    for target in getattr(env, "targets", ()):
        pygame.draw.polygon(self.surface, ORANGE,
                            [self.to_screen(p) for p in target.hull()])
    for track in getattr(env, "tracks", ()):
        centre = self.to_screen(tuple(track.position))
        pygame.draw.circle(self.surface, WHITE, centre, 4, width=1)
        tip = track.position + track.velocity * 3.0
        pygame.draw.line(self.surface, WHITE, centre, self.to_screen(tuple(tip)), 1)

    self._draw_lidar(env.lidar)
    self._draw_boundary(env)

    path_px = [self.to_screen(p) for p in env.path.points]
    if len(path_px) >= 2:
        pygame.draw.lines(self.surface, GREEN, False, path_px, 2)

    pygame.draw.circle(self.surface, DARK_RED, self.to_screen((env.tgt_x, env.tgt_y)), 3)
    pygame.draw.circle(self.surface, CYAN, self.to_screen((env.lookahead_x, env.lookahead_y)), 3)
    pygame.draw.circle(self.surface, MAGENTA, self.to_screen((env.goal_x, env.goal_y)), 6)

    rotated = pygame.transform.rotozoom(self.icon, -env.asv_h, 1)
    self.surface.blit(rotated, rotated.get_rect(center=self.to_screen((env.asv_x, env.asv_y))))
    pygame.draw.polygon(self.surface, (255, 0, 0),
                        [self.to_screen(p) for p in env.hull_polygon()], width=2)

    if self.panel_width:
        self._draw_panel()

    self.display.blit(self.surface, (0, 0))
    pygame.display.update()
    self.clock.tick(cfg.RENDER_FPS)

    if self.record_video:
        self._write_frame()
```

</details>

---

## 11. Glossary

| Term | Meaning |
| --- | --- |
| **cell** | a group of test episodes of one source, scene and encounter (for example basin head-on, or L2 crossing from port) |
| **DCPA / TCPA** | distance at and time to the closest point of approach |
| **digest** | a SHA-256 fingerprint of a scenario's parameters; a changed scenario has a different digest |
| **episode seed** | the seed that fixes an episode's sensor noise and, for a randomised plant, its hull parameters |
| **field rules** | the conditions for a target a model vessel can sail in the basin: one heading, speed 0.20–1.10 m/s, starts inside and stops short of the walls after the encounter |
| **field sheet** | the set-up of a field case for the crew: leg, panels, own and target starts, target heading and speed |
| **FIX / VAR** | a target at constant speed / the same target with one speed change |
| **identified / randomised plant** | the vessel model identified from field data / drawn per episode from the training randomisation |
| **IQM** | interquartile mean, the mean of the middle 50 % |
| **manifest digest** | the fingerprint of a whole set, over every episode's digest |
| **oracle test** | the check that some manoeuvre starting after the target is first tracked reaches the goal with 0.2 m clearance |
| **separating-axis test** | two convex shapes are apart if their projections on some axis do not overlap |
| **stratified bootstrap** | resampling with replacement within each group, to estimate a confidence interval |

---

## Index

Every class and function explained above, by file.

**`static_dynamic_obstacles/tools/tiers/test_set_builder.py`**

| Name | Purpose |
| --- | --- |
| [`build()`](#test_set_builder.build) | (episodes, report) of a version, "1.0" to "4.0"; version 1 takes about 25 minutes. |
| [`_load()`](#test_set_builder._load) | The cached version, or None if there is none or it does not match its definition. |
| [`_save()`](#test_set_builder._save) | Store a built set beside its definition. |
| [`_manifest_digest()`](#test_set_builder._manifest_digest) | One hash over the scenarios of the whole set. |
| [`_start_clear()`](#test_set_builder._start_clear) | Does the own ship start without contact, and at least `gap` from every panel? |
| [`_features()`](#test_set_builder._features) | A scenario as a vector of fixed length, for measuring how alike two of them are. |
| [`_trim()`](#test_set_builder._trim) | Remove the scenario closest to another of its cell, repeatedly, until `target` remain. |
| [`_oracle_init()`](#test_set_builder._oracle_init) | Prepare one process of the oracle pool. |
| [`_oracle_job()`](#test_set_builder._oracle_job) | Judge one candidate with the oracle. |
| [`_verdict()`](#test_set_builder._verdict) | The oracle's verdict on an episode of version 3: "ok" or the reason to replace it. |
| [`build_v4()`](#test_set_builder.build_v4) | Build version 4: replace every episode the oracle rejects. |
| [`class _Replacements`](#test_set_builder._Replacements) | Draws candidates of the same kind as a replaced episode, each kind from its own seeds. |
| [`_fill_slots()`](#test_set_builder._fill_slots) | A solvable replacement for every slot; returns ({slot: (scenario, seed)}, log of candidates). |

**`static_dynamic_obstacles/tools/tiers/test_set.py`**

| Name | Purpose |
| --- | --- |
| [`write_definition()`](#test_set.write_definition) | `definition.csv` (one row per episode) and `definition.json` (the report of the build). |
| [`main()`](#test_set.main) | Evaluate a policy on the test set, or build the set. |
| [`_reusable()`](#test_set._reusable) | Results of the same controller on the previous version, for the episodes that did not change. |
| [`evaluate()`](#test_set.evaluate) | Run the whole set and write its result files. |

**`static_dynamic_obstacles/tools/tiers/common.py`**

| Name | Purpose |
| --- | --- |
| [`make_controller()`](#common.make_controller) | A new classical controller, or None if `policy` does not name one. |
| [`make_policy()`](#common.make_policy) | A function from the observation to the action: a trained model, a controller or a script. |
| [`run_episode()`](#common.run_episode) | Run one scenario and return its row of `episodes.csv` (with "_traj" if `keep_traj`). |
| [`_init_worker()`](#common._init_worker) | Prepare one process of the pool: environment and model. |
| [`load_model()`](#common.load_model) | A saved policy, loaded with the learner that its run recorded. |
| [`run_pool()`](#common.run_pool) | Run jobs (scenario, seed, policy, obstacles, extra columns) and return their rows. |

**`static_dynamic_obstacles/tools/tiers/episode_record.py`**

| Name | Purpose |
| --- | --- |
| [`EpisodeRecord.__init__()`](#episode_record.EpisodeRecord.__init__) | Start an empty record. |
| [`EpisodeRecord.add()`](#episode_record.EpisodeRecord.add) | Add one step; call it after every `env.step()`. |
| [`EpisodeRecord._add_reward()`](#episode_record.EpisodeRecord._add_reward) | Add the step's reward terms. |
| [`EpisodeRecord._add_clearances()`](#episode_record.EpisodeRecord._add_clearances) | Update the smallest distances to panels, walls and targets. |
| [`EpisodeRecord._add_encounters()`](#episode_record.EpisodeRecord._add_encounters) | Counts the steps with an active encounter; returns whether there is one now. |
| [`EpisodeRecord.trajectories()`](#episode_record.EpisodeRecord.trajectories) | Tracks with the reference path, for the offline COLREGs checks. |
| [`EpisodeRecord.row()`](#episode_record.EpisodeRecord.row) | The episode's result as one row of `episodes.csv`. |

**`static_dynamic_obstacles/src/metrics.py`**

| Name | Purpose |
| --- | --- |
| [`_point_segment_distances()`](#metrics._point_segment_distances) | Distances from each point to each segment. points (n,2), segs (m,2). |
| [`polygon_distance()`](#metrics.polygon_distance) | Exact minimum distance between two convex polygons; 0.0 if they overlap. |
| [`min_obstacle_clearance()`](#metrics.min_obstacle_clearance) | Smallest hull-to-obstacle surface distance, or NaN when there are none. |
| [`lateral_border_clearance()`](#metrics.lateral_border_clearance) | Distance from the hull to the nearer side wall [m]. |
| [`iqm()`](#metrics.iqm) | Interquartile mean: mean of the middle 50 % of the data. |
| [`stratified_bootstrap_ci()`](#metrics.stratified_bootstrap_ci) | Percentile bootstrap interval, resampled within the groups of equal obstacle count. |

**`static_dynamic_obstacles/src/paper2_set.py`**

| Name | Purpose |
| --- | --- |
| [`panel_polygons()`](#paper2_set.panel_polygons) | The three panels of a published layout as squares. |
| [`stop_box()`](#paper2_set.stop_box) | The box the target's hull must stay inside: the basin less the wall margin. |
| [`nominal_check()`](#paper2_set.nominal_check) | The target's nominal run (own ship holding the leg at cruise): closest approach of its hull to a panel, how far its heading turns, when it stops at the wall (None if it never does), and the nominal CPA time. |
| [`field_feasible()`](#paper2_set.field_feasible) | The field rules on one nominal run (see the module docstring). |
| [`speed_profile()`](#paper2_set.speed_profile) | The `T-VS` twin's single speed change: at a random fraction of the drawn TCPA, to a slower or a faster speed (even odds), ramped at the model vessel's acceleration, the final speed kept inside `FIELD_TARGET_SPEED_RANGE` (the other direction if one does not fit; None if neither does). |
| [`varying_twin()`](#paper2_set.varying_twin) | The same scenario with a target that changes speed once. |

**`static_dynamic_obstacles/src/field_test_cases.py`**

| Name | Purpose |
| --- | --- |
| [`flags_for()`](#field_test_cases.flags_for) | The generator flags of a case: the leg, the panels, the field stop box, the crossing side. |
| [`build()`](#field_test_cases.build) | The scenario generator's draw for a case (None if the draw caps out). |
| [`class TestCase`](#field_test_cases.TestCase) | The field test cases, loadable by name (the interface of the July bridge's `test_run.TestCase`). |
| [`simulate()`](#field_test_cases.simulate) | One episode of a case with the deployed policy (deterministic actions), as the suite was verified: the identified plant unless `randomised`, the emergency stop of the environment off, the start at cruise. |

**`static_dynamic_obstacles/src/setups.py`**

| Name | Purpose |
| --- | --- |
| [`which()`](#setups.which) | The set a name belongs to ("field" or "test"), or None if it names neither. |
| [`_test_set()`](#setups._test_set) | Test set v4 as built (`tools/tiers/test_set.py build_v4`), checked against its manifest. |
| [`load()`](#setups.load) | One set-up by name, checked against its record (digest). |
| [`suite()`](#setups.suite) | Every set-up of a set, in its own order. |
| [`env_kwargs()`](#setups.env_kwargs) | `ASVLidarEnv` arguments for the set-up's plant ("identified" or "randomised"; `plant` overrides it). |

**`static_dynamic_obstacles/src/command_line.py`**

| Name | Purpose |
| --- | --- |
| [`parse_args()`](#command_line.parse_args) | `parser.parse_args(argv)` that also refuses a default outside its option's choices, which argparse lets through: a misspelt name in CONFIG stops the script with a message. |

**`static_dynamic_obstacles/src/test_asv.py`**

| Name | Purpose |
| --- | --- |
| [`parse_args()`](#test_asv.parse_args) | The command-line options, with the names of CONFIG as their defaults. |
| [`choose_episodes()`](#test_asv.choose_episodes) | Episodes as {"id", "built" (the scenario), "seed", "class", "about"}. |
| [`validation_set()`](#test_asv.validation_set) | The validation episodes with their training-evaluation seeds, from `results/validation_set/` once built. |
| [`vessel_model()`](#test_asv.vessel_model) | `ASVLidarEnv` arguments for the vessel model asked for, or the set's own. |
| [`main()`](#test_asv.main) | Show the chosen episodes, or record them as a video. |
| [`run_episode()`](#test_asv.run_episode) | Play one episode in the window or to a video. |

**`static_dynamic_obstacles/src/trained_runs.py`**

| Name | Purpose |
| --- | --- |
| [`find_model()`](#trained_runs.find_model) | A `.zip` or a run directory (its `best_model.zip`), named by `model` or by the learner and seed. |
| [`run_config()`](#trained_runs.run_config) | The run's `config.json`; empty when there is none. |
| [`learner_of()`](#trained_runs.learner_of) | From the run's record, else the start of the file name, else `algo`. |
| [`run_label()`](#trained_runs.run_label) | `sacs1_bl3` for runs/sac_formulation_seed1_bl3/best_model.zip; another checkpoint adds its own name. |
| [`frozen_baseline()`](#trained_runs.frozen_baseline) | The frozen configuration the run trained on (baseline-v3 when it does not say). |
| [`install_overlay()`](#trained_runs.install_overlay) | Install the baseline's formulation overlay, if it has one, with its stage schedule. |

**`static_dynamic_obstacles/src/episode_viewer.py`**

| Name | Purpose |
| --- | --- |
| [`class EpisodeViewer`](#episode_viewer.EpisodeViewer) | Shows an environment's frames in the window, records them, or both. |
| [`class _FrameClock`](#episode_viewer._FrameClock) | Replaces the renderer's clock: runs the window at `fps`, or does not wait (None). |

**`static_dynamic_obstacles/src/reference_controller.py`**

| Name | Purpose |
| --- | --- |
| [`hull_separation()`](#reference_controller.hull_separation) | Gap between two inflated hulls [m], a lower bound of the true distance; negative if they overlap. |
| [`ReferenceController._command()`](#reference_controller.ReferenceController._command) | Turn the chosen offset and speed into an action. |

**`static_dynamic_obstacles/src/play.py`**

| Name | Purpose |
| --- | --- |
| [`check_observation()`](#play.check_observation) | Validate one observation against the frozen contract. |

**`static_dynamic_obstacles/src/render.py`**

| Name | Purpose |
| --- | --- |
| [`Renderer.draw()`](#render.Renderer.draw) | Draw one frame of the scene and its panel. |
