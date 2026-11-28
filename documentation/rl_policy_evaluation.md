<!-- Built by documentation/tools/build_code_docs.py from templates/rl_policy_evaluation.md; edit the template, not this file. -->
# RL policy: evaluation

Code reference for how a trained policy is tested in simulation: the test set, the episode runner and
its metrics, the published field layouts, the field test suite run on the water, and the tools for
watching a policy. Paths are under `asv-lidar/static_dynamic_obstacles/`.

| File | Role |
| --- | --- |
| `tools/tiers/test_set.py` | test set v4: how its 1,000 episodes were built, and the evaluation of a policy on it |
| `tools/tiers/common.py` | one evaluation episode with every recorded metric, and the process pool |
| `src/metrics.py` | exact clearance geometry, and the summary statistics of the Paper 2 comparison |
| `src/paper2_set.py` | the three published field layouts L1–L3 and the field rules for a sailable target |
| `src/field_test_cases.py` | the field test suite: 15 named cases, easy_1 … hard_5 |
| `tools/tiers/field_suite.py` | the search that produced the field test suite's cases |
| `src/setups.py` | loads a test-set episode or a field case by name, in one format |
| `src/test_asv.py` | watches a policy on any set, optionally recorded as MP4 |
| `src/reference_controller.py` | a predictive line-of-sight comparator using onboard measurements only |
| `src/play.py`, `src/render.py` | manual driving, and the window with its telemetry panel |

Training and the validation set are in `rl_policy_training.md`; the environment, its `info` keys and
the panel's source (`_panel_view`) in `rl_policy_env.md`.

## Contents

1. Purpose and conventions
2. Test set v4 (`test_set.py`)
3. One evaluation episode (`common.py`)
4. Clearance geometry and summary statistics (`metrics.py`)
5. The published field layouts (`paper2_set.py`)
6. The field test suite (`field_test_cases.py`, `field_suite.py`)
7. Set-ups by name (`setups.py`)
8. Watching a policy (`test_asv.py`)
9. The reference controller (`reference_controller.py`)
10. Manual driving and the window (`play.py`, `render.py`)
11. Glossary

---

## 1. Purpose and conventions

A policy is judged on scenarios it never saw in training or checkpoint selection. Every evaluation
here follows the same rules:

- **Deterministic actions**: the mean of the policy's action distribution (`EpisodeActor`, see
  `rl_policy_training.md`, section 4.4).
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

## 2. Test set v4 (`test_set.py`)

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

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 111-141</sub>

```python
OUT = ROOT / "results" / "test_set"
TARGET_EPISODES = 1000
MAX_CELL_CUT = 0.25
TIER_B_SEED = 400_000                 # frozen_suite.py's headline seed base
SET_VERSION = "1.0"                   # the version being built or evaluated (set by --version)
START_GAP_M = 0.30                    # v2: a regenerated episode's own hull starts this clear of every panel
L1_BO_START_S = 8.0                   # v2: L1 being-overtaken starts 8 m along the leg (y = 10),
                                      # its stern 0.6 m past the (5, 8) panel
CELL_FIXES = {("L1", "BO"): {"own_start_s": L1_BO_START_S}}
V3_FIELD_REPLACE = {"L1": 1 / 3, "L2": 2 / 3, "L3": 2 / 3}   # v3: share of each Paper 2 layout cell given a
                                      # new arrangement (L2/L3 legs are slanted, L1's straight)
V3_FS_STRAIGHT = 0.75                 # v3: of the new field-style episodes, straight legs
V3_FROZEN_REPLACE = 17                # v3: of the 25 slanted frozen-basin episodes that keep all three
                                      # panels at reset, this many replaced by straight ones that also do
V3_NT_ADD = 27                        # v3 balance: no-target field-style episodes added (3 -> 30) ...
V3_OT_DENSE = 70                      # ... and dense field-style overtaking, both in place of overtaking
                                      # episodes with no static obstacle at all (175 of 238 in v2)
V3_FS_SEED_BASE = 450_000             # v3 generator seeds (seed_fn adds 200,000): no other set uses them
V3_FS_EPISODE_SEED = 496_000
V3_FROZEN_SEED_INDEX = 8_500          # frozen_eval namespace index (Tier B uses 0-7,999)
V3_FROZEN_EPISODE_SEED = 497_000
V4_ORACLE = ROOT / "results" / "feasibility" / "oracle_test.csv"   # v4: the oracle verdicts on v3
V4_MARGIN_M = 0.20                    # v4: the clearance a post-tracking solution must keep (oracle MARGIN_M)
V4_FS_SEED_BASE = 600_000             # v4 replacement seed blocks, unused by every other set
V4_FS_EPISODE_SEED = 498_000
V4_FROZEN_SEED_INDEX = 10_500         # frozen_eval index (Tier B 0-7,999; v3 8,500+; Tier A 9,600-9,999)
V4_FROZEN_EPISODE_SEED = 499_000
V4_P2_SEED_BASE = 342_000             # + cell index x 1,000 (the Paper 2 set uses 310,000-339,999)
V4_P2_EPISODE_SEED = 499_500
V4_CANDIDATES = 2                     # replacement candidates drawn per open slot and round
V4_ROUNDS = 8
```

The constants: the target size and largest cut per cell, the frozen suite's seed base, the start gap of
regenerated episodes, the L1 being-overtaken start fix, the version 3 replacement shares, and for each
version its own seed blocks, unused by any other set, so no test episode can coincide with a training,
validation or other test episode.

### 2.2 Building version 4

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 244-253</sub>

```python
def build(env=None):
    """The set, from the cache `results/test_set[/vN]/set_v<version>.pkl` when its
    digest matches `definition.json`, else built and cached (v1 about 25 min)."""
    if SET_VERSION.startswith("4"):
        return build_v4(env)
    if SET_VERSION.startswith("3"):
        return build_v3(env)
    if SET_VERSION.startswith("2"):
        return build_v2(env)
    return build_v1(env)
```

Dispatches to the build of the selected version.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 595-613</sub>

```python
_ORACLE = {}


def _oracle_init():
    import torch
    torch.set_num_threads(1)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    from env import ASVLidarEnv
    _ORACLE["env"] = ASVLidarEnv(render_mode=None, emergency_stop=False)


def _oracle_job(args):
    import oracle_feasibility as of
    slot, built, seed = args
    return slot, of.assess(_ORACLE["env"], built, seed)


def _passes(rep) -> bool:
    return bool(rep["solved_after_track"]) and bool(rep["margin_after_track"])
```

Each process of the oracle pool holds one environment (safety layer off). `_passes` is the version 4
test: solved after tracking, with the margin kept.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 616-650</sub>

```python
def build_v4(env=None, processes: int = 6):
    """v3 with every episode that fails the oracle test replaced (see the docstring)."""
    import pickle
    from concurrent.futures import ProcessPoolExecutor
    import oracle_feasibility as of
    assert abs(of.MARGIN_M - V4_MARGIN_M) < 1e-9, "the oracle's margin is the v4 margin"
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    out = out_dir("4.0")
    cache, meta = out / "set_v4.0.pkl", out / "definition.json"
    if cache.exists() and meta.exists():
        with open(cache, "rb") as fh:
            kept, report = pickle.load(fh)
        if report.get("manifest_digest") == json.loads(meta.read_text()).get("manifest_digest"):
            return kept, report
    if env is None:
        from env import ASVLidarEnv
        env = ASVLidarEnv(render_mode=None, emergency_stop=False)
    v3, v3_report = build_v3(env)
    verdict = pd.read_csv(V4_ORACLE, keep_default_na=False, na_values=[""]).set_index("key")
    missing = [it["test_id"] for it in v3 if f"test:{it['test_id']}" not in verdict.index]
    if missing:
        raise SystemExit(f"{len(missing)} v3 episodes have no oracle verdict, e.g. {missing[:3]}")
    def tier(it):
        r = verdict.loc[f"test:{it['test_id']}"]
        if not (r.n_success > 0 or r.nominal_outcome == "goal"):
            return "unsolvable"
        if not bool(r.solved_after_track):
            return "decided before tracking"
        return "tight" if not bool(r.margin_after_track) else "ok"
    tiers = {it["test_id"]: tier(it) for it in v3}
    out_items = [it for it in v3 if tiers[it["test_id"]] != "ok"]
    print(f"[v4] {len(out_items)} of {len(v3)} v3 episodes fail the oracle test: "
          f"{dict(Counter(tiers[it['test_id']] for it in out_items))}", flush=True)
    # One open slot per excluded episode; candidates are drawn in the main process
    # (cheap) and graded by the oracle in a pool (the cost), round after round.
```

A cached build is reused when its digest matches the recorded definition. Otherwise version 3 is built,
the oracle's verdict on every version 3 episode is read, and each episode is graded `unsolvable`,
`decided before tracking`, `tight` or `ok`. Every episode not `ok` opens a replacement slot.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 651-674</sub>

```python
slots = {i: it for i, it in enumerate(out_items)}
filled, ks, log = {}, {"fs": 0, "frozen": 0, "straight": 0}, []
ks_layout = Counter()

def draw(it):
    if it["source"] == "frozen":
        if it["test_id"].rsplit("-", 1)[-1].startswith("S"):
            b, sd, ks["straight"] = _frozen_straight(env, it["class"], it["variant"], ks["straight"],
                                                     index_base=V4_FROZEN_SEED_INDEX + 5_000,
                                                     episode_base=V4_FROZEN_EPISODE_SEED + 300)
        else:
            b, sd, ks["frozen"] = _frozen_episode(env, it, ks["frozen"])
        return b, sd
    cell = it["cell"]
    code = cell.split("-", 1)[1]
    if cell.startswith("FS-"):
        straight = abs(float(it["built"].slant_realised_deg)) <= 2.0
        b, sd, ks["fs"] = _fs_episode(env, code, it["variant"], straight, ks["fs"],
                                      seed_base=V4_FS_SEED_BASE, episode_base=V4_FS_EPISODE_SEED,
                                      namespace="test_v4")
        return b, sd
    layout = cell.split("-", 1)[0]
    b, sd, ks_layout[cell] = _layout_episode(env, layout, code, it["variant"], ks_layout[cell])
    return b, sd
```

`draw` makes one replacement candidate of the same kind: a frozen-suite episode (straight or slanted)
of the same class and target behaviour, a coupled `FS-` episode of the same encounter, speed variant
and leg type, or a layout episode of the same cell, each from version 4's own seed blocks.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 676-695</sub>

```python
with ProcessPoolExecutor(max_workers=processes, initializer=_oracle_init) as pool:
    for rnd in range(V4_ROUNDS):
        open_slots = [i for i in slots if i not in filled]
        if not open_slots:
            break
        jobs = []
        for i in open_slots:
            for _ in range(V4_CANDIDATES):
                b, sd = draw(slots[i])
                jobs.append((i, b, sd))
        print(f"[v4] round {rnd + 1}: {len(open_slots)} open slots, {len(jobs)} candidates", flush=True)
        for (i, b, sd), (_, rep) in zip(jobs, pool.map(_oracle_job, jobs, chunksize=1)):
            ok = _passes(rep)
            log.append({"slot": i, "replaces": slots[i]["test_id"], "round": rnd + 1, "seed": sd,
                        "passes": ok, **{k: rep[k] for k in ("solved_after_track", "margin_after_track",
                                                             "n_success", "t_track_s", "best_clearance_m")}})
            if ok and i not in filled:
                filled[i] = (b, sd, rep)
if len(filled) < len(slots):
    raise SystemExit(f"[v4] {len(slots) - len(filled)} slots still open after {V4_ROUNDS} rounds")
```

Up to 8 rounds: two candidates per open slot are drawn and graded by the oracle in parallel; the first
passing candidate fills the slot. The build stops with an error if any slot is still open.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 696-730</sub>

```python
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(log).to_csv(out / "replacement_candidates.csv", index=False)
new, made = [], Counter()
for i, it in slots.items():
    b, sd, rep = filled[i]
    if it["source"] == "frozen":
        stem = it["test_id"].rsplit("-", 1)[0]
    elif it["cell"].startswith("FS-"):
        stem = f"FS-{it['cell'].split('-', 1)[1]}-{it['variant']}"
    else:
        stem = f"P2v4-{it['cell']}-{it['variant']}"
    made[stem] += 1
    tid = f"{stem}-R{made[stem]:03d}"
    b.case_id = tid
    new.append({**{k: it[k] for k in ("source", "cell", "class", "stratum", "variant")},
                "built": b, "episode_seed": sd, "test_id": tid, "origin_id": tid,
                "replaces": it["test_id"], "replaced_tier": tiers[it["test_id"]],
                "leg": "straight" if abs(float(b.slant_realised_deg)) <= 2.0 else "slanted"})
    env.reset(seed=sd, options={"generated": b})
    new[-1]["panels"] = len(env.obstacles)
    print(f"[v4] {tid} replaces {it['test_id']} ({tiers[it['test_id']]})", flush=True)
drop = {it["test_id"] for it in out_items}
kept = [it for it in v3 if it["test_id"] not in drop] + new
digests = {it["test_id"]: it["built"].digest() for it in kept}
blob = json.dumps(digests, sort_keys=True, separators=(",", ":"))
report = {"version": "4.0", "base": "3.0", "base_digest": v3_report["manifest_digest"],
          "episodes": len(kept), "distinct_scenarios": v3_report.get("distinct_scenarios"),
          "removed_near_duplicates": v3_report.get("removed_near_duplicates"),
          "oracle": str(V4_ORACLE.relative_to(ROOT)), "margin_m": V4_MARGIN_M,
          "excluded_by_tier": dict(Counter(tiers[t] for t in drop)), "replaced": sorted(drop),
          "new": [it["test_id"] for it in new], "candidates_graded": len(log),
          "manifest_digest": hashlib.sha256(blob.encode()).hexdigest()}
with open(cache, "wb") as fh:
    pickle.dump((kept, report), fh)
return kept, report
```

Each replacement gets an identifier ending in `-R<nnn>` and records which episode it replaces and why.
The new set is version 3 minus the dropped episodes plus the replacements. The **manifest digest** is
the SHA-256 of every episode's scenario digest: any change to any episode changes it. The set and its
report are cached.

### 2.3 Records and evaluation

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 733-741</sub>

```python
def _write_definition(kept, report):
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    rows = [{k: it[k] for k in ("test_id", "origin_id", "source", "cell", "class", "stratum", "variant",
                                "episode_seed")} | {"nn_distance": it.get("nn_distance"), "panels": _panels(it),
                                                     "leg": "straight" if abs(float(it["built"].slant_realised_deg)) <= 2.0 else "slanted",
                                                     "digest": it["built"].digest()} for it in kept]
    pd.DataFrame(rows).to_csv(out / "definition.csv", index=False)
    (out / "definition.json").write_text(json.dumps(report, indent=1, default=str))
```

`definition.csv` lists every episode (identifier, source, cell, class, variant, episode seed, panel
count, leg type, scenario digest); `definition.json` holds the build report and the manifest digest.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 744-752</sub>

```python
def _summary(d: pd.DataFrame, group) -> pd.DataFrame:
    g = d.groupby(group)
    return pd.DataFrame({
        "n": g.size(),
        "success": g.apply(lambda x: (x.outcome == "goal").mean(), include_groups=False),
        "coll_target": g.collided_target.mean(),
        "coll_other": g.apply(lambda x: (x.collided & ~x.collided_target).mean(), include_groups=False),
        "timeout": g.apply(lambda x: (x.outcome == "timeout").mean(), include_groups=False),
    }).round(3)
```

Per group: the episode count, success rate, target-collision rate, other-collision rate (boundary or
panel) and time-out rate.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 755-793</sub>

```python
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true", help="write the set definition only")
    ap.add_argument("--version", choices=("1", "2", "3", "4"), default="4")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--policy", help="classical comparator(s) instead of a model, comma-separated: "
                                     "los_dwa, colregs_vo, encounter_vo, reference")
    ap.add_argument("--tag")
    ap.add_argument("--safety", choices=("off", "on", "both"), default="off")
    ap.add_argument("--safety-version", type=int, default=1)
    ap.add_argument("--processes", type=int, default=3,
                    help="evaluation processes (default 3: a training run shares the CPU)")
    args = ap.parse_args()
    global SET_VERSION
    SET_VERSION = args.version + ".0"
    t0 = time.time()
    kept, report = build()
    _write_definition(kept, report)
    comp = pd.DataFrame([{k: it[k] for k in ("source", "cell", "variant")} for it in kept])
    if report.get("regenerated"):
        print(f"v2: {len(report['start_in_contact'])} episodes started in contact and were replaced: "
              f"{report['regenerated']}", flush=True)
    print(f"test set {SET_VERSION}: {len(kept)} episodes from {report['distinct_scenarios']} distinct "
          f"scenarios ({report['removed_near_duplicates']} near-duplicates removed), digest "
          f"{report['manifest_digest'][:16]}, built in {time.time() - t0:.0f} s", flush=True)
    print(comp.groupby(["source", "cell"]).size().to_string(), flush=True)
    if args.build or not (args.model or args.policy):
        return 0
    if args.policy:
        policies = [p.strip() for p in args.policy.split(",")]
        for policy in policies:
            # `--tag` names a single comparator's run (comparators v2: encounter_vo_v2,
            # los_dwa_v2), so a new settings file never overwrites or reuses an older run.
            tag = args.tag if args.tag and len(policies) == 1 else policy
            evaluate(kept, report, policy=policy, tag=tag, args=args, t0=time.time())
        return 0
    model = args.model if args.model.is_absolute() else ROOT / args.model
    evaluate(kept, report, model=model, tag=args.tag or model.parent.name, args=args, t0=t0)
    return 0
```

The default is version 4, the current set (`--version` selects an earlier one). With `--model` it evaluates a policy,
with `--policy` one or more classical comparators, with neither it only writes the definition.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 796-811</sub>

```python
def _reusable(tag, mode, kept):
    """v2: the same controller's v1 rows for the episodes v2 shares with v1 (same
    test id, scenario digest and seed).  Evaluation is deterministic: SAC's v1 run
    reproduced all 1,000 of its earlier frozen-suite and Paper 2 rows."""
    if SET_VERSION.startswith("1"):
        return None
    prev = {"2": "1.0", "3": "2.0", "4": "3.0"}[SET_VERSION[0]]    # the version this one is built on
    v1_rows, v1_def = out_dir(prev) / tag / "episodes.csv", out_dir(prev) / "definition.csv"
    if not (v1_rows.exists() and v1_def.exists()):
        return None
    rows = pd.read_csv(v1_rows)
    if "safety" in rows:
        rows = rows[rows.safety == mode]
    same = pd.read_csv(v1_def).set_index("test_id").digest.to_dict()
    ids = {it["test_id"] for it in kept if same.get(it["test_id"]) == it["built"].digest()}
    return rows[rows.test_id.isin(ids)]
```

Evaluation is deterministic, so rows of the previous version are reused for episodes whose identifier,
scenario digest and seed are unchanged; only new episodes are run.

<sub>`static_dynamic_obstacles/tools/tiers/test_set.py`, lines 814-854</sub>

```python
def evaluate(kept, report, *, tag, args, t0, model=None, policy="model"):
    out = out_dir() / tag
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for mode in (("off", "on") if args.safety == "both" else (args.safety,)):
        reuse = _reusable(tag, mode, kept)
        done = set(reuse.test_id) if reuse is not None else set()
        jobs = [(it["built"], it["episode_seed"], policy, None,
                 {**{k: it[k] for k in ("test_id", "origin_id", "source", "cell", "stratum", "variant")},
                  "_keep_traj": True})
                for it in kept if it["test_id"] not in done]
        if done:
            print(f"[{tag}] reusing {len(done)} rows of the previous version; evaluating {len(jobs)} episodes", flush=True)
        rows = run_pool(jobs, model_path=model, processes=args.processes,
                        overrides={"EMERGENCY_STOP_ENABLED": mode == "on",
                                   "SAFETY_VERSION": int(args.safety_version)}) if jobs else []
        # The true trajectories go to their own file, for the offline COLREGs checks
        # (tools/diagnostics/colregs_compliance.py), not into the CSV.
        trajs = {r["test_id"]: r.pop("_traj") for r in rows if "_traj" in r}
        if trajs:
            np.savez_compressed(out / f"trajectories_{mode}.npz",
                                **{f"{tid}|{k}": v for tid, tr in trajs.items() for k, v in tr.items()})
        f = pd.DataFrame(rows)
        f["safety"] = mode
        if reuse is not None and len(reuse):
            f = pd.concat([reuse.assign(safety=mode), f], ignore_index=True)
        frames.append(f)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(out / "episodes.csv", index=False)
    pd.set_option("display.width", 200)
    text = [f"Test set {SET_VERSION} ({tag}) -- {model.relative_to(ROOT) if model else 'classical: ' + policy}",
            f"{len(kept)} episodes, digest {report['manifest_digest'][:16]}, {time.time() - t0:.0f} s", "",
            "-- overall", _summary(d, "safety").to_string(), ""]
    for mode in d.safety.unique():
        x = d[d.safety == mode]
        text += [f"-- by source (safety {mode})", _summary(x, "source").to_string(), "",
                 f"-- by cell (safety {mode})", _summary(x, ["source", "cell"]).to_string(), "",
                 f"-- by variant (safety {mode})", _summary(x, ["source", "variant"]).to_string(), ""]
    body = "\n".join(text) + "\n"
    (out / "summary.txt").write_text(body, encoding="utf-8")
    print(body, flush=True)
```

For each safety-layer mode: run every episode in the pool (section 3) with the safety layer switched in
every worker, keep each episode's true trajectories in `trajectories_<mode>.npz` (for the offline
COLREGs checks), and write `episodes.csv` and `summary.txt` (overall, by source, by cell and by
variant) to `results/test_set/v4/<tag>/`.

---

## 3. One evaluation episode (`common.py`)

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 107-120</sub>

```python
def make_controller(policy: str):
    if policy == "los_dwa":
        from classical.los_dwa import LosDwaController
        return LosDwaController()
    if policy == "colregs_vo":
        from classical.colregs_vo import ColregsVOController
        return ColregsVOController()
    if policy == "encounter_vo":
        from classical.encounter_vo import EncounterVOController
        return EncounterVOController()
    if policy == "reference":
        from reference_controller import ReferenceController
        return ReferenceController()
    return None
```

The comparators a test can run instead of a model: line-of-sight with a dynamic window (`los_dwa`), two
velocity-obstacle controllers (`colregs_vo`, `encounter_vo`) and the reference controller (section 9).

### 3.1 `run_episode`

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 126-160</sub>

```python
def run_episode(env, built, seed: int, policy: str, model=None, obstacles: Optional[int] = None,
                keep_traj: bool = False) -> Dict:
    if obstacles is not None:
        env.forced_num_obs = int(obstacles)
    obs, _ = env.reset(seed=seed, options={"generated": built})
    total, col, speeds, steps, ctes = 0.0, 0.0, [], 0, []
    frames = Counter()
    integrals = Counter()
    # Reward scale audit (Table R7, decision S19, 2026-10-24): the weighted episode
    # integral of every reward term and the steps on which each term was non-zero,
    # read from the per-step breakdown the environment already reports.
    reward_int, reward_active = Counter(), Counter()
    first_engaged_cls, port_sense_frames, engaged_frames = None, 0, 0
    stops, stop_steps, r_path_max = [], [], 0.0
    min_range = float("inf")
    last_events = 0
    # Paper 2's per-episode metrics (src/metrics.py, the same definitions) plus the
    # target-ship ones, added 2026-10-08 for the paper's results table.
    import metrics as pm
    rudder_cmd: List[float] = []
    min_obs_clear = min_bnd_clear = min_tgt_clear = float("inf")
    dom_max, dom_steps, viol_steps = 0.0, 0, 0
    # true trajectories for the per-rule COLREGs checks (first target only; one per episode)
    own_xy, own_h, own_u, tgt_xy, tgt_h, engaged_now = [], [], [], [], [], []

    def record_state(engaged_flag: bool) -> None:
        own_xy.append((env.asv_x, env.asv_y))
        own_h.append(float(env.asv_h))
        own_u.append(float(env.speed_mps))
        if env.targets:
            tgt_xy.append((env.targets[0].x, env.targets[0].y))
            tgt_h.append(float(env.targets[0].heading))
        engaged_now.append(engaged_flag)

    record_state(False)
```

Resets the environment on the stored scenario and seed, and prepares the accumulators. `record_state`
stores the true own and target poses at every step, for the per-rule COLREGs checks computed offline.

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 161-221</sub>

```python
actor = tf.EpisodeActor(model) if policy == "model" else None
controller = make_controller(policy)
while True:
    if policy == "model":
        action = actor(obs)
    elif controller is not None:
        action = controller.action(env, obs)
    elif policy == "follower":
        action = follower_action(env)
    elif policy == "compliant":
        action = colregs_action(env, +1)
    elif policy == "wrong_way":
        action = colregs_action(env, -1)
    else:
        raise ValueError(policy)
    obs, reward, term, trunc, info = env.step(action)
    steps += 1
    total += float(reward)
    col += float(info["reward/weighted/col"])
    for name in REWARD_TERMS:
        value = float(info.get(f"reward/weighted/{name}", 0.0))
        reward_int[name] += value
        reward_active[name] += int(value != 0.0)
    reward_int["terminal"] += float(info.get("reward/terminal", 0.0))
    reward_int["intervention"] += float(info.get("reward/intervention", 0.0))
    speeds.append(float(info["speed_mps"]))
    ctes.append(float(env.cross_track_error))
    r_path_max = max(r_path_max, abs(float(info["r_path_radps"])))
    violating = False
    for part in COLREGS_PARTS:
        value = float(info.get(f"colregs/v_{part}", 0.0))
        frames[part] += int(value > 0.0)
        integrals[part] += value
        violating = violating or value > 0.0
    viol_steps += int(violating)
    rudder_cmd.append(float(np.clip(action[0], -1.0, 1.0)))
    hull = env.hull_polygon()
    if env.obstacles:
        min_obs_clear = min(min_obs_clear, pm.min_obstacle_clearance(hull, env.obstacles))
    min_bnd_clear = min(min_bnd_clear, float(env._hull_boundary_distance(hull)))
    for t in env.targets:
        min_tgt_clear = min(min_tgt_clear, pm.polygon_distance(hull, t.hull()))
    intrusion = float(getattr(env.last_reward_state, "dom_intrusion", 0.0) or 0.0)
    dom_max = max(dom_max, intrusion)
    dom_steps += int(intrusion > 0.0)
    any_engaged = False
    for ctx in env.encounter_contexts.values():
        any_engaged = any_engaged or bool(ctx.engaged)
        if ctx.engaged and ctx.tcpa > 0.0:
            engaged_frames += 1
            first_engaged_cls = first_engaged_cls or str(ctx.cls)
            port_sense_frames += int(ctx.compliant_turn_sense < 0 and str(ctx.cls) != "overtaking")
    record_state(any_engaged)
    if int(info["estop/events"]) > last_events:
        last_events = int(info["estop/events"])
        stops.append(env.estop.events[-1].reason)
        stop_steps.append(steps)
    for t in env.targets:
        min_range = min(min_range, math.hypot(t.x - env.asv_x, t.y - env.asv_y))
    if term or trunc:
        break
```

Each step: choose the action (model, comparator or one of the scripted test policies), step, then
accumulate:

- the return, the weighted COLREGs penalty, and every reward term's weighted integral and active steps
  (the reward scale audit);
- the frames and integral of each COLREGs violation part;
- the rudder command, and the exact hull clearances to panels, walls and targets (section 4);
- the ship-domain intrusion (deepest and time inside), from the reward's state;
- the engaged encounters and how often the compliant turn was to port outside an overtake;
- emergency stops and their reasons, and the closest range to any target.

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 222-284</sub>

```python
ct = float(getattr(built, "ct_deg", 0.0))
outcome = (f"collision:{info['collision_kind']}" if info["collided"] else
           "goal" if info["reached_goal"] else "timeout")
# The true trajectories, for the per-rule COLREGs checks computed offline
# (tools/diagnostics/colregs_compliance.py); kept only when a caller asks (`_job`).
traj = {"own_x": np.array([p[0] for p in own_xy], np.float32),
        "own_y": np.array([p[1] for p in own_xy], np.float32),
        "own_h": np.array(own_h, np.float32), "own_u": np.array(own_u, np.float32),
        "engaged": np.array(engaged_now, bool),
        "path": np.asarray(env.path.points, np.float32)}
if tgt_xy and len(tgt_xy) == len(own_xy):
    traj.update(tgt_x=np.array([p[0] for p in tgt_xy], np.float32),
                tgt_y=np.array([p[1] for p in tgt_xy], np.float32), tgt_h=np.array(tgt_h, np.float32))
row = {
    "policy": policy, "class": built.encounter_class, "width": float(built.nominal_width),
    "dcpa_m": float(getattr(built, "dcpa_m", 0.0)), "ct_deg": ct,
    "crossing_side": ("port" if ct < 180.0 else "starboard") if built.encounter_class == "crossing" else "",
    "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
    "crossing_escapable": getattr(built, "crossing_escapable", None),
    "outcome": outcome, "collided": bool(info["collided"]),
    "collided_target": info["collision_kind"] == "target",
    "steps": steps, "return": total, "colregs_integral": col,
    **{f"frames_v_{p}": frames[p] for p in COLREGS_PARTS},
    **{f"integral_v_{p}": integrals[p] for p in COLREGS_PARTS},
    "mean_speed": float(np.mean(speeds)), "max_speed": float(np.max(speeds)),
    "min_target_range": min_range,
    "rms_cte": float(np.sqrt(np.mean(np.square(ctes)))),
    "estops": len(stops), "estop_reasons": " | ".join(stops),
    "safety_v2_steps": int(getattr(env, "safety_v2_steps", 0)),
    "safety_v2_brake_steps": int(getattr(env, "safety_v2_brake_steps", 0)),
    "estop_then_target_collision": bool(stops) and info["collision_kind"] == "target",
    "first_engaged_cls": first_engaged_cls or "never",
    "engaged_frames": engaged_frames,
    "p_port_sense": port_sense_frames / max(engaged_frames, 1),
    "ever_port_sense_non_overtaking": port_sense_frames > 0,
    "r_path_max": r_path_max,
    # --- the paper's results table (Paper 2 definitions, src/metrics.py) ----------
    "completion_time_s": steps * float(cfg.UPDATE_RATE),
    "min_speed": float(np.min(speeds)),
    "path_length_m": pm._polyline_length(env.asv_path),
    "path_efficiency": (pm._polyline_length(env.asv_path) / float(env.path.length)
                        if float(env.path.length) > 1e-6 else float("nan")),
    "min_obstacle_clearance": min_obs_clear if math.isfinite(min_obs_clear) else float("nan"),
    "min_boundary_clearance": min_bnd_clear if math.isfinite(min_bnd_clear) else float("nan"),
    "mean_abs_rudder_rate": (float(np.mean(np.abs(np.diff(np.asarray(rudder_cmd) * pm.MAX_RUD_ANGLE))))
                             / float(cfg.UPDATE_RATE) if len(rudder_cmd) > 1 else 0.0),
    "rudder_saturation_fraction": float(np.mean(np.abs(np.asarray(rudder_cmd)) >= pm.SATURATION_THRESHOLD)),
    "control_effort": float(np.sum(np.square(rudder_cmd)) * float(cfg.UPDATE_RATE)),
    # target ship (true positions): hull-to-hull clearance, ship-domain intrusion
    # (deepest, as a fraction of the domain radius, and time inside), time with a
    # COLREGs penalty term active
    "min_target_clearance": min_tgt_clear if math.isfinite(min_tgt_clear) else float("nan"),
    "domain_intrusion_max": dom_max,
    "domain_time_s": dom_steps * float(cfg.UPDATE_RATE),
    "colregs_violation_time_s": viol_steps * float(cfg.UPDATE_RATE),
    # reward scale audit (Table R7): weighted episode integral per term, the terminal
    # and safety-layer rewards, and the steps on which each term was non-zero
    **{f"reward_int_{n}": reward_int[n] for n in (*REWARD_TERMS, "terminal", "intervention")},
    **{f"reward_active_{n}": reward_active[n] for n in REWARD_TERMS},
}
if keep_traj:
    row["_traj"] = traj
return row
```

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

### 3.2 The pool

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 293-316</sub>

```python
def _init_worker(model_path: Optional[str], overrides: Optional[Dict] = None) -> None:
    import torch
    torch.set_num_threads(1)
    for name, value in (overrides or {}).items():
        setattr(cfg, name, value)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    from env import ASVLidarEnv
    _WORKER["env"] = ASVLidarEnv(render_mode=None)
    if overrides and "EMERGENCY_STOP_ENABLED" in overrides:
        # The constructor default is bound at import; apply the switch directly.
        _WORKER["env"].estop_enabled = bool(overrides["EMERGENCY_STOP_ENABLED"])
    if overrides and "LOW_SPEED_START_FRAC" in overrides:
        # F70: force episodes to start slow or at rest (a constructor argument too).
        _WORKER["env"].low_speed_start_frac = float(overrides["LOW_SPEED_START_FRAC"])
    _WORKER["model"] = None
    if model_path:
        _WORKER["model"] = load_model(model_path)
        # A run that trained with run-time switches (fix 1) is evaluated with them.
        import json
        from pathlib import Path as _P
        run_cfg = _P(model_path).parent / "config.json"
        if run_cfg.exists():
            for name, value in (json.loads(run_cfg.read_text()).get("constant_overrides") or {}).items():
                setattr(cfg, name, value)
```

Each worker process holds one environment and the model, limited to one PyTorch thread. `overrides`
set `constants` values in every worker, for A/B switches such as the safety layer. A run trained with
run-time switches is evaluated with them.

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 319-327</sub>

```python
def load_model(model_path):
    """Load a saved policy with the learner its run recorded (any of the five)."""
    import json
    from pathlib import Path as _P
    algo = "ppo"
    config = _P(model_path).parent / "config.json"
    if config.exists():
        algo = json.loads(config.read_text()).get("algo", "ppo")
    return tf.ALGORITHMS[algo].load(str(model_path), device="cpu")
```

Loads a model with the learner its run recorded.

<sub>`static_dynamic_obstacles/tools/tiers/common.py`, lines 339-347</sub>

```python
def run_pool(jobs: List, model_path: Optional[str] = None, processes: int = None,
             overrides: Optional[Dict] = None) -> List[Dict]:
    """jobs: (built, seed, policy, obstacles, extra-columns) tuples.  `overrides`
    sets `constants` attributes in every worker, for A/B switches."""
    processes = processes or max(1, min(10, (os.cpu_count() or 2) - 2))
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    with ProcessPoolExecutor(max_workers=processes, initializer=_init_worker,
                             initargs=(str(model_path) if model_path else None, overrides)) as pool:
        return list(pool.map(_job, jobs, chunksize=1))
```

Runs the episode jobs in a process pool, one episode per task, results in job order.

---

## 4. Clearance geometry and summary statistics (`metrics.py`)

The environment does not report true clearances: the nearest value it exports is a LiDAR beam range,
measured from a sensor 0.86 m ahead of the vessel origin, which on a spot check read 0.52 m where the
hull was 0.09 m from the panel. The clearances are therefore computed exactly from the polygons.

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 40-53</sub>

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

The distance from every point to every segment, vectorised. With $a, b$ a segment's ends and $p$ a
point, the closest point is $a + t(b-a)$ with
$t = \operatorname{clip}\!\left(\frac{(p-a)\cdot(b-a)}{\lVert b-a\rVert^2}, 0, 1\right)$.

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 56-64</sub>

```python
def polygon_distance(poly_a: Sequence, poly_b: Sequence) -> float:
    """Exact minimum distance between two convex polygons; 0.0 if they overlap."""
    if _polygons_intersect(list(poly_a), list(poly_b)):
        return 0.0
    a = np.asarray(poly_a, dtype=np.float64)
    b = np.asarray(poly_b, dtype=np.float64)
    d1 = _point_segment_distances(a, b, np.roll(b, -1, axis=0))
    d2 = _point_segment_distances(b, a, np.roll(a, -1, axis=0))
    return float(min(d1.min(), d2.min()))
```

For two convex polygons that do not overlap, the minimum distance is attained between a vertex of one
and an edge of the other, so the smallest vertex-to-edge distance in both directions is exact. Overlap
gives 0.

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 67-71</sub>

```python
def min_obstacle_clearance(hull: Sequence, obstacles: Sequence) -> float:
    """Smallest hull-to-obstacle surface distance, or NaN when there are none."""
    if not obstacles:
        return float("nan")
    return min(polygon_distance(hull, obs) for obs in obstacles)
```

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 74-85</sub>

```python
def lateral_border_clearance(hull: Sequence, bounds) -> float:
    """Distance from the hull to the nearer *side* wall.

    The environment's `true_border_clearance` minimises over all four walls,
    which makes it dominated by the start pose: START_Y = 2.0 minus an inflated
    hull half-length of 1.0125 floors it at ~0.9875 m in every episode before
    the controller acts.  The lateral component is the one that actually
    measures corridor keeping.  See BASELINES_NOTES.md section 9.
    """
    xs = [p[0] for p in hull]
    lo, hi = (0.0, float(bounds)) if np.isscalar(bounds) else bounds
    return float(min(min(xs) - lo, hi - max(xs)))
```

The hull's distance to the nearer side wall. The all-wall clearance is dominated by the start pose
(the start line is 2 m from the end wall), so the lateral component is the one that measures corridor
keeping.

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 245-255</sub>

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

The interquartile mean: the mean of the values between the 25th and 75th percentiles, robust to a few
extreme episodes.

<sub>`static_dynamic_obstacles/src/metrics.py`, lines 258-285</sub>

```python
def stratified_bootstrap_ci(values: np.ndarray, strata: np.ndarray,
                            statistic=np.mean, n_boot: int = 10_000,
                            alpha: float = 0.05,
                            rng: Optional[np.random.Generator] = None):
    """Percentile bootstrap CI, resampling within strata.

    Layout difficulty varies systematically with obstacle count, so resampling
    the pooled set would let a draw over- or under-represent a group and inflate
    the interval.  Resampling within each obstacle-count group preserves the
    design of the evaluation set.
    """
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

A percentile bootstrap confidence interval: the statistic is recomputed on 10,000 resamples, each drawn
with replacement **within each stratum** (obstacle count), and the 2.5th and 97.5th percentiles are
returned. Resampling within strata keeps the set's design, since difficulty varies with obstacle count.

`EpisodeRecorder` and `summarise` are the per-episode recorder and per-method summary of the Paper 2
comparison; the Paper 3 runner (section 3) uses the same definitions through the functions above.

---

## 5. The published field layouts (`paper2_set.py`)

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 71-99</sub>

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

The three layouts of the published field trials, measured from the published figure (calibrated on the
10 × 25 m workspace, ±0.02 m) and rounded to 0.1 m. Each has a leg from $y = 2$ to $y = 22$ m and three
1 m square panels. L1 is straight; L2 and L3 are slanted by 14°.

| Layout | Leg | Panel centres (m) |
| --- | --- | --- |
| L1 | (5, 2) → (5, 22) | (5.0, 8.0), (7.2, 15.7), (2.0, 16.5) |
| L2 | (3, 2) → (8, 22) | (2.0, 8.5), (7.2, 9.3), (6.0, 17.0) |
| L3 | (7, 2) → (2, 22) | (1.5, 8.5), (6.5, 8.5), (5.0, 17.0) |

`ENCOUNTERS` maps the five codes (HO, CRP, CRS, OT, BO) to the generator's class and crossing side.

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 102-105</sub>

```python
def panel_polygons(layout: str) -> List[List[Tuple[float, float]]]:
    h = 0.5 * PANEL_SIZE_M
    return [[(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
            for x, y in LAYOUTS[layout]["panels"]]
```

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 147-151</sub>

```python
def stop_box() -> List[float]:
    """The box the target's hull must stay inside: the basin less the wall margin."""
    import constants as cfg
    m = ct.FIELD_WALL_MARGIN_M
    return [m, cfg.MAP_WIDTH - m, m, cfg.MAP_HEIGHT - m]
```

**The field rules.** A target scenario must be one a second model vessel can actually sail in the
basin:

- the target hull starts at least the wall margin inside the walls;
- it holds **one heading** for the whole run;
- it stops short of the wall (the stop box), and the encounter is over a set time before it does;
- its speed, and a varying-speed twin's final speed, lie in 0.20–1.10 m/s.

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 154-170</sub>

```python
def nominal_check(env, built, episode_seed: int) -> dict:
    """The target's nominal run (own ship holding the leg at cruise): closest
    approach of its hull to a panel, how far its heading turns, when it stops at
    the wall (None if it never does), and the nominal CPA time."""
    env.reset(seed=episode_seed, options={"generated": built})
    nom = nominal_encounter(env)
    trk = nom["target"]
    if not len(trk):
        return {"clearance": np.inf, "turned": 0.0, "t_stop": None, "cpa_t": None}
    every = max(1, int(round(0.5 / nom["dt"])))
    panels = [np.asarray(p) for p in env.obstacles]
    clearance = min(polygon_distance(tgt.hull_polygon(*trk[k]), p)
                    for k in range(0, len(trk), every) for p in panels)
    moved = np.hypot(np.diff(trk[:, 0]), np.diff(trk[:, 1])) > 1e-9
    t_stop = None if moved.all() else float(np.argmin(moved) * nom["dt"])
    return {"clearance": clearance, "turned": nom["turned_deg"], "t_stop": t_stop,
            "cpa_t": nom.get("cpa_t")}
```

Runs the scenario once with the own ship holding its leg at cruise (`nominal_encounter`) and returns the
target hull's closest approach to a panel, how far its heading turned, when it stopped at the wall, and
the time of the closest point of approach.

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 173-179</sub>

```python
def field_feasible(check: dict) -> bool:
    """The field rules on one nominal run (see the module docstring)."""
    if check["clearance"] < ct.TARGET_PANEL_CLEARANCE_M or check["turned"] > ct.FIELD_MAX_TURN_DEG:
        return False
    if check["t_stop"] is not None and check["t_stop"] < check["cpa_t"] + ct.FIELD_POST_CPA_S:
        return False
    return True
```

Applies the field rules to that run: panel clearance, heading change, and the stop after the encounter.

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 192-210</sub>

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

The varying-speed twin's single speed change: at a random fraction of the drawn TCPA, to a slower or
faster speed (even odds, the other direction if one does not fit the field range), ramped at the model
vessel's acceleration. It depends only on the scenario's seed, so the twin is reproducible.

<sub>`static_dynamic_obstacles/src/paper2_set.py`, lines 213-221</sub>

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

The same scenario with the speed profile: only the target's speed differs, so the pair isolates its
effect.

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

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 63-74</sub>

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

The modes, encounter numbering, layouts per mode, the open leg, the L1 being-overtaken start fix (the
default start would place the own ship on the (5, 8) panel), and the generator stage and seed namespace.

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 93-103</sub>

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

The generator flags of a case: the leg, the panels as fixed obstacles, the target stop box, the
start fix where it applies, and the crossing side.

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 106-117</sub>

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

The generator's draw for a case, a constant-velocity target on the fixed layout. The same call builds
the candidates during the search and the cases here, so a case is rebuilt exactly.

### 6.2 The case records

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 120-148</sub>

```python
# ---------------------------------------------------------------------------
# The cases (written by tools/tiers/field_suite.py --write; do not edit by hand)
# ---------------------------------------------------------------------------
# Per case: the draw (layout, encounter, generator seed), the episode seed and the scenario's
# digest; the field set-up (own ship at t = 0 at cruise, target start, heading and speed; times
# from the moment the own ship passes `own_at_t0`); and the simulated verification of the
# deployed policy: `nominal` on the identified plant over sensor-noise seeds, `robust` with the
# plant drawn from the training randomisation and the start and the target's launch perturbed.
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

Each record holds:

- **the draw**: layout, encounter, generator seed, episode seed and the scenario digest;
- **the field set-up**: the own ship's position and heading at $t = 0$ (at cruise), the target's start,
  heading and speed, and the predicted TCPA and DCPA, with times counted from the moment the own ship
  passes `own_at_t0`;
- **the simulated verification** of the deployed policy: `nominal` (identified plant, over 10
  sensor-noise seeds), `robust` (randomised plant, start and target launch perturbed), whether the
  nominal run meets the rule conditions of the COLREGs check, its duration and closest target range.

The records are written by `field_suite.py --write` between the `BEGIN CASES` and `END CASES` markers.

### 6.3 The selection (`field_suite.py`)

Each cell draws candidates under the field rules and the test set's start check (own hull 0.30 m clear
of every panel), from its own seed block. A candidate is kept when the deployed policy reaches the goal
on the identified plant on every nominal seed. The **robust** score repeats the case with the plant
drawn from the training randomisation, the start heading and lateral position perturbed and the target
launched early or late, the set-up errors of the field. Per case the selection takes the most robust
kept candidate, then one whose nominal run meets the rule conditions, then the smallest drawn DCPA, the
encounter that most needs a manoeuvre.

### 6.4 Access

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 419-464</sub>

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

The interface the field bridge reads (the same as the July bridge's `TestCase`): the case names by mode,
the leg, the panels, the target, the scenario with its episode seed (rebuilt and checked against the
recorded digest, so a changed generator or constant is detected), and the **field sheet**: what the
crew sets up for the run (leg, panel centres, own ship and target starts, target heading and speed, the
wall margin at which the target stops, and the closest-approach time).

<sub>`static_dynamic_obstacles/src/field_test_cases.py`, lines 474-516</sub>

```python
def simulate(name: str, *, seed: Optional[int] = None, randomised: bool = False, render: bool = False,
             model_path: Path = DEFAULT_MODEL, model=None) -> Dict:
    """One episode of a case with the deployed policy (deterministic actions), as the suite was
    verified: the identified plant unless `randomised`, the emergency stop of the environment
    off, the start at cruise.  Returns the outcome and a few metrics."""
    import numpy as np
    import curriculum
    import train_formulation as tf
    from env import ASVLidarEnv
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    if model is None:
        import json
        config = Path(model_path).parent / "config.json"
        algo = json.loads(config.read_text()).get("algo", "sac") if config.exists() else "sac"
        model = tf.ALGORITHMS[algo].load(str(model_path), device="cpu")
    import constants as cfg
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

One episode of a case with the deployed policy, as the suite was verified: identified plant (unless
`randomised`), the environment's emergency stop off, the start at cruise. `main()` lists the cases,
prints a field sheet, or simulates cases over several seeds (exit status 1 if any fails).

---

## 7. Set-ups by name (`setups.py`)

<sub>`static_dynamic_obstacles/src/setups.py`, lines 1-31</sub>

```python
"""Environment set-ups by name: one format for the test set and the field test suite.

A set-up is everything `ASVLidarEnv.reset` needs to replay an episode, with its name:

    {"id": "medium_2", "built": <scenario.Scenario>, "seed": 886037, "class": "crossing",
     "about": "field suite, medium, L1, crossing, target to starboard (give way)",
     "set": "field", "plant": "identified"}

    env = ASVLidarEnv(render_mode=None, emergency_stop=False, **setups.env_kwargs(s))
    obs, _ = env.reset(seed=s["seed"], options={"generated": s["built"]})

`plant` is the vessel model the set is run on: "randomised" for test set v4 (each episode seed
draws the plant from the training randomisation, as `tools/tiers/test_set.py` runs it) and
"identified" for the field suite (the identified July plant, as it was verified;
`tools/tiers/field_suite.py`).  `env_kwargs` gives the matching constructor arguments.

Names:

    easy_1 ... easy_5, medium_1 ... medium_5, hard_1 ... hard_5
        the field test suite (`field_test_cases.py`; the numbering is explained there)
    BAS-HO-CV-001, CH-CR-RE-002, P2-L1-HO-FIX-03, FS-CRP-FIX-002, ...
        test set v4 (`results/test_set/v4/definition.csv`); a "TS4:" prefix is accepted

    import setups
    s = setups.load("easy_1")            # or setups.load("BAS-HO-CV-001")
    every = setups.suite("field")        # or setups.suite("test")

The validation set is built with a run's formulation overlay and stays with `test_asv.py`.
`test_asv.py` (simulation) and `field_deployment/udp_live_p3.py --scenario` (the water) both load
through this module.
"""
```

A **set-up** is everything `ASVLidarEnv.reset` needs to replay an episode: the scenario, the episode
seed, the class, a description, the set and the plant. Test-set episodes and field cases load through
the same format, so the simulator viewer (`test_asv.py`) and the field bridge
(`field_deployment/DYNAMIC/udp_live_p3.py --scenario`) read them the same way.

<sub>`static_dynamic_obstacles/src/setups.py`, lines 50-55</sub>

```python
def which(ref: str) -> Optional[str]:
    """The set a name belongs to ("field" or "test"), or None if it names neither."""
    ref = ref.strip()
    if FIELD_NAME.match(ref):
        return "field"
    return "test" if ref.split(":", 1)[-1] in _test_set() else None
```

<sub>`static_dynamic_obstacles/src/setups.py`, lines 58-68</sub>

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

Loads the built test set v4 and refuses it if its digest differs from the recorded definition.

<sub>`static_dynamic_obstacles/src/setups.py`, lines 94-105</sub>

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

One set-up by name: a field case (`easy_1` … `hard_5`) or a test-set identifier (an optional `TS4:`
prefix is accepted). A test episode whose cached scenario differs from the definition's digest is
refused.

<sub>`static_dynamic_obstacles/src/setups.py`, lines 108-115</sub>

```python
def suite(name: str) -> List[Dict]:
    """Every set-up of a set, in its own order."""
    if name == "field":
        import field_test_cases as ftc
        return [_field_setup(n) for n in ftc.TestCase().names()]
    if name == "test":
        return [_test_setup(it) for it in _test_set().values()]
    raise KeyError(f"{name}: one of {', '.join(SETS)}")
```

<sub>`static_dynamic_obstacles/src/setups.py`, lines 118-127</sub>

```python
def env_kwargs(setup: Dict, plant: Optional[str] = None) -> Dict:
    """`ASVLidarEnv` arguments for the set-up's plant ("identified" or "randomised"; `plant`
    overrides it)."""
    import constants as cfg
    plant = plant or setup["plant"]
    if plant == "identified":
        return {"vessel_randomisation": None}
    if plant == "randomised":
        return {"vessel_randomisation": cfg.VESSEL_RANDOMISATION_SCALE}
    raise ValueError(f"plant {plant!r}: identified or randomised")
```

The environment arguments for a plant: identified (no randomisation) or randomised (the training
scale).

---

## 8. Watching a policy (`test_asv.py`)

`test_asv.py` loads a policy and runs it on a chosen set in the window, optionally recording MP4. It
changes nothing on disk except the videos and the validation-set cache.

```bash
python src/test_asv.py --algo sac --seed 0 --scenario easy_1 medium_2 hard_5
python src/test_asv.py --algo sac --set test --encounter crossing --episodes 3
python src/test_asv.py --algo sac --scenario BAS-CR-CV-003 --save-mp4 --headless
```

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 55-85</sub>

```python
ROOT = Path(__file__).resolve().parents[1]          # the project folder (this file is in src/)
LEARNERS = ("ppo", "recurrent_ppo", "sac", "tqc", "td3")
ENCOUNTERS = ("head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target")
CLASS_CODES = {"head_on": "HO", "crossing": "CR", "overtaking": "OT", "being_overtaken": "BO",
               "null": "NU", "no_target": "NT"}
TRAINING_STAGE = 7
HOLD_S = 1.5                        # the last frame stays this long (window and video)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=LEARNERS[:4], help="learner of the run to load (with --seed)")
    ap.add_argument("--seed", type=int, default=0, help="training seed of the run (default 0)")
    ap.add_argument("--model", help="a run directory (its best_model.zip) or a model .zip instead")
    ap.add_argument("--set", choices=("test", "field", "validation", "training"), default=None,
                    help="scenario set (default test; implied by --scenario IDs)")
    ap.add_argument("--scenario", nargs="+", metavar="ID", help="episode IDs to run, in order")
    ap.add_argument("--encounter", choices=ENCOUNTERS, help="only episodes of this encounter type")
    ap.add_argument("--episodes", type=int, default=1,
                    help="episodes picked at random (default 1; --set field without --episodes runs every case)")
    ap.add_argument("--plant", choices=("set", "identified", "randomised"), default="set",
                    help="vessel model: the set's own (default; test: randomised per episode seed, "
                         "field: identified), or this one")
    ap.add_argument("--safety", choices=("off", "on"), default="off", help="safety layer (default off)")
    ap.add_argument("--save-mp4", nargs="?", const="auto", default=None, metavar="PATH",
                    help="save each episode as MP4 (default results/videos/<run>_<scenario>.mp4)")
    ap.add_argument("--headless", action="store_true", help="no window (with --save-mp4: record only)")
    ap.add_argument("--fps", type=float, default=None, help="playback and video rate (default 2, real time)")
    ap.add_argument("--tag", default="bl3", help=argparse.SUPPRESS)
    return ap.parse_args()
```

The sets: `test` (test set v4, the default), `field` (the 15 cases, every case in order unless
`--episodes` is given), `validation` (the 270 episodes as training evaluates them) and `training`
(fresh stage-7 scenarios). `--plant` overrides the set's plant; `--safety on` adds the safety layer.

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 88-102</sub>

```python
def resolve_model(args) -> Path:
    if args.model:
        path = Path(args.model)
        if not path.is_absolute():
            # as given from the current folder, else from the project folder, else under runs/
            path = next((p for p in (path, ROOT / path, ROOT / "runs" / path) if p.exists()), ROOT / "runs" / path)
    elif args.algo:
        path = ROOT / "runs" / f"{args.algo}_formulation_seed{args.seed}_{args.tag}"
    else:
        raise SystemExit("name the policy: --algo (with --seed) or --model")
    if path.is_dir():
        path = path / "best_model.zip"
    if not path.exists():
        raise SystemExit(f"model not found: {path}")
    return path.resolve()
```

The run's `best_model.zip` from `--algo` and `--seed`, or a named run folder or `.zip`.

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 110-118</sub>

```python
def learner_of(model_path: Path, config: Dict, algo: Optional[str]) -> str:
    if config.get("algo"):
        return config["algo"]
    if algo:
        return algo
    for name in sorted(LEARNERS, key=len, reverse=True):          # recurrent_ppo before ppo
        if model_path.stem.startswith(name):
            return name
    raise SystemExit(f"cannot tell the learner of {model_path.name}: give --algo")
```

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 137-144</sub>

```python
def install_overlay(baseline: Dict, cfg, tf) -> None:
    """The formulation overlay the run trained with (baseline-v3: formulation_v3)."""
    import importlib
    import baseline_config
    module = baseline_config.overlay_module(baseline)
    if module:
        importlib.import_module("formulation_v3" if module is True else str(module)).apply(cfg)
        tf.STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS
```

The validation and training sets are built with the formulation overlay the run trained with; the test
set and the field suite run without it, as their own scripts run them.

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 147-173</sub>

```python
def validation_set(tf, per_class: int, field_set, baseline: Dict) -> List[Dict]:
    """Built as the training evaluation builds it, once per formulation, then read from
    `results/validation_set/` (building takes several minutes)."""
    import pickle
    cache = (ROOT / "results" / "validation_set"
             / f"{baseline['id']}_{baseline['formulation_digest']}_{per_class}per_class.pkl")
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    print("building the validation set (several minutes, once; cached in results/validation_set/) ...",
          flush=True)
    dev = tf.development_set(per_class)
    out, counts = [], {}
    for built in dev:
        cls = built.encounter_class
        counts[cls] = counts.get(cls, 0) + 1
        out.append({"id": f"DEV-{CLASS_CODES[cls]}-{counts[cls]:02d}", "built": built, "class": cls,
                    "about": "validation set, decoupled part"})
    for built in field_set():
        out.append({"id": built.case_id, "built": built, "class": built.encounter_class,
                    "about": "validation set, coupled part"})
    for i, item in enumerate(out):
        item["seed"] = 900_000 + i                     # as FieldEvalCallback seeds them
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return out
```

The validation set as `FieldEvalCallback` builds and seeds it (episode $i$ with seed $900{,}000 + i$),
named `DEV-<class>-<nn>` for the decoupled part and by case identifier for the coupled part. Building it
takes several minutes, so it is cached per formulation digest.

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 176-190</sub>

```python
def pick(items: List[Dict], args) -> List[Dict]:
    import numpy as np
    if args.scenario:
        by_id = {it["id"]: it for it in items}
        missing = [s for s in args.scenario if s.split(":", 1)[-1] not in by_id]
        if missing:
            raise SystemExit(f"not in the {args.set} set: {', '.join(missing)} (e.g. {', '.join(list(by_id)[:3])})")
        return [by_id[s.split(":", 1)[-1]] for s in args.scenario]
    pool = [it for it in items if args.encounter in (None, it["class"])]
    if not pool:
        raise SystemExit(f"no {args.encounter} episodes in the {args.set} set")
    if args.set == "field" and args.episodes_given is False:
        return pool                                     # the field suite: every case, in order
    rng = np.random.default_rng()
    return [pool[i] for i in rng.choice(len(pool), size=min(args.episodes, len(pool)), replace=False)]
```

The episodes to run: the named ones in order, or a random choice from the filtered set (printed, so an
episode can be replayed by name).

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 220-278</sub>

```python
def main() -> int:
    args = parse_args()
    args.episodes_given = any(a == "--episodes" or a.startswith("--episodes=") for a in sys.argv[1:])
    if args.headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    if args.scenario and args.set is None:
        args.set = set_of(args.scenario)
    args.set = args.set or "test"
    if args.set == "training" and (args.scenario or args.encounter):
        raise SystemExit("the training set is generated at random: no --scenario or --encounter")
    render = (not args.headless) or args.save_mp4 is not None

    model_path = resolve_model(args)
    config = run_config(model_path)
    algo = learner_of(model_path, config, args.algo)
    os.chdir(ROOT)
    import numpy as np
    import constants as cfg
    import curriculum
    import setups
    import train_formulation as tf
    baseline = baseline_of(config)
    if args.set not in ("test", "field"):
        # The validation and training scenarios as the training process builds and runs
        # them; the test set and the field suite run without the overlay, as
        # tools/tiers/test_set.py and tools/tiers/field_suite.py do.
        install_overlay(baseline, cfg, tf)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    from env import ASVLidarEnv

    plant = {"vessel_randomisation": cfg.VESSEL_RANDOMISATION_SCALE}
    if args.set in ("test", "field"):
        chosen = pick(setups.suite(args.set), args)
        plant = setups.env_kwargs(chosen[0], None if args.plant == "set" else args.plant)
    elif args.set == "validation":
        import formulation_v3
        per_class = int((config.get("eval_per_class") or 20))
        chosen = pick(validation_set(tf, per_class, formulation_v3.field_development_set, baseline), args)
    else:
        seeds = np.random.default_rng().integers(1_000_000, 2_000_000, size=args.episodes)
        chosen = [{"id": f"TRAIN-S{TRAINING_STAGE}-{s}", "built": None, "seed": int(s), "class": "",
                   "about": f"training scenario, stage {TRAINING_STAGE}"} for s in seeds]

    if args.plant != "set" and args.set not in ("test", "field"):
        plant = setups.env_kwargs({"plant": args.plant})
    model = tf.ALGORITHMS[algo].load(str(model_path), device="cpu")
    label = run_label(model_path)
    plant_name = "identified" if plant["vessel_randomisation"] is None else "randomised"
    print(f"{label}: {algo}, {model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path}; "
          f"safety {args.safety}; plant {plant_name}", flush=True)
    env = ASVLidarEnv(render_mode="human" if render else None, emergency_stop=args.safety == "on",
                      low_speed_start_frac=float(config.get("low_speed_start_frac") or 0.0)
                      if args.set == "training" else 0.0, **plant)
    if args.set == "training":
        env.set_scenario_stage(TRAINING_STAGE)
    fps = args.fps or 1.0 / cfg.UPDATE_RATE
    results, quit_all = [], False
```

Resolves the set, the model and its learner, installs the overlay where needed, chooses the episodes
and the plant, and builds the environment (window only when shown or recorded).

<sub>`static_dynamic_obstacles/src/test_asv.py`, lines 280-366</sub>

```python
for item in chosen:
    if quit_all:
        break
    writer, video = None, None
    if args.save_mp4 is not None:
        import imageio.v2 as imageio
        if args.save_mp4 == "auto":
            video = ROOT / "results" / "videos" / f"{label}_{item['id']}.mp4"
        else:
            video = Path(args.save_mp4)
            if len(chosen) > 1:
                video = video.with_name(f"{video.stem}_{item['id']}{video.suffix or '.mp4'}")
        video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(video, fps=fps, codec="libx264", pixelformat="yuv420p",
                                    macro_block_size=8, ffmpeg_params=["-crf", "18"])
    options = {} if item["built"] is None else {"generated": item["built"]}
    obs, _ = env.reset(seed=item["seed"], options=options)
    if item["built"] is None and env.scenario is not None:
        item["class"] = env.scenario.encounter_class or ""

    def frame():
        import pygame
        surface = env.renderer.surface
        if writer is not None:
            writer.append_data(np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2)))

    if render and env.renderer is not None:
        env.renderer.clock = _Clock(None if args.headless else fps)
        env.renderer.overlay = [f"{label}, safety {args.safety}", f"{item['id']}  seed {item['seed']}"]
        env.render()                                # redraw with the overlay
        frame()
    actor = tf.EpisodeActor(model)
    total, steps, info, paused = 0.0, 0, {}, False
    while True:
        if render and not args.headless:
            import pygame
            skip = False
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN
                                                     and event.key in (pygame.K_ESCAPE, pygame.K_q)):
                        quit_all = skip = True
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_n:
                        skip = True
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.type == pygame.KEYDOWN and pygame.K_1 <= event.key <= pygame.K_7:
                        env.renderer.toggle_index(event.key - pygame.K_0)
                        env.render()
                    elif event.type == pygame.KEYDOWN and event.key in (pygame.K_COMMA, pygame.K_PERIOD,
                                                                        pygame.K_l):
                        # the panel's history: back, forward, live
                        if event.key == pygame.K_l:
                            env.renderer.scrub = 0
                        else:
                            env.renderer.scrub_by(1 if event.key == pygame.K_COMMA else -1)
                        env.render()
                if skip or not paused:
                    break
                pygame.time.wait(50)
            if skip:
                break
        obs, reward, term, trunc, info = env.step(actor(obs))   # step draws the frame
        total += float(reward)
        steps += 1
        if render:
            frame()
        if term or trunc:
            break
    result = outcome_of(info) if info else "skipped"
    if render and writer is not None:
        for _ in range(int(round(HOLD_S * fps))):
            frame()
    if render and not args.headless and not quit_all and result != "skipped":
        time.sleep(HOLD_S)
    if writer is not None:
        writer.close()
    results.append(result)
    print(f"{item['id']:<22} {item['class'] or '-':<16} {result:<20} {steps:>4} steps "
          f"({steps * cfg.UPDATE_RATE:.1f} s), return {total:8.1f}   {item['about']}"
          + (f"\n{'':22} -> {video.relative_to(ROOT) if video.is_relative_to(ROOT) else video}"
             if video is not None and result != "skipped" else ""), flush=True)
env.close()
if len(results) > 1:
    done = [r for r in results if r != "skipped"]
    print(f"{sum(r == 'goal' for r in done)} of {len(done)} episodes reached the goal")
return 0
```

Per episode: open the video writer, reset on the set-up, draw the overlay, then step with
deterministic actions, handling the keys (SPACE pause, N next, 1–7 panel blocks, `,` `.` `L` panel
history) and appending each frame to the video. The last frame is held for 1.5 s. One line per
episode reports the outcome, steps, duration and return.

---

## 9. The reference controller (`reference_controller.py`)

A comparator independent of any trained policy, and a check that the scenarios can be solved from
onboard information. It uses only what the vessel can know: the path and map, the estimated pose and
velocities, the gated LiDAR scan and the tracks. Simulator truth never enters its choice. It is a
diagnostic comparator, not a certified COLREGs controller.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 18-37</sub>

```python
def hull_separation(own_positions, own_headings, target_positions, target_heading,
                    margin=HULL_MARGIN):
    """Conservative SAT gap in metres between inflated vessel rectangles.

    Compass headings are in radians. Positions/headings accept NumPy broadcast
    shapes; positive values certify separation, negative values mean overlap.
    A positive SAT gap is a lower bound on true Euclidean hull clearance.
    """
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

A conservative gap between two inflated vessel rectangles by the separating-axis test: for each of the
four rectangle axes, the projected centre distance minus both half-extents. A positive maximum
separates the hulls, and is a lower bound on the true distance.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 53-68</sub>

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

The current state from estimates: pose, velocities, the path's tangent and starboard normal, the lateral
offset from the path and the distance remaining. With nothing in sensor range and no tracks it simply
follows the path at cruise.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 69-119</sub>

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

**Candidates.** A grid of lateral offsets (−3.5 to 3.5 m in 0.5 m steps) × speed fractions (stop to
cruise, up to 1.5 × cruise when overtaking) × return times (6 s, 10 s, never). Each is rolled out over
16 s with the identified manoeuvring model (`dyn.rk4_step`), starting from the measured state, with the
rudder servo state, its dead time and the command rate limit, and with a line-of-sight steering law to
the offset path.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 120-151</sub>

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
# The environment terminates at its broad goal gate. Rejoin before
# crossing that gate, rather than planning to rejoin after termination.
cost += 5000 * np.max(premature_goal ** 2, axis=0)
# A convex corridor's half-plane clearance to the oriented collision
# rectangle, including the simulator's hull inflation.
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
# Finished predictions are held at the goal above, so end walls now
# constrain overshooting while displaced from the reference path.
gap = np.min(boundary_gap, axis=(0, 2))
cost += 4000 * np.maximum(0.0, 0.10 - gap) ** 2
feasible &= gap >= 0.10
```

**Cost and feasibility.** The base cost prefers small and steady offsets, progress and a return to the
path:

$$J = 0.6\,o^2 + 0.25\,(o - o_{prev})^2 - 1.6\,\text{progress} + 1.4\,y_{end}^2.$$

A heavy penalty stops a candidate from crossing the goal gate off the path. The predicted hull must
keep 0.10 m from every wall, using the oriented hull's support distance to each wall's half-plane.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 153-179</sub>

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
    ell = np.sqrt((longitudinal / 1.40) ** 2 + (lateral / 1.10) ** 2)
    clearance = np.min(np.where(active[:, :, None], ell, np.inf), axis=(0, 2))
    cost += 2000 * np.maximum(0, 1.0 - clearance) ** 2 + 8 * np.maximum(0, 1.4 - clearance) ** 2
    feasible &= clearance >= 1.0
```

**Static returns.** Scan points (with returns near tracks removed) are kept for 20 frames, thinned to a
0.25 m grid, and scored by an elliptic clearance around the predicted hull,
$\ell = \sqrt{(x_{long}/1.40)^2 + (y_{lat}/1.10)^2}$; a candidate needs $\ell \ge 1$.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 181-227</sub>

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
    # Separating-axis gap between oriented inflated rectangles. A
    # positive max gap separates the hulls; requiring0.4m leaves room
    # for tracking/model error without pretending every vessel is a
    # 2.6m centre-radius obstacle in every direction.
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
            # Commit to a complete pass instead of following forever
            # because returning to the path dominates a short horizon.
            cost -= 1.4 * terminal_lateral ** 2
            cost += 30 * np.maximum(0, offsets) ** 2
            cost -= 18 * fractions
```

**Targets.** Each track is predicted at constant velocity. A candidate must keep a separating-axis
hull gap of 0.4 m; a centre distance below 2.6 m adds cost. When the own ship gives way, the compliant
side is latched per target and only offsets on that side are allowed while the encounter is engaged.
When being overtaken, offsets are expensive (stand on). When overtaking, the cost commits to a complete
pass instead of returning to the path too early.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 229-255</sub>

```python
eligible = feasible & rule_allowed
stand_on_active = any(str(getattr(ctx, "cls", "")) == "being_overtaken"
    and str(getattr(ctx, "state", "")) in ("engaged", "clearing")
    for ctx in env.encounter_contexts.values())
# A safe stand-on course and cruise command take precedence over soft
# clearance/progress costs. Keep avoidance available if holding them
# has no feasible prediction, and expose that exception explicitly.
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
        # No certified candidate: return the least-cost permitted
        # candidate and expose fallback, never silently call it safe.
        eligible = rule_allowed
best = int(np.argmin(np.where(eligible, cost, np.inf)))
self.offset = float(offsets[best])
self.last_diagnostics = {"offset_m": self.offset, "return_after_s": float(return_times[best]), "speed_fraction": float(fractions[best]), "predicted_cost": float(cost[best]), "tracks": len(tracks),
    "feasible_candidates": int(np.sum(feasible & rule_allowed)), "fallback": not bool(feasible[best]), "rule_relaxed": rule_relaxed,
    "stand_on_active": stand_on_active, "stand_on_override": stand_on_override,
    "predicted_target_hull_gap": float(target_gaps[best]) if tracks else None}
return self._command(env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, float(fractions[best]))
```

**Selection.** While standing on, holding the path at cruise wins if it is feasible. With no feasible
rule-compliant candidate, the rule is relaxed in extremis; otherwise the least-cost permitted candidate
is taken and marked as a fallback in the diagnostics, never presented as safe.

<sub>`static_dynamic_obstacles/src/reference_controller.py`, lines 257-280</sub>

```python
def _command(self, env, heading, u, v, yaw, base_heading, lateral_now, remaining_now, speed_fraction):
    # LOS specifies ground course. Counteract measured sideslip when
    # converting it to a heading, otherwise return-to-path is too slow.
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

The command for the chosen offset and speed: a line-of-sight heading to the offset path, corrected for
measured sideslip, a proportional-derivative rudder on the heading error and yaw rate, and the
throttle for the speed fraction. The controller also advances its own copy of the rudder servo, so the
next rollout starts from the rudder's actual state.

---

## 10. Manual driving and the window (`play.py`, `render.py`)

`play.py` drives the environment by hand (arrow keys: the helm holds where it is set, so a steady rate
of turn can be held) or with random actions. Both modes check the observation contract on every step,
so a shape, type or range error appears at once instead of deep into a training run.

<sub>`static_dynamic_obstacles/src/play.py`, lines 186-208</sub>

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

Every observation key must have the declared shape and type, be finite and lie within its declared
bounds; each violation is returned as a message.

`render.py` draws the basin on the right and a telemetry panel on the left. **The panel shows only
values the environment put in `info`** (assembled once in `env._panel_view`), never a separate
computation, so the panel and the logs cannot disagree. Each COLREGs sub-term is shown with the reason
it holds its value, so a zero can be told apart from a stuck gate.

<sub>`static_dynamic_obstacles/src/render.py`, lines 73-78</sub>

```python
CLIP_WARN = 0.10            # a branch above this is losing gradient
TERM_WARN = 0.50            # a COLREGs sub-term above this is doing real work

BLOCKS = ("run", "ego", "perception", "colregs", "reward", "obs_health", "clearance")
DEFAULT_BLOCKS = frozenset({"colregs", "reward"})
HISTORY = 200               # steps held for the scrub keys
```

Seven blocks, toggled by the number keys (run, ego, perception, COLREGs, reward, observation health,
clearance); COLREGs and reward are open by default. Colour has four meanings only: red for a class
mismatch or a clip rate above 10 %, amber for an engaged encounter or a COLREGs sub-term above 0.5. The
last 200 steps are kept for scrubbing back and forward.

<sub>`static_dynamic_obstacles/src/render.py`, lines 162-218</sub>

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

Draws a frame: the walls, panels, targets with their heading markers, LiDAR beams and boundary rays,
the path, the path-target, look-ahead and goal markers, the own ship with its collision hull, and the
telemetry panel; then waits for the frame rate and, when recording, writes the frame.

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
