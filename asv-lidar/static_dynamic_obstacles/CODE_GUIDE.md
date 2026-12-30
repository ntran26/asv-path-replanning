# Code guide

Where things are, how names are chosen, and what to check after a change. Commands and their options
are in `TRAINING_GUIDE.md`; the reasons behind the values are in `CONSTANTS_AND_SCALES.md`.

## 1. Which script for which task

The scripts below only hold the options and the order of the steps. The functions behind them are in
the helper modules named in the last column.

| Task | Script | Helper modules |
|---|---|---|
| Train one learner on the frozen formulation | `src/train_asv.py` | `training_process.py` |
| The trainer itself (any learner, any configuration) | `src/train_formulation.py` | `training_options.py`, `training_support.py`, `validation.py` |
| Fine-tune a policy on the field layouts | `src/finetune_field.py` | `field_training.py` |
| Watch a policy, save an MP4 | `src/test_asv.py` | `trained_runs.py`, `episode_viewer.py` |
| Drive the vessel by hand | `src/play.py` | `render.py` |
| Test set (build, evaluate) | `tools/tiers/test_set.py` | `test_set_builder.py`, `common.py`, `episode_record.py` |
| Frozen suite, Paper 2 layouts, static set, field suite | `tools/tiers/frozen_suite.py`, `paper2_suite.py`, `static_eval.py`, `field_suite.py` | `common.py`, `episode_record.py` |
| Quick checks of a change | `tools/tiers/tier0_scripted.py`, `tier1_replay.py` | `common.py` |

One-off studies are in `tools/diagnostics/`. They are kept as they were run.

## 2. Which module for which part of the simulation

| Part | Module in `src/` |
|---|---|
| Every value | `constants.py` (classical controllers: `constant_temp.py`) |
| One step of the simulation | `env.py` |
| How an episode starts: channel, path, obstacles, target | `env_scenarios.py`; the generator is `scenario.py`, the channel `corridor.py` |
| What a step reports: `info`, display panel, perception log | `env_info.py` |
| Observation | `observation.py`, `lidar_pooling.py`, `boundary_raycast.py` |
| Reward | `reward/terms.py` (the terms), `reward/reward.py` (the sum) |
| Encounter: class, engagement, room to turn | `encounter.py`, `colregs/context.py`, `colregs/geometry.py` |
| Closest approach, ship domain, risk index | `cpa_cri.py` |
| Target tracking | `tracking.py` |
| Vessel | `ship.py`, with the identified model in `bluefin/` |
| Target ship | `targets.py` |
| Emergency stop and stopping test | `emergency_stop.py`, `stopping.py` |
| Safety layer | `safety_filters.py` creates it; the reported one is `safety_estop.py` |
| Classical controllers | `classical/` |

`field_deployment/DYNAMIC` imports `src/`. Its stopping table (`p3_stopping_profiles.pkl`) is refused
when `stopping.py`, `ship.py`, `emergency_stop.py`, `constants.py` or a file directly in `bluefin/`
changes, even in a comment; `python p3_bridge.py --build-stopping-table` rebuilds it.

## 3. Names

### 3.1 Rules

- **Motion** uses the letters of the marine literature: `u`, `v`, `r` (surge, sway, yaw rate), `n`
  (propeller setting). Angles and positions are words: `heading`, `speed`, `rudder`.
- **Ships**: `_os` for the own ship, `_ts` for the target ship, `p_` for a position, `v_` for a
  velocity: `p_os`, `v_ts`.
- **Units** end the name where they are not SI base units or could be mistaken: `heading_deg`,
  `rate_dps`, `margin_m`, `hold_s`.
- **Reward**: `r_` for a term, `v_` for a COLREGs violation, `W_` for a weight, as in the paper.
- **Constants** are upper case. Their names, and every name written to a file (`info` keys, CSV
  columns, configuration keys), are part of the training records of baseline-v3 and stay as they are.
- **Everything else** is a plain word for what it holds: `layout`, `nominal`, `start_times`. A single
  letter is used for an index, or in a formula where the paper uses it.
- A **function** is a verb or the quantity it returns. A leading `_` marks one used only in its file.
- **Comments** say what the code cannot: a unit, an assumption, a reason. History and decision
  numbers belong in `PROJECT_STATE.md`.

### 3.2 Paper symbols in the code

| Quantity | Paper 3 | Code |
|---|---|---|
| Surge, sway, yaw rate | $u, v, r$ | `u`, `v`, `r` |
| Heading | $\psi$ | `heading_deg` |
| Course error; at the look-ahead point | $\tilde\chi$, $\tilde\chi_{LA}$ | `chi`, `chi_la` |
| Cross-track error, positive to starboard | $e_y$ | `e_y` |
| Reference speed | $U_{ref}$ | `U_REF` |
| Position, velocity of own ship and target | $\mathbf{p}_{OS}, \mathbf{v}_{OS}, \mathbf{p}_{TS}, \mathbf{v}_{TS}$ | `p_os`, `v_os`, `p_ts`, `v_ts` |
| Relative bearing of the target | $\alpha$ | `alpha` |
| Heading-crossing angle | $C_T$ | `ct` |
| Distance and time at the closest approach | DCPA, TCPA | `dcpa`, `tcpa` |
| DCPA measured to the domain | $\mathrm{DCPA}_{dom}$ | `dcpa_domain` |
| Collision-risk index | CRI | `cri` |
| Ship domain ahead, astern, abeam | $a_f, a_a, b$ | `DOMAIN_FORE`, `DOMAIN_AFT`, `DOMAIN_LATERAL` |
| Encounter class | $\mathcal{C}$ | `cls` |
| Required turn sense | $\sigma$ | `compliant_turn_sense` |
| Engagement horizon and factor | $T_{eng}, \kappa_{eng}$ | `T_ENGAGE`, `KAPPA_ENG` |
| Clearing factor; steps to release | $\kappa_{rel}, N_{clr}$ | `KAPPA_REL`, `N_CLEAR_STEPS` |
| Heading, surge, time at engagement | $\psi_e, u_e, t_e$ | `psi_engage`, `u_engage`, `t_engage` |
| Proximity weight; its peak | $\rho, \rho_{max}$ | `rho`, `rho_latched` |
| Room on each side; room to turn | $R_{side}, A_{side}$ | `r_stbd`, `r_port`; `a_stbd`, `a_port` |
| Lateral offset and action still required | $\Delta y_{req}, a_{req}$ | `dy_req`, `a_req` |
| In-extremis horizon | $T_{ext}$ | `T_EXTREMIS` |
| Reward terms | $r_{pf}, r_{prog}, r_{time}, r_{smooth}, r_{obs}, r_{bnd}, r_{dom}, r_{col}$ | `r_pf`, `r_prog`, `r_exist`, `r_smooth`, `r_obs`, `r_bnd`, `r_dom`, `r_col` |
| Violation terms | $v_{port}, v_{bow}, v_{side}, v_{hold}, v_{act}$ | `v_port`, `v_bow`, `v_side`, `v_hold`, `v_r8` |

### 3.3 How others name them

| Quantity | Papers | Repositories |
|---|---|---|
| Surge, sway, yaw rate | $u, v, r$ in all three | gym-auv `surge_velocity`, `sway_velocity`, `yaw_rate`; PythonVehicleSimulator `nu[0]`, `nu[1]`, `r` |
| Heading; course | $\psi$; $\chi$ | gym-auv `heading`, `course`; PythonVehicleSimulator `psi`; TUD_RL `head0`, `chiOS` |
| Cross-track error | $\epsilon$ (Meyer, Larsen) | gym-auv `cross_track_error`; TUD_RL `cte` |
| Look-ahead distance and error | $\Delta_{LA}$, $\tilde\psi_{LA}$ (Meyer, Larsen) | gym-auv `look_ahead_distance`, `look_ahead_heading_error` |
| Closest approach | DCPA, TCPA (Larsen, Waltz) | TUD_RL `DCPA`, `TCPA` |
| Relative bearing | $\alpha$ with ship indices (Waltz) | TUD_RL `bng_rel` |
| Heading-crossing angle | $C_T$ (Waltz) | TUD_RL `C_T`, `head_inter` |
| Own and target ship | OS, TS | TUD_RL `OS`, `TS` |

Papers: Meyer et al. 2020 (arXiv 2006.09540), Waltz and Okhrin 2022 (arXiv 2211.01004), Larsen et
al. 2021 (arXiv 2112.00115). Repositories: EivMeyer/gym-auv, MarWaltz/TUD_RL,
cybergalactic/PythonVehicleSimulator. Read on 2026-12-24; only names read directly in the source are
listed.

### 3.4 Layout of a script

**Imports** stand at the top: standard library, other packages, then project modules (after the lines
that extend `sys.path`, where a script needs them). An import stays inside a function only for one of
these reasons, given in a comment beside it:

- it loads PyTorch, pygame or a video library that the usual use of the file does without;
- two modules import each other;
- a setting must be made first (the number of threads, a constant that is read at import);
- the package is optional.

The earlier safety layers `safety_v4.py` to `safety_v7.py`, `safety_v9.py` and `safety_v11.py` import some
functions late without a comment. Their tests and studies replace these functions in their own modules,
which an import at the top would miss, so they stay as they are.

**CONFIG** follows the imports in a script with options: plain names in upper case, one choice each, with
the allowed values beside it.

```python
# CONFIG: the usual choices.  An option in the command replaces them for that run only.
SAFETY = "off"      # safety layer: "off", "on", "both"
PROCESSES = 3       # worker processes
...
    ap.add_argument("--safety", choices=("off", "on", "both"), default=SAFETY)
    args = command_line.parse_args(ap)
```

`command_line.parse_args` stops the script when a name in CONFIG is not one of the allowed values, which
`argparse` does not check. Options that select an action (`--build`, `--write`), and those a run must state
(the learner to train, the model to evaluate), are not in CONFIG.

## 4. After a change

```
python -m pytest tests -q
```

1,675 tests pass. One fails and did so before the revision of 2026-12-24:
`tests/test_safety_v3.py::test_filter_steers_off_an_obstacle_dead_ahead_and_leaves_open_water_alone`.
It has failed since it was added on 2026-10-02.  It holds the rudder at zero towards a panel and expects
version 3 of the safety layer to steer clear; version 3 passes the first panel, then runs along the
boundary and touches the second.  Version 3 is superseded (the reported layer is E1), so it is not repaired.

A change that should not alter results is compared with the version before it: episodes with the same
seeds, a short training of each learner, and the digests of the test sets must be equal to the last
digit. `python src/baseline_config.py --check` confirms the frozen formulation.
