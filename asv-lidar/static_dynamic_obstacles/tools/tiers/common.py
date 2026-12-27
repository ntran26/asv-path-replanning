"""Shared parts of the evaluation programs: scenario sets, policies, one episode, process pool.

The programs of this folder, from quick to slow:

    tier0_scripted.py   scripted policies, minutes: does the reward favour the right behaviour?
    tier1_replay.py     a saved policy on the validation set, about 15 min
    test_set.py         the test set of the paper; frozen_suite.py and paper2_suite.py are its parts
    field_suite.py      selects the field test cases
    static_eval.py      static obstacles only

Scenarios and seeds are fixed, so two versions of the code see the same episodes.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(Path(__file__).parent) not in sys.path:      # also when this file is loaded from another folder
    sys.path.append(str(Path(__file__).parent))

import constants as cfg  # noqa: E402
import curriculum  # noqa: E402
import scenario as scn  # noqa: E402
import train_formulation as tf  # noqa: E402
from episode_record import EpisodeRecord  # noqa: E402

RESULTS = ROOT / "results" / "tiers"
HEAD_ON_WIDTHS = (5.0, 6.0, 7.0, 8.0, 10.0)


# ---------------------------------------------------------------------------
# Fixed scenario sets
# ---------------------------------------------------------------------------
def development_set(per_class: int, classes=tf.EVAL_CLASSES) -> List:
    """The validation set of a training run, or some of its classes."""
    return [b for b in tf.development_set(per_class) if b.encounter_class in classes]


def head_on_width_set(per_width: int = 20) -> List:
    """Head-on encounters in channels of the widths `HEAD_ON_WIDTHS`."""
    gen = scn.ScenarioGenerator(stage=5, seed_namespace="development")
    out = []
    for w in HEAD_ON_WIDTHS:
        j = found = 0
        while found < per_width and j < 20 * per_width:
            b = gen.sample(scn.seed_for("development", 300_000 + int(w * 10) * 1000 + j),
                           encounter_class="head_on", width=w)
            j += 1
            if b is not None:
                out.append(b)
                found += 1
    return out


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def _wrap180(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def follower_action(env) -> np.ndarray:
    """LOS path follower at cruise; ignores targets."""
    rudder = float(np.clip(env.lookahead_course_error / 25.0 + 0.4 * env.cross_track_error, -1.0, 1.0))
    return np.array([rudder, 0.0], dtype=np.float32)


def _hold_heading(env, heading: float) -> np.ndarray:
    return np.array([float(np.clip(_wrap180(heading - env.asv_h) / 20.0, -1.0, 1.0)), 0.0], dtype=np.float32)


def colregs_action(env, sense_sign: int, alteration_deg: float = 30.0) -> np.ndarray:
    """Path follower with one large turn (Rule 8(b)) while a give-way encounter is active.

    `sense_sign` = +1 turns to the compliant side, -1 to the other.  With -1 the own ship also turns
    to starboard when it is overtaken and should stand on.
    """
    for ctx in env.encounter_contexts.values():
        if not (ctx.engaged and ctx.tcpa > 0.0):
            continue
        if sense_sign < 0 and str(ctx.cls) == "being_overtaken":
            return _hold_heading(env, float(ctx.psi_engage) + alteration_deg)
        if ctx.gives_way and ctx.compliant_turn_sense != 0:
            sense = sense_sign * int(ctx.compliant_turn_sense)
            return _hold_heading(env, float(ctx.psi_engage) + sense * alteration_deg)
    return follower_action(env)


# Classical controllers: name -> (module, class).  They read the environment's perception, and each
# episode gets a new one.
CONTROLLERS = {"los_dwa": ("classical.los_dwa", "LosDwaController"),
               "colregs_vo": ("classical.colregs_vo", "ColregsVOController"),
               "encounter_vo": ("classical.encounter_vo", "EncounterVOController"),
               "reference": ("reference_controller", "ReferenceController")}
SCRIPTED = {"follower": follower_action,
            "compliant": lambda env: colregs_action(env, +1),
            "wrong_way": lambda env: colregs_action(env, -1)}


def make_controller(policy: str):
    """A new classical controller, or None if `policy` does not name one."""
    if policy not in CONTROLLERS:
        return None
    module, name = CONTROLLERS[policy]
    return getattr(importlib.import_module(module), name)()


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


def load_model(model_path):
    """A saved policy, loaded with the learner that its run recorded."""
    config = Path(model_path).parent / "config.json"
    algo = json.loads(config.read_text()).get("algo", "ppo") if config.exists() else "ppo"
    return tf.ALGORITHMS[algo].load(str(model_path), device="cpu")


# ---------------------------------------------------------------------------
# One episode
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Process pool
# ---------------------------------------------------------------------------
_WORKER = {}


def _init_worker(model_path: Optional[str], overrides: Optional[Dict] = None) -> None:
    import torch
    torch.set_num_threads(1)
    overrides = overrides or {}
    for name, value in overrides.items():
        setattr(cfg, name, value)
    curriculum.apply_stage(tf.PROPULSION_STAGE)
    from env import ASVLidarEnv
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


def _job(args) -> Dict:
    built, seed, policy, obstacles, extra = args
    extra = dict(extra)
    keep = bool(extra.pop("_keep_traj", False))
    row = run_episode(_WORKER["env"], built, seed, policy, _WORKER["model"], obstacles, keep_traj=keep)
    row.update(extra)
    return row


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


def width_bin(width: float) -> str:
    for edge, label in ((5.5, "5"), (6.5, "6"), (7.5, "7"), (9.0, "8")):
        if width <= edge:
            return label
    return "10"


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
