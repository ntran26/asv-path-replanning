"""Evaluation on the validation set during training, and the choice of `best_model.zip`.

The validation set is a fixed list of scenarios, run at every evaluation with the same seeds,
the deterministic policy and the nominal hull.  Its decoupled part is `development_set`
(120 episodes); baseline-v3 adds a coupled part (150 episodes,
`formulation_v3.field_development_set`), reported apart by `FieldEvalCallback`.

The best model has the highest goal rate - 2 x collision rate with the safety layer off.
"""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import curriculum
import scenario as scenarios
from env import ASVLidarEnv
from training_support import EpisodeActor, best_replay_buffer_path, save_replay_buffer, write_json

EVAL_CLASSES = ("head_on", "crossing", "overtaking", "being_overtaken", "null", "no_target")
COLREGS_PARTS = ("port", "bow", "side", "hold", "r8")
EVAL_SEED = 900_000                    # scenario i runs with seed EVAL_SEED + i


def development_set(per_class: int) -> List:
    """The decoupled validation scenarios: `per_class` of each encounter type, stage 5."""
    generator = scenarios.ScenarioGenerator(stage=5, seed_namespace="development")
    selected = []
    for number, encounter in enumerate(EVAL_CLASSES, start=1):
        found = 0
        for index in range(50 * per_class):
            if found == per_class:
                break
            built = generator.sample(scenarios.seed_for("development", 10_000 * number + index),
                                     encounter_class=encounter)
            if built is not None:
                selected.append(built)
                found += 1
    return selected


def run_eval_episode(model, env: ASVLidarEnv, built, seed: int) -> Dict:
    """One episode, as a row of `eval_episodes.csv`."""
    obs, _ = env.reset(seed=seed, options={"generated": built})
    actor = EpisodeActor(model)
    episode_return = colregs_integral = 0.0
    violation_frames = defaultdict(int)
    domain_frames = 0
    speeds, track_errors = [], []
    min_range = float("inf")
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(actor(obs))
        done = terminated or truncated
        episode_return += float(reward)
        colregs_integral += float(info["reward/weighted/col"])
        speeds.append(float(info["speed_mps"]))
        track_errors.append(abs(float(info["cross_track_error"])))
        for part in COLREGS_PARTS:
            violation_frames[part] += int(info.get(f"colregs/v_{part}", 0.0) > 0.0)
        domain_frames += int(info["reward/term/dom"] < 0.0)
        for target in env.targets:
            min_range = min(min_range, float(np.hypot(target.x - env.asv_x, target.y - env.asv_y)))

    # A step can both reach the goal and collide; it counts as a collision.
    outcome = (f"collision:{info['collision_kind']}" if info["collided"] else
               "goal" if info["reached_goal"] else "timeout")
    return {"class": built.encounter_class, "width": float(built.nominal_width),
            "dcpa_m": float(getattr(built, "dcpa_m", 0.0)),
            "ct_deg": float(getattr(built, "ct_deg", 0.0)),
            "dcpa_below_floor": getattr(built, "dcpa_below_floor", None),
            "outcome": outcome, "steps": len(speeds), "return": episode_return,
            "colregs_integral": colregs_integral,
            **{f"frames_v_{part}": violation_frames[part] for part in COLREGS_PARTS},
            "domain_intrusion_frames": domain_frames, "estops": int(info["estop/events"]),
            "mean_abs_cte": float(np.mean(track_errors)), "min_target_range": min_range,
            "mean_speed": float(np.mean(speeds)), "max_speed": float(np.max(speeds))}


def goal_rate(rows: List[Dict]) -> float:
    return sum(row["outcome"] == "goal" for row in rows) / max(len(rows), 1)


def collision_rate(rows: List[Dict], kind: str = "") -> float:
    """Share of episodes ending in a collision, of one kind when `kind` is given."""
    return sum(row["outcome"].startswith(f"collision:{kind}") for row in rows) / max(len(rows), 1)


def timeout_rate(rows: List[Dict]) -> float:
    return sum(row["outcome"] == "timeout" for row in rows) / max(len(rows), 1)


def mean_of(rows: List[Dict], column: str) -> float:
    return float(np.mean([row[column] for row in rows]))


def intervention_rate(rows: List[Dict]) -> float:
    """Share of episodes in which the emergency stop acted."""
    return float(np.mean([row["estops"] > 0 for row in rows]))


def selection_score(summary: Dict) -> float:
    return summary["goal_rate"] - 2.0 * summary["collision_rate"]


class FormulationEvalCallback(BaseCallback):
    """Evaluates every `eval_freq` steps and keeps the best model.

    `supervisor_modes`: with the safety layer "off", "on" or both.  The best model is chosen
    on the "off" pass when there is one.
    """

    def __init__(self, run_dir: Path, eval_freq: int, per_class: int, supervisor_modes=("on",),
                 resume_from: Optional[int] = None, algo: str = "ppo"):
        super().__init__(0)
        self.run_dir, self.algo = Path(run_dir), str(algo)
        self.summary_path = self.run_dir / "eval_summary.json"
        self.episodes_path = self.run_dir / "eval_episodes.csv"
        self.scenarios = development_set(per_class)
        self.supervisor_modes = tuple(supervisor_modes)
        self.selection_mode = "off" if "off" in self.supervisor_modes else self.supervisor_modes[0]
        curriculum.apply_stage(curriculum.PROPULSION_STAGE)
        self.env = ASVLidarEnv(render_mode=None)
        self.best = -np.inf
        self.history: List[Dict] = []
        self.eval_freq = self.next_eval = int(eval_freq)
        self.extra_evals: List[int] = []            # further evaluation steps, sorted
        self.resume_from = resume_from
        if resume_from is not None:
            self._restore(int(resume_from))

    def _restore(self, steps: int) -> None:
        """Keep the evaluations up to the checkpoint; the resumed run repeats the later ones."""
        if self.summary_path.exists():
            history = json.loads(self.summary_path.read_text())
            self.history = [entry for entry in history if int(entry["timesteps"]) <= steps]
            write_json(self.summary_path, self.history)
        self.best = max((selection_score(entry) for entry in self.history
                         if entry.get("supervisor", self.selection_mode) == self.selection_mode),
                        default=-np.inf)
        if self.episodes_path.exists():
            with open(self.episodes_path, newline="") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                with open(self.episodes_path, "w", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(row for row in rows if int(float(row["timesteps"])) <= steps)
        self.next_eval = (steps // self.eval_freq + 1) * self.eval_freq

    def _on_step(self) -> bool:
        due = self.num_timesteps >= self.next_eval
        if due:
            self.next_eval += self.eval_freq
        while self.extra_evals and self.extra_evals[0] <= self.num_timesteps:
            self.extra_evals.pop(0)
            due = True
        if due:
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        self._evaluate()

    def _evaluate(self) -> None:
        for mode in self.supervisor_modes:
            started = time.time()
            self.env.estop_enabled = (mode == "on")
            rows = [dict(run_eval_episode(self.model, self.env, built, EVAL_SEED + i),
                         **self._labels(i, built, mode))
                    for i, built in enumerate(self.scenarios)]
            summary = self._summarise(rows, mode, started)
            self._record(rows, summary)
            if mode == self.selection_mode and selection_score(summary) > self.best:
                self.best = selection_score(summary)
                self._save_best_model()
            print(self._report(summary), flush=True)

    def _record(self, rows: List[Dict], summary: Dict) -> None:
        self.history.append(summary)
        write_json(self.summary_path, self.history)
        new_file = not self.episodes_path.exists()
        with open(self.episodes_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["timesteps", *rows[0]])
            if new_file:
                writer.writeheader()
            writer.writerows({"timesteps": int(self.num_timesteps), **row} for row in rows)
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                self.logger.record(f"eval_supervisor_{summary['supervisor']}/{key}", value)

    def _save_best_model(self) -> None:
        self.model.save(self.run_dir / "best_model.zip")
        self.training_env.save(str(self.run_dir / "best_vecnormalize.pkl"))
        if getattr(self.model, "replay_buffer", None) is not None:
            save_replay_buffer(self.model, best_replay_buffer_path(self.run_dir, self.algo))

    # What `FieldEvalCallback` changes: the row labels, the summary and the printed line.
    def _labels(self, index: int, built, mode: str) -> Dict:
        return {"supervisor": mode}

    def _summarise(self, rows: List[Dict], mode: str, started: float) -> Dict:
        summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": len(rows),
                   "goal_rate": goal_rate(rows), "collision_rate": collision_rate(rows),
                   "timeout_rate": timeout_rate(rows),
                   "mean_return": mean_of(rows, "return"),
                   "mean_colregs_integral": mean_of(rows, "colregs_integral"),
                   "estops_per_episode": mean_of(rows, "estops"),
                   "intervention_rate": intervention_rate(rows),
                   "eval_wall_s": round(time.time() - started, 1)}
        for kind in ("boundary", "obstacle", "target"):
            summary[f"collision_{kind}"] = collision_rate(rows, kind)
        for encounter in EVAL_CLASSES:
            group = [row for row in rows if row["class"] == encounter]
            if group:
                summary[f"{encounter}/goal"] = goal_rate(group)
                summary[f"{encounter}/collision"] = collision_rate(group)
                summary[f"{encounter}/colregs"] = mean_of(group, "colregs_integral")
                summary[f"{encounter}/intervention"] = intervention_rate(group)
        return summary

    def _report(self, summary: Dict) -> str:
        return (f"[EVAL] t={self.num_timesteps:,} safety {summary['supervisor']} "
                f"goal {summary['goal_rate']:.2f} "
                f"collision {summary['collision_rate']:.2f} timeout {summary['timeout_rate']:.2f} "
                f"return {summary['mean_return']:.1f} colregs {summary['mean_colregs_integral']:.1f} "
                f"intervention {summary['intervention_rate']:.2f} ({summary['eval_wall_s']} s)")


class FieldEvalCallback(FormulationEvalCallback):
    """The decoupled and the coupled validation scenarios: selected on together, reported
    apart (`dev/*`, `field/*`).

    `coupled_set` builds the coupled scenarios (default `field_training.validation_set`).
    """

    def __init__(self, run_dir: Path, eval_freq: int, start_steps: int, supervisor_modes, algo: str,
                 per_class: int, coupled_set=None, resume_from: Optional[int] = None):
        super().__init__(run_dir, eval_freq, per_class, supervisor_modes=supervisor_modes, algo=algo,
                         resume_from=resume_from)
        import field_training
        self.groups = ("NT", *field_training.ENCOUNTER_CODES)
        self.n_decoupled = len(self.scenarios)
        print("[FIELD] building the field evaluation scenarios ...", flush=True)
        self.scenarios = [*self.scenarios, *(coupled_set or field_training.validation_set)()]
        if resume_from is None:
            self.next_eval = int(start_steps)       # a fine-tune evaluates its start model first

    def _labels(self, index: int, built, mode: str) -> Dict:
        return {"supervisor": mode, "set": "dev" if index < self.n_decoupled else "field",
                "case_id": getattr(built, "case_id", "")}

    def _summarise(self, rows: List[Dict], mode: str, started: float) -> Dict:
        decoupled, coupled = rows[:self.n_decoupled], rows[self.n_decoupled:]
        summary = {"timesteps": int(self.num_timesteps), "supervisor": mode, "episodes": len(rows),
                   "goal_rate": goal_rate(rows), "collision_rate": collision_rate(rows),
                   "timeout_rate": timeout_rate(rows),
                   "dev/goal": goal_rate(decoupled), "dev/collision": collision_rate(decoupled),
                   "field/goal": goal_rate(coupled), "field/collision": collision_rate(coupled),
                   "mean_return": mean_of(rows, "return"),
                   "intervention_rate": intervention_rate(rows),
                   "eval_wall_s": round(time.time() - started, 1)}
        for code in self.groups:                    # case IDs are <set>-<code>-<...>
            group = [row for row in coupled if row["case_id"].split("-")[1:2] == [code]]
            if group:
                summary[f"field/{code}/goal"] = goal_rate(group)
        return summary

    def _report(self, summary: Dict) -> str:
        by_group = " ".join(f"{code} {summary[f'field/{code}/goal']:.2f}" for code in self.groups
                            if f"field/{code}/goal" in summary)
        return (f"[EVAL] t={self.num_timesteps:,} safety {summary['supervisor']} "
                f"goal {summary['goal_rate']:.2f} "
                f"collision {summary['collision_rate']:.2f} | dev goal {summary['dev/goal']:.2f} "
                f"| field goal {summary['field/goal']:.2f} ({by_group}) ({summary['eval_wall_s']} s)")
