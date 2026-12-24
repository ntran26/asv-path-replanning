"""Helpers of the training programs: worker environments, monitor, curriculum and
replay-buffer callbacks, and the record of the machine a run trained on.

Nothing here is a training setting; those are in `train_formulation.py`.
"""
from __future__ import annotations

import ctypes
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

import constants as cfg
import curriculum
from env import ASVLidarEnv

# Replay buffers (about 0.6 GB each) are kept beside the repository, not inside it.
REPO_ROOT = Path(__file__).resolve().parents[3]
REPLAY_BUFFER_DIR = Path(os.environ.get("ASV_REPLAY_BUFFER_DIR",
                                        str(REPO_ROOT.parent / "asv_replay_buffers")))
REPLAY_BUFFER_MIN_FREE_GB = 3.0


def write_json(path: Path, data) -> None:
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1, default=str)


# ---------------------------------------------------------------------------
# Environments and policy
# ---------------------------------------------------------------------------
def make_env(rank: int, seed: int, stage: int, randomisation, torch_threads: int = 0,
             supervisor: bool = True, low_speed_start_frac: float = 0.0,
             r2_slowdown_test: Optional[str] = None, overlay=False) -> Callable[[], ASVLidarEnv]:
    """The function that builds one worker's environment, in the worker's own process.

    `supervisor` runs the emergency stop during training; `overlay` names the formulation
    overlay to install first (True: `formulation_v3`).
    """
    def build() -> ASVLidarEnv:
        if overlay:
            importlib.import_module("formulation_v3" if overlay is True else str(overlay)).apply(cfg)
        if torch_threads:
            import torch
            torch.set_num_threads(torch_threads)
        if r2_slowdown_test:
            cfg.R2_SLOWDOWN_TEST = r2_slowdown_test
        curriculum.apply_stage(curriculum.PROPULSION_STAGE)
        env = ASVLidarEnv(render_mode=None, scenario_stage=stage, vessel_randomisation=randomisation,
                          emergency_stop=supervisor, low_speed_start_frac=low_speed_start_frac)
        env.reset(seed=seed + rank)
        return env
    return build


class EpisodeActor:
    """Deterministic actions of a trained policy; call `reset()` at each episode start.

    RecurrentPPO's memory is carried from step to step.
    """

    def __init__(self, model) -> None:
        self.model = model
        self.recurrent = isinstance(model, RecurrentPPO)
        self.reset()

    def reset(self) -> None:
        self.state = None
        self.start = np.ones((1,), dtype=bool)

    def __call__(self, obs):
        if not self.recurrent:
            return self.model.predict(obs, deterministic=True)[0]
        action, self.state = self.model.predict(obs, state=self.state,
                                                episode_start=self.start, deterministic=True)
        self.start = np.zeros((1,), dtype=bool)
        return action


class RetryingVecMonitor(VecMonitor):
    """`VecMonitor` that keeps training when OneDrive briefly locks `monitor.csv`."""

    def step_wait(self):
        writer, self.results_writer = self.results_writer, None
        try:
            obs, rewards, dones, infos = super().step_wait()
        finally:
            self.results_writer = writer
        if writer is not None:
            for i in np.flatnonzero(dones):
                episode = infos[i].get("episode")
                if episode is None:
                    continue
                row = {key: episode[key] for key in ("r", "l", "t")}
                row.update({key: infos[i][key] for key in self.info_keywords})
                for attempt in range(5):
                    try:
                        writer.write_row(row)
                        break
                    except PermissionError:
                        time.sleep(0.2 * (attempt + 1))
        return obs, rewards, dones, infos


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------
def stage_at(schedule: Sequence[Tuple[float, int]], fraction: float) -> int:
    """The curriculum stage at a fraction of the step budget."""
    stage = schedule[0][1]
    for start, value in schedule:
        if fraction >= start:
            stage = value
    return stage


class ScenarioStageCallback(BaseCallback):
    """Moves every worker to the next curriculum stage when its share of `budget` is reached,
    and records the changes in `log_path`."""

    def __init__(self, schedule, budget: int, log_path: Path, resume: bool = False):
        super().__init__(0)
        self.schedule, self.budget, self.log_path = schedule, int(budget), Path(log_path)
        self.stage = None
        self.transitions: List[Dict] = []
        if resume and self.log_path.exists():
            self.transitions = json.loads(self.log_path.read_text())

    def _on_training_start(self) -> None:
        self._update_stage()

    def _on_step(self) -> bool:
        self._update_stage()
        return True

    def _update_stage(self) -> None:
        stage = stage_at(self.schedule, self.num_timesteps / max(self.budget, 1))
        if stage == self.stage:
            return
        self.training_env.env_method("set_scenario_stage", stage)
        self.stage = stage
        self.transitions.append({"timesteps": int(self.num_timesteps), "stage": stage})
        print(f"[CURRICULUM] t={self.num_timesteps:,} -> scenario stage {stage}", flush=True)
        write_json(self.log_path, self.transitions)


# ---------------------------------------------------------------------------
# Replay buffers (SAC, TQC, TD3)
# ---------------------------------------------------------------------------
def replay_buffer_path(run_dir: Path, algo: str, steps: int, base: Optional[Path] = None) -> Path:
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_{int(steps)}_steps.pkl"


def best_replay_buffer_path(run_dir: Path, algo: str, base: Optional[Path] = None) -> Path:
    """The buffer saved with `best_model.zip`."""
    return Path(base or REPLAY_BUFFER_DIR) / Path(run_dir).name / f"{algo}_replay_buffer_best.pkl"


def find_replay_buffer(run_dir: Path, algo: str, steps: int) -> Optional[Path]:
    """The buffer saved at a checkpoint: outside the repository, or in the run folder."""
    path = replay_buffer_path(run_dir, algo, steps)
    return next((p for p in (path, Path(run_dir) / path.name) if p.exists()), None)


def save_replay_buffer(model, target: Path) -> bool:
    """Write the buffer under a temporary name, then rename it.  Skipped when the disk is
    nearly full."""
    target.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(target.parent).free / 1e9
    if free_gb < REPLAY_BUFFER_MIN_FREE_GB:
        print(f"[BUFFER] {free_gb:.1f} GB free -- {target.name} NOT saved", flush=True)
        return False
    partial = target.with_name(target.stem + ".partial.pkl")
    model.save_replay_buffer(str(partial))
    _retry_locked(lambda: os.replace(partial, target))
    return True


class ReplayBufferCheckpoint(BaseCallback):
    """Saves the replay buffer with each model checkpoint, keeping only the latest."""

    def __init__(self, run_dir: Path, algo: str, save_freq: int, base: Optional[Path] = None):
        super().__init__(0)
        self.run_dir, self.algo = Path(run_dir), algo
        self.save_freq, self.base = int(save_freq), base

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            self.save()
        return True

    def save(self) -> Optional[Path]:
        steps = int(self.model.num_timesteps)
        target = replay_buffer_path(self.run_dir, self.algo, steps, self.base)
        if not save_replay_buffer(self.model, target):
            print(f"   a resume from {steps:,} would refill the buffer", flush=True)
            return None
        for old in target.parent.glob(f"{self.algo}_replay_buffer_*_steps.pkl"):
            if old != target:
                _delete(old)
        return target


def clean_replay_buffers(run_dir: Path, algo: str, keep_final: bool, keep_best: bool) -> None:
    """After training: delete the run's buffers except those asked for."""
    folder = REPLAY_BUFFER_DIR / run_dir.name
    if not folder.exists():
        return
    keep = {best_replay_buffer_path(run_dir, algo)} if keep_best else set()
    checkpoints = sorted(folder.glob(f"{algo}_replay_buffer_*_steps.pkl"), key=lambda p: p.stat().st_mtime)
    if keep_final and checkpoints:
        keep.add(checkpoints[-1])
        print(f"[BUFFER] kept {checkpoints[-1].name} so training can be continued", flush=True)
    for path in folder.glob("*.pkl"):
        if path not in keep:
            _delete(path)
    try:
        folder.rmdir()              # only when it is empty
    except OSError:
        pass


def _delete(path: Path) -> None:
    _retry_locked(lambda: path.unlink(missing_ok=True))


def _retry_locked(action: Callable[[], None], attempts: int = 30, wait_s: float = 2.0) -> bool:
    """Repeat a file operation while OneDrive holds the file."""
    for _ in range(attempts):
        try:
            action()
            return True
        except PermissionError:
            time.sleep(wait_s)
    print("[BUFFER] a replay-buffer file stayed locked; left in place", flush=True)
    return False


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------
def platform_record() -> Dict:
    """Software versions, machine and source commit, for the run's `config.json`."""
    import sb3_contrib
    import stable_baselines3
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "sb3_contrib": sb3_contrib.__version__, "numpy": np.__version__,
            "os": platform.platform(), "machine": platform.node(),
            "cpu_count": os.cpu_count(), "git": _git_state()}


def _git_state() -> Dict:
    """The commit, and whether `src/` had uncommitted changes."""
    def git(*command: str) -> str:
        return subprocess.run(["git", *command], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout
    try:
        changes = git("status", "--porcelain", "--", ".").splitlines()
        return {"head": git("rev-parse", "HEAD").strip(),
                "src_dirty": any("__pycache__" not in line for line in changes)}
    except Exception:
        return {"head": "unknown", "src_dirty": None}


def disable_efficiency_mode() -> None:
    """Keep Windows from moving this process to the slow cores when it runs in the background
    (measured on TQC: 14 steps/s against 4-5).  Does nothing on other systems."""
    if sys.platform != "win32":
        return

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                    ("StateMask", ctypes.c_ulong)]
    state = PowerThrottling(1, 1, 0)            # execution-speed throttling: off
    process_power_throttling = 4
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), process_power_throttling,
                                       ctypes.byref(state), ctypes.sizeof(state))
    except (AttributeError, OSError):
        pass
