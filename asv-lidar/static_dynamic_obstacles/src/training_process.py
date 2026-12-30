"""Process helpers of `train_asv.py`: CPU pinning, the console log and other trainings running."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional


def pin_to_cpus(training, learner_cpus: List[int], worker_cpus: List[int], torch_threads: int) -> None:
    """When `training` (the `train_formulation` module) starts its workers, pin them to
    `worker_cpus`, and this process to `learner_cpus` at AboveNormal priority."""
    import psutil                               # here and below: optional, only this and running_trainings use it

    class PinnedSubprocVecEnv(training.SubprocVecEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for worker in self.processes:
                psutil.Process(worker.pid).cpu_affinity(worker_cpus)
            learner = psutil.Process()
            learner.cpu_affinity(learner_cpus)
            learner.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
            print(f"[CPU] learner pinned to CPUs {learner_cpus[0]}-{learner_cpus[-1]} (AboveNormal, "
                  f"{torch_threads} threads), {len(self.processes)} workers to CPUs "
                  f"{worker_cpus[0]}-{worker_cpus[-1]}", flush=True)

    training.SubprocVecEnv = PinnedSubprocVecEnv


class ConsoleLog:
    """Copies the console output to a file while the `with` block runs."""

    def __init__(self, path: Path, append: bool):
        self.path, self.mode = path, "a" if append else "w"

    def __enter__(self) -> "ConsoleLog":
        self.file = open(self.path, self.mode, buffering=1, encoding="utf-8", errors="replace")
        sys.stdout, sys.stderr = _Tee(sys.__stdout__, self.file), _Tee(sys.__stderr__, self.file)
        return self

    def __exit__(self, *exc) -> None:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        self.file.close()


class _Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.file.write(text)
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def running_trainings(default_tag: str) -> List[str]:
    """Run directories that other processes are training now."""
    try:
        import psutil
    except ImportError:
        return []
    runs = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            tokens = [str(token).replace("\\", "/") for token in process.info["cmdline"] or []]
        except (psutil.Error, OSError):
            continue
        if process.info["pid"] == os.getpid() or any("multiprocessing" in token for token in tokens):
            continue
        name = run_name(tokens, default_tag)
        if name:
            runs.append(name)
    return runs


def run_name(tokens: List[str], default_tag: str) -> Optional[str]:
    """The run directory a training command line works on; None for another program."""
    def option(flag: str, default: str = "") -> str:
        return tokens[tokens.index(flag) + 1] if flag in tokens[:-1] else default

    script = next((t for t in tokens if t.endswith(("train_formulation.py", "train_asv.py"))), None)
    if script is None:
        return None
    direct = script.endswith("train_formulation.py")
    if direct and "--resume" in tokens:
        return Path(option("--resume")).name
    tag = option("--tag", "" if direct else default_tag)
    return (f"{option('--algo', 'ppo')}_formulation_seed{option('--seed', '0')}"
            + (f"_{tag}" if tag else "") + ("_smoke" if "--smoke" in tokens else ""))
