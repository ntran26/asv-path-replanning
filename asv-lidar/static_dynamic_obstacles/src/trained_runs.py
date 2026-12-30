"""Finding a trained policy: the model file, its learner, its label and its formulation."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Dict, Optional

import baseline_config

ROOT = Path(__file__).resolve().parents[1]
LEARNERS = ("ppo", "recurrent_ppo", "sac", "tqc", "td3")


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


def run_config(model_path: Path) -> Dict:
    """The run's `config.json`; empty when there is none."""
    path = model_path.parent / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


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


def run_label(model_path: Path) -> str:
    """`sacs1_bl3` for runs/sac_formulation_seed1_bl3/best_model.zip; another checkpoint adds
    its own name."""
    label = model_path.parent.name.replace("_formulation_seed", "s", 1)
    return label if model_path.stem == "best_model" else f"{label}_{model_path.stem}"


def frozen_baseline(config: Dict) -> Dict:
    """The frozen configuration the run trained on (baseline-v3 when it does not say)."""
    path = (config.get("baseline_config") or {}).get("path") or "configs/baseline_v3.json"
    path = ROOT / path.replace("\\", "/")                    # written on Windows, read on Linux too
    return json.loads(path.read_text())                      # an absolute path stays as it is


def install_overlay(baseline: Dict, constants, training) -> None:
    """Install the baseline's formulation overlay, if it has one, with its stage schedule."""
    module = baseline_config.overlay_module(baseline)
    if module:
        importlib.import_module(module).apply(constants)
        training.STAGE_SCHEDULE = constants.CURRICULUM_STAGE_FRACTIONS
