"""Creates the runtime safety filter for a `SAFETY_VERSION` number."""
from __future__ import annotations

import importlib

NEWEST_VERSION = 19      # later prototypes are created by their own tools, not by the environment


def create_safety_filter(version: int):
    """`safety_v<N>.SafetyFilterV<N>`; a number above the newest version gives version 3."""
    number = version if 2 <= version <= NEWEST_VERSION else 3
    return getattr(importlib.import_module(f"safety_v{number}"), f"SafetyFilterV{number}")()
