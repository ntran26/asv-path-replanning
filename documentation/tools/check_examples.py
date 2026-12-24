"""Run the examples of the code documents and compare their results.

    python documentation/tools/check_examples.py            all documents
    python documentation/tools/check_examples.py rl_policy_perception

Every `>>>` example in templates/descriptions runs in the module that defines the function, with
`np` (numpy) and `math` at hand.  Exit status 1 if any result differs.
"""
from __future__ import annotations

import doctest
import importlib
import math
import os
import sys

import numpy as np

from build_code_docs import Document, document_names
from source_info import CODE_ROOT

FOLDERS = ("static_dynamic_obstacles", "static_dynamic_obstacles/src", "static_dynamic_obstacles/bluefin",
           "static_dynamic_obstacles/bluefin/feb2026", "field_deployment/DYNAMIC")


def module_of(path: str):
    """Import a source file by the name the project itself uses for it."""
    folder = max((f for f in FOLDERS if path.startswith(f + "/")), key=len, default=os.path.dirname(path))
    return importlib.import_module(path[len(folder) + 1:-3].replace("/", "."))


def main() -> int:
    sys.path[:0] = [os.path.join(CODE_ROOT, folder) for folder in reversed(FOLDERS)]
    sys.path.insert(0, os.path.join(CODE_ROOT, "field_deployment/DYNAMIC/trial_analysis"))
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    for name in sys.argv[1:] or document_names():
        for entry in Document(name).entries:
            if not entry.description.example:
                continue
            module = module_of(entry.symbol.path)
            names = {"np": np, "math": math, **vars(module)}
            text = "\n".join(entry.description.example) + "\n"
            title = f"{name}: {entry.symbol.name}"
            runner.run(doctest.DocTestParser().get_doctest(text, names, title, entry.symbol.path, 0))
    result = runner.summarize(verbose=False)
    print(f"{result.attempted} example(s), {result.failed} failed")
    return 1 if result.failed else 0


if __name__ == "__main__":
    sys.exit(main())
