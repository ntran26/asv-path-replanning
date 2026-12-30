"""Reading a command whose defaults come from a script's CONFIG section."""
from __future__ import annotations

import argparse
from typing import List, Optional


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
