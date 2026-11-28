"""Build the code-explanation documents in documentation/ from their templates.

Each template (documentation/templates/<name>.md) is ordinary Markdown with marker lines that pull
the current source code in, so the quoted code always matches the repository:

    @code field_deployment/DYNAMIC/ros2_relay.py::RateGate            a class or function, whole
    @code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step       a method
    @code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step:1-40  lines 1-40 of that method
    @code static_dynamic_obstacles/src/constants.py:120-164           lines 120-164 of the file

Paths are relative to asv-lidar/.  A marker becomes a caption with the file and its line numbers,
then a fenced code block.  Symbols are found with the ast module, so they survive edits elsewhere
in the file; plain line ranges do not, and --check reports markers that no longer resolve.

    python documentation/tools/build_code_docs.py            build every template
    python documentation/tools/build_code_docs.py env        build one (name without .md)
    python documentation/tools/build_code_docs.py --check    resolve every marker, write nothing
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys

DOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(DOC)
CODE_ROOT = os.path.join(REPO, "asv-lidar")
TEMPLATES = os.path.join(DOC, "templates")
MARKER = re.compile(r"^@code\s+(?P<path>[^\s:]+)(?:::(?P<sym>[A-Za-z_][\w.]*))?(?::(?P<a>\d+)-(?P<b>\d+))?\s*$")

_cache: dict = {}


def source_lines(path: str):
    if path not in _cache:
        with open(os.path.join(CODE_ROOT, path), encoding="utf-8") as fh:
            text = fh.read().replace("\r\n", "\n")
        _cache[path] = (text.split("\n"), ast.parse(text))
    return _cache[path]


def find_symbol(tree: ast.AST, dotted: str):
    node = tree
    for part in dotted.split("."):
        found = None
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                found = child
                break
        if found is None:
            return None
        node = found
    return node


def resolve(m: re.Match):
    path, sym = m.group("path"), m.group("sym")
    lines, tree = source_lines(path)
    if sym:
        node = find_symbol(tree, sym)
        if node is None:
            raise LookupError(f"{path}: no symbol {sym}")
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        last = node.end_lineno
        if m.group("a"):
            a, b = int(m.group("a")), int(m.group("b"))
            first, last = first + a - 1, min(first + b - 1, last)
    else:
        if not m.group("a"):
            raise LookupError(f"{path}: give ::Symbol or :a-b")
        first, last = int(m.group("a")), int(m.group("b"))
    if not (1 <= first <= last <= len(lines)):
        raise LookupError(f"{path}: lines {first}-{last} outside 1-{len(lines)}")
    body = lines[first - 1:last]
    while body and not body[-1].strip():
        body.pop()
    # common indentation removed, so a method reads from column 0
    indents = [len(l) - len(l.lstrip()) for l in body if l.strip()]
    cut = min(indents) if indents else 0
    body = [l[cut:] for l in body]
    where = f"`{path}`, lines {first}-{first + len(body) - 1}"
    return where, body


def build(name: str, write: bool = True) -> int:
    src = os.path.join(TEMPLATES, name + ".md")
    out, errors = [], 0
    with open(src, encoding="utf-8") as fh:
        for n, line in enumerate(fh.read().split("\n"), 1):
            m = MARKER.match(line)
            if not m:
                out.append(line)
                continue
            try:
                where, body = resolve(m)
            except (LookupError, OSError, SyntaxError) as exc:
                print(f"{name}.md:{n}: {exc}", file=sys.stderr)
                errors += 1
                out.append(f"> MISSING CODE: {line}")
                continue
            out += [f"<sub>{where}</sub>", "", "```python", *body, "```"]
    if write and not errors:
        header = (f"<!-- Built by documentation/tools/build_code_docs.py from templates/{name}.md; "
                  f"edit the template, not this file. -->\n")
        with open(os.path.join(DOC, name + ".md"), "w", encoding="utf-8") as fh:
            fh.write(header + "\n".join(out).rstrip() + "\n")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="template names (default: all)")
    ap.add_argument("--check", action="store_true", help="resolve every marker, write nothing")
    args = ap.parse_args()
    names = args.names or sorted(f[:-3] for f in os.listdir(TEMPLATES) if f.endswith(".md"))
    errors = sum(build(n, write=not args.check) for n in names)
    print(f"{len(names)} template(s), {errors} unresolved marker(s)" + ("" if args.check else ", written"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
