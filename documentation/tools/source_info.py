"""What the source code says about itself: signatures, docstrings, comments and callers.

Used by `build_code_docs.py`; nothing here runs the documented code, it is only parsed.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE_ROOT = os.path.join(REPO, "asv-lidar")
# Folders whose files are searched for callers
SEARCHED = ("static_dynamic_obstacles/src", "static_dynamic_obstacles/src/classical",
            "static_dynamic_obstacles/src/colregs", "static_dynamic_obstacles/src/reward",
            "static_dynamic_obstacles/bluefin", "static_dynamic_obstacles/tools/tiers",
            "field_deployment/DYNAMIC", "field_deployment/DYNAMIC/trial_analysis")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

_files: Dict[str, Tuple[List[str], ast.Module]] = {}


@dataclass
class Parameter:
    name: str
    type: str = ""
    default: str = ""
    text: str = ""                      # from a comment on its line, when there is one


@dataclass
class Symbol:
    """A class or function as an entry of the documentation needs it."""
    path: str
    name: str                           # dotted: Tracker.update
    kind: str                           # class, dataclass, function, method, property
    first: int
    last: int
    signature: str
    summary: str                        # first sentence of the docstring
    parameters: List[Parameter] = field(default_factory=list)
    returns: str = ""                   # the annotation
    gives_value: bool = False           # a `return <value>` or a `yield`
    raises: List[str] = field(default_factory=list)
    methods: List[Tuple[str, str]] = field(default_factory=list)


def source(path: str) -> Tuple[List[str], ast.Module]:
    """Lines and syntax tree of a file given relative to asv-lidar/."""
    if path not in _files:
        with open(os.path.join(CODE_ROOT, path), encoding="utf-8") as fh:
            text = fh.read().replace("\r\n", "\n")
        _files[path] = (text.split("\n"), ast.parse(text))
    return _files[path]


def find_node(path: str, dotted: str):
    node = source(path)[1]
    for part in dotted.split("."):
        node = next((child for child in ast.iter_child_nodes(node)
                     if isinstance(child, (*FUNCTIONS, ast.ClassDef)) and child.name == part), None)
        if node is None:
            raise LookupError(f"{path}: no symbol {dotted}")
    return node


def first_line(node) -> int:
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def describe(path: str, dotted: str) -> Symbol:
    node, lines = find_node(path, dotted), source(path)[0]
    info = Symbol(path, dotted, _kind(node, dotted), first_line(node), node.end_lineno, "", _summary(node))
    if isinstance(node, ast.ClassDef):
        init = next((n for n in node.body if isinstance(n, FUNCTIONS) and n.name == "__init__"), None)
        info.parameters = (_fields(node, lines) if info.kind == "dataclass" or init is None
                           else _parameters(init, lines, bound=1))
        info.methods = [(n.name, _summary(n)) for n in node.body
                        if isinstance(n, FUNCTIONS) and not n.name.startswith("__")]
    else:
        static = any(ast.unparse(d) == "staticmethod" for d in node.decorator_list)
        info.parameters = _parameters(node, lines, bound=int("." in dotted and not static))
        info.returns = ast.unparse(node.returns) if node.returns else ""
        own = list(_own_nodes(node))
        info.gives_value = any(isinstance(n, (ast.Yield, ast.YieldFrom)) or
                               isinstance(n, ast.Return) and n.value is not None and
                               not (isinstance(n.value, ast.Constant) and n.value.value is None) for n in own)
        for n in own:
            exc = n.exc.func if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) else None
            if exc is not None and ast.unparse(exc) not in info.raises:
                info.raises.append(ast.unparse(exc))
    info.signature = _signature(info)
    return info


def _kind(node, dotted: str) -> str:
    decorators = [ast.unparse(d) for d in node.decorator_list]
    if isinstance(node, ast.ClassDef):
        return "dataclass" if any("dataclass" in d for d in decorators) else "class"
    if "property" in decorators:
        return "property"
    return "method" if "." in dotted else "function"


def _summary(node) -> str:
    """The first sentence of the docstring, or ""."""
    text = (ast.get_docstring(node) or "").split("\n\n")[0]
    text = " ".join(text.split())
    end = re.search(r"(?<!e\.g)(?<!i\.e)(?<!vs)(?<!al)[.](?=\s+[A-Z`(])", text)
    return text[:end.end()] if end else text


def _comment(line: str) -> str:
    code, mark, text = line.partition("  # ")
    text = text.strip()
    return "" if not mark or text.startswith(("noqa", "type:", "---")) else text


def _parameters(node, lines, bound: int = 0) -> List[Parameter]:
    """The parameters of a function without its first `bound` ones (`self` or `cls`)."""
    a = node.args
    plain = a.posonlyargs + a.args
    defaults = [None] * (len(plain) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(plain, defaults))
    if a.vararg:
        pairs.append((a.vararg, None))
    pairs += list(zip(a.kwonlyargs, a.kw_defaults))
    if a.kwarg:
        pairs.append((a.kwarg, None))
    on_line: Dict[int, int] = {}
    for arg, _ in pairs:
        on_line[arg.lineno] = on_line.get(arg.lineno, 0) + 1
    out = []
    for arg, default in pairs[bound:]:
        stars = "*" if arg is a.vararg else "**" if arg is a.kwarg else ""
        out.append(Parameter(stars + arg.arg, ast.unparse(arg.annotation) if arg.annotation else "",
                             ast.unparse(default) if default is not None else "",
                             _comment(lines[arg.lineno - 1]) if on_line[arg.lineno] == 1 else ""))
    return out


def _fields(node, lines) -> List[Parameter]:
    return [Parameter(n.target.id, ast.unparse(n.annotation), ast.unparse(n.value) if n.value else "",
                      _comment(lines[n.end_lineno - 1]))
            for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]


def _signature(info: Symbol) -> str:
    if info.kind == "property":
        return info.name + (f" -> {info.returns}" if info.returns else "")
    names = [p.name + (f"={p.default}" if p.default else "") for p in info.parameters]
    head = ("class " if info.kind in ("class", "dataclass") else "") + info.name
    tail = f" -> {info.returns}" if info.returns else ""
    line = f"{head}({', '.join(names)}){tail}"
    if len(line) <= 96:
        return line
    rows, row = [], "   "
    for name in names:
        if len(row) + len(name) > 92:
            rows.append(row)
            row = "   "
        row += f" {name},"
    return f"{head}(\n" + "\n".join([*rows, row.rstrip(",")]) + f"){tail}"


def _own_nodes(node):
    """The nodes of a function without those of functions defined inside it."""
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (*FUNCTIONS, ast.ClassDef, ast.Lambda)):
            yield child
            yield from _own_nodes(child)


# ---------------------------------------------------------------------------
# Callers
# ---------------------------------------------------------------------------
_callers: Optional[Dict[Tuple[str, str], List[Tuple[str, str]]]] = None


def callers(path: str, dotted: str) -> List[Tuple[str, str]]:
    """The (file, function) pairs that call a symbol, as far as reading the code can tell.

    A method called on an object is matched by name, and only when one class has that method.
    """
    global _callers
    if _callers is None:
        _callers = _find_callers()
    return _callers.get((path, dotted), [])


def _find_callers():
    files = [f"{folder}/{name}" for folder in SEARCHED
             for name in sorted(os.listdir(os.path.join(CODE_ROOT, folder))) if name.endswith(".py")]
    modules: Dict[str, str] = {}
    methods: Dict[str, List[Tuple[str, str]]] = {}
    scopes = []
    for path in files:
        modules.setdefault(os.path.basename(path)[:-3], path)
        for node in source(path)[1].body:
            if isinstance(node, FUNCTIONS):
                scopes.append((path, node.name, None, node))
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, FUNCTIONS):
                        methods.setdefault(sub.name, []).append((path, f"{node.name}.{sub.name}"))
                        scopes.append((path, f"{node.name}.{sub.name}", node.name, sub))
    defined = {path: {n.name for n in source(path)[1].body if isinstance(n, (*FUNCTIONS, ast.ClassDef))}
               for path in files}
    known = {pair for pairs in methods.values() for pair in pairs}
    found: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for path, scope, cls, node in scopes:
        names, aliases = _imports(source(path)[1], modules, path)
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            f, target = call.func, None
            if isinstance(f, ast.Name):
                target = (path, f.id) if f.id in defined[path] else names.get(f.id)
            elif isinstance(f, ast.Attribute):
                owner = f.value.id if isinstance(f.value, ast.Name) else None
                if owner == "self" and (path, f"{cls}.{f.attr}") in known:
                    target = (path, f"{cls}.{f.attr}")
                elif owner in aliases and f.attr in defined.get(aliases[owner], ()):
                    target = (aliases[owner], f.attr)
                elif len(methods.get(f.attr, ())) == 1:
                    target = methods[f.attr][0]
            if target and target != (path, scope) and (path, scope) not in found.setdefault(target, []):
                found[target].append((path, scope))
    return found


def _imports(tree, modules: Dict[str, str], path: str):
    """Imported names {name: (file, symbol)} and module aliases {alias: file}, project files only."""
    names, aliases = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[-1]
            for item in node.names:
                if module in modules:
                    names[item.asname or item.name] = (modules[module], item.name)
                elif item.name in modules:
                    aliases[item.asname or item.name] = modules[item.name]
        elif isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[-1] in modules:
                    aliases[item.asname or item.name] = modules[item.name.split(".")[-1]]
    return names, aliases
