"""Build the code documents in documentation/ from their templates and the source code.

    python documentation/tools/build_code_docs.py            build every document and the index
    python documentation/tools/build_code_docs.py rl_policy_env     build one (name without .md)
    python documentation/tools/build_code_docs.py --check    report problems, write nothing

A template (documentation/templates/<name>.md) is Markdown with marker lines that name the code:

    @code field_deployment/DYNAMIC/ros2_relay.py::RateGate            a class or function
    @code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step       a method
    @code static_dynamic_obstacles/src/env.py::ASVLidarEnv.step | obs = self | return obs
                                                                      a part of that method
    @code static_dynamic_obstacles/src/constants.py | CLUSTER_EPS | DYNAMIC_SPEED_OFF
                                                                      a part of the file

Paths are relative to asv-lidar/.  A class or function becomes a reference entry: signature, summary,
parameters, return value, exceptions, example, how it works, callers and source.  The text after the
marker is the "how it works"; the text after several markers in a row introduces all of them.

A part runs from the first line that starts with the first text to the next line that starts with the
second (indentation ignored); "< text" stops before that line instead, and without a second text it
runs to the end of the symbol or file.

What the code does not say itself is in documentation/templates/descriptions/<name>.txt, and in
common.txt for names with one meaning everywhere:

    ranges : range of every beam [m]          a parameter, wherever it appears in the document
    [cpa]                                     then, for one class or function:
    . Closest point of approach.              its summary, when the docstring has none
    p_os : own position (x, y) [m]            its parameters
    -> (distance [m], time [s])               its return value
    >>> cpa((0, 0), (0, 1), (5, 5), (-1, 0))  an example; check_examples.py runs it
    (0.0, 5.0)

[simulate.py:rms] names the file too, for a name that the document explains in several files.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from source_info import CODE_ROOT, Symbol, callers, describe, first_line, find_node, source

DOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(DOC, "templates")
DESCRIPTIONS = os.path.join(TEMPLATES, "descriptions")
MARKER = re.compile(r"^@code\s+(?P<path>[^\s:]+)(?:::(?P<sym>[A-Za-z_][\w.]*))?"
                    r"(?:\s+\|\s(?P<first>[^|]*)(?:\|\s(?P<last>[^|]*))?)?\s*$")
OPEN_SOURCE_LINES = 12                  # longer code is folded
MAX_CALLERS = 5


@dataclass
class Description:
    summary: str = ""
    parameters: Dict[str, str] = field(default_factory=dict)
    returns: str = ""
    example: List[str] = field(default_factory=list)


@dataclass
class Entry:
    """One documented class or function, for the documents and the index."""
    document: str
    section: str
    symbol: Symbol
    description: Description
    text: str = ""                      # how it works

    @property
    def title(self) -> str:
        name = self.symbol.name
        return f"class {name}" if self.symbol.kind in ("class", "dataclass") else \
            name if self.symbol.kind == "property" else f"{name}()"

    @property
    def anchor(self) -> str:
        return os.path.basename(self.symbol.path)[:-3] + "." + self.symbol.name

    @property
    def summary(self) -> str:
        return self.description.summary or self.symbol.summary


# ---------------------------------------------------------------------------
# Reading the templates and descriptions
# ---------------------------------------------------------------------------
def read_descriptions(name: str) -> Tuple[Dict[str, str], Dict[str, Description]]:
    """Parameter meanings for the whole document, and the descriptions of its symbols."""
    path = os.path.join(DESCRIPTIONS, name + ".txt")
    general: Dict[str, str] = {}
    symbols: Dict[str, Description] = {}
    current: Optional[Description] = None
    if not os.path.exists(path):
        return general, symbols
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh.read().split("\n"), 1):
            header = re.fullmatch(r"\[((?:\w+\.py:)?[A-Za-z_][\w.]*)\]", line.strip())
            if current is not None and current.example and line.strip() and not header:
                current.example.append(line)
            elif not line.strip() or line.startswith("#"):
                continue
            elif header:
                current = symbols.setdefault(header[1], Description())
            elif current is not None and line.startswith(">>>"):
                current.example.append(line)
            elif current is not None and line.startswith(". "):
                current.summary = line[2:].strip()
            elif current is not None and line.startswith("-> "):
                current.returns = line[3:].strip()
            elif " : " in line:
                names, text = line.split(" : ", 1)
                target = general if current is None else current.parameters
                target.update({n.strip(): text.strip() for n in names.split(",")})
            else:
                raise SystemExit(f"descriptions/{name}.txt:{number}: not understood: {line}")
    return general, symbols


def find_line(lines, text: str, first: int, last: int, path: str) -> int:
    """Number of the first line between `first` and `last` that starts with `text`."""
    for number in range(first, last + 1):
        if lines[number - 1].strip().startswith(text.strip()):
            return number
    raise LookupError(f"{path}: no line starting with {text.strip()!r} in lines {first}-{last}")


def quoted_lines(m: re.Match) -> Tuple[int, int]:
    """First and last line of the code a marker names."""
    path = m["path"]
    lines, _ = source(path)
    if m["sym"]:
        node = find_node(path, m["sym"])
        first, last = first_line(node), node.end_lineno
    elif m["first"]:
        first, last = 1, len(lines)
    else:
        raise LookupError(f"{path}: give ::Symbol or | first text | last text")
    if m["first"]:
        first = find_line(lines, m["first"], first, last, path)
        end = (m["last"] or "").strip()
        if end.startswith("<"):
            last = find_line(lines, end[1:], first + 1, last, path) - 1
        elif end:
            last = find_line(lines, end, first, last, path)
        while first > 1 and lines[first - 2].strip().startswith("@"):      # the decorators above
            first -= 1
    while last > first and not lines[last - 1].strip():
        last -= 1
    return first, last


def code(path: str, first: int, last: int) -> List[str]:
    """Those lines of a file without their common indentation."""
    body = source(path)[0][first - 1:last]
    cut = min((len(line) - len(line.lstrip()) for line in body if line.strip()), default=0)
    return [line[cut:] for line in body]


# ---------------------------------------------------------------------------
# Building one document
# ---------------------------------------------------------------------------
class Document:

    def __init__(self, name: str) -> None:
        self.name = name
        self.entries: List[Entry] = []
        self.problems: List[str] = []
        self.common = read_descriptions("common")[0]
        self.general, self.described = read_descriptions(name)
        self.used = set()
        self.section, self.level = "", 2
        self.out: List[str] = []
        with open(os.path.join(TEMPLATES, name + ".md"), encoding="utf-8") as fh:
            self._read(fh.read().split("\n"))
        for unused in sorted(set(self.described) - self.used):
            self.problems.append(f"descriptions of {unused}, which the template does not show")

    def _read(self, lines: List[str]) -> None:
        i, fenced = 0, False
        while i < len(lines):
            line = lines[i]
            if line.startswith("```"):
                fenced = not fenced
            if fenced or not line.startswith("@code"):
                heading = None if fenced else re.match(r"^(#{2,4}) (.*)$", line)
                if heading:
                    self.section, self.level = heading[2], len(heading[1])
                self.out.append(line)
                i += 1
                continue
            markers, i = self._markers(lines, i)
            text, i = self._text(lines, i)
            self._render(markers, text)

    def _markers(self, lines, i):
        """Consecutive markers, which share the text that follows the last of them."""
        markers = []
        while i < len(lines) and (lines[i].startswith("@code") or not lines[i].strip()):
            if lines[i].strip():
                markers.append((i + 1, lines[i]))
            i += 1
        return markers, i

    def _text(self, lines, i):
        start, fenced = i, False
        while i < len(lines) and (fenced or not lines[i].startswith(("@code", "#", "---"))):
            fenced ^= lines[i].startswith("```")
            i += 1
        return "\n".join(lines[start:i]).strip(), i

    def _render(self, markers, text: str) -> None:
        resolved = []
        for number, line in markers:
            m = MARKER.match(line)
            try:
                if not m:
                    raise LookupError(f"not a marker: {line}")
                resolved.append((m, *quoted_lines(m)))
            except (LookupError, OSError, SyntaxError) as exc:
                self.problems.append(f"template line {number}: {exc}")
        whole = [m for m, _, _ in resolved if m["sym"] and not m["first"]]
        shared = len(resolved) > 1 and text
        if shared:
            self.out += [self._names(whole), "", text, ""] if len(whole) > 1 else [text, ""]
        for m, first, last in resolved:
            if m["sym"] and not m["first"]:
                self._render_entry(m, "" if shared else text)
            else:
                self._render_part(m, first, last, "" if shared else text)

    @staticmethod
    def _names(markers) -> str:
        names = [f"`{m['sym'].split('.')[-1]}`" for m in markers]
        return "**" + ", ".join(names[:-1]) + f" and {names[-1]}**"

    def _render_part(self, m, first: int, last: int, text: str) -> None:
        """A piece of a file or of a long function: the explanation, then the code."""
        where = f"`{m['sym']}` in " if m["sym"] else ""
        if text:
            self.out += [text, ""]
        self.out += [*self._source(m["path"], first, last, f"{where}{_link(m['path'], first, last)}"), ""]

    def _render_entry(self, m, text: str) -> None:
        symbol = describe(m["path"], m["sym"])
        key = f"{os.path.basename(symbol.path)}:{symbol.name}"
        key = key if key in self.described else symbol.name
        given = self.described.get(key) or Description()
        self.used.add(key)
        entry = Entry(self.name, self.section, symbol, given, text)
        self.entries.append(entry)
        if not entry.summary:
            self.problems.append(f"{symbol.name}: no summary")
        self.out += [f'<a id="{entry.anchor}"></a>', "", f"{'#' * min(self.level + 1, 5)} `{entry.title}`", "",
                     entry.summary, ""]
        if symbol.kind != "property" and (symbol.parameters or symbol.returns):
            self.out += ["```python", symbol.signature, "```", ""]
        self.out += self._parameters(symbol, given)
        self.out += self._returns(symbol, given)
        if given.example:
            self.out += ["**Example**", "", "```python", *given.example, "```", ""]
        if symbol.methods:
            self.out += self._methods(symbol)
        if text:
            self.out += ["**How it works**", "", text, ""]
        used_by = callers(symbol.path, symbol.name)
        if used_by:
            names = [self._caller(symbol, path, scope) for path, scope in used_by[:MAX_CALLERS]]
            more = len(used_by) - MAX_CALLERS
            self.out += ["**Used by** " + ", ".join(names) + (f" and {more} more" if more > 0 else ""), ""]
        self.out += [*self._source(symbol.path, symbol.first, symbol.last,
                                   _link(symbol.path, symbol.first, symbol.last)), ""]

    def _caller(self, symbol: Symbol, path: str, scope: str) -> str:
        """A caller's name, linked to its entry when a document has one."""
        module = os.path.basename(path)[:-3]
        name = f"`{scope if path == symbol.path else module + '.' + scope}`"
        where = entry_documents().get((path, scope))
        if not where:
            return name
        return f"[{name}]({'' if where == self.name else where + '.md'}#{module}.{scope})"

    def _parameters(self, symbol: Symbol, given: Description) -> List[str]:
        if not symbol.parameters:
            return []
        rows, title = [], "Fields" if symbol.kind == "dataclass" else "Parameters"
        for p in symbol.parameters:
            name = p.name.lstrip("*")
            text = given.parameters.get(name) or p.text or self.general.get(name) or self.common.get(name)
            if not text:
                self.problems.append(f"{symbol.name}: parameter {name} is not described")
            p.text = text or ""
            row = [f"`{p.name}`", _cell(p.type), _cell(p.default), p.text]
            if rows and rows[-1][1:] == row[1:]:            # x and y, with one meaning
                rows[-1][0] += ", " + row[0]
            else:
                rows.append(row)
        for name in set(given.parameters) - {p.name.lstrip("*") for p in symbol.parameters}:
            self.problems.append(f"{symbol.name}: has no parameter {name}")
        return [f"**{title}**", "", *_table(["Name", "Type", "Default", "Meaning"], rows), ""]

    def _returns(self, symbol: Symbol, given: Description) -> List[str]:
        out = []
        if symbol.gives_value or given.returns:
            if not (given.returns or symbol.returns or symbol.kind == "property"):
                self.problems.append(f"{symbol.name}: the return value is not described")
            kind = f"`{symbol.returns}`" if symbol.returns else ""
            dash = " – " if kind and given.returns else ""
            out += [f"**Returns** {kind}{dash}{given.returns}", ""]
        if symbol.raises:
            out += ["**Raises** " + ", ".join(f"`{name}`" for name in symbol.raises), ""]
        return out

    @staticmethod
    def _methods(symbol: Symbol) -> List[str]:
        rows = [[f"`{name}`", summary] for name, summary in symbol.methods if summary]
        return ["**Methods**", "", *_table(["Name", "Purpose"], rows), ""] if len(rows) > 1 else []

    @staticmethod
    def _source(path: str, first: int, last: int, where: str) -> List[str]:
        body = code(path, first, last)
        block = ["```python", *body, "```"]
        if len(body) <= OPEN_SOURCE_LINES:
            return [f"<sub>Source: {where}</sub>", "", *block]
        return ["<details>", f"<summary>Source: {_plain(where)} ({len(body)} lines)</summary>", "", *block, "",
                "</details>"]

    def index(self) -> List[str]:
        """The document's functions and classes by file, with links to their entries."""
        out = ["## Index", "", "Every class and function explained above, by file.", ""]
        for path in dict.fromkeys(e.symbol.path for e in self.entries):
            rows = [[f"[`{e.title}`](#{e.anchor})", e.summary] for e in self.entries if e.symbol.path == path]
            out += [f"**`{path}`**", "", *_table(["Name", "Purpose"], rows), ""]
        return out

    def _contents(self) -> None:
        """Replace the list under "## Contents" by links to the sections."""
        if "## Contents" not in self.out:
            return
        start = self.out.index("## Contents") + 1
        end = next(i for i in range(start, len(self.out)) if self.out[i].startswith(("## ", "---")))
        sections = [line[3:] for line in _unfenced(self.out[end:]) if line.startswith("## ")] + ["Index"]
        self.out[start:end] = ["", *[f"- [{title}](#{_slug(title)})" for title in sections], ""]

    def markdown(self) -> str:
        self._contents()
        header = (f"<!-- Built by documentation/tools/build_code_docs.py from templates/{self.name}.md and the "
                  f"source code; edit the template or templates/descriptions, not this file. -->")
        text = "\n".join([header, *self.out, "", "---", "", *self.index()])
        parts = re.split(r"(^```.*?^```$)", text, flags=re.M | re.S)     # code blocks keep their blank lines
        parts[::2] = [re.sub(r"\n{3,}", "\n\n", part) for part in parts[::2]]
        return "".join(parts).rstrip() + "\n"


def _unfenced(lines: List[str]) -> List[str]:
    """The lines outside code blocks."""
    out, fenced = [], False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
        elif not fenced:
            out.append(line)
    return out


def _slug(title: str) -> str:
    """The anchor that GitHub and VS Code give a heading."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def _link(path: str, first: int, last: int) -> str:
    return f"[`{path}`](../asv-lidar/{path}#L{first}), lines {first}–{last}"


def _plain(text: str) -> str:
    """A link written as HTML, since Markdown is not read inside <summary>."""
    text = re.sub(r"\[`([^`]+)`\]\(([^)]+)\)", r'<a href="\2"><code>\1</code></a>', text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def _cell(value: str) -> str:
    return "`" + value.replace("|", "\\|") + "`" if value else ""


def _table(head: List[str], rows: List[List[str]]) -> List[str]:
    """A Markdown table; columns without any entry are left out."""
    keep = [k for k in range(len(head)) if any(row[k] for row in rows)]
    lines = [[head[k] for k in keep], ["---"] * len(keep), *[[row[k] for k in keep] for row in rows]]
    return ["| " + " | ".join(line) + " |" for line in lines]


# ---------------------------------------------------------------------------
# All documents
# ---------------------------------------------------------------------------
def document_names() -> List[str]:
    return sorted(f[:-3] for f in os.listdir(TEMPLATES) if f.endswith(".md"))


@lru_cache(maxsize=None)
def entry_documents() -> Dict[Tuple[str, str], str]:
    """The document that holds the entry of each (file, symbol), from the templates' markers."""
    found = {}
    for name in document_names():
        with open(os.path.join(TEMPLATES, name + ".md"), encoding="utf-8") as fh:
            for m in filter(None, map(MARKER.match, fh.read().split("\n"))):
                if m["sym"] and not m["first"]:
                    found.setdefault((m["path"], m["sym"]), name)
    return found


def write_index(documents: List[Document]) -> None:
    """INDEX.md: every documented class and function in alphabetical order."""
    entries = sorted((e for d in documents for e in d.entries),
                     key=lambda e: (e.symbol.name.split(".")[-1].strip("_").lower(), e.anchor))
    rows = [[f"[`{e.title}`]({e.document}.md#{e.anchor})", f"`{os.path.basename(e.symbol.path)}`", e.summary]
            for e in entries]
    out = ["<!-- Built by documentation/tools/build_code_docs.py. -->", "# Index of functions and classes", "",
           f"The {len(entries)} classes and functions explained in these documents, by name (a method is "
           "listed under its own name, not its class). Each links to its entry.", "",
           *_table(["Name", "File", "Purpose"], rows)]
    _write(os.path.join(DOC, "INDEX.md"), "\n".join(out) + "\n")


def _write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="template names (default: all)")
    ap.add_argument("--check", action="store_true", help="report problems, write nothing")
    args = ap.parse_args()
    names = args.names or document_names()
    documents = [Document(name) for name in names]
    problems = [f"{d.name}: {problem}" for d in documents for problem in d.problems]
    print("\n".join(problems), file=sys.stderr)
    if not args.check and not problems:
        for document in documents:
            _write(os.path.join(DOC, document.name + ".md"), document.markdown())
        if not args.names:
            write_index(documents)
    print(f"{len(names)} document(s), {sum(len(d.entries) for d in documents)} entries, "
          f"{len(problems)} problem(s)" + ("" if args.check or problems else ", written"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
