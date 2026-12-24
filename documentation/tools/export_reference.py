"""Write the entries of the code documents as data for the Code Atlas: reference.json.

    python documentation/tools/export_reference.py <folder of the Atlas page>

One record per class or function: name, file, signature, summary, parameters, return value, example,
how it works and callers, as in the documents.  The source code itself is left out.  Needs the
`markdown` package.
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
from typing import Dict, List

import markdown

from build_code_docs import Document, Entry, document_names
from source_info import callers


def to_html(text: str) -> str:
    """Markdown as HTML, with the equations in the delimiters MathJax reads and links as plain text."""
    kept: List[str] = []

    def keep(value: str) -> str:
        kept.append(value)
        return f"\ue000{len(kept) - 1}\ue001"

    text = re.sub(r"^```\w*\n(.*?)^```", lambda m: keep(f"<pre>{html.escape(m[1])}</pre>"), text, flags=re.M | re.S)
    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{html.escape(m[1])}</code>"), text)
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(rf"\[{html.escape(m[1])}\]"), text, flags=re.S)
    text = re.sub(r"\$([^$]+)\$", lambda m: keep(rf"\({html.escape(m[1])}\)"), text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = markdown.markdown(html.escape(text, quote=False), extensions=["tables", "sane_lists"])
    while "\ue000" in text:
        text = re.sub("\ue000(\\d+)\ue001", lambda m: kept[int(m[1])], text)
    return text


def inline(text: str) -> str:
    return re.sub(r"^<p>(.*)</p>$", r"\1", to_html(text), flags=re.S)


def record(entry: Entry, document: Document) -> Dict:
    symbol, given = entry.symbol, entry.description
    used_by = [f"{os.path.basename(path)[:-3]}.{scope}" for path, scope in callers(symbol.path, symbol.name)]
    signature = symbol.signature if symbol.kind != "property" and (symbol.parameters or symbol.returns) else ""
    out = {"key": entry.anchor, "title": entry.title, "document": document.name, "section": entry.section,
           "file": symbol.path, "line": symbol.first, "summary": inline(entry.summary), "signature": signature,
           "parameters": [[p.name, p.type, p.default, inline(p.text)] for p in symbol.parameters],
           "type": symbol.returns, "returns": inline(given.returns), "raises": symbol.raises,
           "example": "\n".join(given.example), "how": to_html(entry.text), "used_by": used_by}
    return {name: value for name, value in out.items() if value}


def main() -> int:
    records: Dict[str, Dict] = {}
    for name in document_names():
        document = Document(name)
        if document.problems:
            print(f"{name}: {len(document.problems)} problem(s); run build_code_docs.py --check", file=sys.stderr)
            return 1
        for entry in document.entries:
            records.setdefault(entry.anchor, record(entry, document))
    path = os.path.join(sys.argv[1], "reference.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in records.values()) + "\n]\n")
    print(f"{len(records)} entries, {os.path.getsize(path) / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
