"""Apply text edits to the thesis master Word file as tracked changes.

Since 2026-12-11 the Word file `PhD/0 Thesis/Thesis_master.docx` is the master for Chapters 2-7;
the markdown drafts are frozen as the record and `build_thesis_docx.py` is no longer run over it.
Each fix is applied here as a Word tracked change and logged in
`planning/THESIS/corrections/WORD_MASTER_LOG.md`.

Usage (from this folder):
    python word_tracked_edit.py EDITS.json [--doc PATH] [--author NAME] [--dry-run]

EDITS.json is a list of edits, applied in order. Each edit is one of
    {"old": "exact text", "new": "replacement"}          tracked deletion + insertion
    {"after": "exact anchor text", "new": "inserted"}     tracked insertion after the anchor
    {"math": "text of one equation", "new": "$LaTeX$"}  tracked replacement of a whole equation
with optional "format": "keep" (default: the inserted run copies the formatting of the first
replaced run, or of the anchor's last run) or "plain" (the copy drops highlighting, so text
taken out of a yellow [CHECK] marker is not highlighted).

"new" may hold inline math between dollar signs, e.g. "where $L_{pp}$ is"; each math part is
converted with pandoc into a Word equation, as in the chapters. For "math", the given text is
matched against the plain text of each Word equation in the document (its characters run
together, e.g. "af=2L" for a_f = 2L) and must be contained in exactly one of them; that
equation is deleted and the new one inserted in its place ("new": "" deletes it only).
Optional for "math": "exact": true (the equation's text must equal the given text) and
"in": "paragraph text" (search only the one paragraph containing that text).
With "all": true and "count": n, every one of exactly n matching equations is replaced.
"old" and "after" may instead name a table cell: "table": "Table 5.4.", "row": 1, "col": 2.
"old" and "after" also take "in", with "occurrence": n for the n-th match in that paragraph
(default the first), e.g. {"old": "	", "new": "", "in": "(3.3a)"} deletes the first tab of the
paragraph of Eq. (3.3a).

The text to find ("old" or "after") must occur exactly once in the document, counting the
visible text of every paragraph (body and table cells) and ignoring text already deleted and
the text of equations. It may span several runs of one paragraph, but not two paragraphs. If
any edit fails, nothing is written. Before writing, the master is copied to `<name>.bak.docx`
beside it.
"""
import argparse
import datetime
import json
import re
import shutil
import sys
import zipfile
from copy import deepcopy
from pathlib import Path

from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
XML_NS = 'http://www.w3.org/XML/1998/namespace'
DEFAULT_DOC = Path(r'C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD\0 Thesis'
                   r'\Thesis_master.docx')


def q(tag):
    return f'{{{W}}}{tag}'


def run_text(r):
    """Visible text of a run; None if the run holds content this tool cannot split."""
    parts = []
    for ch in r:
        if ch.tag == q('rPr'):
            continue
        if ch.tag == q('t'):
            parts.append(ch.text or '')
        elif ch.tag == q('tab'):
            parts.append('\t')
        else:
            return None
    return ''.join(parts)


def para_runs(p):
    """(run, start, end, text) for the direct runs of a paragraph, in order."""
    out, pos = [], 0
    for ch in p:
        if ch.tag == q('r'):
            t = run_text(ch)
            if t is None:
                t = ''.join(x.text or '' for x in ch.iter(q('t')))
                out.append((ch, pos, pos + len(t), None))
            else:
                out.append((ch, pos, pos + len(t), t))
            pos += len(t)
        elif ch.tag == q('ins'):
            for r in ch.iter(q('r')):
                t = ''.join(x.text or '' for x in r.iter(q('t')))
                out.append((r, pos, pos + len(t), None))
                pos += len(t)
    return out


def para_text(p):
    return ''.join(x[3] if x[3] is not None else
                   ''.join(t.text or '' for t in x[0].iter(q('t'))) for x in para_runs(p))


def set_text(r, text):
    for ch in list(r):
        if ch.tag != q('rPr'):
            r.remove(ch)
    t = etree.SubElement(r, q('t'))
    t.text = text
    t.set(f'{{{XML_NS}}}space', 'preserve')


def split_run(r, k, text):
    """Split run r at offset k of its text; return the right-hand run (inserted after r)."""
    right = deepcopy(r)
    set_text(r, text[:k])
    set_text(right, text[k:])
    r.addnext(right)
    return right


def isolate(p, start, end):
    """Split runs so that [start, end) is covered by whole direct runs; return them."""
    for edge in (start, end):
        for r, a, b, t in para_runs(p):
            if a < edge < b:
                if t is None or r.getparent() is not p:
                    raise ValueError('the text boundary falls inside a run this tool cannot split')
                split_run(r, edge - a, t)
                break
    span = [x for x in para_runs(p) if x[1] >= start and x[2] <= end and x[2] > x[1]]
    for r, a, b, t in span:
        if r.getparent() is not p:
            raise ValueError('the text overlaps an earlier tracked insertion')
    return [x[0] for x in span]


def new_run(model, text, fmt):
    r = etree.Element(q('r'))
    rpr = model.find(q('rPr')) if model is not None else None
    if rpr is not None:
        rpr = deepcopy(rpr)
        if fmt == 'plain':
            for tag in ('highlight', 'shd'):
                for el in rpr.findall(q(tag)):
                    rpr.remove(el)
        r.append(rpr)
    t = etree.SubElement(r, q('t'))
    t.text = text
    t.set(f'{{{XML_NS}}}space', 'preserve')
    return r


class Tracker:
    def __init__(self, root, author):
        ids = [int(e.get(q('id'))) for e in root.iter() if e.get(q('id'), '').isdigit()]
        self.next_id = max(ids, default=0) + 1
        self.author = author
        self.date = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    def wrap(self, tag):
        el = etree.Element(q(tag))
        el.set(q('id'), str(self.next_id))
        el.set(q('author'), self.author)
        el.set(q('date'), self.date)
        self.next_id += 1
        return el


def table_cell(paras, caption, row, col):
    """First paragraph of the cell at row, col (from 1) of the table that follows the one
    paragraph starting with caption (for example "Table 5.4.")."""
    caps = [p for p in paras if para_text(p).startswith(caption)]
    if len(caps) != 1:
        raise ValueError(f'caption {caption!r} found {len(caps)} times (must be once)')
    el = caps[0].getnext()
    while el is not None and el.tag == q('p') and not para_text(el).strip():
        el = el.getnext()
    if el is None or el.tag != q('tbl'):
        raise ValueError(f'no table after {caption!r}')
    cells = el.findall(q('tr'))[row - 1].findall(q('tc'))
    return cells[col - 1].find(q('p'))


def find_in(paras, e, key):
    """(paragraph, offset) of e[key]: unique in the document, or, with "in", the
    "occurrence"-th (default 1st) in the one paragraph that contains the "in" text."""
    if 'table' in e:
        p = table_cell(paras, e['table'], e['row'], e['col'])
        i = para_text(p).find(e[key])
        if i == -1:
            raise ValueError(f'{e[key]!r} not in row {e["row"]}, column {e["col"]} of {e["table"]!r}')
        return p, i
    if 'in' not in e:
        return find_unique(paras, e[key])
    p, _ = find_unique(paras, e['in'])
    text, k, i = para_text(p), e.get('occurrence', 1), -1
    for _ in range(k):
        i = text.find(e[key], i + 1)
        if i == -1:
            raise ValueError(f'{e[key]!r} occurs fewer than {k} times in the paragraph '
                             f'holding {e["in"][:60]!r}')
    return p, i


def find_unique(paras, needle):
    hits = []
    for p in paras:
        text = para_text(p)
        i = text.find(needle)
        while i != -1:
            hits.append((p, i))
            i = text.find(needle, i + 1)
    if len(hits) != 1:
        raise ValueError(f'found {len(hits)} times (must be exactly once): {needle[:80]!r}')
    return hits[0]


M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
MATH = re.compile(r'\$([^$]+)\$')


def mq(tag):
    return f'{{{M}}}{tag}'


def math_text(om):
    return ''.join(t.text or '' for t in om.iter(mq('t')))


def convert_math(latex):
    """One Word equation (m:oMath) for the LaTeX of an inline math part."""
    import tempfile
    import pypandoc
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'm.docx'
        pypandoc.convert_text(f'${latex}$', 'docx', format='markdown', outputfile=str(out))
        with zipfile.ZipFile(out) as z:
            root = etree.fromstring(z.read('word/document.xml'))
    oms = list(root.iter(mq('oMath')))
    if len(oms) != 1:
        raise ValueError(f'math {latex!r} did not convert to one equation')
    return deepcopy(oms[0])


def size_math(om, model_om):
    """Give the new equation the run properties (size) of the equation it replaces."""
    rpr = None
    if model_om is not None:
        mr = next(model_om.iter(mq('r')), None)
        rpr = mr.find(q('rPr')) if mr is not None else None
    if rpr is None:
        return
    for mr in om.iter(mq('r')):
        if mr.find(q('rPr')) is None:
            mrpr = mr.find(mq('rPr'))
            if mrpr is not None:
                mrpr.addnext(deepcopy(rpr))
            else:
                mr.insert(0, deepcopy(rpr))


def new_content(model, text, fmt, model_om=None):
    """Runs and equations for text that may hold $...$ math parts."""
    out, pos = [], 0
    for m in MATH.finditer(text):
        if m.start() > pos:
            out.append(new_run(model, text[pos:m.start()], fmt))
        om = convert_math(m.group(1))
        size_math(om, model_om)
        mrpr = model.find(q('rPr')) if model is not None else None
        sizes = [deepcopy(x) for x in (mrpr if mrpr is not None else [])
                 if x.tag in (q('sz'), q('szCs'))]
        if sizes:                     # math in a 10 pt table cell keeps the cell's size
            for mr in om.iter(mq('r')):
                if mr.find(q('rPr')) is None:
                    rpr = etree.Element(q('rPr'))
                    for s in sizes:
                        rpr.append(deepcopy(s))
                    mrpr_m = mr.find(mq('rPr'))
                    if mrpr_m is not None:
                        mrpr_m.addnext(rpr)
                    else:
                        mr.insert(0, rpr)
        out.append(om)
        pos = m.end()
    if pos < len(text):
        out.append(new_run(model, text[pos:], fmt))
    return out


STRUCTURES = ('acc', 'bar', 'box', 'borderBox', 'd', 'eqArr', 'f', 'func', 'groupChr',
              'limLow', 'limUpp', 'm', 'nary', 'phant', 'rad', 'sPre', 'sSub', 'sSubSup', 'sSup')


def mark_math(om, tr, kind):
    """Track a whole equation as inserted or deleted the way Word does: each math run is
    wrapped in w:ins/w:del inside the equation, and each structure (fraction, subscript,
    delimiter, accent ...) carries the mark in its control properties. Marking only the
    equation from outside leaves the empty structures visible after accepting or rejecting."""
    for el in list(om.iter()):
        if not isinstance(el.tag, str):
            continue
        name = etree.QName(el).localname
        if el.tag == mq('r'):
            w = tr.wrap(kind)
            el.addprevious(w)
            w.append(el)
        elif etree.QName(el).namespace == M and name in STRUCTURES:
            pr = el.find(mq(name + 'Pr'))
            if pr is None:
                pr = etree.Element(mq(name + 'Pr'))
                el.insert(0, pr)
            ctrl = pr.find(mq('ctrlPr'))
            if ctrl is None:
                ctrl = etree.SubElement(pr, mq('ctrlPr'))
            rpr = ctrl.find(q('rPr'))
            if rpr is not None:
                ctrl.remove(rpr)
            else:
                rpr = etree.Element(q('rPr'))
            w = tr.wrap(kind)
            w.append(rpr)
            ctrl.append(w)


def place(anchor, items, tr):
    """Put new runs (in w:ins) and new equations (marked inside) after anchor, in order."""
    group = None
    for el in items:
        if el.tag == mq('oMath'):
            mark_math(el, tr, 'ins')
            anchor.addnext(el)
            anchor, group = el, None
        else:
            if group is None:
                group = tr.wrap('ins')
                anchor.addnext(group)
                anchor = group
            group.append(el)


def apply(root, edits, author):
    tr = Tracker(root, author)
    paras = list(root.iter(q('p')))
    for n, e in enumerate(edits, 1):
        fmt = e.get('format', 'keep')
        if 'old' in e:
            p, i = find_in(paras, e, 'old')
            runs = isolate(p, i, i + len(e['old']))
            model = runs[0]
            last = None
            for r in runs:
                d = tr.wrap('del')
                r.addprevious(d)
                d.append(r)
                for t in r.findall(q('t')):
                    t.tag = q('delText')
                last = d
            if e['new']:
                place(last, new_content(model, e['new'], fmt), tr)
        elif 'after' in e:
            p, i = find_in(paras, e, 'after')
            runs = isolate(p, i, i + len(e['after']))
            place(runs[-1], new_content(runs[-1], e['new'], fmt), tr)
        elif 'math' in e:
            scope = root
            if 'in' in e:
                scope, _ = find_unique(paras, e['in'])
            hits = [om for om in scope.iter(mq('oMath'))
                    if (math_text(om) == e['math'] if e.get('exact') else
                        e['math'] in math_text(om))
                    and next(om.iter(q('del')), None) is None]
            want = e.get('count', 1) if e.get('all') else 1
            if len(hits) != want:
                raise ValueError(f'equation found {len(hits)} times (expected {want}): '
                                 f'{e["math"][:80]!r}')
            new = None
            if e['new']:
                new = MATH.fullmatch(e['new'].strip())
                if not new:
                    raise ValueError(f'edit {n}: "new" for "math" must be one $...$ equation')
            for om in hits:
                nom = None
                if new is not None:
                    nom = convert_math(new.group(1))
                    size_math(nom, om)
                runs = list(om.iter(mq('r')))
                own = runs and all(r.getparent().tag == q('ins') and
                                   r.getparent().get(q('author')) == tr.author for r in runs)
                if own:               # this tool's own unaccepted insertion: replace it outright
                    if nom is not None:
                        place(om, [nom], tr)
                    om.getparent().remove(om)
                    continue
                mark_math(om, tr, 'del')
                if nom is not None:
                    place(om, [nom], tr)
        else:
            raise ValueError(f'edit {n}: needs "old", "after" or "math"')
        print(f'  edit {n}: applied')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('edits')
    ap.add_argument('--doc', type=Path, default=DEFAULT_DOC)
    ap.add_argument('--author', default='Thesis corrections')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    edits = json.loads(Path(a.edits).read_text(encoding='utf-8'))
    with zipfile.ZipFile(a.doc) as z:
        items = {i.filename: z.read(i.filename) for i in z.infolist()}
        infos = z.infolist()
    root = etree.fromstring(items['word/document.xml'])
    try:
        apply(root, edits, a.author)
    except ValueError as err:
        sys.exit(f'Nothing written: {err}')
    if a.dry_run:
        print('Dry run: nothing written.')
        return
    shutil.copy2(a.doc, a.doc.with_suffix('.bak.docx'))
    items['word/document.xml'] = etree.tostring(root, xml_declaration=True,
                                                encoding='UTF-8', standalone=True)
    tmp = a.doc.with_suffix('.tmp.docx')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for info in infos:
            if not info.filename.endswith('/'):
                z.writestr(info, items[info.filename])
    tmp.replace(a.doc)
    print(f'Wrote {a.doc} ({len(edits)} tracked edits; backup {a.doc.with_suffix(".bak.docx").name})')


if __name__ == '__main__':
    main()
