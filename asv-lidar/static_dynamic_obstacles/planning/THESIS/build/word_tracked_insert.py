"""Insert Markdown sections into the thesis master Word file as tracked changes.

Companion to `word_tracked_edit.py`, which changes text inside existing paragraphs. This
script adds whole blocks (paragraphs, tables, equations) under a heading of the master that
holds a placeholder paragraph, such as "[To be compiled from the chapters]".

Usage (from this folder):
    python word_tracked_insert.py SOURCE.md [--only HEADING ...] [--doc PATH] [--author NAME]
                                  [--dry-run] [--replace-own]

SOURCE.md is split at its level-1 headings ("# Nomenclature"). Text before the first one is
a note for the reader of the file and is not inserted. For each section, the master must hold
exactly one heading paragraph with the same text, followed by a placeholder paragraph whose
text starts with "[". The placeholder is deleted and the section's content is inserted in its
place, both as tracked changes (author "Thesis corrections"), so rejecting the change in Word
restores the placeholder.

The content is converted with pandoc and the styles of `thesis_reference.docx`, so inline
math ($...$) becomes Word equations, as in the chapters. Tables are set like the chapters'
tables (10 pt, single spacing). An HTML comment directly before a table sets its layout:
    <!-- table: borderless; widths 22,58,20 -->
"borderless" drops the rules and the bold header formatting; a header row of empty cells
("| | |") is removed in any case. "widths" gives the column widths as percentages of the text
width. A cell holding only an equation is set left-aligned (Word would centre it).

With --replace-own, a section inserted earlier by this tool and not yet accepted is first
withdrawn (its blocks removed and the placeholder restored, as rejecting it in Word would) and
then inserted again from the source. It refuses if anyone else's revision lies in that stretch.

If any section fails, nothing is written. Before writing, the master is copied to
`<name>.bak.docx` beside it.
"""
import argparse
import re
import sys
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

import pypandoc
from lxml import etree

from build_thesis_docx import M_CLOSE, M_OPEN, wrap_markers
from word_tracked_edit import DEFAULT_DOC, Tracker, para_text, q, W

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'thesis_reference.docx'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
TABLE_NOTE = re.compile(r'<!--\s*table:\s*(.*?)-->', re.S)
INLINE = (q('r'), f'{{{M}}}oMath', f'{{{M}}}oMathPara', q('hyperlink'))


def mq(tag):
    return f'{{{M}}}{tag}'


def split_sections(text):
    """{heading: body} for the level-1 sections of the source, in order."""
    parts = re.split(r'^# (.+?)\s*$', text, flags=re.M)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def table_notes(md):
    """Layout notes of the tables, in order; None for a table without a note."""
    notes, pending, in_table = [], None, False
    for line in md.splitlines():
        m = TABLE_NOTE.search(line)
        if m:
            pending = m.group(1)
            continue
        is_row = bool(re.match(r'^\s*\|', line))
        if is_row and not in_table:
            notes.append(pending)
            pending = None
        in_table = is_row
    return notes


def convert(md):
    """Body elements of the pandoc conversion of md (no section properties)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'part.docx'
        pypandoc.convert_text(md, 'docx', format='markdown', outputfile=str(out),
                              extra_args=['--reference-doc', str(REFERENCE), '--wrap=none'])
        with zipfile.ZipFile(out) as z:
            root = etree.fromstring(z.read('word/document.xml'))
            if any(n.startswith('word/media/') for n in z.namelist()):
                raise ValueError('images are not supported by this script')
    body = root.find(q('body'))
    return [deepcopy(el) for el in body if el.tag != q('sectPr')]


def text_width(root):
    sect = root.find(q('body')).find(q('sectPr'))
    pgsz, pgmar = sect.find(q('pgSz')), sect.find(q('pgMar'))
    return int(pgsz.get(q('w'))) - int(pgmar.get(q('left'))) - int(pgmar.get(q('right')))


def sub(parent, tag, **attrs):
    el = etree.SubElement(parent, q(tag))
    for k, v in attrs.items():
        el.set(q(k), v)
    return el


def run_size(r, half_points):
    """Set the size of a text run (w:r) or math run (m:r)."""
    if r.tag == q('r'):
        rpr = r.find(q('rPr'))
        if rpr is None:
            rpr = etree.Element(q('rPr'))
            r.insert(0, rpr)
    else:
        rpr = r.find(q('rPr'))
        if rpr is None:
            rpr = etree.Element(q('rPr'))
            mrpr = r.find(mq('rPr'))
            if mrpr is not None:
                mrpr.addnext(rpr)
            else:
                r.insert(0, rpr)
    # Keep the schema order of w:rPr: sz and szCs come before these.
    later = {q(t) for t in ('highlight', 'u', 'effect', 'bdr', 'shd', 'fitText', 'vertAlign',
                            'rtl', 'cs', 'em', 'lang', 'eastAsianLayout', 'specVanish', 'oMath')}
    for tag in ('sz', 'szCs'):
        el = rpr.find(q(tag))
        if el is None:
            el = etree.Element(q(tag))
            nxt = next((c for c in rpr if c.tag in later), None)
            if nxt is not None:
                nxt.addprevious(el)
            else:
                rpr.append(el)
        el.set(q('val'), str(half_points))
    if rpr.find(q('szCs')) is not None and rpr.find(q('sz')).getnext() is not rpr.find(q('szCs')):
        rpr.find(q('sz')).addnext(rpr.find(q('szCs')))


def format_table(tbl, note, width):
    opts = (note or '').lower()
    borderless = 'borderless' in opts
    m = re.search(r'widths\s+([\d,\s]+)', opts)
    rows = tbl.findall(q('tr'))
    first = rows[0]
    if (not ''.join(t.text or '' for t in first.iter(q('t'))).strip()
            and next(first.iter(mq('oMath')), None) is None):
        tbl.remove(first)
        rows = rows[1:]
    elif borderless:
        trpr = first.find(q('trPr'))
        if trpr is not None:
            for el in trpr.findall(q('tblHeader')):
                trpr.remove(el)
    tblpr = tbl.find(q('tblPr'))
    for tag in ('tblW', 'tblLayout', 'tblBorders', 'tblLook'):
        for el in tblpr.findall(q(tag)):
            tblpr.remove(el)
    ncol = len(tbl.find(q('tblGrid')).findall(q('gridCol')))
    if m:
        pct = [float(x) for x in m.group(1).replace(' ', '').split(',') if x]
        if len(pct) != ncol:
            raise ValueError(f'table note gives {len(pct)} widths for {ncol} columns')
        cols = [round(width * p / sum(pct)) for p in pct]
        sub(tblpr, 'tblW', w=str(width), type='dxa')
        sub(tblpr, 'tblLayout', type='fixed')
        grid = tbl.find(q('tblGrid'))
        for gc, w in zip(grid.findall(q('gridCol')), cols):
            gc.set(q('w'), str(w))
    else:
        cols = None
        sub(tblpr, 'tblW', w='5000', type='pct')
        sub(tblpr, 'tblLayout', type='autofit')
    if borderless:
        b = sub(tblpr, 'tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            sub(b, side, val='nil')
    sub(tblpr, 'tblLook', firstRow='0' if borderless else '1', lastRow='0', firstColumn='0',
        lastColumn='0', noHBand='0', noVBand='0', val='0000' if borderless else '0020')
    for k, tr in enumerate(rows):
        if borderless:
            trpr = tr.find(q('trPr'))
            if trpr is not None:
                for el in trpr.findall(q('tblHeader')):
                    trpr.remove(el)
        for j, tc in enumerate(tr.findall(q('tc'))):
            tcpr = tc.find(q('tcPr'))
            if tcpr is None:
                tcpr = etree.Element(q('tcPr'))
                tc.insert(0, tcpr)
            for el in tcpr.findall(q('tcW')):
                tcpr.remove(el)
            tcw = etree.Element(q('tcW'))
            tcw.set(q('w'), str(cols[j]) if cols else '0')
            tcw.set(q('type'), 'dxa' if cols else 'auto')
            tcpr.insert(0, tcw)
            for p in tc.findall(q('p')):
                ppr = p.find(q('pPr'))
                if ppr is None:
                    ppr = etree.Element(q('pPr'))
                    p.insert(0, ppr)
                for tag in ('spacing', 'jc'):
                    for el in ppr.findall(q(tag)):
                        ppr.remove(el)
                ps = ppr.find(q('pStyle'))
                anchor = ps if ps is not None else None
                sp = etree.Element(q('spacing'))
                for a, v in (('line', '240'), ('lineRule', 'auto'), ('before', '20'),
                             ('after', '20')):
                    sp.set(q(a), v)
                jc = etree.Element(q('jc'))
                jc.set(q('val'), 'left')
                if anchor is not None:
                    anchor.addnext(sp)
                    sp.addnext(jc)
                else:
                    ppr.insert(0, sp)
                    sp.addnext(jc)
                # Word sets a paragraph holding only an equation as display math, centred:
                # make it a left-aligned equation paragraph instead.
                content = [c for c in p if c.tag != q('pPr')]
                if content and all(c.tag == mq('oMath') for c in content):
                    para = etree.Element(mq('oMathPara'))
                    jcm = etree.SubElement(etree.SubElement(para, mq('oMathParaPr')), mq('jc'))
                    jcm.set(mq('val'), 'left')
                    content[0].addprevious(para)
                    for c in content:
                        para.append(c)
                for r in list(p.iter(q('r'))) + list(p.iter(mq('r'))):
                    run_size(r, 20)
                    if not borderless and k == 0 and r.tag == q('r'):
                        rpr = r.find(q('rPr'))
                        if rpr.find(q('b')) is None:
                            first = [c for c in rpr if c.tag in (q('rStyle'), q('rFonts'))]
                            if first:
                                first[-1].addnext(etree.Element(q('b')))
                            else:
                                rpr.insert(0, etree.Element(q('b')))


AFTER_HIGHLIGHT = {q(x) for x in ('u', 'effect', 'bdr', 'shd', 'fitText', 'vertAlign', 'rtl',
                                  'cs', 'em', 'lang', 'eastAsianLayout', 'specVanish', 'oMath')}


def _highlight(r):
    rpr = r.find(q('rPr'))
    if rpr is None:
        rpr = etree.Element(q('rPr'))
        r.insert(0, rpr)
    if rpr.find(q('highlight')) is None:
        h = etree.Element(q('highlight'))
        h.set(q('val'), 'yellow')
        nxt = next((c for c in rpr if c.tag in AFTER_HIGHLIGHT), None)
        if nxt is not None:
            nxt.addprevious(h)
        else:
            rpr.append(h)


def highlight_markers(elements):
    """Yellow highlight on [CHECK ...], [Figure ...] and similar markers, as in the rest of
    the master. The markers were wrapped in sentinels by build_thesis_docx.wrap_markers
    before conversion; a marker may span several runs (code, italics) of one paragraph."""
    for el in elements:
        paras = [el] if el.tag == q('p') else list(el.iter(q('p')))
        for p in paras:
            inside = False
            for r in list(p.iter(q('r'))):
                t = r.find(q('t'))
                text = t.text if t is not None and t.text else ''
                if M_OPEN not in text and M_CLOSE not in text:
                    if inside and text:
                        _highlight(r)
                    continue
                anchor = r
                for piece in re.split(f'([{M_OPEN}{M_CLOSE}])', text):
                    if piece == M_OPEN:
                        inside = True
                    elif piece == M_CLOSE:
                        inside = False
                    elif piece:
                        nr = deepcopy(r)
                        nt = nr.find(q('t'))
                        nt.text = piece
                        nt.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
                        if inside:
                            _highlight(nr)
                        anchor.addnext(nr)
                        anchor = nr
                r.getparent().remove(r)


def mark_inserted(elements, tr):
    """Mark every paragraph, run, equation and table row in elements as a tracked insertion."""
    for el in elements:
        for row in el.iter(q('tr')):
            trpr = row.find(q('trPr'))
            if trpr is None:
                trpr = etree.Element(q('trPr'))
                tcpr_or_first = row.find(q('tblPrEx'))
                if tcpr_or_first is not None:
                    tcpr_or_first.addnext(trpr)
                else:
                    row.insert(0, trpr)
            trpr.append(tr.wrap('ins'))
        paras = [el] if el.tag == q('p') else list(el.iter(q('p')))
        for p in paras:
            ppr = p.find(q('pPr'))
            if ppr is None:
                ppr = etree.Element(q('pPr'))
                p.insert(0, ppr)
            rpr = ppr.find(q('rPr'))
            if rpr is None:
                rpr = etree.Element(q('rPr'))
                ppr.append(rpr)
            rpr.insert(0, tr.wrap('ins'))
            group = None
            for ch in list(p):
                if ch.tag in INLINE:
                    if group is None:
                        group = tr.wrap('ins')
                        ch.addprevious(group)
                    group.append(ch)
                elif ch.tag != q('pPr'):
                    group = None


def delete_paragraph(p, tr):
    """Tracked deletion of a whole paragraph: its runs and its paragraph mark."""
    for r in [ch for ch in p if ch.tag == q('r')]:
        d = tr.wrap('del')
        r.addprevious(d)
        d.append(r)
        for t in r.findall(q('t')):
            t.tag = q('delText')
    ppr = p.find(q('pPr'))
    if ppr is None:
        ppr = etree.Element(q('pPr'))
        p.insert(0, ppr)
    rpr = ppr.find(q('rPr'))
    if rpr is None:
        rpr = etree.Element(q('rPr'))
        ppr.append(rpr)
    rpr.insert(0, tr.wrap('del'))


def _mark(el, kind):
    """The w:ins/w:del mark of a paragraph (in pPr/rPr) or of every row of a table."""
    if el.tag == q('p'):
        rpr = el.find(f"{q('pPr')}/{q('rPr')}")
        return [] if rpr is None else rpr.findall(q(kind))
    if el.tag == q('tbl'):
        rows = el.findall(q('tr'))
        marks = [row.find(f"{q('trPr')}/{q(kind)}") for row in rows]
        return marks if rows and all(m is not None for m in marks) else []
    return []


def withdraw(heading_p, author):
    """Undo an earlier, still unaccepted insertion of this tool under a heading: remove the
    inserted blocks and restore the deleted placeholder, as rejecting them in Word would.
    Refuses unless every revision in that stretch is this author's."""
    place = heading_p.getnext()
    if place is None or place.tag != q('p') or not _mark(place, 'del'):
        return False
    blocks = []
    el = place.getnext()
    while el is not None and _mark(el, 'ins'):
        blocks.append(el)
        el = el.getnext()
    if not blocks:
        return False
    for b in [place] + blocks:
        for tag in ('ins', 'del', 'moveFrom', 'moveTo', 'rPrChange', 'pPrChange'):
            for rev in b.iter(q(tag)):
                if rev.get(q('author')) != author:
                    raise ValueError(f'the insertion under {para_text(heading_p)!r} holds a '
                                     f'revision by {rev.get(q("author"))!r}; not withdrawn')
    for b in blocks:
        b.getparent().remove(b)
    for d in list(place.iter(q('del'))):
        parent = d.getparent()
        if parent.tag == q('rPr'):
            parent.remove(d)
            continue
        for ch in list(d):
            for t in ch.iter(q('delText')):
                t.tag = q('t')
            d.addprevious(ch)
        parent.remove(d)
    return True


def apply(root, sections, author, replace_own=False):
    tr = Tracker(root, author)
    body = root.find(q('body'))
    width = text_width(root)
    top = [el for el in body if el.tag == q('p')]
    for heading, md in sections.items():
        hits = [p for p in top if para_text(p).strip() == heading]
        if len(hits) != 1:
            raise ValueError(f'heading {heading!r} found {len(hits)} times (must be once)')
        if replace_own and withdraw(hits[0], author):
            print(f'  {heading}: earlier unaccepted insertion withdrawn')
        place = hits[0].getnext()
        if place is None or place.tag != q('p') or not para_text(place).strip().startswith('['):
            raise ValueError(f'no placeholder paragraph after {heading!r}')
        old = para_text(place).strip()
        new = convert(wrap_markers(TABLE_NOTE.sub('', md)))
        notes = table_notes(md)
        tables = [el for el in new if el.tag == q('tbl')]
        if len(notes) != len(tables):
            notes = (notes + [None] * len(tables))[:len(tables)]
        for tbl, note in zip(tables, notes):
            format_table(tbl, note, width)
        highlight_markers(new)
        mark_inserted(new, tr)
        delete_paragraph(place, tr)
        anchor = place
        for el in new:
            anchor.addnext(el)
            anchor = el
        rows = sum(len(t.findall(q('tr'))) for t in tables)
        print(f'  {heading}: placeholder {old!r} replaced by {len(new)} blocks '
              f'({len(tables)} tables, {rows} rows)')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('source', type=Path)
    ap.add_argument('--only', nargs='+', help='insert only these sections')
    ap.add_argument('--doc', type=Path, default=DEFAULT_DOC)
    ap.add_argument('--author', default='Thesis corrections')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--replace-own', action='store_true',
                    help='first withdraw an earlier, unaccepted insertion of this tool under the heading')
    a = ap.parse_args()
    sections = split_sections(a.source.read_text(encoding='utf-8'))
    if a.only:
        sections = {k: v for k, v in sections.items() if k in a.only}
    if not sections:
        sys.exit('Nothing to insert: no matching level-1 sections in the source.')
    with zipfile.ZipFile(a.doc) as z:
        items = {i.filename: z.read(i.filename) for i in z.infolist()}
        infos = z.infolist()
    root = etree.fromstring(items['word/document.xml'])
    try:
        apply(root, sections, a.author, a.replace_own)
    except ValueError as err:
        sys.exit(f'Nothing written: {err}')
    if a.dry_run:
        print('Dry run: nothing written.')
        return
    import shutil
    shutil.copy2(a.doc, a.doc.with_suffix('.bak.docx'))
    items['word/document.xml'] = etree.tostring(root, xml_declaration=True,
                                                encoding='UTF-8', standalone=True)
    tmp = a.doc.with_suffix('.tmp.docx')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for info in infos:
            if not info.filename.endswith('/'):
                z.writestr(info, items[info.filename])
    tmp.replace(a.doc)
    print(f'Wrote {a.doc} ({len(sections)} sections; backup {a.doc.with_suffix(".bak.docx").name})')


if __name__ == '__main__':
    main()
