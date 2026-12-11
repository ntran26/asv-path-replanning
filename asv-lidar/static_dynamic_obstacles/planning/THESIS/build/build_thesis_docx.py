"""Assemble the thesis Word document from the Markdown chapter drafts.

The drafts in `PhD/0 Thesis/drafts` stay the single source; this script only converts them.
For each chapter it takes the latest draft (highest version number), removes what is not
thesis text, and converts the whole thesis with pandoc into one .docx:

- removed: the draft header (version note, sources), the per-section word counts, the
  "Facts used" and "Open markers" lists, horizontal rules, the "Chapter introduction"
  heading (its text stays, directly under the chapter title) and the closing notes
  ("Notes for the candidate", "Open items in this version");
- kept and highlighted in yellow: [REF NEEDED], [NEW REF], [CHECK], [PENDING] and figure or
  table placeholders, so that nothing unresolved is hidden;
- kept as typed: EndNote temporary citations {Author, Year}. In Word, EndNote's "Update
  Citations and Bibliography" turns them into citations and the reference list;
- equations ($$ ... \\tag{n}$$) become native Word equations.

Chapters with no draft yet, the front matter, the reference list and the appendices are
placeholders. Styles come from `thesis_reference.docx` beside this script, created on the
first run; edit its styles in Word to change the look of every later build.

Usage:  python -I build_thesis_docx.py [--drafts DIR] [--out FILE]
"""
import argparse
import copy
import datetime
import pathlib
import re
import subprocess

import docx
import pypandoc
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = pathlib.Path(__file__).resolve().parent
PHD = HERE.parents[5]                      # .../PhD
DRAFTS = PHD / '0 Thesis' / 'drafts'
REFERENCE = HERE / 'thesis_reference.docx'

# Chapter list of THESIS_PLAN.md section 3: seven chapters since 2026-12-11 (the safety layer is
# Section 5.9, the bridge Section 6.1). Each chapter names the draft stems it is built from; the
# latest version among them is used. The old Chapter 6 drafts (Ch06_runtime-safety-layer) are
# not a stem of any chapter.
CHAPTERS = [
    (1, 'Introduction', ['Ch01_']),
    (2, 'Literature review', ['Ch02_literature-review']),
    (3, 'Vessel, simulation and learning setup', ['Ch03_vessel-simulation-learning']),
    (4, 'Path following and static obstacle avoidance', ['Ch04_path-following-static']),
    (5, 'COLREGs-aware encounters', ['Ch05_colregs-encounters']),
    (6, 'Field validation and simulation-to-field transfer',
     ['Ch06_field-validation', 'Ch07_field-validation', 'Ch07_deployment-bridge']),
    (7, 'Discussion and conclusions', ['Ch07_discussion']),
]
APPENDICES = [
    ('A', 'Vessel model: parameters, identification, fit statistics'),
    ('B', 'Reward specification'),
    ('C', 'Encounter classification thresholds'),
    ('D', 'Learner hyperparameters and curriculum schedule'),
    ('E', 'Evaluation sets: composition, digests, feasibility check'),
    ('F', 'Classical comparators and safety-layer parameters'),
    ('G', 'Full results tables with intervals'),
    ('H', 'Field trial run sheet, log index and data management'),
    ('I', 'Risk assessment and safety procedures'),
    ('J', 'Data and code availability'),
]
FRONT_MATTER = [
    'Declaration of Originality', 'Authority of Access', 'Statement Regarding Published Work',
    'Statement of Co-Authorship', 'Abstract', 'Acknowledgements',
]
MARKER_WORDS = ('REF NEEDED', 'NEW REF', 'CHECK', 'PENDING', 'Figure', 'Table', 'TODO')
M_OPEN, M_CLOSE = '', ''       # sentinels around markers, removed after pandoc
EQ_PAR, EQ_TAB = '', ''        # numbered-equation paragraph and its tab stops
FONT = 'Times New Roman'


# --------------------------------------------------------------------------- drafts
def latest_draft(stems):
    best = None
    for p in (q for s in stems for q in DRAFTS.glob(f'{s}*_v*.md')):
        m = re.search(r'_v(\d+)\.md$', p.name)
        if m:
            key = (int(m.group(1)), p.stat().st_mtime)
            if best is None or key > best[0]:
                best = (key, p)
    return best[1] if best else None


def wrap_markers(text):
    """Put sentinels around [KEYWORD ...] markers, brackets balanced."""
    out, i = [], 0
    while i < len(text):
        if text[i] == '[' and text.startswith(MARKER_WORDS, i + 1):
            depth, j = 0, i
            while j < len(text):
                if text[j] == '[':
                    depth += 1
                elif text[j] == ']':
                    depth -= 1
                    if depth == 0:
                        break
                elif text[j] == '\n' and text[j - 1:j + 1] == '\n\n':
                    break
                j += 1
            if j < len(text) and text[j] == ']':
                out.append(M_OPEN + text[i:j + 1] + M_CLOSE)
                i = j + 1
                continue
        out.append(text[i])
        i += 1
    return ''.join(out)


SKIP_START = re.compile(r'^(\*(Word count|Words)\b|(\*\*|### )(Facts used|Open markers))')
DROP_SECTION = re.compile(r'^(Notes|Open items|Open markers|Changes)\b', re.I)
HELD = re.compile(r'^Held for\b(?:\s+Appendix\s+([A-Z])\b)?', re.I)


def clean(text, held=None):
    """Line filter with an explicit state for dropped closing sections.

    A section "Held for Appendix X ..." is collected into held[X], without its opening
    paragraph (a drafting note); any other "Held for ..." section is dropped."""
    lines = text.replace('\r\n', '\n').split('\n')
    h1, body, started = None, [], False
    drop_section, skip_list = False, False
    target, held_note = body, False
    for ln in lines:
        if h1 is None and ln.startswith('# '):
            h1 = ln[2:].strip()
            continue
        if ln.startswith('## '):
            started, skip_list = True, False
            title = ln[3:].strip()
            drop_section = bool(DROP_SECTION.match(title))
            target, held_note = body, False
            m = HELD.match(title)
            if m:
                if m.group(1) and held is not None:
                    target, held_note = held.setdefault(m.group(1).upper(), []), True
                else:
                    drop_section = True
                continue
            if drop_section or title.lower().startswith('chapter introduction'):
                continue
        if not started or drop_section:
            continue
        if re.match(r'^-{3,}\s*$', ln):
            skip_list = False
            continue
        if SKIP_START.match(ln):
            skip_list = True
            continue
        if skip_list and ln.startswith('### '):
            skip_list = False
        if skip_list and target is not body and ln.strip() and not ln.startswith((' ', '-', '*  ')):
            skip_list = False                 # held sections have no rules: a paragraph ends the list
        if held_note:                         # skip the drafting note opening a held section
            if not ln.strip() and target:
                held_note = False
            elif ln.strip():
                target.append('')             # marks that the note has started
            continue
        if not skip_list:
            target.append(ln)
    return h1, '\n'.join(body).strip() + '\n'


TAGGED = re.compile(r'\$\$(.*?)\\tag\{([^}]*)\}\s*\$\$', re.S)


def number_equations(body):
    r"""pandoc drops \tag{}: typeset a numbered equation as a paragraph with the equation
    at a centre tab stop and its number at the right margin."""
    def sub(m):
        eq = ' '.join(m.group(1).split())
        return (f'\n\n{EQ_PAR}{EQ_TAB}$\\displaystyle {eq}${EQ_TAB}'
                f'({m.group(2)})\n\n')
    return TAGGED.sub(sub, body)


def chapter_title(h1, n, fallback):
    m = re.match(r'Chapter\s+\d+\.?\s*(.*?)\s*(\(draft[^)]*\))?\s*$', h1 or '', re.I)
    return f'Chapter {n}. {m.group(1) if m and m.group(1) else fallback}'


# --------------------------------------------------------------------------- markdown
def field_par(instr, placeholder):
    return ('```{=openxml}\n<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:t>{placeholder}</w:t></w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>\n```\n')


def styled(style, text):
    return f'::: {{custom-style="{style}"}}\n{text}\n:::\n'


def mark(text):
    return M_OPEN + text + M_CLOSE


def assemble(drafts_used):
    today = datetime.date.today().strftime('%d %B %Y').lstrip('0')
    held = {}
    md = [
        styled('Title', mark('[Thesis title: decision T1 open]')),
        styled('Subtitle', mark('[Candidate name, degrees]')),
        styled('Subtitle', 'Submitted in fulfilment of the requirements for the degree of '
                           'Doctor of Philosophy'),
        styled('Subtitle', 'Australian Maritime College, University of Tasmania'),
        styled('Subtitle', mark(f'[Working draft assembled {today}; submission 14 May 2027]')),
    ]
    for t in FRONT_MATTER:
        md.append(styled('Front Heading', t))
        md.append(mark('[To be written]') + '\n')
    md.append(styled('Front Heading', 'Contents'))
    md.append(field_par('TOC \\o "1-3" \\h \\z \\u',
                        'Right-click and choose Update Field to build the contents.'))
    for t, seq in (('List of Figures', 'Figure'), ('List of Tables', 'Table')):
        md.append(styled('Front Heading', t))
        md.append(mark(f'[Built once the {seq.lower()} captions are Word captions]') + '\n')
    for t in ('Nomenclature', 'Abbreviations'):
        md.append(styled('Front Heading', t))
        md.append(mark('[To be compiled from the chapters]') + '\n')

    for n, fallback, stems in CHAPTERS:
        path = latest_draft(stems)
        if path is None:
            md.append(f'# Chapter {n}. {fallback}\n')
            md.append(mark('[Not yet drafted]') + '\n')
            drafts_used.append((n, None))
            continue
        h1, body = clean(path.read_text(encoding='utf-8'), held)
        md.append(f'# {chapter_title(h1, n, fallback)}\n')
        md.append(number_equations(body))
        drafts_used.append((n, path.name))

    md.append('# References\n')
    md.append(mark('[EndNote: Update Citations and Bibliography builds this list from the '
                   '{Author, Year} citations]') + '\n')
    for letter, title in APPENDICES:
        md.append(f'# Appendix {letter}. {title}\n')
        if held.get(letter):
            md.append(mark('[Not yet drafted; material held from the chapters follows]') + '\n')
            md.append(number_equations('\n'.join(held[letter]).strip() + '\n'))
        else:
            md.append(mark('[Not yet drafted]') + '\n')
    return wrap_markers('\n'.join(md))


# --------------------------------------------------------------------------- reference doc
def set_font(style, name, size=None, bold=None, italic=None, color=RGBColor(0, 0, 0)):
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.insert(0, fonts)
    for a in list(fonts.attrib):
        if a.endswith('Theme'):
            del fonts.attrib[a]
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        fonts.set(qn(a), name)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color


def make_reference(path):
    exe = pypandoc.get_pandoc_path()
    data = subprocess.run([exe, '--print-default-data-file', 'reference.docx'],
                          check=True, capture_output=True).stdout
    path.write_bytes(data)
    d = docx.Document(str(path))
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
        setattr(sec, side, Cm(2.5))
    # Centred page number in the footer.
    fp = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, extra in (('w:fldChar', 'begin'), ('w:instrText', ' PAGE '), ('w:fldChar', 'end')):
        el = OxmlElement(tag)
        if tag == 'w:fldChar':
            el.set(qn('w:fldCharType'), extra)
        else:
            el.set(qn('xml:space'), 'preserve')
            el.text = extra
        run._r.append(el)

    st = d.styles
    for name in ('Normal', 'Body Text', 'First Paragraph', 'Compact', 'Block Text'):
        if name in [s.name for s in st]:
            s = st[name]
            set_font(s, FONT, 12)
            pf = s.paragraph_format
            pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
            pf.space_before, pf.space_after = Pt(0), Pt(8 if name != 'Compact' else 2)
            if name in ('Body Text', 'First Paragraph'):
                pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for lvl, size in ((1, 18), (2, 14), (3, 12), (4, 12)):
        s = st[f'Heading {lvl}']
        set_font(s, FONT, size, bold=True, italic=(lvl == 4))
        pf = s.paragraph_format
        pf.space_before, pf.space_after = Pt(24 if lvl == 1 else 18), Pt(12 if lvl == 1 else 6)
        pf.keep_with_next = True
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.page_break_before = (lvl == 1)
    fh = st.add_style('Front Heading', WD_STYLE_TYPE.PARAGRAPH)
    fh.base_style = st['Normal']
    set_font(fh, FONT, 18, bold=True)
    fh.paragraph_format.page_break_before = True
    fh.paragraph_format.space_after = Pt(12)
    fh.paragraph_format.keep_with_next = True
    for name, size in (('Title', 22), ('Subtitle', 14)):
        s = st[name]
        set_font(s, FONT, size, bold=(name == 'Title'), italic=False)
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        s.paragraph_format.space_after = Pt(18)
        s.paragraph_format.space_before = Pt(12)
    st['Title'].paragraph_format.space_before = Pt(120)
    for name in ('Source Code', 'Verbatim Char'):
        if name in [s.name for s in st]:
            set_font(st[name], 'Consolas', 8, color=None)
    if 'Source Code' in [s.name for s in st]:
        st['Source Code'].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    # Thin borders on the pandoc table style.
    tbl = st['Table'].element
    tblpr = tbl.find(qn('w:tblPr'))
    if tblpr is None:
        tblpr = OxmlElement('w:tblPr')
        tbl.append(tblpr)
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        b = OxmlElement(f'w:{edge}')
        b.set(qn('w:val'), 'single')
        b.set(qn('w:sz'), '4')
        b.set(qn('w:space'), '0')
        b.set(qn('w:color'), '808080')
        borders.append(b)
    old = tblpr.find(qn('w:tblBorders'))
    if old is not None:
        tblpr.remove(old)
    tblpr.append(borders)
    d.save(str(path))


# --------------------------------------------------------------------------- post-processing
def highlight_markers(document):
    body = document.element.body
    for p in body.iter(qn('w:p')):
        inside = False
        for r in list(p.iter(qn('w:r'))):
            t = r.find(qn('w:t'))
            text = t.text if t is not None and t.text else ''
            if M_OPEN not in text and M_CLOSE not in text:
                if inside and text:
                    _highlight(r)
                continue
            parent, idx = r.getparent(), r.getparent().index(r)
            pieces = re.split(f'([{M_OPEN}{M_CLOSE}])', text)
            new_runs = []
            for piece in pieces:
                if piece == M_OPEN:
                    inside = True
                elif piece == M_CLOSE:
                    inside = False
                elif piece:
                    nr = copy.deepcopy(r)
                    nt = nr.find(qn('w:t'))
                    nt.text = piece
                    nt.set(qn('xml:space'), 'preserve')
                    if inside:
                        _highlight(nr)
                    new_runs.append(nr)
            parent.remove(r)
            for k, nr in enumerate(new_runs):
                parent.insert(idx + k, nr)


def _highlight(r):
    rpr = r.find(qn('w:rPr'))
    if rpr is None:
        rpr = OxmlElement('w:rPr')
        r.insert(0, rpr)
    if rpr.find(qn('w:highlight')) is None:
        h = OxmlElement('w:highlight')
        h.set(qn('w:val'), 'yellow')
        rpr.append(h)


def equation_paragraphs(document, width=Cm(16.0)):
    for p in document.paragraphs:
        if EQ_PAR not in p.text:
            continue
        for r in list(p._p.iter(qn('w:r'))):
            t = r.find(qn('w:t'))
            if t is None or not t.text or (EQ_PAR not in t.text and EQ_TAB not in t.text):
                continue
            text = t.text.replace(EQ_PAR, '')
            parent, idx = r.getparent(), r.getparent().index(r)
            new = []
            for piece in re.split(f'({EQ_TAB})', text):
                if not piece:
                    continue
                nr = copy.deepcopy(r)
                for el in nr.findall(qn('w:t')):
                    nr.remove(el)
                if piece == EQ_TAB:
                    nr.append(OxmlElement('w:tab'))
                else:
                    nt = OxmlElement('w:t')
                    nt.text = piece
                    nt.set(qn('xml:space'), 'preserve')
                    nr.append(nt)
                new.append(nr)
            parent.remove(r)
            for k, nr in enumerate(new):
                parent.insert(idx + k, nr)
        pf = p.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.first_line_indent = Cm(0)
        pf.space_before, pf.space_after = Pt(6), Pt(6)
        pf.keep_together = True
        pf.tab_stops.add_tab_stop(int(width / 2), docx.enum.text.WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(int(width), docx.enum.text.WD_TAB_ALIGNMENT.RIGHT)


def compact_tables(document):
    for table in document.tables:
        # Full text width, columns fitted to their content.
        tblpr = table._tbl.tblPr
        for tag, attrs in (('w:tblW', {'w:w': '5000', 'w:type': 'pct'}),
                           ('w:tblLayout', {'w:type': 'autofit'})):
            el = tblpr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                tblpr.append(el)
            for k, v in attrs.items():
                el.set(qn(k), v)
        for tcw in table._tbl.iter(qn('w:tcW')):
            tcw.set(qn('w:type'), 'auto')
            tcw.set(qn('w:w'), '0')
        for k, row in enumerate(table.rows):
            if k == 0:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for r in p.runs:
                            r.font.bold = True
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    pf = p.paragraph_format
                    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
                    pf.space_before, pf.space_after = Pt(1), Pt(1)
                    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    for r in p.runs:
                        r.font.size = Pt(10)


def number_pages(document):
    """Roman page numbers for the front matter, Arabic from Chapter 1."""
    body_sect = document.element.body.find(qn('w:sectPr'))
    first = None
    for p in document.paragraphs:
        if p.style.name == 'Heading 1' and p.text.startswith('Chapter 1.'):
            first = p
            break
    if first is None:
        return
    front = copy.deepcopy(body_sect)
    for el in front.findall(qn('w:pgNumType')):
        front.remove(el)
    pg = OxmlElement('w:pgNumType')
    pg.set(qn('w:fmt'), 'lowerRoman')
    pg.set(qn('w:start'), '1')
    front.append(pg)
    brk = OxmlElement('w:p')
    ppr = OxmlElement('w:pPr')
    ppr.append(front)
    brk.append(ppr)
    first._p.addprevious(brk)
    first.paragraph_format.page_break_before = False
    for el in body_sect.findall(qn('w:pgNumType')):
        body_sect.remove(el)
    pg2 = OxmlElement('w:pgNumType')
    pg2.set(qn('w:fmt'), 'decimal')
    pg2.set(qn('w:start'), '1')
    body_sect.append(pg2)


# --------------------------------------------------------------------------- main
def main():
    global DRAFTS
    ap = argparse.ArgumentParser()
    ap.add_argument('--drafts', type=pathlib.Path, default=DRAFTS)
    ap.add_argument('--out', type=pathlib.Path,
                    default=PHD / '0 Thesis' /
                    f'Thesis_draft_{datetime.date.today().isoformat()}.docx')
    ap.add_argument('--markdown', type=pathlib.Path, help='also write the assembled Markdown')
    args = ap.parse_args()
    DRAFTS = args.drafts
    if not REFERENCE.exists():
        make_reference(REFERENCE)
    used = []
    md = assemble(used)
    if args.markdown:
        args.markdown.write_text(md, encoding='utf-8')
    fmt = ('markdown-raw_html-bracketed_spans-citations-subscript-superscript-smart'
           '-yaml_metadata_block-implicit_figures-link_attributes')
    pypandoc.convert_text(md, 'docx', format=fmt, outputfile=str(args.out),
                          extra_args=['--reference-doc', str(REFERENCE), '--wrap=none'])
    d = docx.Document(str(args.out))
    highlight_markers(d)
    equation_paragraphs(d)
    for p in d.paragraphs:                     # captions stay with their table or algorithm
        if re.match(r'(Table|Algorithm) \d+\.\d+\.', p.text):
            p.paragraph_format.keep_with_next = True
    compact_tables(d)
    number_pages(d)
    d.save(str(args.out))
    print(f'Wrote {args.out}')
    for n, name in used:
        print(f'  Chapter {n}: {name or "placeholder"}')


if __name__ == '__main__':
    main()
