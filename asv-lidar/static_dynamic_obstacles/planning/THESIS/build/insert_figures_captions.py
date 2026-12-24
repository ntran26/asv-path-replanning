"""One-off for AW19-AW20 (2026-12-24): figures, Word captions and the two lists of the thesis master.

Works on a copy given as the argument. Tracked: the pictures, the figure captions, the deletion of the
placeholders and the sentence break inside a caption. Not tracked: the number of a table caption becomes
a SEQ field showing the same number. The first sentence of a caption goes into the lists; the rest follows
in the same line after a style separator.
"""
import datetime, json, re, sys, zipfile
from copy import deepcopy
from pathlib import Path
from lxml import etree
from PIL import Image

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
SP = '{http://www.w3.org/XML/1998/namespace}space'
doc, mode = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else 'build')
PHD = Path(r'C:\Users\hntran\OneDrive - University of Tasmania\Documents\PhD')
F24, F23 = PHD / '0 Thesis/drafts/figures_2026-12-24', PHD / '0 Thesis/drafts/figures_2026-12-23'
RES = PHD / 'asv-path-replanning/asv-lidar/static_dynamic_obstacles/results'
P3 = '[REF NEEDED: Paper 3]'
# key in the placeholder, chapter, file, width in inches, first sentence, rest
FIGS = [
 ('The two-level architecture. A survey', 1, None, 0, 'The two-level architecture.', 'The coverage planner lays out the legs of the survey; the learned policy follows one leg at a time and deals with the obstacles and the target vessel on it.'),
 ('the Bluefin vessel in the basin', 3, None, 0, 'The Bluefin in the basin, with the bow-mounted LiDAR marked.', ''),
 ('predicted full-rudder turning circles', 3, F24 / 'Fig3-2_turning_circles.png', 4.9, 'Full-rudder turning circles of the model and of the vessel.', "The model at (a) 6 RPM and (b) 12 RPM, against circles with the radii of the two turns logged on the vessel under radio control, drawn from the point where the rudder is put over. The model's circles do not fit the width of the basin."),
 ('workspace geometries drawn to scale', 3, F24 / 'Fig3-3_workspaces.png', 5.6, 'Workspaces of the simulator, drawn to scale.', '(a) Basin mode with a slanted leg; (b) channel mode, with the leg to starboard of the centreline; (c) reference layout L1 with a target crossing from starboard. The vessels are shown at their start positions.'),
 ('the network shared by the four learners', 3, None, 0, 'The network shared by the four learners.', ''),
 ('the path-relative frame', 4, None, 0, 'The path-relative frame.', ''),
 ('one scan around the own vessel', 4, F23 / 'Fig4-2_scan_gate_sectors_medium_2.png', 6.2, 'One scan in a coupled layout, from the returns to the pooled sectors.', 'The map gate removes the returns from the facility walls and keeps those from the panels and the target. Each of the 27 sectors over ±135° is shaded by closeness; the aft 90° is left to the tracker. The two far panels lie in wide sectors whose feasible range runs past them.'),
 ('the reward at the deployed weights', 4, F24 / 'Fig4-3_reward_design.png', 6.3, 'The reward at the deployed weights.', '(a) Weighted safety terms against distance, measured from the hull for the boundary and the static obstacle and between centres for the ship domain. (b) Sum of path following, progress and the time penalty at cruise speed, against the cross-track error divided by the half-width, for three course errors. Adapted from ' + P3 + ', Figure 3.'),
 ("a no-target episode of the coupled part: the deployed", 4, F23 / 'Fig4-4_no_target_FS-NT-010_clearances.png', 2.8, 'The deployed policy in a no-target episode of the coupled part.', 'The own vessel is drawn every 5 s. The smallest clearances to a panel and to a side of the navigable polygon are marked, measured from the hull with the collision margin added.'),
 ('success and RMS cross-track error by panel count', 4, F24 / 'Fig4-5_static_eval_by_panels.png', 6.2, 'Static evaluation by number of panels.', 'Success rate with Wilson 95 % intervals, and interquartile mean (IQM) of the RMS cross-track error with bootstrap 95 % intervals, over 100 episodes per point; safety layer off.'),
 ('the engagement state machine', 5, None, 0, 'The engagement state machine.', ''),
 ('success by encounter type on the test set', 5, RES / 'baseline_v3/figures_draft/fig_a_success_by_encounter.png', 6.3, 'Success by encounter type on the test set.', 'For the learners, the mean of three seeds with the individual seeds and their range; the comparators are hatched. Safety layer off. Adapted from ' + P3 + ', Figure 5.'),
 ('trajectories of the deployed policy in six', 5, F24 / 'Fig5-3_snapshots/Fig5-3_encounter_snapshots.png', 4.2, 'The deployed policy in six test episodes, one for each type of encounter.', 'Hulls are drawn every 5 s, and equal numbers mark the same instant; the closest point of approach (CPA) is marked. The targets do not give way, and the target in (d) changes speed once. Adapted from ' + P3 + ', Figure 6.'),
 ('learning curves of the four learners', 5, RES / 'baseline_v3/figures_draft/fig_b_learning_curves.png', 6.2, 'Learning curves of the four learners on the validation set.', 'Mean of three seeds, with the individual seeds and their range; the vertical lines mark the stages of the curriculum.'),
 ('the runtime safety layer between the policy', 5, None, 0, 'The runtime safety layer between the policy and the actuators.', ''),
 ('intervention timeline of one test episode', 5, F23 / 'Fig5-6_safety_layer_timeline_BAS-HO-NC-041.png', 5.6, 'The runtime safety layer at work in one test episode.', 'A head-on encounter in the basin that ends in a collision with the layer off and at the goal with it on. From the top: the rudder and propulsion commands, as given by the policy and as issued; the branch taken at each decision; and the range from the sensor to the nearest pooled return and to the nearest boundary ray.'),
 ('the data path: on the vessel-control', 6, None, 0, 'The data path between the vessel and the bridge.', ''),
]
z = zipfile.ZipFile(doc); parts = [(i, z.read(i.filename)) for i in z.infolist()]; z.close()
data = {i.filename: b for i, b in parts}
root = etree.fromstring(data['word/document.xml'])
ids = [max(int(e.get(W + 'id')) for e in root.iter() if (e.get(W + 'id') or '').isdigit())]
now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def trk(tag):
    ids[0] += 1
    e = etree.Element(W + tag); e.set(W + 'id', str(ids[0])); e.set(W + 'author', 'Thesis corrections'); e.set(W + 'date', now); return e
def E(tag, parent=None, **kw):
    e = etree.Element(W + tag) if parent is None else etree.SubElement(parent, W + tag)
    for k, v in kw.items(): e.set(W + k, v)
    return e
def run(text, bold=False, hl=False, tag='t'):
    r = E('r')
    if bold or hl:
        p = E('rPr', r)
        if bold: E('b', p); E('bCs', p)
        if hl: E('highlight', p, val='yellow')
    t = E(tag, r); t.text = text; t.set(SP, 'preserve'); return r
def fld(instr, result, bold=True):
    out = []
    for k in ('begin', None, 'separate', 'res', 'end'):
        if k is None: out.append(run(instr, bold, tag='instrText'))
        elif k == 'res': out.append(run(result, bold))
        else:
            r = E('r')
            if bold: E('b', E('rPr', r))
            E('fldChar', r, fldCharType=k); out.append(r)
    return out
def ptext(p, dele=False):
    return ''.join(x.text or '' for x in p.iter(W + 't') if not any(a.tag == W + 'del' for a in x.iterancestors()))
def new_par(style, ins=True, sep=False, keep=False, center=False):
    p = E('p'); pp = E('pPr', p); E('pStyle', pp, val=style)
    if keep: E('keepNext', pp)
    if center: E('spacing', pp, before='160')
    if center: E('jc', pp, val='center')
    if ins or sep:
        rp = E('rPr', pp)
        if ins: rp.append(trk('ins'))
        if sep: E('vanish', rp); E('specVanish', rp)
    return p
def strike(p):
    for r in [x for x in p.iter(W + 'r') if not any(a.tag == W + 'del' for a in x.iterancestors())]:
        d = trk('del'); r.addprevious(d); d.append(r)
        for t in r.iter(W + 't'): t.tag = W + 'delText'
    for m in [x for x in p if x.tag.endswith('}oMath')]:
        p.remove(m)

if mode == 'build':
    body = [p for p in root.iter(W + 'p')]
    n = {}; rels = etree.fromstring(data['word/_rels/document.xml.rels']); media = []
    for k, (key, ch, f, width, s1, s2) in enumerate(FIGS):
        hit = [p for p in body if ptext(p).startswith('[Figure') and key in ptext(p)]
        assert len(hit) == 1, (key, len(hit)); p = hit[0]
        n[ch] = n.get(ch, 0) + 1
        last = p
        if f:
            assert not [x for x in p.iter() if x.tag.endswith('}oMath')], key
            strike(p)
            im = Image.open(f); w = int(width * 914400); h = int(w * im.size[1] / im.size[0])
            rid, name = f'rIdFig{k + 1}', f'figure_{ch}_{n[ch]}.png'
            etree.SubElement(rels, '{http://schemas.openxmlformats.org/package/2006/relationships}Relationship', Id=rid, Type=R + '/image', Target='media/' + name)
            media.append(('word/media/' + name, Path(f).read_bytes()))
            alt = s1.replace('"', "'")
            dr = etree.fromstring(f'''<w:drawing xmlns:w="{W[1:-1]}" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" xmlns:r="{R}"><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{w}" cy="{h}"/><wp:docPr id="{900 + k}" name="{name}" descr="{alt}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{900 + k}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>''')
            q = new_par('BodyText', keep=True, center=True); i = trk('ins'); r = E('r'); r.append(dr); i.append(r); q.append(i)
            p.addprevious(q); 
            # the emptied placeholder paragraph goes with its text
            pp = p.find(W + 'pPr'); rp = pp.find(W + 'rPr')
            if rp is None: rp = E('rPr'); at = pp.find(W + 'sectPr'); (at.addprevious(rp) if at is not None else pp.append(rp))
            had = rp.find(W + 'ins'); d = trk('del')
            (had.addnext(d) if had is not None else rp.insert(0, d))
        a = new_par('BodyText', sep=bool(s2), keep=False); i = trk('ins')
        for r in [run(f'Figure {ch}.', True)] + fld(' SEQ Figure \\* ARABIC \\s 1 ', str(n[ch])) + [run('.', True), run(' ' + s1)]: i.append(r)
        a.append(i); last.addnext(a)
        if s2:
            b = new_par('BodyText'); i = trk('ins')
            for piece in re.split(r'(\[REF NEEDED: Paper 3\])', ' ' + s2):
                if piece: i.append(run(piece, hl=piece.startswith('[REF')))
            b.append(i); a.addnext(b)
    data['word/_rels/document.xml.rels'] = etree.tostring(rels, xml_declaration=True, encoding='UTF-8', standalone=True)
    ct = data['[Content_Types].xml'].decode()
    if 'Extension="png"' not in ct: ct = ct.replace('<Default ', '<Default Extension="png" ContentType="image/png"/><Default ', 1)
    data['[Content_Types].xml'] = ct.encode()
    # table captions
    for p in body:
        t = ptext(p); m = re.match(r'^Table ([\dA-J])\.(\d+)\. ', t)
        if not m or any(a.tag == W + 'tc' for a in p.iterancestors()): continue
        r = next(x for x in p.iter(W + 'r') if (x.findtext(W + 't') or '').startswith('Table '))
        assert r.findtext(W + 't') == f'Table {m[1]}.{m[2]}.', t[:60]
        r.find(W + 't').text = f'Table {m[1]}.'; prev = r
        for x in fld(' SEQ Table \\* ARABIC \\s 1 ', m[2]) + [run('.', True)]: prev.addnext(x); prev = x
        # sentence break
        cap = t[m.end():]; e = re.search(r'\. (?=[A-Z])', cap)
        if not e: continue
        cut = m.end() + e.start() + 1; pos = 0; a = new_par('BodyText', sep=True, keep=True)
        for ch in [c for c in p if c.tag != W + 'pPr']:
            txt = '' if ch.tag == W + 'del' else ''.join(x.text or '' for x in ch.iter(W + 't'))
            if pos + len(txt) <= cut: a.append(ch); pos += len(txt); continue
            if pos < cut:
                c1 = deepcopy(ch); k = cut - pos
                for cc, first in ((c1, True), (ch, False)):
                    q = pos; 
                    for x in list(cc.iter(W + 't')):
                        s = x.text or ''; keepn = max(0, min(len(s), cut - q)); q += len(s)
                        x.text = s[:keepn] if first else s[keepn:]; x.set(SP, 'preserve')
                a.append(c1)
            break
        p.addprevious(a)
    data['word/document.xml'] = None
if mode == 'lists':                                                       # entries read back from Word
    ent = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8'))
    st = data['word/styles.xml'].decode()
    if 'w:styleId="TableofFigures"' not in st:
        st = st.replace('</w:styles>', '<w:style w:type="paragraph" w:styleId="TableofFigures"><w:name w:val="table of figures"/><w:basedOn w:val="Normal"/><w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9072"/></w:tabs><w:spacing w:after="60"/><w:ind w:left="1134" w:right="567" w:hanging="1134"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/></w:rPr></w:style></w:styles>'); data['word/styles.xml'] = st.encode()
    for word, key in (('Figure', 'the figure captions'), ('Table', 'the table captions')):
        p = next(p for p in root.iter(W + 'p') if ptext(p).startswith('[Built once ' + key)); strike(p); prev = p
        pp = p.find(W + 'pPr'); rp = pp.find(W + 'rPr')
        if rp is None: rp = E('rPr', pp)
        rp.insert(0, trk('del'))
        L = ent[word]
        for j, (cap, page) in enumerate(L):
            q = new_par('TableofFigures'); i = trk('ins')
            if j == 0: 
                for x in fld(f' TOC \\h \\z \\c "{word}" ', '', False)[:3]: i.append(x)
            i.append(run(cap)); r = E('r'); E('tab', r); i.append(r); i.append(run(page))
            if j == len(L) - 1: i.append(fld('', '', False)[4])
            q.append(i); prev.addnext(q); prev = q
    media = []
data['word/document.xml'] = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
with zipfile.ZipFile(doc, 'w', zipfile.ZIP_DEFLATED) as o:
    for i, _ in parts: o.writestr(i, data[i.filename])
    for nme, b in media: o.writestr(nme, b)
print('written', doc.name, len(media), 'pictures')
