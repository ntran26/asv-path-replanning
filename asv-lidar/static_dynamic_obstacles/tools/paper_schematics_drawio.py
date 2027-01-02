"""Build Paper3_schematics.drawio (Fig. 1 workspace, Fig. 2 perception pipeline) as native draw.io shapes.

Geometry ported from the Figma generators (frames 6:2 v3 and 5:2 v2, 2026-12-10). 1 unit = 1 pt; page 511 wide = 7.1 in.
Usage: python -I tools/paper_schematics_drawio.py results/paper_figures_draft/Paper3_schematics.drawio
Pages: fig1, fig2, link (Section 5.1), cpa and cpa_thesis (CPA, DCPA and TCPA, one per document). Only the pages named on the command line are rewritten (all by
default); a rewritten page loses its manual edits in draw.io, the other pages are kept as they are.
"""
import base64, math, sys, urllib.parse, zlib
import os
import re
from xml.sax.saxutils import quoteattr

FONT = "Arial"
INK = "#1f2328"
ARROW_SCALE = 0.7  # draw.io block marker vs the Figma heads


def compress(xml):
    data = urllib.parse.quote(xml, safe="-_.!~*'()").encode()
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return base64.b64encode(co.compress(data) + co.flush()).decode()


def stencil(w, h, path_xml):
    xml = (f'<shape w="{w}" h="{h}" aspect="variable" strokewidth="inherit"><connections/>'
           f'<background><path>{path_xml}</path></background><foreground><fillstroke/></foreground></shape>')
    return "shape=stencil(" + compress(xml) + ");"


def svgpath_to_stencil(d, dx, dy):
    """Absolute M/L/C/Z path (comma or space separated) -> stencil path XML, shifted by (dx, dy)."""
    toks = d.replace(",", " ").replace("M", " M ").replace("L", " L ").replace("C", " C ").replace("Z", " Z ").split()
    out, i, cmd = [], 0, None
    f = lambda v: f"{float(v):.3f}".rstrip("0").rstrip(".")
    while i < len(toks):
        t = toks[i]
        if t in "MLCZ":
            cmd = t; i += 1
            if t == "Z":
                out.append("<close/>")
            continue
        if cmd == "M":
            out.append(f'<move x="{f(float(toks[i]) + dx)}" y="{f(float(toks[i+1]) + dy)}"/>'); i += 2; cmd = "L"
        elif cmd == "L":
            out.append(f'<line x="{f(float(toks[i]) + dx)}" y="{f(float(toks[i+1]) + dy)}"/>'); i += 2
        elif cmd == "C":
            p = [float(v) for v in toks[i:i+6]]; i += 6
            out.append(f'<curve x1="{f(p[0]+dx)}" y1="{f(p[1]+dy)}" x2="{f(p[2]+dx)}" y2="{f(p[3]+dy)}" x3="{f(p[4]+dx)}" y3="{f(p[5]+dy)}"/>')
    return "".join(out)


class Page:
    def __init__(self, name, w, h):
        self.name, self.w, self.h = name, w, h
        self.cells = []
        self.n = 1
        self.origin = {"1": (0.0, 0.0)}

    def nid(self):
        self.n += 1
        return f"c{self.n}"

    def _geom(self, x, y, w, h, parent):
        ox, oy = self.origin[parent]
        return f'<mxGeometry x="{x-ox:.2f}" y="{y-oy:.2f}" width="{w:.2f}" height="{h:.2f}" as="geometry"/>'

    def vertex(self, x, y, w, h, style, value="", parent="1", cid=None, container=False):
        cid = cid or self.nid()
        self.origin[cid] = (x, y)
        conn = "" if container else ' connectable="0"'
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style={quoteattr(style)} vertex="1" parent="{parent}"'
                          f'{conn}>{self._geom(x, y, w, h, parent)}</mxCell>')
        return cid

    def group(self, x, y, w, h, parent="1"):
        return self.vertex(x, y, w, h, "group;", "", parent, container=True)

    # --- primitives -------------------------------------------------------
    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.8, r=0, dash=None, parent="1", extra=""):
        st = f"rounded={1 if r else 0};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
        if r:
            st += f"absoluteArcSize=1;arcSize={2*r};"
        if dash:
            st += f"dashed=1;fixDash=1;dashPattern={dash.replace(',', ' ')};"
        return self.vertex(x, y, w, h, st + extra, "", parent)

    def ellipse(self, cx, cy, rx, ry, fill="none", stroke="none", sw=0.5, dash=None, parent="1", extra=""):
        st = f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
        if rx != ry:
            st = st.replace("aspect=fixed;", "")
        if dash:
            st += f"dashed=1;fixDash=1;dashPattern={dash.replace(',', ' ')};"
        return self.vertex(cx - rx, cy - ry, 2 * rx, 2 * ry, st + extra, "", parent)

    def dot(self, cx, cy, r, fill, parent="1", extra=""):
        return self.ellipse(cx, cy, r, r, fill=fill, stroke="none", parent=parent, extra=extra)

    def text(self, x, y, s, label, a="start", b=False, i=False, c=INK, parent="1", w=None, extra="", html=None):
        """SVG-style text: (x, y) is the baseline anchor; a = start | middle | end."""
        plain = label if html is None else html
        width = w or max(6.0, 0.56 * s * len(plain) + 3)
        h = round(1.25 * s, 2)
        cy = y - 0.35 * s
        x0 = {"start": x, "middle": x - width / 2, "end": x - width}[a]
        align = {"start": "left", "middle": "center", "end": "right"}[a]
        fs = (1 if b else 0) + (2 if i else 0)
        st = (f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign=middle;whiteSpace=nowrap;"
              f"spacing=0;fontFamily={FONT};fontSize={s};fontColor={c};fontStyle={fs};" + extra)
        return self.vertex(x0, cy - h / 2, width, h, st, label if html is None else html, parent)

    def edge(self, pts, stroke="#444444", sw=0.8, dash=None, arrow=None, start_arrow=None, parent="1", extra=""):
        ox, oy = self.origin[parent]
        st = f"html=1;rounded=0;edgeStyle=none;strokeColor={stroke};strokeWidth={sw};"
        st += f"endArrow=block;endFill=1;endSize={arrow * ARROW_SCALE:.2f};" if arrow else "endArrow=none;"
        if start_arrow:
            st += f"startArrow=block;startFill=1;startSize={start_arrow * ARROW_SCALE:.2f};"
        if dash:
            st += f"dashed=1;fixDash=1;dashPattern={dash.replace(',', ' ')};"
        st += extra
        (sx, sy), (tx, ty) = pts[0], pts[-1]
        mids = "".join(f'<mxPoint x="{px-ox:.2f}" y="{py-oy:.2f}"/>' for px, py in pts[1:-1])
        arr = f'<Array as="points">{mids}</Array>' if mids else ""
        self.cells.append(f'<mxCell id="{self.nid()}" style={quoteattr(st)} edge="1" parent="{parent}">'
                          f'<mxGeometry relative="1" as="geometry"><mxPoint x="{sx-ox:.2f}" y="{sy-oy:.2f}" as="sourcePoint"/>'
                          f'<mxPoint x="{tx-ox:.2f}" y="{ty-oy:.2f}" as="targetPoint"/>{arr}</mxGeometry></mxCell>')

    def shape(self, cx, cy, w, h, stencil_style, fill, stroke, sw=0.6, rot=0, parent="1", extra=""):
        st = stencil_style + f"whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
        if rot:
            st += f"rotation={rot:.2f};"
        return self.vertex(cx - w / 2, cy - h / 2, w, h, st + extra, "", parent)

    def xml(self, pid):
        body = "".join(self.cells)
        return (f'<diagram name={quoteattr(self.name)} id="{pid}"><mxGraphModel dx="800" dy="500" grid="0" gridSize="1" guides="1" '
                f'tooltips="1" connect="0" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" '
                f'background="#ffffff" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}'
                f'</root></mxGraphModel></diagram>')


BLUE, BLUEs, RED, REDs, PAN, PANs = "#2f6fd6", "#1b4fa0", "#d1242f", "#8f1820", "#8c959f", "#57606a"

# hull stencils: unrotated, bow up, centred on the cell
HULL1 = stencil(6, 20, svgpath_to_stencil("M0,-10 C2,-7.5 3,-4 3,2 L3,10 L-3,10 L-3,2 C-3,-4 -2,-7.5 0,-10 Z", 3, 10))
HULL2 = stencil(7, 16, svgpath_to_stencil("M0,-8 C2.5,-6 3.5,-3 3.5,2 L3.5,8 L-3.5,8 L-3.5,2 C-3.5,-3 -2.5,-6 0,-8 Z", 3.5, 8))
STAR = stencil(8.4, 7.8, svgpath_to_stencil("M0,-4.2 L1.2,-1.3 L4.2,-1.3 L1.8,0.6 L2.7,3.6 L0,1.8 L-2.7,3.6 L-1.8,0.6 L-4.2,-1.3 L-1.2,-1.3 Z", 4.2, 4.2))


def hatch_lines(poly, gap):
    """Lines x + y = c (rising to the right on screen) clipped to a convex polygon, spaced gap apart."""
    out = []
    cs = [q[0] + q[1] for q in poly]
    step = gap * math.sqrt(2)
    c = math.floor(min(cs) / step) * step + step
    n = len(poly)
    while c < max(cs):
        pts = []
        for i in range(n):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
            f1, f2 = x1 + y1 - c, x2 + y2 - c
            if (f1 <= 0 < f2) or (f2 <= 0 < f1):
                t = f1 / (f1 - f2)
                pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
        if len(pts) >= 2:
            pts.sort()
            if math.dist(pts[0], pts[-1]) > 0.5:
                out.append([pts[0], pts[-1]])
        c += step
    return out


# ======================================================================= Fig. 1
def fig1():
    p = Page("Fig. 1 - Workspace geometries", 511, 282)
    k, T = 8.5, 12
    H, Wd = 25 * k, 10 * k

    def tile(i):
        L = 8 + i * 170 + (154 - Wd) / 2
        return (lambda x: L + x * k), (lambda y: T + (25 - y) * k)

    def hdg(x1, y1, x2, y2):
        return math.degrees(math.atan2(x2 - x1, y2 - y1))

    def boat(g, X, Y, x, y, h, fill, stroke):
        p.shape(X(x), Y(y), 6, 20, HULL1, fill, stroke, 0.6, h, parent=g)

    def panel(g, X, Y, x, y):
        p.rect(X(x - 0.5), Y(y + 0.5), k, k, PAN, PANs, 0.5, parent=g)

    def basin(g, X, Y):
        p.rect(X(0), Y(25), Wd, H, "#eceff2", "#24292f", 2.2, parent=g)
        p.rect(X(0.4), Y(24.6), 9.2 * k, 24.2 * k, "#f7fbff", "#6e7781", 0.6, dash="2.5,1.5", parent=g)

    def path_goal(g, X, Y, x0, y0, x1, y1):
        p.edge([(X(x0), Y(y0)), (X(x1), Y(y1))], "#57606a", 0.8, dash="4,2", parent=g)
        p.dot(X(x0), Y(y0), 1.4, "#57606a", parent=g)
        p.shape(X(x1), Y(y1) - 0.3, 8.4, 7.8, STAR, "#bf8700", "#7d4e00", 0.4, parent=g)

    def track(g, X, Y, x0, y0, x1, y1):
        p.edge([(X(x0), Y(y0)), (X(x1), Y(y1))], RED, 0.8, dash="1.5,1.5", arrow=4, parent=g)

    # (a) basin, decoupled
    X, Y = tile(0)
    g = p.group(X(0) - 1.1, Y(25) - 1.1, Wd + 2.2, H + 2.2)
    basin(g, X, Y); path_goal(g, X, Y, 4.0, 2, 6.0, 22); panel(g, X, Y, 5.0, 12); panel(g, X, Y, 5.5, 17)
    track(g, X, Y, 2.6, 7.6, 8.2, 4.6); boat(g, X, Y, 2.0, 7.9, hdg(2.6, 7.6, 8.2, 4.6), RED, REDs)
    boat(g, X, Y, 4.0, 3.0, hdg(4, 2, 6, 22), BLUE, BLUEs)

    # (b) channel
    X, Y = tile(1)
    g = p.group(X(-0.6), Y(25), 11.2 * k, H)
    banks = [[(X(-0.6), Y(0)), (X(1.2), Y(0)), (X(2.4), Y(25)), (X(-0.6), Y(25))],
             [(X(10.6), Y(0)), (X(8.8), Y(0)), (X(7.6), Y(25)), (X(10.6), Y(25))]]
    for poly in banks:  # banks: grey base + 45-degree hatch lines clipped to the bank polygon
        xs = [q[0] for q in poly]; ys = [q[1] for q in poly]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
        bg = p.group(bx0, by0, bx1 - bx0, by1 - by0, parent=g)
        p.rect(bx0, by0, bx1 - bx0, by1 - by0, "#eceff2", "none", 0, parent=bg)
        for seg in hatch_lines(poly, 4.0):
            p.edge(seg, "#b6bcc3", 0.8, parent=bg)
    wx0, wx1 = X(1.2), X(8.8)
    water = stencil(wx1 - wx0, H, svgpath_to_stencil(
        f"M{X(1.2)},{Y(0)} L{X(8.8)},{Y(0)} L{X(7.6)},{Y(25)} L{X(2.4)},{Y(25)} Z", -wx0, -Y(25)))
    p.shape((wx0 + wx1) / 2, Y(25) + H / 2, wx1 - wx0, H, water, "#f7fbff", "none", 0, parent=g)
    p.edge([(X(1.2), Y(0)), (X(2.4), Y(25))], "#24292f", 1.2, parent=g)
    p.edge([(X(8.8), Y(0)), (X(7.6), Y(25))], "#24292f", 1.2, parent=g)
    p.edge([(X(5), Y(0)), (X(5), Y(25))], "#8c959f", 0.5, dash="6,2,1,2", parent=g)
    path_goal(g, X, Y, 6.3, 2, 6.3, 22)
    track(g, X, Y, 3.7, 18.5, 3.7, 9.5); boat(g, X, Y, 3.7, 19.2, 180, RED, REDs)
    boat(g, X, Y, 6.3, 3.0, 0, BLUE, BLUEs)
    yW = 13.5; xl = 1.2 + 1.2 * yW / 25; xr = 8.8 - 1.2 * yW / 25
    p.edge([(X(xl) + 0.5, Y(yW)), (X(xr) - 0.5, Y(yW))], "#24292f", 0.6, arrow=3.5, start_arrow=3.5, parent=g)
    p.text(X(5), Y(yW) - 4, 8, "W", a="middle", i=True, parent=g, w=10, extra="labelBackgroundColor=#f7fbff;")

    # (c) basin, coupled
    X, Y = tile(2)
    g = p.group(X(0) - 1.1, Y(25) - 1.1, Wd + 2.2, H + 2.2)
    basin(g, X, Y); path_goal(g, X, Y, 5.6, 2, 4.4, 22)
    panel(g, X, Y, 3.3, 12.0); panel(g, X, Y, 7.2, 13.0); panel(g, X, Y, 4.6, 17.5)
    h = hdg(5.6, 2, 4.4, 22); ox, oy = 5.6 + (8 - 2) * (-1.2 / 20), 8
    track(g, X, Y, 8.4, 16.45, 3.0, 9.6); boat(g, X, Y, 8.4, 16.45, hdg(8.4, 16.45, 3.0, 9.6), RED, REDs)   # clear of the wall and panels
    boat(g, X, Y, ox, oy, h, BLUE, BLUEs)

    for i, n in enumerate(("(a) Basin, decoupled", "(b) Channel", "(c) Basin, coupled")):
        p.text(8 + i * 170 + 77, T + H + 13, 8.5, n, a="middle")

    # legend (ship domain left out, 2026-12-10), centred on the page
    ly = T + H + 32
    widths = [58, 48, 66, 76, 72, 68]
    span = sum(widths) + 2 + 5 * k - 4  # last item ends at the scale bar's right tick
    lx = (511 - span) / 2
    g = p.group(lx - 1, ly - 9, span + 2, 13)
    labels = ["Own ship", "Target", "Static panel", "Reference path", "Map boundary", "Wall or bank"]
    for j, (lab, w) in enumerate(zip(labels, widths)):
        if j == 0:
            p.shape(lx + 6, ly, 6 * 0.7, 20 * 0.7, HULL1, BLUE, BLUEs, 0.42, 90, parent=g)
        elif j == 1:
            p.shape(lx + 6, ly, 6 * 0.7, 20 * 0.7, HULL1, RED, REDs, 0.42, 90, parent=g)
        elif j == 2:
            p.rect(lx + 2, ly - 4, 8, 8, PAN, PANs, 0.5, parent=g)
        elif j == 3:
            p.edge([(lx, ly), (lx + 13, ly)], "#57606a", 0.8, dash="4,2", parent=g)
        elif j == 4:
            p.edge([(lx, ly), (lx + 13, ly)], "#6e7781", 0.6, dash="2.5,1.5", parent=g)
        else:
            p.edge([(lx, ly), (lx + 13, ly)], "#24292f", 2.2, parent=g)
        p.text(lx + 17, ly + 3, 7, lab, parent=g)
        lx += w
    sx = lx + 2
    p.edge([(sx, ly), (sx + 5 * k, ly)], "#24292f", 1, parent=g)
    p.edge([(sx, ly - 2.5), (sx, ly + 2.5)], "#24292f", 1, parent=g)
    p.edge([(sx + 5 * k, ly - 2.5), (sx + 5 * k, ly + 2.5)], "#24292f", 1, parent=g)
    p.text(sx + 2.5 * k, ly - 4, 7, "5 m", a="middle", parent=g)
    return p


# ======================================================================= Fig. 2
def fig2():
    p = Page("Fig. 2 - Perception pipeline", 511, 300)
    G = "#444444"

    def boat(cx, cy, rot, fill, stroke, sc=1.0, parent="1"):
        p.shape(cx, cy, 7 * sc, 16 * sc, HULL2, fill, stroke, 0.6, rot, parent=parent)

    # deployment loop across the top
    p.edge([(455, 24), (455, 11), (48, 11), (48, 24)], G, 0.9, arrow=4)
    p.text(256, 13.5, 8, "Deployment loop", a="middle", b=True, w=84, extra="labelBackgroundColor=#ffffff;")

    # columns as swimlanes (header bar + body); contents are children of the column
    cols = [(4, 88, "Sensing", "#dae8fc", "#6c8ebf"), (102, 206, "Perception", "#d5e8d4", "#82b366"),
            (318, 76, "Observation <i>o</i><sub><i>t</i></sub>", "#f8cecc", "#b85450"), (404, 103, "Policy", "#fff2cc", "#d6b656")]
    col_id = []
    for x, w, name, f, st in cols:
        style = (f"swimlane;html=1;startSize=16;rounded=1;absoluteArcSize=1;arcSize=4;fillColor={f};swimlaneFillColor=#ffffff;"
                 f"strokeColor={st};strokeWidth=0.8;fontFamily={FONT};fontSize=8.5;fontStyle=1;fontColor={INK};"
                 f"horizontal=1;collapsible=0;swimlaneLine=1;")
        col_id.append(p.vertex(x, 24, w, 206, style, name, container=True))
    cS, cP, cO, cA = col_id

    for x in (92, 308, 394):  # block arrows between the columns
        p.vertex(x, 121, 10, 18, "shape=singleArrow;html=1;arrowWidth=0.5556;arrowSize=0.5;fillColor=#444444;strokeColor=none;", "")

    # ---- Sensing
    cx, cy = 48, 63
    g = p.group(cx - 15, cy - 15, 30, 30, parent=cS)
    p.ellipse(cx, cy, 15, 15, "#fafafa", "#9aa0a6", 0.5, parent=g)
    for kk in range(12):
        a = kk * math.pi / 12
        p.edge([(cx - 15 * math.cos(a), cy - 15 * math.sin(a)), (cx + 15 * math.cos(a), cy + 15 * math.sin(a))], "#c8ccd0", 0.3, parent=g)
    for kk in range(9):
        a = -2.4 + kk * 0.09
        p.dot(cx + 11 * math.cos(a), cy + 11 * math.sin(a), 0.9, INK, parent=g)
    for kk in range(5):
        a = 0.5 + kk * 0.08
        p.dot(cx + 7 * math.cos(a), cy + 7 * math.sin(a), 0.9, RED, parent=g)
    p.dot(cx, cy, 2, "#555555", parent=g)
    p.text(48, 89, 7, "2D LiDAR scan", a="middle", parent=cS)
    g = p.group(36, 104, 24, 24, parent=cS)
    p.edge([(36, 124), (60, 124)], "#9aa0a6", 0.4, parent=g)
    p.edge([(40, 128), (40, 104)], "#9aa0a6", 0.4, parent=g)
    boat(51, 113, 25, BLUE, BLUEs, 1, parent=g)
    p.text(48, 140, 7, "Estimated pose", a="middle", parent=cS)
    p.text(48, 149, 7, "", a="middle", parent=cS, html="<i>x</i>, <i>y</i>, <i>ψ</i>;&nbsp; <i>u</i>, <i>v</i>, <i>r</i>", w=50)
    g = p.group(33, 157, 30, 22, parent=cS)
    p.rect(33, 157, 30, 22, "none", "#6e7781", 0.7, dash="2,1.5", parent=g)
    p.edge([(41, 176), (55, 160)], "#57606a", 0.7, dash="3,1.5", parent=g)
    p.dot(41, 176, 1.2, "#57606a", parent=g); p.dot(55, 160, 1.2, "#57606a", parent=g)
    p.text(48, 190, 7, "Map and path", a="middle", parent=cS)
    p.edge([(10, 199), (86, 199)], "#c8ccd0", 0.5, parent=cS)
    p.text(48, 210, 6.5, "sim: ray-cast scan", a="middle", i=True, c="#57606a", parent=cS)
    p.text(48, 220, 6.5, "field: real scan and pose", a="middle", i=True, c="#57606a", parent=cS)

    # ---- Perception lanes
    lanes = [(44, "Static scene", "Map gate, sector pooling", "every gated return"),
             (92, "Moving target", "Segment, track (Kalman)", "static or moving test"),
             (140, "Encounter", "Class, CPA, room and stop", "held from engagement"),
             (188, "Own ship, boundary, path", "Motion, map ray-cast,", "path errors")]
    for y, a, b, c in lanes:
        h = 38 if y == 188 else 42
        p.rect(106, y, 198, h, "#ffffff", "#82b366", 0.7, r=4, parent=cP)
        p.text(112, y + 12, 7.5, a, b=True, parent=cP)
        p.text(112, y + 23, 6.8, b, parent=cP)
        p.text(112, y + 32, 6.8, c, c="#57606a", parent=cP)
    p.edge([(230, 134), (230, 140)], G, 0.8, arrow=3, parent=cP)

    # static-scene fan: sector pooling, red where the panel and the target sit
    fx, fy, R = 276, 82, 30
    g = p.group(fx - R, fy - R, 2 * R, R + 2, parent=cP)
    angs = [-55, -33, -11, 11, 33, 55]
    cols_sec = ["#d1242f", "#2da44e", "#2da44e", "#2da44e", "#d1242f"]
    wedges = []
    for (d1, d2), colr in zip(zip(angs[:-1], angs[1:]), cols_sec):
        if d1 < 0 < d2:  # split at 12 o'clock so no wedge wraps past 0
            wedges += [((d1 % 360) / 360, 1.0, colr), (0.0, d2 / 360, colr)]
        else:
            wedges.append(((d1 % 360) / 360, (d2 % 360) / 360, colr))
    for a1, a2, colr in wedges:
        st = (f"shape=mxgraph.basic.pie;html=1;startAngle={a1:.4f};endAngle={a2:.4f};"
              f"fillColor={colr};opacity=35;strokeColor=none;")
        p.vertex(fx - R, fy - R, 2 * R, 2 * R, st, "", g)
    for d in angs:
        a = math.radians(d - 90)
        p.edge([(fx, fy), (fx + R * math.cos(a), fy + R * math.sin(a))], "#57606a", 0.5, parent=g)
    p.rect(257, 62, 7, 7, "#8c959f", "#57606a", 0.4, parent=g)
    boat(291, 67, -135, RED, REDs, 0.6, parent=g)
    p.dot(fx, fy, 1.3, "#555555", parent=g)

    # moving-target icon
    g = p.group(254, 106, 46, 16, parent=cP)
    for x, o in ((298, 35), (292, 55), (286, 75)):
        p.dot(x, 114, 0.9, RED, parent=g, extra=f"opacity={o};")
    boat(276, 114, -90, RED, REDs, 0.9, parent=g)
    p.edge([(268, 114), (256, 114)], RED, 0.8, arrow=3, parent=g)
    p.ellipse(277, 114, 12, 7, "none", "#8c959f", 0.5, dash="1.5,1", parent=g)

    # encounter icon: head-on, own ship gives way to starboard (sigma)
    g = p.group(266, 142, 32, 39, parent=cP)
    boat(270, 174, 0, BLUE, BLUEs, 0.8, parent=g)
    boat(272, 149, 180, RED, REDs, 0.8, parent=g)
    p.edge([(270, 167), (271, 159), (277, 154), (284, 150)], BLUE, 0.8, dash="2,1.2", arrow=3, parent=g, extra="curved=1;")
    p.text(292, 168, 7, "σ", i=True, c=BLUEs, parent=g, w=6)

    # ---- Observation: stacked bar of the Table 5 groups
    segs = [("Range-sensor", 27, 56, "#b9e0a5"), ("Target", 16, 36, "#f8cecc"), ("Encounter", 14, 32, "#ffe6cc"),
            ("Boundary", 7, 20, "#dae8fc"), ("Own-ship motion", 3, 16, "#e1d5e7"), ("Path", 3, 16, "#eeeeee")]
    yy = 44
    for n, v, h, c in segs:
        p.rect(324, yy, 14, h, c, "#57606a", 0.6, parent=cO)
        p.text(342, yy + h / 2 - 0.5, 6.5, n, parent=cO)
        p.text(342, yy + h / 2 + 7, 6.5, str(v), c="#57606a", parent=cO)
        yy += h
    p.text(356, 227, 6.5, "70 values", a="middle", i=True, c="#57606a", parent=cO)

    # ---- Policy
    L = [(425, [70, 82, 94]), (455, [64, 76, 88, 100]), (485, [76, 88])]
    g = p.group(421, 60, 68, 44, parent=cA)
    for i in range(2):
        for y1 in L[i][1]:
            for y2 in L[i + 1][1]:
                p.edge([(L[i][0], y1), (L[i + 1][0], y2)], "#c8ccd0", 0.35, parent=g)
    for x, ys in L:
        for y in ys:
            p.ellipse(x, y, 3.6, 3.6, "#f8cecc" if x == 455 else "#dae8fc", "#57606a", 0.5, parent=g)
    p.text(455, 116, 7.5, "SAC actor", a="middle", b=True, parent=cA)
    p.edge([(455, 122), (455, 138)], G, 0.8, arrow=3, parent=cA)
    p.rect(415, 140, 80, 18, "#ffffff", "#d6b656", 0.7, r=3, parent=cA)
    p.text(455, 152, 7, "", a="middle", parent=cA, w=76,
           html="Action <i>a</i><sub><i>t</i></sub> ∈ [−1, 1]<sup>2</sup>")
    p.edge([(455, 158), (455, 172)], G, 0.8, arrow=3, parent=cA)
    p.text(455, 184, 7, "", a="middle", parent=cA, html="Rudder <i>δ</i>", w=40)
    p.text(455, 194, 7, "", a="middle", parent=cA, html="Propeller <i>n</i>", w=44)

    # ---- Training-only strip
    tr = p.vertex(102, 240, 405, 54, f"rounded=1;absoluteArcSize=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#ffffff;"
                  f"strokeColor=#57606a;strokeWidth=0.7;dashed=1;fixDash=1;dashPattern=3 2;container=1;collapsible=0;", "", container=True)
    p.text(110, 253, 7.5, "Training only", b=True, parent=tr)
    p.rect(150, 258, 104, 28, "#f5f5f5", "#666666", 0.7, r=3, parent=tr)
    p.text(202, 269, 7, "Ground truth", a="middle", b=True, parent=tr)
    p.text(202, 279, 6.5, "non-COLREGs terms", a="middle", parent=tr)
    p.rect(264, 258, 104, 28, "#d5e8d4", "#82b366", 0.7, r=3, parent=tr)
    p.text(316, 269, 7, "Encounter context", a="middle", b=True, parent=tr)
    p.text(316, 279, 6.5, "COLREGs terms", a="middle", parent=tr)
    p.rect(398, 258, 62, 28, "#ffe6cc", "#d79b00", 0.7, r=3, parent=tr)
    p.text(429, 275, 7.5, "", a="middle", b=True, parent=tr, html="Reward <i>r</i><sub><i>t</i></sub>", w=50)
    p.edge([(254, 265), (262, 265), (262, 252), (388, 252), (388, 268), (397, 268)], G, 0.7, arrow=3, parent=tr)
    p.edge([(368, 276), (397, 276)], G, 0.7, arrow=3, parent=tr)
    p.edge([(460, 272), (488, 272), (488, 231)], G, 0.7, dash="2.5,1.5", arrow=3.5)
    p.text(484, 252, 6.5, "SAC update", a="end", i=True, c="#57606a")
    return p


def fig_link():
    """Section 5.1: the vessel-shore link of the trials (FIELD_TRIALS_SESSIONS.md: ROS 2 relay on the
    shore laptop, bridge on the relay, commands forwarded to the vessel's control node)."""
    p = Page("Section 5.1 - Vessel-shore link", 511, 250)
    G, MUT = "#444444", "#57606a"

    def lane(x, w, name, f, st):
        style = (f"swimlane;html=1;startSize=16;rounded=1;absoluteArcSize=1;arcSize=4;fillColor={f};swimlaneFillColor=#ffffff;"
                 f"strokeColor={st};strokeWidth=0.8;fontFamily={FONT};fontSize=8.5;fontStyle=1;fontColor={INK};collapsible=0;")
        return p.vertex(x, 6, w, 204, style, name, container=True)

    def box(x, y, w, h, html, fill="#ffffff", stroke="#57606a", fs=6.8, dash=None, parent="1"):
        st = (f"rounded=1;absoluteArcSize=1;arcSize=6;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
              f"strokeWidth=0.7;fontFamily={FONT};fontSize={fs};fontColor={INK};spacing=2;")
        if dash:
            st += f"dashed=1;fixDash=1;dashPattern={dash.replace(',', ' ')};"
        return p.vertex(x, y, w, h, st, html, parent)

    def actor(x, y, label, parent="1"):
        p.vertex(x, y, 9, 18, f"shape=umlActor;html=1;outlineConnect=0;fillColor=#ffffff;strokeColor={INK};strokeWidth=0.7;"
                 f"verticalLabelPosition=middle;labelPosition=right;align=left;verticalAlign=middle;spacingLeft=4;"
                 f"fontFamily={FONT};fontSize=6.8;fontColor={INK};", label, parent)

    # ---- vessel
    cV = lane(4, 190, "Vessel", "#dae8fc", "#6c8ebf")
    box(12, 28, 84, 20, "2D LiDAR", "#f6f8fa", parent=cV)
    box(102, 28, 84, 20, "IMU", "#f6f8fa", parent=cV)
    box(12, 62, 174, 30, "<b>On-board computer, ROS 2</b><br>SLAM pose, EKF odometry", "#ffffff", "#6c8ebf", parent=cV)
    box(12, 106, 174, 26, "<b>Control node</b>: commands in, serial out", "#ffffff", "#6c8ebf", parent=cV)
    box(12, 146, 118, 20, "Low-level controller", "#ffffff", "#6c8ebf", parent=cV)
    box(136, 146, 50, 20, "RC receiver", "#ffebe9", "#b85450", parent=cV)
    box(12, 182, 70, 20, "Rudder servo", "#f6f8fa", parent=cV)
    box(88, 182, 70, 20, "Propeller", "#f6f8fa", parent=cV)
    for x in (54, 144):
        p.edge([(x, 48), (x, 62)], G, 0.7, arrow=3)
    p.edge([(71, 132), (71, 146)], G, 0.7, arrow=3)
    p.edge([(136, 156), (130, 156)], "#b85450", 0.7, arrow=3)
    p.edge([(47, 166), (47, 182)], G, 0.7, arrow=3)
    p.edge([(110, 166), (110, 182)], G, 0.7, arrow=3)

    # ---- shore
    cS = lane(306, 201, "Shore laptop", "#d5e8d4", "#82b366")
    box(314, 44, 58, 98, "<b>ROS 2 relay</b><br><br>topics to text lines; scan at 2 Hz; commands forwarded", "#ffffff", "#82b366",
        fs=6.4, parent=cS)
    br = p.vertex(380, 28, 119, 152, f"rounded=1;absoluteArcSize=1;arcSize=6;whiteSpace=wrap;html=1;fillColor=#ffffff;"
                  f"strokeColor=#82b366;strokeWidth=0.7;container=1;collapsible=0;verticalAlign=top;fontFamily={FONT};"
                  f"fontSize=7;fontStyle=1;fontColor={INK};spacingTop=1;", "Bridge", parent=cS, container=True)
    box(386, 44, 107, 20, "Perception (Fig. 2)", parent=br)
    box(386, 70, 107, 20, "Observation, 70 values", parent=br)
    box(386, 96, 107, 20, "Deployed policy (SAC)", "#fff2cc", "#d6b656", parent=br)
    box(386, 122, 107, 20, "Command mapping", parent=br)
    box(386, 150, 107, 24, "Safety layer, shadow mode:<br>logged, not sent", "#ffffff", MUT, fs=6.4, dash="3,2", parent=br)
    for y in (64, 90, 116):
        p.edge([(439.5, y), (439.5, y + 6)], G, 0.7, arrow=3)
    p.edge([(372, 54), (386, 54)], G, 0.7, arrow=3)
    p.edge([(386, 132), (372, 132)], G, 0.7, arrow=3)
    box(314, 188, 185, 16, "Logs: every decision, shadow decisions, relay stream, video", "#f6f8fa", fs=6.2, parent=cS)

    # ---- link (after the shore column, so the arrowheads draw on top)
    p.edge([(186, 77), (314, 77)], G, 0.9, arrow=4)
    p.text(250, 72, 6.8, "Wi-Fi, ROS 2 topics", a="middle", b=True, w=100)
    p.text(250, 86, 6.3, "scan, pose, IMU", a="middle", c=MUT, w=100)
    p.edge([(314, 119), (186, 119)], G, 0.9, arrow=4)
    p.text(250, 114, 6.8, "", a="middle", b=True, w=100, html="Wi-Fi, UDP <span style=\"font-family:Courier New\">$CMD</span>")
    p.text(250, 128, 6.3, "rudder, propeller; 2 Hz", a="middle", c=MUT, w=100)
    # wi-fi mark
    arcs = "".join(f'<move x="{12 - r * 0.7071:.3f}" y="{14 - r * 0.7071:.3f}"/><arc rx="{r}" ry="{r}" x-axis-rotation="0" '
                   f'large-arc-flag="0" sweep-flag="1" x="{12 + r * 0.7071:.3f}" y="{14 - r * 0.7071:.3f}"/>' for r in (4, 8, 12))
    wifi = ("shape=stencil(" + compress('<shape w="24" h="16" aspect="variable" strokewidth="inherit"><connections/>'
            '<foreground>' + f'<path>{arcs}</path><stroke/><ellipse x="10.8" y="12.8" w="2.4" h="2.4"/><fillstroke/>'
            '</foreground></shape>') + ");")
    p.shape(250, 40, 24, 16, wifi, "#444444", "#444444", 1.2)

    # ---- people and stops
    actor(170, 222, "Safety person: radio-control override")
    p.edge([(174.5, 221), (174.5, 192), (161, 192), (161, 166)], "#b85450", 0.7, dash="2,1.5", arrow=3)
    actor(330, 222, "Operator: bridge window; stop sends zero commands")
    p.edge([(334.5, 221), (334.5, 212)], G, 0.7, dash="2,1.5")
    return p


def fig_cpa(name, width, own, target, italic):
    """CPA geometry: (a) both vessels at constant velocity, (b) the target's motion relative to the own vessel.

    Drawn from one encounter (metres, y up), so the CPA, the DCPA and the right angle are computed, not placed.
    """
    p = Page(name, width, 232)
    MUT, k = "#57606a", 14.6
    pos, v_os, v_ts = (5.0, 11.0), (0.0, 0.65), (-0.6, -0.15)
    v = (v_ts[0] - v_os[0], v_ts[1] - v_os[1])
    speed = math.hypot(*v)
    tcpa = -(pos[0] * v[0] + pos[1] * v[1]) / speed ** 2
    cpa = (pos[0] + v[0] * tcpa, pos[1] + v[1] * tcpa)
    course = lambda d: math.degrees(math.atan2(d[0], d[1]))
    vec = lambda s: f"<b><i>{s}</i></b>" if italic else f"<b>{s}</b>"  # vectors as each document sets them
    SUB = lambda s, i: f"{vec(s)}<sub><i>{i}</i></sub>" if italic else f"{vec(s)}<sub>{i}</sub>"
    bar = "‖" if italic else "|"  # the norm, as in Eq. (5.1) of the thesis and Eq. (9) of the paper

    def boat(P, q, rot, fill, stroke, faint=False):
        p.shape(*P(q), 10.5, 24, HULL2, fill, stroke, 0.7, rot, extra="opacity=35;" if faint else "")

    def dcpa_line(P, a, b):
        p.edge([P(a), P(b)], INK, 1.3)

    left, gap = (width - 2 * 172 - 40) / 2, 212
    base = 196
    A = lambda q: (left + 62 + q[0] * k, base - q[1] * k)          # panel (a)
    B = lambda q: (left + gap + 74 + q[0] * k, base - q[1] * k)    # panel (b)

    # ---- (a) both vessels move
    os1, ts1 = (0.0, v_os[1] * tcpa), (pos[0] + v_ts[0] * tcpa, pos[1] + v_ts[1] * tcpa)
    p.edge([A((0, 0)), A((0, os1[1] + 1.5))], BLUE, 0.7, dash="3,2")
    end = (ts1[0] + v_ts[0] * 2.2, ts1[1] + v_ts[1] * 2.2)
    p.edge([A(pos), A(end)], RED, 0.7, dash="3,2")
    dcpa_line(A, os1, ts1)
    boat(A, os1, 0, BLUE, BLUEs, True); boat(A, ts1, course(v_ts), RED, REDs, True)
    p.edge([A((0, 0)), A((0, v_os[1] * 4.6))], BLUE, 1.3, arrow=5)
    p.edge([A(pos), A((pos[0] + v_ts[0] * 4.6, pos[1] + v_ts[1] * 4.6))], RED, 1.3, arrow=5)
    boat(A, (0, 0), 0, BLUE, BLUEs); boat(A, pos, course(v_ts), RED, REDs)
    x, y = A((0, 0)); p.text(x + 10, y + 3, 8, own)
    x, y = A((0, v_os[1] * 4.0)); p.text(x + 6, y + 3, 8, "vOS", c=BLUEs, html=SUB("v", "OS"))
    x, y = A(pos); p.text(x, y + 17, 8, target, a="middle")
    x, y = A((pos[0] + v_ts[0] * 3.9, pos[1] + v_ts[1] * 3.9)); p.text(x, y - 7, 8, "vTS", a="middle", c=REDs, html=SUB("v", "TS"))
    x, y = A(((os1[0] + ts1[0]) / 2, (os1[1] + ts1[1]) / 2)); p.text(x - 5, y + 10, 8, "DCPA", a="end", b=True)
    x, y = A(os1); p.text(x + 10, y + 3, 7, "positions at the CPA,", c=MUT); p.text(x + 10, y + 12, 7, "after the time TCPA", c=MUT)

    # ---- (b) motion relative to the own vessel
    far = (cpa[0] + v[0] * 2.6, cpa[1] + v[1] * 2.6)
    tip = 1 - 14 / (k * math.hypot(*pos))  # p ends 14 pt short of the target's centre, clear of its hull and of v
    p.edge([B((0, 0)), B((pos[0] * tip, pos[1] * tip))], MUT, 0.8, dash="1.5,1.5", arrow=4)
    p.edge([B(pos), B(far)], RED, 0.8, dash="3,2", arrow=4)
    p.edge([B(pos), B((pos[0] + v[0] * 3.6, pos[1] + v[1] * 3.6))], RED, 1.3, arrow=5)
    dcpa_line(B, (0, 0), cpa)
    u, n = (v[0] / speed, v[1] / speed), (-cpa[0] / math.hypot(*cpa), -cpa[1] / math.hypot(*cpa))
    s = 0.55  # right-angle mark at the CPA
    p.edge([B((cpa[0] - s * u[0], cpa[1] - s * u[1])), B((cpa[0] + s * (n[0] - u[0]), cpa[1] + s * (n[1] - u[1]))),
            B((cpa[0] + s * n[0], cpa[1] + s * n[1]))], INK, 0.6)
    d = 0.95  # dimension line beside the relative track, on the side away from the own vessel
    q0, q1 = (pos[0] - d * n[0], pos[1] - d * n[1]), (cpa[0] - d * n[0], cpa[1] - d * n[1])
    for a, b in ((pos, q0), (cpa, q1)):
        p.edge([B((a[0] - 0.3 * n[0], a[1] - 0.3 * n[1])), B((b[0] - 0.2 * n[0], b[1] - 0.2 * n[1]))], MUT, 0.5)
    p.edge([B(q0), B(q1)], INK, 0.7, arrow=3.5, start_arrow=3.5)
    boat(B, (0, 0), 0, BLUE, BLUEs); boat(B, pos, course(v_ts), RED, REDs)
    p.ellipse(*B(cpa), 2.6, 2.6, "#ffffff", INK, 1.1)
    x, y = B((0, 0)); p.text(x + 10, y + 3, 8, own)
    x, y = B(pos); p.text(x + 1, y + 18, 8, target)
    x, y = B(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2)); p.text(x - 6, y - 2, 8, f"{bar}v{bar} TCPA", a="end", html=f"{bar}{vec('v')}{bar} <b>TCPA</b>")
    x, y = B((pos[0] + v[0] * 2.6, pos[1] + v[1] * 2.6)); p.text(x - 9, y + 1, 8, "v", c=REDs, w=7, html=vec("v"))
    x, y = B((pos[0] * 0.42, pos[1] * 0.42)); p.text(x + 6, y + 5, 8, "p", c=MUT, w=8, html=vec("p"))
    x, y = B(cpa); p.text(x - 7, y + 1, 8, "CPA", a="end")
    x, y = B((cpa[0] / 2, cpa[1] / 2)); p.text(x - 3, y + 11, 8, "DCPA", a="end", b=True)

    p.text(left + 86, 225, 8.5, "(a) Both vessels moving", a="middle")
    p.text(left + gap + 86, 225, 8.5, f"(b) Motion relative to the {own.lower()}", a="middle")
    return p


def write(path, pages):
    """Write the pages; pages already in the file under the same id are replaced, others kept."""
    blocks = {pid: pg.xml(pid) for pid, pg in pages}
    if os.path.exists(path):
        cur = open(path, encoding="utf-8").read()
        for pid, xml in blocks.items():
            pat = re.compile(r'<diagram name="[^"]*" id="%s">.*?</diagram>' % re.escape(pid), re.S)
            cur = pat.sub(lambda m: xml, cur, count=1) if pat.search(cur) else cur.replace("</mxfile>", xml + "</mxfile>")
        out = cur
    else:
        out = f'<mxfile host="Electron" type="device" compressed="false">{"".join(blocks.values())}</mxfile>\n'
    open(path, "w", encoding="utf-8", newline="\n").write(out)
    print(path, len(out))


PAGES = {"fig1": ("p3fig1", fig1), "fig2": ("p3fig2", fig2), "link": ("p3link", fig_link),
         "cpa": ("p3cpa", lambda: fig_cpa("CPA geometry - Paper 3", 511, "Own ship", "Target", False)),
         "cpa_thesis": ("thcpa", lambda: fig_cpa("CPA geometry - Thesis 5.2", 454, "Own vessel", "Target vessel", True))}

if __name__ == "__main__":
    # python -I tools/paper_schematics_drawio.py <out.drawio> [fig1 fig2 link cpa cpa_thesis]; only the named pages are (re)written
    names = sys.argv[2:] or list(PAGES)
    write(sys.argv[1], [(PAGES[n][0], PAGES[n][1]()) for n in names])
