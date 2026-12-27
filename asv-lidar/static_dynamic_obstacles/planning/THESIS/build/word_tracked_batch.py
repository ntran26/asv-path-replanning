"""Tracked edits by paragraph index, also inside earlier insertions and across equations.
python tw.py BUILD_DIR EDITS.json IN.docx OUT.docx [AUTHOR]
edits: {"p":i,"old":..,"new":..}  ("¤" in old = one equation; $latex$ in new)
       {"p":i,"from":..,"to":..,"new":..}  the span from..to inclusive
       {"p":i,"delpara":true}   {"p":i,"delrow":true}   {"p":i,"addrow":[cells],"model":j}  row after the row holding p"""
import sys,json,zipfile
from copy import deepcopy
from pathlib import Path
sys.path.insert(0,sys.argv[1]); import word_tracked_edit as w
from lxml import etree
q,mq=w.q,w.mq; AUTH=sys.argv[5] if len(sys.argv)>5 else 'Thesis corrections'
edits=json.load(open(sys.argv[2],encoding='utf-8'))
z=zipfile.ZipFile(sys.argv[3]); infos=z.infolist(); items={i.filename:z.read(i.filename) for i in infos}
root=etree.fromstring(items['word/document.xml']); tr=w.Tracker(root,AUTH)
P=list(root.iter(q('p')))
# all equations converted by one pandoc call
import pypandoc,tempfile
texts=[t for e in edits for t in ([e.get('new','')]+list(e.get('addrow',[])))]
tex=sorted({m for t in texts if t for m in w.MATH.findall(t)}); cache={}
if tex:
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'m.docx'; pypandoc.convert_text('\n\n'.join(f'${t}$' for t in tex),'docx',format='markdown',outputfile=str(f))
        with zipfile.ZipFile(f) as zz: rr=etree.fromstring(zz.read('word/document.xml'))
    oms=[p.findall('.//'+mq('oMath')) for p in rr.iter(q('p'))]; oms=[o for o in oms if o]
    assert len(oms)==len(tex) and all(len(o)==1 for o in oms),(len(oms),len(tex))
    cache=dict(zip(tex,(o[0] for o in oms)))
w.convert_math=lambda t: deepcopy(cache[t])
def deleted_math(om):
    rs=list(om.iter(mq('r'))); return bool(rs) and all(r.getparent().tag==q('del') for r in rs)
def parts(p):
    out=[]
    for c in p:
        for e in ([c] if c.tag!=q('ins') else list(c)):
            if e.tag==q('r'): out.append(e)
            elif e.tag==mq('oMath') and not deleted_math(e): out.append(e)
    return out
def tx(e): 
    if e.tag==mq('oMath'): return '¤'
    t=w.run_text(e); return '\0' if t is None else t
def own(e):
    """inserted by an unaccepted change of this author"""
    if e.getparent().tag==q('ins'): assert e.getparent().get(q('author'))==AUTH,'other author'; return True
    if e.tag==mq('oMath'):
        rs=list(e.iter(mq('r'))); return bool(rs) and all(r.getparent().tag==q('ins') and r.getparent().get(q('author'))==AUTH for r in rs)
    return False
def remove(e):
    par=e.getparent()
    if own(e):
        par.remove(e)
        if par.tag==q('ins') and len(par)==0: par.getparent().remove(par)
    elif e.tag==mq('oMath'): w.mark_math(e,tr,'del')
    else:
        d=tr.wrap('del'); e.addprevious(d); d.append(e)
        for t in e.findall(q('t')): t.tag=q('delText'); t.set('{%s}space'%w.XML_NS,'preserve')
def insert(anchor,model,text):
    new=w.new_content(model,text,'keep',None)
    if anchor.getparent().tag==q('ins'):
        for n in reversed(new): anchor.addnext(n)
    else: w.place(anchor,new,tr)
def replace(p,a,b,new,n):
    for cut in (a,b):
        pos=0
        for r in parts(p):
            t=tx(r)
            if pos<cut<pos+len(t):
                r2=deepcopy(r); w.set_text(r,t[:cut-pos]); w.set_text(r2,t[cut-pos:]); r.addnext(r2); break
            pos+=len(t)
    pos=0; sel=[]; prev=None
    for r in parts(p):
        t=tx(r)
        if a<=pos and pos+len(t)<=b and t: sel.append(r)
        pos+=len(t)
    assert sel,n
    model=next((r for r in sel if r.tag==q('r')),None)
    if model is None: model=next(r for r in parts(p) if r.tag==q('r'))
    if new: insert(sel[-1],model,new)
    for r in sel: remove(r)
def markpara(p,kind='del'):
    ppr=p.find(q('pPr'))
    if ppr is None: ppr=etree.Element(q('pPr')); p.insert(0,ppr)
    rpr=ppr.find(q('rPr'))
    if rpr is None:
        rpr=etree.Element(q('rPr')); s=[c for c in ppr if c.tag in(q('sectPr'),q('pPrChange'))]
        s[0].addprevious(rpr) if s else ppr.append(rpr)
    m=tr.wrap(kind); rpr.insert(1 if rpr.find(q('ins')) is not None else 0,m)
def rowof(p):
    while p.tag!=q('tr'): p=p.getparent()
    return p
for n,e in enumerate(edits,1):
    p=P[e['p']]
    if e.get('delpara'):
        for r in parts(p): remove(r)
        markpara(p); continue
    if e.get('delrow') or e.get('addrow'):
        row=rowof(p)
        if e.get('addrow'):
            new=deepcopy(rowof(P[e['model']]) if 'model' in e else row)
            cells=new.findall(q('tc')); assert len(cells)==len(e['addrow'])
            for tc,text in zip(cells,e['addrow']):
                ps=tc.findall(q('p')); [tc.remove(x) for x in ps[1:]]; cp=ps[0]
                runs=[r for r in cp.iter(q('r'))]; model=deepcopy(next((r for r in runs if r.find(q('t')) is not None),runs[0]) if runs else None)
                for c in list(cp):
                    if c.tag!=q('pPr'): cp.remove(c)
                ppr=cp.find(q('pPr'))
                if ppr is not None and ppr.find(q('rPr')) is not None:
                    for c in list(ppr.find(q('rPr'))):
                        if c.tag in (q('ins'),q('del')): ppr.find(q('rPr')).remove(c)
                a=etree.SubElement(cp,q('r')); w.place(a,w.new_content(model,text,'keep'),tr); cp.remove(a); markpara(cp,'ins')
            trpr=new.find(q('trPr'))
            if trpr is None:
                trpr=etree.Element(q('trPr')); k=[c for c in new if c.tag in (q('tblPrEx'),)]
                k[0].addnext(trpr) if k else new.insert(0,trpr)
            for c in list(trpr):
                if c.tag in (q('ins'),q('del')): trpr.remove(c)
            trpr.append(tr.wrap('ins')); row.addnext(new)
        else:
            trpr=row.find(q('trPr'))
            if trpr is not None and trpr.find(q('ins')) is not None: row.getparent().remove(row); continue
            if trpr is None: trpr=etree.Element(q('trPr')); row.insert(0,trpr)
            trpr.append(tr.wrap('del'))
            for cp in row.iter(q('p')):
                for r in parts(cp): remove(r)
                markpara(cp)
        continue
    if 'strip' in e:
        while True:
            s=''.join(map(tx,parts(p)))
            if e['strip'] not in s: break
            a=s.index(e['strip']); replace(p,a,a+len(e['strip']),' ',n)
        continue
    s=''.join(map(tx,parts(p)))
    if 'from' in e:
        assert s.count(e['from'])==1,(n,'from',s.count(e['from']),e['from']); a=s.index(e['from'])
        j=s.find(e['to'],a); assert j>=0,(n,'to',e['to'],s[a:a+300]); b=j+len(e['to'])
    else:
        k=s.count(e['old']); assert k==1 or (k and 'nth' in e),(n,k,e['old'],s[:200])
        a=-1
        for _ in range(e.get('nth',1)): a=s.index(e['old'],a+1)
        b=a+len(e['old'])
    replace(p,a,b,e['new'],n)
print(len(edits),'edits')
items['word/document.xml']=etree.tostring(root,xml_declaration=True,encoding='UTF-8',standalone=True)
with zipfile.ZipFile(sys.argv[4],'w',zipfile.ZIP_DEFLATED) as zz:
    for i in infos:
        if not i.filename.endswith('/'): zz.writestr(i,items[i.filename])
