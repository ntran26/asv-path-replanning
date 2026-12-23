"""template.html + core.js + figs.js + lidar_steps.py + example.json -> index.html (run make_example.py first)."""
import ast, html, json, pathlib, re, subprocess, sys
import numpy as np
import lidar_steps as my
H = pathlib.Path(__file__).resolve().parent
rd = lambda n: (H / n).read_text(encoding="utf-8")
E, src, page = json.loads(rd("example.json")), rd("lidar_steps.py"), rd("template.html")
f7, f8 = E["frames"][7], E["frames"][8]
m = lambda x, n=2: f"{x:.{n}f}".replace("-", "−")
real = [int(v) for v in re.match(r"^\[[\d:.]+\]\[(.*)\]", E["real"]["line"]).group(1).split(",")]
bi = 240
est, o = f8["est"], my.sensor_position(f8["est"]); w = my.to_world(np.array(f8["raw"]), est)
get = lambda f, i: next(t for t in f["tracks"] if t["id"] == i)
s, P = np.array(get(f7, 1)["s"]), np.array(get(f7, 1)["P"]); sm, Pm = my.F @ s, my.F @ P @ my.F.T + my.Q
K, z, sn = Pm @ my.H.T @ np.linalg.inv(my.H @ Pm @ my.H.T + my.R), np.array(f8["clusters"][0]["c"]), get(f8, 1)["s"]
p, v, I = np.array(sn[:2]) - est[:2], np.array(sn[2:]) - f8["v_own"], f8["info"]
row = real[:]; ts = E["real"]["line"][:17]
V = dict(real_excerpt=f"{ts}[{', '.join(map(str, row[:6]))},\n  … beams {bi-3} to {bi+3}: {', '.join(map(str, row[bi-3:bi+4]))},\n  … beams 714 to 719: {', '.join(map(str, row[714:]))}]",
    b_i=bi, b_n=row[bi], b_th=m(bi / 2, 0), b_r=m(row[bi] / 10, 1), real_ret=E["real"]["returned"],
    px=m(est[0]), py=m(est[1]), ph=m(est[2]), ox=m(o[0]), oy=m(o[1]), r24=m(f8["raw"][24]), a24=m(est[2] + 12), q24x=m(w[24][0]), q24y=m(w[24][1]),
    ret=f8["returned"], kept=f8["gated"], rem=f8["returned"] - f8["gated"], p7=m(f8["pooled"][7]), c7=m(f8["lidar"][7]), p15=m(f8["pooled"][15]), c15=m(f8["lidar"][15]),
    zpx=m(f8["clusters"][1]["c"][0]), zpy=m(f8["clusters"][1]["c"][1]), k_x=m(s[0], 3), k_v=m(s[2], 3), k_xm=m(sm[0], 3), k_z=m(z[0], 3), k_in=m(z[0] - sm[0], 3), k_kx=m(K[0, 0]), k_kv=m(K[2, 0]), k_xn=m(sn[0], 3), k_vn=m(sn[2], 3),
    cp=f"{m(p[0])}, {m(p[1])}", cv=f"{m(v[0])}, {m(v[1])}", cpv=m(p @ v), cvv=m(v @ v), T=m(I["tcpa"]), DD=m(I["dcpa"]), dom=m(I["domain"]), al=m(I["alpha"], 0), ct=m(I["ct"], 0))
nodes = {}
for n in ast.parse(src).body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        nodes[n.name] = n
        for q in getattr(n, "body", []):
            if isinstance(q, ast.FunctionDef): nodes[f"{n.name}.{q.name}"] = q
    elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name): nodes[n.targets[0].id] = n
def code(names):
    out = []
    for n in names.split(","):
        a = nodes[n]; t = "\n".join(src.splitlines()[a.lineno - 1:a.end_lineno])
        out.append(re.sub(r"(?m)^ {4}", "", t) if "." in n else t)
    return '<pre>' + html.escape("\n\n".join(out)) + "</pre>"
out = subprocess.run([sys.executable, str(H / "lidar_steps.py")], capture_output=True, text=True, check=True).stdout.strip()
th = {k: v[0] for k, v in E["thresholds"].items()}
data = dict(frames=[{k: f[k] for k in ("true", "est", "target", "v_own")} for f in E["frames"]], panel=E["panel"], person=E["person"], nav=E["nav"], walls=E["walls"], thr=th, real=row, realBeam=bi)
page = re.sub(r"\{\{code:([\w.,]+)\}\}", lambda k: code(k[1]), page)
for k, x in V.items(): page = page.replace("{{%s}}" % k, str(x))
page = (page.replace("{{output}}", html.escape(out)).replace("{{nlines}}", str(len(src.splitlines()))).replace("{{script}}", html.escape(src))
        .replace("{{core}}", rd("core.js")).replace("{{figs}}", rd("figs.js")).replace("{{data}}", json.dumps(data, separators=(",", ":"))))
assert "{{" not in re.sub(r"<script>.*</script>|<pre.*?</pre>|\\\[.*?\\\]", "", page, flags=re.S), re.findall(r"\{\{\w+\}\}", page)
(H / "index.html").write_text(page, encoding="utf-8", newline="\n"); print(len(page), V)
