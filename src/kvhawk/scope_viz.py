"""kvhawk scope: offline 'Repo Brain Scan' HTML visualizer (stdlib only)."""
from __future__ import annotations

import ast
import json
import os
import re
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".kvhawk", ".venv", "venv", ".tox", "dist", "build", ".mypy_cache", ".pytest_cache"}
EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".h", ".cpp", ".rb", ".md", ".lean"}
MAX_BYTES = 400_000
_JS_IMP = re.compile(r"""(?:from|require\(|import)\s*['"]([^'"]+)['"]""")
_SYM = re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|func)\s+([A-Za-z_]\w*)", re.M)


def _version() -> str:
    try:
        from kvhawk import __version__
        return str(__version__)
    except Exception:
        return "2.7.0"


def _walk(root: Path, max_files: int) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for dp, dns, fns in os.walk(root, followlinks=False):
        real = os.path.realpath(dp)
        if real in seen:
            dns[:] = []
            continue
        seen.add(real)
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not os.path.islink(os.path.join(dp, d)))
        for fn in sorted(fns):
            p = Path(dp) / fn
            if p.suffix in EXTS and not p.is_symlink():
                out.append(p)
                if len(out) >= max_files:
                    return out
    return out


def _read(p: Path) -> str | None:
    try:
        if p.stat().st_size > MAX_BYTES:
            return None
        b = p.read_bytes()
        if b"\0" in b[:2048]:
            return None
        return b.decode("utf-8", errors="replace")
    except OSError:
        return None


def collect_scope_graph(project_dir: str | Path = ".", *, max_files: int = 120) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(project_dir).resolve()
    files = _walk(root, max_files) if root.is_dir() else []
    infos: dict[str, dict[str, Any]] = {}
    imports: dict[str, list[str]] = {}
    for p in files:
        txt = _read(p)
        if txt is None:
            continue
        rel = p.relative_to(root).as_posix()
        syms = _SYM.findall(txt)
        raw: list[str] = []
        if p.suffix == ".py":
            try:
                tree = ast.parse(txt)
                for n in ast.walk(tree):
                    if isinstance(n, ast.Import):
                        raw += [a.name for a in n.names]
                    elif isinstance(n, ast.ImportFrom):
                        base = n.module or ""
                        raw.append(base)
                        raw += [f"{base}.{a.name}" if base else a.name for a in n.names]
            except (SyntaxError, ValueError):
                pass
        else:
            raw = _JS_IMP.findall(txt)
        parts = rel.split("/")
        cont = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] if len(parts) == 2 else ".")
        name = parts[-1].lower()
        infos[rel] = {
            "id": rel, "path": rel, "continent": cont,
            "tokens_est": max(1, len(txt) // 4),
            "n_chunks": max(1, len(syms)),
            "symbols": list(dict.fromkeys(syms))[:12],
            "is_test": "tests" in parts[:-1] or "test" in parts[:-1] or name.startswith("test_") or name.endswith("_test.py") or ".test." in name,
            "blast_radius": 0,
        }
        imports[rel] = raw
    # module index
    idx: dict[str, str] = {}
    for rel in infos:
        stem = rel.rsplit(".", 1)[0]
        mod = stem.replace("/", ".")
        for pre in ("", "src."):
            if mod.startswith(pre) and pre:
                idx.setdefault(mod[len(pre):], rel)
        idx.setdefault(mod, rel)
        if mod.endswith(".__init__"):
            idx.setdefault(mod[:-9], rel)
    edges: list[dict[str, str]] = []
    es: set[tuple[str, str]] = set()
    for src, raws in imports.items():
        sdir = os.path.dirname(src)
        for r in raws:
            dst = None
            if r.startswith("."):
                cand = os.path.normpath(os.path.join(sdir, r)).replace("\\", "/")
                for ext in (".js", ".ts", ".tsx", ".jsx", ".py", "/index.js", "/index.ts"):
                    if cand + ext in infos:
                        dst = cand + ext
                        break
                if cand in infos:
                    dst = cand
            else:
                dst = idx.get(r)
            if dst and dst != src and (src, dst) not in es:
                es.add((src, dst))
                edges.append({"src": src, "dst": dst, "kind": "import"})
    rev: dict[str, set[str]] = {k: set() for k in infos}
    fwd: dict[str, set[str]] = {k: set() for k in infos}
    for e in edges:
        rev[e["dst"]].add(e["src"])
        fwd[e["src"]].add(e["dst"])

    def trans(start: str) -> set[str]:
        seen: set[str] = set()
        st = [start]
        while st:
            for q in rev[st.pop()]:
                if q not in seen and q != start:
                    seen.add(q)
                    st.append(q)
        return seen

    for k in infos:
        infos[k]["blast_radius"] = len(trans(k))
    total = sum(n["tokens_est"] for n in infos.values())
    xray: dict[str, Any] = {"focus_file": None, "focus_symbol": None, "brief_files": [],
                            "brief_tokens_est": 0, "total_repo_tokens_est": total, "saved_pct": 0.0}
    if infos:
        focus = max(infos, key=lambda k: (len(rev[k]) + len(fwd[k]), k))
        bf = [focus] + sorted(fwd[focus] | rev[focus])
        btok = sum(min(infos[f]["tokens_est"], 400 if f != focus else 1200) for f in bf)
        btok = min(btok, total)
        xray.update({
            "focus_file": focus,
            "focus_symbol": (infos[focus]["symbols"] or [focus])[0],
            "brief_files": bf, "brief_tokens_est": btok,
            "saved_pct": round(100.0 * (1 - btok / total), 1) if total else 0.0,
        })
    conts = sorted({n["continent"] for n in infos.values()})
    return {
        "nodes": list(infos.values()), "edges": edges, "xray_sample": xray,
        "summary": {
            "repo_name": root.name, "total_files": len(infos),
            "total_chunks": sum(n["n_chunks"] for n in infos.values()),
            "total_tokens_est": total, "total_edges": len(edges), "continents": conts,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1), "version": _version(),
        },
    }


_TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>KVHawk Scope</title>
<style>
html,body{margin:0;height:100%;background:#090d16;color:#e2e8f0;font:13px ui-monospace,monospace;overflow:hidden}
canvas{position:absolute;inset:0}
#bar{position:absolute;top:0;left:0;right:0;padding:8px 12px;background:#0d1322cc;display:flex;gap:8px;align-items:center;z-index:2;border-bottom:1px solid #1e293b}
#bar b{color:#38bdf8}input,button{background:#0f172a;color:#e2e8f0;border:1px solid #334155;padding:5px 8px;border-radius:4px;font:inherit}
button:hover,button.on{border-color:#34d399;color:#34d399}
#hud{position:absolute;top:46px;left:50%;transform:translateX(-50%);background:#052e1fdd;border:1px solid #34d399;color:#34d399;padding:8px 16px;border-radius:6px;display:none;z-index:2}
#side{position:absolute;top:46px;right:0;width:300px;bottom:28px;background:#0d1322ee;border-left:1px solid #1e293b;padding:10px;overflow:auto;z-index:2;display:none}
#tip{position:absolute;pointer-events:none;background:#0f172a;border:1px solid #38bdf8;padding:4px 8px;border-radius:4px;display:none;z-index:3}
#foot{position:absolute;bottom:0;left:0;right:0;text-align:center;color:#64748b;padding:6px;z-index:2}
h3{color:#38bdf8;margin:4px 0;word-break:break-all}.a{color:#fbbf24}.e{color:#34d399}.r{color:#fb7185}
</style></head><body>
<div id="bar"><b>KVHawk Scope</b><span id="sum"></span><input id="q" placeholder="filter path / symbol"><button id="xr">Token Burn X-Ray</button><button id="rs">Reset</button></div>
<div id="hud"></div><div id="side"></div><div id="tip"></div><canvas id="c"></canvas>
<div id="foot">__FOOT__</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
var G=JSON.parse(document.getElementById('data').textContent);
var cv=document.getElementById('c'),cx=cv.getContext('2d'),W,H;
var N=G.nodes,E=G.edges,byId={};
var pal=['#38bdf8','#34d399','#fbbf24','#fb7185','#a78bfa','#f472b6','#2dd4bf','#fb923c'];
var cm={};G.summary.continents.forEach(function(c,i){cm[c]=pal[i%pal.length]});
function rs(){W=cv.width=innerWidth;H=cv.height=innerHeight}rs();addEventListener('resize',function(){rs();draw()});
var K=G.summary.continents.length||1,cc={};
G.summary.continents.forEach(function(c,i){var a=2*Math.PI*i/K,R=Math.min(W,H)*(K>1?0.28:0);cc[c]=[W/2+R*Math.cos(a),H/2+R*Math.sin(a)]});
N.forEach(function(n,i){byId[n.id]=n;var c=cc[n.continent];var a=i*2.399,r=14*Math.sqrt(i%40+1)+8;n.x=c[0]+r*Math.cos(a);n.y=c[1]+r*Math.sin(a);n.vx=0;n.vy=0;n.r=3+Math.min(14,Math.sqrt(n.tokens_est)/6)});
var fw={},rv={};N.forEach(function(n){fw[n.id]=[];rv[n.id]=[]});
E.forEach(function(e){fw[e.src].push(e.dst);rv[e.dst].push(e.src)});
for(var it=0;it<80;it++){
 for(var i=0;i<N.length;i++){var a=N[i],c=cc[a.continent];a.vx+=(c[0]-a.x)*0.01;a.vy+=(c[1]-a.y)*0.01;
  for(var j=i+1;j<N.length;j++){var b=N[j],dx=a.x-b.x,dy=a.y-b.y,d=dx*dx+dy*dy+1;if(d<6000){var f=40/d;a.vx+=dx*f;a.vy+=dy*f;b.vx-=dx*f;b.vy-=dy*f}}}
 E.forEach(function(e){var a=byId[e.src],b=byId[e.dst],dx=b.x-a.x,dy=b.y-a.y;a.vx+=dx*0.004;a.vy+=dy*0.004;b.vx-=dx*0.004;b.vy-=dy*0.004});
 N.forEach(function(n){n.x+=n.vx*0.5;n.y+=n.vy*0.5;n.vx*=0.6;n.vy*=0.6});}
var Z=1,PX=0,PY=0,sel=null,blast={},xray=false,flt='',hov=null;
var bf={};G.xray_sample.brief_files.forEach(function(f){bf[f]=1});
function trans(s){var o={},st=[s];while(st.length){rv[st.pop()].forEach(function(q){if(!o[q]&&q!==s){o[q]=1;st.push(q)}})}return o}
function match(n){return !flt||n.path.toLowerCase().indexOf(flt)>=0||n.symbols.some(function(s){return s.toLowerCase().indexOf(flt)>=0})}
function draw(){cx.setTransform(1,0,0,1,0,0);cx.clearRect(0,0,W,H);cx.setTransform(Z,0,0,Z,PX,PY);
 E.forEach(function(e){var a=byId[e.src],b=byId[e.dst],hot=sel&&(blast[e.src]||e.src===sel)&&(blast[e.dst]||e.dst===sel);
  cx.globalAlpha=xray?(bf[e.src]&&bf[e.dst]?0.9:0.02):(sel?(hot?0.9:0.05):0.18);cx.strokeStyle=hot?'#fbbf24':(xray?'#34d399':'#38bdf8');cx.lineWidth=hot?1.6:0.7;
  cx.beginPath();cx.moveTo(a.x,a.y);cx.lineTo(b.x,b.y);cx.stroke()});
 N.forEach(function(n){var al=1,col=cm[n.continent],gl=0;
  if(xray){if(bf[n.id]){col='#34d399';gl=18}else al=0.04}
  else if(sel){if(n.id===sel){col='#38bdf8';gl=20}else if(blast[n.id]){col=n.is_test?'#34d399':'#fbbf24';gl=14}else al=0.1}
  if(!match(n))al=Math.min(al,0.05);
  cx.globalAlpha=al;cx.shadowBlur=gl;cx.shadowColor=col;cx.fillStyle=col;cx.beginPath();cx.arc(n.x,n.y,n.r,0,7);cx.fill();
  if(n.is_test){cx.strokeStyle='#e2e8f0';cx.lineWidth=0.8;cx.stroke()}cx.shadowBlur=0});
 cx.globalAlpha=0.7;cx.fillStyle='#94a3b8';cx.font='11px monospace';
 G.summary.continents.forEach(function(c){cx.fillText(c,cc[c][0]-20,cc[c][1]-60)});cx.globalAlpha=1}
function pick(ev){var x=(ev.clientX-PX)/Z,y=(ev.clientY-PY)/Z,best=null;N.forEach(function(n){var d=Math.hypot(n.x-x,n.y-y);if(d<=n.r+3)best=n});return best}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function panel(n){var s=document.getElementById('side');if(!n){s.style.display='none';return}
 var t=Object.keys(blast).filter(function(k){return byId[k].is_test});
 s.style.display='block';s.innerHTML='<h3>'+esc(n.path)+'</h3>tokens: '+n.tokens_est+' · chunks: '+n.n_chunks+' · blast: <span class=a>'+n.blast_radius+'</span><p>Symbols<br>'+n.symbols.map(esc).join('<br>')+'</p><p class=a>Callers<br>'+(rv[n.id].map(esc).join('<br>')||'-')+'</p><p class=e>Callees<br>'+(fw[n.id].map(esc).join('<br>')||'-')+'</p><p class=e>Affected tests<br>'+(t.map(esc).join('<br>')||'-')+'</p>'}
var drag=null,moved=0;
cv.onmousedown=function(e){drag=[e.clientX-PX,e.clientY-PY];moved=0};
addEventListener('mouseup',function(){drag=null});
cv.onmousemove=function(e){var tp=document.getElementById('tip');
 if(drag){PX=e.clientX-drag[0];PY=e.clientY-drag[1];moved=1;draw();return}
 hov=pick(e);if(hov){tp.style.display='block';tp.style.left=e.clientX+12+'px';tp.style.top=e.clientY+12+'px';tp.textContent=hov.path+' · '+hov.tokens_est+' tok'}else tp.style.display='none'};
cv.onclick=function(e){if(moved)return;var n=pick(e);sel=n?n.id:null;blast=n?trans(n.id):{};panel(n);draw()};
cv.onwheel=function(e){e.preventDefault();var f=e.deltaY<0?1.12:0.89;PX=e.clientX-(e.clientX-PX)*f;PY=e.clientY-(e.clientY-PY)*f;Z*=f;draw()};
document.getElementById('q').oninput=function(){flt=this.value.toLowerCase();draw()};
document.getElementById('rs').onclick=function(){Z=1;PX=PY=0;sel=null;blast={};xray=false;flt='';document.getElementById('q').value='';document.getElementById('hud').style.display='none';document.getElementById('xr').className='';panel(null);draw()};
document.getElementById('xr').onclick=function(){xray=!xray;this.className=xray?'on':'';var h=document.getElementById('hud'),x=G.xray_sample;
 h.style.display=xray?'block':'none';h.textContent='KVHawk read '+x.brief_tokens_est+' tok vs '+x.total_repo_tokens_est+' tok full repo = '+x.saved_pct+'% saved';draw()};
var S=G.summary;document.getElementById('sum').textContent=S.repo_name+' · '+S.total_files+' files · '+S.total_edges+' edges · '+S.total_tokens_est+' tok';
draw();
})();
</script></body></html>"""


def render_scope_html(graph: dict[str, Any]) -> str:
    data = json.dumps(graph, ensure_ascii=True).replace("</", "<\\/").replace("<!--", "<\\!--")
    ver = str(graph.get("summary", {}).get("version", _version()))
    foot = f"KVHawk v{ver} · Zero-PyTorch AST Brain Scan · github.com/barrhawk/kvhawk"
    return _TEMPLATE.replace("__FOOT__", foot).replace("__DATA__", data)


def run_scope(project_dir: str | Path = ".", *, out_path: str | Path | None = None, max_files: int = 120,
              open_browser: bool = False, json_out: bool = False) -> dict[str, Any]:
    g = collect_scope_graph(project_dir, max_files=max_files)
    page = render_scope_html(g)
    target = Path(out_path) if out_path else Path(project_dir) / ".kvhawk" / "kvhawk_scope.html"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
    except OSError:
        fd, tmp = tempfile.mkstemp(suffix=".html", prefix="kvhawk_scope_")
        os.close(fd)
        target = Path(tmp)
        target.write_text(page, encoding="utf-8")
    if open_browser:
        webbrowser.open(target.resolve().as_uri())
    res: dict[str, Any] = {"ok": True, "out_path": str(target), "summary": g["summary"]}
    if json_out:
        res["graph"] = g
    return res
