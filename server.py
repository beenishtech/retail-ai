"""Web version for Vercel (FastAPI). The Streamlit app (app.py) stays for local use."""
import functools, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path("/tmp/retail_ai")               # Vercel allows writing only under /tmp
os.environ["HOME"] = "/tmp"                 # embedding model and matplotlib caches go here
for folder in ("data", "docs"):
    shutil.copytree(ROOT / folder, WORK / folder, dirs_exist_ok=True)
sys.path.insert(0, str(ROOT))
os.chdir(WORK)

# Public site uses no API quota unless you explicitly set ALLOW_LLM=1
if os.getenv("ALLOW_LLM") != "1":
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("GROQ_API_KEY", None)

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from agents import ManagerAgent, EXAMPLES

app = FastAPI(title="Retail AI Agents")

@functools.lru_cache
def manager():
    return ManagerAgent()

@app.get("/api/ask")
def ask(q: str = Query(min_length=2, max_length=300)):
    return {"steps": [{"agent": n, "answer": a} for n, a in manager().handle(q)]}

@app.get("/api/charts")
def charts():
    manager()
    return sorted((p.name for p in (WORK / "outputs/charts").glob("*.png")), key=lambda n: int(n.split("_")[0]))

@app.get("/charts/{name}")
def chart(name: str):
    if name not in charts():
        raise HTTPException(404)
    return FileResponse(WORK / "outputs/charts" / name)

@app.get("/predictions.csv")
def predictions():
    manager()
    return FileResponse(WORK / "outputs/predictions.csv", filename="predictions.csv")

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Retail AI Agents</title>
<style>body{font-family:system-ui;max-width:900px;margin:auto;padding:16px;background:#f6f7f9;color:#1c2430}
input,select,button{font:inherit;padding:10px;width:100%;box-sizing:border-box;margin:4px 0}
button{background:#2a6f97;color:#fff;border:0;border-radius:6px}
pre{background:#fff;padding:12px;border-radius:6px;overflow-x:auto;white-space:pre-wrap}img{max-width:100%}</style>
<h1>Retail Multi-Agent AI System</h1>
<select id="s"><option value="">Example questions</option>__OPTIONS__</select>
<input id="q" placeholder="Or type your own question in English"><button id="b">Ask</button>
<div id="out"></div><p><a href="/predictions.csv">Download predictions.csv</a></p>
<button id="c">Show charts</button><div id="g"></div>
<script>
const $=i=>document.getElementById(i), add=(p,t,x)=>{const e=document.createElement(t);e.textContent=x;p.append(e);return e};
$("s").onchange=()=>$("q").value=$("s").value;
$("b").onclick=async()=>{const q=$("q").value.trim();if(q.length<2)return;
 $("out").textContent="Agents working... (first request can take a minute)";
 try{const r=await fetch("/api/ask?q="+encodeURIComponent(q));if(!r.ok)throw Error(r.status);
  const d=await r.json();$("out").textContent="";
  d.steps.forEach(s=>{add($("out"),"h3",s.agent);add($("out"),"pre",s.answer)})}
 catch(e){$("out").textContent="Request failed ("+e.message+"). Please try again."}};
$("c").onclick=async()=>{$("g").textContent="Loading...";const n=await(await fetch("/api/charts")).json();
 $("g").textContent="";n.forEach(f=>{const i=add($("g"),"img","");i.src="/charts/"+f;i.alt=f})};
</script></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    from html import escape
    return PAGE.replace("__OPTIONS__", "".join(f"<option>{escape(x)}</option>" for x in EXAMPLES))
