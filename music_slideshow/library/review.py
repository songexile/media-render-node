"""Review (6.4): HTML sheet sorted by score + local server that applies keep/reject/tag choices."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..discover import overlay as OV
from ..discover.fetch import CandidateStore
from ..discover.queries import QueryStats
from ..discover.score import Scored
from .flags import pick_flags
from .index import Library

PAGE = """<!doctype html><meta charset=utf-8><title>review</title>
<style>
body{{font:14px system-ui;background:#111;color:#ddd;margin:0}}
header{{position:sticky;top:0;background:#222;padding:8px 12px;z-index:5;
display:flex;gap:12px;align-items:center}}
#grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:8px;padding:8px}}
.card{{background:#1c1c1c;border:3px solid #333;padding:4px}}
.card.keep{{border-color:#3c3}} .card.reject{{border-color:#c33;opacity:.45}}
.card img{{width:100%;height:200px;object-fit:contain;background:#000}}
.meta{{font-size:11px;color:#999;word-break:break-all}}
.chip{{display:inline-block;padding:1px 6px;margin:1px;border-radius:9px;
background:#333;cursor:pointer;font-size:11px}}
.chip.on{{background:#27c}} button{{cursor:pointer}}
h2{{padding:0 12px}} .ov{{color:#f80}}
</style>
<header><b>{n} to review</b><span id=count></span>
<button onclick="allKeep()">keep all visible top 50</button>
<button onclick="apply()" style="margin-left:auto">Apply</button></header>
<div id=grid></div>
<script>
const ITEMS={items};const THEMES={themes};
const state={{}};
function render(){{const g=document.getElementById('grid');g.innerHTML='';
ITEMS.forEach(it=>{{const s=state[it.id]||(state[it.id]={{action:null,tags:it.suggested.slice()}});
const d=document.createElement('div');d.className='card '+(s.action||'');
d.innerHTML=`<img loading=lazy src="${{it.src}}">
<div class=meta>${{it.overlay?'<b class=ov>TEXT? </b>':''}}
${{it.bucket||''}} ${{it.p_keep!==undefined?it.p_keep.toFixed(2):''}}
score ${{it.taste.toFixed(3)}} | ${{it.query}}</div>`;
const chips=document.createElement('div');THEMES.forEach(t=>{{const c=document.createElement('span');
c.className='chip'+(s.tags.includes(t)?' on':'');c.textContent=t;
c.onclick=()=>{{s.tags=s.tags.includes(t)?s.tags.filter(x=>x!=t):s.tags.concat(t);render()}};chips.appendChild(c)}});
d.appendChild(chips);
const b=document.createElement('div');
[['keep','Keep (k)'],['reject','Reject (x)']].forEach(([a,l])=>{{const x=document.createElement('button');
x.textContent=l;
x.onclick=()=>{{s.action=(s.action==a?null:a);render()}};b.appendChild(x)}});
d.appendChild(b);g.appendChild(d)}});
const k=Object.values(state).filter(s=>s.action=='keep').length,
r=Object.values(state).filter(s=>s.action=='reject').length;
document.getElementById('count').textContent=` kept ${{k}}, rejected ${{r}}`}}
function allKeep(){{ITEMS.slice(0,50).forEach(it=>{{if(!state[it.id]||!state[it.id].action)
state[it.id]={{action:'keep',tags:it.suggested.slice()}}}});render()}}
async function apply(){{const dec={{}};for(const[id,s]of Object.entries(state))
if(s.action)dec[id]={{action:s.action,tags:s.tags}};
try{{const r=await fetch('/apply',{{method:'POST',body:JSON.stringify(dec)}});alert(await r.text())}}
catch(e){{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(dec)]));
a.download='decisions.json';a.click();
alert('No server; saved decisions.json. Run: python -m music_slideshow review --apply decisions.json')}}}}
render();
</script>"""


def pending_items(store: CandidateStore, scores: list[Scored], triage: dict | None = None) -> list[dict]:
    """Undecided candidates for the HTML sheet; with `triage` ({id: TriageItem}) sorted by p_keep + bucket.

    Overlay drops are never listed; overlay-flagged images are (`overlay: true`, shown as TEXT?)."""
    items = []
    for s in scores:
        c = store.items.get(s.id)
        if not c or c.get("status") or s.reject_reason or OV.is_overlay_drop(c):
            continue
        items.append(
            {
                "id": s.id,
                "src": f"/candidates/{c['file']}",
                "taste": s.taste,
                "suggested": s.suggested,
                "query": c["query"],
                "overlay": OV.is_overlay_flagged(c),
            }
        )
        t = (triage or {}).get(s.id)
        if t:
            items[-1].update(bucket=t.bucket, p_keep=t.p_keep, suggested=t.suggested or s.suggested)
    items.sort(key=lambda i: -i.get("p_keep", i["taste"]))
    return items


def write_sheet(path: Path, items: list[dict], themes: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = json.dumps(items).replace("</", "<\\/")
    path.write_text(PAGE.format(n=len(items), items=safe, themes=json.dumps(themes)), encoding="utf-8")
    return path


OVERRIDABLE_STATUS = "auto_rejected"  # the only status a manual decision may replace (opt-in)


def apply_decisions(
    decisions: dict[str, dict],
    store: CandidateStore,
    scores: list[Scored],
    lib: Library,
    stats: QueryStats,
    embeddings: dict[str, object] | None = None,
    override_auto_rejected: bool = False,
) -> dict[str, int]:
    """Apply {id: {action: keep|reject, tags: [...]}} in bulk. Idempotent per candidate id.

    A candidate that already has a status is skipped. With `override_auto_rejected` (the operator's
    manual opt-in, `review --apply FILE --override-auto-rejected`) a manual keep/reject may replace
    status `auto_rejected`; `kept` / `rejected` are never overwritten, and model-suggested (`auto`)
    decisions never override.
    """
    by_id = {s.id: s for s in scores}
    res = {"kept": 0, "rejected": 0, "skipped": 0, "overridden": 0}
    kept_ids: list[str] = []
    kept_emb: list[Any] = []
    for cid, d in decisions.items():
        c = store.items.get(cid)
        status = c.get("status") if c else None
        overriding = (
            override_auto_rejected
            and status == OVERRIDABLE_STATUS
            and not d.get("auto")
            and d.get("action") in ("keep", "reject")
        )
        if not c or (status and not overriding):
            res["skipped"] += 1
            continue
        if overriding:
            c["status_was"] = status  # audit trail: this manual decision replaced an auto reject
            res["overridden"] += 1
        s = by_id.get(cid)
        taste = s.taste if s else 0.0
        auto = bool(d.get("auto"))  # model-suggested: never counted as the user's taste signal
        if not auto:
            stats.record_shown(c["query"])
        if d.get("action") == "keep":
            tags = d.get("tags") or (s.suggested if s else [])
            lib.add_image(
                store.folder / c["file"],
                cid,
                tags,
                taste,
                {
                    "query": c["query"],
                    "url": c["source_url"],
                    "page_title": c["page_title"],
                    "page_url": c.get("page_url", ""),
                },
                label_source="auto" if auto else "manual",
                flags=pick_flags(s.flags) if s else None,
            )
            c["status"] = "kept"
            if not auto:
                stats.record_kept(c["query"])
            res["kept"] += 1
            if embeddings and cid in embeddings:
                kept_ids.append(cid)
                kept_emb.append(embeddings[cid])
        elif d.get("action") == "reject":
            reason = f"auto_{d.get('reason', 'triage')}" if auto else "manual"
            lib.log_rejection(cid, reason, taste, c["query"], auto=auto)
            c["status"] = "rejected"
            res["rejected"] += 1
        else:
            res["skipped"] += 1
    if kept_ids:
        import numpy as np

        lib.add_embeddings(kept_ids, np.stack(kept_emb))
    lib.save()
    store.save()
    stats.save()
    return res


def serve(sheet_dir: Path, store: CandidateStore, on_apply, open_browser: bool = True, port: int = 0) -> None:
    """Serve the sheet + candidate images on localhost; POST /apply calls on_apply(decisions)."""
    cand_dir = store.folder.resolve()
    sheet_dir = Path(sheet_dir).resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/sheet.html"):
                f = sheet_dir / "sheet.html"
            elif path.startswith("/candidates/"):
                f = cand_dir / Path(path[len("/candidates/") :]).name
            else:
                self.send_error(404)
                return
            if not f.is_file():
                self.send_error(404)
                return
            data = f.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/html" if f.suffix == ".html" else "image/" + f.suffix[1:].replace("jpg", "jpeg"),
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/apply":
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            res = on_apply(json.loads(body or b"{}"))
            msg = f"Applied: kept {res['kept']}, rejected {res['rejected']}. You can close this tab / Ctrl+C."
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(msg.encode())

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"review sheet at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
