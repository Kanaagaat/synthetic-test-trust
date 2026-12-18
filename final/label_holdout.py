"""Draw the boxes of the external web holdout by hand, blind (no model prediction is ever shown).

    python final/label_holdout.py "<path to holdout_web>"      then open http://127.0.0.1:8770

The class of an image comes from the diagnosis written by the source (sources.csv); I only draw where the tumor is.
Rules (the same as for my synthetic twins): one box per tumor, around the whole tumor including its enhancing rim
and a cystic or necrotic center, not the edema; two separate tumors get two boxes. If I cannot see the tumor, or an
arrow/marker on the brain gives away where it is, the image is rejected. no_tumor images are saved without boxes.

Output in the holdout folder: labels/<id>.txt (YOLO: cls cx cy w h, normalized; empty file = no tumor) and
review_log.csv (every decision with time).
Keys: drag = new box, click a box + Backspace = delete it, Enter = save, R = reject, <- / -> = previous / next.
"""
import csv
import json
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOLD = Path(sys.argv[1]).resolve()
CLS = {"glioma": 0, "meningioma": 1, "pituitary": 2, "no_tumor": None}
(HOLD / "labels").mkdir(exist_ok=True)
LOG = HOLD / "review_log.csv"


def rows():
    return list(csv.DictReader(open(HOLD / "sources.csv", encoding="utf-8-sig")))


def decisions():
    last = {}
    if LOG.exists():
        for r in csv.DictReader(open(LOG)):
            last[r["id"]] = r
    return last


def items():
    last, out = decisions(), []
    for r in rows():
        lab = HOLD / "labels" / f"{r['id']}.txt"
        boxes = [list(map(float, l.split()[1:])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        d = last.get(r["id"])
        out.append(dict(id=r["id"], cls=r["class"], plane=r["plane"], sequence=r["sequence"],
                        diagnosis=r["diagnosis_text"], notes=r["notes"], title=r["title_or_figure"],
                        status=(d["decision"] if d else "todo"), reason=(d["reason"] if d else ""), boxes=boxes))
    return out


def file_of(kind, item_id):
    for r in rows():
        if r["id"] == item_id:
            p = (HOLD / r["crop_file" if kind == "crop" else "orig_file"]).resolve()
            if HOLD in p.parents and p.exists():
                return p
    return None


PAGE = r"""<!doctype html><meta charset=utf-8><title>Holdout boxes</title>
<style>body{font:14px system-ui;margin:12px;background:#111;color:#eee}main{display:grid;grid-template-columns:660px 1fr;gap:16px}
canvas{background:#000;cursor:crosshair;max-width:640px}button{font:inherit;padding:6px 10px;margin:2px;border-radius:6px;border:1px solid #555;background:#222;color:#eee;cursor:pointer}
.save{background:#1f6f3a}.rej{background:#7a2323}#ref{max-width:100%;max-height:420px;border:1px solid #444}.muted{color:#aaa}
#list span{display:inline-block;width:118px;font-size:12px;cursor:pointer}.labeled{color:#5fd38d}.rejected{color:#ff7b7b}.cur{text-decoration:underline;font-weight:700}
kbd{border:1px solid #666;border-radius:4px;padding:0 4px;font-size:12px}</style>
<main><section><h3 id=title></h3><canvas id=cv></canvas><div>
<button class=save id=save>Save <kbd>Enter</kbd></button><button id=clear>Clear boxes</button>
<button class=rej data-r="tumor not visible">Reject: can't see tumor <kbd>R</kbd></button>
<button class=rej data-r="arrow or marker on the brain">Reject: arrow/marker</button>
<button class=rej data-r="not a usable MRI slice">Reject: not usable</button></div><div id=msg></div></section>
<aside><div id=info></div><p class=muted>Original figure (for orientation only; arrows there are the authors'):</p><img id=ref>
<p class=muted>Rule: one box per tumor, whole tumor incl. enhancing rim and cystic/necrotic center, not the edema. no_tumor: just Save.</p>
<div id=prog></div><div id=list></div></aside></main>
<script>
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');let it=[],i=0,boxes=[],sel=-1,img=new Image(),drag=null;
const $=id=>document.getElementById(id);
async function load(keep){it=await (await fetch('/api/items')).json();if(!keep){const f=it.findIndex(x=>x.status==='todo');i=f<0?0:f}show()}
function show(){const x=it[i];boxes=x.boxes.map(b=>b.slice());sel=-1;$('title').textContent=`${x.id}  [${x.cls}]  ${i+1}/${it.length}`;
 $('info').innerHTML=`<b>${x.cls}</b> · ${x.plane} · ${x.sequence} · status: <span class=${x.status}>${x.status} ${x.reason}</span><br><span class=muted>diagnosis:</span> ${x.diagnosis}<br><span class=muted>notes:</span> ${x.notes}<br><span class=muted>${x.title}</span>`;
 img=new Image();img.onload=()=>{const s=640/Math.max(img.width,img.height);cv.width=Math.round(img.width*s);cv.height=Math.round(img.height*s);draw()};img.src='/crop/'+x.id;
 $('ref').src='/orig/'+x.id;$('msg').textContent='';list()}
function list(){$('prog').textContent=`done ${it.filter(x=>x.status!=='todo').length} of ${it.length}`;
 $('list').innerHTML=it.map((x,k)=>`<span class="${x.status} ${k===i?'cur':''}" data-k=${k}>${x.id}</span>`).join('');
 [...$('list').children].forEach(s=>s.onclick=()=>{i=+s.dataset.k;show()})}
function R(b){return[(b[0]-b[2]/2)*cv.width,(b[1]-b[3]/2)*cv.height,b[2]*cv.width,b[3]*cv.height]}
function draw(){ctx.drawImage(img,0,0,cv.width,cv.height);boxes.forEach((b,k)=>{ctx.lineWidth=k===sel?4:2;ctx.strokeStyle='#38d26b';ctx.strokeRect(...R(b))});
 if(drag&&drag.w){ctx.strokeStyle='#7fb2ff';ctx.lineWidth=2;ctx.strokeRect(drag.x,drag.y,drag.w,drag.h)}}
function pos(e){const r=cv.getBoundingClientRect();return[(e.clientX-r.left)*cv.width/r.width,(e.clientY-r.top)*cv.height/r.height]}
cv.onmousedown=e=>{const[x,y]=pos(e);drag={x,y,w:0,h:0,x0:x,y0:y}};
cv.onmousemove=e=>{if(!drag)return;const[x,y]=pos(e);drag.x=Math.min(x,drag.x0);drag.y=Math.min(y,drag.y0);drag.w=Math.abs(x-drag.x0);drag.h=Math.abs(y-drag.y0);draw()};
cv.onmouseup=e=>{if(drag&&drag.w>4&&drag.h>4){boxes.push([(drag.x+drag.w/2)/cv.width,(drag.y+drag.h/2)/cv.height,drag.w/cv.width,drag.h/cv.height]);sel=boxes.length-1}
 else if(drag){const x=drag.x0/cv.width,y=drag.y0/cv.height;sel=boxes.findIndex(b=>Math.abs(x-b[0])<=b[2]/2&&Math.abs(y-b[1])<=b[3]/2)}drag=null;draw()};
async function send(decision,reason){const x=it[i];
 if(decision==='save'&&x.cls!=='no_tumor'&&!boxes.length){$('msg').textContent='Draw a box first (or reject).';return}
 if(decision==='save'&&x.cls==='no_tumor'&&boxes.length){$('msg').textContent='no_tumor images have no boxes: Clear first.';return}
 const r=await fetch('/api/save',{method:'POST',body:JSON.stringify({id:x.id,decision,reason:reason||'',boxes})});
 if(!r.ok){$('msg').textContent='ERROR: not saved';return}await load(true);if(i<it.length-1)i++;show();$('msg').textContent='✓ saved '+x.id}
$('save').onclick=()=>send('save');$('clear').onclick=()=>{boxes=[];sel=-1;draw()};
document.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>send('reject',b.dataset.r));
document.onkeydown=e=>{if(e.key==='Enter')send('save');else if(e.key==='r'||e.key==='R')send('reject','tumor not visible');
 else if(e.key==='Backspace'&&sel>=0){boxes.splice(sel,1);sel=-1;draw()}else if(e.key==='ArrowRight'&&i<it.length-1){i++;show()}else if(e.key==='ArrowLeft'&&i>0){i--;show()}};
load(false);
</script>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
        if self.path == "/api/items":
            return self.send(200, json.dumps(items()).encode(), "application/json")
        for kind in ("crop", "orig"):
            if self.path.startswith(f"/{kind}/"):
                p = file_of(kind, self.path.split("/")[-1])
                if p:
                    ctype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                    return self.send(200, p.read_bytes(), ctype)
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/save":
            return self.send(404, b"", "text/plain")
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        row = next((r for r in rows() if r["id"] == req["id"]), None)
        if row is None:
            return self.send(400, b"unknown id", "text/plain")
        lab = HOLD / "labels" / f"{row['id']}.txt"
        n = 0
        if req["decision"] == "save":
            c = CLS[row["class"]]
            lines = [f"{c} " + " ".join(f"{min(max(v, 0.0), 1.0):.6f}" for v in b) for b in req["boxes"]] if c is not None else []
            lab.write_text("\n".join(lines) + ("\n" if lines else ""))
            n = len(lines)
        elif lab.exists():
            lab.unlink()  # a rejected image has no label file
        new = not LOG.exists()
        with open(LOG, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["id", "class", "decision", "n_boxes", "reason", "time"])
            w.writerow([row["id"], row["class"], req["decision"], n, req["reason"], datetime.now().isoformat(timespec="seconds")])
        self.send(200, b"ok", "text/plain")


if __name__ == "__main__":
    print("open http://127.0.0.1:8770  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", 8770), H).serve_forever()
