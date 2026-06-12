"""Local web UI: manage enrolled users, tweak thresholds, process videos, preview results.

Zero dependencies beyond the core package (Python stdlib HTTP server).
Launch with:  blur ui   →  http://localhost:7860

Everything stays on your machine; the server binds to localhost only.
"""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
OUTPUT_DIR = "ui_outputs"


class AppState:
    def __init__(self, db_path: str, root: Path) -> None:
        self.db_path = db_path
        self.root = root.resolve()
        self.out_dir = self.root / OUTPUT_DIR
        self.out_dir.mkdir(exist_ok=True)
        self.jobs: dict[int, dict] = {}
        self.next_job_id = 1
        self.lock = threading.Lock()
        self._detector = None
        self._detector_kind: str | None = None

    def store(self):
        from .storage import SQLiteUserStore

        return SQLiteUserStore(self.db_path)

    def detector(self, kind: str):
        with self.lock:
            if self._detector_kind != kind:
                from .detection import make_detector

                self._detector = make_detector(kind)
                self._detector_kind = kind
            return self._detector

    def safe_path(self, rel: str) -> Path | None:
        """Resolve a path relative to project root; refuse anything outside it."""
        p = (self.root / rel).resolve()
        if self.root in p.parents or p == self.root:
            return p
        return None

    def list_media(self) -> dict:
        images, videos = [], []
        seen = set()
        for folder in [self.root / "testdata", self.out_dir, self.root]:
            if not folder.is_dir():
                continue
            for f in sorted(folder.iterdir()):
                if not f.is_file() or f in seen:
                    continue
                seen.add(f)
                rel = str(f.relative_to(self.root))
                if f.suffix.lower() in IMAGE_EXTS:
                    images.append(rel)
                elif f.suffix.lower() in VIDEO_EXTS:
                    videos.append(rel)
        return {"images": images, "videos": videos}


def _run_job(state: AppState, job: dict) -> None:
    try:
        from .decision import DecisionConfig
        from .matching import Matcher
        from .pipeline import BlurPipeline

        params = job["params"]
        config = DecisionConfig(
            match_threshold=params["threshold"], clear_streak=params["streak"]
        )
        detector = state.detector(params["detector"])
        matcher = Matcher(state.store())
        pipeline = BlurPipeline(
            detector=detector,
            matcher=matcher,
            decision_config=config,
            debug=params["debug"],
        )

        def on_progress(frame: int, total: int) -> None:
            job["frame"], job["total"] = frame, total

        in_path = state.root / params["input"]
        out_path = state.root / job["output"]
        stats = pipeline.process_video(in_path, out_path, on_progress=on_progress)

        from .encode import reencode_h264

        job["frame"] = job.get("total") or job["frame"]  # show full bar while encoding
        reencode_h264(out_path)
        job["stats"] = {
            "frames": stats.frames,
            "blurred": stats.total_blurred,
            "cleared": stats.total_cleared,
            "similarity": stats.similarity_summary(),
        }
        job["status"] = "done"
    except Exception as e:  # surface everything to the UI
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    server_version = "blur-ui"

    @property
    def state(self) -> AppState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # quieter logs
        pass

    # ---------- helpers ----------

    def _json(self, obj, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length))

    def _serve_file(self, path: Path) -> None:
        import mimetypes

        if not path.is_file():
            self._json({"error": "not found"}, 404)
            return
        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        length = end - start + 1
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    # ---------- routes ----------

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        if path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/users":
            self._json(self._users_payload())
        elif path == "/api/files":
            self._json(self.state.list_media())
        elif path == "/api/jobs":
            self._json(sorted(self.state.jobs.values(), key=lambda j: -j["id"]))
        elif path == "/file":
            params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            from urllib.parse import unquote

            rel = unquote(params.get("p", ""))
            safe = self.state.safe_path(rel)
            if safe is None:
                self._json({"error": "forbidden"}, 403)
            else:
                self._serve_file(safe)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        try:
            body = self._read_body()
            if self.path == "/api/users/toggle":
                self._toggle_user(body)
            elif self.path == "/api/users/delete":
                store = self.state.store()
                store.delete_user(body["user_id"])
                self._json(self._users_payload())
            elif self.path == "/api/enroll":
                self._enroll(body)
            elif self.path == "/api/process":
                self._start_job(body)
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    # ---------- handlers ----------

    def _users_payload(self) -> dict:
        import sqlite3

        store = self.state.store()
        conn = sqlite3.connect(self.state.db_path)
        ids = [r[0] for r in conn.execute("SELECT user_id FROM users ORDER BY user_id")]
        conn.close()
        users = []
        for uid in ids:
            u = store.get_user(uid)
            if u:
                users.append(
                    {"user_id": u.user_id, "opted_in": u.opted_in, "embeddings": len(u.embeddings)}
                )
        return {"users": users, "db": self.state.db_path}

    def _toggle_user(self, body: dict) -> None:
        store = self.state.store()
        user = store.get_user(body["user_id"])
        if user is None:
            self._json({"error": "unknown user"}, 404)
            return
        store.upsert_user(user.user_id, opted_in=not user.opted_in)
        self._json(self._users_payload())

    def _enroll(self, body: dict) -> None:
        import cv2

        from .detection import embed_image

        user_id = body["user_id"].strip()
        paths = body.get("paths", [])
        if not user_id or not paths:
            self._json({"error": "need a name and at least one image"}, 400)
            return
        try:
            detector = self.state.detector("insightface")
        except ImportError as e:
            self._json({"error": str(e)}, 400)
            return
        store = self.state.store()
        store.upsert_user(user_id, opted_in=True)
        ok, skipped = 0, []
        for rel in paths:
            p = self.state.safe_path(rel)
            img = cv2.imread(str(p)) if p else None
            if img is None:
                skipped.append(f"{rel}: unreadable")
                continue
            try:
                store.add_embedding(user_id, embed_image(detector, img))
                ok += 1
            except ValueError as e:
                skipped.append(f"{rel}: {e}")
        self._json({"enrolled": ok, "skipped": skipped, **self._users_payload()})

    def _start_job(self, body: dict) -> None:
        rel = body["input"]
        if self.state.safe_path(rel) is None or not (self.state.root / rel).is_file():
            self._json({"error": f"input not found: {rel}"}, 400)
            return
        threshold = float(body.get("threshold", 0.45))
        streak = int(body.get("streak", 3))
        detector = body.get("detector", "insightface")
        debug = bool(body.get("debug", True))
        stamp = time.strftime("%H%M%S")
        out_rel = f"{OUTPUT_DIR}/{Path(rel).stem}_t{threshold:.2f}_s{streak}_{stamp}.mp4"
        with self.state.lock:
            job_id = self.state.next_job_id
            self.state.next_job_id += 1
        job = {
            "id": job_id,
            "status": "running",
            "frame": 0,
            "total": 0,
            "input": rel,
            "output": out_rel,
            "params": {
                "input": rel, "threshold": threshold, "streak": streak,
                "detector": detector, "debug": debug,
            },
            "stats": None,
            "error": None,
        }
        self.state.jobs[job_id] = job
        threading.Thread(target=_run_job, args=(self.state, job), daemon=True).start()
        self._json(job)


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>blur — control panel</title>
<style>
  :root { --bg:#101418; --card:#1a2128; --text:#e8edf2; --dim:#8b98a5;
          --accent:#4da3ff; --red:#ff5d5d; --green:#3ddc84; --border:#2a333d; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 -apple-system,system-ui,sans-serif;
         background:var(--bg); color:var(--text); padding:24px; }
  h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:15px; margin:0 0 12px; color:var(--accent); }
  .sub { color:var(--dim); margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:340px 1fr; gap:16px; align-items:start; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }
  table { width:100%; border-collapse:collapse; }
  td,th { padding:6px 8px; text-align:left; border-bottom:1px solid var(--border); }
  th { color:var(--dim); font-weight:500; font-size:12px; }
  button { background:var(--accent); color:#06121f; border:0; border-radius:6px;
           padding:6px 12px; font-weight:600; cursor:pointer; }
  button.small { padding:3px 9px; font-size:12px; }
  button.danger { background:transparent; color:var(--red); border:1px solid var(--red); }
  button.ghost { background:transparent; color:var(--text); border:1px solid var(--border); }
  button:disabled { opacity:.45; cursor:default; }
  .pill { padding:2px 10px; border-radius:99px; font-size:12px; font-weight:600; cursor:pointer; border:1px solid; }
  .in  { color:var(--green); border-color:var(--green); background:rgba(61,220,132,.08); }
  .out { color:var(--red);   border-color:var(--red);   background:rgba(255,93,93,.08); }
  input[type=text], select { background:#0d1115; color:var(--text); border:1px solid var(--border);
           border-radius:6px; padding:6px 9px; width:100%; }
  input[type=range] { width:100%; }
  label { display:block; color:var(--dim); font-size:12px; margin:10px 0 3px; }
  .thumbs { display:flex; flex-wrap:wrap; gap:6px; max-height:170px; overflow:auto; margin-top:6px; }
  .thumbs label { display:block; margin:0; cursor:pointer; text-align:center; font-size:10px; color:var(--dim); }
  .thumbs img { width:72px; height:72px; object-fit:cover; border-radius:6px; border:2px solid transparent; display:block; }
  .thumbs input { display:none; }
  .thumbs input:checked + img { border-color:var(--accent); }
  .row { display:flex; gap:10px; align-items:center; }
  .row > * { flex:1; }
  .job { border-top:1px solid var(--border); padding:12px 0; }
  .bar { height:6px; background:#0d1115; border-radius:3px; overflow:hidden; margin:6px 0; }
  .bar i { display:block; height:100%; background:var(--accent); transition:width .4s; }
  .stats { font-size:12px; color:var(--dim); white-space:pre-wrap; }
  .err { color:var(--red); font-size:12px; }
  video { width:100%; border-radius:8px; background:#000; margin-top:8px; }
  .vids { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
  .vids div { font-size:12px; color:var(--dim); }
  .mono { font-family:ui-monospace,monospace; font-size:12px; }
  #toast { position:fixed; bottom:18px; right:18px; background:var(--card); border:1px solid var(--accent);
           border-radius:8px; padding:10px 16px; display:none; }
</style></head><body>
<h1>blur — control panel</h1>
<div class="sub">db: <span id="dbpath" class="mono"></span> · everyone not opted-in gets blurred (fail closed)</div>
<div class="grid">
<div>
  <div class="card">
    <h2>Enrolled users</h2>
    <table id="users"><thead><tr><th>user</th><th>status</th><th>embeds</th><th></th></tr></thead><tbody></tbody></table>
    <div class="sub" style="margin:8px 0 0; font-size:12px">click a status pill to flip opt-in, then re-run a video</div>
  </div>
  <div class="card">
    <h2>Enroll someone</h2>
    <label>name</label><input type="text" id="enrollName" placeholder="e.g. dad">
    <label>pick face image(s) from testdata</label>
    <div class="thumbs" id="enrollImgs"></div>
    <div style="margin-top:10px"><button onclick="enroll()">Enroll (opted in)</button></div>
    <div id="enrollMsg" class="err"></div>
  </div>
</div>
<div>
  <div class="card">
    <h2>Process a video</h2>
    <div class="row">
      <div><label>video</label><select id="videoSel"></select></div>
      <div><label>detector</label><select id="detSel">
        <option value="insightface">insightface (recognition)</option>
        <option value="opencv">opencv (blur everyone)</option></select></div>
    </div>
    <div class="row">
      <div><label>match threshold: <b id="thVal">0.45</b> (lower = easier to unblur, riskier)</label>
        <input type="range" id="th" min="0.20" max="0.70" step="0.01" value="0.45"
               oninput="document.getElementById('thVal').textContent=this.value"></div>
      <div><label>clear streak: <b id="skVal">3</b> consecutive matches to unblur</label>
        <input type="range" id="sk" min="1" max="15" step="1" value="3"
               oninput="document.getElementById('skVal').textContent=this.value"></div>
    </div>
    <div style="margin-top:12px" class="row">
      <button onclick="startJob()" id="runBtn">Run</button>
      <label style="margin:0"><input type="checkbox" id="dbg" checked> debug boxes (red=blurred, green=cleared)</label>
    </div>
  </div>
  <div class="card"><h2>Runs</h2><div id="jobs"><div class="sub">nothing yet — hit Run</div></div></div>
</div>
</div>
<div id="toast"></div>
<script>
const $ = id => document.getElementById(id);
const api = (p, body) => fetch(p, body ? {method:'POST', body: JSON.stringify(body)} : {}).then(r => r.json());
function toast(msg) { const t=$('toast'); t.textContent=msg; t.style.display='block'; setTimeout(()=>t.style.display='none', 3500); }

async function loadUsers() {
  const d = await api('/api/users');
  $('dbpath').textContent = d.db;
  const tb = $('users').querySelector('tbody');
  tb.innerHTML = '';
  if (!d.users.length) tb.innerHTML = '<tr><td colspan=4 class="sub">no users enrolled</td></tr>';
  for (const u of d.users) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${u.user_id}</td>
      <td><span class="pill ${u.opted_in?'in':'out'}" onclick="toggleUser('${u.user_id}')">${u.opted_in?'opted in':'OPTED OUT'}</span></td>
      <td>${u.embeddings}</td>
      <td><button class="small danger" onclick="delUser('${u.user_id}')">delete</button></td>`;
    tb.appendChild(tr);
  }
}
async function toggleUser(id) { await api('/api/users/toggle', {user_id:id}); loadUsers(); toast(id + ' flipped — re-run a video to see the effect'); }
async function delUser(id) { if (confirm('Delete '+id+' and their embeddings?')) { await api('/api/users/delete', {user_id:id}); loadUsers(); } }

async function loadFiles() {
  const d = await api('/api/files');
  $('videoSel').innerHTML = d.videos.map(v => `<option>${v}</option>`).join('');
  $('enrollImgs').innerHTML = d.images.map(p =>
    `<label><input type="checkbox" value="${p}"><img loading="lazy" src="/file?p=${encodeURIComponent(p)}" title="${p}">${p.split('/').pop()}</label>`).join('');
}
async function enroll() {
  const name = $('enrollName').value.trim();
  const paths = [...$('enrollImgs').querySelectorAll('input:checked')].map(i => i.value);
  $('enrollMsg').textContent = '';
  if (!name || !paths.length) { $('enrollMsg').textContent = 'need a name and at least one image'; return; }
  toast('enrolling ' + name + '… (first run loads models, can take a minute)');
  const d = await api('/api/enroll', {user_id:name, paths});
  if (d.error) { $('enrollMsg').textContent = d.error; return; }
  $('enrollMsg').textContent = d.skipped.length ? 'skipped: ' + d.skipped.join('; ') : '';
  toast(`enrolled ${name}: ${d.enrolled} image(s)`);
  $('enrollName').value = ''; loadUsers();
}
async function startJob() {
  const body = { input: $('videoSel').value, threshold: parseFloat($('th').value),
                 streak: parseInt($('sk').value), detector: $('detSel').value, debug: $('dbg').checked };
  const d = await api('/api/process', body);
  if (d.error) { toast(d.error); return; }
  toast('run #' + d.id + ' started');
  pollJobs();
}
let polling = null;
async function pollJobs() {
  const jobs = await api('/api/jobs');
  const el = $('jobs');
  if (!jobs.length) return;
  el.innerHTML = '';
  let anyRunning = false;
  for (const j of jobs) {
    anyRunning = anyRunning || j.status === 'running';
    const pct = j.total ? Math.round(100*j.frame/j.total) : 0;
    const div = document.createElement('div');
    div.className = 'job';
    let inner = `<b>#${j.id}</b> <span class="mono">${j.input}</span>
      · th ${j.params.threshold} · streak ${j.params.streak} · ${j.params.detector}`;
    if (j.status === 'running') inner += `<div class="bar"><i style="width:${pct}%"></i></div>
      <div class="stats">frame ${j.frame}/${j.total||'?'}</div>`;
    if (j.status === 'error') inner += `<div class="err">${j.error}</div>`;
    if (j.status === 'done') {
      const s = j.stats;
      inner += `<div class="stats">${s.frames} frames · ${s.blurred} face-frames blurred · ${s.cleared} cleared
${s.similarity}</div>
      <div class="vids"><div>original<video controls preload="metadata" src="/file?p=${encodeURIComponent(j.input)}"></video></div>
      <div>processed<video controls preload="metadata" src="/file?p=${encodeURIComponent(j.output)}"></video></div></div>`;
    }
    div.innerHTML = inner;
    el.appendChild(div);
  }
  clearTimeout(polling);
  if (anyRunning) polling = setTimeout(pollJobs, 1000);
}
loadUsers(); loadFiles(); pollJobs();
</script></body></html>
"""


def run(db_path: str, port: int = 7860, root: str | Path | None = None) -> None:
    root = Path(root) if root else Path.cwd()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.state = AppState(db_path, root)  # type: ignore[attr-defined]
    print(f"blur ui running at http://localhost:{port}  (db: {db_path}, root: {root})")
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
