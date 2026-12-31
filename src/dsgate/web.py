"""Shared pieces for the local consoles (dsgate ui, and trainpilot's console, which imports this module).

Live      thread-safe page state: one job at a time, the "now" card (which agent, which stage, what the model
          is writing and why), an activity feed, and a cancel flag the agents check between steps.
uploads   drag-and-drop: files are written under <home>/uploads/<id>/, paths are sanitised, zips are
          extracted safely, and the dataset root / CSV / .pt inside is found for the form.
KIT_CSS / KIT_JS   the look and the browser-side widgets (now card, feed, drop fields), inlined in each page.
Standard library only. Servers using this bind to 127.0.0.1; nothing here talks to the network.
"""
from __future__ import annotations

import re
import shutil
import threading
import time
import zipfile
from pathlib import Path


class Live:
    def __init__(self):
        self.lock = threading.Lock()
        self.activity: list[dict] = []
        self.now: dict | None = None
        self.busy: str | None = None
        self.cancel = False

    def act(self, agent: str, text: str, level: str = "info", kind: str = "note"):
        with self.lock:
            self.activity.append({"t": time.strftime("%H:%M:%S"), "agent": agent, "text": text, "level": level,
                                  "kind": kind})
            self.activity = self.activity[-500:]

    def start(self, job: str, agent: str, stages: list[str], cancellable: bool = True) -> bool:
        with self.lock:
            if self.busy:
                return False
            self.busy, self.cancel = job, False
            self.now = {"agent": agent, "job": job, "stages": stages, "stage": stages[0] if stages else "",
                        "text": "starting", "since": time.time(), "thinking": None, "reason": None,
                        "cancellable": cancellable}
        return True

    def stage(self, stage: str, text: str = ""):
        with self.lock:
            if self.now:
                self.now.update(stage=stage, text=text, thinking=None, stage_since=time.time())

    def finish(self):
        with self.lock:
            self.busy, self.now = None, None

    def should_stop(self) -> bool:
        return self.cancel

    def on_event(self, agent: str):
        """Adapter for the agents' on_event callbacks (dsgate.agent.run_agent, trainpilot.planner)."""
        def handle(e: dict):
            k, text = e.get("kind"), e.get("text", "")
            if k == "thinking":
                with self.lock:
                    if self.now:
                        self.now["thinking"] = {"tokens": e.get("tokens", 0), "seconds": e.get("seconds", 0),
                                                "text": e.get("text", "")}
                return
            if k == "stage":
                self.stage(e.get("stage", ""), text)
                self.act(agent, f"{e.get('stage')}: {text}", "info", "stage")
            elif k == "reason":
                with self.lock:
                    if self.now:
                        self.now["reason"] = text
                self.act(agent, text, "info", "reason")
            elif k == "tool":
                self.act(agent, text, "info", "tool")
            elif k == "result":
                self.act(agent, text, "info", "result")
            elif k == "warn":
                self.act(agent, text, "warn", "warn")
        return handle

    def snapshot(self) -> dict:
        with self.lock:
            now = dict(self.now) if self.now else None
            if now:
                now["elapsed"] = round(time.time() - now["since"])
            return {"busy": self.busy, "now": now, "activity": list(self.activity), "cancelling": self.cancel}


# ── uploads ──────────────────────────────────────────────────────────────────
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _clean_rel(rel: str) -> Path:
    parts = [p for p in re.split(r"[\\/]+", rel or "") if p not in ("", ".")]
    if not parts or any(p == ".." or ":" in p or p.startswith("~") for p in parts):
        raise ValueError(f"bad file path '{rel}'")
    return Path(*parts)


def save_upload(home: Path, upload_id: str, rel: str, rfile, length: int) -> Path:
    """Stream one uploaded file to <home>/uploads/<id>/<rel>; refuses ids/paths that could escape."""
    if not _ID.match(upload_id or ""):
        raise ValueError("bad upload id")
    root = (home / "uploads" / upload_id).resolve()
    dest = (root / _clean_rel(rel)).resolve()
    if root not in dest.parents:
        raise ValueError("path escapes the upload folder")
    dest.parent.mkdir(parents=True, exist_ok=True)
    left = length
    with open(dest, "wb") as f:
        while left > 0:
            buf = rfile.read(min(1 << 20, left))
            if not buf:
                break
            f.write(buf)
            left -= len(buf)
    if left:
        dest.unlink(missing_ok=True)
        raise ValueError("upload was cut short")
    return dest


def _safe_extract(z: Path, into: Path):
    with zipfile.ZipFile(z) as zf:
        for m in zf.infolist():
            if m.is_dir():
                continue
            dest = (into / _clean_rel(m.filename)).resolve()
            if into.resolve() not in dest.parents:
                raise ValueError(f"zip member escapes: {m.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)


def finish_upload(home: Path, upload_id: str, want: str) -> dict:
    """want: dataset | csv | pt. Extracts zips, then returns the path the form field should get."""
    if not _ID.match(upload_id or ""):
        raise ValueError("bad upload id")
    root = home / "uploads" / upload_id
    if not root.is_dir():
        raise ValueError("nothing was uploaded")
    for z in list(root.rglob("*.zip")):
        _safe_extract(z, z.with_suffix(""))
        z.unlink()
    if want == "dataset":
        cands = sorted((p.parent for p in root.rglob("data.yaml")), key=lambda p: len(p.parts))
        cands = cands or sorted((p.parent for p in root.rglob("images") if p.is_dir()), key=lambda p: len(p.parts))
        if not cands:
            raise ValueError("no data.yaml or images/ folder in what you dropped — is it a YOLO dataset?")
        n = sum(1 for _ in cands[0].rglob("*") if _.is_file())
        return {"path": str(cands[0].resolve()), "files": n}
    ext = {"csv": ".csv", "pt": ".pt"}[want]
    hits = sorted(root.rglob(f"*{ext}"), key=lambda p: len(p.parts))
    if not hits:
        raise ValueError(f"no {ext} file in what you dropped")
    return {"path": str(hits[0].resolve()), "files": 1}


# ── browser side ─────────────────────────────────────────────────────────────
KIT_CSS = r"""
:root{color-scheme:light;--bg:#fff;--fg:#1a1c1f;--muted:#62676f;--line:#dfe1e4;--soft:#f5f6f7;--field:#fff;--edge:#b9bdc4;--acc:#1c5d99;--sel:#e8f0f7;--ok:#1d7044;--warn:#8a5a00;--bad:#b42318;--btn:#1a1c1f;--btnfg:#fff}
:root[data-theme="dark"]{color-scheme:dark;--bg:#16181b;--fg:#e4e6e9;--muted:#9a9fa8;--line:#2c2f34;--soft:#1e2125;--field:#1b1d21;--edge:#4a4f57;--acc:#7db4e3;--sel:#1d2a36;--ok:#6fbf8f;--warn:#d9a94a;--bad:#f0857b;--btn:#e4e6e9;--btnfg:#16181b}
*{box-sizing:border-box} [hidden]{display:none!important}
body{margin:0;min-height:100vh;background:var(--bg);color:var(--fg);font:14px/1.55 "Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,sans-serif}
a{color:var(--acc);text-underline-offset:2px} :focus-visible{outline:2px solid var(--acc);outline-offset:2px} code{font-family:"Cascadia Mono",ui-monospace,Consolas,monospace;font-size:12px}
header.top{display:flex;align-items:center;gap:0 24px;min-height:52px;padding:0 28px;border-bottom:1px solid var(--line);background:var(--bg);position:sticky;top:0;z-index:5;flex-wrap:wrap}
.brand{font-weight:650;font-size:15px} .push{margin-left:auto}
.linkbtn{border:0;background:none;padding:4px 0;color:var(--muted);font:inherit;font-size:13px;cursor:pointer} .linkbtn:hover{color:var(--fg);text-decoration:underline;text-underline-offset:3px}
.tabs{display:flex;gap:24px} .tabs button{border:0;border-bottom:2px solid transparent;background:none;color:var(--muted);padding:15px 0 13px;font:inherit;cursor:pointer} .tabs button:hover{color:var(--fg)} .tabs button.on{color:var(--fg);border-color:var(--fg);font-weight:600}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 380px;max-width:1440px;margin:0 auto;min-height:calc(100vh - 53px)}
main{padding:0 36px 48px 28px} .side{border-left:1px solid var(--line);padding:0 28px 48px}
@media (max-width:1000px){.wrap{grid-template-columns:minmax(0,1fr)} main{padding:0 20px 24px} .side{border-left:0;border-top:1px solid var(--line);padding:0 20px 32px} header.top{padding:0 20px}}
.card{padding:26px 0} .card+.card{border-top:1px solid var(--line)} .now[hidden]+.card{border-top:0}
h2{font-size:18px;line-height:1.35;margin:0 0 4px;font-weight:650;letter-spacing:-.005em} .side h2{font-size:14px} h3{font-size:14px;margin:28px 0 4px;font-weight:650} .m{color:var(--muted)} p.m{margin:0 0 4px;max-width:68ch} .hint{font-size:12.5px;color:var(--muted);font-weight:400}
label{display:block;font-size:13px;margin:18px 0 5px;font-weight:600}
input,select,textarea{width:100%;height:36px;padding:0 10px;border:1px solid var(--edge);border-radius:3px;background:var(--field);color:var(--fg);font:inherit} input::placeholder{color:var(--muted)} input[type=checkbox]{height:auto}
input:focus,select:focus,textarea:focus{outline:2px solid var(--acc);outline-offset:-1px;border-color:var(--acc)}
.g2{display:grid;grid-template-columns:1fr 1fr;gap:0 24px} .g3{display:grid;grid-template-columns:repeat(3,1fr);gap:0 24px}
@media (max-width:680px){.g2,.g3{grid-template-columns:minmax(0,1fr)}}
.btn{display:inline-flex;align-items:center;height:36px;margin:22px 10px 0 0;padding:0 16px;border-radius:3px;border:1px solid var(--btn);background:var(--btn);color:var(--btnfg);font:inherit;font-weight:600;cursor:pointer} .btn:hover:not(:disabled){opacity:.86}
.btn.sec{background:none;color:var(--fg);border-color:var(--edge);font-weight:400} .btn.sec:hover:not(:disabled){background:var(--soft);opacity:1} .btn.danger{background:none;border-color:var(--bad);color:var(--bad)}
.btn.small{height:28px;padding:0 12px;margin:0;font-size:13px} .btn:disabled{opacity:.4;cursor:default}
.st{font-size:12.5px;font-weight:650;color:var(--muted)} .st.PASS,.st.PASSED,.st.finished,.st.good{color:var(--ok)} .st.WARN,.st.not{color:var(--warn)} .st.FAIL,.st.BLOCKED,.st.failed,.st.blocked{color:var(--bad)} .st.LOOK,.st.running{color:var(--acc)}
details summary{cursor:pointer;color:var(--muted);font-size:13px;width:fit-content} details summary:hover{color:var(--fg)} details.group{margin-top:20px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 "Cascadia Mono",ui-monospace,Consolas,monospace;margin:6px 0 0} details>pre{background:var(--soft);padding:10px 12px;max-height:320px;overflow:auto}
.note{color:var(--warn);margin:12px 0} .rule{padding:7px 0;border-bottom:1px solid var(--line);font-size:13px} .rule:last-child{border:0} #rulesPath{overflow-wrap:anywhere;margin:0 0 6px} .formerr{color:var(--bad);margin-top:18px;overflow-wrap:anywhere}
dialog{border:1px solid var(--edge);border-radius:4px;background:var(--bg);color:var(--fg);max-width:540px;width:92vw;padding:24px} dialog::backdrop{background:rgba(0,0,0,.5)}
/* what is running now */
.now .head{display:flex;align-items:baseline;gap:8px} .now .who{font-weight:650;font-size:18px} .now .head .btn{margin-left:auto}
.stepper{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;gap:4px;margin:16px 0 14px} .stepper span{font-size:12.5px;padding-top:7px;border-top:2px solid var(--line);color:var(--muted)}
.stepper span.done{border-color:var(--fg)} .stepper span.on{border-color:var(--acc);color:var(--fg);font-weight:650}
@media (max-width:680px){.stepper{grid-auto-flow:row;grid-template-columns:repeat(3,1fr)}}
.think{font:12px/1.5 "Cascadia Mono",ui-monospace,Consolas,monospace;color:var(--muted);margin-top:8px;max-height:92px;overflow:hidden;white-space:pre-wrap} .quote{margin-top:8px;color:var(--muted);max-width:76ch}
/* activity log */
.feedtools{display:flex;gap:16px;margin:6px 0 8px} .feedtools button{border:0;background:none;color:var(--muted);padding:2px 0;font:inherit;font-size:13px;cursor:pointer} .feedtools button:hover{color:var(--fg)} .feedtools button.on{color:var(--fg);text-decoration:underline;text-underline-offset:5px}
.feed{max-height:calc(100vh - 190px);overflow:auto;font-size:13px;scrollbar-width:thin;scrollbar-color:var(--edge) transparent} .ev{display:grid;grid-template-columns:58px minmax(0,1fr);gap:4px;padding:5px 0} .ev .t{color:var(--muted);font-size:12px;line-height:20px;font-variant-numeric:tabular-nums} .ev .tx{overflow-wrap:anywhere}
.ev.stage .tx,.ev.reason .tx{color:var(--muted)} .ev.warn .tx{color:var(--warn)} .ev.bad .tx{color:var(--bad)} .ev.good .tx{color:var(--ok)} .ev.you .tx{font-weight:600} .ev.tool .tx{font-family:"Cascadia Mono",ui-monospace,Consolas,monospace;font-size:12px}
/* path fields: type, browse or drop */
.drop{display:grid;grid-template-columns:minmax(0,1fr) auto} .drop input{border-radius:3px 0 0 3px} .drop .browse{border:1px solid var(--edge);border-left:0;border-radius:0 3px 3px 0;background:var(--soft);color:var(--fg);padding:0 14px;font:inherit;font-size:13px;cursor:pointer} .drop .browse:hover{background:var(--line)}
.drop .dz,.drop .bar{grid-column:1/-1} .drop .dz{font-size:12.5px;color:var(--muted);margin-top:5px} .drop.over{outline:2px solid var(--acc);outline-offset:4px;background:var(--sel)}
.bar{height:3px;background:var(--line);margin-top:6px} .bar i{display:block;height:100%;background:var(--acc);width:0}
/* results */
.verdict{font-size:26px;font-weight:650;letter-spacing:-.01em;line-height:1.3} .verdict.PASSED{color:var(--ok)} .verdict.BLOCKED{color:var(--bad)}
.legend{display:flex;gap:28px;flex-wrap:wrap;margin-top:14px;color:var(--muted)} .legend b{color:var(--fg);font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:52px minmax(0,1fr);padding:12px 0;border-bottom:1px solid var(--line)} .row:last-child{border:0} .row .st{line-height:22px} .row .nm{font-weight:600} .row .nm code{color:var(--muted);font-weight:400;margin-left:6px}
.md{max-width:76ch} .md p{margin:8px 0} .md ul,.md ol{margin:8px 0;padding-left:20px} .md li{margin:4px 0}
img.sheet{display:block;width:100%;margin-top:12px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
"""

KIT_JS = r"""
const Kit = (() => {
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  let feedFilter = "all", seen = 0, lastWho = "", toastFn = null;
  // night mode: follows the system until the button is used, then remembers the choice
  const root = document.documentElement, sys = matchMedia("(prefers-color-scheme: dark)");
  const saved = () => { try { return localStorage.getItem("kit-theme"); } catch (e) { return null; } };
  const themeBtn = document.createElement("button"); themeBtn.className = "linkbtn"; themeBtn.id = "themeBtn"; themeBtn.type = "button";
  function applyTheme() { const dark = (saved() || (sys.matches ? "dark" : "light")) === "dark"; root.dataset.theme = dark ? "dark" : "light";
    themeBtn.textContent = dark ? "Day mode" : "Night mode"; }
  themeBtn.onclick = () => { const next = root.dataset.theme === "dark" ? "light" : "dark"; try { localStorage.setItem("kit-theme", next); } catch (e) {} applyTheme(); if (!saved()) root.dataset.theme = next; };
  sys.addEventListener("change", applyTheme); applyTheme();
  const bar = document.querySelector("header.top"); if (bar) bar.appendChild(themeBtn);
  // the small model writes light markdown: escape first, then format only bold, code and lists
  function md(s) {
    const inline = t => t.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
    let out = "", list = "";
    const close = () => { if (list) out += `</${list}>`; list = ""; };
    for (const raw of esc(String(s ?? "").replace(/\\u([0-9a-f]{4})/gi, (_, h) => String.fromCharCode(parseInt(h, 16)))).split("\n")) {
      const t = raw.trim(), m = t.match(/^(?:([-*])|(\d+)[.)])\s+(.*)/);
      if (!t || /^```/.test(t)) continue;
      if (m) { const k = m[1] ? "ul" : "ol"; if (list !== k) { close(); out += k === "ol" ? `<ol start="${m[2]}">` : "<ul>"; list = k; } out += `<li>${inline(m[3])}</li>`; }
      else { close(); out += `<p>${inline(t.replace(/^#+\s*/, ""))}</p>`; }
    }
    close(); return `<div class="md">${out}</div>`;
  }
  async function api(path, body) {
    const r = await fetch(path, body === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const j = await r.json().catch(() => ({error:"bad response"}));
    if (!r.ok && toastFn) toastFn(j.error || "request failed");
    return r.ok ? j : null;
  }
  function onToast(f) { toastFn = f; }
  function fmtS(s) { s = Math.max(0, s|0); return s < 60 ? s + " s" : Math.floor(s/60) + " min " + (s%60) + " s"; }
  function renderNow(el, now, names, cancelling) {
    if (!now) { el.hidden = true; el.innerHTML = ""; return; }
    el.hidden = false;
    const i = Math.max(0, now.stages.indexOf(now.stage));
    const steps = now.stages.map((s, k) => `<span class="${k < i ? "done" : k === i ? "on" : ""}">${esc(s)}</span>`).join("");
    const th = now.thinking;
    el.innerHTML = `<div class="head"><span class="who">${esc(names[now.agent] || now.agent)}</span>
      <span class="m">${esc(now.job)}, ${fmtS(now.elapsed)}</span>
      ${now.cancellable ? `<button class="btn danger small" ${cancelling ? "disabled" : ""} onclick="Kit.cancel()">${cancelling ? "Stopping…" : "Stop"}</button>` : ""}</div>
      <div class="stepper">${steps}</div>
      <div class="doing">${esc(now.text || now.stage)}</div>
      ${th ? `<div class="hint">The model is writing (${fmtS(th.seconds)}, ${th.tokens} tokens)</div>${th.text ? `<div class="think">${esc(th.text.slice(-300))}</div>` : ""}` : ""}
      ${now.reason ? `<div class="quote">Its reasoning: ${esc(now.reason)}</div>` : ""}`;
  }
  async function cancel() { await api("/api/cancel", {}); }
  function renderFeed(el, activity, names) {
    const fresh = activity.slice(seen);
    if (seen === 0 && fresh.length) el.innerHTML = "";
    if (activity.length < seen) { el.innerHTML = ""; seen = 0; return renderFeed(el, activity, names); }
    seen = activity.length;
    const atBottom = el.scrollTop + el.clientHeight > el.scrollHeight - 40;
    for (const e of fresh) {
      const d = document.createElement("div");
      d.className = `ev ${e.kind} ${e.level}`; d.dataset.agent = e.agent;
      const who = e.agent !== lastWho && Object.keys(names).length > 3 ? (names[e.agent] || e.agent) + ": " : ""; lastWho = e.agent;
      d.innerHTML = `<span class="t">${esc(e.t)}</span><div class="tx">${esc(who + (e.kind === "tool" ? e.text.replace(/^agent → /, "") : e.text))}</div>`;
      d.hidden = feedFilter !== "all" && feedFilter !== e.agent;
      el.appendChild(d);
    }
    if (fresh.length && atBottom) el.scrollTop = 1e9;
  }
  function filterFeed(el, who, btn) {
    feedFilter = who;
    btn.parentElement.querySelectorAll("button").forEach(b => b.classList.toggle("on", b === btn));
    el.querySelectorAll(".ev").forEach(d => d.hidden = who !== "all" && d.dataset.agent !== who);
  }
  // drop fields: drop a folder / .zip / file, or browse, or paste a path (pasting copies nothing)
  async function walk(entry, prefix, out) {
    if (entry.isFile) { out.push(await new Promise((res, rej) => entry.file(f => res({f, rel: prefix + entry.name}), rej))); return; }
    const rd = entry.createReader(); let batch;
    do { batch = await new Promise((res, rej) => rd.readEntries(res, rej));
         for (const e of batch) await walk(e, prefix + entry.name + "/", out); } while (batch.length);
  }
  async function upload(files, want, zone, input, onDone) {
    const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
    const total = files.reduce((a, x) => a + x.f.size, 0) || 1; let sent = 0, done = 0, failed = null;
    const bar = zone.querySelector(".bar i"), msg = zone.querySelector(".msg");
    zone.querySelector(".bar").hidden = false;
    const q = files.slice();
    async function worker() { while (q.length && !failed) { const x = q.shift();
      const r = await fetch(`/api/upload?id=${id}&rel=${encodeURIComponent(x.rel)}`, {method:"PUT", body:x.f});
      if (!r.ok) { failed = (await r.json().catch(() => ({}))).error || "upload failed"; return; }
      sent += x.f.size; done++; bar.style.width = (100 * sent / total) + "%"; msg.textContent = `uploading ${done}/${files.length} files…`; } }
    await Promise.all([1,2,3,4,5,6].map(worker));
    if (failed) { msg.textContent = failed; zone.querySelector(".bar").hidden = true; return; }
    msg.textContent = "unpacking…";
    const j = await api("/api/upload/done", {id, want});
    zone.querySelector(".bar").hidden = true;
    if (j) { input.value = j.path; input.dispatchEvent(new Event("change")); msg.textContent = `Copied ${j.files} file(s) into the console's uploads folder`; if (onDone) onDone(j.path); }
    else msg.textContent = "could not use what you dropped";
  }
  function dropField(zone, want, onDone) {
    const input = zone.querySelector("input");
    const what = want === "dataset" ? "a dataset folder or .zip" : want === "csv" ? "a .csv" : "a .pt file";
    zone.insertAdjacentHTML("beforeend", `<button type="button" class="browse">Browse</button><div class="dz"><span class="msg">Or drop ${what} here.</span></div><div class="bar" hidden><i></i></div>`);
    const picker = document.createElement("input"); picker.type = "file"; picker.hidden = true;
    if (want === "dataset") picker.webkitdirectory = true; else picker.accept = want === "csv" ? ".csv" : ".pt";
    zone.appendChild(picker);
    zone.querySelector(".browse").onclick = () => picker.click();
    picker.onchange = () => { const files = [...picker.files].map(f => ({f, rel: f.webkitRelativePath || f.name})); if (files.length) upload(files, want, zone, input, onDone); };
    zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("over"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", async e => { e.preventDefault(); zone.classList.remove("over");
      const items = [...e.dataTransfer.items].map(i => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
      const files = []; zone.querySelector(".msg").textContent = "reading…";
      for (const it of items) await walk(it, "", files);
      if (!files.length) { zone.querySelector(".msg").textContent = "nothing to upload"; return; }
      upload(files, want, zone, input, onDone); });
  }
  // one way to show check results, used by both consoles
  const TITLE = {structure:"Folder structure", images:"Broken images", image_sizes:"Image sizes", labels:"Label files", class_balance:"Every class in every split", empty_ratio:"Share of empty images",
 class_map:"Class names", group_leakage:"Same frame in two splits", tile_overlap:"Overlapping tiles", time_leakage:"Frames too close in time", gps_leakage:"Frames too close on the ground",
 duplicates:"Duplicate images", negatives_source:"Where empty images came from", missing_labels:"Missing labels", class_agreement:"Swapped class names", unseen_labels:"Labels the model does not react to"};
  const isImg = a => /\.(jpg|png)$/i.test(a);
  function rowHtml(r, img, look) { return `<div class="row"><span class="st ${look ? "LOOK" : r.status}">${look ? "Look" : r.status.charAt(0) + r.status.slice(1).toLowerCase()}</span><div><div class="nm">${esc(TITLE[r.check] || r.check)}<code>${esc(r.check)}</code></div><div>${esc(r.summary)}</div>
    ${r.details && Object.keys(r.details).length ? `<details><summary>Evidence</summary><pre>${esc(JSON.stringify(r.details, null, 1).slice(0, 4000))}</pre></details>` : ""}
    ${(r.artifacts || []).filter(isImg).map(a => `<img class="sheet" loading="lazy" src="${esc(img(a))}" alt="${esc(r.check)} sample sheet">`).join("")}</div></div>`; }
  function resultHtml(R, img, extra) {
    const by = s => R.results.filter(r => r.status === s), n = s => by(s).length;
    const look = by("PASS").filter(r => (r.artifacts || []).some(isImg)), quiet = by("PASS").filter(r => !look.includes(r)), fix = by("FAIL").concat(by("WARN"));
    const v = String(R.verdict || ""), cls = v.startsWith("BLOCKED") ? "BLOCKED" : v.startsWith("PASSED") ? "PASSED" : "";
    const head = cls ? cls.charAt(0) + v.slice(1).replace(/^[A-Z]+/, m => m.toLowerCase()) : v.charAt(0).toUpperCase() + v.slice(1);
    const name = String(R.dataset || "").split(/[\\/]/).filter(Boolean).pop() || "";
    const group = (t, rows) => rows.length ? `<details class="group"><summary>${t} (${rows.length})</summary>${rows.map(r => rowHtml(r, img)).join("")}</details>` : "";
    return `<div class="verdict ${cls}">${esc(head)}</div><div class="m" title="${esc(R.dataset)}">${esc(name)}</div>
      ${R.results.length ? `<div class="legend"><span><b>${n("FAIL")}</b> failed</span>${n("WARN") ? `<span><b>${n("WARN")}</b> to look at</span>` : ""}<span><b>${n("PASS")}</b> passed</span><span><b>${n("SKIP")}</b> could not run</span></div>` : ""}
      ${extra || ""}${(R.rules_applied || []).map(x => `<p class="m">Your rule applied: ${esc(x)}</p>`).join("")}
      ${fix.length ? `<h3>${n("FAIL") ? "Fix before training" : "Worth a look"}</h3>${fix.map(r => rowHtml(r, img)).join("")}` : ""}
      ${look.length ? `<h3>Check by eye</h3>${look.map(r => rowHtml(r, img, true)).join("")}` : ""}
      ${R.explanation ? `<h3>The agent's explanation</h3>${md(R.explanation)}` : ""}
      ${R.fix_plan ? `<details class="group"><summary>Fix plan (proposed, not applied)</summary>${md(R.fix_plan)}</details>` : ""}
      ${group("Passed", quiet)}${group("Could not run", by("SKIP"))}`;
  }
  return {esc, md, resultHtml, api, onToast, renderNow, renderFeed, filterFeed, dropField, cancel, fmtS};
})();
"""
