#!/usr/bin/env python3
"""Local web GUI for findmoment.py (standard library only).

  .venv/bin/python gui/server.py            # then open http://127.0.0.1:8765
  .venv/bin/python gui/server.py --port 9000 --open

Every search runs as its own findmoment.py process, so several can run at once. The page
gets live status, progress and results over Server-Sent Events. The server only listens on
127.0.0.1.
"""
import argparse
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = ROOT / "findmoment.py"
SPEECH_SCRIPT = ROOT / "findspeech.py"
PY = ROOT / ".venv" / "bin" / "python"
if not PY.exists():
    PY = Path(sys.executable)
OUT_ROOT = ROOT / "found"
DATA_FILE = HERE / "data" / "runs.json"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv", ".flv"}
SERVED_EXTS = {".jpg", ".mp4"}

LOCK = threading.RLock()
RUNS = {}        # run id -> JSON-able dict, in creation order
PROCS = {}       # run id -> Popen
CANCELLED = set()
SHUTDOWN = False  # set while the server stops: searches killed then are 'interrupted', not 'failed'
DISMISSED = set()  # result folders the user removed from the history; never re-imported
SUBS = []        # SSE subscribers: queue.Queue of (event, json string)
LAST_PUB = {}
PORT = 8765


# ---------------------------------------------------------------- persistence / pub-sub

def save():
    with LOCK:
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = DATA_FILE.with_name(DATA_FILE.name + ".tmp")
        tmp.write_text(json.dumps({"runs": list(RUNS.values()), "dismissed": sorted(DISMISSED)}))
        os.replace(tmp, DATA_FILE)


def load():
    try:
        data = json.loads(DATA_FILE.read_text())
    except (OSError, ValueError):
        return
    runs = data if isinstance(data, list) else data.get("runs", [])
    if isinstance(data, dict):
        DISMISSED.update(data.get("dismissed", []))
    for r in runs:
        if r.get("status") in ("running", "queued", "paused"):
            r["status"], r["error"], r["finished"] = "interrupted", "The server was stopped during this run. Press Restart to continue it.", time.time()
        RUNS[r["id"]] = r


RESULT_RE = re.compile(r"^(\d+)_(\d+\.\d+)_(\d{4}-\d\d-\d\d)_(\d\d-\d\d-\d\d)_(.+)\.jpg$")
OLD_RESULT_RE = re.compile(r"^(\d+)_(\d+\.\d+)_(.+)_(?:(\d+)h)?(\d+)m(\d+)s\.jpg$")  # earlier naming, no date in the name
DIR_RE = re.compile(r"^(\d{8})-(\d{6})_(.+?)(?:_([0-9a-f]{8}))?$")


def import_existing():
    """Add result folders that are not in the history yet (e.g. made by the command line) as finished runs."""
    if not OUT_ROOT.is_dir():
        return
    known = {str(Path(r["run_dir"]).resolve()) for r in RUNS.values()}
    for d in sorted(OUT_ROOT.iterdir()):
        key = str(d.resolve())
        m = DIR_RE.match(d.name)
        if not d.is_dir() or not m or key in known or key in DISMISSED:
            continue
        results = []
        for f in sorted(d.glob("*.jpg")):
            if not (d / (f.stem + ".mp4")).exists():
                continue
            mm, old = RESULT_RE.match(f.name), OLD_RESULT_RE.match(f.name)
            if mm:
                rank, score, day, tm, stem = mm.groups()
                when, offset = f"{day} {tm.replace('-', ':')}", None
            elif old:
                rank, score, stem, hh, mi, ss = old.groups()
                offset = int(hh or 0) * 3600 + int(mi) * 60 + int(ss)
                unix = [int(n) for n in re.findall(r"(?<!\d)\d{10}(?!\d)", stem) if 1.3e9 <= int(n) <= 2.2e9]
                when = datetime.fromtimestamp(unix[0] + offset).strftime("%Y-%m-%d %H:%M:%S") if unix else f"@ {offset}s"
            else:
                continue
            results.append({"rank": int(rank), "score": float(score), "when": when, "video": stem,
                            "offset": offset, "jpg": f.name, "mp4": f.stem + ".mp4"})
        if not results:
            continue
        text, folder, engine, say = m[3].replace("-", " "), "", "picture", ""  # folder names only keep a shortened prompt
        try:  # newer runs record the full prompt next to their results
            meta = json.loads((d / "run.json").read_text())
            text, folder = str(meta.get("prompt") or text), str(meta.get("folder") or "")
            engine = "speech" if meta.get("engine") == "speech" else "picture"
            say = str(meta.get("say") or "")
            if engine == "speech" or say:  # keep what was said around each hit
                extra = {r["jpg"]: r for r in json.loads((d / "results.json").read_text())}
                for r in results:
                    r.update({k: extra[r["jpg"]][k] for k in ("snippet", "marks") if k in extra.get(r["jpg"], {})})
        except (OSError, ValueError, KeyError):
            pass
        created = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").timestamp()
        rid = m[4] or secrets.token_hex(4)
        while rid in RUNS:
            rid = secrets.token_hex(4)
        RUNS[rid] = {"id": rid, "params": {"text": text, "folder": folder, "engine": engine, **({"say": say} if say else {})}, "imported": True, "status": "done",
                     "stage": None, "progress": None, "export": None, "results": results, "run_dir": key,
                     "created": created, "started": created, "finished": created, "error": None, "log": [],
                     "cache": None, "videos": None, "saved": len(results)}


def publish(event, payload, force=True, key=None):
    now = time.time()
    if not force:
        if now - LAST_PUB.get(key, 0) < 0.2:  # throttle progress ticks
            return
        LAST_PUB[key] = now
    with LOCK:  # serialize under the lock: reader threads mutate the run dict
        data = json.dumps(payload)
        for q in SUBS:
            q.put((event, data))


# ---------------------------------------------------------------- building a run

def _num(p, key, default, lo, hi, kind=float, label=None):
    raw = p.get(key, default)
    try:
        v = kind(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid value for {label or key}")
    if not lo <= v <= hi:
        raise ValueError(f"{label or key} must be between {lo} and {hi}")
    return v


def _date(p, key):
    raw = str(p.get(key) or "").strip()
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError("Dates must look like YYYY-MM-DD")


def _speech_opts(p, norm, say):
    """Validate the speech-recognition settings, add them to `norm` and return the command-line options.

    say=False: options of findspeech.py (speech search). say=True: the --say-* options of findmoment.py
    (speech used as an extra AND condition on a picture search).
    """
    pre = "--say-" if say else "--"
    opts = []
    index = p.get("index") if p.get("index") in ("auto", "only", "off") else "auto"
    if say and index == "only":
        index = "auto"                                 # "only transcribe" makes no sense next to a picture search
    norm["index"] = index
    opts += [pre + "index", index]
    lang = re.sub(r"\s+", "", str((p.get("say_lang") if say else p.get("lang")) or "auto").lower()) or "auto"
    if not re.fullmatch(r"auto|[a-z]{2,3}(,[a-z]{2,3})*", lang):
        raise ValueError("Language must be 'auto', a code such as en, or a list such as ru,en")
    model = str(p.get("model") or "small")
    if not re.fullmatch(r"[\w.\-]{2,40}", model):
        raise ValueError("Invalid model name")
    opts += [pre + "lang", lang, pre + "model", model]
    norm.update(lang=lang, model=model)
    vocab = str(p.get("vocab") or "").strip()[:300]
    if vocab:
        opts.append(f"{pre}vocab={vocab}")             # "=" form: a value starting with "-" stays a value
        norm["vocab"] = vocab
    speed = p.get("speed") if p.get("speed") in ("accurate", "fast", "gpu") else "accurate"
    if speed == "fast":
        opts += [pre + "beam", "1"]
    elif speed == "gpu":
        opts += [pre + "device", "mps"]
    if speed != "accurate":
        norm["speed"] = speed
    if p.get("match") == "exact":
        opts += [pre + "match", "exact"]
        norm["match"] = "exact"
    if say:
        win = _num(p, "say_window", 5, 0.5, 600, float, "Speech window")
        cand = _num(p, "candidates", 200, 1, 5000, int, "Candidate frames")
        opts += ["--say-window", str(win), "--candidates", str(cand)]
        norm.update(say_window=win, candidates=cand, say_lang=lang)
        if p.get("all_terms"):
            opts.append("--say-all")
            norm["all_terms"] = True
    elif p.get("all_terms"):
        win = _num(p, "window", 30, 1, 3600, float, "Window")
        opts += ["--all", "--window", str(win)]
        norm.update(all_terms=True, window=win)
    return opts


def build_args(p):
    """Validate GUI parameters; return (findmoment options, normalized params)."""
    engine = "speech" if p.get("engine") == "speech" else "picture"
    index = p.get("index") if p.get("index") in ("auto", "only", "off") else "auto"
    text = str(p.get("text") or "").strip()
    if not text and not (engine == "speech" and index == "only"):
        raise ValueError("Enter the words to search for" if engine == "speech" else "Enter a text prompt")
    if len(text) > 500:
        raise ValueError("The prompt is too long")
    folder = Path(str(p.get("folder") or "").strip()).expanduser()
    if not folder.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    say_text = str(p.get("say") or "").strip()[:500] if engine == "picture" else ""
    opts, norm = [], {"text": text, "folder": str(folder), "engine": engine}

    if engine == "speech":
        opts += _speech_opts(p, norm, say=False)
    elif say_text:
        opts += [f"--say={say_text}"] + _speech_opts(p, norm, say=True)
        norm["say"] = say_text

    if engine == "speech" and index == "only":
        pass  # nothing to rank
    elif p.get("mode") == "threshold" and engine == "picture":
        th = _num(p, "threshold", 0.26, 0.0, 1.0, label="Score")
        mx = _num(p, "max", 50, 1, 1000, int, "Max results")
        opts += ["--threshold", str(th), "--max", str(mx)]
        norm.update(mode="threshold", threshold=th, max=mx)
    else:
        n = _num(p, "num", 20, 1, 1000, int, "Number of results")
        opts += ["-n", str(n)]
        norm.update(mode="num", num=n)

    d_from, d_to = _date(p, "date_from"), _date(p, "date_to")
    if d_from and d_to and d_from > d_to:
        raise ValueError("The 'from' date is after the 'to' date")
    if d_from or d_to:
        opts += ["-d", f"{d_from or ''}..{d_to or ''}"]
        norm.update(date_from=str(d_from or ""), date_to=str(d_to or ""))

    t_from, t_to = str(p.get("time_from") or "").strip(), str(p.get("time_to") or "").strip()
    if t_from or t_to:
        if not (t_from and t_to):
            raise ValueError("Set both the start and the end of the time of day")
        for t in (t_from, t_to):
            try:
                datetime.strptime(t, "%H:%M")
            except ValueError:
                raise ValueError("Times must look like HH:MM")
        opts += ["-t", f"{t_from}-{t_to}"]
        norm.update(time_from=t_from, time_to=t_to)

    if engine == "picture":
        mode = "rate" if p.get("sampling_mode") == "rate" else "every"
        value = _num(p, "sampling", 1, 0.01, 3600, float, "Sampling")
        opts += ["-r" if mode == "rate" else "--every", str(value)]
        norm.update(sampling=value, sampling_mode=mode)

    pad = _num(p, "pad", 3, 0, 120, float, "Clip padding")
    gap = _num(p, "min_gap", 5, 0, 3600, float, "Minimum gap")
    opts += ["--pad", str(pad), "--min-gap", str(gap)]
    norm.update(pad=pad, min_gap=gap)
    for flag, key in (("--no-cache", "no_cache"), ("--hw", "hw")) if engine == "picture" else (("--no-cache", "no_cache"),):
        norm[key] = bool(p.get(key))
        if norm[key]:
            opts.append(flag)
    return opts, norm


# ---------------------------------------------------------------- running

def start_run(params):
    opts, norm = build_args(params)
    rid = secrets.token_hex(4)
    slug = re.sub(r"[^\w]+", "-", (norm["text"] or "index").lower()).strip("-")[:40] or "query"
    run_dir = OUT_ROOT / f"{datetime.now():%Y%m%d-%H%M%S}_{slug}_{rid}"
    script = SPEECH_SCRIPT if norm["engine"] == "speech" else SCRIPT
    argv = [str(PY), "-W", "ignore", str(script), *opts, "--events", "--run-dir", str(run_dir),
            "--", norm["text"], norm["folder"]]
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1, env=env, start_new_session=True)
    run = {"id": rid, "params": norm, "status": "running", "stage": "starting", "progress": None,
           "export": None, "results": [], "run_dir": str(run_dir), "created": time.time(),
           "started": time.time(), "finished": None, "error": None, "log": [], "cache": None,
           "videos": None, "saved": None, "paused_at": None, "paused_total": 0}
    with LOCK:
        RUNS[rid] = run
        PROCS[rid] = proc
        save()
    publish("run", run)
    threading.Thread(target=_watch, args=(run, proc), daemon=True).start()
    return run


def _log(run, line):
    line = line.rstrip()
    if line:
        run["log"].append(line)
        del run["log"][:-200]


def _read_stdout(run, proc, state):
    for line in proc.stdout:
        try:
            ev = json.loads(line)
        except ValueError:
            _log(run, line)
            continue
        kind = ev.pop("event", None)
        with LOCK:
            if kind == "start":
                run["videos"] = ev["videos"]
            elif kind == "stage":
                run["stage"] = ev["name"]
            elif kind == "progress":
                run["progress"] = ev
                publish("run", run, force=False, key=run["id"])
                continue
            elif kind == "cache":
                run["cache"] = ev
            elif kind == "summary":
                run["summary"] = ev
            elif kind == "export":
                run["export"] = ev
                publish("run", run, force=False, key=run["id"])
                continue
            elif kind == "result":
                run["seq"] = run.get("seq", 0) + 1
                run["results"].append(dict(ev, seq=run["seq"]))     # seq: the order they were found in
                _rerank(run)
            elif kind == "unresult":                                  # a live preview that a better moment pushed out
                run["results"] = [r for r in run["results"] if r["jpg"] != ev["jpg"]]
                _rerank(run)
            elif kind == "results":                                   # the final ranking replaces the live list
                old = {r["video"] + "@" + str(r["offset"]): r.get("seq") for r in run["results"]}
                run["results"] = [dict(r, seq=old.get(r["video"] + "@" + str(r["offset"]))) for r in ev["items"]]
                run["rv"] = run.get("rv", 0) + 1
            elif kind == "done":
                state["done"] = True
                run["saved"] = ev["saved"]
            if kind in ("result", "unresult", "results"):
                save()
        publish("run", run)


def _rerank(run):
    """Live results arrive unranked: number them by score, best first (the final list carries its own ranks)."""
    run["results"].sort(key=lambda r: -r["score"])
    for i, r in enumerate(run["results"], 1):
        r["rank"] = i
    run["rv"] = run.get("rv", 0) + 1


def _read_stderr(run, proc):
    for line in proc.stderr:
        with LOCK:
            _log(run, line)


def _watch(run, proc):
    state = {"done": False}
    readers = [threading.Thread(target=_read_stdout, args=(run, proc, state), daemon=True),
               threading.Thread(target=_read_stderr, args=(run, proc), daemon=True)]
    for t in readers:
        t.start()
    rc = proc.wait()
    for t in readers:
        t.join(timeout=5)
    with LOCK:
        if SHUTDOWN:  # the server is stopping and has already recorded this run as interrupted
            return
        run["finished"] = time.time()
        run["paused_at"] = None
        run["stage"] = None
        if run["id"] in CANCELLED:
            run["status"] = "cancelled"
        elif rc == 0 and state["done"]:
            run["status"] = "done"
        else:
            run["status"] = "failed"
            msgs = [l for l in run["log"] if "warning" not in l.lower()]
            run["error"] = (msgs or run["log"] or [f"The search process exited with code {rc}"])[-1]
        PROCS.pop(run["id"], None)
        save()
    publish("run", run)


def cancel_run(rid):
    with LOCK:
        proc = PROCS.get(rid)
        if not proc or proc.poll() is not None:
            return False
        CANCELLED.add(rid)
    _kill_group(proc)
    return True


def pause_run(rid, resume=False):
    """Freeze (SIGSTOP) or continue (SIGCONT) a search and its ffmpeg children."""
    with LOCK:
        run, proc = RUNS.get(rid), PROCS.get(rid)
        if not run or not proc or proc.poll() is not None or run["status"] != ("paused" if resume else "running"):
            return False
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGCONT if resume else signal.SIGSTOP)
        except (ProcessLookupError, PermissionError):
            return False
        now = time.time()
        if resume:
            run["paused_total"] = run.get("paused_total", 0) + now - (run.get("paused_at") or now)
            run["paused_at"], run["status"] = None, "running"
        else:
            run["paused_at"], run["status"] = now, "paused"
    publish("run", run)
    save()
    return True


def _kill_group(proc):
    try:
        pg = os.getpgid(proc.pid)
        os.killpg(pg, signal.SIGTERM)  # also stops its ffmpeg children
        os.killpg(pg, signal.SIGCONT)  # a paused (stopped) process only receives SIGTERM once continued
    except (ProcessLookupError, PermissionError):
        return

    def force():
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    threading.Timer(5, force).start()


def delete_run(rid, files, persist=True):
    cancel_run(rid)
    with LOCK:
        run = RUNS.pop(rid, None)
        if run:
            DISMISSED.add(str(Path(run["run_dir"]).resolve()))
        if persist:
            save()
    if not run:
        return False
    if files:
        d = Path(run["run_dir"]).resolve()
        if OUT_ROOT.resolve() in d.parents:  # never delete outside the results folder
            shutil.rmtree(d, ignore_errors=True)
    publish("deleted", {"id": rid})
    return True


def clear_history(files):
    """Remove every finished run (running ones are kept). Optionally delete their files too."""
    with LOCK:
        ids = [rid for rid, r in RUNS.items() if r["status"] not in ("running", "queued", "paused")]
    for rid in ids:
        delete_run(rid, files, persist=False)
    with LOCK:
        save()
    return len(ids)


# ---------------------------------------------------------------- folder browsing

def list_dir(path):
    p = Path(path or "~").expanduser().resolve()
    if not p.is_dir():
        raise ValueError(f"Not a folder: {p}")
    dirs, videos = [], 0
    try:
        with os.scandir(p) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir():
                        dirs.append(e.name)
                    elif Path(e.name).suffix.lower() in VIDEO_EXTS:
                        videos += 1
                except OSError:
                    pass
    except PermissionError:
        raise ValueError(f"No permission to read {p}")
    dirs.sort(key=str.lower)
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs, "videos": videos}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FindMoment"

    def log_message(self, *a):
        pass

    # -- helpers
    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, status, msg):
        self._json({"error": msg}, status)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 100_000:
            raise ValueError("Request too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def _allowed(self, mutating):
        # Defence against DNS rebinding and cross-site requests: this server controls local files.
        if self.headers.get("Host", "") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            self._err(403, "Bad Host header")
            return False
        if mutating and self.headers.get("X-FM") != "1":
            self._err(403, "Missing X-FM header")
            return False
        return True

    # -- routes
    def do_GET(self):
        if not self._allowed(False):
            return
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/")]
        if u.path == "/":
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/state":
            with LOCK:
                self._json({"runs": list(RUNS.values()), "home": str(Path.home()), "out_root": str(OUT_ROOT)})
        elif u.path == "/api/stream":
            self._stream()
        elif u.path == "/api/ls":
            try:
                self._json(list_dir(parse_qs(u.query).get("path", [""])[0]))
            except ValueError as e:
                self._err(400, str(e))
        elif len(parts) == 3 and parts[0] == "files":
            self._file(parts[1], parts[2])
        else:
            self._err(404, "Not found")

    def do_POST(self):
        if not self._allowed(True):
            return
        parts = urlparse(self.path).path.strip("/").split("/")
        try:
            if parts == ["api", "runs"]:
                run = start_run(self._body())
                self._json(run, 201)
            elif parts == ["api", "history", "clear"]:
                files = parse_qs(urlparse(self.path).query).get("files", ["0"])[0] == "1"
                self._json({"ok": True, "removed": clear_history(files)})
            elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] in ("pause", "resume"):
                self._json({"ok": pause_run(parts[2], resume=parts[3] == "resume")})
            elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "cancel":
                self._json({"ok": cancel_run(parts[2])})
            elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "reveal":
                run = RUNS.get(parts[2])
                if not run or sys.platform != "darwin" or not Path(run["run_dir"]).is_dir():
                    return self._err(404, "Nothing to show")
                subprocess.Popen(["open", run["run_dir"]])
                self._json({"ok": True})
            else:
                self._err(404, "Not found")
        except ValueError as e:
            self._err(400, str(e))
        except Exception as e:  # noqa: BLE001 - report anything else to the page
            self._err(500, f"{type(e).__name__}: {e}")

    def do_DELETE(self):
        if not self._allowed(True):
            return
        u = urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "runs"]:
            files = parse_qs(u.query).get("files", ["0"])[0] == "1"
            self._json({"ok": delete_run(parts[2], files)})
        else:
            self._err(404, "Not found")

    # -- server-sent events
    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        q = queue.Queue()
        with LOCK:
            SUBS.append(q)
            snapshot = [json.dumps(r) for r in RUNS.values()]
        try:
            for data in snapshot:
                self.wfile.write(f"event: run\ndata: {data}\n\n".encode())
            self.wfile.flush()
            while True:
                try:
                    event, data = q.get(timeout=15)
                    self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except OSError:
            pass
        finally:
            with LOCK:
                if q in SUBS:
                    SUBS.remove(q)

    # -- result files (with Range support so videos can seek)
    def _file(self, rid, name):
        run = RUNS.get(rid)
        if not run or "/" in name or name.startswith(".") or Path(name).suffix.lower() not in SERVED_EXTS:
            return self._err(404, "Not found")
        path = Path(run["run_dir"]) / name
        if not path.is_file():
            return self._err(404, "Not found")
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m:
                a, b = m.groups()
                if a == "" and b != "":
                    start = max(0, size - int(b))
                elif a != "":
                    start = int(a)
                    end = min(int(b), size - 1) if b else size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        try:
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except OSError:
            pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global PORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--open", action="store_true", help="open the page in your browser")
    args = ap.parse_args()
    PORT = args.port
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    load()
    import_existing()
    save()
    srv = Server(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"FindMoment GUI running at {url}  (Ctrl+C to stop)", flush=True)
    if args.open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    # Treat SIGTERM (kill, launchd, a closing terminal) like Ctrl+C so searches are never orphaned.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        global SHUTDOWN
        with LOCK:
            SHUTDOWN = True
            procs = list(PROCS.values())
            for r in RUNS.values():  # what the stopped searches had saved stays; they can be restarted
                if r["status"] in ("running", "queued", "paused"):
                    r.update(status="interrupted", stage=None, paused_at=None, finished=time.time(),
                             error="The server was stopped during this run. Press Restart to continue it.")
            save()
        for p in procs:  # don't leave searches running after the GUI stops
            if p.poll() is None:
                _kill_group(p)
        srv.server_close()


if __name__ == "__main__":
    main()
