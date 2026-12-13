"""Serve the explorer live from run folders: `olexp serve`.

The server builds a run's data on first request and caches it per file fingerprint. A
watcher thread fingerprints every run every two seconds; a change drops that run's cache
and sends a `run` event to every open page, which refetches what it shows. New and removed
runs send a `runs` event. Nothing is written into a run folder. The server binds to
127.0.0.1 and refuses requests whose Host or Origin is not this server, so other web pages
cannot read runs or save run sets through it.
"""

import json
import mimetypes
import queue
import threading
import time
import webbrowser
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import build, details, runs
from .common import dumps

WEB = Path(__file__).with_name("web")
VERSION = "1"


class Explorer:
    """Builds and caches run data, tracks changes and fans out events."""

    def __init__(self, workspace, interval=2.0):
        self.ws = workspace
        self.interval = interval
        self.cache = {}
        self.locks = defaultdict(threading.Lock)
        self.fps = {}
        self.deadlines = {}
        self.set_files = None
        self.subscribers = set()
        self.sub_lock = threading.Lock()
        self.started = time.time()
        self._stop = threading.Event()

    # ------------------------------------------------------------ data

    def ref(self, rid):
        ref = self.ws.runs().get(rid)
        if ref is None:
            raise KeyError(rid)
        return ref

    def entry(self, rid):
        ref = self.ref(rid)
        with self.locks[rid]:
            e = self.cache.get(rid)
            now = time.time()
            if e and now - e["checked"] < 1.0:
                return e
            fp = runs.fingerprint(ref["path"])
            if e and e["fp"] == fp:
                e["checked"] = now
                return e
            core = build.build_core(ref["path"], rid, ref["rel"])
            e = {"fp": fp, "checked": now, "core": core, "files": {}}
            self.cache[rid] = e
            return e

    def status(self, rid):
        ref = self.ref(rid)
        if ref["kind"] == "snapshot":
            f = ref["path"] / "status.json"
            st = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"phase": "complete"}
            return {**st, "id": rid, "rel": ref["rel"], "snapshot": True, "active": False}
        return runs.status(ref["path"], rid, ref["rel"])

    def file(self, rid, name, set_id=None):
        """JSON bytes for one data file, or None."""
        ref = self.ref(rid)
        if ref["kind"] == "snapshot":
            f = ref["path"] / f"{name}.json"
            if not f.is_file() or f.parent != ref["path"]:
                return None
            if name == "catalog":
                cat = json.loads(f.read_text(encoding="utf-8"))
                cat.setdefault("run", {})["id"] = rid
                cat["studies"] = details.library(details.available(details.root_for(ref)))
                return dumps(cat).encode()
            return f.read_bytes()
        e = self.entry(rid)
        core = e["core"]
        # Set labels and claims change independently of the run fingerprint.
        scoped = name in ("findings", "catalog")
        if not scoped and name in e["files"]:
            return e["files"][name]
        if name == "findings":
            claims = self.ws.claims_for(set_id, rid)
            if not claims:
                return None
            from . import findings

            obj = findings.build(claims, core)
        elif name == "catalog":
            claims = self.ws.claims_for(set_id, rid)
            obj = json.loads(dumps(core["catalog"]))
            for m in obj["modules"]:
                if m["id"] == "findings":
                    m["state"] = "built" if claims else "missing"
                    m["files"] = ["findings"] if claims else []
                    m["meta"] = {"count": str(len(claims)), "text": f"{len(claims)} findings"} if claims else None
            s = self.ws.get(set_id) if set_id else None
            obj["run"]["label"] = (s or {}).get("labels", {}).get(rid)
            obj["headline"] = (s or {}).get("headline", [])
        elif name in core and not name.startswith("_"):
            obj = core[name]
        else:
            obj = build.build_lazy(core, name)
        if obj is None:
            return None
        data = dumps(obj).encode()
        if not scoped:
            e["files"][name] = data
        return data

    # ------------------------------------------------------------ events

    def subscribe(self):
        q = queue.Queue(maxsize=256)
        with self.sub_lock:
            self.subscribers.add(q)
        return q

    def unsubscribe(self, q):
        with self.sub_lock:
            self.subscribers.discard(q)

    def publish(self, event):
        with self.sub_lock:
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

    def poll(self):
        """One watcher pass: fingerprint every run, publish what changed."""
        known = self.ws.runs(refresh=True)
        live = {rid: ref for rid, ref in known.items() if ref["kind"] == "run"}
        if set(live) != set(self.fps):
            self.publish({"type": "runs", "ids": sorted(live)})
        sets = [(p.name, p.stat().st_mtime_ns) for p in self.ws.set_files()]
        if self.set_files is not None and self.set_files != sets:
            self.publish({"type": "sets"})
        self.set_files = sets
        for rid in self.fps.keys() - live.keys():
            del self.fps[rid]
            self.deadlines.pop(rid, None)
            with self.locks[rid]:
                self.cache.pop(rid, None)
        for rid, ref in live.items():
            now = time.time()
            fp = runs.fingerprint(ref["path"])
            previous = self.fps.get(rid)
            if previous == fp and now < self.deadlines.get(rid, float("inf")):
                continue
            self.fps[rid] = fp
            with self.locks[rid]:
                self.cache.pop(rid, None)
            try:
                st = self.status(rid)
                deadlines = [s["updated"] + delay for s in st["stages"] if s["state"] == "running"
                             for delay in (runs.ACTIVE, runs.STALLED)]
                deadlines.extend(j["updated"] + runs.STALLED for j in st["jobs"] if j["state"] == "running")
                self.deadlines[rid] = min((t for t in deadlines if t > now), default=float("inf"))
            except Exception as e:  # noqa: BLE001 - isolate broken or in-progress runs.
                st = {"id": rid, "phase": "error", "error": str(e)}
                self.deadlines[rid] = now + self.interval
            if previous is not None:
                self.publish({"type": "run", "id": rid, "status": st, "at": now})

    def watch(self):
        while not self._stop.wait(self.interval):
            try:
                self.poll()
            except Exception as e:  # noqa: BLE001 - keep the watcher alive after reporting a poll failure.
                print("watcher:", type(e).__name__, e, flush=True)

    def start(self):
        self.poll()
        threading.Thread(target=self.watch, name="olexp-watch", daemon=True).start()

    def stop(self):
        self._stop.set()


class Handler(BaseHTTPRequestHandler):
    server_version = "olexp/" + VERSION
    explorer = None  # set by make_server
    allowed_hosts = frozenset()
    quiet = False

    def handle(self):
        # A navigation can close an idle keep-alive or event stream between requests.
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    # ------------------------------------------------------------ plumbing

    def _send(self, status, body=b"", ctype="application/json; charset=utf-8", cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status=HTTPStatus.OK):
        self._send(status, dumps(obj).encode())

    def _error(self, status, message):
        self._json({"error": message}, status)

    def _host_ok(self):
        host = (self.headers.get("Host") or "").lower()
        if host not in self.allowed_hosts:
            self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header")
            return False
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() not in self.allowed_hosts:
            self._error(HTTPStatus.FORBIDDEN, "Cross-origin request refused")
            return False
        return True

    # ------------------------------------------------------------ routes

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return
        url = urlsplit(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            if parts == ["explorer.json"]:
                # The app reads explorer.json first; a live server answers it so that
                # neither a static host nor this server logs a 404 at start-up.
                return self._api(["info"], query)
            if not parts or parts[0] != "api":
                if parts and parts[0] == "classic":
                    return self._classic(parts[1:])
                return self._static(parts)
            return self._api(parts[1:], query)
        except KeyError as e:
            self._error(HTTPStatus.NOT_FOUND, f"Unknown {e}")
        except BrokenPipeError:
            pass
        except Exception as e:  # noqa: BLE001 - respond with an HTTP error at the request boundary.
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def do_PUT(self):
        if not self._host_ok():
            return
        parts = [unquote(p) for p in urlsplit(self.path).path.split("/") if p]
        if len(parts) != 3 or parts[:2] != ["api", "sets"]:
            return self._error(HTTPStatus.NOT_FOUND, "Use PUT /api/sets/<id>")
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON")
        size = int(self.headers.get("Content-Length") or 0)
        if size > 1_000_000:
            return self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Too large")
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
            saved = self.explorer.ws.save(parts[2], body.get("title"), body.get("description"), list(body.get("runs") or []))
        except (ValueError, TypeError) as e:
            return self._error(HTTPStatus.BAD_REQUEST, str(e))
        self.explorer.publish({"type": "sets"})
        self._json(saved)

    def _api(self, parts, query):
        ex = self.explorer
        if parts == ["info"]:
            return self._json({"mode": "live", "version": VERSION, "workspace": ex.ws.base.name, "started": ex.started, "now": time.time()})
        if parts == ["sets"]:
            return self._json(ex.ws.sets())
        if len(parts) == 2 and parts[0] == "sets":
            s = ex.ws.get(parts[1])
            if s is None:
                raise KeyError(f"set {parts[1]}")
            return self._json({k: v for k, v in s.items() if k != "findings"} | {"findings": len(s["findings"])})
        if parts == ["runs"]:
            out = []
            for rid in ex.ws.runs():
                try:
                    out.append(ex.status(rid))
                except Exception as e:  # noqa: BLE001 - preserve every other run in this response.
                    out.append({"id": rid, "phase": "error", "error": f"{type(e).__name__}: {e}"})
            return self._json(out)
        if len(parts) == 3 and parts[0] == "runs" and parts[2] == "status":
            return self._json(ex.status(parts[1]))
        if len(parts) == 4 and parts[0] == "runs" and parts[2] == "data" and parts[3].endswith(".json"):
            data = ex.file(parts[1], parts[3][: -len(".json")], query.get("set"))
            if data is None:
                return self._error(HTTPStatus.NOT_FOUND, f"{parts[3]} is not available for this run")
            return self._send(HTTPStatus.OK, data)
        if parts == ["events"]:
            return self._events()
        raise KeyError("/".join(parts))

    def _events(self):
        q = self.explorer.subscribe()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            self.wfile.write(b"retry: 3000\n\n")
            self.wfile.flush()
            while True:
                try:
                    ev = q.get(timeout=15)
                    msg = f"event: {ev['type']}\ndata: {dumps(ev)}\n\n"
                except queue.Empty:
                    msg = ": ping\n\n"
                self.wfile.write(msg.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.explorer.unsubscribe(q)

    def _static(self, parts):
        if parts == ["favicon.ico"]:
            parts = ["favicon.svg"]
        rel = "/".join(parts) or "index.html"
        path = (WEB / rel).resolve()
        if not path.is_relative_to(WEB.resolve()) or not path.is_file():
            raise KeyError(rel)
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith(("javascript", "json")):
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, path.read_bytes(), ctype, cache="no-cache")

    def _classic(self, parts):
        if len(parts) < 2:
            raise KeyError("classic page")
        ref = self.explorer.ref(parts[0])
        rel = "/".join(parts[1:])
        root = details.root_for(ref)
        files = details.available(root)
        if ref["kind"] == "run" and not files and rel == "index.html":
            # Local single-page reports predate the study library.
            path = root / rel
            if not path.is_file() or path.is_symlink():
                raise KeyError(rel)
            body = path.read_bytes()
        else:
            body = details.read(root, rel, parts[0], files)
        ctype = mimetypes.guess_type(rel)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, body, ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""), cache="no-cache")


def make_server(workspace, host="127.0.0.1", port=8765, quiet=False, interval=2.0):
    explorer = Explorer(workspace, interval=interval)
    bound = type("BoundHandler", (Handler,), {"explorer": explorer, "quiet": quiet})
    httpd = ThreadingHTTPServer((host, port), bound)
    httpd.daemon_threads = True
    actual = httpd.server_address[1]
    bound.allowed_hosts = {f"{n}:{actual}" for n in {host, "127.0.0.1", "localhost", "[::1]"}}
    explorer.start()
    return httpd, explorer


def serve(workspace, host="127.0.0.1", port=8765, open_browser=False, path=""):
    httpd, explorer = make_server(workspace, host, port)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{httpd.server_address[1]}/{path}"
    n = len(workspace.runs())
    print(f"Olmicro Explorer at {url}  ({n} runs; watching {', '.join(str(r) for r in workspace.roots)})", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        explorer.stop()
        httpd.server_close()
