"""Local-only MinePilot dashboard. All observations are supplied by the runner."""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


class _Series:
    """All-time counters and a bounded chart tail for each mode / difficulty."""

    def __init__(self):
        self.games = self.wins = 0
        self.win_time = self.rewards = 0.0
        self.tail = deque(maxlen=160)
        self.window = deque(maxlen=20)

    def add(self, episode):
        self.games += 1
        if episode["win"]:
            self.wins += 1
            self.win_time += episode["seconds"]
        self.rewards += episode["reward"]
        self.window.append(episode)
        self.tail.append(
            dict(
                episode,
                rate=sum(e["win"] for e in self.window) / len(self.window),
                avg=sum(e["reward"] for e in self.window) / len(self.window),
            )
        )

    def data(self):
        return {
            "games": self.games,
            "wins": self.wins,
            "mean_seconds": self.win_time / self.wins if self.wins else None,
            "mean_reward": self.rewards / self.games if self.games else None,
            "tail": list(self.tail),
        }


class _Run:
    def __init__(self, root):
        self.root = root
        self.series = defaultdict(_Series)
        self.lock = threading.Lock()
        self.inode, self.offset = None, 0
        self.last_mode = ""
        self.skipped = 0

    def _history(self):
        path = self.root / "episodes.jsonl"
        if not path.is_file() or path.is_symlink():
            return
        stat = path.stat()
        if stat.st_ino != self.inode or stat.st_size < self.offset:
            self.inode, self.offset = stat.st_ino, 0
            self.series.clear()
            self.last_mode, self.skipped = "", 0
        if stat.st_size == self.offset:
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            # A writer can still be flushing the final line. Retry next poll.
            while self.offset < stat.st_size:
                raw = stream.readline()
                if not raw.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                try:
                    row = json.loads(raw)
                    mode = str(row["mode"])
                    level = str(row.get("level", ""))
                    ep = {
                        "episode": int(row["episode"]),
                        "win": bool(row["win"]),
                        "seconds": float(row["seconds"]),
                        "reward": float(row["reward"]),
                        "steps": int(row["steps"]),
                        "updates": int(row["updates"]),
                        "level": level,
                        "loss": None if row.get("loss") is None else float(row["loss"]),
                    }
                    if not all(math.isfinite(x) for x in (ep["seconds"], ep["reward"], ep["loss"] or 0)):
                        raise ValueError("nonfinite metric")
                except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
                    self.skipped += 1
                    continue
                self.series[mode, ""].add(ep)
                if level:
                    self.series[mode, level].add(ep)
                self.last_mode = mode

    def state(self, query):
        with self.lock:
            self._history()
            latest = {}
            age = frame = None
            path = self.root / "latest.json"
            try:
                if not path.is_symlink():
                    latest = json.loads(path.read_bytes())
                    age = max(0, time.time() - path.stat().st_mtime)
                    if latest.get("image"):
                        frame = str((self.root / "frame.jpg").stat().st_mtime_ns)
            except (ValueError, OSError):
                pass
            active = latest.get("mode") or self.last_mode
            mode = query.get("mode", [""])[0] or active
            level = query.get("level", [""])[0]
            if (mode, level) not in self.series:
                level = ""
            group = self.series.get((mode, level), _Series())
            choices = list(self.series)
            if active and (active, "") not in choices:
                choices.append((active, ""))
            return {
                "latest": latest,
                "age": age,
                "frame": frame,
                "paused": (self.root / "PAUSE").exists(),
                "stop": (self.root / "STOP").exists(),
                "selected": [mode, level],
                "choices": choices,
                "stats": group.data(),
                "skipped": self.skipped,
            }

    def control(self, action):
        with self.lock:
            pause = self.root / "PAUSE"
            stop = self.root / "STOP"
            if action == "stop":
                if not stop.exists():
                    stop.touch(exist_ok=False)
                pause.unlink(missing_ok=True)
            elif action == "pause" and not stop.exists():
                if not pause.exists():
                    pause.touch(exist_ok=False)
            elif action == "resume":
                pause.unlink(missing_ok=True)


def serve(run_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    """Start a local HTTP server. Call shutdown() and server_close() when done."""
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = _Run(root)
    html = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _local(self, write=False):
            host = self.headers.get("Host")
            port = self.server.server_port
            valid = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if port == 80:
                valid |= {"127.0.0.1", "localhost"}
            return host in valid and (not write or self.headers.get("Origin") == "http://" + host)

        def _reply(self, body=b"", mime="text/plain", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionError, TimeoutError):
                pass

        def do_GET(self):
            if not self._local():
                return self._reply(code=403)
            url = urlsplit(self.path)
            if url.path == "/":
                return self._reply(html, "text/html; charset=utf-8")
            if url.path == "/api/state":
                data = run.state(parse_qs(url.query))
                return self._reply(json.dumps(data, allow_nan=False).encode(), "application/json")
            if url.path == "/frame.jpg":
                frame = root / "frame.jpg"
                if not frame.is_symlink():
                    try:
                        return self._reply(frame.read_bytes(), "image/jpeg")
                    except OSError:
                        pass
            self._reply(code=404)

        def do_POST(self):
            if not self._local(write=True):
                return self._reply(code=403)
            if self.path not in ("/api/pause", "/api/resume", "/api/stop"):
                return self._reply(code=404)
            try:
                run.control(self.path.rsplit("/", 1)[-1])
            except OSError:
                return self._reply(code=409)
            self._reply(code=204)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, name="minepilot-dashboard", daemon=True)
    thread.start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查看 MinePilot 训练或实战记录")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.run_dir.is_dir():
        parser.error("指定的记录目录不存在")
    dashboard = serve(args.run_dir, args.port)
    print(f"http://127.0.0.1:{dashboard.server_port}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        dashboard.shutdown()
        dashboard.server_close()
