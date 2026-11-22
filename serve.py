"""Hardened local/static HTTP server for Nearword."""

from __future__ import annotations

import threading
import time
import urllib.parse
from collections import defaultdict, deque
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8765
WEB_DIR = (Path(__file__).resolve().parent / "web").resolve()

# Sliding-window rate limit: max requests per IP per 60 seconds
RATE_LIMIT_MAX = 180
RATE_LIMIT_WINDOW = 60.0

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


class RateLimiter:
    def __init__(self, max_requests: int, window_sec: float) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self._lock:
            q = self._hits[ip]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True


_limiter = RateLimiter(RATE_LIMIT_MAX, RATE_LIMIT_WINDOW)


class HardenedHandler(SimpleHTTPRequestHandler):
    server_version = "Nearword"
    sys_version = ""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", CSP_HEADER)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
        )
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def _check_request_safety(self) -> bool:
        client_ip = self.client_address[0] if self.client_address else "unknown"
        if not _limiter.allow(client_ip):
            self.send_response(HTTPStatus.TOO_MANY_REQUESTS)
            self.send_header("Retry-After", "60")
            self.end_headers()
            self.wfile.write(b"Too many requests. Please slow down.")
            return False

        raw_path = urllib.parse.unquote(self.path.split("?", 1)[0])
        if "\x00" in raw_path or "\\" in raw_path:
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid path")
            return False

        # Block hidden dotfiles and traversal segments
        segments = [seg for seg in raw_path.split("/") if seg]
        if any(seg in (".", "..") or seg.startswith(".") for seg in segments):
            self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
            return False

        # Ensure resolved target stays strictly inside WEB_DIR
        target = (WEB_DIR / Path(*segments)).resolve() if segments else WEB_DIR
        if target != WEB_DIR and WEB_DIR not in target.parents:
            self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
            return False

        return True

    def list_directory(self, path: str):
        # Never expose directory indexes (e.g. /data/rankings/)
        self.send_error(HTTPStatus.FORBIDDEN, "Directory listing is disabled")
        return None

    def do_GET(self) -> None:
        if not self._check_request_safety():
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if not self._check_request_safety():
            return
        super().do_HEAD()


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), HardenedHandler)
    print(f"Nearword (hardened) running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
