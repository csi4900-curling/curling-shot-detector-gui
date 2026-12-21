#!/usr/bin/env python3
"""Development gateway: the nginx gateway of apps/gui, in Python, for running without Docker.

Serves apps/gui/web/ and forwards, like apps/gui/gateway/default.conf.template:

    /api/single/...  -> CSD_SINGLE_URL  (default http://127.0.0.1:8102), prefix stripped
    /api/multi/...   -> CSD_MULTI_URL   (default http://127.0.0.1:8103), prefix stripped
    /api/...         -> CSD_BACKEND_URL (default http://127.0.0.1:8001), unchanged

When a service does not answer, its prefix gets 503 {"error": ..., "no_backend": true}, as
from nginx. Bodies are streamed both ways (uploads of any size, video Range requests).
Standard library only.

    python3 scripts/dev_gateway.py [--port 8000] [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "apps" / "gui" / "web"
HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te",
       "trailer", "upgrade"}


def routes() -> list[tuple[str, str, bool, str]]:
    """(prefix, base URL, strip prefix, name for the 503 message), most specific first."""
    env = os.environ.get
    return [
        ("/api/single/", env("CSD_SINGLE_URL", "http://127.0.0.1:8102"), True, "static camera service"),
        ("/api/multi/", env("CSD_MULTI_URL", "http://127.0.0.1:8103"), True, "multi-camera service"),
        ("/api/", env("CSD_BACKEND_URL", "http://127.0.0.1:8001"), False, "backend"),
    ]


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _route(self):
        for prefix, base, strip, name in routes():
            if self.path.startswith(prefix):
                path = "/" + self.path[len(prefix):] if strip else self.path
                return base.rstrip("/"), path, name
        return None

    def _no_backend(self, base: str, name: str) -> None:
        body = json.dumps({"error": f"no {name} is running at {base}", "no_backend": True}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _proxy(self) -> None:
        base, path, name = self._route()
        url = urllib.parse.urlsplit(base)
        conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(url.hostname, url.port, timeout=600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        length = int(self.headers.get("Content-Length") or 0)
        try:
            conn.putrequest(self.command, path, skip_host=True, skip_accept_encoding=True)
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            left = length
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                conn.send(chunk)
                left -= len(chunk)
            resp = conn.getresponse()
        except OSError:
            conn.close()
            if length and left > 0:
                self.close_connection = True
            self._no_backend(base, name)
            return
        self.send_response(resp.status, resp.reason)
        chunked = resp.getheader("Content-Length") is None and self.command != "HEAD" \
            and resp.status not in (204, 304)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            if self.command != "HEAD":
                while chunk := resp.read1(1 << 16) if hasattr(resp, "read1") else resp.read(1 << 16):
                    if chunked:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    else:
                        self.wfile.write(chunk)
                if chunked:
                    self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        finally:
            conn.close()

    def _dispatch(self, static) -> None:
        if self.path.startswith("/api/"):
            self._proxy()
        else:
            static()

    def do_GET(self):  # noqa: N802
        self._dispatch(super().do_GET)

    def do_HEAD(self):  # noqa: N802
        self._dispatch(super().do_HEAD)

    def do_POST(self):  # noqa: N802
        self._dispatch(lambda: self.send_error(405))

    do_PUT = do_DELETE = do_PATCH = do_POST

    def log_message(self, fmt, *args):
        if not os.environ.get("CSD_QUIET"):
            super().log_message(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CSD_PORT", "8000")))
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"GUI on http://{a.host}:{a.port}/ (serving {WEB})")
    for prefix, base, _, _ in routes():
        print(f"  {prefix:<14} -> {base}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
