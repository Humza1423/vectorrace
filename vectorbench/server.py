"""Loopback only. No path, shell, file-writing or remote operations on request."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .index import Config, require

ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


def create_server(db, port):
    require(port, 0, 65535)

    class Handler(BaseHTTPRequestHandler):
        timeout = 6

        def log_message(self, *args):
            pass

        def trusted(self):
            host = self.headers.get("Host", "")
            return (
                host
                in (f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}")
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def respond(self, data, status=200, mime="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; img-src 'self' data:; base-uri 'none'; form-action 'self'",
            )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.trusted():
                return self.respond({}, 403)
            if self.path in ASSETS:
                file, mime = ASSETS[self.path]
                return self.respond((Path(__file__).parent / "ui" / file).read_bytes(), mime=mime)
            if self.path == "/info":
                examples = (
                    ["zip archive write", "thread lock", "temporary directory"]
                    if "modules" in db.source
                    else []
                )
                return self.respond({**db.info(), "examples": examples})
            return self.respond({}, 404)

        def do_POST(self):
            if not self.trusted() or self.headers.get_content_type() != "application/json":
                return self.respond({}, 403)
            if self.path != "/compare":
                return self.respond({}, 404)
            try:
                length = require(int(self.headers.get("Content-Length", "0")), 1, 4096)
                obj = json.loads(self.rfile.read(length))
                cfg = Config(**obj["options"])
                result = db.compare(obj["query"], cfg)
                return self.respond(result)
            except (ValueError, TypeError, KeyError, RecursionError):
                return self.respond(
                    {
                        "error": "Use 1 to 320 characters with at least one term in the index. Check search settings."
                    },
                    400,
                )

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(db, port):
    with create_server(db, port) as server:
        print(f"VectorBench at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
