import json
import tempfile
import unittest
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

from vectorbench.bench import benchmark
from vectorbench.corpus import load_jsonl
from vectorbench.index import Index
from vectorbench.server import create_server


class BenchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "input.jsonl"
        path.write_text(
            '{"id":"x","title":"<i>Blue</i>","text":"sky"}\n{"id":"y","title":"Green","text":"forest"}'
        )
        self.db = Index(*load_jsonl(path))

    def test_comparison(self):
        result = benchmark(self.db, ["blue sky", "green forest"], 2)
        for run in result["runs"]:
            self.assertEqual(len(run["results"]), 2)
            self.assertLessEqual(run["mean_recall"], 1)
            self.assertGreaterEqual(run["exact"]["p95_ms"], run["exact"]["median_ms"])
            self.assertEqual(len(run["results"][0]["approx_ms"]), 2)
        with self.assertRaises(ValueError):
            benchmark(self.db, [], 2)

    def test_http(self):
        with create_server(self.db, 0) as srv:
            t = Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                host, port = srv.server_address
                self.assertEqual(host, "127.0.0.1")
                con = HTTPConnection(host, port, timeout=3)

                def call(method, path, status, payload=None, origin=None):
                    headers = {
                        "Content-Type": "application/json",
                        "Origin": origin or f"http://{host}:{port}",
                    }
                    con.request(method, path, json.dumps(payload) if payload else None, headers)
                    response = con.getresponse()
                    self.assertEqual(response.status, status)
                    return json.loads(response.read())

                call("GET", "/unknown", 404)
                call("GET", "/info", 403, origin="https://other.example")
                self.assertEqual(call("GET", "/info", 200)["documents"], 2)
                request = {"query": "blue", "options": {}}
                self.assertEqual(call("POST", "/compare", 200, request)["exact"][0]["id"], "x")
                call("POST", "/compare", 400, dict(request, options={"bits": 15}))
                call("POST", "/compare", 400, dict(request, query="unseen"))
            finally:
                srv.shutdown()
                t.join()
