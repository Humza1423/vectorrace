import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

from vectorbench.race.cli import main
from vectorbench.race.engine import Config, evaluate


class TestWorkload(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.docs = self.dir / "docs"
        self.tasks = self.dir / "queries"
        self.store(
            self.docs,
            [
                {"id": str(i), "vector": [x], "model": "v1"}
                for i, x in enumerate([0, 1, 2, 17, 18, 19])
            ],
        )
        self.store(self.tasks, [{"id": "q", "vector": [8], "model": "v1", "expected": ["5"]}])
        self.cfg = Config(metric="l2", lists=2, probes=(1, 2), k=5, trace_limit=2)

    def store(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def compute(self):
        return evaluate(self.docs, self.tasks, self.cfg)

    def test_explains_missing(self):
        session = self.compute()
        q = session["entries"][0]
        failed = q["ivf"]["1"]
        self.assertGreater(len(failed["missing"]), 0)
        active = q["routes"][0]["list"]
        self.assertEqual(
            failed["missing"], [r["id"] for r in q["exact"]["hits"] if r["list"] != active]
        )
        self.assertEqual(q["ivf"]["2"]["recall"], 1)
        self.assertEqual(q["ivf"]["2"]["task_recall"], 0)
        self.assertEqual(len(q["visits"]), 2)
        self.assertEqual(session["id"], self.compute()["id"])

    def test_malformed(self):
        for bad in [
            b"",
            b'{"id":"ok","id":"twice","vector":[1]}',
            b"{}",
            b"{",
            b"\xff",
            b'{"id":"a","vector":[NaN]}',
            b'{"id":"a","vector":[true]}',
            b'{"id":"a","vector":[1e99]}',
        ]:
            self.tasks.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.compute()

    def test_reject_invalid_queries(self):
        default = {"id": "q", "vector": [1], "model": "v1"}
        for changes in [
            {"model": "v2"},
            {"vector": [1, 2]},
            {"expected": ["?"]},
            {"split": "tune"},
            {"label": "\t"},
        ]:
            self.store(self.tasks, [default | changes])
            with self.assertRaises(ValueError):
                self.compute()
        for row in (default, default | {"id": "q2", "split": "tune"}):
            self.store(self.tasks, [default, row])
            with self.assertRaises(ValueError):
                self.compute()

    def test_cli_gate_and_repeat(self):
        params = [
            "compare",
            str(self.docs),
            str(self.tasks),
            "--metric",
            "l2",
            "--lists",
            "2",
            "--check",
        ]
        out = self.dir / "fail"
        args = ["rerun", str(self.docs), str(self.tasks), str(out / "recipe.json")]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main([*params, "1", "--out", str(out)]), 3)
            self.assertEqual(main([*args, "--out", str(self.dir / "again")]), 3)
            self.assertEqual(main([*params, "2", "--out", str(self.dir / "pass")]), 0)
            self.assertEqual(main([*params, "2", "--out", str(out)]), 2)
            self.tasks.write_text(self.tasks.read_text() + "\n")
            self.assertEqual(main([*args, "--out", str(self.dir / "changed")]), 2)
        self.assertFalse((self.dir / "changed").exists())
        self.assertFalse(json.loads((out / "report.json").read_text())["gate"]["pass"])

    def test_no_html_injection(self):
        self.store(
            self.tasks,
            [
                {
                    "id": "q",
                    "vector": [8],
                    "model": "v1",
                    "label": "</script><script>alert(1)</script>",
                }
            ],
        )
        from vectorbench.race.cli import render

        html = render(self.compute())
        self.assertNotIn("<script>alert", html)
        self.assertIn(r"\u003c/script>", html)

    def test_bad_config_and_memory(self):
        for bad in [
            {"min_recall": float("nan")},
            {"min_worst": -1},
            {"max_p95_us": float("inf")},
            {"probes": (1, 1)},
            {"probes": (2, 1)},
            {"k": True},
            {"check": 3},
            {"check": True},
            {"seed": -1},
            {"iterations": 0},
            {"memory_mib": 0},
            {"repeats": 10000, "memory_mib": 1},
        ]:
            with self.assertRaises(ValueError):
                evaluate(self.docs, self.tasks, replace(self.cfg, **bad))

    def test_labeled_heldout_and_infeasible(self):
        rows = [
            {"id": "tune", "split": "tune", "vector": [1], "model": "v1"},
            {
                "id": "test",
                "vector": [19],
                "model": "v1",
                "expected": ["4", "5"],
                "metadata": {"key": "OMIT-ME"},
            },
        ]
        self.store(self.tasks, rows)
        r = evaluate(self.docs, self.tasks, replace(self.cfg, check="auto", probes=(1,)))
        self.assertEqual(r["recommendation"], {"basis": "tune", "probes": None})
        self.assertFalse(r["gate"]["pass"])
        setting = r["tables"]["test"]["settings"][0]
        self.assertEqual((setting["mrr"], setting["task_recall"]), (1, 1))
        self.assertNotIn("OMIT-ME", json.dumps(r))
        rows[0]["vector"] = [-0.0]
        rows[1]["vector"] = [0.0]
        self.store(self.tasks, rows)
        with self.assertRaises(ValueError):
            self.compute()
