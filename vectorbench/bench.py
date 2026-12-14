"""Paired measurements for fixed query vectors in a warm process."""

import math
import platform
import statistics
from dataclasses import asdict
from time import perf_counter_ns

from .exact import recall
from .index import Config, elapsed, require

QUERIES = [
    "zip archive write",
    "return a random sample",
    "copy file metadata",
    "parse a syntax tree",
    "base64 encode",
    "thread lock",
    "create a temporary directory",
    "format log message",
    "calendar month",
    "read binary stream",
    "unpack archive",
    "json decode error",
    "start a subprocess",
    "remove duplicate items",
    "resolve symbolic link",
    "compute mean variance",
]
SWEEP = [
    Config(9, 6, 0),
    Config(9, 6, 1),
    Config(9, 6, 2),
    Config(6, 6, 1),
    Config(6, 6, 2),
    Config(4, 12, 2),
]


def timing(samples):
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def benchmark(db, queries, repeats):
    require(repeats, 1, 100)
    if not 1 <= len(queries) <= 100:
        raise ValueError("supply 1 to 100 queries")
    vectors = [db.encode(text) for text in queries]
    runs = []
    for cfg in SWEEP:
        t = perf_counter_ns()
        db._cache.clear()
        db.buckets(cfg.bits)
        bucket_ms = elapsed(t)
        rows = []
        exact_times = []
        approx_times = []
        for text, q in zip(queries, vectors, strict=True):
            exact = db.exact(q, cfg.k)
            approx, candidates, _ = db.approximate(q, cfg)
            row = {
                "query": text,
                "recall": recall(exact, approx),
                "candidates": len(candidates),
                "exact_ids": [i for i, _ in exact],
                "approx_ids": [i for i, _ in approx],
                "exact_ms": [],
                "approx_ms": [],
            }
            for trial in range(repeats):
                for method in ("exact", "approx") if trial % 2 == 0 else ("approx", "exact"):
                    start = perf_counter_ns()
                    if method == "exact":
                        db.exact(q, cfg.k)
                    else:
                        db.approximate(q, cfg)
                    duration = elapsed(start)
                    row[method + "_ms"].append(duration)
            exact_times.extend(row["exact_ms"])
            approx_times.extend(row["approx_ms"])
            rows.append(row)
        runs.append(
            {
                "config": asdict(cfg),
                "bucket_build_ms": bucket_ms,
                "mean_recall": statistics.mean(r["recall"] for r in rows),
                "mean_candidates": statistics.mean(r["candidates"] for r in rows),
                "exact": timing(exact_times),
                "approx": timing(approx_times),
                "results": rows,
            }
        )
    return {
        "index": db.info(),
        "python": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "warmups": 1,
        "repeats": repeats,
        "runs": runs,
    }
