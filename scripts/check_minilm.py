"""Independently rescore the CPython experiment and check every reported IVF exclusion."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np


def rows(path, digest):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"input mismatch for {path.name}")
    return [json.loads(line) for line in contents.splitlines()]


def normalized(values):
    matrix = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(matrix.astype(np.float64), axis=-1, keepdims=True)
    return (matrix / norms).astype(np.float32).astype(np.float64)


def verify(inputs, report):
    docs = sorted(
        rows(inputs / "vectors.jsonl", report["hashes"]["documents"]), key=lambda d: d["id"]
    )
    queries = rows(inputs / "queries.jsonl", report["hashes"]["queries"])
    assert report["config"]["metric"] == "cosine"
    assert report["labels"] == [[d["id"], d["label"]] for d in docs]
    ids = [d["id"] for d in docs]
    matrix = normalized([d["vector"] for d in docs])
    assert matrix.shape == (1630, report["dimensions"])
    assert len(queries) == 23
    worst_error = 0.0
    for task, q in zip(queries, report["entries"], strict=True):
        assert (task["id"], task["label"], task["split"]) == (q["id"], q["label"], q["split"])
        scores = matrix @ normalized(task["vector"])
        ordered = np.argsort(-scores, kind="stable")[:5]
        assert [ids[i] for i in ordered] == [hit["id"] for hit in q["exact"]["hits"]]
        error = np.max(np.abs(scores[ordered] - [h["score"] for h in q["exact"]["hits"]]))
        worst_error = max(worst_error, float(error))
        assert error < 1e-10
        for count, actual in q["ivf"].items():
            visited = {c["list"] for c in q["routes"][: int(count)]}
            assert actual["missing"] == [
                h["id"] for h in q["exact"]["hits"] if h["list"] not in visited
            ]
            assert actual["candidates"] == sum(report["sizes"][i] for i in visited)
        assert q["exact"]["hits"] == q["ivf"]["16"]["hits"]
    print(
        f"{report['dimensions']}D · {len(queries) * 5} exact scores checked, max absolute error {worst_error:.3g}"
    )


def check(base, neural, report):
    data = json.loads(report.read_bytes())
    assert data["labels"] == base["labels"]
    assert [(q["id"], q["label"], q["split"]) for q in base["entries"]] == [
        (q["id"], q["label"], q["split"]) for q in data["entries"]
    ]
    verify(neural, data)
    overlap = sum(
        len({h["id"] for h in x["exact"]["hits"]} & {h["id"] for h in y["exact"]["hits"]})
        for x, y in zip(base["entries"], data["entries"], strict=True)
        if x["split"] == "test"
    )
    print(f"{overlap}/40 exact IDs in common across corresponding test queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Directory from vectorrace demo")
    parser.add_argument("neural", type=Path, help="Directory from scripts/minilm.py")
    parser.add_argument("report", type=Path, help="MiniLM report.json")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions")
    original = json.loads((args.baseline / "report.json").read_bytes())
    verify(args.baseline, original)
    check(original, args.neural, args.report)
