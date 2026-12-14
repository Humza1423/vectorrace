"""Strict UTF-8 JSONL ingestion. Keep only identifiers, labels and packed FP32."""

import hashlib
import json
import math
from array import array
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Row:
    key: str
    vector: array
    label: str
    model: str | None
    split: str
    expected: tuple[str, ...]


def unique_keys(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k] = v
    return obj


def text(value, field):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{field} must be a nonempty printable string")
    return value


def finite(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("expected finite numbers")
    return v


def parse(raw, query, metric):
    row = json.loads(
        raw.decode("utf8"), object_pairs_hook=unique_keys, parse_float=finite, parse_constant=finite
    )
    allowed = {"id", "vector", "model", "label", "metadata"}
    if query:
        allowed |= {"split", "expected"}
    if not isinstance(row, dict) or not row.keys() <= allowed:
        raise ValueError("unexpected field or row type")
    key = text(row.get("id"), "id")
    label = text(row.get("label", key), "label")
    model = text(row["model"], "model") if "model" in row else None
    if not isinstance(row.get("metadata", {}), dict):
        raise ValueError("metadata must be an object")
    values = row.get("vector")
    if (
        not isinstance(values, list)
        or not values
        or any(type(v) not in (int, float) for v in values)
    ):
        raise ValueError("expected a nonempty numeric vector")
    # Canonicalize signed zero for the exact duplicate split check.
    vector = array("f", values)
    for index, val in enumerate(vector):
        if val == 0:
            vector[index] = 0.0
    if not all(math.isfinite(v) for v in vector):
        raise ValueError("outside finite FP32 range")
    if metric == "cosine" and not any(vector):
        raise ValueError("zero vector has no cosine")
    expected = row.get("expected", [])
    if (
        not isinstance(expected, list)
        or any(not isinstance(x, str) for x in expected)
        or len(set(expected)) != len(expected)
        or ("expected" in row and not expected)
    ):
        raise ValueError("expected must contain distinct document IDs")
    split = row.get("split", "test")
    if split not in ("tune", "test"):
        raise ValueError("split must be tune or test")
    return Row(key, vector, label, model, split, tuple(expected))


def read(path: Path, query, metric, budget):
    if not path.is_file():
        raise ValueError("select an existing regular JSONL file")
    digest = hashlib.sha256()
    rows = []
    ids = set()
    used = 0
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                if len(raw) > budget:
                    raise ValueError("one JSONL row exceeds the memory budget")
                item = parse(raw, query, metric)
                if item.key in ids:
                    raise ValueError("duplicate ID")
                if rows and len(item.vector) != len(rows[0].vector):
                    raise ValueError("dimension mismatch")
                if rows and item.model != rows[0].model:
                    raise ValueError("embedding version mismatch")
                used += (
                    4 * len(item.vector)
                    + 512
                    + 4
                    * (
                        len(item.key)
                        + len(item.label)
                        + len(item.model or "")
                        + sum(map(len, item.expected))
                    )
                )
                if used > budget:
                    raise ValueError("estimated input exceeds --memory-mib")
                ids.add(item.key)
                rows.append(item)
            except (ValueError, OverflowError, RecursionError) as e:
                raise ValueError(f"{path.name}, line {line_no}: {e}") from e
    if not rows:
        raise ValueError(f"{path.name} has no rows")
    return rows, digest.hexdigest(), used


def workload(vectors, queries, metric, budget):
    docs, digest, a = read(vectors, False, metric, budget)
    docs.sort(key=lambda row: row.key)
    tasks, qhash, b = read(queries, True, metric, budget - a)
    if len(tasks[0].vector) != len(docs[0].vector) or tasks[0].model != docs[0].model:
        raise ValueError("query dimensions and model version must match documents")
    ids = {r.key for r in docs}
    if any(not ids.issuperset(q.expected) for q in tasks):
        raise ValueError("unknown expected ID")
    test = {q.vector.tobytes() for q in tasks if q.split == "test"}
    if not test:
        raise ValueError("provide at least one test query")
    if any(q.split == "tune" and q.vector.tobytes() in test for q in tasks):
        raise ValueError("identical FP32 queries cross tuning and test splits")
    return docs, tasks, {"documents": digest, "queries": qhash}, a + b
