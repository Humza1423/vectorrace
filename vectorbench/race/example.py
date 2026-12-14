"""Local deterministic unsigned feature hashing over the original TF-IDF model."""

import hashlib
import json

from ..bench import QUERIES
from ..corpus import stdlib
from ..exact import counts, fit, normalize

MODEL = "python-tfidf-sha256-128-v1"
HELD_OUT = [
    "compute standard deviation",
    "zip archive write",
    "temporary file cleanup",
    "read csv row",
    "url encode path",
    "random integer",
    "parse date string",
    "socket timeout",
]


def example(directory):
    docs, source = stdlib()
    vocab, sparse = fit(docs)
    slots = [
        int.from_bytes(hashlib.sha256(term.encode()).digest()[:4], "little") % 128 for term in vocab
    ]

    def convert(item):
        dense = [0.0] * 128
        for idx, weight in item.items():
            dense[slots[idx]] += weight
        return [round(v, 7) for v in dense]

    with (directory / "vectors.jsonl").open("x", encoding="utf8") as out:
        for d, vec in zip(docs, sparse, strict=True):
            print(
                json.dumps(
                    {"id": d["id"], "label": d["title"], "vector": convert(vec), "model": MODEL}
                ),
                file=out,
            )
    with (directory / "queries.jsonl").open("x", encoding="utf8") as out:
        for split, queries in (("tune", QUERIES[1:]), ("test", HELD_OUT)):
            for i, text in enumerate(queries):
                vec = convert(normalize(counts(text), vocab))
                print(
                    json.dumps(
                        {
                            "id": f"{split}-{i + 1}",
                            "label": text,
                            "vector": vec,
                            "model": MODEL,
                            "split": split,
                        }
                    ),
                    file=out,
                )
    return source
