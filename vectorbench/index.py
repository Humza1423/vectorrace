"""Random hyperplane LSH. Every candidate is rescored by the exact sparse dot product."""

import hashlib
import json
import math
import random
from array import array
from dataclasses import asdict, dataclass
from itertools import combinations
from time import perf_counter_ns

from .corpus import checked
from .exact import counts, fit, normalize, rank, recall

BITS = 14
TABLES = 12


def require(n, lo, hi):
    if type(n) is not int or not lo <= n <= hi:
        raise ValueError(f"expected an integer in [{lo}, {hi}]")
    return n


@dataclass(frozen=True)
class Config:
    bits: int = 9
    tables: int = 6
    radius: int = 1
    k: int = 10

    def __post_init__(self):
        require(self.bits, 4, BITS)
        require(self.tables, 1, TABLES)
        require(self.radius, 0, 2)
        require(self.k, 1, 30)


def fingerprint(docs):
    return hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def elapsed(t):
    return (perf_counter_ns() - t) / 1e6


def planes(seed, size):
    """Draw a reproducible dense Gaussian column for each vocabulary coordinate."""
    rng = random.Random(seed)
    return [array("d", (rng.gauss() for _ in range(BITS * TABLES))) for _ in range(size)]


def project(matrix, row, bits, tables):
    columns = [(matrix[i], weight) for i, weight in row.items()]
    result = []
    for t in range(tables):
        code = 0
        for b in range(bits):
            axis = t * BITS + b
            if sum(col[axis] * w for col, w in columns) >= 0:
                code |= 1 << b
        result.append(code)
    return result


def masks(bits, radius):
    return [
        sum(1 << b for b in subset)
        for r in range(radius + 1)
        for subset in combinations(range(bits), r)
    ]


class Index:
    def __init__(self, docs, source, seed=71):
        self.docs = docs
        self.source = source
        self.seed = require(seed, 0, 2**31 - 1)
        t = perf_counter_ns()
        self.vocab, self.vectors = fit(docs)
        self.fit_ms = elapsed(t)
        t = perf_counter_ns()
        self.matrix = planes(seed, len(self.vocab))
        self.codes = [project(self.matrix, v, BITS, TABLES) for v in self.vectors]
        self.projection_ms = elapsed(t)
        self.sha = fingerprint(docs)
        self._cache = {}

    def payload(self):
        return {
            "version": 1,
            "seed": self.seed,
            "docs": self.docs,
            "source": self.source,
            "vocab": self.vocab,
            "vectors": [list(v.items()) for v in self.vectors],
            "codes": self.codes,
            "sha": self.sha,
            "fit_ms": self.fit_ms,
            "projection_ms": self.projection_ms,
        }

    @classmethod
    def load(cls, path):
        if not path.is_file() or path.stat().st_size > 48 * 1024 * 1024:
            raise ValueError("expected a local index up to 48 MiB")
        d = json.loads(path.read_bytes())
        try:
            if d["version"] != 1:
                raise ValueError("unsupported index version")
            obj = cls.__new__(cls)
            obj.docs = d["docs"]
            checked(obj.docs)
            obj.sha = fingerprint(obj.docs)
            if d["sha"] != obj.sha:
                raise ValueError("source digest mismatch")
            obj.seed = require(d["seed"], 0, 2**31 - 1)
            obj.source = d["source"]
            if not isinstance(obj.source["name"], str):
                raise ValueError("invalid source")
            obj.fit_ms = float(d["fit_ms"])
            obj.projection_ms = float(d["projection_ms"])
            obj.vocab = d["vocab"]
            count = require(len(obj.vocab), 1, 50000)
            for i, (term, (axis, w)) in enumerate(obj.vocab.items()):
                if not term or i != require(axis, 0, count - 1) or not 1 <= w <= 10:
                    raise ValueError("invalid vocabulary")
            obj.vectors = []
            for items in d["vectors"]:
                row = dict(items)
                if len(items) != len(row) or not math.isclose(
                    sum(float(w) ** 2 for w in row.values()), 1, abs_tol=1e-7
                ):
                    raise ValueError("invalid normalized vector")
                for axis, w in row.items():
                    require(axis, 0, count - 1)
                    if not 0 < w <= 1:
                        raise ValueError("invalid weight")
                obj.vectors.append(row)
            obj.codes = d["codes"]
            if not len(obj.codes) == len(obj.docs) == len(obj.vectors):
                raise ValueError("inconsistent index lengths")
            for codes in obj.codes:
                if len(codes) != TABLES:
                    raise ValueError("invalid table count")
                for code in codes:
                    require(code, 0, (1 << BITS) - 1)
            obj.matrix = planes(obj.seed, count)
            obj._cache = {}
            return obj
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError("invalid index structure") from exc

    def buckets(self, bits):
        if bits not in self._cache:
            tables = [{} for _ in range(TABLES)]
            mask = (1 << bits) - 1
            for i, codes in enumerate(self.codes):
                for t, code in enumerate(codes):
                    tables[t].setdefault(code & mask, []).append(i)
            self._cache[bits] = tables
        return self._cache[bits]

    def encode(self, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 320:
            raise ValueError("enter a query up to 320 characters")
        return normalize(counts(text), self.vocab)

    def exact(self, q, k):
        return rank(self.docs, self.vectors, q, range(len(self.docs)), k)

    def approximate(self, q, cfg):
        tables = self.buckets(cfg.bits)
        keys = project(self.matrix, q, cfg.bits, cfg.tables)
        offsets = masks(cfg.bits, cfg.radius)
        candidates = set()
        hits = []
        for t, key in enumerate(keys):
            total = 0
            unique = len(candidates)
            for offset in offsets:
                ids = tables[t].get(key ^ offset, ())
                candidates.update(ids)
                total += len(ids)
            hits.append(
                {
                    "key": format(key, f"0{cfg.bits}b"),
                    "hits": total,
                    "added": len(candidates) - unique,
                }
            )
        return rank(self.docs, self.vectors, q, candidates, cfg.k), candidates, hits

    def info(self):
        return {
            "source": self.source["name"],
            "documents": len(self.docs),
            "terms": len(self.vocab),
            "shape": [TABLES, BITS],
            "seed": self.seed,
            "sha256": self.sha,
            "fit_ms": self.fit_ms,
            "projection_ms": self.projection_ms,
            "plane_payload_bytes": sum(len(a) * a.itemsize for a in self.matrix),
            "nonzero": sum(len(row) for row in self.vectors),
        }

    def compare(self, text, cfg):
        q = self.encode(text)
        self.buckets(cfg.bits)
        start = perf_counter_ns()
        reference = self.exact(q, cfg.k)
        full_ms = elapsed(start)
        start = perf_counter_ns()
        nearby, candidates, tables = self.approximate(q, cfg)
        approx_ms = elapsed(start)

        def records(items):
            hits = []
            mask = (1 << cfg.bits) - 1
            for i, score in items:
                codes = self.codes[i][: cfg.tables]
                distances = [
                    ((code & mask) ^ int(table["key"], 2)).bit_count()
                    for code, table in zip(codes, tables, strict=True)
                ]
                hits.append(dict(self.docs[i], index=i, score=score, distances=distances))
            return hits

        return {
            "query": text,
            "options": asdict(cfg),
            "exact": records(reference),
            "approx": records(nearby),
            "candidates": sorted(candidates),
            "tables": tables,
            "recall": recall(reference, nearby),
            "exact_ms": full_ms,
            "approx_ms": approx_ms,
            "index": self.info(),
        }
