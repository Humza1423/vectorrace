"""Produce a self-contained, versioned description of a measured retrieval run."""

import hashlib
import json
import math
import platform
import resource
import statistics
import time
from array import array
from dataclasses import asdict, dataclass

from . import _native
from .data import workload


@dataclass(frozen=True)
class Config:
    metric: str = "cosine"
    k: int = 5
    lists: int = 16
    probes: tuple[int, ...] = (1, 2, 4, 8, 16)
    iterations: int = 6
    seed: int = 71
    repeats: int = 9
    trace_limit: int = 80
    memory_mib: int = 512
    min_recall: float = 0.95
    min_worst: float = 0
    max_p95_us: float | None = None
    check: int | str | None = None

    def validate(self, n):
        ints = (
            self.k,
            self.lists,
            self.repeats,
            self.seed,
            self.iterations,
            self.trace_limit,
            self.memory_mib,
            *self.probes,
        )
        if any(type(v) is not int for v in ints):
            raise ValueError("counts must be integers")
        if self.check not in (None, "auto") and type(self.check) is not int:
            raise ValueError("check must be auto or an integer")
        limits = (self.min_recall, self.min_worst)
        if self.max_p95_us is not None:
            limits += (self.max_p95_us,)
        if any(type(v) not in (int, float) for v in limits):
            raise ValueError("thresholds must be numeric")
        if self.metric not in ("cosine", "ip", "l2"):
            raise ValueError("choose cosine, ip or l2")
        if not 1 <= self.lists <= n or not 1 <= self.k <= n:
            raise ValueError("k and lists must lie within the document count")
        if (
            not self.probes
            or self.probes != tuple(sorted(set(self.probes)))
            or self.probes[0] < 1
            or self.probes[-1] > self.lists
        ):
            raise ValueError("probes must increase from at least 1 up to lists")
        if self.check not in (None, "auto", *self.probes):
            raise ValueError("check must be auto or a measured probe count")
        if (
            not 0 <= self.seed < 2**64
            or min(self.repeats, self.iterations, self.trace_limit, self.memory_mib) < 1
        ):
            raise ValueError("use positive counts and an unsigned 64-bit seed")
        if (
            not 0 <= self.min_recall <= 1
            or not 0 <= self.min_worst <= 1
            or (self.max_p95_us is not None and not 0 < self.max_p95_us < math.inf)
        ):
            raise ValueError("use recall in [0,1] and a positive finite latency budget")


def timing(values):
    ordered = sorted(values)

    def upper(p):
        return ordered[math.ceil(len(values) * p) - 1]

    return {
        "p50": statistics.median(ordered),
        "p95": upper(0.95),
        "p99": upper(0.99),
        "qps": 1e6 / statistics.mean(ordered) if any(values) else None,
    }


def labels(hits, expected):
    if not expected:
        return {}
    relevant = set(expected)
    ranks = [pos for pos, h in enumerate(hits, 1) if h["id"] in relevant]
    return {"task_recall": len(ranks) / len(relevant), "rr": 1 / ranks[0] if ranks else 0.0}


def diagnose(ix, assignments, docs, q, cfg):
    settings = (0, *cfg.probes)
    reference = {p: ix.search(q.vector, cfg.k, p) for p in settings}
    samples = {p: [] for p in settings}
    for i in range(cfg.repeats):
        for p in settings[i % len(settings) :] + settings[: i % len(settings)]:
            samples[p].append(ix.search(q.vector, cfg.k, p).us)

    def hits(found):
        return [{"id": docs[j].key, "score": s, "list": assignments[j]} for j, s in found]

    exact = hits(reference[0].hits)
    truth = {h["id"] for h in exact}
    traces = {}
    visits = []
    routes = []
    for p in cfg.probes:
        trace = ix.search(q.vector, cfg.k, p, cfg.trace_limit)
        if trace.hits != reference[p].hits or trace.candidates != reference[p].candidates:
            raise RuntimeError("tracing changed results")
        if p == cfg.probes[-1]:
            visits = hits(trace.visits)
            routes = [{"list": c, "score": s} for c, s in trace.routes]
        actual = hits(trace.hits)
        found = {h["id"] for h in actual}
        traces[str(p)] = {
            "hits": actual,
            "missing": [h["id"] for h in exact if h["id"] not in found],
            "extras": [h["id"] for h in actual if h["id"] not in truth],
            "recall": len(found & truth) / cfg.k,
            "candidates": trace.candidates,
            "us": samples[p],
            "trace_us": trace.us,
            **labels(actual, q.expected),
        }
    return dict(
        id=q.key,
        label=q.label,
        split=q.split,
        expected=q.expected,
        exact={"hits": exact, "us": samples[0], **labels(exact, q.expected)},
        routes=routes,
        visits=visits,
        ivf=traces,
    )


def summary(entries, cfg):
    measurements = []
    for p in cfg.probes:
        rows = [e["ivf"][str(p)] for e in entries]
        times = timing([v for row in rows for v in row["us"]])
        recall = statistics.mean(r["recall"] for r in rows)
        worst = min(r["recall"] for r in rows)
        eligible = (
            recall >= cfg.min_recall
            and worst >= cfg.min_worst
            and (cfg.max_p95_us is None or times["p95"] <= cfg.max_p95_us)
        )
        labeled = [r for r in rows if "rr" in r]
        task = {}
        if labeled:
            task = {
                "task_recall": statistics.mean(r["task_recall"] for r in labeled),
                "mrr": statistics.mean(r["rr"] for r in labeled),
                "labeled": len(labeled),
            }
        measurements.append(
            dict(
                probes=p,
                recall=recall,
                worst=worst,
                candidates=statistics.mean(r["candidates"] for r in rows),
                eligible=eligible,
                trace_p50=statistics.median(r["trace_us"] for r in rows),
                **task,
                **times,
            )
        )
    for x in measurements:
        x["frontier"] = not any(
            y["recall"] >= x["recall"]
            and y["p95"] <= x["p95"]
            and (y["recall"] > x["recall"] or y["p95"] < x["p95"])
            for y in measurements
        )
    return {
        "count": len(entries),
        "exact": timing([t for e in entries for t in e["exact"]["us"]]),
        "settings": measurements,
    }


def evaluate(vectors, queries, cfg):
    if type(cfg.memory_mib) is not int or cfg.memory_mib < 1:
        raise ValueError("provide a positive integer memory budget")
    budget = cfg.memory_mib * 1024**2
    docs, tasks, hashes, used = workload(vectors, queries, cfg.metric, budget)
    n, d = len(docs), len(docs[0].vector)
    cfg.validate(n)
    estimate = used + n * (4 * ((d + 15) // 16 * 16) + 8 * d + 112) + cfg.lists * (12 * d + 64)
    per_query = (
        cfg.lists
        + min(n, cfg.trace_limit)
        + cfg.k * (1 + len(cfg.probes))
        + cfg.repeats * (1 + len(cfg.probes))
    )
    estimate += len(tasks) * per_query * 768
    if estimate > budget:
        raise ValueError("estimated working storage exceeds --memory-mib")
    packed = array("f")
    for doc in docs:
        packed.extend(doc.vector)
    start = time.perf_counter_ns()
    ix = _native.Index(packed, d, cfg.metric, cfg.lists, cfg.iterations, cfg.seed)
    build = (time.perf_counter_ns() - start) / 1e6
    assignments = ix.assignments
    rows = [diagnose(ix, assignments, docs, q, cfg) for q in tasks]
    splits = {
        s: summary(part, cfg)
        for s in ("tune", "test")
        if (part := [e for e in rows if e["split"] == s])
    }
    basis = "tune" if "tune" in splits else "test"
    feasible = [s for s in splits[basis]["settings"] if s["eligible"]]
    choice = (
        min(feasible, key=lambda x: (x["p95"], -x["recall"], x["probes"]))["probes"]
        if feasible
        else None
    )
    checked = choice if cfg.check == "auto" else cfg.check
    gate = {"requested": cfg.check, "checked": checked, "pass": None}
    if cfg.check is not None:
        gate["pass"] = any(
            r["probes"] == checked and r["eligible"] for r in splits["test"]["settings"]
        )
    config = asdict(cfg)
    hashes["config"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    ident = hashlib.sha256(json.dumps([1, hashes], sort_keys=True).encode()).hexdigest()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "schema": "vectorrace/1",
        "id": ident,
        "hashes": hashes,
        "config": config,
        "gate": gate,
        "model": docs[0].model,
        "dimensions": d,
        "count": n,
        "tables": splits,
        "sizes": ix.sizes,
        "recommendation": {"basis": basis, "probes": choice},
        "build_ms": build,
        "index_bytes": ix.bytes,
        "estimate": estimate,
        "environment": {
            "os": platform.system() + " " + platform.release(),
            "arch": platform.machine(),
            "compiler": _native.compiler,
            "python": platform.python_version(),
            "threads": 1,
            "warmups": 1,
            "peak_rss_bytes": rss * (1 if platform.system() == "Darwin" else 1024),
        },
        "labels": [[doc.key, doc.label] for doc in docs],
        "entries": rows,
    }
