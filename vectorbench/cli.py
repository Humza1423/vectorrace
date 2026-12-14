"""Console interface for explicit local inputs."""

import argparse
import json
import sys
from pathlib import Path

from .bench import QUERIES, benchmark
from .corpus import load_jsonl, save, stdlib
from .index import Config, Index


def main():
    parser = argparse.ArgumentParser(prog="vb")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--stdlib", action="store_true", help="read a fixed set of installed Python source files"
    )
    mode.add_argument("--jsonl", type=Path, help="UTF-8 rows with id, title, text")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=71)
    for name in ("query", "bench", "serve", "info"):
        p = sub.add_parser(name)
        p.add_argument("index", type=Path)
        if name == "query":
            p.add_argument("query")
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--tables", type=int, default=6)
            p.add_argument("--bits", type=int, default=9)
            p.add_argument("--radius", type=int, default=1)
            p.add_argument("--json", action="store_true")
        if name == "bench":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument(
                "--queries", type=Path, help="one query per line, required on local JSONL"
            )
            p.add_argument("--repeats", type=int, default=10)
        if name == "serve":
            p.add_argument("--port", type=int, default=8823)
    args = parser.parse_args()
    try:
        if args.cmd == "build":
            docs, source = stdlib() if args.stdlib else load_jsonl(args.jsonl)
            db = Index(docs, source, args.seed)
            save(args.out, db.payload())
            print(json.dumps(db.info(), indent=2))
            return
        db = Index.load(args.index)
        if args.cmd == "info":
            print(json.dumps(db.info(), indent=2))
        elif args.cmd == "query":
            result = db.compare(args.query, Config(args.bits, args.tables, args.radius, args.k))
            if args.json:
                print(json.dumps(result))
                return
            print(
                f"{result['recall']:.1%} recall · {len(result['candidates'])}/{len(db.docs)} candidates"
            )
            for key in ("exact", "approx"):
                print(f"{key} · {result[key + '_ms']:.3f} ms")
                for item in result[key]:
                    print(f"  {item['score']:.4f}  {item['title']}  [{item['id']}]")
        elif args.cmd == "bench":
            if args.queries:
                if not args.queries.is_file() or args.queries.stat().st_size > 128000:
                    raise ValueError("select a small text query file")
                queries = [
                    line.strip() for line in args.queries.read_text().splitlines() if line.strip()
                ]
            elif "modules" in db.source:
                queries = QUERIES
            else:
                raise ValueError("use --queries with a custom corpus")
            results = benchmark(db, queries, args.repeats)
            save(args.out, results)
            print("bits tables radius recall candidates exact_ms lsh_ms")
            for r in results["runs"]:
                cfg = r["config"]
                print(
                    f"{cfg['bits']:>4} {cfg['tables']:>6} {cfg['radius']:>6} {r['mean_recall']:>6.1%} {r['mean_candidates']:>10.1f} {r['exact']['median_ms']:>8.3f} {r['approx']['median_ms']:>6.3f}"
                )
        elif args.cmd == "serve":
            from .server import serve

            serve(db, args.port)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        print(f"vb: {exc}", file=sys.stderr)
        return 2
    return 0
