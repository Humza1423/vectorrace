"""Run a local retrieval audit and write an offline HTML report."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from base64 import b64encode
from pathlib import Path

from .engine import Config, evaluate
from .example import example


def json_text(data):
    return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def render(report):
    root = Path(__file__).with_name("report")
    template = (root / "index.html").read_text(encoding="utf8")
    code = (root / "app.js").read_text(encoding="utf8")
    digest = b64encode(hashlib.sha256(code.encode()).digest()).decode()
    data = json_text(report).replace("<", "\\u003c").replace("&", "\\u0026")
    return (
        template.replace("$$DIGEST$$", digest)
        .replace("$$CSS$$", (root / "style.css").read_text(encoding="utf8"))
        .replace("$$CODE$$", code)
        .replace("$$DATA$$", data)
    )


def probes(value):
    try:
        return tuple(int(s) for s in value.split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError("use comma-separated integers") from e


def gate(value):
    return "auto" if value == "auto" else int(value)


def config(args):
    choices = args.probes
    if choices is None:
        choices = tuple(sorted({args.lists, *[v for v in (1, 2, 4, 8, 16) if v <= args.lists]}))
    return Config(
        args.metric,
        args.k,
        args.lists,
        choices,
        args.iterations,
        args.seed,
        args.repeats,
        args.trace_limit,
        args.memory_mib,
        args.min_recall,
        args.min_worst,
        args.max_p95_us,
        args.check,
    )


def options():
    parser = argparse.ArgumentParser(prog="vectorrace", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("demo", "compare", "rerun"):
        p = sub.add_parser(cmd)
        p.add_argument("--out", type=Path, required=True, help="new output directory")
        if cmd != "demo":
            p.add_argument("vectors", type=Path)
            p.add_argument("queries", type=Path)
        if cmd == "rerun":
            p.add_argument("recipe", type=Path)
            continue
        p.add_argument("--metric", choices=["cosine", "ip", "l2"], default="cosine")
        p.add_argument("--k", type=int, default=5)
        p.add_argument("--lists", type=int, default=16)
        p.add_argument("--probes", type=probes, help="increasing numbers of lists, e.g. 1,2,4")
        p.add_argument("--iterations", type=int, default=6)
        p.add_argument("--seed", type=int, default=71)
        p.add_argument("--repeats", type=int, default=9)
        p.add_argument("--trace-limit", type=int, default=80)
        p.add_argument("--memory-mib", type=int, default=512)
        p.add_argument("--check", type=gate, help="probe count or auto, exits 3 if gate fails")
        p.add_argument("--min-recall", type=float, default=0.95)
        p.add_argument("--min-worst", type=float, default=0)
        p.add_argument("--max-p95-us", type=float)
    return parser


def run(args):
    final = args.out.absolute()
    if final.exists() or final.is_symlink():
        raise ValueError("choose a new output directory")
    with tempfile.TemporaryDirectory(prefix=".race-", dir=final.parent) as tmp:
        dest = Path(tmp)
        source = None
        if args.cmd == "demo":
            source = example(dest)
            vectors, queries = dest / "vectors.jsonl", dest / "queries.jsonl"
        else:
            vectors, queries = args.vectors, args.queries
        if args.cmd == "rerun":
            recipe = json.loads(args.recipe.read_bytes())
            if recipe["schema"] != "vectorrace/1":
                raise ValueError("unsupported recipe")
            settings = recipe["config"]
            settings["probes"] = tuple(settings["probes"])
            cfg = Config(**settings)
        else:
            cfg = config(args)
        report = evaluate(vectors, queries, cfg)
        if args.cmd == "rerun" and recipe["hashes"] != report["hashes"]:
            raise ValueError("input or configuration hash mismatch")
        if source:
            report["source"] = source
        recipe = {k: report[k] for k in ("schema", "hashes", "config")}
        for name, content in (
            ("report.json", json_text(report)),
            ("recipe.json", json_text(recipe)),
            ("index.html", render(report)),
        ):
            (dest / name).write_text(content, encoding="utf8")
        if final.exists() or final.is_symlink():
            raise ValueError("output directory already exists")
        os.rename(dest, final)
    return report


def main(argv=None):
    args = options().parse_args(argv)
    try:
        r = run(args)
    except (
        OSError,
        ValueError,
        KeyError,
        OverflowError,
        RecursionError,
        TypeError,
        MemoryError,
    ) as exc:
        print(f"vectorrace: {exc or 'insufficient memory'}", file=sys.stderr)
        return 2
    print(
        f"VectorRace  {r['count']} vectors x {r['dimensions']}  {r['config']['metric']}  {r['id'][:12]}"
    )
    print("test     recall  worst   p50 µs   p95 µs   p99 µs   candidates")
    for row in r["tables"]["test"]["settings"]:
        print(
            f"{row['probes']:>4}   {row['recall']:>7.1%} {row['worst']:>6.1%} {row['p50']:>8.2f} {row['p95']:>8.2f} {row['p99']:>8.2f} {row['candidates']:>12.1f}"
        )
    chosen = r["recommendation"]
    print(f"Measured choice on {chosen['basis']}: {chosen['probes'] or 'infeasible'}")
    print(args.out / "index.html")
    if r["gate"]["requested"] is not None:
        print(
            "Gate",
            "PASS" if r["gate"]["pass"] else "FAIL",
            f"· probe {r['gate']['checked'] or 'infeasible'}",
        )
        return 0 if r["gate"]["pass"] else 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
