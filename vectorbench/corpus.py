"""Read only the requested file or a fixed set of installed CPython sources."""

import ast
import json
import os
import platform
import sysconfig
from pathlib import Path

MODULES = """ast asyncio/tasks base64 bisect bz2 calendar collections/__init__
concurrent/futures/_base contextlib csv dataclasses difflib email/message fnmatch
fractions functools glob gzip hashlib html/__init__ inspect ipaddress json/__init__
logging/__init__ lzma pathlib pickle platform pprint random re/__init__ shutil socket
statistics string subprocess tarfile tempfile textwrap threading timeit traceback
typing unittest/case urllib/parse uuid warnings weakref zipfile/__init__""".split()


def stdlib():
    root = Path(sysconfig.get_path("stdlib")).resolve()
    docs = []
    seen = []
    for item in MODULES:
        name = item + ".py"
        file = root / name
        if not file.is_file() or not file.resolve().is_relative_to(root):
            continue
        tree = ast.parse(file.read_bytes())
        seen.append(name)
        module = item.removesuffix("/__init__").replace("/", ".")

        def visit(nodes, prefix, module_file=name):
            for node in nodes:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                symbol = prefix + "." + node.name
                text = ast.get_docstring(node)
                if text and text.strip():
                    docs.append(
                        {
                            "id": f"{module_file}:{node.lineno}",
                            "title": symbol,
                            "text": " ".join(text.split())[:1600],
                        }
                    )
                if isinstance(node, ast.ClassDef):
                    visit(node.body, symbol, module_file)

        visit(tree.body, module)
    if not docs:
        raise ValueError("no installed standard-library source found")
    return docs, {
        "name": "Python " + platform.python_version(),
        "modules": seen,
        "license": "https://docs.python.org/3/license.html",
    }


def load_jsonl(path):
    if not path.is_file() or path.stat().st_size > 12 * 1024 * 1024:
        raise ValueError("select a JSONL file no larger than 12 MiB")
    with path.open(encoding="utf8") as f:
        docs = [json.loads(row) for row in f if row.strip()]
    return docs, {"name": "Local JSONL"}


def checked(docs):
    if not isinstance(docs, list) or not 1 <= len(docs) <= 5000:
        raise ValueError("expected 1 to 5000 documents")
    seen = set()
    for row in docs:
        if not isinstance(row, dict) or row.keys() != {"id", "title", "text"}:
            raise ValueError("each document needs exactly id, title and text")
        for key, limit in (("id", 160), ("title", 240), ("text", 4096)):
            val = row[key]
            if (
                not isinstance(val, str)
                or not val.strip()
                or len(val) > limit
                or any(not c.isprintable() and c not in "\n\t\r" for c in val)
            ):
                raise ValueError(f"expected {key} to be a nonempty string up to {limit} characters")
            if key != "text" and not val.isprintable():
                raise ValueError("id and title must be printable")
        if row["id"] in seen:
            raise ValueError("duplicate document id")
        seen.add(row["id"])


def save(path, data):
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode(
        "utf8"
    )
    if len(raw) > 48 * 1024 * 1024:
        raise ValueError("index exceeds 48 MiB")
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(raw)
