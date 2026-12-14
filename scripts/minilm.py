"""Optional, offline MiniLM adapter for the existing CPython example."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import onnxruntime as ort
import tokenizers

from vectorbench.bench import QUERIES
from vectorbench.corpus import stdlib
from vectorbench.race.example import HELD_OUT

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = f"sentence-transformers/all-MiniLM-L6-v2@{REVISION}/onnx-fp32-mean-256-v1"
FILES = {
    "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
BATCH = 8


def checked(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FILES[path.name]:
            raise ValueError(f"incorrect SHA-256 for {path.name}")
    return str(path)


class Encoder:
    def __init__(self, folder):
        graph = checked(folder / "model.onnx")
        self.codec = tokenizers.Tokenizer.from_file(checked(folder / "tokenizer.json"))
        # The downloaded tokenizer has its own padding and truncation defaults.
        self.codec.no_padding()
        self.codec.enable_truncation(max_length=256)
        if self.codec.token_to_id("[PAD]") != 0:
            raise ValueError("unexpected padding ID")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            graph, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        tokens = [self.codec.encode(t) for t in texts]
        # Group similar lengths to minimize padding, restoring original order on write.
        order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
        embeddings = np.empty((len(texts), 384), dtype=np.float32)
        for offset in range(0, len(tokens), BATCH):
            indices = order[offset : offset + BATCH]
            width = max(len(tokens[i]) for i in indices)
            ids = np.zeros((len(indices), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for j, i in enumerate(indices):
                n = len(tokens[i])
                ids[j, :n] = tokens[i].ids
                mask[j, :n] = 1
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            (hidden,) = self.session.run(["last_hidden_state"], inputs)
            weights = mask.astype(np.float32)[..., None]
            means = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            lengths = np.linalg.norm(means, axis=1, keepdims=True)
            if not np.isfinite(lengths).all() or (lengths <= 0).any():
                raise ValueError("invalid sentence embedding")
            embeddings[indices] = means / lengths
            if offset % 400 == 0:
                print(f"{offset + len(indices)}/{len(tokens)} rows", flush=True)
        return embeddings, sum(bool(t.overflowing) for t in tokens)


def write(path, rows, vectors):
    with path.open("x", encoding="utf8") as stream:
        for row, vec in zip(rows, vectors, strict=True):
            record = {**row, "model": MODEL, "vector": vec.tolist()}
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)


def run(model_dir, target):
    if target.exists() or target.is_symlink():
        raise ValueError("select a new output directory")
    encoder = Encoder(model_dir)
    docs, source = stdlib()
    tasks = [
        {"id": f"{split}-{i}", "label": phrase, "split": split}
        for split, phrases in (("tune", QUERIES[1:]), ("test", HELD_OUT))
        for i, phrase in enumerate(phrases, 1)
    ]
    texts = [doc["title"] + "\n" + doc["text"] for doc in docs]
    start = time.perf_counter()
    matrix, truncated = encoder.encode(texts)
    query_vectors, q_truncated = encoder.encode([q["label"] for q in tasks])
    seconds = time.perf_counter() - start
    manifest = {
        "model": MODEL,
        "sha256": FILES,
        "source": source,
        "dimensions": 384,
        "documents": len(docs),
        "queries": len(tasks),
        "document_truncations": truncated,
        "query_truncations": q_truncated,
        "batch": BATCH,
        "threads": 1,
        "encode_seconds": seconds,
        "providers": encoder.session.get_providers(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tokenizers": tokenizers.__version__,
        "onnxruntime": ort.__version__,
    }
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp)
        write(dest / "vectors.jsonl", ({"id": d["id"], "label": d["title"]} for d in docs), matrix)
        write(dest / "queries.jsonl", tasks, query_vectors)
        (dest / "encoder.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists() or target.is_symlink():
            raise ValueError("output path in use")
        dest.rename(target)
    print(f"Encoded {len(docs)} documents and {len(tasks)} queries in {seconds:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=Path,
        help="Local directory containing verified tokenizer.json and model.onnx",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        run(args.model_dir, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
