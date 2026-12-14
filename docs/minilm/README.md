# How changing the encoder changed an IVF miss

[Rayan Ali](https://github.com/rayanali2) · [Hamzah Ali](https://github.com/Humza1423)

[Open the offline MiniLM report](index.html) · [Compare the original lexical report](../race.html) · [Native scores and timings](report.json) · [Gate recipe](recipe.json)

With one list, IVF recovered **32 of the 40 exact top-five neighbors** across eight test queries using MiniLM. The original hashed TF-IDF representation recovered 13. Both failed our 95% recall check. Each index was compared with its own flat ranking. Those rankings shared only seven IDs across the corresponding eight queries, so these percentages cannot tell us which model answered the questions better.

## Inspect a failure

Select **random integer** in the MiniLM report. One probe scored 155 documents and returned just one of the exact five, `random.Random.randint`. The highest-scoring exact match, `random.Random._randbelow_with_getrandbits`, had cosine 0.6357. Its list ranked second by centroid cosine and the search skipped it. **Probe 2** scores 219 documents and recovers four neighbors. Four probes score 473 and recover all five. In this example, even the incomplete search surfaced a plausible function for the query.

![MiniLM search misses its highest-scoring exact neighbor because list 0 ranks second.](miss.png)

For **compute standard deviation** the neural search recovered all five in one list. The lexical search required four measured probes. For **parse date string**, MiniLM also recovered all five with one probe, but the exact top hit was a calendar formatting method. This is a small unlabeled retrieval experiment. Agreement with exact search can still leave the user with poor results.

## Measured comparison

The original 1,630 document IDs, 15 tuning phrases and eight test phrases are unchanged. The [fresh lexical baseline](hashed.json) reproduces the original workload ID `9fac37f928d6`. Both runs used the same native implementation, one thread, cosine, top five, 16 lists, six training updates and seed 71. Each setting had one warmup per query, then 21 warm native calls per query in rotating order. Each latency column pools 168 test measurements. Encoding, JSON conversion, tracing and the inspector are outside the search timer. See [benchmark conventions](../../BENCHMARKS.md).

| Search | Hashed R@5 | MiniLM R@5 | MiniLM mean scored | Hashed p50 / p95 µs | MiniLM p50 / p95 / p99 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| IVF 1 | 32.5% | 80% | 88.9 | 13.73 / 27.67 | 40.92 / 73.92 / 92.54 |
| IVF 2 | 62.5% | 92.5% | 178.3 | 32.48 / 45.54 | 81.85 / 106.25 / 135.46 |
| IVF 4 | 85% | 97.5% | 381.8 | 60.17 / 72.21 | 158.31 / 263.92 / 341.58 |
| IVF 8 | 95% | 100% | 768.6 | 124.23 / 131.75 | 318.48 / 380.33 / 456.17 |
| IVF 16 | 100% | 100% | 1,630 | 215.88 / 223.46 | 655.81 / 762.54 / 850.29 |
| Flat | 100% | 100% | 1,630 | 213.38 / 221.33 | 648.88 / 771.08 / 870.17 |

The MiniLM experiment needed more storage and more arithmetic per scored row. Index size rose from 869,328 to 2,554,832 bytes and build time from 19.18 to 71.62 ms. Both runs executed sequentially on one shared Apple M5, macOS 26.6 arm64, CPython 3.12.4 and Apple LLVM 21.0.0. The encoder, dimensionality and resulting partitions all changed together. Timing differences between representations cannot isolate a single cause.

**Regression check.** Both fixed one-probe checks returned exit 3. Four MiniLM probes recovered 71 of 75 exact tuning neighbors, just under 95%. Eight recovered 73. A [separate automatic gate](auto.json) chose eight by lowest tuning p95 among eligible settings. It passed with exit 0 on all 40 test neighbors. A recipe replay of the fixed one-probe run returned 3 again. No latency threshold was imposed on this shared host. Only eight queries were held out from configuration selection, and we have used them in prior lexical tests.

## Model and provenance

The [pinned model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) lists Apache-2.0. The [adapter](../../scripts/minilm.py) accepts two local files, verifies their SHA-256 digests and uses ONNX Runtime’s CPU provider. It loads no Python from the model repository. Model files are excluded from this checkout. The [encoder record](encoder.json) includes both hashes, versions, timings and the module list. [CPython notices](../PYTHON-LICENSE.txt).

For each document we concatenate its qualified name, one newline and the same whitespace-normalized docstring as the original demo. The source reader limits docstrings to 1,600 characters. Queries use the phrase alone. The adapter truncates to 256 wordpieces including special tokens. It averages unpadded token states, normalizes each 384-component vector and emits FP32-compatible JSONL. Sixty-four documents and zero queries required token truncation. It sorted inputs by token count, used groups of up to eight on one CPU thread and restored the original order. Tokenization, inference and pooling took 9.99 seconds including all queries, excluding model loading and file I/O. A second run produced byte-identical files on this machine. Other runtime or hardware combinations can change low-order bits.

## Reproduce locally

Start in the repository with a new environment and the [standard installation](../../README.md#run-the-example). Use CPython 3.12.4 with the same standard-library sources for matching IDs. Install the optional wheels and fetch only the pinned public graph and tokenizer. The following download step and package installation need network access. The adapter and search work offline.

```sh
python -m pip install --only-binary=:all: numpy==2.5.5 onnxruntime==1.24.4 tokenizers==0.22.2
mkdir -p artifacts/model
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -q -fsSL "$base/tokenizer.json" -o artifacts/model/tokenizer.json
curl -q -fsSL "$base/onnx/model.onnx" -o artifacts/model/model.onnx
python scripts/minilm.py artifacts/model artifacts/inputs
```

Use new output directories. The first two commands below deliberately fail their recall gate and preserve the report. Run each command separately if your shell stops at the first nonzero exit.

```sh
vectorrace demo --out artifacts/lexical --repeats 21 --check 1
vectorrace compare artifacts/inputs/vectors.jsonl artifacts/inputs/queries.jsonl --out artifacts/neural --repeats 21 --check 1
vectorrace compare artifacts/inputs/vectors.jsonl artifacts/inputs/queries.jsonl --out artifacts/automatic --repeats 21 --check auto
python scripts/check_minilm.py artifacts/lexical artifacts/inputs artifacts/neural/report.json
vectorrace rerun artifacts/inputs/vectors.jsonl artifacts/inputs/queries.jsonl artifacts/neural/recipe.json --out artifacts/replayed
```

The [independent check](../../scripts/check_minilm.py) verifies file digests, matching IDs and splits, recomputes exact scores with NumPy and checks every list exclusion, candidate count and full-probe ranking. All 115 exact IDs for each representation agreed. Maximum absolute score differences were 0 for the lexical baseline and 1.22e-15 for MiniLM on this host. The adapter rejected a modified model file. A padding check against a 256-token neighbor changed the shorter sentence embedding by under 1e-7 per component. Chrome at desktop and phone widths exercised the 20% → 80% → 100% path, visit prefix, sweep and exact JSON export offline.
