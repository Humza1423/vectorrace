# VectorRace

Find the neighbors an approximate index skipped, see which routing decision lost each one and turn that failure into a repeatable check. Bring JSONL embeddings or run a local example. No server or embedding service is required.

Maintained by [Hamzah Ali](https://github.com/Humza1423) · [Credits](AUTHORS.md) · [Test report](TEST_REPORT.md) · [Measurements](BENCHMARKS.md) · [Supported scope](LIMITATIONS.md)

![At one probe, the list containing statistics._mean_stdev ranks second and is skipped.](docs/race-hero.png)

[Download the example report](docs/race.html) and open it locally in a browser. In **Inspect**, keep the first missed neighbor selected and choose **Probe 2**. **Visits** shows the ordered candidate prefix. **Sweep** compares recall, tails and the fixed gate. The report switches among recorded searches. Changing the workload requires a new run.

Each coral bar contains a missed exact neighbor. Stripes mark the list for the selected result. Hover or tap a bar to see its centroid score, vector count and exact hits. The corresponding rows light up in both rankings. Use the arrow keys to move between bars, Enter to pin one and Escape to clear it. This inspection keeps the probe budget unchanged.

The [optional MiniLM comparison](docs/minilm/README.md) reuses all 1,630 documents and the same query split. Open its [offline report](docs/minilm/index.html) and select **random integer** to inspect a neural search that missed four of five exact neighbors. No model download is needed to view either report.

## Run the example

Use CPython 3.12 with the standard library source installed, a C++20 compiler and Python development headers. On macOS install Command Line Tools. From the checkout run the following. The existing package name and sparse `vb` command remain available.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
vectorrace demo --out example
```

Open `example/index.html`. Each run needs a new output directory under an existing parent. The demo also creates `vectors.jsonl` and `queries.jsonl` using an explicit 128-dimensional hashed TF-IDF adapter over installed CPython docstrings. This lexical example has collisions. It measures vector agreement and has no human relevance labels.

## Audit your own vectors

Supply one JSON object per line, UTF-8. A small example follows.

```sh
cat > vectors.jsonl <<'JSON'
{"id":"a","vector":[0],"model":"toy-1"}
{"id":"b","vector":[1],"model":"toy-1"}
{"id":"c","vector":[2],"model":"toy-1"}
{"id":"d","vector":[17],"model":"toy-1"}
{"id":"e","vector":[18],"model":"toy-1"}
{"id":"f","vector":[19],"model":"toy-1"}
JSON
cat > queries.jsonl <<'JSON'
{"id":"q0","vector":[2],"model":"toy-1","split":"tune"}
{"id":"q1","vector":[8],"model":"toy-1","label":"Near a boundary","expected":["f"]}
JSON
vectorrace compare vectors.jsonl queries.jsonl --out audit --metric l2 --k 5 \
  --lists 2 --probes 1,2 --check 2 --min-recall .95
vectorrace rerun vectors.jsonl queries.jsonl audit/recipe.json --out replay
```

This purposely small example has perfect vector recall with two probes and zero task recall for the test query. Its expected item is outside even the exact top five. More probes cannot repair that mismatch.

- Require a unique printable string `id` within each file and a nonempty `vector` of finite FP32-compatible numbers. Every row must have the same dimension. Use one consistent `model` string on every row or omit it everywhere. Optional `label` supplies a display name. Optional `metadata` must be an object and is discarded.
- A query can include `expected`, a nonempty list of distinct document IDs. Task recall and mean reciprocal rank use just the labeled queries. Exact-vector recall includes every query.
- Query `split` is `test` by default. Give the selector separate `tune` queries for held-out evaluation. At least one test query is mandatory. Duplicate FP32 vectors across splits are rejected. Audit semantic overlap separately.
- Choose `--metric cosine` (normalized, zero vectors rejected), `l2` (squared Euclidean) or `ip` (inner product). `--lists` and `--k` cannot exceed corpus size. Probe counts must increase from a positive integer up to the number of lists. Identical scores favor lexically earlier IDs.

## Fail a regression check

```sh
vectorrace compare example/vectors.jsonl example/queries.jsonl --out ci-run \
  --lists 16 --probes 1,2,4,8,16 --check 1 --min-recall .95 --min-worst .8
```

Exit **3** means the selected setting failed on test. Keep the output directory as a CI artifact. On the recorded corpus this command should fail. Exit **2** signals bad inputs or output errors. Exit **0** means success, including any run with no gate requested. Use `--check auto` to evaluate the tune pick or specify a measured probe count to pin a configuration. If tuning data is absent, automatic selection is exploratory and evaluates in sample. Add `--max-p95-us` only on a controlled runner. Reruns verify byte hashes and configuration, rebuild the index and measure again. Timings and automatic choices can change.

The Python API returns the same workload report without writing files.

```python
from pathlib import Path
from vectorbench.race.engine import Config, evaluate

cfg = Config(metric="l2", k=5, lists=2, probes=(1, 2), check=2)
report = evaluate(Path("vectors.jsonl"), Path("queries.jsonl"), cfg)
print(report["gate"])
```

[Architecture](ARCHITECTURE.md) · [Tradeoffs](DECISIONS.md) · [Security and retention](SECURITY.md) · [Demo](DEMO.md) · [MIT for original code](LICENSE) · [Python notices](docs/PYTHON-LICENSE.txt)

## VectorBench sparse workflow

For raw documents, the original Python baseline compares exact cosine against random-hyperplane LSH with bucket-level evidence. Use the same installation. If no native compiler is available, the sparse workflow also runs from the repository root via `python -c 'from vectorbench.cli import main; raise SystemExit(main())' --help` and corresponding subcommands.

![A real query over 1,630 CPython docstrings scores 195 candidates and recovers five of ten nearest neighbors.](docs/hero.png)

### Try the sparse baseline

Use Python 3.12 with standard-library source installed. The application has no runtime package dependencies. From this checkout on macOS or Linux, run the following.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
vb build --stdlib --out python.vb
vb info python.vb
vb query python.vb "zip archive write" --bits 9 --tables 6 --radius 1 --k 10
vb serve python.vb
```

Open [the local inspector](http://127.0.0.1:8823). Every square corresponds to one indexed definition in source order. Green and coral indicate recovered and missed exact results. Violet marks other scored candidates. Click **zipfile.ZipInfo** in the exact list to see how many hash bits differ from the query in each table. Increase **Probe radius** from one to two, then move **Hash bits** from nine to six. Watch the new candidate counts and compare the lists. Try another phrase or change the number of tables. Reset restores the starting controls. [Phone view](docs/mobile.png) · [Wider search](docs/detail-01.png)

On the tested Python 3.12.4 corpus, these settings changed one query from 50% to 90% to 100% recall at ten. Python versions, available source files, seeds and queries can change the result. All live times are individual observations in the running process.

### Bring your own documents

Prepare a UTF-8 JSONL file with one object per line. Each object has three nonempty string fields named `id`, `title` and `text`. IDs must be unique. Use at most 5,000 documents and 12 MiB of input. The maximum field lengths are 160, 240 and 4,096 characters respectively. The vocabulary limit is 50,000 terms. Queries are limited to 320 characters. Unknown terms are dropped. A query or document with no usable terms is rejected.

```sh
vb build --jsonl articles.jsonl --seed 71 --out articles.vb
vb query articles.vb "data retention" --json
vb bench articles.vb --queries questions.txt --repeats 10 --out timings.json
vb serve articles.vb --port 8824
```

Use one query per line with at most 100 queries. Each custom corpus needs its own query list for measurement. Build a new index file to update or remove documents. Rebuilding recomputes document frequencies and all signatures. Output paths must be unused.

Use trusted local files. Indexes include original document text and are unencrypted. Keep the server on a single-user machine. It binds to loopback, accepts only fixed routes and does not log requests. Export JSON contains query text, matched documents, similarity scores, candidate IDs and per-table evidence. Review files before sharing. The CLI benchmark stores queries and numeric document positions. The digest identifies the normalized input records and does not authenticate the index.

### Methods

1. [Exact retrieval](vectorbench/exact.py) splits identifiers, folds case and removes a short English stop list. Title and text share one bag. Each term receives `(1 + ln count) × (1 + ln((N + 1)/(df + 1)))`. Divide by the L2 norm. Dot products are now cosine similarities. Keep positive scores only and break ties by document ID.
2. [Random hyperplanes](vectorbench/index.py) use a reproducible Gaussian matrix, 12 tables and up to 14 bits per table. A dot-product sign sets each bit. The query looks up matching signatures and neighbors differing by up to the selected radius. Candidates from different buckets are deduplicated. The same exact scorer reranks them. Table order and bit prefixes stay fixed across settings for a given corpus and seed.
3. Recall is the fraction of the exact positive top K recovered by the approximate list. The denominator shrinks if fewer than K scores are positive. This measures agreement with the lexical ranking. It gives no judgment of human relevance.

### Verify

```sh
python -m pip install numpy==2.5.5
python -m unittest discover -s tests -v
vb bench python.vb --out sweep.json
python -m pip install ruff==0.17.7 playwright==1.66.0
ruff check .
node --check vectorbench/ui/app.js
# With vb serve python.vb running on port 8823, Chrome installed and Python 3.12.4 source
python scripts/capture.py
python -m playwright install ffmpeg
python scripts/capture.py --video
ffmpeg -i artifacts/demo.webm -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart artifacts/demo.mp4
```

Read the [experiment notes](docs/experiment.md) and [raw measurements](docs/measurements.json) for the tested workloads. The capture script asserts specific CPython 3.12.4 results. Use the default seed and bundled corpus selection.

### Sources

The installed [CPython standard library](https://github.com/python/cpython/tree/v3.12.4/Lib) supplies the example text. [corpus.py](vectorbench/corpus.py) parses 49 named module files without importing them. It selects function and class docstrings, normalizes whitespace and retains at most 1,600 characters per definition. The demo includes identifiers and short excerpts. The corpus and model index are built locally. [Python Software Foundation license and notices](docs/PYTHON-LICENSE.txt) · [Python license history](https://docs.python.org/3.12/license.html) · [Team](AUTHORS.md)
