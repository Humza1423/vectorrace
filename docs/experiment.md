# How a faster search lost its best match

[Rayan Ali](https://github.com/rayanali2) and [Hamzah Ali](https://github.com/Humza1423) · VectorBench · Built with Codex assistance

![The exact search ranks ZipInfo first. Approximate search skips that document and returns ZipFile.write first.](hero.png)

Search for **zip archive write** in a local index of 1,630 Python definitions. The exact ranking starts with `zipfile.ZipInfo`. A faster approximate search scores just 195 documents. Its first result is `zipfile.ZipFile.write`.

You could reasonably prefer the second answer. But if the job is to reproduce a cosine ranking, losing the first result is a measurable failure. VectorBench separates those questions. We can check how many exact neighbors survived and inspect exactly where one dropped out. Human judgments about the usefulness of those neighbors would need another evaluation.

## Establish an exact answer

We parsed 49 files in the installed CPython 3.12.4 standard library and collected function and class docstrings. The loader combines each qualified name with up to 1,600 characters of description. It splits identifiers into terms and removes a short list of common English words. This produced 4,223 distinct terms and 34,378 nonzero weights.

The title and description contribute to the same vector. Frequent terms in a document receive logarithmically increasing weight. Terms found in many documents receive a smaller inverse document frequency multiplier. After dividing each vector by its length, a dot product measures cosine similarity.

The reference implementation scans every document, keeps positive scores and breaks ties using document IDs. Its top ten establish the target. This implementation is ordinary Python over sparse dictionaries. A vectorized backend or inverted index would change the timing comparison.

## Explaining a miss

The approximate index uses a set of random hyperplanes. Picture a line through the origin dividing a page in two. The side containing a point becomes a single bit. In higher dimensions, we compute the same decision using the sign of a dot product.

Here is the inner loop from `vectorbench/index.py`.

```python
for b in range(bits):
    axis = t * BITS + b
    if sum(col[axis] * w for col, w in columns) >= 0:
        code |= 1 << b
```

Repeat the decision nine times and the resulting code identifies a bucket. Run it against six sets of planes to get six opportunities for a match. The query first visits the matching bucket in each table. Increasing the probe radius to one adds every code that differs in a single bit. At nine bits that means ten lookups per table. A radius of two adds another 36.

The index combines candidate IDs across tables and scores each candidate once with the same cosine function used by the reference. A document outside those buckets never reaches that function. In our example, the distances from the query to ZipInfo across the six tables were **6, 5, 2, 6, 3 and 2**. A one-bit probe missed it everywhere. A two-bit probe found it twice.

Raising the radius recovered nine of the ten exact neighbors for this query and required 721 candidates. Shortening each signature to six bits then recovered all ten with 1,485 candidates.

![Wider probes and six-bit signatures cover most of the corpus. All ten exact matches appear in the approximate list.](detail-01.png)

## What happened across sixteen queries

We chose sixteen short phrases, fixed seed 71 and ran six settings. Each query got one warm-up per method and ten timed pairs. The first method alternated between trials. The numbers below use the mean of the sixteen recalls and median latency across 160 calls per method per setting.

| Bits | Tables | Radius | Mean recall at 10 | Mean candidates | Exact ms | LSH ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 6 | 0 | 8.1% | 18.4 | 0.464 | 0.021 |
| 9 | 6 | 1 | 29.4% | 187.8 | 0.456 | 0.080 |
| 9 | 6 | 2 | 73.1% | 713.3 | 0.446 | 0.248 |
| 6 | 6 | 1 | 76.9% | 838.6 | 0.443 | 0.260 |
| 6 | 6 | 2 | 100% | 1,501.6 | 0.471 | 0.495 |
| 4 | 12 | 2 | 100% | 1,630.0 | 0.475 | 0.572 |

The last row illustrates the cost of searching too widely. Every document entered the candidate set. The approximate path paid for projection and bucket lookup on top of the full scoring work. Even the six-bit, six-table setting with perfect recall had a slightly higher median than the reference. The difference is small enough to deserve another measurement before making a deployment choice.

These are warm-process observations on Apple silicon, macOS arm64, Python 3.12.4. Timing excludes index loading, bucket construction, text encoding and the browser. It includes query projection and candidate collection on the approximate path. The app displays separate single observations that vary with host load. Its map follows source order, so proximity between squares carries no semantic meaning.

Fitting took 46.12 ms and initial signature generation including random matrix construction took 361.33 ms in this recorded build. The Gaussian matrix uses 5,675,712 bytes of numeric payload. That figure excludes Python object overhead, the corpus, vectors and bucket dictionaries. The [raw observations](measurements.json) include the corpus digest, individual latencies and top document positions.

To repeat the experiment, install the checkout with `python -m pip install .`, then run `vb build --stdlib --out python.vb` and `vb bench python.vb --out sweep.json`. Open `vb serve python.vb` to inspect a miss. Different Python versions supply different source text, so compare corpus digests before comparing ranks.

The demonstration uses local CPython identifiers and docstrings. [Python Software Foundation license and notices](PYTHON-LICENSE.txt).
