# When the tune split asks for every list

[Raw results](docs/race.json) · [Replay recipe](docs/race-recipe.json) · [Offline report](docs/race.html) · [Source license](docs/PYTHON-LICENSE.txt)

**One probe missed 27 of 40 exact neighbors across eight test queries.** Eight probes recovered 38. Those same eight probes only reached 88% on the 15 tuning queries, so the 95% tune constraint selected 16. Scoring every list took a higher median time than the flat scan in both splits on this run. For this small example flat search is the simpler choice when full agreement matters.

## Recorded test split

| Path | Mean R@5 | Worst R@5 | Mean scored | p50 µs | p95 µs | p99 µs | Searches/s¹ | Trace p50 µs² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IVF 1 | 32.5% | 0% | 99.25 | 19.40 | 48.21 | 53.17 | 39,787 | 21.25 |
| IVF 2 | 62.5% | 0% | 217.50 | 42.98 | 107.92 | 182.71 | 19,774 | 49.58 |
| IVF 4 | 85% | 40% | 425.63 | 80.81 | 161.38 | 301.67 | 9,341 | 87.42 |
| IVF 8 | 95% | 80% | 891.13 | 183.02 | 326.79 | 620.42 | 5,024 | 192.96 |
| IVF 16 | 100% | 100% | 1,630 | 323.69 | 511.13 | 933.38 | 2,624 | 369.75 |
| Flat | 100% | 100% | 1,630 | 271.73 | 426.96 | 1,174.46 | 3,243 | — |

1. Reciprocal mean native search time at concurrency one. Warmup, Python conversion, report rendering and disk I/O are outside the timer. Centroid scoring, heap work and query preparation are inside. These are service-time estimates, with no sustained load test.
2. One separate traced call per query and setting. The first 80 visits at most and all centroid scores are copied. Small sample and fixed ordering make the difference an imprecise indication of tracing overhead.

Every measured IVF point lies on the mean recall vs p95 frontier among IVF points in this run. Adding the flat baseline dominates the all-list IVF point on p95. The IVF-only selector cannot choose flat. p99 for flat also exceeded all-list IVF on test. The small sample and competing jobs rule out confident latency rankings.

## Method and reproduction

- Apple M5, 24 GiB, macOS 26.6 arm64, CPython 3.12.4, Apple LLVM 21.0.0, C++20 `-O3 -ffp-contract=off`, pybind11 3.0.1. Local machine shared with other workloads.
- 1,630 functions/classes from 49 installed Python modules. Docstrings and names feed the existing TF-IDF tokenizer. SHA-256 maps terms into 128 unsigned slots. The model uses seven-decimal rounding before FP32 ingestion. Hash collisions can create implausible semantic matches. No labeled relevance tasks in this benchmark.
- Cosine, 16 lists, six training updates, seed 71. Separate sets of 15 tuning and eight test phrases. One warmup per query and setting, followed by 21 samples in rotating setting order. Median and nearest-rank p95/p99 pool 168 test or 315 tuning observations per setting. No runtime failures. The single-probe gate deliberately fails the 95% target.
- Native constructor including buffer conversion took 32.95 ms. Index allocation estimate 869,328 bytes, about 533 bytes per vector. Process peak RSS through evaluation was 40,583,168 bytes, including example generation, excluding later serialization. Preflight estimates are advisory.
- The stored run ID starts with `9fac37f928d6`. Full hashes, model ID, environment and raw timings are in the JSON. Replaying the same inputs under heavier contention raised the one-probe test p95 from 48.21 to 197.67 µs with the same ranking results. [Replay measurements](docs/race-replay.json). Treat these as two observations on one machine.

```sh
vectorrace demo --out recorded --repeats 21 --check 1
# The command above writes the report and exits 3.
vectorrace rerun recorded/vectors.jsonl recorded/queries.jsonl recorded/recipe.json --out replayed
# Expected 3 again for this corpus.
vectorrace compare recorded/vectors.jsonl recorded/queries.jsonl --check 16 --out full
# Expected 0.
```

Changing Python source versions can change IDs and rankings. The [sparse baseline](docs/experiment.md) has its own metric denominator and dimensions. Its results are a separate experiment.
