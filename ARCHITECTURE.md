# Retrieval path

1. [data.py](vectorbench/race/data.py) parses one line at a time, hashes source bytes and packs vectors in FP32. It enforces IDs, model consistency, labels and the split contract. Sorting documents by ID makes native row indices the secondary ranking key.
2. [bindings.cpp](native/bindings.cpp) requires a flat contiguous FP32 buffer and makes an owned copy before releasing the GIL. [search.cpp](native/search.cpp) keeps 64-byte aligned, padded rows. It accumulates scores in double precision, with contraction disabled. Cosine normalizes vectors before comparing them. Squared L2 uses differences. Inner product keeps raw vectors.
3. Exact scans every row using a bounded top-k heap. IVF chooses distinct seed rows with MT19937-64, alternates assignment and center updates, then assigns once more. It normalizes cosine centers and retains the old center on antipodal cancellation. An empty center takes the row with worst assignment cost. Ties can still leave empty lists. IP's mean-center routing is a heuristic.
4. Query routing sorts every centroid by cost and list number. IVF scores every posting in the first nprobe lists using the same scorer as exact. The only early exclusion is list routing. A scored row outside final top-k lost on its score or tie key. A missed exact neighbor must have been in a later list. An empty or short result stays short.
5. [engine.py](vectorbench/race/engine.py) warms, samples, then traces each setting and asserts traced and untraced rankings and work counts agree. Queries run sequentially. A fixed index also supports concurrent readers. Search has per-call scratch state. Changes and deletions require a rebuild. There is no mutable writer or binary snapshot loader.
6. [cli.py](vectorbench/race/cli.py) stages a complete result in a temporary sibling, then renames it. The [inspector](vectorbench/race/report/) consumes that same result without network access. No client-side similarity calculation or synthetic projection is involved.

## Report format

`vectorrace/1` is shared by the report and recipe. `hashes` identifies both input files and the sorted configuration JSON by SHA-256. The workload ID includes these hashes and the schema version. It excludes machine timings, source revision and compiler. Save the implementation revision separately. A recipe contains only schema, hashes and settings. Reruns rebuild from the original inputs.

`labels` pairs stable IDs with display labels. `sizes` uses zero-based list IDs. Each entry includes the exact top-k and each measured IVF top-k with scores, posting lists, missing IDs, extra IDs, candidate count and raw microseconds. Centroid scores appear in query routing order. All settings share the widest visit prefix because adding a probe only appends a list. Take at most the chosen candidate count from that prefix. The limit defaults to 80 visits per query. Full centroid routing and ranked hits are retained separately. Label metrics use supplied expectations only.

`tables` holds split-level summaries. A point is on the IVF frontier if no other measured point improves recall or p95 without worsening the other. The selector filters by mean recall, worst recall and optional p95, then minimizes p95, breaking ties by better recall and fewer lists. Memory preflight applies to the entire workload. The selector can return infeasible. A gate evaluates the chosen or fixed point on test.

## Cost

For N vectors of dimension D, L lists and I updates, training uses O((I+1)NLD) work. Exact uses O(N(D+log k)) per query. Probing C candidates costs O(LD + L log L + C(D+log k)). No N-by-N matrix is built. Inputs and outputs are in memory. Many queries, lists, probes, repeats, long labels or large trace prefixes can make reports substantial.
