# Verification record

Apple M5, macOS 26.6, Python 3.12.4, Apple LLVM 21.0.0. Measured report built from local revision `df6bcb8`. The raw results record the machine and exact workload hashes.

## Native and Python checks

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . numpy==2.5.5 cmake==4.1.3
python -m unittest discover -s tests -v
cmake -S . -B build/native
cmake --build build/native --parallel 1
ctest --test-dir build/native
c++ -std=c++20 -isystem "$(xcrun --show-sdk-path)/usr/include/c++/v1" \
  -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -Inative \
  native/search.cpp tests/native_check.cpp -o build/native/sanitize
build/native/sanitize
```

Observed **20 tests passed**, CTest 1/1 passed, no sanitizer diagnostics on the native check. The SDK flag in the sanitizer command is macOS-specific. The first local compiler attempt failed to locate `cstddef`. Build helpers now select the active SDK's C++ headers if available.

The independent NumPy oracle computes and stably sorts a full score vector across cosine, IP and squared L2 at dimensions 1, 7, 16, 31, 32, 65 and 383. Results match IDs, with score tolerances of 1e-11 relative and 1e-10 absolute. Cases include duplicate rows, ties, empty lists, zero vectors and malformed buffers. Concurrent searches use three readers of one immutable index. Other tests cover split leakage, labels, invalid configuration, memory preflight, stale recipes, HTML injection, gate status codes and the prior sparse workflow. There is no thread sanitizer, production-size load test or claim of exhaustive coverage.

## Clean install and external files

From a fresh environment, without NumPy installed and with outputs outside the package directory, the following sequence was checked.

```sh
mkdir -p artifacts
python3.12 -m venv artifacts/clean
artifacts/clean/bin/python -m pip install .
cd artifacts
clean/bin/vb --help
clean/bin/vectorrace demo --out clean-run --repeats 21 --check 1
clean/bin/vectorrace rerun clean-run/vectors.jsonl clean-run/queries.jsonl clean-run/recipe.json --out clean-replay
clean/bin/vectorrace compare clean-run/vectors.jsonl clean-run/queries.jsonl --out clean-pass --check 16
```

The `vb` help command returned 0. The dense commands returned 3, 3 and 0 respectively. Compared JSON for all 23 queries across demo and rerun. Identical workload ID, hits, routing, visit prefix, missing IDs, extras, recall and candidate counts. Timings changed. The README six-row L2 example and recipe both returned 0. With one list it recovered three exact neighbors and with both lists it recovered five. The supplied item `f` lay outside the exact top five.

## Browser and source checks

```sh
python -m pip install playwright==1.66.0 ruff==0.17.7
ruff check tests vectorbench scripts setup.py
node --check vectorbench/race/report/app.js
python scripts/race_capture.py
```

Source checks passed. Chrome with network disabled rendered the stored report at 1440 × 940 and 390 × 844. Assertions cover the 40% → 60% → 100% path, a second query, visit prefix, sweep, filtering, split switch, download, reset and mobile controls. No console errors, page errors, external requests or page-width overflow were observed. Reviewed [desktop](docs/race-hero.png), [phone](docs/race-mobile.png) and [sweep](docs/race-sweep.png). The screenshots show the saved native timings.
