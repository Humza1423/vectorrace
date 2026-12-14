# Supported scope and next work

The verified dense workflow uses a local macOS arm64 machine, Python 3.12.4 and a C++20 compiler. Build support on Linux is intended but unverified. Windows is unsupported. The tested example is a small 1,630 by 128 workload. Larger local jobs require enough memory for both inputs, native copies and full report data. The default 512 MiB estimate is a preflight screen, not a hard process or browser limit. Scalar code, serial training and an in-memory JSON report favor inspection over scale.

| Status | Scope |
| --- | --- |
| Implemented and verified | Native exact and IVF, Python extension, JSONL validation, three metrics, deterministic tie ordering, concurrent readers, NumPy oracle, traced misses, labeled tests, fixed and auto gates, saved recipe replay, offline report and original sparse workflow tests |
| Partial | Timing uncertainty on a shared machine, no independent load generator. Per-query visit evidence retains a prefix. The settings are replayable, but no native binary index snapshot exists. Large-input testing covers error paths and estimates only. |
| Blocked | No blocker for the tested local release. External-user trials need participating users and permission to contact them. No interviews, adoption figures or user outcomes are claimed. |
| Proposed | HNSW, SIMD dispatch, external index adapters, large public ANN datasets, binary snapshots, race-detector runs and sustained throughput tests. No results are claimed for these. |

Current next task is to run a consented, independently supplied workload and compare the failure explanation with a manual NumPy baseline. Use those findings before targeting a second ANN algorithm. Thresholds for one model, corpus or split have no guarantee on another. No deployed service, package registry entry or public release has been created here.
