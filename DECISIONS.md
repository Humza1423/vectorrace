# Engineering decisions

**Hypothesis.** A search engineer can distinguish index error from a relevance disagreement faster by inspecting one missing ID and replaying a fixed gate on the same embeddings. No practitioner interviews or external trials have been conducted.

**Exact first.** The simplest substitute is an independent NumPy score vector sorted by distance. We use that as a test oracle. The native comparison adds the actual IVF posting list and route rank that excluded each result. Ranking ties have a stable secondary key. Exact agreement alone cannot validate an embedding model.

**Trace the execution we own.** Flat and IVF share IDs and scoring. This makes exclusion attributable to routing. A separate Faiss or database deployment could use different training, layout and tie handling. We cannot infer its visited nodes from our report. Graph traversal and external adapters remain open work.

**Files over a service.** A self-contained report works with sensitive vectors on a disconnected machine and can be retained with a failing CI run. Keeping labels and IDs makes it sensitive too. JSON allows inspection, but loads and exports can be expensive. Staging prevents exposing a partial successful report after a normal failure. Use distinct destinations for concurrent jobs.

**Recipe over index serialization.** Rebuilding from verified input bytes keeps versioning and data provenance simple. This costs a fresh training pass on every run. A future binary format needs size checks, corruption tests and compatibility rules before adoption.

**Keep the sparse baseline.** The existing `vb` CLI covers lexical retrieval on raw text and signature-distance explanations. Dense VectorRace accepts caller-provided vectors. Its example reuses the same public source selection with an explicit feature hashing step.
