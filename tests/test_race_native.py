import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from vectorbench.race._native import Index


def oracle(x, q, metric, k):
    # Separate implementation. Compute the dense similarity vector, then sort.
    if metric == "cosine":
        x = x / np.linalg.norm(x.astype("d"), axis=1, keepdims=True)
        q = q / np.linalg.norm(q.astype("d"))
        x = x.astype("f")
        q = q.astype("f")
    x, q = x.astype("d"), q.astype("d")
    scores = np.sum((x - q) ** 2, axis=1) if metric == "l2" else x @ q
    cost = scores if metric == "l2" else -scores
    indices = np.argsort(cost, kind="stable")[:k]
    return indices, scores[indices]


class TestNative(unittest.TestCase):
    def test_against_numpy(self):
        for seed, d in enumerate([1, 7, 16, 31, 32, 65, 383]):
            gen = np.random.default_rng(seed)
            x = gen.normal(size=(131, d)).astype("f")
            x[5] = x[4]
            for metric in ("cosine", "ip", "l2"):
                ix = Index(x.ravel(), d, metric, 9, 5, seed)
                self.assertEqual(sum(ix.sizes), len(x))
                for q in (x[4], gen.normal(size=d).astype("f")):
                    ids, scores = oracle(x, q, metric, 13)
                    a = ix.search(q, 13, 0)
                    b = ix.search(q, 13, 9, 10)
                    np.testing.assert_equal([i for i, _ in a.hits], ids)
                    np.testing.assert_allclose(
                        [s for _, s in a.hits], scores, rtol=1e-11, atol=1e-10
                    )
                    self.assertEqual(a.hits, b.hits)
                    self.assertEqual((b.candidates, len(b.visits)), (131, 10))
                    self.assertGreater(ix.bytes, x.nbytes)

    def test_routes_visits_and_concurrency(self):
        x = np.arange(81, dtype="f")
        ix = Index(x, 3, "l2", 5, 4, 12)
        other = Index(x, 3, "l2", 5, 4, 12)
        self.assertEqual(ix.assignments, other.assignments)
        x.fill(0)

        def run(p):
            return ix.search([1, 2, 3], 5, p, 30)

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(run, [1, 2, 3, 4, 5] * 10))
        for i, r in enumerate(results):
            p = i % 5 + 1
            self.assertEqual(r.hits, results[p - 1].hits)
            self.assertEqual(r.hits, sorted(r.visits, key=lambda x: (x[1], x[0]))[:5])
            self.assertEqual(r.candidates, len(r.visits))
            visited = {c for c, _ in r.routes[:p]}
            self.assertEqual(
                set(i for i, _ in r.visits),
                {i for i, c in enumerate(ix.assignments) if c in visited},
            )
            self.assertEqual(r.hits[0], (0, 3.0))

    def test_degenerate_and_zero(self):
        for metric in ("ip", "l2", "cosine"):
            ix = Index(np.ones(14, dtype="f"), 2, metric, 7, 3, 100)
            self.assertIn(0, ix.sizes)
            self.assertEqual([i for i, _ in ix.search([1, 1], 3, 1).hits], [0, 1, 2])
        with self.assertRaises(ValueError):
            ix.search([0, 0], 2, 0)
        with self.assertRaises(ValueError):
            Index(np.zeros(4, dtype="f"), 2, "cosine", 1, 1, 2)

    def test_invalid(self):
        for bad in [
            np.zeros(2),
            np.zeros(4, dtype="f")[::2],
            np.array([1, np.nan], "f"),
            np.zeros(3, dtype="f"),
        ]:
            with self.assertRaises(ValueError):
                Index(bad, 2, "ip", 1, 1, 1)
        ix = Index(np.ones(8, dtype="f"), 2, "l2", 2, 1, 1)
        for q, k, p in [([1], 2, 1), ([1, np.inf], 1, 1), ([1, 1], 0, 0), ([1, 1], 1, 3)]:
            with self.assertRaises(ValueError):
                ix.search(q, k, p)
