import math
import unittest

from vectorbench.exact import counts, fit, normalize, rank, recall


class ExactTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"id": i, "title": t, "text": t}
            for i, t in (("b", "blue ink"), ("a", "blue ink"), ("c", "green paper"))
        ]
        self.vocab, self.vec = fit(self.docs)

    def test_normalization(self):
        for row in self.vec:
            self.assertAlmostEqual(sum(n * n for n in row.values()), 1)
        self.assertAlmostEqual(self.vocab["green"][1], 1 + math.log(2))
        self.assertEqual(counts("get_name getName"), {"get": 2, "name": 2})

    def test_reference(self):
        q = normalize(counts("blue"), self.vocab)
        result = rank(self.docs, self.vec, q, range(3), 5)
        self.assertEqual([i for i, _ in result], [1, 0])
        self.assertAlmostEqual(result[0][1], 1 / math.sqrt(2))
        self.assertEqual(recall(result, result[:1]), 0.5)
        self.assertEqual(recall(result, []), 0)
        self.assertIsNone(recall([], []))

    def test_invalid(self):
        for docs in (
            [],
            self.docs * 2,
            [dict(self.docs[0], text="")],
            [dict(self.docs[0], title="the", text="an")],
        ):
            with self.assertRaises(ValueError):
                fit(docs)
        for text in ("", "unknown", "the"):
            with self.assertRaises(ValueError):
                normalize(counts(text), self.vocab)
