import tempfile
import unittest
from pathlib import Path

from vectorbench.corpus import save
from vectorbench.index import Config, Index, masks, project


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.docs = [{"id": str(i), "title": "blue", "text": f"ink {i}"} for i in range(30)]
        self.db = Index(self.docs, {"name": "fixture"})

    def test_seed_and_recall(self):
        self.assertEqual(self.db.codes, Index(self.docs, {"name": "fixture"}).codes)
        self.assertNotEqual(self.db.codes, Index(self.docs, {"name": "fixture"}, 42).codes)
        result = self.db.compare("blue ink 8", Config(k=5))
        self.assertEqual(result["exact"][0]["id"], "8")
        self.assertEqual(result["approx"][0]["id"], "8")
        self.assertAlmostEqual(result["exact"][0]["score"], 1)
        for item in result["exact"] + result["approx"]:
            self.assertEqual(min(item["distances"]) <= 1, item["index"] in result["candidates"])
        self.assertEqual(sum(t["added"] for t in result["tables"]), len(result["candidates"]))

    def test_probe(self):
        q = self.db.encode("ink")
        for bits in (4, 9, 14):
            keys = project(self.db.matrix, q, bits, 4)
            prev = set()
            for radius in range(3):
                cfg = Config(bits, 4, radius)
                _, actual, _ = self.db.approximate(q, cfg)
                expected = {
                    i
                    for i, codes in enumerate(self.db.codes)
                    if any(
                        ((codes[t] & ((1 << bits) - 1)) ^ key).bit_count() <= radius
                        for t, key in enumerate(keys)
                    )
                }
                self.assertEqual(expected, actual)
                self.assertTrue(prev <= actual)
                prev = actual
        self.assertEqual(len(set(masks(14, 2))), 106)

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "idx"
            save(f, self.db.payload())
            restored = Index.load(f)
            self.assertEqual(restored.codes, self.db.codes)
            self.assertEqual(restored.vectors, self.db.vectors)
            with self.assertRaises(FileExistsError):
                save(f, self.db.payload())
            for i, field in enumerate(("codes", "vocab", "vectors")):
                bad = self.db.payload()
                bad[field] = []
                file = Path(tmp) / str(i)
                save(file, bad)
                with self.assertRaises(ValueError):
                    Index.load(file)

    def test_rebuild(self):
        new = Index(self.docs[:-1], {"name": "updated"})
        self.assertNotEqual(new.sha, self.db.sha)
        self.assertNotIn("29", new.vocab)
        with self.assertRaises(ValueError):
            new.encode("29")
        for cfg in ({"bits": 1}, {"tables": 13}, {"radius": -1}, {"k": 31}, {"k": True}):
            with self.assertRaises(ValueError):
                Config(**cfg)
