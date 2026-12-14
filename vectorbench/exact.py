"""Normalized sublinear TF-IDF and deterministic exact ranking."""

import math
import re
from collections import Counter

from .corpus import checked

STOP = set(
    "a an and are as at be by can for from if in is it of on or that the this to with".split()
)


def counts(text):
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return Counter(term for term in re.findall(r"[^\W_]+", spaced.casefold()) if term not in STOP)


def normalize(counter, vocab):
    weighted = {}
    for term, n in counter.items():
        if term in vocab:
            i, idf = vocab[term]
            weighted[i] = (1 + math.log(n)) * idf
    length = math.sqrt(sum(w * w for w in weighted.values()))
    if not length:
        raise ValueError("no indexed terms in text")
    return {i: w / length for i, w in weighted.items()}


def fit(docs):
    checked(docs)
    bag = []
    frequencies = Counter()
    for row in docs:
        c = counts(row["title"] + " " + row["text"])
        if not c:
            raise ValueError("document has no tokens")
        frequencies.update(c.keys())
        if len(frequencies) > 50000:
            raise ValueError("corpus exceeds 50000 terms")
        bag.append(c)
    vocab = {
        word: (i, 1 + math.log((len(docs) + 1) / (n + 1)))
        for i, (word, n) in enumerate(sorted(frequencies.items()))
    }
    return vocab, [normalize(c, vocab) for c in bag]


def rank(docs, vectors, query, candidates, k):
    """Positive cosine matches only. Tie-break by lexical document ID."""
    hits = []
    for i in candidates:
        vec = vectors[i]
        score = sum(weight * vec.get(j, 0) for j, weight in query.items())
        if score > 0:
            hits.append((i, min(1.0, score)))
    return sorted(hits, key=lambda hit: (-hit[1], docs[hit[0]]["id"]))[:k]


def recall(reference, other):
    expected = {i for i, _ in reference}
    if not expected:
        return None
    return len(expected.intersection(i for i, _ in other)) / len(expected)
