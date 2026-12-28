"""Near-duplicate removal with MinHash and locality-sensitive hashing (LSH).

Complaints often reuse letter templates. If a template sits in both train and test,
scores look better than they are. We keep only the earliest text of each group.
"""

import re
import zlib
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

SHINGLE, N_HASHES, BANDS = 5, 64, 16
PRIME = (1 << 31) - 1
_rng = np.random.default_rng(0)
_A = _rng.integers(1, PRIME, N_HASHES, dtype=np.uint64)[:, None]
_B = _rng.integers(0, PRIME, N_HASHES, dtype=np.uint64)[:, None]


def shingles(text: str) -> np.ndarray:
    """Sorted unique hashes of all 5-word sequences (letters only, lower case)."""
    words = re.findall(r"[a-z]+", text.lower())
    last = max(1, len(words) - SHINGLE + 1)
    grams = (" ".join(words[i : i + SHINGLE]) for i in range(last))
    return np.unique(np.fromiter((zlib.crc32(g.encode()) for g in grams), dtype=np.uint64))


def signature(s: np.ndarray) -> np.ndarray:
    return ((_A * (s % PRIME)[None, :] + _B) % PRIME).min(axis=1).astype(np.uint32)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    both = len(np.intersect1d(a, b, assume_unique=True))
    return both / (len(a) + len(b) - both)


def first_of_each_group(texts: Sequence[str], threshold: float = 0.7) -> np.ndarray:
    """Boolean mask that keeps the first text of each near-duplicate group.

    Inside an LSH bucket, texts are compared with the bucket's first member only, which
    stays fast for large templates. Passes repeat on the survivors until nothing is removed.
    """
    sets = [shingles(t) for t in texts]
    sigs = np.stack([signature(s) for s in sets])
    keep = np.ones(len(texts), dtype=bool)
    rows = N_HASHES // BANDS
    removed = True
    while removed:
        removed = False
        for band in range(BANDS):
            buckets: dict[bytes, list[int]] = defaultdict(list)
            for i in np.flatnonzero(keep).tolist():
                buckets[sigs[i, band * rows : (band + 1) * rows].tobytes()].append(i)
            for first, *others in buckets.values():
                for i in others:
                    if jaccard(sets[first], sets[i]) >= threshold:
                        keep[i] = False
                        removed = True
    return keep
