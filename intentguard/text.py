"""Turning a message into n-gram features for the PyTorch model.

Each message becomes a bag of:
  * word unigrams   ("book", "ride")
  * word bigrams    ("book_ride")
  * character 3-5-grams of each word ("<bo", "boo", "ook", "ok>", ...)

Character n-grams make the model robust to typos and word forms it never saw
("reservaton", "booking" vs "booked"), which matters for chat messages.
"""

from __future__ import annotations

import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def ngram_features(text: str, char_n: tuple[int, int] = (3, 5)) -> list[str]:
    words = tokenize(text)
    feats = [f"w:{w}" for w in words]
    feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
    lo, hi = char_n
    for word in words:
        padded = f"<{word}>"
        for n in range(lo, hi + 1):
            feats += [f"c:{padded[i:i + n]}" for i in range(len(padded) - n + 1)]
    return feats


class Vocabulary:
    """Maps n-gram features to integer ids. Rare features (seen fewer than
    `min_count` times in training) are dropped, so ids only exist for features
    the model can actually learn something about."""

    def __init__(self, feature_to_id: dict[str, int]):
        self.feature_to_id = feature_to_id

    @classmethod
    def build(cls, texts: list[str], min_count: int = 2) -> "Vocabulary":
        counts = Counter(f for text in texts for f in ngram_features(text))
        kept = sorted(f for f, c in counts.items() if c >= min_count)
        return cls({f: i for i, f in enumerate(kept)})

    def __len__(self) -> int:
        return len(self.feature_to_id)

    def encode(self, text: str) -> list[int]:
        return [self.feature_to_id[f] for f in ngram_features(text) if f in self.feature_to_id]
