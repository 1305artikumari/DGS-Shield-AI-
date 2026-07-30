"""Lexical feature extraction for classical machine-learning models."""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import DATA_DIR

VOWELS = set("aeiou")


class DomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Convert domains into deterministic numeric lexical features."""

    feature_names = [
        "length",
        "label_count",
        "digit_ratio",
        "vowel_ratio",
        "consonant_ratio",
        "hyphen_ratio",
        "unique_ratio",
        "entropy",
        "max_consonant_run",
        "max_digit_run",
        "mean_label_length",
        "dictionary_ratio",
    ]

    def __init__(self, words_path: str | Path | None = None):
        self.words_path = str(words_path or DATA_DIR / "words.txt")
        self.words_: set[str] = set()

    def fit(self, X: object, y: object = None) -> "DomainFeatureExtractor":
        path = Path(self.words_path)
        if path.exists():
            words = pd.read_csv(path, usecols=[0]).iloc[:, 0].dropna().astype(str)
            self.words_ = {
                word.lower()
                for word in words
                if 3 <= len(word) <= 25 and word.isalpha()
            }
        return self

    @staticmethod
    def _entropy(text: str) -> float:
        counts = Counter(text)
        length = max(len(text), 1)
        return -sum(
            (count / length) * math.log2(count / length) for count in counts.values()
        )

    @staticmethod
    def _max_run(text: str, pattern: str) -> int:
        matches = re.findall(pattern, text)
        return max((len(match) for match in matches), default=0)

    def _dictionary_ratio(self, text: str) -> float:
        if not self.words_:
            return 0.0
        labels = text.replace("-", ".").split(".")
        covered = sum(len(label) for label in labels if label in self.words_)
        return covered / max(sum(map(len, labels)), 1)

    def _extract(self, domain: str) -> list[float]:
        text = str(domain).lower()
        compact = text.replace(".", "")
        length = max(len(compact), 1)
        labels = text.split(".")
        alpha_count = sum(character.isalpha() for character in compact)
        vowel_count = sum(character in VOWELS for character in compact)
        return [
            len(compact),
            len(labels),
            sum(character.isdigit() for character in compact) / length,
            vowel_count / length,
            max(alpha_count - vowel_count, 0) / length,
            compact.count("-") / length,
            len(set(compact)) / length,
            self._entropy(compact),
            self._max_run(compact, r"[^aeiou\d\W]+"),
            self._max_run(compact, r"\d+"),
            np.mean([len(label) for label in labels]),
            self._dictionary_ratio(text),
        ]

    def transform(self, X: object) -> np.ndarray:
        values = np.asarray(X, dtype=object).reshape(-1)
        return np.asarray([self._extract(str(domain)) for domain in values], dtype=float)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)
