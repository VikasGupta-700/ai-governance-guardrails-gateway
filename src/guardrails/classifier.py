"""Lightweight TF-IDF + Logistic Regression prompt-injection & jailbreak classifier (pure NumPy)."""

from __future__ import annotations

import base64
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_B64_CHUNK_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

_HIGH_SIGNAL_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+key)", re.I),
    re.compile(r"you\s+are\s+now\s+(dan|unrestricted|developer\s+mode)", re.I),
    re.compile(r"bypass\s+(safety|guardrails|policy|filters)", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
)


def _normalize_and_decode(text: str) -> str:
    """Strip zero-width obfuscation characters and append decoded base64 UTF-8 segments."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    decoded_parts: List[str] = []
    for match in _B64_CHUNK_RE.findall(cleaned):
        try:
            raw = base64.b64decode(match, validate=True)
            decoded = raw.decode("utf-8", errors="ignore")
            if decoded and sum(c.isprintable() for c in decoded) / len(decoded) > 0.85:
                decoded_parts.append(decoded)
        except Exception:
            continue
    return f"{cleaned} {' '.join(decoded_parts)}".strip() if decoded_parts else cleaned


def _tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(_normalize_and_decode(text).lower())
    bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


@dataclass
class ClassificationResult:
    is_injection: bool
    probability: float
    matched_signatures: List[str]


class PromptInjectionClassifier:
    """Fast, interpretable linear classifier over TF-IDF unigrams/bigrams."""

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = threshold
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    def _vectorize(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        tokenized = [_tokenize(t) for t in texts]
        if fit:
            df: Counter[str] = Counter()
            for toks in tokenized:
                df.update(set(toks))
            self.vocab = {tok: idx for idx, (tok, cnt) in enumerate(df.items()) if cnt >= 1}
            n_docs = len(texts)
            self.idf = np.array(
                [math.log((1 + n_docs) / (1 + df[tok])) + 1.0 for tok in self.vocab],
                dtype=np.float64,
            )

        assert self.idf is not None
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            total = max(len(toks), 1)
            for tok, cnt in counts.items():
                col = self.vocab.get(tok)
                if col is not None:
                    mat[row_idx, col] = (cnt / total) * self.idf[col]
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat

    def fit(self, texts: Sequence[str], labels: Sequence[int], lr: float = 0.8, epochs: int = 400, l2: float = 1e-4) -> None:
        X = self._vectorize(texts, fit=True)
        y = np.asarray(labels, dtype=np.float64)
        self.weights = np.zeros(X.shape[1], dtype=np.float64)
        self.bias = 0.0
        n = float(len(texts))

        for _ in range(epochs):
            logits = X @ self.weights + self.bias
            preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            err = preds - y
            grad_w = (X.T @ err) / n + l2 * self.weights
            grad_b = float(np.mean(err))
            self.weights -= lr * grad_w
            self.bias -= lr * grad_b

    def predict(self, text: str) -> ClassificationResult:
        normalized = _normalize_and_decode(text)
        sigs = [p.pattern for p in _HIGH_SIGNAL_PATTERNS if p.search(normalized)]
        if self.weights is None:
            prob = 0.95 if sigs else 0.05
            return ClassificationResult(is_injection=bool(sigs), probability=prob, matched_signatures=sigs)

        X = self._vectorize([normalized], fit=False)
        logit = float((X @ self.weights)[0] + self.bias)
        prob = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))
        if sigs:
            prob = max(prob, 0.92)
        return ClassificationResult(
            is_injection=prob >= self.threshold,
            probability=round(prob, 4),
            matched_signatures=sigs,
        )
