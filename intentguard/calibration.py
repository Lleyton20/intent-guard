"""Making confidence scores mean what they say.

A classifier's softmax output is often over-confident: it says 0.95 when it is
right 80% of the time. A guardrail that thresholds on confidence needs those
numbers to be honest, so we apply temperature scaling (Guo et al., 2017):
divide the logits by one learned number T before the softmax. T is fit on the
validation set, it never changes which intent is predicted, only how sure the
model claims to be.

Expected calibration error (ECE) measures the gap: bucket predictions by
confidence and compare each bucket's average confidence to its accuracy.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def negative_log_likelihood(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> float:
    probs = softmax(logits, temperature)
    return float(-np.mean(np.log(probs[np.arange(len(targets)), targets] + 1e-12)))


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Grid-search the temperature that minimizes validation NLL.

    A 1-D search is all this needs; a coarse log-spaced grid followed by a
    fine one around the best value is simple and exact enough."""
    coarse = np.geomspace(0.01, 100.0, 200)
    best = min(coarse, key=lambda t: negative_log_likelihood(logits, targets, t))
    fine = np.linspace(best * 0.8, best * 1.25, 200)
    return float(min(fine, key=lambda t: negative_log_likelihood(logits, targets, t)))


def reliability_bins(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15):
    """Per-bin (mean confidence, accuracy, count), for ECE and reliability plots."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            bins.append((float(confidence[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return bins


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    n = len(confidence)
    return float(sum(count / n * abs(conf - acc) for conf, acc, count in reliability_bins(confidence, correct, n_bins)))
