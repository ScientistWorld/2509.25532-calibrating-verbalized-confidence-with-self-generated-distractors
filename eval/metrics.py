"""Calibration metrics used by the paper."""

from __future__ import annotations

import math


def ece(labels: list[int], scores: list[float], bins: int = 10) -> float:
    total = len(labels)
    if total == 0:
        return math.nan
    acc = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [
            i
            for i, score in enumerate(scores)
            if (score >= lo if b == 0 else score > lo) and score <= hi
        ]
        if not idx:
            continue
        conf = sum(scores[i] for i in idx) / len(idx)
        truth = sum(labels[i] for i in idx) / len(idx)
        acc += len(idx) / total * abs(truth - conf)
    return acc


def brier(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    return sum((label - score) ** 2 for label, score in zip(labels, scores)) / len(labels)


def log_loss(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    eps = 1e-6
    clipped = [min(1.0 - eps, max(eps, score)) for score in scores]
    return -sum(
        label * math.log(score) + (1 - label) * math.log(1.0 - score)
        for label, score in zip(labels, clipped)
    ) / len(labels)


def auc(labels: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(labels, scores) if y == 1]
    negatives = [s for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return math.nan
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def distinct_delta(scores: list[float], eps: float) -> float:
    n = len(scores)
    if n < 2:
        return math.nan
    total = n * (n - 1) / 2
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(scores[i] - scores[j]) > eps:
                count += 1
    return count / total


def top_half_error(labels: list[int], scores: list[float]) -> float:
    if not labels:
        return math.nan
    ranked = sorted(zip(scores, labels), reverse=True)
    cutoff = max(1, len(ranked) // 2)
    chosen = ranked[:cutoff]
    return sum(1 - label for _, label in chosen) / len(chosen)
