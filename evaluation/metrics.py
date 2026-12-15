# Retrieval and answer metrics.
#
# Relevance is judged at chunk level when ``relevant_chunk_ids`` is labelled,
# otherwise at page level using ``expected_pages``.

from __future__ import annotations

from typing import Sequence

import numpy as np


def _relevant(item_ids: Sequence[str], item_pages: Sequence[int], relevant_ids: set[str], relevant_pages: set[int]):
    if relevant_ids:
        return [cid in relevant_ids for cid in item_ids]
    return [page in relevant_pages for page in item_pages]


def recall_at_k(item_ids, item_pages, relevant_ids, relevant_pages, k: int) -> float:
    hits = _relevant(item_ids[:k], item_pages[:k], relevant_ids, relevant_pages)
    if relevant_ids:
        found = {cid for cid, hit in zip(item_ids[:k], hits) if hit}
        return len(found) / len(relevant_ids)
    found = {page for page, hit in zip(item_pages[:k], hits) if hit}
    return len(found) / len(relevant_pages) if relevant_pages else 0.0


def precision_at_k(item_ids, item_pages, relevant_ids, relevant_pages, k: int) -> float:
    hits = _relevant(item_ids[:k], item_pages[:k], relevant_ids, relevant_pages)
    return sum(hits) / k if k else 0.0


def reciprocal_rank(item_ids, item_pages, relevant_ids, relevant_pages) -> float:
    for rank, hit in enumerate(_relevant(item_ids, item_pages, relevant_ids, relevant_pages), start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "mean": None}
    arr = np.asarray(values, dtype=float)
    return {
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "mean": round(float(arr.mean()), 1),
    }


def mean(values: Sequence[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(float(np.mean(clean)), 4) if clean else None


def bootstrap_ci(
    values: Sequence[float | None], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float] | None:
    # Percentile bootstrap confidence interval for the mean (resampling questions).
    #
    # With 15–50 questions the interval is wide; report it next to the mean so a
    # difference between two configurations is not read as real when it is noise.
    clean = np.asarray([v for v in values if v is not None], dtype=float)
    if clean.size == 0:
        return None
    if clean.size == 1:
        value = round(float(clean[0]), 4)
        return value, value
    rng = np.random.default_rng(seed)
    means = clean[rng.integers(0, clean.size, size=(n_resamples, clean.size))].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(low), 4), round(float(high), 4)


def paired_bootstrap_diff(
    before: Sequence[float], after: Sequence[float], n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict | None:
    # Mean of (after - before) over the same questions, with a percentile bootstrap interval.
    #
    # Comparing two systems on the same questions, the per-question difference is
    # much less noisy than two separate intervals: if this interval excludes 0,
    # the change is unlikely to be noise.
    pairs = np.asarray([(b, a) for b, a in zip(before, after) if a is not None and b is not None], dtype=float)
    if pairs.size == 0:
        return None
    diffs = pairs[:, 1] - pairs[:, 0]
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, diffs.size, size=(n_resamples, diffs.size))].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95": (round(float(low), 4), round(float(high), 4)),
        "improved": int((diffs > 0).sum()),
        "worse": int((diffs < 0).sum()),
        "same": int((diffs == 0).sum()),
    }
