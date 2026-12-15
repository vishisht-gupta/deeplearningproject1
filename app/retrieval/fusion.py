from __future__ import annotations

from typing import Hashable, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[T]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[T, float]]:
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights must match ranked_lists")
    scores: dict[T, float] = {}
    first_seen: dict[T, int] = {}
    position = 0
    for ranking, weight in zip(ranked_lists, weights):
        seen_here: set[T] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen_here:  # duplicates within one list count once
                continue
            seen_here.add(item)
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
            if item not in first_seen:
                first_seen[item] = position
                position += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def append_fusion(ranked_lists: Sequence[Sequence[T]]) -> list[tuple[T, float]]:
    seen: set[T] = set()
    out: list[tuple[T, float]] = []
    for ranking in ranked_lists:
        for item in ranking:
            if item not in seen:
                seen.add(item)
                out.append((item, 0.0))
    return out
