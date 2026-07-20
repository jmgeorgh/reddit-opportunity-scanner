from __future__ import annotations

import math
from typing import Callable

from scanner.models import CandidatePainPoint, OpportunityCluster

# Per the design spec, "intensity" is the average frustration blended with the
# willingness-to-pay signal, not frustration alone.
WTP_WEIGHT = 0.3


def _compute_avg_intensity(members: list[CandidatePainPoint]) -> float:
    avg_frustration = sum(m.intensity for m in members) / len(members)
    wtp_rate = sum(1.0 for m in members if m.willingness_to_pay) / len(members)
    return avg_frustration * (1 - WTP_WEIGHT) + (wtp_rate * 5) * WTP_WEIGHT


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def cluster_pain_points(
    candidates: list[CandidatePainPoint],
    embed_fn: Callable[[list[str]], list[list[float]]],
    similarity_threshold: float = 0.8,
) -> list[OpportunityCluster]:
    if not candidates:
        return []

    embeddings = embed_fn([c.problem_statement for c in candidates])

    cluster_indices: list[list[int]] = []
    for i, embedding in enumerate(embeddings):
        placed = False
        for indices in cluster_indices:
            representative = embeddings[indices[0]]
            if _cosine_similarity(embedding, representative) >= similarity_threshold:
                indices.append(i)
                placed = True
                break
        if not placed:
            cluster_indices.append([i])

    clusters: list[OpportunityCluster] = []
    for cluster_num, indices in enumerate(cluster_indices):
        members = [candidates[i] for i in indices]
        avg_intensity = _compute_avg_intensity(members)
        clusters.append(
            OpportunityCluster(
                cluster_id=f"cluster-{cluster_num}",
                problem_statement=members[0].problem_statement,
                candidates=members,
                frequency=len(members),
                avg_intensity=avg_intensity,
            )
        )

    return clusters
