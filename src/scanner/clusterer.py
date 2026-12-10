"""Group pain points that describe the same problem, and count the evidence behind each group.

Two steps, because embedding similarity alone can't tell "same problem" from
"related problem" (measured with voyage-3-lite: paraphrases scored 0.71-0.84,
different problems in the same area 0.59-0.72):

1. Embed the problem part of each short "<who>: <problem>" summary (the shared
   "<who>" prefix inflated similarity between unrelated problems) and gather
   loose groups by centroid similarity.
2. A model splits each loose group into sets that describe the same underlying
   problem. If that fails, the group is re-split at a strict embedding threshold.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable

import numpy as np

from scanner.concurrency import parallel_map
from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import CandidatePainPoint, OpportunityCluster, RunStats

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = 0.65
STRICT_SIMILARITY_THRESHOLD = 0.8
# split_fn(texts) -> groups of indices into texts, or None on failure.
SplitFn = Callable[[list[str]], list[list[int]] | None]
ANONYMOUS_AUTHORS = {"", "[deleted]"}


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def _people(members: list[CandidatePainPoint]) -> int:
    """Distinct posters plus commenters who said they have the same problem."""
    people: set[str] = set()
    for member in members:
        if member.author in ANONYMOUS_AUTHORS:
            people.add(f"post:{member.post_id}")
        else:
            people.add(member.author)
        people.update(a for a in member.corroborating_authors if a not in ANONYMOUS_AUTHORS)
    return len(people)


def _weeks(members: list[CandidatePainPoint]) -> int:
    weeks = {
        dt.datetime.fromtimestamp(m.created_utc, dt.UTC).isocalendar()[:2]
        for m in members
        if m.created_utc
    }
    return len(weeks)


def _build_cluster(
    cluster_num: int, members: list[CandidatePainPoint], vectors: np.ndarray
) -> OpportunityCluster:
    centroid = _normalize_rows(vectors.sum(axis=0, keepdims=True))[0]
    similarity = vectors @ centroid
    # Title-only posts make poor labels (their statements are guesses from a headline).
    with_body = [i for i, m in enumerate(members) if m.has_body]
    label_index = max(with_body, key=lambda i: similarity[i]) if with_body else int(np.argmax(similarity))
    timestamps = [m.created_utc for m in members if m.created_utc]
    return OpportunityCluster(
        cluster_id=f"cluster-{cluster_num}",
        problem_statement=members[label_index].problem_statement,
        candidates=members,
        frequency=len(members),
        avg_intensity=sum(m.intensity for m in members) / len(members),
        people=_people(members),
        subreddits=sorted({m.subreddit for m in members}),
        weeks=_weeks(members),
        money_signals=sum(1 for m in members if m.wtp_level >= 1),
        first_utc=min(timestamps, default=0),
        last_utc=max(timestamps, default=0),
    )


SPLIT_SYSTEM_PROMPT = (
    "You are given numbered problem summaries from small businesses, written as "
    '"<who>: <problem>". Group the ones that describe the same underlying problem: one '
    "product could solve it for all of them, whatever the industry or wording. Problems "
    "in the same area that need different products stay separate (e.g. scheduling "
    "technicians vs tracking technician hours for payroll). Every number must appear in "
    'exactly one group. Respond with ONLY a JSON object: {"groups": [[int, ...], ...]}.'
)


def make_llm_split_fn(llm_client, model: str) -> SplitFn:
    """Returns None on failure; the caller counts failures (this runs in worker threads)."""

    def split(texts: list[str]) -> list[list[int]] | None:
        try:
            result = call_llm_for_json(
                llm_client,
                model=model,
                system_prompt=SPLIT_SYSTEM_PROMPT,
                user_content="\n".join(f"[{i}] {t}" for i, t in enumerate(texts)),
                effort="low",
            )
            return result["groups"]
        except (LLMCallError, KeyError, TypeError) as exc:
            logger.warning("Cluster split failed for %d summaries: %s", len(texts), exc)
            return None

    return split


def _problem_part(text: str) -> str:
    problem = text.split(":", 1)[1].strip() if ":" in text else text
    return problem or text


def _centroid_groups(indices: list[int], vectors: np.ndarray, threshold: float) -> list[list[int]]:
    """Greedy centroid grouping: each vector joins the most similar centroid at or above threshold."""
    groups: list[list[int]] = []
    sums = np.zeros((len(indices), vectors.shape[1]))
    centroids = np.zeros_like(sums)
    for i in indices:
        vector = vectors[i]
        best = -1
        if groups:
            similarities = centroids[: len(groups)] @ vector
            candidate = int(np.argmax(similarities))
            if similarities[candidate] >= threshold:
                best = candidate
        if best == -1:
            best = len(groups)
            groups.append([])
        groups[best].append(i)
        sums[best] += vector
        norm = np.linalg.norm(sums[best])
        centroids[best] = sums[best] / norm if norm else sums[best]
    return groups


def _sanitise_split(raw, size: int) -> list[list[int]] | None:
    """Each index exactly once; unmentioned indices become singletons."""
    if not isinstance(raw, list):
        return None
    seen: set[int] = set()
    groups: list[list[int]] = []
    for group in raw:
        if not isinstance(group, list):
            continue
        clean: list[int] = []
        for i in group:
            if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < size and i not in seen:
                seen.add(i)
                clean.append(i)
        if clean:
            groups.append(clean)
    groups += [[i] for i in range(size) if i not in seen]
    return groups


def cluster_pain_points(
    candidates: list[CandidatePainPoint],
    embed_fn: Callable[[list[str]], list[list[float]]],
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    split_fn: SplitFn | None = None,
    stats: RunStats | None = None,
    workers: int = 1,
) -> list[OpportunityCluster]:
    if not candidates:
        return []

    texts = [c.canonical_problem or c.problem_statement for c in candidates]
    vectors = _normalize_rows(np.asarray(embed_fn([_problem_part(t) for t in texts]), dtype=float))
    loose = _centroid_groups(list(range(len(candidates))), vectors, similarity_threshold)

    groups = [g for g in loose if len(g) == 1 or split_fn is None]
    to_split = [g for g in loose if len(g) > 1 and split_fn is not None]
    for group, raw in parallel_map(lambda g: split_fn([texts[i] for i in g]), to_split, workers):
        split = _sanitise_split(raw, len(group))
        if split is None:
            if stats is not None:
                stats.llm_failures += 1
            groups += _centroid_groups(group, vectors, STRICT_SIMILARITY_THRESHOLD)
        else:
            groups += [[group[j] for j in subgroup] for subgroup in split]

    return [
        _build_cluster(n, [candidates[i] for i in group], vectors[group])
        for n, group in enumerate(groups)
    ]
