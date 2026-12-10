from __future__ import annotations

import logging
import time
from typing import Callable

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import (
    TIER_EMERGING,
    TIER_STRONG,
    OpportunityCluster,
    Recommendation,
    RunStats,
    SolutionAngle,
)

logger = logging.getLogger(__name__)

RECOMMENDATION_SYSTEM_PROMPT = (
    "You are given candidate solo-founder SaaS solutions, each with the evidence behind its "
    "pain point (distinct people who have it, subreddits, weeks it appeared in, money "
    "signals, tools people already use) and a web search for existing competition. Pick up "
    "to 3, best first, weighing evidence of a shared problem most, then feasibility and "
    "competition. Picks must address different problems. Return fewer than 3, or none, if candidates are not convincing: an honest "
    "empty answer beats a weak pick. On competition: an established market with a clear "
    "gap you can name beats an empty one, because existing products prove demand. When the "
    "search returned nothing, competition is unknown: do not treat that as whitespace, and "
    "say in competition_note that it needs checking. Respond with ONLY a JSON object: "
    '{"picks": [{"candidate_id": string, "rationale": string, "competition_note": string}, '
    "...]}."
)


def _search_with_retry(search_fn: Callable[[str], list[str]], query: str, max_retries: int = 1) -> list[str]:
    last_error: Exception | None = None
    for _ in range(max_retries + 1):
        try:
            return search_fn(query)
        except Exception as exc:  # noqa: BLE001 - any failure triggers retry-then-skip
            last_error = exc
            continue
    logger.warning("Web search failed for %r after retries: %s", query, last_error)
    return []


FALLBACK_QUERY_WORDS = 8


def _competition_query(solution: SolutionAngle) -> str:
    """Short search query: the LLM-written one, else the first words of the description."""
    if solution.search_query.strip():
        return solution.search_query.strip()
    return " ".join(solution.description.split()[:FALLBACK_QUERY_WORDS])


def recommend_top(
    llm_client,
    model: str,
    search_fn: Callable[[str], list[str]],
    clusters: list[OpportunityCluster],
    top_n: int = 3,
    stats: RunStats | None = None,
    search_pause: float = 0.0,
) -> list[Recommendation]:
    """Recommend from strong clusters; with none, from emerging ones (labelled as such)."""
    tier = TIER_STRONG if any(c.tier == TIER_STRONG for c in clusters) else TIER_EMERGING
    candidates: list[tuple[OpportunityCluster, SolutionAngle]] = [
        (cluster, solution)
        for cluster in clusters
        if cluster.tier == tier
        for solution in cluster.solutions
    ]
    if not candidates:
        return []

    candidate_summaries: list[str] = []
    lookup: dict[str, tuple[OpportunityCluster, SolutionAngle]] = {}
    for index, (cluster, solution) in enumerate(candidates):
        candidate_id = f"candidate-{index}"
        lookup[candidate_id] = (cluster, solution)

        query = _competition_query(solution)
        if index and search_pause:
            time.sleep(search_pause)  # spacing searches avoids a block page that looks like "no results"
        snippets = _search_with_retry(search_fn, query)
        if snippets:
            competition_note = f"(search: {query!r}) " + "; ".join(snippets)
        else:
            logger.warning("Competition search returned nothing for %r", query)
            if stats is not None:
                stats.empty_competition_searches += 1
            competition_note = f"search returned nothing for {query!r}; competition unknown."

        tools = sorted({t for c in cluster.candidates for t in c.tools_mentioned})
        candidate_summaries.append(
            f"{candidate_id}: Problem: {cluster.problem_statement} | Solution: {solution.description} | "
            f"People: {cluster.people} | Subreddits: {len(cluster.subreddits)} | "
            f"Weeks: {cluster.weeks} | Money signals: {cluster.money_signals} | "
            f"Intensity: {cluster.avg_intensity:.1f} | Feasibility: {cluster.feasibility} | "
            f"Tools people use today: {', '.join(tools) or 'none named'} | "
            f"Existing competition: {competition_note}"
        )

    try:
        result = call_llm_for_json(
            llm_client,
            model=model,
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
            user_content="\n".join(candidate_summaries),
        )
        picks = result.get("picks") if isinstance(result, dict) else None
        if not isinstance(picks, list):
            raise ValueError(f"unexpected response shape: {str(result)[:200]}")
    except (LLMCallError, ValueError) as exc:
        logger.warning("Recommendation synthesis failed: %s", exc)
        if stats is not None:
            stats.recommendation_failed = True
            stats.llm_failures += 1
        return []

    recommendations: list[Recommendation] = []
    picked_clusters: set[str] = set()
    for pick in picks:
        if len(recommendations) >= top_n:
            break
        try:
            candidate_id = pick["candidate_id"]
            if candidate_id not in lookup:
                continue
            cluster, solution = lookup[candidate_id]
            if cluster.cluster_id in picked_clusters:
                continue  # one recommendation per problem
            picked_clusters.add(cluster.cluster_id)
            recommendations.append(
                Recommendation(
                    cluster_id=cluster.cluster_id,
                    solution=solution,
                    rationale=pick["rationale"],
                    competition_note=pick.get("competition_note", ""),
                    tier=tier,
                )
            )
        except Exception as exc:  # noqa: BLE001 - one malformed pick shouldn't drop the rest
            logger.warning("Skipping malformed recommendation pick: %s", exc)
            continue

    return recommendations
