from __future__ import annotations

import logging
from typing import Callable

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import OpportunityCluster, Recommendation, SolutionAngle

logger = logging.getLogger(__name__)

RECOMMENDATION_SYSTEM_PROMPT = (
    "You are given a list of candidate solo-founder SaaS solutions, each with its "
    "pain-point frequency, feasibility score, and a note on existing competition found "
    "via web search. Pick the best 3 overall, weighing market signal (frequency + "
    "intensity), feasibility, and competitive whitespace (less existing competition is "
    'better). Respond with ONLY a JSON object: {"picks": [{"candidate_id": string, '
    '"rationale": string, "competition_note": string}, ...]} ordered best first.'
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


def recommend_top(
    llm_client,
    model: str,
    search_fn: Callable[[str], list[str]],
    clusters: list[OpportunityCluster],
    top_n: int = 3,
) -> list[Recommendation]:
    candidates: list[tuple[OpportunityCluster, SolutionAngle]] = [
        (cluster, solution) for cluster in clusters for solution in cluster.solutions
    ]
    if not candidates:
        return []

    candidate_summaries: list[str] = []
    lookup: dict[str, tuple[OpportunityCluster, SolutionAngle]] = {}
    for index, (cluster, solution) in enumerate(candidates):
        candidate_id = f"candidate-{index}"
        lookup[candidate_id] = (cluster, solution)

        snippets = _search_with_retry(search_fn, solution.description)
        competition_note = "; ".join(snippets) if snippets else "No existing competition found in a quick search."

        candidate_summaries.append(
            f"{candidate_id}: Problem: {cluster.problem_statement} | Solution: {solution.description} | "
            f"Frequency: {cluster.frequency} | Intensity: {cluster.avg_intensity:.1f} | "
            f"Feasibility: {cluster.feasibility} | Existing competition: {competition_note}"
        )

    try:
        result = call_llm_for_json(
            llm_client,
            model=model,
            system_prompt=RECOMMENDATION_SYSTEM_PROMPT,
            user_content="\n".join(candidate_summaries),
        )
    except LLMCallError as exc:
        logger.warning("Recommendation synthesis failed: %s", exc)
        return []

    recommendations: list[Recommendation] = []
    for pick in result.get("picks", []):
        if len(recommendations) >= top_n:
            break
        try:
            candidate_id = pick["candidate_id"]
            if candidate_id not in lookup:
                continue
            cluster, solution = lookup[candidate_id]
            recommendations.append(
                Recommendation(
                    cluster_id=cluster.cluster_id,
                    solution=solution,
                    rationale=pick["rationale"],
                    competition_note=pick.get("competition_note", ""),
                )
            )
        except Exception as exc:  # noqa: BLE001 - one malformed pick shouldn't drop the rest
            logger.warning("Skipping malformed recommendation pick: %s", exc)
            continue

    return recommendations
