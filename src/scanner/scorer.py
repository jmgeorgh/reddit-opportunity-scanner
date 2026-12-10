"""Evidence tiers and ranking.

Recurrence decides the tier; the score only orders clusters within a tier, so
one angry post can never outrank a problem many people share.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from scanner.concurrency import parallel_map
from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import (
    TIER_EMERGING,
    TIER_LEAD,
    TIER_ORDER,
    TIER_STRONG,
    OpportunityCluster,
    RunStats,
)

logger = logging.getLogger(__name__)

FEASIBILITY_SYSTEM_PROMPT = (
    "You judge how feasible it is for a solo developer to build a SaaS product "
    "solving the given problem, without a team, without heavy infrastructure, and "
    "without regulatory/compliance complexity. Respond with ONLY a JSON object: "
    '{"feasibility": <integer 1-5, where 5 is easiest for a solo builder>}.'
)
DEFAULT_FEASIBILITY = 3


@dataclass(frozen=True)
class EvidenceThresholds:
    strong_people: int = 8
    strong_subreddits: int = 2
    strong_weeks: int = 3
    strong_money_signals: int = 1
    emerging_people: int = 3
    # One thread is one conversation, however many people agree in it.
    emerging_posts: int = 2


def assign_tier(cluster: OpportunityCluster, t: EvidenceThresholds) -> str:
    if (
        cluster.people >= t.strong_people
        and len(cluster.subreddits) >= t.strong_subreddits
        and cluster.weeks >= t.strong_weeks
        and cluster.money_signals >= t.strong_money_signals
    ):
        return TIER_STRONG
    if cluster.people >= t.emerging_people and cluster.frequency >= t.emerging_posts:
        return TIER_EMERGING
    return TIER_LEAD


def _composite(cluster: OpportunityCluster, t: EvidenceThresholds) -> float:
    # Log scale: going from 2 to 8 people matters more than from 30 to 36. Saturates at 2x strong.
    people_score = min(5.0, 5 * math.log2(1 + cluster.people) / math.log2(1 + 2 * t.strong_people))
    money_score = min(cluster.money_signals, 3) / 3 * 5
    return (
        people_score * 0.45
        + cluster.avg_intensity * 0.2
        + money_score * 0.15
        + cluster.feasibility * 0.2
    )


def score_clusters(
    llm_client,
    model: str,
    clusters: list[OpportunityCluster],
    thresholds: EvidenceThresholds,
    stats: RunStats,
    workers: int = 8,
) -> list[OpportunityCluster]:
    for cluster in clusters:
        cluster.tier = assign_tier(cluster, thresholds)

    def feasibility(cluster: OpportunityCluster) -> int | None:
        try:
            result = call_llm_for_json(
                llm_client,
                model=model,
                system_prompt=FEASIBILITY_SYSTEM_PROMPT,
                user_content=cluster.problem_statement,
                effort="low",
            )
            return max(1, min(5, int(result["feasibility"])))
        except (LLMCallError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Feasibility scoring failed for %s: %s", cluster.cluster_id, exc)
            return None

    # Leads can't be recommended, so they skip the feasibility call.
    worth_scoring = [c for c in clusters if c.tier != TIER_LEAD]
    for cluster, value in parallel_map(feasibility, worth_scoring, workers):
        if value is None:
            stats.llm_failures += 1
        cluster.feasibility = DEFAULT_FEASIBILITY if value is None else value

    for cluster in clusters:
        cluster.composite_score = _composite(cluster, thresholds)
        stats.clusters_by_tier[cluster.tier] = stats.clusters_by_tier.get(cluster.tier, 0) + 1

    return sorted(clusters, key=lambda c: (TIER_ORDER[c.tier], -c.composite_score))
