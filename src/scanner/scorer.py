from __future__ import annotations

import logging

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import OpportunityCluster

logger = logging.getLogger(__name__)

FEASIBILITY_SYSTEM_PROMPT = (
    "You judge how feasible it is for a solo developer to build a SaaS product "
    "solving the given problem, without a team, without heavy infrastructure, and "
    "without regulatory/compliance complexity. Respond with ONLY a JSON object: "
    '{"feasibility": <integer 1-5, where 5 is easiest for a solo builder>}.'
)

# 10+ posts on the same problem is already a strong signal; cap here so raw
# post count can't dominate feasibility/intensity in the composite score.
FREQUENCY_CAP = 10


def _normalize_frequency(frequency: int) -> float:
    return min(frequency, FREQUENCY_CAP) / FREQUENCY_CAP * 5


def _weighted_composite(frequency: int, avg_intensity: float, feasibility: int) -> float:
    return (_normalize_frequency(frequency) * 0.4) + (avg_intensity * 0.3) + (feasibility * 0.3)


def score_clusters(llm_client, model: str, clusters: list[OpportunityCluster]) -> list[OpportunityCluster]:
    for cluster in clusters:
        try:
            result = call_llm_for_json(
                llm_client, model=model, system_prompt=FEASIBILITY_SYSTEM_PROMPT, user_content=cluster.problem_statement
            )
            feasibility = result["feasibility"]
        except LLMCallError as exc:
            logger.warning("Feasibility scoring failed for cluster %s: %s", cluster.cluster_id, exc)
            feasibility = 3
        except Exception as exc:  # noqa: BLE001 - a malformed LLM response shouldn't crash the batch
            logger.warning("Feasibility scoring returned malformed data for cluster %s: %s", cluster.cluster_id, exc)
            feasibility = 3

        cluster.feasibility = feasibility
        cluster.composite_score = _weighted_composite(cluster.frequency, cluster.avg_intensity, feasibility)

    return sorted(clusters, key=lambda c: c.composite_score, reverse=True)
