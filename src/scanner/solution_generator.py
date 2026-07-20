from __future__ import annotations

import logging

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import OpportunityCluster, SolutionAngle

logger = logging.getLogger(__name__)

SOLUTION_SYSTEM_PROMPT = (
    "Given a small-business pain point, propose 2-3 distinct, scrappy, solo-founder-"
    "buildable SaaS solution angles. Avoid solutions requiring heavy infrastructure, a "
    "team, or regulatory complexity. Respond with ONLY a JSON object: "
    '{"solutions": [{"description": string, "build_approach": string, '
    '"feasibility_note": string}, ...]}'
)


def generate_solutions(
    llm_client, model: str, clusters: list[OpportunityCluster], top_n: int = 10
) -> list[OpportunityCluster]:
    for cluster in clusters[:top_n]:
        try:
            result = call_llm_for_json(
                llm_client, model=model, system_prompt=SOLUTION_SYSTEM_PROMPT, user_content=cluster.problem_statement
            )

            cluster.solutions = [
                SolutionAngle(
                    description=item["description"],
                    build_approach=item["build_approach"],
                    feasibility_note=item["feasibility_note"],
                )
                for item in result.get("solutions", [])
            ]
        except LLMCallError as exc:
            logger.warning("Solution generation failed for cluster %s: %s", cluster.cluster_id, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - a malformed LLM response shouldn't crash the batch
            logger.warning("Solution generation returned malformed data for cluster %s: %s", cluster.cluster_id, exc)
            continue

    return clusters
