from __future__ import annotations

import logging

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import TIER_LEAD, OpportunityCluster, RunStats, SolutionAngle

logger = logging.getLogger(__name__)

SOLUTION_SYSTEM_PROMPT = (
    "Given a small-business pain point with real quotes from people who have it and the "
    "tools they already use, propose 2-3 distinct, scrappy, solo-founder-"
    "buildable SaaS solution angles. Avoid solutions requiring heavy infrastructure, a "
    "team, or regulatory complexity. Respond with ONLY a JSON object: "
    '{"solutions": [{"description": string, "build_approach": string, '
    '"feasibility_note": string, "search_query": string}, ...]}. '
    "search_query is a 3-6 word web search someone would type to find existing "
    'products that already do this (e.g. "stripe payout tracking app").'
)


def _describe(cluster: OpportunityCluster) -> str:
    lines = [f"Problem: {cluster.problem_statement}", "", "What people said:"]
    lines += [f'- "{c.evidence_quote}"' for c in cluster.candidates[:5] if c.evidence_quote]
    tools = sorted({t for c in cluster.candidates for t in c.tools_mentioned})
    if tools:
        lines += ["", "Tools and workarounds they mentioned: " + ", ".join(tools)]
    return "\n".join(lines)


def generate_solutions(
    llm_client,
    model: str,
    clusters: list[OpportunityCluster],
    top_n: int = 10,
    stats: RunStats | None = None,
) -> list[OpportunityCluster]:
    # Leads can't be recommended, so they don't get solution angles.
    for cluster in [c for c in clusters if c.tier != TIER_LEAD][:top_n]:
        try:
            result = call_llm_for_json(
                llm_client, model=model, system_prompt=SOLUTION_SYSTEM_PROMPT, user_content=_describe(cluster)
            )

            cluster.solutions = [
                SolutionAngle(
                    description=item["description"],
                    build_approach=item["build_approach"],
                    feasibility_note=item["feasibility_note"],
                    search_query=item.get("search_query", ""),
                )
                for item in result.get("solutions", [])
            ]
        except LLMCallError as exc:
            logger.warning("Solution generation failed for cluster %s: %s", cluster.cluster_id, exc)
            if stats is not None:
                stats.llm_failures += 1
            continue
        except Exception as exc:  # noqa: BLE001 - a malformed LLM response shouldn't crash the batch
            logger.warning("Solution generation returned malformed data for cluster %s: %s", cluster.cluster_id, exc)
            if stats is not None:
                stats.llm_failures += 1
            continue

    return clusters
