from __future__ import annotations

import logging

from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import CandidatePainPoint, RedditPost

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = (
    "You analyze Reddit posts to find small-business pain points that could become "
    "a scrappy, solo-founder-buildable SaaS product. Given a post's title, body, and "
    "top comments, respond with ONLY a JSON object with these exact keys: "
    '"is_pain_point" (bool), "problem_statement" (string, empty if is_pain_point is '
    'false), "evidence_quote" (string, a short verbatim quote from the post/comments), '
    '"intensity" (integer 1-5, how frustrated the author sounds), "willingness_to_pay" '
    "(bool, true if the post/comments mention paying for a solution)."
)


def extract_pain_points(llm_client, model: str, posts: list[RedditPost]) -> list[CandidatePainPoint]:
    candidates: list[CandidatePainPoint] = []

    for post in posts:
        user_content = f"Title: {post.title}\n\nBody: {post.body}\n\nComments:\n" + "\n".join(post.comments)
        try:
            result = call_llm_for_json(
                llm_client, model=model, system_prompt=EXTRACTION_SYSTEM_PROMPT, user_content=user_content
            )

            if not result.get("is_pain_point"):
                continue

            candidates.append(
                CandidatePainPoint(
                    post_id=post.id,
                    subreddit=post.subreddit,
                    problem_statement=result["problem_statement"],
                    evidence_quote=result["evidence_quote"],
                    intensity=result["intensity"],
                    willingness_to_pay=result["willingness_to_pay"],
                    source_url=post.url,
                )
            )
        except LLMCallError as exc:
            logger.warning("Extraction failed for post %s: %s", post.id, exc)
            continue
        except Exception as exc:  # noqa: BLE001 - a malformed LLM response shouldn't crash the batch
            logger.warning("Extraction returned malformed data for post %s: %s", post.id, exc)
            continue

    return candidates
