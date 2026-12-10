"""Cheap first pass: which swept posts describe a problem worth a closer look?

Replaces keyword search. Every post in the window is shown to a small model in
batches (title plus the start of the body), so phrasing like "is there an app",
"tired of" or "wish there were" is caught without a keyword list.
"""

from __future__ import annotations

import logging

from scanner.concurrency import parallel_map
from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import RedditPost, RunStats
from scanner.store import Store

logger = logging.getLogger(__name__)

BODY_PREVIEW_CHARS = 400

# Bump when the prompt changes: posts flagged under an older version are re-checked once.
TRIAGE_PROMPT_VERSION = "v2"

TRIAGE_SYSTEM_PROMPT = (
    "You screen Reddit posts for market research into the operational problems of small "
    "businesses, medical and wellness practices, trades and home-service companies, and IT "
    "or software shops. A post qualifies only if ALL of these hold:\n"
    "1. The poster owns, runs, manages, or works in such a business or practice and is "
    "talking about how it operates, not about their own career, a clinical or technical "
    "question about doing the work, or a problem as a consumer or homeowner.\n"
    "2. It states (or clearly implies) a specific, recurring problem in day-to-day work: "
    "a task that eats time, an error that keeps happening, a cost or a tool that does not "
    "fit. Asking for a tool or software for a specific job counts.\n"
    "3. Software could plausibly help with that problem.\n"
    "Do not include: ads, launches, 'I built X' or product-idea validation posts; success "
    "stories; general strategy or 'how do I get more customers / start a business' "
    "questions with no specific workflow; one-off situations (a single difficult customer, "
    "a single job gone wrong); hiring, firing, legal, tax, or financing questions; rants "
    "with no concrete problem. When unsure, leave the post out. Respond with ONLY a JSON "
    'object: {"problem_ids": [int, ...]} listing the [numbers] of the posts that qualify.'
)


def _format_post(index: int, post: RedditPost) -> str:
    # Short numbers, not Reddit ids: the model was seen mangling ids (dropping a leading "1").
    body = " ".join(post.body.split())[:BODY_PREVIEW_CHARS]
    title = " ".join(post.title.split())
    return f"[{index}] r/{post.subreddit} | {title} | {body}"


def _parse_problem_ids(result, batch: list[RedditPost]) -> set[str]:
    """Post ids for the numbers the model chose; raises ValueError when the answer can't be trusted.

    A missing key or numbers outside the batch mean the model lost track, and saving
    the batch would cache every post as "not a problem" for good.
    """
    if not isinstance(result, dict) or not isinstance(result.get("problem_ids"), list):
        raise ValueError(f"unexpected triage response shape: {str(result)[:200]}")
    ids: set[str] = set()
    for raw in result["problem_ids"]:
        text = str(raw).strip().strip("[]#").strip()
        if not text.isdigit() or int(text) >= len(batch):
            raise ValueError(f"triage returned a number not in the batch: {raw!r}")
        ids.add(batch[int(text)].id)
    return ids


def triage_posts(
    llm_client,
    model: str,
    store: Store,
    posts: list[RedditPost],
    stats: RunStats,
    batch_size: int = 40,
    workers: int = 8,
) -> None:
    """Save a problem/not-problem verdict for each post; failed batches stay untriaged."""
    batches = [posts[i : i + batch_size] for i in range(0, len(posts), batch_size)]

    def classify(batch: list[RedditPost]) -> set[str] | None:
        try:
            result = call_llm_for_json(
                llm_client,
                model=model,
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                user_content="\n".join(_format_post(i, p) for i, p in enumerate(batch)),
                effort="low",
            )
            return _parse_problem_ids(result, batch)
        except (LLMCallError, ValueError) as exc:
            logger.warning("Triage batch of %d posts failed: %s", len(batch), exc)
            return None

    for batch, problem_ids in parallel_map(classify, batches, workers):
        if problem_ids is None:
            stats.triage_batches_failed += 1
            stats.llm_failures += 1
            continue
        store.save_triage(
            {p.id: p.id in problem_ids for p in batch}, model=model, version=TRIAGE_PROMPT_VERSION
        )
        stats.posts_triaged_now += len(batch)
