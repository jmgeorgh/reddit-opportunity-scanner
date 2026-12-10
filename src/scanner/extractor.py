"""Per-post deep read: what is the problem, who has it, and how much does it hurt?

Runs only on posts that passed triage. Raw model output is cached in the store,
so filters and scoring can change without paying for extraction again.
"""

from __future__ import annotations

import logging
import time

from scanner.concurrency import parallel_map
from scanner.llm_client import LLMCallError, call_llm_for_json
from scanner.models import AUTHOR_ROLES, EVIDENCE_ROLES, CandidatePainPoint, RedditPost, RunStats
from scanner.store import COMMENTS_SETTLE_SECONDS, Store

logger = logging.getLogger(__name__)

MAX_COMMENTS = 60
MAX_COMMENT_CHARS = 400
MAX_BODY_CHARS = 6000

EXTRACTION_SYSTEM_PROMPT = (
    "You analyze a Reddit post and its comments for market research into operational "
    "problems of small businesses, practices, trades and IT shops that a small software "
    "product could solve. Comments are numbered [cN]. Respond with ONLY a JSON object with "
    "these keys:\n"
    '"is_pain_point" (bool): the post describes a real problem someone has.\n'
    '"problem_statement" (string): 1-2 sentences describing the problem. Do not mention '
    'what text was or was not provided.\n'
    '"canonical_problem" (string): at most 12 words, "<who>: <problem>", generic, with no '
    'names, tools, or numbers (e.g. "HVAC company owner: scheduling technicians across jobs").\n'
    '"author_role" (string): "sufferer" (has the problem), "advice_seeker" (asks how to handle '
    'it), "builder_promoter" (selling or building a fix, or researching a product idea), or '
    '"other".\n'
    '"is_small_business" (bool): the problem belongs to running a business, practice, or '
    "team, not to a consumer, employee career, or student.\n"
    '"software_addressable" (bool): a software product could meaningfully help.\n'
    '"intensity" (integer 1-5): how much it hurts (time, money, or stress), not just tone.\n'
    '"wtp_level" (integer 0-3): 0 no money signal; 1 already spends money or paid staff '
    "time on a workaround; 2 names a budget or price they would pay; 3 asks to buy or hire "
    "a solution now.\n"
    '"wtp_quote" (string): verbatim quote supporting wtp_level, or "" when 0. Never treat '
    "a negation (\"nobody would pay for\") as a money signal.\n"
    '"evidence_quote" (string): a short verbatim quote showing the problem.\n'
    '"corroborating_comment_ids" (list of integers): N for each comment [cN] whose author '
    "says they have the same problem themselves.\n"
    '"tools_mentioned" (list of strings): products or services named as current tools, '
    "workarounds, or suggested fixes."
)

FILTER_REASONS = {
    "builder_promoter": "builder or promoter",
    "other": "other role",
}


def _format_post(post: RedditPost) -> str:
    lines = [f"Subreddit: r/{post.subreddit}", f"Title: {post.title}", "", post.body[:MAX_BODY_CHARS]]
    if post.comments:
        lines += ["", "Comments:"]
        for index, comment in enumerate(post.comments[:MAX_COMMENTS]):
            body = " ".join(comment.body.split())[:MAX_COMMENT_CHARS]
            lines.append(f"[c{index}] u/{comment.author}: {body}")
    return "\n".join(lines)


def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _filter_reason(result: dict) -> str | None:
    if not result.get("is_pain_point"):
        return "not a pain point"
    role = result.get("author_role")
    role = role if role in AUTHOR_ROLES else "other"
    if role not in EVIDENCE_ROLES:
        return FILTER_REASONS[role]
    if not result.get("is_small_business"):
        return "not a business problem"
    if not result.get("software_addressable"):
        return "not software-addressable"
    return None


def _to_candidate(post: RedditPost, result: dict) -> CandidatePainPoint:
    shown = post.comments[:MAX_COMMENTS]
    corroborating: list[str] = []
    for index in result.get("corroborating_comment_ids") or []:
        if not isinstance(index, int) or not 0 <= index < len(shown):
            continue
        author = shown[index].author
        if author and author not in ("[deleted]", post.author) and author not in corroborating:
            corroborating.append(author)
    return CandidatePainPoint(
        post_id=post.id,
        subreddit=post.subreddit,
        problem_statement=str(result.get("problem_statement") or ""),
        canonical_problem=str(result.get("canonical_problem") or ""),
        evidence_quote=str(result.get("evidence_quote") or ""),
        intensity=_clamp(result.get("intensity"), 1, 5, 3),
        source_url=post.url,
        author=post.author,
        created_utc=post.created_utc,
        author_role=str(result.get("author_role")),
        wtp_level=_clamp(result.get("wtp_level"), 0, 3, 0),
        wtp_quote=str(result.get("wtp_quote") or ""),
        corroborating_authors=corroborating,
        tools_mentioned=[str(t) for t in result.get("tools_mentioned") or []],
        has_body=bool(post.body.strip()),
    )


def extract_pain_points(
    llm_client,
    model: str,
    store: Store,
    posts: list[RedditPost],
    stats: RunStats,
    max_new: int = 400,
    workers: int = 8,
    now_utc: int | None = None,
) -> list[CandidatePainPoint]:
    """Candidates from cached or new extractions; at most max_new new LLM calls per run.

    Threads younger than two days wait: their comments are still arriving, and reading
    them now would mean paying to read them again once they settle.
    """
    now_utc = int(time.time()) if now_utc is None else now_utc
    results: dict[str, dict] = {}
    pending: list[RedditPost] = []
    for post in posts:
        cached = store.extraction(post.id)
        if cached is not None:
            results[post.id] = cached
        elif now_utc - post.created_utc < COMMENTS_SETTLE_SECONDS:
            stats.waiting_to_settle += 1
        else:
            pending.append(post)

    # Most-discussed threads first: they carry the most corroboration per call.
    pending.sort(key=lambda p: p.num_comments, reverse=True)
    to_extract, backlog = pending[:max_new], pending[max_new:]
    stats.extraction_backlog = len(backlog)

    def extract(post: RedditPost) -> dict | None:
        try:
            result = call_llm_for_json(
                llm_client,
                model=model,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
                user_content=_format_post(post),
            )
            return result if isinstance(result, dict) else None
        except LLMCallError as exc:
            logger.warning("Extraction failed for post %s: %s", post.id, exc)
            return None

    for post, result in parallel_map(extract, to_extract, workers):
        if result is None:
            stats.extraction_failures += 1
            stats.llm_failures += 1
            continue
        # Same clock as the comments' fetched_at, so a later refetch reliably invalidates this.
        store.save_extraction(post.id, result, model=model, extracted_at=now_utc)
        results[post.id] = result
        stats.extracted_now += 1

    candidates: list[CandidatePainPoint] = []
    for post in posts:
        result = results.get(post.id)
        if result is None:
            continue
        reason = _filter_reason(result)
        if reason:
            stats.filtered_out[reason] = stats.filtered_out.get(reason, 0) + 1
            continue
        candidates.append(_to_candidate(post, result))
    stats.pain_points = len(candidates)
    return candidates
