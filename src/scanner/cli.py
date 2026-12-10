from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from collections.abc import Callable

import anthropic
import voyageai

from scanner.clusterer import (
    DEFAULT_SIMILARITY_THRESHOLD,
    cluster_pain_points,
    make_llm_split_fn,
)
from scanner.config import ScanConfig
from scanner.embedding_client import embed_texts
from scanner.extractor import extract_pain_points
from scanner.fetcher import build_archive_client, fetch_comments, sweep_subreddit
from scanner.models import Recommendation, RunStats
from scanner.recommender import recommend_top
from scanner.reporter import render_report, write_report
from scanner.scorer import EvidenceThresholds, score_clusters
from scanner.search_client import search_web
from scanner.solution_generator import generate_solutions
from scanner.store import COMMENTS_SETTLE_SECONDS, Store
from scanner.triage import TRIAGE_PROMPT_VERSION, triage_posts

EXTRACTION_MODEL = "claude-haiku-5-5"
JUDGMENT_MODEL = "claude-sonnet-5-5"

DEFAULT_SUBREDDITS = [
    # General small business
    "smallbusiness", "Entrepreneur", "sweatystartup", "EntrepreneurRideAlong",
    "restaurantowners", "PropertyManagement",
    # Medical, dental and wellness practices
    "dentistry", "physicaltherapy", "Chiropractic", "optometry", "Esthetics", "therapists",
    # Trades and home services (owner-run subs; r/Plumbing, r/lawncare and r/Roofing were
    # dropped because almost all of their posts come from homeowners)
    "HVAC", "electricians", "Construction", "CleaningBusiness", "pressurewashing",
    # IT, MSP and SaaS
    "msp", "sysadmin", "SaaS",
]
# The archive can lag a little behind Reddit, so the window ends slightly in the past.
ARCHIVE_LAG_SECONDS = 1800


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a date like 2026-11-01, got {value!r}") from exc


def _day_start_utc(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.UTC).timestamp())


def window_bounds(
    since: dt.date | None, until: dt.date | None
) -> tuple[int | None, int | None]:
    """Turn inclusive --since/--until dates into UTC timestamps (until = end of that day)."""
    since_utc = _day_start_utc(since) if since else None
    until_utc = _day_start_utc(until) + 86400 - 1 if until else None
    return since_utc, until_utc


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run_pipeline(
    subreddits: list[str],
    days: int,
    store: Store,
    archive_client,
    llm_client,
    embed_fn: Callable[[list[str]], list[list[float]]],
    search_fn: Callable[[str], list[str]],
    thresholds: EvidenceThresholds,
    max_extract: int,
    workers: int,
    now_utc: int,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    search_pause: float = 0.0,
    since_utc: int | None = None,
    until_utc: int | None = None,
) -> tuple[str, RunStats, list[Recommendation]]:
    """Scan [since, until]. Without since, the window is the `days` before until; without
    until, it ends now. now_utc stays the real clock for deciding which threads have settled."""
    window_end = min(until_utc, now_utc) if until_utc is not None else now_utc
    window_start = since_utc if since_utc is not None else window_end - days * 86400
    if window_start >= window_end:
        raise ValueError("the scan window is empty: since must be before until and before now")
    stats = RunStats(
        window_days=round((window_end - window_start) / 86400),
        since_utc=window_start,
        until_utc=window_end if until_utc is not None else 0,
    )
    since_utc, until = window_start, window_end

    for subreddit in subreddits:
        _say(f"Sweeping r/{subreddit}…")
        stats.subreddits[subreddit] = sweep_subreddit(
            archive_client, store, subreddit, since_utc=since_utc, until_utc=until
        )

    untriaged = store.untriaged(subreddits, since_utc, TRIAGE_PROMPT_VERSION, until)
    _say(f"Triaging {len(untriaged):,} posts…")
    triage_posts(llm_client, EXTRACTION_MODEL, store, untriaged, stats, workers=workers)
    stats.untriaged_remaining = len(store.untriaged(subreddits, since_utc, TRIAGE_PROMPT_VERSION, until))

    problem_posts = store.problem_posts(subreddits, since_utc, TRIAGE_PROMPT_VERSION, until)
    stats.problem_posts = len(problem_posts)
    settled_before = now_utc - COMMENTS_SETTLE_SECONDS
    needs_comments = sorted(
        (
            p
            for p in problem_posts
            if p.created_utc <= settled_before
            and not store.comments_fresh(p.id)
            and store.extraction(p.id) is None
        ),
        key=lambda p: p.num_comments,
        reverse=True,
    )[:max_extract]
    _say(f"Fetching comments for {len(needs_comments):,} problem posts…")
    fetch_comments(archive_client, store, needs_comments, stats, now_utc=now_utc)

    _say("Extracting pain points…")
    candidates = extract_pain_points(
        llm_client,
        EXTRACTION_MODEL,
        store,
        store.problem_posts(subreddits, since_utc, TRIAGE_PROMPT_VERSION, until),
        stats,
        max_new=max_extract,
        workers=workers,
        now_utc=now_utc,
    )

    _say(f"Clustering {len(candidates):,} pain points…")
    clusters = cluster_pain_points(
        candidates,
        embed_fn,
        similarity_threshold,
        split_fn=make_llm_split_fn(llm_client, JUDGMENT_MODEL),
        stats=stats,
        workers=workers,
    )
    clusters = score_clusters(llm_client, JUDGMENT_MODEL, clusters, thresholds, stats, workers=workers)
    clusters = generate_solutions(llm_client, JUDGMENT_MODEL, clusters, top_n=10, stats=stats)
    recommendations = recommend_top(
        llm_client,
        JUDGMENT_MODEL,
        search_fn,
        clusters,
        top_n=3,
        stats=stats,
        search_pause=search_pause,
    )
    report = render_report(clusters, recommendations, stats, thresholds)
    return report, stats, recommendations


def build_parser() -> argparse.ArgumentParser:
    today = dt.date.today().isoformat()
    parser = argparse.ArgumentParser(description="Scan Reddit for solo-founder SaaS opportunities.")
    parser.add_argument(
        "--subreddits",
        default=",".join(DEFAULT_SUBREDDITS),
        help="Comma-separated subreddit names (default: general, medical, trades and IT lists)",
    )
    parser.add_argument(
        "--days", type=int, default=30,
        help="Window length in days, ending at --until (or now); ignored when --since is given",
    )
    parser.add_argument(
        "--since", type=_parse_date, help="First day to scan, YYYY-MM-DD (UTC, inclusive)"
    )
    parser.add_argument(
        "--until", type=_parse_date, help="Last day to scan, YYYY-MM-DD (UTC, inclusive)"
    )
    parser.add_argument("--db", default="data/scanner.db", help="Local cache shared across runs")
    parser.add_argument("--output", default=f"reports/scan-{today}.md", help="Report path")
    parser.add_argument(
        "--max-extract", type=int, default=400,
        help="Max new posts to deep-read per run; the rest wait for the next run",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel LLM calls")
    parser.add_argument("--strong-people", type=int, default=EvidenceThresholds.strong_people)
    parser.add_argument("--emerging-people", type=int, default=EvidenceThresholds.emerging_people)
    parser.add_argument(
        "--similarity", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Embedding similarity for the first, loose grouping; a model then splits each group",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.since and args.until and args.since > args.until:
        parser.error("--since must not be after --until")
    if args.since and args.since > dt.datetime.now(dt.UTC).date():
        parser.error("--since is in the future")
    since_utc, until_utc = window_bounds(args.since, args.until)
    subreddits = _parse_csv(args.subreddits)
    config = ScanConfig.from_env(subreddits=subreddits)
    llm_client = anthropic.Anthropic(api_key=config.anthropic_api_key)
    voyage_client = voyageai.Client(api_key=config.voyage_api_key)
    store = Store(args.db)
    try:
        report, stats, _ = run_pipeline(
            subreddits=subreddits,
            days=args.days,
            store=store,
            archive_client=build_archive_client(),
            llm_client=llm_client,
            embed_fn=lambda texts: embed_texts(voyage_client, texts),
            search_fn=search_web,
            thresholds=EvidenceThresholds(
                strong_people=args.strong_people, emerging_people=args.emerging_people
            ),
            max_extract=args.max_extract,
            workers=args.workers,
            now_utc=int(time.time()) - ARCHIVE_LAG_SECONDS,
            similarity_threshold=args.similarity,
            search_pause=1.0,
            since_utc=since_utc,
            until_utc=until_utc,
        )
    finally:
        store.close()
    write_report(report, args.output)
    print(f"Report written to {args.output} ({stats.posts_in_window:,} posts scanned)")


if __name__ == "__main__":
    main()
