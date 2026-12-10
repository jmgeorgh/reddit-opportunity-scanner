"""Sweep subreddits from the Arctic Shift archive into the local store.

Reddit no longer issues new API apps on request, so this reads the free public
Arctic Shift archive (https://github.com/ArthurHeitmann/arctic_shift) instead.
It needs no credentials.

Keyword search on the archive is unreliable (it matches words loosely and often
answers "Timeout"), so the scanner does not search at all: it lists every post
in each subreddit for the time window, newest first, and lets the LLM triage
step decide which ones describe a problem. Listing by date is fast and stable.
Each subreddit's swept time range is recorded so later runs only fetch what is
new, plus any older range a wider --days asks for.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import requests

from scanner.models import RedditPost, RunStats, SubredditCoverage
from scanner.store import COMMENTS_SETTLE_SECONDS, Store

logger = logging.getLogger(__name__)

BASE_URL = "https://arctic-shift.photon-reddit.com"
USER_AGENT = "reddit-opportunity-scanner/0.1 (personal research; low volume)"
POST_FIELDS = "id,author,title,selftext,score,num_comments,created_utc"
NOISE_AUTHORS = {"AutoModerator"}
REMOVED_BODIES = {"[deleted]", "[removed]"}
# Re-list the hours before the previous high-water mark: the archive can ingest late.
RESWEEP_OVERLAP_SECONDS = 6 * 3600


class ArcticShiftError(RuntimeError):
    """Raised when the Arctic Shift API returns an error or keeps timing out."""


class ArcticShiftClient:
    def __init__(
        self,
        session: requests.Session | None = None,
        base_url: str = BASE_URL,
        min_interval: float = 1.0,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._session = session or requests.Session()
        self._base_url = base_url
        self._min_interval = min_interval
        self._max_retries = max_retries
        self._sleep = sleep
        self._last_request_at = 0.0

    def list_posts(self, subreddit: str, after: int, before: int, limit: int) -> list[dict]:
        """Posts created strictly between after and before (epoch seconds), newest first."""
        return self._get(
            "/api/posts/search",
            {
                "subreddit": subreddit,
                "after": after,
                "before": before,
                "limit": limit,
                "sort": "desc",
                "fields": POST_FIELDS,
            },
        )

    def comment_tree(self, post_id: str) -> list[dict]:
        return self._get("/api/comments/tree", {"link_id": post_id, "limit": 500})

    def _get(self, path: str, params: dict) -> list[dict]:
        last_error = ""
        for attempt in range(self._max_retries + 1):
            self._throttle()
            backoff = 15.0 * (attempt + 1)
            try:
                response = self._session.get(
                    self._base_url + path,
                    params=params,
                    headers={"User-Agent": USER_AGENT},
                    timeout=30,
                )
            except requests.RequestException as exc:  # connection reset, read timeout, ...
                last_error, wait = f"{type(exc).__name__}: {exc}", backoff
            else:
                try:
                    payload = response.json()
                except ValueError:  # e.g. an HTML error page from a proxy
                    payload = {"error": f"HTTP {response.status_code} (non-JSON body)"}
                error = payload.get("error")
                if response.status_code == 200 and not error:
                    return payload.get("data") or []

                last_error = error or f"HTTP {response.status_code}"
                if response.status_code == 429:
                    wait = float(response.headers.get("X-RateLimit-Reset", 10))
                elif response.status_code >= 500 or "timeout" in last_error.lower():
                    # Overload is also reported as an error body ("Timeout. Maybe slow down a bit").
                    wait = backoff
                else:
                    raise ArcticShiftError(f"{path}: {last_error}")
            if attempt < self._max_retries:
                logger.info("Arctic Shift %s (%s); retrying in %.0fs", path, last_error, wait)
                self._sleep(wait)
        raise ArcticShiftError(f"{path}: {last_error} (after {self._max_retries + 1} attempts)")

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self._min_interval:
            self._sleep(self._min_interval - elapsed)
        self._last_request_at = time.monotonic()


def build_archive_client() -> ArcticShiftClient:
    return ArcticShiftClient()


class _IncompleteSweep(RuntimeError):
    pass


class _Progress:
    """Lowest timestamp down to which a newest-first range has been fully listed."""

    def __init__(self, start: int) -> None:
        self.swept_down_to = start


def sweep_subreddit(
    archive_client,
    store: Store,
    subreddit: str,
    since_utc: int,
    until_utc: int,
    page_size: int = 100,
    max_pages: int = 300,
) -> SubredditCoverage:
    """Store every post in [since_utc, until_utc] not already swept; never raises.

    Coverage is one contiguous range per subreddit, so a request outside it sweeps the gap
    too: a gap must never be marked as swept. A window ending before the covered range
    does not shrink it.
    """
    result = SubredditCoverage()
    covered = store.coverage(subreddit)

    if covered is None:
        newer_range, older_range = (since_utc, until_utc), None
    else:
        low, high = covered
        newer_range = (high - RESWEEP_OVERLAP_SECONDS, until_utc) if until_utc > high else None
        older_range = (since_utc, low + RESWEEP_OVERLAP_SECONDS) if since_utc < low else None

    new_low = since_utc if covered is None else covered[0]
    new_high = covered[1] if covered is not None else None
    progress = _Progress(until_utc)
    try:
        if newer_range is not None:
            _sweep_range(
                archive_client, store, subreddit, *newer_range, page_size, max_pages, result,
                progress,
            )
            new_high = until_utc
        if older_range is not None:
            _sweep_range(
                archive_client, store, subreddit, *older_range, page_size, max_pages, result,
                _Progress(older_range[1]),
            )
            new_low = since_utc
    except Exception as exc:  # noqa: BLE001 - one subreddit failing shouldn't stop the sweep
        result.error = str(exc)
        logger.warning("Sweep of r/%s incomplete: %s", subreddit, exc)
        if covered is None and progress.swept_down_to < until_utc:
            # Paging is newest-first and contiguous, so [swept_down_to, until] is complete.
            new_low, new_high = progress.swept_down_to, until_utc

    if new_high is not None:
        store.set_coverage(subreddit, new_low, new_high)
    result.posts_in_window = store.count_in_window(subreddit, since_utc, until_utc)
    return result


def _sweep_range(
    archive_client,
    store: Store,
    subreddit: str,
    after: int,
    before: int,
    page_size: int,
    max_pages: int,
    result: SubredditCoverage,
    progress: _Progress,
) -> None:
    cursor = before
    for _ in range(max_pages):
        page = archive_client.list_posts(subreddit, after=after, before=cursor, limit=page_size)
        result.new_posts += store.upsert_posts(subreddit, page)
        if len(page) < page_size:
            progress.swept_down_to = after
            return
        # Posts sharing the page's oldest second may continue on the next page.
        progress.swept_down_to = min(int(raw["created_utc"]) for raw in page) + 1
        # +1 re-reads posts sharing the boundary second (upsert dedupes them), so none are
        # skipped whether the archive treats `before` as inclusive or exclusive.
        next_cursor = min(int(raw["created_utc"]) for raw in page) + 1
        if next_cursor >= cursor:
            raise _IncompleteSweep(f"more than {page_size} posts share timestamp {cursor - 1}")
        cursor = next_cursor
    raise _IncompleteSweep(f"page cap of {max_pages} reached between {after} and {before}")


def fetch_comments(
    archive_client, store: Store, posts: list[RedditPost], stats: RunStats, now_utc: int
) -> None:
    """Cache comment trees for the given posts, skipping ones already settled in the cache."""
    for post in posts:
        if store.comments_fresh(post.id):
            continue
        settled = now_utc - post.created_utc >= COMMENTS_SETTLE_SECONDS
        # num_comments can be stale (listed while young), so only trust it with nothing cached.
        if settled and post.num_comments == 0 and not store.has_comments(post.id):
            store.save_comments(post.id, [], fetched_at=now_utc)
            continue
        try:
            tree = archive_client.comment_tree(post.id)
        except Exception as exc:  # noqa: BLE001 - missing comments shouldn't stop the run
            stats.comment_fetches_failed += 1
            logger.warning("Comments unavailable for post %s: %s", post.id, exc)
            continue
        store.save_comments(post.id, flatten_comment_tree(tree), fetched_at=now_utc)


def flatten_comment_tree(nodes: list[dict]) -> list[dict]:
    """Depth-first comments as {author, body}, skipping bots, deleted ones and 'more' stubs."""
    comments: list[dict] = []
    for node in nodes:
        if node.get("kind") != "t1":
            continue
        data = node["data"]
        body = (data.get("body") or "").strip()
        author = data.get("author") or ""
        if author not in NOISE_AUTHORS and body and body not in REMOVED_BODIES:
            comments.append({"author": author, "body": body})
        replies = data.get("replies")
        if isinstance(replies, dict):
            comments.extend(flatten_comment_tree(replies["data"]["children"]))
    return comments
