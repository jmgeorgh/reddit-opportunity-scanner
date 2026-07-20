from __future__ import annotations

import logging

import praw

from scanner.config import ScanConfig
from scanner.models import RedditPost

logger = logging.getLogger(__name__)


def build_reddit_client(config: ScanConfig) -> praw.Reddit:
    return praw.Reddit(
        client_id=config.reddit_client_id,
        client_secret=config.reddit_client_secret,
        user_agent=config.reddit_user_agent,
    )


def fetch_posts(
    reddit_client,
    subreddits: list[str],
    search_terms: list[str],
    limit: int,
) -> list[RedditPost]:
    posts: list[RedditPost] = []
    seen_ids: set[str] = set()

    for subreddit_name in subreddits:
        subreddit = reddit_client.subreddit(subreddit_name)
        for term in search_terms:
            try:
                for submission in subreddit.search(term, limit=limit):
                    if submission.id in seen_ids:
                        continue
                    seen_ids.add(submission.id)

                    submission.comments.replace_more(limit=0)
                    comment_bodies = [comment.body for comment in submission.comments.list()]

                    posts.append(
                        RedditPost(
                            id=submission.id,
                            subreddit=subreddit_name,
                            title=submission.title,
                            body=submission.selftext,
                            url=f"https://reddit.com{submission.permalink}",
                            score=submission.score,
                            num_comments=submission.num_comments,
                            comments=comment_bodies,
                        )
                    )
            except Exception as exc:  # noqa: BLE001 - a rate limit or transient error stops this batch, not the run
                logger.warning("Reddit fetch failed for r/%s search %r: %s", subreddit_name, term, exc)
                continue

    return posts
