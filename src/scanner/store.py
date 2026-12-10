"""Local SQLite cache so every run adds to the sample instead of starting over.

Holds swept posts, which time range of each subreddit has been swept, triage
verdicts, comment trees and extraction results. Anything already cached is not
fetched from the archive or sent to the LLM again.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from scanner.models import RedditComment, RedditPost

REMOVED_BODIES = {"[deleted]", "[removed]"}
# Comment trees fetched while a post is younger than this are refetched later.
COMMENTS_SETTLE_SECONDS = 2 * 86400

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    subreddit TEXT NOT NULL,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    score INTEGER NOT NULL,
    num_comments INTEGER NOT NULL,
    created_utc INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS posts_sub_time ON posts (subreddit, created_utc);
CREATE TABLE IF NOT EXISTS coverage (
    subreddit TEXT PRIMARY KEY,
    low_utc INTEGER NOT NULL,
    high_utc INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS triage (
    post_id TEXT PRIMARY KEY,
    is_problem INTEGER NOT NULL,
    model TEXT NOT NULL,
    triaged_at INTEGER NOT NULL,
    version TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS comments (
    post_id TEXT PRIMARY KEY,
    comments_json TEXT NOT NULL,
    fetched_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS extractions (
    post_id TEXT PRIMARY KEY,
    result_json TEXT NOT NULL,
    model TEXT NOT NULL,
    extracted_at INTEGER NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        columns = {row["name"] for row in self._db.execute("PRAGMA table_info(triage)")}
        if "version" not in columns:
            with self._db:
                self._db.execute("ALTER TABLE triage ADD COLUMN version TEXT NOT NULL DEFAULT ''")

    def close(self) -> None:
        self._db.close()

    # --- posts and sweep coverage -------------------------------------------------

    def upsert_posts(self, subreddit: str, raw_posts: list[dict]) -> int:
        """Insert or refresh posts; returns how many were new."""
        sub = subreddit.lower()
        ids = [raw["id"] for raw in raw_posts]
        existing = self._existing_ids(ids)
        with self._db:
            self._db.executemany(
                """INSERT INTO posts (id, subreddit, author, title, body, score, num_comments, created_utc)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     score = excluded.score, num_comments = excluded.num_comments,
                     title = excluded.title, body = excluded.body""",
                [
                    (
                        raw["id"],
                        sub,
                        raw.get("author") or "",
                        raw.get("title") or "",
                        _clean_body(raw.get("selftext")),
                        int(raw.get("score") or 0),
                        int(raw.get("num_comments") or 0),
                        int(raw["created_utc"]),
                    )
                    for raw in raw_posts
                ],
            )
        return len(set(ids) - existing)

    def _existing_ids(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        placeholders = ",".join("?" * len(ids))
        rows = self._db.execute(f"SELECT id FROM posts WHERE id IN ({placeholders})", ids)
        return {row["id"] for row in rows}

    def coverage(self, subreddit: str) -> tuple[int, int] | None:
        row = self._db.execute(
            "SELECT low_utc, high_utc FROM coverage WHERE subreddit = ?", (subreddit.lower(),)
        ).fetchone()
        return (row["low_utc"], row["high_utc"]) if row else None

    def set_coverage(self, subreddit: str, low_utc: int, high_utc: int) -> None:
        with self._db:
            self._db.execute(
                """INSERT INTO coverage (subreddit, low_utc, high_utc) VALUES (?, ?, ?)
                   ON CONFLICT(subreddit) DO UPDATE SET low_utc = excluded.low_utc,
                     high_utc = excluded.high_utc""",
                (subreddit.lower(), low_utc, high_utc),
            )

    def count_in_window(self, subreddit: str, since_utc: int, until_utc: int | None = None) -> int:
        row = self._db.execute(
            "SELECT COUNT(*) AS n FROM posts WHERE subreddit = ? AND created_utc >= ? "
            "AND created_utc <= ?",
            (subreddit.lower(), since_utc, _end(until_utc)),
        ).fetchone()
        return row["n"]

    def posts_in_window(
        self, subreddits: list[str], since_utc: int, until_utc: int | None = None
    ) -> list[RedditPost]:
        return self._select_posts("", subreddits, since_utc, until_utc=until_utc)

    # --- triage -------------------------------------------------------------------

    def untriaged(
        self,
        subreddits: list[str],
        since_utc: int,
        version: str | None = None,
        until_utc: int | None = None,
    ) -> list[RedditPost]:
        """Posts without a verdict. With a version, also posts flagged under an older prompt:
        a stricter prompt only needs to re-check earlier positives, never earlier negatives."""
        if version is None:
            condition, params = "AND id NOT IN (SELECT post_id FROM triage)", []
        else:
            condition = (
                "AND id NOT IN (SELECT post_id FROM triage WHERE is_problem = 0 OR version = ?)"
            )
            params = [version]
        return self._select_posts(condition, subreddits, since_utc, params, until_utc)

    def problem_posts(
        self,
        subreddits: list[str],
        since_utc: int,
        version: str | None = None,
        until_utc: int | None = None,
    ) -> list[RedditPost]:
        if version is None:
            condition, params = "AND id IN (SELECT post_id FROM triage WHERE is_problem = 1)", []
        else:
            condition = "AND id IN (SELECT post_id FROM triage WHERE is_problem = 1 AND version = ?)"
            params = [version]
        return self._select_posts(condition, subreddits, since_utc, params, until_utc)

    def save_triage(self, verdicts: dict[str, bool], model: str, version: str = "") -> None:
        now = int(time.time())
        with self._db:
            self._db.executemany(
                """INSERT INTO triage (post_id, is_problem, model, triaged_at, version)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(post_id) DO UPDATE SET is_problem = excluded.is_problem,
                     model = excluded.model, triaged_at = excluded.triaged_at,
                     version = excluded.version""",
                [(post_id, int(flag), model, now, version) for post_id, flag in verdicts.items()],
            )

    # --- comments -----------------------------------------------------------------

    def save_comments(self, post_id: str, comments: list[dict], fetched_at: int | None = None) -> None:
        with self._db:
            self._db.execute(
                """INSERT INTO comments (post_id, comments_json, fetched_at) VALUES (?, ?, ?)
                   ON CONFLICT(post_id) DO UPDATE SET comments_json = excluded.comments_json,
                     fetched_at = excluded.fetched_at""",
                (post_id, json.dumps(comments), int(fetched_at or time.time())),
            )

    def has_comments(self, post_id: str) -> bool:
        return bool(
            self._db.execute("SELECT 1 FROM comments WHERE post_id = ?", (post_id,)).fetchone()
        )

    def comments_fresh(self, post_id: str) -> bool:
        """True when cached comments were fetched after the thread had time to settle."""
        row = self._db.execute(
            """SELECT c.fetched_at, p.created_utc FROM comments c JOIN posts p ON p.id = c.post_id
               WHERE c.post_id = ?""",
            (post_id,),
        ).fetchone()
        return bool(row) and row["fetched_at"] - row["created_utc"] >= COMMENTS_SETTLE_SECONDS

    # --- extraction ---------------------------------------------------------------

    def save_extraction(
        self, post_id: str, result: dict, model: str, extracted_at: int | None = None
    ) -> None:
        with self._db:
            self._db.execute(
                """INSERT INTO extractions (post_id, result_json, model, extracted_at) VALUES (?, ?, ?, ?)
                   ON CONFLICT(post_id) DO UPDATE SET result_json = excluded.result_json,
                     model = excluded.model, extracted_at = excluded.extracted_at""",
                (post_id, json.dumps(result), model, int(extracted_at or time.time())),
            )

    def extraction(self, post_id: str) -> dict | None:
        """Cached extraction, unless comments were refetched after it was made."""
        row = self._db.execute(
            """SELECT e.result_json, e.extracted_at, c.fetched_at FROM extractions e
               LEFT JOIN comments c ON c.post_id = e.post_id WHERE e.post_id = ?""",
            (post_id,),
        ).fetchone()
        if not row:
            return None
        if row["fetched_at"] is not None and row["fetched_at"] > row["extracted_at"]:
            return None
        return json.loads(row["result_json"])

    # --- helpers ------------------------------------------------------------------

    def _select_posts(
        self,
        condition: str,
        subreddits: list[str],
        since_utc: int,
        params: list | None = None,
        until_utc: int | None = None,
    ) -> list[RedditPost]:
        subs = [s.lower() for s in subreddits]
        placeholders = ",".join("?" * len(subs))
        rows = self._db.execute(
            f"""SELECT p.*, c.comments_json FROM posts p
                LEFT JOIN comments c ON c.post_id = p.id
                WHERE p.subreddit IN ({placeholders}) AND p.created_utc >= ?
                  AND p.created_utc <= ? {condition}
                ORDER BY p.created_utc DESC""",
            [*subs, since_utc, _end(until_utc), *(params or [])],
        )
        return [_row_to_post(row) for row in rows]


def _end(until_utc: int | None) -> int:
    """Open-ended windows run to the end of time."""
    return until_utc if until_utc is not None else 2**62


def _clean_body(body: str | None) -> str:
    text = (body or "").strip()
    return "" if text in REMOVED_BODIES else text


def _row_to_post(row: sqlite3.Row) -> RedditPost:
    comments = json.loads(row["comments_json"]) if row["comments_json"] else []
    return RedditPost(
        id=row["id"],
        subreddit=row["subreddit"],
        author=row["author"],
        title=row["title"],
        body=row["body"],
        url=f"https://www.reddit.com/r/{row['subreddit']}/comments/{row['id']}/",
        score=row["score"],
        num_comments=row["num_comments"],
        created_utc=row["created_utc"],
        comments=[RedditComment(**c) for c in comments],
    )
