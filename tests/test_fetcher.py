import pytest

from scanner.fetcher import (
    ArcticShiftClient,
    ArcticShiftError,
    fetch_comments,
    flatten_comment_tree,
    sweep_subreddit,
)
from scanner.models import RunStats
from scanner.store import Store


def _raw(id: str, created_utc: int, **extra) -> dict:
    return {
        "id": id,
        "author": extra.get("author", "alice"),
        "title": f"title {id}",
        "selftext": "body",
        "score": 1,
        "num_comments": extra.get("num_comments", 3),
        "created_utc": created_utc,
    }


class _FakeArchive:
    """Serves posts from an in-memory list, honouring after/before like the real API."""

    def __init__(self, posts: list[dict], fail_after_calls: int | None = None, trees=None):
        self.posts = sorted(posts, key=lambda p: p["created_utc"], reverse=True)
        self.calls: list[dict] = []
        self.fail_after_calls = fail_after_calls
        self.trees = trees or {}
        self.tree_calls: list[str] = []

    def list_posts(self, subreddit, after, before, limit):
        self.calls.append({"after": after, "before": before})
        if self.fail_after_calls is not None and len(self.calls) > self.fail_after_calls:
            raise ArcticShiftError("Timeout. Maybe slow down a bit")
        window = [p for p in self.posts if after < p["created_utc"] < before]
        return window[:limit]

    def comment_tree(self, post_id):
        self.tree_calls.append(post_id)
        if post_id not in self.trees:
            raise ArcticShiftError("Timeout")
        return self.trees[post_id]


def test_first_sweep_pages_back_to_since_and_records_coverage(tmp_path):
    store = Store(tmp_path / "s.db")
    archive = _FakeArchive([_raw(f"p{i}", 1000 + i) for i in range(5)])

    result = sweep_subreddit(archive, store, "saas", since_utc=900, until_utc=2000, page_size=2)

    assert result.new_posts == 5
    assert result.posts_in_window == 5
    assert result.error == ""
    assert store.coverage("saas") == (900, 2000)
    assert len(archive.calls) == 5  # each page re-reads its boundary post, then a short page ends it


def test_second_sweep_only_fetches_newer_posts(tmp_path):
    store = Store(tmp_path / "s.db")
    posts = [_raw(f"p{i}", 100_000 + i) for i in range(3)]
    sweep_subreddit(_FakeArchive(posts), store, "saas", since_utc=90_000, until_utc=200_000)

    archive = _FakeArchive(posts + [_raw("fresh", 250_000)])
    result = sweep_subreddit(archive, store, "saas", since_utc=90_000, until_utc=300_000)

    assert result.new_posts == 1
    assert result.posts_in_window == 4
    assert archive.calls[0]["after"] == 200_000 - 6 * 3600  # old high-water mark minus overlap
    assert store.coverage("saas") == (90_000, 300_000)


def test_wider_window_backfills_older_posts(tmp_path):
    store = Store(tmp_path / "s.db")
    sweep_subreddit(_FakeArchive([_raw("a", 1500)]), store, "saas", since_utc=1000, until_utc=2000)

    archive = _FakeArchive([_raw("a", 1500), _raw("older", 600)])
    result = sweep_subreddit(archive, store, "saas", since_utc=500, until_utc=2000)

    assert result.new_posts == 1
    assert store.coverage("saas") == (500, 2000)


def test_failed_sweep_keeps_posts_but_not_coverage(tmp_path):
    store = Store(tmp_path / "s.db")
    archive = _FakeArchive([_raw(f"p{i}", 1000 + i) for i in range(5)], fail_after_calls=1)

    result = sweep_subreddit(archive, store, "saas", since_utc=900, until_utc=2000, page_size=2)

    assert "Timeout" in result.error
    assert result.new_posts == 2


def test_page_cap_counts_as_incomplete(tmp_path):
    store = Store(tmp_path / "s.db")
    archive = _FakeArchive([_raw(f"p{i}", 1000 + i) for i in range(10)])

    result = sweep_subreddit(
        archive, store, "saas", since_utc=900, until_utc=2000, page_size=2, max_pages=2
    )

    assert "page cap" in result.error
    assert store.coverage("saas")[0] > 900  # only the contiguous newest part is marked swept


def _comment(body: str, author: str = "someone", replies=None) -> dict:
    return {
        "kind": "t1",
        "data": {
            "author": author,
            "body": body,
            "replies": {"kind": "Listing", "data": {"children": replies}} if replies else "",
        },
    }


def test_fetch_comments_skips_fresh_and_settled_empty_threads(tmp_path):
    store = Store(tmp_path / "s.db")
    now = 10 * 86400
    old = now - 5 * 86400
    store.upsert_posts("saas", [
        _raw("needs", old),
        _raw("cached", old),
        _raw("empty", old, num_comments=0),
        _raw("broken", old),
    ])
    store.save_comments("cached", [], fetched_at=now)
    archive = _FakeArchive([], trees={"needs": [_comment("same here", author="bob")]})
    stats = RunStats()

    fetch_comments(archive, store, store.posts_in_window(["saas"], 0), stats, now_utc=now)

    assert sorted(archive.tree_calls) == ["broken", "needs"]
    assert stats.comment_fetches_failed == 1
    post = next(p for p in store.posts_in_window(["saas"], 0) if p.id == "needs")
    assert post.comments[0].author == "bob"


def test_flatten_comment_tree_walks_replies_and_drops_noise():
    tree = [
        _comment("Friendly reminder", author="AutoModerator"),
        _comment(
            "top level",
            author="a",
            replies=[_comment("nested", author="b", replies=[_comment("deep", author="c")])],
        ),
        _comment("[deleted]"),
        _comment("[removed]"),
        {"kind": "more", "data": {"children": ["x1", "x2"]}},
    ]

    assert flatten_comment_tree(tree) == [
        {"author": "a", "body": "top level"},
        {"author": "b", "body": "nested"},
        {"author": "c", "body": "deep"},
    ]


class _FakeResponse:
    def __init__(self, status: int, payload: dict, headers: dict | None = None) -> None:
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[dict] = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        return self.responses.pop(0)


def test_list_posts_sends_window_and_fields():
    session = _FakeSession([_FakeResponse(200, {"data": [_raw("a", 5)], "error": None})])
    client = ArcticShiftClient(session=session, sleep=lambda _: None, min_interval=0)

    result = client.list_posts("saas", after=100, before=200, limit=100)

    assert [p["id"] for p in result] == ["a"]
    params = session.calls[0]["params"]
    assert params["subreddit"] == "saas"
    assert (params["after"], params["before"], params["sort"]) == (100, 200, "desc")
    assert "query" not in params
    assert "author" in params["fields"]
    assert "reddit-opportunity-scanner" in session.calls[0]["headers"]["User-Agent"]


def test_client_retries_on_server_timeout_and_rate_limit():
    session = _FakeSession([
        _FakeResponse(422, {"data": None, "error": "Timeout. Maybe slow down a bit"}),
        _FakeResponse(429, {"data": None, "error": "rate limited"}, {"X-RateLimit-Reset": "3"}),
        _FakeResponse(200, {"data": [_raw("a", 5)], "error": None}),
    ])
    sleeps: list[float] = []
    client = ArcticShiftClient(session=session, sleep=sleeps.append, min_interval=0)

    result = client.list_posts("saas", after=0, before=10, limit=100)

    assert [p["id"] for p in result] == ["a"]
    assert sleeps == [15, 3]


def test_client_backs_off_longer_on_each_server_timeout():
    session = _FakeSession(
        [_FakeResponse(422, {"data": None, "error": "Timeout. Maybe slow down a bit"})] * 3
        + [_FakeResponse(200, {"data": [], "error": None})]
    )
    sleeps: list[float] = []
    client = ArcticShiftClient(session=session, sleep=sleeps.append, min_interval=0)

    client.list_posts("saas", after=0, before=10, limit=100)

    assert sleeps == [15, 30, 45]


def test_client_raises_after_exhausting_retries():
    session = _FakeSession([_FakeResponse(422, {"data": None, "error": "Timeout"})] * 3)
    client = ArcticShiftClient(session=session, sleep=lambda _: None, min_interval=0, max_retries=2)

    with pytest.raises(ArcticShiftError, match="Timeout"):
        client.comment_tree("abc123")


def test_client_raises_on_api_error_without_retry():
    session = _FakeSession(
        [_FakeResponse(400, {"data": None, "error": "'permalink' is not a valid field"})]
    )
    client = ArcticShiftClient(session=session, sleep=lambda _: None, min_interval=0)

    with pytest.raises(ArcticShiftError, match="permalink"):
        client.list_posts("saas", after=0, before=10, limit=10)
    assert len(session.calls) == 1


def test_narrower_window_after_gap_still_sweeps_from_old_high_water_mark(tmp_path):
    store = Store(tmp_path / "s.db")
    day = 86400
    sweep_subreddit(_FakeArchive([]), store, "saas", since_utc=0, until_utc=10 * day)

    archive = _FakeArchive([_raw("gap", 12 * day), _raw("recent", 19 * day)])
    sweep_subreddit(archive, store, "saas", since_utc=15 * day, until_utc=20 * day)

    assert archive.calls[0]["after"] < 10 * day  # does not jump to since
    assert {p.id for p in store.posts_in_window(["saas"], 0)} == {"gap", "recent"}
    assert store.coverage("saas") == (0, 20 * day)


def test_first_sweep_failure_records_the_contiguous_part(tmp_path):
    store = Store(tmp_path / "s.db")
    archive = _FakeArchive([_raw(f"p{i}", 1000 + i) for i in range(5)], fail_after_calls=1)

    sweep_subreddit(archive, store, "saas", since_utc=900, until_utc=2000, page_size=2)

    low, high = store.coverage("saas")
    assert high == 2000 and 1003 <= low <= 1004  # newest page landed; older part retried next run


def test_fetch_comments_never_overwrites_cached_tree_with_empty(tmp_path):
    store = Store(tmp_path / "s.db")
    now = 10 * 86400
    created = now - 5 * 86400
    store.upsert_posts("saas", [_raw("p", created, num_comments=0)])  # stale count from a young listing
    store.save_comments("p", [{"author": "bob", "body": "same"}], fetched_at=created + 3600)
    archive = _FakeArchive([], trees={"p": [_comment("same", author="bob"), _comment("me too", author="cy")]})

    fetch_comments(archive, store, store.posts_in_window(["saas"], 0), RunStats(), now_utc=now)

    assert archive.tree_calls == ["p"]
    assert len(store.posts_in_window(["saas"], 0)[0].comments) == 2


def test_client_retries_server_errors_and_bad_json():
    class _BadJson(_FakeResponse):
        def json(self):
            raise ValueError("not json")

    session = _FakeSession([
        _BadJson(502, {}),
        _FakeResponse(503, {"data": None, "error": None}),
        _FakeResponse(200, {"data": [_raw("a", 5)], "error": None}),
    ])
    client = ArcticShiftClient(session=session, sleep=lambda _: None, min_interval=0)

    assert [p["id"] for p in client.list_posts("saas", after=0, before=10, limit=10)] == ["a"]


def test_client_retries_connection_errors():
    import requests

    class _FlakySession(_FakeSession):
        def get(self, *args, **kwargs):
            if not self.calls:
                self.calls.append({})
                raise requests.ConnectionError("reset")
            return super().get(*args, **kwargs)

    session = _FlakySession([_FakeResponse(200, {"data": [], "error": None})])
    client = ArcticShiftClient(session=session, sleep=lambda _: None, min_interval=0)

    assert client.list_posts("saas", after=0, before=10, limit=10) == []


def test_window_ending_before_coverage_does_not_sweep_newer_or_shrink_coverage(tmp_path):
    store = Store(tmp_path / "s.db")
    day = 86400
    sweep_subreddit(_FakeArchive([]), store, "saas", since_utc=10 * day, until_utc=20 * day)

    archive = _FakeArchive([_raw("older", 7 * day)])
    result = sweep_subreddit(archive, store, "saas", since_utc=5 * day, until_utc=12 * day)

    assert all(call["before"] <= 10 * day + 6 * 3600 for call in archive.calls)  # only backfill
    assert store.coverage("saas") == (5 * day, 20 * day)
    assert result.posts_in_window == 1


def test_window_inside_coverage_makes_no_archive_calls(tmp_path):
    store = Store(tmp_path / "s.db")
    day = 86400
    sweep_subreddit(_FakeArchive([]), store, "saas", since_utc=0, until_utc=20 * day)

    archive = _FakeArchive([])
    sweep_subreddit(archive, store, "saas", since_utc=5 * day, until_utc=10 * day)

    assert archive.calls == []
